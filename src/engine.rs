use std::path::Path;

use candle_core::{DType, Device, Tensor};
use image::imageops::FilterType;
use tracing::{debug, info};

use crate::config::EdgeTamConfig;
use crate::error::{EdgeTamError, Result};
use crate::model::{EdgeTamHyperParams, EdgeTamModel};
use crate::types::{BoundingBox, Detection, Mask, PvsParams, SegmentationResult};

const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];

/// High-level EdgeTAM inference engine encapsulating device, configuration, model, and state.
#[derive(Debug)]
pub struct EdgeTamEngine {
    pub config: EdgeTamConfig,
    pub device: Device,
    pub model: Option<EdgeTamModel>,
    pub cached_fpn_feats: Option<Vec<Tensor>>,
    pub orig_size: Option<(u32, u32)>,
}

impl EdgeTamEngine {
    /// Initialize the compute device (respecting `CUDA_VISIBLE_DEVICES`).
    pub fn new(config: EdgeTamConfig) -> Result<Self> {
        let device = Self::select_device(&config)?;
        Ok(Self {
            config,
            device,
            model: None,
            cached_fpn_feats: None,
            orig_size: None,
        })
    }

    fn select_device(config: &EdgeTamConfig) -> Result<Device> {
        match config.device.to_lowercase().as_str() {
            "cuda" => {
                #[cfg(feature = "cuda")]
                {
                    let dev = Device::new_cuda(config.gpu_index)
                        .map_err(|e| EdgeTamError::Device(format!("CUDA init failed: {e}")))?;
                    info!(gpu_index = config.gpu_index, "initialized CUDA device");
                    Ok(dev)
                }
                #[cfg(not(feature = "cuda"))]
                {
                    tracing::warn!("EDGETAM_DEVICE=cuda requested without `cuda` feature; using CPU");
                    Ok(Device::Cpu)
                }
            }
            "cpu" => {
                info!("initialized CPU device");
                Ok(Device::Cpu)
            }
            other => Err(EdgeTamError::Config(format!(
                "unsupported EDGETAM_DEVICE: {other}"
            ))),
        }
    }

    /// Load model weights from `config.model_path` (`.safetensors`).
    pub fn load_model(&mut self) -> Result<()> {
        let mut hparams = EdgeTamHyperParams::default();
        hparams.img_size = self.config.img_size;
        let model =
            EdgeTamModel::from_safetensors(&self.config.model_path, &self.device, DType::F32, hparams)?;
        self.model = Some(model);
        Ok(())
    }

    /// Load and preprocess an image file into NCHW tensor `[1, 3, img_size, img_size]`.
    pub fn preprocess_image_path<P: AsRef<Path>>(&self, path: P) -> Result<(Tensor, (u32, u32))> {
        let img = image::open(path.as_ref())?.to_rgb8();
        let orig_size = (img.width(), img.height());
        let size = self.config.img_size as u32;
        let resized = image::imageops::resize(&img, size, size, FilterType::Triangle);

        let hw = (size * size) as usize;
        let mut data = vec![0.0f32; 3 * hw];
        for (idx, pixel) in resized.pixels().enumerate() {
            for c in 0..3 {
                let norm = (pixel[c] as f32 / 255.0 - IMAGENET_MEAN[c]) / IMAGENET_STD[c];
                data[c * hw + idx] = norm;
            }
        }

        let tensor = Tensor::from_vec(
            data,
            (1, 3, self.config.img_size, self.config.img_size),
            &self.device,
        )?;
        debug!(shape = ?tensor.dims(), ?orig_size, "preprocessed image tensor");
        Ok((tensor, orig_size))
    }

    /// Encode an image file through RepViT + FPN neck and cache features in state.
    pub fn encode_image_path<P: AsRef<Path>>(&mut self, path: P) -> Result<()> {
        let model = self
            .model
            .as_ref()
            .ok_or_else(|| EdgeTamError::InvalidState("model not loaded".into()))?;
        let (input, orig_size) = self.preprocess_image_path(path)?;
        let feats = model.encode_image(&input)?;
        self.cached_fpn_feats = Some(feats);
        self.orig_size = Some(orig_size);
        Ok(())
    }

    /// Segment objects on the currently encoded image using point/box prompts.
    pub fn segment_pvs(&self, params: &PvsParams) -> Result<SegmentationResult> {
        let model = self
            .model
            .as_ref()
            .ok_or_else(|| EdgeTamError::InvalidState("model not loaded".into()))?;
        let fpn_feats = self
            .cached_fpn_feats
            .as_ref()
            .ok_or_else(|| EdgeTamError::InvalidState("image not encoded".into()))?;

        let dec_out = model.segment_pvs(fpn_feats, params)?;
        let ious = dec_out.iou_pred.squeeze(0)?.to_vec1::<f32>()?;
        let obj_logit = dec_out.obj_score.flatten_all()?.to_vec1::<f32>()?[0];
        let obj_score = 1.0 / (1.0 + (-obj_logit).exp());

        let (_, n_masks, mh, mw) = dec_out.masks.dims4()?;
        let indices: Vec<usize> = if params.multimask && n_masks > 1 {
            (1..n_masks).collect()
        } else {
            vec![0]
        };

        let mut detections = Vec::with_capacity(indices.len());
        for idx in indices {
            let logits = dec_out
                .masks
                .narrow(1, idx, 1)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let mut bin_mask = vec![0u8; mh * mw];
            let (mut min_x, mut min_y, mut max_x, mut max_y) = (mw, mh, 0usize, 0usize);
            let mut has_fg = false;
            for (p, &v) in logits.iter().enumerate() {
                if v > 0.0 {
                    bin_mask[p] = 255;
                    let y = p / mw;
                    let x = p % mw;
                    min_x = min_x.min(x);
                    min_y = min_y.min(y);
                    max_x = max_x.max(x);
                    max_y = max_y.max(y);
                    has_fg = true;
                }
            }

            let bbox = if has_fg {
                BoundingBox {
                    x0: min_x as f32,
                    y0: min_y as f32,
                    x1: (max_x + 1) as f32,
                    y1: (max_y + 1) as f32,
                }
            } else {
                BoundingBox::default()
            };

            let iou_score = ious[idx];
            detections.push(Detection {
                bbox,
                score: iou_score * obj_score,
                iou_score,
                instance_id: None,
                mask: Mask {
                    width: mw as u32,
                    height: mh as u32,
                    iou_score,
                    obj_score,
                    instance_id: None,
                    data: bin_mask,
                },
            });
        }

        Ok(SegmentationResult { detections })
    }
}
