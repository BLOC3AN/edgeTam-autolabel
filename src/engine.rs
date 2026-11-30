use std::path::Path;

use candle_core::{DType, Device, Tensor};
use image::imageops::FilterType;
use tracing::{debug, info};

use crate::config::EdgeTamConfig;
use crate::error::{EdgeTamError, Result};
use crate::model::{EdgeTamHyperParams, EdgeTamModel};
use crate::similar::{FindSimilarParams, SimilarFinder};
use crate::tracker::{decoder_output_to_detection, VisualTracker};
use crate::types::{Detection, PvsParams, SegmentationResult, VisualTrackParams};

const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];

/// High-level EdgeTAM inference engine encapsulating device, configuration, model, and tracker.
#[derive(Debug)]
pub struct EdgeTamEngine {
    pub config: EdgeTamConfig,
    pub device: Device,
    pub model: Option<EdgeTamModel>,
    pub cached_fpn_feats: Option<Vec<Tensor>>,
    pub orig_size: Option<(u32, u32)>,
    pub tracker: Option<VisualTracker>,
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
            tracker: None,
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

    /// Preprocess an in-memory `DynamicImage` into NCHW tensor `[1, 3, img_size, img_size]`.
    pub fn preprocess_dynamic_image(&self, dyn_img: image::DynamicImage) -> Result<(Tensor, (u32, u32))> {
        let img = dyn_img.to_rgb8();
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

    /// Load and preprocess an image file into NCHW tensor `[1, 3, img_size, img_size]`.
    pub fn preprocess_image_path<P: AsRef<Path>>(&self, path: P) -> Result<(Tensor, (u32, u32))> {
        self.preprocess_dynamic_image(image::open(path.as_ref())?)
    }

    /// Encode an in-memory image (PNG/JPEG bytes) through RepViT + FPN neck and cache features.
    pub fn encode_image_bytes(&mut self, bytes: &[u8]) -> Result<()> {
        let dyn_img = image::load_from_memory(bytes)?;
        let (input, orig_size) = self.preprocess_dynamic_image(dyn_img)?;
        let model = self
            .model
            .as_ref()
            .ok_or_else(|| EdgeTamError::InvalidState("model not loaded".into()))?;
        let feats = model.encode_image(&input)?;
        self.cached_fpn_feats = Some(feats);
        self.orig_size = Some(orig_size);
        Ok(())
    }

    /// Encode an image file through RepViT + FPN neck and cache features in state.
    pub fn encode_image_path<P: AsRef<Path>>(&mut self, path: P) -> Result<()> {
        let dyn_img = image::open(path.as_ref())?;
        let (input, orig_size) = self.preprocess_dynamic_image(dyn_img)?;
        let model = self
            .model
            .as_ref()
            .ok_or_else(|| EdgeTamError::InvalidState("model not loaded".into()))?;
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
        let (det, _) = decoder_output_to_detection(&dec_out, None, 16)?;
        Ok(SegmentationResult {
            detections: vec![det],
        })
    }


    /// Find objects similar to `params.exemplar_box` on the currently encoded image and snap via PVS.
    pub fn find_similar(&self, params: &FindSimilarParams) -> Result<Vec<(Detection, f32)>> {
        let model = self
            .model
            .as_ref()
            .ok_or_else(|| EdgeTamError::InvalidState("model not loaded".into()))?;
        let fpn_feats = self
            .cached_fpn_feats
            .as_ref()
            .ok_or_else(|| EdgeTamError::InvalidState("image not encoded".into()))?;

        let cands = SimilarFinder::find_candidates(&fpn_feats[2], model.hparams.img_size, params)?;
        let mut results = Vec::with_capacity(cands.len());
        for cand in cands {
            let pvs = PvsParams {
                pos_points: Vec::new(),
                neg_points: Vec::new(),
                bbox: Some(cand.bbox),
                multimask: false,
            };
            let dec_out = model.segment_pvs(fpn_feats, &pvs)?;
            let (det, _) = decoder_output_to_detection(&dec_out, None, 16)?;
            results.push((det, cand.cosine_score));
        }
        Ok(results)
    }

    /// Initialize or reset the visual tracker.
    pub fn init_tracker(&mut self, params: VisualTrackParams) {
        self.tracker = Some(VisualTracker::new(params));
    }

    /// Add a new tracked instance from PVS prompts on the currently encoded image.
    pub fn tracker_add_instance(&mut self, pvs_params: &PvsParams) -> Result<Detection> {
        let model = self
            .model
            .as_ref()
            .ok_or_else(|| EdgeTamError::InvalidState("model not loaded".into()))?;
        let fpn_feats = self
            .cached_fpn_feats
            .as_ref()
            .ok_or_else(|| EdgeTamError::InvalidState("image not encoded".into()))?;
        let tracker = self
            .tracker
            .as_mut()
            .ok_or_else(|| EdgeTamError::InvalidState("tracker not initialized".into()))?;

        tracker.add_instance(model, fpn_feats, pvs_params)
    }

    /// Encode the next frame from raw bytes and propagate all tracked instances.
    pub fn propagate_frame_bytes(&mut self, bytes: &[u8]) -> Result<SegmentationResult> {
        self.encode_image_bytes(bytes)?;
        let model = self
            .model
            .as_ref()
            .ok_or_else(|| EdgeTamError::InvalidState("model not loaded".into()))?;
        let fpn_feats = self
            .cached_fpn_feats
            .as_ref()
            .ok_or_else(|| EdgeTamError::InvalidState("image not encoded".into()))?;
        let tracker = self
            .tracker
            .as_mut()
            .ok_or_else(|| EdgeTamError::InvalidState("tracker not initialized".into()))?;

        tracker.propagate_frame(model, fpn_feats)
    }

    /// Encode the next frame and propagate all tracked instances.
    pub fn propagate_frame_path<P: AsRef<Path>>(&mut self, path: P) -> Result<SegmentationResult> {
        self.encode_image_path(path)?;
        let model = self
            .model
            .as_ref()
            .ok_or_else(|| EdgeTamError::InvalidState("model not loaded".into()))?;
        let fpn_feats = self
            .cached_fpn_feats
            .as_ref()
            .ok_or_else(|| EdgeTamError::InvalidState("image not encoded".into()))?;
        let tracker = self
            .tracker
            .as_mut()
            .ok_or_else(|| EdgeTamError::InvalidState("tracker not initialized".into()))?;

        tracker.propagate_frame(model, fpn_feats)
    }
}
