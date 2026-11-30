use std::path::Path;

use candle_core::{DType, Device, Tensor};
use image::imageops::FilterType;
use tracing::{debug, info};

use crate::config::EdgeTamConfig;
use crate::error::{EdgeTamError, Result};
use crate::model::{EdgeTamHyperParams, EdgeTamModel};
use crate::types::{PvsParams, SegmentationResult};

const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];

/// High-level EdgeTAM inference engine encapsulating device, configuration, and loaded model.
#[derive(Debug)]
pub struct EdgeTamEngine {
    pub config: EdgeTamConfig,
    pub device: Device,
    pub model: Option<EdgeTamModel>,
}

impl EdgeTamEngine {
    /// Initialize the compute device (respecting `CUDA_VISIBLE_DEVICES`).
    pub fn new(config: EdgeTamConfig) -> Result<Self> {
        let device = Self::select_device(&config)?;
        Ok(Self {
            config,
            device,
            model: None,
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
    pub fn preprocess_image_path<P: AsRef<Path>>(&self, path: P) -> Result<Tensor> {
        let img = image::open(path.as_ref())?.to_rgb8();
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
        debug!(shape = ?tensor.dims(), "preprocessed image tensor");
        Ok(tensor)
    }

    /// Encode an image file through RepViT + FPN neck, returning 3 multi-scale FPN feature maps.
    pub fn encode_image_path<P: AsRef<Path>>(&self, path: P) -> Result<Vec<Tensor>> {
        let model = self
            .model
            .as_ref()
            .ok_or_else(|| EdgeTamError::InvalidState("model not loaded".into()))?;
        let input = self.preprocess_image_path(path)?;
        model.encode_image(&input)
    }

    pub fn segment_pvs(&mut self, _params: &PvsParams) -> Result<SegmentationResult> {
        Err(EdgeTamError::Unimplemented("segment_pvs"))
    }
}
