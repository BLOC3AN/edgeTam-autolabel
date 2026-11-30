use std::path::Path;

use candle_core::Device;
use tracing::{info, warn};

use crate::config::EdgeTamConfig;
use crate::error::{EdgeTamError, Result};
use crate::model::EdgeTamModel;
use crate::types::{PvsParams, SegmentationResult};

/// High-level EdgeTAM inference engine encapsulating device, model, and state.
#[derive(Debug)]
pub struct EdgeTamEngine {
    pub config: EdgeTamConfig,
    pub model: EdgeTamModel,
}

impl EdgeTamEngine {
    /// Initialize the compute device (respecting `CUDA_VISIBLE_DEVICES`) and engine.
    pub fn new(config: EdgeTamConfig) -> Result<Self> {
        let device = Self::select_device(&config)?;
        let model = EdgeTamModel::new(device, config.img_size);
        Ok(Self { config, model })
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
                    warn!("EDGETAM_DEVICE=cuda requested but compiled without `cuda` feature; falling back to CPU");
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

    pub fn encode_image_path<P: AsRef<Path>>(&mut self, path: P) -> Result<()> {
        let _img = image::open(path.as_ref())?;
        Err(EdgeTamError::Unimplemented("encode_image_path"))
    }

    pub fn segment_pvs(&mut self, _params: &PvsParams) -> Result<SegmentationResult> {
        Err(EdgeTamError::Unimplemented("segment_pvs"))
    }
}
