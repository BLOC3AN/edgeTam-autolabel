pub mod fpn;
pub mod mask_decoder;
pub mod memory_attention;
pub mod memory_encoder;
pub mod perceiver;
pub mod prompt_encoder;
pub mod repvit;

use candle_core::Device;

/// Core EdgeTAM model container holding all sub-modules.
#[derive(Debug)]
pub struct EdgeTamModel {
    pub device: Device,
    pub img_size: usize,
}

impl EdgeTamModel {
    pub fn new(device: Device, img_size: usize) -> Self {
        Self { device, img_size }
    }
}
