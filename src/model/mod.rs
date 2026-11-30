pub mod fpn;
pub mod mask_decoder;
pub mod memory_attention;
pub mod memory_encoder;
pub mod perceiver;
pub mod prompt_encoder;
pub mod repvit;

use std::path::Path;

use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use tracing::info;

use crate::error::{EdgeTamError, Result};
use crate::model::fpn::FpnNeck;
use crate::model::repvit::RepViTBackbone;

/// EdgeTAM model hyperparameters matching `convert_edgetam_to_ggml.py`.
#[derive(Debug, Clone)]
pub struct EdgeTamHyperParams {
    pub img_size: usize,
    pub neck_dim: usize,
    pub repvit_stages: Vec<usize>,
    pub repvit_channels: Vec<usize>,
    pub repvit_se_ratio_x100: usize,
    pub fpn_top_down_levels: Vec<usize>,
    pub scalp: usize,
}

impl Default for EdgeTamHyperParams {
    fn default() -> Self {
        Self {
            img_size: 1024,
            neck_dim: 256,
            repvit_stages: vec![2, 2, 14, 2],
            repvit_channels: vec![48, 96, 192, 384],
            repvit_se_ratio_x100: 25,
            fpn_top_down_levels: vec![2, 3],
            scalp: 1,
        }
    }
}

/// Core EdgeTAM model container holding all neural network sub-modules.
#[derive(Debug)]
pub struct EdgeTamModel {
    pub device: Device,
    pub dtype: DType,
    pub hparams: EdgeTamHyperParams,
    pub repvit: RepViTBackbone,
    pub fpn: FpnNeck,
}

impl EdgeTamModel {
    /// Load EdgeTAM weights from a `.safetensors` file using memory-mapped I/O.
    pub fn from_safetensors<P: AsRef<Path>>(
        path: P,
        device: &Device,
        dtype: DType,
        hparams: EdgeTamHyperParams,
    ) -> Result<Self> {
        let path_ref = path.as_ref();
        if !path_ref.exists() {
            return Err(EdgeTamError::ModelLoad(format!(
                "safetensors file not found: {}",
                path_ref.display()
            )));
        }

        info!(path = %path_ref.display(), ?device, ?dtype, "loading EdgeTAM safetensors weights");
        // Safety: the mmap stays immutable for the lifetime of `VarBuilder`.
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[path_ref], dtype, device)? };
        Self::from_var_builder(vb, hparams)
    }

    /// Construct `EdgeTamModel` from any `VarBuilder` (supports both safetensors and unit-test VarMaps).
    pub fn from_var_builder(vb: VarBuilder, hparams: EdgeTamHyperParams) -> Result<Self> {
        let device = vb.device().clone();
        let dtype = vb.dtype();
        let repvit = RepViTBackbone::load(vb.pp("repvit"), &hparams)?;
        let fpn = FpnNeck::load(vb.pp("fpn"), &hparams)?;
        Ok(Self {
            device,
            dtype,
            hparams,
            repvit,
            fpn,
        })
    }

    /// Encode preprocessed NCHW tensor `[B, 3, H, W]` through RepViT + FPN neck.
    pub fn encode_image(&self, input: &Tensor) -> Result<Vec<Tensor>> {
        let stages = self.repvit.forward(input)?;
        self.fpn.forward(&stages)
    }
}
