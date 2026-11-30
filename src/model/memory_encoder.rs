use candle_core::{Module, Tensor};
use candle_nn::{
    conv2d, layer_norm, linear, Conv2d, Conv2dConfig, LayerNorm, LayerNormConfig, Linear,
    VarBuilder,
};
use tracing::debug;

use crate::error::Result;
use crate::model::prompt_encoder::layer_norm_2d;
use crate::model::EdgeTamHyperParams;

/// ConvNeXt block used in MemoryEncoder fuser (7x7 depthwise + LayerNorm2d + pointwise MLP + gamma).
#[derive(Debug)]
pub struct CxBlock {
    dwconv: Conv2d,
    norm: LayerNorm,
    pwconv1: Linear,
    pwconv2: Linear,
    gamma: Tensor, // [1, D, 1, 1]
}

impl CxBlock {
    pub fn load(vb: VarBuilder, dim: usize, mlp_dim: usize) -> Result<Self> {
        let dw_cfg = Conv2dConfig {
            padding: 3,
            stride: 1,
            dilation: 1,
            groups: dim,
            cudnn_fwd_algo: None,
        };
        let dwconv = conv2d(dim, dim, 7, dw_cfg, vb.pp("dwconv"))?;
        let norm = layer_norm(dim, LayerNormConfig::default(), vb.pp("norm"))?;
        let pwconv1 = linear(dim, mlp_dim, vb.pp("pwconv1"))?;
        let pwconv2 = linear(mlp_dim, dim, vb.pp("pwconv2"))?;
        let gamma = vb.get(dim, "gamma")?.reshape((1, dim, 1, 1))?;
        Ok(Self {
            dwconv,
            norm,
            pwconv1,
            pwconv2,
            gamma,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (b, c, h, w) = x.dims4()?;
        let residual = x;
        let out = self.dwconv.forward(x)?;
        let out = layer_norm_2d(&out, &self.norm)?;

        let out_bhwc = out.permute((0, 2, 3, 1))?.contiguous()?;
        let out_mlp = self.pwconv1.forward(&out_bhwc)?.gelu_erf()?;
        let out_mlp = self.pwconv2.forward(&out_mlp)?;
        let out_nchw = out_mlp
            .permute((0, 3, 1, 2))?
            .contiguous()?
            .reshape((b, c, h, w))?;

        let scaled = out_nchw.broadcast_mul(&self.gamma)?;
        Ok((residual + &scaled)?)
    }
}

/// EdgeTAM Memory Encoder: downsamples predicted mask, fuses with image features, projects to `mem_out_dim`.
#[derive(Debug)]
pub struct MemoryEncoder {
    ds_convs: Vec<Conv2d>,
    ds_norms: Vec<LayerNorm>,
    ds_out: Conv2d,
    pix_feat_proj: Conv2d,
    fuser: Vec<CxBlock>,
    out_proj: Conv2d,
    pub tpos_enc: Tensor, // [num_maskmem, mem_out_dim]
}

impl MemoryEncoder {
    pub fn load(vb: VarBuilder, hp: &EdgeTamHyperParams) -> Result<Self> {
        let d = hp.neck_dim;
        let md = hp.mem_out_dim;
        let ds_channels = [1usize, 4, 16, 64, d];
        let ds_indices = [0usize, 3, 6, 9];
        let norm_indices = [1usize, 4, 7, 10];

        let ds_cfg = Conv2dConfig {
            padding: 1,
            stride: 2,
            dilation: 1,
            groups: 1,
            cudnn_fwd_algo: None,
        };
        let pw_cfg = Conv2dConfig::default();
        let ln_cfg = LayerNormConfig::default();

        let mut ds_convs = Vec::with_capacity(4);
        let mut ds_norms = Vec::with_capacity(4);
        for s in 0..4 {
            ds_convs.push(conv2d(
                ds_channels[s],
                ds_channels[s + 1],
                3,
                ds_cfg,
                vb.pp(format!("ds.{}", ds_indices[s])),
            )?);
            ds_norms.push(layer_norm(
                ds_channels[s + 1],
                ln_cfg,
                vb.pp(format!("ds.{}", norm_indices[s])),
            )?);
        }
        let ds_out = conv2d(d, d, 1, pw_cfg, vb.pp("ds.12"))?;
        let pix_feat_proj = conv2d(d, d, 1, pw_cfg, vb.pp("pix_feat_proj"))?;

        let mut fuser = Vec::with_capacity(2);
        for i in 0..2 {
            fuser.push(CxBlock::load(vb.pp(format!("fuser.{i}")), d, d * 4)?);
        }

        let out_proj = conv2d(d, md, 1, pw_cfg, vb.pp("out_proj"))?;
        let tpos_enc = vb.get((hp.num_maskmem, 1, 1, md), "tpos_enc")?.reshape((hp.num_maskmem, md))?;

        debug!(neck_dim = d, mem_out_dim = md, "loaded MemoryEncoder");

        Ok(Self {
            ds_convs,
            ds_norms,
            ds_out,
            pix_feat_proj,
            fuser,
            out_proj,
            tpos_enc,
        })
    }

    /// Encode `(pix_feat [B, D, H, W], mask_probs [B, 1, H*4, W*4])` -> memory feature `[B, MD, H, W]`.
    pub fn forward(&self, pix_feat: &Tensor, mask_probs: &Tensor) -> Result<Tensor> {
        let mut m = mask_probs.clone();
        for (conv, norm) in self.ds_convs.iter().zip(self.ds_norms.iter()) {
            m = conv.forward(&m)?;
            m = layer_norm_2d(&m, norm)?.gelu_erf()?;
        }
        m = self.ds_out.forward(&m)?;

        let p = self.pix_feat_proj.forward(pix_feat)?;
        let mut h = (&p + &m)?;
        for blk in &self.fuser {
            h = blk.forward(&h)?;
        }
        Ok(self.out_proj.forward(&h)?)
    }
}
