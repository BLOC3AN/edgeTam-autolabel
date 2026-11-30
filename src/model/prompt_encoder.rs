use std::f32::consts::PI;

use candle_core::{Device, Module, Tensor};
use candle_nn::{conv2d, layer_norm, Conv2d, Conv2dConfig, LayerNorm, LayerNormConfig, VarBuilder};
use tracing::debug;

use crate::error::Result;
use crate::model::EdgeTamHyperParams;
use crate::types::PvsParams;

/// Apply 2D LayerNorm over channel dim `C` for NCHW tensor `[B, C, H, W]`.
pub fn layer_norm_2d(x: &Tensor, norm: &LayerNorm) -> Result<Tensor> {
    let x_bhwc = x.permute((0, 2, 3, 1))?.contiguous()?;
    let normed = norm.forward(&x_bhwc)?;
    Ok(normed.permute((0, 3, 1, 2))?.contiguous()?)
}

/// SAM Prompt Encoder: Fourier positional encoding for points/boxes + mask downscaling.
#[derive(Debug)]
pub struct SamPromptEncoder {
    pe_gaussian: Tensor,        // [2, 128]
    point_embeds: Vec<Tensor>,  // 4 x [1, 256]: neg, pos, box_tl, box_br
    not_a_point_embed: Tensor,  // [1, 256]
    no_mask_embed: Tensor,      // [1, 256]
    mask_ds_conv0: Conv2d,      // 1 -> 4, k=2, s=2
    mask_ds_norm0: LayerNorm,   // 4
    mask_ds_conv1: Conv2d,      // 4 -> 16, k=2, s=2
    mask_ds_norm1: LayerNorm,   // 16
    mask_ds_conv2: Conv2d,      // 16 -> D, k=1
    embed_dim: usize,
}

impl SamPromptEncoder {
    pub fn load(vb: VarBuilder, hp: &EdgeTamHyperParams) -> Result<Self> {
        let d = hp.sam_embed_dim;
        let num_pos_feats = d / 2;

        let pe_gaussian = vb.get((2, num_pos_feats), "pe_gaussian")?;
        let mut point_embeds = Vec::with_capacity(4);
        for i in 0..4 {
            point_embeds.push(vb.get((1, d), &format!("point_embeddings.{i}.weight"))?);
        }
        let not_a_point_embed = vb.get((1, d), "not_a_point_embed.weight")?;
        let no_mask_embed = vb.get((1, d), "no_mask_embed.weight")?;

        let ds_cfg = Conv2dConfig {
            padding: 0,
            stride: 2,
            dilation: 1,
            groups: 1,
            cudnn_fwd_algo: None,
        };
        let pw_cfg = Conv2dConfig::default();
        let ln_cfg = LayerNormConfig::default();

        let mask_ds_conv0 = conv2d(1, 4, 2, ds_cfg, vb.pp("mask_ds.0"))?;
        let mask_ds_norm0 = layer_norm(4, ln_cfg, vb.pp("mask_ds.1"))?;
        let mask_ds_conv1 = conv2d(4, 16, 2, ds_cfg, vb.pp("mask_ds.3"))?;
        let mask_ds_norm1 = layer_norm(16, ln_cfg, vb.pp("mask_ds.4"))?;
        let mask_ds_conv2 = conv2d(16, d, 1, pw_cfg, vb.pp("mask_ds.6"))?;

        debug!(embed_dim = d, "loaded SAM prompt encoder");

        Ok(Self {
            pe_gaussian,
            point_embeds,
            not_a_point_embed,
            no_mask_embed,
            mask_ds_conv0,
            mask_ds_norm0,
            mask_ds_conv1,
            mask_ds_norm1,
            mask_ds_conv2,
            embed_dim: d,
        })
    }

    /// Random Fourier positional encoding for normalized coordinates `[N, 2]` in `[0, 1]`.
    fn pe_encode_coords(&self, coords_norm: &Tensor) -> Result<Tensor> {
        // Map [0, 1] -> [-1, 1]
        let scaled = ((coords_norm * 2.0)? - 1.0)?;
        let proj = scaled.matmul(&self.pe_gaussian)?; // [N, 128]
        let angles = (proj * (2.0 * PI as f64))?;
        let sin = angles.sin()?;
        let cos = angles.cos()?;
        Ok(Tensor::cat(&[&sin, &cos], 1)?) // [N, 256]
    }

    /// Encode point and box prompts into sparse token embeddings `[1, N_pts, D]`.
    pub fn encode_sparse(&self, params: &PvsParams, img_size: usize) -> Result<Tensor> {
        let device = self.pe_gaussian.device();
        let dtype = self.pe_gaussian.dtype();
        let img_f = img_size as f32;

        let mut coords: Vec<f32> = Vec::new();
        let mut labels: Vec<i32> = Vec::new();

        if let Some(b) = params.bbox {
            coords.push((b.x0 + 0.5) / img_f);
            coords.push((b.y0 + 0.5) / img_f);
            labels.push(2);
            coords.push((b.x1 + 0.5) / img_f);
            coords.push((b.y1 + 0.5) / img_f);
            labels.push(3);
        }

        for pt in &params.pos_points {
            coords.push((pt.x + 0.5) / img_f);
            coords.push((pt.y + 0.5) / img_f);
            labels.push(1);
        }

        for pt in &params.neg_points {
            coords.push((pt.x + 0.5) / img_f);
            coords.push((pt.y + 0.5) / img_f);
            labels.push(0);
        }

        // Trailing padding token (matches official SAM2 image predictor)
        coords.push(0.0);
        coords.push(0.0);
        labels.push(-1);

        let n_pts = labels.len();
        let coords_t = Tensor::from_vec(coords, (n_pts, 2), device)?.to_dtype(dtype)?;
        let pe_all = self.pe_encode_coords(&coords_t)?; // [N_pts, D]

        let mut tokens = Vec::with_capacity(n_pts);
        for (i, &lbl) in labels.iter().enumerate() {
            let tok = if lbl < 0 {
                self.not_a_point_embed.clone()
            } else {
                let pe_row = pe_all.narrow(0, i, 1)?;
                (&pe_row + &self.point_embeds[lbl as usize])?
            };
            tokens.push(tok);
        }

        let refs: Vec<&Tensor> = tokens.iter().collect();
        let stacked = Tensor::cat(&refs, 0)?; // [N_pts, D]
        Ok(stacked.unsqueeze(0)?) // [1, N_pts, D]
    }

    /// Compute dense 2D positional encoding `[1, D, H, W]` for feature grid `(H, W)`.
    pub fn dense_pe(&self, feat_h: usize, feat_w: usize) -> Result<Tensor> {
        let device = self.pe_gaussian.device();
        let dtype = self.pe_gaussian.dtype();
        let mut coords = Vec::with_capacity(feat_h * feat_w * 2);
        for row in 0..feat_h {
            let y_norm = (row as f32 + 0.5) / feat_h as f32;
            for col in 0..feat_w {
                let x_norm = (col as f32 + 0.5) / feat_w as f32;
                coords.push(x_norm);
                coords.push(y_norm);
            }
        }
        let coords_t = Tensor::from_vec(coords, (feat_h * feat_w, 2), device)?.to_dtype(dtype)?;
        let pe = self.pe_encode_coords(&coords_t)?; // [H*W, D]
        let pe_hwc = pe.reshape((feat_h, feat_w, self.embed_dim))?;
        Ok(pe_hwc.permute((2, 0, 1))?.unsqueeze(0)?.contiguous()?) // [1, D, H, W]
    }

    /// Broadcast `no_mask_embed` `[1, D]` to `[1, D, H, W]`.
    pub fn no_mask_dense(&self, feat_h: usize, feat_w: usize) -> Result<Tensor> {
        let base = self.no_mask_embed.reshape((1, self.embed_dim, 1, 1))?;
        Ok(base.broadcast_as((1, self.embed_dim, feat_h, feat_w))?.contiguous()?)
    }

    /// Encode a dense mask prompt `[B, 1, H_mask, W_mask]` -> `[B, D, H_mask/4, W_mask/4]`.
    pub fn encode_mask(&self, mask: &Tensor) -> Result<Tensor> {
        let h = self.mask_ds_conv0.forward(mask)?;
        let h = layer_norm_2d(&h, &self.mask_ds_norm0)?.gelu_erf()?;
        let h = self.mask_ds_conv1.forward(&h)?;
        let h = layer_norm_2d(&h, &self.mask_ds_norm1)?.gelu_erf()?;
        Ok(self.mask_ds_conv2.forward(&h)?)
    }

    pub fn device(&self) -> &Device {
        self.pe_gaussian.device()
    }
}
