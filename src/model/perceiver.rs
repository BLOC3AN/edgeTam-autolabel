use candle_core::{Module, Tensor};
use candle_nn::{
    layer_norm, linear_no_bias, ops, LayerNorm, LayerNormConfig, Linear, VarBuilder,
};
use tracing::debug;

use crate::error::Result;
use crate::model::EdgeTamHyperParams;

/// Single Perceiver Resampler layer (cross-attn -> FFN -> self-attn -> FFN).
#[derive(Debug)]
pub struct PerceiverLayer {
    ca_norm_latents: LayerNorm,
    ca_norm_x: LayerNorm,
    ca_q: Linear,
    ca_kv: Linear,
    ca_out: Linear,
    ff_norm: LayerNorm,
    ff_fc1: Linear,
    ff_fc2: Linear,
    sa_norm: LayerNorm,
    sa_q: Linear,
    sa_kv: Linear,
    sa_out: Linear,
    sa_ff_norm: LayerNorm,
    sa_ff_fc1: Linear,
    sa_ff_fc2: Linear,
    dim: usize,
}

impl PerceiverLayer {
    pub fn load(vb: VarBuilder, dim: usize, ff_mult: usize) -> Result<Self> {
        let ln_cfg = LayerNormConfig::default();
        let ff_dim = dim * ff_mult;

        Ok(Self {
            ca_norm_latents: layer_norm(dim, ln_cfg, vb.pp("ca.norm_latents"))?,
            ca_norm_x: layer_norm(dim, ln_cfg, vb.pp("ca.norm_x"))?,
            ca_q: linear_no_bias(dim, dim, vb.pp("ca.q"))?,
            ca_kv: linear_no_bias(dim, dim * 2, vb.pp("ca.kv"))?,
            ca_out: linear_no_bias(dim, dim, vb.pp("ca.out"))?,
            ff_norm: layer_norm(dim, ln_cfg, vb.pp("ff.norm"))?,
            ff_fc1: linear_no_bias(dim, ff_dim, vb.pp("ff.fc1"))?,
            ff_fc2: linear_no_bias(ff_dim, dim, vb.pp("ff.fc2"))?,
            sa_norm: layer_norm(dim, ln_cfg, vb.pp("sa.norm"))?,
            sa_q: linear_no_bias(dim, dim, vb.pp("sa.q"))?,
            sa_kv: linear_no_bias(dim, dim * 2, vb.pp("sa.kv"))?,
            sa_out: linear_no_bias(dim, dim, vb.pp("sa.out"))?,
            sa_ff_norm: layer_norm(dim, ln_cfg, vb.pp("sa_ff.norm"))?,
            sa_ff_fc1: linear_no_bias(dim, ff_dim, vb.pp("sa_ff.fc1"))?,
            sa_ff_fc2: linear_no_bias(ff_dim, dim, vb.pp("sa_ff.fc2"))?,
            dim,
        })
    }

    fn single_head_attn(&self, q: &Tensor, k: &Tensor, v: &Tensor) -> Result<Tensor> {
        let scale = 1.0 / (self.dim as f64).sqrt();
        let scores = (q.matmul(&k.transpose(1, 2)?.contiguous()?)? * scale)?;
        let probs = ops::softmax_last_dim(&scores)?;
        Ok(probs.matmul(&v.contiguous()?)?)
    }

    /// Forward pass for `latents: [B, N_lat, D]`, `x: [B, N_x, D]`, optional `pos: [B, N_x, D]`.
    pub fn forward(&self, latents: Tensor, x: &Tensor, pos: Option<&Tensor>) -> Result<Tensor> {
        // Cross-attention
        let lat_n = self.ca_norm_latents.forward(&latents)?;
        let x_n = self.ca_norm_x.forward(x)?;
        let q = self.ca_q.forward(&lat_n)?;
        let kv = self.ca_kv.forward(&x_n)?;
        let k_raw = kv.narrow(2, 0, self.dim)?;
        let v_raw = kv.narrow(2, self.dim, self.dim)?;
        let (k, v) = if let Some(p) = pos {
            ((&k_raw + p)?, (&v_raw + p)?)
        } else {
            (k_raw, v_raw)
        };
        let ca = self.ca_out.forward(&self.single_head_attn(&q, &k, &v)?)?;
        let latents = (&latents + &ca)?;

        // FFN after cross-attention
        let ff_in = self.ff_norm.forward(&latents)?;
        let ff = self.ff_fc1.forward(&ff_in)?.gelu_erf()?;
        let ff = self.ff_fc2.forward(&ff)?;
        let latents = (&latents + &ff)?;

        // Self-attention on latents
        let sa_in = self.sa_norm.forward(&latents)?;
        let sq = self.sa_q.forward(&sa_in)?;
        let skv = self.sa_kv.forward(&sa_in)?;
        let sk = skv.narrow(2, 0, self.dim)?;
        let sv = skv.narrow(2, self.dim, self.dim)?;
        let sa = self.sa_out.forward(&self.single_head_attn(&sq, &sk, &sv)?)?;
        let latents = (&latents + &sa)?;

        // FFN after self-attention
        let sff_in = self.sa_ff_norm.forward(&latents)?;
        let sff = self.sa_ff_fc1.forward(&sff_in)?.gelu_erf()?;
        let sff = self.sa_ff_fc2.forward(&sff)?;
        Ok((&latents + &sff)?)
    }
}

/// EdgeTAM Spatial Perceiver compressing `[B, D, H, W]` memory into compact latent tokens.
#[derive(Debug)]
pub struct PerceiverResampler {
    latents_1d: Tensor, // [N_1d, D]
    latents_2d: Tensor, // [N_2d, D]
    norm: LayerNorm,
    layers: Vec<PerceiverLayer>,
}

impl PerceiverResampler {
    pub fn load(vb: VarBuilder, hp: &EdgeTamHyperParams) -> Result<Self> {
        let pd = hp.perceiver_dim;
        let latents_1d = vb.get((hp.perceiver_n_latents_1d, pd), "latents")?;
        let latents_2d = vb.get((hp.perceiver_n_latents_2d, pd), "latents_2d")?;
        let norm = layer_norm(pd, LayerNormConfig::default(), vb.pp("norm"))?;

        let mut layers = Vec::with_capacity(hp.perceiver_depth);
        for i in 0..hp.perceiver_depth {
            layers.push(PerceiverLayer::load(
                vb.pp(format!("layers.{i}")),
                pd,
                hp.perceiver_ff_mult,
            )?);
        }

        debug!(
            dim = pd,
            depth = layers.len(),
            n_1d = hp.perceiver_n_latents_1d,
            n_2d = hp.perceiver_n_latents_2d,
            "loaded PerceiverResampler"
        );

        Ok(Self {
            latents_1d,
            latents_2d,
            norm,
            layers,
        })
    }

    /// Compress spatial memory `[B, D, H, W]` into 1D global latent tokens `[B, N_1d, D]`.
    pub fn forward_1d(&self, mem_feats: &Tensor, mem_pos: Option<&Tensor>) -> Result<Tensor> {
        let (b, d, h, w) = mem_feats.dims4()?;
        let x = mem_feats
            .reshape((b, d, h * w))?
            .transpose(1, 2)?
            .contiguous()?;
        let pos = match mem_pos {
            Some(p) => Some(p.reshape((b, d, h * w))?.transpose(1, 2)?.contiguous()?),
            None => None,
        };

        let n_lat = self.latents_1d.dim(0)?;
        let mut lat = self
            .latents_1d
            .unsqueeze(0)?
            .broadcast_as((b, n_lat, d))?
            .contiguous()?;

        for layer in &self.layers {
            lat = layer.forward(lat, &x, pos.as_ref())?;
        }
        Ok(self.norm.forward(&lat)?)
    }

    pub fn num_latents_2d(&self) -> usize {
        self.latents_2d.dim(0).unwrap_or(0)
    }
}
