use candle_core::{DType, Device, Module, Tensor};
use candle_nn::{layer_norm, linear, ops, LayerNorm, LayerNormConfig, Linear, VarBuilder};
use tracing::debug;

use crate::error::Result;
use crate::model::EdgeTamHyperParams;

/// Compute 2D axial RoPE `(cos, sin)` tables `[N, D/2]` for a `(H, W)` spatial grid.
pub fn compute_axial_rope(
    h: usize,
    w: usize,
    dim: usize,
    theta: f32,
    device: &Device,
    dtype: DType,
) -> Result<(Tensor, Tensor)> {
    let half = dim / 2;
    let quarter = dim / 4;
    let mut freqs_x = Vec::with_capacity(quarter);
    for i in 0..quarter {
        let exp = (2 * i) as f32 / (half as f32);
        freqs_x.push(1.0 / theta.powf(exp));
    }

    let n = h * w;
    let mut cos_vec = Vec::with_capacity(n * half);
    let mut sin_vec = Vec::with_capacity(n * half);

    for row in 0..h {
        for col in 0..w {
            for &fx in &freqs_x {
                let angle = (col as f32) * fx;
                cos_vec.push(angle.cos());
                sin_vec.push(angle.sin());
            }
            for &fy in &freqs_x {
                let angle = (row as f32) * fy;
                cos_vec.push(angle.cos());
                sin_vec.push(angle.sin());
            }
        }
    }

    let cos = Tensor::from_vec(cos_vec, (n, half), device)?.to_dtype(dtype)?;
    let sin = Tensor::from_vec(sin_vec, (n, half), device)?.to_dtype(dtype)?;
    Ok((cos, sin))
}

/// Apply complex-paired rotary encoding to `[B, N, D]` using `cos, sin: [N, D/2]`.
pub fn apply_rope(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    let (b, n, d) = x.dims3()?;
    let half = d / 2;
    let x_pairs = x.reshape((b, n, half, 2))?;
    let x_re = x_pairs.narrow(3, 0, 1)?.squeeze(3)?; // [B, N, half]
    let x_im = x_pairs.narrow(3, 1, 1)?.squeeze(3)?; // [B, N, half]

    let cos = cos.unsqueeze(0)?; // [1, N, half]
    let sin = sin.unsqueeze(0)?;

    let out_re = (x_re.broadcast_mul(&cos)? - x_im.broadcast_mul(&sin)?)?;
    let out_im = (x_re.broadcast_mul(&sin)? + x_im.broadcast_mul(&cos)?)?;

    let stacked = Tensor::stack(&[&out_re, &out_im], 3)?; // [B, N, half, 2]
    Ok(stacked.reshape((b, n, d))?)
}

/// Single Memory Attention layer: RoPE self-attention -> RoPE cross-attention -> ReLU FFN.
#[derive(Debug)]
pub struct MemoryAttentionLayer {
    sa_q: Linear,
    sa_k: Linear,
    sa_v: Linear,
    sa_out: Linear,
    norm1: LayerNorm,
    ca_q: Linear,
    ca_k: Linear,
    ca_v: Linear,
    ca_out: Linear,
    norm2: LayerNorm,
    linear1: Linear,
    linear2: Linear,
    norm3: LayerNorm,
    dim: usize,
}

impl MemoryAttentionLayer {
    pub fn load(vb: VarBuilder, d_model: usize, mem_dim: usize, ffn_dim: usize) -> Result<Self> {
        let ln_cfg = LayerNormConfig::default();
        Ok(Self {
            sa_q: linear(d_model, d_model, vb.pp("sa.q_proj"))?,
            sa_k: linear(d_model, d_model, vb.pp("sa.k_proj"))?,
            sa_v: linear(d_model, d_model, vb.pp("sa.v_proj"))?,
            sa_out: linear(d_model, d_model, vb.pp("sa.out_proj"))?,
            norm1: layer_norm(d_model, ln_cfg, vb.pp("norm1"))?,
            ca_q: linear(d_model, d_model, vb.pp("ca.q_proj"))?,
            ca_k: linear(mem_dim, d_model, vb.pp("ca.k_proj"))?,
            ca_v: linear(mem_dim, d_model, vb.pp("ca.v_proj"))?,
            ca_out: linear(d_model, d_model, vb.pp("ca.out_proj"))?,
            norm2: layer_norm(d_model, ln_cfg, vb.pp("norm2"))?,
            linear1: linear(d_model, ffn_dim, vb.pp("linear1"))?,
            linear2: linear(ffn_dim, d_model, vb.pp("linear2"))?,
            norm3: layer_norm(d_model, ln_cfg, vb.pp("norm3"))?,
            dim: d_model,
        })
    }

    fn attn(&self, q: &Tensor, k: &Tensor, v: &Tensor) -> Result<Tensor> {
        let scale = 1.0 / (self.dim as f64).sqrt();
        let scores = (q.matmul(&k.transpose(1, 2)?.contiguous()?)? * scale)?;
        let probs = ops::softmax_last_dim(&scores)?;
        Ok(probs.matmul(&v.contiguous()?)?)
    }

    pub fn forward(
        &self,
        mut x: Tensor,
        prompt: &Tensor,
        prompt_pos: &Tensor,
        rope_q: &(Tensor, Tensor),
        rope_k: Option<&(Tensor, Tensor)>,
        num_obj_ptr_tokens: usize,
    ) -> Result<Tensor> {
        // 1. Self-attention with RoPE
        let x_n = self.norm1.forward(&x)?;
        let q = apply_rope(&self.sa_q.forward(&x_n)?, &rope_q.0, &rope_q.1)?;
        let k = apply_rope(&self.sa_k.forward(&x_n)?, &rope_q.0, &rope_q.1)?;
        let v = self.sa_v.forward(&x_n)?;
        let sa = self.sa_out.forward(&self.attn(&q, &k, &v)?)?;
        x = (&x + &sa)?;

        // 2. Cross-attention to memory bank
        let x_n = self.norm2.forward(&x)?;
        let q = apply_rope(&self.ca_q.forward(&x_n)?, &rope_q.0, &rope_q.1)?;
        let kv_with_pos = (prompt + prompt_pos)?;
        let mut k = self.ca_k.forward(&kv_with_pos)?;
        let v = self.ca_v.forward(prompt)?;

        let m_total = prompt.dim(1)?;
        let m_spatial = m_total.saturating_sub(num_obj_ptr_tokens);
        if let (Some((rk_cos, rk_sin)), true) = (rope_k, m_spatial > 0) {
            let k_spatial = apply_rope(&k.narrow(1, 0, m_spatial)?, rk_cos, rk_sin)?;
            k = if num_obj_ptr_tokens > 0 {
                let k_ptr = k.narrow(1, m_spatial, num_obj_ptr_tokens)?;
                Tensor::cat(&[&k_spatial, &k_ptr], 1)?
            } else {
                k_spatial
            };
        }

        let ca = self.ca_out.forward(&self.attn(&q, &k, &v)?)?;
        x = (&x + &ca)?;

        // 3. FFN (ReLU)
        let x_n = self.norm3.forward(&x)?;
        let ffn = self.linear1.forward(&x_n)?.relu()?;
        let ffn = self.linear2.forward(&ffn)?;
        Ok((&x + &ffn)?)
    }
}

/// EdgeTAM Memory Attention stack conditioning current frame features on past memory slots.
#[derive(Debug)]
pub struct MemoryAttention {
    layers: Vec<MemoryAttentionLayer>,
    norm: LayerNorm,
}

impl MemoryAttention {
    pub fn load(vb: VarBuilder, hp: &EdgeTamHyperParams) -> Result<Self> {
        let mut layers = Vec::with_capacity(hp.mem_attn_layers);
        for i in 0..hp.mem_attn_layers {
            layers.push(MemoryAttentionLayer::load(
                vb.pp(format!("layers.{i}")),
                hp.neck_dim,
                hp.mem_out_dim,
                hp.mem_attn_ffn_dim,
            )?);
        }
        let norm = layer_norm(hp.neck_dim, LayerNormConfig::default(), vb.pp("norm"))?;
        debug!(layers = layers.len(), "loaded MemoryAttention");
        Ok(Self { layers, norm })
    }

    /// Condition `curr_feats` `[B, D, H, W]` with `curr_pos` `[B, D, H, W]` on memory prompt.
    pub fn forward(
        &self,
        curr_feats: &Tensor,
        curr_pos: &Tensor,
        prompt: &Tensor,
        prompt_pos: &Tensor,
        rope_k: Option<&(Tensor, Tensor)>,
        num_obj_ptr_tokens: usize,
    ) -> Result<Tensor> {
        let (b, d, h, w) = curr_feats.dims4()?;
        let curr_tokens = curr_feats
            .reshape((b, d, h * w))?
            .transpose(1, 2)?
            .contiguous()?;
        let src_pos = curr_pos
            .reshape((b, d, h * w))?
            .transpose(1, 2)?
            .contiguous()?;

        let rope_q = compute_axial_rope(h, w, d, 10000.0, curr_feats.device(), curr_feats.dtype())?;
        let mut x = (&curr_tokens + (&src_pos * 0.1)?)?;

        for layer in &self.layers {
            x = layer.forward(x, prompt, prompt_pos, &rope_q, rope_k, num_obj_ptr_tokens)?;
        }

        let x = self.norm.forward(&x)?;
        Ok(x.transpose(1, 2)?.contiguous()?.reshape((b, d, h, w))?)
    }
}
