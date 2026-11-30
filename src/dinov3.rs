use std::f64::consts::PI;
use std::path::Path;

use candle_core::{DType, Device, Module, Tensor};
use candle_nn::{conv2d, layer_norm, linear, linear_no_bias, Conv2d, Conv2dConfig, LayerNorm, Linear, VarBuilder};
use tracing::{debug, info};

use crate::error::{EdgeTamError, Result};

/// Configuration for DINOv3 Vision Transformer (default: `dinov3-vits16-pretrain-lvd1689m`).
#[derive(Debug, Clone)]
pub struct DinoV3Config {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_heads: usize,
    pub num_layers: usize,
    pub num_register_tokens: usize,
    pub patch_size: usize,
    pub rope_theta: f64,
    pub layer_norm_eps: f64,
}

impl Default for DinoV3Config {
    fn default() -> Self {
        Self {
            hidden_size: 384,
            intermediate_size: 1536,
            num_heads: 6,
            num_layers: 12,
            num_register_tokens: 4,
            patch_size: 16,
            rope_theta: 100.0,
            layer_norm_eps: 1e-5,
        }
    }
}

/// Build 2D Axial RoPE `(cos, sin)` tensors of shape `[1, 1, gh * gw, head_dim]`.
/// Matches `DINOv3ViTRopePositionEmbedding`:
/// normalized coords in `[-1, 1]`, `inv_freq = theta^(-k / (head_dim/4))`, `angles = 2*pi * coords * inv_freq`.
fn build_2d_rope(
    gh: usize,
    gw: usize,
    head_dim: usize,
    theta: f64,
    device: &Device,
) -> Result<(Tensor, Tensor)> {
    let quarter = head_dim / 4;
    let half = head_dim / 2;
    let inv_freq: Vec<f64> = (0..quarter)
        .map(|k| 1.0 / theta.powf(k as f64 / quarter as f64))
        .collect();

    let n_patches = gh * gw;
    let mut cos_buf = Vec::with_capacity(n_patches * head_dim);
    let mut sin_buf = Vec::with_capacity(n_patches * head_dim);

    for y in 0..gh {
        let cy = ((y as f64 + 0.5) / gh as f64) * 2.0 - 1.0;
        for x in 0..gw {
            let cx = ((x as f64 + 0.5) / gw as f64) * 2.0 - 1.0;
            let mut half_angles = Vec::with_capacity(half);
            for &f in &inv_freq {
                half_angles.push(2.0 * PI * cy * f);
            }
            for &f in &inv_freq {
                half_angles.push(2.0 * PI * cx * f);
            }
            // Tile [half_angles, half_angles] -> head_dim
            for _ in 0..2 {
                for &a in &half_angles {
                    cos_buf.push(a.cos() as f32);
                    sin_buf.push(a.sin() as f32);
                }
            }
        }
    }

    let cos = Tensor::from_vec(cos_buf, (1, 1, n_patches, head_dim), device)?;
    let sin = Tensor::from_vec(sin_buf, (1, 1, n_patches, head_dim), device)?;
    Ok((cos, sin))
}

fn apply_2d_rope(
    x: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    prefix_tokens: usize,
) -> Result<Tensor> {
    let (_, _, seq_len, head_dim) = x.dims4()?;
    let n_patches = seq_len.saturating_sub(prefix_tokens);
    let half = head_dim / 2;

    let prefix = x.narrow(2, 0, prefix_tokens)?;
    let patches = x.narrow(2, prefix_tokens, n_patches)?;

    let p1 = patches.narrow(3, 0, half)?;
    let p2 = patches.narrow(3, half, half)?;
    let rot_half = Tensor::cat(&[&p2.neg()?, &p1], 3)?;
    let patches_rot = (patches.broadcast_mul(cos)? + rot_half.broadcast_mul(sin)?)?;

    Ok(Tensor::cat(&[&prefix, &patches_rot], 2)?)
}

struct DinoV3Attention {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    num_heads: usize,
    head_dim: usize,
    scale: f64,
}

impl DinoV3Attention {
    fn load(cfg: &DinoV3Config, vb: VarBuilder) -> Result<Self> {
        let d = cfg.hidden_size;
        let head_dim = d / cfg.num_heads;
        Ok(Self {
            q_proj: linear_no_bias(d, d, vb.pp("q_proj"))?,
            k_proj: linear_no_bias(d, d, vb.pp("k_proj"))?,
            v_proj: linear_no_bias(d, d, vb.pp("v_proj"))?,
            o_proj: linear(d, d, vb.pp("o_proj"))?,
            num_heads: cfg.num_heads,
            head_dim,
            scale: (head_dim as f64).powf(-0.5),
        })
    }

    fn forward(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        prefix_tokens: usize,
    ) -> Result<Tensor> {
        let (b, seq_len, d) = x.dims3()?;
        let q = self
            .q_proj
            .forward(x)?
            .reshape((b, seq_len, self.num_heads, self.head_dim))?
            .transpose(1, 2)?;
        let k = self
            .k_proj
            .forward(x)?
            .reshape((b, seq_len, self.num_heads, self.head_dim))?
            .transpose(1, 2)?;
        let v = self
            .v_proj
            .forward(x)?
            .reshape((b, seq_len, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;

        let q = apply_2d_rope(&q, cos, sin, prefix_tokens)?.contiguous()?;
        let k = apply_2d_rope(&k, cos, sin, prefix_tokens)?;
        let kt = k.transpose(2, 3)?.contiguous()?;

        let attn = (q.matmul(&kt)? * self.scale)?;
        let attn = candle_nn::ops::softmax_last_dim(&attn)?;
        let out = attn
            .matmul(&v)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, seq_len, d))?;
        Ok(self.o_proj.forward(&out)?)
    }
}

struct DinoV3Mlp {
    up_proj: Linear,
    down_proj: Linear,
}

impl DinoV3Mlp {
    fn load(cfg: &DinoV3Config, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            up_proj: linear(cfg.hidden_size, cfg.intermediate_size, vb.pp("up_proj"))?,
            down_proj: linear(cfg.intermediate_size, cfg.hidden_size, vb.pp("down_proj"))?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = self.up_proj.forward(x)?.gelu_erf()?;
        Ok(self.down_proj.forward(&h)?)
    }
}

struct DinoV3Block {
    norm1: LayerNorm,
    attention: DinoV3Attention,
    layer_scale1: Tensor,
    norm2: LayerNorm,
    mlp: DinoV3Mlp,
    layer_scale2: Tensor,
}

impl DinoV3Block {
    fn load(cfg: &DinoV3Config, vb: VarBuilder) -> Result<Self> {
        let d = cfg.hidden_size;
        let ln_cfg = candle_nn::LayerNormConfig {
            eps: cfg.layer_norm_eps,
            ..Default::default()
        };
        Ok(Self {
            norm1: layer_norm(d, ln_cfg, vb.pp("norm1"))?,
            attention: DinoV3Attention::load(cfg, vb.pp("attention"))?,
            layer_scale1: vb.pp("layer_scale1").get(d, "lambda1")?,
            norm2: layer_norm(d, ln_cfg, vb.pp("norm2"))?,
            mlp: DinoV3Mlp::load(cfg, vb.pp("mlp"))?,
            layer_scale2: vb.pp("layer_scale2").get(d, "lambda1")?,
        })
    }

    fn forward(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        prefix_tokens: usize,
    ) -> Result<Tensor> {
        let h = self.norm1.forward(x)?;
        let attn = self.attention.forward(&h, cos, sin, prefix_tokens)?;
        let x = (x + attn.broadcast_mul(&self.layer_scale1)?)?;

        let h2 = self.norm2.forward(&x)?;
        let mlp = self.mlp.forward(&h2)?;
        Ok((x + mlp.broadcast_mul(&self.layer_scale2)?)?)
    }
}

/// Pure Rust Candle implementation of DINOv3 ViT-S/16 (`dinov3-vits16-pretrain-lvd1689m`).
pub struct DinoV3VitS16 {
    pub cfg: DinoV3Config,
    pub device: Device,
    patch_embed: Conv2d,
    cls_token: Tensor,
    register_tokens: Tensor,
    layers: Vec<DinoV3Block>,
    norm: LayerNorm,
}

impl DinoV3VitS16 {
    /// Load DINOv3 ViT-S/16 weights from a memory-mapped `.safetensors` file.
    pub fn load(path: &Path, device: &Device) -> Result<Self> {
        info!(path = %path.display(), ?device, "loading DINOv3 ViT-S/16 safetensors weights");
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[path], DType::F32, device)? };
        Self::from_vb(DinoV3Config::default(), vb, device)
    }

    pub fn from_vb(cfg: DinoV3Config, vb: VarBuilder, device: &Device) -> Result<Self> {
        let emb_vb = vb.pp("embeddings");
        let conv_cfg = Conv2dConfig {
            stride: cfg.patch_size,
            ..Default::default()
        };
        let patch_embed = conv2d(
            3,
            cfg.hidden_size,
            cfg.patch_size,
            conv_cfg,
            emb_vb.pp("patch_embeddings"),
        )?;
        let cls_token = emb_vb.get((1, 1, cfg.hidden_size), "cls_token")?;
        let register_tokens = emb_vb.get(
            (1, cfg.num_register_tokens, cfg.hidden_size),
            "register_tokens",
        )?;

        let mut layers = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            layers.push(DinoV3Block::load(&cfg, vb.pp(format!("layer.{i}")))?);
        }

        let ln_cfg = candle_nn::LayerNormConfig {
            eps: cfg.layer_norm_eps,
            ..Default::default()
        };
        let norm = layer_norm(cfg.hidden_size, ln_cfg, vb.pp("norm"))?;

        debug!(
            hidden_size = cfg.hidden_size,
            num_layers = cfg.num_layers,
            num_heads = cfg.num_heads,
            patch_size = cfg.patch_size,
            "loaded DINOv3 ViT-S/16"
        );
        Ok(Self {
            cfg,
            device: device.clone(),
            patch_embed,
            cls_token,
            register_tokens,
            layers,
            norm,
        })
    }

    /// Run DINOv3 on an ImageNet-normalized NCHW tensor `[1, 3, H, W]` (H, W divisible by 16)
    /// and return dense patch features of shape `[1, hidden_size, H/16, W/16]`.
    pub fn forward_patch_map(&self, img_nchw: &Tensor) -> Result<Tensor> {
        let (b, c, h, w) = img_nchw.dims4()?;
        if b != 1 || c != 3 || h % self.cfg.patch_size != 0 || w % self.cfg.patch_size != 0 {
            return Err(EdgeTamError::InvalidState(format!(
                "DINOv3 expects [1, 3, H, W] divisible by {}, got [{b}, {c}, {h}, {w}]",
                self.cfg.patch_size
            )));
        }

        let gh = h / self.cfg.patch_size;
        let gw = w / self.cfg.patch_size;
        let n_patches = gh * gw;
        let prefix_tokens = 1 + self.cfg.num_register_tokens;

        let patches = self
            .patch_embed
            .forward(img_nchw)?
            .reshape((b, self.cfg.hidden_size, n_patches))?
            .transpose(1, 2)?
            .contiguous()?;

        let mut x = Tensor::cat(&[&self.cls_token, &self.register_tokens, &patches], 1)?;

        let head_dim = self.cfg.hidden_size / self.cfg.num_heads;
        let (cos, sin) = build_2d_rope(gh, gw, head_dim, self.cfg.rope_theta, &self.device)?;

        for block in &self.layers {
            x = block.forward(&x, &cos, &sin, prefix_tokens)?;
        }

        let x = self.norm.forward(&x)?;
        let patch_out = x
            .narrow(1, prefix_tokens, n_patches)?
            .reshape((b, gh, gw, self.cfg.hidden_size))?
            .permute((0, 3, 1, 2))?
            .contiguous()?;

        Ok(patch_out)
    }
}
