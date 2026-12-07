use std::f64::consts::PI;
use std::path::Path;

use candle_core::{DType, Device, Module, Tensor};
use candle_nn::{conv2d, layer_norm, linear, linear_no_bias, Conv2d, Conv2dConfig, LayerNorm, Linear, VarBuilder};
use image::imageops::FilterType;
use image::DynamicImage;
use serde::{Deserialize, Serialize};
use tracing::{debug, info};

use crate::error::{EdgeTamError, Result};

const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];

/// Maximum number of images accepted per `POST /dinov3/embed` request (keeps peak VRAM < 50 MB
/// and stays comfortably within the 32 MiB HTTP body limit).
pub const DINOV3_MAX_EMBED_BATCH: usize = 32;

/// Supported global pooling modes for DINOv3 image embeddings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DinoV3PoolMode {
    Cls,
    ClsPatch,
}

impl Default for DinoV3PoolMode {
    fn default() -> Self {
        Self::ClsPatch
    }
}

/// Validate batch size for `/dinov3/embed` (`1..=DINOV3_MAX_EMBED_BATCH`).
pub fn validate_embed_batch_len(len: usize) -> Result<()> {
    if len == 0 {
        return Err(EdgeTamError::InvalidState(
            "images_base64 must not be empty".into(),
        ));
    }
    if len > DINOV3_MAX_EMBED_BATCH {
        return Err(EdgeTamError::InvalidState(format!(
            "batch size {len} exceeds maximum allowed {DINOV3_MAX_EMBED_BATCH}"
        )));
    }
    Ok(())
}

/// Validate `input_size` for `/dinov3/embed` (`224` or `336`).
pub fn validate_embed_input_size(input_size: usize) -> Result<usize> {
    match input_size {
        224 | 336 => Ok(input_size),
        other => Err(EdgeTamError::InvalidState(format!(
            "unsupported DINOv3 embed input_size {other}; expected 224 or 336"
        ))),
    }
}

/// L2-normalize `vec` in-place (safe on zero vectors).
pub fn l2_normalize(vec: &mut [f32]) {
    let norm = vec.iter().map(|&v| v * v).sum::<f32>().sqrt();
    if norm > 1e-6 {
        for v in vec.iter_mut() {
            *v /= norm;
        }
    }
}

/// Combine `cls` and `patch_mean` vectors according to `pool` and return an L2-normalized embedding.
pub fn pool_cls_patch(cls: &[f32], patch_mean: &[f32], pool: DinoV3PoolMode) -> Vec<f32> {
    let mut cls_n = cls.to_vec();
    l2_normalize(&mut cls_n);
    match pool {
        DinoV3PoolMode::Cls => cls_n,
        DinoV3PoolMode::ClsPatch => {
            let mut pm_n = patch_mean.to_vec();
            l2_normalize(&mut pm_n);
            let mut combined: Vec<f32> = cls_n
                .iter()
                .zip(pm_n.iter())
                .map(|(&c, &p)| 0.5 * (c + p))
                .collect();
            l2_normalize(&mut combined);
            combined
        }
    }
}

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

    /// Run the DINOv3 ViT backbone on `[1, 3, H, W]` and return `(normed_tokens, gh, gw)`
    /// where `normed_tokens` has shape `[1, 1 + num_register_tokens + gh*gw, hidden_size]`.
    fn forward_tokens(&self, img_nchw: &Tensor) -> Result<(Tensor, usize, usize)> {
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
        Ok((x, gh, gw))
    }

    /// Run DINOv3 on an ImageNet-normalized NCHW tensor `[1, 3, H, W]` (H, W divisible by 16)
    /// and return dense patch features of shape `[1, hidden_size, H/16, W/16]`.
    pub fn forward_patch_map(&self, img_nchw: &Tensor) -> Result<Tensor> {
        let (x, gh, gw) = self.forward_tokens(img_nchw)?;
        let n_patches = gh * gw;
        let prefix_tokens = 1 + self.cfg.num_register_tokens;
        let patch_out = x
            .narrow(1, prefix_tokens, n_patches)?
            .reshape((1, gh, gw, self.cfg.hidden_size))?
            .permute((0, 3, 1, 2))?
            .contiguous()?;

        Ok(patch_out)
    }

    /// Preprocess a `DynamicImage` into an ImageNet-normalized NCHW tensor `[1, 3, size, size]`.
    pub fn preprocess_image(&self, dyn_img: &DynamicImage, input_size: usize) -> Result<Tensor> {
        let rgb = dyn_img.to_rgb8();
        let sz = input_size as u32;
        let resized = image::imageops::resize(&rgb, sz, sz, FilterType::Triangle);
        let hw = input_size * input_size;
        let mut data = vec![0.0f32; 3 * hw];
        for (idx, pixel) in resized.pixels().enumerate() {
            for c in 0..3 {
                data[c * hw + idx] =
                    (pixel[c] as f32 / 255.0 - IMAGENET_MEAN[c]) / IMAGENET_STD[c];
            }
        }
        Ok(Tensor::from_vec(
            data,
            (1, 3, input_size, input_size),
            &self.device,
        )?)
    }

    /// Extract a global L2-normalized embedding (`hidden_size` = 384-dim) from `[1, 3, H, W]`.
    pub fn forward_embedding(
        &self,
        img_nchw: &Tensor,
        pool: DinoV3PoolMode,
    ) -> Result<Vec<f32>> {
        let (x, gh, gw) = self.forward_tokens(img_nchw)?;
        let n_patches = gh * gw;
        let prefix_tokens = 1 + self.cfg.num_register_tokens;

        let cls_vec = x
            .narrow(1, 0, 1)?
            .squeeze(0)?
            .squeeze(0)?
            .to_vec1::<f32>()?;

        match pool {
            DinoV3PoolMode::Cls => Ok(pool_cls_patch(&cls_vec, &[], DinoV3PoolMode::Cls)),
            DinoV3PoolMode::ClsPatch => {
                let patch_mean = x
                    .narrow(1, prefix_tokens, n_patches)?
                    .mean(1)?
                    .squeeze(0)?
                    .to_vec1::<f32>()?;
                Ok(pool_cls_patch(&cls_vec, &patch_mean, DinoV3PoolMode::ClsPatch))
            }
        }
    }

    /// Convenience helper: validate `input_size` (`224` or `336`), preprocess `dyn_img`, and
    /// extract a global L2-normalized DINOv3 embedding.
    pub fn embed_image(
        &self,
        dyn_img: &DynamicImage,
        input_size: usize,
        pool: DinoV3PoolMode,
    ) -> Result<Vec<f32>> {
        let valid_size = validate_embed_input_size(input_size)?;
        let tensor = self.preprocess_image(dyn_img, valid_size)?;
        self.forward_embedding(&tensor, pool)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dinov3_pool_and_l2_norm() {
        let cls = vec![3.0f32, 4.0, 0.0];
        let patch = vec![0.0f32, 3.0, 4.0];

        let only_cls = pool_cls_patch(&cls, &patch, DinoV3PoolMode::Cls);
        let norm_cls: f32 = only_cls.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((norm_cls - 1.0).abs() < 1e-5);
        assert!((only_cls[0] - 0.6).abs() < 1e-5);
        assert!((only_cls[1] - 0.8).abs() < 1e-5);

        let combined = pool_cls_patch(&cls, &patch, DinoV3PoolMode::ClsPatch);
        let norm_comb: f32 = combined.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((norm_comb - 1.0).abs() < 1e-5);
        assert!(combined[0] > 0.0 && combined[1] > combined[0] && combined[2] > 0.0);

        let mut zero = vec![0.0f32; 4];
        l2_normalize(&mut zero);
        assert!(zero.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn test_dinov3_validate_batch_and_input_size() {
        assert!(validate_embed_batch_len(0).is_err());
        assert!(validate_embed_batch_len(1).is_ok());
        assert!(validate_embed_batch_len(DINOV3_MAX_EMBED_BATCH).is_ok());
        assert!(validate_embed_batch_len(DINOV3_MAX_EMBED_BATCH + 1).is_err());

        assert_eq!(validate_embed_input_size(224).unwrap(), 224);
        assert_eq!(validate_embed_input_size(336).unwrap(), 336);
        assert!(validate_embed_input_size(128).is_err());
        assert!(validate_embed_input_size(225).is_err());
    }

    #[test]
    fn test_dinov3_forward_embedding_shape() {
        // Tiny ViT config on CPU to verify end-to-end tensor flow without loading weights
        let cfg = DinoV3Config {
            hidden_size: 16,
            intermediate_size: 32,
            num_heads: 2,
            num_layers: 1,
            num_register_tokens: 2,
            patch_size: 16,
            rope_theta: 100.0,
            layer_norm_eps: 1e-5,
        };
        let dev = Device::Cpu;
        let vb = VarBuilder::zeros(DType::F32, &dev);
        let model = DinoV3VitS16::from_vb(cfg, vb, &dev).unwrap();

        let input = Tensor::ones((1, 3, 32, 32), DType::F32, &dev).unwrap();
        let emb_cls = model.forward_embedding(&input, DinoV3PoolMode::Cls).unwrap();
        let emb_cp = model
            .forward_embedding(&input, DinoV3PoolMode::ClsPatch)
            .unwrap();
        assert_eq!(emb_cls.len(), 16);
        assert_eq!(emb_cp.len(), 16);
        assert!(emb_cls.iter().all(|v| v.is_finite()));
        assert!(emb_cp.iter().all(|v| v.is_finite()));
    }
}
