use std::path::Path;

use candle_core::{DType, Device, Module, Tensor};
use candle_nn::{linear, Conv2dConfig, Linear, VarBuilder};
use image::imageops::FilterType;
use image::{DynamicImage, RgbImage};
use tracing::{debug, info};

use crate::error::{EdgeTamError, Result};
use crate::types::BoundingBox;

const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];
const IMAGENET_MEAN_U8: [u8; 3] = [124, 116, 104];

/// Mask-guided foreground cropper that replaces background pixels with ImageNet mean.
pub struct MaskCropper;

impl MaskCropper {
    /// Crop `bbox` from `img`, mask out background (`mask == 0` -> ImageNet mean),
    /// resize to `(target_w, target_h)`, and return normalized NCHW tensor `[1, 3, target_h, target_w]`.
    pub fn extract_masked_crop(
        img: &DynamicImage,
        bbox: &BoundingBox,
        mask_data: &[u8],
        mask_w: u32,
        mask_h: u32,
        target_w: u32,
        target_h: u32,
        device: &Device,
    ) -> Result<(Tensor, f32)> {
        let rgb = img.to_rgb8();
        let (iw, ih) = (rgb.width(), rgb.height());
        if iw == 0 || ih == 0 || mask_w == 0 || mask_h == 0 || mask_data.len() != (mask_w * mask_h) as usize {
            return Err(EdgeTamError::InvalidState("invalid image or mask dimensions".into()));
        }

        let x0 = (bbox.x0.floor() as i32).clamp(0, iw as i32 - 1) as u32;
        let y0 = (bbox.y0.floor() as i32).clamp(0, ih as i32 - 1) as u32;
        let x1 = (bbox.x1.ceil() as i32).clamp((x0 + 1) as i32, iw as i32) as u32;
        let y1 = (bbox.y1.ceil() as i32).clamp((y0 + 1) as i32, ih as i32) as u32;
        let cw = x1 - x0;
        let ch = y1 - y0;

        let mut cropped = RgbImage::new(cw, ch);
        let mut fg_count = 0usize;
        for cy in 0..ch {
            let iy = y0 + cy;
            let my = ((iy as f32 / ih as f32) * mask_h as f32).min((mask_h - 1) as f32) as usize;
            for cx in 0..cw {
                let ix = x0 + cx;
                let mx = ((ix as f32 / iw as f32) * mask_w as f32).min((mask_w - 1) as f32) as usize;
                let is_fg = mask_data[my * mask_w as usize + mx] > 0;
                if is_fg {
                    cropped.put_pixel(cx, cy, *rgb.get_pixel(ix, iy));
                    fg_count += 1;
                } else {
                    cropped.put_pixel(cx, cy, image::Rgb(IMAGENET_MEAN_U8));
                }
            }
        }

        let fg_ratio = fg_count as f32 / (cw * ch) as f32;
        let resized = image::imageops::resize(&cropped, target_w, target_h, FilterType::Triangle);
        let hw = (target_w * target_h) as usize;
        let mut data = vec![0.0f32; 3 * hw];
        for (idx, px) in resized.pixels().enumerate() {
            for c in 0..3 {
                data[c * hw + idx] = (px[c] as f32 / 255.0 - IMAGENET_MEAN[c]) / IMAGENET_STD[c];
            }
        }

        let tensor = Tensor::from_vec(data, (1, 3, target_h as usize, target_w as usize), device)?;
        Ok((tensor, fg_ratio))
    }
}

/// Symmetric INT8 quantized 2D convolution (weights stored as `i8` + `f32` scale, 4x smaller).
#[derive(Debug)]
pub struct QuantizedConv2d {
    q_weight: Vec<i8>,
    scale: f32,
    weight_shape: (usize, usize, usize, usize),
    bias: Option<Tensor>,
    cfg: Conv2dConfig,
}

impl QuantizedConv2d {
    pub fn from_f32_tensors(
        weight: &Tensor,
        bias: Option<Tensor>,
        cfg: Conv2dConfig,
    ) -> Result<Self> {
        let shape = weight.dims4()?;
        let vals = weight.flatten_all()?.to_vec1::<f32>()?;
        let max_abs = vals.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 };
        let inv = 1.0 / scale;
        let q_weight: Vec<i8> = vals
            .into_iter()
            .map(|v| (v * inv).round().clamp(-127.0, 127.0) as i8)
            .collect();

        Ok(Self {
            q_weight,
            scale,
            weight_shape: shape,
            bias,
            cfg,
        })
    }

    pub fn load(
        vb: VarBuilder,
        in_c: usize,
        out_c: usize,
        k: usize,
        cfg: Conv2dConfig,
        with_bias: bool,
    ) -> Result<Self> {
        let k_in = in_c / cfg.groups.max(1);
        let w = vb.get((out_c, k_in, k, k), "weight")?;
        let bias = if with_bias {
            Some(vb.get(out_c, "bias")?)
        } else {
            None
        };
        Self::from_f32_tensors(&w, bias, cfg)
    }

    pub fn quantized_bytes(&self) -> usize {
        self.q_weight.len()
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let deq: Vec<f32> = self.q_weight.iter().map(|&q| q as f32 * self.scale).collect();
        let w = Tensor::from_vec(deq, self.weight_shape, x.device())?.to_dtype(x.dtype())?;
        let mut y = x.conv2d(&w, self.cfg.padding, self.cfg.stride, self.cfg.dilation, self.cfg.groups)?;
        if let Some(b) = &self.bias {
            let b_4d = b.reshape((1, self.weight_shape.0, 1, 1))?;
            y = y.broadcast_add(&b_4d)?;
        }
        Ok(y)
    }
}

/// Lightweight INT8-quantized OSNet (`osnet_x0_25` style) for 512-dim Re-ID embeddings.
#[derive(Debug)]
pub struct OsNetInt8 {
    stem_conv: QuantizedConv2d,
    stage1_conv: QuantizedConv2d,
    stage2_conv: QuantizedConv2d,
    stage3_conv: QuantizedConv2d,
    head_fc: Linear, // Kept in F32 for cosine stability
    pub device: Device,
    pub input_w: u32,
    pub input_h: u32,
}

impl OsNetInt8 {
    /// Load from a `.safetensors` checkpoint, quantizing backbone convs to INT8 while keeping FC in F32.
    pub fn from_safetensors<P: AsRef<Path>>(path: P, device: &Device) -> Result<Self> {
        let path_ref = path.as_ref();
        if !path_ref.exists() {
            return Err(EdgeTamError::ModelLoad(format!(
                "OSNet safetensors not found: {}",
                path_ref.display()
            )));
        }
        info!(path = %path_ref.display(), ?device, "loading OSNet INT8 weights");
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[path_ref], DType::F32, device)? };
        Self::from_var_builder(vb)
    }

    pub fn from_var_builder(vb: VarBuilder) -> Result<Self> {
        let device = vb.device().clone();
        let s2_p3 = Conv2dConfig {
            padding: 3,
            stride: 2,
            dilation: 1,
            groups: 1,
            cudnn_fwd_algo: None,
        };
        let s2_p1 = Conv2dConfig {
            padding: 1,
            stride: 2,
            dilation: 1,
            groups: 1,
            cudnn_fwd_algo: None,
        };
        let pw = Conv2dConfig::default();

        let stem_conv = QuantizedConv2d::load(vb.pp("stem"), 3, 16, 7, s2_p3, true)?;
        let stage1_conv = QuantizedConv2d::load(vb.pp("stage1"), 16, 64, 3, s2_p1, true)?;
        let stage2_conv = QuantizedConv2d::load(vb.pp("stage2"), 64, 96, 3, s2_p1, true)?;
        let stage3_conv = QuantizedConv2d::load(vb.pp("stage3"), 96, 128, 1, pw, true)?;
        let head_fc = linear(128, 512, vb.pp("head_fc"))?;

        let q_bytes = stem_conv.quantized_bytes()
            + stage1_conv.quantized_bytes()
            + stage2_conv.quantized_bytes()
            + stage3_conv.quantized_bytes();
        debug!(quantized_backbone_bytes = q_bytes, "loaded OsNetInt8");

        Ok(Self {
            stem_conv,
            stage1_conv,
            stage2_conv,
            stage3_conv,
            head_fc,
            device,
            input_w: 128,
            input_h: 256,
        })
    }

    /// Forward NCHW tensor `[B, 3, 256, 128]` -> L2-normalized embedding `[B, 512]`.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = self.stem_conv.forward(x)?.relu()?;
        let h = self.stage1_conv.forward(&h)?.relu()?;
        let h = self.stage2_conv.forward(&h)?.relu()?;
        let h = self.stage3_conv.forward(&h)?.relu()?;
        let pooled = h.mean_keepdim((2, 3))?.squeeze(3)?.squeeze(2)?; // [B, 128]
        let emb = self.head_fc.forward(&pooled)?; // [B, 512]

        let norm = emb.sqr()?.sum_keepdim(1)?.sqrt()?;
        let eps = Tensor::full(1e-6f32, norm.shape(), emb.device())?.to_dtype(emb.dtype())?;
        Ok(emb.broadcast_div(&(norm + eps)?)?)
    }
}
