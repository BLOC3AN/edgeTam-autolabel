use std::path::Path;

use candle_core::{DType, Device, Module, Tensor};
use candle_nn::{conv2d, linear, ops, Conv2d, Conv2dConfig, Linear, VarBuilder};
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
        if iw == 0
            || ih == 0
            || mask_w == 0
            || mask_h == 0
            || mask_data.len() != (mask_w * mask_h) as usize
        {
            return Err(EdgeTamError::InvalidState(
                "invalid image or mask dimensions".into(),
            ));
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
                let mx =
                    ((ix as f32 / iw as f32) * mask_w as f32).min((mask_w - 1) as f32) as usize;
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
        let mut y = x.conv2d(
            &w,
            self.cfg.padding,
            self.cfg.stride,
            self.cfg.dilation,
            self.cfg.groups,
        )?;
        if let Some(b) = &self.bias {
            let b_4d = b.reshape((1, self.weight_shape.0, 1, 1))?;
            y = y.broadcast_add(&b_4d)?;
        }
        Ok(y)
    }
}

#[derive(Debug)]
struct LightConv3x3 {
    conv1: QuantizedConv2d,
    conv2: QuantizedConv2d,
}

impl LightConv3x3 {
    fn load(vb: VarBuilder, channels: usize) -> Result<Self> {
        let pw = Conv2dConfig::default();
        let dw = Conv2dConfig {
            padding: 1,
            stride: 1,
            dilation: 1,
            groups: channels,
            cudnn_fwd_algo: None,
        };
        let conv1 = QuantizedConv2d::load(vb.pp("conv1"), channels, channels, 1, pw, false)?;
        let conv2 = QuantizedConv2d::load(vb.pp("conv2"), channels, channels, 3, dw, true)?;
        Ok(Self { conv1, conv2 })
    }

    fn quantized_bytes(&self) -> usize {
        self.conv1.quantized_bytes() + self.conv2.quantized_bytes()
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = self.conv1.forward(x)?;
        Ok(self.conv2.forward(&h)?.relu()?)
    }
}

#[derive(Debug)]
struct ChannelGate {
    fc1: Conv2d,
    fc2: Conv2d,
}

impl ChannelGate {
    fn load(vb: VarBuilder, channels: usize) -> Result<Self> {
        let rd = (channels / 16).max(1);
        let cfg = Conv2dConfig::default();
        let fc1 = conv2d(channels, rd, 1, cfg, vb.pp("fc1"))?;
        let fc2 = conv2d(rd, channels, 1, cfg, vb.pp("fc2"))?;
        Ok(Self { fc1, fc2 })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let pooled = x.mean_keepdim((2, 3))?;
        let g = self.fc1.forward(&pooled)?.relu()?;
        let g = ops::sigmoid(&self.fc2.forward(&g)?)?;
        Ok(x.broadcast_mul(&g)?)
    }
}

#[derive(Debug)]
struct OsBlock {
    conv1: QuantizedConv2d,
    conv2a: LightConv3x3,
    conv2b: Vec<LightConv3x3>,
    conv2c: Vec<LightConv3x3>,
    conv2d: Vec<LightConv3x3>,
    gate: ChannelGate,
    conv3: QuantizedConv2d,
    downsample: Option<QuantizedConv2d>,
}

impl OsBlock {
    fn load(vb: VarBuilder, in_c: usize, out_c: usize) -> Result<Self> {
        let mid_c = out_c / 4;
        let pw = Conv2dConfig::default();

        let conv1 = QuantizedConv2d::load(vb.pp("conv1"), in_c, mid_c, 1, pw, true)?;
        let conv2a = LightConv3x3::load(vb.pp("conv2a"), mid_c)?;

        let mut conv2b = Vec::with_capacity(2);
        for i in 0..2 {
            conv2b.push(LightConv3x3::load(vb.pp(format!("conv2b.{i}")), mid_c)?);
        }
        let mut conv2c = Vec::with_capacity(3);
        for i in 0..3 {
            conv2c.push(LightConv3x3::load(vb.pp(format!("conv2c.{i}")), mid_c)?);
        }
        let mut conv2d = Vec::with_capacity(4);
        for i in 0..4 {
            conv2d.push(LightConv3x3::load(vb.pp(format!("conv2d.{i}")), mid_c)?);
        }

        let gate = ChannelGate::load(vb.pp("gate"), mid_c)?;
        let conv3 = QuantizedConv2d::load(vb.pp("conv3"), mid_c, out_c, 1, pw, true)?;
        let downsample = if in_c != out_c {
            Some(QuantizedConv2d::load(
                vb.pp("downsample"),
                in_c,
                out_c,
                1,
                pw,
                true,
            )?)
        } else {
            None
        };

        Ok(Self {
            conv1,
            conv2a,
            conv2b,
            conv2c,
            conv2d,
            gate,
            conv3,
            downsample,
        })
    }

    fn quantized_bytes(&self) -> usize {
        self.conv1.quantized_bytes()
            + self.conv2a.quantized_bytes()
            + self.conv2b.iter().map(|b| b.quantized_bytes()).sum::<usize>()
            + self.conv2c.iter().map(|b| b.quantized_bytes()).sum::<usize>()
            + self.conv2d.iter().map(|b| b.quantized_bytes()).sum::<usize>()
            + self.conv3.quantized_bytes()
            + self.downsample.as_ref().map_or(0, |d| d.quantized_bytes())
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let identity = match &self.downsample {
            Some(ds) => ds.forward(x)?,
            None => x.clone(),
        };
        let x1 = self.conv1.forward(x)?.relu()?;
        let x2a = self.conv2a.forward(&x1)?;

        let mut x2b = x1.clone();
        for l in &self.conv2b {
            x2b = l.forward(&x2b)?;
        }
        let mut x2c = x1.clone();
        for l in &self.conv2c {
            x2c = l.forward(&x2c)?;
        }
        let mut x2d = x1;
        for l in &self.conv2d {
            x2d = l.forward(&x2d)?;
        }

        let gated = (((self.gate.forward(&x2a)? + self.gate.forward(&x2b)?)?
            + self.gate.forward(&x2c)?)?
            + self.gate.forward(&x2d)?)?;
        let out = self.conv3.forward(&gated)?;
        Ok((out + identity)?.relu()?)
    }
}

/// Official `osnet_x0_25` architecture with INT8-quantized convs and F32 head for 512-dim Re-ID.
#[derive(Debug)]
pub struct OsNetInt8 {
    conv1: QuantizedConv2d,
    conv2_0: OsBlock,
    conv2_1: OsBlock,
    conv2_trans: QuantizedConv2d,
    conv3_0: OsBlock,
    conv3_1: OsBlock,
    conv3_trans: QuantizedConv2d,
    conv4_0: OsBlock,
    conv4_1: OsBlock,
    conv5: QuantizedConv2d,
    fc: Linear,
    pub device: Device,
    pub input_w: u32,
    pub input_h: u32,
}

impl OsNetInt8 {
    pub fn from_safetensors<P: AsRef<Path>>(path: P, device: &Device) -> Result<Self> {
        let path_ref = path.as_ref();
        if !path_ref.exists() {
            return Err(EdgeTamError::ModelLoad(format!(
                "OSNet safetensors not found: {}",
                path_ref.display()
            )));
        }
        info!(path = %path_ref.display(), ?device, "loading OSNet x0.25 INT8 weights");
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
        let pw = Conv2dConfig::default();

        let conv1 = QuantizedConv2d::load(vb.pp("conv1"), 3, 16, 7, s2_p3, true)?;
        let conv2_0 = OsBlock::load(vb.pp("conv2.0"), 16, 64)?;
        let conv2_1 = OsBlock::load(vb.pp("conv2.1"), 64, 64)?;
        let conv2_trans = QuantizedConv2d::load(vb.pp("conv2.trans"), 64, 64, 1, pw, true)?;

        let conv3_0 = OsBlock::load(vb.pp("conv3.0"), 64, 96)?;
        let conv3_1 = OsBlock::load(vb.pp("conv3.1"), 96, 96)?;
        let conv3_trans = QuantizedConv2d::load(vb.pp("conv3.trans"), 96, 96, 1, pw, true)?;

        let conv4_0 = OsBlock::load(vb.pp("conv4.0"), 96, 128)?;
        let conv4_1 = OsBlock::load(vb.pp("conv4.1"), 128, 128)?;
        let conv5 = QuantizedConv2d::load(vb.pp("conv5"), 128, 128, 1, pw, true)?;
        let fc = linear(128, 512, vb.pp("fc"))?;

        let q_bytes = conv1.quantized_bytes()
            + conv2_0.quantized_bytes()
            + conv2_1.quantized_bytes()
            + conv2_trans.quantized_bytes()
            + conv3_0.quantized_bytes()
            + conv3_1.quantized_bytes()
            + conv3_trans.quantized_bytes()
            + conv4_0.quantized_bytes()
            + conv4_1.quantized_bytes()
            + conv5.quantized_bytes();
        debug!(quantized_backbone_bytes = q_bytes, "loaded OsNetInt8 (x0_25)");

        Ok(Self {
            conv1,
            conv2_0,
            conv2_1,
            conv2_trans,
            conv3_0,
            conv3_1,
            conv3_trans,
            conv4_0,
            conv4_1,
            conv5,
            fc,
            device,
            input_w: 128,
            input_h: 256,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mut h = self.conv1.forward(x)?.relu()?;
        // MaxPool2d(3, stride=2, padding=1)
        h = h
            .pad_with_zeros(2, 1, 1)?
            .pad_with_zeros(3, 1, 1)?
            .max_pool2d_with_stride((3, 3), (2, 2))?;

        h = self.conv2_0.forward(&h)?;
        h = self.conv2_1.forward(&h)?;
        h = self.conv2_trans.forward(&h)?.relu()?;
        h = h.avg_pool2d((2, 2))?;

        h = self.conv3_0.forward(&h)?;
        h = self.conv3_1.forward(&h)?;
        h = self.conv3_trans.forward(&h)?.relu()?;
        h = h.avg_pool2d((2, 2))?;

        h = self.conv4_0.forward(&h)?;
        h = self.conv4_1.forward(&h)?;
        h = self.conv5.forward(&h)?.relu()?;

        let pooled = h.mean_keepdim((2, 3))?.squeeze(3)?.squeeze(2)?; // [B, 128]
        let emb = self.fc.forward(&pooled)?; // [B, 512]

        let norm = emb.sqr()?.sum_keepdim(1)?.sqrt()?;
        let eps = Tensor::full(1e-6f32, norm.shape(), emb.device())?.to_dtype(emb.dtype())?;
        Ok(emb.broadcast_div(&(norm + eps)?)?)
    }
}
