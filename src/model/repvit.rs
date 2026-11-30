use candle_core::{Module, Tensor};
use candle_nn::{conv2d, ops, Conv2d, Conv2dConfig, VarBuilder};
use tracing::debug;

use crate::error::Result;
use crate::model::EdgeTamHyperParams;

/// Squeeze-and-Excitation block (used on even-indexed RepViT blocks).
#[derive(Debug)]
pub struct SqueezeExcite {
    fc1: Conv2d,
    fc2: Conv2d,
}

impl SqueezeExcite {
    pub fn load(vb: VarBuilder, channels: usize, se_ratio_x100: usize) -> Result<Self> {
        let raw = (channels * se_ratio_x100) / 100;
        let rd_channels = (((raw + 4) / 8) * 8).max(8);
        let cfg = Conv2dConfig::default();
        let fc1 = conv2d(channels, rd_channels, 1, cfg, vb.pp("fc1"))?;
        let fc2 = conv2d(rd_channels, channels, 1, cfg, vb.pp("fc2"))?;
        Ok(Self { fc1, fc2 })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        // Global average pool over H, W: [B, C, H, W] -> [B, C, 1, 1]
        let pooled = x.mean_keepdim((2, 3))?;
        let se = self.fc1.forward(&pooled)?.relu()?;
        let se = ops::sigmoid(&self.fc2.forward(&se)?)?;
        Ok(x.broadcast_mul(&se)?)
    }
}

/// RepViT residual block: depthwise 3x3 token mixer -> optional SE -> 1x1 channel mixer.
#[derive(Debug)]
pub struct RepViTBlock {
    tm: Conv2d,
    se: Option<SqueezeExcite>,
    cm_conv1: Conv2d,
    cm_conv2: Conv2d,
}

impl RepViTBlock {
    pub fn load(
        vb: VarBuilder,
        channels: usize,
        has_se: bool,
        se_ratio_x100: usize,
    ) -> Result<Self> {
        let dw_cfg = Conv2dConfig {
            padding: 1,
            stride: 1,
            dilation: 1,
            groups: channels,
            cudnn_fwd_algo: None,
        };
        let pw_cfg = Conv2dConfig::default();

        let tm = conv2d(channels, channels, 3, dw_cfg, vb.pp("tm"))?;
        let se = if has_se {
            Some(SqueezeExcite::load(vb.pp("se"), channels, se_ratio_x100)?)
        } else {
            None
        };
        let cm_conv1 = conv2d(channels, channels * 2, 1, pw_cfg, vb.pp("cm.conv1"))?;
        let cm_conv2 = conv2d(channels * 2, channels, 1, pw_cfg, vb.pp("cm.conv2"))?;

        Ok(Self {
            tm,
            se,
            cm_conv1,
            cm_conv2,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mut h = self.tm.forward(x)?;
        if let Some(se) = &self.se {
            h = se.forward(&h)?;
        }
        let identity = &h;
        let cm = self.cm_conv1.forward(&h)?.gelu_erf()?;
        let cm = self.cm_conv2.forward(&cm)?;
        Ok((cm + identity)?)
    }
}

/// RepViT stage downsample: pre-block -> DW 3x3 stride 2 -> 1x1 channel expand -> FFN + residual.
#[derive(Debug)]
pub struct RepViTDownsample {
    pre_block: RepViTBlock,
    spatial: Conv2d,
    channel: Conv2d,
    ffn_conv1: Conv2d,
    ffn_conv2: Conv2d,
}

impl RepViTDownsample {
    pub fn load(
        vb: VarBuilder,
        in_ch: usize,
        out_ch: usize,
        se_ratio_x100: usize,
    ) -> Result<Self> {
        let pre_block = RepViTBlock::load(vb.pp("pre"), in_ch, false, se_ratio_x100)?;
        let spatial_cfg = Conv2dConfig {
            padding: 1,
            stride: 2,
            dilation: 1,
            groups: in_ch,
            cudnn_fwd_algo: None,
        };
        let pw_cfg = Conv2dConfig::default();

        let spatial = conv2d(in_ch, in_ch, 3, spatial_cfg, vb.pp("spatial"))?;
        let channel = conv2d(in_ch, out_ch, 1, pw_cfg, vb.pp("channel"))?;
        let ffn_conv1 = conv2d(out_ch, out_ch * 2, 1, pw_cfg, vb.pp("ffn.conv1"))?;
        let ffn_conv2 = conv2d(out_ch * 2, out_ch, 1, pw_cfg, vb.pp("ffn.conv2"))?;

        Ok(Self {
            pre_block,
            spatial,
            channel,
            ffn_conv1,
            ffn_conv2,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = self.pre_block.forward(x)?;
        let h = self.spatial.forward(&h)?;
        let h = self.channel.forward(&h)?;
        let ffn = self.ffn_conv1.forward(&h)?.gelu_erf()?;
        let ffn = self.ffn_conv2.forward(&ffn)?;
        Ok((ffn + &h)?)
    }
}

#[derive(Debug)]
pub struct RepViTStage {
    downsample: Option<RepViTDownsample>,
    blocks: Vec<RepViTBlock>,
}

impl RepViTStage {
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mut h = match &self.downsample {
            Some(ds) => ds.forward(x)?,
            None => x.clone(),
        };
        for blk in &self.blocks {
            h = blk.forward(&h)?;
        }
        Ok(h)
    }
}

/// RepViT backbone producing 4 multi-scale stage feature maps.
#[derive(Debug)]
pub struct RepViTBackbone {
    stem_conv1: Conv2d,
    stem_conv2: Conv2d,
    stages: Vec<RepViTStage>,
}

impl RepViTBackbone {
    pub fn load(vb: VarBuilder, hp: &EdgeTamHyperParams) -> Result<Self> {
        let c0 = hp.repvit_channels[0];
        let stem_mid = c0 / 2;
        let stem_cfg = Conv2dConfig {
            padding: 1,
            stride: 2,
            dilation: 1,
            groups: 1,
            cudnn_fwd_algo: None,
        };
        let stem_conv1 = conv2d(3, stem_mid, 3, stem_cfg, vb.pp("stem.conv1"))?;
        let stem_conv2 = conv2d(stem_mid, c0, 3, stem_cfg, vb.pp("stem.conv2"))?;

        let mut stages = Vec::with_capacity(hp.repvit_stages.len());
        for (s, (&n_blocks, &ch)) in hp
            .repvit_stages
            .iter()
            .zip(hp.repvit_channels.iter())
            .enumerate()
        {
            let stage_vb = vb.pp(format!("stages.{s}"));
            let downsample = if s > 0 {
                let prev_ch = hp.repvit_channels[s - 1];
                Some(RepViTDownsample::load(
                    stage_vb.pp("ds"),
                    prev_ch,
                    ch,
                    hp.repvit_se_ratio_x100,
                )?)
            } else {
                None
            };

            let mut blocks = Vec::with_capacity(n_blocks);
            for b in 0..n_blocks {
                let has_se = b % 2 == 0;
                blocks.push(RepViTBlock::load(
                    stage_vb.pp(format!("blocks.{b}")),
                    ch,
                    has_se,
                    hp.repvit_se_ratio_x100,
                )?);
            }

            stages.push(RepViTStage { downsample, blocks });
        }

        debug!(
            num_stages = stages.len(),
            channels = ?hp.repvit_channels,
            "loaded RepViT backbone"
        );

        Ok(Self {
            stem_conv1,
            stem_conv2,
            stages,
        })
    }

    /// Forward pass from NCHW image `[B, 3, H, W]` -> 4 stage feature maps.
    pub fn forward(&self, x: &Tensor) -> Result<Vec<Tensor>> {
        let mut h = self.stem_conv1.forward(x)?.gelu_erf()?;
        h = self.stem_conv2.forward(&h)?;

        let mut stage_outs = Vec::with_capacity(self.stages.len());
        for stage in &self.stages {
            h = stage.forward(&h)?;
            stage_outs.push(h.clone());
        }
        Ok(stage_outs)
    }
}
