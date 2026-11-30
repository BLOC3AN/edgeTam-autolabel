use candle_core::{Module, Tensor};
use candle_nn::{conv2d, Conv2d, Conv2dConfig, VarBuilder};
use tracing::debug;

use crate::error::{EdgeTamError, Result};
use crate::model::EdgeTamHyperParams;

/// Feature Pyramid Network (FPN) neck with 1x1 lateral convs and top-down 2x fusion.
#[derive(Debug)]
pub struct FpnNeck {
    convs: Vec<Conv2d>,
    top_down_levels: Vec<usize>,
    scalp: usize,
}

impl FpnNeck {
    pub fn load(vb: VarBuilder, hp: &EdgeTamHyperParams) -> Result<Self> {
        let n_levels = hp.repvit_channels.len();
        let cfg = Conv2dConfig::default();
        let mut convs = Vec::with_capacity(n_levels);

        // `fpn.convs.{0..3}` map from lowest resolution (stage 3) to highest (stage 0).
        for conv_idx in 0..n_levels {
            let stage_idx = n_levels - 1 - conv_idx;
            let in_ch = hp.repvit_channels[stage_idx];
            let conv = conv2d(
                in_ch,
                hp.neck_dim,
                1,
                cfg,
                vb.pp(format!("convs.{conv_idx}")),
            )?;
            convs.push(conv);
        }

        debug!(
            neck_dim = hp.neck_dim,
            top_down_levels = ?hp.fpn_top_down_levels,
            scalp = hp.scalp,
            "loaded FPN neck"
        );

        Ok(Self {
            convs,
            top_down_levels: hp.fpn_top_down_levels.clone(),
            scalp: hp.scalp,
        })
    }

    /// Forward pass from 4 RepViT stage outputs `[B, C_i, H_i, W_i]` -> `4 - scalp` FPN features.
    pub fn forward(&self, stage_outs: &[Tensor]) -> Result<Vec<Tensor>> {
        let n = self.convs.len();
        if stage_outs.len() != n {
            return Err(EdgeTamError::InvalidState(format!(
                "expected {n} stage outputs, got {}",
                stage_outs.len()
            )));
        }

        let mut laterals = Vec::with_capacity(n);
        for (i, feat) in stage_outs.iter().enumerate() {
            let conv_idx = n - 1 - i;
            laterals.push(self.convs[conv_idx].forward(feat)?);
        }

        let mut fpn_raw: Vec<Option<Tensor>> = vec![None; n];
        let mut prev: Option<Tensor> = None;

        for i in (0..n).rev() {
            let is_top_down = self.top_down_levels.contains(&i);
            let out = if is_top_down {
                if let Some(p) = &prev {
                    let (_, _, h, w) = laterals[i].dims4()?;
                    let upsampled = p.upsample_nearest2d(h, w)?;
                    (&laterals[i] + &upsampled)?
                } else {
                    laterals[i].clone()
                }
            } else {
                laterals[i].clone()
            };

            if is_top_down || prev.is_none() {
                prev = Some(out.clone());
            }
            fpn_raw[i] = Some(out);
        }

        let n_out = n.saturating_sub(self.scalp);
        let mut outputs = Vec::with_capacity(n_out);
        for item in fpn_raw.into_iter().take(n_out) {
            outputs.push(item.ok_or_else(|| EdgeTamError::InvalidState("missing FPN level".into()))?);
        }
        Ok(outputs)
    }
}
