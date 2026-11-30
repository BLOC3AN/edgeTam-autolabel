pub mod fpn;
pub mod mask_decoder;
pub mod memory_attention;
pub mod memory_encoder;
pub mod perceiver;
pub mod prompt_encoder;
pub mod repvit;

use std::path::Path;

use candle_core::{DType, Device, Tensor};
use candle_nn::{ops, VarBuilder};
use tracing::info;

use crate::error::{EdgeTamError, Result};
use crate::model::fpn::FpnNeck;
use crate::model::mask_decoder::{MlpHead, SamDecoderOutput, SamMaskDecoder};
use crate::model::memory_attention::MemoryAttention;
use crate::model::memory_encoder::MemoryEncoder;
use crate::model::perceiver::PerceiverResampler;
use crate::model::prompt_encoder::SamPromptEncoder;
use crate::model::repvit::RepViTBackbone;
use crate::types::PvsParams;

/// EdgeTAM model hyperparameters matching `convert_edgetam_to_ggml.py`.
#[derive(Debug, Clone)]
pub struct EdgeTamHyperParams {
    pub img_size: usize,
    pub neck_dim: usize,
    pub repvit_stages: Vec<usize>,
    pub repvit_channels: Vec<usize>,
    pub repvit_se_ratio_x100: usize,
    pub fpn_top_down_levels: Vec<usize>,
    pub scalp: usize,
    pub sam_embed_dim: usize,
    pub sam_dec_depth: usize,
    pub sam_n_multimask: usize,
    pub sam_iou_head_depth: usize,
    pub sam_mlp_dim: usize,
    pub pred_obj_scores: bool,
    pub mem_out_dim: usize,
    pub mem_attn_layers: usize,
    pub mem_attn_ffn_dim: usize,
    pub num_maskmem: usize,
    pub max_obj_ptrs: usize,
    pub has_perceiver: bool,
    pub perceiver_dim: usize,
    pub perceiver_depth: usize,
    pub perceiver_ff_mult: usize,
    pub perceiver_n_latents_1d: usize,
    pub perceiver_n_latents_2d: usize,
}

impl Default for EdgeTamHyperParams {
    fn default() -> Self {
        Self {
            img_size: 1024,
            neck_dim: 256,
            repvit_stages: vec![2, 2, 14, 2],
            repvit_channels: vec![48, 96, 192, 384],
            repvit_se_ratio_x100: 25,
            fpn_top_down_levels: vec![2, 3],
            scalp: 1,
            sam_embed_dim: 256,
            sam_dec_depth: 2,
            sam_n_multimask: 3,
            sam_iou_head_depth: 3,
            sam_mlp_dim: 2048,
            pred_obj_scores: true,
            mem_out_dim: 64,
            mem_attn_layers: 4,
            mem_attn_ffn_dim: 2048,
            num_maskmem: 7,
            max_obj_ptrs: 16,
            has_perceiver: true,
            perceiver_dim: 64,
            perceiver_depth: 2,
            perceiver_ff_mult: 4,
            perceiver_n_latents_1d: 256,
            perceiver_n_latents_2d: 256,
        }
    }
}

/// Core EdgeTAM model container holding all neural network sub-modules.
#[derive(Debug)]
pub struct EdgeTamModel {
    pub device: Device,
    pub dtype: DType,
    pub hparams: EdgeTamHyperParams,
    pub repvit: RepViTBackbone,
    pub fpn: FpnNeck,
    pub sam_pe: SamPromptEncoder,
    pub sam_dec: SamMaskDecoder,
    pub mem_enc: MemoryEncoder,
    pub perceiver: Option<PerceiverResampler>,
    pub mem_attn: MemoryAttention,
    pub obj_ptr_proj: MlpHead,
    pub no_mem_embed: Tensor,
    pub no_mem_pos_enc: Tensor,
    pub no_obj_ptr: Tensor,
}

impl EdgeTamModel {
    /// Load EdgeTAM weights from a `.safetensors` file using memory-mapped I/O.
    pub fn from_safetensors<P: AsRef<Path>>(
        path: P,
        device: &Device,
        dtype: DType,
        hparams: EdgeTamHyperParams,
    ) -> Result<Self> {
        let path_ref = path.as_ref();
        if !path_ref.exists() {
            return Err(EdgeTamError::ModelLoad(format!(
                "safetensors file not found: {}",
                path_ref.display()
            )));
        }

        info!(path = %path_ref.display(), ?device, ?dtype, "loading EdgeTAM safetensors weights");
        // Safety: the mmap stays immutable for the lifetime of `VarBuilder`.
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[path_ref], dtype, device)? };
        Self::from_var_builder(vb, hparams)
    }

    /// Construct `EdgeTamModel` from any `VarBuilder` (supports both safetensors and unit-test VarMaps).
    pub fn from_var_builder(vb: VarBuilder, hparams: EdgeTamHyperParams) -> Result<Self> {
        let device = vb.device().clone();
        let dtype = vb.dtype();
        let d = hparams.neck_dim;

        let repvit = RepViTBackbone::load(vb.pp("repvit"), &hparams)?;
        let fpn = FpnNeck::load(vb.pp("fpn"), &hparams)?;
        let sam_pe = SamPromptEncoder::load(vb.pp("sam_pe"), &hparams)?;
        let sam_dec = SamMaskDecoder::load(vb.pp("sam_dec"), &hparams)?;
        let mem_enc = MemoryEncoder::load(vb.pp("mem_enc"), &hparams)?;
        let perceiver = if hparams.has_perceiver {
            Some(PerceiverResampler::load(vb.pp("perceiver"), &hparams)?)
        } else {
            None
        };
        let mem_attn = MemoryAttention::load(vb.pp("mem_attn"), &hparams)?;
        let obj_ptr_proj = MlpHead::load(vb.pp("obj_ptr_proj"), d, d, d, 3, false)?;

        let no_mem_embed = vb.get((1, 1, d), "no_mem_embed")?;
        let no_mem_pos_enc = vb.get((1, 1, d), "no_mem_pos_enc")?;
        let no_obj_ptr = vb.get((1, d), "no_obj_ptr")?;

        Ok(Self {
            device,
            dtype,
            hparams,
            repvit,
            fpn,
            sam_pe,
            sam_dec,
            mem_enc,
            perceiver,
            mem_attn,
            obj_ptr_proj,
            no_mem_embed,
            no_mem_pos_enc,
            no_obj_ptr,
        })
    }

    /// Encode preprocessed NCHW tensor `[B, 3, H, W]` through RepViT + FPN neck.
    pub fn encode_image(&self, input: &Tensor) -> Result<Vec<Tensor>> {
        let stages = self.repvit.forward(input)?;
        self.fpn.forward(&stages)
    }

    /// Run Promptable Visual Segmentation (PVS) on encoded FPN features.
    pub fn segment_pvs(&self, fpn_feats: &[Tensor], params: &PvsParams) -> Result<SamDecoderOutput> {
        if fpn_feats.len() < 3 {
            return Err(EdgeTamError::InvalidState(format!(
                "expected at least 3 FPN feature levels, got {}",
                fpn_feats.len()
            )));
        }
        if params.pos_points.is_empty() && params.bbox.is_none() {
            return Err(EdgeTamError::InvalidState(
                "no prompts provided (need at least one positive point or bbox)".into(),
            ));
        }

        let feat_s0 = &fpn_feats[0];
        let feat_s1 = &fpn_feats[1];
        let image_feats = &fpn_feats[2];
        let (_, _, feat_h, feat_w) = image_feats.dims4()?;

        let sparse_emb = self.sam_pe.encode_sparse(params, self.hparams.img_size)?;
        let image_pe = self.sam_pe.dense_pe(feat_h, feat_w)?;
        let dense_emb = self.sam_pe.no_mask_dense(feat_h, feat_w)?;

        self.sam_dec.forward(
            image_feats,
            &image_pe,
            &sparse_emb,
            &dense_emb,
            feat_s0,
            feat_s1,
        )
    }

    /// Decode masks using memory-conditioned `image_feats` and no-prompt sparse/dense tokens.
    pub fn decode_conditioned(
        &self,
        conditioned_feats: &Tensor,
        fpn_feats: &[Tensor],
    ) -> Result<SamDecoderOutput> {
        let (_, _, feat_h, feat_w) = conditioned_feats.dims4()?;
        let empty_params = PvsParams::default();
        let sparse_emb = self
            .sam_pe
            .encode_sparse(&empty_params, self.hparams.img_size)?;
        let image_pe = self.sam_pe.dense_pe(feat_h, feat_w)?;
        let dense_emb = self.sam_pe.no_mask_dense(feat_h, feat_w)?;

        self.sam_dec.forward(
            conditioned_feats,
            &image_pe,
            &sparse_emb,
            &dense_emb,
            &fpn_feats[0],
            &fpn_feats[1],
        )
    }

    /// Encode predicted mask logits `[B, 1, H*4, W*4]` + `pix_feat` `[B, D, H, W]` into memory tokens `[B, M, MD]`.
    pub fn encode_memory_tokens(&self, pix_feat: &Tensor, mask_logits: &Tensor) -> Result<Tensor> {
        let (_, _, feat_h, feat_w) = pix_feat.dims4()?;
        let mask_probs = ops::sigmoid(mask_logits)?
            .upsample_nearest2d(feat_h * 16, feat_w * 16)?;
        let mem_bchw = self.mem_enc.forward(pix_feat, &mask_probs)?;
        if let Some(perceiver) = &self.perceiver {
            perceiver.forward_1d(&mem_bchw, None)
        } else {
            let (b, md, h, w) = mem_bchw.dims4()?;
            Ok(mem_bchw
                .reshape((b, md, h * w))?
                .transpose(1, 2)?
                .contiguous()?)
        }
    }

    /// Project SAM decoder output token `[B, D]` into object pointer `[B, D]`.
    pub fn project_obj_ptr(&self, sam_token: &Tensor) -> Result<Tensor> {
        self.obj_ptr_proj.forward(sam_token)
    }
}
