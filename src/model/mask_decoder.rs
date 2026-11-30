use candle_core::{DType, Module, Tensor};
use candle_nn::{
    conv2d, layer_norm, linear, ops, Conv2d, Conv2dConfig, LayerNorm, LayerNormConfig, Linear,
    VarBuilder,
};
use tracing::debug;

use crate::error::Result;
use crate::model::prompt_encoder::layer_norm_2d;
use crate::model::EdgeTamHyperParams;

/// Exact 2x2 stride-2 transposed convolution implemented via GEMM
/// (avoids Candle's ConvTranspose2D CUDA kernel launch limit on V100).
#[derive(Debug)]
pub struct Deconv2x2 {
    weight_2d: Tensor, // [C_in, C_out * 4]
    bias: Tensor,      // [1, C_out, 1, 1]
    out_channels: usize,
}

impl Deconv2x2 {
    pub fn load(vb: VarBuilder, in_c: usize, out_c: usize) -> Result<Self> {
        let w = vb.get((in_c, out_c, 2, 2), "weight")?;
        let weight_2d = w.reshape((in_c, out_c * 4))?;
        let bias = vb.get(out_c, "bias")?.reshape((1, out_c, 1, 1))?;
        Ok(Self {
            weight_2d,
            bias,
            out_channels: out_c,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (b, c_in, h, w) = x.dims4()?;
        let x_flat = x
            .permute((0, 2, 3, 1))?
            .contiguous()?
            .reshape((b * h * w, c_in))?;
        let y = x_flat.matmul(&self.weight_2d)?;
        let y = y
            .reshape((b, h, w, self.out_channels, 2, 2))?
            .permute((0, 3, 1, 4, 2, 5))?
            .contiguous()?
            .reshape((b, self.out_channels, h * 2, w * 2))?;
        Ok(y.broadcast_add(&self.bias)?)
    }
}

/// Multi-head attention block used in SAM TwoWayTransformer.
#[derive(Debug)]
pub struct SamAttention {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    out_proj: Linear,
    num_heads: usize,
    head_dim: usize,
}

impl SamAttention {
    pub fn load(vb: VarBuilder, in_dim: usize, out_dim: usize, num_heads: usize) -> Result<Self> {
        let q_proj = linear(in_dim, out_dim, vb.pp("q_proj"))?;
        let k_proj = linear(in_dim, out_dim, vb.pp("k_proj"))?;
        let v_proj = linear(in_dim, out_dim, vb.pp("v_proj"))?;
        let out_proj = linear(out_dim, in_dim, vb.pp("out_proj"))?;
        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            out_proj,
            num_heads,
            head_dim: out_dim / num_heads,
        })
    }

    /// Scaled dot-product attention for `[B, N_q, D_in]` / `[B, N_kv, D_in]`.
    pub fn forward(&self, q: &Tensor, k: &Tensor, v: &Tensor) -> Result<Tensor> {
        let (b, n_q, _) = q.dims3()?;
        let (_, n_kv, _) = k.dims3()?;

        let q = self
            .q_proj
            .forward(q)?
            .reshape((b, n_q, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?; // [B, H, N_q, HD]
        let k = self
            .k_proj
            .forward(k)?
            .reshape((b, n_kv, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?; // [B, H, N_kv, HD]
        let v = self
            .v_proj
            .forward(v)?
            .reshape((b, n_kv, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?; // [B, H, N_kv, HD]

        let scale = 1.0 / (self.head_dim as f64).sqrt();
        let attn = (q.matmul(&k.transpose(2, 3)?)? * scale)?;
        let probs = ops::softmax_last_dim(&attn)?;
        let out = probs
            .matmul(&v)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, n_q, self.num_heads * self.head_dim))?;

        Ok(self.out_proj.forward(&out)?)
    }
}

/// 3-layer MLP with ReLU activations on hidden layers.
#[derive(Debug)]
pub struct MlpHead {
    layers: Vec<Linear>,
    sigmoid_output: bool,
}

impl MlpHead {
    pub fn load(
        vb: VarBuilder,
        in_dim: usize,
        hidden_dim: usize,
        out_dim: usize,
        num_layers: usize,
        sigmoid_output: bool,
    ) -> Result<Self> {
        let mut layers = Vec::with_capacity(num_layers);
        for i in 0..num_layers {
            let d_in = if i == 0 { in_dim } else { hidden_dim };
            let d_out = if i + 1 == num_layers { out_dim } else { hidden_dim };
            layers.push(linear(d_in, d_out, vb.pp(format!("layers.{i}")))?);
        }
        Ok(Self {
            layers,
            sigmoid_output,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mut h = x.clone();
        let n = self.layers.len();
        for (i, layer) in self.layers.iter().enumerate() {
            h = layer.forward(&h)?;
            if i + 1 < n {
                h = h.relu()?;
            }
        }
        if self.sigmoid_output {
            h = ops::sigmoid(&h)?;
        }
        Ok(h)
    }
}

/// Two-way transformer block: token self-attn -> token-to-image -> MLP -> image-to-token.
#[derive(Debug)]
pub struct TwoWayBlock {
    self_attn: SamAttention,
    norm1: LayerNorm,
    ca_tok2img: SamAttention,
    norm2: LayerNorm,
    mlp_lin1: Linear,
    mlp_lin2: Linear,
    norm3: LayerNorm,
    ca_img2tok: SamAttention,
    norm4: LayerNorm,
}

impl TwoWayBlock {
    pub fn load(vb: VarBuilder, embed_dim: usize, mlp_dim: usize) -> Result<Self> {
        let ln_cfg = LayerNormConfig::default();
        let self_attn = SamAttention::load(vb.pp("sa"), embed_dim, embed_dim, 8)?;
        let norm1 = layer_norm(embed_dim, ln_cfg, vb.pp("norm1"))?;
        let ca_tok2img =
            SamAttention::load(vb.pp("cross_attn_token_to_image"), embed_dim, 128, 8)?;
        let norm2 = layer_norm(embed_dim, ln_cfg, vb.pp("norm2"))?;
        let mlp_lin1 = linear(embed_dim, mlp_dim, vb.pp("mlp.lin1"))?;
        let mlp_lin2 = linear(mlp_dim, embed_dim, vb.pp("mlp.lin2"))?;
        let norm3 = layer_norm(embed_dim, ln_cfg, vb.pp("norm3"))?;
        let ca_img2tok =
            SamAttention::load(vb.pp("cross_attn_image_to_token"), embed_dim, 128, 8)?;
        let norm4 = layer_norm(embed_dim, ln_cfg, vb.pp("norm4"))?;

        Ok(Self {
            self_attn,
            norm1,
            ca_tok2img,
            norm2,
            mlp_lin1,
            mlp_lin2,
            norm3,
            ca_img2tok,
            norm4,
        })
    }

    pub fn forward(
        &self,
        queries: Tensor,
        keys: Tensor,
        query_pe: &Tensor,
        key_pe: &Tensor,
        skip_first_layer_pe: bool,
    ) -> Result<(Tensor, Tensor)> {
        // 1. Self-attention on queries
        let q_out = if skip_first_layer_pe {
            self.self_attn.forward(&queries, &queries, &queries)?
        } else {
            let q = (&queries + query_pe)?;
            let attn = self.self_attn.forward(&q, &q, &queries)?;
            (&queries + &attn)?
        };
        let queries = self.norm1.forward(&q_out)?;

        // 2. Cross-attention: tokens -> image
        let q = (&queries + query_pe)?;
        let k = (&keys + key_pe)?;
        let attn = self.ca_tok2img.forward(&q, &k, &keys)?;
        let queries = self.norm2.forward(&(&queries + &attn)?)?;

        // 3. MLP on queries (ReLU)
        let mlp = self.mlp_lin1.forward(&queries)?.relu()?;
        let mlp = self.mlp_lin2.forward(&mlp)?;
        let queries = self.norm3.forward(&(&queries + &mlp)?)?;

        // 4. Cross-attention: image -> tokens
        let q = (&queries + query_pe)?;
        let k = (&keys + key_pe)?;
        let attn = self.ca_img2tok.forward(&k, &q, &queries)?;
        let keys = self.norm4.forward(&(&keys + &attn)?)?;

        Ok((queries, keys))
    }
}

/// Output of `SamMaskDecoder::forward`.
#[derive(Debug)]
pub struct SamDecoderOutput {
    pub masks: Tensor,      // [B, 4, H*4, W*4]
    pub iou_pred: Tensor,   // [B, 4]
    pub obj_score: Tensor,  // [B, 1]
    pub sam_token: Tensor,  // [B, D]
}

/// SAM Mask Decoder with TwoWayTransformer, high-res FPN skip upscaling, and hypernetwork heads.
#[derive(Debug)]
pub struct SamMaskDecoder {
    iou_token: Tensor,
    mask_tokens: Tensor,
    obj_score_token: Option<Tensor>,
    twoway_blocks: Vec<TwoWayBlock>,
    final_attn: SamAttention,
    final_norm: LayerNorm,
    up1: Deconv2x2,
    up1_norm: LayerNorm,
    up2: Deconv2x2,
    conv_s0: Conv2d,
    conv_s1: Conv2d,
    hyper_mlps: Vec<MlpHead>,
    iou_head: MlpHead,
    obj_head: Option<MlpHead>,
}

impl SamMaskDecoder {
    pub fn load(vb: VarBuilder, hp: &EdgeTamHyperParams) -> Result<Self> {
        let d = hp.sam_embed_dim;
        let num_mask_tokens = hp.sam_n_multimask + 1;
        let ln_cfg = LayerNormConfig::default();

        let iou_token = vb.get((1, d), "iou_token.weight")?;
        let mask_tokens = vb.get((num_mask_tokens, d), "mask_tokens.weight")?;
        let obj_score_token = if hp.pred_obj_scores {
            Some(vb.get((1, d), "obj_score_token.weight")?)
        } else {
            None
        };

        let mut twoway_blocks = Vec::with_capacity(hp.sam_dec_depth);
        for i in 0..hp.sam_dec_depth {
            twoway_blocks.push(TwoWayBlock::load(
                vb.pp(format!("twoway.{i}")),
                d,
                hp.sam_mlp_dim,
            )?);
        }

        let final_attn = SamAttention::load(vb.pp("final_attn"), d, 128, 8)?;
        let final_norm = layer_norm(d, ln_cfg, vb.pp("final_norm"))?;

        let pw_cfg = Conv2dConfig::default();

        let up1 = Deconv2x2::load(vb.pp("upscale.0"), d, 64)?;
        let up1_norm = layer_norm(64, ln_cfg, vb.pp("upscale.1"))?;
        let up2 = Deconv2x2::load(vb.pp("upscale.3"), 64, 32)?;

        let conv_s0 = conv2d(d, 32, 1, pw_cfg, vb.pp("conv_s0"))?;
        let conv_s1 = conv2d(d, 64, 1, pw_cfg, vb.pp("conv_s1"))?;

        let mut hyper_mlps = Vec::with_capacity(num_mask_tokens);
        for m in 0..num_mask_tokens {
            hyper_mlps.push(MlpHead::load(
                vb.pp(format!("hyper.{m}")),
                d,
                d,
                32,
                3,
                false,
            )?);
        }

        let iou_head = MlpHead::load(
            vb.pp("iou_prediction_head"),
            d,
            d,
            num_mask_tokens,
            hp.sam_iou_head_depth,
            true,
        )?;

        let obj_head = if hp.pred_obj_scores {
            Some(MlpHead::load(
                vb.pp("pred_obj_score_head"),
                d,
                d,
                1,
                3,
                false,
            )?)
        } else {
            None
        };

        debug!(
            depth = twoway_blocks.len(),
            num_mask_tokens,
            pred_obj_scores = hp.pred_obj_scores,
            "loaded SAM mask decoder"
        );

        Ok(Self {
            iou_token,
            mask_tokens,
            obj_score_token,
            twoway_blocks,
            final_attn,
            final_norm,
            up1,
            up1_norm,
            up2,
            conv_s0,
            conv_s1,
            hyper_mlps,
            iou_head,
            obj_head,
        })
    }

    /// Decode masks, IoU predictions, object score, and SAM output token.
    /// - `image_feats`: `[B, D, H, W]`
    /// - `image_pe`: `[B, D, H, W]`
    /// - `sparse_emb`: `[B, N_pts, D]`
    /// - `dense_emb`: `[B, D, H, W]`
    /// - `feat_s0`: `[B, D, H*4, W*4]`
    /// - `feat_s1`: `[B, D, H*2, W*2]`
    pub fn forward(
        &self,
        image_feats: &Tensor,
        image_pe: &Tensor,
        sparse_emb: &Tensor,
        dense_emb: &Tensor,
        feat_s0: &Tensor,
        feat_s1: &Tensor,
    ) -> Result<SamDecoderOutput> {
        let (b, d, h, w) = image_feats.dims4()?;
        let has_obj = self.obj_score_token.is_some();

        let output_tokens = if let Some(obj_tok) = &self.obj_score_token {
            Tensor::cat(&[obj_tok, &self.iou_token, &self.mask_tokens], 0)?
        } else {
            Tensor::cat(&[&self.iou_token, &self.mask_tokens], 0)?
        };
        let output_tokens = output_tokens
            .unsqueeze(0)?
            .broadcast_as((b, output_tokens.dim(0)?, d))?
            .contiguous()?;
        let tokens = Tensor::cat(&[&output_tokens, sparse_emb], 1)?; // [B, n_special + N_pts, D]

        // Flatten spatial dimensions to [B, H*W, D]
        let src = (image_feats + dense_emb)?
            .reshape((b, d, h * w))?
            .transpose(1, 2)?
            .contiguous()?;
        let pos_src = image_pe
            .reshape((b, d, h * w))?
            .transpose(1, 2)?
            .contiguous()?;

        let mut queries = tokens.clone();
        let mut keys = src;
        let query_pe = tokens;
        let key_pe = pos_src;

        for (i, blk) in self.twoway_blocks.iter().enumerate() {
            let (q_next, k_next) = blk.forward(queries, keys, &query_pe, &key_pe, i == 0)?;
            queries = q_next;
            keys = k_next;
        }

        // Final attention: tokens -> image
        let q = (&queries + &query_pe)?;
        let k = (&keys + &key_pe)?;
        let attn = self.final_attn.forward(&q, &k, &keys)?;
        let queries = self.final_norm.forward(&(&queries + &attn)?)?;

        let s = usize::from(has_obj);
        let num_masks = self.hyper_mlps.len();
        let iou_token_out = queries.narrow(1, s, 1)?.squeeze(1)?; // [B, D]
        let mask_tokens_out = queries.narrow(1, s + 1, num_masks)?; // [B, 4, D]
        let sam_token = mask_tokens_out.narrow(1, 0, 1)?.squeeze(1)?; // [B, D]

        // Upscale image embeddings with FPN high-res skip connections
        let src_img = keys.transpose(1, 2)?.contiguous()?.reshape((b, d, h, w))?;
        let hs1 = self.conv_s1.forward(feat_s1)?;
        let up1 = (self.up1.forward(&src_img)? + &hs1)?;
        let up1 = layer_norm_2d(&up1, &self.up1_norm)?.gelu_erf()?;

        let hs0 = self.conv_s0.forward(feat_s0)?;
        let up2 = (self.up2.forward(&up1)? + &hs0)?.gelu_erf()?; // [B, 32, H*4, W*4]

        let (_, c_up, h4, w4) = up2.dims4()?;
        let up_flat = up2.reshape((b, c_up, h4 * w4))?; // [B, 32, H4*W4]

        let mut mask_list = Vec::with_capacity(num_masks);
        for (m, hyper) in self.hyper_mlps.iter().enumerate() {
            let tok = mask_tokens_out.narrow(1, m, 1)?; // [B, 1, D]
            let w_m = hyper.forward(&tok)?; // [B, 1, 32]
            let mask_m = w_m.matmul(&up_flat)?.reshape((b, 1, h4, w4))?;
            mask_list.push(mask_m);
        }
        let mask_refs: Vec<&Tensor> = mask_list.iter().collect();
        let masks = Tensor::cat(&mask_refs, 1)?; // [B, 4, H4, W4]

        let iou_pred = self.iou_head.forward(&iou_token_out)?; // [B, 4]
        let obj_score = if let (Some(obj_head), true) = (&self.obj_head, has_obj) {
            let obj_tok = queries.narrow(1, 0, 1)?.squeeze(1)?;
            obj_head.forward(&obj_tok)?
        } else {
            Tensor::full(10.0f32, (b, 1), image_feats.device())?.to_dtype(DType::F32)?
        };

        Ok(SamDecoderOutput {
            masks,
            iou_pred,
            obj_score,
            sam_token,
        })
    }
}
