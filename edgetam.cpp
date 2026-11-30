#define _USE_MATH_DEFINES

#include "edgetam.h"

/* ggml */
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml-cpu.h"
#include "ggml.h"

#ifdef GGML_USE_METAL
#include "ggml-metal.h"
#endif

/* stb (implementation compiled here -- order is pinned) */
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION

#ifdef _WIN32
#include <direct.h>
#include <io.h>
#define popen  _popen
#define pclose _pclose
#define mkdir(path, mode) _mkdir(path)
#define EDGETAM_NULL_DEV   "NUL"
#define EDGETAM_POPEN_READ "rb"
#else
#include <sys/stat.h>
#define EDGETAM_NULL_DEV   "/dev/null"
#define EDGETAM_POPEN_READ "r"
#endif

/* C++ standard library */
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "stb_image_write.h"

/* Logging: 0=silent, 1=summary timing, 2=verbose progress. Override with
   -DEDGETAM_LOG_LEVEL=0 at build time for zero-overhead silent builds. */
#ifndef EDGETAM_LOG_LEVEL
#define EDGETAM_LOG_LEVEL 1
#endif
#define EDGETAM_LOG(level, ...) \
    do { if ((level) <= EDGETAM_LOG_LEVEL) fprintf(stderr, __VA_ARGS__); } while (0)


/*****************************************************************************
** Constants
*****************************************************************************/

static constexpr uint32_t EDGETAM_FILE_MAGIC   = 0x73616D32;  // "sam2"-compatible EdgeTAM magic
static constexpr int      EDGETAM_FILE_VERSION = 1;


/*****************************************************************************
** Internal Data Types -- Hyperparameters
*****************************************************************************/

struct edgetam_hparams {
    // ── Model type ───────────────────────────────────────────────────────
    

    // ── SAM3 fields (unchanged) ─────────────────────────────────────────
    int32_t img_size        = 1008;
    int32_t patch_size      = 14;
    int32_t vit_embed_dim   = 1024;
    int32_t vit_depth       = 32;
    int32_t vit_num_heads   = 16;
    int32_t vit_mlp_dim     = 4736;  // 1024 * 4.625
    int32_t vit_window_size = 24;
    int32_t n_global_attn   = 4;
    int32_t global_attn_idx[4] = {7, 15, 23, 31};

    int32_t text_width      = 1024;
    int32_t text_heads      = 16;
    int32_t text_layers     = 24;
    int32_t text_ctx_len    = 32;
    int32_t text_vocab_size = 49408;
    int32_t text_out_dim    = 256;

    int32_t neck_dim        = 256;

    int32_t fenc_layers     = 6;
    int32_t fenc_heads      = 8;
    int32_t fenc_ffn_dim    = 2048;

    int32_t ddec_layers       = 6;
    int32_t ddec_heads        = 8;
    int32_t ddec_ffn_dim      = 2048;
    int32_t ddec_num_queries  = 200;

    int32_t geom_layers        = 3;
    int32_t n_presence_tokens  = 1;
    int32_t n_geom_queries     = 4;

    int32_t sam_embed_dim     = 256;
    int32_t sam_dec_depth     = 2;
    int32_t sam_n_multimask   = 3;
    int32_t sam_iou_head_depth = 3;

    int32_t mem_out_dim     = 64;
    int32_t mem_attn_layers = 4;
    int32_t num_maskmem     = 7;
    int32_t max_obj_ptrs    = 16;

    int32_t n_amb_experts   = 2;

    int32_t visual_only     = 0;  // 1 = no text encoder / detector path

    // ── SAM2-specific Hiera backbone fields ─────────────────────────────
    int32_t hiera_embed_dim      = 144;
    int32_t hiera_num_heads      = 2;
    int32_t hiera_num_stages     = 4;
    int32_t hiera_stages[4]      = {2, 6, 36, 4};
    int32_t hiera_q_pool         = 3;
    int32_t hiera_window_spec[4] = {8, 4, 16, 8};
    int32_t hiera_global_n       = 3;
    int32_t hiera_global_idx[8]  = {23, 33, 43, 0, 0, 0, 0, 0};
    int32_t hiera_pos_embed_bkg_h = 7;
    int32_t hiera_pos_embed_bkg_w = 7;

    int32_t fpn_top_down_n         = 2;
    int32_t fpn_top_down_levels[4] = {2, 3, 0, 0};
    int32_t scalp                  = 1;

    // ── SAM2-specific memory/tracking flags ─────────────────────────────
    int32_t sigmoid_scale_x100                  = 2000;
    int32_t sigmoid_bias_x100                   = -1000;
    int32_t use_high_res_features               = 1;
    int32_t use_obj_ptrs_in_encoder             = 1;
    int32_t pred_obj_scores                     = 1;
    int32_t use_multimask_token_for_obj_ptr     = 1;
    int32_t directly_add_no_mem_embed           = 1;
    int32_t non_overlap_masks_for_mem_enc       = 1;
    int32_t binarize_mask_from_pts              = 0;
    int32_t multimask_output_for_tracking       = 1;
    int32_t multimask_min_pt_num                = 0;
    int32_t multimask_max_pt_num                = 1;
    int32_t fixed_no_obj_ptr                    = 1;
    int32_t iou_prediction_use_sigmoid          = 1;
    int32_t use_mask_input_as_output            = 1;
    int32_t multimask_output_in_sam             = 1;
    int32_t is_sam2_1                           = 1;  // 0 = SAM2.0, 1 = SAM2.1

    // ── EdgeTAM-specific fields ─────────────────────────────────────
    int32_t backbone_type             = 1;   // 1=hiera, 2=repvit
    int32_t repvit_num_stages         = 4;
    int32_t repvit_stages[4]          = {2, 2, 14, 2};
    int32_t repvit_channels[4]        = {48, 96, 192, 384};
    int32_t repvit_se_ratio_x100      = 25;

    int32_t has_perceiver             = 0;
    int32_t perceiver_depth           = 0;
    int32_t perceiver_dim             = 0;
    int32_t perceiver_n_latents_1d    = 0;
    int32_t perceiver_n_latents_2d    = 0;
    int32_t perceiver_ff_mult         = 0;

    int32_t mem_attn_ca_type          = 0;   // 0=RoPEv1, 1=RoPEv2
    int32_t mem_attn_ca_q_size        = 32;
    int32_t mem_attn_ca_k_size        = 32;

    // ── SAM3 derived helpers ────────────────────────────────────────────
    int32_t n_img_embd() const { return img_size / patch_size; }            // 72
    int32_t n_img_tokens() const { return n_img_embd() * n_img_embd(); }    // 5184
    int32_t vit_head_dim() const { return vit_embed_dim / vit_num_heads; }  // 64

    bool is_global_attn(int layer) const {
        for (int i = 0; i < n_global_attn; ++i) {
            if (global_attn_idx[i] == layer) return true;
        }
        return false;
    }

    // ── EdgeTAM derived helpers ────────────────────────────────────────
    bool is_edgetam() const { return true; }

    int32_t edgetam_feat_size() const { return img_size / 16; }  // 1024/16 = 64

    // ── SAM2 derived helpers ────────────────────────────────────────────
    bool is_sam2() const { return false; }

    int32_t hiera_total_blocks() const {
        int s = 0;
        for (int i = 0; i < hiera_num_stages; ++i) s += hiera_stages[i];
        return s;
    }

    int32_t hiera_feat_size() const {
        int s = img_size / 4;
        int n_pools = (hiera_q_pool < hiera_num_stages) ? hiera_q_pool : hiera_num_stages - 1;
        for (int i = 0; i < n_pools; ++i) s /= 2;
        for (int i = 0; i < scalp; ++i) s *= 2;
        return s;
    }

    int32_t hiera_stage_dim(int stage) const {
        int d = hiera_embed_dim;
        for (int i = 0; i < stage; ++i) d *= 2;
        return d;
    }

    int32_t hiera_stage_heads(int stage) const {
        int h = hiera_num_heads;
        for (int i = 0; i < stage; ++i) h *= 2;
        return h;
    }

    int32_t hiera_stage_spatial(int stage) const {
        int s = img_size / 4;
        for (int i = 1; i <= stage && i <= hiera_q_pool; ++i) s /= 2;
        return s;
    }

    float sigmoid_scale() const { return sigmoid_scale_x100 / 100.0f; }
    float sigmoid_bias()  const { return sigmoid_bias_x100  / 100.0f; }

    // Feature size for the active backbone
    int32_t feat_size() const {
        if (is_edgetam()) return edgetam_feat_size();
        if (is_sam2()) return hiera_feat_size();
        return n_img_embd();
    }

    bool is_hiera_global_attn(int block_idx) const {
        for (int i = 0; i < hiera_global_n; ++i) {
            if (hiera_global_idx[i] == block_idx) return true;
        }
        return false;
    }
};

// Compute feat_size for an arbitrary img_size.
static int edgetam_effective_feat_size(const edgetam_hparams& hp, int img_size) {
    if (hp.is_edgetam()) {
        return img_size / 16;
    }
    if (hp.is_sam2()) {
        int s = img_size / 4;
        int n_pools = std::min(hp.hiera_q_pool, hp.hiera_num_stages - 1);
        for (int i = 0; i < n_pools; ++i) s /= 2;
        for (int i = 0; i < hp.scalp; ++i) s *= 2;
        return s;
    }
    return img_size / hp.patch_size;
}


/*
** ── SAM Prompt Encoder ───────────────────────────────────────────────────
*/

struct edgetam_sam_prompt_enc {
    struct ggml_tensor* pe_gaussian         = nullptr;  // [2, 128]
    struct ggml_tensor* point_embed[4]      = {};       // neg, pos, box_tl, box_br
    struct ggml_tensor* not_a_point_embed   = nullptr;  // [256]
    struct ggml_tensor* no_mask_embed       = nullptr;  // [256]
    struct ggml_tensor* mask_ds_conv_w[3]   = {};
    struct ggml_tensor* mask_ds_conv_b[3]   = {};
    struct ggml_tensor* mask_ds_norm_w[2]   = {};
    struct ggml_tensor* mask_ds_norm_b[2]   = {};
};

/*
** ── SAM Mask Decoder ─────────────────────────────────────────────────────
*/

struct edgetam_sam_attn {
    struct ggml_tensor* q_w   = nullptr;
    struct ggml_tensor* q_b   = nullptr;
    struct ggml_tensor* k_w   = nullptr;
    struct ggml_tensor* k_b   = nullptr;
    struct ggml_tensor* v_w   = nullptr;
    struct ggml_tensor* v_b   = nullptr;
    struct ggml_tensor* out_w = nullptr;
    struct ggml_tensor* out_b = nullptr;
};

struct edgetam_twoway_block {
    edgetam_sam_attn    self_attn;
    edgetam_sam_attn    ca_tok2img;
    edgetam_sam_attn    ca_img2tok;
    struct ggml_tensor* norm1_w   = nullptr;
    struct ggml_tensor* norm1_b   = nullptr;
    struct ggml_tensor* norm2_w   = nullptr;
    struct ggml_tensor* norm2_b   = nullptr;
    struct ggml_tensor* norm3_w   = nullptr;
    struct ggml_tensor* norm3_b   = nullptr;
    struct ggml_tensor* norm4_w   = nullptr;
    struct ggml_tensor* norm4_b   = nullptr;
    struct ggml_tensor* mlp_fc1_w = nullptr;
    struct ggml_tensor* mlp_fc1_b = nullptr;
    struct ggml_tensor* mlp_fc2_w = nullptr;
    struct ggml_tensor* mlp_fc2_b = nullptr;
};

struct edgetam_sam_mask_dec {
    struct ggml_tensor*              iou_token       = nullptr;  // [1, 256]
    struct ggml_tensor*              mask_tokens     = nullptr;  // [4, 256]
    struct ggml_tensor*              obj_score_token = nullptr;  // [1, 256]

    std::vector<edgetam_twoway_block> twoway_blocks;           // [2]

    edgetam_sam_attn                 final_attn;
    struct ggml_tensor*              final_norm_w    = nullptr;
    struct ggml_tensor*              final_norm_b    = nullptr;

    // upscaling
    struct ggml_tensor* up1_w        = nullptr;
    struct ggml_tensor* up1_b        = nullptr;
    struct ggml_tensor* up1_norm_w   = nullptr;
    struct ggml_tensor* up1_norm_b   = nullptr;
    struct ggml_tensor* up2_w        = nullptr;
    struct ggml_tensor* up2_b        = nullptr;

    // high-res feature convolutions
    struct ggml_tensor* conv_s0_w    = nullptr;
    struct ggml_tensor* conv_s0_b    = nullptr;
    struct ggml_tensor* conv_s1_w    = nullptr;
    struct ggml_tensor* conv_s1_b    = nullptr;

    // hypernetwork MLPs: 4 masks x 3 layers
    struct ggml_tensor* hyper_w[4][3]  = {};
    struct ggml_tensor* hyper_b[4][3]  = {};

    // IoU prediction head (3 layers)
    struct ggml_tensor* iou_head_w[3]  = {};
    struct ggml_tensor* iou_head_b[3]  = {};

    // object score head (3 layers)
    struct ggml_tensor* obj_head_w[3]  = {};
    struct ggml_tensor* obj_head_b[3]  = {};
};

/*
** ── Memory Encoder ───────────────────────────────────────────────────────
*/

struct edgetam_mem_enc {
    struct ggml_tensor* ds_conv_w[5]      = {};
    struct ggml_tensor* ds_conv_b[5]      = {};
    struct ggml_tensor* ds_norm_w[4]      = {};
    struct ggml_tensor* ds_norm_b[4]      = {};
    struct ggml_tensor* pix_proj_w        = nullptr;
    struct ggml_tensor* pix_proj_b        = nullptr;
    struct ggml_tensor* fuser_dw_w[2]     = {};
    struct ggml_tensor* fuser_dw_b[2]     = {};
    struct ggml_tensor* fuser_norm_w[2]   = {};
    struct ggml_tensor* fuser_norm_b[2]   = {};
    struct ggml_tensor* fuser_fc1_w[2]    = {};
    struct ggml_tensor* fuser_fc1_b[2]    = {};
    struct ggml_tensor* fuser_fc2_w[2]    = {};
    struct ggml_tensor* fuser_fc2_b[2]    = {};
    struct ggml_tensor* fuser_gamma[2]    = {};
    struct ggml_tensor* out_proj_w        = nullptr;
    struct ggml_tensor* out_proj_b        = nullptr;
    struct ggml_tensor* tpos[7]           = {};
};

/*
** ── Memory Attention (Tracker Transformer) ───────────────────────────────
*/

struct edgetam_mem_attn_layer {
    struct ggml_tensor* sa_q_w    = nullptr;
    struct ggml_tensor* sa_q_b    = nullptr;
    struct ggml_tensor* sa_k_w    = nullptr;
    struct ggml_tensor* sa_k_b    = nullptr;
    struct ggml_tensor* sa_v_w    = nullptr;
    struct ggml_tensor* sa_v_b    = nullptr;
    struct ggml_tensor* sa_out_w  = nullptr;
    struct ggml_tensor* sa_out_b  = nullptr;
    struct ggml_tensor* norm1_w   = nullptr;
    struct ggml_tensor* norm1_b   = nullptr;
    struct ggml_tensor* ca_q_w    = nullptr;
    struct ggml_tensor* ca_q_b    = nullptr;
    struct ggml_tensor* ca_k_w    = nullptr;
    struct ggml_tensor* ca_k_b    = nullptr;
    struct ggml_tensor* ca_v_w    = nullptr;
    struct ggml_tensor* ca_v_b    = nullptr;
    struct ggml_tensor* ca_out_w  = nullptr;
    struct ggml_tensor* ca_out_b  = nullptr;
    struct ggml_tensor* norm2_w   = nullptr;
    struct ggml_tensor* norm2_b   = nullptr;
    struct ggml_tensor* ffn_fc1_w = nullptr;
    struct ggml_tensor* ffn_fc1_b = nullptr;
    struct ggml_tensor* ffn_fc2_w = nullptr;
    struct ggml_tensor* ffn_fc2_b = nullptr;
    struct ggml_tensor* norm3_w   = nullptr;
    struct ggml_tensor* norm3_b   = nullptr;
};

struct edgetam_mem_attn {
    std::vector<edgetam_mem_attn_layer> layers;
};

struct edgetam_fpn_level {
    struct ggml_tensor* conv_w = nullptr;  // Conv2d(backbone_ch, d_model, k=1)
    struct ggml_tensor* conv_b = nullptr;
};

struct edgetam_fpn_neck {
    edgetam_fpn_level levels[4];
};

/*
** ── EdgeTAM RepViT Backbone ─────────────────────────────────────────────
*/

struct edgetam_repvit_block {
    // Token mixer: single fused DW 3×3 (after RepVGG reparameterization)
    struct ggml_tensor* tm_w         = nullptr;  // [3, 3, 1, ch]
    struct ggml_tensor* tm_b         = nullptr;  // [ch]

    // Squeeze-and-excitation (only on even-indexed blocks)
    bool has_se = false;
    struct ggml_tensor* se_fc1_w     = nullptr;  // [1, 1, ch, ch_rd]
    struct ggml_tensor* se_fc1_b     = nullptr;  // [ch_rd]
    struct ggml_tensor* se_fc2_w     = nullptr;  // [1, 1, ch_rd, ch]
    struct ggml_tensor* se_fc2_b     = nullptr;  // [ch]

    // Channel mixer: 1×1 expand → GELU → 1×1 project
    struct ggml_tensor* cm_conv1_w   = nullptr;  // [1, 1, ch, ch*2]
    struct ggml_tensor* cm_conv1_b   = nullptr;  // [ch*2]
    struct ggml_tensor* cm_conv2_w   = nullptr;  // [1, 1, ch*2, ch]
    struct ggml_tensor* cm_conv2_b   = nullptr;  // [ch]
};

struct edgetam_repvit_downsample {
    // Pre-block (RepViT block at prev-stage channels, no SE)
    edgetam_repvit_block pre_block;

    // Spatial downsample: DW Conv 3×3, stride=2
    struct ggml_tensor* spatial_w    = nullptr;  // [3, 3, 1, ch_in]
    struct ggml_tensor* spatial_b    = nullptr;  // [ch_in]

    // Channel expand: 1×1 Conv
    struct ggml_tensor* channel_w    = nullptr;  // [1, 1, ch_in, ch_out]
    struct ggml_tensor* channel_b    = nullptr;  // [ch_out]

    // FFN: 1×1 expand → GELU → 1×1 project
    struct ggml_tensor* ffn_conv1_w  = nullptr;  // [1, 1, ch_out, ch_out*2]
    struct ggml_tensor* ffn_conv1_b  = nullptr;  // [ch_out*2]
    struct ggml_tensor* ffn_conv2_w  = nullptr;  // [1, 1, ch_out*2, ch_out]
    struct ggml_tensor* ffn_conv2_b  = nullptr;  // [ch_out]
};

struct edgetam_repvit_stage {
    std::vector<edgetam_repvit_block> blocks;
    bool has_downsample = false;
    edgetam_repvit_downsample downsample;
};

struct edgetam_repvit {
    // Stem: 2 conv layers (3→24→48, each stride 2)
    struct ggml_tensor* stem_conv1_w = nullptr;  // [3, 3, 3, 24]
    struct ggml_tensor* stem_conv1_b = nullptr;  // [24]
    struct ggml_tensor* stem_conv2_w = nullptr;  // [3, 3, 24, 48]
    struct ggml_tensor* stem_conv2_b = nullptr;  // [48]

    edgetam_repvit_stage stages[4];
};

/*
** ── EdgeTAM Spatial Perceiver ───────────────────────────────────────────
*/

struct edgetam_perceiver_layer {
    // Cross-attention (latents attend to features)
    struct ggml_tensor* ca_norm_latents_w = nullptr;
    struct ggml_tensor* ca_norm_latents_b = nullptr;
    struct ggml_tensor* ca_norm_x_w       = nullptr;
    struct ggml_tensor* ca_norm_x_b       = nullptr;
    struct ggml_tensor* ca_q_w            = nullptr;  // [64, 64] no bias
    struct ggml_tensor* ca_kv_w           = nullptr;  // [128, 64] no bias
    struct ggml_tensor* ca_out_w          = nullptr;  // [64, 64] no bias

    // FFN after cross-attention
    struct ggml_tensor* ff_norm_w         = nullptr;
    struct ggml_tensor* ff_norm_b         = nullptr;
    struct ggml_tensor* ff_fc1_w          = nullptr;  // [256, 64] no bias
    struct ggml_tensor* ff_fc2_w          = nullptr;  // [64, 256] no bias

    // Self-attention on latents
    struct ggml_tensor* sa_norm_w         = nullptr;
    struct ggml_tensor* sa_norm_b         = nullptr;
    struct ggml_tensor* sa_q_w            = nullptr;  // [64, 64] no bias
    struct ggml_tensor* sa_kv_w           = nullptr;  // [128, 64] no bias
    struct ggml_tensor* sa_out_w          = nullptr;  // [64, 64] no bias

    // FFN after self-attention
    struct ggml_tensor* sa_ff_norm_w      = nullptr;
    struct ggml_tensor* sa_ff_norm_b      = nullptr;
    struct ggml_tensor* sa_ff_fc1_w       = nullptr;  // [256, 64]
    struct ggml_tensor* sa_ff_fc2_w       = nullptr;  // [64, 256]
};

struct edgetam_perceiver {
    struct ggml_tensor* latents_1d        = nullptr;  // [256, 64]
    struct ggml_tensor* latents_2d        = nullptr;  // [256, 64]
    struct ggml_tensor* norm_w            = nullptr;  // [64]
    struct ggml_tensor* norm_b            = nullptr;  // [64]

    std::vector<edgetam_perceiver_layer> layers;
};

/*****************************************************************************
** Top-Level Opaque Types (defined here, forward-declared in sam3.h)
*****************************************************************************/

struct edgetam_model {
    edgetam_hparams        hparams;
    ggml_type              weight_type = GGML_TYPE_F16;

    // ── EdgeTAM backbone & neck ─────────────────────────────────────────
    edgetam_repvit         repvit;
    edgetam_fpn_neck       fpn_neck;
    edgetam_perceiver      perceiver;

    // ── SAM prompt encoder / mask decoder / memory ──────────────────────
    edgetam_sam_prompt_enc sam_pe;
    edgetam_sam_mask_dec   sam_dec;
    edgetam_mem_enc        mem_enc;
    edgetam_mem_attn       mem_attn;

    // object pointer projection
    struct ggml_tensor* obj_ptr_proj_w[3]  = {};
    struct ggml_tensor* obj_ptr_proj_b[3]  = {};
    struct ggml_tensor* no_obj_ptr         = nullptr;
    struct ggml_tensor* obj_ptr_tpos_w     = nullptr;
    struct ggml_tensor* obj_ptr_tpos_b     = nullptr;

    // standalone tracker top-level tensors
    struct ggml_tensor* no_mem_embed         = nullptr;  // [1, 1, 256]
    struct ggml_tensor* no_mem_pos_enc       = nullptr;  // [1, 1, 256]
    struct ggml_tensor* no_obj_embed_spatial = nullptr;  // [1, 64]
    struct ggml_tensor* mem_attn_norm_w      = nullptr;
    struct ggml_tensor* mem_attn_norm_b      = nullptr;

    // ggml backend
    struct ggml_context*    ctx     = nullptr;
    ggml_backend_t          backend = nullptr;
    ggml_backend_buffer_t   buffer  = nullptr;

    // tensor lookup
    std::map<std::string, struct ggml_tensor*> tensors;
};

struct edgetam_state {
    // cached backbone outputs
    struct ggml_tensor* vit_output       = nullptr;  // [1, embed, H, W]
    struct ggml_tensor* neck_det[4]      = {};       // FPN levels (det path)
    struct ggml_tensor* neck_trk[4]      = {};       // FPN levels (trk path)
    struct ggml_tensor* neck_det_pe[4]   = {};       // sinusoidal PE
    struct ggml_tensor* neck_trk_pe[4]   = {};

    int orig_width  = 0;
    int orig_height = 0;
    int n_threads   = 4;

    int encode_img_size  = 0;  // effective img_size for encoding (0 = hp.img_size)
    int encode_feat_size = 0;  // effective feat_size for the active backbone

    struct ggml_context*  ctx     = nullptr;
    ggml_backend_t        backend = nullptr;
    ggml_backend_buffer_t buffer  = nullptr;
    struct ggml_gallocr*  galloc  = nullptr;

    // PE buffer: holds sinusoidal PE tensors for neck outputs
    struct ggml_context*  pe_ctx  = nullptr;
    ggml_backend_buffer_t pe_buf  = nullptr;

    // Cached SAM prompt encoder embeddings (read from GPU once, reused)
    bool pe_cache_valid = false;
    std::vector<float> pe_gauss_cache;      // [2 * num_pos_feats]
    float point_emb_cache[4][256]   = {};
    float not_a_point_cache[256]    = {};
    float no_mask_emb_cache[256]    = {};
    std::vector<float> dense_pe_cache;      // [D * H * H] -- PE grid
    std::vector<float> dense_nomask_cache;  // [D * H * H] -- no-mask tiled
};

/*
** ── Video Tracker State ──────────────────────────────────────────────────
*/

struct edgetam_masklet {
    int   instance_id = -1;
    int   first_frame = -1;
    int   last_seen   = -1;
    float last_score  = 0.0f;
    bool  confirmed   = false;
    int   mds_sum     = 0;

    // last predicted mask logits (owned by tracker ctx)
    struct ggml_tensor* mask_logits = nullptr;  // [1, 1, 288, 288]
    struct ggml_tensor* obj_ptr = nullptr;      // [1, 256]
};

struct edgetam_memory_slot {
    struct ggml_tensor* spatial_feats  = nullptr;  // [64, 72, 72]
    struct ggml_tensor* spatial_pe     = nullptr;  // [64, 72, 72]
    int                 frame_index    = -1;
    bool                is_cond_frame  = false;
};

struct edgetam_tracker {
    edgetam_visual_track_params params;
    int frame_index  = 0;
    int next_inst_id = 1;

    std::vector<edgetam_masklet> masklets;
    std::vector<edgetam_masklet> pending;

    std::map<int, std::vector<edgetam_memory_slot>> mem_banks;
    std::map<int, std::vector<std::pair<int, struct ggml_tensor*>>> ptr_banks;

    struct ggml_context* ctx = nullptr;
    ggml_backend_buffer_t buffer = nullptr;

    // Per-tensor backend buffers allocated by edgetam_encode_memory / edgetam_store_obj_ptr.
    // Tracked here so they can be freed on tracker reset.
    std::vector<ggml_backend_buffer_t> owned_buffers;

    // Cached PE / RoPE data — pure functions of fixed hyperparameters, computed once.
    bool pe_caches_valid = false;
    std::vector<float> cached_sinpe_256;       // edgetam_sinusoidal_pe_2d(72, 72, 256)
    std::vector<float> cached_sinpe_64;        // edgetam_sinusoidal_pe_2d(72, 72, 64)
    std::vector<float> cached_axial_cis_reord; // reordered axial CIS for RoPE Q

    // EdgeTAM-specific: RoPE for 16x16 grid (cross-attn K on perceiver 2D latents)
    std::vector<float> cached_axial_cis_k16_reord; // [2, 128, 256] for 16x16 grid
};

// Resolve effective img_size / feat_size from state (which may override hp defaults).
static int edgetam_eff_img_size(const edgetam_state& s, const edgetam_hparams& hp) {
    return (s.encode_img_size > 0) ? s.encode_img_size : hp.img_size;
}
static int edgetam_eff_feat_size(const edgetam_state& s, const edgetam_hparams& hp) {
    return (s.encode_feat_size > 0) ? s.encode_feat_size : hp.feat_size();
}

/*****************************************************************************
** Internal Helper Declarations
*****************************************************************************/

// graph execution
static bool edgetam_graph_compute(ggml_backend_t backend, struct ggml_cgraph* graph, int n_threads);

// ggml building blocks
static struct ggml_tensor* edgetam_layer_norm(struct ggml_context* ctx,
                                           struct ggml_tensor* x,
                                           struct ggml_tensor* w,
                                           struct ggml_tensor* b);

static struct ggml_tensor* edgetam_layer_norm_2d(struct ggml_context* ctx,
                                              struct ggml_tensor* x,
                                              struct ggml_tensor* w,
                                              struct ggml_tensor* b);

static bool edgetam_copy_tensor_to_f32(struct ggml_tensor * t,
                                    std::vector<float> & output);

/*****************************************************************************
** Internal Helper Implementations
*****************************************************************************/

static bool edgetam_graph_compute(ggml_backend_t backend, struct ggml_cgraph* graph, int n_threads) {
    if (ggml_backend_is_cpu(backend)) {
        ggml_backend_cpu_set_n_threads(backend, n_threads);
    }
    const enum ggml_status status = ggml_backend_graph_compute(backend, graph);
    if (status != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "%s: graph compute failed: %s\n",
                __func__, ggml_status_to_string(status));
        return false;
    }
    return true;
}

static void edgetam_name_tensorf(struct ggml_tensor* t, const char* fmt, int index) {
    if (!t) {
        return;
    }
    char name[64];
    snprintf(name, sizeof(name), fmt, index);
    ggml_set_name(t, name);
}

static struct ggml_tensor* edgetam_layer_norm(struct ggml_context* ctx,
                                           struct ggml_tensor* x,
                                           struct ggml_tensor* w,
                                           struct ggml_tensor* b) {
    x = ggml_norm(ctx, x, 1e-5f);
    x = ggml_mul_inplace(ctx, x, w);
    if (b) {
        x = ggml_add_inplace(ctx, x, b);
    }
    return x;
}

static struct ggml_tensor* edgetam_layer_norm_2d(struct ggml_context* ctx,
                                              struct ggml_tensor* x,
                                              struct ggml_tensor* w,
                                              struct ggml_tensor* b) {
    // x is [C, H, W, B] in ggml layout — norm over C dimension (dim 0)
    x = ggml_norm(ctx, x, 1e-6f);
    // w, b are [C, 1, 1] — broadcast multiply/add
    x = ggml_mul_inplace(ctx, x, w);
    if (b) {
        x = ggml_add_inplace(ctx, x, b);
    }
    return x;
}

// Read tensor data from backend into a float buffer, handling F32, F16, and
// quantized types.  n = number of float elements to produce.
static void edgetam_read_f32(struct ggml_tensor* t, float* dst, int64_t n) {
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(t, dst, 0, n * sizeof(float));
    } else if (t->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> tmp(n);
        ggml_backend_tensor_get(t, tmp.data(), 0, n * sizeof(ggml_fp16_t));
        ggml_fp16_to_fp32_row(tmp.data(), dst, (int)n);
    } else if (ggml_is_quantized(t->type)) {
        const size_t nbytes = ggml_nbytes(t);
        std::vector<uint8_t> raw(nbytes);
        ggml_backend_tensor_get(t, raw.data(), 0, nbytes);
        const auto * traits = ggml_get_type_traits(t->type);
        traits->to_float(raw.data(), dst, n);
    } else {
        fprintf(stderr, "%s: unsupported tensor type %d\n", __func__, (int)t->type);
    }
}

static struct ggml_tensor* edgetam_conv_transpose_weight(struct ggml_context* ctx,
                                                      struct ggml_tensor* w) {
    return w->type == GGML_TYPE_F16 ? w : ggml_cast(ctx, w, GGML_TYPE_F16);
}

// ── EdgeTAM-specific hparams extension ────────────────────────────────────

static bool edgetam_load_extra_hparams(std::ifstream& fin, edgetam_hparams& hp) {
    auto rd = [&](int32_t& v) { fin.read(reinterpret_cast<char*>(&v), 4); };
    rd(hp.repvit_num_stages);
    for (int i = 0; i < 4; ++i) rd(hp.repvit_stages[i]);
    for (int i = 0; i < 4; ++i) rd(hp.repvit_channels[i]);
    rd(hp.repvit_se_ratio_x100);
    rd(hp.has_perceiver);
    rd(hp.perceiver_depth);
    rd(hp.perceiver_dim);
    rd(hp.perceiver_n_latents_1d);
    rd(hp.perceiver_n_latents_2d);
    rd(hp.perceiver_ff_mult);
    rd(hp.mem_attn_ca_type);
    rd(hp.mem_attn_ca_q_size);
    rd(hp.mem_attn_ca_k_size);
    return !fin.fail();
}

// ── SAM2-specific loading ─────────────────────────────────────────────────

static bool edgetam_load_hparams(std::ifstream& fin, edgetam_hparams& hp) {
    auto rd = [&](int32_t& v) { fin.read(reinterpret_cast<char*>(&v), 4); };

    rd(hp.img_size);
    int32_t backbone_type;
    rd(backbone_type);  // 1 = hiera

    rd(hp.hiera_embed_dim);
    rd(hp.hiera_num_heads);
    rd(hp.hiera_num_stages);
    for (int i = 0; i < 4; ++i) rd(hp.hiera_stages[i]);
    rd(hp.hiera_global_n);
    for (int i = 0; i < 8; ++i) rd(hp.hiera_global_idx[i]);
    rd(hp.hiera_q_pool);
    for (int i = 0; i < 4; ++i) rd(hp.hiera_window_spec[i]);
    rd(hp.hiera_pos_embed_bkg_h);
    rd(hp.hiera_pos_embed_bkg_w);
    rd(hp.scalp);

    rd(hp.neck_dim);
    rd(hp.fpn_top_down_n);
    for (int i = 0; i < 4; ++i) rd(hp.fpn_top_down_levels[i]);

    rd(hp.sam_embed_dim);
    rd(hp.sam_dec_depth);
    rd(hp.sam_n_multimask);
    rd(hp.sam_iou_head_depth);

    rd(hp.mem_out_dim);
    rd(hp.mem_attn_layers);
    rd(hp.num_maskmem);
    rd(hp.max_obj_ptrs);

    rd(hp.sigmoid_scale_x100);
    rd(hp.sigmoid_bias_x100);

    rd(hp.use_high_res_features);
    rd(hp.use_obj_ptrs_in_encoder);
    rd(hp.pred_obj_scores);
    rd(hp.use_multimask_token_for_obj_ptr);
    rd(hp.directly_add_no_mem_embed);
    rd(hp.non_overlap_masks_for_mem_enc);
    rd(hp.binarize_mask_from_pts);
    rd(hp.multimask_output_for_tracking);
    rd(hp.multimask_min_pt_num);
    rd(hp.multimask_max_pt_num);
    rd(hp.fixed_no_obj_ptr);
    rd(hp.iou_prediction_use_sigmoid);
    rd(hp.use_mask_input_as_output);
    rd(hp.multimask_output_in_sam);
    rd(hp.is_sam2_1);

    hp.backbone_type = backbone_type;
    if (backbone_type == 2) {
        // EdgeTAM: read extended hparams
        if (!edgetam_load_extra_hparams(fin, hp)) return false;
        // EdgeTAM model
    } else {
        return false;  // not EdgeTAM
    }

    return !fin.fail();
}

static void edgetam_print_hparams(const edgetam_hparams& hp) {
    fprintf(stderr, "  model_type        = EdgeTAM\n");
    fprintf(stderr, "  img_size          = %d\n", hp.img_size);
    fprintf(stderr, "  backbone_type     = %d (repvit)\n", hp.backbone_type);
    fprintf(stderr, "  repvit_stages     = [%d, %d, %d, %d]\n",
            hp.repvit_stages[0], hp.repvit_stages[1],
            hp.repvit_stages[2], hp.repvit_stages[3]);
    fprintf(stderr, "  repvit_channels   = [%d, %d, %d, %d]\n",
            hp.repvit_channels[0], hp.repvit_channels[1],
            hp.repvit_channels[2], hp.repvit_channels[3]);
    fprintf(stderr, "  repvit_se_ratio   = %d/100\n", hp.repvit_se_ratio_x100);
    fprintf(stderr, "  has_perceiver     = %d\n", hp.has_perceiver);
    fprintf(stderr, "  perceiver_depth   = %d\n", hp.perceiver_depth);
    fprintf(stderr, "  perceiver_dim     = %d\n", hp.perceiver_dim);
    fprintf(stderr, "  neck_dim          = %d\n", hp.neck_dim);
    fprintf(stderr, "  sam_embed_dim     = %d\n", hp.sam_embed_dim);
    fprintf(stderr, "  mem_attn_layers   = %d\n", hp.mem_attn_layers);
    fprintf(stderr, "  num_maskmem       = %d\n", hp.num_maskmem);
    fprintf(stderr, "  feat_size         = %d\n", hp.edgetam_feat_size());
    fprintf(stderr, "  mem_attn_ca_type  = %d\n", hp.mem_attn_ca_type);
}

static int edgetam_make_divisible(int v, int divisor) {
    int new_v = std::max(divisor, (v + divisor / 2) / divisor * divisor);
    // Make sure round-down doesn't go below 90% of v
    if (new_v < (int)(0.9f * v)) new_v += divisor;
    return new_v;
}

static void edgetam_register_tensors(edgetam_model& model) {
    const auto& hp = model.hparams;
    auto& tensors = model.tensors;
    auto ctx = model.ctx;
    const ggml_type WTYPE = model.weight_type;
    const int64_t WBLK = ggml_blck_size(WTYPE);

    auto T1f = [&](const std::string& name, int64_t d0) -> ggml_tensor* {
        auto* t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, d0);
        ggml_set_name(t, name.c_str());
        tensors[name] = t;
        return t;
    };
    auto T2 = [&](const std::string& name, int64_t d0, int64_t d1) -> ggml_tensor* {
        const ggml_type type = (d0 % WBLK == 0) ? WTYPE : GGML_TYPE_F32;
        auto* t = ggml_new_tensor_2d(ctx, type, d0, d1);
        ggml_set_name(t, name.c_str());
        tensors[name] = t;
        return t;
    };
    auto T2f = [&](const std::string& name, int64_t d0, int64_t d1) -> ggml_tensor* {
        auto* t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d0, d1);
        ggml_set_name(t, name.c_str());
        tensors[name] = t;
        return t;
    };
    auto T3f = [&](const std::string& name, int64_t d0, int64_t d1, int64_t d2) -> ggml_tensor* {
        auto* t = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d0, d1, d2);
        ggml_set_name(t, name.c_str());
        tensors[name] = t;
        return t;
    };
    auto T4 = [&](const std::string& name, int64_t d0, int64_t d1, int64_t d2, int64_t d3) -> ggml_tensor* {
        const ggml_type type = (d0 % WBLK == 0) ? WTYPE : GGML_TYPE_F32;
        auto* t = ggml_new_tensor_4d(ctx, type, d0, d1, d2, d3);
        ggml_set_name(t, name.c_str());
        tensors[name] = t;
        return t;
    };
    auto T4f = [&](const std::string& name, int64_t d0, int64_t d1, int64_t d2, int64_t d3) -> ggml_tensor* {
        auto* t = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d0, d1, d2, d3);
        ggml_set_name(t, name.c_str());
        tensors[name] = t;
        return t;
    };

    const int D = hp.neck_dim;        // 256
    const int MD = hp.mem_out_dim;    // 64
    const int FFN = 2048;             // SAM/memory MLP hidden dim

    // ── RepViT backbone ──────────────────────────────────────────────────
    // Stem
    model.repvit.stem_conv1_w = T4f("repvit.stem.conv1.weight", 3, 3, 3, 24);
    model.repvit.stem_conv1_b = T1f("repvit.stem.conv1.bias", 24);
    model.repvit.stem_conv2_w = T4f("repvit.stem.conv2.weight", 3, 3, 24, 48);
    model.repvit.stem_conv2_b = T1f("repvit.stem.conv2.bias", 48);

    // Stages
    for (int s = 0; s < hp.repvit_num_stages; ++s) {
        int ch = hp.repvit_channels[s];
        int ch_rd = edgetam_make_divisible((int)(ch * hp.repvit_se_ratio_x100 / 100.0f), 8);
        int n_blocks = hp.repvit_stages[s];

        auto& stage = model.repvit.stages[s];
        stage.blocks.resize(n_blocks);

        for (int b = 0; b < n_blocks; ++b) {
            auto& blk = stage.blocks[b];
            auto p = "repvit.stages." + std::to_string(s) + ".blocks." + std::to_string(b);

            // Token mixer DW conv 3×3
            blk.tm_w = T4f(p + ".tm.weight", 3, 3, 1, ch);
            blk.tm_b = T1f(p + ".tm.bias", ch);

            // SE on even-indexed blocks only
            if (b % 2 == 0) {
                blk.has_se = true;
                blk.se_fc1_w = T4f(p + ".se.fc1.weight", 1, 1, ch, ch_rd);
                blk.se_fc1_b = T1f(p + ".se.fc1.bias", ch_rd);
                blk.se_fc2_w = T4f(p + ".se.fc2.weight", 1, 1, ch_rd, ch);
                blk.se_fc2_b = T1f(p + ".se.fc2.bias", ch);
            }

            // Channel mixer
            blk.cm_conv1_w = T4f(p + ".cm.conv1.weight", 1, 1, ch, ch * 2);
            blk.cm_conv1_b = T1f(p + ".cm.conv1.bias", ch * 2);
            blk.cm_conv2_w = T4f(p + ".cm.conv2.weight", 1, 1, ch * 2, ch);
            blk.cm_conv2_b = T1f(p + ".cm.conv2.bias", ch);
        }

        // Downsample (stages 1, 2, 3 have downsamples — at start of each new stage)
        if (s > 0) {
            stage.has_downsample = true;
            auto& ds = stage.downsample;
            int ch_prev = hp.repvit_channels[s - 1];
            auto dp = "repvit.stages." + std::to_string(s) + ".ds";

            // Pre-block (at previous stage channels, no SE)
            ds.pre_block.tm_w = T4f(dp + ".pre.tm.weight", 3, 3, 1, ch_prev);
            ds.pre_block.tm_b = T1f(dp + ".pre.tm.bias", ch_prev);
            ds.pre_block.has_se = false;
            ds.pre_block.cm_conv1_w = T4f(dp + ".pre.cm.conv1.weight", 1, 1, ch_prev, ch_prev * 2);
            ds.pre_block.cm_conv1_b = T1f(dp + ".pre.cm.conv1.bias", ch_prev * 2);
            ds.pre_block.cm_conv2_w = T4f(dp + ".pre.cm.conv2.weight", 1, 1, ch_prev * 2, ch_prev);
            ds.pre_block.cm_conv2_b = T1f(dp + ".pre.cm.conv2.bias", ch_prev);

            // Spatial downsample
            ds.spatial_w = T4f(dp + ".spatial.weight", 3, 3, 1, ch_prev);
            ds.spatial_b = T1f(dp + ".spatial.bias", ch_prev);

            // Channel expand
            ds.channel_w = T4f(dp + ".channel.weight", 1, 1, ch_prev, ch);
            ds.channel_b = T1f(dp + ".channel.bias", ch);

            // FFN
            ds.ffn_conv1_w = T4f(dp + ".ffn.conv1.weight", 1, 1, ch, ch * 2);
            ds.ffn_conv1_b = T1f(dp + ".ffn.conv1.bias", ch * 2);
            ds.ffn_conv2_w = T4f(dp + ".ffn.conv2.weight", 1, 1, ch * 2, ch);
            ds.ffn_conv2_b = T1f(dp + ".ffn.conv2.bias", ch);
        }
    }

    // ── FPN neck (4 lateral 1×1 convs) ───────────────────────────────────
    // backbone_channel_list = [ch3, ch2, ch1, ch0] (reversed: highest dim first)
    for (int i = 0; i < 4; ++i) {
        int stage = hp.repvit_num_stages - 1 - i;
        int ch = hp.repvit_channels[stage];
        auto p = "fpn.convs." + std::to_string(i);
        model.fpn_neck.levels[i].conv_w = T4(p + ".weight", 1, 1, ch, D);
        model.fpn_neck.levels[i].conv_b = T1f(p + ".bias", D);
    }

    // ── Perceiver (if present) ───────────────────────────────────────────
    if (hp.has_perceiver) {
        int pd = hp.perceiver_dim;  // typically 64
        int ff_dim = pd * hp.perceiver_ff_mult;

        model.perceiver.latents_1d = T2f("perceiver.latents", pd, hp.perceiver_n_latents_1d);
        model.perceiver.latents_2d = T2f("perceiver.latents_2d", pd, hp.perceiver_n_latents_2d);
        model.perceiver.norm_w = T1f("perceiver.norm.weight", pd);
        model.perceiver.norm_b = T1f("perceiver.norm.bias", pd);

        model.perceiver.layers.resize(hp.perceiver_depth);
        for (int i = 0; i < hp.perceiver_depth; ++i) {
            auto& ly = model.perceiver.layers[i];
            auto p = "perceiver.layers." + std::to_string(i);

            // Cross-attention
            ly.ca_norm_latents_w = T1f(p + ".ca.norm_latents.weight", pd);
            ly.ca_norm_latents_b = T1f(p + ".ca.norm_latents.bias", pd);
            ly.ca_norm_x_w       = T1f(p + ".ca.norm_x.weight", pd);
            ly.ca_norm_x_b       = T1f(p + ".ca.norm_x.bias", pd);
            ly.ca_q_w            = T2(p + ".ca.q.weight", pd, pd);
            ly.ca_kv_w           = T2(p + ".ca.kv.weight", pd, 2 * pd);
            ly.ca_out_w          = T2(p + ".ca.out.weight", pd, pd);

            // FFN after cross-attention
            ly.ff_norm_w = T1f(p + ".ff.norm.weight", pd);
            ly.ff_norm_b = T1f(p + ".ff.norm.bias", pd);
            ly.ff_fc1_w  = T2(p + ".ff.fc1.weight", pd, ff_dim);
            ly.ff_fc2_w  = T2(p + ".ff.fc2.weight", ff_dim, pd);

            // Self-attention on latents
            ly.sa_norm_w = T1f(p + ".sa.norm.weight", pd);
            ly.sa_norm_b = T1f(p + ".sa.norm.bias", pd);
            ly.sa_q_w    = T2(p + ".sa.q.weight", pd, pd);
            ly.sa_kv_w   = T2(p + ".sa.kv.weight", pd, 2 * pd);
            ly.sa_out_w  = T2(p + ".sa.out.weight", pd, pd);

            // FFN after self-attention
            ly.sa_ff_norm_w = T1f(p + ".sa_ff.norm.weight", pd);
            ly.sa_ff_norm_b = T1f(p + ".sa_ff.norm.bias", pd);
            ly.sa_ff_fc1_w  = T2(p + ".sa_ff.fc1.weight", pd, ff_dim);
            ly.sa_ff_fc2_w  = T2(p + ".sa_ff.fc2.weight", ff_dim, pd);
        }
    }

    // ── SAM prompt encoder (shared) ──────────────────────────────────────
    model.sam_pe.pe_gaussian = T2f("sam_pe.pe_gaussian", 2, 128);
    for (int i = 0; i < 4; ++i)
        model.sam_pe.point_embed[i] = T2f("sam_pe.point_embeddings." + std::to_string(i) + ".weight", D, 1);
    model.sam_pe.not_a_point_embed = T2f("sam_pe.not_a_point_embed.weight", D, 1);
    model.sam_pe.no_mask_embed = T2f("sam_pe.no_mask_embed.weight", D, 1);

    model.sam_pe.mask_ds_conv_w[0] = T4("sam_pe.mask_ds.0.weight", 2, 2, 1, 4);
    model.sam_pe.mask_ds_conv_b[0] = T1f("sam_pe.mask_ds.0.bias", 4);
    model.sam_pe.mask_ds_norm_w[0] = T1f("sam_pe.mask_ds.1.weight", 4);
    model.sam_pe.mask_ds_norm_b[0] = T1f("sam_pe.mask_ds.1.bias", 4);
    model.sam_pe.mask_ds_conv_w[1] = T4("sam_pe.mask_ds.3.weight", 2, 2, 4, 16);
    model.sam_pe.mask_ds_conv_b[1] = T1f("sam_pe.mask_ds.3.bias", 16);
    model.sam_pe.mask_ds_norm_w[1] = T1f("sam_pe.mask_ds.4.weight", 16);
    model.sam_pe.mask_ds_norm_b[1] = T1f("sam_pe.mask_ds.4.bias", 16);
    model.sam_pe.mask_ds_conv_w[2] = T4("sam_pe.mask_ds.6.weight", 1, 1, 16, D);
    model.sam_pe.mask_ds_conv_b[2] = T1f("sam_pe.mask_ds.6.bias", D);

    // ── SAM mask decoder (shared) ────────────────────────────────────────
    model.sam_dec.iou_token = T2f("sam_dec.iou_token.weight", D, 1);
    model.sam_dec.mask_tokens = T2f("sam_dec.mask_tokens.weight", D, 4);
    if (hp.pred_obj_scores) {
        model.sam_dec.obj_score_token = T2f("sam_dec.obj_score_token.weight", D, 1);
    }

    model.sam_dec.twoway_blocks.resize(hp.sam_dec_depth);
    for (int i = 0; i < hp.sam_dec_depth; ++i) {
        auto& blk = model.sam_dec.twoway_blocks[i];
        auto p = "sam_dec.twoway." + std::to_string(i);

        auto reg_attn = [&](edgetam_sam_attn& a, const std::string& pfx, int in_dim, int out_dim) {
            a.q_w = T2(pfx + ".q_proj.weight", in_dim, out_dim);
            a.q_b = T1f(pfx + ".q_proj.bias", out_dim);
            a.k_w = T2(pfx + ".k_proj.weight", in_dim, out_dim);
            a.k_b = T1f(pfx + ".k_proj.bias", out_dim);
            a.v_w = T2(pfx + ".v_proj.weight", in_dim, out_dim);
            a.v_b = T1f(pfx + ".v_proj.bias", out_dim);
            a.out_w = T2(pfx + ".out_proj.weight", out_dim, in_dim);
            a.out_b = T1f(pfx + ".out_proj.bias", in_dim);
        };

        reg_attn(blk.self_attn, p + ".sa", D, D);
        reg_attn(blk.ca_tok2img, p + ".cross_attn_token_to_image", D, 128);
        reg_attn(blk.ca_img2tok, p + ".cross_attn_image_to_token", D, 128);

        blk.norm1_w = T1f(p + ".norm1.weight", D);
        blk.norm1_b = T1f(p + ".norm1.bias", D);
        blk.norm2_w = T1f(p + ".norm2.weight", D);
        blk.norm2_b = T1f(p + ".norm2.bias", D);
        blk.norm3_w = T1f(p + ".norm3.weight", D);
        blk.norm3_b = T1f(p + ".norm3.bias", D);
        blk.norm4_w = T1f(p + ".norm4.weight", D);
        blk.norm4_b = T1f(p + ".norm4.bias", D);

        blk.mlp_fc1_w = T2(p + ".mlp.lin1.weight", D, FFN);
        blk.mlp_fc1_b = T1f(p + ".mlp.lin1.bias", FFN);
        blk.mlp_fc2_w = T2(p + ".mlp.lin2.weight", FFN, D);
        blk.mlp_fc2_b = T1f(p + ".mlp.lin2.bias", D);
    }

    // Final attention
    {
        auto reg_attn = [&](edgetam_sam_attn& a, const std::string& pfx, int in_dim, int out_dim) {
            a.q_w = T2(pfx + ".q_proj.weight", in_dim, out_dim);
            a.q_b = T1f(pfx + ".q_proj.bias", out_dim);
            a.k_w = T2(pfx + ".k_proj.weight", in_dim, out_dim);
            a.k_b = T1f(pfx + ".k_proj.bias", out_dim);
            a.v_w = T2(pfx + ".v_proj.weight", in_dim, out_dim);
            a.v_b = T1f(pfx + ".v_proj.bias", out_dim);
            a.out_w = T2(pfx + ".out_proj.weight", out_dim, in_dim);
            a.out_b = T1f(pfx + ".out_proj.bias", in_dim);
        };
        reg_attn(model.sam_dec.final_attn, "sam_dec.final_attn", D, 128);
    }
    model.sam_dec.final_norm_w = T1f("sam_dec.final_norm.weight", D);
    model.sam_dec.final_norm_b = T1f("sam_dec.final_norm.bias", D);

    // Upscaling
    model.sam_dec.up1_w = T4("sam_dec.upscale.0.weight", 2, 2, 64, D);
    model.sam_dec.up1_b = T1f("sam_dec.upscale.0.bias", 64);
    model.sam_dec.up1_norm_w = T1f("sam_dec.upscale.1.weight", 64);
    model.sam_dec.up1_norm_b = T1f("sam_dec.upscale.1.bias", 64);
    model.sam_dec.up2_w = T4("sam_dec.upscale.3.weight", 2, 2, 32, 64);
    model.sam_dec.up2_b = T1f("sam_dec.upscale.3.bias", 32);

    // High-res feature convolutions
    model.sam_dec.conv_s0_w = T4("sam_dec.conv_s0.weight", 1, 1, D, 32);
    model.sam_dec.conv_s0_b = T1f("sam_dec.conv_s0.bias", 32);
    model.sam_dec.conv_s1_w = T4("sam_dec.conv_s1.weight", 1, 1, D, 64);
    model.sam_dec.conv_s1_b = T1f("sam_dec.conv_s1.bias", 64);

    // Hypernetwork MLPs (4 × 3 layers: 256→256→256→32)
    for (int m = 0; m < 4; ++m) {
        for (int j = 0; j < 3; ++j) {
            int in_d = D, out_d = (j == 2) ? 32 : D;
            auto bp = "sam_dec.hyper." + std::to_string(m) + ".layers." + std::to_string(j);
            model.sam_dec.hyper_w[m][j] = T2(bp + ".weight", in_d, out_d);
            model.sam_dec.hyper_b[m][j] = T1f(bp + ".bias", out_d);
        }
    }

    // IoU head (3 layers: 256→256→256→4)
    for (int j = 0; j < 3; ++j) {
        int out_d = (j == 2) ? 4 : D;
        auto bp = "sam_dec.iou_prediction_head.layers." + std::to_string(j);
        model.sam_dec.iou_head_w[j] = T2(bp + ".weight", D, out_d);
        model.sam_dec.iou_head_b[j] = T1f(bp + ".bias", out_d);
    }

    // Object score head
    if (hp.pred_obj_scores) {
        for (int j = 0; j < 3; ++j) {
            int out_d = (j == 2) ? 1 : D;
            auto bp = "sam_dec.pred_obj_score_head.layers." + std::to_string(j);
            model.sam_dec.obj_head_w[j] = T2(bp + ".weight", D, out_d);
            model.sam_dec.obj_head_b[j] = T1f(bp + ".bias", out_d);
        }
    }

    // ── Memory encoder (shared) ──────────────────────────────────────────
    int ds_channels[] = {1, 4, 16, 64, 256};
    int ds_indices[]  = {0, 3, 6, 9, 12};
    int norm_indices[] = {1, 4, 7, 10};
    for (int s = 0; s < 4; ++s) {
        auto si = std::to_string(ds_indices[s]);
        model.mem_enc.ds_conv_w[s] = T4("mem_enc.ds." + si + ".weight", 3, 3, ds_channels[s], ds_channels[s + 1]);
        model.mem_enc.ds_conv_b[s] = T1f("mem_enc.ds." + si + ".bias", ds_channels[s + 1]);
        auto ni = std::to_string(norm_indices[s]);
        model.mem_enc.ds_norm_w[s] = T1f("mem_enc.ds." + ni + ".weight", ds_channels[s + 1]);
        model.mem_enc.ds_norm_b[s] = T1f("mem_enc.ds." + ni + ".bias", ds_channels[s + 1]);
    }
    model.mem_enc.ds_conv_w[4] = T4("mem_enc.ds.12.weight", 1, 1, D, D);
    model.mem_enc.ds_conv_b[4] = T1f("mem_enc.ds.12.bias", D);

    model.mem_enc.pix_proj_w = T4("mem_enc.pix_feat_proj.weight", 1, 1, D, D);
    model.mem_enc.pix_proj_b = T1f("mem_enc.pix_feat_proj.bias", D);

    for (int i = 0; i < 2; ++i) {
        auto p = "mem_enc.fuser." + std::to_string(i);
        model.mem_enc.fuser_dw_w[i] = T4(p + ".dwconv.weight", 7, 7, 1, D);
        model.mem_enc.fuser_dw_b[i] = T1f(p + ".dwconv.bias", D);
        model.mem_enc.fuser_norm_w[i] = T1f(p + ".norm.weight", D);
        model.mem_enc.fuser_norm_b[i] = T1f(p + ".norm.bias", D);
        model.mem_enc.fuser_fc1_w[i] = T2(p + ".pwconv1.weight", D, 1024);
        model.mem_enc.fuser_fc1_b[i] = T1f(p + ".pwconv1.bias", 1024);
        model.mem_enc.fuser_fc2_w[i] = T2(p + ".pwconv2.weight", 1024, D);
        model.mem_enc.fuser_fc2_b[i] = T1f(p + ".pwconv2.bias", D);
        model.mem_enc.fuser_gamma[i] = T1f(p + ".gamma", D);
    }

    model.mem_enc.out_proj_w = T4("mem_enc.out_proj.weight", 1, 1, D, MD);
    model.mem_enc.out_proj_b = T1f("mem_enc.out_proj.bias", MD);
    model.mem_enc.tpos[0] = T4f("mem_enc.tpos_enc", MD, 1, 1, hp.num_maskmem);

    // ── Memory attention (shared) ────────────────────────────────────────
    model.mem_attn.layers.resize(hp.mem_attn_layers);
    model.mem_attn_norm_w = T1f("mem_attn.norm.weight", D);
    model.mem_attn_norm_b = T1f("mem_attn.norm.bias", D);

    for (int i = 0; i < hp.mem_attn_layers; ++i) {
        auto& ly = model.mem_attn.layers[i];
        auto p = "mem_attn.layers." + std::to_string(i);
        ly.sa_q_w = T2(p + ".sa.q_proj.weight", D, D);
        ly.sa_q_b = T1f(p + ".sa.q_proj.bias", D);
        ly.sa_k_w = T2(p + ".sa.k_proj.weight", D, D);
        ly.sa_k_b = T1f(p + ".sa.k_proj.bias", D);
        ly.sa_v_w = T2(p + ".sa.v_proj.weight", D, D);
        ly.sa_v_b = T1f(p + ".sa.v_proj.bias", D);
        ly.sa_out_w = T2(p + ".sa.out_proj.weight", D, D);
        ly.sa_out_b = T1f(p + ".sa.out_proj.bias", D);
        ly.norm1_w = T1f(p + ".norm1.weight", D);
        ly.norm1_b = T1f(p + ".norm1.bias", D);
        ly.ca_q_w = T2(p + ".ca.q_proj.weight", D, D);
        ly.ca_q_b = T1f(p + ".ca.q_proj.bias", D);
        ly.ca_k_w = T2(p + ".ca.k_proj.weight", MD, D);
        ly.ca_k_b = T1f(p + ".ca.k_proj.bias", D);
        ly.ca_v_w = T2(p + ".ca.v_proj.weight", MD, D);
        ly.ca_v_b = T1f(p + ".ca.v_proj.bias", D);
        ly.ca_out_w = T2(p + ".ca.out_proj.weight", D, D);
        ly.ca_out_b = T1f(p + ".ca.out_proj.bias", D);
        ly.norm2_w = T1f(p + ".norm2.weight", D);
        ly.norm2_b = T1f(p + ".norm2.bias", D);
        ly.ffn_fc1_w = T2(p + ".linear1.weight", D, FFN);
        ly.ffn_fc1_b = T1f(p + ".linear1.bias", FFN);
        ly.ffn_fc2_w = T2(p + ".linear2.weight", FFN, D);
        ly.ffn_fc2_b = T1f(p + ".linear2.bias", D);
        ly.norm3_w = T1f(p + ".norm3.weight", D);
        ly.norm3_b = T1f(p + ".norm3.bias", D);
    }

    // ── Object pointer projection (shared) ───────────────────────────────
    for (int j = 0; j < 3; ++j) {
        auto bp = "obj_ptr_proj.layers." + std::to_string(j);
        model.obj_ptr_proj_w[j] = T2(bp + ".weight", D, D);
        model.obj_ptr_proj_b[j] = T1f(bp + ".bias", D);
    }
    model.no_obj_ptr = T2f("no_obj_ptr", D, 1);
    if (hp.is_sam2_1) {
        model.obj_ptr_tpos_w = T2("obj_ptr_tpos_proj.weight", D, MD);
        model.obj_ptr_tpos_b = T1f("obj_ptr_tpos_proj.bias", MD);
    }

    // ── EdgeTAM top-level tensors ────────────────────────────────────────
    model.no_mem_embed = T3f("no_mem_embed", D, 1, 1);
    model.no_mem_pos_enc = T3f("no_mem_pos_enc", D, 1, 1);
    if (hp.is_sam2_1) {
        model.no_obj_embed_spatial = T2f("no_obj_embed_spatial", MD, 1);
    }
    T4f("trk_mask_ds.weight", 4, 4, 1, 1);
    T1f("trk_mask_ds.bias", 1);
}

// Register all tensor names in the model struct so we can look them up by name
// when loading from the binary file. This creates ggml tensors with no_alloc
// (metadata only) and populates model.tensors.
static bool edgetam_load_tensors(std::ifstream& fin, edgetam_model& model, int n_tensors) {
    int n_loaded = 0;
    for (int t = 0; t < n_tensors; ++t) {
        int32_t n_dims, name_len, dtype;
        fin.read(reinterpret_cast<char*>(&n_dims), 4);
        fin.read(reinterpret_cast<char*>(&name_len), 4);
        fin.read(reinterpret_cast<char*>(&dtype), 4);
        if (fin.fail()) break;

        // Read shape (reversed in file)
        std::vector<int64_t> shape(n_dims);
        for (int i = 0; i < n_dims; ++i) {
            int32_t d;
            fin.read(reinterpret_cast<char*>(&d), 4);
            shape[i] = d;
        }

        // Read name
        std::string name(name_len, '\0');
        fin.read(&name[0], name_len);

        // Skip to 32-byte alignment
        size_t pos = fin.tellg();
        size_t pad = (32 - pos % 32) % 32;
        if (pad > 0) fin.seekg(pad, std::ios::cur);

        // Look up tensor — every tensor in the file must be registered
        auto it = model.tensors.find(name);
        if (it == model.tensors.end()) {
            fprintf(stderr, "%s: unknown tensor '%s' in file (not registered by model)\n",
                    __func__, name.c_str());
            return false;
        }

        auto* tensor = it->second;

        // Compute element count and data size from file dtype
        int64_t n_el = 1;
        for (auto d : shape) n_el *= d;

        const ggml_type file_type = static_cast<ggml_type>(dtype);
        size_t bytes;
        if (ggml_is_quantized(file_type)) {
            const int64_t n_rows = n_el / shape[0];
            bytes = ggml_row_size(file_type, shape[0]) * n_rows;
        } else {
            const size_t file_elem_size = (file_type == GGML_TYPE_F16) ? 2 : 4;
            bytes = n_el * file_elem_size;
        }

        // Read into a temporary CPU buffer, then copy to backend
        std::vector<char> buf(bytes);
        fin.read(buf.data(), bytes);
        if (fin.fail()) {
            fprintf(stderr, "%s: failed to read tensor '%s'\n", __func__, name.c_str());
            return false;
        }

        // If the file dtype matches the registered tensor type, copy directly.
        // Otherwise, convert as needed (f16<->f32, or dequantize->f32).
        if (file_type == tensor->type) {
            ggml_backend_tensor_set(tensor, buf.data(), 0, bytes);
        } else if (file_type == GGML_TYPE_F16 && tensor->type == GGML_TYPE_F32) {
            // Convert f16 → f32
            std::vector<float> f32_buf(n_el);
            ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t*>(buf.data()),
                                  f32_buf.data(), n_el);
            ggml_backend_tensor_set(tensor, f32_buf.data(), 0, n_el * sizeof(float));
        } else if (file_type == GGML_TYPE_F32 && tensor->type == GGML_TYPE_F16) {
            // Convert f32 → f16
            std::vector<ggml_fp16_t> f16_buf(n_el);
            ggml_fp32_to_fp16_row(reinterpret_cast<const float*>(buf.data()),
                                  f16_buf.data(), n_el);
            ggml_backend_tensor_set(tensor, f16_buf.data(), 0, n_el * sizeof(ggml_fp16_t));
        } else if (ggml_is_quantized(file_type) && tensor->type == GGML_TYPE_F32) {
            // Dequantize → f32 (e.g., embedding stored quantized but registered as f32)
            const auto * traits = ggml_get_type_traits(file_type);
            if (!traits->to_float) {
                fprintf(stderr, "%s: no dequantize function for '%s' (type=%s)\n",
                        __func__, name.c_str(), ggml_type_name(file_type));
                return false;
            }
            std::vector<float> f32_buf(n_el);
            traits->to_float(buf.data(), f32_buf.data(), n_el);
            ggml_backend_tensor_set(tensor, f32_buf.data(), 0, n_el * sizeof(float));
        } else {
            fprintf(stderr, "%s: unsupported type conversion for '%s' (file=%s, tensor=%s)\n",
                    __func__, name.c_str(), ggml_type_name(file_type),
                    ggml_type_name(tensor->type));
            return false;
        }
        n_loaded++;
    }

    fprintf(stderr, "%s: loaded %d tensors (registered %zu)\n",
            __func__, n_loaded, model.tensors.size());

    if (n_loaded != (int)model.tensors.size()) {
        fprintf(stderr, "%s: tensor count mismatch: file has %d, model registered %zu\n",
                __func__, n_loaded, model.tensors.size());
        return false;
    }
    return true;
}

/*****************************************************************************
** Model loading — public API
*****************************************************************************/

std::shared_ptr<edgetam_model> edgetam_load_model(const edgetam_params& params) {
    fprintf(stderr, "%s: loading model from '%s'\n", __func__, params.model_path.c_str());

    std::ifstream fin(params.model_path, std::ios::binary);
    if (!fin) {
        fprintf(stderr, "%s: failed to open '%s'\n", __func__, params.model_path.c_str());
        return nullptr;
    }

    // ── Read + validate header ───────────────────────────────────────────
    uint32_t magic;
    int32_t version, ftype, n_tensors;
    fin.read(reinterpret_cast<char*>(&magic), 4);
    fin.read(reinterpret_cast<char*>(&version), 4);
    fin.read(reinterpret_cast<char*>(&ftype), 4);
    fin.read(reinterpret_cast<char*>(&n_tensors), 4);

    if (magic != EDGETAM_FILE_MAGIC || version != EDGETAM_FILE_VERSION) {
        fprintf(stderr, "%s: invalid EdgeTAM file (magic=0x%08x, version=%d)\n",
                __func__, magic, version);
        return nullptr;
    }
    fprintf(stderr, "%s: EdgeTAM format v%d, ftype %d, %d tensors\n",
            __func__, version, ftype, n_tensors);

    std::shared_ptr<edgetam_model> model(new edgetam_model(), [](edgetam_model* m) {
        edgetam_free_model(*m);
        delete m;
    });
    {
        ggml_type wtype;
        switch (ftype) {
            case 0:  wtype = GGML_TYPE_F32;  break;
            case 1:  wtype = GGML_TYPE_F16;  break;
            case 2:  wtype = GGML_TYPE_Q4_0; break;
            case 3:  wtype = GGML_TYPE_Q4_1; break;
            case 8:  wtype = GGML_TYPE_Q8_0; break;
            default:
                fprintf(stderr, "%s: unsupported ftype: %d\n", __func__, ftype);
                return nullptr;
        }
        model->weight_type = wtype;
    }

    // ── Read hyperparameters ─────────────────────────────────────────────
    if (!edgetam_load_hparams(fin, model->hparams)) {
        fprintf(stderr, "%s: failed to read EdgeTAM hyperparameters\n", __func__);
        return nullptr;
    }
    edgetam_print_hparams(model->hparams);

    // ── Init backend ─────────────────────────────────────────────────────
#ifdef GGML_USE_METAL
    if (params.use_gpu) {
        fprintf(stderr, "%s: using Metal backend\n", __func__);
        model->backend = ggml_backend_metal_init();
    }
#endif
    if (!model->backend) {
        fprintf(stderr, "%s: using CPU backend\n", __func__);
        model->backend = ggml_backend_cpu_init();
    }
    if (!model->backend) {
        fprintf(stderr, "%s: failed to init backend\n", __func__);
        return nullptr;
    }

    // ── Create ggml context (no_alloc — we use backend_alloc_ctx_tensors)
    // Estimate: ~3000 tensors, generous overhead
    size_t ctx_size = ggml_tensor_overhead() * 4096 + ggml_graph_overhead();
    struct ggml_init_params ctx_params = {
        /*.mem_size   =*/ctx_size,
        /*.mem_buffer =*/nullptr,
        /*.no_alloc   =*/true,
    };
    model->ctx = ggml_init(ctx_params);
    if (!model->ctx) {
        fprintf(stderr, "%s: failed to init ggml context\n", __func__);
        return nullptr;
    }

    // ── Register all tensor shapes ───────────────────────────────────────
    edgetam_register_tensors(*model);
    fprintf(stderr, "%s: registered %zu tensors\n", __func__, model->tensors.size());

    // ── Allocate backend buffer for all tensors ──────────────────────────
    model->buffer = ggml_backend_alloc_ctx_tensors(model->ctx, model->backend);
    if (!model->buffer) {
        fprintf(stderr, "%s: failed to allocate tensor buffer\n", __func__);
        return nullptr;
    }
    fprintf(stderr, "%s: buffer size = %.2f MB\n", __func__,
            ggml_backend_buffer_get_size(model->buffer) / (1024.0 * 1024.0));

    // ── Load tensor data from file ───────────────────────────────────────
    if (!edgetam_load_tensors(fin, *model, n_tensors)) {
        fprintf(stderr, "%s: failed to load tensors\n", __func__);
        return nullptr;
    }



    fprintf(stderr, "%s: model loaded successfully\n", __func__);
    return model;
}

void edgetam_free_model(edgetam_model& model) {
    if (model.buffer) {
        ggml_backend_buffer_free(model.buffer);
        model.buffer = nullptr;
    }
    if (model.ctx) {
        ggml_free(model.ctx);
        model.ctx = nullptr;
    }
    if (model.backend) {
        ggml_backend_free(model.backend);
        model.backend = nullptr;
    }
}



/*****************************************************************************
** Inference state
*****************************************************************************/

// Deleter implementations for opaque types
void edgetam_state_deleter::operator()(edgetam_state* p) const {
    if (p) {
        edgetam_free_state(*p);
        delete p;
    }
}

void edgetam_tracker_deleter::operator()(edgetam_tracker* p) const {
    if (p) {
        edgetam_tracker_reset(*p);
        delete p;
    }
}

edgetam_state_ptr edgetam_create_state(const edgetam_model& model,
                                 const edgetam_params& params) {
    edgetam_state_ptr state(new edgetam_state());
    state->backend = model.backend;
    state->n_threads = (params.n_threads > 0)
                           ? params.n_threads
                           : std::max(1u, std::thread::hardware_concurrency());

    const auto& hp = model.hparams;
    int eis = (params.encode_img_size > 0) ? params.encode_img_size : hp.img_size;
    state->encode_img_size  = eis;
    state->encode_feat_size = edgetam_effective_feat_size(hp, eis);
    if (eis != hp.img_size) {
        fprintf(stderr, "%s: encode_img_size=%d (model native=%d), feat_size=%d (native=%d)\n",
                __func__, eis, hp.img_size, state->encode_feat_size, hp.feat_size());
    }

    return state;
}

void edgetam_state_set_orig_dims(edgetam_state& state, int w, int h) {
    state.orig_width = w;
    state.orig_height = h;
}

void edgetam_free_state(edgetam_state& state) {
    if (state.galloc) {
        ggml_gallocr_free(state.galloc);
        state.galloc = nullptr;
    }
    if (state.buffer) {
        ggml_backend_buffer_free(state.buffer);
        state.buffer = nullptr;
    }
    if (state.pe_buf) {
        ggml_backend_buffer_free(state.pe_buf);
        state.pe_buf = nullptr;
    }
    if (state.pe_ctx) {
        ggml_free(state.pe_ctx);
        state.pe_ctx = nullptr;
    }
    if (state.ctx) {
        ggml_free(state.ctx);
        state.ctx = nullptr;
    }
}

/*****************************************************************************
** Image preprocessing
*****************************************************************************/

// Bilinear resize of a [H, W, 3] uint8 image to [dst_h, dst_w, 3].
static void edgetam_resize_bilinear(const uint8_t* src, int src_w, int src_h,
                                 uint8_t* dst, int dst_w, int dst_h) {
    // Bilinear resize matching torch.nn.functional.interpolate(bilinear, align_corners=False).
    // ALL arithmetic is in double to get an exact result for uint8 inputs (0-255),
    // ensuring the bilinear result is independent of FMA/SIMD/compiler behavior.
    // The exact double result is then rounded to uint8, matching torch's round().
    const double sx = (double)src_w / dst_w;
    const double sy = (double)src_h / dst_h;
    for (int y = 0; y < dst_h; ++y) {
        double fy = (y + 0.5) * sy - 0.5;
        if (fy < 0.0) fy = 0.0;
        const int y0 = (int)fy;
        const int y1 = (y0 < src_h - 1) ? y0 + 1 : y0;
        const double wy = fy - y0;
        const double wy0 = 1.0 - wy;
        for (int x = 0; x < dst_w; ++x) {
            double fx = (x + 0.5) * sx - 0.5;
            if (fx < 0.0) fx = 0.0;
            const int x0 = (int)fx;
            const int x1 = (x0 < src_w - 1) ? x0 + 1 : x0;
            const double wx = fx - x0;
            const double wx0 = 1.0 - wx;
            for (int c = 0; c < 3; ++c) {
                const double p00 = src[(y0 * src_w + x0) * 3 + c];
                const double p01 = src[(y0 * src_w + x1) * 3 + c];
                const double p10 = src[(y1 * src_w + x0) * 3 + c];
                const double p11 = src[(y1 * src_w + x1) * 3 + c];
                double v = wy0 * (wx0 * p00 + wx * p01) +
                           wy * (wx0 * p10 + wx * p11);
                // Round to nearest integer, matching torch's round().to(uint8).
                // For exact half-values (v = N.5), torch uses banker's rounding
                // (round-half-to-even), but bilinear with double precision on
                // uint8 inputs virtually never hits exact halves.
                int iv = (int)(v + 0.5);
                if (iv < 0) iv = 0;
                if (iv > 255) iv = 255;
                dst[(y * dst_w + x) * 3 + c] = (uint8_t)iv;
            }
        }
    }
}

// Preprocess an image: resize to img_size × img_size, convert to float, normalize.
// Returns a float tensor in [C, H, W] layout (channel-first), range normalized with
// mean=0.5, std=0.5 → pixel values in [-1, 1].
static std::vector<float> edgetam_preprocess_image(const edgetam_image& image, int img_size) {
    static const float mean[3] = {0.485f, 0.456f, 0.406f};
    static const float std_d[3] = {0.229f, 0.224f, 0.225f};
    const int C = 3;
    std::vector<float> result(C * img_size * img_size);

    std::vector<uint8_t> resized;
    const uint8_t* pixels = image.data.data();
    int w = image.width, h = image.height;

    if (w != img_size || h != img_size) {
        resized.resize(img_size * img_size * 3);
        edgetam_resize_bilinear(pixels, w, h, resized.data(), img_size, img_size);
        pixels = resized.data();
    }

    for (int c = 0; c < C; ++c) {
        for (int y = 0; y < img_size; ++y) {
            for (int x = 0; x < img_size; ++x) {
                float v = pixels[(y * img_size + x) * 3 + c] / 255.0f;
                result[c * img_size * img_size + y * img_size + x] = (v - mean[c]) / std_d[c];
            }
        }
    }

    return result;
}

/*****************************************************************************
** RoPE — 2D axial rotary positional embeddings
*****************************************************************************/

// Precompute RoPE frequencies as [N, head_dim/2, 2] (cos, sin pairs).
// This matches compute_axial_cis() from vitdet.py stored as real (cos, sin)
// instead of complex numbers.
// The conversion script already stores freqs_cis per block, so this function
// is only needed if we want to recompute them from scratch.
static void edgetam_compute_axial_cis(float* out,
                                   int dim, int end_x, int end_y,
                                   float theta, float scale_pos) {
    const int half_dim = dim / 4;  // 16 for dim=64

    // Compute frequency bases: 1.0 / (theta ^ (arange(0,dim,4)[:dim//4] / dim))
    std::vector<float> freqs(half_dim);
    for (int i = 0; i < half_dim; ++i) {
        freqs[i] = 1.0f / powf(theta, (float)(i * 4) / (float)dim);
    }

    // For each spatial position, compute axial frequencies
    const int N = end_x * end_y;
    for (int idx = 0; idx < N; ++idx) {
        float t_x = (float)(idx % end_x) * scale_pos;
        int row = idx / end_x;  // intentional integer floor division (row index)
        float t_y = (float)row * scale_pos;

        // X frequencies → first 16 complex values (stored as cos, sin)
        for (int i = 0; i < half_dim; ++i) {
            float angle_x = t_x * freqs[i];
            out[idx * dim + i * 2 + 0] = cosf(angle_x);
            out[idx * dim + i * 2 + 1] = sinf(angle_x);
        }
        // Y frequencies → next 16 complex values
        for (int i = 0; i < half_dim; ++i) {
            float angle_y = t_y * freqs[i];
            out[idx * dim + half_dim * 2 + i * 2 + 0] = cosf(angle_y);
            out[idx * dim + half_dim * 2 + i * 2 + 1] = sinf(angle_y);
        }
    }
}

/*****************************************************************************
** Sinusoidal 2D positional encoding (for FPN neck outputs)
*****************************************************************************/

// Generates sinusoidal PE matching PositionEmbeddingSine from Python.
// num_pos_feats = d_model / 2 = 128, temperature = 10000, normalize = true, scale = 2pi.
// Returns data in ggml column-major layout for a tensor with ne = {d_model, W, H, 1},
// i.e. element (c, w, h) at flat index c + w*d_model + h*d_model*W.
// First half channels (0..half-1) encode y, second half (half..d_model-1) encode x.
static std::vector<float> edgetam_sinusoidal_pe_2d(int H, int W, int d_model) {
    const int half = d_model / 2;  // 128
    const float scale = 2.0f * (float)M_PI;
    const float temperature = 10000.0f;

    std::vector<float> pe(d_model * H * W);

    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            // Normalized positions: (pos+1) / (max_pos+1) * scale
            float pos_y = ((float)(y + 1) / (float)(H)) * scale;
            float pos_x = ((float)(x + 1) / (float)(W)) * scale;

            for (int i = 0; i < half; ++i) {
                int paired = i & ~1;  // 0,0,2,2,4,4,… (pairs sin/cos channels, matches Python // 2)
                float dim_t = powf(temperature, (float)paired / (float)half);

                float val_x, val_y;
                if (i % 2 == 0) {
                    val_x = sinf(pos_x / dim_t);
                    val_y = sinf(pos_y / dim_t);
                } else {
                    val_x = cosf(pos_x / dim_t);
                    val_y = cosf(pos_y / dim_t);
                }

                // ggml layout: ne = {d_model, W, H, 1}
                // element (c, x, y, 0) at flat index: c + x*d_model + y*d_model*W
                // First half channels are y, second half are x.
                pe[(i) + x * d_model + y * d_model * W] = val_y;
                pe[(i + half) + x * d_model + y * d_model * W] = val_x;
            }
        }
    }

    return pe;
}

// 1-D sinusoidal PE matching Python get_1d_sine_pe(pos_inds, dim, temperature).
// Output: [dim] floats — first dim/2 are sin, second dim/2 are cos.
static void edgetam_get_1d_sine_pe(float* out, float pos_ind, int dim,
                                float temperature = 10000.0f) {
    const int pe_dim = dim / 2;
    for (int i = 0; i < pe_dim; ++i) {
        int paired = i & ~1;  // 0,0,2,2,4,4,...
        float dim_t = powf(temperature, (float)paired / (float)pe_dim);
        float val = pos_ind / dim_t;
        out[i] = sinf(val);
        out[pe_dim + i] = cosf(val);
    }
}

/*****************************************************************************
** ViT forward pass — graph building
*****************************************************************************/

// All ViT graph functions use the sam.cpp convention:
//   ne[0] = embed_dim (E=1024), ne[1] = spatial W, ne[2] = spatial H, ne[3] = batch

// Apply RoPE to Q and K tensors using complex multiplication.
// x shape: [head_dim, N, num_heads*B] in ggml layout
// freqs_cis shape: [2, 32, N] in ggml layout — stored as (cos,sin) interleaved pairs
//
// Python's apply_rotary_enc does:
//   xq_ = view_as_complex(xq.reshape(..., -1, 2))  # pairs consecutive dims
//   xq_out = view_as_real(xq_ * freqs_cis).flatten(3)
//
// In real arithmetic: for each pair (x[2i], x[2i+1]) and freq (cos, sin):
//   out[2i]   = x[2i]*cos - x[2i+1]*sin
//   out[2i+1] = x[2i]*sin + x[2i+1]*cos

static struct ggml_tensor* edgetam_apply_rope(struct ggml_context* ctx,
                                              struct ggml_tensor* x,
                                              struct ggml_tensor* freqs_cis) {
    // freqs_cis: [2, 32, N] — dim0=2 (cos,sin), dim1=32 (half_head=head_dim/2), dim2=N
    // x: [head_dim, N, num_heads*B] — dim0=64, dim1=N, dim2=batch*heads

    const int64_t head_dim = x->ne[0];  // 64
    const int64_t N = x->ne[1];         // number of tokens
    const int64_t nheads_B = x->ne[2];  // num_heads * batch
    const int64_t half = head_dim / 2;  // 32

    auto* x_pairs = ggml_reshape_4d(ctx, x, 2, half, N, nheads_B);
    auto* fc = ggml_reshape_4d(ctx, freqs_cis, 2, half, N, 1);

    auto* cos_f = ggml_view_4d(ctx, fc, 1, half, N, 1,
                               fc->nb[1], fc->nb[2], fc->nb[3], 0);
    auto* sin_f = ggml_view_4d(ctx, fc, 1, half, N, 1,
                               fc->nb[1], fc->nb[2], fc->nb[3], fc->nb[0]);

    auto* x_re = ggml_view_4d(ctx, x_pairs, 1, half, N, nheads_B,
                              x_pairs->nb[1], x_pairs->nb[2], x_pairs->nb[3], 0);
    auto* x_im = ggml_view_4d(ctx, x_pairs, 1, half, N, nheads_B,
                              x_pairs->nb[1], x_pairs->nb[2], x_pairs->nb[3], x_pairs->nb[0]);

    auto* out_re = ggml_sub(ctx, ggml_mul(ctx, x_re, cos_f), ggml_mul(ctx, x_im, sin_f));
    auto* out_im = ggml_add(ctx, ggml_mul(ctx, x_re, sin_f), ggml_mul(ctx, x_im, cos_f));

    auto* out = ggml_concat(ctx, out_re, out_im, 0);
    return ggml_reshape_3d(ctx, ggml_cont(ctx, out), head_dim, N, nheads_B);
}

/*
** ── EdgeTAM FPN Neck ─────────────────────────────────────────────────────
** Operates entirely in [W, H, C, 1] layout — no permutations needed.
** Uses edgetam_conv1x1_mulmat for lateral 1×1 convs.
** ggml_upscale scales ne[0] and ne[1] (W and H) — correct for this layout.
*/

// Forward declaration of the mul_mat 1×1 conv helper
static struct ggml_tensor* edgetam_conv1x1_mulmat(struct ggml_context* ctx,
                                                    struct ggml_tensor* x,
                                                    struct ggml_tensor* w,
                                                    struct ggml_tensor* b);

static void edgetam_build_fpn_neck_graph(struct ggml_context* ctx,
                                          struct ggml_tensor* stage_outs[4],  // [W, H, C, 1]
                                          const edgetam_model& model,
                                          struct ggml_tensor* fpn_outs[4]) {
    const auto& hp = model.hparams;

    // Lateral 1×1 convolutions via mul_mat (no im2col overhead)
    struct ggml_tensor* laterals[4];
    for (int i = 0; i < 4; ++i) {
        int conv_idx = 3 - i;
        // stage_outs[i] is [W, H, C, 1], conv weight is [1, 1, C, D]
        laterals[i] = edgetam_conv1x1_mulmat(ctx, stage_outs[i],
                                              model.fpn_neck.levels[conv_idx].conv_w,
                                              model.fpn_neck.levels[conv_idx].conv_b);
        // laterals[i]: [W, H, D, 1]
    }

    // Top-down fusion (high to low resolution)
    struct ggml_tensor* fpn_raw[4];
    struct ggml_tensor* prev = nullptr;

    for (int ri = 0; ri < 4; ++ri) {
        int i = 3 - ri;
        bool is_top_down = false;
        for (int j = 0; j < hp.fpn_top_down_n; ++j) {
            if (hp.fpn_top_down_levels[j] == i) { is_top_down = true; break; }
        }

        if (is_top_down && prev != nullptr) {
            // ggml_upscale 2× on [W, H, D, 1] — scales W (ne[0]) and H (ne[1])
            auto* upsampled = ggml_upscale(ctx, prev, 2, GGML_SCALE_MODE_NEAREST);
            fpn_raw[i] = ggml_add(ctx, laterals[i], upsampled);
            prev = fpn_raw[i];
        } else {
            fpn_raw[i] = laterals[i];
            if (is_top_down || prev == nullptr) {
                prev = fpn_raw[i];
            }
        }
    }

    // Apply scalp: discard the last `scalp` levels
    int n_out = 4 - hp.scalp;
    for (int i = 0; i < 4; ++i) {
        if (i < n_out) {
            // Permute [W, H, D, 1] → [D, W, H, 1] for downstream consumers
            fpn_outs[i] = ggml_cont(ctx, ggml_permute(ctx, fpn_raw[i], 1, 2, 0, 3));
        } else {
            fpn_outs[i] = nullptr;
        }
    }
}

/*
** ── EdgeTAM RepViT Forward Pass ─────────────────────────────────────────
*/

// Conv2d bias addition helper: adds bias [ch] to conv output [W, H, ch, B]
static struct ggml_tensor* edgetam_conv2d_bias(struct ggml_context* ctx,
                                                struct ggml_tensor* x,
                                                struct ggml_tensor* bias) {
    // x: [W, H, C, B], bias: [C]
    // Reshape bias to [1, 1, C, 1] and broadcast-add
    auto* b = ggml_reshape_4d(ctx, bias, 1, 1, bias->ne[0], 1);
    return ggml_add(ctx, x, b);
}

// 1×1 convolution as mul_mat: avoids im2col+cont overhead.
// Input x: [W, H, Cin, 1], weight w: [1, 1, Cin, Cout], bias b: [Cout]
// Returns: [W, H, Cout, 1]
static struct ggml_tensor* edgetam_conv1x1_mulmat(struct ggml_context* ctx,
                                                    struct ggml_tensor* x,
                                                    struct ggml_tensor* w,
                                                    struct ggml_tensor* b) {
    const int64_t W  = x->ne[0];
    const int64_t H  = x->ne[1];
    const int64_t Ci = x->ne[2];
    const int64_t Co = w->ne[3];

    // Permute [W, H, Cin, 1] → [Cin, H, W, 1] then reshape to [Cin, H*W]
    // ggml_permute: ne[axis_i] = a->ne[i], so to get ne[0]=Cin(dim2):
    //   axis0=1, axis1=2, axis2=0, axis3=3 → ne = [Cin, W, H, 1]
    // Wait — we want ne[0]=Cin for mul_mat contraction, rest doesn't matter.
    // Actually ggml_mul_mat contracts over ne[0] of both operands.
    auto* x_perm = ggml_cont(ctx, ggml_permute(ctx, x, 1, 2, 0, 3));
    // x_perm: [Cin, W, H, 1]
    auto* x_2d = ggml_reshape_2d(ctx, x_perm, Ci, W * H);  // [Cin, W*H]

    // Weight: [1, 1, Cin, Cout] → [Cin, Cout]
    auto* w_2d = ggml_reshape_2d(ctx, w, Ci, Co);  // [Cin, Cout]

    // mul_mat: contracts over ne[0]=Cin → output [Cout, W*H]
    auto* y = ggml_mul_mat(ctx, w_2d, x_2d);  // [Cout, W*H]

    // Reshape to [Cout, W, H, 1] then permute back to [W, H, Cout, 1]
    auto* y_4d = ggml_reshape_4d(ctx, y, Co, W, H, 1);  // [Cout, W, H, 1]
    // ggml_permute: ne[axis_i] = a->ne[i], want [W, H, Cout, 1]:
    //   ne[0]=W(dim1), ne[1]=H(dim2), ne[2]=Cout(dim0) → axis0=2, axis1=0, axis2=1, axis3=3
    auto* y_whc = ggml_cont(ctx, ggml_permute(ctx, y_4d, 2, 0, 1, 3));
    // y_whc: [W, H, Cout, 1]

    // Add bias
    if (b) {
        y_whc = edgetam_conv2d_bias(ctx, y_whc, b);
    }
    return y_whc;
}

// RepViT block forward: token_mixer DW → optional SE → channel_mixer + residual
static struct ggml_tensor* edgetam_repvit_block_forward(struct ggml_context* ctx,
                                                         struct ggml_tensor* x,
                                                         const edgetam_repvit_block& blk) {
    // x layout: [W, H, C, 1]
    // Token mixer: DW 3×3 conv, stride=1, pad=1 (RepVGG-reparameterized, no residual)
    // Use ggml_conv_2d_dw_direct which requires F32 kernel
    auto* tm_w_f32 = (blk.tm_w->type == GGML_TYPE_F32) ? blk.tm_w
                     : ggml_cast(ctx, blk.tm_w, GGML_TYPE_F32);
    x = ggml_conv_2d_dw_direct(ctx, tm_w_f32, x, 1, 1, 1, 1, 1, 1);
    x = edgetam_conv2d_bias(ctx, x, blk.tm_b);

    // Squeeze-and-excitation (optional, on even-indexed blocks)
    if (blk.has_se) {
        int W = (int)x->ne[0];
        int H = (int)x->ne[1];
        // Global average pool: [W, H, C, 1] → [1, 1, C, 1]
        auto* pooled = ggml_pool_2d(ctx, x, GGML_OP_POOL_AVG, W, H, W, H, 0, 0);
        // SE operates on tiny [1,1,C,1] — keep using ggml_conv_2d (overhead negligible)
        auto* se = ggml_conv_2d(ctx, blk.se_fc1_w, pooled, 1, 1, 0, 0, 1, 1);
        se = edgetam_conv2d_bias(ctx, se, blk.se_fc1_b);
        se = ggml_relu(ctx, se);
        se = ggml_conv_2d(ctx, blk.se_fc2_w, se, 1, 1, 0, 0, 1, 1);
        se = edgetam_conv2d_bias(ctx, se, blk.se_fc2_b);
        se = ggml_sigmoid(ctx, se);
        x = ggml_mul(ctx, x, se);
    }

    // Channel mixer: 1×1 expand → GELU → 1×1 project (use mul_mat path)
    auto* identity = x;
    auto* cm = edgetam_conv1x1_mulmat(ctx, x, blk.cm_conv1_w, blk.cm_conv1_b);
    cm = ggml_gelu(ctx, cm);
    cm = edgetam_conv1x1_mulmat(ctx, cm, blk.cm_conv2_w, blk.cm_conv2_b);
    return ggml_add(ctx, cm, identity);
}

// Downsample: pre_block → spatial DW s=2 → channel expand → FFN + residual
static struct ggml_tensor* edgetam_repvit_downsample_forward(struct ggml_context* ctx,
                                                              struct ggml_tensor* x,
                                                              const edgetam_repvit_downsample& ds) {
    // Pre-block at current channels
    x = edgetam_repvit_block_forward(ctx, x, ds.pre_block);

    // Spatial downsample: DW 3×3 conv, stride=2, pad=1
    auto* ds_w_f32 = (ds.spatial_w->type == GGML_TYPE_F32) ? ds.spatial_w
                     : ggml_cast(ctx, ds.spatial_w, GGML_TYPE_F32);
    x = ggml_conv_2d_dw_direct(ctx, ds_w_f32, x, 2, 2, 1, 1, 1, 1);
    x = edgetam_conv2d_bias(ctx, x, ds.spatial_b);

    // Channel expand: 1×1 conv (mul_mat path)
    x = edgetam_conv1x1_mulmat(ctx, x, ds.channel_w, ds.channel_b);

    // FFN + residual (mul_mat path for 1×1 convs)
    auto* ffn_in = x;
    auto* ffn = edgetam_conv1x1_mulmat(ctx, x, ds.ffn_conv1_w, ds.ffn_conv1_b);
    ffn = ggml_gelu(ctx, ffn);
    ffn = edgetam_conv1x1_mulmat(ctx, ffn, ds.ffn_conv2_w, ds.ffn_conv2_b);
    x = ggml_add(ctx, ffn, ffn_in);

    return x;
}

// Build the full RepViT backbone graph.
// Input: [W, H, 3, 1] image
// Returns 4 feature maps as stage_outs[0..3], each [C_stage, W_stage, H_stage, 1]
static void edgetam_build_repvit_graph(struct ggml_context* ctx,
                                        struct ggml_tensor* input,
                                        const edgetam_model& model,
                                        struct ggml_tensor* stage_outs[4]) {
    const auto& repvit = model.repvit;
    const auto& hp = model.hparams;

    // Stem: conv1 (3→24, k=3, s=2, p=1) + GELU, conv2 (24→48, k=3, s=2, p=1), NO GELU
    // Use ggml_conv_2d_direct to avoid im2col + cont overhead (single Metal kernel)
    auto* x = ggml_conv_2d(ctx, repvit.stem_conv1_w, input, 2, 2, 1, 1, 1, 1);
    x = edgetam_conv2d_bias(ctx, x, repvit.stem_conv1_b);
    x = ggml_gelu(ctx, x);
    x = ggml_conv_2d(ctx, repvit.stem_conv2_w, x, 2, 2, 1, 1, 1, 1);
    x = edgetam_conv2d_bias(ctx, x, repvit.stem_conv2_b);
    // No GELU after stem conv2

    // 4 stages
    for (int s = 0; s < hp.repvit_num_stages; ++s) {
        auto& stage = repvit.stages[s];

        // Downsample at start of stages 1, 2, 3
        if (stage.has_downsample) {
            x = edgetam_repvit_downsample_forward(ctx, x, stage.downsample);
        }

        // Process all blocks in this stage
        for (int b = 0; b < (int)stage.blocks.size(); ++b) {
            x = edgetam_repvit_block_forward(ctx, x, stage.blocks[b]);
        }

        // Store stage output.
        // Keep as [W, H, C, 1] — the EdgeTAM FPN handles this layout directly
        stage_outs[s] = x;
    }
}

// Full EdgeTAM image encoding: preprocess → RepViT → FPN → state
static bool edgetam_encode_image_impl(edgetam_state& state,
                                  const edgetam_model& model,
                                  const edgetam_image& image) {
    auto t_start = std::chrono::high_resolution_clock::now();
    const auto& hp = model.hparams;
    const int img_size = edgetam_eff_img_size(state, hp);

    fprintf(stderr, "%s: encoding %dx%d image (EdgeTAM RepViT)\n", __func__,
            image.width, image.height);

    state.orig_width = image.width;
    state.orig_height = image.height;

    // ── Preprocess (same ImageNet normalization as SAM2) ─────────────────
    auto img_data = edgetam_preprocess_image(image, img_size);

    // ── Build graph ──────────────────────────────────────────────────────
    const size_t buf_size = ggml_tensor_overhead() * 16384 + ggml_graph_overhead() * 2;
    struct ggml_init_params gparams = {
        /*.mem_size   =*/buf_size,
        /*.mem_buffer =*/nullptr,
        /*.no_alloc   =*/true,
    };
    ggml_context_ptr ctx0_ptr(ggml_init(gparams));
    auto* ctx0 = ctx0_ptr.get();
    if (!ctx0) {
        fprintf(stderr, "%s: failed to init compute context\n", __func__);
        return false;
    }

    auto* inp = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, img_size, img_size, 3, 1);
    ggml_set_name(inp, "input_image");
    ggml_set_input(inp);

    // Build RepViT backbone
    struct ggml_tensor* stage_outs[4] = {};
    edgetam_build_repvit_graph(ctx0, inp, model, stage_outs);

    // Build EdgeTAM FPN neck (optimized: mul_mat for 1×1, unified [W,H,C] layout)
    struct ggml_tensor* fpn_outs[4] = {};
    edgetam_build_fpn_neck_graph(ctx0, stage_outs, model, fpn_outs);

    // Mark FPN outputs
    int n_fpn = 4 - hp.scalp;
    for (int i = 0; i < n_fpn; ++i) {
        char name[64];
        snprintf(name, sizeof(name), "fpn_out_%d", i);
        ggml_set_name(fpn_outs[i], name);
        ggml_set_output(fpn_outs[i]);
    }

    // Build computation graph
    auto* graph = ggml_new_graph_custom(ctx0, 32768, false);
    for (int i = 0; i < n_fpn; ++i) {
        ggml_build_forward_expand(graph, fpn_outs[i]);
    }

    // ── Allocate + compute ───────────────────────────────────────────────
    ggml_gallocr_ptr galloc(ggml_gallocr_new(ggml_backend_get_default_buffer_type(model.backend)));
    if (!ggml_gallocr_reserve(galloc.get(), graph)) {
        fprintf(stderr, "%s: failed to reserve graph memory\n", __func__);
        return false;
    }
    if (!ggml_gallocr_alloc_graph(galloc.get(), graph)) {
        fprintf(stderr, "%s: failed to alloc graph\n", __func__);
        return false;
    }

    // Set input image
    ggml_backend_tensor_set(inp, img_data.data(), 0, img_data.size() * sizeof(float));

    // Compute
    if (!edgetam_graph_compute(model.backend, graph, state.n_threads)) {
        fprintf(stderr, "%s: graph compute failed\n", __func__);
        return false;
    }

    // ── Copy results to state ────────────────────────────────────────────
    // Free old state buffers
    if (state.buffer) { ggml_backend_buffer_free(state.buffer); state.buffer = nullptr; }
    if (state.pe_buf) { ggml_backend_buffer_free(state.pe_buf); state.pe_buf = nullptr; }
    if (state.pe_ctx) { ggml_free(state.pe_ctx); state.pe_ctx = nullptr; }
    if (state.ctx) { ggml_free(state.ctx); state.ctx = nullptr; }

    // Create state context for persistent tensors
    size_t state_ctx_size = ggml_tensor_overhead() * 32;
    struct ggml_init_params sparams = {state_ctx_size, nullptr, true};
    state.ctx = ggml_init(sparams);

    for (int i = 0; i < n_fpn; ++i) {
        auto* src = fpn_outs[i];
        state.neck_trk[i] = ggml_new_tensor_4d(state.ctx, GGML_TYPE_F32,
                                                 src->ne[0], src->ne[1], src->ne[2], src->ne[3]);
        char name[64];
        snprintf(name, sizeof(name), "neck_trk_%d", i);
        ggml_set_name(state.neck_trk[i], name);
    }
    for (int i = n_fpn; i < 4; ++i) {
        state.neck_trk[i] = nullptr;
    }

    // Allocate state buffer
    state.buffer = ggml_backend_alloc_ctx_tensors(state.ctx, model.backend);

    // Copy FPN outputs to state
    for (int i = 0; i < n_fpn; ++i) {
        int64_t n_bytes = ggml_nbytes(state.neck_trk[i]);
        std::vector<char> buf(n_bytes);
        ggml_backend_tensor_get(fpn_outs[i], buf.data(), 0, n_bytes);
        ggml_backend_tensor_set(state.neck_trk[i], buf.data(), 0, n_bytes);
    }

    // Compute sinusoidal PE for each FPN level
    size_t pe_ctx_size = ggml_tensor_overhead() * 16;
    struct ggml_init_params pe_params = {pe_ctx_size, nullptr, true};
    state.pe_ctx = ggml_init(pe_params);

    for (int i = 0; i < n_fpn; ++i) {
        int H = (int)state.neck_trk[i]->ne[2];
        int W = (int)state.neck_trk[i]->ne[1];
        state.neck_trk_pe[i] = ggml_new_tensor_4d(state.pe_ctx, GGML_TYPE_F32,
                                                    hp.neck_dim, W, H, 1);
        char name[64];
        snprintf(name, sizeof(name), "neck_trk_pe_%d", i);
        ggml_set_name(state.neck_trk_pe[i], name);
    }
    state.pe_buf = ggml_backend_alloc_ctx_tensors(state.pe_ctx, model.backend);
    for (int i = 0; i < n_fpn; ++i) {
        int H = (int)state.neck_trk[i]->ne[2];
        int W = (int)state.neck_trk[i]->ne[1];
        auto pe = edgetam_sinusoidal_pe_2d(H, W, hp.neck_dim);
        ggml_backend_tensor_set(state.neck_trk_pe[i], pe.data(), 0, pe.size() * sizeof(float));
    }

    auto t_end = std::chrono::high_resolution_clock::now();
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(t_end - t_start).count();
    fprintf(stderr, "%s: EdgeTAM image encoded in %lld ms\n", __func__, ms);
    for (int i = 0; i < n_fpn; ++i) {
        fprintf(stderr, "  neck_trk[%d]: [%lld, %lld, %lld, %lld]\n", i,
                (long long)state.neck_trk[i]->ne[0], (long long)state.neck_trk[i]->ne[1],
                (long long)state.neck_trk[i]->ne[2], (long long)state.neck_trk[i]->ne[3]);
    }

    return true;
}

/*****************************************************************************
** EdgeTAM Profiling
**
** Profiles the RepViT backbone + FPN neck by building and timing separate
** sub-graphs for each pipeline stage.
*****************************************************************************/

// Helper: build a sub-graph, allocate, set inputs, compute, read outputs.
// Returns elapsed wall-clock time in microseconds.
struct edgetam_profile_subgraph_result {
    double  elapsed_us = 0.0;
    int     n_nodes    = 0;
    bool    ok         = false;
};

// Print a per-op-type summary of a built graph.
static void edgetam_profile_print_op_summary(struct ggml_cgraph* graph, const char* label) {
    int n = ggml_graph_n_nodes(graph);

    // Count ops by name
    std::map<std::string, int> op_counts;
    std::map<std::string, int64_t> op_elements;  // total output elements
    for (int i = 0; i < n; ++i) {
        auto* node = ggml_graph_node(graph, i);
        std::string name = ggml_op_name(node->op);
        op_counts[name]++;
        op_elements[name] += ggml_nelements(node);
    }

    fprintf(stderr, "\n  %-25s  %5s  %14s\n", "Op", "Count", "Out elements");
    fprintf(stderr, "  %-25s  %5s  %14s\n",
            "-------------------------", "-----", "--------------");
    for (auto& kv : op_counts) {
        fprintf(stderr, "  %-25s  %5d  %14lld\n",
                kv.first.c_str(), kv.second, (long long)op_elements[kv.first]);
    }
    fprintf(stderr, "  %-25s  %5d\n", "TOTAL", n);
}

// Helper: capture op counts from a graph.
static std::map<std::string, int> edgetam_profile_op_counts(struct ggml_cgraph* graph) {
    std::map<std::string, int> counts;
    int n = ggml_graph_n_nodes(graph);
    for (int i = 0; i < n; ++i) {
        auto* node = ggml_graph_node(graph, i);
        counts[ggml_op_name(node->op)]++;
    }
    return counts;
}

// Helper: run a single sub-graph timing trial.
// Allocates, warms up, times n_iter runs, reads output tensors, then frees.
// output_tensors: list of tensors to read back BEFORE freeing the allocator.
// output_buffers: filled with read-back data (parallel to output_tensors).
static edgetam_profile_subgraph_result edgetam_profile_run_subgraph(
        ggml_backend_t backend,
        struct ggml_cgraph* graph,
        struct ggml_tensor* input_tensor,
        const float* input_data,
        size_t input_bytes,
        int n_threads,
        int n_warmup,
        int n_iter,
        const std::vector<struct ggml_tensor*>& output_tensors = {},
        std::vector<std::vector<float>>* output_buffers = nullptr) {
    edgetam_profile_subgraph_result res;
    res.n_nodes = ggml_graph_n_nodes(graph);

    auto* galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    if (!ggml_gallocr_reserve(galloc, graph) || !ggml_gallocr_alloc_graph(galloc, graph)) {
        fprintf(stderr, "%s: graph alloc failed\n", __func__);
        ggml_gallocr_free(galloc);
        return res;
    }

    // Warm up
    for (int i = 0; i < n_warmup; ++i) {
        ggml_backend_tensor_set(input_tensor, input_data, 0, input_bytes);
        edgetam_graph_compute(backend, graph, n_threads);
    }

    // Timed runs
    double total_us = 0.0;
    for (int i = 0; i < n_iter; ++i) {
        ggml_backend_tensor_set(input_tensor, input_data, 0, input_bytes);
        auto t0 = std::chrono::high_resolution_clock::now();
        edgetam_graph_compute(backend, graph, n_threads);
        auto t1 = std::chrono::high_resolution_clock::now();
        total_us += std::chrono::duration<double, std::micro>(t1 - t0).count();
    }

    res.elapsed_us = total_us / n_iter;
    res.ok = true;

    // Read back output tensors BEFORE freeing the allocator
    if (output_buffers) {
        output_buffers->resize(output_tensors.size());
        for (size_t i = 0; i < output_tensors.size(); ++i) {
            int64_t n = ggml_nelements(output_tensors[i]);
            (*output_buffers)[i].resize(n);
            ggml_backend_tensor_get(output_tensors[i], (*output_buffers)[i].data(),
                                     0, n * sizeof(float));
        }
    }

    ggml_gallocr_free(galloc);
    return res;
}

bool edgetam_profile_encode(const edgetam_model& model,
                                  const edgetam_image& image,
                                  int n_threads,
                                  int n_warmup,
                                  int n_iter) {
    const auto& hp = model.hparams;
    if (!hp.is_edgetam()) {
        fprintf(stderr, "%s: model is not EdgeTAM\n", __func__);
        return false;
    }

    const int img_size = hp.img_size;
    fprintf(stderr, "%s: profiling EdgeTAM RepViT+FPN on %dx%d image\n",
            __func__, img_size, img_size);
    fprintf(stderr, "  warmup=%d, iterations=%d, threads=%d\n",
            n_warmup, n_iter, n_threads);
    fprintf(stderr, "  backend: %s\n", ggml_backend_name(model.backend));

    // Stage config
    fprintf(stderr, "  stages: [%d, %d, %d, %d] blocks, channels: [%d, %d, %d, %d]\n",
            hp.repvit_stages[0], hp.repvit_stages[1],
            hp.repvit_stages[2], hp.repvit_stages[3],
            hp.repvit_channels[0], hp.repvit_channels[1],
            hp.repvit_channels[2], hp.repvit_channels[3]);

    // ── Preprocess image ────────────────────────────────────────────────
    auto img_data = edgetam_preprocess_image(image, img_size);

    // ════════════════════════════════════════════════════════════════════
    // PART 1: Full graph — op summary + total timing
    // ════════════════════════════════════════════════════════════════════
    fprintf(stderr, "\n=== FULL GRAPH (RepViT + FPN) ===\n");
    {
        const size_t buf_size = ggml_tensor_overhead() * 16384 + ggml_graph_overhead() * 2;
        struct ggml_init_params gp = {buf_size, nullptr, true};
        auto* ctx0 = ggml_init(gp);

        auto* inp = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, img_size, img_size, 3, 1);
        ggml_set_name(inp, "input_image");
        ggml_set_input(inp);

        struct ggml_tensor* stage_outs[4] = {};
        edgetam_build_repvit_graph(ctx0, inp, model, stage_outs);

        struct ggml_tensor* fpn_outs[4] = {};
        edgetam_build_fpn_neck_graph(ctx0, stage_outs, model, fpn_outs);

        int n_fpn = 4 - hp.scalp;
        auto* graph = ggml_new_graph_custom(ctx0, 32768, false);
        for (int i = 0; i < n_fpn; ++i) {
            char name[64];
            snprintf(name, sizeof(name), "fpn_out_%d", i);
            ggml_set_name(fpn_outs[i], name);
            ggml_set_output(fpn_outs[i]);
            ggml_build_forward_expand(graph, fpn_outs[i]);
        }

        edgetam_profile_print_op_summary(graph, "Full RepViT+FPN");

        // Print output shapes
        fprintf(stderr, "\n  Output shapes:\n");
        for (int i = 0; i < n_fpn; ++i) {
            fprintf(stderr, "    fpn_out[%d]: [%lld, %lld, %lld, %lld]\n", i,
                    (long long)fpn_outs[i]->ne[0], (long long)fpn_outs[i]->ne[1],
                    (long long)fpn_outs[i]->ne[2], (long long)fpn_outs[i]->ne[3]);
        }

        // Time it (no outputs needed from full graph)
        auto r = edgetam_profile_run_subgraph(model.backend, graph, inp,
                                            img_data.data(), img_data.size() * sizeof(float),
                                            n_threads, n_warmup, n_iter);
        if (r.ok) {
            fprintf(stderr, "\n  Total: %.2f ms  (%d nodes)\n", r.elapsed_us / 1000.0, r.n_nodes);
        }

        ggml_free(ctx0);
    }

    // ════════════════════════════════════════════════════════════════════
    // PART 2: Per-stage sub-graphs — build and time each separately
    // ════════════════════════════════════════════════════════════════════

    struct StageResult {
        std::string name;
        double      ms;
        int         n_nodes;
        int64_t     out_shape[4];
        std::map<std::string, int> op_counts;
    };
    std::vector<StageResult> results;

    // Current feature data flowing between stages (CPU-side buffer, graph isolation)
    std::vector<float> cur_data = img_data;
    int64_t cur_ne[4] = {img_size, img_size, 3, 1};  // [W, H, C, B]

    // ── STEM ────────────────────────────────────────────────────────────
    {
        const size_t buf_size = ggml_tensor_overhead() * 4096 + ggml_graph_overhead();
        struct ggml_init_params gp = {buf_size, nullptr, true};
        auto* ctx0 = ggml_init(gp);

        auto* inp = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, cur_ne[0], cur_ne[1], cur_ne[2], cur_ne[3]);
        ggml_set_name(inp, "stem_in");
        ggml_set_input(inp);

        const auto& repvit = model.repvit;
        auto* x = ggml_conv_2d(ctx0, repvit.stem_conv1_w, inp, 2, 2, 1, 1, 1, 1);
        x = edgetam_conv2d_bias(ctx0, x, repvit.stem_conv1_b);
        x = ggml_gelu(ctx0, x);
        x = ggml_conv_2d(ctx0, repvit.stem_conv2_w, x, 2, 2, 1, 1, 1, 1);
        x = edgetam_conv2d_bias(ctx0, x, repvit.stem_conv2_b);

        ggml_set_name(x, "stem_out");
        ggml_set_output(x);

        auto* graph = ggml_new_graph_custom(ctx0, 4096, false);
        ggml_build_forward_expand(graph, x);

        std::vector<std::vector<float>> out_bufs;
        auto r = edgetam_profile_run_subgraph(model.backend, graph, inp,
                                            cur_data.data(), cur_data.size() * sizeof(float),
                                            n_threads, n_warmup, n_iter,
                                            {x}, &out_bufs);

        StageResult sr;
        sr.name = "Stem (2 convs)";
        sr.ms = r.ok ? r.elapsed_us / 1000.0 : -1.0;
        sr.n_nodes = r.n_nodes;
        for (int i = 0; i < 4; ++i) sr.out_shape[i] = x->ne[i];
        sr.op_counts = edgetam_profile_op_counts(graph);
        results.push_back(sr);

        // Use read-back output for next stage
        if (r.ok) {
            cur_data = std::move(out_bufs[0]);
            for (int i = 0; i < 4; ++i) cur_ne[i] = x->ne[i];
        }

        ggml_free(ctx0);
    }

    // ── STAGES 0-3 ──────────────────────────────────────────────────────
    // Store stage outputs for FPN (in [W, H, C, 1] layout — no permute needed)
    std::vector<float> stage_data[4];
    int64_t stage_ne[4][4] = {};

    for (int s = 0; s < hp.repvit_num_stages; ++s) {
        const size_t buf_size = ggml_tensor_overhead() * 8192 + ggml_graph_overhead();
        struct ggml_init_params gp = {buf_size, nullptr, true};
        auto* ctx0 = ggml_init(gp);

        auto* inp = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, cur_ne[0], cur_ne[1], cur_ne[2], cur_ne[3]);
        ggml_set_name(inp, "stage_in");
        ggml_set_input(inp);

        auto* x = inp;
        auto& stage = model.repvit.stages[s];

        // Downsample at start of stages 1, 2, 3
        if (stage.has_downsample) {
            x = edgetam_repvit_downsample_forward(ctx0, x, stage.downsample);
        }

        // Process all blocks
        for (int b = 0; b < (int)stage.blocks.size(); ++b) {
            x = edgetam_repvit_block_forward(ctx0, x, stage.blocks[b]);
        }

        // Output stays in [W, H, C, 1] — no permute
        char oname[64];
        snprintf(oname, sizeof(oname), "stage_%d_out", s);
        ggml_set_name(x, oname);
        ggml_set_output(x);

        auto* graph = ggml_new_graph_custom(ctx0, 8192, false);
        ggml_build_forward_expand(graph, x);

        std::vector<std::vector<float>> out_bufs;
        auto r = edgetam_profile_run_subgraph(model.backend, graph, inp,
                                            cur_data.data(), cur_data.size() * sizeof(float),
                                            n_threads, n_warmup, n_iter,
                                            {x}, &out_bufs);

        char sname[64];
        snprintf(sname, sizeof(sname), "Stage %d (%d blk%s%s)", s,
                 (int)stage.blocks.size(),
                 stage.blocks.size() != 1 ? "s" : "",
                 stage.has_downsample ? " + ds" : "");
        StageResult sr;
        sr.name = sname;
        sr.ms = r.ok ? r.elapsed_us / 1000.0 : -1.0;
        sr.n_nodes = r.n_nodes;
        for (int i = 0; i < 4; ++i) sr.out_shape[i] = x->ne[i];
        sr.op_counts = edgetam_profile_op_counts(graph);
        results.push_back(sr);

        if (r.ok) {
            cur_data = std::move(out_bufs[0]);
            for (int i = 0; i < 4; ++i) cur_ne[i] = x->ne[i];

            // Stage data for FPN (same [W, H, C, 1] layout)
            stage_data[s] = cur_data;
            for (int i = 0; i < 4; ++i) stage_ne[s][i] = x->ne[i];
        }

        ggml_free(ctx0);
    }

    // ── FPN NECK ────────────────────────────────────────────────────────
    {
        const size_t buf_size = ggml_tensor_overhead() * 8192 + ggml_graph_overhead();
        struct ggml_init_params gp = {buf_size, nullptr, true};
        auto* ctx0 = ggml_init(gp);

        // Create input tensors for each stage (graph isolation)
        struct ggml_tensor* stage_inputs[4] = {};
        for (int i = 0; i < 4; ++i) {
            stage_inputs[i] = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32,
                                                  stage_ne[i][0], stage_ne[i][1],
                                                  stage_ne[i][2], stage_ne[i][3]);
            char name[64];
            snprintf(name, sizeof(name), "fpn_stage_in_%d", i);
            ggml_set_name(stage_inputs[i], name);
            ggml_set_input(stage_inputs[i]);
        }

        struct ggml_tensor* fpn_outs[4] = {};
        edgetam_build_fpn_neck_graph(ctx0, stage_inputs, model, fpn_outs);

        int n_fpn = 4 - hp.scalp;
        auto* graph = ggml_new_graph_custom(ctx0, 8192, false);
        for (int i = 0; i < n_fpn; ++i) {
            char name[64];
            snprintf(name, sizeof(name), "fpn_out_%d", i);
            ggml_set_name(fpn_outs[i], name);
            ggml_set_output(fpn_outs[i]);
            ggml_build_forward_expand(graph, fpn_outs[i]);
        }

        // Allocate and set inputs
        auto* galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(model.backend));
        if (!ggml_gallocr_reserve(galloc, graph) || !ggml_gallocr_alloc_graph(galloc, graph)) {
            fprintf(stderr, "%s: FPN graph alloc failed\n", __func__);
            ggml_gallocr_free(galloc);
            ggml_free(ctx0);
            return false;
        }

        // Warm up
        for (int i = 0; i < n_warmup; ++i) {
            for (int j = 0; j < 4; ++j) {
                ggml_backend_tensor_set(stage_inputs[j], stage_data[j].data(), 0,
                                         stage_data[j].size() * sizeof(float));
            }
            edgetam_graph_compute(model.backend, graph, n_threads);
        }

        // Timed runs
        double total_us = 0.0;
        for (int i = 0; i < n_iter; ++i) {
            for (int j = 0; j < 4; ++j) {
                ggml_backend_tensor_set(stage_inputs[j], stage_data[j].data(), 0,
                                         stage_data[j].size() * sizeof(float));
            }
            auto t0 = std::chrono::high_resolution_clock::now();
            edgetam_graph_compute(model.backend, graph, n_threads);
            auto t1 = std::chrono::high_resolution_clock::now();
            total_us += std::chrono::duration<double, std::micro>(t1 - t0).count();
        }
        double fpn_ms = total_us / n_iter / 1000.0;

        StageResult sr;
        sr.name = "FPN neck";
        sr.ms = fpn_ms;
        sr.n_nodes = ggml_graph_n_nodes(graph);
        sr.out_shape[0] = sr.out_shape[1] = sr.out_shape[2] = sr.out_shape[3] = 0;
        if (fpn_outs[0]) {
            for (int i = 0; i < 4; ++i) sr.out_shape[i] = fpn_outs[0]->ne[i];
        }
        sr.op_counts = edgetam_profile_op_counts(graph);
        results.push_back(sr);

        ggml_gallocr_free(galloc);
        ggml_free(ctx0);
    }

    // ════════════════════════════════════════════════════════════════════
    // PART 3: Summary table
    // ════════════════════════════════════════════════════════════════════
    fprintf(stderr, "\n=== TIMING BREAKDOWN ===\n\n");

    // First pass: compute total for percentage column
    double total_ms = 0.0;
    for (auto& sr : results) {
        if (sr.ms > 0) total_ms += sr.ms;
    }

    fprintf(stderr, "  %-28s  %8s  %5s  %5s  %s\n",
            "Stage", "Time(ms)", "%%", "Nodes", "Output Shape");
    fprintf(stderr, "  %-28s  %8s  %5s  %5s  %s\n",
            "----------------------------", "--------", "-----", "-----",
            "--------------------");

    for (auto& sr : results) {
        char shape[64];
        snprintf(shape, sizeof(shape), "[%lld, %lld, %lld, %lld]",
                 (long long)sr.out_shape[0], (long long)sr.out_shape[1],
                 (long long)sr.out_shape[2], (long long)sr.out_shape[3]);
        double pct = (total_ms > 0 && sr.ms > 0) ? 100.0 * sr.ms / total_ms : 0.0;
        fprintf(stderr, "  %-28s  %8.2f  %4.1f%%  %5d  %s\n",
                sr.name.c_str(), sr.ms, pct, sr.n_nodes, shape);
    }
    fprintf(stderr, "  %-28s  %8.2f\n", "SUM (per-stage)", total_ms);

    // Per-op type breakdown for each stage
    fprintf(stderr, "\n=== PER-STAGE OP COUNTS ===\n");
    for (auto& sr : results) {
        fprintf(stderr, "\n  %s (%.2f ms, %d nodes):\n", sr.name.c_str(), sr.ms, sr.n_nodes);
        fprintf(stderr, "    %-18s  %5s\n", "Op", "Count");
        fprintf(stderr, "    %-18s  %5s\n", "------------------", "-----");
        for (auto& kv : sr.op_counts) {
            fprintf(stderr, "    %-18s  %5d\n", kv.first.c_str(), kv.second);
        }
    }

    return true;
}

/*****************************************************************************
** EdgeTAM Spatial Perceiver
**
** Compresses spatial memory features from [64, H, W] to [512, 64] latent
** tokens via two parallel paths (1D global + 2D windowed), each running
** shared perceiver layers (cross-attention → FFN → self-attention → FFN).
*****************************************************************************/

// Helper: build one perceiver layer on latents, given features x.
// latents: [D, N_lat, batch]   (D=64, N_lat = n latent tokens)
// x:       [D, N_x,   batch]   (D=64, N_x = n feature tokens)
// pos:     [D, N_x,   batch]   or nullptr (added to K and V after projection)
// Returns updated latents [D, N_lat, batch].
static struct ggml_tensor* edgetam_perceiver_layer_forward(
        struct ggml_context* ctx,
        struct ggml_tensor*  latents,
        struct ggml_tensor*  x,
        struct ggml_tensor*  pos,
        const edgetam_perceiver_layer& layer) {
    const int64_t D     = latents->ne[0];  // 64
    const int64_t N_lat = latents->ne[1];  // 256 (1D) or 1 (2D per window)
    const int64_t batch = latents->ne[2];  // 1 (1D) or 256 (2D)
    const int64_t N_x   = x->ne[1];       // H*W (1D) or 16 (2D per window)
    const float scale   = 1.0f / sqrtf((float)D);  // 0.125 for D=64

    // ── Cross-attention: latents attend to features ─────────────────────
    {
        auto* lat_n = edgetam_layer_norm(ctx, latents, layer.ca_norm_latents_w,
                                      layer.ca_norm_latents_b);
        auto* x_n   = edgetam_layer_norm(ctx, x, layer.ca_norm_x_w, layer.ca_norm_x_b);

        // Q from latents: [D, N_lat, batch] → [D, N_lat, batch]
        auto* q = ggml_mul_mat(ctx, layer.ca_q_w, lat_n);  // [D, N_lat, batch]

        // KV from features: [2*D, N_x, batch]
        auto* kv = ggml_mul_mat(ctx, layer.ca_kv_w, x_n);  // [2*D, N_x, batch]

        // Split into K and V via views — kv is contiguous [2*D, N_x, batch]
        auto* k_raw = ggml_view_3d(ctx, kv, D, N_x, batch,
                                   kv->nb[1], kv->nb[2], 0);               // [D, N_x, batch]
        auto* v_raw = ggml_view_3d(ctx, kv, D, N_x, batch,
                                   kv->nb[1], kv->nb[2], D * sizeof(float)); // [D, N_x, batch]

        // Add positional encoding to K and V
        struct ggml_tensor* k;
        struct ggml_tensor* v;
        if (pos) {
            k = ggml_add(ctx, k_raw, pos);
            v = ggml_add(ctx, v_raw, pos);
        } else {
            k = ggml_cont(ctx, k_raw);
            v = ggml_cont(ctx, v_raw);
        }

        // Reshape for flash_attn_ext (1 head):
        // Q: [D, N_lat, 1, batch]  K: [D, N_x, 1, batch]  V: [D, N_x, 1, batch]
        q = ggml_reshape_4d(ctx, q, D, N_lat, 1, batch);
        k = ggml_reshape_4d(ctx, k, D, N_x,   1, batch);
        v = ggml_reshape_4d(ctx, v, D, N_x,   1, batch);

        auto* attn = ggml_flash_attn_ext(ctx, q, k, v, nullptr, scale, 0.0f, 0.0f);
        // Output: [D, 1, N_lat, batch] (permuted) → reshape to [D, N_lat, batch]
        attn = ggml_reshape_3d(ctx, attn, D, N_lat, batch);

        // Output projection
        auto* ca_out = ggml_mul_mat(ctx, layer.ca_out_w, attn);  // [D, N_lat, batch]

        // Residual
        latents = ggml_add(ctx, latents, ca_out);
    }

    // ── FFN after cross-attention ───────────────────────────────────────
    {
        auto* ln = edgetam_layer_norm(ctx, latents, layer.ff_norm_w, layer.ff_norm_b);
        auto* h  = ggml_mul_mat(ctx, layer.ff_fc1_w, ln);   // [256, N_lat, batch]
        h = ggml_gelu(ctx, h);
        h = ggml_mul_mat(ctx, layer.ff_fc2_w, h);           // [D, N_lat, batch]
        latents = ggml_add(ctx, latents, h);
    }

    // ── Self-attention on latents ───────────────────────────────────────
    {
        auto* lat_n = edgetam_layer_norm(ctx, latents, layer.sa_norm_w, layer.sa_norm_b);

        auto* q  = ggml_mul_mat(ctx, layer.sa_q_w, lat_n);  // [D, N_lat, batch]
        auto* kv = ggml_mul_mat(ctx, layer.sa_kv_w, lat_n); // [2*D, N_lat, batch]

        auto* k = ggml_view_3d(ctx, kv, D, N_lat, batch,
                               kv->nb[1], kv->nb[2], 0);
        auto* v = ggml_view_3d(ctx, kv, D, N_lat, batch,
                               kv->nb[1], kv->nb[2], D * sizeof(float));
        k = ggml_cont(ctx, k);
        v = ggml_cont(ctx, v);

        q = ggml_reshape_4d(ctx, q, D, N_lat, 1, batch);
        k = ggml_reshape_4d(ctx, k, D, N_lat, 1, batch);
        v = ggml_reshape_4d(ctx, v, D, N_lat, 1, batch);

        auto* attn = ggml_flash_attn_ext(ctx, q, k, v, nullptr, scale, 0.0f, 0.0f);
        attn = ggml_reshape_3d(ctx, attn, D, N_lat, batch);

        auto* sa_out = ggml_mul_mat(ctx, layer.sa_out_w, attn);
        latents = ggml_add(ctx, latents, sa_out);
    }

    // ── FFN after self-attention ────────────────────────────────────────
    {
        auto* ln = edgetam_layer_norm(ctx, latents, layer.sa_ff_norm_w, layer.sa_ff_norm_b);
        auto* h  = ggml_mul_mat(ctx, layer.sa_ff_fc1_w, ln);
        h = ggml_gelu(ctx, h);
        h = ggml_mul_mat(ctx, layer.sa_ff_fc2_w, h);
        latents = ggml_add(ctx, latents, h);
    }

    return latents;
}

// CPU-side window partition: rearrange [D, H*W] features into [256, 16, D]
// (256 windows of 4x4=16 tokens each, assuming H=W=64 and window_size=4).
// Input layout: [D, H*W] with inner dim D (ggml convention: ne[0]=D, ne[1]=H*W).
// Stored row-major: element (d, pos) at flat[d + pos * D], pos = w + h * W.
// Output layout: [D, 16, 256] — 256 windows, each with 16 tokens of dim D.
static void edgetam_window_partition_cpu(
        const float* src, int D, int H, int W,
        int window_size, float* dst) {
    const int nw_h = H / window_size;  // 16
    const int nw_w = W / window_size;  // 16
    const int ws2  = window_size * window_size;  // 16

    // For each window (wh, ww), for each pixel (ph, pw) within the window:
    //   src_pos = (wh * ws + ph) * W + (ww * ws + pw)
    //   dst: window_idx = wh * nw_w + ww,  token_idx = ph * ws + pw
    //   dst[d + token_idx * D + window_idx * D * ws2]
    for (int wh = 0; wh < nw_h; ++wh) {
        for (int ww = 0; ww < nw_w; ++ww) {
            int win_idx = wh * nw_w + ww;
            for (int ph = 0; ph < window_size; ++ph) {
                for (int pw = 0; pw < window_size; ++pw) {
                    int tok_idx  = ph * window_size + pw;
                    int src_h    = wh * window_size + ph;
                    int src_w    = ww * window_size + pw;
                    int src_pos  = src_w + src_h * W;  // H*W spatial index

                    // Copy D elements
                    const float* s = src + src_pos * D;
                    float* d       = dst + win_idx * (D * ws2) + tok_idx * D;
                    memcpy(d, s, D * sizeof(float));
                }
            }
        }
    }
}

// Inverse of window partition: [D, 16, 256] → [D, H, W] spatial layout.
// Rearranges 256 windows of 16 tokens each back into [D, H*W] feature map.
// Output has ggml layout [D, W, H] (ne[0]=D, ne[1]=W, ne[2]=H).
static void edgetam_window_unpartition_cpu(
        const float* src, int D, int H, int W,
        int window_size, float* dst) {
    const int nw_h = H / window_size;
    const int nw_w = W / window_size;
    const int ws2  = window_size * window_size;

    for (int wh = 0; wh < nw_h; ++wh) {
        for (int ww = 0; ww < nw_w; ++ww) {
            int win_idx = wh * nw_w + ww;
            for (int ph = 0; ph < window_size; ++ph) {
                for (int pw = 0; pw < window_size; ++pw) {
                    int tok_idx = ph * window_size + pw;
                    int dst_h   = wh * window_size + ph;
                    int dst_w   = ww * window_size + pw;
                    int dst_pos = dst_w + dst_h * W;

                    const float* s = src + win_idx * (D * ws2) + tok_idx * D;
                    float* d       = dst + dst_pos * D;
                    memcpy(d, s, D * sizeof(float));
                }
            }
        }
    }
}

static bool edgetam_perceiver_forward(
        const edgetam_model& model,
        const std::vector<float>& mem_features,  // [64 * H * W]
        const std::vector<float>& mem_pos,        // [64 * H * W]
        int H, int W,
        std::vector<float>& out_latents,          // output: [512 * 64]
        std::vector<float>& out_pos) {            // output: [512 * 64]
    auto t_start = std::chrono::high_resolution_clock::now();

    const auto& perc = model.perceiver;
    const int D        = 64;
    const int N_1d     = 256;     // number of 1D latent tokens
    const int N_2d     = 256;     // number of 2D latent tokens
    const int HW       = H * W;
    const int n_layers = (int)perc.layers.size();
    const int nw       = (int)sqrtf((float)N_2d);  // 16 windows per spatial dim
    const int ws       = H / nw;   // window size (4 for H=64, 2 for H=32)
    const int ws2      = ws * ws;   // tokens per window

    fprintf(stderr, "%s: H=%d W=%d D=%d layers=%d 1d_tokens=%d 2d_tokens=%d ws=%d\n",
            __func__, H, W, D, n_layers, N_1d, N_2d, ws);

    if (ws < 1 || H % ws != 0 || W % ws != 0) {
        fprintf(stderr, "%s: H=%d or W=%d not divisible by window_size=%d (nw=%d)\n",
                __func__, H, W, ws, nw);
        return false;
    }
    if (nw * nw != N_2d) {
        fprintf(stderr, "%s: expected %d 2D windows but got %d\n",
                __func__, N_2d, nw * nw);
        return false;
    }

    // ── Read learnable latent tokens from model weights ─────────────────
    // latents_1d: ggml shape [64, 256] → ne[0]=64(D), ne[1]=256(N)
    std::vector<float> latents_1d_data(D * N_1d);
    edgetam_read_f32(perc.latents_1d, latents_1d_data.data(), D * N_1d);

    std::vector<float> latents_2d_data(D * N_2d);
    edgetam_read_f32(perc.latents_2d, latents_2d_data.data(), D * N_2d);

    // ── Prepare 2D windowed features on CPU ─────────────────────────────
    // mem_features layout: [D, H*W] (ggml: ne[0]=D, ne[1]=H*W, stored as
    //   element (d, pos) at flat index d + pos*D where pos = w + h*W).
    // Actually, the features from the memory encoder have layout [D, W, H] in
    // ggml 4D, flattened to [D, H*W]. We need to interpret as a 2D spatial grid.
    // The input is already in [D, H*W] layout with spatial stride such that
    // pos = w + h * W.

    // Window partition: [D, H*W] → [D, ws2, N_2d] i.e. [64, 16, 256]
    std::vector<float> feat_windowed(D * ws2 * N_2d);
    edgetam_window_partition_cpu(mem_features.data(), D, H, W, ws, feat_windowed.data());

    // Reshape latents_2d for windowed processing: [D, N_2d] → [D, 1, N_2d]
    // Each window has exactly 1 latent token.
    // The latents_2d weight is [D, 256] = 256 latent tokens.
    // For 2D: batch=256 windows, each with 1 latent and 16 feature tokens.
    // Rearrange latents_2d from [D, 256] to [D, 1, 256] (batch dim = 256)
    // Already in correct layout: element (d, n) at d + n*D → for batch n, token 0, dim d.

    // ══════════════════════════════════════════════════════════════════════
    // SUB-GRAPH 1: 1D path — global cross-attention of 256 latents to H*W features
    // ══════════════════════════════════════════════════════════════════════
    std::vector<float> result_1d(D * N_1d);
    {
        const size_t buf_size = ggml_tensor_overhead() * 4096 + ggml_graph_overhead();
        struct ggml_init_params gparams = {buf_size, nullptr, true};
        ggml_context_ptr ctx0_ptr(ggml_init(gparams));
        auto* ctx0 = ctx0_ptr.get();
        if (!ctx0) {
            fprintf(stderr, "%s: failed to init 1D context\n", __func__);
            return false;
        }

        // Input tensors (fresh, no dependency chains)
        auto* lat_in = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, D, N_1d, 1);
        ggml_set_name(lat_in, "lat_1d_in");
        ggml_set_input(lat_in);

        auto* x_in = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, D, HW, 1);
        ggml_set_name(x_in, "feat_1d_in");
        ggml_set_input(x_in);

        auto* pos_in = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, D, HW, 1);
        ggml_set_name(pos_in, "pos_1d_in");
        ggml_set_input(pos_in);

        // Run perceiver layers
        auto* latents = lat_in;
        for (int l = 0; l < n_layers; ++l) {
            latents = edgetam_perceiver_layer_forward(ctx0, latents, x_in, pos_in,
                                                      perc.layers[l]);
        }

        // Final LayerNorm
        latents = edgetam_layer_norm(ctx0, latents, perc.norm_w, perc.norm_b);
        ggml_set_name(latents, "lat_1d_out");
        ggml_set_output(latents);

        // Build + allocate + compute
        auto* graph = ggml_new_graph_custom(ctx0, 16384, false);
        ggml_build_forward_expand(graph, latents);

        ggml_gallocr_ptr galloc(ggml_gallocr_new(
            ggml_backend_get_default_buffer_type(model.backend)));
        if (!ggml_gallocr_reserve(galloc.get(), graph) ||
            !ggml_gallocr_alloc_graph(galloc.get(), graph)) {
            fprintf(stderr, "%s: 1D graph alloc failed\n", __func__);
            return false;
        }

        // Set inputs
        ggml_backend_tensor_set(lat_in, latents_1d_data.data(), 0,
                                D * N_1d * sizeof(float));
        ggml_backend_tensor_set(x_in, mem_features.data(), 0,
                                D * HW * sizeof(float));
        ggml_backend_tensor_set(pos_in, mem_pos.data(), 0,
                                D * HW * sizeof(float));

        if (!edgetam_graph_compute(model.backend, graph, 4)) {
            fprintf(stderr, "%s: 1D graph compute failed\n", __func__);
            return false;
        }

        ggml_backend_tensor_get(latents, result_1d.data(), 0,
                                D * N_1d * sizeof(float));
    }

    // ══════════════════════════════════════════════════════════════════════
    // SUB-GRAPH 2: 2D path — windowed cross-attention (256 windows, 1 latent each)
    // ══════════════════════════════════════════════════════════════════════
    std::vector<float> result_2d(D * N_2d);
    {
        const size_t buf_size = ggml_tensor_overhead() * 4096 + ggml_graph_overhead();
        struct ggml_init_params gparams = {buf_size, nullptr, true};
        ggml_context_ptr ctx0_ptr(ggml_init(gparams));
        auto* ctx0 = ctx0_ptr.get();
        if (!ctx0) {
            fprintf(stderr, "%s: failed to init 2D context\n", __func__);
            return false;
        }

        // Input: windowed features [D, ws2, N_2d] where batch dim = N_2d = 256
        auto* x_in = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, D, ws2, N_2d);
        ggml_set_name(x_in, "feat_2d_in");
        ggml_set_input(x_in);

        // Input: latents [D, 1, N_2d] — 1 latent per window
        auto* lat_in = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, D, 1, N_2d);
        ggml_set_name(lat_in, "lat_2d_in");
        ggml_set_input(lat_in);

        // Run perceiver layers (same weights, no positional encoding for 2D path)
        auto* latents = lat_in;
        for (int l = 0; l < n_layers; ++l) {
            latents = edgetam_perceiver_layer_forward(ctx0, latents, x_in,
                                                      nullptr, perc.layers[l]);
        }

        // The 2D latents: [D, 1, N_2d] → squeeze to [D, N_2d] for output
        auto* lat_out = ggml_reshape_2d(ctx0, latents, D, N_2d);

        // Final LayerNorm (shared norm_w/norm_b)
        lat_out = edgetam_layer_norm(ctx0, lat_out, perc.norm_w, perc.norm_b);
        ggml_set_name(lat_out, "lat_2d_out");
        ggml_set_output(lat_out);

        auto* graph = ggml_new_graph_custom(ctx0, 16384, false);
        ggml_build_forward_expand(graph, lat_out);

        ggml_gallocr_ptr galloc(ggml_gallocr_new(
            ggml_backend_get_default_buffer_type(model.backend)));
        if (!ggml_gallocr_reserve(galloc.get(), graph) ||
            !ggml_gallocr_alloc_graph(galloc.get(), graph)) {
            fprintf(stderr, "%s: 2D graph alloc failed\n", __func__);
            return false;
        }

        // Set windowed features
        ggml_backend_tensor_set(x_in, feat_windowed.data(), 0,
                                D * ws2 * N_2d * sizeof(float));

        // Set latents: [D, 256] → interpret as [D, 1, 256]
        ggml_backend_tensor_set(lat_in, latents_2d_data.data(), 0,
                                D * N_2d * sizeof(float));

        if (!edgetam_graph_compute(model.backend, graph, 4)) {
            fprintf(stderr, "%s: 2D graph compute failed\n", __func__);
            return false;
        }

        ggml_backend_tensor_get(lat_out, result_2d.data(), 0,
                                D * N_2d * sizeof(float));
    }

    // ══════════════════════════════════════════════════════════════════════
    // Combine outputs: concat [1D, 2D] along token dimension
    // ══════════════════════════════════════════════════════════════════════

    const int N_total = N_1d + N_2d;  // 512
    out_latents.resize(N_total * D);
    out_pos.resize(N_total * D);

    // 1D latents: first 256 tokens
    memcpy(out_latents.data(), result_1d.data(), D * N_1d * sizeof(float));

    // 2D latents: next 256 tokens
    // The 2D latents are currently in [D, N_2d] flat layout from the graph output.
    // The Python code reshapes (1, 256, 64) → (1, 16, 16, 64), permutes to
    // (1, 64, 16, 16), then flattens back to (1, 256, 64). Since 256 = 16*16
    // and the window indices are already in row-major order (wh*nw_w + ww),
    // this reshape→permute→flatten is a no-op on the data — the token ordering
    // is identical. So we can just copy directly.
    memcpy(out_latents.data() + D * N_1d, result_2d.data(),
           D * N_2d * sizeof(float));

    // ── Position encodings ──────────────────────────────────────────────
    // 1D path: pos is all zeros (no spatial meaning for global tokens)
    memset(out_pos.data(), 0, D * N_1d * sizeof(float));

    // 2D path: sinusoidal PE for a 16×16 grid with dim=64
    // edgetam_sinusoidal_pe_2d produces [D, W, H] layout = [64, 16, 16] = [64 * 256]
    auto pe_2d = edgetam_sinusoidal_pe_2d(nw, nw, D);
    // The PE is in [D, nw_w, nw_h] spatial layout. The 2D latents are indexed
    // by window (wh, ww) in row-major order. The PE spatial index is
    // (w + h * nw_w) matching our window index (wh * nw_w + ww) only if
    // we interpret h=wh, w=ww. edgetam_sinusoidal_pe_2d stores as:
    //   pe[c + x * D + y * D * W]  where x=col, y=row
    // Window index = wh * nw_w + ww, so we need pe at (y=wh, x=ww):
    //   pe[c + ww * D + wh * D * nw_w]
    // Flat token index = wh * nw_w + ww, so dst offset = (wh*nw_w + ww) * D.
    // We can just copy the PE directly since the spatial ordering matches.
    memcpy(out_pos.data() + D * N_1d, pe_2d.data(), D * N_2d * sizeof(float));

    auto t_end = std::chrono::high_resolution_clock::now();
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(t_end - t_start).count();
    fprintf(stderr, "%s: perceiver done in %lld ms — output [%d, %d]\n",
            __func__, ms, N_total, D);

    return true;
}

// Full SAM2 image encoding: preprocess → Hiera → FPN → state
/*****************************************************************************
** Image backbone — public API
*****************************************************************************/

bool edgetam_encode_image(edgetam_state& state,
                          const edgetam_model& model,
                          const edgetam_image& image) {
    return edgetam_encode_image_impl(state, model, image);
}
/*****************************************************************************
** Memory encoder
*****************************************************************************/

// CXBlock: depthwise conv + LayerNorm + pointwise MLP with residual scaling.
static struct ggml_tensor* edgetam_cxblock_forward(
    struct ggml_context* ctx,
    struct ggml_tensor* x,       // [D, H, W, B]
    struct ggml_tensor* dw_w,    // [7, 7, 1, D] depthwise
    struct ggml_tensor* dw_b,    // [D]
    struct ggml_tensor* norm_w,  // [D]
    struct ggml_tensor* norm_b,  // [D]
    struct ggml_tensor* fc1_w,   // [D, 1024]
    struct ggml_tensor* fc1_b,   // [1024]
    struct ggml_tensor* fc2_w,   // [1024, D]
    struct ggml_tensor* fc2_b,   // [D]
    struct ggml_tensor* gamma)   // [D]
{
    const int D = (int)x->ne[0];
    const int H = (int)x->ne[1];
    const int W = (int)x->ne[2];

    // ggml conv expects WHCB layout; internal feature maps are stored as CWHB.
    auto* x_whcb = ggml_cont(ctx, ggml_permute(ctx, x, 2, 0, 1, 3));

    // Depthwise conv (groups = D): use the direct depthwise path.
    // ggml_conv_2d_dw_direct only supports f32 kernel — cast if needed.
    auto* dw_w_f32 = (dw_w->type == GGML_TYPE_F32) ? dw_w : ggml_cast(ctx, dw_w, GGML_TYPE_F32);
    auto* h = ggml_conv_2d_dw_direct(ctx, dw_w_f32, x_whcb, 1, 1, 3, 3, 1, 1);
    h = ggml_add(ctx, h, ggml_reshape_4d(ctx, dw_b, 1, 1, D, 1));
    h = ggml_cont(ctx, ggml_permute(ctx, h, 1, 2, 0, 3));

    // LayerNorm2d
    h = edgetam_layer_norm_2d(ctx, h, norm_w, norm_b);

    // Pointwise MLP: reshape to [D, H*W, B], apply FC, reshape back
    auto* flat = ggml_reshape_3d(ctx, h, D, H * W, 1);
    flat = ggml_add(ctx, ggml_mul_mat(ctx, fc1_w, flat), fc1_b);
    flat = ggml_gelu(ctx, flat);
    flat = ggml_add(ctx, ggml_mul_mat(ctx, fc2_w, flat), fc2_b);
    h = ggml_reshape_4d(ctx, flat, D, H, W, 1);

    // Residual with learnable scaling: x + gamma * h
    auto* gamma_4d = ggml_reshape_4d(ctx, gamma, D, 1, 1, 1);
    h = ggml_mul(ctx, h, gamma_4d);
    return ggml_add(ctx, x, h);
}

/*****************************************************************************
** Prompt building for memory attention
*****************************************************************************/

struct edgetam_prompt_data {
    std::vector<float> prompt;      // [MD * M_total] flat
    std::vector<float> prompt_pos;  // [MD * M_total] flat
    int M_total;                    // total prompt tokens
    int num_obj_ptr_tokens;         // pointer tokens at end (excluded from RoPE)
    int M_spatial;                  // spatial memory tokens = M_total - num_obj_ptr_tokens
};

// Build prompt and prompt_pos tensors CPU-side for memory attention.
// mem_slot_feats[i]: [MD * H * H] raw spatial features (ggml layout)
// mem_slot_pes[i]: [MD * H * H] sinusoidal spatial PE (ggml layout)
// spatial_tpos[i]: temporal position for slot i (0 = conditioning, >0 = non-cond t_pos)
// obj_ptrs[i]: [D] object pointer data
// ptr_tpos[i]: temporal position for pointer i (<0 = skip)
static edgetam_prompt_data edgetam_build_prompt_and_pos(
    const edgetam_model& model,
    const std::vector<std::vector<float>>& mem_slot_feats,
    const std::vector<std::vector<float>>& mem_slot_pes,
    const std::vector<int>& spatial_tpos,
    const std::vector<std::vector<float>>& obj_ptrs,
    const std::vector<int>& ptr_tpos,
    int eff_feat_size = 0) {
    const auto& hp = model.hparams;
    const int MD = hp.mem_out_dim;  // 64
    const int D = hp.neck_dim;      // 256
    const int H = (eff_feat_size > 0) ? eff_feat_size : hp.feat_size();
    // Per-slot token count: from actual data size (handles both HxH and perceiver 512)
    const int HH = mem_slot_feats.empty() ? (H * H)
                 : (int)(mem_slot_feats[0].size() / MD);

    edgetam_prompt_data pd;
    pd.num_obj_ptr_tokens = 0;

    // Read maskmem_tpos_enc from model (one tensor [MD, 1, 1, 7])
    std::vector<float> tpos_all(MD * hp.num_maskmem);
    if (model.mem_enc.tpos[0]) {
        edgetam_read_f32(model.mem_enc.tpos[0], tpos_all.data(), MD * hp.num_maskmem);
    }

    // 1. Spatial memory tokens
    for (size_t s = 0; s < mem_slot_feats.size(); ++s) {
        const int slot_tokens = (int)(mem_slot_feats[s].size() / MD);
        // Append spatial features
        pd.prompt.insert(pd.prompt.end(), mem_slot_feats[s].begin(), mem_slot_feats[s].end());

        // Build positional encoding: spatial PE + temporal PE
        std::vector<float> pos = mem_slot_pes[s];  // copy spatial PE
        int tpos_idx = spatial_tpos[s];
        if (tpos_idx >= 0 && tpos_idx < hp.num_maskmem) {
            int enc_idx = hp.num_maskmem - tpos_idx - 1;  // Python: maskmem_tpos_enc[num_maskmem - tpos - 1]
            for (int n = 0; n < slot_tokens; ++n)
                for (int d = 0; d < MD; ++d)
                    pos[d + n * MD] += tpos_all[d + enc_idx * MD];
        }
        pd.prompt_pos.insert(pd.prompt_pos.end(), pos.begin(), pos.end());
    }
    pd.M_spatial = (int)mem_slot_feats.size() * HH;

    // 2. Object pointer tokens (split each D=256 pointer into D/MD=4 tokens of MD=64)
    const int split = D / MD;  // 4

    // Read obj_ptr_tpos_proj weights for CPU-side matmul
    std::vector<float> tpos_w(D * MD), tpos_b(MD);
    if (model.obj_ptr_tpos_w) {
        edgetam_read_f32(model.obj_ptr_tpos_w, tpos_w.data(), D * MD);
        edgetam_read_f32(model.obj_ptr_tpos_b, tpos_b.data(), MD);
    }

    for (size_t p = 0; p < obj_ptrs.size(); ++p) {
        int rel = ptr_tpos[p];
        if (rel < 0) continue;

        // 1D sine PE for temporal position (normalized by max_obj_ptrs - 1 = 15)
        std::vector<float> sine_pe(D);
        edgetam_get_1d_sine_pe(sine_pe.data(), (float)rel / 15.0f, D);

        // Project 256-dim sine PE → 64-dim via obj_ptr_tpos_proj (CPU matmul)
        // W is [D=256, MD=64] in ggml; y[j] = sum_i W[i + j*D] * x[i] + b[j]
        std::vector<float> proj_pe(MD, 0.0f);
        for (int j = 0; j < MD; ++j) {
            float sum = tpos_b[j];
            for (int i = 0; i < D; ++i)
                sum += tpos_w[i + j * D] * sine_pe[i];
            proj_pe[j] = sum;
        }

        // Split pointer [256] → 4 tokens of [64]
        // Python: ptr.view(1,1,4,64).permute(1,2,0,3).reshape(4,1,64)
        const auto& ptr = obj_ptrs[p];
        for (int t = 0; t < split; ++t) {
            for (int d = 0; d < MD; ++d) {
                pd.prompt.push_back(ptr[t * MD + d]);
                pd.prompt_pos.push_back(proj_pe[d]);
            }
            pd.num_obj_ptr_tokens++;
        }
    }

    pd.M_total = pd.M_spatial + pd.num_obj_ptr_tokens;
    return pd;
}

/*****************************************************************************
** Memory attention
*****************************************************************************/

// Build memory attention graph.
// curr_tokens: [D, N, 1] — current frame image tokens (flattened from 72x72 = 5184)
// src_pos:     [D, N, 1] — sinusoidal PE for current tokens (pos_enc_at_input)
// prompt:      [MD, M_total, 1] — concatenated memory features + split pointer tokens
// prompt_pos:  [MD, M_total, 1] — positional encodings for prompt
// rope_freqs:  [2, D/2, N] — axial RoPE frequencies for Q and self-attn K
// rope_k_freqs:[2, D/2, M_spatial] — repeated axial RoPE for cross-attn spatial K
// num_obj_ptr_tokens: number of pointer tokens at end of prompt (excluded from RoPE)
// Returns: conditioned tokens [D, N, 1]
static struct ggml_tensor* edgetam_build_mem_attn_graph(
    struct ggml_context* ctx,
    const edgetam_model& model,
    struct ggml_tensor* curr_tokens,   // [D, N, 1]
    struct ggml_tensor* src_pos,       // [D, N, 1]
    struct ggml_tensor* prompt,        // [MD, M_total, 1]
    struct ggml_tensor* prompt_pos,    // [MD, M_total, 1]
    struct ggml_tensor* rope_freqs,    // [2, D/2, N]
    struct ggml_tensor* rope_k_freqs,  // [2, D/2, M_spatial] or nullptr
    int num_obj_ptr_tokens) {
    const auto& ma = model.mem_attn;
    const int D = model.hparams.neck_dim;  // 256
    const int N = (int)curr_tokens->ne[1];
    const int M_total = (int)prompt->ne[1];
    const int M_spatial = M_total - num_obj_ptr_tokens;

    // pos_enc_at_input: x = curr + 0.1 * src_pos
    auto* x = ggml_add(ctx, curr_tokens, ggml_scale(ctx, src_pos, 0.1f));
    ggml_set_name(x, "phase7_mem_attn_input");

    for (int l = 0; l < (int)ma.layers.size(); ++l) {
        const auto& ly = ma.layers[l];

        // ── Self-attention with RoPE ──────────────────────────────────────
        {
            auto* x_norm = edgetam_layer_norm(ctx, x, ly.norm1_w, ly.norm1_b);
            auto* q = ggml_add(ctx, ggml_mul_mat(ctx, ly.sa_q_w, x_norm), ly.sa_q_b);
            auto* k = ggml_add(ctx, ggml_mul_mat(ctx, ly.sa_k_w, x_norm), ly.sa_k_b);
            auto* v = ggml_add(ctx, ggml_mul_mat(ctx, ly.sa_v_w, x_norm), ly.sa_v_b);

            // Apply RoPE to Q and K (single-head, [D, N, 1])
            q = edgetam_apply_rope(ctx, q, rope_freqs);
            k = edgetam_apply_rope(ctx, k, rope_freqs);

            // Single-head attention (256-dim)
            q = ggml_reshape_4d(ctx, q, D, 1, N, 1);
            k = ggml_reshape_4d(ctx, k, D, 1, N, 1);
            v = ggml_reshape_4d(ctx, v, D, 1, N, 1);
            q = ggml_cont(ctx, ggml_permute(ctx, q, 0, 2, 1, 3));
            k = ggml_cont(ctx, ggml_permute(ctx, k, 0, 2, 1, 3));
            v = ggml_permute(ctx, v, 0, 2, 1, 3);

            float scale = 1.0f / sqrtf((float)D);
            auto* sa_out = ggml_flash_attn_ext(ctx, q, k, v, nullptr, scale, 0.0f, 0.0f);
            sa_out = ggml_reshape_3d(ctx, sa_out, D, N, 1);
            sa_out = ggml_add(ctx, ggml_mul_mat(ctx, ly.sa_out_w, sa_out), ly.sa_out_b);
            x = ggml_add(ctx, x, sa_out);
            edgetam_name_tensorf(x, "phase7_mem_attn_layer%d_after_sa", l);
        }

        // ── Cross-attention to memory (kv_dim=64→256) with RoPE ──────────
        {
            auto* x_norm = edgetam_layer_norm(ctx, x, ly.norm2_w, ly.norm2_b);
            auto* q = ggml_add(ctx, ggml_mul_mat(ctx, ly.ca_q_w, x_norm), ly.ca_q_b);

            // K: project from (prompt + prompt_pos) — pos enc added before projection
            auto* kv_with_pos = ggml_add(ctx, prompt, prompt_pos);
            auto* k = ggml_add(ctx, ggml_mul_mat(ctx, ly.ca_k_w, kv_with_pos), ly.ca_k_b);
            // V: project from prompt only (no pos enc)
            auto* v = ggml_add(ctx, ggml_mul_mat(ctx, ly.ca_v_w, prompt), ly.ca_v_b);

            // Apply RoPE to Q
            q = edgetam_apply_rope(ctx, q, rope_freqs);

            // Apply RoPE to spatial K only (exclude num_obj_ptr_tokens tail keys)
            if (M_spatial > 0 && rope_k_freqs) {
                auto* k_spatial = ggml_cont(ctx, ggml_view_3d(ctx, k,
                                                              D, M_spatial, 1, k->nb[1], k->nb[2], 0));
                k_spatial = edgetam_apply_rope(ctx, k_spatial, rope_k_freqs);
                if (num_obj_ptr_tokens > 0) {
                    auto* k_ptr = ggml_cont(ctx, ggml_view_3d(ctx, k,
                                                              D, num_obj_ptr_tokens, 1, k->nb[1], k->nb[2],
                                                              (size_t)M_spatial * k->nb[1]));
                    k = ggml_concat(ctx, k_spatial, k_ptr, 1);
                } else {
                    k = k_spatial;
                }
            }

            // Flash attention (single head)
            q = ggml_reshape_4d(ctx, q, D, 1, N, 1);
            k = ggml_reshape_4d(ctx, k, D, 1, M_total, 1);
            v = ggml_reshape_4d(ctx, v, D, 1, M_total, 1);
            q = ggml_cont(ctx, ggml_permute(ctx, q, 0, 2, 1, 3));
            k = ggml_cont(ctx, ggml_permute(ctx, k, 0, 2, 1, 3));
            v = ggml_permute(ctx, v, 0, 2, 1, 3);

            float scale = 1.0f / sqrtf((float)D);
            auto* ca_out = ggml_flash_attn_ext(ctx, q, k, v, nullptr, scale, 0.0f, 0.0f);
            ca_out = ggml_reshape_3d(ctx, ca_out, D, N, 1);
            ca_out = ggml_add(ctx, ggml_mul_mat(ctx, ly.ca_out_w, ca_out), ly.ca_out_b);
            x = ggml_add(ctx, x, ca_out);
            edgetam_name_tensorf(x, "phase7_mem_attn_layer%d_after_ca", l);
        }

        // ── FFN ───────────────────────────────────────────────────────────
        {
            auto* x_norm = edgetam_layer_norm(ctx, x, ly.norm3_w, ly.norm3_b);
            auto* ffn = ggml_add(ctx, ggml_mul_mat(ctx, ly.ffn_fc1_w, x_norm), ly.ffn_fc1_b);
            ffn = ggml_relu(ctx, ffn);
            ffn = ggml_add(ctx, ggml_mul_mat(ctx, ly.ffn_fc2_w, ffn), ly.ffn_fc2_b);
            x = ggml_add(ctx, x, ffn);
            edgetam_name_tensorf(x, "phase7_mem_attn_layer%d_after_ffn", l);
        }
    }

    // Final norm
    auto* norm_w = model.tensors.at("mem_attn.norm.weight");
    auto* norm_b = model.tensors.at("mem_attn.norm.bias");
    x = edgetam_layer_norm(ctx, x, norm_w, norm_b);
    ggml_set_name(x, "phase7_mem_attn_output");

    return x;  // [D, N, 1]
}

/*****************************************************************************
** Object pointer extraction
*****************************************************************************/

// Extract object pointer from SAM output token via 3-layer MLP (CPU-side).
static void edgetam_extract_obj_ptr_cpu(
    const edgetam_model& model,
    const float* sam_token_data,  // [D]
    float obj_score,
    float* out_ptr)  // [D]
{
    const auto& hp = model.hparams;
    const int D = hp.neck_dim;

    // SAM2/EdgeTAM with fixed_no_obj_ptr: blend projected ptr with no_obj_ptr
    // based on presence score λ.
    // SAM3 / SAM2 without fixed_no_obj_ptr: binary threshold.
    if ((hp.is_sam2() || hp.is_edgetam()) && hp.fixed_no_obj_ptr) {
        // λ = (obj_score > 0) ? 1.0 : 0.0  (hard threshold, not sigmoid)
        float lambda = (obj_score > 0.0f) ? 1.0f : 0.0f;

        // Project token through MLP
        std::vector<float> h(D), tmp(D);
        std::copy(sam_token_data, sam_token_data + D, h.data());
        for (int j = 0; j < 3; ++j) {
            auto* w = model.obj_ptr_proj_w[j];
            auto* b = model.obj_ptr_proj_b[j];
            int nel_w = (int)(w->ne[0] * w->ne[1]);
            std::vector<float> w_data(nel_w), b_data(D);
            edgetam_read_f32(w, w_data.data(), nel_w);
            edgetam_read_f32(b, b_data.data(), D);
            for (int o = 0; o < D; ++o) {
                float sum = b_data[o];
                for (int i = 0; i < D; ++i) sum += w_data[o * D + i] * h[i];
                tmp[o] = (j < 2) ? std::max(0.0f, sum) : sum;
            }
            std::swap(h, tmp);
        }

        // Blend: obj_ptr = λ * projected + (1-λ) * no_obj_ptr
        std::vector<float> no_ptr(D);
        ggml_backend_tensor_get(model.no_obj_ptr, no_ptr.data(), 0, D * sizeof(float));
        for (int i = 0; i < D; ++i)
            out_ptr[i] = lambda * h[i] + (1.0f - lambda) * no_ptr[i];
        return;
    }

    // SAM3 / default path: binary threshold
    if (obj_score <= 0.0f) {
        ggml_backend_tensor_get(model.no_obj_ptr, out_ptr, 0, D * sizeof(float));
        return;
    }

    std::vector<float> h(D), tmp(D);
    std::copy(sam_token_data, sam_token_data + D, h.data());

    for (int j = 0; j < 3; ++j) {
        auto* w = model.obj_ptr_proj_w[j];
        auto* b = model.obj_ptr_proj_b[j];

        int nel_w = (int)(w->ne[0] * w->ne[1]);
        std::vector<float> w_data(nel_w);
        edgetam_read_f32(w, w_data.data(), nel_w);

        std::vector<float> b_data(D);
        edgetam_read_f32(b, b_data.data(), D);

        for (int o = 0; o < D; ++o) {
            float sum = b_data[o];
            for (int i = 0; i < D; ++i) {
                sum += w_data[o * D + i] * h[i];
            }
            tmp[o] = (j < 2) ? std::max(0.0f, sum) : sum;
        }
        std::swap(h, tmp);
    }
    std::copy(h.begin(), h.end(), out_ptr);
}

/*****************************************************************************
** Tracker infrastructure
*****************************************************************************/

// Select memory frames for propagation (most recent + evenly spaced).
static std::vector<int> edgetam_select_memory_frames(
    const std::vector<edgetam_memory_slot>& bank,
    int max_slots) {
    if ((int)bank.size() <= max_slots) {
        std::vector<int> all(bank.size());
        for (int i = 0; i < (int)bank.size(); ++i) all[i] = i;
        return all;
    }
    std::vector<int> selected;
    selected.push_back(0);
    selected.push_back((int)bank.size() - 1);
    int remaining = max_slots - 2;
    if (remaining > 0) {
        float step = (float)(bank.size() - 2) / (remaining + 1);
        for (int i = 0; i < remaining; ++i) {
            int idx = 1 + (int)((i + 1) * step);
            idx = std::min(idx, (int)bank.size() - 2);
            selected.push_back(idx);
        }
    }
    std::sort(selected.begin(), selected.end());
    selected.erase(std::unique(selected.begin(), selected.end()), selected.end());
    return selected;
}

// Compute mask IoU between two binary masks.
static float edgetam_mask_iou(const uint8_t* a, const uint8_t* b, int n) {
    int inter = 0, uni = 0;
    for (int i = 0; i < n; ++i) {
        bool va = a[i] > 127;
        bool vb = b[i] > 127;
        if (va && vb) ++inter;
        if (va || vb) ++uni;
    }
    return (uni > 0) ? (float)inter / uni : 0.0f;
}

/*****************************************************************************
** Post-processing: hole filling and sprinkle removal
*****************************************************************************/

// Fill small holes in a binary mask using BFS connected components.
static void edgetam_fill_holes(uint8_t* mask, int w, int h, int area_threshold) {
    const int n = w * h;
    std::vector<int> labels(n, -1);
    int next_label = 0;
    std::vector<int> component_sizes;

    for (int i = 0; i < n; ++i) {
        if (mask[i] > 127 || labels[i] >= 0) continue;
        int label = next_label++;
        component_sizes.push_back(0);
        std::vector<int> queue;
        queue.push_back(i);
        labels[i] = label;
        int head = 0;
        bool touches_border = false;
        while (head < (int)queue.size()) {
            int p = queue[head++];
            component_sizes[label]++;
            int px = p % w, py = p / w;
            if (px == 0 || px == w - 1 || py == 0 || py == h - 1) touches_border = true;
            int dx[] = {-1, 1, 0, 0};
            int dy[] = {0, 0, -1, 1};
            for (int d = 0; d < 4; ++d) {
                int nx2 = px + dx[d], ny2 = py + dy[d];
                if (nx2 < 0 || nx2 >= w || ny2 < 0 || ny2 >= h) continue;
                int ni = ny2 * w + nx2;
                if (mask[ni] <= 127 && labels[ni] < 0) {
                    labels[ni] = label;
                    queue.push_back(ni);
                }
            }
        }
        if (touches_border) component_sizes[label] = area_threshold + 1;
    }
    for (int i = 0; i < n; ++i) {
        if (mask[i] <= 127 && labels[i] >= 0 && component_sizes[labels[i]] <= area_threshold) {
            mask[i] = 255;
        }
    }
}

// Remove small foreground sprinkles.
static void edgetam_remove_sprinkles(uint8_t* mask, int w, int h, int area_threshold) {
    const int n = w * h;
    std::vector<int> labels(n, -1);
    int next_label = 0;
    std::vector<int> component_sizes;

    for (int i = 0; i < n; ++i) {
        if (mask[i] <= 127 || labels[i] >= 0) continue;
        int label = next_label++;
        component_sizes.push_back(0);
        std::vector<int> queue;
        queue.push_back(i);
        labels[i] = label;
        int head = 0;
        while (head < (int)queue.size()) {
            int p = queue[head++];
            component_sizes[label]++;
            int px = p % w, py = p / w;
            int dx[] = {-1, 1, 0, 0};
            int dy[] = {0, 0, -1, 1};
            for (int d = 0; d < 4; ++d) {
                int nx2 = px + dx[d], ny2 = py + dy[d];
                if (nx2 < 0 || nx2 >= w || ny2 < 0 || ny2 >= h) continue;
                int ni = ny2 * w + nx2;
                if (mask[ni] > 127 && labels[ni] < 0) {
                    labels[ni] = label;
                    queue.push_back(ni);
                }
            }
        }
    }
    for (int i = 0; i < n; ++i) {
        if (mask[i] > 127 && labels[i] >= 0 && component_sizes[labels[i]] <= area_threshold) {
            mask[i] = 0;
        }
    }
}

// Resolve overlapping masks: higher-scoring instances take priority.
static void edgetam_resolve_overlaps(std::vector<edgetam_detection>& dets) {
    if (dets.size() <= 1) return;
    const int w = dets[0].mask.width;
    const int h = dets[0].mask.height;
    if (w == 0 || h == 0) return;
    std::sort(dets.begin(), dets.end(), [](const edgetam_detection& a, const edgetam_detection& b) {
        return a.score > b.score;
    });
    const int n = w * h;
    for (int i = 0; i < n; ++i) {
        bool claimed = false;
        for (auto& det : dets) {
            if (det.mask.data.empty()) continue;
            if (claimed) {
                det.mask.data[i] = 0;
            } else if (det.mask.data[i] > 127) {
                claimed = true;
            }
        }
    }
}

/*****************************************************************************
** Post-processing: NMS, bilinear interpolation, mask binarization
*****************************************************************************/

// Compute IoU between two boxes [x0, y0, x1, y1].
static float edgetam_box_iou(const edgetam_box& a, const edgetam_box& b) {
    float x0 = std::max(a.x0, b.x0);
    float y0 = std::max(a.y0, b.y0);
    float x1 = std::min(a.x1, b.x1);
    float y1 = std::min(a.y1, b.y1);
    float inter = std::max(0.0f, x1 - x0) * std::max(0.0f, y1 - y0);
    float area_a = (a.x1 - a.x0) * (a.y1 - a.y0);
    float area_b = (b.x1 - b.x0) * (b.y1 - b.y0);
    float uni = area_a + area_b - inter;
    return (uni > 0.0f) ? inter / uni : 0.0f;
}

// Non-maximum suppression on detections, sorted by score descending.
// Returns indices of kept detections.
static std::vector<int> edgetam_nms(const std::vector<edgetam_detection>& dets, float iou_thresh) {
    // Sort indices by score descending
    std::vector<int> indices(dets.size());
    for (int i = 0; i < (int)dets.size(); ++i) indices[i] = i;
    std::sort(indices.begin(), indices.end(), [&](int a, int b) {
        return dets[a].score > dets[b].score;
    });

    std::vector<bool> suppressed(dets.size(), false);
    std::vector<int> keep;

    for (int idx : indices) {
        if (suppressed[idx]) continue;
        keep.push_back(idx);
        for (int j : indices) {
            if (suppressed[j] || j == idx) continue;
            if (edgetam_box_iou(dets[idx].box, dets[j].box) > iou_thresh) {
                suppressed[j] = true;
            }
        }
    }

    return keep;
}

// Bilinear interpolation of a flat mask [H_in * W_in] to [H_out * W_out].
// Uses double for coordinate math to match PyTorch F.interpolate precision.
static std::vector<float> edgetam_bilinear_interpolate(const float* src, int src_w, int src_h,
                                                    int dst_w, int dst_h) {
    std::vector<float> dst(dst_w * dst_h);
    const double sx = (double)src_w / dst_w;
    const double sy = (double)src_h / dst_h;

    for (int y = 0; y < dst_h; ++y) {
        double fy = (y + 0.5) * sy - 0.5;
        fy = std::max(0.0, std::min(fy, (double)(src_h - 1)));
        const int y0 = std::min((int)fy, src_h - 2);
        const int y1 = y0 + 1;
        const float wy = (float)(fy - y0);

        for (int x = 0; x < dst_w; ++x) {
            double fx = (x + 0.5) * sx - 0.5;
            fx = std::max(0.0, std::min(fx, (double)(src_w - 1)));
            const int x0 = std::min((int)fx, src_w - 2);
            const int x1 = x0 + 1;
            const float wx = (float)(fx - x0);

            float v = (1 - wy) * ((1 - wx) * src[y0 * src_w + x0] + wx * src[y0 * src_w + x1]) + wy * ((1 - wx) * src[y1 * src_w + x0] + wx * src[y1 * src_w + x1]);
            dst[y * dst_w + x] = v;
        }
    }
    return dst;
}

// Convert (cx, cy, w, h) in [0,1] to (x0, y0, x1, y1) in pixel coordinates.
static edgetam_box edgetam_cxcywh_to_xyxy(float cx, float cy, float w, float h,
                                    int img_w, int img_h) {
    edgetam_box box;
    box.x0 = (cx - w * 0.5f) * img_w;
    box.y0 = (cy - h * 0.5f) * img_h;
    box.x1 = (cx + w * 0.5f) * img_w;
    box.y1 = (cy + h * 0.5f) * img_h;
    // Clamp to image bounds
    box.x0 = std::max(0.0f, std::min(box.x0, (float)img_w));
    box.y0 = std::max(0.0f, std::min(box.y0, (float)img_h));
    box.x1 = std::max(0.0f, std::min(box.x1, (float)img_w));
    box.y1 = std::max(0.0f, std::min(box.y1, (float)img_h));
    return box;
}

/*****************************************************************************
** Image segmentation — PCS (text-prompted)
*****************************************************************************/

/*****************************************************************************
** SAM attention helper (separate Q, K, V weight/bias)
*****************************************************************************/

static struct ggml_tensor* edgetam_sam_attention(
    struct ggml_context* ctx,
    struct ggml_tensor* q_in,  // [D, N_q, B]
    struct ggml_tensor* k_in,  // [D, N_kv, B]
    struct ggml_tensor* v_in,  // [D, N_kv, B]
    const edgetam_sam_attn& attn,
    int n_heads) {
    const int64_t N_q = q_in->ne[1];
    const int64_t B = q_in->ne[2];
    const int64_t N_kv = k_in->ne[1];

    // Project
    auto* Q = ggml_add(ctx, ggml_mul_mat(ctx, attn.q_w, q_in), attn.q_b);
    auto* K = ggml_add(ctx, ggml_mul_mat(ctx, attn.k_w, k_in), attn.k_b);
    auto* V = ggml_add(ctx, ggml_mul_mat(ctx, attn.v_w, v_in), attn.v_b);

    // internal_dim = out_proj cols = attn.q_w->ne[1]
    const int64_t ID = attn.q_w->ne[1];
    const int64_t HD = ID / n_heads;

    // Reshape to multi-head: [HD, N, NH, B]
    Q = ggml_reshape_4d(ctx, Q, HD, n_heads, N_q, B);
    Q = ggml_cont(ctx, ggml_permute(ctx, Q, 0, 2, 1, 3));  // [HD, N_q, NH, B]

    K = ggml_reshape_4d(ctx, K, HD, n_heads, N_kv, B);
    K = ggml_cont(ctx, ggml_permute(ctx, K, 0, 2, 1, 3));  // [HD, N_kv, NH, B]

    V = ggml_reshape_4d(ctx, V, HD, n_heads, N_kv, B);
    V = ggml_cont(ctx, ggml_permute(ctx, V, 0, 2, 1, 3));  // [HD, N_kv, NH, B] contiguous

    // Attention
    float scale = 1.0f / sqrtf((float)HD);
    auto* out = ggml_flash_attn_ext(ctx, Q, K, V, nullptr, scale, 0.0f, 0.0f);
    // out: [HD, NH, N_q, B] (flash_attn_ext swaps dims 1,2 vs input)

#if 0  // Manual SDPA (for debugging only)
    auto* Q3 = ggml_reshape_3d(ctx, Q, HD, N_q, n_heads * B);
    auto* K3 = ggml_reshape_3d(ctx, K, HD, N_kv, n_heads * B);
    auto* V3 = ggml_reshape_3d(ctx, V, HD, N_kv, n_heads * B);
    // QK^T: ggml_mul_mat(K, Q) → K^T @ Q → [N_kv, N_q, NH*B]
    auto* attn_scores = ggml_mul_mat(ctx, K3, Q3);
    attn_scores = ggml_scale(ctx, attn_scores, scale);
    attn_scores = ggml_soft_max(ctx, attn_scores);

    // attn @ V: need attn^T [N_q, N_kv] and V^T [HD, N_kv]
    // ggml_mul_mat(attn^T, V) = (attn^T)^T @ V = attn @ V = [N_q, HD]... no.
    // ggml_mul_mat(A, B) = A^T @ B where A=[K, M], B=[K, N] → [M, N]
    // Want: output[q, d] = sum_k attn[q, k] * V[k, d]
    // = (V^T @ attn^T)^T... let me think differently.
    // attn_scores is [N_kv, N_q, NH*B]. For each head:
    //   attn[k, q] = attn_scores[k, q]  (col q has the weights for query q)
    // V3 is [HD, N_kv, NH*B].
    // Want: out[d, q] = sum_k V[d, k] * attn[k, q] = V @ attn
    // = ggml_mul_mat? mul_mat(A, B) = A^T B with A=[K, M], B=[K, N] → [M, N]
    // V has ne=[HD, N_kv, ...]. attn has ne=[N_kv, N_q, ...].
    // If A=V3 (ne0=HD, ne1=N_kv) and B=attn_scores (ne0=N_kv, ne1=N_q):
    // Shared dim ne0: V3 ne0=HD ≠ attn ne0=N_kv. Mismatch!
    //
    // Need to transpose V: V^T is [N_kv, HD]. Then A=V^T, B=attn_scores.
    // A ne0=N_kv, B ne0=N_kv → shared. A^T B = V @ attn → [HD, N_q]. ✓
    auto* VT = ggml_permute(ctx, V3, 1, 0, 2, 3);  // [N_kv, HD, NH*B]
    VT = ggml_cont(ctx, VT);
    auto* out3 = ggml_mul_mat(ctx, VT, attn_scores);  // [HD, N_q, NH*B]

    // Reshape back to 4D: [HD, N_q, NH, B]
    auto* out = ggml_reshape_4d(ctx, out3, HD, N_q, n_heads, B);
    // Permute to [HD, NH, N_q, B] to match flash_attn_ext output convention
    out = ggml_cont(ctx, ggml_permute(ctx, out, 0, 2, 1, 3));
#endif

    // Merge heads: [ID=HD*NH, N_q, B]
    auto* merged = ggml_reshape_3d(ctx, out, ID, N_q, B);

    // Output projection
    out = ggml_mul_mat(ctx, attn.out_w, merged);
    out = ggml_add(ctx, out, attn.out_b);

    return out;
}

/*****************************************************************************
** SAM prompt encoder — graph building
*****************************************************************************/

// Random Fourier positional encoding for a single (x, y) coordinate
// coords_norm: normalized to [0, 1], pe_gaussian: PyTorch row-major [2, 128]
// Output: [256] = [sin(128); cos(128)]
static void edgetam_pe_encode_coord(float* out, float x_norm, float y_norm,
                                 const float* pe_gauss, int num_pos_feats) {
    // Map [0,1] → [-1,1]
    float coords[2] = {2.0f * x_norm - 1.0f, 2.0f * y_norm - 1.0f};

    // coords @ pe_gaussian → [128]
    for (int i = 0; i < num_pos_feats; ++i) {
        float dot = coords[0] * pe_gauss[i] +
                    coords[1] * pe_gauss[num_pos_feats + i];
        dot *= 2.0f * (float)M_PI;
        out[i] = sinf(dot);
        out[i + num_pos_feats] = cosf(dot);
    }
}

// Read SAM prompt encoder weights from GPU and cache them in state.
// Also pre-computes the dense PE grid and no-mask tiled embedding.
// These never change between PVS calls for the same model.
static void edgetam_populate_pe_cache(edgetam_state& state, const edgetam_model& model) {
    if (state.pe_cache_valid) return;

    const int D = model.hparams.sam_embed_dim;  // 256
    const int H = edgetam_eff_feat_size(state, model.hparams);
    const int num_pos_feats = D / 2;            // 128
    const int pe_nel = 2 * num_pos_feats;       // 256
    const auto& pe = model.sam_pe;

    state.pe_gauss_cache.resize(pe_nel);
    edgetam_read_f32(pe.pe_gaussian, state.pe_gauss_cache.data(), pe_nel);
    for (int i = 0; i < 4; ++i)
        edgetam_read_f32(pe.point_embed[i], state.point_emb_cache[i], D);
    edgetam_read_f32(pe.not_a_point_embed, state.not_a_point_cache, D);
    edgetam_read_f32(pe.no_mask_embed, state.no_mask_emb_cache, D);

    state.dense_pe_cache.resize(D * H * H);
    for (int row = 0; row < H; ++row) {
        for (int col = 0; col < H; ++col) {
            float x_norm = ((float)col + 0.5f) / (float)H;
            float y_norm = ((float)row + 0.5f) / (float)H;
            float pe_vec[256];
            edgetam_pe_encode_coord(pe_vec, x_norm, y_norm,
                                 state.pe_gauss_cache.data(), num_pos_feats);
            for (int d = 0; d < D; ++d)
                state.dense_pe_cache[d + col * D + row * D * H] = pe_vec[d];
        }
    }

    state.dense_nomask_cache.resize(D * H * H);
    for (int row = 0; row < H; ++row) {
        for (int col = 0; col < H; ++col) {
            for (int d = 0; d < D; ++d)
                state.dense_nomask_cache[d + col * D + row * D * H] = state.no_mask_emb_cache[d];
        }
    }

    state.pe_cache_valid = true;
    fprintf(stderr, "%s: PE cache populated (%d embeddings, %.1f KB dense grids)\n",
            __func__, pe_nel, 2.0f * D * H * H * sizeof(float) / 1024.0f);
}

// Match the official image predictor prompt ordering:
//   box corners (if any) → user points → trailing padding point.
// Even when a box is present, SAM keeps the final padding token because boxes
// are merged into the point stream before calling PromptEncoder(points=..., boxes=None).
static void edgetam_collect_pvs_prompt_tokens(const edgetam_pvs_params& params,
                                           std::vector<float>& all_coords,
                                           std::vector<int>& all_labels) {
    all_coords.clear();
    all_labels.clear();

    if (params.use_box) {
        all_coords.push_back(params.box.x0);
        all_coords.push_back(params.box.y0);
        all_labels.push_back(2);

        all_coords.push_back(params.box.x1);
        all_coords.push_back(params.box.y1);
        all_labels.push_back(3);
    }

    for (const auto& pt : params.pos_points) {
        all_coords.push_back(pt.x);
        all_coords.push_back(pt.y);
        all_labels.push_back(1);
    }
    for (const auto& pt : params.neg_points) {
        all_coords.push_back(pt.x);
        all_coords.push_back(pt.y);
        all_labels.push_back(0);
    }

    all_coords.push_back(0.0f);
    all_coords.push_back(0.0f);
    all_labels.push_back(-1);
}

// Build sparse and dense embeddings from point/box prompts
// sparse_out: [D, N_pts, 1] where N_pts = n_pos + n_neg + (use_box ? 2 : 0) + pad
// dense_out:  [D, H, H, 1] (no-mask default or mask downsample)
struct edgetam_pe_result {
    struct ggml_tensor* sparse;    // [D, N_pts, 1]
    struct ggml_tensor* dense;     // [D, H, H, 1]
    struct ggml_tensor* image_pe;  // [D, H, H, 1] — dense positional encoding grid
    int n_tokens;
};

static edgetam_pe_result edgetam_build_sam_pe(
    struct ggml_context* ctx,
    const edgetam_pvs_params& params,
    int embed_dim, int feat_size) {
    const int D = embed_dim;  // 256
    const int H = feat_size;  // 72

    int N_pts = (int)(params.pos_points.size() + params.neg_points.size()) + 1;  // pad
    if (params.use_box) N_pts += 2;

    auto* sparse = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, N_pts, 1);
    ggml_set_name(sparse, "sam_pe_sparse");
    ggml_set_input(sparse);

    auto* image_pe = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, H, H, 1);
    ggml_set_name(image_pe, "sam_pe_image_pe");
    ggml_set_input(image_pe);

    auto* dense = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, H, H, 1);
    ggml_set_name(dense, "sam_pe_dense");
    ggml_set_input(dense);

    edgetam_pe_result result;
    result.sparse = sparse;
    result.dense = dense;
    result.image_pe = image_pe;
    result.n_tokens = N_pts;
    return result;
}

/*****************************************************************************
** SAM mask decoder — graph building
*****************************************************************************/

// TwoWayAttentionBlock forward
static void edgetam_twoway_block_forward(
    struct ggml_context* ctx,
    struct ggml_tensor*& queries,  // [D, N_q, B] — modified in place
    struct ggml_tensor*& keys,     // [D, N_kv, B] — modified in place
    struct ggml_tensor* query_pe,  // [D, N_q, B]
    struct ggml_tensor* key_pe,    // [D, N_kv, B]
    const edgetam_twoway_block& blk,
    int n_heads,
    bool skip_first_layer_pe) {
    // 1. Self-attention on queries
    if (skip_first_layer_pe) {
        // Python: queries = self.self_attn(q=queries, k=queries, v=queries)
        // No residual connection when skipping first layer PE
        queries = edgetam_sam_attention(ctx, queries, queries, queries, blk.self_attn, n_heads);
    } else {
        auto* q = ggml_add(ctx, queries, query_pe);
        auto* attn_out = edgetam_sam_attention(ctx, q, q, queries, blk.self_attn, n_heads);
        queries = ggml_add(ctx, queries, attn_out);
    }
    queries = edgetam_layer_norm(ctx, queries, blk.norm1_w, blk.norm1_b);

    // 2. Cross-attention: tokens attending to image
    {
        auto* q = ggml_add(ctx, queries, query_pe);
        auto* k = ggml_add(ctx, keys, key_pe);
        auto* attn_out = edgetam_sam_attention(ctx, q, k, keys, blk.ca_tok2img, n_heads);
        queries = ggml_add(ctx, queries, attn_out);
        queries = edgetam_layer_norm(ctx, queries, blk.norm2_w, blk.norm2_b);
    }

    // 3. MLP on queries (ReLU activation)
    {
        auto* mlp = ggml_mul_mat(ctx, blk.mlp_fc1_w, queries);
        mlp = ggml_add(ctx, mlp, blk.mlp_fc1_b);
        mlp = ggml_relu(ctx, mlp);
        mlp = ggml_mul_mat(ctx, blk.mlp_fc2_w, mlp);
        mlp = ggml_add(ctx, mlp, blk.mlp_fc2_b);
        queries = ggml_add(ctx, queries, mlp);
        queries = edgetam_layer_norm(ctx, queries, blk.norm3_w, blk.norm3_b);
    }

    // 4. Cross-attention: image attending to tokens
    {
        auto* q = ggml_add(ctx, queries, query_pe);
        auto* k = ggml_add(ctx, keys, key_pe);
        // Note: q and k are swapped — image (k) attends to tokens (q)
        auto* attn_out = edgetam_sam_attention(ctx, k, q, queries, blk.ca_img2tok, n_heads);
        keys = ggml_add(ctx, keys, attn_out);
        keys = edgetam_layer_norm(ctx, keys, blk.norm4_w, blk.norm4_b);
    }
}

// MLP forward: N layers with ReLU (except last), optional sigmoid on last
static struct ggml_tensor* edgetam_mlp_forward(
    struct ggml_context* ctx,
    struct ggml_tensor* x,
    struct ggml_tensor* const* weights,
    struct ggml_tensor* const* biases,
    int n_layers,
    bool sigmoid_output = false) {
    for (int i = 0; i < n_layers; ++i) {
        x = ggml_mul_mat(ctx, weights[i], x);
        x = ggml_add(ctx, x, biases[i]);
        if (i < n_layers - 1) {
            x = ggml_relu(ctx, x);
        }
    }
    if (sigmoid_output) {
        x = ggml_sigmoid(ctx, x);
    }
    return x;
}

// Full SAM mask decoder graph
// Inputs:
//   image_feats:  [D, H, H, 1] — tracker neck features (scale 2 = 72×72)
//   image_pe:     [D, H, H, 1] — dense positional encoding
//   sparse_emb:   [D, N_pts, 1] — sparse prompt embeddings
//   dense_emb:    [D, H, H, 1] — dense prompt embeddings (no_mask default)
//   feat_s0:      [D, H0, H0, 1] — high-res features (scale 0 = 288×288)
//   feat_s1:      [D, H1, H1, 1] — mid-res features (scale 1 = 144×144)
// Outputs: edgetam_dec_result with masks, iou_pred, obj_score, sam_token_out
struct edgetam_dec_result {
    struct ggml_tensor* masks;        // [288*288, N_masks, 1]
    struct ggml_tensor* iou_pred;     // [N_masks, 1]
    struct ggml_tensor* obj_score;    // [1, 1]
    struct ggml_tensor* sam_token;    // [D, 1] — for object pointer
    struct ggml_tensor* mask_tokens;  // [D, N_masks, 1] — raw SAM mask tokens
};

static edgetam_dec_result edgetam_build_sam_dec_graph(
    struct ggml_context* ctx,
    const edgetam_model& model,
    struct ggml_tensor* image_feats,  // [D, H, H, 1]
    struct ggml_tensor* image_pe,     // [D, H, H, 1]
    struct ggml_tensor* sparse_emb,   // [D, N_pts, 1]
    struct ggml_tensor* dense_emb,    // [D, H, H, 1]
    struct ggml_tensor* feat_s0,      // [D, H*4, H*4, 1] high-res
    struct ggml_tensor* feat_s1,     // [D, H*2, H*2, 1] mid-res
    int eff_feat_size = 0)
{
    const auto& dec = model.sam_dec;
    const auto& hp = model.hparams;
    const int D = hp.sam_embed_dim;  // 256
    const int H = (eff_feat_size > 0) ? eff_feat_size : hp.feat_size();
    const int N_pts = (int)sparse_emb->ne[1];
    const int n_heads = 8;                               // SAM uses 8 heads
    const int num_mask_tokens = hp.sam_n_multimask + 1;  // 4

    // ── Concatenate output tokens ────────────────────────────────────────
    // When pred_obj_scores=True:  [obj_score(1,D), iou(1,D), masks(4,D)] = 6 tokens
    // When pred_obj_scores=False: [iou(1,D), masks(4,D)] = 5 tokens (older SAM2)
    const bool has_obj_score = (dec.obj_score_token != nullptr);
    const int n_special = (has_obj_score ? 6 : 5);

    struct ggml_tensor* output_tokens;
    if (has_obj_score) {
        output_tokens = ggml_concat(ctx, dec.obj_score_token, dec.iou_token, 1);
    } else {
        output_tokens = ggml_reshape_2d(ctx, dec.iou_token, D, 1);
    }
    output_tokens = ggml_concat(ctx, output_tokens, dec.mask_tokens, 1);
    output_tokens = ggml_reshape_3d(ctx, output_tokens, D, n_special, 1);
    auto* tokens = ggml_concat(ctx, output_tokens, sparse_emb, 1);
    ggml_set_name(tokens, "sam_dec_tokens_initial");

    const int N_tok = 6 + N_pts;

    auto* src = ggml_add(ctx, image_feats, dense_emb);
    src = ggml_reshape_3d(ctx, src, D, H * H, 1);
    auto* pos_src = ggml_reshape_3d(ctx, image_pe, D, H * H, 1);

    auto* queries = tokens;
    auto* keys = src;
    auto* query_pe = tokens;  // query PE = initial point embedding
    auto* key_pe = pos_src;

    for (int i = 0; i < hp.sam_dec_depth; ++i) {
        edgetam_twoway_block_forward(ctx, queries, keys, query_pe, key_pe,
                                  dec.twoway_blocks[i], n_heads,
                                  /*skip_first_layer_pe=*/(i == 0));
        edgetam_name_tensorf(queries, "sam_dec_block%d_queries", i);
        edgetam_name_tensorf(keys, "sam_dec_block%d_keys", i);
    }

    // Final attention: tokens → image
    {
        auto* q = ggml_add(ctx, queries, query_pe);
        auto* k = ggml_add(ctx, keys, key_pe);
        auto* attn_out = edgetam_sam_attention(ctx, q, k, keys, dec.final_attn, n_heads);
        queries = ggml_add(ctx, queries, attn_out);
        queries = edgetam_layer_norm(ctx, queries, dec.final_norm_w, dec.final_norm_b);
        ggml_set_name(queries, "sam_dec_final_queries");
    }

    // ── Extract output tokens ────────────────────────────────────────────
    // With pred_obj_scores=True (6 tokens):  obj(0), iou(1), masks(2..5)
    // With pred_obj_scores=False (5 tokens): iou(0), masks(1..4)
    const int s = has_obj_score ? 1 : 0;
    auto* iou_token_out = ggml_view_3d(ctx, queries, D, 1, 1,
                                       queries->nb[1], queries->nb[2],
                                       s * queries->nb[1]);
    iou_token_out = ggml_cont(ctx, iou_token_out);  // [D, 1, 1]

    auto* mask_tokens_out = ggml_view_3d(ctx, queries, D, num_mask_tokens, 1,
                                         queries->nb[1], queries->nb[2],
                                         (s + 1) * queries->nb[1]);
    mask_tokens_out = ggml_cont(ctx, mask_tokens_out);  // [D, 4, 1]
    ggml_set_name(mask_tokens_out, "sam_dec_mask_tokens");

    struct ggml_tensor* obj_in = nullptr;
    if (has_obj_score) {
        obj_in = ggml_view_3d(ctx, queries, D, 1, 1,
                              queries->nb[1], queries->nb[2], 0);
        obj_in = ggml_cont(ctx, obj_in);  // [D, 1, 1]
    }

    // SAM output token = first mask token, used for object pointer
    auto* sam_token = ggml_view_2d(ctx, queries, D, 1,
                                   queries->nb[1], (s + 1) * queries->nb[1]);
    sam_token = ggml_cont(ctx, sam_token);  // [D, 1]
    ggml_set_name(sam_token, "sam_dec_sam_token");

    // Upscale: [D, H*H, 1] → ConvTranspose → high-res masks
    auto* src_img = ggml_reshape_4d(ctx, keys, D, H, H, 1);
    src_img = ggml_cont(ctx, ggml_permute(ctx, src_img, 2, 0, 1, 3));

    auto* up1 = ggml_conv_transpose_2d_p0(ctx, edgetam_conv_transpose_weight(ctx, dec.up1_w), src_img, 2);
    up1 = ggml_add(ctx, up1, ggml_reshape_4d(ctx, dec.up1_b, 1, 1, ggml_nelements(dec.up1_b), 1));

    auto* fs1 = ggml_cont(ctx, ggml_permute(ctx, feat_s1, 2, 0, 1, 3));
    auto* hs1 = ggml_conv_2d_sk_p0(ctx, dec.conv_s1_w, fs1);             // [W, H, 64, B]
    hs1 = ggml_add(ctx, hs1, ggml_reshape_4d(ctx, dec.conv_s1_b, 1, 1, 64, 1));
    ggml_set_name(hs1, "sam_dec_feat_s1_proj");

    // Python: act1(ln1(dc1(src) + feat_s1)) — add before LayerNorm
    up1 = ggml_add(ctx, up1, hs1);
    up1 = ggml_cont(ctx, ggml_permute(ctx, up1, 1, 2, 0, 3));
    up1 = edgetam_layer_norm_2d(ctx, up1, dec.up1_norm_w, dec.up1_norm_b);

    up1 = ggml_gelu_erf(ctx, up1);

    // Permute back to [W, H, C, B] for next deconv
    up1 = ggml_cont(ctx, ggml_permute(ctx, up1, 2, 0, 1, 3));  // [144, 144, 64, 1]

    // dc2: ConvTranspose2d(64, 32, k=2, s=2) → [288, 288, 32, 1]
    auto* up2 = ggml_conv_transpose_2d_p0(ctx, edgetam_conv_transpose_weight(ctx, dec.up2_w), up1, 2);
    up2 = ggml_add(ctx, up2, ggml_reshape_4d(ctx, dec.up2_b, 1, 1, ggml_nelements(dec.up2_b), 1));

    // conv_s0: 1x1 conv on feat_s0 (256→32). feat_s0 is [C, W, H, B] — permute for conv.
    auto* fs0 = ggml_cont(ctx, ggml_permute(ctx, feat_s0, 2, 0, 1, 3));  // [W, H, C, B]
    auto* hs0 = ggml_conv_2d_sk_p0(ctx, dec.conv_s0_w, fs0);             // [W, H, 32, B]
    hs0 = ggml_add(ctx, hs0, ggml_reshape_4d(ctx, dec.conv_s0_b, 1, 1, 32, 1));
    ggml_set_name(hs0, "sam_dec_feat_s0_proj");

    // Python: act2(dc2(upscaled_embedding) + feat_s0) — no LayerNorm here
    up2 = ggml_add(ctx, up2, hs0);  // both [W, H, 32, B]

    // Permute to [C, W, H, B] for subsequent operations
    up2 = ggml_cont(ctx, ggml_permute(ctx, up2, 1, 2, 0, 3));  // [32, 288, 288, 1]

    // GELU activation (exact, matching Python nn.GELU)
    up2 = ggml_gelu_erf(ctx, up2);

    // up2: [32, 288, 288, 1] — this is our upscaled_embedding
    ggml_set_name(up2, "sam_dec_upscaled");

    // ── Hypernetwork: predict masks ──────────────────────────────────────
    // For each mask token i, pass through 3-layer MLP to get [32] vector
    // Then dot product with upscaled_embedding [32, (H*4)^2] to get mask
    const int H4 = H * 4;
    auto* up_flat = ggml_reshape_3d(ctx, up2, 32, H4 * H4, 1);

    // Process each mask token through its hypernetwork MLP
    // mask_tokens_out: [D, 4, 1]
    struct ggml_tensor* mask_list[4];
    for (int m = 0; m < num_mask_tokens; ++m) {
        // Extract token m: [D, 1, 1]
        auto* tok = ggml_view_3d(ctx, mask_tokens_out, D, 1, 1,
                                 mask_tokens_out->nb[1], mask_tokens_out->nb[2],
                                 m * mask_tokens_out->nb[1]);
        tok = ggml_cont(ctx, tok);  // [D, 1, 1]

        // MLP: 3 layers, 256→256→256→32, ReLU on first two
        auto* hyper = edgetam_mlp_forward(ctx, tok,
                                       dec.hyper_w[m], dec.hyper_b[m], 3);
        // hyper: [32, 1, 1]

        // Dot product: hyper^T @ up_flat → [1, 288*288, 1]
        // Use mul_mat: up_flat^T [288*288, 32] @ hyper [32, 1] → [288*288, 1, 1]
        auto* mask = ggml_mul_mat(ctx, up_flat, hyper);  // [288*288, 1, 1]
        mask_list[m] = mask;
    }

    // Stack masks: [288*288, 4, 1]
    auto* masks = mask_list[0];
    for (int m = 1; m < num_mask_tokens; ++m) {
        masks = ggml_concat(ctx, masks, mask_list[m], 1);
    }
    ggml_set_name(masks, "sam_dec_masks");

    // ── IoU prediction ───────────────────────────────────────────────────
    // iou_token_out: [D, 1, 1]
    auto* iou_pred = edgetam_mlp_forward(ctx, iou_token_out,
                                      dec.iou_head_w, dec.iou_head_b, 3,
                                      /*sigmoid_output=*/true);
    // iou_pred: [4, 1, 1] → reshape to [4, 1]
    iou_pred = ggml_reshape_2d(ctx, iou_pred, num_mask_tokens, 1);
    ggml_set_name(iou_pred, "sam_dec_iou");

    // ── Object score ─────────────────────────────────────────────────────
    struct ggml_tensor* obj_score;
    if (has_obj_score) {
        // obj_in: [D, 1, 1] → MLP → [1, 1, 1]
        obj_score = edgetam_mlp_forward(ctx, obj_in,
                                     dec.obj_head_w, dec.obj_head_b, 3);
        obj_score = ggml_reshape_2d(ctx, obj_score, 1, 1);
    } else {
        // No obj_score prediction — return raw logit 10.0 (sigmoid ≈ 1.0, object always present)
        obj_score = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, 1);
        ggml_set_name(obj_score, "sam_dec_obj_score");
        ggml_set_input(obj_score);
        // Mark that callers must set this to 10.0f before compute
    }

    edgetam_dec_result res;
    res.masks = masks;
    res.iou_pred = iou_pred;
    res.obj_score = obj_score;
    res.sam_token = sam_token;
    res.mask_tokens = mask_tokens_out;
    return res;
}

/*****************************************************************************
** Image segmentation — PVS (visual-prompted)
*****************************************************************************/

edgetam_result edgetam_segment_pvs(edgetam_state& state,
                             const edgetam_model& model,
                             const edgetam_pvs_params& params) {
#if EDGETAM_LOG_LEVEL >= 1
    auto t_start = std::chrono::high_resolution_clock::now();
#endif
    const auto& hp = model.hparams;
    const int D = hp.sam_embed_dim;                      // 256
    const int H = edgetam_eff_feat_size(state, hp);
    const int num_mask_tokens = hp.sam_n_multimask + 1;  // 4
    const int eff_img_size = edgetam_eff_img_size(state, hp);
    edgetam_result result;

    // ── Validate ─────────────────────────────────────────────────────────
    if (!state.neck_trk[0]) {
        fprintf(stderr, "%s: image not encoded — call edgetam_encode_image first\n", __func__);
        return result;
    }
    if (params.pos_points.empty() && !params.use_box) {
        fprintf(stderr, "%s: no prompts provided (need at least one point or box)\n", __func__);
        return result;
    }

    EDGETAM_LOG(2, "%s: %zu pos points, %zu neg points, box=%s, multimask=%s\n",
             __func__, params.pos_points.size(), params.neg_points.size(),
             params.use_box ? "yes" : "no", params.multimask ? "yes" : "no");

    // ── Build computation graph ──────────────────────────────────────────
    const size_t buf_size = ggml_tensor_overhead() * 8192 + ggml_graph_overhead() * 2;
    struct ggml_init_params gparams = {
        /*.mem_size   =*/buf_size,
        /*.mem_buffer =*/nullptr,
        /*.no_alloc   =*/true,
    };
    ggml_context_ptr ctx0_ptr(ggml_init(gparams));
    auto* ctx0 = ctx0_ptr.get();
    if (!ctx0) {
        fprintf(stderr, "%s: failed to init compute context\n", __func__);
        return result;
    }

    // ── SAM prompt encoder (CPU pre-compute + input tensors) ─────────────
    auto pe_out = edgetam_build_sam_pe(ctx0, params, D, H);

    // ── Create fresh input tensors for tracker features ──────────────────
    // CRITICAL: Do NOT use state.neck_trk[*] directly in graph operations
    // (like ggml_add). They are tensors from a previous graph, and
    // ggml_build_forward_expand traces all ancestors — which would pull in
    // the ENTIRE ViT + neck recomputation (2500+ nodes, ~37 seconds).
    // Instead: create fresh input tensors and copy data from state on CPU.
    const int H0 = H * 4;  // 288
    const int H1 = H * 2;  // 144

    auto* image_feats = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, D, H, H, 1);
    ggml_set_name(image_feats, "sam_dec_image_feats");
    ggml_set_input(image_feats);

    auto* feat_s0 = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, D, H0, H0, 1);
    ggml_set_name(feat_s0, "pvs_feat_s0");
    ggml_set_input(feat_s0);

    auto* feat_s1 = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, D, H1, H1, 1);
    ggml_set_name(feat_s1, "pvs_feat_s1");
    ggml_set_input(feat_s1);

    // ── SAM mask decoder graph ───────────────────────────────────────────
    auto dec_out = edgetam_build_sam_dec_graph(ctx0, model,
                                            image_feats,
                                            pe_out.image_pe,
                                            pe_out.sparse,
                                            pe_out.dense,
                                            feat_s0,
                                            feat_s1, H);

    // Mark outputs
    ggml_set_output(dec_out.masks);
    ggml_set_output(dec_out.iou_pred);
    ggml_set_output(dec_out.obj_score);
    ggml_set_output(dec_out.sam_token);

    // ── Build and allocate graph ─────────────────────────────────────────
    struct ggml_cgraph* graph = ggml_new_graph_custom(ctx0, 32768, false);
    ggml_build_forward_expand(graph, dec_out.masks);
    ggml_build_forward_expand(graph, dec_out.iou_pred);
    ggml_build_forward_expand(graph, dec_out.obj_score);
    ggml_build_forward_expand(graph, dec_out.sam_token);

    ggml_gallocr_ptr galloc(ggml_gallocr_new(ggml_backend_get_default_buffer_type(model.backend)));
    if (!ggml_gallocr_reserve(galloc.get(), graph)) {
        fprintf(stderr, "%s: failed to reserve graph memory\n", __func__);
        return result;
    }
    if (!ggml_gallocr_alloc_graph(galloc.get(), graph)) {
        fprintf(stderr, "%s: failed to allocate graph\n", __func__);
        return result;
    }

    EDGETAM_LOG(2, "%s: graph allocated, %d nodes\n", __func__, ggml_graph_n_nodes(graph));

    // Set default obj_score when pred_obj_scores=False (older SAM2 models)
    if (!model.sam_dec.obj_score_token) {
        auto* t = ggml_graph_get_tensor(graph, "sam_dec_obj_score");
        if (t) { float v = 10.0f; ggml_backend_tensor_set(t, &v, 0, sizeof(float)); }
    }

    // ── Upload input data (using cached embeddings) ────────────────────
    // Populate PE cache on first call (reads model weights from GPU once)
    edgetam_populate_pe_cache(state, model);

    {
        const int N_pts = pe_out.n_tokens;
        const int num_pos_feats = D / 2;

        std::vector<float> all_coords;
        std::vector<int> all_labels;
        edgetam_collect_pvs_prompt_tokens(params, all_coords, all_labels);

        // Sparse embeddings — only this changes per call
        std::vector<float> sparse_data(N_pts * D, 0.0f);
        for (int p = 0; p < N_pts; ++p) {
            // Scale from original image space to model input space, then shift to pixel center
            float px = all_coords[p * 2 + 0] / (float)state.orig_width * (float)eff_img_size + 0.5f;
            float py = all_coords[p * 2 + 1] / (float)state.orig_height * (float)eff_img_size + 0.5f;
            float x_norm = px / (float)eff_img_size;
            float y_norm = py / (float)eff_img_size;
            float pe_vec[256];
            edgetam_pe_encode_coord(pe_vec, x_norm, y_norm,
                                 state.pe_gauss_cache.data(), num_pos_feats);
            int label = all_labels[p];
            if (label == -1) {
                for (int d = 0; d < D; ++d)
                    sparse_data[p * D + d] = state.not_a_point_cache[d];
            } else {
                for (int d = 0; d < D; ++d)
                    sparse_data[p * D + d] = pe_vec[d] + state.point_emb_cache[label][d];
            }
        }
        ggml_backend_tensor_set(pe_out.sparse, sparse_data.data(), 0, N_pts * D * sizeof(float));

        // Dense PE grid and no-mask embedding — use pre-computed caches
        ggml_backend_tensor_set(pe_out.image_pe, state.dense_pe_cache.data(),
                                0, D * H * H * sizeof(float));
        ggml_backend_tensor_set(pe_out.dense, state.dense_nomask_cache.data(),
                                0, D * H * H * sizeof(float));
    }

    // ── Copy tracker features from state to fresh input tensors ─────────
    // image_feats = neck_trk[2] + no_mem_embed (computed on CPU)
    {
        const int n2 = D * H * H;
        std::vector<float> trk2(n2), no_mem_data(D);
        ggml_backend_tensor_get(state.neck_trk[2], trk2.data(), 0, n2 * sizeof(float));
        ggml_backend_tensor_get(model.tensors.at("no_mem_embed"), no_mem_data.data(), 0, D * sizeof(float));
        // Add no_mem_embed (broadcast [D] to [D, H, H])
        for (int s = 0; s < H * H; ++s)
            for (int d = 0; d < D; ++d)
                trk2[d + s * D] += no_mem_data[d];
        ggml_backend_tensor_set(image_feats, trk2.data(), 0, n2 * sizeof(float));

        // feat_s0 = neck_trk[0], feat_s1 = neck_trk[1]
        const int n0 = D * H0 * H0;
        const int n1 = D * H1 * H1;
        std::vector<float> trk0(n0), trk1(n1);
        ggml_backend_tensor_get(state.neck_trk[0], trk0.data(), 0, n0 * sizeof(float));
        ggml_backend_tensor_set(feat_s0, trk0.data(), 0, n0 * sizeof(float));
        ggml_backend_tensor_get(state.neck_trk[1], trk1.data(), 0, n1 * sizeof(float));
        ggml_backend_tensor_set(feat_s1, trk1.data(), 0, n1 * sizeof(float));
    }

    // ── Compute ──────────────────────────────────────────────────────────
    {
#if EDGETAM_LOG_LEVEL >= 1
        auto t0 = std::chrono::high_resolution_clock::now();
#endif
        if (!edgetam_graph_compute(model.backend, graph, state.n_threads)) {
            return result;
        }
#if EDGETAM_LOG_LEVEL >= 1
        auto t1 = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        EDGETAM_LOG(1, "%s: graph computed in %.1f ms (%d threads)\n",
                 __func__, ms, state.n_threads);
#endif
    }

    // ── Read outputs ─────────────────────────────────────────────────────
    // masks: [H*4×H*4, 4, 1]
    const int mask_hw = H * 4;
    std::vector<float> masks_data(mask_hw * mask_hw * num_mask_tokens);
    ggml_backend_tensor_get(dec_out.masks, masks_data.data(), 0, masks_data.size() * sizeof(float));

    // IoU predictions: [4, 1]
    std::vector<float> iou_data(num_mask_tokens);
    ggml_backend_tensor_get(dec_out.iou_pred, iou_data.data(), 0, num_mask_tokens * sizeof(float));

    // Object score: [1, 1]
    float obj_logit = 0.0f;
    ggml_backend_tensor_get(dec_out.obj_score, &obj_logit, 0, sizeof(float));
    float obj_score = 1.0f / (1.0f + expf(-obj_logit));

    // SAM output token: [D, 1] — needed for object pointer extraction in tracking
    std::vector<float> sam_token_data(D);
    ggml_backend_tensor_get(dec_out.sam_token, sam_token_data.data(), 0, D * sizeof(float));

    EDGETAM_LOG(2, "%s: obj_score=%.4f (logit=%.4f), iou=[%.3f, %.3f, %.3f, %.3f]\n",
             __func__, obj_score, obj_logit,
             iou_data[0], iou_data[1], iou_data[2], iou_data[3]);

    // ── Select masks based on multimask mode ─────────────────────────────
    // Python: if multimask_output → masks[:, 1:, :, :], iou_pred[:, 1:]
    //         else                → masks[:, 0:1, :, :], iou_pred[:, 0:1]
    int start_idx, end_idx;
    if (params.multimask) {
        start_idx = 1;
        end_idx = num_mask_tokens;
    } else {
        start_idx = 0;
        end_idx = 1;
    }

    for (int m = start_idx; m < end_idx; ++m) {
        edgetam_detection det;
        det.sam_token = sam_token_data;

        // Resize mask from 288×288 to original image size
        const float* mask_ptr = masks_data.data() + m * mask_hw * mask_hw;
        auto mask_resized = edgetam_bilinear_interpolate(mask_ptr, mask_hw, mask_hw,
                                                      state.orig_width, state.orig_height);

        // Binarize at threshold 0.0 (sigmoid(logit) > 0.5 ↔ logit > 0.0)
        det.mask.width = state.orig_width;
        det.mask.height = state.orig_height;
        det.mask.data.resize(state.orig_width * state.orig_height);
        for (int i = 0; i < (int)mask_resized.size(); ++i) {
            det.mask.data[i] = (mask_resized[i] > 0.0f) ? 255 : 0;
        }

        det.mask.iou_score = iou_data[m];
        det.mask.obj_score = obj_score;
        det.mask.instance_id = m;
        det.score = iou_data[m];
        det.iou_score = iou_data[m];
        det.instance_id = m;

        // Compute bounding box from mask
        int min_x = state.orig_width, min_y = state.orig_height;
        int max_x = 0, max_y = 0;
        for (int y = 0; y < state.orig_height; ++y) {
            for (int x = 0; x < state.orig_width; ++x) {
                if (det.mask.data[y * state.orig_width + x] > 0) {
                    min_x = std::min(min_x, x);
                    min_y = std::min(min_y, y);
                    max_x = std::max(max_x, x);
                    max_y = std::max(max_y, y);
                }
            }
        }
        det.box = {(float)min_x, (float)min_y, (float)max_x, (float)max_y};

        result.detections.push_back(std::move(det));
    }

    EDGETAM_LOG(2, "%s: %zu masks returned\n", __func__, result.detections.size());

#if EDGETAM_LOG_LEVEL >= 1
    auto t_end = std::chrono::high_resolution_clock::now();
    double total_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    EDGETAM_LOG(1, "%s: completed in %.1f ms\n", __func__, total_ms);
#endif

    return result;
}

/*****************************************************************************
** Video tracking
*****************************************************************************/

struct edgetam_prop_output {
    std::vector<float> mask_logits;
    std::vector<float> iou_scores;
    float obj_score;
    std::vector<float> sam_token;
    int n_masks, mask_h, mask_w;
};

// Lazily compute and cache PE/RoPE data that is identical across all propagation calls.
static void edgetam_ensure_tracker_pe_caches(edgetam_tracker& tracker, const edgetam_hparams& hp,
                                          int eff_feat_size = 0) {
    const int H = (eff_feat_size > 0) ? eff_feat_size : hp.feat_size();
    if (tracker.pe_caches_valid) return;

    const int D = hp.neck_dim;       // 256
    const int MD = hp.mem_out_dim;   // 64
    const int N = H * H;
    const int half_d = D / 2;        // 128

    tracker.cached_sinpe_256 = edgetam_sinusoidal_pe_2d(H, H, D);
    tracker.cached_sinpe_64  = edgetam_sinusoidal_pe_2d(H, H, MD);

    // Compute axial CIS and reorder to [2, half_d, N] layout
    std::vector<float> rope_raw(N * D);
    edgetam_compute_axial_cis(rope_raw.data(), D, H, H, 10000.0f, 1.0f);
    tracker.cached_axial_cis_reord.resize(2 * half_d * N);
    for (int n = 0; n < N; ++n)
        for (int i = 0; i < half_d; ++i) {
            tracker.cached_axial_cis_reord[0 + i * 2 + n * D] = rope_raw[n * D + i * 2 + 0];
            tracker.cached_axial_cis_reord[1 + i * 2 + n * D] = rope_raw[n * D + i * 2 + 1];
        }

    // EdgeTAM: compute 16x16 RoPE for cross-attention K (perceiver 2D latents)
    if (hp.has_perceiver) {
        const int K16 = 16;  // perceiver 2D grid size
        const int NK = K16 * K16;  // 256 tokens
        std::vector<float> rope_k16_raw(NK * D);
        edgetam_compute_axial_cis(rope_k16_raw.data(), D, K16, K16, 10000.0f, 1.0f);
        tracker.cached_axial_cis_k16_reord.resize(2 * half_d * NK);
        for (int n = 0; n < NK; ++n)
            for (int i = 0; i < half_d; ++i) {
                tracker.cached_axial_cis_k16_reord[0 + i * 2 + n * D] = rope_k16_raw[n * D + i * 2 + 0];
                tracker.cached_axial_cis_k16_reord[1 + i * 2 + n * D] = rope_k16_raw[n * D + i * 2 + 1];
            }
        EDGETAM_LOG(2, "%s: EdgeTAM K16 RoPE cache: %zu floats\n", __func__,
                 tracker.cached_axial_cis_k16_reord.size());
    }

    tracker.pe_caches_valid = true;
    EDGETAM_LOG(2, "%s: tracker PE caches populated (%.1f KB)\n", __func__,
             (tracker.cached_sinpe_256.size() + tracker.cached_sinpe_64.size() +
              tracker.cached_axial_cis_reord.size()) * sizeof(float) / 1024.0f);
}

static edgetam_prop_output edgetam_propagate_single(
    edgetam_tracker& tracker, edgetam_state& state, const edgetam_model& model,
    const edgetam_masklet& masklet,
    const std::vector<edgetam_memory_slot>& mem_bank,
    const std::vector<std::pair<int, struct ggml_tensor*>>& ptr_bank) {
    edgetam_prop_output output = {};
    const auto& hp = model.hparams;
    const int D = hp.neck_dim, MD = hp.mem_out_dim;
    const int H = edgetam_eff_feat_size(state, hp);
    const int N = H * H;

    auto sel = edgetam_select_memory_frames(mem_bank, hp.num_maskmem);
    if (sel.empty()) return output;

    // ── Build prompt and prompt_pos via edgetam_build_prompt_and_pos ─────────
    // EdgeTAM with perceiver: each slot has 512 tokens (not H*H).
    // Standard SAM2/SAM3: each slot has H*H tokens.
    const bool use_perceiver = hp.has_perceiver != 0;
    const int N_per_slot = use_perceiver ? (hp.perceiver_n_latents_1d + hp.perceiver_n_latents_2d) : N;

    int n_sel = (int)sel.size();
    std::vector<std::vector<float>> slot_feats(n_sel), slot_pes(n_sel);
    std::vector<int> spatial_tpos(n_sel, 1);  // default t_pos=1 for non-cond
    for (int s = 0; s < n_sel; ++s) {
        slot_feats[s].resize(MD * N_per_slot);
        ggml_backend_tensor_get(mem_bank[sel[s]].spatial_feats,
                                slot_feats[s].data(), 0, MD * N_per_slot * sizeof(float));
        slot_pes[s].resize(MD * N_per_slot);
        if (mem_bank[sel[s]].spatial_pe) {
            ggml_backend_tensor_get(mem_bank[sel[s]].spatial_pe,
                                    slot_pes[s].data(), 0, MD * N_per_slot * sizeof(float));
        } else {
            edgetam_ensure_tracker_pe_caches(tracker, hp, H);
            if (use_perceiver) {
                // For perceiver: zeros for 1D tokens, sinusoidal for 2D tokens
                const int N_1d = hp.perceiver_n_latents_1d;
                const int N_2d = hp.perceiver_n_latents_2d;
                memset(slot_pes[s].data(), 0, MD * N_1d * sizeof(float));
                auto pe_2d = edgetam_sinusoidal_pe_2d(16, 16, MD);
                memcpy(slot_pes[s].data() + MD * N_1d, pe_2d.data(), MD * N_2d * sizeof(float));
            } else {
                slot_pes[s] = tracker.cached_sinpe_64;
            }
        }
        spatial_tpos[s] = mem_bank[sel[s]].is_cond_frame ? 0 : (n_sel - s);
    }

    int P = std::min((int)ptr_bank.size(), hp.max_obj_ptrs);
    std::vector<std::vector<float>> obj_ptrs(P);
    std::vector<int> ptr_tpos(P);
    int cur_frame = tracker.frame_index;
    for (int p = 0; p < P; ++p) {
        obj_ptrs[p].resize(D);
        ggml_backend_tensor_get(ptr_bank[p].second, obj_ptrs[p].data(), 0, D * sizeof(float));
        // Use actual frame distance (matches Python: abs(frame_idx - t))
        ptr_tpos[p] = std::abs(cur_frame - ptr_bank[p].first);
        if (ptr_tpos[p] < 1) ptr_tpos[p] = 1;  // minimum distance of 1
    }

    auto pd = edgetam_build_prompt_and_pos(model, slot_feats, slot_pes, spatial_tpos, obj_ptrs, ptr_tpos, H);

    // ── RoPE frequencies (cached) ──────────────────────────────────────
    edgetam_ensure_tracker_pe_caches(tracker, hp, H);
    const int half_d = D / 2;  // 128
    const auto& rope_q_reord = tracker.cached_axial_cis_reord;
    // For cross-attn K: build rope_k_data for all M_spatial tokens
    std::vector<float> rope_k_data;
    if (pd.M_spatial > 0) {
        rope_k_data.resize(2 * half_d * pd.M_spatial);
        if (use_perceiver) {
            // EdgeTAM perceiver: each frame has N_per_slot=512 tokens.
            // First 256 (1D latents): identity RoPE (cos=1, sin=0).
            // Last 256 (2D latents): 16x16 RoPE from cached_axial_cis_k16_reord.
            const int N_1d = hp.perceiver_n_latents_1d;   // 256
            const int N_2d = hp.perceiver_n_latents_2d;   // 256
            const auto& rope_k16 = tracker.cached_axial_cis_k16_reord;  // [2, 128, 256]
            for (int s = 0; s < n_sel; ++s) {
                float* dst = rope_k_data.data() + s * D * N_per_slot;
                // 1D tokens: identity RoPE (cos=1, sin=0) in [2, half_d, N_1d] layout
                // Layout: for token n, dim i: cos at [0 + i*2 + n*D], sin at [1 + i*2 + n*D]
                for (int n = 0; n < N_1d; ++n)
                    for (int i = 0; i < half_d; ++i) {
                        dst[0 + i * 2 + n * D] = 1.0f;  // cos = 1
                        dst[1 + i * 2 + n * D] = 0.0f;  // sin = 0
                    }
                // 2D tokens: copy 16x16 RoPE
                float* dst_2d = dst + D * N_1d;
                memcpy(dst_2d, rope_k16.data(), D * N_2d * sizeof(float));
            }
        } else {
            // Standard: repeat HxH axial CIS for each memory frame
            for (int s = 0; s < pd.M_spatial / N; ++s)
                memcpy(rope_k_data.data() + s * D * N, rope_q_reord.data(), D * N * sizeof(float));
        }
    }

    // ── Build graph ─────────────────────────────────────────────────────
    const size_t buf_size = ggml_tensor_overhead() * 32768 + ggml_graph_overhead() * 2;
    struct ggml_init_params gparams = {buf_size, nullptr, true};
    ggml_context_ptr ctx0_ptr(ggml_init(gparams));
    auto* ctx0 = ctx0_ptr.get();
    if (!ctx0) return output;

    // CRITICAL: create fresh input tensors for state features.
    // Using state.neck_trk[*] directly as ggml_reshape operands pulls in
    // the entire ViT+neck recomputation from the image encoder graph.
    auto* curr = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, D, N, 1);
    ggml_set_name(curr, "prop_curr");
    ggml_set_input(curr);

    // src_pos (sinusoidal PE 256-dim for 72×72)
    auto* src_pos_t = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, D, N, 1);
    ggml_set_name(src_pos_t, "src_pos");
    ggml_set_input(src_pos_t);

    // Prompt and prompt_pos
    auto* prompt_t = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, MD, pd.M_total, 1);
    ggml_set_name(prompt_t, "prompt");
    ggml_set_input(prompt_t);
    auto* prompt_pos_t = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, MD, pd.M_total, 1);
    ggml_set_name(prompt_pos_t, "prompt_pos");
    ggml_set_input(prompt_pos_t);

    // RoPE frequencies
    auto* rope_q_t = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, 2, half_d, N);
    ggml_set_name(rope_q_t, "rope_q");
    ggml_set_input(rope_q_t);
    struct ggml_tensor* rope_k_t = nullptr;
    if (pd.M_spatial > 0) {
        rope_k_t = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, 2, half_d, pd.M_spatial);
        ggml_set_name(rope_k_t, "rope_k");
        ggml_set_input(rope_k_t);
    }

    auto* conditioned = edgetam_build_mem_attn_graph(ctx0, model, curr, src_pos_t,
                                                  prompt_t, prompt_pos_t,
                                                  rope_q_t, rope_k_t,
                                                  pd.num_obj_ptr_tokens);
    auto* cond_spatial = ggml_reshape_4d(ctx0, conditioned, D, H, H, 1);

    // Bug 3 fix: single not_a_point_embed token instead of empty sparse
    auto* sparse_in = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, D, 1, 1);
    ggml_set_name(sparse_in, "prop_sparse");
    ggml_set_input(sparse_in);

    auto* image_pe = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, D, H, H, 1);
    ggml_set_name(image_pe, "prop_pe");
    ggml_set_input(image_pe);
    auto* dense_emb = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, D, H, H, 1);
    ggml_set_name(dense_emb, "prop_dense");
    ggml_set_input(dense_emb);

    const int H0 = H * 4, H1 = H * 2;
    auto* trk_s0 = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, D, H0, H0, 1);
    ggml_set_name(trk_s0, "prop_trk_s0");
    ggml_set_input(trk_s0);
    auto* trk_s1 = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, D, H1, H1, 1);
    ggml_set_name(trk_s1, "prop_trk_s1");
    ggml_set_input(trk_s1);

    auto dec = edgetam_build_sam_dec_graph(ctx0, model, cond_spatial, image_pe,
                                        sparse_in, dense_emb,
                                        trk_s0, trk_s1, H);
    ggml_set_output(dec.masks);
    ggml_set_output(dec.iou_pred);
    ggml_set_output(dec.obj_score);
    ggml_set_output(dec.sam_token);
    if (dec.mask_tokens) ggml_set_output(dec.mask_tokens);

    auto* graph = ggml_new_graph_custom(ctx0, 32768, false);
    ggml_build_forward_expand(graph, dec.masks);
    ggml_build_forward_expand(graph, dec.iou_pred);
    ggml_build_forward_expand(graph, dec.obj_score);
    ggml_build_forward_expand(graph, dec.sam_token);
    if (dec.mask_tokens) ggml_build_forward_expand(graph, dec.mask_tokens);

    ggml_gallocr_ptr galloc(ggml_gallocr_new(ggml_backend_get_default_buffer_type(model.backend)));
    if (!ggml_gallocr_reserve(galloc.get(), graph) || !ggml_gallocr_alloc_graph(galloc.get(), graph)) {
        return output;
    }

    // Upload prompt data
    ggml_backend_tensor_set(prompt_t, pd.prompt.data(), 0, pd.prompt.size() * sizeof(float));
    ggml_backend_tensor_set(prompt_pos_t, pd.prompt_pos.data(), 0, pd.prompt_pos.size() * sizeof(float));
    ggml_backend_tensor_set(rope_q_t, rope_q_reord.data(), 0, rope_q_reord.size() * sizeof(float));
    if (rope_k_t && !rope_k_data.empty())
        ggml_backend_tensor_set(rope_k_t, rope_k_data.data(), 0, rope_k_data.size() * sizeof(float));

    // Set default obj_score when pred_obj_scores=False (older SAM2 models)
    if (!model.sam_dec.obj_score_token) {
        auto* t = ggml_graph_get_tensor(graph, "sam_dec_obj_score");
        if (t) { float v = 10.0f; ggml_backend_tensor_set(t, &v, 0, sizeof(float)); }
    }

    // Upload src_pos (sinusoidal PE 256-dim)
    ggml_backend_tensor_set(src_pos_t, tracker.cached_sinpe_256.data(), 0,
                            tracker.cached_sinpe_256.size() * sizeof(float));

    // Upload not_a_point_embed, image_pe, dense_emb from state PE cache
    edgetam_populate_pe_cache(state, model);
    ggml_backend_tensor_set(sparse_in, state.not_a_point_cache, 0, D * sizeof(float));
    ggml_backend_tensor_set(image_pe, state.dense_pe_cache.data(), 0,
                            state.dense_pe_cache.size() * sizeof(float));
    ggml_backend_tensor_set(dense_emb, state.dense_nomask_cache.data(), 0,
                            state.dense_nomask_cache.size() * sizeof(float));

    // Copy tracker features from state to fresh input tensors
    {
        std::vector<float> c2(D * N);
        ggml_backend_tensor_get(state.neck_trk[2], c2.data(), 0, D * N * sizeof(float));
        ggml_backend_tensor_set(curr, c2.data(), 0, D * N * sizeof(float));

        std::vector<float> s0(D * H0 * H0);
        ggml_backend_tensor_get(state.neck_trk[0], s0.data(), 0, D * H0 * H0 * sizeof(float));
        ggml_backend_tensor_set(trk_s0, s0.data(), 0, D * H0 * H0 * sizeof(float));

        std::vector<float> s1(D * H1 * H1);
        ggml_backend_tensor_get(state.neck_trk[1], s1.data(), 0, D * H1 * H1 * sizeof(float));
        ggml_backend_tensor_set(trk_s1, s1.data(), 0, D * H1 * H1 * sizeof(float));
    }

    if (!edgetam_graph_compute(model.backend, graph, 4)) {
        return output;
    }

    const int mhw = H * 4;
    const int num_mask_tokens = hp.sam_n_multimask + 1;  // 4

    // SAM2/EdgeTAM with multimask_output_in_sam: read all masks, select best by IoU.
    // SAM3 / SAM2 without multimask: use first mask only.
    bool use_multimask = (hp.is_sam2() || hp.is_edgetam()) && hp.multimask_output_in_sam;

    if (use_multimask) {
        // Read all 4 IoU predictions
        std::vector<float> all_ious(num_mask_tokens);
        ggml_backend_tensor_get(dec.iou_pred, all_ious.data(), 0, num_mask_tokens * sizeof(float));

        // Multimask uses mask tokens 1-3 (skip token 0 which is the single-mask output)
        int best_idx = 1;
        float best_iou = all_ious[1];
        for (int m = 2; m < num_mask_tokens; ++m) {
            if (all_ious[m] > best_iou) { best_iou = all_ious[m]; best_idx = m; }
        }

        output.n_masks = 1;
        output.mask_h = mhw;
        output.mask_w = mhw;
        output.mask_logits.resize(mhw * mhw);
        // Read best mask (offset by best_idx * mhw * mhw)
        ggml_backend_tensor_get(dec.masks, output.mask_logits.data(),
                                best_idx * mhw * mhw * sizeof(float), mhw * mhw * sizeof(float));
        output.iou_scores.resize(1);
        output.iou_scores[0] = best_iou;
        ggml_backend_tensor_get(dec.obj_score, &output.obj_score, 0, sizeof(float));

        // Object pointer token: use best multimask token if use_multimask_token_for_obj_ptr
        output.sam_token.resize(D);
        if (hp.use_multimask_token_for_obj_ptr && dec.mask_tokens) {
            ggml_backend_tensor_get(dec.mask_tokens, output.sam_token.data(),
                                    best_idx * D * sizeof(float), D * sizeof(float));
        } else {
            ggml_backend_tensor_get(dec.sam_token, output.sam_token.data(), 0, D * sizeof(float));
        }
    } else {
        output.n_masks = 1;
        output.mask_h = mhw;
        output.mask_w = mhw;
        output.mask_logits.resize(mhw * mhw);
        ggml_backend_tensor_get(dec.masks, output.mask_logits.data(), 0, mhw * mhw * sizeof(float));
        output.iou_scores.resize(1);
        ggml_backend_tensor_get(dec.iou_pred, output.iou_scores.data(), 0, sizeof(float));
        ggml_backend_tensor_get(dec.obj_score, &output.obj_score, 0, sizeof(float));
        output.sam_token.resize(D);
        ggml_backend_tensor_get(dec.sam_token, output.sam_token.data(), 0, D * sizeof(float));
    }

    return output;
}

static std::vector<std::pair<int, int>> edgetam_match_detections(
    const std::vector<edgetam_masklet>& masklets, const std::vector<edgetam_detection>& dets,
    const std::vector<edgetam_mask>& prop_masks, float iou_threshold) {
    std::vector<std::pair<int, int>> matches;
    if (masklets.empty() || dets.empty()) return matches;
    int n_m = (int)masklets.size(), n_d = (int)dets.size();
    std::vector<bool> dm(n_d, false);
    for (int i = 0; i < n_m; ++i) {
        if (i >= (int)prop_masks.size() || prop_masks[i].data.empty()) continue;
        int bj = -1;
        float bi = iou_threshold;
        for (int j = 0; j < n_d; ++j) {
            if (dm[j] || dets[j].mask.data.empty()) continue;
            int w = prop_masks[i].width, h = prop_masks[i].height;
            if (w != dets[j].mask.width || h != dets[j].mask.height) continue;
            float iou = edgetam_mask_iou(prop_masks[i].data.data(), dets[j].mask.data.data(), w * h);
            if (iou > bi) {
                bi = iou;
                bj = j;
            }
        }
        if (bj >= 0) {
            matches.push_back({i, bj});
            dm[bj] = true;
        }
    }
    return matches;
}

static void edgetam_update_tracker(edgetam_tracker& tracker, int frame_idx) {
    constexpr int hotstart_delay = 15;
    for (auto it = tracker.pending.begin(); it != tracker.pending.end();) {
        int age = frame_idx - it->first_frame;
        if (age >= hotstart_delay && it->mds_sum > 0) {
            it->confirmed = true;
            tracker.masklets.push_back(std::move(*it));
            it = tracker.pending.erase(it);
        } else if (age >= hotstart_delay) {
            it = tracker.pending.erase(it);
        } else
            ++it;
    }
    for (auto it = tracker.masklets.begin(); it != tracker.masklets.end();) {
        if (frame_idx - it->last_seen > tracker.params.max_keep_alive) {
            tracker.mem_banks.erase(it->instance_id);
            tracker.ptr_banks.erase(it->instance_id);
            it = tracker.masklets.erase(it);
        } else
            ++it;
    }
}

static bool edgetam_encode_memory(
    edgetam_tracker& tracker, edgetam_state& state, const edgetam_model& model,
    int inst_id, const float* mask_logits, int mask_h, int mask_w,
    int frame_idx, bool is_cond, float obj_score) {
    const auto& hp = model.hparams;
    const int D = hp.neck_dim, MD = hp.mem_out_dim;
    const int H = edgetam_eff_feat_size(state, hp);
    const int HIGH_RES = edgetam_eff_img_size(state, hp);
    const int INTERPOL = H * 16;

    // Mask preprocessing: mask_logits → HIGH_RES → sigmoid → scale/bias → INTERPOL
    auto m_hires = edgetam_bilinear_interpolate(mask_logits, mask_w, mask_h, HIGH_RES, HIGH_RES);
    const float sig_scale = hp.sigmoid_scale(), sig_bias = hp.sigmoid_bias();
    for (auto& v : m_hires) { float s = 1.0f / (1.0f + expf(-v)); v = s * sig_scale + sig_bias; }
    auto m_interp = edgetam_bilinear_interpolate(m_hires.data(), HIGH_RES, HIGH_RES, INTERPOL, INTERPOL);

    const size_t bs = ggml_tensor_overhead() * 16384 + ggml_graph_overhead();
    struct ggml_init_params gp = {bs, nullptr, true};
    ggml_context_ptr ctx0_ptr(ggml_init(gp));
    auto* ctx0 = ctx0_ptr.get();
    if (!ctx0) return false;

    auto* mask_in = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, INTERPOL, INTERPOL, 1, 1);
    ggml_set_name(mask_in, "mem_mask");
    ggml_set_input(mask_in);

    // Learned mask downsampler: 4 stages conv+LN+GELU + final 1×1
    // Conv output is in ggml "conv" layout. permute(1,2,0,3) converts to "internal" layout
    // where ne[0]=channel for LN2d. permute(2,0,1,3) converts back to "conv" layout.
    auto* ds = mask_in;
    for (int s = 0; s < 4; ++s) {
        int out_ch = (int)model.mem_enc.ds_conv_w[s]->ne[3];
        ds = ggml_conv_2d(ctx0, model.mem_enc.ds_conv_w[s], ds, 2, 2, 1, 1, 1, 1);
        ds = ggml_add(ctx0, ds, ggml_reshape_4d(ctx0, model.mem_enc.ds_conv_b[s], 1, 1, out_ch, 1));
        ds = ggml_cont(ctx0, ggml_permute(ctx0, ds, 1, 2, 0, 3));  // conv→internal (ne[0]=channel)
        ds = edgetam_layer_norm_2d(ctx0, ds, model.mem_enc.ds_norm_w[s], model.mem_enc.ds_norm_b[s]);
        ds = ggml_gelu(ctx0, ds);
        ds = ggml_cont(ctx0, ggml_permute(ctx0, ds, 2, 0, 1, 3));  // internal→conv
    }
    ds = ggml_conv_2d(ctx0, model.mem_enc.ds_conv_w[4], ds, 1, 1, 0, 0, 1, 1);
    ds = ggml_add(ctx0, ds, ggml_reshape_4d(ctx0, model.mem_enc.ds_conv_b[4], 1, 1, D, 1));
    ds = ggml_cont(ctx0, ggml_permute(ctx0, ds, 1, 2, 0, 3));  // conv→internal [D, ...]

    // Pixel projection — use fresh input tensor to avoid pulling in the
    // entire ViT+neck recomputation from state.neck_trk[2]'s dependency tree
    auto* pix_in_raw = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, D, H, H, 1);
    ggml_set_name(pix_in_raw, "mem_pix_feat");
    ggml_set_input(pix_in_raw);
    auto* pix_in = ggml_cont(ctx0, ggml_permute(ctx0, pix_in_raw, 2, 0, 1, 3));
    auto* pix = ggml_conv_2d(ctx0, model.mem_enc.pix_proj_w, pix_in, 1, 1, 0, 0, 1, 1);
    pix = ggml_add(ctx0, pix, ggml_reshape_4d(ctx0, model.mem_enc.pix_proj_b, 1, 1, D, 1));
    pix = ggml_cont(ctx0, ggml_permute(ctx0, pix, 1, 2, 0, 3));

    // Fusion: ADD (not multiply)
    auto* fused = ggml_add(ctx0, pix, ds);
    for (int i = 0; i < 2; ++i)
        fused = edgetam_cxblock_forward(ctx0, fused,
                                     model.mem_enc.fuser_dw_w[i], model.mem_enc.fuser_dw_b[i],
                                     model.mem_enc.fuser_norm_w[i], model.mem_enc.fuser_norm_b[i],
                                     model.mem_enc.fuser_fc1_w[i], model.mem_enc.fuser_fc1_b[i],
                                     model.mem_enc.fuser_fc2_w[i], model.mem_enc.fuser_fc2_b[i],
                                     model.mem_enc.fuser_gamma[i]);
    auto* fused_out = ggml_cont(ctx0, ggml_permute(ctx0, fused, 2, 0, 1, 3));
    auto* mo = ggml_conv_2d(ctx0, model.mem_enc.out_proj_w, fused_out, 1, 1, 0, 0, 1, 1);
    mo = ggml_add(ctx0, mo, ggml_reshape_4d(ctx0, model.mem_enc.out_proj_b, 1, 1, MD, 1));
    mo = ggml_cont(ctx0, ggml_permute(ctx0, mo, 1, 2, 0, 3));
    ggml_set_name(mo, "mem_out");
    ggml_set_output(mo);

    auto* g = ggml_new_graph_custom(ctx0, 16384, false);
    ggml_build_forward_expand(g, mo);
    ggml_gallocr_ptr ga(ggml_gallocr_new(ggml_backend_get_default_buffer_type(model.backend)));
    if (!ggml_gallocr_reserve(ga.get(), g) || !ggml_gallocr_alloc_graph(ga.get(), g)) {
        return false;
    }
    ggml_backend_tensor_set(mask_in, m_interp.data(), 0, m_interp.size() * sizeof(float));
    // Copy pixel features from state tensor to fresh input
    {
        std::vector<float> pix_data(D * H * H);
        ggml_backend_tensor_get(state.neck_trk[2], pix_data.data(), 0, D * H * H * sizeof(float));
        ggml_backend_tensor_set(pix_in_raw, pix_data.data(), 0, D * H * H * sizeof(float));
    }
    if (!edgetam_graph_compute(model.backend, g, 4)) {
        return false;
    }

    std::vector<float> md(MD * H * H);
    ggml_backend_tensor_get(mo, md.data(), 0, md.size() * sizeof(float));

    // Apply no_obj_embed_spatial if occluded (SAM2.1 only — EdgeTAM does not have this)
    if (obj_score <= 0.0f && model.no_obj_embed_spatial) {
        std::vector<float> no_obj_emb(MD);
        edgetam_read_f32(model.no_obj_embed_spatial, no_obj_emb.data(), MD);
        for (int i = 0; i < MD * H * H; ++i)
            md[i] += no_obj_emb[i % MD];
    }

    if (!tracker.ctx) {
        struct ggml_init_params tp = {ggml_tensor_overhead() * 4096, nullptr, true};
        tracker.ctx = ggml_init(tp);
    }

    // ── EdgeTAM perceiver: compress memory features before storage ───────
    if (hp.has_perceiver) {
        // Compute sinusoidal PE for memory features (needed as perceiver input)
        edgetam_ensure_tracker_pe_caches(tracker, hp, H);
        const auto& mem_pos = tracker.cached_sinpe_64;

        std::vector<float> perc_latents, perc_pos;
        if (!edgetam_perceiver_forward(model, md, mem_pos, H, H,
                                        perc_latents, perc_pos)) {
            fprintf(stderr, "%s: perceiver forward failed\n", __func__);
            return false;
        }

        // Store perceiver output: [MD=64, N_perc] (N_1d + N_2d latents)
        const int N_perc = hp.perceiver_n_latents_1d + hp.perceiver_n_latents_2d;
        auto* st = ggml_new_tensor_2d(tracker.ctx, GGML_TYPE_F32, MD, N_perc);
        auto* sb = ggml_backend_alloc_buffer(model.backend, MD * N_perc * sizeof(float));
        struct ggml_tallocr ta_perc = ggml_tallocr_new(sb);
        ggml_tallocr_alloc(&ta_perc, st);
        tracker.owned_buffers.push_back(sb);
        ggml_backend_tensor_set(st, perc_latents.data(), 0, MD * N_perc * sizeof(float));

        // Store perceiver PE: [MD=64, 512] (first 256 zeros, last 256 sinusoidal)
        auto* spe = ggml_new_tensor_2d(tracker.ctx, GGML_TYPE_F32, MD, N_perc);
        auto* speb = ggml_backend_alloc_buffer(model.backend, MD * N_perc * sizeof(float));
        struct ggml_tallocr ta_perc2 = ggml_tallocr_new(speb);
        ggml_tallocr_alloc(&ta_perc2, spe);
        tracker.owned_buffers.push_back(speb);
        ggml_backend_tensor_set(spe, perc_pos.data(), 0, MD * N_perc * sizeof(float));

        edgetam_memory_slot slot;
        slot.spatial_feats = st;
        slot.spatial_pe = spe;
        slot.frame_index = frame_idx;
        slot.is_cond_frame = is_cond;
        auto& bk = tracker.mem_banks[inst_id];
        bk.push_back(slot);
        while ((int)bk.size() > hp.num_maskmem) {
            bool removed = false;
            for (auto it = bk.begin(); it != bk.end(); ++it)
                if (!it->is_cond_frame) {
                    bk.erase(it);
                    removed = true;
                    break;
                }
            if (!removed) bk.erase(bk.begin() + 1);
        }
        return true;
    }

    // ── Standard path (SAM2/SAM3): store raw [MD, H, H] features ────────
    // Store spatial features
    auto* st = ggml_new_tensor_4d(tracker.ctx, GGML_TYPE_F32, MD, H, H, 1);
    auto* sb = ggml_backend_alloc_buffer(model.backend, MD * H * H * sizeof(float));
    struct ggml_tallocr ta = ggml_tallocr_new(sb);
    ggml_tallocr_alloc(&ta, st);
    tracker.owned_buffers.push_back(sb);
    ggml_backend_tensor_set(st, md.data(), 0, md.size() * sizeof(float));

    // Compute and store sinusoidal spatial PE
    edgetam_ensure_tracker_pe_caches(tracker, hp, H);
    const auto& pe_data = tracker.cached_sinpe_64;
    auto* spe = ggml_new_tensor_4d(tracker.ctx, GGML_TYPE_F32, MD, H, H, 1);
    auto* speb = ggml_backend_alloc_buffer(model.backend, MD * H * H * sizeof(float));
    struct ggml_tallocr ta2 = ggml_tallocr_new(speb);
    ggml_tallocr_alloc(&ta2, spe);
    tracker.owned_buffers.push_back(speb);
    ggml_backend_tensor_set(spe, pe_data.data(), 0, pe_data.size() * sizeof(float));

    edgetam_memory_slot slot;
    slot.spatial_feats = st;
    slot.spatial_pe = spe;
    slot.frame_index = frame_idx;
    slot.is_cond_frame = is_cond;
    auto& bk = tracker.mem_banks[inst_id];
    bk.push_back(slot);
    while ((int)bk.size() > hp.num_maskmem) {
        bool removed = false;
        for (auto it = bk.begin(); it != bk.end(); ++it)
            if (!it->is_cond_frame) {
                bk.erase(it);
                removed = true;
                break;
            }
        if (!removed) bk.erase(bk.begin() + 1);
    }
    return true;
}

static void edgetam_store_obj_ptr(
    edgetam_tracker& tracker, const edgetam_model& model,
    int inst_id, const float* pd, int frame_idx) {
    const int D = model.hparams.neck_dim;
    if (!tracker.ctx) {
        struct ggml_init_params tp = {ggml_tensor_overhead() * 4096, nullptr, true};
        tracker.ctx = ggml_init(tp);
    }
    auto* pt = ggml_new_tensor_2d(tracker.ctx, GGML_TYPE_F32, D, 1);
    auto* pb = ggml_backend_alloc_buffer(model.backend, D * sizeof(float));
    struct ggml_tallocr ta = ggml_tallocr_new(pb);
    ggml_tallocr_alloc(&ta, pt);
    tracker.owned_buffers.push_back(pb);
    ggml_backend_tensor_set(pt, pd, 0, D * sizeof(float));
    auto& bk = tracker.ptr_banks[inst_id];
    bk.push_back({frame_idx, pt});
    while ((int)bk.size() > model.hparams.max_obj_ptrs) bk.erase(bk.begin());
}

// Encode a propagated mask into the masklet's memory bank and store its object pointer.
static void edgetam_store_propagated_memory(edgetam_tracker& tracker, edgetam_state& state,
                                         const edgetam_model& model, int id,
                                         const edgetam_prop_output& p, int fi) {
    edgetam_encode_memory(tracker, state, model, id,
                       p.mask_logits.data(), p.mask_h, p.mask_w, fi, false, p.obj_score);
    std::vector<float> op(model.hparams.neck_dim);
    edgetam_extract_obj_ptr_cpu(model, p.sam_token.data(), p.obj_score, op.data());
    edgetam_store_obj_ptr(tracker, model, id, op.data(), fi);
}

// Propagate each masklet that has memory to frame `fi`: update its score,
// last_seen and MDS counter, and put its mask (binarized at original resolution)
// in `pm`. With `po`, the raw outputs are kept for edgetam_commit_active_masklets;
// with nullptr (pending masklets), they are encoded into memory right away.
static void edgetam_propagate_masklets(edgetam_tracker& tracker, edgetam_state& state,
                                    const edgetam_model& model,
                                    std::vector<edgetam_masklet>& masklets, int fi,
                                    std::map<int, edgetam_mask>& pm,
                                    std::map<int, edgetam_prop_output>* po) {
    const int W = state.orig_width, H = state.orig_height;
    for (auto& ml : masklets) {
        int id = ml.instance_id;
        auto im = tracker.mem_banks.find(id);
        if (im == tracker.mem_banks.end() || im->second.empty()) continue;
        auto p = edgetam_propagate_single(tracker, state, model, ml, im->second, tracker.ptr_banks[id]);
        if (p.mask_logits.empty()) continue;
        auto rs = edgetam_bilinear_interpolate(p.mask_logits.data(), p.mask_w, p.mask_h, W, H);
        auto& mask = pm[id];
        mask.width = W;
        mask.height = H;
        mask.data.resize(W * H);
        int fg = 0;
        for (int i = 0; i < (int)rs.size(); ++i) {
            bool f = rs[i] > 0.0f;
            mask.data[i] = f ? 255 : 0;
            if (f) fg++;
        }
        ml.last_score = p.iou_scores[0];
        ml.last_seen = fi;
        float cov = (float)fg / (W * H);
        ml.mds_sum += (cov > 0.001f && p.obj_score > 0.0f) ? 1 : -1;
        if (po)
            (*po)[id] = std::move(p);
        else
            edgetam_store_propagated_memory(tracker, state, model, id, p, fi);
    }
}

// Encode the active masklets' propagated masks into memory, then confirm / evict.
static void edgetam_commit_active_masklets(edgetam_tracker& tracker, edgetam_state& state,
                                        const edgetam_model& model, int fi,
                                        const std::map<int, edgetam_prop_output>& po) {
    for (auto& ml : tracker.masklets) {
        auto it = po.find(ml.instance_id);
        if (it != po.end()) edgetam_store_propagated_memory(tracker, state, model, ml.instance_id, it->second, fi);
    }
    edgetam_update_tracker(tracker, fi);
}

// Append a detection (with bounding box) for a non-empty mask.
static void edgetam_add_mask_detection(edgetam_result& result, int inst_id, float score,
                                    const edgetam_mask& mask) {
    if (mask.data.empty()) return;
    edgetam_detection det;
    det.instance_id = inst_id;
    det.score = score;
    det.mask = mask;
    det.mask.instance_id = inst_id;
    det.mask.iou_score = score;
    float x0 = 1e9f, y0 = 1e9f, x1 = -1e9f, y1 = -1e9f;
    for (int p = 0; p < (int)det.mask.data.size(); ++p)
        if (det.mask.data[p] > 127) {
            int x = p % det.mask.width, y = p / det.mask.width;
            x0 = std::min(x0, (float)x);
            y0 = std::min(y0, (float)y);
            x1 = std::max(x1, (float)x);
            y1 = std::max(y1, (float)y);
        }
    if (x0 <= x1) det.box = {x0, y0, x1, y1};
    result.detections.push_back(std::move(det));
}

static void edgetam_add_masklet_detections(edgetam_result& result,
                                        const std::vector<edgetam_masklet>& masklets,
                                        const std::map<int, edgetam_mask>& pm) {
    for (auto& ml : masklets) {
        auto it = pm.find(ml.instance_id);
        if (it != pm.end()) edgetam_add_mask_detection(result, ml.instance_id, ml.last_score, it->second);
    }
}

// Resolve overlaps, fill holes, remove sprinkles, and advance the frame index.
static void edgetam_finish_tracked_frame(edgetam_tracker& tracker, edgetam_result& result) {
    edgetam_resolve_overlaps(result.detections);
    for (auto& d : result.detections) {
        if (d.mask.data.empty()) continue;
        edgetam_fill_holes(d.mask.data.data(), d.mask.width, d.mask.height, tracker.params.fill_hole_area);
        edgetam_remove_sprinkles(d.mask.data.data(), d.mask.width, d.mask.height, tracker.params.fill_hole_area);
    }
    tracker.frame_index++;
}
int edgetam_tracker_add_instance(edgetam_tracker& tracker, edgetam_state& state,
                              const edgetam_model& model,
                              const edgetam_pvs_params& pvs_params) {
    const int D = model.hparams.neck_dim;
    const int mask_hw = edgetam_eff_feat_size(state, model.hparams) * 4;

    // Run PVS to get the segmentation mask
    auto r = edgetam_segment_pvs(state, model, pvs_params);
    if (r.detections.empty()) {
        fprintf(stderr, "%s: PVS returned no masks\n", __func__);
        return -1;
    }

    const auto& det = r.detections[0];
    if (det.mask.data.empty()) {
        fprintf(stderr, "%s: PVS mask is empty\n", __func__);
        return -1;
    }

    int inst_id = tracker.next_inst_id++;
    // tracker.frame_index points to the *next* frame to process;
    // the instance is being added on the frame that was just tracked.
    int fi = tracker.frame_index - 1;
    if (fi < 0) fi = 0;

    // Create synthetic 288x288 logits from the binary mask.
    // edgetam_encode_memory applies sigmoid then scale/bias, so +6/-6 gives
    // sigmoid values ~0.9975/~0.0025 — practically identical to real logits.
    std::vector<float> synth_logits(mask_hw * mask_hw);
    {
        int mw = det.mask.width, mh = det.mask.height;
        for (int y = 0; y < mask_hw; ++y) {
            int sy = y * mh / mask_hw;
            for (int x = 0; x < mask_hw; ++x) {
                int sx = x * mw / mask_hw;
                synth_logits[y * mask_hw + x] =
                    (det.mask.data[sy * mw + sx] > 127) ? 6.0f : -6.0f;
            }
        }
    }

    // Encode into memory bank
    float obj_score = det.mask.obj_score;
    if (!edgetam_encode_memory(tracker, state, model, inst_id,
                            synth_logits.data(), mask_hw, mask_hw,
                            fi, true, obj_score)) {
        fprintf(stderr, "%s: failed to encode memory for instance %d\n", __func__, inst_id);
        return -1;
    }

    // Extract object pointer from the SAM decoder token
    std::vector<float> op(D);
    if (!det.sam_token.empty()) {
        edgetam_extract_obj_ptr_cpu(model, det.sam_token.data(), obj_score, op.data());
    } else {
        std::fill(op.begin(), op.end(), 0.0f);
    }
    edgetam_store_obj_ptr(tracker, model, inst_id, op.data(), fi);

    // Create confirmed masklet
    edgetam_masklet ml;
    ml.instance_id = inst_id;
    ml.first_frame = fi;
    ml.last_seen = fi;
    ml.last_score = det.score;
    ml.confirmed = true;
    ml.mds_sum = 1;
    tracker.masklets.push_back(std::move(ml));

    EDGETAM_LOG(2, "%s: added instance #%d (score=%.3f)\n", __func__, inst_id, det.score);
    return inst_id;
}

int edgetam_tracker_frame_index(const edgetam_tracker& tracker) { return tracker.frame_index; }

void edgetam_tracker_reset(edgetam_tracker& tracker) {
    tracker.frame_index = 0;
    tracker.next_inst_id = 1;
    tracker.masklets.clear();
    tracker.pending.clear();
    tracker.mem_banks.clear();
    tracker.ptr_banks.clear();
    for (auto* b : tracker.owned_buffers)
        if (b) ggml_backend_buffer_free(b);
    tracker.owned_buffers.clear();
    if (tracker.ctx) {
        ggml_free(tracker.ctx);
        tracker.ctx = nullptr;
    }
    if (tracker.buffer) {
        ggml_backend_buffer_free(tracker.buffer);
        tracker.buffer = nullptr;
    }
}

/*****************************************************************************
** Visual-only video tracking
*****************************************************************************/

edgetam_tracker_ptr edgetam_create_tracker(
        const edgetam_model& model,
        const edgetam_visual_track_params& params) {
    (void)model;
    edgetam_tracker_ptr tracker(new edgetam_tracker());
    tracker->params = params;
    fprintf(stderr, "%s: EdgeTAM tracker created (max_keep_alive=%d)\n",
            __func__, params.max_keep_alive);
    return tracker;
}

edgetam_result edgetam_propagate_frame(
        edgetam_tracker& tracker, edgetam_state& state,
        const edgetam_model& model, const edgetam_image& frame) {
    edgetam_result result;
    if (!edgetam_encode_image(state, model, frame)) return result;
    int fi = tracker.frame_index;
    fprintf(stderr, "%s: frame %d (%zu active + %zu pending)\n",
            __func__, fi, tracker.masklets.size(), tracker.pending.size());

    std::map<int, edgetam_mask> pm;
    std::map<int, edgetam_prop_output> po;
    edgetam_propagate_masklets(tracker, state, model, tracker.masklets, fi, pm, &po);
    edgetam_propagate_masklets(tracker, state, model, tracker.pending, fi, pm, nullptr);
    edgetam_commit_active_masklets(tracker, state, model, fi, po);

    edgetam_add_masklet_detections(result, tracker.masklets, pm);
    edgetam_add_masklet_detections(result, tracker.pending, pm);
    edgetam_finish_tracked_frame(tracker, result);
    EDGETAM_LOG(2, "%s: frame %d done — %zu tracked\n",
             __func__, fi, result.detections.size());
    return result;
}

/*****************************************************************************
** Utility — image I/O
*****************************************************************************/

edgetam_image edgetam_load_image(const std::string& path) {
    edgetam_image img;
    int w, h, c;
    uint8_t* data = stbi_load(path.c_str(), &w, &h, &c, 3);
    if (!data) {
        fprintf(stderr, "%s: failed to load '%s'\n", __func__, path.c_str());
        return img;
    }
    img.width = w;
    img.height = h;
    img.channels = 3;
    img.data.assign(data, data + w * h * 3);
    stbi_image_free(data);
    return img;
}

bool edgetam_save_mask(const edgetam_mask& mask, const std::string& path) {
    if (mask.data.empty()) return false;
    return stbi_write_png(path.c_str(), mask.width, mask.height, 1,
                          mask.data.data(), mask.width) != 0;
}

static bool edgetam_dump_tensor_to_path(struct ggml_tensor* t,
                                     const std::string& tensor_name,
                                     const std::string& output_path) {
    if (!t) {
        fprintf(stderr, "%s: tensor '%s' is null\n", __func__, tensor_name.c_str());
        return false;
    }

    int64_t numel = 1;
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (t->ne[i] > 0) {
            numel *= t->ne[i];
        }
    }

    std::vector<float> data(numel);
    if (t->type != GGML_TYPE_F16 && t->type != GGML_TYPE_F32) {
        fprintf(stderr, "%s: unsupported tensor type %d for '%s'\n",
                __func__, (int)t->type, tensor_name.c_str());
        return false;
    }

    const int64_t ne0 = t->ne[0];
    const int64_t ne1 = t->ne[1];
    const int64_t ne2 = t->ne[2];
    const int64_t ne3 = t->ne[3];

    if (ggml_is_contiguous(t)) {
        if (t->type == GGML_TYPE_F16) {
            std::vector<ggml_fp16_t> f16_data(numel);
            ggml_backend_tensor_get(t, f16_data.data(), 0, numel * sizeof(ggml_fp16_t));
            ggml_fp16_to_fp32_row(f16_data.data(), data.data(), numel);
        } else {
            ggml_backend_tensor_get(t, data.data(), 0, numel * sizeof(float));
        }
    } else if (t->nb[0] == ggml_type_size(t->type)) {
        // Serialize non-contiguous logical tensors in row-major ggml order.
        if (t->type == GGML_TYPE_F16) {
            std::vector<ggml_fp16_t> row(ne0);
            for (int64_t i3 = 0; i3 < ne3; ++i3) {
                for (int64_t i2 = 0; i2 < ne2; ++i2) {
                    for (int64_t i1 = 0; i1 < ne1; ++i1) {
                        const size_t row_idx = ((size_t) i3 * ne2 * ne1 + (size_t) i2 * ne1 + (size_t) i1) * ne0;
                        const size_t offs = i3 * t->nb[3] + i2 * t->nb[2] + i1 * t->nb[1];
                        ggml_backend_tensor_get(t, row.data(), offs, ne0 * sizeof(ggml_fp16_t));
                        ggml_fp16_to_fp32_row(row.data(), data.data() + row_idx, ne0);
                    }
                }
            }
        } else {
            for (int64_t i3 = 0; i3 < ne3; ++i3) {
                for (int64_t i2 = 0; i2 < ne2; ++i2) {
                    for (int64_t i1 = 0; i1 < ne1; ++i1) {
                        const size_t row_idx = ((size_t) i3 * ne2 * ne1 + (size_t) i2 * ne1 + (size_t) i1) * ne0;
                        const size_t offs = i3 * t->nb[3] + i2 * t->nb[2] + i1 * t->nb[1];
                        ggml_backend_tensor_get(t, data.data() + row_idx, offs, ne0 * sizeof(float));
                    }
                }
            }
        }
    } else {
        fprintf(stderr, "%s: unsupported non-contiguous layout for '%s' (nb0=%llu)\n",
                __func__, tensor_name.c_str(), (unsigned long long) t->nb[0]);
        return false;
    }

    {
        std::ofstream f(output_path + ".bin", std::ios::binary);
        if (!f) return false;
        f.write(reinterpret_cast<const char*>(data.data()), numel * sizeof(float));
    }

    {
        std::ofstream f(output_path + ".shape");
        if (!f) return false;
        int ndims = ggml_n_dims(t);
        for (int i = 0; i < ndims; ++i) {
            if (i > 0) f << ",";
            f << t->ne[i];
        }
        f << "\n";
    }

    fprintf(stderr, "%s: dumped '%s' [", __func__, tensor_name.c_str());
    for (int i = 0; i < ggml_n_dims(t); ++i) {
        if (i > 0) fprintf(stderr, ", ");
        fprintf(stderr, "%lld", (long long)t->ne[i]);
    }
    fprintf(stderr, "] to %s\n", output_path.c_str());

    return true;
}

/*****************************************************************************
** Debug: dump state tensors
*****************************************************************************/

static struct ggml_tensor * edgetam_find_state_tensor(const edgetam_state & state,
                                                   const std::string & tensor_name) {
    struct ggml_tensor* t = nullptr;

    if (tensor_name == "vit_output") {
        t = state.vit_output;
    } else if (tensor_name == "neck_det_0") {
        t = state.neck_det[0];
    } else if (tensor_name == "neck_det_1") {
        t = state.neck_det[1];
    } else if (tensor_name == "neck_det_2") {
        t = state.neck_det[2];
    } else if (tensor_name == "neck_det_3") {
        t = state.neck_det[3];
    } else if (tensor_name == "neck_trk_0") {
        t = state.neck_trk[0];
    } else if (tensor_name == "neck_trk_1") {
        t = state.neck_trk[1];
    } else if (tensor_name == "neck_trk_2") {
        t = state.neck_trk[2];
    } else if (tensor_name == "neck_trk_3") {
        t = state.neck_trk[3];
    } else if (tensor_name == "neck_det_pe_0") {
        t = state.neck_det_pe[0];
    } else if (tensor_name == "neck_det_pe_1") {
        t = state.neck_det_pe[1];
    } else if (tensor_name == "neck_det_pe_2") {
        t = state.neck_det_pe[2];
    } else if (tensor_name == "neck_det_pe_3") {
        t = state.neck_det_pe[3];
    } else {
        // Search by ggml name in the context
        if (state.ctx) {
            t = ggml_get_tensor(state.ctx, tensor_name.c_str());
        }
        // Also search PE context
        if (!t && state.pe_ctx) {
            t = ggml_get_tensor(state.pe_ctx, tensor_name.c_str());
        }
    }

    return t;
}

static bool edgetam_fill_tensor_info(struct ggml_tensor * t, edgetam_tensor_info & info) {
    if (!t) {
        return false;
    }

    for (int i = 0; i < 4; ++i) {
        info.ne[i] = t->ne[i];
        info.nb[i] = t->nb[i];
    }
    info.type = (int) t->type;
    info.op = (int) t->op;
    info.is_contiguous = ggml_is_contiguous(t);
    return true;
}

bool edgetam_get_state_tensor_info(const edgetam_state & state,
                                const std::string & tensor_name,
                                edgetam_tensor_info & info) {
    struct ggml_tensor * t = edgetam_find_state_tensor(state, tensor_name);
    if (!t) {
        fprintf(stderr, "%s: tensor '%s' not found in state\n", __func__, tensor_name.c_str());
        return false;
    }
    return edgetam_fill_tensor_info(t, info);
}

bool edgetam_dump_state_tensor(const edgetam_state& state,
                            const std::string& tensor_name,
                            const std::string& output_path) {
    struct ggml_tensor * t = edgetam_find_state_tensor(state, tensor_name);
    if (!t) {
        fprintf(stderr, "%s: tensor '%s' not found in state\n", __func__, tensor_name.c_str());
        return false;
    }
    return edgetam_dump_tensor_to_path(t, tensor_name, output_path);
}
