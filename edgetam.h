#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

/*
** ── Version ─────────────────────────────────────────────────────────────
*/

#define EDGETAM_VERSION_MAJOR 1
#define EDGETAM_VERSION_MINOR 0
#define EDGETAM_VERSION_PATCH 0
#define EDGETAM_VERSION       "1.0.0"

/*
** ── Forward Declarations ─────────────────────────────────────────────────
*/

struct edgetam_model;
struct edgetam_state;
struct edgetam_tracker;

/* Custom deleters so unique_ptr works with forward-declared opaque types. */
struct edgetam_state_deleter   { void operator()(edgetam_state * p) const; };
struct edgetam_tracker_deleter { void operator()(edgetam_tracker * p) const; };

using edgetam_state_ptr   = std::unique_ptr<edgetam_state,   edgetam_state_deleter>;
using edgetam_tracker_ptr = std::unique_ptr<edgetam_tracker, edgetam_tracker_deleter>;

/*****************************************************************************
** Public Data Types
**
** Geometry primitives, images, masks, and detection results.
*****************************************************************************/

struct edgetam_point {
    float x;
    float y;
};

struct edgetam_box {
    float x0;  // top-left x
    float y0;  // top-left y
    float x1;  // bottom-right x
    float y1;  // bottom-right y
};

struct edgetam_image {
    int width    = 0;
    int height   = 0;
    int channels = 3;
    std::vector<uint8_t> data;
};

struct edgetam_mask {
    int   width       = 0;
    int   height      = 0;
    float iou_score   = 0.0f;
    float obj_score   = 0.0f;
    int   instance_id = -1;
    std::vector<uint8_t> data;  // binary mask (0 or 255)
};

struct edgetam_detection {
    edgetam_box  box;
    float        score       = 0.0f;
    float        iou_score   = 0.0f;
    int          instance_id = -1;
    edgetam_mask mask;
    std::vector<float> sam_token;  // raw SAM decoder output token (for obj_ptr)
};

struct edgetam_result {
    std::vector<edgetam_detection> detections;
};

/*****************************************************************************
** Parameters
**
** Configuration for model loading, segmentation, and visual tracking.
*****************************************************************************/

struct edgetam_params {
    std::string model_path;
    int         n_threads       = 4;
    bool        use_gpu         = true;
    int         encode_img_size = 0;  // 0 = model default; override input resolution
};

struct edgetam_tensor_info {
    int64_t ne[4]         = {0, 0, 0, 0};
    uint64_t nb[4]        = {0, 0, 0, 0};
    int type              = 0;
    int op                = 0;
    bool is_contiguous    = false;
};

struct edgetam_pvs_params {
    std::vector<edgetam_point> pos_points;
    std::vector<edgetam_point> neg_points;
    edgetam_box                box       = {0, 0, 0, 0};
    bool                       use_box   = false;
    bool                       multimask = false;
};

struct edgetam_visual_track_params {
    float assoc_iou_threshold = 0.1f;
    int   max_keep_alive      = 30;
    int   recondition_every   = 16;
    int   fill_hole_area      = 16;
};

/*****************************************************************************
** Public API
**
** Model lifecycle, image encoding, PVS segmentation, and visual tracking.
*****************************************************************************/

/*
** ── Model Lifecycle ──────────────────────────────────────────────────────
*/

/* Load an EdgeTAM model from params.model_path. Returns nullptr on failure. */
std::shared_ptr<edgetam_model> edgetam_load_model(const edgetam_params & params);

/* Free all resources held by a loaded model. */
void edgetam_free_model(edgetam_model & model);

/*
** ── Inference State ──────────────────────────────────────────────────────
*/

/* Allocate inference state (backbone caches, PE buffers). */
edgetam_state_ptr edgetam_create_state(const edgetam_model & model,
                                       const edgetam_params & params);

/* Free inference state and its GPU buffers. */
void edgetam_free_state(edgetam_state & state);

/*
** ── Image Backbone ───────────────────────────────────────────────────────
*/

/*
** Encode an image through the RepViT backbone and FPN neck.
** Call once per image before segmentation or tracking.
** Returns true on success, false on failure.
*/
bool edgetam_encode_image(edgetam_state       & state,
                          const edgetam_model & model,
                          const edgetam_image & image);

/*
** ── Image Segmentation (PVS) ─────────────────────────────────────────────
*/

/* Segment using point/box prompts (PVS path). */
edgetam_result edgetam_segment_pvs(edgetam_state            & state,
                                   const edgetam_model      & model,
                                   const edgetam_pvs_params & params);

/*
** ── Visual Video / Sequence Tracking ─────────────────────────────────────
*/

/*
** Create a visual-only tracker. Instances are added via
** edgetam_tracker_add_instance().
*/
edgetam_tracker_ptr edgetam_create_tracker(
    const edgetam_model               & model,
    const edgetam_visual_track_params & params);

/*
** Add a new instance to the tracker from PVS prompts (points/box) on the
** current frame. The image must already be encoded via edgetam_encode_image.
** Returns assigned instance_id, or -1 on failure.
*/
int edgetam_tracker_add_instance(edgetam_tracker          & tracker,
                                 edgetam_state            & state,
                                 const edgetam_model      & model,
                                 const edgetam_pvs_params & pvs_params);

/*
** Propagate all tracked instances to the next frame.
** The image is encoded, then each tracked instance is propagated via
** memory attention (with Perceiver spatial memory) + SAM mask decode,
** and the memory bank is updated.
*/
edgetam_result edgetam_propagate_frame(edgetam_tracker     & tracker,
                                       edgetam_state       & state,
                                       const edgetam_model & model,
                                       const edgetam_image & frame);

/* Return the current frame index of the tracker. */
int  edgetam_tracker_frame_index(const edgetam_tracker & tracker);

/* Reset the tracker, clearing all instances and memory. */
void edgetam_tracker_reset(edgetam_tracker & tracker);

/*
** ── Utility ──────────────────────────────────────────────────────────────
*/

edgetam_image edgetam_load_image(const std::string & path);
bool          edgetam_save_mask(const edgetam_mask & mask, const std::string & path);

/*
** ── State Inspection / Debug ─────────────────────────────────────────────
*/

/* Dump a named state tensor to a binary file. */
bool edgetam_dump_state_tensor(const edgetam_state & state,
                               const std::string & tensor_name,
                               const std::string & output_path);

/* Query metadata for a named state tensor without dumping its payload. */
bool edgetam_get_state_tensor_info(const edgetam_state & state,
                                   const std::string & tensor_name,
                                   edgetam_tensor_info & info);

/*
** ── Profiling ────────────────────────────────────────────────────────────
*/

/*
** Profile the EdgeTAM image encoder (RepViT backbone + FPN neck).
** Results are printed to stderr.
*/
bool edgetam_profile_encode(const edgetam_model & model,
                            const edgetam_image & image,
                            int                   n_threads = 4,
                            int                   n_warmup  = 2,
                            int                   n_iter    = 5);
