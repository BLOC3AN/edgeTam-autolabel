// edgetam_label — Interactive box-labeling assistant for image folders (EdgeTAM)
//
// Usage: edgetam_label --model <path.ggml> --images-dir <dir>
//                    [--out-dir labels] [--class-id 0] [--threads N] [--no-gpu]
//
// Workflow (single object, forward propagation):
//   1. App opens the first image of the folder (sorted by filename).
//   2. Drag a bounding box on any frontier frame -> instance is registered
//      in the visual tracker (EdgeTAM / SAM2) via edgetam_tracker_add_instance.
//   3. [Tim vat giong nhau]: peak-detect object centers on the backbone
//      similarity heatmap, watershed one layer per object, cosine each layer
//      against the drawn box, keep matches as yellow proposals. Click a
//      proposal to confirm (or [Them tat ca]).
//   4. [Next] or [Propagate all] runs edgetam_propagate_frame on the following
//      images, turning the tracked mask into a bbox per image.
//   5. Go back to review; dragging a box on an older frame overwrites that
//      frame's label manually. Press [Re-anchor here] to reset the tracker
//      and resume propagation from the corrected frame.
//   6. [Export YOLO] writes one <imagestem>.txt per visited image with
//      "<class> cx cy w h" (normalized) lines.
//
// Controls:
//   Left-drag on canvas: draw box (adds instance on frontier, manual fix on old frames).
//   Left-click on canvas: confirm a yellow proposal (no drag).

#include "edgetam.h"

#define SDL_MAIN_HANDLED
#include <SDL.h>
#include <SDL_opengl.h>

#include <imgui.h>
#include <imgui_impl_sdl2.h>
#include <imgui_impl_opengl3.h>

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <queue>
#include <string>
#include <vector>

#include <dirent.h>
#include <sys/stat.h>

#include "common.h"

// ── Image folder listing ─────────────────────────────────────────────────────

static bool has_image_ext(const std::string& name) {
    auto pos = name.find_last_of('.');
    if (pos == std::string::npos) return false;
    std::string ext = name.substr(pos);
    for (auto& c : ext) c = (char)tolower((unsigned char)c);
    return ext == ".jpg" || ext == ".jpeg" || ext == ".png" ||
           ext == ".bmp" || ext == ".webp";
}

static std::vector<std::string> list_images_sorted(const std::string& dir) {
    std::vector<std::string> out;
    DIR* dp = opendir(dir.c_str());
    if (!dp) {
        fprintf(stderr, "list_images_sorted: cannot open '%s'\n", dir.c_str());
        return out;
    }
    while (dirent* e = readdir(dp)) {
        std::string n = e->d_name;
        if (n == "." || n == "..") continue;
        if (!has_image_ext(n)) continue;
        std::string full = dir;
        if (!full.empty() && full.back() != '/') full += '/';
        full += n;
        out.push_back(full);
    }
    closedir(dp);
    std::sort(out.begin(), out.end());
    return out;
}

static std::string stem_of(const std::string& path) {
    std::string b = basename_of(path);
    auto pos = b.find_last_of('.');
    return (pos == std::string::npos) ? b : b.substr(0, pos);
}

// ── App state ────────────────────────────────────────────────────────────────

struct lapp_state {
    // Model
    edgetam_params             params;
    std::shared_ptr<edgetam_model> model;
    edgetam_state_ptr          state;
    edgetam_tracker_ptr        tracker;
    edgetam_visual_track_params visual_track_params;
    bool                       tracker_created = false;

    // Image folder
    std::vector<std::string> image_paths;
    std::vector<std::string> image_stems;
    std::vector<int>         frame_w;
    std::vector<int>         frame_h;

    // Per-frame label cache (propagated or manual boxes)
    std::vector<edgetam_result> results_cache;
    std::vector<char>        has_cache;

    // Current view
    int                     cur_idx = 0;
    int                     max_reached = -1;  // highest frame propagated so far
    edgetam_image              frame;
    edgetam_result             result;
    bool                    frame_encoded = false;
    GLuint                  tex_frame = 0;

    // Box drawing
    bool                    dragging = false;
    float                   drag_x0 = 0, drag_y0 = 0;

    // Options
    int                     class_id = 0;
    std::string             out_dir = "labels";
    bool                    show_masks = true;
    bool                    show_slic = false;  // red superpixel boundaries
    std::vector<int>        slic_labels;
    int                     slic_w = 0, slic_h = 0, slic_idx = -1;
    bool                    auto_run = false;  // propagate-all in progress

    // Same-image proposals: {box (PVS-snapped), score}. Click to confirm.
    std::vector<std::pair<edgetam_box, float>> proposals;
    // Debug views from last find-similar run (grid space).
    bool show_heat = false;    // heatmap + peak centers
    bool show_layers = false;  // watershed layer per object, colored
    std::vector<float> fheat;
    int fheat_w = 0, fheat_h = 0;
    std::vector<std::pair<int,int>> fpeaks;
    std::vector<int> flayers;

    // Display
    float                   canvas_x = 0, canvas_y = 0;
    float                   canvas_w = 0, canvas_h = 0;

    // Status
    char                    status[512] = "Ready.";
};

static void rgb_to_lab(uint8_t r, uint8_t g, uint8_t b, float& L, float& A, float& B) {
    float R = r / 255.0f, G = g / 255.0f, Bl = b / 255.0f;
    R = R <= 0.04045f ? R / 12.92f : powf((R + 0.055f) / 1.055f, 2.4f);
    G = G <= 0.04045f ? G / 12.92f : powf((G + 0.055f) / 1.055f, 2.4f);
    Bl = Bl <= 0.04045f ? Bl / 12.92f : powf((Bl + 0.055f) / 1.055f, 2.4f);
    float X = (R * 0.4124f + G * 0.3576f + Bl * 0.1805f) / 0.95047f;
    float Y = (R * 0.2126f + G * 0.7152f + Bl * 0.0722f);
    float Z = (R * 0.0193f + G * 0.1192f + Bl * 0.9505f) / 1.08883f;
    auto ff = [](float t) {
        return t > 0.008856f ? cbrtf(t) : (7.787f * t + 16.0f / 116.0f);
    };
    float fx = ff(X), fy = ff(Y), fz = ff(Z);
    L = 116.0f * fy - 16.0f;
    A = 500.0f * (fx - fy);
    B = 200.0f * (fy - fz);
}

// Plain SLIC (k-means in 5D LabXY, 2S search window). No dependencies.
static void run_slic_labels(const edgetam_image& frame, int K, float compactness,
                            std::vector<int>& labels) {
    int W = frame.width, H = frame.height, N = W * H;
    std::vector<float> lab((size_t)3 * N);
    for (int i = 0; i < N; ++i) {
        float L, A, B;
        rgb_to_lab(frame.data[3*i+0], frame.data[3*i+1], frame.data[3*i+2], L, A, B);
        lab[3*i+0] = L; lab[3*i+1] = A; lab[3*i+2] = B;
    }
    float S = sqrtf((float)N / (float)K);
    int gx = std::max(1, (int)(W / S)), gy = std::max(1, (int)(H / S));
    struct Center { float l, a, b, x, y; };
    std::vector<Center> centers;
    centers.reserve((size_t)gx * gy);
    for (int j = 0; j < gy; ++j)
        for (int i = 0; i < gx; ++i) {
            int cx = (int)((i + 0.5f) * W / gx), cy = (int)((j + 0.5f) * H / gy);
            cx = std::min(W - 1, cx); cy = std::min(H - 1, cy);
            int id = cy * W + cx;
            centers.push_back({lab[3*id+0], lab[3*id+1], lab[3*id+2],
                               (float)cx, (float)cy});
        }
    labels.assign(N, -1);
    std::vector<float> dist(N);
    std::vector<float> sum(5 * centers.size());
    std::vector<int> cnt(centers.size());
    float inv2s = 2.0f * S;
    float m2s2 = (compactness * compactness) / (S * S);
    for (int it = 0; it < 10; ++it) {
        std::fill(dist.begin(), dist.end(), 1e30f);
        for (size_t k = 0; k < centers.size(); ++k) {
            const Center& c = centers[k];
            int x0 = std::max(0, (int)(c.x - inv2s)), x1 = std::min(W - 1, (int)(c.x + inv2s));
            int y0 = std::max(0, (int)(c.y - inv2s)), y1 = std::min(H - 1, (int)(c.y + inv2s));
            for (int y = y0; y <= y1; ++y)
                for (int x = x0; x <= x1; ++x) {
                    int id = y * W + x;
                    float dl = lab[3*id+0] - c.l;
                    float da = lab[3*id+1] - c.a;
                    float db = lab[3*id+2] - c.b;
                    float dx = x - c.x, dy = y - c.y;
                    float dd = dl*dl + da*da + db*db + m2s2 * (dx*dx + dy*dy);
                    if (dd < dist[id]) { dist[id] = dd; labels[id] = (int)k; }
                }
        }
        std::fill(sum.begin(), sum.end(), 0.0f);
        std::fill(cnt.begin(), cnt.end(), 0);
        for (int id = 0; id < N; ++id) {
            int k = labels[id];
            if (k < 0) continue;
            sum[5*k+0] += lab[3*id+0]; sum[5*k+1] += lab[3*id+1];
            sum[5*k+2] += lab[3*id+2];
            sum[5*k+3] += (id % W);    sum[5*k+4] += (id / W);
            ++cnt[k];
        }
        for (size_t k = 0; k < centers.size(); ++k) {
            if (!cnt[k]) continue;
            centers[k].l = sum[5*k+0] / cnt[k]; centers[k].a = sum[5*k+1] / cnt[k];
            centers[k].b = sum[5*k+2] / cnt[k];
            centers[k].x = sum[5*k+3] / cnt[k]; centers[k].y = sum[5*k+4] / cnt[k];
        }
    }
}

static void build_frame_overlay(lapp_state& app, std::vector<uint8_t>& overlay) {
    if (app.frame.data.empty()) return;
    int w = app.frame.width;
    int h = app.frame.height;
    overlay.resize((size_t)w * h * 4);
    for (int i = 0; i < w * h; ++i) {
        overlay[4*i+0] = app.frame.data[3*i+0];
        overlay[4*i+1] = app.frame.data[3*i+1];
        overlay[4*i+2] = app.frame.data[3*i+2];
        overlay[4*i+3] = 255;
    }
    // SLIC boundaries (recomputed lazily per frame, ~1s on 1080p).
    if (app.show_slic) {
        if (app.slic_idx != app.cur_idx || app.slic_w != w || app.slic_h != h ||
            (int)app.slic_labels.size() != w * h) {
            snprintf(app.status, sizeof(app.status), "Running SLIC...");
            run_slic_labels(app.frame, 800, 20.0f, app.slic_labels);
            app.slic_w = w; app.slic_h = h; app.slic_idx = app.cur_idx;
            snprintf(app.status, sizeof(app.status), "SLIC done: %d superpixels.",
                     (int)app.slic_labels.size() ? *std::max_element(
                         app.slic_labels.begin(), app.slic_labels.end()) + 1 : 0);
        }
        const std::vector<int>& lb = app.slic_labels;
        if ((int)lb.size() == w * h) {
            for (int y = 0; y < h; ++y)
                for (int x = 0; x < w; ++x) {
                    int id = y * w + x;
                    bool edge = (x + 1 < w && lb[id] != lb[id + 1]) ||
                                (y + 1 < h && lb[id] != lb[id + w]);
                    if (edge) {
                        overlay[4*id+0] = 255;
                        overlay[4*id+1] = 0;
                        overlay[4*id+2] = 0;
                    }
                }
        }
    }
    // Heatmap debug view: red tint + green peak dots (grid space -> pixels).
    if (app.show_heat && !app.fheat.empty() && app.fheat_w > 0 && app.fheat_h > 0 &&
        (int)app.fheat.size() == app.fheat_w * app.fheat_h) {
        int gw = app.fheat_w, gh = app.fheat_h;
        float hm = 0;
        for (float v : app.fheat) hm = std::max(hm, v);
        if (hm <= 0) hm = 1;
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                int gx = x * gw / w, gy = y * gh / h;
                float t = app.fheat[(size_t)gy * gw + gx] / hm;
                int id = (y * w + x) * 4;
                overlay[id+0] = (uint8_t)(overlay[id+0] * (1 - 0.55f * t) + 255 * 0.55f * t);
                overlay[id+1] = (uint8_t)(overlay[id+1] * (1 - 0.55f * t));
                overlay[id+2] = (uint8_t)(overlay[id+2] * (1 - 0.55f * t));
            }
        // Peak centers as green squares.
        for (const auto& pk : app.fpeaks) {
            int cx = (pk.first + 1) * w / gw, cy = (pk.second + 1) * h / gh;
            for (int dy = -3; dy <= 3; ++dy)
                for (int dx = -3; dx <= 3; ++dx) {
                    int qx = cx + dx, qy = cy + dy;
                    if (qx < 0 || qy < 0 || qx >= w || qy >= h) continue;
                    int id = (qy * w + qx) * 4;
                    overlay[id+0] = 0; overlay[id+1] = 255; overlay[id+2] = 0;
                }
        }
    }
    // Watershed layers debug view: one color per layer.
    if (app.show_layers && !app.flayers.empty() && app.fheat_w > 0 && app.fheat_h > 0 &&
        (int)app.flayers.size() == app.fheat_w * app.fheat_h) {
        int gw = app.fheat_w, gh = app.fheat_h;
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                int gx = x * gw / w, gy = y * gh / h;
                int li = app.flayers[(size_t)gy * gw + gx];
                if (li < 0) continue;
                const float* c = INSTANCE_COLORS[(li % N_COLORS + N_COLORS) % N_COLORS];
                float alpha = 0.45f;
                int id = (y * w + x) * 4;
                overlay[id+0] = (uint8_t)(overlay[id+0]*(1-alpha) + c[0]*255*alpha);
                overlay[id+1] = (uint8_t)(overlay[id+1]*(1-alpha) + c[1]*255*alpha);
                overlay[id+2] = (uint8_t)(overlay[id+2]*(1-alpha) + c[2]*255*alpha);
            }
    }
    if (app.show_masks) {
        for (size_t d = 0; d < app.result.detections.size(); ++d) {
            const auto& det = app.result.detections[d];
            if (det.mask.data.empty()) continue;
            int ci = det.instance_id > 0 ? (det.instance_id - 1) % N_COLORS : (int)(d % N_COLORS);
            const float* c = INSTANCE_COLORS[ci];
            float alpha = 0.4f;
            int mw = det.mask.width;
            int mh = det.mask.height;
            for (int y = 0; y < std::min(h, mh); ++y) {
                for (int x = 0; x < std::min(w, mw); ++x) {
                    if (det.mask.data[y * mw + x] > 127) {
                        int idx = (y * w + x) * 4;
                        overlay[idx+0] = (uint8_t)(overlay[idx+0]*(1-alpha) + c[0]*255*alpha);
                        overlay[idx+1] = (uint8_t)(overlay[idx+1]*(1-alpha) + c[1]*255*alpha);
                        overlay[idx+2] = (uint8_t)(overlay[idx+2]*(1-alpha) + c[2]*255*alpha);
                    }
                }
            }
        }
    }
}

static bool screen_to_image(const lapp_state& app, float sx, float sy, float& ix, float& iy) {
    if (app.canvas_w <= 0 || app.canvas_h <= 0) return false;
    ix = (sx - app.canvas_x) / app.canvas_w * app.frame.width;
    iy = (sy - app.canvas_y) / app.canvas_h * app.frame.height;
    return ix >= 0 && iy >= 0 && ix < app.frame.width && iy < app.frame.height;
}

static void create_tracker(lapp_state& app) {
    app.tracker = edgetam_create_tracker(*app.model, app.visual_track_params);
    app.tracker_created = (app.tracker != nullptr);
}

// Load frame idx. When forward==true the tracker advances (encode + propagate);
// otherwise the image is only encoded for display / re-anchoring.
static void goto_frame(lapp_state& app, int idx, bool forward) {
    if (idx < 0 || idx >= (int)app.image_paths.size()) return;
    app.proposals.clear();  // proposals belong to one frame only
    // NOTE: keep fheat/flayers/fpeaks so the peak/layers debug views survive
    // navigation and always show the last find-similar run. They refresh on
    // the next run.
    app.frame = edgetam_load_image(app.image_paths[idx]);
    if (app.frame.data.empty()) {
        snprintf(app.status, sizeof(app.status), "Failed to load %s",
                 app.image_paths[idx].c_str());
        return;
    }
    app.cur_idx = idx;
    app.frame_w[idx] = app.frame.width;
    app.frame_h[idx] = app.frame.height;

    if (app.tracker_created && forward) {
        app.result = edgetam_propagate_frame(*app.tracker, *app.state, *app.model, app.frame);
        app.frame_encoded = true;
        app.results_cache[idx] = app.result;
        app.has_cache[idx] = 1;
        if (idx > app.max_reached) app.max_reached = idx;
        snprintf(app.status, sizeof(app.status), "%s [%d/%d] — %d object(s)",
                 stem_of(app.image_paths[idx]).c_str(), idx + 1,
                 (int)app.image_paths.size(), (int)app.result.detections.size());
    } else {
        // View-only: encode so a later re-anchor has valid features.
        app.frame_encoded = edgetam_encode_image(*app.state, *app.model, app.frame);
        if (app.has_cache[idx]) {
            app.result = app.results_cache[idx];
            snprintf(app.status, sizeof(app.status), "%s [%d/%d] — review (cached %d box(es))",
                     stem_of(app.image_paths[idx]).c_str(), idx + 1,
                     (int)app.image_paths.size(), (int)app.result.detections.size());
        } else {
            app.result = {};
            snprintf(app.status, sizeof(app.status), "%s [%d/%d] — no label yet",
                     stem_of(app.image_paths[idx]).c_str(), idx + 1,
                     (int)app.image_paths.size());
        }
    }
}

static void step_next(lapp_state& app) {
    int n = (int)app.image_paths.size();
    if (app.cur_idx + 1 >= n) {
        app.auto_run = false;
        snprintf(app.status, sizeof(app.status), "End of folder (%d images).", n);
        return;
    }
    // Only advance the tracker at the frontier; otherwise just review cache.
    bool forward = (app.cur_idx + 1 > app.max_reached);
    goto_frame(app, app.cur_idx + 1, forward);
}

// Frontier annotation: register the drawn box as a tracked instance.
static void add_box_frontier(lapp_state& app, const edgetam_box& box) {
    if (!app.tracker_created || !app.frame_encoded) {
        snprintf(app.status, sizeof(app.status), "Tracker not ready.");
        return;
    }
    edgetam_pvs_params pvs;
    pvs.box = box;
    pvs.use_box = true;
    pvs.multimask = false;
    int new_id = edgetam_tracker_add_instance(*app.tracker, *app.state, *app.model, pvs);
    if (new_id < 0) {
        snprintf(app.status, sizeof(app.status), "Failed to add instance.");
        return;
    }
    auto r = edgetam_segment_pvs(*app.state, *app.model, pvs);
    if (!r.detections.empty()) {
        edgetam_detection det = r.detections[0];
        det.instance_id = new_id;
        det.mask.instance_id = new_id;
        app.result.detections.push_back(std::move(det));
    } else {
        edgetam_detection det;
        det.box = box;
        det.score = 1.0f;
        det.instance_id = new_id;
        app.result.detections.push_back(std::move(det));
    }
    app.results_cache[app.cur_idx] = app.result;
    app.has_cache[app.cur_idx] = 1;
    snprintf(app.status, sizeof(app.status), "Added instance #%d on %s. Press Next/Propagate all.",
             new_id, stem_of(app.image_paths[app.cur_idx]).c_str());
}

// Manual fix on an older frame: overwrite that frame's label (no tracker call).
static void overwrite_box_manual(lapp_state& app, const edgetam_box& box) {
    edgetam_detection det;
    det.box = box;
    det.score = 1.0f;
    det.instance_id = 1;
    app.result.detections.clear();
    app.result.detections.push_back(std::move(det));
    app.results_cache[app.cur_idx] = app.result;
    app.has_cache[app.cur_idx] = 1;
    snprintf(app.status, sizeof(app.status),
             "Manual box saved on %s. Press Re-anchor here to resume from it.",
             stem_of(app.image_paths[app.cur_idx]).c_str());
}

static float box_iou(const edgetam_box& a, const edgetam_box& b) {
    float ix0 = std::max(a.x0, b.x0), iy0 = std::max(a.y0, b.y0);
    float ix1 = std::min(a.x1, b.x1), iy1 = std::min(a.y1, b.y1);
    float iw = ix1 - ix0, ih = iy1 - iy0;
    if (iw <= 0 || ih <= 0) return 0.0f;
    float inter = iw * ih;
    float ua = (a.x1 - a.x0) * (a.y1 - a.y0) + (b.x1 - b.x0) * (b.y1 - b.y0) - inter;
    return ua > 0 ? inter / ua : 0.0f;
}

// "Vẽ 1 box → tìm các vật giống nhau trong cùng ảnh".
// Peak trên heatmap cosine làm tâm vật → watershed tách mỗi vật một layer
// → cosine trung bình từng layer với box mẫu → giữ layer giống, gộp layer
// chạm nhau → snap từng box qua PVS. Chạy được với mọi model
// (EdgeTAM, SAM2, SAM3). Người dùng click từng gợi ý để xác nhận.
static void find_similar_same_image(lapp_state& app) {
    app.proposals.clear();
    if (!app.tracker_created || !app.frame_encoded) {
        snprintf(app.status, sizeof(app.status), "Tracker not ready.");
        return;
    }
    if (app.cur_idx < app.max_reached) {
        snprintf(app.status, sizeof(app.status),
                 "Chỉ dùng được ở frame mới nhất (frontier).");
        return;
    }
    if (app.result.detections.empty()) {
        snprintf(app.status, sizeof(app.status), "Vẽ 1 box mẫu trước đã.");
        return;
    }
    const edgetam_box exemplar = app.result.detections.back().box;

    // 1. Level FPN thô nhất = semantic nhất.
    int best = -1, bestW = INT_MAX;
    edgetam_tensor_info info;
    for (int i = 0; i < 4; ++i) {
        char nm[32];
        snprintf(nm, sizeof(nm), "neck_trk_%d", i);
        edgetam_tensor_info inf;
        if (!edgetam_get_state_tensor_info(*app.state, nm, inf)) continue;
        int W = (int)inf.ne[1];
        if (W >= 8 && W < bestW) { bestW = W; best = i; info = inf; }
    }
    if (best < 0) {
        snprintf(app.status, sizeof(app.status), "Không đọc được feature backbone.");
        return;
    }
    char nm[32];
    snprintf(nm, sizeof(nm), "neck_trk_%d", best);
    const std::string prefix = "/tmp/edgetam_simfeat";
    if (!edgetam_dump_state_tensor(*app.state, nm, prefix)) {
        snprintf(app.status, sizeof(app.status), "Dump feature thất bại.");
        return;
    }
    std::ifstream f(prefix + ".bin", std::ios::binary | std::ios::ate);
    if (!f) {
        snprintf(app.status, sizeof(app.status), "Không đọc được file feature.");
        return;
    }
    size_t nfloats = (size_t)f.tellg() / sizeof(float);
    std::vector<float> data(nfloats);
    f.seekg(0);
    f.read((char*)data.data(), nfloats * sizeof(float));
    if (!f) {
        snprintf(app.status, sizeof(app.status), "File feature bị lỗi.");
        return;
    }
    int D = (int)info.ne[0], W = (int)info.ne[1], H = (int)info.ne[2];
    if (D <= 0 || W <= 0 || H <= 0 || (size_t)D * W * H != nfloats) {
        snprintf(app.status, sizeof(app.status), "Kích thước feature lạ.");
        return;
    }
    const size_t WH = (size_t)W * H;

    // 2. Chuẩn hóa L2 từng vị trí + prototype = trung bình vùng mẫu.
    std::vector<float> nr(data.size());
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            float s = 0;
            for (int d = 0; d < D; ++d) {
                float v = data[((size_t)y * W + x) * (size_t)D + d];
                s += v * v;
            }
            float n = sqrtf(s) + 1e-6f;
            for (int d = 0; d < D; ++d)
                nr[((size_t)y * W + x) * (size_t)D + d] =
                    data[((size_t)y * W + x) * (size_t)D + d] / n;
        }
    int gx0 = (int)(exemplar.x0 / app.frame.width * W);
    int gy0 = (int)(exemplar.y0 / app.frame.height * H);
    int gx1 = (int)(exemplar.x1 / app.frame.width * W);
    int gy1 = (int)(exemplar.y1 / app.frame.height * H);
    gx0 = std::max(0, gx0); gy0 = std::max(0, gy0);
    gx1 = std::min(W - 1, gx1); gy1 = std::min(H - 1, gy1);
    if (gx1 < gx0 || gy1 < gy0) return;
    std::vector<float> proto(D, 0.0f);
    int cnt = 0;
    for (int y = gy0; y <= gy1; ++y)
        for (int x = gx0; x <= gx1; ++x, ++cnt)
            for (int d = 0; d < D; ++d)
                proto[d] += nr[((size_t)y * W + x) * (size_t)D + d];
    for (int d = 0; d < D; ++d) proto[d] /= cnt;
    { float s = 0; for (float v : proto) s += v * v; s = sqrtf(s) + 1e-6f;
      for (float& v : proto) v /= s; }

    // 3. Heatmap cosine + peak (tâm vật) bằng max-filter 7x7.
    std::vector<float> heat(WH);
    float hmax = 0;
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            float s = 0;
            for (int d = 0; d < D; ++d)
                s += nr[((size_t)y * W + x) * (size_t)D + d] * proto[d];
            heat[(size_t)y * W + x] = s;
            hmax = std::max(hmax, s);
        }
    struct peak { int x, y; };
    std::vector<peak> peaks;
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            float v = heat[(size_t)y * W + x];
            if (v < 0.55f * hmax) continue;
            bool is_max = true;
            for (int dy = -3; dy <= 3 && is_max; ++dy)
                for (int dx = -3; dx <= 3; ++dx) {
                    int qx = x + dx, qy = y + dy;
                    if (qx < 0 || qy < 0 || qx >= W || qy >= H) continue;
                    if (heat[(size_t)qy * W + qx] > v) { is_max = false; break; }
                }
            if (is_max) peaks.push_back({x, y});
        }
    if (peaks.empty()) {
        snprintf(app.status, sizeof(app.status), "Không thấy đỉnh nào trên heatmap.");
        return;
    }

    // 4. Watershed từ các peak (priority flood theo heat giảm dần).
    std::vector<int> comp(WH, -1);
    typedef std::pair<float, int> node;  // (heat, cell)
    std::priority_queue<node> pq;
    for (size_t i = 0; i < peaks.size(); ++i) {
        int id = peaks[i].y * W + peaks[i].x;
        comp[id] = (int)i;
        pq.push({heat[id], id});
    }
    const float flood_thr = 0.45f * hmax;
    const int dx4[4] = {1, -1, 0, 0}, dy4[4] = {0, 0, 1, -1};
    while (!pq.empty()) {
        node cur = pq.top(); pq.pop();
        int p = cur.second;
        int px = p % W, py = p / W;
        for (int k = 0; k < 4; ++k) {
            int qx = px + dx4[k], qy = py + dy4[k];
            if (qx < 0 || qy < 0 || qx >= W || qy >= H) continue;
            int q = qy * W + qx;
            if (comp[q] >= 0 || heat[q] < flood_thr) continue;
            comp[q] = comp[p];
            pq.push({heat[q], q});
        }
    }

    // 5. Cosine trung bình từng layer với mẫu + box từng layer.
    struct cand { edgetam_box box; float score; };
    std::vector<cand> cands;
    std::vector<float> lsum(D);
    for (size_t li = 0; li < peaks.size(); ++li) {
        std::fill(lsum.begin(), lsum.end(), 0.0f);
        int area = 0, x0 = W, y0 = H, x1 = -1, y1 = -1;
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x)
                if (comp[(size_t)y * W + x] == (int)li) {
                    for (int d = 0; d < D; ++d)
                        lsum[d] += nr[((size_t)y * W + x) * (size_t)D + d];
                    ++area;
                    x0 = std::min(x0, x); y0 = std::min(y0, y);
                    x1 = std::max(x1, x); y1 = std::max(y1, y);
                }
        if (area < 4) continue;
        float s = 0;
        for (float v : lsum) s += v * v;
        s = sqrtf(s) + 1e-6f;
        float cosv = 0;
        for (int d = 0; d < D; ++d) cosv += (lsum[d] / s) * proto[d];
        if (cosv <= 0.75f) continue;
        edgetam_box b;
        b.x0 = x0 * (float)app.frame.width / W;
        b.y0 = y0 * (float)app.frame.height / H;
        b.x1 = (x1 + 1) * (float)app.frame.width / W;
        b.y1 = (y1 + 1) * (float)app.frame.height / H;
        cands.push_back({b, cosv});
    }

    // 6. Gộp layer overlap thật + bỏ trùng mẫu/có sẵn + snap qua PVS.
    // Chỉ gộp khi giao nhau đáng kể (tránh dính chùm qua băng chuyền),
    // và kill box quá khổ so với mẫu.
    float exW = exemplar.x1 - exemplar.x0, exH = exemplar.y1 - exemplar.y0;
    float exA = exW * exH;
    bool merged = true;
    while (merged) {
        merged = false;
        for (size_t i = 0; i < cands.size() && !merged; ++i)
            for (size_t j = i + 1; j < cands.size() && !merged; ++j) {
                const edgetam_box& a = cands[i].box;
                const edgetam_box& b = cands[j].box;
                float ix0 = std::max(a.x0, b.x0), iy0 = std::max(a.y0, b.y0);
                float ix1 = std::min(a.x1, b.x1), iy1 = std::min(a.y1, b.y1);
                float inter = std::max(0.0f, ix1 - ix0) * std::max(0.0f, iy1 - iy0);
                float aA = (a.x1 - a.x0) * (a.y1 - a.y0);
                float bA = (b.x1 - b.x0) * (b.y1 - b.y0);
                float minA = std::min(aA, bA);
                if (minA > 0 && inter > 0.15f * minA) {
                    edgetam_box nb;
                    nb.x0 = std::min(a.x0, b.x0); nb.y0 = std::min(a.y0, b.y0);
                    nb.x1 = std::max(a.x1, b.x1); nb.y1 = std::max(a.y1, b.y1);
                    cands[i].box = nb;
                    cands[i].score = std::max(cands[i].score, cands[j].score);
                    cands.erase(cands.begin() + j);
                    merged = true;
                }
            }
    }
    int added = 0;
    for (const auto& c : cands) {
        float cA = (c.box.x1 - c.box.x0) * (c.box.y1 - c.box.y0);
        if (exA > 0 && cA > 4.0f * exA) continue;  // quá khổ -> bỏ
        if (box_iou(c.box, exemplar) > 0.5f) continue;
        bool dup = false;
        for (const auto& d : app.result.detections)
            if (box_iou(c.box, d.box) > 0.5f) { dup = true; break; }
        if (dup) continue;
        edgetam_pvs_params pvs;
        pvs.box = c.box;
        pvs.use_box = true;
        auto r = edgetam_segment_pvs(*app.state, *app.model, pvs);
        if (r.detections.empty()) continue;
        app.proposals.push_back({r.detections[0].box, r.detections[0].score});
        ++added;
    }
    // Keep heatmap/peaks/layers for the debug views.
    app.fheat = heat;
    app.fheat_w = W; app.fheat_h = H;
    app.fpeaks.clear();
    for (const auto& pk : peaks) app.fpeaks.push_back({pk.x, pk.y});
    app.flayers = comp;
    snprintf(app.status, sizeof(app.status),
             "Tìm thấy %d ứng viên giống mẫu — click box vàng để thêm, hoặc [Thêm tất cả].",
             added);
}

// Reset the tracker and re-register the current frame's boxes, so propagation
// can resume from a corrected frame. Later frames are invalidated.
static void reanchor_here(lapp_state& app) {
    if (!app.tracker_created) return;
    if (!app.has_cache[app.cur_idx] || app.results_cache[app.cur_idx].detections.empty()) {
        snprintf(app.status, sizeof(app.status), "No box on this frame to re-anchor.");
        return;
    }
    edgetam_result saved = app.results_cache[app.cur_idx];
    edgetam_tracker_reset(*app.tracker);
    // Fresh memory timeline starting at this frame: propagate once (empty),
    // then register each box. tracker.frame_index goes 0 -> 1.
    goto_frame(app, app.cur_idx, true);
    app.result = {};
    for (const auto& det : saved.detections) {
        edgetam_pvs_params pvs;
        pvs.box = det.box;
        pvs.use_box = true;
        pvs.multimask = false;
        int new_id = edgetam_tracker_add_instance(*app.tracker, *app.state, *app.model, pvs);
        if (new_id < 0) continue;
        auto r = edgetam_segment_pvs(*app.state, *app.model, pvs);
        if (!r.detections.empty()) {
            edgetam_detection nd = r.detections[0];
            nd.instance_id = new_id;
            nd.mask.instance_id = new_id;
            app.result.detections.push_back(std::move(nd));
        } else {
            edgetam_detection nd;
            nd.box = det.box;
            nd.score = 1.0f;
            nd.instance_id = new_id;
            app.result.detections.push_back(std::move(nd));
        }
    }
    app.results_cache[app.cur_idx] = app.result;
    app.has_cache[app.cur_idx] = 1;
    // Invalidate everything after this frame (stale predictions).
    for (int i = app.cur_idx + 1; i < (int)app.has_cache.size(); ++i) {
        app.has_cache[i] = 0;
        app.results_cache[i] = {};
    }
    app.max_reached = app.cur_idx;
    snprintf(app.status, sizeof(app.status),
             "Re-anchored %d box(es) on %s. Press Propagate all to continue.",
             (int)app.result.detections.size(),
             stem_of(app.image_paths[app.cur_idx]).c_str());
}

static int export_yolo(const lapp_state& app) {
    mkdir(app.out_dir.c_str(), 0755);  // ignore EEXIST
    int n_files = 0;
    for (int i = 0; i < (int)app.image_paths.size(); ++i) {
        if (!app.has_cache[i]) continue;
        int W = app.frame_w[i], H = app.frame_h[i];
        if (W <= 0 || H <= 0) continue;
        std::string out = app.out_dir;
        if (!out.empty() && out.back() != '/') out += '/';
        out += app.image_stems[i] + ".txt";
        FILE* f = fopen(out.c_str(), "w");
        if (!f) {
            fprintf(stderr, "export_yolo: cannot write '%s': %s\n",
                    out.c_str(), strerror(errno));
            continue;
        }
        for (const auto& det : app.results_cache[i].detections) {
            float x0 = std::max(0.0f, std::min((float)W, det.box.x0));
            float y0 = std::max(0.0f, std::min((float)H, det.box.y0));
            float x1 = std::max(0.0f, std::min((float)W, det.box.x1));
            float y1 = std::max(0.0f, std::min((float)H, det.box.y1));
            if (x1 <= x0 || y1 <= y0) continue;
            float cx = (x0 + x1) * 0.5f / W;
            float cy = (y0 + y1) * 0.5f / H;
            float w = (x1 - x0) / W;
            float h = (y1 - y0) / H;
            fprintf(f, "%d %.6f %.6f %.6f %.6f\n", app.class_id, cx, cy, w, h);
        }
        fclose(f);
        ++n_files;
    }
    return n_files;
}

// ── Main ─────────────────────────────────────────────────────────────────────

int main(int argc, char** argv) {
    lapp_state app;
    app.params.n_threads = 4;
    app.params.use_gpu = true;
    std::string images_dir = "dataset";

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) {
            app.params.model_path = argv[++i];
        } else if (strcmp(argv[i], "--images-dir") == 0 && i + 1 < argc) {
            images_dir = argv[++i];
        } else if (strcmp(argv[i], "--out-dir") == 0 && i + 1 < argc) {
            app.out_dir = argv[++i];
        } else if (strcmp(argv[i], "--class-id") == 0 && i + 1 < argc) {
            app.class_id = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            app.params.n_threads = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--no-gpu") == 0) {
            app.params.use_gpu = false;
        } else if (strcmp(argv[i], "--help") == 0) {
            fprintf(stderr,
                "Usage: %s --model <path.ggml> --images-dir <dir>\n"
                "          [--out-dir labels] [--class-id 0] [--threads N] [--no-gpu]\n",
                argv[0]);
            return 0;
        }
    }
    if (app.params.model_path.empty()) {
        fprintf(stderr, "Error: --model is required.\n");
        return 1;
    }

    app.image_paths = list_images_sorted(images_dir);
    if (app.image_paths.empty()) {
        fprintf(stderr, "Error: no images found in '%s'.\n", images_dir.c_str());
        return 1;
    }
    {
        int n = (int)app.image_paths.size();
        app.image_stems.reserve(n);
        for (const auto& p : app.image_paths) app.image_stems.push_back(stem_of(p));
        app.results_cache.resize(n);
        app.has_cache.assign(n, 0);
        app.frame_w.assign(n, 0);
        app.frame_h.assign(n, 0);
    }
    fprintf(stderr, "Found %d images in '%s'.\n",
            (int)app.image_paths.size(), images_dir.c_str());

    // ── Init SDL2 + OpenGL ───────────────────────────────────────────────────
    if (SDL_Init(SDL_INIT_VIDEO | SDL_INIT_TIMER) != 0) {
        fprintf(stderr, "SDL_Init failed: %s\n", SDL_GetError());
        return 1;
    }
#ifdef __APPLE__
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_FLAGS, SDL_GL_CONTEXT_FORWARD_COMPATIBLE_FLAG);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_PROFILE_MASK, SDL_GL_CONTEXT_PROFILE_CORE);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 3);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 2);
    const char* glsl_version = "#version 150";
#else
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 3);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 0);
    const char* glsl_version = "#version 130";
#endif

    SDL_Window* window = SDL_CreateWindow(
        ("edgetam_label — " + images_dir).c_str(),
        SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED,
        1280, 800, SDL_WINDOW_OPENGL | SDL_WINDOW_RESIZABLE | SDL_WINDOW_ALLOW_HIGHDPI);
    if (!window) {
        fprintf(stderr, "SDL_CreateWindow failed: %s\n", SDL_GetError());
        return 1;
    }
    SDL_GLContext gl_ctx = SDL_GL_CreateContext(window);
    SDL_GL_MakeCurrent(window, gl_ctx);
    SDL_GL_SetSwapInterval(1);

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    ImGui::StyleColorsDark();
    apply_theme();
    ImGui_ImplSDL2_InitForOpenGL(window, gl_ctx);
    ImGui_ImplOpenGL3_Init(glsl_version);

    // ── Load model ───────────────────────────────────────────────────────────
    fprintf(stderr, "Loading model: %s\n", app.params.model_path.c_str());
    app.model = edgetam_load_model(app.params);
    if (!app.model) {
        fprintf(stderr, "Failed to load model.\n");
        return 1;
    }
    app.state = edgetam_create_state(*app.model, app.params);
    if (!app.state) {
        fprintf(stderr, "Failed to create state.\n");
        return 1;
    }
    create_tracker(app);
    if (!app.tracker_created) {
        fprintf(stderr, "Failed to create tracker.\n");
        return 1;
    }

    goto_frame(app, 0, true);  // encode first frame (empty, fi=0)

    std::vector<uint8_t> overlay_buf;
    bool running = true;
    while (running) {
        SDL_Event event;
        while (SDL_PollEvent(&event)) {
            ImGui_ImplSDL2_ProcessEvent(&event);
            if (event.type == SDL_QUIT) running = false;
            if (event.type == SDL_WINDOWEVENT &&
                event.window.event == SDL_WINDOWEVENT_CLOSE) running = false;
            if (event.type == SDL_KEYDOWN && !io.WantCaptureKeyboard) {
                if (event.key.keysym.sym == SDLK_RIGHT) step_next(app);
                else if (event.key.keysym.sym == SDLK_LEFT && app.cur_idx > 0)
                    goto_frame(app, app.cur_idx - 1, false);
            }
        }

        // Auto-propagate: one frame per UI tick keeps the UI responsive.
        if (app.auto_run) {
            if (app.cur_idx + 1 < (int)app.image_paths.size()) step_next(app);
            else {
                app.auto_run = false;
                snprintf(app.status, sizeof(app.status), "Done: %d/%d labeled. Export YOLO when ready.",
                         app.max_reached + 1, (int)app.image_paths.size());
            }
        }

        ImGui_ImplOpenGL3_NewFrame();
        ImGui_ImplSDL2_NewFrame();
        ImGui::NewFrame();

        int win_w, win_h;
        SDL_GetWindowSize(window, &win_w, &win_h);
        ImGui::SetNextWindowPos(ImVec2(0, 0));
        ImGui::SetNextWindowSize(ImVec2((float)win_w, (float)win_h));
        ImGui::Begin("edgetam_label", nullptr,
                     ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize |
                     ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoCollapse |
                     ImGuiWindowFlags_NoBringToFrontOnFocus);

        // ── Top bar ──────────────────────────────────────────────────────────
        if (ImGui::Button(app.auto_run ? "Stop" : "Propagate all")) {
            if (app.cur_idx + 1 < (int)app.image_paths.size())
                app.auto_run = !app.auto_run;
        }
        ImGui::SameLine();
        if (ImGui::Button("Next >>")) step_next(app);
        ImGui::SameLine();
        if (ImGui::Button("<< Prev") && app.cur_idx > 0)
            goto_frame(app, app.cur_idx - 1, false);
        ImGui::SameLine();
        if (ImGui::Button("Re-anchor here")) reanchor_here(app);
        ImGui::SameLine();
        if (ImGui::Button("Tim vat giong nhau")) find_similar_same_image(app);
        ImGui::SameLine();
        if (ImGui::Button("Them tat ca")) {
            for (const auto& pr : app.proposals) add_box_frontier(app, pr.first);
            app.proposals.clear();
        }
        ImGui::SameLine();
        if (ImGui::Button("Xoa goi y")) {
            app.proposals.clear();
            snprintf(app.status, sizeof(app.status), "Cleared proposals.");
        }
        ImGui::SameLine();
        if (ImGui::Button("Reset all")) {
            app.auto_run = false;
            app.tracker.reset();  // recreate so a new text prompt applies
            create_tracker(app);
            app.proposals.clear();
            std::fill(app.has_cache.begin(), app.has_cache.end(), 0);
            app.results_cache.assign(app.image_paths.size(), {});
            app.max_reached = -1;
            if (app.tracker_created) goto_frame(app, 0, true);
            snprintf(app.status, sizeof(app.status), "Reset. Draw a box on the first frame.");
        }
        // Row 2: export + view toggles (own line so nothing is clipped).
        if (ImGui::Button("Export YOLO")) {
            int n = export_yolo(app);
            snprintf(app.status, sizeof(app.status), "Exported %d label files to '%s/'.",
                     n, app.out_dir.c_str());
        }
        ImGui::SameLine();
        ImGui::SetNextItemWidth(80);
        ImGui::InputInt("class", &app.class_id);
        ImGui::SameLine();
        ImGui::Checkbox("masks", &app.show_masks);
        ImGui::SameLine();
        ImGui::Checkbox("slic", &app.show_slic);
        ImGui::SameLine();
        ImGui::Checkbox("peak", &app.show_heat);
        ImGui::SameLine();
        ImGui::Checkbox("layers", &app.show_layers);

        ImGui::Text("Image: %s  [%d/%d]   Boxes: %d   Frontier: %d/%d",
                    app.image_paths.empty() ? "-" : stem_of(app.image_paths[app.cur_idx]).c_str(),
                    app.cur_idx + 1, (int)app.image_paths.size(),
                    (int)app.result.detections.size(),
                    app.max_reached + 1, (int)app.image_paths.size());

        // ── Canvas ───────────────────────────────────────────────────────────
        ImVec2 avail = ImGui::GetContentRegionAvail();
        float panel_h = 96.0f;
        float canvas_max_h = avail.y - panel_h;
        float canvas_max_w = avail.x;

        if (!app.frame.data.empty()) {
            build_frame_overlay(app, overlay_buf);
            app.tex_frame = upload_texture(overlay_buf.data(),
                                           app.frame.width, app.frame.height,
                                           4, app.tex_frame);

            float iw = (float)app.frame.width;
            float ih = (float)app.frame.height;
            float scale = std::min(canvas_max_w / iw, canvas_max_h / ih);
            float dw = iw * scale;
            float dh = ih * scale;

            ImVec2 pos = ImGui::GetCursorScreenPos();
            float offset_x = (canvas_max_w - dw) * 0.5f;
            pos.x += offset_x;

            app.canvas_x = pos.x;
            app.canvas_y = pos.y;
            app.canvas_w = dw;
            app.canvas_h = dh;

            ImGui::SetCursorScreenPos(pos);
            ImGui::InvisibleButton("canvas", ImVec2(dw, dh));
            bool canvas_hovered = ImGui::IsItemHovered();

            if (canvas_hovered) {
                float mx = io.MousePos.x, my = io.MousePos.y;
                float ix, iy;
                if (ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
                    if (screen_to_image(app, mx, my, ix, iy)) {
                        app.dragging = true;
                        app.drag_x0 = ix;
                        app.drag_y0 = iy;
                    }
                }
            }

            if (app.dragging && ImGui::IsMouseReleased(ImGuiMouseButton_Left)) {
                float mx = io.MousePos.x, my = io.MousePos.y;
                float ix, iy;
                if (screen_to_image(app, mx, my, ix, iy)) {
                    float dx = ix - app.drag_x0;
                    float dy = iy - app.drag_y0;
                    if (dx*dx + dy*dy > 25.0f) {
                        edgetam_box b;
                        b.x0 = std::min(app.drag_x0, ix);
                        b.y0 = std::min(app.drag_y0, iy);
                        b.x1 = std::max(app.drag_x0, ix);
                        b.y1 = std::max(app.drag_y0, iy);
                        if (app.cur_idx < app.max_reached)
                            overwrite_box_manual(app, b);  // fixing an old frame
                        else
                            add_box_frontier(app, b);      // annotating the frontier
                    } else {
                        // Click (no drag): confirm a same-image proposal if hit.
                        for (size_t pi = 0; pi < app.proposals.size(); ++pi) {
                            const edgetam_box& pb = app.proposals[pi].first;
                            if (ix >= pb.x0 && ix <= pb.x1 && iy >= pb.y0 && iy <= pb.y1) {
                                edgetam_box confirmed = pb;
                                app.proposals.erase(app.proposals.begin() + pi);
                                add_box_frontier(app, confirmed);
                                break;
                            }
                        }
                    }
                }
                app.dragging = false;
            }

            ImDrawList* dl = ImGui::GetWindowDrawList();
            dl->AddImage((ImTextureID)(intptr_t)app.tex_frame,
                         ImVec2(pos.x, pos.y),
                         ImVec2(pos.x + dw, pos.y + dh));
            for (size_t d = 0; d < app.result.detections.size(); ++d) {
                const auto& det = app.result.detections[d];
                int ci = det.instance_id > 0 ? (det.instance_id - 1) % N_COLORS : (int)(d % N_COLORS);
                const float* c = INSTANCE_COLORS[ci];
                ImU32 col = IM_COL32((int)(c[0]*255), (int)(c[1]*255),
                                     (int)(c[2]*255), 200);
                float sx0 = app.canvas_x + det.box.x0 / iw * dw;
                float sy0 = app.canvas_y + det.box.y0 / ih * dh;
                float sx1 = app.canvas_x + det.box.x1 / iw * dw;
                float sy1 = app.canvas_y + det.box.y1 / ih * dh;
                dl->AddRect(ImVec2(sx0, sy0), ImVec2(sx1, sy1), col, 0, 0, 2);
                char label[64];
                snprintf(label, sizeof(label), "#%d %.2f", det.instance_id, det.score);
                dl->AddText(ImVec2(sx0 + 2, sy0 - 14), col, label);
            }
            for (size_t p = 0; p < app.proposals.size(); ++p) {
                const edgetam_box& pb = app.proposals[p].first;
                float sx0 = app.canvas_x + pb.x0 / iw * dw;
                float sy0 = app.canvas_y + pb.y0 / ih * dh;
                float sx1 = app.canvas_x + pb.x1 / iw * dw;
                float sy1 = app.canvas_y + pb.y1 / ih * dh;
                dl->AddRect(ImVec2(sx0, sy0), ImVec2(sx1, sy1),
                            IM_COL32(255, 255, 0, 220), 0, 0, 2);
                char plabel[64];
                snprintf(plabel, sizeof(plabel), "?%.2f click de them", app.proposals[p].second);
                dl->AddText(ImVec2(sx0 + 2, sy0 - 14), IM_COL32(255, 255, 0, 220), plabel);
            }
            if (app.dragging) {
                float dix, diy;
                if (screen_to_image(app, io.MousePos.x, io.MousePos.y, dix, diy)) {
                    float sx0 = app.canvas_x + app.drag_x0 / iw * dw;
                    float sy0 = app.canvas_y + app.drag_y0 / ih * dh;
                    float sx1 = app.canvas_x + dix / iw * dw;
                    float sy1 = app.canvas_y + diy / ih * dh;
                    dl->AddRect(ImVec2(sx0, sy0), ImVec2(sx1, sy1),
                                IM_COL32(255, 255, 0, 180), 0, 0, 2);
                }
            }
        }

        // ── Bottom panel ─────────────────────────────────────────────────────
        ImGui::SetCursorPosY((float)win_h - panel_h);
        ImGui::Separator();
        ImGui::Text("Out: %s/   <-/-> : Prev/Next", app.out_dir.c_str());
        ImGui::TextColored(ImVec4(0.5f, 0.5f, 0.5f, 1.0f),
            "Drag a box on the frontier frame to add instance | "
            "Tim vat giong nhau: peak+watershed find similar, click yellow to confirm");
        ImGui::TextColored(ImVec4(0.6f, 0.8f, 1.0f, 1.0f), "%s", app.status);

        ImGui::End();

        ImGui::Render();
        int fb_w, fb_h;
        SDL_GL_GetDrawableSize(window, &fb_w, &fb_h);
        glViewport(0, 0, fb_w, fb_h);
        glClearColor(0.1f, 0.1f, 0.1f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);
        ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
        SDL_GL_SwapWindow(window);
    }

    if (app.tex_frame) glDeleteTextures(1, &app.tex_frame);

    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplSDL2_Shutdown();
    ImGui::DestroyContext();

    SDL_GL_DeleteContext(gl_ctx);
    SDL_DestroyWindow(window);
    SDL_Quit();

    return 0;
}
