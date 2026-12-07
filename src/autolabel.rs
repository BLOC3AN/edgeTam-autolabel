use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, VecDeque};
use std::time::{Duration, Instant};

use candle_core::Tensor;
use image::imageops::FilterType;
use image::DynamicImage;
use serde::{Deserialize, Serialize};
use tracing::{debug, info};

use crate::dinov3::{DinoV3PoolMode, DinoV3VitS16};
use crate::engine::EdgeTamEngine;
use crate::error::{EdgeTamError, Result};
use crate::osnet::{MaskCropper, OsNetInt8};
use crate::similar::SimilarFinder;
use crate::slic::{SlicParams, SlicSegmenter};
use crate::types::{BoundingBox, Detection, Mask, Point, PvsParams};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AutoLabelParams {
    // ── Layer 1: High-recall proposal thresholds ─────────────────────────
    pub peak_ratio: f32,
    pub flood_ratio: f32,
    pub l1_min_fpn_cosine: f32,
    pub l1_min_area_ratio: f32,
    pub l1_max_area_ratio: f32,
    pub l1_max_candidates: usize,

    // ── Background contrast (Multi-Prototype Background Bank) ────────────
    pub bg_num_prototypes: usize,
    pub bg_fg_exclude_cosine: f32,
    pub l1_min_fg_bg_margin: f32,
    pub l2_min_fg_bg_margin: f32,

    // ── Adaptive SAHI, Bilateral Mean-Shift & SLIC-Guided Snapping ───────
    pub sahi_auto: bool,
    pub sahi_force: bool,
    pub sahi_grid: usize,
    pub use_meanshift: bool,
    pub slic_guided: bool,
    pub slic_num_superpixels: usize,

    // ── Layer 2: Strict ref verification & tight-box refinement ──────────
    pub l2_min_fpn_cosine: f32,
    pub l2_min_reid_cosine: f32,
    pub l2_accept_threshold: f32,
    pub l2_relative_margin: f32,
    pub min_iou_score: f32,
    pub min_obj_score: f32,
    pub nms_iou_threshold: f32,
    pub w_fpn: f32,
    pub w_reid: f32,
    pub w_scale: f32,

    // ── BBox Tightening & Layer 3: Crop-level DINOv3 verification ────────
    pub bbox_tighten: bool,
    pub bbox_trim_density: f32,
    pub l3_crop_verify: bool,
    pub l3_min_crop_cosine: f32,
    pub l3_crop_input_size: usize,
    pub w_crop: f32,
}

impl Default for AutoLabelParams {
    fn default() -> Self {
        Self {
            // Layer 1: wide open for high recall across all frames (supports multi-instance)
            peak_ratio: 0.55,
            flood_ratio: 0.50,
            l1_min_fpn_cosine: 0.45,
            l1_min_area_ratio: 0.25,
            l1_max_area_ratio: 5.0,
            l1_max_candidates: 24,

            // Multi-Prototype Background Bank & Contrastive Margin
            bg_num_prototypes: 8,
            bg_fg_exclude_cosine: 0.72,
            l1_min_fg_bg_margin: 0.025,
            l2_min_fg_bg_margin: 0.04,

            // Adaptive SAHI (triggers when exemplar < 5 cells) + Bilateral Mean-Shift + SLIC snapping
            sahi_auto: true,
            sahi_force: false,
            sahi_grid: 2,
            use_meanshift: true,
            slic_guided: true,
            slic_num_superpixels: 400,

            // Layer 2: strict verification against original ref exemplar
            l2_min_fpn_cosine: 0.55,
            l2_min_reid_cosine: 0.52,
            l2_accept_threshold: 0.65,
            l2_relative_margin: 0.18,
            min_iou_score: 0.45,
            min_obj_score: 0.35,
            nms_iou_threshold: 0.40,
            w_fpn: 0.50,
            w_reid: 0.35,
            w_scale: 0.15,

            // BBox Tightening & Layer 3: Crop-level DINOv3 verification
            bbox_tighten: true,
            bbox_trim_density: 0.12,
            l3_crop_verify: true,
            l3_min_crop_cosine: 0.58,
            l3_crop_input_size: 224,
            w_crop: 0.35,
        }
    }
}

/// Named parameter presets for common inference regimes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AutoLabelPreset {
    Default,
    Occlusion,
}

/// Optional partial overrides for `AutoLabelParams` (applied per-request without mutating session state).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AutoLabelParamsOverride {
    pub l2_min_fpn_cosine: Option<f32>,
    pub l2_min_reid_cosine: Option<f32>,
    pub l2_accept_threshold: Option<f32>,
    pub l2_relative_margin: Option<f32>,
    pub l2_min_fg_bg_margin: Option<f32>,
    pub min_iou_score: Option<f32>,
    pub min_obj_score: Option<f32>,
    pub nms_iou_threshold: Option<f32>,
    pub w_fpn: Option<f32>,
    pub w_reid: Option<f32>,
    pub w_scale: Option<f32>,
    pub sahi_auto: Option<bool>,
    pub sahi_force: Option<bool>,
    pub sahi_grid: Option<usize>,
    pub bbox_tighten: Option<bool>,
    pub bbox_trim_density: Option<f32>,
    pub l3_crop_verify: Option<bool>,
    pub l3_min_crop_cosine: Option<f32>,
    pub l3_crop_input_size: Option<usize>,
    pub w_crop: Option<f32>,
}

impl AutoLabelParams {
    /// Construct parameters initialized for the given preset.
    pub fn from_preset(preset: AutoLabelPreset) -> Self {
        let mut params = Self::default();
        params.apply_preset(preset);
        params
    }

    /// Apply a named preset in-place.
    pub fn apply_preset(&mut self, preset: AutoLabelPreset) {
        match preset {
            AutoLabelPreset::Default => {
                let d = Self::default();
                self.l2_relative_margin = d.l2_relative_margin;
                self.l2_min_reid_cosine = d.l2_min_reid_cosine;
                self.l2_accept_threshold = d.l2_accept_threshold;
                self.w_fpn = d.w_fpn;
                self.w_reid = d.w_reid;
                self.w_scale = d.w_scale;
                self.l3_min_crop_cosine = d.l3_min_crop_cosine;
            }
            AutoLabelPreset::Occlusion => {
                self.l2_relative_margin = 0.20;
                self.l2_min_reid_cosine = 0.48;
                self.l2_accept_threshold = 0.62;
                self.w_fpn = 0.55;
                self.w_reid = 0.35;
                self.w_scale = 0.10;
                self.l3_min_crop_cosine = 0.52;
            }
        }
    }

    /// Apply any explicitly set fields from `ov` in-place.
    pub fn apply_override(&mut self, ov: &AutoLabelParamsOverride) {
        if let Some(v) = ov.l2_min_fpn_cosine {
            self.l2_min_fpn_cosine = v;
        }
        if let Some(v) = ov.l2_min_reid_cosine {
            self.l2_min_reid_cosine = v;
        }
        if let Some(v) = ov.l2_accept_threshold {
            self.l2_accept_threshold = v;
        }
        if let Some(v) = ov.l2_relative_margin {
            self.l2_relative_margin = v;
        }
        if let Some(v) = ov.l2_min_fg_bg_margin {
            self.l2_min_fg_bg_margin = v;
        }
        if let Some(v) = ov.min_iou_score {
            self.min_iou_score = v;
        }
        if let Some(v) = ov.min_obj_score {
            self.min_obj_score = v;
        }
        if let Some(v) = ov.nms_iou_threshold {
            self.nms_iou_threshold = v;
        }
        if let Some(v) = ov.w_fpn {
            self.w_fpn = v;
        }
        if let Some(v) = ov.w_reid {
            self.w_reid = v;
        }
        if let Some(v) = ov.w_scale {
            self.w_scale = v;
        }
        if let Some(v) = ov.sahi_auto {
            self.sahi_auto = v;
        }
        if let Some(v) = ov.sahi_force {
            self.sahi_force = v;
        }
        if let Some(v) = ov.sahi_grid {
            self.sahi_grid = v;
        }
        if let Some(v) = ov.bbox_tighten {
            self.bbox_tighten = v;
        }
        if let Some(v) = ov.bbox_trim_density {
            self.bbox_trim_density = v;
        }
        if let Some(v) = ov.l3_crop_verify {
            self.l3_crop_verify = v;
        }
        if let Some(v) = ov.l3_min_crop_cosine {
            self.l3_min_crop_cosine = v;
        }
        if let Some(v) = ov.l3_crop_input_size {
            self.l3_crop_input_size = v;
        }
        if let Some(v) = ov.w_crop {
            self.w_crop = v;
        }
    }

    /// Return an effective copy of `self` with optional `preset` and `override` applied.
    pub fn resolve_effective(
        &self,
        preset: Option<AutoLabelPreset>,
        ov: Option<&AutoLabelParamsOverride>,
    ) -> Self {
        let mut eff = self.clone();
        if let Some(p) = preset {
            eff.apply_preset(p);
        }
        if let Some(o) = ov {
            eff.apply_override(o);
        }
        eff
    }
}

#[derive(Debug, Clone)]
pub struct EnrollExemplar {
    pub object_id: usize,
    pub bbox: BoundingBox,
    pub pos_points: Vec<Point>,
    pub neg_points: Vec<Point>,
}

#[derive(Debug, Clone)]
pub struct ExemplarSignature {
    pub proto_fpn: Vec<f32>,
    pub bg_protos: Vec<Vec<f32>>,
    pub proto_reid: Vec<f32>,
    pub proto_dino_crop: Option<Vec<f32>>,
    pub area_norm: f32,
    pub w_norm: f32,
    pub h_norm: f32,
    pub ref_w_px: f32,
    pub ref_h_px: f32,
}

#[derive(Debug, Clone, Serialize)]
pub struct AutoLabelMatch {
    pub object_id: usize,
    pub detection: Detection,
    pub s_fpn: f32,
    pub s_bg: f32,
    pub s_reid: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub s_crop: Option<f32>,
    pub s_final: f32,
}

#[derive(Debug, Clone, Copy)]
struct HeapNode {
    heat: f32,
    cell: usize,
}
impl PartialEq for HeapNode {
    fn eq(&self, other: &Self) -> bool {
        self.heat == other.heat && self.cell == other.cell
    }
}
impl Eq for HeapNode {}
impl PartialOrd for HeapNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for HeapNode {
    fn cmp(&self, other: &Self) -> Ordering {
        self.heat
            .total_cmp(&other.heat)
            .then_with(|| self.cell.cmp(&other.cell))
    }
}

/// 2-Layer One-Shot AutoLabeler:
/// - Layer 1: High-recall dynamic-peak + watershed proposals + coarse PVS snap.
/// - Layer 2: Tight-box PVS refinement (largest component + centroid) + strict OSNet/FPN ref verification.
#[derive(Debug)]
pub struct OneShotAutoLabeler {
    pub params: AutoLabelParams,
    pub gallery: Vec<ExemplarSignature>,
}

impl OneShotAutoLabeler {
    pub fn new(params: AutoLabelParams) -> Self {
        Self {
            params,
            gallery: Vec::new(),
        }
    }

    pub fn reset(&mut self) {
        self.gallery.clear();
    }

    fn normalized_fpn_grid(feat_bchw: &Tensor) -> Result<(Vec<f32>, usize, usize, usize)> {
        let (b, d, h, w) = feat_bchw.dims4()?;
        if b != 1 || d == 0 || h == 0 || w == 0 {
            return Err(EdgeTamError::InvalidState(format!(
                "invalid FPN shape: [{b}, {d}, {h}, {w}]"
            )));
        }
        let raw = feat_bchw
            .squeeze(0)?
            .permute((1, 2, 0))?
            .contiguous()?
            .flatten_all()?
            .to_vec1::<f32>()?;

        let wh = w * h;
        let mut nr = vec![0.0f32; wh * d];
        for idx in 0..wh {
            let off = idx * d;
            let sq: f32 = raw[off..off + d].iter().map(|&v| v * v).sum();
            let inv = 1.0 / (sq.sqrt() + 1e-6);
            for c in 0..d {
                nr[off + c] = raw[off + c] * inv;
            }
        }
        Ok((nr, d, h, w))
    }

    /// Map binary mask (`mask_w x mask_h`) onto FPN feature grid `(w x h)` and pool L2-normalized prototype.
    pub fn mask_mapped_fpn_proto(
        nr: &[f32],
        d: usize,
        h: usize,
        w: usize,
        mask_data: &[u8],
        mask_w: u32,
        mask_h: u32,
        fallback_bbox_norm: Option<&BoundingBox>,
    ) -> Vec<f32> {
        let mut proto = vec![0.0f32; d];
        let mut cnt = 0usize;

        for gy in 0..h {
            let my = (((gy as f32 + 0.5) / h as f32) * mask_h as f32)
                .floor()
                .clamp(0.0, (mask_h - 1) as f32) as usize;
            for gx in 0..w {
                let mx = (((gx as f32 + 0.5) / w as f32) * mask_w as f32)
                    .floor()
                    .clamp(0.0, (mask_w - 1) as f32) as usize;
                if mask_data[my * mask_w as usize + mx] > 0 {
                    let off = (gy * w + gx) * d;
                    for c in 0..d {
                        proto[c] += nr[off + c];
                    }
                    cnt += 1;
                }
            }
        }

        if cnt == 0 {
            if let Some(b) = fallback_bbox_norm {
                let gx0 = ((b.x0 * w as f32) as isize).clamp(0, w as isize - 1) as usize;
                let gy0 = ((b.y0 * h as f32) as isize).clamp(0, h as isize - 1) as usize;
                let gx1 = ((b.x1 * w as f32) as isize).clamp(0, w as isize - 1) as usize;
                let gy1 = ((b.y1 * h as f32) as isize).clamp(0, h as isize - 1) as usize;
                for gy in gy0..=gy1 {
                    for gx in gx0..=gx1 {
                        let off = (gy * w + gx) * d;
                        for c in 0..d {
                            proto[c] += nr[off + c];
                        }
                        cnt += 1;
                    }
                }
            }
        }

        if cnt > 0 {
            let norm = proto.iter().map(|&v| v * v).sum::<f32>().sqrt() + 1e-6;
            for v in &mut proto {
                *v /= norm;
            }
        }
        proto
    }

    fn cosine(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
    }

    /// Maximum cosine similarity between `vec` and any prototype in the background bank.
    pub fn max_bg_cosine(vec: &[f32], bg_protos: &[Vec<f32>]) -> f32 {
        if bg_protos.is_empty() {
            return 0.0;
        }
        bg_protos
            .iter()
            .map(|bg| Self::cosine(vec, bg))
            .fold(f32::NEG_INFINITY, f32::max)
    }

    /// Extract a diverse Multi-Prototype Background Bank (`k` L2-normalized centroids) from all
    /// dense feature grid cells outside the dilated exemplar region, filtering out cells that are
    /// too similar to `proto_fg` (protects against same-class co-occurrence on the reference image).
    pub fn extract_bg_prototypes(
        nr: &[f32],
        d: usize,
        h: usize,
        w: usize,
        mask_data: &[u8],
        mask_w: u32,
        mask_h: u32,
        fg_box_norm: &BoundingBox,
        proto_fg: &[f32],
        num_prototypes: usize,
        fg_exclude_cosine: f32,
    ) -> Vec<Vec<f32>> {
        if num_prototypes == 0 || d == 0 || h == 0 || w == 0 {
            return Vec::new();
        }

        // Pad exemplar bbox by 1 grid cell to avoid transition boundary pixels.
        let gx0 = ((fg_box_norm.x0 * w as f32).floor() as isize - 1).clamp(0, w as isize);
        let gy0 = ((fg_box_norm.y0 * h as f32).floor() as isize - 1).clamp(0, h as isize);
        let gx1 = ((fg_box_norm.x1 * w as f32).ceil() as isize + 1).clamp(0, w as isize);
        let gy1 = ((fg_box_norm.y1 * h as f32).ceil() as isize + 1).clamp(0, h as isize);

        let mut bg_indices: Vec<usize> = Vec::with_capacity(w * h);
        for gy in 0..h {
            let my = (((gy as f32 + 0.5) / h as f32) * mask_h as f32)
                .floor()
                .clamp(0.0, (mask_h - 1) as f32) as usize;
            for gx in 0..w {
                let in_padded_box = (gx as isize) >= gx0
                    && (gx as isize) < gx1
                    && (gy as isize) >= gy0
                    && (gy as isize) < gy1;
                if in_padded_box {
                    continue;
                }
                let mx = (((gx as f32 + 0.5) / w as f32) * mask_w as f32)
                    .floor()
                    .clamp(0.0, (mask_w - 1) as f32) as usize;
                if mask_data[my * mask_w as usize + mx] > 0 {
                    continue;
                }
                let idx = gy * w + gx;
                let off = idx * d;
                let cos_fg = Self::cosine(&nr[off..off + d], proto_fg);
                if cos_fg > fg_exclude_cosine {
                    continue;
                }
                bg_indices.push(idx);
            }
        }

        // Edge case: exemplar fills almost the entire frame -> skip background bank.
        if bg_indices.len() < 16 {
            return Vec::new();
        }

        let k = num_prototypes.min(bg_indices.len());
        // 1) Farthest-Point Sampling in cosine distance to seed diverse background materials.
        let mut centroids: Vec<Vec<f32>> = Vec::with_capacity(k);
        let first_off = bg_indices[0] * d;
        centroids.push(nr[first_off..first_off + d].to_vec());

        let mut min_dist = vec![f32::INFINITY; bg_indices.len()];
        for _ in 1..k {
            let last = centroids.last().unwrap();
            let mut farthest_i = 0usize;
            let mut farthest_d = f32::NEG_INFINITY;
            for (i, &cell_idx) in bg_indices.iter().enumerate() {
                let off = cell_idx * d;
                let dist = 1.0 - Self::cosine(&nr[off..off + d], last);
                if dist < min_dist[i] {
                    min_dist[i] = dist;
                }
                if min_dist[i] > farthest_d {
                    farthest_d = min_dist[i];
                    farthest_i = i;
                }
            }
            let off = bg_indices[farthest_i] * d;
            centroids.push(nr[off..off + d].to_vec());
        }

        // 2) 3 iterations of spherical K-Means refinement.
        let mut sums = vec![vec![0.0f32; d]; k];
        let mut counts = vec![0usize; k];
        for _ in 0..3 {
            for s in &mut sums {
                s.fill(0.0);
            }
            counts.fill(0);

            for &cell_idx in &bg_indices {
                let off = cell_idx * d;
                let cell = &nr[off..off + d];
                let mut best_c = 0usize;
                let mut best_sim = f32::NEG_INFINITY;
                for (ci, cent) in centroids.iter().enumerate() {
                    let sim = Self::cosine(cell, cent);
                    if sim > best_sim {
                        best_sim = sim;
                        best_c = ci;
                    }
                }
                for j in 0..d {
                    sums[best_c][j] += cell[j];
                }
                counts[best_c] += 1;
            }

            for ci in 0..k {
                if counts[ci] == 0 {
                    continue;
                }
                let norm = sums[ci].iter().map(|&v| v * v).sum::<f32>().sqrt() + 1e-6;
                for j in 0..d {
                    centroids[ci][j] = sums[ci][j] / norm;
                }
            }
        }

        centroids
    }

    /// Keep only the largest foreground connected component in `mask` and return its tight bbox + centroid.
    fn keep_largest_component(mask: &mut [u8], w: usize, h: usize) -> (BoundingBox, Option<(f32, f32)>) {
        let mut visited = vec![false; w * h];
        let mut best_comp: Vec<usize> = Vec::new();
        let mut queue = Vec::new();

        for start in 0..(w * h) {
            if visited[start] || mask[start] == 0 {
                continue;
            }
            visited[start] = true;
            queue.clear();
            queue.push(start);
            let mut head = 0;
            while head < queue.len() {
                let idx = queue[head];
                head += 1;
                let x = idx % w;
                let y = idx / w;
                let nbrs = [
                    (x > 0).then(|| idx - 1),
                    (x + 1 < w).then(|| idx + 1),
                    (y > 0).then(|| idx - w),
                    (y + 1 < h).then(|| idx + w),
                ];
                for n in nbrs.into_iter().flatten() {
                    if !visited[n] && mask[n] > 0 {
                        visited[n] = true;
                        queue.push(n);
                    }
                }
            }
            if queue.len() > best_comp.len() {
                best_comp = queue.clone();
            }
        }

        mask.fill(0);
        if best_comp.is_empty() {
            return (BoundingBox::default(), None);
        }

        let (mut min_x, mut min_y, mut max_x, mut max_y) = (w, h, 0usize, 0usize);
        let (mut sum_x, mut sum_y) = (0.0f64, 0.0f64);
        for &idx in &best_comp {
            mask[idx] = 255;
            let x = idx % w;
            let y = idx / w;
            min_x = min_x.min(x);
            min_y = min_y.min(y);
            max_x = max_x.max(x);
            max_y = max_y.max(y);
            sum_x += x as f64;
            sum_y += y as f64;
        }
        let n = best_comp.len() as f64;
        let bbox = BoundingBox {
            x0: min_x as f32,
            y0: min_y as f32,
            x1: (max_x + 1) as f32,
            y1: (max_y + 1) as f32,
        };
        (bbox, Some(((sum_x / n) as f32, (sum_y / n) as f32)))
    }

    fn select_mask_for_box(
        dec_out: &crate::model::mask_decoder::SamDecoderOutput,
        target_box_px: &BoundingBox,
        iw: f32,
        ih: f32,
    ) -> Result<(Detection, Option<(f32, f32)>)> {
        let ious = dec_out.iou_pred.squeeze(0)?.to_vec1::<f32>()?;
        let obj_logit = dec_out.obj_score.flatten_all()?.to_vec1::<f32>()?[0];
        let obj_score = 1.0 / (1.0 + (-obj_logit).exp());
        let (_, n_masks, mh, mw) = dec_out.masks.dims4()?;

        let mut best_score = f32::NEG_INFINITY;
        let mut best_res: Option<(Detection, Option<(f32, f32)>)> = None;

        for m in 0..n_masks {
            let logits = dec_out.masks.narrow(1, m, 1)?.flatten_all()?.to_vec1::<f32>()?;
            let mut bin_mask: Vec<u8> = logits.iter().map(|&v| if v > 0.0 { 255 } else { 0 }).collect();
            let (mask_bbox, centroid) = Self::keep_largest_component(&mut bin_mask, mw, mh);

            let px_bbox = BoundingBox {
                x0: mask_bbox.x0 * iw / mw as f32,
                y0: mask_bbox.y0 * ih / mh as f32,
                x1: mask_bbox.x1 * iw / mw as f32,
                y1: mask_bbox.y1 * ih / mh as f32,
            };
            let box_match = SimilarFinder::box_iou(&px_bbox, target_box_px);
            let combined = 0.7 * box_match + 0.3 * ious[m];
            if combined > best_score {
                best_score = combined;
                let det = Detection {
                    bbox: mask_bbox,
                    score: ious[m] * obj_score,
                    iou_score: ious[m],
                    instance_id: Some(0),
                    mask: Mask {
                        width: mw as u32,
                        height: mh as u32,
                        iou_score: ious[m],
                        obj_score,
                        instance_id: Some(0),
                        data: bin_mask,
                    },
                };
                best_res = Some((det, centroid));
            }
        }
        best_res.ok_or_else(|| EdgeTamError::InvalidState("no masks in decoder output".into()))
    }

    /// Enroll 1 exemplar object from `dyn_img` + `exemplar_box_px` (original image pixel coords).
    pub fn enroll(
        &mut self,
        engine: &mut EdgeTamEngine,
        osnet: &OsNetInt8,
        dyn_img: &DynamicImage,
        exemplar_box_px: BoundingBox,
    ) -> Result<Detection> {
        let (input_t, _) = engine.preprocess_dynamic_image(dyn_img.clone())?;
        let model = engine
            .model
            .as_ref()
            .ok_or_else(|| EdgeTamError::InvalidState("model not loaded".into()))?;
        let fpn_feats = model.encode_image(&input_t)?;
        self.enroll_with_feats(
            model,
            osnet,
            dyn_img,
            &fpn_feats,
            &fpn_feats[2],
            exemplar_box_px,
            &[],
            &[],
            false,
        )
    }

    /// Enroll 1 exemplar using pre-encoded `fpn_feats` and `dense_feat` (DINOv3 patch map or `fpn_feats[2]`),
    /// optionally guided by pixel-space `pos_points_px` (keep) and `neg_points_px` (exclude & add to bg bank).
    /// When `append` is `true`, keeps previously enrolled exemplars in `self.gallery` (multi-shot).
    pub fn enroll_with_feats(
        &mut self,
        model: &crate::model::EdgeTamModel,
        osnet: &OsNetInt8,
        dyn_img: &DynamicImage,
        fpn_feats: &[Tensor],
        dense_feat: &Tensor,
        exemplar_box_px: BoundingBox,
        pos_points_px: &[Point],
        neg_points_px: &[Point],
        append: bool,
    ) -> Result<Detection> {
        let (iw, ih) = (dyn_img.width() as f32, dyn_img.height() as f32);
        let img_sz = model.hparams.img_size as f32;

        let box_model = BoundingBox {
            x0: exemplar_box_px.x0 * img_sz / iw,
            y0: exemplar_box_px.y0 * img_sz / ih,
            x1: exemplar_box_px.x1 * img_sz / iw,
            y1: exemplar_box_px.y1 * img_sz / ih,
        };
        let pos_points: Vec<Point> = pos_points_px
            .iter()
            .map(|p| Point {
                x: p.x * img_sz / iw,
                y: p.y * img_sz / ih,
            })
            .collect();
        let neg_points: Vec<Point> = neg_points_px
            .iter()
            .map(|p| Point {
                x: p.x * img_sz / iw,
                y: p.y * img_sz / ih,
            })
            .collect();
        let pvs = PvsParams {
            pos_points,
            neg_points,
            bbox: Some(box_model),
            multimask: true,
        };
        let dec_out = model.segment_pvs(&fpn_feats, &pvs)?;
        let (det, _) = Self::select_mask_for_box(&dec_out, &exemplar_box_px, iw, ih)?;

        // Use the tight mask bbox in pixel coordinates for clean OSNet crop & geometry profile
        let tight_px = det.bbox_px(dyn_img.width(), dyn_img.height());

        let (nr, d, h, w) = Self::normalized_fpn_grid(dense_feat)?;
        let norm_box = BoundingBox {
            x0: tight_px.x0 / iw,
            y0: tight_px.y0 / ih,
            x1: tight_px.x1 / iw,
            y1: tight_px.y1 / ih,
        };
        let proto_fpn = Self::mask_mapped_fpn_proto(
            &nr,
            d,
            h,
            w,
            &det.mask.data,
            det.mask.width,
            det.mask.height,
            Some(&norm_box),
        );
        let mut bg_protos = Self::extract_bg_prototypes(
            &nr,
            d,
            h,
            w,
            &det.mask.data,
            det.mask.width,
            det.mask.height,
            &norm_box,
            &proto_fpn,
            self.params.bg_num_prototypes,
            self.params.bg_fg_exclude_cosine,
        );
        // Inject explicit user negative points (e.g., hand holding the tool) directly into the
        // background bank as hard negative prototypes so similar distractors are rejected everywhere.
        for np in neg_points_px {
            let gx = ((np.x / iw) * w as f32)
                .floor()
                .clamp(0.0, (w - 1) as f32) as usize;
            let gy = ((np.y / ih) * h as f32)
                .floor()
                .clamp(0.0, (h - 1) as f32) as usize;
            let off = (gy * w + gx) * d;
            bg_protos.push(nr[off..off + d].to_vec());
        }

        let (crop_t, _) = MaskCropper::extract_masked_crop(
            dyn_img,
            &tight_px,
            &det.mask.data,
            det.mask.width,
            det.mask.height,
            osnet.input_w,
            osnet.input_h,
            &osnet.device,
        )?;
        let proto_reid = osnet.forward(&crop_t)?.squeeze(0)?.to_vec1::<f32>()?;

        let ref_w_px = (tight_px.x1 - tight_px.x0).max(1.0);
        let ref_h_px = (tight_px.y1 - tight_px.y0).max(1.0);
        let w_norm = ref_w_px / iw;
        let h_norm = ref_h_px / ih;
        let area_norm = w_norm * h_norm;

        debug!(
            bg_prototypes = bg_protos.len(),
            area_norm,
            ref_w_px,
            ref_h_px,
            append,
            "enrolled exemplar with background prototype bank"
        );

        if !append {
            self.gallery.clear();
        }
        self.gallery.push(ExemplarSignature {
            proto_fpn,
            bg_protos,
            proto_reid,
            proto_dino_crop: None,
            area_norm,
            w_norm,
            h_norm,
            ref_w_px,
            ref_h_px,
        });

        info!(
            iou = det.iou_score,
            w_norm,
            h_norm,
            append,
            gallery_len = self.gallery.len(),
            "enrolled ref exemplar signature"
        );
        Ok(det)
    }

    /// Compute effective gallery geometry `(mean_w, mean_h, mean_area, min_area, max_area)`
    /// scaled to the current image/tile coordinate space.
    pub fn gallery_geometry(&self, scale_to_tile: (f32, f32)) -> (f32, f32, f32, f32, f32) {
        if self.gallery.is_empty() {
            return (0.0, 0.0, 0.0, 0.0, 0.0);
        }
        let n = self.gallery.len() as f32;
        let (sx, sy) = scale_to_tile;
        let mut sum_w = 0.0f32;
        let mut sum_h = 0.0f32;
        let mut sum_area = 0.0f32;
        let mut min_area = f32::INFINITY;
        let mut max_area = 0.0f32;
        for sig in &self.gallery {
            let w = (sig.w_norm * sx).min(1.0);
            let h = (sig.h_norm * sy).min(1.0);
            let area = (sig.area_norm * sx * sy).min(1.0);
            sum_w += w;
            sum_h += h;
            sum_area += area;
            min_area = min_area.min(area);
            max_area = max_area.max(area);
        }
        (sum_w / n, sum_h / n, sum_area / n, min_area, max_area)
    }

    /// Score an L2-normalized FPN/DINOv3 feature vector against all enrolled exemplars in `self.gallery`.
    /// Returns `(best_s_fpn, matched_s_bg, has_bg)` for the best-matching exemplar.
    pub fn score_fpn_gallery(&self, vec: &[f32]) -> (f32, f32, bool) {
        let mut best_fpn = f32::NEG_INFINITY;
        let mut best_bg = 0.0f32;
        let mut best_has_bg = false;
        for sig in &self.gallery {
            let s_fg = Self::cosine(vec, &sig.proto_fpn);
            if s_fg > best_fpn {
                best_fpn = s_fg;
                best_has_bg = !sig.bg_protos.is_empty();
                best_bg = if best_has_bg {
                    Self::max_bg_cosine(vec, &sig.bg_protos)
                } else {
                    0.0
                };
            }
        }
        if best_fpn.is_infinite() {
            (0.0, 0.0, false)
        } else {
            (best_fpn, best_bg, best_has_bg)
        }
    }

    /// Maximum OSNet ReID cosine similarity across all enrolled exemplars in `self.gallery`.
    pub fn score_reid_gallery(&self, vec: &[f32]) -> f32 {
        self.gallery
            .iter()
            .map(|sig| Self::cosine(vec, &sig.proto_reid))
            .fold(f32::NEG_INFINITY, f32::max)
            .max(-1.0)
    }

    /// Maximum log-scale consistency score across all enrolled exemplars in `self.gallery`.
    pub fn score_scale_gallery(&self, det_area_norm: f32, scale_to_tile: (f32, f32)) -> f32 {
        let (sx, sy) = scale_to_tile;
        self.gallery
            .iter()
            .map(|sig| {
                let eff_area = (sig.area_norm * sx * sy).min(1.0).max(1e-6);
                let ratio = (det_area_norm / eff_area).max(1e-6);
                (-ratio.ln().abs()).exp()
            })
            .fold(0.0f32, f32::max)
    }

    /// Consistently score a candidate against each individual exemplar in `self.gallery`
    /// without mixing FPN, ReID, and scale maxima across different exemplars.
    /// Returns `Some((s_fpn, s_bg, s_reid, s_final))` for the best-scoring exemplar that
    /// satisfies the L2 foreground-vs-background margin gate, or `None` if all exemplars
    /// fail the fg-bg contrast gate.
    pub fn score_candidate_gallery(
        &self,
        cand_fpn: &[f32],
        cand_reid: &[f32],
        det_area_norm: f32,
        scale_to_tile: (f32, f32),
        params: &AutoLabelParams,
    ) -> Option<(f32, f32, f32, f32)> {
        let (sx, sy) = scale_to_tile;
        let mut best: Option<(f32, f32, f32, f32)> = None;
        for sig in &self.gallery {
            let s_fpn = Self::cosine(cand_fpn, &sig.proto_fpn);
            let has_bg = !sig.bg_protos.is_empty();
            let s_bg = if has_bg {
                Self::max_bg_cosine(cand_fpn, &sig.bg_protos)
            } else {
                0.0
            };
            if has_bg && (s_fpn - s_bg) < params.l2_min_fg_bg_margin {
                continue;
            }
            let s_reid = Self::cosine(cand_reid, &sig.proto_reid);
            let eff_area = (sig.area_norm * sx * sy).min(1.0).max(1e-6);
            let ratio = (det_area_norm / eff_area).max(1e-6);
            let s_scale = (-ratio.ln().abs()).exp();
            let s_final = params.w_fpn * s_fpn + params.w_reid * s_reid + params.w_scale * s_scale;
            if best.map_or(true, |b| s_final > b.3) {
                best = Some((s_fpn, s_bg, s_reid, s_final));
            }
        }
        best
    }

    /// Returns `true` if at least one exemplar in `self.gallery` has a Layer 3 DINOv3 crop embedding.
    pub fn has_dino_crop_gallery(&self) -> bool {
        self.gallery.iter().any(|s| s.proto_dino_crop.is_some())
    }

    /// Maximum Layer 3 DINOv3 crop cosine similarity across all enrolled exemplars in `self.gallery`.
    pub fn score_dino_crop_gallery(&self, cand_crop: &[f32]) -> Option<f32> {
        let mut best: Option<f32> = None;
        for sig in &self.gallery {
            if let Some(ref proto) = sig.proto_dino_crop {
                let s = Self::cosine(cand_crop, proto);
                best = Some(best.map_or(s, |b| b.max(s)));
            }
        }
        best
    }

    /// Extract a foreground-masked (background = ImageNet mean) DINOv3 crop embedding at `input_size x input_size`.
    pub fn extract_dino_crop_embedding(
        dinov3: &DinoV3VitS16,
        dyn_img: &DynamicImage,
        det: &Detection,
        input_size: usize,
    ) -> Result<Vec<f32>> {
        let sz = if input_size == 336 { 336 } else { 224 };
        let px_box = det.bbox_px(dyn_img.width(), dyn_img.height());
        let (crop_t, _) = MaskCropper::extract_masked_crop(
            dyn_img,
            &px_box,
            &det.mask.data,
            det.mask.width,
            det.mask.height,
            sz,
            sz,
            &dinov3.device,
        )?;
        dinov3.forward_embedding(&crop_t, DinoV3PoolMode::ClsPatch)
    }

    /// Tighten a binary detection mask and its bbox:
    /// 1. Morphological opening (`erode(1px) -> largest connected component -> dilate(1px) & orig`)
    ///    to sever thin 1-2px wires/protrusions and remove disconnected speckles.
    /// 2. Projection-profile edge trimming along X/Y to strip sparse outer rows/columns
    ///    (capped at 20% per side so real object parts are never over-cropped).
    /// Returns `true` if `det.bbox` was updated from non-empty foreground pixels.
    pub fn tighten_mask_and_bbox(det: &mut Detection, min_edge_density: f32) -> bool {
        let mw = det.mask.width as usize;
        let mh = det.mask.height as usize;
        if mw == 0 || mh == 0 || det.mask.data.len() != mw * mh {
            return false;
        }
        let orig = &det.mask.data;
        let total = mw * mh;

        // 1) 4-neighbor 1px erosion
        let mut eroded = vec![0u8; total];
        let mut eroded_cnt = 0usize;
        for y in 0..mh {
            for x in 0..mw {
                let idx = y * mw + x;
                if orig[idx] == 0 {
                    continue;
                }
                let has_up = y > 0 && orig[idx - mw] > 0;
                let has_dn = y + 1 < mh && orig[idx + mw] > 0;
                let has_lt = x > 0 && orig[idx - 1] > 0;
                let has_rt = x + 1 < mw && orig[idx + 1] > 0;
                if has_up && has_dn && has_lt && has_rt {
                    eroded[idx] = 255;
                    eroded_cnt += 1;
                }
            }
        }

        // Keep largest connected component of `source` (eroded if >=4 px survive, else original)
        let (source, do_dilate) = if eroded_cnt >= 4 {
            (&eroded, true)
        } else {
            (orig, false)
        };

        let mut visited = vec![false; total];
        let mut best_comp: Vec<usize> = Vec::new();
        let mut queue = VecDeque::new();
        for start in 0..total {
            if source[start] == 0 || visited[start] {
                continue;
            }
            visited[start] = true;
            queue.push_back(start);
            let mut comp = Vec::new();
            while let Some(idx) = queue.pop_front() {
                comp.push(idx);
                let x = idx % mw;
                let y = idx / mw;
                let nbrs = [
                    (x > 0).then(|| idx - 1),
                    (x + 1 < mw).then(|| idx + 1),
                    (y > 0).then(|| idx - mw),
                    (y + 1 < mh).then(|| idx + mw),
                ];
                for n in nbrs.into_iter().flatten() {
                    if source[n] > 0 && !visited[n] {
                        visited[n] = true;
                        queue.push_back(n);
                    }
                }
            }
            if comp.len() > best_comp.len() {
                best_comp = comp;
            }
        }

        if best_comp.is_empty() {
            return false;
        }

        let mut cleaned = vec![0u8; total];
        if do_dilate {
            for idx in best_comp {
                cleaned[idx] = 255;
                let x = idx % mw;
                let y = idx / mw;
                if x > 0 && orig[idx - 1] > 0 {
                    cleaned[idx - 1] = 255;
                }
                if x + 1 < mw && orig[idx + 1] > 0 {
                    cleaned[idx + 1] = 255;
                }
                if y > 0 && orig[idx - mw] > 0 {
                    cleaned[idx - mw] = 255;
                }
                if y + 1 < mh && orig[idx + mw] > 0 {
                    cleaned[idx + mw] = 255;
                }
            }
        } else {
            for idx in best_comp {
                cleaned[idx] = orig[idx];
            }
        }

        // 2) Projection profile trimming along X and Y within cleaned mask bounds
        let (mut x0, mut y0, mut x1, mut y1) = (mw, mh, 0usize, 0usize);
        for (idx, &v) in cleaned.iter().enumerate() {
            if v > 0 {
                let x = idx % mw;
                let y = idx / mw;
                x0 = x0.min(x);
                y0 = y0.min(y);
                x1 = x1.max(x);
                y1 = y1.max(y);
            }
        }
        if x0 > x1 || y0 > y1 {
            return false;
        }

        let dens = min_edge_density.clamp(0.0, 0.35);
        if dens > 0.0 && (x1 - x0 + 1) >= 6 && (y1 - y0 + 1) >= 6 {
            let span_w = x1 - x0 + 1;
            let span_h = y1 - y0 + 1;
            let mut col_cnt = vec![0usize; span_w];
            let mut row_cnt = vec![0usize; span_h];
            for y in y0..=y1 {
                for x in x0..=x1 {
                    if cleaned[y * mw + x] > 0 {
                        col_cnt[x - x0] += 1;
                        row_cnt[y - y0] += 1;
                    }
                }
            }
            let max_col = *col_cnt.iter().max().unwrap_or(&0) as f32;
            let max_row = *row_cnt.iter().max().unwrap_or(&0) as f32;
            let col_thr = max_col * dens;
            let row_thr = max_row * dens;
            let max_trim_x = span_w / 5;
            let max_trim_y = span_h / 5;

            let mut trim_l = 0usize;
            while trim_l < max_trim_x && x0 + trim_l < x1 && (col_cnt[trim_l] as f32) < col_thr {
                trim_l += 1;
            }
            let mut trim_r = 0usize;
            while trim_r < max_trim_x
                && x1 > x0 + trim_l + trim_r
                && (col_cnt[span_w - 1 - trim_r] as f32) < col_thr
            {
                trim_r += 1;
            }
            let mut trim_t = 0usize;
            while trim_t < max_trim_y && y0 + trim_t < y1 && (row_cnt[trim_t] as f32) < row_thr {
                trim_t += 1;
            }
            let mut trim_b = 0usize;
            while trim_b < max_trim_y
                && y1 > y0 + trim_t + trim_b
                && (row_cnt[span_h - 1 - trim_b] as f32) < row_thr
            {
                trim_b += 1;
            }

            let nx0 = x0 + trim_l;
            let nx1 = x1 - trim_r;
            let ny0 = y0 + trim_t;
            let ny1 = y1 - trim_b;
            if nx0 > x0 || nx1 < x1 || ny0 > y0 || ny1 < y1 {
                for y in y0..=y1 {
                    for x in x0..=x1 {
                        if x < nx0 || x > nx1 || y < ny0 || y > ny1 {
                            cleaned[y * mw + x] = 0;
                        }
                    }
                }
            }
        }

        let (mut fx0, mut fy0, mut fx1, mut fy1) = (mw, mh, 0usize, 0usize);
        let mut any_fg = false;
        for (idx, &v) in cleaned.iter().enumerate() {
            if v > 0 {
                let x = idx % mw;
                let y = idx / mw;
                fx0 = fx0.min(x);
                fy0 = fy0.min(y);
                fx1 = fx1.max(x);
                fy1 = fy1.max(y);
                any_fg = true;
            }
        }
        if !any_fg {
            return false;
        }
        det.mask.data = cleaned;
        det.bbox = BoundingBox {
            x0: fx0 as f32,
            y0: fy0 as f32,
            x1: (fx1 + 1) as f32,
            y1: (fy1 + 1) as f32,
        };
        true
    }

    /// Sample high-confidence `pos_points` (on the object's DINOv3 heatmap peak) and
    /// `neg_points` (on zero/low-heat background cells leaked inside Pass 1's `det1.mask`),
    /// returning `(pos_pts_model, neg_pts_model, heat_box_px)` in `img_sz` and pixel spaces.
    pub fn sample_heatmap_pvs_prompts(
        heat: &[f32],
        gw: usize,
        gh: usize,
        det1: &Detection,
        iw: f32,
        ih: f32,
        img_sz: f32,
        max_pos: usize,
        max_neg: usize,
    ) -> (Vec<Point>, Vec<Point>, Option<BoundingBox>) {
        let mw = det1.mask.width as usize;
        let mh = det1.mask.height as usize;
        if gw == 0
            || gh == 0
            || heat.len() != gw * gh
            || mw == 0
            || mh == 0
            || det1.mask.data.len() != mw * mh
            || iw <= 0.0
            || ih <= 0.0
        {
            return (Vec::new(), Vec::new(), None);
        }

        let gx0 = ((det1.bbox.x0 / mw as f32) * gw as f32)
            .floor()
            .clamp(0.0, (gw - 1) as f32) as usize;
        let gy0 = ((det1.bbox.y0 / mh as f32) * gh as f32)
            .floor()
            .clamp(0.0, (gh - 1) as f32) as usize;
        let gx1 = ((det1.bbox.x1 / mw as f32) * gw as f32)
            .ceil()
            .clamp((gx0 + 1) as f32, gw as f32) as usize;
        let gy1 = ((det1.bbox.y1 / mh as f32) * gh as f32)
            .ceil()
            .clamp((gy0 + 1) as f32, gh as f32) as usize;

        let mut fg_cells: Vec<(usize, usize, f32)> = Vec::new();
        let mut local_max = 0.0f32;
        for gy in gy0..gy1 {
            let my = (((gy as f32 + 0.5) / gh as f32) * mh as f32)
                .floor()
                .clamp(0.0, (mh - 1) as f32) as usize;
            for gx in gx0..gx1 {
                let mx = (((gx as f32 + 0.5) / gw as f32) * mw as f32)
                    .floor()
                    .clamp(0.0, (mw - 1) as f32) as usize;
                if det1.mask.data[my * mw + mx] > 0 {
                    let hv = heat[gy * gw + gx];
                    local_max = local_max.max(hv);
                    fg_cells.push((gx, gy, hv));
                }
            }
        }
        if local_max <= 0.0 || fg_cells.is_empty() {
            return (Vec::new(), Vec::new(), None);
        }

        let mut pos_cands: Vec<(usize, usize, f32)> = fg_cells
            .iter()
            .copied()
            .filter(|&(_, _, hv)| hv >= 0.45 * local_max)
            .collect();
        pos_cands.sort_by(|a, b| b.2.total_cmp(&a.2));

        let min_sep2 = 1.5f32 * 1.5f32;
        let mut chosen_pos: Vec<(usize, usize)> = Vec::with_capacity(max_pos);
        for (gx, gy, _) in pos_cands {
            if chosen_pos.len() >= max_pos {
                break;
            }
            let too_close = chosen_pos.iter().any(|&(px, py)| {
                let dx = gx as f32 - px as f32;
                let dy = gy as f32 - py as f32;
                dx * dx + dy * dy < min_sep2
            });
            if !too_close {
                chosen_pos.push((gx, gy));
            }
        }

        // Negative candidates: foreground cells in Pass 1 mask with <= 12% of local peak heat
        let mut neg_cands: Vec<(usize, usize, f32)> = fg_cells
            .iter()
            .copied()
            .filter(|&(gx, gy, hv)| {
                if hv > 0.12 * local_max {
                    return false;
                }
                !chosen_pos.iter().any(|&(px, py)| {
                    let dx = gx as f32 - px as f32;
                    let dy = gy as f32 - py as f32;
                    dx * dx + dy * dy < min_sep2
                })
            })
            .map(|(gx, gy, _)| {
                let d2_pos = chosen_pos
                    .iter()
                    .map(|&(px, py)| {
                        let dx = gx as f32 - px as f32;
                        let dy = gy as f32 - py as f32;
                        dx * dx + dy * dy
                    })
                    .fold(f32::INFINITY, f32::min);
                (gx, gy, d2_pos)
            })
            .collect();
        neg_cands.sort_by(|a, b| b.2.total_cmp(&a.2));

        let mut chosen_neg: Vec<(usize, usize)> = Vec::with_capacity(max_neg);
        for (gx, gy, _) in neg_cands {
            if chosen_neg.len() >= max_neg {
                break;
            }
            let too_close = chosen_neg.iter().any(|&(nx, ny)| {
                let dx = gx as f32 - nx as f32;
                let dy = gy as f32 - ny as f32;
                dx * dx + dy * dy < min_sep2
            });
            if !too_close {
                chosen_neg.push((gx, gy));
            }
        }

        let to_model_pt = |gx: usize, gy: usize| Point {
            x: ((gx as f32 + 0.5) / gw as f32) * img_sz,
            y: ((gy as f32 + 0.5) / gh as f32) * img_sz,
        };
        let pos_pts: Vec<Point> = chosen_pos.iter().map(|&(gx, gy)| to_model_pt(gx, gy)).collect();
        let neg_pts: Vec<Point> = chosen_neg.iter().map(|&(gx, gy)| to_model_pt(gx, gy)).collect();

        // Tight heat-guided target bbox in pixel coordinates (cells >= 30% of local peak)
        let (mut hx0, mut hy0, mut hx1, mut hy1) = (gw, gh, 0usize, 0usize);
        let mut any_hot = false;
        for &(gx, gy, hv) in &fg_cells {
            if hv >= 0.30 * local_max {
                hx0 = hx0.min(gx);
                hy0 = hy0.min(gy);
                hx1 = hx1.max(gx);
                hy1 = hy1.max(gy);
                any_hot = true;
            }
        }
        let heat_box_px = if any_hot {
            Some(BoundingBox {
                x0: (hx0 as f32 * iw / gw as f32).clamp(0.0, iw),
                y0: (hy0 as f32 * ih / gh as f32).clamp(0.0, ih),
                x1: ((hx1 + 1) as f32 * iw / gw as f32).clamp(0.0, iw),
                y1: ((hy1 + 1) as f32 * ih / gh as f32).clamp(0.0, ih),
            })
        } else {
            None
        };

        (pos_pts, neg_pts, heat_box_px)
    }

    /// Returns true if this object requires Adaptive SAHI tiling given `feat_grid` and effective `params`.
    pub fn needs_sahi(&self, feat_grid: f32, params: &AutoLabelParams) -> bool {
        if params.sahi_force {
            return true;
        }
        if !params.sahi_auto {
            return false;
        }
        self.gallery.iter().any(|sig| {
            let cells_w = sig.w_norm * feat_grid;
            let cells_h = sig.h_norm * feat_grid;
            cells_w < 5.0 || cells_h < 5.0
        })
    }

    /// 2-Layer Cascade prediction:
    /// - Layer 1: Wide-threshold dynamic-peak + watershed proposals.
    /// - Layer 2: Tight-box PVS refinement (largest component + centroid) + strict ref OSNet/FPN verification.
    pub fn predict_image(
        &self,
        engine: &EdgeTamEngine,
        osnet: &OsNetInt8,
        dyn_img: &DynamicImage,
    ) -> Result<Vec<AutoLabelMatch>> {
        let (input_t, _) = engine.preprocess_dynamic_image(dyn_img.clone())?;
        let model = engine
            .model
            .as_ref()
            .ok_or_else(|| EdgeTamError::InvalidState("model not loaded".into()))?;
        let fpn_feats = model.encode_image(&input_t)?;
        self.predict_with_feats(model, osnet, dyn_img, &fpn_feats, &fpn_feats[2], 0)
    }

    /// Unsupervised Bilateral Mean-Shift + Density Pruning on the contrastive DINOv3 heatmap:
    /// - Automatically discovers the number of objects (no `K` needed).
    /// - Uses spatial Gaussian bandwidth adapted to exemplar size (`eff_w_norm`, `eff_h_norm`)
    ///   multiplied by DINOv3 feature affinity `cos(f_i, f_j)^2` so occluded parts of the same
    ///   object merge while adjacent distinct objects separate cleanly.
    /// - Applies DBSCAN-style density / heat-mass pruning to discard isolated noise cells.
    pub fn bilateral_meanshift_clusters(
        nr: &[f32],
        heat: &[f32],
        d: usize,
        h: usize,
        w: usize,
        hmax: f32,
        eff_w_norm: f32,
        eff_h_norm: f32,
        flood_ratio: f32,
        min_cells: usize,
    ) -> Vec<Vec<usize>> {
        if hmax <= 0.0 || d == 0 || h == 0 || w == 0 {
            return Vec::new();
        }
        let active_thr = flood_ratio * hmax;
        let mut active: Vec<(usize, f32)> = Vec::new();
        for idx in 0..(w * h) {
            let v = heat[idx];
            if v >= active_thr {
                active.push((idx, v));
            }
        }
        if active.is_empty() {
            return Vec::new();
        }
        // Cap hot cells at 600 (highest heat first) to guarantee < 2 ms runtime even on huge objects.
        active.sort_by(|a, b| b.1.total_cmp(&a.1));
        active.truncate(600);

        let n = active.len();
        let ox: Vec<f32> = active.iter().map(|&(idx, _)| (idx % w) as f32).collect();
        let oy: Vec<f32> = active.iter().map(|&(idx, _)| (idx / w) as f32).collect();
        let wt: Vec<f32> = active.iter().map(|&(_, v)| v).collect();

        let sigma_x = (eff_w_norm * w as f32 * 0.45).clamp(1.8, 12.0);
        let sigma_y = (eff_h_norm * h as f32 * 0.45).clamp(1.8, 12.0);
        let inv_2sx2 = 0.5 / (sigma_x * sigma_x);
        let inv_2sy2 = 0.5 / (sigma_y * sigma_y);

        // Precompute feature affinity (cos^2) only for spatially close pairs (within 3.5 sigma)
        let mut neighbors: Vec<Vec<(usize, f32)>> = vec![Vec::new(); n];
        for i in 0..n {
            let off_i = active[i].0 * d;
            let fi = &nr[off_i..off_i + d];
            neighbors[i].push((i, 1.0));
            for j in (i + 1)..n {
                let dx = (ox[i] - ox[j]) / sigma_x;
                let dy = (oy[i] - oy[j]) / sigma_y;
                if dx * dx + dy * dy > 12.25 {
                    continue;
                }
                let off_j = active[j].0 * d;
                let cos = Self::cosine(fi, &nr[off_j..off_j + d]);
                if cos > 0.25 {
                    let aff = cos * cos;
                    neighbors[i].push((j, aff));
                    neighbors[j].push((i, aff));
                }
            }
        }

        // 6 iterations of fixed-support Bilateral Mean-Shift
        let mut px = ox.clone();
        let mut py = oy.clone();
        for _ in 0..6 {
            for i in 0..n {
                let (mut num_x, mut num_y, mut den) = (0.0f32, 0.0f32, 0.0f32);
                let cx = px[i];
                let cy = py[i];
                for &(j, feat_aff) in &neighbors[i] {
                    let dx = cx - ox[j];
                    let dy = cy - oy[j];
                    let dist2 = dx * dx * inv_2sx2 + dy * dy * inv_2sy2;
                    if dist2 > 4.5 {
                        continue;
                    }
                    let w_ij = (-dist2).exp() * feat_aff * wt[j];
                    num_x += w_ij * ox[j];
                    num_y += w_ij * oy[j];
                    den += w_ij;
                }
                if den > 1e-6 {
                    px[i] = num_x / den;
                    py[i] = num_y / den;
                }
            }
        }

        // Mode merging in descending heat order
        let merge_rx = (sigma_x * 0.75).max(1.5);
        let merge_ry = (sigma_y * 0.75).max(1.5);
        let mut modes: Vec<(f32, f32)> = Vec::new();
        let mut clusters: Vec<Vec<usize>> = Vec::new();
        let mut masses: Vec<f32> = Vec::new();

        for i in 0..n {
            let mut assigned = None;
            let mut best_d2 = 1.0f32;
            for (mi, &(mx, my)) in modes.iter().enumerate() {
                let dx = (px[i] - mx) / merge_rx;
                let dy = (py[i] - my) / merge_ry;
                let d2 = dx * dx + dy * dy;
                if d2 <= best_d2 {
                    best_d2 = d2;
                    assigned = Some(mi);
                }
            }
            if let Some(mi) = assigned {
                clusters[mi].push(active[i].0);
                masses[mi] += wt[i];
            } else {
                modes.push((px[i], py[i]));
                clusters.push(vec![active[i].0]);
                masses.push(wt[i]);
            }
        }

        // DBSCAN-style density / heat-mass pruning
        let min_mass = min_cells as f32 * active_thr * 0.90;
        clusters
            .into_iter()
            .zip(masses.into_iter())
            .filter(|(cells, mass)| cells.len() >= min_cells && *mass >= min_mass)
            .map(|(cells, _)| cells)
            .collect()
    }

    /// SLIC-Guided Boundary Snapping: runs fast LabXY SLIC on a downscaled view (max side 320px),
    /// projects the contrastive DINOv3 heatmap onto superpixels, and snaps each L1 proposal bbox
    /// tightly to high-scoring superpixel boundaries (eliminates 16x16 patch jaggedness & separates
    /// densely packed small objects).
    pub fn slic_snap_proposals(
        dyn_img: &DynamicImage,
        heat: &[f32],
        grid_w: usize,
        grid_h: usize,
        cands: Vec<(BoundingBox, f32)>,
        num_superpixels: usize,
    ) -> Vec<(BoundingBox, f32)> {
        if cands.is_empty() || num_superpixels == 0 || grid_w == 0 || grid_h == 0 {
            return cands;
        }
        let (iw, ih) = (dyn_img.width() as f32, dyn_img.height() as f32);
        let max_side = 320.0f32;
        let scale = (max_side / iw.max(ih)).min(1.0);
        let sw = ((iw * scale).round() as u32).max(16);
        let sh = ((ih * scale).round() as u32).max(16);

        let small_rgb = dyn_img
            .resize_exact(sw, sh, FilterType::Triangle)
            .to_rgb8();
        let slic_params = SlicParams {
            num_superpixels,
            compactness: 18.0,
            iterations: 6,
        };
        let slic = match SlicSegmenter::segment_rgb(sw, sh, small_rgb.as_raw(), &slic_params) {
            Ok(res) => res,
            Err(_) => return cands,
        };

        let n_sp = slic.num_superpixels.max(1);
        let mut sp_heat_sum = vec![0.0f32; n_sp];
        let mut sp_count = vec![0u32; n_sp];
        let mut sp_min_x = vec![sw; n_sp];
        let mut sp_min_y = vec![sh; n_sp];
        let mut sp_max_x = vec![0u32; n_sp];
        let mut sp_max_y = vec![0u32; n_sp];

        for sy in 0..sh {
            let gy = (((sy as f32 + 0.5) / sh as f32) * grid_h as f32)
                .floor()
                .clamp(0.0, (grid_h - 1) as f32) as usize;
            for sx in 0..sw {
                let lbl = slic.labels[(sy * sw + sx) as usize];
                if lbl < 0 || (lbl as usize) >= n_sp {
                    continue;
                }
                let gx = (((sx as f32 + 0.5) / sw as f32) * grid_w as f32)
                    .floor()
                    .clamp(0.0, (grid_w - 1) as f32) as usize;
                let id = lbl as usize;
                sp_heat_sum[id] += heat[gy * grid_w + gx];
                sp_count[id] += 1;
                sp_min_x[id] = sp_min_x[id].min(sx);
                sp_min_y[id] = sp_min_y[id].min(sy);
                sp_max_x[id] = sp_max_x[id].max(sx);
                sp_max_y[id] = sp_max_y[id].max(sy);
            }
        }

        let sp_mean: Vec<f32> = (0..n_sp)
            .map(|i| {
                if sp_count[i] > 0 {
                    sp_heat_sum[i] / sp_count[i] as f32
                } else {
                    0.0
                }
            })
            .collect();

        let sx_to_px = iw / sw as f32;
        let sy_to_px = ih / sh as f32;

        cands
            .into_iter()
            .map(|(cand_box, l1_cos)| {
                let cx0 = (cand_box.x0 / sx_to_px).floor().clamp(0.0, (sw - 1) as f32) as u32;
                let cy0 = (cand_box.y0 / sy_to_px).floor().clamp(0.0, (sh - 1) as f32) as u32;
                let cx1 = (cand_box.x1 / sx_to_px).ceil().clamp(1.0, sw as f32) as u32;
                let cy1 = (cand_box.y1 / sy_to_px).ceil().clamp(1.0, sh as f32) as u32;

                // Collect superpixels whose center lies inside cand_box (prevents straddling bg superpixels
                // from pulling the snapped box outward) and find local max score.
                let mut touched = Vec::new();
                let mut local_max = 0.0f32;
                for id in 0..n_sp {
                    if sp_count[id] == 0 {
                        continue;
                    }
                    let sp_cx = (sp_min_x[id] + sp_max_x[id]) / 2;
                    let sp_cy = (sp_min_y[id] + sp_max_y[id]) / 2;
                    if sp_cx < cx0 || sp_cx >= cx1 || sp_cy < cy0 || sp_cy >= cy1 {
                        continue;
                    }
                    if sp_mean[id] > local_max {
                        local_max = sp_mean[id];
                    }
                    touched.push(id);
                }

                if local_max <= 0.0 || touched.is_empty() {
                    return (cand_box, l1_cos);
                }

                let thr = 0.50 * local_max;
                let (mut bx0, mut by0, mut bx1, mut by1) = (sw, sh, 0u32, 0u32);
                let mut kept_any = false;
                for id in touched {
                    if sp_mean[id] >= thr {
                        bx0 = bx0.min(sp_min_x[id]);
                        by0 = by0.min(sp_min_y[id]);
                        bx1 = bx1.max(sp_max_x[id] + 1);
                        by1 = by1.max(sp_max_y[id] + 1);
                        kept_any = true;
                    }
                }
                if !kept_any || bx1 <= bx0 || by1 <= by0 {
                    return (cand_box, l1_cos);
                }

                let pad_x = (cand_box.x1 - cand_box.x0) * 0.10;
                let pad_y = (cand_box.y1 - cand_box.y0) * 0.10;
                let snapped = BoundingBox {
                    x0: (bx0 as f32 * sx_to_px).clamp((cand_box.x0 - pad_x).max(0.0), iw),
                    y0: (by0 as f32 * sy_to_px).clamp((cand_box.y0 - pad_y).max(0.0), ih),
                    x1: (bx1 as f32 * sx_to_px).clamp(0.0, (cand_box.x1 + pad_x).min(iw)),
                    y1: (by1 as f32 * sy_to_px).clamp(0.0, (cand_box.y1 + pad_y).min(ih)),
                };
                let orig_area = ((cand_box.x1 - cand_box.x0).max(1.0))
                    * ((cand_box.y1 - cand_box.y0).max(1.0));
                let snap_area = ((snapped.x1 - snapped.x0).max(0.0))
                    * ((snapped.y1 - snapped.y0).max(0.0));
                // Accept snapped box only if it doesn't collapse or explode wildly
                if snap_area >= 0.35 * orig_area && snap_area <= 2.2 * orig_area {
                    (snapped, l1_cos)
                } else {
                    (cand_box, l1_cos)
                }
            })
            .collect()
    }

    /// Predict matching objects for `object_id` using pre-encoded `fpn_feats` and `dense_feat` (DINOv3 or FPN).
    pub fn predict_with_feats(
        &self,
        model: &crate::model::EdgeTamModel,
        osnet: &OsNetInt8,
        dyn_img: &DynamicImage,
        fpn_feats: &[Tensor],
        dense_feat: &Tensor,
        object_id: usize,
    ) -> Result<Vec<AutoLabelMatch>> {
        self.predict_with_feats_scaled(
            model,
            osnet,
            dyn_img,
            fpn_feats,
            dense_feat,
            object_id,
            (1.0, 1.0),
        )
    }

    /// Predict matching objects on either a full frame (`scale_to_tile = (1.0, 1.0)`) or a SAHI tile
    /// (`scale_to_tile = (full_w / tile_w, full_h / tile_h)` so exemplar size priors scale accurately).
    pub fn predict_with_feats_scaled(
        &self,
        model: &crate::model::EdgeTamModel,
        osnet: &OsNetInt8,
        dyn_img: &DynamicImage,
        fpn_feats: &[Tensor],
        dense_feat: &Tensor,
        object_id: usize,
        scale_to_tile: (f32, f32),
    ) -> Result<Vec<AutoLabelMatch>> {
        self.predict_with_feats_scaled_params(
            model,
            osnet,
            dyn_img,
            fpn_feats,
            dense_feat,
            object_id,
            scale_to_tile,
            &self.params,
        )
    }

    /// Predict matching objects using explicit effective `params` (e.g. per-request preset/override)
    /// and multi-shot max similarity across all signatures in `self.gallery`.
    pub fn predict_with_feats_scaled_params(
        &self,
        model: &crate::model::EdgeTamModel,
        osnet: &OsNetInt8,
        dyn_img: &DynamicImage,
        fpn_feats: &[Tensor],
        dense_feat: &Tensor,
        object_id: usize,
        scale_to_tile: (f32, f32),
        params: &AutoLabelParams,
    ) -> Result<Vec<AutoLabelMatch>> {
        if self.gallery.is_empty() {
            return Err(EdgeTamError::InvalidState(
                "autolabel gallery is empty — call /autolabel/enroll first".into(),
            ));
        }

        let (iw, ih) = (dyn_img.width() as f32, dyn_img.height() as f32);
        let img_sz = model.hparams.img_size as f32;
        let (eff_w_norm, eff_h_norm, eff_area_norm, _, _) =
            self.gallery_geometry(scale_to_tile);

        let (nr, d, h, w) = Self::normalized_fpn_grid(dense_feat)?;
        let wh = w * h;

        // ── LAYER 1: Multi-shot contrastive foreground-vs-background candidate discovery ──
        let mut heat = vec![0.0f32; wh];
        let mut hmax = 0.0f32;
        for idx in 0..wh {
            let off = idx * d;
            let cell = &nr[off..off + d];
            let mut best_val = 0.0f32;
            for sig in &self.gallery {
                let s_fg = Self::cosine(cell, &sig.proto_fpn);
                let val = if !sig.bg_protos.is_empty() {
                    let s_bg = Self::max_bg_cosine(cell, &sig.bg_protos);
                    let margin = s_fg - s_bg;
                    if margin < params.l1_min_fg_bg_margin {
                        0.0
                    } else {
                        s_fg * (0.5 + 0.5 * margin.clamp(0.0, 1.0))
                    }
                } else {
                    s_fg
                };
                if val > best_val {
                    best_val = val;
                }
            }
            heat[idx] = best_val;
            if best_val > hmax {
                hmax = best_val;
            }
        }
        if hmax <= 0.0 {
            debug!(object_id, "all cells suppressed by background contrast at Layer 1");
            return Ok(Vec::new());
        }

        let expected_cells = eff_area_norm * (w * h) as f32;
        let min_l1_cells = (expected_cells * 0.15).round().clamp(1.0, 4.0) as usize;
        let min_prop_w = eff_w_norm * iw * 0.55;
        let min_prop_h = eff_h_norm * ih * 0.55;

        let clusters: Vec<Vec<usize>> = if params.use_meanshift {
            Self::bilateral_meanshift_clusters(
                &nr,
                &heat,
                d,
                h,
                w,
                hmax,
                eff_w_norm,
                eff_h_norm,
                params.flood_ratio,
                min_l1_cells,
            )
        } else {
            let rx = ((eff_w_norm * w as f32 * 0.45).round() as isize).max(2);
            let ry = ((eff_h_norm * h as f32 * 0.45).round() as isize).max(2);
            let mut peaks = Vec::new();
            let peak_thr = params.peak_ratio * hmax;
            for y in 0..h {
                for x in 0..w {
                    let idx = y * w + x;
                    let v = heat[idx];
                    if v < peak_thr {
                        continue;
                    }
                    let mut is_max = true;
                    'nbr: for dy in -ry..=ry {
                        let qy = y as isize + dy;
                        if qy < 0 || qy >= h as isize {
                            continue;
                        }
                        for dx in -rx..=rx {
                            let qx = x as isize + dx;
                            if qx < 0 || qx >= w as isize {
                                continue;
                            }
                            let q = qy as usize * w + qx as usize;
                            let hq = heat[q];
                            if hq > v || (hq == v && q < idx) {
                                is_max = false;
                                break 'nbr;
                            }
                        }
                    }
                    if is_max {
                        peaks.push((x, y));
                    }
                }
            }

            let mut comp = vec![-1i32; wh];
            let mut pq = BinaryHeap::new();
            for (i, &(px, py)) in peaks.iter().enumerate() {
                let id = py * w + px;
                comp[id] = i as i32;
                pq.push(HeapNode {
                    heat: heat[id],
                    cell: id,
                });
            }
            let flood_thr = params.flood_ratio * hmax;
            const DX4: [isize; 4] = [1, -1, 0, 0];
            const DY4: [isize; 4] = [0, 0, 1, -1];
            while let Some(cur) = pq.pop() {
                let p = cur.cell;
                let px = (p % w) as isize;
                let py = (p / w) as isize;
                for k in 0..4 {
                    let qx = px + DX4[k];
                    let qy = py + DY4[k];
                    if qx < 0 || qy < 0 || qx >= w as isize || qy >= h as isize {
                        continue;
                    }
                    let q = qy as usize * w + qx as usize;
                    if comp[q] >= 0 || heat[q] < flood_thr {
                        continue;
                    }
                    comp[q] = comp[p];
                    pq.push(HeapNode {
                        heat: heat[q],
                        cell: q,
                    });
                }
            }

            let mut ws_clusters = vec![Vec::new(); peaks.len()];
            for idx in 0..wh {
                if comp[idx] >= 0 {
                    ws_clusters[comp[idx] as usize].push(idx);
                }
            }
            ws_clusters
                .into_iter()
                .filter(|c| c.len() >= min_l1_cells)
                .collect()
        };

        let n_clusters = clusters.len();
        let mut l1_cands: Vec<(BoundingBox, f32)> = Vec::new();
        let mut lsum = vec![0.0f32; d];
        for cells in clusters {
            lsum.fill(0.0);
            let (mut x0, mut y0, mut x1, mut y1) = (w, h, 0usize, 0usize);
            for idx in cells {
                let x = idx % w;
                let y = idx / w;
                let off = idx * d;
                for c in 0..d {
                    lsum[c] += nr[off + c];
                }
                x0 = x0.min(x);
                y0 = y0.min(y);
                x1 = x1.max(x);
                y1 = y1.max(y);
            }
            let s = lsum.iter().map(|&v| v * v).sum::<f32>().sqrt() + 1e-6;
            let layer_vec: Vec<f32> = lsum.iter().map(|&v| v / s).collect();
            let (cos_ref, cos_bg, has_bg) = self.score_fpn_gallery(&layer_vec);
            if cos_ref < params.l1_min_fpn_cosine
                || (has_bg && (cos_ref - cos_bg) < params.l1_min_fg_bg_margin)
            {
                continue;
            }
            let raw_x0 = x0 as f32 * iw / w as f32;
            let raw_y0 = y0 as f32 * ih / h as f32;
            let raw_x1 = (x1 + 1) as f32 * iw / w as f32;
            let raw_y1 = (y1 + 1) as f32 * ih / h as f32;
            let cx = 0.5 * (raw_x0 + raw_x1);
            let cy = 0.5 * (raw_y0 + raw_y1);
            let pw = (raw_x1 - raw_x0).max(min_prop_w);
            let ph = (raw_y1 - raw_y0).max(min_prop_h);
            l1_cands.push((
                BoundingBox {
                    x0: (cx - 0.5 * pw).clamp(0.0, iw),
                    y0: (cy - 0.5 * ph).clamp(0.0, ih),
                    x1: (cx + 0.5 * pw).clamp(0.0, iw),
                    y1: (cy + 0.5 * ph).clamp(0.0, ih),
                },
                cos_ref,
            ));
        }

        l1_cands.sort_by(|a, b| b.1.total_cmp(&a.1));
        l1_cands.truncate(params.l1_max_candidates);

        // SLIC-Guided Boundary Snapping: refine L1 proposals to pixel-accurate superpixel edges.
        if params.slic_guided && !l1_cands.is_empty() {
            l1_cands = Self::slic_snap_proposals(
                dyn_img,
                &heat,
                w,
                h,
                l1_cands,
                params.slic_num_superpixels,
            );
        }

        // ── LAYER 2: Tight-box PVS refinement + multi-shot OSNet/FPN verification ──
        let mut verified: Vec<AutoLabelMatch> = Vec::new();
        for (cand_box, _l1_cos) in l1_cands {
            // Pass 1 (coarse PVS from L1 proposal)
            let box_m1 = BoundingBox {
                x0: cand_box.x0 * img_sz / iw,
                y0: cand_box.y0 * img_sz / ih,
                x1: cand_box.x1 * img_sz / iw,
                y1: cand_box.y1 * img_sz / ih,
            };
            let pvs1 = PvsParams {
                pos_points: Vec::new(),
                neg_points: Vec::new(),
                bbox: Some(box_m1),
                multimask: false,
            };
            let dec1 = model.segment_pvs(&fpn_feats, &pvs1)?;
            let (det1, centroid1) = Self::select_mask_for_box(&dec1, &cand_box, iw, ih)?;

            // Pass 2 (heatmap-guided refinement: hot pos_points + low-heat neg_points + multimask)
            let tight_px1 = det1.bbox_px(dyn_img.width(), dyn_img.height());
            let (mut pos_pts, neg_pts, heat_box_px) =
                Self::sample_heatmap_pvs_prompts(&heat, w, h, &det1, iw, ih, img_sz, 2, 4);
            if pos_pts.is_empty() {
                if let Some((cx, cy)) = centroid1 {
                    pos_pts.push(Point {
                        x: cx * img_sz / det1.mask.width as f32,
                        y: cy * img_sz / det1.mask.height as f32,
                    });
                }
            }
            let select_target_px = heat_box_px.as_ref().unwrap_or(&tight_px1);
            let pvs2_box_px = if let Some(ref hb) = heat_box_px {
                let pad_x = (hb.x1 - hb.x0).max(1.0) * 0.10;
                let pad_y = (hb.y1 - hb.y0).max(1.0) * 0.10;
                BoundingBox {
                    x0: (hb.x0 - pad_x).max(tight_px1.x0).clamp(0.0, iw),
                    y0: (hb.y0 - pad_y).max(tight_px1.y0).clamp(0.0, ih),
                    x1: (hb.x1 + pad_x).min(tight_px1.x1).clamp(0.0, iw),
                    y1: (hb.y1 + pad_y).min(tight_px1.y1).clamp(0.0, ih),
                }
            } else {
                tight_px1.clone()
            };
            let box_m2 = BoundingBox {
                x0: pvs2_box_px.x0 * img_sz / iw,
                y0: pvs2_box_px.y0 * img_sz / ih,
                x1: pvs2_box_px.x1 * img_sz / iw,
                y1: pvs2_box_px.y1 * img_sz / ih,
            };
            let pvs2 = PvsParams {
                pos_points: pos_pts,
                neg_points: neg_pts,
                bbox: Some(box_m2),
                multimask: true,
            };
            let dec2 = model.segment_pvs(&fpn_feats, &pvs2)?;
            let (det, _) = Self::select_mask_for_box(&dec2, select_target_px, iw, ih)?;

            if det.iou_score < params.min_iou_score || det.mask.obj_score < params.min_obj_score {
                continue;
            }

            let tight_px = det.bbox_px(dyn_img.width(), dyn_img.height());
            let det_area_norm = ((tight_px.x1 - tight_px.x0).max(0.0)
                * (tight_px.y1 - tight_px.y0).max(0.0))
                / (iw * ih);
            if eff_area_norm > 0.0
                && (det_area_norm > params.l1_max_area_ratio * eff_area_norm
                    || det_area_norm < params.l1_min_area_ratio * eff_area_norm)
            {
                continue;
            }

            let norm_box = BoundingBox {
                x0: tight_px.x0 / iw,
                y0: tight_px.y0 / ih,
                x1: tight_px.x1 / iw,
                y1: tight_px.y1 / ih,
            };
            let cand_fpn = Self::mask_mapped_fpn_proto(
                &nr,
                d,
                h,
                w,
                &det.mask.data,
                det.mask.width,
                det.mask.height,
                Some(&norm_box),
            );
            let (crop_t, _) = MaskCropper::extract_masked_crop(
                dyn_img,
                &tight_px,
                &det.mask.data,
                det.mask.width,
                det.mask.height,
                osnet.input_w,
                osnet.input_h,
                &osnet.device,
            )?;
            let cand_reid = osnet.forward(&crop_t)?.squeeze(0)?.to_vec1::<f32>()?;
            let Some((s_fpn, s_bg, s_reid, s_final)) = self.score_candidate_gallery(
                &cand_fpn,
                &cand_reid,
                det_area_norm,
                scale_to_tile,
                params,
            ) else {
                debug!(
                    object_id,
                    "rejected candidate by per-exemplar L2 fg-bg contrast gate"
                );
                continue;
            };

            if s_fpn >= params.l2_min_fpn_cosine
                && s_reid >= params.l2_min_reid_cosine
                && s_final >= params.l2_accept_threshold
            {
                verified.push(AutoLabelMatch {
                    object_id,
                    detection: det,
                    s_fpn,
                    s_bg,
                    s_reid,
                    s_crop: None,
                    s_final,
                });
            }
        }

        // NMS + Relative-margin filtering when multiple boxes survive Layer 2
        verified.sort_by(|a, b| b.s_final.total_cmp(&a.s_final));
        let mut kept: Vec<AutoLabelMatch> = Vec::with_capacity(verified.len());
        let best_score = verified.first().map(|m| m.s_final).unwrap_or(0.0);
        for m in verified {
            if m.s_final < best_score - params.l2_relative_margin {
                continue;
            }
            let overlaps = kept.iter().any(|k| {
                SimilarFinder::box_iou(&k.detection.bbox, &m.detection.bbox)
                    > params.nms_iou_threshold
            });
            if !overlaps {
                kept.push(m);
            }
        }

        debug!(
            clusters = n_clusters,
            kept = kept.len(),
            gallery_len = self.gallery.len(),
            best_score,
            meanshift = params.use_meanshift,
            "2-layer autolabel predict complete"
        );
        Ok(kept)
    }
}

/// Isolated per-session state holding multiple enrolled objects (`object_id -> OneShotAutoLabeler`).
#[derive(Debug)]
pub struct AutoLabelSession {
    pub last_used: Instant,
    pub labelers: HashMap<usize, OneShotAutoLabeler>,
}

impl AutoLabelSession {
    pub fn new() -> Self {
        Self {
            last_used: Instant::now(),
            labelers: HashMap::new(),
        }
    }

    pub fn touch(&mut self) {
        self.last_used = Instant::now();
    }
}

/// Multi-session, multi-object manager with TTL expiration and shared image encoding.
#[derive(Debug, Default)]
pub struct AutoLabelSessionManager {
    pub sessions: HashMap<String, AutoLabelSession>,
}

impl AutoLabelSessionManager {
    pub fn new() -> Self {
        Self {
            sessions: HashMap::new(),
        }
    }

    /// Remove sessions idle longer than `ttl`. Returns number of evicted sessions.
    pub fn cleanup_expired(&mut self, ttl: Duration) -> usize {
        let now = Instant::now();
        let before = self.sessions.len();
        self.sessions
            .retain(|_, s| now.saturating_duration_since(s.last_used) <= ttl);
        before - self.sessions.len()
    }

    pub fn remove_session(&mut self, session_id: &str) -> bool {
        self.sessions.remove(session_id).is_some()
    }

    /// Enroll one or more `EnrollExemplar` items on the same image with EdgeTAM + DINOv3.
    /// When `append` is `true`, keeps existing exemplars in each `object_id`'s gallery (multi-shot).
    pub fn enroll_batch(
        &mut self,
        session_id: &str,
        engine: &EdgeTamEngine,
        osnet: &OsNetInt8,
        dinov3: Option<&DinoV3VitS16>,
        dyn_img: &DynamicImage,
        exemplars: &[EnrollExemplar],
        params: Option<AutoLabelParams>,
        preset: Option<AutoLabelPreset>,
        append: bool,
    ) -> Result<Vec<(usize, Detection)>> {
        if exemplars.is_empty() {
            return Err(EdgeTamError::InvalidState(
                "at least one exemplar is required".into(),
            ));
        }

        let (full_w, full_h) = (dyn_img.width(), dyn_img.height());
        let (fw, fh) = (full_w as f32, full_h as f32);
        let model = engine
            .model
            .as_ref()
            .ok_or_else(|| EdgeTamError::InvalidState("model not loaded".into()))?;
        let feat_grid = (model.hparams.img_size / 16).max(1) as f32;
        let full_mask_dim = (model.hparams.img_size / 4).max(64) as u32;

        // Lazy full-frame encode (only computed if at least one exemplar uses full-frame enroll)
        let mut full_feats_cache: Option<(Vec<Tensor>, Option<Tensor>)> = None;

        let session = self
            .sessions
            .entry(session_id.to_string())
            .or_insert_with(AutoLabelSession::new);
        session.touch();

        let mut results = Vec::with_capacity(exemplars.len());
        for item in exemplars {
            let obj_id = item.object_id;
            let bbox = item.bbox;
            let labeler = session.labelers.entry(obj_id).or_insert_with(|| {
                let mut p = params.clone().unwrap_or_default();
                if let Some(pr) = preset {
                    p.apply_preset(pr);
                }
                OneShotAutoLabeler::new(p)
            });
            if let Some(ref p) = params {
                labeler.params = p.clone();
            }
            if let Some(pr) = preset {
                labeler.params.apply_preset(pr);
            }

            let bw = (bbox.x1 - bbox.x0).max(1.0);
            let bh = (bbox.y1 - bbox.y0).max(1.0);
            let cells_w = (bw / fw) * feat_grid;
            let cells_h = (bh / fh) * feat_grid;
            let use_sahi_enroll = labeler.params.sahi_force
                || (labeler.params.sahi_auto && (cells_w < 5.0 || cells_h < 5.0));

            let mut det = if use_sahi_enroll && full_w >= 64 && full_h >= 64 {
                // Scale-Matched SAHI Enroll: crop a tile of the exact SAHI tile size centered on `bbox`
                // so DINOv3 `proto_fg`, `bg_protos`, and EdgeTAM mask match the SAHI predict scale 1:1.
                let sample_tiles = Self::compute_sahi_tiles(
                    full_w,
                    full_h,
                    labeler.params.sahi_grid,
                    bw * 1.35,
                    bh * 1.35,
                );
                let (_, _, tw, th) = sample_tiles[0];
                let cx = 0.5 * (bbox.x0 + bbox.x1);
                let cy = 0.5 * (bbox.y0 + bbox.y1);
                let tx0 = (cx - 0.5 * tw as f32)
                    .round()
                    .clamp(0.0, full_w.saturating_sub(tw) as f32) as u32;
                let ty0 = (cy - 0.5 * th as f32)
                    .round()
                    .clamp(0.0, full_h.saturating_sub(th) as f32) as u32;

                let tile_img = dyn_img.crop_imm(tx0, ty0, tw, th);
                let local_box = BoundingBox {
                    x0: (bbox.x0 - tx0 as f32).clamp(0.0, tw as f32),
                    y0: (bbox.y0 - ty0 as f32).clamp(0.0, th as f32),
                    x1: (bbox.x1 - tx0 as f32).clamp(0.0, tw as f32),
                    y1: (bbox.y1 - ty0 as f32).clamp(0.0, th as f32),
                };
                let local_pos: Vec<Point> = item
                    .pos_points
                    .iter()
                    .map(|p| Point {
                        x: (p.x - tx0 as f32).clamp(0.0, tw as f32),
                        y: (p.y - ty0 as f32).clamp(0.0, th as f32),
                    })
                    .collect();
                let local_neg: Vec<Point> = item
                    .neg_points
                    .iter()
                    .map(|p| Point {
                        x: (p.x - tx0 as f32).clamp(0.0, tw as f32),
                        y: (p.y - ty0 as f32).clamp(0.0, th as f32),
                    })
                    .collect();

                let (tile_input, _) = engine.preprocess_dynamic_image(tile_img.clone())?;
                let tile_fpn = model.encode_image(&tile_input)?;
                let tile_dino = match dinov3 {
                    Some(d) => Some(d.forward_patch_map(&tile_input)?),
                    None => None,
                };
                let tile_dense = tile_dino.as_ref().unwrap_or(&tile_fpn[2]);

                info!(
                    object_id = obj_id,
                    tile_w = tw,
                    tile_h = th,
                    pos_pts = local_pos.len(),
                    neg_pts = local_neg.len(),
                    append,
                    "using Scale-Matched SAHI Enroll for small exemplar"
                );
                let mut tile_det = labeler.enroll_with_feats(
                    model,
                    osnet,
                    &tile_img,
                    &tile_fpn,
                    tile_dense,
                    local_box,
                    &local_pos,
                    &local_neg,
                    append,
                )?;
                if labeler.params.bbox_tighten {
                    OneShotAutoLabeler::tighten_mask_and_bbox(
                        &mut tile_det,
                        labeler.params.bbox_trim_density,
                    );
                }

                let crop_emb = match dinov3 {
                    Some(d) => Some(OneShotAutoLabeler::extract_dino_crop_embedding(
                        d,
                        &tile_img,
                        &tile_det,
                        labeler.params.l3_crop_input_size,
                    )?),
                    None => None,
                };

                // Normalize newly enrolled signature geometry back to full-image proportions
                if let Some(sig) = labeler.gallery.last_mut() {
                    let tight_tile_px = tile_det.bbox_px(tile_img.width(), tile_img.height());
                    sig.ref_w_px = (tight_tile_px.x1 - tight_tile_px.x0).max(1.0);
                    sig.ref_h_px = (tight_tile_px.y1 - tight_tile_px.y0).max(1.0);
                    sig.w_norm = sig.ref_w_px / fw;
                    sig.h_norm = sig.ref_h_px / fh;
                    sig.area_norm = sig.w_norm * sig.h_norm;
                    sig.proto_dino_crop = crop_emb;
                }

                // Remap returned exemplar detection back to full-image mask coords
                let dummy_match = AutoLabelMatch {
                    object_id: obj_id,
                    detection: tile_det,
                    s_fpn: 1.0,
                    s_bg: 0.0,
                    s_reid: 1.0,
                    s_crop: None,
                    s_final: 1.0,
                };
                Self::remap_tile_match(
                    dummy_match,
                    (tx0, ty0, tw, th),
                    full_w,
                    full_h,
                    full_mask_dim,
                    full_mask_dim,
                )
                .detection
            } else {
                let (fpn_feats, dino_grid) = match full_feats_cache.as_ref() {
                    Some(cached) => cached,
                    None => {
                        let (input_t, _) = engine.preprocess_dynamic_image(dyn_img.clone())?;
                        let fpn = model.encode_image(&input_t)?;
                        let dino = match dinov3 {
                            Some(d) => Some(d.forward_patch_map(&input_t)?),
                            None => None,
                        };
                        full_feats_cache = Some((fpn, dino));
                        full_feats_cache.as_ref().unwrap()
                    }
                };
                let dense_feat = dino_grid.as_ref().unwrap_or(&fpn_feats[2]);
                let mut full_det = labeler.enroll_with_feats(
                    model,
                    osnet,
                    dyn_img,
                    fpn_feats,
                    dense_feat,
                    bbox,
                    &item.pos_points,
                    &item.neg_points,
                    append,
                )?;
                if labeler.params.bbox_tighten {
                    OneShotAutoLabeler::tighten_mask_and_bbox(
                        &mut full_det,
                        labeler.params.bbox_trim_density,
                    );
                }
                if let Some(d) = dinov3 {
                    let crop_emb = OneShotAutoLabeler::extract_dino_crop_embedding(
                        d,
                        dyn_img,
                        &full_det,
                        labeler.params.l3_crop_input_size,
                    )?;
                    if let Some(sig) = labeler.gallery.last_mut() {
                        sig.proto_dino_crop = Some(crop_emb);
                    }
                }
                full_det
            };

            det.instance_id = Some(obj_id);
            det.mask.instance_id = Some(obj_id);
            results.push((obj_id, det));
        }
        Ok(results)
    }

    /// Compute overlapping SAHI tile rectangles `(x0, y0, width, height)` covering `(img_w, img_h)`.
    /// Overlap is automatically sized to at least `min_overlap_x / min_overlap_y` (capped to 45% of tile)
    /// so every object of that size appears intact inside at least one tile.
    pub fn compute_sahi_tiles(
        img_w: u32,
        img_h: u32,
        grid: usize,
        min_overlap_x: f32,
        min_overlap_y: f32,
    ) -> Vec<(u32, u32, u32, u32)> {
        let g = grid.max(2) as u32;
        if img_w < 64 || img_h < 64 {
            return vec![(0, 0, img_w, img_h)];
        }

        let calc_axis = |len: u32, min_ov: f32| -> Vec<(u32, u32)> {
            let base = (len as f32 / g as f32).ceil();
            let ov = min_ov.clamp(base * 0.20, base * 0.45);
            let tile_len = ((len as f32 + ov * (g - 1) as f32) / g as f32)
                .ceil()
                .min(len as f32) as u32;
            let step = if g > 1 {
                ((len - tile_len) as f32 / (g - 1) as f32).round() as u32
            } else {
                0
            };
            let mut spans = Vec::with_capacity(g as usize);
            for i in 0..g {
                let start = if i + 1 == g {
                    len.saturating_sub(tile_len)
                } else {
                    (i * step).min(len.saturating_sub(tile_len))
                };
                spans.push((start, tile_len));
            }
            spans
        };

        let xs = calc_axis(img_w, min_overlap_x);
        let ys = calc_axis(img_h, min_overlap_y);
        let mut tiles = Vec::with_capacity((g * g) as usize);
        for &(y0, th) in &ys {
            for &(x0, tw) in &xs {
                tiles.push((x0, y0, tw, th));
            }
        }
        tiles
    }

    /// Remap a tile-local `AutoLabelMatch` into full-image mask grid coordinates (`full_mw x full_mh`).
    fn remap_tile_match(
        mut m: AutoLabelMatch,
        tile: (u32, u32, u32, u32),
        full_w: u32,
        full_h: u32,
        full_mw: u32,
        full_mh: u32,
    ) -> AutoLabelMatch {
        let (tx0, ty0, tw, th) = tile;
        let (fw, fh) = (full_w as f32, full_h as f32);
        let (fmw, fmh) = (full_mw as f32, full_mh as f32);
        let (tmw, tmh) = (m.detection.mask.width as f32, m.detection.mask.height as f32);

        // Map bbox from tile mask coords -> full image pixel coords -> full mask coords
        let px0 = tx0 as f32 + m.detection.bbox.x0 * tw as f32 / tmw;
        let py0 = ty0 as f32 + m.detection.bbox.y0 * th as f32 / tmh;
        let px1 = tx0 as f32 + m.detection.bbox.x1 * tw as f32 / tmw;
        let py1 = ty0 as f32 + m.detection.bbox.y1 * th as f32 / tmh;

        let new_bbox = BoundingBox {
            x0: (px0 * fmw / fw).clamp(0.0, fmw),
            y0: (py0 * fmh / fh).clamp(0.0, fmh),
            x1: (px1 * fmw / fw).clamp(0.0, fmw),
            y1: (py1 * fmh / fh).clamp(0.0, fmh),
        };

        // Paste tile binary mask into full-image binary mask buffer
        let mut full_mask = vec![0u8; (full_mw * full_mh) as usize];
        let mx0 = (tx0 as f32 * fmw / fw).floor().clamp(0.0, fmw) as u32;
        let my0 = (ty0 as f32 * fmh / fh).floor().clamp(0.0, fmh) as u32;
        let mx1 = ((tx0 + tw) as f32 * fmw / fw).ceil().clamp(0.0, fmw) as u32;
        let my1 = ((ty0 + th) as f32 * fmh / fh).ceil().clamp(0.0, fmh) as u32;

        for fy in my0..my1 {
            let py = ((fy as f32 + 0.5) * fh / fmh) - ty0 as f32;
            let ty = (py * tmh / th as f32).floor();
            if ty < 0.0 || ty >= tmh {
                continue;
            }
            let ty_u = ty as usize;
            for fx in mx0..mx1 {
                let px = ((fx as f32 + 0.5) * fw / fmw) - tx0 as f32;
                let tx = (px * tmw / tw as f32).floor();
                if tx < 0.0 || tx >= tmw {
                    continue;
                }
                let src_idx = ty_u * m.detection.mask.width as usize + tx as usize;
                if m.detection.mask.data[src_idx] > 0 {
                    full_mask[(fy * full_mw + fx) as usize] = 255;
                }
            }
        }

        m.detection.bbox = new_bbox;
        m.detection.mask.width = full_mw;
        m.detection.mask.height = full_mh;
        m.detection.mask.data = full_mask;
        m
    }

    /// Partition `target_ids` into `(full_ids, sahi_ids, sahi_grid, max_sahi_ref_w_px, max_sahi_ref_h_px)`
    /// so only small objects (or objects with `sahi_force`) run on SAHI tiles while large objects
    /// stay on full-frame encoding.
    pub fn partition_sahi_targets(
        session: &AutoLabelSession,
        target_ids: &[usize],
        feat_grid: f32,
        preset: Option<AutoLabelPreset>,
        params_override: Option<&AutoLabelParamsOverride>,
    ) -> (Vec<usize>, Vec<usize>, usize, f32, f32) {
        let mut full_ids = Vec::new();
        let mut sahi_ids = Vec::new();
        let mut sahi_grid = 2usize;
        let mut max_ref_w_px = 0.0f32;
        let mut max_ref_h_px = 0.0f32;

        for &obj_id in target_ids {
            if let Some(lbl) = session.labelers.get(&obj_id) {
                let eff_params = lbl.params.resolve_effective(preset, params_override);
                if lbl.needs_sahi(feat_grid, &eff_params) {
                    sahi_ids.push(obj_id);
                    sahi_grid = sahi_grid.max(eff_params.sahi_grid);
                    for sig in &lbl.gallery {
                        max_ref_w_px = max_ref_w_px.max(sig.ref_w_px);
                        max_ref_h_px = max_ref_h_px.max(sig.ref_h_px);
                    }
                } else {
                    full_ids.push(obj_id);
                }
            }
        }
        (full_ids, sahi_ids, sahi_grid, max_ref_w_px, max_ref_h_px)
    }

    /// Predict all (or selected) `object_id`s in `session_id`, partitioning per-object between
    /// full-frame encode and Adaptive SAHI tiles, then resolving overlaps by keeping the higher `s_final`.
    pub fn predict_session(
        &mut self,
        session_id: &str,
        engine: &EdgeTamEngine,
        osnet: &OsNetInt8,
        dinov3: Option<&DinoV3VitS16>,
        dyn_img: &DynamicImage,
        object_ids: Option<&[usize]>,
        preset: Option<AutoLabelPreset>,
        params_override: Option<&AutoLabelParamsOverride>,
    ) -> Result<Vec<AutoLabelMatch>> {
        let session = self.sessions.get_mut(session_id).ok_or_else(|| {
            EdgeTamError::InvalidState(format!("session '{session_id}' not found — enroll first"))
        })?;
        session.touch();

        if session.labelers.is_empty() {
            return Err(EdgeTamError::InvalidState(format!(
                "session '{session_id}' has no enrolled objects"
            )));
        }

        let model = engine
            .model
            .as_ref()
            .ok_or_else(|| EdgeTamError::InvalidState("model not loaded".into()))?;

        let target_ids: Vec<usize> = match object_ids {
            Some(ids) if !ids.is_empty() => ids
                .iter()
                .copied()
                .filter(|id| session.labelers.contains_key(id))
                .collect(),
            _ => {
                let mut keys: Vec<usize> = session.labelers.keys().copied().collect();
                keys.sort_unstable();
                keys
            }
        };

        let feat_grid = (model.hparams.img_size / 16).max(1) as f32;
        let (full_ids, sahi_ids, sahi_grid, max_ref_w_px, max_ref_h_px) =
            Self::partition_sahi_targets(session, &target_ids, feat_grid, preset, params_override);

        let mut all_matches = Vec::new();

        // 1) Full-frame branch for large objects (avoids scale/context distortion from SAHI tiles)
        if !full_ids.is_empty() {
            let (input_t, _) = engine.preprocess_dynamic_image(dyn_img.clone())?;
            let fpn_feats = model.encode_image(&input_t)?;
            let dino_grid = match dinov3 {
                Some(d) => Some(d.forward_patch_map(&input_t)?),
                None => None,
            };
            let dense_feat = dino_grid.as_ref().unwrap_or(&fpn_feats[2]);

            for &obj_id in &full_ids {
                if let Some(labeler) = session.labelers.get(&obj_id) {
                    let eff_params = labeler.params.resolve_effective(preset, params_override);
                    let mut items = labeler.predict_with_feats_scaled_params(
                        model,
                        osnet,
                        dyn_img,
                        &fpn_feats,
                        dense_feat,
                        obj_id,
                        (1.0, 1.0),
                        &eff_params,
                    )?;
                    for m in &mut items {
                        m.detection.instance_id = Some(obj_id);
                        m.detection.mask.instance_id = Some(obj_id);
                    }
                    all_matches.extend(items);
                }
            }
        }

        // 2) Adaptive SAHI branch exclusively for small objects
        if !sahi_ids.is_empty() {
            let (full_w, full_h) = (dyn_img.width(), dyn_img.height());
            let tiles = Self::compute_sahi_tiles(
                full_w,
                full_h,
                sahi_grid,
                max_ref_w_px * 1.35,
                max_ref_h_px * 1.35,
            );
            let full_mask_dim = (model.hparams.img_size / 4).max(64) as u32;
            info!(
                tiles = tiles.len(),
                sahi_grid,
                sahi_objects = sahi_ids.len(),
                full_objects = full_ids.len(),
                full_w,
                full_h,
                "running per-object Adaptive SAHI + SLIC-Guided AutoLabel"
            );

            for tile in tiles {
                let (tx0, ty0, tw, th) = tile;
                let tile_img = dyn_img.crop_imm(tx0, ty0, tw, th);
                let (input_t, _) = engine.preprocess_dynamic_image(tile_img.clone())?;
                let fpn_feats = model.encode_image(&input_t)?;
                let dino_grid = match dinov3 {
                    Some(d) => Some(d.forward_patch_map(&input_t)?),
                    None => None,
                };
                let dense_feat = dino_grid.as_ref().unwrap_or(&fpn_feats[2]);
                let scale_to_tile = (full_w as f32 / tw as f32, full_h as f32 / th as f32);

                for &obj_id in &sahi_ids {
                    if let Some(labeler) = session.labelers.get(&obj_id) {
                        let eff_params = labeler.params.resolve_effective(preset, params_override);
                        let items = labeler.predict_with_feats_scaled_params(
                            model,
                            osnet,
                            &tile_img,
                            &fpn_feats,
                            dense_feat,
                            obj_id,
                            scale_to_tile,
                            &eff_params,
                        )?;
                        let (mean_ref_w, mean_ref_h) = if labeler.gallery.is_empty() {
                            (0.0, 0.0)
                        } else {
                            let n = labeler.gallery.len() as f32;
                            let sw: f32 = labeler.gallery.iter().map(|s| s.ref_w_px).sum();
                            let sh: f32 = labeler.gallery.iter().map(|s| s.ref_h_px).sum();
                            (sw / n, sh / n)
                        };
                        for mut m in items {
                            // Border-aware penalty: slightly demote boxes clipped on an internal tile edge
                            // so intact detections from the overlapping neighbor tile win Global NMS.
                            let tmw = m.detection.mask.width as f32;
                            let tmh = m.detection.mask.height as f32;
                            let eps = 2.0;
                            let touch_internal_edge = (tx0 > 0 && m.detection.bbox.x0 <= eps)
                                || (tx0 + tw < full_w && m.detection.bbox.x1 >= tmw - eps)
                                || (ty0 > 0 && m.detection.bbox.y0 <= eps)
                                || (ty0 + th < full_h && m.detection.bbox.y1 >= tmh - eps);
                            if touch_internal_edge && mean_ref_w > 0.0 && mean_ref_h > 0.0 {
                                let bw_px =
                                    (m.detection.bbox.x1 - m.detection.bbox.x0) * tw as f32 / tmw;
                                let bh_px =
                                    (m.detection.bbox.y1 - m.detection.bbox.y0) * th as f32 / tmh;
                                if bw_px < mean_ref_w * 0.75 || bh_px < mean_ref_h * 0.75 {
                                    m.s_final *= 0.88;
                                }
                            }
                            let mut remapped = Self::remap_tile_match(
                                m,
                                tile,
                                full_w,
                                full_h,
                                full_mask_dim,
                                full_mask_dim,
                            );
                            remapped.detection.instance_id = Some(obj_id);
                            remapped.detection.mask.instance_id = Some(obj_id);
                            all_matches.push(remapped);
                        }
                    }
                }
            }
        }

        let mut margins_by_obj: HashMap<usize, f32> = HashMap::new();
        for &obj_id in &target_ids {
            if let Some(lbl) = session.labelers.get(&obj_id) {
                let eff_params = lbl.params.resolve_effective(preset, params_override);
                margins_by_obj.insert(obj_id, eff_params.l2_relative_margin);
            }
        }

        // Global relative-margin filtering per object_id across all SAHI tiles + full-frame
        let mut all_matches = Self::filter_global_relative_margin(all_matches, &margins_by_obj);

        // Global NMS (same object_id IoU > 0.40) + Cross-object overlap resolution (IoU > 0.50)
        all_matches.sort_by(|a, b| b.s_final.total_cmp(&a.s_final));
        let mut resolved: Vec<AutoLabelMatch> = Vec::with_capacity(all_matches.len());
        for m in all_matches {
            let conflict = resolved.iter().any(|k| {
                let iou = SimilarFinder::box_iou(&k.detection.bbox, &m.detection.bbox);
                if k.object_id == m.object_id {
                    iou > 0.40
                } else {
                    iou > 0.50
                }
            });
            if !conflict {
                resolved.push(m);
            }
        }

        // BBox Tightening + Layer 3 Crop-level DINOv3 verification on surviving candidates
        let mut verified_l3: Vec<AutoLabelMatch> = Vec::with_capacity(resolved.len());
        for mut m in resolved {
            let Some(labeler) = session.labelers.get(&m.object_id) else {
                continue;
            };
            let eff_params = labeler.params.resolve_effective(preset, params_override);
            if eff_params.bbox_tighten {
                OneShotAutoLabeler::tighten_mask_and_bbox(
                    &mut m.detection,
                    eff_params.bbox_trim_density,
                );
            }
            if eff_params.l3_crop_verify && labeler.has_dino_crop_gallery() {
                if let Some(dino) = dinov3 {
                    let cand_crop = OneShotAutoLabeler::extract_dino_crop_embedding(
                        dino,
                        dyn_img,
                        &m.detection,
                        eff_params.l3_crop_input_size,
                    )?;
                    let s_crop = labeler.score_dino_crop_gallery(&cand_crop).unwrap_or(0.0);
                    if s_crop < eff_params.l3_min_crop_cosine {
                        debug!(
                            object_id = m.object_id,
                            s_l2 = m.s_final,
                            s_crop,
                            threshold = eff_params.l3_min_crop_cosine,
                            "rejected candidate at Layer 3 DINOv3 crop verification"
                        );
                        continue;
                    }
                    let w_crop = eff_params.w_crop.clamp(0.0, 1.0);
                    m.s_crop = Some(s_crop);
                    m.s_final = (1.0 - w_crop) * m.s_final + w_crop * s_crop;
                }
            }
            verified_l3.push(m);
        }

        verified_l3.sort_by(|a, b| b.s_final.total_cmp(&a.s_final));
        let final_matches = Self::filter_global_relative_margin(verified_l3, &margins_by_obj);
        Ok(final_matches)
    }

    /// Filter merged matches across all SAHI tiles and full-frame predictions using each object's
    /// global `best_score - l2_relative_margin` so low-scoring noise from empty tiles cannot survive.
    pub fn filter_global_relative_margin(
        matches: Vec<AutoLabelMatch>,
        margins_by_obj: &HashMap<usize, f32>,
    ) -> Vec<AutoLabelMatch> {
        let mut best_by_obj: HashMap<usize, f32> = HashMap::new();
        for m in &matches {
            best_by_obj
                .entry(m.object_id)
                .and_modify(|b| *b = b.max(m.s_final))
                .or_insert(m.s_final);
        }
        matches
            .into_iter()
            .filter(|m| {
                let best = best_by_obj.get(&m.object_id).copied().unwrap_or(0.0);
                let margin = margins_by_obj
                    .get(&m.object_id)
                    .copied()
                    .unwrap_or_else(|| AutoLabelParams::default().l2_relative_margin);
                m.s_final >= best - margin
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::Mask;

    fn make_sig(
        proto_fpn: Vec<f32>,
        bg_protos: Vec<Vec<f32>>,
        proto_reid: Vec<f32>,
        ref_w_px: f32,
        ref_h_px: f32,
        img_w: f32,
        img_h: f32,
    ) -> ExemplarSignature {
        let w_norm = ref_w_px / img_w;
        let h_norm = ref_h_px / img_h;
        ExemplarSignature {
            proto_fpn,
            bg_protos,
            proto_reid,
            proto_dino_crop: None,
            area_norm: w_norm * h_norm,
            w_norm,
            h_norm,
            ref_w_px,
            ref_h_px,
        }
    }

    #[test]
    fn test_occlusion_preset_and_override() {
        let base = AutoLabelParams::default();
        let occ = base.resolve_effective(Some(AutoLabelPreset::Occlusion), None);
        assert!((occ.l2_relative_margin - 0.20).abs() < 1e-6);
        assert!((occ.l2_min_reid_cosine - 0.48).abs() < 1e-6);
        assert!((occ.l2_accept_threshold - 0.62).abs() < 1e-6);
        assert!((occ.w_scale - 0.10).abs() < 1e-6);
        assert!(((occ.w_fpn + occ.w_reid + occ.w_scale) - 1.0).abs() < 1e-6);

        let ov = AutoLabelParamsOverride {
            l2_accept_threshold: Some(0.55),
            sahi_force: Some(true),
            ..Default::default()
        };
        let eff = base.resolve_effective(Some(AutoLabelPreset::Occlusion), Some(&ov));
        assert!((eff.l2_accept_threshold - 0.55).abs() < 1e-6);
        assert!(eff.sahi_force);
        // Base params must remain untouched
        assert!((base.l2_accept_threshold - 0.65).abs() < 1e-6);
        assert!(!base.sahi_force);
    }

    #[test]
    fn test_multishot_consistent_exemplar_scoring() {
        let mut lbl = OneShotAutoLabeler::new(AutoLabelParams::default());
        lbl.gallery.push(make_sig(
            vec![1.0, 0.0, 0.0],
            vec![],
            vec![1.0, 0.0],
            100.0,
            184.0,
            1920.0,
            1080.0,
        ));
        lbl.gallery.push(make_sig(
            vec![0.0, 1.0, 0.0],
            vec![],
            vec![0.0, 1.0],
            100.0,
            184.0,
            1920.0,
            1080.0,
        ));

        let area = (100.0 / 1920.0) * (184.0 / 1080.0);
        let params = AutoLabelParams::default();
        // Candidate matching exemplar 0 on FPN but exemplar 1 on ReID (chimerical noise)
        // must NOT combine max(FPN)=1.0 and max(ReID)=1.0.
        let (_, _, _, s_final) = lbl
            .score_candidate_gallery(&[1.0, 0.0, 0.0], &[0.0, 1.0], area, (1.0, 1.0), &params)
            .expect("should return best single-exemplar score");
        let expected_single = params.w_fpn * 1.0 + params.w_reid * 0.0 + params.w_scale * 1.0;
        assert!((s_final - expected_single).abs() < 1e-5);
    }

    #[test]
    fn test_global_relative_margin_filters_sahi_tile_false_positives() {
        let make_match = |obj_id: usize, x0: f32, s_final: f32| AutoLabelMatch {
            object_id: obj_id,
            detection: Detection {
                bbox: BoundingBox {
                    x0,
                    y0: 10.0,
                    x1: x0 + 20.0,
                    y1: 40.0,
                },
                score: s_final,
                iou_score: 0.85,
                instance_id: Some(obj_id),
                mask: Mask {
                    width: 256,
                    height: 256,
                    iou_score: 0.85,
                    obj_score: 0.9,
                    instance_id: Some(obj_id),
                    data: Vec::new(),
                },
            },
            s_fpn: s_final,
            s_bg: 0.2,
            s_reid: s_final,
            s_crop: None,
            s_final,
        };
        let matches = vec![
            make_match(1, 100.0, 0.88), // Real dau-do in tile 2
            make_match(1, 10.0, 0.63),  // Wall noise in empty tile 0 (0.88 - 0.20 = 0.68 > 0.63)
            make_match(1, 130.0, 0.72), // Slightly occluded dau-do (within 0.20 margin)
            make_match(0, 50.0, 0.70),  // cuc-lanh tracked independently
        ];
        let mut margins = HashMap::new();
        margins.insert(0, 0.20);
        margins.insert(1, 0.20);
        let filtered = AutoLabelSessionManager::filter_global_relative_margin(matches, &margins);
        assert_eq!(filtered.len(), 3);
        assert!(filtered.iter().all(|m| !(m.object_id == 1 && (m.detection.bbox.x0 - 10.0).abs() < 1e-3)));
    }

    #[test]
    fn test_multishot_gallery_max_similarity() {
        let mut lbl = OneShotAutoLabeler::new(AutoLabelParams::default());
        lbl.gallery.push(make_sig(
            vec![1.0, 0.0, 0.0],
            vec![vec![0.0, 0.0, 1.0]],
            vec![1.0, 0.0],
            100.0,
            184.0,
            1920.0,
            1080.0,
        ));
        lbl.gallery.push(make_sig(
            vec![0.0, 1.0, 0.0],
            vec![vec![0.0, 0.0, 1.0]],
            vec![0.0, 1.0],
            120.0,
            200.0,
            1920.0,
            1080.0,
        ));

        // Candidate matching 2nd exemplar (different angle) gets full 1.0 similarity
        let (s_fpn, s_bg, has_bg) = lbl.score_fpn_gallery(&[0.0, 1.0, 0.0]);
        assert!((s_fpn - 1.0).abs() < 1e-6);
        assert!(s_bg.abs() < 1e-6);
        assert!(has_bg);

        let s_reid = lbl.score_reid_gallery(&[0.0, 1.0]);
        assert!((s_reid - 1.0).abs() < 1e-6);

        // Scale matching 2nd exemplar area gets 1.0
        let area2 = (120.0 / 1920.0) * (200.0 / 1080.0);
        let s_scale = lbl.score_scale_gallery(area2, (1.0, 1.0));
        assert!((s_scale - 1.0).abs() < 1e-5);
    }

    #[test]
    fn test_per_object_sahi_partition() {
        let mut session = AutoLabelSession::new();
        // Object 0: cuc-lanh (large: 400x300 on 1920x1080 -> 13.3 x 17.8 cells on 64x64 grid)
        let mut big = OneShotAutoLabeler::new(AutoLabelParams::default());
        big.gallery.push(make_sig(
            vec![1.0, 0.0],
            vec![],
            vec![1.0, 0.0],
            400.0,
            300.0,
            1920.0,
            1080.0,
        ));
        session.labelers.insert(0, big);

        // Object 1: dau-do (small: 100x184 on 1920x1080 -> 3.33 x 10.9 cells < 5.0)
        let mut small = OneShotAutoLabeler::new(AutoLabelParams::default());
        small.gallery.push(make_sig(
            vec![0.0, 1.0],
            vec![],
            vec![0.0, 1.0],
            100.0,
            184.0,
            1920.0,
            1080.0,
        ));
        session.labelers.insert(1, small);

        let (full_ids, sahi_ids, sahi_grid, max_w, max_h) =
            AutoLabelSessionManager::partition_sahi_targets(&session, &[0, 1], 64.0, None, None);
        assert_eq!(full_ids, vec![0]);
        assert_eq!(sahi_ids, vec![1]);
        assert_eq!(sahi_grid, 2);
        assert!((max_w - 100.0).abs() < 1e-3);
        assert!((max_h - 184.0).abs() < 1e-3);
    }

    #[test]
    fn test_detection_bbox_px_scaling() {
        let det = Detection {
            bbox: BoundingBox {
                x0: 32.0,
                y0: 64.0,
                x1: 64.0,
                y1: 128.0,
            },
            score: 0.9,
            iou_score: 0.88,
            instance_id: Some(1),
            mask: Mask {
                width: 256,
                height: 256,
                iou_score: 0.88,
                obj_score: 0.95,
                instance_id: Some(1),
                data: Vec::new(),
            },
        };
        let px = det.bbox_px(1920, 1080);
        assert!((px.x0 - 240.0).abs() < 1e-3);
        assert!((px.y0 - 270.0).abs() < 1e-3);
        assert!((px.x1 - 480.0).abs() < 1e-3);
        assert!((px.y1 - 540.0).abs() < 1e-3);
    }

    #[test]
    fn test_tighten_mask_and_bbox_removes_thin_wire_and_speckle() {
        let mw = 32usize;
        let mh = 32usize;
        let mut data = vec![0u8; mw * mh];
        // Main compact body: [10..20) x [10..20)
        for y in 10..20 {
            for x in 10..20 {
                data[y * mw + x] = 255;
            }
        }
        // Thin 1px horizontal wire sticking out to x=28 (must be severed by 1px opening)
        for x in 20..28 {
            data[15 * mw + x] = 255;
        }
        // Disconnected speckle at (2, 2)
        data[2 * mw + 2] = 255;

        let mut det = Detection {
            bbox: BoundingBox {
                x0: 2.0,
                y0: 2.0,
                x1: 28.0,
                y1: 20.0,
            },
            score: 0.9,
            iou_score: 0.85,
            instance_id: Some(1),
            mask: Mask {
                width: mw as u32,
                height: mh as u32,
                iou_score: 0.85,
                obj_score: 0.9,
                instance_id: Some(1),
                data,
            },
        };

        let updated = OneShotAutoLabeler::tighten_mask_and_bbox(&mut det, 0.12);
        assert!(updated);
        assert!((det.bbox.x0 - 10.0).abs() < 1e-3);
        assert!((det.bbox.y0 - 10.0).abs() < 1e-3);
        assert!((det.bbox.x1 - 20.0).abs() < 1e-3);
        assert!((det.bbox.y1 - 20.0).abs() < 1e-3);
        assert_eq!(det.mask.data[2 * mw + 2], 0);
        assert_eq!(det.mask.data[15 * mw + 25], 0);
    }

    #[test]
    fn test_layer3_dino_crop_gallery_scoring() {
        let mut lbl = OneShotAutoLabeler::new(AutoLabelParams::default());
        assert!(!lbl.has_dino_crop_gallery());
        let mut sig0 = make_sig(
            vec![1.0, 0.0],
            vec![],
            vec![1.0, 0.0],
            100.0,
            184.0,
            1920.0,
            1080.0,
        );
        sig0.proto_dino_crop = Some(vec![1.0, 0.0, 0.0]);
        let mut sig1 = make_sig(
            vec![0.0, 1.0],
            vec![],
            vec![0.0, 1.0],
            100.0,
            184.0,
            1920.0,
            1080.0,
        );
        sig1.proto_dino_crop = Some(vec![0.0, 1.0, 0.0]);
        lbl.gallery.push(sig0);
        lbl.gallery.push(sig1);
        assert!(lbl.has_dino_crop_gallery());

        let s_match = lbl.score_dino_crop_gallery(&[0.0, 0.96, 0.28]).unwrap();
        let s_noise = lbl.score_dino_crop_gallery(&[0.0, 0.0, 1.0]).unwrap();
        assert!(s_match >= lbl.params.l3_min_crop_cosine);
        assert!(s_noise < lbl.params.l3_min_crop_cosine);
    }

    #[test]
    fn test_sample_heatmap_pvs_prompts_separates_object_from_leaked_background() {
        let (gw, gh) = (10usize, 10usize);
        let (mw, mh) = (100usize, 100usize);
        let mut heat = vec![0.0f32; gw * gh];
        // True object sits only in the lower half (rows 6..9, cols 2..8)
        for gy in 6..9 {
            for gx in 2..8 {
                heat[gy * gw + gx] = 0.9;
            }
        }
        // Pass 1 mask leaked upward into background rows 2..6 (y in 20..90, x in 20..80)
        let mut mask_data = vec![0u8; mw * mh];
        for y in 20..90 {
            for x in 20..80 {
                mask_data[y * mw + x] = 255;
            }
        }
        let det1 = Detection {
            bbox: BoundingBox {
                x0: 20.0,
                y0: 20.0,
                x1: 80.0,
                y1: 90.0,
            },
            score: 0.8,
            iou_score: 0.8,
            instance_id: Some(0),
            mask: Mask {
                width: mw as u32,
                height: mh as u32,
                iou_score: 0.8,
                obj_score: 0.9,
                instance_id: Some(0),
                data: mask_data,
            },
        };

        let (pos_pts, neg_pts, heat_box_opt) =
            OneShotAutoLabeler::sample_heatmap_pvs_prompts(
                &heat, gw, gh, &det1, 1000.0, 1000.0, 1024.0, 2, 4,
            );
        assert!(!pos_pts.is_empty());
        assert!(!neg_pts.is_empty());
        // Positive points must fall inside object region (y >= 60% of 1024)
        assert!(pos_pts.iter().all(|p| p.y >= 600.0));
        // Negative points must fall inside leaked upper background region (y < 60% of 1024)
        assert!(neg_pts.iter().all(|p| p.y < 600.0));
        // Heat-guided box should drop the leaked upper background (y0 ~ 600 px, not 200 px)
        let hb = heat_box_opt.expect("heat_box_px should exist");
        assert!(hb.y0 >= 590.0 && hb.y1 <= 910.0);
    }
}
