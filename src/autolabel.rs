use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};
use std::time::{Duration, Instant};

use candle_core::Tensor;
use image::imageops::FilterType;
use image::DynamicImage;
use serde::{Deserialize, Serialize};
use tracing::{debug, info};

use crate::dinov3::DinoV3VitS16;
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
        }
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
        )
    }

    /// Enroll 1 exemplar using pre-encoded `fpn_feats` and `dense_feat` (DINOv3 patch map or `fpn_feats[2]`),
    /// optionally guided by pixel-space `pos_points_px` (keep) and `neg_points_px` (exclude & add to bg bank).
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
            multimask: false,
        };
        let dec_out = model.segment_pvs(&fpn_feats, &pvs)?;
        let (det, _) = Self::select_mask_for_box(&dec_out, &exemplar_box_px, iw, ih)?;

        // Use the tight mask bbox in pixel coordinates for clean OSNet crop & geometry profile
        let tight_px = BoundingBox {
            x0: det.bbox.x0 * iw / det.mask.width as f32,
            y0: det.bbox.y0 * ih / det.mask.height as f32,
            x1: det.bbox.x1 * iw / det.mask.width as f32,
            y1: det.bbox.y1 * ih / det.mask.height as f32,
        };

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
            "enrolled exemplar with background prototype bank"
        );

        self.gallery.clear();
        self.gallery.push(ExemplarSignature {
            proto_fpn,
            bg_protos,
            proto_reid,
            area_norm,
            w_norm,
            h_norm,
            ref_w_px,
            ref_h_px,
        });

        info!(iou = det.iou_score, w_norm, h_norm, "enrolled ref exemplar signature");
        Ok(det)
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
        if self.gallery.is_empty() {
            return Err(EdgeTamError::InvalidState(
                "autolabel gallery is empty — call /autolabel/enroll first".into(),
            ));
        }

        let ref_sig = &self.gallery[0];
        let (iw, ih) = (dyn_img.width() as f32, dyn_img.height() as f32);
        let img_sz = model.hparams.img_size as f32;
        let eff_w_norm = (ref_sig.w_norm * scale_to_tile.0).min(1.0);
        let eff_h_norm = (ref_sig.h_norm * scale_to_tile.1).min(1.0);
        let eff_area_norm = (ref_sig.area_norm * scale_to_tile.0 * scale_to_tile.1).min(1.0);

        let (nr, d, h, w) = Self::normalized_fpn_grid(dense_feat)?;
        let wh = w * h;

        // ── LAYER 1: Contrastive foreground-vs-background candidate discovery ──
        let has_bg = !ref_sig.bg_protos.is_empty();
        let mut heat = vec![0.0f32; wh];
        let mut hmax = 0.0f32;
        for idx in 0..wh {
            let off = idx * d;
            let cell = &nr[off..off + d];
            let s_fg = Self::cosine(cell, &ref_sig.proto_fpn);
            let val = if has_bg {
                let s_bg = Self::max_bg_cosine(cell, &ref_sig.bg_protos);
                let margin = s_fg - s_bg;
                if margin < self.params.l1_min_fg_bg_margin {
                    0.0
                } else {
                    s_fg * (0.5 + 0.5 * margin.clamp(0.0, 1.0))
                }
            } else {
                s_fg
            };
            heat[idx] = val;
            if val > hmax {
                hmax = val;
            }
        }
        if hmax <= 0.0 {
            debug!(object_id, "all cells suppressed by background contrast at Layer 1");
            return Ok(Vec::new());
        }

        let expected_cells = eff_area_norm * (w * h) as f32;
        let min_l1_cells = (expected_cells * 0.15).round().clamp(1.0, 4.0) as usize;
        let min_prop_w = eff_w_norm * iw * 0.85;
        let min_prop_h = eff_h_norm * ih * 0.85;

        let clusters: Vec<Vec<usize>> = if self.params.use_meanshift {
            Self::bilateral_meanshift_clusters(
                &nr,
                &heat,
                d,
                h,
                w,
                hmax,
                eff_w_norm,
                eff_h_norm,
                self.params.flood_ratio,
                min_l1_cells,
            )
        } else {
            let rx = ((eff_w_norm * w as f32 * 0.45).round() as isize).max(2);
            let ry = ((eff_h_norm * h as f32 * 0.45).round() as isize).max(2);
            let mut peaks = Vec::new();
            let peak_thr = self.params.peak_ratio * hmax;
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
            let flood_thr = self.params.flood_ratio * hmax;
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
            let cos_ref = Self::cosine(&layer_vec, &ref_sig.proto_fpn);
            let cos_bg = Self::max_bg_cosine(&layer_vec, &ref_sig.bg_protos);
            if cos_ref < self.params.l1_min_fpn_cosine
                || (has_bg && (cos_ref - cos_bg) < self.params.l1_min_fg_bg_margin)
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
        l1_cands.truncate(self.params.l1_max_candidates);

        // SLIC-Guided Boundary Snapping: refine L1 proposals to pixel-accurate superpixel edges.
        if self.params.slic_guided && !l1_cands.is_empty() {
            l1_cands = Self::slic_snap_proposals(
                dyn_img,
                &heat,
                w,
                h,
                l1_cands,
                self.params.slic_num_superpixels,
            );
        }

        // ── LAYER 2: Tight-box PVS refinement + strict ref OSNet/FPN verification ──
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

            // Pass 2 (tight-box refinement: tighten box to largest mask component + centroid point)
            let tight_px1 = BoundingBox {
                x0: det1.bbox.x0 * iw / det1.mask.width as f32,
                y0: det1.bbox.y0 * ih / det1.mask.height as f32,
                x1: det1.bbox.x1 * iw / det1.mask.width as f32,
                y1: det1.bbox.y1 * ih / det1.mask.height as f32,
            };
            let box_m2 = BoundingBox {
                x0: tight_px1.x0 * img_sz / iw,
                y0: tight_px1.y0 * img_sz / ih,
                x1: tight_px1.x1 * img_sz / iw,
                y1: tight_px1.y1 * img_sz / ih,
            };
            let mut pos_pts = Vec::new();
            if let Some((cx, cy)) = centroid1 {
                pos_pts.push(Point {
                    x: cx * img_sz / det1.mask.width as f32,
                    y: cy * img_sz / det1.mask.height as f32,
                });
            }
            let pvs2 = PvsParams {
                pos_points: pos_pts,
                neg_points: Vec::new(),
                bbox: Some(box_m2),
                multimask: false,
            };
            let dec2 = model.segment_pvs(&fpn_feats, &pvs2)?;
            let (det, _) = Self::select_mask_for_box(&dec2, &tight_px1, iw, ih)?;

            if det.iou_score < self.params.min_iou_score
                || det.mask.obj_score < self.params.min_obj_score
            {
                continue;
            }

            let tight_px = BoundingBox {
                x0: det.bbox.x0 * iw / det.mask.width as f32,
                y0: det.bbox.y0 * ih / det.mask.height as f32,
                x1: det.bbox.x1 * iw / det.mask.width as f32,
                y1: det.bbox.y1 * ih / det.mask.height as f32,
            };
            let det_area_norm = ((tight_px.x1 - tight_px.x0).max(0.0)
                * (tight_px.y1 - tight_px.y0).max(0.0))
                / (iw * ih);
            if eff_area_norm > 0.0
                && (det_area_norm > self.params.l1_max_area_ratio * eff_area_norm
                    || det_area_norm < self.params.l1_min_area_ratio * eff_area_norm)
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
            let s_fpn = Self::cosine(&cand_fpn, &ref_sig.proto_fpn);
            let s_bg = Self::max_bg_cosine(&cand_fpn, &ref_sig.bg_protos);
            if has_bg && (s_fpn - s_bg) < self.params.l2_min_fg_bg_margin {
                debug!(
                    object_id,
                    s_fpn,
                    s_bg,
                    margin = s_fpn - s_bg,
                    "rejected candidate by L2 fg-bg contrast gate"
                );
                continue;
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
            let cand_reid = osnet.forward(&crop_t)?.squeeze(0)?.to_vec1::<f32>()?;
            let s_reid = Self::cosine(&cand_reid, &ref_sig.proto_reid);

            let scale_ratio = (det_area_norm / eff_area_norm.max(1e-6)).max(1e-6);
            let s_scale = (-scale_ratio.ln().abs()).exp();
            let s_final = self.params.w_fpn * s_fpn
                + self.params.w_reid * s_reid
                + self.params.w_scale * s_scale;

            if s_fpn >= self.params.l2_min_fpn_cosine
                && s_reid >= self.params.l2_min_reid_cosine
                && s_final >= self.params.l2_accept_threshold
            {
                verified.push(AutoLabelMatch {
                    object_id,
                    detection: det,
                    s_fpn,
                    s_bg,
                    s_reid,
                    s_final,
                });
            }
        }

        // NMS + Relative-margin filtering when multiple boxes survive Layer 2
        verified.sort_by(|a, b| b.s_final.total_cmp(&a.s_final));
        let mut kept: Vec<AutoLabelMatch> = Vec::with_capacity(verified.len());
        let best_score = verified.first().map(|m| m.s_final).unwrap_or(0.0);
        for m in verified {
            if m.s_final < best_score - self.params.l2_relative_margin {
                continue;
            }
            let overlaps = kept.iter().any(|k| {
                SimilarFinder::box_iou(&k.detection.bbox, &m.detection.bbox)
                    > self.params.nms_iou_threshold
            });
            if !overlaps {
                kept.push(m);
            }
        }

        debug!(
            clusters = n_clusters,
            kept = kept.len(),
            best_score,
            meanshift = self.params.use_meanshift,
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
    pub fn enroll_batch(
        &mut self,
        session_id: &str,
        engine: &EdgeTamEngine,
        osnet: &OsNetInt8,
        dinov3: Option<&DinoV3VitS16>,
        dyn_img: &DynamicImage,
        exemplars: &[EnrollExemplar],
        params: Option<AutoLabelParams>,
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
            let labeler = session
                .labelers
                .entry(obj_id)
                .or_insert_with(|| OneShotAutoLabeler::new(params.clone().unwrap_or_default()));
            if let Some(ref p) = params {
                labeler.params = p.clone();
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
                    "using Scale-Matched SAHI Enroll for small exemplar"
                );
                let tile_det = labeler.enroll_with_feats(
                    model,
                    osnet,
                    &tile_img,
                    &tile_fpn,
                    tile_dense,
                    local_box,
                    &local_pos,
                    &local_neg,
                )?;

                // Normalize stored geometry back to full-image proportions for Adaptive SAHI trigger & scaling
                if let Some(sig) = labeler.gallery.first_mut() {
                    sig.w_norm = sig.ref_w_px / fw;
                    sig.h_norm = sig.ref_h_px / fh;
                    sig.area_norm = sig.w_norm * sig.h_norm;
                }

                // Remap returned exemplar detection back to full-image mask coords
                let dummy_match = AutoLabelMatch {
                    object_id: obj_id,
                    detection: tile_det,
                    s_fpn: 1.0,
                    s_bg: 0.0,
                    s_reid: 1.0,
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
                labeler.enroll_with_feats(
                    model,
                    osnet,
                    dyn_img,
                    fpn_feats,
                    dense_feat,
                    bbox,
                    &item.pos_points,
                    &item.neg_points,
                )?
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

    /// Predict all (or selected) `object_id`s in `session_id` with a SINGLE EdgeTAM + DINOv3 encode
    /// (or Adaptive SAHI tiles when small exemplars are detected), then resolve overlaps by keeping
    /// the higher `s_final`.
    pub fn predict_session(
        &mut self,
        session_id: &str,
        engine: &EdgeTamEngine,
        osnet: &OsNetInt8,
        dinov3: Option<&DinoV3VitS16>,
        dyn_img: &DynamicImage,
        object_ids: Option<&[usize]>,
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

        // Check if Adaptive SAHI should activate (forced or any exemplar < 5 feature cells wide/tall)
        let feat_grid = (model.hparams.img_size / 16).max(1) as f32;
        let mut use_sahi = false;
        let mut sahi_grid = 2usize;
        let mut max_ref_w_px = 0.0f32;
        let mut max_ref_h_px = 0.0f32;
        for &obj_id in &target_ids {
            if let Some(lbl) = session.labelers.get(&obj_id) {
                if let Some(sig) = lbl.gallery.first() {
                    let cells_w = sig.w_norm * feat_grid;
                    let cells_h = sig.h_norm * feat_grid;
                    if lbl.params.sahi_force
                        || (lbl.params.sahi_auto && (cells_w < 5.0 || cells_h < 5.0))
                    {
                        use_sahi = true;
                        sahi_grid = sahi_grid.max(lbl.params.sahi_grid);
                    }
                    max_ref_w_px = max_ref_w_px.max(sig.ref_w_px);
                    max_ref_h_px = max_ref_h_px.max(sig.ref_h_px);
                }
            }
        }

        let mut all_matches = Vec::new();
        if !use_sahi {
            let (input_t, _) = engine.preprocess_dynamic_image(dyn_img.clone())?;
            let fpn_feats = model.encode_image(&input_t)?;
            let dino_grid = match dinov3 {
                Some(d) => Some(d.forward_patch_map(&input_t)?),
                None => None,
            };
            let dense_feat = dino_grid.as_ref().unwrap_or(&fpn_feats[2]);

            for obj_id in &target_ids {
                if let Some(labeler) = session.labelers.get(obj_id) {
                    let mut items = labeler.predict_with_feats(
                        model,
                        osnet,
                        dyn_img,
                        &fpn_feats,
                        dense_feat,
                        *obj_id,
                    )?;
                    for m in &mut items {
                        m.detection.instance_id = Some(*obj_id);
                        m.detection.mask.instance_id = Some(*obj_id);
                    }
                    all_matches.extend(items);
                }
            }
        } else {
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
                full_w,
                full_h,
                "running Adaptive SAHI + SLIC-Guided AutoLabel"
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

                for &obj_id in &target_ids {
                    if let Some(labeler) = session.labelers.get(&obj_id) {
                        let items = labeler.predict_with_feats_scaled(
                            model,
                            osnet,
                            &tile_img,
                            &fpn_feats,
                            dense_feat,
                            obj_id,
                            scale_to_tile,
                        )?;
                        let ref_sig = labeler.gallery.first();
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
                            if touch_internal_edge {
                                if let Some(sig) = ref_sig {
                                    let bw_px =
                                        (m.detection.bbox.x1 - m.detection.bbox.x0) * tw as f32 / tmw;
                                    let bh_px =
                                        (m.detection.bbox.y1 - m.detection.bbox.y0) * th as f32 / tmh;
                                    if bw_px < sig.ref_w_px * 0.75 || bh_px < sig.ref_h_px * 0.75 {
                                        m.s_final *= 0.88;
                                    }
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
        Ok(resolved)
    }
}
