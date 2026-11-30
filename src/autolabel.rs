use std::cmp::Ordering;
use std::collections::BinaryHeap;

use candle_core::Tensor;
use image::DynamicImage;
use serde::{Deserialize, Serialize};
use tracing::{debug, info};

use crate::engine::EdgeTamEngine;
use crate::error::{EdgeTamError, Result};
use crate::osnet::{MaskCropper, OsNetInt8};
use crate::similar::SimilarFinder;
use crate::types::{BoundingBox, Detection, PvsParams};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AutoLabelParams {
    pub peak_ratio: f32,
    pub flood_ratio: f32,
    pub min_fpn_cosine: f32,
    pub min_reid_cosine: f32,
    pub accept_threshold: f32,
    pub high_conf_threshold: f32,
    pub max_gallery_size: usize,
    pub nms_iou_threshold: f32,
    pub min_iou_score: f32,
    pub min_obj_score: f32,
    pub max_area_ratio: f32,
    pub min_area_ratio: f32,
    pub w_fpn: f32,
    pub w_reid: f32,
    pub w_iou: f32,
}

impl Default for AutoLabelParams {
    fn default() -> Self {
        Self {
            peak_ratio: 0.50,
            flood_ratio: 0.40,
            min_fpn_cosine: 0.58,
            min_reid_cosine: 0.48,
            accept_threshold: 0.60,
            high_conf_threshold: 0.80,
            max_gallery_size: 8,
            nms_iou_threshold: 0.45,
            min_iou_score: 0.40,
            min_obj_score: 0.35,
            max_area_ratio: 4.5,
            min_area_ratio: 0.35,
            w_fpn: 0.40,
            w_reid: 0.45,
            w_iou: 0.15,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ExemplarSignature {
    pub proto_fpn: Vec<f32>,
    pub proto_reid: Vec<f32>,
    pub area_norm: f32,
    pub w_norm: f32,
    pub h_norm: f32,
}

#[derive(Debug, Clone, Serialize)]
pub struct AutoLabelMatch {
    pub detection: Detection,
    pub s_fpn: f32,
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

/// One-shot dataset AutoLabel engine combining EdgeTAM mask feature-mapping + OSNet INT8 Re-ID.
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

    /// Extract L2-normalized FPN spatial vectors `[H * W * D]` and `(D, H, W)`.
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

    /// Pick the decoder mask (among the 4 SAM mask heads) that best matches `target_box_px` in `[0..iw, 0..ih]`.
    fn select_mask_for_box(
        dec_out: &crate::model::mask_decoder::SamDecoderOutput,
        target_box_px: &BoundingBox,
        iw: f32,
        ih: f32,
        fill_hole_area: usize,
    ) -> Result<Detection> {
        let ious = dec_out.iou_pred.squeeze(0)?.to_vec1::<f32>()?;
        let obj_logit = dec_out.obj_score.flatten_all()?.to_vec1::<f32>()?[0];
        let obj_score = 1.0 / (1.0 + (-obj_logit).exp());
        let (_, n_masks, mh, mw) = dec_out.masks.dims4()?;

        let mut best_score = f32::NEG_INFINITY;
        let mut best_det: Option<Detection> = None;

        for m in 0..n_masks {
            let logits = dec_out.masks.narrow(1, m, 1)?.flatten_all()?.to_vec1::<f32>()?;
            let bin_mask: Vec<u8> = logits.iter().map(|&v| if v > 0.0 { 255 } else { 0 }).collect();
            let (mut min_x, mut min_y, mut max_x, mut max_y) = (mw, mh, 0usize, 0usize);
            let mut has_fg = false;
            for (p, &val) in bin_mask.iter().enumerate() {
                if val > 0 {
                    let y = p / mw;
                    let x = p % mw;
                    min_x = min_x.min(x);
                    min_y = min_y.min(y);
                    max_x = max_x.max(x);
                    max_y = max_y.max(y);
                    has_fg = true;
                }
            }
            let mask_bbox = if has_fg {
                BoundingBox {
                    x0: min_x as f32,
                    y0: min_y as f32,
                    x1: (max_x + 1) as f32,
                    y1: (max_y + 1) as f32,
                }
            } else {
                BoundingBox::default()
            };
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
                best_det = Some(Detection {
                    bbox: mask_bbox,
                    score: ious[m] * obj_score,
                    iou_score: ious[m],
                    instance_id: Some(0),
                    mask: crate::types::Mask {
                        width: mw as u32,
                        height: mh as u32,
                        iou_score: ious[m],
                        obj_score,
                        instance_id: Some(0),
                        data: bin_mask,
                    },
                });
            }
        }
        let _ = fill_hole_area;
        best_det.ok_or_else(|| EdgeTamError::InvalidState("no masks in decoder output".into()))
    }

    /// Enroll 1 exemplar object from `dyn_img` + `exemplar_box_px` (original image pixel coords).
    pub fn enroll(
        &mut self,
        engine: &mut EdgeTamEngine,
        osnet: &OsNetInt8,
        dyn_img: &DynamicImage,
        exemplar_box_px: BoundingBox,
    ) -> Result<Detection> {
        let (iw, ih) = (dyn_img.width() as f32, dyn_img.height() as f32);
        let (input_t, _) = engine.preprocess_dynamic_image(dyn_img.clone())?;
        let model = engine
            .model
            .as_ref()
            .ok_or_else(|| EdgeTamError::InvalidState("model not loaded".into()))?;
        let fpn_feats = model.encode_image(&input_t)?;
        let img_sz = model.hparams.img_size as f32;

        let box_model = BoundingBox {
            x0: exemplar_box_px.x0 * img_sz / iw,
            y0: exemplar_box_px.y0 * img_sz / ih,
            x1: exemplar_box_px.x1 * img_sz / iw,
            y1: exemplar_box_px.y1 * img_sz / ih,
        };
        let pvs = PvsParams {
            pos_points: Vec::new(),
            neg_points: Vec::new(),
            bbox: Some(box_model),
            multimask: false,
        };
        let dec_out = model.segment_pvs(&fpn_feats, &pvs)?;
        let det = Self::select_mask_for_box(&dec_out, &exemplar_box_px, iw, ih, 16)?;

        let (nr, d, h, w) = Self::normalized_fpn_grid(&fpn_feats[2])?;
        let norm_box = BoundingBox {
            x0: exemplar_box_px.x0 / iw,
            y0: exemplar_box_px.y0 / ih,
            x1: exemplar_box_px.x1 / iw,
            y1: exemplar_box_px.y1 / ih,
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

        let (crop_t, _) = MaskCropper::extract_masked_crop(
            dyn_img,
            &exemplar_box_px,
            &det.mask.data,
            det.mask.width,
            det.mask.height,
            osnet.input_w,
            osnet.input_h,
            &osnet.device,
        )?;
        let proto_reid = osnet
            .forward(&crop_t)?
            .squeeze(0)?
            .to_vec1::<f32>()?;

        let w_norm = (exemplar_box_px.x1 - exemplar_box_px.x0).max(1.0) / iw;
        let h_norm = (exemplar_box_px.y1 - exemplar_box_px.y0).max(1.0) / ih;
        let area_norm = w_norm * h_norm;

        self.gallery.clear();
        self.gallery.push(ExemplarSignature {
            proto_fpn,
            proto_reid,
            area_norm,
            w_norm,
            h_norm,
        });

        info!(iou = det.iou_score, area_norm, "enrolled exemplar signature");
        Ok(det)
    }

    /// Discover, snap, verify, and label matching objects in a target image (continuous or discrete).
    pub fn predict_image(
        &mut self,
        engine: &EdgeTamEngine,
        osnet: &OsNetInt8,
        dyn_img: &DynamicImage,
    ) -> Result<Vec<AutoLabelMatch>> {
        if self.gallery.is_empty() {
            return Err(EdgeTamError::InvalidState(
                "autolabel gallery is empty — call /autolabel/enroll first".into(),
            ));
        }

        let (iw, ih) = (dyn_img.width() as f32, dyn_img.height() as f32);
        let (input_t, _) = engine.preprocess_dynamic_image(dyn_img.clone())?;
        let model = engine
            .model
            .as_ref()
            .ok_or_else(|| EdgeTamError::InvalidState("model not loaded".into()))?;
        let fpn_feats = model.encode_image(&input_t)?;
        let img_sz = model.hparams.img_size as f32;

        let (nr, d, h, w) = Self::normalized_fpn_grid(&fpn_feats[2])?;
        let wh = w * h;

        // 1. Cross-image cosine heatmap (max across gallery prototypes)
        let mut heat = vec![0.0f32; wh];
        let mut hmax = 0.0f32;
        for idx in 0..wh {
            let off = idx * d;
            let mut best_cos = -1.0f32;
            for sig in &self.gallery {
                let c = Self::cosine(&nr[off..off + d], &sig.proto_fpn);
                if c > best_cos {
                    best_cos = c;
                }
            }
            heat[idx] = best_cos;
            if best_cos > hmax {
                hmax = best_cos;
            }
        }

        // 2. Scale-adaptive dynamic peak detection based on exemplar size on FPN grid
        let rx = ((self.gallery[0].w_norm * w as f32 * 0.45).round() as isize).max(3);
        let ry = ((self.gallery[0].h_norm * h as f32 * 0.45).round() as isize).max(3);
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

        // 3. Priority-flood watershed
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

        // 4. Candidate boxes in pixel coordinates
        let mut cands: Vec<BoundingBox> = Vec::new();
        let mut lsum = vec![0.0f32; d];
        for li in 0..peaks.len() {
            lsum.fill(0.0);
            let mut area = 0usize;
            let (mut x0, mut y0, mut x1, mut y1) = (w, h, 0usize, 0usize);
            for y in 0..h {
                for x in 0..w {
                    if comp[y * w + x] == li as i32 {
                        let off = (y * w + x) * d;
                        for c in 0..d {
                            lsum[c] += nr[off + c];
                        }
                        area += 1;
                        x0 = x0.min(x);
                        y0 = y0.min(y);
                        x1 = x1.max(x);
                        y1 = y1.max(y);
                    }
                }
            }
            if area < 4 {
                continue;
            }
            let s = lsum.iter().map(|&v| v * v).sum::<f32>().sqrt() + 1e-6;
            let layer_vec: Vec<f32> = lsum.iter().map(|&v| v / s).collect();
            let best_cos = self
                .gallery
                .iter()
                .map(|sig| Self::cosine(&layer_vec, &sig.proto_fpn))
                .fold(-1.0f32, f32::max);
            if best_cos < self.params.min_fpn_cosine {
                continue;
            }
            cands.push(BoundingBox {
                x0: x0 as f32 * iw / w as f32,
                y0: y0 as f32 * ih / h as f32,
                x1: (x1 + 1) as f32 * iw / w as f32,
                y1: (y1 + 1) as f32 * ih / h as f32,
            });
        }

        // 5. Snap via PVS + Mask-mapped FPN + Mask-filtered OSNet INT8 verification
        let ref_area = self.gallery[0].area_norm;
        let mut accepted: Vec<AutoLabelMatch> = Vec::new();

        for cand in cands {
            let box_model = BoundingBox {
                x0: cand.x0 * img_sz / iw,
                y0: cand.y0 * img_sz / ih,
                x1: cand.x1 * img_sz / iw,
                y1: cand.y1 * img_sz / ih,
            };
            let pvs = PvsParams {
                pos_points: Vec::new(),
                neg_points: Vec::new(),
                bbox: Some(box_model),
                multimask: false,
            };
            let dec_out = model.segment_pvs(&fpn_feats, &pvs)?;
            let det = Self::select_mask_for_box(&dec_out, &cand, iw, ih, 16)?;

            if det.iou_score < self.params.min_iou_score
                || det.mask.obj_score < self.params.min_obj_score
            {
                continue;
            }

            let sx = iw / det.mask.width as f32;
            let sy = ih / det.mask.height as f32;
            let det_px = BoundingBox {
                x0: det.bbox.x0 * sx,
                y0: det.bbox.y0 * sy,
                x1: det.bbox.x1 * sx,
                y1: det.bbox.y1 * sy,
            };
            let det_area_norm = ((det_px.x1 - det_px.x0).max(0.0)
                * (det_px.y1 - det_px.y0).max(0.0))
                / (iw * ih);
            if ref_area > 0.0
                && (det_area_norm > self.params.max_area_ratio * ref_area
                    || det_area_norm < self.params.min_area_ratio * ref_area)
            {
                continue;
            }

            let norm_box = BoundingBox {
                x0: det_px.x0 / iw,
                y0: det_px.y0 / ih,
                x1: det_px.x1 / iw,
                y1: det_px.y1 / ih,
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
            let s_fpn = self
                .gallery
                .iter()
                .map(|sig| Self::cosine(&cand_fpn, &sig.proto_fpn))
                .fold(-1.0f32, f32::max);

            let (crop_t, _) = MaskCropper::extract_masked_crop(
                dyn_img,
                &det_px,
                &det.mask.data,
                det.mask.width,
                det.mask.height,
                osnet.input_w,
                osnet.input_h,
                &osnet.device,
            )?;
            let cand_reid = osnet.forward(&crop_t)?.squeeze(0)?.to_vec1::<f32>()?;
            let s_reid = self
                .gallery
                .iter()
                .map(|sig| Self::cosine(&cand_reid, &sig.proto_reid))
                .fold(-1.0f32, f32::max);

            if s_fpn < self.params.min_fpn_cosine || s_reid < self.params.min_reid_cosine {
                continue;
            }

            let s_final = self.params.w_fpn * s_fpn
                + self.params.w_reid * s_reid
                + self.params.w_iou * det.iou_score;

            if s_final >= self.params.accept_threshold {
                if s_final >= self.params.high_conf_threshold
                    && self.gallery.len() < self.params.max_gallery_size
                {
                    self.gallery.push(ExemplarSignature {
                        proto_fpn: cand_fpn,
                        proto_reid: cand_reid,
                        area_norm: det_area_norm,
                        w_norm: (det_px.x1 - det_px.x0).max(1.0) / iw,
                        h_norm: (det_px.y1 - det_px.y0).max(1.0) / ih,
                    });
                }
                accepted.push(AutoLabelMatch {
                    detection: det,
                    s_fpn,
                    s_reid,
                    s_final,
                });
            }
        }

        // 6. NMS on accepted detections
        accepted.sort_by(|a, b| b.s_final.total_cmp(&a.s_final));
        let mut kept: Vec<AutoLabelMatch> = Vec::with_capacity(accepted.len());
        for m in accepted {
            let overlaps = kept.iter().any(|k| {
                SimilarFinder::box_iou(&k.detection.bbox, &m.detection.bbox)
                    > self.params.nms_iou_threshold
            });
            if !overlaps {
                kept.push(m);
            }
        }

        debug!(
            peaks = peaks.len(),
            accepted = kept.len(),
            gallery = self.gallery.len(),
            "autolabel predict_image complete"
        );
        Ok(kept)
    }
}
