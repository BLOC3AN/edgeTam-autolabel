use std::cmp::Ordering;
use std::collections::BinaryHeap;

use candle_core::Tensor;
use tracing::debug;

use crate::error::{EdgeTamError, Result};
use crate::types::BoundingBox;

/// Parameters for zero-shot exemplar-based "Find Similar Objects" search.
#[derive(Debug, Clone)]
pub struct FindSimilarParams {
    pub exemplar_box: BoundingBox,
    pub peak_ratio: f32,
    pub flood_ratio: f32,
    pub cosine_threshold: f32,
    pub merge_overlap_ratio: f32,
    pub max_area_ratio: f32,
    pub exemplar_iou_threshold: f32,
}

impl FindSimilarParams {
    pub fn with_exemplar(exemplar_box: BoundingBox) -> Self {
        Self {
            exemplar_box,
            peak_ratio: 0.55,
            flood_ratio: 0.45,
            cosine_threshold: 0.75,
            merge_overlap_ratio: 0.15,
            max_area_ratio: 4.0,
            exemplar_iou_threshold: 0.5,
        }
    }
}

/// Candidate box produced by heatmap peak + watershed before PVS snapping.
#[derive(Debug, Clone)]
pub struct SimilarCandidate {
    pub bbox: BoundingBox,
    pub cosine_score: f32,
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

/// Zero-shot similar-object finder using FPN cosine heatmap, 7x7 peak detection, and priority-flood watershed.
pub struct SimilarFinder;

impl SimilarFinder {
    pub fn box_iou(a: &BoundingBox, b: &BoundingBox) -> f32 {
        let ix0 = a.x0.max(b.x0);
        let iy0 = a.y0.max(b.y0);
        let ix1 = a.x1.min(b.x1);
        let iy1 = a.y1.min(b.y1);
        let inter = (ix1 - ix0).max(0.0) * (iy1 - iy0).max(0.0);
        let a_area = (a.x1 - a.x0).max(0.0) * (a.y1 - a.y0).max(0.0);
        let b_area = (b.x1 - b.x0).max(0.0) * (b.y1 - b.y0).max(0.0);
        let union = a_area + b_area - inter;
        if union > 0.0 {
            inter / union
        } else {
            0.0
        }
    }

    /// Find candidate boxes on coarsest FPN feature map `[1, D, H, W]` matching `exemplar_box` in `[0..img_size]`.
    pub fn find_candidates(
        feat_bchw: &Tensor,
        img_size: usize,
        params: &FindSimilarParams,
    ) -> Result<Vec<SimilarCandidate>> {
        let (b, d, h, w) = feat_bchw.dims4()?;
        if b != 1 || d == 0 || h == 0 || w == 0 {
            return Err(EdgeTamError::InvalidState(format!(
                "invalid feature shape for find_similar: [{b}, {d}, {h}, {w}]"
            )));
        }

        // Convert [1, D, H, W] -> [H, W, D] on CPU for fast spatial access.
        let feat_hwc = feat_bchw
            .squeeze(0)?
            .permute((1, 2, 0))?
            .contiguous()?
            .flatten_all()?
            .to_vec1::<f32>()?;

        let wh = w * h;
        let mut nr = vec![0.0f32; wh * d];
        for idx in 0..wh {
            let off = idx * d;
            let mut sq = 0.0f32;
            for c in 0..d {
                let v = feat_hwc[off + c];
                sq += v * v;
            }
            let inv = 1.0 / (sq.sqrt() + 1e-6);
            for c in 0..d {
                nr[off + c] = feat_hwc[off + c] * inv;
            }
        }

        let img_f = img_size as f32;
        let gx0 = ((params.exemplar_box.x0 / img_f * w as f32) as isize).clamp(0, w as isize - 1) as usize;
        let gy0 = ((params.exemplar_box.y0 / img_f * h as f32) as isize).clamp(0, h as isize - 1) as usize;
        let gx1 = ((params.exemplar_box.x1 / img_f * w as f32) as isize).clamp(0, w as isize - 1) as usize;
        let gy1 = ((params.exemplar_box.y1 / img_f * h as f32) as isize).clamp(0, h as isize - 1) as usize;
        if gx1 < gx0 || gy1 < gy0 {
            return Ok(Vec::new());
        }

        let mut proto = vec![0.0f32; d];
        let mut cnt = 0usize;
        for y in gy0..=gy1 {
            for x in gx0..=gx1 {
                let off = (y * w + x) * d;
                for c in 0..d {
                    proto[c] += nr[off + c];
                }
                cnt += 1;
            }
        }
        if cnt == 0 {
            return Ok(Vec::new());
        }
        let mut proto_sq = 0.0f32;
        for v in &mut proto {
            *v /= cnt as f32;
            proto_sq += *v * *v;
        }
        let proto_norm = proto_sq.sqrt() + 1e-6;
        for v in &mut proto {
            *v /= proto_norm;
        }

        // 1. Cosine similarity heatmap
        let mut heat = vec![0.0f32; wh];
        let mut hmax = 0.0f32;
        for idx in 0..wh {
            let off = idx * d;
            let mut s = 0.0f32;
            for c in 0..d {
                s += nr[off + c] * proto[c];
            }
            heat[idx] = s;
            if s > hmax {
                hmax = s;
            }
        }

        // 2. Peak detection via 7x7 local maximum filter
        let mut peaks = Vec::new();
        let peak_thr = params.peak_ratio * hmax;
        for y in 0..h {
            for x in 0..w {
                let v = heat[y * w + x];
                if v < peak_thr {
                    continue;
                }
                let mut is_max = true;
                'nbr: for dy in -3isize..=3 {
                    let qy = y as isize + dy;
                    if qy < 0 || qy >= h as isize {
                        continue;
                    }
                    for dx in -3isize..=3 {
                        let qx = x as isize + dx;
                        if qx < 0 || qx >= w as isize {
                            continue;
                        }
                        let q_idx = qy as usize * w + qx as usize; let hq = heat[q_idx]; if hq > v || (hq == v && q_idx < (y * w + x)) {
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
        if peaks.is_empty() {
            return Ok(Vec::new());
        }

        // 3. Priority-flood watershed from peaks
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

        // 4. Average cosine per watershed layer + grid-to-image bounding boxes
        let mut cands = Vec::new();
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
            let cosv: f32 = lsum.iter().zip(proto.iter()).map(|(&a, &b)| (a / s) * b).sum();
            if cosv <= params.cosine_threshold {
                continue;
            }
            cands.push(SimilarCandidate {
                bbox: BoundingBox {
                    x0: x0 as f32 * img_f / w as f32,
                    y0: y0 as f32 * img_f / h as f32,
                    x1: (x1 + 1) as f32 * img_f / w as f32,
                    y1: (y1 + 1) as f32 * img_f / h as f32,
                },
                cosine_score: cosv,
            });
        }

        // 5. Merge overlapping candidates, filter oversized and exemplar duplicates
        let mut merged = true;
        while merged {
            merged = false;
            'outer: for i in 0..cands.len() {
                for j in (i + 1)..cands.len() {
                    let a = &cands[i].bbox;
                    let b = &cands[j].bbox;
                    let inter = (a.x1.min(b.x1) - a.x0.max(b.x0)).max(0.0)
                        * (a.y1.min(b.y1) - a.y0.max(b.y0)).max(0.0);
                    let a_area = (a.x1 - a.x0) * (a.y1 - a.y0);
                    let b_area = (b.x1 - b.x0) * (b.y1 - b.y0);
                    let min_a = a_area.min(b_area);
                    if min_a > 0.0 && inter > params.merge_overlap_ratio * min_a {
                        cands[i].bbox = BoundingBox {
                            x0: a.x0.min(b.x0),
                            y0: a.y0.min(b.y0),
                            x1: a.x1.max(b.x1),
                            y1: a.y1.max(b.y1),
                        };
                        cands[i].cosine_score = cands[i].cosine_score.max(cands[j].cosine_score);
                        cands.remove(j);
                        merged = true;
                        break 'outer;
                    }
                }
            }
        }

        let ex_area = (params.exemplar_box.x1 - params.exemplar_box.x0).max(0.0)
            * (params.exemplar_box.y1 - params.exemplar_box.y0).max(0.0);
        cands.retain(|c| {
            let c_area = (c.bbox.x1 - c.bbox.x0) * (c.bbox.y1 - c.bbox.y0);
            if ex_area > 0.0 && c_area > params.max_area_ratio * ex_area {
                return false;
            }
            Self::box_iou(&c.bbox, &params.exemplar_box) <= params.exemplar_iou_threshold
        });

        debug!(peaks = peaks.len(), candidates = cands.len(), "find_similar candidates computed");
        Ok(cands)
    }
}
