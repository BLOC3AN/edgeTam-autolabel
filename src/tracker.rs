use std::collections::VecDeque;

use candle_core::Tensor;
use tracing::{debug, info};

use crate::error::{EdgeTamError, Result};
use crate::model::mask_decoder::SamDecoderOutput;
use crate::model::EdgeTamModel;
use crate::types::{BoundingBox, Detection, Mask, PvsParams, SegmentationResult, VisualTrackParams};

/// Single memory bank entry for a tracked object instance.
#[derive(Debug, Clone)]
pub struct MemorySlot {
    pub frame_idx: usize,
    pub mem_tokens: Tensor, // [1, M_slot, MD]
    pub obj_ptr: Tensor,    // [1, D]
    pub is_conditioning: bool,
}

/// Tracked object state across video/image sequence frames.
#[derive(Debug)]
pub struct Masklet {
    pub instance_id: usize,
    pub cond_slots: Vec<MemorySlot>,
    pub non_cond_slots: VecDeque<MemorySlot>,
    pub last_bbox: BoundingBox,
    pub last_iou: f32,
    pub frames_since_seen: usize,
}

/// Visual-only multi-frame tracker maintaining masklets and memory banks.
#[derive(Debug)]
pub struct VisualTracker {
    pub params: VisualTrackParams,
    pub frame_index: usize,
    pub next_instance_id: usize,
    pub masklets: Vec<Masklet>,
}

impl VisualTracker {
    pub fn new(params: VisualTrackParams) -> Self {
        Self {
            params,
            frame_index: 0,
            next_instance_id: 0,
            masklets: Vec::new(),
        }
    }

    pub fn reset(&mut self) {
        self.frame_index = 0;
        self.next_instance_id = 0;
        self.masklets.clear();
    }

    /// Register a new tracked instance on the current encoded frame from PVS prompts.
    pub fn add_instance(
        &mut self,
        model: &EdgeTamModel,
        fpn_feats: &[Tensor],
        pvs_params: &PvsParams,
    ) -> Result<Detection> {
        let dec_out = model.segment_pvs(fpn_feats, pvs_params)?;
        let (det, best_idx) = decoder_output_to_detection(
            &dec_out,
            Some(self.next_instance_id),
            self.params.fill_hole_area,
        )?;

        let best_mask = dec_out.masks.narrow(1, best_idx, 1)?; // [1, 1, H4, W4]
        let mem_tokens = model.encode_memory_tokens(&fpn_feats[2], &best_mask)?;
        let obj_ptr = model.project_obj_ptr(&dec_out.sam_token)?;

        let slot = MemorySlot {
            frame_idx: self.frame_index,
            mem_tokens,
            obj_ptr,
            is_conditioning: true,
        };

        let id = self.next_instance_id;
        self.next_instance_id += 1;

        self.masklets.push(Masklet {
            instance_id: id,
            cond_slots: vec![slot],
            non_cond_slots: VecDeque::new(),
            last_bbox: det.bbox,
            last_iou: det.iou_score,
            frames_since_seen: 0,
        });

        info!(instance_id = id, frame = self.frame_index, iou = det.iou_score, "added tracker instance");
        Ok(det)
    }

    /// Propagate all active masklets to the next encoded frame and update their memory banks.
    pub fn propagate_frame(
        &mut self,
        model: &EdgeTamModel,
        fpn_feats: &[Tensor],
    ) -> Result<SegmentationResult> {
        self.frame_index += 1;
        if fpn_feats.len() < 3 {
            return Err(EdgeTamError::InvalidState(
                "expected 3 FPN levels for propagation".into(),
            ));
        }

        let pix_feat = &fpn_feats[2];
        let (_, d, feat_h, feat_w) = pix_feat.dims4()?;
        let curr_pos = model
            .no_mem_pos_enc
            .reshape((1, d, 1, 1))?
            .broadcast_as((1, d, feat_h, feat_w))?
            .contiguous()?;

        let max_non_cond = model.hparams.num_maskmem.saturating_sub(1);
        let mut detections = Vec::with_capacity(self.masklets.len());

        for masklet in &mut self.masklets {
            let (prompt, prompt_pos, num_ptrs) =
                build_memory_prompt(model, masklet)?;

            let conditioned = model.mem_attn.forward(
                pix_feat,
                &curr_pos,
                &prompt,
                &prompt_pos,
                None,
                num_ptrs,
            )?;

            let dec_out = model.decode_conditioned(&conditioned, fpn_feats)?;
            let (det, best_idx) = decoder_output_to_detection(
                &dec_out,
                Some(masklet.instance_id),
                self.params.fill_hole_area,
            )?;

            if det.iou_score >= self.params.assoc_iou_threshold {
                masklet.last_bbox = det.bbox;
                masklet.last_iou = det.iou_score;
                masklet.frames_since_seen = 0;

                let best_mask = dec_out.masks.narrow(1, best_idx, 1)?;
                let mem_tokens = model.encode_memory_tokens(pix_feat, &best_mask)?;
                let obj_ptr = model.project_obj_ptr(&dec_out.sam_token)?;

                if max_non_cond > 0 {
                    if masklet.non_cond_slots.len() >= max_non_cond {
                        masklet.non_cond_slots.pop_front();
                    }
                    masklet.non_cond_slots.push_back(MemorySlot {
                        frame_idx: self.frame_index,
                        mem_tokens,
                        obj_ptr,
                        is_conditioning: false,
                    });
                }
            } else {
                masklet.frames_since_seen += 1;
            }

            detections.push(det);
        }

        debug!(
            frame = self.frame_index,
            tracked = detections.len(),
            "propagated frame"
        );
        Ok(SegmentationResult { detections })
    }
}

fn build_memory_prompt(
    model: &EdgeTamModel,
    masklet: &Masklet,
) -> Result<(Tensor, Tensor, usize)> {
    let md = model.hparams.mem_out_dim;
    let mut mem_parts: Vec<Tensor> = Vec::new();
    let mut pos_parts: Vec<Tensor> = Vec::new();

    for slot in &masklet.cond_slots {
        let m_len = slot.mem_tokens.dim(1)?;
        let tpos = model
            .mem_enc
            .tpos_enc
            .narrow(0, 0, 1)?
            .unsqueeze(0)?
            .broadcast_as((1, m_len, md))?
            .contiguous()?;
        mem_parts.push(slot.mem_tokens.clone());
        pos_parts.push(tpos);
    }

    let n_non_cond = masklet.non_cond_slots.len();
    for (idx, slot) in masklet.non_cond_slots.iter().enumerate() {
        let t_idx = (n_non_cond - idx).min(model.hparams.num_maskmem - 1);
        let m_len = slot.mem_tokens.dim(1)?;
        let tpos = model
            .mem_enc
            .tpos_enc
            .narrow(0, t_idx, 1)?
            .unsqueeze(0)?
            .broadcast_as((1, m_len, md))?
            .contiguous()?;
        mem_parts.push(slot.mem_tokens.clone());
        pos_parts.push(tpos);
    }

    // Append object pointers (projected into MD chunks if needed, here D/MD = 4 tokens per ptr)
    let mut num_ptr_tokens = 0usize;
    let d = model.hparams.neck_dim;
    let chunks_per_ptr = d / md;
    for slot in masklet
        .cond_slots
        .iter()
        .chain(masklet.non_cond_slots.iter())
        .take(model.hparams.max_obj_ptrs)
    {
        let ptr_tokens = slot.obj_ptr.reshape((1, chunks_per_ptr, md))?;
        let ptr_pos = Tensor::zeros((1, chunks_per_ptr, md), ptr_tokens.dtype(), ptr_tokens.device())?;
        mem_parts.push(ptr_tokens);
        pos_parts.push(ptr_pos);
        num_ptr_tokens += chunks_per_ptr;
    }

    let mem_refs: Vec<&Tensor> = mem_parts.iter().collect();
    let pos_refs: Vec<&Tensor> = pos_parts.iter().collect();
    let prompt = Tensor::cat(&mem_refs, 1)?;
    let prompt_pos = Tensor::cat(&pos_refs, 1)?;
    Ok((prompt, prompt_pos, num_ptr_tokens))
}

pub fn decoder_output_to_detection(
    dec_out: &SamDecoderOutput,
    instance_id: Option<usize>,
    fill_hole_area: usize,
) -> Result<(Detection, usize)> {
    let ious = dec_out.iou_pred.squeeze(0)?.to_vec1::<f32>()?;
    let obj_logit = dec_out.obj_score.flatten_all()?.to_vec1::<f32>()?[0];
    let obj_score = 1.0 / (1.0 + (-obj_logit).exp());

    let (best_idx, &best_iou) = ious
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap_or((0, &0.0));

    let (_, _, mh, mw) = dec_out.masks.dims4()?;
    let logits = dec_out
        .masks
        .narrow(1, best_idx, 1)?
        .flatten_all()?
        .to_vec1::<f32>()?;

    let mut bin_mask: Vec<u8> = logits
        .iter()
        .map(|&v| if v > 0.0 { 255 } else { 0 })
        .collect();

    if fill_hole_area > 0 {
        remove_small_components(&mut bin_mask, mw, mh, fill_hole_area, 0);
        remove_small_components(&mut bin_mask, mw, mh, fill_hole_area, 255);
    }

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

    let bbox = if has_fg {
        BoundingBox {
            x0: min_x as f32,
            y0: min_y as f32,
            x1: (max_x + 1) as f32,
            y1: (max_y + 1) as f32,
        }
    } else {
        BoundingBox::default()
    };

    let det = Detection {
        bbox,
        score: best_iou * obj_score,
        iou_score: best_iou,
        instance_id,
        mask: Mask {
            width: mw as u32,
            height: mh as u32,
            iou_score: best_iou,
            obj_score,
            instance_id,
            data: bin_mask,
        },
    };
    Ok((det, best_idx))
}

/// Remove connected components of `target_val` smaller than `area_threshold` by flipping to `255 - target_val`.
fn remove_small_components(
    mask: &mut [u8],
    w: usize,
    h: usize,
    area_threshold: usize,
    target_val: u8,
) {
    let mut visited = vec![false; w * h];
    let fill_val = 255u8.saturating_sub(target_val);
    let mut queue = Vec::new();
    let mut component = Vec::new();

    for start in 0..(w * h) {
        if visited[start] || mask[start] != target_val {
            continue;
        }
        visited[start] = true;
        queue.clear();
        component.clear();
        queue.push(start);

        let mut head = 0;
        let mut touches_border = false;
        while head < queue.len() {
            let idx = queue[head];
            head += 1;
            component.push(idx);

            let x = idx % w;
            let y = idx / w;
            if x == 0 || y == 0 || x + 1 == w || y + 1 == h {
                touches_border = true;
            }

            let neighbors = [
                (x > 0).then(|| idx - 1),
                (x + 1 < w).then(|| idx + 1),
                (y > 0).then(|| idx - w),
                (y + 1 < h).then(|| idx + w),
            ];
            for n in neighbors.into_iter().flatten() {
                if !visited[n] && mask[n] == target_val {
                    visited[n] = true;
                    queue.push(n);
                }
            }
        }

        if component.len() < area_threshold && !(target_val == 0 && touches_border) {
            for &idx in &component {
                mask[idx] = fill_val;
            }
        }
    }
}
