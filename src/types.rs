use serde::{Deserialize, Serialize};

/// 2D point prompt in pixel coordinates.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Point {
    pub x: f32,
    pub y: f32,
}

/// Axis-aligned bounding box in pixel coordinates.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct BoundingBox {
    pub x0: f32,
    pub y0: f32,
    pub x1: f32,
    pub y1: f32,
}

/// Binary segmentation mask (0 or 255).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Mask {
    pub width: u32,
    pub height: u32,
    pub iou_score: f32,
    pub obj_score: f32,
    pub instance_id: Option<usize>,
    pub data: Vec<u8>,
}

/// Single segmented/tracked object detection.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Detection {
    pub bbox: BoundingBox,
    pub score: f32,
    pub iou_score: f32,
    pub instance_id: Option<usize>,
    pub mask: Mask,
}

impl Detection {
    /// Rescale `self.bbox` from mask space (`mask.width × mask.height`) into original image
    /// pixel coordinates (`orig_w × orig_h`), clamped to image bounds.
    pub fn bbox_px(&self, orig_w: u32, orig_h: u32) -> BoundingBox {
        if self.mask.width == 0 || self.mask.height == 0 || orig_w == 0 || orig_h == 0 {
            return BoundingBox::default();
        }
        let sx = orig_w as f32 / self.mask.width as f32;
        let sy = orig_h as f32 / self.mask.height as f32;
        let max_w = orig_w as f32;
        let max_h = orig_h as f32;
        BoundingBox {
            x0: (self.bbox.x0 * sx).clamp(0.0, max_w),
            y0: (self.bbox.y0 * sy).clamp(0.0, max_h),
            x1: (self.bbox.x1 * sx).clamp(0.0, max_w),
            y1: (self.bbox.y1 * sy).clamp(0.0, max_h),
        }
    }
}

/// Output of PVS segmentation or frame propagation.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SegmentationResult {
    pub detections: Vec<Detection>,
}

/// Promptable Visual Segmentation (PVS) input prompts.
#[derive(Debug, Clone, Default)]
pub struct PvsParams {
    pub pos_points: Vec<Point>,
    pub neg_points: Vec<Point>,
    pub bbox: Option<BoundingBox>,
    pub multimask: bool,
}

/// Visual sequence tracking parameters.
#[derive(Debug, Clone)]
pub struct VisualTrackParams {
    pub assoc_iou_threshold: f32,
    pub max_keep_alive: usize,
    pub recondition_every: usize,
    pub fill_hole_area: usize,
}

impl Default for VisualTrackParams {
    fn default() -> Self {
        Self {
            assoc_iou_threshold: 0.1,
            max_keep_alive: 30,
            recondition_every: 16,
            fill_hole_area: 16,
        }
    }
}
