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
