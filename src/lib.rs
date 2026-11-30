pub mod config;
pub mod engine;
pub mod error;
pub mod model;
pub mod tracker;
pub mod types;

pub use config::EdgeTamConfig;
pub use engine::EdgeTamEngine;
pub use error::{EdgeTamError, Result};
pub use tracker::VisualTracker;
pub use types::{
    BoundingBox, Detection, Mask, Point, PvsParams, SegmentationResult, VisualTrackParams,
};
