pub mod autolabel;
pub mod config;
pub mod dinov3;
pub mod engine;
pub mod error;
pub mod model;
pub mod osnet;
pub mod similar;
pub mod slic;
pub mod tracker;
pub mod types;

pub use autolabel::{
    AutoLabelMatch, AutoLabelParams, AutoLabelParamsOverride, AutoLabelPreset, AutoLabelSession,
    AutoLabelSessionManager, EnrollExemplar, ExemplarSignature, OneShotAutoLabeler,
};
pub use config::EdgeTamConfig;
pub use dinov3::{
    validate_embed_batch_len, validate_embed_input_size, DinoV3Config, DinoV3PoolMode,
    DinoV3VitS16, DINOV3_MAX_EMBED_BATCH,
};
pub use engine::EdgeTamEngine;
pub use error::{EdgeTamError, Result};
pub use osnet::{MaskCropper, OsNetInt8, QuantizedConv2d};
pub use similar::{FindSimilarParams, SimilarCandidate, SimilarFinder};
pub use slic::{SlicParams, SlicResult, SlicSegmenter};
pub use tracker::{
    scale_pvs_params, TrackCoordSpace, TrackSession, TrackSessionManager, VisualTracker,
};
pub use types::{
    BoundingBox, Detection, Mask, Point, PvsParams, SegmentationResult, VisualTrackParams,
};
