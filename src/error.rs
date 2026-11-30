use thiserror::Error;

/// Unified error type for the EdgeTAM Rust engine.
#[derive(Debug, Error)]
pub enum EdgeTamError {
    #[error("configuration error: {0}")]
    Config(String),

    #[error("device initialization failed: {0}")]
    Device(String),

    #[error("model loading failed: {0}")]
    ModelLoad(String),

    #[error("image error: {0}")]
    Image(#[from] image::ImageError),

    #[error("tensor/candle error: {0}")]
    Candle(#[from] candle_core::Error),

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("invalid state: {0}")]
    InvalidState(String),

    #[error("not yet implemented: {0}")]
    Unimplemented(&'static str),
}

pub type Result<T> = std::result::Result<T, EdgeTamError>;
