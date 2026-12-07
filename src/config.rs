use std::env;
use std::path::PathBuf;
use tracing::{debug, info};

use crate::error::{EdgeTamError, Result};

/// Runtime configuration loaded from `.env` and process environment.
#[derive(Debug, Clone)]
pub struct EdgeTamConfig {
    pub device: String,
    pub gpu_index: usize,
    pub img_size: usize,
    pub model_path: PathBuf,
    pub osnet_model_path: PathBuf,
    pub dinov3_model_path: Option<PathBuf>,
    pub rust_log: String,
    pub server_host: String,
    pub server_port: u16,
    pub session_ttl_secs: u64,
}

impl EdgeTamConfig {
    /// Load configuration from `.env` (if present) and environment variables.
    pub fn from_env() -> Result<Self> {
        match dotenvy::dotenv() {
            Ok(path) => debug!(?path, "loaded .env configuration"),
            Err(dotenvy::Error::Io(_)) => debug!("no .env file found, using process env"),
            Err(err) => return Err(EdgeTamError::Config(err.to_string())),
        }

        let device = env::var("EDGETAM_DEVICE").unwrap_or_else(|_| "cuda".to_string());
        let gpu_index = env::var("EDGETAM_GPU_INDEX")
            .unwrap_or_else(|_| "0".to_string())
            .parse::<usize>()
            .map_err(|e| EdgeTamError::Config(format!("invalid EDGETAM_GPU_INDEX: {e}")))?;
        let img_size = env::var("EDGETAM_IMG_SIZE")
            .unwrap_or_else(|_| "1024".to_string())
            .parse::<usize>()
            .map_err(|e| EdgeTamError::Config(format!("invalid EDGETAM_IMG_SIZE: {e}")))?;
        let model_path = PathBuf::from(
            env::var("EDGETAM_MODEL_PATH")
                .unwrap_or_else(|_| "./models/edgetam.safetensors".to_string()),
        );
        let osnet_model_path = PathBuf::from(
            env::var("OSNET_MODEL_PATH")
                .unwrap_or_else(|_| "./models/osnet_x0_25.safetensors".to_string()),
        );
        let dinov3_model_path = match env::var("DINOV3_MODEL_PATH") {
            Ok(v) if v.trim().is_empty() => None,
            Ok(v) => Some(PathBuf::from(v)),
            Err(_) => Some(PathBuf::from("./models/dinov3_vits16.safetensors")),
        };
        let rust_log = env::var("RUST_LOG").unwrap_or_else(|_| "info".to_string());
        let server_host = env::var("SERVER_HOST").unwrap_or_else(|_| "127.0.0.1".to_string());
        let server_port = env::var("SERVER_PORT")
            .unwrap_or_else(|_| "8080".to_string())
            .parse::<u16>()
            .map_err(|e| EdgeTamError::Config(format!("invalid SERVER_PORT: {e}")))?;
        let session_ttl_secs = env::var("SESSION_TTL_SECS")
            .unwrap_or_else(|_| "1800".to_string())
            .parse::<u64>()
            .map_err(|e| EdgeTamError::Config(format!("invalid SESSION_TTL_SECS: {e}")))?;

        info!(
            device = %device,
            gpu_index,
            img_size,
            model_path = %model_path.display(),
            osnet_model_path = %osnet_model_path.display(),
            "EdgeTAM configuration initialized"
        );

        Ok(Self {
            device,
            gpu_index,
            img_size,
            model_path,
            osnet_model_path,
            dinov3_model_path,
            rust_log,
            server_host,
            server_port,
            session_ttl_secs,
        })
    }
}
