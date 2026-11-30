use anyhow::Result;
use clap::Parser;
use tracing::{error, info};
use tracing_subscriber::EnvFilter;

use edgetam::{EdgeTamConfig, EdgeTamEngine};

#[derive(Debug, Parser)]
#[command(name = "edgetam", version, about = "Pure Rust EdgeTAM inference engine")]
struct Cli {
    /// Print initialized device and configuration then exit.
    #[arg(long)]
    check: bool,
}

fn init_logging(default_filter: &str) {
    let filter = EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| EnvFilter::new(default_filter));
    tracing_subscriber::fmt().with_env_filter(filter).init();
}

fn main() -> Result<()> {
    let config = EdgeTamConfig::from_env()?;
    init_logging(&config.rust_log);

    let cli = Cli::parse();
    let engine = match EdgeTamEngine::new(config) {
        Ok(e) => e,
        Err(err) => {
            error!(%err, "failed to initialize EdgeTAM engine");
            return Err(err.into());
        }
    };

    info!(device = ?engine.model.device, img_size = engine.model.img_size, "EdgeTAM engine ready");
    if cli.check {
        println!("EdgeTAM Rust engine initialized on {:?}", engine.model.device);
    }

    Ok(())
}
