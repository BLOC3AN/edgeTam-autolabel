use std::io::Cursor;
use std::sync::Arc;
use std::time::Instant;

use axum::extract::{DefaultBodyLimit, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use base64::engine::general_purpose::STANDARD as B64;
use base64::Engine as _;
use image::{ImageFormat, Luma, ImageBuffer};
use serde::{Deserialize, Serialize};
use tokio::sync::Mutex;
use tracing::{error, info};
use tracing_subscriber::EnvFilter;

use edgetam::{
    AutoLabelParams, BoundingBox, Detection, EdgeTamConfig, EdgeTamEngine,
    FindSimilarParams, MaskCropper, OneShotAutoLabeler, OsNetInt8, Point, PvsParams,
    SlicParams, SlicSegmenter, VisualTrackParams,
};

#[derive(Clone)]
struct AppState {
    engine: Arc<Mutex<EdgeTamEngine>>,
    osnet: Arc<OsNetInt8>,
    autolabeler: Arc<Mutex<OneShotAutoLabeler>>,
}

struct ApiError(StatusCode, String);

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let body = serde_json::json!({ "error": self.1 });
        (self.0, Json(body)).into_response()
    }
}

impl From<edgetam::EdgeTamError> for ApiError {
    fn from(err: edgetam::EdgeTamError) -> Self {
        error!(%err, "engine error");
        ApiError(StatusCode::INTERNAL_SERVER_ERROR, err.to_string())
    }
}

#[derive(Serialize)]
struct HealthResponse {
    status: &'static str,
    device: String,
    model_loaded: bool,
    img_size: usize,
}

#[derive(Deserialize)]
struct SegmentRequest {
    image_base64: String,
    #[serde(default)]
    pos_points: Vec<Point>,
    #[serde(default)]
    neg_points: Vec<Point>,
    bbox: Option<BoundingBox>,
    #[serde(default)]
    multimask: bool,
}

#[derive(Serialize)]
struct DetectionDto {
    bbox: BoundingBox,
    score: f32,
    iou_score: f32,
    instance_id: Option<usize>,
    mask_width: u32,
    mask_height: u32,
    mask_png_base64: String,
}

#[derive(Serialize)]
struct SegmentResponse {
    detections: Vec<DetectionDto>,
    latency_ms: f64,
}

#[derive(Deserialize)]
struct PropagateRequest {
    image_base64: String,
}

#[derive(Serialize)]
struct PropagateResponse {
    frame_index: usize,
    detections: Vec<DetectionDto>,
    latency_ms: f64,
}

fn encode_mask_png_base64(det: &Detection) -> Result<String, ApiError> {
    let img: ImageBuffer<Luma<u8>, Vec<u8>> =
        ImageBuffer::from_raw(det.mask.width, det.mask.height, det.mask.data.clone())
            .ok_or_else(|| ApiError(StatusCode::INTERNAL_SERVER_ERROR, "invalid mask buffer".into()))?;
    let mut buf = Cursor::new(Vec::new());
    img.write_to(&mut buf, ImageFormat::Png)
        .map_err(|e| ApiError(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    Ok(B64.encode(buf.into_inner()))
}

fn to_dto(det: &Detection) -> Result<DetectionDto, ApiError> {
    Ok(DetectionDto {
        bbox: det.bbox,
        score: det.score,
        iou_score: det.iou_score,
        instance_id: det.instance_id,
        mask_width: det.mask.width,
        mask_height: det.mask.height,
        mask_png_base64: encode_mask_png_base64(det)?,
    })
}

fn decode_image_b64(b64: &str) -> Result<Vec<u8>, ApiError> {
    B64.decode(b64.trim())
        .map_err(|e| ApiError(StatusCode::BAD_REQUEST, format!("invalid base64 image: {e}")))
}


#[derive(Deserialize)]
struct SlicRequest {
    image_base64: String,
    #[serde(default = "default_slic_k")]
    num_superpixels: usize,
    #[serde(default = "default_slic_compactness")]
    compactness: f32,
    #[serde(default = "default_slic_iterations")]
    iterations: usize,
}

fn default_slic_k() -> usize {
    800
}
fn default_slic_compactness() -> f32 {
    20.0
}
fn default_slic_iterations() -> usize {
    10
}

#[derive(Serialize)]
struct SlicResponse {
    width: u32,
    height: u32,
    num_superpixels: usize,
    boundary_png_base64: String,
    latency_ms: f64,
}

async fn slic_segment(Json(req): Json<SlicRequest>) -> Result<Json<SlicResponse>, ApiError> {
    let t0 = Instant::now();
    let img_bytes = decode_image_b64(&req.image_base64)?;
    let params = SlicParams {
        num_superpixels: req.num_superpixels,
        compactness: req.compactness,
        iterations: req.iterations,
    };

    let res = tokio::task::spawn_blocking(move || SlicSegmenter::segment_image_bytes(&img_bytes, &params))
        .await
        .map_err(|e| ApiError(StatusCode::INTERNAL_SERVER_ERROR, format!("task join error: {e}")))??;

    let img: ImageBuffer<Luma<u8>, Vec<u8>> =
        ImageBuffer::from_raw(res.width, res.height, res.boundary_mask)
            .ok_or_else(|| ApiError(StatusCode::INTERNAL_SERVER_ERROR, "invalid boundary buffer".into()))?;
    let mut buf = Cursor::new(Vec::new());
    img.write_to(&mut buf, ImageFormat::Png)
        .map_err(|e| ApiError(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;

    Ok(Json(SlicResponse {
        width: res.width,
        height: res.height,
        num_superpixels: res.num_superpixels,
        boundary_png_base64: B64.encode(buf.into_inner()),
        latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
    }))
}


#[derive(Deserialize)]
struct FindSimilarRequest {
    image_base64: Option<String>,
    exemplar_box: BoundingBox,
    #[serde(default = "default_cosine_thr")]
    cosine_threshold: f32,
    #[serde(default = "default_peak_ratio")]
    peak_ratio: f32,
}

fn default_cosine_thr() -> f32 {
    0.75
}
fn default_peak_ratio() -> f32 {
    0.55
}

#[derive(Serialize)]
struct SimilarProposalDto {
    detection: DetectionDto,
    cosine_score: f32,
}

#[derive(Serialize)]
struct FindSimilarResponse {
    proposals: Vec<SimilarProposalDto>,
    latency_ms: f64,
}

async fn find_similar(
    State(state): State<AppState>,
    Json(req): Json<FindSimilarRequest>,
) -> Result<Json<FindSimilarResponse>, ApiError> {
    let t0 = Instant::now();
    let img_bytes = match req.image_base64 {
        Some(ref b64) => Some(decode_image_b64(b64)?),
        None => None,
    };

    let mut params = FindSimilarParams::with_exemplar(req.exemplar_box);
    params.cosine_threshold = req.cosine_threshold;
    params.peak_ratio = req.peak_ratio;

    let mut eng = state.engine.lock().await;
    if let Some(bytes) = img_bytes {
        eng.encode_image_bytes(&bytes)?;
    }
    let items = eng.find_similar(&params)?;

    let mut proposals = Vec::with_capacity(items.len());
    for (det, cosine_score) in items {
        proposals.push(SimilarProposalDto {
            detection: to_dto(&det)?,
            cosine_score,
        });
    }

    Ok(Json(FindSimilarResponse {
        proposals,
        latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
    }))
}


#[derive(Deserialize)]
struct ReidExtractRequest {
    image_base64: String,
    bbox: BoundingBox,
    mask_png_base64: Option<String>,
}

#[derive(Serialize)]
struct ReidExtractResponse {
    embedding: Vec<f32>,
    fg_ratio: f32,
    latency_ms: f64,
}

async fn reid_extract(
    State(state): State<AppState>,
    Json(req): Json<ReidExtractRequest>,
) -> Result<Json<ReidExtractResponse>, ApiError> {
    let t0 = Instant::now();
    let img_bytes = decode_image_b64(&req.image_base64)?;
    let dyn_img = image::load_from_memory(&img_bytes)
        .map_err(|e| ApiError(StatusCode::BAD_REQUEST, format!("invalid image: {e}")))?;

    let (mask_data, mask_w, mask_h) = if let Some(m_b64) = req.mask_png_base64 {
        let m_bytes = decode_image_b64(&m_b64)?;
        let m_img = image::load_from_memory(&m_bytes)
            .map_err(|e| ApiError(StatusCode::BAD_REQUEST, format!("invalid mask png: {e}")))?
            .to_luma8();
        let (mw, mh) = (m_img.width(), m_img.height());
        (m_img.into_raw(), mw, mh)
    } else {
        let mut eng = state.engine.lock().await;
        eng.encode_image_bytes(&img_bytes)?;
        let img_sz = eng.config.img_size as f32;
        let (iw, ih) = (dyn_img.width() as f32, dyn_img.height() as f32);
        let scaled_box = BoundingBox {
            x0: req.bbox.x0 * img_sz / iw,
            y0: req.bbox.y0 * img_sz / ih,
            x1: req.bbox.x1 * img_sz / iw,
            y1: req.bbox.y1 * img_sz / ih,
        };
        let pvs = PvsParams {
            pos_points: Vec::new(),
            neg_points: Vec::new(),
            bbox: Some(scaled_box),
            multimask: false,
        };
        let res = eng.segment_pvs(&pvs)?;
        let det = res.detections.into_iter().next().ok_or_else(|| {
            ApiError(StatusCode::INTERNAL_SERVER_ERROR, "no mask returned by EdgeTAM".into())
        })?;
        (det.mask.data, det.mask.width, det.mask.height)
    };

    let (crop_t, fg_ratio) = MaskCropper::extract_masked_crop(
        &dyn_img,
        &req.bbox,
        &mask_data,
        mask_w,
        mask_h,
        state.osnet.input_w,
        state.osnet.input_h,
        &state.osnet.device,
    )?;
    let emb = state.osnet.forward(&crop_t).map_err(edgetam::EdgeTamError::from)?;
    let embedding = emb.squeeze(0).map_err(edgetam::EdgeTamError::from)?
        .to_vec1::<f32>().map_err(edgetam::EdgeTamError::from)?;

    Ok(Json(ReidExtractResponse {
        embedding,
        fg_ratio,
        latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
    }))
}


#[derive(Deserialize)]
struct AutoLabelEnrollRequest {
    image_base64: String,
    exemplar_box: BoundingBox,
    params: Option<AutoLabelParams>,
}

#[derive(Serialize)]
struct AutoLabelEnrollResponse {
    gallery_size: usize,
    exemplar_detection: DetectionDto,
    latency_ms: f64,
}

#[derive(Deserialize)]
struct AutoLabelPredictRequest {
    image_base64: String,
}

#[derive(Serialize)]
struct AutoLabelMatchDto {
    detection: DetectionDto,
    s_fpn: f32,
    s_reid: f32,
    s_final: f32,
}

#[derive(Serialize)]
struct AutoLabelPredictResponse {
    matches: Vec<AutoLabelMatchDto>,
    gallery_size: usize,
    latency_ms: f64,
}

async fn autolabel_enroll(
    State(state): State<AppState>,
    Json(req): Json<AutoLabelEnrollRequest>,
) -> Result<Json<AutoLabelEnrollResponse>, ApiError> {
    let t0 = Instant::now();
    let img_bytes = decode_image_b64(&req.image_base64)?;
    let dyn_img = image::load_from_memory(&img_bytes)
        .map_err(|e| ApiError(StatusCode::BAD_REQUEST, format!("invalid image: {e}")))?;

    let mut eng = state.engine.lock().await;
    let mut al = state.autolabeler.lock().await;
    if let Some(p) = req.params {
        al.params = p;
    }
    let det = al.enroll(&mut eng, &state.osnet, &dyn_img, req.exemplar_box)?;
    let dto = to_dto(&det)?;

    Ok(Json(AutoLabelEnrollResponse {
        gallery_size: al.gallery.len(),
        exemplar_detection: dto,
        latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
    }))
}

async fn autolabel_predict(
    State(state): State<AppState>,
    Json(req): Json<AutoLabelPredictRequest>,
) -> Result<Json<AutoLabelPredictResponse>, ApiError> {
    let t0 = Instant::now();
    let img_bytes = decode_image_b64(&req.image_base64)?;
    let dyn_img = image::load_from_memory(&img_bytes)
        .map_err(|e| ApiError(StatusCode::BAD_REQUEST, format!("invalid image: {e}")))?;

    let eng = state.engine.lock().await;
    let mut al = state.autolabeler.lock().await;
    let items = al.predict_image(&eng, &state.osnet, &dyn_img)?;

    let mut matches = Vec::with_capacity(items.len());
    for m in items {
        matches.push(AutoLabelMatchDto {
            detection: to_dto(&m.detection)?,
            s_fpn: m.s_fpn,
            s_reid: m.s_reid,
            s_final: m.s_final,
        });
    }

    Ok(Json(AutoLabelPredictResponse {
        matches,
        gallery_size: al.gallery.len(),
        latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
    }))
}

async fn health(State(state): State<AppState>) -> Json<HealthResponse> {
    let eng = state.engine.lock().await;
    Json(HealthResponse {
        status: "ok",
        device: format!("{:?}", eng.device),
        model_loaded: eng.model.is_some(),
        img_size: eng.config.img_size,
    })
}

async fn segment(
    State(state): State<AppState>,
    Json(req): Json<SegmentRequest>,
) -> Result<Json<SegmentResponse>, ApiError> {
    let t0 = Instant::now();
    let img_bytes = decode_image_b64(&req.image_base64)?;
    let pvs = PvsParams {
        pos_points: req.pos_points,
        neg_points: req.neg_points,
        bbox: req.bbox,
        multimask: req.multimask,
    };

    let mut eng = state.engine.lock().await;
    eng.encode_image_bytes(&img_bytes)?;
    let res = eng.segment_pvs(&pvs)?;

    let mut detections = Vec::with_capacity(res.detections.len());
    for det in &res.detections {
        detections.push(to_dto(det)?);
    }

    Ok(Json(SegmentResponse {
        detections,
        latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
    }))
}

async fn track_init(
    State(state): State<AppState>,
    Json(req): Json<SegmentRequest>,
) -> Result<Json<SegmentResponse>, ApiError> {
    let t0 = Instant::now();
    let img_bytes = decode_image_b64(&req.image_base64)?;
    let pvs = PvsParams {
        pos_points: req.pos_points,
        neg_points: req.neg_points,
        bbox: req.bbox,
        multimask: req.multimask,
    };

    let mut eng = state.engine.lock().await;
    eng.init_tracker(VisualTrackParams::default());
    eng.encode_image_bytes(&img_bytes)?;
    let det = eng.tracker_add_instance(&pvs)?;
    let dto = to_dto(&det)?;

    Ok(Json(SegmentResponse {
        detections: vec![dto],
        latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
    }))
}

async fn track_propagate(
    State(state): State<AppState>,
    Json(req): Json<PropagateRequest>,
) -> Result<Json<PropagateResponse>, ApiError> {
    let t0 = Instant::now();
    let img_bytes = decode_image_b64(&req.image_base64)?;

    let mut eng = state.engine.lock().await;
    let res = eng.propagate_frame_bytes(&img_bytes)?;
    let frame_index = eng.tracker.as_ref().map(|t| t.frame_index).unwrap_or(0);

    let mut detections = Vec::with_capacity(res.detections.len());
    for det in &res.detections {
        detections.push(to_dto(det)?);
    }

    Ok(Json(PropagateResponse {
        frame_index,
        detections,
        latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
    }))
}

async fn track_reset(State(state): State<AppState>) -> Json<serde_json::Value> {
    let mut eng = state.engine.lock().await;
    if let Some(t) = eng.tracker.as_mut() {
        t.reset();
    }
    Json(serde_json::json!({ "status": "reset" }))
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let config = EdgeTamConfig::from_env()?;
    let filter =
        EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new(&config.rust_log));
    tracing_subscriber::fmt().with_env_filter(filter).init();

    let bind_addr = format!("{}:{}", config.server_host, config.server_port);
    let mut engine = EdgeTamEngine::new(config)?;
    if engine.config.model_path.exists() {
        engine.load_model()?;
    } else {
        tracing::warn!(
            path = %engine.config.model_path.display(),
            "model_path does not exist yet; server starting without loaded model"
        );
    }

    let osnet_path = std::path::Path::new("./models/osnet_x0_25.safetensors");
    let osnet = if osnet_path.exists() {
        OsNetInt8::from_safetensors(osnet_path, &engine.device)?
    } else {
        tracing::warn!(path = %osnet_path.display(), "OSNet weights not found; initializing zeroed OsNetInt8");
        OsNetInt8::from_var_builder(candle_nn::VarBuilder::zeros(candle_core::DType::F32, &engine.device))?
    };
    let state = AppState {
        engine: Arc::new(Mutex::new(engine)),
        osnet: Arc::new(osnet),
        autolabeler: Arc::new(Mutex::new(OneShotAutoLabeler::new(AutoLabelParams::default()))),
    };

    let app = Router::new()
        .route("/health", get(health))
        .route("/segment", post(segment))
        .route("/track/init", post(track_init))
        .route("/track/propagate", post(track_propagate))
        .route("/track/reset", post(track_reset))
        .route("/slic", post(slic_segment))
        .route("/find_similar", post(find_similar))
        .route("/reid/extract", post(reid_extract))
        .route("/autolabel/enroll", post(autolabel_enroll))
        .route("/autolabel/predict", post(autolabel_predict))
        .layer(DefaultBodyLimit::max(32 * 1024 * 1024))
        .with_state(state);

    let listener = tokio::net::TcpListener::bind(&bind_addr).await?;
    info!(addr = %bind_addr, "EdgeTAM Rust server listening");
    axum::serve(listener, app).await?;
    Ok(())
}
