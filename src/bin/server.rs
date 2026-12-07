use std::io::Cursor;
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::extract::{DefaultBodyLimit, Path, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use base64::engine::general_purpose::STANDARD as B64;
use base64::Engine as _;
use image::{ImageBuffer, ImageFormat, Luma};
use serde::{Deserialize, Serialize};
use tokio::sync::Mutex;
use tracing::{error, info};
use tracing_subscriber::EnvFilter;

use edgetam::{
    scale_pvs_params, validate_embed_batch_len, validate_embed_input_size, AutoLabelParams,
    AutoLabelParamsOverride, AutoLabelPreset, AutoLabelSessionManager, BoundingBox, Detection,
    DinoV3PoolMode, DinoV3VitS16, EdgeTamConfig, EdgeTamEngine, EnrollExemplar, FindSimilarParams,
    MaskCropper, OsNetInt8, Point, PvsParams, SlicParams, SlicSegmenter, TrackCoordSpace,
    TrackSessionManager, VisualTrackParams,
};

#[derive(Clone)]
struct AppState {
    engine: Arc<Mutex<EdgeTamEngine>>,
    osnet: Arc<OsNetInt8>,
    dinov3: Option<Arc<DinoV3VitS16>>,
    sessions: Arc<Mutex<AutoLabelSessionManager>>,
    track_sessions: Arc<Mutex<TrackSessionManager>>,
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
    dinov3_loaded: bool,
    img_size: usize,
    active_sessions: usize,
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
    /// Bounding box in mask grid coordinates (`mask_width × mask_height`) for backward compatibility.
    bbox: BoundingBox,
    /// Bounding box rescaled into original image pixel coordinates (`image_width × image_height`).
    bbox_px: BoundingBox,
    image_width: u32,
    image_height: u32,
    coord_space: &'static str,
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
struct TrackInitRequest {
    image_base64: String,
    #[serde(default = "default_session_id")]
    session_id: String,
    /// Coordinate space of input prompts (`"model"` default for backward compatibility, or `"image_px"`).
    #[serde(default)]
    coord_space: TrackCoordSpace,
    #[serde(default)]
    exemplars: Vec<ExemplarItem>,
    #[serde(default)]
    pos_points: Vec<Point>,
    #[serde(default)]
    neg_points: Vec<Point>,
    bbox: Option<BoundingBox>,
    #[serde(default)]
    multimask: bool,
}

#[derive(Serialize)]
struct TrackInitResponse {
    session_id: String,
    frame_index: usize,
    detections: Vec<DetectionDto>,
    latency_ms: f64,
}

#[derive(Deserialize)]
struct PropagateRequest {
    image_base64: String,
    #[serde(default = "default_session_id")]
    session_id: String,
}

#[derive(Serialize)]
struct PropagateResponse {
    session_id: String,
    frame_index: usize,
    detections: Vec<DetectionDto>,
    latency_ms: f64,
}

#[derive(Deserialize)]
struct TrackResetRequest {
    #[serde(default = "default_session_id")]
    session_id: String,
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

fn default_dinov3_embed_size() -> usize {
    224
}

#[derive(Deserialize)]
struct DinoV3EmbedRequest {
    images_base64: Vec<String>,
    #[serde(default = "default_dinov3_embed_size")]
    input_size: usize,
    #[serde(default)]
    pool: DinoV3PoolMode,
}

#[derive(Serialize)]
struct DinoV3EmbedResponse {
    embeddings: Vec<Vec<f32>>,
    dim: usize,
    latency_ms: f64,
}

fn default_session_id() -> String {
    "default".to_string()
}

#[derive(Deserialize)]
struct ExemplarItem {
    object_id: usize,
    bbox: BoundingBox,
    #[serde(default)]
    pos_points: Vec<Point>,
    #[serde(default)]
    neg_points: Vec<Point>,
}

#[derive(Deserialize)]
struct AutoLabelEnrollRequest {
    #[serde(default = "default_session_id")]
    session_id: String,
    image_base64: String,
    /// Multi-object enrollment: list of `{ object_id, bbox, pos_points, neg_points }`.
    #[serde(default)]
    exemplars: Vec<ExemplarItem>,
    /// Backward-compatible single exemplar box (assigned `object_id = 0`).
    exemplar_box: Option<BoundingBox>,
    #[serde(default)]
    pos_points: Vec<Point>,
    #[serde(default)]
    neg_points: Vec<Point>,
    params: Option<AutoLabelParams>,
    /// Optional named preset (`"default"` | `"occlusion"`).
    preset: Option<AutoLabelPreset>,
    /// When `true`, appends new exemplars to existing `object_id` galleries (multi-shot).
    #[serde(default)]
    append: bool,
}

#[derive(Serialize)]
struct EnrolledObjectDto {
    object_id: usize,
    detection: DetectionDto,
}

#[derive(Serialize)]
struct AutoLabelEnrollResponse {
    session_id: String,
    enrolled: Vec<EnrolledObjectDto>,
    /// Convenience field for single-object callers.
    exemplar_detection: Option<DetectionDto>,
    latency_ms: f64,
}

#[derive(Deserialize)]
struct AutoLabelPredictRequest {
    #[serde(default = "default_session_id")]
    session_id: String,
    image_base64: String,
    /// Optional subset of object_ids to predict; if omitted, predicts all enrolled objects in session.
    object_ids: Option<Vec<usize>>,
    /// Optional per-request named preset (`"default"` | `"occlusion"`).
    preset: Option<AutoLabelPreset>,
    /// Optional partial parameter overrides for this prediction call.
    params: Option<AutoLabelParamsOverride>,
}

#[derive(Serialize)]
struct AutoLabelMatchDto {
    object_id: usize,
    detection: DetectionDto,
    s_fpn: f32,
    s_bg: f32,
    s_reid: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    s_crop: Option<f32>,
    s_final: f32,
}

#[derive(Serialize)]
struct AutoLabelPredictResponse {
    session_id: String,
    matches: Vec<AutoLabelMatchDto>,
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

fn to_dto(det: &Detection, orig_size: Option<(u32, u32)>) -> Result<DetectionDto, ApiError> {
    let (image_width, image_height, bbox_px) = match orig_size {
        Some((ow, oh)) if ow > 0 && oh > 0 => (ow, oh, det.bbox_px(ow, oh)),
        _ => (det.mask.width, det.mask.height, det.bbox),
    };
    Ok(DetectionDto {
        bbox: det.bbox,
        bbox_px,
        image_width,
        image_height,
        coord_space: "image_px",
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

async fn health(State(state): State<AppState>) -> Json<HealthResponse> {
    let eng = state.engine.lock().await;
    let active_sessions = state.sessions.lock().await.sessions.len();
    Json(HealthResponse {
        status: "ok",
        device: format!("{:?}", eng.device),
        model_loaded: eng.model.is_some(),
        dinov3_loaded: state.dinov3.is_some(),
        img_size: eng.config.img_size,
        active_sessions,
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
    let orig_size = eng.orig_size;

    let mut detections = Vec::with_capacity(res.detections.len());
    for det in &res.detections {
        detections.push(to_dto(det, orig_size)?);
    }

    Ok(Json(SegmentResponse {
        detections,
        latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
    }))
}

async fn track_init(
    State(state): State<AppState>,
    Json(req): Json<TrackInitRequest>,
) -> Result<Json<TrackInitResponse>, ApiError> {
    let t0 = Instant::now();
    let img_bytes = decode_image_b64(&req.image_base64)?;

    let mut eng = state.engine.lock().await;
    eng.encode_image_bytes(&img_bytes)?;
    let orig_size = eng.orig_size.unwrap_or((
        eng.config.img_size as u32,
        eng.config.img_size as u32,
    ));
    let img_sz = eng.config.img_size;
    let model = eng
        .model
        .as_ref()
        .ok_or_else(|| ApiError(StatusCode::INTERNAL_SERVER_ERROR, "model not loaded".into()))?;
    let fpn_feats = eng
        .cached_fpn_feats
        .as_ref()
        .ok_or_else(|| ApiError(StatusCode::INTERNAL_SERVER_ERROR, "image not encoded".into()))?;

    let mut track_mgr = state.track_sessions.lock().await;
    let tracker = track_mgr.init_session(&req.session_id, VisualTrackParams::default());

    let mut detections = Vec::new();
    if !req.exemplars.is_empty() {
        for item in req.exemplars {
            let raw_pvs = PvsParams {
                pos_points: item.pos_points,
                neg_points: item.neg_points,
                bbox: Some(item.bbox),
                multimask: req.multimask,
            };
            let pvs = scale_pvs_params(&raw_pvs, req.coord_space, orig_size, img_sz);
            let mut det = tracker.add_instance(model, fpn_feats, &pvs)?;
            if let Some(last) = tracker.masklets.last_mut() {
                last.instance_id = item.object_id;
            }
            det.instance_id = Some(item.object_id);
            det.mask.instance_id = Some(item.object_id);
            detections.push(to_dto(&det, Some(orig_size))?);
        }
    } else {
        let raw_pvs = PvsParams {
            pos_points: req.pos_points,
            neg_points: req.neg_points,
            bbox: req.bbox,
            multimask: req.multimask,
        };
        let pvs = scale_pvs_params(&raw_pvs, req.coord_space, orig_size, img_sz);
        let det = tracker.add_instance(model, fpn_feats, &pvs)?;
        detections.push(to_dto(&det, Some(orig_size))?);
    }

    let frame_index = tracker.frame_index;
    info!(
        session_id = %req.session_id,
        coord_space = ?req.coord_space,
        objects = detections.len(),
        "initialized tracker session"
    );

    Ok(Json(TrackInitResponse {
        session_id: req.session_id,
        frame_index,
        detections,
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
    eng.encode_image_bytes(&img_bytes)?;
    let orig_size = eng.orig_size;
    let model = eng
        .model
        .as_ref()
        .ok_or_else(|| ApiError(StatusCode::INTERNAL_SERVER_ERROR, "model not loaded".into()))?;
    let fpn_feats = eng
        .cached_fpn_feats
        .as_ref()
        .ok_or_else(|| ApiError(StatusCode::INTERNAL_SERVER_ERROR, "image not encoded".into()))?;

    let mut track_mgr = state.track_sessions.lock().await;
    let tracker = track_mgr.get_mut(&req.session_id)?;
    let res = tracker.propagate_frame(model, fpn_feats)?;
    let frame_index = tracker.frame_index;

    let mut detections = Vec::with_capacity(res.detections.len());
    for det in &res.detections {
        detections.push(to_dto(det, orig_size)?);
    }

    Ok(Json(PropagateResponse {
        session_id: req.session_id,
        frame_index,
        detections,
        latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
    }))
}

async fn track_reset(
    State(state): State<AppState>,
    body: Option<Json<TrackResetRequest>>,
) -> Json<serde_json::Value> {
    let session_id = body
        .map(|Json(r)| r.session_id)
        .unwrap_or_else(default_session_id);
    let removed = state.track_sessions.lock().await.remove_session(&session_id);
    Json(serde_json::json!({
        "status": "reset",
        "session_id": session_id,
        "removed": removed,
    }))
}

async fn track_delete_session(
    State(state): State<AppState>,
    Path(session_id): Path<String>,
) -> Json<serde_json::Value> {
    let removed = state.track_sessions.lock().await.remove_session(&session_id);
    Json(serde_json::json!({ "session_id": session_id, "removed": removed }))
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
    let orig_size = eng.orig_size;

    let mut proposals = Vec::with_capacity(items.len());
    for (det, cosine_score) in items {
        proposals.push(SimilarProposalDto {
            detection: to_dto(&det, orig_size)?,
            cosine_score,
        });
    }

    Ok(Json(FindSimilarResponse {
        proposals,
        latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
    }))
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
    let embedding = emb
        .squeeze(0)
        .map_err(edgetam::EdgeTamError::from)?
        .to_vec1::<f32>()
        .map_err(edgetam::EdgeTamError::from)?;

    Ok(Json(ReidExtractResponse {
        embedding,
        fg_ratio,
        latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
    }))
}

async fn autolabel_enroll(
    State(state): State<AppState>,
    Json(req): Json<AutoLabelEnrollRequest>,
) -> Result<Json<AutoLabelEnrollResponse>, ApiError> {
    let t0 = Instant::now();
    let img_bytes = decode_image_b64(&req.image_base64)?;
    let dyn_img = image::load_from_memory(&img_bytes)
        .map_err(|e| ApiError(StatusCode::BAD_REQUEST, format!("invalid image: {e}")))?;

    let mut items: Vec<EnrollExemplar> = req
        .exemplars
        .into_iter()
        .map(|item| EnrollExemplar {
            object_id: item.object_id,
            bbox: item.bbox,
            pos_points: item.pos_points,
            neg_points: item.neg_points,
        })
        .collect();
    if items.is_empty() {
        if let Some(b) = req.exemplar_box {
            items.push(EnrollExemplar {
                object_id: 0,
                bbox: b,
                pos_points: req.pos_points,
                neg_points: req.neg_points,
            });
        } else {
            return Err(ApiError(
                StatusCode::BAD_REQUEST,
                "provide `exemplars` list or `exemplar_box`".into(),
            ));
        }
    }

    let orig_size = Some((dyn_img.width(), dyn_img.height()));
    let eng = state.engine.lock().await;
    let mut mgr = state.sessions.lock().await;
    let enrolled_raw = mgr.enroll_batch(
        &req.session_id,
        &eng,
        &state.osnet,
        state.dinov3.as_deref(),
        &dyn_img,
        &items,
        req.params,
        req.preset,
        req.append,
    )?;

    let mut enrolled = Vec::with_capacity(enrolled_raw.len());
    for (object_id, det) in &enrolled_raw {
        enrolled.push(EnrolledObjectDto {
            object_id: *object_id,
            detection: to_dto(det, orig_size)?,
        });
    }
    let exemplar_detection = enrolled_raw
        .first()
        .map(|(_, d)| to_dto(d, orig_size))
        .transpose()?;

    Ok(Json(AutoLabelEnrollResponse {
        session_id: req.session_id,
        enrolled,
        exemplar_detection,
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

    let orig_size = Some((dyn_img.width(), dyn_img.height()));
    let eng = state.engine.lock().await;
    let mut mgr = state.sessions.lock().await;
    let items = mgr.predict_session(
        &req.session_id,
        &eng,
        &state.osnet,
        state.dinov3.as_deref(),
        &dyn_img,
        req.object_ids.as_deref(),
        req.preset,
        req.params.as_ref(),
    )?;

    let mut matches = Vec::with_capacity(items.len());
    for m in items {
        matches.push(AutoLabelMatchDto {
            object_id: m.object_id,
            detection: to_dto(&m.detection, orig_size)?,
            s_fpn: m.s_fpn,
            s_bg: m.s_bg,
            s_reid: m.s_reid,
            s_crop: m.s_crop,
            s_final: m.s_final,
        });
    }

    Ok(Json(AutoLabelPredictResponse {
        session_id: req.session_id,
        matches,
        latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
    }))
}

async fn autolabel_delete_session(
    State(state): State<AppState>,
    Path(session_id): Path<String>,
) -> Json<serde_json::Value> {
    let removed = state.sessions.lock().await.remove_session(&session_id);
    Json(serde_json::json!({ "session_id": session_id, "removed": removed }))
}

async fn dinov3_embed(
    State(state): State<AppState>,
    Json(req): Json<DinoV3EmbedRequest>,
) -> Result<Json<DinoV3EmbedResponse>, ApiError> {
    let t0 = Instant::now();
    let dinov3 = state.dinov3.as_ref().ok_or_else(|| {
        ApiError(
            StatusCode::SERVICE_UNAVAILABLE,
            "DINOv3 model is not loaded on this server".into(),
        )
    })?;

    validate_embed_batch_len(req.images_base64.len())
        .map_err(|e| ApiError(StatusCode::BAD_REQUEST, e.to_string()))?;
    let input_size = validate_embed_input_size(req.input_size)
        .map_err(|e| ApiError(StatusCode::BAD_REQUEST, e.to_string()))?;

    let mut embeddings = Vec::with_capacity(req.images_base64.len());
    for (idx, b64) in req.images_base64.iter().enumerate() {
        let img_bytes = decode_image_b64(b64)?;
        let dyn_img = image::load_from_memory(&img_bytes).map_err(|e| {
            ApiError(
                StatusCode::BAD_REQUEST,
                format!("invalid image at index {idx}: {e}"),
            )
        })?;
        let emb = dinov3.embed_image(&dyn_img, input_size, req.pool)?;
        embeddings.push(emb);
    }

    let dim = dinov3.cfg.hidden_size;
    let latency_ms = t0.elapsed().as_secs_f64() * 1000.0;
    info!(
        batch = embeddings.len(),
        input_size,
        pool = ?req.pool,
        dim,
        latency_ms,
        "computed DINOv3 global embeddings"
    );

    Ok(Json(DinoV3EmbedResponse {
        embeddings,
        dim,
        latency_ms,
    }))
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
    info!("shutdown signal received, draining server");
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let config = EdgeTamConfig::from_env()?;
    let filter =
        EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new(&config.rust_log));
    tracing_subscriber::fmt().with_env_filter(filter).init();

    let bind_addr = format!("{}:{}", config.server_host, config.server_port);
    let session_ttl = Duration::from_secs(config.session_ttl_secs);

    let mut engine = EdgeTamEngine::new(config)?;
    if engine.config.model_path.exists() {
        engine.load_model()?;
    } else {
        tracing::warn!(
            path = %engine.config.model_path.display(),
            "model_path does not exist yet; server starting without loaded model"
        );
    }

    let osnet_path = engine.config.osnet_model_path.as_path();
    let osnet = if osnet_path.exists() {
        OsNetInt8::from_safetensors(osnet_path, &engine.device)?
    } else {
        tracing::warn!(path = %osnet_path.display(), "OSNet weights not found; initializing zeroed OsNetInt8");
        OsNetInt8::from_var_builder(candle_nn::VarBuilder::zeros(
            candle_core::DType::F32,
            &engine.device,
        ))?
    };

    let dinov3 = match &engine.config.dinov3_model_path {
        Some(path) if path.exists() => Some(Arc::new(DinoV3VitS16::load(path, &engine.device)?)),
        Some(path) => {
            tracing::warn!(
                path = %path.display(),
                "DINOv3 weights not found; autolabel will fall back to EdgeTAM FPN features"
            );
            None
        }
        None => {
            info!("DINOV3_MODEL_PATH empty; autolabel using EdgeTAM FPN features");
            None
        }
    };

    let sessions = Arc::new(Mutex::new(AutoLabelSessionManager::new()));
    let track_sessions = Arc::new(Mutex::new(TrackSessionManager::new()));
    {
        let sessions_bg = Arc::clone(&sessions);
        let track_sessions_bg = Arc::clone(&track_sessions);
        tokio::spawn(async move {
            let mut interval = tokio::time::interval(Duration::from_secs(60));
            loop {
                interval.tick().await;
                let evicted = sessions_bg.lock().await.cleanup_expired(session_ttl);
                if evicted > 0 {
                    info!(evicted, ttl_secs = session_ttl.as_secs(), "evicted expired autolabel sessions");
                }
                let track_evicted = track_sessions_bg.lock().await.cleanup_expired(session_ttl);
                if track_evicted > 0 {
                    info!(evicted = track_evicted, ttl_secs = session_ttl.as_secs(), "evicted expired tracker sessions");
                }
            }
        });
    }

    let state = AppState {
        engine: Arc::new(Mutex::new(engine)),
        osnet: Arc::new(osnet),
        dinov3,
        sessions,
        track_sessions,
    };

    let app = Router::new()
        .route("/health", get(health))
        .route("/segment", post(segment))
        .route("/track/init", post(track_init))
        .route("/track/propagate", post(track_propagate))
        .route("/track/reset", post(track_reset))
        .route("/track/session/{session_id}", delete(track_delete_session))
        .route("/slic", post(slic_segment))
        .route("/find_similar", post(find_similar))
        .route("/reid/extract", post(reid_extract))
        .route("/dinov3/embed", post(dinov3_embed))
        .route("/autolabel/enroll", post(autolabel_enroll))
        .route("/autolabel/predict", post(autolabel_predict))
        .route("/autolabel/session/{session_id}", delete(autolabel_delete_session))
        .layer(DefaultBodyLimit::max(32 * 1024 * 1024))
        .with_state(state);

    let listener = tokio::net::TcpListener::bind(&bind_addr).await?;
    info!(addr = %bind_addr, ttl_secs = session_ttl.as_secs(), "EdgeTAM Rust server listening");
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await?;
    Ok(())
}
