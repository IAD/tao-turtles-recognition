use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;

use axum::body::Bytes;
use axum::extract::{DefaultBodyLimit, Multipart, State};
use axum::http::{StatusCode, header};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use clap::Parser;
use serde::Serialize;
use serde_json::json;
use tao_turtles::{Detection, Detector, DetectorConfig, annotate, detection_names, encode_jpeg};
use tower_http::cors::CorsLayer;
use tower_http::trace::TraceLayer;

const INDEX_HTML: &str = include_str!("../assets/index.html");
const ABOUT_HTML: &str = include_str!("../assets/about.html");
const EXAMPLE_IMAGE: &[u8] = include_bytes!("../assets/turtle-detection.jpg");
const SAMPLE_INPUT_IMAGE: &[u8] = include_bytes!("../assets/sample-input.jpg");

#[derive(Debug, Parser)]
#[command(about = "Rust/ONNX Runtime turtle detection API")]
struct Args {
    /// Path to the ONNX model (default: models/best.onnx).
    #[arg(long, env = "MODEL")]
    model: Option<PathBuf>,

    /// Listen host.
    #[arg(long, env = "HOST", default_value = "0.0.0.0")]
    host: String,

    /// Listen port (same default as the Python service).
    #[arg(long, env = "PORT", default_value_t = 8001)]
    port: u16,

    /// Confidence threshold.
    #[arg(long, env = "CONF", default_value_t = 0.5)]
    conf: f32,

    /// NMS IoU threshold.
    #[arg(long, env = "IOU", default_value_t = 0.7)]
    iou: f32,

    /// Maximum detections per image.
    #[arg(long, env = "MAX_DET", default_value_t = 300)]
    max_det: usize,

    /// ONNX Runtime intra-op threads per session (0 = available parallelism).
    #[arg(long, env = "THREADS", default_value_t = 0)]
    threads: usize,

    /// Number of ONNX Runtime sessions in the pool.
    #[arg(long, env = "SESSIONS", default_value_t = 1)]
    sessions: usize,

    /// Comma-separated class names (overrides ONNX metadata).
    #[arg(long, env = "NAMES")]
    names: Option<String>,
}

#[derive(Clone)]
struct AppState {
    detector: Arc<Detector>,
}

#[derive(Serialize)]
struct JsonResponse {
    detect_objects: Vec<Detection>,
    detect_objects_names: String,
}

struct ApiError {
    status: StatusCode,
    message: String,
}

impl ApiError {
    fn bad_request(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            message: message.into(),
        }
    }

    fn internal(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            message: message.into(),
        }
    }

    fn from_detect(err: tao_turtles::Error) -> Self {
        match err {
            tao_turtles::Error::Image(_) | tao_turtles::Error::InvalidArgument(_) => {
                Self::bad_request(err.to_string())
            }
            _ => Self::internal(err.to_string()),
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.status, Json(json!({ "detail": self.message }))).into_response()
    }
}

async fn read_upload(mut multipart: Multipart) -> Result<axum::body::Bytes, ApiError> {
    let mut fallback: Option<axum::body::Bytes> = None;
    loop {
        let field = match multipart.next_field().await {
            Ok(Some(field)) => field,
            Ok(None) => break,
            Err(e) => {
                return Err(ApiError::bad_request(format!(
                    "invalid multipart form: {e}"
                )));
            }
        };
        let is_file = field.name() == Some("file");
        let bytes = field
            .bytes()
            .await
            .map_err(|e| ApiError::bad_request(format!("failed to read multipart field: {e}")))?;
        if is_file {
            return Ok(bytes);
        }
        if fallback.is_none() {
            fallback = Some(bytes);
        }
    }
    fallback.ok_or_else(|| ApiError::bad_request("missing multipart field 'file'"))
}

async fn index_page() -> Html<&'static str> {
    Html(INDEX_HTML)
}

async fn about_page() -> Html<&'static str> {
    Html(ABOUT_HTML)
}

async fn example_image() -> Response {
    static_jpeg(EXAMPLE_IMAGE)
}

async fn sample_input_image() -> Response {
    static_jpeg(SAMPLE_INPUT_IMAGE)
}

fn static_jpeg(bytes: &'static [u8]) -> Response {
    (
        [
            (header::CONTENT_TYPE, "image/jpeg"),
            (header::CACHE_CONTROL, "public, max-age=3600"),
        ],
        Bytes::from_static(bytes),
    )
        .into_response()
}

async fn favicon() -> StatusCode {
    StatusCode::NO_CONTENT
}

async fn healthcheck() -> Json<serde_json::Value> {
    Json(json!({ "healthcheck": "Everything OK!" }))
}

async fn detect_json(
    State(state): State<AppState>,
    multipart: Multipart,
) -> Result<Json<JsonResponse>, ApiError> {
    let file = read_upload(multipart).await?;
    let detector = Arc::clone(&state.detector);
    let (_, detections) = tokio::task::spawn_blocking(move || detector.detect_bytes(&file))
        .await
        .map_err(|e| ApiError::internal(format!("detection task failed: {e}")))?
        .map_err(ApiError::from_detect)?;
    let names = detection_names(&detections);
    Ok(Json(JsonResponse {
        detect_objects: detections,
        detect_objects_names: names,
    }))
}

async fn detect_image(
    State(state): State<AppState>,
    multipart: Multipart,
) -> Result<Response, ApiError> {
    let file = read_upload(multipart).await?;
    let detector = Arc::clone(&state.detector);
    let (image, detections) = tokio::task::spawn_blocking(move || detector.detect_bytes(&file))
        .await
        .map_err(|e| ApiError::internal(format!("detection task failed: {e}")))?
        .map_err(ApiError::from_detect)?;

    let jpeg = tokio::task::spawn_blocking(move || {
        let annotated = annotate(&image, &detections);
        encode_jpeg(annotated, 85)
    })
    .await
    .map_err(|e| ApiError::internal(format!("annotation task failed: {e}")))?
    .map_err(|e| ApiError::internal(format!("failed to encode JPEG: {e}")))?;

    Ok(([(header::CONTENT_TYPE, "image/jpeg")], jpeg).into_response())
}

fn build_router(state: AppState) -> Router {
    Router::new()
        .route("/", get(index_page))
        .route("/about", get(about_page))
        .route("/docs", get(about_page))
        .route("/favicon.ico", get(favicon))
        .route("/healthcheck", get(healthcheck))
        .route("/assets/turtle-detection.jpg", get(example_image))
        .route("/assets/sample-input.jpg", get(sample_input_image))
        .route("/img_object_detection_to_json", post(detect_json))
        .route("/img_object_detection_to_img", post(detect_image))
        .layer(DefaultBodyLimit::max(64 * 1024 * 1024))
        .layer(CorsLayer::permissive())
        .layer(TraceLayer::new_for_http())
        .with_state(state)
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let args = Args::parse();
    let model = args
        .model
        .or_else(|| {
            std::env::var_os("MODEL")
                .map(PathBuf::from)
                .or_else(|| Some(PathBuf::from("models/best.onnx")))
        })
        .unwrap();

    let names = args.names.map(|s| {
        s.split(',')
            .map(|x| x.trim().to_string())
            .filter(|x| !x.is_empty())
            .collect()
    });

    let config = DetectorConfig {
        model_path: model.clone(),
        conf_threshold: args.conf,
        iou_threshold: args.iou,
        max_det: args.max_det,
        threads: args.threads,
        sessions: args.sessions,
        names,
    };
    let detector = Arc::new(Detector::new(config)?);
    tracing::info!(
        model = %model.display(),
        imgsz = detector.imgsz(),
        classes = ?detector.names(),
        threads = args.threads,
        sessions = args.sessions,
        "loaded model"
    );

    let addr: SocketAddr = format!("{}:{}", args.host, args.port).parse()?;
    let listener = tokio::net::TcpListener::bind(addr).await?;
    tracing::info!("listening on http://{}", listener.local_addr()?);

    let app = build_router(AppState { detector });
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await?;
    Ok(())
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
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
}

#[cfg(test)]
mod tests {
    use super::{ABOUT_HTML, EXAMPLE_IMAGE, INDEX_HTML, SAMPLE_INPUT_IMAGE};

    #[test]
    fn embedded_landing_page_and_assets_are_present() {
        assert!(INDEX_HTML.contains("Tao Turtles Recognition"));
        assert!(INDEX_HTML.contains("/img_object_detection_to_json"));
        assert!(INDEX_HTML.contains("/img_object_detection_to_img"));
        assert!(INDEX_HTML.contains("/assets/sample-input.jpg"));
        assert!(INDEX_HTML.contains("Found turtle regions"));
        assert!(INDEX_HTML.contains("regionOverlay"));
        assert!(INDEX_HTML.contains("/about"));
        assert!(!INDEX_HTML.contains("API reference"));
        assert!(ABOUT_HTML.contains("API reference"));
        assert!(ABOUT_HTML.contains("/img_object_detection_to_json"));
        assert!(ABOUT_HTML.contains("/img_object_detection_to_img"));
        assert!(ABOUT_HTML.contains("/assets/turtle-detection.jpg"));
        assert_eq!(&EXAMPLE_IMAGE[..2], &[0xFF, 0xD8]);
        assert_eq!(&SAMPLE_INPUT_IMAGE[..2], &[0xFF, 0xD8]);
    }
}
