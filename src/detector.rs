use std::path::{Path, PathBuf};
use std::sync::{Condvar, Mutex};
use std::time::Duration;

use image::RgbImage;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::{Tensor, ValueType};

use crate::error::{Error, Result};
use crate::postprocess::{Detection, decode_yolo_output};
use crate::preprocess::{decode_image_bytes, decode_image_path, letterbox_rgb};

/// Runtime configuration for [`Detector`].
#[derive(Debug, Clone)]
pub struct DetectorConfig {
    pub model_path: PathBuf,
    pub conf_threshold: f32,
    pub iou_threshold: f32,
    pub max_det: usize,
    /// Intra-op threads per ONNX Runtime session. `0` means use available parallelism.
    pub threads: usize,
    /// Number of independent ONNX Runtime sessions in the pool (for concurrent requests).
    pub sessions: usize,
    /// Optional override for class names. By default they are read from ONNX metadata,
    /// falling back to `["turtle"]`.
    pub names: Option<Vec<String>>,
}

impl Default for DetectorConfig {
    fn default() -> Self {
        Self {
            model_path: PathBuf::from("models/best.onnx"),
            conf_threshold: 0.5,
            iou_threshold: 0.7,
            max_det: 300,
            threads: 0,
            sessions: 1,
            names: None,
        }
    }
}

impl DetectorConfig {
    pub fn new(model_path: impl Into<PathBuf>) -> Self {
        Self {
            model_path: model_path.into(),
            ..Self::default()
        }
    }
}

/// YOLO11 detector backed by ONNX Runtime, using a pool of sessions.
pub struct Detector {
    imgsz: u32,
    num_classes: usize,
    names: Vec<String>,
    conf_threshold: f32,
    iou_threshold: f32,
    max_det: usize,
    pool: Mutex<Vec<Session>>,
    available: Condvar,
}

impl Detector {
    pub fn new(config: DetectorConfig) -> Result<Self> {
        if config.model_path.as_os_str().is_empty() {
            return Err(Error::InvalidArgument("model path is empty".into()));
        }
        if !config.model_path.exists() {
            return Err(Error::InvalidArgument(format!(
                "model file not found: {}",
                config.model_path.display()
            )));
        }
        if !(0.0..=1.0).contains(&config.conf_threshold) {
            return Err(Error::InvalidArgument(format!(
                "conf threshold must be in [0, 1], got {}",
                config.conf_threshold
            )));
        }
        if !(0.0..=1.0).contains(&config.iou_threshold) {
            return Err(Error::InvalidArgument(format!(
                "IoU threshold must be in [0, 1], got {}",
                config.iou_threshold
            )));
        }
        if config.max_det == 0 {
            return Err(Error::InvalidArgument("max_det must be > 0".into()));
        }

        let sessions = config.sessions.max(1);
        let threads = if config.threads == 0 {
            // Tiny YOLO11n models generally do not benefit from many more than 8 threads,
            // and oversubscribing logical CPUs can significantly increase latency.
            std::thread::available_parallelism()
                .map(|n| n.get().clamp(1, 8))
                .unwrap_or(1)
        } else {
            config.threads
        };

        // Load ONNX Runtime dynamically. Docker images ship the official Microsoft
        // baseline build, which works on x86-64 CPUs without AVX/AVX2 (pyke's
        // statically linked prebuilt requires AVX2 and crashes with SIGILL).
        let environment_builder = match std::env::var_os("ORT_DYLIB_PATH") {
            Some(path) if !path.is_empty() => {
                let path = PathBuf::from(path);
                ort::init_from(&path).map_err(|e| {
                    Error::InvalidArgument(format!(
                        "failed to load ONNX Runtime library {}: {e}",
                        path.display()
                    ))
                })?
            }
            _ => ort::init(),
        };
        let environment = environment_builder.with_name("tao-turtles-rust").build()?;

        let mut pool = Vec::with_capacity(sessions);
        let mut imgsz = None;
        let mut num_classes = None;
        let mut metadata_names: Option<Vec<String>> = None;

        for index in 0..sessions {
            let mut builder = Session::builder(&environment)?
                .with_optimization_level(GraphOptimizationLevel::All)
                .map_err(ort::Error::from)?
                .with_intra_threads(threads)
                .map_err(ort::Error::from)?
                .with_inter_threads(1)
                .map_err(ort::Error::from)?;
            let session = builder.commit_from_file(&config.model_path)?;

            if index == 0 {
                imgsz = Some(read_input_size(&session, &config.model_path)?);
                num_classes = read_num_classes(&session);
                metadata_names = read_names(&session);
            }
            pool.push(session);
        }

        let mut names = if let Some(ref explicit) = config.names {
            explicit.clone()
        } else if let Some(parsed) = metadata_names {
            parsed
        } else {
            vec!["turtle".to_string()]
        };
        if names.is_empty() {
            names.push("turtle".to_string());
        }
        let num_classes = num_classes.unwrap_or(names.len()).max(1);
        while names.len() < num_classes {
            names.push(format!("class_{}", names.len()));
        }
        names.truncate(num_classes);

        Ok(Self {
            imgsz: imgsz.unwrap_or(640),
            num_classes,
            names,
            conf_threshold: config.conf_threshold,
            iou_threshold: config.iou_threshold,
            max_det: config.max_det,
            pool: Mutex::new(pool),
            available: Condvar::new(),
        })
    }

    pub fn from_path(path: impl AsRef<Path>) -> Result<Self> {
        Self::new(DetectorConfig::new(path.as_ref().to_path_buf()))
    }

    pub fn imgsz(&self) -> u32 {
        self.imgsz
    }

    pub fn num_classes(&self) -> usize {
        self.num_classes
    }

    pub fn names(&self) -> &[String] {
        &self.names
    }

    pub fn conf_threshold(&self) -> f32 {
        self.conf_threshold
    }

    pub fn iou_threshold(&self) -> f32 {
        self.iou_threshold
    }

    pub fn max_det(&self) -> usize {
        self.max_det
    }

    /// Decode an image from bytes and run detection.
    pub fn detect_bytes(&self, bytes: &[u8]) -> Result<(RgbImage, Vec<Detection>)> {
        let image = decode_image_bytes(bytes)?;
        let detections = self.detect(&image)?;
        Ok((image, detections))
    }

    /// Decode an image file and run detection.
    pub fn detect_path(&self, path: impl AsRef<Path>) -> Result<(RgbImage, Vec<Detection>)> {
        let image = decode_image_path(path)?;
        let detections = self.detect(&image)?;
        Ok((image, detections))
    }

    /// Run detection on an already decoded RGB image.
    pub fn detect(&self, image: &RgbImage) -> Result<Vec<Detection>> {
        let (input, meta) = letterbox_rgb(image, self.imgsz);

        let mut session = self.acquire_session();
        let result = self.infer(&mut session, input, &meta);
        self.release_session(session);
        result
    }

    fn infer(
        &self,
        session: &mut Session,
        input: Vec<f32>,
        meta: &crate::preprocess::LetterboxMeta,
    ) -> Result<Vec<Detection>> {
        let size = self.imgsz as usize;
        let tensor = Tensor::from_array(([1usize, 3, size, size], input))?;
        let outputs = session.run(ort::inputs![tensor])?;
        if outputs.len() == 0 {
            return Err(Error::InvalidOutput("model produced no outputs".into()));
        }
        let output = outputs.get("output0").unwrap_or(&outputs[0]);
        let (shape, data) = output.try_extract_tensor::<f32>()?;
        decode_yolo_output(
            data,
            shape,
            meta,
            self.conf_threshold,
            self.iou_threshold,
            self.max_det,
            &self.names,
        )
    }

    fn acquire_session(&self) -> Session {
        let mut guard = self.pool.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(session) = guard.pop() {
                return session;
            }
            guard = self
                .available
                .wait_timeout(guard, Duration::from_secs(60))
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
    }

    fn release_session(&self, session: Session) {
        let mut guard = self.pool.lock().unwrap_or_else(|e| e.into_inner());
        guard.push(session);
        self.available.notify_one();
    }
}

fn read_input_size(session: &Session, path: &Path) -> Result<u32> {
    let input = session
        .inputs()
        .first()
        .ok_or_else(|| Error::InvalidInputShape {
            path: path.to_path_buf(),
            reason: "model has no inputs".into(),
        })?;
    match input.dtype() {
        ValueType::Tensor { shape, .. } => {
            if shape.len() != 4 {
                return Err(Error::InvalidInputShape {
                    path: path.to_path_buf(),
                    reason: format!("expected 4D NCHW input, got {shape:?}"),
                });
            }
            if shape[1] != 3 {
                return Err(Error::InvalidInputShape {
                    path: path.to_path_buf(),
                    reason: format!("expected 3 input channels, got {}", shape[1]),
                });
            }
            let h = shape[2];
            let w = shape[3];
            if h > 0 && w > 0 && h != w {
                return Err(Error::InvalidInputShape {
                    path: path.to_path_buf(),
                    reason: format!("expected square input, got {h}x{w}"),
                });
            }
            if h > 0 { Ok(h as u32) } else { Ok(640) }
        }
        other => Err(Error::InvalidInputShape {
            path: path.to_path_buf(),
            reason: format!("expected tensor input, got {other}"),
        }),
    }
}

fn read_num_classes(session: &Session) -> Option<usize> {
    let output = session.outputs().first()?;
    if let ValueType::Tensor { shape, .. } = output.dtype()
        && shape.len() == 3
    {
        let dim1 = shape[1];
        let dim2 = shape[2];
        if dim1 > 4 && (dim1 <= 1028 && dim2 > dim1) {
            return Some((dim1 - 4) as usize);
        }
        if dim2 > 4 && (dim2 <= 1028 && dim1 > dim2) {
            return Some((dim2 - 4) as usize);
        }
    }
    None
}

fn read_names(session: &Session) -> Option<Vec<String>> {
    let metadata = session.metadata().ok()?;
    let names = metadata.custom("names")?;
    let parsed = parse_names_metadata(&names);
    if parsed.is_empty() {
        None
    } else {
        Some(parsed)
    }
}

/// Parse Ultralytics ONNX metadata like `{0: 'turtle'}` or `{0: 'cat', 1: 'dog'}`.
fn parse_names_metadata(raw: &str) -> Vec<String> {
    let mut names = Vec::new();
    let mut chars = raw.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\'' || c == '"' {
            let quote = c;
            let mut value = String::new();
            let mut escaped = false;
            for next in chars.by_ref() {
                if escaped {
                    value.push(next);
                    escaped = false;
                } else if next == '\\' {
                    escaped = true;
                } else if next == quote {
                    break;
                } else {
                    value.push(next);
                }
            }
            names.push(value);
        }
    }
    names
}

#[cfg(test)]
mod tests {
    use super::parse_names_metadata;

    #[test]
    fn parses_ultralytics_names_metadata() {
        assert_eq!(
            parse_names_metadata("{0: 'turtle'}"),
            vec!["turtle".to_string()]
        );
        assert_eq!(
            parse_names_metadata("{0: 'cat', 1: \"dog\"}"),
            vec!["cat".to_string(), "dog".to_string()]
        );
    }
}
