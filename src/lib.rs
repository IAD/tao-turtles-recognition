//! Rust/ONNX Runtime experiment for recognizing turtles on photos.
//!
//! The crate exposes a small YOLO11 detector built on ONNX Runtime plus the two API binaries:
//! `turtle-server` (HTTP service compatible with `main.py`) and `turtle-detect` (CLI / benchmark).

pub mod annotate;
pub mod detector;
pub mod error;
pub mod postprocess;
pub mod preprocess;

pub use annotate::{annotate, encode_jpeg};
pub use detector::{Detector, DetectorConfig};
pub use error::{Error, Result};
pub use postprocess::{Detection, decode_yolo_output, detection_names};
pub use preprocess::{LetterboxMeta, decode_image_bytes, decode_image_path, letterbox_rgb};
