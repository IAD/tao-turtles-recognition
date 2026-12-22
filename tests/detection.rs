use std::path::PathBuf;

use tao_turtles::{Detector, DetectorConfig, annotate, encode_jpeg};

fn project_path(relative: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(relative)
}

#[test]
fn detects_known_turtle_photo() {
    let model = project_path("models/best.onnx");
    let fixture = project_path("tests/fixtures/yak-4.jpg");
    assert!(model.exists(), "missing model: {}", model.display());
    assert!(fixture.exists(), "missing fixture: {}", fixture.display());

    let mut config = DetectorConfig::new(model);
    config.threads = 4;
    let detector = Detector::new(config).expect("detector should load");

    let (image, detections) = detector
        .detect_path(&fixture)
        .expect("detection should succeed");
    assert_eq!(image.width(), 2048);
    assert_eq!(image.height(), 1536);
    assert!(!detections.is_empty(), "expected at least one turtle");

    let best = &detections[0];
    assert_eq!(best.name, "turtle");
    assert!(
        best.confidence > 0.85,
        "unexpected confidence {}",
        best.confidence
    );
    assert!(best.xmin < best.xmax && best.ymin < best.ymax);
    assert!(best.xmin >= 0.0 && best.xmax <= image.width() as f32);
    assert!(best.ymin >= 0.0 && best.ymax <= image.height() as f32);

    let annotated = annotate(&image, &detections);
    assert_eq!(annotated.dimensions(), image.dimensions());
    let jpeg = encode_jpeg(annotated, 85).expect("JPEG encoding should succeed");
    assert!(jpeg.len() > 10_000);
    assert_eq!(&jpeg[..2], &[0xFF, 0xD8]);
}
