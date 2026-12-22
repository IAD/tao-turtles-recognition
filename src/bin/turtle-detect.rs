use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use clap::Parser;
use serde::Serialize;
use tao_turtles::{Detection, Detector, DetectorConfig, annotate, detection_names, encode_jpeg};

#[derive(Debug, Parser)]
#[command(about = "Detect turtles on photos using Rust + ONNX Runtime")]
struct Args {
    /// Path to the ONNX model.
    #[arg(long, env = "MODEL")]
    model: Option<PathBuf>,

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

    /// Output JSON.
    #[arg(long)]
    json: bool,

    /// Save annotated JPEG for a single input image.
    #[arg(long)]
    out: Option<PathBuf>,

    /// Benchmark: run N iterations over all input images and print latency/throughput.
    #[arg(long, value_name = "N")]
    bench: Option<usize>,

    /// Warmup iterations before benchmark.
    #[arg(long, default_value_t = 3)]
    warmup: usize,

    /// Images or directories to process.
    #[arg(required = true)]
    inputs: Vec<PathBuf>,
}

#[derive(Serialize)]
struct FileResult {
    file: String,
    detect_objects: Vec<Detection>,
    detect_objects_names: String,
}

#[derive(Serialize)]
struct BenchResult {
    model: String,
    images: usize,
    iterations: usize,
    warmup: usize,
    threads: usize,
    sessions: usize,
    mean_ms: f64,
    p50_ms: f64,
    p95_ms: f64,
    min_ms: f64,
    max_ms: f64,
    throughput_img_s: f64,
}

fn is_image(path: &Path) -> bool {
    matches!(
        path.extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase())
            .as_deref(),
        Some("jpg" | "jpeg" | "png" | "webp" | "bmp" | "gif")
    )
}

fn collect_images(path: &Path, out: &mut Vec<PathBuf>) -> anyhow::Result<()> {
    if path.is_dir() {
        let mut entries: Vec<PathBuf> = fs::read_dir(path)?
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .collect();
        entries.sort();
        for entry in entries {
            collect_images(&entry, out)?;
        }
    } else if path.is_file() && is_image(path) {
        out.push(path.to_path_buf());
    }
    Ok(())
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((p / 100.0) * (sorted.len() - 1) as f64).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn main() -> anyhow::Result<()> {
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

    let mut images = Vec::new();
    for input in &args.inputs {
        collect_images(input, &mut images)?;
    }
    images.sort();
    images.dedup();
    if images.is_empty() {
        anyhow::bail!("no supported image files found in {:?}", args.inputs);
    }

    let detector = Detector::new(DetectorConfig {
        model_path: model.clone(),
        conf_threshold: args.conf,
        iou_threshold: args.iou,
        max_det: args.max_det,
        threads: args.threads,
        sessions: args.sessions,
        names,
    })?;

    if let Some(iterations) = args.bench {
        if iterations == 0 {
            anyhow::bail!("--bench must be > 0");
        }
        // Warmup.
        for _ in 0..args.warmup {
            for path in &images {
                let _ = detector.detect_path(path)?;
            }
        }
        let mut latencies_ms = Vec::with_capacity(iterations * images.len());
        let start_all = Instant::now();
        for _ in 0..iterations {
            for path in &images {
                let started = Instant::now();
                let _ = detector.detect_path(path)?;
                latencies_ms.push(started.elapsed().as_secs_f64() * 1000.0);
            }
        }
        let total_sec = start_all.elapsed().as_secs_f64();
        let mut sorted = latencies_ms.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let mean = sorted.iter().sum::<f64>() / sorted.len() as f64;
        let result = BenchResult {
            model: model.display().to_string(),
            images: images.len(),
            iterations,
            warmup: args.warmup,
            threads: args.threads,
            sessions: args.sessions,
            mean_ms: mean,
            p50_ms: percentile(&sorted, 50.0),
            p95_ms: percentile(&sorted, 95.0),
            min_ms: sorted[0],
            max_ms: *sorted.last().unwrap(),
            throughput_img_s: (iterations * images.len()) as f64 / total_sec,
        };
        if args.json {
            println!("{}", serde_json::to_string_pretty(&result)?);
        } else {
            println!(
                "model={} images={} runs={} warmup={} threads={} sessions={}",
                result.model,
                result.images,
                result.iterations * result.images,
                result.warmup,
                result.threads,
                result.sessions
            );
            println!(
                "latency ms: mean={:.2} p50={:.2} p95={:.2} min={:.2} max={:.2}",
                result.mean_ms, result.p50_ms, result.p95_ms, result.min_ms, result.max_ms
            );
            println!("throughput: {:.2} img/s", result.throughput_img_s);
        }
        return Ok(());
    }

    if args.out.is_some() && images.len() != 1 {
        anyhow::bail!("--out requires exactly one input image");
    }

    let mut results = Vec::with_capacity(images.len());
    for path in &images {
        let (image, detections) = detector.detect_path(path)?;
        if let Some(out) = &args.out {
            let annotated = annotate(&image, &detections);
            let jpeg = encode_jpeg(annotated, 85)?;
            fs::write(out, jpeg)?;
        }
        results.push(FileResult {
            file: path.display().to_string(),
            detect_objects_names: detection_names(&detections),
            detect_objects: detections,
        });
    }

    if args.json {
        println!("{}", serde_json::to_string_pretty(&results)?);
    } else {
        for result in results {
            if result.detect_objects.is_empty() {
                println!("{}: no turtles", result.file);
                continue;
            }
            println!(
                "{}: {} detection(s) [{}]",
                result.file,
                result.detect_objects.len(),
                result.detect_objects_names
            );
            for det in result.detect_objects {
                println!(
                    "  {} {:.1}% bbox=[{:.2}, {:.2}, {:.2}, {:.2}]",
                    det.name,
                    det.confidence * 100.0,
                    det.xmin,
                    det.ymin,
                    det.xmax,
                    det.ymax
                );
            }
        }
        if let Some(out) = &args.out {
            println!("saved annotated image to {}", out.display());
        }
    }

    Ok(())
}
