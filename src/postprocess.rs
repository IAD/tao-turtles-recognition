use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};
use crate::preprocess::LetterboxMeta;

/// One detected object in original image pixel coordinates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Detection {
    pub name: String,
    pub confidence: f32,
    pub xmin: f32,
    pub xmax: f32,
    pub ymin: f32,
    pub ymax: f32,
    #[serde(skip)]
    pub class: u32,
}

#[derive(Debug, Clone, Copy)]
struct Candidate {
    confidence: f32,
    class: u32,
    x1: f32,
    y1: f32,
    x2: f32,
    y2: f32,
}

fn iou(a: &Candidate, b: &Candidate) -> f32 {
    let inter_x1 = a.x1.max(b.x1);
    let inter_y1 = a.y1.max(b.y1);
    let inter_x2 = a.x2.min(b.x2);
    let inter_y2 = a.y2.min(b.y2);
    let iw = (inter_x2 - inter_x1).max(0.0);
    let ih = (inter_y2 - inter_y1).max(0.0);
    let inter = iw * ih;
    let area_a = (a.x2 - a.x1).max(0.0) * (a.y2 - a.y1).max(0.0);
    let area_b = (b.x2 - b.x1).max(0.0) * (b.y2 - b.y1).max(0.0);
    let union = area_a + area_b - inter;
    if union <= 0.0 { 0.0 } else { inter / union }
}

/// Decode raw YOLO detection output `[1, 4 + nc, anchors]` (or transposed `[1, anchors, 4 + nc]`),
/// apply confidence filter, class-aware NMS, and rescale boxes back to original image coordinates.
pub fn decode_yolo_output(
    data: &[f32],
    shape: &[i64],
    meta: &LetterboxMeta,
    conf_threshold: f32,
    iou_threshold: f32,
    max_det: usize,
    names: &[String],
) -> Result<Vec<Detection>> {
    if shape.len() != 3 {
        return Err(Error::InvalidOutput(format!(
            "expected 3D output [batch, channels, anchors], got shape {shape:?}"
        )));
    }
    if shape.iter().any(|d| *d <= 0) {
        return Err(Error::InvalidOutput(format!(
            "dynamic output shape is not supported: {shape:?}"
        )));
    }
    let batch = shape[0] as usize;
    let dim1 = shape[1] as usize;
    let dim2 = shape[2] as usize;
    if batch < 1 {
        return Err(Error::InvalidOutput("empty batch".into()));
    }
    let expected = batch * dim1 * dim2;
    if data.len() != expected {
        return Err(Error::InvalidOutput(format!(
            "tensor shape {shape:?} implies {expected} values, got {}",
            data.len()
        )));
    }

    // Standard YOLO output is [1, 4+nc, anchors]. Support the transposed layout as well.
    let (channels, anchors, transposed) = if dim1 <= 4 + 1024 && dim2 > dim1 {
        (dim1, dim2, false)
    } else if dim2 <= 4 + 1024 && dim1 > dim2 {
        (dim2, dim1, true)
    } else {
        return Err(Error::InvalidOutput(format!(
            "unrecognized YOLO output shape {shape:?}"
        )));
    };
    if channels <= 4 {
        return Err(Error::InvalidOutput(format!(
            "output has no class channels: shape {shape:?}"
        )));
    }
    let num_classes = channels - 4;

    let value = |channel: usize, anchor: usize| -> f32 {
        if transposed {
            data[anchor * channels + channel]
        } else {
            data[channel * anchors + anchor]
        }
    };

    let mut candidates: Vec<Candidate> = Vec::new();
    for a in 0..anchors {
        let mut best_score = f32::NEG_INFINITY;
        let mut best_class = 0usize;
        for c in 0..num_classes {
            let score = value(4 + c, a);
            if score > best_score {
                best_score = score;
                best_class = c;
            }
        }
        if best_score.is_nan() || best_score <= conf_threshold {
            continue;
        }

        let cx = value(0, a);
        let cy = value(1, a);
        let w = value(2, a);
        let h = value(3, a);
        candidates.push(Candidate {
            confidence: best_score,
            class: best_class as u32,
            x1: cx - w / 2.0,
            y1: cy - h / 2.0,
            x2: cx + w / 2.0,
            y2: cy + h / 2.0,
        });
    }

    // Confidence descending (stable, matching torchvision/torch argsort behaviour closely enough).
    candidates.sort_by(|a, b| {
        b.confidence
            .partial_cmp(&a.confidence)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut kept: Vec<Candidate> = Vec::new();
    for cand in candidates {
        if kept.len() >= max_det {
            break;
        }
        let suppressed = kept
            .iter()
            .any(|k| k.class == cand.class && iou(&cand, k) > iou_threshold);
        if !suppressed {
            kept.push(cand);
        }
    }

    let mut detections = Vec::with_capacity(kept.len());
    for c in kept {
        let mut x1 = (c.x1 - meta.pad_x as f32) / meta.gain_x;
        let mut y1 = (c.y1 - meta.pad_y as f32) / meta.gain_y;
        let mut x2 = (c.x2 - meta.pad_x as f32) / meta.gain_x;
        let mut y2 = (c.y2 - meta.pad_y as f32) / meta.gain_y;

        let max_x = meta.orig_w as f32;
        let max_y = meta.orig_h as f32;
        x1 = x1.clamp(0.0, max_x);
        y1 = y1.clamp(0.0, max_y);
        x2 = x2.clamp(0.0, max_x);
        y2 = y2.clamp(0.0, max_y);

        let name = names
            .get(c.class as usize)
            .cloned()
            .unwrap_or_else(|| format!("class_{}", c.class));

        detections.push(Detection {
            name,
            confidence: c.confidence,
            xmin: x1,
            xmax: x2,
            ymin: y1,
            ymax: y2,
            class: c.class,
        });
    }

    Ok(detections)
}

/// Comma-separated names, matching the Python endpoint's `detect_objects_names`.
pub fn detection_names(detections: &[Detection]) -> String {
    detections
        .iter()
        .map(|d| d.name.as_str())
        .collect::<Vec<_>>()
        .join(", ")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn meta() -> LetterboxMeta {
        LetterboxMeta {
            orig_w: 640,
            orig_h: 640,
            new_w: 640,
            new_h: 640,
            pad_x: 0,
            pad_y: 0,
            gain_x: 1.0,
            gain_y: 1.0,
        }
    }

    fn raw_prediction(boxes: &[(f32, f32, f32, f32, f32)]) -> (Vec<f32>, Vec<i64>) {
        let anchors = 8400;
        let mut data = vec![0.0_f32; 5 * anchors];
        for (i, (cx, cy, w, h, score)) in boxes.iter().enumerate() {
            data[i] = *cx;
            data[anchors + i] = *cy;
            data[2 * anchors + i] = *w;
            data[3 * anchors + i] = *h;
            data[4 * anchors + i] = *score;
        }
        (data, vec![1, 5, anchors as i64])
    }

    #[test]
    fn filters_by_confidence_and_applies_nms() {
        let (data, shape) = raw_prediction(&[
            (100.0, 100.0, 50.0, 50.0, 0.95),
            // Heavy overlap with the first box -> suppressed.
            (102.0, 102.0, 50.0, 50.0, 0.90),
            // Separate box -> kept.
            (300.0, 300.0, 40.0, 40.0, 0.80),
            // Below confidence threshold -> dropped.
            (500.0, 500.0, 20.0, 20.0, 0.10),
        ]);
        let names = vec!["turtle".to_string()];
        let dets = decode_yolo_output(&data, &shape, &meta(), 0.5, 0.7, 300, &names).unwrap();
        assert_eq!(dets.len(), 2);
        assert_eq!(dets[0].name, "turtle");
        assert!((dets[0].confidence - 0.95).abs() < 1e-5);
        assert!((dets[0].xmin - 75.0).abs() < 1e-4);
        assert!((dets[0].xmax - 125.0).abs() < 1e-4);
        assert!((dets[1].confidence - 0.80).abs() < 1e-5);
    }

    #[test]
    fn rescales_letterbox_coordinates_to_original_image() {
        let (data, shape) = raw_prediction(&[(320.0, 320.0, 64.0, 64.0, 0.9)]);
        let names = vec!["turtle".to_string()];
        let m = LetterboxMeta {
            orig_w: 1280,
            orig_h: 640,
            new_w: 640,
            new_h: 320,
            pad_x: 0,
            pad_y: 160,
            gain_x: 0.5,
            gain_y: 0.5,
        };
        let dets = decode_yolo_output(&data, &shape, &m, 0.5, 0.7, 300, &names).unwrap();
        assert_eq!(dets.len(), 1);
        assert!((dets[0].xmin - 576.0).abs() < 1e-3);
        assert!((dets[0].xmax - 704.0).abs() < 1e-3);
        assert!((dets[0].ymin - 256.0).abs() < 1e-3);
        assert!((dets[0].ymax - 384.0).abs() < 1e-3);
    }
}
