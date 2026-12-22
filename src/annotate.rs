use font8x8::UnicodeFonts;
use image::codecs::jpeg::JpegEncoder;
use image::{DynamicImage, Rgb, RgbImage};

use crate::postprocess::Detection;

const PALETTE: [[u8; 3]; 8] = [
    [255, 56, 56],
    [255, 157, 151],
    [255, 112, 31],
    [255, 178, 29],
    [207, 210, 49],
    [72, 249, 10],
    [146, 204, 23],
    [61, 219, 134],
];

fn class_color(class: u32) -> Rgb<u8> {
    let c = PALETTE[(class as usize) % PALETTE.len()];
    Rgb(c)
}

fn set_pixel(img: &mut RgbImage, x: i32, y: i32, color: Rgb<u8>) {
    if x >= 0 && y >= 0 && (x as u32) < img.width() && (y as u32) < img.height() {
        img.put_pixel(x as u32, y as u32, color);
    }
}

fn fill_rect(img: &mut RgbImage, x1: i32, y1: i32, x2: i32, y2: i32, color: Rgb<u8>) {
    let x1 = x1.max(0);
    let y1 = y1.max(0);
    let x2 = x2.min(img.width() as i32 - 1);
    let y2 = y2.min(img.height() as i32 - 1);
    for y in y1..=y2 {
        for x in x1..=x2 {
            set_pixel(img, x, y, color);
        }
    }
}

fn draw_rect(
    img: &mut RgbImage,
    x1: i32,
    y1: i32,
    x2: i32,
    y2: i32,
    color: Rgb<u8>,
    thickness: i32,
) {
    for t in 0..thickness {
        // Top and bottom edges.
        for x in (x1 - t)..=(x2 + t) {
            set_pixel(img, x, y1 - t, color);
            set_pixel(img, x, y2 + t, color);
        }
        // Left and right edges.
        for y in (y1 - t)..=(y2 + t) {
            set_pixel(img, x1 - t, y, color);
            set_pixel(img, x2 + t, y, color);
        }
    }
}

/// Draw text using the embedded `font8x8` bitmap font. Returns (text_width, text_height).
fn draw_text(
    img: &mut RgbImage,
    x: i32,
    y: i32,
    text: &str,
    color: Rgb<u8>,
    scale: i32,
) -> (i32, i32) {
    let chars: Vec<char> = text.chars().collect();
    let char_w = 8 * scale;
    let char_h = 8 * scale;
    for (i, ch) in chars.iter().enumerate() {
        let Some(glyph) = font8x8::BASIC_FONTS.get(*ch) else {
            continue;
        };
        let ox = x + i as i32 * char_w;
        for (row, bits) in glyph.iter().enumerate() {
            for col in 0..8 {
                if bits & (1 << col) != 0 {
                    let px = ox + col * scale;
                    let py = y + row as i32 * scale;
                    fill_rect(img, px, py, px + scale - 1, py + scale - 1, color);
                }
            }
        }
    }
    (chars.len() as i32 * char_w, char_h)
}

/// Draw bounding boxes and labels, returning a new RGB image.
pub fn annotate(image: &RgbImage, detections: &[Detection]) -> RgbImage {
    let mut out = image.clone();
    let mut sorted: Vec<&Detection> = detections.iter().collect();
    sorted.sort_by(|a, b| {
        a.xmin
            .partial_cmp(&b.xmin)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let scale = ((out.width().max(out.height()) as f32 / 640.0).round() as i32).clamp(1, 3);
    let thickness = scale.max(2);

    for det in sorted {
        let color = class_color(det.class);
        let x1 = det.xmin.round() as i32;
        let y1 = det.ymin.round() as i32;
        let x2 = det.xmax.round() as i32;
        let y2 = det.ymax.round() as i32;
        draw_rect(&mut out, x1, y1, x2, y2, color, thickness);

        let label = format!("{}: {}%", det.name, (det.confidence * 100.0) as i32);
        let (text_w, text_h) = {
            let chars = label.chars().count() as i32;
            (chars * 8 * scale, 8 * scale)
        };
        let pad = scale;
        let box_w = text_w + 2 * pad;
        let box_h = text_h + 2 * pad;
        let label_x = x1.max(0).min((out.width() as i32 - box_w).max(0));
        let mut label_y = y1 - box_h;
        if label_y < 0 {
            label_y = y1;
        }
        label_y = label_y.clamp(0, (out.height() as i32 - box_h).max(0));

        fill_rect(
            &mut out,
            label_x,
            label_y,
            label_x + box_w - 1,
            label_y + box_h - 1,
            color,
        );
        let lum = 0.299 * color[0] as f32 + 0.587 * color[1] as f32 + 0.114 * color[2] as f32;
        let text_color = if lum > 160.0 {
            Rgb([0, 0, 0])
        } else {
            Rgb([255, 255, 255])
        };
        draw_text(
            &mut out,
            label_x + pad,
            label_y + pad,
            &label,
            text_color,
            scale,
        );
    }

    out
}

/// Encode an RGB image as JPEG with the given quality (Python service uses quality 85).
pub fn encode_jpeg(image: RgbImage, quality: u8) -> Result<Vec<u8>, image::ImageError> {
    let mut buf = Vec::new();
    let mut encoder = JpegEncoder::new_with_quality(&mut buf, quality);
    encoder.encode_image(&DynamicImage::ImageRgb8(image))?;
    Ok(buf)
}
