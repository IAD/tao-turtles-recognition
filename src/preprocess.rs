use fast_image_resize::images::Image as FirImage;
use fast_image_resize::images::ImageRef as FirImageRef;
use fast_image_resize::{FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer};
use image::RgbImage;

/// Geometry of the letterbox transform, mirroring Ultralytics' `LetterBox` + `scale_boxes`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LetterboxMeta {
    pub orig_w: u32,
    pub orig_h: u32,
    pub new_w: u32,
    pub new_h: u32,
    pub pad_x: i32,
    pub pad_y: i32,
    pub gain_x: f32,
    pub gain_y: f32,
}

/// Resize + center-pad an RGB image to a square `imgsz x imgsz` canvas and convert it to a
/// normalized NCHW float tensor (RGB, 0..1, padding = 114/255).
///
/// This follows the preprocessing used by Ultralytics YOLO11:
/// - aspect-preserving bilinear resize (scale-up allowed);
/// - padding with color 114 on all sides;
/// - RGB channel order (the model was trained/exported with RGB input).
pub fn letterbox_rgb(image: &RgbImage, imgsz: u32) -> (Vec<f32>, LetterboxMeta) {
    let orig_w = image.width();
    let orig_h = image.height();
    let target = imgsz as f32;

    let scale = (target / orig_h as f32).min(target / orig_w as f32);
    let new_w = ((orig_w as f32 * scale).round() as u32).max(1);
    let new_h = ((orig_h as f32 * scale).round() as u32).max(1);

    // Use fast_image_resize with a bilinear interpolating filter close to OpenCV's INTER_LINEAR.
    // This is SIMD-optimized and much faster than `image::imageops::resize` for large photos.
    let resized_image = if (new_w, new_h) != (orig_w, orig_h) {
        let src = FirImageRef::new(orig_w, orig_h, image.as_raw(), PixelType::U8x3)
            .expect("valid source image");
        let mut dst = FirImage::new(new_w, new_h, PixelType::U8x3);
        let mut resizer = Resizer::new();
        resizer
            .resize(
                &src,
                &mut dst,
                &ResizeOptions::new().resize_alg(ResizeAlg::Interpolation(FilterType::Bilinear)),
            )
            .expect("valid resize parameters");
        Some(dst)
    } else {
        None
    };
    let resized_ref: &[u8] = resized_image
        .as_ref()
        .map(|img| img.buffer())
        .unwrap_or_else(|| image.as_raw());

    let dw = (imgsz as f32 - new_w as f32) / 2.0;
    let dh = (imgsz as f32 - new_h as f32) / 2.0;
    let pad_x = (dw - 0.1).round() as i32;
    let pad_y = (dh - 0.1).round() as i32;

    let gain_x = new_w as f32 / orig_w as f32;
    let gain_y = new_h as f32 / orig_h as f32;

    let s = imgsz as usize;
    let plane = s * s;
    let pad_value = 114.0_f32 / 255.0;
    let mut tensor = vec![pad_value; 3 * plane];

    let row_stride = new_w as usize * 3;
    for y in 0..new_h {
        let dst_y = pad_y + y as i32;
        if dst_y < 0 || dst_y >= imgsz as i32 {
            continue;
        }
        let src_row = &resized_ref[y as usize * row_stride..(y as usize + 1) * row_stride];
        let dst_row_start = dst_y as usize * s;
        for x in 0..new_w {
            let dst_x = pad_x + x as i32;
            if dst_x < 0 || dst_x >= imgsz as i32 {
                continue;
            }
            let sp = x as usize * 3;
            let idx = dst_row_start + dst_x as usize;
            tensor[idx] = src_row[sp] as f32 / 255.0;
            tensor[plane + idx] = src_row[sp + 1] as f32 / 255.0;
            tensor[2 * plane + idx] = src_row[sp + 2] as f32 / 255.0;
        }
    }

    (
        tensor,
        LetterboxMeta {
            orig_w,
            orig_h,
            new_w,
            new_h,
            pad_x,
            pad_y,
            gain_x,
            gain_y,
        },
    )
}

/// Decode image bytes into an RGB image using `image`.
pub fn decode_image_bytes(bytes: &[u8]) -> Result<RgbImage, image::ImageError> {
    Ok(image::load_from_memory(bytes)?.to_rgb8())
}

/// Decode an image file into an RGB image using `image`.
pub fn decode_image_path(path: impl AsRef<std::path::Path>) -> Result<RgbImage, image::ImageError> {
    Ok(image::open(path)?.to_rgb8())
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    #[test]
    fn letterbox_keeps_aspect_ratio_and_pads() {
        let mut img = RgbImage::new(1280, 640);
        for p in img.pixels_mut() {
            *p = Rgb([255, 0, 0]);
        }
        let (tensor, meta) = letterbox_rgb(&img, 640);
        assert_eq!(meta.new_w, 640);
        assert_eq!(meta.new_h, 320);
        assert_eq!(meta.pad_y, 160);
        assert_eq!(meta.pad_x, 0);
        // Top-left corner is padding (114/255).
        assert!((tensor[0] - 114.0 / 255.0).abs() < 1e-6);
        // Center is the red channel, green/blue are zero.
        let plane = 640 * 640;
        let center = 320 * 640 + 320;
        assert!((tensor[center] - 1.0).abs() < 1e-6);
        assert!(tensor[plane + center].abs() < 1e-6);
        assert!(tensor[2 * plane + center].abs() < 1e-6);
    }
}
