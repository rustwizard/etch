use anyhow::Result;
use candle_core::Tensor;

pub fn save_image(img: &Tensor, path: &str) -> Result<()> {
    let abs = std::env::current_dir().unwrap_or_default().join(path);
    let path = abs.as_path();
    let (c, h, w) = img.dims3()?;
    anyhow::ensure!(c == 3, "expected 3-channel RGB tensor, got {c} channels");
    let pixels = img.permute((1, 2, 0))?.flatten_all()?.to_vec1::<u8>()?;
    let format = match path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .as_deref()
    {
        Some("png") => image::ImageFormat::Png,
        Some("jpg" | "jpeg") => image::ImageFormat::Jpeg,
        other => anyhow::bail!("unsupported image extension {other:?}: expected png or jpeg"),
    };
    // Encode into a unique temporary file in the destination directory and
    // rename it into place only after a complete encode. A failed or
    // interrupted encode never leaves a truncated file at the final path.
    let file_name = path.file_name().and_then(|n| n.to_str()).unwrap_or("image");
    let tmp = path.with_file_name(format!(
        ".{file_name}.tmp-{}-{}",
        std::process::id(),
        rand::random::<u32>()
    ));
    let result = (|| -> Result<()> {
        if format == image::ImageFormat::Png {
            // Fast PNG compression: ~3–5× quicker to encode than the default
            // at ~10–20% larger files. Lossless — pixels are identical either
            // way, which matters for batch runs where saving adds up.
            use image::ImageEncoder as _;
            use image::codecs::png::{CompressionType, FilterType, PngEncoder};
            let file = std::fs::File::create(&tmp)?;
            let encoder =
                PngEncoder::new_with_quality(file, CompressionType::Fast, FilterType::Adaptive);
            encoder.write_image(&pixels, w as u32, h as u32, image::ExtendedColorType::Rgb8)?;
        } else {
            // Format is passed explicitly: the temp path has no image
            // extension to guess from.
            image::save_buffer_with_format(
                &tmp,
                &pixels,
                w as u32,
                h as u32,
                image::ColorType::Rgb8,
                image::ImageFormat::Jpeg,
            )?;
        }
        std::fs::rename(&tmp, path)?;
        Ok(())
    })();
    if result.is_err() {
        // Best-effort cleanup; a leftover temp file is never mistaken for the
        // final image because the destination is only created by the rename.
        let _ = std::fs::remove_file(&tmp);
    }
    result?;
    tracing::info!("Saved: {}", path.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_tensor() -> Tensor {
        // 3×2×2 RGB gradient, deterministic
        let data: Vec<u8> = (0..12).map(|i| (i * 20) as u8).collect();
        Tensor::from_slice(&data, (3, 2, 2), &candle_core::Device::Cpu).expect("valid test tensor")
    }

    #[test]
    fn saves_valid_png() {
        let dir = std::env::temp_dir().join(format!("etch-test-png-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let path = dir.join("t.png");
        save_image(&test_tensor(), path.to_str().expect("utf8 path")).expect("save png");
        let img = image::open(&path).expect("readable png");
        assert_eq!(img.width(), 2);
        assert_eq!(img.height(), 2);
        // Round-trip check: channel 0, pixel (0,0) is 0; channel 2, pixel (1,1) is 11*20
        let rgb = img.to_rgb8();
        assert_eq!(rgb.get_pixel(0, 0).0[0], 0);
        assert_eq!(rgb.get_pixel(1, 1).0[2], 220);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn saves_valid_jpeg() {
        let dir = std::env::temp_dir().join(format!("etch-test-jpg-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let path = dir.join("t.jpg");
        save_image(&test_tensor(), path.to_str().expect("utf8 path")).expect("save jpeg");
        let img = image::open(&path).expect("readable jpeg");
        assert_eq!(img.width(), 2);
        assert_eq!(img.height(), 2);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn leaves_no_temp_file_behind_and_replaces_atomically() {
        let dir = std::env::temp_dir().join(format!(
            "etch-test-atomic-{}-{}",
            std::process::id(),
            rand::random::<u32>()
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let path = dir.join("t.png");
        std::fs::write(&path, b"previous-image-bytes").expect("write previous file");
        save_image(&test_tensor(), path.to_str().expect("utf8 path")).expect("save png");
        let img = image::open(&path).expect("readable png");
        assert_eq!((img.width(), img.height()), (2, 2));
        let names: Vec<String> = std::fs::read_dir(&dir)
            .expect("read dir")
            .map(|e| e.expect("entry").file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(names, vec!["t.png".to_string()], "{names:?}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn rejects_non_rgb() {
        let gray = Tensor::zeros((1, 2, 2), candle_core::DType::U8, &candle_core::Device::Cpu)
            .expect("valid tensor");
        let err = save_image(&gray, "/tmp/never-written.png").expect_err("must reject 1 channel");
        assert!(err.to_string().contains("3-channel"), "{err}");
    }
}
