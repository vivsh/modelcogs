//! Bounded image decoding for local inference only.
use super::{ImageInput, diagnostic::*};
use crate::ModelError;
use image::{DynamicImage, ImageDecoder, ImageError, ImageFormat, ImageResult, RgbaImage};
use std::{
    fs::File,
    io::{self, BufRead, BufReader, Cursor, Seek, SeekFrom},
};

/// Translate native codec and filesystem errors with the failing image input index.
pub(crate) fn failure(
    op: &'static str,
    stage: LocalStage,
    index: Option<usize>,
    error: ImageError,
) -> ModelError {
    let issue = match &error {
        ImageError::IoError(e) if e.kind() == io::ErrorKind::UnexpectedEof => {
            LocalIssue::InvalidMedia
        }
        ImageError::IoError(e) => LocalIssue::Io(e.kind(), e.raw_os_error()),
        ImageError::Limits(_) => LocalIssue::OutputLimit,
        _ => LocalIssue::InvalidMedia,
    };
    let mut diagnostic = VisionDiagnostic::new(stage, issue);
    diagnostic.input_index = index;
    diagnostic.error(op, format!("Still image {stage:?} failed: {error}"))
}

async fn blocking<T: Send + 'static>(
    op: &'static str,
    stage: LocalStage,
    index: Option<usize>,
    work: impl FnOnce() -> ImageResult<T> + Send + 'static,
) -> Result<T, ModelError> {
    tokio::task::spawn_blocking(work)
        .await
        .map_err(|e| io_error(op, stage, io::Error::other(e)))?
        .map_err(|e| failure(op, stage, index, e))
}

fn malformed(
    format: ImageFormat,
    reason: impl Into<Box<dyn std::error::Error + Send + Sync>>,
) -> ImageError {
    ImageError::Decoding(image::error::DecodingError::new(format.into(), reason))
}

/// Keep both the decoded raster and any single resampling buffer within the native allocation limit.
pub(crate) fn buffer_limit(w: u32, h: u32, bytes_per_pixel: u64) -> ImageResult<()> {
    image::Limits::default().reserve((u64::from(w) * u64::from(h)).saturating_mul(bytes_per_pixel))
}

/// Decode a complete PNG, including trailing chunks and checksums.
fn png(reader: impl BufRead + Seek) -> ImageResult<RgbaImage> {
    let bad = |e| match e {
        png::DecodingError::IoError(e) if e.kind() != io::ErrorKind::UnexpectedEof => {
            ImageError::IoError(e)
        }
        other => malformed(ImageFormat::Png, other),
    };
    let mut options = png::DecodeOptions::default();
    options.set_ignore_checksums(false);
    options.set_skip_ancillary_crc_failures(false);
    let mut decoder = png::Decoder::new_with_options(reader, options);
    decoder.set_transformations(png::Transformations::normalize_to_color8());
    let mut reader = decoder.read_info().map_err(bad)?;
    let info = reader.info();
    let (w, h) = info.size();
    buffer_limit(w, h, 4)?;
    if info.animation_control.is_some() {
        return Err(malformed(
            ImageFormat::Png,
            "expected a standalone still, found animated PNG",
        ));
    }
    let invalid = || malformed(ImageFormat::Png, "invalid PNG raster length");
    let mut bytes = vec![0; reader.output_buffer_size().ok_or_else(invalid)?];
    let frame = reader.next_frame(&mut bytes).map_err(bad)?;
    reader.finish().map_err(bad)?;
    let image = match frame.color_type {
        png::ColorType::Rgba => {
            return RgbaImage::from_raw(w, h, bytes).ok_or_else(invalid);
        }
        png::ColorType::Rgb => {
            DynamicImage::ImageRgb8(image::RgbImage::from_raw(w, h, bytes).ok_or_else(invalid)?)
        }
        png::ColorType::GrayscaleAlpha => DynamicImage::ImageLumaA8(
            image::GrayAlphaImage::from_raw(w, h, bytes).ok_or_else(invalid)?,
        ),
        png::ColorType::Grayscale => {
            DynamicImage::ImageLuma8(image::GrayImage::from_raw(w, h, bytes).ok_or_else(invalid)?)
        }
        png::ColorType::Indexed => {
            return Err(malformed(
                ImageFormat::Png,
                "indexed pixels were not expanded",
            ));
        }
    };
    Ok(image.into_rgba8())
}

/// Check the primary JPEG through its own EOI, skipping length-delimited metadata (including embedded thumbnails).
fn check_jpeg(reader: &mut (impl BufRead + Seek)) -> ImageResult<()> {
    loop {
        if reader.skip_until(0xff)? == 0 {
            return Err(malformed(
                ImageFormat::Jpeg,
                "missing JPEG end-of-image marker",
            ));
        }
        let mut marker = [0xff];
        while marker[0] == 0xff {
            reader.read_exact(&mut marker)?;
        }
        match marker[0] {
            0xd9 => break,
            0x00 | 0x01 | 0xd0..=0xd8 => continue,
            _ => {}
        }
        let mut length = [0; 2];
        reader.read_exact(&mut length)?;
        let length = u16::from_be_bytes(length)
            .checked_sub(2)
            .ok_or_else(|| malformed(ImageFormat::Jpeg, "invalid JPEG marker length"))?;
        reader.seek_relative(i64::from(length))?;
    }
    reader.rewind()?;
    Ok(())
}

/// Configure strict decoding and use the dimensions in the JPEG header to bound allocations.
fn jpeg_decoder<R: BufRead + Seek>(reader: R) -> zune_jpeg::JpegDecoder<R> {
    let options = zune_core::options::DecoderOptions::default()
        .set_strict_mode(true)
        .set_max_width(u16::MAX as usize)
        .set_max_height(u16::MAX as usize)
        .jpeg_set_out_colorspace(zune_core::colorspace::ColorSpace::RGBA);
    zune_jpeg::JpegDecoder::new_with_options(reader, options)
}
fn jpeg_error(error: zune_jpeg::errors::DecodeErrors) -> ImageError {
    malformed(ImageFormat::Jpeg, error.to_string())
}
/// Decode a JPEG in encoded coordinates.
fn jpeg(mut reader: impl BufRead + Seek) -> ImageResult<RgbaImage> {
    check_jpeg(&mut reader)?;
    let mut decoder = jpeg_decoder(reader);
    decoder.decode_headers().map_err(jpeg_error)?;
    let (w, h) = decoder
        .dimensions()
        .ok_or_else(|| malformed(ImageFormat::Jpeg, "missing JPEG dimensions"))?;
    let (w, h) = (w as u32, h as u32);
    buffer_limit(w, h, 4)?;
    let bytes = decoder.decode().map_err(jpeg_error)?;
    let pixels = RgbaImage::from_raw(w, h, bytes)
        .ok_or_else(|| malformed(ImageFormat::Jpeg, "incomplete RGBA raster"))?;
    Ok(pixels)
}

/// Decode the complete still in encoded pixel coordinates, without display scaling.
fn read(mut reader: impl BufRead + Seek) -> ImageResult<RgbaImage> {
    let format = image::guess_format(reader.fill_buf()?).ok();
    match format {
        Some(ImageFormat::Png) => png(reader),
        Some(ImageFormat::Jpeg) => jpeg(reader),
        Some(ImageFormat::WebP) => {
            let mut header = [0; 8];
            reader.read_exact(&mut header)?;
            let length = u32::from_le_bytes([header[4], header[5], header[6], header[7]]);
            if reader.seek(SeekFrom::End(0))? < 8 + u64::from(length) {
                return Err(malformed(ImageFormat::WebP, "truncated WebP RIFF payload"));
            }
            reader.rewind()?;
            let mut decoder = image::codecs::webp::WebPDecoder::new(reader)?;
            if decoder.has_animation() {
                return Err(malformed(
                    ImageFormat::WebP,
                    "expected a standalone still, found animated WebP",
                ));
            }
            let (w, h) = decoder.dimensions();
            buffer_limit(w, h, 4)?;
            decoder.set_limits(image::Limits::default())?;
            Ok(DynamicImage::from_decoder(decoder)?.into_rgba8())
        }
        _ => Err(ImageError::Unsupported(
            image::error::UnsupportedError::from_format_and_kind(
                image::error::ImageFormatHint::Unknown,
                image::error::UnsupportedErrorKind::GenericFeature(
                    "expected PNG, JPEG, or WebP content".into(),
                ),
            ),
        )),
    }
}

/// Blocking workers own their inputs through completion, including when the caller drops the future.
pub(crate) async fn decode(
    op: &'static str,
    stage: LocalStage,
    index: usize,
    source: ImageInput<'_>,
) -> Result<RgbaImage, ModelError> {
    match source {
        ImageInput::File(path) => {
            let path = path.to_owned();
            blocking(op, stage, Some(index), move || {
                read(BufReader::new(File::open(path)?))
            })
            .await
        }
        ImageInput::Buffer(bytes) => {
            let bytes = bytes.to_vec();
            blocking(op, stage, Some(index), move || read(Cursor::new(bytes))).await
        }
    }
}

#[cfg(test)]
#[path = "tests/codec.rs"]
mod tests;
