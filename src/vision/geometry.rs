//! Source rectangles and bounded, premultiplied CPU preprocessing.
#[cfg(any(feature = "local-pose", feature = "local-face-detection"))]
use super::codec;
#[cfg(any(feature = "local-pose", feature = "local-face-detection"))]
use image::{ImageResult, Rgba, RgbaImage, imageops};
use std::{
    fmt,
    path::{Path, PathBuf},
};

/// Source of encoded PNG, JPEG, or WebP bytes. The signature selects the decoder.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ImageInput<'a> {
    /// Read a local file when the request executes.
    File(&'a Path),
    /// Decode these bytes in memory.
    Buffer(&'a [u8]),
}
impl fmt::Debug for ImageInput<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::File(path) => f.debug_tuple("File").field(path).finish(),
            Self::Buffer(b) => f.debug_struct("Buffer").field("len", &b.len()).finish(),
        }
    }
}
impl<'a> From<&'a Path> for ImageInput<'a> {
    fn from(p: &'a Path) -> Self {
        Self::File(p)
    }
}
impl<'a> From<&'a PathBuf> for ImageInput<'a> {
    fn from(p: &'a PathBuf) -> Self {
        Self::File(p)
    }
}
impl<'a> From<&'a [u8]> for ImageInput<'a> {
    fn from(b: &'a [u8]) -> Self {
        Self::Buffer(b)
    }
}
impl<'a> From<&'a Vec<u8>> for ImageInput<'a> {
    fn from(b: &'a Vec<u8>) -> Self {
        Self::Buffer(b)
    }
}
impl<'a, const N: usize> From<&'a [u8; N]> for ImageInput<'a> {
    fn from(b: &'a [u8; N]) -> Self {
        Self::Buffer(b)
    }
}
/// Rectangle in encoded source pixels, with a top-left origin.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Rect {
    /// x in source pixels.
    pub x: u32,
    /// y in source pixels.
    pub y: u32,
    /// width in source pixels.
    pub width: u32,
    /// height in source pixels.
    pub height: u32,
}
impl Rect {
    /// Constructs a rectangle from its origin and dimensions.
    pub fn new(x: u32, y: u32, width: u32, height: u32) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }
}

/// Intersection over union of two nonempty boxes in edge coordinates.
pub(crate) fn iou([l, t, r, b]: [f32; 4], [ll, tt, rr, bb]: [f32; 4]) -> f32 {
    let overlap = (r.min(rr) - l.max(ll)).max(0.) * (b.min(bb) - t.max(tt)).max(0.);
    overlap / ((r - l) * (b - t) + (rr - ll) * (bb - tt) - overlap)
}

#[cfg(feature = "local-pose")]
pub(crate) fn checked_crop(
    op: &'static str,
    crop: &Rect,
    (w, h): (u32, u32),
) -> Result<(), crate::ModelError> {
    if crop.width == 0
        || crop.height == 0
        || crop.width > w
        || crop.height > h
        || crop.x > w - crop.width
        || crop.y > h - crop.height
    {
        return Err(super::diagnostic::invalid(
            op,
            "crop must fit inside the original raster",
        ));
    }
    Ok(())
}

#[cfg(any(feature = "local-face-detection", feature = "local-pose"))]
/// Fit a display aspect into two positive bounds, rounding to the nearest pixel.
pub(crate) fn contained(aspect: f64, w: u32, h: u32) -> (u32, u32) {
    let width = (f64::from(h) * aspect).round().clamp(1., f64::from(w));
    let height = (f64::from(w) / aspect).round().clamp(1., f64::from(h));
    (width as u32, height as u32)
}

#[cfg(feature = "local-face-detection")]
/// Resample in premultiplied alpha so invisible RGB cannot bleed into visible edges.
pub(crate) fn resize(src: RgbaImage, w: u32, h: u32) -> ImageResult<RgbaImage> {
    resize_with_filter(src, w, h, imageops::FilterType::CatmullRom)
}

#[cfg(any(feature = "local-pose", feature = "local-face-detection"))]
pub(crate) fn resize_with_filter(
    src: RgbaImage,
    w: u32,
    h: u32,
    filter: imageops::FilterType,
) -> ImageResult<RgbaImage> {
    if src.dimensions() == (w, h) {
        return Ok(src);
    }
    codec::buffer_limit(w, h, 4)?;
    codec::buffer_limit(src.width(), h, 16)?;
    if src.pixels().all(|p| p[3] == 255) {
        return Ok(imageops::resize(&src, w, h, filter));
    }
    codec::buffer_limit(src.width(), src.height(), 16)?;
    codec::buffer_limit(w, h, 16)?;
    let premultiplied = image::Rgba32FImage::from_fn(src.width(), src.height(), |x, y| {
        let p = src.get_pixel(x, y);
        let a = f32::from(p[3]) / 255.;
        Rgba([
            f32::from(p[0]) / 255. * a,
            f32::from(p[1]) / 255. * a,
            f32::from(p[2]) / 255. * a,
            a,
        ])
    });
    let scaled = imageops::resize(&premultiplied, w, h, filter);
    Ok(RgbaImage::from_fn(w, h, |x, y| {
        let p = scaled.get_pixel(x, y);
        let a = (p[3] * 255.).round() as u8;
        if a == 0 {
            return Rgba([0; 4]);
        }
        let channel = |n: f32| (n / p[3] * 255.).round() as u8;
        Rgba([channel(p[0]), channel(p[1]), channel(p[2]), a])
    }))
}
