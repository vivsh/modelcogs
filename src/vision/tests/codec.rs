use super::*;
use image::ImageEncoder;

#[tokio::test]
async fn encoded_inputs_preserve_pixels_and_report_truncation_with_the_input_index() {
    let pixels = [250, 10, 20, 0, 4, 5, 6, 255];
    let mut bytes = Vec::new();
    image::codecs::png::PngEncoder::new(&mut bytes)
        .write_image(&pixels, 2, 1, image::ExtendedColorType::Rgba8)
        .unwrap();
    let result = decode("test", LocalStage::Validation, 1, (&bytes).into())
        .await
        .unwrap();
    assert_eq!(result.dimensions(), (2, 1));
    assert_eq!(result.as_raw(), &pixels);
    bytes.pop();
    let error = decode("test", LocalStage::Validation, 1, (&bytes).into())
        .await
        .unwrap_err();
    let evidence = error.vision().unwrap();
    assert_eq!(evidence.input_index, Some(1));
    assert_eq!(evidence.issue, LocalIssue::InvalidMedia);
}

#[test]
fn jpeg_thumbnail_end_marker_cannot_hide_a_truncated_primary_image() {
    let data = [0xff, 0xd8, 0xff, 0xe1, 0, 4, 0xff, 0xd9];
    assert!(check_jpeg(&mut Cursor::new(data)).is_err());
}

#[test]
fn oversize_rasters_fail_before_allocation() {
    assert!(buffer_limit(u32::MAX, u32::MAX, 4).is_err());
}
