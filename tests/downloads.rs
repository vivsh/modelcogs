#![cfg(feature = "downloads")]

use modelcogs::{
    ErrorKind,
    downloads::{self, Package},
};

/// Retrieves a real YuNet release, reuses it, and rejects modified model bytes.
#[tokio::test]
#[ignore = "requires HTTPS access to the pinned model"]
async fn downloads_yunet() {
    check_model(Package::YuNet, "yunet.onnx").await;
}

/// Retrieves the pinned anime model through Hugging Face's asset redirect.
#[tokio::test]
#[ignore = "requires HTTPS access to the pinned model"]
async fn downloads_anime_face() {
    check_model(Package::AnimeFace, "anime-face.onnx").await;
}

/// Checks the real head-pose download, reuse, and corruption diagnostics.
#[tokio::test]
#[ignore = "requires HTTPS access to the pinned model"]
async fn downloads_sixdrepnet() {
    check_model(Package::SixDRepNet, "sixdrepnet.onnx").await;
}

/// Checks the real body-pose download, reuse, and corruption diagnostics.
#[tokio::test]
#[ignore = "requires HTTPS access to the pinned model"]
async fn downloads_yolox_pose() {
    check_model(Package::YoloxPose, "yolox-pose.onnx").await;
}

/// Downloads a package twice, then verifies that a damaged file is preserved with a useful error.
async fn check_model(package: Package, filename: &str) {
    let root = tempfile::tempdir().unwrap();
    let directory = downloads::install(package, root.path()).await.unwrap();
    let file = directory.join(filename);
    assert!(file.is_file());
    assert_eq!(
        downloads::install(package, root.path()).await.unwrap(),
        directory
    );
    std::fs::write(&file, b"damaged").unwrap();
    let error = downloads::install(package, root.path()).await.unwrap_err();
    assert_eq!(error.kind(), ErrorKind::InvalidResponse);
    assert!(error.to_string().contains(filename));
    assert_eq!(std::fs::read(file).unwrap(), b"damaged");
}

/// Verifies the repository release, local reuse, and checksum rejection.
#[tokio::test]
#[ignore = "requires HTTPS access to the pinned model"]
async fn downloads_yolox_nano() {
    check_model(Package::YoloxNano, "yolox-nano.onnx").await;
}

/// Verifies the historical ONNX release through GitHub's asset redirect.
#[tokio::test]
#[ignore = "requires HTTPS access to the pinned model"]
async fn downloads_nanodet_plus_m_320() {
    check_model(Package::NanoDetPlusM320, "nanodet-plus-m-320.onnx").await;
}
