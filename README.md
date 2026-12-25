# ModelCogs

An unpublished Rust 2024 pilot for portable image requests, saved job receipts, scripted image generation and local face detection. This build has no live provider transport, model catalogue or downloader.

Run `cargo run --features testing --example receipt` to submit a [scripted image job](examples/receipt.rs). A mock uses a bare model URL such as `fal:///studio/illustration`. Save the returned `JobReceipt` with Serde. A fresh script can use `.image(url).poll(id, status)` to resume without a new submission. The pilot checks provider, model, operation and expected image count. Provider-specific account and URL authorization belong to the future transports.

## Testing

Enable `testing` for `testing::ModelMock`. Each built plan owns one progress record shared by its clones. A strict sequence can contain unordered groups of ordered branches. Verification fails on unmatched calls, unfinished steps or unexpected cancellation. Call history includes at most 32 unexpected calls in addition to reserved steps. Use pure, repeatable predicates and non-sensitive diagnostic labels.

`ModelMockBuilder::external` registers an owned matcher and typed reply for an application operation. `run_external` checks a borrowed request and keeps the step reserved through asynchronous application. The outer result reports script errors. The inner result carries the application's typed failure. A scripted domain failure satisfies its step. An unexpected application failure also fails verification.

## Local inference

Enable `local-face-detection` to load a caller-provided YuNet or AnimeFace ONNX file with `vision::FaceDetector`. The client owns the session. Pass encoded image bytes or a path to `DetectFaces::new`. No weights are distributed. Callers must obtain authorized weights and verify their provenance.

Run `cargo test` for wire fixtures and `cargo test --all-features` for scripted calls and invalid model handling. The code is licensed under MIT or Apache-2.0.
