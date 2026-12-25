use modelcogs::{ModelError, Submission, images::ImageRequest, testing::ModelMock};

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), ModelError> {
    let url = "fal:///studio/illustration";
    let mock = ModelMock::builder()
        .image(url)
        .job("001")
        .finish()
        .build()?;
    let client = mock.registry()?.image(url, Default::default()).await?;
    let submission = client.submit(&ImageRequest::new("city".into())).await?;
    if let Submission::Queued(receipt) = submission {
        println!("Submitted {}", receipt.id);
    }
    mock.verify()
}
