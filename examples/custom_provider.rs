//! Starts a custom embedding provider without credentials or a network service.

use modelcogs::{
    ErrorKind, ModelError, ModelUrl, Provider,
    embeddings::{
        EmbeddingBackend, EmbeddingClient, EmbeddingOptions, EmbeddingRequest, EmbeddingResponse,
    },
    registry::{ProviderFactory, ProviderRegistry},
};

struct TextStats;

impl EmbeddingBackend for TextStats {
    async fn embed(
        &self,
        request: &EmbeddingRequest,
        _headers: &http::HeaderMap,
    ) -> Result<EmbeddingResponse, ModelError> {
        if request.task_type().is_some()
            || request.title().is_some()
            || request.instructions().is_some()
            || request.truncate().is_some()
            || request.provider_config().is_some()
            || request
                .output_dimensionality()
                .is_some_and(|count| count != 2)
        {
            return Err(ModelError::new(
                ErrorKind::UnsupportedCapability,
                "text stats accepts plain text and two output dimensions",
            ));
        }
        let vectors = request
            .input()
            .iter()
            .map(|text| {
                vec![
                    text.split_whitespace().count() as f32,
                    text.chars().count() as f32,
                ]
            })
            .collect();
        Ok(EmbeddingResponse::new(provider(), vectors))
    }
}

impl ProviderFactory<EmbeddingOptions> for TextStats {
    type Client = EmbeddingClient;

    async fn create(
        &self,
        url: &ModelUrl,
        options: EmbeddingOptions,
    ) -> Result<Self::Client, ModelError> {
        if url.model() != "words-and-chars"
            || url.api_key().is_some()
            || url.base_url().is_some()
            || options.fastembed().is_some()
            || options.provider_config().is_some()
            || options.translator().is_some()
        {
            return Err(ModelError::new(
                ErrorKind::UnsupportedCapability,
                "unsupported text stats model or construction options",
            ));
        }
        Ok(EmbeddingClient::from_backend(TextStats))
    }
}

fn provider() -> Provider {
    Provider::External("stats".to_owned())
}

#[tokio::main]
async fn main() -> Result<(), ModelError> {
    let registry = ProviderRegistry::new().with_embeddings_factory(provider(), TextStats)?;
    let client = registry.embeddings("stats:///words-and-chars").await?;
    let request = EmbeddingRequest::batch(["last train", "rain"]);
    let result = client.embed(&request).await?;
    println!("{:?}", result.embeddings);
    Ok(())
}
