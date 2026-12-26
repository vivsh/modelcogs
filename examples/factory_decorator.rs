//! Decorates LLM construction for a single provider while other capabilities stay independent.
use modelcogs::llm::{LlmClient, LlmOptions};
use modelcogs::registry::{BuiltinProviderFactory, ProviderFactory, ProviderRegistry};
use modelcogs::{ModelError, ModelUrl, Provider};

/// Adds a diagnostic LLM name while preserving all other construction behavior.
pub struct NamedFactory<F> {
    inner: F,
}
impl<F> NamedFactory<F> {
    /// Takes ownership of the sole retained dependency.
    pub fn new(inner: F) -> Self {
        Self { inner }
    }
}
impl<F> ProviderFactory<LlmOptions> for NamedFactory<F>
where
    F: ProviderFactory<LlmOptions, Client = LlmClient>,
{
    type Client = LlmClient;
    async fn create(&self, url: &ModelUrl, options: LlmOptions) -> Result<LlmClient, ModelError> {
        self.inner.create(url, options.with_name("decorated")).await
    }
}

fn main() -> Result<(), ModelError> {
    let _registry = ProviderRegistry::with_builtin_transports()
        .with_llm_factory(Provider::Ollama, NamedFactory::new(BuiltinProviderFactory))?;
    Ok(())
}
