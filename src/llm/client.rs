use super::api::*;
use super::{LlmStream, TokenCount, counting};
use std::{future::Future, pin::Pin};

/// Adapter contract with borrowing, Send futures.
pub trait LlmBackend: Send + Sync {
    /// The parsed model URL used to construct this client.
    fn model_url(&self) -> &ModelUrl;

    /// The options this client was constructed with.
    ///
    /// Options remain immutable; adapter transformations are operation-local.
    fn options(&self) -> &LlmOptions;

    /// Estimates the full request locally, including adapter instructions and tools.
    /// This padded estimate supports monitoring, not strict context admission.
    /// Media or unsupported request components return an error.
    ///
    /// ```no_run
    /// use modelcogs::{ModelError, llm::{LlmBackend, Message}};
    /// fn monitor(client: &impl LlmBackend, messages: &[Message]) -> Result<u64, ModelError> {
    ///     Ok(client.estimate_tokens(messages)?.input_tokens)
    /// }
    /// ```
    fn estimate_tokens(&self, _messages: &[Message]) -> Result<TokenCount, ModelError> {
        Err(counting::unsupported(
            self.provider(),
            "local token estimation",
        ))
    }

    /// Requests the provider's full input count without generation or fallback.
    /// Provider counts may differ from subsequent generation usage.
    fn count_tokens(
        &self,
        _messages: &[Message],
        _headers: &::http::HeaderMap,
    ) -> impl std::future::Future<Output = Result<TokenCount, ModelError>> + Send {
        async move {
            Err(counting::unsupported(
                self.provider(),
                "provider token counting",
            ))
        }
    }

    /// Whether count_tokens accepts caller-supplied HTTP headers.
    fn supports_count_tokens_headers(&self) -> bool {
        false
    }

    /// Estimates one user message on this model, excluding client instructions/options.
    /// Includes minimal-request framing; compare directly to a summary budget.
    /// Never subtract padded request estimates to measure standalone content.
    fn estimate_content_tokens(&self, _content: &str) -> Result<TokenCount, ModelError> {
        Err(counting::unsupported(
            self.provider(),
            "standalone token estimation",
        ))
    }

    /// Counts a minimal one-user-message request using this model and endpoint.
    /// Excludes client instructions/options but includes provider framing overhead.
    fn count_content_tokens(
        &self,
        _content: &str,
        _headers: &::http::HeaderMap,
    ) -> impl std::future::Future<Output = Result<TokenCount, ModelError>> + Send {
        async move {
            Err(counting::unsupported(
                self.provider(),
                "standalone provider counting",
            ))
        }
    }

    /// Whether count_content_tokens accepts caller-supplied HTTP headers.
    fn supports_count_content_tokens_headers(&self) -> bool {
        false
    }

    /// The provider backing this client instance.
    fn provider(&self) -> Provider {
        self.model_url().provider.clone()
    }

    /// Dispatches a validated request and rejects token-limited output before interpreting it.
    /// Generates once using fixed client options; token-limited output is an error.
    fn execute(
        &self,
        messages: &[Message],
        _headers: &::http::HeaderMap,
    ) -> impl std::future::Future<Output = Result<LlmResponse, ModelError>> + Send;

    /// Whether execute accepts caller-supplied HTTP headers.
    fn supports_execute_headers(&self) -> bool {
        false
    }

    /// Starts one generation with provisional progress and a final response.
    ///
    /// Messages are borrowed only during startup; the returned stream may borrow
    /// this backend. Unsupported backends fail without falling back to execute.
    fn stream<'a>(
        &'a self,
        _messages: &[Message],
        _headers: &::http::HeaderMap,
    ) -> impl Future<Output = Result<LlmStream<'a>, ModelError>> + Send {
        async move {
            Err(ModelError::unsupported(
                self.provider(),
                "LLM response streaming",
            ))
        }
    }

    /// Whether stream accepts caller-supplied HTTP headers.
    fn supports_stream_headers(&self) -> bool {
        false
    }
}

type ErasedFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;
trait ErasedLlmBackend: Send + Sync {
    fn model_url(&self) -> &ModelUrl;
    fn options(&self) -> &LlmOptions;
    fn provider(&self) -> Provider;
    fn estimate_tokens(&self, messages: &[Message]) -> Result<TokenCount, ModelError>;
    fn estimate_content_tokens(&self, content: &str) -> Result<TokenCount, ModelError>;
    fn count_tokens<'a>(
        &'a self,
        messages: &'a [Message],
        headers: Option<&'a ::http::HeaderMap>,
    ) -> ErasedFuture<'a, Result<TokenCount, ModelError>>;
    fn count_content_tokens<'a>(
        &'a self,
        content: &'a str,
        headers: Option<&'a ::http::HeaderMap>,
    ) -> ErasedFuture<'a, Result<TokenCount, ModelError>>;
    fn execute<'a>(
        &'a self,
        messages: &'a [Message],
        headers: Option<&'a ::http::HeaderMap>,
    ) -> ErasedFuture<'a, Result<LlmResponse, ModelError>>;
    fn stream<'a, 'm>(
        &'a self,
        messages: &'m [Message],
        headers: Option<&'m ::http::HeaderMap>,
    ) -> ErasedFuture<'m, Result<LlmStream<'a>, ModelError>>
    where
        'a: 'm;
}
impl<B: LlmBackend> ErasedLlmBackend for B {
    fn model_url(&self) -> &ModelUrl {
        LlmBackend::model_url(self)
    }
    fn options(&self) -> &LlmOptions {
        LlmBackend::options(self)
    }
    fn provider(&self) -> Provider {
        LlmBackend::provider(self)
    }
    fn estimate_tokens(&self, messages: &[Message]) -> Result<TokenCount, ModelError> {
        LlmBackend::estimate_tokens(self, messages)
    }
    fn estimate_content_tokens(&self, content: &str) -> Result<TokenCount, ModelError> {
        LlmBackend::estimate_content_tokens(self, content)
    }
    fn count_tokens<'a>(
        &'a self,
        messages: &'a [Message],
        headers: Option<&'a ::http::HeaderMap>,
    ) -> ErasedFuture<'a, Result<TokenCount, ModelError>> {
        Box::pin(async move {
            let headers = crate::provider_call::backend_headers(headers, || {
                LlmBackend::supports_count_tokens_headers(self)
            })?;
            LlmBackend::count_tokens(self, messages, &headers).await
        })
    }
    fn count_content_tokens<'a>(
        &'a self,
        content: &'a str,
        headers: Option<&'a ::http::HeaderMap>,
    ) -> ErasedFuture<'a, Result<TokenCount, ModelError>> {
        Box::pin(async move {
            let headers = crate::provider_call::backend_headers(headers, || {
                LlmBackend::supports_count_content_tokens_headers(self)
            })?;
            LlmBackend::count_content_tokens(self, content, &headers).await
        })
    }
    fn execute<'a>(
        &'a self,
        messages: &'a [Message],
        headers: Option<&'a ::http::HeaderMap>,
    ) -> ErasedFuture<'a, Result<LlmResponse, ModelError>> {
        Box::pin(async move {
            let headers = crate::provider_call::backend_headers(headers, || {
                LlmBackend::supports_execute_headers(self)
            })?;
            LlmBackend::execute(self, messages, &headers).await
        })
    }
    fn stream<'a, 'm>(
        &'a self,
        messages: &'m [Message],
        headers: Option<&'m ::http::HeaderMap>,
    ) -> ErasedFuture<'m, Result<LlmStream<'a>, ModelError>>
    where
        'a: 'm,
    {
        Box::pin(async move {
            let headers = crate::provider_call::backend_headers(headers, || {
                LlmBackend::supports_stream_headers(self)
            })?;
            LlmBackend::stream(self, messages, &headers).await
        })
    }
}
/// Owned model-bound capability handle; share explicitly using `Arc`.
pub struct LlmClient {
    inner: Box<dyn ErasedLlmBackend>,
}
impl LlmClient {
    /// Prepares a one-use call. Invalid, duplicate and transport-managed headers are rejected.
    pub fn with_provider_header(
        &self,
        name: &str,
        value: impl AsRef<[u8]>,
    ) -> Result<crate::ProviderCall<'_, Self>, ModelError> {
        crate::ProviderCall::new(self).with_provider_header(name, value)
    }

    /// Wraps a prepared backend without I/O.
    pub fn from_backend<B: LlmBackend + 'static>(backend: B) -> Self {
        Self {
            inner: Box::new(backend),
        }
    }
    /// Forwards `model_url` to the owned backend.
    pub fn model_url(&self) -> &ModelUrl {
        self.inner.model_url()
    }
    /// Forwards `options` to the owned backend.
    pub fn options(&self) -> &LlmOptions {
        self.inner.options()
    }
    /// Forwards `provider` to the owned backend.
    pub fn provider(&self) -> Provider {
        self.inner.provider()
    }
    /// Forwards `estimate_tokens` to the owned backend.
    pub fn estimate_tokens(&self, messages: &[Message]) -> Result<TokenCount, ModelError> {
        self.inner.estimate_tokens(messages)
    }
    /// Forwards `estimate_content_tokens` to the owned backend.
    pub fn estimate_content_tokens(&self, content: &str) -> Result<TokenCount, ModelError> {
        self.inner.estimate_content_tokens(content)
    }
    /// Forwards `count_tokens` to the owned backend.
    pub async fn count_tokens(&self, messages: &[Message]) -> Result<TokenCount, ModelError> {
        self.inner.count_tokens(messages, None).await
    }
    /// Forwards `count_content_tokens` to the owned backend.
    pub async fn count_content_tokens(&self, content: &str) -> Result<TokenCount, ModelError> {
        self.inner.count_content_tokens(content, None).await
    }
    /// Forwards `execute` to the owned backend.
    pub async fn execute(&self, messages: &[Message]) -> Result<LlmResponse, ModelError> {
        self.inner.execute(messages, None).await
    }
    /// Starts a pull-driven generation with text/tool fragments and terminal output.
    ///
    /// Startup errors return here; later failures are stream items. Messages
    /// need not outlive startup. Dropping the stream stops local consumption.
    pub async fn stream<'a>(&'a self, messages: &[Message]) -> Result<LlmStream<'a>, ModelError> {
        self.inner.stream(messages, None).await
    }
}
impl<'a> crate::ProviderCall<'a, LlmClient> {
    /// Consumes this handle and applies its headers only to the selected `count_tokens` request.
    pub async fn count_tokens(self, messages: &[Message]) -> Result<TokenCount, ModelError> {
        self.client
            .inner
            .count_tokens(messages, Some(&self.headers))
            .await
            .map_err(|error| crate::provider_call::sanitize(error, &self.headers))
    }
    /// Consumes this handle and applies its headers only to the selected `count_content_tokens` request.
    pub async fn count_content_tokens(self, content: &str) -> Result<TokenCount, ModelError> {
        self.client
            .inner
            .count_content_tokens(content, Some(&self.headers))
            .await
            .map_err(|error| crate::provider_call::sanitize(error, &self.headers))
    }
    /// Consumes this handle and applies its headers only to the selected `execute` request.
    pub async fn execute(self, messages: &[Message]) -> Result<LlmResponse, ModelError> {
        self.client
            .inner
            .execute(messages, Some(&self.headers))
            .await
            .map_err(|error| crate::provider_call::sanitize(error, &self.headers))
    }
    /// Consumes this handle and applies its headers only to the selected `stream` request.
    pub async fn stream(self, messages: &[Message]) -> Result<LlmStream<'a>, ModelError> {
        let stream = self
            .client
            .inner
            .stream(messages, Some(&self.headers))
            .await
            .map_err(|error| crate::provider_call::sanitize(error, &self.headers))?;
        use futures_util::TryStreamExt;
        Ok(Box::pin(stream.map_err(move |error| {
            crate::provider_call::sanitize(error, &self.headers)
        })))
    }
}
impl LlmBackend for LlmClient {
    fn supports_count_tokens_headers(&self) -> bool {
        true
    }

    async fn count_tokens(
        &self,
        messages: &[Message],
        headers: &::http::HeaderMap,
    ) -> Result<TokenCount, ModelError> {
        if headers.is_empty() {
            LlmClient::count_tokens(self, messages).await
        } else {
            crate::ProviderCall::from_headers(self, headers)?
                .count_tokens(messages)
                .await
        }
    }
    fn supports_count_content_tokens_headers(&self) -> bool {
        true
    }

    async fn count_content_tokens(
        &self,
        content: &str,
        headers: &::http::HeaderMap,
    ) -> Result<TokenCount, ModelError> {
        if headers.is_empty() {
            LlmClient::count_content_tokens(self, content).await
        } else {
            crate::ProviderCall::from_headers(self, headers)?
                .count_content_tokens(content)
                .await
        }
    }
    fn supports_execute_headers(&self) -> bool {
        true
    }

    async fn execute(
        &self,
        messages: &[Message],
        headers: &::http::HeaderMap,
    ) -> Result<LlmResponse, ModelError> {
        if headers.is_empty() {
            LlmClient::execute(self, messages).await
        } else {
            crate::ProviderCall::from_headers(self, headers)?
                .execute(messages)
                .await
        }
    }
    fn supports_stream_headers(&self) -> bool {
        true
    }

    async fn stream<'a>(
        &'a self,
        messages: &[Message],
        headers: &::http::HeaderMap,
    ) -> Result<LlmStream<'a>, ModelError> {
        if headers.is_empty() {
            LlmClient::stream(self, messages).await
        } else {
            crate::ProviderCall::from_headers(self, headers)?
                .stream(messages)
                .await
        }
    }

    fn model_url(&self) -> &ModelUrl {
        LlmClient::model_url(self)
    }
    fn options(&self) -> &LlmOptions {
        LlmClient::options(self)
    }
    fn provider(&self) -> Provider {
        LlmClient::provider(self)
    }
    fn estimate_tokens(&self, messages: &[Message]) -> Result<TokenCount, ModelError> {
        LlmClient::estimate_tokens(self, messages)
    }
    fn estimate_content_tokens(&self, content: &str) -> Result<TokenCount, ModelError> {
        LlmClient::estimate_content_tokens(self, content)
    }
}
