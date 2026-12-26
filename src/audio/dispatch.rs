//! Shared dispatch for audio clients with a typed submission and a single status check.

/// Generate the private dispatch boundary and typed forwarding methods in the client's module.
/// The capability supplies its backend contract, concrete handle and synchronous validator.
macro_rules! audio_job_client {
    (
        client: $client:ident, backend: $backend:ident, erased: $erased:ident,
        request: $request:ty, submitted: $submitted:ty, output: $output:ty,
        operation: $operation:expr,
        $(check: $check:path, check_poll: $check_poll:path,)?
        #[doc = $validate_doc:literal]
        validate: $validate:path $(,)?
    ) => {
        type ErasedFuture<'a, T> =
            ::std::pin::Pin<Box<dyn ::std::future::Future<Output = T> + Send + 'a>>;

        trait $erased: Send + Sync {
            fn validate(&self, request: &$request) -> Result<(), $crate::ModelError>;
            fn supports_webhook_url(&self) -> bool;
            fn submit<'a>(
                &'a self,
                request: &'a $request,
                headers: Option<&'a ::http::HeaderMap>,
            ) -> ErasedFuture<'a, Result<$submitted, $crate::ModelError>>;
            fn poll<'a>(
                &'a self,
                receipt: &'a $crate::JobReceipt,
                headers: Option<&'a ::http::HeaderMap>,
            ) -> ErasedFuture<'a, Result<$crate::JobStatus<$output>, $crate::ModelError>>;
        }

        impl<B: $backend> $erased for B {
            fn validate(&self, request: &$request) -> Result<(), $crate::ModelError> {
                $validate(self, request)
            }

            fn supports_webhook_url(&self) -> bool {
                $backend::supports_webhook_url(self)
            }

            /// Validate before constructing either future. A backend hook can do work immediately.
            fn submit<'a>(
                &'a self,
                request: &'a $request,
                headers: Option<&'a ::http::HeaderMap>,
            ) -> ErasedFuture<'a, Result<$submitted, $crate::ModelError>> {
                if let Err(error) = $erased::validate(self, request) {
                    return Box::pin(async move { Err(error) });
                }
                Box::pin(async move {
                    let headers = $crate::provider_call::backend_headers(headers, || $backend::supports_submit_headers(self))?;
                    let result = $backend::submit(self, request, &headers).await?;
                    if let $crate::Submission::Queued(receipt) = &result {
                        receipt.check(&$operation).map_err($crate::jobs::submit_error)?;
                    }
                    $($check(request, &result)?;)?
                    Ok(result)
                })
            }

            fn poll<'a>(
                &'a self,
                receipt: &'a $crate::JobReceipt,
                headers: Option<&'a ::http::HeaderMap>,
            ) -> ErasedFuture<'a, Result<$crate::JobStatus<$output>, $crate::ModelError>> {
                Box::pin(async move {
                    receipt.check(&$operation)?;
                    let headers = $crate::provider_call::backend_headers(headers, || $backend::supports_poll_headers(self))?;
                    let result = $backend::poll(self, receipt, &headers).await?;
                    $($check_poll(receipt, &result)?;)?
                    Ok(result)
                })
            }
        }

        impl $client {
            #[doc = $validate_doc]
            pub fn validate(&self, request: &$request) -> Result<(), $crate::ModelError> {
                self.inner.validate(request)
            }

            /// Prepares a one-use call. Invalid, duplicate and transport-managed headers are rejected.
            pub fn with_provider_header(
                &self,
                name: &str,
                value: impl AsRef<[u8]>,
            ) -> Result<$crate::ProviderCall<'_, Self>, $crate::ModelError> {
                $crate::ProviderCall::new(self).with_provider_header(name, value)
            }

            /// Wraps a prepared backend without I/O.
            pub fn from_backend<B: $backend + 'static>(backend: B) -> Self {
                Self {
                    inner: Box::new(backend),
                }
            }

            /// Submits once. Returns the typed output or acknowledged receipt according to provider delivery.
            pub async fn submit(
                &self,
                request: &$request,
            ) -> Result<$submitted, $crate::ModelError> {
                self.inner.submit(request, None).await
            }

            /// Checks the receipt once. A failed check leaves the receipt available for another attempt.
            pub async fn poll(
                &self,
                receipt: &$crate::JobReceipt,
            ) -> Result<$crate::JobStatus<$output>, $crate::ModelError> {
                self.inner.poll(receipt, None).await
            }
        }

        impl<'a> $crate::ProviderCall<'a, $client> {
            /// Consumes this handle and applies its headers only to the selected `submit` request.
            pub async fn submit(
                self,
                request: &$request,
            ) -> Result<$submitted, $crate::ModelError> {
                self.client
                    .inner
                    .submit(request, Some(&self.headers))
                    .await
                    .map_err(|error| $crate::provider_call::sanitize(error, &self.headers))
            }

            /// Consumes this handle and applies its headers only to the selected `poll` request.
            pub async fn poll(
                self,
                receipt: &$crate::JobReceipt,
            ) -> Result<$crate::JobStatus<$output>, $crate::ModelError> {
                self.client
                    .inner
                    .poll(receipt, Some(&self.headers))
                    .await
                    .map_err(|error| $crate::provider_call::sanitize(error, &self.headers))
                    .map(|result| $crate::provider_call::status(result, &self.headers))
            }
        }

        impl $backend for $client {
            fn validate(&self, request: &$request) -> Result<(), $crate::ModelError> {
                $client::validate(self, request)
            }

            fn supports_webhook_url(&self) -> bool {
                self.inner.supports_webhook_url()
            }

            fn supports_submit_headers(&self) -> bool { true }

            async fn submit(
                &self,
                request: &$request,
                headers: &::http::HeaderMap,
            ) -> Result<$submitted, $crate::ModelError> {
                if headers.is_empty() {
                $client::submit(self, request).await

                } else {
                $crate::ProviderCall::from_headers(self, headers)?
                    .submit(request)
                    .await

                }
            }

            fn supports_poll_headers(&self) -> bool { true }

            async fn poll(
                &self,
                receipt: &$crate::JobReceipt,
                headers: &::http::HeaderMap,
            ) -> Result<$crate::JobStatus<$output>, $crate::ModelError> {
                if headers.is_empty() {
                $client::poll(self, receipt).await

                } else {
                $crate::ProviderCall::from_headers(self, headers)?
                    .poll(receipt)
                    .await

                }
            }




        }
    };
}

pub(super) use audio_job_client;
