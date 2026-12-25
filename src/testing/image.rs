//! Recovery and polling for scripted image jobs.
use super::{
    ModelMock, ModelMockBuilder, Reply,
    engine::{Key, mismatch},
};
use crate::{
    JobOperation, JobReceipt, JobStatus, ModelError, Provider, Submission,
    images::{ImageOptions, ImageRequest, ImageResponse},
    registry::ProviderRegistry,
};
use std::time::Duration;

const SUBMIT: &str = "image.submit";
const POLL: &str = "image.poll";
fn binding(url: &str) -> Result<(Provider, &str), ModelError> {
    let (scheme, model) = url
        .split_once(":///")
        .ok_or_else(|| mismatch("expected a bare model URL"))?;
    if scheme.is_empty()
        || !scheme
            .bytes()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'-')
        || model.contains(['?', '#', '\\'])
        || model.contains(char::is_whitespace)
        || model.split('/').any(|part| matches!(part, "" | "." | ".."))
    {
        return Err(mismatch("invalid bare mock model URL"));
    }
    Ok((
        crate::provider::builtin(scheme).unwrap_or_else(|| Provider::External(scheme.to_owned())),
        model,
    ))
}

/// Image generation expectations bound to a model.
pub struct ImageScript {
    builder: ModelMockBuilder,
    url: String,
}
/// Submission and subsequent polls form one ordered branch.
pub struct JobScript {
    script: ImageScript,
    id: String,
    submit: Reply<ImageRequest, ()>,
    polls: Vec<Reply<JobReceipt, JobStatus<ImageResponse>>>,
}
impl ModelMockBuilder {
    /// Selects a scripted image model. Invalid bare URLs fail at build.
    pub fn image(mut self, url: &str) -> ImageScript {
        if let Err(error) = binding(url) {
            self.errors.push(error.to_string());
        }
        ImageScript {
            builder: self,
            url: url.into(),
        }
    }
}
impl ImageScript {
    /// Expect one queued submission. No polls are inferred.
    pub fn job(self, id: &str) -> JobScript {
        JobScript {
            script: self,
            id: id.into(),
            submit: Reply::ok(()),
            polls: Vec::new(),
        }
    }
    /// Expect one observation of a saved job without a new submission.
    pub fn poll(
        mut self,
        id: &str,
        reply: impl Into<Reply<JobReceipt, JobStatus<ImageResponse>>>,
    ) -> ModelMockBuilder {
        if id.trim().is_empty() {
            self.builder.errors.push("empty job ID".into());
        }
        let r = reply.into();
        self.builder.push(
            Key::new(self.url, POLL).job(id),
            r.description,
            r.checks,
            r.result,
            r.delay,
            r.cancelled,
        );
        self.builder
    }
}
impl JobScript {
    /// Checks the borrowed generation request.
    pub fn matching(
        mut self,
        label: &str,
        check: impl Fn(&ImageRequest) -> bool + Send + Sync + 'static,
    ) -> Self {
        self.submit = self.submit.matching(label, check);
        self
    }
    /// Delay acknowledgement of the submission.
    pub fn after(mut self, delay: Duration) -> Self {
        self.submit = self.submit.after(delay);
        self
    }
    /// Append one status or read error, leaving the receipt reusable.
    pub fn poll(mut self, reply: impl Into<Reply<JobReceipt, JobStatus<ImageResponse>>>) -> Self {
        self.polls.push(reply.into());
        self
    }
    /// Expect a final successful observation.
    pub fn succeeds(mut self, mut output: ImageResponse) -> ModelMockBuilder {
        if let Ok((provider, model)) = binding(&self.script.url) {
            output.provider.get_or_insert(provider);
            output.provider_model.get_or_insert_with(|| model.into());
            output
                .provider_request_id
                .get_or_insert_with(|| self.id.clone());
        }
        self.polls.push(Reply::ok(JobStatus::Succeeded(output)));
        self.finish()
    }
    /// Finish the ordered job without adding implicit observations.
    pub fn finish(self) -> ModelMockBuilder {
        let Self {
            script: ImageScript { mut builder, url },
            id,
            submit: r,
            polls,
        } = self;
        if id.trim().is_empty() {
            builder.errors.push("empty job ID".into());
        }
        builder.chain(move |mut b| {
            b.push(
                Key::new(&url, SUBMIT),
                r.description,
                r.checks,
                r.result.map(|_| id.clone()),
                r.delay,
                r.cancelled,
            );
            for poll in polls {
                b = b.image(&url).poll(&id, poll);
            }
            b
        })
    }
}
/// Scripted client holding a model binding and a shared scenario handle.
pub struct ImageClient {
    mock: ModelMock,
    target: String,
}
impl ModelMock {
    /// Rebuilding a registry retains execution progress.
    pub fn registry(&self) -> Result<ProviderRegistry, ModelError> {
        Ok(ProviderRegistry { mock: self.clone() })
    }
    pub(crate) fn image_client(
        &self,
        url: &str,
        options: ImageOptions,
    ) -> Result<ImageClient, ModelError> {
        binding(url)?;
        if options.provider_config.is_some() {
            return Err(mismatch(
                "native configuration is unavailable in the image pilot",
            ));
        }
        Ok(ImageClient {
            mock: self.clone(),
            target: url.into(),
        })
    }
    async fn observe<R: 'static, T: Send + 'static>(
        &self,
        key: Key,
        request: &R,
    ) -> Result<T, ModelError> {
        let mut claim = self.claim::<Vec<super::external::Predicate<R>>, T>(&key, |checks| {
            checks.iter().all(|check| check(request))
        })?;
        claim.wait().await;
        claim.complete()?;
        claim.take()
    }
}
impl ImageClient {
    /// Validate and submit once. The returned receipt belongs to the caller.
    pub async fn submit(
        &self,
        request: &ImageRequest,
    ) -> Result<Submission<ImageResponse>, ModelError> {
        request.validate_settings()?;
        for reference in request.references() {
            reference.validate_reference()?;
        }
        if let Some((image, mask)) = request.masked_edit() {
            image.validate_reference()?;
            mask.validate_reference()?;
        }
        let (provider, model) = binding(&self.target)?;
        let id = self
            .mock
            .observe(Key::new(&self.target, SUBMIT), request)
            .await?;
        let operation = JobOperation::Image {
            count: request.settings().count(),
            format: request.settings().format(),
        };
        Ok(Submission::Queued(JobReceipt::new(
            id,
            provider,
            model.into(),
            operation,
        )))
    }
    /// Observe a restored job. Reject mismatched bindings before consuming the poll.
    pub async fn poll(&self, receipt: &JobReceipt) -> Result<JobStatus<ImageResponse>, ModelError> {
        let (provider, model) = binding(&self.target)?;
        receipt.validate(
            provider,
            model,
            &JobOperation::Image {
                count: None,
                format: None,
            },
        )?;
        let JobOperation::Image { count, format } = receipt.operation else {
            return Err(mismatch("expected image receipt"));
        };
        if count == Some(0) || receipt.id.trim().is_empty() {
            return Err(mismatch("invalid image receipt"));
        }
        let status: JobStatus<ImageResponse> = self
            .mock
            .observe(Key::new(&self.target, POLL).job(&receipt.id), receipt)
            .await?;
        match status {
            JobStatus::Succeeded(output) => {
                Ok(JobStatus::Succeeded(output.checked_output(count, format)?))
            }
            other => Ok(other),
        }
    }
}
