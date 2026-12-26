use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::core::ModelError;

/// Options used when constructing an image client.
#[derive(Clone, Default)]
#[non_exhaustive]
pub struct ImageOptions {
    pub(crate) translator: Option<std::sync::Arc<crate::registry::translation::ImageMapping>>,
    /// Native settings; object-shaped defaults or request overrides.
    pub provider_config: Option<Value>,
}

impl std::fmt::Debug for ImageOptions {
    fn fmt(&self, fmt: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        fmt.debug_struct("ImageOptions")
            .field("translator", &self.translator.is_some())
            .field("provider_config", &self.provider_config)
            .finish()
    }
}

impl ImageOptions {
    /// Moves the native defaults and selected input mapping into a custom image backend.
    pub fn into_parts(
        self,
    ) -> (
        Option<Value>,
        Option<std::sync::Arc<crate::registry::translation::ImageMapping>>,
    ) {
        (self.provider_config, self.translator)
    }

    /// Builds a provider client for the given model URL.
    pub async fn create(self, model_url: &str) -> Result<ImageClient, ModelError> {
        crate::registry::ProviderRegistry::standalone_for(model_url)?
            .image_with(model_url, self)
            .await
    }
}

/// Borrowed inputs for image generation or planning before every reference is available.
#[derive(Clone, Copy, Debug)]
pub enum ImagePlan<'a> {
    /// All reference images are present. Translation may encode their inputs.
    Complete(&'a ImageRequest),
    /// Validate the prospective count and available controls without fabricating images.
    Pending {
        /// Request with the references available so far.
        request: &'a ImageRequest,
        /// Total number of references including pending inputs.
        reference_count: usize,
    },
}

impl<'a> ImagePlan<'a> {
    pub(crate) fn new(request: &'a ImageRequest, reference_count: usize) -> Self {
        if reference_count == request.references().len() {
            Self::Complete(request)
        } else {
            Self::Pending {
                request,
                reference_count,
            }
        }
    }

    /// Borrows available inputs and the total planned reference count.
    pub(crate) fn parts(&self) -> (&'a ImageRequest, usize) {
        match self {
            Self::Complete(request) => (request, request.references().len()),
            Self::Pending {
                request,
                reference_count,
            } => (request, *reference_count),
        }
    }

    /// Returns the complete request or rejects pending plans for complete-only mappings.
    pub fn complete(&self) -> Result<&'a ImageRequest, ModelError> {
        match self {
            Self::Complete(request) => Ok(request),
            Self::Pending { .. } => Err(ModelError::new(
                crate::ErrorKind::UnsupportedCapability,
                "translator requires all planned image references",
            )),
        }
    }
}

/// Image generation or editing request.
#[derive(Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ImageRequest {
    /// Generation or editing instructions.
    prompt: String,
    /// Reference images in prompt order. ModelCogs never downloads them.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    references: Vec<ImageData>,
    /// Source and equal-size binary mask for region-guided editing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    masked_edit: Option<MaskedEdit>,
    /// Portable output requirements for this call.
    #[serde(default, skip_serializing_if = "ImageSettings::is_empty")]
    settings: ImageSettings,
    /// Native settings; object-shaped defaults or request overrides.
    provider_config: Option<serde_json::Value>,
}

/// Portable output requirements. Omitted controls leave the model default in effect.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImageSettings {
    /// Requested output geometry.
    canvas: Option<Canvas>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    count: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    format: Option<ImageFormat>,
}

/// File encoding requested for each generated image.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
#[non_exhaustive]
pub enum ImageFormat {
    /// Portable Network Graphics.
    Png,
    /// JPEG image.
    Jpeg,
    /// WebP image.
    WebP,
}

impl ImageFormat {
    pub(crate) fn mime_type(self) -> &'static str {
        match self {
            Self::Png => "image/png",
            Self::Jpeg => "image/jpeg",
            Self::WebP => "image/webp",
        }
    }
}

/// The mask is a binary image the size of the source. White marks pixels to edit.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MaskedEdit {
    /// Source image.
    pub source: ImageData,
    /// Binary edit mask.
    pub mask: ImageData,
}

impl ImageSettings {
    /// Requests this many images in one generation. Zero is invalid.
    pub fn with_count(mut self, count: u32) -> Self {
        self.count = Some(count);
        self
    }
    /// Returns the explicitly requested number of images.
    pub fn count(&self) -> Option<u32> {
        self.count
    }
    /// Requests an output file encoding.
    pub fn with_format(mut self, format: ImageFormat) -> Self {
        self.format = Some(format);
        self
    }
    /// Returns the requested file encoding.
    pub fn format(&self) -> Option<ImageFormat> {
        self.format
    }
    /// Requests output geometry for the selected model to validate.
    pub fn with_canvas(mut self, canvas: Canvas) -> Self {
        self.canvas = Some(canvas);
        self
    }

    /// Borrows the requested canvas.
    pub fn canvas(&self) -> Option<&Canvas> {
        self.canvas.as_ref()
    }

    pub(crate) fn geometry(&self) -> Option<&Canvas> {
        self.canvas().filter(|canvas| canvas.has_geometry())
    }

    pub(crate) fn resolution(&self) -> Option<&ResolutionTier> {
        self.canvas().and_then(Canvas::resolution)
    }

    pub(crate) fn has_portable_controls(&self) -> bool {
        self.geometry().is_some()
            || self.resolution().is_some()
            || self.count.is_some()
            || self.format.is_some()
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.canvas.is_none() && self.count.is_none() && self.format.is_none()
    }
}

/// A named output resolution such as `2K` or `1080p`.
/// The bound model defines the pixel budget and validates the supported labels.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "String")]
pub struct ResolutionTier(String);

impl ResolutionTier {
    /// Creates a tier label. Empty labels, whitespace and non-label characters are invalid.
    pub fn new(label: impl Into<String>) -> Result<Self, ModelError> {
        Self::try_from(label.into())
    }

    /// Borrows the requested label without changing its spelling.
    pub fn as_str(&self) -> &str {
        &self.0
    }

    pub(crate) fn valid(label: &str) -> bool {
        !label.is_empty()
            && label
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
            && label.bytes().any(|b| b.is_ascii_alphanumeric())
    }

    /// Resolves only a declared tier, preserving the wire spelling. Case is immaterial.
    pub(crate) fn label<'a, S: AsRef<str>>(&self, labels: &'a [S]) -> Result<&'a str, ModelError> {
        let mut matches = labels
            .iter()
            .map(AsRef::as_ref)
            .filter(|label| label.eq_ignore_ascii_case(self.as_str()));
        let label = matches.next().ok_or_else(|| {
            ModelError::new(
                crate::ErrorKind::UnsupportedCapability,
                if labels.is_empty() {
                    "this model does not support resolution tiers".to_owned()
                } else {
                    format!(
                        "unsupported resolution tier {:?}; supported tiers: {}",
                        self.as_str(),
                        labels
                            .iter()
                            .map(AsRef::as_ref)
                            .collect::<Vec<_>>()
                            .join(", ")
                    )
                },
            )
        })?;
        if matches.next().is_some() {
            return Err(ModelError::new(
                crate::ErrorKind::Validation,
                "ambiguous resolution tier mapping",
            ));
        }
        Ok(label)
    }
}

impl TryFrom<String> for ResolutionTier {
    type Error = ModelError;

    fn try_from(label: String) -> Result<Self, Self::Error> {
        if !Self::valid(&label) {
            return Err(ModelError::new(
                crate::ErrorKind::Validation,
                "invalid resolution tier label",
            ));
        }
        Ok(Self(label))
    }
}

/// Requested output geometry. Exact dimensions are never rounded to a preset.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", content = "value", rename_all = "snake_case")]
#[non_exhaustive]
pub enum Canvas {
    /// A resolution tier without an aspect ratio.
    Tier(ResolutionTier),
    /// A provider-native image size selector.
    NativeSize {
        /// Exact selector expected by the image adapter.
        label: String,
    },
    /// Requested width-to-height ratio and optional model resolution.
    AspectRatio {
        /// Positive horizontal proportion.
        width: u32,
        /// Positive vertical proportion.
        height: u32,
        /// Optional model-defined resolution tier.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        tier: Option<ResolutionTier>,
    },
    /// Output dimensions in pixels. Both dimensions must be positive.
    Exact {
        /// Width in pixels.
        width: u32,
        /// Height in pixels.
        height: u32,
    },
}

impl Canvas {
    pub(crate) fn has_geometry(&self) -> bool {
        matches!(self, Self::Exact { .. } | Self::AspectRatio { .. })
    }

    pub(crate) fn resolution(&self) -> Option<&ResolutionTier> {
        match self {
            Self::Tier(tier) => Some(tier),
            Self::AspectRatio { tier, .. } => tier.as_ref(),
            _ => None,
        }
    }

    pub(crate) fn validate(&self) -> Result<(), ModelError> {
        match self {
            Self::Exact { width, height } | Self::AspectRatio { width, height, .. }
                if *width == 0 || *height == 0 =>
            {
                Err(ModelError::new(
                    crate::ErrorKind::Validation,
                    "canvas dimensions must be positive",
                ))
            }
            Self::NativeSize { label } if label.trim().is_empty() => Err(ModelError::new(
                crate::ErrorKind::Validation,
                "native image size must be nonblank",
            )),
            _ => Ok(()),
        }
    }

    /// Requests a width-to-height ratio. Equivalent fractions select the same provider setting.
    pub const fn aspect_ratio(width: u32, height: u32) -> Self {
        Self::AspectRatio {
            width,
            height,
            tier: None,
        }
    }

    /// Requests exact pixel dimensions, checked against the bound model before generation.
    pub const fn exact(width: u32, height: u32) -> Self {
        Self::Exact { width, height }
    }
}

/// Image returned by a provider.
#[derive(Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
#[non_exhaustive]
pub enum ImageData {
    /// Complete image encoding carried as bytes.
    Bytes {
        /// Parameter-free image MIME type.
        mime_type: String,
        /// Encoded file bytes.
        data: Vec<u8>,
    },
    /// A remote image location; ModelCogs does not download it.
    Url {
        /// Provider-reported image URL.
        url: String,
    },
    /// Complete encoded image data.
    Base64 {
        /// Image MIME type.
        mime_type: String,
        /// Base64-encoded bytes.
        data: String,
    },
}

impl ImageData {
    /// Borrows bytes or decodes inline Base64. A URL requires an explicit download.
    pub fn inline_bytes(&self) -> Result<(&str, std::borrow::Cow<'_, [u8]>), crate::ModelError> {
        use crate::core::media;
        match self {
            Self::Bytes { mime_type, data } => {
                media::inline_bytes(mime_type, std::borrow::Cow::Borrowed(data), "image/")
            }
            Self::Base64 { mime_type, data } => media::decode_inline(mime_type, data, "image/"),
            Self::Url { .. } => Err(media::hosted_inline_error()),
        }
    }

    /// Returns inline MIME and encoded length without allocating a string.
    pub(crate) fn base64_info(&self) -> Option<(&str, usize)> {
        match self {
            Self::Bytes { mime_type, data } => Some((mime_type, data.len().div_ceil(3) * 4)),
            Self::Base64 { mime_type, data } => Some((mime_type, data.len())),
            Self::Url { .. } => None,
        }
    }

    /// Encodes byte inputs only at the point the transport requires them.
    pub(crate) fn base64_data(&self) -> Option<std::borrow::Cow<'_, str>> {
        use base64::{Engine, engine::general_purpose::STANDARD};
        match self {
            Self::Bytes { data, .. } => Some(STANDARD.encode(data).into()),
            Self::Base64 { data, .. } => Some(data.as_str().into()),
            Self::Url { .. } => None,
        }
    }

    /// Checks reference syntax without fetching the image or exposing its URL or contents.
    pub(crate) fn validate_reference(&self) -> Result<(), ModelError> {
        use crate::core::media;
        match self {
            Self::Url { url } => media::url(url).map(drop),
            Self::Bytes { mime_type, data } => {
                media::inline_bytes(mime_type, std::borrow::Cow::Borrowed(data), "image/").map(drop)
            }
            Self::Base64 { mime_type, data } => media::validate_base64(mime_type, data, "image/"),
        }
    }

    /// Copies a previously validated reference into its HTTP request representation.
    pub(crate) fn reference_uri(&self) -> String {
        match self {
            Self::Url { url } => url.clone(),
            Self::Bytes { mime_type, data } => {
                use base64::{Engine, engine::general_purpose::STANDARD};
                format!("data:{mime_type};base64,{}", STANDARD.encode(data))
            }
            Self::Base64 { mime_type, data } => format!("data:{mime_type};base64,{data}"),
        }
    }
}

/// Image generation or editing response.
#[derive(Clone, Serialize, Deserialize, Default)]
#[non_exhaustive]
pub struct ImageResponse {
    /// Generated images in provider order.
    pub images: Vec<ImageData>,
    /// Native response evidence, potentially containing private data.
    pub raw_metadata: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) provider: Option<crate::Provider>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) provider_model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) usage: Option<crate::TokenUsage>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) provider_request_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) provider_cost: Option<crate::ProviderCost>,
}

use super::ImageClient;

impl ImageOptions {
    /// Sets `provider_config` for this value.
    pub fn with_provider_config(mut self, value: Value) -> Self {
        self.provider_config = Some(value);
        self
    }
}

impl ImageRequest {
    /// Requests output geometry for this call.
    pub fn with_canvas(mut self, canvas: Canvas) -> Self {
        self.settings = self.settings.with_canvas(canvas);
        self
    }
    /// Requests the number of images in the result.
    pub fn with_count(mut self, count: u32) -> Self {
        self.settings = self.settings.with_count(count);
        self
    }
    /// Requests an output format.
    pub fn with_format(mut self, format: ImageFormat) -> Self {
        self.settings = self.settings.with_format(format);
        self
    }
    /// Appends an ordered reference image.
    pub fn with_reference(mut self, image: ImageData) -> Self {
        self.references.push(image);
        self
    }

    /// Validates the shared portable controls, including restored requests.
    pub(crate) fn validate_settings(&self) -> Result<(), ModelError> {
        use crate::ErrorKind::Validation;
        if self.settings.count() == Some(0) {
            return Err(ModelError::new(Validation, "image count must be positive"));
        }
        if let Some(canvas) = self.settings.canvas() {
            canvas.validate()?;
        }
        Ok(())
    }

    /// Replaces the source image and its same-size binary mask. White marks the edit region.
    pub fn with_masked_edit(mut self, edit: MaskedEdit) -> Self {
        self.masked_edit = Some(edit);
        self
    }

    /// Borrows the edit source and mask, in that order. References remain separate.
    pub fn masked_edit(&self) -> Option<(&ImageData, &ImageData)> {
        self.masked_edit
            .as_ref()
            .map(|edit| (&edit.source, &edit.mask))
    }
    /// Constructs required values; optional controls start unset.
    pub fn new(prompt: impl Into<String>) -> Self {
        Self {
            prompt: prompt.into(),
            references: Vec::new(),
            masked_edit: None,
            settings: ImageSettings::default(),
            provider_config: None,
        }
    }
    /// Borrows the generation or editing instructions.
    pub fn prompt(&self) -> &str {
        &self.prompt
    }

    /// Replaces all reference images, preserving their supplied order.
    pub fn with_references(mut self, references: impl Into<Vec<ImageData>>) -> Self {
        self.references = references.into();
        self
    }

    /// Borrows the reference images in prompt order.
    pub fn references(&self) -> &[ImageData] {
        &self.references
    }

    /// Replaces the portable output settings for this request.
    pub fn with_settings(mut self, settings: ImageSettings) -> Self {
        self.settings = settings;
        self
    }

    /// Borrows the portable output settings.
    pub fn settings(&self) -> &ImageSettings {
        &self.settings
    }

    /// Borrows the optional provider-specific size label.
    pub fn size(&self) -> Option<&str> {
        match self.settings.canvas() {
            Some(Canvas::NativeSize { label }) => Some(label),
            _ => None,
        }
    }

    /// Borrows this request's native configuration overrides.
    pub fn provider_config(&self) -> Option<&Value> {
        self.provider_config.as_ref()
    }

    /// Sets `provider_config` for this value.
    pub fn with_provider_config(mut self, value: serde_json::Value) -> Self {
        self.provider_config = Some(value);
        self
    }
}

impl ImageResponse {
    /// Borrows all results in provider order.
    pub fn images(&self) -> &[ImageData] {
        &self.images
    }

    /// Borrows the sole result and reports any unexpected output count.
    pub fn single_image(&self) -> Result<&ImageData, crate::ModelError> {
        match self.images.as_slice() {
            [value] => Ok(value),
            _ => Err(crate::ModelError::new(
                crate::ErrorKind::InvalidResponse,
                "expected exactly one image result",
            )),
        }
    }

    /// Verify the output count and any inline MIME types while HTTP adapters still own wire evidence.
    pub(crate) fn checked(self, settings: &ImageSettings) -> Result<Self, ModelError> {
        self.checked_output(settings.count(), settings.format())
    }

    /// Check the returned count while the transport can still retain the original response.
    pub(crate) fn check_count(expected: Option<u32>, actual: usize) -> Result<(), ModelError> {
        if let Some(count) = expected
            && actual != count as usize
        {
            return Err(ModelError::new(
                crate::ErrorKind::InvalidResponse,
                format!("requested {count} images, received {actual}"),
            ));
        }
        if actual == 0 {
            return Err(ModelError::new(
                crate::ErrorKind::InvalidResponse,
                "image result is empty",
            ));
        }
        Ok(())
    }

    /// Applies the same output constraints to immediate results and restored jobs.
    pub(crate) fn checked_output(
        self,
        count: Option<u32>,
        format: Option<ImageFormat>,
    ) -> Result<Self, ModelError> {
        let check = || {
            Self::check_count(count, self.images.len())?;
            for image in &self.images {
                image.validate_reference()?;
                if let Some(format) = format
                    && matches!(image,
                        ImageData::Base64 { mime_type, .. } | ImageData::Bytes { mime_type, .. }
                        if !mime_type.eq_ignore_ascii_case(format.mime_type()))
                {
                    return Err(ModelError::new(
                        crate::ErrorKind::InvalidResponse,
                        format!(
                            "inline image does not have the requested {} encoding",
                            format.mime_type()
                        ),
                    ));
                }
            }
            Ok(())
        };
        check().map_err(|error| {
            crate::core::media::output_error(
                error,
                &self,
                self.raw_metadata.as_ref(),
                "image generation",
            )
        })?;
        Ok(self)
    }

    /// Constructs required values; optional controls start unset.
    pub fn new(images: Vec<ImageData>) -> Self {
        Self {
            images,
            provider: None,
            provider_model: None,
            usage: None,
            provider_request_id: None,
            provider_cost: None,
            raw_metadata: None,
        }
    }
    /// Sets `raw_metadata` for this value.
    pub fn with_raw_metadata(mut self, value: serde_json::Value) -> Self {
        self.raw_metadata = Some(value);
        self
    }
}

crate::core::debug::private_debug!(ImageData, ImageRequest, ImageResponse);
