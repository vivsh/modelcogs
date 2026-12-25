//! The pilot registry resolves only scripted backends and never contacts a provider.
use crate::{
    ModelError,
    images::{ImageClient, ImageOptions},
    testing::ModelMock,
};
/// A registry tied to one model mock's progress.
pub struct ProviderRegistry {
    pub(crate) mock: ModelMock,
}
impl ProviderRegistry {
    /// Binds an image client to a bare model URL, without network access.
    pub async fn image(&self, url: &str, options: ImageOptions) -> Result<ImageClient, ModelError> {
        self.mock.image_client(url, options)
    }
}
