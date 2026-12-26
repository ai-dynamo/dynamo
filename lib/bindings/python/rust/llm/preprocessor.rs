// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use std::time::Duration;

use dynamo_model_card::media_config::{
    MediaDecoder as RsMediaDecoder, MediaFetcher as RsMediaFetcher,
};

#[pyfunction]
pub(crate) fn _is_kimi_k3_prompt_hint(hint: &str) -> bool {
    dynamo_preprocessor::prompt::is_kimi_k3_prompt_hint(hint)
}

#[pyclass(from_py_object)]
#[derive(Clone)]
pub struct MediaDecoder {
    pub(crate) inner: RsMediaDecoder,
}

#[pymethods]
impl MediaDecoder {
    #[new]
    fn new() -> Self {
        Self {
            inner: RsMediaDecoder::default(),
        }
    }

    fn enable_image(&mut self, decoder_options: &Bound<'_, PyDict>) -> PyResult<()> {
        let decoder_options = pythonize::depythonize(decoder_options).map_err(|err| {
            PyErr::new::<PyException, _>(format!("Failed to parse image decoder config: {}", err))
        })?;
        self.inner.image = Some(decoder_options);
        Ok(())
    }

    #[cfg(feature = "media-ffmpeg")]
    fn enable_video(&mut self, decoder_options: &Bound<'_, PyDict>) -> PyResult<()> {
        let decoder_options = pythonize::depythonize(decoder_options).map_err(|err| {
            PyErr::new::<PyException, _>(format!("Failed to parse video decoder config: {}", err))
        })?;
        self.inner.video = Some(decoder_options);
        Ok(())
    }

    /// Apply the video stream's quarter-turn display rotation to frontend-decoded frames.
    /// Enable this for workers whose own loader autorotates the video.
    #[getter]
    fn apply_video_rotation(&self) -> bool {
        self.inner.apply_video_rotation
    }

    #[setter]
    fn set_apply_video_rotation(&mut self, enabled: bool) {
        self.inner.apply_video_rotation = enabled;
    }

    /// Rotate images by their EXIF orientation tag. Off by default; turn it on only for
    /// backends whose own image loader applies EXIF. No XMP or PNG eXIf after IDAT;
    /// files with multiple EXIF segments are not guaranteed to match Pillow.
    /// Restart frontends after all workers publish the new setting.
    #[getter]
    fn apply_exif_orientation(&self) -> bool {
        self.inner.apply_exif_orientation
    }

    #[setter]
    fn set_apply_exif_orientation(&mut self, enabled: bool) {
        self.inner.apply_exif_orientation = enabled;
    }
}

#[pyclass(from_py_object)]
#[derive(Clone)]
pub struct MediaFetcher {
    pub(crate) inner: RsMediaFetcher,
}

#[pymethods]
impl MediaFetcher {
    #[new]
    fn new() -> Self {
        // Use from_env so DYN_MM_ALLOW_INTERNAL is honored by the
        // Rust-side frontend-decode fetch path, matching the Python
        // UrlValidationPolicy.from_env() behavior on the backend.
        Self {
            inner: RsMediaFetcher::from_env(),
        }
    }
    fn user_agent(&mut self, user_agent: String) {
        self.inner.user_agent = user_agent;
    }

    fn allow_direct_ip(&mut self, allow: bool) {
        self.inner.allow_direct_ip = allow;
    }

    fn allow_direct_port(&mut self, allow: bool) {
        self.inner.allow_direct_port = allow;
    }

    fn allow_private_ips(&mut self, allow: bool) {
        self.inner.allow_private_ips = allow;
    }

    fn allowed_media_domains(&mut self, domains: Vec<String>) {
        self.inner.allowed_media_domains = Some(domains.into_iter().collect());
    }

    fn timeout_ms(&mut self, timeout_ms: u64) {
        self.inner.timeout = Some(Duration::from_millis(timeout_ms));
    }
}
