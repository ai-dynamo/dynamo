// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::HashSet;

use async_trait::async_trait;
use dynamo_frontend_protocols::openai::videos::{
    NvCreateVideoRequest, NvVideosResponse, VIDEO_REFERENCE_UPLOADS,
};
use dynamo_runtime::{
    engine::AsyncEngine,
    error::{DynamoError, ErrorClass},
    pipeline::{ManyOut, SingleIn, network::egress::push_router::PushRouter},
};
use dynamo_state_sync::runtime_configs::RuntimeConfigWatch;
use tokio::sync::watch;

use crate::types::Annotated;

pub(crate) const VIDEO_REFERENCE_CAPABILITY: &str = "video_reference_uploads_v1";

fn upload_error(class: ErrorClass, message: &'static str) -> anyhow::Error {
    DynamoError::builder()
        .class(class)
        .message(message)
        .build()
        .into()
}

pub(crate) struct VideoEngine {
    pub(crate) router: PushRouter<NvCreateVideoRequest, Annotated<NvVideosResponse>>,
    pub(crate) configs: RuntimeConfigWatch,
    pub(crate) admitted: watch::Receiver<Vec<u64>>,
}

impl VideoEngine {
    fn upload_workers(&self) -> anyhow::Result<HashSet<u64>> {
        let admitted = self.admitted.borrow();
        let configs = self.configs.borrow();
        let mut pending = admitted.is_empty();
        let mut allowed = HashSet::new();
        for worker in admitted.iter() {
            match configs.get(worker) {
                Some(config) if config.supports_runtime_capability(VIDEO_REFERENCE_CAPABILITY) => {
                    allowed.insert(*worker);
                }
                Some(_) => {}
                None => pending = true,
            }
        }
        if !allowed.is_empty() {
            Ok(allowed)
        } else if pending {
            Err(upload_error(
                ErrorClass::Unavailable,
                "Video worker upload capabilities are not available yet",
            ))
        } else {
            Err(upload_error(
                ErrorClass::InvalidRequest,
                "The selected video model does not support reference uploads",
            ))
        }
    }
}

#[async_trait]
impl
    AsyncEngine<SingleIn<NvCreateVideoRequest>, ManyOut<Annotated<NvVideosResponse>>, anyhow::Error>
    for VideoEngine
{
    async fn generate(
        &self,
        request: SingleIn<NvCreateVideoRequest>,
    ) -> anyhow::Result<ManyOut<Annotated<NvVideosResponse>>> {
        if !request
            .extra_args
            .as_ref()
            .is_some_and(|args| args.contains_key(VIDEO_REFERENCE_UPLOADS))
        {
            return self.router.generate(request).await;
        }
        let allowed = self.upload_workers()?;
        // Recheck the destination if its runtime configuration changed after selection.
        let (_, stream) = self
            .router
            .select_and_dispatch_within(request, &allowed, |_, worker| {
                if !self.configs.borrow().get(&worker).is_some_and(|config| {
                    config.supports_runtime_capability(VIDEO_REFERENCE_CAPABILITY)
                }) {
                    return Err(upload_error(
                        ErrorClass::Unavailable,
                        "Video worker upload capability changed before dispatch",
                    ));
                }
                Ok(())
            })
            .await?;
        Ok(stream)
    }
}
