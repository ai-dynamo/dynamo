// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use dynamo_frontend_protocols::worker::{
    decoded_media::DecodedMediaDescriptor, preprocessor::MultimodalData,
};
use dynamo_memory::{
    SystemStorage,
    nixl::{NixlAgent, RegisteredView, register_with_nixl},
};
use dynamo_runtime::pipeline::{
    AddressedPushRouter, AddressedRequest, AsyncEngine,
    network::{
        ConnectionInfo, NetworkStreamWrapper, RequestPlanePayloadCodec,
        codec::TwoPartCodec,
        egress::unified_client::{Headers, RequestPlaneClient},
        tcp::{client::TcpClient, server::TcpStreamServer},
    },
};
use std::time::Duration;

#[derive(serde::Deserialize)]
struct Callback {
    id: String,
    connection_info: ConnectionInfo,
    payload_codec: RequestPlanePayloadCodec,
}

struct CapturingClient(mpsc::Sender<Callback>);

#[async_trait]
impl RequestPlaneClient for CapturingClient {
    async fn send_request(
        &self,
        _address: String,
        payload: bytes::Bytes,
        _headers: Headers,
    ) -> Result<bytes::Bytes> {
        let message = TwoPartCodec::default().decode_message(payload)?;
        self.0
            .send(serde_json::from_slice(&message.header)?)
            .await?;
        Ok(bytes::Bytes::new())
    }
    fn transport_name(&self) -> &'static str {
        "capturing"
    }
    fn is_healthy(&self) -> bool {
        true
    }
}

#[tokio::test]
async fn decoded_media_survives_sibling_dispatch_timeout() {
    temp_env::async_with_vars(
        [
            ("DYN_TCP_RESPONSE_STREAM_HOST", Some("127.0.0.1")),
            ("DYN_TCP_TLS_CERT_PATH", None),
            ("DYN_TCP_TLS_KEY_PATH", None),
            ("DYN_TCP_TLS_CLIENT_CA_CERT_PATH", None),
            ("DYN_TCP_TLS_CA_CERT_PATH", None),
            ("DYN_TCP_TLS_INSECURE", None),
            ("DYN_TCP_TLS_CLIENT_CERT_PATH", None),
            ("DYN_TCP_TLS_CLIENT_KEY_PATH", None),
        ],
        async {
            tokio::time::timeout(Duration::from_secs(10), async {
                let agent = NixlAgent::with_backends("parallel_sampling_media", &["UCX"]).unwrap();
                let registered =
                    register_with_nixl(SystemStorage::new(12).unwrap(), &agent, None).unwrap();
                // This test exercises registration lifetime; the worker never decodes the metadata.
                let mut descriptor: DecodedMediaDescriptor =
                    serde_json::from_value(serde_json::json!({
                        "nixl_metadata": "",
                        "nixl_descriptor": registered.descriptor(),
                        "shape": [2, 2, 3], // [H,W,C]
                        "dtype": "UINT8",
                        "metadata": null,
                    }))
                    .unwrap();
                descriptor.source_storage = Some(Arc::new(registered));
                let storage = descriptor.source_storage.as_ref().unwrap();
                let weak_storage = Arc::downgrade(storage);
                let mut parent = super::tests::request(2);
                attach_first_response_guard(&mut parent, storage.clone());
                parent.multi_modal_data = Some(Arc::new(
                    [(
                        "image_url".into(),
                        vec![MultimodalData::Decoded(descriptor)],
                    )]
                    .into_iter()
                    .collect(),
                ));
                let server = TcpStreamServer::new(
                    TcpStreamServer::options_builder()
                        .interface(Some("127.0.0.1".into()))
                        .build()
                        .unwrap(),
                )
                .await
                .unwrap();
                let (callback_tx, mut callbacks) = mpsc::channel(2);
                let router =
                    AddressedPushRouter::new(Arc::new(CapturingClient(callback_tx)), server)
                        .unwrap();
                let start_second = Arc::new(tokio::sync::Notify::new());
                let gate = start_second.clone();
                let generation = tokio::spawn(generate_samples(parent, move |child| {
                    let router = router.clone();
                    let gate = gate.clone();
                    async move {
                        let second = child.id().ends_with("-sample-1");
                        if second {
                            gate.notified().await;
                        }
                        let request = child.map(|payload| {
                            AddressedRequest::new(payload, "worker".into()).with_establish_timeout(
                                second.then_some(Duration::from_millis(500)),
                            )
                        });
                        router.generate(request).await
                    }
                }));
                // Ensure choice zero consumes the original take-once guard first.
                let first = callbacks.recv().await.unwrap();
                let context = Context::with_id_and_metadata((), first.id, Default::default());
                let mut first_sender = TcpClient::create_response_stream(
                    context.context(),
                    first.connection_info,
                    None,
                )
                .await
                .unwrap();
                first_sender.send_prologue(None).await.unwrap();
                first_sender
                    .send(
                        first
                            .payload_codec
                            .encode(&NetworkStreamWrapper {
                                data: Some(super::tests::output(7, true, 1)),
                                complete_final: true,
                            })
                            .unwrap()
                            .into(),
                    )
                    .await
                    .unwrap();
                drop(first_sender);
                let mut response = generation.await.unwrap().unwrap();
                assert!(!response.next().await.unwrap().is_error());
                // Start the sibling's deadline only after choice zero has completed.
                start_second.notify_one();
                let second = callbacks.recv().await.unwrap();
                let context = Context::with_id_and_metadata((), second.id, Default::default());
                let mut second_sender = TcpClient::create_response_stream(
                    context.context(),
                    second.connection_info,
                    None,
                )
                .await
                .unwrap();
                let failure = response.next().await.unwrap();
                assert_eq!(
                    failure.error.as_ref().unwrap().error_type(),
                    ErrorType::ResponseTimeout,
                );
                assert!(response.next().await.is_none());
                drop(response);
                // Both caller payloads are gone; the timed-out worker can still read media.
                assert!(weak_storage.upgrade().is_some());
                second_sender
                    .send_prologue(Some("worker setup failed".into()))
                    .await
                    .unwrap();
                drop(second_sender);
                while weak_storage.upgrade().is_some() {
                    tokio::task::yield_now().await;
                }
                drop(agent);
            })
            .await
            .expect("media guard did not release after the pending worker completed");
        },
    )
    .await;
}
