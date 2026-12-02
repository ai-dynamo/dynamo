// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Exercise the sidecar executable through discovery and the bidirectional
//! request plane. The upstream is a deterministic vLLM transcription service.

#[path = "support/realtime.rs"]
mod common;
#[allow(dead_code)]
mod support;

use std::{
    path::Path,
    process::{Command, ExitStatus},
    time::Duration,
};

use base64::{Engine, prelude::BASE64_STANDARD};
use dynamo_frontend_protocols::types::generic::realtime::RealtimeServerEvent;
use dynamo_runtime::{
    engine::AsyncEngine,
    pipeline::{RequestStream, context::Context},
};
use futures::StreamExt;
use serde_json::json;
use tokio_stream::wrappers::ReceiverStream;

use common::{DEADLINE, Finish, MODEL};

struct Sidecar(std::process::Child);

impl Drop for Sidecar {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn start_sidecar(
    url: &str,
    model: Option<&str>,
    discovery: &Path,
) -> (Sidecar, tempfile::NamedTempFile) {
    let logs = tempfile::NamedTempFile::new().unwrap();
    let mut command = support::sidecar_command("dynamo-vllm-sidecar", "DYNAMO_VLLM_SIDECAR_BIN");
    for (key, _) in std::env::vars_os() {
        if ["DYN_", "ETCD_", "NATS_"]
            .iter()
            .any(|prefix| key.to_string_lossy().starts_with(prefix))
        {
            command.env_remove(key);
        }
    }
    if let Some(model) = model {
        command.args(["--model", model]);
    }
    let child = Sidecar(
        command
            .args([
                "--endpoint-types",
                "realtime",
                "--vllm-http-endpoint",
                url,
                "--namespace",
                "media-test",
                "--component",
                "asr",
                "--discovery-backend",
                "file",
                "--request-plane",
                "tcp",
                "--response-plane",
                "tcp",
                "--event-plane",
                "zmq",
            ])
            .env("DYN_FILE_KV", discovery)
            .env("DYN_SYSTEM_HOST", "127.0.0.1")
            .env("DYN_SYSTEM_PORT", "0")
            .env("DYN_ENABLE_OTEL", "false")
            .env("DYN_GRACEFUL_SHUTDOWN_GRACE_PERIOD_SECS", "0")
            .stderr(logs.as_file().try_clone().unwrap())
            .spawn()
            .unwrap(),
    );
    (child, logs)
}

async fn wait_for_exit(child: &mut Sidecar) -> ExitStatus {
    tokio::time::timeout(DEADLINE, async {
        loop {
            if let Some(status) = child.0.try_wait().unwrap() {
                return status;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    })
    .await
    .expect("sidecar exits")
}

#[tokio::test]
async fn wrong_model_fails_before_registration() {
    let upstream = common::start_upstream(&[MODEL]).await;
    let discovery = tempfile::tempdir().unwrap();
    let wrong_model = "Qwen/Qwen3-ASR-0.6";
    let (mut child, logs) = start_sidecar(&upstream.url, Some(wrong_model), discovery.path());
    assert!(!wait_for_exit(&mut child).await.success());
    let logs = std::fs::read_to_string(logs.path()).unwrap();
    assert!(
        logs.contains(wrong_model) && logs.contains("does not serve"),
        "{logs}"
    );
}

#[tokio::test]
async fn omitted_model_reports_empty_or_ambiguous_upstream_catalog() {
    for (models, expected) in [
        (&[][..], &["/v1/models", "no model IDs"][..]),
        (
            &["asr-alias", MODEL][..],
            &["--model", "asr-alias", MODEL][..],
        ),
    ] {
        let upstream = common::start_upstream(models).await;
        let discovery = tempfile::tempdir().unwrap();
        let (mut child, logs) = start_sidecar(&upstream.url, None, discovery.path());
        assert!(!wait_for_exit(&mut child).await.success());
        let logs = std::fs::read_to_string(logs.path()).unwrap();
        for diagnostic in expected {
            assert!(
                logs.contains(diagnostic),
                "missing {diagnostic:?} in {logs}"
            );
        }
    }
}

#[tokio::test]
async fn duplicate_commit_preserves_accepted_transcript() {
    exercise_committed_turn(Finish::Complete, &[MODEL], None).await;
}

#[tokio::test]
async fn disconnected_upstream_fails_the_committed_item() {
    exercise_committed_turn(Finish::Disconnect, &["another-id", MODEL], Some(MODEL)).await;
}

async fn exercise_committed_turn(outcome: Finish, models: &[&str], selected: Option<&str>) {
    let mut upstream = common::start_upstream(models).await;
    let discovery = tempfile::tempdir().unwrap();
    let (mut child, _logs) = start_sidecar(&upstream.url, selected, discovery.path());
    let (runtime, drt) = common::runtime(discovery.path()).await;
    let endpoint = common::endpoint(&drt);
    let router = common::router(&endpoint).await;
    let (input, receiver) = tokio::sync::mpsc::channel(4);
    input.send(common::session_update()).await.unwrap();
    let mut output = tokio::time::timeout(
        DEADLINE,
        router.generate(Context::new(RequestStream::new(
            ReceiverStream::new(receiver).boxed(),
        ))),
    )
    .await
    .unwrap()
    .unwrap();
    let updated = tokio::time::timeout(DEADLINE, output.next())
        .await
        .unwrap()
        .unwrap();
    assert!(matches!(
        updated.data.unwrap(),
        RealtimeServerEvent::SessionUpdated(_)
    ));
    input
        .send(json!({"type": "input_audio_buffer.append",
            "audio": BASE64_STANDARD.encode(vec![0u8; 9600])}))
        .await
        .unwrap();
    let delta = tokio::time::timeout(DEADLINE, output.next())
        .await
        .unwrap()
        .unwrap();
    let RealtimeServerEvent::ConversationItemInputAudioTranscriptionDelta(delta) =
        delta.data.unwrap()
    else {
        panic!("expected a transcript delta before commit");
    };
    assert_eq!(delta.delta, "hello");
    let item_id = delta.item_id;
    let mut control = output.by_ref().filter_map(|response| {
        futures::future::ready(match response.data.unwrap() {
            RealtimeServerEvent::ConversationItemInputAudioTranscriptionDelta(delta) => {
                assert_eq!(delta.item_id, item_id);
                None
            }
            event => Some(event),
        })
    });
    input
        .send(json!({"type": "input_audio_buffer.commit"}))
        .await
        .unwrap();
    tokio::time::timeout(DEADLINE, async {
        let RealtimeServerEvent::InputAudioBufferCommitted(ack) = control.next().await.unwrap()
        else {
            panic!("expected commit acknowledgement");
        };
        assert_eq!(ack.item_id, item_id);
        let finish = upstream.commits.recv().await.unwrap();
        match outcome {
            Finish::Complete => {
                input
                    .send(json!({"type": "input_audio_buffer.commit", "event_id": "duplicate"}))
                    .await
                    .unwrap();
                let RealtimeServerEvent::Error(rejected) = control.next().await.unwrap() else {
                    panic!("expected duplicate rejection while the transcript was pending");
                };
                finish.send(Finish::Complete).unwrap();
                let RealtimeServerEvent::ConversationItemInputAudioTranscriptionCompleted(done) =
                    control.next().await.unwrap()
                else {
                    panic!("expected transcript for the accepted commit");
                };
                assert_eq!(done.item_id, item_id);
                assert_eq!(done.transcript, "hello");
                assert_eq!(rejected.error.event_id.as_deref(), Some("duplicate"));
                assert_eq!(rejected.error.r#type, "invalid_request_error");
            }
            Finish::Disconnect => {
                finish.send(Finish::Disconnect).unwrap();
                let terminal = control.next().await.unwrap();
                let RealtimeServerEvent::ConversationItemInputAudioTranscriptionFailed(failed) =
                    terminal
                else {
                    panic!("expected failure for the committed item, got {terminal:?}");
                };
                assert_eq!(failed.item_id, item_id);
                assert_eq!(failed.content_index, 0);
                assert_eq!(failed.error.r#type, "server_error");
                assert_eq!(failed.error.code.as_deref(), Some("transcription_error"));
            }
        }
    })
    .await
    .expect("accepted item must reach a terminal event");
    // A completed session stays attached to this worker until the client
    // closes. A second utterance receives a protocol error on the same stream.
    input
        .send(json!({"type": "input_audio_buffer.commit", "event_id": "after-terminal"}))
        .await
        .unwrap();
    let response = tokio::time::timeout(DEADLINE, output.next())
        .await
        .unwrap()
        .unwrap();
    assert!(
        matches!(response.data, Some(RealtimeServerEvent::Error(e)) if e.error.event_id.as_deref() == Some("after-terminal"))
    );
    drop(input);
    drop(output);

    assert!(
        Command::new("kill")
            .args(["-TERM", &child.0.id().to_string()])
            .status()
            .unwrap()
            .success()
    );
    assert!(wait_for_exit(&mut child).await.success());
    runtime.shutdown();
}
