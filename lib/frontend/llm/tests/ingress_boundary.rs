// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use dynamo_llm::entrypoint::ingress::*;
use futures::StreamExt;

struct PublicTransport;

impl IngressTransport for PublicTransport {
    fn name(&self) -> &'static str {
        "public-ingress-test"
    }

    fn requirements(&self) -> anyhow::Result<IngressRequirements> {
        let mut requirements = IngressRequirements::new(EngineRequirements::standard());
        requirements.system_routes = IngressSystemRoutes::Embedded;
        Ok(requirements)
    }

    async fn run(self, context: IngressContext) -> anyhow::Result<()> {
        let _changes = context.model_changes();
        let _tls = context.tls_config();
        let _stop = context.stop_signal();
        let readiness = context.clone();
        let models_ready = move || {
            readiness.model_readiness(|models| {
                models
                    .ready_models(EngineKind::Completions)
                    .next()
                    .is_some()
            })
        };
        assert!(models_ready());
        let _system_router = context
            .embedded_system_routes()
            .unwrap()
            .router(models_ready);
        let _permit = context.admission().admit()?;
        let client = context.client();
        let model = context.in_process_model_name().unwrap();
        let (engine, _) = client.completions(model)?;
        let (ready_chat_model, _) = tokio::time::timeout(
            std::time::Duration::from_secs(1),
            context.wait_for_chat_model(std::time::Duration::ZERO),
        )
        .await??;
        assert_eq!(ready_chat_model, model);
        let request: NvCreateCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": model, "prompt": "hello", "stream": true
        }))?;
        let mut request = new_request_context(request, Default::default());
        let metrics = client.track_request(model, Endpoint::Completions, true, request.id());
        metrics.attach(&mut request);
        let (outcome, mut observations) = metrics.into_parts();
        let ctx = request.context();
        let (mut connection, stream_handle) = client
            .watch_disconnect(ctx.clone(), model, "grpc_completions", true)
            .await;
        let output = engine.generate(request).await?;
        connection.disarm();
        let output = output.inspect(move |response| observations.observe_completion(response));
        let output = monitor_response(output, ctx, outcome, stream_handle);
        futures::pin_mut!(output);
        assert!(output.next().await.is_some());
        while output.next().await.is_some() {}
        Ok(())
    }
}

#[tokio::test]
async fn an_external_transport_can_run_the_built_in_request_flow() {
    run_local_echo_ingress(
        PublicTransport,
        "public-ingress-test",
        None,
        std::future::pending(),
    )
    .await
    .unwrap();
}

#[test]
fn built_in_transports_do_not_reach_into_legacy_host_state() {
    macro_rules! check_sources {
        ($($path:literal),+ $(,)?) => {
            $(check_source($path, include_str!(concat!("../src/", $path)));)+
        };
    }
    check_sources!(
        "entrypoint/input/grpc.rs",
        "entrypoint/input/http.rs",
        "entrypoint/input/text.rs",
        "grpc/service/kserve.rs",
        "grpc/service/openai.rs",
        "grpc/service/tensor.rs",
        "http/service/service_v2.rs",
        "http/service/anthropic.rs",
        "http/service/busy_threshold.rs",
        "http/service/disconnect.rs",
        "http/service/format_generate.rs",
        "http/service/health.rs",
        "http/service/image_edits.rs",
        "http/service/openai.rs",
        "http/service/openpi.rs",
        "http/service/realtime.rs",
        "http/service/systemone.rs",
        "http/service/systemone/http.rs",
        "http/service/systemone/worker.rs",
        "http/service/transcriptions.rs",
        "http/service/websocket.rs",
        "http/service/websocket/frames.rs",
    );
}

fn check_source(path: &str, source: &str) {
    // Most fixtures are in a trailing test module. Some modules also have
    // inline test imports and mod declarations before their production items.
    let marker = "\n#[cfg(test)]\nmod ";
    let production = source
        .match_indices(marker)
        .find(|(offset, _)| {
            source[offset + marker.len()..]
                .lines()
                .next()
                .is_some_and(|line| line.ends_with('{'))
        })
        .map_or(source, |(offset, _)| &source[..offset]);
    let code: String = production
        .lines()
        .filter(|line| !line.trim_start().starts_with("//"))
        .flat_map(|line| line.chars().chain(std::iter::once('\n')))
        .collect();
    let tokens: Vec<_> = code
        .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .filter(|token| !token.is_empty())
        .collect();
    for forbidden in ["ModelManager", "FrontendHandle", "LocalModel", "InputHost"] {
        assert!(!tokens.contains(&forbidden), "{path} uses {forbidden}");
    }
    let compact: String = code.chars().filter(|ch| !ch.is_whitespace()).collect();
    for forbidden in [
        ".state(",
        ".state_clone(",
        ".manager(",
        ".manager_clone(",
        ".metrics_clone(",
    ] {
        assert!(!compact.contains(forbidden), "{path} uses {forbidden}");
    }
}
