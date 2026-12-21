// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! OpenEngine routing, affinity, and telemetry failure regressions.

use dynamo_backend_common::KvEventSource;
use dynamo_backend_common::kv_publisher::zmq_listener::decode_zmq_kv_batch;
use dynamo_kv_events::event::KvCacheEventData;
use dynamo_kv_events::zmq_wire::ZmqEventNormalizer;
use dynamo_router_protocol::worker::WorkerWithDpRank;
use dynamo_runtime::transports::zmq::sockets::{connect_sub_socket, multipart_message};
use futures::SinkExt;
use tmq::AsZmqSocket;

use super::*;
use crate::convert::build_generate_request;

#[tokio::test]
async fn sidecar_signs_parent_context_affinity_without_replacing_child() {
    let server = FakeServer::start(FakeTrtllm::default()).await;
    let client = TrtllmClient::connect(
        &GrpcEndpoint::parse(&server.endpoint, "test endpoint").unwrap(),
        transport(1),
    )
    .await
    .expect("connect");
    let mut req = request();
    req.agent_context = Some(
        serde_json::from_value(json!({"session_id": "child-a", "parent_session_id": "parent-1"}))
            .unwrap(),
    );
    let proto = build_generate_request(
        req,
        "child-request",
        "test-model",
        None,
        DisaggregationMode::Prefill,
    )
    .expect("context request");
    assert_eq!(
        proto.extra.as_ref().unwrap().fields["conversation_id"].kind,
        Some(prost_types::value::Kind::StringValue("child-a".to_string()))
    );
    client
        .generate(proto, Some(2), Some(("parent-1", "shared-secret")))
        .await
        .expect("send context request");
    assert_eq!(
        server.service.target_dp_ranks.lock().await.as_slice(),
        &[Some("2".to_string())]
    );
    assert_eq!(
        server.service.affinity_headers.lock().await.as_slice(),
        &[(
            "parent-1".to_string(),
            "sha256=e98db0ec0d6c724ac9426801469a0c9fdce4149553a0d8b52a3adf8506f4d617".to_string()
        )]
    );
}

#[tokio::test]
async fn configured_prefill_sidecar_requires_capability_and_sends_parent_hint() {
    let service = FakeTrtllm::default();
    service.kv_routing.store(true, Ordering::SeqCst);
    let server = FakeServer::start(service.clone()).await;
    let options = || {
        let mut options = TrtllmEngineOptions::new(
            GrpcEndpoint::parse(&server.endpoint, "--grpc-endpoint").unwrap(),
            "model-source".to_string(),
        );
        options.worker.disaggregation_mode = PREFILL;
        options.subagent_affinity_auth_key = Some("shared-secret".to_string());
        options
    };
    let (unsupported, _) = TrtllmEngine::from_options(options()).expect("valid engine options");
    let error = unsupported
        .start(0)
        .await
        .expect_err("server lacks signed affinity");
    assert!(
        error
            .to_string()
            .contains("does not advertise signed subagent affinity")
    );

    service.subagent_affinity.store(true, Ordering::SeqCst);
    let (engine, _) = TrtllmEngine::from_options(options()).expect("valid engine options");
    engine
        .start(0)
        .await
        .expect("server supports signed affinity");
    let mut req = request();
    req.agent_context = Some(
        serde_json::from_value(json!({"session_id": "child-a", "parent_session_id": "parent-1"}))
            .expect("valid agent context"),
    );
    req.routing = Some(dynamo_backend_common::engine::RoutingHints {
        prefill_dp_rank: Some(0),
        ..Default::default()
    });
    collect(&engine, req).await;
    let requests = service.requests.lock().await;
    assert_eq!(requests.len(), 1);
    assert_eq!(
        requests[0].extra.as_ref().unwrap().fields["conversation_id"].kind,
        Some(prost_types::value::Kind::StringValue("child-a".to_string()))
    );
    assert_eq!(service.affinity_headers.lock().await.len(), 1);
    assert_eq!(service.affinity_headers.lock().await[0].0, "parent-1");
}

#[tokio::test]
async fn kv_routing_discovers_contract_and_forwards_selected_rank() {
    let service = FakeTrtllm::default();
    service.kv_routing.store(true, Ordering::SeqCst);
    service.dp_size.store(2, Ordering::SeqCst);
    let server = FakeServer::start(service).await;
    let engine = engine_with_kv_routing(&server.endpoint);

    let config = engine.start(0).await.expect("start with KV routing");
    let registration = config.llm.expect("LLM registration");
    assert_eq!(registration.kv_cache_block_size, Some(32));
    assert_eq!(registration.total_kv_blocks, Some(50));

    let sources = engine.kv_event_sources().await.expect("KV event sources");
    assert_eq!(sources.len(), 2);
    assert_eq!(sources[1].dp_rank(), 1);

    let mut req = request();
    req.routing = Some(dynamo_backend_common::engine::RoutingHints {
        dp_rank: Some(1),
        ..Default::default()
    });
    let _ = collect(&engine, req).await;
    assert_eq!(
        server.service.target_dp_ranks.lock().await.as_slice(),
        [Some("1".to_string())]
    );
    let requests = server.service.requests.lock().await;
    let sent = requests.last().unwrap();
    assert_eq!(
        sent.extra.as_ref().unwrap().fields["conversation_id"].kind,
        Some(prost_types::value::Kind::StringValue(
            sent.request_id.clone()
        ))
    );
}

fn grpc_kv_source(rank: u32) -> pb::KvEventSource {
    pb::KvEventSource {
        transport: "grpc".into(),
        encoding: "protobuf".into(),
        schema_version: Some(1),
        data_parallel_rank: Some(rank),
        ..Default::default()
    }
}

#[tokio::test]
async fn routing_prefers_zmq_only_with_a_valid_tcp_endpoint() {
    for (port, expect_zmq) in [(None, false), (Some(65535), true), (Some(65536), false)] {
        let fake = FakeTrtllm {
            kv_sources_override: Some(vec![
                pb::KvEventSource {
                    transport: "zmq".into(),
                    encoding: "msgpack".into(),
                    schema_version: Some(1),
                    data_parallel_rank: Some(0),
                    endpoint_addr: port.map(|port| pb::KvEndpoint {
                        protocol: "tcp".into(),
                        host: "127.0.0.1".into(),
                        port,
                    }),
                    ..Default::default()
                },
                grpc_kv_source(0),
            ]),
            ..Default::default()
        };
        fake.kv_routing.store(true, Ordering::SeqCst);
        let server = FakeServer::start(fake).await;
        let engine = engine_with_kv_routing(&server.endpoint);
        engine.start(0).await.expect("start with a valid KV source");
        let sources = engine.kv_event_sources().await.expect("sources");
        match (expect_zmq, sources.as_slice()) {
            (
                true,
                [
                    KvEventSource::Zmq {
                        endpoint,
                        dp_rank: 0,
                        ..
                    },
                ],
            ) => {
                assert_eq!(endpoint, "tcp://127.0.0.1:65535");
            }
            (false, [KvEventSource::Push { dp_rank: 0, .. }]) => {}
            _ => panic!("unexpected KV source for advertised ZMQ port {port:?}"),
        }
        engine.cleanup().await.expect("cleanup");
    }
}

#[tokio::test]
async fn routing_selects_a_usable_transport_per_rank() {
    let valid_zmq = Some(5557);
    let invalid_zmq = Some(0);
    let supported_grpc = Some(1);
    let unsupported_grpc = Some(2);
    let invalid_endpoint = "GetKvEventSources returned an invalid TCP endpoint";
    let unsupported_source = "KV routing requires ZMQ sources with msgpack encoding";
    for (zmq_port, grpc_version, expected) in [
        (valid_zmq, supported_grpc, Ok("zmq")),
        (valid_zmq, unsupported_grpc, Ok("zmq")),
        (valid_zmq, None, Ok("zmq")),
        (invalid_zmq, supported_grpc, Ok("grpc")),
        (invalid_zmq, unsupported_grpc, Err(invalid_endpoint)),
        (invalid_zmq, None, Err(invalid_endpoint)),
        (None, supported_grpc, Ok("grpc")),
        (None, unsupported_grpc, Err(unsupported_source)),
        (
            None,
            None,
            Err("GetKvEventSources returned 1 sources for 2 data-parallel ranks"),
        ),
    ] {
        let mut sources = Vec::new();
        if let Some(port) = zmq_port {
            sources.push(pb::KvEventSource {
                transport: "zmq".into(),
                encoding: "msgpack".into(),
                schema_version: Some(1),
                data_parallel_rank: Some(0),
                endpoint_addr: Some(pb::KvEndpoint {
                    protocol: "tcp".into(),
                    host: "127.0.0.1".into(),
                    port,
                }),
                ..Default::default()
            });
        }
        if let Some(schema_version) = grpc_version {
            sources.push(pb::KvEventSource {
                schema_version: Some(schema_version),
                ..grpc_kv_source(0)
            });
        }
        // An advertised rank makes a missing rank an error, not a global KV events opt-out.
        sources.push(grpc_kv_source(1));
        let fake = FakeTrtllm {
            kv_sources_override: Some(sources),
            ..Default::default()
        };
        fake.kv_routing.store(true, Ordering::SeqCst);
        fake.dp_size.store(2, Ordering::SeqCst);
        let server = FakeServer::start(fake).await;
        let engine = engine_with_kv_routing(&server.endpoint);
        let case = format!("ZMQ port {zmq_port:?}, gRPC version {grpc_version:?}");
        let startup = engine.start(0).await;
        match expected {
            Ok(transport) => {
                startup.unwrap_or_else(|err| panic!("{case}: {err}"));
                let sources = engine.kv_event_sources().await.expect("sources");
                let selected = match sources.as_slice() {
                    [
                        KvEventSource::Zmq { dp_rank: 0, .. },
                        KvEventSource::Push { dp_rank: 1, .. },
                    ] => "zmq",
                    [
                        KvEventSource::Push { dp_rank: 0, .. },
                        KvEventSource::Push { dp_rank: 1, .. },
                    ] => "grpc",
                    _ => panic!("{case}: unexpected sources"),
                };
                assert_eq!(selected, transport, "{case}");
            }
            Err(message) => {
                let error = startup.expect_err(&case);
                assert!(error.to_string().contains(message), "{case}: {error}");
            }
        }
        engine.cleanup().await.expect("cleanup");
    }
}

#[tokio::test]
async fn dual_transport_rank_delivers_plain_keyed_and_plain_zmq_stores() {
    let ctx = tmq::Context::new();
    let mut publisher = tmq::publish(&ctx)
        .set_linger(0)
        .bind("tcp://127.0.0.1:*")
        .unwrap();
    let endpoint = publisher.get_socket().get_last_endpoint().unwrap().unwrap();
    let port = endpoint.rsplit_once(':').unwrap().1.parse().unwrap();
    let fake = FakeTrtllm {
        kv_sources_override: Some(vec![
            grpc_kv_source(0),
            pb::KvEventSource {
                transport: "zmq".into(),
                encoding: "msgpack".into(),
                schema_version: Some(1),
                data_parallel_rank: Some(0),
                topic: "kv-events".into(),
                endpoint_addr: Some(pb::KvEndpoint {
                    protocol: "tcp".into(),
                    host: "127.0.0.1".into(),
                    port,
                }),
                ..Default::default()
            },
            grpc_kv_source(1),
        ]),
        ..Default::default()
    };
    fake.kv_routing.store(true, Ordering::SeqCst);
    fake.dp_size.store(2, Ordering::SeqCst);
    let server = FakeServer::start(fake).await;
    let engine = engine_with_kv_routing(&server.endpoint);
    engine.start(0).await.expect("start");
    let sources = engine.kv_event_sources().await.expect("sources");
    let [
        KvEventSource::Zmq {
            endpoint,
            topic,
            dp_rank: 0,
            ..
        },
        KvEventSource::Push { dp_rank: 1, .. },
    ] = sources.as_slice()
    else {
        panic!("expected ZMQ for the dual-transport rank and gRPC for the gRPC-only rank");
    };

    let mut subscriber = connect_sub_socket(endpoint, Some(topic)).await.unwrap();
    let store_frames = |id: u64, keyed| {
        let mut event = json!({
            "type": "BlockStored",
            "block_hashes": [id],
            "token_ids": vec![id as u32; 32],
            "block_size": 32,
            "medium": "GPU",
            "group_idx": 0,
        });
        if keyed {
            event["extra_keys"] =
                json!([["0123456789abcdef000000000000000000000000000000000000000000000000"]]);
        }
        let payload = rmp_serde::to_vec_named(&(0.0, [event], Some(0_i32))).unwrap();
        tmq::Multipart::from(vec![
            topic.as_bytes().to_vec(),
            id.to_be_bytes().to_vec(),
            payload,
        ])
    };
    let mut normalizer = ZmqEventNormalizer::new(32);
    let worker = WorkerWithDpRank::new(1, 0);
    tokio::time::timeout(Duration::from_secs(5), async {
        let mut ticks = tokio::time::interval(Duration::from_millis(50));
        let first = loop {
            tokio::select! {
                biased;
                message = subscriber.next() => break message.unwrap().unwrap(),
                _ = ticks.tick() => publisher.send(store_frames(1, false)).await.unwrap(),
            }
        };
        publisher.send(store_frames(2, true)).await.unwrap();
        publisher.send(store_frames(3, false)).await.unwrap();
        let mut first = Some(first);
        for expected in 1..=3 {
            let decoded = loop {
                let message = match first.take() {
                    Some(message) => message,
                    None => subscriber.next().await.unwrap().unwrap(),
                };
                let decoded = decode_zmq_kv_batch(multipart_message(message)).unwrap();
                if decoded.source_cursor >= expected {
                    break decoded;
                }
            };
            assert_eq!(decoded.source_cursor, expected);
            let [raw] = decoded
                .batch
                .events
                .try_into()
                .expect("one store per batch");
            let update = normalizer
                .normalize(raw, expected, worker)
                .expect("store reaches routing");
            let KvCacheEventData::Stored(store) = update.event.data else {
                panic!("expected a stored-block update");
            };
            assert_eq!(store.blocks.len(), 1);
            assert_eq!(store.blocks[0].block_hash.0, expected);
            assert_eq!(store.blocks[0].mm_extra_info.is_some(), expected == 2);
        }
    })
    .await
    .expect("all three stores received before the deadline");
    engine.cleanup().await.expect("cleanup");
}

#[tokio::test]
async fn single_rank_kv_routing_preserves_only_real_conversation_ids() {
    let service = FakeTrtllm::default();
    service.kv_routing.store(true, Ordering::SeqCst);
    service.dp_size.store(1, Ordering::SeqCst);
    let server = FakeServer::start(service).await;
    let engine = engine_with_kv_routing(&server.endpoint);
    engine.start(0).await.expect("start with KV routing");

    for session_id in [None, Some("real-session")] {
        let mut req = request();
        req.routing = Some(dynamo_backend_common::engine::RoutingHints {
            dp_rank: Some(0),
            ..Default::default()
        });
        req.agent_context = session_id
            .map(|session_id| serde_json::from_value(json!({"session_id": session_id})).unwrap());
        collect(&engine, req).await;
    }

    assert_eq!(
        server.service.target_dp_ranks.lock().await.as_slice(),
        [None, None],
        "single-rank engines do not need an explicit rank hint"
    );
    let requests = server.service.requests.lock().await;
    assert_eq!(requests.len(), 2);
    assert!(
        !requests[0]
            .extra
            .as_ref()
            .unwrap()
            .fields
            .contains_key("conversation_id"),
        "anonymous requests must not create native per-conversation state"
    );
    assert_eq!(
        requests[1].extra.as_ref().unwrap().fields["conversation_id"].kind,
        Some(prost_types::value::Kind::StringValue(
            "real-session".to_string()
        ))
    );
}

#[tokio::test]
async fn cleanup_cancels_a_hung_load_poll() {
    use std::collections::HashMap;

    use dynamo_backend_common::metrics::{ComponentGauges, EngineMetrics, TestHierarchy};
    use dynamo_backend_common::{MetricsCtx, SnapshotPublisher};

    let service = FakeTrtllm::default();
    service.kv_routing.store(true, Ordering::SeqCst);
    let server = FakeServer::start(service.clone()).await;
    let engine = engine_with_kv_routing(&server.endpoint);
    engine.start(0).await.expect("start with KV routing");

    let metrics = EngineMetrics::from_hierarchy(TestHierarchy::new());
    let mut bindings = engine
        .setup_metrics(MetricsCtx {
            model: "test-model",
            component: "test-component",
            model_load_time_seconds: 0.0,
            metrics: &metrics,
        })
        .await
        .expect("set up metrics");
    let gauges = Arc::new(ComponentGauges::new(&metrics, &[0]).expect("component gauges"));
    let publisher = Arc::new(SnapshotPublisher::new(gauges, HashMap::new()));
    service.hang_load.store(true, Ordering::SeqCst);
    bindings
        .on_publisher_ready
        .take()
        .expect("metrics publisher callback")(publisher)
    .expect("start metrics publisher");
    tokio::time::sleep(Duration::from_millis(150)).await;

    tokio::time::timeout(Duration::from_millis(500), engine.cleanup())
        .await
        .expect("cleanup must cancel the in-flight GetLoad")
        .expect("cleanup succeeds");
}

#[tokio::test]
async fn stale_load_withdraws_worker_without_node_metadata() {
    use std::collections::HashMap;

    use dynamo_backend_common::metrics::{ComponentGauges, EngineMetrics, TestHierarchy};
    use dynamo_backend_common::{MetricsCtx, SnapshotPublisher};

    let service = FakeTrtllm::default();
    service.kv_routing.store(true, Ordering::SeqCst);
    let server = FakeServer::start(service.clone()).await;
    let engine = engine_with_kv_routing(&server.endpoint);
    engine.start(0).await.expect("start with KV routing");

    let metrics = EngineMetrics::from_hierarchy(TestHierarchy::new());
    let mut bindings = engine
        .setup_metrics(MetricsCtx {
            model: "test-model",
            component: "test-component",
            model_load_time_seconds: 0.0,
            metrics: &metrics,
        })
        .await
        .expect("set up metrics");
    let gauges = Arc::new(ComponentGauges::new(&metrics, &[0]).expect("component gauges"));
    let publisher = Arc::new(SnapshotPublisher::new(gauges, HashMap::new()));
    // Polls fail at once rather than hang, so several finish within the limit:
    // failed polls must not refresh the deadline.
    service.disable_load.store(true, Ordering::SeqCst);
    bindings
        .on_publisher_ready
        .take()
        .expect("metrics publisher callback")(publisher)
    .expect("start metrics publisher");
    // This legacy server has no node metadata: load health must still be supervised.
    let error = tokio::time::timeout(Duration::from_secs(5), engine.engine_lost())
        .await
        .expect("bounded load staleness");
    assert!(
        error
            .to_string()
            .contains("Routing load remained unavailable")
    );

    tokio::time::timeout(Duration::from_millis(500), engine.cleanup())
        .await
        .expect("bounded cleanup")
        .expect("cleanup succeeds");
}

#[tokio::test]
async fn discovery_keeps_events_load_and_dp_targeting_independent() {
    use dynamo_backend_common::MetricsCtx;
    use dynamo_backend_common::metrics::{EngineMetrics, TestHierarchy};

    for events in [false, true] {
        for load in [false, true] {
            let service = FakeTrtllm::default();
            service.kv_routing.store(true, Ordering::SeqCst);
            service.dp_size.store(2, Ordering::SeqCst);
            service.disable_events.store(!events, Ordering::SeqCst);
            service.disable_load.store(!load, Ordering::SeqCst);
            let server = FakeServer::start(service).await;
            let engine = engine_with_kv_routing(&server.endpoint);
            engine
                .start(0)
                .await
                .expect("discover independently enabled capabilities");
            assert_eq!(
                engine.kv_event_sources().await.unwrap().len(),
                if events { 2 } else { 0 }
            );

            let metrics = EngineMetrics::from_hierarchy(TestHierarchy::new());
            let bindings = engine
                .setup_metrics(MetricsCtx {
                    model: "test-model",
                    component: "test-component",
                    model_load_time_seconds: 0.0,
                    metrics: &metrics,
                })
                .await
                .unwrap();
            assert_eq!(bindings.on_publisher_ready.is_some(), load);
            assert_eq!(bindings.dp_ranks.len(), if load { 2 } else { 0 });

            let mut req = request();
            req.routing = Some(dynamo_backend_common::engine::RoutingHints {
                dp_rank: Some(1),
                ..Default::default()
            });
            collect(&engine, req).await;
            assert_eq!(
                server.service.target_dp_ranks.lock().await.as_slice(),
                [Some("1".to_string())]
            );
            engine.cleanup().await.unwrap();
        }
    }
}

/// Drives `monitor` until `observed` holds; the monitor must not finish first.
/// The timeout only bounds a failure.
async fn drive_monitor_until<T: std::fmt::Debug>(
    monitor: &mut (impl Future<Output = T> + Unpin),
    what: &str,
    observed: impl Fn() -> bool,
) {
    let wait = async {
        while !observed() {
            tokio::select! {
                result = &mut *monitor => panic!("worker withdrew before {what}: {result:?}"),
                () = tokio::time::sleep(Duration::from_millis(1)) => {}
            }
        }
    };
    tokio::time::timeout(Duration::from_secs(10), wait)
        .await
        .unwrap_or_else(|_| panic!("timed out waiting for {what}"));
}

#[tokio::test]
async fn leader_monitor_rejects_restarted_native_engine() {
    let service = FakeTrtllm::default();
    service.kv_routing.store(true, Ordering::SeqCst);
    *service.node_metadata.lock().await = Some(crate::node::NodeMetadata {
        version: 1,
        engine_id: "original".into(),
        node_id: "leader".into(),
        leader: true,
        node_count: 1,
        kv_block_size: 32,
        local_dp_ranks: vec![0],
        source_owners: [(0, "leader".into())].into(),
    });
    let server = FakeServer::start(service.clone()).await;
    // The poll timeout outlasts the recovery limit, so a metadata RPC that times
    // out withdraws the worker instead of passing as a handled status.
    let supervision = RoutingSupervision::default();
    assert!(supervision.metadata_poll_timeout > supervision.metadata_recovery_limit);
    let engine = engine_with_kv_routing(&server.endpoint);
    engine.start(0).await.expect("start original engine");
    let errors = || service.metadata_errors_served.load(Ordering::SeqCst);
    let healthy_polls = || service.kv_sources_served.load(Ordering::SeqCst);
    let monitor = engine.engine_lost();
    tokio::pin!(monitor);
    // Stay healthy past the recovery limit, which withdraws a monitor that
    // does not reset its deadline on a successful poll.
    let polls = healthy_polls();
    drive_monitor_until(&mut monitor, "a healthy poll", || healthy_polls() > polls).await;
    let healthy_since = tokio::time::Instant::now();
    drive_monitor_until(&mut monitor, "the recovery limit", || {
        healthy_since.elapsed() > supervision.metadata_recovery_limit
    })
    .await;
    // Either metadata RPC may transiently reject work without withdrawing the
    // unchanged engine. A second injected error shows the monitor received the
    // first and kept polling.
    for (rpc, failure) in [
        ("GetServerInfo", &service.server_info_error),
        ("GetKvEventSources", &service.kv_sources_error),
    ] {
        for code in [tonic::Code::Unavailable, tonic::Code::ResourceExhausted] {
            let served = errors();
            *failure.lock().await = Some(code);
            drive_monitor_until(
                &mut monitor,
                &format!("a retry after {rpc} {code:?}"),
                || errors() >= served + 2,
            )
            .await;
            *failure.lock().await = None;
            let polls = healthy_polls();
            drive_monitor_until(
                &mut monitor,
                &format!("recovery from {rpc} {code:?}"),
                || healthy_polls() > polls,
            )
            .await;
        }
    }
    // Recovery must not suppress actual identity changes.
    service
        .node_metadata
        .lock()
        .await
        .as_mut()
        .unwrap()
        .engine_id = "restarted".into();
    let error = tokio::time::timeout(Duration::from_secs(5), &mut monitor)
        .await
        .expect("detect changed incarnation");
    assert!(error.to_string().contains("Local engine changed"));
}

#[tokio::test]
async fn follower_shutdown_cancels_initial_reconnect() {
    use dynamo_runtime::distributed::DistributedConfig;
    use dynamo_runtime::{DistributedRuntime, Runtime};
    use tokio_util::sync::CancellationToken;

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let options = TrtllmEngineOptions::new(
        GrpcEndpoint::parse(
            &format!("http://{}", listener.local_addr().unwrap()),
            "--grpc-endpoint",
        )
        .unwrap(),
        "model-source".to_string(),
    );
    let drt = DistributedRuntime::new(
        Runtime::from_current().unwrap(),
        DistributedConfig::process_local(),
    )
    .await
    .unwrap();
    let node = crate::node::NodeMetadata {
        version: 1,
        engine_id: "engine".into(),
        node_id: "follower".into(),
        leader: false,
        node_count: 2,
        kv_block_size: 32,
        local_dp_ranks: vec![],
        source_owners: Default::default(),
    };
    let cancel = CancellationToken::new();
    let relay = crate::headless::relay(
        drt,
        options,
        node,
        cancel.clone(),
        RoutingSupervision::default(),
    );
    tokio::pin!(relay);
    let (socket, _) = tokio::time::timeout(Duration::from_secs(2), async {
        tokio::select! {
            connection = listener.accept() => connection.unwrap(),
            result = &mut relay => panic!("relay ended before reconnect: {result:?}"),
        }
    })
    .await
    .expect("follower never attempted reconnect");
    cancel.cancel();
    tokio::time::timeout(Duration::from_secs(1), relay)
        .await
        .expect("follower must stop promptly")
        .expect("clean cancellation");
    drop(socket);
}

#[tokio::test]
async fn sustained_metadata_outage_withdraws_worker() {
    let service = FakeTrtllm::default();
    service.kv_routing.store(true, Ordering::SeqCst);
    *service.node_metadata.lock().await = Some(crate::node::NodeMetadata {
        version: 1,
        engine_id: "original".into(),
        node_id: "leader".into(),
        leader: true,
        node_count: 1,
        kv_block_size: 32,
        local_dp_ranks: vec![0],
        source_owners: [(0, "leader".into())].into(),
    });
    let server = FakeServer::start(service.clone()).await;
    let engine = engine_with_kv_routing(&server.endpoint);
    engine.start(0).await.expect("start original engine");
    *service.kv_sources_error.lock().await = Some(tonic::Code::ResourceExhausted);
    let error = tokio::time::timeout(Duration::from_secs(5), engine.engine_lost())
        .await
        .expect("bounded metadata recovery");
    assert!(
        error
            .to_string()
            .contains("Native metadata remained unavailable")
    );
}
