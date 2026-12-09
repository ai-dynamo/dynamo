// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{collections::HashSet, sync::Arc};

use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use super::PushRouter;
use crate::{
    component::{Endpoint, Instance},
    discovery::EndpointInstanceId,
    engine::{AsyncEngine, Data},
    error::{DynamoError, ErrorType},
    pipeline::{
        AddressedPushRouter, AddressedRequest, Error, ManyIn, ManyOut, SingleIn, StreamingDispatch,
    },
    protocols::maybe_error::MaybeError,
};

#[derive(Clone, Copy)]
pub(super) enum TransportFallback<'a> {
    Allow,
    Deny,
    Within(&'a HashSet<u64>),
}

pub(super) async fn addressed_router(
    endpoint: &Endpoint,
) -> anyhow::Result<Arc<AddressedPushRouter>> {
    AddressedPushRouter::from_runtime_provider(endpoint).await
}

/// The default final hop: the request plane, except for instances that
/// advertise `TransportType::Direct`, which go to the dispatch registered with
/// [`DistributedRuntime::register_direct_dispatch`](crate::DistributedRuntime::register_direct_dispatch).
pub(super) struct TransportDispatch<T, U> {
    pub(super) request_plane: Arc<AddressedPushRouter>,
    pub(super) drt: crate::DistributedRuntime,
    /// The registered direct dispatch, cached on first use so the request path
    /// does not take the registry lock. A miss is not cached, so a dispatch
    /// registered after this router is built is still found.
    pub(super) direct: std::sync::OnceLock<Arc<dyn StreamingDispatch<T, U>>>,
}

impl<T, U> TransportDispatch<T, U>
where
    T: Data + Serialize,
    U: Data + for<'de> Deserialize<'de> + MaybeError,
{
    /// A missing registration is a process misconfiguration, not a worker
    /// fault: `Internal` fails the request without reporting the worker down.
    fn direct(&self, instance_id: u64) -> Result<&Arc<dyn StreamingDispatch<T, U>>, Error> {
        if let Some(dispatch) = self.direct.get() {
            return Ok(dispatch);
        }
        let dispatch = self.drt.direct_dispatch::<T, U>().ok_or_else(|| {
            DynamoError::builder()
                .error_type(ErrorType::Internal)
                .message(format!(
                    "instance {instance_id} is reached directly, but no direct dispatch is registered"
                ))
                .build()
        })?;
        Ok(self.direct.get_or_init(|| dispatch))
    }
}

fn is_direct(instance: &Instance) -> bool {
    matches!(
        instance.transport,
        crate::component::TransportType::Direct(_)
    )
}

#[async_trait]
impl<T, U> StreamingDispatch<T, U> for TransportDispatch<T, U>
where
    T: Data + Serialize,
    U: Data + for<'de> Deserialize<'de> + MaybeError,
{
    async fn generate(&self, request: SingleIn<AddressedRequest<T>>) -> Result<ManyOut<U>, Error> {
        match request.instance().filter(|instance| is_direct(instance)) {
            Some(instance) => self.direct(instance.id())?.generate(request).await,
            // Call what the request plane's own `StreamingDispatch` impl
            // forwards to, here and in `generate_bidirectional`: going through
            // that impl would box one more future per request.
            None => {
                AsyncEngine::<SingleIn<AddressedRequest<T>>, ManyOut<U>, Error>::generate(
                    self.request_plane.as_ref(),
                    request,
                )
                .await
            }
        }
    }

    async fn generate_bidirectional(
        &self,
        instance: Instance,
        address: String,
        input: ManyIn<T>,
    ) -> Result<ManyOut<U>, Error> {
        if is_direct(&instance) {
            self.direct(instance.id())?
                .generate_bidirectional(instance, address, input)
                .await
        } else {
            self.request_plane
                .dispatch_bidirectional(instance, address, input)
                .await
        }
    }

    // The hooks notify every registered direct dispatch, not only the one for
    // `T` and `U`: an endpoint has one instance watcher, which runs through the
    // first router built for it, and routers of other types reach that endpoint.
    async fn on_instance_removed(&self, id: &EndpointInstanceId) {
        StreamingDispatch::<T, U>::on_instance_removed(self.request_plane.as_ref(), id).await;
        for direct in self.drt.direct_dispatch_entries() {
            direct.on_instance_removed(id).await;
        }
    }

    async fn on_instance_added(&self, id: &EndpointInstanceId) {
        StreamingDispatch::<T, U>::on_instance_added(self.request_plane.as_ref(), id).await;
        for direct in self.drt.direct_dispatch_entries() {
            direct.on_instance_added(id).await;
        }
    }
}

impl<T, U> PushRouter<T, U>
where
    T: Data + Serialize,
    U: Data + for<'de> Deserialize<'de> + MaybeError,
{
    /// Resolve `(instance_id, address, transport_kind_label, Instance)` for
    /// the selected worker. If that worker has disappeared, apply the caller's
    /// fallback policy. `CannotConnect` is returned when fallback is forbidden
    /// or when a selected fallback disappears before its transport can be
    /// resolved.
    pub(super) fn resolve_transport(
        &self,
        instance_id: u64,
        fallback: TransportFallback<'_>,
    ) -> anyhow::Result<(u64, String, &'static str, Instance)> {
        use crate::component::TransportType;

        let lookup = |id: u64| {
            self.client.instance_by_id(id).map(|instance| {
                let (addr, kind) = match &instance.transport {
                    TransportType::Tcp(tcp_endpoint) => {
                        (tcp_endpoint.clone(), "transport.tcp.request")
                    }
                    TransportType::Nats(subject) => (subject.clone(), "transport.nats.request"),
                    TransportType::Direct(endpoint) => {
                        (endpoint.clone(), "transport.direct.request")
                    }
                };
                (addr, kind, instance)
            })
        };

        if let Some((addr, kind, inst)) = lookup(instance_id) {
            return Ok((instance_id, addr, kind, inst));
        }
        let allowed_fallback = match fallback {
            TransportFallback::Allow => None,
            TransportFallback::Deny => {
                return Err(DynamoError::builder()
                    .error_type(ErrorType::CannotConnect)
                    .message(format!(
                        "instance_id={instance_id} not found for endpoint {}",
                        self.client.endpoint.id()
                    ))
                    .build()
                    .into());
            }
            TransportFallback::Within(allowed) => Some(allowed),
        };

        let routing_instances = self.client.routing_instances();
        let fallback_id = routing_instances.free_ids().iter().copied().find(|&id| {
            id != instance_id && allowed_fallback.is_none_or(|allowed| allowed.contains(&id))
        });
        match fallback_id {
            Some(id) => {
                tracing::warn!(
                    original_instance = instance_id,
                    fallback_instance = id,
                    "Instance disappeared during routing, reselecting"
                );
                let (addr, kind, inst) = lookup(id).ok_or_else(|| {
                    DynamoError::builder()
                        .error_type(ErrorType::CannotConnect)
                        .message(format!(
                            "Fallback instance {} also not found for endpoint {}",
                            id,
                            self.client.endpoint.id()
                        ))
                        .build()
                })?;
                Ok((id, addr, kind, inst))
            }
            // The selected instance vanished from discovery and no permitted
            // fallback is free. Typed rather than a bare `anyhow!` so
            // `error_type_from_chain` (route spans) and the frontend's status
            // mapping see a real category instead of `unknown`/500.
            //
            // Uniformly `Unavailable`, not a pool-state split: reaching here
            // means *this request's* worker is gone, which is a discovery fact,
            // and `transport_resolution_precedes_stale_overload_check` requires
            // that a vanished instance is never redressed as overload. Nor
            // `CannotConnect`, which stays the signature of exact dispatch
            // (`TransportFallback::Deny`) and must remain distinguishable from a
            // fallback-enabled failure.
            None => Err(DynamoError::builder()
                .error_type(ErrorType::Unavailable)
                .message(format!(
                    "Instance {} not found and no other instances available for endpoint {}",
                    instance_id,
                    self.client.endpoint.id()
                ))
                .build()
                .into()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio_stream::StreamExt;

    use crate::{
        DistributedRuntime, Runtime,
        distributed::DistributedConfig,
        error::match_error_chain,
        pipeline::{
            RequestStream,
            context::Context,
            network::egress::{
                push_router::{
                    PushRouterOptions, RouterMode,
                    fault_detection::is_inhibited,
                    test_support::{RecordingDispatch, TestResponse, poll_until, test_selectors},
                },
                route_span,
            },
        },
    };

    fn assert_cannot_connect(error: &anyhow::Error) {
        assert!(
            match_error_chain(error.as_ref(), &[ErrorType::CannotConnect], &[]),
            "expected CannotConnect error, got: {error}"
        );
        assert!(
            !match_error_chain(error.as_ref(), &[ErrorType::ResourceExhausted], &[]),
            "CannotConnect failure must not be masked as ResourceExhausted: {error}"
        );
    }

    fn assert_not_cannot_connect(error: &anyhow::Error) {
        assert!(
            !match_error_chain(error.as_ref(), &[ErrorType::CannotConnect], &[]),
            "fallback-enabled failure must preserve its existing error semantics: {error}"
        );
    }

    /// The no-permitted-fallback path must carry a typed `Unavailable`, not a
    /// bare `anyhow!`. Asserted through `error_type_from_chain` because that is
    /// what route spans and the frontend's 503 mapping actually call: an
    /// untyped error classifies as `Unknown` there and is exported as
    /// `error.type=unknown` / HTTP 500.
    fn assert_unavailable(error: &anyhow::Error) {
        assert_eq!(
            route_span::error_type_from_chain(error.as_ref()),
            ErrorType::Unavailable,
            "no-permitted-fallback failure must be typed Unavailable, got: {error}"
        );
        assert_not_cannot_connect(error);
    }

    /// Register this runtime's own instance of `endpoint` as one reached directly.
    async fn register_direct_instance(drt: &DistributedRuntime, endpoint: &Endpoint) {
        let id = endpoint.id();
        drt.discovery()
            .register(crate::discovery::DiscoverySpec::Endpoint {
                namespace: id.namespace,
                component: id.component,
                endpoint: id.name,
                transport: crate::component::TransportType::Direct(
                    "http://engine:30001".to_string(),
                ),
                device_type: None,
                request_plane_codec: None,
            })
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn transport_resolution_precedes_stale_overload_check() {
        let rt = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let endpoint = drt
            .namespace("test_transport_precedes_stale_overload".to_string())
            .unwrap()
            .component("test_component".to_string())
            .unwrap()
            .endpoint("test_endpoint".to_string());
        let client = endpoint.client().await.unwrap();
        let stale_id = 99999;
        client.override_instance_avail(vec![stale_id]);
        client.set_overloaded_instances(&[stale_id]);
        let router = PushRouter::<u64, TestResponse>::for_test(client, RouterMode::RoundRobin)
            .await
            .unwrap();

        let unary_error = router
            .direct(SingleIn::new(42), stale_id)
            .await
            .unwrap_err();
        assert_cannot_connect(&unary_error);

        let input: ManyIn<u64> =
            Context::new(RequestStream::new(Box::pin(tokio_stream::iter(vec![1u64]))));
        let bidirectional_error = router
            .bidirectional_dispatch(stale_id, input, None)
            .await
            .unwrap_err();
        assert_not_cannot_connect(&bidirectional_error);
        assert!(
            !match_error_chain(
                bidirectional_error.as_ref(),
                &[ErrorType::ResourceExhausted],
                &[]
            ),
            "transport resolution must precede the stale overload check: {bidirectional_error}"
        );

        rt.shutdown();
    }

    /// When the router selects an instance that has deregistered between selection
    /// and transport resolution, it should fall back to another available instance
    /// rather than returning a 500 error.
    #[tokio::test]
    async fn transport_resolution_falls_back_when_selected_instance_disappears() {
        let rt = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let ns = drt
            .namespace("test_transport_fallback".to_string())
            .unwrap();
        let component = ns.component("test_component".to_string()).unwrap();
        let endpoint = component.endpoint("test_endpoint".to_string());
        let client = endpoint.client().await.unwrap();

        // Register one real instance so it appears in instance_source.
        endpoint.register_endpoint_instance().await.unwrap();
        client.wait_for_instances().await.unwrap();

        let real_id = client.instance_ids()[0];

        // Inject a stale ID into instance_avail that does NOT exist in
        // instance_source. This simulates the race window where an instance
        // deregistered after selection but before transport resolution.
        let stale_id = real_id + 1000;
        client.override_instance_avail(vec![stale_id, real_id]);

        let router =
            PushRouter::<u64, TestResponse>::for_test(client.clone(), RouterMode::RoundRobin)
                .await
                .unwrap();

        // Exercise transport resolution directly. Sending a request to this
        // registration would wait forever because the test intentionally has
        // no worker handler.
        let (resolved_id, _, _, _) = router
            .resolve_transport(stale_id, TransportFallback::Allow)
            .expect("normal routing should fall back from a stale worker");
        assert_eq!(resolved_id, real_id);

        rt.shutdown();
    }

    /// When no instances are available at all (both primary and fallback),
    /// the router should return a clear error.
    #[tokio::test]
    async fn transport_resolution_errors_when_no_instances_available() {
        let rt = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let ns = drt
            .namespace("test_transport_no_fallback".to_string())
            .unwrap();
        let component = ns.component("test_component".to_string()).unwrap();
        let endpoint = component.endpoint("test_endpoint".to_string());
        // Freeze `monitor_instance_source` before staging routing state. That
        // task reconciles `routable_ids` back to the real discovered set on
        // every discovery change *and* every `reconcile_interval` (5s by
        // default), so it silently undoes `override_instance_avail` mid-test.
        // Cancelling before registration means the only writer left is this
        // test. Safe because `wait_for_instances` reads `instance_source`
        // directly rather than the reconciled routing snapshot.
        let monitor = tokio_util::sync::CancellationToken::new();
        let client = endpoint
            .client_with_cancellation(monitor.clone())
            .await
            .unwrap();
        monitor.cancel();

        // Register an instance so we can create the router (needs transport setup).
        endpoint.register_endpoint_instance().await.unwrap();
        client.wait_for_instances().await.unwrap();

        let router =
            PushRouter::<u64, TestResponse>::for_test(client.clone(), RouterMode::RoundRobin)
                .await
                .unwrap();

        // Override avail to contain only a stale ID with no real backing
        // instance AND no other available fallback.
        let stale_id = 99999;
        client.override_instance_avail(vec![stale_id]);

        let request = SingleIn::new(42u64);
        let result = router.generate(request).await;

        assert!(result.is_err());
        let error = result.unwrap_err();
        assert_unavailable(&error);
        let msg = error.to_string();
        assert!(
            msg.contains("not found") && msg.contains("no other instances available"),
            "Expected clear error about missing instance with no fallback, got: {msg}"
        );

        rt.shutdown();
    }

    #[tokio::test]
    async fn transport_resolution_honors_fallback_policy() {
        let rt = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let ns = drt
            .namespace("test_exact_transport_no_fallback".to_string())
            .unwrap();
        let component = ns.component("test_component".to_string()).unwrap();
        let endpoint = component.endpoint("test_endpoint".to_string());
        // Freeze `monitor_instance_source` before staging routing state. That
        // task reconciles `routable_ids` back to the real discovered set on
        // every discovery change *and* every `reconcile_interval` (5s by
        // default), so it silently undoes `override_instance_avail` mid-test.
        // Cancelling before registration means the only writer left is this
        // test. Safe because `wait_for_instances` reads `instance_source`
        // directly rather than the reconciled routing snapshot.
        let monitor = tokio_util::sync::CancellationToken::new();
        let client = endpoint
            .client_with_cancellation(monitor.clone())
            .await
            .unwrap();
        monitor.cancel();
        endpoint.register_endpoint_instance().await.unwrap();
        let instances = client.wait_for_instances().await.unwrap();
        let real_id = instances[0].id();

        let router =
            PushRouter::<u64, TestResponse>::for_test(client.clone(), RouterMode::RoundRobin)
                .await
                .unwrap();
        let stale_id = real_id.wrapping_add(1);
        client.override_instance_avail(vec![stale_id, real_id]);

        assert!(
            router
                .resolve_transport(stale_id, TransportFallback::Allow)
                .is_ok(),
            "normal dispatch should preserve transport fallback"
        );
        let allowed = HashSet::from([real_id]);
        assert!(
            router
                .resolve_transport(stale_id, TransportFallback::Within(&allowed))
                .is_ok(),
            "constrained dispatch should fall back within the allowed worker set"
        );
        let disallowed = HashSet::new();
        let disallowed_error = router
            .resolve_transport(stale_id, TransportFallback::Within(&disallowed))
            .unwrap_err();
        assert_unavailable(&disallowed_error);

        let exact_error = router
            .resolve_transport(stale_id, TransportFallback::Deny)
            .unwrap_err();
        assert_cannot_connect(&exact_error);

        let second_stale_id = stale_id.wrapping_add(1);
        client.override_instance_avail(vec![stale_id, second_stale_id]);
        let stale_fallback_error = router
            .resolve_transport(stale_id, TransportFallback::Allow)
            .unwrap_err();
        assert_cannot_connect(&stale_fallback_error);
        assert!(
            stale_fallback_error
                .to_string()
                .contains("Fallback instance"),
            "expected fallback lookup failure, got: {stale_fallback_error}"
        );
        rt.shutdown();
    }

    /// The transport seam must deliver to a caller-supplied `StreamingDispatch`:
    /// unary and bidirectional requests arrive with the selected address and
    /// instance, and discovery removal/re-addition reach its lifecycle hooks.
    #[tokio::test]
    async fn from_client_with_dispatch_delivers_requests_and_lifecycle() {
        let rt = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let endpoint = drt
            .namespace("test_dispatch_seam".to_string())
            .unwrap()
            .component("test_component".to_string())
            .unwrap()
            .endpoint("test_endpoint".to_string());
        let client = endpoint.client().await.unwrap();

        endpoint.register_endpoint_instance().await.unwrap();
        let instance_id = client.wait_for_instances().await.unwrap()[0].id();

        let dispatch = Arc::new(RecordingDispatch::default());
        let router = PushRouter::<u64, TestResponse>::from_client_with_options(
            client.clone(),
            RouterMode::RoundRobin,
            PushRouterOptions {
                selectors: Some(test_selectors()),
                dispatch: Some(dispatch.clone()),
                ..PushRouterOptions::default()
            },
        )
        .await
        .unwrap();

        // Unary hop reaches the supplied dispatch with the selected worker.
        let mut stream = router.generate(SingleIn::new(42u64)).await.unwrap();
        while stream.next().await.is_some() {}
        {
            let unary = dispatch.unary.lock().unwrap();
            assert_eq!(unary.len(), 1, "one unary dispatch expected");
            let (payload, address, dispatched) = &unary[0];
            assert_eq!(*payload, 42);
            assert_eq!(*dispatched, Some(instance_id));
            assert!(!address.is_empty(), "selected transport address expected");
        }

        // Bidirectional hop reaches the supplied dispatch with the same worker.
        let input: ManyIn<u64> =
            Context::new(RequestStream::new(Box::pin(tokio_stream::iter(vec![
                1u64, 2u64,
            ]))));
        let mut stream = router.generate(input).await.unwrap();
        while stream.next().await.is_some() {}
        {
            let bidi = dispatch.bidi.lock().unwrap();
            assert_eq!(bidi.len(), 1, "one bidirectional dispatch expected");
            assert_eq!(bidi[0].1, instance_id);
            assert!(!bidi[0].0.is_empty());
        }

        // Gate on the initial-snapshot add before mutating discovery: this both
        // asserts on_instance_added is delivered and guarantees the watcher is
        // subscribed, so the removal broadcast can't race ahead of it.
        assert!(
            poll_until(|| dispatch.added.lock().unwrap().contains(&instance_id)).await,
            "on_instance_added (initial snapshot) not delivered to the supplied dispatch"
        );

        endpoint.unregister_endpoint_instance().await.unwrap();
        assert!(
            poll_until(|| dispatch.removed.lock().unwrap().contains(&instance_id)).await,
            "on_instance_removed not delivered to the supplied dispatch"
        );

        // A fresh add after re-registration must also reach the hook.
        let adds_before = dispatch.added.lock().unwrap().len();
        endpoint.register_endpoint_instance().await.unwrap();
        assert!(
            poll_until(|| dispatch.added.lock().unwrap().len() > adds_before).await,
            "on_instance_added (re-registration) not delivered to the supplied dispatch"
        );

        rt.shutdown();
    }

    /// A router built without a dispatch reaches direct instances through the
    /// runtime's registered direct dispatch, with its lifecycle hooks.
    #[tokio::test]
    async fn direct_instances_use_the_registered_direct_dispatch() {
        let rt = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let endpoint = drt
            .namespace("test_direct_dispatch".to_string())
            .unwrap()
            .component("test_component".to_string())
            .unwrap()
            .endpoint("test_endpoint".to_string());
        let client = endpoint.client().await.unwrap();
        register_direct_instance(&drt, &endpoint).await;
        let instance_id = client.wait_for_instances().await.unwrap()[0].id();

        let dispatch = Arc::new(RecordingDispatch::default());
        drt.register_direct_dispatch::<u64, TestResponse>(dispatch.clone())
            .unwrap();
        assert!(
            drt.register_direct_dispatch::<u64, TestResponse>(dispatch.clone())
                .is_err(),
            "a second direct dispatch for the same types must be refused"
        );
        let router = PushRouter::<u64, TestResponse>::from_client_with_options(
            client.clone(),
            RouterMode::RoundRobin,
            PushRouterOptions {
                selectors: Some(test_selectors()),
                ..PushRouterOptions::default()
            },
        )
        .await
        .unwrap();

        let mut stream = router.generate(SingleIn::new(7u64)).await.unwrap();
        while stream.next().await.is_some() {}
        {
            let unary = dispatch.unary.lock().unwrap();
            assert_eq!(unary.len(), 1, "one unary dispatch expected");
            assert_eq!(unary[0].0, 7);
            assert_eq!(unary[0].1, "http://engine:30001");
            assert_eq!(unary[0].2, Some(instance_id));
        }

        let input: ManyIn<u64> =
            Context::new(RequestStream::new(Box::pin(tokio_stream::iter(vec![
                1u64, 2u64,
            ]))));
        let mut stream = router.generate(input).await.unwrap();
        while stream.next().await.is_some() {}
        assert_eq!(
            dispatch.bidi.lock().unwrap()[..],
            [("http://engine:30001".to_string(), instance_id)]
        );

        assert!(
            poll_until(|| dispatch.added.lock().unwrap().contains(&instance_id)).await,
            "on_instance_added not delivered to the direct dispatch"
        );
        drt.discovery()
            .unregister(crate::discovery::DiscoveryInstance::Endpoint(
                client.wait_for_instances().await.unwrap()[0].clone(),
            ))
            .await
            .unwrap();
        assert!(
            poll_until(|| dispatch.removed.lock().unwrap().contains(&instance_id)).await,
            "on_instance_removed not delivered to the direct dispatch"
        );

        rt.shutdown();
    }

    /// A direct instance with no registered direct dispatch fails the request
    /// as `Internal` and is not reported down. The router does not cache that
    /// miss: once a dispatch is registered, the same router reaches it.
    #[tokio::test]
    async fn direct_instances_fail_internal_until_a_dispatch_is_registered() {
        let rt = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let endpoint = drt
            .namespace("test_direct_dispatch_missing".to_string())
            .unwrap()
            .component("test_component".to_string())
            .unwrap()
            .endpoint("test_endpoint".to_string());
        let client = endpoint.client().await.unwrap();
        register_direct_instance(&drt, &endpoint).await;
        let instance_id = client.wait_for_instances().await.unwrap()[0].id();

        let router = PushRouter::<u64, TestResponse>::from_client_with_options(
            client.clone(),
            RouterMode::RoundRobin,
            PushRouterOptions {
                selectors: Some(test_selectors()),
                ..PushRouterOptions::default()
            },
        )
        .await
        .unwrap();
        let Err(error) = router.generate(SingleIn::new(1u64)).await else {
            panic!("no dispatch is registered for direct instances");
        };
        assert!(
            match_error_chain(error.as_ref(), &[ErrorType::Internal], &[]),
            "{error}"
        );
        assert!(!is_inhibited(error.as_ref()), "{error}");
        assert_eq!(
            client.instance_ids_avail().len(),
            1,
            "a missing registration must not report the worker down"
        );

        let dispatch = Arc::new(RecordingDispatch::default());
        drt.register_direct_dispatch::<u64, TestResponse>(dispatch.clone())
            .unwrap();
        let mut stream = router.generate(SingleIn::new(2u64)).await.unwrap();
        while stream.next().await.is_some() {}
        assert_eq!(
            dispatch.unary.lock().unwrap()[..],
            [(2, "http://engine:30001".to_string(), Some(instance_id))],
            "a dispatch registered after the router missed it must be found"
        );

        rt.shutdown();
    }

    /// An endpoint has one instance watcher, driven through the first router
    /// built for it. Its events must also reach the direct dispatch of a router
    /// with other request and response types on that endpoint.
    #[tokio::test]
    async fn instance_events_reach_the_direct_dispatch_of_every_type_pair() {
        let rt = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let endpoint = drt
            .namespace("test_direct_dispatch_type_pairs".to_string())
            .unwrap()
            .component("test_component".to_string())
            .unwrap()
            .endpoint("test_endpoint".to_string());
        let client = endpoint.client().await.unwrap();

        let first = Arc::new(RecordingDispatch::default());
        let second = Arc::new(RecordingDispatch::default());
        drt.register_direct_dispatch::<u64, TestResponse>(first.clone())
            .unwrap();
        drt.register_direct_dispatch::<u32, TestResponse>(second.clone())
            .unwrap();
        register_direct_instance(&drt, &endpoint).await;
        let instance = client.wait_for_instances().await.unwrap()[0].clone();
        let instance_id = instance.id();

        let _first_router = PushRouter::<u64, TestResponse>::from_client_with_options(
            client.clone(),
            RouterMode::RoundRobin,
            PushRouterOptions {
                selectors: Some(test_selectors()),
                ..PushRouterOptions::default()
            },
        )
        .await
        .unwrap();
        let second_router = PushRouter::<u32, TestResponse>::from_client_with_options(
            client.clone(),
            RouterMode::RoundRobin,
            PushRouterOptions {
                selectors: Some(test_selectors()),
                ..PushRouterOptions::default()
            },
        )
        .await
        .unwrap();

        let mut stream = second_router.generate(SingleIn::new(7u32)).await.unwrap();
        while stream.next().await.is_some() {}
        assert_eq!(
            second.unary.lock().unwrap()[..],
            [(7, "http://engine:30001".to_string(), Some(instance_id))]
        );

        for (name, dispatch) in [("first", &first), ("second", &second)] {
            assert!(
                poll_until(|| dispatch.added.lock().unwrap().contains(&instance_id)).await,
                "on_instance_added not delivered to the {name} router's direct dispatch"
            );
        }
        drt.discovery()
            .unregister(crate::discovery::DiscoveryInstance::Endpoint(instance))
            .await
            .unwrap();
        for (name, dispatch) in [("first", &first), ("second", &second)] {
            assert!(
                poll_until(|| dispatch.removed.lock().unwrap().contains(&instance_id)).await,
                "on_instance_removed not delivered to the {name} router's direct dispatch"
            );
        }

        rt.shutdown();
    }
}
