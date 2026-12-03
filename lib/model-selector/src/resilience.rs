// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Resilience decorator for any [`ModelSelector`]: bounded timeout, circuit
//! breaker, body-size guard, fallback policy, and atomic counters.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use tokio::time::Instant;

use crate::types::{
    ModelCatalogView, ModelSelectionDecision, ModelSelectionError, ModelSelectionOutcome,
    ModelSelectionRequest, ModelSelector, SelectorInputs, VirtualModel,
};

/// Default request-body size limit sent to a selector (2 MiB, matching
/// Switchyard's `switchyard-preproc` default).
pub const DEFAULT_MAX_BODY_BYTES: usize = 2 * 1024 * 1024;
/// Default selection deadline.
pub const DEFAULT_TIMEOUT: Duration = Duration::from_millis(500);

/// Consecutive-failure breaker configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BreakerConfig {
    /// Consecutive backend failures before the breaker opens.
    #[serde(default = "default_breaker_failures")]
    pub failures: u32,
    /// Cooldown before one probe request retests the selector.
    #[serde(default = "default_breaker_cooldown_ms")]
    pub cooldown_ms: u64,
}

fn default_breaker_failures() -> u32 {
    5
}

fn default_breaker_cooldown_ms() -> u64 {
    5_000
}

impl Default for BreakerConfig {
    fn default() -> Self {
        Self {
            failures: default_breaker_failures(),
            cooldown_ms: default_breaker_cooldown_ms(),
        }
    }
}

/// What [`ResilientModelSelector`] does when the underlying selector fails,
/// times out, has an open circuit breaker, or receives an oversized body.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "kebab-case")]
pub enum FailurePolicy {
    /// Propagate the error so the frontend returns 503 (or 413/4xx).
    #[default]
    FailClosed,
    /// Route to a configured fallback concrete model instead of failing the
    /// request. Explicit `Rejected` (4xx) errors still propagate.
    Fallback { model: String },
}

/// Operational guardrails applied uniformly across all selector implementations.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResilienceConfig {
    #[serde(default = "default_timeout_ms")]
    pub timeout_ms: u64,
    /// Maximum body size in bytes passed to selectors that require `BODY`.
    /// `None` disables the guard.
    #[serde(default = "default_max_body_bytes")]
    pub max_body_bytes: Option<usize>,
    #[serde(default)]
    pub breaker: BreakerConfig,
    #[serde(default)]
    pub on_failure: FailurePolicy,
}

fn default_timeout_ms() -> u64 {
    DEFAULT_TIMEOUT.as_millis() as u64
}

fn default_max_body_bytes() -> Option<usize> {
    Some(DEFAULT_MAX_BODY_BYTES)
}

impl Default for ResilienceConfig {
    fn default() -> Self {
        Self {
            timeout_ms: default_timeout_ms(),
            max_body_bytes: default_max_body_bytes(),
            breaker: BreakerConfig::default(),
            on_failure: FailurePolicy::FailClosed,
        }
    }
}

impl ResilienceConfig {
    pub fn timeout(&self) -> Duration {
        Duration::from_millis(self.timeout_ms.max(1))
    }
}

/// Cumulative counters incremented on the selection path. Frontends drain
/// these into their own Prometheus registries.
#[derive(Debug, Default)]
pub struct SelectorStats {
    pub selected: AtomicU64,
    pub fallbacks: AtomicU64,
    pub timeouts: AtomicU64,
    pub errors: AtomicU64,
    pub rejected: AtomicU64,
    pub breaker_open: AtomicU64,
    pub body_too_large: AtomicU64,
}

#[derive(Debug)]
struct BreakerState {
    generation: u64,
    failures: u32,
    open_until: Option<Instant>,
    probe_in_flight: bool,
}

struct Breaker {
    failures_threshold: u32,
    cooldown: Duration,
    state: Mutex<BreakerState>,
}

/// Tracks one admitted call against the breaker generation it entered under.
/// If dropped without resolving (for example, caller cancellation), an
/// in-flight half-open probe releases its exclusive slot so later requests can
/// probe again.
struct BreakerLease<'a> {
    breaker: &'a Breaker,
    generation: u64,
    is_probe: bool,
    resolved: bool,
}

impl Breaker {
    fn new(config: BreakerConfig) -> Self {
        Self {
            failures_threshold: config.failures.max(1),
            cooldown: Duration::from_millis(config.cooldown_ms.max(1)),
            state: Mutex::new(BreakerState {
                generation: 0,
                failures: 0,
                open_until: None,
                probe_in_flight: false,
            }),
        }
    }

    fn admit(&self) -> Option<BreakerLease<'_>> {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let Some(open_until) = state.open_until else {
            return Some(BreakerLease {
                breaker: self,
                generation: state.generation,
                is_probe: false,
                resolved: false,
            });
        };
        if state.probe_in_flight || Instant::now() < open_until {
            return None;
        }
        state.probe_in_flight = true;
        Some(BreakerLease {
            breaker: self,
            generation: state.generation,
            is_probe: true,
            resolved: false,
        })
    }
}

impl BreakerLease<'_> {
    fn record_success(mut self) {
        self.resolved = true;
        let mut state = self
            .breaker
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if self.is_probe {
            state.probe_in_flight = false;
        }
        // Only clear failures or close the circuit when this call belongs to
        // the current breaker generation; an older in-flight call must not
        // close a circuit that opened after it started.
        if state.generation == self.generation {
            state.failures = 0;
            if state.open_until.take().is_some() {
                state.generation = state.generation.wrapping_add(1);
            }
        }
    }

    fn record_failure(mut self) {
        self.resolved = true;
        let mut state = self
            .breaker
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if self.is_probe {
            state.probe_in_flight = false;
            state.open_until = Some(Instant::now() + self.breaker.cooldown);
            state.generation = state.generation.wrapping_add(1);
            return;
        }
        if state.generation != self.generation || state.open_until.is_some() {
            return;
        }
        state.failures = state.failures.saturating_add(1);
        if state.failures >= self.breaker.failures_threshold {
            state.open_until = Some(Instant::now() + self.breaker.cooldown);
            state.generation = state.generation.wrapping_add(1);
        }
    }

    /// A non-backend error (such as an explicit 4xx rejection or missing input):
    /// never counts as a backend failure, and if this call was the active
    /// half-open probe, proves the selector is responsive and restores normal
    /// admission.
    fn record_non_backend_error(mut self, selector_responded: bool) {
        self.resolved = true;
        if !self.is_probe {
            return;
        }
        let mut state = self
            .breaker
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        state.probe_in_flight = false;
        if selector_responded && state.generation == self.generation {
            state.failures = 0;
            state.open_until = None;
            state.generation = state.generation.wrapping_add(1);
        }
    }
}

impl Drop for BreakerLease<'_> {
    fn drop(&mut self) {
        if !self.resolved && self.is_probe {
            let mut state = self
                .breaker
                .state
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            state.probe_in_flight = false;
        }
    }
}

/// Wraps any [`ModelSelector`] with timeout, circuit breaker, body-size limit,
/// fallback policy, and observability counters.
pub struct ResilientModelSelector {
    inner: Arc<dyn ModelSelector>,
    config: ResilienceConfig,
    breaker: Breaker,
    stats: Arc<SelectorStats>,
}

impl ResilientModelSelector {
    pub fn new(inner: Arc<dyn ModelSelector>, config: ResilienceConfig) -> Self {
        Self::with_stats(inner, config, Arc::new(SelectorStats::default()))
    }

    pub fn with_stats(
        inner: Arc<dyn ModelSelector>,
        config: ResilienceConfig,
        stats: Arc<SelectorStats>,
    ) -> Self {
        let breaker = Breaker::new(config.breaker);
        Self {
            inner,
            config,
            breaker,
            stats,
        }
    }

    pub fn stats(&self) -> &Arc<SelectorStats> {
        &self.stats
    }

    fn handle_error(
        &self,
        error: ModelSelectionError,
    ) -> Result<ModelSelectionDecision, ModelSelectionError> {
        match &error {
            ModelSelectionError::Timeout(_) => {
                self.stats.timeouts.fetch_add(1, Ordering::Relaxed);
            }
            ModelSelectionError::CircuitOpen => {
                self.stats.breaker_open.fetch_add(1, Ordering::Relaxed);
            }
            ModelSelectionError::BodyTooLarge { .. } => {
                self.stats.body_too_large.fetch_add(1, Ordering::Relaxed);
            }
            ModelSelectionError::Rejected { .. } => {
                self.stats.rejected.fetch_add(1, Ordering::Relaxed);
                return Err(error);
            }
            ModelSelectionError::MissingInput(_)
            | ModelSelectionError::Unavailable(_)
            | ModelSelectionError::InvalidResponse(_)
            | ModelSelectionError::Internal(_) => {
                self.stats.errors.fetch_add(1, Ordering::Relaxed);
            }
        }

        match &self.config.on_failure {
            FailurePolicy::FailClosed => Err(error),
            FailurePolicy::Fallback { model } => {
                tracing::warn!(
                    selector = self.inner.name(),
                    error = %error,
                    fallback_model = %model,
                    "model selector failed; routing to fallback model"
                );
                self.stats.fallbacks.fetch_add(1, Ordering::Relaxed);
                Ok(ModelSelectionDecision::new(model.clone()))
            }
        }
    }
}

#[async_trait]
impl ModelSelector for ResilientModelSelector {
    fn name(&self) -> &str {
        self.inner.name()
    }

    fn virtual_models(&self) -> &[VirtualModel] {
        self.inner.virtual_models()
    }

    fn handles_model(&self, requested_model: &str) -> bool {
        self.inner.handles_model(requested_model)
    }

    fn required_inputs(&self) -> SelectorInputs {
        self.inner.required_inputs()
    }

    async fn select(
        &self,
        request: &ModelSelectionRequest<'_>,
        catalog: &dyn ModelCatalogView,
    ) -> Result<ModelSelectionDecision, ModelSelectionError> {
        if self.inner.required_inputs().contains(SelectorInputs::BODY)
            && let (Some(limit), Some(body)) = (self.config.max_body_bytes, request.raw_body)
            && body.len() > limit
        {
            return self.handle_error(ModelSelectionError::BodyTooLarge {
                size: body.len(),
                limit,
            });
        }

        let Some(lease) = self.breaker.admit() else {
            return self.handle_error(ModelSelectionError::CircuitOpen);
        };

        let timeout = self.config.timeout();
        let outcome = match tokio::time::timeout(timeout, self.inner.select(request, catalog)).await
        {
            Ok(result) => result,
            Err(_) => Err(ModelSelectionError::Timeout(timeout)),
        };

        match outcome {
            Ok(decision) => {
                lease.record_success();
                self.stats.selected.fetch_add(1, Ordering::Relaxed);
                Ok(decision)
            }
            Err(error) => {
                if error.counts_toward_breaker() {
                    lease.record_failure();
                } else {
                    let selector_responded = matches!(error, ModelSelectionError::Rejected { .. });
                    lease.record_non_backend_error(selector_responded);
                }
                self.handle_error(error)
            }
        }
    }

    async fn on_outcome(&self, outcome: ModelSelectionOutcome) {
        if self
            .inner
            .required_inputs()
            .contains(SelectorInputs::OUTCOME)
            && tokio::time::timeout(self.config.timeout(), self.inner.on_outcome(outcome))
                .await
                .is_err()
        {
            tracing::debug!(
                selector = self.inner.name(),
                "model selector outcome callback timed out"
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, AtomicUsize};

    use http::HeaderMap;
    use tokio::sync::Notify;

    use super::*;
    use crate::types::StaticCatalogView;

    struct FakeSelector {
        should_fail: AtomicBool,
        delay: Duration,
        reject: AtomicBool,
    }

    #[async_trait]
    impl ModelSelector for FakeSelector {
        fn name(&self) -> &str {
            "fake"
        }

        fn handles_model(&self, requested_model: &str) -> bool {
            requested_model == "auto"
        }

        async fn select(
            &self,
            _request: &ModelSelectionRequest<'_>,
            _catalog: &dyn ModelCatalogView,
        ) -> Result<ModelSelectionDecision, ModelSelectionError> {
            if !self.delay.is_zero() {
                tokio::time::sleep(self.delay).await;
            }
            if self.reject.load(Ordering::Relaxed) {
                return Err(ModelSelectionError::Rejected {
                    status: 400,
                    message: "bad prompt".to_owned(),
                });
            }
            if self.should_fail.load(Ordering::Relaxed) {
                return Err(ModelSelectionError::Unavailable("down".to_owned()));
            }
            Ok(ModelSelectionDecision::new("small-model"))
        }
    }

    #[tokio::test(start_paused = true)]
    async fn timeout_trips_breaker_and_fallback_recovers_after_cooldown() {
        let inner = Arc::new(FakeSelector {
            should_fail: AtomicBool::new(true),
            delay: Duration::ZERO,
            reject: AtomicBool::new(false),
        });
        let config = ResilienceConfig {
            timeout_ms: 50,
            max_body_bytes: Some(64),
            breaker: BreakerConfig {
                failures: 2,
                cooldown_ms: 1_000,
            },
            on_failure: FailurePolicy::Fallback {
                model: "fallback-model".to_owned(),
            },
        };
        let selector = ResilientModelSelector::new(inner.clone(), config);
        let headers = HeaderMap::new();
        let catalog = StaticCatalogView::new(["small-model", "fallback-model"]);
        let request = ModelSelectionRequest::new("auto", "/v1/chat/completions", &headers)
            .with_raw_body(Some(br#"{"model":"auto"}"#));

        for _ in 0..2 {
            let decision = selector.select(&request, &catalog).await.unwrap();
            assert_eq!(decision.selected_model, "fallback-model");
        }
        assert_eq!(selector.stats().errors.load(Ordering::Relaxed), 2);
        assert_eq!(selector.stats().breaker_open.load(Ordering::Relaxed), 0);

        let decision = selector.select(&request, &catalog).await.unwrap();
        assert_eq!(decision.selected_model, "fallback-model");
        assert_eq!(selector.stats().breaker_open.load(Ordering::Relaxed), 1);

        inner.should_fail.store(false, Ordering::Relaxed);
        tokio::time::advance(Duration::from_millis(1_100)).await;
        let decision = selector.select(&request, &catalog).await.unwrap();
        assert_eq!(decision.selected_model, "small-model");
        assert_eq!(selector.stats().selected.load(Ordering::Relaxed), 1);
    }

    #[tokio::test(start_paused = true)]
    async fn enforces_timeout_and_body_size_limit() {
        let inner = Arc::new(FakeSelector {
            should_fail: AtomicBool::new(false),
            delay: Duration::from_secs(5),
            reject: AtomicBool::new(false),
        });
        let config = ResilienceConfig {
            timeout_ms: 25,
            max_body_bytes: Some(10),
            breaker: BreakerConfig::default(),
            on_failure: FailurePolicy::FailClosed,
        };
        let selector = ResilientModelSelector::new(inner, config);
        let headers = HeaderMap::new();
        let catalog = StaticCatalogView::new(["small-model"]);

        let big = ModelSelectionRequest::new("auto", "/v1/chat/completions", &headers)
            .with_raw_body(Some(b"0123456789abcdef"));
        let err = selector.select(&big, &catalog).await.unwrap_err();
        assert!(matches!(err, ModelSelectionError::BodyTooLarge { .. }));
        assert_eq!(selector.stats().body_too_large.load(Ordering::Relaxed), 1);

        let small = ModelSelectionRequest::new("auto", "/v1/chat/completions", &headers)
            .with_raw_body(Some(b"{}"));
        let err = selector.select(&small, &catalog).await.unwrap_err();
        assert!(matches!(err, ModelSelectionError::Timeout(_)));
        assert_eq!(selector.stats().timeouts.load(Ordering::Relaxed), 1);
    }

    #[tokio::test]
    async fn explicit_rejection_propagates_even_with_fallback() {
        let inner = Arc::new(FakeSelector {
            should_fail: AtomicBool::new(false),
            delay: Duration::ZERO,
            reject: AtomicBool::new(true),
        });
        let config = ResilienceConfig {
            on_failure: FailurePolicy::Fallback {
                model: "fallback-model".to_owned(),
            },
            ..ResilienceConfig::default()
        };
        let selector = ResilientModelSelector::new(inner, config);
        let headers = HeaderMap::new();
        let catalog = StaticCatalogView::new(["fallback-model"]);
        let request = ModelSelectionRequest::new("auto", "/v1/chat/completions", &headers);

        let err = selector.select(&request, &catalog).await.unwrap_err();
        assert!(matches!(
            err,
            ModelSelectionError::Rejected { status: 400, .. }
        ));
        assert_eq!(selector.stats().rejected.load(Ordering::Relaxed), 1);
        assert_eq!(selector.stats().fallbacks.load(Ordering::Relaxed), 0);
    }

    #[tokio::test(start_paused = true)]
    async fn half_open_probe_rejection_closes_breaker_without_backend_failure() {
        let inner = Arc::new(FakeSelector {
            should_fail: AtomicBool::new(true),
            delay: Duration::ZERO,
            reject: AtomicBool::new(false),
        });
        let selector = ResilientModelSelector::new(
            inner.clone(),
            ResilienceConfig {
                breaker: BreakerConfig {
                    failures: 1,
                    cooldown_ms: 100,
                },
                on_failure: FailurePolicy::FailClosed,
                ..ResilienceConfig::default()
            },
        );
        let headers = HeaderMap::new();
        let catalog = StaticCatalogView::new(["small-model"]);
        let request = ModelSelectionRequest::new("auto", "/v1/chat/completions", &headers);

        // Trip the breaker.
        assert!(matches!(
            selector.select(&request, &catalog).await,
            Err(ModelSelectionError::Unavailable(_))
        ));
        assert!(matches!(
            selector.select(&request, &catalog).await,
            Err(ModelSelectionError::CircuitOpen)
        ));

        // Probe receives an explicit 400 rejection -> proves selector recovered.
        inner.should_fail.store(false, Ordering::Relaxed);
        inner.reject.store(true, Ordering::Relaxed);
        tokio::time::advance(Duration::from_millis(120)).await;
        assert!(matches!(
            selector.select(&request, &catalog).await,
            Err(ModelSelectionError::Rejected { status: 400, .. })
        ));

        // Next valid request succeeds immediately without waiting another cooldown.
        inner.reject.store(false, Ordering::Relaxed);
        let decision = selector.select(&request, &catalog).await.unwrap();
        assert_eq!(decision.selected_model, "small-model");
    }

    struct GatedSelector {
        calls: AtomicUsize,
        gate: Notify,
        fail_second: AtomicBool,
    }

    #[async_trait]
    impl ModelSelector for GatedSelector {
        fn name(&self) -> &str {
            "gated"
        }

        fn handles_model(&self, requested_model: &str) -> bool {
            requested_model == "auto"
        }

        fn required_inputs(&self) -> SelectorInputs {
            SelectorInputs::OUTCOME
        }

        async fn select(
            &self,
            _request: &ModelSelectionRequest<'_>,
            _catalog: &dyn ModelCatalogView,
        ) -> Result<ModelSelectionDecision, ModelSelectionError> {
            let n = self.calls.fetch_add(1, Ordering::SeqCst);
            if n == 1 && self.fail_second.load(Ordering::SeqCst) {
                return Err(ModelSelectionError::Unavailable("trip".to_owned()));
            }
            self.gate.notified().await;
            Ok(ModelSelectionDecision::new("small-model"))
        }

        async fn on_outcome(&self, _outcome: ModelSelectionOutcome) {
            tokio::time::sleep(Duration::from_secs(60)).await;
        }
    }

    #[tokio::test(start_paused = true)]
    async fn older_success_does_not_close_newer_open_circuit_and_probe_is_exclusive() {
        let inner = Arc::new(GatedSelector {
            calls: AtomicUsize::new(0),
            gate: Notify::new(),
            fail_second: AtomicBool::new(true),
        });
        let selector = Arc::new(ResilientModelSelector::new(
            inner.clone(),
            ResilienceConfig {
                timeout_ms: 200,
                breaker: BreakerConfig {
                    failures: 1,
                    cooldown_ms: 20,
                },
                on_failure: FailurePolicy::FailClosed,
                ..ResilienceConfig::default()
            },
        ));
        let catalog = StaticCatalogView::new(["small-model"]);

        // Request A enters while closed and waits on gate.
        let sel_a = selector.clone();
        let req_a = tokio::spawn(async move {
            let headers = HeaderMap::new();
            let req = ModelSelectionRequest::new("auto", "/v1/chat/completions", &headers);
            let cat = StaticCatalogView::new(["small-model"]);
            sel_a.select(&req, &cat).await
        });
        tokio::task::yield_now().await;

        // Request B fails immediately and opens the breaker (generation 1).
        let headers = HeaderMap::new();
        let req = ModelSelectionRequest::new("auto", "/v1/chat/completions", &headers);
        assert!(matches!(
            selector.select(&req, &catalog).await,
            Err(ModelSelectionError::Unavailable(_))
        ));

        // Request A now completes successfully from generation 0 -> must NOT close generation 1!
        inner.gate.notify_one();
        assert_eq!(req_a.await.unwrap().unwrap().selected_model, "small-model");
        assert!(matches!(
            selector.select(&req, &catalog).await,
            Err(ModelSelectionError::CircuitOpen)
        ));

        // After cooldown (20 ms), one probe enters and waits > cooldown (50 ms < 200 ms timeout).
        inner.fail_second.store(false, Ordering::SeqCst);
        tokio::time::advance(Duration::from_millis(25)).await;
        let sel_probe = selector.clone();
        let probe = tokio::spawn(async move {
            let headers = HeaderMap::new();
            let req = ModelSelectionRequest::new("auto", "/v1/chat/completions", &headers);
            let cat = StaticCatalogView::new(["small-model"]);
            sel_probe.select(&req, &cat).await
        });
        tokio::task::yield_now().await;

        // Even past another cooldown interval, a second caller must NOT start a second probe.
        tokio::time::advance(Duration::from_millis(50)).await;
        assert!(matches!(
            selector.select(&req, &catalog).await,
            Err(ModelSelectionError::CircuitOpen)
        ));
        assert_eq!(inner.calls.load(Ordering::SeqCst), 3);

        // Complete the probe -> breaker closes.
        inner.gate.notify_one();
        assert_eq!(probe.await.unwrap().unwrap().selected_model, "small-model");

        // Outcome callback is bounded by resilience timeout (200 ms), not 60 s.
        let started = Instant::now();
        selector
            .on_outcome(ModelSelectionOutcome::new(
                "auto",
                "small-model",
                Duration::from_millis(1),
            ))
            .await;
        assert!(started.elapsed() < Duration::from_secs(1));
    }
}
