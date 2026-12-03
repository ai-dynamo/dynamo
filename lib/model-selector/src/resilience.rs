// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Resilience decorator for any [`ModelSelector`]: bounded timeout, circuit
//! breaker, body-size guard, fallback policy, and atomic counters.

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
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

struct Breaker {
    failures_threshold: u32,
    cooldown_ms: u64,
    failures: AtomicU32,
    open_until: AtomicU64,
    epoch: Instant,
}

impl Breaker {
    fn new(config: BreakerConfig) -> Self {
        Self {
            failures_threshold: config.failures.max(1),
            cooldown_ms: config.cooldown_ms.max(1),
            failures: AtomicU32::new(0),
            open_until: AtomicU64::new(0),
            epoch: Instant::now(),
        }
    }

    fn now_ms(&self) -> u64 {
        self.epoch.elapsed().as_millis() as u64
    }

    fn admit(&self) -> bool {
        let open_until = self.open_until.load(Ordering::Relaxed);
        if open_until == 0 {
            return true;
        }
        let now = self.now_ms();
        if now < open_until {
            return false;
        }
        // Claim a single half-open probe by pushing the deadline forward.
        self.open_until
            .compare_exchange(
                open_until,
                now.saturating_add(self.cooldown_ms),
                Ordering::Relaxed,
                Ordering::Relaxed,
            )
            .is_ok()
    }

    fn record_success(&self) {
        self.failures.store(0, Ordering::Relaxed);
        self.open_until.store(0, Ordering::Relaxed);
    }

    fn record_failure(&self) {
        let consecutive = self.failures.fetch_add(1, Ordering::Relaxed) + 1;
        if consecutive >= self.failures_threshold {
            let until = self.now_ms().saturating_add(self.cooldown_ms);
            self.open_until.store(until.max(1), Ordering::Relaxed);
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
            ModelSelectionError::Unavailable(_)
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

        if !self.breaker.admit() {
            return self.handle_error(ModelSelectionError::CircuitOpen);
        }

        let timeout = self.config.timeout();
        let outcome = match tokio::time::timeout(timeout, self.inner.select(request, catalog)).await
        {
            Ok(result) => result,
            Err(_) => Err(ModelSelectionError::Timeout(timeout)),
        };

        match outcome {
            Ok(decision) => {
                self.breaker.record_success();
                self.stats.selected.fetch_add(1, Ordering::Relaxed);
                Ok(decision)
            }
            Err(error) => {
                if error.counts_toward_breaker() {
                    self.breaker.record_failure();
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
        {
            self.inner.on_outcome(outcome).await;
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicBool;

    use http::HeaderMap;

    use super::*;
    use crate::types::StaticCatalogView;

    struct FakeSelector {
        should_fail: AtomicBool,
        delay: Duration,
        reject: bool,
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
            if self.reject {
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
            reject: false,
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

        // First two failures open the breaker and return fallback.
        for _ in 0..2 {
            let decision = selector.select(&request, &catalog).await.unwrap();
            assert_eq!(decision.selected_model, "fallback-model");
        }
        assert_eq!(selector.stats().errors.load(Ordering::Relaxed), 2);
        assert_eq!(selector.stats().breaker_open.load(Ordering::Relaxed), 0);

        // Third request skips the backend while the breaker is open.
        let decision = selector.select(&request, &catalog).await.unwrap();
        assert_eq!(decision.selected_model, "fallback-model");
        assert_eq!(selector.stats().breaker_open.load(Ordering::Relaxed), 1);

        // After cooldown, a healthy probe closes the breaker.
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
            reject: false,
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
            reject: true,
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
}
