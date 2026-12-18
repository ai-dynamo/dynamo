// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The two request-keyed NVTX handler ranges every backend emits, for engines hosted by
//! [`Worker`](crate::Worker).
//!
//! This is the Rust counterpart of `handler_stages` in
//! `components/src/dynamo/common/utils/nvtx_utils.py`. Both emit the same stage names with the
//! same request key, so `nsys stats --report nvtx_sum` aggregates a sidecar's stages with those
//! of a Python handler that calls `handler_stages`:
//!
//! - `worker.handler.prepare:<role>` runs from the adapter's entry to the point where the
//!   request is handed to the engine.
//! - `worker.engine.first_output:<role>` runs from that point to the first chunk that carries
//!   tokens, or to the terminal chunk or error if none does, or to the end of the stream. When the engine knows the request
//!   under its own id, an identity mark `dynamo.request rid=<rid> engine_rid=<id>` precedes
//!   it, so the engine's own events can be joined to Dynamo's.
//!
//! `<role>` is `aggregated`, `prefill`, `decode` or `encode`, and the payload is
//! [`rid_key`](dynamo_runtime::nvtx::rid_key) of the request id.
//!
//! [`EngineAdapter`](crate::adapter) drives the lifecycle, so every engine gets both ranges
//! without changes. An engine that does work after `generate` starts and before it submits
//! (conversion, admission) can call [`HandlerStages::engine_start`] just before the submit,
//! so that work counts as prepare. An engine whose stream submits lazily, on its first poll,
//! calls [`HandlerStages::end_prepare`] instead, naming its own request id if it has one; the
//! adapter then opens first_output at that first poll, so the time the ingress spends between
//! `generate` returning and the first poll counts in neither range.
//!
//! A Python engine served through the PyO3 `LLMEngine` bridge also runs under the adapter, so
//! it gets these ranges already and must not call `handler_stages` too, or every stage is
//! emitted twice.
//!
//! While `DYN_NVTX` is off, or the `nvtx` feature is not compiled in, the handle is empty:
//! no allocation, and every method is a branch.

use std::sync::Arc;

use dynamo_runtime::nvtx::NvtxRangeGuard;
use parking_lot::Mutex;

use crate::disagg::DisaggregationMode;

/// The per-request stage ranges, shared by the adapter and the engine through
/// [`GenerateContext::nvtx_stages`](crate::GenerateContext::nvtx_stages).
///
/// Cloning shares the same ranges. The default value is empty and every method is a no-op.
#[derive(Clone, Default)]
pub struct HandlerStages(Option<Arc<Mutex<State>>>);

struct State {
    first_output_stage: &'static str,
    rid: String,
    engine_rid: Option<String>,
    prepare: Option<NvtxRangeGuard>,
    first_output: Option<NvtxRangeGuard>,
    /// `first_output` has opened, or the request ended first. Nothing opens again, and
    /// `engine_rid` no longer changes, so it stays the id the range was emitted with.
    opened: bool,
}

impl State {
    /// End prepare, and remember `engine_rid` while first_output has not opened.
    fn end_prepare(&mut self, engine_rid: Option<&str>) {
        self.prepare = None;
        if let Some(engine_rid) = engine_rid
            && !self.opened
        {
            self.engine_rid = Some(engine_rid.to_owned());
        }
    }
}

impl std::fmt::Debug for HandlerStages {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HandlerStages")
            .field("active", &self.0.is_some())
            .finish()
    }
}

/// Stage names per role. Static so no name is built per request; the role strings match the
/// ones the Python handlers pass to `handler_stages`.
fn stage_names(mode: DisaggregationMode) -> (&'static str, &'static str) {
    match mode {
        DisaggregationMode::Aggregated => (
            "worker.handler.prepare:aggregated",
            "worker.engine.first_output:aggregated",
        ),
        DisaggregationMode::Prefill => (
            "worker.handler.prepare:prefill",
            "worker.engine.first_output:prefill",
        ),
        DisaggregationMode::Decode => (
            "worker.handler.prepare:decode",
            "worker.engine.first_output:decode",
        ),
        DisaggregationMode::Encode => (
            "worker.handler.prepare:encode",
            "worker.engine.first_output:encode",
        ),
    }
}

impl HandlerStages {
    /// Open the prepare range for request `rid` of a worker in `mode`, if NVTX annotations are
    /// on. Otherwise return the empty handle without allocating.
    pub(crate) fn begin(mode: DisaggregationMode, rid: &str) -> Self {
        if !dynamo_runtime::nvtx::enabled() && !forced() {
            return Self::default();
        }
        let (prepare_stage, first_output_stage) = stage_names(mode);
        let prepare = dynamo_runtime::dynamo_nvtx_request_range!(prepare_stage, rid);
        Self(Some(Arc::new(Mutex::new(State {
            first_output_stage,
            rid: rid.to_owned(),
            engine_rid: None,
            prepare: Some(prepare),
            first_output: None,
            opened: false,
        }))))
    }

    /// End prepare: the request is ready to hand to the engine, and the stream `generate`
    /// returns submits it on its first poll. The adapter opens first_output at that poll.
    ///
    /// `engine_rid` is the id the engine knows the request by, when it differs from Dynamo's.
    /// It is remembered and recorded when first_output opens. Once first_output has opened it
    /// is ignored.
    pub fn end_prepare(&self, engine_rid: Option<&str>) {
        let Some(state) = &self.0 else { return };
        state.lock().end_prepare(engine_rid);
    }

    /// The engine is about to receive the request: end prepare and open first_output.
    ///
    /// Call it just before the submit. An engine that calls neither this nor
    /// [`Self::end_prepare`] still gets both ranges: the adapter calls it when `generate`
    /// returns. A second call does nothing. `engine_rid` is as for [`Self::end_prepare`].
    pub fn engine_start(&self, engine_rid: Option<&str>) {
        let Some(state) = &self.0 else { return };
        let mut state = state.lock();
        state.end_prepare(engine_rid);
        if state.opened {
            return;
        }
        state.opened = true;
        let stage = state.first_output_stage;
        // Name the engine's id only when it differs from Dynamo's, as the Python stages do.
        let engine_rid = state
            .engine_rid
            .as_deref()
            .filter(|engine_rid| *engine_rid != state.rid);
        let range = match engine_rid {
            Some(engine_rid) => dynamo_runtime::dynamo_nvtx_request_range!(
                stage,
                &state.rid,
                &[("engine_rid", engine_rid)]
            ),
            None => dynamo_runtime::dynamo_nvtx_request_range!(stage, &state.rid),
        };
        state.first_output = Some(range);
    }

    /// `generate` returned: open first_output now, unless the engine ended prepare itself,
    /// which marks a stream that submits on its first poll. The adapter calls
    /// [`Self::engine_start`] at that poll.
    pub(crate) fn generate_returned(&self) {
        let Some(state) = &self.0 else { return };
        let prepare_open = state.lock().prepare.is_some();
        if prepare_open {
            self.engine_start(None);
        }
    }

    /// End whatever is still open: the engine produced its first output, or the request is
    /// over. Nothing opens afterwards, and later calls do nothing.
    pub(crate) fn finish(&self) {
        let Some(state) = &self.0 else { return };
        let mut state = state.lock();
        state.prepare = None;
        state.first_output = None;
        state.opened = true;
    }
}

/// Test-only count of live [`ForceStages`] guards. Compiled out of release builds.
#[cfg(test)]
static FORCED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[inline(always)]
fn forced() -> bool {
    #[cfg(test)]
    return FORCED.load(std::sync::atomic::Ordering::Relaxed) > 0;
    #[cfg(not(test))]
    false
}

/// While alive, [`HandlerStages::begin`] builds stages even with `DYN_NVTX` off, so tests can
/// observe the adapter's lifecycle. Nothing is emitted: the ranges still check the switch.
#[cfg(test)]
pub(crate) struct ForceStages;

#[cfg(test)]
impl ForceStages {
    pub(crate) fn new() -> Self {
        FORCED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Self
    }
}

#[cfg(test)]
impl Drop for ForceStages {
    fn drop(&mut self) {
        FORCED.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// The adapter's handle: closes the stages when the request's stream ends or is dropped.
///
/// The engine may hold a [`HandlerStages`] clone for longer (a cancelled stream is kept until
/// its abort runs), so the ranges end here rather than when the last clone drops.
pub(crate) struct StagesOwner(HandlerStages);

impl StagesOwner {
    pub(crate) fn begin(mode: DisaggregationMode, rid: &str) -> Self {
        Self(HandlerStages::begin(mode, rid))
    }

    pub(crate) fn stages(&self) -> &HandlerStages {
        &self.0
    }
}

impl Drop for StagesOwner {
    fn drop(&mut self) {
        self.0.finish();
    }
}

#[cfg(test)]
impl HandlerStages {
    /// `(prepare open, first_output open, engine_rid)`.
    pub(crate) fn snapshot(&self) -> Option<(bool, bool, Option<String>)> {
        self.0.as_ref().map(|state| {
            let state = state.lock();
            (
                state.prepare.is_some(),
                state.first_output.is_some(),
                state.engine_rid.clone(),
            )
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Stages that track state with `DYN_NVTX` off; the ranges themselves stay inactive.
    fn forced(mode: DisaggregationMode, rid: &str) -> HandlerStages {
        let _force = ForceStages::new();
        HandlerStages::begin(mode, rid)
    }

    #[test]
    fn stage_names_match_the_python_roles() {
        assert_eq!(
            stage_names(DisaggregationMode::Aggregated),
            (
                "worker.handler.prepare:aggregated",
                "worker.engine.first_output:aggregated"
            )
        );
        for (mode, role) in [
            (DisaggregationMode::Prefill, "prefill"),
            (DisaggregationMode::Decode, "decode"),
            (DisaggregationMode::Encode, "encode"),
        ] {
            let (prepare, first) = stage_names(mode);
            assert_eq!(prepare, format!("worker.handler.prepare:{role}"));
            assert_eq!(first, format!("worker.engine.first_output:{role}"));
        }
    }

    #[test]
    fn empty_handle_is_inert() {
        let stages = HandlerStages::default();
        stages.end_prepare(Some("engine"));
        stages.engine_start(None);
        stages.generate_returned();
        stages.finish();
        assert_eq!(stages.snapshot(), None);
    }

    #[test]
    fn prepare_then_first_output_then_done() {
        let stages = forced(DisaggregationMode::Decode, "rid");
        assert_eq!(stages.snapshot(), Some((true, false, None)));

        stages.engine_start(None);
        assert_eq!(stages.snapshot(), Some((false, true, None)));

        stages.finish();
        assert_eq!(stages.snapshot(), Some((false, false, None)));

        // A late engine_start (the adapter's, after an engine's own) opens nothing again.
        stages.engine_start(None);
        assert_eq!(stages.snapshot(), Some((false, false, None)));
    }

    #[test]
    fn second_engine_start_keeps_the_first() {
        let stages = forced(DisaggregationMode::Aggregated, "rid");
        stages.engine_start(Some("engine-1"));
        stages.engine_start(Some("engine-2"));
        // first_output is still the one the first call opened, and so is its id.
        assert_eq!(
            stages.snapshot(),
            Some((false, true, Some("engine-1".to_owned())))
        );
    }

    #[test]
    fn end_prepare_remembers_the_engine_rid_for_first_output() {
        let stages = forced(DisaggregationMode::Prefill, "rid");
        stages.end_prepare(Some("rid-1f"));
        assert_eq!(
            stages.snapshot(),
            Some((false, false, Some("rid-1f".to_owned())))
        );
        stages.engine_start(None);
        assert_eq!(
            stages.snapshot(),
            Some((false, true, Some("rid-1f".to_owned())))
        );
    }

    #[test]
    fn generate_returned_opens_first_output_only_while_prepare_is_open() {
        // The engine marked nothing: open now.
        let stages = forced(DisaggregationMode::Aggregated, "rid");
        stages.generate_returned();
        assert_eq!(stages.snapshot(), Some((false, true, None)));

        // The engine ended prepare for a stream that submits on its first poll: wait for it.
        let stages = forced(DisaggregationMode::Prefill, "rid");
        stages.end_prepare(Some("rid-1f"));
        stages.generate_returned();
        assert_eq!(
            stages.snapshot(),
            Some((false, false, Some("rid-1f".to_owned())))
        );
    }

    #[test]
    fn finish_ends_everything_and_is_idempotent() {
        let stages = forced(DisaggregationMode::Decode, "rid");
        stages.finish();
        assert_eq!(stages.snapshot(), Some((false, false, None)));
        stages.finish();
        stages.engine_start(None);
        assert_eq!(stages.snapshot(), Some((false, false, None)));
    }

    #[test]
    fn owner_drop_closes_stages_a_clone_still_holds() {
        let owner = StagesOwner(forced(DisaggregationMode::Decode, "rid"));
        let engine_copy = owner.stages().clone();
        engine_copy.engine_start(None);
        assert_eq!(engine_copy.snapshot(), Some((false, true, None)));
        drop(owner);
        assert_eq!(engine_copy.snapshot(), Some((false, false, None)));
    }
}
