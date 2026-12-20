// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Disaggregated speculative decoding as the mocker plays it, and request annotations that
//! inject faults.
//!
//! - Topology A: a target decoder answers the frontend's offer, and a draft prefill worker
//!   checks the prompt it gets.
//! - Topology B: a target decoder paired with one draft decoder requires a block on every
//!   decode request but a health-check probe. A session's block must not name another draft
//!   decoder. A release block needs the target prefill's handoff: the decoder takes it, ends the
//!   request at once, and counts it.
//!
//! - `spec_decode_test_id:<id>` names the request in the log lines tests read: each leg logs
//!   when it starts and when it ends, and how.
//! - `spec_decode_fault:<fault>[=<n>]` injects a fault; see [`FaultKind`]. With a fault
//!   directory, each fault fires once per test id across every worker, so a retry succeeds.
//! - `spec_decode_accept:<offered|target|draft|none>` overrides which offered models a
//!   decoder accepts.

use std::io::ErrorKind;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use dynamo_frontend_protocols::worker::FinishReason;
use dynamo_frontend_protocols::worker::llm_backend::{LLMEngineOutput, PreprocessedRequest};
use dynamo_mocker::spec_decode::{MockerSpecDecode, SpecDecodeAccept};
use dynamo_model_card::spec_decode as format;
use dynamo_runtime::error::{BackendError, DynamoError, ErrorType};
use dynamo_runtime::pipeline::{
    AsyncEngineContext, AsyncEngineContextProvider, ManyOut, ResponseStream,
};
use dynamo_runtime::protocols::annotated::Annotated;
use dynamo_runtime::protocols::maybe_error::MaybeError;
use futures::StreamExt;
use serde_json::{Map, Value, json};

pub(crate) const TEST_ID_ANNOTATION: &str = "spec_decode_test_id";
pub(crate) const FAULT_ANNOTATION: &str = "spec_decode_fault";
pub(crate) const ACCEPT_ANNOTATION: &str = "spec_decode_accept";
/// The model a decoder accepts under [`FaultKind::DecoderAcceptUnoffered`].
const UNOFFERED_MODEL: &str = "unoffered-model";
/// How many release requests a Topology B target decoder took: tests read it from the log to
/// check the cleanup.
static RELEASES: AtomicU64 = AtomicU64::new(0);

/// A fault a request can inject.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FaultKind {
    /// The decoder refuses the offer as full: `capacity.worker_overloaded`.
    DecoderRefuse,
    /// The decoder waits `n` ms before its acceptance.
    DecoderDelayAccept,
    /// The decoder's stream breaks after `n` tokens: `backend.disconnected`.
    DecoderFailAfter,
    /// The decoder also accepts a model that was not offered.
    DecoderAcceptUnoffered,
    /// The decoder's acceptance has version `n`.
    DecoderAcceptVersion,
    /// The draft prefill fails: `backend.disconnected`.
    DraftPrefillFail,
    /// The draft prefill waits `n` ms before it runs.
    DraftPrefillDelay,
    /// A prefill of any other model fails: `backend.disconnected`; with
    /// [`Self::TargetPrefillDelay`], once the delay is over.
    TargetPrefillFail,
    /// A prefill of any other model waits `n` ms before it runs.
    TargetPrefillDelay,
    /// A Topology B target decoder waits `n` ms before its first token, instead of its
    /// configured wait.
    DecoderSessionWait,
}

impl FaultKind {
    const ALL: [Self; 10] = [
        Self::DecoderRefuse,
        Self::DecoderDelayAccept,
        Self::DecoderFailAfter,
        Self::DecoderAcceptUnoffered,
        Self::DecoderAcceptVersion,
        Self::DraftPrefillFail,
        Self::DraftPrefillDelay,
        Self::TargetPrefillFail,
        Self::TargetPrefillDelay,
        Self::DecoderSessionWait,
    ];

    fn name(self) -> &'static str {
        match self {
            Self::DecoderRefuse => "decoder_refuse",
            Self::DecoderDelayAccept => "decoder_delay_accept",
            Self::DecoderFailAfter => "decoder_fail_after",
            Self::DecoderAcceptUnoffered => "decoder_accept_unoffered",
            Self::DecoderAcceptVersion => "decoder_accept_version",
            Self::DraftPrefillFail => "draft_prefill_fail",
            Self::DraftPrefillDelay => "draft_prefill_delay",
            Self::TargetPrefillFail => "target_prefill_fail",
            Self::TargetPrefillDelay => "target_prefill_delay",
            Self::DecoderSessionWait => "decoder_session_wait",
        }
    }
}

/// A request's test annotations.
#[derive(Debug, Default)]
pub(crate) struct TestRequest {
    test_id: Option<String>,
    faults: Vec<(FaultKind, u64)>,
    accept: Option<SpecDecodeAccept>,
}

impl TestRequest {
    /// Read the annotations; an unknown fault fails the request, so a typo in a test fails it.
    pub(crate) fn of(request: &PreprocessedRequest) -> Result<Self, DynamoError> {
        let accept = request
            .get_annotation_value(ACCEPT_ANNOTATION)
            .map(|mode| {
                serde_json::from_value(Value::String(mode.clone()))
                    .map_err(|_| invalid_argument(format!("unknown spec-decode accept {mode:?}")))
            })
            .transpose()?;
        let mut test = Self {
            test_id: request.get_annotation_value(TEST_ID_ANNOTATION),
            faults: Vec::new(),
            accept,
        };
        let prefix = format!("{FAULT_ANNOTATION}:");
        for annotation in &request.annotations {
            let Some(fault) = annotation.strip_prefix(&prefix) else {
                continue;
            };
            let (name, arg) = fault.split_once('=').unwrap_or((fault, "0"));
            let kind = FaultKind::ALL
                .into_iter()
                .find(|kind| kind.name() == name)
                .ok_or_else(|| invalid_argument(format!("unknown spec-decode fault {name:?}")))?;
            let arg = arg.parse().map_err(|_| {
                invalid_argument(format!("fault {name} needs a count, got {arg:?}"))
            })?;
            test.faults.push((kind, arg));
        }
        Ok(test)
    }

    pub(crate) fn test_id(&self) -> Option<&str> {
        self.test_id.as_deref()
    }

    /// The argument of the fault of `kind` this request injects, if it fires now. With
    /// `fault_dir`, it fires once per test id: the first worker to create its marker file wins.
    fn fires(&self, kind: FaultKind, fault_dir: Option<&Path>) -> Option<u64> {
        let (_, arg) = self.faults.iter().find(|(fault, _)| *fault == kind)?;
        if let Some(dir) = fault_dir {
            let id = self.test_id.as_deref().unwrap_or("untagged");
            let marker = dir.join(format!("{id}.{}", kind.name()));
            match std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&marker)
            {
                Ok(_) => {}
                Err(error) if error.kind() == ErrorKind::AlreadyExists => return None,
                Err(error) => {
                    tracing::warn!(%error, marker = %marker.display(), "cannot mark a fault as fired");
                }
            }
        }
        tracing::info!(
            test_id = self.test_id.as_deref(),
            fault = kind.name(),
            arg,
            "spec-decode fault fired"
        );
        Some(*arg)
    }
}

/// How a decoder answers one request.
#[derive(Debug, Default)]
pub(crate) struct DecoderPlan {
    /// The acceptance's params; `None` without an offer, when the decoder admits the request
    /// as plain decode-first does, for the target only.
    pub(crate) acceptance: Option<Value>,
    /// Whether the target's KV is pushed. When it isn't, the decoder prefills the prompt.
    pub(crate) target_pushed: bool,
    pub(crate) shape: LegShape,
}

/// Answer the offer `request` carries, as `options` and the request's faults say.
pub(crate) fn plan_decoder(
    options: &MockerSpecDecode,
    request: &PreprocessedRequest,
    test: &TestRequest,
    request_id: &str,
) -> Result<DecoderPlan, DynamoError> {
    let offer = format::parse_offer(request.extra_args.as_ref())
        .map_err(|error| protocol(format!("malformed offer: {error}")))?;
    let fault_dir = options.fault_dir.as_deref();
    if test.fires(FaultKind::DecoderRefuse, fault_dir).is_some() {
        return Err(DynamoError::builder()
            .error_type(ErrorType::WorkerOverloaded)
            .message("mocker decoder is full")
            .build());
    }
    let shape = LegShape {
        delay: test
            .fires(FaultKind::DecoderDelayAccept, fault_dir)
            .map(Duration::from_millis),
        fail_after: test
            .fires(FaultKind::DecoderFailAfter, fault_dir)
            .map(|tokens| tokens as usize),
        ..Default::default()
    };
    let Some(offered) = offer else {
        return Ok(DecoderPlan {
            acceptance: None,
            target_pushed: true,
            shape,
        });
    };
    let is_draft = |model: &str| options.draft_model.as_deref() == Some(model);
    let mut accepted = offered
        .iter()
        .filter(|model| match test.accept.unwrap_or(options.accept) {
            SpecDecodeAccept::Offered => true,
            SpecDecodeAccept::Target => !is_draft(model),
            SpecDecodeAccept::Draft => is_draft(model),
            SpecDecodeAccept::None => false,
        })
        .cloned()
        .collect::<Vec<_>>();
    let target_pushed = accepted.iter().any(|model| !is_draft(model));
    if test
        .fires(FaultKind::DecoderAcceptUnoffered, fault_dir)
        .is_some()
    {
        accepted.push(UNOFFERED_MODEL.to_string());
    }
    let mut block = format::accept_block(&accepted);
    if let Some(version) = test.fires(FaultKind::DecoderAcceptVersion, fault_dir) {
        block["version"] = json!(version);
    }
    if let Some(test_id) = test.test_id() {
        tracing::info!(
            test_id,
            offered = %json!(offered),
            accepted = %json!(accepted),
            "spec-decode offer answered"
        );
    }
    // Opaque to the frontend: what a real decoder's prefill needs to push to it.
    let details = accepted
        .iter()
        .map(|model| {
            let slot = json!({ "slot": format!("{request_id}/{model}") });
            (model.clone(), slot)
        })
        .collect::<Map<_, _>>();
    let mut params = Map::new();
    params.insert(format::BLOCK_KEY.to_string(), block);
    params.insert(
        "mocker_decode_first".to_string(),
        json!({ "request_id": request_id, "models": details }),
    );
    Ok(DecoderPlan {
        acceptance: Some(Value::Object(params)),
        target_pushed,
        shape,
    })
}

/// Check a decode-first prefill: it is for a model its decoder accepted, and on a draft
/// prefill worker, it names this model and, with a drop list, carries none of the dropped ids
/// and no multimodal input. Returns the draft prefill's faults.
pub(crate) fn check_prefill(
    options: &MockerSpecDecode,
    request: &PreprocessedRequest,
    test: &TestRequest,
) -> Result<LegShape, DynamoError> {
    let model = format::parse_prefill_model(request.extra_args.as_ref())
        .map_err(|error| protocol(format!("malformed prefill block: {error}")))?;
    if let (Some(model), Some(admission)) = (model.as_deref(), request.decode_admission.as_ref())
        && let Ok(Some(accepted)) = format::parse_acceptance(&admission.disaggregated_params)
        && !accepted.iter().any(|accepted| accepted == model)
    {
        return Err(protocol(format!(
            "a prefill for {model}, which the decoder did not accept ({accepted:?})"
        )));
    }
    if !options.draft_prefill {
        return Ok(LegShape::default());
    }
    let Some(model) = model else {
        return Err(protocol(
            "a draft prefill request carries no block".to_string(),
        ));
    };
    if model != request.model {
        return Err(protocol(format!(
            "the prefill block names {model}, the request {}",
            request.model
        )));
    }
    if !options.drop_token_ids.is_empty() {
        if let Some(token) = request
            .token_ids
            .iter()
            .find(|token| options.drop_token_ids.contains(token))
        {
            return Err(protocol(format!(
                "the draft prompt still carries dropped token id {token}"
            )));
        }
        if has_multimodal_input(request) {
            return Err(protocol(
                "the draft prompt carries multimodal input".to_string(),
            ));
        }
    }
    let fault_dir = options.fault_dir.as_deref();
    if test.fires(FaultKind::DraftPrefillFail, fault_dir).is_some() {
        return Err(DynamoError::builder()
            .error_type(ErrorType::Backend(BackendError::Disconnected))
            .message("mocker draft prefill lost")
            .build());
    }
    Ok(LegShape {
        delay: test
            .fires(FaultKind::DraftPrefillDelay, fault_dir)
            .map(Duration::from_millis),
        ..Default::default()
    })
}

/// The faults of a prefill on a worker that is not a draft prefill worker: in Topology B, the
/// target's prefill. With a delay, a failing prefill fails once the delay is over.
pub(crate) fn check_target_prefill(
    options: &MockerSpecDecode,
    test: &TestRequest,
) -> Result<LegShape, DynamoError> {
    let fault_dir = options.fault_dir.as_deref();
    let fail = test
        .fires(FaultKind::TargetPrefillFail, fault_dir)
        .is_some();
    let delay = test
        .fires(FaultKind::TargetPrefillDelay, fault_dir)
        .map(Duration::from_millis);
    if fail && delay.is_none() {
        return Err(DynamoError::builder()
            .error_type(ErrorType::Backend(BackendError::Disconnected))
            .message("mocker target prefill lost")
            .build());
    }
    Ok(LegShape {
        delay,
        fail_after: fail.then_some(0),
        ..Default::default()
    })
}

/// How a Topology B target decoder paired with `draft_decoder` takes a decode request.
///
/// - With a session's block, the session must not run on another draft decoder; a block that
///   names none is taken. The decoder waits before its first token, standing in for its wait
///   for the draft's state.
/// - With a release block, the request must carry the target prefill's handoff. The leg ends
///   at once, as cancelled.
/// - Any other request is refused with `backend.protocol`.
pub(crate) fn plan_session_decoder(
    options: &MockerSpecDecode,
    draft_decoder: &str,
    request: &PreprocessedRequest,
    test: &TestRequest,
    request_id: &str,
) -> Result<LegShape, DynamoError> {
    let decode = format::parse_target_decode(request.extra_args.as_ref())
        .map_err(|error| protocol(format!("malformed session block: {error}")))?;
    let session = match decode {
        None => {
            return Err(protocol(
                "a session target decoder needs the session block".to_string(),
            ));
        }
        Some(format::TargetDecode::Release) => {
            if request.prefill_result.is_none() && request.bootstrap_info.is_none() {
                return Err(protocol(
                    "a release request needs the target prefill's handoff".to_string(),
                ));
            }
            return Ok(LegShape {
                release: true,
                ..Default::default()
            });
        }
        Some(format::TargetDecode::Session(session)) => session,
    };
    if let Some(named) = session.draft_decoder.as_deref()
        && named != draft_decoder
    {
        return Err(protocol(format!(
            "the session runs on draft decoder {named:?}; this decoder is paired with \
             {draft_decoder:?}"
        )));
    }
    if let Some(test_id) = test.test_id() {
        // With the sampling values, the seed and the token limit, which the draft decoder must
        // sample with too.
        let options = &request.sampling_options;
        tracing::info!(
            test_id,
            request_id,
            draft_decoder,
            descriptor = %session.descriptor,
            temperature = options.temperature,
            top_p = options.top_p,
            top_k = options.top_k,
            seed = options.seed,
            max_tokens = request.stop_conditions.max_tokens,
            "spec-decode session joined"
        );
    }
    let fault_dir = options.fault_dir.as_deref();
    let wait = test
        .fires(FaultKind::DecoderSessionWait, fault_dir)
        .unwrap_or(options.session_wait_ms);
    Ok(LegShape {
        delay: (wait > 0).then(|| Duration::from_millis(wait)),
        fail_after: test
            .fires(FaultKind::DecoderFailAfter, fault_dir)
            .map(|tokens| tokens as usize),
        ..Default::default()
    })
}

/// How many images `request` carries.
pub(crate) fn image_count(request: &PreprocessedRequest) -> usize {
    request
        .multi_modal_data
        .as_ref()
        .and_then(|data| data.get("image_url"))
        .map_or(0, Vec::len)
}

fn has_multimodal_input(request: &PreprocessedRequest) -> bool {
    request
        .multi_modal_data
        .as_ref()
        .is_some_and(|data| data.values().any(|items| !items.is_empty()))
        || request.multi_modal_uuids.is_some()
        || request.multi_modal_order.is_some()
        || request.mm_routing_info.is_some()
        || request.mm_processor_kwargs.is_some()
        || request.encoder_result.is_some()
        || request.image_cache_scope.is_some()
}

/// Faults that change a leg's stream.
#[derive(Debug, Default)]
pub(crate) struct LegShape {
    /// A wait before the first item.
    pub(crate) delay: Option<Duration>,
    /// The stream breaks with `backend.disconnected` after this many tokens.
    pub(crate) fail_after: Option<usize>,
    /// A Topology B release request: the engine has taken its staged KV, and the leg ends at
    /// once, as cancelled, without an item. It counts as a release.
    pub(crate) release: bool,
}

impl LegShape {
    /// Whether the shape leaves the stream as it is.
    pub(crate) fn is_plain(&self) -> bool {
        self.delay.is_none() && self.fail_after.is_none() && !self.release
    }
}

/// One leg's log lines: tests match a leg's start and end by test id.
pub(crate) struct LegLog {
    pub(crate) test_id: String,
    pub(crate) role: &'static str,
    pub(crate) model: String,
    pub(crate) request_id: String,
    /// The prompt's length, and how many images it carries.
    pub(crate) prompt_tokens: usize,
    pub(crate) images: usize,
}

impl LegLog {
    pub(crate) fn started(&self) {
        tracing::info!(
            test_id = %self.test_id,
            role = self.role,
            model = %self.model,
            request_id = %self.request_id,
            prompt_tokens = self.prompt_tokens,
            images = self.images,
            "spec-decode leg started"
        );
    }

    fn ended(&self, outcome: &str) {
        tracing::info!(
            test_id = %self.test_id,
            role = self.role,
            model = %self.model,
            request_id = %self.request_id,
            outcome,
            "spec-decode leg ended"
        );
    }
}

/// Logs a leg's end once, including a stream dropped before it ended.
struct EndGuard {
    log: Option<LegLog>,
    outcome: Option<&'static str>,
}

impl EndGuard {
    fn set(&mut self, outcome: &'static str) {
        self.outcome = Some(outcome);
    }
}

impl Drop for EndGuard {
    fn drop(&mut self) {
        if let Some(log) = self.log.as_ref() {
            log.ended(self.outcome.unwrap_or("dropped"));
        }
    }
}

/// A refused leg's stream: the error, and its log lines.
pub(crate) fn refused(
    error: DynamoError,
    log: Option<LegLog>,
    context: Arc<dyn AsyncEngineContext>,
) -> ManyOut<Annotated<LLMEngineOutput>> {
    if let Some(log) = log.as_ref() {
        log.started();
        log.ended("refused");
    }
    let stream = futures::stream::iter([Annotated::from_err(error)]);
    ResponseStream::new(Box::pin(stream), context)
}

/// Apply `shape` to a leg's stream, and log its end.
pub(crate) fn shape(
    mut stream: ManyOut<Annotated<LLMEngineOutput>>,
    shape: LegShape,
    log: Option<LegLog>,
) -> ManyOut<Annotated<LLMEngineOutput>> {
    let context = stream.context();
    let stopped = context.clone();
    let mut guard = EndGuard { log, outcome: None };
    let shaped = async_stream::stream! {
        if shape.release {
            let test_id = guard.log.as_ref().map_or("-", |log| log.test_id.as_str());
            let count = RELEASES.fetch_add(1, Ordering::Relaxed) + 1;
            tracing::info!(
                test_id,
                request_id = stopped.id(),
                releases = count,
                "spec-decode release"
            );
            guard.set("cancelled");
            return;
        }
        if let Some(delay) = shape.delay {
            tokio::select! {
                _ = tokio::time::sleep(delay) => {}
                _ = stopped.stopped() => {
                    guard.set("cancelled");
                    return;
                }
            }
        }
        let mut tokens = 0;
        while let Some(item) = stream.next().await {
            if let Some(limit) = shape.fail_after
                && tokens >= limit
                && item.data.as_ref().is_some_and(|data| !data.token_ids.is_empty())
            {
                guard.set("failed");
                yield Annotated::from_err(
                    DynamoError::builder()
                        .error_type(ErrorType::Backend(BackendError::Disconnected))
                        .message(format!("mocker leg lost after {tokens} tokens"))
                        .build(),
                );
                return;
            }
            if let Some(data) = item.data.as_ref() {
                tokens += data.token_ids.len();
                guard.outcome = match data.finish_reason.as_ref() {
                    None => guard.outcome,
                    Some(FinishReason::Cancelled) => Some("cancelled"),
                    Some(FinishReason::Error(_)) => Some("error"),
                    Some(_) => Some("completed"),
                };
            }
            if item.err().is_some() {
                guard.outcome = Some("error");
            }
            yield item;
        }
        if guard.outcome.is_none() {
            guard.set(if stopped.is_stopped() { "cancelled" } else { "ended" });
        }
    };
    ResponseStream::new(Box::pin(shaped), context)
}

fn protocol(message: String) -> DynamoError {
    DynamoError::builder()
        .error_type(ErrorType::BackendProtocol)
        .message(message)
        .build()
}

fn invalid_argument(message: String) -> DynamoError {
    DynamoError::builder()
        .error_type(ErrorType::InvalidArgument)
        .message(message.clone())
        .public_message(message)
        .build()
}

#[cfg(test)]
mod tests {
    use dynamo_frontend_protocols::worker::preprocessor::{DecodeAdmission, PrefillResult};
    use dynamo_mocker::common::protocols::{MockerConfig, WorkerType};
    use dynamo_mocker::live::{LiveEngine, LiveEngineConfig};
    use dynamo_runtime::pipeline::{AsyncEngine, SingleIn};

    use super::*;

    fn request(annotations: &[&str]) -> PreprocessedRequest {
        PreprocessedRequest::builder()
            .model("draft-model".to_string())
            .token_ids(vec![1, 99, 2])
            .stop_conditions(Default::default())
            .sampling_options(Default::default())
            .output_options(Default::default())
            .annotations(annotations.iter().map(|a| a.to_string()).collect())
            .build()
            .unwrap()
    }

    fn offered(models: &[&str]) -> PreprocessedRequest {
        let mut request = request(&[]);
        format::set_request_block(&mut request.extra_args, format::offer_block(models));
        request
    }

    fn decoder(accept: SpecDecodeAccept) -> MockerSpecDecode {
        MockerSpecDecode {
            accept,
            draft_model: Some("draft-model".to_string()),
            ..Default::default()
        }
    }

    fn accepted(plan: &DecoderPlan) -> Vec<String> {
        format::parse_acceptance(plan.acceptance.as_ref().unwrap())
            .unwrap()
            .unwrap()
    }

    #[test]
    fn the_decoder_accepts_as_configured() {
        let both = offered(&["target-model", "draft-model"]);
        let test = TestRequest::default();
        for (accept, expected, pushed) in [
            (
                SpecDecodeAccept::Offered,
                vec!["target-model", "draft-model"],
                true,
            ),
            (SpecDecodeAccept::Target, vec!["target-model"], true),
            (SpecDecodeAccept::Draft, vec!["draft-model"], false),
            (SpecDecodeAccept::None, vec![], false),
        ] {
            let plan = plan_decoder(&decoder(accept), &both, &test, "r1").unwrap();
            assert_eq!(accepted(&plan), expected, "{accept:?}");
            assert_eq!(plan.target_pushed, pushed, "{accept:?}");
            let details = &plan.acceptance.as_ref().unwrap()["mocker_decode_first"]["models"];
            assert_eq!(details.as_object().unwrap().len(), expected.len());
        }

        let only_target = offered(&["target-model"]);
        let plan =
            plan_decoder(&decoder(SpecDecodeAccept::Draft), &only_target, &test, "r1").unwrap();
        assert!(accepted(&plan).is_empty());

        // An older frontend sends no offer: the decoder admits the target as before.
        let plan = plan_decoder(
            &decoder(SpecDecodeAccept::Offered),
            &request(&[]),
            &test,
            "r1",
        )
        .unwrap();
        assert!(plan.acceptance.is_none());
        assert!(plan.target_pushed);
    }

    #[test]
    fn an_annotation_overrides_what_the_decoder_accepts() {
        let options = decoder(SpecDecodeAccept::Offered);
        for (mode, expected) in [
            ("target", vec!["target-model"]),
            ("draft", vec!["draft-model"]),
            ("none", vec![]),
        ] {
            let mut request = offered(&["target-model", "draft-model"]);
            request.annotations = vec![format!("spec_decode_accept:{mode}")];
            let test = TestRequest::of(&request).unwrap();
            let plan = plan_decoder(&options, &request, &test, "r1").unwrap();
            assert_eq!(accepted(&plan), expected, "{mode}");
        }
        let mut request = offered(&["target-model"]);
        request.annotations = vec!["spec_decode_accept:some".to_string()];
        assert!(TestRequest::of(&request).is_err());
    }

    #[test]
    fn faults_come_from_annotations_and_fire_once_with_a_fault_dir() {
        let dir = tempfile::tempdir().unwrap();
        let options = MockerSpecDecode {
            fault_dir: Some(dir.path().to_path_buf()),
            ..decoder(SpecDecodeAccept::Offered)
        };
        let mut request = offered(&["target-model"]);
        request.annotations = vec![
            "spec_decode_test_id:t1".to_string(),
            "spec_decode_fault:decoder_refuse".to_string(),
        ];
        let test = TestRequest::of(&request).unwrap();
        let error = plan_decoder(&options, &request, &test, "r1").unwrap_err();
        assert_eq!(error.reason().as_str(), "capacity.worker_overloaded");
        plan_decoder(&options, &request, &test, "r2").unwrap();

        request.annotations = vec![
            "spec_decode_test_id:t2".to_string(),
            "spec_decode_fault:decoder_accept_version=2".to_string(),
            "spec_decode_fault:decoder_fail_after=3".to_string(),
        ];
        let test = TestRequest::of(&request).unwrap();
        let plan = plan_decoder(&options, &request, &test, "r1").unwrap();
        assert_eq!(plan.acceptance.unwrap()[format::BLOCK_KEY]["version"], 2);
        assert_eq!(plan.shape.fail_after, Some(3));

        request.annotations = vec!["spec_decode_fault:decoder_typo".to_string()];
        assert!(TestRequest::of(&request).is_err());
    }

    #[test]
    fn a_draft_prefill_refuses_a_prompt_built_for_the_target() {
        let options = MockerSpecDecode {
            draft_prefill: true,
            drop_token_ids: vec![99],
            ..Default::default()
        };
        let test = TestRequest::default();
        let mut prefill = request(&[]);
        let reason = |request: &PreprocessedRequest| {
            check_prefill(&options, request, &test)
                .unwrap_err()
                .reason()
                .to_string()
        };
        assert_eq!(reason(&prefill), "backend.protocol");

        format::set_request_block(
            &mut prefill.extra_args,
            format::prefill_block("draft-model"),
        );
        assert_eq!(reason(&prefill), "backend.protocol");
        prefill.token_ids = Arc::new(vec![1, 2]);
        check_prefill(&options, &prefill, &test).unwrap();

        let mut with_media = prefill.clone();
        with_media.encoder_result = Some(json!({}));
        assert_eq!(reason(&with_media), "backend.protocol");

        let mut unaccepted = prefill.clone();
        unaccepted.decode_admission = Some(DecodeAdmission {
            disaggregated_params: json!({ (format::BLOCK_KEY): format::accept_block(&["target-model"]) }),
        });
        assert_eq!(reason(&unaccepted), "backend.protocol");
    }

    #[test]
    fn a_session_decoder_takes_only_sessions_on_its_draft_decoder() {
        let options = MockerSpecDecode {
            session_decoder: Some("dd-0".to_string()),
            session_wait_ms: 40,
            ..Default::default()
        };
        let test = TestRequest::default();
        let session = |draft_decoder: &str| {
            let mut request = request(&[]);
            let descriptor = format::SessionDescriptor {
                descriptor: json!({"session": 7}),
                draft_decoder: Some(draft_decoder.to_string()),
            };
            format::set_request_block(&mut request.extra_args, descriptor.block());
            request
        };
        let plan = |request: &PreprocessedRequest, test: &TestRequest| {
            plan_session_decoder(&options, "dd-0", request, test, "r1")
        };
        let reason = |request: &PreprocessedRequest| {
            plan(request, &TestRequest::default())
                .unwrap_err()
                .reason()
                .to_string()
        };

        let shape = plan(&session("dd-0"), &test).unwrap();
        assert_eq!(shape.delay, Some(Duration::from_millis(40)));
        assert!(!shape.release);
        assert_eq!(reason(&session("dd-1")), "backend.protocol");
        // A block that names no draft decoder is taken: the pairing taint routed it.
        let mut unnamed = request(&[]);
        format::set_request_block(
            &mut unnamed.extra_args,
            json!({"version": 1, "descriptor": {"session": 7}}),
        );
        assert_eq!(
            plan(&unnamed, &test).unwrap().delay,
            Some(Duration::from_millis(40))
        );
        let mut unknown_version = request(&[]);
        format::set_request_block(
            &mut unknown_version.extra_args,
            json!({"version": 2, "descriptor": 7, "draft_decoder": "dd-0"}),
        );
        assert_eq!(reason(&unknown_version), "backend.protocol");
        let mut without_descriptor = request(&[]);
        format::set_request_block(
            &mut without_descriptor.extra_args,
            json!({"version": 1, "draft_decoder": "dd-0"}),
        );
        assert_eq!(reason(&without_descriptor), "backend.protocol");
        let mut two_roles = request(&[]);
        format::set_request_block(
            &mut two_roles.extra_args,
            json!({"version": 1, "descriptor": 7, "release_only": true}),
        );
        assert_eq!(reason(&two_roles), "backend.protocol");

        // Without the block: refused, staged KV or not.
        assert_eq!(reason(&request(&[])), "backend.protocol");
        let mut staged = request(&[]);
        staged.prefill_result = Some(PrefillResult {
            disaggregated_params: json!({}),
            prompt_tokens_details: None,
        });
        assert_eq!(reason(&staged), "backend.protocol");

        // A release: only with the prefill's handoff.
        format::set_request_block(&mut staged.extra_args, format::release_block());
        let shape = plan(&staged, &test).unwrap();
        assert!(shape.release);
        assert!(shape.delay.is_none());
        let mut bare = request(&[]);
        format::set_request_block(&mut bare.extra_args, format::release_block());
        assert_eq!(reason(&bare), "backend.protocol");

        // Faults override the wait and break the stream.
        let mut faulty = session("dd-0");
        faulty.annotations = vec![
            "spec_decode_fault:decoder_session_wait=5".to_string(),
            "spec_decode_fault:decoder_fail_after=2".to_string(),
        ];
        let shape = plan(&faulty, &TestRequest::of(&faulty).unwrap()).unwrap();
        assert_eq!(shape.delay, Some(Duration::from_millis(5)));
        assert_eq!(shape.fail_after, Some(2));
    }

    #[test]
    fn target_prefill_faults_come_from_annotations() {
        let options = MockerSpecDecode::default();
        let check = |annotation: &str| {
            let request = request(&[annotation]);
            check_target_prefill(&options, &TestRequest::of(&request).unwrap())
        };
        let error = check("spec_decode_fault:target_prefill_fail").unwrap_err();
        assert_eq!(error.reason().as_str(), "backend.disconnected");
        let shape = check("spec_decode_fault:target_prefill_delay=30").unwrap();
        assert_eq!(shape.delay, Some(Duration::from_millis(30)));
        assert_eq!(shape.fail_after, None);
        assert!(check("spec_decode_test_id:t1").unwrap().is_plain());

        // With a delay, the prefill fails once the delay is over.
        let request = request(&[
            "spec_decode_fault:target_prefill_fail",
            "spec_decode_fault:target_prefill_delay=30",
        ]);
        let shape = check_target_prefill(&options, &TestRequest::of(&request).unwrap()).unwrap();
        assert_eq!(shape.delay, Some(Duration::from_millis(30)));
        assert_eq!(shape.fail_after, Some(0));
    }

    /// A started decode-first engine of one worker with these speculative-decoding options.
    fn engine(worker_type: WorkerType, spec_decode: Value) -> crate::MockerExecutionContext {
        engine_with(worker_type, true, spec_decode)
    }

    /// A started engine of one worker with these speculative-decoding options.
    fn engine_with(
        worker_type: WorkerType,
        decode_first: bool,
        spec_decode: Value,
    ) -> crate::MockerExecutionContext {
        let args = MockerConfig::from_value(json!({
            "engine": {
                "worker_type": worker_type,
                "block_size": 4,
                "num_gpu_blocks": 256,
                "speedup_ratio": 1000.0
            },
            "dynamo": { "decode_first": decode_first, "spec_decode": spec_decode }
        }))
        .unwrap();
        let live =
            LiveEngine::start_with_config(args.clone(), 0, LiveEngineConfig::default()).unwrap();
        let engine = crate::MockerExecutionContext::new(args);
        assert!(engine.engines.set(vec![live]).is_ok());
        engine
    }

    fn decode(annotations: &[&str]) -> PreprocessedRequest {
        let mut request = offered(&["target-model", "draft-model"]);
        request.stop_conditions.max_tokens = Some(4);
        request.annotations = annotations.iter().map(|a| a.to_string()).collect();
        request
    }

    #[tokio::test]
    async fn a_decoder_accepts_the_offer_with_its_first_frame_then_decodes() {
        let engine = engine(WorkerType::Decode, json!({ "draft_model": "draft-model" }));
        let mut stream = engine
            .generate(SingleIn::new(decode(&["spec_decode_test_id:t1"])))
            .await
            .unwrap();
        let first = stream.next().await.unwrap().data.unwrap();
        assert!(first.token_ids.is_empty());
        let params = first.disaggregated_params.unwrap();
        assert_eq!(
            format::parse_acceptance(&params).unwrap().unwrap(),
            ["target-model", "draft-model"]
        );
        let tokens: usize = stream
            .map(|item| item.data.unwrap().token_ids.len())
            .collect::<Vec<_>>()
            .await
            .into_iter()
            .sum();
        assert_eq!(tokens, 4);
    }

    #[tokio::test]
    async fn a_decoder_fault_breaks_its_stream_after_some_tokens() {
        let engine = engine(WorkerType::Decode, json!({ "draft_model": "draft-model" }));
        let stream = engine
            .generate(SingleIn::new(decode(&[
                "spec_decode_fault:decoder_fail_after=2",
            ])))
            .await
            .unwrap();
        let items: Vec<_> = stream.collect().await;
        let tokens: usize = items
            .iter()
            .filter_map(|item| item.data.as_ref())
            .map(|data| data.token_ids.len())
            .sum();
        assert_eq!(tokens, 2);
        let error = items.last().unwrap().err().unwrap();
        assert_eq!(error.reason().as_str(), "backend.disconnected");

        let refused = engine
            .generate(SingleIn::new(decode(&["spec_decode_fault:decoder_refuse"])))
            .await
            .unwrap();
        let items: Vec<_> = refused.collect().await;
        assert_eq!(items.len(), 1);
        let error = items[0].err().unwrap();
        assert_eq!(error.reason().as_str(), "capacity.worker_overloaded");
    }

    /// A Topology B decode request: the target prefill's result, and the session `block`.
    fn session_decode(block: Option<Value>) -> PreprocessedRequest {
        let mut request = request(&[]);
        request.stop_conditions.max_tokens = Some(4);
        request.prefill_result = Some(PrefillResult {
            disaggregated_params: json!({}),
            prompt_tokens_details: None,
        });
        if let Some(block) = block {
            format::set_request_block(&mut request.extra_args, block);
        }
        request
    }

    fn errors(items: &[Annotated<LLMEngineOutput>]) -> Vec<String> {
        items
            .iter()
            .filter_map(|item| item.err())
            .map(|error| error.reason().to_string())
            .collect()
    }

    #[tokio::test]
    async fn a_session_decoder_decodes_a_session_and_ends_a_release_at_once() {
        let engine = engine_with(
            WorkerType::Decode,
            false,
            json!({ "session_decoder": "dd-0" }),
        );
        let session = format::SessionDescriptor {
            descriptor: json!({"session": 7}),
            draft_decoder: Some("dd-0".to_string()),
        };
        let items: Vec<_> = engine
            .generate(SingleIn::new(session_decode(Some(session.block()))))
            .await
            .unwrap()
            .collect()
            .await;
        assert!(errors(&items).is_empty(), "{items:?}");
        let tokens: usize = items
            .iter()
            .filter_map(|item| item.data.as_ref())
            .map(|data| data.token_ids.len())
            .sum();
        assert_eq!(tokens, 4);

        // A release ends at once, stopped or not, without a token, and is counted.
        for stop in [true, false] {
            let before = RELEASES.load(Ordering::Relaxed);
            let stream = engine
                .generate(SingleIn::new(session_decode(Some(format::release_block()))))
                .await
                .unwrap();
            if stop {
                stream.context().stop_generating();
            }
            let items: Vec<_> = tokio::time::timeout(Duration::from_secs(5), stream.collect())
                .await
                .unwrap();
            assert!(items.is_empty(), "{items:?}");
            assert!(RELEASES.load(Ordering::Relaxed) > before);
        }

        // A request without the block is refused, staged KV or not, as one from an older
        // frontend.
        let items: Vec<_> = engine
            .generate(SingleIn::new(session_decode(None)))
            .await
            .unwrap()
            .collect()
            .await;
        assert_eq!(errors(&items), ["backend.protocol"]);
        assert!(items.iter().all(|item| {
            item.data
                .as_ref()
                .is_none_or(|data| data.token_ids.is_empty())
        }));

        // A health-check probe skips the rules.
        let mut probe = session_decode(None);
        probe.is_probe = true;
        let items: Vec<_> = engine
            .generate(SingleIn::new(probe))
            .await
            .unwrap()
            .collect()
            .await;
        assert!(errors(&items).is_empty(), "{items:?}");
    }

    #[tokio::test]
    async fn a_plain_prefill_mode_runs_a_prefill_without_an_admission() {
        let mut prefill = request(&[]);
        prefill.stop_conditions.max_tokens = Some(1);
        let refusing = engine(WorkerType::Prefill, json!({}));
        let items: Vec<_> = refusing
            .generate(SingleIn::new(prefill.clone()))
            .await
            .unwrap()
            .collect()
            .await;
        assert!(items.iter().any(|item| item.err().is_some()));

        let plain = engine(WorkerType::Prefill, json!({ "plain_prefill": true }));
        let items: Vec<_> = plain
            .generate(SingleIn::new(prefill))
            .await
            .unwrap()
            .collect()
            .await;
        assert!(items.iter().all(|item| item.err().is_none()), "{items:?}");
    }
}
