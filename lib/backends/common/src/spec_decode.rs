// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The disaggregated speculative-decoding rules of engines served through
//! [`EngineAdapter`](crate::adapter::EngineAdapter). A prefill worker follows them, and so does
//! any worker that registered a speculative-decoding role or block; every other worker skips
//! them. Health-check probes skip them too. A request without the block passes every rule but
//! a draft prefill's and a Topology B target decoder's.
//!
//! - A request whose `extra_args.disagg_spec_decode` block is not a version-1 JSON object, has
//!   more than one role, has `draft_decoder` without `descriptor`, or has a `release_only`
//!   other than `true`, fails with `backend.protocol`. A target model's prefill worker
//!   registers no role and no block, and checks this too.
//! - A draft model's prefill worker refuses a request without a decode admission with
//!   `request.invalid_argument` (400), as the mocker does. A target's prefill worker runs one as
//!   a plain prefill. A draft prefill server's registration wrapper answers every request
//!   itself.
//! - A Topology B target decoder takes a decode request with a session's descriptor, unless the
//!   block names another draft decoder; a block that names none is routed by the pairing taint.
//!   It takes a release request (`release_only: true`) only with the target prefill's handoff:
//!   the engine takes the staged KV and frees it, and the adapter's deferred abort lets it
//!   receive the KV first when the frontend has stopped the request. It refuses anything else,
//!   a decode request without the block included, with `backend.protocol`.

use std::sync::Arc;

use dynamo_frontend_protocols::worker::llm_backend::LLMEngineOutput;
use dynamo_frontend_protocols::worker::preprocessor::PreprocessedRequest;
use dynamo_model_card::spec_decode::{
    self as format, Block, DRAFT_PREFILL_SERVER_KEY, ModelRole, SpecDecodeOrder, TargetDecode,
};
use dynamo_runtime::engine::AsyncEngineContext;
use dynamo_runtime::pipeline::{ManyOut, ResponseStream};
use dynamo_runtime::protocols::annotated::Annotated;
use dynamo_runtime::protocols::maybe_error::MaybeError;

use crate::disagg::DisaggregationMode;
use crate::engine::EngineConfig;
use crate::error::{DynamoError, ErrorType};

/// The speculative-decoding rules of one worker.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SpecDecodeRules {
    kind: WorkerKind,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum WorkerKind {
    /// Only the block check applies.
    Other,
    /// A draft model's prefill worker.
    DraftPrefill,
    /// A Topology B target decoder, and the draft decoder it is paired with, if it registered
    /// one.
    SessionDecoder { draft_decoder: Option<String> },
}

impl SpecDecodeRules {
    /// The rules of a worker in `mode` that registered `engine_config`; `None` for a worker
    /// other than a prefill worker that registered no speculative-decoding role or block.
    pub(crate) fn for_registration(
        engine_config: &EngineConfig,
        mode: DisaggregationMode,
    ) -> Option<Self> {
        let other = mode.is_prefill().then_some(Self {
            kind: WorkerKind::Other,
        });
        let Some(llm) = engine_config.llm.as_ref() else {
            return other;
        };
        if llm.model_role.is_none() && llm.disagg_spec_decode.is_none() {
            return other;
        }
        let role = llm.model_role.as_deref().and_then(ModelRole::parse);
        let order = match llm.disagg_spec_decode.as_ref().map(format::parse_block) {
            Some(Ok(Block::V1(block))) => block.order,
            _ => None,
        };
        let kind = match (role, order) {
            (Some(ModelRole::Draft), _)
                if mode.is_prefill()
                    && !engine_config
                        .runtime_data
                        .contains_key(DRAFT_PREFILL_SERVER_KEY) =>
            {
                WorkerKind::DraftPrefill
            }
            (Some(ModelRole::Target), Some(SpecDecodeOrder::Session)) if mode.is_decode() => {
                WorkerKind::SessionDecoder {
                    draft_decoder: llm.draft_decoder.clone(),
                }
            }
            _ => WorkerKind::Other,
        };
        Some(Self { kind })
    }

    /// Check `request`; the error is the request's refusal.
    pub(crate) fn check(&self, request: &PreprocessedRequest) -> Result<(), DynamoError> {
        format::check_exchange_version(request.extra_args.as_ref())
            .map_err(|error| protocol(format!("bad speculative-decoding block: {error}")))?;
        match &self.kind {
            WorkerKind::Other => Ok(()),
            WorkerKind::DraftPrefill if request.decode_admission.is_none() => {
                let message = "a decode-first prefill needs a decode admission";
                Err(DynamoError::builder()
                    .error_type(ErrorType::InvalidArgument)
                    .message(message)
                    .public_message(message)
                    .build())
            }
            WorkerKind::DraftPrefill => Ok(()),
            WorkerKind::SessionDecoder { draft_decoder } => {
                let decode = format::parse_target_decode(request.extra_args.as_ref())
                    .map_err(|error| protocol(format!("malformed session block: {error}")))?;
                match decode {
                    None => Err(no_session()),
                    Some(TargetDecode::Release) => {
                        if request.prefill_result.is_none() && request.bootstrap_info.is_none() {
                            return Err(protocol(
                                "a release request needs the target prefill's handoff".to_string(),
                            ));
                        }
                        Ok(())
                    }
                    Some(TargetDecode::Session(session)) => match session.draft_decoder {
                        Some(named) if draft_decoder.as_deref() != Some(named.as_str()) => {
                            Err(protocol(format!(
                                "the session runs on draft decoder {named:?}; this decoder is \
                                 paired with {draft_decoder:?}"
                            )))
                        }
                        _ => Ok(()),
                    },
                }
            }
        }
    }
}

/// A stream whose only item is `error`.
pub(crate) fn refused(
    error: DynamoError,
    ctx: Arc<dyn AsyncEngineContext>,
) -> ManyOut<Annotated<LLMEngineOutput>> {
    let stream = futures::stream::iter([Annotated::from_err(error)]);
    ResponseStream::new(Box::pin(stream), ctx)
}

fn no_session() -> DynamoError {
    protocol("a session target decoder needs the session block".to_string())
}

fn protocol(message: String) -> DynamoError {
    DynamoError::builder()
        .error_type(ErrorType::BackendProtocol)
        .message(message)
        .build()
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    use dynamo_frontend_protocols::worker::preprocessor::{
        BootstrapInfo, DecodeAdmission, PrefillResult,
    };
    use dynamo_frontend_protocols::worker::{OutputOptions, SamplingOptions, StopConditions};
    use dynamo_runtime::pipeline::{AsyncEngine, AsyncEngineContextProvider, Context};
    use futures::StreamExt;
    use futures::stream::BoxStream;
    use serde_json::{Value, json};

    use super::*;
    use crate::adapter::EngineAdapter;
    use crate::engine::{GenerateContext, LLMEngine, LlmRegistration, chunk};

    fn registration(
        role: Option<&str>,
        block: Option<Value>,
        draft_decoder: Option<&str>,
    ) -> EngineConfig {
        EngineConfig {
            llm: Some(LlmRegistration {
                model_role: role.map(str::to_string),
                disagg_spec_decode: block,
                draft_decoder: draft_decoder.map(str::to_string),
                ..Default::default()
            }),
            ..Default::default()
        }
    }

    fn session_decoder() -> SpecDecodeRules {
        SpecDecodeRules::for_registration(
            &registration(
                Some("target"),
                Some(json!({"version": 1, "order": "session"})),
                Some("dd-0"),
            ),
            DisaggregationMode::Decode,
        )
        .unwrap()
    }

    fn draft_prefill() -> SpecDecodeRules {
        SpecDecodeRules::for_registration(
            &registration(Some("draft"), Some(json!({"version": 1})), None),
            DisaggregationMode::Prefill,
        )
        .unwrap()
    }

    fn request(extra_args: Option<Value>) -> PreprocessedRequest {
        let mut request = PreprocessedRequest::builder()
            .model("model".to_string())
            .token_ids(vec![1, 2, 3])
            .stop_conditions(StopConditions::default())
            .sampling_options(SamplingOptions::default())
            .output_options(OutputOptions::default())
            .build()
            .unwrap();
        request.extra_args = extra_args;
        request
    }

    fn staged(mut request: PreprocessedRequest) -> PreprocessedRequest {
        request.prefill_result = Some(PrefillResult {
            disaggregated_params: json!({"remote_engine_id": "p-0"}),
            prompt_tokens_details: None,
        });
        request
    }

    fn session(draft_decoder: &str) -> Option<Value> {
        Some(json!({"disagg_spec_decode": {
            "version": 1, "descriptor": {"id": "s-1"}, "draft_decoder": draft_decoder
        }}))
    }

    fn release() -> Option<Value> {
        Some(json!({"disagg_spec_decode": {"version": 1, "release_only": true}}))
    }

    fn reason(error: DynamoError) -> (ErrorType, String) {
        (error.error_type(), error.to_string())
    }

    #[test]
    fn workers_without_a_role_or_block_have_no_rules_but_prefill_workers() {
        // A draft model alone, or a pairing alone, is not a role.
        let mut pairing_only = registration(None, None, Some("dd-0"));
        pairing_only.llm.as_mut().unwrap().draft_model = Some("draft".to_string());
        let unregistered = [
            EngineConfig::default(),
            registration(None, None, None),
            pairing_only,
        ];
        for config in &unregistered {
            for mode in [
                DisaggregationMode::Aggregated,
                DisaggregationMode::Decode,
                DisaggregationMode::Encode,
            ] {
                assert_eq!(SpecDecodeRules::for_registration(config, mode), None);
            }
            // A target model's prefill worker registers neither, and still checks a
            // request's block.
            assert_eq!(
                SpecDecodeRules::for_registration(config, DisaggregationMode::Prefill),
                Some(SpecDecodeRules {
                    kind: WorkerKind::Other
                })
            );
        }
    }

    #[test]
    fn a_request_block_at_another_version_is_a_protocol_error() {
        let rules = [
            draft_prefill(),
            session_decoder(),
            SpecDecodeRules::for_registration(
                &registration(Some("target"), None, None),
                DisaggregationMode::Prefill,
            )
            .unwrap(),
            SpecDecodeRules::for_registration(
                &registration(None, None, None),
                DisaggregationMode::Prefill,
            )
            .unwrap(),
        ];
        for rules in rules {
            for block in [
                json!({"version": 2}),
                json!("v1"),
                json!({"model": "draft"}),
                // One role per block.
                json!({"version": 1, "model": "draft", "offer": {"models": []}}),
                json!({"version": 1, "descriptor": 1, "release_only": true}),
                json!({"version": 1, "draft_decoder": "dd-0"}),
                json!({"version": 1, "release_only": false}),
            ] {
                let mut request = staged(request(Some(json!({"disagg_spec_decode": block}))));
                request.decode_admission = Some(DecodeAdmission {
                    disaggregated_params: json!({}),
                });
                let (error_type, message) = reason(rules.check(&request).unwrap_err());
                assert_eq!(error_type, ErrorType::BackendProtocol, "{message}");
                assert!(
                    message.contains("bad speculative-decoding block"),
                    "{message}"
                );
            }
        }
    }

    #[test]
    fn a_draft_prefill_needs_an_admission() {
        let rules = draft_prefill();
        let block = Some(json!({"disagg_spec_decode": {"version": 1, "model": "draft"}}));
        let (error_type, message) = reason(rules.check(&request(block.clone())).unwrap_err());
        assert_eq!(error_type, ErrorType::InvalidArgument);
        assert!(message.contains("needs a decode admission"), "{message}");

        let mut admitted = request(block);
        admitted.decode_admission = Some(DecodeAdmission {
            disaggregated_params: json!({"opaque": true}),
        });
        rules.check(&admitted).unwrap();
    }

    #[test]
    fn only_a_draft_models_prefill_worker_needs_an_admission() {
        let plain = request(None);
        for (role, mode) in [
            ("target", DisaggregationMode::Prefill),
            ("draft", DisaggregationMode::Decode),
            ("draft", DisaggregationMode::Aggregated),
        ] {
            let rules = SpecDecodeRules::for_registration(
                &registration(Some(role), Some(json!({"version": 1})), None),
                mode,
            )
            .unwrap();
            rules
                .check(&plain)
                .unwrap_or_else(|error| panic!("{role} {mode:?}: {error}"));
        }
        // A draft prefill server's registration wrapper refuses every request itself.
        let mut wrapper = registration(Some("draft"), Some(json!({"version": 1})), None);
        wrapper
            .runtime_data
            .insert(DRAFT_PREFILL_SERVER_KEY.to_string(), json!("10.0.0.1:9000"));
        let rules =
            SpecDecodeRules::for_registration(&wrapper, DisaggregationMode::Prefill).unwrap();
        rules.check(&plain).unwrap();
    }

    #[test]
    fn a_session_decoder_takes_sessions_on_its_draft_decoder() {
        let rules = session_decoder();
        rules.check(&staged(request(session("dd-0")))).unwrap();
        let (error_type, message) =
            reason(rules.check(&staged(request(session("dd-1")))).unwrap_err());
        assert_eq!(error_type, ErrorType::BackendProtocol);
        assert!(message.contains("draft decoder \"dd-1\""), "{message}");

        // A block that names no draft decoder is taken: the pairing taint routed it.
        let unnamed = Some(json!({"disagg_spec_decode": {"version": 1, "descriptor": "d"}}));
        rules.check(&staged(request(unnamed))).unwrap();

        for malformed in [
            json!({"version": 1, "descriptor": null}),
            json!({"version": 1, "descriptor": 1, "draft_decoder": ""}),
        ] {
            let malformed = Some(json!({"disagg_spec_decode": malformed}));
            let (error_type, message) =
                reason(rules.check(&staged(request(malformed))).unwrap_err());
            assert_eq!(error_type, ErrorType::BackendProtocol);
            assert!(message.contains("malformed session block"), "{message}");
        }

        // Paired with no draft decoder, it takes no session.
        let unpaired = SpecDecodeRules::for_registration(
            &registration(
                Some("target"),
                Some(json!({"version": 1, "order": "session"})),
                None,
            ),
            DisaggregationMode::Decode,
        )
        .unwrap();
        assert_eq!(
            unpaired
                .check(&staged(request(session("dd-0"))))
                .unwrap_err()
                .error_type(),
            ErrorType::BackendProtocol
        );
    }

    #[test]
    fn a_session_decoder_refuses_a_decode_request_without_a_session_or_release() {
        let rules = session_decoder();
        let mut bootstrapped = request(Some(json!({"other": true})));
        bootstrapped.bootstrap_info = Some(BootstrapInfo::default());
        // Staged KV no longer lets a request without the block through.
        for refused in [
            request(None),
            staged(request(None)),
            bootstrapped,
            staged(request(Some(json!({"disagg_spec_decode": {"version": 1}})))),
            staged(request(Some(json!({"disagg_spec_decode": {
                "version": 1, "session": {"draft_prefill": null}
            }})))),
        ] {
            let (error_type, message) = reason(rules.check(&refused).unwrap_err());
            assert_eq!(error_type, ErrorType::BackendProtocol);
            assert!(message.contains("needs the session block"), "{message}");
        }
    }

    #[test]
    fn a_session_decoder_takes_a_release_only_with_the_prefills_handoff() {
        let rules = session_decoder();
        rules.check(&staged(request(release()))).unwrap();
        let mut bootstrapped = request(release());
        bootstrapped.bootstrap_info = Some(BootstrapInfo::default());
        rules.check(&bootstrapped).unwrap();

        let (error_type, message) = reason(rules.check(&request(release())).unwrap_err());
        assert_eq!(error_type, ErrorType::BackendProtocol);
        assert!(
            message.contains("needs the target prefill's handoff"),
            "{message}"
        );
    }

    #[test]
    fn a_decode_first_target_decoder_has_no_session_rule() {
        let rules = SpecDecodeRules::for_registration(
            &registration(
                Some("target"),
                Some(json!({"version": 1, "order": "decode_first"})),
                None,
            ),
            DisaggregationMode::Decode,
        )
        .unwrap();
        rules.check(&request(None)).unwrap();
    }

    /// Counts the requests that reach it and the aborts it gets. Each stream yields a token,
    /// then ends, cancelled if its request was stopped.
    struct CountingEngine {
        served: Arc<AtomicUsize>,
        aborts: Arc<AtomicUsize>,
    }

    #[async_trait::async_trait]
    impl LLMEngine for CountingEngine {
        async fn start(&self, _worker_id: u64) -> Result<EngineConfig, DynamoError> {
            Ok(EngineConfig::default())
        }

        async fn generate(
            &self,
            _request: PreprocessedRequest,
            ctx: GenerateContext,
        ) -> Result<BoxStream<'static, Result<LLMEngineOutput, DynamoError>>, DynamoError> {
            self.served.fetch_add(1, Ordering::SeqCst);
            let terminal = if ctx.inner_arc().is_stopped() {
                LLMEngineOutput::cancelled()
            } else {
                LLMEngineOutput::length()
            };
            Ok(Box::pin(futures::stream::iter([
                Ok(chunk::token(7)),
                Ok(terminal),
            ])))
        }

        async fn abort(&self, _ctx: Arc<dyn AsyncEngineContext>) {
            self.aborts.fetch_add(1, Ordering::SeqCst);
        }

        async fn cleanup(&self) -> Result<(), DynamoError> {
            Ok(())
        }
    }

    /// An adapter over a [`CountingEngine`] with `rules`, and the engine's counts of requests
    /// served and aborts.
    fn adapter(
        rules: Option<SpecDecodeRules>,
        mode: DisaggregationMode,
    ) -> (EngineAdapter, Arc<AtomicUsize>, Arc<AtomicUsize>) {
        let served = Arc::new(AtomicUsize::new(0));
        let aborts = Arc::new(AtomicUsize::new(0));
        let engine = CountingEngine {
            served: served.clone(),
            aborts: aborts.clone(),
        };
        let adapter = EngineAdapter::new(Arc::new(engine), mode).with_spec_decode(rules);
        (adapter, served, aborts)
    }

    async fn errors(adapter: &EngineAdapter, request: PreprocessedRequest) -> Vec<ErrorType> {
        let stream = adapter.generate(Context::new(request)).await.unwrap();
        let items: Vec<_> = stream.collect().await;
        items
            .into_iter()
            .filter_map(|item| item.error.map(|error| error.error_type()))
            .collect()
    }

    #[tokio::test]
    async fn the_adapter_refuses_a_request_before_its_engine_sees_it() {
        let (decoder, served, _) = adapter(Some(session_decoder()), DisaggregationMode::Decode);
        for refused in [
            request(None),
            staged(request(None)),
            request(release()),
            staged(request(session("dd-1"))),
            staged(request(Some(json!({"disagg_spec_decode": {"version": 2}})))),
        ] {
            assert_eq!(
                errors(&decoder, refused).await,
                [ErrorType::BackendProtocol]
            );
        }
        let (prefill, prefills, _) = adapter(Some(draft_prefill()), DisaggregationMode::Prefill);
        assert_eq!(
            errors(&prefill, request(None)).await,
            [ErrorType::InvalidArgument]
        );
        assert_eq!(served.load(Ordering::SeqCst), 0);
        assert_eq!(prefills.load(Ordering::SeqCst), 0);

        // Probes, and every request to a worker without rules, skip the rules.
        let mut probe = request(None);
        probe.is_probe = true;
        assert_eq!(errors(&decoder, probe).await, []);
        assert_eq!(served.load(Ordering::SeqCst), 1);
        let (plain, plain_served, _) = adapter(None, DisaggregationMode::Decode);
        let block = Some(json!({"disagg_spec_decode": {"version": 2}}));
        assert_eq!(errors(&plain, request(block)).await, []);
        assert_eq!(plain_served.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn an_unregistered_prefill_worker_refuses_only_a_block_at_another_version() {
        let rules = SpecDecodeRules::for_registration(
            &EngineConfig::default(),
            DisaggregationMode::Prefill,
        );
        let (prefill, served, _) = adapter(rules, DisaggregationMode::Prefill);
        let (plain, plain_served, _) = adapter(None, DisaggregationMode::Prefill);
        let version_two = Some(json!({"disagg_spec_decode": {"version": 2, "model": "m"}}));
        assert_eq!(
            errors(&prefill, request(version_two)).await,
            [ErrorType::BackendProtocol]
        );
        assert_eq!(served.load(Ordering::SeqCst), 0);

        // A request without the block, or with a version-1 block, is served as by a worker
        // without rules.
        let collect = |adapter: EngineAdapter, request| async move {
            let stream = adapter.generate(Context::new(request)).await.unwrap();
            let items: Vec<_> = stream.collect().await;
            serde_json::to_value(items).unwrap()
        };
        let version_one = Some(json!({"disagg_spec_decode": {"version": 1, "model": "m"}}));
        for extra_args in [None, Some(json!({"other": true})), version_one] {
            assert_eq!(
                collect(prefill.clone(), request(extra_args.clone())).await,
                collect(plain.clone(), request(extra_args)).await,
            );
        }
        assert_eq!(served.load(Ordering::SeqCst), 3);
        assert_eq!(plain_served.load(Ordering::SeqCst), 3);
    }

    #[tokio::test]
    async fn the_adapter_serves_a_stopped_release_and_aborts_it_once_it_has_the_kv() {
        let (decoder, served, aborts) =
            adapter(Some(session_decoder()), DisaggregationMode::Decode);
        let input = Context::new(staged(request(release())));
        input.context().stop_generating();
        let items = decoder
            .generate(input)
            .await
            .unwrap()
            .collect::<Vec<_>>()
            .await;
        assert!(items.iter().all(|item| item.error.is_none()));
        assert_eq!(served.load(Ordering::SeqCst), 1);
        // The adapter aborts a stopped decode request with staged KV only after its first
        // token, once the engine has taken the KV.
        tokio::time::timeout(Duration::from_secs(5), async {
            while aborts.load(Ordering::SeqCst) == 0 {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("the release is aborted once its KV arrived");
    }

    #[tokio::test]
    async fn the_adapter_refuses_a_stopped_decode_without_a_block_at_once() {
        let (decoder, served, _) = adapter(Some(session_decoder()), DisaggregationMode::Decode);
        let input = Context::new(staged(request(None)));
        input.context().stop_generating();
        let stream = decoder.generate(input).await.unwrap();
        let items = tokio::time::timeout(Duration::from_secs(5), stream.collect::<Vec<_>>())
            .await
            .unwrap();
        let errors = items
            .into_iter()
            .filter_map(|item| item.error.map(|error| error.error_type()))
            .collect::<Vec<_>>();
        assert_eq!(errors, [ErrorType::BackendProtocol]);
        assert_eq!(served.load(Ordering::SeqCst), 0);
    }
}
