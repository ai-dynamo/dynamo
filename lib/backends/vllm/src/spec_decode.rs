// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Disaggregated speculative decoding on a vLLM sidecar worker: the card fields its settings
//! register, and how a request's speculative-decoding fields reach vLLM.
//!
//! The common backend's `EngineAdapter` checks each request against the worker's registration
//! before it reaches this engine: the block's version, a draft prefill's admission, and a
//! Topology B target decoder's session and pairing. This module converts the requests that
//! pass:
//!
//! - Every worker takes `extra_args.disagg_spec_decode` out of the request. The block is
//!   Dynamo's, and the conversion refuses an `extra_args` key it does not know.
//! - A prefill with a decode admission merges the admission's `disaggregated_params` into
//!   `kv_transfer_params`, which reach vLLM's KV connector. Where the caller's
//!   `kv_transfer_params` set the same key, the caller's value stays, and `do_remote_decode`
//!   stays `true`, as the in-process worker lets the connector's own parameters win. A prefill
//!   without an admission runs as a plain prefill. An admission whose parameters are not a
//!   JSON object counts as none, as the in-process worker reads one: a draft model's prefill
//!   worker refuses it, and any other prefill worker runs a plain prefill.
//! - A Topology B target decoder puts each session's descriptor in the prefill's handoff, which
//!   becomes the decode request's `kv_transfer_params`: under the key its settings name
//!   (`disagg_spec_decode` by default), as the descriptor's JSON text, which the engine plugin
//!   parses. A release request gets the text `{"release_only":true}` there instead, so that
//!   vLLM receives the staged KV and frees it. The in-process worker passes both in the same
//!   place and form. vLLM's gRPC request carries `kv_transfer_params` as a protobuf `Struct`,
//!   which turns every number into a double and refuses an integer above 2^53; a string
//!   arrives unchanged. The decoder refuses with `backend.protocol` a session or release
//!   request without a handoff, and one whose handoff already has the key, which is the KV
//!   connector's. A health-check probe gets nothing. The decoder registers its block with
//!   `release_only: true`, so the frontend sends it releases.

use dynamo_backend_common::{
    DisaggregationMode, DynamoError, ErrorType, LlmRegistration, PreprocessedRequest,
};
use dynamo_model_card::spec_decode::{
    self as format, Block, DEFAULT_DESCRIPTOR_KEY, ModelRole, SpecDecodeOrder, TargetDecode,
};
use serde::Deserialize;
use serde_json::{Map, Value};

use crate::client;

const KV_TRANSFER_PARAMS: &str = "kv_transfer_params";

/// A vLLM sidecar worker's speculative-decoding settings: its card fields, and the key under
/// which a Topology B target decoder passes each session's descriptor to vLLM. All unset by
/// default: the worker registers none and serves as before.
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VllmSpecDecodeOptions {
    /// The card's `model_role`: `target` on a target model's decoders, `draft` on a draft
    /// model's prefill workers.
    #[serde(default)]
    pub model_role: Option<String>,
    /// The draft model's name, on a target model's decoders.
    #[serde(default)]
    pub draft_model: Option<String>,
    /// The card's versioned `disagg_spec_decode` block.
    #[serde(default)]
    pub disagg_spec_decode: Option<Value>,
    /// Topology B: the draft decoder this worker is paired with, published as its pairing
    /// taint.
    #[serde(default)]
    pub draft_decoder: Option<String>,
    /// Topology B target decoder: the `kv_transfer_params` key under which each request's
    /// session descriptor reaches vLLM, as the descriptor's JSON text. `None` means
    /// `disagg_spec_decode`.
    #[serde(default)]
    pub descriptor_key: Option<String>,
}

impl VllmSpecDecodeOptions {
    /// Refuse settings a worker in `mode` cannot serve. A Topology B target decoder needs the
    /// draft decoder it is paired with, as the mocker does. The descriptor key, when set, must
    /// not be empty. Registration checks the card fields.
    pub(crate) fn validate(&self, mode: DisaggregationMode) -> Result<(), DynamoError> {
        if self.descriptor_key.as_deref() == Some("") {
            return Err(client::invalid_argument(
                "`descriptor_key` (`--spec-decode-descriptor-key` on the sidecar) must not be empty",
            ));
        }
        if self.is_session_decoder(mode) && self.draft_decoder.is_none() {
            return Err(client::invalid_argument(
                "a session target decoder needs `draft_decoder` (`--spec-decode-draft-decoder` on the sidecar): the draft decoder it is paired with",
            ));
        }
        Ok(())
    }

    /// The key under which a Topology B target decoder in `mode` passes each session's
    /// descriptor to vLLM, `disagg_spec_decode` unless set; `None` on any other worker.
    pub(crate) fn descriptor_key(&self, mode: DisaggregationMode) -> Option<String> {
        self.is_session_decoder(mode).then(|| {
            self.descriptor_key
                .clone()
                .unwrap_or_else(|| DEFAULT_DESCRIPTOR_KEY.to_string())
        })
    }

    /// Publish the card fields in `registration`. A Topology B target decoder in `mode` adds
    /// `release_only: true` to its block: it takes a release request.
    pub(crate) fn register(&self, registration: &mut LlmRegistration, mode: DisaggregationMode) {
        registration.model_role.clone_from(&self.model_role);
        registration.draft_model.clone_from(&self.draft_model);
        registration
            .disagg_spec_decode
            .clone_from(&self.disagg_spec_decode);
        if self.is_session_decoder(mode)
            && let Some(block) = registration.disagg_spec_decode.as_mut()
        {
            format::mark_takes_release(block);
        }
        registration.draft_decoder.clone_from(&self.draft_decoder);
    }

    /// Whether this is a draft model's prefill worker in `mode`.
    pub(crate) fn is_draft_prefill(&self, mode: DisaggregationMode) -> bool {
        mode.is_prefill()
            && self.model_role.as_deref().and_then(ModelRole::parse) == Some(ModelRole::Draft)
    }

    fn is_session_decoder(&self, mode: DisaggregationMode) -> bool {
        let is_target =
            self.model_role.as_deref().and_then(ModelRole::parse) == Some(ModelRole::Target);
        let is_session = matches!(
            self.disagg_spec_decode.as_ref().map(format::parse_block),
            Some(Ok(Block::V1(block))) if block.order == Some(SpecDecodeOrder::Session)
        );
        mode.is_decode() && is_target && is_session
    }
}

/// Convert `request`'s speculative-decoding fields before the request is built for vLLM.
/// `descriptor_key` is the worker's [`VllmSpecDecodeOptions::descriptor_key`], and
/// `draft_prefill` its [`VllmSpecDecodeOptions::is_draft_prefill`]. A health-check probe gets no
/// descriptor, as the common backend's rules skip it.
pub(crate) fn prepare_request(
    request: &mut PreprocessedRequest,
    mode: DisaggregationMode,
    descriptor_key: Option<&str>,
    draft_prefill: bool,
) -> Result<(), DynamoError> {
    if let Some(key) = descriptor_key
        && !request.is_probe
    {
        let decode = format::parse_target_decode(request.extra_args.as_ref())
            .map_err(|error| protocol(format!("malformed session block: {error}")))?;
        match decode {
            Some(TargetDecode::Session(session)) => {
                put_descriptor(request, key, &session.descriptor)?
            }
            Some(TargetDecode::Release) => {
                put_descriptor(request, key, &format::release_descriptor())?
            }
            None => {}
        }
    }
    if let Some(extra) = request.extra_args.as_mut().and_then(Value::as_object_mut) {
        extra.remove(format::BLOCK_KEY);
    }
    if mode.is_prefill()
        && let Some(admission) = request.decode_admission.as_ref()
    {
        match admission.disaggregated_params.as_object() {
            Some(admission) => merge_admission(&mut request.extra_args, admission),
            None if draft_prefill => return Err(no_admission()),
            None => {}
        }
    }
    Ok(())
}

/// A draft model's prefill worker refuses a prefill without a usable decode admission, with
/// the common backend's reason.
fn no_admission() -> DynamoError {
    let message = "a decode-first prefill needs a decode admission";
    DynamoError::builder()
        .error_type(ErrorType::InvalidArgument)
        .message(message)
        .public_message(message)
        .build()
}

/// Put a session's `descriptor`, or a release's, in the prefill's handoff, which becomes the
/// decode request's `kv_transfer_params`: under `key`, as the descriptor's compact JSON text.
/// Refuses a request without a handoff, and one whose handoff already has `key`: the KV
/// connector's value stays its own.
fn put_descriptor(
    request: &mut PreprocessedRequest,
    key: &str,
    descriptor: &Value,
) -> Result<(), DynamoError> {
    let prefill_result = request.prefill_result.as_mut().ok_or_else(|| {
        protocol("a session decode request needs a prefill handoff to carry its descriptor")
    })?;
    let handoff = prefill_result
        .disaggregated_params
        .as_object_mut()
        .ok_or_else(|| protocol("the prefill handoff is not a JSON object"))?;
    if handoff.contains_key(key) {
        return Err(protocol(format!(
            "the prefill handoff already has the descriptor key {key:?}; the descriptor needs a \
             key the KV connector does not use"
        )));
    }
    handoff.insert(key.to_string(), Value::String(descriptor.to_string()));
    Ok(())
}

/// Merge a decode admission's parameters under the caller's `extra_args.kv_transfer_params`.
/// Extra arguments or caller parameters that are not JSON objects are left for the conversion
/// to refuse.
fn merge_admission(extra_args: &mut Option<Value>, admission: &Map<String, Value>) {
    let Value::Object(extra) = extra_args.get_or_insert_with(|| Value::Object(Map::new())) else {
        return;
    };
    let mut params = admission.clone();
    match extra.remove(KV_TRANSFER_PARAMS) {
        None => {}
        Some(Value::Object(caller)) => params.extend(caller),
        Some(other) => {
            extra.insert(KV_TRANSFER_PARAMS.to_string(), other);
            return;
        }
    }
    extra.insert(KV_TRANSFER_PARAMS.to_string(), Value::Object(params));
}

/// A peer broke the protocol: `backend.protocol`, which the frontend does not retry.
fn protocol(message: impl Into<String>) -> DynamoError {
    DynamoError::builder()
        .error_type(ErrorType::BackendProtocol)
        .message(message)
        .build()
}

#[cfg(test)]
mod tests {
    use dynamo_frontend_protocols::worker::preprocessor::{DecodeAdmission, PrefillResult};
    use dynamo_frontend_protocols::worker::{OutputOptions, SamplingOptions, StopConditions};
    use serde_json::json;

    use super::*;

    fn options(role: &str, block: Value, descriptor_key: Option<&str>) -> VllmSpecDecodeOptions {
        VllmSpecDecodeOptions {
            model_role: Some(role.to_string()),
            draft_model: (role == "target").then(|| "draft".to_string()),
            disagg_spec_decode: Some(block),
            draft_decoder: Some("dd-0".to_string()),
            descriptor_key: descriptor_key.map(str::to_string),
        }
    }

    fn session_decoder() -> VllmSpecDecodeOptions {
        options(
            "target",
            json!({"version": 1, "order": "session"}),
            Some("session_descriptor"),
        )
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

    #[test]
    fn a_session_target_decoder_needs_its_pairing_and_defaults_its_descriptor_key() {
        let decode = DisaggregationMode::Decode;
        let mut decoder = session_decoder();
        decoder.validate(decode).unwrap();
        assert_eq!(
            decoder.descriptor_key(decode).as_deref(),
            Some("session_descriptor")
        );
        let unpaired = VllmSpecDecodeOptions {
            draft_decoder: None,
            ..session_decoder()
        };
        let error = unpaired.validate(decode).unwrap_err();
        assert!(
            error.to_string().contains("--spec-decode-draft-decoder"),
            "{error}"
        );
        // Without a key, the default.
        decoder.descriptor_key = None;
        decoder.validate(decode).unwrap();
        assert_eq!(
            decoder.descriptor_key(decode).as_deref(),
            Some("disagg_spec_decode")
        );
        decoder.descriptor_key = Some(String::new());
        let error = decoder.validate(decode).unwrap_err();
        assert!(error.to_string().contains("must not be empty"), "{error}");

        // Any other worker needs none, and ignores one.
        let others = [
            (session_decoder(), DisaggregationMode::Prefill),
            (
                options(
                    "target",
                    json!({"version": 1, "order": "decode_first"}),
                    Some("key"),
                ),
                decode,
            ),
            (options("draft", json!({"version": 1}), Some("key")), decode),
            (VllmSpecDecodeOptions::default(), decode),
        ];
        for (options, mode) in others {
            let mut without_key = options.clone();
            without_key.descriptor_key = None;
            without_key.draft_decoder = None;
            without_key.validate(mode).unwrap();
            assert_eq!(options.descriptor_key(mode), None, "{options:?} {mode:?}");
        }
    }

    #[test]
    fn registration_publishes_the_card_fields() {
        let mut registration = LlmRegistration::default();
        session_decoder().register(&mut registration, DisaggregationMode::Decode);
        assert_eq!(registration.model_role.as_deref(), Some("target"));
        assert_eq!(registration.draft_model.as_deref(), Some("draft"));
        // A session target decoder takes a release request.
        assert_eq!(
            registration.disagg_spec_decode,
            Some(json!({"version": 1, "order": "session", "release_only": true}))
        );
        assert_eq!(registration.draft_decoder.as_deref(), Some("dd-0"));

        // Any other worker publishes its block as given.
        for (options, mode) in [
            (session_decoder(), DisaggregationMode::Prefill),
            (
                options(
                    "target",
                    json!({"version": 1, "order": "decode_first"}),
                    None,
                ),
                DisaggregationMode::Decode,
            ),
            (
                options("draft", json!({"version": 1}), None),
                DisaggregationMode::Prefill,
            ),
        ] {
            let mut registration = LlmRegistration::default();
            options.register(&mut registration, mode);
            assert_eq!(registration.disagg_spec_decode, options.disagg_spec_decode);
        }

        let mut plain = LlmRegistration::default();
        VllmSpecDecodeOptions::default().register(&mut plain, DisaggregationMode::Decode);
        assert!(plain.model_role.is_none() && plain.disagg_spec_decode.is_none());
        assert!(plain.draft_model.is_none() && plain.draft_decoder.is_none());
    }

    #[test]
    fn every_worker_takes_the_block_out() {
        for mode in [
            DisaggregationMode::Aggregated,
            DisaggregationMode::Prefill,
            DisaggregationMode::Decode,
        ] {
            let mut prepared = request(Some(json!({
                "disagg_spec_decode": {"version": 1, "model": "draft"},
                "bypass_prefix_cache": true,
            })));
            prepare_request(&mut prepared, mode, None, false).unwrap();
            assert_eq!(
                prepared.extra_args,
                Some(json!({"bypass_prefix_cache": true})),
                "{mode:?}"
            );
        }
        let mut plain = request(None);
        prepare_request(&mut plain, DisaggregationMode::Aggregated, None, false).unwrap();
        assert_eq!(plain.extra_args, None);
    }

    #[test]
    fn a_prefill_merges_its_admission_under_the_callers_parameters() {
        let mut prefill = request(Some(json!({
            "disagg_spec_decode": {"version": 1, "model": "draft"},
            "kv_transfer_params": {"shared": "caller", "caller_only": 1},
        })));
        prefill.decode_admission = Some(DecodeAdmission {
            disaggregated_params: json!({"shared": "decoder", "blocks": [7, 8]}),
        });
        prepare_request(&mut prefill, DisaggregationMode::Prefill, None, false).unwrap();
        assert_eq!(
            prefill.extra_args,
            Some(json!({"kv_transfer_params": {
                "shared": "caller", "caller_only": 1, "blocks": [7, 8]
            }}))
        );

        // Without extra arguments, and on a plain decode-first prefill.
        let mut plain = request(None);
        plain.decode_admission = Some(DecodeAdmission {
            disaggregated_params: json!({"blocks": [1]}),
        });
        prepare_request(&mut plain, DisaggregationMode::Prefill, None, false).unwrap();
        assert_eq!(
            plain.extra_args,
            Some(json!({"kv_transfer_params": {"blocks": [1]}}))
        );

        // Without an admission, a prefill runs as a plain prefill.
        let mut unadmitted = request(None);
        prepare_request(&mut unadmitted, DisaggregationMode::Prefill, None, false).unwrap();
        assert_eq!(unadmitted.extra_args, None);

        // Only a prefill reads an admission.
        let mut decode = request(None);
        decode.decode_admission = Some(DecodeAdmission {
            disaggregated_params: json!({"blocks": [1]}),
        });
        prepare_request(&mut decode, DisaggregationMode::Decode, None, false).unwrap();
        assert_eq!(decode.extra_args, None);

        // A draft prefill merges an admission as any prefill does.
        let mut draft = request(None);
        draft.decode_admission = Some(DecodeAdmission {
            disaggregated_params: json!({"blocks": [2]}),
        });
        prepare_request(&mut draft, DisaggregationMode::Prefill, None, true).unwrap();
        assert_eq!(
            draft.extra_args,
            Some(json!({"kv_transfer_params": {"blocks": [2]}}))
        );
    }

    #[test]
    fn an_admission_that_is_not_an_object_counts_as_none() {
        let malformed = || {
            let mut malformed = request(None);
            malformed.decode_admission = Some(DecodeAdmission {
                disaggregated_params: json!([1]),
            });
            malformed
        };
        // A target prefill runs a plain prefill, as the in-process worker does.
        let mut target = malformed();
        prepare_request(&mut target, DisaggregationMode::Prefill, None, false).unwrap();
        assert_eq!(target.extra_args, None);

        // A draft prefill refuses it, as it refuses a prefill without an admission.
        let error =
            prepare_request(&mut malformed(), DisaggregationMode::Prefill, None, true).unwrap_err();
        assert_eq!(error.error_type(), ErrorType::InvalidArgument);
        assert!(
            error.to_string().contains("needs a decode admission"),
            "{error}"
        );
    }

    #[test]
    fn only_a_draft_models_prefill_worker_is_a_draft_prefill() {
        let draft = options("draft", json!({"version": 1}), None);
        assert!(draft.is_draft_prefill(DisaggregationMode::Prefill));
        assert!(!draft.is_draft_prefill(DisaggregationMode::Decode));
        assert!(!session_decoder().is_draft_prefill(DisaggregationMode::Prefill));
        assert!(!VllmSpecDecodeOptions::default().is_draft_prefill(DisaggregationMode::Prefill));
    }

    /// A descriptor with a value of every JSON kind, and an integer a double cannot hold.
    fn descriptor() -> Value {
        json!({
            "session_id": "s-1",
            "slot": 7,
            "epoch": 9_007_199_254_740_993_u64,
            "weight": 0.25,
            "ready": false,
            "lease": null,
            "endpoint": {"host": "10.0.0.7", "port": 5600},
        })
    }

    /// A decode request for a session on `dd-0`, with the prefill's handoff if there is one.
    fn session_request(handoff: Option<Value>) -> PreprocessedRequest {
        handed_off(
            json!({"version": 1, "descriptor": descriptor(), "draft_decoder": "dd-0"}),
            handoff,
        )
    }

    /// A release request, with the prefill's handoff if there is one.
    fn release_request(handoff: Option<Value>) -> PreprocessedRequest {
        handed_off(json!({"version": 1, "release_only": true}), handoff)
    }

    fn handed_off(block: Value, handoff: Option<Value>) -> PreprocessedRequest {
        let mut request = request(Some(json!({ "disagg_spec_decode": block })));
        request.prefill_result = handoff.map(|disaggregated_params| PrefillResult {
            disaggregated_params,
            prompt_tokens_details: None,
        });
        request
    }

    /// Prepare `request` on a session target decoder.
    fn prepare_decode(request: &mut PreprocessedRequest) -> Result<(), DynamoError> {
        let key = session_decoder().descriptor_key(DisaggregationMode::Decode);
        prepare_request(request, DisaggregationMode::Decode, key.as_deref(), false)
    }

    #[test]
    fn a_session_decoder_passes_the_descriptor_as_json_text_in_the_handoff() {
        let mut decode = session_request(Some(json!({"remote_engine_id": "p-0"})));
        prepare_decode(&mut decode).unwrap();
        assert_eq!(decode.extra_args, Some(json!({})));
        let handoff = &decode.prefill_result.as_ref().unwrap().disaggregated_params;
        assert_eq!(handoff["remote_engine_id"], json!("p-0"));
        let text = handoff["session_descriptor"]
            .as_str()
            .expect("one string")
            .to_string();
        assert_eq!(serde_json::from_str::<Value>(&text).unwrap(), descriptor());

        // vLLM's gRPC request carries the text unchanged. As a `Struct` number, the integer above
        // 2^53 would be refused.
        let wire = crate::convert::build_generate_request(
            decode,
            "session".to_string(),
            DisaggregationMode::Decode,
            true,
        )
        .unwrap();
        let Some(crate::proto::kv_cache_parameters::KvTransferParamsEncoding::KvTransferParams(
            kv_struct,
        )) = wire.kv.unwrap().kv_transfer_params_encoding
        else {
            panic!("missing kv_transfer_params");
        };
        let kv = dynamo_backend_common::transport::struct_to_json_v14(
            kv_struct,
            "vLLM",
            KV_TRANSFER_PARAMS,
        )
        .unwrap();
        assert_eq!(kv["session_descriptor"], json!(text));
    }

    #[test]
    fn a_session_decoder_refuses_a_handoff_that_already_has_the_key() {
        let handoff = json!({"remote_engine_id": "p-0", "session_descriptor": "connector"});
        let mut decode = session_request(Some(handoff.clone()));
        let error = prepare_decode(&mut decode).unwrap_err();
        assert_eq!(error.error_type(), ErrorType::BackendProtocol);
        assert!(
            error.to_string().contains("\"session_descriptor\""),
            "{error}"
        );
        // The connector's value is not replaced.
        assert_eq!(decode.prefill_result.unwrap().disaggregated_params, handoff);
    }

    #[test]
    fn a_session_decoder_refuses_a_session_without_a_handoff() {
        let error = prepare_decode(&mut session_request(None)).unwrap_err();
        assert_eq!(error.error_type(), ErrorType::BackendProtocol);
        assert!(
            error.to_string().contains("needs a prefill handoff"),
            "{error}"
        );
    }

    #[test]
    fn a_release_passes_its_marker_as_json_text_in_the_handoff() {
        let mut release = release_request(Some(json!({"remote_engine_id": "p-0"})));
        prepare_decode(&mut release).unwrap();
        assert_eq!(release.extra_args, Some(json!({})));
        assert_eq!(
            release.prefill_result.unwrap().disaggregated_params,
            json!({"remote_engine_id": "p-0", "session_descriptor": r#"{"release_only":true}"#})
        );

        let error = prepare_decode(&mut release_request(None)).unwrap_err();
        assert_eq!(error.error_type(), ErrorType::BackendProtocol);
        assert!(
            error.to_string().contains("needs a prefill handoff"),
            "{error}"
        );
        let taken = json!({"remote_engine_id": "p-0", "session_descriptor": "connector"});
        let mut collides = release_request(Some(taken.clone()));
        let error = prepare_decode(&mut collides).unwrap_err();
        assert_eq!(error.error_type(), ErrorType::BackendProtocol);
        assert_eq!(collides.prefill_result.unwrap().disaggregated_params, taken);
    }

    #[test]
    fn the_descriptor_key_defaults_to_the_blocks_name() {
        let mut decoder = session_decoder();
        decoder.descriptor_key = None;
        let key = decoder.descriptor_key(DisaggregationMode::Decode);
        assert_eq!(key.as_deref(), Some("disagg_spec_decode"));
        let mut decode = session_request(Some(json!({"remote_engine_id": "p-0"})));
        prepare_request(
            &mut decode,
            DisaggregationMode::Decode,
            key.as_deref(),
            false,
        )
        .unwrap();
        let handoff = decode.prefill_result.unwrap().disaggregated_params;
        let text = handoff["disagg_spec_decode"].as_str().expect("one string");
        assert_eq!(serde_json::from_str::<Value>(text).unwrap(), descriptor());
    }

    #[test]
    fn a_request_without_the_block_and_a_probe_get_no_descriptor() {
        // The common backend's rules refuse a decode request without the block before it gets
        // here; converting one adds nothing.
        let handoff = json!({"remote_engine_id": "p-0"});
        let mut unblocked = request(None);
        unblocked.prefill_result = Some(PrefillResult {
            disaggregated_params: handoff.clone(),
            prompt_tokens_details: None,
        });
        prepare_decode(&mut unblocked).unwrap();
        assert_eq!(
            unblocked.prefill_result.unwrap().disaggregated_params,
            handoff
        );

        // A probe's session is not read, with or without a handoff.
        for probe_handoff in [Some(handoff.clone()), None] {
            let mut probe = session_request(probe_handoff.clone());
            probe.is_probe = true;
            prepare_decode(&mut probe).unwrap();
            assert_eq!(probe.extra_args, Some(json!({})));
            assert_eq!(
                probe
                    .prefill_result
                    .map(|result| result.disaggregated_params),
                probe_handoff
            );
        }
    }
}
