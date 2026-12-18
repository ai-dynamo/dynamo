// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! HTTP Service for Dynamo LLM
//!
//! The primary purpose of this crate is to service the dynamo-llm protocols via OpenAI compatible HTTP endpoints. This component
//! is meant to be a gateway/ingress into the Dynamo LLM Distributed Runtime.
//!
//! In order to create a common pattern, the HttpService forwards the incoming OAI Chat Request or OAI Completion Request to the
//! to a model-specific engines.  The engines can be attached and detached dynamically using the [`ModelManager`](dynamo_discovery::ModelManager).
//!
//! Typed completion handlers aggregate streamed responses for non-streaming clients.
//! The direct OpenAI relay preserves the client's streaming mode.
//!
//! TODO(): Add support for model-specific metadata and status. Status will allow us to return a 503 when the model is supposed
//! to be ready, but there is a problem with the model.
//!
//! The [`service_v2::HttpService`] can be further extended to host any [`axum::Router`] using the [`service_v2::HttpServiceConfigBuilder`].

mod anthropic;
mod batch_proxy;
mod decision_lifecycle;
mod image_edits;
mod image_omission;
pub mod metadata;
mod openai;
pub(crate) mod openai_relay;
mod transcriptions;

pub mod busy_threshold;
pub mod disconnect;
pub(crate) mod error;
pub mod format_generate;
pub mod frontend_extension;

pub mod health;
pub mod metrics;
pub mod openapi_docs;
pub mod openpi;
pub mod realtime;
pub mod response_headers;
pub mod service_v2;
pub mod systemone;
#[cfg(test)]
mod unified_replay_tests;
mod websocket;

struct StopGeneration(dynamo_runtime::engine::Context);

impl Drop for StopGeneration {
    fn drop(&mut self) {
        self.0.stop_generating();
    }
}

pub use crate::frontend_input::route_doc::{OpenApiRouteKind, RouteDoc};
pub use axum;
pub use frontend_extension::{
    FrontendExtensionContext, FrontendRouteExtension, FrontendRouteSet,
    validate_extension_route_method, validate_extension_route_path,
};

use std::{collections::HashMap, sync::Arc};

use dynamo_frontend_protocols::openai::chat_completions::{
    NvCreateChatCompletionRequest, is_thinking_control_key,
};
use dynamo_model_card::{
    endpoint_type::EndpointType,
    frontend_config::{ChatTemplateDefaults, FrontendApiConfig},
};

type EndpointRoutes = HashMap<EndpointType, (Vec<RouteDoc>, axum::Router)>;

// Replace handlers before the service attaches its endpoint gates and middleware.
fn finalize_endpoint_routes(
    config: &FrontendApiConfig,
    state: &Arc<service_v2::State>,
    routes: &mut EndpointRoutes,
) -> anyhow::Result<()> {
    if config.openai_relay() {
        openai_relay::override_routes(state, routes)?;
    }
    // Speech POST and WebSocket input share the Audios endpoint gate.
    // Attach the socket after choosing the POST handler.
    if config.native_websockets()
        && let Some((docs, router)) = routes.get_mut(&EndpointType::Audios)
    {
        let (stream_docs, stream) = websocket::native::speech_router(state.clone());
        docs.extend(stream_docs);
        *router = std::mem::take(router).merge(stream);
    }
    Ok(())
}

/// Layer the frontend's default chat template kwargs under the request's own. The chat
/// handlers call this before they resolve thinking controls, so every later reader sees
/// the merged request.
pub fn apply_chat_template_defaults(
    defaults: &ChatTemplateDefaults,
    request: &mut NvCreateChatCompletionRequest,
) {
    let Some(defaults) = defaults.default_chat_template_kwargs() else {
        return;
    };
    // As in vLLM `merge_kwargs`: a null or "auto" request value leaves the key unset.
    if let Some(args) = request.chat_template_args.as_mut() {
        args.retain(|_, value| !(value.is_null() || value.as_str() == Some("auto")));
    }
    // The thinking keys are dialects of one control, so a request control in any
    // dialect replaces all of them.
    let request_controls_thinking = request.thinking.is_some()
        || request.inner.reasoning_effort.is_some()
        || request
            .chat_template_args
            .as_ref()
            .is_some_and(|args| args.keys().any(|key| is_thinking_control_key(key)));
    let mut defaults = defaults
        .iter()
        .filter(|(key, _)| !(request_controls_thinking && is_thinking_control_key(key)))
        .peekable();
    if defaults.peek().is_none() {
        return;
    }
    let args = request
        .chat_template_args
        .get_or_insert_with(Default::default);
    for (key, value) in defaults {
        args.entry(key.clone()).or_insert_with(|| value.clone());
    }
}

#[cfg(test)]
mod chat_template_defaults_tests {
    use super::*;

    fn template_defaults(kwargs: serde_json::Value) -> ChatTemplateDefaults {
        let mut defaults = ChatTemplateDefaults::default();
        defaults.set_default_chat_template_kwargs(kwargs.as_object().cloned());
        defaults
    }

    fn request(extra: serde_json::Value) -> NvCreateChatCompletionRequest {
        let mut body = serde_json::json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
        });
        body.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        serde_json::from_value(body).unwrap()
    }

    #[test]
    fn chat_template_defaults_layers_defaults_under_request_kwargs() {
        let defaults = template_defaults(
            serde_json::json!({"clear_thinking": false, "preserve_thinking": true}),
        );
        let mut req = request(serde_json::json!({
            "chat_template_kwargs": {"preserve_thinking": false}
        }));
        apply_chat_template_defaults(&defaults, &mut req);
        assert_eq!(
            serde_json::to_value(req.chat_template_args).unwrap(),
            serde_json::json!({"clear_thinking": false, "preserve_thinking": false})
        );

        let mut req = request(serde_json::json!({}));
        apply_chat_template_defaults(&ChatTemplateDefaults::default(), &mut req);
        assert!(req.chat_template_args.is_none());
    }

    #[test]
    fn chat_template_defaults_thinking_defaults_yield_to_request_thinking_controls() {
        let defaults = template_defaults(
            serde_json::json!({"enable_thinking": false, "clear_thinking": false}),
        );

        let mut req = request(serde_json::json!({}));
        apply_chat_template_defaults(&defaults, &mut req);
        req.normalize_reasoning_template_args().unwrap();
        let args = req.chat_template_args.unwrap();
        assert_eq!(args.get("enable_thinking"), Some(&serde_json::json!(false)));
        assert_eq!(args.get("thinking"), Some(&serde_json::json!(false)));

        let mut req = request(serde_json::json!({"reasoning_effort": "high"}));
        apply_chat_template_defaults(&defaults, &mut req);
        req.normalize_reasoning_template_args().unwrap();
        let args = req.chat_template_args.unwrap();
        assert_eq!(args.get("enable_thinking"), Some(&serde_json::json!(true)));
        assert_eq!(args.get("clear_thinking"), Some(&serde_json::json!(false)));
    }

    #[test]
    fn chat_template_defaults_treats_null_and_auto_request_values_as_unset() {
        let defaults = template_defaults(
            serde_json::json!({"enable_thinking": false, "clear_thinking": false}),
        );
        for unset in [serde_json::Value::Null, serde_json::json!("auto")] {
            let mut req = request(serde_json::json!({
                "chat_template_kwargs": {"enable_thinking": unset, "reasoning_effort": unset, "x": unset}
            }));
            apply_chat_template_defaults(&defaults, &mut req);
            assert_eq!(
                serde_json::to_value(req.chat_template_args).unwrap(),
                serde_json::json!({"enable_thinking": false, "clear_thinking": false})
            );
        }

        let mut req = request(serde_json::json!({
            "chat_template_kwargs": {"enable_thinking": true}
        }));
        apply_chat_template_defaults(&defaults, &mut req);
        assert_eq!(
            serde_json::to_value(req.chat_template_args).unwrap(),
            serde_json::json!({"enable_thinking": true, "clear_thinking": false})
        );

        let mut req = request(serde_json::json!({
            "chat_template_kwargs": {"enable_thinking": null}
        }));
        apply_chat_template_defaults(&ChatTemplateDefaults::default(), &mut req);
        assert_eq!(
            serde_json::to_value(req.chat_template_args).unwrap(),
            serde_json::json!({"enable_thinking": null})
        );
    }

    /// The merged defaults reach the reasoning policy that
    /// `dynamo_preprocessor::parsing_options` applies after this layer.
    #[test]
    fn frontend_thinking_default_reaches_reasoning_policy() {
        use dynamo_frontend_protocols::openai::ParsingOptions;
        use dynamo_preprocessor::parsing_options::apply_request_tool_call_parsing_options;
        use serde_json::{Value, json};

        // Kimi K2.5 reasons unless the request or a default turns thinking off.
        let options = ParsingOptions::new(None, Some("kimi_k25".to_string()));
        let reasoning_disabled = |defaults: &ChatTemplateDefaults, kwargs: Value| {
            let mut req = request(json!({
                "tool_choice": "auto",
                "tools": [{
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "parameters": {
                            "type": "object",
                            "properties": {"location": {"type": "string"}},
                            "required": ["location"]
                        }
                    }
                }]
            }));
            req.chat_template_args = serde_json::from_value(kwargs).unwrap();
            apply_chat_template_defaults(defaults, &mut req);
            req.normalize_reasoning_template_args().unwrap();
            apply_request_tool_call_parsing_options(options.clone(), &req)
                .unwrap()
                .reasoning_disabled
        };
        let mut defaults = ChatTemplateDefaults::default();
        assert!(!reasoning_disabled(&defaults, Value::Null));
        defaults.set_default_chat_template_kwargs(
            json!({"enable_thinking": false}).as_object().cloned(),
        );
        assert!(reasoning_disabled(&defaults, Value::Null));
        for unset in [Value::Null, json!("auto")] {
            assert!(reasoning_disabled(
                &defaults,
                json!({"enable_thinking": unset})
            ));
            assert!(reasoning_disabled(
                &defaults,
                json!({"reasoning_effort": unset})
            ));
        }
        assert!(!reasoning_disabled(
            &defaults,
            json!({"enable_thinking": true})
        ));
    }
}
