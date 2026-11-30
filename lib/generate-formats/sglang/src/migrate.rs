// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Continuing an SGLang `/generate` request on another worker.
//!
//! A retry's prompt is the client's prompt followed by the delivered tokens,
//! so its body asks only for the rest of the budget and stops recomputing
//! prompt-side outputs the client already has. Requests whose engine state a
//! retry cannot rebuild (penalties, seeds, grammars, sessions) do not migrate,
//! and neither do requests whose budget only the engine knows.

use std::collections::BTreeMap;

use dynamo_llm::protocols::common::StopConditions;
use serde::Deserialize;
use serde_json::{Map, Value};

use crate::response_merge::RuleSet;

/// The `migration` section of `merge_rules.json`.
#[derive(Deserialize)]
pub(super) struct RequestRules {
    migration: MigrationRules,
}

#[derive(Deserialize)]
struct MigrationRules {
    /// Fields whose engine state a retry cannot rebuild, unless at default.
    block_unless_default: BTreeMap<String, Value>,
    /// Top-level values a retry sets once the client has prompt-side outputs.
    retry_without_prompt_outputs: Map<String, Value>,
}

impl RequestRules {
    /// The fields that block migration, as JSON pointers with their defaults.
    #[cfg(any(test, feature = "testkit"))]
    pub(crate) fn blocking(&self) -> impl Iterator<Item = (&str, &Value)> {
        self.migration
            .block_unless_default
            .iter()
            .map(|(pointer, default)| (pointer.as_str(), default))
    }
}

fn is_default(value: &Value, default: &Value) -> bool {
    match (value, default) {
        (Value::Null, _) => true,
        (Value::Array(values), _) if values.is_empty() => true,
        (Value::String(text), _) if text.is_empty() => true,
        (Value::Number(a), Value::Number(b)) => a.as_f64() == b.as_f64(),
        _ => value == default,
    }
}

/// The value SGLang uses for `pointer`: the request's sampling fields
/// overlay the engine's preferred ones.
fn effective<'a>(
    body: &'a Map<String, Value>,
    preferred: Option<&'a Map<String, Value>>,
    pointer: &str,
) -> Option<&'a Value> {
    if let Some(key) = pointer.strip_prefix("/sampling_params/") {
        return body
            .get("sampling_params")
            .and_then(Value::as_object)
            .and_then(|sampling| sampling.get(key))
            .or_else(|| preferred?.get(key));
    }
    let mut keys = pointer.split('/').skip(1);
    let first = body.get(keys.next()?)?;
    keys.try_fold(first, |value, key| value.get(key))
}

/// The remaining budgets of one request, for later attempts.
pub(super) struct Continuation {
    max_new_tokens: u32,
    min_new_tokens: u32,
}

impl Continuation {
    /// `Err` says why a failed attempt cannot continue on another worker.
    /// `flags` classifies the format's `return_*` request flags.
    pub(super) fn new(
        rules: &RequestRules,
        flags: &RuleSet,
        body: &Map<String, Value>,
        engine_info: &Value,
    ) -> Result<Self, String> {
        let Some(info) = engine_info.as_object() else {
            return Err("the worker does not advertise its engine settings".into());
        };
        if info.get("skip_tokenizer_init") != Some(&Value::Bool(true)) {
            return Err("the engine detokenizes, and text cannot continue across workers".into());
        }
        let preferred = match info.get("preferred_sampling_params") {
            None | Some(Value::Null) => None,
            Some(Value::Object(preferred)) => Some(preferred),
            Some(_) => return Err("preferred_sampling_params is not an object".into()),
        };
        if let Some(pointer) = rules
            .migration
            .block_unless_default
            .iter()
            .find(|(p, default)| {
                effective(body, preferred, p).is_some_and(|v| !is_default(v, default))
            })
            .map(|(p, _)| p)
        {
            return Err(format!(
                "`{pointer}` keeps engine state a retry cannot rebuild"
            ));
        }
        if let Some(flag) = body
            .keys()
            .find(|key| key.starts_with("return_") && !flags.classifies_request_flag(key))
        {
            return Err(format!("`{flag}` is not classified for migration"));
        }
        let max_new_tokens = match effective(body, preferred, "/sampling_params/max_new_tokens") {
            Some(value) => value
                .as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .ok_or("max_new_tokens has no finite migration budget")?,
            // The default is a launch setting that only the engine knows.
            None => return Err("max_new_tokens is omitted and the engine owns its default".into()),
        };
        let min_new_tokens = match effective(body, preferred, "/sampling_params/min_new_tokens") {
            None | Some(Value::Null) => 0,
            Some(value) => value
                .as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .ok_or("min_new_tokens is not a non-negative integer")?,
        };
        Ok(Self {
            max_new_tokens,
            min_new_tokens,
        })
    }

    /// The effective `max_new_tokens` and `min_new_tokens`, including the
    /// engine's preferred values, as canonical stop conditions.
    pub(super) fn budgets(&self) -> (Option<u32>, Option<u32>) {
        (Some(self.max_new_tokens), Some(self.min_new_tokens))
    }

    /// Rewrite `body` for the canonical budgets `remaining` after a failed
    /// attempt. Every write is absolute, so repeated migrations never compound.
    pub(super) fn retry(
        &self,
        rules: &RequestRules,
        remaining: &StopConditions,
        prompt_delivered: bool,
        body: &mut Map<String, Value>,
    ) -> Result<(), String> {
        let max_new_tokens = remaining
            .max_tokens
            .ok_or("the request has no canonical token budget")?;
        let mut sampling = match body.remove("sampling_params") {
            Some(Value::Object(sampling)) => sampling,
            _ => Map::new(),
        };
        sampling.insert("max_new_tokens".into(), max_new_tokens.into());
        sampling.insert(
            "min_new_tokens".into(),
            remaining.min_tokens.unwrap_or(0).into(),
        );
        body.insert("sampling_params".into(), Value::Object(sampling));
        if prompt_delivered {
            for (key, value) in &rules.migration.retry_without_prompt_outputs {
                body.insert(key.clone(), value.clone());
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::merge::REQUEST_RULES;

    /// The canonical budgets after `delivered` tokens, as the replay rebases them.
    fn rebased(continuation: &Continuation, delivered: u32) -> StopConditions {
        let (max, min) = continuation.budgets();
        StopConditions {
            max_tokens: max.map(|n| n.saturating_sub(delivered)),
            min_tokens: min.map(|n| n.saturating_sub(delivered)),
            ..Default::default()
        }
    }

    fn info(preferred: Value) -> Value {
        json!({"skip_tokenizer_init": true, "preferred_sampling_params": preferred})
    }

    fn continuation(body: Value, engine_info: Value) -> Result<Continuation, String> {
        let body = body.as_object().unwrap();
        Continuation::new(&REQUEST_RULES, &crate::rules(), body, &engine_info)
    }

    /// A value `default` does not count as.
    fn non_default(default: &Value) -> Value {
        match default {
            Value::Bool(value) => json!(!value),
            Value::Number(n) => json!(n.as_f64().unwrap() + 0.5),
            _ => json!("set"),
        }
    }

    #[test]
    fn every_blocking_field_refuses_migration() {
        let budget = json!({"max_new_tokens": 4});
        for (pointer, default) in REQUEST_RULES.blocking() {
            let value = non_default(default);
            let key = &pointer[1..];
            let mut body = json!({"sampling_params": budget});
            let preferred = match key.strip_prefix("sampling_params/") {
                Some(name) => {
                    body["sampling_params"][name] = value.clone();
                    Some(json!({ name: value }))
                }
                None => {
                    body[key] = value;
                    None
                }
            };
            assert!(continuation(body, info(Value::Null)).is_err(), "{pointer}");
            if let Some(preferred) = preferred {
                let body = json!({"sampling_params": budget});
                assert!(continuation(body, info(preferred)).is_err(), "{pointer}");
            }
        }
    }

    #[test]
    fn stateful_or_unknown_requests_cannot_migrate() {
        let budget = json!({"max_new_tokens": 4});
        let future = json!({"sampling_params": budget, "return_future_thing": true});
        assert!(continuation(future, info(Value::Null)).is_err());
        let defaults = json!({"sampling_params": {"max_new_tokens": 4, "frequency_penalty": 0,
            "stop": []}, "return_logprob": true, "return_routed_experts": true});
        assert!(continuation(defaults.clone(), info(Value::Null)).is_ok());
        for engine_info in [
            Value::Null,
            json!({}),
            json!({"skip_tokenizer_init": false}),
            json!({"skip_tokenizer_init": true, "preferred_sampling_params": "{}"}),
        ] {
            assert!(continuation(defaults.clone(), engine_info).is_err());
        }
    }

    #[test]
    fn a_codec_classifies_its_own_request_flags() {
        let body = json!({"sampling_params": {"max_new_tokens": 4}, "return_codec_field": true});
        let body = body.as_object().unwrap();
        let rules = crate::rules()
            .extend([], Default::default())
            .with_request_flags(["return_codec_field".to_owned()]);
        assert!(Continuation::new(&REQUEST_RULES, &rules, body, &info(Value::Null)).is_ok());
        assert!(
            Continuation::new(&REQUEST_RULES, &crate::rules(), body, &info(Value::Null)).is_err()
        );
    }

    #[test]
    fn omitted_budgets_continue_only_from_a_preferred_value() {
        let body = json!({"sampling_params": {}});
        assert!(continuation(body.clone(), info(Value::Null)).is_err());
        let preferred = info(json!({"max_new_tokens": 9}));
        assert_eq!(continuation(body, preferred).unwrap().max_new_tokens, 9);
    }

    #[test]
    fn preferred_settings_respect_explicit_overrides_and_retry_minimums() {
        let info =
            info(json!({"frequency_penalty": 0.5, "max_new_tokens": 9, "min_new_tokens": 4}));
        assert!(continuation(json!({}), info.clone()).is_err());
        let policy = continuation(
            json!({"sampling_params": {"frequency_penalty": 0}}),
            info.clone(),
        )
        .unwrap();
        let mut retry = Map::new();
        policy
            .retry(&REQUEST_RULES, &rebased(&policy, 6), false, &mut retry)
            .unwrap();
        assert_eq!(retry["sampling_params"]["max_new_tokens"], 3);
        // Zero must override the engine's preferred minimum on the next attempt.
        assert_eq!(retry["sampling_params"]["min_new_tokens"], 0);
        let overridden = continuation(
            json!({"sampling_params": {
                "frequency_penalty": null, "max_new_tokens": 6, "min_new_tokens": null,
            }}),
            info,
        )
        .unwrap();
        assert_eq!(
            (overridden.max_new_tokens, overridden.min_new_tokens),
            (6, 0)
        );
    }

    #[test]
    fn unbounded_budgets_do_not_invent_a_finish() {
        for (body, preferred) in [
            (
                json!({"sampling_params": {"max_new_tokens": null}}),
                Value::Null,
            ),
            (json!({}), json!({"max_new_tokens": null})),
        ] {
            assert!(continuation(body, info(preferred)).is_err());
        }
    }

    #[test]
    fn retries_rewrite_absolute_budgets_in_place() {
        let body = json!({"logprob_start_len": 0,
            "sampling_params": {"max_new_tokens": 10, "min_new_tokens": 4, "temperature": 0.5}});
        let continuation = continuation(body.clone(), info(Value::Null)).unwrap();
        let rules = &*REQUEST_RULES;
        let mut body = body.as_object().unwrap().clone();
        continuation
            .retry(rules, &rebased(&continuation, 3), false, &mut body)
            .unwrap();
        assert_eq!(
            body["sampling_params"],
            json!({"max_new_tokens": 7, "min_new_tokens": 1, "temperature": 0.5})
        );
        assert_eq!(body["logprob_start_len"], 0);
        continuation
            .retry(rules, &rebased(&continuation, 6), true, &mut body)
            .unwrap();
        let second = body.clone();
        assert_eq!(second["sampling_params"]["max_new_tokens"], 4);
        assert_eq!(second["sampling_params"]["min_new_tokens"], 0);
        assert_eq!(second["logprob_start_len"], -1);
        // A repeated migration at the same point gives the same body.
        continuation
            .retry(rules, &rebased(&continuation, 6), true, &mut body)
            .unwrap();
        assert_eq!(body, second);
        continuation
            .retry(rules, &rebased(&continuation, 10), true, &mut body)
            .unwrap();
        assert_eq!(body["sampling_params"]["max_new_tokens"], 0);
        assert!(
            continuation
                .retry(rules, &StopConditions::default(), true, &mut body)
                .is_err()
        );
    }
}
