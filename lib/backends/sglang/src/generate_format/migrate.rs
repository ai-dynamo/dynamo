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

use dynamo_frontend_protocols::worker::StopConditions;
use serde::Deserialize;
use serde_json::{Map, Value};

use crate::generate_format::response_merge::RuleSet;

/// The part of `merge_rules.json` that admission reads.
#[derive(Deserialize)]
struct RulesFile {
    migration: MigrationRules,
}

/// The `migration` section of `merge_rules.json`.
#[derive(Deserialize)]
struct MigrationRules {
    /// Fields whose engine state a retry cannot rebuild, unless at default.
    block_unless_default: BTreeMap<String, Value>,
    /// Top-level values a retry sets once the client has prompt-side outputs.
    retry_without_prompt_outputs: Map<String, Value>,
}

/// One block-list field, parsed once from its JSON pointer.
struct Blocking {
    pointer: String,
    location: Location,
    default: Value,
}

/// Where a field lives in a request, as unescaped path segments.
struct Location {
    is_sampling: bool,
    path: Vec<String>,
}

impl Location {
    fn parse(pointer: &str) -> Option<Self> {
        let mut path: Vec<String> = pointer
            .strip_prefix('/')?
            .split('/')
            .map(|key| key.replace("~1", "/").replace("~0", "~"))
            .collect();
        let is_sampling = path.len() > 1 && path[0] == "sampling_params";
        if is_sampling {
            path.remove(0);
        }
        Some(Self { is_sampling, path })
    }
}

/// The request-side migration rules, parsed once.
pub(super) struct RequestRules {
    blocking: Vec<Blocking>,
    retry_without_prompt_outputs: Map<String, Value>,
}

impl RequestRules {
    pub(super) fn from_json(json: &str) -> Result<Self, String> {
        let file: RulesFile = serde_json::from_str(json).map_err(|error| error.to_string())?;
        let blocking = file
            .migration
            .block_unless_default
            .into_iter()
            .map(|(pointer, default)| {
                let location = Location::parse(&pointer)
                    .ok_or_else(|| format!("`{pointer}` is not a JSON pointer"))?;
                Ok(Blocking {
                    pointer,
                    location,
                    default,
                })
            })
            .collect::<Result<_, String>>()?;
        Ok(Self {
            blocking,
            retry_without_prompt_outputs: file.migration.retry_without_prompt_outputs,
        })
    }

    /// The fields that block migration, as JSON pointers with their defaults.
    #[cfg(any(test, feature = "testkit"))]
    pub(crate) fn blocking(&self) -> impl Iterator<Item = (&str, &Value)> {
        self.blocking
            .iter()
            .map(|entry| (entry.pointer.as_str(), &entry.default))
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

/// What admission reads from one request: its body, its sampling fields,
/// and the engine's preferred sampling values.
struct Effective<'a> {
    body: &'a Map<String, Value>,
    sampling: Option<&'a Value>,
    preferred: Option<&'a Value>,
}

impl<'a> Effective<'a> {
    /// The sampling field SGLang uses: the request's replaces the engine's
    /// preferred one as a whole.
    fn sampling_field(&self, key: &str) -> Option<&'a Value> {
        match self.sampling.and_then(|sampling| sampling.get(key)) {
            Some(value) => Some(value),
            None => self.preferred?.get(key),
        }
    }

    fn get(&self, location: &Location) -> Option<&'a Value> {
        let (first, rest) = location.path.split_first()?;
        let value = if location.is_sampling {
            self.sampling_field(first)?
        } else {
            self.body.get(first)?
        };
        rest.iter().try_fold(value, |value, key| value.get(key))
    }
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
        input_tokens: usize,
        engine_info: &Value,
    ) -> Result<Self, String> {
        let Some(info) = engine_info.as_object() else {
            return Err("the worker does not advertise its engine settings".into());
        };
        match info.get("skip_tokenizer_init") {
            Some(Value::Bool(true)) => {}
            Some(Value::Bool(false)) => {
                return Err(
                    "the engine detokenizes, and text cannot continue across workers".into(),
                );
            }
            _ => return Err("the worker does not report `skip_tokenizer_init`".into()),
        }
        let preferred = match info.get("preferred_sampling_params") {
            None | Some(Value::Null) => None,
            Some(preferred @ Value::Object(_)) => Some(preferred),
            Some(_) => return Err("preferred_sampling_params is not an object".into()),
        };
        let effective = Effective {
            body,
            sampling: body.get("sampling_params"),
            preferred,
        };
        let explicit = effective
            .sampling
            .and_then(|sampling| sampling.get("max_new_tokens"));
        let budget = explicit.or_else(|| effective.preferred?.get("max_new_tokens"));
        let max_new_tokens = match budget {
            Some(value) => value
                .as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .ok_or("max_new_tokens has no finite migration budget")?,
            // The default is a launch setting that only the engine knows.
            None => return Err("max_new_tokens is omitted and the engine owns its default".into()),
        };
        // SGLang rejects an input that fills the context window and a stated
        // budget that overruns it, but clamps a preferred one. A retry states
        // the budget, and after a lost terminal its input is the prompt plus
        // the whole budget, so that sum must leave a token free.
        let limit = info.get("combined_token_limit").and_then(Value::as_u64);
        if explicit.is_none() && limit.is_none() {
            return Err("the worker does not report its context window".into());
        }
        if limit.is_some_and(|limit| input_tokens as u64 + u64::from(max_new_tokens) >= limit) {
            return Err("max_new_tokens leaves no room in the context window".into());
        }
        let min_new_tokens = match effective.sampling_field("min_new_tokens") {
            None | Some(Value::Null) => 0,
            Some(value) => value
                .as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .ok_or("min_new_tokens is not a non-negative integer")?,
        };
        if let Some(pointer) = rules
            .blocking
            .iter()
            .find(|entry| {
                effective
                    .get(&entry.location)
                    .is_some_and(|value| !is_default(value, &entry.default))
            })
            .map(|entry| &entry.pointer)
        {
            return Err(format!(
                "`{pointer}` keeps engine state a retry cannot rebuild"
            ));
        }
        if let Some((flag, _)) = body.iter().find(|(key, value)| {
            key.starts_with("return_")
                && !is_default(value, &Value::Bool(false))
                && !flags.classifies_request_flag(key)
        }) {
            return Err(format!("`{flag}` is not classified for migration"));
        }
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
        has_delivered_prompt: bool,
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
        if has_delivered_prompt {
            for (key, value) in &rules.retry_without_prompt_outputs {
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
    use crate::generate_format::merge::REQUEST_RULES;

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
        json!({
            "skip_tokenizer_init": true,
            "preferred_sampling_params": preferred,
            "combined_token_limit": 64,
        })
    }

    fn continuation(body: Value, engine_info: Value) -> Result<Continuation, String> {
        let body = body.as_object().unwrap();
        Continuation::new(
            &REQUEST_RULES,
            &crate::generate_format::rules(),
            body,
            8,
            &engine_info,
        )
    }

    /// A value `default` does not count as.
    fn non_default(default: &Value) -> Value {
        match default {
            Value::Bool(value) => json!(!value),
            Value::Number(n) => n
                .as_u64()
                .map_or_else(|| json!(n.as_f64().unwrap() + 0.5), |n| json!(n + 1)),
            _ => json!("set"),
        }
    }

    /// A retry states the budget, and its input after a lost terminal is the
    /// prompt plus the budget. SGLang rejects an input that fills the context
    /// window, so a budget must leave a token free.
    #[test]
    fn budgets_migrate_only_when_they_leave_room_in_the_context() {
        // 8 prompt tokens and a limit of 64: a budget of 56 fills the window.
        let preferred = |max: u64| info(json!({"max_new_tokens": max}));
        assert!(continuation(json!({}), preferred(55)).is_ok());
        assert!(continuation(json!({}), preferred(56)).is_err());
        let unknown = |mut info: Value| {
            info.as_object_mut().unwrap().remove("combined_token_limit");
            info
        };
        assert!(continuation(json!({}), unknown(preferred(4))).is_err());
        let stated = |max: u64| json!({"sampling_params": {"max_new_tokens": max}});
        assert!(continuation(stated(55), preferred(4)).is_ok());
        assert!(continuation(stated(56), preferred(4)).is_err());
        assert!(continuation(stated(56), unknown(preferred(4))).is_ok());
    }

    #[test]
    fn unset_return_flags_still_migrate() {
        let body =
            |flag: Value| json!({"sampling_params": {"max_new_tokens": 4}, "return_new": flag});
        for unset in [json!(false), Value::Null] {
            assert!(continuation(body(unset), info(Value::Null)).is_ok());
        }
        assert!(continuation(body(json!(true)), info(Value::Null)).is_err());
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
    fn nested_pointers_resolve_like_sglangs_overlay() {
        let body = json!({"sampling_params": {"custom_params": {"a": 1}}, "x/y": {"z": 2}});
        let preferred = json!({"custom_params": {"b": 3}, "temperature": 0.5});
        let effective = Effective {
            body: body.as_object().unwrap(),
            sampling: body.get("sampling_params"),
            preferred: Some(&preferred),
        };
        assert_eq!(
            effective.get(&Location::parse("/sampling_params/custom_params/a").unwrap()),
            Some(&json!(1))
        );
        // The request's map replaces the preferred one as a whole.
        assert_eq!(
            effective.get(&Location::parse("/sampling_params/custom_params/b").unwrap()),
            None
        );
        assert_eq!(
            effective.get(&Location::parse("/sampling_params/temperature").unwrap()),
            Some(&json!(0.5))
        );
        assert_eq!(
            effective.get(&Location::parse("/x~1y/z").unwrap()),
            Some(&json!(2))
        );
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
        let rules = crate::generate_format::rules()
            .extend([], Default::default())
            .with_request_flags(["return_codec_field".to_owned()]);
        assert!(Continuation::new(&REQUEST_RULES, &rules, body, 8, &info(Value::Null)).is_ok());
        assert!(
            Continuation::new(
                &REQUEST_RULES,
                &crate::generate_format::rules(),
                body,
                8,
                &info(Value::Null)
            )
            .is_err()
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
