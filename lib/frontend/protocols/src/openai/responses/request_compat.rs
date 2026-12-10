// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Normalize coding-agent extensions before typed Responses admission.

use serde_json::Value;

use super::ResponsesConversionError;

/// Wire positions retained when compatibility normalization moves tools out of input.
#[derive(Debug)]
pub struct ResponseToolIndices {
    pub(super) input: Vec<usize>,
    pub(super) hoisted_tools: Vec<(usize, usize)>,
    pub(super) top_level_tools: usize,
}

pub fn normalize_input(body: &mut Value) -> Result<(), ResponsesConversionError> {
    normalize_input_with_tool_indices(body).map(|_| ())
}

pub fn normalize_input_with_tool_indices(
    body: &mut Value,
) -> Result<Option<ResponseToolIndices>, ResponsesConversionError> {
    if let Some(items) = body.get_mut("input").and_then(Value::as_array_mut) {
        for item in items {
            if item.get("type").and_then(Value::as_str) == Some("custom_tool_call_output") {
                item["type"] = Value::String("function_call_output".into());
            }
        }
    }
    hoist_additional_tools(body)
}

fn hoist_additional_tools(
    body: &mut Value,
) -> Result<Option<ResponseToolIndices>, ResponsesConversionError> {
    let Some(items) = body.get("input").and_then(Value::as_array) else {
        return Ok(None);
    };
    if !items
        .iter()
        .any(|item| item.get("type").and_then(Value::as_str) == Some("additional_tools"))
    {
        return Ok(None);
    }
    if body
        .get("tools")
        .is_some_and(|tools| !tools.is_null() && !tools.is_array())
    {
        return Err(ResponsesConversionError::InvalidArgument(
            "tools must be an array".into(),
        ));
    }
    if items.iter().any(|item| {
        item.get("type").and_then(Value::as_str) == Some("additional_tools")
            && !item.get("tools").is_some_and(Value::is_array)
    }) {
        return Err(ResponsesConversionError::InvalidArgument(
            "additional_tools input must contain a tools array".into(),
        ));
    }
    let Value::Array(items) = body["input"].take() else {
        unreachable!("input array was validated");
    };
    let mut tools = match body["tools"].take() {
        Value::Array(tools) => tools,
        _ => Vec::new(),
    };
    let mut input = Vec::with_capacity(items.len());
    let mut indices = ResponseToolIndices {
        input: Vec::with_capacity(items.len()),
        hoisted_tools: Vec::new(),
        top_level_tools: tools.len(),
    };
    for (index, mut item) in items.into_iter().enumerate() {
        if item.get("type").and_then(Value::as_str) == Some("additional_tools") {
            let Value::Array(additional) = item["tools"].take() else {
                unreachable!("additional tools array was validated");
            };
            indices
                .hoisted_tools
                .extend((0..additional.len()).map(|tool| (index, tool)));
            tools.extend(additional);
        } else {
            indices.input.push(index);
            input.push(item);
        }
    }
    body["input"] = Value::Array(input);
    body["tools"] = Value::Array(tools);
    Ok(Some(indices))
}

/// Routing hint only; this does not authenticate a session or reconstruct history.
pub fn body_affinity(body: &Value) -> Option<&str> {
    [
        body.pointer("/conversation_params/conversation_id"),
        body.pointer("/client_metadata/thread_id"),
        body.pointer("/client_metadata/session_id"),
    ]
    .into_iter()
    .flatten()
    .filter_map(Value::as_str)
    .map(str::trim)
    .find(|value| !value.is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::openai::responses::NvCreateResponse;
    use serde_json::json;

    #[test]
    fn hoisted_namespaces_pass_typed_validation() {
        let mut body = json!({"model":"m", "input":[
            {"type":"additional_tools", "tools":[{"type":"namespace", "name":"functions", "tools":[
                {"type":"function", "name":"exec", "parameters":{"type":"object"}}
            ]}]}, {"role":"user", "content":"run pwd"}
        ]});
        hoist_additional_tools(&mut body).unwrap();
        assert_eq!(body["input"].as_array().unwrap().len(), 1);
        let request: NvCreateResponse = serde_json::from_value(body).unwrap();
        assert_eq!(request.inner.tools.unwrap().len(), 1);
    }

    #[test]
    fn malformed_declarations_fail_without_mutating_history() {
        let mut body = json!({"input":[{"type":"additional_tools","tools":{}}]});
        let original = body.clone();
        assert!(hoist_additional_tools(&mut body).is_err());
        assert_eq!(body, original);
    }

    #[test]
    fn affinity_uses_first_nonempty_string() {
        let body = json!({"conversation_params":{"conversation_id":" parent "},"client_metadata":{"thread_id":"child"}});
        assert_eq!(body_affinity(&body), Some("parent"));
        assert_eq!(
            body_affinity(
                &json!({"conversation_params":{"conversation_id":" "},"client_metadata":{"thread_id":"child"}})
            ),
            Some("child")
        );
        for cache_key in [
            json!("support-bot-v3"),
            json!("x".repeat(257)),
            json!(false),
        ] {
            assert_eq!(body_affinity(&json!({"prompt_cache_key":cache_key})), None);
        }
    }
}
