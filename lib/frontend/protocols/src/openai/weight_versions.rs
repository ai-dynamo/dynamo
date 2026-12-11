// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{collections::BTreeMap, sync::Arc};

use serde::{Deserialize, Serialize, Serializer, ser::Error as _};

use crate::worker::llm_backend::WeightVersionSpan;

use super::{
    chat_completions::{NvCreateChatCompletionResponse, NvCreateChatCompletionStreamResponse},
    completions::NvCreateCompletionResponse,
};

/// Terminal attribution keyed by OpenAI choice index.
#[derive(Clone, Debug, Default, Deserialize, PartialEq, Serialize)]
#[serde(transparent)]
#[expect(
    clippy::box_collection,
    reason = "Keep the attribution field pointer-sized on every response chunk"
)]
pub struct ChoiceWeightVersions(Option<Box<BTreeMap<u32, Arc<Vec<WeightVersionSpan>>>>>);

const _: () = assert!(std::mem::size_of::<ChoiceWeightVersions>() == std::mem::size_of::<usize>());

impl ChoiceWeightVersions {
    pub fn is_empty(&self) -> bool {
        self.0.as_deref().is_none_or(BTreeMap::is_empty)
    }

    pub fn insert(&mut self, index: u32, spans: Arc<Vec<WeightVersionSpan>>) {
        self.0.get_or_insert_default().insert(index, spans);
    }

    pub(crate) fn insert_terminal(
        &mut self,
        index: u32,
        terminal: bool,
        spans: Option<Arc<Vec<WeightVersionSpan>>>,
    ) {
        if terminal && let Some(spans) = spans {
            self.insert(index, spans);
        }
    }

    pub fn extend(&mut self, other: Self) {
        if let Some(mut other) = other.0 {
            self.0.get_or_insert_default().append(&mut other);
        }
    }

    pub fn offset_indices(&mut self, offset: u32) {
        if offset != 0
            && let Some(choices) = &mut self.0
        {
            **choices = std::mem::take(&mut **choices)
                .into_iter()
                .map(|(index, spans)| (index + offset, spans))
                .collect();
        }
    }

    pub fn remove(&mut self, index: u32) -> Option<Arc<Vec<WeightVersionSpan>>> {
        let choices = self.0.as_mut()?;
        let spans = choices.remove(&index);
        if choices.is_empty() {
            self.0 = None;
        }
        spans
    }

    pub(crate) fn take_terminal_choice(&mut self, index: u32, terminal: bool) -> Self {
        let mut selected = Self::default();
        if terminal && let Some(spans) = self.remove(index) {
            selected.insert(index, spans);
        }
        selected
    }
}

pub trait OpenAiWeightVersions {
    fn choice_weight_versions(&self) -> &ChoiceWeightVersions;
    const REQUIRES_FINISH_REASON: bool;
}

impl OpenAiWeightVersions for NvCreateChatCompletionStreamResponse {
    fn choice_weight_versions(&self) -> &ChoiceWeightVersions {
        &self.weight_versions
    }

    const REQUIRES_FINISH_REASON: bool = true;
}

impl OpenAiWeightVersions for NvCreateChatCompletionResponse {
    fn choice_weight_versions(&self) -> &ChoiceWeightVersions {
        &self.weight_versions
    }

    const REQUIRES_FINISH_REASON: bool = false;
}

impl OpenAiWeightVersions for NvCreateCompletionResponse {
    fn choice_weight_versions(&self) -> &ChoiceWeightVersions {
        &self.weight_versions
    }

    const REQUIRES_FINISH_REASON: bool = true;
}

impl<T: OpenAiWeightVersions + ?Sized> OpenAiWeightVersions for &T {
    fn choice_weight_versions(&self) -> &ChoiceWeightVersions {
        T::choice_weight_versions(self)
    }

    const REQUIRES_FINISH_REASON: bool = T::REQUIRES_FINISH_REASON;
}

/// Project internal attribution onto the public OpenAI choice objects.
pub struct WithChoiceWeightVersions<T>(pub T);

impl<T: OpenAiWeightVersions + Serialize> Serialize for WithChoiceWeightVersions<T> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let Some(spans_by_choice) = self
            .0
            .choice_weight_versions()
            .0
            .as_deref()
            .filter(|choices| !choices.is_empty())
        else {
            return self.0.serialize(serializer);
        };

        // The upstream protocol types own choice serialization. Only terminal
        // chunks with attribution need the JSON projection.
        let mut response = serde_json::to_value(&self.0).map_err(S::Error::custom)?;
        let Some(object) = response.as_object_mut() else {
            return Err(S::Error::custom("expected an OpenAI response object"));
        };
        object.remove("dynamo_weight_versions");
        let Some(choices) = object
            .get_mut("choices")
            .and_then(serde_json::Value::as_array_mut)
        else {
            return Err(S::Error::custom("expected OpenAI response choices"));
        };

        for choice in choices
            .iter_mut()
            .filter_map(serde_json::Value::as_object_mut)
        {
            let index = choice
                .get("index")
                .and_then(serde_json::Value::as_u64)
                .and_then(|index| u32::try_from(index).ok());
            if let Some(index) = index
                && (!T::REQUIRES_FINISH_REASON
                    || choice
                        .get("finish_reason")
                        .is_some_and(|reason| !reason.is_null()))
                && let Some(spans) = spans_by_choice.get(&index)
            {
                let spans = serde_json::to_value(spans).map_err(S::Error::custom)?;
                choice.insert("weight_versions".into(), spans);
            }
        }
        response.serialize(serializer)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        ValidateRequest,
        openai::{
            DeltaGeneratorExt, ParsingOptions,
            chat_completions::{self, NvCreateChatCompletionRequest},
            completions::{self, NvCreateCompletionRequest},
        },
        types::Annotated,
        worker::{FinishReason, llm_backend::BackendOutput},
    };
    use serde_json::{Value, json};

    fn backend_output() -> BackendOutput {
        serde_json::from_value(json!({"token_ids": [], "tokens": []})).unwrap()
    }

    fn terminal(index: u32, spans: Vec<WeightVersionSpan>) -> BackendOutput {
        BackendOutput {
            index: Some(index),
            weight_versions: Some(Arc::new(spans)),
            finish_reason: Some(FinishReason::Length),
            ..backend_output()
        }
    }

    fn mixed_versions() -> Vec<WeightVersionSpan> {
        vec![
            WeightVersionSpan {
                version: "v1".into(),
                start: 0,
                end: 1,
            },
            WeightVersionSpan {
                version: "v2".into(),
                start: 1,
                end: 3,
            },
        ]
    }

    fn assert_version_spans(response: Value) {
        assert!(response.get("dynamo_weight_versions").is_none());
        assert_eq!(
            response["choices"][0]["weight_versions"],
            json!([
                {"version":"v1", "start":0, "end":1},
                {"version":"v2", "start":1, "end":3},
            ])
        );
    }

    #[tokio::test]
    async fn chat_preserves_weight_versions_on_empty_terminal_and_unary_choices() {
        let request: NvCreateChatCompletionRequest = serde_json::from_value(json!({
            "model":"m", "messages":[{"role":"user", "content":"hello"}],
            "n":2, "return_weight_versions":true,
        }))
        .unwrap();
        ValidateRequest::validate(&request).unwrap();
        assert!(request.common.return_weight_versions);
        let mut default_request = request.clone();
        default_request.common.return_weight_versions = false;
        let mut default_generator = default_request.response_generator("request".into());
        let default_response = default_generator
            .choice_from_postprocessor(terminal(0, mixed_versions()))
            .unwrap();
        let default_wire =
            serde_json::to_value(WithChoiceWeightVersions(default_response)).unwrap();
        assert!(default_wire["choices"][0].get("weight_versions").is_none());
        assert!(default_wire.get("dynamo_weight_versions").is_none());
        let mut generator = request.response_generator("request".into());

        let ongoing = generator
            .choice_from_postprocessor(BackendOutput {
                index: Some(1),
                text: Some("hello".into()),
                ..backend_output()
            })
            .unwrap();
        let wire = serde_json::to_value(WithChoiceWeightVersions(&ongoing)).unwrap();
        assert!(wire["choices"][0].get("weight_versions").is_none());

        let first = generator
            .choice_from_postprocessor(terminal(1, mixed_versions()))
            .unwrap();
        let encoded = serde_json::to_value(&first).unwrap();
        let first =
            serde_json::from_value::<NvCreateChatCompletionStreamResponse>(encoded).unwrap();
        assert_version_spans(serde_json::to_value(WithChoiceWeightVersions(&first)).unwrap());

        let second = generator
            .choice_from_postprocessor(terminal(0, vec![]))
            .unwrap();
        let stream = futures::stream::iter(
            [ongoing, first, second]
                .into_iter()
                .map(Annotated::from_data),
        );
        let aggregated =
            chat_completions::DeltaAggregator::apply(stream, ParsingOptions::default())
                .await
                .unwrap();
        let wire = serde_json::to_value(WithChoiceWeightVersions(aggregated)).unwrap();
        assert!(wire.get("dynamo_weight_versions").is_none());
        assert_eq!(wire["choices"][0]["weight_versions"], json!([]));
        assert_eq!(
            wire["choices"][1]["weight_versions"],
            json!(mixed_versions())
        );
    }

    #[tokio::test]
    async fn text_completions_rebase_weight_versions_with_prompt_choice_indices() {
        let request: NvCreateCompletionRequest = serde_json::from_value(json!({
            "model":"m", "prompt":"hello", "return_weight_versions":true,
        }))
        .unwrap();
        ValidateRequest::validate(&request).unwrap();
        assert!(request.common.return_weight_versions);
        let mut generator = request.response_generator("request".into());
        let mut response = generator
            .choice_from_postprocessor(terminal(0, mixed_versions()))
            .unwrap();
        response.inner.choices[0].index += 4;
        response.weight_versions.offset_indices(4);
        assert_version_spans(serde_json::to_value(WithChoiceWeightVersions(&response)).unwrap());

        let aggregated = completions::DeltaAggregator::apply(
            futures::stream::iter([Annotated::from_data(response)]),
            ParsingOptions::default(),
        )
        .await
        .unwrap();
        let wire = serde_json::to_value(WithChoiceWeightVersions(aggregated)).unwrap();
        assert_eq!(wire["choices"][0]["index"], 4);
        assert_version_spans(wire);
    }
}
