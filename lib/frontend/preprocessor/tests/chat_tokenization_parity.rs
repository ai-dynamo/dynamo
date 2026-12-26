// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use dynamo_frontend_protocols::openai::chat_completions::NvCreateChatCompletionRequest;
use dynamo_model_card::model_card::ModelDeploymentCard;
use dynamo_preprocessor::OpenAIPreprocessor;
use serde_json::json;

const MODEL_PATH: &str = "../llm/tests/data/sample-models/TinyLlama_v1.1";

#[tokio::test]
async fn text_chat_tokenization_matches_pool_preprocessing() {
    let pool =
        OpenAIPreprocessor::new(ModelDeploymentCard::load_from_disk(MODEL_PATH, None).unwrap())
            .unwrap();

    let candidate =
        OpenAIPreprocessor::new(ModelDeploymentCard::load_from_disk(MODEL_PATH, None).unwrap())
            .unwrap();

    let cases = [
        (
            "ascii",
            json!([
                {"role": "user", "content": "Explain prefix caching."}
            ]),
        ),
        (
            "unicode",
            json!([
                {"role": "user", "content": "Hello, 世界! Bonjour, café."}
            ]),
        ),
        (
            "multi_turn",
            json!([
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "What is KV caching?"},
                {"role": "assistant", "content": "It reuses attention states."},
                {"role": "user", "content": "Why is it useful?"}
            ]),
        ),
        (
            "literal_special_tokens",
            json!([
                {"role": "user", "content": "Explain <s>, </s>, and <|assistant|>."}
            ]),
        ),
        (
            "long_shared_prefix",
            json!([
                {"role": "system", "content": "Use the provided context. ".repeat(256)},
                {"role": "user", "content": "Summarize the context."}
            ]),
        ),
    ];

    for (name, messages) in cases {
        let body = serde_json::to_vec(&json!({
            "model": "TinyLlama_v1.1",
            "messages": messages,
            "stream": false
        }))
        .unwrap();

        let mut pool_request: NvCreateChatCompletionRequest =
            serde_json::from_slice(&body).unwrap();
        pool_request.normalize_reasoning_template_args().unwrap();

        let (expected, _, _) = pool.preprocess_request(&pool_request, None).await.unwrap();

        let mut candidate_request: NvCreateChatCompletionRequest =
            serde_json::from_slice(&body).unwrap();
        candidate_request
            .normalize_reasoning_template_args()
            .unwrap();

        let rendered = candidate
            .apply_template(&candidate_request)
            .unwrap()
            .expect("text chat must produce a rendered prompt");

        let actual = candidate
            .tokenize_rendered_prompt(&rendered)
            .unwrap()
            .into_token_ids();

        assert!(!actual.is_empty(), "{name}: empty token sequence");
        assert_eq!(
            actual.as_slice(),
            expected.token_ids.as_slice(),
            "{name}: token-ID mismatch"
        );
    }
}
