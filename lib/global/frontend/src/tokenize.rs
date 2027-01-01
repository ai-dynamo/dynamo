// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Opt-in tokenization of text chat requests (`--tokenize-model`).
//!
//! The Global Frontend tokenizes a chat request with the preprocessor of the
//! pool frontend and records the cost. It forwards the original body, and
//! the pool tokenizes the request again.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use axum::body::Bytes;
use dynamo_frontend_protocols::TokenIdType;
use dynamo_frontend_protocols::openai::chat_completions::NvCreateChatCompletionRequest;
use dynamo_model_card::model_card::ModelDeploymentCard;
use dynamo_preprocessor::{OpenAIPreprocessor, has_custom_content, request_media_content_types};
use tokio::sync::Semaphore;

/// The preprocessor of each model that the Global Frontend tokenizes for.
pub struct Tokenizers {
    preprocessors: HashMap<String, Arc<OpenAIPreprocessor>>,
    /// Limits the number of requests in preprocessing at one time.
    permits: Arc<Semaphore>,
}

/// Why the Global Frontend did not tokenize a request. The request goes to
/// its pool as usual.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Skip {
    /// No `--tokenize-model` names the model.
    NoTokenizer,
    /// The concurrency limit is full.
    Busy,
    /// The body is not a valid chat request.
    Invalid,
    /// The request has media content.
    Media,
    /// The request supplies its tokens in `nvext.token_data`.
    TokenData,
    /// The preprocessor returned an error.
    Failed,
}

impl Skip {
    pub(crate) const ALL: [Self; 6] = [
        Self::NoTokenizer,
        Self::Busy,
        Self::Invalid,
        Self::Media,
        Self::TokenData,
        Self::Failed,
    ];

    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::NoTokenizer => "no_tokenizer",
            Self::Busy => "busy",
            Self::Invalid => "invalid",
            Self::Media => "media",
            Self::TokenData => "token_data",
            Self::Failed => "failed",
        }
    }
}

impl Tokenizers {
    /// Loads the model card and the tokenizer of each model from its
    /// directory. At most `max_concurrent` requests preprocess at one time.
    pub fn load(models: &[(String, PathBuf)], max_concurrent: usize) -> Result<Self> {
        let mut preprocessors = HashMap::new();
        for (model, directory) in models {
            let card = ModelDeploymentCard::load_from_disk(directory, None).with_context(|| {
                format!(
                    "load the model card of {model} from {}",
                    directory.display()
                )
            })?;
            let preprocessor = OpenAIPreprocessor::new(card)
                .with_context(|| format!("load the preprocessor of {model}"))?;
            if preprocessors.insert(model.clone(), preprocessor).is_some() {
                bail!("--tokenize-model gives {model} two times");
            }
        }
        Ok(Self {
            preprocessors,
            permits: Arc::new(Semaphore::new(max_concurrent)),
        })
    }

    /// The token IDs that the pool frontend gives the chat request in `body`.
    pub(crate) async fn tokenize(
        &self,
        model: &str,
        body: Bytes,
    ) -> Result<Arc<Vec<TokenIdType>>, Skip> {
        let preprocessor = self
            .preprocessors
            .get(model)
            .ok_or(Skip::NoTokenizer)?
            .clone();
        let permit = self
            .permits
            .clone()
            .try_acquire_owned()
            .map_err(|_| Skip::Busy)?;
        // The task keeps the permit until the work ends, also if the client
        // leaves first. Thus the limit holds for the blocking encode too.
        let task = tokio::spawn(async move {
            let _permit = permit;
            let mut request: NvCreateChatCompletionRequest =
                serde_json::from_slice(&body).map_err(|_| Skip::Invalid)?;
            request
                .normalize_reasoning_template_args()
                .map_err(|_| Skip::Invalid)?;
            if has_custom_content(&request)
                || !request_media_content_types(&request.inner.messages).is_empty()
            {
                return Err(Skip::Media);
            }
            if request
                .nvext
                .as_ref()
                .is_some_and(|nvext| nvext.token_data.is_some())
            {
                return Err(Skip::TokenData);
            }
            // The error text can hold request details, so only the outcome counter records it.
            preprocessor
                .preprocess_request(&request, None)
                .await
                .map(|(preprocessed, ..)| preprocessed.token_ids)
                .map_err(|_| Skip::Failed)
        });
        task.await.unwrap_or(Err(Skip::Failed))
    }
}

#[cfg(test)]
mod tests {
    use serde_json::{Value, json};

    use super::*;

    const MODEL: &str = "tiny";
    const MODEL_DIR: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../frontend/llm/tests/data/sample-models/TinyLlama_v1.1"
    );

    fn tokenizers(max_concurrent: usize) -> Tokenizers {
        Tokenizers::load(&[(MODEL.to_owned(), MODEL_DIR.into())], max_concurrent).unwrap()
    }

    fn chat(messages: Value) -> Bytes {
        serde_json::to_vec(&json!({"model": MODEL, "messages": messages, "stream": true}))
            .unwrap()
            .into()
    }

    #[tokio::test]
    async fn text_chat_gets_the_token_ids_of_the_pool() {
        let body = chat(json!([
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Explain <s> and </s>, 世界."},
            {"role": "assistant", "content": "They mark a sequence."},
            {"role": "user", "content": "Why?"}
        ]));
        let pool =
            OpenAIPreprocessor::new(ModelDeploymentCard::load_from_disk(MODEL_DIR, None).unwrap())
                .unwrap();
        let mut request: NvCreateChatCompletionRequest = serde_json::from_slice(&body).unwrap();
        request.normalize_reasoning_template_args().unwrap();
        let (expected, ..) = pool.preprocess_request(&request, None).await.unwrap();

        assert!(!expected.token_ids.is_empty());

        let tokens = tokenizers(1).tokenize(MODEL, body).await;
        assert_eq!(tokens, Ok(expected.token_ids));
    }

    #[tokio::test]
    async fn skips_what_it_cannot_tokenize_as_the_pool_does() {
        let tokenizers = tokenizers(1);
        let text = json!([{"role": "user", "content": "hello"}]);
        let image = json!([{"role": "user", "content": [
            {"type": "text", "text": "What is this?"},
            {"type": "image_url", "image_url": {"url": "http://images.invalid/cat.png"}}
        ]}]);
        let token_data = serde_json::to_vec(&json!({
            "model": MODEL, "messages": text, "nvext": {"token_data": [1, 2, 3]}
        }))
        .unwrap();
        let cases = [
            ("other-model", chat(text.clone()), Skip::NoTokenizer),
            (
                MODEL,
                Bytes::from_static(br#"{"model":"tiny","messages":7}"#),
                Skip::Invalid,
            ),
            (MODEL, chat(image), Skip::Media),
            (MODEL, token_data.into(), Skip::TokenData),
        ];
        for (model, body, skip) in cases {
            assert_eq!(
                tokenizers.tokenize(model, body).await,
                Err(skip),
                "{skip:?}"
            );
        }

        // A request above the concurrency limit is not tokenized.
        let _held = tokenizers.permits.clone().try_acquire_owned().unwrap();
        assert_eq!(
            tokenizers.tokenize(MODEL, chat(text)).await,
            Err(Skip::Busy)
        );
    }

    #[tokio::test]
    async fn the_permit_returns_after_a_busy_request() {
        let tokenizers = tokenizers(1);
        let text = json!([{"role": "user", "content": "hello"}]);
        let held = tokenizers.permits.clone().try_acquire_owned().unwrap();
        assert_eq!(
            tokenizers.tokenize(MODEL, chat(text.clone())).await,
            Err(Skip::Busy)
        );
        drop(held);
        assert!(tokenizers.tokenize(MODEL, chat(text)).await.is_ok());
        assert_eq!(tokenizers.permits.available_permits(), 1);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_client_that_leaves_while_encoding_keeps_the_permit_until_the_encode_ends() {
        let tokenizers = Arc::new(tokenizers(1));
        let long = json!([{"role": "user", "content": "prefix caching ".repeat(300_000)}]);
        let short = json!([{"role": "user", "content": "hello"}]);

        // The client starts the request and leaves once the encode holds the permit.
        let worker = tokenizers.clone();
        let client = tokio::spawn(async move { worker.tokenize(MODEL, chat(long)).await });
        tokio::time::timeout(std::time::Duration::from_secs(10), async {
            while tokenizers.permits.available_permits() == 1 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("the request takes the permit");
        client.abort();
        let left = client.await;
        assert!(
            left.is_err_and(|error| error.is_cancelled()),
            "the client leaves before the encode ends"
        );
        assert_eq!(
            tokenizers.permits.available_permits(),
            0,
            "the encode keeps the permit after the client leaves"
        );
        assert_eq!(
            tokenizers.tokenize(MODEL, chat(short.clone())).await,
            Err(Skip::Busy)
        );

        // The permit comes back when the encode ends.
        tokio::time::timeout(std::time::Duration::from_secs(120), async {
            while tokenizers.permits.available_permits() == 0 {
                tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("the permit comes back when the encode ends");
        assert!(tokenizers.tokenize(MODEL, chat(short)).await.is_ok());
    }
}
