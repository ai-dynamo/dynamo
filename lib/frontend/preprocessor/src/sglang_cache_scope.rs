// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use dynamo_kv_events::zmq_wire::SGLANG_MM_REQUEST_SALT_PREFIX;
use dynamo_model_card::model_card::ModelDeploymentCard;

use super::{MmRoutingEntry, PreprocessedRequest};

pub(super) fn enabled(card: &ModelDeploymentCard) -> bool {
    card.indexer_identity
        .as_ref()
        .and_then(|identity| identity.semantics())
        .and_then(|semantics| semantics.entries().get("kv_event_request_scope"))
        .is_some_and(|scope| scope == "sglang-routing-labels-v1")
}

pub(super) fn apply(request: &mut PreprocessedRequest, entries: &[MmRoutingEntry]) {
    if entries.is_empty() || request.mm_routing_info.is_none() {
        return;
    }
    let namespace = request
        .routing
        .as_ref()
        .and_then(|routing| routing.cache_namespace.as_deref())
        .unwrap_or_default();
    let mut digest = blake3::Hasher::new();
    digest.update(SGLANG_MM_REQUEST_SALT_PREFIX.as_bytes());
    digest.update(&(namespace.len() as u64).to_le_bytes());
    digest.update(namespace.as_bytes());
    digest.update(&(entries.len() as u64).to_le_bytes());
    for entry in entries {
        let modality = match entry {
            MmRoutingEntry::Image { .. } => 0,
            MmRoutingEntry::Video { .. } => 1,
        };
        digest.update(&[modality]);
        digest.update(&entry.mm_hash().to_le_bytes());
    }
    // SGLang echoes this effective caller namespace in request_cache_salt on
    // every page, including text pages before the first media span.
    request.routing_mut().cache_namespace = Some(format!(
        "{SGLANG_MM_REQUEST_SALT_PREFIX}{}",
        digest.finalize().to_hex()
    ));
}

#[cfg(test)]
mod tests {
    mod boundary;

    use std::sync::Arc;

    use base64::Engine;
    use dynamo_kv_hashing::LocalBlockHash;
    use dynamo_kv_hashing::routing::{BlockHashOptions, compute_block_hash_for_seq};
    use dynamo_model_card::checked_file::CheckedFile;
    use dynamo_model_card::model_card::{ModelDeploymentCard, ModelInfoType};

    use super::*;
    use crate::{NvCreateChatCompletionRequest, OpenAIPreprocessor};

    const BLOCK: usize = 16;
    const PREFIX_BLOCKS: usize = 64;

    fn preprocessor(scoped: bool) -> (Arc<OpenAIPreprocessor>, tempfile::TempDir) {
        let model = tempfile::tempdir().unwrap();
        let config_path = model.path().join("config.json");
        let mut config: serde_json::Value = serde_json::from_str(include_str!(
            "../../llm/tests/data/glm5-next-routing/config.json"
        ))
        .unwrap();
        std::fs::write(
            model.path().join("processor_config.json"),
            include_str!("../../llm/tests/data/glm5-next-routing/processor_config.json"),
        )
        .unwrap();
        // The mock tokenizer lacks GLM's special tokens; model vocabulary
        // metadata admits the real placeholders supplied through token_data.
        config["vocab_size"] = 155_000.into();
        std::fs::write(&config_path, config.to_string()).unwrap();
        let mut card = ModelDeploymentCard::load_from_disk(
            "../llm/tests/data/sample-models/mock-llama-3.1-8b-instruct",
            None,
        )
        .unwrap();
        card.model_info = Some(ModelInfoType::HfConfigJson(
            CheckedFile::from_disk(config_path).unwrap(),
        ));
        card.kv_cache_block_size = BLOCK as u32;
        if scoped {
            card.indexer_identity = Some(
                serde_json::from_value(serde_json::json!({
                    "semantics": {"kv_event_request_scope": "sglang-routing-labels-v1"}
                }))
                .unwrap(),
            );
        }
        (OpenAIPreprocessor::new(card).unwrap(), model)
    }

    fn request(pixel: Option<u8>, salt: Option<&str>) -> NvCreateChatCompletionRequest {
        let mut content = vec![serde_json::json!({
            "type": "text", "text": "shared prefix ".repeat(PREFIX_BLOCKS)
        })];
        let mut tokens = vec![42; BLOCK * PREFIX_BLOCKS];
        if let Some(pixel) = pixel {
            let mut png = std::io::Cursor::new(Vec::new());
            image::DynamicImage::ImageRgb8(image::RgbImage::from_pixel(
                1,
                1,
                image::Rgb([pixel, 0, 0]),
            ))
            .write_to(&mut png, image::ImageFormat::Png)
            .unwrap();
            let url = format!(
                "data:image/png;base64,{}",
                base64::engine::general_purpose::STANDARD.encode(png.into_inner())
            );
            content.push(serde_json::json!({"type": "image_url", "image_url": {"url": url}}));
            tokens.extend([154830, 154854, 154831, 43]);
        }
        serde_json::from_value(serde_json::json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": content}],
            "nvext": {"token_data": tokens, "cache_salt": salt},
            "max_tokens": 1
        }))
        .unwrap()
    }

    fn hashes(request: &PreprocessedRequest) -> Vec<LocalBlockHash> {
        let (tokens, block_mm_infos) = request.block_mm_routing_info();
        compute_block_hash_for_seq(
            tokens,
            BLOCK as u32,
            BlockHashOptions {
                block_mm_infos,
                cache_namespace: request
                    .routing
                    .as_ref()
                    .and_then(|routing| routing.cache_namespace.as_deref()),
                ..Default::default()
            },
        )
    }

    #[tokio::test]
    async fn media_scope_separates_long_text_prefix_and_preserves_replays() {
        let (preprocessor, _model) = preprocessor(true);
        let first = preprocessor
            .preprocess_request(&request(Some(1), Some("tenant-a")), None)
            .await
            .unwrap()
            .0;
        assert!(first.mm_routing_info.is_some());
        assert!(
            first
                .routing
                .as_ref()
                .unwrap()
                .cache_namespace
                .as_ref()
                .unwrap()
                .starts_with(SGLANG_MM_REQUEST_SALT_PREFIX)
        );
        assert_eq!(
            first.extra_args.as_ref().unwrap()["nvext"]["cache_salt"],
            "tenant-a"
        );
        let first_hashes = hashes(&first);
        assert!(first_hashes.len() > PREFIX_BLOCKS);

        for (pixel, salt, replay) in [
            (1, "tenant-a", true),
            (2, "tenant-a", false),
            (1, "tenant-b", false),
        ] {
            let next = preprocessor
                .preprocess_request(&request(Some(pixel), Some(salt)), None)
                .await
                .unwrap()
                .0;
            assert_eq!(first.token_ids, next.token_ids);
            if replay {
                assert_eq!(first_hashes, hashes(&next));
            } else {
                assert!(
                    first_hashes[..PREFIX_BLOCKS]
                        .iter()
                        .zip(hashes(&next))
                        .all(|(first, next)| *first != next)
                );
            }
        }
    }

    #[tokio::test]
    async fn scope_requires_advertisement_and_keeps_text_namespaces() {
        let (legacy, _legacy_model) = preprocessor(false);
        let (scoped, _scoped_model) = preprocessor(true);
        for salt in [None, Some("tenant-a")] {
            let first = legacy
                .preprocess_request(&request(Some(1), salt), None)
                .await
                .unwrap()
                .0;
            let other = legacy
                .preprocess_request(&request(Some(2), salt), None)
                .await
                .unwrap()
                .0;
            assert!(first.mm_routing_info.is_some());
            assert_eq!(
                hashes(&first)[..PREFIX_BLOCKS],
                hashes(&other)[..PREFIX_BLOCKS]
            );
            for processor in [&legacy, &scoped] {
                let text = processor
                    .preprocess_request(&request(None, salt), None)
                    .await
                    .unwrap()
                    .0;
                assert_eq!(
                    text.routing
                        .as_ref()
                        .and_then(|routing| routing.cache_namespace.as_deref()),
                    salt
                );
                assert_eq!(hashes(&text), hashes(&first)[..PREFIX_BLOCKS]);
            }
        }
    }
}
