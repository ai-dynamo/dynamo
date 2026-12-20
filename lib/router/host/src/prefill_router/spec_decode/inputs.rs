// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! What a speculative-decoding target takes as input, and the draft model's prompt.
//!
//! A Topology A target takes images when its draft prefill set's cards say which token ids the
//! draft's prompt leaves out. Every other speculative-decoding target refuses images, and
//! every target refuses audio, video and prompt embeddings: the draft cannot build its prompt
//! from them.

use std::sync::Arc;

use dynamo_frontend_protocols::worker::llm_backend::PreprocessedRequest;
use dynamo_model_card::spec_decode::SpecDecodeOrder;
use dynamo_runtime::error::{DynamoError, ErrorClass};

/// The multimodal data key of images. Any other key is a modality speculative decoding refuses.
const IMAGE_MODALITY: &str = "image_url";

/// Checks a request to a speculative-decoding target before a decoder is chosen, and says
/// whether its prompt has images. `order` is the target's setting, `None` while it is not yet
/// linked; `drop_token_ids` is the bound draft prefill set's drop list.
pub(super) fn check_request(
    request: &PreprocessedRequest,
    order: Option<SpecDecodeOrder>,
    drop_token_ids: &[u32],
) -> anyhow::Result<bool> {
    if request.prompt_embeds.is_some() {
        return Err(refused("prompt embeddings"));
    }
    let mut images = request.encoder_result.is_some();
    for (modality, items) in request.multi_modal_data.as_deref().into_iter().flatten() {
        if items.is_empty() {
            continue;
        }
        if modality != IMAGE_MODALITY {
            return Err(refused(&format!("{modality} input")));
        }
        images = true;
    }
    if images && (order != Some(SpecDecodeOrder::DecodeFirst) || drop_token_ids.is_empty()) {
        return Err(refused("images"));
    }
    Ok(images)
}

fn refused(what: &str) -> anyhow::Error {
    let message = format!("this model's speculative decoding does not take {what}; send text only");
    DynamoError::builder()
        .class(ErrorClass::InvalidArgument)
        .message(message.clone())
        .public_message(message)
        .build()
        .into()
}

/// The draft model's prefill request, from the target's: the prompt without the ids in
/// `drop_token_ids`, no multimodal input, and no worker the client or the target's router
/// chose, since those name target workers. Routing uses the same stripped prompt, so the draft
/// worker's cache lookup matches what it computes.
pub(super) fn draft_prefill_request(
    mut request: PreprocessedRequest,
    draft_model: &str,
    drop_token_ids: &[u32],
) -> PreprocessedRequest {
    request.model = draft_model.to_string();
    if !drop_token_ids.is_empty() {
        request.token_ids = Arc::new(
            request
                .token_ids
                .iter()
                .copied()
                .filter(|token| !drop_token_ids.contains(token))
                .collect(),
        );
    }
    request.multi_modal_data = None;
    request.multi_modal_uuids = None;
    request.multi_modal_order = None;
    request.mm_routing_info = None;
    request.mm_processor_kwargs = None;
    request.encoder_result = None;
    request.image_cache_scope = None;
    if let Some(routing) = request.routing.as_mut() {
        routing.backend_instance_id = None;
        routing.prefill_worker_id = None;
        routing.decode_worker_id = None;
        routing.dp_rank = None;
        routing.prefill_dp_rank = None;
        routing.allowed_worker_ids = None;
    }
    request
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;
    use dynamo_frontend_protocols::worker::preprocessor::{MultimodalData, RoutingHints};

    fn request() -> PreprocessedRequest {
        PreprocessedRequest::builder()
            .model("target".to_string())
            .token_ids(vec![1, 99, 2, 99, 3])
            .stop_conditions(Default::default())
            .sampling_options(Default::default())
            .output_options(Default::default())
            .build()
            .unwrap()
    }

    fn with_media(modality: &str) -> PreprocessedRequest {
        let mut request = request();
        request.multi_modal_data = Some(Arc::new(HashMap::from([(
            modality.to_string(),
            vec![MultimodalData::RawUrl(
                "http://media.invalid/item".to_string(),
            )],
        )])));
        request
    }

    fn reason(result: anyhow::Result<bool>) -> String {
        let error = result.unwrap_err();
        let error = error.downcast_ref::<DynamoError>().unwrap();
        assert!(error.public_message().is_some());
        error.reason().to_string()
    }

    #[test]
    fn text_passes_for_either_order() {
        for order in [
            None,
            Some(SpecDecodeOrder::DecodeFirst),
            Some(SpecDecodeOrder::Session),
        ] {
            assert!(!check_request(&request(), order, &[]).unwrap());
        }
        let mut empty = request();
        empty.multi_modal_data = Some(Arc::new(HashMap::from([(
            "video_url".to_string(),
            Vec::new(),
        )])));
        assert!(!check_request(&empty, Some(SpecDecodeOrder::Session), &[]).unwrap());
    }

    #[test]
    fn images_need_a_decode_first_draft_with_a_drop_list() {
        let images = with_media(IMAGE_MODALITY);
        assert!(check_request(&images, Some(SpecDecodeOrder::DecodeFirst), &[99]).unwrap());
        for (order, drop) in [
            (Some(SpecDecodeOrder::DecodeFirst), &[][..]),
            (Some(SpecDecodeOrder::Session), &[99][..]),
            (None, &[99][..]),
        ] {
            assert_eq!(
                reason(check_request(&images, order, drop)),
                "request.invalid_argument"
            );
        }
    }

    #[test]
    fn audio_video_and_embeddings_are_refused_for_every_order() {
        let mut embeddings = request();
        embeddings.prompt_embeds = Some("tensor".to_string());
        for request in [
            with_media("video_url"),
            with_media("audio_url"),
            with_media("custom_modality"),
            embeddings,
        ] {
            for order in [
                None,
                Some(SpecDecodeOrder::DecodeFirst),
                Some(SpecDecodeOrder::Session),
            ] {
                assert_eq!(
                    reason(check_request(&request, order, &[99])),
                    "request.invalid_argument"
                );
            }
        }
    }

    #[test]
    fn the_draft_prompt_drops_its_ids_media_and_worker_pins() {
        let mut target = with_media(IMAGE_MODALITY);
        target.encoder_result = Some(serde_json::json!({"handoff": 1}));
        target.image_cache_scope = Some("scope".to_string());
        target.mm_processor_kwargs = Some(serde_json::json!({}));
        target.routing = Some(RoutingHints {
            backend_instance_id: Some(1),
            prefill_worker_id: Some(2),
            decode_worker_id: Some(3),
            dp_rank: Some(0),
            prefill_dp_rank: Some(0),
            allowed_worker_ids: Some([1, 2].into()),
            cache_namespace: Some("tenant".to_string()),
            ..Default::default()
        });

        let draft = draft_prefill_request(target.clone(), "draft", &[99]);
        assert_eq!(draft.model, "draft");
        assert_eq!(draft.token_ids.as_ref(), &vec![1, 2, 3]);
        assert!(draft.multi_modal_data.is_none());
        assert!(draft.encoder_result.is_none());
        assert!(draft.image_cache_scope.is_none());
        assert!(draft.mm_processor_kwargs.is_none());
        let routing = draft.routing.unwrap();
        assert_eq!(
            (
                routing.backend_instance_id,
                routing.prefill_worker_id,
                routing.decode_worker_id,
                routing.dp_rank,
                routing.prefill_dp_rank,
            ),
            (None, None, None, None, None)
        );
        assert!(routing.allowed_worker_ids.is_none());
        assert_eq!(routing.cache_namespace.as_deref(), Some("tenant"));

        // The target's own request is untouched, and an empty drop list keeps the prompt.
        assert_eq!(target.token_ids.as_ref(), &vec![1, 99, 2, 99, 3]);
        let text = draft_prefill_request(request(), "draft", &[]);
        assert_eq!(text.token_ids.as_ref(), &vec![1, 99, 2, 99, 3]);
    }
}
