// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bind checkpoint requirements at setup. Text parsers use the ordinary
//! postprocessor. A token parser consumes admitted pieces before projection.

pub(super) mod ergo;

use std::{collections::HashMap, pin::Pin, sync::Arc};

use anyhow::{Result, ensure};
use dynamo_frontend_protocols::{
    openai::{
        GuidedToolConstraint,
        chat_completions::{NvCreateChatCompletionRequest, unified_parser},
        tools::validate_openai_tool_choice,
    },
    request_state::tracker::RequestTracker,
    worker::llm_backend::{BackendOutput, PreprocessedRequest},
};
use dynamo_model_card::{
    local_model::runtime_config::{ModelRuntimeConfig, StructuralTagConfig},
    model_card::ModelDeploymentCard,
    parser_family::ERGO_UNIFIED_FAMILY,
};
use dynamo_protocols::types::ChatCompletionTool;
use dynamo_renderer::OAIChatLikeRequest;
use dynamo_runtime::{
    engine::AsyncEngineContext, error::DynamoError, protocols::annotated::Annotated,
};
use dynamo_tokenizers::traits::Tokenizer;
use futures::Stream;
use serde_json::Value;

use crate::token_stream::{self, TokenStreamConfig};
use crate::tool_choice::{install_structural_tag, invalid_argument};

/// Used by standalone prompt rendering as well as chat pipeline setup.
pub(super) fn required_family(card: &ModelDeploymentCard) -> Result<Option<&'static str>> {
    let family = card.required_chat_family();
    if family == Some(ERGO_UNIFIED_FAMILY) {
        ergo::validate_template(card)?;
    }
    Ok(family)
}

/// Native renderers can interpret template arguments differently from the
/// standard reasoning aliases. Invalid arguments are rejected at admission.
pub(super) fn native_thinking(
    parser: Option<&str>,
    args: Option<&HashMap<String, Value>>,
) -> Option<bool> {
    match parser {
        Some(ERGO_UNIFIED_FAMILY) => {
            Some(dynamo_renderer::ergo::thinking_enabled(args).unwrap_or(false))
        }
        _ => None,
    }
}

/// Model-lifetime bindings shared by the parser, worker gate and grammar.
/// Never resolve the vocabulary from an individual request.
pub(super) enum ChatProtocol {
    DecodedText,
    Ergo(unified_parser::ErgoTokens),
}

impl ChatProtocol {
    pub(super) fn bind(
        config: &mut ModelRuntimeConfig,
        required: Option<&'static str>,
        tokenizer: &dyn Tokenizer,
    ) -> Result<Self> {
        let selectors = [&mut config.tool_call_parser, &mut config.reasoning_parser];
        if let Some(family) = required {
            for selector in selectors {
                ensure!(
                    selector.as_deref().is_none_or(|name| name == family),
                    "{family} checkpoints require the token-native {family} parser"
                );
                selector.get_or_insert_with(|| family.to_owned());
            }
        } else {
            for selector in selectors.into_iter().filter_map(|s| s.as_deref()) {
                ensure!(
                    !dynamo_parsers_v2::is_token_native_unified_family(selector),
                    "The {selector} parser requires a matching native checkpoint and tokenizer"
                );
            }
        }
        match required {
            Some(ERGO_UNIFIED_FAMILY) => Ok(Self::Ergo(unified_parser::ergo_tokens(tokenizer)?)),
            Some(family) => anyhow::bail!("No token parser registered for {family}"),
            None => {
                unified_parser::check_family_tokens(
                    config.tool_call_parser.as_deref(),
                    config.reasoning_parser.as_deref(),
                    tokenizer,
                )?;
                Ok(Self::DecodedText)
            }
        }
    }

    pub(super) fn uses_token_ids(&self) -> bool {
        match self {
            Self::DecodedText => false,
            Self::Ergo(_) => true,
        }
    }

    pub(super) fn validate_request(&self, request: &impl OAIChatLikeRequest) -> Result<()> {
        match self {
            Self::DecodedText => Ok(()),
            Self::Ergo(_) => ergo::validate_request(request),
        }
    }

    /// None delegates to ordinary guidance. A native grammar can explicitly
    /// select no constraint, which must bypass the forced-JSON fallback.
    pub(super) fn apply_tool_grammar(
        &self,
        request: &NvCreateChatCompletionRequest,
        tools: &[ChatCompletionTool],
        config: Option<&StructuralTagConfig>,
        common: &mut PreprocessedRequest,
    ) -> Result<Option<GuidedToolConstraint>, DynamoError> {
        let tag = match self {
            Self::DecodedText => return Ok(None),
            Self::Ergo(tokens) => {
                validate_openai_tool_choice(request.inner.tool_choice.as_ref(), Some(tools))
                    .map_err(|error| invalid_argument(error.to_string(), None))?;
                crate::structural_tag::ergo::tool_grammar(
                    request,
                    tools,
                    &tokens.protocol,
                    &tokens.special_ids,
                    config.unwrap_or(&Default::default()),
                )
            }
        }
        .map_err(|error| {
            let message = error.to_string();
            invalid_argument(&message, Some(&message))
        })?;
        Ok(Some(if let Some(tag) = tag {
            install_structural_tag(common, tag);
            GuidedToolConstraint::StructuralTag
        } else {
            GuidedToolConstraint::None
        }))
    }

    pub(super) fn prepare_token_stream(
        &self,
        tokenizer: &Arc<dyn Tokenizer>,
        request: &NvCreateChatCompletionRequest,
        streaming: bool,
        common: &mut PreprocessedRequest,
        tracker: Option<&Arc<RequestTracker>>,
    ) -> Result<Option<PreparedTokenStream>> {
        match self {
            Self::DecodedText => Ok(None),
            Self::Ergo(tokens) => {
                let protocol = ergo::ErgoRequest::prepare(tokens.protocol, request, common)?;
                let config = TokenStreamConfig::prepare(
                    protocol,
                    tokenizer.clone(),
                    streaming,
                    common,
                    tracker.cloned(),
                );
                Ok(Some(PreparedTokenStream::Ergo(config)))
            }
        }
    }
}

pub(super) enum PreparedTokenStream {
    Ergo(TokenStreamConfig<ergo::ErgoRequest>),
}

impl PreparedTokenStream {
    pub(super) fn parse<S>(
        self,
        stream: S,
        context: Arc<dyn AsyncEngineContext>,
    ) -> Pin<Box<dyn Stream<Item = Annotated<BackendOutput>> + Send>>
    where
        S: Stream<Item = Annotated<BackendOutput>> + Send + 'static,
    {
        match self {
            Self::Ergo(config) => token_stream::parse_stream(stream, config, context),
        }
    }
}
