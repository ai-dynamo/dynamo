// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native template metadata and custom/client-search protocol adaptation.

use dynamo_model_card_types::parser_family::ConfiguredParsers;
use dynamo_protocols::types::responses::CustomToolParamFormat;

use super::super::tools::custom_input_or_raw;
use super::*;

#[derive(Clone, Debug, Default)]
pub struct ResponsesToolContext {
    pub tools: Vec<RequestTool>,
    pub declared_tools: Vec<RequestTool>,
    pub(super) native: bool,
    pub names: ToolNameMap,
    pub(super) legacy_history: Option<Vec<ChatCompletionRequestMessage>>,
    pub(super) phase_history: Option<(
        Vec<ChatCompletionRequestMessage>,
        HashMap<usize, MessagePhase>,
    )>,
    pub history_phases: HashMap<usize, MessagePhase>,
    pub(super) history_tool_calls: HashMap<String, Vec<HistoricalToolCall>>,
    pub(super) tool_choice_name: Option<String>,
    pub(super) selected_tools: Option<HashSet<(Option<String>, String)>>,
    pub(super) tool_locations: Vec<ToolLocation>,
}

impl ResponsesToolContext {
    /// Includes original phases when the renderer uses coalesced legacy history.
    pub fn has_history_phases(&self) -> bool {
        self.phase_history.is_some() || !self.history_phases.is_empty()
    }
}

const BARE_TOOL_CALL_ID_PREFIX: &str = "dynamo_bare_tool_v2_";
const LEGACY_BARE_TOOL_CALL_ID_PREFIX: &str = "dynamo_kimi_bare_v2_";

fn bare_tool_item_id(call_id: &str) -> Option<&str> {
    let item_id = call_id
        .strip_prefix(BARE_TOOL_CALL_ID_PREFIX)
        .or_else(|| call_id.strip_prefix(LEGACY_BARE_TOOL_CALL_ID_PREFIX))?;
    let uuid = item_id.strip_prefix("fc_")?.as_bytes();
    // Only the compact lowercase UUIDv4 format emitted by Responses is reserved.
    (uuid.len() == 32
        && uuid[12] == b'4'
        && matches!(uuid[16], b'8'..=b'9' | b'a'..=b'b')
        && uuid
            .iter()
            .all(|&b| b.is_ascii_digit() || matches!(b, b'a'..=b'f')))
    .then_some(item_id)
}

/// The `fc_` item ID of a backend tool call, derived from the chat completion
/// ID, the backend ID and `occurrence`, the number of earlier tool calls in the
/// response with that backend ID. The streaming and unary conversions and the
/// request trace all derive it, so a `call_id` built from it agrees without
/// shared state. It keeps the compact UUIDv4 form that [`bare_tool_item_id`]
/// reserves. A missing ID gets a random item ID.
pub(super) fn tool_call_item_id(chat_id: &str, backend_id: &str, occurrence: u32) -> String {
    if chat_id.is_empty() || backend_id.is_empty() {
        return format!("fc_{}", Uuid::new_v4().simple());
    }
    let key = format!("{chat_id}\n{backend_id}\n{occurrence}");
    let hash = xxhash_rust::xxh3::xxh3_128(key.as_bytes());
    let uuid = uuid::Builder::from_random_bytes(hash.to_le_bytes()).into_uuid();
    format!("fc_{}", uuid.simple())
}

#[derive(Clone, Debug)]
pub(super) struct HistoricalToolCall {
    name: String,
    bare_name: bool,
}

pub(super) fn history_tool_calls(
    input: &InputParam,
    names: &ToolNameMap,
) -> HashMap<String, Vec<HistoricalToolCall>> {
    let mut history: HashMap<String, Vec<HistoricalToolCall>> = HashMap::new();
    let InputParam::Items(items) = input else {
        return history;
    };
    for item in items {
        let (call_id, item_id, name, namespace) = match item {
            InputItem::Item(Item::FunctionCall(call)) => (
                call.call_id.as_str(),
                call.id.as_deref(),
                call.name.as_str(),
                call.namespace.as_deref(),
            ),
            InputItem::Item(Item::CustomToolCall(call)) => (
                call.call_id.as_str(),
                Some(call.id.as_str()),
                call.name.as_str(),
                call.namespace.as_deref(),
            ),
            InputItem::Item(Item::ToolSearchCall(call)) => {
                let Some(call_id) = call.call_id.as_deref() else {
                    continue;
                };
                (call_id, None, "tool_search", None)
            }
            _ => continue,
        };
        // Backend call IDs may repeat across turns. When supplied, the item
        // ID must agree with the marker for this occurrence.
        history
            .entry(call_id.to_owned())
            .or_default()
            .push(HistoricalToolCall {
                name: names.encode(namespace, name),
                bare_name: namespace.is_some()
                    && bare_tool_item_id(call_id)
                        .is_some_and(|marked_id| item_id.is_none_or(|id| id == marked_id)),
            });
    }
    history
}

fn search_call_id(id: Option<&str>) -> anyhow::Result<&str> {
    id.filter(|id| !id.is_empty()).ok_or_else(|| {
        ResponsesConversionError::InvalidArgument(
            "Client tool search requires a nonempty call_id".into(),
        )
        .into()
    })
}

#[derive(Clone, Copy, Debug)]
pub(super) struct ToolLocation {
    input: Option<usize>,
    tool: usize,
    member: Option<usize>,
}

impl std::fmt::Display for ToolLocation {
    fn fmt(&self, fmt: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if let Some(input) = self.input {
            write!(fmt, "input[{input}].")?;
        }
        write!(fmt, "tools[{}]", self.tool)?;
        if let Some(member) = self.member {
            write!(fmt, ".tools[{member}]")?;
        }
        Ok(())
    }
}

pub(super) struct LocatedTool {
    pub(super) tool: RequestTool,
    location: ToolLocation,
    members: Vec<ToolLocation>,
}

impl LocatedTool {
    fn new(tool: RequestTool, input: Option<usize>, index: usize) -> Self {
        let location = ToolLocation {
            input,
            tool: index,
            member: None,
        };
        Self {
            tool,
            location,
            members: Vec::new(),
        }
    }
}

/// Match conversion order and retain the original positions of the callable tools.
pub(super) fn callable_tool_locations(
    tools: &[LocatedTool],
    selected: Option<&HashSet<(Option<String>, String)>>,
) -> Vec<ToolLocation> {
    let selected = selected.map(|tools| {
        tools
            .iter()
            .map(|(namespace, name)| (namespace.as_deref(), name.as_str()))
            .collect::<HashSet<_>>()
    });
    let included = |namespace, name| {
        selected
            .as_ref()
            .is_none_or(|tools| tools.contains(&(namespace, name)))
    };
    let mut locations = Vec::new();
    for entry in tools {
        match &entry.tool.inner {
            Tool::Namespace(namespace) => {
                locations.extend(
                    namespace
                        .tools
                        .iter()
                        .enumerate()
                        .filter(|(_, member)| {
                            included(Some(namespace.name.as_str()), namespace_member_name(member))
                        })
                        .map(|(index, _)| {
                            entry.members.get(index).copied().unwrap_or(ToolLocation {
                                member: Some(index),
                                ..entry.location
                            })
                        }),
                );
            }
            Tool::Function(tool) if included(None, &tool.name) => locations.push(entry.location),
            Tool::Custom(tool) if included(None, &tool.name) => locations.push(entry.location),
            Tool::ToolSearch(_) if included(None, "tool_search") => locations.push(entry.location),
            _ => {}
        }
    }
    locations
}

pub fn effective_response_tools(request: &NvCreateResponse) -> anyhow::Result<Vec<RequestTool>> {
    Ok(located_response_tools(request)?
        .into_iter()
        .map(|entry| entry.tool)
        .collect())
}

pub(super) fn located_response_tools(
    request: &NvCreateResponse,
) -> anyhow::Result<Vec<LocatedTool>> {
    let mut tools: Vec<_> = request
        .inner
        .tools
        .iter()
        .flatten()
        .cloned()
        .enumerate()
        .map(|(index, tool)| LocatedTool::new(tool, None, index))
        .collect();
    let client_search = tools.iter().any(|tool| matches!(&tool.tool.inner, Tool::ToolSearch(search) if search.execution == Some(ToolSearchExecutionType::Client)));
    if tools.iter().any(|tool| matches!(&tool.tool.inner, Tool::ToolSearch(search) if search.execution != Some(ToolSearchExecutionType::Client))) {
        return Err(ResponsesConversionError::UnsupportedContent("Server-executed tool search is not supported".into()).into());
    }
    let search_count = tools
        .iter()
        .filter(|tool| matches!(&tool.tool.inner, Tool::ToolSearch(_)))
        .count();
    if search_count > 1
        || client_search
            && tools.iter().any(|tool| {
                matches!(&tool.tool.inner, Tool::Function(f) if f.name == "tool_search")
                    || matches!(&tool.tool.inner, Tool::Custom(f) if f.name == "tool_search")
            })
    {
        return Err(ResponsesConversionError::InvalidArgument(
            "Client tool search has an ambiguous tool_search definition".into(),
        )
        .into());
    }
    if matches!(
        request.inner.tool_choice,
        Some(RequestToolChoiceParam::ToolSearch)
    ) && !client_search
    {
        return Err(ResponsesConversionError::InvalidArgument(
            "tool_choice=tool_search requires a client tool_search definition".into(),
        )
        .into());
    }
    let mut calls = std::collections::HashSet::new();
    let mut seen_calls = std::collections::HashSet::new();
    if let InputParam::Items(items) = &request.inner.input {
        for (input_index, item) in items.iter().enumerate() {
            match item {
                InputItem::Item(Item::ToolSearchCall(call)) => {
                    if !client_search || call.execution == Some(ToolSearchExecutionType::Server) {
                        return Err(ResponsesConversionError::UnsupportedContent(
                            "Only configured client-executed tool search can be replayed".into(),
                        )
                        .into());
                    }
                    let id = search_call_id(call.call_id.as_deref())?;
                    if !call.arguments.is_object() || !seen_calls.insert(id.to_owned()) {
                        return Err(ResponsesConversionError::InvalidArgument(
                            "Tool search requires object arguments and unique call_id values"
                                .into(),
                        )
                        .into());
                    }
                    calls.insert(id.to_owned());
                }
                InputItem::Item(Item::ToolSearchOutput(result)) => {
                    let id = search_call_id(result.call_id.as_deref())?;
                    if result.execution == Some(ToolSearchExecutionType::Server)
                        || !calls.remove(id)
                    {
                        return Err(ResponsesConversionError::InvalidArgument(
                            "Client tool search output must match a preceding client call".into(),
                        )
                        .into());
                    }
                    for (tool_index, loaded) in result.tools.iter().enumerate() {
                        match &loaded.inner {
                            Tool::Function(f) if f.name != "tool_search" => {
                                tools.retain(|tool| !matches!(&tool.tool.inner, Tool::Function(old) if old.name == f.name) && !matches!(&tool.tool.inner, Tool::Custom(old) if old.name == f.name));
                                tools.push(LocatedTool::new(loaded.clone(), Some(input_index), tool_index));
                            }
                            Tool::Custom(f) if f.name != "tool_search" => {
                                tools.retain(|tool| !matches!(&tool.tool.inner, Tool::Function(old) if old.name == f.name) && !matches!(&tool.tool.inner, Tool::Custom(old) if old.name == f.name));
                                tools.push(LocatedTool::new(loaded.clone(), Some(input_index), tool_index));
                            }
                            Tool::Namespace(ns) => {
                                if let Some(existing) = tools.iter_mut().find(|tool| matches!(&tool.tool.inner, Tool::Namespace(old) if old.name == ns.name)) {
                                    let Tool::Namespace(old) = &mut existing.tool.inner else { unreachable!() };
                                    if existing.members.is_empty() {
                                        existing.members.extend((0..old.tools.len()).map(|member| ToolLocation {
                                            member: Some(member),
                                            ..existing.location
                                        }));
                                    }
                                    for (member_index, member) in ns.tools.iter().enumerate() {
                                        let name = namespace_member_name(member);
                                        let mut previous = old.tools.iter();
                                        existing.members.retain(|_| previous.next().is_some_and(|old| namespace_member_name(old) != name));
                                        old.tools.retain(|old| namespace_member_name(old) != name);
                                        old.tools.push(member.clone());
                                        existing.members.push(ToolLocation {
                                            input: Some(input_index),
                                            tool: tool_index,
                                            member: Some(member_index),
                                        });
                                    }
                                } else { tools.push(LocatedTool::new(loaded.clone(), Some(input_index), tool_index)); }
                            }
                            _ => return Err(ResponsesConversionError::InvalidArgument("Client tool search results must contain function, custom, or namespace tools".into()).into()),
                        }
                    }
                }
                _ => {}
            }
        }
    }
    static ADVISORY_GRAMMAR_WARNING: std::sync::Once = std::sync::Once::new();
    if !ADVISORY_GRAMMAR_WARNING.is_completed() && tools.iter().any(|tool| match &tool.tool.inner {
        Tool::Custom(custom) => matches!(custom.format, CustomToolParamFormat::Grammar(_)),
        Tool::Namespace(namespace) => namespace.tools.iter().any(|member| matches!(
            member,
            NamespaceToolParamTool::Custom(custom) if matches!(custom.format, CustomToolParamFormat::Grammar(_))
        )),
        _ => false,
    }) {
        ADVISORY_GRAMMAR_WARNING.call_once(|| {
            tracing::warn!("Responses custom-tool grammars are advisory; decoding does not enforce regex or Lark constraints");
        });
    }
    Ok(tools)
}

fn namespace_member_name(member: &NamespaceToolParamTool) -> &str {
    match member {
        NamespaceToolParamTool::Function(f) => &f.name,
        NamespaceToolParamTool::Custom(f) => &f.name,
    }
}

pub(super) fn qualified_name(name: &str, namespace: Option<&str>) -> String {
    match namespace {
        Some(ns) => format!("{ns}.{name}"),
        None => name.to_owned(),
    }
}

fn convert_template_tools(
    tools: &[RequestTool],
    native: bool,
) -> anyhow::Result<Vec<ChatCompletionTool>> {
    let inner: Vec<_> = tools.iter().map(|tool| tool.inner.clone()).collect();
    let names = ToolNameMap::new(&inner, None);
    let mut converted = Vec::new();
    let mut origins = HashMap::<String, Option<String>>::new();
    let mut push = |name: &str,
                    description: &Option<String>,
                    parameters: Option<serde_json::Value>,
                    strict: Option<bool>,
                    namespace: Option<&str>|
     -> anyhow::Result<()> {
        let registered = if native {
            qualified_name(name, namespace)
        } else {
            names.encode(namespace, name)
        };
        if let Some(previous) = origins.get(&registered) {
            if previous.as_deref() != namespace {
                return Err(ResponsesConversionError::InvalidArgument(
                    "Responses function tool names are ambiguous after namespace flattening".into(),
                )
                .into());
            }
        } else {
            origins.insert(registered.clone(), namespace.map(str::to_owned));
        }
        converted.push(ChatCompletionTool {
            custom: None,
            r#type: ChatCompletionToolType::Function,
            defer_loading: None,
            function: FunctionObject {
                name: registered,
                description: description.clone(),
                parameters,
                strict,
                defer_loading: None,
            },
        });
        Ok(())
    };
    for tool in tools {
        match &tool.inner {
            Tool::Function(f) => push(
                &f.name,
                &f.description,
                f.parameters.clone(),
                f.strict,
                None,
            )?,
            Tool::Custom(f) => push(
                &f.name,
                &f.description,
                Some(custom_tool_parameters()),
                None,
                None,
            )?,
            Tool::Namespace(ns) => {
                for member in &ns.tools {
                    match member {
                        NamespaceToolParamTool::Function(f) => push(
                            &f.name,
                            &f.description,
                            f.parameters.clone(),
                            f.strict,
                            Some(&ns.name),
                        )?,
                        NamespaceToolParamTool::Custom(f) => push(
                            &f.name,
                            &f.description,
                            Some(custom_tool_parameters()),
                            None,
                            Some(&ns.name),
                        )?,
                    }
                }
            }
            Tool::ToolSearch(search) => {
                if let Some(value) = client_tool_search_function(search) {
                    let f = &value["function"];
                    push(
                        "tool_search",
                        &f["description"].as_str().map(str::to_owned),
                        Some(f["parameters"].clone()),
                        None,
                        None,
                    )?;
                }
            }
            _ => return unsupported_tool(&tool.inner, "tools"),
        }
    }
    Ok(converted)
}

impl NvCreateChatCompletionRequest {
    pub fn validated_effective_tools(
        &self,
    ) -> anyhow::Result<std::borrow::Cow<'_, [ChatCompletionTool]>> {
        if self.responses_tools.is_some() {
            self.validate_responses_tool_definitions()?;
            Ok(std::borrow::Cow::Borrowed(
                self.inner.tools.as_deref().unwrap_or_default(),
            ))
        } else {
            crate::openai::validate::validated_effective_tools(&self.inner)
        }
    }

    /// Qualified names are an internal Responses representation. Validate
    /// caller-supplied namespace and leaf names independently so the ordinary
    /// Chat Completions name rules remain unchanged.
    pub(crate) fn validate_responses_tool_definitions(&self) -> anyhow::Result<()> {
        use crate::openai::validate::{find_tool_definition_conflict, validate_tools};
        let Some(context) = &self.responses_tools else {
            return validate_tools(&self.inner.tools.as_deref());
        };
        let mut definitions = Vec::new();
        for tool in &context.tools {
            if let Tool::Namespace(namespace) = &tool.inner {
                let name = ChatCompletionTool {
                    custom: None,
                    r#type: ChatCompletionToolType::Function,
                    defer_loading: None,
                    function: FunctionObject {
                        name: namespace.name.clone(),
                        ..Default::default()
                    },
                };
                validate_tools(&Some(std::slice::from_ref(&name)))?;
                for member in &namespace.tools {
                    let leaf = ChatCompletionTool {
                        custom: None,
                        r#type: ChatCompletionToolType::Function,
                        defer_loading: None,
                        function: FunctionObject {
                            name: namespace_member_name(member).to_owned(),
                            ..Default::default()
                        },
                    };
                    validate_tools(&Some(std::slice::from_ref(&leaf)))?;
                }
            }
            definitions.extend(convert_template_tools(std::slice::from_ref(tool), false)?);
        }
        validate_tools(&Some(definitions.as_slice()))?;
        let tools = self.inner.tools.as_deref().unwrap_or_default();
        if let Some((first, second)) =
            find_tool_definition_conflict(tools, self.inner.tool_choice.as_ref())
        {
            let (namespace, name) = context.names.decode(&tools[second].function.name);
            let name = qualified_name(name, namespace);
            let locations = context
                .tool_locations
                .get(first)
                .zip(context.tool_locations.get(second))
                .map(|(first, second)| format!(" in {first} and {second}"))
                .unwrap_or_default();
            anyhow::bail!(
                "Conflicting definitions for tool '{name}'{locations}: parameter schemas or strict settings differ"
            );
        }
        Ok(())
    }

    /// Restore wire paths for tools moved by the Responses input compatibility layer.
    pub fn restore_responses_tool_locations(
        &mut self,
        indices: &super::request_compat::ResponseToolIndices,
    ) {
        if let Some(context) = &mut self.responses_tools {
            for location in &mut context.tool_locations {
                if let Some(input) = location.input {
                    if let Some(index) = indices.input.get(input) {
                        location.input = Some(*index);
                    }
                } else if let Some((input, tool)) = location
                    .tool
                    .checked_sub(indices.top_level_tools)
                    .and_then(|index| indices.hoisted_tools.get(index))
                {
                    location.input = Some(*input);
                    location.tool = *tool;
                }
            }
        }
    }

    /// Phase replay is a model capability, independent of namespace rendering.
    pub fn normalize_responses_history_phases(&mut self, enabled: bool) {
        if let Some(context) = &mut self.responses_tools
            && let Some((messages, phases)) = &context.phase_history
        {
            if enabled {
                self.inner.messages = messages.clone();
                context.history_phases = phases.clone();
            } else if let Some(messages) = &context.legacy_history {
                self.inner.messages = messages.clone();
                context.history_phases.clear();
            }
        }
    }

    pub fn normalize_responses_tools(&mut self, native: bool) -> anyhow::Result<()> {
        self.normalize_responses_tools_for_renderer(native, PromptToolHistory::AsProvided)
    }

    pub fn normalize_responses_tools_for_renderer(
        &mut self,
        native: bool,
        history: PromptToolHistory,
    ) -> anyhow::Result<()> {
        // Parser capability selects phase replay independently of tool rendering.
        if let Some(context) = &mut self.responses_tools {
            context.native = native;
        }
        let Some(context) = &self.responses_tools else {
            return Ok(());
        };
        let inner: Vec<_> = context
            .tools
            .iter()
            .map(|tool| tool.inner.clone())
            .collect();
        let names = if native {
            context.names.native()
        } else {
            context.names.clone()
        };
        let mut tools = super::convert_tools(&inner, &names)?;
        if let Some(selected) = &context.selected_tools {
            tools.retain(|tool| {
                let (namespace, name) = names.decode(&tool.function.name);
                selected.contains(&(namespace.map(str::to_owned), name.to_owned()))
            });
        }
        self.inner.tools = Some(tools).filter(|tools| !tools.is_empty());
        let resolve = |name: &str| -> String {
            let (namespace, leaf) = context.names.decode(name);
            if native {
                names.encode_history(namespace, leaf)
            } else {
                names.encode(namespace, leaf)
            }
        };
        let mut occurrences: HashMap<&str, usize> = HashMap::new();
        for message in &mut self.inner.messages {
            if let ChatCompletionRequestMessage::Assistant(message) = message {
                for call in message.tool_calls.iter_mut().flatten() {
                    let occurrence = occurrences.entry(&call.id).or_default();
                    let historical = context
                        .history_tool_calls
                        .get(&call.id)
                        .and_then(|calls| calls.get(*occurrence));
                    let original = historical
                        .map(|call| &call.name)
                        .unwrap_or(&call.function.name);
                    call.function.name = if history == PromptToolHistory::Positional
                        && historical.is_some_and(|call| call.bare_name)
                    {
                        context.names.decode(original).1.to_string()
                    } else {
                        resolve(original)
                    };
                    *occurrence += 1;
                }
            }
        }
        if let Some(ChatCompletionToolChoiceOption::Named(choice)) = &mut self.inner.tool_choice {
            let original = context
                .tool_choice_name
                .as_deref()
                .unwrap_or(&choice.function.name);
            choice.function.name = resolve(original);
        }
        Ok(())
    }

    /// Serialize an in-process request for a Python chat processor. The model's
    /// configured parsers opt into phase replay; metadata stays off worker wires.
    pub fn python_chat_processor_request_json(
        &self,
        parsers: ConfiguredParsers<'_>,
    ) -> Result<serde_json::Value, serde_json::Error> {
        let mut value = serde_json::to_value(self)?;
        if let Some((history, result_indices)) = self
            .python_positional_tool_history(parsers)
            .map_err(serde::ser::Error::custom)?
        {
            value["positional_tool_history"] = serde_json::to_value(history)?;
            if !result_indices.is_empty() {
                value["positional_tool_result_indices"] = serde_json::to_value(result_indices)?;
            }
        }
        if let Some(context) = &self.responses_tools {
            // Preserve canonical prompt aliases separately from the native view
            // and the allowlist-restricted callable tools.
            if let Some(catalog) = self.declared_template_tools()
                && value.get("tools") != Some(&catalog)
            {
                value["responses_declared_template_tools"] = catalog;
            }
            if let Some(template_tools) = self.native_template_tools() {
                // This catalog is renderer-only: Python chooses it after resolving
                // the active template. Keep worker serialization unchanged and
                // switch engine names, selected choice and history as one view.
                let mut native = self.clone();
                native.normalize_responses_history_phases(
                    parsers.preserves_response_message_phases(),
                );
                native
                    .normalize_responses_tools(true)
                    .map_err(serde::ser::Error::custom)?;
                let native = serde_json::to_value(native)?;
                // Match the production Rust preprocessor's Spark-only policy.
                // Other families retain the full native catalog for named choices.
                let render_named_tool_eagerly = parsers.family() == Some("muse_spark");
                value["responses_native_tools"] = serde_json::json!({
                    "render_named_tool_eagerly": render_named_tool_eagerly,
                    "template_tools": template_tools,
                    "tools": native["tools"],
                    "tool_choice": native["tool_choice"],
                    "messages": native["messages"],
                });
            } else if context.selected_tools.is_some()
                && let Some(catalog) = self.declared_template_tools()
            {
                // `allowed_tools` narrows `tools`; Python processors render the
                // declared catalog from the key Chat Completions also uses.
                value["chat_template_tools"] = catalog;
            }
            let history = if parsers.preserves_response_message_phases() {
                context.phase_history.as_ref()
            } else {
                None
            };
            if let Some((messages, history_phases)) = history {
                value["messages"] = serde_json::to_value(messages)?;
                // Assistant ordinals survive multimodal user-message splitting
                // and system-message consolidation; absolute indices do not.
                let phases: Vec<Option<MessagePhase>> = messages
                    .iter()
                    .enumerate()
                    .filter(|(_, message)| {
                        matches!(message, ChatCompletionRequestMessage::Assistant(_))
                    })
                    .map(|(index, _)| history_phases.get(&index).cloned())
                    .collect();
                value["responses_history_phases"] = serde_json::to_value(phases)?;
            } else if let Some(messages) = &context.legacy_history {
                value["messages"] = serde_json::to_value(messages)?;
            }
        }
        Ok(value)
    }

    pub(crate) fn template_messages_json(&self) -> serde_json::Value {
        let mut messages = self.inner.function_template_messages();
        if let Some(context) = &self.responses_tools {
            for (index, phase) in &context.history_phases {
                if let Some(message) = messages.get_mut(*index) {
                    message["recipient"] = serde_json::json!(match phase {
                        MessagePhase::Commentary => "commentary",
                        MessagePhase::FinalAnswer => "user",
                    });
                }
            }
        }
        messages
    }

    /// Renderer view: the full declared catalog. `allowed_tools` narrows only
    /// the backend view (`inner.tools`) and call enforcement, never the prompt.
    fn template_catalog(&self) -> Option<&[RequestTool]> {
        let context = self.responses_tools.as_ref()?;
        // Templates can distinguish absent tools from an empty tool list.
        Some(context.declared_tools.as_slice()).filter(|tools| !tools.is_empty())
    }

    pub(crate) fn declared_template_tools(&self) -> Option<serde_json::Value> {
        let context = self.responses_tools.as_ref()?;
        // Loaded tools share the same resolved aliases as callable tools. Keep
        // the complete catalog here; allowed_tools limits only inner.tools.
        let declared: Vec<_> = context
            .tools
            .iter()
            .map(|tool| tool.inner.clone())
            .collect();
        if declared.is_empty() {
            return None;
        }
        let names = if context.native {
            context.names.native()
        } else {
            context.names.clone()
        };
        let tools = super::convert_tools(&declared, &names).expect("validated declared registry");
        Some(serde_json::to_value(tools).expect("typed tools serialize"))
    }

    pub(crate) fn renderer_template_tools(&self) -> Option<minijinja::Value> {
        if self
            .responses_tools
            .as_ref()
            .is_some_and(|context| !context.native)
        {
            // Flattened renderers need loaded tools and their resolved aliases,
            // even when they prefer this view over raw_tools. Native renderers
            // retain declarations with loaded schemas at their history position.
            return self
                .declared_template_tools()
                .map(minijinja::Value::from_serialize);
        }
        self.native_template_tools()
    }

    pub(crate) fn native_template_tools(&self) -> Option<minijinja::Value> {
        let tools = self.template_catalog()?;
        let wants_native = tools.iter().any(|tool| match &tool.inner {
            Tool::Namespace(_) | Tool::ToolSearch(_) => true,
            Tool::Function(f) => f.defer_loading == Some(true),
            Tool::Custom(f) => f.defer_loading == Some(true),
            _ => false,
        });
        wants_native
            .then(|| minijinja::Value::from_serialize(native_tools_for_chat_template(tools)))
    }
}

impl ResponseParams {
    pub(super) fn is_client_search(&self, name: &str) -> bool {
        let names = self.tool_name_map();
        let (namespace, leaf) = names.decode(name);
        namespace.is_none() && leaf == "tool_search"
            && self.tools.iter().flatten().any(|tool| matches!(tool, Tool::ToolSearch(search) if search.execution == Some(ToolSearchExecutionType::Client)))
    }

    pub(super) fn tool_identity(&self, emitted: &str) -> (String, Option<String>, bool) {
        let names = self.tool_name_map();
        let (decoded_namespace, decoded_name) = names.decode(emitted);
        let resolved = qualified_name(decoded_name, decoded_namespace);
        let emitted = resolved.as_str();
        let tools = if self.loaded_tools.is_empty() {
            self.tools.as_deref().unwrap_or_default()
        } else {
            self.loaded_tools.as_slice()
        };
        // Match qualified names before considering a legacy bare member name.
        for tool in tools {
            if let Tool::Namespace(ns) = tool {
                for member in &ns.tools {
                    let (name, custom) = match member {
                        NamespaceToolParamTool::Function(f) => (&f.name, false),
                        NamespaceToolParamTool::Custom(f) => (&f.name, true),
                    };
                    if qualified_name(name, Some(&ns.name)) == emitted {
                        return (name.clone(), Some(ns.name.clone()), custom);
                    }
                }
            }
        }
        for tool in tools {
            match tool {
                Tool::Function(f) if f.name == emitted => return (emitted.into(), None, false),
                Tool::Custom(f) if f.name == emitted => return (emitted.into(), None, true),
                _ => {}
            }
        }
        let mut found = None;
        for tool in tools {
            if let Tool::Namespace(ns) = tool {
                for member in &ns.tools {
                    let (name, custom) = match member {
                        NamespaceToolParamTool::Function(f) => (&f.name, false),
                        NamespaceToolParamTool::Custom(f) => (&f.name, true),
                    };
                    if name == emitted {
                        if found.is_some() {
                            return (emitted.into(), None, false);
                        }
                        found = Some((name.clone(), Some(ns.name.clone()), custom));
                    }
                }
            }
        }
        found.unwrap_or_else(|| {
            (
                decoded_name.to_owned(),
                decoded_namespace.map(str::to_owned),
                false,
            )
        })
    }

    /// The `call_id` a client receives for a non-search tool call whose
    /// resolved identity is `name` (inside a namespace when `namespaced`).
    fn public_call_id(
        &self,
        item_id: &str,
        call_id: String,
        emitted: &str,
        name: &str,
        namespaced: bool,
    ) -> String {
        match namespaced {
            // Positional tool replay needs the exact spelling emitted by the model.
            // Only synthesize IDs for deployments that opt into spelling preservation.
            true if self.preserve_tool_spelling && emitted == name => {
                format!("{BARE_TOOL_CALL_ID_PREFIX}{item_id}")
            }
            // Derive the replacement from the item so all SSE snapshots agree.
            true if bare_tool_item_id(&call_id).is_some() => format!("call_{item_id}"),
            _ => call_id,
        }
    }

    /// The `call_id` a Responses client receives for the backend tool call
    /// `backend_id` named `emitted`, the `occurrence`th earlier call in the
    /// response with that backend ID, so request traces record the same ID.
    /// Both conversions derive the item ID with [`tool_call_item_id`].
    pub fn public_tool_call_id(
        &self,
        chat_id: &str,
        backend_id: &str,
        occurrence: u32,
        emitted: &str,
    ) -> String {
        if self.is_client_search(emitted) {
            return backend_id.to_owned();
        }
        let (name, namespace, _) = self.tool_identity(emitted);
        let item_id = tool_call_item_id(chat_id, backend_id, occurrence);
        self.public_call_id(
            &item_id,
            backend_id.to_owned(),
            emitted,
            &name,
            namespace.is_some(),
        )
    }

    pub(super) fn tool_output(
        &self,
        item_id: String,
        call_id: String,
        emitted: &str,
        arguments: &str,
        status: OutputStatus,
    ) -> anyhow::Result<OutputItem> {
        if self.is_client_search(emitted) {
            let arguments = match serde_json::from_str::<serde_json::Value>(arguments) {
                Ok(value) if value.is_object() => value,
                _ if status == OutputStatus::Incomplete
                    || (arguments.is_empty() && status == OutputStatus::InProgress) =>
                {
                    // A truncated search has no executable argument object.
                    serde_json::json!({})
                }
                Ok(_) => anyhow::bail!("Client tool search arguments must be an object"),
                Err(error) => return Err(error.into()),
            };
            return Ok(serde_json::from_value(
                serde_json::json!({"type":"tool_search_call","id":item_id,"call_id":call_id,"execution":"client","arguments":arguments,"status":status}),
            )?);
        }
        let (name, namespace, custom) = self.tool_identity(emitted);
        let call_id = self.public_call_id(&item_id, call_id, emitted, &name, namespace.is_some());
        if custom {
            let input = if (arguments.is_empty() && status == OutputStatus::InProgress)
                || (status == OutputStatus::Incomplete
                    && serde_json::from_str::<serde_json::Value>(arguments).is_err())
            {
                // Match Chat: a token limit must not expose a partial adapter wrapper.
                String::new()
            } else {
                // Completed malformed output keeps the existing raw-text fallback.
                custom_input_or_raw(arguments)
            };
            // The custom item has no status field; the response signals truncation.
            // Construct this non_exhaustive type through its wire representation.
            Ok(serde_json::from_value(
                serde_json::json!({"type":"custom_tool_call", "id":item_id,
                "call_id":call_id,"name":name,"namespace":namespace,"input":input}),
            )?)
        } else {
            Ok(OutputItem::FunctionCall(FunctionToolCall {
                caller: None,
                r#async: None,
                id: Some(item_id),
                call_id,
                name,
                namespace,
                arguments: arguments.to_owned(),
                status: Some(status),
            }))
        }
    }

    pub(super) fn echoed_tools(&self) -> Option<Vec<RequestTool>> {
        let mut tools = self.template_tools.clone()?;
        for tool in &mut tools {
            if let Tool::Function(function) = &mut tool.inner {
                function.strict.get_or_insert(true);
            }
            if let Tool::Namespace(ns) = &mut tool.inner {
                for member in &mut ns.tools {
                    if let NamespaceToolParamTool::Function(function) = member {
                        function.strict.get_or_insert(true);
                    }
                }
            }
        }
        Some(tools)
    }
}

/// Serialize echoed tools for Responses output. The spec requires
/// `description` on function tools as `string | null`, but the upstream
/// serializer skips `None`; insert `null` on top-level and namespace member
/// function tools. Request-side serialization is unchanged.
pub(super) fn echoed_tools_json(tools: &[RequestTool]) -> serde_json::Result<serde_json::Value> {
    fn is_function(tool: &serde_json::Value) -> bool {
        tool.get("type").and_then(serde_json::Value::as_str) == Some("function")
    }
    fn insert_null_description(tool: &mut serde_json::Value) {
        if let Some(obj) = tool.as_object_mut() {
            obj.entry("description").or_insert(serde_json::Value::Null);
        }
    }
    let mut value = serde_json::to_value(tools)?;
    for tool in value.as_array_mut().into_iter().flatten() {
        if is_function(tool) {
            insert_null_description(tool);
        } else if tool.get("type").and_then(serde_json::Value::as_str) == Some("namespace") {
            let members = tool
                .get_mut("tools")
                .and_then(serde_json::Value::as_array_mut);
            for member in members.into_iter().flatten().filter(|m| is_function(m)) {
                insert_null_description(member);
            }
        }
    }
    Ok(value)
}

/// Normalize new input item kinds at the API boundary, then reuse main's
/// message converter for media, reasoning, refusal and tool-result semantics.
pub(super) fn normalize_template_input(item: &InputItem) -> anyhow::Result<InputItem> {
    let InputItem::Item(inner) = item else {
        return Ok(item.clone());
    };
    let mut value = serde_json::to_value(item)?;
    match inner {
        Item::CustomToolCall(call) => {
            value["type"] = serde_json::json!("function_call");
            value["arguments"] = serde_json::json!(
                serde_json::json!({CUSTOM_TOOL_INPUT_ARG: call.input}).to_string()
            );
        }
        Item::CustomToolCallOutput(_) => {
            value["type"] = serde_json::json!("function_call_output");
        }
        Item::ToolSearchCall(call) => {
            value["type"] = serde_json::json!("function_call");
            value["name"] = serde_json::json!("tool_search");
            value["call_id"] = serde_json::json!(search_call_id(call.call_id.as_deref())?);
            value["arguments"] = serde_json::json!(call.arguments.to_string());
        }
        Item::ToolSearchOutput(result) => {
            value = serde_json::json!({"type":"function_call_output", "call_id":search_call_id(result.call_id.as_deref())?, "output":serde_json::to_string(&result.tools)?});
        }
        _ => return Ok(item.clone()),
    }
    Ok(serde_json::from_value(value)?)
}

pub(super) fn convert_input_items_with_phases(
    items: &[InputItem],
    names: &ToolNameMap,
) -> anyhow::Result<(
    Vec<ChatCompletionRequestMessage>,
    HashMap<usize, MessagePhase>,
)> {
    let mut messages = Vec::new();
    let mut phases = HashMap::new();
    let mut pending = Vec::new();
    for item in items {
        let phase = match item {
            InputItem::Item(Item::Message(MessageItem::Output(message))) => message.phase,
            InputItem::EasyMessage(message) if message.role == ResponseRole::Assistant => {
                message.phase
            }
            _ => None,
        };
        if let Some(phase) = phase {
            messages.extend(convert_input_items_to_messages(&pending, names)?);
            pending.clear();
            let current = convert_input_items_to_messages(std::slice::from_ref(item), names)?;
            for (offset, message) in current.iter().enumerate() {
                if matches!(message, ChatCompletionRequestMessage::Assistant(_)) {
                    phases.insert(messages.len() + offset, phase);
                }
            }
            messages.extend(current);
        } else {
            pending.push(normalize_template_input(item)?);
        }
    }
    messages.extend(convert_input_items_to_messages(&pending, names)?);
    Ok((messages, phases))
}
