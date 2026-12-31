// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;
use std::fmt;
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use parking_lot::Mutex;

use super::RequestInputs;

const REPLY_UNKNOWN: u8 = 0;
// A later non-stop outcome can disqualify a stop from short retention.
const REPLY_SINGLE_CHOICE_STOP: u8 = 1;
const REPLY_OTHER: u8 = 2;
const REPLY_TOOL_CALL: u8 = 3;

struct MmRoutingInfo {
    tokens: Box<[u32]>,
    block_hashes: Vec<Vec<u64>>,
    usage: Mutex<MmUsage>,
}

#[derive(Default)]
struct MmUsage {
    replayed: usize,
    prompt: Option<usize>,
    output: usize,
}

struct TokenHistory {
    inputs: RequestInputs,
    prompt: OnceLock<Arc<Vec<u32>>>,
    initial_prompt_len: OnceLock<usize>,
    mm: OnceLock<Box<MmRoutingInfo>>,
    output: Mutex<Vec<u32>>,
    metadata: OnceLock<BTreeMap<String, String>>,
}

impl fmt::Debug for TokenHistory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TokenHistory")
            .field("inputs", &self.inputs)
            .finish_non_exhaustive()
    }
}

#[derive(Debug)]
struct Observed {
    context_tokens: AtomicUsize,
    reply_end: AtomicU8,
    tokens: Option<Box<TokenHistory>>,
}

/// Shared read handle for what the host has observed on one request: its latest logical
/// context, how its reply ended, and any opt-in token history.
///
/// The atomic fields ([`Self::context_tokens`], [`Self::reply_tool_call`],
/// [`Self::reply_single_choice_stop`]) and [`Self::prompt_tokens`] are lock-free;
/// [`Self::output_tokens`] takes a mutex to clone a snapshot of the streamed output.
#[derive(Debug, Clone)]
pub struct RequestProgress {
    observed: Arc<Observed>,
}

/// Write capability paired with [`RequestProgress`].
///
/// Updates are monotonic so concurrent or delayed observations cannot move a
/// request's logical context backwards.
#[derive(Debug, Clone)]
pub struct RequestProgressUpdater {
    observed: Arc<Observed>,
}

impl RequestProgress {
    pub(crate) fn new(initial_context_tokens: usize) -> (Self, RequestProgressUpdater) {
        Self::new_with_inputs(initial_context_tokens, RequestInputs::NONE)
    }

    pub(crate) fn new_with_inputs(
        initial_context_tokens: usize,
        request_inputs: RequestInputs,
    ) -> (Self, RequestProgressUpdater) {
        let tokens = (!request_inputs.is_empty()).then(|| {
            Box::new(TokenHistory {
                inputs: request_inputs,
                prompt: OnceLock::new(),
                initial_prompt_len: OnceLock::new(),
                mm: OnceLock::new(),
                output: Mutex::new(Vec::new()),
                metadata: OnceLock::new(),
            })
        });
        let observed = Arc::new(Observed {
            context_tokens: AtomicUsize::new(initial_context_tokens),
            reply_end: AtomicU8::new(REPLY_UNKNOWN),
            tokens,
        });
        (
            Self {
                observed: Arc::clone(&observed),
            },
            RequestProgressUpdater { observed },
        )
    }

    /// Monotonic high-water mark of context tokens observed across all attempts of this
    /// request.
    ///
    /// Because this value never decreases across retries, it can include tokens from a
    /// discarded attempt that were not forwarded to the client. For logical work accounting
    /// at completion, use [`super::ClassifyEvent::Completed`]'s `context_tokens` (which
    /// resets to the expanded replay length on retry) or [`Self::prompt_tokens`] /
    /// [`Self::output_tokens`] when opted in.
    #[inline]
    pub fn context_tokens(&self) -> usize {
        self.observed.context_tokens.load(Ordering::Relaxed)
    }

    /// Whether the reply ended in a tool call: `finish_reason: tool_calls` on any choice of
    /// the chat response stream.
    ///
    /// `None` until a choice finishes, which can be shortly after the request's terminal
    /// event, so a plugin keeps this handle past that event to read it. With several choices,
    /// `Some(false)` becomes `Some(true)` if a later one ends in a tool call. It stays `None`
    /// when the reply did not finish, for `/v1/completions`, with a Python chat processor,
    /// and when the router runs outside the frontend process.
    ///
    /// It describes the streamed reply, not its delivery: the client can be gone, or the
    /// endpoint can still fail the request, after the value is set. A non-streaming response
    /// is aggregated from that stream afterwards and can, rarely, end differently.
    #[inline]
    pub fn reply_tool_call(&self) -> Option<bool> {
        match self.observed.reply_end.load(Ordering::Relaxed) {
            REPLY_UNKNOWN => None,
            reply_end => Some(reply_end == REPLY_TOOL_CALL),
        }
    }

    /// Whether the native chat frontend observed `stop` after tool parsing for a
    /// request with exactly one choice. Another finish reason or a subsequent stream
    /// error can disqualify that stop.
    ///
    /// Returns `None` until a choice finishes. Like [Self::reply_tool_call], this
    /// describes the reply stream and may arrive after the terminal classifier event.
    #[inline]
    pub fn reply_single_choice_stop(&self) -> Option<bool> {
        match self.observed.reply_end.load(Ordering::Relaxed) {
            REPLY_UNKNOWN => None,
            reply_end => Some(reply_end == REPLY_SINGLE_CHOICE_STOP),
        }
    }
    /// Prompt token IDs captured before classification when the classifier declared
    /// [`RequestInputs::PROMPT_TOKENS`]. Remains stable across migration retries; returns
    /// `None` when not requested or not yet observed.
    ///
    /// Matching token IDs alone does not establish KV reuse: two prompts can share identical
    /// multimodal placeholder token IDs with different media content, or run with different
    /// LoRA adapters or cache namespaces. A plugin estimating KV reuse must account for those
    /// separately or scope matching to text-only sessions with a fixed adapter and cache
    /// namespace.
    pub fn prompt_tokens(&self) -> Option<&[u32]> {
        self.observed
            .tokens
            .as_deref()
            .and_then(|tokens| tokens.prompt.get())
            .map(|prompt| prompt.as_slice())
    }

    /// Unpadded routing tokens from the original multimodal prompt, stable across retries.
    /// `None` for text or when [`RequestInputs::MM_ROUTING_INFO`] was not requested.
    /// An empty slice signals media without a usable routing prompt.
    pub fn mm_routing_tokens(&self) -> Option<&[u32]> {
        Some(&self.observed.tokens.as_deref()?.mm.get()?.tokens)
    }

    /// Extra media identities for a routing block, in prompt order. The routing
    /// tokens themselves can also encode media identity.
    pub fn mm_block_hashes(&self, block: usize) -> &[u64] {
        self.observed
            .tokens
            .as_deref()
            .and_then(|tokens| tokens.mm.get())
            .and_then(|mm| mm.block_hashes.get(block))
            .map_or(&[], Vec::as_slice)
    }

    /// The metadata the request reached the router with: each `x-dynamo-meta-<key>` header under
    /// its lowercase `<key>`, such as a tenant or a service tier. Empty when the request has
    /// none or [`RequestInputs::METADATA`] was not requested.
    ///
    /// Dynamo passes on what the caller sent. A value that decides what a request may use can
    /// be trusted only where a gateway in front of Dynamo sets it and drops the client's own.
    pub fn metadata(&self) -> &BTreeMap<String, String> {
        static NONE: BTreeMap<String, String> = BTreeMap::new();
        self.observed
            .tokens
            .as_deref()
            .and_then(|inputs| inputs.metadata.get())
            .unwrap_or(&NONE)
    }

    /// Worker-reported prompt length (if known) and generated token count for a
    /// multimodal request. With OUTPUT_TOKENS, streamed IDs also count between reports.
    pub fn mm_token_counts(&self) -> Option<(Option<usize>, usize)> {
        let tokens = self.observed.tokens.as_deref()?;
        let usage = tokens.mm.get()?.usage.lock();
        Some((usage.prompt, usage.output.max(tokens.output.lock().len())))
    }

    /// Full cloned snapshot of streamed primary-choice (`index == 0`) output token IDs
    /// observed so far when the classifier declared [`RequestInputs::OUTPUT_TOKENS`]. Empty
    /// when not requested.
    ///
    /// Clones the reply buffer under the writer's mutex; read once at completion rather than
    /// polling on every token (which would copy O(n²) token IDs over a reply).
    pub fn output_tokens(&self) -> Vec<u32> {
        self.observed
            .tokens
            .as_deref()
            .filter(|tokens| tokens.inputs.contains(RequestInputs::OUTPUT_TOKENS))
            .map_or_else(Vec::new, |tokens| tokens.output.lock().clone())
    }

    /// Length of [`Self::output_tokens`] without copying the buffer, so it can be polled while
    /// the reply streams. Retries reconcile it the same way: tokens a discarded attempt
    /// generated are not counted. Zero when [`RequestInputs::OUTPUT_TOKENS`] was not requested.
    pub fn output_token_count(&self) -> usize {
        self.observed
            .tokens
            .as_deref()
            .filter(|tokens| tokens.inputs.contains(RequestInputs::OUTPUT_TOKENS))
            .map_or(0, |tokens| tokens.output.lock().len())
    }
}

impl RequestProgressUpdater {
    #[inline]
    pub fn update_context_tokens(&self, context_tokens: usize) {
        self.observed
            .context_tokens
            .fetch_max(context_tokens, Ordering::Relaxed);
    }

    /// Record how one choice of the reply ended. A tool call on any choice wins.
    #[inline]
    pub fn record_reply_end(&self, tool_call: bool) {
        let reply_end = if tool_call {
            REPLY_TOOL_CALL
        } else {
            REPLY_OTHER
        };
        self.observed
            .reply_end
            .fetch_max(reply_end, Ordering::Relaxed);
    }

    /// Record `stop` after tool-call parsing for a request with exactly one choice.
    #[inline]
    pub fn record_single_choice_stop(&self) {
        self.observed
            .reply_end
            .fetch_max(REPLY_SINGLE_CHOICE_STOP, Ordering::Relaxed);
    }

    /// Disqualify an observed stop when the reply stream later reports an error.
    #[inline]
    pub fn invalidate_single_choice_stop(&self) {
        let _ = self.observed.reply_end.compare_exchange(
            REPLY_SINGLE_CHOICE_STOP,
            REPLY_OTHER,
            Ordering::Relaxed,
            Ordering::Relaxed,
        );
    }

    /// Record prompt token IDs on the first attempt. On a retry, treat the replay suffix
    /// past the initial prompt as authoritative for output tokens (replacing any tokens
    /// observed before a discarded attempt) without mutating [`RequestProgress::prompt_tokens`].
    pub fn observe_prompt_tokens(&self, token_ids: &Arc<Vec<u32>>) {
        let Some(tokens) = self.observed.tokens.as_deref() else {
            return;
        };
        if tokens.initial_prompt_len.set(token_ids.len()).is_ok() {
            if tokens.inputs.contains(RequestInputs::PROMPT_TOKENS) {
                let _ = tokens.prompt.set(Arc::clone(token_ids));
            }
            return;
        }
        let Some(&base) = tokens.initial_prompt_len.get() else {
            return;
        };
        let replayed = token_ids.get(base..).unwrap_or_default();
        if let Some(mm) = tokens.mm.get() {
            let mut usage = mm.usage.lock();
            usage.replayed = replayed.len();
            usage.output = replayed.len();
        }
        if tokens.inputs.contains(RequestInputs::OUTPUT_TOKENS) {
            let mut output = tokens.output.lock();
            output.clear();
            output.extend_from_slice(replayed);
        }
    }

    /// Record the request's metadata when [`RequestInputs::METADATA`] was requested.
    pub fn observe_metadata(&self, metadata: &BTreeMap<String, String>) {
        if let Some(inputs) = self.observed.tokens.as_deref()
            && inputs.inputs.contains(RequestInputs::METADATA)
        {
            inputs.metadata.get_or_init(|| metadata.clone());
        }
    }

    pub(crate) fn observe_mm_routing_info(
        &self,
        routing_tokens: &[u32],
        block_hashes: impl Iterator<Item = Vec<u64>>,
    ) {
        if let Some(tokens) = self.observed.tokens.as_deref()
            && tokens.inputs.contains(RequestInputs::MM_ROUTING_INFO)
        {
            tokens.mm.get_or_init(|| {
                Box::new(MmRoutingInfo {
                    tokens: routing_tokens.into(),
                    block_hashes: block_hashes.collect(),
                    usage: Mutex::default(),
                })
            });
        }
    }

    pub(crate) fn observe_mm_usage(&self, prompt: usize, output: usize) {
        if let Some(mm) = self.observed.tokens.as_deref().and_then(|t| t.mm.get()) {
            let mut usage = mm.usage.lock();
            // A retry includes the previously generated suffix in its prompt.
            if prompt > usage.replayed {
                usage.prompt = Some(prompt - usage.replayed);
            }
            usage.output = usage.replayed.saturating_add(output);
        }
    }

    /// Append streamed primary-choice output token IDs when [`RequestInputs::OUTPUT_TOKENS`]
    /// was requested.
    pub fn observe_output_token_ids(&self, token_ids: &[u32]) {
        if token_ids.is_empty() {
            return;
        }
        if let Some(tokens) = self.observed.tokens.as_deref()
            && tokens.inputs.contains(RequestInputs::OUTPUT_TOKENS)
        {
            tokens.output.lock().extend_from_slice(token_ids);
        }
    }
}
