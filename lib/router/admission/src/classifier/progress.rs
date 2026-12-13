// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use tokio::time::Instant;

/// Model, adapter and caller namespace under which identical token IDs denote
/// the same logical prefix. Values come from the request, before worker selection.
#[derive(Clone, Debug, Default, Eq, Hash, PartialEq)]
pub struct TokenHistoryDomain {
    pub model: String,
    pub cache_namespace: Option<String>,
    pub lora_name: Option<String>,
    pub lora_base_model: Option<String>,
    pub lora_source: Option<String>,
    pub lora_version: Option<u16>,
}

struct TokenPrompt {
    domain: TokenHistoryDomain,
    ids: Arc<Vec<u32>>,
}

#[derive(Default)]
struct TokenHistory {
    prompt: OnceLock<TokenPrompt>,
    terminal: OnceLock<(Instant, Vec<u32>)>,
    returned_tokens: AtomicUsize,
}

impl std::fmt::Debug for TokenHistory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TokenHistory")
            .field("prompt_tokens", &self.prompt.get().map(|p| p.ids.len()))
            .field("returned_tokens", &self.returned_tokens)
            .finish_non_exhaustive()
    }
}

const REPLY_UNKNOWN: u8 = 0;
// A later non-stop outcome can disqualify a stop from short retention.
const REPLY_SINGLE_CHOICE_STOP: u8 = 1;
const REPLY_OTHER: u8 = 2;
const REPLY_TOOL_CALL: u8 = 3;

#[derive(Debug)]
struct Observed {
    token_history: Option<Box<TokenHistory>>,
    context_tokens: AtomicUsize,
    reply_end: AtomicU8,
}

/// Lock-free access to what the host has observed for one request: its latest logical
/// context and how its reply ended.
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
        Self::with_token_history(initial_context_tokens, false)
    }

    pub(crate) fn with_token_history(
        initial_context_tokens: usize,
        capture: bool,
    ) -> (Self, RequestProgressUpdater) {
        let observed = Arc::new(Observed {
            token_history: capture.then(Box::default),
            context_tokens: AtomicUsize::new(initial_context_tokens),
            reply_end: AtomicU8::new(REPLY_UNKNOWN),
        });
        (
            Self {
                observed: Arc::clone(&observed),
            },
            RequestProgressUpdater { observed },
        )
    }

    #[inline]
    pub fn context_tokens(&self) -> usize {
        self.observed.context_tokens.load(Ordering::Relaxed)
    }

    /// Exact logical prompt supplied by the host, scoped by model and cache namespace.
    /// Available only on hosts and classifiers that opt into token history.
    pub fn token_prompt(&self) -> Option<(&TokenHistoryDomain, &[u32])> {
        let prompt = self.observed.token_history.as_ref()?.prompt.get()?;
        Some((&prompt.domain, &prompt.ids))
    }

    /// Cumulative token IDs observed on this logical request's response stream.
    /// Retries preserve this count. Worker-side attempts are invisible here.
    pub fn returned_output_tokens(&self) -> usize {
        self.observed
            .token_history
            .as_ref()
            .map_or(0, |h| h.returned_tokens.load(Ordering::Relaxed))
    }

    /// Returned tokens available before a terminal callback, including a partial
    /// reply followed by cancellation. An unexecuted turn has no transcript.
    pub fn finished_output_token_ids(&self) -> Option<&[u32]> {
        self.finished_token_history()
            .map(|(_, ids)| ids)
            .filter(|ids| !ids.is_empty())
    }

    /// Host completion time and returned tokens, available even if the terminal
    /// callback is still queued. A turn with no returned tokens has an empty slice.
    pub fn finished_token_history(&self) -> Option<(Instant, &[u32])> {
        let (at, ids) = self.observed.token_history.as_ref()?.terminal.get()?;
        Some((*at, ids))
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
}

impl RequestProgressUpdater {
    pub(crate) fn set_token_prompt(&self, domain: TokenHistoryDomain, ids: &Arc<Vec<u32>>) {
        if let Some(history) = &self.observed.token_history {
            history.prompt.get_or_init(|| TokenPrompt {
                domain,
                ids: Arc::clone(ids),
            });
        }
    }

    pub(crate) fn set_returned_output_tokens(&self, total: usize) {
        if let Some(history) = &self.observed.token_history {
            history.returned_tokens.store(total, Ordering::Relaxed);
        }
    }

    pub(crate) fn finish_token_history(&self, output: &mut Vec<u32>) {
        if let Some(history) = &self.observed.token_history {
            let _ = history
                .terminal
                .set((Instant::now(), std::mem::take(output)));
        }
    }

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
}
