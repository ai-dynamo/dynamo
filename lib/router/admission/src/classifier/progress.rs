// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use dynamo_tokens::SequenceHash;
use parking_lot::Mutex;

const REPLY_UNKNOWN: u8 = 0;
// A later non-stop outcome can disqualify a stop from short retention.
const REPLY_SINGLE_CHOICE_STOP: u8 = 1;
const REPLY_OTHER: u8 = 2;
const REPLY_TOOL_CALL: u8 = 3;

#[derive(Debug)]
struct Observed {
    context_tokens: AtomicUsize,
    reply_end: AtomicU8,
    /// KV block hashes for the prompt and streamed output when the
    /// classifier declares [`super::RequestInputs::OUTPUT_HASHES`]. `None` otherwise
    /// so non-opt-in requests pay no mutex or heap allocation.
    hashes: Option<Box<LogicalHashes>>,
}

#[derive(Debug, Default)]
struct LogicalHashes {
    prompt: OnceLock<Vec<SequenceHash>>,
    output: Mutex<Vec<SequenceHash>>,
}

/// Shared view of what the host has observed for one request: its latest logical
/// context, how its reply ended, and any opted-in per-request inputs.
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
        Self::new_with_output_hashes(initial_context_tokens, false)
    }

    pub(crate) fn new_with_output_hashes(
        initial_context_tokens: usize,
        track_output_hashes: bool,
    ) -> (Self, RequestProgressUpdater) {
        let observed = Arc::new(Observed {
            context_tokens: AtomicUsize::new(initial_context_tokens),
            reply_end: AtomicU8::new(REPLY_UNKNOWN),
            hashes: track_output_hashes.then(Box::default),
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

    /// Stable content identities for complete prompt blocks, in the configured public
    /// or keyed domain. Independent of the active-sequence load tracking settings.
    pub fn prompt_sequence_hashes(&self) -> Option<&[SequenceHash]> {
        self.observed
            .hashes
            .as_deref()?
            .prompt
            .get()
            .map(Vec::as_slice)
    }

    /// Complete blocks materialized from streamed choice 0, extending
    /// [`Self::prompt_sequence_hashes`] in the same hash domain.
    ///
    /// Populated only when the classifier declares [`super::RequestInputs::OUTPUT_HASHES`];
    /// empty otherwise. Other choices (`n > 1`) are omitted.
    pub fn output_sequence_hashes(&self) -> Vec<SequenceHash> {
        self.observed
            .hashes
            .as_deref()
            .map_or_else(Vec::new, |hashes| hashes.output.lock().clone())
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

    pub(crate) fn observe_prompt_sequence_hashes(&self, prompt: Vec<SequenceHash>) {
        let Some(hashes) = self.observed.hashes.as_deref() else {
            return;
        };
        if let Some(original) = hashes.prompt.get() {
            // Replayed output is now part of the prompt. Include any newly complete
            // block exactly once and keep the original classification input intact.
            let mut output = hashes.output.lock();
            let seen = original.len() + output.len();
            if let Some(new_blocks) = prompt.get(seen..) {
                output.extend_from_slice(new_blocks);
            }
        } else {
            let _ = hashes.prompt.set(prompt);
        }
    }

    /// Append canonical KV block hashes materialized from streamed output tokens.
    pub fn append_output_sequence_hashes(&self, hashes: impl IntoIterator<Item = SequenceHash>) {
        if let Some(slot) = self.observed.hashes.as_deref() {
            slot.output.lock().extend(hashes);
        }
    }
}
