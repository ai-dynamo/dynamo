// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use dynamo_tokens::SequenceHash;

#[derive(Debug)]
struct Observed {
    context_tokens: AtomicUsize,
    /// 0 until a choice of the reply finishes, then 1, or 2 once one finished with a tool call.
    reply_end: AtomicU8,
    /// Canonical KV block hashes materialized from streamed output tokens when the
    /// classifier declares [`super::RequestInputs::OUTPUT_HASHES`]. Empty (no heap
    /// allocation) otherwise.
    output_sequence_hashes: Mutex<Vec<SequenceHash>>,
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
        let observed = Arc::new(Observed {
            context_tokens: AtomicUsize::new(initial_context_tokens),
            reply_end: AtomicU8::new(0),
            output_sequence_hashes: Mutex::new(Vec::new()),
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
            0 => None,
            reply_end => Some(reply_end == 2),
        }
    }

    /// Canonical KV block hashes materialized from streamed output tokens (continuing the
    /// prompt's [`super::ClassifyRequest::sequence_hashes`] chain).
    ///
    /// Populated only when the classifier declares [`super::RequestInputs::OUTPUT_HASHES`];
    /// empty otherwise.
    pub fn output_sequence_hashes(&self) -> Vec<SequenceHash> {
        self.observed
            .output_sequence_hashes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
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
        self.observed
            .reply_end
            .fetch_max(1 + u8::from(tool_call), Ordering::Relaxed);
    }

    /// Append canonical KV block hashes materialized from streamed output tokens.
    pub fn append_output_sequence_hashes(&self, hashes: impl IntoIterator<Item = SequenceHash>) {
        self.observed
            .output_sequence_hashes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .extend(hashes);
    }
}
