// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Options for a mocker worker's part in disaggregated speculative decoding. Topology A: a
//! target decoder answering the frontend's offer, or a draft model's prefill worker.
//! Topology B: a target decoder paired with one draft decoder.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

/// Which offered models a mocker decoder accepts.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpecDecodeAccept {
    /// Every offered model.
    #[default]
    Offered,
    /// The target model, when offered.
    Target,
    /// The draft model, when offered.
    Draft,
    /// None: the decoder prefills the prompt itself.
    None,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct MockerSpecDecode {
    /// A decoder's answer to an offer.
    pub accept: SpecDecodeAccept,
    /// The draft model a target decoder names on its card. Every other offered model is the
    /// target.
    pub draft_model: Option<String>,
    /// This worker is the draft model's prefill worker.
    pub draft_prefill: bool,
    /// The token ids a draft prefill's prompt must not carry, from its card. With any, the
    /// worker also refuses multimodal input.
    pub drop_token_ids: Vec<u32>,
    /// A decode-first prefill worker runs a request without a decode admission as a plain
    /// prefill instead of refusing it, as an older frontend sends it.
    pub plain_prefill: bool,
    /// Where each fault records that it fired, so that a fault fires once per test id across
    /// workers and a retry succeeds. Without it, a fault fires on every request naming it.
    pub fault_dir: Option<PathBuf>,
    /// Topology B: this worker is a target decoder paired with the draft decoder this names,
    /// as its pairing taint does. It refuses a decode request without a session's or a
    /// release's block, one whose session names another draft decoder, and a release without
    /// the target prefill's handoff. A release ends at once.
    pub session_decoder: Option<String>,
    /// Topology B: how long a target decoder waits before its first token, standing in for
    /// its wait for the draft's state.
    pub session_wait_ms: u64,
}
