// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! SGLang engines a frontend dials directly, with no sidecar beside them.

use dynamo_backend_common::direct::{DirectEngineFactory, DirectEngineOptions};
use dynamo_backend_common::plugins::host;

use crate::plugin::engine_factory;

/// Build each listed engine with [`crate::plugin::engine_factory`] as a direct target.
///
/// Three things differ from what the SGLang sidecar builds:
/// - A prefill engine's bootstrap host falls back to the host the engine is
///   dialed at, not to this process's address, which is the frontend's.
/// - The namespace is the frontend's.
/// - The tokenizer path is the frontend's `--model-path` when it has one and
///   the path the engine reports does not exist on the frontend's host.
pub fn direct_engine_factory(options: DirectEngineOptions) -> DirectEngineFactory {
    host::direct_engine_factory(engine_factory(), options)
}
