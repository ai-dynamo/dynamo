// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Names of the environment variables that configure the frontend request metrics.
//!
//! They are defined, with their documentation, in the `dynamo-env-names` registry
//! (`llm::metrics`) and re-exported here for the request metrics.

pub use dynamo_env_names::llm::metrics::{
    DEPRECATED_HISTOGRAM_PREFIX, DYN_METRICS_EMBEDDING_LATENCY, DYN_METRICS_INPUT_SEQUENCE,
    DYN_METRICS_ITL, DYN_METRICS_ITL_BUCKETS, DYN_METRICS_OUTPUT_SEQUENCE, DYN_METRICS_PREFIX,
    DYN_METRICS_REQUEST_DURATION, DYN_METRICS_TTFT,
};
