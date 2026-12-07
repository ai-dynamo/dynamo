// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The data types of a model deployment card that the frontend protocols read: the
//! unified parser families, the structural-tag policy and the tensor metadata.
//!
//! They live apart from `dynamo-model-card`, which links `dynamo-runtime`, so that
//! `dynamo-frontend-protocols` can name them without the runtime. `dynamo-model-card`
//! re-exports each one at its old path.

pub mod parser_family;
pub mod structural_tag;
pub mod tensor_model;
