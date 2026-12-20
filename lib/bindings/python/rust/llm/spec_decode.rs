// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The disaggregated speculative-decoding keys a Python registration passes: `model_role`,
//! `draft_model`, the `disagg_spec_decode` block, and the draft decoder a worker is paired
//! with. See `dynamo_model_card::spec_decode`.

use dynamo_model_card::model_card::ModelDeploymentCard;
use dynamo_model_card::spec_decode::{SpecDecodeError, SpecDecodeRegistration};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// The registration from Python keyword arguments. The checks against the card happen when
/// the card is built.
pub(crate) fn registration(
    model_role: Option<String>,
    draft_model: Option<String>,
    disagg_spec_decode: Option<&Bound<'_, PyAny>>,
    draft_decoder: Option<String>,
) -> PyResult<SpecDecodeRegistration> {
    let block = disagg_spec_decode
        .filter(|block| !block.is_none())
        .map(|block| {
            pythonize::depythonize(block).map_err(|err| {
                PyValueError::new_err(format!("disagg_spec_decode must be a JSON object: {err}"))
            })
        })
        .transpose()?;
    Ok(SpecDecodeRegistration {
        model_role,
        draft_model,
        block,
        draft_decoder,
    })
}

/// Set the keys on a card built without `LocalModelBuilder`, after its runtime config.
pub(crate) fn apply_to_minimal_card(
    registration: &SpecDecodeRegistration,
    card: &mut ModelDeploymentCard,
) -> PyResult<()> {
    registration
        .apply_to_runtime_config(&mut card.runtime_config)
        .and_then(|()| registration.apply_to_card(card))
        .map_err(|error| PyValueError::new_err(error.to_string()))
}

/// A refused speculative-decoding key is the caller's error: `ValueError`.
pub(crate) fn build_error(error: anyhow::Error) -> PyErr {
    if error.downcast_ref::<SpecDecodeError>().is_some() {
        PyValueError::new_err(error.to_string())
    } else {
        crate::to_pyerr(error)
    }
}
