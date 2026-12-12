// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Python entry points for standalone calibration.
use pyo3::{exceptions::PyRuntimeError, prelude::*};
use std::path::PathBuf;

fn error(e: impl std::fmt::Display) -> PyErr {
    PyRuntimeError::new_err(e.to_string())
}

#[pyfunction]
pub(crate) fn duru_calibration_plan(options: &str, output: PathBuf) -> PyResult<String> {
    use dynamo_router_policies::duru::calibration::{measure::atomic_json, plan::Options};
    let plan = serde_json::from_str::<Options>(options)
        .map_err(error)?
        .design()
        .map_err(error)?;
    atomic_json(&output, &plan).map_err(error)?;
    serde_json::to_string(&plan).map_err(error)
}
struct CalibrationAdapter<'py> {
    adapter: Bound<'py, PyAny>,
}
impl dynamo_router_policies::duru::calibration::measure::Adapter for CalibrationAdapter<'_> {
    fn submit(
        &mut self,
        prompt: &[usize],
        count: usize,
        id: &str,
        salt: &str,
    ) -> dynamo_router_policies::duru::Result<
        dynamo_router_policies::duru::calibration::measure::Response,
    > {
        use dynamo_router_policies::duru::{DuruError, calibration::measure::Response};
        let run = || -> PyResult<Response> {
            let response = self
                .adapter
                .call_method1("submit", (prompt.to_vec(), count, id, salt))?;
            Ok(Response {
                output_tokens: response.get_item("output_tokens")?.extract()?,
                cached_tokens: response.get_item("cached_tokens")?.extract()?,
            })
        };
        run().map_err(|e| DuruError(e.to_string()))
    }
    fn drain(&mut self) -> dynamo_router_policies::duru::Result<()> {
        self.adapter
            .call_method0("drain")
            .map(|_| ())
            .map_err(|e| dynamo_router_policies::duru::DuruError(e.to_string()))
    }
    fn reset(&mut self) -> dynamo_router_policies::duru::Result<()> {
        self.adapter
            .call_method0("reset")
            .map(|_| ())
            .map_err(|e| dynamo_router_policies::duru::DuruError(e.to_string()))
    }
}
#[pyfunction]
pub(crate) fn duru_calibration_measure(
    directory: PathBuf,
    identity_json: &str,
    adapter: Bound<'_, PyAny>,
    resume: bool,
) -> PyResult<String> {
    use dynamo_router_policies::duru::calibration::measure::{Run, measure};
    let ledger: PathBuf = adapter.getattr("ledger")?.extract()?;
    let result = measure(
        Run {
            directory: &directory,
            ledger: &ledger,
            identity_json,
            resume,
        },
        &mut CalibrationAdapter { adapter },
    )
    .map_err(error)?;
    serde_json::to_string(&result).map_err(error)
}
