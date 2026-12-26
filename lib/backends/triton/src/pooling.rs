// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! OpenAI `/v1/classify` and `/v1/embeddings` serving on top of Triton models with one `TYPE_STRING` input and one `TYPE_FP32` output.
//!
//! This is the Rust counterpart of the Python Triton worker's `pooling_common.py`, `classify_handler.py`, and `embedding_handler.py`.
//! The frontend sends the OpenAI request as JSON; the sidecar forwards its text prompts to Triton as one BYTES tensor and wraps the `FP32` rows Triton returns in the OpenAI response.
//! Tokenization stays inside the Triton model (typically an ensemble), so token-ID input is rejected, and any other request field reaches the model only through an optional input of the same name.

mod classify;
mod embeddings;

use std::sync::Arc;

use async_trait::async_trait;
use dynamo_backend_common::error::{cannot_connect, invalid_argument};
use dynamo_backend_common::{
    BackendError, DynamoError, EngineConfig, ErrorType, GenerateContext, HEALTH_CHECK_KEY,
    RawEngine,
};
use dynamo_llm::grpc::service::kserve::inference;
use dynamo_llm::grpc::service::kserve::inference::infer_parameter::ParameterChoice;
use futures::stream::BoxStream;
use serde_json::{Value, json};

use crate::client::TritonClient;

pub(crate) use classify::Classify;
pub(crate) use embeddings::Embeddings;

/// A task served on top of a STRING-in, FP32-out Triton model.
#[async_trait]
pub(crate) trait TextTask: Send + Sync + 'static {
    /// Task name used in error messages (`classify` or `embedding`).
    const LABEL: &'static str;
    /// OpenAI endpoint this task serves.
    const ENDPOINT: &'static str;
    /// CLI flag that serves a model through this task.
    const FLAG: &'static str;
    /// Request fields the task reads itself; any other set field is a control for the model.
    const FIELDS: &'static [&'static str];

    type Request: serde::Serialize + serde::de::DeserializeOwned + Send + 'static;

    /// Validate `request` for `model` and return it with its text prompts.
    fn parse(
        &self,
        model: &TextModel,
        request: Value,
    ) -> Result<(Self::Request, Vec<String>), DynamoError>;

    /// Build the OpenAI response from one FP32 row per prompt.
    async fn respond(
        &self,
        model: &TextModel,
        request: Self::Request,
        prompts: &[String],
        rows: Rows,
        controls: &ControlInputs,
        context_id: &str,
    ) -> Result<Value, DynamoError>;

    /// Empty response returned to a health-check probe.
    fn probe_response(&self, model_name: &str) -> Value;
}

/// A request's controls, as (input name, KServe wire type, one tensor element).
#[derive(Default)]
pub(crate) struct ControlInputs(Vec<(String, &'static str, Vec<u8>)>);

/// The tensor element for `value` in an input of `data_type`, or `None` when its JSON type does not fit.
fn control_element(value: &Value, data_type: inference::DataType) -> Option<Vec<u8>> {
    use inference::DataType::*;
    Some(match data_type {
        TypeBool => vec![u8::from(value.as_bool()?)],
        TypeInt8 => i8::try_from(value.as_i64()?).ok()?.to_le_bytes().to_vec(),
        TypeInt16 => i16::try_from(value.as_i64()?).ok()?.to_le_bytes().to_vec(),
        TypeInt32 => i32::try_from(value.as_i64()?).ok()?.to_le_bytes().to_vec(),
        TypeInt64 => value.as_i64()?.to_le_bytes().to_vec(),
        TypeUint8 => u8::try_from(value.as_u64()?).ok()?.to_le_bytes().to_vec(),
        TypeUint16 => u16::try_from(value.as_u64()?).ok()?.to_le_bytes().to_vec(),
        TypeUint32 => u32::try_from(value.as_u64()?).ok()?.to_le_bytes().to_vec(),
        TypeUint64 => value.as_u64()?.to_le_bytes().to_vec(),
        TypeFp32 => {
            let value = value.as_f64()? as f32;
            value.is_finite().then_some(value)?.to_le_bytes().to_vec()
        }
        TypeFp64 => value.as_f64()?.to_le_bytes().to_vec(),
        // A JSON object or array goes as its JSON text.
        TypeString => match value {
            Value::String(text) => bytes_tensor(std::iter::once(text.as_str())),
            Value::Object(_) | Value::Array(_) => {
                bytes_tensor(std::iter::once(value.to_string().as_str()))
            }
            _ => return None,
        },
        _ => return None,
    })
}

/// The JSON type of `value`, for error messages.
fn json_kind(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "a boolean",
        Value::Number(number) if number.is_f64() => "a number",
        Value::Number(_) => "an integer",
        Value::String(_) => "a string",
        Value::Array(_) => "an array",
        Value::Object(_) => "an object",
    }
}

/// Why `value` does not fit an input of `data_type`: out of its range, or of another JSON type.
fn mismatch(value: &Value, data_type: inference::DataType) -> String {
    use inference::DataType::{TypeFp32, TypeFp64};
    let integer = value.is_i64() || value.is_u64();
    let in_range_type = match data_type {
        TypeFp32 | TypeFp64 => value.is_number(),
        _ => integer && control_datatype(data_type).is_some_and(|wire| wire.contains("INT")),
    };
    if in_range_type {
        format!(
            "{} out of {} range",
            json_kind(value),
            data_type.as_str_name()
        )
    } else {
        json_kind(value).to_string()
    }
}

/// KServe wire datatype of an input a request field can fill.
fn control_datatype(data_type: inference::DataType) -> Option<&'static str> {
    use inference::DataType::*;
    Some(match data_type {
        TypeBool => "BOOL",
        TypeInt8 => "INT8",
        TypeInt16 => "INT16",
        TypeInt32 => "INT32",
        TypeInt64 => "INT64",
        TypeUint8 => "UINT8",
        TypeUint16 => "UINT16",
        TypeUint32 => "UINT32",
        TypeUint64 => "UINT64",
        TypeFp32 => "FP32",
        TypeFp64 => "FP64",
        TypeString => "BYTES",
        _ => return None,
    })
}

/// A Triton model resolved to the tensors a [`TextTask`] reads and writes.
pub(crate) struct TextModel {
    name: String,
    input: String,
    output: String,
    max_batch_size: i32,
    /// Whether the output declares a `label_filename`, so Triton can name its classes.
    labelled: bool,
    /// Optional `dims: [ 1 ]` inputs a request field can fill: name, type and wire datatype.
    controls: Vec<(String, inference::DataType, &'static str)>,
    /// The task's request fields as serialized with only `model` and `input` set.
    defaults: serde_json::Map<String, Value>,
    client: TritonClient,
}

impl TextModel {
    /// Resolve the STRING input and FP32 output from `config`, failing at startup for a model the task cannot serve.
    pub(crate) fn new<T: TextTask>(
        name: &str,
        config: &inference::ModelConfig,
        client: TritonClient,
    ) -> Result<Self, DynamoError> {
        let label = T::LABEL;
        let mut string_inputs: Vec<&inference::ModelInput> = config
            .input
            .iter()
            .filter(|input| input.data_type == inference::DataType::TypeString as i32)
            .collect();
        // Optional STRING inputs take request fields, so beside them the text input is the required one.
        let mut kind = "TYPE_STRING input";
        if string_inputs.len() > 1 {
            string_inputs.retain(|input| !input.optional);
            if string_inputs.is_empty() {
                kind = "required TYPE_STRING input";
            }
        }
        let string_inputs: Vec<&str> = string_inputs
            .iter()
            .map(|input| input.name.as_str())
            .collect();
        let input = resolve_tensor(
            &string_inputs,
            || format!("Triton {label} model '{name}'"),
            kind,
        )?;
        // Requests carry only the STRING input, so every other input must be optional.
        let required: Vec<&str> = config
            .input
            .iter()
            .filter(|candidate| candidate.name != input && !candidate.optional)
            .map(|candidate| candidate.name.as_str())
            .collect();
        if !required.is_empty() {
            return Err(invalid_argument(format!(
                "Triton {label} model '{name}' declares required input(s) {required:?} besides STRING input '{input}'; the {} path sends only '{input}'. \
                 Mark those inputs `optional: true` in the model's config.pbtxt, or drop it from {} to serve it as a KServe tensor model.",
                T::ENDPOINT,
                T::FLAG
            )));
        }
        // Requests carry one string per item, so the input must be shaped [1] or [-1].
        let dims = &config
            .input
            .iter()
            .find(|candidate| candidate.name == input)
            .expect("resolved input is one of the model's inputs")
            .dims;
        if !matches!(dims.as_slice(), [1] | [-1]) {
            return Err(invalid_argument(format!(
                "Triton {label} model '{name}' STRING input '{input}' has dims={dims:?}; the {} path supports only dims=[1] or dims=[-1] (one string per request item). \
                 Change the model's config.pbtxt to one of the supported layouts, or drop it from {} to serve it as a KServe tensor model.",
                T::ENDPOINT,
                T::FLAG
            )));
        }

        let controls: Vec<_> = config
            .input
            .iter()
            .filter(|candidate| candidate.name != input && candidate.dims == [1])
            .filter_map(|candidate| {
                let data_type = inference::DataType::try_from(candidate.data_type).ok()?;
                Some((
                    candidate.name.clone(),
                    data_type,
                    control_datatype(data_type)?,
                ))
            })
            .collect();

        let fp32_outputs: Vec<&str> = config
            .output
            .iter()
            .filter(|output| output.data_type == inference::DataType::TypeFp32 as i32)
            .map(|output| output.name.as_str())
            .collect();
        let output = resolve_tensor(
            &fp32_outputs,
            || format!("Triton {label} model '{name}'"),
            "TYPE_FP32 output",
        )?;
        let labelled = config
            .output
            .iter()
            .any(|candidate| candidate.name == output && !candidate.label_filename.is_empty());

        // A field the request type always sends, such as `priority`, holds its default when the client leaves it unset.
        let defaults = match serde_json::from_value::<T::Request>(json!({"model": "", "input": ""}))
            .and_then(serde_json::to_value)
        {
            Ok(Value::Object(defaults)) => defaults,
            other => {
                return Err(unknown(format!(
                    "the Triton {label} worker cannot read the default {} request: {other:?}",
                    T::ENDPOINT
                )));
            }
        };

        tracing::info!(
            task = label,
            model = name,
            input,
            output,
            batched = config.max_batch_size > 0,
            labelled,
            controls = ?controls.iter().map(|(name, _, _)| name).collect::<Vec<_>>(),
            "Triton text model resolved"
        );
        Ok(Self {
            name: name.to_string(),
            input,
            output,
            max_batch_size: config.max_batch_size,
            labelled,
            controls,
            defaults,
            client,
        })
    }

    pub(crate) fn name(&self) -> &str {
        &self.name
    }

    pub(crate) fn labelled(&self) -> bool {
        self.labelled
    }

    fn batched(&self) -> bool {
        self.max_batch_size > 0
    }

    /// The tensor elements of the request's controls, refusing one the model declares no input for or whose value does not fit that input.
    ///
    /// Reads the parsed request, so a field this version's request type does not know is ignored, as before controls were read.
    fn control_inputs<T: TextTask>(
        &self,
        request: &T::Request,
    ) -> Result<ControlInputs, DynamoError> {
        let (label, name) = (T::LABEL, &self.name);
        let fields = match serde_json::to_value(request) {
            Ok(Value::Object(fields)) => fields,
            other => {
                return Err(unknown(format!(
                    "the Triton {label} worker cannot read the request's fields: {other:?}"
                )));
            }
        };
        let mut inputs = Vec::new();
        for (field, value) in fields {
            if T::FIELDS.contains(&field.as_str())
                || value.is_null()
                || self.defaults.get(&field) == Some(&value)
            {
                continue;
            }
            let Some((_, data_type, wire_type)) =
                self.controls.iter().find(|(input, _, _)| *input == field)
            else {
                return Err(invalid_argument(format!(
                    "the Triton {label} model '{name}' does not accept '{field}': it declares no optional '{field}' input with dims [ 1 ] \
                     and a type a JSON value can fill (BOOL, an integer or float type, or STRING). \
                     Send the field unset, or declare that input in the model's config.pbtxt."
                )));
            };
            let Some(element) = control_element(&value, *data_type) else {
                return Err(invalid_argument(format!(
                    "the Triton {label} model '{name}' declares input '{field}' as {}, which cannot hold '{field}' ({}). \
                     Send a value of that type, or change the input's type in the model's config.pbtxt.",
                    data_type.as_str_name(),
                    mismatch(&value, *data_type)
                )));
            };
            inputs.push((field, *wire_type, element));
        }
        Ok(ControlInputs(inputs))
    }

    /// Reject a prompt count the model's batching configuration cannot accept.
    pub(crate) fn check_batch<T: TextTask>(&self, prompts: &[String]) -> Result<(), DynamoError> {
        let (label, name, max) = (T::LABEL, &self.name, self.max_batch_size);
        if !self.batched() && prompts.len() > 1 {
            return Err(invalid_argument(format!(
                "Triton {label} model '{name}' is unbatched (max_batch_size={max}) and received {} prompts. \
                 Send one prompt per request, or raise max_batch_size in the model's config.pbtxt.",
                prompts.len()
            )));
        }
        if self.batched() && prompts.len() > max as usize {
            return Err(invalid_argument(format!(
                "Triton {label} model '{name}' accepts at most {max} prompts per request (max_batch_size); received {}. \
                 Split the batch or raise max_batch_size in the model's config.pbtxt.",
                prompts.len()
            )));
        }
        Ok(())
    }

    /// Infer request carrying `prompts` as the model's BYTES input and asking for `output`.
    fn request(
        &self,
        prompts: &[String],
        output: inference::model_infer_request::InferRequestedOutputTensor,
        controls: &ControlInputs,
    ) -> inference::ModelInferRequest {
        // Shape [N, 1] for a batching model, else [N].
        let count = prompts.len() as i64;
        let shape = if self.batched() {
            vec![count, 1]
        } else {
            vec![count]
        };
        let mut inputs = vec![inference::model_infer_request::InferInputTensor {
            name: self.input.clone(),
            datatype: "BYTES".to_string(),
            shape: shape.clone(),
            ..Default::default()
        }];
        let mut raw_input_contents = vec![bytes_tensor(prompts.iter().map(String::as_str))];
        for (name, wire_type, element) in &controls.0 {
            inputs.push(inference::model_infer_request::InferInputTensor {
                name: name.clone(),
                datatype: wire_type.to_string(),
                shape: shape.clone(),
                ..Default::default()
            });
            raw_input_contents.push(element.repeat(prompts.len()));
        }
        inference::ModelInferRequest {
            model_name: self.name.clone(),
            inputs,
            outputs: vec![output],
            raw_input_contents,
            ..Default::default()
        }
    }

    /// Run `prompts` through Triton and return one FP32 row per prompt.
    pub(crate) async fn infer_rows(
        &self,
        prompts: &[String],
        controls: &ControlInputs,
    ) -> Result<Rows, DynamoError> {
        let request = self.request(
            prompts,
            inference::model_infer_request::InferRequestedOutputTensor {
                name: self.output.clone(),
                ..Default::default()
            },
            controls,
        );
        let response = self.client.infer(request).await?;
        let (shape, values) = self.fp32_output(response)?;
        let rows = Rows::new(values, &shape, self.batched()).map_err(|detail| {
            unknown(format!(
                "Triton model '{}' {detail} for output '{}' (max_batch_size={})",
                self.name, self.output, self.max_batch_size
            ))
        })?;
        // A batch of N prompts must produce exactly N rows.
        if rows.len() != prompts.len() {
            return Err(unknown(format!(
                "Triton model '{}' returned {} row(s) for {} input(s); expected one row per input. \
                 Check the model's batching config or ensemble output shape.",
                self.name,
                rows.len(),
                prompts.len()
            )));
        }
        Ok(rows)
    }

    /// Ask Triton for the top `class_count` classes of `prompt` as `"<score>:<index>[:<label>]"` strings.
    pub(crate) async fn classify(
        &self,
        prompt: &str,
        class_count: usize,
        controls: &ControlInputs,
    ) -> Result<Vec<String>, DynamoError> {
        let request = self.request(
            std::slice::from_ref(&prompt.to_string()),
            inference::model_infer_request::InferRequestedOutputTensor {
                name: self.output.clone(),
                parameters: [(
                    "classification".to_string(),
                    inference::InferParameter {
                        parameter_choice: Some(ParameterChoice::Int64Param(class_count as i64)),
                    },
                )]
                .into(),
            },
            controls,
        );
        let response = self.client.infer(request).await?;
        self.classes(&response)
    }

    /// Read the classification strings from `response`'s raw contents, or from its typed contents when Triton sent no raw buffer.
    fn classes(
        &self,
        response: &inference::ModelInferResponse,
    ) -> Result<Vec<String>, DynamoError> {
        let index = self.output_index(response)?;
        let raw = response
            .raw_output_contents
            .get(index)
            .map(Vec::as_slice)
            .unwrap_or_default();
        if raw.is_empty() {
            let contents = response.outputs[index].contents.as_ref();
            return Ok(contents
                .map(|contents| {
                    contents
                        .bytes_contents
                        .iter()
                        .map(|class| String::from_utf8_lossy(class).into_owned())
                        .collect()
                })
                .unwrap_or_default());
        }
        parse_bytes_tensor(raw).ok_or_else(|| {
            unknown(format!(
                "Triton model '{}' returned a malformed classification for output '{}'",
                self.name, self.output
            ))
        })
    }

    fn output_index(&self, response: &inference::ModelInferResponse) -> Result<usize, DynamoError> {
        response
            .outputs
            .iter()
            .position(|output| output.name == self.output)
            .ok_or_else(|| {
                unknown(format!(
                    "Triton model '{}' returned no output '{}'",
                    self.name, self.output
                ))
            })
    }

    fn fp32_output(
        &self,
        mut response: inference::ModelInferResponse,
    ) -> Result<(Vec<i64>, Vec<f32>), DynamoError> {
        let index = self.output_index(&response)?;
        let output = &mut response.outputs[index];
        if output.datatype != "FP32" {
            return Err(unknown(format!(
                "Triton model '{}' output '{}' has datatype {}; expected FP32",
                self.name, self.output, output.datatype
            )));
        }
        let values = match response.raw_output_contents.get(index) {
            Some(raw) => {
                if !raw.len().is_multiple_of(4) {
                    return Err(unknown(format!(
                        "Triton model '{}' output '{}' has {} raw bytes, which is not a whole number of FP32 values",
                        self.name,
                        self.output,
                        raw.len()
                    )));
                }
                raw.chunks_exact(4)
                    .map(|bytes| f32::from_le_bytes(bytes.try_into().expect("chunk of four")))
                    .collect()
            }
            None => output
                .contents
                .take()
                .map(|contents| contents.fp32_contents)
                .unwrap_or_default(),
        };
        Ok((std::mem::take(&mut output.shape), values))
    }

    async fn ready(&self) -> Result<(), DynamoError> {
        if self.client.model_ready(&self.name).await? {
            Ok(())
        } else {
            Err(cannot_connect(format!(
                "Triton model '{}' is not ready",
                self.name
            )))
        }
    }
}

fn resolve_tensor(
    candidates: &[&str],
    model: impl Fn() -> String,
    kind: &str,
) -> Result<String, DynamoError> {
    match candidates {
        [name] => Ok((*name).to_string()),
        _ => Err(invalid_argument(format!(
            "{} has {} {kind} tensor(s); expected exactly 1.",
            model(),
            candidates.len()
        ))),
    }
}

/// One FP32 row per prompt, stored contiguously.
pub(crate) struct Rows {
    values: Vec<f32>,
    count: usize,
}

impl Rows {
    /// Split `values` into rows by the model's batching contract rather than the tensor rank:
    /// an unbatched model with dims=[a, b] returns one row, not `a` rows.
    fn new(values: Vec<f32>, shape: &[i64], batched: bool) -> Result<Self, String> {
        if !batched {
            return Ok(Self { values, count: 1 });
        }
        let count = match shape {
            [count, _, ..] => usize::try_from(*count).ok(),
            _ => None,
        }
        .ok_or_else(|| {
            format!("declares batching but returned shape {shape:?}; expected a leading batch axis")
        })?;
        // `is_multiple_of(0)` holds only for zero values.
        if !values.len().is_multiple_of(count) {
            return Err(format!(
                "returned {} values, which do not split into {count} rows",
                values.len()
            ));
        }
        Ok(Self { values, count })
    }

    pub(crate) fn len(&self) -> usize {
        self.count
    }

    pub(crate) fn iter(&self) -> impl Iterator<Item = &[f32]> {
        let width = self.values.len().checked_div(self.count).unwrap_or(0);
        (0..self.count).map(move |row| &self.values[row * width..(row + 1) * width])
    }
}

/// Text form of a request's `input`; token-ID variants carry no text.
pub(crate) enum PromptInput {
    Single(String),
    Batch(Vec<String>),
    Tokens,
}

/// Validate a request's `input` and return its prompts.
pub(crate) fn text_prompts<T: TextTask>(input: PromptInput) -> Result<Vec<String>, DynamoError> {
    let label = T::LABEL;
    match input {
        PromptInput::Single(prompt) if prompt.is_empty() => Err(invalid_argument(format!(
            "{label} 'input' cannot be an empty string"
        ))),
        PromptInput::Single(prompt) => Ok(vec![prompt]),
        PromptInput::Batch(prompts) if prompts.is_empty() => Err(invalid_argument(format!(
            "{label} 'input' cannot be an empty list"
        ))),
        PromptInput::Batch(prompts) if prompts.iter().any(String::is_empty) => {
            Err(invalid_argument(format!(
                "{label} 'input' list must not contain empty strings"
            )))
        }
        PromptInput::Batch(prompts) => Ok(prompts),
        PromptInput::Tokens => Err(invalid_argument(format!(
            "the Triton {label} worker does not yet accept token-ID input (only text 'input' strings); \
             ask the client to send text or run the model behind a backend that owns tokenization"
        ))),
    }
}

/// Response model name: the request's, or the Triton model's when the request leaves it empty.
pub(crate) fn response_model(requested: String, model: &TextModel) -> String {
    if requested.is_empty() {
        model.name().to_string()
    } else {
        requested
    }
}

fn unknown(message: String) -> DynamoError {
    DynamoError::builder()
        .error_type(ErrorType::Backend(BackendError::Unknown))
        .message(message)
        .build()
}

/// KServe raw BYTES layout: each element is a little-endian u32 length followed by its bytes.
fn bytes_tensor<'a>(elements: impl Iterator<Item = &'a str>) -> Vec<u8> {
    let mut raw = Vec::new();
    for element in elements {
        raw.extend_from_slice(&(element.len() as u32).to_le_bytes());
        raw.extend_from_slice(element.as_bytes());
    }
    raw
}

fn parse_bytes_tensor(mut raw: &[u8]) -> Option<Vec<String>> {
    let mut elements = Vec::new();
    while !raw.is_empty() {
        let (length, rest) = raw.split_first_chunk::<4>()?;
        let length = u32::from_le_bytes(*length) as usize;
        let element = rest.get(..length)?;
        elements.push(String::from_utf8_lossy(element).into_owned());
        raw = &rest[length..];
    }
    Some(elements)
}

/// Serves one [`TextTask`] for one Triton model.
pub(crate) struct TextEngine<T> {
    task: Arc<T>,
    model: Arc<TextModel>,
}

impl<T: TextTask> TextEngine<T> {
    pub(crate) fn new(task: T, model: TextModel) -> Self {
        Self {
            task: Arc::new(task),
            model: Arc::new(model),
        }
    }
}

#[async_trait]
impl<T: TextTask> RawEngine for TextEngine<T> {
    async fn start(&self, _worker_id: u64) -> Result<EngineConfig, DynamoError> {
        self.model.ready().await?;
        Ok(EngineConfig {
            model: self.model.name.clone(),
            served_model_name: Some(self.model.name.clone()),
            ..Default::default()
        })
    }

    async fn generate(
        &self,
        request: Value,
        ctx: GenerateContext,
    ) -> Result<BoxStream<'static, Result<Value, DynamoError>>, DynamoError> {
        if request.get(HEALTH_CHECK_KEY).and_then(Value::as_bool) == Some(true) {
            self.model.ready().await?;
            let response = self.task.probe_response(&self.model.name);
            return Ok(Box::pin(futures::stream::once(async move { Ok(response) })));
        }

        let (request, prompts) = self.task.parse(&self.model, request)?;
        let controls = self.model.control_inputs::<T>(&request)?;
        let task = self.task.clone();
        let model = self.model.clone();
        let context_id = ctx.id().to_string();
        let context = ctx.inner_arc();
        Ok(Box::pin(async_stream::stream! {
            let response = async {
                let rows = model.infer_rows(&prompts, &controls).await?;
                task.respond(&model, request, &prompts, rows, &controls, &context_id).await
            };
            tokio::select! {
                _ = context.stopped() => return,
                _ = context.killed() => return,
                response = response => yield response,
            }
        }))
    }

    async fn cleanup(&self) -> Result<(), DynamoError> {
        Ok(())
    }

    async fn health_check_payload(&self) -> Result<Option<Value>, DynamoError> {
        // Probes are answered from Triton's readiness without running inference.
        Ok(Some(
            json!({"model": self.model.name, HEALTH_CHECK_KEY: true}),
        ))
    }
}

#[cfg(test)]
mod tests {
    use dynamo_backend_common::{BackendError, ErrorType, HEALTH_CHECK_KEY};
    use dynamo_llm::grpc::service::kserve::inference;

    use super::{
        Classify, Embeddings, PromptInput, Rows, TextModel, bytes_tensor, parse_bytes_tensor,
        text_prompts,
    };

    pub(super) fn tensor(
        name: &str,
        data_type: inference::DataType,
        dims: &[i64],
    ) -> (String, i32, Vec<i64>) {
        (name.to_string(), data_type as i32, dims.to_vec())
    }

    pub(super) fn config(
        max_batch_size: i32,
        inputs: &[(String, i32, Vec<i64>)],
        outputs: &[(String, i32, Vec<i64>)],
    ) -> inference::ModelConfig {
        inference::ModelConfig {
            name: "model".to_string(),
            max_batch_size,
            input: inputs
                .iter()
                .map(|(name, data_type, dims)| inference::ModelInput {
                    name: name.clone(),
                    data_type: *data_type,
                    dims: dims.clone(),
                    ..Default::default()
                })
                .collect(),
            output: outputs
                .iter()
                .map(|(name, data_type, dims)| inference::ModelOutput {
                    name: name.clone(),
                    data_type: *data_type,
                    dims: dims.clone(),
                    ..Default::default()
                })
                .collect(),
            ..Default::default()
        }
    }

    pub(super) fn resolve(config: &inference::ModelConfig) -> Result<TextModel, String> {
        TextModel::new::<Classify>("model", config, crate::client::TritonClient::for_tests())
            .map_err(|error| error.to_string())
    }

    #[test]
    fn resolves_the_only_string_input_and_fp32_output() {
        use inference::DataType::{TypeFp32, TypeInt32, TypeString};
        let mut config = config(
            8,
            &[
                tensor("TEXT", TypeString, &[1]),
                tensor("IDS", TypeInt32, &[-1]),
            ],
            &[
                tensor("probs", TypeFp32, &[3]),
                tensor("ids", TypeInt32, &[-1]),
            ],
        );
        // Extra inputs are allowed only when optional, since requests send only the STRING input.
        config.input[1].optional = true;
        let model = resolve(&config).unwrap();
        assert_eq!(
            (model.input.as_str(), model.output.as_str()),
            ("TEXT", "probs")
        );
        assert!(model.batched());
        assert!(!model.labelled());

        let mut labelled = config.clone();
        labelled.output[0].label_filename = "labels.txt".to_string();
        assert!(resolve(&labelled).unwrap().labelled());
    }

    #[test]
    fn rejects_ambiguous_or_unsupported_tensors() {
        use inference::DataType::{TypeFp32, TypeInt32, TypeString};
        let extra_required = config(
            0,
            &[
                tensor("TEXT", TypeString, &[1]),
                tensor("IDS", TypeInt32, &[-1]),
            ],
            &[tensor("out", TypeFp32, &[3])],
        );
        let error = resolve(&extra_required).err().unwrap();
        assert!(error.contains("[\"IDS\"]"), "{error}");
        assert!(error.contains("'TEXT'"), "{error}");
        assert!(error.contains("/v1/classify"), "{error}");
        assert!(error.contains("--classify"), "{error}");

        let two_inputs = config(
            0,
            &[
                tensor("A", TypeString, &[1]),
                tensor("B", TypeString, &[-1]),
            ],
            &[tensor("out", TypeFp32, &[3])],
        );
        let error = resolve(&two_inputs).err().unwrap();
        assert!(error.contains("2 TYPE_STRING input tensor(s)"), "{error}");

        let no_output = config(0, &[tensor("A", TypeString, &[1])], &[]);
        assert!(
            resolve(&no_output)
                .err()
                .unwrap()
                .contains("0 TYPE_FP32 output")
        );

        let wide = config(
            0,
            &[tensor("A", TypeString, &[2])],
            &[tensor("out", TypeFp32, &[3])],
        );
        let error = resolve(&wide).err().unwrap();
        assert!(error.contains("dims=[2]"), "{error}");
        assert!(error.contains("/v1/classify"), "{error}");
        assert!(error.contains("--classify"), "{error}");
    }

    #[test]
    fn checks_batch_against_max_batch_size() {
        use inference::DataType::{TypeFp32, TypeString};
        let prompts = |count: usize| vec!["text".to_string(); count];
        let unbatched = resolve(&config(
            0,
            &[tensor("A", TypeString, &[1])],
            &[tensor("o", TypeFp32, &[3])],
        ))
        .unwrap();
        assert!(unbatched.check_batch::<Classify>(&prompts(1)).is_ok());
        assert!(unbatched.check_batch::<Classify>(&prompts(2)).is_err());

        let batched = resolve(&config(
            2,
            &[tensor("A", TypeString, &[1])],
            &[tensor("o", TypeFp32, &[3])],
        ))
        .unwrap();
        assert!(batched.check_batch::<Embeddings>(&prompts(2)).is_ok());
        let error = batched
            .check_batch::<Embeddings>(&prompts(3))
            .unwrap_err()
            .to_string();
        assert!(error.contains("at most 2 prompts"), "{error}");
        assert!(error.contains("embedding"), "{error}");
    }

    #[test]
    fn builds_bytes_requests_shaped_by_batching() {
        use inference::DataType::{TypeFp32, TypeString};
        let batched = resolve(&config(
            4,
            &[tensor("TEXT", TypeString, &[1])],
            &[tensor("o", TypeFp32, &[3])],
        ))
        .unwrap();
        let prompts = ["ab".to_string(), "c".to_string()];
        let request = batched.request(&prompts, Default::default(), &Default::default());
        assert_eq!(request.inputs[0].datatype, "BYTES");
        assert_eq!(request.inputs[0].shape, [2, 1]);
        assert_eq!(
            request.raw_input_contents,
            [vec![2, 0, 0, 0, b'a', b'b', 1, 0, 0, 0, b'c']]
        );

        let unbatched = resolve(&config(
            0,
            &[tensor("TEXT", TypeString, &[-1])],
            &[tensor("o", TypeFp32, &[3])],
        ))
        .unwrap();
        assert_eq!(
            unbatched
                .request(&prompts[..1], Default::default(), &Default::default())
                .inputs[0]
                .shape,
            [1]
        );
    }

    #[test]
    fn splits_rows_by_batching_contract() {
        let values: Vec<f32> = (0..6).map(|value| value as f32).collect();
        let rows = Rows::new(values.clone(), &[2, 3], true).unwrap();
        let rows: Vec<_> = rows.iter().collect();
        assert_eq!(rows, [&[0.0, 1.0, 2.0][..], &[3.0, 4.0, 5.0][..]]);

        // An unbatched [2, 3] output is a single row.
        let rows = Rows::new(values.clone(), &[2, 3], false).unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows.iter().next().unwrap().len(), 6);

        assert!(Rows::new(values.clone(), &[6], true).is_err());
        assert!(Rows::new(values, &[4, 1], true).is_err());
        assert_eq!(Rows::new(Vec::new(), &[0, 3], true).unwrap().len(), 0);
    }

    #[test]
    fn validates_text_prompts() {
        let prompts = |input| text_prompts::<Classify>(input).map_err(|error| error.to_string());
        assert_eq!(prompts(PromptInput::Single("a".into())).unwrap(), ["a"]);
        assert_eq!(
            prompts(PromptInput::Batch(vec!["a".into(), "b".into()])).unwrap(),
            ["a", "b"]
        );
        assert!(
            prompts(PromptInput::Single(String::new()))
                .unwrap_err()
                .contains("empty string")
        );
        assert!(
            prompts(PromptInput::Batch(Vec::new()))
                .unwrap_err()
                .contains("empty list")
        );
        assert!(
            prompts(PromptInput::Batch(vec!["a".into(), String::new()]))
                .unwrap_err()
                .contains("must not contain empty strings")
        );
        assert!(
            prompts(PromptInput::Tokens)
                .unwrap_err()
                .contains("token-ID input")
        );
    }

    /// A classify model declaring the text input, a FP32 output and the `controls` inputs, all optional.
    fn controls_config(
        max_batch_size: i32,
        controls: &[(&str, inference::DataType)],
    ) -> inference::ModelConfig {
        use inference::DataType::{TypeFp32, TypeString};
        let mut inputs = vec![tensor("TEXT", TypeString, &[1])];
        inputs.extend(
            controls
                .iter()
                .map(|(name, data_type)| tensor(name, *data_type, &[1])),
        );
        let mut config = config(max_batch_size, &inputs, &[tensor("probs", TypeFp32, &[2])]);
        for input in &mut config.input[1..] {
            input.optional = true;
        }
        config
    }

    const ALL_CONTROLS: [(&str, inference::DataType); 8] = [
        ("truncate_prompt_tokens", inference::DataType::TypeInt64),
        ("truncation_side", inference::DataType::TypeString),
        ("add_special_tokens", inference::DataType::TypeBool),
        ("use_activation", inference::DataType::TypeBool),
        ("dimensions", inference::DataType::TypeInt64),
        ("cache_salt", inference::DataType::TypeString),
        ("mm_processor_kwargs", inference::DataType::TypeString),
        ("priority", inference::DataType::TypeInt64),
    ];

    #[test]
    fn resolves_control_inputs_at_startup() {
        use inference::DataType::{TypeFp16, TypeInt32, TypeInt64};
        let mut config = controls_config(8, &ALL_CONTROLS);
        for (name, data_type, dims) in [("ids", TypeInt32, vec![-1]), ("scale", TypeFp16, vec![1])]
        {
            config.input.push(inference::ModelInput {
                name: name.to_string(),
                data_type: data_type as i32,
                dims,
                optional: true,
                ..Default::default()
            });
        }
        // Beside optional STRING inputs, the text input is the required one.
        let model = resolve(&config).unwrap();
        assert_eq!(model.input, "TEXT");
        // Only `dims: [ 1 ]` inputs of a type a JSON value can fill take request fields.
        let names: Vec<_> = model
            .controls
            .iter()
            .map(|(name, _, _)| name.as_str())
            .collect();
        assert_eq!(names, ALL_CONTROLS.map(|(name, _)| name));

        // With every STRING input optional, none can be the text input.
        let mut no_text =
            controls_config(8, &[("truncation_side", inference::DataType::TypeString)]);
        no_text.input[0].optional = true;
        let error = resolve(&no_text).err().unwrap();
        assert!(error.contains("0 required TYPE_STRING input"), "{error}");

        let mut required = controls_config(8, &[("truncate_prompt_tokens", TypeInt64)]);
        required.input[1].optional = false;
        let error = resolve(&required).err().unwrap();
        assert!(error.contains("[\"truncate_prompt_tokens\"]"), "{error}");
    }

    /// The controls `request` sets for a model resolved for task `T`.
    fn controls<T: super::TextTask>(
        model: &TextModel,
        request: serde_json::Value,
    ) -> Result<super::ControlInputs, String> {
        let request: T::Request =
            serde_json::from_value(request).map_err(|error| error.to_string())?;
        model
            .control_inputs::<T>(&request)
            .map_err(|error| error.to_string())
    }

    /// Each control's wire type, shape and raw bytes, by input name.
    fn tensors(
        request: &inference::ModelInferRequest,
    ) -> std::collections::BTreeMap<&str, (&str, Vec<i64>, &[u8])> {
        request
            .inputs
            .iter()
            .zip(&request.raw_input_contents)
            .map(|(input, raw)| {
                (
                    input.name.as_str(),
                    (input.datatype.as_str(), input.shape.clone(), raw.as_slice()),
                )
            })
            .collect()
    }

    #[test]
    fn sends_each_set_control_as_a_typed_tensor_per_prompt() {
        let prompts = ["ab".to_string(), "c".to_string()];
        let batched = resolve(&controls_config(8, &ALL_CONTROLS)).unwrap();
        let inputs = controls::<Classify>(
            &batched,
            serde_json::json!({
                "model": "m", "input": ["ab", "c"], "user": "u", "truncate_prompt_tokens": -1,
                "truncation_side": "left", "add_special_tokens": true, "use_activation": false,
                "cache_salt": "salt", "mm_processor_kwargs": {"a": [1]}, "priority": 7,
            }),
        )
        .unwrap();
        let request = batched.request(&prompts, Default::default(), &inputs);
        let side = bytes_tensor(["left", "left"].into_iter());
        let salt = bytes_tensor(["salt", "salt"].into_iter());
        let kwargs = bytes_tensor([r#"{"a":[1]}"#, r#"{"a":[1]}"#].into_iter());
        let expected = [
            (
                "TEXT",
                (
                    "BYTES",
                    vec![2, 1],
                    bytes_tensor(prompts.iter().map(String::as_str)),
                ),
            ),
            ("add_special_tokens", ("BOOL", vec![2, 1], vec![1, 1])),
            ("cache_salt", ("BYTES", vec![2, 1], salt)),
            ("mm_processor_kwargs", ("BYTES", vec![2, 1], kwargs)),
            (
                "priority",
                ("INT64", vec![2, 1], [7_i64.to_le_bytes(); 2].concat()),
            ),
            (
                "truncate_prompt_tokens",
                ("INT64", vec![2, 1], [(-1_i64).to_le_bytes(); 2].concat()),
            ),
            ("truncation_side", ("BYTES", vec![2, 1], side)),
            ("use_activation", ("BOOL", vec![2, 1], vec![0, 0])),
        ];
        let expected: std::collections::BTreeMap<_, _> = expected
            .iter()
            .map(|(name, (wire, shape, raw))| (*name, (*wire, shape.clone(), raw.as_slice())))
            .collect();
        assert_eq!(tensors(&request), expected);

        let unbatched = resolve(&controls_config(0, &ALL_CONTROLS)).unwrap();
        let single = serde_json::json!({"model": "m", "input": "ab", "add_special_tokens": true});
        let inputs = controls::<Classify>(&unbatched, single).unwrap();
        let request = unbatched.request(&prompts[..1], Default::default(), &inputs);
        assert_eq!(
            tensors(&request)["add_special_tokens"],
            ("BOOL", vec![1], &[1_u8][..])
        );

        // `dimensions` is an embeddings field.
        let config = controls_config(8, &[("dimensions", inference::DataType::TypeInt64)]);
        let embeddings = TextModel::new::<Embeddings>(
            "model",
            &config,
            crate::client::TritonClient::for_tests(),
        )
        .unwrap();
        let inputs = controls::<Embeddings>(
            &embeddings,
            serde_json::json!({"model": "m", "input": "ab", "dimensions": 64}),
        )
        .unwrap();
        let request = embeddings.request(&prompts[..1], Default::default(), &inputs);
        assert_eq!(tensors(&request)["dimensions"].2, 64_i64.to_le_bytes());
    }

    #[test]
    fn writes_each_numeric_type_little_endian() {
        use inference::DataType::{TypeFp32, TypeFp64, TypeInt8, TypeInt32, TypeUint16};
        let element =
            |value: serde_json::Value, data_type| super::control_element(&value, data_type);
        assert_eq!(element(serde_json::json!(-5), TypeInt8), Some(vec![0xfb]));
        assert_eq!(
            element(serde_json::json!(-2), TypeInt32),
            Some((-2_i32).to_le_bytes().to_vec())
        );
        assert_eq!(
            element(serde_json::json!(513), TypeUint16),
            Some(vec![1, 2])
        );
        assert_eq!(
            element(serde_json::json!(1.5), TypeFp32),
            Some(1.5_f32.to_le_bytes().to_vec())
        );
        assert_eq!(
            element(serde_json::json!(2), TypeFp64),
            Some(2.0_f64.to_le_bytes().to_vec())
        );
        // A number too large for FP32 would become inf.
        assert_eq!(element(serde_json::json!(1e39), TypeFp32), None);
        assert_eq!(
            super::mismatch(&serde_json::json!(1e39), TypeFp32),
            "a number out of TYPE_FP32 range"
        );
    }

    #[test]
    fn refuses_a_control_whose_value_does_not_fit_its_input() {
        use inference::DataType::{TypeInt8, TypeInt64, TypeString, TypeUint8};
        let model = resolve(&controls_config(
            8,
            &[
                ("truncate_prompt_tokens", TypeInt8),
                ("add_special_tokens", TypeInt64),
                ("use_activation", TypeString),
                ("priority", TypeUint8),
            ],
        ))
        .unwrap();
        assert!(
            controls::<Classify>(
                &model,
                serde_json::json!({"model": "m", "input": "a", "truncate_prompt_tokens": 100})
            )
            .is_ok()
        );
        for (field, value, expected) in [
            (
                "truncate_prompt_tokens",
                serde_json::json!(200),
                "as TYPE_INT8, which cannot hold 'truncate_prompt_tokens' (an integer out of TYPE_INT8 range)",
            ),
            (
                "priority",
                serde_json::json!(-1),
                "as TYPE_UINT8, which cannot hold 'priority' (an integer out of TYPE_UINT8 range)",
            ),
            (
                "add_special_tokens",
                serde_json::json!(true),
                "as TYPE_INT64, which cannot hold 'add_special_tokens' (a boolean)",
            ),
            (
                "use_activation",
                serde_json::json!(false),
                "as TYPE_STRING, which cannot hold 'use_activation' (a boolean)",
            ),
        ] {
            let request = serde_json::json!({"model": "m", "input": "a", field: value});
            let error = controls::<Classify>(&model, request).err().unwrap();
            assert!(error.contains(expected), "{error}");
        }
        // A field the model declares no input for is refused even when it declares inputs for others.
        let request = serde_json::json!({"model": "m", "input": "a", "cache_salt": "s"});
        let error = controls::<Classify>(&model, request).err().unwrap();
        assert!(error.contains("does not accept 'cache_salt'"), "{error}");
    }

    #[test]
    fn a_field_left_at_its_default_or_unknown_sets_no_control() {
        let config = controls_config(8, &[]);
        let classify = resolve(&config).unwrap();
        let embeddings = TextModel::new::<Embeddings>(
            "model",
            &config,
            crate::client::TritonClient::for_tests(),
        )
        .unwrap();
        // `priority` is always on the wire; 0 is its default.
        for request in [
            serde_json::json!({"model": "m", "input": "a"}),
            serde_json::json!({"model": "m", "input": "a", "priority": 0}),
            // A field this version's request type does not know, as from a newer frontend.
            serde_json::json!({"model": "m", "input": "a", "added_later": 1}),
        ] {
            assert!(
                controls::<Classify>(&classify, request.clone())
                    .unwrap()
                    .0
                    .is_empty(),
                "{request}"
            );
        }
        assert!(
            controls::<Embeddings>(&embeddings, serde_json::json!({"model": "m", "input": "a"}))
                .unwrap()
                .0
                .is_empty()
        );
    }

    #[test]
    fn round_trips_bytes_tensors() {
        let raw = bytes_tensor(["0.9:1:dog", "", "0.1:0"].into_iter());
        assert_eq!(
            parse_bytes_tensor(&raw).unwrap(),
            ["0.9:1:dog", "", "0.1:0"]
        );
        assert!(parse_bytes_tensor(&raw[..raw.len() - 1]).is_none());
        assert!(parse_bytes_tensor(&[1, 0, 0]).is_none());
    }

    fn fp32(values: &[f32]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect()
    }

    async fn generate<T: super::TextTask>(
        engine: &super::TextEngine<T>,
        request: serde_json::Value,
    ) -> serde_json::Value {
        use dynamo_backend_common::RawEngine;
        use futures::StreamExt;
        let context = dynamo_backend_common::GenerateContext::new(
            dynamo_backend_common::testing::mock_context(),
            None,
        );
        let mut stream = engine.generate(request, context).await.unwrap();
        let response = stream.next().await.unwrap().unwrap();
        assert!(stream.next().await.is_none());
        response
    }

    #[tokio::test]
    async fn serves_labelled_classification_through_triton() {
        use crate::http::tests::{Reply, infer_reply, serve, transport};
        use inference::DataType::{TypeFp32, TypeString};

        let (endpoint, server) = serve(vec![
            Reply::json("200 OK", serde_json::json!({})),
            infer_reply(
                "probs",
                "FP32",
                &[2, 3],
                fp32(&[0.1, 0.7, 0.2, 0.6, 0.3, 0.1]),
            ),
            infer_reply(
                "probs",
                "BYTES",
                &[1, 3],
                bytes_tensor(["0.7:1:positive", "0.2:2:neutral", "0.1:0:negative"].into_iter()),
            ),
            infer_reply("probs", "FP32", &[1, 3], fp32(&[0.2, 0.2, 0.6])),
            Reply::json("200 OK", serde_json::json!({})),
        ])
        .await;
        let endpoint =
            dynamo_backend_common::transport::HttpEndpoint::parse(&endpoint, "test").unwrap();
        let client = crate::client::TritonClient::from_http(
            crate::http::HttpClient::connect(&endpoint, transport())
                .await
                .unwrap(),
        );
        let mut model_config = config(
            8,
            &[tensor("TEXT", TypeString, &[1])],
            &[tensor("probs", TypeFp32, &[3])],
        );
        model_config.output[0].label_filename = "labels.txt".to_string();
        let model = TextModel::new::<Classify>("model", &model_config, client).unwrap();
        let engine = super::TextEngine::new(Classify::default(), model);

        let response = generate(
            &engine,
            serde_json::json!({"model": "model", "input": ["good", "fine"]}),
        )
        .await;
        assert_eq!(response["data"][0]["label"], "positive");
        assert_eq!(response["data"][1]["label"], "negative");
        assert_eq!(response["data"][0]["probs"].as_array().unwrap().len(), 3);

        // Labels are cached, so the next request runs one inference.
        let response = generate(
            &engine,
            serde_json::json!({"model": "model", "input": "ok"}),
        )
        .await;
        assert_eq!(response["data"][0]["label"], "neutral");

        let probe = generate(
            &engine,
            serde_json::json!({"model": "model", dynamo_backend_common::HEALTH_CHECK_KEY: true}),
        )
        .await;
        assert_eq!(probe["data"], serde_json::json!([]));

        let requests = server.await.unwrap();
        let lines: Vec<_> = requests.iter().map(|(line, _)| line.as_str()).collect();
        assert_eq!(
            lines,
            [
                "GET /triton/v2/health/ready HTTP/1.1",
                "POST /triton/v2/models/model/infer HTTP/1.1",
                "POST /triton/v2/models/model/infer HTTP/1.1",
                "POST /triton/v2/models/model/infer HTTP/1.1",
                "GET /triton/v2/models/model/ready HTTP/1.1",
            ]
        );
        // The label request asks for every class of the first prompt.
        let header = String::from_utf8_lossy(&requests[2].1);
        assert!(header.contains(r#""classification":3"#), "{header}");
        assert!(header.contains(r#""shape":[1,1]"#), "{header}");
    }

    #[tokio::test]
    async fn sends_controls_on_the_score_and_label_requests() {
        use crate::http::tests::{Reply, infer_reply, serve, transport};

        let (endpoint, server) = serve(vec![
            Reply::json("200 OK", serde_json::json!({})),
            infer_reply("probs", "FP32", &[1, 2], fp32(&[0.9, 0.1])),
            infer_reply(
                "probs",
                "BYTES",
                &[1, 2],
                bytes_tensor(["0.9:0:positive", "0.1:1:negative"].into_iter()),
            ),
        ])
        .await;
        let endpoint =
            dynamo_backend_common::transport::HttpEndpoint::parse(&endpoint, "test").unwrap();
        let client = crate::client::TritonClient::from_http(
            crate::http::HttpClient::connect(&endpoint, transport())
                .await
                .unwrap(),
        );
        let mut model_config = controls_config(8, &ALL_CONTROLS);
        model_config.output[0].label_filename = "labels.txt".to_string();
        let model = TextModel::new::<Classify>("model", &model_config, client).unwrap();
        let engine = super::TextEngine::new(Classify::default(), model);

        let response = generate(
            &engine,
            serde_json::json!({
                "model": "model", "input": "good", "user": "u", "truncate_prompt_tokens": 128,
                "truncation_side": "right", "add_special_tokens": false, "use_activation": false,
            }),
        )
        .await;
        assert_eq!(response["data"][0]["label"], "positive");

        let requests = server.await.unwrap();
        assert_eq!(requests.len(), 3);
        for (_, body) in &requests[1..3] {
            let header: serde_json::Value = serde_json::Deserializer::from_slice(body)
                .into_iter()
                .next()
                .unwrap()
                .unwrap();
            let inputs: Vec<_> = header["inputs"]
                .as_array()
                .unwrap()
                .iter()
                .map(|input| {
                    format!(
                        "{}:{}",
                        input["name"].as_str().unwrap(),
                        input["datatype"].as_str().unwrap()
                    )
                })
                .collect();
            let mut inputs = inputs;
            inputs.sort();
            assert_eq!(
                inputs,
                [
                    "TEXT:BYTES",
                    "add_special_tokens:BOOL",
                    "truncate_prompt_tokens:INT64",
                    "truncation_side:BYTES",
                    "use_activation:BOOL",
                ]
            );
        }
    }

    async fn assert_refuses_control<T: super::TextTask>(
        engine: &super::TextEngine<T>,
        field: &str,
        value: serde_json::Value,
    ) {
        let request = serde_json::json!({"model": "model", "input": "a", field: value});
        let context = dynamo_backend_common::GenerateContext::new(
            dynamo_backend_common::testing::mock_context(),
            None,
        );
        let error = match dynamo_backend_common::RawEngine::generate(engine, request, context).await
        {
            Ok(_) => panic!("accepted undeclared '{field}'"),
            Err(error) => error,
        };
        assert_eq!(
            error.error_type(),
            ErrorType::Backend(BackendError::InvalidArgument)
        );
        assert!(
            error
                .to_string()
                .contains(&format!("does not accept '{field}'")),
            "{error}"
        );
    }

    #[tokio::test]
    async fn refuses_an_undeclared_control_before_inference() {
        let config = controls_config(8, &[]);
        let client = crate::client::TritonClient::for_tests;
        let classify = super::TextEngine::new(
            Classify::default(),
            TextModel::new::<Classify>("model", &config, client()).unwrap(),
        );
        assert_refuses_control(&classify, "truncate_prompt_tokens", serde_json::json!(5)).await;
        assert_refuses_control(&classify, "priority", serde_json::json!(1)).await;
        let embeddings = super::TextEngine::new(
            Embeddings,
            TextModel::new::<Embeddings>("model", &config, client()).unwrap(),
        );
        assert_refuses_control(&embeddings, "dimensions", serde_json::json!(8)).await;

        // A request the task refuses gets that error, not a control error for one of its other fields.
        let pooling = serde_json::json!({"model": "model", "input": "a", "encoding_format": "float", "priority": 1});
        let context = dynamo_backend_common::GenerateContext::new(
            dynamo_backend_common::testing::mock_context(),
            None,
        );
        let error =
            match dynamo_backend_common::RawEngine::generate(&classify, pooling, context).await {
                Ok(_) => panic!("accepted a pooling request"),
                Err(error) => error.to_string(),
            };
        assert!(error.contains("/v1/pooling"), "{error}");
    }

    #[tokio::test]
    async fn serves_embeddings_through_triton() {
        use crate::http::tests::{Reply, infer_reply, serve, transport};
        use inference::DataType::{TypeFp32, TypeString};

        let (endpoint, server) = serve(vec![
            Reply::json("200 OK", serde_json::json!({})),
            infer_reply("embedding", "FP32", &[2], fp32(&[0.5, -1.0])),
            infer_reply("embedding", "FP32", &[4], fp32(&[0.5, -1.0, 0.0, 1.0])),
        ])
        .await;
        let endpoint =
            dynamo_backend_common::transport::HttpEndpoint::parse(&endpoint, "test").unwrap();
        let client = crate::client::TritonClient::from_http(
            crate::http::HttpClient::connect(&endpoint, transport())
                .await
                .unwrap(),
        );
        // Unbatched: input shape [1], and the whole output is one row.
        let model = TextModel::new::<Embeddings>(
            "model",
            &config(
                0,
                &[tensor("TEXT", TypeString, &[-1])],
                &[tensor("embedding", TypeFp32, &[-1])],
            ),
            client,
        )
        .unwrap();
        let engine = super::TextEngine::new(Embeddings, model);
        let response = generate(
            &engine,
            serde_json::json!({"model": "model", "input": "hello"}),
        )
        .await;
        assert_eq!(response["data"][0]["embedding"], "AAAAPwAAgL8=");

        let response = generate(
            &engine,
            serde_json::json!({"model": "model", "input": "world"}),
        )
        .await;
        assert_eq!(response["data"].as_array().unwrap().len(), 1);

        let requests = server.await.unwrap();
        let header = String::from_utf8_lossy(&requests[1].1);
        assert!(header.contains(r#""shape":[1]"#), "{header}");
        assert!(header.contains(r#""name":"embedding""#), "{header}");
    }

    fn probs_model(client: crate::client::TritonClient) -> TextModel {
        use inference::DataType::{TypeFp32, TypeString};
        TextModel::new::<Classify>(
            "model",
            &config(
                4,
                &[tensor("TEXT", TypeString, &[1])],
                &[tensor("probs", TypeFp32, &[3])],
            ),
            client,
        )
        .unwrap()
    }

    fn response(
        datatype: &str,
        shape: &[i64],
        contents: Option<inference::InferTensorContents>,
        raw: Option<Vec<u8>>,
    ) -> inference::ModelInferResponse {
        inference::ModelInferResponse {
            outputs: vec![
                inference::model_infer_response::InferOutputTensor {
                    name: "other".to_string(),
                    datatype: "FP32".to_string(),
                    ..Default::default()
                },
                inference::model_infer_response::InferOutputTensor {
                    name: "probs".to_string(),
                    datatype: datatype.to_string(),
                    shape: shape.to_vec(),
                    contents,
                    ..Default::default()
                },
            ],
            raw_output_contents: raw.map(|raw| vec![Vec::new(), raw]).unwrap_or_default(),
            ..Default::default()
        }
    }

    #[test]
    fn reads_fp32_outputs_by_name() {
        let model = probs_model(crate::client::TritonClient::for_tests());

        let (shape, values) = model
            .fp32_output(response("FP32", &[1, 2], None, Some(fp32(&[1.0, 2.0]))))
            .unwrap();
        assert_eq!((shape, values), (vec![1, 2], vec![1.0, 2.0]));

        // Without raw buffers, as gRPC can return them, the typed contents are read.
        let contents = inference::InferTensorContents {
            fp32_contents: vec![3.0, 4.0],
            ..Default::default()
        };
        let (_, values) = model
            .fp32_output(response("FP32", &[1, 2], Some(contents), None))
            .unwrap();
        assert_eq!(values, [3.0, 4.0]);

        let mut missing = response("FP32", &[1], None, None);
        missing.outputs.pop();
        for (response, expected) in [
            (missing, "returned no output 'probs'"),
            (
                response("INT32", &[1], None, Some(vec![0; 4])),
                "has datatype INT32; expected FP32",
            ),
            (
                response("FP32", &[1], None, Some(vec![0; 5])),
                "5 raw bytes, which is not a whole number of FP32 values",
            ),
        ] {
            let error = model.fp32_output(response).unwrap_err();
            assert_eq!(
                error.error_type(),
                ErrorType::Backend(BackendError::Unknown)
            );
            assert!(error.to_string().contains(expected), "{error}");
        }
    }

    #[test]
    fn reads_classifications_from_raw_or_typed_contents() {
        let model = probs_model(crate::client::TritonClient::for_tests());
        let raw = bytes_tensor(["0.7:1:dog"].into_iter());
        assert_eq!(
            model
                .classes(&response("BYTES", &[1, 1], None, Some(raw)))
                .unwrap(),
            ["0.7:1:dog"]
        );

        let contents = inference::InferTensorContents {
            bytes_contents: vec![b"0.6:0:cat".to_vec()],
            ..Default::default()
        };
        assert_eq!(
            model
                .classes(&response("BYTES", &[1, 1], Some(contents), None))
                .unwrap(),
            ["0.6:0:cat"]
        );
        assert!(
            model
                .classes(&response("BYTES", &[1, 0], None, Some(Vec::new())))
                .unwrap()
                .is_empty()
        );

        let error = model
            .classes(&response(
                "BYTES",
                &[1, 1],
                None,
                Some(vec![9, 0, 0, 0, b'x']),
            ))
            .unwrap_err()
            .to_string();
        assert!(error.contains("malformed classification"), "{error}");
    }

    #[tokio::test]
    async fn infer_rows_requires_one_row_per_prompt() {
        use crate::http::tests::{Reply, infer_reply, triton};
        let (client, server) = triton(vec![
            infer_reply("probs", "FP32", &[1, 3], fp32(&[0.1, 0.2, 0.7])),
            infer_reply("probs", "FP32", &[6], fp32(&[0.0; 6])),
            Reply::json(
                "503 Service Unavailable",
                serde_json::json!({"error": "overloaded"}),
            ),
        ])
        .await;
        let model = probs_model(client);
        let prompts = ["a".to_string(), "b".to_string()];

        for expected in [
            "returned 1 row(s) for 2 input(s)",
            "declares batching but returned shape [6]; expected a leading batch axis",
        ] {
            let error = match model.infer_rows(&prompts, &Default::default()).await {
                Ok(_) => panic!("accepted a malformed output"),
                Err(error) => error,
            };
            assert_eq!(
                error.error_type(),
                ErrorType::Backend(BackendError::Unknown)
            );
            assert!(error.to_string().contains(expected), "{error}");
        }

        // A Triton failure keeps its mapped error type.
        let error = match model.infer_rows(&prompts, &Default::default()).await {
            Ok(_) => panic!("Triton failure ignored"),
            Err(error) => error,
        };
        assert_eq!(
            error.error_type(),
            ErrorType::Backend(BackendError::CannotConnect)
        );
        server.await.unwrap();
    }

    #[tokio::test]
    async fn start_and_health_probe_require_a_ready_model() {
        use crate::http::tests::{Reply, triton};
        use dynamo_backend_common::RawEngine;
        let not_ready = || Reply::json("400 Bad Request", serde_json::json!({"error": "loading"}));
        let (client, server) = triton(vec![not_ready(), not_ready()]).await;
        let engine = super::TextEngine::new(Classify::default(), probs_model(client));

        let error = engine.start(0).await.unwrap_err().to_string();
        assert!(
            error.contains("Triton model 'model' is not ready"),
            "{error}"
        );

        let context = dynamo_backend_common::GenerateContext::new(
            dynamo_backend_common::testing::mock_context(),
            None,
        );
        let probe = serde_json::json!({"model": "model", HEALTH_CHECK_KEY: true});
        let error = match engine.generate(probe, context).await {
            Ok(_) => panic!("health probe passed for a model that is not ready"),
            Err(error) => error,
        };
        assert_eq!(
            error.error_type(),
            ErrorType::Backend(BackendError::CannotConnect)
        );
        server.await.unwrap();
    }
}
