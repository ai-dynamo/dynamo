// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use dynamo_runtime::{
    engine::AsyncEngineContext,
    pipeline::{AsyncEngineContextProvider, Context},
    protocols::annotated::AnnotationsProvider,
};
use futures::{Stream, StreamExt, stream};
use half::{bf16, f16};
use std::str::FromStr;
use std::sync::Arc;

use crate::grpc::service::dispatch_error_status;
// Re-exported so the old per-module path keeps resolving for outside users.
pub use crate::grpc::service::grpc_monitor_for_disconnects;
use crate::http::service::metadata::extract_metadata_from_grpc;
use dynamo_discovery::types::Annotated;

use super::kserve;

use validator::Validate;

// [gluo NOTE] These are common utilities that should be shared between frontends
use crate::http::service::metrics::process_response_and_observe_metrics;
use dynamo_http_server::disconnect::{ConnectionHandle, create_connection_monitor};
use dynamo_metrics::request::{CancellationLabels, Endpoint, ErrorType, InflightGuard};

use dynamo_frontend_protocols::tensor;
use dynamo_frontend_protocols::tensor::{
    NvCreateTensorRequest, NvCreateTensorResponse, RequestedOutput,
    TENSOR_MODEL_VERSION_METADATA_KEY, Tensor,
};
use dynamo_model_card::tensor_model::{self, TensorMetadata};

use crate::grpc::service::kserve::inference;
use crate::grpc::service::kserve::inference::DataType;

use tonic::{Status, metadata::MetadataMap};

/// Dynamo Annotation for the request ID
pub const ANNOTATION_REQUEST_ID: &str = "request_id";

use inference::infer_parameter::ParameterChoice;

// Extend the NvCreateTensorResponse to include options to control
// the conversion to ModelInferResponse / ModelStreamInferResponse
pub struct ExtendedNvCreateTensorResponse {
    pub response: NvCreateTensorResponse,
    pub set_raw_output_contents: bool,
}

/// Tensor Request Handler
///
/// This method will handle the incoming request for model type tensor. The endpoint is a "source"
/// for an `OpenAICompletionsStreamingEngine` and will return a stream of
/// responses which will be forward to the client.
///
/// Note: For all requests, streaming or non-streaming, we always call the engine with streaming enabled. For
/// non-streaming requests, we will fold the stream into a single response as part of this handler.
pub async fn tensor_response_stream(
    state: Arc<kserve::State>,
    request: NvCreateTensorRequest,
    streaming: bool,
    metadata: &MetadataMap,
) -> Result<impl Stream<Item = Annotated<NvCreateTensorResponse>>, Status> {
    let (stream, ctx, inflight_guard, stream_handle) =
        tensor_response_parts(state, request, streaming, metadata, None).await?;
    Ok(grpc_monitor_for_disconnects(
        stream,
        ctx,
        inflight_guard,
        stream_handle,
    ))
}

pub(super) async fn tensor_unary_response(
    state: Arc<kserve::State>,
    request: NvCreateTensorRequest,
    set_raw_output_contents: bool,
    metadata: &MetadataMap,
    model_version: String,
) -> Result<inference::ModelInferResponse, Status> {
    let explicit_version = !model_version.is_empty();
    let (stream, ctx, mut inflight_guard, stream_handle) =
        tensor_response_parts(state, request, false, metadata, Some(model_version)).await?;
    // Keep the guard alive until version validation and KServe conversion finish.
    let tensor_response = NvCreateTensorResponse::from_annotated_stream(
        grpc_monitor_for_disconnects(stream, ctx, &mut inflight_guard, stream_handle),
    )
    .await
    .map_err(|e| {
        tracing::error!(error = ?e, "Failed to fold completions stream");
        dispatch_error_status(e.as_ref(), "Failed to fold completions stream")
    });
    let response = match tensor_response {
        Ok(response)
            if explicit_version && response.model_version.as_deref().is_none_or(str::is_empty) =>
        {
            Err(Status::unimplemented(
                "The selected tensor worker did not report support for model_version",
            ))
        }
        Ok(response) => inference::ModelInferResponse::try_from(ExtendedNvCreateTensorResponse {
            response,
            set_raw_output_contents,
        })
        .map_err(|e| Status::internal(format!("Failed to parse response: {}", e))),
        Err(status) => Err(status),
    };
    if let Err(status) = &response {
        inflight_guard.mark_error(match status.code() {
            tonic::Code::InvalidArgument => ErrorType::Validation,
            tonic::Code::Unimplemented => ErrorType::NotImplemented,
            _ => ErrorType::Internal,
        });
    }
    response
}

async fn tensor_response_parts(
    state: Arc<kserve::State>,
    request: NvCreateTensorRequest,
    streaming: bool,
    metadata: &MetadataMap,
    model_version: Option<String>,
) -> Result<
    (
        impl Stream<Item = Annotated<NvCreateTensorResponse>>,
        Arc<dyn AsyncEngineContext>,
        InflightGuard,
        ConnectionHandle,
    ),
    Status,
> {
    // Client ids remain in the payload; only a server-minted id may key in-flight state.
    let request_id = uuid::Uuid::new_v4().to_string();
    let model_name = request.model.clone();
    let cancellation_labels = CancellationLabels {
        model: model_name.clone(),
        endpoint: Endpoint::Tensor.to_string(),
        request_type: if streaming { "stream" } else { "unary" }.to_string(),
    };
    let mut metadata = extract_metadata_from_grpc(metadata)
        .map_err(|err| Status::invalid_argument(err.to_string()))?;
    if let Some(version) = model_version {
        metadata.insert(TENSOR_MODEL_VERSION_METADATA_KEY.to_string(), version);
    }
    let request = Context::with_id_and_metadata(request, request_id.clone(), metadata);
    let context = request.context();

    // [gluo TODO] revisit metrics to properly expose it
    // create the connection handles
    let (mut connection_handle, stream_handle) = create_connection_monitor(
        context.clone(),
        Some(state.metrics_clone()),
        cancellation_labels,
    )
    .await;

    // todo - make the protocols be optional for model name
    // todo - when optional, if none, apply a default
    let model = &request.model;

    // todo - error handling should be more robust
    let engine = state
        .manager()
        .get_tensor_engine(model)
        .map_err(|e| match e {
            dynamo_discovery::ModelManagerError::ModelUnavailable(_) => {
                Status::unavailable("model temporarily unavailable")
            }
            _ => Status::not_found("model not found"),
        })?;

    let http_queue_guard = state.metrics_clone().create_http_queue_guard(model);

    let inflight_guard = state.metrics_clone().create_inflight_guard(
        model,
        Endpoint::Tensor,
        streaming,
        &request_id,
    );

    let mut response_collector = inflight_guard.response_collector();

    // prepare to process any annotations
    let annotations = request.annotations();

    // issue the generate call on the engine
    let stream = engine.generate(request).await.map_err(|e| {
        // Deadline is checked before overload so a chain carrying both markers
        // keeps the deadline outcome. RESOURCE_EXHAUSTED mirrors the HTTP
        // surfaces' 429: the deadline elapsed waiting for capacity, so it is
        // backpressure rather than a gateway timeout. No rejection accounting.
        if dynamo_error::request_deadline_exceeded(e.as_ref()) {
            return Status::resource_exhausted(dynamo_error::REQUEST_DEADLINE_EXCEEDED_MESSAGE);
        }
        if dynamo_error::request_was_rejected(e.as_ref()) {
            state
                .metrics_clone()
                .inc_rejection(&model_name, dynamo_metrics::request::Endpoint::Tensor);
            return Status::resource_exhausted(e.to_string());
        }
        dispatch_error_status(e.as_ref(), "Failed to generate tensor response stream")
    })?;

    // capture the context to cancel the stream if the client disconnects
    let ctx = stream.context();

    // prepare any requested annotations
    let annotations = annotations.map_or(Vec::new(), |annotations| {
        annotations
            .iter()
            .filter_map(|annotation| {
                if annotation == ANNOTATION_REQUEST_ID {
                    Annotated::<NvCreateTensorResponse>::from_annotation(
                        ANNOTATION_REQUEST_ID,
                        &request_id,
                    )
                    .ok()
                } else {
                    None
                }
            })
            .collect::<Vec<_>>()
    });

    // apply any annotations to the front of the stream
    let stream = stream::iter(annotations).chain(stream);

    // Tap on the stream to collect response metrics and handle http_queue_guard
    let mut http_queue_guard = Some(http_queue_guard);
    let stream = stream.inspect(move |response| {
        // Calls observe_response() on each token - drops http_queue_guard on first token
        process_response_and_observe_metrics(
            response,
            &mut response_collector,
            &mut http_queue_guard,
        );
    });

    // if we got here, then we will return a response and the potentially long running task has completed successfully
    // without need to be cancelled.
    connection_handle.disarm();

    Ok((stream, ctx, inflight_guard, stream_handle))
}

/// Convert KServe InferParameter to Dynamo ParameterValue
#[allow(clippy::result_large_err)]
pub fn kserve_param_to_dynamo(
    key: &str,
    param: &inference::InferParameter,
) -> Result<tensor_model::ParameterValue, Status> {
    param
        .parameter_choice
        .as_ref()
        .ok_or_else(|| Status::invalid_argument(format!("Parameter '{}' has no value", key)))
        .map(|choice| match choice {
            ParameterChoice::BoolParam(v) => tensor_model::ParameterValue::Bool(*v),
            ParameterChoice::Int64Param(v) => tensor_model::ParameterValue::Int64(*v),
            ParameterChoice::StringParam(v) => tensor_model::ParameterValue::String(v.clone()),
            ParameterChoice::DoubleParam(v) => tensor_model::ParameterValue::Double(*v),
            ParameterChoice::Uint64Param(v) => tensor_model::ParameterValue::Uint64(*v),
        })
}

/// Convert Dynamo ParameterValue to KServe InferParameter
pub fn dynamo_param_to_kserve(param: &tensor_model::ParameterValue) -> inference::InferParameter {
    let parameter_choice = match param {
        tensor_model::ParameterValue::Bool(v) => ParameterChoice::BoolParam(*v),
        tensor_model::ParameterValue::Int64(v) => ParameterChoice::Int64Param(*v),
        tensor_model::ParameterValue::String(v) => ParameterChoice::StringParam(v.clone()),
        tensor_model::ParameterValue::Double(v) => ParameterChoice::DoubleParam(*v),
        tensor_model::ParameterValue::Uint64(v) => ParameterChoice::Uint64Param(*v),
    };

    inference::InferParameter {
        parameter_choice: Some(parameter_choice),
    }
}

/// Convert KServe parameter map to Dynamo Parameters
#[allow(clippy::result_large_err)]
fn convert_kserve_to_dynamo_params(
    kserve_params: &std::collections::HashMap<String, inference::InferParameter>,
) -> Result<tensor_model::Parameters, Status> {
    kserve_params
        .iter()
        .map(|(k, v)| kserve_param_to_dynamo(k, v).map(|param_value| (k.clone(), param_value)))
        .collect()
}

/// Convert Dynamo Parameters to KServe parameter map
fn convert_dynamo_to_kserve_params(
    dynamo_params: &tensor_model::Parameters,
) -> std::collections::HashMap<String, inference::InferParameter> {
    dynamo_params
        .iter()
        .map(|(k, v)| (k.clone(), dynamo_param_to_kserve(v)))
        .collect()
}

impl TryFrom<inference::ModelInferRequest> for NvCreateTensorRequest {
    type Error = Status;

    fn try_from(request: inference::ModelInferRequest) -> Result<Self, Self::Error> {
        // Protocol requires if `raw_input_contents` is used to hold input data,
        // it must be used for all inputs.
        if !request.raw_input_contents.is_empty()
            && request.inputs.len() != request.raw_input_contents.len()
        {
            return Err(Status::invalid_argument(
                "`raw_input_contents` must be used for all inputs",
            ));
        }

        // Extract request-level parameters
        let parameters = convert_kserve_to_dynamo_params(&request.parameters)?;

        let mut tensor_request = NvCreateTensorRequest {
            id: if !request.id.is_empty() {
                Some(request.id.clone())
            } else {
                None
            },
            model: request.model_name.clone(),
            tensors: Vec::new(),
            outputs: Vec::with_capacity(request.outputs.len()),
            parameters,
            nvext: None,
        };

        // Requested outputs select which model outputs come back and how; their
        // parameters (e.g. `classification`) are interpreted by the worker.
        for output in &request.outputs {
            tensor_request.outputs.push(RequestedOutput {
                name: output.name.clone(),
                parameters: convert_kserve_to_dynamo_params(&output.parameters)?,
            });
        }

        // iterate through inputs
        for (idx, input) in request.inputs.into_iter().enumerate() {
            // Extract per-tensor parameters
            let tensor_parameters = convert_kserve_to_dynamo_params(&input.parameters)?;

            let mut tensor = Tensor {
                metadata: TensorMetadata {
                    name: input.name.clone(),
                    data_type: tensor_model::DataType::from_str(&input.datatype)
                        .map_err(|err| Status::invalid_argument(err.to_string()))?,
                    shape: input.shape.clone(),
                    parameters: tensor_parameters,
                },
                // Placeholder, will be filled below
                data: tensor::FlattenTensor::Bool(Vec::new()),
            };
            match &input.contents {
                // If contents is provided in InferInputTensor
                Some(contents) => {
                    tensor.set_data_from_tensor_contents(contents)?;
                }
                // If not in InferInputTensor, contents is provided in raw_input_contents
                None => {
                    tensor.set_data_from_raw_contents(&request.raw_input_contents[idx])?;
                }
            }
            tensor_request.tensors.push(tensor);
        }
        if let Err(validation_error) = tensor_request.validate() {
            return Err(Status::invalid_argument(validation_error.to_string()));
        }
        Ok(tensor_request)
    }
}

/// Fills a tensor from KServe request contents. An extension trait because the tensor
/// type belongs to the protocols while these conversions are the gRPC service's.
trait KserveTensorExt {
    #[allow(clippy::result_large_err)]
    fn set_data_from_tensor_contents(
        &mut self,
        contents: &inference::InferTensorContents,
    ) -> Result<(), Status>;

    #[allow(clippy::result_large_err)]
    fn set_data_from_raw_contents(&mut self, raw_input: &[u8]) -> Result<(), Status>;

    #[allow(clippy::result_large_err)]
    fn raw_input_to_bytes_tensor(
        &self,
        element_count: usize,
        raw_input: &[u8],
    ) -> Result<tensor::FlattenTensor, Status>;

    #[allow(clippy::result_large_err)]
    fn raw_input_to_typed_tensor(&self, raw_input: &[u8]) -> Result<tensor::FlattenTensor, Status>;
}

impl KserveTensorExt for tensor::Tensor {
    #[allow(clippy::result_large_err)]
    fn set_data_from_tensor_contents(
        &mut self,
        contents: &inference::InferTensorContents,
    ) -> Result<(), Status> {
        self.data = match self.metadata.data_type {
            tensor_model::DataType::Bool => {
                tensor::FlattenTensor::Bool(contents.bool_contents.clone())
            }
            tensor_model::DataType::Uint8 => tensor::FlattenTensor::Uint8(
                contents.uint_contents.iter().map(|&x| x as u8).collect(),
            ),
            tensor_model::DataType::Uint16 => tensor::FlattenTensor::Uint16(
                contents.uint_contents.iter().map(|&x| x as u16).collect(),
            ),
            tensor_model::DataType::Uint32 => {
                tensor::FlattenTensor::Uint32(contents.uint_contents.clone())
            }
            tensor_model::DataType::Uint64 => {
                tensor::FlattenTensor::Uint64(contents.uint64_contents.clone())
            }
            tensor_model::DataType::Int8 => tensor::FlattenTensor::Int8(
                contents.int_contents.iter().map(|&x| x as i8).collect(),
            ),
            tensor_model::DataType::Int16 => tensor::FlattenTensor::Int16(
                contents.int_contents.iter().map(|&x| x as i16).collect(),
            ),
            tensor_model::DataType::Int32 => {
                tensor::FlattenTensor::Int32(contents.int_contents.clone())
            }
            tensor_model::DataType::Int64 => {
                tensor::FlattenTensor::Int64(contents.int64_contents.clone())
            }

            tensor_model::DataType::Float32 => {
                tensor::FlattenTensor::Float32(contents.fp32_contents.clone())
            }

            tensor_model::DataType::Float64 => {
                tensor::FlattenTensor::Float64(contents.fp64_contents.clone())
            }

            tensor_model::DataType::Bytes => {
                tensor::FlattenTensor::Bytes(contents.bytes_contents.clone())
            }
            tensor_model::DataType::Float16 | tensor_model::DataType::BFloat16 => {
                return Err(Status::invalid_argument(format!(
                    "FP16/BF16 tensors must be sent via `raw_input_contents`; \
                     `InferTensorContents` has no typed field for half-precision (input '{}')",
                    self.metadata.name
                )));
            }
        };
        Ok(())
    }

    #[allow(clippy::result_large_err)]
    fn set_data_from_raw_contents(&mut self, raw_input: &[u8]) -> Result<(), Status> {
        let element_count = self.metadata.shape.iter().try_fold(1usize, |acc, &d| {
            if d < 0 {
                Err(Status::invalid_argument(format!(
                    "Shape contains negative dimension: {}",
                    d
                )))
            } else {
                acc.checked_mul(d as usize).ok_or_else(|| {
                    Status::invalid_argument("Overflow occurred while calculating element count")
                })
            }
        })?;

        let data_size = self.metadata.data_type.size();

        // For BYTES type, we need to parse length-prefixed strings and properly slice them
        // into bytes of array, and early return
        if data_size == 0 {
            self.data = self.raw_input_to_bytes_tensor(element_count, raw_input)?;
            return Ok(());
        }

        // Control reaches here on non-bytes types
        // validate raw input length before conversion
        if !raw_input.len().is_multiple_of(data_size) {
            return Err(Status::invalid_argument(format!(
                "Raw input length must be a multiple of {}",
                data_size
            )));
        } else if raw_input.len() / data_size != element_count {
            return Err(Status::invalid_argument(format!(
                "Raw input element count for '{}' does not match expected size, expected {} elements, got {} elements",
                self.metadata.name,
                element_count,
                raw_input.len() / data_size
            )));
        }
        self.data = self.raw_input_to_typed_tensor(raw_input)?;

        Ok(())
    }

    #[allow(clippy::result_large_err)]
    fn raw_input_to_bytes_tensor(
        &self,
        element_count: usize,
        raw_input: &[u8],
    ) -> Result<tensor::FlattenTensor, Status> {
        // element is not fixed size for bytes type, so the raw input has
        // length-prefixed bytes for each element.
        let mut bytes_contents = vec![];
        let mut offset = 0;
        while offset + 4 <= raw_input.len() {
            let len =
                u32::from_le_bytes(raw_input[offset..offset + 4].try_into().unwrap()) as usize;
            offset += 4;
            if offset + len > raw_input.len() {
                return Err(Status::invalid_argument(format!(
                    "Invalid length-prefixed BYTES input for '{}', length exceeds raw input size",
                    self.metadata.name
                )));
            }
            bytes_contents.push(raw_input[offset..offset + len].to_vec());
            offset += len;
        }
        if offset != raw_input.len() {
            return Err(Status::invalid_argument(format!(
                "Invalid length-prefixed BYTES input for '{}', extra bytes at the end",
                self.metadata.name
            )));
        }
        if element_count != bytes_contents.len() {
            return Err(Status::invalid_argument(format!(
                "Raw input element count for '{}' does not match expected size, expected {} elements, got {} elements",
                self.metadata.name,
                element_count,
                bytes_contents.len()
            )));
        }
        Ok(tensor::FlattenTensor::Bytes(bytes_contents))
    }

    #[allow(clippy::result_large_err)]
    fn raw_input_to_typed_tensor(&self, raw_input: &[u8]) -> Result<tensor::FlattenTensor, Status> {
        // In Rust, we can not "reinterpret cast" a Vec<u8> to Vec<T> directly
        // as Vec require the pointer to be aligned with the type T, which can not
        // be guaranteed from Vec<u8>. We will have to reconstruct the Vec<T> element
        // by element which results in data copy.
        // Here we assume little endianess for all types as the KServe protocol doesn't
        // specify the endianness while it should have.
        match self.metadata.data_type {
            tensor_model::DataType::Bool => Ok(tensor::FlattenTensor::Bool(
                raw_input.iter().map(|&b| b != 0).collect(),
            )),
            tensor_model::DataType::Uint8 => Ok(tensor::FlattenTensor::Uint8(
                raw_input.chunks_exact(1).map(|chunk| chunk[0]).collect(),
            )),
            tensor_model::DataType::Uint16 => Ok(tensor::FlattenTensor::Uint16(
                raw_input
                    .chunks_exact(2)
                    .map(|chunk| u16::from_le_bytes([chunk[0], chunk[1]]))
                    .collect(),
            )),
            tensor_model::DataType::Uint32 => Ok(tensor::FlattenTensor::Uint32(
                raw_input
                    .chunks_exact(4)
                    .map(|chunk| u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
                    .collect(),
            )),
            tensor_model::DataType::Uint64 => Ok(tensor::FlattenTensor::Uint64(
                raw_input
                    .chunks_exact(8)
                    .map(|chunk| {
                        u64::from_le_bytes([
                            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6],
                            chunk[7],
                        ])
                    })
                    .collect(),
            )),
            tensor_model::DataType::Int8 => Ok(tensor::FlattenTensor::Int8(
                raw_input
                    .chunks_exact(1)
                    .map(|chunk| chunk[0] as i8)
                    .collect(),
            )),
            tensor_model::DataType::Int16 => Ok(tensor::FlattenTensor::Int16(
                raw_input
                    .chunks_exact(2)
                    .map(|chunk| i16::from_le_bytes([chunk[0], chunk[1]]))
                    .collect(),
            )),
            tensor_model::DataType::Int32 => Ok(tensor::FlattenTensor::Int32(
                raw_input
                    .chunks_exact(4)
                    .map(|chunk| i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
                    .collect(),
            )),
            tensor_model::DataType::Int64 => Ok(tensor::FlattenTensor::Int64(
                raw_input
                    .chunks_exact(8)
                    .map(|chunk| {
                        i64::from_le_bytes([
                            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6],
                            chunk[7],
                        ])
                    })
                    .collect(),
            )),
            tensor_model::DataType::Float16 => Ok(tensor::FlattenTensor::Float16(
                raw_input
                    .chunks_exact(2)
                    .map(|chunk| f16::from_le_bytes([chunk[0], chunk[1]]))
                    .collect(),
            )),
            tensor_model::DataType::BFloat16 => Ok(tensor::FlattenTensor::BFloat16(
                raw_input
                    .chunks_exact(2)
                    .map(|chunk| bf16::from_le_bytes([chunk[0], chunk[1]]))
                    .collect(),
            )),
            tensor_model::DataType::Float32 => Ok(tensor::FlattenTensor::Float32(
                raw_input
                    .chunks_exact(4)
                    .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
                    .collect(),
            )),
            tensor_model::DataType::Float64 => Ok(tensor::FlattenTensor::Float64(
                raw_input
                    .chunks_exact(8)
                    .map(|chunk| {
                        f64::from_le_bytes([
                            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6],
                            chunk[7],
                        ])
                    })
                    .collect(),
            )),
            tensor_model::DataType::Bytes => Err(Status::internal(format!(
                "Unexpected BYTES type in non-bytes branch for input '{}'",
                self.metadata.name
            ))),
        }
    }
}

impl TryFrom<ExtendedNvCreateTensorResponse> for inference::ModelInferResponse {
    type Error = anyhow::Error;

    fn try_from(extended_response: ExtendedNvCreateTensorResponse) -> Result<Self, Self::Error> {
        let response = extended_response.response;
        if let Err(e) = response.validate() {
            return Err(anyhow::anyhow!("Invalid NvCreateTensorResponse: {}", e));
        }
        // KServe has no typed half-precision field, and raw encoding applies to all outputs.
        let set_raw_output_contents = extended_response.set_raw_output_contents
            || response.tensors.iter().any(|tensor| {
                matches!(
                    tensor.data,
                    tensor::FlattenTensor::Float16(_) | tensor::FlattenTensor::BFloat16(_)
                )
            });

        // Convert response-level parameters
        let parameters = convert_dynamo_to_kserve_params(&response.parameters);

        let mut infer_response = inference::ModelInferResponse {
            model_name: response.model,
            model_version: response.model_version.unwrap_or_else(|| "1".to_string()),
            id: response.id.unwrap_or_default(),
            outputs: vec![],
            parameters,
            raw_output_contents: vec![],
        };
        for tensor in &response.tensors {
            // Convert per-tensor parameters
            let tensor_parameters = convert_dynamo_to_kserve_params(&tensor.metadata.parameters);

            infer_response
                .outputs
                .push(inference::model_infer_response::InferOutputTensor {
                    name: tensor.metadata.name.clone(),
                    datatype: tensor.metadata.data_type.to_string(),
                    shape: tensor.metadata.shape.clone(),
                    parameters: tensor_parameters,
                    ..Default::default()
                });
            if set_raw_output_contents {
                infer_response.add_raw_output_contents(tensor)?;
            } else {
                infer_response.fill_last_tensor_contents(tensor)?;
            }
        }

        Ok(infer_response)
    }
}

impl inference::ModelInferResponse {
    /// Serializes the tensor data into a standardized little-endian byte format
    /// and appends it to the raw_output_contents field.
    ///
    /// This ensures consistent cross-platform representation of numerical values
    /// regardless of the host machine's native endianness. Each tensor element is
    /// flattened and converted to its corresponding little-endian byte sequence,
    /// matching the protocol format expected by Triton Inference Server and
    /// similar inference runtimes.
    pub fn add_raw_output_contents(
        &mut self,
        tensor: &tensor::Tensor,
    ) -> Result<(), anyhow::Error> {
        let raw_content = match &tensor.data {
            tensor::FlattenTensor::Bool(data) => {
                data.iter().map(|&b| if b { 1u8 } else { 0u8 }).collect()
            }
            tensor::FlattenTensor::Uint8(data) => data.clone(),
            tensor::FlattenTensor::Uint16(data) => {
                data.iter().flat_map(|&x| x.to_le_bytes()).collect()
            }
            tensor::FlattenTensor::Uint32(data) => {
                data.iter().flat_map(|&x| x.to_le_bytes()).collect()
            }
            tensor::FlattenTensor::Uint64(data) => {
                data.iter().flat_map(|&x| x.to_le_bytes()).collect()
            }
            tensor::FlattenTensor::Int8(data) => data.iter().map(|&x| x as u8).collect(),
            tensor::FlattenTensor::Int16(data) => {
                data.iter().flat_map(|&x| x.to_le_bytes()).collect()
            }
            tensor::FlattenTensor::Int32(data) => {
                data.iter().flat_map(|&x| x.to_le_bytes()).collect()
            }
            tensor::FlattenTensor::Int64(data) => {
                data.iter().flat_map(|&x| x.to_le_bytes()).collect()
            }
            tensor::FlattenTensor::Float16(data) => {
                data.iter().flat_map(|&x| x.to_le_bytes()).collect()
            }
            tensor::FlattenTensor::BFloat16(data) => {
                data.iter().flat_map(|&x| x.to_le_bytes()).collect()
            }
            tensor::FlattenTensor::Float32(data) => {
                data.iter().flat_map(|&x| x.to_le_bytes()).collect()
            }
            tensor::FlattenTensor::Float64(data) => {
                data.iter().flat_map(|&x| x.to_le_bytes()).collect()
            }
            tensor::FlattenTensor::Bytes(data) => {
                let mut bytes = Vec::new();
                for item in data {
                    let len = item.len() as u32;
                    bytes.extend_from_slice(&len.to_le_bytes());
                    bytes.extend_from_slice(item);
                }
                bytes
            }
        };
        self.raw_output_contents.push(raw_content);
        Ok(())
    }

    pub fn fill_last_tensor_contents(
        &mut self,
        tensor: &tensor::Tensor,
    ) -> Result<(), anyhow::Error> {
        if self.outputs.is_empty() {
            return Ok(());
        }
        self.outputs.last_mut().unwrap().contents = match &tensor.data {
            tensor::FlattenTensor::Bool(data) => Some(inference::InferTensorContents {
                bool_contents: data.clone(),
                ..Default::default()
            }),
            tensor::FlattenTensor::Uint8(data) => Some(inference::InferTensorContents {
                uint_contents: data.iter().map(|&x| x as u32).collect(),
                ..Default::default()
            }),

            tensor::FlattenTensor::Uint16(data) => Some(inference::InferTensorContents {
                uint_contents: data.iter().map(|&x| x as u32).collect(),
                ..Default::default()
            }),

            tensor::FlattenTensor::Uint32(data) => Some(inference::InferTensorContents {
                uint_contents: data.clone(),
                ..Default::default()
            }),

            tensor::FlattenTensor::Uint64(data) => Some(inference::InferTensorContents {
                uint64_contents: data.clone(),
                ..Default::default()
            }),

            tensor::FlattenTensor::Int8(data) => Some(inference::InferTensorContents {
                int_contents: data.iter().map(|&x| x as i32).collect(),
                ..Default::default()
            }),
            tensor::FlattenTensor::Int16(data) => Some(inference::InferTensorContents {
                int_contents: data.iter().map(|&x| x as i32).collect(),
                ..Default::default()
            }),

            tensor::FlattenTensor::Int32(data) => Some(inference::InferTensorContents {
                int_contents: data.clone(),
                ..Default::default()
            }),

            tensor::FlattenTensor::Int64(data) => Some(inference::InferTensorContents {
                int64_contents: data.clone(),
                ..Default::default()
            }),

            tensor::FlattenTensor::Float32(data) => Some(inference::InferTensorContents {
                fp32_contents: data.clone(),
                ..Default::default()
            }),

            tensor::FlattenTensor::Float64(data) => Some(inference::InferTensorContents {
                fp64_contents: data.clone(),
                ..Default::default()
            }),

            tensor::FlattenTensor::Bytes(data) => Some(inference::InferTensorContents {
                bytes_contents: data.clone(),
                ..Default::default()
            }),
            tensor::FlattenTensor::Float16(_) | tensor::FlattenTensor::BFloat16(_) => {
                anyhow::bail!(
                    "FP16/BF16 tensors cannot be returned via `InferTensorContents`; \
                     use `raw_output_contents` (set_raw_output_contents = true) for output '{}'",
                    tensor.metadata.name
                );
            }
        };
        Ok(())
    }
}

impl TryFrom<ExtendedNvCreateTensorResponse> for inference::ModelStreamInferResponse {
    type Error = anyhow::Error;

    fn try_from(response: ExtendedNvCreateTensorResponse) -> Result<Self, Self::Error> {
        match inference::ModelInferResponse::try_from(response) {
            Ok(response) => Ok(inference::ModelStreamInferResponse {
                infer_response: Some(response),
                ..Default::default()
            }),
            Err(e) => Ok(inference::ModelStreamInferResponse {
                infer_response: None,
                error_message: format!("Failed to convert response: {}", e),
            }),
        }
    }
}

pub fn data_type_to_kserve(data_type: &tensor_model::DataType) -> i32 {
    match *data_type {
        tensor_model::DataType::Bool => DataType::TypeBool as i32,
        tensor_model::DataType::Uint8 => DataType::TypeUint8 as i32,
        tensor_model::DataType::Uint16 => DataType::TypeUint16 as i32,
        tensor_model::DataType::Uint32 => DataType::TypeUint32 as i32,
        tensor_model::DataType::Uint64 => DataType::TypeUint64 as i32,
        tensor_model::DataType::Int8 => DataType::TypeInt8 as i32,
        tensor_model::DataType::Int16 => DataType::TypeInt16 as i32,
        tensor_model::DataType::Int32 => DataType::TypeInt32 as i32,
        tensor_model::DataType::Int64 => DataType::TypeInt64 as i32,
        tensor_model::DataType::Float16 => DataType::TypeFp16 as i32,
        tensor_model::DataType::BFloat16 => DataType::TypeBf16 as i32,
        tensor_model::DataType::Float32 => DataType::TypeFp32 as i32,
        tensor_model::DataType::Float64 => DataType::TypeFp64 as i32,
        tensor_model::DataType::Bytes => DataType::TypeString as i32,
    }
}

impl DataType {
    /// The OIP wire name this datatype must be reported as in KServe v2
    /// `ModelMetadata`, or `None` for `TYPE_INVALID`, which has no wire name.
    ///
    /// Not `as_str_name()`, which returns the `model_config.proto` variant name
    /// (`TYPE_FP32`). That is the config spelling, not the wire spelling the
    /// `datatype` field carries. Stripping the `TYPE_` prefix is not enough
    /// either: `TYPE_STRING` is `BYTES` on the wire, the same pairing
    /// [`data_type_to_kserve`] already encodes in the other direction.
    pub fn oip_name(&self) -> Option<&'static str> {
        Some(match self {
            DataType::TypeInvalid => return None,
            DataType::TypeBool => "BOOL",
            DataType::TypeUint8 => "UINT8",
            DataType::TypeUint16 => "UINT16",
            DataType::TypeUint32 => "UINT32",
            DataType::TypeUint64 => "UINT64",
            DataType::TypeInt8 => "INT8",
            DataType::TypeInt16 => "INT16",
            DataType::TypeInt32 => "INT32",
            DataType::TypeInt64 => "INT64",
            DataType::TypeFp16 => "FP16",
            DataType::TypeFp32 => "FP32",
            DataType::TypeFp64 => "FP64",
            DataType::TypeString => "BYTES",
            DataType::TypeBf16 => "BF16",
        })
    }
}

/// KServe v2 `ModelMetadata` wire shape for a Triton tensor.
///
/// Triton's `ModelConfig` stores per-tensor `dims` without the batch dimension.
/// When `max_batch_size > 0`, native Triton's KServe adapter prepends `-1`
/// (variable batch) so clients can send batched inputs. Copying `dims`
/// verbatim drops that axis and KServe v2 clients reject the tensor.
pub fn kserve_metadata_shape(dims: &[i64], max_batch_size: i32) -> Vec<i64> {
    if max_batch_size > 0 {
        std::iter::once(-1).chain(dims.iter().copied()).collect()
    } else {
        dims.to_vec()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use inference::model_infer_request::InferRequestedOutputTensor;
    use std::collections::HashMap;

    fn param(choice: Option<ParameterChoice>) -> inference::InferParameter {
        inference::InferParameter {
            parameter_choice: choice,
        }
    }

    fn classification(k: i64) -> HashMap<String, inference::InferParameter> {
        HashMap::from([(
            "classification".to_string(),
            param(Some(ParameterChoice::Int64Param(k))),
        )])
    }

    fn requested_output(
        name: &str,
        parameters: HashMap<String, inference::InferParameter>,
    ) -> InferRequestedOutputTensor {
        InferRequestedOutputTensor {
            name: name.to_string(),
            parameters,
        }
    }

    fn infer_request(outputs: Vec<InferRequestedOutputTensor>) -> inference::ModelInferRequest {
        inference::ModelInferRequest {
            model_name: "classifier".to_string(),
            outputs,
            ..Default::default()
        }
    }

    #[test]
    fn requested_outputs_keep_their_parameters() {
        let converted = NvCreateTensorRequest::try_from(infer_request(vec![
            requested_output("OUTPUT0", classification(3)),
            requested_output("OUTPUT1", HashMap::new()),
        ]))
        .unwrap();

        assert_eq!(
            converted.outputs,
            vec![
                RequestedOutput {
                    name: "OUTPUT0".to_string(),
                    parameters: tensor_model::Parameters::from([(
                        "classification".to_string(),
                        tensor_model::ParameterValue::Int64(3),
                    )]),
                },
                RequestedOutput {
                    name: "OUTPUT1".to_string(),
                    parameters: tensor_model::Parameters::new(),
                },
            ]
        );
        assert_eq!(
            serde_json::to_value(&converted.outputs[0]).unwrap(),
            serde_json::json!({"name": "OUTPUT0", "parameters": {"classification": {"int64": 3}}})
        );
    }

    #[test]
    fn requested_outputs_empty_are_omitted_from_json() {
        let converted = NvCreateTensorRequest::try_from(infer_request(vec![])).unwrap();
        assert!(converted.outputs.is_empty());
        assert!(
            serde_json::to_value(&converted)
                .unwrap()
                .get("outputs")
                .is_none()
        );
    }

    #[test]
    fn requested_outputs_valueless_parameter_is_rejected() {
        let error = NvCreateTensorRequest::try_from(infer_request(vec![requested_output(
            "OUTPUT0",
            HashMap::from([("classification".to_string(), param(None))]),
        )]))
        .unwrap_err();

        assert_eq!(error.code(), tonic::Code::InvalidArgument);
        assert!(error.message().contains("classification"));
    }

    // Golden bytes hardcoded (not derived from to_le_bytes) so a symmetric
    // break in both encode/decode still fires this test.
    // FP16 LE for [1.5, -2.25, 3.125, -4.0, 0.5, 100.0, -0.0625, 65504.0].
    const FP16_GOLDEN_BYTES: [u8; 16] = [
        0x00, 0x3e, 0x80, 0xc0, 0x40, 0x42, 0x00, 0xc4, 0x00, 0x38, 0x40, 0x56, 0x00, 0xac, 0xff,
        0x7b,
    ];
    // BF16 LE for [1.5, -2.25, 3.125, -4.0].
    const BF16_GOLDEN_BYTES: [u8; 8] = [0xc0, 0x3f, 0x10, 0xc0, 0x48, 0x40, 0x80, 0xc0];

    fn expected_fp16_values() -> Vec<f16> {
        vec![
            f16::from_f32(1.5),
            f16::from_f32(-2.25),
            f16::from_f32(3.125),
            f16::from_f32(-4.0),
            f16::from_f32(0.5),
            f16::from_f32(100.0),
            f16::from_f32(-0.0625),
            f16::from_f32(65504.0),
        ]
    }

    fn expected_bf16_values() -> Vec<bf16> {
        vec![
            bf16::from_f32(1.5),
            bf16::from_f32(-2.25),
            bf16::from_f32(3.125),
            bf16::from_f32(-4.0),
        ]
    }

    #[test]
    fn fp16_raw_path_byte_exact_roundtrip() {
        let mut t = tensor::Tensor {
            metadata: tensor_model::TensorMetadata {
                name: "test".to_string(),
                data_type: tensor_model::DataType::Float16,
                shape: vec![8],
                parameters: Default::default(),
            },
            data: tensor::FlattenTensor::Float16(vec![f16::from_f32(0.0); 8]),
        };

        let decoded = t.raw_input_to_typed_tensor(&FP16_GOLDEN_BYTES).unwrap();
        let values = match decoded {
            tensor::FlattenTensor::Float16(v) => v,
            other => panic!("expected Float16 variant, got {:?}", other),
        };
        assert_eq!(values, expected_fp16_values());

        t.data = tensor::FlattenTensor::Float16(values);
        let mut response = inference::ModelInferResponse::default();
        response.add_raw_output_contents(&t).unwrap();
        assert_eq!(response.raw_output_contents[0], FP16_GOLDEN_BYTES);
    }

    #[test]
    fn bf16_raw_path_byte_exact_roundtrip() {
        let mut t = tensor::Tensor {
            metadata: tensor_model::TensorMetadata {
                name: "test".to_string(),
                data_type: tensor_model::DataType::BFloat16,
                shape: vec![4],
                parameters: Default::default(),
            },
            data: tensor::FlattenTensor::BFloat16(vec![bf16::from_f32(0.0); 4]),
        };

        let decoded = t.raw_input_to_typed_tensor(&BF16_GOLDEN_BYTES).unwrap();
        let values = match decoded {
            tensor::FlattenTensor::BFloat16(v) => v,
            other => panic!("expected BFloat16 variant, got {:?}", other),
        };
        assert_eq!(values, expected_bf16_values());

        t.data = tensor::FlattenTensor::BFloat16(values);
        let mut response = inference::ModelInferResponse::default();
        response.add_raw_output_contents(&t).unwrap();
        assert_eq!(response.raw_output_contents[0], BF16_GOLDEN_BYTES);
    }

    fn assert_typed_input_rejects_and_hints_raw(dtype: tensor_model::DataType) {
        let mut t = tensor::Tensor {
            metadata: tensor_model::TensorMetadata {
                name: "half_input".to_string(),
                data_type: dtype,
                shape: vec![0],
                parameters: Default::default(),
            },
            data: tensor::FlattenTensor::Bool(vec![]),
        };
        let empty = inference::InferTensorContents::default();
        let err = t.set_data_from_tensor_contents(&empty).unwrap_err();
        assert!(
            err.message().contains("raw_input_contents"),
            "error must point users at `raw_input_contents`, got: {}",
            err.message()
        );
    }

    #[test]
    fn typed_input_path_rejects_half_precision() {
        for dtype in [
            tensor_model::DataType::Float16,
            tensor_model::DataType::BFloat16,
        ] {
            assert_typed_input_rejects_and_hints_raw(dtype);
        }
    }

    fn assert_typed_output_rejects_and_hints_raw(data: tensor::FlattenTensor) {
        let t = tensor::Tensor {
            metadata: tensor_model::TensorMetadata {
                name: "half_output".to_string(),
                data_type: data.data_type(),
                shape: vec![data.len() as i64],
                parameters: Default::default(),
            },
            data,
        };
        let mut response = inference::ModelInferResponse::default();
        response
            .outputs
            .push(inference::model_infer_response::InferOutputTensor::default());
        let err = response.fill_last_tensor_contents(&t).unwrap_err();
        assert!(
            err.to_string().contains("raw_output_contents"),
            "error must point users at `raw_output_contents`, got: {}",
            err
        );
    }

    #[test]
    fn half_precision_output_selects_raw_encoding_for_every_tensor() {
        for half_output in [
            tensor::FlattenTensor::Float16(vec![f16::from_f32(1.0)]),
            tensor::FlattenTensor::BFloat16(vec![bf16::from_f32(1.0)]),
        ] {
            let expected_half_bytes = match &half_output {
                tensor::FlattenTensor::Float16(values) => values[0].to_le_bytes(),
                tensor::FlattenTensor::BFloat16(values) => values[0].to_le_bytes(),
                _ => unreachable!(),
            };
            let tensors = [tensor::FlattenTensor::Float32(vec![1.0]), half_output]
                .into_iter()
                .enumerate()
                .map(|(index, data)| tensor::Tensor {
                    metadata: tensor_model::TensorMetadata {
                        name: format!("output_{index}"),
                        data_type: data.data_type(),
                        shape: vec![1],
                        parameters: Default::default(),
                    },
                    data,
                })
                .collect();
            let response =
                inference::ModelInferResponse::try_from(ExtendedNvCreateTensorResponse {
                    response: NvCreateTensorResponse {
                        id: None,
                        model: "mixed-output".to_string(),
                        model_version: None,
                        tensors,
                        parameters: Default::default(),
                    },
                    set_raw_output_contents: false,
                })
                .expect("mixed half-precision output");
            assert!(
                response
                    .outputs
                    .iter()
                    .all(|output| output.contents.is_none())
            );
            assert_eq!(
                response.raw_output_contents,
                vec![1.0_f32.to_le_bytes().to_vec(), expected_half_bytes.to_vec()]
            );
        }
    }

    #[test]
    fn typed_output_path_rejects_half_precision() {
        for data in [
            tensor::FlattenTensor::Float16(vec![f16::from_f32(0.0)]),
            tensor::FlattenTensor::BFloat16(vec![bf16::from_f32(0.0)]),
        ] {
            assert_typed_output_rejects_and_hints_raw(data);
        }
    }

    #[test]
    fn half_precision_dtype_wire_contract() {
        // Display
        assert_eq!(tensor_model::DataType::Float16.to_string(), "FP16");
        assert_eq!(tensor_model::DataType::BFloat16.to_string(), "BF16");

        // FromStr (inverse of Display)
        assert_eq!(
            "FP16".parse::<tensor_model::DataType>().unwrap(),
            tensor_model::DataType::Float16
        );
        assert_eq!(
            "BF16".parse::<tensor_model::DataType>().unwrap(),
            tensor_model::DataType::BFloat16
        );

        // data_type_to_kserve — protobuf enum wire values.
        assert_eq!(
            data_type_to_kserve(&tensor_model::DataType::Float16),
            inference::DataType::TypeFp16 as i32
        );
        assert_eq!(
            data_type_to_kserve(&tensor_model::DataType::BFloat16),
            inference::DataType::TypeBf16 as i32
        );
    }
}

#[cfg(test)]
mod oip_datatype_tests {
    use super::*;

    /// The two branches of `model_metadata` must name a datatype the same way.
    ///
    /// The Dynamo branch emits `tensor_model::DataType`'s `Display`; the Triton branch
    /// emits `oip_name`. `data_type_to_kserve` already pairs the two enums, so composing it
    /// with `oip_name` has to land back on the same string. This is what fails if
    /// `oip_name` is ever written as "strip the `TYPE_` prefix": `TYPE_STRING`
    /// would become `STRING`, but the wire name is `BYTES`.
    #[test]
    fn both_metadata_branches_agree_on_every_datatype_name() {
        for dt in [
            tensor_model::DataType::Bool,
            tensor_model::DataType::Uint8,
            tensor_model::DataType::Uint16,
            tensor_model::DataType::Uint32,
            tensor_model::DataType::Uint64,
            tensor_model::DataType::Int8,
            tensor_model::DataType::Int16,
            tensor_model::DataType::Int32,
            tensor_model::DataType::Int64,
            tensor_model::DataType::Float32,
            tensor_model::DataType::Float64,
            tensor_model::DataType::Bytes,
        ] {
            let triton = DataType::try_from(data_type_to_kserve(&dt))
                .expect("data_type_to_kserve must yield a valid model_config DataType");
            let expected = dt.to_string();
            assert_eq!(
                triton.oip_name(),
                Some(expected.as_str()),
                "{dt} reports a different name through the Triton branch"
            );
        }
    }

    /// `datatype` carries the OIP wire name, never the `model_config.proto`
    /// variant name that `as_str_name()` returns.
    #[test]
    fn oip_names_are_wire_names_not_protobuf_variant_names() {
        assert_eq!(DataType::TypeString.oip_name(), Some("BYTES"));
        assert_eq!(DataType::TypeFp32.oip_name(), Some("FP32"));
        assert_eq!(DataType::TypeBf16.oip_name(), Some("BF16"));
        assert_eq!(DataType::TypeInvalid.oip_name(), None);

        for dt in [
            DataType::TypeBool,
            DataType::TypeUint8,
            DataType::TypeInt64,
            DataType::TypeFp16,
            DataType::TypeFp64,
            DataType::TypeString,
            DataType::TypeBf16,
        ] {
            let name = dt.oip_name().expect("a valid datatype has a wire name");
            assert!(
                !name.starts_with("TYPE_"),
                "{name} is the model_config spelling, not the wire spelling"
            );
        }
    }
}

#[cfg(test)]
mod kserve_metadata_shape_tests {
    use super::kserve_metadata_shape;

    #[test]
    fn prepends_variable_batch_dim_when_batching_enabled() {
        assert_eq!(kserve_metadata_shape(&[-1], 4), vec![-1, -1]);
        assert_eq!(kserve_metadata_shape(&[768], 8), vec![-1, 768]);
        assert_eq!(kserve_metadata_shape(&[], 1), vec![-1]);
    }

    #[test]
    fn leaves_dims_unchanged_when_batching_disabled() {
        assert_eq!(kserve_metadata_shape(&[-1], 0), vec![-1]);
        assert_eq!(kserve_metadata_shape(&[3, 224, 224], 0), vec![3, 224, 224]);
        assert_eq!(kserve_metadata_shape(&[], 0), Vec::<i64>::new());
    }
}
