<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Triton Sidecar

> [!WARNING]
> **Experimental.** The sidecars and their deployment examples are experimental.
> Flags and behavior may change without notice.

`dynamo-triton-sidecar` connects Dynamo to a separately managed NVIDIA Triton Inference Server over its KServe v2 gRPC API, its KServe v2 HTTP/REST API, or both.
It registers one Dynamo endpoint for every ready Triton model and forwards unary model-infer requests without loading Triton or GPU libraries into the sidecar process.
By default each model is served as a KServe tensor model.
Using `--classify <model>` and `--embeddings <model>` options, serve the named text models through the frontend's OpenAI `/v1/classify` and `/v1/embeddings` endpoints instead (see [OpenAI classify and embeddings](#openai-classify-and-embeddings)).

Inference protocol selection is required during sidecar startup.
Select which protocols are supported using the options describe below.
At least one is required.

```bash
# gRPC only, on localhost:8001
dynamo-triton-sidecar --grpc --discovery-backend file

# HTTP only, on localhost:8000
dynamo-triton-sidecar --http --discovery-backend file

# Both, on Triton's default ports
dynamo-triton-sidecar --grpc --http --discovery-backend file

# Both, on a remote server
dynamo-triton-sidecar \
  --grpc triton.example.com:8001 \
  --http https://triton.example.com/prefix \
  --discovery-backend file
```

| Option            | Environment Variable        | Value                                                                                            |      No Value    |
| :---------------- | :-------------------------- | :----------------------------------------------------------------------------------------------- | :--------------: |
| `--grpc`          | `DYN_SIDECAR_GRPC_ENDPOINT` | port, `host:port`, or a URL using `http://` or `grpc://` protocol                                | `localhost:8001` |
| `--http`          | `DYN_SIDECAR_HTTP_ENDPOINT` | port, `host:port`, or a URL using `http://` or `grpc://` protocol, optionally with a path prefix | `localhost:8000` |
| `--grpc-endpoint` | `DYN_SIDECAR_GRPC_ENDPOINT` | `host:port`, or a URL using `http://` or `grpc://` protocol                                      |      _ERROR_     |
| `--http-endpoint` | `DYN_SIDECAR_HTTP_ENDPOINT` | `host:port`, or a URL using `http://` or `grpc://` protocol, optionally with a path prefix       |      _ERROR_     |

A bare option, such as `--http`, will be interpreted as `localhost:8000`.
A bare port, such as `--grpc 9001`, will be interpreted as `localhost:<port>`.
The environment variables accept the values as `--grpc` and `--http` and apply only when neither option is provided.
At startup, the sidecar writes each endpoint it uses back to its environment variable in full, such as `http://localhost:8000`, so subprocesses have access to the active values.

`--grpc-endpoint` and `--http-endpoint` are the same as `--grpc` and `--http`, matching the options of the other Dynamo sidecars: each takes a required `host:port` or URL.
Both require a value to be provided and neither support bare port values.
When multiple `--grpc` and/or `--grpc-endpoint` options are provided, including the same option twice, the last provided value is accepted.
Same rule applied to the `--http` and `--http-endpoint` options.

> [!WARNING]
> Unlike the `--grpc` and `--http` options, the `--grpc-endpoint` and `--http-endpoint` options require a value and **do not** support `<port>` only values.

When both protocols are enabled:

- Model discovery and model configuration use gRPC.
- Startup waits until both endpoints report ready.
  If a model to serve is not ready on both, startup fails, the error names one such model, and no model is served.
- Inference requests alternate between gRPC and HTTP.

The HTTP transport uses Triton's binary tensor data extension for every input and output.
Therefore tensors are transferred as raw bytes as they do over gRPC.
Triton's JSON model configuration is converted to the same protobuf `ModelConfig` that gRPC returns.
Therefore Dynamo exposes identical model metadata on either protocol.
The `--grpc-connect-attempt-timeout-secs <value>`, `--grpc-retry-interval-secs <value>`, and `--grpc-startup-deadline-secs <value>` options also govern the HTTP transport.
The `--grpc-max-message-size-bytes <value>` option also caps HTTP request and response bodies, so both protocols accept the same payloads.
The `--grpc-connections <value>` option applies only to gRPC.

Ready models are discovered through Triton's `RepositoryIndex` API.
Use `--export <model>` to restrict which models hosted by Triton Server are available via the sidecar's interface.
Repeat `--export <model>`, or pass a comma-separated list of models, to serve several models.

## OpenAI Classify and Embeddings

Each model is served through one endpoint, chosen by the flags that name it:

| Flag                                                         | Frontend Endpoint            | Registration                        |
| :----------------------------------------------------------- | :--------------------------- | :---------------------------------- |
| (none, the default) or `--export <model>`                    | KServe gRPC Tensor Inference | `Tensor` input, `TensorBased` model |
| `--classify <model>` (`DYN_TRITON_CLASSIFY_MODELS`)          | `POST /v1/classify`          | `Text` input, `Classify` model      |
| `--embeddings <model>` (`DYN_TRITON_EMBEDDINGS_MODELS`)      | `POST /v1/embeddings`        | `Text` input, `Embedding` model     |

Repeat `--classify <model>` and `--embeddings <model>` options, or pass a comma-separated list, to serve several models using a single option.
A single Triton Server can serve tensor, classify, and embeddings models side-by-side.
A model cannot be passed via both options; to do so will cause a failure during sidecar startup.
The named models are served in addition to any `--export <model>` models.
When `--classify` or `--embeddings` is given without `--export`, only the named models are served; the sidecar does not auto-discover the other models.
Each named model must be reported as ready by Triton Server.

```bash
dynamo-triton-sidecar --grpc \
  --classify text_classifier \
  --embeddings embeddings_model \
  --discovery-backend file
```

A classify or embeddings model must declare exactly one `TYPE_STRING` input with `dims: [1]` or `dims: [-1]`, no other required inputs (extra inputs must set `optional: true`), and exactly one `TYPE_FP32` output.
A named model that does not meet these requirements fails during sidecar startup; the model's name will be provided in the error message.

- Each request's text prompts are sent to Triton as one `BYTES` tensor, shaped `[N, 1]` for a batching model and `[N]` otherwise, and Triton returns one `FP32` row per prompt.
- Ensemble steps (tokenizer, encoder, and so on) that are not named are not registered; pass `--export <model>` to also serve one as a tensor model.
- Token-ID input is rejected, and so is chat-style `messages` input for embeddings.
- The sidecar reads `model`, `input`, `user`, `request_id` and `nvext` itself (and `encoding_format` for embeddings).
  Every other request field the client sets (for example `truncate_prompt_tokens`, `truncation_side`, `add_special_tokens`, `use_activation`, `dimensions`, `cache_salt`, `mm_processor_kwargs`, or a non-zero `priority`) reaches the model only when the model declares an optional input of the same name with `dims: [ 1 ]`; otherwise the request is rejected.
  A field left at its default, such as `priority: 0`, is unset.
  The sidecar sends the field's value as a tensor in the text input's shape, one value per prompt, and checks that its JSON type fits the declared type:

  | JSON value       | Declared input type                                   |
  |------------------|-------------------------------------------------------|
  | boolean          | `TYPE_BOOL`                                           |
  | integer          | `TYPE_INT8` to `TYPE_INT64`, `TYPE_UINT8` to `TYPE_UINT64`, within range; `TYPE_FP32`, `TYPE_FP64` |
  | number           | `TYPE_FP32`, `TYPE_FP64`                              |
  | string           | `TYPE_STRING`                                         |
  | object or array  | `TYPE_STRING`, as its JSON text                       |

  A value that does not fit is rejected. When a model has several `TYPE_STRING` inputs, the text input is its one required `TYPE_STRING` input.
  In an ensemble, map each control input to the step that applies it through `ensemble_scheduling`, and declare it `optional: true` in that step too, for example the tokenizer:

  ```protobuf
  input [
    { name: "TEXT"                   data_type: TYPE_STRING dims: [ 1 ] },
    { name: "truncate_prompt_tokens" data_type: TYPE_INT64  dims: [ 1 ] optional: true },
    { name: "truncation_side"        data_type: TYPE_STRING dims: [ 1 ] optional: true }
  ]
  ensemble_scheduling { step [ {
    model_name: "tokenizer"
    input_map { key: "TEXT" value: "TEXT" }
    input_map { key: "truncate_prompt_tokens" value: "truncate_prompt_tokens" }
    input_map { key: "truncation_side" value: "truncation_side" }
    output_map { key: "input_ids" value: "input_ids" }
  }, ... ] }
  ```
- Classify labels come from the output's `label_filename`.
  Triton exposes labels only through its classification extension, which rounds scores, so the sidecar reads probabilities from the raw output and fetches the labels once per model with one extra classification request.
- Embeddings travel to the frontend as base64 little-endian `FP32`; the frontend returns floats unless the client asks for `encoding_format: "base64"`.
- Health-check probes answer from Triton's model readiness without running inference.

## Metrics

Metrics related to the health, performance, and current state of Triton Server must be collected directly from the Triton Server process.
The Triton Sidecar does not collect or provide metrics for Triton Server.

To ensure that Triton Server metrics are available, use the `--allow-metrics=true` option when starting the Triton Server process.
The network port Trion Server provides metrics data can be controlled using the `--metrics-port=<port>` option.
Metrics are served over port `8002` by default.

For additional information, see [NVIDIA Triton Inference Server Metrics](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/metrics.html).

Triton Sidecar metrics are available on port `8081` when `DYN_SYSTEM_PORT=8081` is set before starting the sidecar process.

## Dataflow Diagrams

### KServe v2 gRPC

```mermaid
graph LR
  classDef client color:#FFFFFF,fill:#FF4B33
  classDef dynamo color:#000000,fill:#0076B9
  classDef triton color:#000000,fill:#76B900
  A(Client):::client
  subgraph 1[Dynamo Managed]
    B(Dynamo Frontend):::dynamo
    C(Triton Sidecar):::dynamo
    D(Triton Server):::triton
  end
  A <-- GRPC --> B <-- TCP --> C <-- GRPC --> D
```

### OpenAI `v1/classify` and `v1/embeddings`

```mermaid
graph LR
  classDef client color:#FFFFFF,fill:#FF4B33
  classDef dynamo color:#000000,fill:#0076B9
  classDef triton color:#000000,fill:#76B900
  A(Client):::client
  subgraph 1[Dynamo Managed]
    B(Dynamo Frontend):::dynamo
    C(Triton Sidecar):::dynamo
    D(Triton Server):::triton
  end
  A <-- HTTP --> B <-- TCP --> C <-- HTTP --> D
```

## Support Matrix

| Feature                           | Supported                                  |
| :-------------------------------- | :----------------------------------------- |
| KServe v2 unary tensor inference  | Yes                                        |
| KServe v2 gRPC transport          | Yes                                        |
| KServe v2 HTTP/REST transport     | Yes, with the binary tensor data extension |
| Multiple models per Triton server | Yes                                        |
| Typed and raw tensor contents     | Yes                                        |
| Limiting reachable models         | Yes, with `--export <model>`               |
| Classification output parameters  | Passed through                             |
| Bidirectional streaming inference | No                                         |
| Shared-memory tensor I/O          | No                                         |
| OpenAI `/v1/classify` (text in)   | Yes, with `--classify <model>`             |
| OpenAI `/v1/embeddings` (text in) | Yes, with `--embeddings <model>`           |
| OpenAI `/v1/pooling`              | No                                         |
| Dynamic model repository updates  | No; requires a sidecar restart             |
