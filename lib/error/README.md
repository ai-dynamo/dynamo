<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# dynamo-error

`dynamo-error` is the error type Dynamo components use to classify failures. A `DynamoError` carries an `ErrorClass` (what kind of failure), an `ErrorReason` from a fixed catalog (why), and the `PublicDetails` that may reach a client; the component closest to the cause classifies it once, and protocol boundaries render the class. It depends only on `serde` and `serde_json`, and `dynamo-runtime` re-exports it as `dynamo_runtime::error`. Design: DEP #14354.

The crate also holds the stream item that carries a `DynamoError` between components: `Annotated`, with its `AnnotationsProvider` trait, and the `MaybeError` trait. `dynamo-runtime` re-exports them at `dynamo_runtime::protocols::annotated` and `dynamo_runtime::protocols::maybe_error`, so a crate that only carries stream items does not have to link the runtime. The `anyhow` form of `Annotated::into_data`, `AnnotatedExt::into_result`, stays in `dynamo-runtime`.

The optional `http` feature adds the `http` module, the HTTP rendering of the contract, available to hosts that answer over HTTP: the total class-to-status policy (`http_action_for_class`, `http_action_for_error`, `ClientErrorAction`), the lookup that picks the error a response is rendered from (`find_canonical_error_in_chain`), the configured overload status (`overload_status_code`, read from `DYN_HTTP_OVERLOAD_STATUS_CODE`), the sanitized response vocabulary (`SanitizedError`, `BackendStatusAction`), and `HttpError`. It also renders the client-facing context-length messages for OpenAI and Anthropic (`public_message_for`, `ContextLengthDetails`, `Protocol`). It adds the `http` crate, for `StatusCode`, and `thiserror`, for `HttpError`.

The crate root also classifies request outcomes for hosts that need to tell them apart: `request_was_rejected`, `request_was_unavailable`, `request_was_cancelled`, `request_was_timed_out`, and the request and queue deadline helpers (`request_deadline_exceeded`, `queue_deadline_error`).
