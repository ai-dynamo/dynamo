// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use axum::{
    body::Body,
    extract::{
        DefaultBodyLimit, FromRequest, Multipart,
        multipart::{Field, MultipartError},
    },
    http::{HeaderMap, Request, StatusCode, header::CONTENT_TYPE},
};
use base64::prelude::{BASE64_STANDARD, Engine as _};
use dynamo_error::{ErrorClass, http::HttpError};
use dynamo_frontend_protocols::{
    openai::videos::{NvCreateVideoRequest, VIDEO_REFERENCE_UPLOADS},
    worker::unique_json::UniqueJsonValue,
};
use dynamo_http_server::request::get_body_limit;
use serde_json::{Map, Value};

use super::openai::{ErrorMessage, ErrorResponse, payload_too_large_error};

const MAX_FORM_TEXT_BYTES: usize = 64 * 1024;
const MAX_REFERENCE_UPLOADS: usize = 16;
const MAX_REFERENCE_BYTES: usize = 20 * 1024 * 1024;
// Base64 expansion plus the request envelope must fit the default 32 MiB TCP frame.
const MAX_FORM_BODY_BYTES: usize = MAX_REFERENCE_BYTES + 128 * 1024;

pub(super) fn is_multipart(headers: &HeaderMap) -> bool {
    headers
        .get(CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.split(';').next())
        .is_some_and(|media_type| {
            media_type
                .trim()
                .eq_ignore_ascii_case("multipart/form-data")
        })
}

pub(super) async fn parse(
    mut request: Request<Body>,
) -> Result<NvCreateVideoRequest, ErrorResponse> {
    let http_limit = get_body_limit();
    // Bound the preamble and headers that Axum buffers before returning the first field.
    DefaultBodyLimit::max(http_limit.min(MAX_FORM_BODY_BYTES)).apply(&mut request);
    let mut multipart = Multipart::from_request(request, &())
        .await
        .map_err(|_| ErrorMessage::bad_request("Missing or invalid multipart boundary"))?;
    let mut fields = Map::new();
    let mut text_remaining = MAX_FORM_TEXT_BYTES;
    let mut file_remaining = MAX_REFERENCE_BYTES;
    let mut uploads = Vec::new();
    let map_multipart_error = |error| multipart_error(error, http_limit);
    while let Some(field) = multipart.next_field().await.map_err(map_multipart_error)? {
        if field.file_name().is_some() {
            let name = match field.name() {
                Some(
                    name @ ("input_reference" | "input_references" | "image_reference"
                    | "video_reference" | "audio_reference" | "first_frame" | "last_frame"),
                ) => name.to_owned(),
                _ => return Err(ErrorMessage::bad_request("Unsupported video upload field")),
            };
            if uploads.len() == MAX_REFERENCE_UPLOADS {
                return Err(form_too_large(
                    "Video forms accept at most 16 reference uploads",
                ));
            }
            let bytes = read_field(
                field,
                &mut file_remaining,
                http_limit,
                "Video reference uploads exceed the 20 MiB total limit",
            )
            .await?;
            if bytes.is_empty() {
                return Err(ErrorMessage::bad_request("Empty video reference upload"));
            }
            uploads.push((name, bytes));
            continue;
        }
        let name = match field.name() {
            Some(
                name @ ("model" | "prompt" | "size" | "seconds" | "user" | "response_format"
                | "output_format" | "stream" | "nvext"),
            ) => name.to_owned(),
            _ => return Err(ErrorMessage::bad_request("Unsupported video form field")),
        };
        if fields.contains_key(&name) {
            return Err(ErrorMessage::bad_request(format!(
                "Duplicate video form field: {name}"
            )));
        }

        let bytes = read_field(
            field,
            &mut text_remaining,
            http_limit,
            "Video form fields exceed the 64 KiB text limit",
        )
        .await?;
        let text = String::from_utf8(bytes)
            .map_err(|_| ErrorMessage::bad_request("Video form fields must be UTF-8"))?;
        let value = match name.as_str() {
            "seconds" => Value::from(
                text.parse::<i32>()
                    .map_err(|_| ErrorMessage::bad_request("seconds must be an integer"))?,
            ),
            "stream" => Value::from(
                text.parse::<bool>()
                    .map_err(|_| ErrorMessage::bad_request("stream must be true or false"))?,
            ),
            "nvext" => {
                let UniqueJsonValue(value) = serde_json::from_str(&text)
                    .ok()
                    .filter(|value: &UniqueJsonValue| value.0.is_object())
                    .ok_or_else(|| {
                        ErrorMessage::bad_request("nvext must be a JSON object with unique keys")
                    })?;
                value
            }
            _ => Value::String(text),
        };
        fields.insert(name, value);
    }
    for name in ["model", "prompt"] {
        if !fields.contains_key(name) {
            return Err(ErrorMessage::bad_request(format!(
                "Missing video form field: {name}"
            )));
        }
    }
    let mut request: NvCreateVideoRequest = serde_json::from_value(Value::Object(fields))
        .map_err(|_| ErrorMessage::bad_request("Invalid video form fields"))?;
    if !uploads.is_empty() {
        let encoded = tokio::task::spawn_blocking(move || {
            uploads
                .into_iter()
                .map(|(name, bytes)| {
                    Value::Object(Map::from_iter([
                        ("field".to_string(), Value::String(name)),
                        (
                            "data".to_string(),
                            Value::String(BASE64_STANDARD.encode(bytes)),
                        ),
                    ]))
                })
                .collect()
        })
        .await
        .map_err(|error| {
            ErrorMessage::from_anyhow(error.into(), "Failed to encode video references")
        })?;
        // JSON clients' extra_args are nested under media_passthrough. Only
        // the multipart parser sets this worker-boundary entry.
        request.extra_args = Some(Map::from_iter([(
            VIDEO_REFERENCE_UPLOADS.to_string(),
            Value::Array(encoded),
        )]));
    }
    Ok(request)
}

async fn read_field(
    mut field: Field<'_>,
    remaining: &mut usize,
    http_limit: usize,
    limit_error: &'static str,
) -> Result<Vec<u8>, ErrorResponse> {
    let mut bytes = Vec::new();
    while let Some(chunk) = field
        .chunk()
        .await
        .map_err(|e| multipart_error(e, http_limit))?
    {
        *remaining = remaining
            .checked_sub(chunk.len())
            .ok_or_else(|| form_too_large(limit_error))?;
        bytes.extend_from_slice(&chunk);
    }
    Ok(bytes)
}

fn multipart_error(error: MultipartError, http_limit: usize) -> ErrorResponse {
    match error.status() {
        StatusCode::PAYLOAD_TOO_LARGE if http_limit <= MAX_FORM_BODY_BYTES => {
            payload_too_large_error()
        }
        StatusCode::PAYLOAD_TOO_LARGE => form_too_large(
            "Video multipart body exceeds the 20 MiB upload and 128 KiB overhead budget",
        ),
        _ => ErrorMessage::bad_request("Malformed video multipart body"),
    }
}

fn form_too_large(message: &'static str) -> ErrorResponse {
    ErrorMessage::from_http_error(
        ErrorClass::PayloadTooLarge,
        HttpError {
            code: StatusCode::PAYLOAD_TOO_LARGE.as_u16(),
            message: message.into(),
        },
    )
}
