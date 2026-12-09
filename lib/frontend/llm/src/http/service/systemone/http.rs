// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::super::{OpenApiRouteKind, RouteDoc};
use super::*;
use axum::{
    Router,
    body::Bytes,
    extract::{State, rejection::BytesRejection},
    http::HeaderMap,
    routing::post,
};
use dynamo_decisions::{Route, parse_request as parse_canonical_request};
use dynamo_frontend_protocols::worker::unique_json::UniqueJsonValue;
use dynamo_metrics::request::ErrorType;
use serde::{Deserialize, Deserializer};
use serde_json::{Map, Value, value::RawValue};

const BODY_LIMIT_BYTES: usize = 4 * 1024 * 1024;

// Keep native execution options separate from the framework-independent decision schema.
fn parse_request(
    bytes: &[u8],
    route: Route,
) -> Result<(CanonicalRequest, Map<String, Value>), DecisionError> {
    fn present<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Option<&'de RawValue>, D::Error> {
        <&RawValue>::deserialize(deserializer).map(Some)
    }
    #[derive(Deserialize)]
    struct Extensions<'a> {
        #[serde(default, borrow, deserialize_with = "present")]
        read_kwargs: Option<&'a RawValue>,
    }
    let dialect = if route == Route::SystemOne {
        Dialect::Jev
    } else {
        Dialect::OpenAi
    };
    let invalid_json = || {
        DecisionError::new(
            dialect,
            400,
            "invalid_json",
            "body must be valid JSON with unique object keys",
        )
    };
    let extensions: Extensions<'_> = match serde_json::from_slice(bytes) {
        Ok(extensions) => extensions,
        Err(_) => {
            return parse_canonical_request(bytes, route).map(|request| (request, Map::new()));
        }
    };
    let Some(read_kwargs) = extensions.read_kwargs else {
        return parse_canonical_request(bytes, route).map(|request| (request, Map::new()));
    };
    // Validate before rewriting so duplicate fields cannot disappear during deserialization.
    serde_json::from_slice::<UniqueJsonValue>(bytes).map_err(|_| invalid_json())?;
    let read_kwargs = serde_json::from_str(read_kwargs.get())
        .map_err(|_| DecisionError::validation(dialect, "read_kwargs must be a JSON object"))?;
    let mut fields: std::collections::BTreeMap<String, &RawValue> =
        serde_json::from_slice(bytes).map_err(|_| invalid_json())?;
    fields.remove("read_kwargs");
    let body = serde_json::to_vec(&fields).map_err(|_| invalid_json())?;
    parse_canonical_request(&body, route).map(|request| (request, read_kwargs))
}

pub fn router(state: Arc<service_v2::State>, path: Option<String>) -> (Vec<RouteDoc>, Router) {
    let path = path.unwrap_or_else(|| DEFAULT_PATH.to_string());
    (
        vec![
            RouteDoc::new(axum::http::Method::POST, &path)
                .with_openapi_kind(OpenApiRouteKind::SystemOne),
            RouteDoc::new(axum::http::Method::POST, DECISIONS_PATH)
                .with_openapi_kind(OpenApiRouteKind::Decisions),
        ],
        Router::new()
            .route(&path, post(handler))
            .route(DECISIONS_PATH, post(decisions_handler))
            .layer(axum::extract::DefaultBodyLimit::max(BODY_LIMIT_BYTES))
            .with_state(state),
    )
}

async fn handler(
    State(state): State<Arc<service_v2::State>>,
    headers: HeaderMap,
    body: Result<Bytes, BytesRejection>,
) -> Response {
    handle_http(state, headers, body, Route::SystemOne).await
}

async fn decisions_handler(
    State(state): State<Arc<service_v2::State>>,
    headers: HeaderMap,
    body: Result<Bytes, BytesRejection>,
) -> Response {
    handle_http(state, headers, body, Route::Decisions).await
}

async fn handle_http(
    state: Arc<service_v2::State>,
    headers: HeaderMap,
    body: Result<Bytes, BytesRejection>,
    route: Route,
) -> Response {
    let request_id = super::super::openai::get_or_create_request_id(&headers);
    let default_dialect = if route == Route::SystemOne {
        Dialect::Jev
    } else {
        Dialect::OpenAi
    };
    if headers
        .get(axum::http::header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .is_none_or(|value| {
            !value
                .split(';')
                .next()
                .is_some_and(|mime| mime.trim().eq_ignore_ascii_case("application/json"))
        })
    {
        let mut response = error(
            default_dialect,
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "content-type must be application/json",
        );
        attach_request_ids(&mut response, &request_id);
        return response;
    }
    let parsed = match body {
        Ok(body) => parse_request(&body, route).map_err(decision_error),
        Err(rejection) => Err(error(
            default_dialect,
            rejection.status(),
            "request body could not be read",
        )),
    };
    let (request, read_kwargs) = match parsed {
        Ok(request) => request,
        Err(mut response) => {
            attach_request_ids(&mut response, &request_id);
            return response;
        }
    };
    let requested_model = request.model.as_str();
    let endpoint = metric_endpoint(request.dialect);
    let metric_model = state
        .manager()
        .metric_model_for(requested_model)
        .to_string();
    let mut guard =
        state
            .metrics_clone()
            .create_inflight_guard(&metric_model, endpoint, false, &request_id);
    guard.mark_error(ErrorType::Cancelled);
    let mut response =
        handle_request(state.clone(), request_id.clone(), request, read_kwargs).await;
    attach_request_ids(&mut response, &request_id);
    match response.status().as_u16() {
        _ if response
            .extensions()
            .get::<super::DecisionCapacityRejection>()
            .is_some() =>
        {
            state.metrics_clone().inc_rejection(&metric_model, endpoint);
            guard.mark_error(ErrorType::Overload);
        }
        200..=299 => guard.mark_ok(),
        400 | 413 | 415 | 422 => guard.mark_error(ErrorType::Validation),
        404 => guard.mark_error(ErrorType::NotFound),
        499 => guard.mark_error(ErrorType::Cancelled),
        503 | 504 => guard.mark_error(ErrorType::Unavailable),
        _ => guard.mark_error(ErrorType::Internal),
    }
    response
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn native_options_are_preserved_for_both_routes() {
        for (route, mut body) in [
            (
                Route::SystemOne,
                json!({"model":"test", "state":"context", "questions":{
                    "q":{"type":"noul","instructions":"Is this evidence?"}
                }}),
            ),
            (
                Route::Decisions,
                json!({"model":"test", "input":"context", "questions":[
                    {"type":"predicate","instructions":"Is this evidence?"}
                ]}),
            ),
        ] {
            for options in [
                json!({}),
                json!({"framework_option":{"value":1.25,"index":9007199254740993_u64}}),
            ] {
                body["read_kwargs"] = options.clone();
                let (request, read_kwargs) =
                    parse_request(&serde_json::to_vec(&body).unwrap(), route).unwrap();
                assert_eq!(request.questions.len(), 1);
                assert_eq!(Value::Object(read_kwargs), options);
            }
            for invalid in [Value::Null, json!(true), json!([]), json!("packed")] {
                body["read_kwargs"] = invalid;
                assert!(parse_request(&serde_json::to_vec(&body).unwrap(), route).is_err());
            }
        }
    }

    #[test]
    fn bodies_without_options_keep_existing_validation_errors() {
        for route in [Route::SystemOne, Route::Decisions] {
            for body in [
                "true",
                "null",
                "[]",
                r#""text""#,
                "{",
                r#"{"model":"a","model":"b"}"#,
            ] {
                let expected = parse_canonical_request(body.as_bytes(), route).unwrap_err();
                let actual = parse_request(body.as_bytes(), route).unwrap_err();
                assert_eq!(actual.status, expected.status);
                assert_eq!(actual.code, expected.code);
            }
        }
    }

    #[test]
    fn native_options_do_not_hide_duplicate_fields_or_relax_public_validation() {
        for suffix in [
            r#", "read_kwargs":{"mode":1,"mode":2}"#,
            r#", "read_kwargs":{},"read_kwargs":{}"#,
            r#", "read_kwargs":{},"model":"second""#,
            r#", "read_kwargs":{},"temperature":0"#,
        ] {
            let body = format!(
                r#"{{"model":"test","input":"context","questions":[{{"type":"predicate","instructions":"Check"}}]{suffix}}}"#
            );
            assert!(
                parse_request(body.as_bytes(), Route::Decisions).is_err(),
                "{body}"
            );
        }
    }
}
