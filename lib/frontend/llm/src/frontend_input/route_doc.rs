// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/// Handler contract advertised by a route, independent of its configured URL.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OpenApiRouteKind {
    ChatCompletions,
    Completions,
    Embeddings,
    Responses,
    Decisions,
    SystemOne,
}

/// Documentation for a route, with optional handler-specific schema metadata.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct RouteDoc {
    method: axum::http::Method,
    path: String,
    openapi_kind: Option<OpenApiRouteKind>,
}

impl std::fmt::Display for RouteDoc {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "{} {}", self.method, self.path)
    }
}

impl RouteDoc {
    /// Describe a method/path without inferring a handler contract from its URL.
    pub fn new<T: Into<String>>(method: axum::http::Method, path: T) -> Self {
        RouteDoc {
            method,
            path: path.into(),
            openapi_kind: None,
        }
    }

    /// Associate this route with its handler contract, including at custom paths.
    /// Only POST operations currently consume this metadata.
    pub fn with_openapi_kind(mut self, kind: OpenApiRouteKind) -> Self {
        self.openapi_kind = Some(kind);
        self
    }

    /// Return the handler contract, if the registering router supplied one.
    pub fn openapi_kind(&self) -> Option<OpenApiRouteKind> {
        self.openapi_kind
    }

    /// Return the registered HTTP method.
    pub fn method(&self) -> &axum::http::Method {
        &self.method
    }

    /// Return the registered URL path, including any operator override.
    pub fn path(&self) -> &str {
        &self.path
    }
}
