// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

pub use dynamo_runtime::config::env_config::http_body_limit as get_body_limit;

pub fn is_json_content_type(content_type: &str) -> bool {
    content_type.parse::<mime::Mime>().is_ok_and(|mime| {
        mime.type_() == mime::APPLICATION
            && (mime.subtype() == mime::JSON || mime.suffix() == Some(mime::JSON))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_is_json_content_type() {
        assert!(is_json_content_type("application/json"));
        assert!(is_json_content_type("application/json; charset=utf-8"));
        assert!(is_json_content_type("Application/JSON"));
        assert!(is_json_content_type("application/vnd.dynamo+json"));
        assert!(!is_json_content_type("text/plain"));
        assert!(!is_json_content_type("application/json-patch"));
        assert!(!is_json_content_type("application"));
        assert!(!is_json_content_type("application/json; charset"));
        assert!(!is_json_content_type("application/json, text/plain+json"));
    }
}
