// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared support for lazily resolved scalar environment configuration.

use std::{env::VarError, num::NonZeroUsize, str::FromStr, time::Duration};

const MIB: usize = 1024 * 1024;
pub const DEFAULT_MAX_MESSAGE_SIZE: usize = 64 * MIB;
const DEFAULT_LIMIT: NonZeroUsize = NonZeroUsize::new(DEFAULT_MAX_MESSAGE_SIZE).unwrap();

/// Common fallback in bytes. Each transport's explicit limit takes precedence.
pub fn max_request_size() -> NonZeroUsize {
    use dynamo_env_names::request_plane::DYN_MAX_REQUEST_SIZE_MB;
    let mb = parse_or_default(DYN_MAX_REQUEST_SIZE_MB, DEFAULT_MAX_MESSAGE_SIZE / MIB);
    mb.checked_mul(MIB)
        .and_then(NonZeroUsize::new)
        .unwrap_or_else(|| {
            tracing::warn!(
                env_var = DYN_MAX_REQUEST_SIZE_MB,
                mb,
                "invalid message size, using default"
            );
            DEFAULT_LIMIT
        })
}

/// HTTP ingress uses MiB for both the override and shared setting.
pub fn http_body_limit() -> usize {
    http_body_limit_with_setting().0
}

/// Keep HTTP 413 diagnostics consistent with the value selected at ingress.
pub fn http_body_limit_with_setting() -> (usize, &'static str) {
    use dynamo_env_names::{llm::DYN_HTTP_BODY_LIMIT_MB, request_plane::DYN_MAX_REQUEST_SIZE_MB};

    // JSON handlers call this on every request. Preserve the dynamic HTTP
    // override and resolve the deployment fallback once.
    static FALLBACK: std::sync::LazyLock<(usize, &'static str)> = std::sync::LazyLock::new(|| {
        let setting = if std::env::var_os(DYN_MAX_REQUEST_SIZE_MB).is_some() {
            DYN_MAX_REQUEST_SIZE_MB
        } else {
            DYN_HTTP_BODY_LIMIT_MB
        };
        (max_request_size().get(), setting)
    });
    std::env::var(DYN_HTTP_BODY_LIMIT_MB)
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .and_then(|mb| mb.checked_mul(MIB))
        .map(|bytes| (bytes, DYN_HTTP_BODY_LIMIT_MB))
        .unwrap_or_else(|| *FALLBACK)
}

/// Parse an environment variable or return `default` when it is unset or invalid.
#[doc(hidden)]
pub fn parse_or_default<T>(name: &str, default: T) -> T
where
    T: FromStr,
    T::Err: std::fmt::Display,
{
    match std::env::var(name) {
        Ok(value) => match value.parse() {
            Ok(parsed) => parsed,
            Err(error) => {
                tracing::warn!(
                    env_var = name,
                    value,
                    %error,
                    "invalid environment variable, using default"
                );
                default
            }
        },
        Err(VarError::NotPresent) => default,
        Err(VarError::NotUnicode(value)) => {
            tracing::warn!(
                env_var = name,
                ?value,
                "environment variable is not valid Unicode, using default"
            );
            default
        }
    }
}

/// Parse a positive whole number of seconds read from `name`. Zero or invalid
/// input calls `warn` and returns `default`; an absent value returns `default` silently.
/// The caller emits the warning so its transport log target is preserved.
pub fn positive_secs_or_default(
    name: &str,
    value: Option<&str>,
    default: Duration,
    warn: impl FnOnce(std::fmt::Arguments<'_>),
) -> Duration {
    match value {
        Some(raw) => match raw.parse::<u64>() {
            Ok(seconds) if seconds > 0 => Duration::from_secs(seconds),
            Ok(_) => {
                warn(format_args!(
                    "{} must be >= 1; got 0. Falling back to {}.",
                    name,
                    default.as_secs()
                ));
                default
            }
            Err(error) => {
                warn(format_args!(
                    "Invalid {}='{}' ({error}). Falling back to {}.",
                    name,
                    raw,
                    default.as_secs()
                ));
                default
            }
        },
        None => default,
    }
}

/// Declare a function that parses and caches one scalar environment variable.
#[macro_export]
macro_rules! env_config {
    (
        $(#[$attr:meta])*
        $visibility:vis fn $name:ident() -> $value_type:ty =
            $env_var:path, default = $default:expr;
    ) => {
        $(#[$attr])*
        $visibility fn $name() -> $value_type {
            static VALUE: ::std::sync::OnceLock<$value_type> = ::std::sync::OnceLock::new();
            VALUE.get_or_init(|| {
                $crate::config::env_config::parse_or_default($env_var, $default)
            }).clone()
        }
    };
}

#[cfg(any(test, feature = "testing"))]
pub mod tests {
    pub fn capture_warnings(target: &str, action: impl FnOnce()) -> String {
        use std::io::{self, Write};
        use std::sync::{Arc, Mutex};

        struct Writer(Arc<Mutex<Vec<u8>>>);

        impl Write for Writer {
            fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
                self.0.lock().unwrap().write(bytes)
            }

            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }

        let output = Arc::new(Mutex::new(Vec::new()));
        let buffer = output.clone();
        let subscriber = tracing_subscriber::fmt()
            .with_env_filter(format!("error,{target}=warn"))
            .with_ansi(false)
            .without_time()
            .with_writer(move || Writer(buffer.clone()))
            .finish();
        tracing::subscriber::with_default(subscriber, action);
        let bytes = output.lock().unwrap().clone();
        String::from_utf8(bytes).unwrap()
    }
}
#[cfg(test)]
mod parsing_tests {
    const TEST_ENV: &str = "DYN_TEST_ENV_CONFIG_PARSE_OR_DEFAULT";
    const INVALID_TEST_ENV: &str = "DYN_TEST_ENV_CONFIG_INVALID";

    crate::env_config! {
        fn configured_value() -> usize = TEST_ENV, default = 17;
    }

    crate::env_config! {
        fn configured_string() -> String = TEST_ENV, default = "fallback".to_string();
    }

    #[test]
    fn uses_parsed_environment_value() {
        temp_env::with_var(TEST_ENV, Some("42"), || {
            assert_eq!(configured_value(), 42);
        });
    }

    #[test]
    fn invalid_value_uses_default() {
        temp_env::with_var(INVALID_TEST_ENV, Some("invalid"), || {
            assert_eq!(super::parse_or_default::<usize>(INVALID_TEST_ENV, 17), 17);
        });
    }

    #[test]
    fn supports_non_copy_values() {
        temp_env::with_var(TEST_ENV, Some("configured"), || {
            assert_eq!(configured_string(), "configured");
        });
    }
}
