// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::HashSet;
use std::net::{IpAddr, SocketAddr};
use std::sync::{Arc, LazyLock};

use anyhow::Result;
use ipnet::IpNet;
use reqwest::dns::{Addrs, Name, Resolve, Resolving};
use reqwest::redirect::Policy;

use dynamo_memory::nixl::NixlAgent;
use dynamo_multimodal::MmError;
use dynamo_multimodal::fetch::{FetchFailure, FetchPolicy};
use dynamo_protocols::types::ChatCompletionRequestUserMessageContentPart;
use dynamo_runtime::error::{DynamoError, ErrorType};

use dynamo_model_card::media_config::{MediaDecoder, MediaFetcher};

use super::common::EncodedMediaData;
use super::decoders::{Decoder, warn_if_unavailable_backends};
use super::rdma::{DataType, RdmaMediaDataDescriptor, drain_nixl_notifications, get_nixl_agent};
use super::require_image_url;
use super::{IMAGE_FETCH_FORBIDDEN_MESSAGE, IMAGE_FETCH_NOT_FOUND_MESSAGE};
use lru::LruCache;
use parking_lot::Mutex;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

const MAX_REDIRECTS: usize = 3;

const IMAGE_FETCH_FAILED: &str = "Failed to fetch the image_url media";
const IMAGE_DECODE_FAILED: &str =
    "Failed to decode the image_url data: it is not a valid or supported image";
#[cfg(feature = "media-ffmpeg")]
const VIDEO_FETCH_FAILED: &str = "Failed to fetch the video_url media";
#[cfg(feature = "media-ffmpeg")]
const VIDEO_DECODE_FAILED: &str =
    "Failed to decode the video_url data: it is not a valid or supported video";
// Modality refusals; the cause, e.g. a missing build feature, stays in the internal message.
const IMAGE_UNSUPPORTED: &str = "image_url input is not supported by this model deployment";
const VIDEO_UNSUPPORTED: &str = "video_url input is not supported by this model deployment";
const AUDIO_UNSUPPORTED: &str = "audio_url input is not supported by this model deployment";
const MEDIA_UNSUPPORTED: &str = "Unsupported media content part type";

// Size cap for a `data:` URL, which carries its whole payload inline. Keep the
// name and default in sync with the Python counterpart
// (components/src/dynamo/common/http/url_validator.py::max_data_url_bytes).
const MAX_DATA_URL_MB_ENV: &str = "DYN_MM_MAX_DATA_URL_MB";
const DEFAULT_MAX_DATA_URL_MB: usize = 16;

/// Size cap in bytes for a `data:` URL, from `DYN_MM_MAX_DATA_URL_MB`.
///
/// Read per call, like the Python workers. An unparseable or non-positive
/// value falls back to the default with a warning.
pub fn max_data_url_bytes() -> usize {
    let default = DEFAULT_MAX_DATA_URL_MB * 1024 * 1024;
    let Ok(raw) = std::env::var(MAX_DATA_URL_MB_ENV) else {
        return default;
    };
    let raw = raw.trim();
    if raw.is_empty() {
        return default;
    }
    match raw.parse::<usize>() {
        Ok(mb) if mb > 0 => mb.saturating_mul(1024 * 1024),
        _ => {
            tracing::warn!(
                "Ignoring invalid {MAX_DATA_URL_MB_ENV}={raw:?}; using {DEFAULT_MAX_DATA_URL_MB} MB"
            );
            default
        }
    }
}

// IP ranges that must never be reachable from a user-controlled URL.
// Source: RFC1918 (private), RFC6598 (CGNAT), RFC5735 (loopback, link-local,
// 0.0.0.0/8), RFC4193 (ULA), RFC4291 (IPv6 loopback / link-local), RFC6890
// (reserved). Link-local 169.254/16 covers the AWS / OpenStack metadata IP.
//
// Keep this list in sync with the Python counterpart
// (components/src/dynamo/common/http/url_validator.py::_BLOCKED_IP_NETWORKS).
static BLOCKED_IP_NETWORKS: LazyLock<Vec<IpNet>> = LazyLock::new(|| {
    [
        "0.0.0.0/8",
        "10.0.0.0/8",
        "100.64.0.0/10",
        "127.0.0.0/8",
        "169.254.0.0/16",
        "172.16.0.0/12",
        "192.0.0.0/24",
        "192.0.2.0/24",
        "192.168.0.0/16",
        "198.18.0.0/15",
        "198.51.100.0/24",
        "203.0.113.0/24",
        "224.0.0.0/4",
        "240.0.0.0/4",
        "255.255.255.255/32",
        "::/128",
        "::1/128",
        "::ffff:0:0/96",
        "fc00::/7",
        "fe80::/10",
        "ff00::/8",
    ]
    .iter()
    .map(|s| s.parse().expect("invalid CIDR in BLOCKED_IP_NETWORKS"))
    .collect()
});

// Hostnames we reject by literal match without any DNS lookup. Defends
// against /etc/hosts tricks or malicious resolvers that alias metadata /
// internal-service names to attacker IPs. Match is case-insensitive.
//
// Keep this list in sync with the Python counterpart
// (components/src/dynamo/common/http/url_validator.py::_BLOCKED_HOSTS).
static BLOCKED_HOSTS: LazyLock<HashSet<&'static str>> = LazyLock::new(|| {
    [
        "localhost",
        "localhost.localdomain",
        "ip6-localhost",
        "ip6-loopback",
        "metadata",
        "metadata.google.internal",
        "metadata.goog",
        "kubernetes.default",
        "kubernetes.default.svc",
    ]
    .iter()
    .copied()
    .collect()
});

/// Return `true` if `ip` falls inside any of the blocked ranges.
pub(super) fn is_blocked_ip(ip: &IpAddr) -> bool {
    BLOCKED_IP_NETWORKS.iter().any(|net| net.contains(ip))
}

/// Build a policy refusal that the HTTP service maps to 400.
fn policy_rejection(message: impl Into<String>) -> DynamoError {
    DynamoError::builder()
        .error_type(ErrorType::InvalidArgument)
        .message(message.into())
        .build()
}

/// Classify media failures as 400, preserving typed errors and local resource faults.
/// New errors expose only a fixed message; causes may hold presigned URLs or decoder output.
fn media_input_error(public: &'static str, error: anyhow::Error) -> anyhow::Error {
    if error
        .chain()
        .any(|cause| cause.downcast_ref::<DynamoError>().is_some())
    {
        return error;
    }
    if error.chain().any(|cause| {
        cause
            .downcast_ref::<std::io::Error>()
            .and_then(std::io::Error::raw_os_error)
            .is_some_and(|errno| matches!(errno, libc::EMFILE | libc::ENFILE | libc::ENOMEM))
    }) {
        return DynamoError::builder()
            .error_type(ErrorType::Internal)
            .message(format!(
                "Media processing exhausted frontend resources: {error:#}"
            ))
            .public_message("Frontend resources unavailable while processing media")
            .build()
            .into();
    }
    DynamoError::builder()
        .error_type(ErrorType::InvalidArgument)
        .message(format!("{public}: {error:#}"))
        .public_message(public)
        .build()
        .into()
}

/// Classify a failed [`MediaFetchClient::fetch`] with [`media_input_error`].
///
/// A `data:` URL whose base64 does not decode gets `decode_failed`: the
/// payload reached the frontend and is not valid media. Any other failure
/// gets `fetch_failed`.
fn media_fetch_error(
    fetch_failed: &'static str,
    decode_failed: &'static str,
    error: anyhow::Error,
) -> anyhow::Error {
    let bad_base64 = error
        .chain()
        .any(|cause| cause.downcast_ref::<base64::DecodeError>().is_some());
    let public = if bad_base64 {
        decode_failed
    } else {
        fetch_failed
    };
    media_input_error(public, error)
}

/// [`media_fetch_error`] for an image, with recovery advice for HTTP 403 and 404.
fn image_fetch_error(error: anyhow::Error) -> anyhow::Error {
    let cause: &(dyn std::error::Error + 'static) = error.as_ref();
    let fetch_failed = match FetchFailure::of(cause) {
        Some(FetchFailure::HttpStatus(403)) => IMAGE_FETCH_FORBIDDEN_MESSAGE,
        Some(FetchFailure::HttpStatus(404)) => IMAGE_FETCH_NOT_FOUND_MESSAGE,
        _ => IMAGE_FETCH_FAILED,
    };
    media_fetch_error(fetch_failed, IMAGE_DECODE_FAILED, error)
}

/// Whether `error` is a refusal by the media URL policy, or any other
/// `InvalidArgument` [`DynamoError`]: the request must fail with HTTP 400.
/// The other failures of a [`MediaFetchClient`] are not.
pub fn is_policy_rejection(error: &anyhow::Error) -> bool {
    error.chain().any(|cause| {
        cause
            .downcast_ref::<DynamoError>()
            .is_some_and(|err| err.error_type() == ErrorType::InvalidArgument)
    })
}

const REMOTE_URLS_DISABLED: &str = "Remote media URLs are disabled (DYN_MM_ALLOW_REMOTE_URLS=0); \
     send the media inline as a data: URL instead";

/// Give a failure of the `dynamo-multimodal` fetcher Dynamo's classification.
///
/// A policy refusal becomes an `InvalidArgument` [`DynamoError`] with the
/// crate's message ([`is_policy_rejection`]). Every other failure keeps the
/// crate's error, so its source chain still holds the HTTP status
/// ([`FetchFailure::HttpStatus`]), a `base64::DecodeError` or the
/// `std::io::Error` of a transport failure.
fn fetch_error(error: MmError) -> anyhow::Error {
    match FetchFailure::of(&error) {
        Some(FetchFailure::PolicyRefused) => policy_rejection(error.to_string()).into(),
        _ => error.into(),
    }
}

/// The `dynamo-multimodal` policy of `config`. [`MediaFetchClient::new`]
/// describes the fields that `config` does not set.
fn fetch_policy(config: &MediaFetcher) -> FetchPolicy {
    let mut policy = FetchPolicy::default();
    policy.user_agent = config.user_agent.clone();
    policy.allow_direct_ip = config.allow_direct_ip;
    policy.allow_direct_port = config.allow_direct_port;
    policy.allow_private_ips = config.allow_private_ips;
    policy.allowed_media_domains = config.allowed_media_domains.clone();
    policy.timeout = config.timeout;
    policy.max_bytes = u64::MAX;
    policy.max_data_url_bytes = usize::MAX;
    policy.env_proxy = true;
    policy
}

/// Refuse an `http(s)` URL when remote URLs are switched off
/// (`DYN_MM_ALLOW_REMOTE_URLS`), which the crate has no field for.
fn check_remote_urls(allow_remote_urls: bool, url: &url::Url) -> Result<()> {
    if !allow_remote_urls && matches!(url.scheme(), "http" | "https") {
        return Err(policy_rejection(REMOTE_URLS_DISABLED).into());
    }
    Ok(())
}

/// Check `url` against the media URL policy of `config` without resolving its
/// host: scheme, remote-URL switch, embedded credentials, IP literal, port,
/// blocked names and addresses, and the domain allowlist. A `data:` URL
/// passes. It builds no HTTP client: use it for a URL that another process
/// fetches. A [`MediaFetchClient`] of `config` enforces the same policy.
///
/// # Errors
///
/// A policy refusal ([`is_policy_rejection`]), or the crate's error for an
/// `http(s)` URL it does not read (one longer than 16 KiB).
pub fn check_media_url(config: &MediaFetcher, url: &url::Url) -> Result<()> {
    check_remote_urls(config.allow_remote_urls, url)?;
    fetch_policy(config)
        .check_url(url.as_str())
        .map_err(fetch_error)
}

/// The frontend's protected media fetcher: the `dynamo-multimodal`
/// [`MediaFetcher`](dynamo_multimodal::fetch::MediaFetcher) under the policy
/// of a [`MediaFetcher`] configuration.
///
/// The crate owns the URL policy, the blocked names and address ranges, the
/// DNS filter, redirect revalidation and the HTTP client. This type adds what
/// is Dynamo's own:
///
/// - `allow_remote_urls` (`DYN_MM_ALLOW_REMOTE_URLS`), which the crate has no
///   field for. An `http(s)` URL is refused here before the crate sees it.
/// - The error contract. A policy refusal is an `InvalidArgument`
///   [`DynamoError`], which fails the request with HTTP 400. Any other failure
///   is the crate's error with its source chain, for the caller to classify.
///
/// Build one and reuse it: it holds the connection pool. Call the async
/// methods from a Tokio runtime.
#[derive(Clone, Debug)]
pub struct MediaFetchClient {
    fetcher: dynamo_multimodal::fetch::MediaFetcher,
    allow_remote_urls: bool,
}

impl MediaFetchClient {
    /// Build the fetcher that enforces `config`.
    ///
    /// The rest of the policy is fixed here:
    ///
    /// - A download has no size cap. Dynamo never had one; the crate's 64 MiB
    ///   default is not adopted here.
    /// - A `data:` URL payload has no cap in the fetcher. The preprocessor
    ///   applies `DYN_MM_MAX_DATA_URL_MB` to the whole URL, per request.
    /// - The proxy environment variables (`HTTP_PROXY`, `HTTPS_PROXY`,
    ///   `ALL_PROXY`, `NO_PROXY`) are honored. They are read once, here.
    ///
    /// # Errors
    ///
    /// The HTTP client could not be built.
    pub fn new(config: &MediaFetcher) -> Result<Self> {
        Ok(Self {
            fetcher: dynamo_multimodal::fetch::MediaFetcher::new(fetch_policy(config))?,
            allow_remote_urls: config.allow_remote_urls,
        })
    }

    /// [`check_media_url`], then resolve a hostname and refuse it
    /// if an address it resolves to is blocked. [`fetch`](Self::fetch) runs
    /// this check itself.
    ///
    /// # Errors
    ///
    /// As [`check_media_url`]. A failed DNS lookup is not a policy
    /// refusal: it is the crate's error with the `std::io::Error` as source.
    pub async fn check_url_with_dns(&self, url: &url::Url) -> Result<()> {
        check_remote_urls(self.allow_remote_urls, url)?;
        self.fetcher
            .check_url_with_dns(url.as_str())
            .await
            .map_err(fetch_error)
    }

    /// Fetch the media at `url` into its raw bytes: the body of an `http(s)`
    /// URL, or the decoded payload of a base64 `data:` URL.
    ///
    /// The configured timeout bounds the whole call, DNS lookup and `data:`
    /// decoding included.
    ///
    /// # Errors
    ///
    /// - A policy refusal ([`is_policy_rejection`]) of the URL, of a redirect
    ///   target, or of the addresses a host resolves to. The refused
    ///   destination receives no request.
    /// - Otherwise the crate's error: a status other than 2xx
    ///   ([`FetchFailure::HttpStatus`]), an empty body, a `data:` URL that is
    ///   not base64 (`base64::DecodeError` in the source chain when the
    ///   payload does not decode), a timeout, or a DNS or transport failure
    ///   with its `std::io::Error` in the source chain.
    pub async fn fetch(&self, url: &url::Url) -> Result<Vec<u8>> {
        check_remote_urls(self.allow_remote_urls, url)?;
        self.fetcher
            .fetch(url.as_str().to_owned())
            .await
            .map_err(fetch_error)
    }

    /// Fetch at most the first `len` bytes of the `http(s)` resource at
    /// `url`, with a `Range: bytes=0-{len - 1}` request under the same policy
    /// as [`fetch`](Self::fetch).
    ///
    /// `partial` in the result tells whether the server honored the range
    /// (HTTP 206). If it did not, or sent more than the range, `bytes` still
    /// holds no more than `len` bytes and the rest is not downloaded.
    ///
    /// `timeout` replaces the configured timeout for this call, DNS lookup
    /// included. `None` keeps the configured one.
    ///
    /// # Errors
    ///
    /// As [`fetch`](Self::fetch). Also the crate's error for a `data:` URL,
    /// for a `len` of 0, and for a 206 whose `Content-Range` does not start
    /// at byte 0.
    #[cfg(feature = "mm-routing")]
    pub(crate) async fn fetch_prefix(
        &self,
        url: &url::Url,
        len: usize,
        timeout: Option<std::time::Duration>,
    ) -> Result<dynamo_multimodal::fetch::FetchedPrefix> {
        check_remote_urls(self.allow_remote_urls, url)?;
        self.fetcher
            .fetch_prefix(url.as_str(), len, timeout)
            .await
            .map_err(fetch_error)
    }
}

/// URL policy and HTTP client construction for a [`MediaFetcher`] configuration.
pub trait MediaFetcherPolicy {
    fn check_if_url_allowed(&self, url: &url::Url) -> Result<()>;

    /// Full policy check: runs `check_if_url_allowed` and, for hostname
    /// URLs, resolves DNS and checks each resulting IP against the blocked ranges.
    fn check_if_url_allowed_with_dns(
        &self,
        url: &url::Url,
    ) -> impl Future<Output = Result<()>> + Send;

    /// Build a `reqwest::Client` that enforces this fetcher's policy on every
    /// request *and* every redirect hop: blocklist DNS resolution, redirect
    /// revalidation against `check_if_url_allowed`, and the configured
    /// user-agent / timeout. Callers that want a single security contract
    /// across every outbound HTTP request in the frontend should reuse this
    /// — the connection pool stays warm and SSRF policy can't be bypassed.
    fn build_http_client(&self) -> Result<reqwest::Client>;
}

impl MediaFetcherPolicy for MediaFetcher {
    fn check_if_url_allowed(&self, url: &url::Url) -> Result<()> {
        if !matches!(url.scheme(), "http" | "https" | "data") {
            return Err(policy_rejection("Only HTTP(S) and data URLs are allowed").into());
        }

        if url.scheme() == "data" {
            return Ok(());
        }

        if !self.allow_remote_urls {
            return Err(policy_rejection(
                "Remote media URLs are disabled (DYN_MM_ALLOW_REMOTE_URLS=0); \
                 send the media inline as a data: URL instead",
            )
            .into());
        }

        let host = url
            .host()
            .ok_or_else(|| policy_rejection("URL has no host component"))?;

        if !self.allow_direct_ip && !matches!(host, url::Host::Domain(_)) {
            return Err(policy_rejection("Direct IP access is not allowed").into());
        }
        if !self.allow_direct_port && url.port().is_some() {
            return Err(policy_rejection("Direct port access is not allowed").into());
        }

        // Host-level checks: blocked hostnames and IP literals in blocked
        // ranges. DNS-resolved IPs are checked in `check_if_url_allowed_with_dns`.
        if !self.allow_private_ips {
            let ip_literal = match host {
                url::Host::Domain(domain) => {
                    let lowered = domain.trim_end_matches('.').to_ascii_lowercase();
                    if BLOCKED_HOSTS.contains(lowered.as_str()) {
                        return Err(policy_rejection(format!(
                            "Host '{domain}' is blocked (resolves to internal service)"
                        ))
                        .into());
                    }
                    None
                }
                url::Host::Ipv4(ip) => Some(IpAddr::V4(ip)),
                url::Host::Ipv6(ip) => Some(IpAddr::V6(ip)),
            };
            if let Some(ip) = ip_literal
                && is_blocked_ip(&ip)
            {
                return Err(
                    policy_rejection(format!("IP literal '{ip}' is in a blocked range")).into(),
                );
            }
        }

        if let Some(allowed_domains) = &self.allowed_media_domains
            && let Some(host_str) = url.host_str()
            && !allowed_domains.contains(host_str)
        {
            return Err(policy_rejection(format!(
                "Host '{host_str}' is not in the allowed_media_domains list"
            ))
            .into());
        }

        Ok(())
    }

    async fn check_if_url_allowed_with_dns(&self, url: &url::Url) -> Result<()> {
        self.check_if_url_allowed(url)?;

        // Only hostnames need DNS resolution; IP-literal hosts were already
        // checked against the blocklist above.
        if self.allow_private_ips || url.scheme() == "data" {
            return Ok(());
        }
        let Some(url::Host::Domain(host)) = url.host() else {
            return Ok(());
        };

        let port = url.port_or_known_default().unwrap_or(0);
        // A DNS lookup failure does not establish an SSRF policy violation.
        // Fail closed and preserve the resolver error.
        let iter = tokio::net::lookup_host((host, port))
            .await
            .map_err(|e| anyhow::anyhow!("Could not resolve host '{host}': {e}"))?;
        for sock_addr in iter {
            let ip = sock_addr.ip();
            if is_blocked_ip(&ip) {
                return Err(policy_rejection(format!(
                    "Host '{host}' resolves to blocked IP '{ip}'"
                ))
                .into());
            }
        }
        Ok(())
    }

    fn build_http_client(&self) -> Result<reqwest::Client> {
        let fetcher_for_redirects = self.clone();
        let redirect_policy = Policy::custom(move |attempt| {
            if attempt.previous().len() >= MAX_REDIRECTS {
                return attempt.error(policy_rejection(format!(
                    "too many redirects (max={MAX_REDIRECTS})"
                )));
            }
            match fetcher_for_redirects.check_if_url_allowed(attempt.url()) {
                Ok(()) => attempt.follow(),
                Err(e) => attempt.error(e),
            }
        });

        let mut builder = reqwest::Client::builder()
            .user_agent(&self.user_agent)
            .redirect(redirect_policy)
            .dns_resolver(Arc::new(BlocklistResolver {
                allow_private_ips: self.allow_private_ips,
            }));

        if let Some(timeout) = self.timeout {
            builder = builder.timeout(timeout);
        }

        Ok(builder.build()?)
    }
}

/// DNS resolver that filters out blocked IP ranges before reqwest sees them.
///
/// Attached to the shared `reqwest::Client` via `ClientBuilder::dns_resolver`.
/// reqwest calls this for every hostname it needs to resolve — including
/// redirect targets — so DNS rebinding can't slip a blocked IP past us:
/// reqwest literally never learns about the blocked addresses.
struct BlocklistResolver {
    allow_private_ips: bool,
}

impl Resolve for BlocklistResolver {
    fn resolve(&self, name: Name) -> Resolving {
        let host = name.as_str().to_string();
        let allow_private = self.allow_private_ips;
        Box::pin(async move {
            let iter = tokio::net::lookup_host((host.as_str(), 0_u16)).await?;
            let addrs: Vec<SocketAddr> = if allow_private {
                iter.collect()
            } else {
                iter.filter(|sa| !is_blocked_ip(&sa.ip())).collect()
            };
            if addrs.is_empty() {
                return Err(Box::new(policy_rejection(format!(
                    "no non-blocked addresses for host '{host}'"
                )))
                    as Box<dyn std::error::Error + Send + Sync>);
            }
            Ok(Box::new(addrs.into_iter()) as Addrs)
        })
    }
}

/// Byte-budgeted LRU of decoded + NIXL-registered media descriptors.
///
/// Capacity is denominated in bytes (raw decoded payload, derived from
/// `tensor_info.shape * dtype`). Insertion evicts oldest entries until the
/// running total fits the budget; entries larger than the whole budget are
/// inserted and immediately evicted (i.e. effectively not cached).
struct LoaderCache {
    lru: LruCache<u64, RdmaMediaDataDescriptor>,
    bytes_used: u64,
    budget_bytes: u64,
}

impl LoaderCache {
    fn new(budget_bytes: u64) -> Self {
        // `unbounded` capacity — eviction is driven by the byte budget.
        Self {
            lru: LruCache::unbounded(),
            bytes_used: 0,
            budget_bytes,
        }
    }

    fn get(&mut self, key: &u64) -> Option<RdmaMediaDataDescriptor> {
        self.lru.get(key).cloned()
    }

    fn put(&mut self, key: u64, val: RdmaMediaDataDescriptor) {
        let val_bytes = descriptor_bytes(&val);
        // Re-insert path: drop the old entry's bytes from the running total
        // before adding the new one.
        if let Some(old) = self.lru.pop(&key) {
            self.bytes_used = self.bytes_used.saturating_sub(descriptor_bytes(&old));
        }
        self.lru.put(key, val);
        self.bytes_used = self.bytes_used.saturating_add(val_bytes);
        while self.bytes_used > self.budget_bytes && !self.lru.is_empty() {
            if let Some((_, old)) = self.lru.pop_lru() {
                self.bytes_used = self.bytes_used.saturating_sub(descriptor_bytes(&old));
            } else {
                break;
            }
        }
    }

    #[cfg(all(test, feature = "testing-nixl"))]
    fn len(&self) -> usize {
        self.lru.len()
    }
}

/// Raw decoded byte size of a descriptor — what the NIXL registration holds.
/// Per-entry bookkeeping (struct fields, NIXL metadata string) is negligible
/// compared to a single decoded image.
fn descriptor_bytes(d: &RdmaMediaDataDescriptor) -> u64 {
    let elem = match d.tensor_info.dtype {
        DataType::UINT8 => 1u64,
    };
    d.tensor_info
        .shape
        .iter()
        .try_fold(1u64, |acc, &x| acc.checked_mul(x as u64))
        .unwrap_or(u64::MAX)
        .saturating_mul(elem)
}

pub(crate) struct MediaLoader {
    media_decoder: MediaDecoder,
    fetcher: MediaFetchClient,
    nixl_agent: NixlAgent,
    /// Optional byte-budgeted LRU cache of decoded + NIXL-registered media,
    /// keyed by URL hash. Each cache entry is shared via Arc; the underlying
    /// NIXL registration is kept alive as long as any clone (in cache or
    /// in-flight) holds it. Eviction just drops the cache's reference.
    /// `None` when caching is disabled (budget = 0).
    cache: Option<Arc<Mutex<LoaderCache>>>,
}

impl MediaLoader {
    fn cache_budget_bytes(value: Option<&str>) -> u64 {
        let gb = value
            .and_then(|s| s.parse::<f64>().ok())
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(0.0);
        (gb * (1024.0 * 1024.0 * 1024.0)) as u64
    }

    /// Read the cache budget (in bytes) from `DYN_MULTIMODAL_LOADER_CACHE_GB`.
    /// Value parses as a float number of gibibytes (1 GiB = 1024^3 bytes).
    /// Default `0` (disabled) — opt-in only.
    fn cache_budget_bytes_from_env() -> u64 {
        let value = std::env::var("DYN_MULTIMODAL_LOADER_CACHE_GB").ok();
        Self::cache_budget_bytes(value.as_deref())
    }

    /// Hash a URL/datauri string into a stable u64 cache key.
    fn cache_key(url: &str) -> u64 {
        let mut h = DefaultHasher::new();
        url.hash(&mut h);
        h.finish()
    }

    pub(crate) fn new(
        mut media_decoder: MediaDecoder,
        media_fetcher: Option<MediaFetcher>,
    ) -> Result<Self> {
        warn_if_unavailable_backends(&media_decoder);
        media_decoder.configure_image_decoder();

        // Fall back to env-aware defaults so `DYN_MM_ALLOW_INTERNAL=1` is
        // honored even when the caller doesn't pass an explicit fetcher.
        let media_fetcher = media_fetcher.unwrap_or_else(MediaFetcher::from_env);
        let fetcher = MediaFetchClient::new(&media_fetcher)?;

        let nixl_agent = get_nixl_agent()?;

        let cache = match Self::cache_budget_bytes_from_env() {
            0 => {
                tracing::debug!(
                    "[mm-cache] frontend media cache disabled (DYN_MULTIMODAL_LOADER_CACHE_GB=0)"
                );
                None
            }
            budget => {
                tracing::info!(
                    budget_bytes = budget,
                    "[mm-cache] frontend media cache enabled (DYN_MULTIMODAL_LOADER_CACHE_GB)"
                );
                Some(Arc::new(Mutex::new(LoaderCache::new(budget))))
            }
        };

        Ok(Self {
            media_decoder,
            fetcher,
            nixl_agent,
            cache,
        })
    }

    /// Test-only constructor that lets a unit test build a `MediaLoader` with
    /// an explicit byte budget (bypassing the env-var read in `new`).
    /// Pass 0 to disable.
    #[cfg(all(test, feature = "testing-nixl"))]
    fn with_cache_budget_bytes(
        media_decoder: MediaDecoder,
        media_fetcher: Option<MediaFetcher>,
        budget_bytes: u64,
    ) -> Result<Self> {
        let mut loader = Self::new(media_decoder, media_fetcher)?;
        loader.cache = if budget_bytes == 0 {
            None
        } else {
            Some(Arc::new(Mutex::new(LoaderCache::new(budget_bytes))))
        };
        Ok(loader)
    }

    /// Number of entries currently held in the cache (test/observability helper).
    #[cfg(all(test, feature = "testing-nixl"))]
    fn cache_len(&self) -> usize {
        self.cache.as_ref().map(|c| c.lock().len()).unwrap_or(0)
    }

    #[cfg(test)]
    async fn fetch_and_decode_media_part(
        &self,
        oai_content_part: &ChatCompletionRequestUserMessageContentPart,
        media_io_kwargs: Option<&MediaDecoder>,
    ) -> Result<RdmaMediaDataDescriptor> {
        self.fetch_and_decode_media_part_with_video_hash(oai_content_part, media_io_kwargs, false)
            .await
    }

    pub(crate) async fn fetch_and_decode_media_part_with_video_hash(
        &self,
        oai_content_part: &ChatCompletionRequestUserMessageContentPart,
        media_io_kwargs: Option<&MediaDecoder>,
        _hash_video: bool,
    ) -> Result<RdmaMediaDataDescriptor> {
        // Drain before the cache lookup: the worker also reads cached buffers, so cache
        // hits add notifications too.
        drain_nixl_notifications(&self.nixl_agent);

        // Image-only fast path: cache lookup keyed by URL/datauri string.
        // Video/audio aren't cached yet (their lifetime/content semantics
        // are different — easy to add later if profiling justifies it).
        // The cache stores the post-decode + NIXL-registered descriptor;
        // a hit short-circuits both the network fetch and the image decode.
        if let (Some(cache), ChatCompletionRequestUserMessageContentPart::ImageUrl(image_part)) =
            (self.cache.as_ref(), oai_content_part)
        {
            // media_io_kwargs is per-request and could change the decode
            // output (resize, normalisation). When it's set we skip the
            // cache to stay correct; in practice it's None on the common
            // path so the hit rate is unaffected.
            if media_io_kwargs.is_none()
                && let Some(url) = image_part.image_url.as_ref().map(|media| &media.url)
            {
                let key = Self::cache_key(url.as_str());
                if let Some(hit) = cache.lock().get(&key) {
                    tracing::debug!(url_hash = key, "[mm-cache] hit");
                    return Ok(hit);
                }
            }
        }

        // fetch the media, decode and NIXL-register
        let decoded = match oai_content_part {
            ChatCompletionRequestUserMessageContentPart::ImageUrl(image_part) => {
                let mdc_decoder = self.media_decoder.image.as_ref().ok_or_else(|| {
                    media_input_error(
                        IMAGE_UNSUPPORTED,
                        anyhow::anyhow!("Model does not support image inputs"),
                    )
                })?;

                let url = require_image_url(image_part)?;
                let bytes = self.fetcher.fetch(url).await.map_err(image_fetch_error)?;
                let data = EncodedMediaData::from_bytes(bytes);

                // Use runtime decoder if provided, with MDC limits enforced
                let decoder =
                    mdc_decoder.with_runtime(media_io_kwargs.and_then(|k| k.image.as_ref()));
                decoder
                    .decode_async(data)
                    .await
                    .map_err(|e| media_input_error(IMAGE_DECODE_FAILED, e))?
            }
            #[allow(unused_variables)]
            ChatCompletionRequestUserMessageContentPart::VideoUrl(video_part) => {
                #[cfg(not(feature = "media-ffmpeg"))]
                return Err(media_input_error(
                    VIDEO_UNSUPPORTED,
                    anyhow::anyhow!(
                        "Video decoding requires the 'media-ffmpeg' feature to be enabled"
                    ),
                ));

                #[cfg(feature = "media-ffmpeg")]
                {
                    let mdc_decoder = self.media_decoder.video.as_ref().ok_or_else(|| {
                        media_input_error(
                            VIDEO_UNSUPPORTED,
                            anyhow::anyhow!("Model does not support video inputs"),
                        )
                    })?;

                    let url = video_part
                        .video_url
                        .as_ref()
                        .map(|media| &media.url)
                        .ok_or_else(|| {
                            anyhow::anyhow!("Cannot decode a video content part without a URL")
                        })?;
                    let bytes = self.fetcher.fetch(url).await.map_err(|e| {
                        media_fetch_error(VIDEO_FETCH_FAILED, VIDEO_DECODE_FAILED, e)
                    })?;
                    let data = EncodedMediaData::from_bytes(bytes);

                    // Use runtime decoder if provided, with MDC limits enforced
                    let decoder =
                        mdc_decoder.with_runtime(media_io_kwargs.and_then(|k| k.video.as_ref()));
                    decoder
                        .decode_async_with_video_hash(data, _hash_video)
                        .await
                        .map_err(|e| media_input_error(VIDEO_DECODE_FAILED, e))?
                }
            }
            ChatCompletionRequestUserMessageContentPart::AudioUrl(_) => {
                return Err(media_input_error(
                    AUDIO_UNSUPPORTED,
                    anyhow::anyhow!("Audio decoding is not supported yet"),
                ));
            }
            _ => {
                return Err(media_input_error(
                    MEDIA_UNSUPPORTED,
                    anyhow::anyhow!("Unsupported media type"),
                ));
            }
        };

        // A NIXL registration failure is a server fault and stays a 500.
        let rdma_descriptor = decoded.into_rdma_descriptor(&self.nixl_agent)?;

        // Insert into the cache on the way out. We only cache image inputs
        // (matched in the lookup above) and only when no per-request decoder
        // override is in effect. The descriptor is `Clone` and shares the
        // underlying NIXL registration via `Arc`, so the cached entry stays
        // alive across in-flight requests; eviction just drops the cache's
        // own reference.
        if let (Some(cache), ChatCompletionRequestUserMessageContentPart::ImageUrl(image_part)) =
            (self.cache.as_ref(), oai_content_part)
            && media_io_kwargs.is_none()
            && let Some(url) = image_part.image_url.as_ref().map(|media| &media.url)
        {
            let key = Self::cache_key(url.as_str());
            let bytes = descriptor_bytes(&rdma_descriptor);
            cache.lock().put(key, rdma_descriptor.clone());
            tracing::debug!(url_hash = key, bytes, "[mm-cache] insert");
        }

        Ok(rdma_descriptor)
    }
}

#[cfg(all(test, feature = "testing-nixl"))]
mod tests {
    use super::super::rdma::DataType;
    use super::*;
    use dynamo_model_card::media_config::ImageDecoder;
    use dynamo_protocols::types::{ChatCompletionRequestMessageContentPartImage, ImageUrl};

    #[tokio::test]
    async fn test_fetch_and_decode() {
        let test_image_bytes =
            include_bytes!("../../../llm/tests/data/media/llm-optimize-deploy-graphic.png");

        let mut server = mockito::Server::new_async().await;
        let mock = server
            .mock("GET", "/llm-optimize-deploy-graphic.png")
            .with_status(200)
            .with_header("content-type", "image/png")
            .with_body(&test_image_bytes[..])
            .create_async()
            .await;

        let media_decoder = MediaDecoder {
            image: Some(ImageDecoder::default()),
            #[cfg(feature = "media-ffmpeg")]
            video: None,
            ..Default::default()
        };
        let fetcher = MediaFetcher {
            allow_direct_ip: true,
            allow_direct_port: true,
            // mockito serves on 127.0.0.1 which is in the loopback blocklist.
            allow_private_ips: true,
            ..Default::default()
        };

        let loader: MediaLoader = match MediaLoader::new(media_decoder, Some(fetcher)) {
            Ok(l) => l,
            Err(e) => {
                println!(
                    "test test_fetch_and_decode ... ignored (NIXL/UCX not available: {})",
                    e
                );
                return;
            }
        };

        let image_url = ImageUrl::from(format!("{}/llm-optimize-deploy-graphic.png", server.url()));
        let content_part = ChatCompletionRequestUserMessageContentPart::ImageUrl(
            ChatCompletionRequestMessageContentPartImage {
                image_url: Some(image_url),
                uuid: None,
            },
        );

        let result = loader
            .fetch_and_decode_media_part(&content_part, None)
            .await;

        let descriptor = match result {
            Ok(descriptor) => descriptor,
            Err(e) if e.to_string().contains("NIXL agent is not available") => {
                println!("test test_fetch_and_decode ... ignored (NIXL agent not available)");
                return;
            }
            Err(e) => panic!("Failed to fetch and decode image: {}", e),
        };
        mock.assert_async().await;
        assert_eq!(descriptor.tensor_info.dtype, DataType::UINT8);

        // Verify image dimensions: 1,999px × 1,125px (width × height)
        // Shape format is [height, width, channels]
        assert_eq!(descriptor.tensor_info.shape.len(), 3);
        assert_eq!(
            descriptor.tensor_info.shape[0], 1125,
            "Height should be 1125"
        );
        assert_eq!(
            descriptor.tensor_info.shape[1], 1999,
            "Width should be 1999"
        );
        assert_eq!(
            descriptor.tensor_info.shape[2], 4,
            "RGBA channels should be 4"
        );

        assert!(
            descriptor.source_storage.is_some(),
            "Source storage should be present"
        );
        // The wire form must keep the registration alive until the worker has read the region.
        let wire =
            dynamo_frontend_protocols::worker::decoded_media::DecodedMediaDescriptor::try_from(
                descriptor.clone(),
            )
            .unwrap();
        assert!(
            wire.source_storage.is_some(),
            "The wire descriptor should hold the source storage"
        );
        assert!(
            descriptor.source_storage.unwrap().is_registered(),
            "Source storage should be registered with NIXL"
        );
    }

    /// Unfetchable or undecodable media must be `InvalidArgument` (HTTP 400) with a fixed
    /// public message that leaks neither the URL nor the payload.
    #[tokio::test]
    async fn test_bad_media_is_invalid_argument() {
        use base64::Engine as _;
        let b64 = |bytes: &[u8]| base64::engine::general_purpose::STANDARD.encode(bytes);

        let png = include_bytes!("../../../llm/tests/data/media/llm-optimize-deploy-graphic.png");
        let truncated_png = b64(&png[..png.len() / 2]);
        let closed_port = {
            let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
            listener.local_addr().unwrap().port()
        };

        let mut cases = vec![
            ("image_url", "data:image/png;base64,".to_string()),
            (
                "image_url",
                "data:image/png;base64,!!!not-base64".to_string(),
            ),
            (
                "image_url",
                format!("data:image/png;base64,{}", b64(b"hello")),
            ),
            (
                "image_url",
                format!("data:image/png;base64,{truncated_png}"),
            ),
            ("image_url", format!("http://127.0.0.1:{closed_port}/x.png")),
        ];
        #[cfg(feature = "media-ffmpeg")]
        {
            cases.push(("video_url", "data:video/mp4;base64,".to_string()));
            // The decoder stages video bytes in a memfd. Where memfd is forbidden, that
            // host fault is a 500, so this case cannot reach the decoder.
            let options = memfile::CreateOptions::new().allow_sealing(true);
            match memfile::MemFile::create("probe", options) {
                Ok(_) => cases.push((
                    "video_url",
                    format!("data:video/mp4;base64,{}", b64(b"not a video")),
                )),
                Err(e) => {
                    println!("skipping the undecodable video case (memfd not available: {e})")
                }
            }
        }

        let media_decoder = MediaDecoder {
            image: Some(ImageDecoder::default()),
            #[cfg(feature = "media-ffmpeg")]
            video: Some(Default::default()),
            ..Default::default()
        };
        let fetcher = MediaFetcher {
            allow_direct_ip: true,
            allow_direct_port: true,
            allow_private_ips: true,
            ..Default::default()
        };
        let loader = match MediaLoader::new(media_decoder, Some(fetcher)) {
            Ok(l) => l,
            Err(e) => {
                println!(
                    "test test_bad_media_is_invalid_argument ... ignored (NIXL/UCX not available: {e})"
                );
                return;
            }
        };

        for (modality, url) in cases {
            let content_part: ChatCompletionRequestUserMessageContentPart =
                serde_json::from_value(serde_json::json!({
                    "type": modality,
                    modality: {"url": url},
                }))
                .unwrap();
            let error = loader
                .fetch_and_decode_media_part(&content_part, None)
                .await
                .expect_err("bad media must be rejected");
            let dynamo_error = error
                .chain()
                .find_map(|cause| cause.downcast_ref::<DynamoError>())
                .unwrap_or_else(|| panic!("{modality} {url:.60}: unclassified error: {error:#}"));
            assert_eq!(
                dynamo_error.error_type(),
                ErrorType::InvalidArgument,
                "{modality} {url:.60}: {error:#}"
            );
            let public = dynamo_error
                .public_message()
                .unwrap_or_else(|| panic!("{modality} {url:.60}: no public message"));
            assert!(public.contains(modality), "{public}");
            assert!(
                !public.contains("http://") && !public.contains("base64"),
                "{public}"
            );
        }
    }

    /// With the cache enabled, a second fetch of the same URL must be served
    /// from the cache: the upstream server should see exactly one GET, and
    /// the loader's `cache_len()` should reflect the inserted entry.
    #[tokio::test]
    async fn test_cache_hit_skips_second_fetch() {
        let test_image_bytes =
            include_bytes!("../../../llm/tests/data/media/llm-optimize-deploy-graphic.png");

        let mut server = mockito::Server::new_async().await;
        // Expect EXACTLY one GET; if the cache misses on the second call this
        // assertion will fail because mockito will see a second hit.
        let mock = server
            .mock("GET", "/cache-image.png")
            .with_status(200)
            .with_header("content-type", "image/png")
            .with_body(&test_image_bytes[..])
            .expect(1)
            .create_async()
            .await;

        let media_decoder = MediaDecoder {
            image: Some(ImageDecoder::default()),
            #[cfg(feature = "media-ffmpeg")]
            video: None,
            ..Default::default()
        };
        let fetcher = MediaFetcher {
            allow_direct_ip: true,
            allow_direct_port: true,
            allow_private_ips: true,
            ..Default::default()
        };

        // Budget = 100 MB — comfortably fits one ~9 MB decoded image (1125x1999x4
        // RGBA = 8.57 MB). We're not exercising eviction here, just the hit path.
        let loader = match MediaLoader::with_cache_budget_bytes(
            media_decoder,
            Some(fetcher),
            100 * 1024 * 1024,
        ) {
            Ok(l) => l,
            Err(e) => {
                println!("test_cache_hit_skips_second_fetch ... ignored ({})", e);
                return;
            }
        };

        assert_eq!(loader.cache_len(), 0, "cache should start empty");

        let url_string = format!("{}/cache-image.png", server.url());
        let image_url = ImageUrl::from(url_string);
        let content_part = ChatCompletionRequestUserMessageContentPart::ImageUrl(
            ChatCompletionRequestMessageContentPartImage {
                image_url: Some(image_url),
                uuid: None,
            },
        );

        // First call — populates cache.
        let first = match loader
            .fetch_and_decode_media_part(&content_part, None)
            .await
        {
            Ok(d) => d,
            Err(e) if e.to_string().contains("NIXL agent is not available") => {
                println!("test_cache_hit_skips_second_fetch ... ignored (NIXL not available)");
                return;
            }
            Err(e) => panic!("first fetch failed: {}", e),
        };
        assert_eq!(loader.cache_len(), 1, "cache should hold one entry");

        // Second call — must be served from cache (no second mock hit).
        let second = loader
            .fetch_and_decode_media_part(&content_part, None)
            .await
            .expect("second fetch should hit cache");

        // Both descriptors should reference the same NIXL-registered storage
        // (cloned `Arc` under the hood — same pointer).
        match (&first.source_storage, &second.source_storage) {
            (Some(a), Some(b)) => assert!(
                Arc::ptr_eq(a, b),
                "cache hit should return the same Arc'd source_storage"
            ),
            _ => panic!("source_storage missing from one of the descriptors"),
        }

        // Mockito asserts exactly-one GET — fails the test if we hit twice.
        mock.assert_async().await;
    }

    /// Cache byte budget is enforced: with a budget that fits exactly two
    /// decoded images, inserting a third evicts the least-recently-used
    /// entry, and re-fetching the evicted entry triggers a real network call
    /// (proving the entry actually left the cache rather than silently
    /// lingering).
    #[tokio::test]
    async fn test_cache_budget_lru_eviction() {
        let test_image_bytes =
            include_bytes!("../../../llm/tests/data/media/llm-optimize-deploy-graphic.png");

        let mut server = mockito::Server::new_async().await;
        // /a.png expects 2 hits: (i) cold insert, (ii) re-fetch after C
        // evicts A. /b.png expects 1: cold insert + a re-fetch served from
        // cache. /c.png expects 1: cold insert (it stays in cache too).
        let mock_a = server
            .mock("GET", "/a.png")
            .with_status(200)
            .with_header("content-type", "image/png")
            .with_body(&test_image_bytes[..])
            .expect(2)
            .create_async()
            .await;
        let mock_b = server
            .mock("GET", "/b.png")
            .with_status(200)
            .with_header("content-type", "image/png")
            .with_body(&test_image_bytes[..])
            .expect(1)
            .create_async()
            .await;
        let mock_c = server
            .mock("GET", "/c.png")
            .with_status(200)
            .with_header("content-type", "image/png")
            .with_body(&test_image_bytes[..])
            .expect(1)
            .create_async()
            .await;

        let media_decoder = MediaDecoder {
            image: Some(ImageDecoder::default()),
            #[cfg(feature = "media-ffmpeg")]
            video: None,
            ..Default::default()
        };
        let fetcher = MediaFetcher {
            allow_direct_ip: true,
            allow_direct_port: true,
            allow_private_ips: true,
            ..Default::default()
        };

        // Single decoded image is ~8.57 MB (1125x1999x4 RGBA). Budget = 18 MB
        // accommodates exactly 2 entries; inserting a 3rd forces an eviction.
        let loader = match MediaLoader::with_cache_budget_bytes(
            media_decoder,
            Some(fetcher),
            18 * 1024 * 1024,
        ) {
            Ok(l) => l,
            Err(e) => {
                println!("test_cache_budget_lru_eviction ... ignored ({})", e);
                return;
            }
        };

        let make_part = |path: &str| {
            let image_url = ImageUrl::from(format!("{}{}", server.url(), path));
            ChatCompletionRequestUserMessageContentPart::ImageUrl(
                ChatCompletionRequestMessageContentPartImage {
                    image_url: Some(image_url),
                    uuid: None,
                },
            )
        };

        let part_a = make_part("/a.png");
        let part_b = make_part("/b.png");
        let part_c = make_part("/c.png");

        // Cold-fetch A and B (cache: [B, A], B is MRU).
        for (label, part) in [("a", &part_a), ("b", &part_b)] {
            match loader.fetch_and_decode_media_part(part, None).await {
                Ok(_) => {}
                Err(e) if e.to_string().contains("NIXL agent is not available") => {
                    println!(
                        "test_cache_budget_lru_eviction ... ignored (NIXL not available, fetch={})",
                        label
                    );
                    return;
                }
                Err(e) => panic!("fetch {} failed: {}", label, e),
            }
        }
        assert_eq!(loader.cache_len(), 2);

        // Touch B to make it the LRU front; A becomes the eviction target
        // when the next insert lands. mock_b expects 1 total hit, so this
        // must be served from cache.
        loader
            .fetch_and_decode_media_part(&part_b, None)
            .await
            .expect("b re-fetch should hit cache");

        // Cold-fetch C → cache is full, evict A (LRU), now cache = {C, B}.
        loader
            .fetch_and_decode_media_part(&part_c, None)
            .await
            .expect("c cold fetch should succeed");
        assert_eq!(loader.cache_len(), 2);

        // Re-fetching A should miss the cache (A was evicted), triggering a
        // second network GET — matched by mock_a.expect(2).
        loader
            .fetch_and_decode_media_part(&part_a, None)
            .await
            .expect("a re-fetch after eviction should succeed");
        assert_eq!(loader.cache_len(), 2);

        mock_a.assert_async().await;
        mock_b.assert_async().await;
        mock_c.assert_async().await;
    }
}

#[cfg(test)]
mod tests_non_nixl {
    use super::*;
    use std::time::Duration;

    fn assert_invalid_argument_in_chain(error: &(dyn std::error::Error + 'static)) {
        let mut current = Some(error);
        while let Some(cause) = current {
            if let Some(dynamo_error) = cause.downcast_ref::<DynamoError>()
                && dynamo_error.error_type() == ErrorType::InvalidArgument
            {
                return;
            }
            current = cause.source();
        }
        panic!("error chain did not contain InvalidArgument: {error}");
    }

    /// Reads the request head so the test server never closes with unread
    /// request bytes, which would reset the connection instead of closing it.
    async fn read_request_head(connection: &mut tokio::net::TcpStream) -> String {
        use tokio::io::AsyncReadExt;

        let mut request = Vec::new();
        let mut buf = [0u8; 1024];
        while !request.windows(4).any(|window| window == b"\r\n\r\n") {
            let n = connection.read(&mut buf).await.unwrap();
            if n == 0 {
                break;
            }
            request.extend_from_slice(&buf[..n]);
        }
        String::from_utf8_lossy(&request).into_owned()
    }

    /// Serves `respond(request head)` as a raw HTTP response to every
    /// connection on a loopback port. Returns the port and the request heads
    /// in the order they arrived.
    async fn serve(
        respond: impl Fn(&str) -> String + Send + 'static,
    ) -> (u16, Arc<Mutex<Vec<String>>>) {
        use tokio::io::AsyncWriteExt;

        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0))
            .await
            .unwrap();
        let port = listener.local_addr().unwrap().port();
        let heads = Arc::new(Mutex::new(Vec::new()));
        let seen = Arc::clone(&heads);
        tokio::spawn(async move {
            while let Ok((mut connection, _)) = listener.accept().await {
                let head = read_request_head(&mut connection).await;
                let response = respond(&head);
                seen.lock().push(head);
                let _ = connection.write_all(response.as_bytes()).await;
                let _ = connection.shutdown().await;
            }
        });
        (port, heads)
    }

    /// A raw HTTP response. `headers` is empty or lines that each end in CRLF.
    fn response(status: &str, headers: &str, body: &str) -> String {
        format!(
            "HTTP/1.1 {status}\r\n{headers}Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        )
    }

    fn client(config: MediaFetcher) -> MediaFetchClient {
        MediaFetchClient::new(&config).unwrap()
    }

    /// Settings that allow the loopback test servers.
    fn internal() -> MediaFetcher {
        MediaFetcher {
            allow_direct_ip: true,
            allow_direct_port: true,
            allow_private_ips: true,
            ..Default::default()
        }
    }

    /// A fetcher that may reach the loopback test servers.
    fn internal_client() -> MediaFetchClient {
        client(internal())
    }

    fn parse(url: &str) -> url::Url {
        url::Url::parse(url).unwrap()
    }

    /// The type and public message of a failure that the loader classified.
    fn classified(error: &anyhow::Error) -> (ErrorType, &str) {
        let error = error
            .downcast_ref::<DynamoError>()
            .unwrap_or_else(|| panic!("unclassified error: {error:#}"));
        (
            error.error_type(),
            error.public_message().expect("a public message"),
        )
    }

    #[test]
    fn media_input_error_keeps_classified_errors() {
        let host_fault: anyhow::Error = DynamoError::builder()
            .error_type(ErrorType::Internal)
            .message("memfd failed")
            .build()
            .into();
        let passed = media_input_error(IMAGE_DECODE_FAILED, host_fault);
        let passed = image_fetch_error(passed);
        let dynamo_error = passed
            .downcast_ref::<DynamoError>()
            .expect("classified error passes through");
        assert_eq!(dynamo_error.error_type(), ErrorType::Internal);
    }

    #[tokio::test]
    async fn image_fetch_errors_are_bad_requests_with_safe_recovery_message() {
        let mut server = mockito::Server::new_async().await;
        let client = internal_client();
        for status in [403, 404] {
            let origin = server
                .mock("GET", "/image?token=SECRET")
                .with_status(status)
                .with_body("private origin response")
                .create_async()
                .await;
            let url = format!("{}/image?token=SECRET", server.url())
                .parse()
                .unwrap();
            let error = client
                .fetch(&url)
                .await
                .expect_err("origin refused the image");
            let error = image_fetch_error(error);
            let error = error.downcast_ref::<DynamoError>().unwrap();
            assert_eq!(error.error_type(), ErrorType::InvalidArgument);
            let public = error.public_message().unwrap();
            assert!(public.starts_with(&format!("Image download returned HTTP {status}.")));
            assert!(public.contains("resend the image data before retrying"));
            assert!(!public.contains("SECRET"));
            assert!(!public.contains("private origin response"));
            origin.assert_async().await;
        }
    }

    #[rstest::rstest]
    #[case(libc::EMFILE, ErrorType::Internal)]
    #[case(libc::ENFILE, ErrorType::Internal)]
    #[case(libc::ENOMEM, ErrorType::Internal)]
    #[case(libc::ECONNREFUSED, ErrorType::InvalidArgument)]
    fn media_fetch_preserves_resource_failures(#[case] errno: i32, #[case] expected: ErrorType) {
        #[derive(Debug, thiserror::Error)]
        #[error("connection failed")]
        struct ConnectionFailed(#[source] std::io::Error);

        // The fetcher takes no resolver, so a test cannot make it fail with a chosen
        // OS error. Build the errors it returns instead: the OS error is the source
        // of a failed DNS lookup, and is deeper in the chain of a transport failure
        // (`test_transport_failure_is_not_a_policy_rejection` reads a real one).
        let os_error = || std::io::Error::from_raw_os_error(errno);
        let lookup = MmError::internal_with_source("could not resolve host 'secret'", os_error());
        let transport = MmError::internal_with_source(
            "media fetch failed for token=secret",
            ConnectionFailed(os_error()),
        );
        for error in [lookup, transport] {
            let error = image_fetch_error(fetch_error(error));
            let classified = error.downcast_ref::<DynamoError>().unwrap();
            assert_eq!(classified.error_type(), expected);
            assert!(!classified.public_message().unwrap().contains("secret"));
        }
    }

    #[cfg(feature = "media-ffmpeg")]
    #[test]
    fn test_truncated_webm_is_invalid_argument() {
        // A WebM EBML header followed by a damaged segment and a truncated Info
        // element. Matroska resync finds Info, then returns EIO on premature EOF.
        let bytes =
            b"\x1a\x45\xdf\xa3\x87\x42\x82\x84webm\x00\x15\x49\xa9\x66\x8c\x2a\xd7\xb1\x88\x00";
        let decoder = dynamo_model_card::media_config::VideoDecoder::default();
        let error = decoder
            .decode(EncodedMediaData::from_bytes(bytes.to_vec()))
            .expect_err("truncated WebM must fail to decode");
        assert!(
            error
                .to_string()
                .contains(&ffmpeg_next::Error::Other { errno: libc::EIO }.to_string()),
            "expected the Matroska premature-EOF error: {error:#}"
        );
        let error = media_input_error(VIDEO_DECODE_FAILED, error);
        assert_invalid_argument_in_chain(error.as_ref());
        let classified = error.downcast_ref::<DynamoError>().unwrap();
        assert_eq!(classified.public_message(), Some(VIDEO_DECODE_FAILED));
    }

    #[test]
    fn max_data_url_bytes_reads_env_and_ignores_bad_values() {
        const DEFAULT: usize = 16 * 1024 * 1024;
        temp_env::with_var(MAX_DATA_URL_MB_ENV, None::<&str>, || {
            assert_eq!(max_data_url_bytes(), DEFAULT);
        });
        temp_env::with_var(MAX_DATA_URL_MB_ENV, Some(" 2 "), || {
            assert_eq!(max_data_url_bytes(), 2 * 1024 * 1024);
        });
        for raw in ["", "abc", "1.5", "0", "-1"] {
            temp_env::with_var(MAX_DATA_URL_MB_ENV, Some(raw), || {
                assert_eq!(max_data_url_bytes(), DEFAULT, "{raw:?}");
            });
        }
    }

    #[test]
    fn test_cache_key_is_stable_per_url() {
        // Same URL → same key, every time. Different URLs → different keys.
        let u1 = "http://images.example.com/a.png";
        let u2 = "http://images.example.com/b.png";

        assert_eq!(MediaLoader::cache_key(u1), MediaLoader::cache_key(u1));
        assert_ne!(MediaLoader::cache_key(u1), MediaLoader::cache_key(u2));

        // Datauri strings produce stable keys too — these get long, the hash
        // collapses them to a u64 deterministically.
        let datauri = "data:image/png;base64,iVBORw0KGgoAAAA...".to_string();
        assert_eq!(
            MediaLoader::cache_key(&datauri),
            MediaLoader::cache_key(&datauri)
        );
    }

    #[test]
    fn test_cache_budget_from_env_default_zero() {
        const GIB: u64 = 1024 * 1024 * 1024;
        assert_eq!(MediaLoader::cache_budget_bytes(None), 0);
        assert_eq!(MediaLoader::cache_budget_bytes(Some("1")), GIB);

        // Fractional GB are honoured (lets users set, e.g., 0.5 for 512 MiB).
        assert_eq!(MediaLoader::cache_budget_bytes(Some("0.5")), GIB / 2);
        assert_eq!(
            MediaLoader::cache_budget_bytes(Some("not-a-number")),
            0,
            "non-numeric value should fall back to 0"
        );

        // Negative values are rejected (treated as 0).
        assert_eq!(MediaLoader::cache_budget_bytes(Some("-1")), 0);
    }

    #[test]
    fn test_direct_ip_blocked() {
        let policy = MediaFetcher {
            allow_direct_ip: false,
            ..Default::default()
        };

        let url = url::Url::parse("http://192.168.1.1/image.jpg").unwrap();
        let error = check_media_url(&policy, &url).unwrap_err();
        assert_invalid_argument_in_chain(error.as_ref());
        assert!(
            error
                .to_string()
                .contains("Direct IP access is not allowed")
        );
    }

    #[test]
    fn test_remote_urls_blocked_when_disabled() {
        let policy = MediaFetcher {
            allow_direct_ip: true,
            allow_direct_port: true,
            allow_private_ips: true,
            allow_remote_urls: false,
            ..Default::default()
        };

        for raw in [
            "https://example.com/image.jpg",
            "http://example.com/image.jpg",
        ] {
            let url = url::Url::parse(raw).unwrap();
            let error = check_media_url(&policy, &url).unwrap_err();
            assert_invalid_argument_in_chain(error.as_ref());
            assert!(error.to_string().contains("DYN_MM_ALLOW_REMOTE_URLS=0"));
        }

        let data_url = url::Url::parse("data:image/png;base64,dGVzdA==").unwrap();
        assert!(check_media_url(&policy, &data_url).is_ok());
    }

    #[test]
    fn test_direct_port_blocked() {
        let policy = MediaFetcher {
            allow_direct_port: false,
            ..Default::default()
        };

        let url = url::Url::parse("http://example.com:8080/image.jpg").unwrap();
        let error = check_media_url(&policy, &url).unwrap_err();
        assert_invalid_argument_in_chain(error.as_ref());
        assert!(
            error
                .to_string()
                .contains("Direct port access is not allowed")
        );
    }

    #[test]
    fn test_domain_allowlist() {
        let mut allowed_domains = HashSet::new();
        allowed_domains.insert("trusted.com".to_string());
        allowed_domains.insert("example.com".to_string());

        let policy = MediaFetcher {
            allowed_media_domains: Some(allowed_domains),
            ..Default::default()
        };

        // Allowed domain should pass
        let url = url::Url::parse("https://trusted.com/image.jpg").unwrap();
        assert!(check_media_url(&policy, &url).is_ok());

        // Disallowed domain should fail
        let url = url::Url::parse("https://untrusted.com/image.jpg").unwrap();
        let error = check_media_url(&policy, &url).unwrap_err();
        assert_invalid_argument_in_chain(error.as_ref());
        assert!(error.to_string().contains("allowed_media_domains"));
    }

    #[test]
    fn test_is_blocked_ip_ranges() {
        use dynamo_multimodal::fetch::is_blocked_ip;

        for ip in [
            "127.0.0.1",
            "10.0.0.1",
            "172.16.5.5",
            "192.168.1.1",
            "169.254.169.254", // AWS metadata
            "100.64.0.1",      // CGNAT
            "::1",
            "fe80::1",
            "fc00::1",
        ] {
            let addr: IpAddr = ip.parse().unwrap();
            assert!(is_blocked_ip(&addr), "{ip} should be blocked");
        }

        // Public IPs should pass.
        for ip in ["8.8.8.8", "1.1.1.1", "2606:4700:4700::1111"] {
            let addr: IpAddr = ip.parse().unwrap();
            assert!(!is_blocked_ip(&addr), "{ip} should not be blocked");
        }
    }

    #[test]
    fn test_non_http_schemes_are_policy_rejections() {
        let policy = MediaFetcher::default();
        for scheme in ["file", "ftp"] {
            let url = url::Url::parse(&format!("{scheme}://example.com/x")).unwrap();
            let error = check_media_url(&policy, &url).unwrap_err();
            assert_invalid_argument_in_chain(error.as_ref());
        }
    }

    #[test]
    fn test_blocked_ip_literal_rejected_even_when_direct_ip_allowed() {
        // allow_direct_ip=true lets IP-literal URLs through the early check,
        // but the RFC-range blocklist must still reject cloud-metadata IPs.
        let policy = MediaFetcher {
            allow_direct_ip: true,
            ..Default::default()
        };

        let url = url::Url::parse("http://169.254.169.254/latest/meta-data/").unwrap();
        let error = check_media_url(&policy, &url).unwrap_err();
        assert_invalid_argument_in_chain(error.as_ref());
        assert!(error.to_string().contains("is in a blocked range"));
    }

    #[test]
    fn test_blocked_hostname_rejected() {
        let policy = MediaFetcher::default();
        for host in [
            "localhost",
            "metadata.google.internal",
            "kubernetes.default.svc",
        ] {
            let url = url::Url::parse(&format!("https://{host}/x")).unwrap();
            let error = check_media_url(&policy, &url).unwrap_err();
            assert_invalid_argument_in_chain(error.as_ref());
            assert!(
                error.to_string().contains("blocked"),
                "{host} error should mention 'blocked'"
            );
        }
    }

    #[test]
    fn test_allow_private_ips_bypasses_blocklist() {
        // allow_private_ips=true is the escape hatch for on-prem / dev envs.
        let policy = MediaFetcher {
            allow_direct_ip: true,
            allow_private_ips: true,
            ..Default::default()
        };

        // Both an IP literal in a blocked range and a blocked hostname
        // should pass when the opt-in flag is set.
        assert!(check_media_url(&policy, &url::Url::parse("http://10.0.0.5/x").unwrap()).is_ok());
        assert!(check_media_url(&policy, &url::Url::parse("https://localhost/x").unwrap()).is_ok());
    }

    #[test]
    fn test_hostname_blocklist_case_insensitive() {
        let policy = MediaFetcher::default();
        let url = url::Url::parse("https://Metadata.Google.Internal/x").unwrap();
        let error = check_media_url(&policy, &url).unwrap_err();
        assert_invalid_argument_in_chain(error.as_ref());
    }

    #[test]
    fn test_hostname_blocklist_strips_trailing_dot() {
        // FQDN form with a trailing dot must still match the blocklist;
        // `metadata.google.internal.` resolves to the same host as
        // `metadata.google.internal` at the DNS layer.
        let policy = MediaFetcher::default();
        let url = url::Url::parse("https://metadata.google.internal./x").unwrap();
        let error = check_media_url(&policy, &url).unwrap_err();
        assert_invalid_argument_in_chain(error.as_ref());
    }

    #[tokio::test]
    async fn test_check_with_dns_data_url_skips_resolution() {
        // data: URLs never touch the network, so the async path must early-return.
        let fetcher = client(MediaFetcher::default());
        let url = url::Url::parse("data:image/png;base64,iVBORw0KGgoAAAA=").unwrap();
        fetcher.check_url_with_dns(&url).await.unwrap();
    }

    #[tokio::test]
    async fn test_check_with_dns_public_ip_literal_passes() {
        // IP literals were already checked by the sync pass; async path is a no-op.
        let fetcher = client(MediaFetcher {
            allow_direct_ip: true,
            ..Default::default()
        });
        let url = url::Url::parse("https://8.8.8.8/x").unwrap();
        fetcher.check_url_with_dns(&url).await.unwrap();
    }

    #[tokio::test]
    async fn test_check_with_dns_blocked_hostname_fails_before_resolution() {
        // The sync hostname-blocklist check fires before we attempt any DNS.
        let fetcher = client(MediaFetcher::default());
        let url = url::Url::parse("https://localhost/x").unwrap();
        let error = fetcher.check_url_with_dns(&url).await.unwrap_err();
        assert_invalid_argument_in_chain(error.as_ref());
    }

    #[tokio::test]
    async fn test_redirect_to_blocked_target_is_terminal_and_makes_no_connection() {
        use tokio::io::AsyncWriteExt;

        let target = tokio::net::TcpListener::bind(("127.0.0.1", 0))
            .await
            .unwrap();
        let target_port = target.local_addr().unwrap().port();
        let source = tokio::net::TcpListener::bind(("127.0.0.1", 0))
            .await
            .unwrap();
        let source_port = source.local_addr().unwrap().port();
        let source_task = tokio::spawn(async move {
            let (mut connection, _) = source.accept().await.unwrap();
            read_request_head(&mut connection).await;
            let response = format!(
                "HTTP/1.1 302 Found\r\nLocation: http://localhost:{target_port}/private\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
            );
            connection.write_all(response.as_bytes()).await.unwrap();
        });

        let fetcher = client(MediaFetcher {
            // The fetcher checks the source URL too, so the loopback source
            // must be allowed. The allowlist then refuses the redirect target,
            // which is the redirect verdict under test.
            allow_direct_ip: true,
            allow_direct_port: true,
            allow_private_ips: true,
            allowed_media_domains: Some(HashSet::from(["127.0.0.1".to_string()])),
            ..Default::default()
        });
        let error = fetcher
            .fetch(&parse(&format!("http://127.0.0.1:{source_port}/redirect")))
            .await
            .expect_err("redirect to a host off the allowlist must be rejected");
        source_task.await.unwrap();

        assert_invalid_argument_in_chain(error.as_ref());
        assert!(
            tokio::time::timeout(Duration::from_millis(50), target.accept())
                .await
                .is_err(),
            "redirect target unexpectedly received a connection"
        );
    }

    #[tokio::test]
    async fn test_redirect_limit_is_a_policy_rejection() {
        use tokio::io::AsyncWriteExt;

        let source = tokio::net::TcpListener::bind(("127.0.0.1", 0))
            .await
            .unwrap();
        let source_port = source.local_addr().unwrap().port();
        let source_task = tokio::spawn(async move {
            loop {
                let (mut connection, _) = source.accept().await.unwrap();
                read_request_head(&mut connection).await;
                let response = format!(
                    "HTTP/1.1 302 Found\r\nLocation: http://127.0.0.1:{source_port}/next\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                );
                connection.write_all(response.as_bytes()).await.unwrap();
            }
        });

        let error = internal_client()
            .fetch(&parse(&format!("http://127.0.0.1:{source_port}/redirect")))
            .await
            .expect_err("redirect limit must stop the request");
        source_task.abort();
        assert!(source_task.await.unwrap_err().is_cancelled());

        assert_invalid_argument_in_chain(error.as_ref());
    }

    #[tokio::test]
    async fn test_transport_failure_is_not_a_policy_rejection() {
        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0))
            .await
            .unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);

        let error = internal_client()
            .fetch(&parse(&format!("http://127.0.0.1:{port}/unavailable")))
            .await
            .expect_err("closed test port must reject the connection");

        assert!(!is_policy_rejection(&error));
        // The OS error is still in the chain, where `media_input_error` looks
        // for a file-descriptor or memory failure.
        assert!(
            error.chain().any(|cause| cause
                .downcast_ref::<std::io::Error>()
                .and_then(std::io::Error::raw_os_error)
                == Some(libc::ECONNREFUSED)),
            "{error:#}"
        );
        let error = image_fetch_error(error);
        assert_eq!(
            classified(&error),
            (ErrorType::InvalidArgument, IMAGE_FETCH_FAILED)
        );
    }

    /// The URL check refuses a blocked hostname before any lookup. The filter
    /// on the addresses a connection resolves is tested in `dynamo-multimodal`:
    /// this fetcher has no entry point that skips the URL check.
    #[tokio::test]
    async fn test_blocked_hostname_fetch_is_terminal_and_makes_no_connection() {
        let target = tokio::net::TcpListener::bind(("127.0.0.1", 0))
            .await
            .unwrap();
        let target_port = target.local_addr().unwrap().port();
        let fetcher = client(MediaFetcher {
            allow_direct_port: true,
            ..Default::default()
        });

        let error = fetcher
            .fetch(&parse(&format!("http://localhost:{target_port}/private")))
            .await
            .expect_err("localhost must be rejected");

        assert_invalid_argument_in_chain(error.as_ref());
        assert!(
            tokio::time::timeout(Duration::from_millis(50), target.accept())
                .await
                .is_err(),
            "blocked target unexpectedly received a connection"
        );
    }

    #[tokio::test]
    async fn test_from_base64() {
        // Simple base64 encoded "test" string: dGVzdA==
        let data_url = url::Url::parse("data:text/plain;base64,dGVzdA==").unwrap();
        let bytes = client(MediaFetcher::default())
            .fetch(&data_url)
            .await
            .unwrap();
        assert_eq!(bytes, b"test");
    }

    #[tokio::test]
    async fn test_from_empty_base64() {
        let data_url = url::Url::parse("data:text/plain;base64,").unwrap();
        let result = client(MediaFetcher::default()).fetch(&data_url).await;
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn test_from_invalid_base64() {
        let data_url = url::Url::parse("data:invalid").unwrap();
        let result = client(MediaFetcher::default()).fetch(&data_url).await;
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn test_from_url_http() {
        let mut server = mockito::Server::new_async().await;
        let mock = server
            .mock("GET", "/image.png")
            .with_status(200)
            .with_body(b"test data")
            .create_async()
            .await;

        let url = url::Url::parse(&format!("{}/image.png", server.url())).unwrap();
        let bytes = internal_client().fetch(&url).await.unwrap();
        assert_eq!(bytes, b"test data");

        mock.assert_async().await;
    }

    #[tokio::test]
    async fn test_from_url_http_404() {
        let mut server = mockito::Server::new_async().await;
        let mock = server
            .mock("GET", "/image.png")
            .with_status(404)
            .create_async()
            .await;

        let url = url::Url::parse(&format!("{}/image.png", server.url())).unwrap();
        let result = internal_client().fetch(&url).await;
        assert!(result.is_err());

        mock.assert_async().await;
    }

    #[tokio::test]
    async fn test_from_unsupported_scheme() {
        let ftp_url = url::Url::parse("ftp://example.com/image.png").unwrap();
        let error = client(MediaFetcher::default())
            .fetch(&ftp_url)
            .await
            .unwrap_err();
        assert!(is_policy_rejection(&error));
        assert!(
            error
                .to_string()
                .contains("Only HTTP(S) and data URLs are allowed")
        );
    }

    /// The fetcher's policy is the configuration plus three fixed choices: no
    /// download cap, no `data:` payload cap, and the environment's proxies.
    #[test]
    fn test_fetch_policy_comes_from_the_config() {
        let config = MediaFetcher {
            user_agent: "media-test/1".to_string(),
            allow_direct_ip: true,
            allow_direct_port: true,
            allow_private_ips: true,
            allowed_media_domains: Some(HashSet::from(["example.com".to_string()])),
            timeout: Some(Duration::from_secs(7)),
            allow_remote_urls: false,
        };
        let fetcher = client(config.clone());
        let policy = fetcher.fetcher.policy();
        assert_eq!(policy.user_agent, config.user_agent);
        assert!(policy.allow_direct_ip && policy.allow_direct_port && policy.allow_private_ips);
        assert_eq!(policy.allowed_media_domains, config.allowed_media_domains);
        assert_eq!(policy.timeout, config.timeout);
        assert_eq!(policy.max_bytes, u64::MAX);
        assert_eq!(policy.max_data_url_bytes, usize::MAX);
        assert!(policy.env_proxy);
        assert!(policy.proxy.is_none());
        assert!(!fetcher.allow_remote_urls);
        // The check without a fetcher has the same policy.
        assert_eq!(
            format!("{:?}", fetch_policy(&config)),
            format!("{policy:?}")
        );

        let fetcher = client(MediaFetcher::default());
        let policy = fetcher.fetcher.policy();
        assert_eq!(policy.user_agent, "dynamo-ai/dynamo");
        assert!(!policy.allow_direct_ip && !policy.allow_direct_port && !policy.allow_private_ips);
        assert_eq!(policy.allowed_media_domains, None);
        assert_eq!(policy.timeout, Some(Duration::from_secs(30)));
        assert!(fetcher.allow_remote_urls);
    }

    /// `DYN_MM_ALLOW_REMOTE_URLS=0` stops a fetch before any connection and
    /// leaves `data:` URLs alone.
    #[tokio::test]
    async fn test_remote_urls_switch_applies_to_fetch() {
        let (port, heads) = serve(|_| response("200 OK", "", "media")).await;
        let fetcher = client(MediaFetcher {
            allow_direct_ip: true,
            allow_direct_port: true,
            allow_private_ips: true,
            allow_remote_urls: false,
            ..Default::default()
        });

        let url = parse(&format!("http://127.0.0.1:{port}/image.png"));
        for error in [
            fetcher.fetch(&url).await.unwrap_err(),
            fetcher.check_url_with_dns(&url).await.unwrap_err(),
        ] {
            assert!(is_policy_rejection(&error));
            assert!(error.to_string().contains("DYN_MM_ALLOW_REMOTE_URLS=0"));
        }
        assert!(heads.lock().is_empty());

        let data_url = parse("data:image/png;base64,dGVzdA==");
        assert_eq!(fetcher.fetch(&data_url).await.unwrap(), b"test");
    }

    /// The Python workers check the media URLs that the frontend passes on
    /// (`components/src/dynamo/common/http/url_validator.py`). Their
    /// blocklists copy the ones of `dynamo-multimodal`, so that the frontend
    /// and the workers refuse the same destinations.
    ///
    /// The crate does not export its lists, so this compares verdicts, in
    /// both directions: the crate must block a probe if and only if the
    /// Python lists do. The probes are the Python entries and their near
    /// misses, and the first address of every /16. A range or a name that
    /// only the crate blocks is found only when a probe is in it.
    #[test]
    fn test_python_worker_blocklists_agree_with_the_crate() {
        use dynamo_multimodal::fetch::is_blocked_ip;
        use std::net::{Ipv4Addr, Ipv6Addr};

        /// The string literals of the Python assignment to `name`.
        fn python_strings<'a>(source: &'a str, name: &str) -> Vec<&'a str> {
            let start = source
                .find(&format!("\n{name}:"))
                .unwrap_or_else(|| panic!("{name} is not assigned in url_validator.py"));
            let block = &source[start..];
            let block = &block[..block.find("\n)\n").expect("the assignment ends")];
            let strings: Vec<&str> = block.split('"').skip(1).step_by(2).collect();
            assert!(!strings.is_empty(), "{name} holds no string literal");
            strings
        }

        /// The address before (`step` -1) or after (`step` 1) `ip`, if any.
        fn next_to(ip: IpAddr, step: i8) -> Option<IpAddr> {
            Some(match ip {
                IpAddr::V4(ip) => {
                    Ipv4Addr::from(u32::from(ip).checked_add_signed(step.into())?).into()
                }
                IpAddr::V6(ip) => {
                    Ipv6Addr::from(u128::from(ip).checked_add_signed(step.into())?).into()
                }
            })
        }

        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../components/src/dynamo/common/http/url_validator.py"
        );
        let source = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));

        let networks: Vec<ipnet::IpNet> = python_strings(&source, "_BLOCKED_IP_NETWORKS")
            .into_iter()
            .map(|network| network.parse().expect(network))
            .collect();
        let mut addresses = Vec::new();
        for network in &networks {
            // Both ends of the network, and the address on either side of it.
            let (first, last) = (network.network(), network.broadcast());
            addresses.extend([first, last]);
            addresses.extend(next_to(first, -1));
            addresses.extend(next_to(last, 1));
        }
        for high in 0..=u16::MAX {
            addresses.push(Ipv4Addr::from(u32::from(high) << 16).into());
            addresses.push(Ipv6Addr::from(u128::from(high) << 112).into());
        }
        for ip in addresses {
            let python_blocks = networks.iter().any(|network| network.contains(&ip));
            assert_eq!(is_blocked_ip(&ip), python_blocks, "{ip}");
        }

        let hosts = python_strings(&source, "_BLOCKED_HOSTS");
        let suffixes = python_strings(&source, "_BLOCKED_HOST_SUFFIXES");
        let mut names = Vec::new();
        for host in &hosts {
            names.extend([
                host.to_string(),
                format!("x{host}"),
                format!("{host}x"),
                format!("{host}.example.com"),
            ]);
        }
        for suffix in &suffixes {
            // `.local` gives `x.local`, `local`, `xlocal`, `local.example.com`.
            let label = &suffix[1..];
            names.extend([
                format!("x{suffix}"),
                label.to_string(),
                format!("x{label}"),
                format!("{label}.example.com"),
            ]);
        }
        let policy = MediaFetcher::default();
        for name in names {
            let python_blocks = hosts.contains(&name.as_str())
                || suffixes.iter().any(|suffix| name.ends_with(*suffix));
            let refusal = check_media_url(&policy, &parse(&format!("https://{name}/image.png")));
            if let Err(error) = &refusal {
                assert!(is_policy_rejection(error), "{name}: {error:#}");
            }
            assert_eq!(refusal.is_err(), python_blocks, "{name}");
        }
    }

    /// The address ranges that `dynamo-multimodal` blocks and the former
    /// in-house list did not.
    #[test]
    fn test_blocked_ranges_follow_the_crate() {
        let policy = MediaFetcher {
            allow_direct_ip: true,
            ..Default::default()
        };
        for host in [
            "192.31.196.1",
            "192.52.193.1",
            "192.88.99.1",
            "[::7f00:1]",        // IPv4-compatible 127.0.0.1
            "[::ffff:0:7f00:1]", // SIIT 127.0.0.1
            "[64:ff9b::a00:1]",  // NAT64 10.0.0.1
            "[64:ff9b:1::1]",    // local-use NAT64
            "[100::1]",          // discard
            "[2001::1]",         // Teredo
            "[2001:10::1]",      // ORCHID
            "[2001:db8::1]",     // documentation
            "[2002:7f00:1::1]",  // 6to4 127.0.0.1
            "[5f00::1]",         // SRv6
            "[fec0::1]",         // site-local
        ] {
            let error = check_media_url(&policy, &parse(&format!("http://{host}/image.png")))
                .expect_err(host);
            assert!(is_policy_rejection(&error), "{host}: {error:#}");
            assert!(
                error.to_string().contains("is in a blocked range"),
                "{host}: {error:#}"
            );
        }
        // NAT64 of a public address is not blocked.
        check_media_url(&policy, &parse("http://[64:ff9b::808:808]/image.png")).unwrap();
    }

    /// The names and name suffixes that `dynamo-multimodal` blocks and the
    /// former in-house list did not.
    #[test]
    fn test_blocked_names_follow_the_crate() {
        let policy = MediaFetcher::default();
        for host in [
            "broadcasthost",
            "ip6-allnodes",
            "ip6-allrouters",
            "app.localhost",
            "nas.localdomain",
            "printer.local",
            "db.internal",
            "DB.Internal.",
        ] {
            let error = check_media_url(&policy, &parse(&format!("https://{host}/image.png")))
                .expect_err(host);
            assert!(is_policy_rejection(&error), "{host}: {error:#}");
            assert!(error.to_string().contains("blocked"), "{host}: {error:#}");
        }
        // A suffix is matched at the end of the name, from a dot.
        for url in [
            "https://mylocal/image.png",
            "https://internal.example.com/image.png",
        ] {
            check_media_url(&policy, &parse(url)).expect(url);
        }

        let internal = MediaFetcher {
            allow_private_ips: true,
            ..Default::default()
        };
        check_media_url(&internal, &parse("https://db.internal/image.png")).unwrap();
    }

    #[test]
    fn test_url_credentials_are_refused() {
        // The on-prem opt-in does not allow credentials either.
        for policy in [MediaFetcher::default(), internal()] {
            for url in [
                "https://user:secret@example.com/image.png",
                "https://user@example.com/image.png",
            ] {
                let error = check_media_url(&policy, &parse(url)).expect_err(url);
                assert!(is_policy_rejection(&error), "{url}: {error:#}");
                assert!(error.to_string().contains("credentials"), "{error:#}");
                assert!(!error.to_string().contains("secret"), "{error:#}");
            }
        }
    }

    /// A URL over 16 KiB is refused before it is fetched. It is a failed
    /// fetch, not a policy rejection, so the size probe stays recoverable.
    #[tokio::test]
    async fn test_overlong_url_is_refused_without_a_request() {
        let (port, heads) = serve(|_| response("200 OK", "", "media")).await;
        let fetcher = internal_client();
        let base = format!("http://127.0.0.1:{port}/image.png?q=");

        let longest = parse(&format!("{base}{}", "a".repeat(16 * 1024 - base.len())));
        assert_eq!(longest.as_str().len(), 16 * 1024);
        assert_eq!(fetcher.fetch(&longest).await.unwrap(), b"media");
        assert_eq!(heads.lock().len(), 1);

        let too_long = parse(&format!("{base}{}", "a".repeat(16 * 1024 - base.len() + 1)));
        for error in [
            check_media_url(&internal(), &too_long).unwrap_err(),
            fetcher.fetch(&too_long).await.unwrap_err(),
        ] {
            assert!(!is_policy_rejection(&error), "{error:#}");
            assert_eq!(
                classified(&image_fetch_error(error)),
                (ErrorType::InvalidArgument, IMAGE_FETCH_FAILED)
            );
        }
        assert_eq!(heads.lock().len(), 1);
    }

    /// A redirect target gets no `Referer`, which would carry the query string
    /// of the first URL, and gets the configured `User-Agent`.
    #[tokio::test]
    async fn test_redirect_sends_no_referer_and_keeps_the_user_agent() {
        let (target_port, target_heads) = serve(|_| response("200 OK", "", "media")).await;
        let (source_port, source_heads) = serve(move |_| {
            let location = format!("Location: http://127.0.0.1:{target_port}/image.png\r\n");
            response("302 Found", &location, "")
        })
        .await;

        let url = parse(&format!(
            "http://127.0.0.1:{source_port}/image.png?token=SECRET"
        ));
        assert_eq!(internal_client().fetch(&url).await.unwrap(), b"media");

        let source_heads = source_heads.lock();
        let target_heads = target_heads.lock();
        assert_eq!((source_heads.len(), target_heads.len()), (1, 1));
        for head in [&source_heads[0], &target_heads[0]] {
            let head = head.to_ascii_lowercase();
            assert!(head.contains("user-agent: dynamo-ai/dynamo\r\n"), "{head}");
            assert!(!head.contains("referer:"), "{head}");
            assert!(!head.contains("range:"), "{head}");
        }
        assert!(!target_heads[0].contains("SECRET"), "{}", target_heads[0]);
    }

    /// Three redirects are followed and the fourth is refused.
    #[tokio::test]
    async fn test_three_redirects_are_followed_and_a_fourth_is_refused() {
        // `/N` redirects to `/N-1`; `/0` is the media.
        let hop = |head: &str| {
            let path = head.split(' ').nth(1).unwrap_or_default();
            match path.trim_start_matches('/').parse::<u32>() {
                Ok(0) => response("200 OK", "", "media"),
                Ok(left) => response("302 Found", &format!("Location: /{}\r\n", left - 1), ""),
                Err(_) => response("404 Not Found", "", ""),
            }
        };
        let fetcher = internal_client();

        let (port, heads) = serve(hop).await;
        let three = parse(&format!("http://127.0.0.1:{port}/3"));
        assert_eq!(fetcher.fetch(&three).await.unwrap(), b"media");
        assert_eq!(heads.lock().len(), 4);

        let (port, heads) = serve(hop).await;
        let four = parse(&format!("http://127.0.0.1:{port}/4"));
        let error = fetcher.fetch(&four).await.unwrap_err();
        assert!(is_policy_rejection(&error), "{error:#}");
        assert!(
            error.to_string().contains("too many redirects"),
            "{error:#}"
        );
        // The first request and three redirects; `/0` is never requested.
        assert_eq!(heads.lock().len(), 4);
    }

    /// A `data:` URL must say `;base64`, in a header of at most 256 bytes.
    /// Anything else is a failed fetch.
    #[tokio::test]
    async fn test_data_url_must_be_base64() {
        let fetcher = client(MediaFetcher::default());
        assert_eq!(
            fetcher
                .fetch(&parse("data:image/png;BASE64,dGVzdA=="))
                .await
                .unwrap(),
            b"test"
        );
        let padding = "a".repeat(256);
        for url in [
            "data:image/png,dGVzdA==".to_string(),
            "data:,dGVzdA==".to_string(),
            "data:image/png;charset=utf-8,dGVzdA==".to_string(),
            format!("data:image/png;x={padding};base64,dGVzdA=="),
        ] {
            let error = fetcher.fetch(&parse(&url)).await.expect_err(&url);
            assert!(!is_policy_rejection(&error), "{url}: {error:#}");
            assert_eq!(
                classified(&image_fetch_error(error)),
                (ErrorType::InvalidArgument, IMAGE_FETCH_FAILED),
                "{url}"
            );
        }
    }

    /// Base64 that does not decode keeps the message of undecodable media,
    /// as when the decoder read the payload.
    #[tokio::test]
    async fn test_bad_base64_keeps_the_decode_message() {
        let fetcher = client(MediaFetcher::default());
        for url in [
            "data:image/png;base64,!!!not-base64",
            "data:image/png;base64,dGVzdA",
        ] {
            let error = fetcher.fetch(&parse(url)).await.expect_err(url);
            assert!(!is_policy_rejection(&error), "{url}: {error:#}");
            assert_eq!(
                classified(&image_fetch_error(error)),
                (ErrorType::InvalidArgument, IMAGE_DECODE_FAILED),
                "{url}"
            );
        }
        // An empty payload was a failed fetch before too.
        let error = fetcher
            .fetch(&parse("data:image/png;base64,"))
            .await
            .unwrap_err();
        assert_eq!(
            classified(&image_fetch_error(error)),
            (ErrorType::InvalidArgument, IMAGE_FETCH_FAILED)
        );
    }

    /// The allowlist ignores letter case and a trailing dot, on both sides.
    #[test]
    fn test_domain_allowlist_ignores_case_and_trailing_dot() {
        let policy = MediaFetcher {
            allowed_media_domains: Some(HashSet::from([
                "Trusted.COM".to_string(),
                "cdn.example.com.".to_string(),
            ])),
            ..Default::default()
        };
        for url in [
            "https://trusted.com/image.png",
            "https://TRUSTED.com./image.png",
            "https://cdn.example.com/image.png",
        ] {
            check_media_url(&policy, &parse(url)).expect(url);
        }
        let error =
            check_media_url(&policy, &parse("https://sub.trusted.com/image.png")).unwrap_err();
        assert!(error.to_string().contains("allowed_media_domains"));
    }

    /// The configured timeout ends a fetch whose server never answers. The
    /// client still gets HTTP 400 with the fetch message.
    #[tokio::test]
    async fn test_timeout_ends_the_fetch_as_a_bad_request() {
        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0))
            .await
            .unwrap();
        let port = listener.local_addr().unwrap().port();
        let silent = tokio::spawn(async move {
            let (connection, _) = listener.accept().await.unwrap();
            tokio::time::sleep(Duration::from_secs(30)).await;
            drop(connection);
        });
        let fetcher = client(MediaFetcher {
            allow_direct_ip: true,
            allow_direct_port: true,
            allow_private_ips: true,
            timeout: Some(Duration::from_millis(200)),
            ..Default::default()
        });

        let started = std::time::Instant::now();
        let error = fetcher
            .fetch(&parse(&format!("http://127.0.0.1:{port}/image.png")))
            .await
            .expect_err("the server never answers");
        assert!(started.elapsed() < Duration::from_secs(10));
        silent.abort();

        assert!(!is_policy_rejection(&error), "{error:#}");
        assert_eq!(
            classified(&image_fetch_error(error)),
            (ErrorType::InvalidArgument, IMAGE_FETCH_FAILED)
        );
    }

    /// A status that is not 2xx is a failed fetch, the 3xx that the client
    /// does not follow and the 5xx of the origin included: HTTP 400 with the
    /// fetch message.
    #[tokio::test]
    async fn test_statuses_other_than_2xx_are_failed_fetches() {
        let (port, _) = serve(|head| {
            let path = head.split(' ').nth(1).unwrap_or_default();
            match path {
                "/300" => response("300 Multiple Choices", "", "not the media"),
                "/302" => response(
                    "302 Found",
                    "Location: data:image/png;base64,dGVzdA==\r\n",
                    "not the media",
                ),
                "/410" => response("410 Gone", "", "gone"),
                _ => response("500 Internal Server Error", "", "broken"),
            }
        })
        .await;
        let fetcher = internal_client();
        for status in [300_u16, 302, 410, 500] {
            let url = parse(&format!("http://127.0.0.1:{port}/{status}"));
            let error = fetcher.fetch(&url).await.expect_err("not a 2xx");
            assert!(!is_policy_rejection(&error), "{status}: {error:#}");
            let cause: &(dyn std::error::Error + 'static) = error.as_ref();
            assert_eq!(
                FetchFailure::of(cause),
                Some(FetchFailure::HttpStatus(status))
            );
            assert_eq!(
                classified(&image_fetch_error(error)),
                (ErrorType::InvalidArgument, IMAGE_FETCH_FAILED),
                "{status}"
            );
        }
    }

    /// `HTTP_PROXY` carries the fetch, as with the former in-house client.
    /// reqwest reads the variable when the client is built, so the fetch runs
    /// in a child process that has it set.
    #[test]
    fn test_environment_proxy_carries_the_fetch() {
        use std::io::{Read, Write};

        const CHILD: &str = "DYNAMO_MEDIA_FETCH_PROXY_TEST_CHILD";
        const URL: &str = "http://media.example.test/image.png";
        if std::env::var_os(CHILD).is_some() {
            // Private access is allowed, so the name is not resolved here.
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            let bytes = runtime
                .block_on(internal_client().fetch(&parse(URL)))
                .unwrap();
            assert_eq!(bytes, b"media");
            return;
        }

        let proxy = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = proxy.local_addr().unwrap().port();
        let proxied = std::thread::spawn(move || {
            let (mut connection, _) = proxy.accept().unwrap();
            let mut head = Vec::new();
            let mut buf = [0u8; 1024];
            while !head.windows(4).any(|window| window == b"\r\n\r\n") {
                let n = connection.read(&mut buf).unwrap();
                if n == 0 {
                    break;
                }
                head.extend_from_slice(&buf[..n]);
            }
            connection
                .write_all(response("200 OK", "", "media").as_bytes())
                .unwrap();
            String::from_utf8_lossy(&head).into_owned()
        });

        let mut child = std::process::Command::new(std::env::current_exe().unwrap());
        child
            .args([
                "--exact",
                "media::loader::tests_non_nixl::test_environment_proxy_carries_the_fetch",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .env("HTTP_PROXY", format!("http://127.0.0.1:{port}"));
        for name in [
            "http_proxy",
            "ALL_PROXY",
            "all_proxy",
            "NO_PROXY",
            "no_proxy",
            "REQUEST_METHOD",
        ] {
            child.env_remove(name);
        }
        let output = child.output().unwrap();
        assert!(
            output.status.success()
                && String::from_utf8_lossy(&output.stdout).contains("running 1 test"),
            "{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
        // The proxy got the request in absolute form, for the origin's name.
        let head = proxied.join().unwrap();
        assert!(
            head.starts_with(&format!("GET {URL} HTTP/1.1\r\n")),
            "{head}"
        );
    }

    /// A modality the loader cannot decode is the client's fault: `InvalidArgument`
    /// (HTTP 400) with a fixed public message, not an unclassified 500.
    #[tokio::test]
    async fn test_unsupported_media_is_invalid_argument() {
        // No decoders at all. Without `media-ffmpeg` the video case hits the
        // missing-feature arm; with it, the missing-video-decoder arm.
        let media_decoder = MediaDecoder {
            image: None,
            #[cfg(feature = "media-ffmpeg")]
            video: None,
            ..Default::default()
        };
        // These arms return before NIXL registration, so an agent without the UCX
        // backend suffices; `MediaLoader::new` needs UCX, which some hosts lack.
        let nixl_agent = match NixlAgent::new("media-loader-unsupported-test") {
            Ok(agent) => agent,
            Err(e) => {
                println!(
                    "test test_unsupported_media_is_invalid_argument ... ignored (NIXL not available: {e})"
                );
                return;
            }
        };
        let loader = MediaLoader {
            media_decoder,
            fetcher: client(MediaFetcher::default()),
            nixl_agent,
            cache: None,
        };

        // The branches fail before any fetch, so the URLs are never read.
        let cases = [
            (
                serde_json::json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}),
                IMAGE_UNSUPPORTED,
            ),
            (
                serde_json::json!({"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAA"}}),
                VIDEO_UNSUPPORTED,
            ),
            (
                serde_json::json!({"type": "audio_url", "audio_url": {"url": "data:audio/wav;base64,AAAA"}}),
                AUDIO_UNSUPPORTED,
            ),
            (
                serde_json::json!({"type": "text", "text": "not media"}),
                MEDIA_UNSUPPORTED,
            ),
        ];

        for (part, expected) in cases {
            let content_part: ChatCompletionRequestUserMessageContentPart =
                serde_json::from_value(part.clone()).unwrap();
            let error = loader
                .fetch_and_decode_media_part(&content_part, None)
                .await
                .expect_err("unsupported media must be rejected");
            let dynamo_error = error
                .chain()
                .find_map(|cause| cause.downcast_ref::<DynamoError>())
                .unwrap_or_else(|| panic!("{part}: unclassified error: {error:#}"));
            assert_eq!(
                dynamo_error.error_type(),
                ErrorType::InvalidArgument,
                "{part}: {error:#}"
            );
            assert_eq!(dynamo_error.public_message(), Some(expected), "{part}");
            // The operator-facing cause stays in the internal message.
            assert!(
                dynamo_error.message().starts_with(&format!("{expected}: ")),
                "{part}: {error:#}"
            );
        }
    }
}
