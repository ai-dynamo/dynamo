// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Command-line arguments for the LPX sidecar.

use std::time::Duration;

use dynamo_backend_common::{CommonArgs, WorkerConfig};
use dynamo_lpx::{DraftPrefillOptions, DraftSessionOptions, LpxEngineOptions};
use dynamo_sidecar_common::SidecarArgs;

/// The environment variable that holds the API key of the draft prefill
/// servers. It is not an argument, so that the key shows in no command line.
const DRAFT_PREFILL_API_KEY_ENV: &str = "LPU_RIFT_API_KEY";

#[derive(clap::Parser, Clone, Debug)]
#[command(
    name = "dynamo-lpx-sidecar",
    about = "Run a Dynamo worker against an LPX engine's OpenEngine gRPC server",
    after_help = "The first argument `draft-session` or `draft-prefill` selects a different \
                  mode. See `dynamo-lpx-sidecar draft-session --help` and \
                  `dynamo-lpx-sidecar draft-prefill --help`."
)]
pub struct Args {
    #[command(flatten)]
    pub sidecar: SidecarArgs,

    /// Hugging Face model ID or local path used for tokenization and the chat
    /// template. The engine's own model paths are inside its container, so the
    /// sidecar cannot use them.
    #[arg(long)]
    pub model_path: String,

    /// The model name the engine must serve. The sidecar registers the name
    /// the engine reports and fails at startup when it differs from this one.
    /// Optional; it lets a runtime container written for the TensorRT-LLM
    /// sidecar, which takes this flag, keep its arguments.
    #[arg(long, env = "DYN_SERVED_MODEL_NAME")]
    pub served_model_name: Option<String>,

    /// Rank of this Pod in a multi-Pod engine; only rank 0 serves. On any
    /// other rank the sidecar stands by: it answers only the system health and
    /// live probes and never connects to the engine or to Dynamo.
    // Kubernetes resolves a rank bound to a missing Pod label to an empty
    // value. clap's u32 parser rejects it rather than applying the default,
    // which would give the engine a second serving rank 0.
    #[arg(long = "node-rank", env = "DYNAMO_RANK", default_value_t = 0)]
    pub node_rank: u32,
}

impl Args {
    /// The engine options these arguments describe. `--node-rank` is the
    /// sidecar's, not the engine's.
    pub fn engine_options(self) -> LpxEngineOptions {
        let common = self.sidecar.common;
        // Structural tags are off unless the flag turns them on, which the
        // engine then rejects.
        let structural_tag = common.structural_tag(false);
        LpxEngineOptions {
            endpoint: self.sidecar.grpc_endpoint,
            transport: self.sidecar.grpc.config(),
            model_path: self.model_path,
            served_model_name: self.served_model_name,
            worker: WorkerConfig {
                structural_tag,
                ..common.worker_config()
            },
        }
    }
}

/// Arguments of the `draft-session` mode: the session adapter of a draft
/// decoder in disaggregated speculative decoding.
///
/// The adapter uses no OpenEngine server. It registers as a decode worker of
/// the draft model, thus `--disaggregation-mode` has no effect.
///
/// The adapter runs in each Pod of the draft decoder, with the same
/// arguments. Only the adapter of rank 0 registers and serves sessions. Its
/// draft decoder is in its Pod.
///
/// The session descriptor has the prompt digest as `prompt_sha256_v2`. Each
/// target decoder that works with this adapter must have
/// `LPU_FAST_PREPARED_DIGEST=1` in its environment. Without it, the target
/// decoder refuses each session.
///
/// The adapter has no list of draft prefill servers. Each request names the
/// server that the frontend selected for the session. When the session ends,
/// the adapter releases the mirror of its prompt at that server. The API key
/// of the servers comes from the environment.
#[derive(clap::Parser, Clone, Debug)]
#[command(
    name = "dynamo-lpx-sidecar draft-session",
    bin_name = "dynamo-lpx-sidecar draft-session",
    about = "Run the session adapter of a draft decoder for disaggregated speculative decoding"
)]
pub struct DraftSessionArgs {
    #[command(flatten)]
    pub common: CommonArgs,

    /// The name of the draft model. The adapter registers as a decode worker
    /// of this model.
    #[arg(long, env = "DYN_SERVED_MODEL_NAME")]
    pub served_model_name: String,

    /// Hugging Face model ID or local path for the tokenizer and the chat
    /// template of the model card. Without it, the card has the name only.
    #[arg(long)]
    pub model_path: Option<String>,

    /// The address at which the adapter reaches the draft decoder. The draft
    /// decoder is in the Pod of the adapter, thus the default is the loopback
    /// address.
    #[arg(long, default_value = "127.0.0.1")]
    pub quasar_host: String,

    /// The session port of the draft decoder.
    #[arg(long)]
    pub quasar_session_port: u16,

    /// The status port of the draft decoder. The adapter registers when this
    /// port answers `/readyz` with `ready`. The answer `rank` shows that the
    /// draft decoder in the Pod is not rank 0. The adapter then logs an error
    /// and does not register.
    #[arg(long, default_value_t = 18091)]
    pub quasar_status_port: u16,

    /// The DraftAPI port of the draft decoder. With the address of the Pod,
    /// it goes into each session descriptor. A target decoder connects to it
    /// for the draft tokens.
    #[arg(long, default_value_t = 49120)]
    pub quasar_draft_api_port: u16,

    /// The number of sessions that the draft decoder can have open at one
    /// time. The adapter has no more open sessions than this.
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..))]
    pub sessions: u32,

    /// The number of session requests that the adapter accepts at one time.
    /// The adapter publishes it; the frontend sends no more requests than
    /// this. The default is `--sessions`, and a smaller number is an error.
    /// A request above `--sessions` waits in the adapter for a free session
    /// of the draft decoder. During that wait, the frontend runs the target
    /// prefill of the request.
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..))]
    pub session_requests: Option<u32>,

    /// The pairing tag. A target decoder works only with the adapter that
    /// publishes the same tag.
    #[arg(long)]
    pub pairing: String,

    /// The address of the Pod of the adapter, at which the target decoders
    /// reach the adapter and the draft decoder. It goes into each session
    /// descriptor, with the port of the relay and with the DraftAPI port.
    #[arg(long, env = "POD_IP")]
    pub pod_address: String,

    /// The port on which the adapter relays "prefilled" to the target
    /// decoders. With 0, the system selects a free port.
    #[arg(long, default_value_t = 0)]
    pub prefilled_relay_port: u16,

    /// The draft decoder and its draft prefill servers keep the prefix
    /// caches of two cache salts apart. With this flag, the adapter
    /// announces `"cache_salt": true` in its card and sends the cache salt
    /// of a request to the draft decoder. Without it, the frontend refuses a
    /// request that has a cache salt.
    #[arg(long)]
    pub draft_cache_salt: bool,

    /// The limit, in seconds, of each wait for the draft decoder or for a
    /// draft prefill server. The wait for the release of a session has its
    /// own limit, `--session-release-timeout-secs`.
    #[arg(
        long,
        default_value_t = 30,
        value_parser = clap::value_parser!(u64).range(1..)
    )]
    pub session_timeout_secs: u64,

    /// The limit, in seconds, of the wait for the reply of the draft decoder
    /// to the close of a session. The draft decoder replies only when the
    /// transfer of the session is final, thus set this limit to the release
    /// limit of the draft decoder plus a margin. The adapter releases the
    /// mirror of a session only after this reply, or when this limit has
    /// passed after the close request.
    #[arg(
        long,
        default_value_t = 660,
        value_parser = clap::value_parser!(u64).range(1..)
    )]
    pub session_release_timeout_secs: u64,

    /// Rank of this Pod in the draft decoder. On a rank that is not 0, the
    /// sidecar stands by as the serving mode does: it answers only the system
    /// health and live probes, registers nothing and serves no session.
    #[arg(long = "node-rank", env = "DYNAMO_RANK", default_value_t = 0)]
    pub node_rank: u32,
}

impl DraftSessionArgs {
    /// The adapter options these arguments describe.
    pub fn options(self) -> DraftSessionOptions {
        DraftSessionOptions {
            served_model_name: self.served_model_name,
            model_path: self.model_path,
            quasar_host: self.quasar_host,
            session_port: self.quasar_session_port,
            status_port: self.quasar_status_port,
            draft_api_port: self.quasar_draft_api_port,
            sessions: self.sessions,
            session_requests: self.session_requests.unwrap_or(self.sessions),
            pairing: self.pairing,
            api_key: std::env::var(DRAFT_PREFILL_API_KEY_ENV)
                .ok()
                .filter(|key| !key.is_empty()),
            pod_address: self.pod_address,
            prefilled_relay_port: self.prefilled_relay_port,
            cache_salt: self.draft_cache_salt,
            timeout: Duration::from_secs(self.session_timeout_secs),
            release_timeout: Duration::from_secs(self.session_release_timeout_secs),
            worker: self.common.worker_config(),
        }
    }
}

/// Arguments of the `draft-prefill` mode: the registration of one draft
/// prefill server in disaggregated speculative decoding.
///
/// The mode uses no OpenEngine server. It registers a prefill worker of the
/// draft model, thus `--disaggregation-mode` has no effect. The worker
/// serves no request.
///
/// The sidecar runs in the Pod of its draft prefill server.
#[derive(clap::Parser, Clone, Debug)]
#[command(
    name = "dynamo-lpx-sidecar draft-prefill",
    bin_name = "dynamo-lpx-sidecar draft-prefill",
    about = "Register a draft prefill server as a prefill worker of the draft model"
)]
pub struct DraftPrefillArgs {
    #[command(flatten)]
    pub common: CommonArgs,

    /// The name of the draft model. The server registers as a prefill worker
    /// of this model.
    #[arg(long, env = "DYN_SERVED_MODEL_NAME")]
    pub served_model_name: String,

    /// Hugging Face model ID or local path for the tokenizer and the chat
    /// template of the model card. Without it, the card has the name only.
    #[arg(long)]
    pub model_path: Option<String>,

    /// The base URL of the server: scheme, address and port, no path, for
    /// example `http://$(POD_IP):18481`. The address is the address of the
    /// Pod. The sidecar publishes the URL in its model card. The frontend
    /// gives it to the session adapter when it selects this server for a
    /// session, and the session adapter gives it to the draft decoder.
    #[arg(long)]
    pub server_url: String,

    /// The ZMQ endpoint on which the server publishes its KV events, for
    /// example `tcp://127.0.0.1:5557`. The server is in the Pod of the
    /// sidecar, thus the endpoint is on the loopback address. The sidecar
    /// connects to it and publishes the events for this worker.
    #[arg(long)]
    pub kv_events_endpoint: String,

    /// The ZMQ topic of the KV events. An empty topic gets all events.
    #[arg(long, default_value = "")]
    pub kv_events_topic: String,

    /// The number of tokens in one KV block of the server.
    #[arg(
        long,
        default_value_t = 32,
        value_parser = clap::value_parser!(u32).range(1..)
    )]
    pub kv_cache_block_size: u32,
}

impl DraftPrefillArgs {
    /// The registration options these arguments describe.
    pub fn options(self) -> DraftPrefillOptions {
        DraftPrefillOptions {
            served_model_name: self.served_model_name,
            model_path: self.model_path,
            server_url: self.server_url,
            kv_events_endpoint: self.kv_events_endpoint,
            kv_events_topic: self.kv_events_topic,
            kv_cache_block_size: self.kv_cache_block_size,
            worker: self.common.worker_config(),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;
    use std::time::Duration;

    use clap::Parser;

    use super::*;

    #[test]
    fn draft_session_mode_needs_no_engine_endpoint_and_no_model_path() {
        let arguments = [
            "sidecar",
            "--served-model-name",
            "target-draft",
            "--namespace",
            "test-namespace",
            "--quasar-session-port",
            "49121",
            "--sessions",
            "24",
            "--pairing",
            "group-0",
            "--pod-address",
            "adapter.example",
        ];
        let options = DraftSessionArgs::try_parse_from(arguments.into_iter().chain([
            "--draft-cache-salt",
            "--session-release-timeout-secs",
            "700",
        ]))
        .unwrap()
        .options();
        assert!(options.cache_salt);
        assert_eq!(options.release_timeout, Duration::from_secs(700));

        let options = DraftSessionArgs::try_parse_from(
            arguments.into_iter().chain(["--session-requests", "36"]),
        )
        .unwrap()
        .options();
        assert_eq!(options.sessions, 24);
        assert_eq!(options.session_requests, 36);

        let options = DraftSessionArgs::try_parse_from(arguments)
            .unwrap()
            .options();
        assert!(!options.cache_salt);
        assert_eq!(options.release_timeout, Duration::from_secs(660));
        assert_eq!(options.served_model_name, "target-draft");
        assert_eq!(options.model_path, None);
        assert_eq!(options.quasar_host, "127.0.0.1");
        assert_eq!(options.session_port, 49121);
        assert_eq!(options.status_port, 18091);
        assert_eq!(options.draft_api_port, 49120);
        assert_eq!(options.sessions, 24);
        assert_eq!(options.session_requests, 24);
        assert_eq!(options.pairing, "group-0");
        assert_eq!(options.pod_address, "adapter.example");
        assert_eq!(options.prefilled_relay_port, 0);
        assert_eq!(options.timeout, Duration::from_secs(30));
        assert!(options.worker.namespace.starts_with("test-namespace"));
    }

    #[test]
    fn draft_prefill_mode_needs_no_engine_endpoint_and_no_model_path() {
        let options = DraftPrefillArgs::try_parse_from([
            "sidecar",
            "--served-model-name",
            "target-draft",
            "--server-url",
            "http://192.0.2.7:18481",
            "--kv-events-endpoint",
            "tcp://127.0.0.1:5557",
        ])
        .unwrap()
        .options();
        assert_eq!(options.served_model_name, "target-draft");
        assert_eq!(options.model_path, None);
        assert_eq!(options.server_url, "http://192.0.2.7:18481");
        assert_eq!(options.kv_events_endpoint, "tcp://127.0.0.1:5557");
        assert_eq!(options.kv_events_topic, "");
        assert_eq!(options.kv_cache_block_size, 32);
    }

    #[test]
    fn engine_options_carry_every_argument() {
        let options = Args::try_parse_from([
            "sidecar",
            "--grpc-endpoint",
            "worker.example:50051",
            "--grpc-connections",
            "3",
            "--grpc-connect-attempt-timeout-secs",
            "7",
            "--grpc-retry-interval-secs",
            "2",
            "--grpc-startup-deadline-secs",
            "11",
            "--model-path",
            "model-source",
            "--served-model-name",
            "served-model",
            "--dyn-structural-tag",
            "--request-plane",
            "tcp",
            "--namespace",
            "test-namespace",
            "--component",
            "custom-component",
            "--endpoint",
            "tokens",
            "--endpoint-types",
            "completions",
            "--custom-jinja-template",
            "template.jinja",
            "--dyn-tool-call-parser",
            "hermes",
            "--dyn-reasoning-parser",
            "qwen3",
            "--exclude-tools-when-tool-choice-none",
            "false",
            "--disaggregation-mode",
            "decode",
            "--route-to-encoder",
            "--enable-rl",
        ])
        .unwrap()
        .engine_options();

        assert_eq!(options.endpoint.as_str(), "http://worker.example:50051");
        assert_eq!(options.transport.connections.get(), 3);
        assert_eq!(
            options.transport.connect_attempt_timeout,
            Duration::from_secs(7)
        );
        assert_eq!(options.transport.retry_interval, Duration::from_secs(2));
        assert_eq!(options.transport.startup_deadline, Duration::from_secs(11));
        assert_eq!(options.model_path, "model-source");
        assert_eq!(options.served_model_name.as_deref(), Some("served-model"));

        let worker = options.worker;
        // The engine's `validate()` rejects these two; the flags still reach the options.
        assert!(worker.structural_tag.is_some());
        assert!(worker.route_to_encoder);
        assert_eq!(worker.runtime.request_plane.as_deref(), Some("tcp"));
        // `DYN_NAMESPACE_WORKER_SUFFIX` would append to the namespace.
        assert!(worker.namespace.starts_with("test-namespace"));
        assert_eq!(worker.component, "custom-component");
        assert_eq!(worker.endpoint, "tokens");
        assert_eq!(worker.endpoint_types, "completions");
        assert_eq!(
            worker.custom_jinja_template.as_deref(),
            Some(Path::new("template.jinja"))
        );
        assert_eq!(worker.tool_call_parser.as_deref(), Some("hermes"));
        assert_eq!(worker.reasoning_parser.as_deref(), Some("qwen3"));
        assert!(!worker.exclude_tools_when_tool_choice_none);
        assert!(worker.disaggregation_mode.is_decode());
        assert!(worker.enable_rl);
    }

    #[test]
    fn structural_tags_are_off_when_the_flag_is_absent() {
        let options = Args::try_parse_from([
            "sidecar",
            "--grpc-endpoint",
            "worker.example:50051",
            "--model-path",
            "model-source",
        ])
        .unwrap()
        .engine_options();
        assert!(options.worker.structural_tag.is_none());
    }
}
