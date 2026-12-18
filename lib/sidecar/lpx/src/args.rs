// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Command-line arguments for the LPX sidecar.

use std::ffi::OsString;
use std::num::NonZeroU32;
use std::time::Duration;

use clap::{CommandFactory as _, FromArgMatches as _, Parser as _};
use dynamo_backend_common::{CommonArgs, WorkerConfig};
use dynamo_lpx::{DraftPrefillOptions, DraftSessionOptions, LpxEngineOptions};
use dynamo_sidecar_common::SidecarArgs;

/// The environment variable that holds the API key of the draft prefill
/// servers. It is not an argument, so that the key shows in no command line.
const DRAFT_PREFILL_API_KEY_ENV: &str = "LPU_RIFT_API_KEY";

/// The name of the executable.
const EXECUTABLE: &str = "dynamo-lpx-sidecar";
/// The name of the subcommand that a start with no subcommand runs.
const SERVE: &str = "serve";

/// The deprecation of a start with no subcommand: the line of the help text
/// and of the log.
pub const NO_SUBCOMMAND_DEPRECATION: &str = "A start with no subcommand is deprecated. It \
    runs `serve`. The next release removes it: use `dynamo-lpx-sidecar serve`.";

/// The command line of the sidecar: its command, and how the command line
/// selects it.
#[derive(Clone, Debug)]
pub struct Cli {
    pub command: Command,
    pub selection: Selection,
}

impl Cli {
    /// Parses the command line. `argv` starts with the name of the
    /// executable.
    ///
    /// One parser has a subcommand for each mode. A command line with no
    /// subcommand is deprecated and stays for one release: the parser then
    /// reads each argument as an argument of `serve`.
    pub fn try_parse_from<I, T>(argv: I) -> Result<Self, clap::Error>
    where
        I: IntoIterator<Item = T>,
        T: Into<OsString> + Clone,
    {
        let line = CommandLine::try_parse_from(argv)?;
        if let Some(command) = line.command {
            return Ok(Self {
                command,
                selection: Selection::Subcommand,
            });
        }
        // The first argument is `serve`, thus the parser gives that
        // subcommand or an error.
        let serve = [EXECUTABLE, SERVE]
            .map(OsString::from)
            .into_iter()
            .chain(line.serve_arguments);
        let mut parser = CommandLine::command();
        let mut matches = parser.try_get_matches_from_mut(serve)?;
        let command = Command::from_arg_matches_mut(&mut matches)
            .map_err(|error| error.format(&mut parser))?;
        Ok(Self {
            command,
            selection: Selection::NoSubcommand,
        })
    }
}

/// The parser of the command line.
#[derive(clap::Parser, Clone, Debug)]
#[command(
    name = EXECUTABLE,
    about = "Run a Dynamo sidecar for an LPX engine",
    after_help = NO_SUBCOMMAND_DEPRECATION
)]
struct CommandLine {
    #[command(subcommand)]
    command: Option<Command>,

    /// Deprecated. The arguments of a start with no subcommand: the
    /// arguments of `serve`. The parser takes them without a check, and
    /// [`Cli::try_parse_from`] parses them again as `serve`.
    #[arg(hide = true, trailing_var_arg = true, allow_hyphen_values = true)]
    serve_arguments: Vec<OsString>,
}

/// How the command line selects its command.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Selection {
    /// The command line has the subcommand.
    Subcommand,
    /// The command line has no subcommand, thus the command is `serve`.
    /// Deprecated.
    NoSubcommand,
}

/// The modes of the sidecar. The text of each mode is its help text.
#[derive(clap::Subcommand, Clone, Debug)]
pub enum Command {
    /// Run a Dynamo worker against an LPX engine's OpenEngine gRPC server
    #[command(name = SERVE)]
    Serve(ServeArgs),

    /// Run the session adapter of a draft decoder for disaggregated
    /// speculative decoding
    ///
    /// The adapter uses no OpenEngine server. It registers as a decode worker
    /// of the draft model, thus `--disaggregation-mode` has no effect.
    ///
    /// The adapter runs in each Pod of the draft decoder, with the same
    /// arguments. Only the adapter of rank 0 registers and serves sessions.
    /// Its draft decoder is in its Pod.
    ///
    /// The session descriptor has the prompt digest as `prompt_sha256_v2`.
    /// Each target decoder that works with this adapter must have
    /// `LPU_FAST_PREPARED_DIGEST=1` in its environment. Without it, the
    /// target decoder refuses each session.
    ///
    /// The adapter has no list of draft prefill servers. Each request names
    /// the server that the frontend selected for the session. When the
    /// session ends, the adapter releases the mirror of its prompt at that
    /// server. The API key of the servers comes from the environment.
    DraftSession(DraftSessionArgs),

    /// Register a draft prefill server as a prefill worker of the draft model
    ///
    /// The mode uses no OpenEngine server. It registers a prefill worker of
    /// the draft model, thus `--disaggregation-mode` has no effect. The
    /// worker serves no request.
    ///
    /// The sidecar runs in the Pod of its draft prefill server.
    DraftPrefill(DraftPrefillArgs),
}

impl Command {
    /// The rank of a Pod that stands by: a `--node-rank` that is not 0.
    ///
    /// The caller decides this before it checks any other argument, so a
    /// standby never depends on the serving configuration. `draft-prefill`
    /// has no rank: each draft prefill server is one Pod.
    pub fn standby_rank(&self) -> Option<NonZeroU32> {
        let node_rank = match self {
            Self::Serve(args) => args.node_rank,
            Self::DraftSession(args) => args.node_rank,
            Self::DraftPrefill(_) => return None,
        };
        NonZeroU32::new(node_rank)
    }
}

/// Arguments of `serve`: a Dynamo worker for the OpenEngine gRPC server of
/// one LPX engine.
#[derive(clap::Args, Clone, Debug)]
pub struct ServeArgs {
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

impl ServeArgs {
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

/// The model of a draft worker: the arguments that `draft-session` and
/// `draft-prefill` share.
#[derive(clap::Args, Clone, Debug)]
pub struct DraftModelArgs {
    /// The name of the draft model. `draft-session` registers a decode worker
    /// of this model, and `draft-prefill` registers a prefill worker of it.
    #[arg(long, env = "DYN_SERVED_MODEL_NAME")]
    pub served_model_name: String,

    /// Hugging Face model ID or local path for the tokenizer and the chat
    /// template of the model card. Without it, the card has the name only.
    #[arg(long)]
    pub model_path: Option<String>,
}

/// Arguments of `draft-session`: the session adapter of a draft decoder in
/// disaggregated speculative decoding. [`Command::DraftSession`] has the
/// description of the mode.
#[derive(clap::Args, Clone, Debug)]
pub struct DraftSessionArgs {
    #[command(flatten)]
    pub common: CommonArgs,

    #[command(flatten)]
    pub model: DraftModelArgs,

    /// The address at which the adapter reaches the draft decoder. The draft
    /// decoder is in the Pod of the adapter, thus the default is the loopback
    /// address.
    #[arg(long, default_value = "127.0.0.1")]
    pub draft_decoder_host: String,

    /// The session port of the draft decoder.
    #[arg(long)]
    pub draft_decoder_session_port: u16,

    /// The status port of the draft decoder. The adapter registers when this
    /// port answers `/readyz` with `ready`. The answer `rank` shows that the
    /// draft decoder in the Pod is not rank 0. The adapter then logs an error
    /// and does not register.
    #[arg(long, default_value_t = 18091)]
    pub draft_decoder_status_port: u16,

    /// The DraftAPI port of the draft decoder. With the address of the Pod,
    /// it goes into each session descriptor. A target decoder connects to it
    /// for the draft tokens.
    #[arg(long, default_value_t = 49120)]
    pub draft_decoder_draft_api_port: u16,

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
            served_model_name: self.model.served_model_name,
            model_path: self.model.model_path,
            draft_decoder_host: self.draft_decoder_host,
            session_port: self.draft_decoder_session_port,
            status_port: self.draft_decoder_status_port,
            draft_api_port: self.draft_decoder_draft_api_port,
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

/// Arguments of `draft-prefill`: the registration of one draft prefill
/// server in disaggregated speculative decoding. [`Command::DraftPrefill`]
/// has the description of the mode.
#[derive(clap::Args, Clone, Debug)]
pub struct DraftPrefillArgs {
    #[command(flatten)]
    pub common: CommonArgs,

    #[command(flatten)]
    pub model: DraftModelArgs,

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
            served_model_name: self.model.served_model_name,
            model_path: self.model.model_path,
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

    use super::*;

    /// Parses the arguments that follow the name of the executable.
    fn parse<'a>(arguments: impl IntoIterator<Item = &'a str>) -> Result<Cli, clap::Error> {
        Cli::try_parse_from(std::iter::once("sidecar").chain(arguments))
    }

    /// The text of the error that the parser gives for the arguments.
    fn refusal<'a>(arguments: impl IntoIterator<Item = &'a str>) -> String {
        parse(arguments).unwrap_err().to_string()
    }

    /// The command of a command line that has its subcommand.
    fn subcommand<'a>(arguments: impl IntoIterator<Item = &'a str>) -> Command {
        let cli = parse(arguments).unwrap();
        assert_eq!(cli.selection, Selection::Subcommand);
        cli.command
    }

    fn serve<'a>(arguments: impl IntoIterator<Item = &'a str>) -> ServeArgs {
        match subcommand(std::iter::once("serve").chain(arguments)) {
            Command::Serve(args) => args,
            command => panic!("`serve` gave {command:?}"),
        }
    }

    fn draft_session<'a>(arguments: impl IntoIterator<Item = &'a str>) -> DraftSessionArgs {
        match subcommand(std::iter::once("draft-session").chain(arguments)) {
            Command::DraftSession(args) => args,
            command => panic!("`draft-session` gave {command:?}"),
        }
    }

    fn draft_prefill<'a>(arguments: impl IntoIterator<Item = &'a str>) -> DraftPrefillArgs {
        match subcommand(std::iter::once("draft-prefill").chain(arguments)) {
            Command::DraftPrefill(args) => args,
            command => panic!("`draft-prefill` gave {command:?}"),
        }
    }

    const SERVE_ARGUMENTS: [&str; 4] = [
        "--grpc-endpoint",
        "worker.example:50051",
        "--model-path",
        "model-source",
    ];
    const DRAFT_SESSION: [&str; 12] = [
        "--served-model-name",
        "target-draft",
        "--namespace",
        "test-namespace",
        "--draft-decoder-session-port",
        "49121",
        "--sessions",
        "24",
        "--pairing",
        "group-0",
        "--pod-address",
        "adapter.example",
    ];
    const DRAFT_PREFILL: [&str; 6] = [
        "--served-model-name",
        "target-draft",
        "--server-url",
        "http://192.0.2.7:18481",
        "--kv-events-endpoint",
        "tcp://127.0.0.1:5557",
    ];

    #[test]
    fn draft_session_mode_needs_no_engine_endpoint_and_no_model_path() {
        let arguments = DRAFT_SESSION.into_iter();
        let options = draft_session(arguments.clone().chain([
            "--draft-cache-salt",
            "--session-release-timeout-secs",
            "700",
        ]))
        .options();
        assert!(options.cache_salt);
        assert_eq!(options.release_timeout, Duration::from_secs(700));

        let options =
            draft_session(arguments.clone().chain(["--session-requests", "36"])).options();
        assert_eq!(options.sessions, 24);
        assert_eq!(options.session_requests, 36);

        let options = draft_session(arguments).options();
        assert!(!options.cache_salt);
        assert_eq!(options.release_timeout, Duration::from_secs(660));
        assert_eq!(options.served_model_name, "target-draft");
        assert_eq!(options.model_path, None);
        assert_eq!(options.draft_decoder_host, "127.0.0.1");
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
        let options = draft_prefill(DRAFT_PREFILL).options();
        assert_eq!(options.served_model_name, "target-draft");
        assert_eq!(options.model_path, None);
        assert_eq!(options.server_url, "http://192.0.2.7:18481");
        assert_eq!(options.kv_events_endpoint, "tcp://127.0.0.1:5557");
        assert_eq!(options.kv_events_topic, "");
        assert_eq!(options.kv_cache_block_size, 32);
    }

    /// The two draft modes take the model from the same arguments.
    #[test]
    fn draft_modes_share_the_model_arguments() {
        let model = ["--model-path", "draft-source"];
        let session = draft_session(DRAFT_SESSION.into_iter().chain(model));
        let prefill = draft_prefill(DRAFT_PREFILL.into_iter().chain(model));
        for model in [session.model, prefill.model] {
            assert_eq!(model.served_model_name, "target-draft");
            assert_eq!(model.model_path.as_deref(), Some("draft-source"));
        }
    }

    /// A command line with no subcommand is `serve`, with the same arguments.
    /// The parser reports the form, so that the sidecar can log its
    /// deprecation.
    #[test]
    fn start_with_no_subcommand_is_serve() {
        let arguments = SERVE_ARGUMENTS.into_iter().chain([
            "--served-model-name",
            "serve",
            "--namespace",
            "ns",
        ]);
        let cli = parse(arguments.clone()).unwrap();
        assert_eq!(cli.selection, Selection::NoSubcommand);
        let Command::Serve(implied) = cli.command else {
            panic!("no subcommand gave {:?}", cli.command);
        };
        assert_eq!(format!("{implied:?}"), format!("{:?}", serve(arguments)));
        assert_eq!(implied.model_path, "model-source");
        // The name of a subcommand as the value of an argument is a value.
        assert_eq!(implied.served_model_name.as_deref(), Some("serve"));

        // The help text of the top level has the deprecation and no argument
        // of `serve`.
        let help = CommandLine::command().render_long_help().to_string();
        assert!(help.contains(NO_SUBCOMMAND_DEPRECATION), "{help}");
        assert!(
            help.contains("Usage: dynamo-lpx-sidecar [COMMAND]"),
            "{help}"
        );
        assert!(!help.contains("--model-path"), "{help}");

        // With no subcommand, the required arguments of `serve` are required.
        // The error shows the form with the subcommand.
        let missing = refusal(["--model-path", "model-source"]);
        assert!(missing.contains("--grpc-endpoint"), "{missing}");
        assert!(missing.contains("dynamo-lpx-sidecar serve"), "{missing}");
        // An argument of `serve` before a subcommand is the form with no
        // subcommand, and `serve` has no such argument.
        let mixed = SERVE_ARGUMENTS
            .into_iter()
            .chain(["draft-prefill"])
            .chain(DRAFT_PREFILL);
        assert!(refusal(mixed).contains("draft-prefill"));
        // A name that is not a subcommand is an error.
        let unknown = refusal(["draft-decoder"].into_iter().chain(SERVE_ARGUMENTS));
        assert!(unknown.contains("draft-decoder"), "{unknown}");
    }

    /// `--node-rank` selects the standby before the serving arguments are
    /// checked: a standby starts with arguments that rank 0 refuses.
    #[test]
    fn node_rank_selects_the_standby_before_the_serving_arguments_are_checked() {
        let refused = SERVE_ARGUMENTS
            .into_iter()
            .chain(["--disaggregation-mode", "prefill"]);
        let rank_0 = serve(refused.clone());
        assert_eq!(Command::Serve(rank_0.clone()).standby_rank(), None);
        assert!(rank_0.engine_options().validate().is_err());

        let rank_1 = serve(refused.clone().chain(["--node-rank", "1"]));
        assert_eq!(
            Command::Serve(rank_1).standby_rank(),
            NonZeroU32::new(1),
            "the standby does not depend on the serving arguments"
        );
        // The form with no subcommand has the same rule.
        let implied = parse(refused.chain(["--node-rank", "3"])).unwrap();
        assert_eq!(implied.command.standby_rank(), NonZeroU32::new(3));

        let adapter = DRAFT_SESSION.into_iter();
        let rank_2 = draft_session(adapter.clone().chain(["--node-rank", "2"]));
        assert_eq!(
            Command::DraftSession(rank_2).standby_rank(),
            NonZeroU32::new(2)
        );
        let rank_0 = draft_session(adapter);
        assert_eq!(Command::DraftSession(rank_0).standby_rank(), None);
        // A draft prefill server is one Pod: it has no rank.
        let prefill = draft_prefill(DRAFT_PREFILL);
        assert_eq!(Command::DraftPrefill(prefill).standby_rank(), None);
        assert!(
            parse(
                ["draft-prefill", "--node-rank", "1"]
                    .into_iter()
                    .chain(DRAFT_PREFILL)
            )
            .is_err()
        );
    }

    #[test]
    fn engine_options_carry_every_argument() {
        let options = serve([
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
        let options = serve(SERVE_ARGUMENTS).engine_options();
        assert!(options.worker.structural_tag.is_none());
    }
}
