// SPDX-FileCopyrightText: Copyright (c) 2026-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::path::PathBuf;
use std::process::{Child, ExitStatus, Stdio};
use std::sync::Arc;
use std::time::Duration;

use dynamo_backend_common::{DisaggregationMode, LLMEngineOutput, PreprocessedRequest};
use dynamo_discovery::ModelWatcher;
use dynamo_llm::http::service::service_v2::HttpService;
use dynamo_model_card::model_card::ModelDeploymentCard;
use dynamo_model_card::router_config::RouterConfig;
use dynamo_runtime::component::Endpoint;
use dynamo_runtime::discovery::{DiscoveryInstance, DiscoveryQuery};
use dynamo_runtime::distributed::{DiscoveryBackend, DistributedConfig};
use dynamo_runtime::namespace::NamespaceFilter;
use dynamo_runtime::pipeline::{AsyncEngine, Context, ManyOut, PushRouter, RouterMode};
use dynamo_runtime::protocols::annotated::Annotated;
use dynamo_runtime::storage::kv::Selector;
use dynamo_runtime::{DistributedRuntime, Runtime};
use dynamo_sidecar_testkit::{bounded, fixtures};
use futures::StreamExt;
use tempfile::TempDir;
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::watch;
use tokio::task::{JoinHandle, JoinSet};
use tokio_util::sync::CancellationToken;

pub type Router = PushRouter<PreprocessedRequest, Annotated<LLMEngineOutput>>;

/// How long routers from [`Environment::ready`] keep a faulted worker out. Fault-recovery
/// tests wait it out, so the production window would dominate their runtime.
pub const INHIBITED_DURATION: Duration = Duration::from_millis(500);

use crate::support::ProcessFixture;

pub struct Environment {
    root: TempDir,
    pub model: String,
    pub namespace: String,
    pub runtime: DistributedRuntime,
}

impl Environment {
    pub async fn new() -> Self {
        Self::with_discovery(|root| DistributedConfig {
            discovery_backend: DiscoveryBackend::KvStore(Selector::File(root.join("discovery"))),
            ..DistributedConfig::process_local()
        })
        .await
    }

    /// An environment whose discovery is in-memory, as a direct frontend's is.
    #[allow(dead_code)] // the direct suite only
    pub async fn process_local() -> Self {
        Self::with_discovery(|_| DistributedConfig::process_local()).await
    }

    async fn with_discovery(config: impl FnOnce(&std::path::Path) -> DistributedConfig) -> Self {
        let root = tempfile::tempdir().unwrap();
        let model = root.path().join("model");
        std::fs::create_dir(&model).unwrap();
        std::fs::write(model.join("config.json"), r#"{"model_type":"llama","architectures":["LlamaForCausalLM"],"max_position_embeddings":4096,"vocab_size":256,"bos_token_id":1,"eos_token_id":2}"#).unwrap();
        std::fs::write(model.join("tokenizer.json"), r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":{"type":"Whitespace"},"post_processor":null,"decoder":null,"model":{"type":"WordLevel","vocab":{"[UNK]":0,"hello":1,"world":2},"unk_token":"[UNK]"}}"#).unwrap();
        std::fs::write(model.join("tokenizer_config.json"), r#"{"tokenizer_class":"PreTrainedTokenizerFast","model_max_length":4096,"bos_token":"hello","eos_token":"world","chat_template":"{{ messages[0]['content'] }}"}"#).unwrap();
        let namespace = format!(
            "process-{}",
            root.path()
                .file_name()
                .unwrap()
                .to_string_lossy()
                .replace('.', "")
        );
        let runtime =
            DistributedRuntime::new(Runtime::from_current().unwrap(), config(root.path()))
                .await
                .unwrap();
        Self {
            root,
            model: model.to_string_lossy().into_owned(),
            namespace,
            runtime,
        }
    }

    pub fn endpoint(&self, component: &str) -> Endpoint {
        self.runtime
            .namespace(&self.namespace)
            .unwrap()
            .component(component)
            .unwrap()
            .endpoint("generate")
    }

    pub async fn cards(&self) -> Vec<ModelDeploymentCard> {
        self.worker_cards()
            .await
            .into_iter()
            .map(|(_, card)| card)
            .collect()
    }

    /// This namespace's model cards, each with the worker that published it.
    pub async fn worker_cards(&self) -> Vec<(u64, ModelDeploymentCard)> {
        self.runtime
            .discovery()
            .list(DiscoveryQuery::AllModels)
            .await
            .unwrap()
            .into_iter()
            .filter_map(|instance| match &instance {
                DiscoveryInstance::Model {
                    namespace,
                    instance_id,
                    ..
                } if namespace == &self.namespace => {
                    Some((*instance_id, instance.deserialize_model().unwrap()))
                }
                _ => None,
            })
            .collect()
    }

    pub async fn ready(&self, component: &str) -> Arc<Router> {
        let client = self
            .endpoint(component)
            .client_with_inhibited_duration(INHIBITED_DURATION)
            .await
            .unwrap();
        bounded("sidecar endpoint registration", client.wait_for_instances())
            .await
            .unwrap();
        Arc::new(
            Router::from_client_with_options(
                client,
                RouterMode::RoundRobin,
                dynamo_router_host::plugins::push_router_options(),
            )
            .await
            .unwrap(),
        )
    }

    pub async fn registrations(&self, component: &str) -> Vec<DiscoveryInstance> {
        self.runtime
            .discovery()
            .list(DiscoveryQuery::Endpoint {
                namespace: self.namespace.clone(),
                component: component.to_string(),
                endpoint: "generate".to_string(),
            })
            .await
            .unwrap()
    }

    pub async fn withdrawn(&self, component: &str, router: &Router) {
        bounded("serving endpoint withdrawal", async {
            loop {
                if self.registrations(component).await.is_empty()
                    && router.selectable_worker_ids().is_err()
                {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await;
        let result = router.generate(self.request("after-withdrawal", 1)).await;
        assert!(
            result.is_err(),
            "withdrawn endpoint must not accept new requests"
        );
    }

    pub fn request(&self, id: &str, max_tokens: u32) -> Context<PreprocessedRequest> {
        Context::with_id_and_metadata(
            fixtures::request(&self.model, vec![11, 22, 33, 44], max_tokens),
            id.to_string(),
            Default::default(),
        )
    }

    pub fn spawn<F: ProcessFixture>(
        &self,
        endpoint: &str,
        mode: DisaggregationMode,
        deadline: u64,
    ) -> Process {
        self.spawn_with_args::<F>(endpoint, mode, deadline, &[])
    }

    pub fn spawn_with_args<F: ProcessFixture>(
        &self,
        endpoint: &str,
        mode: DisaggregationMode,
        deadline: u64,
        extra: &[&str],
    ) -> Process {
        Process::spawn::<F>(self, endpoint, mode, deadline, false, 0, extra)
    }

    pub fn spawn_with_grace<F: ProcessFixture>(
        &self,
        endpoint: &str,
        mode: DisaggregationMode,
        grace_secs: u64,
    ) -> Process {
        Process::spawn::<F>(self, endpoint, mode, 5, false, grace_secs, &[])
    }

    pub fn spawn_env<F: ProcessFixture>(
        &self,
        endpoint: &str,
        mode: DisaggregationMode,
        deadline: u64,
    ) -> Process {
        Process::spawn::<F>(self, endpoint, mode, deadline, true, 0, &[])
    }
}

impl Drop for Environment {
    fn drop(&mut self) {
        self.runtime.shutdown();
    }
}

pub struct Frontend {
    url: String,
    client: reqwest::Client,
    cancel: CancellationToken,
    service: JoinHandle<anyhow::Result<()>>,
    watcher: JoinHandle<()>,
}

impl Frontend {
    pub async fn start(env: &Environment) -> Self {
        Self::start_with_migration(env, 0).await
    }

    pub async fn start_with_migration(env: &Environment, migration_limit: u32) -> Self {
        Self::start_with(env, migration_limit, RouterMode::RoundRobin).await
    }

    #[allow(dead_code)] // not every suite
    pub async fn start_with_router_mode(env: &Environment, router_mode: RouterMode) -> Self {
        Self::start_with(env, 0, router_mode).await
    }

    async fn start_with(env: &Environment, migration_limit: u32, router_mode: RouterMode) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let service = HttpService::builder()
            .host("127.0.0.1")
            .port(address.port())
            .enable_cmpl_endpoints(true)
            .enable_chat_endpoints(true)
            .build()
            .unwrap();
        let watcher = Arc::new(ModelWatcher::new(
            env.runtime.clone(),
            service.state().manager_clone(),
            RouterConfig {
                router_mode,
                ..Default::default()
            },
            migration_limit,
            None,
            None,
            None,
            service.state().metrics_clone(),
        ));
        let discovery = env
            .runtime
            .discovery()
            .list_and_watch(DiscoveryQuery::AllModels, Some(env.runtime.primary_token()))
            .await
            .unwrap();
        let watched = watcher.clone();
        let namespace = NamespaceFilter::Exact(env.namespace.clone());
        let watcher_task = tokio::spawn(async move { watched.watch(discovery, namespace).await });
        let cancel = CancellationToken::new();
        let service = service.spawn_with_listener(cancel.clone(), listener).await;
        bounded(
            "HTTP frontend model discovery",
            watcher.wait_for_chat_model(),
        )
        .await;
        Self {
            url: format!("http://{address}/v1/completions"),
            client: reqwest::Client::builder().no_proxy().build().unwrap(),
            cancel,
            service,
            watcher: watcher_task,
        }
    }

    #[allow(dead_code)] // only the router suite sends chat requests
    pub fn chat(&self, body: &serde_json::Value) -> reqwest::RequestBuilder {
        self.client
            .post(self.url.replace("/v1/completions", "/v1/chat/completions"))
            .json(body)
    }

    pub fn generate(&self, model: &str, is_streaming: bool) -> reqwest::RequestBuilder {
        self.generate_tokens(model, is_streaming, 3)
    }

    /// A non-streaming completion of `prompt`.
    #[allow(dead_code)] // the direct suite only
    pub fn complete(&self, model: &str, prompt: &str) -> reqwest::RequestBuilder {
        self.client.post(&self.url).json(&serde_json::json!({
            "model": model, "prompt": prompt, "max_tokens": 2,
            "temperature": 0, "ignore_eos": true,
        }))
    }

    pub fn generate_tokens(
        &self,
        model: &str,
        is_streaming: bool,
        max_tokens: u32,
    ) -> reqwest::RequestBuilder {
        self.client.post(&self.url).json(&serde_json::json!({
            "model": model, "prompt": "hello", "max_tokens": max_tokens,
            "stream": is_streaming, "temperature": 0, "ignore_eos": true,
            "nvext": {"extra_fields": ["completion_token_ids"]},
        }))
    }

    pub async fn shutdown(mut self) {
        self.cancel.cancel();
        bounded("HTTP frontend shutdown", &mut self.service)
            .await
            .unwrap()
            .unwrap();
        self.watcher.abort();
        let _ = (&mut self.watcher).await;
    }
}

impl Drop for Frontend {
    fn drop(&mut self) {
        self.cancel.cancel();
        self.service.abort();
        self.watcher.abort();
    }
}

pub struct Process {
    child: Child,
    stdout: PathBuf,
    stderr: PathBuf,
}

impl Process {
    fn spawn<F: ProcessFixture>(
        env: &Environment,
        endpoint: &str,
        mode: DisaggregationMode,
        deadline: u64,
        from_env: bool,
        grace_secs: u64,
        extra: &[&str],
    ) -> Self {
        use std::os::unix::process::CommandExt;
        let role = match mode {
            DisaggregationMode::Aggregated => "agg",
            DisaggregationMode::Prefill => "prefill",
            DisaggregationMode::Decode => "decode",
            DisaggregationMode::Encode => "encode",
        };
        // Several children can share a role, so number their logs.
        static SPAWNED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let index = SPAWNED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let stdout = env.root.path().join(format!("{role}-{index}.stdout"));
        let stderr = env.root.path().join(format!("{role}-{index}.stderr"));
        let mut command = F::command(&env.model);
        command.args(extra);
        for (key, _) in std::env::vars_os() {
            let key_text = key.to_string_lossy();
            if key_text.starts_with("DYN_")
                || key_text.starts_with("NATS_")
                || key_text.starts_with("ETCD_")
            {
                command.env_remove(key);
            }
        }
        if from_env {
            command.env("DYN_SIDECAR_GRPC_ENDPOINT", endpoint);
        } else {
            command.args(["--grpc-endpoint", endpoint]);
        }
        #[cfg(target_os = "linux")]
        {
            let parent_pid = std::process::id() as libc::pid_t;
            // SAFETY: the post-fork callback only uses syscalls and constructs an errno value.
            unsafe {
                command.pre_exec(move || {
                    if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL) != 0 {
                        return Err(std::io::Error::last_os_error());
                    }
                    if libc::getppid() != parent_pid {
                        libc::_exit(1);
                    }
                    Ok(())
                });
            }
        }
        let child = command
            .args([
                "--grpc-connections",
                "1",
                "--grpc-connect-attempt-timeout-secs",
                "1",
                "--grpc-startup-deadline-secs",
                &deadline.to_string(),
                "--namespace",
                &env.namespace,
                "--component",
                "backend",
                "--disaggregation-mode",
                role,
                "--discovery-backend",
                "file",
                "--request-plane",
                "tcp",
                "--response-plane",
                "tcp",
                "--event-plane",
                "zmq",
            ])
            // CLI overrides must reach the runtime before discovery or connection setup.
            .env("DYN_DISCOVERY_BACKEND", "invalid-backend")
            .env("DYN_FILE_KV", env.root.path().join("discovery"))
            .env("DYN_REQUEST_PLANE", "invalid-transport")
            .env("DYN_RESPONSE_PLANE", "invalid-transport")
            .env("DYN_EVENT_PLANE", "invalid-transport")
            .env("DYN_SYSTEM_HOST", "127.0.0.1")
            .env("DYN_SYSTEM_PORT", "0")
            .env("DYN_HEALTH_CHECK_ENABLED", "false")
            .env("DYN_LOGGING_JSONL", "1")
            .env(
                "DYN_GRACEFUL_SHUTDOWN_GRACE_PERIOD_SECS",
                grace_secs.to_string(),
            )
            .env("DYN_WORKER_GRACEFUL_SHUTDOWN_TIMEOUT", "2")
            .env("DYN_RUNTIME_GRACEFUL_SHUTDOWN_TIMEOUT_SECS", "3")
            .env("DYN_PREFILL_DRAIN_TIMEOUT_S", "0")
            .env("HF_HUB_OFFLINE", "1")
            .env("TRANSFORMERS_OFFLINE", "1")
            .stdout(Stdio::from(std::fs::File::create(&stdout).unwrap()))
            .stderr(Stdio::from(std::fs::File::create(&stderr).unwrap()))
            .process_group(0)
            .spawn()
            .unwrap();
        Self {
            child,
            stdout,
            stderr,
        }
    }

    pub fn signal(&self, signal: i32) {
        // The child owns this process group; never signal a shared parent group.
        assert_eq!(unsafe { libc::kill(-(self.child.id() as i32), signal) }, 0);
    }

    pub fn is_running(&mut self) -> bool {
        self.child.try_wait().unwrap().is_none()
    }

    pub async fn exit(&mut self) -> ExitStatus {
        tokio::time::timeout(Duration::from_secs(10), async {
            loop {
                if let Some(status) = self.child.try_wait().unwrap() {
                    return status;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap_or_else(|_| panic!("sidecar did not exit\n{}", self.logs()))
    }

    pub fn logs(&self) -> String {
        format!(
            "stdout:\n{}\nstderr:\n{}",
            std::fs::read_to_string(&self.stdout).unwrap_or_default(),
            std::fs::read_to_string(&self.stderr).unwrap_or_default()
        )
    }

    pub async fn shutdown(&mut self) {
        self.signal(libc::SIGTERM);
        let status = self.exit().await;
        assert!(
            status.success(),
            "sidecar shutdown: {status}\n{}",
            self.logs()
        );
    }
}

impl Drop for Process {
    fn drop(&mut self) {
        if std::thread::panicking() {
            eprintln!("{}", self.logs());
        }
        if self.child.try_wait().ok().flatten().is_none() {
            unsafe {
                libc::kill(-(self.child.id() as i32), libc::SIGKILL);
            }
        }
        let _ = self.child.wait();
    }
}

pub async fn outputs(stream: ManyOut<Annotated<LLMEngineOutput>>) -> fixtures::Outputs {
    bounded(
        "Dynamo response completion",
        stream
            .filter_map(|item| async move {
                match item.into_data() {
                    Ok(Some(data)) => Some(Ok(data)),
                    Ok(None) => None,
                    Err(error) => Some(Err(error)),
                }
            })
            .collect(),
    )
    .await
}

pub struct Gate {
    pub endpoint: String,
    accepted: watch::Receiver<bool>,
    release: watch::Sender<bool>,
    cancel: CancellationToken,
    task: JoinHandle<()>,
}

impl Gate {
    pub async fn new(upstream: &str) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let endpoint = format!("http://{}", listener.local_addr().unwrap());
        let upstream = upstream.strip_prefix("http://").unwrap().to_string();
        let (accepted_tx, accepted) = watch::channel(false);
        let (release, release_rx) = watch::channel(false);
        let cancel = CancellationToken::new();
        let task_cancel = cancel.clone();
        let task = tokio::spawn(async move {
            let mut connections = JoinSet::new();
            loop {
                tokio::select! {
                    _ = task_cancel.cancelled() => break,
                    result = listener.accept() => {
                        let (mut downstream, _) = result.unwrap();
                        accepted_tx.send_replace(true);
                        let mut released = release_rx.clone();
                        let upstream = upstream.clone();
                        connections.spawn(async move {
                            released.wait_for(|ready| *ready).await.unwrap();
                            if let Ok(mut upstream) = TcpStream::connect(upstream).await {
                                let _ = tokio::io::copy_bidirectional(&mut downstream, &mut upstream).await;
                            }
                        });
                    }
                    _ = connections.join_next(), if !connections.is_empty() => {}
                }
            }
            connections.abort_all();
            while connections.join_next().await.is_some() {}
        });
        Self {
            endpoint,
            accepted,
            release,
            cancel,
            task,
        }
    }

    pub async fn accepted(&mut self) {
        bounded(
            "native TCP connection attempt",
            self.accepted.wait_for(|accepted| *accepted),
        )
        .await
        .unwrap();
    }
    pub fn release(&self) {
        self.release.send_replace(true);
    }
    pub async fn shutdown(mut self) {
        self.cancel.cancel();
        bounded("TCP gate shutdown", &mut self.task).await.unwrap();
    }
}

impl Drop for Gate {
    fn drop(&mut self) {
        self.cancel.cancel();
        self.task.abort();
    }
}
