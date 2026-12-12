// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Client of the draft session protocol of Quasar.
//!
//! A session is one TCP connection with JSON lines in the two directions. The
//! client sends one line that opens the session. Quasar answers "ready", then
//! "prefilled". The client closes the write side of the connection to end the
//! session, and Quasar answers "released".

use std::fmt::Write as _;
use std::time::Duration;

use dynamo_backend_common::error::{backend_error, cannot_connect, invalid_argument};
use dynamo_backend_common::{BackendError, DynamoError, PreprocessedRequest};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::net::tcp::{OwnedReadHalf, OwnedWriteHalf};
use tokio::time::{sleep, timeout};

/// The largest reply line that Quasar sends.
const REPLY_LIMIT: usize = 1024;
/// The largest session ID that Quasar gives.
const MAX_REQUEST_ID: u64 = 0x7FFF_FFFF;
/// The refusal of a Quasar that has no free session.
const FULL: &str = "draft session capacity is occupied";
/// Below this temperature vLLM decodes greedily.
const GREEDY_TEMPERATURE: f64 = 1e-5;
/// The limit of one status request and of one connect attempt.
const PROBE_TIMEOUT: Duration = Duration::from_secs(5);
/// The time between two searches for the head.
const HEAD_RETRY_INTERVAL: Duration = Duration::from_secs(2);

/// The prompt and the sampling values of one session.
///
/// The target decoder computes [`Prompt::sha256`] from the values that vLLM
/// gets over gRPC, and compares it with the value in the session descriptor.
/// The values here are thus the values of that request, not the values that
/// the client sent.
pub(crate) struct Prompt {
    /// The token IDs as a compact JSON array.
    token_ids: String,
    temperature: f64,
    top_p: f64,
    top_k: i32,
    seed: i64,
    max_output_tokens: u32,
}

impl Prompt {
    pub(crate) fn of(request: &PreprocessedRequest) -> Result<Self, DynamoError> {
        let sampling = &request.sampling_options;
        let seed = sampling
            .seed
            .ok_or_else(|| invalid_argument("a draft session needs a seed"))?;
        let max_output_tokens = request
            .stop_conditions
            .max_tokens
            .ok_or_else(|| invalid_argument("a draft session needs max_tokens"))?;
        // vLLM gets the two values as 32-bit floats and hashes them as 64-bit
        // floats.
        let temperature = f64::from(sampling.temperature.unwrap_or(1.0));
        let mut top_p = f64::from(sampling.top_p.unwrap_or(1.0));
        let mut top_k = sampling.top_k.unwrap_or(0).max(0);
        if temperature < GREEDY_TEMPERATURE {
            top_p = 1.0;
            top_k = 0;
        }
        let mut token_ids = String::with_capacity(request.token_ids.len() * 7 + 2);
        token_ids.push('[');
        for (index, id) in request.token_ids.iter().enumerate() {
            if index > 0 {
                token_ids.push(',');
            }
            let _ = write!(token_ids, "{id}");
        }
        token_ids.push(']');
        Ok(Self {
            token_ids,
            temperature,
            top_p,
            top_k,
            seed,
            max_output_tokens,
        })
    }

    /// The line that opens a session. `producer_index` is the draft prefill
    /// server that Dynamo selected. With it, Quasar also returns the mirror ID
    /// of the session.
    fn open_frame(&self, producer_index: Option<u32>) -> String {
        let mut frame = format!(
            r#"{{"version":2,"token_ids":{},"temperature":{},"top_p":{},"top_k":{},"seed":{},"max_output_tokens":{}"#,
            self.token_ids,
            python_float(self.temperature),
            python_float(self.top_p),
            self.top_k,
            self.seed,
            self.max_output_tokens,
        );
        if let Some(index) = producer_index {
            let _ = write!(
                frame,
                r#","include_mirror_id":true,"producer_index":{index}"#
            );
        }
        frame.push_str("}\n");
        frame
    }

    /// The text that the two sides hash: the prompt object with sorted keys,
    /// as Python `json.dumps(prompt, sort_keys=True, separators=(",", ":"))`
    /// writes it.
    fn canonical(&self) -> String {
        format!(
            r#"{{"max_output_tokens":{},"seed":{},"temperature":{},"token_ids":{},"top_k":{},"top_p":{}}}"#,
            self.max_output_tokens,
            self.seed,
            python_float(self.temperature),
            self.token_ids,
            self.top_k,
            python_float(self.top_p),
        )
    }

    /// The SHA-256 of [`Self::canonical`], in hexadecimal.
    pub(crate) fn sha256(&self) -> String {
        let mut text = String::with_capacity(64);
        for byte in Sha256::digest(self.canonical()) {
            let _ = write!(text, "{byte:02x}");
        }
        text
    }
}

/// `value` as Python `repr` writes a float: the shortest digits that give the
/// same value again, with an exponent below 1e-4 and from 1e16.
fn python_float(value: f64) -> String {
    let sign = if value.is_sign_negative() { "-" } else { "" };
    let value = value.abs();
    if value == 0.0 {
        return format!("{sign}0.0");
    }
    // Rust and Python print the same number of digits. When two digit strings
    // are equally near to the value, Python rounds the exact value half to
    // even, as a format with a set precision does.
    let shortest = format!("{value:e}");
    let count = shortest
        .bytes()
        .take_while(|byte| *byte != b'e')
        .filter(u8::is_ascii_digit)
        .count();
    let precision = count - 1;
    let scientific = format!("{value:.precision$e}");
    let (mantissa, exponent) = scientific
        .split_once('e')
        .expect("the format has an exponent");
    let exponent: i32 = exponent.parse().expect("the exponent is an integer");
    let digits: String = mantissa.chars().filter(char::is_ascii_digit).collect();
    if !(-4..16).contains(&exponent) {
        let (first, rest) = digits.split_at(1);
        let point = if rest.is_empty() { "" } else { "." };
        let direction = if exponent < 0 { '-' } else { '+' };
        return format!(
            "{sign}{first}{point}{rest}e{direction}{:02}",
            exponent.abs()
        );
    }
    if exponent < 0 {
        let zeros = "0".repeat((-exponent - 1) as usize);
        return format!("{sign}0.{zeros}{digits}");
    }
    let whole = exponent as usize + 1;
    if digits.len() <= whole {
        let zeros = "0".repeat(whole - digits.len());
        return format!("{sign}{digits}{zeros}.0");
    }
    let (integer, fraction) = digits.split_at(whole);
    format!("{sign}{integer}.{fraction}")
}

fn disconnected(error: std::io::Error) -> DynamoError {
    backend_error(
        BackendError::Disconnected,
        format!("the draft session connection failed: {error}"),
    )
}

fn unexpected(reply: &Value) -> DynamoError {
    backend_error(
        BackendError::Unknown,
        format!("the draft decoder sent a reply that is not expected: {reply}"),
    )
}

/// The reply lines of one session.
struct Replies {
    socket: OwnedReadHalf,
    /// The bytes after the last complete line. They stay here when the caller
    /// drops [`Replies::next`] before it completes.
    pending: Vec<u8>,
}

impl Replies {
    async fn next(&mut self) -> Result<Value, DynamoError> {
        let end = loop {
            if let Some(end) = self.pending.iter().position(|byte| *byte == b'\n') {
                break end;
            }
            if self.pending.len() > REPLY_LIMIT {
                return Err(backend_error(
                    BackendError::Unknown,
                    "the draft decoder sent a reply that is too long",
                ));
            }
            let mut chunk = [0u8; REPLY_LIMIT];
            let read = self.socket.read(&mut chunk).await.map_err(disconnected)?;
            if read == 0 {
                return Err(backend_error(
                    BackendError::Disconnected,
                    "the draft decoder closed the session connection",
                ));
            }
            self.pending.extend_from_slice(&chunk[..read]);
        };
        let line: Vec<u8> = self.pending.drain(..=end).collect();
        serde_json::from_slice(&line).map_err(|error| {
            backend_error(
                BackendError::Unknown,
                format!("the draft decoder sent a reply that is not JSON: {error}"),
            )
        })
    }
}

/// The session ID and the mirror ID of an admission reply.
fn admitted(reply: &Value) -> Result<(u64, Option<u64>), DynamoError> {
    if let Some(refusal) = reply.get("error").and_then(Value::as_str) {
        return Err(if refusal == FULL {
            backend_error(
                BackendError::WorkerOverloaded,
                format!("the draft decoder has no free session: {refusal}"),
            )
        } else {
            invalid_argument(format!("the draft decoder refused the session: {refusal}"))
        });
    }
    let ready = match reply.get("ready_with_mirror") {
        Some(pair) => pair["request_id"]
            .as_u64()
            .zip(pair["mirror_id"].as_u64())
            .map(|(request_id, mirror_id)| (request_id, Some(mirror_id))),
        None => reply["ready"].as_u64().map(|request_id| (request_id, None)),
    };
    ready
        .filter(|(request_id, _)| (1..=MAX_REQUEST_ID).contains(request_id))
        .ok_or_else(|| unexpected(reply))
}

/// One open session.
pub(crate) struct Session {
    /// The ID that Quasar gave to the session. The target decoder uses it in
    /// each exchange with Quasar.
    pub(crate) request_id: u64,
    /// The ID of the prompt mirror at the draft prefill server. Quasar gives
    /// it only to a session that names a draft prefill server.
    pub(crate) mirror_id: Option<u64>,
    replies: Replies,
    writer: OwnedWriteHalf,
    prefilled: bool,
}

impl Session {
    /// Opens a session on `socket` and waits for the admission reply.
    pub(crate) async fn open(
        socket: TcpStream,
        prompt: &Prompt,
        producer_index: Option<u32>,
    ) -> Result<Self, DynamoError> {
        socket.set_nodelay(true).map_err(disconnected)?;
        let (reader, mut writer) = socket.into_split();
        writer
            .write_all(prompt.open_frame(producer_index).as_bytes())
            .await
            .map_err(disconnected)?;
        let mut replies = Replies {
            socket: reader,
            pending: Vec::new(),
        };
        let (request_id, mirror_id) = admitted(&replies.next().await?)?;
        Ok(Self {
            request_id,
            mirror_id,
            replies,
            writer,
            prefilled: false,
        })
    }

    /// Waits for "prefilled". When this call completed one time, a subsequent
    /// call returns immediately.
    pub(crate) async fn prefilled(&mut self) -> Result<(), DynamoError> {
        if self.prefilled {
            return Ok(());
        }
        let reply = self.replies.next().await?;
        if reply != json!({"prefilled": self.request_id}) {
            return Err(unexpected(&reply));
        }
        self.prefilled = true;
        Ok(())
    }

    /// Waits for a fault. Between "prefilled" and the close, Quasar sends
    /// nothing, thus each reply and each disconnect is a fault.
    pub(crate) async fn fault(&mut self) -> DynamoError {
        match self.replies.next().await {
            Ok(reply) => unexpected(&reply),
            Err(error) => error,
        }
    }

    /// Closes the write side of the connection and waits for "released".
    /// "prefilled" can come first.
    pub(crate) async fn close(mut self) -> Result<(), DynamoError> {
        self.writer.shutdown().await.map_err(disconnected)?;
        loop {
            let reply = self.replies.next().await?;
            if !self.prefilled && reply == json!({"prefilled": self.request_id}) {
                self.prefilled = true;
            } else if reply == json!({"released": self.request_id}) {
                return Ok(());
            } else {
                return Err(unexpected(&reply));
            }
        }
    }
}

/// Finds the Quasar rank that owns the session listener.
///
/// One Quasar draft decoder has a rank on each host, and only rank 0, the
/// head, accepts sessions. The head is the host whose status port answers
/// `/readyz` with `ready` and whose session port accepts a connection.
pub(crate) struct Head {
    hosts: Vec<String>,
    session_port: u16,
    status_port: u16,
    http: reqwest::Client,
    current: tokio::sync::Mutex<Option<String>>,
}

impl Head {
    pub(crate) fn new(
        hosts: Vec<String>,
        session_port: u16,
        status_port: u16,
        http: reqwest::Client,
    ) -> Self {
        Self {
            hosts,
            session_port,
            status_port,
            http,
            current: tokio::sync::Mutex::new(None),
        }
    }

    async fn is_ready(&self, host: &str) -> bool {
        let url = format!("http://{host}:{}/readyz", self.status_port);
        let status = async {
            let response = self.http.get(url).send().await.ok()?;
            let is_success = response.status().is_success();
            let body = response.text().await.ok()?;
            Some(is_success && body.trim() == "ready")
        };
        matches!(timeout(PROBE_TIMEOUT, status).await, Ok(Some(true)))
    }

    async fn connect_to(&self, host: &str) -> std::io::Result<TcpStream> {
        match timeout(PROBE_TIMEOUT, TcpStream::connect((host, self.session_port))).await {
            Ok(result) => result,
            Err(_) => Err(std::io::ErrorKind::TimedOut.into()),
        }
    }

    /// Looks at each host one time.
    async fn find(&self) -> Option<String> {
        for host in &self.hosts {
            if self.is_ready(host).await && self.connect_to(host).await.is_ok() {
                return Some(host.clone());
            }
        }
        None
    }

    /// Waits until a host is the head.
    pub(crate) async fn wait(&self) -> String {
        loop {
            if let Some(host) = self.find().await {
                tracing::info!(host, "Found the head of the draft decoder");
                *self.current.lock().await = Some(host.clone());
                return host;
            }
            tracing::info!(hosts = ?self.hosts, "Waiting for the head of the draft decoder");
            sleep(HEAD_RETRY_INTERVAL).await;
        }
    }

    /// Connects to the session port of the head. If the connection fails,
    /// this function finds the head again and tries one more time.
    pub(crate) async fn connect(&self) -> Result<TcpStream, DynamoError> {
        let known = self.current.lock().await.clone();
        if let Some(host) = &known
            && let Ok(socket) = self.connect_to(host).await
        {
            return Ok(socket);
        }
        let mut current = self.current.lock().await;
        *current = self.find().await;
        let Some(host) = current.as_deref() else {
            return Err(cannot_connect(
                "no host of the draft decoder accepts sessions",
            ));
        };
        tracing::info!(host, "Found the head of the draft decoder again");
        self.connect_to(host).await.map_err(|error| {
            cannot_connect(format!(
                "the head of the draft decoder refused the session connection: {error}"
            ))
        })
    }
}

#[cfg(test)]
mod tests {
    use dynamo_backend_common::{SamplingOptions, StopConditions};

    use super::*;

    fn prompt(
        token_ids: Vec<u32>,
        sampling: SamplingOptions,
        max_tokens: Option<u32>,
    ) -> Result<Prompt, DynamoError> {
        let request = PreprocessedRequest::builder()
            .model("draft".to_string())
            .token_ids(token_ids)
            .sampling_options(sampling)
            .stop_conditions(StopConditions {
                max_tokens,
                ..Default::default()
            })
            .output_options(Default::default())
            .build()
            .expect("request");
        Prompt::of(&request)
    }

    /// The test vector of the LPU plugin, which computes the same digest in
    /// Python.
    #[test]
    fn digest_is_the_hash_of_the_python_json_text() {
        let prompt = prompt(
            vec![5, 0, 200008],
            SamplingOptions {
                temperature: Some(1.0),
                top_p: Some(0.5),
                top_k: Some(0),
                seed: Some(7),
                ..Default::default()
            },
            Some(9),
        )
        .unwrap();
        let canonical = r#"{"max_output_tokens":9,"seed":7,"temperature":1.0,"token_ids":[5,0,200008],"top_k":0,"top_p":0.5}"#;
        assert_eq!(prompt.canonical(), canonical);
        // `hashlib.sha256` of the text in CPython.
        assert_eq!(
            prompt.sha256(),
            "9030b73c19c7f5352d399b7d5ce7586c56a4fe7d3d1061ec9686fa45cec85935"
        );
    }

    #[test]
    fn digest_uses_the_values_that_vllm_gets() {
        // A 32-bit float, a top_k that is not set, and the defaults.
        let sampled = prompt(
            vec![1, 2],
            SamplingOptions {
                temperature: Some(0.7),
                top_k: Some(-1),
                seed: Some(7101),
                ..Default::default()
            },
            Some(16384),
        )
        .unwrap();
        assert_eq!(
            sampled.canonical(),
            r#"{"max_output_tokens":16384,"seed":7101,"temperature":0.699999988079071,"token_ids":[1,2],"top_k":0,"top_p":1.0}"#
        );
        // The greedy rule of vLLM.
        let greedy = prompt(
            vec![1, 2],
            SamplingOptions {
                temperature: Some(0.0),
                top_p: Some(0.5),
                top_k: Some(40),
                seed: Some(1),
                ..Default::default()
            },
            Some(8),
        )
        .unwrap();
        assert_eq!(
            greedy.canonical(),
            r#"{"max_output_tokens":8,"seed":1,"temperature":0.0,"token_ids":[1,2],"top_k":0,"top_p":1.0}"#
        );
        // The frontend stage makes the two values explicit.
        let seed = SamplingOptions {
            seed: Some(1),
            ..Default::default()
        };
        assert!(prompt(vec![1], SamplingOptions::default(), Some(8)).is_err());
        assert!(prompt(vec![1], seed, None).is_err());
    }

    #[test]
    fn floats_are_written_as_python_writes_them() {
        // The expected strings are the output of `repr` in CPython.
        for (value, expected) in [
            (1.0, "1.0"),
            (0.5, "0.5"),
            (0.95, "0.95"),
            (100.0, "100.0"),
            (0.0001, "0.0001"),
            (0.00001, "1e-05"),
            (1e-9, "1e-09"),
            (1.5e-7, "1.5e-07"),
            (1e15, "1000000000000000.0"),
            (1e16, "1e+16"),
            (f64::from(0.7_f32), "0.699999988079071"),
            (f64::from(0.1_f32), "0.10000000149011612"),
            (0.0, "0.0"),
        ] {
            assert_eq!(python_float(value), expected);
        }
    }
}
