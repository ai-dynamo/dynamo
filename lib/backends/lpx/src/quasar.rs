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
/// vLLM raises a positive temperature below this value to this value.
const MIN_TEMPERATURE: f64 = 1e-2;
/// The limit of one status request and of one connect attempt.
const PROBE_TIMEOUT: Duration = Duration::from_secs(5);
/// The time between two status requests.
const READY_RETRY_INTERVAL: Duration = Duration::from_secs(2);

/// The sampling values of a request, as vLLM uses them.
struct Sampling {
    temperature: f64,
    top_p: f64,
    top_k: i32,
}

impl Sampling {
    /// Applies the rules of the vLLM sampling parameters to the values of a
    /// request. vLLM gets the temperature and `top_p` as 32-bit floats and
    /// uses them as 64-bit floats. It raises a positive temperature below
    /// 0.01 to 0.01. After that, a temperature below 1e-5 is greedy decoding,
    /// which ignores `top_p` and `top_k`.
    ///
    /// The draft decoder and the digest must have the values after these
    /// rules. If not, the target decoder computes a different digest for the
    /// same request and refuses the session.
    fn as_vllm_uses(temperature: Option<f32>, top_p: Option<f32>, top_k: Option<i32>) -> Self {
        let mut temperature = f64::from(temperature.unwrap_or(1.0));
        let mut top_p = f64::from(top_p.unwrap_or(1.0));
        let mut top_k = top_k.unwrap_or(0).max(0);
        if temperature > 0.0 && temperature < MIN_TEMPERATURE {
            temperature = MIN_TEMPERATURE;
        }
        if temperature < GREEDY_TEMPERATURE {
            top_p = 1.0;
            top_k = 0;
        }
        Self {
            temperature,
            top_p,
            top_k,
        }
    }
}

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
        let Sampling {
            temperature,
            top_p,
            top_k,
        } = Sampling::as_vllm_uses(sampling.temperature, sampling.top_p, sampling.top_k);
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

    /// The line that opens a session. `producer_url` is the base URL of the
    /// draft prefill server that Dynamo selected. With it, Quasar also
    /// returns the mirror ID of the session. `cache_salt` is the cache salt
    /// of the request: the draft side keeps the prefix caches of two salts
    /// apart.
    fn open_frame(&self, producer_url: Option<&str>, cache_salt: Option<&str>) -> String {
        let mut frame = format!(
            r#"{{"version":2,"token_ids":{},"temperature":{},"top_p":{},"top_k":{},"seed":{},"max_output_tokens":{}"#,
            self.token_ids,
            python_float(self.temperature),
            python_float(self.top_p),
            self.top_k,
            self.seed,
            self.max_output_tokens,
        );
        if let Some(url) = producer_url {
            // `Value` writes the URL as a JSON string.
            let url = Value::from(url);
            let _ = write!(frame, r#","include_mirror_id":true,"producer_url":{url}"#);
        }
        if let Some(salt) = cache_salt {
            let salt = Value::from(salt);
            let _ = write!(frame, r#","cache_salt":{salt}"#);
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
        producer_url: Option<&str>,
        cache_salt: Option<&str>,
    ) -> Result<Self, DynamoError> {
        socket.set_nodelay(true).map_err(disconnected)?;
        let (reader, mut writer) = socket.into_split();
        writer
            .write_all(prompt.open_frame(producer_url, cache_salt).as_bytes())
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

/// The Quasar rank in the Pod of the adapter.
///
/// One Quasar draft decoder has a rank in each Pod, and only rank 0 accepts
/// sessions. The adapter that serves is in the Pod of rank 0, thus it has no
/// list of hosts and looks for no rank.
pub(crate) struct Quasar {
    host: String,
    session_port: u16,
    status_port: u16,
    http: reqwest::Client,
}

impl Quasar {
    pub(crate) fn new(
        host: String,
        session_port: u16,
        status_port: u16,
        http: reqwest::Client,
    ) -> Self {
        Self {
            host,
            session_port,
            status_port,
            http,
        }
    }

    /// The text that the status port gives for `/readyz`, if it answers.
    async fn readyz(&self) -> Option<String> {
        let url = format!("http://{}:{}/readyz", self.host, self.status_port);
        let status = async {
            let response = self.http.get(url).send().await.ok()?;
            Some(response.text().await.ok()?.trim().to_owned())
        };
        timeout(PROBE_TIMEOUT, status).await.ok().flatten()
    }

    /// Waits until Quasar accepts sessions: the status port answers `/readyz`
    /// with `ready`. Returns false when the answer is `rank`. That Quasar is
    /// not rank 0 and accepts no session at all.
    pub(crate) async fn wait_ready(&self) -> bool {
        loop {
            let state = self.readyz().await;
            match state.as_deref() {
                Some("ready") => return true,
                Some("rank") => return false,
                _ => {}
            }
            tracing::info!(
                host = self.host,
                port = self.status_port,
                ?state,
                "Waiting for the draft decoder"
            );
            sleep(READY_RETRY_INTERVAL).await;
        }
    }

    /// Connects to the session port.
    pub(crate) async fn connect(&self) -> Result<TcpStream, DynamoError> {
        let address = (self.host.as_str(), self.session_port);
        match timeout(PROBE_TIMEOUT, TcpStream::connect(address)).await {
            Ok(Ok(socket)) => Ok(socket),
            Ok(Err(error)) => Err(cannot_connect(format!(
                "the draft decoder refused the session connection: {error}"
            ))),
            Err(_) => Err(cannot_connect(
                "the draft decoder did not accept the session connection in time",
            )),
        }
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

    /// The digests are the output of the digest function of the LPU plugin
    /// for the values that vLLM has after its sampling rules. vLLM gets the
    /// temperature as a 32-bit float: 0.001 and 0.01 are then below 0.01.
    #[test]
    fn digest_and_open_frame_follow_the_sampling_rules_of_vllm() {
        for (temperature, used, top_p, top_k, sha256) in [
            (
                0.0,
                "0.0",
                "1.0",
                0,
                "fc74d65b47623c5813cc059b04494c6b44dd398ed7ce77c0282ee052dbaab869",
            ),
            (
                0.001,
                "0.01",
                "0.5",
                40,
                "4ebc4fbc37bfb72c85c6841d6e8909797d218b3f7ba27e8fa160a60ada1095a8",
            ),
            (
                0.01,
                "0.01",
                "0.5",
                40,
                "4ebc4fbc37bfb72c85c6841d6e8909797d218b3f7ba27e8fa160a60ada1095a8",
            ),
            (
                1.0,
                "1.0",
                "0.5",
                40,
                "b791e83ac65595b4bd31c043d0ee584bb3bb2a40eb1bac835dba0e9a3833f3d7",
            ),
        ] {
            let prompt = prompt(
                vec![5, 0, 200008],
                SamplingOptions {
                    temperature: Some(temperature),
                    top_p: Some(0.5),
                    top_k: Some(40),
                    seed: Some(7),
                    ..Default::default()
                },
                Some(9),
            )
            .unwrap();
            assert_eq!(
                prompt.canonical(),
                format!(
                    r#"{{"max_output_tokens":9,"seed":7,"temperature":{used},"token_ids":[5,0,200008],"top_k":{top_k},"top_p":{top_p}}}"#
                ),
                "temperature {temperature}"
            );
            assert_eq!(prompt.sha256(), sha256, "temperature {temperature}");
            // The draft decoder gets the same values as the digest.
            let frame: Value = serde_json::from_str(&prompt.open_frame(None, None)).unwrap();
            assert_eq!(
                frame,
                json!({
                    "version": 2,
                    "token_ids": [5, 0, 200008],
                    "temperature": used.parse::<f64>().unwrap(),
                    "top_p": top_p.parse::<f64>().unwrap(),
                    "top_k": top_k,
                    "seed": 7,
                    "max_output_tokens": 9,
                }),
                "temperature {temperature}"
            );
        }
    }

    /// Two requests with the same tokens and different cache salts give two
    /// different open frames. A request without a salt has no field. The
    /// digest does not change: the target decoder calculates it without the
    /// salt.
    #[test]
    fn open_frame_has_the_cache_salt_of_the_request() {
        let sampling = SamplingOptions {
            seed: Some(7),
            ..Default::default()
        };
        let prompt = prompt(vec![5, 0, 200008], sampling, Some(9)).unwrap();
        let frame = |salt| -> Value {
            let frame = prompt.open_frame(Some("http://draft-prefill:18481"), salt);
            assert!(frame.ends_with("}\n"), "{frame}");
            serde_json::from_str(&frame).unwrap()
        };
        let (none, a, b) = (
            frame(None),
            frame(Some("tenant-a")),
            frame(Some("tenant-b")),
        );
        assert_eq!(none.get("cache_salt"), None);
        assert_eq!(a["cache_salt"], json!("tenant-a"));
        assert_eq!(b["cache_salt"], json!("tenant-b"));
        assert_eq!(a["token_ids"], b["token_ids"]);
        assert_ne!(a, b);
        // The salt is a JSON string: the frame stays one line.
        let quoted = frame(Some("a\"b\nc"));
        assert_eq!(quoted["cache_salt"], json!("a\"b\nc"));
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
