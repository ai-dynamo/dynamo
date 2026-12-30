// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The failure counter is process-wide, so only one test per process records failures.

#[path = "common/ports.rs"]
mod ports;

use dynamo_llm::http::service::service_v2::HttpService;
use dynamo_metrics::request::DYNAM_FAILURES_TOTAL;
use ports::bind_random_port;
use prometheus::core::Collector;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio_util::sync::CancellationToken;

const LIMIT: usize = 1024 * 1024;

fn failures(class: &str) -> u64 {
    DYNAM_FAILURES_TOTAL
        .collect()
        .iter()
        .flat_map(|family| family.get_metric())
        .filter(|metric| {
            metric
                .get_label()
                .iter()
                .any(|label| label.name() == "class" && label.value() == class)
        })
        .map(|metric| metric.get_counter().value() as u64)
        .sum()
}

/// Valid zstd whose encoded size exceeds the limit: pseudo-random input does not compress.
fn oversized_zstd() -> Vec<u8> {
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let input: Vec<u8> = (0..LIMIT + 64 * 1024)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state as u8
        })
        .collect();
    let encoded = zstd::stream::encode_all(input.as_slice(), 1).unwrap();
    assert!(encoded.len() > LIMIT);
    encoded
}

/// Sends an oversized zstd request, either declared in `Content-Length` with no body
/// written or streamed as chunks, and reads the response even if the server closes
/// before reading the rest. A client library can fail on that early close.
async fn post_over_limit(
    port: u16,
    path: &str,
    declared: bool,
    encoded: &[u8],
) -> (u16, String, String) {
    let mut stream = tokio::net::TcpStream::connect(("127.0.0.1", port))
        .await
        .unwrap();
    let length = if declared {
        format!("Content-Length: {}", encoded.len())
    } else {
        "Transfer-Encoding: chunked".to_string()
    };
    let head = format!(
        "POST {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\
         Content-Type: application/json\r\nContent-Encoding: zstd\r\n\
         anthropic-version: 2023-06-01\r\n{length}\r\n\r\n"
    );
    stream.write_all(head.as_bytes()).await.unwrap();
    if !declared {
        let mut body = Vec::new();
        for chunk in encoded.chunks(64 * 1024) {
            body.extend_from_slice(format!("{:x}\r\n", chunk.len()).as_bytes());
            body.extend_from_slice(chunk);
            body.extend_from_slice(b"\r\n");
        }
        body.extend_from_slice(b"0\r\n\r\n");
        // The server may answer and close before reading everything; read the answer regardless.
        let _ = stream.write_all(&body).await;
    }
    // A reset after the response arrived still leaves the response readable.
    let mut response = Vec::new();
    let mut buffer = [0u8; 8192];
    while let Ok(Ok(read @ 1..)) =
        tokio::time::timeout(std::time::Duration::from_secs(5), stream.read(&mut buffer)).await
    {
        response.extend_from_slice(&buffer[..read]);
    }
    let response = String::from_utf8(response).unwrap();
    let (head, body) = response.split_once("\r\n\r\n").unwrap();
    let status = head[9..12].parse().unwrap();
    (status, head.to_ascii_lowercase(), body.to_string())
}

#[tokio::test]
async fn zstd_wire_overrun_renders_route_protocol_and_records_once() {
    temp_env::async_with_vars([("DYN_HTTP_BODY_LIMIT_MB", Some("1"))], async {
        let (listener, port) = bind_random_port().await;
        let service = HttpService::builder()
            .port(port)
            .enable_chat_endpoints(true)
            .enable_anthropic_endpoints(true)
            .build()
            .unwrap();
        let token = CancellationToken::new();
        let task = service.spawn_with_listener(token.clone(), listener).await;
        let health = format!("http://127.0.0.1:{port}/health");
        let client = reqwest::Client::builder()
            .no_proxy()
            .timeout(std::time::Duration::from_secs(1))
            .build()
            .unwrap();
        tokio::time::timeout(std::time::Duration::from_secs(5), async {
            while client.get(&health).send().await.is_err() {
                tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("HTTP service did not become ready");

        let encoded = oversized_zstd();
        for path in [
            "/v1/chat/completions",
            "/v1/messages",
            "/v1/messages/count_tokens",
        ] {
            for declared in [true, false] {
                let case = format!("{path} declared={declared}");
                let (payload_too_large, invalid) =
                    (failures("PayloadTooLarge"), failures("InvalidRequest"));
                let (status, head, body) = post_over_limit(port, path, declared, &encoded).await;
                assert_eq!(status, 413, "{case}: {body}");
                let error: serde_json::Value = serde_json::from_str(&body).unwrap();
                if path == "/v1/chat/completions" {
                    assert_eq!(error["code"], 413, "{case}: {error}");
                } else {
                    assert_eq!(error["type"], "error", "{case}: {error}");
                    assert_eq!(error["error"]["type"], "request_too_large", "{case}");
                    assert!(
                        error["error"]["message"]
                            .as_str()
                            .unwrap()
                            .contains("DYN_HTTP_BODY_LIMIT_MB"),
                        "{case}: {error}"
                    );
                    let request_id = error["request_id"].as_str().unwrap();
                    assert!(
                        head.contains(&format!("\r\nrequest-id: {request_id}")),
                        "{case}: {head}"
                    );
                }
                assert_eq!(failures("PayloadTooLarge"), payload_too_large + 1, "{case}");
                assert_eq!(failures("InvalidRequest"), invalid, "{case}");
            }
        }

        token.cancel();
        task.await.unwrap().unwrap();
    })
    .await;
}

#[tokio::test]
async fn zstd_wire_overrun_ignores_inherited_proxy() {
    let proxy = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let proxy_url = format!("http://{}", proxy.local_addr().unwrap());
    let mut command = tokio::process::Command::new(std::env::current_exe().unwrap());
    command.args([
        "--exact",
        "zstd_wire_overrun_renders_route_protocol_and_records_once",
        "--nocapture",
    ]);
    for name in [
        "HTTP_PROXY",
        "http_proxy",
        "HTTPS_PROXY",
        "https_proxy",
        "ALL_PROXY",
        "all_proxy",
    ] {
        command.env(name, &proxy_url);
    }
    command.env_remove("NO_PROXY").env_remove("no_proxy");
    let output = tokio::time::timeout(
        std::time::Duration::from_secs(30),
        command.kill_on_drop(true).output(),
    )
    .await
    .expect("zstd wire limit subprocess timed out")
    .expect("failed to start zstd wire limit subprocess");
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success() && stdout.contains("1 passed; 0 failed; 0 ignored;"),
        "zstd wire limit subprocess failed: {stdout}\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
}
