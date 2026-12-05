// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use anyhow::Result;
use base64::{Engine as _, engine::general_purpose};
use dynamo_multimodal::fetch::MediaFetcher;

// Raw encoded media data (.png, .mp4, ...), optionally b64-encoded
#[derive(Debug)]
pub struct EncodedMediaData {
    pub(crate) bytes: Vec<u8>,
    pub(crate) b64_encoded: bool,
}

impl EncodedMediaData {
    pub fn from_bytes(bytes: Vec<u8>) -> Self {
        Self {
            bytes,
            b64_encoded: false,
        }
    }

    // Handles both web URLs (will download the bytes) and data URLs (will keep b64-encoded)
    pub async fn from_url(url: &url::Url, fetcher: &MediaFetcher) -> Result<Self> {
        let (bytes, b64_encoded) = match url.scheme() {
            "data" => {
                let base64_data = url
                    .as_str()
                    .split_once(',')
                    .ok_or_else(|| anyhow::anyhow!("Invalid media data URL format"))?
                    .1;
                anyhow::ensure!(!base64_data.is_empty(), "Media data URL is empty");
                (base64_data.as_bytes().to_vec(), true)
            }
            "http" | "https" => (fetcher.fetch(url.to_string()).await?, false),
            scheme => anyhow::bail!("Unsupported media URL scheme: {scheme}"),
        };

        Ok(Self { bytes, b64_encoded })
    }

    // Potentially decodes b64 bytes
    pub fn into_bytes(self) -> Result<Vec<u8>> {
        if self.b64_encoded {
            Ok(general_purpose::STANDARD.decode(self.bytes)?)
        } else {
            Ok(self.bytes)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_fetcher() -> MediaFetcher {
        MediaFetcher::new(dynamo_multimodal::fetch::FetchPolicy::with_internal_access(
            true,
        ))
        .unwrap()
    }

    async fn assert_http_download_capped(chunked: bool) {
        use dynamo_multimodal::{MmError, fetch::MAX_FETCH_BYTES};
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0))
            .await
            .unwrap();
        let address = listener.local_addr().unwrap();
        let origin = tokio::spawn(async move {
            let (mut connection, _) = listener.accept().await.unwrap();
            let mut byte = [0];
            let mut head = Vec::new();
            while !head.ends_with(b"\r\n\r\n") {
                connection.read_exact(&mut byte).await.unwrap();
                head.push(byte[0]);
            }
            if chunked {
                connection
                    .write_all(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n")
                    .await
                    .unwrap();
                let chunk = vec![0; 64 * 1024];
                let mut remaining = MAX_FETCH_BYTES + 1;
                while remaining > 0 {
                    let len = remaining.min(chunk.len() as u64) as usize;
                    connection
                        .write_all(format!("{len:x}\r\n").as_bytes())
                        .await
                        .unwrap();
                    connection.write_all(&chunk[..len]).await.unwrap();
                    connection.write_all(b"\r\n").await.unwrap();
                    remaining -= len as u64;
                }
                // No terminator: rejection must happen before EOF.
            } else {
                connection
                    .write_all(
                        format!(
                            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n",
                            MAX_FETCH_BYTES + 1
                        )
                        .as_bytes(),
                    )
                    .await
                    .unwrap();
                // No body: the declared size alone must reject the download.
            }
            let _ = connection.read(&mut byte).await;
        });
        let url = format!("http://{address}/media").parse().unwrap();
        let client = test_fetcher();
        let result = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            EncodedMediaData::from_url(&url, &client),
        )
        .await;
        origin.abort();
        let _ = origin.await;
        let error = result
            .expect("oversized media must be rejected before EOF")
            .expect_err("oversized media must not be buffered");
        assert!(
            matches!(
                error.downcast_ref::<MmError>(),
                Some(MmError::LimitExceeded { .. })
            ),
            "expected a download size limit: {error:#}"
        );
    }

    #[tokio::test]
    async fn oversized_content_length_is_rejected_before_reading_body() {
        assert_http_download_capped(false).await;
    }

    #[tokio::test]
    async fn oversized_chunked_response_is_rejected_before_eof() {
        assert_http_download_capped(true).await;
    }

    #[tokio::test]
    async fn test_from_base64() {
        // Simple base64 encoded "test" string: dGVzdA==
        let data_url = url::Url::parse("data:text/plain;base64,dGVzdA==").unwrap();
        let client = test_fetcher();

        let result = EncodedMediaData::from_url(&data_url, &client)
            .await
            .unwrap();

        assert!(result.b64_encoded);
        assert_eq!(result.bytes, b"dGVzdA==");
        let decoded = result.into_bytes().unwrap();
        assert_eq!(decoded, b"test");
    }

    #[tokio::test]
    async fn test_from_empty_base64() {
        let data_url = url::Url::parse("data:text/plain;base64,").unwrap();
        let client = test_fetcher();

        let result = EncodedMediaData::from_url(&data_url, &client).await;
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn test_from_invalid_base64() {
        let data_url = url::Url::parse("data:invalid").unwrap();
        let client = test_fetcher();

        let result = EncodedMediaData::from_url(&data_url, &client).await;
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
        let client = test_fetcher();

        let result = EncodedMediaData::from_url(&url, &client).await.unwrap();

        assert!(!result.b64_encoded);
        assert_eq!(result.bytes, b"test data");
        let decoded = result.into_bytes().unwrap();
        assert_eq!(decoded, b"test data");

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
        let client = test_fetcher();
        let result = EncodedMediaData::from_url(&url, &client).await;
        assert!(result.is_err());

        mock.assert_async().await;
    }

    #[tokio::test]
    async fn test_from_unsupported_scheme() {
        let ftp_url = url::Url::parse("ftp://example.com/image.png").unwrap();
        let client = test_fetcher();

        let result = EncodedMediaData::from_url(&ftp_url, &client).await;
        assert!(result.is_err());
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("Unsupported media URL scheme")
        );
    }
}
