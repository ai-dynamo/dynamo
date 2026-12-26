// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Server-side storage for OpenAI Responses API objects.
//!
//! A stored response is one self-contained record: the response object as the
//! client received it, and every input item it was generated from. A request
//! that names it in `previous_response_id` replays those input items and the
//! response's output ahead of its own input, which is what a stateless client
//! would have sent. A record never depends on another record, so expiry,
//! eviction and deletion of one response cannot break a later one.
//!
//! The store is a key-value contract with three operations. This module holds
//! the contract and an in-memory backend for a single frontend process.

use std::time::Duration;

use async_trait::async_trait;
use bytes::Bytes;
use moka::policy::EvictionPolicy;
use moka::sync::Cache;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Default lifetime of a stored response.
pub const DEFAULT_TTL: Duration = Duration::from_secs(3600);
/// Default serialized bytes the memory backend may hold (256 MiB).
pub const DEFAULT_MAX_BYTES: u64 = 256 * 1024 * 1024;
/// Longest lifetime a stored response may be given (one year).
pub const MAX_TTL: Duration = Duration::from_secs(365 * 24 * 3600);

/// One stored response and what a later request needs to continue from it.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct StoredResponse {
    /// Id of the first response of the conversation. Every turn of a
    /// conversation carries the same value, which makes it a routing key.
    pub root_id: String,
    /// Every input item the response was generated from, oldest first, in the
    /// form a client sends them.
    pub input_items: Vec<Value>,
    /// The response object as it was returned to the client.
    pub response: Value,
}

impl StoredResponse {
    /// The items a continuation replays ahead of its own input: the stored
    /// input followed by the response's output.
    pub fn into_replay_items(mut self) -> Vec<Value> {
        let mut items = self.input_items;
        if let Some(Value::Array(output)) = self.response.get_mut("output").map(Value::take) {
            items.extend(output);
        }
        items
    }
}

#[derive(Debug, thiserror::Error)]
pub enum ResponseStoreError {
    /// The record is larger than the store accepts.
    #[error("response is too large to store ({bytes} bytes, limit {limit})")]
    TooLarge { bytes: u64, limit: u64 },
    /// The record would not read back, for example because it nests deeper
    /// than the JSON parser accepts.
    #[error("response cannot be read back once stored: {0}")]
    Unreadable(String),
    /// The backend could not be reached or failed.
    #[error("response store unavailable: {0}")]
    Unavailable(String),
}

/// Key-value storage for Responses API objects.
#[async_trait]
pub trait ResponseStore: Send + Sync {
    /// Store `record` under `key`, replacing any record already there.
    async fn put(&self, key: &str, record: StoredResponse) -> Result<(), ResponseStoreError>;

    /// The record under `key`, or `None` when it is unknown, deleted, expired
    /// or evicted.
    async fn get(&self, key: &str) -> Result<Option<StoredResponse>, ResponseStoreError>;

    /// Delete the record under `key`. Returns whether a live record was removed.
    async fn delete(&self, key: &str) -> Result<bool, ResponseStoreError>;
}

/// In-memory [`ResponseStore`] for one frontend process.
///
/// Records expire after a fixed lifetime, and the least recently used ones are
/// evicted once the serialized size of all records passes the byte limit.
/// Records live only in this process: another frontend replica cannot read
/// them, and a restart drops them.
pub struct MemoryResponseStore {
    // Records are held serialized and parsed again when read. A parsed JSON
    // tree takes several times its serialized size, so holding the bytes is
    // what makes the byte limit the memory the records take.
    cache: Cache<String, Bytes>,
    max_bytes: u64,
}

impl MemoryResponseStore {
    /// `ttl` must be positive and at most [`MAX_TTL`]; `max_bytes` must be positive.
    pub fn new(ttl: Duration, max_bytes: u64) -> anyhow::Result<Self> {
        anyhow::ensure!(
            !ttl.is_zero() && ttl <= MAX_TTL,
            "response store TTL must be between 1 and {} seconds, got {}",
            MAX_TTL.as_secs(),
            ttl.as_secs()
        );
        anyhow::ensure!(max_bytes > 0, "response store byte limit must be positive");
        // The default policy may refuse a new entry in favor of older ones. A
        // response that was just returned with `store: true` has to be there
        // for the next turn, so new entries are always admitted and the least
        // recently used ones make room.
        let cache = Cache::builder()
            .max_capacity(max_bytes)
            .weigher(|_key: &String, record: &Bytes| {
                u32::try_from(record.len()).unwrap_or(u32::MAX)
            })
            .time_to_live(ttl)
            .eviction_policy(EvictionPolicy::lru())
            .build();
        Ok(Self { cache, max_bytes })
    }

    /// Apply pending expiry and eviction work now, for callers that read
    /// [`Self::bytes`] or [`Self::len`] right after a write.
    pub fn sync(&self) {
        self.cache.run_pending_tasks();
    }

    /// Serialized bytes of the records currently held.
    pub fn bytes(&self) -> u64 {
        self.cache.weighted_size()
    }

    /// Number of records currently held.
    pub fn len(&self) -> u64 {
        self.cache.entry_count()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[async_trait]
impl ResponseStore for MemoryResponseStore {
    async fn put(&self, key: &str, record: StoredResponse) -> Result<(), ResponseStoreError> {
        let record = serde_json::to_vec(&record)
            .map_err(|error| ResponseStoreError::Unavailable(error.to_string()))?;
        let bytes = record.len() as u64;
        // The cache weighs an entry in a `u32`.
        let limit = self.max_bytes.min(u64::from(u32::MAX));
        if bytes > limit {
            return Err(ResponseStoreError::TooLarge { bytes, limit });
        }
        // Writing JSON has no nesting limit and reading it has one. Refuse
        // here what `get` could not return.
        serde_json::from_slice::<StoredResponse>(&record)
            .map_err(|error| ResponseStoreError::Unreadable(error.to_string()))?;
        self.cache.insert(key.to_string(), Bytes::from(record));
        Ok(())
    }

    async fn get(&self, key: &str) -> Result<Option<StoredResponse>, ResponseStoreError> {
        let Some(record) = self.cache.get(key) else {
            return Ok(None);
        };
        serde_json::from_slice(&record)
            .map(Some)
            .map_err(|error| ResponseStoreError::Unavailable(error.to_string()))
    }

    async fn delete(&self, key: &str) -> Result<bool, ResponseStoreError> {
        // `remove` also returns a record that expired and was not swept yet,
        // so liveness is checked first. Of two concurrent deletes, one gets
        // the record.
        let live = self.cache.contains_key(key);
        Ok(self.cache.remove(key).is_some() && live)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn record(turn: &str) -> StoredResponse {
        StoredResponse {
            root_id: "resp_root".to_string(),
            input_items: vec![json!({"role": "user", "content": format!("in-{turn}")})],
            response: json!({
                "id": format!("resp_{turn}"),
                "object": "response",
                "output": [{"type": "message", "role": "assistant", "content": format!("out-{turn}")}],
            }),
        }
    }

    fn record_bytes() -> u64 {
        serde_json::to_vec(&record("a")).unwrap().len() as u64
    }

    fn store(max_bytes: u64) -> MemoryResponseStore {
        MemoryResponseStore::new(Duration::from_secs(60), max_bytes).unwrap()
    }

    #[test]
    fn replay_items_are_the_input_then_the_output() {
        let items = record("a").into_replay_items();
        assert_eq!(items.len(), 2);
        assert_eq!(items[0]["content"], "in-a");
        assert_eq!(items[1]["content"], "out-a");

        let no_output = StoredResponse {
            response: json!({"id": "resp_x"}),
            ..record("a")
        };
        assert_eq!(no_output.into_replay_items().len(), 1);
    }

    #[tokio::test]
    async fn put_get_delete_round_trip() {
        let store = store(DEFAULT_MAX_BYTES);
        assert!(store.get("a").await.unwrap().is_none());
        store.put("a", record("a")).await.unwrap();
        assert_eq!(store.get("a").await.unwrap().unwrap(), record("a"));
        store.sync();
        assert_eq!(store.len(), 1);
        assert_eq!(store.bytes(), record_bytes());

        assert!(store.delete("a").await.unwrap());
        assert!(!store.delete("a").await.unwrap());
        assert!(store.get("a").await.unwrap().is_none());
        store.sync();
        assert!(store.is_empty());
        assert_eq!(store.bytes(), 0);
    }

    #[tokio::test]
    async fn a_second_put_replaces_the_record() {
        let store = store(DEFAULT_MAX_BYTES);
        store.put("a", record("a")).await.unwrap();
        store.put("a", record("b")).await.unwrap();
        assert_eq!(store.get("a").await.unwrap().unwrap(), record("b"));
        store.sync();
        assert_eq!(store.len(), 1);
        assert_eq!(store.bytes(), record_bytes());
    }

    #[tokio::test]
    async fn records_expire() {
        let store = MemoryResponseStore::new(Duration::from_millis(20), DEFAULT_MAX_BYTES).unwrap();
        store.put("a", record("a")).await.unwrap();
        tokio::time::sleep(Duration::from_millis(80)).await;
        assert!(store.get("a").await.unwrap().is_none());
        assert!(!store.delete("a").await.unwrap());
    }

    #[tokio::test]
    async fn the_byte_limit_evicts_the_least_recently_used_record() {
        // Room for two records but not three.
        let store = store(record_bytes() * 2 + record_bytes() / 2);
        store.put("a", record("a")).await.unwrap();
        store.sync();
        store.put("b", record("b")).await.unwrap();
        store.sync();
        // Reading `a` leaves `b` as the least recently used record.
        assert!(store.get("a").await.unwrap().is_some());
        store.sync();
        store.put("c", record("c")).await.unwrap();
        store.sync();

        assert!(
            store.get("c").await.unwrap().is_some(),
            "the new record must be kept"
        );
        assert!(store.get("a").await.unwrap().is_some());
        assert!(store.get("b").await.unwrap().is_none());
        assert!(store.bytes() <= record_bytes() * 2 + record_bytes() / 2);
    }

    #[tokio::test]
    async fn a_record_over_the_byte_limit_is_refused() {
        let store = store(record_bytes() - 1);
        let error = store.put("a", record("a")).await.unwrap_err();
        assert!(
            matches!(error, ResponseStoreError::TooLarge { bytes, limit }
                if bytes == record_bytes() && limit == record_bytes() - 1),
            "{error}"
        );
        assert!(store.get("a").await.unwrap().is_none());
    }

    #[tokio::test]
    async fn a_record_that_would_not_read_back_is_refused() {
        let store = store(DEFAULT_MAX_BYTES);
        let mut nested = json!("leaf");
        for _ in 0..200 {
            nested = json!([nested]);
        }
        let deep = StoredResponse {
            input_items: vec![nested],
            ..record("a")
        };
        let error = store.put("a", deep).await.unwrap_err();
        assert!(
            matches!(error, ResponseStoreError::Unreadable(_)),
            "{error}"
        );
        assert!(store.get("a").await.unwrap().is_none());

        store.put("a", record("a")).await.unwrap();
        assert_eq!(store.get("a").await.unwrap().unwrap(), record("a"));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn of_two_concurrent_deletes_one_removes_the_record() {
        let store = std::sync::Arc::new(store(DEFAULT_MAX_BYTES));
        for _ in 0..200 {
            store.put("a", record("a")).await.unwrap();
            let (first, second) = (store.clone(), store.clone());
            let first = tokio::spawn(async move { first.delete("a").await.unwrap() });
            let second = tokio::spawn(async move { second.delete("a").await.unwrap() });
            let (first, second) = (first.await.unwrap(), second.await.unwrap());
            assert!(first != second, "removed twice or not at all");
        }
    }

    #[test]
    fn limits_are_validated() {
        assert!(MemoryResponseStore::new(Duration::ZERO, 1024).is_err());
        assert!(MemoryResponseStore::new(MAX_TTL + Duration::from_secs(1), 1024).is_err());
        assert!(MemoryResponseStore::new(Duration::MAX, 1024).is_err());
        assert!(MemoryResponseStore::new(MAX_TTL, 1024).is_ok());
        assert!(MemoryResponseStore::new(DEFAULT_TTL, 0).is_err());
    }
}
