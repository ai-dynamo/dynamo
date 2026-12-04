// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::HashMap;
use std::pin::Pin;
use std::time::Duration;

use crate::transports::etcd;
use async_stream::stream;
use async_trait::async_trait;
use etcd_client::PutOptions;

use super::{Bucket, Key, KeyValue, Replacement, Store, StoreError, StoreOutcome, WatchEvent};

#[derive(Clone)]
pub struct EtcdStore {
    client: etcd::Client,
}

impl EtcdStore {
    pub fn new(client: etcd::Client) -> Self {
        Self { client }
    }
}

#[async_trait]
impl Store for EtcdStore {
    type Bucket = EtcdBucket;

    /// A "bucket" in etcd is a path prefix
    async fn get_or_create_bucket(
        &self,
        bucket_name: &str,
        _ttl: Option<Duration>, // TODO ttl not used yet
    ) -> Result<Self::Bucket, StoreError> {
        Ok(EtcdBucket {
            client: self.client.clone(),
            bucket_name: bucket_name.to_string(),
        })
    }

    /// A "bucket" in etcd is a path prefix. This creates an EtcdBucket object without doing
    /// any network calls.
    async fn get_bucket(&self, bucket_name: &str) -> Result<Option<Self::Bucket>, StoreError> {
        Ok(Some(EtcdBucket {
            client: self.client.clone(),
            bucket_name: bucket_name.to_string(),
        }))
    }

    fn connection_id(&self) -> u64 {
        self.client.lease_id()
    }

    fn shutdown(&self) {
        // Revoke the lease? etcd will do it for us on disconnect.
    }

    async fn check_connection(&self) -> Result<(), StoreError> {
        self.client
            .check_connection()
            .await
            .map_err(|e| StoreError::EtcdError(e.to_string()))
    }
}

pub struct EtcdBucket {
    client: etcd::Client,
    bucket_name: String,
}

#[async_trait]
impl Bucket for EtcdBucket {
    async fn insert(
        &self,
        key: &Key,
        value: bytes::Bytes,
        // "version" in etcd speak. revision is a global cluster-wide value
        revision: u64,
    ) -> Result<StoreOutcome, StoreError> {
        let version = revision;
        if version == 0 {
            self.create(key, value).await
        } else {
            self.update(key, value, version).await
        }
    }

    async fn compare_and_replace(
        &self,
        key: &Key,
        expected: bytes::Bytes,
        value: bytes::Bytes,
    ) -> Result<StoreOutcome, StoreError> {
        let k = make_key(&self.bucket_name, key);
        match self
            .client
            .kv_compare_and_put(k, expected, value, None)
            .await
            .map_err(|error| StoreError::EtcdError(error.to_string()))?
        {
            etcd::CompareAndPutOutcome::Updated => Ok(StoreOutcome::Created(0)),
            etcd::CompareAndPutOutcome::Missing => Err(StoreError::MissingKey(key.to_string())),
            etcd::CompareAndPutOutcome::Conflict => Err(StoreError::Retry),
        }
    }

    async fn compare_and_replace_all(&self, items: Vec<Replacement>) -> Result<(), StoreError> {
        let keys: Vec<String> = items
            .iter()
            .map(|item| make_key(&self.bucket_name, &item.key))
            .collect();
        let puts: Vec<_> = keys
            .iter()
            .zip(&items)
            .map(|(key, item)| etcd::CompareAndPut {
                key,
                expected: &item.expected,
                value: &item.value,
            })
            .collect();
        match self
            .client
            .kv_compare_and_put_all(&puts)
            .await
            .map_err(|error| StoreError::EtcdError(error.to_string()))?
        {
            etcd::CompareAndPutAllOutcome::Updated => Ok(()),
            etcd::CompareAndPutAllOutcome::Missing(index) => {
                Err(StoreError::MissingKey(items[index].key.to_string()))
            }
            etcd::CompareAndPutAllOutcome::Conflict => Err(StoreError::Retry),
        }
    }

    async fn get(&self, key: &Key) -> Result<Option<bytes::Bytes>, StoreError> {
        let k = make_key(&self.bucket_name, key);
        tracing::trace!("etcd get: {k}");

        let mut kvs = self
            .client
            .kv_get(k, None)
            .await
            .map_err(|e| StoreError::EtcdError(e.to_string()))?;
        if kvs.is_empty() {
            return Ok(None);
        }
        let (_, val) = kvs.swap_remove(0).into_key_value();
        Ok(Some(val.into()))
    }

    async fn delete(&self, key: &Key) -> Result<(), StoreError> {
        let k = make_key(&self.bucket_name, key);
        tracing::trace!("etcd delete: {k}");
        let _ = self
            .client
            .kv_delete(k, None)
            .await
            .map_err(|e| StoreError::EtcdError(e.to_string()))?;
        Ok(())
    }

    async fn watch(
        &self,
    ) -> Result<Pin<Box<dyn futures::Stream<Item = WatchEvent> + Send + 'life0>>, StoreError> {
        self.watch_under("").await
    }

    /// Watches only the keys under `bucket/sub/`, so etcd neither ranges nor streams the rest
    /// of the bucket.
    async fn watch_under(
        &self,
        sub: &str,
    ) -> Result<Pin<Box<dyn futures::Stream<Item = WatchEvent> + Send + 'life0>>, StoreError> {
        let prefix = self.key_prefix(sub);
        tracing::trace!("etcd watch: {prefix}");
        let watcher = self
            .client
            .kv_get_and_watch_prefix(&prefix)
            .await
            .map_err(|e| StoreError::EtcdError(e.to_string()))?;
        let (_, mut watch_stream) = watcher.dissolve();
        let output = stream! {
            while let Some(event) = watch_stream.recv().await {
                match event {
                    etcd::WatchEvent::Put(kv) => {
                        let (k, v) = kv.into_key_value();
                        let key = match String::from_utf8(k) {
                            Ok(k) => Key::new(k),
                            Err(err) => {
                                tracing::error!(%err, prefix, "Invalid UTF8 in etcd key");
                                continue;
                            }
                        };
                        let item = KeyValue::new(key, v.into());
                        yield WatchEvent::Put(item);
                    }
                    etcd::WatchEvent::Delete(kv) => {
                        let (k, _) = kv.into_key_value();
                        let key = match String::from_utf8(k) {
                            Ok(k) => Key::new(k),
                            Err(err) => {
                                tracing::error!(%err, prefix, "Invalid UTF8 in etcd key");
                                continue;
                            }
                        };
                        yield WatchEvent::Delete(key);
                    }
                    etcd::WatchEvent::Resync(kvs) => {
                        let mut snapshot = HashMap::with_capacity(kvs.len());
                        for kv in kvs {
                            let (k, v) = kv.into_key_value();
                            let key = match String::from_utf8(k) {
                                Ok(k) => Key::new(k),
                                Err(err) => {
                                    tracing::error!(%err, prefix, "Invalid UTF8 in etcd resync key");
                                    continue;
                                }
                            };
                            snapshot.insert(key, v.into());
                        }
                        yield WatchEvent::Resync(snapshot);
                    }
                }
            }
        };
        Ok(Box::pin(output))
    }

    async fn entries(&self) -> Result<HashMap<Key, bytes::Bytes>, StoreError> {
        self.entries_under("").await
    }

    /// Ranges only the keys under `bucket/sub/`.
    async fn entries_under(&self, sub: &str) -> Result<HashMap<Key, bytes::Bytes>, StoreError> {
        let k = self.key_prefix(sub);
        tracing::trace!("etcd entries: {k}");

        let resp = self
            .client
            .kv_get_prefix(k)
            .await
            .map_err(|e| StoreError::EtcdError(e.to_string()))?;
        let out: HashMap<Key, bytes::Bytes> = resp
            .into_iter()
            .map(|kv| {
                let (k, v) = kv.into_key_value();
                (Key::new(String::from_utf8_lossy(&k).to_string()), v.into())
            })
            .collect();

        Ok(out)
    }
}

impl EtcdBucket {
    /// The etcd key prefix of the keys under `sub`: `bucket/` for the whole bucket, else
    /// `bucket/sub/`, so a sibling such as `bucket/sub-2` is not included.
    fn key_prefix(&self, sub: &str) -> String {
        if sub.is_empty() {
            format!("{}/", self.bucket_name)
        } else {
            format!("{}/{sub}/", self.bucket_name)
        }
    }

    async fn create(
        &self,
        key: &Key,
        value: impl Into<Vec<u8>>,
    ) -> Result<StoreOutcome, StoreError> {
        let k = make_key(&self.bucket_name, key);
        tracing::trace!("etcd create: {k}");

        match self
            .client
            .kv_create(k.as_str(), value.into(), None)
            .await
            .map_err(|e| StoreError::EtcdError(e.to_string()))?
        {
            None => {
                // Key was created successfully
                Ok(StoreOutcome::Created(1)) // version of new key is always 1
            }
            Some(revision) => Ok(StoreOutcome::Exists(revision)),
        }
    }

    async fn update(
        &self,
        key: &Key,
        value: impl AsRef<[u8]>,
        revision: u64,
    ) -> Result<StoreOutcome, StoreError> {
        let version = revision;
        let k = make_key(&self.bucket_name, key);
        tracing::trace!("etcd update: {k}");

        let kvs = self
            .client
            .kv_get(k.clone(), None)
            .await
            .map_err(|e| StoreError::EtcdError(e.to_string()))?;
        if kvs.is_empty() {
            return Err(StoreError::MissingKey(key.to_string()));
        }
        let current_version = kvs.first().unwrap().version() as u64;
        if current_version != version + 1 {
            tracing::warn!(
                current_version,
                attempted_next_version = version,
                %key,
                "update: Wrong revision"
            );
            // NATS does a resync_update, overwriting the key anyway and getting the new revision.
            // So we do too in etcd.
        }

        let put_options = PutOptions::new()
            .with_lease(self.client.lease_id() as i64)
            .with_prev_key();
        let mut put_resp = self
            .client
            .kv_put_with_options(k, value, Some(put_options))
            .await
            .map_err(|e| StoreError::EtcdError(e.to_string()))?;
        Ok(match put_resp.take_prev_key() {
            // Should this be an error?
            // The key was deleted between our get and put. We re-created it.
            // Version of new key is always 1.
            // <https://etcd.io/docs/v3.5/learning/data_model/>
            None => StoreOutcome::Created(1),
            // Expected case, success
            Some(kv) if kv.version() as u64 == version + 1 => StoreOutcome::Created(version),
            // Should this be an error? Something updated the version between our get and put
            Some(kv) => StoreOutcome::Created(kv.version() as u64 + 1),
        })
    }
}

fn make_key(bucket_name: &str, key: &Key) -> String {
    [bucket_name.to_string(), key.to_string()].join("/")
}

#[cfg(feature = "integration")]
#[cfg(test)]
mod concurrent_create_tests {
    use super::*;
    use crate::Runtime;
    use crate::transports::etcd as etcd_transport;
    use futures::StreamExt;
    use std::sync::Arc;
    use tokio::sync::Barrier;

    #[test]
    fn test_concurrent_etcd_create_race_condition() {
        let rt = Runtime::single_threaded().unwrap();
        let rt_clone = rt.clone();

        rt_clone.primary().block_on(async move {
            let etcd_client =
                etcd_transport::Client::new(etcd_transport::ClientOptions::default(), rt)
                    .await
                    .unwrap();
            let storage = crate::storage::kv::Manager::etcd(etcd_client);
            test_concurrent_create(&storage).await.unwrap();
        });
    }

    /// One transaction replaces several keys or none, and each key keeps the lease it had,
    /// including a lease that is not this client's.
    #[test]
    fn replacing_several_keys_is_one_transaction_that_keeps_each_lease() {
        let rt = Runtime::single_threaded().unwrap();
        let rt_clone = rt.clone();

        rt_clone.primary().block_on(async move {
            let etcd_client =
                etcd_transport::Client::new(etcd_transport::ClientOptions::default(), rt)
                    .await
                    .unwrap();
            let other_client = etcd_transport::Client::new(
                etcd_transport::ClientOptions::default(),
                Runtime::from_current().unwrap(),
            )
            .await
            .unwrap();
            assert_ne!(etcd_client.lease_id(), other_client.lease_id());
            let storage = crate::storage::kv::Manager::etcd(etcd_client.clone());
            let bucket_name = format!("test_replace_all_{}", uuid::Uuid::new_v4());
            let bucket = storage
                .get_or_create_bucket(&bucket_name, None)
                .await
                .unwrap();
            crate::storage::kv::check_compare_and_replace_all(bucket.as_ref()).await;

            let own = Key::new("own".to_string());
            let other = Key::new("other".to_string());
            bucket.insert(&own, "old".into(), 0).await.unwrap();
            other_client
                .kv_put(make_key(&bucket_name, &other), "old", None)
                .await
                .unwrap();
            bucket
                .compare_and_replace_all(vec![
                    Replacement {
                        key: own.clone(),
                        expected: "old".into(),
                        value: "new".into(),
                    },
                    Replacement {
                        key: other.clone(),
                        expected: "old".into(),
                        value: "new".into(),
                    },
                ])
                .await
                .unwrap();

            for (key, lease) in [
                (&own, etcd_client.lease_id() as i64),
                (&other, other_client.lease_id() as i64),
            ] {
                let stored = etcd_client
                    .kv_get(make_key(&bucket_name, key), None)
                    .await
                    .unwrap();
                assert_eq!(stored[0].value(), b"new");
                assert_eq!(stored[0].lease(), lease, "{key} changed its lease");
                bucket.delete(key).await.unwrap();
            }
        });
    }

    #[test]
    fn delete_wins_race_with_compare_and_replace() {
        let rt = Runtime::single_threaded().unwrap();
        let rt_clone = rt.clone();

        rt_clone.primary().block_on(async move {
            let etcd_client =
                etcd_transport::Client::new(etcd_transport::ClientOptions::default(), rt)
                    .await
                    .unwrap();
            let storage = crate::storage::kv::Manager::etcd(etcd_client);
            let bucket = Arc::new(
                storage
                    .get_or_create_bucket("test_compare_and_replace_bucket", None)
                    .await
                    .unwrap(),
            );
            let key = Key::new(format!("model_{}", uuid::Uuid::new_v4()));
            bucket.insert(&key, "old".into(), 0).await.unwrap();

            let barrier = Arc::new(Barrier::new(3));
            let task_bucket = bucket.clone();
            let task_key = key.clone();
            let task_barrier = barrier.clone();
            let update = tokio::spawn(async move {
                task_barrier.wait().await;
                task_bucket
                    .compare_and_replace(&task_key, "old".into(), "new".into())
                    .await
            });
            let task_bucket = bucket.clone();
            let task_key = key.clone();
            let task_barrier = barrier.clone();
            let delete = tokio::spawn(async move {
                task_barrier.wait().await;
                task_bucket.delete(&task_key).await
            });

            barrier.wait().await;
            let update_result = update.await.unwrap();
            delete.await.unwrap().unwrap();
            assert!(
                update_result.is_ok() || matches!(update_result, Err(StoreError::MissingKey(_)))
            );
            assert_eq!(bucket.get(&key).await.unwrap(), None);
        });
    }

    #[test]
    fn watch_starts_with_one_resync_of_the_prefix() {
        let rt = Runtime::single_threaded().unwrap();
        let rt_clone = rt.clone();

        rt_clone.primary().block_on(async move {
            let etcd_client =
                etcd_transport::Client::new(etcd_transport::ClientOptions::default(), rt)
                    .await
                    .unwrap();
            let storage = crate::storage::kv::Manager::etcd(etcd_client);
            let bucket_name = format!("test_watch_resync_{}", uuid::Uuid::new_v4());
            let bucket = storage
                .get_or_create_bucket(&bucket_name, None)
                .await
                .unwrap();
            let existing = Key::new("existing".to_string());
            bucket.insert(&existing, "1".into(), 0).await.unwrap();

            let mut events = bucket.watch().await.unwrap();
            let first = events.next().await.unwrap();
            let WatchEvent::Resync(snapshot) = first else {
                panic!("expected the initial resync, got {first:?}");
            };
            assert_eq!(
                snapshot
                    .get(&Key::new(make_key(&bucket_name, &existing)))
                    .map(|value| value.as_ref()),
                Some(b"1".as_slice())
            );

            let later = Key::new("later".to_string());
            bucket.insert(&later, "2".into(), 0).await.unwrap();
            let second = events.next().await.unwrap();
            let WatchEvent::Put(item) = second else {
                panic!("expected a put after the snapshot, got {second:?}");
            };
            assert_eq!(item.key_str(), make_key(&bucket_name, &later));

            bucket.delete(&existing).await.unwrap();
            bucket.delete(&later).await.unwrap();
        });
    }

    /// A scoped read or watch covers exactly `bucket/sub/`: not the rest of the bucket, and not
    /// a sibling whose name starts with `sub` (`ns-1` and `ns-10`).
    #[test]
    fn scoped_entries_and_watch_cover_only_their_subtree() {
        let rt = Runtime::single_threaded().unwrap();
        let rt_clone = rt.clone();

        rt_clone.primary().block_on(async move {
            let etcd_client =
                etcd_transport::Client::new(etcd_transport::ClientOptions::default(), rt)
                    .await
                    .unwrap();
            let storage = crate::storage::kv::Manager::etcd(etcd_client);
            let bucket_name = format!("test_scoped_{}", uuid::Uuid::new_v4());
            let bucket = storage
                .get_or_create_bucket(&bucket_name, None)
                .await
                .unwrap();
            let keys =
                ["ns-1/a", "ns-1/deeper/b", "ns-10/c", "other/d"].map(|k| Key::new(k.into()));
            for key in &keys {
                bucket.insert(key, "v".into(), 0).await.unwrap();
            }
            let full = |key: &Key| Key::new(make_key(&bucket_name, key));

            let scoped = bucket.entries_under("ns-1").await.unwrap();
            let mut scoped: Vec<_> = scoped.into_keys().collect();
            scoped.sort_by(|a, b| a.as_ref().cmp(b.as_ref()));
            assert_eq!(scoped, vec![full(&keys[0]), full(&keys[1])]);
            assert_eq!(bucket.entries_under("").await.unwrap().len(), keys.len());

            let mut events = bucket.watch_under("ns-1").await.unwrap();
            let first = events.next().await.unwrap();
            let WatchEvent::Resync(snapshot) = first else {
                panic!("expected the initial resync, got {first:?}");
            };
            let mut snapshot: Vec<_> = snapshot.into_keys().collect();
            snapshot.sort_by(|a, b| a.as_ref().cmp(b.as_ref()));
            assert_eq!(snapshot, vec![full(&keys[0]), full(&keys[1])]);

            // A change in the sibling arrives first in etcd but never on this watch.
            let sibling = Key::new("ns-10/late".into());
            let inside = Key::new("ns-1/late".into());
            bucket.insert(&sibling, "v".into(), 0).await.unwrap();
            bucket.insert(&inside, "v".into(), 0).await.unwrap();
            let next = tokio::time::timeout(Duration::from_secs(10), events.next())
                .await
                .expect("no event within 10 s")
                .unwrap();
            let WatchEvent::Put(item) = next else {
                panic!("expected a put, got {next:?}");
            };
            assert_eq!(item.key_str(), make_key(&bucket_name, &inside));

            for key in keys.iter().chain([&sibling, &inside]) {
                bucket.delete(key).await.unwrap();
            }
        });
    }

    async fn test_concurrent_create(
        storage: &crate::storage::kv::Manager,
    ) -> Result<(), StoreError> {
        // Create a bucket for testing
        let bucket = Arc::new(tokio::sync::Mutex::new(
            storage
                .get_or_create_bucket("test_concurrent_bucket", None)
                .await?,
        ));

        // Number of concurrent workers
        let num_workers = 10;
        let barrier = Arc::new(Barrier::new(num_workers));

        // Shared test data
        let test_key: Key = Key::new(format!("concurrent_test_key_{}", uuid::Uuid::new_v4()));
        let test_value = "test_value";

        // Spawn multiple tasks that will all try to create the same key simultaneously
        let mut handles = Vec::new();
        let success_count = Arc::new(tokio::sync::Mutex::new(0));
        let exists_count = Arc::new(tokio::sync::Mutex::new(0));

        for worker_id in 0..num_workers {
            let bucket_clone = bucket.clone();
            let barrier_clone = barrier.clone();
            let key_clone = test_key.clone();
            let value_clone = format!("{}_from_worker_{}", test_value, worker_id);
            let success_count_clone = success_count.clone();
            let exists_count_clone = exists_count.clone();

            let handle = tokio::spawn(async move {
                // Wait for all workers to be ready
                barrier_clone.wait().await;

                // All workers try to create the same key at the same time
                let result = bucket_clone
                    .lock()
                    .await
                    .insert(&key_clone, value_clone.into(), 0)
                    .await;

                match result {
                    Ok(StoreOutcome::Created(version)) => {
                        println!(
                            "Worker {} successfully created key with version {}",
                            worker_id, version
                        );
                        let mut count = success_count_clone.lock().await;
                        *count += 1;
                        Ok(version)
                    }
                    Ok(StoreOutcome::Exists(version)) => {
                        println!(
                            "Worker {} found key already exists with version {}",
                            worker_id, version
                        );
                        let mut count = exists_count_clone.lock().await;
                        *count += 1;
                        Ok(version)
                    }
                    Err(e) => {
                        println!("Worker {} got error: {:?}", worker_id, e);
                        Err(e)
                    }
                }
            });

            handles.push(handle);
        }

        // Wait for all workers to complete
        let mut results = Vec::new();
        for handle in handles {
            let result = handle.await.unwrap();
            if let Ok(version) = result {
                results.push(version);
            }
        }

        // Verify results
        let final_success_count = *success_count.lock().await;
        let final_exists_count = *exists_count.lock().await;

        println!(
            "Final counts - Created: {}, Exists: {}",
            final_success_count, final_exists_count
        );

        // CRITICAL ASSERTIONS:
        // 1. Exactly ONE worker should have successfully created the key
        assert_eq!(
            final_success_count, 1,
            "Exactly one worker should create the key"
        );

        // 2. All other workers should have gotten "Exists" response
        assert_eq!(
            final_exists_count,
            num_workers - 1,
            "All other workers should see key exists"
        );

        // 3. Total successful operations should equal number of workers
        assert_eq!(
            results.len(),
            num_workers,
            "All workers should complete successfully"
        );

        // 4. Verify the key actually exists in etcd
        let stored_value = bucket.lock().await.get(&test_key).await?;
        assert!(stored_value.is_some(), "Key should exist in etcd");

        // 5. The stored value should be from one of the workers
        let stored_str = String::from_utf8(stored_value.unwrap().to_vec()).unwrap();
        assert!(
            stored_str.starts_with(test_value),
            "Stored value should match expected prefix"
        );

        // Clean up
        bucket.lock().await.delete(&test_key).await?;

        Ok(())
    }
}
