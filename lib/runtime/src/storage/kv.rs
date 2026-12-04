// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Interface to a traditional key-value store such as etcd.
//! "key_value_store" spelt out because in AI land "KV" means something else.

use std::borrow::Cow;
use std::pin::Pin;
use std::str::FromStr;
use std::sync::Arc;
use std::time::Duration;
use std::{collections::HashMap, path::PathBuf};
use std::{env, fmt};

use crate::CancellationToken;
use crate::transports::etcd as etcd_transport;
use async_trait::async_trait;
use futures::StreamExt;
use percent_encoding::{NON_ALPHANUMERIC, percent_decode_str, percent_encode};
use serde::{Deserialize, Serialize};
use tokio_util::task::AbortOnDropHandle;

mod mem;
#[cfg(test)]
pub(crate) use mem::MEMORY_EVENT_BUFFER_CAPACITY;
pub use mem::MemoryStore;
mod nats;
pub use nats::NATSStore;
mod etcd;
pub use etcd::EtcdStore;
mod file;
pub use file::FileStore;

/// String we use as the Key in a key-value storage operation. Simple String wrapper
/// that can encode / decode a string.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Key(String);

impl Key {
    pub fn new(s: String) -> Key {
        Key(s)
    }

    /// Takes a URL-safe percent-encoded string and creates a Key from it by decoding first.
    /// dynamo%2Fbackend%2Fgenerate%2F17216e63492ef21f becomes dynamo/backend/generate/17216e63492ef21f
    pub fn from_url_safe(s: &str) -> Key {
        Key(percent_decode_str(s).decode_utf8_lossy().to_string())
    }

    /// A URL-safe percent-encoded representation of this key.
    /// e.g.  dynamo/backend/generate/17216e63492ef21f becomes dynamo%2Fbackend%2Fgenerate%2F17216e63492ef21f
    pub fn url_safe(&self) -> Cow<'_, str> {
        percent_encode(self.0.as_bytes(), NON_ALPHANUMERIC).into()
    }
}

impl From<&str> for Key {
    fn from(s: &str) -> Key {
        Key::new(s.to_string())
    }
}

impl fmt::Display for Key {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl AsRef<str> for Key {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl From<&Key> for String {
    fn from(k: &Key) -> String {
        k.0.clone()
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct KeyValue {
    key: Key,
    value: bytes::Bytes,
}

impl KeyValue {
    pub fn new(key: Key, value: bytes::Bytes) -> Self {
        KeyValue { key, value }
    }

    pub fn key(&self) -> String {
        self.key.clone().to_string()
    }

    pub fn key_str(&self) -> &str {
        self.key.as_ref()
    }

    pub fn value(&self) -> &[u8] {
        &self.value
    }

    pub fn value_str(&self) -> anyhow::Result<&str> {
        std::str::from_utf8(self.value()).map_err(From::from)
    }
}

/// One change reported by a [`Bucket::watch`] stream.
#[derive(Debug, Clone, PartialEq)]
pub enum WatchEvent {
    /// A key was created or its value changed after the last snapshot.
    Put(KeyValue),
    /// A key was deleted after the last snapshot.
    Delete(Key),
    /// The full bucket at one moment: the first event of every stream, possibly empty, and again
    /// after the backend fell behind. It replaces any state held from earlier events. The NATS
    /// store is the exception: it sends no initial `Resync` and replays existing keys as `Put`.
    Resync(HashMap<Key, bytes::Bytes>),
}

#[async_trait]
pub trait Store: Send + Sync {
    type Bucket: Bucket + Send + Sync + 'static;

    async fn get_or_create_bucket(
        &self,
        bucket_name: &str,
        // auto-delete items older than this
        ttl: Option<Duration>,
    ) -> Result<Self::Bucket, StoreError>;

    async fn get_bucket(&self, bucket_name: &str) -> Result<Option<Self::Bucket>, StoreError>;

    fn connection_id(&self) -> u64;

    fn shutdown(&self);

    async fn check_connection(&self) -> Result<(), StoreError> {
        Ok(())
    }
}

#[derive(Clone, Debug, Default)]
pub enum Selector {
    // Box it because it is significantly bigger than the other variants
    Etcd(Box<etcd_transport::ClientOptions>),
    File(PathBuf),
    #[default]
    Memory,
    // Nats not listed because likely we want to remove that impl. It is not currently used and not well tested.
}

impl fmt::Display for Selector {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Selector::Etcd(opts) => {
                let urls = opts.etcd_url.join(",");
                write!(f, "Etcd({urls})")
            }
            Selector::File(path) => write!(f, "File({})", path.display()),
            Selector::Memory => write!(f, "Memory"),
        }
    }
}

impl FromStr for Selector {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> anyhow::Result<Selector> {
        match s {
            "etcd" => Ok(Self::Etcd(Box::default())),
            "file" => {
                let root = env::var("DYN_FILE_KV")
                    .map(PathBuf::from)
                    .unwrap_or_else(|_| env::temp_dir().join("dynamo_store_kv"));
                Ok(Self::File(root))
            }
            "mem" => Ok(Self::Memory),
            x => anyhow::bail!("Unknown key-value store type '{x}'"),
        }
    }
}

impl TryFrom<String> for Selector {
    type Error = anyhow::Error;

    fn try_from(s: String) -> anyhow::Result<Selector> {
        s.parse()
    }
}

#[allow(clippy::large_enum_variant)]
enum KeyValueStoreEnum {
    Memory(MemoryStore),
    Nats(NATSStore),
    Etcd(EtcdStore),
    File(FileStore),
}

impl KeyValueStoreEnum {
    async fn get_or_create_bucket(
        &self,
        bucket_name: &str,
        // auto-delete items older than this
        ttl: Option<Duration>,
    ) -> Result<Box<dyn Bucket>, StoreError> {
        use KeyValueStoreEnum::*;
        Ok(match self {
            Memory(x) => Box::new(x.get_or_create_bucket(bucket_name, ttl).await?),
            Nats(x) => Box::new(x.get_or_create_bucket(bucket_name, ttl).await?),
            Etcd(x) => Box::new(x.get_or_create_bucket(bucket_name, ttl).await?),
            File(x) => Box::new(x.get_or_create_bucket(bucket_name, ttl).await?),
        })
    }

    async fn get_bucket(&self, bucket_name: &str) -> Result<Option<Box<dyn Bucket>>, StoreError> {
        use KeyValueStoreEnum::*;
        let maybe_bucket: Option<Box<dyn Bucket>> = match self {
            Memory(x) => x
                .get_bucket(bucket_name)
                .await?
                .map(|b| Box::new(b) as Box<dyn Bucket>),
            Nats(x) => x
                .get_bucket(bucket_name)
                .await?
                .map(|b| Box::new(b) as Box<dyn Bucket>),
            Etcd(x) => x
                .get_bucket(bucket_name)
                .await?
                .map(|b| Box::new(b) as Box<dyn Bucket>),
            File(x) => x
                .get_bucket(bucket_name)
                .await?
                .map(|b| Box::new(b) as Box<dyn Bucket>),
        };
        Ok(maybe_bucket)
    }

    fn connection_id(&self) -> u64 {
        use KeyValueStoreEnum::*;
        match self {
            Memory(x) => x.connection_id(),
            Etcd(x) => x.connection_id(),
            Nats(x) => x.connection_id(),
            File(x) => x.connection_id(),
        }
    }

    fn shutdown(&self) {
        use KeyValueStoreEnum::*;
        match self {
            Memory(x) => x.shutdown(),
            Etcd(x) => x.shutdown(),
            Nats(x) => x.shutdown(),
            File(x) => x.shutdown(),
        }
    }

    async fn check_connection(&self) -> Result<(), StoreError> {
        use KeyValueStoreEnum::*;
        match self {
            Memory(_) | File(_) => Ok(()),
            Etcd(x) => x.check_connection().await,
            Nats(x) => x.check_connection().await,
        }
    }
}

#[derive(Clone)]
pub struct Manager(Arc<KeyValueStoreEnum>);

impl Default for Manager {
    fn default() -> Self {
        Manager::memory()
    }
}

impl Manager {
    /// In-memory KeyValueStoreManager for testing
    pub fn memory() -> Self {
        Self::new(KeyValueStoreEnum::Memory(MemoryStore::new()))
    }

    pub fn etcd(etcd_client: crate::transports::etcd::Client) -> Self {
        Self::new(KeyValueStoreEnum::Etcd(EtcdStore::new(etcd_client)))
    }

    pub fn file<P: Into<PathBuf>>(cancel_token: CancellationToken, root: P) -> Self {
        Self::new(KeyValueStoreEnum::File(FileStore::new(cancel_token, root)))
    }

    fn new(s: KeyValueStoreEnum) -> Manager {
        Manager(Arc::new(s))
    }

    pub async fn get_or_create_bucket(
        &self,
        bucket_name: &str,
        // auto-delete items older than this
        ttl: Option<Duration>,
    ) -> Result<Box<dyn Bucket>, StoreError> {
        self.0.get_or_create_bucket(bucket_name, ttl).await
    }

    pub async fn get_bucket(
        &self,
        bucket_name: &str,
    ) -> Result<Option<Box<dyn Bucket>>, StoreError> {
        self.0.get_bucket(bucket_name).await
    }

    pub fn connection_id(&self) -> u64 {
        self.0.connection_id()
    }

    pub async fn check_connection(&self) -> Result<(), StoreError> {
        self.0.check_connection().await
    }

    pub async fn load<T: for<'a> Deserialize<'a>>(
        &self,
        bucket: &str,
        key: &Key,
    ) -> Result<Option<T>, StoreError> {
        let Some(bucket) = self.0.get_bucket(bucket).await? else {
            // No bucket means no cards
            return Ok(None);
        };
        Ok(match bucket.get(key).await? {
            Some(card_bytes) => {
                let card: T = serde_json::from_slice(card_bytes.as_ref())?;
                Some(card)
            }
            None => None,
        })
    }

    async fn forward_watch_event(
        tx: &tokio::sync::mpsc::Sender<WatchEvent>,
        event: WatchEvent,
        cancel_token: &CancellationToken,
        bucket_name: &str,
    ) -> bool {
        tokio::select! {
            _ = cancel_token.cancelled() => false,
            result = tx.send(event) => {
                if let Err(error) = result {
                    tracing::error!(
                        bucket_name,
                        %error,
                        "KeyValueStoreManager.watch receiver closed"
                    );
                    false
                } else {
                    true
                }
            }
        }
    }

    /// Returns a receiver for one snapshot of a bucket, and then for every later change.
    ///
    /// The first event is one [`WatchEvent::Resync`] with every existing key, empty when the
    /// bucket is empty. The NATS store is the exception: it sends no initial `Resync` and replays
    /// existing keys as [`WatchEvent::Put`] events.
    ///
    /// A non-empty `sub` scopes the watch to the keys under that path, as
    /// [`Bucket::watch_under`] does: the receiver gets at least those keys, and a backend that
    /// cannot scope its watch sends the whole bucket. An empty `sub` watches the whole bucket.
    ///
    /// This method establishes the watch before it returns: [`Bucket::watch`] has captured the
    /// initial snapshot, so every change that follows reaches the receiver, as its own event or
    /// inside a later [`WatchEvent::Resync`] that replaces all earlier state. A caller that also
    /// reads the bucket directly must read it after this returns. A read before the watch can
    /// show a key that a delete removes before the snapshot, and the receiver never reports that
    /// delete.
    ///
    /// The spawned task runs until `cancel_token` cancels, the receiver drops, or the backend
    /// stream ends.
    ///
    /// # Errors
    ///
    /// Returns an error when the bucket is unavailable, when the backend cannot establish the
    /// watch, or when `cancel_token` cancels first.
    pub async fn watch(
        self: Arc<Self>,
        bucket_name: &str,
        sub: &str,
        bucket_ttl: Option<Duration>,
        cancel_token: CancellationToken,
    ) -> Result<
        (
            tokio::task::JoinHandle<()>,
            tokio::sync::mpsc::Receiver<WatchEvent>,
        ),
        StoreError,
    > {
        let bucket_name = bucket_name.to_string();
        let sub = sub.to_string();
        // Backpressure is intentional: discovery state events must never be dropped.
        let (tx, rx) = tokio::sync::mpsc::channel(16384);
        let (established_tx, established_rx) = tokio::sync::oneshot::channel();
        // Until the watch is established, a caller that stops waiting aborts the task rather than
        // detaching it: nobody reads the bucket it would create or the backend watch it would hold.
        let watch_task = AbortOnDropHandle::new(tokio::spawn({
            let bucket_name = bucket_name.clone();
            let cancel_token = cancel_token.clone();
            async move {
                // Start listening for changes but don't poll this yet
                let bucket = match self.0.get_or_create_bucket(&bucket_name, bucket_ttl).await {
                    Ok(bucket) => bucket,
                    Err(error) => {
                        let _ = established_tx.send(Err(error));
                        return;
                    }
                };
                // Bucket::watch atomically establishes its initial snapshot and incremental
                // stream. A separate entries() read here could replay an older buffered update
                // after a newer snapshot.
                let mut stream = match bucket.watch_under(&sub).await {
                    Ok(stream) => stream,
                    Err(error) => {
                        let _ = established_tx.send(Err(error));
                        return;
                    }
                };
                // The caller stopped waiting, so no receiver reconciles against this snapshot.
                if established_tx.send(Ok(())).is_err() {
                    return;
                }

                loop {
                    let event = tokio::select! {
                        () = cancel_token.cancelled() => break,
                        // A quiet bucket would otherwise park the task until its next change.
                        () = tx.closed() => break,
                        result = stream.next() => match result {
                            Some(event) => event,
                            None => break,
                        }
                    };
                    if !Self::forward_watch_event(&tx, event, &cancel_token, &bucket_name).await {
                        break;
                    }
                }
            }
        }));

        let established = tokio::select! {
            biased;
            // Await the abort, so the task cannot create the bucket after this returns.
            () = cancel_token.cancelled() => {
                watch_task.abort();
                let _ = watch_task.await;
                return Err(StoreError::WatchCancelled(bucket_name));
            }
            established = established_rx => established,
        };
        established.map_err(|_| {
            StoreError::ProviderError(format!(
                "the watch task for bucket '{bucket_name}' ended before it established the watch"
            ))
        })??;

        Ok((watch_task.detach(), rx))
    }

    pub async fn publish<T: Serialize + Versioned + Send + Sync>(
        &self,
        bucket_name: &str,
        bucket_ttl: Option<Duration>,
        key: &Key,
        obj: &mut T,
    ) -> anyhow::Result<StoreOutcome> {
        let obj_json = serde_json::to_vec(obj)?;
        let bucket = self.0.get_or_create_bucket(bucket_name, bucket_ttl).await?;

        let outcome = bucket.insert(key, obj_json.into(), obj.revision()).await?;

        match outcome {
            StoreOutcome::Created(revision) | StoreOutcome::Exists(revision) => {
                obj.set_revision(revision);
            }
        }
        Ok(outcome)
    }

    /// Cleanup any temporary state.
    /// TODO: Should this be async? Take &mut self?
    pub fn shutdown(&self) {
        self.0.shutdown()
    }
}

/// An online storage for key-value config values.
#[async_trait]
pub trait Bucket: Send + Sync {
    /// A bucket is a collection of key/value pairs.
    /// Insert a value into a bucket, if it doesn't exist already
    /// The Key should be the name of the item, not including the bucket name.
    async fn insert(
        &self,
        key: &Key,
        value: bytes::Bytes,
        revision: u64,
    ) -> Result<StoreOutcome, StoreError>;

    /// Fetch an item from the key-value storage
    /// The Key should be the name of the item, not including the bucket name.
    async fn get(&self, key: &Key) -> Result<Option<bytes::Bytes>, StoreError>;

    /// Replace an existing item only if its current value matches `expected`.
    ///
    /// Implementations must perform the comparison and replacement atomically.
    /// A missing key returns [`StoreError::MissingKey`] and must never be created;
    /// a value changed by another writer returns [`StoreError::Retry`].
    /// A successful [`StoreOutcome`] revision is backend-specific and must not be
    /// compared across backends or treated as a globally monotonic version.
    async fn compare_and_replace(
        &self,
        key: &Key,
        expected: bytes::Bytes,
        value: bytes::Bytes,
    ) -> Result<StoreOutcome, StoreError>;

    /// Replace several existing items as one atomic step.
    ///
    /// Every item is replaced only if every key still holds its `expected` value; otherwise
    /// nothing is written. A missing key returns [`StoreError::MissingKey`] and a value
    /// changed by another writer returns [`StoreError::Retry`]. A backend with leases keeps
    /// the lease each key already has.
    ///
    /// The default replaces a single item with [`Bucket::compare_and_replace`] and rejects
    /// more, for a backend without a multi-key transaction (NATS).
    async fn compare_and_replace_all(&self, items: Vec<Replacement>) -> Result<(), StoreError> {
        let mut items = items.into_iter();
        let Some(item) = items.next() else {
            return Ok(());
        };
        if items.next().is_some() {
            return Err(StoreError::ProviderError(
                "this store cannot replace several keys in one transaction".to_string(),
            ));
        }
        self.compare_and_replace(&item.key, item.expected, item.value)
            .await
            .map(|_| ())
    }

    /// Delete an item from the bucket
    /// The Key should be the name of the item, not including the bucket name.
    async fn delete(&self, key: &Key) -> Result<(), StoreError>;

    /// An atomic initial snapshot followed by changes newer than that snapshot.
    ///
    /// Implementations must establish the snapshot and incremental watch without a gap and must
    /// never emit an incremental value older than a value already emitted in the initial snapshot.
    /// The first event is exactly one [`WatchEvent::Resync`] with every existing entry, empty for
    /// an empty bucket. Later events are changes that follow it, or a further `Resync` after the
    /// backend fell behind.
    ///
    /// The NATS store is the exception: it sends no initial `Resync` and replays existing keys as
    /// [`WatchEvent::Put`] events. Discovery does not select it.
    async fn watch(
        &self,
    ) -> Result<Pin<Box<dyn futures::Stream<Item = WatchEvent> + Send + '_>>, StoreError>;

    /// The entries in this bucket.
    /// The Key includes the full path including the bucket name.
    /// That means you cannot directory get a Key from `entries` and pass it to `get` or `delete`.
    async fn entries(&self) -> Result<HashMap<Key, bytes::Bytes>, StoreError>;

    /// [`Bucket::entries`] for the keys under `sub`, a path inside the bucket with no leading
    /// or trailing `/`. An empty `sub` is the whole bucket.
    ///
    /// Returns at least every entry under `sub`, so callers still filter. The default reads the
    /// whole bucket. A backend whose bucket is a key prefix (etcd) reads only `sub`.
    async fn entries_under(&self, _sub: &str) -> Result<HashMap<Key, bytes::Bytes>, StoreError> {
        self.entries().await
    }

    /// [`Bucket::watch`] for the keys under `sub`, scoped as [`Bucket::entries_under`] is.
    async fn watch_under(
        &self,
        _sub: &str,
    ) -> Result<Pin<Box<dyn futures::Stream<Item = WatchEvent> + Send + '_>>, StoreError> {
        self.watch().await
    }
}

/// One item of [`Bucket::compare_and_replace_all`]: put `value` at `key` if it holds `expected`.
#[derive(Debug, Clone)]
pub struct Replacement {
    pub key: Key,
    pub expected: bytes::Bytes,
    pub value: bytes::Bytes,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum StoreOutcome {
    /// The operation succeeded and created a new entry with this revision.
    /// Note that "create" also means update, because each new revision is a "create".
    Created(u64),
    /// The operation did not do anything, the value was already present, with this revision.
    Exists(u64),
}
impl fmt::Display for StoreOutcome {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            StoreOutcome::Created(revision) => write!(f, "Created at {revision}"),
            StoreOutcome::Exists(revision) => write!(f, "Exists at {revision}"),
        }
    }
}

#[derive(thiserror::Error, Debug)]
pub enum StoreError {
    #[error("Could not find bucket '{0}'")]
    MissingBucket(String),

    #[error("Could not find key '{0}'")]
    MissingKey(String),

    #[error("Internal storage error: '{0}'")]
    ProviderError(String),

    #[error("Internal NATS error: {0}")]
    NATSError(String),

    #[error("Internal etcd error: {0}")]
    EtcdError(String),

    #[error("Internal filesystem error: {0}")]
    FilesystemError(String),

    #[error("Key Value Error: {0} for bucket '{1}'")]
    KeyValueError(String, String),

    /// The caller cancelled before the backend established the watch, so no snapshot exists to
    /// reconcile against.
    #[error("Watch on bucket '{0}' was cancelled before it was established")]
    WatchCancelled(String),

    #[error("Error decoding bytes: {0}")]
    JSONDecodeError(#[from] serde_json::error::Error),

    #[error("Race condition, retry the call")]
    Retry,
}

/// A trait allowing to get/set a revision on an object.
/// NATS uses this to ensure atomic updates.
pub trait Versioned {
    fn revision(&self) -> u64;
    fn set_revision(&mut self, r: u64);
}

/// What [`Bucket::compare_and_replace_all`] guarantees, for the tests of each backend that
/// implements it: a stale or missing item leaves every item as it was.
#[cfg(test)]
pub(crate) async fn check_compare_and_replace_all(bucket: &dyn Bucket) {
    let unique = uuid::Uuid::new_v4();
    let key = |name: &str| Key::new(format!("replace_all_{unique}_{name}"));
    let (first, second, missing) = (key("first"), key("second"), key("missing"));
    bucket.insert(&first, "first-old".into(), 0).await.unwrap();
    bucket
        .insert(&second, "second-old".into(), 0)
        .await
        .unwrap();
    let replacement = |key: &Key, expected: &'static str, value: &'static str| Replacement {
        key: key.clone(),
        expected: expected.into(),
        value: value.into(),
    };
    let stored = |key: &Key| {
        let key = key.clone();
        async move { bucket.get(&key).await.unwrap() }
    };

    // The second item is stale: the first, which matches, must not be written.
    let stale = bucket
        .compare_and_replace_all(vec![
            replacement(&first, "first-old", "first-new"),
            replacement(&second, "changed-by-another-writer", "second-new"),
        ])
        .await;
    assert!(matches!(stale, Err(StoreError::Retry)), "{stale:?}");
    assert_eq!(stored(&first).await.unwrap(), "first-old");
    assert_eq!(stored(&second).await.unwrap(), "second-old");

    // A missing key is not created, and the item before it is not written.
    let absent = bucket
        .compare_and_replace_all(vec![
            replacement(&first, "first-old", "first-new"),
            replacement(&missing, "missing-old", "missing-new"),
        ])
        .await;
    assert!(
        matches!(absent, Err(StoreError::MissingKey(_))),
        "{absent:?}"
    );
    assert_eq!(stored(&first).await.unwrap(), "first-old");
    assert_eq!(stored(&missing).await, None);

    bucket
        .compare_and_replace_all(vec![
            replacement(&first, "first-old", "first-new"),
            replacement(&second, "second-old", "second-new"),
        ])
        .await
        .unwrap();
    assert_eq!(stored(&first).await.unwrap(), "first-new");
    assert_eq!(stored(&second).await.unwrap(), "second-new");
    bucket.compare_and_replace_all(Vec::new()).await.unwrap();

    bucket.delete(&first).await.unwrap();
    bucket.delete(&second).await.unwrap();
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use futures::{FutureExt, StreamExt, pin_mut};

    const BUCKET_NAME: &str = "v1/mdc";

    /// Convert the value returned by `watch()` into a broadcast stream that multiple
    /// clients can listen to.
    #[allow(dead_code)]
    pub struct TappableStream {
        tx: tokio::sync::broadcast::Sender<WatchEvent>,
    }

    #[allow(dead_code)]
    impl TappableStream {
        async fn new<T>(stream: T, max_size: usize) -> Self
        where
            T: futures::Stream<Item = WatchEvent> + Send + 'static,
        {
            let (tx, _) = tokio::sync::broadcast::channel(max_size);
            let tx2 = tx.clone();
            tokio::spawn(async move {
                pin_mut!(stream);
                while let Some(x) = stream.next().await {
                    let _ = tx2.send(x);
                }
            });
            TappableStream { tx }
        }

        fn subscribe(&self) -> tokio::sync::broadcast::Receiver<WatchEvent> {
            self.tx.subscribe()
        }
    }

    fn init() {
        crate::logging::init();
    }

    #[tokio::test]
    async fn manager_watch_emits_initial_snapshot_once_before_updates() {
        let manager = Arc::new(Manager::memory());
        let bucket = manager
            .get_or_create_bucket(BUCKET_NAME, None)
            .await
            .unwrap();
        let key = Key::new("ns/worker/generate/1".to_string());
        bucket.insert(&key, "old".into(), 1).await.unwrap();

        let cancel_token = CancellationToken::new();
        let (watch_task, mut rx) = manager
            .clone()
            .watch(BUCKET_NAME, "", None, cancel_token.clone())
            .await
            .unwrap();

        let first = tokio::time::timeout(Duration::from_secs(1), rx.recv())
            .await
            .unwrap()
            .unwrap();
        let WatchEvent::Resync(snapshot) = first else {
            panic!("expected the initial resync, got {first:?}");
        };
        assert_eq!(
            snapshot.get(&key).map(|value| value.as_ref()),
            Some(b"old".as_slice())
        );

        bucket.insert(&key, "new".into(), 2).await.unwrap();
        let second = tokio::time::timeout(Duration::from_secs(1), rx.recv())
            .await
            .unwrap()
            .unwrap();
        let WatchEvent::Put(second) = second else {
            panic!("expected updated put");
        };
        assert_eq!(
            second.value(),
            b"new",
            "the initial value must not be replayed after the snapshot"
        );

        cancel_token.cancel();
        watch_task.await.unwrap();
    }

    #[tokio::test]
    async fn manager_watch_reports_a_delete_that_follows_establishment() {
        let manager = Arc::new(Manager::memory());
        let bucket = manager
            .get_or_create_bucket(BUCKET_NAME, None)
            .await
            .unwrap();
        let key = Key::new("ns/worker/generate/1".to_string());
        bucket.insert(&key, "value".into(), 1).await.unwrap();

        let cancel_token = CancellationToken::new();
        let (watch_task, mut rx) = manager
            .clone()
            .watch(BUCKET_NAME, "", None, cancel_token.clone())
            .await
            .unwrap();
        bucket.delete(&key).await.unwrap();

        let first = tokio::time::timeout(Duration::from_secs(1), rx.recv())
            .await
            .unwrap()
            .unwrap();
        let WatchEvent::Resync(snapshot) = first else {
            panic!("expected the existing key in the initial snapshot, got {first:?}");
        };
        assert!(
            snapshot.contains_key(&key),
            "snapshot {snapshot:?} lacks {key}"
        );

        let second = tokio::time::timeout(Duration::from_secs(1), rx.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            second,
            WatchEvent::Delete(key),
            "a delete after establishment must reach the receiver"
        );

        cancel_token.cancel();
        watch_task.await.unwrap();
    }

    #[tokio::test]
    async fn manager_watch_reports_an_unavailable_bucket() {
        // A file as the store root makes every bucket directory unreachable.
        let root = tempfile::NamedTempFile::new().unwrap();
        let cancel_token = CancellationToken::new();
        let manager = Arc::new(Manager::file(cancel_token.clone(), root.path()));

        let error = manager
            .watch(BUCKET_NAME, "", None, cancel_token.clone())
            .await
            .expect_err("a bucket under a file cannot be created");

        assert!(
            matches!(error, StoreError::FilesystemError(_)),
            "expected a filesystem error, got {error:?}"
        );
        cancel_token.cancel();
    }

    #[tokio::test]
    async fn manager_watch_reports_cancellation_before_establishment() {
        let manager = Arc::new(Manager::memory());
        let cancel_token = CancellationToken::new();
        cancel_token.cancel();

        let error = manager
            .clone()
            .watch(BUCKET_NAME, "", None, cancel_token)
            .await
            .expect_err("a cancelled watch establishes no snapshot");

        assert!(
            matches!(&error, StoreError::WatchCancelled(bucket) if bucket == BUCKET_NAME),
            "expected a cancelled watch, got {error:?}"
        );
        // Give a task that outlived the failed watch its chance to run.
        tokio::task::yield_now().await;
        assert!(
            manager.get_bucket(BUCKET_NAME).await.unwrap().is_none(),
            "a cancelled watch created the bucket it gave up on"
        );
    }

    #[tokio::test]
    async fn manager_watch_abandoned_before_establishment_creates_no_bucket() {
        let manager = Arc::new(Manager::memory());

        let watch = manager
            .clone()
            .watch(BUCKET_NAME, "", None, CancellationToken::new());
        assert!(
            watch.now_or_never().is_none(),
            "the watch completed on its first poll, before its setup task could run"
        );

        tokio::task::yield_now().await;
        assert!(
            manager.get_bucket(BUCKET_NAME).await.unwrap().is_none(),
            "an abandoned watch created the bucket nobody waits for"
        );
    }

    #[tokio::test]
    async fn manager_watch_task_ends_when_its_receiver_drops() {
        let manager = Arc::new(Manager::memory());
        let (watch_task, rx) = manager
            .watch(BUCKET_NAME, "", None, CancellationToken::new())
            .await
            .unwrap();

        drop(rx);

        tokio::time::timeout(Duration::from_secs(1), watch_task)
            .await
            .expect("the watch task outlived its receiver on a quiet bucket")
            .unwrap();
    }

    #[tokio::test]
    async fn saturated_watch_channel_delivers_final_taint_state() {
        let cancel_token = CancellationToken::new();
        let (tx, mut rx) = tokio::sync::mpsc::channel(1);
        let first = WatchEvent::Put(KeyValue::new(
            Key::new("v1/mdc/ns/worker/generate/1".to_string()),
            br#"{"runtime_config":{"taints":["slow"]}}"#[..].into(),
        ));
        assert!(Manager::forward_watch_event(&tx, first.clone(), &cancel_token, BUCKET_NAME).await);

        let final_event = WatchEvent::Put(KeyValue::new(
            Key::new("v1/mdc/ns/worker/generate/1".to_string()),
            br#"{"runtime_config":{"taints":["fast"]}}"#[..].into(),
        ));
        let final_event_for_send = final_event.clone();
        let tx_clone = tx.clone();
        let cancel_clone = cancel_token.clone();
        let send_task = tokio::spawn(async move {
            Manager::forward_watch_event(
                &tx_clone,
                final_event_for_send,
                &cancel_clone,
                BUCKET_NAME,
            )
            .await
        });

        tokio::task::yield_now().await;
        assert!(
            !send_task.is_finished(),
            "send must wait for channel capacity"
        );
        assert_eq!(rx.recv().await, Some(first));
        assert!(send_task.await.unwrap());
        assert_eq!(rx.recv().await, Some(final_event));
    }

    #[tokio::test]
    async fn test_memory_storage() -> anyhow::Result<()> {
        init();

        let s = Arc::new(MemoryStore::new());
        let s2 = Arc::clone(&s);

        let bucket = s.get_or_create_bucket(BUCKET_NAME, None).await?;
        let res = bucket.insert(&"test1".into(), "value1".into(), 0).await?;
        assert_eq!(res, StoreOutcome::Created(0));

        let expected = [
            WatchEvent::Resync(HashMap::from([(Key::new("test1".into()), "value1".into())])),
            WatchEvent::Put(KeyValue::new(Key::new("test2".into()), "value2".into())),
            WatchEvent::Put(KeyValue::new(
                Key::new("test2".into()),
                "value2-updated".into(),
            )),
            WatchEvent::Put(KeyValue::new(Key::new("test3".into()), "value3".into())),
        ];

        let (got_first_tx, got_first_rx) = tokio::sync::oneshot::channel();
        let ingress = tokio::spawn(async move {
            let b2 = s2.get_or_create_bucket(BUCKET_NAME, None).await?;
            let mut stream = b2.watch().await?;

            // Put in before starting the watch-all
            let v = stream.next().await.unwrap();
            assert_eq!(v, expected[0]);

            got_first_tx.send(()).unwrap();

            // Put in after
            let v = stream.next().await.unwrap();
            assert_eq!(v, expected[1]);

            let v = stream.next().await.unwrap();
            assert_eq!(v, expected[2]);

            let v = stream.next().await.unwrap();
            assert_eq!(v, expected[3]);

            Ok::<_, StoreError>(())
        });

        // MemoryStore uses a HashMap with no inherent ordering, so we must ensure test1 is
        // fetched before test2 is inserted, otherwise they can come out in any order, and we
        // wouldn't be testing the watch behavior.
        got_first_rx.await?;

        let res = bucket.insert(&"test2".into(), "value2".into(), 0).await?;
        assert_eq!(res, StoreOutcome::Created(0));

        // Repeat a key and revision. Ignored.
        let res = bucket.insert(&"test2".into(), "value2".into(), 0).await?;
        assert_eq!(res, StoreOutcome::Exists(0));

        // Increment revision
        let res = bucket
            .insert(&"test2".into(), "value2-updated".into(), 1)
            .await?;
        assert_eq!(res, StoreOutcome::Created(1));

        let res = bucket.insert(&"test3".into(), "value3".into(), 0).await?;
        assert_eq!(res, StoreOutcome::Created(0));

        // ingress exits once it has received all values
        let _ = ingress.await?;

        Ok(())
    }

    #[tokio::test]
    async fn test_broadcast_stream() -> anyhow::Result<()> {
        init();

        let s: &'static _ = Box::leak(Box::new(MemoryStore::new()));
        let bucket: &'static _ =
            Box::leak(Box::new(s.get_or_create_bucket(BUCKET_NAME, None).await?));

        let res = bucket.insert(&"test1".into(), "value1".into(), 0).await?;
        assert_eq!(res, StoreOutcome::Created(0));

        let stream = bucket.watch().await?;
        let tap = TappableStream::new(stream, 10).await;

        let mut rx1 = tap.subscribe();
        let mut rx2 = tap.subscribe();

        let item = WatchEvent::Put(KeyValue::new(Key::new("test1".to_string()), "GK".into()));
        let item_clone = item.clone();
        let handle1 = tokio::spawn(async move {
            let b = rx1.recv().await.unwrap();
            assert_eq!(b, item_clone);
        });
        let handle2 = tokio::spawn(async move {
            let b = rx2.recv().await.unwrap();
            assert_eq!(b, item);
        });

        bucket.insert(&"test1".into(), "GK".into(), 1).await?;

        let _ = futures::join!(handle1, handle2);
        Ok(())
    }
}
