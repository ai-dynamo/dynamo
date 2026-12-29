// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::cmp;
use std::collections::HashSet;
use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant, SystemTime};
use std::{collections::HashMap, pin::Pin};

use anyhow::Context as _;
use async_trait::async_trait;
use fs4::fs_std::FileExt;
use notify::{Config, Event, EventKind, RecommendedWatcher, RecursiveMode, Watcher, event};
use parking_lot::Mutex;
use tokio_util::sync::CancellationToken;

use super::{Bucket, Key, KeyValue, Store, StoreError, StoreOutcome, WatchEvent};

/// How long until a key expires. We keep the keys alive by touching the files.
/// 10s is the same as our etcd lease expiry.
const DEFAULT_TTL: Duration = Duration::from_secs(10);

/// Don't do keep-alive any more often than this. Limits the disk write load.
const MIN_KEEP_ALIVE: Duration = Duration::from_secs(1);

/// Prefix for temporary files used in atomic writes.
/// Files with this prefix are ignored by the watcher.
const TEMP_FILE_PREFIX: &str = ".tmp_";
const TEMP_FILE_CREATE_ATTEMPTS: usize = 16;
const MUTATION_LOCK_ATTEMPTS: usize = 100;
const MUTATION_LOCK_RETRY_DELAY: Duration = Duration::from_millis(10);

/// Treat as a singleton
#[derive(Clone)]
pub struct FileStore {
    cancel_token: CancellationToken,
    root: PathBuf,
    connection_id: u64,
    /// Directories we may have created files in, for shutdown cleanup and keep-alive.
    /// Arc so that we only ever have one map here after clone.
    active_dirs: Arc<Mutex<HashMap<PathBuf, Directory>>>,
    /// Called when another process expired one of our keys. Must shut this process down.
    on_key_lost: Arc<dyn Fn() + Send + Sync>,
}

impl FileStore {
    /// A lost key cancels `cancel_token`.
    pub(super) fn new<P: Into<PathBuf>>(cancel_token: CancellationToken, root_dir: P) -> Self {
        let token = cancel_token.clone();
        Self::with_on_key_lost(cancel_token, root_dir, move || token.cancel())
    }

    pub(super) fn with_on_key_lost<P: Into<PathBuf>>(
        cancel_token: CancellationToken,
        root_dir: P,
        on_key_lost: impl Fn() + Send + Sync + 'static,
    ) -> Self {
        let fs = Self::without_expiry_thread(cancel_token, root_dir, on_key_lost);
        let c = fs.clone();
        thread::spawn(move || c.expiry_thread());
        fs
    }

    /// The caller has to run the keep-alive passes.
    fn without_expiry_thread<P: Into<PathBuf>>(
        cancel_token: CancellationToken,
        root_dir: P,
        on_key_lost: impl Fn() + Send + Sync + 'static,
    ) -> Self {
        FileStore {
            cancel_token,
            root: root_dir.into(),
            connection_id: rand::random::<u64>(),
            active_dirs: Arc::new(Mutex::new(HashMap::new())),
            on_key_lost: Arc::new(on_key_lost),
        }
    }

    /// Keep our files alive and delete expired keys.
    ///
    /// Does not return until cancellation token cancelled. On shutdown the process will
    /// often exit before we detect cancellation. That's fine.
    /// We run this in a real thread so it doesn't get delayed by tokio runtime under heavy load.
    fn expiry_thread(&self) {
        let mut stall = StallGuard::new();
        loop {
            let ttl = self.shortest_ttl();
            let keep_alive_interval = cmp::max(ttl / 3, MIN_KEEP_ALIVE);

            // Check before and after the sleep
            if self.cancel_token.is_cancelled() {
                break;
            }

            thread::sleep(keep_alive_interval);

            if self.cancel_token.is_cancelled() {
                break;
            }

            if !self.run_pass(&mut stall, keep_alive_interval, ttl) {
                break;
            }
        }
    }

    /// Touch our files, then expire other processes' files unless we just stalled.
    /// Returns false once this store must stop.
    fn run_pass(&self, stall: &mut StallGuard, interval: Duration, ttl: Duration) -> bool {
        if !self.keep_alive() {
            return false;
        }
        if stall.may_expire(interval, ttl)
            && let Err(err) = self.delete_expired_files()
        {
            tracing::error!(error = %err, "FileStore delete_expired_files");
        }
        true
    }

    /// The shortest TTL of any directory we are using.
    fn shortest_ttl(&self) -> Duration {
        let mut ttl = DEFAULT_TTL;
        let active_dirs = self.active_dirs.lock().clone();
        for (_, dir) in active_dirs {
            ttl = cmp::min(ttl, dir.ttl);
        }
        tracing::trace!("FileStore expiry shortest ttl {ttl:?}");
        ttl
    }

    /// Returns false, after starting the shutdown, if another process expired one of our keys.
    /// Peers have already dropped this worker, so it must not keep running unregistered.
    fn keep_alive(&self) -> bool {
        let active_dirs = self.active_dirs.lock().clone();
        for (_, dir) in active_dirs {
            if let Some(path) = dir.keep_alive() {
                tracing::error!(path = %path.display(), "FileStore key was expired by another process; shutting down");
                (self.on_key_lost)();
                return false;
            }
        }
        true
    }

    fn delete_expired_files(&self) -> anyhow::Result<()> {
        let active_dirs = self.active_dirs.lock().clone();
        for (path, dir) in active_dirs {
            dir.delete_expired_files()
                .with_context(|| path.display().to_string())?;
        }
        Ok(())
    }
}

#[async_trait]
impl Store for FileStore {
    type Bucket = Directory;

    /// A "bucket" is a directory
    async fn get_or_create_bucket(
        &self,
        bucket_name: &str,
        ttl: Option<Duration>,
    ) -> Result<Self::Bucket, StoreError> {
        let p = self.root.join(bucket_name);
        if let Some(dir) = self.active_dirs.lock().get(&p) {
            return Ok(dir.clone());
        };

        if p.exists() {
            // Get
            if !p.is_dir() {
                return Err(StoreError::FilesystemError(
                    "Bucket name is not a directory".to_string(),
                ));
            }
        } else {
            // Create
            fs::create_dir_all(&p).map_err(to_fs_err)?;
        }
        let candidate = Directory::new(self.root.clone(), p.clone(), ttl.unwrap_or(DEFAULT_TTL));
        let dir = self
            .active_dirs
            .lock()
            .entry(p)
            .or_insert(candidate)
            .clone();
        Ok(dir)
    }

    /// A "bucket" is a directory
    async fn get_bucket(&self, bucket_name: &str) -> Result<Option<Self::Bucket>, StoreError> {
        let p = self.root.join(bucket_name);
        if let Some(dir) = self.active_dirs.lock().get(&p) {
            return Ok(Some(dir.clone()));
        };

        if !p.exists() {
            return Ok(None);
        }
        if !p.is_dir() {
            return Err(StoreError::FilesystemError(
                "Bucket name is not a directory".to_string(),
            ));
        }
        // The filesystem itself doesn't store the TTL so for now default it
        let candidate = Directory::new(self.root.clone(), p.clone(), DEFAULT_TTL);
        let dir = self
            .active_dirs
            .lock()
            .entry(p)
            .or_insert(candidate)
            .clone();
        Ok(Some(dir))
    }

    fn connection_id(&self) -> u64 {
        self.connection_id
    }

    // This cannot be a Drop imp because DistributedRuntime is cloned various places including
    // Python. Drop doesn't get called.
    fn shutdown(&self) {
        for (_, mut dir) in self.active_dirs.lock().drain() {
            if let Err(err) = dir.delete_owned_files() {
                tracing::error!(error = %err, %dir, "Failed shutdown delete of owned files");
            }
        }
    }
}

#[derive(Clone)]
pub struct Directory {
    root: PathBuf,
    p: PathBuf,
    ttl: Duration,
    /// These are the files we created and hence must delete on shutdown
    owned_files: Arc<Mutex<HashSet<PathBuf>>>,
}

struct DirectoryMutationLock {
    _file: File,
}

impl DirectoryMutationLock {
    fn acquire(path: &Path) -> Result<Self, StoreError> {
        let file = File::open(path).map_err(to_fs_err)?;
        FileExt::lock_exclusive(&file).map_err(to_fs_err)?;
        Ok(Self { _file: file })
    }

    fn try_acquire(path: &Path) -> Result<Option<Self>, StoreError> {
        let file = File::open(path).map_err(to_fs_err)?;
        match FileExt::try_lock_exclusive(&file).map_err(to_fs_err)? {
            true => Ok(Some(Self { _file: file })),
            false => Ok(None),
        }
    }
}

impl Directory {
    fn new(root: PathBuf, p: PathBuf, ttl: Duration) -> Self {
        // Keep watched paths and event paths in the same form across symlinked roots.
        let canonical_root = root.canonicalize().unwrap_or_else(|_| root.clone());
        let canonical_path = p.canonicalize().unwrap_or_else(|_| p.clone());
        if ttl < MIN_KEEP_ALIVE {
            let h_ttl = humantime::format_duration(ttl);
            tracing::warn!(path = %p.display(), ttl = %h_ttl, "ttl is too short, increasing to {}", humantime::format_duration(MIN_KEEP_ALIVE));
        }
        let ttl = cmp::max(ttl, MIN_KEEP_ALIVE);
        Directory {
            root: canonical_root,
            p: canonical_path,
            ttl,
            owned_files: Arc::new(Mutex::new(HashSet::new())),
        }
    }

    /// Touch the files we own so they don't get deleted by a different FileStore.
    /// Returns the first owned file that is gone.
    fn keep_alive(&self) -> Option<PathBuf> {
        let owned_files = self.owned_files.lock().clone();
        for path in owned_files {
            let file = match OpenOptions::new().write(true).open(&path) {
                Ok(f) => f,
                Err(err) if err.kind() == ErrorKind::NotFound => {
                    // We disown a file before removing it and own it only once it exists. So a
                    // file that is owned and missing under this lock was removed by someone else.
                    let owned_files = self.owned_files.lock();
                    if owned_files.contains(&path) && matches!(path.try_exists(), Ok(false)) {
                        return Some(path);
                    }
                    continue;
                }
                Err(err) => {
                    tracing::error!(path = %path.display(), error = %err, "FileStore::keep_alive failed opening owned file");
                    continue;
                }
            };
            if let Err(err) = file.set_modified(SystemTime::now()) {
                tracing::error!(path = %path.display(), error = %err, "FileStore::keep_alive failed set_modified on owned file");
                continue;
            }
            tracing::trace!("FileStore keep_alive set {}", path.display());
        }
        None
    }

    /// Remove any files not touched for longer than TTL.
    /// This looks at all files in the directory to catch orphaned files from processes that didn't stop cleanly.
    /// Returns an error if we cannot open the directory. Errors inside the directory are logged
    /// but non-fatal.
    fn delete_expired_files(&self) -> anyhow::Result<()> {
        let _mutation_lock = self
            .lock_mutations_blocking()
            .map_err(anyhow::Error::from)?;
        let deadline = SystemTime::now() - self.ttl;
        let dirname = self.p.display().to_string();
        for entry in fs::read_dir(&self.p).with_context(|| dirname.clone())? {
            let entry = match entry {
                Ok(p) => p,
                Err(err) => {
                    tracing::warn!(dir = dirname, error = %err, "File store could read directory contents");
                    continue;
                }
            };
            if !entry.file_type().map(|f| f.is_file()).unwrap_or(false) {
                tracing::warn!(dir = dirname, entry = %entry.path().display(), "File store directory should only contain files");
                continue;
            }
            let ctx = entry.path().display().to_string();
            let metadata = match entry.metadata() {
                Ok(m) => m,
                Err(err) => {
                    tracing::warn!(path = %ctx, error = %err, "Failed fetching metadata");
                    continue;
                }
            };
            let last_modified = match metadata.modified() {
                Ok(lm) => lm,
                Err(err) => {
                    // We should only get an error on platforms with no mtime, which we don't
                    // support anyway.
                    tracing::warn!(path = %ctx, error = %err, "Failed reading mtime");
                    continue;
                }
            };
            if last_modified < deadline {
                tracing::info!(path = ctx, ?last_modified, "Expired");
                if let Err(err) = fs::remove_file(entry.path()) {
                    tracing::warn!(path = %ctx, error = %err, "Failed removing");
                }
            }
        }
        Ok(())
    }

    fn delete_owned_files(&mut self) -> anyhow::Result<()> {
        let _mutation_lock = self
            .lock_mutations_blocking()
            .map_err(anyhow::Error::from)?;
        let mut errs = Vec::new();
        for p in self.owned_files.lock().drain() {
            match fs::remove_file(&p) {
                Err(err) if err.kind() != ErrorKind::NotFound => {
                    errs.push(format!("{}: {err}", p.display()));
                }
                _ => {}
            }
        }
        if !errs.is_empty() {
            anyhow::bail!(errs.join(", "));
        }
        Ok(())
    }

    fn lock_mutations_blocking(&self) -> Result<DirectoryMutationLock, StoreError> {
        DirectoryMutationLock::acquire(&self.p)
    }

    async fn lock_mutations(&self) -> Result<DirectoryMutationLock, StoreError> {
        for attempt in 0..MUTATION_LOCK_ATTEMPTS {
            if let Some(lock) = DirectoryMutationLock::try_acquire(&self.p)? {
                return Ok(lock);
            }
            if attempt + 1 < MUTATION_LOCK_ATTEMPTS {
                tokio::time::sleep(MUTATION_LOCK_RETRY_DELAY).await;
            }
        }

        Err(StoreError::FilesystemError(format!(
            "timed out acquiring FileStore mutation lock for {} after {MUTATION_LOCK_ATTEMPTS} attempts",
            self.p.display()
        )))
    }

    fn write_temp_file(&self, value: &[u8]) -> Result<PathBuf, StoreError> {
        for _ in 0..TEMP_FILE_CREATE_ATTEMPTS {
            let temp_name = format!("{TEMP_FILE_PREFIX}{:016x}", rand::random::<u64>());
            let temp_path = self.p.join(&temp_name);
            if write_temp_file_at(&temp_path, value)? {
                return Ok(temp_path);
            }
        }

        Err(StoreError::FilesystemError(format!(
            "failed to create unique FileStore temp file in {} after {TEMP_FILE_CREATE_ATTEMPTS} attempts",
            self.p.display()
        )))
    }
}

impl fmt::Display for Directory {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{}", self.p.display())
    }
}

#[async_trait]
impl Bucket for Directory {
    /// Write a file to the directory by publishing a completed temp file.
    /// This ensures watchers never see a partially written file.
    /// Revision-zero inserts provide create-if-absent publication for this
    /// FileStore path, but not leases, fencing, crash durability, or strict
    /// runtime-wide cardinality guarantees.
    async fn insert(
        &self,
        key: &Key,
        value: bytes::Bytes,
        revision: u64,
    ) -> Result<StoreOutcome, StoreError> {
        let safe_key = key.url_safe();
        let full_path = self.p.join(safe_key.as_ref());
        let str_path = full_path.display().to_string();

        let _mutation_lock = self.lock_mutations().await?;
        let temp_path = self.write_temp_file(&value)?;

        if revision == 0 {
            // No-clobber publish for revision-zero inserts: the link fails if another
            // writer already created the key, and readers never see a partial target file.
            match fs::hard_link(&temp_path, &full_path) {
                Ok(()) => {
                    if let Err(err) = fs::remove_file(&temp_path) {
                        tracing::warn!(
                            path = %temp_path.display(),
                            error = %err,
                            "Failed to remove FileStore temp file after create-if-absent publish"
                        );
                    }
                    self.owned_files.lock().insert(full_path.clone());
                    return Ok(StoreOutcome::Created(0));
                }
                Err(err) if err.kind() == ErrorKind::AlreadyExists => {
                    if let Err(remove_err) = fs::remove_file(&temp_path) {
                        tracing::warn!(
                            path = %temp_path.display(),
                            error = %remove_err,
                            "Failed to remove unused FileStore temp file after create-if-absent conflict"
                        );
                    }
                    return Ok(StoreOutcome::Exists(0));
                }
                Err(err) => {
                    if let Err(remove_err) = fs::remove_file(&temp_path) {
                        tracing::warn!(
                            path = %temp_path.display(),
                            error = %remove_err,
                            "Failed to remove unused FileStore temp file after create-if-absent error"
                        );
                    }
                    return Err(to_fs_err(err));
                }
            }
        }

        // Atomic rename to target path
        fs::rename(&temp_path, &full_path)
            .with_context(|| format!("renaming {} to {}", temp_path.display(), str_path))
            .map_err(a_to_fs_err)?;

        self.owned_files.lock().insert(full_path.clone());
        Ok(StoreOutcome::Created(revision))
    }

    async fn compare_and_replace(
        &self,
        key: &Key,
        expected: bytes::Bytes,
        value: bytes::Bytes,
    ) -> Result<StoreOutcome, StoreError> {
        let full_path = self.p.join(key.url_safe().as_ref());
        let str_path = full_path.display().to_string();
        let _mutation_lock = self.lock_mutations().await?;

        let current = match fs::read(&full_path) {
            Ok(current) => current,
            Err(error) if error.kind() == ErrorKind::NotFound => {
                return Err(StoreError::MissingKey(key.to_string()));
            }
            Err(error) => return Err(to_fs_err(error)),
        };
        if current.as_slice() != expected.as_ref() {
            return Err(StoreError::Retry);
        }

        let temp_path = self.write_temp_file(&value)?;
        if let Err(error) = fs::rename(&temp_path, &full_path) {
            if let Err(remove_error) = fs::remove_file(&temp_path) {
                tracing::warn!(path = %temp_path.display(), %remove_error, "Failed to remove FileStore temp file after replace error");
            }
            return Err(a_to_fs_err(anyhow::Error::new(error).context(format!(
                "renaming {} to {}",
                temp_path.display(),
                str_path
            ))));
        }

        self.owned_files.lock().insert(full_path);
        Ok(StoreOutcome::Created(1))
    }

    /// Read a file from the directory
    async fn get(&self, key: &Key) -> Result<Option<bytes::Bytes>, StoreError> {
        let safe_key = key.url_safe();
        let full_path = self.p.join(safe_key.as_ref());
        if !full_path.exists() {
            return Ok(None);
        }
        let str_path = full_path.display().to_string();
        let data: bytes::Bytes = fs::read(&full_path)
            .context(str_path)
            .map_err(a_to_fs_err)?
            .into();
        Ok(Some(data))
    }

    /// Delete a file from the directory
    async fn delete(&self, key: &Key) -> Result<(), StoreError> {
        let safe_key = key.url_safe();
        let full_path = self.p.join(safe_key.as_ref());
        let str_path = full_path.display().to_string();
        let _mutation_lock = self.lock_mutations().await?;

        self.owned_files.lock().remove(&full_path);

        match fs::remove_file(&full_path) {
            Ok(()) => Ok(()),
            Err(err) if err.kind() == ErrorKind::NotFound => Ok(()),
            Err(err) => Err(a_to_fs_err(anyhow::Error::new(err).context(str_path))),
        }
    }

    async fn watch(
        &self,
    ) -> Result<Pin<Box<dyn futures::Stream<Item = WatchEvent> + Send + 'life0>>, StoreError> {
        let (tx, mut rx) = tokio::sync::mpsc::channel(128);

        let mut watcher = RecommendedWatcher::new(
            move |res: Result<Event, notify::Error>| {
                if let Err(err) = tx.blocking_send(res) {
                    tracing::error!(error = %err, "Failed to send file watch event");
                }
            },
            Config::default(),
        )
        .map_err(to_fs_err)?;

        watcher
            .watch(&self.p, RecursiveMode::NonRecursive)
            .map_err(to_fs_err)?;

        // Establish the filesystem watcher before reading the snapshot. Mutations that race
        // with the snapshot are buffered by notify; event values are read when consumed, so
        // replaying a buffered notification cannot regress an emitted snapshot value.
        let initial_entries = self.entries().await?;
        let dir = self.p.clone();
        let root = self.root.clone();

        Ok(Box::pin(async_stream::stream! {
            // Keep watcher alive for the duration of the stream
            let _watcher = watcher;

            yield WatchEvent::Resync(initial_entries);

            while let Some(event_result) = rx.recv().await {
                let event = match event_result {
                    Ok(event) => event,
                    Err(err) => {
                        tracing::error!(error = %err, "Failed receiving file watch event");
                        continue;
                    }
                };
                for item_path in event.paths {
                    // Skip if the event is for the directory itself
                    if item_path == dir {
                        tracing::warn!("Unexpected event on the directory itself");
                        continue;
                    }

                    let canonical_item_path = canonicalize_event_path(&item_path);

                    let key = match canonical_item_path.strip_prefix(&root) {
                        Ok(stripped) => Key::from_url_safe(&stripped.display().to_string()),
                        Err(err) => {
                            // Possibly this should be a panic.
                            // A key cannot be outside the file store root.
                            tracing::error!(
                                error = %err,
                                item_path = %canonical_item_path.display(),
                                root = %root.display(),
                                "Item in file store is not prefixed with file store root. Should be impossible. Ignoring invalid key.");
                            continue;
                        }
                    };

                    // Skip temp files used for atomic writes
                    if item_path.file_name()
                        .map(|n| n.to_string_lossy().starts_with(TEMP_FILE_PREFIX))
                        .unwrap_or(false)
                    {
                        continue;
                    }

                    match event.kind {
                        // Handle file creation, modification, and rename-to (from atomic writes)
                        EventKind::Create(event::CreateKind::File)
                        | EventKind::Modify(event::ModifyKind::Data(event::DataChange::Content))
                        | EventKind::Modify(event::ModifyKind::Name(event::RenameMode::To)) => {
                            let data: bytes::Bytes = match fs::read(&item_path) {
                                Ok(data) => data.into(),
                                Err(err) => {
                                    tracing::warn!(error = %err, item = %item_path.display(), "Failed reading event item. Skipping.");
                                    continue;
                                }
                            };
                            let item = KeyValue::new(key, data);
                            yield WatchEvent::Put(item);
                        }
                        EventKind::Remove(_) => {
                            if should_emit_delete(&item_path) {
                                yield WatchEvent::Delete(key);
                            } else {
                                tracing::debug!(
                                    item = %item_path.display(),
                                    "Suppressing stale FileStore remove event for a recreated key"
                                );
                            }
                        }
                        _ => {
                            // These happen every time the keep-alive updates last modified time
                            continue;
                        }
                    }
                }
            }
        }))
    }

    async fn entries(&self) -> Result<HashMap<Key, bytes::Bytes>, StoreError> {
        let _mutation_lock = self.lock_mutations().await?;
        let contents = fs::read_dir(&self.p)
            .with_context(|| self.p.display().to_string())
            .map_err(a_to_fs_err)?;
        let mut out = HashMap::new();
        for entry in contents {
            let entry = entry.map_err(to_fs_err)?;
            if !entry.path().is_file() {
                tracing::warn!(
                    path = %entry.path().display(),
                    "Unexpected entry, directory should only contain files."
                );
                continue;
            }

            // Skip temp files used for atomic writes
            if entry
                .file_name()
                .to_string_lossy()
                .starts_with(TEMP_FILE_PREFIX)
            {
                continue;
            }

            // Canonicalize paths to handle symlinks (e.g., /var -> /private/var on macOS)
            let canonical_entry_path = match entry.path().canonicalize() {
                Ok(p) => p,
                Err(err) => {
                    tracing::warn!(error = %err, path = %entry.path().display(), "Failed to canonicalize path. Using original path.");
                    entry.path()
                }
            };

            let key = match canonical_entry_path.strip_prefix(&self.root) {
                Ok(p) => Key::from_url_safe(&p.to_string_lossy()),
                Err(err) => {
                    tracing::error!(
                        error = %err,
                        path = %canonical_entry_path.display(),
                        root = %self.root.display(),
                        "FileStore path not in root. Should be impossible. Skipping entry."
                    );
                    continue;
                }
            };
            let data: bytes::Bytes = fs::read(entry.path())
                .with_context(|| self.p.display().to_string())
                .map_err(a_to_fs_err)?
                .into();
            out.insert(key, data);
        }
        Ok(out)
    }
}

/// Holds back expiry after a stall. Peers may have stalled with us (suspended host, paused
/// containers), so they get one TTL to touch their files first.
struct StallGuard {
    last_wall: SystemTime,
    last_boot: Duration,
    expire_from: Instant,
}

impl StallGuard {
    fn new() -> Self {
        Self {
            last_wall: SystemTime::now(),
            last_boot: time_since_boot(),
            expire_from: Instant::now(),
        }
    }

    /// Call once per keep-alive pass.
    fn may_expire(&mut self, interval: Duration, ttl: Duration) -> bool {
        let (wall, boot) = (SystemTime::now(), time_since_boot());
        // Time since boot sees a stall even if the wall clock was set back. The wall clock sees
        // a step forward, which makes every file look old.
        let gap = wall
            .duration_since(self.last_wall)
            .unwrap_or_default()
            .max(boot.saturating_sub(self.last_boot));
        (self.last_wall, self.last_boot) = (wall, boot);
        if gap > interval * 2 {
            tracing::warn!(
                ?gap,
                ?ttl,
                "FileStore stalled; not expiring keys for one TTL"
            );
            self.expire_from = Instant::now() + ttl;
        }
        Instant::now() >= self.expire_from
    }
}

/// Monotonic time that includes system suspend, which `Instant` leaves out.
fn time_since_boot() -> Duration {
    #[cfg(target_os = "linux")]
    const CLOCK: libc::clockid_t = libc::CLOCK_BOOTTIME;
    // Counts suspend on macOS, unlike on Linux.
    #[cfg(not(target_os = "linux"))]
    const CLOCK: libc::clockid_t = libc::CLOCK_MONOTONIC;

    let mut now = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `now` is a valid, writable timespec.
    let rc = unsafe { libc::clock_gettime(CLOCK, &mut now) };
    debug_assert_eq!(rc, 0);
    Duration::new(now.tv_sec as u64, now.tv_nsec as u32)
}

fn write_temp_file_at(temp_path: &Path, value: &[u8]) -> Result<bool, StoreError> {
    let mut file = match OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(temp_path)
    {
        Ok(file) => file,
        Err(err) if err.kind() == ErrorKind::AlreadyExists => return Ok(false),
        Err(err) => {
            let err = anyhow::Error::new(err)
                .context(format!("creating temp file {}", temp_path.display()));
            return Err(a_to_fs_err(err));
        }
    };

    if let Err(err) = file.write_all(value) {
        if let Err(remove_err) = fs::remove_file(temp_path) {
            tracing::warn!(
                path = %temp_path.display(),
                error = %remove_err,
                "Failed to remove FileStore temp file after write error"
            );
        }
        let err =
            anyhow::Error::new(err).context(format!("writing temp file {}", temp_path.display()));
        return Err(a_to_fs_err(err));
    }

    Ok(true)
}

fn canonicalize_event_path(path: &Path) -> PathBuf {
    if let Ok(canonical_path) = path.canonicalize() {
        return canonical_path;
    }
    let (Some(parent), Some(file_name)) = (path.parent(), path.file_name()) else {
        return path.to_path_buf();
    };
    let Ok(canonical_parent) = parent.canonicalize() else {
        return path.to_path_buf();
    };
    canonical_parent.join(file_name)
}

fn should_emit_delete(path: &Path) -> bool {
    !path.exists()
}

// For anyhow preserve the context
fn a_to_fs_err(err: anyhow::Error) -> StoreError {
    StoreError::FilesystemError(format!("{err:#}"))
}

fn to_fs_err<E: std::error::Error>(err: E) -> StoreError {
    StoreError::FilesystemError(err.to_string())
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;
    use std::fs;
    use std::os::unix::fs::symlink;
    use std::sync::Arc;
    use std::time::Duration;

    use futures::StreamExt;
    use tokio::sync::Barrier;
    use tokio_util::sync::CancellationToken;

    use crate::storage::kv::{Bucket as _, FileStore, Key, Store as _, StoreError, StoreOutcome};

    #[test]
    fn stale_remove_event_for_recreated_file_is_suppressed() {
        let temp_dir = tempfile::tempdir().unwrap();
        let path = temp_dir.path().join("recreated");

        assert!(super::should_emit_delete(&path));
        fs::write(&path, b"new").unwrap();
        assert!(!super::should_emit_delete(&path));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn contended_mutation_lock_does_not_block_runtime_worker() {
        let temp_dir = tempfile::tempdir().unwrap();
        let cancel_token = CancellationToken::new();
        let store = FileStore::new(cancel_token.clone(), temp_dir.path());
        let bucket = store.get_or_create_bucket("v1/tests", None).await.unwrap();
        let held_lock = bucket.lock_mutations_blocking().unwrap();

        let release_thread = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(200));
            drop(held_lock);
        });

        tokio::select! {
            _ = tokio::time::sleep(Duration::from_millis(50)) => {}
            _ = bucket.lock_mutations() => {
                panic!("contended mutation lock blocked the current-thread runtime");
            }
        }

        release_thread.join().unwrap();
        cancel_token.cancel();
    }

    #[tokio::test]
    async fn delete_missing_key_is_idempotent() {
        let temp_dir = tempfile::tempdir().unwrap();
        let cancel_token = CancellationToken::new();
        let store = FileStore::new(cancel_token.clone(), temp_dir.path());
        let bucket = store.get_or_create_bucket("v1/tests", None).await.unwrap();
        let key = Key::new("missing".to_string());

        bucket.delete(&key).await.unwrap();

        // An owned file that is already gone is still dropped from `owned_files`,
        // so `keep_alive` stops touching it.
        bucket.insert(&key, "value".into(), 0).await.unwrap();
        let path = bucket.p.join(key.url_safe().as_ref());
        fs::remove_file(&path).unwrap();
        bucket.delete(&key).await.unwrap();
        assert!(bucket.owned_files.lock().is_empty());

        fs::create_dir(path).unwrap();
        assert!(matches!(
            bucket.delete(&key).await,
            Err(StoreError::FilesystemError(_))
        ));

        cancel_token.cancel();
    }

    /// A pass interval so long that a slow test machine does not count as a stall.
    const NEVER_STALLED: Duration = Duration::from_secs(3600);

    /// A store whose passes run only when the test calls them.
    fn manual_store(cancel_token: &CancellationToken, root: &std::path::Path) -> FileStore {
        let token = cancel_token.clone();
        FileStore::without_expiry_thread(cancel_token.clone(), root, move || token.cancel())
    }

    /// https://github.com/ai-dynamo/dynamo/issues/18196: a peer removed our key while we were
    /// stalled. The next keep-alive must stop the runtime, not only log an error.
    #[tokio::test]
    async fn keep_alive_shuts_down_when_a_peer_expired_our_key() {
        let temp_dir = tempfile::tempdir().unwrap();
        let owner_cancel = CancellationToken::new();
        let peer_cancel = CancellationToken::new();
        let owner = manual_store(&owner_cancel, temp_dir.path());
        let peer = manual_store(&peer_cancel, temp_dir.path());
        let owned = owner.get_or_create_bucket("v1/tests", None).await.unwrap();
        peer.get_or_create_bucket("v1/tests", None).await.unwrap();
        let key = Key::new("worker".to_string());
        owned.insert(&key, "value".into(), 0).await.unwrap();

        // Same state as an owner that missed every keep-alive for two TTLs.
        let path = owned.p.join(key.url_safe().as_ref());
        fs::File::options()
            .write(true)
            .open(&path)
            .unwrap()
            .set_modified(std::time::SystemTime::now() - 2 * super::DEFAULT_TTL)
            .unwrap();
        peer.delete_expired_files().unwrap();
        assert!(!path.exists());

        assert!(!owner.keep_alive());
        assert!(owner_cancel.is_cancelled());
        assert!(!peer_cancel.is_cancelled());
        peer_cancel.cancel();
    }

    /// Our own `delete` can remove a file between the keep-alive snapshot and the open.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn unregistering_during_keep_alive_is_not_a_lost_key() {
        let temp_dir = tempfile::tempdir().unwrap();
        let cancel_token = CancellationToken::new();
        let store = manual_store(&cancel_token, temp_dir.path());
        let bucket = store.get_or_create_bucket("v1/tests", None).await.unwrap();

        let done = CancellationToken::new();
        let stop = done.clone();
        let keep_alive = std::thread::spawn(move || {
            while !stop.is_cancelled() {
                assert!(store.keep_alive());
            }
        });
        // Many keys, so that deletes land inside a keep-alive pass over its snapshot.
        let keys: Vec<Key> = (0..200).map(|i| Key::new(format!("worker-{i}"))).collect();
        for _ in 0..5 {
            for key in &keys {
                bucket.insert(key, "value".into(), 0).await.unwrap();
            }
            for key in &keys {
                bucket.delete(key).await.unwrap();
                // Registering again at once must not look like a lost key either.
                bucket.insert(key, "value".into(), 0).await.unwrap();
            }
            for key in &keys {
                bucket.delete(key).await.unwrap();
            }
        }
        done.cancel();
        keep_alive.join().unwrap();
        assert!(!cancel_token.is_cancelled());
        cancel_token.cancel();
    }

    /// Whoever resumes first must not expire peers that stalled at the same time.
    #[tokio::test]
    async fn stalled_store_gives_peers_one_ttl_before_expiring() {
        let temp_dir = tempfile::tempdir().unwrap();
        let cancel_token = CancellationToken::new();
        let first = manual_store(&cancel_token, temp_dir.path());
        let peer = manual_store(&cancel_token, temp_dir.path());
        first.get_or_create_bucket("v1/tests", None).await.unwrap();
        let bucket = peer.get_or_create_bucket("v1/tests", None).await.unwrap();
        let key = Key::new("peer".to_string());
        bucket.insert(&key, "value".into(), 0).await.unwrap();

        let ttl = super::DEFAULT_TTL;
        let path = bucket.p.join(key.url_safe().as_ref());
        fs::File::options()
            .write(true)
            .open(&path)
            .unwrap()
            .set_modified(std::time::SystemTime::now() - 2 * ttl)
            .unwrap();

        let mut stall = super::StallGuard::new();
        stall.last_wall -= 2 * ttl;
        assert!(first.run_pass(&mut stall, ttl / 3, ttl));
        assert!(path.exists(), "expired a peer right after a stall");

        // The TTL is over and the peer still has not touched its file.
        stall.expire_from = std::time::Instant::now();
        assert!(first.run_pass(&mut stall, NEVER_STALLED, ttl));
        assert!(!path.exists(), "a dead peer was never expired");
        cancel_token.cancel();
    }

    #[test]
    fn stall_is_seen_by_either_clock() {
        let (interval, ttl) = (Duration::from_secs(3), super::DEFAULT_TTL);
        assert!(super::StallGuard::new().may_expire(NEVER_STALLED, ttl));

        // Stalled for 20s while the wall clock was set back an hour.
        let mut stall = super::StallGuard::new();
        stall.last_wall += Duration::from_secs(3600);
        stall.last_boot = stall.last_boot.saturating_sub(Duration::from_secs(20));
        assert!(!stall.may_expire(interval, ttl));

        // The wall clock jumped forward.
        let mut stall = super::StallGuard::new();
        stall.last_wall -= Duration::from_secs(20);
        assert!(!stall.may_expire(interval, ttl));
    }

    #[tokio::test]
    async fn delete_wins_race_with_compare_and_replace() {
        let temp_dir = tempfile::tempdir().unwrap();
        let update_cancel = CancellationToken::new();
        let delete_cancel = CancellationToken::new();
        let update_store = FileStore::new(update_cancel.clone(), temp_dir.path());
        let delete_store = FileStore::new(delete_cancel.clone(), temp_dir.path());
        let update_bucket = Arc::new(
            update_store
                .get_or_create_bucket("v1/tests", None)
                .await
                .unwrap(),
        );
        let delete_bucket = Arc::new(
            delete_store
                .get_or_create_bucket("v1/tests", None)
                .await
                .unwrap(),
        );
        let key = Key::new("model".to_string());
        update_bucket.insert(&key, "old".into(), 0).await.unwrap();

        let barrier = Arc::new(Barrier::new(3));
        let task_bucket = update_bucket.clone();
        let task_key = key.clone();
        let task_barrier = barrier.clone();
        let update = tokio::spawn(async move {
            task_barrier.wait().await;
            task_bucket
                .compare_and_replace(&task_key, "old".into(), "new".into())
                .await
        });
        let task_bucket = delete_bucket.clone();
        let task_key = key.clone();
        let task_barrier = barrier.clone();
        let delete = tokio::spawn(async move {
            task_barrier.wait().await;
            task_bucket.delete(&task_key).await
        });

        barrier.wait().await;
        let update_result = update.await.unwrap();
        delete.await.unwrap().unwrap();
        assert!(update_result.is_ok() || matches!(update_result, Err(StoreError::MissingKey(_))));
        assert_eq!(update_bucket.get(&key).await.unwrap(), None);

        update_cancel.cancel();
        delete_cancel.cancel();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 8)]
    async fn concurrent_bucket_open_shares_ownership_registry() {
        let t = tempfile::tempdir().unwrap();
        let cancel_token = CancellationToken::new();
        let store = FileStore::new(cancel_token.clone(), t.path());
        let barrier = Arc::new(Barrier::new(32));

        let mut tasks = Vec::new();
        for _ in 0..32 {
            let store = store.clone();
            let barrier = barrier.clone();
            tasks.push(tokio::spawn(async move {
                barrier.wait().await;
                store
                    .get_or_create_bucket("v1/concurrent", None)
                    .await
                    .unwrap()
            }));
        }

        let mut directories = Vec::new();
        for task in tasks {
            directories.push(task.await.unwrap());
        }
        cancel_token.cancel();

        let ownership = &directories[0].owned_files;
        assert!(
            directories
                .iter()
                .all(|directory| Arc::ptr_eq(ownership, &directory.owned_files))
        );
    }

    #[test]
    fn deleted_event_path_canonicalizes_existing_parent() {
        let t = tempfile::tempdir().unwrap();
        let canonical_root = t.path().join("canonical");
        let bucket = canonical_root.join("v1/tests");
        fs::create_dir_all(&bucket).unwrap();
        let linked_root = t.path().join("linked");
        symlink(&canonical_root, &linked_root).unwrap();

        assert_eq!(
            super::canonicalize_event_path(&linked_root.join("v1/tests/deleted")),
            canonical_root
                .canonicalize()
                .unwrap()
                .join("v1/tests/deleted")
        );
    }

    #[tokio::test]
    async fn external_delete_is_observed_under_noncanonical_root() {
        let t = tempfile::tempdir().unwrap();
        let canonical_root = t.path().join("canonical");
        fs::create_dir_all(&canonical_root).unwrap();
        let linked_root = t.path().join("linked");
        symlink(&canonical_root, &linked_root).unwrap();
        let watcher_cancel = CancellationToken::new();
        let creator_cancel = CancellationToken::new();
        let watcher_store = FileStore::new(watcher_cancel.clone(), &linked_root);
        let creator_store = FileStore::new(creator_cancel.clone(), &canonical_root);
        let watcher_bucket = watcher_store
            .get_or_create_bucket("v1/tests", None)
            .await
            .unwrap();
        let creator_bucket = creator_store
            .get_or_create_bucket("v1/tests", None)
            .await
            .unwrap();
        let mut events = watcher_bucket.watch().await.unwrap();
        let key = Key::new("scope/item".to_string());

        creator_bucket
            .insert(&key, "value".into(), 0)
            .await
            .unwrap();
        loop {
            let event = tokio::time::timeout(Duration::from_secs(2), events.next())
                .await
                .expect("FileStore watcher did not observe value creation")
                .expect("FileStore watcher ended after value creation");
            if matches!(event, super::WatchEvent::Put(ref item) if item.key_str() == "v1/tests/scope/item")
            {
                break;
            }
        }

        creator_bucket.delete(&key).await.unwrap();
        let event = tokio::time::timeout(Duration::from_secs(2), events.next())
            .await
            .expect("FileStore watcher did not observe value deletion")
            .expect("FileStore watcher ended after value deletion");
        assert!(
            matches!(event, super::WatchEvent::Delete(ref deleted) if deleted == &Key::new("v1/tests/scope/item".to_string()))
        );

        watcher_cancel.cancel();
        creator_cancel.cancel();
    }

    #[tokio::test]
    async fn test_entries_full_path() {
        let t = tempfile::tempdir().unwrap();

        let cancel_token = CancellationToken::new();
        let m = FileStore::new(cancel_token.clone(), t.path());
        let bucket = m.get_or_create_bucket("v1/tests", None).await.unwrap();
        let _ = bucket
            .insert(&Key::new("key1/multi/part".to_string()), "value1".into(), 0)
            .await
            .unwrap();
        let _ = bucket
            .insert(&Key::new("key2".to_string()), "value2".into(), 0)
            .await
            .unwrap();
        let entries = bucket.entries().await.unwrap();
        let mut events = bucket.watch().await.unwrap();
        let snapshot = tokio::time::timeout(Duration::from_secs(2), events.next())
            .await
            .expect("FileStore watcher did not report its snapshot");
        assert_eq!(snapshot, Some(super::WatchEvent::Resync(entries.clone())));
        let keys: HashSet<Key> = entries.into_keys().collect();
        cancel_token.cancel(); // stop the background thread

        assert!(keys.contains(&Key::new("v1/tests/key1/multi/part".to_string())));
        assert!(keys.contains(&Key::new("v1/tests/key2".to_string())));
    }

    #[test]
    fn test_temp_file_creation_does_not_overwrite_existing_path() {
        let t = tempfile::tempdir().unwrap();
        let temp_path = t.path().join(".tmp_existing");

        fs::write(&temp_path, b"sentinel").unwrap();
        let created = super::write_temp_file_at(&temp_path, b"new").unwrap();

        assert!(!created);
        assert_eq!(fs::read(&temp_path).unwrap(), b"sentinel");
    }

    #[tokio::test]
    async fn test_insert_revision_zero_is_create_if_absent() {
        let t = tempfile::tempdir().unwrap();

        let cancel_token = CancellationToken::new();
        let m = FileStore::new(cancel_token.clone(), t.path());
        let bucket = m.get_or_create_bucket("v1/tests", None).await.unwrap();
        let key = Key::new("singleton".to_string());

        let first = bucket.insert(&key, "winner".into(), 0).await.unwrap();
        let second = bucket.insert(&key, "loser".into(), 0).await.unwrap();
        let value = bucket.get(&key).await.unwrap().unwrap();
        cancel_token.cancel();

        assert_eq!(first, StoreOutcome::Created(0));
        assert_eq!(second, StoreOutcome::Exists(0));
        assert_eq!(value.as_ref(), b"winner");
    }

    #[tokio::test]
    async fn test_insert_nonzero_revision_overwrites() {
        let t = tempfile::tempdir().unwrap();

        let cancel_token = CancellationToken::new();
        let m = FileStore::new(cancel_token.clone(), t.path());
        let bucket = m.get_or_create_bucket("v1/tests", None).await.unwrap();
        let key = Key::new("existing".to_string());

        bucket.insert(&key, "old".into(), 0).await.unwrap();
        let outcome = bucket.insert(&key, "new".into(), 1).await.unwrap();
        let value = bucket.get(&key).await.unwrap().unwrap();
        cancel_token.cancel();

        assert_eq!(outcome, StoreOutcome::Created(1));
        assert_eq!(value.as_ref(), b"new");
    }

    #[tokio::test]
    async fn test_concurrent_insert_revision_zero_has_one_winner() {
        let t = tempfile::tempdir().unwrap();
        let root = t.path().to_path_buf();
        let key = Key::new("singleton".to_string());

        let mut tasks = Vec::new();
        for index in 0..16 {
            let root = root.clone();
            let key = key.clone();
            tasks.push(tokio::spawn(async move {
                let cancel_token = CancellationToken::new();
                let store = FileStore::new(cancel_token.clone(), root);
                let bucket = store.get_or_create_bucket("v1/claims", None).await.unwrap();
                let value = format!("value-{index}");
                let outcome = bucket.insert(&key, value.clone().into(), 0).await.unwrap();
                let stored = bucket.get(&key).await.unwrap().unwrap();
                cancel_token.cancel();
                (outcome, String::from_utf8(stored.to_vec()).unwrap(), value)
            }));
        }

        let mut created_values = Vec::new();
        let mut observed_values = HashSet::new();
        for task in tasks {
            let (outcome, stored, attempted) = task.await.unwrap();
            observed_values.insert(stored);
            if outcome == StoreOutcome::Created(0) {
                created_values.push(attempted);
            } else {
                assert_eq!(outcome, StoreOutcome::Exists(0));
            }
        }

        assert_eq!(created_values.len(), 1);
        assert_eq!(observed_values.len(), 1);
        assert_eq!(
            observed_values.into_iter().next().unwrap(),
            created_values.pop().unwrap()
        );
    }
}
