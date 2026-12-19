// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::io::{BufReader, ErrorKind, Read, Seek};
use std::path::{Path, PathBuf};
use std::{env, fs};

use anyhow::Context as _;

use gguf_rs_lib::{GGUFError, reader::stream_reader::GGUFStreamReader};
use hf_hub::Cache;
use modelexpress_client::{
    Client as MxClient, ClientConfig as MxClientConfig, ModelProvider as MxModelProvider,
};
use modelexpress_common::{cache as mx_cache, download as mx, envs as mx_envs};

use dynamo_runtime::config::environment_names::model as env_model;

mod onnx;

const NGC_URI_PREFIX: &str = "ngc://";

fn provider_for(model_name: &str) -> MxModelProvider {
    if model_name.starts_with(NGC_URI_PREFIX) {
        MxModelProvider::Ngc
    } else {
        MxModelProvider::HuggingFace
    }
}

/// Check if a model is already cached locally with the files needed to serve it.
/// Returns the path to the cached model directory if found, None otherwise.
///
/// For tokenizer-only downloads (ignore_weights=true), we check for config.json and
/// tokenizer files. For full downloads, we also require weight files to be present.
fn get_cached_model_path(
    model_name: &str,
    provider: MxModelProvider,
    ignore_weights: bool,
) -> Option<PathBuf> {
    let cache_dir = get_model_express_cache_dir(provider);
    match provider {
        MxModelProvider::HuggingFace => {
            get_cached_model_path_in(model_name, ignore_weights, cache_dir)
        }
        _ => get_cached_provider_model_path_in(model_name, provider, ignore_weights, &cache_dir),
    }
}

fn get_cached_model_path_in(
    model_name: &str,
    ignore_weights: bool,
    cache_dir: PathBuf,
) -> Option<PathBuf> {
    let cache = Cache::new(cache_dir);
    let snapshot_path = cache
        .model(model_name.to_string())
        .get("config.json")?
        .parent()?
        .to_path_buf();
    if !hf_tokenizer_file(&snapshot_path, false).is_ok_and(|file| file.is_some())
        || (!ignore_weights
            && match hf_safetensors_check(&snapshot_path) {
                Ok(Some(ready)) => !ready,
                Ok(None) => matches!(
                    shared_offline_weights_ready(&snapshot_path),
                    Ok(Some(false))
                ),
                Err(_) => true,
            })
    {
        return None;
    }
    cached_model_dir(model_name, snapshot_path, ignore_weights)
}

/// Look up a model in a non-HuggingFace provider's cache. ModelExpress owns the layout.
fn get_cached_provider_model_path_in(
    model_name: &str,
    provider: MxModelProvider,
    ignore_weights: bool,
    cache_dir: &Path,
) -> Option<PathBuf> {
    let model_dir = mx_cache::resolve_model_path(cache_dir, provider, model_name, None).ok()?;
    cached_model_dir(model_name, model_dir, ignore_weights)
}

fn cached_model_dir(model_name: &str, dir: PathBuf, ignore_weights: bool) -> Option<PathBuf> {
    if !has_required_model_files(&dir, ignore_weights) {
        return None;
    }
    tracing::info!("Found cached model '{model_name}' at {dir:?}, skipping download");
    Some(dir)
}

/// Require model config and tokenizer files, plus weights unless explicitly skipped.
fn has_required_model_files(dir: &Path, ignore_weights: bool) -> bool {
    let has = |filename: &str| dir.join(filename).exists();

    if !has("config.json") {
        return false;
    }

    let has_tokenizer = has("tokenizer.json") || has("tiktoken.model") || has_tiktoken_file(dir);
    if !has_tokenizer {
        return false;
    }

    // For full downloads, check for weight files. When an index file is present,
    // verify the shard files it references are also cached — an index without its
    // shards is an incomplete cache that should fall through to download.
    ignore_weights
        || has("model.safetensors")
        || has("pytorch_model.bin")
        || shard_files_present(&dir.join("model.safetensors.index.json"))
        || shard_files_present(&dir.join("pytorch_model.bin.index.json"))
}

/// Check if the snapshot directory contains any `*.tiktoken` file (e.g. `qwen.tiktoken`).
fn has_tiktoken_file(dir: &Path) -> bool {
    std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .any(|e| e.path().extension().is_some_and(|ext| ext == "tiktoken"))
}

pub(crate) fn permission_denied(error: &anyhow::Error) -> bool {
    error
        .downcast_ref::<std::io::Error>()
        .is_some_and(|error| error.kind() == ErrorKind::PermissionDenied)
}

#[cfg(unix)]
#[derive(Debug, thiserror::Error)]
#[error("Looping tokenizer.json or tiktoken.model")]
pub(crate) struct FixedTokenizerLoop;

/// Prefer tokenizer.json, then tiktoken.model, then a single named .tiktoken file.
pub(crate) fn hf_tokenizer_file(dir: &Path, strict: bool) -> anyhow::Result<Option<PathBuf>> {
    hf_tokenizer_file_at(dir, strict, None)
}

fn hf_tokenizer_file_at(
    dir: &Path,
    strict: bool,
    live: Option<&Path>,
) -> anyhow::Result<Option<PathBuf>> {
    let mut empty_error = None;
    let result = (|| -> anyhow::Result<Option<PathBuf>> {
        let mut first_error = None;
        let mut readable = |path: &Path| match readable_metadata_file(path, live) {
            Err(error) if strict && error.kind() == ErrorKind::PermissionDenied => Err(error),
            Err(error)
                if error
                    .get_ref()
                    .is_some_and(|error| error.is::<EmptyMetadataFile>()) =>
            {
                empty_error.get_or_insert(error);
                Ok(false)
            }
            Err(error) if error.kind() != ErrorKind::InvalidData => {
                first_error.get_or_insert(error);
                Ok(false)
            }
            result => result,
        };
        for name in ["tokenizer.json", "tiktoken.model"] {
            let path = dir.join(name);
            if readable(&path)? {
                return Ok(Some(path));
            }
        }
        let mut candidate: Option<PathBuf> = None;
        for entry in fs::read_dir(dir).with_context(|| format!("Reading {}", dir.display()))? {
            let path = entry?.path();
            if path.extension().is_some_and(|ext| ext == "tiktoken") {
                if let Some(first) = candidate {
                    let ambiguity = format!(
                        "Multiple .tiktoken files found in {}: {} and {}",
                        dir.display(),
                        first.display(),
                        path.display()
                    );
                    // Report ambiguity while retaining the empty slot for delegated tokenizers.
                    if strict && let Some(empty) = empty_error.take() {
                        return Err(empty).context(ambiguity);
                    }
                    anyhow::bail!(ambiguity);
                }
                candidate = Some(path);
            }
        }
        if let Some(path) = &candidate
            && !readable(path)?
        {
            return Err(first_error.map_or_else(
                || anyhow::anyhow!("Unreadable tokenizer file {}", path.display()),
                Into::into,
            ));
        }
        if candidate.is_none()
            && let Some(error) = first_error
        {
            #[cfg(unix)]
            if error.raw_os_error() == Some(libc::ELOOP) {
                return Err(error).context(FixedTokenizerLoop);
            }
            return Err(error.into());
        }
        Ok(candidate)
    })();
    if matches!(result, Ok(Some(_))) || (strict && result.as_ref().is_err_and(permission_denied)) {
        return result;
    }
    empty_error.map_or(result, |error| Err(error.into()))
}

pub(crate) fn mistral_sentencepiece_version(path: &Path) -> Option<u32> {
    let name = path.file_name()?.to_str()?;
    let version = name
        .strip_prefix("tokenizer.model.v")
        .or_else(|| name.strip_prefix("tokenizer.mm.model.v"))?
        .parse::<u32>()
        .ok()?;
    (version < 11).then_some(version)
}

/// For a sharded-weights index file (e.g. `model.safetensors.index.json`), verify
/// that every shard file it references is present in the same snapshot directory.
/// Returns false on parse error, missing weight_map, empty weight_map, or any
/// missing shard file.
fn shard_files_present(index_path: &Path) -> bool {
    let Some(snapshot_dir) = index_path.parent() else {
        return false;
    };
    let Ok(Some((file, _))) = readable_file(index_path) else {
        return false;
    };
    let Ok(value) = serde_json::from_reader::<_, serde_json::Value>(BufReader::new(file)) else {
        return false;
    };
    let Some(weight_map) = value.get("weight_map").and_then(|v| v.as_object()) else {
        return false;
    };
    let shards: std::collections::HashSet<&str> =
        weight_map.values().filter_map(|v| v.as_str()).collect();
    if shards.is_empty() {
        return false;
    }
    shards.iter().all(|s| snapshot_dir.join(s).exists())
}

/// Check if offline mode is enabled via HF_HUB_OFFLINE environment variable.
fn is_offline_mode() -> bool {
    dynamo_runtime::config::env_is_truthy(env_model::huggingface::HF_HUB_OFFLINE)
}

/// Check if shared-storage mode is disabled via MODEL_EXPRESS_NO_SHARED_STORAGE.
/// When true, the Model Express client streams files from the server over gRPC
/// instead of relying on a shared filesystem path. This is required when the
/// server and worker pods do not share a filesystem (e.g. RWO PVCs, cross-namespace
/// deployments).
fn is_no_shared_storage() -> bool {
    dynamo_runtime::config::env_is_truthy(env_model::model_express::MODEL_EXPRESS_NO_SHARED_STORAGE)
}

/// Download a model using ModelExpress client. The client first requests for the model
/// from the server and fallbacks to direct download in case of server failure.
/// `ngc://` names are downloaded from NGC; all other names are Hugging Face repos.
/// If ignore_weights is true, model weight files will be skipped
/// Returns the path to the model files
///
/// If the model is already cached locally with the required files, returns the cached
/// path without making any network calls, regardless of HF_HUB_OFFLINE.
pub async fn from_hf(name: impl AsRef<Path>, ignore_weights: bool) -> anyhow::Result<PathBuf> {
    from_hf_filtered(name, ignore_weights, None, None, None).await
}

// The optional live directory identifies links that will follow a snapshot exchange.
pub(crate) type SnapshotFilter = dyn Fn(&Path, Option<&Path>) -> bool + Send + Sync;

fn excluding_revision(
    filter: Option<std::sync::Arc<SnapshotFilter>>,
    revision: String,
) -> std::sync::Arc<SnapshotFilter> {
    std::sync::Arc::new(move |path: &Path, live| {
        path.file_name() != Some(revision.as_ref())
            && filter.as_ref().is_none_or(|matches| matches(path, live))
    })
}

pub(crate) async fn from_hf_filtered(
    name: impl AsRef<Path>,
    ignore_weights: bool,
    filter: Option<std::sync::Arc<SnapshotFilter>>,
    preferred_filter: Option<std::sync::Arc<SnapshotFilter>>,
    cached_fallback: Option<std::sync::Arc<SnapshotFilter>>,
) -> anyhow::Result<PathBuf> {
    let model_name = name.as_ref().display().to_string();
    let provider = provider_for(&model_name);

    let mut config: MxClientConfig = MxClientConfig::default();
    if provider == MxModelProvider::Ngc {
        config.cache.local_path = get_model_express_cache_dir(provider);
    }
    if let Ok(endpoint) = env::var(env_model::model_express::MODEL_EXPRESS_URL) {
        config = config.with_endpoint(endpoint);
    }
    if is_no_shared_storage() {
        config.cache.shared_storage = false;
    }

    let huggingface = MxModelProvider::resolve_provider_for_model_name(&model_name, provider)
        == MxModelProvider::HuggingFace;
    if !huggingface || (config.cache.shared_storage && filter.is_none()) {
        let name = model_name.clone();
        let cached = tokio::task::spawn_blocking(move || {
            get_cached_model_path(&name, provider, ignore_weights)
        })
        .await?;
        if let Some(path) = cached {
            return Ok(path);
        }
    }

    let cache_dir = get_model_express_cache_dir(provider);
    let repo_dir = || cache_dir.join(hf_hub::Repo::model(model_name.clone()).folder_name());
    // The HF cache can include streamed snapshots even in shared-storage mode.
    if huggingface {
        let repo = repo_dir();
        let matches = filter.clone();
        let preferred = preferred_filter.clone();
        let cached = tokio::task::spawn_blocking(move || {
            if let Some(preferred) = preferred
                && let Ok(Some(path)) =
                    matching_stream_snapshot(&repo, ignore_weights, Some(preferred.as_ref()))
            {
                return Some(path);
            }
            matching_stream_snapshot(&repo, ignore_weights, matches.as_deref())
                .unwrap_or_else(|error| {
                    tracing::warn!(?repo, %error, "Failed to inspect cached Hugging Face snapshot");
                    None
                })
                .or_else(|| {
                    // A partial checkout can supply verified metadata, never authorize publication.
                    let fallback = cached_fallback?;
                    let path = main_snapshot(&repo)?;
                    fallback(&path, None).then_some(path)
                })
        })
        .await?;
        if let Some(path) = cached {
            tracing::info!(%model_name, ?path, "Found cached model, skipping download");
            return Ok(path);
        }
    }

    let shared_storage = config.cache.shared_storage;
    let filter = filter.filter(|_| huggingface);
    let (path, is_private_stream, blocked_revision) = download_model(
        &model_name,
        config,
        provider,
        cache_dir.clone(),
        ignore_weights,
        huggingface,
        filter.clone(),
    )
    .await?;
    if let Some(matches) = filter {
        let repo = repo_dir();
        return tokio::task::spawn_blocking(move || {
            // A late exact match must still respect a sidecar conflict from this request.
            let eligible = |filter| match &blocked_revision {
                Some(revision) => excluding_revision(Some(filter), revision.clone()),
                None => filter,
            };
            let matches = eligible(matches);
            if let Some(preferred) = preferred_filter.map(eligible)
                && !preferred(&path, None)
                && let Ok(Some(exact)) =
                    matching_stream_snapshot(&repo, ignore_weights, Some(preferred.as_ref()))
            {
                return Ok(exact);
            }
            if matches(&path, None) {
                return Ok(path);
            }
            // A shared fetch may have populated the HF cache while we waited for ModelExpress.
            matching_stream_snapshot(&repo, ignore_weights, Some(matches.as_ref()))?.with_context(
                || format!("No HF snapshot matches the model card checksums for {model_name}"),
            )
        })
        .await?;
    }
    if huggingface && !ignore_weights {
        let (path, needs_recovery) = tokio::task::spawn_blocking(move || {
            let is_safetensors_ready = is_private_stream || hf_safetensors_ready(&path)?;
            anyhow::ensure!(
                shared_storage || is_safetensors_ready,
                "Hugging Face checkpoint in {} is incomplete",
                path.display()
            );
            let needs_recovery = shared_storage
                && (!is_safetensors_ready
                    || matches!(shared_offline_weights_ready(&path), Ok(Some(false))));
            Ok::<_, anyhow::Error>((path, needs_recovery))
        })
        .await??;
        if needs_recovery {
            let error = format!(
                "Hugging Face checkpoint in {} is incomplete",
                path.display()
            );
            return recover_published_snapshot(path, Some(repo_dir()), false, None, true, None)
                .await
                .context(error);
        }
        return Ok(path);
    }
    Ok(path)
}

async fn download_model(
    model_name: &str,
    mut config: MxClientConfig,
    provider: MxModelProvider,
    cache_dir: PathBuf,
    ignore_weights: bool,
    huggingface: bool,
    filter: Option<std::sync::Arc<SnapshotFilter>>,
) -> anyhow::Result<(PathBuf, bool, Option<String>)> {
    if is_offline_mode() {
        tracing::warn!(
            "Offline mode enabled but model '{model_name}' not found in cache, attempting download anyway"
        );
    }

    let stream_hf = huggingface && !config.cache.shared_storage;
    let server = async {
        let staging = if stream_hf {
            // The SDK writes final filenames as chunks arrive, so stage outside snapshots.
            let staging = async {
                tokio::fs::create_dir_all(&cache_dir).await?;
                StagingCleanup::new(cache_dir.clone()).await
            }
            .await;
            match staging {
                Ok(dir) => {
                    config.cache.local_path = dir.dir()?.path().to_owned();
                    Some(dir)
                }
                Err(error)
                    if error.downcast_ref::<std::io::Error>().is_some_and(|error| {
                        matches!(
                            error.kind(),
                            ErrorKind::PermissionDenied | ErrorKind::ReadOnlyFilesystem
                        )
                    }) =>
                {
                    let hf_cache = cache_dir.clone();
                    let private_cache = config.cache.local_path.clone();
                    let separate = tokio::task::spawn_blocking(move || {
                        let hf_cache = canonical_cache_path(&hf_cache)?;
                        let private_cache = canonical_cache_path(&private_cache)?;
                        Ok::<_, std::io::Error>(!cache_paths_overlap(&hf_cache, &private_cache))
                    })
                    .await??;
                    if !separate {
                        return Err(error);
                    }
                    tracing::debug!(%error, "HF staging is not writable; using the private ModelExpress cache");
                    None
                }
                Err(error) => return Err(error),
            }
        } else {
            None
        };
        let mut client = MxClient::new(config).await?;
        let download = client
            .request_model_revision(model_name, provider, ignore_weights, None)
            .await?;
        let path = if stream_hf {
            download
                .path
                .context("ModelExpress returned no streamed snapshot")?
        } else {
            let shared = if huggingface
                && let Some(revision) = download.resolved_revision.as_deref()
            {
                match download
                    .path
                    .filter(|path| path.file_name() == Some(revision.as_ref()))
                {
                    Some(path)
                        if tokio::fs::metadata(&path)
                            .await
                            .is_ok_and(|metadata| metadata.is_dir())
                            && (filter.is_some() || {
                                let inspect = path.clone();
                                !tokio::task::spawn_blocking(move || {
                                    if ignore_weights {
                                        metadata_checkout_missing_or_empty(&inspect)
                                    } else {
                                        matches!(
                                            shared_offline_weights_ready(&inspect),
                                            Ok(Some(false))
                                        )
                                    }
                                })
                                .await?
                            }) =>
                    {
                        Some(path)
                    }
                    _ => {
                        // MX and HF_HUB_CACHE can point at different shared cache roots.
                        let repo = hf_hub::Repo::model(model_name.to_owned()).folder_name();
                        let snapshots = cache_dir.join(repo).join("snapshots");
                        let revision = revision.to_owned();
                        let matches = filter.clone();
                        tokio::task::spawn_blocking(move || {
                            let card_filter = matches.as_deref();
                            revision_snapshot(&snapshots, &revision).filter(|path| {
                                snapshot_matches_request(path, ignore_weights, card_filter, None)
                                    .unwrap_or(false)
                            })
                        })
                        .await?
                    }
                }
            } else {
                None
            };
            let path = match shared {
                Some(path) => path,
                None => client.get_model_path(model_name, provider).await?,
            };
            if huggingface && (is_upgrade_snapshot(&path) || filter.is_some()) {
                let repo = cache_dir.join(hf_hub::Repo::model(model_name.to_owned()).folder_name());
                recover_published_snapshot(
                    path,
                    Some(repo),
                    ignore_weights,
                    filter.clone(),
                    false,
                    None,
                )
                .await?
            } else {
                path
            }
        };
        Ok::<_, anyhow::Error>((staging, path, download.resolved_revision))
    };
    let error = match server.await {
        Err(error) => error,
        Ok((None, path, revision)) if stream_hf => {
            let inspect = path.clone();
            match tokio::task::spawn_blocking(move || {
                anyhow::ensure!(
                    fs::metadata(&inspect)?.is_dir()
                        && revision.as_deref().is_none_or(|revision| {
                            inspect.file_name() == Some(revision.as_ref())
                        }),
                    "ModelExpress returned an invalid private snapshot"
                );
                anyhow::ensure!(
                    ignore_weights
                        || ((!matches!(
                            safetensors_incomplete(&inspect.join("model.safetensors")),
                            Ok(true)
                        ) || hf_safetensors_ready(&inspect)?
                            || onnx_references_canonical_safetensors(&inspect, true, None))
                            && shared_offline_weights_ready(&inspect)? != Some(false)),
                    "ModelExpress returned an incomplete private snapshot"
                );
                Ok::<_, anyhow::Error>(())
            })
            .await?
            {
                Ok(()) => return Ok((path, true, None)),
                Err(error) => error,
            }
        }
        Ok((None, path, _)) => return Ok((path, false, None)),
        Ok((Some(staging), snapshot, revision)) => {
            let repo = hf_hub::Repo::model(model_name.to_owned()).folder_name();
            let cache = cache_dir.clone();
            let lock = match lock_hf_repo(&cache, &repo).await {
                Ok(lock) => lock,
                Err(error) => {
                    let repo = cache.join(repo);
                    return tokio::task::spawn_blocking(move || {
                        let result = cached_snapshot_after_lock_error(
                            &repo,
                            ignore_weights,
                            filter.as_deref(),
                            error,
                        );
                        staging.close();
                        result.map(|path| (path, false, None))
                    })
                    .await?;
                }
            };
            let matches = filter.clone();
            let result = tokio::task::spawn_blocking(move || {
                let _lock = lock;
                let result = staging.dir().and_then(|dir| {
                    publish_hf_snapshot(
                        dir,
                        &cache,
                        &repo,
                        &snapshot,
                        revision.as_deref(),
                        ignore_weights,
                        matches.as_deref(),
                    )
                });
                staging.close();
                result
            })
            .await?;
            match result {
                Err(error)
                    if error.is::<SnapshotInstallFailed>()
                        || error.is::<SnapshotChecksumMismatch>()
                        || error.is::<SnapshotSidecarConflict>() =>
                {
                    error
                }
                result => return result.map(|path| (path, false, None)),
            }
        }
    };
    tracing::warn!(%model_name, %error, "ModelExpress fetch failed, falling back to direct download");
    let blocked_revision = error
        .downcast_ref::<SnapshotSidecarConflict>()
        .map(|error| error.0.clone());
    mx_download_direct(model_name, provider, cache_dir, ignore_weights, stream_hf, filter, blocked_revision.clone()).await
        .map(|path| (path, false, blocked_revision))
        .map_err(|direct| anyhow::anyhow!(
            "ModelExpress fetch failed for '{model_name}': {error:#}. Direct fallback failed: {direct:#}"
        ))
}

fn cache_paths_overlap(hf: &Path, private: &Path) -> bool {
    if private.starts_with(hf) || hf.starts_with(private) {
        return true;
    }
    // A bind mount can give a parent of either root a different canonical path.
    #[cfg(unix)]
    for (root, path) in [(hf, private), (private, hf)] {
        if let Ok(root) = root.metadata()
            && path
                .ancestors()
                .any(|p| p.metadata().is_ok_and(|m| same_inode(&root, &m)))
        {
            return true;
        }
    }
    false
}

// Resolve existing ancestors without creating a missing cache directory.
fn canonical_cache_path(path: &Path) -> std::io::Result<PathBuf> {
    let path = std::path::absolute(path)?;
    match path.canonicalize() {
        Err(error) if error.kind() == ErrorKind::NotFound => {
            match (path.parent(), path.file_name()) {
                (Some(parent), Some(name)) => {
                    canonical_cache_path(parent).map(|parent| parent.join(name))
                }
                _ => Err(error),
            }
        }
        result => result,
    }
}

#[derive(Debug, thiserror::Error)]
#[error("Failed to install the staged Hugging Face snapshot")]
struct SnapshotInstallFailed;

#[derive(Debug, thiserror::Error)]
#[error("Streamed Hugging Face snapshot does not match the model card checksums")]
struct SnapshotChecksumMismatch;

#[derive(Debug, thiserror::Error)]
#[error("ONNX sidecar conflicts with cached weights for revision {0}")]
struct SnapshotSidecarConflict(String);

fn require_stream_weights(snapshot: &Path, ignore_weights: bool) -> anyhow::Result<()> {
    anyhow::ensure!(
        ignore_weights || stream_weights_present(snapshot, false)?,
        "Hugging Face snapshot {} is incomplete for the requested download",
        snapshot.display()
    );
    Ok(())
}

// The direct provider writes live files. Serialize those writes with the stream's copy and swap.
async fn lock_hf_repo(cache: &Path, repo: &str) -> anyhow::Result<fs::File> {
    let repo_dir = cache.join(repo);
    // Eviction removes the repository directory, so keep the lock outside it.
    let locks = cache.join(".locks");
    let lock_path = locks.join(format!("{repo}.dynamo-stream.lock"));
    let cache = cache.to_path_buf();
    let path_for_error = lock_path.clone();
    let lock = tokio::task::spawn_blocking(move || {
        ensure_cache_directory(&locks)?;
        let lock = open_hf_lock(&lock_path);
        #[cfg(target_os = "linux")]
        let lock = lock.or_else(|error| {
            use rustix::fs::{Access, AtFlags, CWD, accessat};
            use std::os::unix::fs::OpenOptionsExt as _;
            if error.kind() == ErrorKind::PermissionDenied
                && accessat(CWD, &cache, Access::WRITE_OK, AtFlags::EACCESS).is_ok()
            {
                // Local flock can lock the same inode through a read-only descriptor.
                fs::File::options()
                    .read(true)
                    .custom_flags(libc::O_NONBLOCK)
                    .open(&lock_path)
                    .or(Err(error))
            } else {
                Err(error)
            }
        });
        lock.and_then(|lock| {
            if lock.metadata()?.is_file() {
                Ok(lock)
            } else {
                Err(std::io::Error::new(
                    ErrorKind::InvalidData,
                    "Expected a regular Hugging Face lock file",
                ))
            }
        })
        .with_context(|| format!("Failed to open Hugging Face lock {}", lock_path.display()))
    })
    .await??;
    // A direct download needs the Tokio blocking pool for file I/O while it owns the lock.
    loop {
        match lock.try_lock() {
            Ok(()) => {
                return tokio::task::spawn_blocking(move || {
                    match repo_dir.symlink_metadata() {
                        Ok(metadata) if metadata.is_dir() => Ok(()),
                        Err(error) if error.kind() == ErrorKind::NotFound => Ok(()),
                        Ok(_) => Err(std::io::Error::from(ErrorKind::AlreadyExists)),
                        Err(error) => Err(error),
                    }
                    .with_context(|| {
                        format!("Failed to validate cache directory {}", repo_dir.display())
                    })?;
                    Ok(lock)
                })
                .await?;
            }
            Err(fs::TryLockError::WouldBlock) => {
                tokio::time::sleep(std::time::Duration::from_millis(50)).await
            }
            Err(fs::TryLockError::Error(error)) => {
                #[cfg(target_os = "linux")]
                if error.raw_os_error() == Some(rustix::io::Errno::BADF.raw_os_error()) {
                    return Err(error).with_context(|| {
                        format!(
                            "Hugging Face lock {} requires write access for each cache writer on this filesystem",
                            path_for_error.display()
                        )
                    });
                }
                return Err(error).with_context(|| {
                    format!(
                        "Failed to lock Hugging Face repository {repo} at {}",
                        path_for_error.display()
                    )
                });
            }
        }
    }
}

fn open_hf_lock(path: &Path) -> std::io::Result<fs::File> {
    let mut options = fs::File::options();
    options.write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::{OpenOptionsExt as _, PermissionsExt as _};

        options.custom_flags(libc::O_NONBLOCK);

        let locks = path.parent().expect("cache lock has a parent");
        match options.open(path) {
            // A group-writable setgid directory explicitly designates the lock's writer group.
            Err(error)
                if error.kind() == ErrorKind::NotFound
                    && locks.metadata()?.permissions().mode() & 0o2020 == 0o2020 =>
            {
                // Set permissions before linking the file so all writers see the same inode
                // with a writable descriptor available as soon as the lock name exists.
                let staged = tempfile::NamedTempFile::new_in(locks)?;
                staged
                    .as_file()
                    .set_permissions(fs::Permissions::from_mode(0o660))?;
                match fs::hard_link(staged.path(), path) {
                    Ok(()) => return Ok(staged.into_file()),
                    Err(error) if error.kind() == ErrorKind::AlreadyExists => {
                        return options.open(path);
                    }
                    // Filesystems without hard links may report EPERM.
                    Err(error)
                        if error.kind() == ErrorKind::Unsupported
                            || error.raw_os_error() == Some(libc::EPERM) => {}
                    Err(error) => return Err(error),
                }
            }
            Err(error) if error.kind() == ErrorKind::NotFound => {}
            result => return result,
        }
    }
    options.create(true).truncate(false).open(path)
}

const UPGRADE_PREFIX: &str = ".dynamo-upgrade-";

fn is_upgrade_snapshot(path: &Path) -> bool {
    path.file_name().is_some_and(|name| {
        name.as_encoded_bytes()
            .starts_with(UPGRADE_PREFIX.as_bytes())
    })
}

fn revision_snapshot(snapshots: &Path, revision: &str) -> Option<PathBuf> {
    if Path::new(revision).file_name()?.to_str()? != revision
        || revision.starts_with(UPGRADE_PREFIX)
    {
        return None;
    }
    let path = snapshots.join(revision);
    path.is_dir().then_some(path)
}

fn read_hf_ref(path: &Path) -> std::io::Result<String> {
    let mut options = fs::File::options();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        options.custom_flags(libc::O_NONBLOCK);
    }
    let mut file = options.open(path)?;
    let metadata = file.metadata()?;
    if !metadata.is_file() {
        #[cfg(unix)]
        if metadata.is_dir() {
            return Err(std::io::Error::from_raw_os_error(libc::EISDIR));
        }
        // InvalidData is reserved for malformed ref text, which publication may replace.
        return Err(std::io::Error::new(
            ErrorKind::InvalidInput,
            "Expected a regular Hugging Face ref file",
        ));
    }
    let mut contents = String::new();
    file.read_to_string(&mut contents)?;
    Ok(contents)
}

fn cached_stream_snapshot(repo: &Path, ignore_weights: bool) -> anyhow::Result<Option<PathBuf>> {
    let revision = match read_hf_ref(&repo.join("refs/main")) {
        Ok(revision) => revision,
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error).context("Failed to read Hugging Face refs/main"),
    };
    let Some(path) = revision_snapshot(&repo.join("snapshots"), revision.trim()) else {
        return Ok(None);
    };
    Ok(stream_model_ready(&path, ignore_weights)?.then_some(path))
}

fn main_snapshot(repo: &Path) -> Option<PathBuf> {
    let revision = read_hf_ref(&repo.join("refs/main")).ok()?;
    revision_snapshot(&repo.join("snapshots"), revision.trim())
}

// A metadata-only update can install a new revision while refs/main still serves full weights.
fn matching_stream_snapshot(
    repo: &Path,
    ignore_weights: bool,
    filter: Option<&SnapshotFilter>,
) -> anyhow::Result<Option<PathBuf>> {
    let Some(matches) = filter else {
        return cached_stream_snapshot(repo, ignore_weights);
    };
    let preferred = if ignore_weights {
        main_snapshot(repo)
    } else {
        cached_stream_snapshot(repo, ignore_weights).ok().flatten()
    };
    if preferred.as_deref().is_some_and(|p| matches(p, None)) {
        return Ok(preferred);
    }
    let snapshots = match fs::read_dir(repo.join("snapshots")) {
        Ok(entries) => entries,
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error.into()),
    };
    let mut candidates = Vec::new();
    let mut scan_error = None;
    for entry in snapshots {
        let entry = match entry {
            Ok(entry) => entry,
            Err(error) => {
                scan_error = Some(error);
                break;
            }
        };
        let path = entry.path();
        if is_upgrade_snapshot(&path) {
            continue;
        }
        let kind = match entry.file_type() {
            Ok(kind) => kind,
            Err(error) => {
                scan_error.get_or_insert(error);
                continue;
            }
        };
        if kind.is_dir() && Some(&path) != preferred.as_ref() {
            candidates.push(path);
        }
    }
    candidates.sort_unstable();
    match candidates.into_iter().find(|path| matches(path, None)) {
        Some(path) => Ok(Some(path)),
        None => scan_error.map_or(Ok(None), |error| Err(error.into())),
    }
}

async fn recover_published_snapshot(
    snapshot: PathBuf,
    hf_repo: Option<PathBuf>,
    ignore_weights: bool,
    filter: Option<std::sync::Arc<SnapshotFilter>>,
    check_hf_weights: bool,
    blocked_revision: Option<String>,
) -> anyhow::Result<PathBuf> {
    tokio::task::spawn_blocking(move || {
        let stream_offline = !check_hf_weights && mx_envs::hf_offline() && filter.is_none();
        let filtered =
            filter.is_some() || check_hf_weights || stream_offline || blocked_revision.is_some();
        let ready = move |path: &Path, live: Option<&Path>| {
            if blocked_revision.as_ref().is_some_and(|revision| {
                path.file_name().and_then(|name| name.to_str()) == Some(revision.as_str())
            }) {
                return false;
            }
            if check_hf_weights {
                filter.as_deref().is_none_or(|matches| matches(path, live))
                    && shared_offline_snapshot_ready(path, filter.is_none()).unwrap_or(false)
            } else if stream_offline {
                offline_stream_snapshot_ready(path, ignore_weights).unwrap_or(false)
            } else {
                snapshot_matches_request(path, ignore_weights, filter.as_deref(), live)
                    .unwrap_or(false)
            }
        };
        if !is_upgrade_snapshot(&snapshot) && ready(&snapshot, None) {
            return Ok(snapshot);
        }
        if let Some(repo) = hf_repo {
            // Prefer ModelExpress's revision across shared cache roots before other revisions.
            if let Some(revision) = snapshot.file_name().and_then(|name| name.to_str())
                && let Some(path) = revision_snapshot(&repo.join("snapshots"), revision)
                    .filter(|path| ready(path, None))
            {
                return Ok(path);
            }
            if (check_hf_weights || stream_offline)
                && let Ok(revision) = read_hf_ref(&repo.join("refs/main"))
                && let Some(path) = revision_snapshot(&repo.join("snapshots"), revision.trim())
                    .filter(|path| ready(path, None))
            {
                return Ok(path);
            }
            if let Some(path) = matching_stream_snapshot(
                &repo,
                ignore_weights,
                filtered.then_some(&ready as &SnapshotFilter),
            )
            .ok()
            .flatten()
            {
                return Ok(path);
            }
        }

        // The SDK can pick a private upgrade when it falls back to the newest directory.
        let repo = snapshot
            .parent()
            .and_then(Path::parent)
            .context("Missing HF repository")?;
        if (check_hf_weights || stream_offline)
            && let Ok(revision) = read_hf_ref(&repo.join("refs/main"))
            && let Some(path) = revision_snapshot(&repo.join("snapshots"), revision.trim())
                .filter(|path| ready(path, None))
        {
            return Ok(path);
        }
        matching_stream_snapshot(repo, ignore_weights, Some(&ready))?.with_context(|| {
            format!(
                "No published HF snapshot available beside {}",
                snapshot.display()
            )
        })
    })
    .await?
}

fn publish_hf_snapshot(
    staging: &tempfile::TempDir,
    cache: &Path,
    repo: &str,
    snapshot: &Path,
    resolved_revision: Option<&str>,
    ignore_weights: bool,
    filter: Option<&SnapshotFilter>,
) -> anyhow::Result<PathBuf> {
    let revision = snapshot
        .file_name()
        .and_then(|name| name.to_str())
        .context("Missing revision in streamed Hugging Face snapshot")?;
    anyhow::ensure!(
        snapshot == staging.path().join(repo).join("snapshots").join(revision)
            && !is_upgrade_snapshot(snapshot)
            && resolved_revision.is_none_or(|resolved| resolved == revision),
        "Unexpected streamed Hugging Face snapshot {}",
        snapshot.display()
    );
    let repo = cache.join(repo);
    let snapshots = repo.join("snapshots");
    let destination = snapshots.join(revision);
    let parked_checkpoint = staging.path().join("model.safetensors");
    if !ignore_weights {
        let park = (resolved_revision == Some(revision)
            && destination
                .symlink_metadata()
                .is_ok_and(|meta| meta.is_dir()))
        .then_some(parked_checkpoint.as_path());
        discard_corrupt_safetensors(snapshot, park, None)?;
    }
    let config_valid = |config: &Path| -> std::io::Result<Option<bool>> {
        let Some((file, _)) = readable_file(config)? else {
            return Ok(None);
        };
        Ok(Some(match std::io::read_to_string(file) {
            Ok(contents) => {
                crate::model_card::config_context_length(&contents, config, true).is_ok()
            }
            Err(error) if error.kind() == ErrorKind::InvalidData => false,
            Err(error) => return Err(error),
        }))
    };
    let validate = |path: &Path, live: Option<&Path>, ignore_weights, filter| {
        let ready = snapshot_matches_request(path, ignore_weights, filter, live)?;
        let config = staged_file(path, Path::new("config.json"), live)?;
        let config = config_valid(&config);
        let malformed = matches!(config, Ok(Some(false)));
        // Check JSON at publication, without requiring a specific tokenizer backend or
        // rebuilding its vocabulary on cache hits. Empty files use the native fallbacks.
        let bad_tokenizer = if matches!(config, Ok(Some(_)))
            && let Ok(Some((file, meta))) =
                readable_file(&staged_file(path, Path::new("tokenizer.json"), live)?)
            && meta.len() > 0
        {
            type Object = std::collections::HashMap<String, serde::de::IgnoredAny>;
            match serde_json::from_reader::<_, Object>(BufReader::new(file)) {
                Err(error) if error.is_io() => return Err(error.into()),
                result => result.is_err(),
            }
        } else {
            false
        };
        let usable = ready
            && (filter.is_some()
                || (!malformed && !bad_tokenizer)
                || (!ignore_weights
                    && matches!(stream_weights_with_bin(path, true, true, live), Ok(true))));
        Ok::<_, anyhow::Error>((usable, malformed, bad_tokenizer))
    };
    let ready = |path: &Path, live: Option<&Path>| validate(path, live, ignore_weights, filter);
    let (staged_ready, malformed, bad_tokenizer) = ready(snapshot, None)?;
    if !staged_ready
        && filter.is_none()
        && (ignore_weights
            || resolved_revision != Some(revision)
            || !destination
                .symlink_metadata()
                .is_ok_and(|meta| meta.is_dir()))
    {
        // Direct retries write into the live cache without validating the config.
        anyhow::ensure!(!malformed, "Invalid streamed config.json");
        anyhow::ensure!(!bad_tokenizer, "Invalid streamed tokenizer.json");
        // Only retry through the direct provider when the requested weights are accounted for.
        require_stream_weights(snapshot, ignore_weights)?;
        return Err(anyhow::anyhow!("Unsupported model metadata")).context(SnapshotInstallFailed);
    }
    ensure_cache_directory(&repo)?;
    ensure_cache_directory(&snapshots)?;
    let refs = repo.join("refs");
    ensure_cache_directory(&refs)?;
    let main_ref = refs.join("main");
    let previous = match read_hf_ref(&main_ref) {
        Ok(revision) => Some(revision),
        Err(error) if matches!(error.kind(), ErrorKind::NotFound | ErrorKind::InvalidData) => None,
        Err(error) => return Err(error).context("Failed to read Hugging Face refs/main"),
    };
    let mut keep_ref = match previous.as_deref() {
        Some(current) if current.trim() == revision => true,
        // Artifact-only requests may be cached without becoming the default model snapshot.
        _ if filter.is_some()
            && (bad_tokenizer
                || (ignore_weights
                    && (malformed || !stream_metadata_present(snapshot).unwrap_or(false)))) =>
        {
            true
        }
        Some(current) if ignore_weights => (|| {
            match revision_snapshot(&snapshots, current.trim()) {
                Some(path)
                    if filter.is_some()
                        || ignore_invalid_metadata(stream_metadata_present(&path))? =>
                {
                    // Check the default full request independently of the incoming filter.
                    ignore_invalid_metadata(validate(&path, None, false, None).map(|r| r.0))
                }
                _ => Ok(false),
            }
        })()
        .unwrap_or(true),
        _ => false,
    };
    anyhow::ensure!(
        staged_ready || destination.is_dir(),
        SnapshotChecksumMismatch
    );
    // Existing revisions may need their cached shards before the index is complete.
    if !ignore_weights
        && matches!(destination.symlink_metadata(), Err(error) if error.kind() == ErrorKind::NotFound)
        && snapshot.join("model.safetensors.index.json").is_file()
    {
        anyhow::ensure!(
            stream_weights_present(snapshot, true)?
                || stream_weights_with_bin(snapshot, false, false, None)?,
            "Staged canonical safetensors index is incomplete"
        );
    }
    let pending_ref = staging.path().join("main-ref");
    if !keep_ref {
        fs::write(&pending_ref, revision)?;
    }
    let merge = !staged_ready
        || match fs::rename(snapshot, &destination) {
            Ok(()) => false,
            Err(error)
                if matches!(
                    error.kind(),
                    ErrorKind::AlreadyExists | ErrorKind::DirectoryNotEmpty
                ) =>
            {
                true
            }
            Err(error) => {
                let failure = Err(error)
                    .with_context(|| format!("Failed to install {}", destination.display()));
                return match destination.symlink_metadata() {
                    Ok(meta) if meta.is_dir() => failure.context(SnapshotInstallFailed),
                    Err(error) if error.kind() == ErrorKind::NotFound => {
                        failure.context(SnapshotInstallFailed)
                    }
                    _ => failure,
                };
            }
        };
    if merge {
        anyhow::ensure!(
            destination.symlink_metadata()?.is_dir(),
            "Expected a cache directory at {}",
            destination.display()
        );
        // A same-parent exchange works even for a read-only checkout and keeps
        // native HF blob links at the correct relative depth during validation.
        let sibling = tempfile::Builder::new()
            .prefix(UPGRADE_PREFIX)
            .tempdir_in(&snapshots)
            .context(SnapshotInstallFailed)?;
        let staged = sibling.path();
        let result = (|| {
            fs::rename(snapshot, staged).context(SnapshotInstallFailed)?;
            // A filtered or standalone GGUF stream may include unrelated metadata.
            let live_config = destination.join("config.json");
            let keep_config = malformed && config_valid(&live_config)? == Some(true);
            if keep_config {
                fs::remove_file(staged.join("config.json"))?;
            }
            let keep_full = ignore_weights
                && match ignore_invalid_metadata(stream_model_ready(&destination, false)) {
                    Err(error)
                        if permission_denied(&error)
                            && staged_ready
                            && matches!(stream_metadata_present(staged), Ok(true))
                            && stream_metadata_present(&destination)
                                .is_err_and(|error| permission_denied(&error)) =>
                    {
                        stream_weights_present(&destination, false)?
                    }
                    result => result?,
                };
            // A metadata update can target a usable export without separate metadata.
            let keep_weights = ignore_weights
                && !keep_full
                && matches!(stream_weights_present(&destination, false), Ok(true));
            let replace_corrupt_safetensors = (ignore_weights
                || !destination.join("model.safetensors").is_symlink())
                && is_corrupt_safetensors(&destination, None)
                && stream_index_complete(staged, "model.safetensors.index.json").unwrap_or(false);
            let mut sidecars = std::collections::HashSet::new();
            for subdir in ["", "onnx"] {
                for graph in onnx_files(&destination.join(subdir), None) {
                    let incoming = staged.join(graph.strip_prefix(&destination)?);
                    let replaces_graph = incoming.exists();
                    if replaces_graph && !ignore_weights {
                        continue;
                    }
                    let referenced = onnx_sidecars(&graph);
                    if !referenced.is_empty()
                        && (!replaces_graph || same_sidecar(&graph, &incoming)?)
                    {
                        sidecars.extend(referenced);
                    }
                }
            }
            let replace_onnx =
                destination.join("onnx").is_symlink() && staged.join("onnx").is_dir();
            preserve_cached_files(
                &destination,
                staged,
                &repo.join("blobs"),
                replace_corrupt_safetensors,
                replace_onnx,
            )
            .context(SnapshotInstallFailed)?;
            if replace_onnx {
                let exchange = Some((staged, destination.as_path()));
                for entry in fs::read_dir(staged.join("onnx"))? {
                    let graph = entry?.path();
                    anyhow::ensure!(
                        graph.extension().is_none_or(|ext| ext != "onnx")
                            || onnx::external_data_complete_at(&graph, exchange)?,
                        "Incomplete staged ONNX directory"
                    );
                }
            }
            if keep_config && filter.is_none() && !staged_ready {
                // Retained weights must independently justify ignoring a malformed config.
                anyhow::ensure!(
                    stream_weights_with_bin(staged, true, true, Some(&destination))?,
                    "Invalid streamed config.json"
                );
            }
            let after_exchange =
                |name: &str| staged_file(staged, Path::new(name), Some(&destination));
            for entry in fs::read_dir(&destination)? {
                let entry = entry?;
                let filename = entry.file_name();
                let Some(name) = filename.to_str() else {
                    continue;
                };
                // Another export can satisfy readiness even if a retained shard link breaks.
                if name.ends_with(".safetensors")
                    && matches!(
                        numbered_weights_complete(&destination, name, None, true),
                        Ok(true)
                    )
                {
                    anyhow::ensure!(
                        numbered_weights_complete(staged, name, Some(&destination), true)?,
                        "Staged numbered safetensors group is incomplete: {name}"
                    );
                }
                if !name.ends_with(".gguf")
                    || !matches!(gguf_weights_complete(&destination, name, None), Ok(true))
                {
                    continue;
                }
                if let Some((base, _, count)) = name.strip_suffix(".gguf").and_then(gguf_split_name)
                    && let Ok(parts) = count.parse::<u16>()
                    && parts > 1
                {
                    anyhow::ensure!(
                        split_gguf_check(staged, base, parts, Some(&destination))? != Some(false),
                        "Staged GGUF split group is incomplete: {name}"
                    );
                    continue;
                }
                let staged_payload = after_exchange(name)?;
                let incomplete =
                    match gguf_metadata(&staged_payload, /* allow_short_prefix */ false) {
                        Ok(Some((reader, actual))) => {
                            let cannot_replace_standalone = reader.tensor_infos().is_empty()
                                || (gguf_is_model(&reader)
                                    && reader
                                        .metadata()
                                        .get("split.count")
                                        .and_then(|count| count.as_u64())
                                        .is_some_and(|count| count > 1));
                            !gguf_payload_fits(&reader, actual)
                                || matches!(
                                    reader
                                        .metadata()
                                        .get("general.type")
                                        .and_then(|kind| kind.as_str()),
                                    Some("adapter" | "imatrix")
                                )
                                || (cannot_replace_standalone
                                    && open_model_gguf(&destination.join(name))?
                                        .is_some_and(|live| gguf_allows_standalone(&live)))
                        }
                        Err(error) => error.kind() == ErrorKind::UnexpectedEof,
                        Ok(None) => !staged_payload.try_exists()?,
                    };
                anyhow::ensure!(
                    !incomplete,
                    "Staged GGUF file is truncated or is not a full model: {name}"
                );
            }
            if !ignore_weights {
                discard_corrupt_safetensors(staged, None, Some(&destination))?;
                if readable_file_len(&parked_checkpoint)?.is_some() {
                    let checkpoint = staged.join("model.safetensors");
                    let saved = staging.path().join("cached-model.safetensors");
                    let has_cached = match fs::rename(&checkpoint, &saved) {
                        Ok(()) => true,
                        Err(error) if error.kind() == ErrorKind::NotFound => false,
                        Err(error) => return Err(error.into()),
                    };
                    fs::rename(&parked_checkpoint, &checkpoint)?;
                    let referenced =
                        onnx_references_canonical_safetensors(staged, false, Some(&destination));
                    if has_cached {
                        fs::rename(&checkpoint, &parked_checkpoint)?;
                        fs::rename(&saved, &checkpoint)?;
                        anyhow::ensure!(
                            !referenced || same_sidecar(&checkpoint, &parked_checkpoint)?,
                            SnapshotSidecarConflict(revision.to_owned())
                        );
                    } else if !referenced {
                        fs::remove_file(checkpoint)?;
                    }
                }
            }
            for sidecar in sidecars {
                let relative = sidecar.strip_prefix(&destination)?;
                let incoming = staged_file(staged, relative, Some(&destination))?;
                anyhow::ensure!(
                    same_sidecar(&sidecar, &incoming)?,
                    SnapshotSidecarConflict(revision.to_owned())
                );
            }
            for subdir in ["", "onnx"] {
                for cached in onnx_files(&destination.join(subdir), None) {
                    if !matches!(onnx::external_data_complete(&cached), Ok(true)) {
                        continue;
                    }
                    let incoming = staged.join(cached.strip_prefix(&destination)?);
                    let complete = onnx::shared_external_data_complete_at(
                        &incoming,
                        &mut std::collections::HashSet::new(),
                        &mut false,
                        Some((staged, &destination)),
                    );
                    // Incoming downloads are regular files; surviving graph links were retained.
                    if !ignore_weights {
                        if (matches!(&complete, Ok(Some(false)))
                            || complete.as_ref().is_err_and(|error| {
                                #[cfg(unix)]
                                if error.raw_os_error() == Some(libc::ELOOP) {
                                    return true;
                                }
                                error.kind() == ErrorKind::NotADirectory
                            }))
                            && (incoming.is_symlink() || same_sidecar(&cached, &incoming)?)
                        {
                            return Err(SnapshotSidecarConflict(revision.to_owned()).into());
                        }
                        continue;
                    }
                    anyhow::ensure!(
                        complete? != Some(false),
                        "Staged ONNX graph is incomplete after preserving cached files: {}",
                        incoming.display()
                    );
                }
            }
            // An unreadable old index can still be repaired by a metadata update.
            let index = "model.safetensors.index.json";
            if !matches!(
                after_exchange("model.safetensors")
                    .and_then(|file| safetensors_complete(&file, true)),
                Ok(Some(true))
            ) && matches!(stream_index_complete(&destination, index), Ok(true))
            {
                anyhow::ensure!(
                    stream_index_check(staged, index, false, Some(&destination))? == Some(true),
                    "Staged canonical safetensors index is incomplete"
                );
            }
            let index = "pytorch_model.bin.index.json";
            if matches!(stream_index_complete(&destination, index), Ok(true)) {
                anyhow::ensure!(
                    stream_index_check(staged, index, false, Some(&destination))? == Some(true),
                    "Staged PyTorch index is incomplete"
                );
            }
            let index = "consolidated.safetensors.index.json";
            if matches!(stream_index_complete(&destination, index), Ok(true)) {
                anyhow::ensure!(
                    stream_index_check(staged, index, true, Some(&destination))? != Some(false),
                    "Staged consolidated safetensors index is incomplete"
                );
            }
            for native in ["model.safetensors", "consolidated.safetensors"] {
                let incoming = staged.join(native);
                // A metadata refresh can replace the target of a retained link.
                if (!ignore_weights || incoming.is_symlink())
                    && matches!(
                        safetensors_complete(&destination.join(native), true),
                        Ok(Some(true))
                    )
                {
                    let incomplete = safetensors_incomplete(&after_exchange(native)?);
                    anyhow::ensure!(
                        !matches!(incomplete, Ok(true)),
                        "Staged native safetensors file is incomplete"
                    );
                }
            }
            preserve_directory_permissions(&destination, staged).context(SnapshotInstallFailed)?;
            let (staged_ready, malformed, bad_tokenizer) = ready(staged, Some(&destination))?;
            if bad_tokenizer {
                // A checked artifact can leave a broken tokenizer untouched, but cannot promote it.
                anyhow::ensure!(
                    ignore_weights
                        && filter.is_some()
                        && same_sidecar(
                            &destination.join("tokenizer.json"),
                            &after_exchange("tokenizer.json")?
                        )?,
                    "Staged snapshot would invalidate tokenizer.json"
                );
                keep_ref = true;
            }
            anyhow::ensure!(
                !malformed || config_valid(&live_config)? != Some(true),
                "Staged snapshot would invalidate the cached config.json"
            );
            anyhow::ensure!(staged_ready || filter.is_none(), SnapshotChecksumMismatch);
            anyhow::ensure!(
                staged_ready
                    && (!keep_full
                        || snapshot_matches_request(staged, false, None, Some(&destination))?)
                    && (!keep_weights
                        || stream_weights_with_bin(staged, false, true, Some(&destination))?),
                "Staged Hugging Face snapshot is incomplete after preserving cached files"
            );
            exchange_snapshots(staged, &destination)
                .with_context(|| {
                    format!("Failed to exchange HF snapshot {}", destination.display())
                })
                .context(SnapshotInstallFailed)
        })();
        close_staging(sibling);
        result?;
    }
    if !keep_ref {
        fs::rename(pending_ref, main_ref).context("Failed to publish Hugging Face refs/main")?;
    }
    Ok(destination)
}

// Keep local-only files and native Hub blob links at the same relative paths.
// Hard links let a metadata request retain existing weights without copying them.
fn preserve_cached_files(
    old: &Path,
    staged: &Path,
    blobs: &Path,
    replace_corrupt_safetensors: bool,
    replace_onnx: bool,
) -> anyhow::Result<()> {
    for entry in fs::read_dir(old)? {
        let entry = entry?;
        let dest = staged.join(entry.file_name());
        let mut source = entry.path();
        let mut kind = entry.file_type()?;
        if replace_onnx && entry.file_name() == "onnx" {
            // Only expand a direct alias to a real sibling directory.
            let link = fs::read_link(&source)?;
            anyhow::ensure!(
                link.file_name() == Some(link.as_os_str()),
                "Invalid ONNX directory alias"
            );
            source = old.join(link);
            kind = source.symlink_metadata()?.file_type();
        }
        if kind.is_dir() {
            ensure_cache_directory(&dest)?;
            preserve_cached_files(&source, &dest, blobs, false, false)?;
            preserve_directory_permissions(&source, &dest)?;
        } else if dest.try_exists()? {
            anyhow::ensure!(
                dest.symlink_metadata()?.is_file(),
                "Conflicting staged file {}",
                dest.display()
            );
            // Keep access restrictions on a file replaced by the complete stream.
            match source.metadata() {
                Ok(meta) if meta.is_file() => {
                    let permissions = meta.permissions();
                    #[cfg(unix)]
                    let permissions = {
                        use std::os::unix::fs::PermissionsExt as _;
                        fs::Permissions::from_mode(permissions.mode() | 0o400)
                    };
                    #[cfg(unix)]
                    {
                        use std::os::unix::fs::MetadataExt as _;
                        let incoming = dest.metadata()?;
                        if incoming.nlink() > 1 && incoming.permissions() != permissions {
                            let copy = tempfile::NamedTempFile::new_in(staged)?;
                            fs::copy(&dest, copy.path())?;
                            copy.persist(&dest).map_err(|error| error.error)?;
                        }
                    }
                    fs::set_permissions(&dest, permissions)?;
                }
                Err(error) if error.kind() == ErrorKind::NotFound => {}
                // A dangling or looping link has no target mode to preserve.
                Err(error) if kind.is_symlink() && error.kind() == ErrorKind::NotADirectory => {}
                #[cfg(unix)]
                Err(error) if kind.is_symlink() && error.raw_os_error() == Some(libc::ELOOP) => {}
                Ok(_) => anyhow::bail!("Conflicting cache entry {}", source.display()),
                Err(error) => return Err(error.into()),
            }
        } else if replace_corrupt_safetensors && entry.file_name() == "model.safetensors" {
            // Loaders can prefer the corrupt file over the complete staged index.
            continue;
        } else if let Err(error) = fs::hard_link(&source, &dest) {
            if error.kind() != ErrorKind::PermissionDenied || !(kind.is_file() || kind.is_symlink())
            {
                return Err(error)
                    .with_context(|| format!("Failed to preserve {}", source.display()));
            }
            let source = if kind.is_symlink() {
                hf_blob_target(&source, &blobs.canonicalize()?)?
            } else {
                source
            };
            fs::copy(&source, &dest)
                .with_context(|| format!("Failed to copy cached file {}", source.display()))?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt as _;
                let mut permissions = dest.metadata()?.permissions();
                if permissions.mode() & 0o400 == 0 {
                    permissions.set_mode(permissions.mode() | 0o400);
                    fs::set_permissions(&dest, permissions).with_context(|| {
                        format!(
                            "Failed to add owner-read to copied cache file {}",
                            dest.display()
                        )
                    })?;
                }
            }
        }
    }
    Ok(())
}

fn preserve_directory_permissions(old: &Path, staged: &Path) -> std::io::Result<()> {
    let permissions = old.metadata()?.permissions();
    #[cfg(unix)]
    let permissions = {
        use std::os::unix::fs::PermissionsExt as _;
        fs::Permissions::from_mode(permissions.mode() | 0o500)
    };
    fs::set_permissions(staged, permissions)
}

// Failure and cancellation must not recursively delete staging on a Tokio worker.
struct StagingCleanup(Option<tempfile::TempDir>);

impl StagingCleanup {
    async fn new(cache_dir: PathBuf) -> anyhow::Result<Self> {
        let span = tracing::Span::current();
        Ok(tokio::task::spawn_blocking(move || {
            let _span = span.enter();
            let mut builder = tempfile::Builder::new();
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                builder.permissions(fs::Permissions::from_mode(0o700));
            }
            builder
                .prefix(".mx-")
                .tempdir_in(cache_dir)
                .map(|dir| Self(Some(dir)))
        })
        .await??)
    }

    fn dir(&self) -> anyhow::Result<&tempfile::TempDir> {
        self.0
            .as_ref()
            .context("Missing ModelExpress staging directory")
    }

    fn close(mut self) {
        if let Some(dir) = self.0.take() {
            close_staging(dir);
        }
    }
}

impl Drop for StagingCleanup {
    fn drop(&mut self) {
        let Some(dir) = self.0.take() else {
            return;
        };
        match tokio::runtime::Handle::try_current() {
            Ok(runtime) => {
                let span = tracing::Span::current();
                runtime.spawn_blocking(move || {
                    let _span = span.enter();
                    close_staging(dir);
                });
            }
            Err(_) => close_staging(dir),
        }
    }
}

fn close_staging(staging: tempfile::TempDir) {
    let path = staging.path().to_owned();
    let cleanup = staging.close();
    #[cfg(unix)]
    let cleanup = cleanup.or_else(|error| {
        if error.kind() != ErrorKind::PermissionDenied {
            return Err(error);
        }
        make_staging_dirs_writable(&path)?;
        fs::remove_dir_all(&path)
    });
    if let Err(error) = cleanup {
        tracing::warn!(?path, %error, "Failed to remove ModelExpress staging directory");
    }
}

// An exchanged checkout can retain read-only directories inside private staging.
#[cfg(unix)]
fn make_staging_dirs_writable(root: &Path) -> std::io::Result<()> {
    use std::os::unix::fs::{MetadataExt, PermissionsExt};
    let owner = root.symlink_metadata()?.uid();
    let mut pending = vec![root.to_owned()];
    while let Some(dir) = pending.pop() {
        let meta = dir.symlink_metadata()?;
        let mode = meta.permissions().mode();
        if meta.uid() == owner && mode & 0o700 != 0o700 {
            fs::set_permissions(&dir, fs::Permissions::from_mode(mode | 0o700))?;
        }
        for entry in fs::read_dir(dir)? {
            let entry = entry?;
            if entry.file_type()?.is_dir() {
                pending.push(entry.path());
            }
        }
    }
    Ok(())
}

#[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
fn exchange_snapshots(staged: &Path, live: &Path) -> std::io::Result<()> {
    use rustix::fs::{CWD, RenameFlags, renameat_with};
    Ok(renameat_with(
        CWD,
        staged,
        CWD,
        live,
        RenameFlags::EXCHANGE,
    )?)
}

#[cfg(not(any(target_os = "linux", target_os = "android", target_vendor = "apple")))]
fn exchange_snapshots(_: &Path, _: &Path) -> std::io::Result<()> {
    Err(std::io::Error::from(ErrorKind::Unsupported))
}

// The SDK can resolve a directory without checking which files it contains.
fn stream_model_ready(dir: &Path, ignore_weights: bool) -> anyhow::Result<bool> {
    snapshot_matches_request(dir, ignore_weights, None, None)
}

fn snapshot_matches_request(
    dir: &Path,
    ignore_weights: bool,
    filter: Option<&SnapshotFilter>,
    live: Option<&Path>,
) -> anyhow::Result<bool> {
    if let Some(matches) = filter {
        let accepted = matches(dir, live);
        if !accepted || ignore_weights {
            return Ok(accepted);
        }
    }
    let has_metadata = stream_metadata_present_at(dir, live);
    if ignore_weights {
        return has_metadata;
    }
    // A standalone GGUF carries its own metadata, even if separate metadata is unreadable.
    let weights = stream_weights_with_bin(dir, !matches!(has_metadata, Ok(true)), true, live);
    if matches!(weights, Ok(true)) {
        return Ok(true);
    }
    if matches!(has_metadata, Ok(true))
        && matches!(
            readable_metadata_file(&dir.join("config.json"), live),
            Ok(true)
        )
        && hf_tokenizer_file_at(dir, false, live)
            .is_err_and(|error| empty_hf_tokenizer_name(&error).is_some())
    {
        match stream_weights_with_bin(dir, true, true, live) {
            Ok(true) => return Ok(true),
            Err(error) if weights.is_ok() => return Err(error),
            _ => {}
        }
    }
    weights?;
    has_metadata.map(|_| false)
}

pub(crate) fn readable_file(path: &Path) -> std::io::Result<Option<(fs::File, fs::Metadata)>> {
    match fs::metadata(path) {
        Ok(meta) if meta.is_file() => {
            let mut options = fs::File::options();
            options.read(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt as _;
                options.custom_flags(libc::O_NONBLOCK);
            }
            let file = options.open(path)?;
            let opened = file.metadata()?;
            Ok(opened.is_file().then_some((file, opened)))
        }
        Ok(_) => Ok(None),
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error),
    }
}

pub(crate) fn readable_file_len(path: &Path) -> std::io::Result<Option<u64>> {
    Ok(readable_file(path)?.map(|(_, metadata)| metadata.len()))
}

#[derive(Debug, thiserror::Error)]
#[error("Empty model metadata file {}", .0.display())]
struct EmptyMetadataFile(PathBuf);

pub(crate) fn empty_hf_tokenizer_name(error: &anyhow::Error) -> Option<&std::ffi::OsStr> {
    let EmptyMetadataFile(path) = error
        .downcast_ref::<std::io::Error>()?
        .get_ref()?
        .downcast_ref::<EmptyMetadataFile>()?;
    let name = path.file_name()?;
    (name == "tokenizer.json"
        || name == "tiktoken.model"
        || path.extension().is_some_and(|ext| ext == "tiktoken"))
    .then_some(name)
}

// Read the exchanged target but keep the logical name for empty-tokenizer fallback.
fn metadata_file_len(path: &Path, live: Option<&Path>) -> std::io::Result<Option<u64>> {
    if let (Some(root), Some(dir), Some(name)) = (live, path.parent(), path.file_name()) {
        return readable_file_len(&staged_file(dir, Path::new(name), Some(root))?);
    }
    readable_file_len(path)
}

fn readable_metadata_file(path: &Path, live: Option<&Path>) -> std::io::Result<bool> {
    match metadata_file_len(path, live)? {
        Some(0) => Err(std::io::Error::new(
            ErrorKind::InvalidData,
            EmptyMetadataFile(path.to_owned()),
        )),
        size => Ok(size.is_some()),
    }
}

fn ignore_invalid_metadata(result: anyhow::Result<bool>) -> anyhow::Result<bool> {
    match result {
        Err(error)
            if error
                .downcast_ref::<std::io::Error>()
                .is_some_and(|error| error.kind() == ErrorKind::InvalidData) =>
        {
            Ok(false)
        }
        result => result,
    }
}

pub(crate) fn native_vocabulary_present(dir: &Path) -> bool {
    let has = |name: &str| {
        readable_file_len(&dir.join(name)).is_ok_and(|size| size.is_some_and(|len| len > 0))
    };
    has("vocab.txt") || (has("vocab.json") && has("merges.txt"))
}

pub(crate) fn native_sentencepiece_present(
    dir: &Path,
    live: Option<&Path>,
) -> std::io::Result<bool> {
    let mut first_error = None;
    let result = (|| {
        let mut nonempty = |path: &Path| match metadata_file_len(path, live) {
            Ok(size) => size.is_some_and(|len| len > 0),
            Err(error) => {
                first_error.get_or_insert(error);
                false
            }
        };
        for name in [
            "tokenizer.model",
            "spiece.model",
            "spm.model",
            "sentencepiece.bpe.model",
        ] {
            if nonempty(&dir.join(name)) {
                return Ok(true);
            }
        }
        if nonempty(&dir.join("params.json")) || nonempty(&dir.join("config.json")) {
            for entry in fs::read_dir(dir)? {
                let path = entry?.path();
                if mistral_sentencepiece_version(&path).is_some() && nonempty(&path) {
                    return Ok(true);
                }
            }
        }
        Ok(false)
    })();
    if matches!(result, Ok(true)) {
        return result;
    }
    first_error.map_or(result, Err)
}

pub(crate) fn native_tekken_present(dir: &Path, live: Option<&Path>) -> anyhow::Result<bool> {
    Ok(native_tekken_metadata(dir, live)?.is_some())
}

fn native_tekken_metadata(
    dir: &Path,
    live: Option<&Path>,
) -> anyhow::Result<Option<crate::model_card::TekkenMetadata>> {
    if !readable_metadata_file(&dir.join("params.json"), live)? {
        return Ok(None);
    }
    let tekken = staged_file(dir, Path::new("tekken.json"), live)?;
    if !readable_metadata_file(&tekken, None)? {
        return Ok(None);
    }
    let Some((file, _)) = readable_file(&tekken)? else {
        return Ok(None);
    };
    match serde_json::from_reader::<_, crate::model_card::TekkenMetadata>(BufReader::new(file)) {
        Ok(metadata) => Ok(Some(metadata)),
        Err(error) if error.is_io() => Err(std::io::Error::from(error).into()),
        Err(_) => Ok(None),
    }
}

fn stream_metadata_present(dir: &Path) -> anyhow::Result<bool> {
    stream_metadata_present_at(dir, None)
}

fn stream_metadata_present_at(dir: &Path, live: Option<&Path>) -> anyhow::Result<bool> {
    let mut first_error = None;
    let mut empty_hf_error = None;
    let mut readable = |path: &Path| match readable_metadata_file(path, live) {
        Ok(readable) => readable,
        Err(error) => {
            first_error.get_or_insert(error);
            false
        }
    };
    let mut has = |name: &str| readable(&dir.join(name));
    let hf_config = has("config.json");
    let hf_sidecars = |has: &mut dyn FnMut(&str) -> bool| {
        hf_config
            && (has("tokenizer.model")
                || has("spiece.model")
                || has("spm.model")
                || has("sentencepiece.bpe.model")
                || has("vocab.txt")
                || (has("vocab.json") && has("merges.txt")))
    };
    if hf_config {
        match hf_tokenizer_file_at(dir, false, live) {
            Ok(Some(_)) => return Ok(true),
            Ok(None) => {}
            Err(error) => {
                let Some(name) = empty_hf_tokenizer_name(&error) else {
                    return Err(error);
                };
                // Only native Tekken can omit a non-UTF-8 placeholder from the wire card.
                if name.to_str().is_none() {
                    return match native_tekken_metadata(dir, live)? {
                        Some(meta) if meta.supports_rust_renderer() => Ok(true),
                        _ => Err(error),
                    };
                }
                if hf_sidecars(&mut has)
                    || native_sentencepiece_present(dir, live).is_ok_and(|present| present)
                    || native_tekken_present(dir, live)?
                {
                    return Ok(true);
                }
                empty_hf_error = Some(error);
            }
        }
    }
    if !hf_config && staged_file(dir, Path::new("config.json"), live)?.try_exists()? {
        return first_error.map_or(Ok(false), |error| Err(error.into()));
    }
    // Native loaders may use these sidecars when there is no Rust tokenizer.
    let mistral = has("params.json");
    let native = hf_sidecars(&mut has) || (mistral && has("tokenizer.model"));
    if native && empty_hf_error.is_none() {
        return Ok(true);
    }
    if mistral || (hf_config && empty_hf_error.is_none()) {
        for entry in fs::read_dir(dir)? {
            let path = entry?.path();
            if mistral_sentencepiece_version(&path).is_some() && readable(&path) {
                return Ok(true);
            }
        }
    }
    if mistral
        && empty_hf_error.is_none()
        && readable(&dir.join("tekken.json"))
        && native_tekken_present(dir, live)?
    {
        return Ok(true);
    }
    if let Some(error) = empty_hf_error {
        return Err(error);
    }
    first_error.map_or(Ok(false), |error| Err(error.into()))
}

const SHARDED_WEIGHT_NAMES: [&str; 6] = [
    "model.safetensors",
    "consolidated.safetensors",
    "pytorch_model.bin",
    "model.bin",
    "consolidated.pth",
    "model.pth",
];

fn stream_weights_present(dir: &Path, gguf_only: bool) -> anyhow::Result<bool> {
    stream_weights_with_bin(dir, gguf_only, true, None)
}

fn stream_weights_with_bin(
    dir: &Path,
    gguf_only: bool,
    allow_pytorch_bin: bool,
    live: Option<&Path>,
) -> anyhow::Result<bool> {
    scan_weights(dir, gguf_only, allow_pytorch_bin, live, false)
}

fn scan_weights(
    dir: &Path,
    gguf_only: bool,
    allow_pytorch_bin: bool,
    live: Option<&Path>,
    skip_onnx: bool,
) -> anyhow::Result<bool> {
    // The standard standalone file takes precedence over the sharded index.
    if !gguf_only
        && let Some(complete) = safetensors_complete(
            &staged_file(dir, Path::new("model.safetensors"), live)?,
            true,
        )?
    {
        return Ok(complete || onnx_references_canonical_safetensors(dir, false, live));
    }
    let mut first_error = None;
    let mut nonempty = |name: &str| {
        let result = staged_file(dir, Path::new(name), live).and_then(|file| {
            if name.ends_with(".safetensors") {
                safetensors_complete(&file, true)
            } else {
                readable_file_len(&file).map(|size| size.map(|len| len > 0))
            }
        });
        match result {
            Ok(ready) => ready.unwrap_or(false),
            Err(error) => {
                first_error.get_or_insert_with(|| error.into());
                false
            }
        }
    };
    if !gguf_only
        && SHARDED_WEIGHT_NAMES
            .into_iter()
            .filter(|&name| {
                !matches!(name, "model.bin" | "model.safetensors")
                    && (allow_pytorch_bin || name != "pytorch_model.bin")
            })
            .chain([
                "model.tflite",
                "model.pt",
                "model.h5",
                "tf_model.h5",
                "model.msgpack",
                "flax_model.msgpack",
            ])
            .any(&mut nonempty)
    {
        return Ok(true);
    }
    // model.bin can be either standalone weights or an ONNX external data file.
    let mut standalone_bin = !gguf_only && nonempty("model.bin");

    let onnx_dir = if gguf_only {
        None
    } else {
        match staged_file(dir, Path::new("onnx"), live).and_then(fs::read_dir) {
            Ok(entries) => Some(entries),
            Err(error)
                if matches!(error.kind(), ErrorKind::NotFound | ErrorKind::NotADirectory) =>
            {
                None
            }
            Err(error) => {
                first_error.get_or_insert_with(|| error.into());
                None
            }
        }
    };
    // A bad index for one format can coexist with a complete export in another.
    let root = fs::read_dir(dir)?.map(|entry| (entry, true));
    let nested = onnx_dir.into_iter().flatten().map(|entry| (entry, false));
    for (entry, at_root) in root.chain(nested) {
        let entry = entry?;
        // External locations are relative to the logical graph path.
        let path = if at_root {
            entry.path()
        } else {
            dir.join("onnx").join(entry.file_name())
        };
        let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        let result = match name {
            _ if !gguf_only && name.ends_with(".onnx") && !entry.file_type()?.is_dir() => {
                standalone_bin &= !at_root;
                if skip_onnx || (live.is_none() && !path.is_file()) {
                    continue;
                }
                onnx::external_data_complete_at(&path, live.map(|live| (dir, live)))
                    .map_err(Into::into)
            }
            _ if !at_root => continue,
            _ if !gguf_only
                && name
                    .strip_suffix(".index.json")
                    .is_some_and(|base| SHARDED_WEIGHT_NAMES.contains(&base)) =>
            {
                stream_index_check(dir, name, false, live).map(|ready| ready == Some(true))
            }
            _ if name.ends_with(".gguf") => {
                gguf_weights_complete(dir, name, live).map_err(Into::into)
            }
            _ if !gguf_only => numbered_weights_complete(dir, name, live, false),
            _ => continue,
        };
        match result {
            Ok(true) => return Ok(true),
            Ok(false) => {}
            Err(error) => {
                first_error.get_or_insert(error);
            }
        }
    }
    if standalone_bin {
        return Ok(true);
    }
    first_error.map_or(Ok(false), Err)
}

fn numbered_weights_complete(
    dir: &Path,
    name: &str,
    live: Option<&Path>,
    preserve_group: bool,
) -> anyhow::Result<bool> {
    let Some((prefix, suffix)) = name.split_once("-00001-of-") else {
        return Ok(false);
    };
    let Some((count, extension)) = suffix.split_once('.') else {
        return Ok(false);
    };
    if count.len() != 5
        || !count.bytes().all(|byte| byte.is_ascii_digit())
        || !SHARDED_WEIGHT_NAMES
            .iter()
            .any(|base| base.rsplit_once('.') == Some((prefix, extension)))
    {
        return Ok(false);
    }

    // The canonical index can name shards with a different prefix (e.g. consolidated).
    for base in SHARDED_WEIGHT_NAMES {
        if !preserve_group
            && base
                .rsplit_once('.')
                .is_some_and(|(_, ext)| ext == extension)
        {
            let index = staged_file(dir, Path::new(&format!("{base}.index.json")), live)?;
            match fs::metadata(index) {
                Ok(metadata) if metadata.is_file() => return Ok(false),
                Ok(_) => {}
                Err(error) if error.kind() == ErrorKind::NotFound => {}
                Err(error) => return Err(error.into()),
            }
        }
    }
    let total: u32 = count.parse()?;
    let mut has_tensors = extension != "safetensors";
    for part in 1..=total {
        let name = format!("{prefix}-{part:05}-of-{count}.{extension}");
        let shard = staged_file(dir, Path::new(&name), live)?;
        let complete = if extension == "safetensors" {
            if let Some((metadata, actual)) = safetensors_metadata(&shard)? {
                has_tensors |= metadata.data_len() != 0 || !metadata.tensors().is_empty();
                metadata.data_len() as u64 == actual
            } else if preserve_group
                && shard.is_file()
                && unsupported_safetensors_shards(&[shard], false, None)?
            {
                // Preserve opaque dtypes without admitting them as a new stream hit.
                has_tensors = true;
                true
            } else {
                false
            }
        } else {
            readable_file_len(&shard)?.is_some_and(|len| len != 0)
        };
        if !complete {
            return Ok(false);
        }
    }
    Ok(total > 0 && has_tensors)
}

// A referenced file can also be an independent export. Keep ambiguous legacy checkpoints.
fn shared_sidecar_may_be_checkpoint(path: &Path) -> std::io::Result<bool> {
    let metadata = match fs::metadata(path) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(false),
        Err(error) => return Err(error),
    };
    if !metadata.is_file()
        || (crate::model_card::is_weight_file(path)
            && path.extension().is_none_or(|extension| extension != "bin"))
        || (path.file_name() == Some("model.bin".as_ref()) && metadata.len() != 0)
    {
        return Ok(true);
    }
    let mut prefix = [0; 4];
    let Some((mut file, _)) = readable_file(path)? else {
        return Ok(false);
    };
    match file.read_exact(&mut prefix) {
        Ok(()) => {}
        Err(error) if error.kind() == ErrorKind::UnexpectedEof => {}
        Err(error) => return Err(error),
    }
    // ZIP and binary or legacy-text pickle may be independently loadable checkpoints.
    Ok(prefix.starts_with(b"PK") || matches!(prefix[0], 0x80 | b'L'))
}

fn offline_stream_snapshot_ready(dir: &Path, ignore_weights: bool) -> anyhow::Result<bool> {
    let ready = stream_model_ready(dir, ignore_weights)?;
    Ok(ready || (!ignore_weights && stream_weights_present(dir, false)?))
}

fn metadata_checkout_missing_or_empty(dir: &Path) -> bool {
    match fs::read_dir(dir) {
        Ok(mut entries) => entries.next().is_none(),
        Err(error) => error.kind() == ErrorKind::NotFound,
    }
}

fn shared_offline_snapshot_ready(dir: &Path, check_safetensors: bool) -> anyhow::Result<bool> {
    // Unfiltered full requests apply this same check before returning to the caller.
    Ok(shared_offline_weights_ready(dir)? != Some(false)
        && (!check_safetensors || hf_safetensors_ready(dir)?))
}

fn unsupported_safetensors_shards(
    paths: &[PathBuf],
    mut unsupported: bool,
    assignments: Option<&std::collections::HashMap<PathBuf, Vec<&str>>>,
) -> anyhow::Result<bool> {
    let mut all_empty = !unsupported;
    for path in paths {
        match fs::metadata(path) {
            Ok(metadata) if !metadata.is_file() && !metadata.is_dir() => return Ok(false),
            Ok(metadata) if !metadata.is_file() => {
                all_empty = false;
                unsupported = true;
                continue;
            }
            Ok(metadata) if metadata.len() < 8 => return Ok(false),
            Ok(_) => {}
            Err(error)
                if matches!(error.kind(), ErrorKind::NotFound | ErrorKind::NotADirectory) =>
            {
                return Ok(false);
            }
            Err(error) => return Err(error.into()),
        }
        let Some((mut file, metadata)) = readable_file(path)? else {
            return Ok(false);
        };
        let length = metadata.len();
        if length < 8 {
            return Ok(false);
        }
        let mut prefix = [0; 8];
        match file.read_exact(&mut prefix) {
            Ok(()) => {}
            Err(error) if error.kind() == ErrorKind::UnexpectedEof => return Ok(false),
            Err(error) => return Err(error.into()),
        }
        if u64::from_le_bytes(prefix) > length - 8 {
            return Ok(false);
        }
        match safetensors_metadata(path) {
            Ok(Some((metadata, actual)))
                if metadata.data_len() as u64 != actual
                    || assignments
                        .and_then(|assignments| assignments.get(path))
                        .is_some_and(|names| {
                            names.iter().any(|name| metadata.info(name).is_none())
                        }) =>
            {
                return Ok(false);
            }
            Ok(None) => {
                let header_len = u64::from_le_bytes(prefix);
                if header_len <= 100_000_000 {
                    let mut header = prefix.to_vec();
                    header.resize(8 + header_len as usize, 0);
                    match file.read_exact(&mut header[8..]) {
                        Ok(()) => {}
                        Err(error) if error.kind() == ErrorKind::UnexpectedEof => {
                            return Ok(false);
                        }
                        Err(error) => return Err(error.into()),
                    }
                    // The library's final buffer-size sum is unchecked for valid headers.
                    let metadata =
                        serde_json::from_slice::<safetensors::tensor::Metadata>(&header[8..]);
                    if let Ok(metadata) = metadata {
                        all_empty &= metadata.data_len() == 0 && metadata.tensors().is_empty();
                        let actual = file.metadata()?.len().checked_sub(8 + header_len);
                        if actual != Some(metadata.data_len() as u64)
                            || assignments
                                .and_then(|assignments| assignments.get(path))
                                .is_some_and(|names| {
                                    names.iter().any(|name| metadata.info(name).is_none())
                                })
                        {
                            return Ok(false);
                        }
                    } else {
                        all_empty = false;
                        // Skip unknown values without applying the typed reader's depth limit.
                        if serde_json::from_slice::<serde::de::IgnoredAny>(&header[8..]).is_err()
                            || invalid_safetensors_layout(&header)
                        {
                            return Ok(false);
                        }
                    }
                } else {
                    return Ok(false);
                }
                unsupported = true;
            }
            Ok(Some((metadata, _))) => {
                all_empty &= metadata.data_len() == 0 && metadata.tensors().is_empty();
            }
            Err(error) if error.kind() == ErrorKind::UnexpectedEof => return Ok(false),
            Err(error) => return Err(error.into()),
        }
    }
    Ok(unsupported && !all_empty)
}

// Shared SDK caches can contain exports whose layout the stream validator does not support.
fn shared_offline_weights_ready(dir: &Path) -> anyhow::Result<Option<bool>> {
    let mut strict = stream_weights_present(dir, false);
    if strict.as_ref().is_err_and(permission_denied) {
        // The shared scan below handles ONNX errors per graph. Keep other failures.
        strict = scan_weights(dir, false, true, None, true);
    }
    if matches!(strict, Ok(true)) {
        return Ok(Some(true));
    }
    let entries = match fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(error) if error.kind() == ErrorKind::PermissionDenied => return Ok(None),
        Err(error) if matches!(error.kind(), ErrorKind::NotFound | ErrorKind::NotADirectory) => {
            return Ok(Some(false));
        }
        Err(error) => return Err(error.into()),
    };
    let mut files = std::collections::HashSet::new();
    for entry in entries {
        let entry = entry?;
        let path = entry.path();
        let file_type = entry.file_type()?;
        if file_type.is_symlink() && matches!(path.try_exists(), Ok(false)) {
            continue;
        }
        if file_type.is_dir() {
            if entry.file_name() != "onnx" {
                return Ok(None);
            }
            let children = match fs::read_dir(&path) {
                Ok(children) => children,
                Err(error) if error.kind() == ErrorKind::PermissionDenied => return Ok(None),
                Err(error) => return Err(error.into()),
            };
            for child in children {
                let child = child?;
                let file_type = child.file_type()?;
                if file_type.is_symlink() && matches!(child.path().try_exists(), Ok(false)) {
                    continue;
                }
                if file_type.is_dir() {
                    return Ok(None);
                }
                files.insert(child.path());
            }
        } else {
            files.insert(path);
        }
    }
    // A PEFT adapter needs its base model before it is a full checkpoint.
    if files.remove(&dir.join("adapter_config.json")) {
        files.remove(&dir.join("adapter_model.safetensors"));
        files.remove(&dir.join("adapter_model.bin"));
        files.remove(&dir.join("model.lora_weights.npy"));
        files.remove(&dir.join(".dynamo_lora_complete"));
    }
    files.retain(|path| {
        !path
            .metadata()
            .is_ok_and(|meta| !meta.is_file() && !meta.is_dir())
    });
    files.retain(|path| {
        !(path.extension().is_some_and(|ext| ext == "gguf")
            && match gguf_metadata(path, /* allow_short_prefix */ true) {
                Ok(Some((reader, actual))) => {
                    let layout = reader.summary();
                    layout
                        .tensor_data_offset
                        .checked_add(layout.tensor_data_span)
                        .is_none_or(|end| end > actual)
                        || matches!(
                            reader
                                .metadata()
                                .get("general.type")
                                .and_then(|kind| kind.as_str()),
                            Some("adapter" | "imatrix")
                        )
                        || (reader.tensor_infos().is_empty()
                            && gguf_is_model(&reader)
                            && gguf_allows_standalone(&reader)
                            && path.file_stem().and_then(|stem| stem.to_str()).is_some_and(
                                |stem| {
                                    gguf_split_name(stem).is_none_or(|(_, part, count)| {
                                        part == "00001" && count == "00001"
                                    })
                                },
                            ))
                }
                Err(error) => error.kind() == ErrorKind::UnexpectedEof,
                Ok(None) => false,
            })
    });
    // Training state cannot make an otherwise incomplete checkout usable.
    files.retain(|path| {
        path.file_name()
            .is_none_or(|name| name != "optimizer.bin" && name != "training_args.bin")
    });
    let onnx_files: Vec<_> = files
        .iter()
        .filter(|path| path.extension().is_some_and(|ext| ext == "onnx"))
        .cloned()
        .collect();
    let mut error = strict.err().filter(|error| {
        error.downcast_ref::<std::io::Error>().is_none_or(|error| {
            !matches!(
                error.kind(),
                ErrorKind::UnexpectedEof | ErrorKind::NotADirectory
            )
        })
    });
    let mut sidecars = std::collections::HashSet::new();
    let mut incomplete_sidecars = std::collections::HashSet::new();
    let mut has_bounds_error = false;
    for path in onnx_files {
        let mut refs = std::collections::HashSet::new();
        let result = onnx::shared_external_data_complete(&path, &mut refs, &mut has_bounds_error);
        if !matches!(result, Ok(None)) {
            files.remove(&path);
        }
        match result {
            Ok(Some(true)) => return Ok(Some(true)),
            Err(failure) if failure.kind() != ErrorKind::NotADirectory => {
                if failure.kind() == ErrorKind::PermissionDenied
                    && let Some(paths) = onnx::incomplete_sidecars(&path)
                {
                    // Discard provisional locations from the interrupted scan.
                    incomplete_sidecars.extend(paths);
                    continue;
                }
                error.get_or_insert_with(|| failure.into());
            }
            _ => {}
        }
        sidecars.extend(refs);
    }
    for path in sidecars.union(&incomplete_sidecars) {
        // A malformed model may stop before references to independent exports are visible.
        if has_bounds_error || !files.contains(path) {
            continue;
        }
        match shared_sidecar_may_be_checkpoint(path) {
            Ok(true) => continue,
            Ok(false) => {}
            Err(failure)
                if failure.kind() == ErrorKind::PermissionDenied
                    && incomplete_sidecars.contains(path) => {}
            Err(failure) => {
                error.get_or_insert_with(|| failure.into());
            }
        }
        files.remove(path);
    }

    // Only observed EOF rules out an opaque export; virtual files may report zero size.
    files.retain(|path| {
        (path.parent() == Some(dir)
            && matches!(
                path.file_name().and_then(|name| name.to_str()),
                Some("model.safetensors.index.json" | "consolidated.safetensors.index.json")
            ))
            || !fs::metadata(path).is_ok_and(|metadata| metadata.is_file() && metadata.len() == 0)
            || !readable_file(path)
                .and_then(|opened| opened.map(|(mut file, _)| file.read(&mut [0])).transpose())
                .is_ok_and(|read| read == Some(0))
    });

    let mut has_index = false;
    for name in [
        "model.safetensors.index.json",
        "consolidated.safetensors.index.json",
    ] {
        let path = dir.join(name);
        match fs::metadata(&path) {
            Ok(metadata) if !metadata.is_file() => continue,
            Err(failure) if failure.kind() == ErrorKind::NotFound => {
                files.remove(&path);
                continue;
            }
            Err(failure) => {
                error.get_or_insert_with(|| failure.into());
                files.remove(&path);
                continue;
            }
            Ok(_) => {}
        }
        let mut reader = match readable_file(&path) {
            Ok(Some((file, _))) => BufReader::new(file),
            Ok(None) => {
                files.remove(&path);
                continue;
            }
            Err(failure) if failure.kind() == ErrorKind::NotFound => {
                files.remove(&path);
                continue;
            }
            Err(failure) => {
                error.get_or_insert_with(|| failure.into());
                files.remove(&path);
                continue;
            }
        };
        has_index = true;
        let mut index = serde_json::from_reader::<_, serde_json::Value>(&mut reader);
        // Value also reports depth and number limits as syntax errors.
        if index.as_ref().is_err_and(serde_json::Error::is_syntax) {
            match reader
                .rewind()
                .map_err(serde_json::Error::io)
                .and_then(|()| serde_json::from_reader::<_, serde::de::IgnoredAny>(reader))
            {
                Ok(_) => continue,
                Err(failure) => index = Err(failure),
            }
        }
        let index = match index {
            Ok(index) => index,
            Err(failure)
                if (failure.is_eof() || failure.is_syntax())
                    && !files
                        .iter()
                        .any(|path| crate::model_card::is_weight_file(path)) =>
            {
                files.remove(&path);
                continue;
            }
            Err(failure) if failure.is_io() => {
                error.get_or_insert_with(|| failure.into());
                files.remove(&path);
                continue;
            }
            Err(_) => continue,
        };
        let Some(shards) = index["weight_map"].as_object() else {
            files.remove(&path);
            continue;
        };
        let mut paths = Vec::new();
        let mut assignments = std::collections::HashMap::<_, Vec<_>>::new();
        let mut unsupported = false;
        for (tensor, shard) in shards {
            let path = shard.as_str().map(Path::new).filter(|path| {
                path.extension().is_some_and(|ext| ext == "safetensors")
                    && path.components().all(|part| {
                        matches!(
                            part,
                            std::path::Component::Normal(_) | std::path::Component::CurDir
                        )
                    })
            });
            let Some(path) = path else {
                unsupported |= shard.is_string();
                continue;
            };
            let path = dir.join(path);
            assignments
                .entry(path.clone())
                .or_insert_with(|| {
                    paths.push(path);
                    Vec::new()
                })
                .push(tensor.as_str());
        }
        for path in &paths {
            files.remove(path);
        }
        files.remove(&path);
        match unsupported_safetensors_shards(&paths, unsupported, Some(&assignments)) {
            Ok(true) => {
                files.insert(path);
            }
            Ok(false) => {}
            Err(failure) => {
                error.get_or_insert(failure);
            }
        }
    }
    let mut numbered = std::collections::HashMap::<_, Vec<PathBuf>>::new();
    for path in files.clone() {
        if path.parent() != Some(dir) {
            continue;
        }
        let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
            continue;
        };
        if matches!(name, "model.safetensors" | "consolidated.safetensors") {
            match unsupported_safetensors_shards(std::slice::from_ref(&path), false, None) {
                Ok(true) => continue,
                Ok(false) => {}
                Err(failure) => {
                    error.get_or_insert(failure);
                }
            }
            files.remove(&path);
            continue;
        }
        let Some((head, total)) = name
            .strip_suffix(".safetensors")
            .and_then(|name| name.rsplit_once("-of-"))
        else {
            continue;
        };
        let Some((prefix, part)) = head.rsplit_once('-') else {
            continue;
        };
        if !matches!(prefix, "model" | "consolidated")
            || part.len() != 5
            || total.len() != 5
            || !part
                .bytes()
                .chain(total.bytes())
                .all(|byte| byte.is_ascii_digit())
            || part.parse::<u32>()? == 0
            || part.parse::<u32>()? > total.parse::<u32>()?
        {
            continue;
        }
        numbered
            .entry((prefix.to_owned(), total.parse::<u32>()?))
            .or_default()
            .push(path.clone());
        files.remove(&path);
    }
    if !has_index {
        for ((_, total), paths) in numbered {
            if paths.len() != total as usize {
                continue;
            }
            match unsupported_safetensors_shards(&paths, false, None) {
                Ok(true) => {
                    files.extend(paths);
                }
                Ok(false) => {}
                Err(failure) => {
                    error.get_or_insert(failure);
                }
            }
        }
    }
    files.retain(|path| {
        !(matches!(
            path.file_name().and_then(|name| name.to_str()),
            Some(
                "config.json"
                    | "preprocessor_config.json"
                    | "processor_config.json"
                    | "video_preprocessor_config.json"
                    | "tokenizer.json"
                    | "tokenizer_config.json"
                    | "generation_config.json"
                    | "special_tokens_map.json"
                    | "chat_template.jinja"
                    | "chat_template.json"
                    | "README.md"
                    | "LICENSE"
                    | ".gitattributes"
                    | "params.json"
                    | "tekken.json"
                    | "merges.txt"
                    | "vocab.json"
                    | "vocab.txt"
                    | "added_tokens.json"
                    | "tokenizer.model"
                    | "spiece.model"
                    | "spm.model"
                    | "sentencepiece.bpe.model"
                    | "tiktoken.model"
            )
        ) || (path.file_name() == Some("LICENSE.txt".as_ref()) && path.is_file()))
            && mistral_sentencepiece_version(path).is_none()
            && path.extension().is_none_or(|ext| ext != "tiktoken")
    });
    if !files.is_empty() {
        return Ok(None);
    }
    error.map_or(Ok(Some(false)), Err)
}

fn same_sidecar(cached: &Path, streamed: &Path) -> std::io::Result<bool> {
    let Some((cached, cached_metadata)) = readable_file(cached)? else {
        return Ok(false);
    };
    let Some((streamed, streamed_metadata)) = readable_file(streamed)? else {
        return Ok(false);
    };
    if cached_metadata.len() != streamed_metadata.len() {
        return Ok(false);
    }
    #[cfg(unix)]
    if same_inode(&cached_metadata, &streamed_metadata) {
        return Ok(true);
    }
    let digest =
        |file| Ok::<_, std::io::Error>(blake3::Hasher::new().update_reader(file)?.finalize());
    Ok(digest(cached)? == digest(streamed)?)
}

#[cfg(unix)]
fn same_inode(left: &fs::Metadata, right: &fs::Metadata) -> bool {
    use std::os::unix::fs::MetadataExt as _;
    left.dev() == right.dev() && left.ino() == right.ino()
}

// Only a verified ONNX reference can override the standalone rejection.
fn onnx_uses_canonical_safetensors(dir: &Path) -> bool {
    onnx_references_canonical_safetensors(dir, false, None)
}

fn onnx_references_canonical_safetensors(
    dir: &Path,
    allow_unsupported: bool,
    live: Option<&Path>,
) -> bool {
    let exchange = live.map(|live| (dir, live));
    let resolve = |path| resolve_staged(path, exchange)?.canonicalize();
    let canonical = dir.join("model.safetensors");
    let resolved = dir
        .canonicalize()
        .ok()
        .zip(resolve(canonical.clone()).ok())
        .filter(|(root, target)| target.starts_with(root));
    let nested = dir.join("onnx");
    onnx_files(dir, None)
        .chain(onnx_files(&nested, exchange))
        .flat_map(|path| onnx_sidecars_with_unsupported(&path, allow_unsupported, exchange))
        .any(|path| {
            path == canonical
                || resolved.as_ref().is_some_and(|(root, target)| {
                    let Ok(path) = resolve(path) else {
                        return false;
                    };
                    if !path.starts_with(root) {
                        return false;
                    }
                    if path == *target {
                        return true;
                    }
                    #[cfg(unix)]
                    if let (Ok(left), Ok(right)) = (path.metadata(), target.metadata()) {
                        return same_inode(&left, &right);
                    }
                    false
                })
        })
}

fn onnx_files(dir: &Path, exchange: Option<(&Path, &Path)>) -> impl Iterator<Item = PathBuf> {
    resolve_staged(dir.to_owned(), exchange)
        .and_then(fs::read_dir)
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .map(|entry| dir.join(entry.file_name()))
        .filter(|path| path.extension().is_some_and(|ext| ext == "onnx"))
}

fn onnx_sidecars(path: &Path) -> std::collections::HashSet<PathBuf> {
    onnx_sidecars_with_unsupported(path, false, None)
}

fn onnx_sidecars_with_unsupported(
    path: &Path,
    allow_unsupported: bool,
    exchange: Option<(&Path, &Path)>,
) -> std::collections::HashSet<PathBuf> {
    let mut sidecars = std::collections::HashSet::new();
    let mut bounds_error = false;
    let complete =
        onnx::shared_external_data_complete_at(path, &mut sidecars, &mut bounds_error, exchange);
    if !(matches!(complete, Ok(Some(true)))
        || (allow_unsupported && !bounds_error && matches!(complete, Ok(None))))
    {
        sidecars.clear();
    }
    sidecars
}

fn hf_safetensors_ready(dir: &Path) -> anyhow::Result<bool> {
    Ok(hf_safetensors_check(dir)? != Some(false))
}

// If the canonical check does not establish readiness, the shared probe may need to inspect other layouts.
fn hf_safetensors_check(dir: &Path) -> anyhow::Result<Option<bool>> {
    // Native metadata replacing an empty HF tokenizer must retain the standalone GGUF fallback.
    let allow_gguf = || {
        !matches!(stream_metadata_present(dir), Ok(true))
            || (matches!(
                readable_metadata_file(&dir.join("config.json"), None),
                Ok(true)
            ) && hf_tokenizer_file(dir, false)
                .is_err_and(|error| empty_hf_tokenizer_name(&error).is_some()))
    };
    let complete = safetensors_complete(&dir.join("model.safetensors"), true);
    if complete.is_err() && allow_gguf() && matches!(stream_weights_present(dir, true), Ok(true)) {
        return Ok(None);
    }
    if matches!(&complete, Err(error) if error.kind() == ErrorKind::NotADirectory) {
        return Ok(Some(false));
    }
    match complete? {
        Some(true) => Ok(Some(true)),
        Some(false) => {
            let fallback = (allow_gguf() && stream_weights_present(dir, true)?)
                || onnx_uses_canonical_safetensors(dir);
            Ok((!fallback).then_some(false))
        }
        None if dir.join("model.safetensors.index.json").is_file() => {
            stream_weights_present(dir, false).map(Some)
        }
        None => Ok(None),
    }
}

// Omit an unusable standalone checkpoint only after validating its replacement index.
// An I/O failure inspecting the standalone checkpoint leaves it untouched.
fn is_corrupt_safetensors(dir: &Path, live: Option<&Path>) -> bool {
    let file = staged_file(dir, Path::new("model.safetensors"), live);
    matches!(
        file.and_then(|p| safetensors_complete(&p, true)),
        Ok(Some(false))
    ) && !onnx_references_canonical_safetensors(dir, false, live)
}

fn discard_corrupt_safetensors(
    dir: &Path,
    park: Option<&Path>,
    live: Option<&Path>,
) -> anyhow::Result<()> {
    let index = "model.safetensors.index.json";
    if staged_file(dir, Path::new(index), live).is_ok_and(|p| p.is_file())
        && is_corrupt_safetensors(dir, live)
        && stream_index_check(dir, index, false, live)? == Some(true)
    {
        let checkpoint = dir.join("model.safetensors");
        match park {
            Some(path) => fs::rename(checkpoint, path)?,
            None => fs::remove_file(checkpoint)?,
        }
    }
    Ok(())
}

fn safetensors_incomplete(path: &Path) -> std::io::Result<bool> {
    let Some((mut file, metadata)) = readable_file(path)? else {
        return Ok(false);
    };
    if metadata.len() < 8 {
        return Ok(true);
    }
    let mut prefix = [0; 8];
    file.read_exact(&mut prefix)?;
    let header_len = u64::from_le_bytes(prefix);
    if header_len > metadata.len() - 8 || header_len > 100_000_000 {
        return Ok(true);
    }
    let mut header = prefix.to_vec();
    header.resize(8 + header_len as usize, 0);
    file.read_exact(&mut header[8..])?;
    Ok(
        serde_json::from_slice::<safetensors::tensor::Metadata>(&header[8..]).map_or_else(
            |error| error.is_eof() || invalid_safetensors_layout(&header),
            |parsed| {
                parsed.data_len() as u64 != metadata.len() - 8 - header_len
                    || parsed.tensors().is_empty()
            },
        ),
    )
}

fn invalid_safetensors_layout(header: &[u8]) -> bool {
    use safetensors::tensor::SafeTensorError::{
        InvalidOffset, MisalignedSlice, TensorInvalidInfo, ValidationOverflow,
    };
    !header[8..].trim_ascii_start().starts_with(b"{")
        || matches!(
            safetensors::SafeTensors::read_metadata(header),
            Err(TensorInvalidInfo | InvalidOffset(_) | ValidationOverflow | MisalignedSlice)
        )
}

// Validate the safetensors header and payload length without reading the tensors.
fn safetensors_complete(path: &Path, require_tensors: bool) -> std::io::Result<Option<bool>> {
    match fs::metadata(path) {
        Ok(meta) if !meta.is_file() => return Ok(None),
        Ok(meta) if meta.len() < 8 => return Ok(Some(false)),
        Ok(_) => {}
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error),
    }
    Ok(Some(safetensors_metadata(path)?.is_some_and(
        |(metadata, actual)| {
            metadata.data_len() as u64 == actual
                && (!require_tensors || metadata.data_len() != 0 || !metadata.tensors().is_empty())
        },
    )))
}

fn safetensors_metadata(
    path: &Path,
) -> std::io::Result<Option<(safetensors::tensor::Metadata, u64)>> {
    match fs::metadata(path) {
        Ok(meta) if !meta.is_file() || meta.len() < 8 => return Ok(None),
        Ok(_) => {}
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error),
    }
    let Some((mut file, _)) = readable_file(path)? else {
        return Ok(None);
    };
    let mut prefix = [0; 8];
    file.read_exact(&mut prefix)?;
    let header_len = u64::from_le_bytes(prefix);
    // The safetensors format limits the JSON header to 100 MB.
    if header_len > 100_000_000 {
        return Ok(None);
    }
    let Some(data_len) = file.metadata()?.len().checked_sub(8 + header_len) else {
        return Ok(None);
    };
    let mut header = vec![0; header_len as usize];
    file.read_exact(&mut header)?;
    Ok(
        serde_json::from_slice::<safetensors::tensor::Metadata>(&header)
            .ok()
            .map(|metadata| (metadata, data_len)),
    )
}

// Absolute links into the live checkout will follow the exchanged directory.
pub(crate) fn staged_file(
    dir: &Path,
    path: &Path,
    live: Option<&Path>,
) -> std::io::Result<PathBuf> {
    resolve_staged(dir.join(path), live.map(|live| (dir, live)))
}

fn resolve_staged(mut file: PathBuf, exchange: Option<(&Path, &Path)>) -> std::io::Result<PathBuf> {
    let Some((dir, live)) = exchange else {
        return Ok(file);
    };
    let mut hops = 0;
    // Resolve the outermost link first, including directory aliases in a retained path.
    while let Some(link) = file
        .ancestors()
        .take_while(|p| *p != dir)
        .filter(|p| p.ends_with("..") || p.is_symlink())
        .last()
    {
        let mut next = if link.ends_with("..") {
            // Fold only after preceding links resolve. A missing or inaccessible parent must fail.
            fs::metadata(link)?;
            let mut parent = link.to_owned();
            parent.pop();
            parent.pop();
            parent
        } else {
            if hops == 40 {
                return Err(std::io::Error::new(
                    ErrorKind::InvalidData,
                    "Too many snapshot links",
                ));
            }
            hops += 1;
            link.with_file_name(fs::read_link(link)?)
        };
        next.extend(
            file.strip_prefix(link)
                .map_err(std::io::Error::other)?
                .components(),
        );
        // A retained link may name the physical checkout behind a cache alias.
        file = if let Ok(relative) = next.strip_prefix(std::path::absolute(live)?) {
            dir.join(relative)
        } else if !next.starts_with(dir)
            && let Ok(relative) = next.strip_prefix(live.canonicalize()?)
        {
            dir.join(relative)
        } else {
            next
        };
    }
    Ok(file)
}

fn stream_index_complete(dir: &Path, name: &str) -> anyhow::Result<bool> {
    Ok(stream_index_check(dir, name, false, None)? == Some(true))
}

fn stream_index_check(
    dir: &Path,
    name: &str,
    allow_unsupported: bool,
    live: Option<&Path>,
) -> anyhow::Result<Option<bool>> {
    let file = match readable_file(&staged_file(dir, Path::new(name), live)?) {
        Ok(Some((file, _))) => file,
        Ok(None) => return Ok(Some(false)),
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(Some(false)),
        Err(error) => return Err(error.into()),
    };
    let index = match serde_json::from_reader::<_, serde_json::Value>(BufReader::new(file)) {
        Ok(index) => index,
        Err(error) if error.is_io() => return Err(error.into()),
        Err(_) => return Ok(Some(false)),
    };
    let Some(shards) = index["weight_map"].as_object() else {
        return Ok(Some(false));
    };
    let extension = name
        .strip_suffix(".index.json")
        .and_then(|file| Path::new(file).extension())
        .context("Missing weight format in index filename")?;
    let mut checked = std::collections::HashMap::new();
    let mut unsupported = false;
    for (tensor, shard) in shards {
        let Some(shard) = shard.as_str() else {
            return Ok(Some(false));
        };
        let path = Path::new(shard);
        let same_format = path.extension() == Some(extension)
            || (matches!(extension.to_str(), Some("bin" | "pt" | "pth"))
                && matches!(
                    path.extension().and_then(|ext| ext.to_str()),
                    Some("bin" | "pt" | "pth")
                ));
        if !same_format
            || !path.components().all(|c| {
                matches!(
                    c,
                    std::path::Component::CurDir | std::path::Component::Normal(_)
                )
            })
        {
            if allow_unsupported {
                unsupported = true;
                continue;
            }
            return Ok(Some(false));
        }
        let metadata = match checked.entry(path) {
            std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
            std::collections::hash_map::Entry::Vacant(entry) => {
                let file = staged_file(dir, path, live)?;
                let metadata = if extension == "safetensors" {
                    match safetensors_metadata(&file)? {
                        Some((metadata, actual)) => {
                            if metadata.data_len() as u64 != actual {
                                return Ok(Some(false));
                            }
                            Some(metadata)
                        }
                        None => {
                            if !allow_unsupported
                                || !unsupported_safetensors_shards(
                                    std::slice::from_ref(&file),
                                    false,
                                    None,
                                )?
                            {
                                return Ok(Some(false));
                            }
                            unsupported = true;
                            None
                        }
                    }
                } else {
                    if readable_file_len(&file)?.is_none_or(|len| len == 0) {
                        return Ok(Some(false));
                    }
                    None
                };
                entry.insert(metadata)
            }
        };
        if metadata
            .as_ref()
            .is_some_and(|metadata| metadata.info(tensor).is_none())
        {
            return Ok(Some(false));
        }
    }
    Ok((!unsupported).then_some(!checked.is_empty()))
}

fn gguf_split_name(stem: &str) -> Option<(&str, &str, &str)> {
    let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    let (head, count) = stem.rsplit_once("-of-")?;
    let (base, part) = head.rsplit_once('-')?;
    (digits(part) && digits(count)).then_some((base, part, count))
}

fn gguf_weights_complete(dir: &Path, name: &str, live: Option<&Path>) -> std::io::Result<bool> {
    let Some(stem) = name.strip_suffix(".gguf") else {
        return Ok(false);
    };
    let split = gguf_split_name(stem);
    let base = split.map_or(stem, |(base, _, _)| base);
    if base.is_empty()
        || matches!(base.split('-').next(), Some("mmproj" | "mtp"))
        || base
            .rsplit('-')
            .next()
            .is_some_and(|suffix| suffix.eq_ignore_ascii_case("lora"))
    {
        return Ok(false);
    }
    if let Some((_, part, count)) = split {
        if part != "00001" || count.len() != 5 {
            return Ok(false);
        }
        let Ok(parts) = count.parse::<u16>() else {
            return Ok(false);
        };
        if parts != 1 {
            return Ok(split_gguf_check(dir, base, parts, live)? == Some(true));
        }
    }
    let path = staged_file(dir, Path::new(name), live)?;
    let Some(reader) = open_model_gguf(&path)? else {
        return Ok(false);
    };
    Ok(!reader.tensor_infos().is_empty() && gguf_allows_standalone(&reader))
}

fn gguf_allows_standalone(reader: &GGUFStreamReader<impl Read>) -> bool {
    reader
        .metadata()
        .get("split.count")
        .is_none_or(|count| matches!(count.as_u64(), Some(0 | 1)))
}

// None leaves opaque formats eligible for the existing inventory checks.
fn split_gguf_check(
    dir: &Path,
    base: &str,
    parts: u16,
    live: Option<&Path>,
) -> std::io::Result<Option<bool>> {
    use gguf_rs_lib::format::metadata::MetadataValue::{I32, U16};
    let mut unsupported = false;
    let mut expected_tensors = 0;
    let mut names = std::collections::HashSet::new();
    for index in 0..parts {
        let name = format!("{base}-{:05}-of-{parts:05}.gguf", index + 1);
        let path = staged_file(dir, Path::new(&name), live)?;
        let parsed = match gguf_metadata(&path, /* allow_short_prefix */ false) {
            Err(error) if error.kind() == ErrorKind::UnexpectedEof => return Ok(Some(false)),
            parsed => parsed?,
        };
        let Some((reader, len)) = parsed else {
            if live.is_none() {
                return Ok(None);
            }
            if !path.try_exists()? {
                return Ok(Some(false));
            }
            // During a merge, an opaque part must not hide a later incomplete part.
            unsupported = true;
            continue;
        };
        if !gguf_is_model(&reader) || !gguf_payload_fits(&reader, len) {
            return Ok(Some(false));
        }
        let metadata = reader.metadata();
        let Some(I32(total)) = metadata.get("split.tensors.count") else {
            return Ok(Some(false));
        };
        if expected_tensors == 0 {
            expected_tensors = *total;
        }
        if *total <= 0
            || *total != expected_tensors
            || metadata.get("split.no") != Some(&U16(index))
            || metadata.get("split.count") != Some(&U16(parts))
        {
            return Ok(Some(false));
        }
        if reader
            .tensor_infos()
            .iter()
            .any(|tensor| !names.insert(tensor.name().to_owned()))
        {
            return Ok(Some(false));
        }
    }
    if usize::try_from(expected_tensors).is_ok_and(|total| names.len() > total) {
        return Ok(Some(false));
    }
    if unsupported {
        return Ok(None);
    }
    Ok(Some(
        expected_tensors > 0 && usize::try_from(expected_tensors).ok() == Some(names.len()),
    ))
}

fn gguf_is_model(reader: &GGUFStreamReader<impl Read>) -> bool {
    reader
        .metadata()
        .get("general.type")
        .is_none_or(|kind| kind.as_str() == Some("model"))
}

fn open_model_gguf(path: &Path) -> std::io::Result<Option<GGUFStreamReader<impl Read>>> {
    Ok(open_gguf(path)?.filter(gguf_is_model))
}

fn open_gguf(path: &Path) -> std::io::Result<Option<GGUFStreamReader<impl Read>>> {
    let parsed = match gguf_metadata(path, /* allow_short_prefix */ false) {
        Err(error) if error.kind() == ErrorKind::UnexpectedEof => return Ok(None),
        parsed => parsed?,
    };
    let Some((reader, len)) = parsed else {
        return Ok(None);
    };
    Ok(gguf_payload_fits(&reader, len).then_some(reader))
}

fn gguf_payload_fits(reader: &GGUFStreamReader<impl Read>, len: u64) -> bool {
    let layout = reader.summary();
    layout
        .tensor_data_offset
        .checked_add(layout.tensor_data_span)
        .is_some_and(|end| end <= len)
}

fn gguf_metadata(
    path: &Path,
    allow_short_prefix: bool,
) -> std::io::Result<Option<(GGUFStreamReader<impl Read>, u64)>> {
    let Some((file, metadata)) = readable_file(path)? else {
        return Ok(None);
    };
    let len = metadata.len();
    let mut input = BufReader::new(file);
    let mut prefix = [0; 8];
    if let Err(error) = input.read_exact(&mut prefix) {
        if allow_short_prefix && error.kind() == ErrorKind::UnexpectedEof {
            // The opaque inventory keeps files without an identifiable GGUF version.
            return Ok(None);
        }
        return Err(error);
    }
    // GGUF v3 added big-endian support. The little-endian v2 body is identical.
    if prefix == *b"GGUF\x02\0\0\0" {
        prefix[4] = 3;
    }
    let reader = match GGUFStreamReader::new(std::io::Cursor::new(prefix).chain(input)) {
        Ok(reader) => reader,
        Err(GGUFError::Io(error))
            if error.kind() != ErrorKind::UnexpectedEof || prefix == *b"GGUF\x03\0\0\0" =>
        {
            return Err(error);
        }
        Err(_) => return Ok(None),
    };
    Ok(Some((reader, len)))
}

fn ensure_cache_directory(path: &Path) -> anyhow::Result<()> {
    match fs::create_dir(path) {
        Ok(()) => Ok(()),
        Err(error)
            if error.kind() == ErrorKind::AlreadyExists && path.symlink_metadata()?.is_dir() =>
        {
            Ok(())
        }
        Err(error) => Err(error)
            .with_context(|| format!("Failed to create cache directory {}", path.display())),
    }
}

// A reader without write access to the lock can reuse a complete snapshot but cannot download into it.
fn cached_snapshot_after_lock_error(
    repo: &Path,
    ignore_weights: bool,
    filter: Option<&SnapshotFilter>,
    error: anyhow::Error,
) -> anyhow::Result<PathBuf> {
    match error
        .downcast_ref::<std::io::Error>()
        .map(std::io::Error::kind)
    {
        Some(ErrorKind::PermissionDenied | ErrorKind::ReadOnlyFilesystem) => {
            matching_stream_snapshot(repo, ignore_weights, filter)
                .ok()
                .flatten()
                .ok_or(error)
        }
        _ => Err(error),
    }
}

fn hf_blob_target(path: &Path, blobs: &Path) -> anyhow::Result<PathBuf> {
    let target = path.canonicalize()?;
    anyhow::ensure!(
        target.starts_with(blobs) && target.is_file(),
        "Unexpected Hugging Face blob link {}",
        path.display()
    );
    Ok(target)
}

// Hub snapshots may point back to blobs in the private download cache.
fn materialize_hf_blobs(dir: &Path, blobs: &Path) -> anyhow::Result<()> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        let kind = entry.file_type()?;
        if kind.is_dir() {
            materialize_hf_blobs(&path, blobs)?;
        } else if kind.is_symlink() {
            let target = hf_blob_target(&path, blobs)?;
            fs::remove_file(&path)?;
            if fs::hard_link(&target, &path).is_err() {
                fs::copy(&target, &path)?;
            }
        }
    }
    Ok(())
}

async fn mx_download_direct(
    model_name: &str,
    provider: MxModelProvider,
    cache_dir: PathBuf,
    ignore_weights: bool,
    stream_hf: bool,
    mut filter: Option<std::sync::Arc<SnapshotFilter>>,
    blocked_revision: Option<String>,
) -> anyhow::Result<PathBuf> {
    let offline = mx_envs::hf_offline();
    // An exclusion alone cannot establish that a late snapshot matches the request.
    let can_match_late = filter.is_some();
    if !offline && let Some(revision) = &blocked_revision {
        filter = Some(excluding_revision(filter, revision.clone()));
    }
    let _lock = if provider == MxModelProvider::HuggingFace && !offline {
        tokio::fs::create_dir_all(&cache_dir).await?;
        let repo = hf_hub::Repo::model(model_name.to_owned()).folder_name();
        let lock = match lock_hf_repo(&cache_dir, &repo).await {
            Ok(lock) => lock,
            Err(error) if blocked_revision.is_some() => return Err(error),
            Err(error) => {
                let repo = cache_dir.join(repo);
                return tokio::task::spawn_blocking(move || {
                    cached_snapshot_after_lock_error(
                        &repo,
                        ignore_weights,
                        filter.as_deref(),
                        error,
                    )
                })
                .await?;
            }
        };
        if let Some(matches) = filter {
            // The provider writes refs/main while downloading. Verify a private checkout first.
            let staging = StagingCleanup::new(cache_dir.clone()).await?;
            let download = mx::download_model_revision(
                model_name,
                provider,
                Some(staging.dir()?.path().to_owned()),
                ignore_weights,
                None,
            )
            .await;
            return tokio::task::spawn_blocking(move || {
                let _lock = lock;
                let download_failed = download.is_err();
                let result = (|| {
                    let download = download?;
                    let dir = staging.dir()?;
                    let staged_repo = dir.path().join(&repo);
                    let revision = download
                        .resolved_revision
                        .as_deref()
                        .context("Missing Hugging Face revision")?;
                    anyhow::ensure!(
                        blocked_revision.as_deref() != Some(revision),
                        SnapshotSidecarConflict(revision.to_owned())
                    );
                    let snapshot = revision_snapshot(&staged_repo.join("snapshots"), revision)
                        .filter(|snapshot| *snapshot == download.path)
                        .context("Unexpected downloaded Hugging Face snapshot")?;
                    let blobs = dir.path().canonicalize()?.join(&repo).join("blobs");
                    materialize_hf_blobs(&snapshot, &blobs)?;
                    publish_hf_snapshot(
                        dir,
                        &cache_dir,
                        &repo,
                        &snapshot,
                        Some(revision),
                        ignore_weights,
                        Some(matches.as_ref()),
                    )
                })();
                staging.close();
                // A matching checkout may have appeared while ModelExpress was pending.
                match result {
                    Err(error)
                        if can_match_late
                            && (download_failed || error.is::<SnapshotChecksumMismatch>()) =>
                    {
                        matching_stream_snapshot(
                            &cache_dir.join(&repo),
                            ignore_weights,
                            Some(matches.as_ref()),
                        )
                        .ok()
                        .flatten()
                        .ok_or(error)
                    }
                    result => result,
                }
            })
            .await?;
        }
        Some(lock)
    } else {
        None
    };
    let path = mx::download_model(model_name, provider, Some(cache_dir), ignore_weights).await?;
    let shared_offline = offline
        && !stream_hf
        && !ignore_weights
        && MxModelProvider::resolve_provider_for_model_name(model_name, provider)
            == MxModelProvider::HuggingFace;
    let check_hf_weights =
        shared_offline || (stream_hf && !offline && !ignore_weights && filter.is_none());
    if provider == MxModelProvider::HuggingFace
        && (is_upgrade_snapshot(&path)
            || blocked_revision.as_deref().is_some_and(|revision| {
                path.file_name().and_then(|name| name.to_str()) == Some(revision)
            }))
    {
        return recover_published_snapshot(
            path,
            None,
            ignore_weights,
            filter,
            check_hf_weights,
            blocked_revision,
        )
        .await;
    }
    if shared_offline || (stream_hf && (!ignore_weights || (offline && filter.is_none()))) {
        // Checked metadata requests verify their own artifacts in from_hf_filtered.
        let check_safetensors = filter.is_none();
        let (path, ready) = tokio::task::spawn_blocking(move || {
            let ready = if check_hf_weights {
                shared_offline_snapshot_ready(&path, check_safetensors)
            } else if offline {
                offline_stream_snapshot_ready(&path, ignore_weights)
            } else {
                shared_offline_weights_ready(&path).map(|ready| ready != Some(false))
            };
            (path, ready)
        })
        .await?;
        match ready {
            Ok(true) => return Ok(path),
            Err(error) => {
                return recover_published_snapshot(
                    path,
                    None,
                    ignore_weights,
                    filter,
                    check_hf_weights,
                    blocked_revision,
                )
                .await
                .or(Err(error));
            }
            Ok(false) => {}
        }
        let message = format!(
            "Hugging Face snapshot {} is incomplete for the requested download",
            path.display()
        );
        return recover_published_snapshot(
            path,
            None,
            ignore_weights,
            filter,
            check_hf_weights,
            blocked_revision,
        )
        .await
        .context(message);
    }
    Ok(path)
}

// TODO: remove in the future. This is a temporary workaround to find common
// cache directory between client and server.
fn get_model_express_cache_dir(provider: MxModelProvider) -> PathBuf {
    if provider == MxModelProvider::Ngc {
        // ModelExpress 0.6 adds the provider's `ngc/` layout beneath this root.
        return mx_envs::cache_directory()
            .unwrap_or_else(|| mx_envs::home_dir_or_cwd().join(".cache"));
    }
    cache_dir_from_values(
        env::var(env_model::huggingface::HF_HUB_CACHE).ok(),
        env::var(env_model::huggingface::HF_HOME).ok(),
        env::var(env_model::model_express::MODEL_EXPRESS_CACHE_PATH).ok(),
        env::var("HOME").ok(),
        env::var("USERPROFILE").ok(),
    )
}

fn cache_dir_from_values(
    hf_hub_cache: Option<String>,
    hf_home: Option<String>,
    model_express_cache: Option<String>,
    home: Option<String>,
    userprofile: Option<String>,
) -> PathBuf {
    if let Some(cache_path) = hf_hub_cache {
        return PathBuf::from(cache_path);
    }
    if let Some(hf_home) = hf_home {
        return PathBuf::from(hf_home).join("hub");
    }
    if let Some(cache_path) = model_express_cache {
        return PathBuf::from(cache_path);
    }

    PathBuf::from(home.or(userprofile).unwrap_or_else(|| ".".to_string()))
        .join(".cache/huggingface/hub")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use tempfile::TempDir;

    #[cfg(unix)]
    struct RestoreFixturePermissions<'a>([(&'a Path, fs::Permissions); 2]);

    #[cfg(unix)]
    impl Drop for RestoreFixturePermissions<'_> {
        fn drop(&mut self) {
            for (path, permissions) in &self.0 {
                let _ = fs::set_permissions(path, permissions.clone());
            }
        }
    }

    #[test]
    fn failed_or_cancelled_staging_cleanup_uses_blocking_pool() -> anyhow::Result<()> {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .max_blocking_threads(1)
            .build()?
            .block_on(async {
                for cancelled in [false, true] {
                    let staging = StagingCleanup::new(std::env::temp_dir()).await?;
                    let path = staging.dir()?.path().to_owned();
                    #[cfg(unix)]
                    {
                        use std::os::unix::fs::PermissionsExt;
                        assert_eq!(path.metadata()?.permissions().mode() & 0o077, 0);
                    }
                    fs::write(path.join("partial"), b"partial download")?;
                    let (release, wait) = std::sync::mpsc::sync_channel(1);
                    let (ready, started) = tokio::sync::oneshot::channel();
                    let blocker = tokio::task::spawn_blocking(move || {
                        let _ = ready.send(());
                        wait.recv()
                    });
                    started.await?;
                    let (ready, started) = tokio::sync::oneshot::channel();
                    let owner = tokio::spawn(async move {
                        let _staging = staging;
                        let _ = ready.send(());
                        if cancelled {
                            std::future::pending::<()>().await;
                        }
                        Err::<(), _>(anyhow::anyhow!("download failed"))
                    });
                    started.await?;
                    if cancelled {
                        owner.abort();
                    }
                    let result = owner.await;
                    let deferred = path.exists();
                    release.send(())?;
                    blocker.await??;
                    assert!(deferred, "cleanup must wait for the blocking worker");
                    if cancelled {
                        assert!(result.unwrap_err().is_cancelled());
                    } else {
                        assert_eq!(result?.unwrap_err().to_string(), "download failed");
                    }
                    tokio::time::timeout(std::time::Duration::from_secs(5), async {
                        while tokio::fs::try_exists(&path).await? {
                            tokio::task::yield_now().await;
                        }
                        Ok::<_, std::io::Error>(())
                    })
                    .await??;
                }
                Ok(())
            })
    }

    #[test]
    fn evicted_shared_checkout_is_incomplete() -> anyhow::Result<()> {
        let snapshot = TempDir::new()?;
        assert!(metadata_checkout_missing_or_empty(snapshot.path()));
        fs::write(
            snapshot.path().join("model.safetensors"),
            SAFETENSORS_FIXTURE,
        )?;
        assert!(shared_offline_snapshot_ready(snapshot.path(), true)?);
        let path = snapshot.path().to_owned();
        assert!(!metadata_checkout_missing_or_empty(&path));
        snapshot.close()?;
        assert!(metadata_checkout_missing_or_empty(&path));
        assert!(!shared_offline_snapshot_ready(&path, true)?);
        Ok(())
    }

    #[test]
    fn shared_offline_weights_keep_opaque_exports() -> anyhow::Result<()> {
        let dir = TempDir::new()?;
        for name in [
            "README.md",
            "LICENSE",
            "LICENSE.txt",
            ".gitattributes",
            "chat_template.jinja",
            "chat_template.json",
        ] {
            fs::write(dir.path().join(name), b"repository metadata")?;
        }
        assert_eq!(shared_offline_weights_ready(dir.path())?, Some(false));
        #[cfg(unix)]
        {
            let license = dir.path().join("LICENSE.txt");
            let export = TempDir::new()?;
            fs::remove_file(&license)?;
            std::os::unix::fs::symlink(export.path(), &license)?;
            assert_eq!(shared_offline_weights_ready(dir.path())?, None);
            fs::remove_file(&license)?;
            let metadata = export.path().join("license");
            fs::write(&metadata, b"repository metadata")?;
            std::os::unix::fs::symlink(metadata, &license)?;
            assert_eq!(shared_offline_weights_ready(dir.path())?, Some(false));
            fs::remove_file(&license)?;
        }
        for name in ["optimizer.bin", "training_args.bin"] {
            let auxiliary = dir.path().join(name);
            fs::write(&auxiliary, b"training state")?;
            assert_eq!(shared_offline_weights_ready(dir.path())?, Some(false));
            let eof_index = dir.path().join("consolidated.safetensors.index.json");
            fs::write(&eof_index, b"{\"weight_map\":")?;
            assert_eq!(shared_offline_weights_ready(dir.path())?, Some(false));
            fs::remove_file(eof_index)?;
            fs::remove_file(auxiliary)?;
        }
        let adapter = dir.path().join("adapter_model.safetensors");
        fs::write(&adapter, SAFETENSORS_FIXTURE)?;
        assert_eq!(shared_offline_weights_ready(dir.path())?, None);
        fs::write(dir.path().join("adapter_config.json"), b"")?;
        assert_eq!(shared_offline_weights_ready(dir.path())?, Some(false));
        fs::write(
            dir.path().join("consolidated.safetensors.index.json"),
            b"{\"weight_map\":",
        )?;
        assert_eq!(shared_offline_weights_ready(dir.path())?, Some(false));
        fs::remove_file(dir.path().join("consolidated.safetensors.index.json"))?;
        let first = dir.path().join("consolidated-00001-of-00002.safetensors");
        let second = dir.path().join("consolidated-00002-of-00002.safetensors");
        fs::write(
            &first,
            &SAFETENSORS_FIXTURE[..SAFETENSORS_FIXTURE.len() - 1],
        )?;
        fs::write(&second, ZERO_SAFETENSORS_FIXTURE)?;
        assert_eq!(shared_offline_weights_ready(dir.path())?, Some(false));
        let legacy = dir.path().join("legacy.safetensors");
        fs::write(&legacy, SAFETENSORS_FIXTURE)?;
        assert_eq!(shared_offline_weights_ready(dir.path())?, None);
        fs::remove_file(legacy)?;
        fs::write(&first, &SAFETENSORS_FIXTURE[..10])?;
        assert_eq!(shared_offline_weights_ready(dir.path())?, Some(false));
        fs::write(&first, EMPTY_SAFETENSORS_FIXTURE)?;
        assert_eq!(shared_offline_weights_ready(dir.path())?, Some(true));
        Ok(())
    }

    #[test]
    fn shared_offline_processor_configs_do_not_count_as_weights() -> anyhow::Result<()> {
        for name in [
            "preprocessor_config.json",
            "processor_config.json",
            "video_preprocessor_config.json",
        ] {
            let dir = TempDir::new()?;
            fs::write(dir.path().join("config.json"), b"{}")?;
            fs::write(dir.path().join("tokenizer.json"), b"{}")?;
            fs::write(dir.path().join(name), b"{}")?;
            fs::write(dir.path().join("model.onnx"), [0x08])?;
            assert_eq!(shared_offline_weights_ready(dir.path())?, Some(false));
            assert!(stream_model_ready(dir.path(), true)?);
            let alternate = dir.path().join("legacy.safetensors");
            fs::write(&alternate, SAFETENSORS_FIXTURE)?;
            assert_eq!(shared_offline_weights_ready(dir.path())?, None);
        }
        Ok(())
    }

    #[test]
    fn shared_offline_empty_exports_do_not_preserve_eof_indexes() -> anyhow::Result<()> {
        for nested in [false, true] {
            let dir = TempDir::new()?;
            let weights = if nested {
                dir.path().join("onnx")
            } else {
                dir.path().to_owned()
            };
            fs::create_dir_all(&weights)?;
            for name in ["legacy.safetensors", "legacy.export"] {
                let legacy = weights.join(name);
                fs::write(&legacy, b"")?;
                fs::write(
                    dir.path().join("consolidated.safetensors.index.json"),
                    b"{\"weight_map\":",
                )?;
                assert_eq!(shared_offline_weights_ready(dir.path())?, Some(false));
                fs::write(&legacy, b"opaque legacy export")?;
                assert_eq!(shared_offline_weights_ready(dir.path())?, None);
                fs::write(&legacy, b"")?;
                fs::write(dir.path().join("model.safetensors"), SAFETENSORS_FIXTURE)?;
                assert_eq!(shared_offline_weights_ready(dir.path())?, Some(true));
                fs::remove_file(dir.path().join("model.safetensors"))?;
                fs::remove_file(legacy)?;
            }
            fs::remove_file(dir.path().join("consolidated.safetensors.index.json"))?;
            let part = dir.path().join("consolidated-00001-of-00001.safetensors");
            for name in [
                "model.safetensors.index.json",
                "consolidated.safetensors.index.json",
            ] {
                let index = dir.path().join(name);
                fs::write(&index, b"")?;
                fs::write(&part, SAFETENSORS_FIXTURE)?;
                assert_eq!(shared_offline_weights_ready(dir.path())?, None);
                fs::remove_file(&part)?;
                assert_eq!(shared_offline_weights_ready(dir.path())?, Some(false));
                fs::remove_file(index)?;
            }
        }
        Ok(())
    }

    #[test]
    fn shared_offline_compatible_headers_need_a_tensor_and_complete_json() -> anyhow::Result<()> {
        let dir = TempDir::new()?;
        let write = |path: &Path, header: &[u8], payload: usize| -> std::io::Result<()> {
            let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
            bytes.extend_from_slice(header);
            bytes.resize(bytes.len() + payload, 0);
            fs::write(path, bytes)
        };
        let zero = br#" {"w":{"dtype":"F32","shape":[0],"data_offsets":[0,0]}}"#;
        let unknown = br#" {"w":{"dtype":"FUTURE_DTYPE","shape":[1],"data_offsets":[0,4]}}"#;
        let path = dir.path().join("consolidated.safetensors");
        for (header, payload, expected) in [
            (b" {}".as_slice(), 0, Some(false)),
            (b"{".as_slice(), 0, Some(false)),
            (br#"{"w":!}"#.as_slice(), 0, Some(false)),
            (zero.as_slice(), 0, Some(true)),
            (unknown.as_slice(), 3, None),
        ] {
            write(&path, header, payload)?;
            assert_eq!(shared_offline_weights_ready(dir.path())?, expected);
        }
        for invalid in ["null", " []", "42"] {
            write(&path, invalid.as_bytes(), 0)?;
            assert_eq!(shared_offline_weights_ready(dir.path())?, Some(false));
            assert!(safetensors_incomplete(&path)?);
        }
        let oversized = 100_000_001_u64;
        fs::write(&path, oversized.to_le_bytes())?;
        fs::OpenOptions::new()
            .write(true)
            .open(&path)?
            .set_len(8 + oversized)?;
        assert_eq!(shared_offline_weights_ready(dir.path())?, Some(false));
        let mut deep =
            br#"{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4],"future":"#.to_vec();
        deep.extend(std::iter::repeat_n(b'[', 160));
        deep.push(b'0');
        deep.extend(std::iter::repeat_n(b']', 160));
        deep.extend_from_slice(b"}}");
        write(&path, &deep, 4)?;
        assert_eq!(shared_offline_weights_ready(dir.path())?, None);
        fs::remove_file(&path)?;
        let first = dir.path().join("consolidated-00001-of-00002.safetensors");
        let second = dir.path().join("consolidated-00002-of-00002.safetensors");
        write(&first, b" {}", 0)?;
        write(&second, b" {}", 0)?;
        assert_eq!(shared_offline_weights_ready(dir.path())?, Some(false));
        write(&second, zero, 0)?;
        assert_eq!(shared_offline_weights_ready(dir.path())?, Some(true));
        write(&second, unknown, 3)?;
        assert_eq!(shared_offline_weights_ready(dir.path())?, None);
        fs::write(&second, SAFETENSORS_FIXTURE)?;
        assert_eq!(shared_offline_weights_ready(dir.path())?, Some(true));
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn shared_offline_zero_stat_does_not_imply_empty_export() -> anyhow::Result<()> {
        use std::os::unix::fs::symlink;
        let dir = TempDir::new()?;
        let path = dir.path().join("legacy.safetensors");
        symlink("/proc/self/cmdline", &path)?;
        assert_eq!(fs::metadata(&path)?.len(), 0);
        assert!(!fs::read(&path)?.is_empty());
        assert_eq!(shared_offline_weights_ready(dir.path())?, None);
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn shared_offline_missing_links_do_not_preserve_eof_indexes() -> anyhow::Result<()> {
        use std::os::unix::fs::symlink;

        for nested in [false, true] {
            let dir = TempDir::new()?;
            let snapshot = dir.path().join("snapshot");
            let weights = if nested {
                snapshot.join("onnx")
            } else {
                snapshot.clone()
            };
            fs::create_dir_all(&weights)?;
            fs::write(
                snapshot.join("consolidated.safetensors.index.json"),
                b"{\"weight_map\":",
            )?;
            let blob = dir.path().join("blob");
            symlink(&blob, weights.join("legacy.safetensors"))?;
            assert_eq!(shared_offline_weights_ready(&snapshot)?, Some(false));

            fs::write(&blob, SAFETENSORS_FIXTURE)?;
            assert_eq!(shared_offline_weights_ready(&snapshot)?, None);
            symlink("README.md", snapshot.join("README.md"))?;
            assert_eq!(shared_offline_weights_ready(&snapshot)?, None);
        }
        Ok(())
    }

    #[test]
    fn shared_offline_rejects_known_safetensors_layout_errors() -> anyhow::Result<()> {
        let dir = TempDir::new()?;
        let path = dir.path().join("consolidated.safetensors");
        for (dtype, shape, offsets, expected) in [
            ("F32", vec![2], [0, 4], Some(false)),
            ("F32", vec![1], [1, 5], Some(false)),
            ("F32", vec![1], [0, 4], Some(true)),
            ("F32", vec![0], [0, 0], Some(true)),
            ("FUTURE_DTYPE", vec![1], [0, 4], None),
        ] {
            let header = serde_json::to_vec(&serde_json::json!({
                "w": {"dtype": dtype, "shape": shape, "data_offsets": offsets}
            }))?;
            let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
            bytes.extend_from_slice(&header);
            bytes.resize(bytes.len() + offsets[1], 0);
            fs::write(&path, bytes)?;
            assert_eq!(shared_offline_weights_ready(dir.path())?, expected);
        }
        let mut tensors = serde_json::Map::new();
        let step = usize::MAX / 8;
        for index in 0..8 {
            tensors.insert(
                format!("t{index}"),
                serde_json::json!({
                    "dtype": "U8", "shape": [step],
                    "data_offsets": [index * step, (index + 1) * step]
                }),
            );
        }
        let mut header = b" ".to_vec();
        header.extend_from_slice(&serde_json::to_vec(&tensors)?);
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(&header);
        fs::write(&path, bytes)?;
        assert_eq!(shared_offline_weights_ready(dir.path())?, Some(false));
        Ok(())
    }

    #[test]
    fn shared_offline_checks_compatible_safetensors_metadata() -> anyhow::Result<()> {
        let root = TempDir::new()?;
        let dir = root.path();
        let shard = dir.join("weights.safetensors");
        let index = dir.join("consolidated.safetensors.index.json");
        let known = br#" {"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
        let zero = br#" {"w":{"dtype":"F32","shape":[0],"data_offsets":[0,0]}}"#;
        let unknown = br#" {"w":{"dtype":"FUTURE_DTYPE","shape":[1],"data_offsets":[0,4]}}"#;
        for (header, payload, tensor, expected) in [
            (known.as_slice(), 4, "w", Some(true)),
            (zero.as_slice(), 0, "w", Some(true)),
            (unknown.as_slice(), 3, "w", None),
            (b" {}".as_slice(), 0, "w", Some(false)),
            (known.as_slice(), 4, "missing", Some(false)),
            (known.as_slice(), 3, "w", Some(false)),
        ] {
            let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
            bytes.extend_from_slice(header);
            bytes.resize(bytes.len() + payload, 0);
            fs::write(&shard, bytes)?;
            fs::write(
                &index,
                serde_json::to_vec(&serde_json::json!({
                    "weight_map": {(tensor): "weights.safetensors"}
                }))?,
            )?;
            assert_eq!(
                shared_offline_weights_ready(dir)?,
                expected,
                "tensor={tensor}"
            );
        }
        fs::write(dir.join("legacy.safetensors"), SAFETENSORS_FIXTURE)?;
        assert_eq!(shared_offline_weights_ready(dir)?, None);
        Ok(())
    }

    #[test]
    fn shared_offline_index_keeps_unsupported_references() -> anyhow::Result<()> {
        let dir = TempDir::new()?;
        fs::write(dir.path().join("config.json"), b"{}")?;
        for name in [
            "model.safetensors.index.json",
            "consolidated.safetensors.index.json",
        ] {
            let index = dir.path().join(name);
            let deep = format!(r#"{{"meta":{}0{}}}"#, "[".repeat(160), "]".repeat(160));
            fs::write(&index, deep)?;
            assert_eq!(shared_offline_weights_ready(dir.path())?, None);
            for invalid in [
                "{}",
                r#"{"weight_map":null}"#,
                r#"{"weight_map":{"w":null}}"#,
                r#"{"weight_map":3}"#,
                r#"{"weight_map":!}"#,
            ] {
                fs::write(&index, invalid)?;
                assert_eq!(shared_offline_weights_ready(dir.path())?, Some(false));
            }
            for shard in [
                serde_json::json!("../weights.safetensors"),
                serde_json::json!("/weights.safetensors"),
                serde_json::json!("weights.bin"),
            ] {
                fs::write(
                    &index,
                    serde_json::to_vec(&serde_json::json!({
                        "weight_map": {"w": shard}
                    }))?,
                )?;
                assert_eq!(shared_offline_weights_ready(dir.path())?, None);
            }
            for shard in ["missing.safetensors", "config.json/part.safetensors"] {
                fs::write(
                    &index,
                    serde_json::to_vec(&serde_json::json!({"weight_map": {"w": shard}}))?,
                )?;
                assert_eq!(shared_offline_weights_ready(dir.path())?, Some(false));
            }
            fs::remove_file(index)?;
        }
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn shared_offline_checks_missing_shards_after_non_regular_entries() -> anyhow::Result<()> {
        let dir = TempDir::new()?;
        let _socket =
            std::os::unix::net::UnixListener::bind(dir.path().join("socket.safetensors"))?;
        let index = dir.path().join("consolidated.safetensors.index.json");
        for (first, second) in [
            ("socket.safetensors", "missing.safetensors"),
            ("missing.safetensors", "socket.safetensors"),
        ] {
            fs::write(
                &index,
                serde_json::to_vec(&serde_json::json!({
                    "weight_map": {"a": first, "b": second}
                }))?,
            )?;
            assert_eq!(shared_offline_weights_ready(dir.path())?, Some(false));
        }
        fs::write(&index, br#"{"weight_map":{"a":"socket.safetensors"}}"#)?;
        assert_eq!(shared_offline_weights_ready(dir.path())?, Some(false));
        let external = TempDir::new()?;
        let shard = dir.path().join("directory.safetensors");
        std::os::unix::fs::symlink(external.path(), &shard)?;
        fs::write(&index, br#"{"weight_map":{"a":"directory.safetensors"}}"#)?;
        assert_eq!(shared_offline_weights_ready(dir.path())?, None);
        Ok(())
    }

    #[test]
    fn shared_offline_checks_known_shards_in_opaque_indexes() -> anyhow::Result<()> {
        let root = TempDir::new()?;
        let dir = root.path();
        let known = dir.join("known.safetensors");
        let unknown = dir.join("unknown.safetensors");
        let header = br#"{"w":{"dtype":"FUTURE_DTYPE","shape":[1],"data_offsets":[0,4]}}"#;
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header);
        bytes.extend_from_slice(&[0; 4]);
        let index = dir.join("consolidated.safetensors.index.json");
        for opaque in ["unknown.safetensors", "weights.bin"] {
            if opaque == "unknown.safetensors" {
                fs::write(&unknown, &bytes)?;
            } else {
                fs::remove_file(&unknown)?;
            }
            for opaque_tensor in ["a", "z"] {
                fs::write(
                    &index,
                    serde_json::to_vec(&serde_json::json!({
                        "weight_map": {(opaque_tensor): opaque, "w": "known.safetensors"}
                    }))?,
                )?;
                fs::remove_file(&known).ok();
                assert_eq!(shared_offline_weights_ready(dir)?, Some(false));
                fs::write(
                    &known,
                    &SAFETENSORS_FIXTURE[..SAFETENSORS_FIXTURE.len() - 1],
                )?;
                assert_eq!(shared_offline_weights_ready(dir)?, Some(false));
                fs::write(&known, SAFETENSORS_FIXTURE)?;
                assert_eq!(shared_offline_weights_ready(dir)?, None);
                fs::write(
                    &index,
                    serde_json::to_vec(&serde_json::json!({
                        "weight_map": {
                            (opaque_tensor): opaque,
                            "w": "known.safetensors",
                            "v": "known.safetensors"
                        }
                    }))?,
                )?;
                assert_eq!(shared_offline_weights_ready(dir)?, Some(false));
            }
        }
        Ok(())
    }

    #[test]
    fn filtered_full_gguf_publishes_main_without_promoting_metadata_only() -> anyhow::Result<()> {
        for ignore_weights in [true, false] {
            for previous in [None, Some("old")] {
                let cache = TempDir::new()?;
                let repo = cache.path().join(STREAM_REPO);
                let main = repo.join("refs/main");
                let bytes = gguf_fixture(None, None);
                if let Some(revision) = previous {
                    let old = repo.join("snapshots").join(revision);
                    fs::create_dir_all(&old)?;
                    fs::write(old.join("model.gguf"), &bytes)?;
                    fs::create_dir(repo.join("refs"))?;
                    fs::write(&main, revision)?;
                }
                let (staging, snapshot) =
                    stage(cache.path(), "new", &[("model.gguf", bytes.as_slice())]);
                let matches = |path: &Path, _: Option<&Path>| path.join("model.gguf").is_file();
                let published = publish_hf_snapshot(
                    &staging,
                    cache.path(),
                    STREAM_REPO,
                    &snapshot,
                    Some("new"),
                    ignore_weights,
                    Some(&matches),
                )?;
                assert_eq!(fs::read(published.join("model.gguf"))?, bytes);
                assert_eq!(
                    fs::read_to_string(&main).ok().as_deref(),
                    if ignore_weights {
                        previous
                    } else {
                        Some("new")
                    },
                );
                if !ignore_weights {
                    assert_eq!(cached_stream_snapshot(&repo, false)?, Some(published));
                }
            }
        }
        Ok(())
    }

    #[test]
    fn artifact_filter_prefers_main_without_model_metadata() -> anyhow::Result<()> {
        let root = TempDir::new()?;
        let snapshots = root.path().join("snapshots");
        for revision in ["aaa", "bbb"] {
            let path = snapshots.join(revision);
            fs::create_dir_all(&path)?;
            fs::write(path.join("artifact.json"), b"expected")?;
        }
        fs::create_dir(root.path().join("refs"))?;
        fs::write(root.path().join("refs/main"), "bbb")?;
        let matches = |path: &Path, _: Option<&Path>| {
            fs::read(path.join("artifact.json")).is_ok_and(|v| v == b"expected")
        };
        assert_eq!(matching_stream_snapshot(root.path(), true, None)?, None);
        assert_eq!(
            matching_stream_snapshot(root.path(), true, Some(&matches))?,
            Some(snapshots.join("bbb"))
        );
        fs::write(snapshots.join("aaa/config.json"), b"{}")?;
        fs::write(snapshots.join("aaa/tokenizer.json"), b"{}")?;
        fs::write(snapshots.join("aaa/model.safetensors"), SAFETENSORS_FIXTURE)?;
        assert_eq!(
            matching_stream_snapshot(root.path(), false, Some(&matches))?,
            Some(snapshots.join("aaa"))
        );
        fs::write(snapshots.join("bbb/artifact.json"), b"different")?;
        assert_eq!(
            matching_stream_snapshot(root.path(), true, Some(&matches))?,
            Some(snapshots.join("aaa"))
        );
        Ok(())
    }

    #[tokio::test]
    async fn truncated_index_recovery_preserves_numbered_exports() -> anyhow::Result<()> {
        let root = TempDir::new()?;
        let snapshots = root.path().join("snapshots");
        let full = snapshots.join("aaa");
        let bad = snapshots.join("bbb");
        fs::create_dir_all(&full)?;
        fs::create_dir(&bad)?;
        fs::write(full.join("model.safetensors"), SAFETENSORS_FIXTURE)?;
        fs::write(bad.join("config.json"), b"{}")?;
        fs::write(bad.join("tokenizer.json"), b"{}")?;
        fs::write(bad.join("consolidated.safetensors.index.json"), b"{")?;
        assert_eq!(
            recover_published_snapshot(bad.clone(), None, false, None, true, None).await?,
            full
        );
        fs::write(
            bad.join("model-00001-of-00001.safetensors"),
            SAFETENSORS_FIXTURE,
        )?;
        assert_eq!(
            recover_published_snapshot(bad.clone(), None, false, None, true, None).await?,
            bad
        );
        Ok(())
    }

    #[tokio::test]
    async fn recovery_excludes_conflicting_revision_without_rewriting_filter() -> anyhow::Result<()>
    {
        let root = TempDir::new()?;
        let repo = root.path();
        let blocked = repo.join("snapshots/aaa");
        let alternate = repo.join("snapshots/bbb");
        for dir in [&blocked, &alternate] {
            fs::create_dir_all(dir)?;
            fs::write(dir.join("config.json"), b"{}")?;
            fs::write(dir.join("model.safetensors"), SAFETENSORS_FIXTURE)?;
        }
        fs::create_dir(repo.join("refs"))?;
        fs::write(repo.join("refs/main"), b"aaa")?;
        assert_eq!(
            recover_published_snapshot(
                blocked.clone(),
                None,
                false,
                None,
                true,
                Some("aaa".into())
            )
            .await?,
            alternate
        );
        assert_eq!(fs::read(repo.join("refs/main"))?, b"aaa");
        assert_eq!(
            fs::read(blocked.join("model.safetensors"))?,
            SAFETENSORS_FIXTURE
        );
        fs::remove_file(alternate.join("model.safetensors"))?;
        assert!(
            recover_published_snapshot(blocked, None, false, None, true, Some("aaa".into()))
                .await
                .is_err()
        );
        Ok(())
    }

    #[tokio::test]
    async fn shared_offline_recovery_keeps_opaque_refs_and_excludes_private() -> anyhow::Result<()>
    {
        let cache = TempDir::new()?;
        let repo = cache.path().join(STREAM_REPO);
        let snapshots = repo.join("snapshots");
        let bad = snapshots.join("aaa");
        let legacy = snapshots.join("bbb");
        let full = snapshots.join("ccc");
        let private = snapshots.join(format!("{UPGRADE_PREFIX}test"));
        fs::create_dir_all(&bad)?;
        fs::create_dir_all(&legacy)?;
        fs::create_dir_all(&private)?;
        fs::create_dir(repo.join("refs"))?;
        fs::write(repo.join("refs/main"), "aaa")?;
        fs::write(legacy.join("legacy.safetensors"), SAFETENSORS_FIXTURE)?;
        fs::write(private.join("model.safetensors"), SAFETENSORS_FIXTURE)?;
        assert_eq!(
            recover_published_snapshot(bad.clone(), None, false, None, true, None).await?,
            legacy
        );
        assert_eq!(
            recover_published_snapshot(private.clone(), None, false, None, true, None).await?,
            legacy
        );
        fs::create_dir(&full)?;
        fs::write(full.join("model.safetensors"), SAFETENSORS_FIXTURE)?;

        let ordinary_file = snapshots.join("ddd");
        fs::write(&ordinary_file, b"not a directory")?;
        assert!(!shared_offline_snapshot_ready(&ordinary_file, true)?);
        fs::write(bad.join("config.json"), b"{}")?;
        fs::write(bad.join("tokenizer.json"), b"{}")?;
        #[cfg(unix)]
        {
            let canonical = bad.join("model.safetensors");
            let bin = bad.join("pytorch_model.bin");
            fs::write(&bin, b"alternate weights")?;
            assert!(shared_offline_snapshot_ready(&bad, true)?);
            std::os::unix::fs::symlink("config.json/part.safetensors", &canonical)?;
            assert!(!shared_offline_snapshot_ready(&bad, true)?);
            fs::remove_file(canonical)?;
            fs::remove_file(bin)?;
        }
        fs::write(bad.join("model.safetensors"), b"truncated")?;
        fs::write(bad.join("legacy.safetensors"), SAFETENSORS_FIXTURE)?;
        assert!(shared_offline_snapshot_ready(&bad, false)?);
        assert_eq!(
            recover_published_snapshot(bad.clone(), None, false, None, true, None).await?,
            legacy
        );

        fs::write(repo.join("refs/main"), "bbb")?;
        assert_eq!(
            recover_published_snapshot(bad.clone(), None, false, None, true, None).await?,
            legacy
        );
        fs::remove_dir_all(legacy)?;
        fs::remove_dir_all(full)?;
        fs::write(repo.join("refs/main"), "aaa")?;
        assert!(
            recover_published_snapshot(bad, None, false, None, true, None)
                .await
                .is_err()
        );
        Ok(())
    }

    #[cfg(unix)]
    #[serial_test::serial]
    #[test]
    fn offline_recovers_before_returning_inspection_error() -> anyhow::Result<()> {
        let cache = TempDir::new()?;
        let first = build_hf_cache(cache.path(), "org/model", &[]);
        let repo = cache.path().join(STREAM_REPO);
        fs::remove_file(repo.join("refs/main"))?;
        let second = repo.join("snapshots/other");
        fs::create_dir(&second)?;
        for path in [&first, &second] {
            fs::write(path.join("config.json"), b"{}")?;
            fs::write(path.join("tokenizer.json"), b"{}")?;
            fs::write(path.join("model.safetensors"), [])?;
            std::os::unix::fs::symlink(
                "consolidated.safetensors",
                path.join("consolidated.safetensors"),
            )?;
        }
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?
            .block_on(temp_env::async_with_vars(
                [("HF_HUB_OFFLINE", Some("1"))],
                async {
                    let fetch = |stream_hf| {
                        mx_download_direct(
                            "org/model",
                            MxModelProvider::HuggingFace,
                            cache.path().to_owned(),
                            false,
                            stream_hf,
                            None,
                            None,
                        )
                    };
                    let selected = mx::download_model(
                        "org/model",
                        MxModelProvider::HuggingFace,
                        Some(cache.path().to_owned()),
                        false,
                    )
                    .await?;
                    let complete = if selected == first {
                        &second
                    } else {
                        assert_eq!(selected, second);
                        &first
                    };
                    fs::write(complete.join("model.safetensors"), SAFETENSORS_FIXTURE)?;
                    fs::remove_file(selected.join("model.safetensors"))?;
                    assert_eq!(
                        mx::download_model(
                            "org/model",
                            MxModelProvider::HuggingFace,
                            Some(cache.path().to_owned()),
                            false
                        )
                        .await?,
                        selected
                    );
                    for stream_hf in [false, true] {
                        assert_eq!(fetch(stream_hf).await?, *complete);
                    }
                    fs::remove_file(complete.join("config.json"))?;
                    fs::remove_file(complete.join("tokenizer.json"))?;
                    for stream_hf in [false, true] {
                        assert_eq!(fetch(stream_hf).await?, *complete);
                    }
                    fs::remove_dir_all(complete)?;
                    for stream_hf in [false, true] {
                        let error = fetch(stream_hf).await.unwrap_err();
                        assert_eq!(
                            error
                                .downcast_ref::<std::io::Error>()
                                .unwrap()
                                .raw_os_error(),
                            Some(libc::ELOOP),
                        );
                    }
                    Ok::<_, anyhow::Error>(())
                },
            ))
    }

    #[cfg(unix)]
    #[test]
    fn shared_offline_index_handles_non_regular_files() -> anyhow::Result<()> {
        let dir = TempDir::new()?;
        let _socket = std::os::unix::net::UnixListener::bind(
            dir.path().join("model.safetensors.index.json"),
        )?;
        assert_eq!(shared_offline_weights_ready(dir.path())?, Some(false));
        Ok(())
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn shared_offline_skips_non_regular_opaque_exports() -> anyhow::Result<()> {
        for subdir in ["", "onnx"] {
            let root = TempDir::new()?;
            let full = root.path().join("snapshots/aaa");
            let selected = root.path().join("snapshots/bbb");
            fs::create_dir_all(&full)?;
            fs::create_dir_all(selected.join(subdir))?;
            fs::write(full.join("model.safetensors"), SAFETENSORS_FIXTURE)?;
            fs::write(selected.join("config.json"), b"{}")?;
            fs::write(selected.join("tokenizer.json"), b"{}")?;
            let _socket = std::os::unix::net::UnixListener::bind(
                selected.join(subdir).join("legacy.safetensors"),
            )?;
            assert_eq!(shared_offline_weights_ready(&selected)?, Some(false));
            assert!(stream_model_ready(&selected, true)?);
            assert_eq!(
                recover_published_snapshot(selected.clone(), None, false, None, true, None).await?,
                full
            );
            let export = selected.join(subdir).join("legacy.export");
            let blob = root.path().join("blob");
            fs::write(&blob, b"independent legacy export")?;
            std::os::unix::fs::symlink(&blob, &export)?;
            assert_eq!(shared_offline_weights_ready(&selected)?, None);
            fs::remove_file(&export)?;
            fs::create_dir(&export)?;
            assert_eq!(shared_offline_weights_ready(&selected)?, None);
            fs::remove_dir(&export)?;
            fs::write(selected.join("model.safetensors"), SAFETENSORS_FIXTURE)?;
            assert_eq!(shared_offline_weights_ready(&selected)?, Some(true));
        }
        let adapter = TempDir::new()?;
        let _socket =
            std::os::unix::net::UnixListener::bind(adapter.path().join("adapter_config.json"))?;
        fs::write(
            adapter.path().join("adapter_model.safetensors"),
            SAFETENSORS_FIXTURE,
        )?;
        assert_eq!(shared_offline_weights_ready(adapter.path())?, Some(false));

        Ok(())
    }

    #[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
    #[test]
    fn metadata_refresh_repairs_denied_tokenizer_without_hiding_weight_errors() -> anyhow::Result<()>
    {
        use std::os::unix::fs::{MetadataExt as _, PermissionsExt as _};
        // Root can read mode-000 files, so this permission regression needs an ordinary UID.
        if unsafe { libc::geteuid() } == 0 {
            return Ok(());
        }
        for kind in [
            "repair",
            "weight-denied",
            "missing-tokenizer",
            "invalid-tokenizer",
            "healthy",
        ] {
            let cache = TempDir::new()?;
            let live = cache.path().join(STREAM_REPO).join("snapshots/aaa");
            fs::create_dir_all(&live)?;
            fs::write(live.join("config.json"), b"{}")?;
            fs::write(live.join("tokenizer.json"), b"{}")?;
            fs::write(live.join("model.safetensors"), SAFETENSORS_FIXTURE)?;
            if kind != "healthy" {
                fs::set_permissions(
                    live.join("tokenizer.json"),
                    fs::Permissions::from_mode(0o000),
                )?;
            }
            if kind == "weight-denied" {
                fs::set_permissions(
                    live.join("model.safetensors"),
                    fs::Permissions::from_mode(0o000),
                )?;
            }
            let inode = live.metadata()?.ino();
            let (staging, snapshot) = stage(cache.path(), "aaa", &[("config.json", b"{}")]);
            if kind != "missing-tokenizer" {
                fs::write(
                    snapshot.join("tokenizer.json"),
                    if kind == "invalid-tokenizer" {
                        &b""[..]
                    } else {
                        &b"{}"[..]
                    },
                )?;
            }
            // A checked card can verify a config without verifying its tokenizer.
            let config_only = |path: &Path, _: Option<&Path>| path.join("config.json").is_file();
            let filter = matches!(kind, "missing-tokenizer" | "invalid-tokenizer")
                .then_some(&config_only as &SnapshotFilter);
            let result = publish_hf_snapshot(
                &staging,
                cache.path(),
                STREAM_REPO,
                &snapshot,
                Some("aaa"),
                true,
                filter,
            );
            if matches!(kind, "repair" | "healthy") {
                assert_eq!(result?, live);
                assert!(stream_model_ready(&live, false)?);
                assert_eq!(
                    fs::read(live.join("model.safetensors"))?,
                    SAFETENSORS_FIXTURE
                );
            } else {
                let error = result.unwrap_err();
                assert_eq!(
                    error.downcast_ref::<std::io::Error>().map(|e| e.kind()),
                    Some(ErrorKind::PermissionDenied)
                );
                assert_eq!(live.metadata()?.ino(), inode);
                assert!(!cache.path().join(STREAM_REPO).join("refs/main").exists());
            }
        }
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn shared_offline_weights_preserve_known_io_errors() -> anyhow::Result<()> {
        let dir = TempDir::new()?;
        let broken = dir.path().join("consolidated.safetensors");
        std::os::unix::fs::symlink("consolidated.safetensors", &broken)?;
        let error = shared_offline_weights_ready(dir.path()).unwrap_err();
        assert_eq!(
            error
                .downcast_ref::<std::io::Error>()
                .unwrap()
                .raw_os_error(),
            Some(libc::ELOOP)
        );
        fs::write(dir.path().join("legacy.safetensors"), SAFETENSORS_FIXTURE)?;
        assert_eq!(shared_offline_weights_ready(dir.path())?, None);
        Ok(())
    }

    #[serial_test::serial]
    #[test]
    fn hf_offline_mode_accepts_huggingface_truthy_values() {
        for value in ["1", "true", "TRUE", "on", "ON", "yes", "YES"] {
            temp_env::with_var(env_model::huggingface::HF_HUB_OFFLINE, Some(value), || {
                assert!(is_offline_mode(), "rejected {value}")
            });
        }
    }

    #[test]
    fn cache_dir_precedence_and_fallback() {
        assert_eq!(
            cache_dir_from_values(
                Some("/hub-cache".to_string()),
                Some("/hf-home".to_string()),
                Some("/model-express".to_string()),
                Some("/home".to_string()),
                None,
            ),
            PathBuf::from("/hub-cache")
        );
        assert_eq!(
            cache_dir_from_values(
                None,
                Some("/hf-home".to_string()),
                Some("/model-express".to_string()),
                Some("/home".to_string()),
                None,
            ),
            PathBuf::from("/hf-home/hub")
        );
        assert_eq!(
            cache_dir_from_values(
                None,
                None,
                Some("/model-express".to_string()),
                Some("/home".to_string()),
                None,
            ),
            PathBuf::from("/model-express")
        );
        assert_eq!(
            cache_dir_from_values(None, None, None, None, Some("/profile".to_string())),
            PathBuf::from("/profile/.cache/huggingface/hub")
        );
    }

    /// Build an hf-hub-format cache layout for `model_name` in `cache_root`,
    /// populated with the given filenames at a fake snapshot revision. Returns
    /// the snapshot directory path that `Cache::model().get()` should resolve to.
    fn build_hf_cache(cache_root: &Path, model_name: &str, files: &[&str]) -> PathBuf {
        let repo_dir = cache_root.join(format!("models--{}", model_name.replace('/', "--")));
        let snapshot_hash = "0000000000000000000000000000000000000000";
        let snapshot_dir = repo_dir.join("snapshots").join(snapshot_hash);
        let refs_dir = repo_dir.join("refs");
        fs::create_dir_all(&snapshot_dir).unwrap();
        fs::create_dir_all(&refs_dir).unwrap();
        fs::write(refs_dir.join("main"), snapshot_hash).unwrap();
        for f in files {
            let bytes = if f.ends_with(".safetensors") {
                SAFETENSORS_FIXTURE
            } else {
                b"{}"
            };
            fs::write(snapshot_dir.join(f), bytes).unwrap();
        }
        snapshot_dir
    }

    // One F32 tensor named "w" with four bytes of payload.
    const SAFETENSORS_FIXTURE: &[u8] = b"\x36\0\0\0\0\0\0\0{\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}\0\0\x80?";
    const SAFETENSORS_V_FIXTURE: &[u8] = b"\x36\0\0\0\0\0\0\0{\"v\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}\0\0\x80?";
    const EMPTY_SAFETENSORS_FIXTURE: &[u8] = b"\x02\0\0\0\0\0\0\0{}";
    const ZERO_SAFETENSORS_FIXTURE: &[u8] =
        b"\x36\0\0\0\0\0\0\0{\"w\":{\"dtype\":\"F32\",\"shape\":[0],\"data_offsets\":[0,0]}}";
    const STREAM_REPO: &str = "models--org--model";

    fn stage(root: &Path, revision: &str, files: &[(&str, &[u8])]) -> (TempDir, PathBuf) {
        let staging = tempfile::tempdir_in(root).unwrap();
        let snapshot = staging
            .path()
            .join(STREAM_REPO)
            .join("snapshots")
            .join(revision);
        fs::create_dir_all(&snapshot).unwrap();
        for (name, data) in files {
            let path = snapshot.join(name);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, data).unwrap();
        }
        (staging, snapshot)
    }

    #[test]
    fn partial_or_mismatched_stream_does_not_publish_a_revision() {
        let cache = TempDir::new().unwrap();
        let (staging, path) = stage(
            cache.path(),
            "aaa",
            &[
                ("config.json", b"{}"),
                ("tokenizer.json", b"{}"),
                (
                    "model.safetensors.index.json",
                    br#"{"weight_map":{"a":"missing.bin"}}"#,
                ),
            ],
        );
        for (resolved, metadata_only) in [(Some("bbb"), true), (Some("aaa"), false)] {
            assert!(
                publish_hf_snapshot(
                    &staging,
                    cache.path(),
                    STREAM_REPO,
                    &path,
                    resolved,
                    metadata_only,
                    None,
                )
                .is_err()
            );
            let repo = cache.path().join(STREAM_REPO);
            assert!(!repo.join("refs/main").exists());
            assert!(!repo.join("snapshots/aaa").exists());
        }
    }

    #[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
    #[test]
    fn metadata_upgrade_keeps_native_files_and_ref_on_failure() -> anyhow::Result<()> {
        use std::os::unix::fs::{PermissionsExt, symlink};

        let cache = TempDir::new()?;
        let root = cache.path();
        let metadata: &[(&str, &[u8])] = &[("config.json", b"{}"), ("tokenizer.json", b"{}")];
        let (staging, path) = stage(root, "aaa", metadata);
        let live = publish_hf_snapshot(&staging, root, STREAM_REPO, &path, None, true, None)?;
        assert_eq!(
            Cache::new(root.to_owned())
                .model("org/model".into())
                .get("config.json"),
            Some(live.join("config.json"))
        );
        let repo = root.join(STREAM_REPO);
        fs::create_dir(repo.join("blobs"))?;
        fs::write(repo.join("blobs/sidecar"), b"native")?;
        symlink("../../blobs/sidecar", live.join("sidecar"))?;
        let blob = repo.join("blobs/weights");
        fs::write(&blob, b"old weights")?;
        fs::set_permissions(&blob, fs::Permissions::from_mode(0o000))?;
        symlink("../../blobs/weights", live.join("model.safetensors"))?;
        fs::set_permissions(live.join("config.json"), fs::Permissions::from_mode(0o600))?;
        let mut full = metadata.to_vec();
        full.push(("model.safetensors", SAFETENSORS_FIXTURE));
        full.push(("sidecar/conflict", b"conflict"));
        let (staging, path) = stage(root, "aaa", &full);
        assert!(
            publish_hf_snapshot(&staging, root, STREAM_REPO, &path, Some("aaa"), false, None)
                .is_err()
        );
        assert!(live.join("model.safetensors").is_symlink());
        assert_eq!(fs::read_to_string(repo.join("refs/main"))?, "aaa");

        full.pop();
        let nested = live.join("nested");
        fs::create_dir(&nested)?;
        fs::write(nested.join("sidecar"), b"retired contents")?;
        let _restore_permissions = RestoreFixturePermissions([
            (&live, live.metadata()?.permissions()),
            (&nested, nested.metadata()?.permissions()),
        ]);
        fs::set_permissions(&nested, fs::Permissions::from_mode(0o555))?;
        full.push(("nested/sidecar", b"current contents"));
        fs::set_permissions(&live, fs::Permissions::from_mode(0o555))?;
        let (staging, path) = stage(root, "aaa", &full);
        assert_eq!(
            publish_hf_snapshot(&staging, root, STREAM_REPO, &path, Some("aaa"), false, None)?,
            live
        );
        assert!(live.join("sidecar").is_symlink());
        assert_eq!(fs::read(live.join("sidecar"))?, b"native");
        assert_eq!(
            fs::metadata(live.join("config.json"))?.permissions().mode() & 0o777,
            0o600
        );
        let weight = live.join("model.safetensors");
        assert_eq!(fs::read(&weight)?, SAFETENSORS_FIXTURE);
        assert_eq!(weight.metadata()?.permissions().mode() & 0o777, 0o400);
        assert_eq!(blob.metadata()?.permissions().mode() & 0o777, 0);
        let private = staging.path().to_owned();
        close_staging(staging);
        assert!(!private.exists());
        assert_eq!(fs::read(nested.join("sidecar"))?, b"current contents");
        assert_eq!(nested.metadata()?.permissions().mode() & 0o777, 0o555);
        assert_eq!(live.metadata()?.permissions().mode() & 0o777, 0o555);
        assert_eq!(fs::read_dir(repo.join("snapshots"))?.count(), 1);
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn metadata_stream_keeps_uninspectable_main_and_installs_new_revision() -> anyhow::Result<()> {
        use std::os::unix::fs::symlink;
        for filtered in [false, true] {
            let cache = TempDir::new()?;
            let root = cache.path();
            let metadata: &[(&str, &[u8])] = &[("config.json", b"{}"), ("tokenizer.json", b"{}")];
            let (staging, snapshot) = stage(root, "aaa", metadata);
            fs::write(snapshot.join("model.safetensors"), SAFETENSORS_FIXTURE)?;
            let old =
                publish_hf_snapshot(&staging, root, STREAM_REPO, &snapshot, None, false, None)?;
            fs::remove_file(old.join("model.safetensors"))?;
            symlink("model.safetensors", old.join("model.safetensors"))?;

            let (staging, snapshot) = stage(root, "bbb", metadata);
            let matches =
                |path: &Path, _: Option<&Path>| stream_metadata_present(path).unwrap_or(false);
            let published = publish_hf_snapshot(
                &staging,
                root,
                STREAM_REPO,
                &snapshot,
                Some("bbb"),
                true,
                filtered.then_some(&matches as &SnapshotFilter),
            )?;
            assert_eq!(published, root.join(STREAM_REPO).join("snapshots/bbb"));
            assert_eq!(fs::read(published.join("config.json"))?, b"{}");
            assert_eq!(fs::read(root.join(STREAM_REPO).join("refs/main"))?, b"aaa");
            assert!(old.join("model.safetensors").is_symlink());
            assert_eq!(fs::read(old.join("config.json"))?, b"{}");
        }
        Ok(())
    }

    #[test]
    fn metadata_stream_replaces_an_unusable_main_ref() -> anyhow::Result<()> {
        let cache = TempDir::new()?;
        let root = cache.path();
        let old = build_hf_cache(root, "org/model", &[]);
        fs::write(old.join("config.json"), [])?;
        let (staging, snapshot) = stage(
            root,
            "aaa",
            &[("config.json", b"{}"), ("tokenizer.json", b"{}")],
        );
        let new = publish_hf_snapshot(&staging, root, STREAM_REPO, &snapshot, None, true, None)?;
        assert_eq!(
            cached_stream_snapshot(&root.join(STREAM_REPO), true)?,
            Some(new.clone())
        );
        fs::write(new.join("config.json"), b"{")?;
        fs::write(new.join("model.safetensors"), SAFETENSORS_FIXTURE)?;
        let (staging, snapshot) = stage(
            root,
            "bbb",
            &[("config.json", b"{}"), ("tokenizer.json", b"{}")],
        );
        publish_hf_snapshot(&staging, root, STREAM_REPO, &snapshot, None, true, None)?;
        assert_eq!(
            fs::read_to_string(root.join(STREAM_REPO).join("refs/main"))?,
            "bbb"
        );
        Ok(())
    }

    #[test]
    fn full_stream_repairs_invalid_main_ref() -> anyhow::Result<()> {
        let cache = TempDir::new()?;
        let root = cache.path();
        let repo = root.join(STREAM_REPO);
        fs::create_dir_all(repo.join("refs"))?;
        fs::write(repo.join("refs/main"), [0xff])?;
        let (staging, snapshot) = stage(
            root,
            "aaa",
            &[
                ("config.json", b"{}"),
                ("tokenizer.json", b"{}"),
                ("model.safetensors", SAFETENSORS_FIXTURE),
            ],
        );
        let installed =
            publish_hf_snapshot(&staging, root, STREAM_REPO, &snapshot, None, false, None)?;
        assert_eq!(cached_stream_snapshot(&repo, false)?, Some(installed));
        Ok(())
    }

    #[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
    #[test]
    fn metadata_refresh_preserves_weights_without_metadata() -> anyhow::Result<()> {
        let cache = TempDir::new()?;
        let root = cache.path();
        let live = root.join(STREAM_REPO).join("snapshots/aaa");
        fs::create_dir_all(&live)?;
        fs::write(live.join("payload.data"), b"weights")?;
        std::os::unix::fs::symlink("payload.data", live.join("model.tflite"))?;
        let name = "generation_config.json";
        let matches = move |dir: &Path, _: Option<&Path>| dir.join(name).is_file();
        for (filtered, truncate) in [(true, true), (false, true), (true, false), (false, false)] {
            let (staging, snapshot) = stage(root, "aaa", &[(name, b"{}")]);
            if !filtered {
                fs::write(snapshot.join("config.json"), b"{}")?;
                fs::write(snapshot.join("tokenizer.json"), b"{}")?;
            }
            if truncate {
                fs::write(snapshot.join("payload.data"), [])?;
            }
            let result = publish_hf_snapshot(
                &staging,
                root,
                STREAM_REPO,
                &snapshot,
                None,
                true,
                filtered.then_some(&matches as &SnapshotFilter),
            );
            assert_eq!(result.is_ok(), !truncate);
            assert_eq!(live.join(name).exists(), !truncate);
            assert_eq!(fs::read(live.join("model.tflite"))?, b"weights");
        }
        Ok(())
    }

    #[test]
    fn artifact_only_stream_is_checked_before_publication() -> anyhow::Result<()> {
        let cache = TempDir::new()?;
        let root = cache.path();
        let live = build_hf_cache(
            root,
            "org/model",
            &["config.json", "tokenizer.json", "model.safetensors"],
        );
        let repo = root.join(STREAM_REPO);
        let filename = "generation_config.json";
        let matches = move |path: &Path, _: Option<&Path>| {
            fs::read(path.join(filename)).is_ok_and(|data| data == b"expected")
        };
        for (contents, accepted) in [(b"rejected".as_slice(), false), (b"expected", true)] {
            let (staging, path) = stage(root, "aaa", &[(filename, contents)]);
            let result = publish_hf_snapshot(
                &staging,
                root,
                STREAM_REPO,
                &path,
                None,
                true,
                Some(&matches),
            );
            if accepted {
                result?;
            } else {
                assert!(result.unwrap_err().is::<SnapshotChecksumMismatch>());
            }
            assert_eq!(repo.join("snapshots/aaa").exists(), accepted);
            assert_eq!(cached_stream_snapshot(&repo, false)?.as_ref(), Some(&live));
        }
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn dangling_weight_index_does_not_hide_complete_numbered_shards() -> anyhow::Result<()> {
        let dir = TempDir::new()?;
        for part in 1..=2 {
            let shard = format!("consolidated-{part:05}-of-00002.safetensors");
            fs::write(dir.path().join(shard), SAFETENSORS_FIXTURE)?;
        }
        std::os::unix::fs::symlink(
            "missing-index",
            dir.path().join("model.safetensors.index.json"),
        )?;
        assert!(stream_weights_present(dir.path(), false)?);
        fs::remove_file(dir.path().join("consolidated-00002-of-00002.safetensors"))?;
        assert!(!stream_weights_present(dir.path(), false)?);
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn numbered_shards_use_the_post_exchange_payload() -> anyhow::Result<()> {
        let live = TempDir::new()?;
        let staged = TempDir::new()?;
        let target = live.path().join("payload.data");
        fs::write(&target, SAFETENSORS_FIXTURE)?;
        std::os::unix::fs::symlink(
            target,
            staged.path().join("model-00001-of-00001.safetensors"),
        )?;
        let complete = || stream_weights_with_bin(staged.path(), false, true, Some(live.path()));
        fs::write(staged.path().join("payload.data"), b"x")?;
        assert!(!complete()?);
        fs::write(staged.path().join("payload.data"), SAFETENSORS_FIXTURE)?;
        assert!(complete()?);

        std::os::unix::fs::symlink(
            live.path().join("index.data"),
            staged.path().join("model.safetensors.index.json"),
        )?;
        assert!(complete()?);
        fs::write(
            staged.path().join("index.data"),
            br#"{"weight_map":{"w":"missing.safetensors"}}"#,
        )?;
        assert!(!complete()?);
        Ok(())
    }

    #[test]
    fn directory_index_does_not_hide_complete_numbered_shards() -> anyhow::Result<()> {
        let dir = TempDir::new()?;
        for part in 1..=2 {
            fs::write(
                dir.path()
                    .join(format!("consolidated-{part:05}-of-00002.safetensors")),
                SAFETENSORS_FIXTURE,
            )?;
        }
        let index = dir.path().join("model.safetensors.index.json");
        fs::create_dir(&index)?;
        assert!(stream_weights_present(dir.path(), false)?);
        fs::remove_dir(&index)?;
        fs::write(&index, br#"{"weight_map":{"w":"missing.safetensors"}}"#)?;
        assert!(!stream_weights_present(dir.path(), false)?);
        Ok(())
    }

    #[test]
    fn initial_publish_checks_index_without_rejecting_independent_exports() -> anyhow::Result<()> {
        let index = "model.safetensors.index.json";
        for layout in [
            "missing",
            "complete",
            "standalone",
            "gguf",
            "gguf-unreadable",
            "metadata",
            "bin-only",
        ] {
            let cache = TempDir::new()?;
            let (temp, snapshot) = stage(
                cache.path(),
                "aaa",
                &[("config.json", b"{}"), ("tokenizer.json", b"{}")],
            );
            if layout != "metadata" {
                fs::write(snapshot.join("pytorch_model.bin"), b"alternate weights")?;
            }
            if layout != "bin-only" {
                fs::write(
                    snapshot.join(index),
                    br#"{"weight_map":{"w":"part.safetensors"}}"#,
                )?;
            }
            match layout {
                "complete" => fs::write(snapshot.join("part.safetensors"), SAFETENSORS_FIXTURE)?,
                "standalone" => fs::write(snapshot.join("model.safetensors"), SAFETENSORS_FIXTURE)?,
                "gguf" | "gguf-unreadable" => {
                    fs::write(snapshot.join("model.gguf"), gguf_fixture(None, None))?;
                    if layout == "gguf-unreadable" {
                        fs::write(snapshot.join("config.json"), [])?;
                        fs::write(snapshot.join("tokenizer.json"), [])?;
                        let canonical = snapshot.join("model.safetensors");
                        fs::write(&canonical, b"short")?;
                        #[cfg(unix)]
                        {
                            use std::os::unix::fs::PermissionsExt as _;
                            fs::set_permissions(&canonical, fs::Permissions::from_mode(0o000))?;
                        }
                    }
                }
                _ => {}
            }
            let result = publish_hf_snapshot(
                &temp,
                cache.path(),
                STREAM_REPO,
                &snapshot,
                None,
                layout == "metadata",
                None,
            );
            let repo = cache.path().join(STREAM_REPO);
            if layout == "missing" {
                assert!(
                    format!("{:#}", result.unwrap_err())
                        .contains("Staged canonical safetensors index is incomplete")
                );
                assert!(!repo.join("snapshots/aaa").exists());
                assert!(!repo.join("refs/main").exists());
            } else {
                assert_eq!(result?, repo.join("snapshots/aaa"), "{layout}");
                assert_eq!(fs::read(repo.join("refs/main"))?, b"aaa", "{layout}");
            }
        }
        Ok(())
    }

    #[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
    #[test]
    fn merges_preserve_complete_index_or_valid_standalone_weights() -> anyhow::Result<()> {
        let index = "model.safetensors.index.json";
        for ignore_weights in [true, false] {
            for weights in [SAFETENSORS_FIXTURE, ZERO_SAFETENSORS_FIXTURE] {
                for replacement in [
                    "cached.safetensors",
                    "replacement.safetensors",
                    "missing.safetensors",
                    "unreadable-old",
                    "absolute-link",
                    "standalone",
                ] {
                    let cache = TempDir::new()?;
                    let metadata: &[(&str, &[u8])] =
                        &[("config.json", b"{}"), ("tokenizer.json", b"{}")];
                    let (temp, snapshot) = stage(cache.path(), "aaa", metadata);
                    fs::write(snapshot.join("cached.safetensors"), weights)?;
                    fs::write(snapshot.join("replacement.safetensors"), weights)?;
                    fs::write(
                        snapshot.join("empty-part.safetensors"),
                        EMPTY_SAFETENSORS_FIXTURE,
                    )?;
                    fs::write(snapshot.join("pytorch_model.bin"), b"alternate weights")?;
                    let original = br#"{"weight_map":{"w":"cached.safetensors"}}"#;
                    fs::write(snapshot.join(index), original)?;
                    let live = publish_hf_snapshot(
                        &temp,
                        cache.path(),
                        STREAM_REPO,
                        &snapshot,
                        None,
                        false,
                        None,
                    )?;
                    assert!(stream_index_complete(&live, index)?);
                    let reference = cache.path().join(STREAM_REPO).join("refs/main");
                    let old_ref = fs::read(&reference)?;
                    let incoming = if replacement == "unreadable-old" {
                        use std::os::unix::fs::PermissionsExt as _;
                        fs::set_permissions(live.join(index), fs::Permissions::from_mode(0o000))?;
                        "replacement.safetensors"
                    } else if replacement == "standalone" {
                        "missing.safetensors"
                    } else if replacement == "absolute-link" {
                        let shard = live.join("cached.safetensors");
                        let payload = live.join("payload.data");
                        fs::rename(&shard, &payload)?;
                        std::os::unix::fs::symlink(&payload, &shard)?;
                        "cached.safetensors"
                    } else {
                        replacement
                    };
                    let (temp, snapshot) = stage(cache.path(), "aaa", metadata);
                    if !ignore_weights {
                        fs::write(snapshot.join("pytorch_model.bin"), b"alternate weights")?;
                    }
                    if replacement == "standalone" {
                        fs::write(snapshot.join("model.safetensors"), weights)?;
                    }
                    if replacement == "absolute-link" {
                        fs::write(snapshot.join("payload.data"), b"short")?;
                    } else {
                        fs::write(
                            snapshot.join(index),
                            serde_json::to_vec(&serde_json::json!({"weight_map":{"w":incoming}}))?,
                        )?;
                    }
                    let result = publish_hf_snapshot(
                        &temp,
                        cache.path(),
                        STREAM_REPO,
                        &snapshot,
                        None,
                        ignore_weights,
                        None,
                    );
                    if matches!(replacement, "missing.safetensors" | "absolute-link") {
                        assert!(
                            format!("{:#}", result.unwrap_err())
                                .contains("Staged canonical safetensors index is incomplete")
                        );
                        assert_eq!(fs::read(live.join(index))?, original);
                    } else {
                        assert_eq!(result?, live);
                    }
                    assert!(replacement == "standalone" || stream_index_complete(&live, index)?);
                    assert_eq!(fs::read(live.join("cached.safetensors"))?, weights);
                    assert_eq!(
                        fs::read(live.join("empty-part.safetensors"))?,
                        EMPTY_SAFETENSORS_FIXTURE
                    );
                    assert_eq!(fs::read(&reference)?, old_ref);
                }
            }
        }
        Ok(())
    }

    #[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
    #[test]
    fn merges_preserve_complete_pytorch_index() -> anyhow::Result<()> {
        use std::os::unix::fs::PermissionsExt as _;
        let index = "pytorch_model.bin.index.json";
        for ignore_weights in [true, false] {
            for (old_complete, incoming, reject) in [
                (true, "missing.bin", true),
                (true, "replacement.bin", false),
                (false, "replacement.bin", false),
                (true, "unreadable-shard", true),
                (true, "unreadable-old", false),
            ] {
                let cache = TempDir::new()?;
                let original = serde_json::to_vec(&serde_json::json!({
                    "weight_map":{"a":if old_complete {"cached.bin"} else {"missing.bin"},"b":"cached.bin"}
                }))?;
                let (old, old_path) = stage(
                    cache.path(),
                    "aaa",
                    &[
                        ("config.json", b"{}"),
                        ("tokenizer.json", b"{}"),
                        ("model.safetensors", SAFETENSORS_FIXTURE),
                        ("cached.bin", b"original"),
                        ("replacement.bin", b"replacement"),
                        (index, &original),
                    ],
                );
                let live = publish_hf_snapshot(
                    &old,
                    cache.path(),
                    STREAM_REPO,
                    &old_path,
                    None,
                    false,
                    None,
                )?;
                if incoming == "unreadable-old" {
                    fs::set_permissions(live.join(index), fs::Permissions::from_mode(0o000))?;
                    if fs::File::open(live.join(index)).is_ok() {
                        continue;
                    }
                }
                let (temp, snapshot) = stage(
                    cache.path(),
                    "aaa",
                    &[("config.json", b"{}"), ("tokenizer.json", b"{}")],
                );
                fs::write(snapshot.join("model.safetensors"), SAFETENSORS_FIXTURE)?;
                let target = match incoming {
                    "unreadable-shard" => "private.bin",
                    "unreadable-old" => "replacement.bin",
                    _ => incoming,
                };
                fs::write(
                    snapshot.join(index),
                    serde_json::to_vec(&serde_json::json!({
                        "weight_map":{"a":target,"b":target}
                    }))?,
                )?;
                if incoming == "unreadable-shard" {
                    fs::write(snapshot.join(target), b"private weights")?;
                    fs::set_permissions(snapshot.join(target), fs::Permissions::from_mode(0o000))?;
                    if fs::File::open(snapshot.join(target)).is_ok() {
                        continue;
                    }
                }
                let result = publish_hf_snapshot(
                    &temp,
                    cache.path(),
                    STREAM_REPO,
                    &snapshot,
                    Some("aaa"),
                    ignore_weights,
                    None,
                );
                if reject {
                    let error = result.unwrap_err();
                    if incoming == "unreadable-shard" {
                        assert_eq!(
                            error
                                .downcast_ref::<std::io::Error>()
                                .unwrap()
                                .raw_os_error(),
                            Some(libc::EACCES)
                        );
                    } else {
                        assert!(format!("{error:#}").contains("Staged PyTorch index"));
                    }
                    assert_eq!(fs::read(live.join(index))?, original);
                } else {
                    assert_eq!(result?, live);
                    assert!(stream_index_complete(&live, index)?);
                }
                assert_eq!(fs::read(live.join("cached.bin"))?, b"original");
                assert_eq!(
                    fs::read(live.join("model.safetensors"))?,
                    SAFETENSORS_FIXTURE
                );
                assert_eq!(
                    fs::read(cache.path().join(STREAM_REPO).join("refs/main"))?,
                    b"aaa"
                );
            }
        }
        Ok(())
    }

    #[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
    #[test]
    fn incoming_onnx_sidecar_preserves_live_standalone_safetensors() -> anyhow::Result<()> {
        let raw = 1.25_f32.to_le_bytes();
        for (old, incoming, reject) in [
            (None, raw.as_slice(), false),
            (Some(SAFETENSORS_FIXTURE), raw.as_slice(), true),
            (Some(ZERO_SAFETENSORS_FIXTURE), raw.as_slice(), true),
            (Some(raw.as_slice()), raw.as_slice(), false),
            (Some(SAFETENSORS_FIXTURE), SAFETENSORS_FIXTURE, false),
        ] {
            let cache = TempDir::new()?;
            // The download is staged before a second writer publishes the live checkpoint.
            let (temp, snapshot) = stage(
                cache.path(),
                "aaa",
                &[
                    ("config.json", b"{}"),
                    ("tokenizer.json", b"{}"),
                    ("model.onnx", EXTERNAL_ONNX_FIXTURE),
                    ("model.safetensors", incoming),
                ],
            );
            let live = cache.path().join(STREAM_REPO).join("snapshots/aaa");
            if let Some(weights) = old {
                fs::create_dir_all(&live)?;
                fs::write(live.join("model.safetensors"), weights)?;
            }
            let result = publish_hf_snapshot(
                &temp,
                cache.path(),
                STREAM_REPO,
                &snapshot,
                Some("aaa"),
                false,
                None,
            );
            if reject {
                assert!(
                    format!("{:#}", result.unwrap_err()).contains("safetensors file is incomplete")
                );
                assert_eq!(fs::read(live.join("model.safetensors"))?, old.unwrap());
                assert!(!live.join("model.onnx").exists());
                assert!(!cache.path().join(STREAM_REPO).join("refs/main").exists());
            } else {
                assert_eq!(result?, live);
                assert_eq!(fs::read(live.join("model.safetensors"))?, incoming);
                assert!(onnx::external_data_complete(&live.join("model.onnx"))?);
            }
        }
        Ok(())
    }

    #[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
    #[test]
    fn merges_preserve_complete_gguf() -> anyhow::Result<()> {
        use std::os::unix::fs::{MetadataExt as _, PermissionsExt as _};
        let valid = gguf_fixture(None, None);
        let short_payload = &valid[..valid.len() - 1];
        let mut replacement = valid.clone();
        *replacement.last_mut().unwrap() = 1;
        let mut future = valid.clone();
        future[4..8].copy_from_slice(&4_u32.to_le_bytes());
        let adapter = gguf_fixture(None, Some("adapter"));
        let empty = gguf_tensorless_fixture();
        use gguf_rs_lib::prelude::{
            GGUFBuilder,
            MetadataValue::{I32, U16},
        };
        let part = |index| {
            GGUFBuilder::new()
                .add_metadata("split.no", U16(index))
                .add_metadata("split.count", U16(2))
                .add_metadata("split.tensors.count", I32(1))
        };
        let (mut empty_split, _) = part(0).build_to_bytes()?;
        empty_split.resize(empty_split.len().next_multiple_of(32), 0);
        let (last_split, _) = part(1)
            .add_f32_tensor("w", vec![1], vec![1.0])?
            .build_to_bytes()?;
        let (wrong_ordinal, _) = part(0)
            .add_f32_tensor("w", vec![1], vec![1.0])?
            .build_to_bytes()?;
        let (extra_tensors, _) = part(1)
            .add_f32_tensor("w", vec![1], vec![1.0])?
            .add_f32_tensor("extra", vec![1], vec![2.0])?
            .build_to_bytes()?;
        for (name, payload) in [
            ("model.gguf", valid.as_slice()),
            ("model-00002-of-00002.gguf", last_split.as_slice()),
        ] {
            let cache = TempDir::new()?;
            let live = cache.path().join(STREAM_REPO).join("snapshots/aaa");
            fs::create_dir_all(&live)?;
            if name != "model.gguf" {
                fs::write(live.join("model-00001-of-00002.gguf"), &empty_split)?;
            }
            for file in ["payload.data", "model.safetensors"] {
                let target = live.join(file);
                fs::write(&target, payload)?;
                std::os::unix::fs::symlink(&target, live.join(name))?;
                let (staging, path) = stage(
                    cache.path(),
                    "aaa",
                    &[("config.json", b"{}"), ("tokenizer.json", b"{}")],
                );
                if file == "model.safetensors" {
                    // A complete index would normally remove the unusable native checkpoint.
                    fs::write(
                        path.join("model.safetensors.index.json"),
                        br#"{"weight_map":{"w":"part.safetensors"}}"#,
                    )?;
                    fs::write(path.join("part.safetensors"), SAFETENSORS_FIXTURE)?;
                } else {
                    fs::write(path.join("model.safetensors"), SAFETENSORS_FIXTURE)?;
                    fs::write(path.join(file), &payload[..payload.len() - 1])?;
                }
                let err = publish_hf_snapshot(
                    &staging,
                    cache.path(),
                    STREAM_REPO,
                    &path,
                    Some("aaa"),
                    false,
                    None,
                )
                .unwrap_err();
                assert!(err.to_string().contains("Staged GGUF"), "{err:#}");
                assert_eq!(fs::read(live.join(name))?, payload);
                fs::remove_file(live.join(name))?;
            }
        }
        let missing_group = gguf_fixture(Some(2), None);
        let mut unexpected = Vec::new();
        for ignore_weights in [true, false] {
            for (label, name, old, incoming, unreadable, reject) in [
                (
                    "short-prefix",
                    "model.gguf",
                    valid.as_slice(),
                    b"x".as_slice(),
                    false,
                    true,
                ),
                (
                    "short-header",
                    "model.gguf",
                    valid.as_slice(),
                    &valid[..9],
                    false,
                    true,
                ),
                (
                    "short-payload",
                    "model.gguf",
                    valid.as_slice(),
                    short_payload,
                    false,
                    true,
                ),
                (
                    "complete",
                    "model.gguf",
                    valid.as_slice(),
                    replacement.as_slice(),
                    false,
                    false,
                ),
                (
                    "tensorless",
                    "model.gguf",
                    valid.as_slice(),
                    empty.as_slice(),
                    false,
                    true,
                ),
                (
                    "incomplete-split-as-standalone",
                    "model.gguf",
                    valid.as_slice(),
                    missing_group.as_slice(),
                    false,
                    true,
                ),
                (
                    "empty-first-part",
                    "model-00001-of-00002.gguf",
                    empty_split.as_slice(),
                    empty_split.as_slice(),
                    false,
                    false,
                ),
                (
                    "wrong-split-ordinal",
                    "model-00001-of-00002.gguf",
                    empty_split.as_slice(),
                    empty_split.as_slice(),
                    false,
                    true,
                ),
                (
                    "future-first-short-later",
                    "model-00001-of-00002.gguf",
                    empty_split.as_slice(),
                    future.as_slice(),
                    false,
                    true,
                ),
                (
                    "future-first-valid-later",
                    "model-00001-of-00002.gguf",
                    empty_split.as_slice(),
                    future.as_slice(),
                    false,
                    false,
                ),
                (
                    "future-first-empty-later",
                    "model-00001-of-00002.gguf",
                    empty_split.as_slice(),
                    future.as_slice(),
                    false,
                    false,
                ),
                (
                    "future-first-extra-tensors",
                    "model-00001-of-00002.gguf",
                    empty_split.as_slice(),
                    future.as_slice(),
                    false,
                    true,
                ),
                (
                    "known-extra-tensors",
                    "model-00001-of-00002.gguf",
                    empty_split.as_slice(),
                    empty_split.as_slice(),
                    false,
                    true,
                ),
                (
                    "future-version",
                    "model.gguf",
                    valid.as_slice(),
                    future.as_slice(),
                    false,
                    false,
                ),
                (
                    "future-prefix",
                    "model.gguf",
                    valid.as_slice(),
                    b"GGUF\x04\0\0\0".as_slice(),
                    false,
                    false,
                ),
                (
                    "BE-prefix",
                    "model.gguf",
                    valid.as_slice(),
                    b"GGUF\0\0\0\x03".as_slice(),
                    false,
                    false,
                ),
                (
                    "opaque",
                    "model.gguf",
                    valid.as_slice(),
                    b"opaque-future-export".as_slice(),
                    false,
                    false,
                ),
                (
                    "adapter",
                    "model.gguf",
                    valid.as_slice(),
                    adapter.as_slice(),
                    false,
                    true,
                ),
                (
                    "old-bad-repair",
                    "model.gguf",
                    b"x".as_slice(),
                    valid.as_slice(),
                    false,
                    false,
                ),
                (
                    "old-short-repair",
                    "model.gguf",
                    short_payload,
                    valid.as_slice(),
                    false,
                    false,
                ),
                (
                    "old-EACCES",
                    "model.gguf",
                    valid.as_slice(),
                    b"x".as_slice(),
                    true,
                    false,
                ),
                (
                    "old-incomplete-split",
                    "model-00001-of-00002.gguf",
                    missing_group.as_slice(),
                    b"x".as_slice(),
                    false,
                    false,
                ),
            ] {
                let cache = TempDir::new()?;
                let repo = cache.path().join(STREAM_REPO);
                let live = repo.join("snapshots/aaa");
                fs::create_dir_all(&live)?;
                fs::write(live.join("config.json"), b"{}")?;
                fs::write(live.join("tokenizer.json"), b"{}")?;
                fs::write(
                    live.join("pytorch_model.bin"),
                    b"retained alternate weights",
                )?;
                fs::write(live.join(name), old)?;
                let second_part = "model-00002-of-00002.gguf";
                if matches!(
                    label,
                    "empty-first-part" | "wrong-split-ordinal" | "known-extra-tensors"
                ) || label.starts_with("future-first-")
                {
                    fs::write(live.join(second_part), &last_split)?;
                    assert!(gguf_weights_complete(&live, name, None)?);
                }
                if unreadable {
                    fs::set_permissions(live.join(name), fs::Permissions::from_mode(0o000))?;
                    if fs::File::open(live.join(name)).is_ok() {
                        continue;
                    }
                }
                fs::create_dir(repo.join("refs"))?;
                let reference = repo.join("refs/main");
                fs::write(&reference, b"aaa\n")?;
                let directory_inode = live.metadata()?.ino();
                let weight_inode = live.join(name).symlink_metadata()?.ino();
                let (staging, snapshot) = stage(
                    cache.path(),
                    "aaa",
                    &[
                        ("config.json", b"{}"),
                        ("tokenizer.json", b"{}"),
                        (name, incoming),
                    ],
                );
                if label == "wrong-split-ordinal" {
                    fs::write(snapshot.join(second_part), &wrong_ordinal)?;
                }
                match label {
                    "future-first-extra-tensors" | "known-extra-tensors" => {
                        fs::write(snapshot.join(second_part), &extra_tensors)?;
                    }
                    "future-first-short-later" => fs::write(
                        snapshot.join(second_part),
                        &last_split[..last_split.len() - 1],
                    )?,
                    "future-first-valid-later" => {
                        fs::write(snapshot.join(second_part), &last_split)?
                    }
                    "future-first-empty-later" => {
                        let (mut bytes, _) = part(1).build_to_bytes()?;
                        bytes.resize(bytes.len().next_multiple_of(32), 0);
                        fs::write(snapshot.join(second_part), bytes)?;
                    }
                    _ => {}
                }
                if !ignore_weights {
                    fs::write(snapshot.join("model.safetensors"), SAFETENSORS_FIXTURE)?;
                }
                let result = publish_hf_snapshot(
                    &staging,
                    cache.path(),
                    STREAM_REPO,
                    &snapshot,
                    Some("aaa"),
                    ignore_weights,
                    None,
                );
                if result.is_err() != reject {
                    unexpected.push((ignore_weights, label));
                    continue;
                }
                if reject {
                    let error = result.unwrap_err().to_string();
                    if label == "wrong-split-ordinal"
                        || label == "future-first-short-later"
                        || label.ends_with("extra-tensors")
                    {
                        assert!(error.contains("Staged GGUF split group"), "{error:#}");
                        assert_eq!(fs::read(live.join(second_part))?, last_split);
                    } else {
                        assert!(error.contains("Staged GGUF file"), "{error:#}");
                        let path = live.join(name);
                        let mut reader = open_gguf(&path)?.unwrap();
                        assert_eq!(reader.read_all_tensors()?.len(), 1, "{label}");
                    }
                    assert_eq!(live.metadata()?.ino(), directory_inode, "{label}");
                    assert_eq!(
                        live.join(name).symlink_metadata()?.ino(),
                        weight_inode,
                        "{label}"
                    );
                    assert_eq!(fs::read(live.join(name))?, old, "{label}");
                } else {
                    assert_eq!(result?, live, "{label}");
                    assert_eq!(fs::read(live.join(name))?, incoming, "{label}");
                }
                assert_eq!(fs::read(&reference)?, b"aaa\n", "{label}");
                assert_eq!(
                    fs::read(live.join("pytorch_model.bin"))?,
                    b"retained alternate weights",
                    "{label}"
                );
            }
        }
        assert!(
            unexpected.is_empty(),
            "GGUF publication mismatches: {unexpected:?}"
        );
        Ok(())
    }

    #[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
    #[test]
    fn full_stream_preserves_complete_native_safetensors() -> anyhow::Result<()> {
        use std::os::unix::fs::MetadataExt as _;
        let truncated = &SAFETENSORS_FIXTURE[..SAFETENSORS_FIXTURE.len() - 1];
        let header_truncated = &SAFETENSORS_FIXTURE[..9];
        let oversized = 100_000_001u64.to_le_bytes();
        let header = br#"{"w":"#;
        let mut json_eof = (header.len() as u64).to_le_bytes().to_vec();
        json_eof.extend_from_slice(header);
        let header = br#"{"w":{"dtype":"FUTURE_DTYPE","shape":[1],"data_offsets":[0,4]}}"#;
        let mut unknown = (header.len() as u64).to_le_bytes().to_vec();
        unknown.extend_from_slice(header);
        unknown.extend_from_slice(&[0; 4]);
        let header = br#"{"w":{"dtype":"F32","shape":[2],"data_offsets":[0,4]}}"#;
        let mut invalid = (header.len() as u64).to_le_bytes().to_vec();
        invalid.extend_from_slice(header);
        invalid.extend_from_slice(&[0; 4]);
        assert!(safetensors::SafeTensors::deserialize(&invalid).is_err());
        assert!(safetensors::SafeTensors::deserialize(SAFETENSORS_FIXTURE).is_ok());
        for (old, incoming, ignore_weights, reject) in [
            (SAFETENSORS_FIXTURE, invalid.as_slice(), false, true),
            (SAFETENSORS_FIXTURE, json_eof.as_slice(), false, true),
            (invalid.as_slice(), SAFETENSORS_FIXTURE, false, false),
            (SAFETENSORS_FIXTURE, truncated, false, true),
            (SAFETENSORS_FIXTURE, b"x".as_slice(), false, true),
            (SAFETENSORS_FIXTURE, header_truncated, false, true),
            (SAFETENSORS_FIXTURE, &oversized, false, true),
            (SAFETENSORS_FIXTURE, SAFETENSORS_V_FIXTURE, false, false),
            (SAFETENSORS_FIXTURE, unknown.as_slice(), false, false),
            (SAFETENSORS_FIXTURE, ZERO_SAFETENSORS_FIXTURE, false, false),
            (SAFETENSORS_FIXTURE, EMPTY_SAFETENSORS_FIXTURE, false, true),
            (
                ZERO_SAFETENSORS_FIXTURE,
                EMPTY_SAFETENSORS_FIXTURE,
                false,
                true,
            ),
            (
                EMPTY_SAFETENSORS_FIXTURE,
                EMPTY_SAFETENSORS_FIXTURE,
                false,
                false,
            ),
            (EMPTY_SAFETENSORS_FIXTURE, SAFETENSORS_FIXTURE, false, false),
            (truncated, SAFETENSORS_FIXTURE, false, false),
            (truncated, truncated, false, false),
            (SAFETENSORS_FIXTURE, truncated, true, false),
        ] {
            let cache = TempDir::new()?;
            let repo = cache.path().join(STREAM_REPO);
            let live = repo.join("snapshots/aaa");
            fs::create_dir_all(&live)?;
            fs::write(live.join("consolidated.safetensors"), old)?;
            fs::create_dir(repo.join("refs"))?;
            let reference = repo.join("refs/main");
            fs::write(&reference, b"aaa\n")?;
            let inode = live.metadata()?.ino();
            let gguf = gguf_fixture(None, None);
            let (staging, snapshot) = stage(
                cache.path(),
                "aaa",
                &[
                    ("config.json", b"{}"),
                    ("tokenizer.json", b"{}"),
                    ("consolidated.safetensors", incoming),
                    ("model.gguf", &gguf),
                ],
            );
            if incoming == oversized {
                fs::OpenOptions::new()
                    .write(true)
                    .open(snapshot.join("consolidated.safetensors"))?
                    .set_len(100_000_009)?;
            }
            let result = publish_hf_snapshot(
                &staging,
                cache.path(),
                STREAM_REPO,
                &snapshot,
                Some("aaa"),
                ignore_weights,
                None,
            );
            if reject {
                assert!(format!("{:#}", result.unwrap_err()).contains("native safetensors"));
                assert_eq!(live.metadata()?.ino(), inode);
                assert_eq!(fs::read(live.join("consolidated.safetensors"))?, old);
                assert_eq!(fs::read(&reference)?, b"aaa\n");
                assert!(safetensors::SafeTensors::deserialize(old).is_ok());
            } else {
                assert_eq!(result?, live);
                assert_eq!(fs::read(live.join("consolidated.safetensors"))?, incoming);
            }
        }
        Ok(())
    }

    #[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
    #[test]
    fn indexed_stream_replaces_only_corrupt_standalone_safetensors() -> anyhow::Result<()> {
        let metadata: &[(&str, &[u8])] = &[("config.json", b"{}"), ("tokenizer.json", b"{}")];
        let index = "model.safetensors.index.json";
        let checkpoint = "model.safetensors";
        let header = br#"{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
        let mut valid = (header.len() as u64).to_le_bytes().to_vec();
        valid.extend_from_slice(header);
        valid.extend_from_slice(&1.0f32.to_le_bytes());
        for (existing, corrupt) in [
            (b"".as_slice(), true),
            (b"x", true),
            (&valid[..valid.len() - 1], true),
            (EMPTY_SAFETENSORS_FIXTURE, true),
            (ZERO_SAFETENSORS_FIXTURE, false),
            (valid.as_slice(), false),
        ] {
            let cache = TempDir::new()?;
            let root = cache.path();
            let (staging, path) = stage(root, "aaa", metadata);
            fs::write(path.join(checkpoint), existing)?;
            fs::create_dir(path.join("local"))?;
            fs::write(path.join("local").join(checkpoint), [])?;
            let live = publish_hf_snapshot(&staging, root, STREAM_REPO, &path, None, true, None)?;

            let (staging, path) = stage(root, "aaa", metadata);
            let shard = "model-00001-of-00001.safetensors";
            fs::write(path.join(shard), &valid)?;
            fs::write(
                path.join(index),
                serde_json::to_vec(&serde_json::json!({"weight_map":{"w":shard}}))?,
            )?;
            publish_hf_snapshot(&staging, root, STREAM_REPO, &path, None, false, None)?;
            assert!(stream_index_complete(&live, index)?);
            assert!(live.join("local").join(checkpoint).is_file());
            if corrupt {
                assert!(!live.join(checkpoint).exists());
            } else {
                assert_eq!(fs::read(live.join(checkpoint))?, existing);
            }
        }
        Ok(())
    }

    #[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
    #[test]
    fn retained_weight_link_checks_replacement_before_exchange() -> anyhow::Result<()> {
        use std::os::unix::fs::symlink;
        let cache = TempDir::new()?;
        let root = cache.path();
        let live = root.join(STREAM_REPO).join("snapshots/aaa");
        fs::create_dir_all(&live)?;
        fs::write(live.join("config.json"), b"{}")?;
        fs::write(live.join("tokenizer.json"), b"{}")?;
        let target = live.join("payload.data");
        fs::write(&target, b"old")?;
        let link = live.join("model.tflite");
        symlink(&target, &link)?;
        let (temp, path) = stage(
            root,
            "aaa",
            &[
                ("config.json", b"{}"),
                ("tokenizer.json", b"{}"),
                ("payload.data", b""),
            ],
        );
        let update = publish_hf_snapshot(&temp, root, STREAM_REPO, &path, Some("aaa"), true, None);
        assert!(update.is_err());
        assert_eq!(fs::read(&link)?, b"old");

        fs::remove_file(link)?;
        let gguf = gguf_fixture(None, None);
        fs::write(&target, &gguf[..gguf.len() - 1])?;
        let link = live.join("model.gguf");
        symlink(&target, &link)?;
        let (temp, path) = stage(root, "aaa", &[("payload.data", &gguf)]);
        publish_hf_snapshot(&temp, root, STREAM_REPO, &path, Some("aaa"), false, None)?;
        assert_eq!(fs::read_link(&link)?, target);
        assert_eq!(fs::read(link)?, gguf);

        let weight = "model.safetensors";
        symlink(weight, live.join(weight))?;
        let (temp, path) = stage(root, "aaa", &[(weight, SAFETENSORS_FIXTURE)]);
        publish_hf_snapshot(&temp, root, STREAM_REPO, &path, Some("aaa"), false, None)?;
        assert_eq!(fs::read(live.join(weight))?, SAFETENSORS_FIXTURE);
        Ok(())
    }

    #[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
    #[test]
    fn confirmed_stream_repairs_a_retained_index_link() -> anyhow::Result<()> {
        let cache = TempDir::new()?;
        let root = cache.path();
        let live = root.join(STREAM_REPO).join("snapshots/aaa");
        fs::create_dir_all(&live)?;
        let index = "model.safetensors.index.json";
        let target = live.join("index.data");
        fs::write(&target, br#"{"weight_map":{"w":"missing.safetensors"}}"#)?;
        std::os::unix::fs::symlink(&target, live.join(index))?;
        let (temp, snapshot) = stage(
            root,
            "aaa",
            &[
                ("config.json", b"{}"),
                ("tokenizer.json", b"{}"),
                ("index.data", br#"{"weight_map":{"w":"part.safetensors"}}"#),
                ("part.safetensors", SAFETENSORS_FIXTURE),
            ],
        );
        publish_hf_snapshot(
            &temp,
            root,
            STREAM_REPO,
            &snapshot,
            Some("aaa"),
            false,
            None,
        )?;
        assert!(stream_index_complete(&live, index)?);
        Ok(())
    }

    #[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
    #[test]
    fn full_stream_can_complete_the_confirmed_revision() -> anyhow::Result<()> {
        let index = "model.safetensors.index.json";
        let first = "model-00001-of-00002.safetensors";
        let second = "model-00002-of-00002.safetensors";
        for (previous, resolved, complete) in [
            (Some("aaa"), Some("aaa"), true),
            (Some("aaa"), None, false),
            (Some("bbb"), Some("aaa"), false),
            (None, Some("aaa"), false),
        ] {
            let cache = TempDir::new()?;
            let root = cache.path();
            let repo = root.join(STREAM_REPO);
            if let Some(revision) = previous {
                let prior = repo.join("snapshots").join(revision);
                fs::create_dir_all(&prior)?;
                fs::write(prior.join(second), SAFETENSORS_V_FIXTURE)?;
            }
            let (temp, snapshot) = stage(
                root,
                "aaa",
                &[
                    ("config.json", b"{}"),
                    ("tokenizer.json", b"{}"),
                    (first, SAFETENSORS_FIXTURE),
                ],
            );
            fs::write(
                snapshot.join(index),
                serde_json::to_vec(&serde_json::json!({"weight_map":{"w":first,"v":second}}))?,
            )?;
            let result =
                publish_hf_snapshot(&temp, root, STREAM_REPO, &snapshot, resolved, false, None);
            assert_eq!(result.is_ok(), complete, "{result:?}");
            assert_eq!(repo.join("refs/main").is_file(), complete);
            if let Ok(path) = result {
                assert!(stream_index_complete(&path, index)?);
            }
        }
        Ok(())
    }

    #[test]
    fn canonical_safetensors_accept_whitespace_with_exact_payload() -> anyhow::Result<()> {
        let dir = TempDir::new()?;
        let path = dir.path().join("model.safetensors");
        let json = br#"{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
        for whitespace in [b"".as_slice(), b" ", b"\n\t"] {
            let header = [whitespace, json].concat();
            for payload in [3, 4, 5] {
                let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
                bytes.extend_from_slice(&header);
                bytes.resize(bytes.len() + payload, 0);
                fs::write(&path, bytes)?;
                assert_eq!(hf_safetensors_ready(dir.path())?, payload == 4);
            }
        }
        Ok(())
    }

    const EXTERNAL_ONNX_FIXTURE: &[u8] = b"\x08\x09:[\x12\x12one-external-float*.\x08\x01\x10\x01B\x07weightsj\x1d\x0a\x08location\x12\x11model.safetensorsp\x01b\x15\x0a\x07weights\x12\x0a\x0a\x08\x08\x01\x12\x04\x0a\x02\x08\x01B\x02\x10\x0d";

    const NONCANONICAL_ONNX_FIXTURE: &[u8] = b"\x08\x09:?\x12\x08external*\x22\x08\x01\x10\x01B\x01wj\x17\x0a\x08location\x12\x0bweights.binp\x01b\x0f\x0a\x01w\x12\x0a\x0a\x08\x08\x01\x12\x04\x0a\x02\x08\x01B\x02\x10\x0d";

    const LARGER_EXTERNAL_ONNX_FIXTURE: &[u8] = b"\x08\x09:B\x12\x0breplacement*\x22\x08\x02\x10\x01B\x01wj\x17\x0a\x08location\x12\x0bweights.binp\x01b\x0f\x0a\x01w\x12\x0a\x0a\x08\x08\x01\x12\x04\x0a\x02\x08\x02B\x02\x10\x0d";

    const ANCESTOR_FILE_ONNX_FIXTURE: &[u8] = b"\x08\x09:K\x12\x08external*.\x08\x01\x10\x01B\x01wj#\x0a\x08location\x12\x17config.json/weights.binp\x01b\x0f\x0a\x01w\x12\x0a\x0a\x08\x08\x01\x12\x04\x0a\x02\x08\x01B\x02\x10\x0d";

    const LOOP_EXTERNAL_ONNX_FIXTURE: &[u8] = b"\x08\x09:D\x12\x08external*'\x08\x01\x10\x01B\x01wj\x1c\x0a\x08location\x12\x10loop/weights.binp\x01b\x0f\x0a\x01w\x12\x0a\x0a\x08\x08\x01\x12\x04\x0a\x02\x08\x01B\x02\x10\x0d";

    const INLINE_ONNX_FIXTURE: &[u8] = b"\x08\x09:@\x12\x12one-external-float*\x13\x08\x01\x10\x01B\x07weightsJ\x04\x00\x00\xa0?b\x15\x0a\x07weights\x12\x0a\x0a\x08\x08\x01\x12\x04\x0a\x02\x08\x01B\x02\x10\x0d";

    #[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
    #[test]
    fn preserved_onnx_sidecar_rejects_standalone_replacement() -> anyhow::Result<()> {
        let raw = 1.25_f32.to_le_bytes();
        let mut stale_inline = INLINE_ONNX_FIXTURE.to_vec();
        let initializer = stale_inline
            .windows(2)
            .position(|field| field == b"*\x13")
            .unwrap();
        let stale_location = b"j\x1d\x0a\x08location\x12\x11model.safetensors";
        stale_inline[3] += stale_location.len() as u8; // graph size
        stale_inline[initializer + 1] += stale_location.len() as u8;
        let end = initializer + 2 + 0x13;
        stale_inline.splice(end..end, stale_location.iter().copied());
        for (old_graph, new_graph, other_graph, replacement, conflict) in [
            (
                EXTERNAL_ONNX_FIXTURE,
                None,
                false,
                SAFETENSORS_FIXTURE,
                true,
            ),
            (INLINE_ONNX_FIXTURE, None, false, SAFETENSORS_FIXTURE, false),
            (&stale_inline, None, false, SAFETENSORS_FIXTURE, false),
            (&stale_inline, None, true, SAFETENSORS_FIXTURE, true),
            (
                EXTERNAL_ONNX_FIXTURE,
                Some(INLINE_ONNX_FIXTURE),
                false,
                SAFETENSORS_FIXTURE,
                false,
            ),
            (
                EXTERNAL_ONNX_FIXTURE,
                Some(INLINE_ONNX_FIXTURE),
                true,
                SAFETENSORS_FIXTURE,
                true,
            ),
            (EXTERNAL_ONNX_FIXTURE, None, false, raw.as_slice(), false),
        ] {
            let cache = TempDir::new()?;
            let live = cache.path().join(STREAM_REPO).join("snapshots/aaa");
            fs::create_dir_all(&live)?;
            fs::write(live.join("model.onnx"), old_graph)?;
            fs::write(live.join("model.safetensors"), raw)?;
            if other_graph {
                fs::write(live.join("other.onnx"), EXTERNAL_ONNX_FIXTURE)?;
            }
            let (staging, snapshot) = stage(
                cache.path(),
                "aaa",
                &[
                    ("config.json", b"{}"),
                    ("tokenizer.json", b"{}"),
                    ("model.safetensors", replacement),
                ],
            );
            if let Some(graph) = new_graph {
                fs::write(snapshot.join("model.onnx"), graph)?;
            }
            let result = publish_hf_snapshot(
                &staging,
                cache.path(),
                STREAM_REPO,
                &snapshot,
                Some("aaa"),
                false,
                None,
            );
            if conflict {
                assert!(result.unwrap_err().is::<SnapshotSidecarConflict>());
                assert_eq!(fs::read(live.join("model.onnx"))?, old_graph);
                assert_eq!(fs::read(live.join("model.safetensors"))?, raw);
                assert!(!cache.path().join(STREAM_REPO).join("refs/main").exists());
            } else {
                assert_eq!(result?, live);
                assert_eq!(fs::read(live.join("model.safetensors"))?, replacement);
                assert!(onnx::external_data_complete(&live.join("model.onnx"))?);
            }
        }
        Ok(())
    }

    #[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
    #[test]
    fn stream_repairs_checkpoint_link_below_regular_file() -> anyhow::Result<()> {
        let cache = TempDir::new()?;
        let live = cache.path().join(STREAM_REPO).join("snapshots/aaa");
        fs::create_dir_all(&live)?;
        fs::write(live.join("file"), b"retained")?;
        std::os::unix::fs::symlink("file/part", live.join("model.safetensors"))?;
        let (staging, snapshot) = stage(
            cache.path(),
            "aaa",
            &[
                ("config.json", b"{}"),
                ("tokenizer.json", b"{}"),
                ("model.safetensors", SAFETENSORS_FIXTURE),
            ],
        );
        publish_hf_snapshot(
            &staging,
            cache.path(),
            STREAM_REPO,
            &snapshot,
            Some("aaa"),
            false,
            None,
        )?;
        assert_eq!(
            fs::read(live.join("model.safetensors"))?,
            SAFETENSORS_FIXTURE
        );
        assert_eq!(fs::read(live.join("file"))?, b"retained");
        Ok(())
    }

    #[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
    #[test]
    fn filtered_merge_checks_retained_tokenizer_target() -> anyhow::Result<()> {
        let cache = TempDir::new()?;
        let root = cache.path();
        let live = root.join(STREAM_REPO).join("snapshots/aaa");
        fs::create_dir_all(&live)?;
        fs::write(live.join("config.json"), b"{}")?;
        fs::write(live.join("model.safetensors"), SAFETENSORS_FIXTURE)?;
        let target = live.join("tokenizer.data");
        fs::write(&target, b"{")?;
        std::os::unix::fs::symlink(&target, live.join("tokenizer.json"))?;
        std::os::unix::fs::symlink(&target, live.join("spm.model"))?;
        let name = "generation_config.json";
        let (staging, snapshot) = stage(root, "aaa", &[(name, b"{}")]);
        publish_hf_snapshot(
            &staging,
            root,
            STREAM_REPO,
            &snapshot,
            Some("aaa"),
            true,
            Some(&move |dir, _| dir.join(name).is_file()),
        )?;
        assert_eq!(fs::read(live.join(name))?, b"{}");
        assert_eq!(fs::read(&target)?, b"{");
        assert!(!root.join(STREAM_REPO).join("refs/main").exists());

        fs::write(&target, b"{}")?;
        for (payload, fallback) in [
            (b"".as_slice(), false),
            (b"{", false),
            (b"{ }", false),
            (b"", true),
        ] {
            let (staging, snapshot) = stage(root, "aaa", &[("tokenizer.data", payload)]);
            if fallback {
                fs::write(snapshot.join("vocab.txt"), b"hello")?;
            }
            let result = publish_hf_snapshot(
                &staging,
                root,
                STREAM_REPO,
                &snapshot,
                Some("aaa"),
                true,
                Some(&|dir, _| dir.join("tokenizer.data").is_file()),
            );
            let valid = payload == b"{ }" || fallback;
            assert_eq!(result.is_ok(), valid, "{result:?}");
            assert_eq!(fs::read(&target)?, if valid { payload } else { b"{}" });
        }
        Ok(())
    }

    #[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
    #[test]
    fn metadata_merge_protects_native_safetensors_link_target() -> anyhow::Result<()> {
        let cache = TempDir::new()?;
        let root = cache.path();
        let repo = root.join(STREAM_REPO);
        let live = repo.join("snapshots/aaa");
        fs::create_dir_all(&live)?;
        fs::create_dir(repo.join("refs"))?;
        fs::write(repo.join("refs/main"), "aaa")?;
        fs::write(live.join("config.json"), b"{}")?;
        fs::write(live.join("tokenizer.json"), b"{}")?;
        fs::write(live.join("pytorch_model.bin"), b"alternate weights")?;
        fs::write(live.join("payload.data"), SAFETENSORS_FIXTURE)?;
        let native = live.join("consolidated.safetensors");

        let mut replacement = SAFETENSORS_FIXTURE.to_vec();
        *replacement.last_mut().unwrap() ^= 1;
        let short = &replacement[..replacement.len() - 1];
        let absolute = live.join("payload.data");
        for (target, payload, reject) in [
            (Path::new("payload.data"), short, true),
            (absolute.as_path(), short, true),
            (absolute.as_path(), replacement.as_slice(), false),
            (Path::new("payload.data"), replacement.as_slice(), false),
        ] {
            if native.is_symlink() {
                fs::remove_file(&native)?;
            }
            std::os::unix::fs::symlink(target, &native)?;
            let (staging, snapshot) = stage(
                root,
                "aaa",
                &[
                    ("config.json", b"{}"),
                    ("tokenizer.json", b"{}"),
                    ("payload.data", payload),
                ],
            );
            let result = publish_hf_snapshot(
                &staging,
                root,
                STREAM_REPO,
                &snapshot,
                Some("aaa"),
                true,
                None,
            );
            if reject {
                assert_eq!(
                    result.unwrap_err().to_string(),
                    "Staged native safetensors file is incomplete"
                );
                assert_eq!(fs::read(&native)?, SAFETENSORS_FIXTURE);
            } else {
                assert_eq!(result?, live);
                assert_eq!(fs::read(&native)?, replacement);
            }
            assert_eq!(fs::read_link(&native)?, target);
            assert_eq!(fs::read_to_string(repo.join("refs/main"))?, "aaa");
        }

        // A full stream can repair the target of a retained absolute link.
        let model = live.join("model.safetensors");
        fs::write(&absolute, short)?;
        std::os::unix::fs::symlink(&absolute, &model)?;
        let (staging, path) = stage(root, "aaa", &[("payload.data", &replacement)]);
        publish_hf_snapshot(&staging, root, STREAM_REPO, &path, Some("aaa"), false, None)?;
        assert_eq!(fs::read_link(&model)?, absolute);
        assert_eq!(fs::read(model)?, replacement);
        Ok(())
    }

    #[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
    #[test]
    fn metadata_merge_keeps_previously_usable_onnx() -> anyhow::Result<()> {
        use std::os::unix::fs::MetadataExt as _;
        let unknown = [NONCANONICAL_ONNX_FIXTURE, b"\x9b\x06\x9c\x06"].concat();
        for (subdir, alias) in [("", false), ("onnx", false), ("onnx", true)] {
            for (replacement, sidecar, rejected) in [
                (Some(LARGER_EXTERNAL_ONNX_FIXTURE), None, true),
                (
                    Some(LARGER_EXTERNAL_ONNX_FIXTURE),
                    Some(&[0_u8; 8][..]),
                    false,
                ),
                (Some(unknown.as_slice()), None, false),
                (None, None, false),
            ] {
                let cache = TempDir::new()?;
                let live = cache.path().join(STREAM_REPO).join("snapshots/aaa");
                if alias {
                    fs::create_dir_all(live.join("graphs"))?;
                    std::os::unix::fs::symlink("graphs", live.join(subdir))?;
                } else {
                    fs::create_dir_all(live.join(subdir))?;
                }
                fs::write(live.join("config.json"), b"{}")?;
                fs::write(live.join("tokenizer.json"), b"{}")?;
                fs::write(live.join("model.safetensors"), SAFETENSORS_FIXTURE)?;
                fs::write(
                    live.join(subdir).join("model.onnx"),
                    NONCANONICAL_ONNX_FIXTURE,
                )?;
                let raw = 1.25_f32.to_le_bytes();
                fs::write(live.join(subdir).join("weights.bin"), raw)?;
                let inode = live.metadata()?.ino();
                let (staging, snapshot) = stage(
                    cache.path(),
                    "aaa",
                    &[("config.json", b"{}"), ("tokenizer.json", b"{}")],
                );
                fs::create_dir_all(snapshot.join(subdir))?;
                if let Some(graph) = replacement {
                    fs::write(snapshot.join(subdir).join("model.onnx"), graph)?;
                } else {
                    fs::write(
                        snapshot.join(subdir).join("new.onnx"),
                        LARGER_EXTERNAL_ONNX_FIXTURE,
                    )?;
                }
                if let Some(bytes) = sidecar {
                    fs::write(snapshot.join(subdir).join("weights.bin"), bytes)?;
                }
                let result = publish_hf_snapshot(
                    &staging,
                    cache.path(),
                    STREAM_REPO,
                    &snapshot,
                    Some("aaa"),
                    true,
                    None,
                );
                if rejected
                    || (alias && (replacement.is_none() || replacement == Some(unknown.as_slice())))
                {
                    assert!(result.unwrap_err().to_string().contains("ONNX"));
                    assert_eq!(live.metadata()?.ino(), inode);
                    assert_eq!(
                        fs::read(live.join(subdir).join("model.onnx"))?,
                        NONCANONICAL_ONNX_FIXTURE
                    );
                    assert_eq!(fs::read(live.join(subdir).join("weights.bin"))?, raw);
                    assert!(!cache.path().join(STREAM_REPO).join("refs/main").exists());
                } else {
                    assert_eq!(result?, live);
                    assert!(!live.join(subdir).is_symlink());
                }
            }
        }
        Ok(())
    }

    #[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
    #[test]
    fn preserved_onnx_protects_noncanonical_sidecars() -> anyhow::Result<()> {
        let graph = NONCANONICAL_ONNX_FIXTURE;
        let raw = 1.25_f32.to_le_bytes();
        for ignore_weights in [false, true] {
            for subdir in ["", "onnx"] {
                for (replace_graph, extra_graph, unchanged, truncated, conflict) in [
                    (false, false, false, false, true),
                    (false, false, true, false, false),
                    (true, false, false, false, false),
                    (true, true, false, false, true),
                    (true, false, true, true, true),
                ] {
                    let cache = TempDir::new()?;
                    let live = cache.path().join(STREAM_REPO).join("snapshots/aaa");
                    fs::create_dir_all(live.join(subdir))?;
                    fs::write(live.join(subdir).join("model.onnx"), graph)?;
                    fs::write(live.join(subdir).join("weights.bin"), raw)?;
                    if extra_graph {
                        fs::write(live.join(subdir).join("other.onnx"), graph)?;
                    }
                    let (staging, snapshot) = stage(
                        cache.path(),
                        "aaa",
                        &[
                            ("config.json", b"{}"),
                            ("tokenizer.json", b"{}"),
                            ("model.safetensors", SAFETENSORS_FIXTURE),
                        ],
                    );
                    fs::create_dir_all(snapshot.join(subdir))?;
                    let bytes = if unchanged {
                        raw
                    } else {
                        1.5_f32.to_le_bytes()
                    };
                    fs::write(
                        snapshot.join(subdir).join("weights.bin"),
                        if truncated { &bytes[..3] } else { &bytes[..] },
                    )?;
                    if replace_graph {
                        fs::write(snapshot.join(subdir).join("model.onnx"), graph)?;
                    }
                    let result = publish_hf_snapshot(
                        &staging,
                        cache.path(),
                        STREAM_REPO,
                        &snapshot,
                        Some("aaa"),
                        ignore_weights,
                        None,
                    );
                    if conflict || (ignore_weights && !unchanged) {
                        assert!(result.unwrap_err().is::<SnapshotSidecarConflict>());
                        assert_eq!(fs::read(live.join(subdir).join("weights.bin"))?, raw);
                        assert!(!cache.path().join(STREAM_REPO).join("refs/main").exists());
                    } else {
                        assert_eq!(result?, live);
                    }
                }
            }
        }
        Ok(())
    }

    #[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
    #[test]
    fn retained_onnx_link_keeps_complete_external_data() -> anyhow::Result<()> {
        use std::os::unix::fs::{MetadataExt as _, symlink};
        for (subdir, incoming_graph) in [
            ("", LARGER_EXTERNAL_ONNX_FIXTURE),
            ("onnx", LARGER_EXTERNAL_ONNX_FIXTURE),
            ("", ANCESTOR_FILE_ONNX_FIXTURE),
            ("", LOOP_EXTERNAL_ONNX_FIXTURE),
            ("onnx", LOOP_EXTERNAL_ONNX_FIXTURE),
        ] {
            for replacement in [false, true] {
                let cache = TempDir::new()?;
                let live = cache.path().join(STREAM_REPO).join("snapshots/aaa");
                let graphs = live.join(subdir);
                fs::create_dir_all(&graphs)?;
                fs::write(live.join("graph.proto"), NONCANONICAL_ONNX_FIXTURE)?;
                // A retained absolute link still resolves external data next to model.onnx.
                let target = if subdir.is_empty() {
                    PathBuf::from("graph.proto")
                } else {
                    live.join("graph.proto")
                };
                symlink(target, graphs.join("model.onnx"))?;
                let raw = 1.25_f32.to_le_bytes();
                fs::write(graphs.join("weights.bin"), raw)?;
                if incoming_graph == LOOP_EXTERNAL_ONNX_FIXTURE {
                    if subdir.is_empty() {
                        symlink("loop", graphs.join("loop"))?;
                    } else {
                        fs::create_dir(graphs.join("loop"))?;
                        symlink("weights.bin", graphs.join("loop/weights.bin"))?;
                    }
                }
                let inode = live.metadata()?.ino();
                let (staging, snapshot) = stage(
                    cache.path(),
                    "aaa",
                    &[
                        ("config.json", b"{}"),
                        ("tokenizer.json", b"{}"),
                        ("model.safetensors", SAFETENSORS_FIXTURE),
                    ],
                );
                fs::create_dir_all(snapshot.join(subdir))?;
                fs::write(snapshot.join("graph.proto"), incoming_graph)?;
                if replacement {
                    fs::write(
                        snapshot.join(subdir).join("model.onnx"),
                        INLINE_ONNX_FIXTURE,
                    )?;
                }
                let result = publish_hf_snapshot(
                    &staging,
                    cache.path(),
                    STREAM_REPO,
                    &snapshot,
                    Some("aaa"),
                    false,
                    None,
                );
                if replacement {
                    assert_eq!(result?, live);
                    assert!(!graphs.join("model.onnx").is_symlink());
                } else {
                    assert!(result.unwrap_err().is::<SnapshotSidecarConflict>());
                    assert_eq!(live.metadata()?.ino(), inode);
                    assert_eq!(
                        fs::read(graphs.join("model.onnx"))?,
                        NONCANONICAL_ONNX_FIXTURE
                    );
                    assert_eq!(fs::read(graphs.join("weights.bin"))?, raw);
                    assert!(!cache.path().join(STREAM_REPO).join("refs/main").exists());
                }
                assert!(onnx::external_data_complete(&graphs.join("model.onnx"))?);
            }
        }
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn retained_links_reenter_the_assembled_checkout() -> anyhow::Result<()> {
        use std::os::unix::fs::symlink;
        let cache = TempDir::new()?;
        let live = cache.path().join("aaa");
        let dir = cache.path().join("staged");
        fs::create_dir_all(live.join("graphs"))?;
        fs::create_dir_all(dir.join("graphs"))?;
        symlink("../aaa/graphs", dir.join("onnx"))?;
        fs::write(dir.join("graphs/model.onnx"), NONCANONICAL_ONNX_FIXTURE)?;
        fs::write(dir.join("graphs/weights.bin"), [0; 4])?;
        assert!(stream_weights_with_bin(&dir, false, true, Some(&live))?);

        let alias = cache.path().join("alias");
        symlink(cache.path(), &alias)?;
        symlink(
            live.canonicalize()?.join("new.data"),
            dir.join("config.json"),
        )?;
        fs::write(dir.join("new.data"), b"{}")?;
        let file = staged_file(
            &alias.join("staged"),
            Path::new("config.json"),
            Some(&alias.join("aaa")),
        )?;
        assert_eq!(fs::read(file)?, b"{}");

        fs::write(live.join("payload"), b"x")?;
        symlink("../aaa/payload", dir.join("model.safetensors"))?;
        fs::write(dir.join("payload"), SAFETENSORS_FIXTURE)?;
        fs::write(dir.join("part.safetensors"), SAFETENSORS_FIXTURE)?;
        fs::write(
            dir.join("model.safetensors.index.json"),
            br#"{"weight_map":{"w":"part.safetensors"}}"#,
        )?;
        discard_corrupt_safetensors(&dir, None, Some(&live))?;
        assert!(dir.join("model.safetensors").is_symlink());
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn canonical_onnx_sidecar_follows_retained_directory_links() -> anyhow::Result<()> {
        use std::os::unix::fs::symlink;
        let live = TempDir::new()?;
        let staged = TempDir::new()?;
        let dir = staged.path();
        fs::create_dir(live.path().join("data"))?;
        fs::write(live.path().join("data/weights"), [0; 4])?;
        symlink(live.path().join("data"), dir.join("alias"))?;
        symlink("alias/weights", dir.join("model.safetensors"))?;
        fs::write(dir.join("model.onnx"), EXTERNAL_ONNX_FIXTURE)?;
        fs::create_dir(dir.join("data"))?;
        for size in [3, 4] {
            fs::write(dir.join("data/weights"), vec![0; size])?;
            assert_eq!(
                stream_weights_with_bin(dir, false, true, Some(live.path()))?,
                size == 4
            );
        }
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn canonical_onnx_sidecar_accepts_local_aliases_only() -> anyhow::Result<()> {
        use std::os::unix::fs::symlink;
        for subdir in ["", "onnx"] {
            for alias in ["relative", "chain", "hardlink", "unrelated", "external"] {
                let temp = TempDir::new()?;
                let dir = temp.path().join("snapshot");
                fs::create_dir(&dir)?;
                fs::write(dir.join("config.json"), b"{}")?;
                fs::write(dir.join("tokenizer.json"), b"{}")?;
                let graphs = dir.join(subdir);
                fs::create_dir_all(&graphs)?;
                fs::write(graphs.join("model.onnx"), NONCANONICAL_ONNX_FIXTURE)?;
                let canonical = dir.join("model.safetensors");
                let target = if alias == "external" {
                    temp.path().join("payload")
                } else {
                    canonical.clone()
                };
                if alias == "external" {
                    symlink(&target, &canonical)?;
                }
                fs::write(&target, 1.25_f32.to_le_bytes())?;
                let relative = if subdir.is_empty() {
                    "model.safetensors"
                } else {
                    "../model.safetensors"
                };
                match alias {
                    "hardlink" => fs::hard_link(&canonical, graphs.join("weights.bin"))?,
                    "relative" => symlink(relative, graphs.join("weights.bin"))?,
                    "chain" => {
                        symlink(relative, graphs.join("alias.data"))?;
                        symlink("alias.data", graphs.join("weights.bin"))?;
                    }
                    "external" => symlink(&target, graphs.join("weights.bin"))?,
                    _ => fs::write(graphs.join("weights.bin"), 1.25_f32.to_le_bytes())?,
                }
                for length in [4, 3] {
                    fs::write(&target, &1.25_f32.to_le_bytes()[..length])?;
                    let ready = length == 4 && matches!(alias, "relative" | "chain" | "hardlink");
                    assert_eq!(
                        stream_weights_present(&dir, false)?,
                        ready,
                        "{alias}/{length}"
                    );
                    assert_eq!(hf_safetensors_ready(&dir)?, ready, "{alias}/{length}");
                    assert!(stream_model_ready(&dir, true)?);
                }
            }
        }
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn metadata_merge_keeps_distinct_modes_for_shared_blobs() -> anyhow::Result<()> {
        use std::os::unix::fs::{MetadataExt as _, PermissionsExt as _};
        for (shared, first, second) in [
            (true, 0o600, 0o640),
            (true, 0o644, 0o644),
            (false, 0o600, 0o640),
        ] {
            let temp = TempDir::new()?;
            let old = temp.path().join("old");
            let staged = temp.path().join("staged");
            let blobs = temp.path().join("blobs");
            for dir in [&old, &staged, &blobs] {
                fs::create_dir(dir)?;
            }
            let blob = blobs.join("identical");
            fs::write(&blob, b"new")?;
            fs::set_permissions(&blob, fs::Permissions::from_mode(0o644))?;
            let mut inodes = Vec::new();
            for (name, mode) in [("config.json", first), ("tokenizer_config.json", second)] {
                fs::write(old.join(name), b"old")?;
                fs::set_permissions(old.join(name), fs::Permissions::from_mode(mode))?;
                if shared {
                    fs::hard_link(&blob, staged.join(name))?;
                } else {
                    fs::write(staged.join(name), b"new")?;
                }
                inodes.push(staged.join(name).metadata()?.ino());
            }
            preserve_cached_files(&old, &staged, &blobs, false, false)?;
            for ((name, mode), inode) in [("config.json", first), ("tokenizer_config.json", second)]
                .into_iter()
                .zip(inodes)
            {
                let meta = staged.join(name).metadata()?;
                assert_eq!(meta.permissions().mode() & 0o777, mode);
                assert_eq!(fs::read(staged.join(name))?, b"new");
                assert_eq!(
                    old.join(name).metadata()?.permissions().mode() & 0o777,
                    mode
                );
                if !shared || mode == 0o644 {
                    assert_eq!(meta.ino(), inode);
                }
            }
            assert_eq!(blob.metadata()?.permissions().mode() & 0o777, 0o644);
        }
        Ok(())
    }

    #[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
    #[test]
    fn metadata_merge_protects_onnx_link_targets() -> anyhow::Result<()> {
        use std::os::unix::fs::{MetadataExt as _, symlink};
        let raw = 1.25_f32.to_le_bytes();
        for subdir in ["", "onnx"] {
            for (changed, repeat_graph) in [(true, false), (true, true), (false, false)] {
                let cache = TempDir::new()?;
                let repo = cache.path().join(STREAM_REPO);
                let live = repo.join("snapshots/aaa");
                fs::create_dir_all(live.join(subdir))?;
                fs::write(live.join("config.json"), b"{}")?;
                fs::write(live.join("tokenizer.json"), b"{}")?;
                fs::write(live.join("model.safetensors"), SAFETENSORS_FIXTURE)?;
                fs::write(
                    live.join(subdir).join("model.onnx"),
                    NONCANONICAL_ONNX_FIXTURE,
                )?;
                fs::write(live.join(subdir).join("payload.data"), raw)?;
                let target = if subdir.is_empty() {
                    PathBuf::from("payload.data")
                } else {
                    live.join(subdir).join("payload.data")
                };
                symlink(&target, live.join(subdir).join("weights.bin"))?;
                fs::create_dir_all(repo.join("refs"))?;
                fs::write(repo.join("refs/main"), "aaa")?;
                let inode = live.metadata()?.ino();
                let (staging, snapshot) = stage(
                    cache.path(),
                    "aaa",
                    &[("config.json", b"{}"), ("tokenizer.json", b"{}")],
                );
                fs::create_dir_all(snapshot.join(subdir))?;
                fs::write(
                    snapshot.join(subdir).join("payload.data"),
                    if changed { 1.5_f32.to_le_bytes() } else { raw },
                )?;
                if repeat_graph {
                    fs::write(
                        snapshot.join(subdir).join("model.onnx"),
                        NONCANONICAL_ONNX_FIXTURE,
                    )?;
                }
                let result = publish_hf_snapshot(
                    &staging,
                    cache.path(),
                    STREAM_REPO,
                    &snapshot,
                    Some("aaa"),
                    true,
                    None,
                );
                if changed {
                    assert!(result.unwrap_err().is::<SnapshotSidecarConflict>());
                    assert_eq!(live.metadata()?.ino(), inode);
                } else {
                    assert_eq!(result?, live);
                }
                assert_eq!(fs::read(live.join(subdir).join("weights.bin"))?, raw);
                assert_eq!(
                    fs::read_link(live.join(subdir).join("weights.bin"))?,
                    target
                );
                assert_eq!(fs::read_to_string(repo.join("refs/main"))?, "aaa");
            }
        }
        Ok(())
    }

    #[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
    #[test]
    fn same_revision_merge_rejects_conflicting_onnx_sidecar() -> anyhow::Result<()> {
        let raw = 1.25_f32.to_le_bytes();
        for (existing, sidecar, conflict) in [
            (None, raw.as_slice(), false),
            (Some(SAFETENSORS_FIXTURE), raw.as_slice(), true),
            (Some(SAFETENSORS_FIXTURE), &raw[..3], false),
            (Some(raw.as_slice()), raw.as_slice(), false),
        ] {
            let cache = TempDir::new()?;
            let live = cache.path().join(STREAM_REPO).join("snapshots/aaa");
            fs::create_dir_all(&live)?;
            fs::write(live.join("model.onnx"), EXTERNAL_ONNX_FIXTURE)?;
            let checkpoint = live.join("model.safetensors");
            if let Some(weights) = existing {
                fs::write(&checkpoint, weights)?;
            }
            let index = "model.safetensors.index.json";
            let (staging, snapshot) = stage(
                cache.path(),
                "aaa",
                &[
                    ("config.json", b"{}"),
                    ("tokenizer.json", b"{}"),
                    ("model.safetensors", sidecar),
                    ("part.safetensors", SAFETENSORS_FIXTURE),
                    (index, br#"{"weight_map":{"w":"part.safetensors"}}"#),
                ],
            );
            let result = publish_hf_snapshot(
                &staging,
                cache.path(),
                STREAM_REPO,
                &snapshot,
                Some("aaa"),
                false,
                None,
            );
            if conflict {
                assert!(result.unwrap_err().is::<SnapshotSidecarConflict>());
                assert!(!live.join(index).exists());
                assert!(!cache.path().join(STREAM_REPO).join("refs/main").exists());
            } else {
                assert_eq!(result?, live);
                assert!(stream_index_complete(&live, index)?);
            }
            assert_eq!(fs::read(checkpoint)?, existing.unwrap_or(sidecar));
            assert!(onnx::external_data_complete(&live.join("model.onnx"))?);
        }
        Ok(())
    }

    #[test]
    fn complete_onnx_keeps_its_canonical_safetensors_sidecar() -> anyhow::Result<()> {
        // Real ONNX IR 9/opset 13: one external FLOAT[1] initializer and graph output.
        let inline = INLINE_ONNX_FIXTURE;
        let temp = TempDir::new()?;
        let dir = temp.path();
        fs::write(dir.join("config.json"), b"{}")?;
        fs::write(dir.join("tokenizer.json"), b"{}")?;
        let canonical = dir.join("model.safetensors");
        let onnx = dir.join("model.onnx");
        fs::write(&canonical, 1.25_f32.to_le_bytes())?;
        for model in [None, Some(inline)] {
            if let Some(model) = model {
                fs::write(&onnx, model)?;
            }
            assert!(!stream_weights_present(dir, false)?);
            assert!(!hf_safetensors_ready(dir)?);
            assert!(stream_model_ready(dir, true)?);
        }
        fs::write(&onnx, EXTERNAL_ONNX_FIXTURE)?;
        assert!(stream_weights_present(dir, false)?);
        assert!(hf_safetensors_ready(dir)?);
        fs::write(&canonical, [0; 3])?;
        assert!(!stream_weights_present(dir, false)?);
        assert!(!hf_safetensors_ready(dir)?);
        fs::write(&canonical, 1.25_f32.to_le_bytes())?;
        fs::write(dir.join("part.safetensors"), SAFETENSORS_FIXTURE)?;
        fs::write(
            dir.join("model.safetensors.index.json"),
            r#"{"weight_map":{"w":"part.safetensors"}}"#,
        )?;
        discard_corrupt_safetensors(dir, None, None)?;
        assert!(canonical.exists());
        assert!(onnx::external_data_complete(&onnx)?);
        // Without the reference, the existing index-replacement cleanup is unchanged.
        fs::write(&onnx, inline)?;
        discard_corrupt_safetensors(dir, None, None)?;
        assert!(!canonical.exists());
        Ok(())
    }

    #[test]
    fn standalone_safetensors_require_tensors() -> anyhow::Result<()> {
        let header = br#"{"__metadata__":{"format":"pt"}}"#;
        let mut metadata_only = (header.len() as u64).to_le_bytes().to_vec();
        metadata_only.extend_from_slice(header);
        for name in ["model.safetensors", "consolidated.safetensors"] {
            for (bytes, ready) in [
                (EMPTY_SAFETENSORS_FIXTURE, false),
                (metadata_only.as_slice(), false),
                (ZERO_SAFETENSORS_FIXTURE, true),
                (SAFETENSORS_FIXTURE, true),
            ] {
                let cache = TempDir::new()?;
                let (staging, snapshot) = stage(
                    cache.path(),
                    "aaa",
                    &[
                        ("config.json", b"{}"),
                        ("tokenizer.json", b"{}"),
                        (name, bytes),
                    ],
                );
                assert!(stream_model_ready(&snapshot, true)?);
                assert_eq!(stream_model_ready(&snapshot, false)?, ready, "{name}");
                if ready {
                    publish_hf_snapshot(
                        &staging,
                        cache.path(),
                        STREAM_REPO,
                        &snapshot,
                        None,
                        false,
                        None,
                    )?;
                }
            }
        }

        let dir = TempDir::new()?;
        fs::write(
            dir.path().join("model.safetensors"),
            EMPTY_SAFETENSORS_FIXTURE,
        )?;
        discard_corrupt_safetensors(dir.path(), None, None)?;
        assert!(dir.path().join("model.safetensors").is_file());
        assert!(!hf_safetensors_ready(dir.path())?);
        fs::write(
            dir.path().join("model.safetensors.index.json"),
            br#"{"weight_map":{"w":"part.safetensors"}}"#,
        )?;
        discard_corrupt_safetensors(dir.path(), None, None)?;
        assert!(dir.path().join("model.safetensors").is_file());
        fs::write(dir.path().join("part.safetensors"), SAFETENSORS_FIXTURE)?;
        discard_corrupt_safetensors(dir.path(), None, None)?;
        assert!(!dir.path().join("model.safetensors").exists());
        assert!(hf_safetensors_ready(dir.path())?);
        Ok(())
    }

    #[test]
    fn numbered_safetensors_require_a_tensor() -> anyhow::Result<()> {
        for prefix in ["model", "consolidated"] {
            for count in [1, 2] {
                let cache = TempDir::new()?;
                let (staging, snapshot) = stage(
                    cache.path(),
                    "aaa",
                    &[("config.json", b"{}"), ("tokenizer.json", b"{}")],
                );
                for part in 1..=count {
                    fs::write(
                        snapshot.join(format!("{prefix}-{part:05}-of-{count:05}.safetensors")),
                        EMPTY_SAFETENSORS_FIXTURE,
                    )?;
                }
                assert!(!stream_model_ready(&snapshot, false)?);
                assert!(
                    publish_hf_snapshot(
                        &staging,
                        cache.path(),
                        STREAM_REPO,
                        &snapshot,
                        None,
                        false,
                        None
                    )
                    .is_err()
                );
                assert!(!cache.path().join(STREAM_REPO).join("refs/main").exists());
                fs::write(
                    snapshot.join(format!("{prefix}-{count:05}-of-{count:05}.safetensors")),
                    ZERO_SAFETENSORS_FIXTURE,
                )?;
                assert!(stream_model_ready(&snapshot, false)?);
                let live = publish_hf_snapshot(
                    &staging,
                    cache.path(),
                    STREAM_REPO,
                    &snapshot,
                    None,
                    false,
                    None,
                )?;
                assert_eq!(
                    cached_stream_snapshot(&cache.path().join(STREAM_REPO), false)?,
                    Some(live)
                );
            }
        }
        Ok(())
    }

    #[test]
    fn empty_safetensors_shards_remain_usable() -> anyhow::Result<()> {
        for indexed in [false, true] {
            let cache = TempDir::new()?;
            let first = "consolidated-00001-of-00002.safetensors";
            let second = "consolidated-00002-of-00002.safetensors";
            let (staging, snapshot) = stage(
                cache.path(),
                "aaa",
                &[
                    ("config.json", b"{}"),
                    ("tokenizer.json", b"{}"),
                    (first, EMPTY_SAFETENSORS_FIXTURE),
                    (
                        second,
                        if indexed {
                            ZERO_SAFETENSORS_FIXTURE
                        } else {
                            SAFETENSORS_FIXTURE
                        },
                    ),
                ],
            );
            if indexed {
                fs::write(
                    snapshot.join("model.safetensors.index.json"),
                    serde_json::to_vec(&serde_json::json!({"weight_map":{"w":second}}))?,
                )?;
            }
            let live = publish_hf_snapshot(
                &staging,
                cache.path(),
                STREAM_REPO,
                &snapshot,
                None,
                false,
                None,
            )?;
            assert_eq!(
                cached_stream_snapshot(&cache.path().join(STREAM_REPO), false)?,
                Some(live)
            );
        }
        Ok(())
    }

    #[test]
    fn indexed_safetensors_require_assigned_tensors() -> anyhow::Result<()> {
        let dir = TempDir::new()?;
        let index = "model.safetensors.index.json";
        fs::write(dir.path().join("first.safetensors"), SAFETENSORS_FIXTURE)?;
        fs::write(dir.path().join("second.safetensors"), SAFETENSORS_V_FIXTURE)?;
        let mapping = serde_json::json!({"weight_map": {
            "w": "first.safetensors", "v": "first.safetensors"
        }});
        fs::write(dir.path().join(index), serde_json::to_vec(&mapping)?)?;
        assert!(!stream_index_complete(dir.path(), index)?);
        let mapping = serde_json::json!({"weight_map": {
            "w": "first.safetensors", "v": "second.safetensors"
        }});
        fs::write(dir.path().join(index), serde_json::to_vec(&mapping)?)?;
        assert!(stream_index_complete(dir.path(), index)?);
        Ok(())
    }

    #[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
    #[test]
    fn metadata_merge_preserves_full_numbered_snapshot() -> anyhow::Result<()> {
        let cache = TempDir::new()?;
        let root = cache.path();
        let repo = root.join(STREAM_REPO);
        let metadata: &[(&str, &[u8])] = &[("config.json", b"{}"), ("tokenizer.json", b"{}")];
        let (staging, path) = stage(root, "aaa", metadata);
        let first = "consolidated-00001-of-00002.safetensors";
        let second = "consolidated-00002-of-00002.safetensors";
        fs::write(path.join(first), SAFETENSORS_FIXTURE)?;
        fs::write(path.join(second), SAFETENSORS_V_FIXTURE)?;
        let live = publish_hf_snapshot(&staging, root, STREAM_REPO, &path, None, false, None)?;

        // A full refresh can satisfy readiness with a different export.
        let (staging, path) = stage(root, "aaa", metadata);
        fs::write(path.join("model.safetensors"), SAFETENSORS_FIXTURE)?;
        fs::write(path.join(second), b"short")?;
        assert!(
            publish_hf_snapshot(&staging, root, STREAM_REPO, &path, None, false, None).is_err()
        );
        assert_eq!(fs::read(live.join(second))?, SAFETENSORS_V_FIXTURE);

        // A separate checkpoint must not mask damage to a retained shard link.
        fs::write(live.join("model.safetensors"), SAFETENSORS_FIXTURE)?;
        fs::rename(live.join(second), live.join("payload.data"))?;
        std::os::unix::fs::symlink("payload.data", live.join(second))?;
        let (staging, path) = stage(root, "aaa", metadata);
        fs::write(path.join("payload.data"), b"short")?;
        assert!(publish_hf_snapshot(&staging, root, STREAM_REPO, &path, None, true, None).is_err());
        assert_eq!(fs::read(live.join(second))?, SAFETENSORS_V_FIXTURE);
        fs::remove_file(live.join("model.safetensors"))?;

        let index = "consolidated.safetensors.index.json";
        let (staging, path) = stage(root, "aaa", metadata);
        fs::write(
            path.join(index),
            br#"{"weight_map":{"a":"missing.safetensors"}}"#,
        )?;
        let error =
            publish_hf_snapshot(&staging, root, STREAM_REPO, &path, None, true, None).unwrap_err();
        assert!(!error.is::<SnapshotInstallFailed>());
        assert!(!live.join(index).exists());
        assert_eq!(cached_stream_snapshot(&repo, false)?, Some(live.clone()));

        let (staging, path) = stage(root, "aaa", metadata);
        fs::write(
            path.join(index),
            serde_json::to_vec(&serde_json::json!({"weight_map":{"w":first,"v":second}}))?,
        )?;
        publish_hf_snapshot(&staging, root, STREAM_REPO, &path, None, true, None)?;
        assert_eq!(cached_stream_snapshot(&repo, false)?, Some(live.clone()));
        assert!(live.join(index).is_file());
        assert_eq!(fs::read(live.join(first))?, SAFETENSORS_FIXTURE);
        assert_eq!(fs::read(live.join(second))?, SAFETENSORS_V_FIXTURE);
        Ok(())
    }

    #[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
    #[test]
    fn metadata_merge_preserves_complete_consolidated_index() -> anyhow::Result<()> {
        let cache = TempDir::new()?;
        let root = cache.path();
        let metadata: &[(&str, &[u8])] = &[("config.json", b"{}"), ("tokenizer.json", b"{}")];
        let index = "consolidated.safetensors.index.json";
        let complete = br#"{"weight_map":{"w":"part.safetensors"}}"#;
        let missing = br#"{"weight_map":{"w":"missing.safetensors"}}"#;
        let header = br#"{"w":{"dtype":"F128","shape":[1],"data_offsets":[0,16]}}"#;
        let mut unknown = (header.len() as u64).to_le_bytes().to_vec();
        unknown.extend_from_slice(header);
        unknown.extend_from_slice(&[0; 16]);
        let (staging, path) = stage(root, "aaa", metadata);
        fs::write(path.join("model.safetensors"), SAFETENSORS_FIXTURE)?;
        fs::write(path.join("part.safetensors"), SAFETENSORS_FIXTURE)?;
        fs::write(path.join("future.safetensors"), unknown)?;
        fs::write(path.join(index), complete)?;
        let live = publish_hf_snapshot(&staging, root, STREAM_REPO, &path, None, false, None)?;

        for bad in [
            missing.as_slice(),
            br#"{"weight_map":{"w":null}}"#,
            br#"{"weight_map":{"w":1}}"#,
            br#"{"weight_map":{"a":"future.safetensors","z":"missing.safetensors"}}"#,
        ] {
            let (staging, path) = stage(root, "aaa", metadata);
            fs::write(path.join(index), bad)?;
            assert!(
                publish_hf_snapshot(&staging, root, STREAM_REPO, &path, None, true, None).is_err()
            );
            assert_eq!(fs::read(live.join(index))?, complete);
            assert_eq!(
                fs::read(live.join("part.safetensors"))?,
                SAFETENSORS_FIXTURE
            );
        }
        for (old, incoming) in [
            (complete.as_slice(), complete.as_slice()),
            (missing.as_slice(), complete.as_slice()),
            (
                complete.as_slice(),
                br#"{"weight_map":{"w":"future.safetensors"}}"#,
            ),
        ] {
            fs::write(live.join(index), old)?;
            let (staging, path) = stage(root, "aaa", metadata);
            fs::write(path.join(index), incoming)?;
            publish_hf_snapshot(&staging, root, STREAM_REPO, &path, None, true, None)?;
            assert_eq!(fs::read(live.join(index))?, incoming);
            assert_eq!(
                fs::read(live.join("model.safetensors"))?,
                SAFETENSORS_FIXTURE
            );
        }
        #[cfg(unix)]
        {
            let payload = live.join("index.data");
            fs::write(&payload, complete)?;
            fs::remove_file(live.join(index))?;
            std::os::unix::fs::symlink(&payload, live.join(index))?;
            let (staging, path) = stage(root, "aaa", metadata);
            fs::write(path.join("index.data"), missing)?;
            let err = publish_hf_snapshot(&staging, root, STREAM_REPO, &path, None, true, None)
                .unwrap_err();
            assert_eq!(
                err.to_string(),
                "Staged consolidated safetensors index is incomplete"
            );
            assert_eq!(fs::read(live.join(index))?, complete);
        }
        Ok(())
    }

    #[serial_test::serial]
    #[tokio::test]
    async fn private_upgrade_does_not_mask_published_snapshot() -> anyhow::Result<()> {
        let root = TempDir::new()?;
        let files = ["config.json", "spm.model", "model.safetensors"];
        let published = build_hf_cache(root.path(), "org/model", &files);
        let snapshots = published.parent().unwrap();
        fs::remove_file(snapshots.parent().unwrap().join("refs/main"))?;
        let private = snapshots.join(".dynamo-upgrade-test");
        fs::rename(&published, &private)?;
        assert!(
            recover_published_snapshot(private.clone(), None, false, None, false, None)
                .await
                .is_err()
        );
        fs::create_dir(&published)?;
        for file in files {
            let bytes = if file.ends_with(".safetensors") {
                SAFETENSORS_FIXTURE
            } else {
                b"valid fixture"
            };
            fs::write(published.join(file), bytes)?;
        }
        assert_eq!(
            recover_published_snapshot(private, None, false, None, false, None).await?,
            published
        );
        Ok(())
    }

    #[test]
    fn unpublished_upgrade_is_not_a_card_candidate() -> anyhow::Result<()> {
        let root = TempDir::new()?;
        let snapshots = root.path().join("snapshots");
        fs::create_dir(&snapshots)?;
        let sibling = tempfile::Builder::new()
            .prefix(UPGRADE_PREFIX)
            .tempdir_in(&snapshots)?;
        fs::write(sibling.path().join("config.json"), b"from upgrade")?;
        let matches = |path: &Path, _: Option<&Path>| path.join("config.json").is_file();
        assert_eq!(
            matching_stream_snapshot(root.path(), true, Some(&matches))?,
            None
        );
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn named_tiktoken_counts_unreadable_entries_before_selecting() -> anyhow::Result<()> {
        use std::os::unix::fs::PermissionsExt as _;

        let temp = TempDir::new()?;
        let dir = temp.path();
        let one = dir.join("one.tiktoken");
        fs::write(&one, b"one")?;
        std::os::unix::fs::symlink("missing", dir.join("two.tiktoken"))?;
        assert!(
            hf_tokenizer_file(dir, false)
                .unwrap_err()
                .to_string()
                .contains("Multiple .tiktoken files")
        );
        assert!(crate::model_card::TokenizerKind::from_disk(dir).is_err());
        fs::remove_file(dir.join("two.tiktoken"))?;
        fs::write(dir.join("two.tiktoken"), b"two")?;
        fs::set_permissions(dir.join("two.tiktoken"), fs::Permissions::from_mode(0o000))?;
        assert!(
            hf_tokenizer_file(dir, false)
                .unwrap_err()
                .to_string()
                .contains("Multiple .tiktoken files")
        );
        assert!(crate::model_card::TokenizerKind::from_disk(dir).is_err());
        for preferred in ["tiktoken.model", "tokenizer.json"] {
            fs::write(dir.join(preferred), b"{}")?;
            assert_eq!(hf_tokenizer_file(dir, false)?, Some(dir.join(preferred)));
            fs::remove_file(dir.join(preferred))?;
        }
        fs::remove_file(dir.join("two.tiktoken"))?;
        assert_eq!(hf_tokenizer_file(dir, false)?, Some(one.clone()));
        fs::remove_file(&one)?;
        std::os::unix::fs::symlink("missing", &one)?;
        assert!(hf_tokenizer_file(dir, false).is_err());
        fs::remove_file(&one)?;
        fs::write(&one, [])?;
        assert!(hf_tokenizer_file(dir, false).is_err());
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn card_tokenizer_preserves_permission_errors() -> anyhow::Result<()> {
        use std::os::unix::fs::PermissionsExt;
        let temp = TempDir::new()?;
        let dir = temp.path();
        let preferred = dir.join("tokenizer.json");
        let fallback = dir.join("tiktoken.model");
        fs::write(&preferred, b"{}")?;
        fs::write(&fallback, b"fallback")?;
        fs::set_permissions(&preferred, fs::Permissions::from_mode(0o0))?;
        if fs::File::open(&preferred).is_ok() {
            return Ok(());
        }
        let error = crate::model_card::TokenizerKind::from_disk(dir).unwrap_err();
        assert_eq!(
            error
                .downcast_ref::<std::io::Error>()
                .map(std::io::Error::kind),
            Some(ErrorKind::PermissionDenied)
        );
        assert_eq!(hf_tokenizer_file(dir, false)?.as_ref(), Some(&fallback));
        fs::remove_file(&preferred)?;
        assert!(matches!(
            crate::model_card::TokenizerKind::from_disk(dir)?,
            Some(crate::model_card::TokenizerKind::TikTokenModel(_))
        ));

        fs::write(preferred, [])?;
        fs::set_permissions(fallback, fs::Permissions::from_mode(0o000))?;
        fs::write(dir.join("config.json"), b"{}")?;
        let load = || crate::model_card::ModelDeploymentCard::load_from_disk(dir, None);
        assert!(permission_denied(&load().unwrap_err()));
        fs::write(dir.join("vocab.json"), b"{}")?;
        assert!(permission_denied(&load().unwrap_err()));
        for name in ["spm.model", "vocab.txt", "merges.txt"] {
            fs::write(dir.join(name), b"delegated")?;
            assert!(matches!(
                load()?.tokenizer,
                Some(crate::model_card::TokenizerKind::HfTokenizerJson(_))
            ));
            fs::remove_file(dir.join(name))?;
        }
        fs::write(dir.join("params.json"), b"{}")?;
        fs::write(
            dir.join("tekken.json"),
            br#"{"config":{"version":"v11","default_vocab_size":1},"special_tokens":[]}"#,
        )?;
        assert!(matches!(
            load()?.tokenizer,
            Some(crate::model_card::TokenizerKind::HfTokenizerJson(_))
        ));
        let error = crate::model_card::TokenizerKind::from_disk(dir).unwrap_err();
        assert_eq!(
            error.downcast::<std::io::Error>()?.kind(),
            ErrorKind::PermissionDenied
        );

        fs::remove_file(dir.join("tokenizer.json"))?;
        fs::write(dir.join("spm.model"), b"delegated")?;
        assert!(permission_denied(&load().unwrap_err()));
        fs::rename(dir.join("tiktoken.model"), dir.join("custom.tiktoken"))?;
        fs::write(dir.join("tiktoken.model"), [])?;
        assert!(matches!(
            load()?.tokenizer,
            Some(crate::model_card::TokenizerKind::TikTokenModel(_))
        ));
        assert!(permission_denied(
            &crate::model_card::TokenizerKind::from_disk(dir).unwrap_err()
        ));
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn invalid_tekken_preserves_sentencepiece_error() -> anyhow::Result<()> {
        use std::os::unix::fs::PermissionsExt;
        let cache = TempDir::new()?;
        let dir = cache.path();
        let spm = dir.join("tokenizer.model");
        fs::write(&spm, b"private")?;
        fs::set_permissions(&spm, fs::Permissions::from_mode(0o000))?;
        if fs::File::open(&spm).is_ok() {
            return Ok(());
        }
        fs::write(dir.join("params.json"), b"{}")?;
        fs::write(dir.join("tekken.json"), b"{")?;
        assert!(permission_denied(
            &stream_metadata_present(dir).unwrap_err()
        ));
        fs::write(
            dir.join("tekken.json"),
            br#"{"config":{"version":"v11","default_vocab_size":1},"special_tokens":[]}"#,
        )?;
        assert!(stream_metadata_present(dir)?);
        Ok(())
    }

    #[test]
    fn streamed_tiktoken_layout_agrees_with_model_card() -> anyhow::Result<()> {
        let temp = TempDir::new()?;
        let dir = temp.path();
        fs::write(dir.join("config.json"), "{}")?;
        fs::write(dir.join("one.tiktoken"), b"one")?;
        assert!(stream_metadata_present(dir)?);
        fs::write(dir.join("two.tiktoken"), b"two")?;
        assert!(stream_metadata_present(dir).is_err());
        assert!(crate::model_card::TokenizerKind::from_disk(dir).is_err());
        fs::write(dir.join("tokenizer.json"), [])?;
        let error = crate::model_card::TokenizerKind::from_disk(dir).unwrap_err();
        assert!(error.to_string().contains("Multiple .tiktoken files"));
        assert_eq!(empty_hf_tokenizer_name(&error).unwrap(), "tokenizer.json");
        fs::remove_file(dir.join("tokenizer.json"))?;
        for preferred in ["tiktoken.model", "tokenizer.json"] {
            fs::write(dir.join(preferred), "{}")?;
            assert!(stream_metadata_present(dir)?);
            assert!(crate::model_card::TokenizerKind::from_disk(dir)?.is_some());
            fs::remove_file(dir.join(preferred))?;
        }
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink("tokenizer.json", dir.join("tokenizer.json"))?;
            fs::remove_file(dir.join("one.tiktoken"))?;
            fs::remove_file(dir.join("two.tiktoken"))?;
            assert!(
                hf_tokenizer_file(dir, false)
                    .unwrap_err()
                    .is::<std::io::Error>()
            );
            fs::write(dir.join("tiktoken.model"), b"fallback")?;
            assert!(stream_metadata_present(dir)?);
            assert!(matches!(
                crate::model_card::TokenizerKind::from_disk(dir)?,
                Some(crate::model_card::TokenizerKind::TikTokenModel(_))
            ));
            fs::remove_file(dir.join("tiktoken.model"))?;
            fs::write(dir.join("one.tiktoken"), b"fallback")?;
            assert_eq!(
                hf_tokenizer_file(dir, false)?,
                Some(dir.join("one.tiktoken"))
            );
            fs::remove_file(dir.join("tokenizer.json"))?;
        }
        fs::write(dir.join("tokenizer.json"), [])?;
        fs::write(dir.join("tiktoken.model"), b"fallback")?;
        assert_eq!(
            hf_tokenizer_file(dir, false)?,
            Some(dir.join("tiktoken.model"))
        );
        assert_eq!(
            hf_tokenizer_file(dir, true)?,
            Some(dir.join("tiktoken.model"))
        );
        fs::remove_file(dir.join("tiktoken.model"))?;
        for name in ["one.tiktoken", "two.tiktoken"] {
            fs::write(dir.join(name), b"fallback")?;
        }
        let error = hf_tokenizer_file(dir, false).unwrap_err();
        assert_eq!(empty_hf_tokenizer_name(&error).unwrap(), "tokenizer.json");
        fs::write(dir.join("tiktoken.model"), b"fallback")?;
        fs::remove_file(dir.join("tokenizer.json"))?;
        fs::create_dir(dir.join("tokenizer.json"))?;
        assert!(stream_metadata_present(dir)?);
        assert!(matches!(
            crate::model_card::TokenizerKind::from_disk(dir)?,
            Some(crate::model_card::TokenizerKind::TikTokenModel(_))
        ));
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn unreadable_stream_does_not_replace_live_files_or_ref() -> anyhow::Result<()> {
        use std::os::unix::fs::symlink;
        let cache = TempDir::new()?;
        let live = build_hf_cache(
            cache.path(),
            "org/model",
            &["config.json", "tokenizer.json"],
        );
        let repo = cache.path().join(STREAM_REPO);
        let revision = live.file_name().unwrap().to_str().unwrap();
        let (staging, snapshot) = stage(
            cache.path(),
            revision,
            &[("config.json", b"new"), ("tokenizer.json", b"{}")],
        );
        symlink("model.safetensors", snapshot.join("model.safetensors"))?;
        let old_config = fs::read(live.join("config.json"))?;
        fs::create_dir(repo.join("snapshots/previous"))?;
        fs::write(repo.join("refs/main"), b"previous")?;
        let error = publish_hf_snapshot(
            &staging,
            cache.path(),
            STREAM_REPO,
            &snapshot,
            None,
            false,
            None,
        )
        .unwrap_err();
        assert!(error.is::<std::io::Error>());
        assert!(!error.is::<SnapshotInstallFailed>());
        assert_eq!(fs::read(live.join("config.json"))?, old_config);
        assert_eq!(fs::read(repo.join("refs/main"))?, b"previous");
        assert!(!live.join("model.safetensors").is_symlink());
        Ok(())
    }

    #[test]
    fn read_only_lock_failure_reuses_only_complete_snapshots() -> anyhow::Result<()> {
        let cache = TempDir::new()?;
        let path = build_hf_cache(cache.path(), "org/model", &["config.json", "spm.model"]);
        let repo = cache.path().join(STREAM_REPO);
        let probe = |kind: ErrorKind, ignore_weights| {
            let error =
                anyhow::Error::new(std::io::Error::from(kind)).context("opening the cache lock");
            cached_snapshot_after_lock_error(&repo, ignore_weights, None, error)
        };
        assert_eq!(probe(ErrorKind::ReadOnlyFilesystem, true)?, path);
        assert!(probe(ErrorKind::PermissionDenied, false).is_err());
        fs::write(path.join("pytorch_model.bin"), b"weights")?;
        assert_eq!(probe(ErrorKind::PermissionDenied, false)?, path);
        assert!(probe(ErrorKind::InvalidData, false).is_err());
        fs::write(repo.join("refs/main"), [0xff])?;
        let error = probe(ErrorKind::PermissionDenied, true).unwrap_err();
        assert_eq!(error.to_string(), "opening the cache lock");
        assert_eq!(
            error.downcast_ref::<std::io::Error>().unwrap().kind(),
            ErrorKind::PermissionDenied
        );
        Ok(())
    }

    #[test]
    fn filtered_lock_failure_keeps_the_original_error_without_a_match() -> anyhow::Result<()> {
        let cache = TempDir::new()?;
        let path = build_hf_cache(cache.path(), "org/model", &["config.json"]);
        let repo = cache.path().join(STREAM_REPO);
        fs::remove_file(repo.join("refs/main"))?;
        let matches = |path: &Path, _: Option<&Path>| path.join("artifact.json").is_file();
        let probe = || {
            let error = anyhow::Error::new(std::io::Error::from(ErrorKind::PermissionDenied))
                .context("original writer lock error");
            cached_snapshot_after_lock_error(&repo, true, Some(&matches), error)
        };
        let assert_original = |error: anyhow::Error| {
            assert_eq!(error.to_string(), "original writer lock error");
            assert_eq!(
                error.downcast_ref::<std::io::Error>().unwrap().kind(),
                ErrorKind::PermissionDenied
            );
        };
        assert_original(probe().unwrap_err());
        fs::write(path.join("artifact.json"), b"metadata")?;
        assert_eq!(probe()?, path);
        fs::rename(repo.join("snapshots"), repo.join("saved-snapshots"))?;
        fs::write(repo.join("snapshots"), b"not a directory")?;
        assert_original(probe().unwrap_err());
        Ok(())
    }

    #[serial_test::serial]
    #[tokio::test]
    async fn failed_direct_fetch_recovers_only_a_matching_unblocked_revision() {
        let cache = TempDir::new().unwrap();
        let blocked = build_hf_cache(cache.path(), "org/model", &["config.json"]);
        let alternate = blocked.with_file_name("alternate");
        let server = mockito::Server::new_async().await;
        let endpoint = server.url();
        let fetch = || {
            mx_download_direct(
                "org/model",
                MxModelProvider::HuggingFace,
                cache.path().to_owned(),
                true,
                true,
                Some(std::sync::Arc::new(|dir, _| {
                    dir.join("config.json").is_file()
                })),
                Some(blocked.file_name().unwrap().to_str().unwrap().to_owned()),
            )
        };
        temp_env::async_with_vars(
            [
                ("HF_ENDPOINT", Some(endpoint.as_str())),
                ("HF_HUB_OFFLINE", Some("0")),
            ],
            tokio::time::timeout(std::time::Duration::from_secs(10), async {
                fs::create_dir(&alternate)?;
                assert!(fetch().await.is_err());
                fs::write(alternate.join("config.json"), b"{}")?;
                assert_eq!(fetch().await?, alternate);
                Ok::<_, anyhow::Error>(())
            }),
        )
        .await
        .unwrap()
        .unwrap();
    }

    #[serial_test::serial]
    #[tokio::test]
    async fn direct_hf_rejects_conflicting_revision_before_publication() {
        let cache = TempDir::new().unwrap();
        let live = build_hf_cache(
            cache.path(),
            "org/model",
            &["config.json", "tokenizer.json"],
        );
        fs::write(live.join("model.safetensors"), SAFETENSORS_FIXTURE).unwrap();
        let revision = live.file_name().unwrap().to_str().unwrap().to_owned();
        let main = cache.path().join(STREAM_REPO).join("refs/main");
        let old_ref = fs::read(&main).unwrap();
        let mut server = mockito::Server::new_async().await;
        let _info = server
            .mock("GET", "/api/models/org/model/revision/main")
            .with_body(
                serde_json::json!({
                    "id": "org/model",
                    "sha": revision,
                    "siblings": [{"rfilename": "model.safetensors"}]
                })
                .to_string(),
            )
            .create_async()
            .await;
        let _weights = server
            .mock(
                "GET",
                format!("/org/model/resolve/{revision}/model.safetensors").as_str(),
            )
            .with_header("etag", "checkpoint")
            .with_header("x-repo-commit", &revision)
            .with_header(
                "content-range",
                format!(
                    "bytes 0-{0}/{1}",
                    SAFETENSORS_V_FIXTURE.len() - 1,
                    SAFETENSORS_V_FIXTURE.len()
                )
                .as_str(),
            )
            .with_body(SAFETENSORS_V_FIXTURE)
            .create_async()
            .await;
        let endpoint = server.url();
        let result = temp_env::async_with_vars(
            [
                ("HF_ENDPOINT", Some(endpoint.as_str())),
                ("HF_HUB_OFFLINE", Some("0")),
            ],
            tokio::time::timeout(
                std::time::Duration::from_secs(10),
                mx_download_direct(
                    "org/model",
                    MxModelProvider::HuggingFace,
                    cache.path().to_owned(),
                    false,
                    true,
                    None,
                    Some(revision),
                ),
            ),
        )
        .await
        .unwrap();
        assert!(result.unwrap_err().is::<SnapshotSidecarConflict>());
        assert_eq!(
            fs::read(live.join("model.safetensors")).unwrap(),
            SAFETENSORS_FIXTURE
        );
        assert_eq!(fs::read(main).unwrap(), old_ref);
    }

    #[tokio::test]
    async fn hf_repo_lock_does_not_create_checkout() -> anyhow::Result<()> {
        tokio::time::timeout(std::time::Duration::from_secs(5), async {
            let cache = TempDir::new()?;
            let repo = cache.path().join(STREAM_REPO);
            let lock = lock_hf_repo(cache.path(), STREAM_REPO).await?;
            assert!(!repo.try_exists()?);
            let contender = fs::File::options().write(true).open(
                cache
                    .path()
                    .join(".locks")
                    .join(format!("{STREAM_REPO}.dynamo-stream.lock")),
            )?;
            assert!(matches!(
                contender.try_lock(),
                Err(fs::TryLockError::WouldBlock)
            ));
            drop(lock);
            contender.try_lock()?;
            drop(contender);
            fs::create_dir(&repo)?;
            lock_hf_repo(cache.path(), STREAM_REPO).await?;
            assert!(repo.is_dir());
            Ok(())
        })
        .await?
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn hf_repo_lock_rejects_non_directory_checkouts() -> anyhow::Result<()> {
        tokio::time::timeout(std::time::Duration::from_secs(5), async {
            let cache = TempDir::new()?;
            let repo = cache.path().join(STREAM_REPO);
            fs::write(&repo, b"keep")?;
            let error = lock_hf_repo(cache.path(), STREAM_REPO).await.unwrap_err();
            assert_eq!(
                error
                    .downcast_ref::<std::io::Error>()
                    .map(std::io::Error::kind),
                Some(ErrorKind::AlreadyExists)
            );
            assert_eq!(fs::read(&repo)?, b"keep");
            fs::remove_file(&repo)?;
            let target = TempDir::new()?;
            fs::write(target.path().join("keep"), b"keep")?;
            for path in [target.path().to_owned(), target.path().join("absent")] {
                std::os::unix::fs::symlink(&path, &repo)?;
                let error = lock_hf_repo(cache.path(), STREAM_REPO).await.unwrap_err();
                assert_eq!(
                    error
                        .downcast_ref::<std::io::Error>()
                        .map(std::io::Error::kind),
                    Some(ErrorKind::AlreadyExists)
                );
                assert_eq!(fs::read_link(&repo)?, path);
                fs::remove_file(&repo)?;
            }
            assert_eq!(fs::read(target.path().join("keep"))?, b"keep");
            assert_eq!(fs::read_dir(target.path())?.count(), 1);
            Ok(())
        })
        .await?
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    #[test]
    fn hf_pipes_do_not_block_publication_or_tokenizer_discovery() -> anyhow::Result<()> {
        use std::{
            process::Command,
            time::{Duration, Instant},
        };
        const CHILD: &str = "DYNAMO_TEST_HF_REF_PIPE_CHILD";
        if let Some(marker) = env::var_os(CHILD) {
            let marker = PathBuf::from(marker);
            let cache = tempfile::tempdir_in(marker.parent().expect("parent-owned marker"))?;
            let repo = cache.path().join(STREAM_REPO);
            fs::create_dir_all(repo.join("refs"))?;
            let main = repo.join("refs/main");
            rustix::fs::mknodat(
                rustix::fs::CWD,
                &main,
                rustix::fs::FileType::Fifo,
                rustix::fs::Mode::RUSR | rustix::fs::Mode::WUSR,
                0,
            )?;
            let (staging, snapshot) = stage(
                cache.path(),
                "aaa",
                &[
                    ("config.json", b"{}"),
                    ("tokenizer.json", b"{}"),
                    ("model.safetensors", SAFETENSORS_FIXTURE),
                ],
            );
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()?;
            let error = {
                let _lock = runtime.block_on(lock_hf_repo(cache.path(), STREAM_REPO))?;
                publish_hf_snapshot(
                    &staging,
                    cache.path(),
                    STREAM_REPO,
                    &snapshot,
                    None,
                    false,
                    None,
                )
                .unwrap_err()
            };
            assert_eq!(
                error
                    .downcast_ref::<std::io::Error>()
                    .map(std::io::Error::kind),
                Some(ErrorKind::InvalidInput)
            );
            let contender = fs::File::options().write(true).open(
                cache
                    .path()
                    .join(".locks")
                    .join(format!("{STREAM_REPO}.dynamo-stream.lock")),
            )?;
            contender.try_lock()?;
            drop(contender);
            assert!(!repo.join("snapshots/aaa").exists());
            assert!(cached_stream_snapshot(&repo, false).is_err());
            std::os::unix::fs::symlink(&main, repo.join("tekken.json"))?;
            assert!(crate::model_card::TokenizerKind::tekken_from_disk(&repo)?.is_none());
            assert!(!shard_files_present(&main));
            fs::write(marker, b"complete")?;
            return Ok(());
        }
        let temp = tempfile::tempdir()?;
        let marker = temp.path().join("complete");
        let mut child = Command::new(env::current_exe()?)
            .args([
                "--exact",
                "hub::tests::hf_pipes_do_not_block_publication_or_tokenizer_discovery",
            ])
            .env(CHILD, &marker)
            .spawn()?;
        let start = Instant::now();
        let result = (|| {
            loop {
                if let Some(status) = child.try_wait()? {
                    anyhow::ensure!(status.success(), "HF FIFO child failed");
                    anyhow::ensure!(marker.is_file(), "HF FIFO child did not execute");
                    return Ok(());
                }
                if start.elapsed() > Duration::from_secs(3) {
                    anyhow::bail!("HF FIFO read blocked");
                }
                std::thread::sleep(Duration::from_millis(10));
            }
        })();
        if result.is_err() {
            let _ = child.kill();
            let _ = child.wait();
        }
        result
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn hf_repo_lock_rejects_fifos_without_blocking() -> anyhow::Result<()> {
        use rustix::fs::{CWD, FileType, Mode, mknodat};
        use std::os::unix::fs::{OpenOptionsExt as _, PermissionsExt as _};

        for (mode, reader) in [(0o600, false), (0o600, true), (0o400, false)] {
            if mode == 0o400 && unsafe { libc::geteuid() } == 0 {
                continue;
            }
            let cache = TempDir::new()?;
            let locks = cache.path().join(".locks");
            fs::create_dir(&locks)?;
            let path = locks.join(format!("{STREAM_REPO}.dynamo-stream.lock"));
            mknodat(CWD, &path, FileType::Fifo, Mode::RUSR | Mode::WUSR, 0)?;
            let _reader = reader
                .then(|| {
                    fs::File::options()
                        .read(true)
                        .custom_flags(libc::O_NONBLOCK)
                        .open(&path)
                })
                .transpose()?;
            fs::set_permissions(&path, fs::Permissions::from_mode(mode))?;
            let cache_path = cache.path().to_owned();
            let mut task =
                tokio::spawn(async move { lock_hf_repo(&cache_path, STREAM_REPO).await });
            let result = tokio::time::timeout(std::time::Duration::from_secs(1), &mut task).await;
            // Release a blocking open even on regression, before asserting or dropping the runtime.
            fs::set_permissions(&path, fs::Permissions::from_mode(0o600))?;
            let _peer = fs::File::options()
                .read(true)
                .write(true)
                .custom_flags(libc::O_NONBLOCK)
                .open(&path)?;
            let result = match result {
                Ok(result) => result?,
                Err(error) => {
                    let _ =
                        tokio::time::timeout(std::time::Duration::from_secs(3), &mut task).await?;
                    panic!("FIFO lock open blocked (mode {mode:o}, reader {reader}): {error}");
                }
            };
            assert!(result.is_err(), "FIFO was accepted as a lock");
        }
        Ok(())
    }

    #[serial_test::serial]
    #[tokio::test]
    async fn direct_hf_download_holds_the_publication_lock() {
        use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
        let cache = TempDir::new().unwrap();
        let hub = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let endpoint = format!("http://{}", hub.local_addr().unwrap());
        let serve = async {
            let (mut socket, _) = hub.accept().await.unwrap();
            let mut request = [0; 1024];
            assert!(socket.read(&mut request).await.unwrap() > 0);
            let repo = cache.path().join(STREAM_REPO);
            mx_cache::CacheConfig::from_path(cache.path())
                .unwrap()
                .clear_model("org/model", MxModelProvider::HuggingFace)
                .unwrap();
            fs::create_dir(&repo).unwrap();
            let lock_path = cache
                .path()
                .join(".locks")
                .join(format!("{STREAM_REPO}.dynamo-stream.lock"));
            let lock = fs::File::options()
                .read(true)
                .write(true)
                .open(lock_path)
                .unwrap();
            assert!(matches!(lock.try_lock(), Err(fs::TryLockError::WouldBlock)));
            socket
                .write_all(
                    b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                )
                .await
                .unwrap();
        };
        let direct = mx_download_direct(
            "org/model",
            MxModelProvider::HuggingFace,
            cache.path().to_owned(),
            false,
            true,
            None,
            None,
        );
        let env = [
            ("HF_ENDPOINT", Some(endpoint.as_str())),
            ("HF_HUB_OFFLINE", Some("0")),
        ];
        let (result, ()) = temp_env::async_with_vars(
            env,
            tokio::time::timeout(std::time::Duration::from_secs(10), async {
                tokio::join!(direct, serve)
            }),
        )
        .await
        .unwrap();
        assert!(result.is_err());
    }

    #[cfg(unix)]
    #[test]
    fn cache_overlap_checks_directory_identity() -> anyhow::Result<()> {
        let root = TempDir::new()?;
        let hf = root.path().join("hf");
        let other = root.path().join("other");
        let alias = root.path().join("alias");
        fs::create_dir(&hf)?;
        fs::create_dir(&other)?;
        std::os::unix::fs::symlink(&hf, &alias)?;
        // Exercise the identity check with distinct names, independent of canonicalization.
        assert!(cache_paths_overlap(&hf, &alias));
        fs::create_dir(hf.join("private"))?;
        assert!(cache_paths_overlap(&alias, &hf.join("private")));
        assert!(cache_paths_overlap(&hf.join("private"), &alias));
        assert!(!cache_paths_overlap(&hf, &other));
        assert!(!cache_paths_overlap(&hf, &other.join("missing")));
        assert!(cache_paths_overlap(&hf, &hf.join("subdir")));
        Ok(())
    }

    #[test]
    fn relative_cache_path_does_not_need_to_exist() -> anyhow::Result<()> {
        let name = TempDir::new()?;
        let relative = PathBuf::from(name.path().file_name().unwrap()).join("hub");
        let expected = std::env::current_dir()?.canonicalize()?.join(&relative);
        assert!(!relative.exists());
        assert_eq!(canonical_cache_path(&relative)?, expected);
        assert!(!relative.exists());
        Ok(())
    }

    #[test]
    fn published_sentencepiece_snapshot_is_reusable() -> anyhow::Result<()> {
        for (config, tokenizer, ignore_weights) in [
            ("config.json", "spm.model", true),
            ("config.json", "spm.model", false),
            ("config.json", "spiece.model", true),
            ("config.json", "spiece.model", false),
            ("config.json", "tokenizer.model", true),
            ("config.json", "tokenizer.model", false),
            ("config.json", "sentencepiece.bpe.model", true),
            ("config.json", "sentencepiece.bpe.model", false),
            ("params.json", "tokenizer.model.v3", false),
            ("config.json", "tokenizer.model.v3", true),
            ("config.json", "tokenizer.model.v3", false),
        ] {
            let cache = TempDir::new()?;
            if ignore_weights {
                let previous = build_hf_cache(cache.path(), "org/model", &[]);
                fs::write(previous.join("model.gguf"), gguf_fixture(None, None))?;
            }
            let (staging, snapshot) = stage(
                cache.path(),
                "aaa",
                &[(config, b"{}"), (tokenizer, b"tokenizer")],
            );
            if config == "config.json" {
                assert!(stream_metadata_present(&snapshot)?);
                fs::write(snapshot.join("tokenizer.json"), [])?;
            }
            if !ignore_weights {
                fs::write(snapshot.join("pytorch_model.bin"), b"weights")?;
            }
            let published = publish_hf_snapshot(
                &staging,
                cache.path(),
                STREAM_REPO,
                &snapshot,
                None,
                ignore_weights,
                None,
            )?;
            assert_eq!(
                cached_stream_snapshot(&cache.path().join(STREAM_REPO), ignore_weights)?,
                Some(published)
            );
        }
        Ok(())
    }

    #[test]
    fn incomplete_stream_is_not_published() -> anyhow::Result<()> {
        let cache = TempDir::new()?;
        let (staging, snapshot) = stage(
            cache.path(),
            "aaa",
            &[("config.json", b"{}"), ("tokenizer_config.json", b"{}")],
        );
        let publish = |ignore_weights| {
            publish_hf_snapshot(
                &staging,
                cache.path(),
                STREAM_REPO,
                &snapshot,
                None,
                ignore_weights,
                None,
            )
        };
        assert!(!publish(false).unwrap_err().is::<SnapshotInstallFailed>());
        assert!(publish(true).unwrap_err().is::<SnapshotInstallFailed>());
        fs::write(snapshot.join("pytorch_model.bin"), b"weights")?;
        assert!(publish(false).unwrap_err().is::<SnapshotInstallFailed>());
        assert!(!cache.path().join(STREAM_REPO).join("refs/main").exists());
        Ok(())
    }

    #[test]
    fn numbered_mistral_weights_publish_only_when_complete() -> anyhow::Result<()> {
        let cache = TempDir::new()?;
        let root = cache.path();
        let tekken = fs::read(
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../frontend/llm/tests/data/sample-models/mock-mistral-tekken/tekken.json"),
        )?;
        let (staging, snapshot) = stage(
            root,
            "aaa",
            &[
                ("params.json", b"{}"),
                ("tekken.json", tekken.as_slice()),
                (
                    "consolidated-00001-of-00002.safetensors",
                    SAFETENSORS_FIXTURE,
                ),
                (
                    "consolidated-00002-of-00003.safetensors",
                    b"different total",
                ),
            ],
        );
        let standalone = snapshot.join("consolidated.safetensors");
        fs::write(&standalone, b"x")?;
        assert!(!stream_weights_present(&snapshot, false)?);
        fs::write(&standalone, SAFETENSORS_FIXTURE)?;
        assert!(stream_weights_present(&snapshot, false)?);
        fs::remove_file(standalone)?;
        let publish =
            || publish_hf_snapshot(&staging, root, STREAM_REPO, &snapshot, None, false, None);
        assert!(publish().is_err());
        assert!(!root.join(STREAM_REPO).join("refs/main").exists());
        let second = snapshot.join("consolidated-00002-of-00002.safetensors");
        fs::write(&second, b"")?;
        assert!(!stream_weights_present(&snapshot, false)?);
        fs::write(
            &second,
            &SAFETENSORS_V_FIXTURE[..SAFETENSORS_V_FIXTURE.len() - 1],
        )?;
        assert!(!stream_weights_present(&snapshot, false)?);
        fs::write(second, SAFETENSORS_V_FIXTURE)?;

        let index = snapshot.join("model.safetensors.index.json");
        fs::write(&index, r#"{"weight_map":{"w":"named.safetensors"}}"#)?;
        assert!(!stream_weights_present(&snapshot, false)?);
        let consolidated_index = snapshot.join("consolidated.safetensors.index.json");
        fs::rename(index, &consolidated_index)?;
        fs::write(snapshot.join("named.safetensors"), SAFETENSORS_FIXTURE)?;
        assert!(stream_weights_present(&snapshot, false)?);
        fs::remove_file(consolidated_index)?;

        let live = publish()?;
        assert_eq!(
            cached_stream_snapshot(&root.join(STREAM_REPO), false)?,
            Some(live)
        );
        Ok(())
    }

    #[test]
    fn default_publication_requires_parseable_metadata() -> anyhow::Result<()> {
        for ignore_weights in [true, false] {
            for filtered in [true, false] {
                for (config, tokenizer, valid) in [
                    (b"{".as_slice(), false),
                    (b"\xff".as_slice(), false),
                    (br#"{text_config:{vocab_size:"bad"}}"#.as_slice(), false),
                    (b"{vocab_size:-1}".as_slice(), false),
                    (b"{text_config:{vocab_size:123},future:NaN}".as_slice(), true),
                    (b"{max_position_embeddings:null}".as_slice(), false),
                    (br#"{max_position_embeddings:4096,text_config:{max_position_embeddings:"bad"}}"#.as_slice(),false),
                    (b"{max_position_embeddings:4096,text_config:{max_position_embeddings:null}}".as_slice(),true),
                    (
                        b"{text_config:{max_position_embeddings:null}}".as_slice(),
                        false,
                    ),
                    (
                        b"{max_position_embeddings:4096, extra:NaN}".as_slice(),
                        true,
                    ),
                    (b"{}".as_slice(), true),
                    (
                        b"{ /* JSON5 */ future: Infinity, other: NaN, }".as_slice(),
                        true,
                    ),
                ]
                .into_iter()
                .map(|(config, valid)| (config, b"{}".as_slice(), valid))
                .chain([(b"{}".as_slice(), b"{".as_slice(), false)])
                {
                    let cache = TempDir::new()?;
                    let (staging, snapshot) = stage(
                        cache.path(),
                        "aaa",
                        &[
                            ("config.json", config),
                            ("tokenizer.json", tokenizer),
                            ("model.safetensors", SAFETENSORS_FIXTURE),
                        ],
                    );
                    let artifact =
                        |path: &Path, _: Option<&Path>| path.join("config.json").is_file();
                    let filter = filtered.then_some(&artifact as &SnapshotFilter);
                    let result = publish_hf_snapshot(
                        &staging,
                        cache.path(),
                        STREAM_REPO,
                        &snapshot,
                        Some("aaa"),
                        ignore_weights,
                        filter,
                    );
                    assert_eq!(
                        result.is_ok(),
                        valid || filtered,
                        "ignore_weights={ignore_weights}, filtered={filtered}, config={config:?}"
                    );
                    if !valid && filtered && (ignore_weights || tokenizer == b"{") {
                        assert!(!cache.path().join(STREAM_REPO).join("refs/main").exists());
                    }
                    if !valid && !filtered {
                        assert!(!result.unwrap_err().is::<SnapshotInstallFailed>());
                        assert!(!cache.path().join(STREAM_REPO).join("refs/main").exists());
                        assert!(
                            !cache
                                .path()
                                .join(STREAM_REPO)
                                .join("snapshots/aaa")
                                .exists()
                        );
                    }
                }
            }
        }

        Ok(())
    }

    #[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
    #[test]
    fn same_revision_publication_checks_config() -> anyhow::Result<()> {
        // A full same-revision stream may need retained weights before its final check.
        let cache = TempDir::new()?;
        let repo = cache.path().join(STREAM_REPO);
        let live = repo.join("snapshots/aaa");
        fs::create_dir_all(&live)?;
        for (name, bytes) in [
            ("config.json", b"{}".as_slice()),
            ("tokenizer.json", b"{}".as_slice()),
            ("model.safetensors", SAFETENSORS_FIXTURE),
        ] {
            fs::write(live.join(name), bytes)?;
        }
        fs::create_dir(repo.join("refs"))?;
        fs::write(repo.join("refs/main"), b"aaa\n")?;
        let (staging, snapshot) = stage(
            cache.path(),
            "aaa",
            &[("config.json", b"{"), ("tokenizer.json", b"{}")],
        );
        assert!(
            publish_hf_snapshot(
                &staging,
                cache.path(),
                STREAM_REPO,
                &snapshot,
                Some("aaa"),
                false,
                None,
            )
            .is_err()
        );
        assert_eq!(fs::read(live.join("config.json"))?, b"{}");
        assert_eq!(
            fs::read(live.join("model.safetensors"))?,
            SAFETENSORS_FIXTURE
        );
        assert_eq!(fs::read(repo.join("refs/main"))?, b"aaa\n");

        // Filtered and independent GGUF downloads can include an unrelated config.
        for (filtered, incoming, expected) in [
            (true, b"{".as_slice(), b"{}".as_slice()),
            (false, b"{", b"{}"),
            (true, b"{max_position_embeddings:null}", b"{}"),
            (true, b"{x:1}", b"{x:1}"),
            (false, b"{x:2}", b"{x:2}"),
        ] {
            let (staging, snapshot) = stage(
                cache.path(),
                "aaa",
                &[("config.json", incoming), ("generation_config.json", b"{}")],
            );
            if !filtered {
                fs::write(snapshot.join("model.gguf"), gguf_fixture(None, None))?;
            }
            let artifact =
                |dir: &Path, _: Option<&Path>| dir.join("generation_config.json").is_file();
            publish_hf_snapshot(
                &staging,
                cache.path(),
                STREAM_REPO,
                &snapshot,
                Some("aaa"),
                filtered,
                filtered.then_some(&artifact as &SnapshotFilter),
            )?;
            assert_eq!(fs::read(live.join("config.json"))?, expected);
            assert!(live.join("generation_config.json").is_file());
        }

        #[cfg(unix)]
        {
            let config = live.join("config.json");
            let target = live.join("config.data");
            fs::rename(&config, &target)?;
            std::os::unix::fs::symlink(&target, live.join("alias"))?;
            std::os::unix::fs::symlink("alias", &config)?;
            for (data, advertised, valid) in [
                (b"{".as_slice(), None, false),
                (b"{x:4}", Some(b"{x:2}"), false),
                (b"{x:3}", Some(b"{x:3}"), true),
            ] {
                let (staging, snapshot) = stage(
                    cache.path(),
                    "aaa",
                    &[("config.data", data), ("generation_config.json", b"{}")],
                );
                let result = publish_hf_snapshot(
                    &staging,
                    cache.path(),
                    STREAM_REPO,
                    &snapshot,
                    Some("aaa"),
                    true,
                    Some(&move |dir, live| {
                        dir.join("generation_config.json").is_file()
                            && advertised.is_none_or(|expected| {
                                staged_file(dir, Path::new("config.json"), live)
                                    .and_then(fs::read)
                                    .is_ok_and(|b| b == expected)
                            })
                    }),
                );
                assert_eq!(result.is_ok(), valid, "{result:?}");
                assert_eq!(fs::read(&config)?, if valid { data } else { b"{x:2}" });
            }
        }
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn config_validation_preserves_independent_gguf_and_io_errors() -> anyhow::Result<()> {
        use std::os::unix::fs::PermissionsExt as _;
        for ignore_weights in [false, true] {
            for gguf in [false, true] {
                for unreadable in [false, true] {
                    let cache = TempDir::new()?;
                    let (staging, snapshot) = stage(
                        cache.path(),
                        "aaa",
                        &[
                            ("config.json", b"{"),
                            ("tokenizer.json", b"{}"),
                            ("model.safetensors", SAFETENSORS_FIXTURE),
                        ],
                    );
                    if gguf {
                        fs::write(snapshot.join("model.gguf"), gguf_fixture(None, None))?;
                    }
                    if unreadable {
                        let path = snapshot.join("config.json");
                        fs::set_permissions(&path, fs::Permissions::from_mode(0o000))?;
                        if fs::File::open(&path).is_ok() {
                            continue;
                        }
                    }
                    let result = publish_hf_snapshot(
                        &staging,
                        cache.path(),
                        STREAM_REPO,
                        &snapshot,
                        Some("aaa"),
                        ignore_weights,
                        None,
                    );
                    if gguf && !ignore_weights {
                        assert!(result.is_ok(), "{result:?}");
                    } else if unreadable {
                        assert_eq!(
                            result
                                .unwrap_err()
                                .downcast_ref::<std::io::Error>()
                                .map(std::io::Error::kind),
                            Some(ErrorKind::PermissionDenied)
                        );
                    } else {
                        assert!(result.is_err());
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn native_metadata_requires_absent_or_readable_hf_config() -> anyhow::Result<()> {
        let cache = TempDir::new()?;
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../frontend/llm/tests/data/sample-models/mock-mistral-tekken/tekken.json");
        let tekken = fs::read(fixture)?;
        let (staging, snapshot) = stage(
            cache.path(),
            "aaa",
            &[
                ("params.json", b"{}"),
                ("tekken.json", tekken.as_slice()),
                ("consolidated.safetensors", SAFETENSORS_FIXTURE),
            ],
        );
        let dir = snapshot.as_path();
        assert!(stream_metadata_present(dir)?);
        fs::write(dir.join("tekken.json"), b"not json")?;
        assert!(
            publish_hf_snapshot(
                &staging,
                cache.path(),
                STREAM_REPO,
                dir,
                Some("aaa"),
                false,
                None
            )
            .is_err()
        );
        assert!(!cache.path().join(STREAM_REPO).join("refs/main").exists());
        fs::write(dir.join("tekken.json"), &tekken)?;
        for version in ["v11", "v99"] {
            let mut metadata: serde_json::Value = serde_json::from_slice(&tekken)?;
            metadata["config"]["version"] = version.into();
            metadata["future"] = serde_json::json!({"extension": true});
            fs::write(dir.join("tekken.json"), serde_json::to_vec(&metadata)?)?;
            assert!(stream_metadata_present(dir)?);
        }
        fs::write(dir.join("tekken.json"), b"not json")?;
        let spm = fs::read(
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../frontend/llm/tests/data/sample-models/TinyLlama_v1.1/tokenizer.model"),
        )?;
        for name in ["tokenizer.model", "tokenizer.model.v3"] {
            let path = dir.join(name);
            fs::write(&path, &spm)?;
            assert!(stream_metadata_present(dir)?);
            fs::remove_file(path)?;
        }
        fs::write(dir.join("tekken.json"), &tekken)?;
        let config = dir.join("config.json");
        fs::create_dir(&config)?;
        assert!(!stream_metadata_present(dir)?);
        assert!(
            publish_hf_snapshot(
                &staging,
                cache.path(),
                STREAM_REPO,
                dir,
                Some("aaa"),
                false,
                None
            )
            .is_err()
        );
        assert!(!cache.path().join(STREAM_REPO).join("refs/main").exists());
        fs::remove_dir(&config)?;
        fs::write(&config, [])?;
        assert!(stream_metadata_present(dir).is_err());
        fs::write(&config, b"{}")?;
        assert!(stream_metadata_present(dir)?);
        fs::write(dir.join("tekken.json"), b"not json")?;
        let artifact = |path: &Path, _: Option<&Path>| {
            fs::read(path.join("tekken.json")).is_ok_and(|bytes| bytes == b"not json")
        };
        publish_hf_snapshot(
            &staging,
            cache.path(),
            STREAM_REPO,
            dir,
            Some("aaa"),
            true,
            Some(&artifact),
        )?;
        Ok(())
    }

    #[test]
    fn empty_hf_tokenizer_requires_valid_native_metadata() -> anyhow::Result<()> {
        let cache = TempDir::new()?;
        let dir = cache.path();
        fs::write(dir.join("config.json"), b"{}")?;
        fs::write(dir.join("params.json"), b"{}")?;
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../frontend/llm/tests/data/sample-models/mock-mistral-tekken/tekken.json");
        let mut tekken: serde_json::Value = serde_json::from_slice(&fs::read(fixture)?)?;
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStrExt as _;
            let raw = dir.join(std::ffi::OsStr::from_bytes(b"name-\xff.tiktoken"));
            fs::write(&raw, [])?;
            for version in ["v11", "v13", "v15"] {
                tekken["config"]["version"] = version.into();
                fs::write(dir.join("tekken.json"), serde_json::to_vec(&tekken)?)?;
                assert_eq!(
                    stream_metadata_present(dir).is_ok_and(|ready| ready),
                    version != "v11"
                );
            }
            fs::remove_file(raw)?;
        }
        for name in ["tokenizer.json", "tiktoken.model", "vocab.tiktoken"] {
            let tokenizer = dir.join(name);
            fs::write(&tokenizer, [])?;
            for version in ["v11", "v13", "v15", "v99"] {
                tekken["config"]["version"] = version.into();
                fs::write(dir.join("tekken.json"), serde_json::to_vec(&tekken)?)?;
                assert!(stream_metadata_present(dir)?);
                assert!(stream_model_ready(dir, true)?);
                fs::write(dir.join("model.safetensors"), SAFETENSORS_FIXTURE)?;
                assert!(stream_model_ready(dir, false)?);
                assert!(hf_safetensors_ready(dir)?);
                fs::write(dir.join("model.safetensors"), [])?;
                fs::write(dir.join("model.gguf"), gguf_fixture(None, None))?;
                assert!(stream_model_ready(dir, false)?);
                assert!(hf_safetensors_ready(dir)?);
                // A healthy HF tokenizer keeps the canonical checkpoint's precedence.
                fs::write(&tokenizer, b"{}")?;
                assert!(!stream_model_ready(dir, false)?);
                assert!(!hf_safetensors_ready(dir)?);
                fs::write(&tokenizer, [])?;
                // Native-only metadata also keeps its previous checkpoint precedence.
                fs::remove_file(dir.join("config.json"))?;
                assert!(!stream_model_ready(dir, false)?);
                assert!(!hf_safetensors_ready(dir)?);
                fs::write(dir.join("config.json"), b"{}")?;
                fs::remove_file(dir.join("model.gguf"))?;
                assert!(!stream_model_ready(dir, false)?);
                fs::remove_file(dir.join("model.safetensors"))?;
            }
            fs::remove_file(tokenizer)?;
        }
        fs::write(dir.join("tokenizer.json"), [])?;
        fs::write(dir.join("tekken.json"), b"not json")?;
        assert!(stream_metadata_present(dir).is_err());
        #[cfg(unix)]
        {
            let path = dir.join("tekken.json");
            fs::remove_file(&path)?;
            let _socket = std::os::unix::net::UnixListener::bind(&path)?;
            assert!(stream_metadata_present(dir).is_err());
        }
        fs::remove_file(dir.join("tokenizer.json"))?;
        fs::write(dir.join("tiktoken.model"), [])?;
        assert!(stream_metadata_present(dir).is_err());
        fs::remove_file(dir.join("tiktoken.model"))?;
        fs::write(dir.join("tokenizer.json"), [])?;
        fs::remove_file(dir.join("tekken.json"))?;
        fs::write(dir.join("tekken.json"), [])?;
        let native = dir.join("tokenizer.model.v3");
        fs::write(&native, b"native tokenizer")?;
        assert!(stream_metadata_present(dir)?);
        assert!(stream_model_ready(dir, true)?);
        fs::write(dir.join("model.safetensors"), SAFETENSORS_FIXTURE)?;
        assert!(stream_model_ready(dir, false)?);
        fs::remove_file(native)?;
        let error = stream_metadata_present(dir).unwrap_err();
        let error = error.downcast::<std::io::Error>()?;
        assert_eq!(error.kind(), ErrorKind::InvalidData);
        assert!(error.to_string().contains("tekken.json"));
        Ok(())
    }

    #[test]
    fn empty_metadata_does_not_make_a_stream_ready() -> anyhow::Result<()> {
        for (config, tokenizer) in [
            ("config.json", "tokenizer.json"),
            ("config.json", "example.tiktoken"),
            ("params.json", "tokenizer.model.v3"),
        ] {
            let cache = TempDir::new()?;
            let dir = cache.path();
            fs::write(dir.join(config), [])?;
            fs::write(dir.join(tokenizer), b"tokenizer")?;
            let error = stream_metadata_present(dir).unwrap_err();
            assert_eq!(
                error.downcast::<std::io::Error>()?.kind(),
                ErrorKind::InvalidData
            );
            fs::write(dir.join(config), b"{}")?;
            assert!(stream_metadata_present(dir)?);
            fs::write(dir.join(tokenizer), [])?;
            let error = stream_metadata_present(dir).unwrap_err();
            assert_eq!(
                error.downcast::<std::io::Error>()?.kind(),
                ErrorKind::InvalidData
            );
        }
        Ok(())
    }

    #[test]
    fn auxiliary_export_does_not_satisfy_full_request() -> anyhow::Result<()> {
        let cache = TempDir::new()?;
        let snapshot = cache.path();
        fs::write(snapshot.join("config.json"), "{}")?;
        fs::write(snapshot.join("tokenizer.json"), "{}")?;
        // GPT-2 metadata can contain a TFLite export; training args are not weights either.
        fs::write(snapshot.join("64.tflite"), b"auxiliary export")?;
        for aux in [
            "training_args.bin",
            "optimizer.bin",
            "optimizer-00001-of-00001.bin",
            "adapter_model.safetensors",
            "adapter_model-00001-of-00001.safetensors",
        ] {
            fs::write(snapshot.join(aux), b"auxiliary state")?;
        }
        assert!(stream_model_ready(snapshot, true)?);
        assert!(!stream_model_ready(snapshot, false)?);
        Ok(())
    }

    fn gguf_fixture(split_count: Option<u16>, artifact_type: Option<&str>) -> Vec<u8> {
        // GGUF v3 with one 32-element Q4_0 block (a scale and 16 packed bytes).
        let mut gguf = b"GGUF".to_vec();
        gguf.extend(3_u32.to_le_bytes());
        gguf.extend(1_u64.to_le_bytes()); // tensor count
        let entries = u64::from(split_count.is_some()) + u64::from(artifact_type.is_some());
        gguf.extend(entries.to_le_bytes());
        if let Some(kind) = artifact_type {
            gguf.extend(12_u64.to_le_bytes());
            gguf.extend(b"general.type");
            gguf.extend(8_u32.to_le_bytes()); // STRING
            gguf.extend((kind.len() as u64).to_le_bytes());
            gguf.extend(kind.as_bytes());
        }
        if let Some(count) = split_count {
            gguf.extend(11_u64.to_le_bytes());
            gguf.extend(b"split.count");
            gguf.extend(2_u32.to_le_bytes()); // UINT16
            gguf.extend(count.to_le_bytes());
        }
        gguf.extend(1_u64.to_le_bytes());
        gguf.push(b'w');
        gguf.extend(1_u32.to_le_bytes());
        gguf.extend(32_u64.to_le_bytes());
        gguf.extend(2_u32.to_le_bytes()); // Q4_0
        gguf.extend(0_u64.to_le_bytes());
        gguf.resize(gguf.len().next_multiple_of(32), 0); // tensor data is 32-byte aligned
        gguf.extend([0; 18]);
        gguf
    }

    fn gguf_tensorless_fixture() -> [u8; 32] {
        let mut header = [0; 32];
        header[..8].copy_from_slice(b"GGUF\x03\0\0\0");
        header
    }

    #[tokio::test]
    async fn shared_offline_gguf_adapter_does_not_hide_complete_revision() -> anyhow::Result<()> {
        let root = TempDir::new()?;
        let full = root.path().join("snapshots/aaa");
        let selected = root.path().join("snapshots/bbb");
        fs::create_dir_all(&full)?;
        fs::create_dir_all(&selected)?;
        fs::write(full.join("model.safetensors"), SAFETENSORS_FIXTURE)?;
        fs::write(selected.join("config.json"), b"{}")?;
        fs::write(selected.join("tokenizer.json"), b"{}")?;
        let gguf = selected.join("tiny.gguf");
        for (kind, expected) in [
            (Some("adapter"), Some(false)),
            (Some("future"), None),
            (Some("imatrix"), Some(false)),
            (Some("model"), Some(true)),
            (None, Some(true)),
        ] {
            fs::write(&gguf, gguf_fixture(None, kind))?;
            assert_eq!(shared_offline_weights_ready(&selected)?, expected);
            assert!(stream_model_ready(&selected, true)?);
            let recovered =
                recover_published_snapshot(selected.clone(), None, false, None, true, None).await?;
            assert_eq!(
                &recovered,
                if expected == Some(false) {
                    &full
                } else {
                    &selected
                }
            );
        }
        let valid = gguf_fixture(None, None);
        for incomplete in [
            &valid[..valid.len() - 1],
            b"GGUF\x02\0\0\0",
            b"GGUF\x03\0\0\0",
            &gguf_tensorless_fixture(),
        ] {
            fs::write(&gguf, incomplete)?;
            assert!(stream_model_ready(&selected, true)?);
            assert_eq!(shared_offline_weights_ready(&selected)?, Some(false));
            assert_eq!(
                recover_published_snapshot(selected.clone(), None, false, None, true, None).await?,
                full
            );
        }
        fs::write(selected.join("legacy.safetensors"), SAFETENSORS_FIXTURE)?;
        assert_eq!(shared_offline_weights_ready(&selected)?, None);
        fs::remove_file(selected.join("legacy.safetensors"))?;
        fs::write(&gguf, b"GGUF")?;
        assert_eq!(shared_offline_weights_ready(&selected)?, None);
        fs::remove_file(&gguf)?;
        let named_part = selected.join("tiny-00001-of-00002.gguf");
        fs::write(&named_part, gguf_tensorless_fixture())?;
        assert_eq!(shared_offline_weights_ready(&selected)?, None);
        fs::remove_file(named_part)?;
        fs::write(&gguf, gguf_tensorless_fixture())?;
        let legacy = selected.join("legacy.safetensors");
        fs::write(&legacy, SAFETENSORS_FIXTURE)?;
        assert_eq!(shared_offline_weights_ready(&selected)?, None);
        fs::remove_file(legacy)?;
        fs::write(selected.join("model.safetensors"), SAFETENSORS_FIXTURE)?;
        assert_eq!(shared_offline_weights_ready(&selected)?, Some(true));
        Ok(())
    }

    #[test]
    fn one_part_gguf_uses_standalone_metadata() -> anyhow::Result<()> {
        let dir = TempDir::new()?;
        for name in ["tiny.gguf", "tiny-00001-of-00001.gguf"] {
            let path = dir.path().join(name);
            for count in [None, Some(0), Some(1), Some(2)] {
                let bytes = gguf_fixture(count, None);
                fs::write(&path, &bytes)?;
                assert_eq!(
                    gguf_weights_complete(dir.path(), name, None)?,
                    count != Some(2)
                );
                fs::write(&path, &bytes[..bytes.len() - 1])?;
                assert!(!gguf_weights_complete(dir.path(), name, None)?);
            }
            fs::remove_file(path)?;
        }
        Ok(())
    }

    #[test]
    fn split_gguf_requires_matching_complete_parts() -> anyhow::Result<()> {
        use gguf_rs_lib::prelude::{
            GGUFBuilder,
            MetadataValue::{I32, U16},
        };

        let cache = TempDir::new()?;
        let dir = cache.path();
        let part = |index, tensors, tensor: &str| -> anyhow::Result<Vec<u8>> {
            let (bytes, _) = GGUFBuilder::new()
                .add_metadata("split.no", U16(index))
                .add_metadata("split.count", U16(2))
                .add_metadata("split.tensors.count", I32(tensors))
                .add_f32_tensor(tensor, vec![1], vec![1.0])?
                .build_to_bytes()?;
            Ok(bytes)
        };
        fs::write(dir.join("tiny-00001-of-00002.gguf"), part(0, 2, "a")?)?;
        assert!(!stream_model_ready(dir, false)?);
        let second = dir.join("tiny-00002-of-00002.gguf");
        for invalid in [part(0, 2, "b")?, part(1, 3, "b")?, part(1, 2, "a")?] {
            fs::write(&second, invalid)?;
            assert!(!stream_model_ready(dir, false)?);
        }
        let mut valid = part(1, 2, "b")?;
        fs::write(&second, &valid)?;
        assert!(stream_model_ready(dir, false)?);
        valid.truncate(valid.len() - 32);
        fs::write(second, valid)?;
        assert!(!stream_model_ready(dir, false)?);
        Ok(())
    }

    #[test]
    fn standalone_gguf_is_ready_without_sidecar_metadata() -> anyhow::Result<()> {
        let dir = TempDir::new()?;
        let snapshot = build_hf_cache(dir.path(), "org/model", &[]);
        let repo = dir.path().join(STREAM_REPO);
        let path = snapshot.join("model.gguf");
        for (count, kind, expected) in [
            (None, None, true),
            (Some(1), Some("model"), true),
            (Some(2), Some("model"), false),
            (None, Some("adapter"), false),
            (Some(0), None, true),
            (None, Some("imatrix"), false),
        ] {
            fs::write(&path, gguf_fixture(count, kind))?;
            assert_eq!(
                cached_stream_snapshot(&repo, false)?.as_deref(),
                expected.then_some(snapshot.as_path()),
                "{count:?}, {kind:?}"
            );
            assert!(cached_stream_snapshot(&repo, true)?.is_none());
        }
        fs::remove_file(&path)?;
        #[cfg(unix)]
        {
            let checkpoint = snapshot.join("model.safetensors");
            std::os::unix::fs::symlink("model.safetensors", &checkpoint)?;
            assert!(hf_safetensors_ready(&snapshot).is_err());
            fs::write(&path, gguf_fixture(None, None))?;
            assert!(hf_safetensors_ready(&snapshot)?);
            fs::remove_file(&path)?;
            fs::remove_file(checkpoint)?;
        }
        fs::write(snapshot.join("model.safetensors"), b"weights")?;
        assert!(cached_stream_snapshot(&repo, false)?.is_none());
        Ok(())
    }

    #[test]
    fn stream_index_requires_shards_in_the_index_format() -> anyhow::Result<()> {
        let dir = TempDir::new()?;
        let dir = dir.path();
        fs::create_dir(dir.join("weights"))?;
        fs::write(dir.join("config.json"), b"{}")?;
        fs::write(dir.join("weights/part.bin"), b"fixture")?;
        fs::write(dir.join("blob"), SAFETENSORS_FIXTURE)?;
        #[cfg(unix)]
        std::os::unix::fs::symlink("../blob", dir.join("weights/part.safetensors"))?;
        #[cfg(not(unix))]
        fs::copy(dir.join("blob"), dir.join("weights/part.safetensors"))?;
        for (index, same_format, other_format) in [
            (
                "model.safetensors.index.json",
                "weights/part.safetensors",
                "weights/part.bin",
            ),
            (
                "pytorch_model.bin.index.json",
                "weights/part.bin",
                "weights/part.safetensors",
            ),
        ] {
            for (name, expected) in [
                (same_format, true),
                (&format!("./{same_format}"), true),
                (&format!("weights/../{same_format}"), false),
                (dir.join(same_format).to_str().unwrap(), false),
                (other_format, false),
                ("config.json", false),
            ] {
                fs::write(
                    dir.join(index),
                    serde_json::json!({"weight_map":{"w":name}}).to_string(),
                )?;
                assert_eq!(
                    stream_index_complete(dir, index)?,
                    expected,
                    "{index}: {name}"
                );
            }
        }

        for extension in ["pt", "pth"] {
            let shard = format!("weights/part.{extension}");
            fs::write(dir.join(&shard), b"fixture")?;
            let index = "pytorch_model.bin.index.json";
            fs::write(
                dir.join(index),
                serde_json::json!({"weight_map":{"w":shard}}).to_string(),
            )?;
            assert!(stream_index_complete(dir, index)?);
            fs::write(dir.join(&shard), [])?;
            assert!(!stream_index_complete(dir, index)?);
        }
        Ok(())
    }

    #[test]
    fn standalone_gguf_weights_accept_quantized_names() -> anyhow::Result<()> {
        let cache = TempDir::new()?;
        let snapshot = cache.path();
        fs::write(snapshot.join("config.json"), "{}")?;
        fs::write(snapshot.join("tokenizer.json"), "{}")?;
        let mut gguf = gguf_fixture(None, None);
        fs::write(
            snapshot.join("model.safetensors.index.json"),
            r#"{"weight_map":{"w":"missing-shard.safetensors"}}"#,
        )?;
        for (name, expected) in [
            ("model.gguf", true),
            ("tiny-Q4_K_M.gguf", true),
            ("Tree-of-Thought-Q4.gguf", true),
            ("tiny-00001-of-00001.gguf", true),
            ("tiny-00001-of-00002.gguf", false),
            ("mmproj-tiny-F16.gguf", false),
        ] {
            let path = snapshot.join(name);
            fs::write(&path, &gguf)?;
            assert_eq!(stream_model_ready(snapshot, false)?, expected, "{name}");
            fs::remove_file(path)?;
        }
        let path = snapshot.join("tokenizer.gguf");
        gguf[4..8].copy_from_slice(&2_u32.to_le_bytes());
        fs::write(&path, &gguf)?;
        assert!(stream_model_ready(snapshot, false)?); // little-endian GGUF v2
        for length in [25, 64, gguf.len() - 1] {
            fs::write(&path, &gguf[..length])?;
            assert!(
                !stream_model_ready(snapshot, false)?,
                "truncated at {length}"
            );
        }
        gguf.truncate(24);
        fs::write(&path, &gguf)?;
        assert!(!stream_model_ready(snapshot, false)?); // only a header was written
        gguf[8..16].fill(0);
        gguf.resize(32, 0); // padded empty GGUF with no tensors
        fs::write(path, gguf)?;
        assert!(!stream_model_ready(snapshot, false)?);
        Ok(())
    }

    #[test]
    fn shared_incomplete_onnx_keeps_independent_sidecar_exports() -> anyhow::Result<()> {
        use prost::encoding::{WireType, encode_key, encode_varint};

        let message = |number, bytes: &[u8], parent: &mut Vec<u8>| {
            encode_key(number, WireType::LengthDelimited, parent);
            encode_varint(bytes.len() as u64, parent);
            parent.extend_from_slice(bytes);
        };
        let dir = TempDir::new()?;
        let mut tensor = b"\x08\x01\x10\x01\x70\x01".to_vec();
        message(13, b"\x0a\x08location\x12\x08data.bin", &mut tensor);
        message(13, b"\x0a\x06length\x12\x049999", &mut tensor);
        let mut graph = Vec::new();
        message(5, &tensor, &mut graph);
        let mut model = vec![0x08, 8];
        message(7, &graph, &mut model);
        fs::write(dir.path().join("alternative.onnx"), model)?;
        let invalid = dir.path().join("model.onnx");
        // Attribute length overruns its NodeProto before any external refs can be read.
        fs::write(&invalid, [0x08, 8, 0x3a, 4, 0x0a, 2, 0x2a, 1])?;
        assert_eq!(shared_offline_weights_ready(dir.path())?, Some(false));
        fs::write(dir.path().join("data.bin"), gguf_fixture(None, None))?;
        assert_eq!(shared_offline_weights_ready(dir.path())?, None);
        fs::write(&invalid, [])?;
        assert_eq!(shared_offline_weights_ready(dir.path())?, None);
        fs::remove_file(dir.path().join("data.bin"))?;
        assert_eq!(shared_offline_weights_ready(dir.path())?, Some(false));

        let mut tensor = b"\x08\x7f\x10\x01\x70\x01".to_vec();
        message(3, &[16, 1], &mut tensor);
        message(13, b"\x0a\x08location\x12\x08data.bin", &mut tensor);
        let mut graph = Vec::new();
        message(5, &tensor, &mut graph);
        let mut model = vec![0x08, 8];
        message(7, &graph, &mut model);
        fs::write(&invalid, model)?;
        fs::remove_file(dir.path().join("alternative.onnx"))?;
        fs::write(dir.path().join("data.bin"), gguf_fixture(None, None))?;
        assert_ne!(shared_offline_weights_ready(dir.path())?, Some(false));
        Ok(())
    }

    #[test]
    fn onnx_model_bin_sidecar_requires_the_declared_tensor_range() -> anyhow::Result<()> {
        use prost::encoding::{WireType, encode_key, encode_varint};

        let message = |number, bytes: &[u8], parent: &mut Vec<u8>| {
            encode_key(number, WireType::LengthDelimited, parent);
            encode_varint(bytes.len() as u64, parent);
            parent.extend_from_slice(bytes);
        };
        // Model with one FLOAT initializer of shape [1] stored in model.bin.
        let mut tensor = b"\x08\x01\x10\x01\x42\x01w\x70\x01".to_vec();
        message(13, b"\x0a\x08location\x12\x09model.bin", &mut tensor);
        let mut graph = b"\x12\x01g".to_vec();
        message(5, &tensor, &mut graph);
        message(
            12,
            b"\x0a\x01w\x12\x0a\x0a\x08\x08\x01\x12\x04\x0a\x02\x08\x01",
            &mut graph,
        );
        let mut model = vec![0x08, 8]; // IR version
        message(7, &graph, &mut model);
        message(8, b"\x10\x0d", &mut model);

        let cache = TempDir::new()?;
        let snapshot = cache.path();
        let onnx = snapshot.join("model.onnx");
        let sidecar = snapshot.join("model.bin");
        fs::write(snapshot.join("config.json"), "{}")?;
        fs::write(snapshot.join("tokenizer.json"), "{}")?;
        fs::write(&onnx, model)?;
        fs::write(&sidecar, [0])?;
        assert!(!stream_model_ready(snapshot, false)?);
        assert!(stream_model_ready(snapshot, true)?);

        let alternative = snapshot.join("model.safetensors");
        fs::write(&alternative, SAFETENSORS_FIXTURE)?;
        assert!(stream_model_ready(snapshot, false)?);
        fs::remove_file(alternative)?;

        fs::write(&sidecar, 1_f32.to_le_bytes())?;
        assert!(stream_model_ready(snapshot, false)?);
        let quantized = snapshot.join("model_quantized.onnx");
        fs::rename(onnx, &quantized)?;
        assert!(stream_model_ready(snapshot, false)?);
        fs::write(&sidecar, [0])?;
        assert!(!stream_model_ready(snapshot, false)?);
        let nested = snapshot.join("onnx");
        fs::create_dir(&nested)?;
        let nested_sidecar = nested.join("model.bin");
        fs::rename(&sidecar, &nested_sidecar)?;
        fs::rename(quantized, nested.join("model_quantized.onnx"))?;
        assert!(!stream_model_ready(snapshot, false)?);
        fs::write(nested_sidecar, 1_f32.to_le_bytes())?;
        assert!(stream_model_ready(snapshot, false)?);
        Ok(())
    }

    #[test]
    fn cached_bin_rejects_empty_weights_and_keeps_alternatives() -> anyhow::Result<()> {
        let cache = TempDir::new()?;
        let model = "org/model";
        let snapshot = build_hf_cache(cache.path(), model, &["config.json", "tokenizer.json"]);
        let bin = snapshot.join("pytorch_model.bin");
        fs::write(&bin, [])?;
        assert_eq!(
            get_cached_model_path_in(model, false, cache.path().to_owned()),
            None
        );
        assert_eq!(
            get_cached_model_path_in(model, true, cache.path().to_owned()),
            Some(snapshot.clone())
        );
        fs::write(&bin, b"weights")?;
        assert_eq!(
            get_cached_model_path_in(model, false, cache.path().to_owned()),
            Some(snapshot.clone())
        );
        fs::write(bin, [])?;
        fs::write(snapshot.join("model.safetensors"), SAFETENSORS_FIXTURE)?;
        assert_eq!(
            get_cached_model_path_in(model, false, cache.path().to_owned()),
            Some(snapshot)
        );
        Ok(())
    }

    #[serial_test::serial]
    #[test]
    fn full_fetch_recovers_weightless_provider_result() -> anyhow::Result<()> {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?
            .block_on(async {
                let cache = TempDir::new()?;
                let complete = cache.path().join(STREAM_REPO).join("snapshots/aaa");
                fs::create_dir_all(&complete)?;
                fs::write(complete.join("model.safetensors"), SAFETENSORS_FIXTURE)?;
                let metadata = build_hf_cache(
                    cache.path(),
                    "org/model",
                    &["config.json", "tokenizer.json"],
                );
                let revision = metadata.file_name().unwrap().to_str().unwrap();
                fs::remove_file(cache.path().join(STREAM_REPO).join("refs/main"))?;
                let mut hub = mockito::Server::new_async().await;
                let _info = hub.mock("GET", "/api/models/org/model/revision/main")
            .with_body(serde_json::json!({
                "id": "org/model", "sha": revision,
                "siblings": [{"rfilename": "config.json"}, {"rfilename": "tokenizer.json"}]
            }).to_string()).create_async().await;
                let mut downloads = Vec::new();
                for name in ["config.json", "tokenizer.json"] {
                    downloads.push(
                        hub.mock(
                            "GET",
                            format!("/org/model/resolve/{revision}/{name}").as_str(),
                        )
                        .with_header("etag", name)
                        .with_header("x-repo-commit", revision)
                        .with_header("content-range", "bytes 0-1/2")
                        .with_body("{}")
                        .create_async()
                        .await,
                    );
                }
                let mx = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
                let mx_endpoint = format!("http://{}", mx.local_addr()?);
                let hub_endpoint = hub.url();
                let cache_path = cache.path().to_str().unwrap();
                let serve = async move {
                    let (socket, _) = mx.accept().await?;
                    drop(socket);
                    Ok::<_, std::io::Error>(())
                };
                temp_env::async_with_vars(
                    [
                        ("HF_HUB_CACHE", Some(cache_path)),
                        ("HF_ENDPOINT", Some(hub_endpoint.as_str())),
                        ("HF_HUB_OFFLINE", Some("0")),
                        ("MODEL_EXPRESS_URL", Some(mx_endpoint.as_str())),
                        ("MODEL_EXPRESS_NO_SHARED_STORAGE", Some("0")),
                    ],
                    tokio::time::timeout(std::time::Duration::from_secs(10), async {
                        let (result, served) = tokio::join!(from_hf("org/model", false), serve);
                        served?;
                        assert_eq!(result?, complete);
                        fs::write(complete.join("config.json"), b"{}")?;
                        fs::write(
                            complete.join("tokenizer_config.json"),
                            br#"{"tokenizer_class":"CustomTokenizer"}"#,
                        )?;
                        assert_eq!(
                            mx_download_direct(
                                "org/model",
                                MxModelProvider::HuggingFace,
                                cache.path().to_path_buf(),
                                false,
                                true,
                                None,
                                None
                            )
                            .await?,
                            complete
                        );
                        assert_eq!(
                            fs::read(complete.join("model.safetensors"))?,
                            SAFETENSORS_FIXTURE
                        );
                        fs::write(
                            metadata.join("model.safetensors"),
                            &SAFETENSORS_FIXTURE[..SAFETENSORS_FIXTURE.len() - 1],
                        )?;
                        fs::write(metadata.join("pytorch_model.bin"), b"legacy weights")?;
                        assert_eq!(
                            mx_download_direct(
                                "org/model",
                                MxModelProvider::HuggingFace,
                                cache.path().to_path_buf(),
                                false,
                                true,
                                None,
                                None,
                            )
                            .await?,
                            complete
                        );
                        fs::remove_file(metadata.join("pytorch_model.bin"))?;
                        assert_eq!(from_hf("org/model", false).await?, complete);
                        fs::remove_file(complete.join("model.safetensors"))?;
                        let error = from_hf("org/model", false).await.unwrap_err().to_string();
                        assert!(
                            error.contains("checkpoint") && error.contains("incomplete"),
                            "{error}"
                        );
                        assert!(
                            mx_download_direct(
                                "org/model",
                                MxModelProvider::HuggingFace,
                                cache.path().to_path_buf(),
                                false,
                                true,
                                None,
                                None
                            )
                            .await
                            .is_err()
                        );
                        Ok::<_, anyhow::Error>(())
                    }),
                )
                .await??;
                Ok(())
            })
    }

    #[test]
    #[serial_test::serial]
    fn shared_full_fetch_recovers_successful_model_express_result() -> anyhow::Result<()> {
        use modelexpress_common::grpc::model::{
            self,
            model_service_server::{ModelService, ModelServiceServer},
        };
        use std::sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        };

        struct ReportedModel {
            revision: String,
            requests: AtomicUsize,
            chunks: Option<Vec<model::FileChunk>>,
        }
        #[tonic::async_trait]
        impl ModelService for ReportedModel {
            type EnsureModelDownloadedStream = futures::stream::Once<
                std::future::Ready<Result<model::ModelStatusUpdate, tonic::Status>>,
            >;
            type StreamModelFilesStream =
                futures::stream::Iter<std::vec::IntoIter<Result<model::FileChunk, tonic::Status>>>;
            async fn ensure_model_downloaded(
                &self,
                request: tonic::Request<model::ModelDownloadRequest>,
            ) -> Result<tonic::Response<Self::EnsureModelDownloadedStream>, tonic::Status>
            {
                self.requests.fetch_add(1, Ordering::Relaxed);
                let request = request.into_inner();
                if matches!(
                    request.model_name.as_str(),
                    "org/late" | "org/late-error" | "org/late-conflict"
                ) {
                    let root = get_model_express_cache_dir(MxModelProvider::HuggingFace);
                    let fallback = build_hf_cache(&root, &request.model_name, &["config.json"]);
                    let conflict = request.model_name == "org/late-conflict";
                    let exact =
                        fallback.with_file_name(if conflict { &self.revision } else { "exact" });
                    fs::create_dir(&exact)?;
                    fs::write(exact.join("config.json"), b"{}")?;
                    fs::write(exact.join("tokenizer.json"), b"{}")?;
                    if conflict {
                        fs::write(exact.join("model.onnx"), NONCANONICAL_ONNX_FIXTURE)?;
                        fs::write(exact.join("weights.bin"), [0; 4])?;
                    }
                }
                if matches!(
                    request.model_name.as_str(),
                    "org/late-error" | "org/missing"
                ) {
                    return Err(tonic::Status::not_found("model unavailable"));
                }
                let update = model::ModelStatusUpdate {
                    model_name: request.model_name,
                    provider: request.provider,
                    status: model::ModelStatus::Downloaded as i32,
                    resolved_revision: Some(self.revision.clone()),
                    message: None,
                };
                Ok(tonic::Response::new(futures::stream::once(
                    std::future::ready(Ok(update)),
                )))
            }
            async fn stream_model_files(
                &self,
                request: tonic::Request<model::ModelFilesRequest>,
            ) -> Result<tonic::Response<Self::StreamModelFilesStream>, tonic::Status> {
                let mut chunks = self
                    .chunks
                    .clone()
                    .ok_or_else(|| tonic::Status::unimplemented("shared-storage test"))?;
                let request = request.into_inner();
                if request.ignore_weights {
                    let _ = chunks.pop();
                    if request.model_name == "org/late-conflict" {
                        chunks[1].relative_path = "weights.bin".into();
                    }
                } else if request.model_name.ends_with("unknown-onnx") {
                    chunks[2].data = 1.25_f32.to_le_bytes().to_vec();
                    chunks[2].total_size = 4;
                    let mut graph = chunks[2].clone();
                    graph.relative_path = "model.onnx".into();
                    graph.data = b"\x08\x08\x3a\x9f\x01\x0a\x79\x12\x03\x6f\x75\x74\x22\x08\x43\x6f\x6e\x73\x74\x61\x6e\x74\x2a\x68\x0a\x05\x76\x61\x6c\x75\x65\xa0\x01\x04\x2a\x3e\x42\x01\x77\x6a\x1d\x0a\x08\x6c\x6f\x63\x61\x74\x69\x6f\x6e\x12\x11\x6d\x6f\x64\x65\x6c\x2e\x73\x61\x66\x65\x74\x65\x6e\x73\x6f\x72\x73\x6a\x0b\x0a\x06\x6f\x66\x66\x73\x65\x74\x12\x01\x30\x6a\x0b\x0a\x06\x6c\x65\x6e\x67\x74\x68\x12\x01\x34\x70\x01\x2a\x1c\x08\x01\x10\x01\x62\x16\x6d\x65\x72\x67\x65\x64\x20\x73\x69\x6e\x67\x75\x6c\x61\x72\x20\x74\x65\x6e\x73\x6f\x72\x12\x0f\x73\x70\x6c\x69\x74\x5f\x61\x74\x74\x72\x69\x62\x75\x74\x65\x62\x11\x0a\x03\x6f\x75\x74\x12\x0a\x0a\x08\x08\x01\x12\x04\x0a\x02\x08\x01\x42\x02\x10\x0d".to_vec();
                    graph.total_size = graph.data.len() as u64;
                    chunks.push(graph);
                } else if request.model_name.ends_with("truncated-bin")
                    || request.model_name.ends_with("bin-only")
                {
                    let mut weights = chunks.pop().unwrap();
                    if request.model_name.ends_with("truncated-bin") {
                        weights.data =
                            SAFETENSORS_FIXTURE[..SAFETENSORS_FIXTURE.len() - 1].to_vec();
                        weights.total_size = weights.data.len() as u64;
                        chunks.push(weights.clone());
                    }
                    weights.relative_path = "pytorch_model.bin".into();
                    weights.data = b"opaque weights".to_vec();
                    weights.total_size = weights.data.len() as u64;
                    chunks.push(weights);
                }
                let last = chunks.len() - 1;
                for (index, chunk) in chunks.iter_mut().enumerate() {
                    chunk.is_last_file = index == last;
                    if request.model_name.ends_with("partial") && index == last {
                        chunk.data.truncate(9);
                        chunk.is_last_chunk = false;
                        chunk.is_last_file = false;
                    }
                }
                Ok(tonic::Response::new(futures::stream::iter(
                    chunks.into_iter().map(Ok).collect::<Vec<_>>(),
                )))
            }
            async fn list_model_files(
                &self,
                _: tonic::Request<model::ModelFilesRequest>,
            ) -> Result<tonic::Response<model::ModelFileList>, tonic::Status> {
                Err(tonic::Status::unimplemented("shared-storage test"))
            }
            async fn delete_model(
                &self,
                _: tonic::Request<model::DeleteModelRequest>,
            ) -> Result<tonic::Response<model::DeleteModelResponse>, tonic::Status> {
                Err(tonic::Status::unimplemented("shared-storage test"))
            }
        }

        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?
            .block_on(async {
                let home = TempDir::new()?;
                let cache = home.path().join(".model-express/cache");
                let metadata =
                    build_hf_cache(&cache, "org/model", &["config.json", "tokenizer.json"]);
                let repo = cache.join(STREAM_REPO);
                let complete = repo.join("snapshots/aaa");
                fs::create_dir(&complete)?;
                fs::write(complete.join("model.safetensors"), SAFETENSORS_FIXTURE)?;
                fs::remove_file(repo.join("refs/main"))?;
                let revision = metadata.file_name().unwrap().to_str().unwrap();
                let mut hub = mockito::Server::new_async().await;
                let info = hub.mock("GET", "/api/models/org/model/revision/main")
                    .with_body(serde_json::json!({
                        "id": "org/model", "sha": revision,
                        "siblings": [{"rfilename": "config.json"}, {"rfilename": "tokenizer.json"}]
                    }).to_string()).expect(1).create_async().await;
                let service = Arc::new(ReportedModel {
                    revision: revision.to_owned(),
                    requests: AtomicUsize::new(0),
                    chunks: None,
                });
                let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
                let mx_endpoint = format!("http://{}", listener.local_addr()?);
                let hub_endpoint = hub.url();
                let incoming = futures::stream::try_unfold(listener, |listener| async {
                    let (socket, _) = listener.accept().await?;
                    Ok::<_, std::io::Error>(Some((socket, listener)))
                });
                let (shutdown, stopped) = tokio::sync::oneshot::channel::<()>();
                let server = tonic::transport::Server::builder()
                    .add_service(ModelServiceServer::from_arc(service.clone()))
                    .serve_with_incoming_shutdown(incoming, async {
                        let _ = stopped.await;
                    });
                let result = temp_env::async_with_vars(
                    [
                        ("HOME", Some(home.path().to_str().unwrap())),
                        ("HF_HUB_CACHE", Some(cache.to_str().unwrap())),
                        ("HF_ENDPOINT", Some(hub_endpoint.as_str())),
                        ("HF_HUB_OFFLINE", Some("0")),
                        ("MODEL_EXPRESS_URL", Some(mx_endpoint.as_str())),
                        ("MODEL_EXPRESS_NO_SHARED_STORAGE", Some("0")),
                    ],
                    tokio::time::timeout(std::time::Duration::from_secs(10), async {
                        let fetch = async {
                            let result = async {
                                assert_eq!(from_hf("org/model", false).await?, complete);
                                info.assert_async().await;
                                info.remove_async().await;
                                let metadata_info = hub
                                    .mock("GET", "/api/models/org/model/revision/main")
                                    .with_body(
                                        serde_json::json!({
                                            "id": "org/model", "sha": "aaa",
                                            "siblings": [
                                                {"rfilename": "config.json"},
                                                {"rfilename": "tokenizer.json"}
                                            ]
                                        })
                                        .to_string(),
                                    )
                                    .expect(1)
                                    .create_async()
                                    .await;
                                assert_eq!(from_hf("org/model", true).await?, metadata);
                                assert_eq!(fs::read(metadata.join("config.json"))?, b"{}");
                                assert_eq!(fs::read(metadata.join("tokenizer.json"))?, b"{}");
                                for name in ["config.json", "tokenizer.json"] {
                                    fs::write(complete.join(name), b"{}")?;
                                    fs::remove_file(metadata.join(name))?;
                                }
                                let result = from_hf("org/model", true).await?;
                                metadata_info.assert_async().await;
                                // Both revisions become visible during the request.
                                let late = |name: &'static str| {
                                    from_hf_filtered(
                                        name,
                                        true,
                                        Some(Arc::new(|p, _| p.join("config.json").is_file())),
                                        Some(Arc::new(|p, _| p.join("tokenizer.json").is_file())),
                                        None,
                                    )
                                };
                                assert!(late("org/late").await?.ends_with("exact"));
                                assert!(
                                    !cache.join(".locks").exists(),
                                    "unexpected direct-download fallback"
                                );
                                // Both transports fail; the exact late match still wins.
                                assert!(late("org/late-error").await?.ends_with("exact"));
                                let error = late("org/missing").await.unwrap_err();
                                assert!(format!("{error:#}").contains("Direct fallback failed:"));
                                Ok::<_, anyhow::Error>(result)
                            }
                            .await;
                            let _ = shutdown.send(());
                            result
                        };
                        tokio::join!(fetch, server)
                    }),
                )
                .await?;
                let (fetched, served) = result;
                served?;
                assert_eq!(fetched?, complete);
                assert_eq!(service.requests.load(Ordering::Relaxed), 6);
                assert_eq!(
                    fs::read(complete.join("model.safetensors"))?,
                    SAFETENSORS_FIXTURE
                );
                assert_eq!(fs::read(complete.join("config.json"))?, b"{}");
                assert_eq!(fs::read(complete.join("tokenizer.json"))?, b"{}");
                assert!(fs::read_dir(&metadata)?.next().is_none());
                assert!(!repo.join("refs/main").exists());

                #[cfg(unix)]
                {
                    use std::os::unix::fs::{MetadataExt, PermissionsExt};
                    if unsafe { libc::geteuid() } == 0 {
                        return Ok(());
                    }
                    let revision = "a".repeat(40);
                    let header = br#"{"w":{"dtype":"F128","shape":[1],"data_offsets":[0,16]}}"#;
                    let mut unknown = (header.len() as u64).to_le_bytes().to_vec();
                    unknown.extend_from_slice(header);
                    unknown.extend_from_slice(&[0; 16]);
                    let chunks = [
                        ("config.json", b"{}".to_vec()),
                        ("tokenizer.json", b"{}".to_vec()),
                        ("model.safetensors", unknown),
                    ]
                    .into_iter()
                    .map(|(name, data)| model::FileChunk {
                        relative_path: name.into(),
                        total_size: data.len() as u64,
                        data,
                        is_last_chunk: true,
                        commit_hash: Some(revision.clone()),
                        ..Default::default()
                    })
                    .collect();
                    let service = Arc::new(ReportedModel {
                        revision: revision.clone(),
                        requests: AtomicUsize::new(0),
                        chunks: Some(chunks),
                    });
                    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
                    let endpoint = format!("http://{}", listener.local_addr()?);
                    let incoming = futures::stream::try_unfold(listener, |listener| async {
                        let (socket, _) = listener.accept().await?;
                        Ok::<_, std::io::Error>(Some((socket, listener)))
                    });
                    let (shutdown, stopped) = tokio::sync::oneshot::channel::<()>();
                    let server = tonic::transport::Server::builder()
                        .add_service(ModelServiceServer::from_arc(service.clone()))
                        .serve_with_incoming_shutdown(incoming, async {
                            let _ = stopped.await;
                        });
                    let fetch = async {
                        // The exact checkout appears during the stream, then conflicts with it.
                        let selected = temp_env::async_with_vars(
                            [
                                ("HF_HUB_CACHE", Some(cache.to_str().unwrap())),
                                ("HF_HUB_OFFLINE", Some("1")),
                                ("MODEL_EXPRESS_URL", Some(endpoint.as_str())),
                                ("MODEL_EXPRESS_NO_SHARED_STORAGE", Some("1")),
                            ],
                            from_hf_filtered(
                                "org/late-conflict",
                                true,
                                Some(Arc::new(|p, _| p.join("config.json").is_file())),
                                Some(Arc::new(|p, _| p.join("tokenizer.json").is_file())),
                                None,
                            ),
                        )
                        .await?;
                        assert_ne!(selected.file_name().unwrap(), revision.as_str());
                        assert!(selected.join("config.json").is_file());
                        for (name, metadata, denied) in [
                            ("metadata", true, false),
                            ("unknown", false, false),
                            ("partial", false, false),
                            ("truncated-bin", false, false),
                            ("bin-only", false, false),
                            ("unknown-onnx", false, false),
                            ("denied", false, true),
                        ] {
                            let home = TempDir::new()?;
                            let hub = home.path().join("hf");
                            let private = home.path().join(".model-express/cache");
                            fs::create_dir_all(&hub)?;
                            fs::create_dir_all(&private)?;
                            let model = format!("org/{name}");
                            let repo = hub.join(hf_hub::Repo::model(model.clone()).folder_name());
                            if name == "metadata" || name == "unknown" {
                                build_hf_cache(
                                    &hub,
                                    &model,
                                    &["config.json", "tokenizer.json", "model.safetensors"],
                                );
                                fs::remove_file(repo.join("refs/main"))?;
                            }
                            let _restore_permissions = RestoreFixturePermissions([
                                (&hub, hub.metadata()?.permissions()),
                                (&private, private.metadata()?.permissions()),
                            ]);
                            fs::set_permissions(&hub, fs::Permissions::from_mode(0o555))?;
                            let private_mode = if denied { 0o555 } else { 0o700 };
                            fs::set_permissions(
                                &private,
                                fs::Permissions::from_mode(private_mode),
                            )?;
                            let result = temp_env::async_with_vars(
                                [
                                    ("HOME", Some(home.path().to_str().unwrap())),
                                    ("HF_HUB_CACHE", Some(hub.to_str().unwrap())),
                                    ("HF_HUB_OFFLINE", Some("1")),
                                    ("MODEL_EXPRESS_URL", Some(endpoint.as_str())),
                                    ("MODEL_EXPRESS_NO_SHARED_STORAGE", Some("1")),
                                ],
                                from_hf(&model, metadata),
                            )
                            .await;
                            let mode = fs::metadata(&private)?.mode() & 0o777;
                            let owner = fs::metadata(&private)?.uid();
                            assert_eq!(mode, private_mode, "{name}");
                            assert_eq!(owner, unsafe { libc::geteuid() }, "{name}");
                            assert!(!repo.join("refs/main").exists(), "{name}");
                            assert!(!repo.join("snapshots").join(&revision).exists(), "{name}");
                            if name == "partial" || name == "truncated-bin" || denied {
                                let error = format!("{:#}", result.unwrap_err());
                                if denied {
                                    assert!(error.contains("Permission denied"), "{error}");
                                }
                            } else {
                                let path = result?;
                                assert!(path.starts_with(&private), "{path:?}");
                                assert_eq!(path.file_name().unwrap(), revision.as_str());
                                assert_eq!(fs::read(path.join("config.json"))?, b"{}");
                            }
                        }
                        let _ = shutdown.send(());
                        Ok::<_, anyhow::Error>(())
                    };
                    let (fetched, served) =
                        tokio::time::timeout(std::time::Duration::from_secs(10), async {
                            tokio::join!(fetch, server)
                        })
                        .await?;
                    served?;
                    fetched?;
                    assert!((7..=8).contains(&service.requests.load(Ordering::Relaxed)));
                }
                Ok(())
            })
    }

    #[test]
    fn test_cached_path_metadata_only_satisfies_ignore_weights_true() {
        // A cache with only metadata files should satisfy ignore_weights=true
        // but NOT ignore_weights=false (no weight files present).
        let temp = TempDir::new().unwrap();
        let model = "test-org/metadata-only";
        let snapshot = build_hf_cache(temp.path(), model, &["config.json", "tokenizer.json"]);

        let with_weights = get_cached_model_path_in(model, false, temp.path().to_path_buf());
        let no_weights = get_cached_model_path_in(model, true, temp.path().to_path_buf());

        assert!(
            with_weights.is_none(),
            "metadata-only cache must NOT satisfy ignore_weights=false"
        );
        assert_eq!(
            no_weights.as_deref(),
            Some(snapshot.as_path()),
            "metadata-only cache must satisfy ignore_weights=true"
        );
    }

    #[test]
    fn test_cached_path_full_cache_satisfies_both_modes() {
        let temp = TempDir::new().unwrap();
        let model = "test-org/full-cache";
        let snapshot = build_hf_cache(
            temp.path(),
            model,
            &["config.json", "tokenizer.json", "model.safetensors"],
        );

        let with_weights = get_cached_model_path_in(model, false, temp.path().to_path_buf());
        let no_weights = get_cached_model_path_in(model, true, temp.path().to_path_buf());

        assert_eq!(with_weights.as_deref(), Some(snapshot.as_path()));
        assert_eq!(no_weights.as_deref(), Some(snapshot.as_path()));
    }

    #[test]
    fn test_cached_path_sharded_requires_all_shard_files() {
        // A cache containing only `model.safetensors.index.json` (without the
        // shard files it points to) is incomplete and must NOT satisfy
        // ignore_weights=false. Once all shards are written, it should.
        let temp = TempDir::new().unwrap();
        let model = "test-org/sharded";
        let snapshot = build_hf_cache(temp.path(), model, &["config.json", "tokenizer.json"]);
        fs::write(
            snapshot.join("model.safetensors.index.json"),
            r#"{"weight_map": {"w": "model-00001-of-00002.safetensors", "v": "model-00002-of-00002.safetensors"}}"#,
        )
        .unwrap();

        let incomplete = get_cached_model_path_in(model, false, temp.path().to_path_buf());
        assert!(
            incomplete.is_none(),
            "sharded cache without shard files must NOT satisfy ignore_weights=false"
        );

        fs::write(
            snapshot.join("model-00001-of-00002.safetensors"),
            SAFETENSORS_FIXTURE,
        )
        .unwrap();
        fs::write(
            snapshot.join("model-00002-of-00002.safetensors"),
            SAFETENSORS_V_FIXTURE,
        )
        .unwrap();
        let complete = get_cached_model_path_in(model, false, temp.path().to_path_buf());
        assert_eq!(complete.as_deref(), Some(snapshot.as_path()));
    }

    #[test]
    fn test_cached_path_rejects_tokenizer_config_without_real_tokenizer() {
        // A snapshot with only ``config.json`` and ``tokenizer_config.json``
        // (no ``tokenizer.json`` / ``tiktoken.model`` / ``*.tiktoken``) cannot
        // actually load a tokenizer at runtime via
        // ``TokenizerKind::from_disk``. The cache-hit probe must reject this
        // partial state in BOTH modes so ``from_hf`` falls through to a
        // download that populates the real tokenizer artifact.
        let temp = TempDir::new().unwrap();
        let model = "test-org/tokenizer-config-only";
        build_hf_cache(
            temp.path(),
            model,
            &["config.json", "tokenizer_config.json"],
        );

        assert!(
            get_cached_model_path_in(model, true, temp.path().to_path_buf()).is_none(),
            "tokenizer_config.json alone must NOT satisfy ignore_weights=true",
        );
        assert!(
            get_cached_model_path_in(model, false, temp.path().to_path_buf()).is_none(),
            "tokenizer_config.json alone must NOT satisfy ignore_weights=false",
        );
    }

    #[serial_test::serial]
    #[test]
    fn preferred_cache_probe_uses_blocking_pool() -> anyhow::Result<()> {
        use std::sync::mpsc;
        use std::time::Duration;

        let temp = TempDir::new()?;
        let model = "test-org/cache-probe-pool";
        let snapshot = build_hf_cache(
            temp.path(),
            model,
            &["config.json", "tokenizer.json", "model.safetensors"],
        );
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .max_blocking_threads(1)
            .build()?;
        let (started, ready) = mpsc::channel();
        let (release, released) = mpsc::channel();
        let held = runtime.spawn_blocking(move || {
            started.send(())?;
            released.recv_timeout(Duration::from_secs(5))?;
            anyhow::Ok(())
        });
        ready.recv_timeout(Duration::from_secs(5))?;
        runtime.block_on(temp_env::async_with_vars(
            [
                ("HF_HUB_CACHE", Some(temp.path().to_str().unwrap())),
                ("HF_HOME", None),
                ("MODEL_EXPRESS_CACHE_PATH", None),
                ("MODEL_EXPRESS_NO_SHARED_STORAGE", Some("0")),
                ("HF_HUB_OFFLINE", Some("1")),
                ("MODEL_EXPRESS_URL", Some("http://[")),
                ("HF_ENDPOINT", Some("http://[")),
            ],
            async {
                let mut fetch = Box::pin(from_hf(model, false));
                let pending = std::future::poll_fn(|cx| {
                    std::task::Poll::Ready(
                        std::future::Future::poll(fetch.as_mut(), cx).is_pending(),
                    )
                })
                .await;
                release.send(())?;
                assert!(
                    pending,
                    "cache inspection ran before a blocking thread was available"
                );
                assert_eq!(fetch.await?, snapshot);
                held.await??;
                anyhow::Ok(())
            },
        ))?;
        Ok(())
    }

    #[serial_test::serial]
    #[tokio::test]
    async fn test_from_hf_cache_first_in_online_mode() {
        // The cache-first short-circuit must fire even when HF_HUB_OFFLINE is
        // not set. If it does, from_hf returns the cached path without touching
        // MxClient or the HF network.
        let temp = TempDir::new().unwrap();
        let model = "test-org/cache-first-online";
        let snapshot = build_hf_cache(
            temp.path(),
            model,
            &["config.json", "tokenizer.json", "model.safetensors"],
        );
        let native_model = "test-org/shared-sentencepiece";
        let native_snapshot = build_hf_cache(
            temp.path(),
            native_model,
            &["config.json", "spm.model", "pytorch_model.bin"],
        );

        temp_env::async_with_vars(
            [
                (
                    env_model::huggingface::HF_HUB_CACHE,
                    Some(temp.path().to_str().unwrap()),
                ),
                (env_model::huggingface::HF_HUB_OFFLINE, None),
                (env_model::huggingface::HF_HOME, None),
                (env_model::model_express::MODEL_EXPRESS_CACHE_PATH, None),
                (
                    env_model::model_express::MODEL_EXPRESS_NO_SHARED_STORAGE,
                    Some("0"),
                ),
                (
                    env_model::model_express::MODEL_EXPRESS_URL,
                    Some("http://["),
                ),
                ("HF_ENDPOINT", Some("http://[")),
            ],
            async {
                for (name, expected) in [(model, snapshot), (native_model, native_snapshot)] {
                    let path = from_hf(name, false).await.unwrap();
                    assert_eq!(path, expected);
                }
            },
        )
        .await;
    }

    #[test]
    fn provider_for_routes_ngc_uris_to_ngc() {
        assert_eq!(
            provider_for("ngc://nvstaging/nim/nemotron-3-ultra:hf-rl-052726-nvfp4-e9744cc"),
            MxModelProvider::Ngc
        );
        assert_eq!(
            provider_for("Qwen/Qwen3-0.6B"),
            MxModelProvider::HuggingFace
        );
        assert_eq!(
            provider_for("/data/llms/Qwen3-0.6B"),
            MxModelProvider::HuggingFace
        );
    }

    const NGC_TEST_MODEL: &str = "ngc://test-org/test-team/test-model:v1";

    fn build_ngc_cache(cache_root: &Path, files: &[&str]) -> PathBuf {
        let model_dir = cache_root.join("ngc/test-org/test-team/models/test-model/v1");
        fs::create_dir_all(&model_dir).unwrap();
        for f in files {
            fs::write(model_dir.join(f), "{}").unwrap();
        }
        model_dir
    }

    #[test]
    fn test_ngc_cached_path_requires_weights_for_full_download() {
        let temp = TempDir::new().unwrap();
        let model_dir = build_ngc_cache(temp.path(), &["config.json", "tokenizer.json"]);
        let lookup = |ignore_weights: bool| {
            get_cached_provider_model_path_in(
                NGC_TEST_MODEL,
                MxModelProvider::Ngc,
                ignore_weights,
                temp.path(),
            )
        };

        assert!(
            lookup(false).is_none(),
            "NGC cache without weights must NOT satisfy ignore_weights=false"
        );
        assert_eq!(lookup(true).as_deref(), Some(model_dir.as_path()));

        fs::write(model_dir.join("model.safetensors"), "").unwrap();
        assert_eq!(lookup(false).as_deref(), Some(model_dir.as_path()));
        fs::write(model_dir.join("tokenizer.json"), "").unwrap();
        fs::write(model_dir.join("tiktoken.model"), "native tokenizer").unwrap();
        for ignore_weights in [false, true] {
            assert_eq!(lookup(ignore_weights).as_deref(), Some(model_dir.as_path()));
        }
    }

    #[serial_test::serial]
    #[tokio::test]
    async fn test_from_hf_ngc_cache_first() {
        for explicit_cache in [true, false] {
            let temp = TempDir::new().unwrap();
            let home = temp.path().join("home");
            let hf_cache = temp.path().join("hf");
            let cache_root = if explicit_cache {
                temp.path().join("mx")
            } else {
                home.join(".cache")
            };
            let model_dir = build_ngc_cache(
                &cache_root,
                &["config.json", "tokenizer.json", "model.safetensors"],
            );

            temp_env::async_with_vars(
                [
                    (
                        mx_envs::MODEL_EXPRESS_CACHE_DIRECTORY,
                        explicit_cache.then(|| cache_root.to_str().unwrap()),
                    ),
                    (mx_envs::HOME, home.to_str()),
                    (env_model::huggingface::HF_HUB_CACHE, hf_cache.to_str()),
                    (env_model::huggingface::HF_HOME, hf_cache.to_str()),
                    (
                        env_model::model_express::MODEL_EXPRESS_CACHE_PATH,
                        hf_cache.to_str(),
                    ),
                ],
                async {
                    assert_eq!(
                        get_cached_model_path(NGC_TEST_MODEL, MxModelProvider::Ngc, false)
                            .as_deref(),
                        Some(model_dir.as_path())
                    );
                    assert_eq!(
                        get_model_express_cache_dir(MxModelProvider::HuggingFace),
                        hf_cache
                    );
                    let result = from_hf(PathBuf::from(NGC_TEST_MODEL), false).await;
                    assert_eq!(result.ok().as_deref(), Some(model_dir.as_path()));
                },
            )
            .await;
        }
    }
}
