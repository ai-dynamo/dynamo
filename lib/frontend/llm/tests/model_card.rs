// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use dynamo_model_card::checked_file::CheckedFile;
use dynamo_model_card::local_model::runtime_config::TokenizerBackend;
use dynamo_model_card::model_card::{ModelDeploymentCard, PromptFormatterArtifact, TokenizerKind};
use dynamo_tokenizers::{
    BasetenTokenizer, EncodeSegment, HuggingFaceTokenizer, TikTokenTokenizer, traits::Encoder,
};
use std::path::PathBuf;
use tempfile::{TempDir, tempdir};

#[path = "common/mistral_model.rs"]
mod mistral_model;

const HF_PATH: &str = "tests/data/sample-models/TinyLlama_v1.1";
const TIKTOKEN_PATH: &str = "tests/data/sample-models/mock-tiktoken";
const MISTRAL_TEKKEN_PATH: &str = "tests/data/sample-models/mock-mistral-tekken";

fn unsupported_alternate_tokenizer() -> (TempDir, PathBuf) {
    let dir = tempdir().unwrap();
    let tokenizer_path = dir.path().join("tokenizer.json");
    std::fs::write(
        &tokenizer_path,
        r#"{
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": {"type": "Whitespace"},
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "vocab": {"[UNK]": 0, "hello": 1},
                "unk_token": "[UNK]"
            }
        }"#,
    )
    .unwrap();
    (dir, tokenizer_path)
}

#[tokio::test]
async fn test_model_info_from_hf_like_local_repo() {
    let mdc = ModelDeploymentCard::load_from_disk(HF_PATH, None).unwrap();
    let info = mdc.model_info.as_ref().unwrap().get_model_info().unwrap();
    assert_eq!(info.model_type(), "llama");
    assert_eq!(info.bos_token_id(), Some(1));
    assert_eq!(info.eos_token_ids(), vec![2]);
    assert_eq!(info.max_position_embeddings(), Some(2048));
    assert_eq!(info.vocab_size(), Some(32000));
    assert_eq!(mdc.architectural_max_context_length, Some(2048));
    assert_eq!(mdc.runtime_config.context_length, None);
    assert_eq!(mdc.effective_context_length(), 2048);
}

#[tokio::test]
async fn test_model_info_from_non_existent_local_repo() {
    let path = "tests/data/sample-models/this-model-does-not-exist";
    let result = ModelDeploymentCard::load_from_disk(path, None);
    assert!(result.is_err());
}

#[tokio::test]
async fn test_tokenizer_from_hf_like_local_repo() {
    let mdc = ModelDeploymentCard::load_from_disk(HF_PATH, None).unwrap();
    // Verify tokenizer file was found
    match mdc.tokenizer.unwrap() {
        TokenizerKind::HfTokenizerJson(_) => (),
        other => panic!("Expected HfTokenizerJson, got {other:?}"),
    }
}

#[test]
fn test_unsupported_tekken_version_keeps_the_python_path() {
    let dir = tempdir().unwrap();
    let mut tekken: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(format!("{MISTRAL_TEKKEN_PATH}/tekken.json")).unwrap(),
    )
    .unwrap();
    tekken["config"]["version"] = "v11".into();
    std::fs::write(dir.path().join("tekken.json"), tekken.to_string()).unwrap();
    std::fs::copy(
        format!("{MISTRAL_TEKKEN_PATH}/params.json"),
        dir.path().join("params.json"),
    )
    .unwrap();

    let mdc = ModelDeploymentCard::load_from_disk(dir.path(), None).unwrap();
    assert!(mdc.tokenizer.is_none());
}

#[test]
#[serial_test::serial]
fn test_mistral_native_checkpoint_serves_on_the_rust_frontend() {
    let mdc = ModelDeploymentCard::load_from_disk(MISTRAL_TEKKEN_PATH, None).unwrap();
    assert!(matches!(mdc.tokenizer, Some(TokenizerKind::TekkenJson(_))));
    assert!(
        mdc.model_info.is_none(),
        "no config.json to describe the model"
    );
    assert_eq!(mdc.architectural_max_context_length, Some(32768));

    let info = mdc.resolved_model_info().unwrap().unwrap();
    assert_eq!(info.bos_token_id(), Some(1));
    assert_eq!(info.eos_token_ids(), vec![2]);
    assert_eq!(info.vocab_size(), Some(1040));

    let tokenizer = mdc.tokenizer().unwrap();
    let ids = tokenizer
        .encode_segments(&[
            EncodeSegment::control("<s>"),
            EncodeSegment::control("[INST]"),
            EncodeSegment::ordinary("hi [INST]"),
        ])
        .unwrap();
    assert_eq!(&ids.token_ids()[..2], &[1, 3]);
    assert_eq!(ids.token_ids().iter().filter(|&&id| id == 3).count(), 1);

    let dynamo_renderer::PromptFormatter::OAI(formatter) =
        dynamo_preprocessor::prompt::prompt_formatter_from_mdc(&mdc).unwrap();
    assert!(formatter.renders_continuation_natively());
    let mut request: dynamo_frontend_protocols::openai::chat_completions::NvCreateChatCompletionRequest =
        serde_json::from_value(serde_json::json!({
            "model": "mistral",
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "high"
        }))
        .unwrap();
    // The HTTP boundary folds the top-level field into the template args.
    request.normalize_reasoning_template_args().unwrap();
    assert_eq!(
        formatter.render(&request).unwrap(),
        r#"<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]hi[/INST]"#
    );
}

#[test]
#[serial_test::serial]
fn native_selection_preserves_dual_format_metadata() {
    for version in ["v13", "v15"] {
        for with_hf_config in [false, true] {
            let dir = mistral_model::model_dir(with_hf_config, version, &["low", "medium", "high"]);
            let card = ModelDeploymentCard::load_from_disk(dir.path(), None).unwrap();
            assert!(matches!(
                card.tokenizer,
                Some(TokenizerKind::TekkenJson(_) | TokenizerKind::TekkenJsonWithHfFallback { .. })
            ));
            let ids = card
                .tokenizer()
                .unwrap()
                .encode_segments(&[
                    EncodeSegment::control("<s>"),
                    EncodeSegment::control("[INST]"),
                    EncodeSegment::ordinary("hi [INST]"),
                ])
                .unwrap();
            assert_eq!(&ids.token_ids()[..2], &[1, 3]);
            assert_eq!(ids.token_ids().iter().filter(|&&id| id == 3).count(), 1);
            let dynamo_renderer::PromptFormatter::OAI(formatter) =
                dynamo_preprocessor::prompt::prompt_formatter_from_mdc(&card).unwrap();
            let request = serde_json::from_value::<
                dynamo_frontend_protocols::openai::chat_completions::NvCreateChatCompletionRequest,
            >(
                serde_json::json!({"model":"test", "messages":[{"role":"user","content":"hi"}]}),
            )
            .unwrap();
            let prompt = formatter.render(&request).unwrap();
            assert!(prompt.starts_with("<s>"));
            assert!(prompt.ends_with("[INST]hi[/INST]"));
            assert!(!prompt.contains("BUNDLED HF DEFAULT"));
            if version == "v15" {
                assert!(prompt.contains(r#""reasoning_effort": "high""#));
            }
            let wire = serde_json::to_value(&card).unwrap();
            let roundtrip: ModelDeploymentCard = serde_json::from_value(wire.clone()).unwrap();
            assert_eq!(roundtrip.mdcsum(), card.mdcsum());
            if with_hf_config {
                assert!(wire["tokenizer"]["tekken_json_with_hf_fallback"].is_object());
                assert_eq!(card.architectural_max_context_length, Some(65536));
                assert_eq!(
                    card.resolved_model_info().unwrap().unwrap().model_type(),
                    "mistral_large4"
                );
                assert!(card.gen_config.is_some());
            } else {
                assert!(wire["tokenizer"]["tekken_json"].is_object());
                assert_eq!(card.architectural_max_context_length, Some(32768));
            }
        }
    }
}

#[test]
#[serial_test::serial]
fn empty_hf_tokenizer_preserves_native_tekken_paths() -> anyhow::Result<()> {
    for version in ["v11", "v13", "v15"] {
        let dir = mistral_model::model_dir(true, version, &["low", "high"]);
        let hf_path = dir.path().join("tokenizer.json");
        std::fs::write(&hf_path, [])?;

        let card = ModelDeploymentCard::load_from_disk(dir.path(), None)?;
        if version == "v11" {
            assert!(matches!(
                card.tokenizer,
                Some(TokenizerKind::HfTokenizerJson(_))
            ));
            assert!(TokenizerKind::tekken_from_disk(dir.path())?.is_none());
            assert!(card.extra_files.is_empty());
            let mut wire = serde_json::to_value(&card)?;
            wire["tokenizer"] = serde_json::to_value(TokenizerKind::HfTokenizerJson(
                CheckedFile::from_disk(&hf_path)?,
            ))?;
            let legacy: ModelDeploymentCard = serde_json::from_value(wire)?;
            assert!(matches!(
                &legacy.tokenizer,
                Some(TokenizerKind::HfTokenizerJson(file)) if file.size() == Some(0)
            ));
            assert_eq!(card.mdcsum(), legacy.mdcsum());
            continue;
        }
        assert!(matches!(card.tokenizer, Some(TokenizerKind::TekkenJson(_))));
        assert!(card.model_info.is_some());
        assert_eq!(card.extra_files.len(), 1);
        assert_eq!(card.extra_files[0].path(), Some(hf_path.as_path()));
        assert_eq!(card.extra_files[0].size(), Some(0));
        card.tokenizer()?;

        // Older workers retain the empty HF artifact in the dual tokenizer slot too.
        let mut wire = serde_json::to_value(&card)?;
        let tekken = wire["tokenizer"]["tekken_json"].take();
        wire["tokenizer"] = serde_json::json!({
            "tekken_json_with_hf_fallback": {
                "tekken": tekken,
                "hf": card.extra_files[0]
            }
        });
        let legacy: ModelDeploymentCard = serde_json::from_value(wire)?;
        legacy.tokenizer()?;
        assert_eq!(card.mdcsum(), legacy.mdcsum());

        let custom = dir.path().join("explicit.jinja");
        std::fs::write(&custom, "EXPLICIT TEMPLATE")?;
        let error = ModelDeploymentCard::load_from_disk(dir.path(), Some(&custom)).unwrap_err();
        assert!(error.to_string().contains("Empty model metadata file"));

        std::fs::remove_file(hf_path)?;
        let native = ModelDeploymentCard::load_from_disk(dir.path(), None)?;
        #[cfg(unix)]
        for name in ["tokenizer.json", "tiktoken.model"] {
            let link = dir.path().join(name);
            std::os::unix::fs::symlink(name, &link)?;
            let card = ModelDeploymentCard::load_from_disk(dir.path(), None)?;
            assert_eq!(card.mdcsum(), native.mdcsum());
            card.tokenizer()?;
            std::fs::remove_file(link)?;
        }
        use std::ffi::OsStr;
        #[cfg(unix)]
        use std::os::unix::ffi::OsStrExt as _;
        for name in [
            OsStr::new("tiktoken.model"),
            OsStr::new("vocab.tiktoken"),
            OsStr::new("custom.tiktoken"),
            #[cfg(unix)]
            OsStr::from_bytes(b"name-\xff.tiktoken"),
        ] {
            let path = dir.path().join(name);
            std::fs::write(&path, [])?;
            let card = ModelDeploymentCard::load_from_disk(dir.path(), None)?;
            assert!(matches!(card.tokenizer, Some(TokenizerKind::TekkenJson(_))));
            assert!(card.extra_files.is_empty());
            card.tokenizer()?;
            assert_eq!(card.mdcsum(), native.mdcsum());
            let error = ModelDeploymentCard::load_from_disk(dir.path(), Some(&custom)).unwrap_err();
            assert!(error.to_string().contains("Empty model metadata file"));
            if path.extension().is_some_and(|ext| ext == "tiktoken") {
                let other = dir.path().join("ambiguous.tiktoken");
                std::fs::write(&other, [])?;
                let error = ModelDeploymentCard::load_from_disk(dir.path(), None).unwrap_err();
                assert!(error.to_string().contains("Multiple .tiktoken files"));
                std::fs::remove_file(other)?;
            }
            std::fs::remove_file(path)?;
        }
        std::fs::write(dir.path().join("vocab.tiktoken"), [])?;
        std::fs::remove_file(dir.path().join("params.json"))?;
        std::fs::remove_file(dir.path().join("tekken.json"))?;
        let error = ModelDeploymentCard::load_from_disk(dir.path(), None).unwrap_err();
        assert!(error.to_string().contains("Empty model metadata file"));
    }
    Ok(())
}

#[test]
fn explicit_templates_and_unavailable_native_tokenizers_keep_hf_selection() {
    for version in ["v11", "v15"] {
        let dir = mistral_model::model_dir(true, version, &["low", "high"]);
        let custom = dir.path().join("explicit.jinja");
        std::fs::write(&custom, "EXPLICIT TEMPLATE").unwrap();
        let card = ModelDeploymentCard::load_from_disk(dir.path(), Some(&custom)).unwrap();
        assert!(matches!(
            card.tokenizer,
            Some(TokenizerKind::HfTokenizerJson(_))
        ));
        assert!(card.chat_template_file.as_ref().unwrap().is_custom());
        if version == "v11" {
            let card = ModelDeploymentCard::load_from_disk(dir.path(), None).unwrap();
            assert!(matches!(
                card.tokenizer,
                Some(TokenizerKind::HfTokenizerJson(_))
            ));
        }
        std::fs::remove_file(dir.path().join("tekken.json")).unwrap();
        let card = ModelDeploymentCard::load_from_disk(dir.path(), None).unwrap();
        assert!(matches!(
            card.tokenizer,
            Some(TokenizerKind::HfTokenizerJson(_))
        ));
    }
    let dir = mistral_model::model_dir(false, "v15", &["low", "high"]);
    let custom = dir.path().join("explicit.jinja");
    std::fs::write(&custom, "EXPLICIT TEMPLATE").unwrap();
    assert!(
        ModelDeploymentCard::load_from_disk(dir.path(), Some(&custom))
            .unwrap_err()
            .to_string()
            .contains("Custom chat templates require")
    );
}

#[test]
#[serial_test::serial]
fn dual_cards_keep_hf_fallback_changes_in_admission_and_cache_identity() {
    let dir = mistral_model::model_dir(true, "v15", &["low", "high"]);
    let first = ModelDeploymentCard::load_from_disk(dir.path(), None).unwrap();
    let first_checksum = first.mdcsum().to_string();
    let path = dir.path().join("tokenizer.json");
    let mut hf: serde_json::Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    hf["normalizer"] = serde_json::json!({"type":"Lowercase"});
    std::fs::write(&path, serde_json::to_vec(&hf).unwrap()).unwrap();
    let second = ModelDeploymentCard::load_from_disk(dir.path(), None).unwrap();
    assert_eq!(
        first.tokenizer.as_ref().unwrap().checksum(),
        second.tokenizer.as_ref().unwrap().checksum()
    );
    assert_ne!(first_checksum, second.mdcsum());
    assert_ne!(first.local_dir(), second.local_dir());
    let read: ModelDeploymentCard =
        serde_json::from_value(serde_json::to_value(&second).unwrap()).unwrap();
    assert_eq!(read.mdcsum(), second.mdcsum());
}

// download_config caches mdcsum before rewriting the metadata paths.
fn reloaded_card(card: &ModelDeploymentCard) -> ModelDeploymentCard {
    serde_json::from_value(serde_json::to_value(card).unwrap()).unwrap()
}

#[tokio::test]
#[serial_test::serial]
async fn dual_tokenizer_metadata_urls_download_and_relocate_both_artifacts() {
    let dir = mistral_model::model_dir(true, "v15", &["low", "high"]);
    let mut card = ModelDeploymentCard::load_from_disk(dir.path(), None).unwrap();
    card.source_path = Some("test-org/hosted-dual-tokenizer".to_owned());
    let checksum = card.mdcsum().to_string();
    let extra = card.extra_files[0].clone();
    let hosted = tempdir().unwrap();
    let home = tempdir().unwrap();
    let cache = home.path().join("hub");
    let repo = cache.join("models--test-org--hosted-dual-tokenizer");
    let snapshot = repo.join("snapshots").join("a".repeat(40));
    std::fs::create_dir_all(&snapshot).unwrap();
    std::fs::create_dir(repo.join("refs")).unwrap();
    std::fs::write(repo.join("refs/main"), "a".repeat(40)).unwrap();
    for entry in std::fs::read_dir(dir.path()).unwrap() {
        let entry = entry.unwrap();
        std::fs::copy(entry.path(), hosted.path().join(entry.file_name())).unwrap();
        std::fs::copy(entry.path(), snapshot.join(entry.file_name())).unwrap();
    }
    // The explicit host is authoritative even when the warm HF revision differs.
    let mut warm_tokenizer = std::fs::read(snapshot.join("tokenizer.json")).unwrap();
    warm_tokenizer.push(b'\n');
    std::fs::write(snapshot.join("tokenizer.json"), warm_tokenizer).unwrap();
    card.move_to_url(
        url::Url::from_directory_path(hosted.path())
            .unwrap()
            .as_str(),
    )
    .unwrap();
    let wire = serde_json::to_value(&card).unwrap();
    let tokenizer = &wire["tokenizer"]["tekken_json_with_hf_fallback"];
    assert!(tokenizer["tekken"]["path"].is_string());
    assert_eq!(tokenizer["hf"]["path"], wire["extra_files"][0]["path"]);
    assert_eq!(card.extra_files[0].checksum(), extra.checksum());
    assert_eq!(card.extra_files[0].size(), extra.size());
    let mut legacy = wire.clone();
    legacy["extra_files"][0] = serde_json::to_value(extra).unwrap();
    let mut card: ModelDeploymentCard = serde_json::from_value(wire).unwrap();
    dir.close().unwrap();
    temp_env::async_with_vars(
        [
            ("HOME", Some(home.path().to_str().unwrap())),
            ("HF_HUB_CACHE", Some(cache.to_str().unwrap())),
            ("HF_HUB_OFFLINE", Some("1")),
            ("MODEL_EXPRESS_URL", Some("invalid URI")),
        ],
        async {
            card.download_config(None).await.unwrap();
            assert_eq!(reloaded_card(&card).mdcsum(), checksum);
            assert!(card.tokenizer.as_ref().unwrap().is_local());
            assert!(card.extra_files[0].checksum_matches(card.extra_files[0].path().unwrap()));
            card.tokenizer().unwrap();
        },
    )
    .await;

    let legacy_home = tempdir().unwrap();
    let mut legacy: ModelDeploymentCard = serde_json::from_value(legacy).unwrap();
    temp_env::async_with_vars(
        [
            ("HOME", Some(legacy_home.path().to_str().unwrap())),
            ("HF_HUB_CACHE", Some(cache.to_str().unwrap())),
            ("HF_HUB_OFFLINE", Some("1")),
            ("MODEL_EXPRESS_URL", Some("invalid URI")),
        ],
        async {
            legacy.download_config(None).await.unwrap();
            assert_eq!(reloaded_card(&legacy).mdcsum(), checksum);
            assert!(legacy.extra_files[0].checksum_matches(legacy.extra_files[0].path().unwrap()));
            legacy.tokenizer().unwrap();
        },
    )
    .await;

    let dir = mistral_model::model_dir(true, "v15", &["low", "high"]);
    std::fs::write(dir.path().join("tokenizer.json"), []).unwrap();
    let mut card = ModelDeploymentCard::load_from_disk(dir.path(), None).unwrap();
    let checksum = card.mdcsum().to_owned();
    let expected = card.extra_files[0].clone();
    let hosted = tempdir().unwrap();
    for entry in std::fs::read_dir(dir.path()).unwrap() {
        let entry = entry.unwrap();
        std::fs::copy(entry.path(), hosted.path().join(entry.file_name())).unwrap();
    }
    card.move_to_url(
        url::Url::from_directory_path(hosted.path())
            .unwrap()
            .as_str(),
    )
    .unwrap();
    assert_eq!(
        card.extra_files[0].url().unwrap().to_file_path().unwrap(),
        hosted.path().join("tokenizer.json")
    );
    assert_eq!(card.extra_files[0].checksum(), expected.checksum());
    assert_eq!(card.extra_files[0].size(), Some(0));
    let wire = serde_json::to_string(&card).unwrap();
    let mut receiver: ModelDeploymentCard = serde_json::from_str(&wire).unwrap();
    dir.close().unwrap();
    let second_home = tempdir().unwrap();
    temp_env::async_with_vars(
        [("HOME", Some(second_home.path().to_str().unwrap()))],
        async {
            receiver.download_config(None).await.unwrap();
            assert_eq!(reloaded_card(&receiver).mdcsum(), checksum);
            assert_eq!(receiver.extra_files[0].size(), Some(0));
            assert!(
                receiver.extra_files[0].checksum_matches(receiver.extra_files[0].path().unwrap())
            );
            receiver.tokenizer().unwrap();
        },
    )
    .await;
}

#[tokio::test]
#[serial_test::serial]
async fn download_config_uses_matching_hf_snapshot_without_moving_main() -> anyhow::Result<()> {
    use dynamo_model_card::model_card::ModelInfoType;
    use std::fs;

    const REPO: &str = "test-org/two-revisions";
    let temp = tempdir()?;
    let cache = temp.path().join("hub");
    let repo = cache.join("models--test-org--two-revisions");
    let full_revision = "a".repeat(40);
    let full = repo.join("snapshots").join(&full_revision);
    let metadata = repo.join("snapshots").join("b".repeat(40));
    let main_ref = repo.join("refs/main");
    fs::create_dir_all(main_ref.parent().unwrap())?;
    fs::write(&main_ref, &full_revision)?;

    let config: serde_json::Value =
        serde_json::from_slice(&fs::read(format!("{HF_PATH}/config.json"))?)?;
    let tokenizer = fs::read(format!("{HF_PATH}/tokenizer.json"))?;
    for (snapshot, eos) in [(&full, 2), (&metadata, 3)] {
        fs::create_dir_all(snapshot)?;
        let mut config = config.clone();
        config["eos_token_id"] = eos.into();
        fs::write(snapshot.join("config.json"), serde_json::to_vec(&config)?)?;
        let mut tokenizer = tokenizer.clone();
        tokenizer.extend(std::iter::repeat_n(b'\n', eos));
        fs::write(snapshot.join("tokenizer.json"), tokenizer)?;
        fs::write(
            snapshot.join("preprocessor_config.json"),
            serde_json::json!({"eos_token_id":eos}).to_string(),
        )?;
    }
    fs::write(full.join("pytorch_model.bin"), b"weights")?;
    fs::write(full.join("special_tokens_map.json"), b"{}")?;

    let mut worker = ModelDeploymentCard::load_from_disk(&metadata, None)?;
    worker.move_to_url(&format!("hf://{REPO}/"))?;
    let card: ModelDeploymentCard = serde_json::from_value(serde_json::to_value(worker)?)?;

    // Only the last case removes the snapshot to exercise deliberate cache misses.
    for (no_shared_storage, offline) in [(false, false), (true, false), (false, true), (true, true)]
    {
        let home = tempdir()?;
        let mx = std::net::TcpListener::bind("127.0.0.1:0")?;
        mx.set_nonblocking(true)?;
        let mx_endpoint = format!("http://{}", mx.local_addr()?);
        temp_env::async_with_vars(
            [
                ("HOME", Some(home.path().to_str().unwrap())),
                ("HF_HUB_CACHE", Some(cache.to_str().unwrap())),
                ("HF_HUB_OFFLINE", offline.then_some("1")),
                (
                    "MODEL_EXPRESS_NO_SHARED_STORAGE",
                    no_shared_storage.then_some("1"),
                ),
                ("MODEL_EXPRESS_URL", Some(mx_endpoint.as_str())),
            ],
            async {
                let mut frontend = card.clone();
                tokio::time::timeout(
                    std::time::Duration::from_secs(5),
                    frontend.download_config(None),
                )
                .await??;
                assert!(
                    matches!(mx.accept(), Err(error) if error.kind() == std::io::ErrorKind::WouldBlock),
                    "warm metadata fetch contacted ModelExpress"
                );
                let local = frontend.local_dir();
                assert_eq!(
                    frontend.resolved_model_info()?.unwrap().eos_token_ids(),
                    vec![3]
                );
                for name in ["tokenizer.json", "preprocessor_config.json"] {
                    assert_eq!(fs::read(local.join(name))?, fs::read(metadata.join(name))?);
                }
                assert!(!local.join("special_tokens_map.json").exists());
                assert_eq!(fs::read_to_string(&main_ref)?, full_revision);
                for ignore_weights in [true, false] {
                    let fetched = tokio::time::timeout(
                        std::time::Duration::from_secs(5),
                        dynamo_model_card::hub::from_hf(REPO, ignore_weights),
                    )
                    .await;
                    assert!(
                        matches!(mx.accept(), Err(error) if error.kind() == std::io::ErrorKind::WouldBlock),
                        "warm cache fetch contacted ModelExpress"
                    );
                    assert_eq!(fetched??, full);
                }

                if no_shared_storage && offline {
                    // The blob-only checks can fall back to ModelExpress after removing the snapshot.
                    let download = |mut recovered: ModelDeploymentCard| temp_env::async_with_vars(
                        [("MODEL_EXPRESS_URL", Some("invalid URI"))],
                        async move {
                            recovered.download_config(None).await?;
                            let dir = recovered.local_dir();
                            for (file, _) in recovered.iter_metadata_files() {
                                let path = file.path().unwrap();
                                assert_eq!(path.parent(), Some(dir.as_path()));
                                assert!(file.checksum_matches(path));
                            }
                            Ok::<_, anyhow::Error>(recovered)
                        },
                    );
                    let blobs = home.path().join(".cache/dynamo/mdc/blobs");
                    let blob_for = |name: &str| {
                        let files = card.iter_metadata_files();
                        let (file, _) = files
                            .iter()
                            .find(|(file, _)| file.basename() == Some(name))
                            .unwrap();
                        blobs.join(file.checksum().hash())
                    };
                    let config_blob = blob_for("config.json");
                    let tokenizer_blob = blob_for("tokenizer.json");
                    let config = fs::read(&config_blob)?;
                    let tokenizer = fs::read(&tokenizer_blob)?;
                    // A second repo declares the same config but has no matching snapshot.
                    let wrong_config = fs::read(full.join("config.json"))?;
                    assert_eq!(wrong_config.len(), config.len());
                    for (reverse, corrupt, overlay) in [
                        (false, false, false),
                        (true, false, false),
                        (true, true, false),
                        (true, false, true),
                    ] {
                        let mut duplicate = card.clone();
                        let mut extra = CheckedFile::from_disk(metadata.join("config.json"))?;
                        extra.move_to_url(url::Url::parse("hf://test-org/other/config.json")?);
                        if reverse {
                            let Some(ModelInfoType::HfConfigJson(typed)) = duplicate.model_info.as_mut() else {
                                panic!("expected HF config");
                            };
                            std::mem::swap(typed, &mut extra);
                            if overlay {
                                extra.move_to_disk(home.path().join("missing/config.json"));
                            }
                        }
                        duplicate.extra_files.push(extra);
                        if corrupt {
                            fs::write(&config_blob, &wrong_config)?;
                        } else {
                            fs::remove_file(&config_blob)?;
                        }
                        temp_env::async_with_vars(
                            [("MODEL_EXPRESS_URL", Some("invalid URI"))],
                            async { duplicate.download_config(overlay.then_some(metadata.as_path())).await },
                        ).await?;
                        assert_eq!(fs::read(&config_blob)?, config);
                    }
                    // Main has the right config but a different tokenizer and generation settings.
                    fs::write(full.join("config.json"), &config)?;
                    fs::write(full.join("generation_config.json"), br#"{"eos_token_id":99}"#)?;
                    fs::remove_file(&config_blob)?;
                    fs::remove_dir_all(&local)?;
                    let exact = download(card.clone()).await?;
                    assert!(local.join("preprocessor_config.json").exists());
                    assert_eq!(exact.resolved_model_info()?.unwrap().eos_token_ids(), vec![3]);

                    // Without the exact revision, only the checked bytes may come from main.
                    // Keep the previous resolve's preprocessor link readable.
                    fs::remove_file(metadata.join("config.json"))?;
                    fs::remove_file(metadata.join("tokenizer.json"))?;
                    fs::remove_file(&config_blob)?;
                    let partial = download(card.clone()).await?;
                    assert_eq!(fs::read(&config_blob)?, config);
                    assert_eq!(fs::read(partial.local_dir().join("tokenizer.json"))?, tokenizer);
                    assert!(!partial.local_dir().join("preprocessor_config.json").exists());
                    // An exact resolve for the same card can harvest siblings after this one.
                    fs::write(local.join("generation_config.json"), br#"{"eos_token_id":99}"#)?;
                    assert_eq!(partial.resolved_model_info()?.unwrap().eos_token_ids(), vec![3]);
                    let retried = download(partial.clone()).await?;
                    assert_eq!(retried.local_dir(), partial.local_dir());
                    assert_eq!(retried.resolved_model_info()?.unwrap().eos_token_ids(), vec![3]);
                    assert!(local.join("preprocessor_config.json").exists());

                    // An auxiliary repo supplies a processor, not this partial card's generation settings.
                    let aux = cache.join("models--test-org--aux/snapshots/aux");
                    fs::create_dir_all(&aux)?;
                    fs::write(aux.join("generation_config.json"), br#"{"eos_token_id":45}"#)?;
                    let processor = aux.join("preprocessor_config.json");
                    fs::write(&processor, b"{}")?;
                    let mut extra = CheckedFile::from_disk(processor)?;
                    extra.move_to_url(url::Url::parse("hf://test-org/aux/preprocessor_config.json")?);
                    let mut mixed = card.clone();
                    mixed.extra_files.push(extra);
                    let resolved = download(mixed.clone()).await?;
                    assert_eq!(resolved.resolved_model_info()?.unwrap().eos_token_ids(), vec![3]);

                    // Keep the partial HF match while sourcing the config from the processor directory.
                    let Some(ModelInfoType::HfConfigJson(local_config)) = mixed.model_info.as_mut() else {
                        panic!("expected HF config");
                    };
                    mixed.extra_files.push(local_config.clone());
                    let path = aux.join("config.json");
                    local_config.move_to_disk(&path);
                    for (bytes, eos) in [(&config, 45), (&wrong_config, 3)] {
                        fs::write(&path, bytes)?;
                        let resolved = download(mixed.clone()).await?;
                        assert_eq!(resolved.resolved_model_info()?.unwrap().eos_token_ids(), vec![eos]);
                    }

                    // A local template can contribute siblings without sharing the exact directory.
                    let sources = [tempdir()?, tempdir()?];
                    for (source, eos) in sources.iter().zip([Some(45), None]) {
                        let template = source.path().join("custom.jinja");
                        fs::write(&template, b"{{messages}}")?;
                        fs::write(source.path().join("preprocessor_config.json"), b"{}")?;
                        if let Some(id) = eos {
                            fs::write(source.path().join("generation_config.json"),
                                serde_json::json!({"eos_token_id": id}).to_string())?;
                        }
                        let mut mixed = card.clone();
                        mixed.chat_template_file = Some(PromptFormatterArtifact::HfChatTemplateJinja {
                            is_custom: true, file: CheckedFile::from_disk(template)?,
                        });
                        let ordinary = mixed.local_dir();
                        let mixed = download(mixed).await?;
                        fs::create_dir_all(&ordinary)?;
                        fs::write(ordinary.join("generation_config.json"), br#"{"eos_token_id":99}"#)?;
                        assert!(mixed.local_dir().join("preprocessor_config.json").exists());
                        assert_eq!(mixed.resolved_model_info()?.unwrap().eos_token_ids(), vec![eos.unwrap_or(3)]);
                    }
                    fs::write(full.join("config.json"), &wrong_config)?;

                    // Rebuild the resolved directory using only verified blobs.
                    fs::remove_dir_all(&local)?;
                    fs::remove_dir_all(partial.local_dir())?;
                    let recovered = download(card.clone()).await?;
                    let local = recovered.local_dir();
                    assert_eq!(recovered.resolved_model_info()?.unwrap().eos_token_ids(), vec![3]);
                    assert_eq!(fs::read(local.join("config.json"))?, config);
                    assert_eq!(fs::read(local.join("tokenizer.json"))?, tokenizer);
                    assert!(!local.join("preprocessor_config.json").exists());
                    assert!(!local.join("special_tokens_map.json").exists());

                    fs::write(&config_blob, wrong_config)?;
                    assert!(download(card.clone()).await.is_err());
                    fs::write(&config_blob, config)?;
                    fs::remove_file(tokenizer_blob)?;
                    assert!(download(card.clone()).await.is_err());
                }
                Ok::<_, anyhow::Error>(())
            },
        )
        .await?;
    }
    Ok(())
}

#[test]
#[serial_test::serial]
fn test_basetenkenizer_model_card_matches_hf_and_uses_prefix_cache() {
    temp_env::with_vars(
        [
            ("DYN_TOKENIZER_CACHE", Some("1")),
            ("DYN_TOKENIZER_CACHE_EXTEND", Some("1")),
        ],
        || {
            let model = "model-card-basetenkenizer-cache-integration";
            let dir = tempdir().unwrap();
            let tokenizer_path = dir.path().join("tokenizer.json");
            let vocab: serde_json::Map<String, serde_json::Value> = [
                "<unk>", " ", "!", ",", "H", "T", "d", "e", "h", "l", "o", "r", "w", "He", "ll",
                "llo", "or", "ld",
            ]
            .into_iter()
            .enumerate()
            .map(|(id, token)| (token.to_string(), id.into()))
            .collect();
            let tokenizer = serde_json::json!({
                "version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
                "normalizer": null, "pre_tokenizer": null, "post_processor": null, "decoder": null,
                "model": {"type": "BPE", "dropout": null, "unk_token": "<unk>",
                    "continuing_subword_prefix": null, "end_of_word_suffix": null,
                    "fuse_unk": false, "byte_fallback": false, "ignore_merges": false,
                    "vocab": vocab,
                    "merges": [["H", "e"], ["l", "l"], ["ll", "o"], ["o", "r"], ["l", "d"]]}
            });
            std::fs::write(&tokenizer_path, tokenizer.to_string()).unwrap();
            std::fs::write(
                dir.path().join("tokenizer_config.json"),
                r#"{
                    "added_tokens_decoder": {
                        "18": {
                            "content": "<special>",
                            "single_word": false,
                            "lstrip": false,
                            "rstrip": false,
                            "normalized": false,
                            "special": true
                        }
                    }
                }"#,
            )
            .unwrap();

            let mut mdc = ModelDeploymentCard::with_name_only(model);
            mdc.tokenizer = Some(TokenizerKind::HfTokenizerJson(
                CheckedFile::from_disk(&tokenizer_path).unwrap(),
            ));
            mdc.runtime_config.tokenizer_backend = Some(TokenizerBackend::Basetenkenizer);
            mdc.runtime_config.tokenizer_fallback_enabled = Some(false);

            let production = mdc.tokenizer().unwrap();
            let direct = HuggingFaceTokenizer::from_file(tokenizer_path.to_str().unwrap()).unwrap();

            let cached_tokens =
                dynamo_runtime::metrics::frontend_perf::TOKENIZER_CACHE_CACHED_TOKENS_TOTAL
                    .with_label_values(&[model]);
            let uncached_tokens =
                dynamo_runtime::metrics::frontend_perf::TOKENIZER_CACHE_UNCACHED_TOKENS_TOTAL
                    .with_label_values(&[model]);
            let cached_before = cached_tokens.get();
            let uncached_before = uncached_tokens.get();

            let prompts = ["<special>Hello, world!", "<special>The world"];
            let mut returned_tokens = 0_u64;
            for prompt in prompts {
                let actual = production.encode(prompt).unwrap().token_ids().to_vec();
                let expected = direct.encode(prompt).unwrap().token_ids().to_vec();
                assert_eq!(
                    actual.first(),
                    Some(&18),
                    "the sibling-only special token must retain its configured token ID"
                );
                assert_eq!(
                    actual, expected,
                    "Baseten and HuggingFace paths must remain token-exact"
                );
                returned_tokens += actual.len() as u64;
            }

            let cached_delta = cached_tokens.get() - cached_before;
            let uncached_delta = uncached_tokens.get() - uncached_before;
            assert!(
                cached_delta > 0,
                "the second request should reuse the shared special-token prefix"
            );
            assert_eq!(
                cached_delta + uncached_delta,
                returned_tokens,
                "cache token accounting must cover every returned token"
            );
            assert_eq!(
                production.decode(&[18], false).unwrap().as_str(),
                "<special>",
                "the sibling-only special token must remain decodable"
            );

            production
                .encode_segments(&[EncodeSegment::new("Hello, world!", false)])
                .expect("selected Baseten backend must preserve segmented encoding support");
        },
    );
}

#[test]
#[serial_test::serial]
fn test_basetenkenizer_load_failure_falls_back_to_hf() {
    temp_env::with_vars(
        [
            ("DYN_TOKENIZER_CACHE", Some("0")),
            ("DYN_TOKENIZER_FALLBACK", None),
        ],
        || {
            let (_dir, tokenizer_path) = unsupported_alternate_tokenizer();

            assert!(
                BasetenTokenizer::from_file(tokenizer_path.to_str().unwrap()).is_err(),
                "fixture must remain unsupported by the Baseten BPE backend"
            );

            let mut mdc = ModelDeploymentCard::with_name_only("baseten-fallback");
            mdc.tokenizer = Some(TokenizerKind::HfTokenizerJson(
                CheckedFile::from_disk(&tokenizer_path).unwrap(),
            ));
            mdc.runtime_config.tokenizer_backend = Some(TokenizerBackend::Basetenkenizer);

            let tokenizer = mdc
                .tokenizer()
                .expect("unsupported Baseten tokenizer must fall back to HuggingFace");
            assert_eq!(
                tokenizer.encode("hello").unwrap().token_ids(),
                &[1],
                "fallback must remain usable"
            );
        },
    );
}

#[test]
#[serial_test::serial]
fn test_alternate_tokenizer_load_failure_is_rejected_when_fallback_is_disabled() {
    temp_env::with_vars(
        [
            ("DYN_TOKENIZER_CACHE", Some("0")),
            ("DYN_TOKENIZER_FALLBACK", Some("1")),
        ],
        || {
            for backend in [
                TokenizerBackend::Fastokens,
                TokenizerBackend::Basetenkenizer,
            ] {
                let (_dir, tokenizer_path) = unsupported_alternate_tokenizer();
                let mut mdc = ModelDeploymentCard::with_name_only("strict-tokenizer");
                mdc.tokenizer = Some(TokenizerKind::HfTokenizerJson(
                    CheckedFile::from_disk(&tokenizer_path).unwrap(),
                ));
                mdc.runtime_config.tokenizer_backend = Some(backend);
                mdc.runtime_config.tokenizer_fallback_enabled = Some(false);

                let error = mdc
                    .tokenizer()
                    .err()
                    .expect("unsupported alternate tokenizer must fail without fallback")
                    .to_string();
                assert!(error.contains(backend.as_str()));
                assert!(error.contains("fallback is disabled"));
            }
        },
    );
}

#[test]
#[serial_test::serial]
fn default_and_fastokens_share_hf_decoding() {
    temp_env::with_vars(
        [("DYN_TOKENIZER", None), ("DYN_TOKENIZER_CACHE", Some("0"))],
        || {
            let mut card = ModelDeploymentCard::load_from_disk(HF_PATH, None).unwrap();
            card.runtime_config.tokenizer_fallback_enabled = Some(false);
            // TinyLlama encodes the emoji as four bytes. Flush the last run at stream end.
            let text = "café 北京 😀";
            let ids = [274, 28059, 29871, 30662, 30675, 29871, 243, 162, 155, 131];
            for backend in [None, Some(TokenizerBackend::Fastokens)] {
                card.runtime_config.tokenizer_backend = backend;
                let tokenizer = card.tokenizer().unwrap();
                assert_eq!(tokenizer.encode(text).unwrap().token_ids(), ids);
                assert_eq!(tokenizer.decode(&ids, false).unwrap().as_str(), text);
                let mut stream = tokenizer.decode_stream(&[], false);
                for id in ids {
                    stream.step(id).unwrap();
                }
                assert_eq!(stream.finish().unwrap().as_deref(), Some("😀"));
            }
        },
    );
}

#[test]
#[serial_test::serial]
fn test_hf_model_card_disables_serialized_padding_and_truncation() {
    temp_env::with_vars([("DYN_TOKENIZER_CACHE", Some("0"))], || {
        let dir = tempdir().unwrap();
        let tokenizer_path = dir.path().join("tokenizer.json");
        std::fs::write(
            &tokenizer_path,
            r#"{
                "version": "1.0",
                "truncation": {
                    "direction": "Right",
                    "max_length": 2,
                    "strategy": "LongestFirst",
                    "stride": 0
                },
                "padding": {
                    "strategy": {"Fixed": 8},
                    "direction": "Right",
                    "pad_to_multiple_of": null,
                    "pad_id": 0,
                    "pad_type_id": 0,
                    "pad_token": "[UNK]"
                },
                "added_tokens": [],
                "normalizer": null,
                "pre_tokenizer": {"type": "Whitespace"},
                "post_processor": null,
                "decoder": null,
                "model": {
                    "type": "WordLevel",
                    "vocab": {"[UNK]": 0, "hello": 1, "world": 2, "again": 3},
                    "unk_token": "[UNK]"
                }
            }"#,
        )
        .unwrap();

        let mut mdc = ModelDeploymentCard::with_name_only("hf-online-normalization");
        mdc.tokenizer = Some(TokenizerKind::HfTokenizerJson(
            CheckedFile::from_disk(&tokenizer_path).unwrap(),
        ));

        let tokenizer = mdc.tokenizer().unwrap();
        assert_eq!(
            tokenizer.encode("hello world again").unwrap().token_ids(),
            &[1, 2, 3],
            "online tokenization must not apply serialized padding or truncation, \
             which would give [1, 2, 0, 0, 0, 0, 0, 0]"
        );
    });
}

#[tokio::test]
#[serial_test::serial]
async fn native_tekken_with_tiktoken_keeps_legacy_card_identity() -> anyhow::Result<()> {
    use dynamo_model_card::local_model::LocalModelBuilder;
    for version in ["v13", "v15"] {
        let dir = mistral_model::model_dir(true, version, &["low", "high"]);
        #[cfg(unix)]
        {
            let link = dir.path().join("tiktoken.model");
            std::fs::remove_file(dir.path().join("tokenizer.json"))?;
            std::os::unix::fs::symlink("tiktoken.model", &link)?;
            let card = ModelDeploymentCard::load_from_disk(dir.path(), None)?;
            assert!(matches!(card.tokenizer, Some(TokenizerKind::TekkenJson(_))));
            std::fs::remove_file(&link)?;
            std::fs::write(&link, [])?;
            let named = dir.path().join("custom.tiktoken");
            std::fs::write(&named, b"unused")?;
            use std::os::unix::fs::PermissionsExt as _;
            std::fs::set_permissions(&named, std::fs::Permissions::from_mode(0o000))?;
            let selected = ModelDeploymentCard::load_from_disk(dir.path(), None)?;
            assert_eq!(selected.mdcsum(), card.mdcsum());
            std::fs::remove_file(named)?;
            let hf = dir.path().join("tokenizer.json");
            std::os::unix::fs::symlink("tokenizer.json", &hf)?;
            std::fs::copy(PathBuf::from(TIKTOKEN_PATH).join("tiktoken.model"), &link)?;
            let selected = ModelDeploymentCard::load_from_disk(dir.path(), None)?;
            assert_eq!(selected.mdcsum(), card.mdcsum());
            std::fs::remove_file(hf)?;
            std::fs::remove_file(link)?;
        }
        std::fs::write(dir.path().join("tokenizer.json"), [])?;
        let original = LocalModelBuilder::default()
            .model_path(dir.path().to_path_buf())
            .self_host_metadata(false)
            .build()
            .await?;
        // Reconstruct the old worker's dual slot, independently of the new card's hash cache.
        let mut wire = serde_json::to_value(original.card())?;
        let tekken = wire["tokenizer"]["tekken_json"].take();
        wire["tokenizer"] = serde_json::json!({
            "tekken_json_with_hf_fallback": {
                "tekken": tekken,
                "hf": original.card().extra_files[0]
            }
        });
        let legacy: ModelDeploymentCard = serde_json::from_value(wire)?;
        let alternate = dir.path().join("tiktoken.model");
        std::fs::copy(
            PathBuf::from(TIKTOKEN_PATH).join("tiktoken.model"),
            &alternate,
        )?;
        for unreadable in [false, true] {
            #[cfg(unix)]
            if unreadable {
                use std::os::unix::fs::PermissionsExt as _;
                std::fs::set_permissions(&alternate, std::fs::Permissions::from_mode(0o000))?;
                if std::fs::File::open(&alternate).is_ok() {
                    continue;
                }
            }
            #[cfg(not(unix))]
            if unreadable {
                continue;
            }
            let local = LocalModelBuilder::default()
                .model_path(dir.path().to_path_buf())
                .self_host_metadata(false)
                .build()
                .await?;
            let card: ModelDeploymentCard =
                serde_json::from_value(serde_json::to_value(local.card())?)?;
            assert!(matches!(card.tokenizer, Some(TokenizerKind::TekkenJson(_))));
            assert_eq!(
                card.mdcsum(),
                legacy.mdcsum(),
                "{version}, unreadable={unreadable}"
            );
            assert_eq!(card.extra_files.len(), 1);
            assert_eq!(card.extra_files[0].size(), Some(0));
            card.tokenizer()?;
        }
    }
    Ok(())
}

#[tokio::test]
#[serial_test::serial]
async fn empty_preferred_tokenizer_keeps_default_and_advertised_tiktoken() -> anyhow::Result<()> {
    use dynamo_model_card::local_model::LocalModelBuilder;
    let dir = tempdir()?;
    for name in ["config.json", "tokenizer_config.json", "tiktoken.model"] {
        std::fs::copy(
            PathBuf::from(TIKTOKEN_PATH).join(name),
            dir.path().join(name),
        )?;
    }
    let advertised = ModelDeploymentCard::load_from_disk(dir.path(), None)?;
    let wire = serde_json::to_string(&advertised)?;
    std::fs::write(dir.path().join("tokenizer.json"), [])?;
    let mut builder = LocalModelBuilder::default();
    builder
        .model_path(dir.path().to_path_buf())
        .self_host_metadata(false);
    let local = tokio::time::timeout(std::time::Duration::from_secs(5), builder.build()).await??;
    let explicit: ModelDeploymentCard = serde_json::from_str(&wire)?;
    let direct =
        TikTokenTokenizer::from_file_auto(dir.path().join("tiktoken.model").to_str().unwrap())?;
    let prompt = "Hello, tokenizer fallback!";
    let expected = direct.encode(prompt)?.token_ids().to_vec();
    for card in [local.card(), &explicit] {
        assert!(matches!(
            card.tokenizer,
            Some(TokenizerKind::TikTokenModel(_))
        ));
        assert_eq!(card.tokenizer()?.encode(prompt)?.token_ids(), expected);
    }
    std::fs::remove_file(dir.path().join("tiktoken.model"))?;
    let error = ModelDeploymentCard::load_from_disk(dir.path(), None).unwrap_err();
    assert!(error.to_string().contains("Empty model metadata file"));
    Ok(())
}

#[test]
#[serial_test::serial]
fn test_tiktoken_model_card_cache_matches_direct_tokenizer_and_records_tokens() {
    let model = "model-card-tiktoken-cache-integration";
    let mut mdc = ModelDeploymentCard::load_from_disk(TIKTOKEN_PATH, None).unwrap();
    mdc.set_name(model);

    let production = mdc.tokenizer().unwrap();
    let direct =
        TikTokenTokenizer::from_file_auto(&format!("{TIKTOKEN_PATH}/tiktoken.model")).unwrap();

    let cached_tokens = dynamo_runtime::metrics::frontend_perf::TOKENIZER_CACHE_CACHED_TOKENS_TOTAL
        .with_label_values(&[model]);
    let uncached_tokens =
        dynamo_runtime::metrics::frontend_perf::TOKENIZER_CACHE_UNCACHED_TOKENS_TOTAL
            .with_label_values(&[model]);
    let cached_before = cached_tokens.get();
    let uncached_before = uncached_tokens.get();

    let prompts = [
        "<|im_start|>system\nYou are concise.<|im_end|><|im_start|>user\nExplain prefix caching.<|im_end|>",
        "<|im_start|>system\nYou are concise.<|im_end|><|im_start|>user\nNow include Unicode: 北京 😀.<|im_end|>",
    ];
    let mut returned_tokens = 0_u64;
    for prompt in prompts {
        let actual = production.encode(prompt).unwrap().token_ids().to_vec();
        let expected = direct.encode(prompt).unwrap().token_ids().to_vec();
        assert_eq!(
            actual, expected,
            "cached production path must remain token-exact"
        );
        returned_tokens += actual.len() as u64;
    }

    let cached_delta = cached_tokens.get() - cached_before;
    let uncached_delta = uncached_tokens.get() - uncached_before;
    assert!(
        cached_delta > 0,
        "the second request should reuse the shared chat prefix"
    );
    assert_eq!(
        cached_delta + uncached_delta,
        returned_tokens,
        "cache token accounting must cover every returned token"
    );
}

#[tokio::test]
async fn test_prompt_formatter_from_hf_like_local_repo() {
    let mdc = ModelDeploymentCard::load_from_disk(HF_PATH, None).unwrap();
    // Verify prompt formatter was found
    match mdc.prompt_formatter {
        Some(PromptFormatterArtifact::HfTokenizerConfigJson(_)) => (),
        _ => panic!("Expected HfTokenizerConfigJson prompt formatter"),
    }
}

#[tokio::test]
async fn test_missing_required_files() {
    // Create empty temp directory
    let temp_dir = tempdir().unwrap();
    let result = ModelDeploymentCard::load_from_disk(temp_dir.path(), None);
    assert!(result.is_err());
    let err = result.unwrap_err().to_string();
    // Should fail because config.json is missing
    assert!(err.contains("unable to extract"));
}

/// Models without tokenizer.json (e.g. Qwen3-Omni which ships vocab.json + merges.txt)
/// should load successfully with tokenizer set to None. The frontend must use a
/// non-Rust chat processor for these models (e.g. --dyn-chat-processor vllm).
#[tokio::test]
async fn test_model_loads_without_tokenizer_json() {
    let path = "tests/data/sample-models/mock-no-tokenizer-json";
    let mdc = ModelDeploymentCard::load_from_disk(path, None).unwrap();
    assert!(
        mdc.tokenizer.is_none(),
        "Expected tokenizer to be None for model without tokenizer.json"
    );
    assert!(!mdc.has_tokenizer(), "has_tokenizer() should be false");
    // Model info should still be loaded
    assert!(mdc.model_info.is_some());
}

/// chat_template.json should be picked up as a fallback when chat_template.jinja
/// does not exist (e.g. Qwen3-Omni). The fixture's tokenizer_config.json has no
/// inline chat_template, so this is the only template source.
#[tokio::test]
async fn test_chat_template_json_fallback() {
    let path = "tests/data/sample-models/mock-no-tokenizer-json";
    let mdc = ModelDeploymentCard::load_from_disk(path, None).unwrap();
    match &mdc.chat_template_file {
        Some(PromptFormatterArtifact::HfChatTemplateJson { file, is_custom }) => {
            assert!(!is_custom, "Should not be marked as custom template");
            let p = file.path().expect("Should be a local path");
            assert!(
                p.ends_with("chat_template.json"),
                "Expected chat_template.json, got {:?}",
                p
            );
        }
        other => panic!("Expected HfChatTemplateJson, got {:?}", other),
    }
}

#[tokio::test]
#[serial_test::serial]
async fn hosted_tokenizer_duplicate_prefers_matching_revision() -> anyhow::Result<()> {
    use dynamo_model_card::model_card::ModelInfoType;
    use std::fs;
    let worker = mistral_model::model_dir(true, "v15", &["low", "high"]);
    fs::remove_file(worker.path().join("generation_config.json"))?;
    let mut card = ModelDeploymentCard::load_from_disk(worker.path(), None)?;
    card.source_path = Some("test-org/hosted-revision-assessment".into());
    assert!(card.gen_config.is_none());
    let legacy_extra = card.extra_files[0].clone();
    let checksum = card.mdcsum().to_string();
    let hosted = tempdir()?;
    let cache = tempdir()?;
    let repo = cache
        .path()
        .join("models--test-org--hosted-revision-assessment");
    let a = repo.join("snapshots").join("a".repeat(40));
    let b = repo.join("snapshots").join("b".repeat(40));
    fs::create_dir_all(&a)?;
    fs::create_dir_all(&b)?;
    fs::create_dir(repo.join("refs"))?;
    fs::write(repo.join("refs/main"), "b".repeat(40))?;
    for entry in fs::read_dir(worker.path())? {
        let entry = entry?;
        for target in [hosted.path(), a.as_path(), b.as_path()] {
            fs::copy(entry.path(), target.join(entry.file_name()))?;
        }
    }
    let mut different = fs::read(b.join("tokenizer.json"))?;
    different.push(b'\n');
    fs::write(b.join("tokenizer.json"), different)?;
    fs::write(b.join("generation_config.json"), br#"{"eos_token_id":99}"#)?;
    card.move_to_url(
        url::Url::from_directory_path(hosted.path())
            .unwrap()
            .as_str(),
    )?;
    let Some(ModelInfoType::HfConfigJson(config)) = card.model_info.as_mut() else {
        panic!("HF config required");
    };
    let hosted_config = config.clone();
    config.move_to_url(url::Url::parse(
        "hf://test-org/hosted-revision-assessment/config.json",
    )?);
    let mut wire = serde_json::to_value(card)?;
    wire["extra_files"][0] = serde_json::to_value(legacy_extra)?;
    let mut card: ModelDeploymentCard = serde_json::from_value(wire)?;
    assert_eq!(card.mdcsum(), checksum);
    worker.close()?;
    for (exact, hosted_only, expected_eos) in
        [(true, false, 2), (false, false, 99), (false, true, 2)]
    {
        if hosted_only {
            // Only the tokenizer matches, so B's unadvertised EOS must be ignored.
            card.model_info = Some(ModelInfoType::HfConfigJson(hosted_config.clone()));
            fs::copy(
                hosted.path().join("tokenizer.json"),
                b.join("tokenizer.json"),
            )?;
            fs::write(b.join("config.json"), b"{}")?;
        } else if !exact {
            fs::remove_dir_all(&a)?;
        }
        let home = tempdir()?;
        temp_env::async_with_vars(
            [
                ("HOME", Some(home.path().to_str().unwrap())),
                ("HF_HUB_CACHE", Some(cache.path().to_str().unwrap())),
                ("HF_HUB_OFFLINE", Some("1")),
                ("MODEL_EXPRESS_URL", Some("invalid URI")),
            ],
            async {
                let mut frontend = card.clone();
                tokio::time::timeout(
                    std::time::Duration::from_secs(5),
                    frontend.download_config(None),
                )
                .await??;
                let eos = frontend
                    .resolved_model_info()?
                    .unwrap()
                    .eos_token_ids()
                    .to_vec();
                assert_eq!(reloaded_card(&frontend).mdcsum(), checksum);
                assert!(
                    frontend.extra_files[0]
                        .checksum_matches(frontend.extra_files[0].path().unwrap())
                );
                frontend.tokenizer()?;
                assert_eq!(eos, vec![expected_eos]);
                assert_eq!(fs::read_to_string(repo.join("refs/main"))?, "b".repeat(40));
                Ok::<_, anyhow::Error>(())
            },
        )
        .await?;
    }
    Ok(())
}
