// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::types::openai::completions::OpenAICompletionsStreamingEngine;
use dynamo_frontend_protocols::openai::ParsingOptions;
use dynamo_lora::runtime::{
    RuntimeLoraConfig, RuntimeLoraError, RuntimeLoraSelection, resolve_runtime_lora_model,
    supports_runtime_lora,
};
use dynamo_model_card::model_card::ModelDeploymentCard;
use dynamo_router_protocol::worker_type::WorkerType;
use dynamo_runtime::component::Endpoint;

use crate::{
    ChatEngineSelection, CommittedCatalog, Model, ModelManager, ModelManagerError, WorkerSet,
};

fn is_base_card(card: &ModelDeploymentCard) -> bool {
    card.lora.is_none()
        && card.requires_preprocessing()
        && matches!(card.worker_type, None | Some(WorkerType::Aggregated))
}

fn is_base_surface(worker_set: &WorkerSet) -> bool {
    is_base_card(worker_set.card())
}

pub(crate) fn advertises_runtime_lora(card: &ModelDeploymentCard) -> bool {
    is_base_card(card) && supports_runtime_lora(&card.runtime_config, true, true, true)
}

pub(crate) async fn attach_runtime_configs(
    worker_set: &mut WorkerSet,
    manager: &ModelManager,
    endpoint: &Endpoint,
) -> anyhow::Result<()> {
    if is_base_surface(worker_set) && RuntimeLoraConfig::from_env()?.enabled {
        worker_set.set_runtime_config_watcher(
            manager
                .get_or_create_runtime_config_watcher(endpoint)
                .await?,
        );
    }
    Ok(())
}

/// Runtime LoRA requires Rust preprocessing, not a Python-owned chat pipeline.
pub fn has_chat_surface(worker_set: &WorkerSet) -> bool {
    worker_set.has_chat_engine() && !worker_set.chat_engine_parses_output
}

fn has_base_surface(model: &Model, supports_surface: fn(&WorkerSet) -> bool) -> bool {
    model
        .worker_sets()
        .iter()
        .any(|worker_set| is_base_surface(worker_set) && supports_surface(worker_set))
}

fn capable_workers(worker_set: &WorkerSet) -> usize {
    if !is_base_surface(worker_set) {
        return 0;
    }
    let Some(configs) = worker_set.runtime_configs() else {
        return 0;
    };
    let Some(available) = worker_set.available_worker_ids() else {
        return 0;
    };
    let Some(admitted) = worker_set.decision_admissions() else {
        return 0;
    };
    if configs.has_changed().is_err() || admitted.has_changed().is_err() {
        return 0;
    }
    let admitted = admitted.borrow().clone();
    let configs = configs.borrow();
    admitted
        .iter()
        .filter(|id| {
            available.contains(id)
                && configs
                    .get(id)
                    .is_some_and(|config| supports_runtime_lora(config, true, true, true))
        })
        .count()
}

fn infer_base_model(
    catalog: &CommittedCatalog,
    supports_surface: fn(&WorkerSet) -> bool,
) -> Result<String, RuntimeLoraError> {
    let mut bases = catalog.models.iter().filter(|(name, model)| {
        !catalog.aliases.contains_key(name.as_str())
            && model.worker_sets().iter().any(|worker_set| {
                let card = worker_set.card();
                card.lora.is_none()
                    && (card.model_type.supports_chat()
                        || card.model_type.supports_completions()
                        || worker_set.has_chat_engine()
                        || worker_set.has_completions_engine())
            })
    });
    let (name, model) = bases.next().ok_or(RuntimeLoraError::BaseModelRequired)?;
    if bases.next().is_some() {
        return Err(RuntimeLoraError::BaseModelRequired);
    }
    let sets = model.worker_sets();
    let mut eligible = sets
        .iter()
        .filter(|set| is_base_surface(set) && supports_surface(set));
    let first = eligible
        .next()
        .ok_or_else(|| RuntimeLoraError::BaseModelUnsupported(name.clone()))?;
    if !advertised_runtime_lora(catalog, first)
        && !eligible.any(|set| advertised_runtime_lora(catalog, set))
    {
        return Err(RuntimeLoraError::BaseModelNotFound);
    }
    Ok(name.clone())
}

/// Resolve against the same committed generation used for subsequent engine selection.
pub fn resolve_model(
    catalog: &CommittedCatalog,
    config: &RuntimeLoraConfig,
    requested_model: &str,
    supports_surface: fn(&WorkerSet) -> bool,
) -> Result<Option<RuntimeLoraSelection>, RuntimeLoraError> {
    if requested_model.is_empty() {
        return Ok(None);
    }
    resolve_runtime_lora_model(
        requested_model,
        config,
        |name| catalog.get_model(name).is_some(),
        |name| {
            catalog
                .get_model(name)
                .filter(|model| has_base_surface(model, supports_surface))
                .map(|_| catalog.canonical_name(name).to_string())
        },
        || infer_base_model(catalog, supports_surface),
    )
}

fn advertised_runtime_lora(catalog: &CommittedCatalog, set: &WorkerSet) -> bool {
    if let Some(target) = set.topology_target() {
        return catalog
            .runtime_lora_groups
            .as_ref()
            .is_some_and(|groups| groups.contains(&target.group));
    }
    // In-process callers can provide a card and watch directly.
    set.runtime_configs().is_some() && advertises_runtime_lora(set.card())
}

pub fn chat_selection(
    catalog: &CommittedCatalog,
    name: &str,
    capability: Option<&str>,
) -> Result<Option<(String, ChatEngineSelection)>, ModelManagerError> {
    chat_selection_for_capabilities(catalog, name, capability.as_slice())
}

pub fn chat_selection_for_capabilities(
    catalog: &CommittedCatalog,
    name: &str,
    capabilities: &[&str],
) -> Result<Option<(String, ChatEngineSelection)>, ModelManagerError> {
    let canonical = catalog.canonical_name(name);
    let model = catalog
        .get_model(name)
        .ok_or_else(|| ModelManagerError::ModelNotFound(name.to_string()))?;
    let matches_request = |set: &WorkerSet| {
        is_base_surface(set)
            && has_chat_surface(set)
            && capabilities
                .iter()
                .all(|key| set.supports_runtime_capability(key))
    };
    if !capabilities.is_empty() && !model.worker_sets().iter().any(|set| matches_request(set)) {
        return if model.has_chat_engine() {
            Ok(None)
        } else {
            Err(model.engine_error(false))
        };
    }
    model
        .select_worker_set_with_projection(
            |worker_set| {
                if !matches_request(worker_set) {
                    return None;
                }
                worker_set.chat_engine.clone()
            },
            capable_workers,
            |engine, selected| ChatEngineSelection {
                engine,
                parsing_options: selected.parsing_options(),
                input_policy: selected.input_policy(),
                omit_images: selected.allows_image_omission(),
            },
        )
        .map(|selection| Some((canonical.to_string(), selection)))
        .ok_or_else(|| model.engine_error(!capabilities.is_empty() || model.has_chat_engine()))
}

pub fn completions_selection(
    catalog: &CommittedCatalog,
    name: &str,
) -> Result<(OpenAICompletionsStreamingEngine, ParsingOptions), ModelManagerError> {
    let model = catalog
        .get_model(name)
        .ok_or_else(|| ModelManagerError::ModelNotFound(name.to_string()))?;
    select_completions(&model, |_| true)
        .ok_or_else(|| model.engine_error(model.has_completions_engine()))
}

pub fn completions_selection_for_capability(
    catalog: &CommittedCatalog,
    name: &str,
    capability: &str,
) -> Result<Option<(OpenAICompletionsStreamingEngine, ParsingOptions)>, ModelManagerError> {
    let model = catalog
        .get_model(name)
        .ok_or_else(|| ModelManagerError::ModelNotFound(name.to_string()))?;
    let matches_request = |set: &WorkerSet| {
        set.has_completions_engine() && set.supports_runtime_capability(capability)
    };
    if !model.worker_sets().iter().any(|set| matches_request(set)) {
        return if model.has_completions_engine() {
            Ok(None)
        } else {
            Err(model.engine_error(false))
        };
    }
    select_completions(&model, matches_request)
        .map(Some)
        .ok_or_else(|| model.engine_error(true))
}

fn select_completions(
    model: &Model,
    matches_request: impl Fn(&WorkerSet) -> bool,
) -> Option<(OpenAICompletionsStreamingEngine, ParsingOptions)> {
    model.select_worker_set_with_projection(
        |set| {
            if !matches_request(set) {
                return None;
            }
            set.completions_engine
                .clone()
                .map(|engine| (engine, set.parsing_options()))
        },
        capable_workers,
        |selection, _| selection,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat_input::ChatInputPolicy;
    use async_trait::async_trait;
    use dynamo_model_card::{
        local_model::runtime_config::{JSON_MULTIMODAL_CAPABILITY, ModelRuntimeConfig},
        model_card::{LoraInfo, ModelDeploymentCard},
        model_type::{ModelInput, ModelType},
    };
    use dynamo_router_host::worker_set_target::CommittedWorkerSetTarget;
    use dynamo_runtime::{
        DistributedRuntime, Runtime,
        distributed::DistributedConfig,
        engine::{AsyncEngine, Data},
        pipeline::{Error, ManyOut, SingleIn},
    };
    use std::{collections::HashMap, marker::PhantomData, sync::Arc};
    use tokio::sync::watch;

    struct StubEngine<Req, Resp>(PhantomData<(Req, Resp)>);

    #[async_trait]
    impl<Req: Data, Resp: Data> AsyncEngine<SingleIn<Req>, ManyOut<Resp>, Error>
        for StubEngine<Req, Resp>
    {
        async fn generate(&self, _: SingleIn<Req>) -> Result<ManyOut<Resp>, Error> {
            unimplemented!("selection test only")
        }
    }

    fn engine<Req: Data, Resp: Data>() -> Arc<dyn AsyncEngine<SingleIn<Req>, ManyOut<Resp>, Error>>
    {
        Arc::new(StubEngine(PhantomData))
    }

    struct LiveSet {
        workers: WorkerSet,
        instances: watch::Sender<Vec<u64>>,
        configs: watch::Sender<HashMap<u64, ModelRuntimeConfig>>,
    }

    fn live_set(namespace: &str, multimodal: bool) -> LiveSet {
        let mut card = ModelDeploymentCard::default();
        card.model_type = ModelType::Chat | ModelType::Completions;
        card.model_input = ModelInput::Tokens;
        card.worker_type = Some(WorkerType::Aggregated);
        card.runtime_config
            .runtime_data
            .insert(JSON_MULTIMODAL_CAPABILITY.into(), multimodal.into());
        card.runtime_config
            .taints
            .insert("dynamo.runtime-lora/v2".into());
        for (key, value) in [
            ("supports_runtime_lora_resolution", serde_json::json!(true)),
            ("runtime_lora_protocol_versions", serde_json::json!([2])),
            ("runtime_lora_schemes", serde_json::json!(["custom"])),
        ] {
            card.runtime_config.runtime_data.insert(key.into(), value);
        }
        let (instances, instance_rx) = watch::channel(vec![1]);
        let (configs, config_rx) =
            watch::channel(HashMap::from([(1, card.runtime_config.clone())]));
        let mut workers = WorkerSet::new(namespace.into(), namespace.into(), card);
        workers.chat_engine = Some(engine());
        workers.completions_engine = Some(engine());
        workers.set_instance_watcher(instance_rx);
        workers.set_runtime_config_watcher(config_rx);
        LiveSet {
            workers,
            instances,
            configs,
        }
    }

    #[test]
    fn runtime_capability_follows_live_configs_and_fails_closed_on_retirement() {
        let live = live_set("live", false);
        let capable = live.workers.card().runtime_config.clone();
        assert_eq!(capable_workers(&live.workers), 1);
        live.configs
            .send_replace(HashMap::from([(2, capable.clone())]));
        assert_eq!(capable_workers(&live.workers), 0);
        live.instances.send_replace(vec![1, 2]);
        assert_eq!(capable_workers(&live.workers), 1);
        live.configs.send_replace(HashMap::new());
        assert_eq!(capable_workers(&live.workers), 0);
        live.configs.send_replace(HashMap::from([(2, capable)]));
        drop(live.configs);
        assert_eq!(capable_workers(&live.workers), 0);

        let mut live = live_set("disaggregated", false);
        let mut card = live.workers.card().clone();
        card.worker_type = Some(WorkerType::Decode);
        let configs = live.workers.runtime_configs().unwrap().clone();
        let instances = live.workers.decision_admissions().unwrap().clone();
        live.workers = WorkerSet::new("disaggregated".into(), "decode".into(), card);
        live.workers.set_instance_watcher(instances);
        live.workers.set_runtime_config_watcher(configs);
        assert_eq!(capable_workers(&live.workers), 0);
    }

    #[tokio::test]
    async fn runtime_capability_intersects_admission_and_excludes_retired_cohorts() {
        let runtime = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(runtime.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let endpoint = drt
            .namespace("lora-admission")
            .unwrap()
            .component("workers")
            .unwrap()
            .endpoint("generate");
        let mut live = live_set("lora-admission", false);
        let card = Arc::new(live.workers.card().clone());
        let (admitted, admitted_rx) = watch::channel(vec![2]);
        live.workers.set_topology_target(CommittedWorkerSetTarget {
            endpoint,
            group: "base".into(),
            generation: 1,
            card,
            admitted_ids: admitted_rx,
            excludes_images: false,
        });
        assert_eq!(capable_workers(&live.workers), 0);
        admitted.send_replace(vec![1]);
        assert_eq!(capable_workers(&live.workers), 1);
        admitted.send_replace(Vec::new());
        assert_eq!(capable_workers(&live.workers), 0);
        admitted.send_replace(vec![1]);
        drop(admitted);
        assert_eq!(capable_workers(&live.workers), 0);
        runtime.shutdown();
    }

    #[test]
    fn base_inference_uses_one_catalog_and_ignores_live_capability_churn() {
        let manager = ModelManager::new();
        let mut base = live_set("base", false);
        base.workers.completions_engine = None;
        let mut embedding = ModelDeploymentCard::default();
        embedding.model_type = ModelType::Embedding;
        manager.add_worker_set(
            "embedding",
            "embedding",
            WorkerSet::new("embedding".into(), "embedding".into(), embedding),
        );
        manager.add_worker_set("base", "base", base.workers);
        assert!(manager.register_alias("alias", "base"));
        let original = manager.catalog_snapshot();
        assert_eq!(
            original.aliases.get("alias").map(String::as_str),
            Some("base")
        );
        assert_eq!(
            infer_base_model(&original, has_chat_surface),
            Ok("base".into())
        );
        assert_eq!(
            infer_base_model(&original, WorkerSet::has_completions_engine),
            Err(RuntimeLoraError::BaseModelUnsupported("base".into()))
        );
        base.configs.send_replace(HashMap::new());
        base.instances.send_replace(Vec::new());
        assert_eq!(
            infer_base_model(&original, has_chat_surface),
            Ok("base".into())
        );

        let mut adapter = ModelDeploymentCard::default();
        adapter.model_type = ModelType::Chat;
        adapter.lora = Some(LoraInfo {
            name: "adapter".into(),
            max_gpu_lora_count: None,
        });
        manager.add_worker_set(
            "adapter",
            "adapter",
            WorkerSet::new("adapter".into(), "adapter".into(), adapter),
        );
        assert_eq!(
            infer_base_model(&manager.catalog_snapshot(), has_chat_surface),
            Ok("base".into())
        );
        let other = live_set("other", false);
        manager.add_worker_set("other", "other", other.workers);
        assert_eq!(
            infer_base_model(&manager.catalog_snapshot(), has_chat_surface),
            Err(RuntimeLoraError::BaseModelRequired)
        );
        assert_eq!(
            infer_base_model(&original, has_chat_surface),
            Ok("base".into())
        );
        manager.remove_worker_set("base", "base");
        assert_eq!(
            infer_base_model(&original, has_chat_surface),
            Ok("base".into())
        );
    }

    #[test]
    fn runtime_chat_capability_precheck_excludes_python_chat_sets() {
        let manager = ModelManager::new();
        let rust = live_set("rust", false);
        let mut python = live_set("python", true);
        python.workers.chat_engine_parses_output = true;
        manager.add_worker_set("base", "rust", rust.workers);
        manager.add_worker_set("base", "python", python.workers);
        let catalog = manager.catalog_snapshot();

        assert!(chat_selection(&catalog, "base", None).unwrap().is_some());
        assert!(
            chat_selection(&catalog, "base", Some(JSON_MULTIMODAL_CAPABILITY))
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn engine_selection_keeps_capability_and_input_metadata_on_the_selected_set() {
        let manager = ModelManager::new();
        let mut native = live_set("native", true);
        let mut standard = live_set("standard", false);
        let mut custom = live_set("custom", false);
        custom.workers.chat_engine_parses_output = true;
        assert!(!has_chat_surface(&custom.workers));
        let old = live_set("old", true);
        old.configs.send_replace(HashMap::new());
        native.workers.set_input_policy(ChatInputPolicy::Mistral);
        native.workers.set_excludes_images(true);
        standard.workers.set_input_policy(ChatInputPolicy::Standard);
        standard.workers.set_excludes_images(false);
        let native_engine = native.workers.chat_engine.clone().unwrap();
        let standard_engine = standard.workers.chat_engine.clone().unwrap();
        let completions: OpenAICompletionsStreamingEngine = engine();
        native.workers.completions_engine = Some(completions.clone());
        standard.workers.completions_engine = None;
        custom.workers.completions_engine = None;
        old.configs.send_replace(HashMap::new());
        for (name, workers) in [
            ("native", native.workers),
            ("standard", standard.workers),
            ("custom", custom.workers),
            ("old", old.workers),
        ] {
            manager.add_worker_set("base", name, workers);
        }
        assert!(manager.register_alias("alias", "base"));
        let catalog = manager.catalog_snapshot();
        assert!(Arc::ptr_eq(
            &completions_selection_for_capability(&catalog, "base", JSON_MULTIMODAL_CAPABILITY)
                .unwrap()
                .unwrap()
                .0,
            &completions
        ));
        assert!(
            completions_selection_for_capability(&catalog, "base", "unsupported-test-capability")
                .unwrap()
                .is_none()
        );
        assert!(
            chat_selection_for_capabilities(
                &catalog,
                "base",
                &[JSON_MULTIMODAL_CAPABILITY, "unsupported-test-capability"],
            )
            .unwrap()
            .is_none()
        );
        for _ in 0..32 {
            let (name, selected) = chat_selection(&catalog, "alias", None).unwrap().unwrap();
            assert_eq!(name, "base");
            if Arc::ptr_eq(&selected.engine, &native_engine) {
                assert_eq!(selected.input_policy, ChatInputPolicy::Mistral);
                assert!(selected.omit_images);
            } else {
                assert!(Arc::ptr_eq(&selected.engine, &standard_engine));
                assert_eq!(selected.input_policy, ChatInputPolicy::Standard);
                assert!(!selected.omit_images);
            }
            assert!(!selected.parsing_options.output_parsed_by_chat_processor);
            assert!(Arc::ptr_eq(
                &completions_selection(&catalog, "base").unwrap().0,
                &completions
            ));
            let (_, selected) = chat_selection(&catalog, "base", Some(JSON_MULTIMODAL_CAPABILITY))
                .unwrap()
                .unwrap();
            assert!(Arc::ptr_eq(&selected.engine, &native_engine));
            assert_eq!(selected.input_policy, ChatInputPolicy::Mistral);
            assert!(selected.omit_images);
        }
        native.configs.send_replace(HashMap::new());
        standard.configs.send_replace(HashMap::new());
        assert!(matches!(
            chat_selection(&catalog, "base", None),
            Err(ModelManagerError::ModelUnavailable(_))
        ));
        assert!(matches!(
            completions_selection(&catalog, "base"),
            Err(ModelManagerError::ModelUnavailable(_))
        ));
        assert!(matches!(
            chat_selection(&catalog, "base", Some(JSON_MULTIMODAL_CAPABILITY)),
            Err(ModelManagerError::ModelUnavailable(_))
        ));
        assert!(
            chat_selection(&catalog, "base", Some("unsupported-test-capability"))
                .unwrap()
                .is_none()
        );
        assert!(
            catalog.models["base"]
                .get_chat_engine_with_image_policy()
                .is_ok()
        );
    }
}
