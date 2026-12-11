// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! What a host implements or calls to run the kernel in-process, in one place: the core and
//! its constructor inputs, the capability structs a host fills, the hook traits it
//! implements, and the operation it runs. Everything here is re-exported from its owning
//! module; this list is the contract.

pub use crate::config::{CacheHitWeights, RouterPrefillLoadModel};
pub use crate::config::{RouterConfig, RouterConfigOverride, Validated};
pub use crate::kv_hints::{WorkerKvTransferKeysCache, WorkerKvTransferKeysExt};
pub use crate::local::LocalScheduler;
pub use crate::overlap::{OverlapAnalysis, OverlapScoresResponse, OverlapSignals};
pub use crate::overlap_summary::MooncakeOverlapSummary;
pub use crate::prefill_load::PrefillLoadEstimator;
pub use crate::protocols::{
    PotentialLoad, RouterEventSink, RoutingConstraints, WorkerConfigLike, WorkerSelectionResult,
};
pub use crate::queue::{ClassQueueStats, RuntimePolicyControl, classify_inputs, dispatch_head_of};
pub use crate::replication::{
    AffinityBindingEvent, HostReplicaChannels, HostReplicaSyncFactory, ReplicaIngressObserver,
    ReplicaSyncConfig, SchedulerLoadSink,
};
pub use crate::selection::SelectionError;
pub use crate::selection::core::{
    HostCache, HostHints, HostLoad, HostReplication, HostTelemetry, KvIndexSource, Selected,
    SelectionAdmission, SelectionCore, SelectionHost, SelectionOperation, SelectionOutcome,
    SelectionPartition, SelectionRun, SelectionScheduler, SessionBinding,
};
pub use crate::selection::ingress::{KvEventIngress, LocalIndexIngress};
pub use crate::selection::input::{
    NormalizedPrompt, PromptRequest, PromptView, TrackingHashInput, normalize_tokens_for_selection,
};
pub use crate::selection::membership::{CatalogReconciler, WorkerCatalogSource};
pub use crate::selection::pending::SelectionCacheConfig;
/// The service request and response DTOs a host or the composed router's HTTP server hands in
/// and gets back.
pub use crate::selection::types::{
    DEFAULT_MODEL_NAME, ModelLoadInspection, ModelLoadResponse, OutputBlockRequest,
    OverlapScoresRequest, PotentialLoadsRequest, ReadyResponse, ReservationRequest,
    ReservationResponse, SelectAndReserveRequest, SelectRequest, SelectResponse,
    SelectionInputTrigger, SelectionSessionContext, SelectionWorkerLoad, SharedCacheOverlapScore,
    WorkerLoadInspection, WorkerOverlapScore, WorkerPatchRequest, WorkerRequest,
};
pub use crate::selection::types::{SelectionWorkerConfig, WorkerCatalogRecord, WorkerLifecycle};
#[cfg(any(test, feature = "testing", feature = "bench"))]
pub use crate::selector::DefaultWorkerSelector;
/// The synchronous selection entry a host or a replay harness drives directly, and the
/// reference selector tests compare against.
pub use crate::selector::{
    WorkerCapacityExt, WorkerInfoExt, WorkerSelectionInput, WorkerSelector, worker_input_rows,
};
pub use crate::shared_cache::SharedKvCache;
pub use crate::tracking_hash::{KeyedTrackingHash, TrackingHashConfig, TrackingHashContext};
pub use crate::tracking_hash::{TrackingHashAlgorithm, TrackingHashScope};
pub use crate::types::{
    KvSchedulerError, ScheduleMode, ScheduleRequest, SchedulingContext, SchedulingRequest,
};
pub use crate::types::{RejectThresholdsProvider, WorkerSelectionPolicyFactory};
pub use dynamo_admission::RequestLifecycle;
pub use dynamo_kv_hints::{KvHintTransferWorkerMetadata, KvTransferEnforcement};
pub use dynamo_kv_indexer::IndexRegistry;
pub use dynamo_kv_indexer::IndexerPolicy;

// What the frontend host (lib/frontend/llm) names beyond the lists above.
pub use crate::filter::{RoutingEligibility, WorkerEligibilityError};
pub use crate::overlap::{CacheHitEstimates, cache_hit_estimates_from_tiered_matches};
pub use crate::prefill_load::effective_prefill_tokens;
pub use crate::queue::{BookingHandle, SchedulerBookingCleanup};
pub use crate::types::WorkerIdSet;
pub use crate::types::{
    AdvisoryWorkerLoad, NonMaxOverlapSelectionObserver, OverloadedRankProvider, OverloadedRankSet,
    OverloadedRankSnapshot, OverloadedWorkerProvider, RequestEligibilityRefresh,
    WorkerAvailabilityProvider,
};
