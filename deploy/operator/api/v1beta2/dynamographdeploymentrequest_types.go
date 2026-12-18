/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package v1beta2

import (
	corev1 "k8s.io/api/core/v1"
	apiextensionsv1 "k8s.io/apiextensions-apiserver/pkg/apis/apiextensions/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
)

// ModelSpec identifies the model whose deployment configurations are evaluated.
type ModelSpec struct {
	// Name identifies the model in the syntax accepted by the selected backend.
	// +kubebuilder:validation:MinLength=1
	// +required
	Name string `json:"name"`
}

// Backend identifies an inference backend searched by AISimulate and used by generated candidates.
// +kubebuilder:validation:Enum=vllm;sglang;trtllm
type Backend string

const (
	BackendVLLM   Backend = "vllm"
	BackendSGLang Backend = "sglang"
	BackendTRTLLM Backend = "trtllm"
)

// GPUHardwareSpec describes accelerator identity and the maximum allocation per candidate.
type GPUHardwareSpec struct {
	// SKU identifies the accelerator using the AISimulate hardware catalog name.
	// Known values in the bundled AISimulate release are `a100_pcie`, `a100_sxm`,
	// `a30`, `b200_sxm`, `b300_sxm`, `b60`, `gb200`, `gb300`, `h100_pcie`,
	// `h100_sxm`, `h200_sxm`, `l4`, `l40s`, and `rtx_pro_6000_server`.
	// The field remains open so an external AISimulate systems catalog can add identifiers.
	// Admission passes an unknown identifier through unchanged and warns when `budget` and the
	// parent `numGpusPerNode` are also explicit. Without both, it rejects the identifier because
	// cluster discovery cannot associate capacity or topology with it. When omitted from a
	// nonempty hardware object, admission discovers the accelerator.
	// +optional
	// +kubebuilder:validation:MinLength=1
	SKU *string `json:"sku,omitempty"`

	// Budget is the maximum total number of GPUs one candidate may use.
	// When omitted for a known SKU, admission derives the available GPU budget from the cluster.
	// An SKU unknown to the bundled AISimulate catalog requires an explicit `budget` and an
	// explicit `numGpusPerNode` in the parent hardware object.
	// +optional
	// +kubebuilder:validation:Minimum=1
	Budget *int32 `json:"budget,omitempty"`
}

// HardwareSpec bounds the accelerator configurations evaluated by the search. An exactly empty
// object opts out of operator cluster discovery and typed hardware defaults.
type HardwareSpec struct {
	// GPU describes accelerator identity and the maximum allocation per candidate.
	// In a nonempty hardware object, admission resolves an omitted SKU or budget from the cluster.
	// +optional
	GPU *GPUHardwareSpec `json:"gpu,omitempty"`

	// NumGPUsPerNode is the number of GPUs available to one candidate on each node. It lowers
	// to AISimulate's num_gpus_per_node input.
	// An explicit value is authoritative. In a nonempty hardware object, admission discovers
	// an omitted value from the selected cluster node shape. The Run controller never discovers
	// this value. An exactly empty hardware object opts out of all operator hardware discovery
	// and typed hardware defaults, leaving AISimulate input and defaults authoritative.
	// +optional
	// +kubebuilder:validation:Minimum=1
	NumGPUsPerNode *int32 `json:"numGpusPerNode,omitempty"`

	// Interconnect describes the links between candidate workers. Like gpu, it makes the
	// hardware object nonempty, so admission still discovers omitted GPU fields.
	// +optional
	Interconnect *InterconnectSpec `json:"interconnect,omitempty"`
}

// InterconnectSpec describes the links that move data between candidate workers.
type InterconnectSpec struct {
	// KVTransferBandwidthGBps is the sustained bandwidth, in decimal gigabytes per second, that
	// one GPU has for moving KV cache from a prefill worker to a decode worker. It is a per-GPU
	// value, not the aggregate of a node or of a parallel group. It lowers to AISimulate's
	// engine.kv_transfer.bandwidth_gb_per_second; AISimulate's KV-transfer documentation
	// (https://github.com/ai-dynamo/aisimulate/blob/main/docs/replay/engine/kv-transfer.md)
	// describes how candidates use it, including link sharing. When omitted, no bandwidth is
	// lowered and AISimulate's default applies, which models the transfer as instantaneous.
	// +optional
	// +kubebuilder:validation:ExclusiveMinimum=true
	// +kubebuilder:validation:Minimum=0
	KVTransferBandwidthGBps *float64 `json:"kvTransferBandwidthGBps,omitempty"`
}

// KVCapacityFractionRange defines the searched fraction of a candidate's KV capacity.
// +kubebuilder:validation:XValidation:rule="self.min < self.max",message="min must be less than max"
type KVCapacityFractionRange struct {
	// Min is the lower end of the searched fraction range.
	// +kubebuilder:validation:ExclusiveMinimum=true
	// +kubebuilder:validation:Minimum=0
	// +kubebuilder:validation:Maximum=1
	// +required
	Min float64 `json:"min"`

	// Max is the upper end of the searched fraction range.
	// +kubebuilder:validation:ExclusiveMinimum=true
	// +kubebuilder:validation:Minimum=0
	// +kubebuilder:validation:Maximum=1
	// +required
	Max float64 `json:"max"`
}

// KVCapacityFractionSpec selects either one fixed fraction or a searched range.
// +kubebuilder:validation:XValidation:rule="(has(self.value) ? 1 : 0) + (has(self.range) ? 1 : 0) == 1",message="exactly one of value or range must be specified"
type KVCapacityFractionSpec struct {
	// Value uses a fixed fraction of the candidate's KV capacity. A value of 1
	// uses its full estimated capacity.
	// +optional
	// +kubebuilder:validation:ExclusiveMinimum=true
	// +kubebuilder:validation:Minimum=0
	// +kubebuilder:validation:Maximum=1
	Value *float64 `json:"value,omitempty"`

	// Range searches fractions between min and max.
	// +optional
	Range *KVCapacityFractionRange `json:"range,omitempty"`
}

// StaticLoadSpec selects exactly one synthetic load model by field presence.
// +kubebuilder:validation:XValidation:rule="(has(self.requestsPerSecond) ? 1 : 0) + (has(self.concurrency) ? 1 : 0) + (has(self.kvCapacityFraction) ? 1 : 0) == 1",message="exactly one of requestsPerSecond, concurrency, or kvCapacityFraction must be specified"
type StaticLoadSpec struct {
	// RequestsPerSecond is a fixed open-loop arrival rate.
	// +optional
	// +kubebuilder:validation:ExclusiveMinimum=true
	// +kubebuilder:validation:Minimum=0
	RequestsPerSecond *float64 `json:"requestsPerSecond,omitempty"`

	// Concurrency is a fixed closed-loop in-flight request cap.
	// +optional
	// +kubebuilder:validation:Minimum=1
	Concurrency *int32 `json:"concurrency,omitempty"`

	// KVCapacityFraction derives concurrency from each candidate's estimated KV capacity.
	// +optional
	KVCapacityFraction *KVCapacityFractionSpec `json:"kvCapacityFraction,omitempty"`
}

// StaticWorkloadSpec defines AISimulate synthetic traffic. Admission completes a nonempty
// object with the omitted static defaults; an explicit empty object opts out of them.
type StaticWorkloadSpec struct {
	// InputTokens is the synthetic request input length in tokens.
	// +optional
	// +kubebuilder:validation:Minimum=1
	InputTokens *int32 `json:"inputTokens,omitempty"`

	// OutputTokens is the synthetic request output length in tokens.
	// +optional
	// +kubebuilder:validation:Minimum=1
	OutputTokens *int32 `json:"outputTokens,omitempty"`

	// Load selects the synthetic load model. When omitted from a nonempty static
	// workload, admission defaults it to concurrency 10.
	// +optional
	Load *StaticLoadSpec `json:"load,omitempty"`
}

// TraceFormat identifies the decoder of a recorded request trace. Lowering translates it to
// AISimulate's native traffic.source.format.
// +kubebuilder:validation:Enum=Dynamo
type TraceFormat string

const (
	// TraceFormatDynamo is the Dynamo request trace (dynamo.request.trace.v1) that the frontend
	// records, as JSON Lines or gzip-compressed JSON Lines. It lowers to AISimulate's dynamo format.
	TraceFormatDynamo TraceFormat = "Dynamo"
)

// TracePVCSource names one trace file on a PersistentVolumeClaim in the Request namespace.
type TracePVCSource struct {
	// ClaimName is the PersistentVolumeClaim, in the Request namespace, that holds the trace.
	// The Run Job mounts only the trace file from it, read-only, and only into the AISimulate
	// container. Each Run protects the claim with the finalizer `nvidia.com/dgdr-run-<run-uid>`
	// until the Run completes or, for a Run deleted before it completes, until no Job of the Run
	// is left. Garbage collection deletes the Job of a deleted Run before the Job's pod, so the
	// finalizer of a deleted Run can be released while that pod still stops; Kubernetes
	// PersistentVolumeClaim protection keeps the claim until no pod uses it. Deleting the claim
	// cancels the Runs that read it.
	// +required
	// +kubebuilder:validation:MinLength=1
	// +kubebuilder:validation:MaxLength=253
	// +kubebuilder:validation:Pattern=`^[a-z0-9]([-a-z0-9]*[a-z0-9])?(\.[a-z0-9]([-a-z0-9]*[a-z0-9])?)*$`
	ClaimName string `json:"claimName"`

	// SubPath names one trace file relative to the root of the claim; the Run Job mounts it as
	// the subPath of the claim volume. It is neither a directory nor a glob. It must not start or
	// end with '/' and must not contain empty, '.' or '..' segments or a NUL character, which no
	// file name can hold. The file must be complete before the Request is created and must never
	// be rewritten: every Run of the Request reads it when its Job starts.
	// +required
	// +kubebuilder:validation:MinLength=1
	// +kubebuilder:validation:MaxLength=1024
	// +kubebuilder:validation:XValidation:rule="!self.startsWith('/') && !self.endsWith('/') && !self.contains('//') && !self.matches('(^|/)[.][.]?(/|$)')",message="subPath must be relative to the claim root without empty, '.' or '..' segments"
	// +kubebuilder:validation:XValidation:rule="!self.contains('\\u0000')",message="subPath must not contain a NUL character"
	SubPath string `json:"subPath"`
}

// TraceSourceSpec identifies exactly one trace artifact. A PersistentVolumeClaim is the only
// source in this release.
// +kubebuilder:validation:XValidation:rule="has(self.persistentVolumeClaim)",message="persistentVolumeClaim is required"
type TraceSourceSpec struct {
	// PersistentVolumeClaim reads the trace from a PersistentVolumeClaim in the Request
	// namespace.
	// +optional
	PersistentVolumeClaim *TracePVCSource `json:"persistentVolumeClaim,omitempty"`
}

// TraceReplaySpec configures how AISimulate replays a decoded trace.
type TraceReplaySpec struct {
	// ArrivalSpeedupRatio multiplies the recorded request-arrival rate. 1.0 preserves it.
	// When omitted, the recorded arrival times are replayed unchanged.
	// +optional
	// +kubebuilder:validation:ExclusiveMinimum=true
	// +kubebuilder:validation:Minimum=0
	ArrivalSpeedupRatio *float64 `json:"arrivalSpeedupRatio,omitempty"`
}

// TraceWorkloadSpec replays a recorded request trace open loop at its recorded arrival times.
type TraceWorkloadSpec struct {
	// Format identifies the trace decoder. Defaults to Dynamo.
	// +optional
	// +kubebuilder:default=Dynamo
	Format TraceFormat `json:"format,omitempty"`

	// Source identifies the trace artifact.
	// +required
	Source TraceSourceSpec `json:"source"`

	// Replay configures how the decoded trace is replayed.
	// +optional
	Replay *TraceReplaySpec `json:"replay,omitempty"`
}

// WorkloadSpec defines the traffic model used for every candidate evaluation. static and
// trace are mutually exclusive.
// +kubebuilder:validation:XValidation:rule="!(has(self.static) && has(self.trace))",message="static and trace are mutually exclusive"
type WorkloadSpec struct {
	// Static defines AISimulate synthetic traffic. When omitted without a trace, admission
	// supplies the complete static default. An explicit empty object opts out; any nonempty
	// object is completed with omitted inputTokens, outputTokens and load defaults.
	// +optional
	Static *StaticWorkloadSpec `json:"static,omitempty"`

	// Trace replays a recorded request trace from a PersistentVolumeClaim in the Request
	// namespace. Admission supplies no static default when it is set. The Run Job mounts only the
	// trace file, read-only through a subPath of the claim, at /var/run/aisimulate/trace/trace.jsonl,
	// or trace.jsonl.gz when subPath ends in .gz. The trace lowers to the default traffic.source
	// and traffic.load, which spec.aisim.inputOverrides can replace or delete.
	// +optional
	Trace *TraceWorkloadSpec `json:"trace,omitempty"`
}

// ObjectiveMode selects the optimization mode.
// +kubebuilder:validation:Enum=Optimize;Pareto
type ObjectiveMode string

const (
	ObjectiveModeOptimize ObjectiveMode = "Optimize"
	// ObjectiveModePareto searches for a Pareto front across multiple objectives.
	ObjectiveModePareto ObjectiveMode = "Pareto"
)

// ObjectiveMetric is a metric optimized by AISimulate.
// +kubebuilder:validation:Enum=Throughput;ThroughputPerGPU;ThroughputPerUser;TTFT;E2ELatency;Goodput;GoodputPerGPU
type ObjectiveMetric string

// ObjectiveSLASpec defines per-request latency bounds used to calculate goodput.
// An empty object disables SLA filtering.
// +kubebuilder:validation:XValidation:rule="!has(self.e2eMs) || (!has(self.ttftMs) && !has(self.itlMs))",message="e2eMs cannot be combined with ttftMs or itlMs"
type ObjectiveSLASpec struct {
	// TTFTMs is the Time To First Token bound in milliseconds.
	// +optional
	// +kubebuilder:validation:ExclusiveMinimum=true
	// +kubebuilder:validation:Minimum=0
	TTFTMs *float64 `json:"ttftMs,omitempty"`

	// ITLMs is the Inter-Token Latency bound in milliseconds.
	// +optional
	// +kubebuilder:validation:ExclusiveMinimum=true
	// +kubebuilder:validation:Minimum=0
	ITLMs *float64 `json:"itlMs,omitempty"`

	// E2EMs is an alternative end-to-end bound in milliseconds.
	// +optional
	// +kubebuilder:validation:ExclusiveMinimum=true
	// +kubebuilder:validation:Minimum=0
	E2EMs *float64 `json:"e2eMs,omitempty"`
}

// ObjectiveSpec defines the optimization objective. Use mode Optimize with a single metric
// for scalar optimization, or mode Pareto with two metrics for multi-objective search.
// +kubebuilder:validation:XValidation:rule="!(has(self.metric) && self.metric in ['Goodput', 'GoodputPerGPU']) || (has(self.sla) && (has(self.sla.ttftMs) || has(self.sla.itlMs) || has(self.sla.e2eMs)))",message="Goodput and GoodputPerGPU require at least one SLA bound"
// +kubebuilder:validation:XValidation:rule="!has(self.mode) || self.mode != 'Pareto' || !has(self.metric)",message="Pareto mode uses metrics, not metric"
// +kubebuilder:validation:XValidation:rule="!has(self.mode) || self.mode != 'Optimize' || !has(self.metrics)",message="Optimize mode uses metric, not metrics"
type ObjectiveSpec struct {
	// Mode selects the optimization mode: Optimize for a single scalar target,
	// Pareto for a multi-objective search across two metrics.
	// +optional
	Mode ObjectiveMode `json:"mode,omitempty"`

	// Metric is the scalar target when mode is Optimize.
	// When omitted in Optimize mode, admission defaults it to ThroughputPerGPU.
	// +optional
	Metric *ObjectiveMetric `json:"metric,omitempty"`

	// Metrics selects the two objectives for a Pareto search. Ignored when mode is not Pareto.
	// When omitted in Pareto mode, AISimulate uses its default objectives
	// [ThroughputPerGPU, ThroughputPerUser]. When set, the pair must be exactly
	// [ThroughputPerGPU, ThroughputPerUser]; other pairs are unsupported.
	// +optional
	// +kubebuilder:validation:MinItems=2
	// +kubebuilder:validation:MaxItems=2
	// +listType=set
	Metrics []ObjectiveMetric `json:"metrics,omitempty"`

	// SLA defines per-request latency bounds used to calculate goodput. Admission defaults an
	// omitted SLA to TTFT 2000 ms and ITL 30 ms. An explicit empty object opts out of those
	// defaults. spec.aisim.inputOverrides.evaluation.sla overrides the bounds it names.
	// +optional
	SLA *ObjectiveSLASpec `json:"sla,omitempty"`
}

// AISimSpec supplies public recommendation input to the AISimulate version in the operator's configured
// planner image.
type AISimSpec struct {
	// InputOverrides is an RFC 7386 JSON Merge Patch over the input lowered from
	// the typed fields. It uses the upstream AISimulate JSON contract, including
	// snake_case names. Values here take precedence, and null deletes a lowered
	// field. The exact `{"$null":true}` alias is valid only as an object-field value
	// outside arrays; all other uses of $null are rejected on every write.
	// Use the alias with client-side kubectl apply, which removes native nulls;
	// kubectl create and server-side apply preserve them. A null document supplies
	// no overrides. The dgdr_run member must remain an object, and its operator-owned
	// transport, identity, and runtime fields name, max_candidates, snapshot_dir,
	// runtime_image, runtime_version_override, derive_runtime_images,
	// num_gpus_per_node, and namespace are operator-owned. Request and Run admission
	// rejects them, and the Run controller enforces its values while lowering the
	// immutable snapshot. A typed spec.workload.trace is an underlay like the other
	// typed fields: it supplies the default traffic.source (type trace, format
	// dynamo and the mounted trace file in paths) and the recorded-arrival
	// traffic.load. Overrides can replace those values, including
	// traffic.source.type, format, and paths, and null deletes the named field or
	// parent object; the Run controller does not restore it. The typed
	// PersistentVolumeClaim source alone decides the Run Job's trace mount and its
	// claim dependency, so overriding a native path adds no volume mount.
	// The operator runs the AISimulate version from its configured planner image;
	// Requests and Runs cannot select a different image or version.
	// Request and Run creation validate the merged input against the bundled AISimulate input
	// schema. Request spec changes require the same validation; Run specs are immutable.
	// Unchanged specs remain metadata-updatable after a bundled schema change.
	// +optional
	// +kubebuilder:pruning:PreserveUnknownFields
	// +kubebuilder:validation:Type=object
	InputOverrides *runtime.RawExtension `json:"inputOverrides,omitempty"`

	// HuggingFaceToken names a Secret key, in the Request namespace, that holds a Hugging Face
	// token. The Run Job exposes it to the AISimulate container only, as HF_TOKEN. AISimulate sends
	// it when it downloads the operation data and the model configuration from Hugging Face, which
	// raises the Hub rate limits and allows gated models. The Secret and key must exist: until they
	// do, the AISimulate container does not start, and the Run stays in phase Running with
	// condition reason ContainerWaiting and CreateContainerConfigError in its message. It is not
	// part of the AISimulate input.
	// +optional
	HuggingFaceToken *SecretKeyReference `json:"huggingFaceToken,omitempty"`

	// DataCache names a persistent AISimulate data cache. When omitted, every Run downloads the
	// operation data into the container's own file system. It is not part of the AISimulate input.
	// +optional
	DataCache *AISimDataCacheSpec `json:"dataCache,omitempty"`
}

// SecretKeyReference names one key of a Secret in the Request namespace.
type SecretKeyReference struct {
	// Name is the Secret name.
	// +required
	// +kubebuilder:validation:MinLength=1
	// +kubebuilder:validation:MaxLength=253
	// +kubebuilder:validation:Pattern=`^[a-z0-9]([-a-z0-9]*[a-z0-9])?(\.[a-z0-9]([-a-z0-9]*[a-z0-9])?)*$`
	Name string `json:"name"`

	// Key is the key within the Secret. It must not be "." or start with "..".
	// +required
	// +kubebuilder:validation:MinLength=1
	// +kubebuilder:validation:MaxLength=253
	// +kubebuilder:validation:Pattern=`^[-._a-zA-Z0-9]+$`
	// +kubebuilder:validation:XValidation:rule="self != '.' && !self.startsWith('..')",message="key must not be '.' or start with '..'"
	Key string `json:"key"`
}

// AISimDataCacheSpec names where the AISimulate data cache lives.
type AISimDataCacheSpec struct {
	// PersistentVolumeClaim holds the cache.
	// +required
	PersistentVolumeClaim AISimDataCachePVCSource `json:"persistentVolumeClaim"`
}

// AISimDataCachePVCSource names a PersistentVolumeClaim, in the Request namespace, that holds the
// AISimulate data cache. The Run Job mounts the whole claim into the AISimulate container only, at
// /var/cache/aisim, and sets AISIM_DATA_CACHE to that path. The container runs as UID 1000 and the
// pod sets no fsGroup, so UID 1000 must be able to read the claim, and to write it unless ReadOnly
// is set. When the claim does not exist or cannot be mounted, the Run's pod stays Pending and the
// Run does not finish; the pod's events say why.
type AISimDataCachePVCSource struct {
	// ClaimName is the PersistentVolumeClaim that holds the cache.
	// +required
	// +kubebuilder:validation:MinLength=1
	// +kubebuilder:validation:MaxLength=253
	// +kubebuilder:validation:Pattern=`^[a-z0-9]([-a-z0-9]*[a-z0-9])?(\.[a-z0-9]([-a-z0-9]*[a-z0-9])?)*$`
	ClaimName string `json:"claimName"`

	// ReadOnly mounts the claim read-only and sets AISIM_DATA_OFFLINE=1, so AISimulate downloads no
	// operation data and fails when the cache lacks operation data it needs. A model whose
	// configuration is not bundled with AISimulate still needs Hugging Face Hub access to fetch
	// that configuration. The claim must already hold the operation data that the operator's
	// configured planner image composes; seed it with that same image. When false, the default,
	// AISimulate reads what the cache holds, downloads only what it lacks, and writes the result
	// back for later Runs.
	// +optional
	ReadOnly bool `json:"readOnly,omitempty"`
}

// RecommendationSpec controls bounded projection into DGDC resources.
type RecommendationSpec struct {
	// MaxCandidates is the maximum number of DGDCs owned by one run. Scalar
	// candidates are ordered best first.
	// This field does not limit internal trials.
	// +optional
	// +kubebuilder:validation:Minimum=1
	// +kubebuilder:validation:Maximum=100
	MaxCandidates int32 `json:"maxCandidates,omitempty"`
}

// RerunSpec records explicit intent to create another Run without changing search inputs.
type RerunSpec struct {
	// Reason records why the user requested another Run. Changing this value creates a new
	// Request generation and the value is frozen into that generation's immutable Run.
	// +required
	// +kubebuilder:validation:MinLength=1
	Reason string `json:"reason"`
}

// OverridesSpec patches the generated deployment independently for every selected Candidate.
type OverridesSpec struct {
	// DGD is one partial nvidia.com/v1beta1 DynamoGraphDeployment applied by the publisher
	// using the DGD schema's Server-Side Apply merge rules. Other API versions are not supported.
	// Components must already exist; named containers may be added. Atomic lists, including
	// container command and args, replace the generated lists. The supported customization
	// $patch: {args: append} on a container appends to its explicit generated args list;
	// both the container and its args must already exist. No other $patch operation is supported.
	// Application is atomic: a merge failure retains the unchanged generated deployment
	// with Valid=False. A successful merge is checked by strict server-side dry-run;
	// the dry-run response and its defaults are discarded. The Candidate retains the
	// unpruned payload from before the check. Invalid Candidates count toward maxCandidates.
	// Overrides may change any deployment configuration. Evaluation metrics are not
	// recomputed and continue to describe the original AISimulate configuration.
	// DGD labels and annotations become Candidate labels and annotations. A failed merge
	// retains only the original generated metadata; a successful merge followed by failed
	// dry-run validation retains the merged metadata on the invalid Candidate. Other metadata
	// and publisher-owned keys cannot be overridden; such attempts fail atomically.
	// The complete Candidate metadata must satisfy Kubernetes limits, including generated
	// and reserved annotations. An override that exceeds those limits fails atomically.
	// +optional
	// +kubebuilder:pruning:PreserveUnknownFields
	// +kubebuilder:validation:EmbeddedResource
	DGD *runtime.RawExtension `json:"dgd,omitempty"`
}

// NativeSearchInput defines the v1beta2 search input shared by Requests and
// immutable Runs.
type NativeSearchInput struct {
	// Model identifies the model whose deployment configurations are evaluated.
	// +optional
	Model *ModelSpec `json:"model,omitempty"`

	// Backends lists one or more inference backends searched by AISimulate and used by generated candidates.
	// +optional
	// +kubebuilder:validation:MinItems=1
	// +listType=set
	Backends []Backend `json:"backends,omitempty"`

	// Hardware bounds the accelerator configurations evaluated by the search.
	// When omitted, admission discovers SKU, budget and node width. An exactly empty object opts
	// out of operator hardware discovery and typed defaults. Admission completes every nonempty
	// object with any missing hardware values; explicit values remain authoritative.
	// +optional
	Hardware *HardwareSpec `json:"hardware,omitempty"`

	// Workload defines the traffic model used for every candidate evaluation: synthetic static
	// traffic or a recorded trace.
	// When omitted, admission supplies 1024 input tokens, 128 output tokens and concurrency 10;
	// an explicit empty workload receives the same shape. workload.static: {} opts out of all
	// traffic defaults. Any other static object is completed with its missing defaults, and a
	// trace workload receives no static default.
	// spec.aisim.inputOverrides is applied as an RFC 7386 JSON Merge Patch and wins over
	// every lowered traffic field it names, including the fields a trace lowers.
	// The default evaluates a fixed concurrency, so it does not create a KV-capacity-fraction
	// search. Lowering independently defaults optimizer.max_trials to 320.
	// +optional
	Workload *WorkloadSpec `json:"workload,omitempty"`

	// Objective defines scalar optimization. When omitted,
	// admission supplies the object. Its mode defaults to Optimize, its scalar metric defaults
	// to ThroughputPerGPU, and its absent SLA defaults to TTFT 2000 ms and ITL 30 ms.
	// +optional
	Objective *ObjectiveSpec `json:"objective,omitempty"`

	// AISim supplies public recommendation input to the operator's AISimulate execution bundle.
	// +optional
	AISim *AISimSpec `json:"aisim,omitempty"`

	// Recommendation controls bounded projection into DGDC resources.
	// +optional
	Recommendation *RecommendationSpec `json:"recommendation,omitempty"`

	// Rerun intentionally creates a new Request generation when the search inputs otherwise
	// remain unchanged. It starts the normal cancel-and-replace lifecycle; it does not retry
	// the same immutable Run.
	// +optional
	Rerun *RerunSpec `json:"rerun,omitempty"`

	// Overrides customizes the generated DGD without changing AISimulate execution.
	// +optional
	Overrides *OverridesSpec `json:"overrides,omitempty"`
}

// DynamoGraphDeploymentRequestNativeSpec contains the native v1beta2 request fields.
type DynamoGraphDeploymentRequestNativeSpec struct {
	NativeSearchInput `json:",inline"`
}

// DynamoGraphDeploymentRequestSpec defines persistent desired search intent.
// Native v1beta2 fields and the V1Beta1 conversion envelope are mutually exclusive.
// +kubebuilder:validation:XValidation:rule="has(self.v1beta1) != has(self.model)",message="exactly one of native v1beta2 fields or v1beta1 must be specified"
// +kubebuilder:validation:XValidation:rule="!has(self.v1beta1) || !(has(self.backends) || has(self.hardware) || has(self.workload) || has(self.objective) || has(self.aisim) || has(self.recommendation) || has(self.rerun) || has(self.overrides))",message="v1beta1 is mutually exclusive with native v1beta2 fields"
// +kubebuilder:validation:XValidation:rule="has(self.v1beta1) == has(oldSelf.v1beta1) && (!has(self.v1beta1) || self.v1beta1 == oldSelf.v1beta1)",message="the conversion carrier is immutable"
type DynamoGraphDeploymentRequestSpec struct {
	DynamoGraphDeploymentRequestNativeSpec `json:",inline"`

	// V1Beta1 losslessly preserves a native v1beta1 spec while this object is
	// represented through v1beta2. It is mutually exclusive with native fields.
	// This field is a read-only conversion view; modify the request through the
	// native v1beta1 API.
	// +optional
	// +kubebuilder:pruning:PreserveUnknownFields
	// +kubebuilder:validation:Type=object
	V1Beta1 *apiextensionsv1.JSON `json:"v1beta1,omitempty"`
}

// DynamoGraphDeploymentRequestNativeStatus contains the native v1beta2 status fields.
type DynamoGraphDeploymentRequestNativeStatus struct {
	// ObservedGeneration is the most recent DGDR generation accepted by the controller.
	// +optional
	ObservedGeneration int64 `json:"observedGeneration,omitempty"`

	// ActiveRunRef identifies the reserved or active Run. During a spec change it continues to
	// identify the superseded Run until foreground deletion completes, before a replacement is reserved.
	// +optional
	ActiveRunRef *corev1.LocalObjectReference `json:"activeRunRef,omitempty"`

	// RecentRunRefs identifies retained terminal runs in newest-first order.
	// +optional
	RecentRunRefs []corev1.LocalObjectReference `json:"recentRunRefs,omitempty"`

	// Conditions reports reconciliation of the persistent request, not run execution outcomes.
	// +optional
	// +listType=map
	// +listMapKey=type
	Conditions []metav1.Condition `json:"conditions,omitempty"`
}

// DynamoGraphDeploymentRequestStatus represents reconciliation of persistent search intent.
// +kubebuilder:validation:XValidation:rule="!has(self.v1beta1) || !(has(self.observedGeneration) || has(self.activeRunRef) || has(self.recentRunRefs) || has(self.conditions))",message="v1beta1 is mutually exclusive with native v1beta2 status fields"
type DynamoGraphDeploymentRequestStatus struct {
	DynamoGraphDeploymentRequestNativeStatus `json:",inline"`

	// V1Beta1 losslessly preserves a native v1beta1 status while this object is
	// represented through v1beta2.
	// +optional
	// +kubebuilder:pruning:PreserveUnknownFields
	// +kubebuilder:validation:Type=object
	V1Beta1 *apiextensionsv1.JSON `json:"v1beta1,omitempty"`
}

// +kubebuilder:object:root=true
// +kubebuilder:subresource:status
// +kubebuilder:resource:shortName=dgdr
// +kubebuilder:printcolumn:name="Model",type=string,JSONPath=`.spec.model.name`
// +kubebuilder:printcolumn:name="Active Run",type=string,JSONPath=`.status.activeRunRef.name`
// +kubebuilder:printcolumn:name="Accepted",type=string,JSONPath=`.status.conditions[?(@.type=="Accepted")].status`
// +kubebuilder:printcolumn:name="Age",type=date,JSONPath=`.metadata.creationTimestamp`
// +kubebuilder:validation:XValidation:rule="!has(self.status) || !(has(self.status.v1beta1) || has(self.status.observedGeneration) || has(self.status.activeRunRef) || has(self.status.recentRunRefs) || has(self.status.conditions)) || has(self.spec.v1beta1) == has(self.status.v1beta1)",message="nonempty status must use the representation selected by spec"

// DynamoGraphDeploymentRequest is the Schema for simulation-backed deployment searches.
// Available without a feature gate. This API is not feature complete.
type DynamoGraphDeploymentRequest struct {
	metav1.TypeMeta `json:",inline"`
	// +optional
	metav1.ObjectMeta `json:"metadata,omitempty"`

	// +required
	Spec DynamoGraphDeploymentRequestSpec `json:"spec"`

	// +optional
	Status DynamoGraphDeploymentRequestStatus `json:"status,omitempty"`
}

// +kubebuilder:object:root=true

// DynamoGraphDeploymentRequestList contains a list of DynamoGraphDeploymentRequest resources.
type DynamoGraphDeploymentRequestList struct {
	metav1.TypeMeta `json:",inline"`
	metav1.ListMeta `json:"metadata,omitempty"`
	Items           []DynamoGraphDeploymentRequest `json:"items"`
}
