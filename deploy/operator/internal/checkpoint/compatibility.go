/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package checkpoint

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"sort"

	nvidiacomv1beta1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/semanticenv"
	podcontract "github.com/ai-dynamo/snapshot/api/podcontract"
	corev1 "k8s.io/api/core/v1"
)

const (
	checkpointInterPodCompatibilityMessage = "Snapshot with gpuMemoryService.mode=InterPod is unsupported"
)

// ValidateCheckpointCompatibility returns unsupported checkpoint combinations
// in stable policy order.
func ValidateCheckpointCompatibility(experimental *nvidiacomv1beta1.ExperimentalSpec) []error {
	if experimental == nil ||
		experimental.Checkpoint == nil || !experimental.Checkpoint.Enabled {
		return nil
	}

	var violations []error
	if experimental.GPUMemoryService != nil &&
		experimental.GPUMemoryService.Mode == nvidiacomv1beta1.GMSModeInterPod {
		violations = append(violations, errors.New(checkpointInterPodCompatibilityMessage))
	}

	return violations
}

// Topology holds the resolved inputs to Snapshot admission. A checkpoint
// captures one engine process, even when several GPUs back that process.
type Topology struct {
	NodeCount     int32
	ComponentType nvidiacomv1beta1.ComponentType
	Backend       nvidiacomv1beta1.BackendType
}

// Validate returns independent topology violations for an enabled checkpoint.
// Keep admission separate from the stored-object checks so upgrades do not stop existing workloads.
func (t Topology) Validate() []error {
	var violations []error

	// Automatic capture renders only the leader of a multinode component.
	if t.NodeCount > 1 {
		violations = append(violations, errors.New("Dynamo Snapshot requires a single node. Omit multinode or disable checkpointing"))
	}

	// TensorRT-LLM exposes Snapshot only on the aggregated worker path.
	if t.Backend == nvidiacomv1beta1.BackendTypeTrtllm &&
		(t.ComponentType == nvidiacomv1beta1.ComponentTypePrefill || t.ComponentType == nvidiacomv1beta1.ComponentTypeDecode) {
		violations = append(violations, errors.New("TensorRT-LLM checkpointing requires an aggregated worker. Disable checkpointing for prefill and decode components"))
	}

	return violations
}

// snapshotRestoreEnvironmentNames must match KUBERNETES_REQUIRED_ENV_NAMES,
// KUBERNETES_OPTIONAL_ENV_NAMES, and RESTORE_RUNTIME_ENV_NAMES in
// components/src/dynamo/common/snapshot/constants.py, except HF_HUB_OFFLINE.
// That policy stays in the persisted v2 identity to preserve existing hashes.
// Semantic origins retain dependencies that also feed captured, non-restored values.
var snapshotRestoreEnvironmentNames = map[string]struct{}{
	"CONTAINER_NAME":                        {},
	"DYN_COMPONENT":                         {},
	"DYN_DISCOVERY_BACKEND":                 {},
	"DYN_EVENT_PLANE":                       {},
	"DYN_EVENT_PLANE_HOST":                  {},
	"DYN_GMS_USE_V1":                        {},
	"DYN_HEALTH_CHECK_ENABLED":              {},
	"DYN_KUBE_DISCOVERY_MODE":               {},
	"DYN_NAMESPACE":                         {},
	"DYN_NAMESPACE_WORKER_SUFFIX":           {},
	"DYN_PARENT_DGD_K8S_NAME":               {},
	"DYN_PARENT_DGD_K8S_NAMESPACE":          {},
	"DYN_REQUEST_PLANE":                     {},
	"DYN_SERVED_MODEL_NAME":                 {},
	"DYN_SYSTEM_HEALTH_PATH":                {},
	"DYN_SYSTEM_HOST":                       {},
	"DYN_SYSTEM_LIVE_PATH":                  {},
	"DYN_SYSTEM_PORT":                       {},
	"DYN_SYSTEM_STARTING_HEALTH_STATUS":     {},
	"DYN_SYSTEM_USE_ENDPOINT_HEALTH_STATUS": {},
	"DYN_TCP_LISTEN_BACKLOG":                {},
	"DYN_TCP_RESPONSE_STREAM_HOST":          {},
	"DYN_TCP_RESPONSE_STREAM_PORT":          {},
	"DYN_TCP_RPC_HOST":                      {},
	"DYN_TCP_RPC_PORT":                      {},
	"DYN_VLLM_GMS_SHADOW_MODE":              {},
	"ENGINE_ID":                             {},
	"ETCD_ENDPOINTS":                        {},
	"FAILOVER_LOCK_PATH":                    {},
	"MODEL_EXPRESS_URL":                     {},
	"NATS_SERVER":                           {},
	"POD_NAME":                              {},
	"POD_NAMESPACE":                         {},
	"POD_UID":                               {},
	"PROMETHEUS_ENDPOINT":                   {},
}

type snapshotCompatibilityContract struct {
	Version               string                     `json:"version"`
	BackendFramework      string                     `json:"backendFramework"`
	GMSMode               string                     `json:"gmsMode"`
	GMSDeviceClassName    string                     `json:"gmsDeviceClassName,omitempty"`
	CUDASharedMemory      string                     `json:"cudaSharedMemorySupport,omitempty"`
	TargetContainer       corev1.Container           `json:"targetContainer"`
	InitContainers        []corev1.Container         `json:"initContainers,omitempty"`
	Volumes               []corev1.Volume            `json:"volumes,omitempty"`
	HostNetwork           bool                       `json:"hostNetwork,omitempty"`
	HostPID               bool                       `json:"hostPID,omitempty"`
	HostIPC               bool                       `json:"hostIPC,omitempty"`
	ShareProcessNamespace *bool                      `json:"shareProcessNamespace,omitempty"`
	SecurityContext       *corev1.PodSecurityContext `json:"securityContext,omitempty"`
	RuntimeClassName      *string                    `json:"runtimeClassName,omitempty"`
	// NodeName records only an explicit pod-template pin. The scheduler-assigned
	// node is not present in a PodTemplateSpec and therefore is never hashed.
	NodeName       string                    `json:"nodeName,omitempty"`
	NodeSelector   map[string]string         `json:"nodeSelector,omitempty"`
	NodeAffinity   *corev1.NodeAffinity      `json:"nodeAffinity,omitempty"`
	SchedulerName  string                    `json:"schedulerName,omitempty"`
	ResourceClaims []corev1.PodResourceClaim `json:"resourceClaims,omitempty"`
}

// ComputeSnapshotCompatibilityHash returns the portable v2 compatibility
// identity for one captured process. It deliberately excludes rollout and
// graph-incarnation identity, along with restore-time environment that Dynamo
// refreshes in the destination Pod. orderedEnvironment is selected from the
// authoritative DGD origin; false preserves the historical v2 hash contract.
func ComputeSnapshotCompatibilityHash(
	podTemplate *corev1.PodTemplateSpec,
	targetContainerName string,
	backendFramework string,
	gmsMode string,
	gmsDeviceClassName string,
	orderedEnvironment bool,
) (string, error) {
	if podTemplate == nil {
		return "", fmt.Errorf("snapshot compatibility pod template is required")
	}
	if targetContainerName == "" {
		return "", fmt.Errorf("snapshot compatibility target container is required")
	}

	var target *corev1.Container
	for i := range podTemplate.Spec.Containers {
		if podTemplate.Spec.Containers[i].Name == targetContainerName {
			target = podTemplate.Spec.Containers[i].DeepCopy()
			break
		}
	}
	if target == nil {
		return "", fmt.Errorf("snapshot compatibility target container %q not found", targetContainerName)
	}

	// Semantic origins retain expansion-time inputs to captured, non-restored values.
	contract := snapshotCompatibilityContract{
		Version:               consts.SnapshotCompatibilityVersion,
		BackendFramework:      backendFramework,
		GMSMode:               gmsMode,
		GMSDeviceClassName:    gmsDeviceClassName,
		CUDASharedMemory:      podTemplate.Annotations[podcontract.CuInterposeAnnotation],
		TargetContainer:       canonicalSnapshotContainer(*target, false, orderedEnvironment),
		HostNetwork:           podTemplate.Spec.HostNetwork,
		HostPID:               podTemplate.Spec.HostPID,
		HostIPC:               podTemplate.Spec.HostIPC,
		ShareProcessNamespace: podTemplate.Spec.ShareProcessNamespace,
		SecurityContext:       podTemplate.Spec.SecurityContext,
		RuntimeClassName:      podTemplate.Spec.RuntimeClassName,
		NodeName:              podTemplate.Spec.NodeName,
		NodeSelector:          podTemplate.Spec.NodeSelector,
		SchedulerName:         podTemplate.Spec.SchedulerName,
		ResourceClaims:        podTemplate.Spec.ResourceClaims,
	}
	if podTemplate.Spec.Affinity != nil {
		contract.NodeAffinity = podTemplate.Spec.Affinity.NodeAffinity
	}
	contract.ResourceClaims = append([]corev1.PodResourceClaim(nil), contract.ResourceClaims...)
	sort.Slice(contract.ResourceClaims, func(i, j int) bool {
		return contract.ResourceClaims[i].Name < contract.ResourceClaims[j].Name
	})
	for _, container := range podTemplate.Spec.InitContainers {
		contract.InitContainers = append(contract.InitContainers, canonicalSnapshotContainer(container, true, orderedEnvironment))
	}
	contract.Volumes = snapshotCompatibilityVolumes(&podTemplate.Spec, target)
	sort.Slice(contract.Volumes, func(i, j int) bool { return contract.Volumes[i].Name < contract.Volumes[j].Name })

	data, err := json.Marshal(contract)
	if err != nil {
		return "", fmt.Errorf("marshal snapshot compatibility contract: %w", err)
	}
	hash := sha256.Sum256(data)
	return hex.EncodeToString(hash[:]), nil
}

func snapshotCompatibilityVolumes(podSpec *corev1.PodSpec, target *corev1.Container) []corev1.Volume {
	referenced := make(map[string]struct{})
	addContainerVolumes := func(container *corev1.Container) {
		for _, mount := range container.VolumeMounts {
			referenced[mount.Name] = struct{}{}
		}
		for _, device := range container.VolumeDevices {
			referenced[device.Name] = struct{}{}
		}
	}
	addContainerVolumes(target)
	for i := range podSpec.InitContainers {
		addContainerVolumes(&podSpec.InitContainers[i])
	}

	volumes := make([]corev1.Volume, 0, len(referenced))
	for _, volume := range podSpec.Volumes {
		if _, used := referenced[volume.Name]; used {
			volumes = append(volumes, *volume.DeepCopy())
		}
	}
	return volumes
}

func canonicalSnapshotContainer(container corev1.Container, keepName, orderedEnvironment bool) corev1.Container {
	container = *container.DeepCopy()
	if !keepName {
		container.Name = ""
	}

	container.Env = snapshotCompatibilityEnvironment(container, orderedEnvironment)
	sort.SliceStable(container.VolumeMounts, func(i, j int) bool {
		if container.VolumeMounts[i].MountPath != container.VolumeMounts[j].MountPath {
			return container.VolumeMounts[i].MountPath < container.VolumeMounts[j].MountPath
		}
		return container.VolumeMounts[i].Name < container.VolumeMounts[j].Name
	})
	sort.SliceStable(container.VolumeDevices, func(i, j int) bool {
		if container.VolumeDevices[i].DevicePath != container.VolumeDevices[j].DevicePath {
			return container.VolumeDevices[i].DevicePath < container.VolumeDevices[j].DevicePath
		}
		return container.VolumeDevices[i].Name < container.VolumeDevices[j].Name
	})
	sort.SliceStable(container.Resources.Claims, func(i, j int) bool {
		if container.Resources.Claims[i].Name != container.Resources.Claims[j].Name {
			return container.Resources.Claims[i].Name < container.Resources.Claims[j].Name
		}
		return container.Resources.Claims[i].Request < container.Resources.Claims[j].Request
	})

	// Health and termination policy affect Kubernetes lifecycle, not whether a
	// captured process image can resume in this container.
	container.Lifecycle = nil
	container.LivenessProbe = nil
	container.ReadinessProbe = nil
	container.StartupProbe = nil
	container.Ports = nil
	container.TerminationMessagePath = ""
	container.TerminationMessagePolicy = ""
	container.ResizePolicy = nil
	container.Stdin = false
	container.StdinOnce = false
	container.TTY = false
	return container
}

func snapshotCompatibilityEnvironment(container corev1.Container, ordered bool) []corev1.EnvVar {
	// Kubernetes expands declared argv against the final environment before capture.
	needed := make(map[string]bool)
	if ordered {
		for _, parts := range [][]string{container.Command, container.Args} {
			for _, value := range parts {
				for _, name := range semanticenv.References(value) {
					needed[name] = true
				}
			}
		}
	}

	// Resolve dependencies backwards so duplicates and self-references select the preceding binding.
	env := make([]corev1.EnvVar, 0, len(container.Env))
	for _, variable := range slices.Backward(container.Env) {
		_, restored := snapshotRestoreEnvironmentNames[variable.Name]
		keep := !restored || needed[variable.Name]
		delete(needed, variable.Name)
		if keep {
			env = append(env, variable)
			if ordered && variable.ValueFrom == nil {
				for _, name := range semanticenv.References(variable.Value) {
					needed[name] = true
				}
			}
		}
	}
	slices.Reverse(env)
	return env
}
