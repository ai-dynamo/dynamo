/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

package dynamo

import (
	"fmt"
	"path/filepath"
	"slices"
	"strconv"
	"strings"

	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	commonconsts "github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dra"
	gmsruntime "github.com/ai-dynamo/dynamo/deploy/operator/internal/gms"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/semanticenv"
	grovev1alpha1 "github.com/ai-dynamo/grove/operator/api/core/v1alpha1"
	corev1 "k8s.io/api/core/v1"
	resourcev1 "k8s.io/api/resource/v1"
	"k8s.io/apimachinery/pkg/util/intstr"
	"k8s.io/apimachinery/pkg/util/validation/field"
	"k8s.io/utils/ptr"
)

// ──────────────────────────────────────────────────────────────────────────────
// Inter-pod GMS failover (Mode: interPod)
//
// A dedicated GMS weight server pod is created per rank. Engine pods share GPU
// memory via DRA ResourceClaims and a hostPath volume for UDS sockets.
// ──────────────────────────────────────────────────────────────────────────────

const (
	gmsSharedVolumeName = "gms-shared"
	gmsHostPathBase     = "/run/gms"
	gmsSharedMountPath  = "/run/gms/shared"
	gmsFailoverLockFile = "failover.lock"
	gmsPermFixInitName  = "fix-gms-perms"

	// weightServerDirEnv carries the shared directory's path to a user-declared
	// weight server and to the engines it serves.
	weightServerDirEnv = "DYN_WEIGHT_SERVER_DIR"
)

// gmsWrapperScript generates a bash script that launches the GMS server
// (gpu_memory_service.cli.server), which auto-discovers DRA-allocated GPUs
// and exposes both "weights" and "kv_cache" UDS sockets per device. The
// wrapper cleans up stale sockets from a previous run, forwards SIGTERM/SIGINT
// to the process group, and propagates the GMS server's exit code so the
// container's exitCode in the Pod status reflects the actual failure mode
// (rather than always being 1).
func gmsWrapperScript() string {
	return fmt.Sprintf(
		`rm -f %s/gms_*.sock
rc=1
cleanup() { kill -- -$$ 2>/dev/null; exit "$rc"; }
trap cleanup SIGTERM SIGINT
python3 -m %s &
echo "Started GMS server pid=$!"
wait -n
rc=$?
echo "GMS server exited (code=$rc), shutting down"
cleanup`, gmsSharedMountPath, gmsruntime.ServerModule)
}

// gmsStartupProbeCommand returns the exec probe command that verifies the GMS
// server has opened both the weights and kv_cache UDS sockets for every
// allocated GPU (2 sockets per device).
func gmsStartupProbeCommand(gpuCount int) []string {
	return []string{
		"sh", "-c",
		fmt.Sprintf("test $(ls %s/gms_*.sock 2>/dev/null | wc -l) -ge %d", gmsSharedMountPath, 2*gpuCount),
	}
}

// applyGMSSharedResources attaches the resources common to both GMS weight
// server pods and engine pods: strips GPU limits (DRA handles allocation),
// adds the GPU toleration, mounts the rank-isolated hostPath shared volume,
// and prepends the permission-fix init container.
func applyGMSSharedResources(podSpec *corev1.PodSpec, c *corev1.Container, rank int32) {
	removeGPUFromLimits(c)
	addGPUToleration(podSpec)
	vol, mount := gmsSharedVolume(rank)
	podSpec.Volumes = append(podSpec.Volumes, vol)
	c.VolumeMounts = append(c.VolumeMounts, mount)
	podSpec.InitContainers = append(podSpec.InitContainers, gmsPermFixInitContainer(rank, c.Image))
}

// gmsWeightServerPodSpec builds a GMS weight server pod spec by cloning and
// modifying a base engine pod spec. The GMS pod runs a different command,
// has no liveness/readiness probes, and uses a startup probe that checks
// for the expected number of GMS UDS sockets.
//
// RestartPolicy is intentionally left unset here (i.e. inherits the base /
// Grove default, which is Always). A GMS server process holds only local
// state — GPU allocations (via DRA, which survive the container), hostPath
// UDS sockets (recreated by gmsWrapperScript on startup), and in-memory
// weight buffers (re-sharded on reconnection by the engine clients). So an
// in-place kubelet restart is a fast, correct recovery path.
//
// The paired engine pod mirrors this policy in the standalone inter-pod GMS
// layout (a restarted engine re-imports IPC handles from the still-running
// GMS server). In the inter-pod GMS failover layout, augmentEngineForGMS
// overrides the engine's RestartPolicy to Never so the cohort can only be
// recovered by the failover cascade controller; see
// failover_cascade_controller.go.
func gmsWeightServerPodSpec(basePodSpec *corev1.PodSpec, rank int32, gpuCount int, environment *podEnvironment) *corev1.PodSpec {
	podSpec := basePodSpec.DeepCopy()
	if len(podSpec.Containers) == 0 {
		return podSpec
	}

	c := &podSpec.Containers[0]
	c.Command = []string{"bash", "-c"}
	c.Args = []string{gmsWrapperScript()}

	c.StartupProbe = &corev1.Probe{
		Exec:             &corev1.ExecAction{Command: gmsStartupProbeCommand(gpuCount)},
		PeriodSeconds:    2,
		TimeoutSeconds:   2,
		FailureThreshold: 150, // 2s * 150 = 5 min
	}
	c.LivenessProbe = nil
	c.ReadinessProbe = nil

	environment.bind(c, "operator.gpuMemoryService", []corev1.EnvVar{{
		Name:  gmsruntime.EnvSocketDir,
		Value: gmsSharedMountPath,
	}})

	applyGMSSharedResources(podSpec, c, rank)

	return podSpec
}

// weightServerContainerPodSpec builds a rank's weight server pod spec from a
// base engine pod spec. It keeps the pod-level settings and runs only the
// user-declared weight server container: the engine and a Dynamo runtime init
// container belong to the engine pods. The user's container keeps its own
// command and probes. RestartPolicy follows gmsWeightServerPodSpec.
// basePodSpec must not be nil.
func weightServerContainerPodSpec(basePodSpec *corev1.PodSpec, weightServer string, rank int32, environment *podEnvironment) (*corev1.PodSpec, error) {
	podSpec := basePodSpec.DeepCopy()
	index := slices.IndexFunc(podSpec.Containers, func(c corev1.Container) bool { return c.Name == weightServer })
	if index < 0 {
		return nil, fmt.Errorf("failover weight server container %q is not declared in the pod template", weightServer)
	}

	// Leave the engine and its Dynamo runtime to the engine pods.
	podSpec.Containers = []corev1.Container{podSpec.Containers[index]}
	podSpec.InitContainers = slices.DeleteFunc(podSpec.InitContainers, func(c corev1.Container) bool {
		return c.Name == commonconsts.RuntimeContainerName
	})

	c := &podSpec.Containers[0]
	environment.bind(c, "operator.failover", []corev1.EnvVar{{
		Name:  weightServerDirEnv,
		Value: gmsSharedMountPath,
	}})
	applyGMSSharedResources(podSpec, c, rank)

	return podSpec, nil
}

// augmentEngineForWeightServerContainer modifies an engine pod spec in-place for
// inter-pod failover with a user-declared weight server container. It removes
// that container, which runs in the rank's weight server pod, and gives the
// engine the shared resources and environment that augmentEngineForGMS gives a
// GMS engine. A declared runtime init container gets the same environment and
// mount, because in sidecar mode the Dynamo runtime takes the failover lock.
// RestartPolicy is Never for the reason augmentEngineForGMS documents.
// podSpec must not be nil and must have main as its first container.
func augmentEngineForWeightServerContainer(podSpec *corev1.PodSpec, rank int32, weightServer string, environment *podEnvironment) error {
	index := slices.IndexFunc(podSpec.Containers, func(c corev1.Container) bool { return c.Name == weightServer })
	if index <= 0 {
		return fmt.Errorf("failover weight server container %q must be declared in the pod template beside the main container", weightServer)
	}
	podSpec.Containers = slices.Delete(podSpec.Containers, index, index+1)

	// Wire the engine as a client of the rank's weight server.
	engine := &podSpec.Containers[0]
	environment.bind(engine, "operator.failover", interPodEngineEnvVars(weightServerDirEnv))
	environment.omit(engine, "DYN_SYSTEM_USE_ENDPOINT_HEALTH_STATUS")
	applyGMSSharedResources(podSpec, engine, rank)

	// Fix the directory's permissions before a sidecar that needs it can start.
	last := len(podSpec.InitContainers) - 1
	permFix := podSpec.InitContainers[last]
	podSpec.InitContainers = append([]corev1.Container{permFix}, podSpec.InitContainers[:last]...)

	// Give the Dynamo sidecar the lock file and the identity it elects with.
	if runtime := findRuntimeInitContainer(podSpec); runtime != nil {
		_, mount := gmsSharedVolume(rank)
		runtime.VolumeMounts = append(runtime.VolumeMounts, mount)
		environment.bind(runtime, "operator.failover", interPodEngineEnvVars(weightServerDirEnv))
		environment.omit(runtime, "DYN_SYSTEM_USE_ENDPOINT_HEALTH_STATUS")
	}

	podSpec.RestartPolicy = corev1.RestartPolicyNever
	return nil
}

// interPodEngineEnvVars returns the backend-agnostic environment variables
// injected into engine pods of the inter-pod layout. socketDirEnv names the
// variable that carries the directory shared with the rank's weight server.
// Backend-specific switches (e.g. the vLLM DYN_VLLM_GMS_SHADOW_MODE flag) are
// injected by the backend's UpdateContainer path so non-vLLM backends do not
// inherit stray env vars.
func interPodEngineEnvVars(socketDirEnv string) []corev1.EnvVar {
	return []corev1.EnvVar{
		{
			Name: "ENGINE_ID",
			ValueFrom: &corev1.EnvVarSource{
				FieldRef: &corev1.ObjectFieldSelector{
					FieldPath: "metadata.labels['grove.io/podclique-pod-index']",
				},
			},
		},
		{Name: socketDirEnv, Value: gmsSharedMountPath},
		{Name: "FAILOVER_LOCK_PATH", Value: gmsSharedMountPath + "/" + gmsFailoverLockFile},
		{Name: "DYN_SYSTEM_STARTING_HEALTH_STATUS", Value: "notready"},
	}
}

// augmentEngineForGMS modifies an engine pod spec in-place to work with the
// inter-pod GMS layout: injects env vars, shared volume, strips GPU limits,
// adds toleration, and prepends an init container to fix hostPath directory
// permissions.
//
// RestartPolicy behavior is layout-dependent and is the one asymmetry between
// standalone inter-pod GMS and inter-pod GMS failover:
//
//   - Standalone inter-pod GMS (isInterPodFailover=false): RestartPolicy is
//     left unset (inherits Always), matching the GMS weight-server pod. A
//     crashed engine is restarted in place by kubelet; the GMS server keeps
//     running and the new engine container reconnects to the existing UDS
//     sockets and re-imports CUDA IPC handles during --load-format gms
//     startup. There is no cohort state to protect because there is no
//     cohort — just one engine paired with one GMS server per rank.
//
//   - Inter-pod GMS failover (isInterPodFailover=true): RestartPolicy is
//     forced to Never. Engine pods in a failover cohort hold distributed
//     state that cannot survive an in-place container restart — active NCCL
//     collectives, torch.distributed TCPStore membership, and primary/shadow
//     coordination via the failover lock file and DYN_VLLM_GMS_SHADOW_MODE.
//     An in-place restart leaves the cohort in a half-torn-down state and
//     blocks recovery. The correct recovery path is for the pod to exit,
//     the failover cascade controller (failover_cascade_controller.go) to
//     force-delete the full engine group based on the
//     KubeLabelDynamoFailoverEngineGroupMember label, and Grove to recreate
//     the cohort from scratch. That label is applied in graph.go only when
//     isInterPodFailover is true, so forcing Never in the standalone case
//     would strand engine pods in Failed state with nothing listening to
//     force-delete them.
func augmentEngineForGMS(podSpec *corev1.PodSpec, rank int32, isInterPodFailover bool, environment *podEnvironment) {
	if len(podSpec.Containers) == 0 {
		return
	}
	c := &podSpec.Containers[0]

	environment.bind(c, "operator.gpuMemoryService", interPodEngineEnvVars(gmsruntime.EnvSocketDir))
	environment.omit(c, "DYN_SYSTEM_USE_ENDPOINT_HEALTH_STATUS")

	applyGMSSharedResources(podSpec, c, rank)
	if isInterPodFailover {
		podSpec.RestartPolicy = corev1.RestartPolicyNever
	}
}

// gmsSharedVolume returns a hostPath volume and mount with a subPathExpr that
// isolates the shared directory per PCSG replica and per rank.
func gmsSharedVolume(rank int32) (corev1.Volume, corev1.VolumeMount) {
	hostPathType := corev1.HostPathDirectoryOrCreate
	vol := corev1.Volume{
		Name: gmsSharedVolumeName,
		HostPath: &corev1.HostPathVolumeSource{
			Path: gmsHostPathBase,
			Type: &hostPathType,
		},
	}
	mount := corev1.VolumeMount{
		Name:        gmsSharedVolumeName,
		MountPath:   gmsSharedMountPath,
		SubPathExpr: fmt.Sprintf("$(GROVE_PCSG_NAME)-$(GROVE_PCSG_INDEX)/rank-%d", rank),
	}
	return vol, mount
}

// gmsPermFixInitContainer returns an init container that runs as root and
// fixes the hostPath directory permissions so the non-root application user
// can write UDS sockets and lock files. It uses the same subPathExpr as the
// main container so kubelet creates the isolated subdirectory first.
func gmsPermFixInitContainer(rank int32, image string) corev1.Container {
	_, mount := gmsSharedVolume(rank)
	return corev1.Container{
		Name:    gmsPermFixInitName,
		Image:   image,
		Command: []string{"sh", "-c", fmt.Sprintf("chmod 1777 %s", gmsSharedMountPath)},
		SecurityContext: &corev1.SecurityContext{
			// Must run as uid 0 to chmod the hostPath mount for the non-root
			// engine/server processes. Explicitly set RunAsNonRoot=false so
			// cluster-wide baseline/restricted PodSecurity policies and some
			// pod-level SecurityContext defaults do not silently reject this
			// init container on admission.
			RunAsUser:    ptr.To[int64](0),
			RunAsNonRoot: new(false),
		},
		VolumeMounts: []corev1.VolumeMount{mount},
	}
}

// removeGPUFromLimits strips scalar GPU resources from the container's resource
// limits and requests because DRA handles GPU allocation for GMS pods.
func removeGPUFromLimits(c *corev1.Container) {
	dra.RemoveGPUResources(c.Resources.Limits)
	dra.RemoveGPUResources(c.Resources.Requests)
}

// addGPUToleration ensures pods without explicit GPU limits still get
// scheduled on GPU nodes.
func addGPUToleration(podSpec *corev1.PodSpec) {
	toleration := corev1.Toleration{
		Key:      "nvidia.com/gpu",
		Operator: corev1.TolerationOpExists,
		Effect:   corev1.TaintEffectNoSchedule,
	}
	for _, t := range podSpec.Tolerations {
		if t.Key == toleration.Key && t.Effect == toleration.Effect {
			return
		}
	}
	podSpec.Tolerations = append(podSpec.Tolerations, toleration)
}

// getGPUCount extracts the GPU count from the component's Kubernetes resource requirements.
func getGPUCount(resources corev1.ResourceRequirements) (int32, error) {
	gpuCount, err := dra.ExtractGPUCountFromResourceRequirements(resources)
	if err != nil {
		return 0, err
	}
	return int32(gpuCount), nil
}

// getDeviceClassName returns the DRA device class name from the GMS config,
// falling back to the default device class shipped with the NVIDIA DRA
// driver. The literal "gpu.nvidia.com" is intentionally not duplicated
// here — it is the single source of truth in the dra package.
func getDeviceClassName(gmsSpec *v1beta1.GPUMemoryServiceSpec) string {
	if gmsSpec != nil && gmsSpec.DeviceClassName != "" {
		return gmsSpec.DeviceClassName
	}
	return dra.DefaultDeviceClassName
}

// gmsRCTName returns a deterministic ResourceClaimTemplate name for a given rank.
func gmsRCTName(serviceName string, rank int32) string {
	return fmt.Sprintf("%s-gpu-rank-%d", NormalizeKubeResourceName(serviceName), rank)
}

// gmsResourceClaimTemplateConfigs builds one PCS-level ResourceClaimTemplateConfig
// per rank. Each rank resolves the complete template for its semantic engine
// role, so Leader and Worker may request different GPU counts.
func gmsResourceClaimTemplateConfigs(
	serviceName string,
	gmsSpec *v1beta1.GPUMemoryServiceSpec,
	component *v1beta1.DynamoComponentDeploymentSharedSpec,
	roles []ServiceRole,
) ([]grovev1alpha1.ResourceClaimTemplateConfig, error) {
	seen := map[int32]bool{}
	configs := make([]grovev1alpha1.ResourceClaimTemplateConfig, 0, len(roles))
	for _, r := range roles {
		if seen[r.Rank] {
			continue
		}
		seen[r.Rank] = true
		engineRole, ok := engineRoleForRank(roles, r.Rank)
		if !ok {
			return nil, fmt.Errorf("rank %d has no engine role", r.Rank)
		}
		resourceComponent, err := EffectiveComponentForRole(component, engineRole)
		if err != nil {
			return nil, fmt.Errorf("resolve GPU resources for rank %d role %q: %w", r.Rank, engineRole, err)
		}
		gpuCount, err := getGPUCount(GetMainContainerResources(resourceComponent))
		if err != nil {
			return nil, fmt.Errorf("resolve GPU count for rank %d role %q: %w", r.Rank, engineRole, err)
		}
		configs = append(configs, grovev1alpha1.ResourceClaimTemplateConfig{
			Name: gmsRCTName(serviceName, r.Rank),
			TemplateSpec: resourcev1.ResourceClaimTemplateSpec{
				Spec: resourcev1.ResourceClaimSpec{
					Devices: resourcev1.DeviceClaim{
						Requests: []resourcev1.DeviceRequest{
							{
								Name: "gpu",
								Exactly: &resourcev1.ExactDeviceRequest{
									DeviceClassName: getDeviceClassName(gmsSpec),
									AllocationMode:  resourcev1.DeviceAllocationModeExactCount,
									Count:           int64(gpuCount),
								},
							},
						},
					},
				},
			},
		})
	}
	return configs, nil
}

func engineRoleForRank(roles []ServiceRole, rank int32) (Role, bool) {
	for _, role := range roles {
		if role.Rank == rank && role.Role != RoleGMS {
			return role.Role, true
		}
	}
	return "", false
}

// gmsResourceSharingEntries builds one PCSG-level ResourceSharingSpec per rank.
// Each entry uses PerReplica scope and a filter listing only the GMS clique
// and the engine clique for that rank, ensuring GPU isolation between ranks.
func gmsResourceSharingEntries(serviceName string, roles []ServiceRole) []grovev1alpha1.PCSGResourceSharingSpec {
	type rankGroup struct {
		cliqueNames []string
	}
	groups := map[int32]*rankGroup{}
	var rankOrder []int32

	for _, r := range roles {
		g, ok := groups[r.Rank]
		if !ok {
			g = &rankGroup{}
			groups[r.Rank] = g
			rankOrder = append(rankOrder, r.Rank)
		}
		g.cliqueNames = append(g.cliqueNames, strings.ToLower(r.Name))
	}

	refs := make([]grovev1alpha1.PCSGResourceSharingSpec, 0, len(groups))
	for _, rank := range rankOrder {
		g := groups[rank]
		refs = append(refs, grovev1alpha1.PCSGResourceSharingSpec{
			Name:  gmsRCTName(serviceName, rank),
			Scope: grovev1alpha1.ResourceSharingScopePerReplica,
			Filter: &grovev1alpha1.PCSGResourceSharingFilter{
				ChildCliqueNames: g.cliqueNames,
			},
		})
	}
	return refs
}

// ──────────────────────────────────────────────────────────────────────────────
// Intra-pod GMS failover (Mode: intraPod)
//
// The main container is cloned into two engine containers (active + standby)
// within the same pod. GPU access is shared via DRA and a GMS sidecar
// injects weights via the shared emptyDir volume.
// ──────────────────────────────────────────────────────────────────────────────

// intraPodFailoverLockFile is the lock file path used by engine containers to
// coordinate active/standby election within the same pod.
var intraPodFailoverLockFile = filepath.Join(gmsruntime.SharedMountPath, "failover.lock")

const (
	failoverEngineCount = 2
)

// ValidateSnapshotFailover checks the requirements for snapshot-backed intra-pod
// failover. component and fldPath must not be nil.
func ValidateSnapshotFailover(component *v1beta1.DynamoComponentDeploymentSharedSpec, fldPath *field.Path, explicitBackendFramework string) field.ErrorList {
	config := GetCheckpoint(component)

	// Apply these checks only to snapshot-backed intra-pod failover.
	if config == nil || !IsIntraPodFailoverEnabled(component) || component.IsInterPodGMSEnabled() {
		return nil
	}

	var allErrs field.ErrorList

	// Resolve the backend exactly as rendering does, including command inference.
	// TRT-LLM snapshot failover is not supported yet; reject it at admission.
	backendFramework, err := DetermineBackendFrameworkForComponent(component, explicitBackendFramework)
	if err != nil {
		allErrs = append(allErrs, field.Forbidden(fldPath.Child("experimental", "failover"), "Snapshot-backed intra-pod failover requires a consistent vLLM or SGLang backend"))
	} else if !snapshotFailoverBackendSupported(backendFramework) {
		allErrs = append(allErrs, field.Forbidden(fldPath.Child("experimental", "failover"), fmt.Sprintf("Snapshot-backed intra-pod failover supports only vLLM and SGLang (detected: %s)", backendFramework)))
	}

	// Require a single node setup.
	if component.GetNumberOfNodes() != 1 {
		allErrs = append(allErrs, field.Forbidden(fldPath.Child("multinode"), "Snapshot-backed intra-pod failover requires a single node setup"))
	}

	// Capture main; an omitted target container name defaults to main.
	if config.TargetContainerName != "" && config.TargetContainerName != commonconsts.MainContainerName {
		allErrs = append(allErrs, field.Invalid(fldPath.Child("experimental", "checkpoint", "targetContainerName"), config.TargetContainerName, "must be main for intra-pod failover"))
	}

	// Automatic capture requires WaitForCheckpoint so workers start from a ready snapshot.
	automaticCapture := strings.TrimSpace(ptr.Deref(config.CheckpointRef, "")) == ""
	if automaticCapture && config.StartupPolicy != v1beta1.CheckpointStartupPolicyWaitForCheckpoint {
		allErrs = append(allErrs, field.Forbidden(fldPath.Child("experimental", "checkpoint", "startupPolicy"), "Snapshot-backed intra-pod failover requires WaitForCheckpoint for automatic capture"))
	}
	return allErrs
}

func snapshotFailoverBackendSupported(backendFramework BackendFramework) bool {
	return backendFramework == BackendFrameworkVLLM || backendFramework == BackendFrameworkSGLang
}

// IsIntraPodFailoverEnabled is true only when failover clones engine
// containers inside one pod. Inter-pod failover keeps one main container per
// engine pod. v1beta1 FailoverSpec is presence-only: v1alpha1 conversion only
// creates it when Failover.Enabled was true, so non-nil means enabled. An empty
// mode means the API/defaulting path selected intra-pod.
func IsIntraPodFailoverEnabled(component *v1beta1.DynamoComponentDeploymentSharedSpec) bool {
	if component == nil || component.Experimental == nil || component.Experimental.Failover == nil {
		return false
	}
	mode := component.Experimental.Failover.Mode
	return mode == "" || mode == v1beta1.GMSModeIntraPod
}

func IntraPodFailoverEngineContainerNames() []string {
	names := make([]string, 0, failoverEngineCount)
	for i := range failoverEngineCount {
		names = append(names, fmt.Sprintf("engine-%d", i))
	}
	return names
}

// PrepareSnapshotFailoverCapture removes defaults that can create conflicting
// listeners when a snapshot is restored into both engines in one Pod.
// FPM is handled because WorkerDefaults automatically injects its port.
// Other activation paths and runtime socket cleanup remain engine concerns.
// Mutates container, which must not be nil.
func PrepareSnapshotFailoverCapture(container *corev1.Container, environment *semanticenv.ContainerLayers) {
	// Remove the FPM port from the capture environment.
	environment.Omit(container, "DYN_FORWARDPASS_METRIC_PORT")
}

// buildSnapshotFailoverPod prepares the restored active/standby pair for vLLM
// and SGLang with GMS V1. TRT-LLM is gated until its restore/election path exists.
// Collective ports are captured state, so cold shadow overrides do not apply.
// Mutates podSpec, which must not be nil and must already have GMS resources.
func buildSnapshotFailoverPod(podSpec *corev1.PodSpec, numberOfNodes int32, backendFramework BackendFramework, environment *podEnvironment) error {
	// Defend direct rendering as well as objects that bypassed admission.
	if !snapshotFailoverBackendSupported(backendFramework) {
		return fmt.Errorf("Snapshot-backed intra-pod failover supports only vLLM and SGLang (detected: %s)", backendFramework)
	}
	if numberOfNodes != 1 {
		return fmt.Errorf("Snapshot-backed intra-pod failover requires a single node setup")
	}

	return buildFailoverEnginePair(podSpec, environment)
}

// buildFailoverEnginePair replaces main with two engine containers, preserving
// sidecars and the already configured DRA claim and GMS shared mount. Both the
// snapshot path and cold-start failover path use these identity/probe settings.
// Mutates podSpec, which must not be nil and must have main as its first container.
func buildFailoverEnginePair(podSpec *corev1.PodSpec, environment *podEnvironment) error {
	if len(podSpec.Containers) == 0 {
		return fmt.Errorf("pod spec must have at least one container for failover transformation")
	}

	// Clone main before applying any path-specific overrides.
	mainContainer := podSpec.Containers[0]
	sidecars := podSpec.Containers[1:]
	engines := make([]corev1.Container, failoverEngineCount, failoverEngineCount+len(sidecars))
	for i := range failoverEngineCount {
		engines[i] = buildEngineContainer(mainContainer, i, commonconsts.DynamoSystemPort+i, environment)
	}
	podSpec.Containers = append(engines, sidecars...)

	return nil
}

// buildEngineContainer clones the main container with ENGINE_ID and failover env vars.
// Each engine gets a unique system port and named port for probe targeting.
func buildEngineContainer(base corev1.Container, engineID int, systemPort int, environment *podEnvironment) corev1.Container {
	engine := *base.DeepCopy()
	engine.Name = fmt.Sprintf("engine-%d", engineID)

	portName := fmt.Sprintf("system-%d", engineID)

	engine.Ports = []corev1.ContainerPort{
		{
			Protocol:      corev1.ProtocolTCP,
			Name:          portName,
			ContainerPort: int32(systemPort),
		},
	}

	// Env vars to remove: replaced by failover-specific values or intentionally omitted.
	// DYN_FORWARDPASS_METRIC_PORT is removed here so we can override it per engine
	// below — both engines share the pod network namespace, so the base value
	// stamped by component_worker.go collides on bind.
	omitted := []string{
		"DYN_SYSTEM_USE_ENDPOINT_HEALTH_STATUS",
		"DYN_SYSTEM_PORT",
		"DYN_SYSTEM_ENABLED",
		"DYN_HEALTH_CHECK_ENABLED",
		"CONTAINER_NAME",
		"DYN_FORWARDPASS_METRIC_PORT",
		// Only the cold-start failover path re-enables shadow mode after cloning.
		"DYN_VLLM_GMS_SHADOW_MODE",
	}

	environment.clone(&base, &engine, omitted)

	failoverEnvs := []corev1.EnvVar{
		{Name: "ENGINE_ID", Value: strconv.Itoa(engineID)},
		{Name: "CONTAINER_NAME", Value: engine.Name},
		{Name: "FAILOVER_LOCK_PATH", Value: intraPodFailoverLockFile},
		{Name: "DYN_SYSTEM_STARTING_HEALTH_STATUS", Value: "notready"},
		{Name: "DYN_SYSTEM_PORT", Value: strconv.Itoa(systemPort)},
		{Name: "DYN_SYSTEM_ENABLED", Value: "true"},
		// Per-engine FPM port. data_parallel_index is 0 for both failover
		// engines (orthogonal axis), so without this override both bind to
		// the same base port and engine-1 fails with EADDRINUSE.
		{Name: "DYN_FORWARDPASS_METRIC_PORT", Value: strconv.Itoa(commonconsts.DynamoFPMBasePort + engineID)},
	}
	environment.bind(&engine, "operator.failover", failoverEnvs)

	// Retarget HTTP probes to this engine's named port. Each engine runs its
	// system server on a staggered port (e.g. 9090, 9091), and the probes
	// inherited from the base container still reference the original port name.
	portRef := intstr.FromString(portName)
	if engine.StartupProbe != nil && engine.StartupProbe.HTTPGet != nil {
		engine.StartupProbe.HTTPGet.Port = portRef
	}
	if engine.LivenessProbe != nil && engine.LivenessProbe.HTTPGet != nil {
		engine.LivenessProbe.HTTPGet.Port = portRef
	}
	if engine.ReadinessProbe != nil && engine.ReadinessProbe.HTTPGet != nil {
		engine.ReadinessProbe.HTTPGet.Port = portRef
	}

	return engine
}
