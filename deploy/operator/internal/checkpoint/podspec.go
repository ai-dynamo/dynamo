/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package checkpoint

import (
	"fmt"
	"math"
	"path"
	"strings"

	nvidiacomv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1alpha1"
	commonconsts "github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/gms"
	podcontract "github.com/ai-dynamo/snapshot/api/podcontract"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/types"
)

const restoreStartupFailureThreshold = 1800 // 30 minutes at 1s cadence.

// Kubernetes' defaults for a probe's unset period and failure threshold.
const (
	defaultProbePeriodSeconds    = 10
	defaultProbeFailureThreshold = 3
)

// ApplyRestoreCandidateMetadata writes Dynamo's private admission handoff.
// Automatic capture pins the immutable SnapshotJob before its PodSnapshot is
// ready so capture completion does not change an Immediate workload template.
// Explicit references pin the resolved PodSnapshot itself.
func ApplyRestoreCandidateMetadata(annotations map[string]string, checkpointInfo *CheckpointInfo) error {
	if annotations == nil {
		return fmt.Errorf("checkpoint restore candidate annotations map is required")
	}
	RemoveRestoreCandidateMetadata(annotations)
	if checkpointInfo == nil || !checkpointInfo.Enabled {
		return nil
	}

	targets := checkpointInfo.RestoreTargetContainers
	if len(targets) == 0 {
		targets = []string{commonconsts.MainContainerName}
	}
	startupPolicy := checkpointInfo.StartupPolicy
	if startupPolicy == "" {
		startupPolicy = nvidiacomv1alpha1.CheckpointStartupPolicyImmediate
	}
	if checkpointInfo.SnapshotCompatibilityHash != "" {
		// Keep the expected identity on pending explicit references so the DCD
		// renderer can repeat resolution without relying on the rollout hash.
		annotations[commonconsts.SnapshotCandidateCompatibilityHashAnnotation] = checkpointInfo.SnapshotCompatibilityHash
	}

	if checkpointInfo.AutomaticSnapshotJob != nil {
		if !checkpointInfo.AutomaticCapture {
			return fmt.Errorf("SnapshotJob restore candidate requires automatic capture")
		}
		if strings.TrimSpace(checkpointInfo.AutomaticSnapshotJob.Name) == "" || checkpointInfo.AutomaticSnapshotJob.UID == "" {
			return fmt.Errorf("SnapshotJob restore candidate requires a name and UID")
		}
		if checkpointInfo.SnapshotCompatibilityHash == "" {
			return fmt.Errorf("SnapshotJob restore candidate requires a compatibility hash")
		}
		annotations[commonconsts.CheckpointRestoreCandidateAnnotation] = commonconsts.KubeLabelValueTrue
		annotations[commonconsts.CheckpointNameAnnotation] = checkpointInfo.AutomaticSnapshotJob.Name
		annotations[commonconsts.RestoreCandidateSourceKindAnnotation] = commonconsts.RestoreCandidateSourceSnapshotJob
		annotations[commonconsts.SnapshotJobCandidateUIDAnnotation] = string(checkpointInfo.AutomaticSnapshotJob.UID)
		annotations[commonconsts.RestoreCandidateTargetContainersAnnotation] = strings.Join(targets, ",")
		annotations[commonconsts.CheckpointStartupPolicyAnnotation] = string(startupPolicy)
		return nil
	}
	if checkpointInfo.AutomaticCapture {
		return nil
	}
	if !checkpointInfo.Exists || !checkpointInfo.Ready || checkpointInfo.CheckpointName == "" {
		return nil
	}
	if checkpointInfo.NativeSnapshot == nil {
		return fmt.Errorf("restore candidate requires a resolved PodSnapshot")
	}
	if checkpointInfo.SnapshotCompatibilityHash == "" {
		return fmt.Errorf("PodSnapshot restore candidate requires a compatibility hash")
	}

	annotations[commonconsts.CheckpointRestoreCandidateAnnotation] = commonconsts.KubeLabelValueTrue
	annotations[commonconsts.CheckpointNameAnnotation] = checkpointInfo.CheckpointName
	annotations[commonconsts.RestoreCandidateSourceKindAnnotation] = commonconsts.RestoreCandidateSourcePodSnapshot
	annotations[commonconsts.SnapshotCandidateUIDAnnotation] = string(checkpointInfo.NativeSnapshot.UID)
	annotations[commonconsts.SnapshotCandidateContentAnnotation] = checkpointInfo.NativeSnapshot.BoundContentName
	annotations[commonconsts.SnapshotCandidateGMSModeAnnotation] = checkpointInfo.NativeSnapshot.GMSMode
	annotations[commonconsts.SnapshotCandidateVersionAnnotation] = checkpointInfo.NativeSnapshot.CompatibilityVersion
	annotations[commonconsts.RestoreCandidateTargetContainersAnnotation] = strings.Join(targets, ",")
	annotations[commonconsts.CheckpointStartupPolicyAnnotation] = string(startupPolicy)
	return nil
}

// RemoveRestoreCandidateMetadata deletes Dynamo's private restore-candidate
// handoff annotations and leaves the standalone Snapshot annotations untouched.
func RemoveRestoreCandidateMetadata(annotations map[string]string) {
	delete(annotations, commonconsts.CheckpointRestoreCandidateAnnotation)
	delete(annotations, commonconsts.CheckpointNameAnnotation)
	delete(annotations, commonconsts.RestoreCandidateSourceKindAnnotation)
	delete(annotations, commonconsts.SnapshotJobCandidateUIDAnnotation)
	delete(annotations, commonconsts.CheckpointStartupPolicyAnnotation)
	delete(annotations, commonconsts.SnapshotCandidateUIDAnnotation)
	delete(annotations, commonconsts.SnapshotCandidateContentAnnotation)
	delete(annotations, commonconsts.SnapshotCandidateGMSModeAnnotation)
	delete(annotations, commonconsts.SnapshotCandidateVersionAnnotation)
	delete(annotations, commonconsts.SnapshotCandidateCompatibilityHashAnnotation)
	delete(annotations, commonconsts.RestoreCandidateTargetContainersAnnotation)
}

// AutomaticSnapshotJobReferenceFromAnnotations reads a renderer-owned
// automatic candidate. Callers must independently establish that the
// containing DCD is controlled by a DGD before trusting the private handoff.
func AutomaticSnapshotJobReferenceFromAnnotations(annotations map[string]string) (*SnapshotJobReference, bool, error) {
	if annotations[commonconsts.RestoreCandidateSourceKindAnnotation] != commonconsts.RestoreCandidateSourceSnapshotJob {
		return nil, false, nil
	}
	name := strings.TrimSpace(annotations[commonconsts.CheckpointNameAnnotation])
	uid := types.UID(strings.TrimSpace(annotations[commonconsts.SnapshotJobCandidateUIDAnnotation]))
	if name == "" || uid == "" {
		return nil, true, fmt.Errorf("SnapshotJob restore candidate requires a name and UID")
	}
	return &SnapshotJobReference{Name: name, UID: uid}, true, nil
}

// RestoreCandidateTargetContainers reads Dynamo's candidate-only restore destinations.
func RestoreCandidateTargetContainers(annotations map[string]string) ([]string, error) {
	raw, ok := annotations[commonconsts.RestoreCandidateTargetContainersAnnotation]
	if !ok || strings.TrimSpace(raw) == "" {
		return nil, fmt.Errorf("missing required %s annotation", commonconsts.RestoreCandidateTargetContainersAnnotation)
	}

	// Normalize the comma-separated list while rejecting ambiguous destinations.
	parts := strings.Split(raw, ",")
	seen := make(map[string]struct{}, len(parts))
	targets := make([]string, 0, len(parts))
	for _, part := range parts {
		name := strings.TrimSpace(part)
		if name == "" {
			return nil, fmt.Errorf("empty container name in %s=%q", commonconsts.RestoreCandidateTargetContainersAnnotation, raw)
		}
		if _, duplicate := seen[name]; duplicate {
			return nil, fmt.Errorf("duplicate container name %q in %s=%q", name, commonconsts.RestoreCandidateTargetContainersAnnotation, raw)
		}
		seen[name] = struct{}{}
		targets = append(targets, name)
	}
	return targets, nil
}

// EnsureRestoreStartupProbe installs a StartupProbe that gates Ready until
// CRIU restore completes. It prefers the workload's existing Startup/Liveness/
// Readiness probe (deep-copied with tightened cadence and infinite retries),
// and falls back to a sentinel-file exec probe when none is defined. It allows
// 30 minutes, or the workload's own StartupProbe budget when that is longer,
// since everything the restored container does before it is Ready runs under
// this probe.
func EnsureRestoreStartupProbe(container *corev1.Container) {
	// A workload StartupProbe longer than the restore's 30 minutes keeps its budget.
	threshold := int32(restoreStartupFailureThreshold)
	if container.StartupProbe != nil {
		threshold = max(threshold, startupBudgetSeconds(container.StartupProbe))
	}

	startup := container.StartupProbe
	if startup == nil {
		startup = container.LivenessProbe
		if startup == nil {
			startup = container.ReadinessProbe
		}
	}
	if startup == nil {
		container.StartupProbe = &corev1.Probe{
			Exec: &corev1.ExecAction{
				Command: []string{"cat", path.Join(podcontract.SnapshotControlMountPath, podcontract.RestoreCompleteFile)},
			},
			TimeoutSeconds:   1,
			PeriodSeconds:    1,
			FailureThreshold: threshold,
			SuccessThreshold: 1,
		}
		return
	}

	startup = startup.DeepCopy()
	startup.InitialDelaySeconds = 0
	startup.PeriodSeconds = 1
	startup.FailureThreshold = threshold
	startup.SuccessThreshold = 1
	container.StartupProbe = startup
}

// startupBudgetSeconds returns the seconds probe allows before it fails the
// container: its initial delay plus period times failure threshold, with
// Kubernetes' defaults for an unset period or threshold, capped at the largest
// int32. probe must be non-nil.
func startupBudgetSeconds(probe *corev1.Probe) int32 {
	period := int64(probe.PeriodSeconds)
	if period <= 0 {
		period = defaultProbePeriodSeconds
	}
	failures := int64(probe.FailureThreshold)
	if failures <= 0 {
		failures = defaultProbeFailureThreshold
	}
	budget := int64(max(probe.InitialDelaySeconds, 0)) + period*failures
	return int32(min(budget, math.MaxInt32))
}

// EnsureIntraPodGPUMemoryService wires the in-pod GMS server sidecar and
// socket clients for SnapshotJob capture pod specs. useV1 selects the V1
// protocol for the server and every client.
func EnsureIntraPodGPUMemoryService(
	podSpec *corev1.PodSpec,
	targetContainers []*corev1.Container,
	extraClientContainerNames []string,
	useV1 bool,
) {
	if len(targetContainers) == 0 {
		return
	}
	gms.EnsureServerSidecar(podSpec, targetContainers[0], useV1)
	for _, container := range targetContainers {
		gms.EnsureClient(podSpec, container)
		if useV1 {
			gms.EnableV1(container)
		}
	}
	for _, name := range extraClientContainerNames {
		for i := range podSpec.Containers {
			if podSpec.Containers[i].Name == name {
				gms.EnsureClient(podSpec, &podSpec.Containers[i])
				if useV1 {
					gms.EnableV1(&podSpec.Containers[i])
				}
				break
			}
		}
	}
}
