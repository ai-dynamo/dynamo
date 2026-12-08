/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package checkpoint

import (
	"maps"
	"math"
	"testing"

	nvidiacomv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1alpha1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/types"
)

func TestApplyRestoreCandidateMetadataAutomaticCaptureIsStable(t *testing.T) {
	t.Log("Given pending and Ready states for the same automatic SnapshotJob candidate")
	job := &SnapshotJobReference{Name: "checkpoint-worker", UID: types.UID("job-uid")}
	pending := &CheckpointInfo{
		Enabled:                   true,
		AutomaticCapture:          true,
		StartupPolicy:             nvidiacomv1alpha1.CheckpointStartupPolicyImmediate,
		SnapshotCompatibilityHash: "compatibility-v1",
		AutomaticSnapshotJob:      job,
	}
	ready := &CheckpointInfo{
		Enabled:                   true,
		Exists:                    true,
		Ready:                     true,
		AutomaticCapture:          true,
		CheckpointName:            "worker-snapshot",
		StartupPolicy:             nvidiacomv1alpha1.CheckpointStartupPolicyImmediate,
		SnapshotCompatibilityHash: "compatibility-v1",
		AutomaticSnapshotJob:      job,
		NativeSnapshot: &ResolvedPodSnapshot{
			UID:                  types.UID("snapshot-uid"),
			BoundContentName:     "content-a",
			SourceContainer:      consts.MainContainerName,
			CompatibilityVersion: consts.SnapshotCompatibilityVersion,
			GMSMode:              consts.SnapshotGMSModeDisabled,
		},
	}

	pendingAnnotations := map[string]string{"user.example/preserved": "true"}
	readyAnnotations := maps.Clone(pendingAnnotations)

	t.Log("When Dynamo applies its private restore-candidate metadata to both states")
	require.NoError(t, ApplyRestoreCandidateMetadata(pendingAnnotations, pending))
	require.NoError(t, ApplyRestoreCandidateMetadata(readyAnnotations, ready))

	t.Log("Then capture readiness does not change the rendered annotations")
	assert.Equal(t, pendingAnnotations, readyAnnotations)
	assert.Equal(t, consts.RestoreCandidateSourceSnapshotJob,
		pendingAnnotations[consts.RestoreCandidateSourceKindAnnotation])
	assert.Equal(t, job.Name, pendingAnnotations[consts.CheckpointNameAnnotation])
	assert.Equal(t, string(job.UID), pendingAnnotations[consts.SnapshotJobCandidateUIDAnnotation])
	assert.Equal(t, "compatibility-v1", pendingAnnotations[consts.SnapshotCandidateCompatibilityHashAnnotation])
	assert.NotContains(t, pendingAnnotations, consts.SnapshotCandidateUIDAnnotation)
}

func TestAutomaticSnapshotJobReferenceFromAnnotations(t *testing.T) {
	t.Log("Given a complete automatic SnapshotJob candidate annotation set")
	annotations := map[string]string{
		consts.RestoreCandidateSourceKindAnnotation: consts.RestoreCandidateSourceSnapshotJob,
		consts.CheckpointNameAnnotation:             "checkpoint-worker",
		consts.SnapshotJobCandidateUIDAnnotation:    "job-uid",
	}

	t.Log("When Dynamo parses the immutable SnapshotJob reference")
	reference, found, err := AutomaticSnapshotJobReferenceFromAnnotations(annotations)

	t.Log("Then the name and UID are preserved")
	require.NoError(t, err)
	assert.True(t, found)
	assert.Equal(t, &SnapshotJobReference{Name: "checkpoint-worker", UID: types.UID("job-uid")}, reference)
}

func TestEnsureRestoreStartupProbeKeepsLongerWorkloadBudget(t *testing.T) {
	live := corev1.ProbeHandler{HTTPGet: &corev1.HTTPGetAction{Path: "/live"}}
	tests := []struct {
		name          string
		container     corev1.Container
		wantThreshold int32
	}{
		{
			name: "startup probe longer than 30 minutes",
			container: corev1.Container{StartupProbe: &corev1.Probe{
				ProbeHandler: live, PeriodSeconds: 1, FailureThreshold: 14400,
			}},
			wantThreshold: 14400,
		},
		{
			name: "initial delay counts toward the budget",
			container: corev1.Container{StartupProbe: &corev1.Probe{
				ProbeHandler: live, InitialDelaySeconds: 30, PeriodSeconds: 5, FailureThreshold: 360,
			}},
			wantThreshold: 1830,
		},
		{
			name: "startup probe shorter than 30 minutes",
			container: corev1.Container{StartupProbe: &corev1.Probe{
				ProbeHandler: live, PeriodSeconds: 10, FailureThreshold: 3,
			}},
			wantThreshold: restoreStartupFailureThreshold,
		},
		{
			name:          "unset period and threshold take Kubernetes' defaults",
			container:     corev1.Container{StartupProbe: &corev1.Probe{ProbeHandler: live}},
			wantThreshold: restoreStartupFailureThreshold,
		},
		{
			name: "budget past int32 is capped",
			container: corev1.Container{StartupProbe: &corev1.Probe{
				ProbeHandler: live, PeriodSeconds: math.MaxInt32, FailureThreshold: math.MaxInt32,
			}},
			wantThreshold: math.MaxInt32,
		},
		{
			name: "a liveness probe is not a start-up budget",
			container: corev1.Container{LivenessProbe: &corev1.Probe{
				ProbeHandler: live, PeriodSeconds: 600, FailureThreshold: 10,
			}},
			wantThreshold: restoreStartupFailureThreshold,
		},
		{
			name:          "no probe falls back to the sentinel file",
			container:     corev1.Container{},
			wantThreshold: restoreStartupFailureThreshold,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Logf("Given a container where: %s", tt.name)
			container := tt.container.DeepCopy()

			t.Log("When the restore start-up probe is installed")
			EnsureRestoreStartupProbe(container)

			t.Log("Then it polls every second for the longer of 30 minutes and the workload's budget")
			require.NotNil(t, container.StartupProbe)
			assert.Equal(t, int32(0), container.StartupProbe.InitialDelaySeconds)
			assert.Equal(t, int32(1), container.StartupProbe.PeriodSeconds)
			assert.Equal(t, int32(1), container.StartupProbe.SuccessThreshold)
			assert.Equal(t, tt.wantThreshold, container.StartupProbe.FailureThreshold)

			t.Log("And the workload's other probes are left unchanged")
			assert.Equal(t, tt.container.LivenessProbe, container.LivenessProbe)
			assert.Equal(t, tt.container.ReadinessProbe, container.ReadinessProbe)
		})
	}
}
