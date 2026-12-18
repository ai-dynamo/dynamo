// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package dynamo

import (
	"fmt"
	"slices"
	"testing"

	"github.com/ai-dynamo/dynamo/deploy/operator/internal/gms"
	"github.com/stretchr/testify/assert"
	k8sresource "k8s.io/apimachinery/pkg/api/resource"

	configv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/config/v1alpha1"
	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	commonconsts "github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	"github.com/stretchr/testify/require"
	corev1 "k8s.io/api/core/v1"
)

func TestWorkerMountsCUDAGraphArchiveStoreReadOnly(t *testing.T) {
	for _, tc := range []struct {
		name      string
		backend   BackendFramework
		wantStore bool
	}{
		{name: "vLLM worker reads the store", backend: BackendFrameworkVLLM, wantStore: true},
		{name: "unsupported backend is refused", backend: BackendFrameworkSGLang, wantStore: false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Log("Configure a worker with a CUDA graph archive store")
			component := &v1beta1.DynamoComponentDeploymentSharedSpec{
				ComponentName: "worker", ComponentType: v1beta1.ComponentTypeWorker,
				Experimental: &v1beta1.ExperimentalSpec{
					CUDAGraphArchive: &v1beta1.CUDAGraphArchiveSpec{ClaimName: "archives", SubPath: "graphs"},
				},
				PodTemplate: &corev1.PodTemplateSpec{Spec: corev1.PodSpec{Containers: []corev1.Container{{
					Name: commonconsts.MainContainerName, Image: "runtime:1.9.0",
				}}}},
			}

			t.Log("Render the worker pod")
			pod, err := GenerateBasePodSpec(component, tc.backend, nil, "graph", "ns", RoleMain, 1, &configv1alpha1.OperatorConfiguration{}, commonconsts.MultinodeDeploymentTypeGrove, "worker", nil, staticContainerGPUCount(0))
			if !tc.wantStore {
				require.ErrorContains(t, err, "require the vLLM backend")
				return
			}
			require.NoError(t, err)

			main := pod.Containers[0]
			var volume *corev1.Volume
			for i := range pod.Volumes {
				if pod.Volumes[i].Name == CUDAGraphArchiveVolumeName {
					volume = &pod.Volumes[i]
				}
			}
			var mount *corev1.VolumeMount
			for i := range main.VolumeMounts {
				if main.VolumeMounts[i].Name == CUDAGraphArchiveVolumeName {
					mount = &main.VolumeMounts[i]
				}
			}
			env := findEnvVar(main.Env, CUDAGraphArchiveEnv)
			t.Log("The engine sees the store read-only, at the path the archive flag names")
			require.NotNil(t, volume)
			require.Equal(t, &corev1.PersistentVolumeClaimVolumeSource{ClaimName: "archives", ReadOnly: true}, volume.PersistentVolumeClaim)
			require.Equal(t, &corev1.VolumeMount{
				Name: CUDAGraphArchiveVolumeName, MountPath: CUDAGraphArchiveMountPath, SubPath: "graphs", ReadOnly: true,
			}, mount)
			require.NotNil(t, env)
			require.Equal(t, CUDAGraphArchiveMountPath, env.Value)
			require.Nil(t, findEnvVar(main.Env, CUDAGraphArchiveSaveEnv))
		})
	}
}

func TestGenerateBasePodSpec_FailoverCUDAGraphArchive(t *testing.T) {
	const inheritedArchivePath = "/user-archive"
	sizeLimit := k8sresource.MustParse("8Gi")
	tests := []struct {
		name           string
		graphArchive   *v1beta1.CUDAGraphArchiveSpec
		checkpoint     *v1beta1.ComponentCheckpointConfig
		authoredVolume *corev1.Volume
		authoredMount  *corev1.VolumeMount
		wantArchive    bool
		wantErr        string
	}{
		{name: "cold start with size limit", graphArchive: &v1beta1.CUDAGraphArchiveSpec{SizeLimit: &sizeLimit}, wantArchive: true},
		{name: "cold start without size limit", graphArchive: &v1beta1.CUDAGraphArchiveSpec{}, wantArchive: true},
		{name: "cold start without archive"},
		{name: "shared PVC", graphArchive: &v1beta1.CUDAGraphArchiveSpec{ClaimName: "archive", SubPath: "gms"}, wantArchive: true},
		{
			name:           "refuse a volume name collision",
			graphArchive:   &v1beta1.CUDAGraphArchiveSpec{SizeLimit: &sizeLimit},
			authoredVolume: &corev1.Volume{Name: CUDAGraphArchiveVolumeName, EmptyDir: &corev1.EmptyDirVolumeSource{Medium: corev1.StorageMediumMemory}},
			authoredMount:  &corev1.VolumeMount{Name: CUDAGraphArchiveVolumeName, MountPath: "/authored-archive"},
			wantErr:        "volume name",
		},
		{
			name:           "another volume at the archive path is refused",
			graphArchive:   &v1beta1.CUDAGraphArchiveSpec{},
			authoredVolume: &corev1.Volume{Name: "scratch", EmptyDir: &corev1.EmptyDirVolumeSource{}},
			authoredMount:  &corev1.VolumeMount{Name: "scratch", MountPath: CUDAGraphArchiveMountPath},
			wantErr:        `cudaGraphArchive mount path "/var/lib/dynamo/cuda-graph-archive" is already used by volume "scratch"`,
		},
		{
			name:         "snapshot path refuses the archive",
			graphArchive: &v1beta1.CUDAGraphArchiveSpec{SizeLimit: &sizeLimit},
			checkpoint:   &v1beta1.ComponentCheckpointConfig{Enabled: true, StartupPolicy: v1beta1.CheckpointStartupPolicyWaitForCheckpoint},
			wantErr:      "cannot be combined with checkpoint",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Log("Declare a vLLM intra-pod failover worker with a sidecar and an authored archive path")
			component := &v1beta1.DynamoComponentDeploymentSharedSpec{
				ComponentType: v1beta1.ComponentTypeWorker,
				Experimental: &v1beta1.ExperimentalSpec{
					GPUMemoryService: &v1beta1.GPUMemoryServiceSpec{Mode: v1beta1.GMSModeIntraPod},
					Failover:         &v1beta1.FailoverSpec{Mode: v1beta1.GMSModeIntraPod},
					CUDAGraphArchive: tt.graphArchive,
					Checkpoint:       tt.checkpoint,
				},
				PodTemplate: &corev1.PodTemplateSpec{Spec: corev1.PodSpec{Containers: []corev1.Container{
					{
						Name: commonconsts.MainContainerName, Image: "runtime:1.6.0", Command: []string{"python3", "-m", "dynamo.vllm"},
						Env:       []corev1.EnvVar{{Name: CUDAGraphArchiveEnv, Value: inheritedArchivePath}},
						Resources: corev1.ResourceRequirements{Limits: corev1.ResourceList{corev1.ResourceName(commonconsts.KubeResourceGPUNvidia): k8sresource.MustParse("1")}},
					},
					{Name: "metrics-sidecar", Image: "sidecar:latest"},
				}}},
			}
			if tt.authoredVolume != nil {
				component.PodTemplate.Spec.Volumes = []corev1.Volume{*tt.authoredVolume}
				component.PodTemplate.Spec.Containers[0].VolumeMounts = []corev1.VolumeMount{*tt.authoredMount}
			}
			original := component.DeepCopy()

			t.Log("Render the worker pod through the production failover path")
			podSpec, err := GenerateBasePodSpec(component, BackendFrameworkVLLM, &mockSecretsRetriever{}, "test-deployment", "default", RoleMain, 1,
				&configv1alpha1.OperatorConfiguration{}, commonconsts.MultinodeDeploymentTypeGrove, "worker", nil, staticContainerGPUCount(1))
			require.Equal(t, original, component, "rendering must not mutate the component")
			if tt.wantErr != "" {
				require.ErrorContains(t, err, tt.wantErr)
				return
			}
			require.NoError(t, err)
			require.Len(t, podSpec.Containers, failoverEngineCount+1)
			require.True(t, slices.ContainsFunc(podSpec.InitContainers, func(c corev1.Container) bool { return c.Name == gms.ServerContainerName }), "GMS server sidecar")

			t.Log("Verify the pod has exactly one archive volume, only when requested")
			var archiveVolumes []corev1.Volume
			for _, volume := range podSpec.Volumes {
				if volume.Name == CUDAGraphArchiveVolumeName {
					archiveVolumes = append(archiveVolumes, volume)
				}
			}
			if tt.wantArchive {
				require.Len(t, archiveVolumes, 1)
				if tt.graphArchive.ClaimName != "" {
					require.Equal(t, &corev1.PersistentVolumeClaimVolumeSource{ClaimName: "archive"}, archiveVolumes[0].PersistentVolumeClaim)
				} else {
					assert.Equal(t, &corev1.EmptyDirVolumeSource{SizeLimit: tt.graphArchive.SizeLimit}, archiveVolumes[0].EmptyDir)
				}
			} else {
				assert.Empty(t, archiveVolumes)
			}

			t.Log("Verify both engines mount the archive once and the operator path replaces the authored one")
			archiveMount := corev1.VolumeMount{Name: CUDAGraphArchiveVolumeName, MountPath: CUDAGraphArchiveMountPath}
			wantEngineArchivePaths := []string{inheritedArchivePath}
			var wantEngineArchiveMounts []corev1.VolumeMount
			if tt.wantArchive {
				archiveMount.SubPath = tt.graphArchive.SubPath
				wantEngineArchivePaths = []string{CUDAGraphArchiveMountPath}
				wantEngineArchiveMounts = []corev1.VolumeMount{archiveMount}
			}
			for i, engine := range podSpec.Containers[:failoverEngineCount] {
				assert.Equal(t, fmt.Sprintf("engine-%d", i), engine.Name)
				var archiveMounts []corev1.VolumeMount
				for _, mount := range engine.VolumeMounts {
					if mount.Name == CUDAGraphArchiveVolumeName {
						archiveMounts = append(archiveMounts, mount)
					}
				}
				assert.Equal(t, wantEngineArchiveMounts, archiveMounts, "%s archive mount", engine.Name)
				var archivePaths []string
				for _, env := range engine.Env {
					if env.Name == CUDAGraphArchiveEnv {
						archivePaths = append(archivePaths, env.Value)
					}
				}
				assert.Equal(t, wantEngineArchivePaths, archivePaths, "%s archive env", engine.Name)
			}

			t.Log("Verify the GMS server and user sidecars never see the archive")
			for _, c := range slices.Concat(podSpec.InitContainers, podSpec.Containers[failoverEngineCount:]) {
				assert.NotContains(t, c.VolumeMounts, archiveMount, "%s archive mount", c.Name)
				assert.NotContains(t, envToMap(c.Env), CUDAGraphArchiveEnv, "%s archive env", c.Name)
			}
		})
	}
}
