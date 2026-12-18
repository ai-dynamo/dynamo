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

package controller

import (
	"strings"
	"testing"

	configv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/config/v1alpha1"
	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	commonconsts "github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/controller_common"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo"
	"github.com/stretchr/testify/require"
	batchv1 "k8s.io/api/batch/v1"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/util/intstr"
	"k8s.io/client-go/tools/events"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"
)

func newTestCUDAGraphArchivesReconciler(t *testing.T) (*dgdCUDAGraphArchivesReconciler, client.Client) {
	t.Helper()
	scheme := newDynamoGraphDeploymentControllerTestScheme(t)
	kubeClient := fake.NewClientBuilder().WithScheme(scheme).Build()
	reconciler := &DynamoGraphDeploymentReconciler{
		Client: kubeClient, Config: &configv1alpha1.OperatorConfiguration{},
		Recorder: events.NewFakeRecorder(10), RuntimeConfig: &controller_common.RuntimeConfig{},
	}
	syncer := newTestDGDResourceSyncer(reconciler)
	return newDGDCUDAGraphArchivesReconciler(syncer, newTestDGDCheckpointsReconciler(reconciler)), kubeClient
}

func archivedVLLMGraph() *v1beta1.DynamoGraphDeployment {
	return &v1beta1.DynamoGraphDeployment{
		Name: "graph", Namespace: "default", UID: "dgd-uid",
		Spec: v1beta1.DynamoGraphDeploymentSpec{Components: []v1beta1.DynamoComponentDeploymentSharedSpec{{
			ComponentName: "decode", ComponentType: v1beta1.ComponentTypeDecode,
			Experimental: &v1beta1.ExperimentalSpec{
				CUDAGraphArchive: &v1beta1.CUDAGraphArchiveSpec{ClaimName: "archives", SubPath: "graphs"},
			},
			PodTemplate: &corev1.PodTemplateSpec{Spec: corev1.PodSpec{Containers: []corev1.Container{{
				Name: commonconsts.MainContainerName, Image: "runtime:1.9.0",
				Command: []string{"python3", "-m", "dynamo.vllm"},
				Args:    []string{"--model", "Qwen/Qwen3-30B-A3B", "--tensor-parallel-size", "4"},
				LivenessProbe: &corev1.Probe{
					HTTPGet: &corev1.HTTPGetAction{Path: "/live", Port: intstr.FromInt32(9090)},
				},
			}}}},
		}}},
	}
}

func listCaptureJobs(t *testing.T, kubeClient client.Client) []batchv1.Job {
	t.Helper()
	jobs := &batchv1.JobList{}
	require.NoError(t, kubeClient.List(t.Context(), jobs, client.InNamespace("default")))
	return jobs.Items
}

func TestCUDAGraphArchiveCaptureJobsKeepNixlRoles(t *testing.T) {
	reconciler, kubeClient := newTestCUDAGraphArchivesReconciler(t)
	dgd := archivedVLLMGraph()

	t.Log("Share a single archive claim between a prefill producer and a decode consumer")
	prefill := dgd.Spec.Components[0].DeepCopy()
	prefill.ComponentName = "prefill"
	prefill.ComponentType = v1beta1.ComponentTypePrefill
	dgd.Spec.Components = append(dgd.Spec.Components, *prefill)
	transfers := map[string]string{
		"prefill": `{"kv_connector":"NixlConnector","kv_role":"kv_producer"}`,
		"decode":  `{"kv_connector":"NixlConnector","kv_role":"kv_consumer"}`,
	}
	for i := range dgd.Spec.Components {
		component := &dgd.Spec.Components[i]
		engine := &component.PodTemplate.Spec.Containers[0]
		engine.Args = append(engine.Args, "--disaggregation-mode", component.ComponentName,
			"--kv-transfer-config", transfers[component.ComponentName])
	}

	t.Log("Each capture Job must start with its own worker's transfer configuration")
	require.NoError(t, reconciler.Reconcile(t.Context(), dgd))
	jobs := listCaptureJobs(t, kubeClient)
	require.Len(t, jobs, 2)
	for _, job := range jobs {
		name := job.Labels[commonconsts.KubeLabelDynamoComponent]
		require.Contains(t, transfers, name)
		require.Len(t, job.Spec.Template.Spec.Containers, 1)
		args := strings.Join(job.Spec.Template.Spec.Containers[0].Args, " ")
		require.Contains(t, args, "--disaggregation-mode "+name)
		require.Contains(t, args, "--kv-transfer-config "+transfers[name])
		delete(transfers, name)
	}
	require.Empty(t, transfers)
}

func TestCUDAGraphArchiveCaptureJobRunsTheWorkerEngineInSaveMode(t *testing.T) {
	reconciler, kubeClient := newTestCUDAGraphArchivesReconciler(t)
	dgd := archivedVLLMGraph()

	t.Log("Reconcile a graph whose vLLM decode worker has an archive store")
	require.NoError(t, reconciler.Reconcile(t.Context(), dgd))

	jobs := listCaptureJobs(t, kubeClient)
	require.Len(t, jobs, 1)
	job := jobs[0]

	t.Log("The DGD owns one bounded Job labelled with its graph and component")
	require.True(t, metav1.IsControlledBy(&job, dgd))
	require.Equal(t, "decode", job.Labels[commonconsts.KubeLabelDynamoComponent])
	require.Equal(t, "graph", job.Labels[commonconsts.KubeLabelDynamoGraphDeploymentName])
	require.Equal(t, int64(3600), *job.Spec.ActiveDeadlineSeconds)
	require.Equal(t, corev1.RestartPolicyNever, job.Spec.Template.Spec.RestartPolicy)

	t.Log("Its only container is the worker engine, saving into the writable store")
	require.Len(t, job.Spec.Template.Spec.Containers, 1)
	engine := job.Spec.Template.Spec.Containers[0]
	require.Equal(t, "runtime:1.9.0", engine.Image)
	require.Contains(t, engine.Args, "--tensor-parallel-size")
	require.Contains(t, engine.Env, corev1.EnvVar{Name: dynamo.CUDAGraphArchiveEnv, Value: dynamo.CUDAGraphArchiveMountPath})
	require.Contains(t, engine.Env, corev1.EnvVar{Name: dynamo.CUDAGraphArchiveSaveEnv, Value: "true"})
	require.Contains(t, engine.VolumeMounts, corev1.VolumeMount{
		Name: dynamo.CUDAGraphArchiveVolumeName, MountPath: dynamo.CUDAGraphArchiveMountPath, SubPath: "graphs",
	})
	require.Contains(t, job.Spec.Template.Spec.Volumes, corev1.Volume{
		Name: dynamo.CUDAGraphArchiveVolumeName,
		PersistentVolumeClaim: &corev1.PersistentVolumeClaimVolumeSource{
			ClaimName: "archives",
		},
	})

	t.Log("The save run serves nothing, so it has no health probes")
	require.Nil(t, engine.LivenessProbe)
	require.Nil(t, engine.ReadinessProbe)
	require.Nil(t, engine.StartupProbe)

	t.Log("Reconciling the same graph again keeps the same Job")
	require.NoError(t, reconciler.Reconcile(t.Context(), dgd))
	again := listCaptureJobs(t, kubeClient)
	require.Len(t, again, 1)
	require.Equal(t, job.Name, again[0].Name)
}

func TestCUDAGraphArchiveCaptureJobFollowsTheEngine(t *testing.T) {
	reconciler, kubeClient := newTestCUDAGraphArchivesReconciler(t)
	dgd := archivedVLLMGraph()
	require.NoError(t, reconciler.Reconcile(t.Context(), dgd))
	first := listCaptureJobs(t, kubeClient)[0].Name

	t.Log("Change the worker image: a new engine needs its own archive")
	dgd.Spec.Components[0].PodTemplate.Spec.Containers[0].Image = "runtime:1.9.1"
	require.NoError(t, reconciler.Reconcile(t.Context(), dgd))

	t.Log("The Job of the old engine is replaced by one for the new engine")
	jobs := listCaptureJobs(t, kubeClient)
	require.Len(t, jobs, 1)
	require.NotEqual(t, first, jobs[0].Name)
	require.Equal(t, "runtime:1.9.1", jobs[0].Spec.Template.Spec.Containers[0].Image)
}

func TestCUDAGraphArchiveCaptureJobKeepsOtherOwnersJobs(t *testing.T) {
	reconciler, kubeClient := newTestCUDAGraphArchivesReconciler(t)

	t.Log("Store a capture-labelled Job this DGD does not control")
	foreign := &batchv1.Job{
		Name: "cuda-graph-archive-foreign", Namespace: "default",
		Labels: map[string]string{
			cudaGraphArchiveJobLabel:                        commonconsts.KubeLabelValueTrue,
			commonconsts.KubeLabelDynamoGraphDeploymentName: "graph",
		},
	}
	require.NoError(t, kubeClient.Create(t.Context(), foreign))

	t.Log("Reconcile the graph")
	require.NoError(t, reconciler.Reconcile(t.Context(), archivedVLLMGraph()))

	t.Log("The foreign Job survives next to the graph's own")
	require.Len(t, listCaptureJobs(t, kubeClient), 2)
}

func TestCUDAGraphArchiveRequiresAVLLMWorker(t *testing.T) {
	reconciler, kubeClient := newTestCUDAGraphArchivesReconciler(t)
	dgd := archivedVLLMGraph()

	t.Log("Run the archived worker on SGLang")
	dgd.Spec.Components[0].PodTemplate.Spec.Containers[0].Command = []string{"python3", "-m", "dynamo.sglang"}

	t.Log("Reconciliation reports the unsupported engine and starts no Job")
	err := reconciler.Reconcile(t.Context(), dgd)
	require.ErrorContains(t, err, "require the vLLM backend")
	require.Empty(t, listCaptureJobs(t, kubeClient))
}

// The engine keys its archive by its arguments and VLLM_* environment, so the
// capture Job must start the engine exactly as a worker does, or workers never
// find the archive it writes.
func TestCUDAGraphArchiveCaptureStartsTheEngineLikeAWorker(t *testing.T) {
	reconciler, kubeClient := newTestCUDAGraphArchivesReconciler(t)
	dgd := archivedVLLMGraph()
	dgd.Spec.Components[0].PodTemplate.Spec.Containers[0].Env = []corev1.EnvVar{{Name: "VLLM_USE_BREAKABLE_CUDAGRAPH", Value: "1"}}
	dgd.Spec.Components[0].PodTemplate.Spec.Containers[0].Resources = corev1.ResourceRequirements{
		Limits: corev1.ResourceList{"nvidia.com/gpu": resource.MustParse("4")},
	}

	t.Log("Render the capture Job and the worker pod of the same component")
	require.NoError(t, reconciler.Reconcile(t.Context(), dgd))
	capture := listCaptureJobs(t, kubeClient)[0].Spec.Template.Spec.Containers[0]
	require.Contains(t, capture.Args, "--tensor-parallel-size")
	require.Contains(t, capture.Env, corev1.EnvVar{Name: "VLLM_USE_BREAKABLE_CUDAGRAPH", Value: "1"})
	for _, provider := range []string{commonconsts.WorkloadProviderComponent, commonconsts.WorkloadProviderGrove} {
		t.Run(provider, func(t *testing.T) {
			graph := dgd.DeepCopy()
			graph.Annotations = map[string]string{commonconsts.KubeAnnotationWorkloadProvider: provider}
			pod, _, err := dynamo.GeneratePodSpecForComponentStaged(
				&graph.Spec.Components[0], dynamo.BackendFrameworkVLLM, nil, graph, dynamo.RoleMain, 1,
				&configv1alpha1.OperatorConfiguration{}, commonconsts.MultinodeDeploymentTypeGrove, "decode", nil,
				func() (int64, error) { return 4, nil }, nil,
			)
			require.NoError(t, err)
			worker := pod.Containers[0]

			t.Log("Both start the engine with the same command, arguments and VLLM_* environment")
			require.Equal(t, worker.Command, capture.Command)
			require.Equal(t, worker.Args, capture.Args)
			require.Equal(t, vllmEnvironment(worker.Env), vllmEnvironment(capture.Env))
			require.Equal(t, worker.Resources, capture.Resources)
		})
	}
}

func vllmEnvironment(env []corev1.EnvVar) []corev1.EnvVar {
	var out []corev1.EnvVar
	for _, v := range env {
		if strings.HasPrefix(v.Name, "VLLM_") {
			out = append(out, v)
		}
	}
	return out
}

func TestCUDAGraphArchiveCaptureLifecycle(t *testing.T) {
	for _, shadow := range []bool{false, true} {
		t.Run(map[bool]string{true: "enable failover", false: "remove archive"}[shadow], func(t *testing.T) {
			reconciler, kubeClient := newTestCUDAGraphArchivesReconciler(t)
			dgd := archivedVLLMGraph()
			t.Log("Create a capture Job for the worker")
			require.NoError(t, reconciler.Reconcile(t.Context(), dgd))
			require.Len(t, listCaptureJobs(t, kubeClient), 1)

			t.Log("Stop out-of-band capture when the configuration changes")
			exp := dgd.Spec.Components[0].Experimental
			if shadow {
				exp.GPUMemoryService = &v1beta1.GPUMemoryServiceSpec{Mode: v1beta1.GMSModeIntraPod}
				exp.Failover = &v1beta1.FailoverSpec{Mode: v1beta1.GMSModeIntraPod}
			} else {
				exp.CUDAGraphArchive = nil
			}
			require.NoError(t, reconciler.Reconcile(t.Context(), dgd))
			require.Empty(t, listCaptureJobs(t, kubeClient))
		})
	}
}
