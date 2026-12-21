// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package dynamo

import (
	"fmt"
	"strings"
	"testing"

	config "github.com/ai-dynamo/dynamo/deploy/operator/api/config/v1alpha1"
	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/controller_common"
	grove "github.com/ai-dynamo/grove/operator/api/core/v1alpha1"
	"github.com/stretchr/testify/require"
	v1 "k8s.io/api/core/v1"
)

func TestGroveRuntimeRevision(t *testing.T) {
	t.Log("Render a replicated native worker with a pinned runtime release")
	base := "registry.example:5000/runtime:1.8.0@sha256:" + strings.Repeat("a", 64)
	digest := "sha256:" + strings.Repeat("b", 64)
	target := "registry.example:5000/runtime:1.8.0@" + digest
	for _, backend := range []string{"sglang", "vllm", "trtllm"} {
		t.Run(backend, func(t *testing.T) {
			t.Log("Establish the base worker generation")
			pod := v1.PodSpec{
				InitContainers: []v1.Container{{
					Name: "runtime", Image: base, RestartPolicy: new(v1.ContainerRestartPolicyAlways),
					Command: []string{"dynamo-" + backend + "-sidecar"},
				}},
				Containers: []v1.Container{{Name: "main", Image: "example.org/engine:1.0.0"}},
			}
			worker := v1beta1.DynamoComponentDeploymentSharedSpec{
				ComponentName: "Worker", ComponentType: consts.ComponentTypeWorker, Replicas: new(int32(2)),
				PodTemplate: &v1.PodTemplateSpec{Spec: pod},
			}
			dgd := &v1beta1.DynamoGraphDeployment{
				Name: "graph", Namespace: "test",
				Annotations: map[string]string{
					consts.KubeAnnotationGroveUpdateStrategy:         "OnDelete",
					consts.KubeAnnotationDynamoOperatorOriginVersion: "1.8.0",
				},
				Spec: v1beta1.DynamoGraphDeploymentSpec{
					BackendFramework: backend,
					Components:       []v1beta1.DynamoComponentDeploymentSharedSpec{worker},
				},
			}
			cfg := &config.OperatorConfiguration{}
			rc := &controller_common.RuntimeConfig{}
			old, err := GenerateGrovePodCliqueSet(t.Context(), dgd, nil, cfg, rc, nil, &mockSecretsRetriever{}, nil, nil, true, nil)
			require.NoError(t, err)
			hash := mustComputeBetaDGDWorkersSpecHash(t, dgd)
			require.Equal(t, hash, old.Spec.Template.Cliques[0].Labels[consts.KubeLabelDynamoWorkerHash])
			live := &grove.PodClique{}
			live.Spec.Replicas = 2
			live.Spec.MinAvailable = new(int32(1))

			t.Log("Stage the digest for replacement Pods without authorizing any running Pod")
			dgd.Annotations[consts.KubeAnnotationGroveRuntimeUpdate] = fmt.Sprintf(`{"workerHash":%q,"digest":%q}`, hash, digest)
			staged, err := GenerateGrovePodCliqueSet(t.Context(), dgd, nil, cfg, rc, nil, &mockSecretsRetriever{}, nil, old, true, nil)
			require.NoError(t, err)
			update, err := ResolveGroveRuntimeUpdate(dgd, staged, old)
			require.NoError(t, err)
			require.True(t, update.HasSpareCapacity(old, live))
			update.Stage(old, true)
			require.Equal(t, hash, mustComputeBetaDGDWorkersSpecHash(t, dgd))
			require.Empty(t, update.Authorization())
			want := old.DeepCopy()
			want.Spec.Template.Cliques[0].Spec.PodSpec.InitContainers[0].Image = target
			require.Equal(t, want.Spec, staged.Spec)

			t.Log("Authorize one drained UID and re-render after a controller restart")
			dgd.Annotations[consts.KubeAnnotationGroveRuntimeUpdate] = fmt.Sprintf(`{"workerHash":%q,"digest":%q,"drainedPodUID":"pod-1"}`, hash, digest)
			before := dgd.DeepCopy()
			updated, err := GenerateGrovePodCliqueSet(t.Context(), dgd, nil, cfg, rc, nil, &mockSecretsRetriever{}, nil, staged, true, nil)
			require.NoError(t, err)
			update, err = ResolveGroveRuntimeUpdate(dgd, updated, staged)
			require.NoError(t, err)
			update.Stage(staged, update.HasSpareCapacity(staged, live))
			require.Equal(t, before, dgd)
			require.Equal(t, staged.Spec, updated.Spec)
			require.JSONEq(t, fmt.Sprintf(`{"clique":"worker","podUID":"pod-1","image":%q,"container":"runtime"}`, target), update.Authorization())
			require.Equal(t, base, dgd.Spec.Components[0].PodTemplate.Spec.InitContainers[0].Image)

			t.Log("A fresh PCS still gets the target digest, and scale-out preserves the override")
			dgd.Spec.Components[0].Replicas = new(int32(3))
			scaled, err := GenerateGrovePodCliqueSet(t.Context(), dgd, nil, cfg, rc, nil, &mockSecretsRetriever{}, nil, nil, true, nil)
			require.NoError(t, err)
			update, err = ResolveGroveRuntimeUpdate(dgd, scaled, nil)
			require.NoError(t, err)
			update.Stage(nil, update.HasSpareCapacity(nil, nil))
			require.Equal(t, int32(3), scaled.Spec.Template.Cliques[0].Spec.Replicas)
			require.Equal(t, target, scaled.Spec.Template.Cliques[0].Spec.PodSpec.InitContainers[0].Image)

			t.Log("Wait for spare capacity while preserving the last staged digest")
			dgd.Spec.Components[0].Replicas = new(int32(1))
			pending, err := GenerateGrovePodCliqueSet(t.Context(), dgd, nil, cfg, rc, nil, &mockSecretsRetriever{}, nil, updated, true, nil)
			require.NoError(t, err)
			update, err = ResolveGroveRuntimeUpdate(dgd, pending, updated)
			require.NoError(t, err)
			require.False(t, update.HasSpareCapacity(updated, live))
			update.Stage(updated, false)
			require.Equal(t, target, pending.Spec.Template.Cliques[0].Spec.PodSpec.InitContainers[0].Image)

			t.Log("A stale authorization must not follow an engine change")
			dgd.Spec.Components[0].Replicas = new(int32(2))
			dgd.Spec.Components[0].PodTemplate.Spec.Containers[0].Image = "example.org/engine:2.0.0"
			changed, err := GenerateGrovePodCliqueSet(t.Context(), dgd, nil, cfg, rc, nil, &mockSecretsRetriever{}, nil, updated, true, nil)
			require.NoError(t, err)
			_, err = ResolveGroveRuntimeUpdate(dgd, changed, updated)
			require.ErrorContains(t, err, "workerHash")
		})
	}
}

func TestRejectUnsafeGroveRuntimeRevision(t *testing.T) {
	t.Log("Reject invalid or unsupported requests before emitting a provider object")
	base := "example.org/runtime:1.8.0@sha256:" + strings.Repeat("a", 64)
	raw := fmt.Sprintf(`{"workerHash":"1234","digest":"sha256:%s"}`, strings.Repeat("b", 64))
	for _, tc := range []struct {
		name, request, role, image string
		strategy                   grove.UpdateStrategyType
		wantErr                    string
	}{
		{"unknown digest", `{"workerHash":"1234","digest":"latest"}`, "worker", base, grove.OnDeleteStrategy, "sha256 digest"},
		{"invalid JSON", "{", "worker", base, grove.OnDeleteStrategy, "invalid " + consts.KubeAnnotationGroveRuntimeUpdate},
		{"mutable base", raw, "worker", "runtime:1.8.0", grove.OnDeleteStrategy, "digest-pinned"},
		{"disaggregated", raw, "prefill", base, grove.OnDeleteStrategy, "aggregate worker pool"},
		{"automatic replacement", raw, "worker", base, grove.RollingRecreateStrategy, "requires OnDelete"},
		{"coherent", raw, "worker", base, grove.CoherentStrategy, "requires OnDelete"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Log("Verify no mutation on rejection")
			dgd := &v1beta1.DynamoGraphDeployment{Annotations: map[string]string{
				consts.KubeAnnotationGroveRuntimeUpdate:  tc.request,
				consts.KubeAnnotationGroveUpdateStrategy: "OnDelete",
			}}
			pcs := &grove.PodCliqueSet{}
			pcs.Spec.Replicas = 1
			pcs.Spec.UpdateStrategy = &grove.PodCliqueSetUpdateStrategy{Type: tc.strategy}
			w := &grove.PodCliqueTemplateSpec{}
			w.Spec.Replicas = 2
			w.Spec.MinAvailable = new(int32(1))
			w.Spec.PodSpec.Containers = []v1.Container{{Name: "main", Image: "engine"}}
			w.Labels = map[string]string{consts.KubeLabelDynamoComponentType: tc.role, consts.KubeLabelDynamoWorkerHash: "1234"}
			w.Spec.PodSpec.InitContainers = []v1.Container{{Name: "runtime", Image: tc.image, RestartPolicy: new(v1.ContainerRestartPolicyAlways)}}
			pcs.Spec.Template.Cliques = []*grove.PodCliqueTemplateSpec{w}
			before := pcs.DeepCopy()
			_, err := ResolveGroveRuntimeUpdate(dgd, pcs, nil)
			require.ErrorContains(t, err, tc.wantErr)
			require.Equal(t, before, pcs)
		})
	}
}

func TestGroveSidecarRequestReserved(t *testing.T) {
	t.Log("Reject a raw provider request passed through spec.annotations without a runtime revision")
	dgd := &v1beta1.DynamoGraphDeployment{
		Spec: v1beta1.DynamoGraphDeploymentSpec{Annotations: map[string]string{GroveSidecarRequestAnnotation: "reserved"}},
	}
	_, err := GenerateGrovePodCliqueSet(t.Context(), dgd, nil, &config.OperatorConfiguration{}, &controller_common.RuntimeConfig{}, nil, &mockSecretsRetriever{}, nil, nil, false, nil)
	require.ErrorContains(t, err, "reserved")
}

func TestGroveRuntimeWorkerScalingGroup(t *testing.T) {
	t.Log("Identify the worker independently of scaling groups for other components")
	worker := &grove.PodCliqueTemplateSpec{Name: "worker"}
	worker.Labels = map[string]string{
		consts.KubeLabelDynamoComponentType: consts.ComponentTypeWorker,
		consts.KubeLabelDynamoWorkerHash:    "1234",
	}
	worker.Spec.Replicas = 2
	worker.Spec.MinAvailable = new(int32(1))
	worker.Spec.PodSpec.Containers = []v1.Container{{Name: consts.MainContainerName}}
	pcs := &grove.PodCliqueSet{}
	pcs.Spec.Template.Cliques = []*grove.PodCliqueTemplateSpec{worker, {Name: "frontend"}}
	pcs.Spec.Template.PodCliqueScalingGroupConfigs = []grove.PodCliqueScalingGroupConfig{{
		Name: "group", CliqueNames: []string{"frontend"},
	}}
	got, err := runtimeWorker(pcs, "1234")
	require.NoError(t, err)
	require.Same(t, worker, got)

	t.Log("Reject a worker that belongs to any scaling group")
	pcs.Spec.Template.PodCliqueScalingGroupConfigs[0].CliqueNames = []string{"frontend", "worker"}
	_, err = runtimeWorker(pcs, "1234")
	require.ErrorContains(t, err, "requires a standalone worker")
}
