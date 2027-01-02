// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package dynamo

import (
	"fmt"
	"maps"
	"os"
	"slices"
	"strings"
	"testing"

	configv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/config/v1alpha1"
	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1alpha1"
	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	commonconsts "github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo/lpx"
	grovev1alpha1 "github.com/ai-dynamo/grove/operator/api/core/v1alpha1"
	"github.com/stretchr/testify/require"
	corev1 "k8s.io/api/core/v1"
	apiextensionsv1 "k8s.io/apiextensions-apiserver/pkg/apis/apiextensions/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	"k8s.io/apimachinery/pkg/util/validation"
	"k8s.io/utils/ptr"
	"sigs.k8s.io/yaml"
)

func TestBackendDetectionSkipsNonWorkers(t *testing.T) {
	for _, componentType := range []string{string(v1beta1.ComponentTypeLPX), commonconsts.ComponentTypeFrontend, commonconsts.ComponentTypePlanner} {
		t.Run(componentType, func(t *testing.T) {
			t.Log("Ignore ambiguous GPU commands and explicit backends for non-workers")
			backend, err := determineBackendFramework(componentType, nil,
				[]string{"python -m dynamo.vllm; python -m dynamo.sglang"}, "trtllm")
			require.NoError(t, err)
			require.Equal(t, BackendFrameworkNoop, backend)
		})
	}
}

func TestRenderSelectedLPXRolePreservesTemplate(t *testing.T) {
	tests := []struct {
		name             string
		authored         *corev1.PodSecurityContext
		sharedMemorySize *resource.Quantity
		volumes          []corev1.Volume
		mounts           []corev1.VolumeMount
		container        corev1.Container
	}{
		{
			name: "no authored security context",
		},
		{
			name:     "authored fsGroup without policy",
			authored: &corev1.PodSecurityContext{FSGroup: new(int64(2000))},
		},
		{
			name: "authored always policy",
			authored: &corev1.PodSecurityContext{
				FSGroup:             new(int64(2000)),
				FSGroupChangePolicy: ptr.To(corev1.FSGroupChangeAlways),
			},
		},
		{
			name:     "authored empty security context",
			authored: &corev1.PodSecurityContext{},
		},
		{
			name: "authored root security context",
			authored: &corev1.PodSecurityContext{
				RunAsUser: new(int64(0)), RunAsGroup: new(int64(0)), RunAsNonRoot: new(false),
			},
		},
		{
			name: "explicit shared memory size", sharedMemorySize: new(resource.MustParse("64Mi")),
			volumes: []corev1.Volume{{Name: "shared-memory", EmptyDir: &corev1.EmptyDirVolumeSource{
				Medium: corev1.StorageMediumMemory, SizeLimit: new(resource.MustParse("64Mi")),
			}}},
			mounts: []corev1.VolumeMount{{Name: "shared-memory", MountPath: "/dev/shm"}},
		},
		{name: "explicit zero shared memory size", sharedMemorySize: new(resource.MustParse("0"))},
		{name: "image entrypoint with arguments", container: corev1.Container{Args: []string{"serve"}}},
		{name: "explicit command with image arguments", container: corev1.Container{Command: []string{"/custom-runtime"}}},
		{name: "shell startup", container: corev1.Container{
			Command: []string{"/bin/sh", "-c"}, Args: []string{"exec /custom-runtime --allocation $LPX_ALLOCATION"},
		}},
		{name: "SGLang startup without backend injection", container: corev1.Container{
			Command: []string{"python3"}, Args: []string{"-m", "dynamo.sglang"},
		}},
		{name: "TensorRT-LLM startup without backend injection", container: corev1.Container{
			Command: []string{"python3"}, Args: []string{"-m", "dynamo.trtllm"},
		}},
		{name: "authored health probes", container: corev1.Container{
			StartupProbe:   &corev1.Probe{Exec: &corev1.ExecAction{Command: []string{"/health", "started"}}, FailureThreshold: 12},
			LivenessProbe:  &corev1.Probe{Exec: &corev1.ExecAction{Command: []string{"/health", "live"}}, PeriodSeconds: 6},
			ReadinessProbe: &corev1.Probe{Exec: &corev1.ExecAction{Command: []string{"/health", "ready"}}, TimeoutSeconds: 2},
		}},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			t.Log("Author an LPX role without a runtime sidecar using the shared LPX role base renderer")
			source := &v1beta1.DynamoGraphDeployment{
				Name: "hybrid", Namespace: "test",
			}
			container := test.container.DeepCopy()
			container.Name, container.Image = commonconsts.MainContainerName, "cyborg:test"
			component := &v1beta1.DynamoComponentDeploymentSharedSpec{
				ComponentName: "engine", ComponentType: v1beta1.ComponentTypeLPX, SharedMemorySize: test.sharedMemorySize,
				PodTemplate: &corev1.PodTemplateSpec{Spec: corev1.PodSpec{
					Containers:      []corev1.Container{*container},
					SecurityContext: test.authored,
				}},
			}

			t.Log("Render the role before runtime-specific lowering")
			template, environment, err := renderSelectedLPXRole(component, source, nil,
				&configv1alpha1.OperatorConfiguration{}, &mockSecretsRetriever{}, DiscoveryContext{},
				&podTemplateRuntimeDefaults{ComponentDefaults: &BaseComponentDefaults{}, servingHash: "serving"})
			require.NoError(t, err)
			require.NoError(t, environment.Apply(&template.Spec))

			t.Log("Retain authored security and use the ordinary shared memory default unless resized or disabled")
			if test.sharedMemorySize == nil {
				test.volumes = []corev1.Volume{{Name: "shared-memory", EmptyDir: &corev1.EmptyDirVolumeSource{
					Medium: corev1.StorageMediumMemory, SizeLimit: new(resource.MustParse("8Gi")),
				}}}
				test.mounts = []corev1.VolumeMount{{Name: "shared-memory", MountPath: "/dev/shm"}}
			}
			require.Equal(t, test.authored, template.Spec.SecurityContext)
			require.ElementsMatch(t, test.volumes, template.Spec.Volumes)
			require.ElementsMatch(t, test.mounts, template.Spec.Containers[0].VolumeMounts)

			t.Log("Leave startup and health checks template-owned, including omission")
			main := template.Spec.Containers[0]
			require.Equal(t, container.Command, main.Command)
			require.Equal(t, container.Args, main.Args)
			require.Equal(t, container.StartupProbe, main.StartupProbe)
			require.Equal(t, container.LivenessProbe, main.LivenessProbe)
			require.Equal(t, container.ReadinessProbe, main.ReadinessProbe)
		})
	}
}

func TestLPXRoleDefersEnvironmentComposition(t *testing.T) {
	t.Log("Keep graph and role sources separate until LPX supplies authoritative model paths")
	source := &v1beta1.DynamoGraphDeployment{Name: "graph", Namespace: "ns",
		Annotations: map[string]string{commonconsts.KubeAnnotationDynamoOperatorOriginVersion: "1.8.0"},
		Spec:        v1beta1.DynamoGraphDeploymentSpec{Env: []corev1.EnvVar{{Name: "MODEL", Value: "$(LPX_MODEL_PATH)/model"}}},
	}
	component := &v1beta1.DynamoComponentDeploymentSharedSpec{ComponentName: "engine", ComponentType: v1beta1.ComponentTypeLPX,
		PodTemplate: &corev1.PodTemplateSpec{Spec: corev1.PodSpec{Containers: []corev1.Container{{Name: "main", Image: "lpx:test",
			Env: []corev1.EnvVar{{Name: "LPX_MODEL_PATH", Value: "$(MODEL)"}},
		}}}},
	}
	template, environment, err := renderSelectedLPXRole(component, source, nil,
		&configv1alpha1.OperatorConfiguration{}, &mockSecretsRetriever{}, DiscoveryContext{},
		&podTemplateRuntimeDefaults{ComponentDefaults: &BaseComponentDefaults{}, servingHash: "serving"})
	require.NoError(t, err)

	t.Log("The final LPX binding replaces the authored cycle without inventing local order")
	environment.Bind(&template.Spec.Containers[0], "operator.lpx.modelPaths", []corev1.EnvVar{{Name: "LPX_MODEL_PATH", Value: "/models"}})
	require.NoError(t, environment.Apply(&template.Spec))
	var relevant []string
	for _, env := range template.Spec.Containers[0].Env {
		if env.Name == "LPX_MODEL_PATH" || env.Name == "MODEL" {
			relevant = append(relevant, env.Name)
		}
	}
	require.Equal(t, []string{"LPX_MODEL_PATH", "MODEL"}, relevant)
}

func TestLPXSelectedRoleKVTransferPolicy(t *testing.T) {
	for _, origin := range []string{"1.8.0", "1.7.0", ""} {
		for _, roleType := range []v1beta1.ComponentType{v1beta1.ComponentTypeDecode, v1beta1.ComponentTypeLPX} {
			for _, sidecar := range []bool{false, true} {
				t.Run(fmt.Sprintf("origin=%s/type=%s/sidecar=%t", origin, roleType, sidecar), func(t *testing.T) {
					t.Log("Select the hybrid GPU or LPU-only serving template from its LPX component")
					template := &corev1.PodTemplateSpec{Spec: corev1.PodSpec{Containers: []corev1.Container{{
						Name: "main", Image: "engine:1.7.0", Command: []string{"custom-runtime"},
					}}}}
					if sidecar {
						restart := corev1.ContainerRestartPolicyAlways
						template.Spec.InitContainers = []corev1.Container{{Name: "runtime", Image: "runtime:1.7.0", RestartPolicy: &restart}}
					}
					source := &v1beta1.DynamoGraphDeployment{Name: "graph", Namespace: "ns",
						Spec: v1beta1.DynamoGraphDeploymentSpec{
							Env: []corev1.EnvVar{{Name: commonconsts.EnvKvTransferDomain, Value: "authored"}, {Name: commonconsts.EnvKvTransferPreferredWeight, Value: "0.75"}},
							Experimental: &v1beta1.DynamoGraphDeploymentExperimentalSpec{KvTransferPolicy: &v1beta1.KvTransferPolicy{
								LabelKey: "topology.kubernetes.io/zone", Domain: "zone", Enforcement: v1beta1.KvTransferEnforcementRequired,
							}},
						},
					}
					if origin != "" {
						source.Annotations = map[string]string{commonconsts.KubeAnnotationDynamoOperatorOriginVersion: origin}
					}
					component := &v1beta1.DynamoComponentDeploymentSharedSpec{ComponentName: "lpu", ComponentType: v1beta1.ComponentTypeLPX,
						Roles: []v1beta1.ComponentRoleSpec{{Name: v1beta1.ComponentRoleLPXConductor, PodTemplate: template}},
					}
					role := lpxRoleComponent(component, template, source, "")
					role.ComponentType = roleType

					t.Log("Render through the selected-role production path and finalize the retained layers")
					pod, environment, err := renderSelectedLPXRole(role, source, nil,
						&configv1alpha1.OperatorConfiguration{}, nil, DiscoveryContext{},
						&podTemplateRuntimeDefaults{ComponentDefaults: &BaseComponentDefaults{}, servingHash: "serving"})
					require.NoError(t, err)
					require.NoError(t, environment.Apply(&pod.Spec))

					t.Log("Only the hybrid GPU runtime publishes the graph policy, not its engine or LPU roles")
					runtime := &pod.Spec.Containers[0]
					if sidecar {
						runtime = &pod.Spec.InitContainers[0]
						require.Contains(t, pod.Spec.Containers[0].Env, corev1.EnvVar{Name: commonconsts.EnvKvTransferDomain, Value: "authored"})
					}
					if roleType == v1beta1.ComponentTypeDecode {
						require.Contains(t, runtime.Env, corev1.EnvVar{Name: commonconsts.EnvKvTransferDomain, Value: "zone"})
						require.Contains(t, runtime.Env, corev1.EnvVar{Name: commonconsts.EnvKvTransferEnforcement, Value: "required"})
						require.Contains(t, runtime.Env, corev1.EnvVar{Name: commonconsts.EnvTopologyEnabled, Value: "true"})
						for _, variable := range runtime.Env {
							require.NotEqual(t, commonconsts.EnvKvTransferPreferredWeight, variable.Name)
						}
					} else {
						require.Contains(t, runtime.Env, corev1.EnvVar{Name: commonconsts.EnvKvTransferDomain, Value: "authored"})
						require.Contains(t, runtime.Env, corev1.EnvVar{Name: commonconsts.EnvKvTransferPreferredWeight, Value: "0.75"})
					}
				})
			}
		}
	}
}

func TestLPXPCSNameUsesStableMaterializationIdentity(t *testing.T) {
	deployment := &v1alpha1.LPXGraphDeployment{Name: "chat", Namespace: "workloads", UID: "materialization-uid"}
	name := PCSNameForLPX(deployment)
	t.Log("Keep the deployment name visible with four hexadecimal identity characters")
	require.Equal(t, "chat-3efb", name)
	t.Log("An ordinary DGD named chat-lpx must not collide with the LPX PCS of chat")
	require.NotEqual(t, PCSNameForDGD(&v1beta1.DynamoGraphDeployment{Name: "chat-lpx"}, nil), name)
	require.NotEqual(t, PCSNameForDGD(&v1beta1.DynamoGraphDeployment{Name: deployment.Name}, nil), name)

	for _, test := range []struct {
		name   string
		mutate func(*v1alpha1.LPXGraphDeployment)
	}{
		{"replacement materialization", func(d *v1alpha1.LPXGraphDeployment) { d.UID = "replacement-materialization-uid" }},
		{"different namespace", func(d *v1alpha1.LPXGraphDeployment) { d.Namespace = "another-namespace" }},
	} {
		t.Run(test.name, func(t *testing.T) {
			changed := deployment.DeepCopy()
			test.mutate(changed)
			require.NotEqual(t, name, PCSNameForLPX(changed))
		})
	}
	t.Log("Materialization bookkeeping must not rename the workload")
	deployment.Annotations = map[string]string{"unrelated": "changed"}
	deployment.Generation++
	deployment.Spec.InputRevision = "sha256:changed"
	require.Equal(t, name, PCSNameForLPX(deployment))

	deployment.Name = "chat.example"
	dotted := PCSNameForLPX(deployment)
	deployment.Name = "chat-example"
	require.NotEqual(t, dotted, PCSNameForLPX(deployment), "normalizing dots must not erase materialization identity")

	t.Log("Names sharing the same visible prefix still identify different deployments")
	deployment.Name = strings.Repeat("a", 33) + "-first"
	first := PCSNameForLPX(deployment)
	deployment.Name = strings.Repeat("a", 33) + "-second"
	require.NotEqual(t, first, PCSNameForLPX(deployment))
}

func TestLPXPCSNamePreservesReadablePrefixWithinGroveBudget(t *testing.T) {
	for _, test := range []struct {
		name   string
		prefix string
	}{
		{name: "c", prefix: "c"},
		{name: "gpt-oss-120b-production", prefix: "gpt-oss-120b-production"},
		{name: "test-models-llama3-8b-lp20", prefix: "test-models-llama3-8b-lp20"},
		{name: "test-models-gpt-oss-20b-lp20-b300", prefix: "test-models-gpt-oss-20b-lp20-b300"},
		{name: "chat.example", prefix: "chat-example"},
		{name: "120b-chat", prefix: "lpx-120b-chat"},
		{name: strings.Repeat("a", 33), prefix: strings.Repeat("a", 33)},
		{name: strings.Repeat("a", 32) + "-chat", prefix: strings.Repeat("a", 32)},
		{name: strings.Repeat("long.", 40) + "chat", prefix: "long-long-long-long-long-long-lon"},
	} {
		t.Run(test.name, func(t *testing.T) {
			t.Log("Retain the readable deployment prefix while bounding the complete Grove name")
			deployment := &v1alpha1.LPXGraphDeployment{
				Name: test.name, Namespace: "workloads", UID: "materialization-uid"}
			got := PCSNameForLPX(deployment)
			require.True(t, strings.HasPrefix(got, test.prefix+"-"), got)
			require.Len(t, got, len(test.prefix)+5)
			require.Regexp(t, `-[a-f0-9]{4}$`, got)
			require.LessOrEqual(t, len(got), lpx.MaxPodCliqueSetNameLength)
			require.LessOrEqual(t, len(got)+len("lpx")+len("cond"), commonconsts.MaxCombinedGroveResourceNameLength)
			require.Empty(t, validation.IsDNS1035Label(got+"-serve"), got)
			require.Equal(t, got, PCSNameForLPX(deployment))
		})
	}
}

func TestLPXInputRevision(t *testing.T) {
	const updatedMetadata = "updated"
	t.Log("Create a DGD with independent prefill and LPX engine capacity")
	source := &v1beta1.DynamoGraphDeployment{
		Name: "hybrid", Namespace: "test", UID: "source", Generation: 1,
		Spec: v1beta1.DynamoGraphDeploymentSpec{Components: []v1beta1.DynamoComponentDeploymentSharedSpec{
			{ComponentName: "a-long-independent-prefill", ComponentType: v1beta1.ComponentTypePrefill, Replicas: new(int32(1))},
			{ComponentName: "decode", ComponentType: v1beta1.ComponentTypeLPX, Replicas: new(int32(2)), LPX: &v1beta1.LPXConfig{BuildID: "hybrid-build"},
				Roles: []v1beta1.ComponentRoleSpec{
					{Name: v1beta1.ComponentRoleLPXAgent, PodTemplate: &corev1.PodTemplateSpec{}},
					{Name: v1beta1.ComponentRoleLPXConductor, PodTemplate: &corev1.PodTemplateSpec{}},
				}},
		}},
	}
	want, err := LPXInputRevision(source, "")
	require.NoError(t, err)
	require.Regexp(t, `^sha256:[a-f0-9]{64}$`, want)

	t.Log("Prefill capacity and DGD bookkeeping do not alter the LPX revision")
	source.Generation++
	source.ResourceVersion = "2"
	source.Labels = map[string]string{"unrelated": "metadata"}
	source.Annotations = map[string]string{"unrelated": "bookkeeping"}
	source.Spec.Components[0].Replicas = new(int32(5))
	source.Spec.Restart = &v1beta1.Restart{ID: "not-yet-selected"}
	got, err := LPXInputRevision(source, "")
	require.NoError(t, err)
	require.Equal(t, want, got)

	t.Log("LPX intent and cooperating worker serving edits invalidate the revision")
	source.GetComponentByName("decode").LPX.Scheduling = &v1beta1.SchedulingSpec{}
	want, err = LPXInputRevision(source, "")
	require.NoError(t, err)
	servingHash := mustComputeBetaDGDWorkersSpecHash(t, source)
	servingChanges := map[string]bool{
		"component/build": true, "agent/image": true, "conductor/image": true,
		"conductor/arguments": true, "shared/environment": true, "ordinary/image": true,
		"component/replicas": false, "component/min-available": false, "conductor/replicas": false,
		"scheduling/deadline": false, "ignored/ordinary-replicas": false, "ignored/role-order": false,
	}
	for _, test := range []struct {
		name       string
		wantChange bool
		mutate     func(*v1beta1.DynamoGraphDeployment)
	}{
		{"component/name", true, func(d *v1beta1.DynamoGraphDeployment) { d.GetComponentByName("decode").ComponentName = "new-engine" }},
		{"component/replicas", true, func(d *v1beta1.DynamoGraphDeployment) { d.GetComponentByName("decode").Replicas = new(int32(3)) }},
		{"component/min-available", true, func(d *v1beta1.DynamoGraphDeployment) { d.GetComponentByName("decode").MinAvailable = new(int32(1)) }},
		{"component/namespace", true, func(d *v1beta1.DynamoGraphDeployment) { d.GetComponentByName("decode").GlobalDynamoNamespace = true }},
		{"component/runtime-version", true, func(d *v1beta1.DynamoGraphDeployment) {
			d.GetComponentByName("decode").RuntimeVersionOverride = "1.5.0"
		}},
		{"component/shared-memory", true, func(d *v1beta1.DynamoGraphDeployment) {
			d.GetComponentByName("decode").SharedMemorySize = new(resource.MustParse("16Gi"))
		}},
		{"component/model", true, func(d *v1beta1.DynamoGraphDeployment) {
			d.GetComponentByName("decode").ModelRef = &v1beta1.ModelReference{Name: "model", Revision: "2"}
		}},
		{"component/compilation-cache", true, func(d *v1beta1.DynamoGraphDeployment) {
			d.GetComponentByName("decode").CompilationCache = &v1beta1.CompilationCacheConfig{PVCName: "cache"}
		}},
		{"component/topology", true, func(d *v1beta1.DynamoGraphDeployment) {
			d.GetComponentByName("decode").TopologyConstraint = &v1beta1.TopologyConstraint{PackDomain: "rack"}
		}},
		{"component/build", true, func(d *v1beta1.DynamoGraphDeployment) { d.GetComponentByName("decode").LPX.BuildID = "next-build" }},
		{"agent/replicas", true, func(d *v1beta1.DynamoGraphDeployment) {
			d.GetComponentByName("decode").ComponentRole(v1beta1.ComponentRoleLPXAgent).Replicas = new(int32(4))
		}},
		{"conductor/replicas", true, func(d *v1beta1.DynamoGraphDeployment) {
			d.GetComponentByName("decode").ComponentRole(v1beta1.ComponentRoleLPXConductor).Replicas = new(int32(2))
		}},
		{"agent/image", true, func(d *v1beta1.DynamoGraphDeployment) {
			d.GetComponentByName("decode").ComponentRole(v1beta1.ComponentRoleLPXAgent).PodTemplate.Spec.Containers = []corev1.Container{{Name: commonconsts.MainContainerName, Image: "agent:next"}}
		}},
		{"conductor/image", true, func(d *v1beta1.DynamoGraphDeployment) {
			d.GetComponentByName("decode").ComponentRole(v1beta1.ComponentRoleLPXConductor).PodTemplate.Spec.Containers = []corev1.Container{{Name: commonconsts.MainContainerName, Image: "conductor:next"}}
		}},
		{"conductor/arguments", true, func(d *v1beta1.DynamoGraphDeployment) {
			d.GetComponentByName("decode").ComponentRole(v1beta1.ComponentRoleLPXConductor).PodTemplate.Spec.Containers = []corev1.Container{{Name: "main", Args: []string{"--setting", "new"}}}
		}},
		{"ignored/role-order", false, func(d *v1beta1.DynamoGraphDeployment) {
			slices.Reverse(d.GetComponentByName("decode").Roles)
		}},
		{"agent/placement", true, func(d *v1beta1.DynamoGraphDeployment) {
			d.GetComponentByName("decode").ComponentRole(v1beta1.ComponentRoleLPXAgent).PodTemplate.Spec.NodeSelector = map[string]string{"lpu": "new"}
		}},
		{"conductor/placement", true, func(d *v1beta1.DynamoGraphDeployment) {
			d.GetComponentByName("decode").ComponentRole(v1beta1.ComponentRoleLPXConductor).PodTemplate.Spec.NodeSelector = map[string]string{"gpu": "new"}
		}},
		{"agent/metadata", true, func(d *v1beta1.DynamoGraphDeployment) {
			d.GetComponentByName("decode").ComponentRole(v1beta1.ComponentRoleLPXAgent).PodTemplate.Labels = map[string]string{"role": "new"}
		}},
		{"conductor/metadata", true, func(d *v1beta1.DynamoGraphDeployment) {
			d.GetComponentByName("decode").ComponentRole(v1beta1.ComponentRoleLPXConductor).PodTemplate.Annotations = map[string]string{"role": "new"}
		}},
		{"scheduling/deadline", true, func(d *v1beta1.DynamoGraphDeployment) {
			d.GetComponentByName("decode").LPX.Scheduling.AttemptDeadlineSeconds = new(int64(60))
		}},
		{"shared/labels", true, func(d *v1beta1.DynamoGraphDeployment) { d.Spec.Labels = map[string]string{"workload": "new"} }},
		{"shared/annotations", true, func(d *v1beta1.DynamoGraphDeployment) { d.Spec.Annotations = map[string]string{"workload": "new"} }},
		{"shared/environment", true, func(d *v1beta1.DynamoGraphDeployment) { d.Spec.Env = []corev1.EnvVar{{Name: "SHARED", Value: "new"}} }},
		{"shared/priority", true, func(d *v1beta1.DynamoGraphDeployment) { d.Spec.PriorityClassName = "inference" }},
		{"shared/topology", true, func(d *v1beta1.DynamoGraphDeployment) {
			d.Spec.TopologyConstraint = &v1beta1.SpecTopologyConstraint{ClusterTopologyName: "cluster", PackDomain: "rack"}
		}},
		{"shared/provider-override", true, func(d *v1beta1.DynamoGraphDeployment) {
			d.Spec.ProviderOverride = &v1beta1.ProviderOverride{APIVersion: grovev1alpha1.SchemeGroupVersion.String(), Target: "PodCliqueSet", Value: apiextensionsv1.JSON{Raw: []byte(`{"spec":{"template":{"topologyConstraint":{"packDomain":"rack"}}}}`)}}
		}},
		{"restart/selected-lpx", true, func(d *v1beta1.DynamoGraphDeployment) {
			d.Spec.Restart = &v1beta1.Restart{ID: "restart-selected"}
			d.Status.Restart = &v1beta1.RestartStatus{ObservedID: d.Spec.Restart.ID, Phase: v1beta1.RestartPhaseRestarting, InProgress: []string{"decode"}}
		}},
		{"shared/backend", true, func(d *v1beta1.DynamoGraphDeployment) { d.Spec.BackendFramework = string(BackendFrameworkVLLM) }},
		{"ordinary/name", true, func(d *v1beta1.DynamoGraphDeployment) { d.Spec.Components[0].ComponentName = "new-prefill" }},
		{"ignored/ordinary-replicas", false, func(d *v1beta1.DynamoGraphDeployment) { d.Spec.Components[0].Replicas = new(int32(9)) }},
		{"ordinary/image", true, func(d *v1beta1.DynamoGraphDeployment) {
			d.Spec.Components[0].PodTemplate = &corev1.PodTemplateSpec{Spec: corev1.PodSpec{Containers: []corev1.Container{{Name: commonconsts.MainContainerName, Image: "prefill:next"}}}}
		}},
		{"ignored/ordinary-restart", false, func(d *v1beta1.DynamoGraphDeployment) {
			d.Spec.Restart = &v1beta1.Restart{ID: "restart-ordinary"}
			d.Status.Restart = &v1beta1.RestartStatus{ObservedID: d.Spec.Restart.ID, Phase: v1beta1.RestartPhaseRestarting, InProgress: []string{d.Spec.Components[0].ComponentName}}
		}},
		{"ignored/unselected-restart", false, func(d *v1beta1.DynamoGraphDeployment) { d.Spec.Restart = &v1beta1.Restart{ID: "not-delivered"} }},
		{"ignored/generation", false, func(d *v1beta1.DynamoGraphDeployment) { d.Generation++ }},
		{"ignored/resource-version", false, func(d *v1beta1.DynamoGraphDeployment) { d.ResourceVersion = "999" }},
		{"ignored/status", false, func(d *v1beta1.DynamoGraphDeployment) { d.Status.ObservedGeneration = d.Generation }},
		{"ignored/labels", false, func(d *v1beta1.DynamoGraphDeployment) { d.Labels["unrelated"] = updatedMetadata }},
		{"ignored/annotations", false, func(d *v1beta1.DynamoGraphDeployment) { d.Annotations["unrelated"] = updatedMetadata }},
		{"ignored/component-order", false, func(d *v1beta1.DynamoGraphDeployment) {
			d.Spec.Components[0], d.Spec.Components[1] = d.Spec.Components[1], d.Spec.Components[0]
		}},
	} {
		t.Run(test.name, func(t *testing.T) {
			changed := source.DeepCopy()
			test.mutate(changed)
			got, err := LPXInputRevision(changed, LPXRestartToken(changed, ""))
			require.NoError(t, err)
			require.Equal(t, test.wantChange, got != want)
			if changes, checked := servingChanges[test.name]; checked {
				require.Equal(t, changes, servingHash != mustComputeBetaDGDWorkersSpecHash(t, changed))
			}
		})
	}

	t.Log("Every consumed metadata key is an input, including both queue APIs and scheduler inheritance")
	for _, key := range []string{
		commonconsts.KubeAnnotationEnableMetrics, commonconsts.KubeAnnotationDynamoDiscoveryBackend,
		commonconsts.KubeAnnotationDynamoKubeDiscoveryMode, commonconsts.KubeAnnotationDynamoOperatorOriginVersion,
		commonconsts.KubeAnnotationVLLMDistributedExecutorBackend,
		commonconsts.KubeAnnotationWorkloadProvider, commonconsts.KubeAnnotationGroveUpdateStrategy,
		commonconsts.KubeAnnotationKaiSchedulerQueue, commonconsts.KubeAnnotationVolcanoQueue,
		"kai.scheduler/topology", "priorityClassName", "project", "user",
	} {
		t.Run("metadata/"+key, func(t *testing.T) {
			changed := source.DeepCopy()
			changed.Annotations[key] = updatedMetadata
			got, err := LPXInputRevision(changed, "")
			require.NoError(t, err)
			require.NotEqual(t, want, got)
		})
	}
	for _, key := range []string{"kai.scheduler/preemptibility", "priorityClassName", "project", "user"} {
		t.Run("scheduler-label/"+key, func(t *testing.T) {
			changed := source.DeepCopy()
			changed.Labels[key] = updatedMetadata
			got, err := LPXInputRevision(changed, "")
			require.NoError(t, err)
			require.NotEqual(t, want, got)
		})
	}

	t.Log("An agent runtime sidecar serves the engine, so replicas scale it as they scale a conductor's")
	agentServed := source.DeepCopy()
	served := agentServed.GetComponentByName("decode")
	served.Roles = []v1beta1.ComponentRoleSpec{*served.ComponentRole(v1beta1.ComponentRoleLPXAgent)}
	served.Roles[0].PodTemplate.Spec.InitContainers = []corev1.Container{{
		Name: commonconsts.RuntimeContainerName, Image: "sidecar:1.6.0", RestartPolicy: ptr.To(corev1.ContainerRestartPolicyAlways),
	}}
	agentServedHash := mustComputeBetaDGDWorkersSpecHash(t, agentServed)
	served.Replicas = new(int32(3))
	require.Equal(t, agentServedHash, mustComputeBetaDGDWorkersSpecHash(t, agentServed))

	t.Log("Both members independently contribute to the shared LPX revision")
	pair := source.DeepCopy()
	target := pair.GetComponentByName("decode")
	target.Replicas = new(int32(1))
	draft := target.DeepCopy()
	draft.ComponentName = "small-model"
	draft.Replicas = nil
	draft.Roles = []v1beta1.ComponentRoleSpec{*draft.ComponentRole(v1beta1.ComponentRoleLPXAgent)}
	pair.Spec.Components = append(pair.Spec.Components, *draft)
	pairHash := mustComputeBetaDGDWorkersSpecHash(t, pair)
	pairRevision, err := LPXInputRevision(pair, "")
	require.NoError(t, err)
	for _, name := range []string{draft.ComponentName, target.ComponentName} {
		changed := pair.DeepCopy()
		changed.GetComponentByName(name).LPX.BuildID = "next-build"
		after, err := LPXInputRevision(changed, "")
		require.NoError(t, err)
		require.NotEqual(t, pairRevision, after, name)
		require.NotEqual(t, pairHash, mustComputeBetaDGDWorkersSpecHash(t, changed))
	}
	pair.GetComponentByName(draft.ComponentName).Replicas = new(int32(1))
	require.Equal(t, pairHash, mustComputeBetaDGDWorkersSpecHash(t, pair))
	pair.GetComponentByName(draft.ComponentName).Replicas = new(int32(2))
	require.NotEqual(t, pairHash, mustComputeBetaDGDWorkersSpecHash(t, pair))
	require.Equal(t, servingHash, mustComputeBetaDGDWorkersSpecHash(t, source))
	got, err = LPXInputRevision(source, "selected-restart")
	require.NoError(t, err)
	require.NotEqual(t, want, got)
}

func TestLPXInputRevisionTracksIndirectRenderMetadata(t *testing.T) {
	for _, change := range []string{"epp-presence", "alpha-label", "alpha-annotation", "alpha-subtype"} {
		t.Run(change, func(t *testing.T) {
			t.Log("Capture the GPU role metadata derived from the complete source graph")
			payload, err := os.ReadFile("lpx/testdata/from_dgd_yaml/node-local-v2-hybrid.input.yaml")
			require.NoError(t, err)
			source := &v1beta1.DynamoGraphDeployment{}
			require.NoError(t, yaml.Unmarshal(payload, source))
			component := source.GetComponentByName("lpu")
			role := lpxRoleComponent(component, component.ComponentRole(v1beta1.ComponentRoleLPXConductor).PodTemplate, source, "")
			role.ComponentType = v1beta1.ComponentTypeDecode
			metadata := generatePodMetadata(role, source, getDGDAlphaComponent(source, component.ComponentName), component.ComponentName, DiscoveryContext{})
			before, err := LPXInputRevision(source, "")
			require.NoError(t, err)

			t.Log("Change an indirect render input without changing the native LPX component")
			changed := source.DeepCopy()
			if change == "epp-presence" {
				changed.Spec.Components = append(changed.Spec.Components, v1beta1.DynamoComponentDeploymentSharedSpec{ComponentName: "epp", ComponentType: v1beta1.ComponentTypeEPP})
			} else {
				alpha := &v1alpha1.DynamoGraphDeployment{}
				require.NoError(t, alpha.ConvertFrom(source))
				legacy := alpha.Spec.Services[component.ComponentName]
				switch change {
				case "alpha-label":
					legacy.Labels = map[string]string{"render-input": "new"}
				case "alpha-annotation":
					legacy.Annotations = map[string]string{"render-input": "new"}
				case "alpha-subtype":
					legacy.SubComponentType = "custom-lpx"
				}
				require.NoError(t, alpha.ConvertTo(changed))
			}
			require.Equal(t, component, changed.GetComponentByName("lpu"))
			nextMetadata := generatePodMetadata(role, changed, getDGDAlphaComponent(changed, component.ComponentName), component.ComponentName, DiscoveryContext{})
			if change == "alpha-annotation" {
				require.NotEqual(t, metadata.Annotations, nextMetadata.Annotations)
			} else {
				require.NotEqual(t, metadata.Labels, nextMetadata.Labels)
			}
			after, err := LPXInputRevision(changed, "")
			require.NoError(t, err)
			require.NotEqual(t, before, after, "different rendered metadata requires a different child revision")
		})
	}
}

func TestLPXRestartTokenPreservesDeliveredTokenOnCancellation(t *testing.T) {
	t.Log("A cancelled sequential restart must not select an LPX component that never started")
	source := &v1beta1.DynamoGraphDeployment{
		Spec: v1beta1.DynamoGraphDeploymentSpec{Components: []v1beta1.DynamoComponentDeploymentSharedSpec{
			{ComponentName: "frontend", ComponentType: v1beta1.ComponentTypeFrontend},
			{ComponentName: "lpx", ComponentType: v1beta1.ComponentTypeLPX},
		}},
		Status: v1beta1.DynamoGraphDeploymentStatus{Restart: &v1beta1.RestartStatus{
			ObservedID: "cancelled-restart", Phase: v1beta1.RestartPhaseRestarting, InProgress: []string{"frontend"},
		}},
	}
	for _, request := range []*v1beta1.Restart{nil, {}} {
		source.Spec.Restart = request
		for _, delivered := range []string{"", "previously-delivered"} {
			require.Equal(t, delivered, LPXRestartToken(source, delivered))
		}
	}
}

func TestLPXInputRevisionIgnoresUnrelatedConvertedMetadata(t *testing.T) {
	t.Log("Keep EPP discovery enabled while editing only its independent workload")
	payload, err := os.ReadFile("lpx/testdata/from_dgd_yaml/node-local-v2-hybrid.input.yaml")
	require.NoError(t, err)
	source := &v1beta1.DynamoGraphDeployment{}
	require.NoError(t, yaml.Unmarshal(payload, source))
	source.Spec.Components = append(source.Spec.Components, v1beta1.DynamoComponentDeploymentSharedSpec{
		ComponentName: "epp", ComponentType: v1beta1.ComponentTypeEPP, Replicas: new(int32(1)),
		PodTemplate: &corev1.PodTemplateSpec{Spec: corev1.PodSpec{Containers: []corev1.Container{{Name: commonconsts.MainContainerName, Image: "epp:before"}}}},
	})
	before, err := LPXInputRevision(source, "")
	require.NoError(t, err)
	source.Spec.Components[1].Replicas = new(int32(3))
	source.Spec.Components[1].PodTemplate.Spec.Containers[0].Image = "epp:after"
	after, err := LPXInputRevision(source, "")
	require.NoError(t, err)
	require.Equal(t, before, after)

	t.Log("Ignore conversion bookkeeping and metadata on the ordinary component")
	alpha := &v1alpha1.DynamoGraphDeployment{}
	require.NoError(t, alpha.ConvertFrom(source))
	alpha.Spec.Services["epp"].Labels = map[string]string{"ordinary-label": "changed"}
	alpha.Spec.Services["epp"].Annotations = map[string]string{"ordinary-annotation": "changed"}
	alpha.Spec.Services["epp"].SubComponentType = "ordinary-subtype"
	converted := &v1beta1.DynamoGraphDeployment{}
	require.NoError(t, alpha.ConvertTo(converted))
	require.NotEqual(t, source.Annotations, converted.Annotations)
	after, err = LPXInputRevision(converted, "")
	require.NoError(t, err)
	require.Equal(t, before, after)
}

func TestLPXInputRevision_RolloutStrategyAnnotations(t *testing.T) {
	t.Log("Build a 1.9.0-origin LPX DGD with an ordinary prefill worker and hybrid LPX roles")
	source := &v1beta1.DynamoGraphDeployment{
		Name:      "hybrid",
		Namespace: "test",
		UID:       "source",
		Annotations: map[string]string{
			commonconsts.KubeAnnotationDynamoOperatorOriginVersion: "1.9.0",
		},
		Spec: v1beta1.DynamoGraphDeploymentSpec{
			Components: []v1beta1.DynamoComponentDeploymentSharedSpec{
				{
					ComponentName: "prefill",
					ComponentType: v1beta1.ComponentTypePrefill,
					Replicas:      new(int32(1)),
					PodTemplate: &corev1.PodTemplateSpec{
						Spec: corev1.PodSpec{
							Containers: []corev1.Container{{Name: commonconsts.MainContainerName, Image: "prefill:1.8.0"}},
						},
					},
				},
				{
					ComponentName: "decode",
					ComponentType: v1beta1.ComponentTypeLPX,
					Replicas:      new(int32(2)),
					LPX:           &v1beta1.LPXConfig{BuildID: "hybrid-build"},
					Roles: []v1beta1.ComponentRoleSpec{
						{
							Name: v1beta1.ComponentRoleLPXAgent,
							PodTemplate: &corev1.PodTemplateSpec{
								Annotations: map[string]string{"example.com/keep": "agent"},
							},
						},
						{
							Name: v1beta1.ComponentRoleLPXConductor,
							PodTemplate: &corev1.PodTemplateSpec{
								Annotations: map[string]string{"example.com/keep": "conductor"},
							},
						},
					},
				},
			},
		},
	}
	baseline, err := LPXInputRevision(source, "")
	require.NoError(t, err)

	t.Log("Rollout strategy edits across LPX roles, component template, spec.annotations, alpha annotations, and ordinary workers preserve 1.9.0 LPXInputRevision")
	strategyAnnotations := map[string]string{
		commonconsts.KubeAnnotationDeploymentStrategy:                    "RollingUpdate",
		commonconsts.KubeAnnotationDeploymentRollingUpdateMaxSurge:       "0",
		commonconsts.KubeAnnotationDeploymentRollingUpdateMaxUnavailable: "1",
	}
	for _, tc := range []struct {
		name   string
		mutate func(*v1beta1.DynamoGraphDeployment)
	}{
		{
			name: "agent role strategy annotations",
			mutate: func(d *v1beta1.DynamoGraphDeployment) {
				anns := d.GetComponentByName("decode").ComponentRole(v1beta1.ComponentRoleLPXAgent).PodTemplate.Annotations
				anns[commonconsts.KubeAnnotationDeploymentStrategy] = "Recreate"
				anns[commonconsts.KubeAnnotationDeploymentRollingUpdateMaxSurge] = "1"
				anns[commonconsts.KubeAnnotationDeploymentRollingUpdateMaxUnavailable] = "2"
			},
		},
		{
			name: "conductor role strategy annotations",
			mutate: func(d *v1beta1.DynamoGraphDeployment) {
				anns := d.GetComponentByName("decode").ComponentRole(v1beta1.ComponentRoleLPXConductor).PodTemplate.Annotations
				anns[commonconsts.KubeAnnotationDeploymentStrategy] = "RollingUpdate"
				anns[commonconsts.KubeAnnotationDeploymentRollingUpdateMaxSurge] = "0"
				anns[commonconsts.KubeAnnotationDeploymentRollingUpdateMaxUnavailable] = "2"
			},
		},
		{
			name: "graph-wide spec.annotations strategy-only from nil",
			mutate: func(d *v1beta1.DynamoGraphDeployment) {
				d.Spec.Annotations = map[string]string{
					commonconsts.KubeAnnotationDeploymentStrategy:                    "Recreate",
					commonconsts.KubeAnnotationDeploymentRollingUpdateMaxSurge:       "1",
					commonconsts.KubeAnnotationDeploymentRollingUpdateMaxUnavailable: "2",
				}
			},
		},
		{
			name: "graph-wide spec.annotations empty map matches nil",
			mutate: func(d *v1beta1.DynamoGraphDeployment) {
				d.Spec.Annotations = map[string]string{}
			},
		},
		{
			name: "preserved alpha annotations strategy-only",
			mutate: func(d *v1beta1.DynamoGraphDeployment) {
				alpha := &v1alpha1.DynamoGraphDeployment{}
				require.NoError(t, alpha.ConvertFrom(d))
				alpha.Spec.Services["decode"].Annotations = map[string]string{
					commonconsts.KubeAnnotationDeploymentStrategy:                    "RollingUpdate",
					commonconsts.KubeAnnotationDeploymentRollingUpdateMaxSurge:       "0",
					commonconsts.KubeAnnotationDeploymentRollingUpdateMaxUnavailable: "1",
				}
				converted := &v1beta1.DynamoGraphDeployment{}
				require.NoError(t, alpha.ConvertTo(converted))
				*d = *converted
			},
		},
		{
			name: "cooperating ordinary prefill worker strategy annotations",
			mutate: func(d *v1beta1.DynamoGraphDeployment) {
				d.GetComponentByName("prefill").PodTemplate.Annotations = map[string]string{
					commonconsts.KubeAnnotationDeploymentStrategy:                    "Recreate",
					commonconsts.KubeAnnotationDeploymentRollingUpdateMaxUnavailable: "2",
				}
			},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			edited := source.DeepCopy()
			tc.mutate(edited)
			original := edited.DeepCopy()

			got, err := LPXInputRevision(edited, "")
			require.NoError(t, err)
			require.Equal(t, baseline, got)
			require.Equal(t, original, edited, "LPXInputRevision must not mutate input DGD")
		})
	}

	t.Log("Component-level PodTemplate, nil role annotations, and mixed spec/alpha annotations strip only rollout strategy keys without mutating input")
	withComponentTemplate := source.DeepCopy()
	withComponentTemplate.GetComponentByName("decode").PodTemplate = &corev1.PodTemplateSpec{
		Annotations: map[string]string{"example.com/keep": "component"},
	}
	withComponentTemplate.GetComponentByName("decode").ComponentRole(v1beta1.ComponentRoleLPXAgent).PodTemplate.Annotations = nil
	withComponentTemplate.Spec.Annotations = map[string]string{"example.com/graph": "keep"}
	alphaBase := &v1alpha1.DynamoGraphDeployment{}
	require.NoError(t, alphaBase.ConvertFrom(withComponentTemplate))
	alphaBase.Spec.Services["decode"].Annotations = map[string]string{"example.com/alpha": "keep"}
	withMixedBase := &v1beta1.DynamoGraphDeployment{}
	require.NoError(t, alphaBase.ConvertTo(withMixedBase))
	componentBaseline, err := LPXInputRevision(withMixedBase, "")
	require.NoError(t, err)

	alphaEdited := &v1alpha1.DynamoGraphDeployment{}
	require.NoError(t, alphaEdited.ConvertFrom(withMixedBase))
	maps.Copy(alphaEdited.Spec.Services["decode"].Annotations, strategyAnnotations)
	withAllStrategy := &v1beta1.DynamoGraphDeployment{}
	require.NoError(t, alphaEdited.ConvertTo(withAllStrategy))
	withAllStrategy.GetComponentByName("decode").ComponentRole(v1beta1.ComponentRoleLPXAgent).PodTemplate.Annotations = map[string]string{}
	maps.Copy(withAllStrategy.Spec.Annotations, strategyAnnotations)
	maps.Copy(withAllStrategy.GetComponentByName("decode").PodTemplate.Annotations, strategyAnnotations)
	maps.Copy(withAllStrategy.GetComponentByName("decode").ComponentRole(v1beta1.ComponentRoleLPXAgent).PodTemplate.Annotations, strategyAnnotations)
	maps.Copy(withAllStrategy.GetComponentByName("decode").ComponentRole(v1beta1.ComponentRoleLPXConductor).PodTemplate.Annotations, strategyAnnotations)
	withAllStrategyOriginal := withAllStrategy.DeepCopy()
	got, err := LPXInputRevision(withAllStrategy, "")
	require.NoError(t, err)
	require.Equal(t, componentBaseline, got)
	require.Equal(t, withAllStrategyOriginal, withAllStrategy, "LPXInputRevision must not mutate input DGD")

	t.Log("Rendered LPX role pod metadata omits rollout strategy annotations for 1.9.0 origins")
	decodeComponent := withAllStrategy.GetComponentByName("decode")
	conductorRole := lpxRoleComponent(decodeComponent, decodeComponent.ComponentRole(v1beta1.ComponentRoleLPXConductor).PodTemplate, withAllStrategy, "")
	renderedMetadata := generatePodMetadata(conductorRole, withAllStrategy, getDGDAlphaComponent(withAllStrategy, decodeComponent.ComponentName), decodeComponent.ComponentName, DiscoveryContext{})
	require.Equal(t, "conductor", renderedMetadata.Annotations["example.com/keep"])
	require.Equal(t, "keep", renderedMetadata.Annotations["example.com/graph"])
	require.Equal(t, "keep", renderedMetadata.Annotations["example.com/alpha"])
	for _, key := range commonconsts.KubeDeploymentStrategyAnnotationKeys() {
		require.NotContains(t, renderedMetadata.Annotations, key)
	}

	t.Log("Unrelated annotations on LPX roles, spec.annotations, and alpha annotations still advance LPXInputRevision")
	for _, tc := range []struct {
		name   string
		mutate func(*v1beta1.DynamoGraphDeployment)
	}{
		{
			name: "agent role unrelated annotation",
			mutate: func(d *v1beta1.DynamoGraphDeployment) {
				d.GetComponentByName("decode").ComponentRole(v1beta1.ComponentRoleLPXAgent).PodTemplate.Annotations["example.com/keep"] = "changed"
			},
		},
		{
			name: "spec.annotations unrelated annotation",
			mutate: func(d *v1beta1.DynamoGraphDeployment) {
				d.Spec.Annotations = map[string]string{"example.com/other": "changed"}
			},
		},
		{
			name: "alpha annotations unrelated annotation",
			mutate: func(d *v1beta1.DynamoGraphDeployment) {
				alpha := &v1alpha1.DynamoGraphDeployment{}
				require.NoError(t, alpha.ConvertFrom(d))
				alpha.Spec.Services["decode"].Annotations = map[string]string{"example.com/alpha": "changed"}
				converted := &v1beta1.DynamoGraphDeployment{}
				require.NoError(t, alpha.ConvertTo(converted))
				*d = *converted
			},
		},
	} {
		t.Run("unrelated/"+tc.name, func(t *testing.T) {
			edited := source.DeepCopy()
			tc.mutate(edited)
			got, err := LPXInputRevision(edited, "")
			require.NoError(t, err)
			require.NotEqual(t, baseline, got)
		})
	}

	t.Log("Pre-1.9.0 and unannotated LPX graphs keep rollout strategy annotations in LPXInputRevision for upgrade compatibility")
	for _, origin := range []string{"1.8.0", ""} {
		t.Run("pre-1.9.0/origin="+origin, func(t *testing.T) {
			legacy := source.DeepCopy()
			if origin == "" {
				legacy.Annotations = nil
			} else {
				legacy.Annotations = map[string]string{commonconsts.KubeAnnotationDynamoOperatorOriginVersion: origin}
			}
			legacyBaseline, err := LPXInputRevision(legacy, "")
			require.NoError(t, err)

			roleEdited := legacy.DeepCopy()
			roleEdited.GetComponentByName("decode").ComponentRole(v1beta1.ComponentRoleLPXAgent).PodTemplate.Annotations[commonconsts.KubeAnnotationDeploymentRollingUpdateMaxUnavailable] = "2"
			roleRevision, err := LPXInputRevision(roleEdited, "")
			require.NoError(t, err)
			require.NotEqual(t, legacyBaseline, roleRevision)

			specEdited := legacy.DeepCopy()
			specEdited.Spec.Annotations = map[string]string{commonconsts.KubeAnnotationDeploymentStrategy: "Recreate"}
			specRevision, err := LPXInputRevision(specEdited, "")
			require.NoError(t, err)
			require.NotEqual(t, legacyBaseline, specRevision)

			alpha := &v1alpha1.DynamoGraphDeployment{}
			require.NoError(t, alpha.ConvertFrom(legacy))
			alpha.Spec.Services["decode"].Annotations = map[string]string{commonconsts.KubeAnnotationDeploymentRollingUpdateMaxSurge: "1"}
			alphaEdited := &v1beta1.DynamoGraphDeployment{}
			require.NoError(t, alpha.ConvertTo(alphaEdited))
			alphaRevision, err := LPXInputRevision(alphaEdited, "")
			require.NoError(t, err)
			require.NotEqual(t, legacyBaseline, alphaRevision)
		})
	}
}
