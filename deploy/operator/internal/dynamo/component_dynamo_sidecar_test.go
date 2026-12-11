// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package dynamo

import (
	"fmt"
	"slices"
	"sort"
	"strings"
	"testing"

	configv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/config/v1alpha1"
	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	commonconsts "github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	controller_common "github.com/ai-dynamo/dynamo/deploy/operator/internal/controller_common"
	"github.com/stretchr/testify/require"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	"k8s.io/apimachinery/pkg/util/intstr"
	"k8s.io/apimachinery/pkg/util/validation/field"
	"k8s.io/utils/ptr"
)

// TestNativeSidecarBackendFramework keeps backend detection on the engine
// independently of the runtime launch and rejects false positives and conflicting explicit configuration.
func TestNativeSidecarBackendFramework(t *testing.T) {
	cases := []struct {
		name     string
		engine   []string
		command  []string
		explicit string
		want     BackendFramework
		wantErr  string
	}{
		{name: "native engine command is not inferred", engine: []string{"vllm-rs"}, command: []string{"dynamo-vllm-sidecar"}, want: BackendFrameworkNoop},
		{name: "native engine uses explicit backend", engine: []string{"vllm-rs"}, command: []string{"dynamo-vllm-sidecar"}, explicit: "vllm", want: BackendFrameworkVLLM},
		{name: "launcher is detected beside a runtime sidecar", engine: []string{"python3", "-m", "dynamo.sglang"}, command: []string{"dynamo-sglang-sidecar"}, want: BackendFrameworkSGLang},
		{name: "opaque engine cannot inherit runtime backend", command: []string{"dynamo-vllm-sidecar"}, want: BackendFrameworkNoop},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Log("Configure an independent engine launch and a native Dynamo runtime")
			runtime := corev1.Container{Name: "runtime", Image: "runtime:1.6.0", RestartPolicy: ptr.To(corev1.ContainerRestartPolicyAlways), Command: tc.command}
			component := v1beta1.DynamoComponentDeploymentSharedSpec{
				ComponentName: "worker", ComponentType: v1beta1.ComponentTypeWorker,
				PodTemplate: &corev1.PodTemplateSpec{Spec: corev1.PodSpec{
					Containers:     []corev1.Container{{Name: commonconsts.MainContainerName, Image: "engine:latest", Command: tc.engine, Args: []string{"serve", "model"}}},
					InitContainers: []corev1.Container{{Name: "setup", Image: "setup:latest"}, runtime},
				}},
			}
			original := component.DeepCopy()
			dgd := &v1beta1.DynamoGraphDeployment{Spec: v1beta1.DynamoGraphDeploymentSpec{BackendFramework: tc.explicit}}
			dcd := &v1beta1.DynamoComponentDeployment{Spec: v1beta1.DynamoComponentDeploymentSpec{
				DynamoComponentDeploymentSharedSpec: component, BackendFramework: tc.explicit,
			}}

			t.Log("Resolve both graph and standalone component backends without changing authored containers")
			graphBackend, graphErr := getBackendFrameworkFromComponent(&component, dgd)
			componentBackend, componentErr := GetBackendFrameworkFromDynamoComponent(dcd)
			if tc.wantErr != "" {
				require.ErrorContains(t, graphErr, tc.wantErr)
				require.ErrorContains(t, componentErr, tc.wantErr)
			} else {
				require.NoError(t, graphErr)
				require.NoError(t, componentErr)
				require.Equal(t, tc.want, graphBackend)
				require.Equal(t, tc.want, componentBackend)
			}
			require.Equal(t, original, &component)
			require.Equal(t, original, &dcd.Spec.DynamoComponentDeploymentSharedSpec)
		})
	}
}

// TestNativeSidecarCompilationCacheExplicitBackend applies the explicit vLLM
// cache defaults to the engine in both graph and standalone component rendering.
func TestNativeSidecarCompilationCacheExplicitBackend(t *testing.T) {
	for _, tc := range []struct {
		name, mountPath string
		command         []string
	}{
		{name: "default mount", command: []string{"dynamo-vllm-sidecar"}},
		{name: "explicit mount", mountPath: "/cache", command: []string{"dynamo-vllm-sidecar"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			mountPath := tc.mountPath
			t.Log("Configure a native vLLM engine sidecar with an explicit backend")
			component := v1beta1.DynamoComponentDeploymentSharedSpec{
				ComponentName: "worker", ComponentType: v1beta1.ComponentTypeWorker,
				CompilationCache: &v1beta1.CompilationCacheConfig{PVCName: "cache", MountPath: mountPath},
				PodTemplate: &corev1.PodTemplateSpec{Spec: corev1.PodSpec{
					Containers:     []corev1.Container{{Name: commonconsts.MainContainerName, Image: "engine:latest", Command: []string{"vllm-rs"}, Args: []string{"serve", "model"}}},
					InitContainers: []corev1.Container{{Name: "runtime", Image: "runtime:1.6.0", RestartPolicy: ptr.To(corev1.ContainerRestartPolicyAlways), Command: tc.command, Args: []string{"--grpc-endpoint", "127.0.0.1:50051"}}},
				}},
			}
			dgd := &v1beta1.DynamoGraphDeployment{
				Name: "test", Namespace: "test",
				Spec: v1beta1.DynamoGraphDeploymentSpec{BackendFramework: "vllm", Components: []v1beta1.DynamoComponentDeploymentSharedSpec{component}},
			}
			original := dgd.DeepCopy()

			t.Log("Materialize a graph child with the explicit engine backend")
			children, err := GenerateDynamoComponentsDeployments(dgd, nil, nil, RollingUpdateContext{})
			require.NoError(t, err)
			require.Len(t, children, 1)
			require.Equal(t, string(BackendFrameworkVLLM), children["worker"].Spec.BackendFramework)
			require.Equal(t, original, dgd)

			t.Log("Render an independent standalone DCD with the same explicit backend")
			dcd := &v1beta1.DynamoComponentDeployment{
				Name: "worker", Namespace: "test",
				Spec: v1beta1.DynamoComponentDeploymentSpec{DynamoComponentDeploymentSharedSpec: component, BackendFramework: "vllm"},
			}
			originalDCD := dcd.DeepCopy()
			backend, err := GetBackendFrameworkFromDynamoComponent(dcd)
			require.NoError(t, err)

			t.Log("Copy the component before rendering, as the production DCD renderer does")
			componentForRendering := dcd.Spec.DynamoComponentDeploymentSharedSpec.DeepCopy()
			pod, err := GenerateBasePodSpec(
				componentForRendering,
				backend,
				nil,
				dcd.Name,
				dcd.Namespace,
				RoleMain,
				dcd.Spec.GetNumberOfNodes(),
				&configv1alpha1.OperatorConfiguration{},
				commonconsts.MultinodeDeploymentTypeGrove,
				GetDCDComponentName(dcd),
				nil,
				staticContainerGPUCount(0),
			)
			require.NoError(t, err)
			require.Equal(t, originalDCD, dcd)

			t.Log("Apply the vLLM cache defaults to the engine while preserving both launches")
			engine, runtime := pod.Containers[0], pod.InitContainers[0]
			wantMount := mountPath
			if wantMount == "" {
				wantMount = commonconsts.DefaultVLLMCacheMountPoint
			}
			cacheMount := corev1.VolumeMount{Name: "cache", MountPath: wantMount}
			require.Contains(t, engine.VolumeMounts, cacheMount)
			require.Equal(t, wantMount, envVarsToMap(engine.Env)["VLLM_CACHE_ROOT"])
			require.NotContains(t, runtime.VolumeMounts, cacheMount)
			require.NotContains(t, envVarsToMap(runtime.Env), "VLLM_CACHE_ROOT")
			require.Equal(t, component.PodTemplate.Spec.Containers[0].Command, engine.Command)
			require.Equal(t, component.PodTemplate.Spec.Containers[0].Args, engine.Args)
			require.Equal(t, component.PodTemplate.Spec.InitContainers[0].Command, runtime.Command)
			require.Equal(t, component.PodTemplate.Spec.InitContainers[0].Args, runtime.Args)
		})
	}
}

func TestNativeSidecarEnvironmentByOrigin(t *testing.T) {
	const currentOrigin = "1.8.0"
	const legacyOrigin = "1.6.0"

	for _, origin := range []string{currentOrigin, "1.7.0", legacyOrigin, "1.5.0", ""} {
		t.Run("origin="+origin, func(t *testing.T) {
			t.Log("Configure graph, engine, runtime, and frontend dependencies with duplicate overrides")
			graphEnv := []corev1.EnvVar{{Name: "Z_GRAPH", Value: "graph"}, {Name: "A_GRAPH", Value: "$(Z_GRAPH)"}}
			engineEnv := []corev1.EnvVar{
				{Name: "A_CACHE", Value: "$(VLLM_CACHE_ROOT)"},
				{Name: "VLLM_CACHE_ROOT", Value: "$(VLLM_CACHE_ROOT)/custom"},
			}
			runtimeEnv := []corev1.EnvVar{
				{Name: "A_SYSTEM", Value: "$(NATS_SERVER)/$(NATS_TLS_CA_CERT_PATH)"},
				{Name: "NATS_SERVER", Value: "nats://user:4222"},
				{Name: "Z_RUNTIME", Value: "runtime"},
				{Name: "A_RUNTIME", Value: "$(Z_RUNTIME)"},
				{Name: "A_POLICY", Value: "$(DYN_KV_TRANSFER_ENFORCEMENT)"},
				{Name: commonconsts.EnvKvTransferEnforcement, Value: "preferred"},
			}
			frontendEnv := []corev1.EnvVar{
				{Name: "A_SYSTEM", Value: "$(NATS_SERVER)/$(NATS_TLS_CA_CERT_PATH)"},
				{Name: "NATS_SERVER", Value: "nats://frontend:4222"},
			}
			dgd := &v1beta1.DynamoGraphDeployment{
				Name: "test", Namespace: "test",
				Spec: v1beta1.DynamoGraphDeploymentSpec{
					BackendFramework: string(BackendFrameworkVLLM), Env: graphEnv,
					Experimental: &v1beta1.DynamoGraphDeploymentExperimentalSpec{KvTransferPolicy: &v1beta1.KvTransferPolicy{
						LabelKey: "topology.example/zone", Domain: "zone", Enforcement: "required",
					}},
				},
			}
			if origin != "" {
				dgd.Annotations = map[string]string{commonconsts.KubeAnnotationDynamoOperatorOriginVersion: origin}
			}
			component := v1beta1.DynamoComponentDeploymentSharedSpec{
				ComponentName: "worker", ComponentType: v1beta1.ComponentTypeWorker, FrontendSidecar: new("frontend"),
				CompilationCache: &v1beta1.CompilationCacheConfig{PVCName: "cache", MountPath: "/cache"},
				PodTemplate: &corev1.PodTemplateSpec{
					Annotations: map[string]string{commonconsts.KubeAnnotationDynamoOperatorOriginVersion: currentOrigin},
					Spec: corev1.PodSpec{
						Containers: []corev1.Container{
							{Name: commonconsts.MainContainerName, Image: "engine:latest", Env: engineEnv},
							{Name: "frontend", Image: "frontend:1.6.0", Env: frontendEnv},
						},
						InitContainers: []corev1.Container{{Name: "runtime", Image: "runtime:1.6.0", RestartPolicy: ptr.To(corev1.ContainerRestartPolicyAlways), Env: runtimeEnv}},
					},
				},
			}
			if origin == currentOrigin {
				component.PodTemplate.Annotations[commonconsts.KubeAnnotationDynamoOperatorOriginVersion] = legacyOrigin
			}
			dgd.Spec.Components = []v1beta1.DynamoComponentDeploymentSharedSpec{component}
			original := dgd.DeepCopy()
			config := &configv1alpha1.OperatorConfiguration{Infrastructure: configv1alpha1.InfrastructureConfiguration{
				NATSAddress: "nats://system:4222", NATSTLSCAPath: "/certs/ca.crt",
			}}

			t.Log("Render directly and through a materialized DCD across graph and component origins")
			pod, err := GeneratePodSpecForComponent(&component, BackendFrameworkVLLM, nil, dgd, RoleMain, 1, config, commonconsts.MultinodeDeploymentTypeGrove, "worker", nil, staticContainerGPUCount(0))
			require.NoError(t, err)
			children, err := GenerateDynamoComponentsDeployments(dgd, nil, nil, RollingUpdateContext{})
			require.NoError(t, err)
			require.Len(t, children, 1)
			pods := []*corev1.PodSpec{pod}
			for _, child := range children {
				childPod, err := GenerateBasePodSpec(&child.Spec.DynamoComponentDeploymentSharedSpec, BackendFrameworkVLLM, nil, dgd.Name, dgd.Namespace, RoleMain, 1, config, commonconsts.MultinodeDeploymentTypeGrove, "worker", nil, staticContainerGPUCount(0), GenerateBasePodSpecOptions{GeneralEnvironment: child.Spec.Env})
				require.NoError(t, err)
				pods = append(pods, childPod)
			}
			require.Equal(t, original, dgd)

			t.Log("Verify origin-selected environment merging, overrides, and cache isolation")
			for _, rendered := range pods {
				engine, runtime, frontend := rendered.Containers[0], rendered.InitContainers[0], rendered.Containers[1]
				require.Contains(t, engine.VolumeMounts, corev1.VolumeMount{Name: "cache", MountPath: "/cache"})
				require.NotContains(t, runtime.VolumeMounts, corev1.VolumeMount{Name: "cache", MountPath: "/cache"})
				require.NotContains(t, envVarsToMap(runtime.Env), "VLLM_CACHE_ROOT")
				require.Equal(t, "required", envVarsToMap(runtime.Env)[commonconsts.EnvKvTransferEnforcement])
				require.Equal(t, "nats://user:4222", envVarsToMap(runtime.Env)["NATS_SERVER"])
				require.Equal(t, "nats://frontend:4222", envVarsToMap(frontend.Env)["NATS_SERVER"])
				if origin == currentOrigin {
					require.Equal(t, slices.Concat(graphEnv, engineEnv), engine.Env)
					require.Len(t, envVarsToMap(runtime.Env), len(runtime.Env))
					require.Len(t, envVarsToMap(frontend.Env), len(frontend.Env))
					runtimeSuffix := slices.Concat(graphEnv, runtimeEnv[:len(runtimeEnv)-1])
					var authored []corev1.EnvVar
					for _, env := range runtime.Env {
						for _, input := range runtimeSuffix {
							if env.Name == input.Name {
								authored = append(authored, env)
							}
						}
					}
					require.Equal(t, runtimeSuffix, authored)
					require.Equal(t, frontendEnv, frontend.Env[len(frontend.Env)-len(frontendEnv):])
					continue
				}
				require.Equal(t, []corev1.EnvVar{
					{Name: "A_CACHE", Value: "$(VLLM_CACHE_ROOT)"},
					{Name: "A_GRAPH", Value: "$(Z_GRAPH)"},
					{Name: "VLLM_CACHE_ROOT", Value: "$(VLLM_CACHE_ROOT)/custom"},
					{Name: "Z_GRAPH", Value: "graph"},
					{Name: "VLLM_CACHE_ROOT", Value: "/cache"},
				}, engine.Env)
				for _, container := range []corev1.Container{runtime, frontend} {
					require.True(t, sort.SliceIsSorted(container.Env, func(i, j int) bool { return container.Env[i].Name < container.Env[j].Name }))
					require.Len(t, envVarsToMap(container.Env), len(container.Env), "legacy env must have unique names")
				}
			}
		})
	}
}

func TestNativeSidecarRendering(t *testing.T) {
	for _, componentType := range []v1beta1.ComponentType{v1beta1.ComponentTypeWorker, v1beta1.ComponentTypePrefill, v1beta1.ComponentTypeDecode} {
		t.Run(string(componentType), func(t *testing.T) {
			t.Log("Configure independent engine, native runtime, and regular frontend containers")
			engine := corev1.Container{
				Name: commonconsts.MainContainerName, Image: "vllm/vllm-openai:latest", Command: []string{"vllm-rs"}, Args: []string{"serve", "model"},
				Resources: corev1.ResourceRequirements{Limits: corev1.ResourceList{"nvidia.com/gpu": resource.MustParse("1")}},
				Env:       []corev1.EnvVar{{Name: "GLOBAL", Value: "engine"}},
			}
			dgd := &v1beta1.DynamoGraphDeployment{Name: "test", Namespace: "test", Spec: v1beta1.DynamoGraphDeploymentSpec{
				Env:          []corev1.EnvVar{{Name: "GLOBAL", Value: "default"}, {Name: "SHARED", Value: "value"}},
				Experimental: &v1beta1.DynamoGraphDeploymentExperimentalSpec{KvTransferPolicy: &v1beta1.KvTransferPolicy{LabelKey: "topology.example/zone", Domain: "zone", Enforcement: "required"}},
			}}
			component := &v1beta1.DynamoComponentDeploymentSharedSpec{
				ComponentName: "worker", ComponentType: componentType, FrontendSidecar: new("frontend"),
				CompilationCache: &v1beta1.CompilationCacheConfig{PVCName: "cache", MountPath: "/cache"},
				PodTemplate: &corev1.PodTemplateSpec{Annotations: map[string]string{commonconsts.KubeAnnotationDynamoKubeDiscoveryMode: "container"}, Labels: map[string]string{commonconsts.KubeLabelDynamoWorkerHash: "abc123"}, Spec: corev1.PodSpec{
					Containers: []corev1.Container{engine, {Name: "frontend", Image: "frontend:1.5.0", Env: []corev1.EnvVar{{Name: "ETCD_ENDPOINTS", Value: "frontend-etcd:2379"}}}},
					InitContainers: []corev1.Container{{Name: "setup", Image: "setup:latest"}, {
						Name: "runtime", Image: "runtime:1.5.0", RestartPolicy: ptr.To(corev1.ContainerRestartPolicyAlways),
						Env:          []corev1.EnvVar{{Name: "GLOBAL", Value: "runtime"}, {Name: "NATS_TLS_CA_CERT_PATH", Value: "/runtime/ca.crt"}, {Name: commonconsts.EnvKvTransferEnforcement, Value: "preferred"}},
						StartupProbe: &corev1.Probe{Exec: &corev1.ExecAction{Command: []string{"true"}}},
					}},
				}},
			}
			original := component.DeepCopy()
			config := &configv1alpha1.OperatorConfiguration{}
			config.Infrastructure.NATSAddress = "nats://nats:4222"
			config.Infrastructure.ETCDAddress = "http://etcd:2379"
			config.Infrastructure.TCPTLSCertPath = "/certs/tls.crt"
			config.Infrastructure.NATSTLSCAPath = "/certs/ca.crt"
			secrets := &nativeSidecarSecretsRetriever{}

			t.Log("Render with graph defaults and verify runtime ownership without mutating the source")
			pod, err := GeneratePodSpecForComponent(component, BackendFrameworkVLLM, secrets, dgd, RoleMain, 1, config, commonconsts.MultinodeDeploymentTypeGrove, "worker", nil, staticContainerGPUCount(1))
			require.NoError(t, err)
			require.Equal(t, original, component)
			runtime := pod.InitContainers[1]
			require.Equal(t, original.PodTemplate.Spec.InitContainers[0], pod.InitContainers[0])
			require.Equal(t, "runtime", runtime.Name)
			require.Nil(t, runtime.Command)
			require.Nil(t, runtime.StartupProbe.HTTPGet)
			require.Equal(t, []string{"true"}, runtime.StartupProbe.Exec.Command)
			require.Equal(t, "/health", runtime.ReadinessProbe.HTTPGet.Path)
			require.Len(t, runtime.Ports, 1)
			require.Equal(t, "system", runtime.Ports[0].Name)
			env := envVarsToMap(runtime.Env)
			require.Equal(t, "runtime", env["CONTAINER_NAME"])
			require.Equal(t, "nats://nats:4222", env["NATS_SERVER"])
			require.Equal(t, "http://etcd:2379", env["ETCD_ENDPOINTS"])
			require.Equal(t, "/certs/tls.crt", env["DYN_TCP_TLS_CERT_PATH"])
			require.Equal(t, "/runtime/ca.crt", env["NATS_TLS_CA_CERT_PATH"])
			require.ElementsMatch(t, []string{"vllm/vllm-openai:latest", "frontend:1.5.0", "setup:latest", "runtime:1.5.0"}, secrets.images)
			require.Equal(t, []corev1.LocalObjectReference{{Name: "runtime-pull-secret"}}, pod.ImagePullSecrets)
			require.Equal(t, string(componentType), env[commonconsts.DynamoComponentEnvVar])
			require.Equal(t, "runtime", env["GLOBAL"])
			require.Equal(t, "value", env["SHARED"])
			require.Equal(t, "abc123", env[commonconsts.DynamoNamespaceWorkerSuffixEnvVar])
			require.Equal(t, "required", env[commonconsts.EnvKvTransferEnforcement])
			for _, key := range []string{"DYN_SYSTEM_USE_ENDPOINT_HEALTH_STATUS", "DYN_HEALTH_CHECK_ENABLED", "NIXL_TELEMETRY_ENABLE", "DYN_FORWARDPASS_METRIC_PORT"} {
				require.NotContains(t, env, key)
			}
			require.Contains(t, runtime.VolumeMounts, TopologyLabelVolumeMount())
			require.Empty(t, runtime.Resources)

			t.Log("Engine resources and launch stay intact, with only global env and engine cache/shm mounts added")
			main := pod.Containers[0]
			require.Equal(t, engine.Command, main.Command)
			require.Equal(t, engine.Args, main.Args)
			require.Equal(t, engine.Resources, main.Resources)
			require.Nil(t, main.StartupProbe)
			require.Nil(t, main.LivenessProbe)
			require.Nil(t, main.ReadinessProbe)
			require.Empty(t, main.Ports)
			require.Equal(t, "engine", envVarsToMap(main.Env)["GLOBAL"])
			require.NotContains(t, envVarsToMap(main.Env), commonconsts.DynamoNamespaceEnvVar)
			for _, name := range []string{"NATS_SERVER", "ETCD_ENDPOINTS", "DYN_TCP_TLS_CERT_PATH", "NATS_TLS_CA_CERT_PATH"} {
				require.NotContains(t, envVarsToMap(main.Env), name)
			}
			require.NotContains(t, main.VolumeMounts, TopologyLabelVolumeMount())
			require.GreaterOrEqual(t, len(main.VolumeMounts), 2)
			require.Equal(t, "frontend", pod.Containers[1].Name)
			require.NotNil(t, pod.Containers[1].ReadinessProbe)
			require.Equal(t, "frontend", envVarsToMap(pod.Containers[1].Env)["CONTAINER_NAME"])
			frontendEnv := envVarsToMap(pod.Containers[1].Env)
			require.Equal(t, "nats://nats:4222", frontendEnv["NATS_SERVER"])
			require.Equal(t, "frontend-etcd:2379", frontendEnv["ETCD_ENDPOINTS"])
			require.Equal(t, "/certs/tls.crt", frontendEnv["DYN_TCP_TLS_CERT_PATH"])
			require.Equal(t, "/certs/ca.crt", frontendEnv["NATS_TLS_CA_CERT_PATH"])

			t.Log("Materialize DCDs and retain sidecar selection, global env, and topology")
			dgd.Spec.BackendFramework = string(BackendFrameworkVLLM)
			dgd.Spec.Components = []v1beta1.DynamoComponentDeploymentSharedSpec{*component}
			children, err := GenerateDynamoComponentsDeployments(dgd, nil, nil, RollingUpdateContext{})
			require.NoError(t, err)
			require.Len(t, children, 1)
			for _, child := range children {
				childRuntime := GetDynamoContainer(&child.Spec.DynamoComponentDeploymentSharedSpec)
				require.Equal(t, "value", envVarsToMap(childRuntime.Env)["SHARED"])
				require.Equal(t, "required", envVarsToMap(childRuntime.Env)[commonconsts.EnvKvTransferEnforcement])
				require.Contains(t, childRuntime.VolumeMounts, TopologyLabelVolumeMount())
			}

			t.Log("Runtime version resolution uses the sidecar image, independently of the engine tag")
			require.Equal(t, "1.5.0", resolvedRuntimeVersionForHash(component))
			component.PodTemplate.Spec.InitContainers[1].Image = "runtime:1.6.0"
			require.Equal(t, "1.6.0", resolvedRuntimeVersionForHash(component))
		})
	}
}

func TestGenerateBasePodSpecRejectsInvalidDynamoSidecar(t *testing.T) {
	cases := []struct {
		name          string
		componentType v1beta1.ComponentType
		restartPolicy *corev1.ContainerRestartPolicy
		multinode     *v1beta1.MultinodeSpec
		wantErrors    field.ErrorList
	}{
		{
			name: "frontend with runtime init container", componentType: v1beta1.ComponentTypeFrontend,
			restartPolicy: ptr.To(corev1.ContainerRestartPolicyAlways),
			wantErrors:    field.ErrorList{field.Forbidden(field.NewPath("spec", "podTemplate", "spec", "initContainers").Index(0).Child("name"), "is supported only for worker, prefill, decode, and LPX components")},
		},
		{
			name: "runtime without restartPolicy Always", componentType: v1beta1.ComponentTypeWorker,
			wantErrors: field.ErrorList{field.Invalid(field.NewPath("spec", "podTemplate", "spec", "initContainers").Index(0).Child("restartPolicy"), corev1.ContainerRestartPolicy(""), `must be Always for component "worker" with a runtime init container`)},
		},
		{
			name: "LPX runtime without restartPolicy Always", componentType: v1beta1.ComponentTypeLPX,
			wantErrors: field.ErrorList{field.Invalid(field.NewPath("spec", "podTemplate", "spec", "initContainers").Index(0).Child("restartPolicy"), corev1.ContainerRestartPolicy(""), `must be Always for component "worker" with a runtime init container`)},
		},
		{
			name: "multinode worker without role templates", componentType: v1beta1.ComponentTypeWorker,
			restartPolicy: ptr.To(corev1.ContainerRestartPolicyAlways), multinode: &v1beta1.MultinodeSpec{NodeCount: 2},
			wantErrors: field.ErrorList{field.Required(field.NewPath("spec", "roles"), "multinode sidecars require complete leader and worker podTemplates")},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Log("Construct a stored component that has not passed current admission")
			component := &v1beta1.DynamoComponentDeploymentSharedSpec{
				ComponentName: "worker", ComponentType: tc.componentType, Multinode: tc.multinode,
				PodTemplate: &corev1.PodTemplateSpec{Spec: corev1.PodSpec{
					Containers:     []corev1.Container{{Name: commonconsts.MainContainerName, Image: "engine:1.6.0"}},
					InitContainers: []corev1.Container{{Name: "runtime", Image: "runtime:1.6.0", RestartPolicy: tc.restartPolicy}},
				}},
			}
			original := component.DeepCopy()

			t.Log("Reject rendering with the same typed field errors as admission")
			pod, err := GenerateBasePodSpec(component, BackendFrameworkVLLM, nil, "test", "test", RoleMain, 1, &configv1alpha1.OperatorConfiguration{}, commonconsts.MultinodeDeploymentTypeGrove, "worker", nil, staticContainerGPUCount(0))
			require.Equal(t, tc.wantErrors.ToAggregate(), err)
			require.Nil(t, pod)
			require.Equal(t, original, component)
		})
	}
}

func TestRuntimeContainerModeTransitions(t *testing.T) {
	for _, mode := range []string{"native", "renamed", "removed", "regular"} {
		t.Run(mode, func(t *testing.T) {
			t.Log("Build a native sidecar component with a versioned main image")
			dgd := betaDGDWithRuntimeVersion(t, "runtime:1.5.0", "")
			component := &dgd.Spec.Components[0]
			component.PodTemplate.Spec.InitContainers = []corev1.Container{{Name: "runtime", Image: "runtime:1.6.0", RestartPolicy: ptr.To(corev1.ContainerRestartPolicyAlways)}}
			nativeHash := mustComputeBetaDGDWorkersSpecHash(t, dgd)

			t.Log("Change the runtime location and derive mode from the resulting pod template")
			switch mode {
			case "renamed":
				component.PodTemplate.Spec.InitContainers[0].Name = "setup"
			case "removed":
				component.PodTemplate.Spec.InitContainers = nil
			case "regular":
				component.PodTemplate.Spec.InitContainers = nil
				component.PodTemplate.Spec.Containers = append(component.PodTemplate.Spec.Containers, corev1.Container{Name: "runtime", Image: "helper:latest"})
			}
			original := dgd.DeepCopy()
			pod, err := GeneratePodSpecForComponent(component, BackendFrameworkVLLM, nil, dgd, RoleMain, 1, &configv1alpha1.OperatorConfiguration{}, commonconsts.MultinodeDeploymentTypeGrove, "worker", nil, staticContainerGPUCount(0))
			require.NoError(t, err)

			t.Log("Check injection target, resolved version, rollout hash, and input immutability")
			if mode == "native" {
				require.Equal(t, "runtime", GetDynamoContainer(component).Name)
				require.Equal(t, "1.6.0", resolvedRuntimeVersionForHash(component))
				require.Equal(t, "true", envVarsToMap(pod.InitContainers[0].Env)["DYN_SYSTEM_ENABLED"])
				require.NotContains(t, envVarsToMap(pod.Containers[0].Env), "DYN_SYSTEM_ENABLED")
				require.Equal(t, nativeHash, mustComputeBetaDGDWorkersSpecHash(t, dgd))
			} else {
				require.Nil(t, GetDynamoSidecar(component))
				require.Equal(t, commonconsts.MainContainerName, GetDynamoContainer(component).Name)
				require.Equal(t, "1.5.0", resolvedRuntimeVersionForHash(component))
				require.Equal(t, "true", envVarsToMap(pod.Containers[0].Env)["DYN_SYSTEM_ENABLED"])
				require.Equal(t, component.PodTemplate.Spec.InitContainers, pod.InitContainers)
				require.NotEqual(t, nativeHash, mustComputeBetaDGDWorkersSpecHash(t, dgd))
				if mode == "regular" {
					require.Equal(t, component.PodTemplate.Spec.Containers[1], pod.Containers[1])
				}
			}
			require.Equal(t, original, dgd)
		})
	}
}

// nativeSidecarSecretsRetriever records every image lookup and only grants the runtime image a secret.
type nativeSidecarSecretsRetriever struct{ images []string }

func (r *nativeSidecarSecretsRetriever) GetSecrets(namespace, image string) ([]string, error) {
	r.images = append(r.images, image)
	if image == "runtime:1.5.0" {
		return []string{"runtime-pull-secret"}, nil
	}
	return nil, nil
}

func TestCombinedWorkerCompilationCacheEnvironmentOrder(t *testing.T) {
	const currentOrigin = "1.8.0"

	for _, origin := range []string{currentOrigin, "1.7.0", "1.6.0", "1.5.0", ""} {
		t.Run("origin="+origin, func(t *testing.T) {
			t.Log("Configure a combined worker that references and overrides the cache default")
			component := &v1beta1.DynamoComponentDeploymentSharedSpec{
				ComponentName: "worker", ComponentType: v1beta1.ComponentTypeWorker,
				CompilationCache: &v1beta1.CompilationCacheConfig{PVCName: "cache", MountPath: "/cache"},
				PodTemplate: &corev1.PodTemplateSpec{
					Annotations: map[string]string{commonconsts.KubeAnnotationDynamoOperatorOriginVersion: origin},
					Spec: corev1.PodSpec{Containers: []corev1.Container{{
						Name: commonconsts.MainContainerName, Image: "runtime:1.6.0",
						Env: []corev1.EnvVar{
							{Name: "A_CACHE", Value: "$(VLLM_CACHE_ROOT)"},
							{Name: "VLLM_CACHE_ROOT", Value: "$(VLLM_CACHE_ROOT)/custom"},
							{Name: "VLLM_USE_V1", Value: "1"},
						},
					}}},
				},
			}

			t.Log("Render the full backend path and check cache injection relative to user entries")
			pod, err := GenerateBasePodSpec(component, BackendFrameworkVLLM, nil, "test", "test", RoleMain, 1, &configv1alpha1.OperatorConfiguration{}, commonconsts.MultinodeDeploymentTypeGrove, "worker", nil, staticContainerGPUCount(0))
			require.NoError(t, err)
			var cacheEnv []corev1.EnvVar
			for _, env := range pod.Containers[0].Env {
				if env.Name == "A_CACHE" || env.Name == "VLLM_CACHE_ROOT" || env.Name == "VLLM_USE_V1" {
					cacheEnv = append(cacheEnv, env)
				}
			}
			want := []corev1.EnvVar{
				{Name: "A_CACHE", Value: "$(VLLM_CACHE_ROOT)"},
				{Name: "VLLM_CACHE_ROOT", Value: "$(VLLM_CACHE_ROOT)/custom"},
				{Name: "VLLM_USE_V1", Value: "1"},
				{Name: "VLLM_CACHE_ROOT", Value: "/cache"},
			}
			if origin == currentOrigin {
				want = want[:3]
			}
			require.Equal(t, want, cacheEnv)
			require.Equal(t, want[len(want)-1], pod.Containers[0].Env[len(pod.Containers[0].Env)-1])
		})
	}
}

// multinodeSidecarBackend describes how one native engine authors its explicit
// multinode roles. args returns the launch for role; workerRuntime selects the
// layout where every node serves requests or publishes KV events.
type multinodeSidecarBackend struct {
	framework        BackendFramework
	engineImage      string
	command          []string
	args             func(role Role, workerRuntime bool) []string
	engineEnv        []corev1.EnvVar
	sidecarCommand   []string
	compilationCache *v1beta1.CompilationCacheConfig
	// leaderStartsAfterWorkers reports the provider startup order the operator keeps
	// for the backend: TensorRT-LLM leaders launch MPI over SSH into running workers.
	leaderStartsAfterWorkers bool
}

// multinodeSidecarBackends lists the engines whose native multinode roles the
// operator admits, with the launch shape of their shipped examples.
func multinodeSidecarBackends() []multinodeSidecarBackend {
	return []multinodeSidecarBackend{
		{
			framework:      BackendFrameworkSGLang,
			engineImage:    "engine:custom",
			command:        []string{"python3", "-m", "sglang.launch_server"},
			engineEnv:      []corev1.EnvVar{{Name: "NIXL_TELEMETRY_ENABLE", Value: "y"}, {Name: "NIXL_TELEMETRY_EXPORTER", Value: "prometheus"}},
			sidecarCommand: []string{"dynamo-sglang-sidecar"},
			args: func(_ Role, workerRuntime bool) []string {
				args := []string{"--model-path", "model", "--tp-size", "2", "--kv-events-config", `{"publisher":"zmq"}`, "--nnodes", "2", "--node-rank", "$(DYNAMO_RANK)", "--dist-init-addr", "$(DYNAMO_LEADER_ADDRESS):29500"}
				if workerRuntime {
					args = append(args, "--enable-dp-attention", "--dp-size", "2")
				}
				return args
			},
		},
		{
			framework:        BackendFrameworkVLLM,
			engineImage:      "vllm/vllm-openai:custom",
			command:          []string{"vllm"},
			engineEnv:        []corev1.EnvVar{{Name: "VLLM_USE_RUST_FRONTEND", Value: "1"}, {Name: "VLLM_ENGINE_READY_TIMEOUT_S", Value: "1800"}},
			sidecarCommand:   []string{"dynamo-vllm-sidecar"},
			compilationCache: &v1beta1.CompilationCacheConfig{PVCName: "cache", MountPath: "/cache"},
			args: func(role Role, workerRuntime bool) []string {
				// Hybrid-LB data parallelism passes the same flags on every node; vLLM derives the start rank.
				if workerRuntime {
					return []string{"serve", "model", "--grpc-port", "30001", "--data-parallel-hybrid-lb", "--data-parallel-size", "4", "--data-parallel-size-local", "2", "--nnodes", "2", "--node-rank", "$(DYNAMO_RANK)", "--data-parallel-address", "$(DYNAMO_LEADER_ADDRESS)"}
				}

				// Multiprocessing TP serves on the leader and runs a headless engine on the worker.
				args := []string{"serve", "model", "--grpc-port", "30001"}
				if role == RoleWorker {
					args = []string{"serve", "model", "--headless"}
				}
				return append(args, "--tensor-parallel-size", "2", "--distributed-executor-backend", "mp", "--nnodes", "2", "--node-rank", "$(DYNAMO_RANK)", "--master-addr", "$(DYNAMO_LEADER_ADDRESS)", "--master-port", "29500", "--distributed-timeout-seconds", "1800")
			},
		},
		{
			framework:                BackendFrameworkTRTLLM,
			engineImage:              "nvcr.io/nvidia/tensorrt-llm/release:custom",
			command:                  []string{"/bin/bash", "-c"},
			engineEnv:                []corev1.EnvVar{{Name: "OMPI_ALLOW_RUN_AS_ROOT", Value: "1"}, {Name: "OMPI_ALLOW_RUN_AS_ROOT_CONFIRM", Value: "1"}},
			sidecarCommand:           []string{"dynamo-trtllm-sidecar"},
			leaderStartsAfterWorkers: true,
			args: func(role Role, _ bool) []string {
				// The leader launches every MPI rank over SSH and serves OpenEngine; the worker
				// only runs sshd. Attention DP adds a node-local relay sidecar, not launch flags.
				if role == RoleWorker {
					return []string{"exec /usr/sbin/sshd -D -e -o PermitUserEnvironment=yes"}
				}
				return []string{`mpirun -n 2 -H "$DYNAMO_LEADER_ADDRESS:1,${DYNAMO_LEADER_ADDRESS/-ldr-0./-wkr-0.}:1" bash -c 'trtllm-llmapi-launch trtllm-serve model --grpc --grpc-protocol openengine --host 0.0.0.0 --port 30001'`}
			},
		},
	}
}

// sidecarRoleTemplate authors one complete native role for backend. The leader
// and a workerRuntime worker declare the runtime sidecar; engineProbesAndPorts
// adds engine probes and a NIXL port to main.
func sidecarRoleTemplate(backend multinodeSidecarBackend, role Role, workerRuntime, engineProbesAndPorts bool) *corev1.PodTemplateSpec {
	engine := corev1.Container{
		Name: "main", Image: backend.engineImage, Command: backend.command, Args: backend.args(role, workerRuntime),
		Env: append([]corev1.EnvVar(nil), backend.engineEnv...),
	}
	if engineProbesAndPorts {
		engine.Ports = []corev1.ContainerPort{{Name: commonconsts.DynamoNixlPortName, ContainerPort: int32(commonconsts.DynamoNixlPort)}}
		engine.StartupProbe = &corev1.Probe{TCPSocket: &corev1.TCPSocketAction{Port: intstr.FromInt32(30001)}, FailureThreshold: 30}
		engine.ReadinessProbe = &corev1.Probe{TCPSocket: &corev1.TCPSocketAction{Port: intstr.FromInt32(30001)}}
		engine.LivenessProbe = &corev1.Probe{Exec: &corev1.ExecAction{Command: []string{"check-engine"}}}
	}
	template := &corev1.PodTemplateSpec{
		Annotations: map[string]string{commonconsts.KubeAnnotationDynamoOperatorOriginVersion: "1.6.0", commonconsts.KubeAnnotationDynamoKubeDiscoveryMode: "container"},
		Labels:      map[string]string{commonconsts.KubeLabelDynamoWorkerHash: "generation"},
		Spec: corev1.PodSpec{
			Containers:     []corev1.Container{engine},
			InitContainers: []corev1.Container{{Name: "setup", Image: "setup:latest"}},
		},
	}
	if role == RoleLeader || workerRuntime {
		template.Spec.InitContainers = append(template.Spec.InitContainers, corev1.Container{
			Name: "runtime", Image: "runtime:1.6.0", RestartPolicy: ptr.To(corev1.ContainerRestartPolicyAlways),
			Command: backend.sidecarCommand, Args: []string{"--grpc-endpoint", "127.0.0.1:30001"},
		})
	}
	return template
}

func TestMultinodeSidecarRendering(t *testing.T) {
	for _, backend := range multinodeSidecarBackends() {
		for _, provider := range []commonconsts.MultinodeDeploymentType{commonconsts.MultinodeDeploymentTypeGrove, commonconsts.MultinodeDeploymentTypeLWS} {
			for _, roleTemplates := range []bool{false, true} {
				for _, workerRuntime := range []bool{false, true} {
					// Without a worker template the leader always declares runtime, so a
					// worker runtime only matters when the backend's launch depends on it.
					if !roleTemplates && workerRuntime && slices.Equal(backend.args(RoleLeader, true), backend.args(RoleLeader, false)) {
						continue
					}
					for _, engineProbesAndPorts := range []bool{true, false} {
						for _, componentType := range []v1beta1.ComponentType{v1beta1.ComponentTypeWorker, v1beta1.ComponentTypePrefill, v1beta1.ComponentTypeDecode} {
							t.Run(fmt.Sprintf("%s/%s/roles=%t/worker-runtime=%t/engine-probes-and-ports=%t/%s", backend.framework, provider, roleTemplates, workerRuntime, engineProbesAndPorts, componentType), func(t *testing.T) {
								t.Log("Author the shipped launch flags in the templates; the operator must not inject or rewrite any of them")
								component := &v1beta1.DynamoComponentDeploymentSharedSpec{
									ComponentName: "engine", ComponentType: componentType,
									Multinode:        &v1beta1.MultinodeSpec{NodeCount: 2},
									CompilationCache: backend.compilationCache.DeepCopy(),
								}
								if roleTemplates {
									for _, role := range []Role{RoleLeader, RoleWorker} {
										component.Roles = append(component.Roles, v1beta1.ComponentRoleSpec{Name: string(role), PodTemplate: sidecarRoleTemplate(backend, role, workerRuntime, engineProbesAndPorts)})
									}
								} else {
									component.PodTemplate = sidecarRoleTemplate(backend, RoleLeader, workerRuntime, engineProbesAndPorts)
								}
								original := component.DeepCopy()
								config := &configv1alpha1.OperatorConfiguration{
									Infrastructure: configv1alpha1.InfrastructureConfiguration{NATSAddress: "nats://nats:4222", ETCDAddress: "http://etcd:2379"},
									MPI:            configv1alpha1.MPIConfiguration{SSHSecretName: "mpi-run-ssh-secret"},
								}

								if !roleTemplates {
									t.Log("Reject shared native-sidecar templates before rendering either role")
									for _, role := range []Role{RoleLeader, RoleWorker} {
										pod, err := GenerateBasePodSpec(component, backend.framework, nil, "graph", "ns", role, 2, config, provider, "engine", nil, staticContainerGPUCount(1))
										require.ErrorContains(t, err, "spec.roles: Required value: multinode sidecars require complete leader and worker podTemplates")
										require.Nil(t, pod)
										dcd := &v1beta1.DynamoComponentDeployment{Spec: v1beta1.DynamoComponentDeploymentSpec{DynamoComponentDeploymentSharedSpec: *component.DeepCopy(), BackendFramework: string(backend.framework)}}
										resolvedBackend, err := GetBackendFrameworkFromDynamoComponent(dcd)
										require.NoError(t, err)
										_, err = GenerateBasePodSpec(dcd.Spec.DynamoComponentDeploymentSharedSpec.DeepCopy(), resolvedBackend, nil, dcd.Name, dcd.Namespace, role, dcd.Spec.GetNumberOfNodes(), config, provider, GetDCDComponentName(dcd), nil, staticContainerGPUCount(1))
										require.ErrorContains(t, err, "require complete leader and worker podTemplates")
										_, err = buildCliqueForRole(cliqueParams{component: component, backendFramework: backend.framework, r: ServiceRole{Role: role}})
										require.ErrorContains(t, err, "require complete leader and worker podTemplates")
									}
									require.Equal(t, original, component)
									return
								}

								if provider == commonconsts.MultinodeDeploymentTypeGrove {
									t.Log("Render the complete Grove group from a 1.6.0-origin DGD and keep the backend's startup order")
									dgd := &v1beta1.DynamoGraphDeployment{
										Name: "graph", Namespace: "ns",
										Annotations: map[string]string{commonconsts.KubeAnnotationDynamoOperatorOriginVersion: "1.6.0"},
										Spec:        v1beta1.DynamoGraphDeploymentSpec{BackendFramework: string(backend.framework), Components: []v1beta1.DynamoComponentDeploymentSharedSpec{*component.DeepCopy()}},
									}
									pcs, err := GenerateGrovePodCliqueSet(t.Context(), dgd, nil, &configv1alpha1.OperatorConfiguration{}, &controller_common.RuntimeConfig{}, nil, nil, nil, nil, false, nil)
									require.NoError(t, err)
									require.Len(t, pcs.Spec.Template.Cliques, 2)

									t.Log("Rendering the same group without backendFramework is admitted and keeps no startup order")
									unsetDGD := dgd.DeepCopy()
									unsetDGD.Spec.BackendFramework = ""
									unset, err := GenerateGrovePodCliqueSet(t.Context(), unsetDGD, nil, &configv1alpha1.OperatorConfiguration{}, &controller_common.RuntimeConfig{}, nil, nil, nil, nil, false, nil)
									require.NoError(t, err)
									require.Len(t, unset.Spec.Template.Cliques, 2)
									for i, clique := range pcs.Spec.Template.Cliques {
										require.Empty(t, unset.Spec.Template.Cliques[i].Spec.StartsAfter)
										if backend.leaderStartsAfterWorkers && strings.HasSuffix(clique.Name, "-"+commonconsts.GroveRoleSuffixLeader) {
											require.Len(t, clique.Spec.StartsAfter, 1)
											require.True(t, strings.HasSuffix(clique.Spec.StartsAfter[0], "-"+commonconsts.GroveRoleSuffixWorker), clique.Spec.StartsAfter[0])
										} else {
											require.Empty(t, clique.Spec.StartsAfter)
										}
										env := envVarsToMap(clique.Spec.PodSpec.Containers[0].Env)
										require.NotContains(t, env, "DYN_SYSTEM_ENABLED")
										require.Contains(t, env, commonconsts.DynamoRankEnvVar)
										require.Contains(t, env, commonconsts.DynamoLeaderAddressEnvVar)
										count := 2
										if strings.HasSuffix(clique.Name, "-wkr") && !workerRuntime {
											count = 1
										}
										require.Len(t, clique.Spec.PodSpec.InitContainers, count)
										for _, init := range clique.Spec.PodSpec.InitContainers {
											require.NotEqual(t, "wait-for-leader-mp", init.Name)
										}
									}
								}

								t.Log("Render both roles through the common and DCD provider entry points")
								for _, role := range []Role{RoleLeader, RoleWorker} {
									pod, err := GenerateBasePodSpec(component, backend.framework, nil, "graph", "ns", role, 2, config, provider, "engine", nil, staticContainerGPUCount(1))
									require.NoError(t, err)
									dcd := &v1beta1.DynamoComponentDeployment{Name: "graph", Namespace: "ns", Spec: v1beta1.DynamoComponentDeploymentSpec{DynamoComponentDeploymentSharedSpec: *component.DeepCopy(), BackendFramework: string(backend.framework)}}
									originalDCD := dcd.DeepCopy()
									resolvedBackend, err := GetBackendFrameworkFromDynamoComponent(dcd)
									require.NoError(t, err)

									t.Log("Copy the DCD component before rendering its authored role")
									childPod, err := GenerateBasePodSpec(dcd.Spec.DynamoComponentDeploymentSharedSpec.DeepCopy(), resolvedBackend, nil, dcd.Name, dcd.Namespace, role, dcd.Spec.GetNumberOfNodes(), config, provider, GetDCDComponentName(dcd), nil, staticContainerGPUCount(1))
									require.NoError(t, err)
									require.Equal(t, originalDCD, dcd)
									authored, err := EffectiveComponentForRole(original, role)
									require.NoError(t, err)
									main := GetMainContainer(authored)
									for _, rendered := range []*corev1.PodSpec{pod, childPod} {
										engine := rendered.Containers[0]
										env := envVarsToMap(engine.Env)
										require.Equal(t, backend.engineImage, engine.Image)
										require.Equal(t, main.Command, engine.Command)
										require.Equal(t, main.Args, engine.Args)
										for _, authoredEnv := range backend.engineEnv {
											require.Equal(t, authoredEnv.Value, env[authoredEnv.Name])
										}
										require.NotContains(t, env, "DYN_SYSTEM_ENABLED")
										require.NotContains(t, env, "NATS_SERVER")
										require.NotContains(t, env, commonconsts.VLLMNixlSideChannelHostEnvVar)
										// The integrated TensorRT-LLM hook would add this variable and the MPI key mount.
										require.NotContains(t, env, "OMPI_MCA_orte_keep_fqdn_hostnames")
										for _, mount := range engine.VolumeMounts {
											require.NotEqual(t, "/ssh-pk", mount.MountPath)
										}
										require.Contains(t, env, commonconsts.DynamoRankEnvVar)
										require.Contains(t, env, commonconsts.DynamoLeaderAddressEnvVar)
										if backend.compilationCache != nil {
											require.Equal(t, backend.compilationCache.MountPath, env["VLLM_CACHE_ROOT"])
										} else {
											require.NotContains(t, env, "VLLM_CACHE_ROOT")
										}
										require.Equal(t, main.StartupProbe, engine.StartupProbe)
										require.Equal(t, main.ReadinessProbe, engine.ReadinessProbe)
										require.Equal(t, main.LivenessProbe, engine.LivenessProbe)
										require.Equal(t, main.Ports, engine.Ports)
										for _, volume := range rendered.Volumes {
											require.NotEqual(t, waitLeaderVolumeName, volume.Name)
											require.NotEqual(t, config.MPI.SSHSecretName, volume.Name)
										}
										for _, init := range rendered.InitContainers {
											require.NotEqual(t, "wait-for-leader-mp", init.Name)
										}
										if role == RoleLeader || workerRuntime {
											require.Len(t, rendered.InitContainers, 2)
											runtime := rendered.InitContainers[1]
											runtimeEnv := envVarsToMap(runtime.Env)
											require.Equal(t, "runtime", runtimeEnv["CONTAINER_NAME"])
											require.Contains(t, runtimeEnv, commonconsts.DynamoRankEnvVar)
											require.Contains(t, runtimeEnv, commonconsts.DynamoLeaderAddressEnvVar)
											require.Equal(t, "nats://nats:4222", runtimeEnv["NATS_SERVER"])
											require.Equal(t, "generation", runtimeEnv[commonconsts.DynamoNamespaceWorkerSuffixEnvVar])
											require.NotContains(t, runtimeEnv, "VLLM_CACHE_ROOT")
											require.NotNil(t, runtime.ReadinessProbe)
										} else {
											require.Len(t, rendered.InitContainers, 1)
											require.Equal(t, "setup", rendered.InitContainers[0].Name)
										}
									}
								}
								require.Equal(t, original, component)
							})
						}
					}
				}
			}
		}
	}
}

func TestSGLangComponentTemplateCompatibility(t *testing.T) {
	cases := []struct {
		name    string
		sidecar bool
		origin  string
	}{
		{name: "combined runtime with topology aliases", origin: "1.6.0"},
		{name: "combined runtime with legacy topology", origin: "1.5.0"},
		{name: "single-node native sidecar", sidecar: true, origin: "1.6.0"},
	}
	for _, tc := range cases {
		for _, provider := range []commonconsts.MultinodeDeploymentType{commonconsts.MultinodeDeploymentTypeGrove, commonconsts.MultinodeDeploymentTypeLWS} {
			t.Run(fmt.Sprintf("%s/%s", tc.name, provider), func(t *testing.T) {
				t.Log("Author a shared template for the existing combined or single-node runtime mode")
				component := &v1beta1.DynamoComponentDeploymentSharedSpec{
					ComponentName: "engine", ComponentType: v1beta1.ComponentTypeWorker,
					Multinode: &v1beta1.MultinodeSpec{NodeCount: 2},
					PodTemplate: &corev1.PodTemplateSpec{
						Annotations: map[string]string{commonconsts.KubeAnnotationDynamoOperatorOriginVersion: tc.origin},
						Spec:        corev1.PodSpec{Containers: []corev1.Container{{Name: "main", Image: "runtime:1.6.0", Command: []string{"python3", "-m", "dynamo.sglang"}, Args: []string{"--model-path", "model"}}}},
					},
				}
				roles := []Role{RoleLeader, RoleWorker}
				nodes := int32(2)
				if tc.sidecar {
					component.Multinode = nil
					component.PodTemplate.Spec.Containers[0].Image = "engine:custom"
					component.PodTemplate.Spec.Containers[0].Command[2] = "sglang.launch_server"
					component.PodTemplate.Spec.InitContainers = []corev1.Container{{Name: "runtime", Image: "runtime:1.6.0", RestartPolicy: ptr.To(corev1.ContainerRestartPolicyAlways)}}
					roles, nodes = []Role{RoleMain}, 1
				}
				original := component.DeepCopy()

				t.Log("Render without requiring role templates and preserve the existing launch contract")
				for _, role := range roles {
					pod, err := GenerateBasePodSpec(component, BackendFrameworkSGLang, nil, "graph", "ns", role, nodes, &configv1alpha1.OperatorConfiguration{}, provider, "engine", &MockSimpleDeployer{}, staticContainerGPUCount(1))
					require.NoError(t, err)
					main := pod.Containers[0]
					require.Equal(t, original.PodTemplate.Spec.Containers[0].Command, main.Command)
					if tc.sidecar {
						require.Equal(t, original.PodTemplate.Spec.Containers[0].Args, main.Args)
						require.NotContains(t, envVarsToMap(main.Env), "DYN_SYSTEM_ENABLED")
						require.Equal(t, "true", envVarsToMap(pod.InitContainers[0].Env)["DYN_SYSTEM_ENABLED"])
						continue
					}
					address, rank := "$(DYNAMO_LEADER_ADDRESS):29500", "$(DYNAMO_RANK)"
					if tc.origin == "1.5.0" {
						address, rank = "leader.example.com:29500", "1"
						if role == RoleLeader {
							rank = "0"
						}
					}
					require.Equal(t, []string{"--model-path", "model", "--dist-init-addr", address, "--nnodes", "2", "--node-rank", rank}, main.Args)
					require.Empty(t, pod.InitContainers)
				}
				require.Equal(t, original, component)
			})
		}
	}
}

func TestMultinodeSidecarRequiresBothRoleTemplates(t *testing.T) {
	cases := []struct {
		name         string
		omitRole     Role
		omitTemplate Role
		reverseRoles bool
	}{
		{name: "complete roles"},
		{name: "complete roles in reverse order", reverseRoles: true},
		{name: "missing leader", omitRole: RoleLeader},
		{name: "missing worker", omitRole: RoleWorker},
		{name: "missing leader template", omitTemplate: RoleLeader},
		{name: "missing worker template", omitTemplate: RoleWorker},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Log("Author role templates with a runtime on every present Pod template")
			component := &v1beta1.DynamoComponentDeploymentSharedSpec{
				ComponentName: "engine", ComponentType: v1beta1.ComponentTypeWorker,
				Multinode: &v1beta1.MultinodeSpec{NodeCount: 2},
			}
			roles := []Role{RoleLeader, RoleWorker}
			if tc.reverseRoles {
				roles = []Role{RoleWorker, RoleLeader}
			}
			for _, role := range roles {
				if role == tc.omitRole {
					continue
				}
				spec := v1beta1.ComponentRoleSpec{Name: string(role)}
				if role != tc.omitTemplate {
					spec.PodTemplate = &corev1.PodTemplateSpec{Spec: corev1.PodSpec{
						Containers:     []corev1.Container{{Name: "main", Image: "engine:custom", Command: []string{"/launch.sh"}}},
						InitContainers: []corev1.Container{{Name: "runtime", Image: "runtime:1.6.0", RestartPolicy: ptr.To(corev1.ContainerRestartPolicyAlways)}},
					}}
				}
				component.Roles = append(component.Roles, spec)
			}
			original := component.DeepCopy()

			t.Log("Require both role templates directly in sidecar validation and when rendering without webhook admission")
			complete := tc.omitRole == "" && tc.omitTemplate == ""
			require.Equal(t, complete, HasCompleteMultinodeRolePodTemplates(component))
			errs := ValidateComponentSidecarConfiguration(component, field.NewPath("spec"))
			if complete {
				require.Empty(t, errs)
			} else {
				require.Equal(t, field.ErrorList{field.Required(field.NewPath("spec", "roles"), "multinode sidecars require complete leader and worker podTemplates")}, errs)
			}
			for _, backend := range []BackendFramework{BackendFrameworkSGLang, BackendFrameworkVLLM, BackendFrameworkTRTLLM} {
				for _, provider := range []commonconsts.MultinodeDeploymentType{commonconsts.MultinodeDeploymentTypeGrove, commonconsts.MultinodeDeploymentTypeLWS} {
					for _, role := range []Role{RoleLeader, RoleWorker} {
						pod, err := GenerateBasePodSpec(component, backend, nil, "graph", "ns", role, 2, &configv1alpha1.OperatorConfiguration{}, provider, "engine", nil, staticContainerGPUCount(1))
						if complete {
							require.NoError(t, err)
							require.NotNil(t, pod)
						} else {
							require.ErrorContains(t, err, "spec.roles: Required value: multinode sidecars require complete leader and worker podTemplates")
							require.Nil(t, pod)
						}
					}
				}
			}
			require.Equal(t, original, component)
		})
	}
}

// runtimeContextDefaults observes the context passed through the production defaults interface.
type runtimeContextDefaults struct {
	ComponentDefaults
	context ComponentContext
}

func (d *runtimeContextDefaults) GetBasePodSpec(context ComponentContext) (corev1.PodSpec, error) {
	d.context = context
	return d.ComponentDefaults.GetBasePodSpec(context)
}

func TestRenderedRuntimeVersionSource(t *testing.T) {
	cases := []struct {
		name          string
		role          Role
		nativeSidecar bool
		runtimeImage  string
		override      string
		wantVersion   string
	}{
		{name: "combined runtime", role: RoleMain, wantVersion: "2.0.0"},
		{name: "single-node sidecar", role: RoleMain, nativeSidecar: true, runtimeImage: "runtime:1.6.0", wantVersion: "1.6.0"},
		{name: "multinode leader sidecar", role: RoleLeader, nativeSidecar: true, runtimeImage: "runtime:1.6.0", wantVersion: "1.6.0"},
		{name: "multinode worker sidecar", role: RoleWorker, nativeSidecar: true, runtimeImage: "runtime:1.7.0", wantVersion: "1.7.0"},
		{name: "compute-only worker", role: RoleWorker, nativeSidecar: true},
		{name: "sidecar override", role: RoleMain, nativeSidecar: true, runtimeImage: "runtime:1.6.0", override: "1.8.0", wantVersion: "1.8.0"},
		{name: "unknown sidecar version", role: RoleMain, nativeSidecar: true, runtimeImage: "runtime:latest"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Log("Author the selected Pod template with distinct engine and Dynamo images")
			component := &v1beta1.DynamoComponentDeploymentSharedSpec{
				ComponentName: "engine", ComponentType: v1beta1.ComponentTypeWorker,
				RuntimeVersionOverride: tc.override,
				PodTemplate: &corev1.PodTemplateSpec{Spec: corev1.PodSpec{
					Containers: []corev1.Container{{Name: commonconsts.MainContainerName, Image: "main:2.0.0"}},
				}},
			}
			if tc.runtimeImage != "" {
				component.PodTemplate.Spec.InitContainers = []corev1.Container{{
					Name: commonconsts.RuntimeContainerName, Image: tc.runtimeImage,
					RestartPolicy: ptr.To(corev1.ContainerRestartPolicyAlways),
				}}
			}
			nodes := int32(1)
			if tc.role != RoleMain {
				nodes = 2
				component.Multinode = &v1beta1.MultinodeSpec{NodeCount: nodes}
			}

			t.Log("Render through the production defaults interface and inspect its resolved runtime version")
			defaults := &runtimeContextDefaults{ComponentDefaults: NewWorkerDefaults()}
			_, err := generateBasePodSpecWithDefaultsAndOwnership(
				component, BackendFrameworkNoop, nil, "graph", "ns", tc.role, nodes,
				&configv1alpha1.OperatorConfiguration{}, commonconsts.MultinodeDeploymentTypeGrove,
				"engine", nil, defaults, roleLaunchOwnedByPodTemplate, tc.nativeSidecar, staticContainerGPUCount(0), nil,
			)
			require.NoError(t, err)
			if tc.wantVersion == "" {
				require.Nil(t, defaults.context.RuntimeVersion)
			} else {
				require.NotNil(t, defaults.context.RuntimeVersion)
				require.Equal(t, tc.wantVersion, defaults.context.RuntimeVersion.String())
			}
		})
	}
}

func TestNativeRoleRuntimeVersionsAndKVTransferPolicy(t *testing.T) {
	t.Log("Author TP roles whose worker runs only a native engine")
	component := &v1beta1.DynamoComponentDeploymentSharedSpec{
		ComponentName: "worker", ComponentType: v1beta1.ComponentTypeWorker,
		Multinode: &v1beta1.MultinodeSpec{NodeCount: 2},
		Roles: []v1beta1.ComponentRoleSpec{
			{Name: "leader", PodTemplate: &corev1.PodTemplateSpec{Spec: corev1.PodSpec{
				Containers:     []corev1.Container{{Name: "main", Image: "sglang:0.5.22"}},
				InitContainers: []corev1.Container{{Name: "runtime", Image: "runtime:1.6.0", RestartPolicy: ptr.To(corev1.ContainerRestartPolicyAlways)}},
			}}},
			{Name: "worker", PodTemplate: &corev1.PodTemplateSpec{Spec: corev1.PodSpec{
				Containers: []corev1.Container{{Name: "main", Image: "sglang:0.5.22"}},
			}}},
		},
	}

	t.Log("Runtime compatibility excludes the native worker image")
	require.Equal(t, map[string]string{"leader": "1.6.0"}, resolvedRoleRuntimeVersionsForHash(component))
	component.Roles[1].PodTemplate.Spec.Containers[0].Image = "sglang:0.5.23"
	require.Equal(t, map[string]string{"leader": "1.6.0"}, resolvedRoleRuntimeVersionsForHash(component))

	t.Log("KV transfer policy belongs to runtime and does not create a worker runtime")
	originalWorker := component.Roles[1].PodTemplate.DeepCopy()
	applyKvTransferPolicyToWorkerComponent(component, &v1beta1.KvTransferPolicy{LabelKey: "topology.kubernetes.io/zone"}, nil, true, nil)
	require.Equal(t, originalWorker.Spec, component.Roles[1].PodTemplate.Spec)
	require.Empty(t, component.Roles[0].PodTemplate.Spec.Containers[0].Env)
	require.NotEmpty(t, component.Roles[0].PodTemplate.Spec.InitContainers[0].Env)
	require.NotEmpty(t, component.Roles[0].PodTemplate.Spec.Volumes)
}

func TestSidecarFailoverWeightServerRendering(t *testing.T) {
	backend := multinodeSidecarBackends()[0]
	tests := []struct {
		name      string
		nodeCount int32
		// The cliques of rank 0 first: weight server, then engines.
		wantCliques []string
	}{
		{name: "single node", nodeCount: 1, wantCliques: []string{"engine-gms-0", "engine"}},
		{name: "multinode role templates", nodeCount: 2, wantCliques: []string{"engine-gms-0", "engine-ldr", "engine-gms-1", "engine-wkr-1"}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Log("Declare the engine's own weight server beside main in every template")
			withWeightServer := func(role Role) *corev1.PodTemplateSpec {
				template := sidecarRoleTemplate(backend, role, true, true)
				template.Spec.Containers[0].Resources.Limits = corev1.ResourceList{"nvidia.com/gpu": resource.MustParse("2")}
				template.Spec.Containers = append(template.Spec.Containers, corev1.Container{
					Name: "weights", Image: backend.engineImage, Command: []string{"serve-weights"},
					StartupProbe: &corev1.Probe{Exec: &corev1.ExecAction{Command: []string{"weights-ready"}}},
				})
				return template
			}
			component := v1beta1.DynamoComponentDeploymentSharedSpec{
				ComponentName: "engine", ComponentType: v1beta1.ComponentTypeWorker,
				Experimental: &v1beta1.ExperimentalSpec{Failover: &v1beta1.FailoverSpec{
					Mode: v1beta1.GMSModeInterPod, NumShadows: 1, WeightServerContainer: "weights",
				}},
			}
			if tt.nodeCount > 1 {
				component.Multinode = &v1beta1.MultinodeSpec{NodeCount: tt.nodeCount}
				for _, role := range []Role{RoleLeader, RoleWorker} {
					component.Roles = append(component.Roles, v1beta1.ComponentRoleSpec{Name: string(role), PodTemplate: withWeightServer(role)})
				}
			} else {
				component.PodTemplate = withWeightServer(RoleLeader)
			}
			dgd := &v1beta1.DynamoGraphDeployment{
				Name: "graph", Namespace: "ns",
				Annotations: map[string]string{commonconsts.KubeAnnotationDynamoOperatorOriginVersion: "1.6.0"},
				Spec:        v1beta1.DynamoGraphDeploymentSpec{BackendFramework: string(backend.framework), Components: []v1beta1.DynamoComponentDeploymentSharedSpec{component}},
			}

			t.Log("Render one weight server Pod and one engine clique per rank")
			pcs, err := GenerateGrovePodCliqueSet(t.Context(), dgd, nil, &configv1alpha1.OperatorConfiguration{}, &controller_common.RuntimeConfig{}, nil, nil, nil, nil, false, nil)
			require.NoError(t, err)
			require.Len(t, pcs.Spec.Template.Cliques, len(tt.wantCliques))
			require.Len(t, pcs.Spec.Template.ResourceClaimTemplates, int(tt.nodeCount))
			require.Len(t, pcs.Spec.Template.PodCliqueScalingGroupConfigs, 1)
			require.Len(t, pcs.Spec.Template.PodCliqueScalingGroupConfigs[0].ResourceSharing, int(tt.nodeCount))

			lockPath := gmsSharedMountPath + "/" + gmsFailoverLockFile
			for i, clique := range pcs.Spec.Template.Cliques {
				require.Equal(t, tt.wantCliques[i], clique.Name)
				pod := clique.Spec.PodSpec
				runtime := findRuntimeInitContainer(&pod)
				require.Len(t, pod.Containers, 1)
				container := pod.Containers[0]
				require.Equal(t, gmsSharedMountPath, envVarsToMap(container.Env)[weightServerDirEnv])
				require.True(t, hasVolumeMountNamed(container.VolumeMounts, gmsSharedVolumeName))
				require.NotContains(t, container.Resources.Limits, corev1.ResourceName("nvidia.com/gpu"))

				if i%2 == 0 {
					t.Log("The weight server Pod runs the declared container alone and is not a failover engine")
					require.Equal(t, "weights", container.Name)
					require.Equal(t, []string{"serve-weights"}, container.Command)
					require.NotNil(t, container.StartupProbe)
					require.Nil(t, runtime)
					require.Equal(t, int32(1), clique.Spec.Replicas)
					require.NotContains(t, clique.Labels, commonconsts.KubeLabelDynamoFailoverEngineGroupMember)
					require.Empty(t, clique.Spec.StartsAfter)
					continue
				}

				t.Log("Engine Pods drop the weight server, start after it, and elect through the sidecar")
				require.Equal(t, commonconsts.MainContainerName, container.Name)
				require.Equal(t, int32(2), clique.Spec.Replicas)
				require.Equal(t, commonconsts.KubeLabelValueTrue, clique.Labels[commonconsts.KubeLabelDynamoFailoverEngineGroupMember])
				require.Equal(t, []string{tt.wantCliques[i-1]}, clique.Spec.StartsAfter)
				require.Equal(t, corev1.RestartPolicyNever, pod.RestartPolicy)
				require.NotNil(t, runtime)
				require.Equal(t, gmsPermFixInitName, pod.InitContainers[0].Name)
				runtimeEnv := envVarsToMap(runtime.Env)
				require.Contains(t, runtimeEnv, "ENGINE_ID")
				require.Equal(t, lockPath, runtimeEnv["FAILOVER_LOCK_PATH"])
				require.Equal(t, "notready", runtimeEnv["DYN_SYSTEM_STARTING_HEALTH_STATUS"])
				require.True(t, hasVolumeMountNamed(runtime.VolumeMounts, gmsSharedVolumeName))
			}
		})
	}
}
