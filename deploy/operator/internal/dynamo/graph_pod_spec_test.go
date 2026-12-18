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
	"context"
	"fmt"
	"reflect"
	"strconv"
	"testing"

	configv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/config/v1alpha1"
	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1alpha1"
	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	commonconsts "github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/controller_common"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dra"
	gmsruntime "github.com/ai-dynamo/dynamo/deploy/operator/internal/gms"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/secrets"
	"github.com/google/go-cmp/cmp"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	"k8s.io/apimachinery/pkg/util/intstr"
	"k8s.io/client-go/kubernetes/scheme"
	ptr "k8s.io/utils/ptr"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"
)

func TestGenerateBasePodSpec_Frontend(t *testing.T) {
	secretsRetriever := &mockSecretsRetriever{}
	controllerConfig := &configv1alpha1.OperatorConfiguration{}
	dynamoDeployment := &v1alpha1.DynamoGraphDeployment{
		Name:      "test-deployment",
		Namespace: "default",
	}

	tests := []struct {
		name             string
		component        *v1alpha1.DynamoComponentDeploymentSharedSpec
		backendFramework BackendFramework
		wantCommand      []string
		wantArgs         []string
		wantEnvVars      map[string]string
		wantErr          bool
		wantStartupProbe *corev1.Probe
	}{
		{
			name: "frontend with default command",
			component: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: commonconsts.ComponentTypeFrontend,
			},
			backendFramework: BackendFrameworkVLLM,
			wantCommand:      []string{"python3"},
			wantArgs:         []string{"-m", "dynamo.frontend"},
			wantEnvVars: map[string]string{
				"DYN_HTTP_PORT": fmt.Sprintf("%d", commonconsts.DynamoServicePort),
			},
		},
		{
			name: "frontend with runtime 1.6.0",
			component: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType:          commonconsts.ComponentTypeFrontend,
				Annotations:            map[string]string{commonconsts.KubeAnnotationDynamoOperatorOriginVersion: "1.7.0"},
				RuntimeVersionOverride: "1.6.0",
			},
			backendFramework: BackendFrameworkVLLM,
			wantCommand:      []string{"python3"},
			wantArgs:         []string{"-m", "dynamo.frontend"},
			wantStartupProbe: &corev1.Probe{
				HTTPGet: &corev1.HTTPGetAction{
					Path: "/live", Port: intstr.FromString("http"),
				},
				PeriodSeconds: 10, TimeoutSeconds: 1, FailureThreshold: 30,
			},
		},
		{
			name: "frontend with user startup probe",
			component: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType:          commonconsts.ComponentTypeFrontend,
				RuntimeVersionOverride: "1.6.0",
				ExtraPodSpec: &v1alpha1.ExtraPodSpec{
					MainContainer: &corev1.Container{
						Name: commonconsts.MainContainerName,
						StartupProbe: &corev1.Probe{
							TCPSocket:     &corev1.TCPSocketAction{Port: intstr.FromInt(8000)},
							PeriodSeconds: 5, TimeoutSeconds: 2, FailureThreshold: 90,
						},
					},
				},
			},
			backendFramework: BackendFrameworkVLLM,
			wantCommand:      []string{"python3"},
			wantArgs:         []string{"-m", "dynamo.frontend"},
			wantStartupProbe: &corev1.Probe{
				TCPSocket:     &corev1.TCPSocketAction{Port: intstr.FromInt(8000)},
				PeriodSeconds: 5, TimeoutSeconds: 2, FailureThreshold: 90,
			},
		},
		{
			name: "frontend with overriding env var",
			component: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				ServiceName:   "frontend",
				ComponentType: commonconsts.ComponentTypeFrontend,
				Envs: []corev1.EnvVar{
					{
						Name:  "DYN_HTTP_PORT",
						Value: "3000",
					},
				},
				ExtraPodSpec: &v1alpha1.ExtraPodSpec{MainContainer: &corev1.Container{
					Name:  commonconsts.MainContainerName,
					Ports: []corev1.ContainerPort{{Name: "metrics", ContainerPort: 9001, Protocol: corev1.ProtocolTCP}},
					Env:   []corev1.EnvVar{{Name: "POD_NAME", Value: "static-pod-name"}},
				}},
			},
			backendFramework: BackendFrameworkVLLM,
			wantCommand:      []string{"python3"},
			wantArgs:         []string{"-m", "dynamo.frontend"},
			wantEnvVars: map[string]string{
				"DYN_HTTP_PORT":           "3000",
				"POD_NAME":                "static-pod-name",
				"DYN_PARENT_DGD_K8S_NAME": "test-deployment",
			},
		},
		{
			name: "frontend with materialized appended args",
			component: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: commonconsts.ComponentTypeFrontend,
				ExtraPodSpec: &v1alpha1.ExtraPodSpec{
					MainContainer: &corev1.Container{
						Name:    commonconsts.MainContainerName,
						Command: []string{"python3"},
						Args:    []string{"-m", "dynamo.frontend", "--router-mode", "kv"},
					},
				},
			},
			backendFramework: BackendFrameworkVLLM,
			wantCommand:      []string{"python3"},
			wantArgs:         []string{"-m", "dynamo.frontend", "--router-mode", "kv"},
			wantEnvVars: map[string]string{
				"DYN_HTTP_PORT": fmt.Sprintf("%d", commonconsts.DynamoServicePort),
			},
		},
		{
			name: "frontend with authored command and nil args",
			component: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: commonconsts.ComponentTypeFrontend,
				ExtraPodSpec: &v1alpha1.ExtraPodSpec{
					MainContainer: &corev1.Container{
						Name:    commonconsts.MainContainerName,
						Command: []string{"python3", "-m", "dynamo.frontend"},
					},
				},
			},
			backendFramework: BackendFrameworkVLLM,
			wantCommand:      []string{"python3", "-m", "dynamo.frontend"},
			wantArgs:         nil,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Log("Convert and freeze the authored component, then render frontend defaults")
			component := betaComponent(t, tt.component)
			original := component.DeepCopy()
			podSpec, err := GenerateBasePodSpec(
				component,
				tt.backendFramework,
				secretsRetriever,
				dynamoDeployment.Name,
				dynamoDeployment.Namespace,
				RoleMain,
				1,
				controllerConfig,
				commonconsts.MultinodeDeploymentTypeGrove,
				"test-service",
				nil,                        // Use default deployer
				staticContainerGPUCount(0), // No GPUs needed by this test
			)

			if (err != nil) != tt.wantErr {
				t.Errorf("GenerateBasePodSpec() error = %v, wantErr %v", err, tt.wantErr)
				return
			}
			if tt.wantErr {
				return
			}
			t.Log("Preserve the authored input and replace authored ports without retaining generated ports")
			require.Len(t, podSpec.Containers, 1)
			require.Equal(t, original, component, "rendering must not mutate the authored pod template")
			if main := GetMainContainer(original); main != nil && main.Ports != nil {
				require.Equal(t, main.Ports, podSpec.Containers[0].Ports)
			}

			t.Log("Check the startup probe, command, and arguments")
			require.Equal(t, tt.wantStartupProbe, podSpec.Containers[0].StartupProbe)
			if !reflect.DeepEqual(podSpec.Containers[0].Command, tt.wantCommand) {
				t.Errorf("GenerateBasePodSpec() command = %v, want %v",
					podSpec.Containers[0].Command, tt.wantCommand)
			}
			if !reflect.DeepEqual(podSpec.Containers[0].Args, tt.wantArgs) {
				t.Errorf("GenerateBasePodSpec() args = %v, want %v",
					podSpec.Containers[0].Args, tt.wantArgs)
			}

			t.Log("Keep each expected environment value exactly once without a stale value source")
			envVars := make(map[string][]corev1.EnvVar)
			for _, env := range podSpec.Containers[0].Env {
				envVars[env.Name] = append(envVars[env.Name], env)
			}
			for k, v := range tt.wantEnvVars {
				require.Equal(t, []corev1.EnvVar{{Name: k, Value: v}}, envVars[k])
			}
		})
	}
}

func TestGenerateBasePodSpec_PlannerServiceAccount(t *testing.T) {
	secretsRetriever := &mockSecretsRetriever{}
	controllerConfig := &configv1alpha1.OperatorConfiguration{}

	tests := []struct {
		name               string
		component          *v1alpha1.DynamoComponentDeploymentSharedSpec
		expectedServiceAcc string
	}{
		{
			name: "Planner component should have planner service account",
			component: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: commonconsts.ComponentTypePlanner,
			},
			expectedServiceAcc: commonconsts.PlannerServiceAccountName,
		},
		{
			name: "Planner service account should not be set for non-planner components",
			component: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: commonconsts.ComponentTypeWorker,
			},
			expectedServiceAcc: "",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Log("Render the component with the planner service account defaults")
			podSpec, err := GenerateBasePodSpec(
				betaComponent(t, tt.component),
				BackendFrameworkSGLang,
				secretsRetriever,
				"test-deployment",
				"default",
				RoleMain,
				1,
				controllerConfig,
				commonconsts.MultinodeDeploymentTypeGrove,
				"test-service",
				nil,                        // Use default deployer
				staticContainerGPUCount(0), // No GPUs needed by this test
			)

			t.Log("Check rendering succeeds and the service account matches the component type")
			if err != nil {
				t.Errorf("GenerateBasePodSpec() error = %v", err)
				return
			}

			if podSpec.ServiceAccountName != tt.expectedServiceAcc {
				t.Errorf("GenerateBasePodSpec() serviceAccountName = %v, want %v",
					podSpec.ServiceAccountName, tt.expectedServiceAcc)
			}
		})
	}
}

func TestGenerateBasePodSpec_InitContainerPullSecrets(t *testing.T) {
	cases := []struct {
		name      string
		mainImage string
		explicit  []corev1.LocalObjectReference
		expected  []corev1.LocalObjectReference
	}{
		{name: "distinct registries follow container order", mainImage: "main.example/frontend:v1", expected: []corev1.LocalObjectReference{{Name: "main-pull-secret"}, {Name: "init-pull-secret"}}},
		{name: "private init image", mainImage: "public.example/frontend:v1", expected: []corev1.LocalObjectReference{{Name: "init-pull-secret"}}},
		{name: "shared registry is deduplicated", mainImage: "init.example/frontend:v1", expected: []corev1.LocalObjectReference{{Name: "init-pull-secret"}}},
		{name: "explicit credentials preserved", mainImage: "public.example/frontend:v1", explicit: []corev1.LocalObjectReference{{Name: "explicit-secret"}}, expected: []corev1.LocalObjectReference{{Name: "explicit-secret"}, {Name: "init-pull-secret"}}},
		{name: "explicit credential is deduplicated", mainImage: "public.example/frontend:v1", explicit: []corev1.LocalObjectReference{{Name: "init-pull-secret"}}, expected: []corev1.LocalObjectReference{{Name: "init-pull-secret"}}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Log("Index credentials for distinct main and initialization image registries")
			credential := &corev1.Secret{
				Name: "init-pull-secret", Namespace: "default",
				Type: corev1.SecretTypeDockerConfigJson,
				Data: map[string][]byte{corev1.DockerConfigJsonKey: []byte(`{"auths":{"init.example":{}}}`)},
			}
			mainCredential := &corev1.Secret{
				Name: "main-pull-secret", Namespace: "default",
				Type: corev1.SecretTypeDockerConfigJson,
				Data: map[string][]byte{corev1.DockerConfigJsonKey: []byte(`{"auths":{"main.example":{}}}`)},
			}
			reader := fake.NewClientBuilder().WithScheme(scheme.Scheme).WithObjects(credential, mainCredential).Build()
			index := secrets.NewDockerSecretIndexer(reader, "default")
			require.NoError(t, index.RefreshIndex(t.Context()))

			t.Log("Render a component with a private init container and the requested discovery policy")
			component := &v1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: commonconsts.ComponentTypeFrontend,
				ExtraPodSpec: &v1alpha1.ExtraPodSpec{
					MainContainer: &corev1.Container{Image: tc.mainImage},
					PodSpec: &corev1.PodSpec{
						InitContainers:   []corev1.Container{{Name: "prepare", Image: "init.example/prepare:v1"}},
						ImagePullSecrets: tc.explicit,
					},
				},
			}
			renderedComponent := betaComponent(t, component)
			original := renderedComponent.DeepCopy()
			pod, err := GenerateBasePodSpec(
				renderedComponent, BackendFrameworkNoop, index,
				"test-deployment", "default", RoleMain, 1,
				&configv1alpha1.OperatorConfiguration{}, commonconsts.MultinodeDeploymentTypeGrove,
				"test-service", nil, staticContainerGPUCount(0),
			)
			require.NoError(t, err)

			t.Log("Verify discovery, stable ordering, deduplication, and preservation of the input component")
			require.Len(t, pod.InitContainers, 1)
			require.Equal(t, "init.example/prepare:v1", pod.InitContainers[0].Image)
			require.Equal(t, tc.expected, pod.ImagePullSecrets)
			require.Equal(t, original, renderedComponent)
		})
	}
}

func TestGenerateBasePodSpec_EmptyMainContainerPortsOverrideWorkerDefaults(t *testing.T) {
	t.Log("Render a worker with an explicitly empty ports list")
	podSpec, err := GenerateBasePodSpec(
		&v1beta1.DynamoComponentDeploymentSharedSpec{
			ComponentName: "worker",
			ComponentType: v1beta1.ComponentTypeWorker,
			PodTemplate: &corev1.PodTemplateSpec{
				Spec: corev1.PodSpec{
					Containers: []corev1.Container{
						{
							Name:  commonconsts.MainContainerName,
							Ports: []corev1.ContainerPort{},
						},
					},
				},
			},
		},
		BackendFrameworkVLLM,
		&mockSecretsRetriever{},
		"test-deployment",
		"default",
		RoleMain,
		1,
		&configv1alpha1.OperatorConfiguration{},
		commonconsts.MultinodeDeploymentTypeGrove,
		"worker",
		nil,
		staticContainerGPUCount(0),
	)

	t.Log("Check that the empty authored ports list replaces worker defaults")
	require.NoError(t, err)
	require.NotEmpty(t, podSpec.Containers)
	require.Empty(t, podSpec.Containers[0].Ports)
}

func TestGenerateBasePodSpec_LegacyEPPAuthoredCommandPreservesDefaultArgs(t *testing.T) {
	t.Log("Render a legacy EPP with an authored command and no arguments")
	podSpec, err := GenerateBasePodSpec(
		&v1beta1.DynamoComponentDeploymentSharedSpec{
			ComponentName: "epp",
			ComponentType: v1beta1.ComponentTypeEPP,
			EPPConfig: &v1beta1.EPPConfig{
				ConfigMapRef: &corev1.ConfigMapKeySelector{
					Name: "epp-config",
					Key:  "epp-config.yaml",
				},
			},
			PodTemplate: &corev1.PodTemplateSpec{
				Spec: corev1.PodSpec{
					Containers: []corev1.Container{
						{
							Name:    commonconsts.MainContainerName,
							Command: []string{"/epp"},
						},
					},
				},
			},
		},
		BackendFrameworkNoop,
		&mockSecretsRetriever{},
		"test-deployment",
		"default",
		RoleMain,
		1,
		&configv1alpha1.OperatorConfiguration{},
		commonconsts.MultinodeDeploymentTypeGrove,
		"epp",
		nil,
		staticContainerGPUCount(0),
	)

	t.Log("Check that the authored command keeps the generated legacy EPP launch arguments")
	require.NoError(t, err)
	require.NotEmpty(t, podSpec.Containers)
	require.Equal(t, []string{"/epp"}, podSpec.Containers[0].Command)
	require.Equal(t, []string{
		"--pool-name", "test-deployment-pool",
		"--pool-namespace", "default",
		"--pool-group", "inference.networking.k8s.io",
		"-v", "4",
		"--zap-encoder", "json",
		"--grpc-port", "9002",
		"--grpc-health-port", "9003",
		"--config-file", "/etc/epp/epp-config-dynamo.yaml",
	}, podSpec.Containers[0].Args)
}

func TestGenerateBasePodSpec_DisableImagePullSecretDiscovery(t *testing.T) {
	tests := []struct {
		name                     string
		component                *v1alpha1.DynamoComponentDeploymentSharedSpec
		secretsRetriever         SecretsRetriever
		expectedImagePullSecrets []corev1.LocalObjectReference
	}{
		{
			name: "disable docker secrets annotation set to true",
			component: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: commonconsts.ComponentTypeFrontend,
				Annotations: map[string]string{
					commonconsts.KubeAnnotationDisableImagePullSecretDiscovery: commonconsts.KubeLabelValueTrue,
				},
				ExtraPodSpec: &v1alpha1.ExtraPodSpec{
					MainContainer: &corev1.Container{
						Image: "test-registry/test-image:latest",
					},
				},
			},
			secretsRetriever:         &mockSecretsRetrieverWithSecrets{},
			expectedImagePullSecrets: nil, // Should be nil when disabled
		},
		{
			name: "disable docker secrets annotation set to false",
			component: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: commonconsts.ComponentTypeFrontend,
				Annotations: map[string]string{
					commonconsts.KubeAnnotationDisableImagePullSecretDiscovery: commonconsts.KubeLabelValueFalse,
				},
				ExtraPodSpec: &v1alpha1.ExtraPodSpec{
					MainContainer: &corev1.Container{
						Image: "test-registry/test-image:latest",
					},
				},
			},
			secretsRetriever: &mockSecretsRetrieverWithSecrets{},
			expectedImagePullSecrets: []corev1.LocalObjectReference{
				{Name: "test-docker-secret"},
			}, // Should be present when enabled
		},
		{
			name: "disable docker secrets annotation not set (default behavior)",
			component: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: commonconsts.ComponentTypeFrontend,
				ExtraPodSpec: &v1alpha1.ExtraPodSpec{
					MainContainer: &corev1.Container{
						Image: "test-registry/test-image:latest",
					},
				},
			},
			secretsRetriever: &mockSecretsRetrieverWithSecrets{},
			expectedImagePullSecrets: []corev1.LocalObjectReference{
				{Name: "test-docker-secret"},
			}, // Should be present by default
		},
		{
			name: "disable docker secrets annotation set to invalid value",
			component: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: commonconsts.ComponentTypeFrontend,
				Annotations: map[string]string{
					commonconsts.KubeAnnotationDisableImagePullSecretDiscovery: "invalid",
				},
				ExtraPodSpec: &v1alpha1.ExtraPodSpec{
					MainContainer: &corev1.Container{
						Image: "test-registry/test-image:latest",
					},
				},
			},
			secretsRetriever: &mockSecretsRetrieverWithSecrets{},
			expectedImagePullSecrets: []corev1.LocalObjectReference{
				{Name: "test-docker-secret"},
			}, // Should be present when annotation is not "true"
		},
		{
			name: "disable docker secrets but no secrets retriever",
			component: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: commonconsts.ComponentTypeFrontend,
				Annotations: map[string]string{
					commonconsts.KubeAnnotationDisableImagePullSecretDiscovery: commonconsts.KubeLabelValueFalse,
				},
				ExtraPodSpec: &v1alpha1.ExtraPodSpec{
					MainContainer: &corev1.Container{
						Image: "test-registry/test-image:latest",
					},
				},
			},
			secretsRetriever:         nil,
			expectedImagePullSecrets: nil, // Should be nil when no retriever
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			controllerConfig := &configv1alpha1.OperatorConfiguration{}

			t.Log("Render the component with the requested image pull secret discovery policy")
			podSpec, err := GenerateBasePodSpec(
				betaComponent(t, tt.component),
				BackendFrameworkNoop,
				tt.secretsRetriever,
				"test-deployment",
				"default",
				RoleMain,
				1,
				controllerConfig,
				commonconsts.MultinodeDeploymentTypeGrove,
				"test-service",
				nil,                        // Use default deployer
				staticContainerGPUCount(0), // No GPUs needed by this test
			)

			t.Log("Check rendering succeeds and the discovered image pull secrets match the policy")
			if err != nil {
				t.Errorf("GenerateBasePodSpec() error = %v", err)
				return
			}

			if !reflect.DeepEqual(podSpec.ImagePullSecrets, tt.expectedImagePullSecrets) {
				t.Errorf("GenerateBasePodSpec() ImagePullSecrets = %v, want %v",
					podSpec.ImagePullSecrets, tt.expectedImagePullSecrets)
			}
		})
	}
}

func TestGenerateBasePodSpec_DiscoverBackend(t *testing.T) {
	tests := []struct {
		name             string
		component        *v1alpha1.DynamoComponentDeploymentSharedSpec
		controllerConfig *configv1alpha1.OperatorConfiguration
		wantEnvVar       string
	}{
		{
			name: "Kubernetes discovery backend should set env var to kubernetes",
			component: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				Annotations: map[string]string{
					commonconsts.KubeAnnotationDynamoDiscoveryBackend: "kubernetes",
				},
			},
			controllerConfig: &configv1alpha1.OperatorConfiguration{},
			wantEnvVar:       "kubernetes",
		},
		{
			name: "Kubernetes discovery from controller config should set env var to kubernetes",
			component: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				Annotations: map[string]string{},
			},
			controllerConfig: &configv1alpha1.OperatorConfiguration{
				Discovery: configv1alpha1.DiscoveryConfiguration{
					Backend: "kubernetes",
				},
			},
			wantEnvVar: "kubernetes",
		},
		{
			name: "Etcd discovery backend annotation should not set env var",
			component: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				Annotations: map[string]string{
					commonconsts.KubeAnnotationDynamoDiscoveryBackend: "etcd",
				},
			},
			controllerConfig: &configv1alpha1.OperatorConfiguration{
				Discovery: configv1alpha1.DiscoveryConfiguration{
					Backend: "kubernetes",
				},
			},
			wantEnvVar: "", // etcd is the runtime default, no env var needed
		},
		{
			name: "Etcd discovery from controller config should not set env var",
			component: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				Annotations: map[string]string{},
			},
			controllerConfig: &configv1alpha1.OperatorConfiguration{
				Discovery: configv1alpha1.DiscoveryConfiguration{
					Backend: "etcd",
				},
			},
			wantEnvVar: "", // etcd is the runtime default, no env var needed
		},
		{
			name: "Empty discovery backend defaults to kubernetes",
			component: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				Annotations: map[string]string{
					commonconsts.KubeAnnotationDynamoDiscoveryBackend: "",
				},
			},
			controllerConfig: &configv1alpha1.OperatorConfiguration{
				Discovery: configv1alpha1.DiscoveryConfiguration{
					Backend: "",
				},
			},
			wantEnvVar: "kubernetes", // empty defaults to kubernetes
		},
		{
			name:             "Discovery backend not set defaults to kubernetes",
			component:        &v1alpha1.DynamoComponentDeploymentSharedSpec{},
			controllerConfig: &configv1alpha1.OperatorConfiguration{},
			wantEnvVar:       "kubernetes", // not set defaults to kubernetes
		},
	}
	secretsRetriever := &mockSecretsRetriever{}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Log("Render the component with the requested discovery backend")
			podSpec, err := GenerateBasePodSpec(
				betaComponent(t, tt.component),
				BackendFrameworkSGLang,
				secretsRetriever,
				"test-deployment",
				"default",
				RoleMain,
				1,
				tt.controllerConfig,
				commonconsts.MultinodeDeploymentTypeGrove,
				"test-service",
				nil,                        // Use default deployer
				staticContainerGPUCount(0), // No GPUs needed by this test
			)

			t.Log("Check rendering succeeds and the discovery backend environment value matches")
			if !assert.NoError(t, err) {
				return
			}
			if tt.wantEnvVar != "" {
				assert.Contains(t, podSpec.Containers[0].Env, corev1.EnvVar{Name: commonconsts.DynamoDiscoveryBackendEnvVar, Value: tt.wantEnvVar})
			} else {
				for _, env := range podSpec.Containers[0].Env {
					if env.Name == commonconsts.DynamoDiscoveryBackendEnvVar {
						t.Errorf("GenerateBasePodSpec() Discover backend env var should not be set, got %s", env.Value)
					}
				}
			}
		})
	}
}

func TestGenerateBasePodSpec_Worker(t *testing.T) {
	secretsRetriever := &mockSecretsRetriever{}
	controllerConfig := &configv1alpha1.OperatorConfiguration{}

	tests := []struct {
		name            string
		component       *v1alpha1.DynamoComponentDeploymentSharedSpec
		expectedPodSpec *corev1.PodSpec
	}{
		{
			name: "Worker component with DynamoNamespace set",
			component: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				Envs: []corev1.EnvVar{
					{Name: "ANOTHER_COMPONENTENV", Value: "true"},
				},
				ComponentType:   commonconsts.ComponentTypeWorker,
				DynamoNamespace: new("default-test-deployment"), // Namespace set by caller
				ExtraPodSpec: &v1alpha1.ExtraPodSpec{
					MainContainer: &corev1.Container{
						Image:   "test-image:1.5.0",
						Command: []string{"python3"},
						Args:    []string{"-m", "dynamo.worker"},
						Env: []corev1.EnvVar{
							{Name: "ANOTHER_CONTAINER_ENV", Value: "true"},
						},
					},
				},
			},
			expectedPodSpec: &corev1.PodSpec{
				Containers: []corev1.Container{
					{
						Name:    commonconsts.MainContainerName,
						Image:   "test-image:1.5.0",
						Command: []string{"python3"},
						Args:    []string{"-m", "dynamo.worker"},
						Env: []corev1.EnvVar{
							{Name: "ANOTHER_COMPONENTENV", Value: "true"},
							{Name: "ANOTHER_CONTAINER_ENV", Value: "true"},
							{Name: commonconsts.DynamoComponentEnvVar, Value: "worker"},
							{Name: commonconsts.DynamoDiscoveryBackendEnvVar, Value: "kubernetes"},
							{Name: "DYN_FORWARDPASS_METRIC_PORT", Value: "20380"},
							{Name: "DYN_HEALTH_CHECK_ENABLED", Value: "true"},
							{Name: commonconsts.DynamoNamespaceEnvVar, Value: "default-test-deployment"},
							{Name: "DYN_PARENT_DGD_K8S_NAME", Value: "test-deployment"},
							{Name: "DYN_PARENT_DGD_K8S_NAMESPACE", Value: "default"},
							{Name: "DYN_SYSTEM_ENABLED", Value: "true"},
							{Name: "DYN_SYSTEM_PORT", Value: "9090"},
							{Name: "DYN_SYSTEM_USE_ENDPOINT_HEALTH_STATUS", Value: "[\"generate\"]"},
							{Name: "NIXL_TELEMETRY_ENABLE", Value: "n"},
							{Name: "NIXL_TELEMETRY_EXPORTER", Value: "prometheus"},
							{Name: "NIXL_TELEMETRY_PROMETHEUS_PORT", Value: "19090"},
							{Name: "POD_NAME", ValueFrom: &corev1.EnvVarSource{
								FieldRef: &corev1.ObjectFieldSelector{
									FieldPath: "metadata.name",
								},
							}},
							{Name: "POD_NAMESPACE", ValueFrom: &corev1.EnvVarSource{
								FieldRef: &corev1.ObjectFieldSelector{
									FieldPath: "metadata.namespace",
								},
							}},
							{Name: "POD_UID", ValueFrom: &corev1.EnvVarSource{
								FieldRef: &corev1.ObjectFieldSelector{
									FieldPath: "metadata.uid",
								},
							}},
						},
						VolumeMounts: []corev1.VolumeMount{
							{
								Name:      "shared-memory",
								MountPath: "/dev/shm",
							},
						},
						LivenessProbe: &corev1.Probe{
							HTTPGet: &corev1.HTTPGetAction{
								Path: "/live",
								Port: intstr.FromString(commonconsts.DynamoSystemPortName),
							},
							PeriodSeconds:    5,
							TimeoutSeconds:   4,
							FailureThreshold: 3,
						},
						ReadinessProbe: &corev1.Probe{
							HTTPGet: &corev1.HTTPGetAction{
								Path: "/health",
								Port: intstr.FromString(commonconsts.DynamoSystemPortName),
							},
							PeriodSeconds:    10,
							TimeoutSeconds:   4,
							FailureThreshold: 3,
						},
						StartupProbe: &corev1.Probe{
							HTTPGet: &corev1.HTTPGetAction{
								Path: "/live",
								Port: intstr.FromString(commonconsts.DynamoSystemPortName),
							},
							PeriodSeconds:    10,
							TimeoutSeconds:   5,
							FailureThreshold: 720,
						},
						Ports: []corev1.ContainerPort{
							{
								Name:          commonconsts.DynamoSystemPortName,
								ContainerPort: int32(commonconsts.DynamoSystemPort),
								Protocol:      corev1.ProtocolTCP,
							},
							{
								Name:          commonconsts.DynamoNixlPortName,
								ContainerPort: int32(commonconsts.DynamoNixlPort),
								Protocol:      corev1.ProtocolTCP,
							},
						},
					},
				},
				RestartPolicy:                 corev1.RestartPolicyAlways,
				TerminationGracePeriodSeconds: new(int64(60)),
				SecurityContext: &corev1.PodSecurityContext{
					// Only fsGroup is injected by default for volume permissions
					FSGroup: ptr.To(int64(commonconsts.DefaultSecurityContextFSGroup)),
				},
				Volumes: []corev1.Volume{
					{
						Name: "shared-memory",
						EmptyDir: &corev1.EmptyDirVolumeSource{
							Medium:    corev1.StorageMediumMemory,
							SizeLimit: func() *resource.Quantity { q := resource.MustParse(commonconsts.DefaultSharedMemorySize); return &q }(),
						},
					},
				},
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Log("Render the worker with its authored launch settings and namespace")
			podSpec, err := GenerateBasePodSpec(
				betaComponent(t, tt.component),
				BackendFrameworkSGLang,
				secretsRetriever,
				"test-deployment",
				"default",
				RoleMain,
				1,
				controllerConfig,
				commonconsts.MultinodeDeploymentTypeGrove,
				"test-service",
				nil,                        // Use default deployer
				staticContainerGPUCount(0), // No GPUs needed by this test
			)

			t.Log("Check rendering succeeds and the entire worker pod matches the expected settings")
			if err != nil {
				t.Errorf("GenerateBasePodSpec() error = %v", err)
				return
			}

			diff := cmp.Diff(tt.expectedPodSpec, podSpec)
			if diff != "" {
				t.Errorf("GenerateBasePodSpec() podSpec = %v, want %v, diff = %v", podSpec, tt.expectedPodSpec, diff)
			}
		})
	}
}

func TestGenerateBasePodSpec_WorkerPreservesHealthCheckOverride(t *testing.T) {
	tests := []struct {
		name           string
		runtimeVersion string
		envValue       string
	}{
		{name: "disable for new runtime", runtimeVersion: "1.5.0", envValue: "false"},
		{name: "opt in for old runtime", runtimeVersion: "1.4.9", envValue: "true"},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Log("Set up the worker with a runtime version and an authored health check setting")
			component := betaComponent(t, &v1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType:   commonconsts.ComponentTypeWorker,
				DynamoNamespace: new("default-test-deployment"),
				ExtraPodSpec: &v1alpha1.ExtraPodSpec{
					MainContainer: &corev1.Container{
						Image: "test-image:" + tt.runtimeVersion,
						Env:   []corev1.EnvVar{{Name: "DYN_HEALTH_CHECK_ENABLED", Value: tt.envValue}},
					},
				},
			})

			t.Log("Render the worker with the authored health check setting")
			podSpec, err := GenerateBasePodSpec(
				component,
				BackendFrameworkSGLang,
				&mockSecretsRetriever{},
				"test-deployment",
				"default",
				RoleMain,
				1,
				&configv1alpha1.OperatorConfiguration{},
				commonconsts.MultinodeDeploymentTypeGrove,
				"test-service",
				nil,
				staticContainerGPUCount(0),
			)
			require.NoError(t, err)

			t.Log("Check that the authored health check value takes precedence over runtime defaults")
			for _, env := range podSpec.Containers[0].Env {
				if env.Name == "DYN_HEALTH_CHECK_ENABLED" {
					assert.Equal(t, tt.envValue, env.Value)
					return
				}
			}
			t.Fatal("expected DYN_HEALTH_CHECK_ENABLED in main container")
		})
	}
}

func TestGenerateBasePodSpec_WorkerPreservesLivenessProbeOverride(t *testing.T) {
	t.Log("configure a new runtime with a user-specified liveness failure threshold")
	component := betaComponent(t, &v1alpha1.DynamoComponentDeploymentSharedSpec{
		ComponentType:   commonconsts.ComponentTypeWorker,
		DynamoNamespace: new("default-test-deployment"),
		ExtraPodSpec: &v1alpha1.ExtraPodSpec{
			MainContainer: &corev1.Container{
				Image: "test-image:1.5.0",
				LivenessProbe: &corev1.Probe{
					FailureThreshold: 5,
				},
			},
		},
	})

	t.Log("render the worker pod specification")
	podSpec, err := GenerateBasePodSpec(
		component,
		BackendFrameworkSGLang,
		&mockSecretsRetriever{},
		"test-deployment",
		"default",
		RoleMain,
		1,
		&configv1alpha1.OperatorConfiguration{},
		commonconsts.MultinodeDeploymentTypeGrove,
		"test-service",
		nil,
		staticContainerGPUCount(0),
	)
	require.NoError(t, err)

	t.Log("verify the user-specified threshold takes precedence over the gated default")
	require.NotNil(t, podSpec.Containers[0].LivenessProbe)
	require.EqualValues(t, 5, podSpec.Containers[0].LivenessProbe.FailureThreshold)
}

func TestGenerateBasePodSpec_GPUMemoryServiceExtraClientContainers(t *testing.T) {
	t.Log("Set up intra-pod GMS with two declared extra clients")
	component := betaComponent(t, &v1alpha1.DynamoComponentDeploymentSharedSpec{
		ComponentType: commonconsts.ComponentTypeWorker,
		GPUMemoryService: &v1alpha1.GPUMemoryServiceSpec{
			Enabled:               true,
			Mode:                  v1alpha1.GMSModeIntraPod,
			ExtraClientContainers: []string{"gms-loader", "metrics-client"},
		},
		ExtraPodSpec: &v1alpha1.ExtraPodSpec{
			MainContainer: &corev1.Container{
				Resources: corev1.ResourceRequirements{
					Limits: corev1.ResourceList{
						corev1.ResourceName(commonconsts.KubeResourceGPUNvidia): resource.MustParse("1"),
					},
				},
			},
			PodSpec: &corev1.PodSpec{
				Containers: []corev1.Container{
					{Name: "gms-loader", Image: "loader:latest"},
					{Name: "metrics-client", Image: "metrics:latest"},
				},
			},
		},
	})

	t.Log("Render the pod specification")
	podSpec, err := GenerateBasePodSpec(
		component,
		BackendFrameworkVLLM,
		&mockSecretsRetriever{},
		"test-deployment",
		"default",
		RoleMain,
		1,
		&configv1alpha1.OperatorConfiguration{},
		commonconsts.MultinodeDeploymentTypeGrove,
		"worker",
		nil,
		staticContainerGPUCount(0),
	)

	require.NoError(t, err)

	t.Log("Verify every requested container is wired as a GMS client")
	server := findInitContainerByName(podSpec, gmsruntime.ServerContainerName)
	require.NotNil(t, server)
	assert.Empty(t, server.Args)
	var main *corev1.Container
	var loader *corev1.Container
	var metricsClient *corev1.Container
	for i := range podSpec.Containers {
		switch podSpec.Containers[i].Name {
		case commonconsts.MainContainerName:
			main = &podSpec.Containers[i]
		case "gms-loader":
			loader = &podSpec.Containers[i]
		case "metrics-client":
			metricsClient = &podSpec.Containers[i]
		}
	}
	require.NotNil(t, main)
	require.NotNil(t, loader)
	require.NotNil(t, metricsClient)

	assertGMSClientContainer(t, main)
	assertGMSClientContainer(t, loader)
	assertGMSClientContainer(t, metricsClient)
	_, hasV1 := envVarsToMap(main.Env)[gmsruntime.EnvUseV1]
	assert.False(t, hasV1)
}

func TestGenerateBasePodSpec_SnapshotUsesGMSV1(t *testing.T) {
	t.Log("Set up a checkpoint worker with intra-pod GMS")
	component := betaComponent(t, &v1alpha1.DynamoComponentDeploymentSharedSpec{
		ComponentType: commonconsts.ComponentTypeWorker,
		Checkpoint:    &v1alpha1.ServiceCheckpointConfig{Enabled: true},
		GPUMemoryService: &v1alpha1.GPUMemoryServiceSpec{
			Enabled: true,
			Mode:    v1alpha1.GMSModeIntraPod,
		},
		ExtraPodSpec: &v1alpha1.ExtraPodSpec{
			MainContainer: &corev1.Container{
				Command: []string{"python3"},
				Args:    []string{"-m", "dynamo.sglang", "--tp", "1"},
				Resources: corev1.ResourceRequirements{
					Limits: corev1.ResourceList{
						corev1.ResourceName(commonconsts.KubeResourceGPUNvidia): resource.MustParse("1"),
					},
				},
			},
		},
	})

	t.Log("Render the checkpoint worker with intra-pod GMS")
	podSpec, err := GenerateBasePodSpec(
		component, BackendFrameworkSGLang, &mockSecretsRetriever{},
		"test-deployment", "default", RoleMain, 1,
		&configv1alpha1.OperatorConfiguration{},
		commonconsts.MultinodeDeploymentTypeGrove, "worker",
		nil, staticContainerGPUCount(1),
	)
	require.NoError(t, err)

	t.Log("Check that both the worker and GMS server use V1")
	require.NotEmpty(t, podSpec.Containers)
	assert.Equal(t, "true", envVarsToMap(podSpec.Containers[0].Env)[gmsruntime.EnvUseV1])
	server := findInitContainerByName(podSpec, gmsruntime.ServerContainerName)
	require.NotNil(t, server)
	assert.Empty(t, server.Args)
	assert.Equal(t, "true", envVarsToMap(server.Env)[gmsruntime.EnvUseV1])
}

func TestGenerateBasePodSpec_MultiGPUSnapshotFailover(t *testing.T) {
	for _, backend := range []BackendFramework{BackendFrameworkVLLM, BackendFrameworkSGLang} {
		for _, origin := range []string{"", "1.8.0"} {
			t.Run(string(backend)+"/origin="+origin, func(t *testing.T) {
				t.Log("Declare a two-GPU checkpoint worker and retain its authored launch configuration")
				tpFlag := "--tensor-parallel-size"
				if backend == BackendFrameworkSGLang {
					tpFlag = "--tp"
				}
				component := &v1beta1.DynamoComponentDeploymentSharedSpec{
					ComponentType: v1beta1.ComponentTypeWorker,
					Experimental: &v1beta1.ExperimentalSpec{
						GPUMemoryService: &v1beta1.GPUMemoryServiceSpec{Mode: v1beta1.GMSModeIntraPod},
						Failover:         &v1beta1.FailoverSpec{Mode: v1beta1.GMSModeIntraPod},
						Checkpoint:       &v1beta1.ComponentCheckpointConfig{Enabled: true, StartupPolicy: v1beta1.CheckpointStartupPolicyWaitForCheckpoint},
					},
					PodTemplate: &corev1.PodTemplateSpec{Spec: corev1.PodSpec{Containers: []corev1.Container{{
						Name: "main", Image: "runtime:1.6.0", Command: []string{"python3", "-m", "dynamo." + string(backend)},
						Args:      []string{"--model", "Qwen/Qwen3-0.6B", tpFlag, "2"},
						Resources: corev1.ResourceRequirements{Limits: corev1.ResourceList{corev1.ResourceName(commonconsts.KubeResourceGPUNvidia): resource.MustParse("2")}},
					}}}},
				}
				if backend == BackendFrameworkVLLM {
					component.PodTemplate.Spec.Containers[0].Env = append(component.PodTemplate.Spec.Containers[0].Env,
						corev1.EnvVar{Name: "VLLM_NIXL_SIDE_CHANNEL_PORT", Value: "7000"},
						corev1.EnvVar{Name: "DYN_VLLM_KV_EVENT_PORT", Value: "21000"},
					)
				}
				if origin != "" {
					component.PodTemplate.Annotations = map[string]string{commonconsts.KubeAnnotationDynamoOperatorOriginVersion: origin}
					component.PodTemplate.Spec.Containers[0].Env = append(component.PodTemplate.Spec.Containers[0].Env,
						corev1.EnvVar{Name: "DYN_VLLM_GMS_SHADOW_MODE", Value: "authored"}, corev1.EnvVar{Name: "DYN_HEALTH_CHECK_ENABLED", Value: "authored"},
						corev1.EnvVar{Name: "DYN_SYSTEM_USE_ENDPOINT_HEALTH_STATUS", Value: "authored"}, corev1.EnvVar{Name: "GMS_SOCKET_DIR", Value: "/authored"},
						corev1.EnvVar{Name: "DYN_GMS_USE_V1", Value: "authored"}, corev1.EnvVar{Name: "ENGINE_ID", Value: "authored"}, corev1.EnvVar{Name: "CONTAINER_NAME", Value: "authored"},
						corev1.EnvVar{Name: "FAILOVER_LOCK_PATH", Value: "authored"}, corev1.EnvVar{Name: "DYN_SYSTEM_STARTING_HEALTH_STATUS", Value: "authored"},
						corev1.EnvVar{Name: "DYN_SYSTEM_PORT", Value: "authored"}, corev1.EnvVar{Name: "DYN_SYSTEM_ENABLED", Value: "authored"}, corev1.EnvVar{Name: "DYN_FORWARDPASS_METRIC_PORT", Value: "authored"},
						corev1.EnvVar{Name: "UNOWNED", ValueFrom: &corev1.EnvVarSource{SecretKeyRef: &corev1.SecretKeySelector{Name: "settings", Key: "value"}}})
				}
				original := component.DeepCopy()

				t.Log("Render the shared-GPU active/standby pair through the production backend")
				podSpec, err := GenerateBasePodSpec(component, backend, &mockSecretsRetriever{}, "test-deployment", "default", RoleMain, 1,
					&configv1alpha1.OperatorConfiguration{}, commonconsts.MultinodeDeploymentTypeGrove, "worker", nil, staticContainerGPUCount(2))
				require.NoError(t, err)
				require.Equal(t, original, component, "rendering must not mutate the DGD's launch configuration")
				require.Len(t, podSpec.Containers, 2)

				t.Log("Verify both whole rank groups share one allocation and use V1 election rather than cold shadows")
				server := findInitContainerByName(podSpec, gmsruntime.ServerContainerName)
				require.NotNil(t, server)
				assert.Equal(t, "true", envVarsToMap(server.Env)[gmsruntime.EnvUseV1])
				assert.Len(t, podSpec.ResourceClaims, 1)
				for i, engine := range podSpec.Containers {
					assert.Equal(t, fmt.Sprintf("engine-%d", i), engine.Name)
					assert.Equal(t, original.PodTemplate.Spec.Containers[0].Args, engine.Args)
					assert.Contains(t, engine.Resources.Claims, corev1.ResourceClaim{Name: dra.ClaimName})
					assert.NotContains(t, engine.Resources.Limits, corev1.ResourceName(commonconsts.KubeResourceGPUNvidia))
					env := envVarsToMap(engine.Env)
					assert.Equal(t, "true", env[gmsruntime.EnvUseV1])
					assert.NotContains(t, env, "DYN_VLLM_GMS_SHADOW_MODE")
					assert.Equal(t, "/gms-intrapod-control/failover.lock", env["FAILOVER_LOCK_PATH"])
					assert.Equal(t, strconv.Itoa(i), env["ENGINE_ID"])
					assert.Equal(t, strconv.Itoa(commonconsts.DynamoSystemPort+i), env["DYN_SYSTEM_PORT"])
					if origin != "" {
						assert.NotContains(t, env, "DYN_SYSTEM_USE_ENDPOINT_HEALTH_STATUS")
						assert.NotContains(t, env, "DYN_HEALTH_CHECK_ENABLED")
						assert.Equal(t, "/gms-intrapod-control", env["GMS_SOCKET_DIR"])
						assert.Equal(t, engine.Name, env["CONTAINER_NAME"])
						assert.Equal(t, "notready", env["DYN_SYSTEM_STARTING_HEALTH_STATUS"])
						assert.Equal(t, "true", env["DYN_SYSTEM_ENABLED"])
						assert.Equal(t, strconv.Itoa(commonconsts.DynamoFPMBasePort+i), env["DYN_FORWARDPASS_METRIC_PORT"])
						require.Equal(t, findEnvVar(original.PodTemplate.Spec.Containers[0].Env, "UNOWNED"), findEnvVar(engine.Env, "UNOWNED"))
					}
					if backend == BackendFrameworkVLLM {
						assert.Equal(t, "7000", env["VLLM_NIXL_SIDE_CHANNEL_PORT"], "restored engine ports come from capture, not destination staggering")
						assert.Equal(t, "21000", env["DYN_VLLM_KV_EVENT_PORT"], "restored engine ports come from capture, not destination staggering")
					}
				}
			})
		}
	}
}

func TestGenerateBasePodSpec_GPUMemoryServiceRejectsMissingExtraClientContainers(t *testing.T) {
	t.Log("Set up intra-pod GMS with two unresolved extra clients")
	component := betaComponent(t, &v1alpha1.DynamoComponentDeploymentSharedSpec{
		ComponentType: commonconsts.ComponentTypeWorker,
		GPUMemoryService: &v1alpha1.GPUMemoryServiceSpec{
			Enabled:               true,
			Mode:                  v1alpha1.GMSModeIntraPod,
			ExtraClientContainers: []string{"missing-b", "missing-a"},
		},
		ExtraPodSpec: &v1alpha1.ExtraPodSpec{
			MainContainer: &corev1.Container{
				Resources: corev1.ResourceRequirements{
					Limits: corev1.ResourceList{
						corev1.ResourceName(commonconsts.KubeResourceGPUNvidia): resource.MustParse("1"),
					},
				},
			},
		},
	})

	t.Log("Render the invalid pod specification")
	podSpec, err := GenerateBasePodSpec(
		component,
		BackendFrameworkVLLM,
		&mockSecretsRetriever{},
		"test-deployment",
		"default",
		RoleMain,
		1,
		&configv1alpha1.OperatorConfiguration{},
		commonconsts.MultinodeDeploymentTypeGrove,
		"worker",
		nil,
		staticContainerGPUCount(0),
	)

	t.Log("Verify rendering fails with every unresolved client named")
	require.Error(t, err)
	assert.Nil(t, podSpec)
	assert.Contains(t, err.Error(), "gpuMemoryService.extraClientContainers")
	assert.Contains(t, err.Error(), "missing-a")
	assert.Contains(t, err.Error(), "missing-b")
}

// assertGMSClientContainer checks the GMS socket env, shared mount, and DRA claim
// on a client container. container must be non-nil.
func assertGMSClientContainer(t *testing.T, container *corev1.Container) {
	t.Helper()

	env := envVarsToMap(container.Env)
	assert.Equal(t, gmsruntime.SharedMountPath, env[gmsruntime.EnvSocketDir])

	mounts := map[string]string{}
	for _, mount := range container.VolumeMounts {
		mounts[mount.Name] = mount.MountPath
	}
	assert.Equal(t, gmsruntime.SharedMountPath, mounts[gmsruntime.SharedVolumeName])

	require.Len(t, container.Resources.Claims, 1)
	assert.Equal(t, dra.ClaimName, container.Resources.Claims[0].Name)
}

// findInitContainerByName returns the init container named name, or nil when
// podSpec is nil or no init container has that name.
func findInitContainerByName(podSpec *corev1.PodSpec, name string) *corev1.Container {
	if podSpec == nil {
		return nil
	}
	for i := range podSpec.InitContainers {
		if podSpec.InitContainers[i].Name == name {
			return &podSpec.InitContainers[i]
		}
	}
	return nil
}

func TestGenerateBasePodSpec_VolumeMounts(t *testing.T) {
	secretsRetriever := &mockSecretsRetriever{}
	controllerConfig := &configv1alpha1.OperatorConfiguration{}

	tests := []struct {
		name           string
		component      *v1alpha1.DynamoComponentDeploymentSharedSpec
		expectError    bool
		expectedPVCs   []string
		expectedMounts []corev1.VolumeMount
		expectedInit   []corev1.VolumeMount
	}{
		{
			name: "valid volumeMounts",
			component: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: commonconsts.ComponentTypeFrontend,
				VolumeMounts: []v1alpha1.VolumeMount{
					{
						Name:       "test-pvc",
						MountPoint: "/data",
					},
				},
			},
			expectError:  false,
			expectedPVCs: []string{"test-pvc"},
			expectedMounts: []corev1.VolumeMount{
				{Name: "test-pvc", MountPath: "/data"},
				{Name: "shared-memory", MountPath: "/dev/shm"},
			},
		},
		{
			name: "volumeMounts compose with extra main container mounts",
			component: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: commonconsts.ComponentTypeFrontend,
				VolumeMounts: []v1alpha1.VolumeMount{
					{
						Name:       "test-pvc",
						MountPoint: "/data",
					},
				},
				ExtraPodSpec: &v1alpha1.ExtraPodSpec{
					PodSpec: &corev1.PodSpec{
						InitContainers: []corev1.Container{
							{
								Name: "init",
								VolumeMounts: []corev1.VolumeMount{
									{Name: "test-pvc", MountPath: "/data"},
								},
							},
						},
						Volumes: []corev1.Volume{
							{
								Name: "config",
								ConfigMap: &corev1.ConfigMapVolumeSource{
									Name: "config",
								},
							},
						},
					},
					MainContainer: &corev1.Container{
						VolumeMounts: []corev1.VolumeMount{
							{Name: "config", MountPath: "/config"},
						},
					},
				},
			},
			expectError:  false,
			expectedPVCs: []string{"test-pvc"},
			expectedMounts: []corev1.VolumeMount{
				{Name: "config", MountPath: "/config"},
				{Name: "test-pvc", MountPath: "/data"},
				{Name: "shared-memory", MountPath: "/dev/shm"},
			},
			expectedInit: []corev1.VolumeMount{
				{Name: "test-pvc", MountPath: "/data"},
			},
		},
		{
			name: "multiple volumeMounts",
			component: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: commonconsts.ComponentTypeFrontend,
				VolumeMounts: []v1alpha1.VolumeMount{
					{Name: "pvc1", MountPoint: "/data1"},
					{Name: "pvc2", MountPoint: "/data2"},
				},
			},
			expectError:  false,
			expectedPVCs: []string{"pvc1", "pvc2"},
			expectedMounts: []corev1.VolumeMount{
				{Name: "pvc1", MountPath: "/data1"},
				{Name: "pvc2", MountPath: "/data2"},
				{Name: "shared-memory", MountPath: "/dev/shm"},
			},
		},
		{
			name: "empty volumeMount name",
			component: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: commonconsts.ComponentTypeFrontend,
				VolumeMounts: []v1alpha1.VolumeMount{
					{Name: "", MountPoint: "/data"},
				},
			},
			expectError: true,
		},
		{
			name: "empty volumeMount mountPoint",
			component: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: commonconsts.ComponentTypeFrontend,
				VolumeMounts: []v1alpha1.VolumeMount{
					{Name: "test-pvc", MountPoint: ""},
				},
			},
			expectError: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Log("Render the component with the requested volume mounts")
			podSpec, err := GenerateBasePodSpec(
				betaComponent(t, tt.component),
				BackendFrameworkVLLM,
				secretsRetriever,
				"test-deployment",
				"default",
				RoleMain,
				1,
				controllerConfig,
				commonconsts.MultinodeDeploymentTypeGrove,
				"test-service",
				nil,                        // Use default deployer
				staticContainerGPUCount(0), // No GPUs needed by this test
			)

			t.Log("Check rendering accepts valid mounts and rejects invalid mounts")
			if tt.expectError {
				if err == nil {
					t.Errorf("GenerateBasePodSpec() expected error, got nil")
				}
				return
			}

			if err != nil {
				t.Errorf("GenerateBasePodSpec() unexpected error: %v", err)
				return
			}

			t.Log("Check expected PVCs are present in volumes")
			for _, expectedPVC := range tt.expectedPVCs {
				found := false
				for _, volume := range podSpec.Volumes {
					if volume.Name == expectedPVC && volume.PersistentVolumeClaim != nil {
						if volume.PersistentVolumeClaim.ClaimName == expectedPVC {
							found = true
							break
						}
					}
				}
				if !found {
					t.Errorf("GenerateBasePodSpec() expected PVC volume %s not found", expectedPVC)
				}
			}

			t.Log("Check expected mounts are present")
			if len(podSpec.Containers) == 0 {
				t.Errorf("GenerateBasePodSpec() no containers found")
				return
			}

			container := podSpec.Containers[0]
			for _, expectedMount := range tt.expectedMounts {
				found := false
				for _, mount := range container.VolumeMounts {
					if mount.Name == expectedMount.Name && mount.MountPath == expectedMount.MountPath {
						found = true
						break
					}
				}
				if !found {
					t.Errorf("GenerateBasePodSpec() expected volume mount %+v not found", expectedMount)
				}
			}

			t.Log("Check that init container mounts are preserved")
			if tt.expectedInit != nil {
				require.NotEmpty(t, podSpec.InitContainers)
				assert.Equal(t, tt.expectedInit, podSpec.InitContainers[0].VolumeMounts)
			}
		})
	}
}

func TestGenerateBasePodSpec_TRTLLMSSHMountUsesSecretVolume(t *testing.T) {
	t.Log("Set up a TensorRT-LLM worker with the configured MPI SSH secret")
	sshSecretName := "mpi-run-ssh-secret"
	component := betaComponent(t, &v1alpha1.DynamoComponentDeploymentSharedSpec{
		ComponentType: commonconsts.ComponentTypeWorker,
		Resources: &v1alpha1.Resources{
			Limits: &v1alpha1.ResourceItem{GPU: "1"},
		},
		ExtraPodSpec: &v1alpha1.ExtraPodSpec{
			MainContainer: &corev1.Container{
				Command: []string{"python3"},
				Args:    []string{"-m", "dynamo.trtllm", "--model-path", "/model"},
			},
		},
	})

	t.Log("Render a multinode TensorRT-LLM leader with an SSH secret")
	podSpec, err := GenerateBasePodSpec(
		component,
		BackendFrameworkTRTLLM,
		&mockSecretsRetriever{},
		"test-deployment",
		"default",
		RoleLeader,
		2,
		&configv1alpha1.OperatorConfiguration{
			MPI: configv1alpha1.MPIConfiguration{SSHSecretName: sshSecretName},
		},
		commonconsts.MultinodeDeploymentTypeGrove,
		"worker",
		nil,
		staticContainerGPUCount(0),
	)

	require.NoError(t, err)

	t.Log("Check that the SSH volume refers to a secret rather than a PVC")
	var sshVolumes []corev1.Volume
	for _, volume := range podSpec.Volumes {
		if volume.Name == sshSecretName {
			sshVolumes = append(sshVolumes, volume)
		}
	}
	require.Len(t, sshVolumes, 1)
	assert.NotNil(t, sshVolumes[0].Secret)
	assert.Nil(t, sshVolumes[0].PersistentVolumeClaim)
}

func TestGenerateBasePodSpec_ResourceClaims(t *testing.T) {
	secretsRetriever := &mockSecretsRetriever{}
	controllerConfig := &configv1alpha1.OperatorConfiguration{}

	tests := []struct {
		name                   string
		component              *v1alpha1.DynamoComponentDeploymentSharedSpec
		expectError            bool
		expectedResourceClaims []corev1.ResourceClaim
		expectedPodClaims      []corev1.PodResourceClaim
		expectedVolumes        []corev1.Volume
	}{
		{
			name: "component with resource claims",
			component: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: commonconsts.ComponentTypeWorker,
				Resources: &v1alpha1.Resources{
					Requests: &v1alpha1.ResourceItem{
						CPU:    "130",
						Memory: "800Gi",
					},
					Limits: &v1alpha1.ResourceItem{
						CPU:    "130",
						Memory: "800Gi",
						GPU:    "4",
					},
					Claims: []corev1.ResourceClaim{
						{
							Name: "compute-domain-channel",
						},
					},
				},
				ExtraPodSpec: &v1alpha1.ExtraPodSpec{
					PodSpec: &corev1.PodSpec{
						ResourceClaims: []corev1.PodResourceClaim{
							{
								Name:                      "compute-domain-channel",
								ResourceClaimTemplateName: new("trtllm-test-compute-domain-channel"),
							},
						},
						Volumes: []corev1.Volume{
							{
								Name: "model-storage",
								PersistentVolumeClaim: &corev1.PersistentVolumeClaimVolumeSource{
									ClaimName: "dynamo-pvc",
								},
							},
						},
					},
					MainContainer: &corev1.Container{
						Image: "rohanv672/dynamo:v0.5.1-trtllm",
						Args: []string{
							"python3 -m dynamo.trtllm --model-path /data/deepseek-r1 --served-model-name deepseek-ai/DeepSeek-R1 --extra-engine-args /data/engine_configs/wide_ep_agg.yaml",
						},
						Command: []string{"/bin/sh", "-c"},
						VolumeMounts: []corev1.VolumeMount{
							{
								Name:      "model-storage",
								MountPath: "/data",
							},
						},
					},
				},
			},
			expectError: false,
			expectedResourceClaims: []corev1.ResourceClaim{
				{
					Name: "compute-domain-channel",
				},
			},
			expectedPodClaims: []corev1.PodResourceClaim{
				{
					Name:                      "compute-domain-channel",
					ResourceClaimTemplateName: new("trtllm-test-compute-domain-channel"),
				},
			},
			expectedVolumes: []corev1.Volume{
				{
					Name: "model-storage",
					PersistentVolumeClaim: &corev1.PersistentVolumeClaimVolumeSource{
						ClaimName: "dynamo-pvc",
					},
				},
				{
					Name: "shared-memory",
					EmptyDir: &corev1.EmptyDirVolumeSource{
						Medium:    corev1.StorageMediumMemory,
						SizeLimit: func() *resource.Quantity { q := resource.MustParse(commonconsts.DefaultSharedMemorySize); return &q }(),
					},
				},
			},
		},
		{
			name: "component with multiple resource claims",
			component: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: commonconsts.ComponentTypeWorker,
				Resources: &v1alpha1.Resources{
					Claims: []corev1.ResourceClaim{
						{
							Name: "compute-domain-channel",
						},
						{
							Name: "network-domain-channel",
						},
					},
				},
				ExtraPodSpec: &v1alpha1.ExtraPodSpec{
					PodSpec: &corev1.PodSpec{
						ResourceClaims: []corev1.PodResourceClaim{
							{
								Name:                      "compute-domain-channel",
								ResourceClaimTemplateName: new("compute-template"),
							},
							{
								Name:                      "network-domain-channel",
								ResourceClaimTemplateName: new("network-template"),
							},
						},
					},
					MainContainer: &corev1.Container{
						Image:   "test-image",
						Command: []string{"python3"},
						Args:    []string{"-m", "dynamo.worker"},
					},
				},
			},
			expectError: false,
			expectedResourceClaims: []corev1.ResourceClaim{
				{
					Name: "compute-domain-channel",
				},
				{
					Name: "network-domain-channel",
				},
			},
			expectedPodClaims: []corev1.PodResourceClaim{
				{
					Name:                      "compute-domain-channel",
					ResourceClaimTemplateName: new("compute-template"),
				},
				{
					Name:                      "network-domain-channel",
					ResourceClaimTemplateName: new("network-template"),
				},
			},
		},
		{
			name: "component without resource claims",
			component: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: commonconsts.ComponentTypeFrontend,
				Resources: &v1alpha1.Resources{
					Requests: &v1alpha1.ResourceItem{
						CPU:    "1",
						Memory: "1Gi",
					},
				},
			},
			expectError:            false,
			expectedResourceClaims: nil,
			expectedPodClaims:      nil,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Log("Render the worker with the requested resource claims")
			podSpec, err := GenerateBasePodSpec(
				betaComponent(t, tt.component),
				BackendFrameworkTRTLLM,
				secretsRetriever,
				"test-deployment",
				"default",
				RoleMain,
				1,
				controllerConfig,
				commonconsts.MultinodeDeploymentTypeGrove,
				"test-service",
				nil,                        // Use default deployer
				staticContainerGPUCount(0), // No GPUs needed by this test
			)

			t.Log("Check rendering accepts valid resource claims and rejects invalid claims")
			if tt.expectError {
				if err == nil {
					t.Errorf("GenerateBasePodSpec() expected error, got nil")
				}
				return
			}

			if err != nil {
				t.Errorf("GenerateBasePodSpec() unexpected error: %v", err)
				return
			}

			t.Log("Check containers exist")
			if len(podSpec.Containers) == 0 {
				t.Errorf("GenerateBasePodSpec() no containers found")
				return
			}

			container := podSpec.Containers[0]

			t.Log("Check resource claims in container resources using reflect.DeepEqual")
			if !reflect.DeepEqual(container.Resources.Claims, tt.expectedResourceClaims) {
				t.Errorf("GenerateBasePodSpec() resource claims mismatch:\ngot:  %+v\nwant: %+v",
					container.Resources.Claims, tt.expectedResourceClaims)
			}

			t.Log("Check pod resource claims using reflect.DeepEqual")
			if !reflect.DeepEqual(podSpec.ResourceClaims, tt.expectedPodClaims) {
				t.Errorf("GenerateBasePodSpec() pod resource claims mismatch:\ngot:  %+v\nwant: %+v",
					podSpec.ResourceClaims, tt.expectedPodClaims)
			}

			t.Log("Check expected volumes if specified using reflect.DeepEqual")
			if tt.expectedVolumes != nil {
				if !reflect.DeepEqual(podSpec.Volumes, tt.expectedVolumes) {
					t.Errorf("GenerateBasePodSpec() volumes mismatch:\ngot:  %+v\nwant: %+v",
						podSpec.Volumes, tt.expectedVolumes)
				}
			}

			t.Log("Verify resource requests and limits are properly set when claims are present")
			if len(tt.expectedResourceClaims) > 0 {
				t.Log("Check that standard resources are still processed correctly")
				if tt.component.Resources != nil {
					if tt.component.Resources.Requests != nil {
						if tt.component.Resources.Requests.CPU != "" {
							if container.Resources.Requests == nil {
								t.Errorf("GenerateBasePodSpec() expected CPU request to be set")
							} else if cpu, exists := container.Resources.Requests[corev1.ResourceCPU]; !exists || cpu.IsZero() {
								t.Errorf("GenerateBasePodSpec() expected CPU request to be set")
							}
						}
						if tt.component.Resources.Requests.Memory != "" {
							if container.Resources.Requests == nil {
								t.Errorf("GenerateBasePodSpec() expected Memory request to be set")
							} else if memory, exists := container.Resources.Requests[corev1.ResourceMemory]; !exists || memory.IsZero() {
								t.Errorf("GenerateBasePodSpec() expected Memory request to be set")
							}
						}
					}
					if tt.component.Resources.Limits != nil {
						if tt.component.Resources.Limits.GPU != "" {
							if container.Resources.Limits == nil {
								t.Errorf("GenerateBasePodSpec() expected GPU limit to be set")
							} else if gpu, exists := container.Resources.Limits[corev1.ResourceName("nvidia.com/gpu")]; !exists || gpu.IsZero() {
								t.Errorf("GenerateBasePodSpec() expected GPU limit to be set")
							}
						}
					}
				}
			}
		})
	}
}

func TestGenerateBasePodSpec_UseAsCompilationCache_BackendSupport(t *testing.T) {
	secretsRetriever := &mockSecretsRetriever{}
	controllerConfig := &configv1alpha1.OperatorConfiguration{}

	tests := []struct {
		name             string
		component        *v1alpha1.DynamoComponentDeploymentSharedSpec
		backendFramework BackendFramework
		expectError      bool
		expectedMount    *corev1.VolumeMount
	}{
		{
			name: "useAsCompilationCache with custom mount point",
			component: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: commonconsts.ComponentTypeFrontend,
				VolumeMounts: []v1alpha1.VolumeMount{
					{
						Name:                  "cache-pvc",
						MountPoint:            "/custom/cache",
						UseAsCompilationCache: true,
					},
				},
			},
			backendFramework: BackendFrameworkVLLM,
			expectError:      false,
			expectedMount:    &corev1.VolumeMount{Name: "cache-pvc", MountPath: "/custom/cache"},
		},
		{
			name: "useAsCompilationCache with default mount point for VLLM",
			component: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: commonconsts.ComponentTypeFrontend,
				VolumeMounts: []v1alpha1.VolumeMount{
					{
						Name:                  "cache-pvc",
						UseAsCompilationCache: true,
					},
				},
			},
			backendFramework: BackendFrameworkVLLM,
			expectError:      false,
			expectedMount:    &corev1.VolumeMount{Name: "cache-pvc", MountPath: commonconsts.DefaultVLLMCacheMountPoint},
		},
		{
			name: "useAsCompilationCache without mount point for SGLang - should error",
			component: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: commonconsts.ComponentTypeFrontend,
				VolumeMounts: []v1alpha1.VolumeMount{
					{
						Name:                  "cache-pvc",
						UseAsCompilationCache: true,
					},
				},
			},
			backendFramework: BackendFrameworkSGLang,
			expectError:      true, // SGLang doesn't support compilation cache, requires explicit mount point
			expectedMount:    nil,
		},
		{
			name: "useAsCompilationCache with explicit mount point for SGLang - should work",
			component: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: commonconsts.ComponentTypeFrontend,
				VolumeMounts: []v1alpha1.VolumeMount{
					{
						Name:                  "cache-pvc",
						MountPoint:            "/custom/sglang/cache",
						UseAsCompilationCache: true,
					},
				},
			},
			backendFramework: BackendFrameworkSGLang,
			expectError:      false,
			expectedMount:    &corev1.VolumeMount{Name: "cache-pvc", MountPath: "/custom/sglang/cache"},
		},
		{
			name: "useAsCompilationCache without mount point for TensorRT-LLM - should error",
			component: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: commonconsts.ComponentTypeFrontend,
				VolumeMounts: []v1alpha1.VolumeMount{
					{
						Name:                  "cache-pvc",
						UseAsCompilationCache: true,
					},
				},
			},
			backendFramework: BackendFrameworkTRTLLM,
			expectError:      true, // TensorRT-LLM doesn't support compilation cache, requires explicit mount point
			expectedMount:    nil,
		},
		{
			name: "useAsCompilationCache with explicit mount point for TensorRT-LLM - should work",
			component: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: commonconsts.ComponentTypeFrontend,
				VolumeMounts: []v1alpha1.VolumeMount{
					{
						Name:                  "cache-pvc",
						MountPoint:            "/custom/trtllm/cache",
						UseAsCompilationCache: true,
					},
				},
			},
			backendFramework: BackendFrameworkTRTLLM,
			expectError:      false,
			expectedMount:    &corev1.VolumeMount{Name: "cache-pvc", MountPath: "/custom/trtllm/cache"},
		},
		{
			name: "no useAsCompilationCache volumes - should be ignored",
			component: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: commonconsts.ComponentTypeFrontend,
				VolumeMounts: []v1alpha1.VolumeMount{
					{
						Name:       "regular-pvc",
						MountPoint: "/data",
					},
				},
			},
			backendFramework: BackendFrameworkVLLM,
			expectError:      false,
			expectedMount:    nil, // Should be ignored, not error
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Log("Render the compilation cache mount for the selected backend")
			podSpec, err := GenerateBasePodSpec(
				betaComponent(t, tt.component),
				tt.backendFramework,
				secretsRetriever,
				"test-deployment",
				"default",
				RoleMain,
				1,
				controllerConfig,
				commonconsts.MultinodeDeploymentTypeGrove,
				"test-service",
				nil,                        // Use default deployer
				staticContainerGPUCount(0), // No GPUs needed by this test
			)

			t.Log("Check whether the selected backend accepts the compilation cache mount")
			if tt.expectError {
				if err == nil {
					t.Errorf("GenerateBasePodSpec() expected error, got nil")
				}
				return
			}

			if err != nil {
				t.Errorf("GenerateBasePodSpec() unexpected error: %v", err)
				return
			}

			if tt.expectedMount != nil {
				t.Log("Check PVC volume exists")
				found := false
				for _, volume := range podSpec.Volumes {
					if volume.Name == tt.expectedMount.Name && volume.PersistentVolumeClaim != nil {
						if volume.PersistentVolumeClaim.ClaimName == tt.expectedMount.Name {
							found = true
							break
						}
					}
				}
				if !found {
					t.Errorf("GenerateBasePodSpec() expected PVC volume %s not found", tt.expectedMount.Name)
				}

				t.Log("Check volume mount exists")
				if len(podSpec.Containers) == 0 {
					t.Errorf("GenerateBasePodSpec() no containers found")
					return
				}

				container := podSpec.Containers[0]
				found = false
				for _, mount := range container.VolumeMounts {
					if mount.Name == tt.expectedMount.Name && mount.MountPath == tt.expectedMount.MountPath {
						found = true
						break
					}
				}
				if !found {
					t.Errorf("GenerateBasePodSpec() expected volume mount %+v not found", tt.expectedMount)
				}
			}
		})
	}
}

func TestGenerateBasePodSpec_ConvertedCompilationCacheMountIsNotDuplicated(t *testing.T) {
	t.Log("Set up legacy model and compilation cache volume mounts")
	component := &v1alpha1.DynamoComponentDeploymentSharedSpec{
		ComponentType: commonconsts.ComponentTypeFrontend,
		VolumeMounts: []v1alpha1.VolumeMount{
			{Name: "model-cache", MountPoint: "/models"},
			{
				Name:                  "compilation-cache",
				MountPoint:            "/home/dynamo/.cache/vllm",
				UseAsCompilationCache: true,
			},
		},
	}

	for _, deploymentType := range []commonconsts.MultinodeDeploymentType{
		commonconsts.MultinodeDeploymentTypeGrove,
		commonconsts.MultinodeDeploymentTypeLWS,
	} {
		t.Run(string(deploymentType), func(t *testing.T) {
			t.Log("Convert and render the compilation cache for the selected deployment type")
			podSpec, err := GenerateBasePodSpec(
				betaComponent(t, component),
				BackendFrameworkVLLM,
				nil,
				"test-deployment",
				"default",
				RoleMain,
				1,
				&configv1alpha1.OperatorConfiguration{},
				deploymentType,
				"test-service",
				nil,
				staticContainerGPUCount(0),
			)

			require.NoError(t, err)
			require.NotEmpty(t, podSpec.Containers)

			t.Log("Check that the compilation cache mount appears exactly once")
			var compilationCacheMounts []corev1.VolumeMount
			for _, mount := range podSpec.Containers[0].VolumeMounts {
				if mount.MountPath == "/home/dynamo/.cache/vllm" {
					compilationCacheMounts = append(compilationCacheMounts, mount)
				}
			}
			require.Equal(t, []corev1.VolumeMount{{
				Name:      "compilation-cache",
				MountPath: "/home/dynamo/.cache/vllm",
			}}, compilationCacheMounts)
		})
	}
}

func TestGenerateGrovePodCliqueSet_ConvertedCompilationCacheMountIsNotDuplicated(t *testing.T) {
	const compilationCachePath = "/home/dynamo/.cache/vllm"

	dgd := &v1alpha1.DynamoGraphDeployment{
		Name: "test-dgd", Namespace: "default",
		Spec: v1alpha1.DynamoGraphDeploymentSpec{
			BackendFramework: string(BackendFrameworkVLLM),
			Services: map[string]*v1alpha1.DynamoComponentDeploymentSharedSpec{
				"worker": {
					ComponentType: commonconsts.ComponentTypeWorker,
					VolumeMounts: []v1alpha1.VolumeMount{
						{Name: "model-cache", MountPoint: "/home/dynamo/.cache/huggingface"},
						{Name: "compilation-cache", MountPoint: compilationCachePath, UseAsCompilationCache: true},
					},
				},
			},
		},
	}

	t.Log("Render the reported v1alpha1 compilation-cache fixture as a Grove PodCliqueSet")
	converted := betaDGD(t, dgd)
	got, err := GenerateGrovePodCliqueSet(
		context.Background(),
		converted, nil,
		&configv1alpha1.OperatorConfiguration{},
		&controller_common.RuntimeConfig{},
		nil,
		nil,
		nil,
		nil,
		false,
		nil,
	)
	require.NoError(t, err)
	require.Len(t, got.Spec.Template.Cliques, 1)
	require.Len(t, got.Spec.Template.Cliques[0].Spec.PodSpec.Containers, 1)

	t.Log("Verify every rendered mount path is unique and the compilation cache appears once")
	mainContainer := got.Spec.Template.Cliques[0].Spec.PodSpec.Containers[0]
	mountsByPath := make(map[string]corev1.VolumeMount, len(mainContainer.VolumeMounts))
	for _, mount := range mainContainer.VolumeMounts {
		require.NotContains(t, mountsByPath, mount.MountPath, "duplicate mountPath %q", mount.MountPath)
		mountsByPath[mount.MountPath] = mount
	}
	assert.Equal(t, "model-cache", mountsByPath["/home/dynamo/.cache/huggingface"].Name)
	assert.Equal(t, "compilation-cache", mountsByPath[compilationCachePath].Name)
	assert.False(t, mountsByPath[compilationCachePath].ReadOnly)

	t.Log("Verify the compilation-cache mount retains one writable PVC-backed volume")
	var compilationCacheVolumes []corev1.Volume
	for _, volume := range got.Spec.Template.Cliques[0].Spec.PodSpec.Volumes {
		if volume.Name == "compilation-cache" {
			compilationCacheVolumes = append(compilationCacheVolumes, volume)
		}
	}
	require.Len(t, compilationCacheVolumes, 1)
	require.NotNil(t, compilationCacheVolumes[0].PersistentVolumeClaim)
	assert.Equal(t, "compilation-cache", compilationCacheVolumes[0].PersistentVolumeClaim.ClaimName)
	assert.False(t, compilationCacheVolumes[0].PersistentVolumeClaim.ReadOnly)
}

func TestGenerateBasePodSpec_ConvertedCompilationCacheUsesDefaultMount(t *testing.T) {
	t.Log("Set up a legacy compilation cache without a mount point")
	component := &v1alpha1.DynamoComponentDeploymentSharedSpec{
		ComponentType: commonconsts.ComponentTypeFrontend,
		VolumeMounts: []v1alpha1.VolumeMount{
			{Name: "model-cache", MountPoint: "/models"},
			{Name: "compilation-cache", UseAsCompilationCache: true},
		},
	}

	t.Log("Convert and render the compilation cache without an explicit mount point")
	podSpec, err := GenerateBasePodSpec(
		betaComponent(t, component),
		BackendFrameworkVLLM,
		nil,
		"test-deployment",
		"default",
		RoleMain,
		1,
		&configv1alpha1.OperatorConfiguration{},
		commonconsts.MultinodeDeploymentTypeGrove,
		"test-service",
		nil,
		staticContainerGPUCount(0),
	)

	t.Log("Check rendering succeeds and the cache uses the default vLLM mount point")
	require.NoError(t, err)
	require.NotEmpty(t, podSpec.Containers)
	assert.Contains(t, podSpec.Containers[0].VolumeMounts, corev1.VolumeMount{
		Name:      "compilation-cache",
		MountPath: commonconsts.DefaultVLLMCacheMountPoint,
	})
}

func TestApplyCompilationCacheRepairsLegacyMounts(t *testing.T) {
	t.Log("Set up duplicate legacy cache mounts without mount paths")
	container := &corev1.Container{
		VolumeMounts: []corev1.VolumeMount{
			{Name: "model-cache", MountPath: "/models"},
			{Name: "compilation-cache"},
			{Name: "compilation-cache"},
		},
	}
	component := &v1beta1.DynamoComponentDeploymentSharedSpec{
		CompilationCache: &v1beta1.CompilationCacheConfig{PVCName: "compilation-cache"},
	}

	t.Log("Apply the compilation cache and check that duplicate legacy mounts are repaired")
	require.NoError(t, applyCompilationCache(container, component, BackendFrameworkVLLM))
	assert.Equal(t, []corev1.VolumeMount{
		{Name: "model-cache", MountPath: "/models"},
		{Name: "compilation-cache", MountPath: commonconsts.DefaultVLLMCacheMountPoint},
	}, container.VolumeMounts)
	assert.Equal(t, commonconsts.DefaultVLLMCacheMountPoint, component.CompilationCache.MountPath)
}

func TestApplyCompilationCacheVolume(t *testing.T) {
	const volumeName = "compilation-cache"
	cache := &v1beta1.CompilationCacheConfig{PVCName: volumeName}

	tests := []struct {
		name            string
		volumes         []corev1.Volume
		expectedVolumes []corev1.Volume
		expectedError   string
	}{
		{
			name: "missing volume is added",
			expectedVolumes: []corev1.Volume{{
				Name:                  volumeName,
				PersistentVolumeClaim: &corev1.PersistentVolumeClaimVolumeSource{ClaimName: volumeName},
			}},
		},
		{
			name: "matching PVC volume is preserved",
			volumes: []corev1.Volume{{
				Name:                  volumeName,
				PersistentVolumeClaim: &corev1.PersistentVolumeClaimVolumeSource{ClaimName: volumeName},
			}},
			expectedVolumes: []corev1.Volume{{
				Name:                  volumeName,
				PersistentVolumeClaim: &corev1.PersistentVolumeClaimVolumeSource{ClaimName: volumeName},
			}},
		},
		{
			name: "non-PVC volume is rejected",
			volumes: []corev1.Volume{{
				Name:     volumeName,
				EmptyDir: &corev1.EmptyDirVolumeSource{},
			}},
			expectedError: `compilation cache volume "compilation-cache" must reference PVC "compilation-cache"`,
		},
		{
			name: "different PVC is rejected",
			volumes: []corev1.Volume{{
				Name:                  volumeName,
				PersistentVolumeClaim: &corev1.PersistentVolumeClaimVolumeSource{ClaimName: "other-pvc"},
			}},
			expectedError: `compilation cache volume "compilation-cache" references PVC "other-pvc" instead of "compilation-cache"`,
		},
		{
			name: "read-only PVC is rejected",
			volumes: []corev1.Volume{{
				Name:                  volumeName,
				PersistentVolumeClaim: &corev1.PersistentVolumeClaimVolumeSource{ClaimName: volumeName, ReadOnly: true},
			}},
			expectedError: `compilation cache PVC "compilation-cache" must be writable`,
		},
		{
			name: "duplicate matching PVC volumes are rejected",
			volumes: []corev1.Volume{
				{
					Name:                  volumeName,
					PersistentVolumeClaim: &corev1.PersistentVolumeClaimVolumeSource{ClaimName: volumeName},
				},
				{
					Name:                  volumeName,
					PersistentVolumeClaim: &corev1.PersistentVolumeClaimVolumeSource{ClaimName: volumeName},
				},
			},
			expectedError: `compilation cache volume "compilation-cache" is defined more than once`,
		},
		{
			name: "conflicting duplicate volume is rejected",
			volumes: []corev1.Volume{
				{
					Name:                  volumeName,
					PersistentVolumeClaim: &corev1.PersistentVolumeClaimVolumeSource{ClaimName: volumeName},
				},
				{
					Name:     volumeName,
					EmptyDir: &corev1.EmptyDirVolumeSource{},
				},
			},
			expectedError: `compilation cache volume "compilation-cache" must reference PVC "compilation-cache"`,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Log("Set up the existing volumes for the compilation cache")
			podSpec := &corev1.PodSpec{Volumes: append([]corev1.Volume(nil), tt.volumes...)}

			t.Log("Apply the cache volume and check that invalid volumes remain unchanged")
			err := applyCompilationCacheVolume(podSpec, cache)
			if tt.expectedError != "" {
				require.EqualError(t, err, tt.expectedError)
				assert.Equal(t, tt.volumes, podSpec.Volumes)
				return
			}

			t.Log("Check that the resulting cache volumes match the expected writable PVC")
			require.NoError(t, err)
			assert.Equal(t, tt.expectedVolumes, podSpec.Volumes)
		})
	}
}

func TestApplyCompilationCacheExistingMount(t *testing.T) {
	const mountPath = "/home/dynamo/.cache/vllm"

	tests := []struct {
		name           string
		mounts         []corev1.VolumeMount
		expectedMounts []corev1.VolumeMount
		expectedError  string
	}{
		{
			name: "matching writable mount is preserved",
			mounts: []corev1.VolumeMount{{
				Name:      "compilation-cache",
				MountPath: mountPath,
				SubPath:   "model",
			}},
			expectedMounts: []corev1.VolumeMount{{
				Name:      "compilation-cache",
				MountPath: mountPath,
				SubPath:   "model",
			}},
		},
		{
			name: "different volume at mount path is rejected",
			mounts: []corev1.VolumeMount{{
				Name:      "other-volume",
				MountPath: mountPath,
			}},
			expectedError: `compilationCache.mountPath "/home/dynamo/.cache/vllm" is already used by volume "other-volume"`,
		},
		{
			name: "read-only cache mount is rejected",
			mounts: []corev1.VolumeMount{{
				Name:      "compilation-cache",
				MountPath: mountPath,
				ReadOnly:  true,
			}},
			expectedError: `compilation cache volume "compilation-cache" at "/home/dynamo/.cache/vllm" must be writable`,
		},
		{
			name: "same volume at another path does not satisfy cache mount",
			mounts: []corev1.VolumeMount{{
				Name:      "compilation-cache",
				MountPath: "/other-path",
			}},
			expectedMounts: []corev1.VolumeMount{
				{Name: "compilation-cache", MountPath: "/other-path"},
				{Name: "compilation-cache", MountPath: mountPath},
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Log("Set up existing container mounts and the requested compilation cache")
			container := &corev1.Container{
				VolumeMounts: append([]corev1.VolumeMount(nil), tt.mounts...),
			}
			component := &v1beta1.DynamoComponentDeploymentSharedSpec{
				CompilationCache: &v1beta1.CompilationCacheConfig{
					PVCName:   "compilation-cache",
					MountPath: mountPath,
				},
			}

			t.Log("Apply the cache mount and check that invalid mounts remain unchanged")
			err := applyCompilationCache(container, component, BackendFrameworkVLLM)
			if tt.expectedError != "" {
				require.EqualError(t, err, tt.expectedError)
				assert.Equal(t, tt.mounts, container.VolumeMounts)
				return
			}

			t.Log("Check that the resulting mounts preserve or add the writable cache mount")
			require.NoError(t, err)
			assert.Equal(t, tt.expectedMounts, container.VolumeMounts)
		})
	}
}

func TestGenerateBasePodSpec_SecurityContext(t *testing.T) {
	secretsRetriever := &mockSecretsRetriever{}
	controllerConfig := &configv1alpha1.OperatorConfiguration{}

	tests := []struct {
		name                    string
		component               *v1alpha1.DynamoComponentDeploymentSharedSpec
		expectedSecurityContext *corev1.PodSecurityContext
		description             string
	}{
		{
			name: "no security context provided - should apply fsGroup default only",
			component: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: commonconsts.ComponentTypeFrontend,
			},
			expectedSecurityContext: &corev1.PodSecurityContext{
				FSGroup: ptr.To(int64(commonconsts.DefaultSecurityContextFSGroup)),
			},
			description: "Operator should only inject fsGroup for volume permissions, not UID/GID (backward compatible)",
		},
		{
			name: "full security context override - should use user values",
			component: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: commonconsts.ComponentTypeFrontend,
				ExtraPodSpec: &v1alpha1.ExtraPodSpec{
					PodSpec: &corev1.PodSpec{
						SecurityContext: &corev1.PodSecurityContext{
							RunAsNonRoot: new(true),
							RunAsUser:    new(int64(5000)),
							RunAsGroup:   new(int64(5000)),
							FSGroup:      new(int64(5000)),
						},
					},
				},
			},
			expectedSecurityContext: &corev1.PodSecurityContext{
				RunAsNonRoot: new(true),
				RunAsUser:    new(int64(5000)),
				RunAsGroup:   new(int64(5000)),
				FSGroup:      new(int64(5000)),
			},
			description: "User-provided security context should completely override defaults",
		},
		{
			name: "partial security context override - user gets full control",
			component: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: commonconsts.ComponentTypeFrontend,
				ExtraPodSpec: &v1alpha1.ExtraPodSpec{
					PodSpec: &corev1.PodSpec{
						SecurityContext: &corev1.PodSecurityContext{
							RunAsUser:  new(int64(2000)),
							RunAsGroup: new(int64(3000)),
						},
					},
				},
			},
			expectedSecurityContext: &corev1.PodSecurityContext{
				RunAsUser:  new(int64(2000)),
				RunAsGroup: new(int64(3000)),
			},
			description: "Partial user override gets full control - no defaults injected",
		},
		{
			name: "only fsGroup override - user gets full control",
			component: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: commonconsts.ComponentTypeFrontend,
				ExtraPodSpec: &v1alpha1.ExtraPodSpec{
					PodSpec: &corev1.PodSpec{
						SecurityContext: &corev1.PodSecurityContext{
							FSGroup: new(int64(7000)),
						},
					},
				},
			},
			expectedSecurityContext: &corev1.PodSecurityContext{
				FSGroup: new(int64(7000)),
			},
			description: "Only fsGroup override - user gets full control, no defaults injected",
		},
		{
			name: "fsGroup 2000 example - exactly what user requested",
			component: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: commonconsts.ComponentTypeFrontend,
				ExtraPodSpec: &v1alpha1.ExtraPodSpec{
					PodSpec: &corev1.PodSpec{
						SecurityContext: &corev1.PodSecurityContext{
							FSGroup: new(int64(2000)),
						},
					},
				},
			},
			expectedSecurityContext: &corev1.PodSecurityContext{
				FSGroup: new(int64(2000)),
			},
			description: "User sets fsGroup:2000, gets ONLY that - critical for allowing root users",
		},
		{
			name: "OpenShift-style namespace range - should use user values",
			component: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: commonconsts.ComponentTypeFrontend,
				ExtraPodSpec: &v1alpha1.ExtraPodSpec{
					PodSpec: &corev1.PodSpec{
						SecurityContext: &corev1.PodSecurityContext{
							RunAsNonRoot: new(true),
							RunAsUser:    new(int64(1000700001)),
							RunAsGroup:   new(int64(1000700001)),
							FSGroup:      new(int64(1000700001)),
						},
					},
				},
			},
			expectedSecurityContext: &corev1.PodSecurityContext{
				RunAsNonRoot: new(true),
				RunAsUser:    new(int64(1000700001)),
				RunAsGroup:   new(int64(1000700001)),
				FSGroup:      new(int64(1000700001)),
			},
			description: "OpenShift namespace UID/GID ranges should be respected",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Log("Render the component with the requested security context")
			podSpec, err := GenerateBasePodSpec(
				betaComponent(t, tt.component),
				BackendFrameworkNoop,
				secretsRetriever,
				"test-deployment",
				"default",
				RoleMain,
				1,
				controllerConfig,
				commonconsts.MultinodeDeploymentTypeGrove,
				"test-service",
				nil,                        // Use default deployer
				staticContainerGPUCount(0), // No GPUs needed by this test
			)

			t.Log("Check that rendering the requested security context succeeds")
			if err != nil {
				t.Errorf("GenerateBasePodSpec() unexpected error: %v", err)
				return
			}

			t.Log("Compare the entire SecurityContext using cmp.Diff")
			if diff := cmp.Diff(tt.expectedSecurityContext, podSpec.SecurityContext); diff != "" {
				t.Errorf("GenerateBasePodSpec() SecurityContext mismatch (-want +got):\n%s\nDescription: %s", diff, tt.description)
			}
		})
	}
}
