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
	"slices"
	"sort"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/ai-dynamo/dynamo/deploy/operator/internal/provideroverride"
	apiextensionsv1 "k8s.io/apiextensions-apiserver/pkg/apis/apiextensions/v1"

	configv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/config/v1alpha1"
	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1alpha1"
	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/checkpoint"
	commonconsts "github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/controller_common"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dra"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/features"
	gmsruntime "github.com/ai-dynamo/dynamo/deploy/operator/internal/gms"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/secrets"
	grovev1alpha1 "github.com/ai-dynamo/grove/operator/api/core/v1alpha1"
	podcontract "github.com/ai-dynamo/snapshot/api/podcontract"
	"github.com/google/go-cmp/cmp"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	istioNetworking "istio.io/api/networking/v1beta1"
	corev1 "k8s.io/api/core/v1"
	resourcev1 "k8s.io/api/resource/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/util/intstr"
	"k8s.io/apimachinery/pkg/util/validation"
	"k8s.io/client-go/kubernetes/scheme"
	ptr "k8s.io/utils/ptr"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"
)

const testTopologyLabelKey = "topology.kubernetes.io/zone"

// GeneratePodSpecForComponent finalizes staged graph rendering for tests.
// component and dynamoDeployment must not be nil.
// deployerOverride may be nil to use the default multinode deployer from the factory.
func GeneratePodSpecForComponent(
	component *v1beta1.DynamoComponentDeploymentSharedSpec,
	backendFramework BackendFramework,
	secretsRetriever SecretsRetriever,
	dynamoDeployment *v1beta1.DynamoGraphDeployment,
	role Role,
	numberOfNodes int32,
	operatorConfig *configv1alpha1.OperatorConfiguration,
	multinodeDeploymentType commonconsts.MultinodeDeploymentType,
	serviceName string,
	deployerOverride MultinodeDeployer,
	containerGPUs ContainerGPUCount,
) (*corev1.PodSpec, error) {
	pod, layers, err := GeneratePodSpecForComponentStaged(component, backendFramework, secretsRetriever, dynamoDeployment,
		role, numberOfNodes, operatorConfig, multinodeDeploymentType, serviceName, deployerOverride, containerGPUs, nil)
	if err != nil {
		return nil, err
	}
	if err := FinalizePodEnvironment(pod, layers, backendFramework, dynamoDeployment.Annotations, combinedRuntimeEngineContainerNames(component, GetComponentDynamoSidecar(component) != nil), containerGPUs); err != nil {
		return nil, err
	}
	return pod, nil
}

func TestGenerateDynamoComponentsDeployments(t *testing.T) {
	type args struct {
		parentDynamoGraphDeployment *v1alpha1.DynamoGraphDeployment
	}
	tests := []struct {
		name    string
		args    args
		want    map[string]*v1alpha1.DynamoComponentDeployment
		wantErr bool
	}{
		{
			name: "Test GenerateDynamoComponentsDeployments",
			args: args{
				parentDynamoGraphDeployment: &v1alpha1.DynamoGraphDeployment{
					Name:      "test-dynamographdeployment",
					Namespace: "default",
					Spec: v1alpha1.DynamoGraphDeploymentSpec{
						Services: map[string]*v1alpha1.DynamoComponentDeploymentSharedSpec{
							"service1": {
								DynamoNamespace:  &[]string{"default"}[0],
								ComponentType:    "frontend",
								SubComponentType: "test-sub-component",
								Replicas:         &[]int32{3}[0],
								Resources: &v1alpha1.Resources{
									Requests: &v1alpha1.ResourceItem{
										CPU:    "1",
										Memory: "1Gi",
										GPU:    "0",
										Custom: map[string]string{},
									},
								},
							},
							"service2": {
								DynamoNamespace: &[]string{"default"}[0],
								Replicas:        &[]int32{3}[0],
								Resources: &v1alpha1.Resources{
									Requests: &v1alpha1.ResourceItem{
										CPU:    "1",
										Memory: "1Gi",
										GPU:    "0",
										Custom: map[string]string{},
									},
								},
							},
						},
					},
				},
			},
			want: map[string]*v1alpha1.DynamoComponentDeployment{
				"service1": {
					ObjectMeta: metav1.ObjectMeta{
						Name:      "test-dynamographdeployment-service1",
						Namespace: "default",
						Labels: map[string]string{
							commonconsts.KubeLabelDynamoComponent:           "service1",
							commonconsts.KubeLabelDynamoNamespace:           "default-test-dynamographdeployment",
							commonconsts.KubeLabelDynamoGraphDeploymentName: "test-dynamographdeployment",
						},
					},
					Spec: v1alpha1.DynamoComponentDeploymentSpec{
						DynamoComponentDeploymentSharedSpec: v1alpha1.DynamoComponentDeploymentSharedSpec{
							ServiceName:      "service1",
							DynamoNamespace:  &[]string{"default-test-dynamographdeployment"}[0],
							ComponentType:    "frontend",
							SubComponentType: "test-sub-component",
							Replicas:         &[]int32{3}[0],
							Resources: &v1alpha1.Resources{
								Requests: &v1alpha1.ResourceItem{
									CPU:    "1",
									Memory: "1Gi",
									GPU:    "0",
									Custom: map[string]string{},
								},
							},
							Labels: map[string]string{
								commonconsts.KubeLabelDynamoComponent:           "service1",
								commonconsts.KubeLabelDynamoNamespace:           "default-test-dynamographdeployment",
								commonconsts.KubeLabelDynamoGraphDeploymentName: "test-dynamographdeployment",
							},
						},
					},
				},
				"service2": {
					ObjectMeta: metav1.ObjectMeta{
						Name:      "test-dynamographdeployment-service2",
						Namespace: "default",
						Labels: map[string]string{
							commonconsts.KubeLabelDynamoComponent:           "service2",
							commonconsts.KubeLabelDynamoNamespace:           "default-test-dynamographdeployment",
							commonconsts.KubeLabelDynamoGraphDeploymentName: "test-dynamographdeployment",
						},
					},
					Spec: v1alpha1.DynamoComponentDeploymentSpec{
						DynamoComponentDeploymentSharedSpec: v1alpha1.DynamoComponentDeploymentSharedSpec{
							ServiceName:     "service2",
							DynamoNamespace: &[]string{"default-test-dynamographdeployment"}[0],
							Replicas:        &[]int32{3}[0],
							Labels: map[string]string{
								commonconsts.KubeLabelDynamoComponent:           "service2",
								commonconsts.KubeLabelDynamoNamespace:           "default-test-dynamographdeployment",
								commonconsts.KubeLabelDynamoGraphDeploymentName: "test-dynamographdeployment",
							},
							Resources: &v1alpha1.Resources{
								Requests: &v1alpha1.ResourceItem{
									CPU:    "1",
									Memory: "1Gi",
									GPU:    "0",
									Custom: map[string]string{},
								},
							},
						},
					},
				},
			},
			wantErr: false,
		},
		{
			name: "Test GenerateDynamoComponentsDeployments with default dynamo namespace",
			args: args{
				parentDynamoGraphDeployment: &v1alpha1.DynamoGraphDeployment{
					Name:      "test-dynamographdeployment",
					Namespace: "default",
					Spec: v1alpha1.DynamoGraphDeploymentSpec{
						Services: map[string]*v1alpha1.DynamoComponentDeploymentSharedSpec{
							"service1": {
								DynamoNamespace: nil,
								ComponentType:   "frontend",
								Replicas:        &[]int32{3}[0],
								Resources: &v1alpha1.Resources{
									Requests: &v1alpha1.ResourceItem{
										CPU:    "1",
										Memory: "1Gi",
										GPU:    "0",
										Custom: map[string]string{},
									},
								},
							},
							"service2": {
								DynamoNamespace: nil,
								Replicas:        &[]int32{3}[0],
								Resources: &v1alpha1.Resources{
									Requests: &v1alpha1.ResourceItem{
										CPU:    "1",
										Memory: "1Gi",
										GPU:    "0",
										Custom: map[string]string{},
									},
								},
							},
						},
					},
				},
			},
			want: map[string]*v1alpha1.DynamoComponentDeployment{
				"service1": {
					ObjectMeta: metav1.ObjectMeta{
						Name:      "test-dynamographdeployment-service1",
						Namespace: "default",
						Labels: map[string]string{
							commonconsts.KubeLabelDynamoComponent:           "service1",
							commonconsts.KubeLabelDynamoNamespace:           "default-test-dynamographdeployment",
							commonconsts.KubeLabelDynamoGraphDeploymentName: "test-dynamographdeployment",
						},
					},
					Spec: v1alpha1.DynamoComponentDeploymentSpec{
						DynamoComponentDeploymentSharedSpec: v1alpha1.DynamoComponentDeploymentSharedSpec{
							ServiceName:     "service1",
							DynamoNamespace: &[]string{"default-test-dynamographdeployment"}[0],
							ComponentType:   "frontend",
							Replicas:        &[]int32{3}[0],
							Resources: &v1alpha1.Resources{
								Requests: &v1alpha1.ResourceItem{
									CPU:    "1",
									Memory: "1Gi",
									GPU:    "0",
									Custom: map[string]string{},
								},
							},
							Labels: map[string]string{
								commonconsts.KubeLabelDynamoComponent:           "service1",
								commonconsts.KubeLabelDynamoNamespace:           "default-test-dynamographdeployment",
								commonconsts.KubeLabelDynamoGraphDeploymentName: "test-dynamographdeployment",
							},
						},
					},
				},
				"service2": {
					ObjectMeta: metav1.ObjectMeta{
						Name:      "test-dynamographdeployment-service2",
						Namespace: "default",
						Labels: map[string]string{
							commonconsts.KubeLabelDynamoComponent:           "service2",
							commonconsts.KubeLabelDynamoNamespace:           "default-test-dynamographdeployment",
							commonconsts.KubeLabelDynamoGraphDeploymentName: "test-dynamographdeployment",
						},
					},
					Spec: v1alpha1.DynamoComponentDeploymentSpec{
						DynamoComponentDeploymentSharedSpec: v1alpha1.DynamoComponentDeploymentSharedSpec{
							ServiceName:     "service2",
							DynamoNamespace: &[]string{"default-test-dynamographdeployment"}[0],
							Replicas:        &[]int32{3}[0],
							Labels: map[string]string{
								commonconsts.KubeLabelDynamoComponent:           "service2",
								commonconsts.KubeLabelDynamoNamespace:           "default-test-dynamographdeployment",
								commonconsts.KubeLabelDynamoGraphDeploymentName: "test-dynamographdeployment",
							},
							Resources: &v1alpha1.Resources{
								Requests: &v1alpha1.ResourceItem{
									CPU:    "1",
									Memory: "1Gi",
									GPU:    "0",
									Custom: map[string]string{},
								},
							},
						},
					},
				},
			},
			wantErr: false,
		},
		{
			name: "Test GenerateDynamoComponentsDeployments with frontend component",
			args: args{
				parentDynamoGraphDeployment: &v1alpha1.DynamoGraphDeployment{
					Name:      "test-dynamographdeployment",
					Namespace: "default",
					Spec: v1alpha1.DynamoGraphDeploymentSpec{
						Services: map[string]*v1alpha1.DynamoComponentDeploymentSharedSpec{
							"service1": {
								DynamoNamespace: nil,
								ComponentType:   "frontend",
								Replicas:        &[]int32{3}[0],
								Resources: &v1alpha1.Resources{
									Requests: &v1alpha1.ResourceItem{
										CPU:    "1",
										Memory: "1Gi",
										GPU:    "0",
										Custom: map[string]string{},
									},
								},
							},
							"service2": {
								DynamoNamespace: nil,
								Replicas:        &[]int32{3}[0],
								Resources: &v1alpha1.Resources{
									Requests: &v1alpha1.ResourceItem{
										CPU:    "1",
										Memory: "1Gi",
										GPU:    "0",
										Custom: map[string]string{},
									},
								},
							},
						},
					},
				},
			},
			want: map[string]*v1alpha1.DynamoComponentDeployment{
				"service1": {
					ObjectMeta: metav1.ObjectMeta{
						Name:      "test-dynamographdeployment-service1",
						Namespace: "default",
						Labels: map[string]string{
							commonconsts.KubeLabelDynamoComponent:           "service1",
							commonconsts.KubeLabelDynamoNamespace:           "default-test-dynamographdeployment",
							commonconsts.KubeLabelDynamoGraphDeploymentName: "test-dynamographdeployment",
						},
					},
					Spec: v1alpha1.DynamoComponentDeploymentSpec{
						DynamoComponentDeploymentSharedSpec: v1alpha1.DynamoComponentDeploymentSharedSpec{
							ServiceName:     "service1",
							DynamoNamespace: &[]string{"default-test-dynamographdeployment"}[0],
							ComponentType:   "frontend",
							Replicas:        &[]int32{3}[0],
							Resources: &v1alpha1.Resources{
								Requests: &v1alpha1.ResourceItem{
									CPU:    "1",
									Memory: "1Gi",
									GPU:    "0",
									Custom: map[string]string{},
								},
							},
							Labels: map[string]string{
								commonconsts.KubeLabelDynamoComponent:           "service1",
								commonconsts.KubeLabelDynamoNamespace:           "default-test-dynamographdeployment",
								commonconsts.KubeLabelDynamoGraphDeploymentName: "test-dynamographdeployment",
							},
						},
					},
				},
				"service2": {
					ObjectMeta: metav1.ObjectMeta{
						Name:      "test-dynamographdeployment-service2",
						Namespace: "default",
						Labels: map[string]string{
							commonconsts.KubeLabelDynamoComponent:           "service2",
							commonconsts.KubeLabelDynamoNamespace:           "default-test-dynamographdeployment",
							commonconsts.KubeLabelDynamoGraphDeploymentName: "test-dynamographdeployment",
						},
					},
					Spec: v1alpha1.DynamoComponentDeploymentSpec{
						DynamoComponentDeploymentSharedSpec: v1alpha1.DynamoComponentDeploymentSharedSpec{
							ServiceName:     "service2",
							DynamoNamespace: &[]string{"default-test-dynamographdeployment"}[0],
							Replicas:        &[]int32{3}[0],
							Labels: map[string]string{
								commonconsts.KubeLabelDynamoComponent:           "service2",
								commonconsts.KubeLabelDynamoNamespace:           "default-test-dynamographdeployment",
								commonconsts.KubeLabelDynamoGraphDeploymentName: "test-dynamographdeployment",
							},
							Resources: &v1alpha1.Resources{
								Requests: &v1alpha1.ResourceItem{
									CPU:    "1",
									Memory: "1Gi",
									GPU:    "0",
									Custom: map[string]string{},
								},
							},
						},
					},
				},
			},
			wantErr: false,
		},
		{
			name: "Test GenerateDynamoComponentsDeployments with config from DYN_DEPLOYMENT_CONFIG env var",
			args: args{
				parentDynamoGraphDeployment: &v1alpha1.DynamoGraphDeployment{
					Name:      "test-dynamographdeployment",
					Namespace: "default",
					Spec: v1alpha1.DynamoGraphDeploymentSpec{
						Envs: []corev1.EnvVar{
							{
								Name:  "DYN_DEPLOYMENT_CONFIG",
								Value: `{"service1":{"port":8080,"ServiceArgs":{"Workers":2, "Resources":{"CPU":"2", "Memory":"2Gi", "GPU":"2"}}}}`,
							},
						},
						Services: map[string]*v1alpha1.DynamoComponentDeploymentSharedSpec{
							"service1": {
								DynamoNamespace: nil,
								ComponentType:   "frontend",
								Replicas:        &[]int32{3}[0],
								Resources: &v1alpha1.Resources{
									Requests: &v1alpha1.ResourceItem{
										CPU:    "1",
										Memory: "1Gi",
										GPU:    "0",
										Custom: map[string]string{},
									},
								},
							},
							"service2": {
								DynamoNamespace: nil,
								Replicas:        &[]int32{3}[0],
								Resources: &v1alpha1.Resources{
									Requests: &v1alpha1.ResourceItem{
										CPU:    "1",
										Memory: "1Gi",
										GPU:    "0",
										Custom: map[string]string{},
									},
								},
							},
						},
					},
				},
			},
			want: map[string]*v1alpha1.DynamoComponentDeployment{
				"service1": {
					ObjectMeta: metav1.ObjectMeta{
						Name:      "test-dynamographdeployment-service1",
						Namespace: "default",
						Labels: map[string]string{
							commonconsts.KubeLabelDynamoComponent:           "service1",
							commonconsts.KubeLabelDynamoNamespace:           "default-test-dynamographdeployment",
							commonconsts.KubeLabelDynamoGraphDeploymentName: "test-dynamographdeployment",
						},
					},
					Spec: v1alpha1.DynamoComponentDeploymentSpec{
						DynamoComponentDeploymentSharedSpec: v1alpha1.DynamoComponentDeploymentSharedSpec{
							ServiceName:     "service1",
							DynamoNamespace: &[]string{"default-test-dynamographdeployment"}[0],
							ComponentType:   "frontend",
							Replicas:        &[]int32{3}[0],
							Resources: &v1alpha1.Resources{
								Requests: &v1alpha1.ResourceItem{
									CPU:    "2",
									Memory: "2Gi",
									GPU:    "2",
									Custom: map[string]string{},
								},
								Limits: &v1alpha1.ResourceItem{
									CPU:    "2",
									Memory: "2Gi",
									GPU:    "2",
									Custom: nil,
								},
							},
							Labels: map[string]string{
								commonconsts.KubeLabelDynamoComponent:           "service1",
								commonconsts.KubeLabelDynamoNamespace:           "default-test-dynamographdeployment",
								commonconsts.KubeLabelDynamoGraphDeploymentName: "test-dynamographdeployment",
							},
							Envs: []corev1.EnvVar{
								{
									Name:  "DYN_DEPLOYMENT_CONFIG",
									Value: fmt.Sprintf(`{"service1":{"ServiceArgs":{"Resources":{"CPU":"2","GPU":"2","Memory":"2Gi"},"Workers":2},"port":%d}}`, commonconsts.DynamoServicePort),
								},
							},
						},
					},
				},
				"service2": {
					ObjectMeta: metav1.ObjectMeta{
						Name:      "test-dynamographdeployment-service2",
						Namespace: "default",
						Labels: map[string]string{
							commonconsts.KubeLabelDynamoComponent:           "service2",
							commonconsts.KubeLabelDynamoNamespace:           "default-test-dynamographdeployment",
							commonconsts.KubeLabelDynamoGraphDeploymentName: "test-dynamographdeployment",
						},
					},
					Spec: v1alpha1.DynamoComponentDeploymentSpec{
						DynamoComponentDeploymentSharedSpec: v1alpha1.DynamoComponentDeploymentSharedSpec{
							ServiceName:     "service2",
							DynamoNamespace: &[]string{"default-test-dynamographdeployment"}[0],
							Replicas:        &[]int32{3}[0],
							Labels: map[string]string{
								commonconsts.KubeLabelDynamoComponent:           "service2",
								commonconsts.KubeLabelDynamoNamespace:           "default-test-dynamographdeployment",
								commonconsts.KubeLabelDynamoGraphDeploymentName: "test-dynamographdeployment",
							},
							Resources: &v1alpha1.Resources{
								Requests: &v1alpha1.ResourceItem{
									CPU:    "1",
									Memory: "1Gi",
									GPU:    "0",
									Custom: map[string]string{},
								},
							},
							Envs: []corev1.EnvVar{
								{
									Name:  "DYN_DEPLOYMENT_CONFIG",
									Value: `{"service1":{"port":8080,"ServiceArgs":{"Workers":2, "Resources":{"CPU":"2", "Memory":"2Gi", "GPU":"2"}}}}`,
								},
							},
						},
					},
				},
			},
			wantErr: false,
		},
		{
			name: "Test GenerateDynamoComponentsDeployments with ExtraPodSpec.MainContainer Command and Args",
			args: args{
				parentDynamoGraphDeployment: &v1alpha1.DynamoGraphDeployment{
					Name:      "test-dynamographdeployment",
					Namespace: "default",
					Spec: v1alpha1.DynamoGraphDeploymentSpec{
						BackendFramework: string(BackendFrameworkSGLang),
						Services: map[string]*v1alpha1.DynamoComponentDeploymentSharedSpec{
							"service1": {
								DynamoNamespace: &[]string{"default-test-dynamographdeployment-44136fa3"}[0],
								ComponentType:   "frontend",
								Replicas:        &[]int32{3}[0],
								Resources: &v1alpha1.Resources{
									Requests: &v1alpha1.ResourceItem{
										CPU:    "1",
										Memory: "1Gi",
										GPU:    "0",
										Custom: map[string]string{},
									},
								},
								ExtraPodSpec: &v1alpha1.ExtraPodSpec{
									MainContainer: &corev1.Container{
										Command: []string{"sh", "-c"},
										Args:    []string{"echo hello world", "sleep 99999"},
									},
								},
							},
							"service2": {
								DynamoNamespace: &[]string{"default-test-dynamographdeployment-44136fa3"}[0],
								Replicas:        &[]int32{3}[0],
								Resources: &v1alpha1.Resources{
									Requests: &v1alpha1.ResourceItem{
										CPU:    "1",
										Memory: "1Gi",
										GPU:    "0",
										Custom: map[string]string{},
									},
								},
							},
						},
						Envs: []corev1.EnvVar{
							{
								Name:  "TEST_ENV",
								Value: "test-value",
							},
						},
					},
				},
			},
			want: map[string]*v1alpha1.DynamoComponentDeployment{
				"service1": {
					ObjectMeta: metav1.ObjectMeta{
						Name:      "test-dynamographdeployment-service1",
						Namespace: "default",
						Labels: map[string]string{
							commonconsts.KubeLabelDynamoComponent:           "service1",
							commonconsts.KubeLabelDynamoNamespace:           "default-test-dynamographdeployment",
							commonconsts.KubeLabelDynamoGraphDeploymentName: "test-dynamographdeployment",
						},
					},
					Spec: v1alpha1.DynamoComponentDeploymentSpec{
						BackendFramework: string(BackendFrameworkSGLang),
						DynamoComponentDeploymentSharedSpec: v1alpha1.DynamoComponentDeploymentSharedSpec{
							ServiceName:     "service1",
							DynamoNamespace: &[]string{"default-test-dynamographdeployment"}[0],
							ComponentType:   "frontend",
							Replicas:        &[]int32{3}[0],
							Resources: &v1alpha1.Resources{
								Requests: &v1alpha1.ResourceItem{
									CPU:    "1",
									Memory: "1Gi",
									GPU:    "0",
									Custom: map[string]string{},
								},
							},
							Labels: map[string]string{
								commonconsts.KubeLabelDynamoComponent:           "service1",
								commonconsts.KubeLabelDynamoNamespace:           "default-test-dynamographdeployment",
								commonconsts.KubeLabelDynamoGraphDeploymentName: "test-dynamographdeployment",
							},
							ExtraPodSpec: &v1alpha1.ExtraPodSpec{
								MainContainer: &corev1.Container{
									Command: []string{"sh", "-c"},
									Args:    []string{"echo hello world", "sleep 99999"},
								},
							},
							Envs: []corev1.EnvVar{
								{
									Name:  "TEST_ENV",
									Value: "test-value",
								},
							},
						},
					},
				},
				"service2": {
					ObjectMeta: metav1.ObjectMeta{
						Name:      "test-dynamographdeployment-service2",
						Namespace: "default",
						Labels: map[string]string{
							commonconsts.KubeLabelDynamoComponent:           "service2",
							commonconsts.KubeLabelDynamoNamespace:           "default-test-dynamographdeployment",
							commonconsts.KubeLabelDynamoGraphDeploymentName: "test-dynamographdeployment",
						},
					},
					Spec: v1alpha1.DynamoComponentDeploymentSpec{
						BackendFramework: string(BackendFrameworkSGLang),
						DynamoComponentDeploymentSharedSpec: v1alpha1.DynamoComponentDeploymentSharedSpec{
							ServiceName:     "service2",
							DynamoNamespace: &[]string{"default-test-dynamographdeployment"}[0],
							Replicas:        &[]int32{3}[0],
							Labels: map[string]string{
								commonconsts.KubeLabelDynamoComponent:           "service2",
								commonconsts.KubeLabelDynamoNamespace:           "default-test-dynamographdeployment",
								commonconsts.KubeLabelDynamoGraphDeploymentName: "test-dynamographdeployment",
							},
							Resources: &v1alpha1.Resources{
								Requests: &v1alpha1.ResourceItem{
									CPU:    "1",
									Memory: "1Gi",
									GPU:    "0",
									Custom: map[string]string{},
								},
							},
							Envs: []corev1.EnvVar{
								{
									Name:  "TEST_ENV",
									Value: "test-value",
								},
							},
						},
					},
				},
			},
			wantErr: false,
		},
		{
			name: "Test GenerateDynamoComponentsDeployments with Discover Backend and Metrics Annotatitions",
			args: args{
				parentDynamoGraphDeployment: &v1alpha1.DynamoGraphDeployment{
					Name:      "test-dynamographdeployment",
					Namespace: "default",
					Annotations: map[string]string{
						commonconsts.KubeAnnotationEnableMetrics:          "false",
						commonconsts.KubeAnnotationDynamoDiscoveryBackend: "test",
					},
					Spec: v1alpha1.DynamoGraphDeploymentSpec{
						BackendFramework: string(BackendFrameworkSGLang),
						Services: map[string]*v1alpha1.DynamoComponentDeploymentSharedSpec{
							"service1": {
								DynamoNamespace: &[]string{"default-test-dynamographdeployment-44136fa3"}[0],
								ComponentType:   "frontend",
								Replicas:        &[]int32{3}[0],
								Resources: &v1alpha1.Resources{
									Requests: &v1alpha1.ResourceItem{
										CPU:    "1",
										Memory: "1Gi",
										GPU:    "0",
										Custom: map[string]string{},
									},
								},
							},
						},
					},
				},
			},
			want: map[string]*v1alpha1.DynamoComponentDeployment{
				"service1": {
					ObjectMeta: metav1.ObjectMeta{
						Name:      "test-dynamographdeployment-service1",
						Namespace: "default",
						Labels: map[string]string{
							commonconsts.KubeLabelDynamoComponent:           "service1",
							commonconsts.KubeLabelDynamoNamespace:           "default-test-dynamographdeployment",
							commonconsts.KubeLabelDynamoGraphDeploymentName: "test-dynamographdeployment",
						},
					},
					Spec: v1alpha1.DynamoComponentDeploymentSpec{
						BackendFramework: string(BackendFrameworkSGLang),
						DynamoComponentDeploymentSharedSpec: v1alpha1.DynamoComponentDeploymentSharedSpec{
							Annotations: map[string]string{
								commonconsts.KubeAnnotationEnableMetrics:          "false",
								commonconsts.KubeAnnotationDynamoDiscoveryBackend: "test",
							},
							ServiceName:     "service1",
							DynamoNamespace: &[]string{"default-test-dynamographdeployment"}[0],
							ComponentType:   "frontend",
							Replicas:        &[]int32{3}[0],
							Resources: &v1alpha1.Resources{
								Requests: &v1alpha1.ResourceItem{
									CPU:    "1",
									Memory: "1Gi",
									GPU:    "0",
									Custom: map[string]string{},
								},
							},
							Labels: map[string]string{
								commonconsts.KubeLabelDynamoComponent:           "service1",
								commonconsts.KubeLabelDynamoNamespace:           "default-test-dynamographdeployment",
								commonconsts.KubeLabelDynamoGraphDeploymentName: "test-dynamographdeployment",
							},
						},
					},
				},
			},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			converted := betaDGD(t, tt.args.parentDynamoGraphDeployment)
			got, err := GenerateDynamoComponentsDeployments(converted, nil, nil, RollingUpdateContext{})
			if (err != nil) != tt.wantErr {
				t.Errorf("GenerateDynamoComponentsDeployments() error = %v, wantErr %v", err, tt.wantErr)
				return
			}
			want := normalizeGeneratedDCDMap(betaDCDMap(t, tt.want))
			got = normalizeGeneratedDCDMap(got)
			if diff := cmp.Diff(want, got); diff != "" {
				t.Errorf("GenerateDynamoComponentsDeployments() mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func Test_GetDynamoComponentDeploymentsGlobalNamespace(t *testing.T) {
	dgd := &v1alpha1.DynamoGraphDeployment{
		Name:      "test-dynamographdeployment",
		Namespace: "default",
		Spec: v1alpha1.DynamoGraphDeploymentSpec{
			BackendFramework: string(BackendFrameworkSGLang),
			Services: map[string]*v1alpha1.DynamoComponentDeploymentSharedSpec{
				"service1": {
					ComponentType:         "frontend",
					GlobalDynamoNamespace: true,
					Replicas:              &[]int32{3}[0],
				},
				"service2": {
					ComponentType: "worker",
					Replicas:      &[]int32{3}[0],
				},
			},
		},
	}

	converted := betaDGD(t, dgd)
	got, err := GenerateDynamoComponentsDeployments(converted, nil, nil, RollingUpdateContext{})
	if !assert.NoError(t, err) {
		return
	}

	if !assert.Len(t, got, 2) {
		return
	}

	for _, d := range got {
		switch d.Spec.ComponentType {
		case commonconsts.ComponentTypeFrontend:
			assert.Equal(t, commonconsts.GlobalDynamoNamespace, d.Labels[commonconsts.KubeLabelDynamoNamespace])
		case commonconsts.ComponentTypeWorker:
			expectedNamespace := fmt.Sprintf("%s-%s", dgd.Namespace, dgd.Name)
			assert.Equal(t, expectedNamespace, d.Labels[commonconsts.KubeLabelDynamoNamespace])
		default:
			t.Errorf("unexpected component type: %s", d.Spec.ComponentType)
		}
	}
}

func TestGenerateDynamoComponentsDeployments_UsesDynDeploymentWorkers(t *testing.T) {
	tests := []struct {
		name              string
		componentReplicas *int32
		wantReplicas      int32
	}{
		{
			name:         "dyn config workers used when component replicas omitted",
			wantReplicas: 2,
		},
		{
			name:              "component replicas override dyn config workers",
			componentReplicas: new(int32(3)),
			wantReplicas:      3,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			const (
				dgdName       = "test-dgd"
				componentName = "service1"
			)
			dgd := &v1beta1.DynamoGraphDeployment{
				Name:      dgdName,
				Namespace: "default",
				Spec: v1beta1.DynamoGraphDeploymentSpec{
					Env: []corev1.EnvVar{{
						Name:  commonconsts.DynamoDeploymentConfigEnvVar,
						Value: fmt.Sprintf(`{"%s":{"ServiceArgs":{"workers":2}}}`, componentName),
					}},
					Components: []v1beta1.DynamoComponentDeploymentSharedSpec{{
						ComponentName: componentName,
						ComponentType: v1beta1.ComponentTypeFrontend,
						Replicas:      tt.componentReplicas,
					}},
				},
			}

			dcds, err := GenerateDynamoComponentsDeployments(dgd, nil, nil, RollingUpdateContext{})
			require.NoError(t, err)
			dcd, ok := dcds[componentName]
			require.True(t, ok, "expected generated DCD for component %q", componentName)
			require.NotNil(t, dcd.Spec.Replicas)
			assert.Equal(t, tt.wantReplicas, *dcd.Spec.Replicas)
		})
	}
}

func TestAppendMissingPVCVolumesForMountsAddsMissingPVCs(t *testing.T) {
	volumes := []corev1.Volume{
		{Name: "config", ConfigMap: &corev1.ConfigMapVolumeSource{}},
		{Name: "cache", PersistentVolumeClaim: &corev1.PersistentVolumeClaimVolumeSource{ClaimName: "cache-pvc"}},
	}
	mounts := []corev1.VolumeMount{
		{Name: "cache", MountPath: "/cache"},
		{Name: "cache", MountPath: "/cache-copy"},
		{Name: "model-cache", MountPath: "/models"},
		{Name: "model-cache", MountPath: "/models-copy"},
	}

	got := appendMissingPVCVolumesForMounts(volumes, mounts)

	require.Len(t, got, 3)
	assert.Equal(t, "cache", got[0].Name)
	assert.Equal(t, "model-cache", got[1].Name)
	require.NotNil(t, got[1].PersistentVolumeClaim)
	assert.Equal(t, "model-cache", got[1].PersistentVolumeClaim.ClaimName)
	assert.Equal(t, "config", got[2].Name)
}

func TestAppendMissingPVCVolumesForMountsKeepsRepeatedVolumeMountsUnique(t *testing.T) {
	volumes := []corev1.Volume{
		{Name: "shared-model", PersistentVolumeClaim: &corev1.PersistentVolumeClaimVolumeSource{ClaimName: "model-cache-pvc"}},
	}
	mounts := []corev1.VolumeMount{
		{Name: "shared-model", MountPath: "/model-store", SubPath: "models/glm"},
		{Name: "shared-model", MountPath: "/cache/sglang", SubPath: "cache/sglang/glm"},
	}

	got := appendMissingPVCVolumesForMounts(volumes, mounts)

	require.Len(t, got, 1)
	assert.Equal(t, "shared-model", got[0].Name)
	require.NotNil(t, got[0].PersistentVolumeClaim)
	assert.Equal(t, "model-cache-pvc", got[0].PersistentVolumeClaim.ClaimName)
}

func TestGenerateDynamoComponentsDeployments_PropagatesPreservedAlphaServiceAnnotations(t *testing.T) {
	className := "nginx"
	alpha := &v1alpha1.DynamoGraphDeployment{
		Name:      "test-dgd",
		Namespace: "default",
		Spec: v1alpha1.DynamoGraphDeploymentSpec{
			Services: map[string]*v1alpha1.DynamoComponentDeploymentSharedSpec{
				"frontend": {
					ServiceName:      "frontend",
					DynamoNamespace:  new("custom-ns"),
					ComponentType:    commonconsts.ComponentTypeFrontend,
					SubComponentType: "legacy-sub",
					Annotations:      map[string]string{"legacy-annotation": "kept"},
					Labels:           map[string]string{"legacy-label": "kept"},
					Ingress: &v1alpha1.IngressSpec{
						Enabled:                    true,
						Host:                       "legacy.example",
						IngressControllerClassName: &className,
					},
				},
			},
		},
	}
	beta := &v1beta1.DynamoGraphDeployment{}
	require.NoError(t, alpha.ConvertTo(beta))

	got, err := GenerateDynamoComponentsDeployments(beta, nil, nil, RollingUpdateContext{})
	require.NoError(t, err)
	dcd := got["frontend"]
	require.NotNil(t, dcd)

	assert.Equal(t, "custom-ns", GetDCDDynamoNamespace(dcd))
	assert.Equal(t, "legacy-sub", GetDCDSubComponentType(dcd))
	assert.Equal(t, map[string]string{"legacy-annotation": "kept"}, GetDCDPreservedAlphaAnnotations(dcd))
	assert.Equal(t, map[string]string{"legacy-label": "kept"}, GetDCDPreservedAlphaLabels(dcd))
	ingressSpec, ok, err := GetDCDPreservedAlphaIngressSpec(dcd)
	require.NoError(t, err)
	require.True(t, ok)
	assert.Equal(t, "legacy.example", ingressSpec.Host)
	assert.Equal(t, "nginx", ptr.Deref(ingressSpec.IngressControllerClassName, ""))
}

func TestGenerateDynamoComponentsDeployments_AddsTopologyLabelAnnotationToWorkers(t *testing.T) {
	labelKey := testTopologyLabelKey
	dgd := &v1beta1.DynamoGraphDeployment{
		Name:      "test-dgd",
		Namespace: "default",
		Spec: v1beta1.DynamoGraphDeploymentSpec{
			BackendFramework: "vllm",
			Components: []v1beta1.DynamoComponentDeploymentSharedSpec{
				{ComponentName: "worker", ComponentType: v1beta1.ComponentTypeWorker},
				{ComponentName: "frontend", ComponentType: v1beta1.ComponentTypeFrontend},
			},
			Experimental: &v1beta1.DynamoGraphDeploymentExperimentalSpec{
				KvTransferPolicy: &v1beta1.KvTransferPolicy{
					LabelKey:    labelKey,
					Domain:      "zone",
					Enforcement: v1beta1.KvTransferEnforcementRequired,
				},
			},
		},
	}

	dcds, err := GenerateDynamoComponentsDeployments(dgd, nil, nil, RollingUpdateContext{})
	require.NoError(t, err)

	worker := dcds["worker"]
	require.NotNil(t, worker)
	assert.Equal(t, labelKey, worker.Annotations[commonconsts.KubeAnnotationTopologyLabelKey])
	assert.Equal(t, labelKey, GetDCDKubeAnnotations(worker)[commonconsts.KubeAnnotationTopologyLabelKey])

	frontend := dcds["frontend"]
	require.NotNil(t, frontend)
	assert.NotContains(t, frontend.Annotations, commonconsts.KubeAnnotationTopologyLabelKey)
	assert.NotContains(t, GetDCDKubeAnnotations(frontend), commonconsts.KubeAnnotationTopologyLabelKey)
}

func TestGenerateDynamoComponentsDeployments_AddsClusterTopologyAnnotationToWorkers(t *testing.T) {
	dgd := &v1beta1.DynamoGraphDeployment{
		Name:      "test-dgd",
		Namespace: "default",
		Spec: v1beta1.DynamoGraphDeploymentSpec{
			BackendFramework: "vllm",
			Components: []v1beta1.DynamoComponentDeploymentSharedSpec{
				{ComponentName: "worker", ComponentType: v1beta1.ComponentTypeWorker},
				{ComponentName: "frontend", ComponentType: v1beta1.ComponentTypeFrontend},
			},
			Experimental: &v1beta1.DynamoGraphDeploymentExperimentalSpec{
				KvTransferPolicy: &v1beta1.KvTransferPolicy{
					ClusterTopologyName: "grove-topology",
					Domain:              "rack",
					Enforcement:         v1beta1.KvTransferEnforcementRequired,
				},
			},
		},
	}

	dcds, err := GenerateDynamoComponentsDeployments(dgd, nil, nil, RollingUpdateContext{})
	require.NoError(t, err)

	worker := dcds["worker"]
	require.NotNil(t, worker)
	assert.Equal(t, "grove-topology", worker.Annotations[commonconsts.KubeAnnotationTopologyClusterTopologyName])
	assert.Equal(t, "grove-topology", GetDCDKubeAnnotations(worker)[commonconsts.KubeAnnotationTopologyClusterTopologyName])
	assert.NotContains(t, worker.Annotations, commonconsts.KubeAnnotationTopologyLabelKey)
	assert.NotContains(t, GetDCDKubeAnnotations(worker), commonconsts.KubeAnnotationTopologyLabelKey)

	frontend := dcds["frontend"]
	require.NotNil(t, frontend)
	assert.NotContains(t, frontend.Annotations, commonconsts.KubeAnnotationTopologyClusterTopologyName)
	assert.NotContains(t, GetDCDKubeAnnotations(frontend), commonconsts.KubeAnnotationTopologyClusterTopologyName)
}

func TestTopologyLabelMetadataFromConvertedAlphaDGD(t *testing.T) {
	labelKey := testTopologyLabelKey
	alpha := &v1alpha1.DynamoGraphDeployment{
		Name:      "test-dgd",
		Namespace: "default",
		Spec: v1alpha1.DynamoGraphDeploymentSpec{
			BackendFramework: "vllm",
			Annotations: map[string]string{
				commonconsts.KubeAnnotationTopologyLabelKey: "wrong-from-dgd-spec",
			},
			Labels: map[string]string{
				commonconsts.KubeLabelDynamoGraphDeploymentName: "wrong-from-dgd-spec",
				commonconsts.KubeLabelDynamoComponent:           "wrong-from-dgd-spec",
			},
			Services: map[string]*v1alpha1.DynamoComponentDeploymentSharedSpec{
				"prefill": {
					ComponentType:    commonconsts.ComponentTypeWorker,
					SubComponentType: commonconsts.ComponentTypePrefill,
					Annotations: map[string]string{
						commonconsts.KubeAnnotationTopologyLabelKey: "wrong-from-alpha-service",
					},
					Labels: map[string]string{
						commonconsts.KubeLabelDynamoGraphDeploymentName: "wrong-from-alpha-service",
						commonconsts.KubeLabelDynamoComponent:           "wrong-from-alpha-service",
					},
					ExtraPodMetadata: &v1alpha1.ExtraPodMetadata{
						Annotations: map[string]string{
							commonconsts.KubeAnnotationTopologyLabelKey: "wrong-from-extra-metadata",
						},
						Labels: map[string]string{
							commonconsts.KubeLabelDynamoGraphDeploymentName: "wrong-from-extra-metadata",
							commonconsts.KubeLabelDynamoComponent:           "wrong-from-extra-metadata",
						},
					},
				},
				"frontend": {
					ComponentType: commonconsts.ComponentTypeFrontend,
				},
			},
			Experimental: &v1alpha1.DynamoGraphDeploymentExperimentalSpec{
				KvTransferPolicy: &v1alpha1.KvTransferPolicy{
					LabelKey:    labelKey,
					Domain:      v1alpha1.TopologyDomain("zone"),
					Enforcement: v1alpha1.KvTransferEnforcementRequired,
				},
			},
		},
	}
	beta := &v1beta1.DynamoGraphDeployment{}
	require.NoError(t, alpha.ConvertTo(beta))

	dcds, err := GenerateDynamoComponentsDeployments(beta, nil, nil, RollingUpdateContext{})
	require.NoError(t, err)
	prefillDCD := dcds["prefill"]
	require.NotNil(t, prefillDCD)
	assert.Equal(t, labelKey, prefillDCD.Annotations[commonconsts.KubeAnnotationTopologyLabelKey])
	assert.Equal(t, labelKey, GetDCDKubeAnnotations(prefillDCD)[commonconsts.KubeAnnotationTopologyLabelKey])

	prefillDCDLabels := GetDCDKubeLabels(prefillDCD)
	assert.Equal(t, "test-dgd", prefillDCDLabels[commonconsts.KubeLabelDynamoGraphDeploymentName])
	assert.Equal(t, "prefill", prefillDCDLabels[commonconsts.KubeLabelDynamoComponent])
	frontendDCD := dcds["frontend"]
	require.NotNil(t, frontendDCD)
	assert.NotContains(t, frontendDCD.Annotations, commonconsts.KubeAnnotationTopologyLabelKey)
	assert.NotContains(t, GetDCDKubeAnnotations(frontendDCD), commonconsts.KubeAnnotationTopologyLabelKey)

	pcs, err := GenerateGrovePodCliqueSet(
		context.Background(),
		beta, nil,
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
	cliques := make(map[string]*grovev1alpha1.PodCliqueTemplateSpec)
	for _, clique := range pcs.Spec.Template.Cliques {
		cliques[clique.Name] = clique
	}
	require.Contains(t, cliques, "prefill")
	assert.Equal(t, labelKey, cliques["prefill"].Annotations[commonconsts.KubeAnnotationTopologyLabelKey])
	assert.Equal(t, "test-dgd", cliques["prefill"].Labels[commonconsts.KubeLabelDynamoGraphDeploymentName])
	assert.Equal(t, "prefill", cliques["prefill"].Labels[commonconsts.KubeLabelDynamoComponent])
	assert.NotContains(t, cliques["frontend"].Annotations, commonconsts.KubeAnnotationTopologyLabelKey)
}

func TestGenerateDynamoComponentsDeployments_SkipsTopologyLabelAnnotationWithoutLabelKey(t *testing.T) {
	dgd := &v1beta1.DynamoGraphDeployment{
		Name:      "test-dgd",
		Namespace: "default",
		Spec: v1beta1.DynamoGraphDeploymentSpec{
			BackendFramework: "vllm",
			Components: []v1beta1.DynamoComponentDeploymentSharedSpec{
				{ComponentName: "worker", ComponentType: v1beta1.ComponentTypeWorker},
			},
			Experimental: &v1beta1.DynamoGraphDeploymentExperimentalSpec{
				KvTransferPolicy: &v1beta1.KvTransferPolicy{
					Domain:      "zone",
					Enforcement: v1beta1.KvTransferEnforcementRequired,
				},
			},
		},
	}

	dcds, err := GenerateDynamoComponentsDeployments(dgd, nil, nil, RollingUpdateContext{})
	require.NoError(t, err)

	worker := dcds["worker"]
	require.NotNil(t, worker)
	assert.NotContains(t, worker.Annotations, commonconsts.KubeAnnotationTopologyLabelKey)
	assert.NotContains(t, GetDCDKubeAnnotations(worker), commonconsts.KubeAnnotationTopologyLabelKey)
}

func TestGenerateGrovePodCliqueSet_InheritsGraphFrameworkForCompilationCache(t *testing.T) {
	t.Log("Build a 1.8.0-origin graph with no explicit framework: a sibling infers vLLM and the cache worker runs a custom module")
	dgd := &v1beta1.DynamoGraphDeployment{
		Name:      "test-dgd",
		Namespace: "default",
		Annotations: map[string]string{
			commonconsts.KubeAnnotationDynamoOperatorOriginVersion: "1.8.0",
		},
		Spec: v1beta1.DynamoGraphDeploymentSpec{
			Components: []v1beta1.DynamoComponentDeploymentSharedSpec{
				{
					ComponentName: "sibling", ComponentType: v1beta1.ComponentTypeWorker,
					PodTemplate: &corev1.PodTemplateSpec{Spec: corev1.PodSpec{Containers: []corev1.Container{{
						Name: commonconsts.MainContainerName, Image: "runtime:1.6.0",
						Command: []string{"python3", "-m", "dynamo.vllm"},
						Args:    []string{"--model", "Qwen/Qwen3-0.6B"},
					}}}},
				},
				{
					ComponentName: "worker", ComponentType: v1beta1.ComponentTypeWorker,
					PodTemplate: &corev1.PodTemplateSpec{Spec: corev1.PodSpec{Containers: []corev1.Container{{
						Name: commonconsts.MainContainerName, Image: "runtime:1.6.0",
						Command: []string{"python3", "-m", "my_custom_worker"},
						Args:    []string{"--model", "Qwen/Qwen3-0.6B"},
					}}}},
					CompilationCache: &v1beta1.CompilationCacheConfig{PVCName: "compile-cache"},
				},
			},
		},
	}

	t.Log("Render the PodCliqueSet; the cache worker inherits the sibling's vLLM default mount")
	pcs, err := GenerateGrovePodCliqueSet(
		context.Background(),
		dgd, nil,
		&configv1alpha1.OperatorConfiguration{},
		&controller_common.RuntimeConfig{},
		nil, nil, nil, nil, false, nil,
	)
	require.NoError(t, err)
	var workerClique *grovev1alpha1.PodCliqueTemplateSpec
	for _, clique := range pcs.Spec.Template.Cliques {
		if clique.Name == "worker" {
			workerClique = clique
		}
	}
	require.NotNil(t, workerClique)
	var main *corev1.Container
	for i := range workerClique.Spec.PodSpec.Containers {
		if workerClique.Spec.PodSpec.Containers[i].Name == commonconsts.MainContainerName {
			main = &workerClique.Spec.PodSpec.Containers[i]
		}
	}
	require.NotNil(t, main)
	assert.Contains(t, main.VolumeMounts, corev1.VolumeMount{Name: "compile-cache", MountPath: commonconsts.DefaultVLLMCacheMountPoint})
}

func TestGenerateGrovePodCliqueSet_LegacyOriginPreservesCustomWorkerRendering(t *testing.T) {
	t.Log("Build a legacy-origin graph with no explicit framework and no compilation cache: a sibling infers TRT-LLM and the custom worker is multinode")
	dgd := &v1beta1.DynamoGraphDeployment{
		Name:      "test-dgd",
		Namespace: "default",
		Annotations: map[string]string{
			commonconsts.KubeAnnotationDynamoOperatorOriginVersion: "1.7.0",
		},
		Spec: v1beta1.DynamoGraphDeploymentSpec{
			Components: []v1beta1.DynamoComponentDeploymentSharedSpec{
				{
					ComponentName: "sibling", ComponentType: v1beta1.ComponentTypeWorker,
					PodTemplate: &corev1.PodTemplateSpec{Spec: corev1.PodSpec{Containers: []corev1.Container{{
						Name: commonconsts.MainContainerName, Image: "runtime:1.6.0",
						Command: []string{"python3", "-m", "dynamo.trtllm"},
						Args:    []string{"--model", "Qwen/Qwen3-0.6B"},
					}}}},
				},
				{
					ComponentName: "custom", ComponentType: v1beta1.ComponentTypeWorker,
					Multinode: &v1beta1.MultinodeSpec{NodeCount: 2},
					PodTemplate: &corev1.PodTemplateSpec{Spec: corev1.PodSpec{Containers: []corev1.Container{{
						Name: commonconsts.MainContainerName, Image: "custom-runtime:1.6.0",
						Command: []string{"python3", "-m", "my_custom_worker"},
						Args:    []string{"--model", "Qwen/Qwen3-0.6B"},
					}}}},
				},
			},
		},
	}

	t.Log("Render the PodCliqueSet; the legacy-origin custom worker keeps its authored launch and gets no SSH wrapping")
	pcs, err := GenerateGrovePodCliqueSet(
		context.Background(),
		dgd, nil,
		&configv1alpha1.OperatorConfiguration{},
		&controller_common.RuntimeConfig{},
		nil, nil, nil, nil, false, nil,
	)
	require.NoError(t, err)
	cliques := map[string]*grovev1alpha1.PodCliqueTemplateSpec{}
	for _, clique := range pcs.Spec.Template.Cliques {
		cliques[clique.Name] = clique
	}
	require.Contains(t, cliques, "custom-ldr")
	require.Contains(t, cliques, "custom-wkr")
	for _, cliqueName := range []string{"custom-ldr", "custom-wkr"} {
		clique := cliques[cliqueName]
		var main *corev1.Container
		for i := range clique.Spec.PodSpec.Containers {
			if clique.Spec.PodSpec.Containers[i].Name == commonconsts.MainContainerName {
				main = &clique.Spec.PodSpec.Containers[i]
			}
		}
		require.NotNil(t, main)
		assert.Equal(t, []string{"python3", "-m", "my_custom_worker"}, main.Command, cliqueName)
		assert.Equal(t, []string{"--model", "Qwen/Qwen3-0.6B"}, main.Args, cliqueName)
		for _, mount := range main.VolumeMounts {
			assert.NotEqual(t, "/ssh-pk", mount.MountPath, cliqueName)
		}
		for _, volume := range clique.Spec.PodSpec.Volumes {
			assert.Nil(t, volume.Secret, cliqueName)
		}
	}
}

func TestServingPathBackendFramework(t *testing.T) {
	worker := &v1beta1.DynamoComponentDeploymentSharedSpec{ComponentName: "worker", ComponentType: v1beta1.ComponentTypeWorker}
	lpxWorker := &v1beta1.DynamoComponentDeploymentSharedSpec{ComponentName: "lpx", ComponentType: v1beta1.ComponentTypeLPX}
	for _, tc := range []struct {
		name          string
		origin        string
		specFramework string
		component     *v1beta1.DynamoComponentDeploymentSharedSpec
		grovePathway  bool
		dsSelection   map[string]string
		want          string
	}{
		{name: "new origin inherits the graph-wide framework on the Grove path", origin: "1.8.0", component: worker, grovePathway: true, want: "vllm"},
		{name: "legacy Grove component keeps the authored graph framework", origin: "1.7.0", component: worker, grovePathway: true, want: ""},
		{name: "legacy Grove component keeps an explicit authored framework", origin: "1.7.0", specFramework: "sglang", component: worker, grovePathway: true, want: "sglang"},
		{name: "graph without an origin annotation keeps the authored framework", component: worker, grovePathway: true, want: ""},
		{name: "legacy DisaggregatedSet-selected role keeps the authored framework", origin: "1.7.0", component: worker, dsSelection: map[string]string{"worker": "prefill"}, want: ""},
		{name: "legacy unselected component inherits the graph-wide framework", origin: "1.7.0", component: worker, dsSelection: map[string]string{"other": "prefill"}, want: "vllm"},
		{name: "legacy DCD-path component inherits the graph-wide framework", origin: "1.7.0", component: worker, want: "vllm"},
		{name: "legacy externally managed Grove component inherits the graph-wide framework", origin: "1.7.0", component: lpxWorker, grovePathway: true, want: "vllm"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dgd := &v1beta1.DynamoGraphDeployment{Name: "test-dgd", Namespace: "default"}
			dgd.Spec.BackendFramework = tc.specFramework
			if tc.origin != "" {
				dgd.Annotations = map[string]string{commonconsts.KubeAnnotationDynamoOperatorOriginVersion: tc.origin}
			}
			require.Equal(t, tc.want, ServingPathBackendFramework(dgd, tc.component, "vllm", tc.grovePathway, tc.dsSelection))
		})
	}
}

func TestGenerateGrovePodCliqueSet_AddsTopologyLabelAnnotationToWorkerCliques(t *testing.T) {
	labelKey := testTopologyLabelKey
	dgd := &v1beta1.DynamoGraphDeployment{
		Name:      "test-dgd",
		Namespace: "default",
		Spec: v1beta1.DynamoGraphDeploymentSpec{
			BackendFramework: "vllm",
			Components: []v1beta1.DynamoComponentDeploymentSharedSpec{
				{ComponentName: "worker", ComponentType: v1beta1.ComponentTypeWorker},
				{ComponentName: "frontend", ComponentType: v1beta1.ComponentTypeFrontend},
			},
			Experimental: &v1beta1.DynamoGraphDeploymentExperimentalSpec{
				KvTransferPolicy: &v1beta1.KvTransferPolicy{
					LabelKey:    labelKey,
					Domain:      "zone",
					Enforcement: v1beta1.KvTransferEnforcementRequired,
				},
			},
		},
	}

	got, err := GenerateGrovePodCliqueSet(
		context.Background(),
		dgd, nil,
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

	cliques := make(map[string]*grovev1alpha1.PodCliqueTemplateSpec)
	for _, clique := range got.Spec.Template.Cliques {
		cliques[clique.Name] = clique
	}

	require.Contains(t, cliques, "worker")
	require.Contains(t, cliques, "frontend")
	assert.Equal(t, labelKey, cliques["worker"].Annotations[commonconsts.KubeAnnotationTopologyLabelKey])
	assert.NotContains(t, cliques["frontend"].Annotations, commonconsts.KubeAnnotationTopologyLabelKey)
}

func TestGenerateGrovePodCliqueSet_ProjectsClusterTopologyDomainsToWorkerCliques(t *testing.T) {
	scheme := runtime.NewScheme()
	require.NoError(t, corev1.AddToScheme(scheme))
	require.NoError(t, grovev1alpha1.AddToScheme(scheme))
	clusterTopology := &grovev1alpha1.ClusterTopologyBinding{
		Name: "grove-topology",
		Spec: grovev1alpha1.ClusterTopologyBindingSpec{
			Levels: []grovev1alpha1.TopologyLevel{
				{Domain: grovev1alpha1.TopologyDomainZone, Key: "topology.kubernetes.io/zone"},
				{Domain: grovev1alpha1.TopologyDomainRack, Key: "nvidia.com/rack"},
			},
		},
	}
	kubeClient := fake.NewClientBuilder().WithScheme(scheme).WithObjects(clusterTopology).Build()
	dgd := &v1beta1.DynamoGraphDeployment{
		Name:      "test-dgd",
		Namespace: "default",
		Spec: v1beta1.DynamoGraphDeploymentSpec{
			BackendFramework: "vllm",
			Components: []v1beta1.DynamoComponentDeploymentSharedSpec{
				{ComponentName: "worker", ComponentType: v1beta1.ComponentTypeWorker},
				{ComponentName: "frontend", ComponentType: v1beta1.ComponentTypeFrontend},
			},
			Experimental: &v1beta1.DynamoGraphDeploymentExperimentalSpec{
				KvTransferPolicy: &v1beta1.KvTransferPolicy{
					ClusterTopologyName: "grove-topology",
					Domain:              "rack",
					Enforcement:         v1beta1.KvTransferEnforcementRequired,
				},
			},
		},
	}

	operatorConfig := &configv1alpha1.OperatorConfiguration{}
	runtimeConfig := &controller_common.RuntimeConfig{}
	got, err := GenerateGrovePodCliqueSet(
		context.Background(),
		dgd, nil,
		operatorConfig,
		runtimeConfig,
		kubeClient,
		nil,
		nil,
		nil,
		false,
		nil,
	)
	require.NoError(t, err)

	cliques := make(map[string]*grovev1alpha1.PodCliqueTemplateSpec)
	for _, clique := range got.Spec.Template.Cliques {
		cliques[clique.Name] = clique
	}

	require.Contains(t, cliques, "worker")
	require.Contains(t, cliques, "frontend")
	worker := cliques["worker"]
	assert.Equal(t, "grove-topology", worker.Annotations[commonconsts.KubeAnnotationTopologyClusterTopologyName])
	assert.NotContains(t, worker.Annotations, commonconsts.KubeAnnotationTopologyLabelKey)

	envMap := envVarsToMap(worker.Spec.PodSpec.Containers[0].Env)
	assert.Equal(t, "rack", envMap[commonconsts.EnvKvTransferDomain])
	assert.Equal(t, "true", envMap[commonconsts.EnvTopologyEnabled])
	assert.NotContains(t, envMap, "DYN_TOPOLOGY_DOMAIN")

	topologyItems := map[string]string{}
	for _, volume := range worker.Spec.PodSpec.Volumes {
		if volume.Name != topologyVolumeName {
			continue
		}
		require.NotNil(t, volume.DownwardAPI)
		for _, item := range volume.DownwardAPI.Items {
			topologyItems[item.Path] = item.FieldRef.FieldPath
		}
	}
	assert.Equal(t, map[string]string{
		"zone": "metadata.labels['" + commonconsts.DynamoTopologyLabelKey("zone") + "']",
		"rack": "metadata.labels['" + commonconsts.DynamoTopologyLabelKey("rack") + "']",
	}, topologyItems)
	assert.NotContains(t, cliques["frontend"].Annotations, commonconsts.KubeAnnotationTopologyClusterTopologyName)
	assert.False(t, hasTopologyLabelVolume(cliques["frontend"].Spec.PodSpec.Volumes))
}

func TestGetDGDComponentResourceLabelsDoesNotSynthesizeLegacySubComponentType(t *testing.T) {
	for _, componentType := range []v1beta1.ComponentType{v1beta1.ComponentTypeDecode, v1beta1.ComponentTypePrefill} {
		t.Run(string(componentType), func(t *testing.T) {
			component := v1beta1.DynamoComponentDeploymentSharedSpec{
				ComponentName: "worker",
				ComponentType: componentType,
				PodTemplate:   &corev1.PodTemplateSpec{},
			}
			dgd := &v1beta1.DynamoGraphDeployment{
				Spec: v1beta1.DynamoGraphDeploymentSpec{
					Components: []v1beta1.DynamoComponentDeploymentSharedSpec{component},
				},
			}
			original := dgd.DeepCopy()
			labels := GetDGDComponentResourceLabels(dgd, "worker", &dgd.Spec.Components[0])
			require.NotContains(t, labels, commonconsts.KubeLabelDynamoSubComponentType)
			podLabels := GetDGDComponentPodLabels(dgd, "worker", &dgd.Spec.Components[0])
			require.Equal(t, string(componentType), podLabels[commonconsts.KubeLabelDynamoSubComponentType])
			require.Equal(t, original, dgd)

			dgd.Spec.Components[0].PodTemplate.Labels = map[string]string{
				commonconsts.KubeLabelDynamoSubComponentType: "custom",
			}
			labels = GetDGDComponentResourceLabels(dgd, "worker", &dgd.Spec.Components[0])
			require.Equal(t, "custom", labels[commonconsts.KubeLabelDynamoSubComponentType])
			podLabels = GetDGDComponentPodLabels(dgd, "worker", &dgd.Spec.Components[0])
			require.Equal(t, "custom", podLabels[commonconsts.KubeLabelDynamoSubComponentType])
		})
	}
}

func TestGeneratePodMetadata_UsePreservedAlphaDGDServiceMetadata(t *testing.T) {
	alpha := &v1alpha1.DynamoGraphDeployment{
		Name:      "test-dgd",
		Namespace: "default",
		Spec: v1alpha1.DynamoGraphDeploymentSpec{
			Annotations: map[string]string{
				"dgd-annotation":          "from-dgd",
				"legacy-annotation":       "from-dgd",
				"pod-template-annotation": "from-dgd",
			},
			Services: map[string]*v1alpha1.DynamoComponentDeploymentSharedSpec{
				"worker": {
					ComponentType:    commonconsts.ComponentTypeWorker,
					SubComponentType: "legacy-sub",
					Annotations:      map[string]string{"legacy-annotation": "kept"},
					Labels:           map[string]string{"legacy-label": "kept"},
				},
			},
		},
	}
	beta := &v1beta1.DynamoGraphDeployment{}
	require.NoError(t, alpha.ConvertTo(beta))

	service := beta.GetComponentByName("worker")
	require.NotNil(t, service)
	component := service
	ensurePodTemplate(component).Annotations["pod-template-annotation"] = "from-pod-template"

	metadata := generatePodMetadata(component, beta, getDGDAlphaComponent(beta, "worker"), "worker", DiscoveryContext{})
	assert.Equal(t, "kept", metadata.Labels["legacy-label"])
	assert.Equal(t, "legacy-sub", metadata.Labels[commonconsts.KubeLabelDynamoSubComponentType])

	assert.Equal(t, "from-dgd", metadata.Annotations["dgd-annotation"])
	assert.Equal(t, "kept", metadata.Annotations["legacy-annotation"])
	assert.Equal(t, "from-pod-template", metadata.Annotations["pod-template-annotation"])
}

// TestGenerateComponentContext tests the generateComponentContext function
// to ensure it correctly computes the DynamoNamespace from authoritative sources
// (k8s namespace + DGD name), ignoring any deprecated dynamoNamespace field.
func TestGenerateComponentContext(t *testing.T) {
	tests := []struct {
		name                       string
		component                  *v1alpha1.DynamoComponentDeploymentSharedSpec
		parentGraphDeploymentName  string
		namespace                  string
		numberOfNodes              int32
		discoveryBackend           configv1alpha1.DiscoveryBackend
		expectedDynamoNamespace    string
		expectedComponentType      string
		expectedParentDGDName      string
		expectedParentDGDNamespace string
	}{
		{
			name: "namespace-scoped operator: computes correct dynamo namespace",
			component: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: commonconsts.ComponentTypePlanner,
				// Deprecated field set to incorrect value - should be ignored
				DynamoNamespace: new("old-incorrect-value"),
			},
			parentGraphDeploymentName:  "my-deployment",
			namespace:                  "my-namespace",
			numberOfNodes:              1,
			discoveryBackend:           configv1alpha1.DiscoveryBackendKubernetes,
			expectedDynamoNamespace:    "my-namespace-my-deployment",
			expectedComponentType:      commonconsts.ComponentTypePlanner,
			expectedParentDGDName:      "my-deployment",
			expectedParentDGDNamespace: "my-namespace",
		},
		{
			name: "deprecated dynamoNamespace field is ignored",
			component: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: commonconsts.ComponentTypeFrontend,
				// This is the bug case: profiler sets dynamoNamespace to just DGD name
				DynamoNamespace: new("vllm-disagg"),
			},
			parentGraphDeploymentName:  "vllm-disagg",
			namespace:                  "djangoz",
			numberOfNodes:              1,
			discoveryBackend:           configv1alpha1.DiscoveryBackendKubernetes,
			expectedDynamoNamespace:    "djangoz-vllm-disagg",
			expectedComponentType:      commonconsts.ComponentTypeFrontend,
			expectedParentDGDName:      "vllm-disagg",
			expectedParentDGDNamespace: "djangoz",
		},
		{
			name: "GlobalDynamoNamespace takes precedence",
			component: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType:         commonconsts.ComponentTypeWorker,
				GlobalDynamoNamespace: true,
				// Even with deprecated field set, GlobalDynamoNamespace should win
				DynamoNamespace: new("should-be-ignored"),
			},
			parentGraphDeploymentName:  "shared-frontend",
			namespace:                  "production",
			numberOfNodes:              2,
			discoveryBackend:           configv1alpha1.DiscoveryBackendEtcd,
			expectedDynamoNamespace:    commonconsts.GlobalDynamoNamespace,
			expectedComponentType:      commonconsts.ComponentTypeWorker,
			expectedParentDGDName:      "shared-frontend",
			expectedParentDGDNamespace: "production",
		},
		{
			name: "nil dynamoNamespace field still computes correctly",
			component: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType:   commonconsts.ComponentTypePlanner,
				DynamoNamespace: nil,
			},
			parentGraphDeploymentName:  "test-dgd",
			namespace:                  "default",
			numberOfNodes:              1,
			discoveryBackend:           configv1alpha1.DiscoveryBackendKubernetes,
			expectedDynamoNamespace:    "default-test-dgd",
			expectedComponentType:      commonconsts.ComponentTypePlanner,
			expectedParentDGDName:      "test-dgd",
			expectedParentDGDNamespace: "default",
		},
		{
			name: "different namespace and DGD name combinations",
			component: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: commonconsts.ComponentTypeFrontend,
			},
			parentGraphDeploymentName:  "llama-70b-prod",
			namespace:                  "ml-inference",
			numberOfNodes:              4,
			discoveryBackend:           configv1alpha1.DiscoveryBackendEtcd,
			expectedDynamoNamespace:    "ml-inference-llama-70b-prod",
			expectedComponentType:      commonconsts.ComponentTypeFrontend,
			expectedParentDGDName:      "llama-70b-prod",
			expectedParentDGDNamespace: "ml-inference",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ctx, err := generateComponentContext(
				betaComponent(t, tt.component),
				tt.parentGraphDeploymentName,
				tt.namespace,
				tt.numberOfNodes,
				DiscoveryContext{Backend: tt.discoveryBackend, Mode: configv1alpha1.KubeDiscoveryModePod},
				configv1alpha1.InfrastructureConfiguration{},
				"", false,
			)
			require.NoError(t, err)

			assert.Equal(t, tt.expectedDynamoNamespace, ctx.DynamoNamespace,
				"DynamoNamespace should be computed from k8s namespace + DGD name")
			assert.Equal(t, tt.expectedComponentType, ctx.ComponentType)
			assert.Equal(t, tt.expectedParentDGDName, ctx.ParentGraphDeploymentName)
			assert.Equal(t, tt.expectedParentDGDNamespace, ctx.ParentGraphDeploymentNamespace)
			assert.Equal(t, tt.numberOfNodes, ctx.numberOfNodes)
			assert.Equal(t, tt.discoveryBackend, ctx.Discovery.Backend)
		})
	}
}

func Test_updateDynDeploymentConfig(t *testing.T) {
	type args struct {
		dynamoDeploymentComponent *v1alpha1.DynamoComponentDeployment
		newPort                   int
	}
	tests := []struct {
		name    string
		args    args
		want    []byte
		wantErr bool
	}{
		{
			name: "main component",
			args: args{
				dynamoDeploymentComponent: &v1alpha1.DynamoComponentDeployment{
					Spec: v1alpha1.DynamoComponentDeploymentSpec{
						DynamoComponentDeploymentSharedSpec: v1alpha1.DynamoComponentDeploymentSharedSpec{
							ServiceName:   "Frontend",
							ComponentType: commonconsts.ComponentTypeFrontend,
							Envs: []corev1.EnvVar{
								{
									Name:  "OTHER",
									Value: `value`,
								},
								{
									Name:  commonconsts.DynamoDeploymentConfigEnvVar,
									Value: `{"Frontend":{"port":8080},"Planner":{"environment":"kubernetes"}}`,
								},
							},
						},
					},
				},
				newPort: commonconsts.DynamoServicePort,
			},
			want:    []byte(fmt.Sprintf(`{"Frontend":{"port":%d},"Planner":{"environment":"kubernetes"}}`, commonconsts.DynamoServicePort)),
			wantErr: false,
		},
		{
			name: "not main component",
			args: args{
				dynamoDeploymentComponent: &v1alpha1.DynamoComponentDeployment{
					Spec: v1alpha1.DynamoComponentDeploymentSpec{
						DynamoComponentDeploymentSharedSpec: v1alpha1.DynamoComponentDeploymentSharedSpec{
							ServiceName: "Other",
							Envs: []corev1.EnvVar{
								{
									Name:  commonconsts.DynamoDeploymentConfigEnvVar,
									Value: `{"Frontend":{"port":8000},"Planner":{"environment":"kubernetes"}}`,
								},
							},
						},
					},
				},
				newPort: commonconsts.DynamoServicePort,
			},
			want:    []byte(fmt.Sprintf(`{"Frontend":{"port":%d},"Planner":{"environment":"kubernetes"}}`, commonconsts.DynamoServicePort)),
			wantErr: false,
		},
		{
			name: "no config variable",
			args: args{
				dynamoDeploymentComponent: &v1alpha1.DynamoComponentDeployment{
					Spec: v1alpha1.DynamoComponentDeploymentSpec{
						DynamoComponentDeploymentSharedSpec: v1alpha1.DynamoComponentDeploymentSharedSpec{
							ServiceName: "Frontend",
							Envs: []corev1.EnvVar{
								{
									Name:  "OTHER",
									Value: `value`,
								},
							},
						},
					},
				},
				newPort: 8080,
			},
			want:    nil,
			wantErr: false,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := updateDynDeploymentConfig(tt.args.dynamoDeploymentComponent, tt.args.newPort)
			if (err != nil) != tt.wantErr {
				t.Errorf("updateDynDeploymentConfig() error = %v, wantErr %v", err, tt.wantErr)
				return
			}
			if diff := cmp.Diff(tt.args.dynamoDeploymentComponent.GetDynamoDeploymentConfig(), tt.want); diff != "" {
				t.Errorf("updateDynDeploymentConfig() mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func Test_overrideWithDynDeploymentConfig(t *testing.T) {
	type args struct {
		dynamoDeploymentComponent *v1alpha1.DynamoComponentDeployment
	}
	tests := []struct {
		name     string
		args     args
		wantErr  bool
		expected *v1alpha1.DynamoComponentDeployment
	}{
		{
			name: "no env var",
			args: args{
				dynamoDeploymentComponent: &v1alpha1.DynamoComponentDeployment{
					Spec: v1alpha1.DynamoComponentDeploymentSpec{
						DynamoComponentDeploymentSharedSpec: v1alpha1.DynamoComponentDeploymentSharedSpec{
							ServiceName: "Frontend",
							Replicas:    &[]int32{1}[0],
							Resources: &v1alpha1.Resources{
								Requests: &v1alpha1.ResourceItem{
									CPU:    "1",
									Memory: "1Gi",
									GPU:    "1",
								},
							},
						},
					},
				},
			},
			wantErr: false,
			expected: &v1alpha1.DynamoComponentDeployment{
				Spec: v1alpha1.DynamoComponentDeploymentSpec{
					DynamoComponentDeploymentSharedSpec: v1alpha1.DynamoComponentDeploymentSharedSpec{
						ServiceName: "Frontend",
						Replicas:    &[]int32{1}[0],
						Resources: &v1alpha1.Resources{
							Requests: &v1alpha1.ResourceItem{
								CPU:    "1",
								Memory: "1Gi",
								GPU:    "1",
							},
						},
					},
				},
			},
		},
		{
			name: "override workers and resources",
			args: args{
				dynamoDeploymentComponent: &v1alpha1.DynamoComponentDeployment{
					Spec: v1alpha1.DynamoComponentDeploymentSpec{
						DynamoComponentDeploymentSharedSpec: v1alpha1.DynamoComponentDeploymentSharedSpec{
							ServiceName: "Frontend",
							Replicas:    &[]int32{1}[0],
							Resources: &v1alpha1.Resources{
								Requests: &v1alpha1.ResourceItem{
									CPU:    "1",
									Memory: "1Gi",
									GPU:    "1",
								},
							},
							Envs: []corev1.EnvVar{
								{
									Name:  commonconsts.DynamoDeploymentConfigEnvVar,
									Value: `{"Frontend":{"port":8080,"ServiceArgs":{"Workers":3, "Resources":{"CPU":"2", "Memory":"2Gi", "GPU":"2"}}},"Planner":{"environment":"kubernetes"}}`,
								},
							},
						},
					},
				},
			},
			wantErr: false,
			expected: &v1alpha1.DynamoComponentDeployment{
				Spec: v1alpha1.DynamoComponentDeploymentSpec{
					DynamoComponentDeploymentSharedSpec: v1alpha1.DynamoComponentDeploymentSharedSpec{
						ServiceName: "Frontend",
						Replicas:    &[]int32{3}[0],
						Resources: &v1alpha1.Resources{
							Requests: &v1alpha1.ResourceItem{
								CPU:    "2",
								Memory: "2Gi",
								GPU:    "2",
							},
							Limits: &v1alpha1.ResourceItem{
								CPU:    "2",
								Memory: "2Gi",
								GPU:    "2",
							},
						},
						Envs: []corev1.EnvVar{
							{
								Name:  commonconsts.DynamoDeploymentConfigEnvVar,
								Value: `{"Frontend":{"port":8080,"ServiceArgs":{"Workers":3, "Resources":{"CPU":"2", "Memory":"2Gi", "GPU":"2"}}},"Planner":{"environment":"kubernetes"}}`,
							},
						},
					},
				},
			},
		},
		{
			name: "override subset of resources",
			args: args{
				dynamoDeploymentComponent: &v1alpha1.DynamoComponentDeployment{
					Spec: v1alpha1.DynamoComponentDeploymentSpec{
						DynamoComponentDeploymentSharedSpec: v1alpha1.DynamoComponentDeploymentSharedSpec{
							ServiceName: "Frontend",
							Replicas:    nil,
							Resources: &v1alpha1.Resources{
								Requests: &v1alpha1.ResourceItem{
									CPU:    "1",
									Memory: "1Gi",
									GPU:    "1",
								},
							},
							Envs: []corev1.EnvVar{
								{
									Name:  commonconsts.DynamoDeploymentConfigEnvVar,
									Value: `{"Frontend":{"port":8080,"ServiceArgs":{"Workers":3, "Resources":{"GPU":"2"}}},"Planner":{"environment":"kubernetes"}}`,
								},
							},
						},
					},
				},
			},
			wantErr: false,
			expected: &v1alpha1.DynamoComponentDeployment{
				Spec: v1alpha1.DynamoComponentDeploymentSpec{
					DynamoComponentDeploymentSharedSpec: v1alpha1.DynamoComponentDeploymentSharedSpec{
						ServiceName: "Frontend",
						Replicas:    &[]int32{3}[0],
						Resources: &v1alpha1.Resources{
							Requests: &v1alpha1.ResourceItem{
								CPU:    "1",
								Memory: "1Gi",
								GPU:    "2",
							},
							Limits: &v1alpha1.ResourceItem{
								CPU:    "",
								Memory: "",
								GPU:    "2",
							},
						},
						Envs: []corev1.EnvVar{
							{
								Name:  commonconsts.DynamoDeploymentConfigEnvVar,
								Value: `{"Frontend":{"port":8080,"ServiceArgs":{"Workers":3, "Resources":{"GPU":"2"}}},"Planner":{"environment":"kubernetes"}}`,
							},
						},
					},
				},
			},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if err := overrideWithDynDeploymentConfig(tt.args.dynamoDeploymentComponent); (err != nil) != tt.wantErr {
				t.Errorf("overrideWithDynDeploymentConfig() error = %v, wantErr %v", err, tt.wantErr)
			}
			if diff := cmp.Diff(tt.args.dynamoDeploymentComponent, tt.expected); diff != "" {
				t.Errorf("overrideWithDynDeploymentConfig() mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestMergeEnvsForOrigin(t *testing.T) {
	system := []corev1.EnvVar{
		{Name: "Z_SYSTEM", Value: "system"},
		{Name: "SHARED", Value: "system"},
	}
	user := []corev1.EnvVar{
		{Name: "Z_BASE", Value: "expected"},
		{Name: "A_DERIVED", Value: "$(Z_BASE)"},
		{Name: "SHARED", Value: "user"},
	}

	t.Run("origin 1.8 preserves staged system then user order and duplicate names", func(t *testing.T) {
		annotations := map[string]string{commonconsts.KubeAnnotationDynamoOperatorOriginVersion: "1.8.0"}
		require.Equal(t, append(slices.Clone(system), user...), MergeEnvsForOrigin(annotations, system, user))
	})

	for _, origin := range []string{"1.7.99", "1.7.0", "1.6.0", ""} {
		t.Run("older origin="+origin+" preserves legacy sorted and de-duplicated output", func(t *testing.T) {
			annotations := map[string]string{commonconsts.KubeAnnotationDynamoOperatorOriginVersion: origin}
			require.Equal(t, []corev1.EnvVar{
				{Name: "A_DERIVED", Value: "$(Z_BASE)"},
				{Name: "SHARED", Value: "user"},
				{Name: "Z_BASE", Value: "expected"},
				{Name: "Z_SYSTEM", Value: "system"},
			}, MergeEnvsForOrigin(annotations, system, user))
		})
	}
}

func TestAddStandardEnvVars_NATS(t *testing.T) {
	tests := []struct {
		name        string
		natsAddress string
		wantNATS    bool
	}{
		{
			name: "default configuration omits NATS_SERVER",
		},
		{
			name:        "bundled NATS injects NATS_SERVER",
			natsAddress: "nats://dynamo-nats.dynamo-system.svc.cluster.local:4222",
			wantNATS:    true,
		},
		{
			name:        "external NATS injects NATS_SERVER",
			natsAddress: "nats://external-nats:4222",
			wantNATS:    true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			container := &corev1.Container{}
			operatorConfig := &configv1alpha1.OperatorConfiguration{
				Infrastructure: configv1alpha1.InfrastructureConfiguration{
					NATSAddress: tt.natsAddress,
				},
			}

			AddStandardEnvVars(container, operatorConfig.Infrastructure, nil)
			envByName := envVarsToMap(container.Env)

			if tt.wantNATS {
				assert.Equal(t, tt.natsAddress, envByName["NATS_SERVER"])
			} else {
				assert.NotContains(t, envByName, "NATS_SERVER")
			}
		})
	}
}

func TestAddLegacyMultinodeTopologyEnvVars(t *testing.T) {
	enabledAnnotations := map[string]string{
		commonconsts.KubeAnnotationDynamoOperatorOriginVersion: "1.6.0",
	}
	legacyAnnotations := map[string]string{
		commonconsts.KubeAnnotationDynamoOperatorOriginVersion: "1.5.0",
	}

	tests := []struct {
		name          string
		numberOfNodes int32
		annotations   map[string]string
		deployer      MultinodeDeployer
		initialEnv    []corev1.EnvVar
		wantLeader    string
		wantRank      string
		wantAliases   bool
	}{
		{
			name:          "new LWS deployment gets topology aliases",
			numberOfNodes: 2,
			annotations:   enabledAnnotations,
			deployer:      &LWSMultinodeDeployer{},
			wantLeader:    "$(LWS_LEADER_ADDRESS)",
			wantRank:      "$(LWS_WORKER_INDEX)",
			wantAliases:   true,
		},
		{
			name:          "inter-pod GMS uses engine rank instead of flat Grove pod index",
			numberOfNodes: 3,
			annotations:   enabledAnnotations,
			deployer:      &GroveMultinodeDeployer{IsInterPodGMS: true, Rank: 2},
			wantLeader:    "$(GROVE_PCSG_NAME)-$(GROVE_PCSG_INDEX)-engine-ldr-$(GROVE_PCLQ_POD_INDEX).$(GROVE_HEADLESS_SERVICE)",
			wantRank:      "2",
			wantAliases:   true,
		},
		{
			name:          "operator values override user aliases",
			numberOfNodes: 2,
			annotations:   enabledAnnotations,
			deployer:      &LWSMultinodeDeployer{},
			initialEnv: []corev1.EnvVar{
				{Name: commonconsts.DynamoLeaderAddressEnvVar, Value: "user-leader"},
				{Name: commonconsts.DynamoRankEnvVar, Value: "99"},
			},
			wantLeader:  "$(LWS_LEADER_ADDRESS)",
			wantRank:    "$(LWS_WORKER_INDEX)",
			wantAliases: true,
		},
		{
			name:          "legacy deployment stays unchanged on operator upgrade",
			numberOfNodes: 2,
			annotations:   legacyAnnotations,
			deployer:      &GroveMultinodeDeployer{},
			wantAliases:   false,
		},
		{
			name:          "deployment without origin stays unchanged on operator upgrade",
			numberOfNodes: 2,
			deployer:      &GroveMultinodeDeployer{},
			wantAliases:   false,
		},
		{
			name:          "single-node component does not get topology aliases",
			numberOfNodes: 1,
			annotations:   enabledAnnotations,
			deployer:      &GroveMultinodeDeployer{},
			wantAliases:   false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Log("inject topology aliases into the rendered main container")
			container := &corev1.Container{Env: tt.initialEnv}
			addLegacyMultinodeTopologyEnvVars(container, tt.numberOfNodes, "Engine", tt.deployer, tt.annotations)

			t.Log("verify aliases are present only for eligible multinode deployments")
			leader := findEnvVar(container.Env, commonconsts.DynamoLeaderAddressEnvVar)
			rank := findEnvVar(container.Env, commonconsts.DynamoRankEnvVar)
			if !tt.wantAliases {
				require.Nil(t, leader)
				require.Nil(t, rank)
				return
			}
			require.NotNil(t, leader)
			require.NotNil(t, rank)
			require.Equal(t, tt.wantLeader, leader.Value)
			require.Equal(t, tt.wantRank, rank.Value)
		})
	}
}

func TestGenerateBasePodSpecInjectsMultinodeTopologyEnvVars(t *testing.T) {
	t.Log("render a new multinode component through the production pod-spec path")
	component := &v1beta1.DynamoComponentDeploymentSharedSpec{
		ComponentName: "Engine",
		ComponentType: v1beta1.ComponentTypeWorker,
		PodTemplate: &corev1.PodTemplateSpec{
			Annotations: map[string]string{
				commonconsts.KubeAnnotationDynamoOperatorOriginVersion: "1.6.0",
			},
			Spec: corev1.PodSpec{
				Containers: []corev1.Container{{
					Name:  commonconsts.MainContainerName,
					Image: "example/engine:1.6.0",
				}},
			},
		},
	}
	podSpec, err := GenerateBasePodSpec(
		component,
		BackendFrameworkNoop,
		&mockSecretsRetriever{},
		"test-deployment",
		"default",
		RoleLeader,
		2,
		&configv1alpha1.OperatorConfiguration{},
		commonconsts.MultinodeDeploymentTypeGrove,
		"Engine",
		nil,
		staticContainerGPUCount(0),
	)
	require.NoError(t, err)

	t.Log("verify the rendered main container exposes the topology aliases")
	require.NotEmpty(t, podSpec.Containers)
	leader := findEnvVar(podSpec.Containers[0].Env, commonconsts.DynamoLeaderAddressEnvVar)
	rank := findEnvVar(podSpec.Containers[0].Env, commonconsts.DynamoRankEnvVar)
	require.NotNil(t, leader)
	require.NotNil(t, rank)
	require.Equal(t, "$(GROVE_PCSG_NAME)-$(GROVE_PCSG_INDEX)-engine-ldr-0.$(GROVE_HEADLESS_SERVICE)", leader.Value)
	require.Equal(t, "$(GROVE_PCSG_POD_INDEX)", rank.Value)
}

func TestGenerateBasePodSpecEnvironmentOrderByOrigin(t *testing.T) {
	const backendName = "OMPI_MCA_orte_keep_fqdn_hostnames"
	systemEnv := []corev1.EnvVar{{Name: "Z_BASE", Value: "expected"}, {Name: "A_DERIVED", Value: "$(Z_BASE)"}, {Name: "NATS_SERVER", Value: "nats://user:4222"}}
	backendEnv := []corev1.EnvVar{{Name: "A_DERIVED", Value: "$(OMPI_MCA_orte_keep_fqdn_hostnames)"}, {Name: backendName, Value: "user"}}
	backendDefault := corev1.EnvVar{Name: backendName, Value: "1"}
	for _, test := range []struct {
		name     string
		backend  BackendFramework
		role     Role
		nodes    int32
		authored []corev1.EnvVar
	}{
		{name: "system defaults", backend: BackendFrameworkNoop, role: RoleMain, nodes: 1, authored: systemEnv},
		{name: "topology bindings", backend: BackendFrameworkNoop, role: RoleMain, nodes: 2, authored: systemEnv},
		{name: "backend defaults", backend: BackendFrameworkTRTLLM, role: RoleWorker, nodes: 2, authored: backendEnv},
	} {
		for _, origin := range []string{"1.8.0", "1.7.9", "1.7.0", "1.6.0", ""} {
			t.Run(test.name+"/origin="+origin, func(t *testing.T) {
				t.Log("Render the same authored sequence against system or backend defaults")
				component := &v1beta1.DynamoComponentDeploymentSharedSpec{
					ComponentName: "worker", ComponentType: v1beta1.ComponentTypeWorker,
					PodTemplate: &corev1.PodTemplateSpec{Annotations: map[string]string{commonconsts.KubeAnnotationDynamoOperatorOriginVersion: origin},
						Spec: corev1.PodSpec{Containers: []corev1.Container{{Name: "main", Image: "example/engine:1.7.0", Env: slices.Clone(test.authored)}}}},
				}
				config := &configv1alpha1.OperatorConfiguration{Infrastructure: configv1alpha1.InfrastructureConfiguration{NATSAddress: "nats://system:4222"}}
				pod, err := GenerateBasePodSpec(component, test.backend, &mockSecretsRetriever{}, "test-deployment", "default", test.role, test.nodes,
					config, commonconsts.MultinodeDeploymentTypeGrove, "worker", nil, staticContainerGPUCount(0))
				require.NoError(t, err)
				require.Len(t, pod.Containers, 1)
				env := pod.Containers[0].Env

				t.Log("Semantic origins preserve local order and replace defaults; legacy output is unchanged")
				names := make(map[string]bool)
				for _, binding := range test.authored {
					names[binding.Name] = true
				}
				var relevant []corev1.EnvVar
				for _, binding := range env {
					if names[binding.Name] {
						relevant = append(relevant, binding)
					}
				}
				want := test.authored
				if origin != "1.8.0" {
					if test.backend == BackendFrameworkTRTLLM {
						want = append(slices.Clone(want), backendDefault)
						require.Equal(t, backendDefault, env[len(env)-1])
					} else {
						want = []corev1.EnvVar{systemEnv[1], systemEnv[2], systemEnv[0]}
						require.True(t, sort.SliceIsSorted(env, func(i, j int) bool { return env[i].Name < env[j].Name }))
					}
				} else if test.backend == BackendFrameworkNoop {
					require.GreaterOrEqual(t, len(env), len(test.authored)+1)
					require.Len(t, envVarsToMap(env), len(env))
					suffix := slices.Clone(test.authored)
					if test.nodes > 1 {
						suffix = append(suffix,
							corev1.EnvVar{Name: commonconsts.DynamoLeaderAddressEnvVar, Value: "$(GROVE_PCSG_NAME)-$(GROVE_PCSG_INDEX)-worker-ldr-0.$(GROVE_HEADLESS_SERVICE)"},
							corev1.EnvVar{Name: commonconsts.DynamoRankEnvVar, Value: "$(GROVE_PCSG_POD_INDEX)"})
					}
					require.Equal(t, suffix, env[len(env)-len(suffix):])
					require.Equal(t, "nats://user:4222", envVarsToMap(env)["NATS_SERVER"])
				}
				require.Equal(t, want, relevant)
			})
		}
	}
}
func TestGeneratePodSpecForComponentUsesOnlyDGDOriginForEnvironmentOrder(t *testing.T) {
	dgdEnvironment := corev1.EnvVar{Name: "Z_DGD", Value: "source"}
	componentEnvironment := corev1.EnvVar{Name: "A_COMPONENT", Value: "$(Z_DGD)"}
	tests := []struct {
		name            string
		dgdOrigin       string
		componentOrigin string
		want            []corev1.EnvVar
	}{
		{
			name:            "newer DGD origin overrides older component origin",
			dgdOrigin:       "1.8.0",
			componentOrigin: "1.6.0",
			want:            []corev1.EnvVar{dgdEnvironment, componentEnvironment},
		},
		{
			name: "origin 1.7 ignores a semantic component origin", dgdOrigin: "1.7.0", componentOrigin: "1.8.0",
			want: []corev1.EnvVar{componentEnvironment, dgdEnvironment},
		},
		{
			name: "missing origin ignores a semantic component origin", componentOrigin: "1.8.0",
			want: []corev1.EnvVar{componentEnvironment, dgdEnvironment},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			dynamoDeployment := &v1beta1.DynamoGraphDeployment{
				Name:      "test-deployment",
				Namespace: "default",
				Spec: v1beta1.DynamoGraphDeploymentSpec{
					Env: []corev1.EnvVar{dgdEnvironment},
				},
			}
			if tt.dgdOrigin != "" {
				dynamoDeployment.Annotations = map[string]string{
					commonconsts.KubeAnnotationDynamoOperatorOriginVersion: tt.dgdOrigin,
				}
			}
			component := &v1beta1.DynamoComponentDeploymentSharedSpec{
				ComponentName: "worker",
				ComponentType: v1beta1.ComponentTypeWorker,
				PodTemplate: &corev1.PodTemplateSpec{
					Annotations: map[string]string{
						commonconsts.KubeAnnotationDynamoOperatorOriginVersion: tt.componentOrigin,
					},
					Spec: corev1.PodSpec{Containers: []corev1.Container{{
						Name:  commonconsts.MainContainerName,
						Image: "example/engine:1.7.0",
						Env:   []corev1.EnvVar{componentEnvironment},
					}}},
				},
			}

			podSpec, err := GeneratePodSpecForComponent(
				component,
				BackendFrameworkNoop,
				&mockSecretsRetriever{},
				dynamoDeployment,
				RoleMain,
				1,
				&configv1alpha1.OperatorConfiguration{},
				commonconsts.MultinodeDeploymentTypeGrove,
				"worker",
				nil,
				staticContainerGPUCount(0),
			)
			require.NoError(t, err)
			require.Len(t, podSpec.Containers, 1)

			var environment []corev1.EnvVar
			for _, variable := range podSpec.Containers[0].Env {
				if variable.Name == dgdEnvironment.Name || variable.Name == componentEnvironment.Name {
					environment = append(environment, variable)
				}
			}
			require.Equal(t, tt.want, environment)
		})
	}
}

func TestAddTransportTLSEnvVars(t *testing.T) {
	t.Log("Each non-empty Infrastructure TLS path injects the matching env var.")
	tlsCases := []struct {
		env  string
		set  func(c *configv1alpha1.InfrastructureConfiguration)
		want string
	}{
		{"NATS_TLS_CA_CERT_PATH", func(c *configv1alpha1.InfrastructureConfiguration) { c.NATSTLSCAPath = "/etc/certs/nats-ca.pem" }, "/etc/certs/nats-ca.pem"},
		{"NATS_TLS_CLIENT_CERT_PATH", func(c *configv1alpha1.InfrastructureConfiguration) {
			c.NATSTLSClientCertPath = "/etc/certs/nats-client.pem"
		}, "/etc/certs/nats-client.pem"},
		{"NATS_TLS_CLIENT_KEY_PATH", func(c *configv1alpha1.InfrastructureConfiguration) {
			c.NATSTLSClientKeyPath = "/etc/certs/nats-client-key.pem"
		}, "/etc/certs/nats-client-key.pem"},
		{"DYN_TCP_TLS_CERT_PATH", func(c *configv1alpha1.InfrastructureConfiguration) { c.TCPTLSCertPath = "/etc/certs/server.pem" }, "/etc/certs/server.pem"},
		{"DYN_TCP_TLS_KEY_PATH", func(c *configv1alpha1.InfrastructureConfiguration) { c.TCPTLSKeyPath = "/etc/certs/server-key.pem" }, "/etc/certs/server-key.pem"},
		{"DYN_TCP_TLS_CA_CERT_PATH", func(c *configv1alpha1.InfrastructureConfiguration) { c.TCPTLSCAPath = "/etc/certs/ca.pem" }, "/etc/certs/ca.pem"},
		{"DYN_TCP_TLS_CLIENT_CERT_PATH", func(c *configv1alpha1.InfrastructureConfiguration) { c.TCPTLSClientCertPath = "/etc/certs/client.pem" }, "/etc/certs/client.pem"},
		{"DYN_TCP_TLS_CLIENT_KEY_PATH", func(c *configv1alpha1.InfrastructureConfiguration) {
			c.TCPTLSClientKeyPath = "/etc/certs/client-key.pem"
		}, "/etc/certs/client-key.pem"},
		{"DYN_TCP_TLS_CLIENT_CA_CERT_PATH", func(c *configv1alpha1.InfrastructureConfiguration) { c.TCPTLSClientCAPath = "/etc/certs/client-ca.pem" }, "/etc/certs/client-ca.pem"},
		{"DYN_TCP_TLS_SERVER_NAME", func(c *configv1alpha1.InfrastructureConfiguration) {
			c.TCPTLSServerName = "dynamo-worker.dynamo-system.svc.cluster.local"
		}, "dynamo-worker.dynamo-system.svc.cluster.local"},
	}
	for _, tc := range tlsCases {
		t.Run(tc.env, func(t *testing.T) {
			container := &corev1.Container{}
			operatorConfig := &configv1alpha1.OperatorConfiguration{
				Infrastructure: configv1alpha1.InfrastructureConfiguration{},
			}
			tc.set(&operatorConfig.Infrastructure)
			AddTransportTLSEnvVars(container, operatorConfig.Infrastructure, nil)
			envByName := envVarsToMap(container.Env)
			assert.Equal(t, tc.want, envByName[tc.env])
		})
	}

	t.Log("An empty Infrastructure injects none of the TLS env vars.")
	t.Run("empty config omits all TLS env vars", func(t *testing.T) {
		container := &corev1.Container{}
		operatorConfig := &configv1alpha1.OperatorConfiguration{
			Infrastructure: configv1alpha1.InfrastructureConfiguration{},
		}
		AddTransportTLSEnvVars(container, operatorConfig.Infrastructure, nil)
		envByName := envVarsToMap(container.Env)
		for _, tc := range tlsCases {
			assert.NotContains(t, envByName, tc.env)
		}
	})
}

func TestGenerateGrovePodCliqueSet(t *testing.T) {
	type args struct {
		ctx              context.Context
		dynamoDeployment *v1alpha1.DynamoGraphDeployment
		controllerConfig *configv1alpha1.OperatorConfiguration
	}
	tests := []struct {
		name    string
		args    args
		want    *grovev1alpha1.PodCliqueSet
		wantErr bool
	}{
		{
			name: "test_generate_grove_pod_clique_set_single_node",
			args: args{
				ctx: context.Background(),
				controllerConfig: &configv1alpha1.OperatorConfiguration{
					Infrastructure: configv1alpha1.InfrastructureConfiguration{
						ETCDAddress:        "etcd-address",
						NATSAddress:        "nats-address",
						ModelExpressURL:    "model-express-url",
						PrometheusEndpoint: "http://localhost:9090",
					},
					Orchestrators: configv1alpha1.OrchestratorConfiguration{
						Grove: configv1alpha1.GroveConfiguration{
							TerminationDelay: metav1.Duration{Duration: 15 * time.Minute},
						},
					},
				},
				dynamoDeployment: &v1alpha1.DynamoGraphDeployment{
					Name:      "test-dynamo-graph-deployment",
					Namespace: "test-namespace",
					Spec: v1alpha1.DynamoGraphDeploymentSpec{
						Envs: []corev1.EnvVar{
							{
								Name:  "DYNAMO_POD_GANG_SET_REPLICAS",
								Value: "1",
							},
						},
						Services: map[string]*v1alpha1.DynamoComponentDeploymentSharedSpec{
							"Frontend": {
								ComponentType:    "frontend", // Frontend component
								SubComponentType: "test-sub-component",
								ExtraPodMetadata: &v1alpha1.ExtraPodMetadata{
									Annotations: map[string]string{
										"nvidia.com/annotation1": "annotation1",
										"nvidia.com/annotation2": "annotation2",
									},
									Labels: map[string]string{
										"nvidia.com/label1": "label1",
										"nvidia.com/label2": "label2",
									},
								},
								Replicas: &[]int32{1}[0],
								Resources: &v1alpha1.Resources{
									Requests: &v1alpha1.ResourceItem{
										CPU:    "1",
										Memory: "1Gi",
									},
									Limits: &v1alpha1.ResourceItem{
										CPU:    "1",
										Memory: "1Gi",
										GPU:    "1",
									},
								},
								Envs: []corev1.EnvVar{
									{
										Name:  "FRONTEND_ENV_1",
										Value: "1",
									},
								},
								EnvFromSecret: &[]string{"frontend-secret"}[0],
								LivenessProbe: &corev1.Probe{
									HTTPGet: &corev1.HTTPGetAction{
										Path: "/health",
										Port: intstr.FromInt(8080),
									},
								},
								ReadinessProbe: &corev1.Probe{
									HTTPGet: &corev1.HTTPGetAction{
										Path: "/ready",
										Port: intstr.FromInt(8080),
									},
								},
								ExtraPodSpec: &v1alpha1.ExtraPodSpec{
									PodSpec: &corev1.PodSpec{
										TerminationGracePeriodSeconds: new(int64(10)),
										ImagePullSecrets: []corev1.LocalObjectReference{
											{
												Name: "frontend-secret",
											},
										},
									},
									MainContainer: &corev1.Container{
										Command: []string{
											"/bin/sh",
											"-c",
											"echo $FRONTEND_ENV_1",
										},
										Args: []string{
											"--frontend-env-1",
											"1",
										},
										Image: "frontend-image",
									},
								},
							},
							"Planner": {
								Replicas:      &[]int32{2}[0],
								ComponentType: commonconsts.ComponentTypePlanner,
								Resources: &v1alpha1.Resources{
									Requests: &v1alpha1.ResourceItem{
										CPU:    "2",
										Memory: "2Gi",
									},
									Limits: &v1alpha1.ResourceItem{
										CPU:    "2",
										Memory: "2Gi",
										GPU:    "2",
									},
								},
								Envs: []corev1.EnvVar{
									{
										Name:  "PLANNER_ENV_1",
										Value: "2",
									},
								},
								VolumeMounts: []v1alpha1.VolumeMount{
									{
										Name:       "dynamo-pvc",
										MountPoint: "/planner",
									},
								},
								EnvFromSecret: &[]string{"planner-secret"}[0],
								LivenessProbe: &corev1.Probe{
									HTTPGet: &corev1.HTTPGetAction{
										Path: "/health",
										Port: intstr.FromInt(8080),
									},
								},
								ReadinessProbe: &corev1.Probe{
									HTTPGet: &corev1.HTTPGetAction{
										Path: "/ready",
										Port: intstr.FromInt(8080),
									},
								},
								ExtraPodSpec: &v1alpha1.ExtraPodSpec{
									MainContainer: &corev1.Container{
										Command: []string{
											"/bin/sh",
											"-c",
											"echo $PLANNER_ENV_1",
										},
										Args: []string{
											"--planner-env-1",
											"1",
										},
										Image: "planner-image",
									},
								},
							},
						},
					},
				},
			},
			want: &grovev1alpha1.PodCliqueSet{
				Name:      "test-dynamo-graph-deployment",
				Namespace: "test-namespace",
				Labels: map[string]string{
					commonconsts.KubeLabelDynamoGraphDeploymentName: "test-dynamo-graph-deployment",
				},
				Spec: grovev1alpha1.PodCliqueSetSpec{
					Replicas: 1,
					Template: grovev1alpha1.PodCliqueSetTemplateSpec{
						StartupType: ptr.To(grovev1alpha1.CliqueStartupTypeAnyOrder),
						HeadlessServiceConfig: &grovev1alpha1.HeadlessServiceConfig{
							PublishNotReadyAddresses: true,
						},
						TerminationDelay: &metav1.Duration{Duration: 15 * time.Minute},
						Cliques: []*grovev1alpha1.PodCliqueTemplateSpec{
							{
								Name: "frontend",
								Labels: map[string]string{
									commonconsts.KubeLabelDynamoSelector:            "test-dynamo-graph-deployment-frontend",
									commonconsts.KubeLabelDynamoComponent:           "Frontend",
									commonconsts.KubeLabelMetricsEnabled:            commonconsts.KubeLabelValueTrue,
									commonconsts.KubeLabelDynamoComponentType:       commonconsts.ComponentTypeFrontend,
									commonconsts.KubeLabelDynamoSubComponentType:    "test-sub-component",
									commonconsts.KubeLabelDynamoGraphDeploymentName: "test-dynamo-graph-deployment",
									commonconsts.KubeLabelDynamoNamespace:           "test-namespace-test-dynamo-graph-deployment",
									"nvidia.com/label1":                             "label1",
									"nvidia.com/label2":                             "label2",
								},
								Annotations: map[string]string{
									"nvidia.com/annotation1": "annotation1",
									"nvidia.com/annotation2": "annotation2",
								},
								Spec: grovev1alpha1.PodCliqueSpec{
									RoleName:     "frontend",
									Replicas:     1,
									MinAvailable: new(int32(1)),
									PodSpec: corev1.PodSpec{
										Volumes: []corev1.Volume{
											{
												Name: "shared-memory",
												EmptyDir: &corev1.EmptyDirVolumeSource{
													Medium:    corev1.StorageMediumMemory,
													SizeLimit: func() *resource.Quantity { q := resource.MustParse(commonconsts.DefaultSharedMemorySize); return &q }(),
												},
											},
										},
										TerminationGracePeriodSeconds: new(int64(10)),
										SecurityContext: &corev1.PodSecurityContext{
											FSGroup: ptr.To(int64(commonconsts.DefaultSecurityContextFSGroup)),
										},
										ImagePullSecrets: []corev1.LocalObjectReference{
											{
												Name: "frontend-secret",
											},
										},
										RestartPolicy: corev1.RestartPolicyAlways,
										Containers: []corev1.Container{
											{
												Name:  commonconsts.MainContainerName,
												Image: "frontend-image",
												Command: []string{
													"/bin/sh",
													"-c",
													"echo $FRONTEND_ENV_1",
												},
												Args: []string{
													"--frontend-env-1",
													"1",
												},
												EnvFrom: []corev1.EnvFromSource{
													{
														SecretRef: &corev1.SecretEnvSource{
															Name: "frontend-secret",
														},
													},
												},
												LivenessProbe: &corev1.Probe{
													HTTPGet: &corev1.HTTPGetAction{
														Path: "/health",
														Port: intstr.FromInt(8080),
													},
												},
												ReadinessProbe: &corev1.Probe{
													HTTPGet: &corev1.HTTPGetAction{
														Path: "/ready",
														Port: intstr.FromInt(8080),
													},
												},
												Env: []corev1.EnvVar{
													{
														Name:  "DYN_HTTP_PORT",
														Value: fmt.Sprintf("%d", commonconsts.DynamoServicePort),
													},
													{
														Name:  "DYNAMO_POD_GANG_SET_REPLICAS",
														Value: "1",
													},
													{
														Name:  "FRONTEND_ENV_1",
														Value: "1",
													},
													{
														Name:  "DYNAMO_PORT",
														Value: fmt.Sprintf("%d", commonconsts.DynamoServicePort),
													},
													{
														Name:  "NATS_SERVER",
														Value: "nats-address",
													},
													{
														Name: "POD_NAME",
														ValueFrom: &corev1.EnvVarSource{
															FieldRef: &corev1.ObjectFieldSelector{
																FieldPath: "metadata.name",
															},
														},
													},
													{
														Name: "POD_NAMESPACE",
														ValueFrom: &corev1.EnvVarSource{
															FieldRef: &corev1.ObjectFieldSelector{
																FieldPath: "metadata.namespace",
															},
														},
													},
													{
														Name: "POD_UID",
														ValueFrom: &corev1.EnvVarSource{
															FieldRef: &corev1.ObjectFieldSelector{
																FieldPath: "metadata.uid",
															},
														},
													},
													{
														Name:  "ETCD_ENDPOINTS",
														Value: "etcd-address",
													},
													{
														Name:  commonconsts.DynamoNamespaceEnvVar,
														Value: "test-namespace-test-dynamo-graph-deployment",
													},
													{
														Name:  commonconsts.DynamoNamespacePrefixEnvVar,
														Value: "test-namespace-test-dynamo-graph-deployment",
													},
													{
														Name:  commonconsts.DynamoComponentEnvVar,
														Value: commonconsts.ComponentTypeFrontend,
													},
													{
														Name:  commonconsts.DynamoDiscoveryBackendEnvVar,
														Value: "kubernetes",
													},
													{
														Name:  "DYN_PARENT_DGD_K8S_NAME",
														Value: "test-dynamo-graph-deployment",
													},
													{
														Name:  "DYN_PARENT_DGD_K8S_NAMESPACE",
														Value: "test-namespace",
													},
													{
														Name:  "MODEL_EXPRESS_URL",
														Value: "model-express-url",
													},
													{
														Name:  "PROMETHEUS_ENDPOINT",
														Value: "http://localhost:9090",
													},
												},
												Resources: corev1.ResourceRequirements{
													Requests: corev1.ResourceList{
														corev1.ResourceCPU:    resource.MustParse("1"),
														corev1.ResourceMemory: resource.MustParse("1Gi"),
													},
													Limits: corev1.ResourceList{
														corev1.ResourceCPU:                    resource.MustParse("1"),
														corev1.ResourceMemory:                 resource.MustParse("1Gi"),
														corev1.ResourceName("nvidia.com/gpu"): resource.MustParse("1"),
													},
												},
												VolumeMounts: []corev1.VolumeMount{
													{
														Name:      "shared-memory",
														MountPath: commonconsts.DefaultSharedMemoryMountPath,
													},
												},
												Ports: []corev1.ContainerPort{
													{
														Protocol:      corev1.ProtocolTCP,
														Name:          commonconsts.DynamoContainerPortName,
														ContainerPort: int32(commonconsts.DynamoServicePort),
													},
												},
											},
										},
									},
								},
							},
							{
								Name: "planner",
								Labels: map[string]string{
									commonconsts.KubeLabelMetricsEnabled:            commonconsts.KubeLabelValueTrue,
									commonconsts.KubeLabelDynamoSelector:            "test-dynamo-graph-deployment-planner",
									commonconsts.KubeLabelDynamoComponent:           "Planner",
									commonconsts.KubeLabelDynamoGraphDeploymentName: "test-dynamo-graph-deployment",
									commonconsts.KubeLabelDynamoComponentType:       commonconsts.ComponentTypePlanner,
									commonconsts.KubeLabelDynamoNamespace:           "test-namespace-test-dynamo-graph-deployment",
								},
								Annotations: map[string]string{},
								Spec: grovev1alpha1.PodCliqueSpec{
									RoleName:     "planner",
									Replicas:     2,
									MinAvailable: new(int32(1)),
									PodSpec: corev1.PodSpec{
										Volumes: []corev1.Volume{
											{
												Name: "dynamo-pvc",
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
										ServiceAccountName:            commonconsts.PlannerServiceAccountName,
										TerminationGracePeriodSeconds: new(int64(60)),
										SecurityContext: &corev1.PodSecurityContext{
											FSGroup: ptr.To(int64(commonconsts.DefaultSecurityContextFSGroup)),
										},
										RestartPolicy: corev1.RestartPolicyAlways,

										Containers: []corev1.Container{
											{
												Name:  commonconsts.MainContainerName,
												Image: "planner-image",
												Command: []string{
													"/bin/sh",
													"-c",
													"echo $PLANNER_ENV_1",
												},
												Args: []string{
													"--planner-env-1",
													"1",
												},
												Ports: []corev1.ContainerPort{
													{Name: commonconsts.DynamoMetricsPortName, ContainerPort: int32(commonconsts.DynamoPlannerMetricsPort), Protocol: corev1.ProtocolTCP},
													{Name: commonconsts.DynamoSystemPortName, ContainerPort: int32(commonconsts.DynamoSystemPort), Protocol: corev1.ProtocolTCP},
												},
												EnvFrom: []corev1.EnvFromSource{
													{
														SecretRef: &corev1.SecretEnvSource{
															Name: "planner-secret",
														},
													},
												},
												LivenessProbe: &corev1.Probe{
													HTTPGet: &corev1.HTTPGetAction{
														Path: "/health",
														Port: intstr.FromInt(8080),
													},
												},
												ReadinessProbe: &corev1.Probe{
													HTTPGet: &corev1.HTTPGetAction{
														Path: "/ready",
														Port: intstr.FromInt(8080),
													},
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
												Env: []corev1.EnvVar{
													{
														Name:  "DYNAMO_POD_GANG_SET_REPLICAS",
														Value: "1",
													},
													{
														Name:  "PLANNER_ENV_1",
														Value: "2",
													},
													{
														Name:  "NATS_SERVER",
														Value: "nats-address",
													},
													{
														Name:  "ETCD_ENDPOINTS",
														Value: "etcd-address",
													},
													{
														Name:  commonconsts.DynamoNamespaceEnvVar,
														Value: "test-namespace-test-dynamo-graph-deployment",
													},
													{
														Name:  commonconsts.DynamoComponentEnvVar,
														Value: commonconsts.ComponentTypePlanner,
													},
													{
														Name:  commonconsts.DynamoDiscoveryBackendEnvVar,
														Value: "kubernetes",
													},
													{
														Name:  "DYN_PARENT_DGD_K8S_NAME",
														Value: "test-dynamo-graph-deployment",
													},
													{
														Name:  "DYN_PARENT_DGD_K8S_NAMESPACE",
														Value: "test-namespace",
													},
													{
														Name:  "DYN_SYSTEM_PORT",
														Value: fmt.Sprintf("%d", commonconsts.DynamoSystemPort),
													},
													{
														Name:  "MODEL_EXPRESS_URL",
														Value: "model-express-url",
													},
													{
														Name:  "PROMETHEUS_ENDPOINT",
														Value: "http://localhost:9090",
													},
													{
														Name:  "PLANNER_PROMETHEUS_PORT",
														Value: fmt.Sprintf("%d", commonconsts.DynamoPlannerMetricsPort),
													},
													{
														Name: "POD_NAME",
														ValueFrom: &corev1.EnvVarSource{
															FieldRef: &corev1.ObjectFieldSelector{
																FieldPath: "metadata.name",
															},
														},
													},
													{
														Name: "POD_NAMESPACE",
														ValueFrom: &corev1.EnvVarSource{
															FieldRef: &corev1.ObjectFieldSelector{
																FieldPath: "metadata.namespace",
															},
														},
													},
													{
														Name: "POD_UID",
														ValueFrom: &corev1.EnvVarSource{
															FieldRef: &corev1.ObjectFieldSelector{
																FieldPath: "metadata.uid",
															},
														},
													},
												},
												Resources: corev1.ResourceRequirements{
													Requests: corev1.ResourceList{
														corev1.ResourceCPU:    resource.MustParse("2"),
														corev1.ResourceMemory: resource.MustParse("2Gi"),
													},
													Limits: corev1.ResourceList{
														corev1.ResourceCPU:                    resource.MustParse("2"),
														corev1.ResourceMemory:                 resource.MustParse("2Gi"),
														corev1.ResourceName("nvidia.com/gpu"): resource.MustParse("2"),
													},
												},
												VolumeMounts: []corev1.VolumeMount{
													{
														Name:      "dynamo-pvc",
														MountPath: "/planner",
													},
													{
														Name:      "shared-memory",
														MountPath: commonconsts.DefaultSharedMemoryMountPath,
													},
												},
											},
										},
									},
								},
							},
						},
					},
				},
			},
			wantErr: false,
		},
		{
			name: "test_generate_grove_pod_gang_set_multinode sglang",
			args: args{
				ctx: context.Background(),
				controllerConfig: &configv1alpha1.OperatorConfiguration{
					Infrastructure: configv1alpha1.InfrastructureConfiguration{
						ETCDAddress: "etcd-address",
						NATSAddress: "nats-address",
					},
					Orchestrators: configv1alpha1.OrchestratorConfiguration{
						Grove: configv1alpha1.GroveConfiguration{
							TerminationDelay: metav1.Duration{Duration: 15 * time.Minute},
						},
					},
				},
				dynamoDeployment: &v1alpha1.DynamoGraphDeployment{
					Name:      "test-dynamo-graph-deployment",
					Namespace: "test-namespace",
					Spec: v1alpha1.DynamoGraphDeploymentSpec{
						Envs: []corev1.EnvVar{
							{
								Name:  "DYNAMO_POD_GANG_SET_REPLICAS",
								Value: "1",
							},
						},
						BackendFramework: string(BackendFrameworkSGLang),
						Services: map[string]*v1alpha1.DynamoComponentDeploymentSharedSpec{
							"Frontend": {
								Replicas: &[]int32{1}[0],
								Resources: &v1alpha1.Resources{
									Requests: &v1alpha1.ResourceItem{
										CPU:    "1",
										Memory: "1Gi",
									},
									Limits: &v1alpha1.ResourceItem{
										CPU:    "1",
										Memory: "1Gi",
										GPU:    "1",
									},
								},
								ComponentType: commonconsts.ComponentTypeFrontend,
								Envs: []corev1.EnvVar{
									{
										Name:  "FRONTEND_ENV_1",
										Value: "1",
									},
								},
								EnvFromSecret: &[]string{"frontend-secret"}[0],
								LivenessProbe: &corev1.Probe{
									HTTPGet: &corev1.HTTPGetAction{
										Path: "/health",
										Port: intstr.FromInt(8080),
									},
								},
								ReadinessProbe: &corev1.Probe{
									HTTPGet: &corev1.HTTPGetAction{
										Path: "/ready",
										Port: intstr.FromInt(8080),
									},
								},
								ExtraPodSpec: &v1alpha1.ExtraPodSpec{
									PodSpec: &corev1.PodSpec{
										ImagePullSecrets: []corev1.LocalObjectReference{
											{
												Name: "frontend-secret",
											},
										},
										TerminationGracePeriodSeconds: new(int64(10)),
									},
									MainContainer: &corev1.Container{
										Command: []string{
											"/bin/sh",
											"-c",
											"echo $FRONTEND_ENV_1",
										},
										Args: []string{
											"--frontend-env-1",
											"1",
										},
										Image: "frontend-image",
									},
								},
							},
							"worker": {
								Multinode: &v1alpha1.MultinodeSpec{
									NodeCount: 3,
								},
								ExtraPodMetadata: &v1alpha1.ExtraPodMetadata{
									Annotations: map[string]string{
										"nvidia.com/annotation1": "annotation1",
										"nvidia.com/annotation2": "annotation2",
									},
									Labels: map[string]string{
										"nvidia.com/label1": "label1",
										"nvidia.com/label2": "label2",
									},
								},
								Replicas:         &[]int32{5}[0],
								ComponentType:    commonconsts.ComponentTypeWorker,
								SubComponentType: "test-sub-component",
								ExtraPodSpec: &v1alpha1.ExtraPodSpec{
									MainContainer: &corev1.Container{
										Image: "worker-image",
										Command: []string{
											"/bin/sh",
											"-c",
										},
										Args: []string{
											"python3 -m dynamo.sglang --custom-flag custom-value",
										},
									},
								},
								Resources: &v1alpha1.Resources{
									Requests: &v1alpha1.ResourceItem{
										CPU:    "2",
										Memory: "2Gi",
									},
									Limits: &v1alpha1.ResourceItem{
										CPU:    "2",
										Memory: "2Gi",
										GPU:    "2",
									},
								},
								Envs: []corev1.EnvVar{
									{
										Name:  "WORKER_ENV_1",
										Value: "1",
									},
								},
							},
							"Planner": {
								ComponentType: commonconsts.ComponentTypePlanner,
								Replicas:      &[]int32{2}[0],
								Resources: &v1alpha1.Resources{
									Requests: &v1alpha1.ResourceItem{
										CPU:    "2",
										Memory: "2Gi",
									},
									Limits: &v1alpha1.ResourceItem{
										CPU:    "2",
										Memory: "2Gi",
										GPU:    "2",
									},
								},
								Envs: []corev1.EnvVar{
									{
										Name:  "PLANNER_ENV_1",
										Value: "2",
									},
								},
								VolumeMounts: []v1alpha1.VolumeMount{
									{
										Name:       "dynamo-pvc",
										MountPoint: "/planner",
									},
								},
								EnvFromSecret: &[]string{"planner-secret"}[0],
								LivenessProbe: &corev1.Probe{
									HTTPGet: &corev1.HTTPGetAction{
										Path: "/health",
										Port: intstr.FromInt(8080),
									},
								},
								ReadinessProbe: &corev1.Probe{
									HTTPGet: &corev1.HTTPGetAction{
										Path: "/ready",
										Port: intstr.FromInt(8080),
									},
								},
								ExtraPodSpec: &v1alpha1.ExtraPodSpec{
									MainContainer: &corev1.Container{
										Command: []string{
											"/bin/sh",
											"-c",
											"echo $PLANNER_ENV_1",
										},
										Args: []string{
											"--planner-env-1",
											"1",
										},
										Image: "planner-image",
									},
								},
							},
						},
					},
				},
			},
			want: &grovev1alpha1.PodCliqueSet{
				Name:      "test-dynamo-graph-deployment",
				Namespace: "test-namespace",
				Labels: map[string]string{
					commonconsts.KubeLabelDynamoGraphDeploymentName: "test-dynamo-graph-deployment",
				},
				Spec: grovev1alpha1.PodCliqueSetSpec{
					Replicas: 1,
					Template: grovev1alpha1.PodCliqueSetTemplateSpec{
						HeadlessServiceConfig: &grovev1alpha1.HeadlessServiceConfig{
							PublishNotReadyAddresses: true,
						},
						TerminationDelay: &metav1.Duration{Duration: 15 * time.Minute},
						PodCliqueScalingGroupConfigs: []grovev1alpha1.PodCliqueScalingGroupConfig{
							{
								Name: "worker",
								CliqueNames: []string{
									"worker-ldr",
									"worker-wkr",
								},
								Replicas:     new(int32(5)),
								MinAvailable: new(int32(1)),
							},
						},
						// StartupType: ptr.To(grovev1alpha1.CliqueStartupTypeExplicit),
						StartupType: ptr.To(grovev1alpha1.CliqueStartupTypeAnyOrder),
						Cliques: []*grovev1alpha1.PodCliqueTemplateSpec{
							{
								Name: "worker-ldr",
								Labels: map[string]string{
									commonconsts.KubeLabelDynamoComponentType:       commonconsts.ComponentTypeWorker,
									commonconsts.KubeLabelDynamoSubComponentType:    "test-sub-component",
									commonconsts.KubeLabelMetricsEnabled:            commonconsts.KubeLabelValueTrue,
									commonconsts.KubeLabelDynamoSelector:            "test-dynamo-graph-deployment-worker",
									commonconsts.KubeLabelDynamoGraphDeploymentName: "test-dynamo-graph-deployment",
									commonconsts.KubeLabelDynamoComponent:           "worker",
									commonconsts.KubeLabelDynamoNamespace:           "test-namespace-test-dynamo-graph-deployment",
									"nvidia.com/label1":                             "label1",
									"nvidia.com/label2":                             "label2",
								},
								Annotations: map[string]string{
									"nvidia.com/annotation1": "annotation1",
									"nvidia.com/annotation2": "annotation2",
								},
								Spec: grovev1alpha1.PodCliqueSpec{
									RoleName:     "worker-ldr",
									Replicas:     1,
									MinAvailable: new(int32(1)),
									PodSpec: corev1.PodSpec{
										RestartPolicy:                 corev1.RestartPolicyAlways,
										TerminationGracePeriodSeconds: new(int64(60)),
										SecurityContext: &corev1.PodSecurityContext{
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
										Containers: []corev1.Container{
											{
												Name:  commonconsts.MainContainerName,
												Image: "worker-image",
												Command: []string{
													"/bin/sh",
													"-c",
												},
												Args: []string{
													"python3 -m dynamo.sglang --dist-init-addr $(GROVE_PCSG_NAME)-$(GROVE_PCSG_INDEX)-worker-ldr-0.$(GROVE_HEADLESS_SERVICE):29500 --nnodes 3 --node-rank 0 --custom-flag custom-value",
												},
												Ports: []corev1.ContainerPort{
													{
														Protocol:      corev1.ProtocolTCP,
														Name:          commonconsts.DynamoSystemPortName,
														ContainerPort: int32(commonconsts.DynamoSystemPort),
													},
													{
														Protocol:      corev1.ProtocolTCP,
														Name:          commonconsts.DynamoNixlPortName,
														ContainerPort: int32(commonconsts.DynamoNixlPort),
													},
												},
												Env: []corev1.EnvVar{
													{
														Name:  "DYNAMO_POD_GANG_SET_REPLICAS",
														Value: "1",
													},
													{
														Name:  "DYN_SYSTEM_ENABLED",
														Value: "true",
													},
													{
														Name:  "DYN_SYSTEM_PORT",
														Value: "9090",
													},
													{
														Name:  "DYN_SYSTEM_USE_ENDPOINT_HEALTH_STATUS",
														Value: "[\"generate\"]",
													},
													{
														Name:  "WORKER_ENV_1",
														Value: "1",
													},
													{
														Name:  "NATS_SERVER",
														Value: "nats-address",
													},
													{
														Name:  "ETCD_ENDPOINTS",
														Value: "etcd-address",
													},
													{
														Name:  commonconsts.DynamoNamespaceEnvVar,
														Value: "test-namespace-test-dynamo-graph-deployment",
													},
													{
														Name:  commonconsts.DynamoComponentEnvVar,
														Value: commonconsts.ComponentTypeWorker,
													},
													{
														Name:  commonconsts.DynamoDiscoveryBackendEnvVar,
														Value: "kubernetes",
													},
													{
														Name:  "DYN_HEALTH_CHECK_ENABLED",
														Value: "false",
													},
													{
														Name:  "NIXL_TELEMETRY_ENABLE",
														Value: "n",
													},
													{
														Name:  "NIXL_TELEMETRY_EXPORTER",
														Value: "prometheus",
													},
													{
														Name:  "NIXL_TELEMETRY_PROMETHEUS_PORT",
														Value: "19090",
													},
													{
														Name:  "DYN_FORWARDPASS_METRIC_PORT",
														Value: "20380",
													},
													{
														Name:  "DYN_PARENT_DGD_K8S_NAME",
														Value: "test-dynamo-graph-deployment",
													},
													{
														Name:  "DYN_PARENT_DGD_K8S_NAMESPACE",
														Value: "test-namespace",
													},
													{
														Name: "POD_NAME",
														ValueFrom: &corev1.EnvVarSource{
															FieldRef: &corev1.ObjectFieldSelector{
																FieldPath: "metadata.name",
															},
														},
													},
													{
														Name: "POD_NAMESPACE",
														ValueFrom: &corev1.EnvVarSource{
															FieldRef: &corev1.ObjectFieldSelector{
																FieldPath: "metadata.namespace",
															},
														},
													},
													{
														Name: "POD_UID",
														ValueFrom: &corev1.EnvVarSource{
															FieldRef: &corev1.ObjectFieldSelector{
																FieldPath: "metadata.uid",
															},
														},
													},
												},
												Resources: corev1.ResourceRequirements{
													Requests: corev1.ResourceList{
														corev1.ResourceCPU:    resource.MustParse("2"),
														corev1.ResourceMemory: resource.MustParse("2Gi"),
													},
													Limits: corev1.ResourceList{
														corev1.ResourceCPU:                    resource.MustParse("2"),
														corev1.ResourceMemory:                 resource.MustParse("2Gi"),
														corev1.ResourceName("nvidia.com/gpu"): resource.MustParse("2"),
													},
												},
												VolumeMounts: []corev1.VolumeMount{
													{
														Name:      commonconsts.KubeValueNameSharedMemory,
														MountPath: commonconsts.DefaultSharedMemoryMountPath,
													},
												},
												LivenessProbe: &corev1.Probe{
													HTTPGet: &corev1.HTTPGetAction{
														Path: "/live",
														Port: intstr.FromString(commonconsts.DynamoSystemPortName),
													},
													TimeoutSeconds:   4,
													PeriodSeconds:    5,
													SuccessThreshold: 0,
													FailureThreshold: 1,
												},
												ReadinessProbe: &corev1.Probe{
													HTTPGet: &corev1.HTTPGetAction{
														Path: "/health",
														Port: intstr.FromString(commonconsts.DynamoSystemPortName),
													},
													TimeoutSeconds:   4,
													PeriodSeconds:    10,
													SuccessThreshold: 0,
													FailureThreshold: 3,
												},
												StartupProbe: &corev1.Probe{
													HTTPGet: &corev1.HTTPGetAction{
														Path: "/live",
														Port: intstr.FromString(commonconsts.DynamoSystemPortName),
													},
													TimeoutSeconds:   5,
													PeriodSeconds:    10,
													SuccessThreshold: 0,
													FailureThreshold: 720,
												},
											},
										},
									},
								},
							},
							{
								Name: "worker-wkr",
								Labels: map[string]string{
									commonconsts.KubeLabelDynamoComponentType:       commonconsts.ComponentTypeWorker,
									commonconsts.KubeLabelDynamoSubComponentType:    "test-sub-component",
									commonconsts.KubeLabelMetricsEnabled:            commonconsts.KubeLabelValueTrue,
									commonconsts.KubeLabelDynamoSelector:            "test-dynamo-graph-deployment-worker",
									commonconsts.KubeLabelDynamoGraphDeploymentName: "test-dynamo-graph-deployment",
									commonconsts.KubeLabelDynamoComponent:           "worker",
									commonconsts.KubeLabelDynamoNamespace:           "test-namespace-test-dynamo-graph-deployment",
									"nvidia.com/label1":                             "label1",
									"nvidia.com/label2":                             "label2",
								},
								Annotations: map[string]string{
									"nvidia.com/annotation1": "annotation1",
									"nvidia.com/annotation2": "annotation2",
								},
								Spec: grovev1alpha1.PodCliqueSpec{
									RoleName:     "worker-wkr",
									Replicas:     2,
									MinAvailable: new(int32(2)),
									// StartsAfter: []string{"worker-ldr"},
									PodSpec: corev1.PodSpec{
										RestartPolicy:                 corev1.RestartPolicyAlways,
										TerminationGracePeriodSeconds: new(int64(60)),
										SecurityContext: &corev1.PodSecurityContext{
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
										Containers: []corev1.Container{
											{
												Name:  commonconsts.MainContainerName,
												Image: "worker-image",
												Command: []string{
													"/bin/sh",
													"-c",
												},
												Args: []string{
													"python3 -m dynamo.sglang --dist-init-addr $(GROVE_PCSG_NAME)-$(GROVE_PCSG_INDEX)-worker-ldr-0.$(GROVE_HEADLESS_SERVICE):29500 --nnodes 3 --node-rank $((GROVE_PCLQ_POD_INDEX + 1)) --custom-flag custom-value",
												},
												Ports: []corev1.ContainerPort{
													{
														Protocol:      corev1.ProtocolTCP,
														Name:          commonconsts.DynamoSystemPortName,
														ContainerPort: int32(commonconsts.DynamoSystemPort),
													},
													{
														Protocol:      corev1.ProtocolTCP,
														Name:          commonconsts.DynamoNixlPortName,
														ContainerPort: int32(commonconsts.DynamoNixlPort),
													},
												},
												Env: []corev1.EnvVar{
													{
														Name:  "DYNAMO_POD_GANG_SET_REPLICAS",
														Value: "1",
													},
													{
														Name:  "DYN_SYSTEM_ENABLED",
														Value: "true",
													},
													{
														Name:  "DYN_SYSTEM_PORT",
														Value: "9090",
													},
													{
														Name:  "DYN_SYSTEM_USE_ENDPOINT_HEALTH_STATUS",
														Value: "[\"generate\"]",
													},
													{
														Name:  "WORKER_ENV_1",
														Value: "1",
													},
													{
														Name:  "NATS_SERVER",
														Value: "nats-address",
													},
													{
														Name:  "ETCD_ENDPOINTS",
														Value: "etcd-address",
													},
													{
														Name:  commonconsts.DynamoNamespaceEnvVar,
														Value: "test-namespace-test-dynamo-graph-deployment",
													},
													{
														Name:  commonconsts.DynamoComponentEnvVar,
														Value: commonconsts.ComponentTypeWorker,
													},
													{
														Name:  commonconsts.DynamoDiscoveryBackendEnvVar,
														Value: "kubernetes",
													},
													{
														Name:  "DYN_HEALTH_CHECK_ENABLED",
														Value: "false",
													},
													{
														Name:  "NIXL_TELEMETRY_ENABLE",
														Value: "n",
													},
													{
														Name:  "NIXL_TELEMETRY_EXPORTER",
														Value: "prometheus",
													},
													{
														Name:  "NIXL_TELEMETRY_PROMETHEUS_PORT",
														Value: "19090",
													},
													{
														Name:  "DYN_FORWARDPASS_METRIC_PORT",
														Value: "20380",
													},
													{
														Name:  "DYN_PARENT_DGD_K8S_NAME",
														Value: "test-dynamo-graph-deployment",
													},
													{
														Name:  "DYN_PARENT_DGD_K8S_NAMESPACE",
														Value: "test-namespace",
													},
													{
														Name: "POD_NAME",
														ValueFrom: &corev1.EnvVarSource{
															FieldRef: &corev1.ObjectFieldSelector{
																FieldPath: "metadata.name",
															},
														},
													},
													{
														Name: "POD_NAMESPACE",
														ValueFrom: &corev1.EnvVarSource{
															FieldRef: &corev1.ObjectFieldSelector{
																FieldPath: "metadata.namespace",
															},
														},
													},
													{
														Name: "POD_UID",
														ValueFrom: &corev1.EnvVarSource{
															FieldRef: &corev1.ObjectFieldSelector{
																FieldPath: "metadata.uid",
															},
														},
													},
												},
												Resources: corev1.ResourceRequirements{
													Requests: corev1.ResourceList{
														corev1.ResourceCPU:    resource.MustParse("2"),
														corev1.ResourceMemory: resource.MustParse("2Gi"),
													},
													Limits: corev1.ResourceList{
														corev1.ResourceCPU:                    resource.MustParse("2"),
														corev1.ResourceMemory:                 resource.MustParse("2Gi"),
														corev1.ResourceName("nvidia.com/gpu"): resource.MustParse("2"),
													},
												},
												VolumeMounts: []corev1.VolumeMount{
													{
														Name:      commonconsts.KubeValueNameSharedMemory,
														MountPath: commonconsts.DefaultSharedMemoryMountPath,
													},
												},
											},
										},
									},
								},
							},
							{
								Name: "frontend",
								Labels: map[string]string{
									commonconsts.KubeLabelMetricsEnabled:            commonconsts.KubeLabelValueTrue,
									commonconsts.KubeLabelDynamoSelector:            "test-dynamo-graph-deployment-frontend",
									commonconsts.KubeLabelDynamoComponentType:       commonconsts.ComponentTypeFrontend,
									commonconsts.KubeLabelDynamoGraphDeploymentName: "test-dynamo-graph-deployment",
									commonconsts.KubeLabelDynamoComponent:           "Frontend",
									commonconsts.KubeLabelDynamoNamespace:           "test-namespace-test-dynamo-graph-deployment",
								},
								Annotations: map[string]string{},
								Spec: grovev1alpha1.PodCliqueSpec{
									RoleName:     "frontend",
									Replicas:     1,
									MinAvailable: new(int32(1)),
									PodSpec: corev1.PodSpec{
										Volumes: []corev1.Volume{
											{
												Name: "shared-memory",
												EmptyDir: &corev1.EmptyDirVolumeSource{
													Medium:    corev1.StorageMediumMemory,
													SizeLimit: func() *resource.Quantity { q := resource.MustParse(commonconsts.DefaultSharedMemorySize); return &q }(),
												},
											},
										},
										ImagePullSecrets: []corev1.LocalObjectReference{
											{
												Name: "frontend-secret",
											},
										},
										TerminationGracePeriodSeconds: new(int64(10)),
										SecurityContext: &corev1.PodSecurityContext{
											FSGroup: ptr.To(int64(commonconsts.DefaultSecurityContextFSGroup)),
										},
										RestartPolicy: corev1.RestartPolicyAlways,
										Containers: []corev1.Container{
											{
												Name:  commonconsts.MainContainerName,
												Image: "frontend-image",
												Command: []string{
													"/bin/sh",
													"-c",
													"echo $FRONTEND_ENV_1",
												},
												Args: []string{
													"--frontend-env-1",
													"1",
												},
												EnvFrom: []corev1.EnvFromSource{
													{
														SecretRef: &corev1.SecretEnvSource{
															Name: "frontend-secret",
														},
													},
												},
												LivenessProbe: &corev1.Probe{
													HTTPGet: &corev1.HTTPGetAction{
														Path: "/health",
														Port: intstr.FromInt(8080),
													},
												},
												ReadinessProbe: &corev1.Probe{
													HTTPGet: &corev1.HTTPGetAction{
														Path: "/ready",
														Port: intstr.FromInt(8080),
													},
												},
												Env: []corev1.EnvVar{
													{
														Name:  "DYN_HTTP_PORT",
														Value: fmt.Sprintf("%d", commonconsts.DynamoServicePort),
													},
													{
														Name:  "DYNAMO_POD_GANG_SET_REPLICAS",
														Value: "1",
													},
													{
														Name:  "FRONTEND_ENV_1",
														Value: "1",
													},
													{
														Name:  "DYNAMO_PORT",
														Value: fmt.Sprintf("%d", commonconsts.DynamoServicePort),
													},
													{
														Name:  "NATS_SERVER",
														Value: "nats-address",
													},
													{
														Name:  "ETCD_ENDPOINTS",
														Value: "etcd-address",
													},
													{
														Name:  commonconsts.DynamoNamespaceEnvVar,
														Value: "test-namespace-test-dynamo-graph-deployment",
													},
													{
														Name:  commonconsts.DynamoNamespacePrefixEnvVar,
														Value: "test-namespace-test-dynamo-graph-deployment",
													},
													{
														Name:  commonconsts.DynamoComponentEnvVar,
														Value: commonconsts.ComponentTypeFrontend,
													},
													{
														Name:  commonconsts.DynamoDiscoveryBackendEnvVar,
														Value: "kubernetes",
													},
													{
														Name:  "DYN_PARENT_DGD_K8S_NAME",
														Value: "test-dynamo-graph-deployment",
													},
													{
														Name:  "DYN_PARENT_DGD_K8S_NAMESPACE",
														Value: "test-namespace",
													},
													{
														Name: "POD_NAME",
														ValueFrom: &corev1.EnvVarSource{
															FieldRef: &corev1.ObjectFieldSelector{
																FieldPath: "metadata.name",
															},
														},
													},
													{
														Name: "POD_NAMESPACE",
														ValueFrom: &corev1.EnvVarSource{
															FieldRef: &corev1.ObjectFieldSelector{
																FieldPath: "metadata.namespace",
															},
														},
													},
													{
														Name: "POD_UID",
														ValueFrom: &corev1.EnvVarSource{
															FieldRef: &corev1.ObjectFieldSelector{
																FieldPath: "metadata.uid",
															},
														},
													},
												},
												Resources: corev1.ResourceRequirements{
													Requests: corev1.ResourceList{
														corev1.ResourceCPU:    resource.MustParse("1"),
														corev1.ResourceMemory: resource.MustParse("1Gi"),
													},
													Limits: corev1.ResourceList{
														corev1.ResourceCPU:                    resource.MustParse("1"),
														corev1.ResourceMemory:                 resource.MustParse("1Gi"),
														corev1.ResourceName("nvidia.com/gpu"): resource.MustParse("1"),
													},
												},
												Ports: []corev1.ContainerPort{
													{
														Protocol:      corev1.ProtocolTCP,
														Name:          commonconsts.DynamoContainerPortName,
														ContainerPort: int32(commonconsts.DynamoServicePort),
													},
												},
												VolumeMounts: []corev1.VolumeMount{
													{
														Name:      commonconsts.KubeValueNameSharedMemory,
														MountPath: commonconsts.DefaultSharedMemoryMountPath,
													},
												},
											},
										},
									},
								},
							},
							{
								Name: "planner",
								Labels: map[string]string{
									commonconsts.KubeLabelDynamoSelector:            "test-dynamo-graph-deployment-planner",
									commonconsts.KubeLabelDynamoComponent:           "Planner",
									commonconsts.KubeLabelMetricsEnabled:            commonconsts.KubeLabelValueTrue,
									commonconsts.KubeLabelDynamoGraphDeploymentName: "test-dynamo-graph-deployment",
									commonconsts.KubeLabelDynamoComponentType:       commonconsts.ComponentTypePlanner,
									commonconsts.KubeLabelDynamoNamespace:           "test-namespace-test-dynamo-graph-deployment",
								},
								Annotations: map[string]string{},
								Spec: grovev1alpha1.PodCliqueSpec{
									RoleName:     "planner",
									Replicas:     2,
									MinAvailable: new(int32(1)),
									PodSpec: corev1.PodSpec{
										TerminationGracePeriodSeconds: new(int64(60)),
										ServiceAccountName:            commonconsts.PlannerServiceAccountName,
										SecurityContext: &corev1.PodSecurityContext{
											FSGroup: ptr.To(int64(commonconsts.DefaultSecurityContextFSGroup)),
										},
										RestartPolicy: corev1.RestartPolicyAlways,
										Volumes: []corev1.Volume{
											{
												Name: "dynamo-pvc",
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
										Containers: []corev1.Container{
											{
												Name:  commonconsts.MainContainerName,
												Image: "planner-image",
												Command: []string{
													"/bin/sh",
													"-c",
													"echo $PLANNER_ENV_1",
												},
												Args: []string{
													"--planner-env-1",
													"1",
												},
												Ports: []corev1.ContainerPort{
													{Name: commonconsts.DynamoMetricsPortName, ContainerPort: int32(commonconsts.DynamoPlannerMetricsPort), Protocol: corev1.ProtocolTCP},
													{Name: commonconsts.DynamoSystemPortName, ContainerPort: int32(commonconsts.DynamoSystemPort), Protocol: corev1.ProtocolTCP},
												},
												EnvFrom: []corev1.EnvFromSource{
													{
														SecretRef: &corev1.SecretEnvSource{
															Name: "planner-secret",
														},
													},
												},
												LivenessProbe: &corev1.Probe{
													HTTPGet: &corev1.HTTPGetAction{
														Path: "/health",
														Port: intstr.FromInt(8080),
													},
												},
												ReadinessProbe: &corev1.Probe{
													HTTPGet: &corev1.HTTPGetAction{
														Path: "/ready",
														Port: intstr.FromInt(8080),
													},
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
												Env: []corev1.EnvVar{
													{
														Name:  "DYNAMO_POD_GANG_SET_REPLICAS",
														Value: "1",
													},
													{
														Name:  "PLANNER_ENV_1",
														Value: "2",
													},
													{
														Name:  "NATS_SERVER",
														Value: "nats-address",
													},
													{
														Name:  "ETCD_ENDPOINTS",
														Value: "etcd-address",
													},
													{
														Name:  commonconsts.DynamoNamespaceEnvVar,
														Value: "test-namespace-test-dynamo-graph-deployment",
													},
													{
														Name:  commonconsts.DynamoComponentEnvVar,
														Value: commonconsts.ComponentTypePlanner,
													},
													{
														Name:  commonconsts.DynamoDiscoveryBackendEnvVar,
														Value: "kubernetes",
													},
													{
														Name:  "DYN_PARENT_DGD_K8S_NAME",
														Value: "test-dynamo-graph-deployment",
													},
													{
														Name:  "DYN_PARENT_DGD_K8S_NAMESPACE",
														Value: "test-namespace",
													},
													{
														Name:  "DYN_SYSTEM_PORT",
														Value: fmt.Sprintf("%d", commonconsts.DynamoSystemPort),
													},
													{
														Name:  "PLANNER_PROMETHEUS_PORT",
														Value: fmt.Sprintf("%d", commonconsts.DynamoPlannerMetricsPort),
													},
													{
														Name: "POD_NAME",
														ValueFrom: &corev1.EnvVarSource{
															FieldRef: &corev1.ObjectFieldSelector{
																FieldPath: "metadata.name",
															},
														},
													},
													{
														Name: "POD_NAMESPACE",
														ValueFrom: &corev1.EnvVarSource{
															FieldRef: &corev1.ObjectFieldSelector{
																FieldPath: "metadata.namespace",
															},
														},
													},
													{
														Name: "POD_UID",
														ValueFrom: &corev1.EnvVarSource{
															FieldRef: &corev1.ObjectFieldSelector{
																FieldPath: "metadata.uid",
															},
														},
													},
												},
												Resources: corev1.ResourceRequirements{
													Requests: corev1.ResourceList{
														corev1.ResourceCPU:    resource.MustParse("2"),
														corev1.ResourceMemory: resource.MustParse("2Gi"),
													},
													Limits: corev1.ResourceList{
														corev1.ResourceCPU:                    resource.MustParse("2"),
														corev1.ResourceMemory:                 resource.MustParse("2Gi"),
														corev1.ResourceName("nvidia.com/gpu"): resource.MustParse("2"),
													},
												},
												VolumeMounts: []corev1.VolumeMount{
													{
														Name:      "dynamo-pvc",
														MountPath: "/planner",
													},
													{
														Name:      "shared-memory",
														MountPath: commonconsts.DefaultSharedMemoryMountPath,
													},
												},
											},
										},
									},
								},
							},
						},
					},
				},
			},
			wantErr: false,
		},
		{
			name: "test_generate_grove_pod_gang_set_multinode vllm",
			args: args{
				ctx: context.Background(),
				controllerConfig: &configv1alpha1.OperatorConfiguration{
					Infrastructure: configv1alpha1.InfrastructureConfiguration{
						ETCDAddress: "etcd-address",
						NATSAddress: "nats-address",
					},
					Orchestrators: configv1alpha1.OrchestratorConfiguration{
						Grove: configv1alpha1.GroveConfiguration{
							TerminationDelay: metav1.Duration{Duration: 15 * time.Minute},
						},
					},
				},
				dynamoDeployment: &v1alpha1.DynamoGraphDeployment{
					Name:      "test-dynamo-graph-deployment",
					Namespace: "test-namespace",
					Spec: v1alpha1.DynamoGraphDeploymentSpec{
						Envs: []corev1.EnvVar{
							{
								Name:  "DYNAMO_POD_GANG_SET_REPLICAS",
								Value: "1",
							},
						},
						BackendFramework: string(BackendFrameworkVLLM),
						Services: map[string]*v1alpha1.DynamoComponentDeploymentSharedSpec{
							"Frontend": {
								Replicas:      &[]int32{1}[0],
								ComponentType: commonconsts.ComponentTypeFrontend,
								Resources: &v1alpha1.Resources{
									Requests: &v1alpha1.ResourceItem{
										CPU:    "1",
										Memory: "1Gi",
									},
									Limits: &v1alpha1.ResourceItem{
										CPU:    "1",
										Memory: "1Gi",
										GPU:    "1",
									},
								},
								Envs: []corev1.EnvVar{
									{
										Name:  "FRONTEND_ENV_1",
										Value: "1",
									},
								},
								EnvFromSecret: &[]string{"frontend-secret"}[0],
								LivenessProbe: &corev1.Probe{
									HTTPGet: &corev1.HTTPGetAction{
										Path: "/health",
										Port: intstr.FromInt(8080),
									},
								},
								ReadinessProbe: &corev1.Probe{
									HTTPGet: &corev1.HTTPGetAction{
										Path: "/ready",
										Port: intstr.FromInt(8080),
									},
								},
								ExtraPodSpec: &v1alpha1.ExtraPodSpec{
									PodSpec: &corev1.PodSpec{
										ImagePullSecrets: []corev1.LocalObjectReference{
											{
												Name: "frontend-secret",
											},
										},
										TerminationGracePeriodSeconds: new(int64(10)),
									},
									MainContainer: &corev1.Container{
										Command: []string{
											"/bin/sh",
											"-c",
											"echo $FRONTEND_ENV_1",
										},
										Args: []string{
											"--frontend-env-1",
											"1",
										},
										Image: "frontend-image",
									},
								},
							},
							"worker": {

								Multinode: &v1alpha1.MultinodeSpec{
									NodeCount: 3,
								},
								ExtraPodMetadata: &v1alpha1.ExtraPodMetadata{
									Annotations: map[string]string{
										"nvidia.com/annotation1": "annotation1",
										"nvidia.com/annotation2": "annotation2",
									},
									Labels: map[string]string{
										"nvidia.com/label1": "label1",
										"nvidia.com/label2": "label2",
									},
								},
								Replicas:      &[]int32{5}[0],
								ComponentType: commonconsts.ComponentTypeWorker,
								ExtraPodSpec: &v1alpha1.ExtraPodSpec{
									MainContainer: &corev1.Container{
										Image: "worker-image",
										Command: []string{
											"python3",
											"-m",
											"dynamo.vllm",
										},
										Args: []string{
											"--custom-flag",
											"custom-value",
											"--tensor-parallel-size",
											"4",
											"--pipeline-parallel-size",
											"1",
										},
										StartupProbe: &corev1.Probe{
											HTTPGet: &corev1.HTTPGetAction{
												Path: "/startup",
												Port: intstr.FromInt(8080),
											},
										},
									},
								},
								ReadinessProbe: &corev1.Probe{
									HTTPGet: &corev1.HTTPGetAction{
										Path: "/ready",
										Port: intstr.FromInt(8080),
									},
								},
								LivenessProbe: &corev1.Probe{
									HTTPGet: &corev1.HTTPGetAction{
										Path: "/health",
										Port: intstr.FromInt(8080),
									},
								},
								Resources: &v1alpha1.Resources{
									Requests: &v1alpha1.ResourceItem{
										CPU:    "2",
										Memory: "2Gi",
									},
									Limits: &v1alpha1.ResourceItem{
										CPU:    "2",
										Memory: "2Gi",
										GPU:    "2",
									},
								},
								Envs: []corev1.EnvVar{
									{
										Name:  "WORKER_ENV_1",
										Value: "1",
									},
								},
							},
							"Planner": {

								ComponentType: commonconsts.ComponentTypePlanner,
								Replicas:      &[]int32{2}[0],
								Resources: &v1alpha1.Resources{
									Requests: &v1alpha1.ResourceItem{
										CPU:    "2",
										Memory: "2Gi",
									},
									Limits: &v1alpha1.ResourceItem{
										CPU:    "2",
										Memory: "2Gi",
										GPU:    "2",
									},
								},
								Envs: []corev1.EnvVar{
									{
										Name:  "PLANNER_ENV_1",
										Value: "2",
									},
								},
								VolumeMounts: []v1alpha1.VolumeMount{
									{
										Name:       "dynamo-pvc",
										MountPoint: "/planner",
									},
								},
								EnvFromSecret: &[]string{"planner-secret"}[0],
								LivenessProbe: &corev1.Probe{
									HTTPGet: &corev1.HTTPGetAction{
										Path: "/health",
										Port: intstr.FromInt(8080),
									},
								},
								ReadinessProbe: &corev1.Probe{
									HTTPGet: &corev1.HTTPGetAction{
										Path: "/ready",
										Port: intstr.FromInt(8080),
									},
								},
								ExtraPodSpec: &v1alpha1.ExtraPodSpec{
									MainContainer: &corev1.Container{
										Command: []string{
											"/bin/sh",
											"-c",
											"echo $PLANNER_ENV_1",
										},
										Args: []string{
											"--planner-env-1",
											"1",
										},
										Image: "planner-image",
									},
								},
							},
						},
					},
				},
			},
			want: &grovev1alpha1.PodCliqueSet{
				Name:      "test-dynamo-graph-deployment",
				Namespace: "test-namespace",
				Labels: map[string]string{
					commonconsts.KubeLabelDynamoGraphDeploymentName: "test-dynamo-graph-deployment",
				},
				Spec: grovev1alpha1.PodCliqueSetSpec{
					Replicas: 1,
					Template: grovev1alpha1.PodCliqueSetTemplateSpec{
						StartupType: ptr.To(grovev1alpha1.CliqueStartupTypeAnyOrder),
						HeadlessServiceConfig: &grovev1alpha1.HeadlessServiceConfig{
							PublishNotReadyAddresses: true,
						},
						TerminationDelay: &metav1.Duration{Duration: 15 * time.Minute},
						PodCliqueScalingGroupConfigs: []grovev1alpha1.PodCliqueScalingGroupConfig{
							{
								Name: "worker",
								CliqueNames: []string{
									"worker-ldr",
									"worker-wkr",
								},
								Replicas:     new(int32(5)),
								MinAvailable: new(int32(1)),
							},
						},
						// StartupType: ptr.To(grovev1alpha1.CliqueStartupTypeExplicit),
						Cliques: []*grovev1alpha1.PodCliqueTemplateSpec{
							{
								Name: "worker-ldr",
								Labels: map[string]string{
									commonconsts.KubeLabelDynamoSelector:            "test-dynamo-graph-deployment-worker",
									commonconsts.KubeLabelDynamoComponent:           "worker",
									commonconsts.KubeLabelMetricsEnabled:            commonconsts.KubeLabelValueTrue,
									commonconsts.KubeLabelDynamoComponentType:       commonconsts.ComponentTypeWorker,
									commonconsts.KubeLabelDynamoGraphDeploymentName: "test-dynamo-graph-deployment",
									commonconsts.KubeLabelDynamoNamespace:           "test-namespace-test-dynamo-graph-deployment",
									"nvidia.com/label1":                             "label1",
									"nvidia.com/label2":                             "label2",
								},
								Annotations: map[string]string{
									"nvidia.com/annotation1": "annotation1",
									"nvidia.com/annotation2": "annotation2",
								},
								Spec: grovev1alpha1.PodCliqueSpec{
									RoleName:     "worker-ldr",
									Replicas:     1,
									MinAvailable: new(int32(1)),
									PodSpec: corev1.PodSpec{
										Volumes: []corev1.Volume{
											{
												Name: "shared-memory",
												EmptyDir: &corev1.EmptyDirVolumeSource{
													Medium:    corev1.StorageMediumMemory,
													SizeLimit: func() *resource.Quantity { q := resource.MustParse(commonconsts.DefaultSharedMemorySize); return &q }(),
												},
											},
										},
										TerminationGracePeriodSeconds: new(int64(60)),
										SecurityContext: &corev1.PodSecurityContext{
											FSGroup: ptr.To(int64(commonconsts.DefaultSecurityContextFSGroup)),
										},
										RestartPolicy: corev1.RestartPolicyAlways,
										Containers: []corev1.Container{
											{
												Name:  commonconsts.MainContainerName,
												Image: "worker-image",
												Command: []string{
													"/bin/sh",
													"-c",
												},
												Args: []string{
													"ray start --head --port=6379 && python3 -m dynamo.vllm --custom-flag custom-value --tensor-parallel-size 4 --pipeline-parallel-size 1 --distributed-executor-backend ray",
												},
												Ports: []corev1.ContainerPort{
													{
														Protocol:      corev1.ProtocolTCP,
														Name:          commonconsts.DynamoSystemPortName,
														ContainerPort: int32(commonconsts.DynamoSystemPort),
													},
													{
														Protocol:      corev1.ProtocolTCP,
														Name:          commonconsts.DynamoNixlPortName,
														ContainerPort: int32(commonconsts.DynamoNixlPort),
													},
												},
												Env: []corev1.EnvVar{
													{
														Name:  "DYNAMO_POD_GANG_SET_REPLICAS",
														Value: "1",
													},
													{
														Name:  "DYN_SYSTEM_PORT",
														Value: "9090",
													},
													{
														Name:  "DYN_SYSTEM_ENABLED",
														Value: "true",
													},
													{
														Name:  "DYN_SYSTEM_USE_ENDPOINT_HEALTH_STATUS",
														Value: "[\"generate\"]",
													},
													{
														Name:  "WORKER_ENV_1",
														Value: "1",
													},
													{
														Name:  "NATS_SERVER",
														Value: "nats-address",
													},
													{
														Name:  "ETCD_ENDPOINTS",
														Value: "etcd-address",
													},
													{
														Name:  commonconsts.DynamoNamespaceEnvVar,
														Value: "test-namespace-test-dynamo-graph-deployment",
													},
													{
														Name:  commonconsts.DynamoComponentEnvVar,
														Value: commonconsts.ComponentTypeWorker,
													},
													{
														Name:  commonconsts.DynamoDiscoveryBackendEnvVar,
														Value: "kubernetes",
													},
													{
														Name:  "DYN_HEALTH_CHECK_ENABLED",
														Value: "false",
													},
													{
														Name:  "NIXL_TELEMETRY_ENABLE",
														Value: "n",
													},
													{
														Name:  "NIXL_TELEMETRY_EXPORTER",
														Value: "prometheus",
													},
													{
														Name:  "NIXL_TELEMETRY_PROMETHEUS_PORT",
														Value: "19090",
													},
													{
														Name:  "DYN_FORWARDPASS_METRIC_PORT",
														Value: "20380",
													},
													{
														Name:  "DYN_PARENT_DGD_K8S_NAME",
														Value: "test-dynamo-graph-deployment",
													},
													{
														Name:  "DYN_PARENT_DGD_K8S_NAMESPACE",
														Value: "test-namespace",
													},
													{
														Name: "POD_NAME",
														ValueFrom: &corev1.EnvVarSource{
															FieldRef: &corev1.ObjectFieldSelector{
																FieldPath: "metadata.name",
															},
														},
													},
													{
														Name: "POD_NAMESPACE",
														ValueFrom: &corev1.EnvVarSource{
															FieldRef: &corev1.ObjectFieldSelector{
																FieldPath: "metadata.namespace",
															},
														},
													},
													{
														Name: "POD_UID",
														ValueFrom: &corev1.EnvVarSource{
															FieldRef: &corev1.ObjectFieldSelector{
																FieldPath: "metadata.uid",
															},
														},
													},
												},
												Resources: corev1.ResourceRequirements{
													Requests: corev1.ResourceList{
														corev1.ResourceCPU:    resource.MustParse("2"),
														corev1.ResourceMemory: resource.MustParse("2Gi"),
													},
													Limits: corev1.ResourceList{
														corev1.ResourceCPU:                    resource.MustParse("2"),
														corev1.ResourceMemory:                 resource.MustParse("2Gi"),
														corev1.ResourceName("nvidia.com/gpu"): resource.MustParse("2"),
													},
												},
												VolumeMounts: []corev1.VolumeMount{
													{
														Name:      commonconsts.KubeValueNameSharedMemory,
														MountPath: commonconsts.DefaultSharedMemoryMountPath,
													},
												},
												ReadinessProbe: &corev1.Probe{
													HTTPGet: &corev1.HTTPGetAction{
														Path: "/ready",
														Port: intstr.FromInt(8080),
													},
												},
												LivenessProbe: &corev1.Probe{
													HTTPGet: &corev1.HTTPGetAction{
														Path: "/health",
														Port: intstr.FromInt(8080),
													},
												},
												StartupProbe: &corev1.Probe{
													HTTPGet: &corev1.HTTPGetAction{
														Path: "/startup",
														Port: intstr.FromInt(8080),
													},
												},
											},
										},
									},
								},
							},
							{
								Name: "worker-wkr",
								Labels: map[string]string{
									commonconsts.KubeLabelDynamoComponentType:       commonconsts.ComponentTypeWorker,
									commonconsts.KubeLabelMetricsEnabled:            commonconsts.KubeLabelValueTrue,
									commonconsts.KubeLabelDynamoSelector:            "test-dynamo-graph-deployment-worker",
									commonconsts.KubeLabelDynamoComponent:           "worker",
									commonconsts.KubeLabelDynamoGraphDeploymentName: "test-dynamo-graph-deployment",
									commonconsts.KubeLabelDynamoNamespace:           "test-namespace-test-dynamo-graph-deployment",
									"nvidia.com/label1":                             "label1",
									"nvidia.com/label2":                             "label2",
								},
								Annotations: map[string]string{
									"nvidia.com/annotation1": "annotation1",
									"nvidia.com/annotation2": "annotation2",
								},
								Spec: grovev1alpha1.PodCliqueSpec{
									RoleName:     "worker-wkr",
									Replicas:     2,
									MinAvailable: new(int32(2)),
									// StartsAfter: []string{"worker-ldr"},
									PodSpec: corev1.PodSpec{
										TerminationGracePeriodSeconds: new(int64(60)),
										SecurityContext: &corev1.PodSecurityContext{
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
										RestartPolicy: corev1.RestartPolicyAlways,
										Containers: []corev1.Container{
											{
												Name:  commonconsts.MainContainerName,
												Image: "worker-image",
												Command: []string{
													"/bin/sh",
													"-c",
												},
												Args: []string{
													"ray start --address=$(GROVE_PCSG_NAME)-$(GROVE_PCSG_INDEX)-worker-ldr-0.$(GROVE_HEADLESS_SERVICE):6379 --block",
												},
												Ports: []corev1.ContainerPort{
													{
														Protocol:      corev1.ProtocolTCP,
														Name:          commonconsts.DynamoSystemPortName,
														ContainerPort: int32(commonconsts.DynamoSystemPort),
													},
													{
														Protocol:      corev1.ProtocolTCP,
														Name:          commonconsts.DynamoNixlPortName,
														ContainerPort: int32(commonconsts.DynamoNixlPort),
													},
												},
												Env: []corev1.EnvVar{
													{
														Name:  "DYNAMO_POD_GANG_SET_REPLICAS",
														Value: "1",
													},
													{
														Name:  "DYN_SYSTEM_PORT",
														Value: "9090",
													},
													{
														Name:  "DYN_SYSTEM_ENABLED",
														Value: "true",
													},
													{
														Name:  "DYN_SYSTEM_USE_ENDPOINT_HEALTH_STATUS",
														Value: "[\"generate\"]",
													},
													{
														Name:  "WORKER_ENV_1",
														Value: "1",
													},
													{
														Name:  "NATS_SERVER",
														Value: "nats-address",
													},
													{
														Name:  "ETCD_ENDPOINTS",
														Value: "etcd-address",
													},
													{
														Name:  commonconsts.DynamoNamespaceEnvVar,
														Value: "test-namespace-test-dynamo-graph-deployment",
													},
													{
														Name:  commonconsts.DynamoComponentEnvVar,
														Value: commonconsts.ComponentTypeWorker,
													},
													{
														Name:  commonconsts.DynamoDiscoveryBackendEnvVar,
														Value: "kubernetes",
													},
													{
														Name:  "DYN_HEALTH_CHECK_ENABLED",
														Value: "false",
													},
													{
														Name:  "NIXL_TELEMETRY_ENABLE",
														Value: "n",
													},
													{
														Name:  "NIXL_TELEMETRY_EXPORTER",
														Value: "prometheus",
													},
													{
														Name:  "NIXL_TELEMETRY_PROMETHEUS_PORT",
														Value: "19090",
													},
													{
														Name:  "DYN_FORWARDPASS_METRIC_PORT",
														Value: "20380",
													},
													{
														Name:  "DYN_PARENT_DGD_K8S_NAME",
														Value: "test-dynamo-graph-deployment",
													},
													{
														Name:  "DYN_PARENT_DGD_K8S_NAMESPACE",
														Value: "test-namespace",
													},
													{
														Name: "POD_NAME",
														ValueFrom: &corev1.EnvVarSource{
															FieldRef: &corev1.ObjectFieldSelector{
																FieldPath: "metadata.name",
															},
														},
													},
													{
														Name: "POD_NAMESPACE",
														ValueFrom: &corev1.EnvVarSource{
															FieldRef: &corev1.ObjectFieldSelector{
																FieldPath: "metadata.namespace",
															},
														},
													},
													{
														Name: "POD_UID",
														ValueFrom: &corev1.EnvVarSource{
															FieldRef: &corev1.ObjectFieldSelector{
																FieldPath: "metadata.uid",
															},
														},
													},
												},
												Resources: corev1.ResourceRequirements{
													Requests: corev1.ResourceList{
														corev1.ResourceCPU:    resource.MustParse("2"),
														corev1.ResourceMemory: resource.MustParse("2Gi"),
													},
													Limits: corev1.ResourceList{
														corev1.ResourceCPU:                    resource.MustParse("2"),
														corev1.ResourceMemory:                 resource.MustParse("2Gi"),
														corev1.ResourceName("nvidia.com/gpu"): resource.MustParse("2"),
													},
												},
												VolumeMounts: []corev1.VolumeMount{
													{
														Name:      commonconsts.KubeValueNameSharedMemory,
														MountPath: commonconsts.DefaultSharedMemoryMountPath,
													},
												},
											},
										},
									},
								},
							},
							{
								Name: "frontend",
								Labels: map[string]string{
									commonconsts.KubeLabelDynamoComponentType:       commonconsts.ComponentTypeFrontend,
									commonconsts.KubeLabelMetricsEnabled:            commonconsts.KubeLabelValueTrue,
									commonconsts.KubeLabelDynamoSelector:            "test-dynamo-graph-deployment-frontend",
									commonconsts.KubeLabelDynamoGraphDeploymentName: "test-dynamo-graph-deployment",
									commonconsts.KubeLabelDynamoComponent:           "Frontend",
									commonconsts.KubeLabelDynamoNamespace:           "test-namespace-test-dynamo-graph-deployment",
								},
								Annotations: map[string]string{},
								Spec: grovev1alpha1.PodCliqueSpec{
									RoleName:     "frontend",
									Replicas:     1,
									MinAvailable: new(int32(1)),
									PodSpec: corev1.PodSpec{
										Volumes: []corev1.Volume{
											{
												Name: "shared-memory",
												EmptyDir: &corev1.EmptyDirVolumeSource{
													Medium:    corev1.StorageMediumMemory,
													SizeLimit: func() *resource.Quantity { q := resource.MustParse(commonconsts.DefaultSharedMemorySize); return &q }(),
												},
											},
										},
										ImagePullSecrets: []corev1.LocalObjectReference{
											{
												Name: "frontend-secret",
											},
										},
										TerminationGracePeriodSeconds: new(int64(10)),
										SecurityContext: &corev1.PodSecurityContext{
											FSGroup: ptr.To(int64(commonconsts.DefaultSecurityContextFSGroup)),
										},
										RestartPolicy: corev1.RestartPolicyAlways,
										Containers: []corev1.Container{
											{
												Name:  commonconsts.MainContainerName,
												Image: "frontend-image",
												Command: []string{
													"/bin/sh",
													"-c",
													"echo $FRONTEND_ENV_1",
												},
												Args: []string{
													"--frontend-env-1",
													"1",
												},
												EnvFrom: []corev1.EnvFromSource{
													{
														SecretRef: &corev1.SecretEnvSource{
															Name: "frontend-secret",
														},
													},
												},
												LivenessProbe: &corev1.Probe{
													HTTPGet: &corev1.HTTPGetAction{
														Path: "/health",
														Port: intstr.FromInt(8080),
													},
												},
												ReadinessProbe: &corev1.Probe{
													HTTPGet: &corev1.HTTPGetAction{
														Path: "/ready",
														Port: intstr.FromInt(8080),
													},
												},
												Env: []corev1.EnvVar{
													{
														Name:  "DYN_HTTP_PORT",
														Value: fmt.Sprintf("%d", commonconsts.DynamoServicePort),
													},
													{
														Name:  "DYNAMO_POD_GANG_SET_REPLICAS",
														Value: "1",
													},
													{
														Name:  "FRONTEND_ENV_1",
														Value: "1",
													},
													{
														Name:  "DYNAMO_PORT",
														Value: fmt.Sprintf("%d", commonconsts.DynamoServicePort),
													},
													{
														Name:  "NATS_SERVER",
														Value: "nats-address",
													},
													{
														Name:  "ETCD_ENDPOINTS",
														Value: "etcd-address",
													},
													{
														Name:  commonconsts.DynamoNamespaceEnvVar,
														Value: "test-namespace-test-dynamo-graph-deployment",
													},
													{
														Name:  commonconsts.DynamoNamespacePrefixEnvVar,
														Value: "test-namespace-test-dynamo-graph-deployment",
													},
													{
														Name:  commonconsts.DynamoComponentEnvVar,
														Value: commonconsts.ComponentTypeFrontend,
													},
													{
														Name:  commonconsts.DynamoDiscoveryBackendEnvVar,
														Value: "kubernetes",
													},
													{
														Name:  "DYN_PARENT_DGD_K8S_NAME",
														Value: "test-dynamo-graph-deployment",
													},
													{
														Name:  "DYN_PARENT_DGD_K8S_NAMESPACE",
														Value: "test-namespace",
													},
													{
														Name: "POD_NAME",
														ValueFrom: &corev1.EnvVarSource{
															FieldRef: &corev1.ObjectFieldSelector{
																FieldPath: "metadata.name",
															},
														},
													},
													{
														Name: "POD_NAMESPACE",
														ValueFrom: &corev1.EnvVarSource{
															FieldRef: &corev1.ObjectFieldSelector{
																FieldPath: "metadata.namespace",
															},
														},
													},
													{
														Name: "POD_UID",
														ValueFrom: &corev1.EnvVarSource{
															FieldRef: &corev1.ObjectFieldSelector{
																FieldPath: "metadata.uid",
															},
														},
													},
												},
												Resources: corev1.ResourceRequirements{
													Requests: corev1.ResourceList{
														corev1.ResourceCPU:    resource.MustParse("1"),
														corev1.ResourceMemory: resource.MustParse("1Gi"),
													},
													Limits: corev1.ResourceList{
														corev1.ResourceCPU:                    resource.MustParse("1"),
														corev1.ResourceMemory:                 resource.MustParse("1Gi"),
														corev1.ResourceName("nvidia.com/gpu"): resource.MustParse("1"),
													},
												},
												Ports: []corev1.ContainerPort{
													{
														Protocol:      corev1.ProtocolTCP,
														Name:          commonconsts.DynamoContainerPortName,
														ContainerPort: int32(commonconsts.DynamoServicePort),
													},
												},
												VolumeMounts: []corev1.VolumeMount{
													{
														Name:      commonconsts.KubeValueNameSharedMemory,
														MountPath: commonconsts.DefaultSharedMemoryMountPath,
													},
												},
											},
										},
									},
								},
							},
							{
								Name: "planner",
								Labels: map[string]string{
									commonconsts.KubeLabelMetricsEnabled:            commonconsts.KubeLabelValueTrue,
									commonconsts.KubeLabelDynamoSelector:            "test-dynamo-graph-deployment-planner",
									commonconsts.KubeLabelDynamoComponent:           "Planner",
									commonconsts.KubeLabelDynamoGraphDeploymentName: "test-dynamo-graph-deployment",
									commonconsts.KubeLabelDynamoComponentType:       commonconsts.ComponentTypePlanner,
									commonconsts.KubeLabelDynamoNamespace:           "test-namespace-test-dynamo-graph-deployment",
								},
								Annotations: map[string]string{},
								Spec: grovev1alpha1.PodCliqueSpec{
									RoleName:     "planner",
									Replicas:     2,
									MinAvailable: new(int32(1)),
									PodSpec: corev1.PodSpec{
										TerminationGracePeriodSeconds: new(int64(60)),
										ServiceAccountName:            commonconsts.PlannerServiceAccountName,
										SecurityContext: &corev1.PodSecurityContext{
											FSGroup: ptr.To(int64(commonconsts.DefaultSecurityContextFSGroup)),
										},
										Volumes: []corev1.Volume{
											{
												Name: "dynamo-pvc",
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
										RestartPolicy: corev1.RestartPolicyAlways,
										Containers: []corev1.Container{
											{
												Name:  commonconsts.MainContainerName,
												Image: "planner-image",
												Command: []string{
													"/bin/sh",
													"-c",
													"echo $PLANNER_ENV_1",
												},
												Args: []string{
													"--planner-env-1",
													"1",
												},
												Ports: []corev1.ContainerPort{
													{Name: commonconsts.DynamoMetricsPortName, ContainerPort: int32(commonconsts.DynamoPlannerMetricsPort), Protocol: corev1.ProtocolTCP},
													{Name: commonconsts.DynamoSystemPortName, ContainerPort: int32(commonconsts.DynamoSystemPort), Protocol: corev1.ProtocolTCP},
												},
												EnvFrom: []corev1.EnvFromSource{
													{
														SecretRef: &corev1.SecretEnvSource{
															Name: "planner-secret",
														},
													},
												},
												LivenessProbe: &corev1.Probe{
													HTTPGet: &corev1.HTTPGetAction{
														Path: "/health",
														Port: intstr.FromInt(8080),
													},
												},
												ReadinessProbe: &corev1.Probe{
													HTTPGet: &corev1.HTTPGetAction{
														Path: "/ready",
														Port: intstr.FromInt(8080),
													},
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
												Env: []corev1.EnvVar{
													{
														Name:  "DYNAMO_POD_GANG_SET_REPLICAS",
														Value: "1",
													},
													{
														Name:  "PLANNER_ENV_1",
														Value: "2",
													},
													{
														Name:  "NATS_SERVER",
														Value: "nats-address",
													},
													{
														Name:  "ETCD_ENDPOINTS",
														Value: "etcd-address",
													},
													{
														Name:  commonconsts.DynamoNamespaceEnvVar,
														Value: "test-namespace-test-dynamo-graph-deployment",
													},
													{
														Name:  commonconsts.DynamoComponentEnvVar,
														Value: commonconsts.ComponentTypePlanner,
													},
													{
														Name:  commonconsts.DynamoDiscoveryBackendEnvVar,
														Value: "kubernetes",
													},
													{
														Name:  "DYN_PARENT_DGD_K8S_NAME",
														Value: "test-dynamo-graph-deployment",
													},
													{
														Name:  "DYN_PARENT_DGD_K8S_NAMESPACE",
														Value: "test-namespace",
													},
													{
														Name:  "DYN_SYSTEM_PORT",
														Value: fmt.Sprintf("%d", commonconsts.DynamoSystemPort),
													},
													{
														Name:  "PLANNER_PROMETHEUS_PORT",
														Value: fmt.Sprintf("%d", commonconsts.DynamoPlannerMetricsPort),
													},
													{
														Name: "POD_NAME",
														ValueFrom: &corev1.EnvVarSource{
															FieldRef: &corev1.ObjectFieldSelector{
																FieldPath: "metadata.name",
															},
														},
													},
													{
														Name: "POD_NAMESPACE",
														ValueFrom: &corev1.EnvVarSource{
															FieldRef: &corev1.ObjectFieldSelector{
																FieldPath: "metadata.namespace",
															},
														},
													},
													{
														Name: "POD_UID",
														ValueFrom: &corev1.EnvVarSource{
															FieldRef: &corev1.ObjectFieldSelector{
																FieldPath: "metadata.uid",
															},
														},
													},
												},
												Resources: corev1.ResourceRequirements{
													Requests: corev1.ResourceList{
														corev1.ResourceCPU:    resource.MustParse("2"),
														corev1.ResourceMemory: resource.MustParse("2Gi"),
													},
													Limits: corev1.ResourceList{
														corev1.ResourceCPU:                    resource.MustParse("2"),
														corev1.ResourceMemory:                 resource.MustParse("2Gi"),
														corev1.ResourceName("nvidia.com/gpu"): resource.MustParse("2"),
													},
												},
												VolumeMounts: []corev1.VolumeMount{
													{
														Name:      "dynamo-pvc",
														MountPath: "/planner",
													},
													{
														Name:      "shared-memory",
														MountPath: commonconsts.DefaultSharedMemoryMountPath,
													},
												},
											},
										},
									},
								},
							},
						},
					},
				},
			},
			wantErr: false,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			converted := betaDGD(t, tt.args.dynamoDeployment)
			got, err := GenerateGrovePodCliqueSet(tt.args.ctx, converted, nil, tt.args.controllerConfig, &controller_common.RuntimeConfig{}, nil, nil, nil, nil, false, nil)
			if (err != nil) != tt.wantErr {
				t.Errorf("GenerateGrovePodCliqueSet() error = %v, wantErr %v", err, tt.wantErr)
				return
			}
			sort.Slice(got.Spec.Template.Cliques, func(i, j int) bool {
				return got.Spec.Template.Cliques[i].Name < got.Spec.Template.Cliques[j].Name
			})
			sort.Slice(tt.want.Spec.Template.Cliques, func(i, j int) bool {
				return tt.want.Spec.Template.Cliques[i].Name < tt.want.Spec.Template.Cliques[j].Name
			})

			// Sort environment variables for all containers in all cliques
			for _, clique := range got.Spec.Template.Cliques {
				for i := range clique.Spec.PodSpec.Containers {
					clique.Spec.PodSpec.Containers[i].Env = sortEnvVars(clique.Spec.PodSpec.Containers[i].Env)
				}
			}
			for _, clique := range tt.want.Spec.Template.Cliques {
				for i := range clique.Spec.PodSpec.Containers {
					clique.Spec.PodSpec.Containers[i].Env = sortEnvVars(clique.Spec.PodSpec.Containers[i].Env)
				}
			}

			if diff := cmp.Diff(got, tt.want); diff != "" {
				t.Errorf("GenerateGrovePodCliqueSet() mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func sortEnvVars(envs []corev1.EnvVar) []corev1.EnvVar {
	sorted := make([]corev1.EnvVar, len(envs))
	copy(sorted, envs)
	sort.Slice(sorted, func(i, j int) bool {
		return sorted[i].Name < sorted[j].Name
	})
	return sorted
}

func oneGPUDRAObjects() (*resourcev1.ResourceClaimTemplate, *resourcev1.DeviceClass) {
	return &resourcev1.ResourceClaimTemplate{
		Name: "one-gpu", Namespace: "default",
		Spec: resourcev1.ResourceClaimTemplateSpec{
			Spec: resourcev1.ResourceClaimSpec{
				Devices: resourcev1.DeviceClaim{
					Requests: []resourcev1.DeviceRequest{{
						Name: "gpu",
						Exactly: &resourcev1.ExactDeviceRequest{
							DeviceClassName: "gpu.nvidia.com",
							AllocationMode:  resourcev1.DeviceAllocationModeExactCount,
							Count:           1,
						},
					}},
				},
			},
		},
	}, &resourcev1.DeviceClass{Name: "gpu.nvidia.com"}
}

func TestGenerateGrovePodCliqueSet_PreservesPVCWithExtraVolumes(t *testing.T) {
	t.Log("Build the NVBug 6418068 reproducer: a service PVC mount alongside an extra ConfigMap volume")
	dgd := &v1alpha1.DynamoGraphDeployment{
		Name: "volume-regression", Namespace: "default",
		Spec: v1alpha1.DynamoGraphDeploymentSpec{
			BackendFramework: string(BackendFrameworkVLLM),
			PVCs:             []v1alpha1.PVC{{Name: new("shared-model-cache"), Create: new(false)}},
			Services: map[string]*v1alpha1.DynamoComponentDeploymentSharedSpec{
				"Frontend": {
					ComponentType: commonconsts.ComponentTypeFrontend,
					Replicas:      new(int32(1)),
					VolumeMounts:  []v1alpha1.VolumeMount{{Name: "shared-model-cache", MountPoint: "/opt/models"}},
					ExtraPodSpec: &v1alpha1.ExtraPodSpec{
						PodSpec: &corev1.PodSpec{
							Volumes: []corev1.Volume{{
								Name:      "probe-cfg",
								ConfigMap: &corev1.ConfigMapVolumeSource{Name: "probe-cfg"},
							}},
							InitContainers: []corev1.Container{{
								Name: "fix-perm", Image: "busybox:1.36", Command: []string{"sh", "-c", "true"},
								VolumeMounts: []corev1.VolumeMount{{Name: "shared-model-cache", MountPath: "/opt/models"}},
							}},
						},
						MainContainer: &corev1.Container{
							Image: "busybox:1.36", Command: []string{"sleep", "600"},
							VolumeMounts: []corev1.VolumeMount{{Name: "probe-cfg", MountPath: "/probe"}},
						},
					},
				},
			},
		},
	}

	t.Log("Convert the deployment and assemble the final Grove clique pod spec")
	converted := &v1beta1.DynamoGraphDeployment{}
	require.NoError(t, dgd.ConvertTo(converted))
	got, err := GenerateGrovePodCliqueSet(t.Context(), converted, nil, &configv1alpha1.OperatorConfiguration{}, &controller_common.RuntimeConfig{}, nil, nil, nil, nil, false, nil)
	require.NoError(t, err)
	require.Len(t, got.Spec.Template.Cliques, 1)
	podSpec := got.Spec.Template.Cliques[0].Spec.PodSpec

	t.Log("Verify all three volumes survive exactly once with their sources intact")
	volumes := make(map[string]corev1.Volume)
	for _, volume := range podSpec.Volumes {
		require.NotContains(t, volumes, volume.Name, "duplicate volume")
		volumes[volume.Name] = volume
	}
	require.Len(t, volumes, 3)
	assert.Equal(t, &corev1.PersistentVolumeClaimVolumeSource{ClaimName: "shared-model-cache"}, volumes["shared-model-cache"].PersistentVolumeClaim)
	assert.Equal(t, &corev1.ConfigMapVolumeSource{Name: "probe-cfg"}, volumes["probe-cfg"].ConfigMap)
	require.NotNil(t, volumes["shared-memory"].EmptyDir)
	assert.Equal(t, corev1.StorageMediumMemory, volumes["shared-memory"].EmptyDir.Medium)

	t.Log("Verify the service, extra, and init mounts survive and resolve to declared volumes")
	require.Len(t, podSpec.Containers, 1)
	require.Len(t, podSpec.InitContainers, 1)
	assert.Contains(t, podSpec.Containers[0].VolumeMounts, corev1.VolumeMount{Name: "shared-model-cache", MountPath: "/opt/models"})
	assert.Contains(t, podSpec.Containers[0].VolumeMounts, corev1.VolumeMount{Name: "probe-cfg", MountPath: "/probe"})
	assert.Equal(t, []corev1.VolumeMount{{Name: "shared-model-cache", MountPath: "/opt/models"}}, podSpec.InitContainers[0].VolumeMounts)
	for _, container := range append(podSpec.Containers, podSpec.InitContainers...) {
		// Kubernetes requires every mount to reference a pod-level volume.
		for _, mount := range container.VolumeMounts {
			assert.Contains(t, volumes, mount.Name, "container %s has an unresolved mount", container.Name)
		}
	}
}

func TestGenerateGrovePodCliqueSet_DoesNotResolveUnusedContainerGPUCount(t *testing.T) {
	tests := []struct {
		name             string
		backendFramework BackendFramework
		numberOfNodes    int32
		module           string
	}{
		{name: "multinode SGLang", backendFramework: BackendFrameworkSGLang, numberOfNodes: 2, module: "dynamo.sglang"},
		{name: "single-node vLLM", backendFramework: BackendFrameworkVLLM, numberOfNodes: 1, module: "dynamo.vllm"},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			dgd := &v1beta1.DynamoGraphDeployment{
				Name: "dra-test", Namespace: "default",
				Spec: v1beta1.DynamoGraphDeploymentSpec{
					BackendFramework: string(tt.backendFramework),
					Components: []v1beta1.DynamoComponentDeploymentSharedSpec{{
						ComponentName: "worker",
						ComponentType: v1beta1.ComponentTypeWorker,
						Multinode:     &v1beta1.MultinodeSpec{NodeCount: tt.numberOfNodes},
						PodTemplate: &corev1.PodTemplateSpec{Spec: corev1.PodSpec{
							ResourceClaims: []corev1.PodResourceClaim{{
								Name:                      "network",
								ResourceClaimTemplateName: new("missing-network-template"),
							}},
							Containers: []corev1.Container{{
								Name:    commonconsts.MainContainerName,
								Image:   "backend-test",
								Command: []string{"python3"},
								Args:    []string{"-m", tt.module},
								Resources: corev1.ResourceRequirements{
									Claims: []corev1.ResourceClaim{{Name: "network"}},
								},
							}},
						}},
					}},
				},
			}

			got, err := GenerateGrovePodCliqueSet(
				t.Context(),
				dgd, nil,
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
			require.NotNil(t, got)
		})
	}
}

func TestGenerateGrovePodCliqueSet_VLLMMultinodeDRA(t *testing.T) {
	t.Log("Create a one-GPU ResourceClaimTemplate")
	scheme := runtime.NewScheme()
	require.NoError(t, resourcev1.AddToScheme(scheme))
	claimTemplate, deviceClass := oneGPUDRAObjects()
	kubeClient := fake.NewClientBuilder().WithScheme(scheme).WithObjects(claimTemplate, deviceClass).Build()

	t.Log("Render a two-node TP=2 vLLM component using only the DRA claim")
	dgd := &v1beta1.DynamoGraphDeployment{
		Name:      "dra-test",
		Namespace: "default",
		Annotations: map[string]string{
			commonconsts.KubeAnnotationVLLMDistributedExecutorBackend: "mp",
		},
		Spec: v1beta1.DynamoGraphDeploymentSpec{
			BackendFramework: string(BackendFrameworkVLLM),
			Components: []v1beta1.DynamoComponentDeploymentSharedSpec{{
				ComponentName: "agg",
				ComponentType: v1beta1.ComponentTypeWorker,
				Multinode:     &v1beta1.MultinodeSpec{NodeCount: 2},
				PodTemplate: &corev1.PodTemplateSpec{
					Spec: corev1.PodSpec{
						ResourceClaims: []corev1.PodResourceClaim{{
							Name:                      "gpu",
							ResourceClaimTemplateName: new("one-gpu"),
						}},
						Containers: []corev1.Container{{
							Name:    commonconsts.MainContainerName,
							Image:   "vllm-test",
							Command: []string{"python3"},
							Args:    []string{"-m", "dynamo.vllm", tensorParallelSizeFlag, "2"},
							Resources: corev1.ResourceRequirements{
								Claims: []corev1.ResourceClaim{{Name: "gpu"}},
							},
						}},
					},
				},
			}},
		},
	}
	got, err := GenerateGrovePodCliqueSet(
		context.Background(),
		dgd, nil,
		&configv1alpha1.OperatorConfiguration{},
		&controller_common.RuntimeConfig{},
		kubeClient,
		nil,
		nil,
		nil,
		false,
		nil,
	)
	require.NoError(t, err)

	t.Log("Verify the leader and worker receive role-specific MP launch flags")
	cliques := make(map[string]*grovev1alpha1.PodCliqueTemplateSpec, len(got.Spec.Template.Cliques))
	for _, clique := range got.Spec.Template.Cliques {
		cliques[clique.Name] = clique
	}
	require.Contains(t, cliques, "agg-ldr")
	require.Contains(t, cliques, "agg-wkr")
	leader := cliques["agg-ldr"].Spec.PodSpec.Containers[0]
	worker := cliques["agg-wkr"].Spec.PodSpec.Containers[0]
	assert.Contains(t, leader.Args, distributedExecutorFlag)
	assert.Contains(t, leader.Args, "--nnodes")
	assert.Contains(t, leader.Args, "--node-rank")
	assert.Contains(t, leader.Args, "0")
	require.Len(t, worker.Args, 1)
	assert.Contains(t, worker.Args[0], "--node-rank $((GROVE_PCLQ_POD_INDEX + 1))")
	assert.Contains(t, worker.Args[0], "--headless")

	t.Log("Verify rendering preserves DRA without adding a scalar GPU allocation")
	for _, container := range []corev1.Container{leader, worker} {
		assert.Equal(t, []corev1.ResourceClaim{{Name: "gpu"}}, container.Resources.Claims)
		assert.NotContains(t, container.Resources.Limits, corev1.ResourceName(commonconsts.KubeResourceGPUNvidia))
		assert.NotContains(t, container.Resources.Requests, corev1.ResourceName(commonconsts.KubeResourceGPUNvidia))
	}
}

func TestPrepareDGDComponentMainContainers_MatchesRendering(t *testing.T) {
	tests := []struct {
		name            string
		deploymentType  commonconsts.MultinodeDeploymentType
		annotations     map[string]string
		specAnnotations map[string]string
		nodeCount       int32
		args            []string
		interPodGMS     bool
		mixedBackends   bool
		orderedEnv      bool
		wantShell       map[Role]bool
	}{
		{
			name:           "Grove multinode TP over DRA GPUs uses the Ray shell launch",
			deploymentType: commonconsts.MultinodeDeploymentTypeGrove,
			annotations:    map[string]string{commonconsts.KubeAnnotationVLLMDistributedExecutorBackend: "ray"},
			nodeCount:      2,
			args:           []string{"-m", "dynamo.vllm", tensorParallelSizeFlag, "2"},
			wantShell:      map[Role]bool{RoleLeader: true, RoleWorker: true},
		},
		{
			name:           "LWS multinode TP over DRA GPUs uses the Ray shell launch",
			deploymentType: commonconsts.MultinodeDeploymentTypeLWS,
			annotations:    map[string]string{commonconsts.KubeAnnotationVLLMDistributedExecutorBackend: "ray"},
			nodeCount:      2,
			args:           []string{"-m", "dynamo.vllm", tensorParallelSizeFlag, "2"},
			wantShell:      map[Role]bool{RoleLeader: true, RoleWorker: true},
		},
		{
			name:            "Grove metadata annotations take precedence over spec annotations",
			deploymentType:  commonconsts.MultinodeDeploymentTypeGrove,
			annotations:     map[string]string{commonconsts.KubeAnnotationVLLMDistributedExecutorBackend: "ray"},
			specAnnotations: map[string]string{commonconsts.KubeAnnotationVLLMDistributedExecutorBackend: "mp"},
			nodeCount:       2,
			args:            []string{"-m", "dynamo.vllm", tensorParallelSizeFlag, "2"},
			wantShell:       map[Role]bool{RoleLeader: true, RoleWorker: true},
		},
		{
			name:            "LWS spec annotations take precedence over metadata annotations",
			deploymentType:  commonconsts.MultinodeDeploymentTypeLWS,
			annotations:     map[string]string{commonconsts.KubeAnnotationVLLMDistributedExecutorBackend: "ray"},
			specAnnotations: map[string]string{commonconsts.KubeAnnotationVLLMDistributedExecutorBackend: "mp"},
			nodeCount:       2,
			args:            []string{"-m", "dynamo.vllm", tensorParallelSizeFlag, "2"},
			wantShell:       map[Role]bool{RoleLeader: false, RoleWorker: false},
		},
		{
			name:           "Grove single-node elastic EP with Ray uses the shell launch",
			deploymentType: commonconsts.MultinodeDeploymentTypeGrove,
			nodeCount:      1,
			args:           []string{"-m", "dynamo.vllm", enableElasticEPFlag, dataParallelBackendFlag, dataParallelBackendRay},
			wantShell:      map[Role]bool{RoleMain: true},
		},
		{
			name:           "LWS single-node elastic EP with Ray uses the shell launch",
			deploymentType: commonconsts.MultinodeDeploymentTypeLWS,
			nodeCount:      1,
			args:           []string{"-m", "dynamo.vllm", enableElasticEPFlag, dataParallelBackendFlag, dataParallelBackendRay},
			wantShell:      map[Role]bool{RoleMain: true},
		},
		{
			name:           "Grove multinode inter-pod GMS uses the rank-aware launch",
			deploymentType: commonconsts.MultinodeDeploymentTypeGrove,
			annotations:    map[string]string{commonconsts.KubeAnnotationVLLMDistributedExecutorBackend: "mp"},
			nodeCount:      2,
			args:           []string{"-m", "dynamo.vllm", tensorParallelSizeFlag, "2"},
			interPodGMS:    true,
			wantShell:      map[Role]bool{RoleLeader: false, RoleWorker: false},
		},
		{
			name:           "LWS custom worker takes the graph-wide vLLM backend of its DCD",
			deploymentType: commonconsts.MultinodeDeploymentTypeLWS,
			nodeCount:      1,
			args:           []string{"-m", "my_worker", enableElasticEPFlag, dataParallelBackendFlag, dataParallelBackendRay},
			mixedBackends:  true,
			wantShell:      map[Role]bool{RoleMain: true},
		},
		{
			name:           "Grove new-origin custom worker inherits the graph-wide vLLM Ray launch",
			deploymentType: commonconsts.MultinodeDeploymentTypeGrove,
			annotations:    map[string]string{commonconsts.KubeAnnotationDynamoOperatorOriginVersion: "1.8.0"},
			nodeCount:      1,
			args:           []string{"-m", "my_worker", enableElasticEPFlag, dataParallelBackendFlag, dataParallelBackendRay},
			mixedBackends:  true,
			wantShell:      map[Role]bool{RoleMain: true},
		},
		{
			name:           "Grove legacy custom worker keeps its direct launch",
			deploymentType: commonconsts.MultinodeDeploymentTypeGrove,
			annotations:    map[string]string{commonconsts.KubeAnnotationDynamoOperatorOriginVersion: "1.7.0"},
			nodeCount:      1,
			args:           []string{"-m", "my_worker", enableElasticEPFlag, dataParallelBackendFlag, dataParallelBackendRay},
			mixedBackends:  true,
			wantShell:      map[Role]bool{RoleMain: false},
		},
		{
			name:           "Grove preserves ordered graph and container environment",
			deploymentType: commonconsts.MultinodeDeploymentTypeGrove,
			nodeCount:      1,
			args:           []string{"-m", "dynamo.vllm"},
			orderedEnv:     true,
			wantShell:      map[Role]bool{RoleMain: false},
		},
		{
			name:           "LWS preserves ordered graph and container environment",
			deploymentType: commonconsts.MultinodeDeploymentTypeLWS,
			nodeCount:      1,
			args:           []string{"-m", "dynamo.vllm"},
			orderedEnv:     true,
			wantShell:      map[Role]bool{RoleMain: false},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Log("Create a one-GPU ResourceClaimTemplate that the main container claims")
			scheme := runtime.NewScheme()
			require.NoError(t, resourcev1.AddToScheme(scheme))
			claimTemplate, deviceClass := oneGPUDRAObjects()
			kubeClient := fake.NewClientBuilder().WithScheme(scheme).WithObjects(claimTemplate, deviceClass).Build()
			dgd := &v1beta1.DynamoGraphDeployment{
				Name:        "launch-parity",
				Namespace:   "default",
				Annotations: tt.annotations,
				Spec: v1beta1.DynamoGraphDeploymentSpec{
					BackendFramework: string(BackendFrameworkVLLM),
					Annotations:      tt.specAnnotations,
					Components: []v1beta1.DynamoComponentDeploymentSharedSpec{{
						ComponentName: "agg",
						ComponentType: v1beta1.ComponentTypeWorker,
						PodTemplate: &corev1.PodTemplateSpec{
							Spec: corev1.PodSpec{
								ResourceClaims: []corev1.PodResourceClaim{{Name: "gpu", ResourceClaimTemplateName: new("one-gpu")}},
								Containers: []corev1.Container{{
									Name:      commonconsts.MainContainerName,
									Image:     "vllm-test",
									Command:   []string{"python3"},
									Args:      tt.args,
									Resources: corev1.ResourceRequirements{Claims: []corev1.ResourceClaim{{Name: "gpu"}}},
								}},
							},
						},
					}},
				},
			}
			if tt.orderedEnv {
				dgd.Annotations = map[string]string{commonconsts.KubeAnnotationDynamoOperatorOriginVersion: "1.8.0"}
				dgd.Spec.Env = []corev1.EnvVar{{Name: "MODEL_ROOT", Value: "/models"}}
				dgd.Spec.Components[0].PodTemplate.Spec.Containers[0].Env = []corev1.EnvVar{{Name: "MODEL_PATH", Value: "$(MODEL_ROOT)/model"}}
			}
			if tt.nodeCount > 1 {
				dgd.Spec.Components[0].Multinode = &v1beta1.MultinodeSpec{NodeCount: tt.nodeCount}
			}
			if tt.interPodGMS {
				dgd.Spec.Components[0].Experimental = &v1beta1.ExperimentalSpec{
					GPUMemoryService: &v1beta1.GPUMemoryServiceSpec{Mode: v1beta1.GMSModeInterPod},
				}
			}
			if tt.mixedBackends {
				dgd.Spec.BackendFramework = ""
				vllmWorker := dgd.Spec.Components[0].DeepCopy()
				vllmWorker.ComponentName = "vllm"
				vllmWorker.PodTemplate.Spec.Containers[0].Args = []string{"-m", "dynamo.vllm"}
				dgd.Spec.Components = append(dgd.Spec.Components, *vllmWorker)
			}
			operatorConfig := &configv1alpha1.OperatorConfiguration{}
			component := &dgd.Spec.Components[0]
			roles := expandRolesForComponent(component.ComponentName, component.Replicas, component.GetNumberOfNodes(), component)

			t.Log("Render every role's complete Pod as the workload provider does")
			rendered := make(map[Role]corev1.Container, len(roles))
			if tt.deploymentType == commonconsts.MultinodeDeploymentTypeGrove {
				pcs, err := GenerateGrovePodCliqueSet(context.Background(), dgd, nil, operatorConfig, &controller_common.RuntimeConfig{}, kubeClient, nil, nil, nil, false, nil)
				require.NoError(t, err)
				for _, role := range roles {
					for _, clique := range pcs.Spec.Template.Cliques {
						if clique.Name == strings.ToLower(role.Name) {
							rendered[role.Role] = clique.Spec.PodSpec.Containers[0]
						}
					}
				}
			} else {
				children, err := GenerateDynamoComponentsDeployments(dgd, nil, nil, RollingUpdateContext{})
				require.NoError(t, err)
				require.Len(t, children, len(dgd.Spec.Components))
				for _, dcd := range children {
					if dcd.Spec.ComponentName != component.ComponentName {
						continue
					}
					backendFramework, err := GetBackendFrameworkFromDynamoComponent(dcd)
					require.NoError(t, err)
					containerGPUs := sync.OnceValues(func() (int64, error) {
						return ResolveContainerGPUs(context.Background(), kubeClient, dgd.Namespace, &dcd.Spec.DynamoComponentDeploymentSharedSpec)
					})
					for _, role := range roles {
						podSpec, err := GenerateBasePodSpec(&dcd.Spec.DynamoComponentDeploymentSharedSpec, backendFramework, nil, dgd.Name, dgd.Namespace, role.Role, tt.nodeCount, operatorConfig, tt.deploymentType, component.ComponentName, nil, containerGPUs, GenerateBasePodSpecOptions{GeneralEnvironment: dcd.Spec.Env})
						require.NoError(t, err)
						rendered[role.Role] = podSpec.Containers[0]
					}
				}
			}

			t.Log("Prepare only the main containers through the shared launch preparation")
			prepared, err := PrepareDGDComponentMainContainers(context.Background(), kubeClient, dgd, component, operatorConfig, tt.deploymentType)
			require.NoError(t, err)

			t.Log("Verify each engine role's prepared launch equals the rendered Pod launch")
			var engineRoles []ServiceRole
			for _, role := range roles {
				if role.Role != RoleGMS && !slices.ContainsFunc(engineRoles, func(r ServiceRole) bool { return r.Role == role.Role }) {
					engineRoles = append(engineRoles, role)
				}
			}
			require.Len(t, prepared, len(engineRoles))
			for i, role := range engineRoles {
				want, ok := rendered[role.Role]
				require.True(t, ok, "role %s was not rendered", role.Role)
				got := prepared[i]
				assert.Equal(t, role.Role, got.Role)
				assert.Equal(t, want.Command, got.Container.Command, "role %s command", role.Role)
				assert.Equal(t, want.Args, got.Container.Args, "role %s args", role.Role)
				if tt.orderedEnv {
					assert.Equal(t, want.Env, got.Container.Env, "role %s environment", role.Role)
					assert.Contains(t, got.Container.Env, corev1.EnvVar{Name: "MODEL_PATH", Value: "$(MODEL_ROOT)/model"})
				}
				shell := len(got.Container.Command) == 2 && slices.Contains([]string{"sh", "/bin/sh"}, got.Container.Command[0]) && got.Container.Command[1] == "-c"
				assert.Equal(t, tt.wantShell[role.Role], shell, "role %s shell launch: %q", role.Role, got.Container.Command)
			}
		})
	}
}

func TestGenerateGrovePodCliqueSet_UsesCompleteRolePodTemplates(t *testing.T) {
	t.Log("Author distinct complete leader and worker templates with manual launch flags")
	dgd := &v1beta1.DynamoGraphDeployment{
		Name:      "role-templates",
		Namespace: "default",
		Annotations: map[string]string{
			commonconsts.KubeAnnotationDynamoOperatorOriginVersion: "1.5.0",
		},
		Spec: v1beta1.DynamoGraphDeploymentSpec{
			BackendFramework: string(BackendFrameworkSGLang),
			Components: []v1beta1.DynamoComponentDeploymentSharedSpec{{
				ComponentName: "decode",
				ComponentType: v1beta1.ComponentTypeDecode,
				Multinode:     &v1beta1.MultinodeSpec{NodeCount: 2},
				Roles: []v1beta1.ComponentRoleSpec{
					{
						Name: v1beta1.ComponentRoleLeader,
						PodTemplate: &corev1.PodTemplateSpec{
							Labels: map[string]string{"template-source": "leader"},
							Spec: corev1.PodSpec{
								NodeSelector:   map[string]string{"node-role": "leader"},
								ResourceClaims: []corev1.PodResourceClaim{{Name: "devices", ResourceClaimTemplateName: new("leader-devices")}},
								Containers: []corev1.Container{{
									Name:    commonconsts.MainContainerName,
									Image:   "sglang-leader:1.5.0",
									Command: []string{"python3"},
									Args: []string{
										"-m", "dynamo.sglang",
										"--nnodes", "2",
										"--node-rank", "$(DYNAMO_RANK)",
										"--dist-init-addr", "$(DYNAMO_LEADER_ADDRESS):29500",
										"--user-owned-launch", "leader",
									},
									Resources: corev1.ResourceRequirements{Claims: []corev1.ResourceClaim{{Name: "devices"}}},
								}},
							},
						},
					},
					{
						Name: v1beta1.ComponentRoleWorker,
						PodTemplate: &corev1.PodTemplateSpec{
							Labels: map[string]string{"template-source": "worker"},
							Spec: corev1.PodSpec{
								NodeSelector:   map[string]string{"node-role": "worker"},
								ResourceClaims: []corev1.PodResourceClaim{{Name: "devices", ResourceClaimTemplateName: new("worker-devices")}},
								Containers: []corev1.Container{{
									Name:    commonconsts.MainContainerName,
									Image:   "sglang-worker:1.5.0",
									Command: []string{"python3"},
									Args: []string{
										"-m", "dynamo.sglang",
										"--nnodes", "2",
										"--node-rank", "$(DYNAMO_RANK)",
										"--dist-init-addr", "$(DYNAMO_LEADER_ADDRESS):29500",
										"--user-owned-launch", "worker",
									},
									Resources: corev1.ResourceRequirements{Claims: []corev1.ResourceClaim{{Name: "devices"}}},
								}},
							},
						},
					},
				},
			}},
		},
	}

	got, err := GenerateGrovePodCliqueSet(
		t.Context(), dgd, nil, &configv1alpha1.OperatorConfiguration{}, &controller_common.RuntimeConfig{},
		nil, nil, nil, nil, false, nil,
	)
	require.NoError(t, err)

	t.Log("Verify each Grove clique comes from its role template without automatic launch flags")
	cliques := make(map[string]*grovev1alpha1.PodCliqueTemplateSpec, len(got.Spec.Template.Cliques))
	for _, clique := range got.Spec.Template.Cliques {
		cliques[clique.Name] = clique
	}
	for _, expectation := range []struct {
		name       string
		image      string
		nodeRole   string
		launchRole string
	}{
		{name: "decode-ldr", image: "sglang-leader:1.5.0", nodeRole: "leader", launchRole: "leader"},
		{name: "decode-wkr", image: "sglang-worker:1.5.0", nodeRole: "worker", launchRole: "worker"},
	} {
		clique := cliques[expectation.name]
		require.NotNil(t, clique)
		assert.Equal(t, expectation.nodeRole, clique.Labels["template-source"])
		assert.Equal(t, expectation.nodeRole, clique.Spec.PodSpec.NodeSelector["node-role"])
		assert.Equal(t, expectation.nodeRole+"-devices", *clique.Spec.PodSpec.ResourceClaims[0].ResourceClaimTemplateName)
		main := clique.Spec.PodSpec.Containers[0]
		assert.Equal(t, expectation.image, main.Image)
		assert.Equal(t, []string{
			"-m", "dynamo.sglang",
			"--nnodes", "2",
			"--node-rank", "$(DYNAMO_RANK)",
			"--dist-init-addr", "$(DYNAMO_LEADER_ADDRESS):29500",
			"--user-owned-launch", expectation.launchRole,
		}, main.Args)
		assert.NotContains(t, strings.Join(main.Args, " "), "GROVE_")
	}
	assert.Nil(t, cliques["decode-wkr"].Spec.PodSpec.Containers[0].LivenessProbe)

}

func TestGenerateGrovePodCliqueSet_TRTLLMMultinodeDRA(t *testing.T) {
	scheme := runtime.NewScheme()
	require.NoError(t, resourcev1.AddToScheme(scheme))
	claimTemplate, deviceClass := oneGPUDRAObjects()
	kubeClient := fake.NewClientBuilder().WithScheme(scheme).WithObjects(claimTemplate, deviceClass).Build()

	dgd := &v1beta1.DynamoGraphDeployment{
		Name: "dra-test", Namespace: "default",
		Spec: v1beta1.DynamoGraphDeploymentSpec{
			BackendFramework: string(BackendFrameworkTRTLLM),
			Components: []v1beta1.DynamoComponentDeploymentSharedSpec{{
				ComponentName: "agg",
				ComponentType: v1beta1.ComponentTypeWorker,
				Multinode:     &v1beta1.MultinodeSpec{NodeCount: 2},
				PodTemplate: &corev1.PodTemplateSpec{
					Spec: corev1.PodSpec{
						ResourceClaims: []corev1.PodResourceClaim{{
							Name:                      "gpu",
							ResourceClaimTemplateName: new("one-gpu"),
						}},
						Containers: []corev1.Container{{
							Name:    commonconsts.MainContainerName,
							Image:   "trtllm-test",
							Command: []string{"python3"},
							Args:    []string{"-m", "dynamo.trtllm"},
							Resources: corev1.ResourceRequirements{
								Claims: []corev1.ResourceClaim{{Name: "gpu"}},
							},
						}},
					},
				},
			}},
		},
	}

	got, err := GenerateGrovePodCliqueSet(
		t.Context(),
		dgd, nil,
		&configv1alpha1.OperatorConfiguration{},
		&controller_common.RuntimeConfig{},
		kubeClient,
		nil,
		nil,
		nil,
		false,
		nil,
	)
	require.NoError(t, err)

	cliques := make(map[string]*grovev1alpha1.PodCliqueTemplateSpec, len(got.Spec.Template.Cliques))
	for _, clique := range got.Spec.Template.Cliques {
		cliques[clique.Name] = clique
	}
	require.Contains(t, cliques, "agg-ldr")
	require.Contains(t, cliques, "agg-wkr")
	leader := cliques["agg-ldr"].Spec.PodSpec.Containers[0]
	worker := cliques["agg-wkr"].Spec.PodSpec.Containers[0]
	require.Len(t, leader.Args, 1)
	assert.Contains(t, leader.Args[0], "--oversubscribe -n 2 ")
	assert.Equal(t, []corev1.ResourceClaim{{Name: "gpu"}}, leader.Resources.Claims)
	assert.Equal(t, []corev1.ResourceClaim{{Name: "gpu"}}, worker.Resources.Claims)
}

func TestGeneratePodCliqueSet_DynamoNamespace(t *testing.T) {
	tests := []struct{ name, namespace, dgdName string }{
		{name: "short", namespace: "k8s-namespace", dgdName: "test-dynamo-graph"},
		{name: "63 byte boundary", namespace: strings.Repeat("n", 36), dgdName: "g" + strings.Repeat("a", 25)},
		{name: "64 byte regression", namespace: strings.Repeat("n", 36), dgdName: "g" + strings.Repeat("a", 26)},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Log("Render Grove cliques with both global and per-deployment runtime identities")
			dynamoDeployment := &v1alpha1.DynamoGraphDeployment{
				Name:      tt.dgdName,
				Namespace: tt.namespace,
				Spec: v1alpha1.DynamoGraphDeploymentSpec{
					BackendFramework: string(BackendFrameworkVLLM),
					Services: map[string]*v1alpha1.DynamoComponentDeploymentSharedSpec{
						"Frontend": {
							ComponentType:         commonconsts.ComponentTypeFrontend,
							GlobalDynamoNamespace: true,
							Replicas:              new(int32(1)),
						},
						"Planner": {
							ComponentType: commonconsts.ComponentTypePlanner,
							Replicas:      new(int32(1)),
						},
						"Worker": {
							ComponentType: commonconsts.ComponentTypeWorker,
							Replicas:      new(int32(1)),
							ExtraPodSpec: &v1alpha1.ExtraPodSpec{
								MainContainer: &corev1.Container{
									Image:   "vllm:1.6.0",
									Command: []string{"python3"},
									Args:    []string{"-m", "dynamo.vllm"},
									Resources: corev1.ResourceRequirements{Limits: corev1.ResourceList{
										corev1.ResourceName(commonconsts.KubeResourceGPUNvidia): resource.MustParse("1"),
									}},
								},
							},
						},
					},
				},
			}

			converted := betaDGD(t, dynamoDeployment)
			workerHash, err := ComputeDGDWorkersSpecHash(converted)
			require.NoError(t, err)
			require.NotEmpty(t, workerHash)
			got, err := GenerateGrovePodCliqueSet(context.Background(), converted, nil, &configv1alpha1.OperatorConfiguration{}, &controller_common.RuntimeConfig{}, nil, nil, nil, nil, true, nil)
			if !assert.NoError(t, err) {
				return
			}

			if !assert.Len(t, got.Spec.Template.Cliques, 3) {
				return
			}

			t.Log("Verify clique labels and runtime environment variables use the same valid identity")
			for _, clique := range got.Spec.Template.Cliques {
				assert.Empty(t, validation.IsValidLabelValue(clique.Labels[commonconsts.KubeLabelDynamoNamespace]))
				switch clique.Name {
				case "frontend":
					assert.Equal(t, commonconsts.GlobalDynamoNamespace, clique.Labels[commonconsts.KubeLabelDynamoNamespace])
					assertDYNNamespace(t, clique.Spec.PodSpec, commonconsts.GlobalDynamoNamespace)
				case "planner":
					expectedNamespace := v1beta1.ComputeDynamoNamespace(false, tt.namespace, tt.dgdName)
					assert.Equal(t, expectedNamespace, clique.Labels[commonconsts.KubeLabelDynamoNamespace])
					assertDYNNamespace(t, clique.Spec.PodSpec, expectedNamespace)
				case "worker":
					expectedNamespace := v1beta1.ComputeDynamoNamespace(false, tt.namespace, tt.dgdName)
					assert.Equal(t, expectedNamespace, clique.Labels[commonconsts.KubeLabelDynamoNamespace])
					assertDYNNamespace(t, clique.Spec.PodSpec, expectedNamespace)
					assert.Equal(t, workerHash, clique.Labels[commonconsts.KubeLabelDynamoWorkerHash])

					t.Log("Verify the worker suffix remains separate from the bounded base identity")
					require.Len(t, clique.Spec.PodSpec.Containers, 1)
					env := make(map[string]string)
					for _, variable := range clique.Spec.PodSpec.Containers[0].Env {
						env[variable.Name] = variable.Value
					}
					assert.Equal(t, workerHash, env[commonconsts.DynamoNamespaceWorkerSuffixEnvVar])
					assert.NotEqual(t, expectedNamespace+"-"+workerHash, clique.Labels[commonconsts.KubeLabelDynamoNamespace])
				default:
					t.Errorf("GenerateGrovePodCliqueSet() clique = %v, want %v", clique.Name, "frontend, planner or worker")
				}
			}

		})
	}
}

func assertDYNNamespace(t *testing.T, podSpec corev1.PodSpec, expectedNamespace string) {
	if assert.Len(t, podSpec.Containers, 1) {
		foundDYNNamespace := false
		for _, env := range podSpec.Containers[0].Env {
			if env.Name == commonconsts.DynamoNamespaceEnvVar {
				assert.Equal(t, expectedNamespace, env.Value)
				foundDYNNamespace = true
				break
			}
		}
		assert.True(t, foundDYNNamespace, fmt.Sprintf("%s not found in container environment variables", commonconsts.DynamoNamespaceEnvVar))
	}
}

// Mock SecretsRetriever for testing
type mockSecretsRetriever struct{}

func (m *mockSecretsRetriever) RetrieveImagePullSecrets(ctx context.Context, deployment *v1alpha1.DynamoGraphDeployment) ([]corev1.LocalObjectReference, error) {
	return []corev1.LocalObjectReference{}, nil
}

func (m *mockSecretsRetriever) GetSecrets(namespace, registry string) ([]string, error) {
	return []string{}, nil
}

// Mock SecretsRetriever that returns secrets for testing docker secrets functionality
type mockSecretsRetrieverWithSecrets struct{}

func (m *mockSecretsRetrieverWithSecrets) RetrieveImagePullSecrets(ctx context.Context, deployment *v1alpha1.DynamoGraphDeployment) ([]corev1.LocalObjectReference, error) {
	return []corev1.LocalObjectReference{
		{Name: "test-docker-secret"},
	}, nil
}

func (m *mockSecretsRetrieverWithSecrets) GetSecrets(namespace, registry string) ([]string, error) {
	// Return some mock secrets when called
	return []string{"test-docker-secret"}, nil
}

func TestGeneratePodSpecForComponent_SGLang(t *testing.T) {
	secretsRetriever := &mockSecretsRetriever{}
	dynamoDeployment := &v1alpha1.DynamoGraphDeployment{
		Name:      "test-deployment",
		Namespace: "default",
	}
	controllerConfig := &configv1alpha1.OperatorConfiguration{}

	tests := []struct {
		name              string
		component         *v1alpha1.DynamoComponentDeploymentSharedSpec
		backendFramework  BackendFramework
		role              Role
		numberOfNodes     int32
		expectError       bool
		expectContains    []string
		expectNotContains []string
	}{
		{
			name: "SGLang single node worker",
			component: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: commonconsts.ComponentTypeWorker,
				ExtraPodSpec: &v1alpha1.ExtraPodSpec{
					MainContainer: &corev1.Container{
						Args: []string{"python3 -m dynamo.sglang"},
					},
				},
			},
			backendFramework:  BackendFrameworkSGLang,
			role:              RoleMain,
			numberOfNodes:     1,
			expectError:       false,
			expectContains:    []string{"python3", "-m", "dynamo.sglang"},
			expectNotContains: []string{"dist-init-addr", "nnodes", "tp-size"},
		},
		{
			name: "SGLang multinode leader",
			component: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: commonconsts.ComponentTypeWorker,
				ExtraPodSpec: &v1alpha1.ExtraPodSpec{
					MainContainer: &corev1.Container{
						Args: []string{"python3 -m dynamo.sglang"},
					},
				},
			},
			backendFramework: BackendFrameworkSGLang,
			role:             RoleLeader,
			numberOfNodes:    3,
			expectError:      false,
			expectContains:   []string{"python3", "-m", "dynamo.sglang", "dist-init-addr", "nnodes", "node-rank"},
		},
		{
			name: "SGLang multinode worker",
			component: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: commonconsts.ComponentTypeWorker,
				ExtraPodSpec: &v1alpha1.ExtraPodSpec{
					MainContainer: &corev1.Container{
						Args: []string{"python3 -m dynamo.sglang"},
					},
				},
			},
			backendFramework: BackendFrameworkSGLang,
			role:             RoleWorker,
			numberOfNodes:    3,
			expectError:      false,
			expectContains:   []string{"python3", "-m", "dynamo.sglang", "dist-init-addr", "nnodes", "node-rank"},
		},
		{
			name: "SGLang with user command override",
			component: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: commonconsts.ComponentTypeWorker,

				ExtraPodSpec: &v1alpha1.ExtraPodSpec{
					MainContainer: &corev1.Container{
						Command: []string{"custom", "command"},
					},
				},
			},
			backendFramework: BackendFrameworkSGLang,
			role:             RoleMain,
			numberOfNodes:    1,
			expectError:      false,
			expectContains:   []string{},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			podSpec, err := GeneratePodSpecForComponent(
				betaComponent(t, tt.component),
				tt.backendFramework,
				secretsRetriever,
				betaDGD(t, dynamoDeployment),
				tt.role,
				tt.numberOfNodes,
				controllerConfig,
				commonconsts.MultinodeDeploymentTypeGrove,
				"worker",
				nil,                        // Use default deployer
				staticContainerGPUCount(0), // SGLang does not use the resolved GPU count
			)

			if tt.expectError {
				if err == nil {
					t.Errorf("GeneratePodSpecForComponent() expected error, got nil")
				}
				return
			}

			if err != nil {
				t.Errorf("GeneratePodSpecForComponent() unexpected error: %v", err)
				return
			}

			// Check container exists
			if len(podSpec.Containers) == 0 {
				t.Errorf("GeneratePodSpecForComponent() no containers in podSpec")
				return
			}

			container := podSpec.Containers[0]

			// Check command and args contain expected strings
			allArgs := append(container.Command, container.Args...)
			allArgsStr := strings.Join(allArgs, " ")

			for _, expected := range tt.expectContains {
				if !strings.Contains(allArgsStr, expected) {
					t.Errorf("GeneratePodSpecForComponent() args = %v, should contain %s", allArgs, expected)
				}
			}

			for _, notExpected := range tt.expectNotContains {
				if strings.Contains(allArgsStr, notExpected) {
					t.Errorf("GeneratePodSpecForComponent() args = %v, should NOT contain %s", allArgs, notExpected)
				}
			}

			// Check that container name is set
			if container.Name != commonconsts.MainContainerName {
				t.Errorf("GeneratePodSpecForComponent() container name = %s, want main", container.Name)
			}
		})
	}
}

func TestGeneratePodSpecForComponent_VLLM(t *testing.T) {
	secretsRetriever := &mockSecretsRetriever{}
	dynamoDeployment := &v1alpha1.DynamoGraphDeployment{
		Name:      "test-deployment",
		Namespace: "default",
	}
	controllerConfig := &configv1alpha1.OperatorConfiguration{}

	tests := []struct {
		name              string
		component         *v1alpha1.DynamoComponentDeploymentSharedSpec
		backendFramework  BackendFramework
		role              Role
		numberOfNodes     int32
		expectError       bool
		expectContains    []string
		expectNotContains []string
	}{
		{
			name: "VLLM single node worker",
			component: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: commonconsts.ComponentTypeWorker,
				ExtraPodSpec: &v1alpha1.ExtraPodSpec{
					MainContainer: &corev1.Container{
						Args: []string{"python3", "-m", "dynamo.vllm"},
					},
				},
			},
			backendFramework:  BackendFrameworkVLLM,
			role:              RoleMain,
			numberOfNodes:     1,
			expectError:       false,
			expectContains:    []string{"python3", "-m", "dynamo.vllm"},
			expectNotContains: []string{"ray start"},
		},
		{
			name: "VLLM multinode leader",
			component: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: commonconsts.ComponentTypeWorker,
				ExtraPodSpec: &v1alpha1.ExtraPodSpec{
					MainContainer: &corev1.Container{
						Args: []string{"python3", "-m", "dynamo.vllm", "--tensor-parallel-size", "4", "--pipeline-parallel-size", "1"},
					},
				},
				Resources: &v1alpha1.Resources{
					Limits: &v1alpha1.ResourceItem{
						GPU: "2",
					},
				},
			},
			backendFramework: BackendFrameworkVLLM,
			role:             RoleLeader,
			numberOfNodes:    3,
			expectError:      false,
			expectContains:   []string{"ray start --head --port=6379", "python3", "-m", "dynamo.vllm"},
		},
		{
			name: "VLLM multinode worker",
			component: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: commonconsts.ComponentTypeWorker,
				ExtraPodSpec: &v1alpha1.ExtraPodSpec{
					MainContainer: &corev1.Container{
						Args: []string{"python3", "-m", "dynamo.vllm", "--tensor-parallel-size", "4", "--pipeline-parallel-size", "1"},
					},
				},
				Resources: &v1alpha1.Resources{
					Limits: &v1alpha1.ResourceItem{
						GPU: "2",
					},
				},
			},
			backendFramework:  BackendFrameworkVLLM,
			role:              RoleWorker,
			numberOfNodes:     3,
			expectError:       false,
			expectContains:    []string{"ray start --address=$(GROVE_PCSG_NAME)-$(GROVE_PCSG_INDEX)-worker-ldr-0.$(GROVE_HEADLESS_SERVICE):6379 --block"},
			expectNotContains: []string{"python3 -m dynamo.vllm"},
		},
		{
			name: "VLLM worker single node",
			component: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: commonconsts.ComponentTypeWorker,
				ExtraPodSpec: &v1alpha1.ExtraPodSpec{
					MainContainer: &corev1.Container{
						Args: []string{"python3", "-m", "dynamo.vllm", "--disaggregation-mode", "prefill"},
					},
				},
			},
			backendFramework:  BackendFrameworkVLLM,
			role:              RoleMain,
			numberOfNodes:     1,
			expectError:       false,
			expectContains:    []string{"python3", "-m", "dynamo.vllm", "--disaggregation-mode", "prefill"},
			expectNotContains: []string{"ray start"},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			component := betaComponent(t, tt.component)
			podSpec, err := GeneratePodSpecForComponent(
				component,
				tt.backendFramework,
				secretsRetriever,
				betaDGD(t, dynamoDeployment),
				tt.role,
				tt.numberOfNodes,
				controllerConfig,
				commonconsts.MultinodeDeploymentTypeGrove,
				"worker",
				nil, // Use default deployer
				staticContainerGPUCount(resolveTestContainerGPUs(t, component)),
			)

			if tt.expectError {
				if err == nil {
					t.Errorf("GeneratePodSpecForComponent() expected error, got nil")
				}
				return
			}

			if err != nil {
				t.Errorf("GeneratePodSpecForComponent() unexpected error: %v", err)
				return
			}

			// Check container exists
			if len(podSpec.Containers) == 0 {
				t.Errorf("GeneratePodSpecForComponent() no containers in podSpec")
				return
			}

			container := podSpec.Containers[0]

			// Check command and args contain expected strings
			allArgs := append(container.Command, container.Args...)
			allArgsStr := strings.Join(allArgs, " ")

			for _, expected := range tt.expectContains {
				if !strings.Contains(allArgsStr, expected) {
					t.Errorf("GeneratePodSpecForComponent() args = %v, should contain %s", allArgs, expected)
				}
			}

			for _, notExpected := range tt.expectNotContains {
				if strings.Contains(allArgsStr, notExpected) {
					t.Errorf("GeneratePodSpecForComponent() args = %v, should NOT contain %s", allArgs, notExpected)
				}
			}
		})
	}
}

func TestGeneratePodSpecForComponent_UnsupportedBackend(t *testing.T) {
	secretsRetriever := &mockSecretsRetriever{}
	dynamoDeployment := &v1alpha1.DynamoGraphDeployment{
		Name:      "test-deployment",
		Namespace: "default",
	}
	controllerConfig := &configv1alpha1.OperatorConfiguration{}

	component := &v1alpha1.DynamoComponentDeploymentSharedSpec{
		ComponentType: commonconsts.ComponentTypeWorker,
	}

	tests := []struct {
		name             string
		backendFramework BackendFramework
		expectError      bool
		errorContains    string
	}{
		{
			name:             "TRTLLM backend implemented",
			backendFramework: BackendFrameworkTRTLLM,
			expectError:      false,
		},
		{
			name:             "unknown backend",
			backendFramework: BackendFramework("unknown"),
			expectError:      true,
			errorContains:    "unsupported backend framework",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := GeneratePodSpecForComponent(
				betaComponent(t, component),
				tt.backendFramework,
				secretsRetriever,
				betaDGD(t, dynamoDeployment),
				RoleMain,
				1,
				controllerConfig,
				commonconsts.MultinodeDeploymentTypeGrove,
				"worker",
				nil, // Use default deployer
				staticContainerGPUCount(0),
			)

			if tt.expectError {
				if err == nil {
					t.Errorf("GeneratePodSpecForComponent() expected error, got nil")
					return
				}
				if !strings.Contains(err.Error(), tt.errorContains) {
					t.Errorf("GeneratePodSpecForComponent() error = %v, should contain %s", err, tt.errorContains)
				}
			} else {
				if err != nil {
					t.Errorf("GeneratePodSpecForComponent() unexpected error: %v", err)
				}
			}
		})
	}
}

func TestExpandRolesForService(t *testing.T) {
	tests := []struct {
		name            string
		serviceName     string
		numberOfNodes   int32
		serviceReplicas *int32
		component       *v1alpha1.DynamoComponentDeploymentSharedSpec
		expected        []ServiceRole
	}{
		{
			name:            "single node",
			serviceName:     "test-service",
			numberOfNodes:   1,
			serviceReplicas: new(int32(2)),
			expected: []ServiceRole{
				{Name: "test-service", Role: RoleMain, Replicas: 2},
			},
		},
		{
			name:          "multinode 2 nodes",
			serviceName:   "test-service",
			numberOfNodes: 2,
			expected: []ServiceRole{
				{Name: "test-service-ldr", Role: RoleLeader, Replicas: 1},
				{Name: "test-service-wkr", Role: RoleWorker, Replicas: 1},
			},
		},
		{
			name:          "multinode 5 nodes",
			serviceName:   "test-service",
			numberOfNodes: 5,
			expected: []ServiceRole{
				{Name: "test-service-ldr", Role: RoleLeader, Replicas: 1},
				{Name: "test-service-wkr", Role: RoleWorker, Replicas: 4},
			},
		},
		{
			name:          "explicit multinode roles derive node count cardinality",
			serviceName:   "test-service",
			numberOfNodes: 5,
			component: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				Roles: []v1alpha1.ComponentRoleSpec{
					{Name: v1alpha1.ComponentRoleWorker},
					{Name: v1alpha1.ComponentRoleLeader},
				},
			},
			expected: []ServiceRole{
				{Name: "test-service-ldr", Role: RoleLeader, Replicas: 1},
				{Name: "test-service-wkr", Role: RoleWorker, Replicas: 4},
			},
		},
		{
			name:          "multinode node count remains authoritative over role replicas",
			serviceName:   "test-service",
			numberOfNodes: 5,
			component: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				Roles: []v1alpha1.ComponentRoleSpec{
					{Name: v1alpha1.ComponentRoleWorker, Replicas: new(int32(99))},
					{Name: v1alpha1.ComponentRoleLeader, Replicas: new(int32(2))},
				},
			},
			expected: []ServiceRole{
				{Name: "test-service-ldr", Role: RoleLeader, Replicas: 1},
				{Name: "test-service-wkr", Role: RoleWorker, Replicas: 4},
			},
		},
		{
			name:            "zero nodes should return main",
			serviceName:     "test-service",
			numberOfNodes:   0,
			serviceReplicas: new(int32(1)),
			expected: []ServiceRole{
				{Name: "test-service", Role: RoleMain, Replicas: 1},
			},
		},
		{
			name:          "nil replicas defaults to 1",
			serviceName:   "test-service",
			numberOfNodes: 1,
			expected: []ServiceRole{
				{Name: "test-service", Role: RoleMain, Replicas: 1},
			},
		},
		{
			name:            "zero replicas preserved",
			serviceName:     "test-service",
			numberOfNodes:   1,
			serviceReplicas: new(int32(0)),
			expected: []ServiceRole{
				{Name: "test-service", Role: RoleMain, Replicas: 0},
			},
		},
		{
			name:          "single-node GMS with 1 shadow",
			serviceName:   "svc",
			numberOfNodes: 1,
			component: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				GPUMemoryService: &v1alpha1.GPUMemoryServiceSpec{Enabled: true, Mode: v1alpha1.GMSModeInterPod},
				Failover:         &v1alpha1.FailoverSpec{Enabled: true, Mode: v1alpha1.GMSModeInterPod, NumShadows: 1},
			},
			expected: []ServiceRole{
				{Name: "svc-gms-0", Role: RoleGMS, Replicas: 1, Rank: 0},
				{Name: "svc", Role: RoleMain, Replicas: 2, Rank: 0},
			},
		},
		{
			name:          "single-node GMS with 3 shadows",
			serviceName:   "svc",
			numberOfNodes: 1,
			component: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				GPUMemoryService: &v1alpha1.GPUMemoryServiceSpec{Enabled: true, Mode: v1alpha1.GMSModeInterPod},
				Failover:         &v1alpha1.FailoverSpec{Enabled: true, Mode: v1alpha1.GMSModeInterPod, NumShadows: 3},
			},
			expected: []ServiceRole{
				{Name: "svc-gms-0", Role: RoleGMS, Replicas: 1, Rank: 0},
				{Name: "svc", Role: RoleMain, Replicas: 4, Rank: 0},
			},
		},
		{
			name:          "single-node standalone inter-pod GMS (no failover)",
			serviceName:   "svc",
			numberOfNodes: 1,
			component: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				GPUMemoryService: &v1alpha1.GPUMemoryServiceSpec{Enabled: true, Mode: v1alpha1.GMSModeInterPod},
			},
			expected: []ServiceRole{
				{Name: "svc-gms-0", Role: RoleGMS, Replicas: 1, Rank: 0},
				{Name: "svc", Role: RoleMain, Replicas: 1, Rank: 0},
			},
		},
		{
			name:          "multinode GMS 2 nodes 1 shadow",
			serviceName:   "svc",
			numberOfNodes: 2,
			component: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				GPUMemoryService: &v1alpha1.GPUMemoryServiceSpec{Enabled: true, Mode: v1alpha1.GMSModeInterPod},
				Failover:         &v1alpha1.FailoverSpec{Enabled: true, Mode: v1alpha1.GMSModeInterPod, NumShadows: 1},
			},
			expected: []ServiceRole{
				{Name: "svc-gms-0", Role: RoleGMS, Replicas: 1, Rank: 0},
				{Name: "svc-ldr", Role: RoleLeader, Replicas: 2, Rank: 0},
				{Name: "svc-gms-1", Role: RoleGMS, Replicas: 1, Rank: 1},
				{Name: "svc-wkr-1", Role: RoleWorker, Replicas: 2, Rank: 1},
			},
		},
		{
			name:          "multinode GMS 3 nodes 2 shadows",
			serviceName:   "svc",
			numberOfNodes: 3,
			component: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				GPUMemoryService: &v1alpha1.GPUMemoryServiceSpec{Enabled: true, Mode: v1alpha1.GMSModeInterPod},
				Failover:         &v1alpha1.FailoverSpec{Enabled: true, Mode: v1alpha1.GMSModeInterPod, NumShadows: 2},
			},
			expected: []ServiceRole{
				{Name: "svc-gms-0", Role: RoleGMS, Replicas: 1, Rank: 0},
				{Name: "svc-ldr", Role: RoleLeader, Replicas: 3, Rank: 0},
				{Name: "svc-gms-1", Role: RoleGMS, Replicas: 1, Rank: 1},
				{Name: "svc-wkr-1", Role: RoleWorker, Replicas: 3, Rank: 1},
				{Name: "svc-gms-2", Role: RoleGMS, Replicas: 1, Rank: 2},
				{Name: "svc-wkr-2", Role: RoleWorker, Replicas: 3, Rank: 2},
			},
		},
		{
			name:          "multinode standalone inter-pod GMS (no failover)",
			serviceName:   "svc",
			numberOfNodes: 2,
			component: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				GPUMemoryService: &v1alpha1.GPUMemoryServiceSpec{Enabled: true, Mode: v1alpha1.GMSModeInterPod},
			},
			expected: []ServiceRole{
				{Name: "svc-gms-0", Role: RoleGMS, Replicas: 1, Rank: 0},
				{Name: "svc-ldr", Role: RoleLeader, Replicas: 1, Rank: 0},
				{Name: "svc-gms-1", Role: RoleGMS, Replicas: 1, Rank: 1},
				{Name: "svc-wkr-1", Role: RoleWorker, Replicas: 1, Rank: 1},
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			component := tt.component
			if component == nil {
				component = &v1alpha1.DynamoComponentDeploymentSharedSpec{}
			}
			result := expandRolesForComponent(tt.serviceName, tt.serviceReplicas, tt.numberOfNodes, betaComponent(t, component))
			if !reflect.DeepEqual(result, tt.expected) {
				t.Errorf("expandRolesForComponent() = %v, want %v", result, tt.expected)
			}
		})
	}
}

// forceScalingGroup is v1beta1-only, so it gets its own case instead of a
// row in the alpha-shaped table above: the engine PCLQ holds one pod
// regardless of the component replica count (the PCSG carries the scale).
func TestExpandRolesForComponent_SingleNodeForceScalingGroup(t *testing.T) {
	component := &v1beta1.DynamoComponentDeploymentSharedSpec{
		Replicas: new(int32(4)),
		Experimental: &v1beta1.ExperimentalSpec{
			Grove: &v1beta1.GroveSpec{ForceScalingGroup: new(true)},
		},
	}
	got := expandRolesForComponent("svc", component.Replicas, 1, component)
	want := []ServiceRole{{Name: "svc", Role: RoleMain, Replicas: 1}}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("expandRolesForComponent() = %v, want %v", got, want)
	}
}

func TestRoleEnum(t *testing.T) {
	// Test that role constants are defined correctly
	if RoleLeader != "leader" {
		t.Errorf("RoleLeader = %v, want \"leader\"", RoleLeader)
	}
	if RoleWorker != "worker" {
		t.Errorf("RoleWorker = %v, want \"worker\"", RoleWorker)
	}
	if RoleMain != "main" {
		t.Errorf("RoleMain = %v, want \"main\"", RoleMain)
	}

	// Test that roles can be compared
	roles := []Role{RoleLeader, RoleWorker, RoleMain}
	for _, role := range roles {
		switch role {
		case RoleLeader, RoleWorker, RoleMain:
			// Expected
		default:
			t.Errorf("Unexpected role value: %v", role)
		}
	}
}

func TestBackendFrameworkEnum(t *testing.T) {
	// Test that backend framework constants are defined correctly
	if BackendFrameworkSGLang != "sglang" {
		t.Errorf("BackendFrameworkSGLang = %v, want \"sglang\"", BackendFrameworkSGLang)
	}
	if BackendFrameworkVLLM != "vllm" {
		t.Errorf("BackendFrameworkVLLM = %v, want \"vllm\"", BackendFrameworkVLLM)
	}
	if BackendFrameworkTRTLLM != "trtllm" {
		t.Errorf("BackendFrameworkTRTLLM = %v, want \"trtllm\"", BackendFrameworkTRTLLM)
	}

	// Test that frameworks can be compared
	frameworks := []BackendFramework{BackendFrameworkSGLang, BackendFrameworkVLLM, BackendFrameworkTRTLLM}
	for _, framework := range frameworks {
		switch framework {
		case BackendFrameworkSGLang, BackendFrameworkVLLM, BackendFrameworkTRTLLM:
			// Expected
		default:
			t.Errorf("Unexpected framework value: %v", framework)
		}
	}
}

func TestServiceRoleStruct(t *testing.T) {
	// Test ServiceRole struct creation and field access
	sr := ServiceRole{
		Name:     "test-service",
		Role:     RoleLeader,
		Replicas: 3,
	}

	if sr.Name != "test-service" {
		t.Errorf("ServiceRole.Name = %v, want \"test-service\"", sr.Name)
	}
	if sr.Role != RoleLeader {
		t.Errorf("ServiceRole.Role = %v, want %v", sr.Role, RoleLeader)
	}
	if sr.Replicas != 3 {
		t.Errorf("ServiceRole.Replicas = %v, want 3", sr.Replicas)
	}
}

func TestDetectBackendFrameworkFromArgs(t *testing.T) {
	tests := []struct {
		name        string
		command     []string
		args        []string
		expected    BackendFramework
		expectError bool
	}{
		{name: "native engine command is not detected", command: []string{"/usr/local/bin/vllm-rs"}, expected: BackendFrameworkNoop},
		{
			name:     "detect VLLM from args",
			command:  []string{"/bin/sh", "-c"},
			args:     []string{"python -m dynamo.vllm.worker --model test"},
			expected: BackendFrameworkVLLM,
		},
		{
			name:     "detect SGLang from args",
			command:  []string{"/bin/sh", "-c"},
			args:     []string{"python -m dynamo.sglang --model test"},
			expected: BackendFrameworkSGLang,
		},
		{
			name:     "detect TRTLLM from args",
			command:  []string{"/bin/sh", "-c"},
			args:     []string{"python -m dynamo.trtllm.worker --model test"},
			expected: BackendFrameworkTRTLLM,
		},
		{
			name:     "detect from complex command with pipes",
			command:  []string{},
			args:     []string{"echo start && python -m dynamo.vllm.worker --model test | tee /tmp/log"},
			expected: BackendFrameworkVLLM,
		},
		{
			name:     "detect from python3.11",
			command:  []string{},
			args:     []string{"python3.11 -m dynamo.sglang"},
			expected: BackendFrameworkSGLang,
		},
		{
			name:     "no backend detected",
			command:  []string{"/bin/sh", "-c"},
			args:     []string{"echo hello world"},
			expected: BackendFrameworkNoop,
		},
		{
			name:        "multiple backends detected",
			command:     []string{},
			args:        []string{"python -m dynamo.vllm.worker && python -m dynamo.sglang"},
			expectError: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			result, err := DetectBackendFrameworkFromArgs(tt.command, tt.args)

			if tt.expectError {
				if err == nil {
					t.Errorf("detectBackendFrameworkFromArgs() expected error, got none")
				}
				return
			}

			if err != nil {
				t.Errorf("detectBackendFrameworkFromArgs() unexpected error: %v", err)
				return
			}

			if result != tt.expected {
				t.Errorf("detectBackendFrameworkFromArgs() = %v, want %v", result, tt.expected)
			}
		})
	}
}

func TestDetermineBackendFramework(t *testing.T) {
	tests := []struct {
		name                     string
		componentType            string
		command                  []string
		args                     []string
		explicitBackendFramework string
		expected                 BackendFramework
		expectError              bool
		errorContains            string
	}{
		{
			name:          "non-worker component returns noop",
			componentType: "frontend",
			command:       []string{"/bin/sh", "-c"},
			args:          []string{"echo hello world"},
			expected:      BackendFrameworkNoop,
		},
		{
			name:          "worker with VLLM detection",
			componentType: "worker",
			command:       []string{},
			args:          []string{"python -m dynamo.vllm.worker --model test"},
			expected:      BackendFrameworkVLLM,
		},
		{
			name:                     "worker with explicit framework only",
			componentType:            "worker",
			explicitBackendFramework: "sglang",
			expected:                 BackendFrameworkSGLang,
		},
		{
			name:                     "worker with detected matching explicit",
			componentType:            "worker",
			args:                     []string{"python -m dynamo.sglang"},
			explicitBackendFramework: "sglang",
			expected:                 BackendFrameworkSGLang,
		},
		{
			name:                     "worker with detected conflicting explicit",
			componentType:            "worker",
			args:                     []string{"python -m dynamo.vllm.worker"},
			explicitBackendFramework: "sglang",
			expectError:              true,
			errorContains:            "backend framework mismatch",
		},
		{
			name:          "worker with no detection, no explicit - returns noop",
			componentType: "worker",
			expected:      BackendFrameworkNoop,
			expectError:   false,
		},
		{
			name:          "worker with detection failure, no explicit - returns noop",
			componentType: "worker",
			args:          []string{"echo hello world"},
			expected:      BackendFrameworkNoop,
			expectError:   false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			result, err := determineBackendFramework(
				tt.componentType,
				tt.command,
				tt.args,
				tt.explicitBackendFramework,
			)

			if tt.expectError {
				if err == nil {
					t.Errorf("determineBackendFramework() expected error, got none")
					return
				}
				if tt.errorContains != "" && !strings.Contains(err.Error(), tt.errorContains) {
					t.Errorf("determineBackendFramework() error = %v, should contain %q", err, tt.errorContains)
				}
				return
			}

			if err != nil {
				t.Errorf("determineBackendFramework() unexpected error: %v", err)
				return
			}

			if result != tt.expected {
				t.Errorf("determineBackendFramework() = %v, want %v", result, tt.expected)
			}
		})
	}
}

func TestGetBackendFrameworkFromComponent(t *testing.T) {
	tests := []struct {
		name          string
		component     *v1alpha1.DynamoComponentDeploymentSharedSpec
		deployment    *v1alpha1.DynamoGraphDeployment
		expected      BackendFramework
		expectError   bool
		errorContains string
	}{
		{
			name: "detect from args - VLLM",
			component: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: "worker", // Worker component
				ExtraPodSpec: &v1alpha1.ExtraPodSpec{
					MainContainer: &corev1.Container{
						Args: []string{"python -m dynamo.vllm.worker --model test"},
					},
				},
			},
			deployment: &v1alpha1.DynamoGraphDeployment{},
			expected:   BackendFrameworkVLLM,
		},
		{
			name: "explicit framework only",
			component: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: "worker", // Worker component
			},
			deployment: &v1alpha1.DynamoGraphDeployment{
				Spec: v1alpha1.DynamoGraphDeploymentSpec{
					BackendFramework: "sglang",
				},
			},
			expected: BackendFrameworkSGLang,
		},
		{
			name: "detected matches explicit",
			component: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: "worker", // Worker component
				ExtraPodSpec: &v1alpha1.ExtraPodSpec{
					MainContainer: &corev1.Container{
						Args: []string{"python -m dynamo.sglang"},
					},
				},
			},
			deployment: &v1alpha1.DynamoGraphDeployment{
				Spec: v1alpha1.DynamoGraphDeploymentSpec{
					BackendFramework: "sglang",
				},
			},
			expected: BackendFrameworkSGLang,
		},
		{
			name: "detected conflicts with explicit",
			component: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: "worker", // Worker component
				ExtraPodSpec: &v1alpha1.ExtraPodSpec{
					MainContainer: &corev1.Container{
						Args: []string{"python -m dynamo.vllm.worker"},
					},
				},
			},
			deployment: &v1alpha1.DynamoGraphDeployment{
				Spec: v1alpha1.DynamoGraphDeploymentSpec{
					BackendFramework: "sglang",
				},
			},
			expectError:   true,
			errorContains: "backend framework mismatch",
		},
		{
			name: "non-worker component returns noop",
			component: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: "frontend", // Frontend component
			},
			deployment: &v1alpha1.DynamoGraphDeployment{},
			expected:   BackendFrameworkNoop,
		},
		{
			name: "worker with no detection, no explicit - returns noop",
			component: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: "worker", // Worker component
			},
			deployment:  &v1alpha1.DynamoGraphDeployment{},
			expected:    BackendFrameworkNoop,
			expectError: false,
		},
		{
			name: "worker with detection failure, no explicit - returns noop",
			component: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: "worker", // Worker component
				ExtraPodSpec: &v1alpha1.ExtraPodSpec{
					MainContainer: &corev1.Container{
						Args: []string{"echo hello world"},
					},
				},
			},
			deployment:  &v1alpha1.DynamoGraphDeployment{},
			expected:    BackendFrameworkNoop,
			expectError: false,
		},
		{
			name: "detect from complete role pod templates",
			component: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: "worker",
				Roles: []v1alpha1.ComponentRoleSpec{
					{
						Name: v1alpha1.ComponentRoleLeader,
						PodTemplate: &corev1.PodTemplateSpec{Spec: corev1.PodSpec{Containers: []corev1.Container{{
							Name: "main",
							Args: []string{"python -m dynamo.vllm.worker --model test"},
						}}}},
					},
					{
						Name: v1alpha1.ComponentRoleWorker,
						PodTemplate: &corev1.PodTemplateSpec{Spec: corev1.PodSpec{Containers: []corev1.Container{{
							Name: "main",
							Args: []string{"vllm serve test"},
						}}}},
					},
				},
			},
			deployment: &v1alpha1.DynamoGraphDeployment{},
			expected:   BackendFrameworkVLLM,
		},
		{
			name: "reject conflicting role pod template backends",
			component: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: "worker",
				Roles: []v1alpha1.ComponentRoleSpec{
					{
						Name: v1alpha1.ComponentRoleLeader,
						PodTemplate: &corev1.PodTemplateSpec{Spec: corev1.PodSpec{Containers: []corev1.Container{{
							Name: "main",
							Args: []string{"python -m dynamo.vllm.worker --model test"},
						}}}},
					},
					{
						Name: v1alpha1.ComponentRoleWorker,
						PodTemplate: &corev1.PodTemplateSpec{Spec: corev1.PodSpec{Containers: []corev1.Container{{
							Name: "main",
							Args: []string{"python -m dynamo.sglang --model test"},
						}}}},
					},
				},
			},
			deployment:    &v1alpha1.DynamoGraphDeployment{},
			expectError:   true,
			errorContains: "multiple backend frameworks detected across pod templates",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			result, err := getBackendFrameworkFromComponent(betaComponent(t, tt.component), betaDGD(t, tt.deployment))

			if tt.expectError {
				if err == nil {
					t.Errorf("getBackendFrameworkFromComponent() expected error, got none")
					return
				}
				if tt.errorContains != "" && !strings.Contains(err.Error(), tt.errorContains) {
					t.Errorf("getBackendFrameworkFromComponent() error = %v, should contain %q", err, tt.errorContains)
				}
				return
			}

			if err != nil {
				t.Errorf("getBackendFrameworkFromComponent() unexpected error: %v", err)
				return
			}

			if result != tt.expected {
				t.Errorf("getBackendFrameworkFromComponent() = %v, want %v", result, tt.expected)
			}
		})
	}
}

func TestApplyCliqueStartupDependencies(t *testing.T) {
	tests := []struct {
		name              string
		roles             []ServiceRole
		backendFramework  BackendFramework
		numberOfNodes     int32
		expectedDeps      map[string][]string // clique name -> expected StartsAfter dependencies
		expectStartupType bool
	}{
		{
			name: "vllm_multinode_applies_dependencies",
			roles: []ServiceRole{
				{Name: "service-ldr", Role: RoleLeader, Replicas: 1},
				{Name: "service-wkr", Role: RoleWorker, Replicas: 2},
			},
			backendFramework: BackendFrameworkVLLM,
			numberOfNodes:    3,
			expectedDeps: map[string][]string{
				"service-ldr": nil,
				"service-wkr": nil,
			},
			expectStartupType: false,
		},
		{
			name: "sglang_multinode_applies_dependencies",
			roles: []ServiceRole{
				{Name: "service-ldr", Role: RoleLeader, Replicas: 1},
				{Name: "service-wkr", Role: RoleWorker, Replicas: 2},
			},
			backendFramework: BackendFrameworkSGLang,
			numberOfNodes:    3,
			expectedDeps: map[string][]string{
				"service-ldr": nil,
				"service-wkr": nil,
			},
			expectStartupType: false,
		},
		{
			name: "trtllm_multinode_applies_dependencies",
			roles: []ServiceRole{
				{Name: "service-ldr", Role: RoleLeader, Replicas: 1},
				{Name: "service-wkr", Role: RoleWorker, Replicas: 2},
			},
			backendFramework: BackendFrameworkTRTLLM,
			numberOfNodes:    3,
			expectedDeps: map[string][]string{
				"service-ldr": {"service-wkr"},
				"service-wkr": nil,
			},
			expectStartupType: true,
		},
		{
			name: "single_node_no_dependencies",
			roles: []ServiceRole{
				{Name: "service", Role: RoleMain, Replicas: 1},
			},
			backendFramework: BackendFrameworkTRTLLM,
			numberOfNodes:    1,
			expectedDeps: map[string][]string{
				"service": nil,
			},
			expectStartupType: false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			// Create a PodCliqueSet with cliques matching the roles
			gangSet := &grovev1alpha1.PodCliqueSet{
				Spec: grovev1alpha1.PodCliqueSetSpec{
					Template: grovev1alpha1.PodCliqueSetTemplateSpec{
						Cliques: []*grovev1alpha1.PodCliqueTemplateSpec{},
					},
				},
			}

			// Add cliques for each role
			for _, role := range tt.roles {
				clique := &grovev1alpha1.PodCliqueTemplateSpec{
					Name: strings.ToLower(role.Name),
					Spec: grovev1alpha1.PodCliqueSpec{
						RoleName: strings.ToLower(role.Name),
						Replicas: role.Replicas,
					},
				}
				gangSet.Spec.Template.Cliques = append(gangSet.Spec.Template.Cliques, clique)
			}

			// Apply dependencies (non-GMS)
			applyCliqueStartupDependencies(gangSet, tt.roles, tt.backendFramework, tt.numberOfNodes, false)

			// Verify StartupType
			if tt.expectStartupType {
				if gangSet.Spec.Template.StartupType == nil || *gangSet.Spec.Template.StartupType != grovev1alpha1.CliqueStartupTypeExplicit {
					t.Errorf("Expected StartupType to be CliqueStartupTypeExplicit, got %v", gangSet.Spec.Template.StartupType)
				}
			} else {
				if gangSet.Spec.Template.StartupType != nil {
					t.Errorf("Expected StartupType to be nil, got %v", *gangSet.Spec.Template.StartupType)
				}
			}

			// Verify dependencies for each clique
			for _, clique := range gangSet.Spec.Template.Cliques {
				expectedDeps, exists := tt.expectedDeps[clique.Name]
				if !exists {
					t.Errorf("Unexpected clique %s", clique.Name)
					continue
				}

				if !reflect.DeepEqual(clique.Spec.StartsAfter, expectedDeps) {
					t.Errorf("Clique %s: expected StartsAfter %v, got %v", clique.Name, expectedDeps, clique.Spec.StartsAfter)
				}
			}
		})
	}
}

func TestApplyCliqueStartupDependencies_GMS(t *testing.T) {
	t.Run("gms_single_node_engine_starts_after_gms", func(t *testing.T) {
		gmsRoles := []ServiceRole{
			{Name: "svc-gms-0", Role: RoleGMS, Rank: 0, Replicas: 1},
			{Name: "svc", Role: RoleMain, Rank: 0, Replicas: 2},
		}
		gangSet := &grovev1alpha1.PodCliqueSet{
			Spec: grovev1alpha1.PodCliqueSetSpec{
				Template: grovev1alpha1.PodCliqueSetTemplateSpec{
					Cliques: []*grovev1alpha1.PodCliqueTemplateSpec{
						{Name: "svc-gms-0", Spec: grovev1alpha1.PodCliqueSpec{RoleName: "svc-gms-0", Replicas: 1}},
						{Name: "svc", Spec: grovev1alpha1.PodCliqueSpec{RoleName: "svc", Replicas: 2}},
					},
				},
			},
		}

		applyCliqueStartupDependencies(gangSet, gmsRoles, BackendFrameworkVLLM, 1, true)

		if gangSet.Spec.Template.StartupType == nil || *gangSet.Spec.Template.StartupType != grovev1alpha1.CliqueStartupTypeExplicit {
			t.Fatal("expected CliqueStartupTypeExplicit")
		}
		for _, c := range gangSet.Spec.Template.Cliques {
			switch c.Name {
			case "svc-gms-0":
				if c.Spec.StartsAfter != nil {
					t.Errorf("GMS clique should have no startsAfter, got %v", c.Spec.StartsAfter)
				}
			case "svc":
				if !reflect.DeepEqual(c.Spec.StartsAfter, []string{"svc-gms-0"}) {
					t.Errorf("engine clique startsAfter = %v, want [svc-gms-0]", c.Spec.StartsAfter)
				}
			}
		}
	})

	t.Run("gms_does_not_leak_startsAfter_to_unrelated_cliques", func(t *testing.T) {
		gmsRoles := []ServiceRole{
			{Name: "engine-gms-0", Role: RoleGMS, Rank: 0, Replicas: 1},
			{Name: "engine", Role: RoleMain, Rank: 0, Replicas: 2},
		}
		gangSet := &grovev1alpha1.PodCliqueSet{
			Spec: grovev1alpha1.PodCliqueSetSpec{
				Template: grovev1alpha1.PodCliqueSetTemplateSpec{
					Cliques: []*grovev1alpha1.PodCliqueTemplateSpec{
						{Name: "frontend", Spec: grovev1alpha1.PodCliqueSpec{RoleName: "frontend", Replicas: 1}},
						{Name: "engine-gms-0", Spec: grovev1alpha1.PodCliqueSpec{RoleName: "engine-gms-0", Replicas: 1}},
						{Name: "engine", Spec: grovev1alpha1.PodCliqueSpec{RoleName: "engine", Replicas: 2}},
					},
				},
			},
		}

		applyCliqueStartupDependencies(gangSet, gmsRoles, BackendFrameworkVLLM, 1, true)

		for _, c := range gangSet.Spec.Template.Cliques {
			switch c.Name {
			case "frontend":
				if c.Spec.StartsAfter != nil {
					t.Errorf("frontend clique should have no startsAfter, got %v", c.Spec.StartsAfter)
				}
			case "engine-gms-0":
				if c.Spec.StartsAfter != nil {
					t.Errorf("GMS clique should have no startsAfter, got %v", c.Spec.StartsAfter)
				}
			case "engine":
				if !reflect.DeepEqual(c.Spec.StartsAfter, []string{"engine-gms-0"}) {
					t.Errorf("engine clique startsAfter = %v, want [engine-gms-0]", c.Spec.StartsAfter)
				}
			}
		}
	})
}

func TestGetCliqueStartupDependencies(t *testing.T) {
	tests := []struct {
		name              string
		role              Role
		backendFramework  BackendFramework
		leaderCliqueName  string
		workerCliqueNames []string
		expected          []string
	}{
		{
			name:              "trtllm_leader_depends_on_workers",
			role:              RoleLeader,
			backendFramework:  BackendFrameworkTRTLLM,
			leaderCliqueName:  "service-ldr",
			workerCliqueNames: []string{"service-wkr1", "service-wkr2"},
			expected:          []string{"service-wkr1", "service-wkr2"},
		},
		{
			name:              "trtllm_worker_has_no_dependencies",
			role:              RoleWorker,
			backendFramework:  BackendFrameworkTRTLLM,
			leaderCliqueName:  "service-ldr",
			workerCliqueNames: []string{"service-wkr"},
			expected:          nil,
		},
		{
			name:              "leader_with_empty_worker_names",
			role:              RoleLeader,
			backendFramework:  BackendFrameworkTRTLLM,
			leaderCliqueName:  "service-ldr",
			workerCliqueNames: nil,
			expected:          nil,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			result := getCliqueStartupDependencies(
				tt.role,
				tt.backendFramework,
				tt.leaderCliqueName,
				tt.workerCliqueNames,
			)

			if !reflect.DeepEqual(result, tt.expected) {
				t.Errorf("getCliqueStartupDependencies() = %v, want %v", result, tt.expected)
			}
		})
	}
}

func TestGenerateGrovePodCliqueSet_StartsAfterDependencies(t *testing.T) {
	secretsRetriever := &mockSecretsRetriever{}

	tests := []struct {
		name              string
		backendFramework  string
		expectedDeps      map[string][]string // clique name -> expected StartsAfter dependencies
		expectStartupType bool
	}{
		{
			name:             "vllm_worker_starts_after_leader",
			backendFramework: string(BackendFrameworkVLLM),
			expectedDeps: map[string][]string{
				"main-wkr": nil, // worker starts after leader
				"main-ldr": nil, // leader has no dependencies
			},
			expectStartupType: false,
		},
		{
			name:             "sglang_worker_starts_after_leader",
			backendFramework: string(BackendFrameworkSGLang),
			expectedDeps: map[string][]string{
				"main-wkr": nil, // worker starts after leader
				"main-ldr": nil, // leader has no dependencies
			},
			expectStartupType: false,
		},
		{
			name:             "trtllm_leader_starts_after_worker",
			backendFramework: string(BackendFrameworkTRTLLM),
			expectedDeps: map[string][]string{
				"main-ldr": {"main-wkr"}, // leader starts after worker
				"main-wkr": nil,          // worker has no dependencies
			},
			expectStartupType: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			dynamoDeployment := &v1alpha1.DynamoGraphDeployment{
				Name:      "test-deployment",
				Namespace: "default",
				Spec: v1alpha1.DynamoGraphDeploymentSpec{
					BackendFramework: tt.backendFramework,
					Services: map[string]*v1alpha1.DynamoComponentDeploymentSharedSpec{
						"main": {
							Multinode: &v1alpha1.MultinodeSpec{
								NodeCount: 2,
							},
							ComponentType: "worker", // Must be worker to trigger backend detection
							Replicas:      new(int32(1)),
							Resources: &v1alpha1.Resources{
								Requests: &v1alpha1.ResourceItem{
									GPU: "1", // 1 GPU per node
								},
							},
						},
					},
				},
			}

			controllerConfig := &configv1alpha1.OperatorConfiguration{
				Infrastructure: configv1alpha1.InfrastructureConfiguration{
					ETCDAddress: "etcd-av1alpha1",
					NATSAddress: "nats-address",
				},
			}

			converted := betaDGD(t, dynamoDeployment)
			got, err := GenerateGrovePodCliqueSet(context.Background(), converted, nil, controllerConfig, &controller_common.RuntimeConfig{}, nil, secretsRetriever, nil, nil, false, nil)
			if err != nil {
				t.Errorf("GenerateGrovePodCliqueSet() error = %v", err)
				return
			}

			// Verify that StartupType is set to Explicit
			if tt.expectStartupType {
				if got.Spec.Template.StartupType == nil || *got.Spec.Template.StartupType != grovev1alpha1.CliqueStartupTypeExplicit {
					t.Errorf("Expected StartupType to be CliqueStartupTypeExplicit, got %v", got.Spec.Template.StartupType)
				}
			} else {
				if got.Spec.Template.StartupType == nil || *got.Spec.Template.StartupType != grovev1alpha1.CliqueStartupTypeAnyOrder {
					t.Errorf("Expected StartupType to be CliqueStartupTypeAnyOrder, got %v", got.Spec.Template.StartupType)
				}
			}

			// Verify StartsAfter dependencies for each clique
			cliqueMap := make(map[string]*grovev1alpha1.PodCliqueTemplateSpec)
			for _, clique := range got.Spec.Template.Cliques {
				cliqueMap[clique.Name] = clique
			}

			for cliqueName, expectedDeps := range tt.expectedDeps {
				clique, exists := cliqueMap[cliqueName]
				if !exists {
					t.Errorf("Expected clique %s not found", cliqueName)
					continue
				}

				if expectedDeps == nil {
					if len(clique.Spec.StartsAfter) != 0 {
						t.Errorf("Clique %s should have no StartsAfter dependencies, but has %v", cliqueName, clique.Spec.StartsAfter)
					}
				} else {
					if len(clique.Spec.StartsAfter) != len(expectedDeps) {
						t.Errorf("Clique %s expected %d StartsAfter dependencies, got %d", cliqueName, len(expectedDeps), len(clique.Spec.StartsAfter))
						continue
					}

					for i, expectedDep := range expectedDeps {
						if i >= len(clique.Spec.StartsAfter) || clique.Spec.StartsAfter[i] != expectedDep {
							t.Errorf("Clique %s expected StartsAfter[%d] = %s, got %v", cliqueName, i, expectedDep, clique.Spec.StartsAfter)
						}
					}
				}
			}
		})
	}
}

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

	podSpec, err := GenerateBasePodSpec(
		component, BackendFrameworkSGLang, &mockSecretsRetriever{},
		"test-deployment", "default", RoleMain, 1,
		&configv1alpha1.OperatorConfiguration{},
		commonconsts.MultinodeDeploymentTypeGrove, "worker",
		nil, staticContainerGPUCount(1),
	)
	require.NoError(t, err)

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

			// Check expected PVCs are present in volumes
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

			// Check expected mounts are present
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
			if tt.expectedInit != nil {
				require.NotEmpty(t, podSpec.InitContainers)
				assert.Equal(t, tt.expectedInit, podSpec.InitContainers[0].VolumeMounts)
			}
		})
	}
}

func TestGenerateBasePodSpec_TRTLLMSSHMountUsesSecretVolume(t *testing.T) {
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

			// Check containers exist
			if len(podSpec.Containers) == 0 {
				t.Errorf("GenerateBasePodSpec() no containers found")
				return
			}

			container := podSpec.Containers[0]

			// Check resource claims in container resources using reflect.DeepEqual
			if !reflect.DeepEqual(container.Resources.Claims, tt.expectedResourceClaims) {
				t.Errorf("GenerateBasePodSpec() resource claims mismatch:\ngot:  %+v\nwant: %+v",
					container.Resources.Claims, tt.expectedResourceClaims)
			}

			// Check pod resource claims using reflect.DeepEqual
			if !reflect.DeepEqual(podSpec.ResourceClaims, tt.expectedPodClaims) {
				t.Errorf("GenerateBasePodSpec() pod resource claims mismatch:\ngot:  %+v\nwant: %+v",
					podSpec.ResourceClaims, tt.expectedPodClaims)
			}

			// Check expected volumes if specified using reflect.DeepEqual
			if tt.expectedVolumes != nil {
				if !reflect.DeepEqual(podSpec.Volumes, tt.expectedVolumes) {
					t.Errorf("GenerateBasePodSpec() volumes mismatch:\ngot:  %+v\nwant: %+v",
						podSpec.Volumes, tt.expectedVolumes)
				}
			}

			// Verify resource requests and limits are properly set when claims are present
			if len(tt.expectedResourceClaims) > 0 {
				// Check that standard resources are still processed correctly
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
				// Check PVC volume exists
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

				// Check volume mount exists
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
	component := &v1alpha1.DynamoComponentDeploymentSharedSpec{
		ComponentType: commonconsts.ComponentTypeFrontend,
		VolumeMounts: []v1alpha1.VolumeMount{
			{Name: "model-cache", MountPoint: "/models"},
			{Name: "compilation-cache", UseAsCompilationCache: true},
		},
	}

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

	require.NoError(t, err)
	require.NotEmpty(t, podSpec.Containers)
	assert.Contains(t, podSpec.Containers[0].VolumeMounts, corev1.VolumeMount{
		Name:      "compilation-cache",
		MountPath: commonconsts.DefaultVLLMCacheMountPoint,
	})
}

func TestApplyCompilationCacheRepairsLegacyMounts(t *testing.T) {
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
			podSpec := &corev1.PodSpec{Volumes: append([]corev1.Volume(nil), tt.volumes...)}

			err := applyCompilationCacheVolume(podSpec, cache)
			if tt.expectedError != "" {
				require.EqualError(t, err, tt.expectedError)
				assert.Equal(t, tt.volumes, podSpec.Volumes)
				return
			}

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
			container := &corev1.Container{
				VolumeMounts: append([]corev1.VolumeMount(nil), tt.mounts...),
			}
			component := &v1beta1.DynamoComponentDeploymentSharedSpec{
				CompilationCache: &v1beta1.CompilationCacheConfig{
					PVCName:   "compilation-cache",
					MountPath: mountPath,
				},
			}

			err := applyCompilationCache(container, component, BackendFrameworkVLLM)
			if tt.expectedError != "" {
				require.EqualError(t, err, tt.expectedError)
				assert.Equal(t, tt.mounts, container.VolumeMounts)
				return
			}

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

			if err != nil {
				t.Errorf("GenerateBasePodSpec() unexpected error: %v", err)
				return
			}

			// Compare the entire SecurityContext using cmp.Diff
			if diff := cmp.Diff(tt.expectedSecurityContext, podSpec.SecurityContext); diff != "" {
				t.Errorf("GenerateBasePodSpec() SecurityContext mismatch (-want +got):\n%s\nDescription: %s", diff, tt.description)
			}
		})
	}
}

func TestDetermineGroveRestartState(t *testing.T) {
	restartID := "restart-1"
	oldRestartID := "restart-0"

	tests := []struct {
		name          string
		dgd           *v1alpha1.DynamoGraphDeployment
		restartStatus *v1alpha1.RestartStatus
		want          *RestartState
		wantNil       bool
		wantSvcs      []string // expected services to annotate (sorted)
		wantTimestamp *string
	}{
		{
			name: "restartStatus nil returns nil",
			dgd: &v1alpha1.DynamoGraphDeployment{
				Spec: v1alpha1.DynamoGraphDeploymentSpec{
					Services: map[string]*v1alpha1.DynamoComponentDeploymentSharedSpec{
						"Frontend": {},
						"Worker":   {},
					},
				},
			},
			wantNil: true,
		},
		{
			name: "spec.restart.at nil and restartStatus.observedAt nil returns nil",
			dgd: &v1alpha1.DynamoGraphDeployment{
				Spec: v1alpha1.DynamoGraphDeploymentSpec{
					Services: map[string]*v1alpha1.DynamoComponentDeploymentSharedSpec{
						"Frontend": {},
						"Worker":   {},
					},
					Restart: &v1alpha1.Restart{},
				},
			},
			restartStatus: &v1alpha1.RestartStatus{
				ObservedID: "",
			},
			wantNil: true,
		},
		{
			name: "new parallel restart annotates all services",
			dgd: &v1alpha1.DynamoGraphDeployment{
				Spec: v1alpha1.DynamoGraphDeploymentSpec{
					Services: map[string]*v1alpha1.DynamoComponentDeploymentSharedSpec{
						"Frontend": {},
						"Worker":   {},
					},
					Restart: &v1alpha1.Restart{
						ID: restartID,
						Strategy: &v1alpha1.RestartStrategy{
							Type: v1alpha1.RestartStrategyTypeParallel,
						},
					},
				},
			},
			restartStatus: &v1alpha1.RestartStatus{
				ObservedID: restartID,
				Phase:      v1alpha1.RestartPhaseRestarting,
				InProgress: []string{"Frontend", "Worker"},
			},
			wantSvcs:      []string{"Frontend", "Worker"},
			wantTimestamp: new(restartID),
		},
		{
			name: "new sequential restart annotates only first service",
			dgd: &v1alpha1.DynamoGraphDeployment{
				Spec: v1alpha1.DynamoGraphDeploymentSpec{
					Services: map[string]*v1alpha1.DynamoComponentDeploymentSharedSpec{
						"Frontend": {},
						"Worker":   {},
					},
					Restart: &v1alpha1.Restart{
						ID: restartID,
						Strategy: &v1alpha1.RestartStrategy{
							Type:  v1alpha1.RestartStrategyTypeSequential,
							Order: []string{"Worker", "Frontend"},
						},
					},
				},
			},
			restartStatus: &v1alpha1.RestartStatus{
				ObservedID: restartID,
				Phase:      v1alpha1.RestartPhaseRestarting,
				InProgress: []string{"Worker"},
			},
			wantSvcs:      []string{"Worker"},
			wantTimestamp: new(restartID),
		},
		{
			name: "sequential restart in progress annotates completed + in-progress",
			dgd: &v1alpha1.DynamoGraphDeployment{
				Spec: v1alpha1.DynamoGraphDeploymentSpec{
					Services: map[string]*v1alpha1.DynamoComponentDeploymentSharedSpec{
						"Frontend": {},
						"Worker":   {},
						"Backend":  {},
					},
					Restart: &v1alpha1.Restart{
						ID: restartID,
						Strategy: &v1alpha1.RestartStrategy{
							Type:  v1alpha1.RestartStrategyTypeSequential,
							Order: []string{"Frontend", "Worker", "Backend"},
						},
					},
				},
			},
			restartStatus: &v1alpha1.RestartStatus{
				ObservedID: restartID,
				Phase:      v1alpha1.RestartPhaseRestarting,
				InProgress: []string{"Worker"},
			},
			wantSvcs:      []string{"Frontend", "Worker"}, // Frontend completed, Worker in progress
			wantTimestamp: new(restartID),
		},
		{
			name: "default restart in progress annotates completed + in-progress",
			dgd: &v1alpha1.DynamoGraphDeployment{
				Spec: v1alpha1.DynamoGraphDeploymentSpec{
					Services: map[string]*v1alpha1.DynamoComponentDeploymentSharedSpec{
						"Frontend": {},
						"Worker":   {},
						"Backend":  {},
					},
					Restart: &v1alpha1.Restart{
						ID: restartID,
					},
				},
			},
			restartStatus: &v1alpha1.RestartStatus{
				ObservedID: restartID,
				Phase:      v1alpha1.RestartPhaseRestarting,
				InProgress: []string{"Worker"},
			},
			wantSvcs:      []string{"Frontend", "Worker", "Backend"},
			wantTimestamp: new(restartID),
		},
		{
			name: "completed restart with empty spec restart preserves all annotations",
			dgd: &v1alpha1.DynamoGraphDeployment{
				Spec: v1alpha1.DynamoGraphDeploymentSpec{
					Services: map[string]*v1alpha1.DynamoComponentDeploymentSharedSpec{
						"Frontend": {},
						"Worker":   {},
					},
				},
			},
			restartStatus: &v1alpha1.RestartStatus{
				ObservedID: oldRestartID,
				Phase:      v1alpha1.RestartPhaseCompleted,
			},
			wantSvcs:      []string{"Frontend", "Worker"},
			wantTimestamp: new(oldRestartID),
		},
		{
			name: "completed restart",
			dgd: &v1alpha1.DynamoGraphDeployment{
				Spec: v1alpha1.DynamoGraphDeploymentSpec{
					Services: map[string]*v1alpha1.DynamoComponentDeploymentSharedSpec{
						"Frontend": {},
						"Worker":   {},
					},
					Restart: &v1alpha1.Restart{
						ID: restartID,
					},
				},
			},
			restartStatus: &v1alpha1.RestartStatus{
				ObservedID: restartID,
				Phase:      v1alpha1.RestartPhaseCompleted,
			},
			wantSvcs:      []string{"Frontend", "Worker"},
			wantTimestamp: new(restartID),
		},
		{
			name: "new restart after completed restart",
			dgd: &v1alpha1.DynamoGraphDeployment{
				Spec: v1alpha1.DynamoGraphDeploymentSpec{
					Services: map[string]*v1alpha1.DynamoComponentDeploymentSharedSpec{
						"Frontend": {},
						"Worker":   {},
					},
					Restart: &v1alpha1.Restart{
						ID: restartID, // new time
						Strategy: &v1alpha1.RestartStrategy{
							Type: v1alpha1.RestartStrategyTypeParallel,
						},
					},
				},
			},
			restartStatus: &v1alpha1.RestartStatus{
				ObservedID: oldRestartID,
				Phase:      v1alpha1.RestartPhaseCompleted,
			},
			wantSvcs:      []string{"Frontend", "Worker"},
			wantTimestamp: new(restartID),
		},
		{
			name: "superseded restart returns nil - preserves existing annotations via fallback",
			dgd: &v1alpha1.DynamoGraphDeployment{
				Spec: v1alpha1.DynamoGraphDeploymentSpec{
					Services: map[string]*v1alpha1.DynamoComponentDeploymentSharedSpec{
						"Frontend": {},
						"Worker":   {},
					},
					Restart: &v1alpha1.Restart{
						ID: restartID,
					},
				},
			},
			restartStatus: &v1alpha1.RestartStatus{
				ObservedID: restartID,
				Phase:      v1alpha1.RestartPhaseSuperseded,
			},
			wantNil: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := DetermineRestartState(betaDGD(t, tt.dgd), betaRestartStatus(tt.restartStatus))

			if tt.wantNil {
				if got != nil {
					t.Errorf("DetermineGroveRestartState() = %v, want nil", got)
				}
				return
			}

			if got == nil {
				t.Errorf("DetermineGroveRestartState() = nil, want non-nil")
				return
			}

			var gotSvcs []string
			for svc, shouldAnnotate := range got.ComponentsToAnnotate {
				if shouldAnnotate {
					gotSvcs = append(gotSvcs, svc)
				}
			}
			sort.Strings(gotSvcs)
			sort.Strings(tt.wantSvcs)

			if !reflect.DeepEqual(gotSvcs, tt.wantSvcs) {
				t.Errorf("DetermineGroveRestartState() services = %v, want %v", gotSvcs, tt.wantSvcs)
			}
			if tt.wantTimestamp != nil && (got.Timestamp != *tt.wantTimestamp) {
				t.Errorf("DetermineGroveRestartState() timestamp = %v, want %v", got.Timestamp, *tt.wantTimestamp)
			}
		})
	}
}

func TestGroveRestartStateShouldAnnotateComponent(t *testing.T) {
	tests := []struct {
		name        string
		state       *RestartState
		serviceName string
		want        bool
	}{
		{
			name:        "nil state returns false",
			state:       nil,
			serviceName: "Frontend",
			want:        false,
		},
		{
			name: "nil services map returns false",
			state: &RestartState{
				Timestamp:            "2024-01-01T00:00:00Z",
				ComponentsToAnnotate: nil,
			},
			serviceName: "Frontend",
			want:        false,
		},
		{
			name: "service in map returns true",
			state: &RestartState{
				Timestamp:            "2024-01-01T00:00:00Z",
				ComponentsToAnnotate: map[string]bool{"Frontend": true, "Worker": true},
			},
			serviceName: "Frontend",
			want:        true,
		},
		{
			name: "service not in map returns false",
			state: &RestartState{
				Timestamp:            "2024-01-01T00:00:00Z",
				ComponentsToAnnotate: map[string]bool{"Frontend": true},
			},
			serviceName: "Worker",
			want:        false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := tt.state.ShouldAnnotateComponent(tt.serviceName); got != tt.want {
				t.Errorf("ShouldAnnotateComponent() = %v, want %v", got, tt.want)
			}
		})
	}
}

func TestGenerateGrovePodCliqueSet_RestartAnnotations(t *testing.T) {
	restartTimestamp := "2024-01-05T10:00:00Z"

	tests := []struct {
		name                     string
		restartState             *RestartState
		services                 map[string]*v1alpha1.DynamoComponentDeploymentSharedSpec
		wantAnnotationsPerClique map[string]bool              // clique name -> should have restart annotation
		wantPreservedAnnotations map[string]map[string]string // clique name -> preserved annotations to verify
	}{
		{
			name:         "nil restartState - no annotations",
			restartState: nil,
			services: map[string]*v1alpha1.DynamoComponentDeploymentSharedSpec{
				"Frontend": {
					ComponentType: commonconsts.ComponentTypeFrontend,
					Replicas:      new(int32(1)),
				},
				"Worker": {
					ComponentType: commonconsts.ComponentTypeWorker,
					Replicas:      new(int32(1)),
				},
			},
			wantAnnotationsPerClique: map[string]bool{
				"frontend": false,
				"worker":   false,
			},
		},
		{
			name: "nil ComponentsToAnnotate - no annotations",
			restartState: &RestartState{
				Timestamp:            restartTimestamp,
				ComponentsToAnnotate: nil,
			},
			services: map[string]*v1alpha1.DynamoComponentDeploymentSharedSpec{
				"Frontend": {
					ComponentType: commonconsts.ComponentTypeFrontend,
					Replicas:      new(int32(1)),
				},
			},
			wantAnnotationsPerClique: map[string]bool{
				"frontend": false,
			},
		},
		{
			name: "all services annotated - parallel restart",
			restartState: &RestartState{
				Timestamp:            restartTimestamp,
				ComponentsToAnnotate: map[string]bool{"Frontend": true, "Worker": true},
			},
			services: map[string]*v1alpha1.DynamoComponentDeploymentSharedSpec{
				"Frontend": {
					ComponentType: commonconsts.ComponentTypeFrontend,
					Replicas:      new(int32(1)),
				},
				"Worker": {
					ComponentType: commonconsts.ComponentTypeWorker,
					Replicas:      new(int32(1)),
				},
			},
			wantAnnotationsPerClique: map[string]bool{
				"frontend": true,
				"worker":   true,
			},
		},
		{
			name: "only first service annotated - sequential restart start",
			restartState: &RestartState{
				Timestamp:            restartTimestamp,
				ComponentsToAnnotate: map[string]bool{"Frontend": true},
			},
			services: map[string]*v1alpha1.DynamoComponentDeploymentSharedSpec{
				"Frontend": {
					ComponentType: commonconsts.ComponentTypeFrontend,
					Replicas:      new(int32(1)),
				},
				"Worker": {
					ComponentType: commonconsts.ComponentTypeWorker,
					Replicas:      new(int32(1)),
				},
			},
			wantAnnotationsPerClique: map[string]bool{
				"frontend": true,
				"worker":   false,
			},
		},
		{
			name: "completed services keep annotation - sequential restart in progress",
			restartState: &RestartState{
				Timestamp:            restartTimestamp,
				ComponentsToAnnotate: map[string]bool{"Frontend": true, "Worker": true},
			},
			services: map[string]*v1alpha1.DynamoComponentDeploymentSharedSpec{
				"Frontend": {
					ComponentType: commonconsts.ComponentTypeFrontend,
					Replicas:      new(int32(1)),
				},
				"Worker": {
					ComponentType: commonconsts.ComponentTypeWorker,
					Replicas:      new(int32(1)),
				},
				"Backend": {
					ComponentType: commonconsts.ComponentTypeWorker,
					Replicas:      new(int32(1)),
				},
			},
			wantAnnotationsPerClique: map[string]bool{
				"frontend": true,
				"worker":   true,
				"backend":  false,
			},
		},
		{
			name: "service not in DGD spec - annotation still applied if in ComponentsToAnnotate",
			restartState: &RestartState{
				Timestamp:            restartTimestamp,
				ComponentsToAnnotate: map[string]bool{"Frontend": true, "NonExistent": true},
			},
			services: map[string]*v1alpha1.DynamoComponentDeploymentSharedSpec{
				"Frontend": {
					ComponentType: commonconsts.ComponentTypeFrontend,
					Replicas:      new(int32(1)),
				},
			},
			wantAnnotationsPerClique: map[string]bool{
				"frontend": true,
			},
		},
		{
			name: "multinode service - all cliques get restart annotation",
			restartState: &RestartState{
				Timestamp:            restartTimestamp,
				ComponentsToAnnotate: map[string]bool{"Worker": true},
			},
			services: map[string]*v1alpha1.DynamoComponentDeploymentSharedSpec{
				"Worker": {
					ComponentType: commonconsts.ComponentTypeWorker,
					Replicas:      new(int32(2)),
					Multinode: &v1alpha1.MultinodeSpec{
						NodeCount: 2,
					},
				},
			},
			wantAnnotationsPerClique: map[string]bool{
				"worker-ldr": true,
				"worker-wkr": true,
			},
		},
		{
			name: "preserves existing annotations when adding restart annotation",
			restartState: &RestartState{
				Timestamp:            restartTimestamp,
				ComponentsToAnnotate: map[string]bool{"Frontend": true},
			},
			services: map[string]*v1alpha1.DynamoComponentDeploymentSharedSpec{
				"Frontend": {
					ComponentType: commonconsts.ComponentTypeFrontend,
					Replicas:      new(int32(1)),
					Annotations: map[string]string{
						"custom-annotation": "custom-value",
						"another-key":       "another-value",
					},
				},
			},
			wantAnnotationsPerClique: map[string]bool{
				"frontend": true,
			},
			wantPreservedAnnotations: map[string]map[string]string{
				"frontend": {
					"custom-annotation": "custom-value",
					"another-key":       "another-value",
				},
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			dgd := &v1alpha1.DynamoGraphDeployment{
				Name:      "test-dgd",
				Namespace: "default",
				Spec: v1alpha1.DynamoGraphDeploymentSpec{
					Services: tt.services,
				},
			}

			controllerConfig := &configv1alpha1.OperatorConfiguration{
				Infrastructure: configv1alpha1.InfrastructureConfiguration{
					ETCDAddress: "etcd-address",
					NATSAddress: "nats-address",
				},
			}

			converted := betaDGD(t, dgd)
			got, err := GenerateGrovePodCliqueSet(context.Background(), converted, nil, controllerConfig, &controller_common.RuntimeConfig{}, nil, nil, tt.restartState, nil, false, nil)
			if err != nil {
				t.Fatalf("GenerateGrovePodCliqueSet() error = %v", err)
			}

			// Build a map of clique annotations
			cliqueAnnotations := make(map[string]map[string]string)
			for _, clique := range got.Spec.Template.Cliques {
				cliqueAnnotations[clique.Name] = clique.Annotations
			}

			// Verify restart annotations per clique
			for cliqueName, shouldHaveAnnotation := range tt.wantAnnotationsPerClique {
				annotations := cliqueAnnotations[cliqueName]

				if shouldHaveAnnotation {
					if annotations == nil {
						t.Errorf("Clique %q: expected restart annotation, but annotations is nil", cliqueName)
						continue
					}
					restartValue, exists := annotations[commonconsts.RestartAnnotation]
					if !exists {
						t.Errorf("Clique %q: expected restart annotation %q, but not found. Annotations: %v",
							cliqueName, commonconsts.RestartAnnotation, annotations)
						continue
					}
					if restartValue != restartTimestamp {
						t.Errorf("Clique %q: restart annotation value = %q, want %q",
							cliqueName, restartValue, restartTimestamp)
					}
				} else {
					if annotations != nil {
						if _, exists := annotations[commonconsts.RestartAnnotation]; exists {
							t.Errorf("Clique %q: unexpected restart annotation found", cliqueName)
						}
					}
				}
			}

			// Verify no unexpected restart annotations on cliques not in wantAnnotationsPerClique
			for cliqueName, annotations := range cliqueAnnotations {
				if _, specified := tt.wantAnnotationsPerClique[cliqueName]; !specified {
					if annotations != nil {
						if _, exists := annotations[commonconsts.RestartAnnotation]; exists {
							t.Errorf("Clique %q: unexpected restart annotation found (clique not in wantAnnotationsPerClique)", cliqueName)
						}
					}
				}
			}

			// Verify preserved annotations
			for cliqueName, expectedAnnotations := range tt.wantPreservedAnnotations {
				annotations := cliqueAnnotations[cliqueName]
				if annotations == nil {
					t.Errorf("Clique %q: expected preserved annotations, but annotations is nil", cliqueName)
					continue
				}
				for key, expectedValue := range expectedAnnotations {
					if actualValue, exists := annotations[key]; !exists {
						t.Errorf("Clique %q: expected preserved annotation %q, but not found", cliqueName, key)
					} else if actualValue != expectedValue {
						t.Errorf("Clique %q: preserved annotation %q = %q, want %q",
							cliqueName, key, actualValue, expectedValue)
					}
				}
			}
		})
	}
}

func TestGeneratePodMetadata_ReassertsRestoreIdentityLabelsAfterMetadataMerge(t *testing.T) {
	labels := generatePodMetadata(
		betaComponent(t, &v1alpha1.DynamoComponentDeploymentSharedSpec{
			ComponentType:   commonconsts.ComponentTypeWorker,
			DynamoNamespace: new("default-test-dgd"),
			Labels: map[string]string{
				commonconsts.KubeLabelDynamoSelector:            "wrong-from-labels",
				commonconsts.KubeLabelDynamoComponent:           "wrong-from-labels",
				commonconsts.KubeLabelDynamoNamespace:           "wrong-from-labels",
				commonconsts.KubeLabelDynamoComponentType:       commonconsts.ComponentTypeFrontend,
				commonconsts.KubeLabelDynamoGraphDeploymentName: "wrong-from-labels",
				commonconsts.KubeLabelDynamoWorkerHash:          "workerhash",
			},
			ExtraPodMetadata: &v1alpha1.ExtraPodMetadata{
				Labels: map[string]string{
					commonconsts.KubeLabelDynamoSelector:            "wrong-from-extra-metadata",
					commonconsts.KubeLabelDynamoComponent:           "wrong-from-extra-metadata",
					commonconsts.KubeLabelDynamoNamespace:           "wrong-from-extra-metadata",
					commonconsts.KubeLabelDynamoComponentType:       commonconsts.ComponentTypePlanner,
					commonconsts.KubeLabelDynamoGraphDeploymentName: "wrong-from-extra-metadata",
					commonconsts.KubeLabelDynamoWorkerHash:          "wrong-from-extra-metadata",
				},
			},
		}),
		betaDGD(t, &v1alpha1.DynamoGraphDeployment{
			Name: "test-dgd", Namespace: "default",
		}),
		nil,
		"Worker",
		DiscoveryContext{Backend: configv1alpha1.DiscoveryBackendKubernetes},
	).Labels
	assert.Equal(t, "test-dgd-worker", labels[commonconsts.KubeLabelDynamoSelector])
	assert.Equal(t, "Worker", labels[commonconsts.KubeLabelDynamoComponent])
	assert.Equal(t, "default-test-dgd", labels[commonconsts.KubeLabelDynamoNamespace])
	assert.Equal(t, commonconsts.ComponentTypeWorker, labels[commonconsts.KubeLabelDynamoComponentType])
	assert.Equal(t, "test-dgd", labels[commonconsts.KubeLabelDynamoGraphDeploymentName])
	assert.Equal(t, "workerhash", labels[commonconsts.KubeLabelDynamoWorkerHash])
}

// TestGenerateGrovePodCliqueSet_GMSPodsDoNotCarryDiscoveryLabels pins the
// contract that inter-pod GMS weight-server cliques (RoleGMS) do NOT carry
// the kubernetes discovery labels, while engine cliques (RoleMain / RoleLeader
// / RoleWorker) do — the latter matches the behavior introduced by
// #8067 "per-container kube discovery for multi-engine pods". The Rust
// discovery daemon (lib/runtime/src/discovery/kube/daemon.rs) uses these
// labels as a reflector filter; GMS pods run gpu_memory_service.cli.server,
// not the dynamo runtime, and never register a DynamoWorkerMetadata CR, so
// they must be excluded to avoid reflector-store bloat and spurious wake-ups.
func TestGenerateGrovePodCliqueSet_GMSPodsDoNotCarryDiscoveryLabels(t *testing.T) {
	dgd := &v1alpha1.DynamoGraphDeployment{
		Name:      "test-dgd",
		Namespace: "test-ns",
		Spec: v1alpha1.DynamoGraphDeploymentSpec{
			BackendFramework: "vllm",
			Services: map[string]*v1alpha1.DynamoComponentDeploymentSharedSpec{
				"decode": {
					ComponentType: commonconsts.ComponentTypeDecode,
					Replicas:      new(int32(1)),
					Resources: &v1alpha1.Resources{
						Limits: &v1alpha1.ResourceItem{GPU: "1"},
					},
					GPUMemoryService: &v1alpha1.GPUMemoryServiceSpec{
						Enabled: true,
						Mode:    v1alpha1.GMSModeInterPod,
					},
					Failover: &v1alpha1.FailoverSpec{
						Enabled:    true,
						Mode:       v1alpha1.GMSModeInterPod,
						NumShadows: 1,
					},
				},
			},
		},
	}

	controllerConfig := &configv1alpha1.OperatorConfiguration{
		Discovery: configv1alpha1.DiscoveryConfiguration{Backend: "kubernetes"},
		Infrastructure: configv1alpha1.InfrastructureConfiguration{
			ETCDAddress: "etcd-address",
			NATSAddress: "nats-address",
		},
	}

	converted := betaDGD(t, dgd)
	got, err := GenerateGrovePodCliqueSet(context.Background(), converted, nil, controllerConfig, &controller_common.RuntimeConfig{Gate: features.Gates{DRA: true}}, nil, nil, nil, nil, false, nil)
	require.NoError(t, err)
	require.NotNil(t, got)

	var sawGMS, sawEngine bool
	for _, clique := range got.Spec.Template.Cliques {
		_, hasBackend := clique.Labels[commonconsts.KubeLabelDynamoDiscoveryBackend]
		_, hasEnabled := clique.Labels[commonconsts.KubeLabelDynamoDiscoveryEnabled]
		if strings.Contains(clique.Name, "gms") {
			sawGMS = true
			assert.False(t, hasBackend, "GMS clique %q must not carry KubeLabelDynamoDiscoveryBackend", clique.Name)
			assert.False(t, hasEnabled, "GMS clique %q must not carry KubeLabelDynamoDiscoveryEnabled", clique.Name)
		} else {
			sawEngine = true
			assert.True(t, hasBackend, "engine clique %q must carry KubeLabelDynamoDiscoveryBackend (#8067 contract)", clique.Name)
			assert.True(t, hasEnabled, "engine clique %q must carry KubeLabelDynamoDiscoveryEnabled (#8067 contract)", clique.Name)
		}
	}
	assert.True(t, sawGMS, "test setup should produce at least one GMS clique")
	assert.True(t, sawEngine, "test setup should produce at least one engine clique")
}

// TestGenerateGrovePodCliqueSet_GMSPodsAreNotCheckpointTargets pins the
// contract that inter-pod GMS weight-server cliques (RoleGMS) are never
// shaped as snapshot restore targets, even when the service has
// checkpoint.enabled=true with a Ready checkpoint. GMS pods run
// gpu_memory_service.cli.server, load weights fresh from disk, and have
// no CRIU state to capture; shaping them as restore targets would replace
// the GMS wrapper command with `sleep infinity` and break the layout.
//
// Engine cliques in the same service must still be restore candidates: the
// target-containers annotation is set to "main", but Immediate startup keeps
// the owner template cold-start-shaped. The pod-create mutating webhook turns
// newly-created engine pods into restore targets after the checkpoint is Ready.
func TestGenerateGrovePodCliqueSet_GMSPodsAreNotCheckpointTargets(t *testing.T) {
	dgd := &v1alpha1.DynamoGraphDeployment{
		Name:      "test-dgd",
		Namespace: "test-ns",
		Spec: v1alpha1.DynamoGraphDeploymentSpec{
			BackendFramework: "vllm",
			Services: map[string]*v1alpha1.DynamoComponentDeploymentSharedSpec{
				"decode": {
					ComponentType: commonconsts.ComponentTypeDecode,
					Replicas:      new(int32(1)),
					Resources: &v1alpha1.Resources{
						Limits: &v1alpha1.ResourceItem{GPU: "1"},
					},
					GPUMemoryService: &v1alpha1.GPUMemoryServiceSpec{
						Enabled: true,
						Mode:    v1alpha1.GMSModeInterPod,
					},
					Checkpoint: &v1alpha1.ServiceCheckpointConfig{Enabled: true},
				},
			},
		},
	}

	controllerConfig := &configv1alpha1.OperatorConfiguration{
		Discovery: configv1alpha1.DiscoveryConfiguration{Backend: "kubernetes"},
		Infrastructure: configv1alpha1.InfrastructureConfiguration{
			ETCDAddress: "etcd-address",
			NATSAddress: "nats-address",
		},
		Checkpoint: configv1alpha1.CheckpointConfiguration{Enabled: true},
	}

	infoByService := map[string]*checkpoint.CheckpointInfo{
		"decode": {
			Enabled:                   true,
			Exists:                    true,
			Ready:                     true,
			CheckpointName:            "decode-checkpoint",
			SnapshotCompatibilityHash: "compatibility-v1",
			NativeSnapshot: &checkpoint.ResolvedPodSnapshot{
				UID:                  "snapshot-uid",
				BoundContentName:     "snapshot-content",
				CompatibilityVersion: commonconsts.SnapshotCompatibilityVersion,
				GMSMode:              commonconsts.SnapshotGMSModeDisabled,
			},
		},
	}

	converted := betaDGD(t, dgd)
	got, err := GenerateGrovePodCliqueSet(context.Background(), converted, nil, controllerConfig, &controller_common.RuntimeConfig{Gate: features.Gates{Checkpoint: true, DRA: true}}, nil, nil, nil, nil, false, infoByService)
	require.NoError(t, err)
	require.NotNil(t, got)

	var sawGMS, sawEngine bool
	for _, clique := range got.Spec.Template.Cliques {
		targetAnnotation := clique.Annotations[commonconsts.RestoreCandidateTargetContainersAnnotation]
		mainContainer := findContainerInClique(t, clique, commonconsts.MainContainerName)

		if strings.Contains(clique.Name, "gms") {
			sawGMS = true
			assert.Empty(t, targetAnnotation, "GMS clique %q must not carry restore target metadata", clique.Name)
			assert.Empty(t, clique.Annotations[commonconsts.CheckpointRestoreCandidateAnnotation])
			assert.NotEqual(t, []string{"sleep", "infinity"}, mainContainer.Command,
				"GMS clique %q main container command must not be rewritten to sleep infinity (should remain the gms wrapper)", clique.Name)
		} else {
			sawEngine = true
			assert.Equal(t, commonconsts.MainContainerName, targetAnnotation,
				"engine clique %q must carry the main restore destination", clique.Name)
			assert.Equal(t, "true", clique.Annotations[commonconsts.CheckpointRestoreCandidateAnnotation],
				"engine clique %q must carry the restore-candidate annotation for the pod-create webhook", clique.Name)
			assert.NotEqual(t, []string{"sleep", "infinity"}, mainContainer.Command,
				"engine clique %q main container must stay cold-start-shaped in Immediate startup", clique.Name)
		}
	}
	assert.True(t, sawGMS, "test setup should produce at least one GMS clique")
	assert.True(t, sawEngine, "test setup should produce at least one engine clique")
}

func findContainerInClique(t *testing.T, clique *grovev1alpha1.PodCliqueTemplateSpec, name string) *corev1.Container {
	t.Helper()
	for i := range clique.Spec.PodSpec.Containers {
		if clique.Spec.PodSpec.Containers[i].Name == name {
			return &clique.Spec.PodSpec.Containers[i]
		}
	}
	t.Fatalf("container %q not found in clique %q", name, clique.Name)
	return nil
}

// TestGenerateGrovePodCliqueSet_IntraPodFailoverCheckpointTargets pins the
// contract that intra-pod failover services (Failover.Mode=intraPod) stamp
// the snapshot-target-containers annotation with "engine-0,engine-1" on
// the restore candidate pod template. Immediate startup leaves the owner
// template cold-start-shaped; the pod-create mutating webhook shape every
// engine container as a restore target after the checkpoint is Ready.
// Intra-pod failover clones the main container into engine-0 + engine-1 and
// both engines must be driven by the snapshot agent from the same checkpoint.
func TestGenerateGrovePodCliqueSet_IntraPodFailoverCheckpointTargets(t *testing.T) {
	dgd := &v1alpha1.DynamoGraphDeployment{
		Name:      "test-dgd",
		Namespace: "test-ns",
		Spec: v1alpha1.DynamoGraphDeploymentSpec{
			BackendFramework: "vllm",
			Services: map[string]*v1alpha1.DynamoComponentDeploymentSharedSpec{
				"decode": {
					ComponentType: commonconsts.ComponentTypeDecode,
					Replicas:      new(int32(1)),
					Resources: &v1alpha1.Resources{
						Limits: &v1alpha1.ResourceItem{GPU: "1"},
					},
					Failover: &v1alpha1.FailoverSpec{
						Enabled: true,
						Mode:    v1alpha1.GMSModeIntraPod,
					},
					Checkpoint: &v1alpha1.ServiceCheckpointConfig{Enabled: true},
				},
			},
		},
	}

	controllerConfig := &configv1alpha1.OperatorConfiguration{
		Discovery: configv1alpha1.DiscoveryConfiguration{Backend: "kubernetes"},
		Infrastructure: configv1alpha1.InfrastructureConfiguration{
			ETCDAddress: "etcd-address",
			NATSAddress: "nats-address",
		},
		Checkpoint: configv1alpha1.CheckpointConfiguration{Enabled: true},
	}

	infoByService := map[string]*checkpoint.CheckpointInfo{
		"decode": {
			Enabled:                   true,
			Exists:                    true,
			Ready:                     true,
			CheckpointName:            "decode-checkpoint",
			SnapshotCompatibilityHash: "compatibility-v1",
			RestoreTargetContainers:   IntraPodFailoverEngineContainerNames(),
			NativeSnapshot: &checkpoint.ResolvedPodSnapshot{
				UID:                  "snapshot-uid",
				BoundContentName:     "snapshot-content",
				CompatibilityVersion: commonconsts.SnapshotCompatibilityVersion,
				GMSMode:              commonconsts.SnapshotGMSModeDisabled,
			},
		},
	}

	converted := betaDGD(t, dgd)
	got, err := GenerateGrovePodCliqueSet(context.Background(), converted, nil, controllerConfig, &controller_common.RuntimeConfig{Gate: features.Gates{Checkpoint: true, DRA: true}}, nil, nil, nil, nil, false, infoByService)
	require.NoError(t, err)
	require.NotNil(t, got)

	var sawDecode bool
	for _, clique := range got.Spec.Template.Cliques {
		if strings.Contains(clique.Name, "gms") {
			t.Fatalf("intra-pod failover must not produce a GMS clique: %q", clique.Name)
		}
		sawDecode = true
		assert.Equal(t, "engine-0,engine-1", clique.Annotations[commonconsts.RestoreCandidateTargetContainersAnnotation],
			"clique %q must carry both engine restore destinations", clique.Name)
		assert.Equal(t, "true", clique.Annotations[commonconsts.CheckpointRestoreCandidateAnnotation],
			"clique %q must carry the restore-candidate annotation for the pod-create webhook", clique.Name)
		for _, engineName := range IntraPodFailoverEngineContainerNames() {
			c := findContainerInClique(t, clique, engineName)
			assert.NotEqual(t, []string{"sleep", "infinity"}, c.Command,
				"%s in clique %q must stay cold-start-shaped in Immediate startup", engineName, clique.Name)
			for _, m := range c.VolumeMounts {
				if m.Name == podcontract.SnapshotControlVolumeName {
					t.Fatalf("%s in clique %q must not mount the snapshot-control volume before the pod-create webhook runs", engineName, clique.Name)
				}
			}
		}
	}
	assert.True(t, sawDecode, "test setup should produce the decode engine clique")
}

func TestGenerateGrovePodCliqueSet_WaitForCheckpointGatesPodCliqueScalingGroup(t *testing.T) {
	dgd := &v1alpha1.DynamoGraphDeployment{
		Name:      "test-dgd",
		Namespace: "test-ns",
		Spec: v1alpha1.DynamoGraphDeploymentSpec{
			BackendFramework: "vllm",
			Services: map[string]*v1alpha1.DynamoComponentDeploymentSharedSpec{
				"decode": {
					ComponentType: commonconsts.ComponentTypeDecode,
					Replicas:      new(int32(3)),
					Resources: &v1alpha1.Resources{
						Limits: &v1alpha1.ResourceItem{GPU: "1"},
					},
					Multinode: &v1alpha1.MultinodeSpec{NodeCount: 2},
					Checkpoint: &v1alpha1.ServiceCheckpointConfig{
						Enabled:       true,
						StartupPolicy: v1alpha1.CheckpointStartupPolicyWaitForCheckpoint,
					},
				},
			},
		},
	}

	converted := betaDGD(t, dgd)
	got, err := GenerateGrovePodCliqueSet(
		context.Background(),
		converted, nil,
		&configv1alpha1.OperatorConfiguration{Checkpoint: configv1alpha1.CheckpointConfiguration{Enabled: true}},
		&controller_common.RuntimeConfig{Gate: features.Gates{Checkpoint: true, DRA: true}},
		nil,
		nil,
		nil,
		nil,
		false,
		map[string]*checkpoint.CheckpointInfo{
			"decode": {
				Enabled:          true,
				AutomaticCapture: true,
				StartupPolicy:    v1alpha1.CheckpointStartupPolicyWaitForCheckpoint,
			},
		},
	)
	require.NoError(t, err)

	require.Len(t, got.Spec.Template.PodCliqueScalingGroupConfigs, 1)
	pcsg := got.Spec.Template.PodCliqueScalingGroupConfigs[0]
	require.NotNil(t, pcsg.Replicas)
	assert.EqualValues(t, 0, *pcsg.Replicas)
	require.NotNil(t, pcsg.MinAvailable)
	assert.EqualValues(t, 1, *pcsg.MinAvailable)
	for _, clique := range got.Spec.Template.Cliques {
		if strings.Contains(clique.Name, "gms") {
			continue
		}
		assert.EqualValues(t, 0, clique.Spec.Replicas, "clique %q should be gated", clique.Name)
		require.NotNil(t, clique.Spec.MinAvailable)
		assert.EqualValues(t, 1, *clique.Spec.MinAvailable, "clique %q should keep its configured minAvailable", clique.Name)
	}
}

func TestGenerateGrovePodCliqueSet_ComponentMinAvailable(t *testing.T) {
	tests := []struct {
		name             string
		service          *v1alpha1.DynamoComponentDeploymentSharedSpec
		wantClique       bool
		wantScalingGroup bool
		wantMinAvailable int32
	}{
		{
			name: "standalone pod clique",
			service: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: commonconsts.ComponentTypeWorker,
				Replicas:      new(int32(4)),
				MinAvailable:  new(int32(2)),
				Resources: &v1alpha1.Resources{
					Limits: &v1alpha1.ResourceItem{GPU: "1"},
				},
			},
			wantClique:       true,
			wantMinAvailable: int32(2),
		},
		{
			name: "standalone pod clique defaults minAvailable to 1",
			service: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: commonconsts.ComponentTypeWorker,
				Replicas:      new(int32(4)),
				Resources: &v1alpha1.Resources{
					Limits: &v1alpha1.ResourceItem{GPU: "1"},
				},
			},
			wantClique:       true,
			wantMinAvailable: int32(1),
		},
		{
			name: "pod clique scaling group",
			service: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: commonconsts.ComponentTypeWorker,
				Replicas:      new(int32(4)),
				MinAvailable:  new(int32(2)),
				Resources: &v1alpha1.Resources{
					Limits: &v1alpha1.ResourceItem{GPU: "1"},
				},
				Multinode: &v1alpha1.MultinodeSpec{NodeCount: 2},
			},
			wantScalingGroup: true,
			wantMinAvailable: int32(2),
		},
		{
			name: "pod clique scaling group defaults minAvailable to 1",
			service: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: commonconsts.ComponentTypeWorker,
				Replicas:      new(int32(4)),
				Resources: &v1alpha1.Resources{
					Limits: &v1alpha1.ResourceItem{GPU: "1"},
				},
				Multinode: &v1alpha1.MultinodeSpec{NodeCount: 2},
			},
			wantScalingGroup: true,
			wantMinAvailable: int32(1),
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			dgd := &v1alpha1.DynamoGraphDeployment{
				Name: "test-dgd", Namespace: "test-ns",
				Spec: v1alpha1.DynamoGraphDeploymentSpec{
					BackendFramework: "vllm",
					Services: map[string]*v1alpha1.DynamoComponentDeploymentSharedSpec{
						"worker": tt.service,
					},
				},
			}

			converted := betaDGD(t, dgd)
			got, err := GenerateGrovePodCliqueSet(
				context.Background(),
				converted, nil,
				&configv1alpha1.OperatorConfiguration{},
				&controller_common.RuntimeConfig{},
				nil, nil, nil, nil, false, nil,
			)
			require.NoError(t, err)
			require.NotNil(t, got)

			if tt.wantClique {
				require.Len(t, got.Spec.Template.Cliques, 1)
				require.NotNil(t, got.Spec.Template.Cliques[0].Spec.MinAvailable)
				assert.EqualValues(t, tt.wantMinAvailable, *got.Spec.Template.Cliques[0].Spec.MinAvailable)
			}
			if tt.wantScalingGroup {
				require.Len(t, got.Spec.Template.PodCliqueScalingGroupConfigs, 1)
				require.NotNil(t, got.Spec.Template.PodCliqueScalingGroupConfigs[0].MinAvailable)
				assert.EqualValues(t, tt.wantMinAvailable, *got.Spec.Template.PodCliqueScalingGroupConfigs[0].MinAvailable)
			}
		})
	}
}

// TestGenerateGrovePodCliqueSet_SingleNodeForceScalingGroup pins the
// experimental grove.forceScalingGroup opt-in: a single-node component
// renders as a PCSG whose replica count carries the horizontal scale, with a
// single one-pod engine PCLQ per PCSG replica.
func TestGenerateGrovePodCliqueSet_SingleNodeForceScalingGroup(t *testing.T) {
	dgd := &v1alpha1.DynamoGraphDeployment{
		Name: "test-dgd", Namespace: "test-ns",
		Spec: v1alpha1.DynamoGraphDeploymentSpec{
			BackendFramework: "vllm",
			Services: map[string]*v1alpha1.DynamoComponentDeploymentSharedSpec{
				"worker": {
					ComponentType: commonconsts.ComponentTypeWorker,
					Replicas:      new(int32(4)),
					MinAvailable:  new(int32(2)),
					Resources: &v1alpha1.Resources{
						Limits: &v1alpha1.ResourceItem{GPU: "1"},
					},
				},
			},
		},
	}

	// grove.forceScalingGroup is v1beta1-only, so set it after conversion.
	beta := betaDGD(t, dgd)
	require.Len(t, beta.Spec.Components, 1)
	beta.Spec.Components[0].Experimental = &v1beta1.ExperimentalSpec{
		Grove: &v1beta1.GroveSpec{ForceScalingGroup: new(true)},
	}

	got, err := GenerateGrovePodCliqueSet(
		t.Context(),
		beta, nil,
		&configv1alpha1.OperatorConfiguration{},
		&controller_common.RuntimeConfig{},
		nil, nil, nil, nil, false, nil,
	)
	require.NoError(t, err)
	require.NotNil(t, got)

	require.Len(t, got.Spec.Template.Cliques, 1)
	clique := got.Spec.Template.Cliques[0]
	assert.Equal(t, "worker", clique.Name)
	assert.EqualValues(t, 1, clique.Spec.Replicas, "engine PCLQ must hold exactly one pod per PCSG replica")
	require.NotNil(t, clique.Spec.MinAvailable)
	assert.EqualValues(t, 1, *clique.Spec.MinAvailable)

	require.Len(t, got.Spec.Template.PodCliqueScalingGroupConfigs, 1)
	pcsg := got.Spec.Template.PodCliqueScalingGroupConfigs[0]
	assert.Equal(t, "worker", pcsg.Name)
	assert.Equal(t, []string{"worker"}, pcsg.CliqueNames)
	require.NotNil(t, pcsg.Replicas)
	assert.EqualValues(t, 4, *pcsg.Replicas, "PCSG replicas must carry the component replica count")
	require.NotNil(t, pcsg.MinAvailable)
	assert.EqualValues(t, 2, *pcsg.MinAvailable)
}

// TestGenerateGrovePodCliqueSet_MinAvailable_FailoverShadowsAreRedundant pins
// the contract that per-rank engine cliques in an inter-pod failover cohort
// use MinAvailable=1 even when multinode (numberOfNodes > 1). Replicas here
// represent (primary + shadows) AT THAT RANK — redundant hot spares of each
// other, NOT NCCL peers. Gang-scheduling them (MinAvailable = Replicas) would
// require every shadow at every rank to be Ready before Grove considered the
// clique available, which defeats failover. See the minAvailable comment in
// renderClique for the full rationale.
func TestGenerateGrovePodCliqueSet_MinAvailable_FailoverShadowsAreRedundant(t *testing.T) {
	const numberOfNodes int32 = 2
	const numShadows int32 = 1
	const totalEnginePods = numShadows + 1 // primary + shadows per rank

	dgd := &v1alpha1.DynamoGraphDeployment{
		Name: "test-dgd", Namespace: "test-ns",
		Spec: v1alpha1.DynamoGraphDeploymentSpec{
			BackendFramework: "vllm",
			Services: map[string]*v1alpha1.DynamoComponentDeploymentSharedSpec{
				"decode": {
					ComponentType:    commonconsts.ComponentTypeDecode,
					Replicas:         new(int32(1)),
					Multinode:        &v1alpha1.MultinodeSpec{NodeCount: numberOfNodes},
					Resources:        &v1alpha1.Resources{Limits: &v1alpha1.ResourceItem{GPU: "1"}},
					GPUMemoryService: &v1alpha1.GPUMemoryServiceSpec{Enabled: true, Mode: v1alpha1.GMSModeInterPod},
					Failover:         &v1alpha1.FailoverSpec{Enabled: true, Mode: v1alpha1.GMSModeInterPod, NumShadows: numShadows},
				},
			},
		},
	}

	converted := betaDGD(t, dgd)
	got, err := GenerateGrovePodCliqueSet(
		context.Background(),
		converted, nil,
		&configv1alpha1.OperatorConfiguration{
			Discovery:      configv1alpha1.DiscoveryConfiguration{Backend: "kubernetes"},
			Infrastructure: configv1alpha1.InfrastructureConfiguration{ETCDAddress: "etcd-address", NATSAddress: "nats-address"},
		},
		&controller_common.RuntimeConfig{Gate: features.Gates{DRA: true}},
		nil, nil, nil, nil, false, nil,
	)
	require.NoError(t, err)
	require.NotNil(t, got)

	var sawEngineClique bool
	for _, clique := range got.Spec.Template.Cliques {
		require.NotNil(t, clique.Spec.MinAvailable, "clique %q has nil MinAvailable", clique.Name)
		if strings.Contains(clique.Name, "gms") {
			assert.EqualValues(t, 1, *clique.Spec.MinAvailable, "GMS clique %q MinAvailable", clique.Name)
			assert.EqualValues(t, 1, clique.Spec.Replicas, "GMS clique %q Replicas", clique.Name)
			continue
		}
		sawEngineClique = true
		assert.EqualValues(t, totalEnginePods, clique.Spec.Replicas,
			"multinode failover engine clique %q Replicas should be primary+shadows=%d", clique.Name, totalEnginePods)
		assert.EqualValues(t, 1, *clique.Spec.MinAvailable,
			"multinode failover engine clique %q MinAvailable must be 1 (shadows are redundant hot spares, NOT NCCL peers)", clique.Name)
	}
	assert.True(t, sawEngineClique, "test setup should produce at least one engine (non-GMS) clique")
}

func TestIsWorkerComponent(t *testing.T) {
	workers := []string{commonconsts.ComponentTypeWorker, commonconsts.ComponentTypePrefill, commonconsts.ComponentTypeDecode}
	nonWorkers := []string{commonconsts.ComponentTypeFrontend, commonconsts.ComponentTypePlanner, commonconsts.ComponentTypeEPP, "custom", ""}

	for _, ct := range workers {
		assert.True(t, IsWorkerComponent(ct), "%s should be a worker", ct)
	}
	for _, ct := range nonWorkers {
		assert.False(t, IsWorkerComponent(ct), "%s should not be a worker", ct)
	}
}

func TestRollingUpdateContext_InProgress(t *testing.T) {
	assert.False(t, RollingUpdateContext{}.InProgress())
	assert.False(t, RollingUpdateContext{NewWorkerHash: "abc"}.InProgress())
	assert.True(t, RollingUpdateContext{OldWorkerReplicaTargetsByComponent: map[string]int32{"w": 1}}.InProgress())
}

func TestGetDCDResourceName(t *testing.T) {
	dgd := &v1alpha1.DynamoGraphDeployment{
		Name: "my-dgd",
		Spec: v1alpha1.DynamoGraphDeploymentSpec{
			Services: map[string]*v1alpha1.DynamoComponentDeploymentSharedSpec{
				"prefill":  {ComponentType: commonconsts.ComponentTypePrefill},
				"decode":   {ComponentType: commonconsts.ComponentTypeDecode},
				"worker":   {ComponentType: commonconsts.ComponentTypeWorker},
				"frontend": {ComponentType: commonconsts.ComponentTypeFrontend},
			},
		},
	}

	beta := betaDGD(t, dgd)

	// Workers get hash suffix
	assert.Equal(t, "my-dgd-prefill-abc12345", GetDCDResourceName(beta, "prefill", "abc12345"))
	assert.Equal(t, "my-dgd-decode-abc12345", GetDCDResourceName(beta, "decode", "abc12345"))
	assert.Equal(t, "my-dgd-worker-abc12345", GetDCDResourceName(beta, "worker", "abc12345"))

	// Non-workers never get hash suffix
	assert.Equal(t, "my-dgd-frontend", GetDCDResourceName(beta, "frontend", "abc12345"))

	// Empty hash — workers don't get suffix
	assert.Equal(t, "my-dgd-prefill", GetDCDResourceName(beta, "prefill", ""))
}

func TestGenerateComponentIngressResources_NormalizeBackendServiceName(t *testing.T) {
	ingressSpec := IngressSpec{
		Enabled:               true,
		Host:                  "example",
		UseVirtualService:     true,
		VirtualServiceGateway: new("mesh/gateway"),
	}

	ingress := GenerateComponentIngress(context.Background(), "model.Qwen3-0.6B", "default", ingressSpec)
	require.Len(t, ingress.Spec.Rules, 1)
	require.NotNil(t, ingress.Spec.Rules[0].HTTP)
	require.Len(t, ingress.Spec.Rules[0].HTTP.Paths, 1)
	require.NotNil(t, ingress.Spec.Rules[0].HTTP.Paths[0].Backend.Service)
	assert.Equal(t, "model-qwen3-0-6b", ingress.Name)
	assert.Equal(t, "model-qwen3-0-6b", ingress.Spec.Rules[0].HTTP.Paths[0].Backend.Service.Name)

	virtualService := GenerateComponentVirtualService(context.Background(), "model.Qwen3-0.6B", "default", ingressSpec)
	require.Len(t, virtualService.Spec.Http, 1)
	require.Len(t, virtualService.Spec.Http[0].Route, 1)
	require.NotNil(t, virtualService.Spec.Http[0].Route[0].Destination)
	assert.Equal(t, "model-qwen3-0-6b", virtualService.Name)
	assert.Equal(t, "model-qwen3-0-6b", virtualService.Spec.Http[0].Route[0].Destination.Host)
}

func TestApplyDynDeploymentConfig_FallsBackToFrontendConfigKeyForRenamedFrontend(t *testing.T) {
	dcd := &v1beta1.DynamoComponentDeployment{
		Name: "router", Namespace: "default",
		Spec: v1beta1.DynamoComponentDeploymentSpec{
			BackendFramework: "vllm",
			DynamoComponentDeploymentSharedSpec: v1beta1.DynamoComponentDeploymentSharedSpec{
				ComponentName: "router",
				ComponentType: v1beta1.ComponentTypeFrontend,
				PodTemplate: &corev1.PodTemplateSpec{
					Spec: corev1.PodSpec{
						Containers: []corev1.Container{
							{
								Name: commonconsts.MainContainerName,
								Env: []corev1.EnvVar{
									{
										Name:  commonconsts.DynamoDeploymentConfigEnvVar,
										Value: `{"Frontend":{"ServiceArgs":{"Resources":{"CPU":"2","Memory":"2Gi","GPU":"1"}}}}`,
									},
								},
							},
						},
					},
				},
			},
		},
	}

	require.NoError(t, applyDynDeploymentConfig(dcd))

	main := GetMainContainer(&dcd.Spec.DynamoComponentDeploymentSharedSpec)
	require.NotNil(t, main)
	assert.Equal(t, resource.MustParse("2"), main.Resources.Requests[corev1.ResourceCPU])
	assert.Equal(t, resource.MustParse("2Gi"), main.Resources.Requests[corev1.ResourceMemory])
	assert.Equal(t, resource.MustParse("1"), main.Resources.Requests[corev1.ResourceName(commonconsts.KubeResourceGPUNvidia)])
}

func TestApplyDynDeploymentConfig_RolePodTemplates(t *testing.T) {
	roleTemplate := func(cpu, workers string) *corev1.PodTemplateSpec {
		return &corev1.PodTemplateSpec{Spec: corev1.PodSpec{Containers: []corev1.Container{{
			Name: commonconsts.MainContainerName,
			Env: []corev1.EnvVar{{
				Name:  commonconsts.DynamoDeploymentConfigEnvVar,
				Value: fmt.Sprintf(`{"decode":{"ServiceArgs":{"Workers":%s,"Resources":{"CPU":"%s"}}}}`, workers, cpu),
			}},
		}}}}
	}
	dcd := &v1beta1.DynamoComponentDeployment{
		Spec: v1beta1.DynamoComponentDeploymentSpec{
			DynamoComponentDeploymentSharedSpec: v1beta1.DynamoComponentDeploymentSharedSpec{
				ComponentName: "decode",
				ComponentType: v1beta1.ComponentTypeDecode,
				Roles: []v1beta1.ComponentRoleSpec{
					{Name: v1beta1.ComponentRoleLeader, PodTemplate: roleTemplate("2", "4")},
					{Name: v1beta1.ComponentRoleWorker, PodTemplate: roleTemplate("3", "4")},
				},
			},
		},
	}

	require.NoError(t, applyDynDeploymentConfig(dcd))
	require.NotNil(t, dcd.Spec.Replicas)
	assert.Equal(t, int32(4), *dcd.Spec.Replicas)
	for roleIndex, expectedCPU := range []string{"2", "3"} {
		main := dcd.Spec.Roles[roleIndex].PodTemplate.Spec.Containers[0]
		assert.Equal(t, resource.MustParse(expectedCPU), main.Resources.Requests[corev1.ResourceCPU])
		assert.Equal(t, resource.MustParse(expectedCPU), main.Resources.Limits[corev1.ResourceCPU])
	}

	dcd.Spec.Replicas = nil
	dcd.Spec.Roles[1].PodTemplate = roleTemplate("3", "5")
	err := applyDynDeploymentConfig(dcd)
	require.ErrorContains(t, err, "conflicting worker counts 4 and 5")
}

func TestGenerateSingleDCD_RollingUpdateContext(t *testing.T) {
	dgd := &v1alpha1.DynamoGraphDeployment{
		Name: "my-dgd", Namespace: "ns",
		Spec: v1alpha1.DynamoGraphDeploymentSpec{
			Services: map[string]*v1alpha1.DynamoComponentDeploymentSharedSpec{
				"prefill":  {ComponentType: commonconsts.ComponentTypePrefill, Replicas: new(int32(4))},
				"frontend": {ComponentType: commonconsts.ComponentTypeFrontend, Replicas: new(int32(1))},
			},
		},
	}

	ruCtx := RollingUpdateContext{
		NewWorkerHash:                      "aabb1122",
		OldWorkerReplicaTargetsByComponent: map[string]int32{"prefill": 2},
		NewWorkerReplicaTargetsByComponent: map[string]int32{"prefill": 2},
	}

	converted := betaDGD(t, dgd)
	dcds, err := GenerateDynamoComponentsDeployments(converted, &RestartState{}, nil, ruCtx)
	assert.NoError(t, err)

	// Worker DCD: hash suffix in name, hash label, replica override
	prefillDCD := dcds["prefill"]
	assert.Equal(t, "my-dgd-prefill-aabb1122", prefillDCD.Name)
	assert.Equal(t, "aabb1122", prefillDCD.Labels[commonconsts.KubeLabelDynamoWorkerHash])
	assert.Equal(t, int32(2), *prefillDCD.Spec.Replicas)

	// Non-worker DCD: no hash suffix, no hash label, original replicas
	frontendDCD := dcds["frontend"]
	assert.Equal(t, "my-dgd-frontend", frontendDCD.Name)
	assert.Empty(t, frontendDCD.Labels[commonconsts.KubeLabelDynamoWorkerHash])
	assert.Equal(t, int32(1), *frontendDCD.Spec.Replicas)
}

func TestGenerateDynamoComponentsDeploymentsDoesNotMutateParentDGD(t *testing.T) {
	dgd := &v1beta1.DynamoGraphDeployment{
		Name:      "my-dgd",
		Namespace: "ns",
		Annotations: map[string]string{
			commonconsts.KubeAnnotationVLLMDistributedExecutorBackend: "ray",
		},
		Spec: v1beta1.DynamoGraphDeploymentSpec{
			Annotations: map[string]string{"dgd-annotation": "value"},
			Labels:      map[string]string{"dgd-label": "value"},
			Env:         []corev1.EnvVar{{Name: "GLOBAL_ENV", Value: "from-dgd"}},
			Components: []v1beta1.DynamoComponentDeploymentSharedSpec{
				{
					ComponentName: "prefill",
					ComponentType: v1beta1.ComponentTypePrefill,
					PodTemplate: &corev1.PodTemplateSpec{
						Annotations: map[string]string{"component-annotation": "value"},
						Labels:      map[string]string{"component-label": "value"},
						Spec: corev1.PodSpec{
							Containers: []corev1.Container{
								{
									Name: commonconsts.MainContainerName,
									Env:  []corev1.EnvVar{{Name: "COMPONENT_ENV", Value: "from-component"}},
								},
							},
						},
					},
				},
			},
		},
	}
	original := dgd.DeepCopy()

	dcds, err := GenerateDynamoComponentsDeployments(
		dgd,
		&RestartState{},
		map[string]string{"prefill": "2026-05-12T13:00:00Z"},
		RollingUpdateContext{
			NewWorkerHash:                      "aabb1122",
			OldWorkerReplicaTargetsByComponent: map[string]int32{"prefill": 1},
			NewWorkerReplicaTargetsByComponent: map[string]int32{"prefill": 2},
		},
	)
	require.NoError(t, err)
	require.Empty(t, cmp.Diff(original, dgd))

	prefillDCD := dcds["prefill"]
	require.NotNil(t, prefillDCD)
	assert.Equal(t, "aabb1122", GetPodTemplateLabels(&prefillDCD.Spec.DynamoComponentDeploymentSharedSpec)[commonconsts.KubeLabelDynamoWorkerHash])
}

func TestGenerateDynamoComponentsDeploymentsAddsWorkerClassForEPP(t *testing.T) {
	dgd := &v1beta1.DynamoGraphDeployment{
		Name: "my-dgd", Namespace: "ns",
		Spec: v1beta1.DynamoGraphDeploymentSpec{
			Components: []v1beta1.DynamoComponentDeploymentSharedSpec{
				{ComponentName: "epp", ComponentType: v1beta1.ComponentTypeEPP},
				{ComponentName: "prefill", ComponentType: v1beta1.ComponentTypePrefill},
			},
		},
	}

	dcds, err := GenerateDynamoComponentsDeployments(dgd, &RestartState{}, nil, RollingUpdateContext{NewWorkerHash: "aabb1122"})
	require.NoError(t, err)

	prefillDCD := dcds["prefill"]
	require.NotNil(t, prefillDCD)
	assert.Equal(t, commonconsts.ComponentClassWorker, prefillDCD.Labels[commonconsts.KubeLabelDynamoComponentClass])
	assert.Equal(t, commonconsts.ComponentClassWorker, GetPodTemplateLabels(&prefillDCD.Spec.DynamoComponentDeploymentSharedSpec)[commonconsts.KubeLabelDynamoComponentClass])
}

func TestGenerateDynamoComponentsDeployments_InferBackendFrameworkForGeneratedDCDs(t *testing.T) {
	dgd := &v1alpha1.DynamoGraphDeployment{
		Name: "my-dgd", Namespace: "ns",
		Spec: v1alpha1.DynamoGraphDeploymentSpec{
			Services: map[string]*v1alpha1.DynamoComponentDeploymentSharedSpec{
				"frontend": {
					ComponentType: commonconsts.ComponentTypeFrontend,
					Replicas:      new(int32(1)),
				},
				"decode": {
					ComponentType:    commonconsts.ComponentTypeWorker,
					SubComponentType: commonconsts.ComponentTypeDecode,
					Replicas:         new(int32(1)),
					ExtraPodSpec: &v1alpha1.ExtraPodSpec{
						MainContainer: &corev1.Container{
							Command: []string{"python3"},
							Args:    []string{"-m", "dynamo.vllm", "--model", "Qwen/Qwen3-0.6B"},
							Env: []corev1.EnvVar{
								{Name: "MY_NEW_ENV", Value: "enabled"},
							},
						},
					},
				},
			},
		},
	}

	converted := betaDGD(t, dgd)
	dcds, err := GenerateDynamoComponentsDeployments(converted, &RestartState{}, nil, RollingUpdateContext{NewWorkerHash: "2dad72b9"})
	require.NoError(t, err)

	assert.Equal(t, string(BackendFrameworkVLLM), dcds["decode"].Spec.BackendFramework)
	assert.Equal(t, string(BackendFrameworkVLLM), dcds["frontend"].Spec.BackendFramework)
}

func TestGenerateSingleDCD_NoRollingUpdate(t *testing.T) {
	dgd := &v1alpha1.DynamoGraphDeployment{
		Name: "my-dgd", Namespace: "ns",
		Spec: v1alpha1.DynamoGraphDeploymentSpec{
			Services: map[string]*v1alpha1.DynamoComponentDeploymentSharedSpec{
				"worker": {ComponentType: commonconsts.ComponentTypeWorker, Replicas: new(int32(3))},
			},
		},
	}

	converted := betaDGD(t, dgd)
	dcds, err := GenerateDynamoComponentsDeployments(converted, &RestartState{}, nil, RollingUpdateContext{})
	assert.NoError(t, err)

	dcd := dcds["worker"]
	assert.Equal(t, "my-dgd-worker", dcd.Name)
	assert.Empty(t, dcd.Labels[commonconsts.KubeLabelDynamoWorkerHash])
	assert.Equal(t, int32(3), *dcd.Spec.Replicas)
}

// TestGenerateSingleDCD_RollingUpdateZeroReplicas verifies that when
// NewWorkerReplicas is explicitly 0 (maxSurge=0, first reconcile), the new DCD
// is created with 0 replicas instead of falling through to the desired count.
func TestGenerateSingleDCD_RollingUpdateZeroReplicas(t *testing.T) {
	dgd := &v1alpha1.DynamoGraphDeployment{
		Name: "my-dgd", Namespace: "ns",
		Spec: v1alpha1.DynamoGraphDeploymentSpec{
			Services: map[string]*v1alpha1.DynamoComponentDeploymentSharedSpec{
				"decode": {ComponentType: commonconsts.ComponentTypeDecode, Replicas: new(int32(4))},
			},
		},
	}

	ruCtx := RollingUpdateContext{
		NewWorkerHash:                      "aabb1122",
		OldWorkerReplicaTargetsByComponent: map[string]int32{"decode": 3},
		NewWorkerReplicaTargetsByComponent: map[string]int32{"decode": 0},
	}

	converted := betaDGD(t, dgd)
	dcds, err := GenerateDynamoComponentsDeployments(converted, &RestartState{}, nil, ruCtx)
	assert.NoError(t, err)

	decodeDCD := dcds["decode"]
	assert.Equal(t, "my-dgd-decode-aabb1122", decodeDCD.Name)
	assert.Equal(t, int32(0), *decodeDCD.Spec.Replicas,
		"new DCD must respect NewWorkerReplicas=0, not fall through to desired=4")
}

func TestGenerateComponentContext_WorkerHashSuffix(t *testing.T) {
	// Worker with hash label gets WorkerHashSuffix
	component := &v1alpha1.DynamoComponentDeploymentSharedSpec{
		ComponentType: commonconsts.ComponentTypeWorker,
		Labels:        map[string]string{commonconsts.KubeLabelDynamoWorkerHash: "abc123"},
	}
	compCtx, err := generateComponentContext(betaComponent(t, component), "dgd", "ns", 1, DiscoveryContext{Backend: "kubernetes", Mode: configv1alpha1.KubeDiscoveryModePod}, configv1alpha1.InfrastructureConfiguration{}, "", false)
	require.NoError(t, err)
	assert.Equal(t, "abc123", compCtx.WorkerHashSuffix)

	// Worker without hash label
	component2 := &v1alpha1.DynamoComponentDeploymentSharedSpec{
		ComponentType: commonconsts.ComponentTypeWorker,
	}
	compCtx2, err := generateComponentContext(betaComponent(t, component2), "dgd", "ns", 1, DiscoveryContext{Backend: "kubernetes", Mode: configv1alpha1.KubeDiscoveryModePod}, configv1alpha1.InfrastructureConfiguration{}, "", false)
	require.NoError(t, err)
	assert.Empty(t, compCtx2.WorkerHashSuffix)

	// Legacy is the active suffix for DCD generations created before managed rolling updates.
	componentLegacy := &v1alpha1.DynamoComponentDeploymentSharedSpec{
		ComponentType: commonconsts.ComponentTypeWorker,
		Labels:        map[string]string{commonconsts.KubeLabelDynamoWorkerHash: commonconsts.LegacyWorkerHash},
	}
	compCtxLegacy, err := generateComponentContext(betaComponent(t, componentLegacy), "dgd", "ns", 1, DiscoveryContext{Backend: "kubernetes", Mode: configv1alpha1.KubeDiscoveryModePod}, configv1alpha1.InfrastructureConfiguration{}, "", false)
	require.NoError(t, err)
	assert.Equal(t, commonconsts.LegacyWorkerHash, compCtxLegacy.WorkerHashSuffix)

	// Frontend never gets WorkerHashSuffix, even with the label
	component3 := &v1alpha1.DynamoComponentDeploymentSharedSpec{
		ComponentType: commonconsts.ComponentTypeFrontend,
		Labels:        map[string]string{commonconsts.KubeLabelDynamoWorkerHash: "abc123"},
	}
	compCtx3, err := generateComponentContext(betaComponent(t, component3), "dgd", "ns", 1, DiscoveryContext{Backend: "kubernetes", Mode: configv1alpha1.KubeDiscoveryModePod}, configv1alpha1.InfrastructureConfiguration{}, "", false)
	require.NoError(t, err)
	assert.Empty(t, compCtx3.WorkerHashSuffix)
}

func TestGenerateComponentContext_RuntimeVersion(t *testing.T) {
	tests := []struct {
		name        string
		image       string
		override    string
		wantKnown   bool
		wantVersion string
		wantErr     string
	}{
		{
			name:        "semantic image tag",
			image:       "registry.example/runtime:1.4.0",
			wantKnown:   true,
			wantVersion: "1.4.0",
		},
		{
			name:        "override takes precedence",
			image:       "registry.example/runtime:latest",
			override:    "1.4.0",
			wantKnown:   true,
			wantVersion: "1.4.0",
		},
		{
			name:      "unknown legacy image",
			image:     "registry.example/runtime:latest",
			wantKnown: false,
		},
		{
			name:     "invalid explicit override",
			image:    "registry.example/runtime:1.5.0",
			override: "not-a-version",
			wantErr:  "resolve runtime version override",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			component := &v1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType:          commonconsts.ComponentTypeWorker,
				RuntimeVersionOverride: tt.override,
				ExtraPodSpec: &v1alpha1.ExtraPodSpec{
					MainContainer: &corev1.Container{
						Name:  commonconsts.MainContainerName,
						Image: tt.image,
					},
				},
			}
			ctx, err := generateComponentContext(
				betaComponent(t, component),
				"dgd",
				"ns",
				1,
				DiscoveryContext{Backend: "kubernetes", Mode: configv1alpha1.KubeDiscoveryModePod},
				configv1alpha1.InfrastructureConfiguration{},
				tt.image, false,
			)
			if tt.wantErr != "" {
				require.ErrorContains(t, err, tt.wantErr)
				return
			}
			require.NoError(t, err)
			assert.Equal(t, tt.wantKnown, ctx.RuntimeVersion != nil)
			if tt.wantKnown {
				assert.Equal(t, tt.wantVersion, ctx.RuntimeVersion.String())
			}
		})
	}
}

func TestWorkerDefaults_WorkerHashSuffixEnvVar(t *testing.T) {
	w := NewWorkerDefaults()

	// With suffix
	container, err := w.GetBaseContainer(ComponentContext{
		RuntimeContainerName: commonconsts.MainContainerName,
		DynamoNamespace:      "ns-dgd",
		ComponentType:        commonconsts.ComponentTypeWorker,
		WorkerHashSuffix:     "abc123",
	})
	assert.NoError(t, err)
	found := false
	for _, env := range container.Env {
		if env.Name == commonconsts.DynamoNamespaceWorkerSuffixEnvVar {
			assert.Equal(t, "abc123", env.Value)
			found = true
		}
	}
	assert.True(t, found, "DYN_NAMESPACE_WORKER_SUFFIX should be set")

	// Without suffix — env var should NOT be present
	container2, err := w.GetBaseContainer(ComponentContext{
		RuntimeContainerName: commonconsts.MainContainerName,
		DynamoNamespace:      "ns-dgd",
		ComponentType:        commonconsts.ComponentTypeWorker,
	})
	assert.NoError(t, err)
	for _, env := range container2.Env {
		assert.NotEqual(t, commonconsts.DynamoNamespaceWorkerSuffixEnvVar, env.Name,
			"DYN_NAMESPACE_WORKER_SUFFIX should not be set when suffix is empty")
	}
}

func TestFrontendDefaults_NamespacePrefixEnvVar(t *testing.T) {
	f := NewFrontendDefaults()
	container, err := f.GetBaseContainer(ComponentContext{
		RuntimeContainerName: commonconsts.MainContainerName,
		DynamoNamespace:      "myns-mydgd",
		ComponentType:        commonconsts.ComponentTypeFrontend,
	})
	assert.NoError(t, err)
	found := false
	for _, env := range container.Env {
		if env.Name == commonconsts.DynamoNamespacePrefixEnvVar {
			assert.Equal(t, "myns-mydgd", env.Value)
			found = true
		}
	}
	assert.True(t, found, "DYN_NAMESPACE_PREFIX should be set on frontend")
}

func TestBaseComponentDefaults_ContainerNameOnlyInContainerDiscoveryMode(t *testing.T) {
	w := NewWorkerDefaults()

	podModeContainer, err := w.GetBaseContainer(ComponentContext{
		RuntimeContainerName: commonconsts.MainContainerName,
		DynamoNamespace:      "ns-dgd",
		ComponentType:        commonconsts.ComponentTypeWorker,
		Discovery: DiscoveryContext{
			Backend: configv1alpha1.DiscoveryBackendKubernetes,
			Mode:    configv1alpha1.KubeDiscoveryModePod,
		},
	})
	require.NoError(t, err)
	podModeEnv := envVarsToMap(podModeContainer.Env)
	assert.NotContains(t, podModeEnv, "CONTAINER_NAME")
	assert.NotContains(t, podModeEnv, "DYN_KUBE_DISCOVERY_MODE")

	containerModeContainer, err := w.GetBaseContainer(ComponentContext{
		RuntimeContainerName: commonconsts.MainContainerName,
		DynamoNamespace:      "ns-dgd",
		ComponentType:        commonconsts.ComponentTypeWorker,
		Discovery: DiscoveryContext{
			Backend: configv1alpha1.DiscoveryBackendKubernetes,
			Mode:    configv1alpha1.KubeDiscoveryModeContainer,
		},
	})
	require.NoError(t, err)
	containerModeEnv := envVarsToMap(containerModeContainer.Env)
	assert.Equal(t, commonconsts.MainContainerName, containerModeEnv["CONTAINER_NAME"])
	assert.Equal(t, string(configv1alpha1.KubeDiscoveryModeContainer), containerModeEnv["DYN_KUBE_DISCOVERY_MODE"])
}

func envVarsToMap(envs []corev1.EnvVar) map[string]string {
	out := make(map[string]string, len(envs))
	for _, env := range envs {
		out[env.Name] = env.Value
	}
	return out
}

func TestFrontendSidecarRuntimeDefaults(t *testing.T) {
	for _, mode := range []string{"pod", "container"} {
		t.Run(mode, func(t *testing.T) {
			t.Log("Configure a worker in main with a separately named frontend and no native Dynamo sidecar")
			natsOverride := corev1.EnvVar{Name: "NATS_SERVER", ValueFrom: &corev1.EnvVarSource{
				SecretKeyRef: &corev1.SecretKeySelector{Name: "nats", Key: "url"},
			}}
			config := &configv1alpha1.OperatorConfiguration{Infrastructure: configv1alpha1.InfrastructureConfiguration{
				NATSAddress: "nats://nats:4222", ETCDAddress: "etcd:2379",
				ModelExpressURL: "http://model-express:8000", PrometheusEndpoint: "http://prometheus:9090",
				TCPTLSCertPath: "/certs/tls.crt", NATSTLSCAPath: "/certs/ca.crt",
			}}
			component := &v1beta1.DynamoComponentDeploymentSharedSpec{
				ComponentName: "worker", ComponentType: v1beta1.ComponentTypeWorker,
				FrontendSidecar: new("router"),
				PodTemplate: &corev1.PodTemplateSpec{
					Annotations: map[string]string{
						commonconsts.KubeAnnotationDynamoKubeDiscoveryMode: mode,
					},
					Spec: corev1.PodSpec{Containers: []corev1.Container{
						{Name: "main", Image: "worker:1.5.0", Env: []corev1.EnvVar{natsOverride, {Name: "DYN_TCP_TLS_CERT_PATH", Value: "/worker/tls.crt"}}},
						{Name: "router", Image: "frontend:1.5.0"},
					}},
				},
			}

			t.Log("Render both runtime containers through the production PodSpec path")
			pod, err := GenerateBasePodSpec(component, BackendFrameworkVLLM, &mockSecretsRetriever{},
				"test-dgd", "test-ns", RoleMain, 1, config,
				commonconsts.MultinodeDeploymentTypeGrove, "worker", nil, staticContainerGPUCount(0))
			require.NoError(t, err)
			require.Len(t, pod.Containers, 2)

			t.Log("Verify infrastructure defaults, user overrides, and mode-specific discovery identities")
			for _, container := range pod.Containers {
				env := envVarsToMap(container.Env)
				assert.Equal(t, "etcd:2379", env["ETCD_ENDPOINTS"])
				assert.Equal(t, "http://model-express:8000", env["MODEL_EXPRESS_URL"])
				assert.Equal(t, "http://prometheus:9090", env["PROMETHEUS_ENDPOINT"])
				assert.Equal(t, "/certs/ca.crt", env["NATS_TLS_CA_CERT_PATH"])
				if container.Name == "main" {
					assert.Contains(t, container.Env, natsOverride)
					assert.Equal(t, "/worker/tls.crt", env["DYN_TCP_TLS_CERT_PATH"])
				} else {
					assert.Equal(t, "nats://nats:4222", env["NATS_SERVER"])
					assert.Equal(t, "/certs/tls.crt", env["DYN_TCP_TLS_CERT_PATH"])
				}
				if mode == "container" {
					assert.Equal(t, container.Name, env["CONTAINER_NAME"])
					assert.Equal(t, mode, env["DYN_KUBE_DISCOVERY_MODE"])
				} else {
					assert.NotContains(t, env, "CONTAINER_NAME")
					assert.NotContains(t, env, "DYN_KUBE_DISCOVERY_MODE")
				}
			}
		})
	}
}

func assertFrontendSidecarArgv(t *testing.T, sidecar corev1.Container, wantCommand, wantArgs []string) {
	t.Helper()
	if wantCommand != nil {
		t.Log("Check that an authored sidecar command keeps exactly its authored args")
		assert.Equal(t, wantCommand, sidecar.Command, "sidecar command")
		assert.Equal(t, wantArgs, sidecar.Args, "sidecar args")
		return
	}
	if wantArgs != nil {
		assert.Equal(t, wantArgs, sidecar.Args, "sidecar args")
	}
	assert.Equal(t, []string{"python3"}, sidecar.Command, "sidecar command should be python3")
}

func TestGenerateBasePodSpec_FrontendSidecar(t *testing.T) {
	secretsRetriever := &mockSecretsRetriever{}
	controllerConfig := &configv1alpha1.OperatorConfiguration{
		MPI: configv1alpha1.MPIConfiguration{SSHSecretName: "mpi-ssh-secret"},
	}

	envFromSecret := "hf-token-secret"

	tests := []struct {
		name                    string
		component               *v1alpha1.DynamoComponentDeploymentSharedSpec
		parentDGDName           string
		namespace               string
		backendFramework        BackendFramework
		numberOfNodes           int32
		wantSidecarCount        int
		wantSidecarName         string
		wantSidecarImage        string
		wantSidecarArgs         []string
		wantSidecarCommand      []string
		wantSidecarEnvVars      map[string]string
		wantSidecarEnvFrom      int
		wantSidecarProbes       bool
		wantSidecarStartupProbe *corev1.Probe
		wantSidecarPorts        bool
		wantSidecarMounts       []corev1.VolumeMount
		wantSidecarMountsAbsent []string
		wantWorkerMounts        []corev1.VolumeMount
		wantUniqueVolumes       map[string]int
		wantErr                 bool
	}{
		{
			name: "worker without frontendSidecar has no sidecar",
			component: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: commonconsts.ComponentTypeWorker,
			},
			parentDGDName:    "test-dgd",
			namespace:        "test-ns",
			wantSidecarCount: 1, // only main container
		},
		{
			name: "worker with unversioned frontendSidecar keeps legacy startup probes",
			component: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType:          commonconsts.ComponentTypeWorker,
				RuntimeVersionOverride: "1.6.0",
				FrontendSidecar: &v1alpha1.FrontendSidecarSpec{
					Image: "my-frontend:latest",
					Args:  []string{"-m", "dynamo.frontend", "--router-mode", "direct"},
				},
			},
			parentDGDName:    "test-dgd",
			namespace:        "test-ns",
			wantSidecarCount: 2,
			wantSidecarName:  commonconsts.FrontendSidecarContainerName,
			wantSidecarImage: "my-frontend:latest",
			wantSidecarArgs:  []string{"-m", "dynamo.frontend", "--router-mode", "direct"},
			wantSidecarEnvVars: map[string]string{
				"DYN_NAMESPACE":                "test-ns-test-dgd",
				"DYN_COMPONENT":                commonconsts.ComponentTypeFrontend,
				"DYN_DISCOVERY_BACKEND":        "kubernetes",
				"DYN_HTTP_PORT":                fmt.Sprintf("%d", commonconsts.DynamoServicePort),
				"DYN_PARENT_DGD_K8S_NAME":      "test-dgd",
				"DYN_PARENT_DGD_K8S_NAMESPACE": "test-ns",
			},
			wantSidecarProbes: true,
			wantSidecarPorts:  true,
		},
		{
			name: "frontendSidecar uses its runtime 1.6.0 startup allowance",
			component: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType:          commonconsts.ComponentTypeWorker,
				Annotations:            map[string]string{commonconsts.KubeAnnotationDynamoOperatorOriginVersion: "1.7.0"},
				RuntimeVersionOverride: "1.5.0",
				FrontendSidecar:        &v1alpha1.FrontendSidecarSpec{Image: "my-frontend:1.6.0"},
			},
			parentDGDName: "test-dgd", namespace: "test-ns",
			wantSidecarCount:  2,
			wantSidecarName:   commonconsts.FrontendSidecarContainerName,
			wantSidecarImage:  "my-frontend:1.6.0",
			wantSidecarProbes: true, wantSidecarPorts: true,
			wantSidecarStartupProbe: &corev1.Probe{
				HTTPGet: &corev1.HTTPGetAction{
					Path: "/live", Port: intstr.FromString("http"),
				},
				PeriodSeconds: 10, TimeoutSeconds: 1, FailureThreshold: 30,
			},
		},
		{
			name: "frontendSidecar with envFromSecret",
			component: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: commonconsts.ComponentTypeWorker,
				FrontendSidecar: &v1alpha1.FrontendSidecarSpec{
					Image:         "my-frontend:latest",
					EnvFromSecret: &envFromSecret,
				},
			},
			parentDGDName:      "test-dgd",
			namespace:          "test-ns",
			wantSidecarCount:   2,
			wantSidecarName:    commonconsts.FrontendSidecarContainerName,
			wantSidecarImage:   "my-frontend:latest",
			wantSidecarArgs:    []string{"-m", "dynamo.frontend"},
			wantSidecarEnvFrom: 1,
			wantSidecarProbes:  true,
			wantSidecarPorts:   true,
		},
		{
			name: "frontendSidecar with authored command and no args",
			component: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType:   commonconsts.ComponentTypeWorker,
				FrontendSidecar: &v1alpha1.FrontendSidecarSpec{Image: "my-frontend:latest"},
				ExtraPodSpec: &v1alpha1.ExtraPodSpec{PodSpec: &corev1.PodSpec{Containers: []corev1.Container{{
					Name:    commonconsts.FrontendSidecarContainerName,
					Image:   "my-frontend:latest",
					Command: []string{"python3", "-m", "dynamo.frontend"},
				}}}},
			},
			parentDGDName:      "test-dgd",
			namespace:          "test-ns",
			wantSidecarCount:   2,
			wantSidecarName:    commonconsts.FrontendSidecarContainerName,
			wantSidecarImage:   "my-frontend:latest",
			wantSidecarCommand: []string{"python3", "-m", "dynamo.frontend"},
			wantSidecarArgs:    nil,
			wantSidecarProbes:  true,
			wantSidecarPorts:   true,
		},
		{
			name: "frontendSidecar with custom env vars",
			component: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: commonconsts.ComponentTypeWorker,
				FrontendSidecar: &v1alpha1.FrontendSidecarSpec{
					Image: "my-frontend:latest",
					Envs: []corev1.EnvVar{
						{Name: "CUSTOM_VAR", Value: "custom_value"},
					},
				},
			},
			parentDGDName:    "test-dgd",
			namespace:        "test-ns",
			wantSidecarCount: 2,
			wantSidecarName:  commonconsts.FrontendSidecarContainerName,
			wantSidecarImage: "my-frontend:latest",
			wantSidecarEnvVars: map[string]string{
				"CUSTOM_VAR": "custom_value",
			},
			wantSidecarProbes: true,
			wantSidecarPorts:  true,
		},
		{
			name: "frontendSidecar inherits worker PVC volume mount",
			component: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: commonconsts.ComponentTypeWorker,
				VolumeMounts: []v1alpha1.VolumeMount{
					{Name: "model-cache", MountPoint: "/opt/models"},
				},
				SharedMemory: &v1alpha1.SharedMemorySpec{Disabled: true},
				FrontendSidecar: &v1alpha1.FrontendSidecarSpec{
					Image: "my-frontend:latest",
				},
			},
			parentDGDName:    "test-dgd",
			namespace:        "test-ns",
			wantSidecarCount: 2,
			wantSidecarName:  commonconsts.FrontendSidecarContainerName,
			wantSidecarImage: "my-frontend:latest",
			wantSidecarMounts: []corev1.VolumeMount{
				{Name: "model-cache", MountPath: "/opt/models"},
			},
			wantUniqueVolumes: map[string]int{"model-cache": 1},
			wantSidecarProbes: true,
			wantSidecarPorts:  true,
		},
		{
			name: "frontendSidecar inherits user PVC mounts but not shared memory",
			component: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: commonconsts.ComponentTypeWorker,
				VolumeMounts: []v1alpha1.VolumeMount{
					{Name: "model-cache", MountPoint: "/opt/models"},
					{Name: "extra-data", MountPoint: "/mnt/data"},
				},
				FrontendSidecar: &v1alpha1.FrontendSidecarSpec{
					Image: "my-frontend:latest",
				},
			},
			parentDGDName:    "test-dgd",
			namespace:        "test-ns",
			wantSidecarCount: 2,
			wantSidecarName:  commonconsts.FrontendSidecarContainerName,
			wantSidecarImage: "my-frontend:latest",
			wantSidecarMounts: []corev1.VolumeMount{
				{Name: "model-cache", MountPath: "/opt/models"},
				{Name: "extra-data", MountPath: "/mnt/data"},
			},
			wantSidecarMountsAbsent: []string{commonconsts.KubeValueNameSharedMemory},
			wantUniqueVolumes: map[string]int{
				"model-cache":                          1,
				"extra-data":                           1,
				commonconsts.KubeValueNameSharedMemory: 1,
			},
			wantSidecarProbes: true,
			wantSidecarPorts:  true,
		},
		{
			// TRT-LLM multinode injects the /ssh-pk MPI secret onto the worker.
			// The sidecar must not inherit it; only user-declared mounts propagate.
			name: "frontendSidecar does not inherit TRT-LLM multinode SSH mount",
			component: &v1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: commonconsts.ComponentTypeWorker,
				VolumeMounts: []v1alpha1.VolumeMount{
					{Name: "model-cache", MountPoint: "/opt/models"},
				},
				FrontendSidecar: &v1alpha1.FrontendSidecarSpec{
					Image: "my-frontend:latest",
				},
			},
			parentDGDName:    "test-dgd",
			namespace:        "test-ns",
			backendFramework: BackendFrameworkTRTLLM,
			numberOfNodes:    2,
			wantSidecarCount: 2,
			wantSidecarName:  commonconsts.FrontendSidecarContainerName,
			wantSidecarImage: "my-frontend:latest",
			wantSidecarMounts: []corev1.VolumeMount{
				{Name: "model-cache", MountPath: "/opt/models"},
			},
			wantSidecarMountsAbsent: []string{"mpi-ssh-secret", commonconsts.KubeValueNameSharedMemory},
			wantWorkerMounts: []corev1.VolumeMount{
				{Name: "model-cache", MountPath: "/opt/models"},
				{Name: "mpi-ssh-secret", MountPath: "/ssh-pk"},
			},
			wantSidecarProbes: true,
			wantSidecarPorts:  true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			backendFramework := tt.backendFramework
			if backendFramework == "" {
				backendFramework = BackendFrameworkVLLM
			}
			numberOfNodes := tt.numberOfNodes
			if numberOfNodes == 0 {
				numberOfNodes = 1
			}
			role := RoleMain
			if numberOfNodes > 1 {
				role = RoleLeader
			}
			podSpec, err := GenerateBasePodSpec(
				betaComponent(t, tt.component),
				backendFramework,
				secretsRetriever,
				tt.parentDGDName,
				tt.namespace,
				role,
				numberOfNodes,
				controllerConfig,
				commonconsts.MultinodeDeploymentTypeGrove,
				"test-service",
				nil,                        // deployerOverride
				staticContainerGPUCount(0), // containerGPUs
			)

			if (err != nil) != tt.wantErr {
				t.Errorf("GenerateBasePodSpec() error = %v, wantErr %v", err, tt.wantErr)
				return
			}
			if tt.wantErr {
				return
			}

			assert.Equal(t, tt.wantSidecarCount, len(podSpec.Containers),
				"expected %d containers, got %d", tt.wantSidecarCount, len(podSpec.Containers))

			if tt.wantSidecarCount <= 1 {
				return
			}

			// The frontend sidecar is the last container
			sidecar := podSpec.Containers[len(podSpec.Containers)-1]

			t.Log("Check that the frontend sidecar uses its own image version for its startup probe")
			assert.Equal(t, tt.wantSidecarStartupProbe, sidecar.StartupProbe)

			assert.Equal(t, tt.wantSidecarName, sidecar.Name, "sidecar container name")
			assert.Equal(t, tt.wantSidecarImage, sidecar.Image, "sidecar container image")

			assertFrontendSidecarArgv(t, sidecar, tt.wantSidecarCommand, tt.wantSidecarArgs)

			if tt.wantSidecarEnvVars != nil {
				envVars := make(map[string]string)
				for _, env := range sidecar.Env {
					envVars[env.Name] = env.Value
				}
				for k, v := range tt.wantSidecarEnvVars {
					assert.Equal(t, v, envVars[k], "sidecar env var %s", k)
				}
			}

			if tt.wantSidecarEnvFrom > 0 {
				assert.Equal(t, tt.wantSidecarEnvFrom, len(sidecar.EnvFrom), "sidecar envFrom count")
				assert.Equal(t, envFromSecret, sidecar.EnvFrom[0].SecretRef.Name, "sidecar envFromSecret name")
			}

			if tt.wantSidecarProbes {
				assert.NotNil(t, sidecar.LivenessProbe, "sidecar should have liveness probe")
				assert.NotNil(t, sidecar.ReadinessProbe, "sidecar should have readiness probe")
				assert.Equal(t, "/live", sidecar.LivenessProbe.HTTPGet.Path)
				assert.Equal(t, "/health", sidecar.ReadinessProbe.HTTPGet.Path)
			}

			if tt.wantSidecarPorts {
				assert.NotEmpty(t, sidecar.Ports, "sidecar should have ports")
				assert.Equal(t, int32(commonconsts.DynamoServicePort), sidecar.Ports[0].ContainerPort)
			}

			// Verify POD_NAME/POD_NAMESPACE/POD_UID are set via downward API
			hasDownwardAPI := map[string]bool{"POD_NAME": false, "POD_NAMESPACE": false, "POD_UID": false}
			for _, env := range sidecar.Env {
				if _, ok := hasDownwardAPI[env.Name]; ok && env.ValueFrom != nil && env.ValueFrom.FieldRef != nil {
					hasDownwardAPI[env.Name] = true
				}
			}
			for name, found := range hasDownwardAPI {
				assert.True(t, found, "sidecar should have downward API env var %s", name)
			}

			// Verify the sidecar's volume mounts match the expected set exactly.
			// The frontend base container ships with no mounts, so sidecar.VolumeMounts
			// should equal wantSidecarMounts element-for-element.
			if tt.wantSidecarMounts != nil {
				assert.ElementsMatch(t, tt.wantSidecarMounts, sidecar.VolumeMounts, "sidecar volume mounts")
			}

			// Verify the sidecar did NOT inherit mounts that belong only to the worker
			// (shared memory, backend-injected secrets like TRT-LLM's /ssh-pk, etc.).
			for _, absentName := range tt.wantSidecarMountsAbsent {
				for _, got := range sidecar.VolumeMounts {
					assert.NotEqual(t, absentName, got.Name,
						"sidecar must not inherit worker-only mount %s", absentName)
				}
			}

			// Verify the worker container still has its expected mounts — propagation
			// must not strip anything off the worker.
			if len(tt.wantWorkerMounts) > 0 {
				worker := podSpec.Containers[0]
				for _, want := range tt.wantWorkerMounts {
					found := false
					for _, got := range worker.VolumeMounts {
						if got.Name == want.Name && got.MountPath == want.MountPath {
							found = true
							break
						}
					}
					assert.True(t, found, "worker should have volume mount %s at %s", want.Name, want.MountPath)
				}
			}

			// Verify pod-level volume counts exactly match the expected set
			// (catches duplicates as well as unexpected extra volumes).
			if tt.wantUniqueVolumes != nil {
				counts := make(map[string]int)
				for _, v := range podSpec.Volumes {
					counts[v.Name]++
				}
				assert.Equal(t, tt.wantUniqueVolumes, counts, "pod volume counts")
			}
		})
	}
}

func TestPropagateDGDAnnotations(t *testing.T) {
	tests := []struct {
		name               string
		dgdAnnotations     map[string]string
		serviceAnnotations map[string]string
		expectedAnnotation map[string]string
	}{
		{
			name: "DGD annotation propagates to empty service annotations",
			dgdAnnotations: map[string]string{
				commonconsts.KubeAnnotationVLLMDistributedExecutorBackend: "ray",
			},
			serviceAnnotations: nil,
			expectedAnnotation: map[string]string{
				commonconsts.KubeAnnotationVLLMDistributedExecutorBackend: "ray",
			},
		},
		{
			name: "service-level annotation takes precedence over DGD",
			dgdAnnotations: map[string]string{
				commonconsts.KubeAnnotationVLLMDistributedExecutorBackend: "ray",
			},
			serviceAnnotations: map[string]string{
				commonconsts.KubeAnnotationVLLMDistributedExecutorBackend: "mp",
			},
			expectedAnnotation: map[string]string{
				commonconsts.KubeAnnotationVLLMDistributedExecutorBackend: "mp",
			},
		},
		{
			name:               "no DGD annotation, no service annotation",
			dgdAnnotations:     nil,
			serviceAnnotations: nil,
			expectedAnnotation: nil,
		},
		{
			name: "origin version also propagates",
			dgdAnnotations: map[string]string{
				commonconsts.KubeAnnotationDynamoOperatorOriginVersion: "1.0.0",
			},
			serviceAnnotations: nil,
			expectedAnnotation: map[string]string{
				commonconsts.KubeAnnotationDynamoOperatorOriginVersion: "1.0.0",
			},
		},
		{
			name: "DGD origin version overrides conflicting service annotation",
			dgdAnnotations: map[string]string{
				commonconsts.KubeAnnotationDynamoOperatorOriginVersion: "1.6.0",
			},
			serviceAnnotations: map[string]string{
				commonconsts.KubeAnnotationDynamoOperatorOriginVersion: "1.5.0",
			},
			expectedAnnotation: map[string]string{
				commonconsts.KubeAnnotationDynamoOperatorOriginVersion: "1.6.0",
			},
		},
		{
			name:           "missing DGD origin removes service origin",
			dgdAnnotations: nil,
			serviceAnnotations: map[string]string{
				commonconsts.KubeAnnotationDynamoOperatorOriginVersion: "1.6.0",
			},
			expectedAnnotation: nil,
		},
		{
			name: "unrelated DGD annotations are not propagated",
			dgdAnnotations: map[string]string{
				"some-other-annotation": "value",
			},
			serviceAnnotations: nil,
			expectedAnnotation: nil,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			component := &v1alpha1.DynamoComponentDeploymentSharedSpec{
				Annotations: tt.serviceAnnotations,
			}
			betaComponent := betaComponent(t, component)
			propagateDGDAnnotations(tt.dgdAnnotations, betaComponent)
			annotations := GetPodTemplateAnnotations(betaComponent)

			if tt.expectedAnnotation == nil {
				assert.True(t, len(annotations) == 0 || annotations == nil,
					"expected no annotations, got %v", annotations)
			} else {
				for k, v := range tt.expectedAnnotation {
					assert.Equal(t, v, annotations[k], "annotation %s mismatch", k)
				}
			}
		})
	}
}

func TestPropagateDGDSpecMetadata(t *testing.T) {
	tests := []struct {
		name                string
		dgdAnnotations      map[string]string
		dgdLabels           map[string]string
		serviceAnnotations  map[string]string
		serviceLabels       map[string]string
		expectedAnnotations map[string]string
		expectedLabels      map[string]string
	}{
		{
			name:                "nil metadata is a no-op",
			dgdAnnotations:      nil,
			dgdLabels:           nil,
			serviceAnnotations:  map[string]string{"existing": "value"},
			expectedAnnotations: map[string]string{"existing": "value"},
			expectedLabels:      nil,
		},
		{
			name:                "annotations and labels propagate to empty component",
			dgdAnnotations:      map[string]string{"team/cost-center": "abc"},
			dgdLabels:           map[string]string{"env": "prod"},
			expectedAnnotations: map[string]string{"team/cost-center": "abc"},
			expectedLabels:      map[string]string{"env": "prod"},
		},
		{
			name:                "service-level annotations take precedence",
			dgdAnnotations:      map[string]string{"shared": "from-dgd", "dgd-only": "val"},
			serviceAnnotations:  map[string]string{"shared": "from-service"},
			expectedAnnotations: map[string]string{"shared": "from-service", "dgd-only": "val"},
		},
		{
			name:           "service-level labels take precedence",
			dgdLabels:      map[string]string{"shared": "from-dgd", "dgd-only": "val"},
			serviceLabels:  map[string]string{"shared": "from-service"},
			expectedLabels: map[string]string{"shared": "from-service", "dgd-only": "val"},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			component := &v1alpha1.DynamoComponentDeploymentSharedSpec{
				Annotations: tt.serviceAnnotations,
				Labels:      tt.serviceLabels,
			}
			betaComponent := betaComponent(t, component)
			dgd := &v1beta1.DynamoGraphDeployment{
				Spec: v1beta1.DynamoGraphDeploymentSpec{
					Annotations: tt.dgdAnnotations,
					Labels:      tt.dgdLabels,
				},
			}
			propagateDGDSpecMetadata(dgd, betaComponent)
			annotations := GetPodTemplateAnnotations(betaComponent)
			labels := GetPodTemplateLabels(betaComponent)

			if tt.expectedAnnotations == nil {
				assert.True(t, len(annotations) == 0 || annotations == nil,
					"expected no annotations, got %v", annotations)
			} else {
				assert.Equal(t, tt.expectedAnnotations, annotations)
			}
			if tt.expectedLabels == nil {
				assert.True(t, len(labels) == 0 || labels == nil,
					"expected no labels, got %v", labels)
			} else {
				assert.Equal(t, tt.expectedLabels, labels)
			}
		})
	}
}

func TestApplyDGDTemplateDefaultsPreservesAlphaServiceMetadataPrecedence(t *testing.T) {
	t.Log("Convert a merged v1alpha1 DGD with conflicting DGD and service discovery annotations")
	alpha := &v1alpha1.DynamoGraphDeployment{
		Annotations: map[string]string{
			commonconsts.KubeAnnotationDynamoDiscoveryBackend: "etcd",
		},
		Spec: v1alpha1.DynamoGraphDeploymentSpec{
			Services: map[string]*v1alpha1.DynamoComponentDeploymentSharedSpec{
				"Frontend": {
					ComponentType: "frontend",
					Annotations: map[string]string{
						commonconsts.KubeAnnotationDynamoDiscoveryBackend: "kubernetes",
					},
				},
			},
		},
	}
	beta := &v1beta1.DynamoGraphDeployment{}
	require.NoError(t, alpha.ConvertTo(beta))
	component := beta.GetComponentByName("Frontend")
	require.NotNil(t, component)

	t.Log("Apply DGD defaults to the converted component")
	applyDGDTemplateDefaults(component, beta, nil, false)

	t.Log("Verify runtime pod generation consumes the service-level discovery override")
	podSpec, err := GenerateBasePodSpec(
		component,
		BackendFrameworkSGLang,
		&mockSecretsRetriever{},
		"test-deployment",
		"default",
		RoleMain,
		1,
		&configv1alpha1.OperatorConfiguration{
			Discovery: configv1alpha1.DiscoveryConfiguration{Backend: configv1alpha1.DiscoveryBackendEtcd},
		},
		commonconsts.MultinodeDeploymentTypeGrove,
		"Frontend",
		nil,
		staticContainerGPUCount(0),
	)
	require.NoError(t, err)
	assert.Contains(t, podSpec.Containers[0].Env, corev1.EnvVar{
		Name:  commonconsts.DynamoDiscoveryBackendEnvVar,
		Value: "kubernetes",
	})
}

func TestGenerateGrovePodCliqueSet_SpecMetadataPropagation(t *testing.T) {
	dgd := &v1alpha1.DynamoGraphDeployment{
		Name:      "test-dgd",
		Namespace: "ns",
		Spec: v1alpha1.DynamoGraphDeploymentSpec{
			Annotations: map[string]string{"team/cost-center": "abc"},
			Labels:      map[string]string{"env": "prod"},
			Services: map[string]*v1alpha1.DynamoComponentDeploymentSharedSpec{
				"worker": {
					ComponentType: commonconsts.ComponentTypeWorker,
					Replicas:      new(int32(1)),
					Annotations:   map[string]string{"team/cost-center": "svc-override"},
				},
			},
		},
	}

	converted := betaDGD(t, dgd)
	pcs, err := GenerateGrovePodCliqueSet(context.Background(), converted, nil, &configv1alpha1.OperatorConfiguration{}, &controller_common.RuntimeConfig{}, nil, nil, nil, nil, false, nil)
	require.NoError(t, err)

	// PCS object-level metadata
	assert.Equal(t, "abc", pcs.Annotations["team/cost-center"])
	assert.Equal(t, "prod", pcs.Labels["env"])

	// Clique-level: service annotation takes precedence
	require.Len(t, pcs.Spec.Template.Cliques, 1)
	clique := pcs.Spec.Template.Cliques[0]
	assert.Equal(t, "svc-override", clique.Annotations["team/cost-center"],
		"service-level annotation should take precedence over spec.metadata")
}

func TestGenerateGrovePodCliqueSet_MetadataVolcanoQueuePropagation(t *testing.T) {
	tests := []struct {
		name                string
		metadataAnnotations map[string]string
		specAnnotations     map[string]string
		runtimeConfig       *controller_common.RuntimeConfig
		expectedQueue       string
		expectQueue         bool
	}{
		{
			name: "dynamo metadata annotation maps to grove annotation",
			metadataAnnotations: map[string]string{
				commonconsts.KubeAnnotationVolcanoQueue: "qa-volcano-e2e",
			},
			runtimeConfig: &controller_common.RuntimeConfig{
				Gate: features.Gates{Grove: true, VolcanoScheduler: true},
			},
			expectedQueue: "qa-volcano-e2e",
			expectQueue:   true,
		},
		{
			name: "dynamo metadata annotation is trimmed and takes precedence over spec annotation",
			metadataAnnotations: map[string]string{
				commonconsts.KubeAnnotationVolcanoQueue: " metadata-queue ",
			},
			specAnnotations: map[string]string{
				commonconsts.GroveAnnotationVolcanoQueue: "spec-queue",
			},
			runtimeConfig: &controller_common.RuntimeConfig{
				Gate: features.Gates{Grove: true, VolcanoScheduler: true},
			},
			expectedQueue: "metadata-queue",
			expectQueue:   true,
		},
		{
			name: "whitespace-only metadata annotation does not override spec annotation",
			metadataAnnotations: map[string]string{
				commonconsts.KubeAnnotationVolcanoQueue: " \t ",
			},
			specAnnotations: map[string]string{
				commonconsts.GroveAnnotationVolcanoQueue: "spec-queue",
			},
			runtimeConfig: &controller_common.RuntimeConfig{
				Gate: features.Gates{Grove: true, VolcanoScheduler: true},
			},
			expectedQueue: "spec-queue",
			expectQueue:   true,
		},
		{
			name: "whitespace-only metadata annotation is ignored",
			metadataAnnotations: map[string]string{
				commonconsts.KubeAnnotationVolcanoQueue: " \t ",
			},
			runtimeConfig: &controller_common.RuntimeConfig{
				Gate: features.Gates{Grove: true, VolcanoScheduler: true},
			},
			expectQueue: false,
		},
		{
			name: "grove spec annotation remains a direct pass-through",
			specAnnotations: map[string]string{
				commonconsts.GroveAnnotationVolcanoQueue: "spec-queue",
			},
			runtimeConfig: &controller_common.RuntimeConfig{
				Gate: features.Gates{Grove: true, VolcanoScheduler: true},
			},
			expectedQueue: "spec-queue",
			expectQueue:   true,
		},
		{
			name: "metadata annotation is ignored when volcano scheduler integration is disabled",
			metadataAnnotations: map[string]string{
				commonconsts.KubeAnnotationVolcanoQueue: "qa-volcano-e2e",
			},
			runtimeConfig: &controller_common.RuntimeConfig{
				Gate: features.Gates{Grove: true},
			},
			expectQueue: false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			dgd := &v1alpha1.DynamoGraphDeployment{
				Name:        "test-dgd",
				Namespace:   "ns",
				Annotations: tt.metadataAnnotations,
				Spec: v1alpha1.DynamoGraphDeploymentSpec{
					Annotations: tt.specAnnotations,
					Services: map[string]*v1alpha1.DynamoComponentDeploymentSharedSpec{
						"worker": {
							ComponentType: commonconsts.ComponentTypeWorker,
							Replicas:      new(int32(1)),
						},
					},
				},
			}

			converted := betaDGD(t, dgd)
			pcs, err := GenerateGrovePodCliqueSet(context.Background(), converted, nil, &configv1alpha1.OperatorConfiguration{}, tt.runtimeConfig, nil, nil, nil, nil, false, nil)
			require.NoError(t, err)
			require.NotNil(t, pcs)
			if tt.expectQueue {
				require.NotNil(t, pcs.Annotations)
				assert.Equal(t, tt.expectedQueue, pcs.Annotations[commonconsts.GroveAnnotationVolcanoQueue])
				return
			}
			assert.NotContains(t, pcs.Annotations, commonconsts.GroveAnnotationVolcanoQueue)
		})
	}
}

func TestGenerateGrovePodCliqueSet_VolcanoSchedulerInjection(t *testing.T) {
	dgd := &v1alpha1.DynamoGraphDeployment{
		Name:      "test-dgd",
		Namespace: "ns",
		Annotations: map[string]string{
			commonconsts.KubeAnnotationVolcanoQueue: "gpu-training",
		},
		Spec: v1alpha1.DynamoGraphDeploymentSpec{
			Services: map[string]*v1alpha1.DynamoComponentDeploymentSharedSpec{
				"worker": {
					ComponentType: commonconsts.ComponentTypeWorker,
					Replicas:      new(int32(1)),
				},
			},
		},
	}

	converted := betaDGD(t, dgd)
	pcs, err := GenerateGrovePodCliqueSet(
		context.Background(),
		converted, nil,
		&configv1alpha1.OperatorConfiguration{},
		&controller_common.RuntimeConfig{Gate: features.Gates{Grove: true, VolcanoScheduler: true}},
		nil,
		nil,
		nil,
		nil,
		false,
		nil,
	)
	require.NoError(t, err)
	require.Len(t, pcs.Spec.Template.Cliques, 1)
	assert.Equal(t, "gpu-training", pcs.Annotations[commonconsts.GroveAnnotationVolcanoQueue])
	assert.Equal(t, commonconsts.VolcanoSchedulerName, pcs.Spec.Template.Cliques[0].Spec.PodSpec.SchedulerName)
}

func TestGenerateGrovePodCliqueSet_SchedulerIntegrationMutualExclusion(t *testing.T) {
	dgd := &v1alpha1.DynamoGraphDeployment{
		Name:      "test-dgd",
		Namespace: "ns",
		Spec: v1alpha1.DynamoGraphDeploymentSpec{
			Services: map[string]*v1alpha1.DynamoComponentDeploymentSharedSpec{
				"worker": {
					ComponentType: commonconsts.ComponentTypeWorker,
					Replicas:      new(int32(1)),
				},
			},
		},
	}

	converted := betaDGD(t, dgd)
	_, err := GenerateGrovePodCliqueSet(
		context.Background(),
		converted, nil,
		&configv1alpha1.OperatorConfiguration{},
		&controller_common.RuntimeConfig{Gate: features.Gates{Grove: true, KaiScheduler: true, VolcanoScheduler: true}},
		nil,
		nil,
		nil,
		nil,
		false,
		nil,
	)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "kai-scheduler and volcano scheduler integrations cannot both be enabled")
}

func TestGenerateGrovePodCliqueSet_PriorityClassName(t *testing.T) {
	dgd := &v1alpha1.DynamoGraphDeployment{
		Name:      "test-dgd",
		Namespace: "ns",
		Spec: v1alpha1.DynamoGraphDeploymentSpec{
			PriorityClassName: "high-priority",
			Services: map[string]*v1alpha1.DynamoComponentDeploymentSharedSpec{
				"worker": {
					ComponentType: commonconsts.ComponentTypeWorker,
					Replicas:      new(int32(1)),
				},
			},
		},
	}

	converted := betaDGD(t, dgd)
	pcs, err := GenerateGrovePodCliqueSet(context.Background(), converted, nil, &configv1alpha1.OperatorConfiguration{}, &controller_common.RuntimeConfig{}, nil, nil, nil, nil, false, nil)
	require.NoError(t, err)

	assert.Equal(t, "high-priority", pcs.Spec.Template.PriorityClassName)
}

func TestGenerateDynamoComponentsDeployments_SpecMetadataPropagation(t *testing.T) {
	dgd := &v1alpha1.DynamoGraphDeployment{
		Name:      "test-dgd",
		Namespace: "ns",
		Spec: v1alpha1.DynamoGraphDeploymentSpec{
			Annotations: map[string]string{"team/cost-center": "abc", "shared": "dgd"},
			Labels:      map[string]string{"env": "prod", "shared-label": "dgd"},
			Services: map[string]*v1alpha1.DynamoComponentDeploymentSharedSpec{
				"frontend": {
					ComponentType: commonconsts.ComponentTypeFrontend,
					Replicas:      new(int32(1)),
					Annotations:   map[string]string{"shared": "svc"},
					Labels:        map[string]string{"shared-label": "svc", "svc-only": "val"},
				},
			},
		},
	}

	converted := betaDGD(t, dgd)
	dcds, err := GenerateDynamoComponentsDeployments(converted, nil, nil, RollingUpdateContext{})
	require.NoError(t, err)

	dcd := dcds["frontend"]
	require.NotNil(t, dcd)
	annotations := GetPodTemplateAnnotations(&dcd.Spec.DynamoComponentDeploymentSharedSpec)
	labels := GetPodTemplateLabels(&dcd.Spec.DynamoComponentDeploymentSharedSpec)

	// Annotations: service-level takes precedence over DGD-level
	assert.Equal(t, "abc", annotations["team/cost-center"])
	assert.Equal(t, "svc", annotations["shared"],
		"service-level annotation should take precedence over DGD annotation")

	// Labels: service-level survives and takes precedence over DGD-level
	assert.Equal(t, "svc", labels["shared-label"],
		"service-level label should take precedence over DGD label")
	assert.Equal(t, "val", labels["svc-only"],
		"service-only label should be preserved")
	assert.Equal(t, "prod", labels["env"],
		"DGD-level label should propagate when no service override")

	// Controller labels must always be present
	assert.Equal(t, "frontend", dcd.Labels[commonconsts.KubeLabelDynamoComponent])
	assert.Equal(t, dgd.Name, dcd.Labels[commonconsts.KubeLabelDynamoGraphDeploymentName])
}

func TestGenerateGrovePodCliqueSet_TopologyConstraints(t *testing.T) {
	secretsRetriever := &mockSecretsRetriever{}
	operatorConfig := &configv1alpha1.OperatorConfiguration{}

	tests := []struct {
		name              string
		deployment        *v1alpha1.DynamoGraphDeployment
		wantPCSTemplateTC *grovev1alpha1.TopologyConstraint
		wantCliqueTC      map[string]*grovev1alpha1.TopologyConstraint // clique name -> expected TC
		wantPCSGTC        map[string]*grovev1alpha1.TopologyConstraint // pcsg name -> expected TC
		wantPCSGCount     int
	}{
		{
			name: "no topology constraints - PCS has no TC, cliques have no TC",
			deployment: &v1alpha1.DynamoGraphDeployment{
				Name:      "test-deploy",
				Namespace: "default",
				Spec: v1alpha1.DynamoGraphDeploymentSpec{
					Services: map[string]*v1alpha1.DynamoComponentDeploymentSharedSpec{
						"Worker": {
							ComponentType: commonconsts.ComponentTypeWorker,
							Replicas:      new(int32(2)),
						},
					},
				},
			},
			wantPCSTemplateTC: nil,
			wantCliqueTC:      map[string]*grovev1alpha1.TopologyConstraint{"worker": nil},
			wantPCSGCount:     0,
		},
		{
			name: "single-node service with topology constraints - TC on PCS template and clique",
			deployment: &v1alpha1.DynamoGraphDeployment{
				Name:      "test-deploy",
				Namespace: "default",
				Spec: v1alpha1.DynamoGraphDeploymentSpec{
					TopologyConstraint: &v1alpha1.SpecTopologyConstraint{
						TopologyProfile: "test-topology",
						PackDomain:      v1alpha1.TopologyDomain("zone"),
					},
					Services: map[string]*v1alpha1.DynamoComponentDeploymentSharedSpec{
						"Worker": {
							ComponentType: commonconsts.ComponentTypeWorker,
							Replicas:      new(int32(2)),
							TopologyConstraint: &v1alpha1.TopologyConstraint{
								PackDomain: v1alpha1.TopologyDomain("rack"),
							},
						},
					},
				},
			},
			wantPCSTemplateTC: &grovev1alpha1.TopologyConstraint{
				TopologyName: "test-topology",
				Pack: &grovev1alpha1.TopologyPackConstraint{
					RequiredDomain: grovev1alpha1.TopologyDomain("zone"),
				},
			},
			wantCliqueTC: map[string]*grovev1alpha1.TopologyConstraint{
				"worker": {
					Pack: &grovev1alpha1.TopologyPackConstraint{
						RequiredDomain: grovev1alpha1.TopologyDomain("rack"),
					},
				},
			},
			wantPCSGCount: 0,
		},
		{
			name: "service-only topology constraint - topology name is explicit on clique",
			deployment: &v1alpha1.DynamoGraphDeployment{
				Name:      "test-deploy",
				Namespace: "default",
				Spec: v1alpha1.DynamoGraphDeploymentSpec{
					TopologyConstraint: &v1alpha1.SpecTopologyConstraint{
						TopologyProfile: "test-topology",
					},
					Services: map[string]*v1alpha1.DynamoComponentDeploymentSharedSpec{
						"Worker": {
							ComponentType: commonconsts.ComponentTypeWorker,
							Replicas:      new(int32(2)),
							TopologyConstraint: &v1alpha1.TopologyConstraint{
								PackDomain: v1alpha1.TopologyDomain("rack"),
							},
						},
					},
				},
			},
			wantPCSTemplateTC: nil,
			wantCliqueTC: map[string]*grovev1alpha1.TopologyConstraint{
				"worker": {
					TopologyName: "test-topology",
					Pack: &grovev1alpha1.TopologyPackConstraint{
						RequiredDomain: grovev1alpha1.TopologyDomain("rack"),
					},
				},
			},
			wantPCSGCount: 0,
		},
		{
			name: "multinode service with topology constraints - TC on PCS template and PCSG, not clique",
			deployment: &v1alpha1.DynamoGraphDeployment{
				Name:      "test-deploy",
				Namespace: "default",
				Spec: v1alpha1.DynamoGraphDeploymentSpec{
					TopologyConstraint: &v1alpha1.SpecTopologyConstraint{
						TopologyProfile: "test-topology",
						PackDomain:      v1alpha1.TopologyDomain("zone"),
					},
					Services: map[string]*v1alpha1.DynamoComponentDeploymentSharedSpec{
						"Worker": {
							ComponentType: commonconsts.ComponentTypeWorker,
							Replicas:      new(int32(2)),
							Multinode: &v1alpha1.MultinodeSpec{
								NodeCount: 4,
							},
							TopologyConstraint: &v1alpha1.TopologyConstraint{
								PackDomain: v1alpha1.TopologyDomain("block"),
							},
						},
					},
				},
			},
			wantPCSTemplateTC: &grovev1alpha1.TopologyConstraint{
				TopologyName: "test-topology",
				Pack: &grovev1alpha1.TopologyPackConstraint{
					RequiredDomain: grovev1alpha1.TopologyDomain("zone"),
				},
			},
			wantCliqueTC: map[string]*grovev1alpha1.TopologyConstraint{
				"worker-ldr": nil,
				"worker-wkr": nil,
			},
			wantPCSGTC: map[string]*grovev1alpha1.TopologyConstraint{
				"worker": {
					Pack: &grovev1alpha1.TopologyPackConstraint{
						RequiredDomain: grovev1alpha1.TopologyDomain("block"),
					},
				},
			},
			wantPCSGCount: 1,
		},
		{
			name: "service-only multinode constraint - topology name is explicit on scaling group",
			deployment: &v1alpha1.DynamoGraphDeployment{
				Name:      "test-deploy",
				Namespace: "default",
				Spec: v1alpha1.DynamoGraphDeploymentSpec{
					TopologyConstraint: &v1alpha1.SpecTopologyConstraint{
						TopologyProfile: "test-topology",
					},
					Services: map[string]*v1alpha1.DynamoComponentDeploymentSharedSpec{
						"Worker": {
							ComponentType: commonconsts.ComponentTypeWorker,
							Replicas:      new(int32(2)),
							Multinode: &v1alpha1.MultinodeSpec{
								NodeCount: 4,
							},
							TopologyConstraint: &v1alpha1.TopologyConstraint{
								PackDomain: v1alpha1.TopologyDomain("block"),
							},
						},
					},
				},
			},
			wantPCSTemplateTC: nil,
			wantCliqueTC: map[string]*grovev1alpha1.TopologyConstraint{
				"worker-ldr": nil,
				"worker-wkr": nil,
			},
			wantPCSGTC: map[string]*grovev1alpha1.TopologyConstraint{
				"worker": {
					TopologyName: "test-topology",
					Pack: &grovev1alpha1.TopologyPackConstraint{
						RequiredDomain: grovev1alpha1.TopologyDomain("block"),
					},
				},
			},
			wantPCSGCount: 1,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			converted := betaDGD(t, tt.deployment)
			pcs, err := GenerateGrovePodCliqueSet(
				context.Background(),
				converted, nil,
				operatorConfig,
				&controller_common.RuntimeConfig{},
				nil,
				secretsRetriever,
				&RestartState{},
				nil,
				false,
				nil,
			)
			assert.NoError(t, err)
			assert.NotNil(t, pcs)

			// Verify PCS template-level TopologyConstraint
			if tt.wantPCSTemplateTC == nil {
				assert.Nil(t, pcs.Spec.Template.TopologyConstraint, "expected PCS template TopologyConstraint to be nil")
			} else {
				assert.Equal(t, tt.wantPCSTemplateTC, pcs.Spec.Template.TopologyConstraint)
			}

			// Verify clique-level TopologyConstraints (exhaustive)
			assert.Equal(t, len(tt.wantCliqueTC), len(pcs.Spec.Template.Cliques), "clique count mismatch")
			actualCliqueNames := make(map[string]struct{}, len(pcs.Spec.Template.Cliques))
			for _, clique := range pcs.Spec.Template.Cliques {
				actualCliqueNames[clique.Name] = struct{}{}
				expectedTC, ok := tt.wantCliqueTC[clique.Name]
				if !ok {
					t.Errorf("unexpected clique %q in PCS", clique.Name)
					continue
				}
				if expectedTC == nil {
					assert.Nil(t, clique.TopologyConstraint, "clique %q: expected nil TopologyConstraint", clique.Name)
				} else {
					assert.Equal(t, expectedTC, clique.TopologyConstraint, "clique %q: topologyConstraint mismatch", clique.Name)
				}
			}
			for expectedName := range tt.wantCliqueTC {
				if _, found := actualCliqueNames[expectedName]; !found {
					t.Errorf("expected clique %q not found in PCS", expectedName)
				}
			}

			// Verify PCSG-level TopologyConstraints (exhaustive)
			assert.Equal(t, tt.wantPCSGCount, len(pcs.Spec.Template.PodCliqueScalingGroupConfigs), "PCSG count mismatch")
			actualPCSGNames := make(map[string]struct{}, len(pcs.Spec.Template.PodCliqueScalingGroupConfigs))
			for _, pcsg := range pcs.Spec.Template.PodCliqueScalingGroupConfigs {
				actualPCSGNames[pcsg.Name] = struct{}{}
				if tt.wantPCSGTC != nil {
					expectedTC, ok := tt.wantPCSGTC[pcsg.Name]
					if !ok {
						t.Errorf("unexpected PCSG %q in PCS", pcsg.Name)
						continue
					}
					if expectedTC == nil {
						assert.Nil(t, pcsg.TopologyConstraint, "PCSG %q: expected nil TopologyConstraint", pcsg.Name)
					} else {
						assert.Equal(t, expectedTC, pcsg.TopologyConstraint, "PCSG %q: topologyConstraint mismatch", pcsg.Name)
					}
				}
			}
			for expectedName := range tt.wantPCSGTC {
				if _, found := actualPCSGNames[expectedName]; !found {
					t.Errorf("expected PCSG %q not found in PCS", expectedName)
				}
			}
		})
	}
}

func TestPCSNameForDGD(t *testing.T) {
	singleNodeComponent := func(name string) v1beta1.DynamoComponentDeploymentSharedSpec {
		return v1beta1.DynamoComponentDeploymentSharedSpec{ComponentName: name}
	}
	multinodeComponent := func(name string) v1beta1.DynamoComponentDeploymentSharedSpec {
		return v1beta1.DynamoComponentDeploymentSharedSpec{
			ComponentName: name,
			Multinode:     &v1beta1.MultinodeSpec{NodeCount: 2},
		}
	}
	interPodGMSComponent := func(name string) v1beta1.DynamoComponentDeploymentSharedSpec {
		return v1beta1.DynamoComponentDeploymentSharedSpec{
			ComponentName: name,
			Experimental: &v1beta1.ExperimentalSpec{
				GPUMemoryService: &v1beta1.GPUMemoryServiceSpec{
					Mode: v1beta1.GMSModeInterPod,
				},
			},
		}
	}
	multinodeGMSComponent := interPodGMSComponent("decode")
	multinodeGMSComponent.Multinode = &v1beta1.MultinodeSpec{NodeCount: 11}

	tests := []struct {
		name       string
		dgdName    string
		components []v1beta1.DynamoComponentDeploymentSharedSpec
		want       string
		wantLen    int // 0 means check exact match via want; >0 means check length
	}{
		{
			name:    "single-node inter-pod GMS budgets the GMS clique name",
			dgdName: "deepseek-v32-fp4-trtllm-dgd1",
			components: []v1beta1.DynamoComponentDeploymentSharedSpec{
				singleNodeComponent("prefill"),
				interPodGMSComponent("decode"),
			},
			// decode GMS: PCSG=6, PCLQ=len("decode-gms-0")=12 → budget=18,
			// pcsBudget=45-18=27; dgdName is 28 chars → needs truncation to 27.
			wantLen: 27,
		},
		{
			name:    "short name with multinode passes through unchanged",
			dgdName: "my-dgd",
			components: []v1beta1.DynamoComponentDeploymentSharedSpec{
				multinodeComponent("prefill"),
				multinodeComponent("decode"),
			},
			want: "my-dgd",
		},
		{
			name:    "long name gets truncated with hash",
			dgdName: "deepseek-v32-fp4-trtllm-dgd1",
			components: []v1beta1.DynamoComponentDeploymentSharedSpec{
				multinodeComponent("prefill"),
				multinodeGMSComponent,
			},
			// decode multinode GMS: PCSG=6, PCLQ=len("decode-wkr-10")=13 → budget=19,
			// pcsBudget=45-19=26; dgdName is 28 chars → needs truncation to 26.
			wantLen: 26,
		},
		{
			name:    "deterministic - same input always produces same output",
			dgdName: "deepseek-v32-fp4-trtllm-dgd1",
			components: []v1beta1.DynamoComponentDeploymentSharedSpec{
				multinodeComponent("prefill"),
			},
			// Just verify determinism by calling twice
			wantLen: 27,
		},
		{
			name:    "old long vllm service names get truncated more aggressively",
			dgdName: "my-deployment-dgd",
			components: []v1beta1.DynamoComponentDeploymentSharedSpec{
				multinodeComponent("VllmPrefillWorker"),
			},
			// VllmPrefillWorker multinode: PCSG=17, PCLQ=17+1+3=21 → budget=38, pcsBudget=45-38=7
			// 7 < minPCSNameLength(8), so clamped to 8
			// The prefix "my-" ends in a hyphen and must be kept: this name is
			// valid, and trimming it would rename existing PodCliqueSets.
			want: "my--4793",
		},
		{
			name:       "empty components - no truncation needed",
			dgdName:    "my-dgd",
			components: nil,
			want:       "my-dgd",
		},
		{
			name:    "dotted name cut right after a dot drops the dot before the hash",
			dgdName: "qwen3-0-6b-vllm-production-east.cluster",
			components: []v1beta1.DynamoComponentDeploymentSharedSpec{
				singleNodeComponent("Frontend"),
				singleNodeComponent("decode"),
			},
			// Frontend budget=8, pcsBudget=45-8=37; prefix name[:32] ends in ".".
			// Without trimming the result is "...east.-82e3", an invalid subdomain.
			want: "qwen3-0-6b-vllm-production-east-82e3",
		},
		{
			name:    "dotted name cut right after a dot at the minimum budget",
			dgdName: "ab.my-deployment-dgd",
			components: []v1beta1.DynamoComponentDeploymentSharedSpec{
				multinodeComponent("VllmPrefillWorker"),
			},
			// pcsBudget clamped to 8, so the prefix is name[:3] = "ab.".
			want: "ab-a280",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			// Fixtures must be names the API server admits for a custom resource.
			if errs := validation.IsDNS1123Subdomain(tt.dgdName); len(errs) > 0 {
				t.Fatalf("fixture dgdName %q is not a DNS-1123 subdomain: %v", tt.dgdName, errs)
			}

			dgd := &v1beta1.DynamoGraphDeployment{
				Name: tt.dgdName,
				Spec: v1beta1.DynamoGraphDeploymentSpec{Components: tt.components},
			}
			got := PCSNameForDGD(dgd, nil)

			// The PodCliqueSet name must itself be a valid object name.
			if errs := validation.IsDNS1123Subdomain(got); len(errs) > 0 {
				t.Errorf("PCSNameForDGD() = %q is not a DNS-1123 subdomain: %v", got, errs)
			}

			if tt.want != "" {
				if got != tt.want {
					t.Errorf("PCSNameForDGD() = %q, want %q", got, tt.want)
				}
			}
			if tt.wantLen > 0 {
				if len(got) != tt.wantLen {
					t.Errorf("PCSNameForDGD() = %q (len %d), want len %d", got, len(got), tt.wantLen)
				}
			}

			// Verify determinism
			got2 := PCSNameForDGD(dgd, nil)
			if got != got2 {
				t.Errorf("PCSNameForDGD() not deterministic: %q != %q", got, got2)
			}

			// Verify the result actually fits within the Grove limit
			maxComponentBudget := 0
			for i := range tt.components {
				component := &tt.components[i]
				budget := ComponentNameBudget(component)
				if budget > maxComponentBudget {
					maxComponentBudget = budget
				}
			}
			combinedLength := len(got) + maxComponentBudget
			if combinedLength > commonconsts.MaxCombinedGroveResourceNameLength && len(got) > 8 {
				t.Errorf("PCSNameForDGD() result %q (len %d) + max component budget %d = %d, exceeds %d",
					got, len(got), maxComponentBudget, combinedLength, commonconsts.MaxCombinedGroveResourceNameLength)
			}
		})
	}
}

func TestGeneratePodSpecForComponent_KvTransferPolicyEnvVars(t *testing.T) {
	secretsRetriever := &mockSecretsRetriever{}
	controllerConfig := &configv1alpha1.OperatorConfiguration{}

	t.Run("worker gets required transfer policy env vars when experimental kvTransferPolicy is set", func(t *testing.T) {
		dgd := &v1beta1.DynamoGraphDeployment{
			Name: "test-dgd", Namespace: "default",
			Spec: v1beta1.DynamoGraphDeploymentSpec{
				BackendFramework: "vllm",
				Components: []v1beta1.DynamoComponentDeploymentSharedSpec{
					{ComponentName: "worker", ComponentType: v1beta1.ComponentTypeWorker},
				},
				Experimental: &v1beta1.DynamoGraphDeploymentExperimentalSpec{
					KvTransferPolicy: &v1beta1.KvTransferPolicy{
						LabelKey:    testTopologyLabelKey,
						Domain:      "zone",
						Enforcement: v1beta1.KvTransferEnforcementRequired,
					},
				},
			},
		}
		component := dgd.Spec.Components[0].DeepCopy()
		podSpec, err := GeneratePodSpecForComponent(
			component, BackendFrameworkVLLM, secretsRetriever, dgd, RoleMain, 1,
			controllerConfig, commonconsts.MultinodeDeploymentTypeGrove, "worker", nil, staticContainerGPUCount(0),
		)
		require.NoError(t, err)
		require.Len(t, podSpec.Containers, 1)

		envMap := envVarsToMap(podSpec.Containers[0].Env)
		assert.Equal(t, "zone", envMap[commonconsts.EnvKvTransferDomain],
			"worker should have DYN_KV_TRANSFER_DOMAIN")
		assert.Equal(t, "required", envMap[commonconsts.EnvKvTransferEnforcement],
			"worker should have DYN_KV_TRANSFER_ENFORCEMENT")
		assert.NotContains(t, envMap, commonconsts.EnvKvTransferPreferredWeight)
	})

	t.Run("worker gets preferred transfer policy env vars", func(t *testing.T) {
		dgd := &v1beta1.DynamoGraphDeployment{
			Name: "test-dgd", Namespace: "default",
			Spec: v1beta1.DynamoGraphDeploymentSpec{
				BackendFramework: "vllm",
				Components: []v1beta1.DynamoComponentDeploymentSharedSpec{
					{ComponentName: "worker", ComponentType: v1beta1.ComponentTypeWorker},
				},
				Experimental: &v1beta1.DynamoGraphDeploymentExperimentalSpec{
					KvTransferPolicy: &v1beta1.KvTransferPolicy{
						LabelKey:        "nvidia.com/rack",
						Domain:          "rack",
						Enforcement:     v1beta1.KvTransferEnforcementPreferred,
						PreferredWeight: ptr.To[float32](0.85),
					},
				},
			},
		}
		component := dgd.Spec.Components[0].DeepCopy()
		podSpec, err := GeneratePodSpecForComponent(
			component, BackendFrameworkVLLM, secretsRetriever, dgd, RoleMain, 1,
			controllerConfig, commonconsts.MultinodeDeploymentTypeGrove, "worker", nil, staticContainerGPUCount(0),
		)
		require.NoError(t, err)

		envMap := envVarsToMap(podSpec.Containers[0].Env)
		assert.Equal(t, "rack", envMap[commonconsts.EnvKvTransferDomain])
		assert.Equal(t, "preferred", envMap[commonconsts.EnvKvTransferEnforcement])
		assert.Equal(t, "0.85", envMap[commonconsts.EnvKvTransferPreferredWeight])
	})

	t.Run("worker policy env vars override user-supplied transfer and topology env vars", func(t *testing.T) {
		dgd := &v1beta1.DynamoGraphDeployment{
			Name: "test-dgd", Namespace: "default",
			Spec: v1beta1.DynamoGraphDeploymentSpec{
				BackendFramework: "vllm",
				Env: []corev1.EnvVar{
					{Name: commonconsts.EnvKvTransferPreferredWeight, Value: "1"},
					{Name: commonconsts.EnvTopologyEnabled, Value: "false"},
					{Name: "GLOBAL_ENV", Value: "global"},
				},
				Components: []v1beta1.DynamoComponentDeploymentSharedSpec{
					{
						ComponentName: "worker",
						ComponentType: v1beta1.ComponentTypeWorker,
						PodTemplate: &corev1.PodTemplateSpec{
							Spec: corev1.PodSpec{
								Containers: []corev1.Container{
									{
										Name: v1beta1.MainContainerName,
										Env: []corev1.EnvVar{
											{Name: commonconsts.EnvKvTransferDomain, Value: "wrong-domain"},
											{Name: commonconsts.EnvKvTransferEnforcement, Value: "preferred"},
											{Name: commonconsts.EnvTopologyMountPath, Value: "/tmp/wrong-topology"},
											{Name: "USER_ENV", Value: "user"},
										},
									},
								},
							},
						},
					},
				},
				Experimental: &v1beta1.DynamoGraphDeploymentExperimentalSpec{
					KvTransferPolicy: &v1beta1.KvTransferPolicy{
						LabelKey:    testTopologyLabelKey,
						Domain:      "zone",
						Enforcement: v1beta1.KvTransferEnforcementRequired,
					},
				},
			},
		}
		component := dgd.Spec.Components[0].DeepCopy()
		podSpec, err := GeneratePodSpecForComponent(
			component, BackendFrameworkVLLM, secretsRetriever, dgd, RoleMain, 1,
			controllerConfig, commonconsts.MultinodeDeploymentTypeGrove, "worker", nil, staticContainerGPUCount(0),
		)
		require.NoError(t, err)

		envMap := envVarsToMap(podSpec.Containers[0].Env)
		assert.Equal(t, "zone", envMap[commonconsts.EnvKvTransferDomain])
		assert.Equal(t, "required", envMap[commonconsts.EnvKvTransferEnforcement])
		assert.NotContains(t, envMap, commonconsts.EnvKvTransferPreferredWeight)
		assert.Equal(t, "true", envMap[commonconsts.EnvTopologyEnabled])
		assert.Equal(t, "/etc/dynamo/topology", envMap[commonconsts.EnvTopologyMountPath])
		assert.Equal(t, "global", envMap["GLOBAL_ENV"])
		assert.Equal(t, "user", envMap["USER_ENV"])
	})

	t.Run("frontend does NOT get transfer policy env vars", func(t *testing.T) {
		dgd := &v1beta1.DynamoGraphDeployment{
			Name: "test-dgd", Namespace: "default",
			Spec: v1beta1.DynamoGraphDeploymentSpec{
				BackendFramework: "vllm",
				Components: []v1beta1.DynamoComponentDeploymentSharedSpec{
					{ComponentName: "frontend", ComponentType: v1beta1.ComponentTypeFrontend},
				},
				Experimental: &v1beta1.DynamoGraphDeploymentExperimentalSpec{
					KvTransferPolicy: &v1beta1.KvTransferPolicy{
						LabelKey:    testTopologyLabelKey,
						Domain:      "zone",
						Enforcement: v1beta1.KvTransferEnforcementRequired,
					},
				},
			},
		}
		component := dgd.Spec.Components[0].DeepCopy()
		podSpec, err := GeneratePodSpecForComponent(
			component, BackendFrameworkSGLang, secretsRetriever, dgd, RoleMain, 1,
			controllerConfig, commonconsts.MultinodeDeploymentTypeGrove, "frontend", nil, staticContainerGPUCount(0),
		)
		require.NoError(t, err)

		envMap := envVarsToMap(podSpec.Containers[0].Env)
		assert.NotContains(t, envMap, commonconsts.EnvKvTransferDomain,
			"frontend should NOT have transfer policy env vars")
		assert.NotContains(t, envMap, commonconsts.EnvKvTransferEnforcement,
			"frontend should NOT have transfer policy env vars")
		assert.NotContains(t, envMap, commonconsts.EnvKvTransferPreferredWeight,
			"frontend should NOT have transfer policy env vars")
	})

	t.Run("worker without policy has no transfer policy env vars", func(t *testing.T) {
		dgd := &v1beta1.DynamoGraphDeployment{
			Name: "test-dgd", Namespace: "default",
			Spec: v1beta1.DynamoGraphDeploymentSpec{
				BackendFramework: "vllm",
				Components: []v1beta1.DynamoComponentDeploymentSharedSpec{
					{ComponentName: "worker", ComponentType: v1beta1.ComponentTypeWorker},
				},
			},
		}
		component := dgd.Spec.Components[0].DeepCopy()
		podSpec, err := GeneratePodSpecForComponent(
			component, BackendFrameworkVLLM, secretsRetriever, dgd, RoleMain, 1,
			controllerConfig, commonconsts.MultinodeDeploymentTypeGrove, "worker", nil, staticContainerGPUCount(0),
		)
		require.NoError(t, err)

		envMap := envVarsToMap(podSpec.Containers[0].Env)
		assert.NotContains(t, envMap, commonconsts.EnvKvTransferDomain,
			"worker without policy should not have transfer policy env vars")
		assert.NotContains(t, envMap, commonconsts.EnvKvTransferEnforcement,
			"worker without policy should not have transfer policy env vars")
		assert.NotContains(t, envMap, commonconsts.EnvKvTransferPreferredWeight,
			"worker without policy should not have transfer policy env vars")
	})

	t.Run("worker with experimental but without policy has no transfer policy env vars", func(t *testing.T) {
		dgd := &v1beta1.DynamoGraphDeployment{
			Name: "test-dgd", Namespace: "default",
			Spec: v1beta1.DynamoGraphDeploymentSpec{
				BackendFramework: "vllm",
				Components: []v1beta1.DynamoComponentDeploymentSharedSpec{
					{ComponentName: "worker", ComponentType: v1beta1.ComponentTypeWorker},
				},
				Experimental: &v1beta1.DynamoGraphDeploymentExperimentalSpec{},
			},
		}
		component := dgd.Spec.Components[0].DeepCopy()
		podSpec, err := GeneratePodSpecForComponent(
			component, BackendFrameworkVLLM, secretsRetriever, dgd, RoleMain, 1,
			controllerConfig, commonconsts.MultinodeDeploymentTypeGrove, "worker", nil, staticContainerGPUCount(0),
		)
		require.NoError(t, err)

		envMap := envVarsToMap(podSpec.Containers[0].Env)
		assert.NotContains(t, envMap, commonconsts.EnvKvTransferDomain,
			"worker without policy should not have transfer policy env vars")
		assert.NotContains(t, envMap, commonconsts.EnvKvTransferEnforcement,
			"worker without policy should not have transfer policy env vars")
		assert.NotContains(t, envMap, commonconsts.EnvKvTransferPreferredWeight,
			"worker without policy should not have transfer policy env vars")
	})

	t.Run("worker defaults enforcement to required when omitted", func(t *testing.T) {
		dgd := &v1beta1.DynamoGraphDeployment{
			Name: "test-dgd", Namespace: "default",
			Spec: v1beta1.DynamoGraphDeploymentSpec{
				BackendFramework: "vllm",
				Components: []v1beta1.DynamoComponentDeploymentSharedSpec{
					{ComponentName: "worker", ComponentType: v1beta1.ComponentTypeWorker},
				},
				Experimental: &v1beta1.DynamoGraphDeploymentExperimentalSpec{
					KvTransferPolicy: &v1beta1.KvTransferPolicy{
						LabelKey: testTopologyLabelKey,
						Domain:   "zone",
						// Enforcement omitted (zero value)
					},
				},
			},
		}
		component := dgd.Spec.Components[0].DeepCopy()
		podSpec, err := GeneratePodSpecForComponent(
			component, BackendFrameworkVLLM, secretsRetriever, dgd, RoleMain, 1,
			controllerConfig, commonconsts.MultinodeDeploymentTypeGrove, "worker", nil, staticContainerGPUCount(0),
		)
		require.NoError(t, err)

		envMap := envVarsToMap(podSpec.Containers[0].Env)
		assert.Equal(t, "required", envMap[commonconsts.EnvKvTransferEnforcement],
			"omitted enforcement should default to required")
	})
}

func TestGeneratePodSpecForComponent_WorkerTopologyEnvVars(t *testing.T) {
	secretsRetriever := &mockSecretsRetriever{}
	controllerConfig := &configv1alpha1.OperatorConfiguration{}

	t.Run("worker gets topology env vars and volume", func(t *testing.T) {
		dgd := &v1beta1.DynamoGraphDeployment{
			Name: "test-dgd", Namespace: "default",
			Spec: v1beta1.DynamoGraphDeploymentSpec{
				BackendFramework: "vllm",
				Components: []v1beta1.DynamoComponentDeploymentSharedSpec{
					{
						ComponentName: "worker",
						ComponentType: v1beta1.ComponentTypeWorker,
						PodTemplate: &corev1.PodTemplateSpec{
							Spec: corev1.PodSpec{
								Volumes: []corev1.Volume{
									{
										Name:     "topology-labels",
										EmptyDir: &corev1.EmptyDirVolumeSource{},
									},
									{
										Name:     "keep-me",
										EmptyDir: &corev1.EmptyDirVolumeSource{},
									},
								},
								Containers: []corev1.Container{
									{
										Name: v1beta1.MainContainerName,
										VolumeMounts: []corev1.VolumeMount{
											{
												Name:      "topology-labels",
												MountPath: "/tmp/wrong-topology",
											},
											{
												Name:      "wrong-volume",
												MountPath: "/etc/dynamo/topology",
											},
											{
												Name:      "keep-me",
												MountPath: "/mnt/keep-me",
											},
										},
									},
								},
							},
						},
					},
				},
				Experimental: &v1beta1.DynamoGraphDeploymentExperimentalSpec{
					KvTransferPolicy: &v1beta1.KvTransferPolicy{
						LabelKey:    testTopologyLabelKey,
						Domain:      "zone",
						Enforcement: v1beta1.KvTransferEnforcementRequired,
					},
				},
			},
		}
		component := dgd.Spec.Components[0].DeepCopy()
		podSpec, err := GeneratePodSpecForComponent(
			component, BackendFrameworkVLLM, secretsRetriever, dgd, RoleMain, 1,
			controllerConfig, commonconsts.MultinodeDeploymentTypeGrove, "worker", nil, staticContainerGPUCount(0),
		)
		require.NoError(t, err)

		envMap := envVarsToMap(podSpec.Containers[0].Env)
		assert.Equal(t, "true", envMap[commonconsts.EnvTopologyEnabled])
		assert.Equal(t, "/etc/dynamo/topology", envMap[commonconsts.EnvTopologyMountPath])
		assert.NotContains(t, envMap, "DYN_TOPOLOGY_DOMAIN")

		// Downward API volume
		var topologyVolumes int
		assert.True(t, hasVolumeNamed(podSpec.Volumes, "keep-me"))
		for _, v := range podSpec.Volumes {
			if v.Name == "topology-labels" {
				topologyVolumes++
				require.NotNil(t, v.DownwardAPI)
				require.Len(t, v.DownwardAPI.Items, 1)
				assert.Equal(t, "zone", v.DownwardAPI.Items[0].Path)
				assert.Equal(t, "metadata.labels['"+testTopologyLabelKey+"']", v.DownwardAPI.Items[0].FieldRef.FieldPath)
			}
		}
		assert.Equal(t, 1, topologyVolumes, "topology-labels volume should be operator-owned")

		// Volume mount
		var topologyMounts int
		assert.True(t, hasVolumeMountNamed(podSpec.Containers[0].VolumeMounts, "keep-me"))
		for _, m := range podSpec.Containers[0].VolumeMounts {
			if m.Name == "topology-labels" {
				topologyMounts++
				assert.Equal(t, "/etc/dynamo/topology", m.MountPath)
				assert.True(t, m.ReadOnly)
			}
			assert.NotEqual(t, "wrong-volume", m.Name)
		}
		assert.Equal(t, 1, topologyMounts, "topology-labels mount should be operator-owned")
	})

	t.Run("frontend does NOT get topology env vars", func(t *testing.T) {
		dgd := &v1beta1.DynamoGraphDeployment{
			Name: "test-dgd", Namespace: "default",
			Spec: v1beta1.DynamoGraphDeploymentSpec{
				BackendFramework: "vllm",
				Components: []v1beta1.DynamoComponentDeploymentSharedSpec{
					{ComponentName: "frontend", ComponentType: v1beta1.ComponentTypeFrontend},
				},
				Experimental: &v1beta1.DynamoGraphDeploymentExperimentalSpec{
					KvTransferPolicy: &v1beta1.KvTransferPolicy{
						LabelKey:    testTopologyLabelKey,
						Domain:      "zone",
						Enforcement: v1beta1.KvTransferEnforcementRequired,
					},
				},
			},
		}
		component := dgd.Spec.Components[0].DeepCopy()
		podSpec, err := GeneratePodSpecForComponent(
			component, BackendFrameworkSGLang, secretsRetriever, dgd, RoleMain, 1,
			controllerConfig, commonconsts.MultinodeDeploymentTypeGrove, "frontend", nil, staticContainerGPUCount(0),
		)
		require.NoError(t, err)

		envMap := envVarsToMap(podSpec.Containers[0].Env)
		assert.NotContains(t, envMap, commonconsts.EnvTopologyEnabled)
		assert.False(t, hasTopologyLabelVolume(podSpec.Volumes))
		assert.False(t, hasTopologyLabelVolumeMount(podSpec.Containers[0].VolumeMounts))
	})

	t.Run("worker without policy has no topology", func(t *testing.T) {
		dgd := &v1beta1.DynamoGraphDeployment{
			Name: "test-dgd", Namespace: "default",
			Spec: v1beta1.DynamoGraphDeploymentSpec{
				BackendFramework: "vllm",
				Components: []v1beta1.DynamoComponentDeploymentSharedSpec{
					{ComponentName: "worker", ComponentType: v1beta1.ComponentTypeWorker},
				},
			},
		}
		component := dgd.Spec.Components[0].DeepCopy()
		podSpec, err := GeneratePodSpecForComponent(
			component, BackendFrameworkVLLM, secretsRetriever, dgd, RoleMain, 1,
			controllerConfig, commonconsts.MultinodeDeploymentTypeGrove, "worker", nil, staticContainerGPUCount(0),
		)
		require.NoError(t, err)

		envMap := envVarsToMap(podSpec.Containers[0].Env)
		assert.NotContains(t, envMap, commonconsts.EnvTopologyEnabled)
		assert.False(t, hasTopologyLabelVolume(podSpec.Volumes))
		assert.False(t, hasTopologyLabelVolumeMount(podSpec.Containers[0].VolumeMounts))
	})

	t.Run("worker with experimental but without policy has no topology", func(t *testing.T) {
		dgd := &v1beta1.DynamoGraphDeployment{
			Name: "test-dgd", Namespace: "default",
			Spec: v1beta1.DynamoGraphDeploymentSpec{
				BackendFramework: "vllm",
				Components: []v1beta1.DynamoComponentDeploymentSharedSpec{
					{ComponentName: "worker", ComponentType: v1beta1.ComponentTypeWorker},
				},
				Experimental: &v1beta1.DynamoGraphDeploymentExperimentalSpec{},
			},
		}
		component := dgd.Spec.Components[0].DeepCopy()
		podSpec, err := GeneratePodSpecForComponent(
			component, BackendFrameworkVLLM, secretsRetriever, dgd, RoleMain, 1,
			controllerConfig, commonconsts.MultinodeDeploymentTypeGrove, "worker", nil, staticContainerGPUCount(0),
		)
		require.NoError(t, err)

		envMap := envVarsToMap(podSpec.Containers[0].Env)
		assert.NotContains(t, envMap, commonconsts.EnvTopologyEnabled)
		assert.False(t, hasTopologyLabelVolume(podSpec.Volumes))
		assert.False(t, hasTopologyLabelVolumeMount(podSpec.Containers[0].VolumeMounts))
	})

	t.Run("worker with empty label key has no topology", func(t *testing.T) {
		dgd := &v1beta1.DynamoGraphDeployment{
			Name: "test-dgd", Namespace: "default",
			Spec: v1beta1.DynamoGraphDeploymentSpec{
				BackendFramework: "vllm",
				Components: []v1beta1.DynamoComponentDeploymentSharedSpec{
					{ComponentName: "worker", ComponentType: v1beta1.ComponentTypeWorker},
				},
				Experimental: &v1beta1.DynamoGraphDeploymentExperimentalSpec{
					KvTransferPolicy: &v1beta1.KvTransferPolicy{
						Domain:      "zone",
						Enforcement: v1beta1.KvTransferEnforcementRequired,
					},
				},
			},
		}
		component := dgd.Spec.Components[0].DeepCopy()
		podSpec, err := GeneratePodSpecForComponent(
			component, BackendFrameworkVLLM, secretsRetriever, dgd, RoleMain, 1,
			controllerConfig, commonconsts.MultinodeDeploymentTypeGrove, "worker", nil, staticContainerGPUCount(0),
		)
		require.NoError(t, err)

		envMap := envVarsToMap(podSpec.Containers[0].Env)
		assert.NotContains(t, envMap, commonconsts.EnvKvTransferDomain)
		assert.NotContains(t, envMap, commonconsts.EnvTopologyEnabled)
		assert.False(t, hasTopologyLabelVolume(podSpec.Volumes))
		assert.False(t, hasTopologyLabelVolumeMount(podSpec.Containers[0].VolumeMounts))
	})
}

func hasTopologyLabelVolume(volumes []corev1.Volume) bool {
	for _, v := range volumes {
		if v.Name == topologyVolumeName {
			return true
		}
	}
	return false
}

func hasTopologyLabelVolumeMount(mounts []corev1.VolumeMount) bool {
	for _, m := range mounts {
		if m.Name == topologyVolumeName {
			return true
		}
	}
	return false
}

func hasVolumeNamed(volumes []corev1.Volume, name string) bool {
	for _, v := range volumes {
		if v.Name == name {
			return true
		}
	}
	return false
}

func hasVolumeMountNamed(mounts []corev1.VolumeMount, name string) bool {
	for _, m := range mounts {
		if m.Name == name {
			return true
		}
	}
	return false
}

// TestGenerateEPPDestinationRule_MUTUALPropagatesCerts is the regression test
// MUTUAL TLS mode must populate ClientCertificate, PrivateKey,
// and CaCertificates on the generated DestinationRule, otherwise Istio's
// validation webhook rejects the DR with "client certificate required for
// mutual tls" / "private key required for mutual tls" and the DGD never
// finishes reconciling.
func TestGenerateEPPDestinationRule_MUTUALPropagatesCerts(t *testing.T) {
	mesh := configv1alpha1.ServiceMeshConfiguration{
		Provider: string(configv1alpha1.ServiceMeshProviderIstio),
		Istio: &configv1alpha1.IstioMeshConfiguration{
			TLSMode:           "MUTUAL",
			ClientCertificate: "/etc/certs/client.pem",
			PrivateKey:        "/etc/certs/client.key",
			CaCertificates:    "/etc/certs/ca.pem",
		},
	}

	dr := GenerateEPPDestinationRule("qwen-epp", "dynamo-cloud", mesh)

	require.NotNil(t, dr.Spec.TrafficPolicy)
	require.NotNil(t, dr.Spec.TrafficPolicy.Tls)
	assert.Equal(t, istioNetworking.ClientTLSSettings_MUTUAL, dr.Spec.TrafficPolicy.Tls.Mode)
	assert.Equal(t, "/etc/certs/client.pem", dr.Spec.TrafficPolicy.Tls.ClientCertificate)
	assert.Equal(t, "/etc/certs/client.key", dr.Spec.TrafficPolicy.Tls.PrivateKey)
	assert.Equal(t, "/etc/certs/ca.pem", dr.Spec.TrafficPolicy.Tls.CaCertificates)
}

func TestGroveRolloutOverridePreservesWorkerGeneration(t *testing.T) {
	for _, multinode := range []bool{false, true} {
		t.Run(fmt.Sprintf("multinode=%t", multinode), func(t *testing.T) {
			t.Log("Render a graph before configuring its rollout budget")
			dgd := &v1beta1.DynamoGraphDeployment{
				Name: "graph", Namespace: "default",
				Spec: v1beta1.DynamoGraphDeploymentSpec{BackendFramework: "vllm", Components: []v1beta1.DynamoComponentDeploymentSharedSpec{
					{ComponentName: "decode", ComponentType: commonconsts.ComponentTypeDecode, Replicas: new(int32(4))},
				}},
			}
			if multinode {
				dgd.Spec.Components[0].Multinode = &v1beta1.MultinodeSpec{NodeCount: 2}
			}
			oldHash, err := ComputeDGDWorkersSpecHash(dgd)
			require.NoError(t, err)
			oldPCS, err := GenerateGrovePodCliqueSet(t.Context(), dgd, nil, &configv1alpha1.OperatorConfiguration{}, &controller_common.RuntimeConfig{}, nil, &mockSecretsRetriever{}, nil, nil, false, nil)
			require.NoError(t, err)

			t.Log("Add a budget and resolve its target from the DGD component shape")
			dgd.Spec.Components[0].ProviderOverride = &v1beta1.ProviderOverride{APIVersion: provideroverride.GroveAPIVersion, Value: apiextensionsv1.JSON{Raw: []byte(`{"rollingUpdate":{"maxUnavailable":2}}`)}}
			provideroverride.DefaultTarget(dgd.Spec.Components[0].ProviderOverride, commonconsts.WorkloadProviderGrove, provideroverride.ScopeComponent, &dgd.Spec.Components[0])
			original := dgd.DeepCopy()
			newHash, err := ComputeDGDWorkersSpecHash(dgd)
			require.NoError(t, err)
			assert.Equal(t, oldHash, newHash)
			newPCS, err := GenerateGrovePodCliqueSet(t.Context(), dgd, nil, &configv1alpha1.OperatorConfiguration{}, &controller_common.RuntimeConfig{}, nil, &mockSecretsRetriever{}, nil, nil, false, nil)
			require.NoError(t, err)
			assert.Equal(t, oldPCS.Spec.Template, newPCS.Spec.Template)

			t.Log("Compose the budget onto its generated clique or scaling group")
			composed, err := provideroverride.ComposeGroveOverrides(dgd, newPCS)
			require.NoError(t, err)
			var typed grovev1alpha1.PodCliqueSet
			require.NoError(t, runtime.DefaultUnstructuredConverter.FromUnstructured(composed.Object, &typed))
			if multinode {
				require.Len(t, typed.Spec.Template.PodCliqueScalingGroupConfigs, 1)
				require.Equal(t, int32(2), *typed.Spec.Template.PodCliqueScalingGroupConfigs[0].RollingUpdate.MaxUnavailable)
				for _, clique := range typed.Spec.Template.Cliques {
					assert.Nil(t, clique.RollingUpdate)
				}
			} else {
				require.Equal(t, int32(2), *typed.Spec.Template.Cliques[0].RollingUpdate.MaxUnavailable)
			}
			newGrovePodCliqueSetRequestValidator(t).validate(t, &typed, oldPCS)
			for _, clique := range typed.Spec.Template.Cliques {
				clique.RollingUpdate = nil
			}
			for i := range typed.Spec.Template.PodCliqueScalingGroupConfigs {
				typed.Spec.Template.PodCliqueScalingGroupConfigs[i].RollingUpdate = nil
			}
			// Empty annotations are omitted by the unstructured wire round-trip.
			expected := oldPCS.Spec.Template.DeepCopy()
			for _, clique := range expected.Cliques {
				if len(clique.Annotations) == 0 {
					clique.Annotations = nil
				}
			}
			assert.Equal(t, *expected, typed.Spec.Template)
			assert.False(t, provideroverride.HasGroveTopologyOverrides(dgd))
			assert.Equal(t, original, dgd)

			t.Log("Changing or removing the budget keeps the same generation")
			dgd.Spec.Components[0].ProviderOverride.Value.Raw = []byte(`{"rollingUpdate":{"maxUnavailable":3}}`)
			changedHash, err := ComputeDGDWorkersSpecHash(dgd)
			require.NoError(t, err)
			assert.Equal(t, oldHash, changedHash)

			t.Log("Preserve topology in the hash while excluding an adjacent budget")
			dgd.Spec.Components[0].ProviderOverride.Value.Raw = []byte(`{"topologyConstraint":{"packDomain":"host"}}`)
			topologyHash, err := ComputeDGDWorkersSpecHash(dgd)
			require.NoError(t, err)
			dgd.Spec.Components[0].ProviderOverride.Value.Raw = []byte(`{"topologyConstraint":{"packDomain":"host"},"rollingUpdate":{"maxUnavailable":2}}`)
			combinedHash, err := ComputeDGDWorkersSpecHash(dgd)
			require.NoError(t, err)
			assert.Equal(t, topologyHash, combinedHash)
			assert.NotEqual(t, oldHash, combinedHash)
			dgd.Spec.Components[0].ProviderOverride = nil
			removedHash, err := ComputeDGDWorkersSpecHash(dgd)
			require.NoError(t, err)
			assert.Equal(t, oldHash, removedHash)
		})
	}
}

// TestDetectBackendFrameworkDoesNotMutateCommand protects callers that keep
// additional command data in the same backing array.
func TestDetectBackendFrameworkDoesNotMutateCommand(t *testing.T) {
	t.Log("Keep a sentinel beyond the command slice's length")
	backing := []string{"python3", "unchanged"}
	command := backing[:1]

	t.Log("Detect the Python launch without overwriting the caller's backing array")
	backend, err := DetectBackendFrameworkFromArgs(command, []string{"-m", "dynamo.vllm"})
	require.NoError(t, err)
	assert.Equal(t, BackendFrameworkVLLM, backend)
	assert.Equal(t, []string{"python3", "unchanged"}, backing)
}

func TestUpdateDynDeploymentConfigBytes_NullEntry(t *testing.T) {
	for _, tt := range []struct{ config, serviceName string }{
		{config: `{"frontend":null}`, serviceName: "frontend"},
		{config: `{"Frontend":null}`, serviceName: "frontend-svc"},
	} {
		_, err := updateDynDeploymentConfigBytes([]byte(tt.config), tt.serviceName, 8000)
		assert.ErrorContains(t, err, "must be an object", "config %s", tt.config)
	}
}
