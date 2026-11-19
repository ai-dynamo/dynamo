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

package validation_test

import (
	"fmt"
	"maps"
	"strings"
	"testing"

	nvidiacomv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1alpha1"
	nvidiacomv1beta1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/features"
	"github.com/stretchr/testify/require"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	apivalidation "k8s.io/apimachinery/pkg/api/validation"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/runtime"
	k8svalidation "k8s.io/apimachinery/pkg/util/validation"
	"k8s.io/apimachinery/pkg/util/validation/field"
	k8sptr "k8s.io/utils/ptr"
	apixv1alpha1 "sigs.k8s.io/gateway-api-inference-extension/apix/config/v1alpha1"
)

// Backend values shared by the DGD and DCD admission tables.
const (
	admissionSGLangBackend = "sglang"
	admissionVLLMBackend   = "vllm"
	admissionTRTLLMBackend = "trtllm"
)

type dcdAdmissionTestCase struct {
	name                string
	username            string
	lwsEnabled          bool
	deployment          runtime.Object
	oldDeployment       runtime.Object
	oldBeforeUpdate     runtime.Object
	checkpointOff       bool
	seedWithoutMutation bool
	seedWithoutWebhook  bool
	wantSchemaErr       string
	wantCELErr          string
	wantWebhookErrs     []string
	wantWarnings        []string
	wantOriginVersion   *string
	wantPodAnnotations  map[string]string
	wantRoleReplicas    map[string]int32
}

func TestDynamoComponentDeploymentValidator_Validate(t *testing.T) {
	const updatedSidecarImage = "runtime:1.6.0"
	const initialSidecarImage = "runtime:1.5.0"
	const unrelatedInitContainerName = "setup"

	var (
		oneReplica       = int32(1)
		validReplicas    = int32(3)
		negativeReplicas = int32(-1)
		validMinAvail    = int32(2)
		negativeSHMSize  = resource.MustParse("-1Gi")
		workerGPU        = &nvidiacomv1alpha1.Resources{
			Limits: &nvidiacomv1alpha1.ResourceItem{GPU: "1"},
		}
	)

	t.Log("Prepare unchanged legacy Ingress names through both served API versions")
	alphaIngressChild := alphaDCDForAdmission(func(dcd *nvidiacomv1alpha1.DynamoComponentDeployment) {
		dcd.Name = "7b"
		dcd.OwnerReferences = []metav1.OwnerReference{{APIVersion: nvidiacomv1beta1.GroupVersion.String(), Kind: "DynamoGraphDeployment", Name: "graph", UID: "graph-uid", Controller: new(true)}}
		dcd.Spec.Annotations = map[string]string{consts.KubeAnnotationDynamoDiscoveryBackend: "etcd"}
		dcd.Spec.Ingress = &nvidiacomv1alpha1.IngressSpec{Enabled: true, Host: "worker.example.com", IngressControllerClassName: new("nginx")}
	})
	alphaIngressStandalone := alphaIngressChild.DeepCopy()
	alphaIngressStandalone.OwnerReferences = nil
	betaIngressChild := &nvidiacomv1beta1.DynamoComponentDeployment{}
	require.NoError(t, alphaIngressChild.ConvertTo(betaIngressChild))
	betaIngressStandalone := betaIngressChild.DeepCopy()
	betaIngressStandalone.OwnerReferences = nil

	tests := []dcdAdmissionTestCase{
		{name: "beta child component name schema rejects dots", deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
			dcd.Spec.ComponentName = "Qwen3-0.6B"
		}), wantSchemaErr: `spec.name: Invalid value: "Qwen3-0.6B": spec.name in body should match '^[A-Za-z0-9]([-A-Za-z0-9]*[A-Za-z0-9])?$'`},
		{name: "beta repair can remove malformed alpha preservation", seedWithoutMutation: true,
			oldDeployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Annotations = map[string]string{"nvidia.com/dcd-spec": "{"}
			}), deployment: betaDCDForAdmission(nil)},
		{name: "frontend Ingress reports distinct generated resource failures", deployment: alphaDCDForAdmission(func(dcd *nvidiacomv1alpha1.DynamoComponentDeployment) {
			dcd.Name = "7frontend"
			dcd.Spec.ComponentType = consts.ComponentTypeFrontend
			dcd.Spec.Ingress = &nvidiacomv1alpha1.IngressSpec{Enabled: true, Host: "frontend.example.com", IngressControllerClassName: new("nginx")}
		}), wantWebhookErrs: []string{serviceNameAdmissionError("metadata.name", "7frontend"), ingressBackendAdmissionError("spec.ingress", "7frontend")}},
		{name: "frontends keep their Service under etcd discovery", deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
			dcd.Name = "7frontend"
			dcd.Spec.ComponentType = nvidiacomv1beta1.ComponentTypeFrontend
			dcd.Spec.PodTemplate.Annotations = map[string]string{consts.KubeAnnotationDynamoDiscoveryBackend: "etcd"}
		}), wantWebhookErrs: []string{serviceNameAdmissionError("metadata.name", "7frontend")}},

		{name: "operator-created graph children require valid alpha Ingress names", username: admissionOperatorPrincipal, deployment: alphaIngressChild, wantWebhookErrs: []string{ingressBackendAdmissionError("spec.ingress", "7b")}},
		{name: "removing a graph owner preserves an unchanged alpha Ingress name", seedWithoutWebhook: true, oldDeployment: alphaIngressChild, deployment: alphaIngressStandalone},
		{name: "removing a graph owner preserves an unchanged converted Ingress name", seedWithoutWebhook: true, oldDeployment: betaIngressChild, deployment: betaIngressStandalone},

		{name: "digit-leading frontend Service is rejected", deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
			dcd.Name = "70b-llama-production"
			dcd.Spec.ComponentType = nvidiacomv1beta1.ComponentTypeFrontend
		}), wantWebhookErrs: []string{serviceNameAdmissionError("metadata.name", "70b-llama-production")}},
		{name: "a 63-character component name is accepted", deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) { dcd.Name = strings.Repeat("a", 63) })},
		{name: "a 64-character single-node name is rejected", deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) { dcd.Name = strings.Repeat("a", 64) }), wantWebhookErrs: []string{selectorAdmissionError("metadata.name", strings.Repeat("a", 64)), serviceNameAdmissionError("metadata.name", strings.Repeat("a", 64))}},
		{name: "an etcd worker can have a digit-leading name", deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
			dcd.Name = "7worker"
			dcd.Spec.PodTemplate.Annotations = map[string]string{consts.KubeAnnotationDynamoDiscoveryBackend: "etcd"}
		})},
		{name: "a long etcd LWS has no Deployment selector", lwsEnabled: true, deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
			dcd.Name = strings.Repeat("a", 80)
			dcd.Spec.Multinode = &nvidiacomv1beta1.MultinodeSpec{NodeCount: 2}
			dcd.Spec.PodTemplate.Annotations = map[string]string{consts.KubeAnnotationDynamoDiscoveryBackend: "etcd"}
		})},
		{name: "LWS headless Service rejects a dotted name with etcd", lwsEnabled: true, deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
			dcd.Name = "model.v1"
			dcd.Spec.Multinode = &nvidiacomv1beta1.MultinodeSpec{NodeCount: 2}
			dcd.Spec.PodTemplate.Annotations = map[string]string{consts.KubeAnnotationDynamoDiscoveryBackend: "etcd"}
		}), wantWebhookErrs: []string{serviceNameAdmissionError("metadata.name", "model.v1-0")}},
		{name: "existing invalid names remain editable", seedWithoutWebhook: true,
			oldDeployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) { dcd.Name = strings.Repeat("a", 64) }),
			deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Name = strings.Repeat("a", 64)
				dcd.Labels = map[string]string{"updated": "true"}
			})},
		{name: "enabling a Service rejects a new name failure", oldDeployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
			dcd.Name = "7worker"
			dcd.Spec.PodTemplate.Annotations = map[string]string{consts.KubeAnnotationDynamoDiscoveryBackend: "etcd"}
		}),
			deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) { dcd.Name = "7worker" }), wantWebhookErrs: []string{serviceNameAdmissionError("metadata.name", "7worker")}},
		{name: "operator-created graph children require valid names", username: admissionOperatorPrincipal, deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
			dcd.Name = strings.Repeat("a", 64)
			dcd.OwnerReferences = []metav1.OwnerReference{{APIVersion: nvidiacomv1beta1.GroupVersion.String(), Kind: "DynamoGraphDeployment", Name: "graph", UID: "graph-uid", Controller: new(true)}}
		}), wantWebhookErrs: []string{selectorAdmissionError("metadata.name", strings.Repeat("a", 64)), serviceNameAdmissionError("metadata.name", strings.Repeat("a", 64))}},

		{name: "DGD-owned vLLM multi-GPU automatic candidate is admitted without checkpointRef", deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
			enableBetaSnapshotFailover(&dcd.Spec.DynamoComponentDeploymentSharedSpec, "vllm")
			dcd.OwnerReferences = []metav1.OwnerReference{{APIVersion: nvidiacomv1beta1.GroupVersion.String(), Kind: "DynamoGraphDeployment", Name: "graph", UID: "graph-uid", Controller: new(true)}}
			dcd.Spec.PodTemplate.Annotations = map[string]string{
				consts.RestoreCandidateSourceKindAnnotation: consts.RestoreCandidateSourceSnapshotJob,
				consts.CheckpointNameAnnotation:             "capture-job",
				consts.SnapshotJobCandidateUIDAnnotation:    "capture-job-uid",
			}
		})},
		{name: "DGD-owned SGLang multi-GPU checkpointRef restore is admitted", deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
			dcd.Spec.BackendFramework = admissionSGLangBackend
			enableBetaSnapshotFailover(&dcd.Spec.DynamoComponentDeploymentSharedSpec, admissionSGLangBackend)
			dcd.OwnerReferences = []metav1.OwnerReference{{APIVersion: nvidiacomv1beta1.GroupVersion.String(), Kind: "DynamoGraphDeployment", Name: "graph", UID: "graph-uid", Controller: new(true)}}
			dcd.Spec.Experimental.Checkpoint.CheckpointRef = new("existing-snapshot")
		})},
		{name: "TRT-LLM snapshot failover is rejected at admission", deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
			dcd.Spec.BackendFramework = admissionTRTLLMBackend
			enableBetaSnapshotFailover(&dcd.Spec.DynamoComponentDeploymentSharedSpec, admissionTRTLLMBackend)
		}), wantWebhookErrs: []string{"spec.experimental.failover: Forbidden: Snapshot-backed intra-pod failover supports only vLLM and SGLang (detected: trtllm)"}},
		{name: "inferred TRT-LLM snapshot failover is rejected at admission", deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
			dcd.Spec.BackendFramework = ""
			enableBetaSnapshotFailover(&dcd.Spec.DynamoComponentDeploymentSharedSpec, admissionTRTLLMBackend)
		}), wantWebhookErrs: []string{"spec.experimental.failover: Forbidden: Snapshot-backed intra-pod failover supports only vLLM and SGLang (detected: trtllm)"}},
		{name: "TRT-LLM snapshot failover cannot be enabled on update", oldDeployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
			dcd.Spec.BackendFramework = admissionTRTLLMBackend
			enableBetaSnapshotFailover(&dcd.Spec.DynamoComponentDeploymentSharedSpec, admissionTRTLLMBackend)
			dcd.Spec.Experimental.Failover = nil
		}), deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
			dcd.Spec.BackendFramework = admissionTRTLLMBackend
			enableBetaSnapshotFailover(&dcd.Spec.DynamoComponentDeploymentSharedSpec, admissionTRTLLMBackend)
		}), wantWebhookErrs: []string{"spec.experimental.failover: Forbidden: Snapshot-backed intra-pod failover supports only vLLM and SGLang (detected: trtllm)"}},
		{name: "automatic failover default startup policy cannot bypass election", deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
			enableBetaSnapshotFailover(&dcd.Spec.DynamoComponentDeploymentSharedSpec, "vllm")
			dcd.Spec.Experimental.Checkpoint.StartupPolicy = ""
		}), wantWebhookErrs: []string{"spec.experimental.checkpoint.startupPolicy: Forbidden: Snapshot-backed intra-pod failover requires WaitForCheckpoint for automatic capture"}},
		// Sidecar mode is derived from live init-container names in both API versions.
		{name: "beta unrelated init container retains standard mode", deployment: nativeDCDForAdmission(t, false, func(c *nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec) {
			c.PodTemplate.Spec.Containers[0].Image = initialSidecarImage
			c.PodTemplate.Spec.InitContainers[0].Name = unrelatedInitContainerName
			c.PodTemplate.Spec.InitContainers[0].RestartPolicy = nil
			c.ComponentType = nvidiacomv1beta1.ComponentTypeFrontend
		})},
		{name: "beta regular runtime container retains standard mode", deployment: nativeDCDForAdmission(t, false, func(c *nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec) {
			c.PodTemplate.Spec.Containers[0].Image = initialSidecarImage
			c.PodTemplate.Spec.InitContainers = nil
			c.PodTemplate.Spec.Containers = append(c.PodTemplate.Spec.Containers, corev1.Container{Name: "runtime", Image: "helper:latest"})
			c.ComponentType = nvidiacomv1beta1.ComponentTypeFrontend
		})},
		{name: "beta adding runtime activates sidecar validation", oldDeployment: nativeDCDForAdmission(t, false, func(c *nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec) {
			c.PodTemplate.Spec.InitContainers = nil
			c.PodTemplate.Spec.Containers[0].Image = initialSidecarImage
		}), deployment: nativeDCDForAdmission(t, false, func(c *nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec) {
			c.PodTemplate.Spec.Containers[0].Image = initialSidecarImage
			c.PodTemplate.Spec.InitContainers[0].RestartPolicy = nil
		}), wantWebhookErrs: []string{`spec.podTemplate.spec.initContainers[0].restartPolicy: Invalid value: "": must be Always for component "worker" with a runtime init container`}},
		{name: "beta removing runtime returns to main", oldDeployment: nativeDCDForAdmission(t, false, nil), deployment: nativeDCDForAdmission(t, false, func(c *nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec) {
			c.PodTemplate.Spec.InitContainers = nil
			c.PodTemplate.Spec.Containers[0].Image = initialSidecarImage
		})},
		{name: "beta renaming runtime returns to main", oldDeployment: nativeDCDForAdmission(t, false, nil), deployment: nativeDCDForAdmission(t, false, func(c *nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec) {
			c.PodTemplate.Spec.InitContainers[0].Name = unrelatedInitContainerName
			c.PodTemplate.Spec.Containers[0].Image = initialSidecarImage
		})},
		{name: "alpha unrelated init container retains standard mode", deployment: nativeDCDForAdmission(t, true, func(c *nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec) {
			c.PodTemplate.Spec.Containers[0].Image = initialSidecarImage
			c.PodTemplate.Spec.InitContainers[0].Name = unrelatedInitContainerName
			c.PodTemplate.Spec.InitContainers[0].RestartPolicy = nil
			c.ComponentType = nvidiacomv1beta1.ComponentTypeFrontend
		})},
		{name: "alpha regular runtime container retains standard mode", deployment: nativeDCDForAdmission(t, true, func(c *nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec) {
			c.PodTemplate.Spec.Containers[0].Image = initialSidecarImage
			c.PodTemplate.Spec.InitContainers = nil
			c.PodTemplate.Spec.Containers = append(c.PodTemplate.Spec.Containers, corev1.Container{Name: "runtime", Image: "helper:latest"})
			c.ComponentType = nvidiacomv1beta1.ComponentTypeFrontend
		})},
		{name: "alpha adding runtime activates sidecar validation", oldDeployment: nativeDCDForAdmission(t, true, func(c *nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec) {
			c.PodTemplate.Spec.InitContainers = nil
			c.PodTemplate.Spec.Containers[0].Image = initialSidecarImage
		}), deployment: nativeDCDForAdmission(t, true, func(c *nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec) {
			c.PodTemplate.Spec.Containers[0].Image = initialSidecarImage
			c.PodTemplate.Spec.InitContainers[0].RestartPolicy = nil
		}), wantWebhookErrs: []string{`spec.podTemplate.spec.initContainers[0].restartPolicy: Invalid value: "": must be Always for component "worker" with a runtime init container`}},
		{name: "alpha removing runtime returns to main", oldDeployment: nativeDCDForAdmission(t, true, nil), deployment: nativeDCDForAdmission(t, true, func(c *nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec) {
			c.PodTemplate.Spec.InitContainers = nil
			c.PodTemplate.Spec.Containers[0].Image = initialSidecarImage
		})},
		{name: "alpha renaming runtime returns to main", oldDeployment: nativeDCDForAdmission(t, true, nil), deployment: nativeDCDForAdmission(t, true, func(c *nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec) {
			c.PodTemplate.Spec.InitContainers[0].Name = unrelatedInitContainerName
			c.PodTemplate.Spec.Containers[0].Image = initialSidecarImage
		})},
		{name: "native sidecar beta rejects gms create",
			deployment: nativeDCDForAdmission(t, false, func(c *nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec) {
				c.PodTemplate.Spec.Containers[0].Resources = corev1.ResourceRequirements{Limits: corev1.ResourceList{"nvidia.com/gpu": resource.MustParse("1")}}
				c.Experimental = &nvidiacomv1beta1.ExperimentalSpec{GPUMemoryService: &nvidiacomv1beta1.GPUMemoryServiceSpec{}}
			}), wantWebhookErrs: []string{`spec.experimental.gpuMemoryService: Forbidden: is not currently supported for component "worker" with a runtime init container; support is planned for a future release`}},
		{name: "native sidecar beta rejects failover create",
			deployment: nativeDCDForAdmission(t, false, func(c *nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec) {
				c.PodTemplate.Spec.Containers[0].Resources = corev1.ResourceRequirements{Limits: corev1.ResourceList{"nvidia.com/gpu": resource.MustParse("1")}}
				c.Experimental = &nvidiacomv1beta1.ExperimentalSpec{GPUMemoryService: &nvidiacomv1beta1.GPUMemoryServiceSpec{}, Failover: &nvidiacomv1beta1.FailoverSpec{NumShadows: 1}}
			}), wantWebhookErrs: []string{`spec.experimental.gpuMemoryService: Forbidden: is not currently supported for component "worker" with a runtime init container; support is planned for a future release`, `spec.experimental.failover: Forbidden: is not currently supported for component "worker" with a runtime init container; support is planned for a future release`}},
		{name: "native sidecar beta rejects gms update", oldDeployment: nativeDCDForAdmission(t, false, nil),
			deployment: nativeDCDForAdmission(t, false, func(c *nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec) {
				c.PodTemplate.Spec.Containers[0].Resources = corev1.ResourceRequirements{Limits: corev1.ResourceList{"nvidia.com/gpu": resource.MustParse("1")}}
				c.Experimental = &nvidiacomv1beta1.ExperimentalSpec{GPUMemoryService: &nvidiacomv1beta1.GPUMemoryServiceSpec{}}
			}), wantWebhookErrs: []string{`spec.experimental.gpuMemoryService: Forbidden: is not currently supported for component "worker" with a runtime init container; support is planned for a future release`}},
		{name: "native sidecar beta rejects failover update", oldDeployment: nativeDCDForAdmission(t, false, nil),
			deployment: nativeDCDForAdmission(t, false, func(c *nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec) {
				c.PodTemplate.Spec.Containers[0].Resources = corev1.ResourceRequirements{Limits: corev1.ResourceList{"nvidia.com/gpu": resource.MustParse("1")}}
				c.Experimental = &nvidiacomv1beta1.ExperimentalSpec{GPUMemoryService: &nvidiacomv1beta1.GPUMemoryServiceSpec{}, Failover: &nvidiacomv1beta1.FailoverSpec{NumShadows: 1}}
			}), wantWebhookErrs: []string{`spec.experimental.gpuMemoryService: Forbidden: is not currently supported for component "worker" with a runtime init container; support is planned for a future release`, `spec.experimental.failover: Forbidden: is not currently supported for component "worker" with a runtime init container; support is planned for a future release`}},
		{name: "native sidecar beta multinode requires role templates", deployment: nativeDCDForAdmission(t, false, func(c *nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec) {
			c.Multinode = &nvidiacomv1beta1.MultinodeSpec{NodeCount: 2}
		}), wantWebhookErrs: []string{`spec.roles: Required value: multinode sidecars require complete leader and worker podTemplates`}},
		{name: "native sidecar alpha rejects gms create",
			deployment: nativeDCDForAdmission(t, true, func(c *nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec) {
				c.PodTemplate.Spec.Containers[0].Resources = corev1.ResourceRequirements{Limits: corev1.ResourceList{"nvidia.com/gpu": resource.MustParse("1")}}
				c.Experimental = &nvidiacomv1beta1.ExperimentalSpec{GPUMemoryService: &nvidiacomv1beta1.GPUMemoryServiceSpec{}}
			}), wantWebhookErrs: []string{`spec.experimental.gpuMemoryService: Forbidden: is not currently supported for component "worker" with a runtime init container; support is planned for a future release`}},
		{name: "native sidecar alpha rejects failover create",
			deployment: nativeDCDForAdmission(t, true, func(c *nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec) {
				c.PodTemplate.Spec.Containers[0].Resources = corev1.ResourceRequirements{Limits: corev1.ResourceList{"nvidia.com/gpu": resource.MustParse("1")}}
				c.Experimental = &nvidiacomv1beta1.ExperimentalSpec{GPUMemoryService: &nvidiacomv1beta1.GPUMemoryServiceSpec{}, Failover: &nvidiacomv1beta1.FailoverSpec{NumShadows: 1}}
			}), wantWebhookErrs: []string{`spec.experimental.gpuMemoryService: Forbidden: is not currently supported for component "worker" with a runtime init container; support is planned for a future release`, `spec.experimental.failover: Forbidden: is not currently supported for component "worker" with a runtime init container; support is planned for a future release`}},
		{name: "native sidecar alpha rejects gms update", oldDeployment: nativeDCDForAdmission(t, true, nil),
			deployment: nativeDCDForAdmission(t, true, func(c *nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec) {
				c.PodTemplate.Spec.Containers[0].Resources = corev1.ResourceRequirements{Limits: corev1.ResourceList{"nvidia.com/gpu": resource.MustParse("1")}}
				c.Experimental = &nvidiacomv1beta1.ExperimentalSpec{GPUMemoryService: &nvidiacomv1beta1.GPUMemoryServiceSpec{}}
			}), wantWebhookErrs: []string{`spec.experimental.gpuMemoryService: Forbidden: is not currently supported for component "worker" with a runtime init container; support is planned for a future release`}},
		{name: "native sidecar alpha rejects failover update", oldDeployment: nativeDCDForAdmission(t, true, nil),
			deployment: nativeDCDForAdmission(t, true, func(c *nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec) {
				c.PodTemplate.Spec.Containers[0].Resources = corev1.ResourceRequirements{Limits: corev1.ResourceList{"nvidia.com/gpu": resource.MustParse("1")}}
				c.Experimental = &nvidiacomv1beta1.ExperimentalSpec{GPUMemoryService: &nvidiacomv1beta1.GPUMemoryServiceSpec{}, Failover: &nvidiacomv1beta1.FailoverSpec{NumShadows: 1}}
			}), wantWebhookErrs: []string{`spec.experimental.gpuMemoryService: Forbidden: is not currently supported for component "worker" with a runtime init container; support is planned for a future release`, `spec.experimental.failover: Forbidden: is not currently supported for component "worker" with a runtime init container; support is planned for a future release`}},
		{name: "native sidecar alpha multinode requires role templates", deployment: nativeDCDForAdmission(t, true, func(c *nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec) {
			c.Multinode = &nvidiacomv1beta1.MultinodeSpec{NodeCount: 2}
		}), wantWebhookErrs: []string{`spec.roles: Required value: multinode sidecars require complete leader and worker podTemplates`}},
		{name: "native sidecar requires engine main", deployment: nativeDCDForAdmission(t, false, func(c *nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec) {
			c.PodTemplate.Spec.Containers[0].Name = "engine"
		}), wantWebhookErrs: []string{`spec.podTemplate.spec.containers: Required value: main engine container is required for component "worker" with a runtime init container`}},
		{name: "native sidecar rejects non-worker component type",
			deployment: nativeDCDForAdmission(t, false, func(c *nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec) {
				c.ComponentType = nvidiacomv1beta1.ComponentTypeFrontend
			}), wantWebhookErrs: []string{`spec.podTemplate.spec.initContainers[0].name: Forbidden: is supported only for worker, prefill, decode, and LPX components`}},

		// Native-sidecar admission, including alpha conversion and unchanged update invariants.
		{name: "native sidecar beta create", deployment: nativeDCDForAdmission(t, false, nil)},
		{name: "native sidecar beta update", oldDeployment: nativeDCDForAdmission(t, false, nil), deployment: nativeDCDForAdmission(t, false, func(c *nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec) {
			c.PodTemplate.Spec.InitContainers[0].Image = updatedSidecarImage
		})},
		{name: "native sidecar beta disabled checkpoint", deployment: nativeDCDForAdmission(t, false, func(c *nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec) {
			c.Experimental = &nvidiacomv1beta1.ExperimentalSpec{Checkpoint: &nvidiacomv1beta1.ComponentCheckpointConfig{Enabled: false}}
		})},
		{name: "native sidecar beta rejects nonrestartable init create",
			deployment: nativeDCDForAdmission(t, false, func(c *nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec) {
				c.PodTemplate.Spec.InitContainers[0].RestartPolicy = nil
			}),
			wantWebhookErrs: []string{`spec.podTemplate.spec.initContainers[0].restartPolicy: Invalid value: "": must be Always for component "worker" with a runtime init container`},
		},
		{name: "native sidecar beta rejects checkpoint create",
			deployment: nativeDCDForAdmission(t, false, func(c *nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec) {
				c.Experimental = &nvidiacomv1beta1.ExperimentalSpec{Checkpoint: &nvidiacomv1beta1.ComponentCheckpointConfig{Enabled: true}}
			}),
			wantWebhookErrs: []string{`spec.experimental.checkpoint.enabled: Forbidden: is not currently supported for component "worker" with a runtime init container; support is planned for a future release`},
		},
		{name: "native sidecar beta rejects nonrestartable init update", oldDeployment: nativeDCDForAdmission(t, false, nil),
			deployment: nativeDCDForAdmission(t, false, func(c *nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec) {
				c.PodTemplate.Spec.InitContainers[0].RestartPolicy = nil
			}),
			wantWebhookErrs: []string{`spec.podTemplate.spec.initContainers[0].restartPolicy: Invalid value: "": must be Always for component "worker" with a runtime init container`},
		},
		{name: "native sidecar beta rejects checkpoint update", oldDeployment: nativeDCDForAdmission(t, false, nil),
			deployment: nativeDCDForAdmission(t, false, func(c *nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec) {
				c.Experimental = &nvidiacomv1beta1.ExperimentalSpec{Checkpoint: &nvidiacomv1beta1.ComponentCheckpointConfig{Enabled: true}}
			}),
			wantWebhookErrs: []string{`spec.experimental.checkpoint.enabled: Forbidden: is not currently supported for component "worker" with a runtime init container; support is planned for a future release`},
		},
		{name: "native sidecar alpha create", deployment: nativeDCDForAdmission(t, true, nil)},
		{name: "native sidecar alpha update", oldDeployment: nativeDCDForAdmission(t, true, nil), deployment: nativeDCDForAdmission(t, true, func(c *nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec) {
			c.PodTemplate.Spec.InitContainers[0].Image = updatedSidecarImage
		})},
		{name: "native sidecar alpha disabled checkpoint", deployment: nativeDCDForAdmission(t, true, func(c *nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec) {
			c.Experimental = &nvidiacomv1beta1.ExperimentalSpec{Checkpoint: &nvidiacomv1beta1.ComponentCheckpointConfig{Enabled: false}}
		})},
		{name: "native sidecar alpha rejects nonrestartable init create",
			deployment: nativeDCDForAdmission(t, true, func(c *nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec) {
				c.PodTemplate.Spec.InitContainers[0].RestartPolicy = nil
			}),
			wantWebhookErrs: []string{`spec.podTemplate.spec.initContainers[0].restartPolicy: Invalid value: "": must be Always for component "worker" with a runtime init container`},
		},
		{name: "native sidecar alpha rejects checkpoint create",
			deployment: nativeDCDForAdmission(t, true, func(c *nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec) {
				c.Experimental = &nvidiacomv1beta1.ExperimentalSpec{Checkpoint: &nvidiacomv1beta1.ComponentCheckpointConfig{Enabled: true}}
			}),
			wantWebhookErrs: []string{`spec.experimental.checkpoint.enabled: Forbidden: is not currently supported for component "worker" with a runtime init container; support is planned for a future release`},
		},
		{name: "native sidecar alpha rejects nonrestartable init update", oldDeployment: nativeDCDForAdmission(t, true, nil),
			deployment: nativeDCDForAdmission(t, true, func(c *nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec) {
				c.PodTemplate.Spec.InitContainers[0].RestartPolicy = nil
			}),
			wantWebhookErrs: []string{`spec.podTemplate.spec.initContainers[0].restartPolicy: Invalid value: "": must be Always for component "worker" with a runtime init container`},
		},
		{name: "native sidecar alpha rejects checkpoint update", oldDeployment: nativeDCDForAdmission(t, true, nil),
			deployment: nativeDCDForAdmission(t, true, func(c *nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec) {
				c.Experimental = &nvidiacomv1beta1.ExperimentalSpec{Checkpoint: &nvidiacomv1beta1.ComponentCheckpointConfig{Enabled: true}}
			}),
			wantWebhookErrs: []string{`spec.experimental.checkpoint.enabled: Forbidden: is not currently supported for component "worker" with a runtime init container; support is planned for a future release`},
		},
		{name: "native sidecar with regular frontend", deployment: nativeDCDForAdmission(t, false, func(c *nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec) {
			c.FrontendSidecar = new("http-frontend")
			c.PodTemplate.Spec.Containers = append(c.PodTemplate.Spec.Containers, corev1.Container{Name: "http-frontend", Image: "frontend:1.5.0"})
		})},
		// Baseline schema and webhook behavior.
		{
			name: "valid deployment",
			deployment: alphaDCDForAdmission(func(dcd *nvidiacomv1alpha1.DynamoComponentDeployment) {
				dcd.Spec.Replicas = &validReplicas
				dcd.Spec.BackendFramework = admissionSGLangBackend
			}),
		},
		{
			name: "v1beta1 explicit multinode roles are shared with standalone components",
			deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Spec.Multinode = &nvidiacomv1beta1.MultinodeSpec{NodeCount: 4}
				dcd.Spec.Roles = []nvidiacomv1beta1.ComponentRoleSpec{
					{Name: nvidiacomv1beta1.ComponentRoleLeader},
					{Name: nvidiacomv1beta1.ComponentRoleWorker},
				}
			}),
			wantRoleReplicas: map[string]int32{
				nvidiacomv1beta1.ComponentRoleLeader: 1,
				nvidiacomv1beta1.ComponentRoleWorker: 3,
			},
		},
		{
			name: "v1alpha1 explicit multinode roles convert for standalone components",
			deployment: alphaDCDForAdmission(func(dcd *nvidiacomv1alpha1.DynamoComponentDeployment) {
				dcd.Spec.Multinode = &nvidiacomv1alpha1.MultinodeSpec{NodeCount: 4}
				dcd.Spec.Roles = []nvidiacomv1alpha1.ComponentRoleSpec{
					{Name: nvidiacomv1alpha1.ComponentRoleLeader},
					{Name: nvidiacomv1alpha1.ComponentRoleWorker},
				}
			}),
			wantRoleReplicas: map[string]int32{
				nvidiacomv1beta1.ComponentRoleLeader: 1,
				nvidiacomv1beta1.ComponentRoleWorker: 3,
			},
		},
		{
			name: "v1beta1 explicit multinode role replicas must match node count",
			deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Spec.Multinode = &nvidiacomv1beta1.MultinodeSpec{NodeCount: 4}
				dcd.Spec.Roles = []nvidiacomv1beta1.ComponentRoleSpec{
					{Name: nvidiacomv1beta1.ComponentRoleLeader, Replicas: new(int32(1))},
					{Name: nvidiacomv1beta1.ComponentRoleWorker, Replicas: new(int32(2))},
				}
			}),
			wantWebhookErrs: []string{
				`spec.roles[1].replicas: Invalid value: 2: must equal 3 for multinode role "worker"`,
			},
		},
		{
			name: "v1beta1 frontend component cannot be multinode",
			deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Spec.ComponentType = nvidiacomv1beta1.ComponentTypeFrontend
				dcd.Spec.Multinode = &nvidiacomv1beta1.MultinodeSpec{NodeCount: 2}
			}),
			wantWebhookErrs: []string{
				"spec.multinode: Forbidden: multinode is supported only for worker, prefill, or decode components",
			},
		},
		{
			name: "v1beta1 planner component cannot be multinode",
			deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Spec.ComponentType = nvidiacomv1beta1.ComponentTypePlanner
				dcd.Spec.Multinode = &nvidiacomv1beta1.MultinodeSpec{NodeCount: 2}
			}),
			wantWebhookErrs: []string{
				"spec.multinode: Forbidden: multinode is supported only for worker, prefill, or decode components",
			},
		},
		{
			name: "v1beta1 complete role PodTemplates are admitted for standalone components",
			deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				setBetaExplicitMultinodeRoleTemplates(&dcd.Spec.DynamoComponentDeploymentSharedSpec, 2)
			}),
		},
		{
			name: "v1alpha1 complete role PodTemplates convert for standalone components",
			deployment: alphaDCDForAdmission(func(dcd *nvidiacomv1alpha1.DynamoComponentDeployment) {
				setAlphaExplicitMultinodeRoleTemplates(&dcd.Spec.DynamoComponentDeploymentSharedSpec, 2)
			}),
		},
		{
			name: "v1alpha1 role PodTemplates with a leader runtime are admitted without backendFramework",
			deployment: alphaDCDForAdmission(func(dcd *nvidiacomv1alpha1.DynamoComponentDeployment) {
				dcd.Spec.BackendFramework = ""
				setAlphaExplicitMultinodeRoleTemplates(&dcd.Spec.DynamoComponentDeploymentSharedSpec, 2)
				dcd.Spec.Roles[0].PodTemplate.Spec.InitContainers = []corev1.Container{{
					Name: consts.RuntimeContainerName, Image: "runtime:1.5.0",
					RestartPolicy: k8sptr.To(corev1.ContainerRestartPolicyAlways),
				}}
			}),
		},
		{
			name: "standalone v1alpha1 canonical lpx component is rejected",
			deployment: alphaDCDForAdmission(func(dcd *nvidiacomv1alpha1.DynamoComponentDeployment) {
				dcd.Spec.ComponentType = "lpx"
				dcd.Spec.LPX = &nvidiacomv1beta1.LPXConfig{BuildID: "test/build"}
				dcd.Spec.Roles = []nvidiacomv1alpha1.ComponentRoleSpec{{Name: nvidiacomv1alpha1.ComponentRoleLeader}}
			}),
			wantCELErr:   "spec: Invalid value: standalone LPX DynamoComponentDeployments are not supported; use DynamoGraphDeployment",
			wantWarnings: []string{`unknown field "spec.lpx"`},
		},
		{
			name: "standalone canonical lpx component is rejected",
			deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Spec.ComponentType = nvidiacomv1beta1.ComponentTypeLPX
				dcd.Spec.PodTemplate = nil
				dcd.Spec.LPX = &nvidiacomv1beta1.LPXConfig{BuildID: "test/build"}
				dcd.Spec.Roles = []nvidiacomv1beta1.ComponentRoleSpec{{Name: nvidiacomv1beta1.ComponentRoleLeader}}
			}),
			wantCELErr:   "spec: Invalid value: standalone LPX DynamoComponentDeployments are not supported; use DynamoGraphDeployment",
			wantWarnings: []string{`unknown field "spec.lpx"`},
		},
		{
			name: "v1beta1 main image is required when pod template is absent on create",
			deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Spec.PodTemplate = nil
			}),
			wantWebhookErrs: []string{"spec.podTemplate.spec.containers: Required value: is required"},
		},
		{
			name: "v1alpha1 main image is required when extra pod spec is absent on create",
			deployment: alphaDCDForAdmission(func(dcd *nvidiacomv1alpha1.DynamoComponentDeployment) {
				dcd.Spec.ExtraPodSpec = nil
			}),
			wantWebhookErrs: []string{"spec.extraPodSpec.mainContainer.image: Required value: is required"},
		},
		{
			name:          "v1beta1 main image cannot be removed by removing pod template",
			oldDeployment: betaDCDForAdmission(nil),
			deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Spec.PodTemplate = nil
			}),
			wantWebhookErrs: []string{"spec.podTemplate.spec.containers: Required value: is required"},
		},
		{
			name:          "v1alpha1 main image cannot be removed by removing extra pod spec",
			oldDeployment: alphaDCDForAdmission(nil),
			deployment: alphaDCDForAdmission(func(dcd *nvidiacomv1alpha1.DynamoComponentDeployment) {
				dcd.Spec.ExtraPodSpec = nil
			}),
			wantWebhookErrs: []string{"spec.extraPodSpec.mainContainer.image: Required value: is required"},
		},
		{
			name: "v1beta1 main image is required",
			deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Spec.PodTemplate = &corev1.PodTemplateSpec{Spec: corev1.PodSpec{
					Containers: []corev1.Container{{Name: consts.MainContainerName}},
				}}
			}),
			wantWebhookErrs: []string{"spec.podTemplate.spec.containers[0].image: Required value: is required"},
		},
		{
			name: "v1alpha1 main image is required",
			deployment: alphaDCDForAdmission(func(dcd *nvidiacomv1alpha1.DynamoComponentDeployment) {
				dcd.Spec.ExtraPodSpec = &nvidiacomv1alpha1.ExtraPodSpec{
					MainContainer: &corev1.Container{},
				}
			}),
			wantWebhookErrs: []string{"spec.extraPodSpec.mainContainer.image: Required value: is required"},
		},
		{
			name: "v1alpha1 custom image does not require runtime version override",
			deployment: alphaDCDForAdmission(func(dcd *nvidiacomv1alpha1.DynamoComponentDeployment) {
				dcd.Spec.RuntimeVersionOverride = ""
				dcd.Spec.ExtraPodSpec = &nvidiacomv1alpha1.ExtraPodSpec{
					MainContainer: &corev1.Container{Image: customRuntimeImage},
				}
			}),
		},
		{
			name: "v1beta1 custom image does not require runtime version override",
			deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Spec.RuntimeVersionOverride = ""
				dcd.Spec.PodTemplate.Spec.Containers[0].Image = customRuntimeImage
			}),
		},
		{
			name: "v1beta1 metadata update with custom image does not require runtime version override",
			oldDeployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Spec.RuntimeVersionOverride = ""
				dcd.Spec.PodTemplate.Spec.Containers[0].Image = customRuntimeImage
			}),
			deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Spec.RuntimeVersionOverride = ""
				dcd.Spec.PodTemplate.Spec.Containers[0].Image = customRuntimeImage
				dcd.Labels = map[string]string{"updated": "true"}
			}),
		},
		{
			name: "v1alpha1 metadata update with custom image does not require runtime version override",
			oldDeployment: alphaDCDForAdmission(func(dcd *nvidiacomv1alpha1.DynamoComponentDeployment) {
				dcd.Spec.RuntimeVersionOverride = ""
				dcd.Spec.ExtraPodSpec.MainContainer.Image = customRuntimeImage
			}),
			deployment: alphaDCDForAdmission(func(dcd *nvidiacomv1alpha1.DynamoComponentDeployment) {
				dcd.Spec.RuntimeVersionOverride = ""
				dcd.Spec.ExtraPodSpec.MainContainer.Image = customRuntimeImage
				dcd.Labels = map[string]string{"updated": "true"}
			}),
		},
		{
			name: "v1beta1 image change to custom does not require runtime version override",
			oldDeployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Spec.RuntimeVersionOverride = ""
			}),
			deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Spec.RuntimeVersionOverride = ""
				dcd.Spec.PodTemplate.Spec.Containers[0].Image = customRuntimeImage
			}),
		},
		{
			name: "changing a v1alpha1 custom image does not require runtime version override",
			oldDeployment: alphaDCDForAdmission(func(dcd *nvidiacomv1alpha1.DynamoComponentDeployment) {
				dcd.Spec.RuntimeVersionOverride = ""
				dcd.Spec.ExtraPodSpec.MainContainer.Image = customRuntimeImage
			}),
			deployment: alphaDCDForAdmission(func(dcd *nvidiacomv1alpha1.DynamoComponentDeployment) {
				dcd.Spec.RuntimeVersionOverride = ""
				dcd.Spec.ExtraPodSpec.MainContainer.Image = "registry.example/runtime:other-custom"
			}),
		},
		{
			name: "v1alpha1 compatibility validation does not duplicate runtime version errors",
			deployment: alphaDCDForAdmission(func(dcd *nvidiacomv1alpha1.DynamoComponentDeployment) {
				dcd.Spec.RuntimeVersionOverride = ""
				dcd.Spec.ExtraPodSpec.MainContainer.Image = customRuntimeImage
				dcd.Spec.Ingress = &nvidiacomv1alpha1.IngressSpec{Enabled: true}
			}),
			wantWebhookErrs: []string{
				"spec.ingress.host: Required value: is required when ingress is enabled",
			},
		},
		{
			name: "v1beta1 derives runtime version from a semver image tag",
			deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Spec.RuntimeVersionOverride = ""
				dcd.Spec.PodTemplate = &corev1.PodTemplateSpec{Spec: corev1.PodSpec{
					Containers: []corev1.Container{{Name: consts.MainContainerName, Image: "registry.example/runtime:v1.2.3-cuda12"}},
				}}
			}),
		},
		{
			name: "runtime version override takes precedence over a semver image tag",
			deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Spec.RuntimeVersionOverride = "1.1.0"
				dcd.Spec.PodTemplate = &corev1.PodTemplateSpec{Spec: corev1.PodSpec{
					Containers: []corev1.Container{{Name: consts.MainContainerName, Image: "registry.example/vllm-opus:4.8.2"}},
				}}
			}),
		},
		{
			name: "v1alpha1 accepts four-digit runtime version override segments",
			deployment: alphaDCDForAdmission(func(dcd *nvidiacomv1alpha1.DynamoComponentDeployment) {
				dcd.Spec.RuntimeVersionOverride = "9999.9999.9999"
			}),
		},
		{
			name: "v1alpha1 rejects runtime version override segments longer than four digits",
			deployment: alphaDCDForAdmission(func(dcd *nvidiacomv1alpha1.DynamoComponentDeployment) {
				dcd.Spec.RuntimeVersionOverride = "10000.0.0"
			}),
			wantSchemaErr: `spec.runtimeVersionOverride: Invalid value: "10000.0.0": spec.runtimeVersionOverride in body should match '^(0|[1-9][0-9]{0,3})\.(0|[1-9][0-9]{0,3})\.(0|[1-9][0-9]{0,3})$'`,
		},
		{
			name: "v1beta1 accepts four-digit runtime version override segments",
			deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Spec.RuntimeVersionOverride = "9999.9999.9999"
			}),
		},
		{
			name: "v1beta1 rejects runtime version override segments longer than four digits",
			deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Spec.RuntimeVersionOverride = "10000.0.0"
			}),
			wantSchemaErr: `spec.runtimeVersionOverride: Invalid value: "10000.0.0": spec.runtimeVersionOverride in body should match '^(0|[1-9][0-9]{0,3})\.(0|[1-9][0-9]{0,3})\.(0|[1-9][0-9]{0,3})$'`,
		},
		{
			checkpointOff: true,
			name:          "checkpoint configuration requires operator feature gate",
			deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Spec.Experimental = &nvidiacomv1beta1.ExperimentalSpec{
					Checkpoint: &nvidiacomv1beta1.ComponentCheckpointConfig{Enabled: true},
				}
			}),
			wantWebhookErrs: []string{"spec.experimental.checkpoint: Forbidden: checkpoint functionality is disabled in the operator configuration"},
		},
		{
			name:          "checkpoint update requires operator feature gate",
			checkpointOff: true,
			oldDeployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Spec.Experimental = &nvidiacomv1beta1.ExperimentalSpec{
					Checkpoint: &nvidiacomv1beta1.ComponentCheckpointConfig{Enabled: true},
				}
			}),
			deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Spec.Experimental = &nvidiacomv1beta1.ExperimentalSpec{
					Checkpoint: &nvidiacomv1beta1.ComponentCheckpointConfig{Enabled: true},
				}
			}),
			wantWebhookErrs: []string{"spec.experimental.checkpoint: Forbidden: checkpoint functionality is disabled in the operator configuration"},
		},
		{
			name: "standalone non-worker checkpoint is rejected at admission",
			deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Spec.ComponentType = nvidiacomv1beta1.ComponentTypeFrontend
				dcd.Spec.Experimental = &nvidiacomv1beta1.ExperimentalSpec{
					Checkpoint: &nvidiacomv1beta1.ComponentCheckpointConfig{
						Enabled:       true,
						CheckpointRef: new("frontend-snapshot"),
					},
				}
			}),
			wantWebhookErrs: []string{"spec.experimental.checkpoint: Forbidden: checkpoint functionality is supported only for worker, prefill, and decode components"},
		},
		{
			name: "v1beta1 standalone worker checkpointRef is rejected",
			deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Spec.Experimental = &nvidiacomv1beta1.ExperimentalSpec{
					Checkpoint: &nvidiacomv1beta1.ComponentCheckpointConfig{
						Enabled:       true,
						CheckpointRef: new("worker-snapshot"),
					},
				}
			}),
			wantWebhookErrs: []string{"spec.experimental.checkpoint.checkpointRef: Forbidden: worker-class checkpointRef is supported only on DynamoGraphDeployment-managed components"},
		},
		{
			name: "v1alpha1 standalone worker checkpointRef is rejected",
			deployment: alphaDCDForAdmission(func(dcd *nvidiacomv1alpha1.DynamoComponentDeployment) {
				dcd.Spec.Checkpoint = &nvidiacomv1alpha1.ServiceCheckpointConfig{
					Enabled:       true,
					CheckpointRef: new("worker-snapshot"),
				}
			}),
			wantWebhookErrs: []string{"spec.checkpoint.checkpointRef: Forbidden: worker-class checkpointRef is supported only on DynamoGraphDeployment-managed components"},
		},
		{
			name: "DGD-managed worker checkpointRef is accepted",
			deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.OwnerReferences = []metav1.OwnerReference{{
					APIVersion: nvidiacomv1beta1.GroupVersion.String(),
					Kind:       nvidiacomv1beta1.DynamoGraphDeploymentGVK.Kind,
					Name:       "graph",
					UID:        "graph-uid",
					Controller: new(true),
				}}
				dcd.Spec.Experimental = &nvidiacomv1beta1.ExperimentalSpec{
					Checkpoint: &nvidiacomv1beta1.ComponentCheckpointConfig{
						Enabled:       true,
						CheckpointRef: new("worker-snapshot"),
					},
				}
			}),
		},
		{
			name: "invalid replicas",
			deployment: alphaDCDForAdmission(func(dcd *nvidiacomv1alpha1.DynamoComponentDeployment) {
				dcd.Spec.Replicas = &negativeReplicas
			}),
			wantSchemaErr: "spec.replicas: Invalid value: -1: spec.replicas in body should be greater than or equal to 0",
		},
		{
			name: "minAvailable is unsupported for standalone DCD",
			deployment: alphaDCDForAdmission(func(dcd *nvidiacomv1alpha1.DynamoComponentDeployment) {
				dcd.Spec.Replicas = &validReplicas
				dcd.Spec.MinAvailable = &validMinAvail
			}),
			wantWebhookErrs: []string{"spec.minAvailable: Forbidden: is currently supported only for Grove-backed DynamoGraphDeployment components"},
		},
		{
			name: "v1beta1 minAvailable reaches the standalone DCD webhook",
			deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Spec.Replicas = &validReplicas
				dcd.Spec.MinAvailable = &validMinAvail
			}),
			wantWebhookErrs: []string{"spec.minAvailable: Forbidden: is currently supported only for Grove-backed DynamoGraphDeployment components"},
		},
		{
			name: "v1beta1 structural validation aggregates independent shared-spec errors",
			deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Spec.ComponentType = nvidiacomv1beta1.ComponentTypeFrontend
				dcd.Spec.SharedMemorySize = &negativeSHMSize
				dcd.Spec.FrontendSidecar = new("frontend")
				dcd.Spec.Experimental = &nvidiacomv1beta1.ExperimentalSpec{
					GPUMemoryService: &nvidiacomv1beta1.GPUMemoryServiceSpec{},
				}
			}),
			wantWebhookErrs: []string{
				`spec.sharedMemorySize: Invalid value: "-1Gi": must be non-negative`,
				`spec.frontendSidecar: Invalid value: "frontend": must match a podTemplate.spec.containers name`,
				"spec.experimental.gpuMemoryService: Forbidden: GPU memory service is only supported for worker, prefill, or decode components",
				"spec.experimental.gpuMemoryService: Forbidden: GPU memory service requires podTemplate.spec.containers[main].resources.limits.nvidia.com/gpu >= 1",
			},
		},
		{
			name: "invalid ingress",
			deployment: alphaDCDForAdmission(func(dcd *nvidiacomv1alpha1.DynamoComponentDeployment) {
				dcd.Spec.Ingress = &nvidiacomv1alpha1.IngressSpec{Enabled: true}
			}),
			wantWebhookErrs: []string{"spec.ingress.host: Required value: is required when ingress is enabled"},
		},
		{
			name: "invalid volume mount",
			deployment: alphaDCDForAdmission(func(dcd *nvidiacomv1alpha1.DynamoComponentDeployment) {
				dcd.Spec.VolumeMounts = []nvidiacomv1alpha1.VolumeMount{{Name: "data"}}
			}),
			wantWebhookErrs: []string{"spec.volumeMounts[0].mountPoint: Required value: is required when useAsCompilationCache is false"},
		},

		// Compilation cache admission matches the engine's rendering defaults.
		{
			name: "vLLM compilation cache without mountPath is admitted",
			deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Spec.CompilationCache = &nvidiacomv1beta1.CompilationCacheConfig{PVCName: "compile-cache"}
			}),
		},
		{
			name: "SGLang compilation cache without mountPath is rejected",
			deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Spec.BackendFramework = admissionSGLangBackend
				dcd.Spec.CompilationCache = &nvidiacomv1beta1.CompilationCacheConfig{PVCName: "compile-cache"}
			}),
			wantWebhookErrs: []string{"spec.compilationCache.mountPath: Required value: is required for backend framework sglang (no default available)"},
		},
		{
			name: "TRT-LLM compilation cache without mountPath is rejected",
			deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Spec.BackendFramework = admissionTRTLLMBackend
				dcd.Spec.CompilationCache = &nvidiacomv1beta1.CompilationCacheConfig{PVCName: "compile-cache"}
			}),
			wantWebhookErrs: []string{"spec.compilationCache.mountPath: Required value: is required for backend framework trtllm (no default available)"},
		},
		{
			name: "SGLang compilation cache with an explicit mountPath warns about the missing cache environment",
			deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Spec.BackendFramework = admissionSGLangBackend
				dcd.Spec.CompilationCache = &nvidiacomv1beta1.CompilationCacheConfig{PVCName: "compile-cache", MountPath: "/cache"}
			}),
			wantWarnings: []string{"spec.compilationCache: the operator mounts the PVC but sets no compilation cache environment for backend framework sglang"},
		},
		{
			name: "v1alpha1 converted SGLang compilation cache without mountPoint is rejected",
			deployment: alphaDCDForAdmission(func(dcd *nvidiacomv1alpha1.DynamoComponentDeployment) {
				dcd.Spec.BackendFramework = admissionSGLangBackend
				dcd.Spec.VolumeMounts = []nvidiacomv1alpha1.VolumeMount{{Name: "cache", UseAsCompilationCache: true}}
			}),
			wantWebhookErrs: []string{"spec.compilationCache.mountPath: Required value: is required for backend framework sglang (no default available)"},
		},
		{
			name: "invalid shared memory",
			deployment: alphaDCDForAdmission(func(dcd *nvidiacomv1alpha1.DynamoComponentDeployment) {
				dcd.Spec.SharedMemory = &nvidiacomv1alpha1.SharedMemorySpec{}
			}),
			wantCELErr: "spec.sharedMemory: Invalid value: size is required when disabled is false",
		},

		// CEL rules generated into the standalone DCD CRD.
		{
			name: "v1alpha1 replicas below minAvailable are rejected by CEL",
			deployment: alphaDCDForAdmission(func(dcd *nvidiacomv1alpha1.DynamoComponentDeployment) {
				dcd.Spec.Replicas = &oneReplica
				dcd.Spec.MinAvailable = &validMinAvail
			}),
			wantCELErr: "spec: Invalid value: minAvailable must be less than or equal to replicas unless replicas is 0",
		},
		{
			name: "v1beta1 replicas below minAvailable are rejected by CEL",
			deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Spec.Replicas = &oneReplica
				dcd.Spec.MinAvailable = &validMinAvail
			}),
			wantCELErr: "spec: Invalid value: minAvailable must be less than or equal to replicas unless replicas is 0",
		},
		{
			name:               "v1alpha1 minAvailable change is rejected by CEL",
			seedWithoutWebhook: true,
			oldDeployment: alphaDCDForAdmission(func(dcd *nvidiacomv1alpha1.DynamoComponentDeployment) {
				dcd.Spec.Replicas = &validReplicas
				dcd.Spec.MinAvailable = &oneReplica
			}),
			deployment: alphaDCDForAdmission(func(dcd *nvidiacomv1alpha1.DynamoComponentDeployment) {
				dcd.Spec.Replicas = &validReplicas
				dcd.Spec.MinAvailable = &validMinAvail
			}),
			wantCELErr: "spec: Invalid value: minAvailable is immutable after creation",
		},
		{
			name:               "v1beta1 minAvailable change is rejected by CEL",
			seedWithoutWebhook: true,
			oldDeployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Spec.Replicas = &validReplicas
				dcd.Spec.MinAvailable = &oneReplica
			}),
			deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Spec.Replicas = &validReplicas
				dcd.Spec.MinAvailable = &validMinAvail
			}),
			wantCELErr: "spec: Invalid value: minAvailable is immutable after creation",
		},
		{
			name:          "v1alpha1 componentType change is rejected by CEL",
			oldDeployment: alphaDCDForAdmission(nil),
			deployment: alphaDCDForAdmission(func(dcd *nvidiacomv1alpha1.DynamoComponentDeployment) {
				dcd.Spec.ComponentType = consts.ComponentTypeEPP
			}),
			wantCELErr: "spec: Invalid value: componentType is immutable after it is set",
		},
		{
			name:          "v1beta1 type change is rejected by CEL",
			oldDeployment: betaDCDForAdmission(nil),
			deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Spec.ComponentType = nvidiacomv1beta1.ComponentTypeEPP
			}),
			wantCELErr: "spec: Invalid value: type is immutable after it is set",
		},
		{
			name: "v1alpha1 inter-pod GMS client containers are rejected by CEL",
			deployment: alphaDCDForAdmission(func(dcd *nvidiacomv1alpha1.DynamoComponentDeployment) {
				dcd.Spec.GPUMemoryService = &nvidiacomv1alpha1.GPUMemoryServiceSpec{
					Enabled:               true,
					Mode:                  nvidiacomv1alpha1.GMSModeInterPod,
					ExtraClientContainers: []string{"metrics"},
				}
			}),
			wantCELErr: "spec.gpuMemoryService: Invalid value: extraClientContainers is only supported with mode=intraPod",
		},
		{
			name: "v1beta1 inter-pod GMS client containers are rejected by CEL",
			deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Spec.Experimental = &nvidiacomv1beta1.ExperimentalSpec{
					GPUMemoryService: &nvidiacomv1beta1.GPUMemoryServiceSpec{
						Mode:                  nvidiacomv1beta1.GMSModeInterPod,
						ExtraClientContainers: []string{"metrics"},
					},
				}
			}),
			wantCELErr: "spec.experimental.gpuMemoryService: Invalid value: extraClientContainers is only supported with mode=IntraPod",
		},
		{
			name: "v1alpha1 non-empty GMS extra client pods are rejected by CEL",
			deployment: alphaDCDForAdmission(func(dcd *nvidiacomv1alpha1.DynamoComponentDeployment) {
				dcd.Spec.GPUMemoryService = &nvidiacomv1alpha1.GPUMemoryServiceSpec{
					Enabled:         true,
					Mode:            nvidiacomv1alpha1.GMSModeInterPod,
					ExtraClientPods: []nvidiacomv1alpha1.GMSClientPodSpec{{Name: "client"}},
				}
			}),
			wantCELErr: "spec.gpuMemoryService: Invalid value: extraClientPods is reserved for inter-pod GMS and is not implemented yet",
		},
		{
			name: "v1beta1 non-empty GMS extra client pods are rejected by CEL",
			deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Spec.Experimental = &nvidiacomv1beta1.ExperimentalSpec{
					GPUMemoryService: &nvidiacomv1beta1.GPUMemoryServiceSpec{
						Mode:            nvidiacomv1beta1.GMSModeInterPod,
						ExtraClientPods: []nvidiacomv1beta1.GMSClientPodSpec{{Name: "client"}},
					},
				}
			}),
			wantCELErr: "spec.experimental.gpuMemoryService: Invalid value: extraClientPods is reserved for inter-pod GMS and is not implemented yet",
		},
		{
			name: "v1beta1 checkpoint job with checkpointRef is rejected by CEL",
			deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Spec.Experimental = &nvidiacomv1beta1.ExperimentalSpec{
					Checkpoint: &nvidiacomv1beta1.ComponentCheckpointConfig{
						Enabled:       true,
						CheckpointRef: new("existing-checkpoint"),
						Job:           &nvidiacomv1beta1.ComponentCheckpointJobConfig{},
					},
				}
			}),
			wantCELErr: "spec.experimental.checkpoint: Invalid value: checkpoint.job cannot be set when checkpointRef is specified",
		},

		// Shared v1alpha1 validation reached through standalone DCD admission.
		{
			name: "valid shared spec with all fields",
			deployment: alphaDCDWithSharedSpec(nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				Replicas: &validReplicas,
				Ingress: &nvidiacomv1alpha1.IngressSpec{
					Enabled: true,
					Host:    "example.com",
				},
				VolumeMounts: []nvidiacomv1alpha1.VolumeMount{
					{Name: "cache", MountPoint: "/cache"},
					{Name: "compilation", MountPoint: "/compilation-cache", UseAsCompilationCache: true},
				},
				SharedMemory: &nvidiacomv1alpha1.SharedMemorySpec{
					Size: resource.MustParse("1Gi"),
				},
			}),
		},
		{
			name: "v1beta1 checkpoint with inter-pod GMS and failover remains rejected",
			deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				enableBetaInterPodGMS(&dcd.Spec.DynamoComponentDeploymentSharedSpec)
				dcd.Spec.Experimental.Checkpoint = &nvidiacomv1beta1.ComponentCheckpointConfig{Enabled: true}
				dcd.Spec.Experimental.Failover = &nvidiacomv1beta1.FailoverSpec{
					Mode:       nvidiacomv1beta1.GMSModeInterPod,
					NumShadows: 1,
				}
			}),
			wantWebhookErrs: []string{
				"spec.experimental.checkpoint: Forbidden: Snapshot with gpuMemoryService.mode=InterPod is unsupported",
			},
		},
		{
			name: "empty dynamo namespace is accepted",
			deployment: alphaDCDWithSharedSpec(nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				DynamoNamespace: new(""),
			}),
		},
		{
			name: "disabled ingress does not require a host",
			deployment: alphaDCDWithSharedSpec(nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				Ingress: &nvidiacomv1alpha1.IngressSpec{},
			}),
		},
		{
			name: "disabled shared memory does not require a size",
			deployment: alphaDCDWithSharedSpec(nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				SharedMemory: &nvidiacomv1alpha1.SharedMemorySpec{Disabled: true},
			}),
		},
		{
			name: "vLLM ray service annotation reaches the webhook",
			deployment: alphaDCDWithSharedSpec(nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				Annotations: map[string]string{consts.KubeAnnotationVLLMDistributedExecutorBackend: "ray"},
			}),
		},
		{
			name: "vLLM mp service annotation reaches the webhook",
			deployment: alphaDCDWithSharedSpec(nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				Annotations: map[string]string{consts.KubeAnnotationVLLMDistributedExecutorBackend: "mp"},
			}),
		},
		{
			name: "invalid vLLM service annotation is rejected by the webhook",
			deployment: alphaDCDWithSharedSpec(nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				Annotations: map[string]string{consts.KubeAnnotationVLLMDistributedExecutorBackend: "invalid"},
			}),
			wantWebhookErrs: []string{`spec.annotations[nvidia.com/vllm-distributed-executor-backend]: Invalid value: "invalid": must be "mp" or "ray"`},
		},
		{
			name: "checkpoint without GMS is accepted",
			deployment: alphaDCDWithSharedSpec(nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: consts.ComponentTypeWorker,
				Checkpoint: &nvidiacomv1alpha1.ServiceCheckpointConfig{
					Enabled: true,
					Identity: &nvidiacomv1alpha1.DynamoCheckpointIdentity{
						Model:            "model",
						BackendFramework: admissionVLLMBackend,
					},
				},
			}),
		},
		{
			name: "disabled checkpoint with GMS is accepted",
			deployment: alphaDCDWithSharedSpec(nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: consts.ComponentTypeWorker,
				Resources:     workerGPU,
				Checkpoint:    &nvidiacomv1alpha1.ServiceCheckpointConfig{},
				GPUMemoryService: &nvidiacomv1alpha1.GPUMemoryServiceSpec{
					Enabled: true,
					Mode:    nvidiacomv1alpha1.GMSModeIntraPod,
				},
			}),
		},
		{
			name: "GMS extra client containers are accepted",
			deployment: alphaDCDWithSharedSpec(nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: consts.ComponentTypeWorker,
				Resources:     workerGPU,
				ExtraPodSpec: &nvidiacomv1alpha1.ExtraPodSpec{
					MainContainer: &corev1.Container{Image: "registry.example/runtime:1.1.0"},
					PodSpec: &corev1.PodSpec{Containers: []corev1.Container{{
						Name: "gms-loader", Image: "loader:latest",
					}}},
				},
				GPUMemoryService: &nvidiacomv1alpha1.GPUMemoryServiceSpec{
					Enabled:               true,
					Mode:                  nvidiacomv1alpha1.GMSModeIntraPod,
					ExtraClientContainers: []string{"gms-loader"},
				},
			}),
		},
		{
			name: "v1alpha1 checkpoint identity rejects lpu backend",
			deployment: alphaDCDForAdmission(func(dcd *nvidiacomv1alpha1.DynamoComponentDeployment) {
				dcd.Spec.Checkpoint = &nvidiacomv1alpha1.ServiceCheckpointConfig{
					Identity: &nvidiacomv1alpha1.DynamoCheckpointIdentity{
						Model:            "model",
						BackendFramework: "lpu",
					},
				}
			}),
			wantSchemaErr: `spec.checkpoint.identity.backendFramework: Unsupported value: "lpu": supported values: "vllm", "sglang", "trtllm"`,
		},
		{
			name: "v1beta1 checkpoint identity rejects lpu backend",
			deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Spec.Experimental = &nvidiacomv1beta1.ExperimentalSpec{
					Checkpoint: &nvidiacomv1beta1.ComponentCheckpointConfig{
						Identity: &nvidiacomv1beta1.DynamoCheckpointIdentity{
							Model:            "model",
							BackendFramework: "lpu",
						},
					},
				}
			}),
			wantSchemaErr: `spec.experimental.checkpoint.identity.backendFramework: Unsupported value: "lpu": supported values: "vllm", "sglang", "trtllm"`,
		},
		{
			name: "checkpoint target container name is validated by the source schema",
			deployment: alphaDCDWithSharedSpec(nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: consts.ComponentTypeWorker,
				Checkpoint: &nvidiacomv1alpha1.ServiceCheckpointConfig{
					Enabled:             true,
					TargetContainerName: "Bad_Name",
					Identity: &nvidiacomv1alpha1.DynamoCheckpointIdentity{
						Model:            "model",
						BackendFramework: admissionVLLMBackend,
					},
				},
			}),
			wantSchemaErr: `spec.checkpoint.targetContainerName: Invalid value: "Bad_Name": spec.checkpoint.targetContainerName in body should match '^[a-z0-9]([-a-z0-9]*[a-z0-9])?$'`,
		},
		{
			name: "GMS extra client container names are validated by the source schema",
			deployment: alphaDCDWithSharedSpec(nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: consts.ComponentTypeWorker,
				Resources:     workerGPU,
				GPUMemoryService: &nvidiacomv1alpha1.GPUMemoryServiceSpec{
					Enabled:               true,
					Mode:                  nvidiacomv1alpha1.GMSModeIntraPod,
					ExtraClientContainers: []string{"Bad_Name"},
				},
			}),
			wantSchemaErr: `spec.gpuMemoryService.extraClientContainers[0]: Invalid value: "Bad_Name": spec.gpuMemoryService.extraClientContainers[0] in body should match '^[a-z0-9]([-a-z0-9]*[a-z0-9])?$'`,
		},
		{
			name: "checkpoint job with checkpointRef is rejected by source CEL",
			deployment: alphaDCDWithSharedSpec(nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: consts.ComponentTypeWorker,
				Checkpoint: &nvidiacomv1alpha1.ServiceCheckpointConfig{
					Enabled:       true,
					CheckpointRef: new("existing-checkpoint"),
					Job:           &nvidiacomv1alpha1.ServiceCheckpointJobConfig{},
				},
			}),
			wantCELErr: "spec.checkpoint: Invalid value: checkpoint.job cannot be set when checkpointRef is specified",
		},
		{
			name: "deprecated checkpoint mode with checkpointRef is accepted",
			deployment: alphaDCDForAdmission(func(dcd *nvidiacomv1alpha1.DynamoComponentDeployment) {
				dcd.OwnerReferences = []metav1.OwnerReference{{
					APIVersion: nvidiacomv1alpha1.GroupVersion.String(),
					Kind:       "DynamoGraphDeployment",
					Name:       "graph",
					UID:        "graph-uid",
					Controller: new(true),
				}}
				dcd.Spec.Checkpoint = &nvidiacomv1alpha1.ServiceCheckpointConfig{
					Enabled:       true,
					Mode:          nvidiacomv1alpha1.CheckpointModeManual,
					CheckpointRef: new("existing-checkpoint"),
				}
			}),
		},
		{
			name: "checkpoint GMS clients require GMS",
			deployment: alphaDCDWithSharedSpec(nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: consts.ComponentTypeWorker,
				Checkpoint: &nvidiacomv1alpha1.ServiceCheckpointConfig{
					Enabled: true,
					Identity: &nvidiacomv1alpha1.DynamoCheckpointIdentity{
						Model:            "model",
						BackendFramework: admissionVLLMBackend,
					},
					Job: &nvidiacomv1alpha1.ServiceCheckpointJobConfig{
						GMSClientContainers: []string{"gms-saver"},
					},
				},
			}),
			wantWebhookErrs: []string{"spec.experimental.checkpoint.job.gmsClientContainers: Forbidden: requires gpuMemoryService to be set"},
		},
		{
			name: "checkpoint GMS client names are validated by the source schema",
			deployment: alphaDCDWithSharedSpec(nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: consts.ComponentTypeWorker,
				GPUMemoryService: &nvidiacomv1alpha1.GPUMemoryServiceSpec{
					Enabled: true,
					Mode:    nvidiacomv1alpha1.GMSModeIntraPod,
				},
				Checkpoint: &nvidiacomv1alpha1.ServiceCheckpointConfig{
					Identity: &nvidiacomv1alpha1.DynamoCheckpointIdentity{
						Model:            "model",
						BackendFramework: admissionVLLMBackend,
					},
					Job: &nvidiacomv1alpha1.ServiceCheckpointJobConfig{
						GMSClientContainers: []string{"Bad_Name"},
					},
				},
			}),
			wantSchemaErr: `spec.checkpoint.job.gmsClientContainers[0]: Invalid value: "Bad_Name": spec.checkpoint.job.gmsClientContainers[0] in body should match '^[a-z0-9]([-a-z0-9]*[a-z0-9])?$'`,
		},
		{
			name: "frontend sidecar without extra containers is accepted",
			deployment: alphaDCDWithSharedSpec(nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				FrontendSidecar: &nvidiacomv1alpha1.FrontendSidecarSpec{Image: "frontend:latest"},
			}),
		},
		{
			name: "frontend sidecar container-name collision is rejected",
			deployment: alphaDCDWithSharedSpec(nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				FrontendSidecar: &nvidiacomv1alpha1.FrontendSidecarSpec{Image: "frontend:latest"},
				ExtraPodSpec: &nvidiacomv1alpha1.ExtraPodSpec{
					PodSpec: &corev1.PodSpec{
						Containers: []corev1.Container{{Name: consts.FrontendSidecarContainerName, Image: "conflict:latest"}},
					},
					MainContainer: &corev1.Container{Name: consts.MainContainerName, Image: "main:1.1.0"},
				},
			}),
			wantWebhookErrs: []string{`spec.frontendSidecar: Forbidden: cannot inject frontend sidecar: a container named "sidecar-frontend" already exists in extraPodSpec.containers`},
		},
		{
			name: "frontend sidecar with non-conflicting containers is accepted",
			deployment: alphaDCDWithSharedSpec(nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				FrontendSidecar: &nvidiacomv1alpha1.FrontendSidecarSpec{Image: "frontend:latest"},
				ExtraPodSpec: &nvidiacomv1alpha1.ExtraPodSpec{
					PodSpec: &corev1.PodSpec{
						Containers: []corev1.Container{{Name: "other-sidecar", Image: "other:latest"}},
					},
					MainContainer: &corev1.Container{Name: consts.MainContainerName, Image: "main:1.1.0"},
				},
			}),
		},

		// GMS and failover compatibility rules.
		{
			name: "GMS rejects non-worker components",
			deployment: alphaDCDWithSharedSpec(nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: consts.ComponentTypeFrontend,
				Resources:     workerGPU,
				GPUMemoryService: &nvidiacomv1alpha1.GPUMemoryServiceSpec{
					Enabled: true,
				},
			}),
			wantWebhookErrs: []string{"spec.experimental.gpuMemoryService: Forbidden: GPU memory service is only supported for worker, prefill, or decode components"},
		},
		{
			name: "GMS requires a GPU",
			deployment: alphaDCDWithSharedSpec(nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType:    consts.ComponentTypeWorker,
				GPUMemoryService: &nvidiacomv1alpha1.GPUMemoryServiceSpec{Enabled: true},
			}),
			wantWebhookErrs: []string{"spec.experimental.gpuMemoryService: Forbidden: GPU memory service requires podTemplate.spec.containers[main].resources.limits.nvidia.com/gpu >= 1"},
		},
		{
			name: "GMS extra client container reference must resolve",
			deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				enableBetaIntraPodGMS(&dcd.Spec.DynamoComponentDeploymentSharedSpec)
				dcd.Spec.Experimental.GPUMemoryService.ExtraClientContainers = []string{"missing-client"}
			}),
			wantWebhookErrs: []string{`spec.experimental.gpuMemoryService.extraClientContainers[0]: Invalid value: "missing-client": does not name a container in podTemplate.spec.containers`},
		},
		{
			name: "GMS extra client container update reports one indexed cause",
			oldDeployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				enableBetaIntraPodGMS(&dcd.Spec.DynamoComponentDeploymentSharedSpec)
			}),
			deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				enableBetaIntraPodGMS(&dcd.Spec.DynamoComponentDeploymentSharedSpec)
				dcd.Spec.Experimental.GPUMemoryService.ExtraClientContainers = []string{"missing-client"}
			}),
			wantWebhookErrs: []string{`spec.experimental.gpuMemoryService.extraClientContainers[0]: Invalid value: "missing-client": does not name a container in podTemplate.spec.containers`},
		},
		{
			name: "GMS accepts GPU requests when limits are unset",
			deployment: alphaDCDWithSharedSpec(nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: consts.ComponentTypeWorker,
				Resources: &nvidiacomv1alpha1.Resources{
					Requests: &nvidiacomv1alpha1.ResourceItem{GPU: "1"},
				},
				GPUMemoryService: &nvidiacomv1alpha1.GPUMemoryServiceSpec{Enabled: true},
			}),
		},
		{
			name: "GMS rejects non-numeric GPU limits",
			deployment: alphaDCDWithSharedSpec(nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: consts.ComponentTypeWorker,
				Resources: &nvidiacomv1alpha1.Resources{
					Limits: &nvidiacomv1alpha1.ResourceItem{GPU: "not-a-number"},
				},
				GPUMemoryService: &nvidiacomv1alpha1.GPUMemoryServiceSpec{Enabled: true},
			}),
			wantWebhookErrs: []string{"spec.experimental.gpuMemoryService: Forbidden: GPU memory service requires podTemplate.spec.containers[main].resources.limits.nvidia.com/gpu >= 1"},
		},
		{
			name: "checkpoint GMS clients reject inter-pod GMS",
			deployment: alphaDCDWithSharedSpec(nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: consts.ComponentTypeWorker,
				Resources:     workerGPU,
				GPUMemoryService: &nvidiacomv1alpha1.GPUMemoryServiceSpec{
					Enabled: true,
					Mode:    nvidiacomv1alpha1.GMSModeInterPod,
				},
				Checkpoint: &nvidiacomv1alpha1.ServiceCheckpointConfig{
					Enabled: true,
					Identity: &nvidiacomv1alpha1.DynamoCheckpointIdentity{
						Model:            "model",
						BackendFramework: admissionVLLMBackend,
					},
					Job: &nvidiacomv1alpha1.ServiceCheckpointJobConfig{
						GMSClientContainers: []string{"gms-saver"},
					},
				},
			}),
			wantWebhookErrs: []string{
				"spec.experimental.checkpoint.job.gmsClientContainers: Forbidden: is only supported with gpuMemoryService.mode=IntraPod",
				"spec.experimental.checkpoint: Forbidden: Snapshot with gpuMemoryService.mode=InterPod is unsupported",
			},
		},
		{
			name: "checkpoint GMS clients accept intra-pod GMS",
			deployment: alphaDCDWithSharedSpec(nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: consts.ComponentTypeWorker,
				Resources:     workerGPU,
				GPUMemoryService: &nvidiacomv1alpha1.GPUMemoryServiceSpec{
					Enabled: true,
					Mode:    nvidiacomv1alpha1.GMSModeIntraPod,
				},
				Checkpoint: &nvidiacomv1alpha1.ServiceCheckpointConfig{
					Identity: &nvidiacomv1alpha1.DynamoCheckpointIdentity{
						Model:            "model",
						BackendFramework: admissionVLLMBackend,
					},
					Job: &nvidiacomv1alpha1.ServiceCheckpointJobConfig{
						GMSClientContainers: []string{"gms-saver"},
					},
				},
			}),
		},
		{
			name: "standalone inter-pod GMS is accepted",
			deployment: alphaDCDWithSharedSpec(nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: consts.ComponentTypeWorker,
				Resources:     workerGPU,
				GPUMemoryService: &nvidiacomv1alpha1.GPUMemoryServiceSpec{
					Enabled: true,
					Mode:    nvidiacomv1alpha1.GMSModeInterPod,
				},
			}),
		},
		{
			name: "intra-pod GMS is accepted",
			deployment: alphaDCDWithSharedSpec(nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: consts.ComponentTypeWorker,
				Resources:     workerGPU,
				GPUMemoryService: &nvidiacomv1alpha1.GPUMemoryServiceSpec{
					Enabled: true,
					Mode:    nvidiacomv1alpha1.GMSModeIntraPod,
				},
			}),
		},
		{
			name: "unset GMS mode is accepted",
			deployment: alphaDCDWithSharedSpec(nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType:    consts.ComponentTypeWorker,
				Resources:        workerGPU,
				GPUMemoryService: &nvidiacomv1alpha1.GPUMemoryServiceSpec{Enabled: true},
			}),
		},
		{
			name: "inter-pod failover requires GMS",
			deployment: alphaDCDWithSharedSpec(nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: consts.ComponentTypeWorker,
				Resources:     workerGPU,
				Failover: &nvidiacomv1alpha1.FailoverSpec{
					Enabled:    true,
					Mode:       nvidiacomv1alpha1.GMSModeInterPod,
					NumShadows: 1,
				},
			}),
			wantWebhookErrs: []string{`spec.failover: Forbidden: gpuMemoryService is required when failover mode is "InterPod"`},
		},
		{
			name: "inter-pod failover requires matching GMS mode",
			deployment: alphaDCDWithSharedSpec(nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: consts.ComponentTypeWorker,
				Resources:     workerGPU,
				GPUMemoryService: &nvidiacomv1alpha1.GPUMemoryServiceSpec{
					Enabled: true,
					Mode:    nvidiacomv1alpha1.GMSModeIntraPod,
				},
				Failover: &nvidiacomv1alpha1.FailoverSpec{
					Enabled:    true,
					Mode:       nvidiacomv1alpha1.GMSModeInterPod,
					NumShadows: 1,
				},
			}),
			wantWebhookErrs: []string{`spec.failover.mode: Invalid value: "InterPod": must match gpuMemoryService.mode "IntraPod"`},
		},
		{
			name: "matching inter-pod GMS failover permits configurable shadow counts",
			deployment: alphaDCDWithSharedSpec(nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: consts.ComponentTypeWorker,
				Resources:     workerGPU,
				GPUMemoryService: &nvidiacomv1alpha1.GPUMemoryServiceSpec{
					Enabled: true,
					Mode:    nvidiacomv1alpha1.GMSModeInterPod,
				},
				Failover: &nvidiacomv1alpha1.FailoverSpec{
					Enabled:    true,
					Mode:       nvidiacomv1alpha1.GMSModeInterPod,
					NumShadows: 2,
				},
			}),
		},
		{
			name: "disabled failover permits dormant shadow configuration",
			deployment: alphaDCDWithSharedSpec(nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: consts.ComponentTypeWorker,
				Resources:     workerGPU,
				GPUMemoryService: &nvidiacomv1alpha1.GPUMemoryServiceSpec{
					Enabled: true,
					Mode:    nvidiacomv1alpha1.GMSModeInterPod,
				},
				Failover: &nvidiacomv1alpha1.FailoverSpec{NumShadows: 2},
			}),
		},
		{
			name: "intra-pod failover rejects multiple shadows",
			deployment: alphaDCDWithSharedSpec(nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: consts.ComponentTypeWorker,
				Resources:     workerGPU,
				GPUMemoryService: &nvidiacomv1alpha1.GPUMemoryServiceSpec{
					Enabled: true,
					Mode:    nvidiacomv1alpha1.GMSModeIntraPod,
				},
				Failover: &nvidiacomv1alpha1.FailoverSpec{
					Enabled:    true,
					Mode:       nvidiacomv1alpha1.GMSModeIntraPod,
					NumShadows: 2,
				},
			}),
			wantWebhookErrs: []string{`spec.failover.numShadows: Invalid value: 2: is invalid for mode="intraPod": intraPod uses a fixed 1 primary + 1 shadow sidecar; use failover.mode="interPod" to configure numShadows`},
		},
		{
			name: "single-shadow intra-pod failover is accepted",
			deployment: alphaDCDWithSharedSpec(nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: consts.ComponentTypeWorker,
				Resources:     workerGPU,
				GPUMemoryService: &nvidiacomv1alpha1.GPUMemoryServiceSpec{
					Enabled: true,
					Mode:    nvidiacomv1alpha1.GMSModeIntraPod,
				},
				Failover: &nvidiacomv1alpha1.FailoverSpec{
					Enabled:    true,
					Mode:       nvidiacomv1alpha1.GMSModeIntraPod,
					NumShadows: 1,
				},
			}),
		},

		// Compatibility warnings.
		{
			name: "deprecated autoscaling emits a warning",
			deployment: alphaDCDWithSharedSpec(nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				Replicas: &validReplicas,
				//nolint:staticcheck // SA1019: Intentionally testing the deprecated compatibility warning.
				Autoscaling: &nvidiacomv1alpha1.Autoscaling{
					Enabled:     true,
					MinReplicas: 1,
					MaxReplicas: 10,
				},
			}),
			wantWarnings: []string{"spec.autoscaling is deprecated and ignored. Use DynamoGraphDeploymentScalingAdapter with HPA, KEDA, or Planner for autoscaling instead. See docs/kubernetes/autoscaling.md"},
		},
		{
			name: "deprecated dynamo namespace warning shows calculated namespace",
			deployment: alphaDCDForAdmission(func(dcd *nvidiacomv1alpha1.DynamoComponentDeployment) {
				dcd.Namespace = "hannahz"
				dcd.OwnerReferences = []metav1.OwnerReference{{
					APIVersion: nvidiacomv1alpha1.GroupVersion.String(),
					Kind:       "DynamoGraphDeployment",
					Name:       "trtllm-disagg",
					UID:        "test-owner",
				}}
				dcd.Spec.DynamoNamespace = new("my-custom-namespace")
			}),
			wantWarnings: []string{`spec.dynamoNamespace is deprecated and ignored. Value "my-custom-namespace" will be replaced with "hannahz-trtllm-disagg". Remove this field from your configuration`},
		},

		// EPP rules and their source-version ownership.
		{
			name: "v1alpha1 EPP cannot be multinode",
			deployment: alphaDCDWithSharedSpec(nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: consts.ComponentTypeEPP,
				Multinode:     &nvidiacomv1alpha1.MultinodeSpec{NodeCount: 2},
				ExtraPodSpec: &nvidiacomv1alpha1.ExtraPodSpec{
					MainContainer: &corev1.Container{Image: frontendImage150},
				},
			}),
			wantWebhookErrs: []string{
				"spec.multinode: Forbidden: multinode is supported only for worker, prefill, or decode components",
			},
		},
		{
			name: "v1alpha1 native Rust EPP accepts more than one replica",
			deployment: alphaDCDWithSharedSpec(nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: consts.ComponentTypeEPP,
				Replicas:      &validMinAvail,
				ExtraPodSpec: &nvidiacomv1alpha1.ExtraPodSpec{
					MainContainer: &corev1.Container{Image: frontendImage150},
				},
			}),
		},
		{
			name: "v1alpha1 legacy Go EPP still requires one replica",
			deployment: alphaDCDWithSharedSpec(nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: consts.ComponentTypeEPP,
				Replicas:      &validMinAvail,
				EPPConfig: &nvidiacomv1alpha1.EPPConfig{
					ConfigMapRef: &corev1.ConfigMapKeySelector{
						Name: "legacy-epp-config",
					},
				},
				ExtraPodSpec: &nvidiacomv1alpha1.ExtraPodSpec{
					MainContainer: &corev1.Container{Image: legacyEPPImage140},
				},
			}),
			wantWebhookErrs: []string{
				"spec.replicas: Invalid value: 2: EPP component must have exactly 1 replica",
			},
		},
		{
			name: "v1alpha1 native Rust EPP accepts a 1.5 image without eppConfig",
			deployment: alphaDCDWithSharedSpec(nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: consts.ComponentTypeEPP,
				Replicas:      &oneReplica,
				ExtraPodSpec: &nvidiacomv1alpha1.ExtraPodSpec{
					MainContainer: &corev1.Container{Image: frontendImage150},
				},
			}),
		},
		{
			name: "v1beta1 native Rust EPP accepts a 1.5 image without eppConfig",
			deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Spec.ComponentType = nvidiacomv1beta1.ComponentTypeEPP
				dcd.Spec.Replicas = &oneReplica
				dcd.Spec.RuntimeVersionOverride = ""
				dcd.Spec.PodTemplate.Spec.Containers[0].Image = frontendImage150
			}),
		},
		{
			name: "v1alpha1 legacy Go EPP accepts a 1.4 image with eppConfig",
			deployment: alphaDCDWithSharedSpec(nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: consts.ComponentTypeEPP,
				Replicas:      &oneReplica,
				EPPConfig: &nvidiacomv1alpha1.EPPConfig{
					ConfigMapRef: &corev1.ConfigMapKeySelector{
						Name: "legacy-epp-config",
					},
				},
				ExtraPodSpec: &nvidiacomv1alpha1.ExtraPodSpec{
					MainContainer: &corev1.Container{Image: legacyEPPImage140},
				},
			}),
		},
		{
			name: "v1beta1 legacy Go EPP accepts a 1.4 image with eppConfig",
			deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Spec.ComponentType = nvidiacomv1beta1.ComponentTypeEPP
				dcd.Spec.Replicas = &oneReplica
				dcd.Spec.RuntimeVersionOverride = ""
				dcd.Spec.PodTemplate.Spec.Containers[0].Image = legacyEPPImage140
				dcd.Spec.EPPConfig = &nvidiacomv1beta1.EPPConfig{
					ConfigMapRef: &corev1.ConfigMapKeySelector{
						Name: "legacy-epp-config",
					},
				}
			}),
		},
		{
			name: "v1alpha1 rejects eppConfig with a 1.5 image",
			deployment: alphaDCDWithSharedSpec(nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: consts.ComponentTypeEPP,
				Replicas:      &oneReplica,
				EPPConfig: &nvidiacomv1alpha1.EPPConfig{
					ConfigMapRef: &corev1.ConfigMapKeySelector{
						Name: "legacy-epp-config",
					},
				},
				ExtraPodSpec: &nvidiacomv1alpha1.ExtraPodSpec{
					MainContainer: &corev1.Container{Image: frontendImage150},
				},
			}),
			wantWebhookErrs: []string{"spec.eppConfig: Forbidden: must be omitted for native Rust EPP images with runtime version 1.5.0 or later"},
		},
		{
			name: "v1beta1 rejects eppConfig with a 1.5 image",
			deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Spec.ComponentType = nvidiacomv1beta1.ComponentTypeEPP
				dcd.Spec.Replicas = &oneReplica
				dcd.Spec.RuntimeVersionOverride = ""
				dcd.Spec.PodTemplate.Spec.Containers[0].Image = frontendImage150
				dcd.Spec.EPPConfig = &nvidiacomv1beta1.EPPConfig{
					ConfigMapRef: &corev1.ConfigMapKeySelector{
						Name: "legacy-epp-config",
					},
				}
			}),
			wantWebhookErrs: []string{"spec.eppConfig: Forbidden: must be omitted for native Rust EPP images with runtime version 1.5.0 or later"},
		},
		{
			name: "v1alpha1 rejects a 1.4 image without eppConfig",
			deployment: alphaDCDWithSharedSpec(nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: consts.ComponentTypeEPP,
				Replicas:      &oneReplica,
				ExtraPodSpec: &nvidiacomv1alpha1.ExtraPodSpec{
					MainContainer: &corev1.Container{Image: legacyEPPImage140},
				},
			}),
			wantWebhookErrs: []string{"spec.eppConfig: Required value: is required for legacy Go EPP images with runtime version earlier than 1.5.0"},
		},
		{
			name: "v1beta1 rejects a 1.4 image without eppConfig",
			deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Spec.ComponentType = nvidiacomv1beta1.ComponentTypeEPP
				dcd.Spec.Replicas = &oneReplica
				dcd.Spec.RuntimeVersionOverride = ""
				dcd.Spec.PodTemplate.Spec.Containers[0].Image = legacyEPPImage140
			}),
			wantWebhookErrs: []string{"spec.eppConfig: Required value: is required for legacy Go EPP images with runtime version earlier than 1.5.0"},
		},
		// EPP is never exempt from the runtime-version requirement: the eppConfig
		// contract is decided entirely by the resolved version, so an unresolvable
		// one is reported rather than admitted with no contract checked.
		{
			name: "v1beta1 EPP with an unresolvable image version requires runtimeVersionOverride",
			deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Spec.ComponentType = nvidiacomv1beta1.ComponentTypeEPP
				dcd.Spec.Replicas = &oneReplica
				dcd.Spec.RuntimeVersionOverride = ""
				dcd.Spec.PodTemplate.Spec.Containers[0].Image = "registry.example/dynamo-frontend:latest"
			}),
			wantWebhookErrs: []string{"spec.runtimeVersionOverride: Required value: is required when the specified Dynamo runtime container image has no parseable semantic-version tag"},
		},
		// eppConfig is deprecated but still served, so its shape rules keep
		// their coverage. The default 1.1.0 fixture image is a pre-1.5.0
		// legacy Go EPP runtime, where an eppConfig is expected and only its
		// shape is under test.
		{
			name: "v1alpha1 empty EPP config reaches and is rejected by the webhook",
			deployment: alphaDCDWithSharedSpec(nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: consts.ComponentTypeEPP,
				EPPConfig:     &nvidiacomv1alpha1.EPPConfig{},
			}),
			wantWebhookErrs: []string{"spec.eppConfig: Forbidden: exactly one of configMapRef or config is required"},
		},
		{
			name: "v1beta1 empty EPP config is rejected by source CEL",
			deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Spec.ComponentType = nvidiacomv1beta1.ComponentTypeEPP
				dcd.Spec.EPPConfig = &nvidiacomv1beta1.EPPConfig{}
			}),
			wantCELErr: "spec.eppConfig: Invalid value: exactly one of configMapRef or config must be specified",
		},
		{
			name: "v1alpha1 conflicting EPP config reaches and is rejected by the webhook",
			deployment: alphaDCDWithSharedSpec(nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: consts.ComponentTypeEPP,
				EPPConfig: &nvidiacomv1alpha1.EPPConfig{
					ConfigMapRef: &corev1.ConfigMapKeySelector{Name: "epp-config"},
					Config: &apixv1alpha1.EndpointPickerConfig{
						Plugins:            []apixv1alpha1.PluginSpec{},
						SchedulingProfiles: []apixv1alpha1.SchedulingProfile{},
					},
				},
			}),
			wantWebhookErrs: []string{"spec.eppConfig: Forbidden: exactly one of configMapRef or config is required"},
		},
		{
			name: "v1beta1 conflicting EPP config is rejected by source CEL",
			deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Spec.ComponentType = nvidiacomv1beta1.ComponentTypeEPP
				dcd.Spec.EPPConfig = &nvidiacomv1beta1.EPPConfig{
					ConfigMapRef: &corev1.ConfigMapKeySelector{Name: "epp-config"},
					Config: &apixv1alpha1.EndpointPickerConfig{
						Plugins:            []apixv1alpha1.PluginSpec{},
						SchedulingProfiles: []apixv1alpha1.SchedulingProfile{},
					},
				}
			}),
			wantCELErr: "spec.eppConfig: Invalid value: exactly one of configMapRef or config must be specified",
		},
		{
			name: "v1alpha1 EPP config map without a name reaches and is rejected by the webhook",
			deployment: alphaDCDWithSharedSpec(nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: consts.ComponentTypeEPP,
				EPPConfig: &nvidiacomv1alpha1.EPPConfig{
					ConfigMapRef: &corev1.ConfigMapKeySelector{},
				},
			}),
			wantWebhookErrs: []string{"spec.eppConfig.configMapRef.name: Required value: is required"},
		},
		{
			// eppConfig is only meaningful for an EPP component; the controller
			// silently ignores it on any other type, so CEL rejects it at
			// admission instead of letting it land as dead configuration.
			name: "v1beta1 rejects eppConfig on a non-epp component",
			deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Spec.EPPConfig = &nvidiacomv1beta1.EPPConfig{
					ConfigMapRef: &corev1.ConfigMapKeySelector{
						Name: "legacy-epp-config",
					},
				}
			}),
			wantCELErr: "spec: Invalid value: eppConfig may only be set when type is epp",
		},

		// Pair shared pod-template validation across both served source versions.
		{
			name: "v1beta1 sidecar without image is rejected by CEL",
			deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Spec.PodTemplate = &corev1.PodTemplateSpec{Spec: corev1.PodSpec{
					Containers: []corev1.Container{{Name: consts.MainContainerName}, {Name: "metrics"}},
				}}
			}),
			wantCELErr: "spec.podTemplate.spec.containers[1]: Invalid value: sidecar containers must specify a non-empty image",
		},
		{
			name: "v1alpha1 sidecar without image reaches the webhook",
			deployment: alphaDCDForAdmission(func(dcd *nvidiacomv1alpha1.DynamoComponentDeployment) {
				dcd.Spec.ExtraPodSpec = &nvidiacomv1alpha1.ExtraPodSpec{
					PodSpec: &corev1.PodSpec{
						Containers: []corev1.Container{{Name: "metrics"}},
					},
					MainContainer: &corev1.Container{Name: consts.MainContainerName, Image: "main:1.1.0"},
				}
			}),
		},
		{
			name: "v1beta1 init container without image is rejected by CEL",
			deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Spec.PodTemplate = &corev1.PodTemplateSpec{Spec: corev1.PodSpec{
					Containers:     []corev1.Container{{Name: consts.MainContainerName}},
					InitContainers: []corev1.Container{{Name: "prepare"}},
				}}
			}),
			wantCELErr: "spec.podTemplate.spec.initContainers[0]: Invalid value: init containers must specify a non-empty image",
		},
		{
			name: "v1alpha1 init container without image reaches the webhook",
			deployment: alphaDCDForAdmission(func(dcd *nvidiacomv1alpha1.DynamoComponentDeployment) {
				dcd.Spec.ExtraPodSpec = &nvidiacomv1alpha1.ExtraPodSpec{
					PodSpec: &corev1.PodSpec{
						InitContainers: []corev1.Container{{Name: "prepare"}},
					},
					MainContainer: &corev1.Container{Name: consts.MainContainerName, Image: "main:1.1.0"},
				}
			}),
		},
		{
			name: "v1beta1 invalid pod template backend annotation is rejected by CEL",
			deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Spec.PodTemplate = &corev1.PodTemplateSpec{
					Annotations: map[string]string{
						consts.KubeAnnotationVLLMDistributedExecutorBackend: "invalid",
					},
					Spec: corev1.PodSpec{Containers: []corev1.Container{{Name: consts.MainContainerName}}},
				}
			}),
			wantCELErr: "spec.podTemplate.metadata.annotations: Invalid value: podTemplate backend annotation must be mp or ray, case-insensitively",
		},
		{
			// Generated DCD pod metadata must survive structural pruning.
			name: "v1beta1 discovery annotation survives the generated DCD API server round trip",
			deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Spec.PodTemplate = &corev1.PodTemplateSpec{
					Annotations: map[string]string{
						consts.KubeAnnotationVLLMDistributedExecutorBackend: "RaY",
						consts.KubeAnnotationDynamoKubeDiscoveryMode:        "container",
					},
					Spec: corev1.PodSpec{Containers: []corev1.Container{{Name: consts.MainContainerName, Image: "main:1.1.0"}}},
				}
			}),
			wantPodAnnotations: map[string]string{
				consts.KubeAnnotationVLLMDistributedExecutorBackend: "RaY",
				consts.KubeAnnotationDynamoKubeDiscoveryMode:        "container",
			},
		},
		{
			name: "v1alpha1 invalid extra pod metadata annotation reaches the webhook",
			deployment: alphaDCDForAdmission(func(dcd *nvidiacomv1alpha1.DynamoComponentDeployment) {
				dcd.Spec.ExtraPodMetadata = &nvidiacomv1alpha1.ExtraPodMetadata{
					Annotations: map[string]string{consts.KubeAnnotationVLLMDistributedExecutorBackend: "invalid"},
				}
			}),
		},
		{
			name:       "valid v1beta1 deployment reaches the v1beta1 webhook",
			deployment: betaDCDForAdmission(nil),
		},
		{
			name: "v1alpha1 update without changes reaches the webhook",
			oldDeployment: alphaDCDForAdmission(func(dcd *nvidiacomv1alpha1.DynamoComponentDeployment) {
				dcd.Spec.BackendFramework = admissionSGLangBackend
			}),
			deployment: alphaDCDForAdmission(func(dcd *nvidiacomv1alpha1.DynamoComponentDeployment) {
				dcd.Spec.BackendFramework = admissionSGLangBackend
			}),
		},
		{
			name:          "v1beta1 update without changes reaches the v1beta1 webhook",
			oldDeployment: betaDCDForAdmission(nil),
			deployment:    betaDCDForAdmission(nil),
		},
		// Backend framework resolution. Admission runs the resolution that
		// rendering runs, so a component rendering cannot resolve is never admitted.
		{
			name: "backend framework that disagrees with the worker command is rejected",
			deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Spec.BackendFramework = admissionVLLMBackend
				dcd.Spec.PodTemplate.Spec.Containers[0].Command = []string{"python3", "-m", "dynamo.sglang"}
			}),
			wantWebhookErrs: []string{`spec.backendFramework: Invalid value: "vllm": backend framework mismatch: detected "sglang" from command but explicitly configured as "vllm"`},
		},
		{
			name: "worker command that launches two backend frameworks is rejected",
			deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Spec.BackendFramework = ""
				dcd.Spec.PodTemplate.Spec.Containers[0].Command = []string{"sh", "-c", "python3 -m dynamo.vllm; python3 -m dynamo.sglang"}
			}),
			wantWebhookErrs: []string{`spec.backendFramework: Invalid value: "": could not determine backend framework: multiple backend frameworks detected from command: [sglang vllm]`},
		},
		{
			name:               "unchanged stored backend framework mismatch is rejected on update",
			seedWithoutWebhook: true,
			oldDeployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Spec.BackendFramework = admissionVLLMBackend
				dcd.Spec.PodTemplate.Spec.Containers[0].Command = []string{"python3", "-m", "dynamo.sglang"}
			}),
			deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Spec.BackendFramework = admissionVLLMBackend
				dcd.Spec.PodTemplate.Spec.Containers[0].Command = []string{"python3", "-m", "dynamo.sglang"}
				dcd.Labels = map[string]string{"updated": "true"}
			}),
			wantWebhookErrs: []string{`spec.backendFramework: Invalid value: "vllm": backend framework mismatch: detected "sglang" from command but explicitly configured as "vllm"`},
		},
		{
			name: "backend framework that matches the worker command is admitted",
			deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Spec.BackendFramework = admissionVLLMBackend
				dcd.Spec.PodTemplate.Spec.Containers[0].Command = []string{"python3", "-m", "dynamo.vllm"}
			}),
		},
		{
			name: "v1alpha1 converted backend framework that disagrees with the worker command is rejected",
			deployment: alphaDCDForAdmission(func(dcd *nvidiacomv1alpha1.DynamoComponentDeployment) {
				dcd.Spec.BackendFramework = admissionVLLMBackend
				dcd.Spec.ExtraPodSpec.MainContainer.Command = []string{"python3", "-m", "dynamo.sglang"}
			}),
			wantWebhookErrs: []string{`spec.backendFramework: Invalid value: "vllm": backend framework mismatch: detected "sglang" from command but explicitly configured as "vllm"`},
		},
		{
			name: "v1alpha1 backend framework update reaches and is rejected by the webhook",
			oldDeployment: alphaDCDForAdmission(func(dcd *nvidiacomv1alpha1.DynamoComponentDeployment) {
				dcd.Spec.BackendFramework = admissionSGLangBackend
			}),
			deployment: alphaDCDForAdmission(func(dcd *nvidiacomv1alpha1.DynamoComponentDeployment) {
				dcd.Spec.BackendFramework = admissionVLLMBackend
			}),
			wantWebhookErrs: []string{`spec.backendFramework: Invalid value: "vllm": is immutable and cannot be changed after creation`},
			wantWarnings:    []string{"Changing spec.backendFramework may cause unexpected behavior"},
		},
		{
			name: "v1beta1 backend framework update reaches and is rejected by the v1beta1 webhook",
			oldDeployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Spec.BackendFramework = admissionSGLangBackend
			}),
			deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Spec.BackendFramework = admissionVLLMBackend
			}),
			wantWebhookErrs: []string{`spec.backendFramework: Invalid value: "vllm": is immutable and cannot be changed after creation`},
			wantWarnings:    []string{"Changing spec.backendFramework may cause unexpected behavior"},
		},
		{
			name: "v1alpha1 replicas update reaches the webhook",
			oldDeployment: alphaDCDForAdmission(func(dcd *nvidiacomv1alpha1.DynamoComponentDeployment) {
				dcd.Spec.BackendFramework = admissionSGLangBackend
				dcd.Spec.Replicas = &oneReplica
			}),
			deployment: alphaDCDForAdmission(func(dcd *nvidiacomv1alpha1.DynamoComponentDeployment) {
				dcd.Spec.BackendFramework = admissionSGLangBackend
				dcd.Spec.Replicas = &validReplicas
			}),
		},
		{
			name: "v1beta1 replicas update reaches the v1beta1 webhook",
			oldDeployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Spec.Replicas = &oneReplica
			}),
			deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Spec.Replicas = &validReplicas
			}),
		},
		{
			// Unchanged compliant legacy pair: an unrelated field change
			// (replicas stays 1 here; only exercising the update path) must
			// not re-trigger the image/eppConfig compatibility check.
			name: "v1beta1 unchanged legacy image and eppConfig pair remains allowed on update",
			oldDeployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Spec.ComponentType = nvidiacomv1beta1.ComponentTypeEPP
				dcd.Spec.Replicas = &oneReplica
				dcd.Spec.RuntimeVersionOverride = ""
				dcd.Spec.PodTemplate.Spec.Containers[0].Image = legacyEPPImage140
				dcd.Spec.EPPConfig = &nvidiacomv1beta1.EPPConfig{
					ConfigMapRef: &corev1.ConfigMapKeySelector{
						Name: "legacy-epp-config",
					},
				}
			}),
			deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Spec.ComponentType = nvidiacomv1beta1.ComponentTypeEPP
				dcd.Spec.Replicas = &oneReplica
				dcd.Spec.RuntimeVersionOverride = ""
				dcd.Spec.PodTemplate.Spec.Containers[0].Image = legacyEPPImage140
				dcd.Spec.EPPConfig = &nvidiacomv1beta1.EPPConfig{
					ConfigMapRef: &corev1.ConfigMapKeySelector{
						Name: "legacy-epp-config",
					},
				}
			}),
		},
		{
			name:               "v1beta1 unrelated update ratchets an identical pre-existing native image and eppConfig mismatch",
			seedWithoutWebhook: true,
			oldDeployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Spec.ComponentType = nvidiacomv1beta1.ComponentTypeEPP
				dcd.Spec.Replicas = &oneReplica
				dcd.Spec.RuntimeVersionOverride = ""
				dcd.Spec.PodTemplate.Spec.Containers[0].Image = frontendImage150
				dcd.Spec.EPPConfig = &nvidiacomv1beta1.EPPConfig{
					ConfigMapRef: &corev1.ConfigMapKeySelector{Name: "legacy-epp-config"},
				}
			}),
			deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Labels = map[string]string{"updated": "true"}
				dcd.Spec.ComponentType = nvidiacomv1beta1.ComponentTypeEPP
				dcd.Spec.Replicas = &oneReplica
				dcd.Spec.RuntimeVersionOverride = ""
				dcd.Spec.PodTemplate.Spec.Containers[0].Image = frontendImage150
				dcd.Spec.EPPConfig = &nvidiacomv1beta1.EPPConfig{
					ConfigMapRef: &corev1.ConfigMapKeySelector{Name: "legacy-epp-config"},
				}
			}),
		},
		{
			// type is immutable once set, so the only transition into EPP starts
			// from an unset type; it must still validate the complete contract.
			name: "v1beta1 setting a previously unset component type to EPP validates the complete runtime contract",
			oldDeployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Spec.ComponentType = ""
				dcd.Spec.RuntimeVersionOverride = ""
				dcd.Spec.PodTemplate.Spec.Containers[0].Image = legacyEPPImage140
			}),
			deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Spec.ComponentType = nvidiacomv1beta1.ComponentTypeEPP
				dcd.Spec.Replicas = &oneReplica
				dcd.Spec.RuntimeVersionOverride = ""
				dcd.Spec.PodTemplate.Spec.Containers[0].Image = legacyEPPImage140
			}),
			wantWebhookErrs: []string{"spec.eppConfig: Required value: is required for legacy Go EPP images with runtime version earlier than 1.5.0"},
		},
		{
			name:               "v1beta1 changing eppConfig on a pre-existing native mismatch is rejected",
			seedWithoutWebhook: true,
			oldDeployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Spec.ComponentType = nvidiacomv1beta1.ComponentTypeEPP
				dcd.Spec.Replicas = &oneReplica
				dcd.Spec.RuntimeVersionOverride = ""
				dcd.Spec.PodTemplate.Spec.Containers[0].Image = frontendImage150
				dcd.Spec.EPPConfig = &nvidiacomv1beta1.EPPConfig{
					ConfigMapRef: &corev1.ConfigMapKeySelector{Name: "legacy-epp-config"},
				}
			}),
			deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Spec.ComponentType = nvidiacomv1beta1.ComponentTypeEPP
				dcd.Spec.Replicas = &oneReplica
				dcd.Spec.RuntimeVersionOverride = ""
				dcd.Spec.PodTemplate.Spec.Containers[0].Image = frontendImage150
				dcd.Spec.EPPConfig = &nvidiacomv1beta1.EPPConfig{
					ConfigMapRef: &corev1.ConfigMapKeySelector{Name: "changed-epp-config"},
				}
			}),
			wantWebhookErrs: []string{"spec.eppConfig: Forbidden: must be omitted for native Rust EPP images with runtime version 1.5.0 or later"},
		},
		{
			// Split update: eppConfig cleared but the image stays at the
			// legacy 1.4 tag -- the Go EPP binary would start with no
			// CLI flags/config mount. Must be rejected even though the
			// image field itself did not change.
			name: "v1beta1 clearing eppConfig while image stays legacy is rejected on update",
			oldDeployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Spec.ComponentType = nvidiacomv1beta1.ComponentTypeEPP
				dcd.Spec.Replicas = &oneReplica
				dcd.Spec.RuntimeVersionOverride = ""
				dcd.Spec.PodTemplate.Spec.Containers[0].Image = legacyEPPImage140
				dcd.Spec.EPPConfig = &nvidiacomv1beta1.EPPConfig{
					ConfigMapRef: &corev1.ConfigMapKeySelector{
						Name: "legacy-epp-config",
					},
				}
			}),
			deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Spec.ComponentType = nvidiacomv1beta1.ComponentTypeEPP
				dcd.Spec.Replicas = &oneReplica
				dcd.Spec.RuntimeVersionOverride = ""
				dcd.Spec.PodTemplate.Spec.Containers[0].Image = legacyEPPImage140
			}),
			wantWebhookErrs: []string{"spec.eppConfig: Required value: is required for legacy Go EPP images with runtime version earlier than 1.5.0"},
		},
		{
			// Split update: eppConfig added while the image stays at a
			// native Rust EPP 1.5 tag -- the Rust binary would get handed a
			// legacy config mount it never reads. Must be rejected even
			// though the image field itself did not change.
			name: "v1beta1 adding eppConfig while image stays native Rust is rejected on update",
			oldDeployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Spec.ComponentType = nvidiacomv1beta1.ComponentTypeEPP
				dcd.Spec.Replicas = &oneReplica
				dcd.Spec.RuntimeVersionOverride = ""
				dcd.Spec.PodTemplate.Spec.Containers[0].Image = frontendImage150
			}),
			deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Spec.ComponentType = nvidiacomv1beta1.ComponentTypeEPP
				dcd.Spec.Replicas = &oneReplica
				dcd.Spec.RuntimeVersionOverride = ""
				dcd.Spec.PodTemplate.Spec.Containers[0].Image = frontendImage150
				dcd.Spec.EPPConfig = &nvidiacomv1beta1.EPPConfig{
					ConfigMapRef: &corev1.ConfigMapKeySelector{
						Name: "legacy-epp-config",
					},
				}
			}),
			wantWebhookErrs: []string{"spec.eppConfig: Forbidden: must be omitted for native Rust EPP images with runtime version 1.5.0 or later"},
		},
		{
			// Atomic migration: image and eppConfig change together, in the
			// same update, from a compliant legacy pair to a compliant
			// native pair. Must be accepted -- only the new tuple matters.
			name: "v1beta1 atomic migration from legacy image with eppConfig to native image without it is accepted",
			oldDeployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Spec.ComponentType = nvidiacomv1beta1.ComponentTypeEPP
				dcd.Spec.Replicas = &oneReplica
				dcd.Spec.RuntimeVersionOverride = ""
				dcd.Spec.PodTemplate.Spec.Containers[0].Image = legacyEPPImage140
				dcd.Spec.EPPConfig = &nvidiacomv1beta1.EPPConfig{
					ConfigMapRef: &corev1.ConfigMapKeySelector{
						Name: "legacy-epp-config",
					},
				}
			}),
			deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Spec.ComponentType = nvidiacomv1beta1.ComponentTypeEPP
				dcd.Spec.Replicas = &oneReplica
				dcd.Spec.RuntimeVersionOverride = ""
				dcd.Spec.PodTemplate.Spec.Containers[0].Image = frontendImage150
			}),
		},
		{
			// Atomic rollback: the reverse migration, in one update. Must
			// also be accepted.
			name: "v1beta1 atomic rollback from native image to legacy image with eppConfig is accepted",
			oldDeployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Spec.ComponentType = nvidiacomv1beta1.ComponentTypeEPP
				dcd.Spec.Replicas = &oneReplica
				dcd.Spec.RuntimeVersionOverride = ""
				dcd.Spec.PodTemplate.Spec.Containers[0].Image = frontendImage150
			}),
			deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Spec.ComponentType = nvidiacomv1beta1.ComponentTypeEPP
				dcd.Spec.Replicas = &oneReplica
				dcd.Spec.RuntimeVersionOverride = ""
				dcd.Spec.PodTemplate.Spec.Containers[0].Image = legacyEPPImage140
				dcd.Spec.EPPConfig = &nvidiacomv1beta1.EPPConfig{
					ConfigMapRef: &corev1.ConfigMapKeySelector{
						Name: "legacy-epp-config",
					},
				}
			}),
		},
		{
			// v1alpha1 side of the same split-update rejection.
			name: "v1alpha1 clearing eppConfig while image stays legacy is rejected on update",
			oldDeployment: alphaDCDWithSharedSpec(nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: consts.ComponentTypeEPP,
				Replicas:      &oneReplica,
				EPPConfig: &nvidiacomv1alpha1.EPPConfig{
					ConfigMapRef: &corev1.ConfigMapKeySelector{
						Name: "legacy-epp-config",
					},
				},
				ExtraPodSpec: &nvidiacomv1alpha1.ExtraPodSpec{
					MainContainer: &corev1.Container{Image: legacyEPPImage140},
				},
			}),
			deployment: alphaDCDWithSharedSpec(nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: consts.ComponentTypeEPP,
				Replicas:      &oneReplica,
				ExtraPodSpec: &nvidiacomv1alpha1.ExtraPodSpec{
					MainContainer: &corev1.Container{Image: legacyEPPImage140},
				},
			}),
			wantWebhookErrs: []string{"spec.eppConfig: Required value: is required for legacy Go EPP images with runtime version earlier than 1.5.0"},
		},
		{
			// v1alpha1 side of the same atomic-migration acceptance.
			name: "v1alpha1 atomic migration from legacy image with eppConfig to native image without it is accepted",
			oldDeployment: alphaDCDWithSharedSpec(nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: consts.ComponentTypeEPP,
				Replicas:      &oneReplica,
				EPPConfig: &nvidiacomv1alpha1.EPPConfig{
					ConfigMapRef: &corev1.ConfigMapKeySelector{
						Name: "legacy-epp-config",
					},
				},
				ExtraPodSpec: &nvidiacomv1alpha1.ExtraPodSpec{
					MainContainer: &corev1.Container{Image: legacyEPPImage140},
				},
			}),
			deployment: alphaDCDWithSharedSpec(nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: consts.ComponentTypeEPP,
				Replicas:      &oneReplica,
				ExtraPodSpec: &nvidiacomv1alpha1.ExtraPodSpec{
					MainContainer: &corev1.Container{Image: frontendImage150},
				},
			}),
		},
		{
			name:               "v1beta1 unchanged legacy frontend multinode survives an unrelated update",
			seedWithoutWebhook: true,
			oldDeployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Spec.ComponentType = nvidiacomv1beta1.ComponentTypeFrontend
				dcd.Spec.Multinode = &nvidiacomv1beta1.MultinodeSpec{NodeCount: 2}
			}),
			deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Spec.ComponentType = nvidiacomv1beta1.ComponentTypeFrontend
				dcd.Spec.Multinode = &nvidiacomv1beta1.MultinodeSpec{NodeCount: 2}
				dcd.Labels = map[string]string{"updated": "true"}
			}),
		},
		{
			name:               "v1beta1 legacy frontend multinode can be removed",
			seedWithoutWebhook: true,
			oldDeployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Spec.ComponentType = nvidiacomv1beta1.ComponentTypeFrontend
				dcd.Spec.Multinode = &nvidiacomv1beta1.MultinodeSpec{NodeCount: 2}
			}),
			deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Spec.ComponentType = nvidiacomv1beta1.ComponentTypeFrontend
			}),
		},
		{
			name:               "v1beta1 legacy frontend multinode cannot change node count",
			seedWithoutWebhook: true,
			oldDeployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Spec.ComponentType = nvidiacomv1beta1.ComponentTypeFrontend
				dcd.Spec.Multinode = &nvidiacomv1beta1.MultinodeSpec{NodeCount: 2}
			}),
			deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Spec.ComponentType = nvidiacomv1beta1.ComponentTypeFrontend
				dcd.Spec.Multinode = &nvidiacomv1beta1.MultinodeSpec{NodeCount: 3}
			}),
			wantWebhookErrs: []string{
				"spec.multinode: Forbidden: multinode is supported only for worker, prefill, or decode components",
			},
		},
		{
			name:          "v1beta1 multinode layout change is rejected by the shared update validator",
			oldDeployment: betaDCDForAdmission(nil),
			deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Spec.Multinode = &nvidiacomv1beta1.MultinodeSpec{NodeCount: 2}
			}),
			wantWebhookErrs: []string{`spec.multinode: Invalid value: {"nodeCount":2}: cannot change node topology between single-node and multi-node after creation`},
		},
		{
			name: "v1beta1 multinode node count is immutable",
			oldDeployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Spec.Multinode = &nvidiacomv1beta1.MultinodeSpec{NodeCount: 2}
			}),
			deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Spec.Multinode = &nvidiacomv1beta1.MultinodeSpec{NodeCount: 3}
			}),
			wantWebhookErrs: []string{"spec.multinode.nodeCount: Invalid value: 3: " + apivalidation.FieldImmutableErrorMsg},
		},
		{
			name: "v1alpha1 multinode node count is immutable after conversion",
			oldDeployment: alphaDCDForAdmission(func(dcd *nvidiacomv1alpha1.DynamoComponentDeployment) {
				dcd.Spec.Multinode = &nvidiacomv1alpha1.MultinodeSpec{NodeCount: 2}
			}),
			deployment: alphaDCDForAdmission(func(dcd *nvidiacomv1alpha1.DynamoComponentDeployment) {
				dcd.Spec.Multinode = &nvidiacomv1alpha1.MultinodeSpec{NodeCount: 3}
			}),
			wantWebhookErrs: []string{"spec.multinode.nodeCount: Invalid value: 3: " + apivalidation.FieldImmutableErrorMsg},
		},
		{
			name: "v1beta1 implicit to semantically equivalent explicit roles is allowed",
			oldDeployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Spec.Multinode = &nvidiacomv1beta1.MultinodeSpec{NodeCount: 2}
			}),
			deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				setBetaExplicitMultinodeRoles(&dcd.Spec.DynamoComponentDeploymentSharedSpec, 2)
			}),
		},
		{
			name: "v1beta1 explicit to semantically equivalent implicit roles is allowed",
			oldDeployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				setBetaExplicitMultinodeRoles(&dcd.Spec.DynamoComponentDeploymentSharedSpec, 2)
			}),
			deployment: betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
				dcd.Spec.Multinode = &nvidiacomv1beta1.MultinodeSpec{NodeCount: 2}
			}),
		},
		{
			name:               "v1alpha1 update aggregates create and DCD-specific update errors",
			seedWithoutWebhook: true,
			oldDeployment: alphaDCDWithSharedSpec(nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: consts.ComponentTypeWorker,
				Replicas:      &oneReplica,
				MinAvailable:  &oneReplica,
				Resources:     workerGPU,
				GPUMemoryService: &nvidiacomv1alpha1.GPUMemoryServiceSpec{
					Enabled: true,
					Mode:    nvidiacomv1alpha1.GMSModeInterPod,
				},
				Failover: &nvidiacomv1alpha1.FailoverSpec{
					Enabled:    true,
					Mode:       nvidiacomv1alpha1.GMSModeInterPod,
					NumShadows: 1,
				},
			}),
			deployment: alphaDCDWithSharedSpec(nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: consts.ComponentTypeWorker,
				Replicas:      &oneReplica,
				MinAvailable:  &oneReplica,
				Resources:     workerGPU,
				GPUMemoryService: &nvidiacomv1alpha1.GPUMemoryServiceSpec{
					Enabled: true,
					Mode:    nvidiacomv1alpha1.GMSModeInterPod,
				},
				Failover: &nvidiacomv1alpha1.FailoverSpec{
					Enabled:    true,
					Mode:       nvidiacomv1alpha1.GMSModeInterPod,
					NumShadows: 2,
				},
			}),
			wantWebhookErrs: []string{
				"spec.minAvailable: Forbidden: is currently supported only for Grove-backed DynamoGraphDeployment components",
				"spec.experimental.failover.numShadows: Invalid value: 2: is immutable for inter-pod GMS failover; delete and recreate the DynamoComponentDeployment to change it",
			},
		},
	}

	// DCD admission forwards the backend and enforces complete role templates for each supported backend.
	for _, backend := range []string{admissionSGLangBackend, admissionVLLMBackend, admissionTRTLLMBackend} {
		tests = append(tests,
			dcdAdmissionTestCase{name: backend + " sidecar multinode DCD rejects a component template", deployment: multinodeSidecarDCDForAdmission(t, backend, false, false, false), wantWebhookErrs: []string{`spec.roles: Required value: multinode sidecars require complete leader and worker podTemplates`}},
			dcdAdmissionTestCase{name: backend + " sidecar multinode DCD accepts complete roles", deployment: multinodeSidecarDCDForAdmission(t, backend, false, true, false)},
			dcdAdmissionTestCase{name: backend + " sidecar multinode DCD alpha accepts complete roles", deployment: multinodeSidecarDCDForAdmission(t, backend, true, true, false)},
		)
	}

	// Origin remains immutable through either served API, including legacy absence.
	for _, alpha := range []bool{false, true} {
		created := betaDCDForAdmission(func(dcd *nvidiacomv1beta1.DynamoComponentDeployment) {
			dcd.Annotations = map[string]string{consts.KubeAnnotationDynamoOperatorOriginVersion: "not-semver"}
		})
		var submitted runtime.Object = created
		if alpha {
			converted := &nvidiacomv1alpha1.DynamoComponentDeployment{}
			require.NoError(t, converted.ConvertFrom(created))
			submitted = converted
		}
		tests = append(tests, dcdAdmissionTestCase{name: fmt.Sprintf("origin alpha=%t CREATE overwrites authored origin", alpha), deployment: submitted, wantOriginVersion: new("1.6.0")})
		for _, origin := range []struct{ name, old, new string }{
			{"legacy unrelated update", "", ""},
			{"legacy invalid origin unrelated update", "custom-build", "custom-build"},
			{"cannot repair legacy invalid origin", "custom-build", "1.7.0"},
			{"cannot remove legacy invalid origin", "custom-build", ""},
			{"cannot backfill origin", "", "1.7.0"},
			{"cannot change origin", "1.6.0", "1.7.0"},
			{"cannot remove origin", "1.6.0", ""},
		} {
			old := betaDCDForAdmission(nil)
			if origin.old != "" {
				old.Annotations = map[string]string{consts.KubeAnnotationDynamoOperatorOriginVersion: origin.old}
			}
			updated := old.DeepCopy()
			updated.Annotations = map[string]string{"example.com/unrelated": "edit"}
			if origin.new != "" {
				updated.Annotations[consts.KubeAnnotationDynamoOperatorOriginVersion] = origin.new
			}
			seed := old.DeepCopy()
			seed.Annotations = map[string]string{consts.KubeAnnotationDynamoOperatorOriginVersion: "1.6.0"}
			tc := dcdAdmissionTestCase{name: fmt.Sprintf("origin alpha=%t %s", alpha, origin.name), oldDeployment: old, oldBeforeUpdate: seed, deployment: updated, seedWithoutWebhook: true}
			if alpha {
				oldAlpha := &nvidiacomv1alpha1.DynamoComponentDeployment{}
				newAlpha := &nvidiacomv1alpha1.DynamoComponentDeployment{}
				seedAlpha := &nvidiacomv1alpha1.DynamoComponentDeployment{}
				require.NoError(t, seedAlpha.ConvertFrom(seed))
				require.NoError(t, oldAlpha.ConvertFrom(old))
				require.NoError(t, newAlpha.ConvertFrom(updated))
				tc.oldDeployment, tc.oldBeforeUpdate, tc.deployment = oldAlpha, seedAlpha, newAlpha
			}
			if origin.old != origin.new {
				badValue := fmt.Sprintf("%q", origin.new)
				if origin.new == "" {
					badValue = "null"
				}
				tc.wantWebhookErrs = []string{"metadata.annotations[" + consts.KubeAnnotationDynamoOperatorOriginVersion + "]: Invalid value: " + badValue + ": " + apivalidation.FieldImmutableErrorMsg}
			}
			tests = append(tests, tc)
		}
	}

	tests = append(tests, componentLabelDCDAdmissionCases(t)...)

	t.Log("Add complete-probe cases to the admission table for both API versions")
	for _, placement := range []string{"main", "frontend sidecar", "role"} {
		beta := betaDCDForAdmission(nil)
		alpha := alphaDCDForAdmission(nil)
		betaSpec := &beta.Spec.DynamoComponentDeploymentSharedSpec
		alphaSpec := &alpha.Spec.DynamoComponentDeploymentSharedSpec
		betaPath := field.NewPath("spec")
		alphaPath := field.NewPath("spec")
		betaContainer := &betaSpec.PodTemplate.Spec.Containers[0]
		alphaContainer := alphaSpec.ExtraPodSpec.MainContainer

		// Select a representative container in each source-version template.
		switch placement {
		case "main":
			betaPath = betaPath.Child("podTemplate", "spec", "containers").Index(0)
			alphaPath = alphaPath.Child("extraPodSpec", "mainContainer")
		case "frontend sidecar":
			betaSpec.FrontendSidecar = new("frontend")
			betaSpec.PodTemplate.Spec.Containers = append(betaSpec.PodTemplate.Spec.Containers, corev1.Container{Name: "frontend", Image: frontendImage150})
			betaContainer = &betaSpec.PodTemplate.Spec.Containers[1]
			betaPath = betaPath.Child("podTemplate", "spec", "containers").Index(1)
			alphaSpec.ExtraPodSpec.PodSpec = &corev1.PodSpec{Containers: []corev1.Container{{Name: "frontend", Image: frontendImage150}}}
			alphaContainer = &alphaSpec.ExtraPodSpec.Containers[0]
			alphaPath = alphaPath.Child("extraPodSpec", "containers").Index(0)
		case "role":
			setBetaExplicitMultinodeRoleTemplates(betaSpec, 2)
			betaContainer = &betaSpec.Roles[1].PodTemplate.Spec.Containers[0]
			betaPath = betaPath.Child("roles").Index(1).Child("podTemplate", "spec", "containers").Index(0)
			setAlphaExplicitMultinodeRoleTemplates(alphaSpec, 2)
			alphaContainer = &alphaSpec.Roles[0].PodTemplate.Spec.Containers[0]
			alphaPath = alphaPath.Child("roles").Index(0).Child("podTemplate", "spec", "containers").Index(0)
		}

		// Keep the shared probe cases on the resource's production admission path.
		probeCases := containerProbeAdmissionCases(beta, betaContainer, betaPath)
		probeCases = append(probeCases, containerProbeAdmissionCases(alpha, alphaContainer, alphaPath)...)
		for _, probeCase := range probeCases {
			tests = append(tests, dcdAdmissionTestCase{
				name: probeCase.name, deployment: probeCase.deployment,
				oldDeployment: probeCase.oldDeployment, wantCELErr: probeCase.wantCELErr,
			})
		}
	}

	t.Log("Add root environment uniqueness, origin selection and ratcheting cases in both APIs")
	tests = append(tests, environmentDCDAdmissionCases(t)...)

	t.Log("Accept Retune wiring only for graph-controlled Planner components")
	tests = append(tests, retuneDCDAdmissionCases(t)...)

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			gates := features.Gates{Checkpoint: !tt.checkpointOff, LWS: tt.lwsEnabled}
			test := admissionTestCase{
				object:              tt.deployment,
				username:            tt.username,
				oldObject:           tt.oldDeployment,
				oldBeforeUpdate:     tt.oldBeforeUpdate,
				gates:               gates,
				seedWithoutWebhook:  tt.seedWithoutWebhook,
				seedWithoutMutation: tt.seedWithoutMutation,
				wantSchemaError:     tt.wantSchemaErr,
				wantCELError:        tt.wantCELErr,
				wantWebhookErrors:   tt.wantWebhookErrs,
				wantWarnings:        tt.wantWarnings,
			}
			if tt.checkpointOff && tt.oldDeployment != nil {
				seedGates := gates
				seedGates.Checkpoint = true
				test.seedGates = &seedGates
			}
			actual := runAdmissionTest(t, test)
			if tt.wantOriginVersion != nil {
				require.Equal(t, *tt.wantOriginVersion, actual.GetAnnotations()[consts.KubeAnnotationDynamoOperatorOriginVersion])
			}
			if tt.wantPodAnnotations != nil || tt.wantRoleReplicas != nil {
				actualDCD := admittedBetaDCD(t, actual)
				if tt.wantRoleReplicas != nil {
					t.Log("Verify admission persisted the defaulted multinode role replicas")
					actualRoleReplicas := make(map[string]int32, len(actualDCD.Spec.Roles))
					for i := range actualDCD.Spec.Roles {
						role := &actualDCD.Spec.Roles[i]
						actualRoleReplicas[role.Name] = k8sptr.Deref(role.Replicas, 0)
					}
					if !maps.Equal(actualRoleReplicas, tt.wantRoleReplicas) {
						t.Fatalf("role replicas = %v, want %v", actualRoleReplicas, tt.wantRoleReplicas)
					}
				}
				if tt.wantPodAnnotations == nil {
					return
				}

				t.Log("Verify the API server preserved embedded pod-template annotations")
				if actualDCD.Spec.PodTemplate == nil {
					t.Fatal("admitted DCD has no spec.podTemplate")
				}
				if got := actualDCD.Spec.PodTemplate.Annotations; !maps.Equal(got, tt.wantPodAnnotations) {
					t.Fatalf("spec.podTemplate.metadata.annotations = %v, want %v", got, tt.wantPodAnnotations)
				}
			}
		})
	}
}

func admittedBetaDCD(t *testing.T, actual *unstructured.Unstructured) *nvidiacomv1beta1.DynamoComponentDeployment {
	t.Helper()
	beta := &nvidiacomv1beta1.DynamoComponentDeployment{}
	if actual.GetAPIVersion() == nvidiacomv1beta1.GroupVersion.String() {
		if err := runtime.DefaultUnstructuredConverter.FromUnstructured(actual.Object, beta); err != nil {
			t.Fatalf("convert admitted v1beta1 DCD: %v", err)
		}
		return beta
	}

	alpha := &nvidiacomv1alpha1.DynamoComponentDeployment{}
	if err := runtime.DefaultUnstructuredConverter.FromUnstructured(actual.Object, alpha); err != nil {
		t.Fatalf("convert admitted v1alpha1 DCD: %v", err)
	}
	if err := alpha.ConvertTo(beta); err != nil {
		t.Fatalf("convert admitted DCD to v1beta1: %v", err)
	}
	return beta
}

func alphaDCDForAdmission(
	mutate func(*nvidiacomv1alpha1.DynamoComponentDeployment),
) *nvidiacomv1alpha1.DynamoComponentDeployment {
	dcd := &nvidiacomv1alpha1.DynamoComponentDeployment{
		APIVersion: nvidiacomv1alpha1.GroupVersion.String(),
		Kind:       "DynamoComponentDeployment",
		Name:       "worker", Namespace: "default",
		Spec: nvidiacomv1alpha1.DynamoComponentDeploymentSpec{
			BackendFramework: admissionVLLMBackend,
			DynamoComponentDeploymentSharedSpec: nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				ServiceName:            "worker",
				RuntimeVersionOverride: "1.1.0",
				ComponentType:          consts.ComponentTypeWorker,
				ExtraPodSpec: &nvidiacomv1alpha1.ExtraPodSpec{
					MainContainer: &corev1.Container{Image: "registry.example/runtime:1.1.0"},
				},
			},
		},
	}
	if mutate != nil {
		mutate(dcd)
	}
	return dcd
}

func alphaDCDWithSharedSpec(
	spec nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec,
) *nvidiacomv1alpha1.DynamoComponentDeployment {
	return alphaDCDForAdmission(func(dcd *nvidiacomv1alpha1.DynamoComponentDeployment) {
		defaultExtraPodSpec := dcd.Spec.ExtraPodSpec
		dcd.Spec.DynamoComponentDeploymentSharedSpec = spec
		// admission requires that the main image is set
		if dcd.Spec.ExtraPodSpec == nil {
			dcd.Spec.ExtraPodSpec = defaultExtraPodSpec
		}
	})
}

func betaDCDForAdmission(
	mutate func(*nvidiacomv1beta1.DynamoComponentDeployment),
) *nvidiacomv1beta1.DynamoComponentDeployment {
	dcd := &nvidiacomv1beta1.DynamoComponentDeployment{
		APIVersion: nvidiacomv1beta1.GroupVersion.String(),
		Kind:       "DynamoComponentDeployment",
		Name:       "worker", Namespace: "default",
		Spec: nvidiacomv1beta1.DynamoComponentDeploymentSpec{
			BackendFramework: admissionVLLMBackend,
			DynamoComponentDeploymentSharedSpec: nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{
				ComponentName:          "worker",
				RuntimeVersionOverride: "1.1.0",
				ComponentType:          nvidiacomv1beta1.ComponentTypeWorker,
				PodTemplate: &corev1.PodTemplateSpec{Spec: corev1.PodSpec{
					Containers: []corev1.Container{{Name: consts.MainContainerName, Image: "registry.example/runtime:1.1.0"}},
				}},
			},
		},
	}
	if mutate != nil {
		mutate(dcd)
	}
	return dcd
}

// nativeDCDForAdmission builds a user-authored native-sidecar topology in either API version.
func nativeDCDForAdmission(t *testing.T, alpha bool, mutate func(*nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec)) runtime.Object {
	t.Helper()
	object := betaDCDForAdmission(nil)
	component := &object.Spec.DynamoComponentDeploymentSharedSpec
	component.RuntimeVersionOverride = ""
	component.PodTemplate.Spec.Containers[0].Image = "engine:latest"
	component.PodTemplate.Spec.InitContainers = []corev1.Container{{Name: "runtime", Image: "runtime:1.5.0", RestartPolicy: k8sptr.To(corev1.ContainerRestartPolicyAlways)}}
	if mutate != nil {
		mutate(component)
	}
	if !alpha {
		return object
	}
	spoke := &nvidiacomv1alpha1.DynamoComponentDeployment{}
	if err := spoke.ConvertFrom(object); err != nil {
		t.Fatal(err)
	}
	return spoke
}

func componentLabelDCDAdmissionCases(t *testing.T) []dcdAdmissionTestCase {
	t.Helper()
	var tests []dcdAdmissionTestCase

	t.Log("Check alpha component labels on both Deployment and LWS paths")
	longComponentLabel := strings.Repeat("a", 64)
	labelErrors := map[string][]string{
		longComponentLabel: {fmt.Sprintf("spec.serviceName: Invalid value: %q: generated %s label value is invalid: %s", longComponentLabel, consts.KubeLabelDynamoComponent, strings.Join(k8svalidation.IsValidLabelValue(longComponentLabel), "; "))},
		"Kelvin":           {fmt.Sprintf("spec.serviceName: Invalid value: %q: generated %s label value is invalid: %s", "Kelvin", consts.KubeLabelDynamoComponent, strings.Join(k8svalidation.IsValidLabelValue("Kelvin"), "; "))},
	}
	for _, multinode := range []*nvidiacomv1alpha1.MultinodeSpec{nil, {NodeCount: 2}} {
		for _, name := range []string{longComponentLabel, "Kelvin", "Qwen3-0.6B"} {
			object := alphaDCDForAdmission(func(dcd *nvidiacomv1alpha1.DynamoComponentDeployment) {
				dcd.Spec.ServiceName = name
				dcd.Spec.Multinode = multinode.DeepCopy()
			})
			tests = append(tests, dcdAdmissionTestCase{name: fmt.Sprintf("alpha component label %q LWS=%t", name, multinode != nil), deployment: object, lwsEnabled: multinode != nil, wantWebhookErrs: labelErrors[name]})
		}
	}

	t.Log("Validate converted component labels when alpha serviceName is omitted")
	for _, nameLength := range []int{63, 64} {
		alpha := alphaDCDForAdmission(func(dcd *nvidiacomv1alpha1.DynamoComponentDeployment) {
			dcd.Name = strings.Repeat("a", nameLength)
			dcd.Spec.ServiceName = ""
			dcd.Spec.Multinode = &nvidiacomv1alpha1.MultinodeSpec{NodeCount: 2}
			dcd.Spec.Annotations = map[string]string{consts.KubeAnnotationDynamoDiscoveryBackend: "etcd"}
		})
		tests = append(tests, dcdAdmissionTestCase{name: fmt.Sprintf("alpha omitted serviceName uses converted %d-character component label", nameLength), deployment: alpha, lwsEnabled: true, wantWebhookErrs: labelErrors[alpha.Name]})

		// A represented beta component name overrides the fallback preserved by alpha conversion.
		beta := &nvidiacomv1beta1.DynamoComponentDeployment{}
		require.NoError(t, alpha.ConvertTo(beta))
		beta.Spec.ComponentName = "worker"
		tests = append(tests, dcdAdmissionTestCase{name: fmt.Sprintf("beta represented component name replaces alpha %d-character fallback", nameLength), deployment: beta, lwsEnabled: true})
	}

	t.Log("Preserve unchanged alpha label failures during maintenance")
	legacyLabel := alphaDCDForAdmission(func(dcd *nvidiacomv1alpha1.DynamoComponentDeployment) {
		dcd.Spec.ServiceName = strings.Repeat("a", 64)
	})
	labelMaintenance := legacyLabel.DeepCopy()
	labelMaintenance.Labels = map[string]string{"updated": "true"}
	tests = append(tests, dcdAdmissionTestCase{name: "legacy alpha component label permits maintenance", seedWithoutWebhook: true, oldDeployment: legacyLabel, deployment: labelMaintenance})

	return tests
}
