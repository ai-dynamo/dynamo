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
	"errors"
	"strings"
	"testing"

	nvidiacomv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1alpha1"
	nvidiacomv1beta1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	nvidiacomv1beta2 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta2"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/features"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/gpu"
	batchv1 "k8s.io/api/batch/v1"
	corev1 "k8s.io/api/core/v1"
	apiextensionsv1 "k8s.io/apiextensions-apiserver/pkg/apis/apiextensions/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/util/validation/field"
)

const alternateAdmissionModel = "Qwen/Qwen3-8B"

func TestDynamoGraphDeploymentRequestValidator_Validate(t *testing.T) {
	overridesPath := field.NewPath("spec", "aisim", "inputOverrides")
	const malformedNull = "$null must be the boolean true and the only object field"
	const deprecatedV1beta1ComponentNames = `{
		"apiVersion":"nvidia.com/v1beta1",
		"kind":"DynamoGraphDeployment",
		"spec":{"components":[
			{"name":"VllmWorker"},
			{"name":"TRTLLMPrefillWorker"},
			{"name":"SGLangDecodeWorker"}
		]}
	}`
	const deprecatedV1alpha1ServiceNames = `{
		"apiVersion":"nvidia.com/v1alpha1",
		"kind":"DynamoGraphDeployment",
		"spec":{"services":{"VllmDecodeWorker":{},"TRTLLMDecodeWorker":{}}}
	}`
	const deprecatedUpdateComponentName = `{
		"apiVersion":"nvidia.com/v1beta1",
		"kind":"DynamoGraphDeployment",
		"spec":{"components":[{"name":"VllmPrefillWorker"}]}
	}`

	discoveredH200 := gpu.GPUInfo{System: "h200_sxm", GPUsPerNode: 8, NodesWithGPUs: 1, TotalGPUs: 8, SelectedShapeGPUs: 8}
	discoveredH100 := gpu.GPUInfo{System: "h100_sxm", GPUsPerNode: 8, NodesWithGPUs: 1, TotalGPUs: 8, SelectedShapeGPUs: 8}

	tests := []struct {
		name               string
		request            runtime.Object
		oldRequest         runtime.Object
		gpuDiscovery       bool
		seedWithoutWebhook bool
		// discovered and discoveryErr are what cluster GPU discovery reports while the case
		// runs; beforeUpdate may change them between the seed and the update.
		discovered   gpu.GPUInfo
		discoveryErr error
		beforeUpdate func(*testing.T)
		// check inspects the object the API server returned.
		check           func(*testing.T, *unstructured.Unstructured)
		wantImage       string
		wantSchemaErr   string
		wantCELErr      string
		wantStatusErr   string
		wantWebhook     []string
		wantFieldErrors field.ErrorList
		wantWarnings    []string
	}{
		// Source-version schema, CEL, and conversion boundaries.
		{
			name: "valid v1beta1 request is defaulted",
			request: betaDGDRForAdmission(func(request *nvidiacomv1beta1.DynamoGraphDeploymentRequest) {
				request.Spec.Image = ""
				request.Spec.RuntimeVersionOverride = ""
			}),
			gpuDiscovery: true,
			wantImage:    "nvcr.io/nvidia/ai-dynamo/dynamo-planner:1.6.0",
		},
		{
			name: "custom image requires runtime version override",
			request: betaDGDRForAdmission(func(request *nvidiacomv1beta1.DynamoGraphDeploymentRequest) {
				request.Spec.RuntimeVersionOverride = ""
			}),
			gpuDiscovery: true,
			wantWebhook: []string{
				"spec.runtimeVersionOverride: Required value: is required when spec.image has no parseable semantic-version tag",
			},
		},
		{
			name: "credential opt-in rejects a pinned older profiler image",
			request: betaDGDRForAdmission(func(request *nvidiacomv1beta1.DynamoGraphDeploymentRequest) {
				request.Spec.Image = "nvcr.io/nvidia/ai-dynamo/dynamo-planner:1.5.0"
				request.Spec.RuntimeVersionOverride = ""
				request.Spec.Overrides = &nvidiacomv1beta1.OverridesSpec{OmitHuggingFaceTokenSecretRefs: true}
			}),
			gpuDiscovery: true,
			wantWebhook: []string{
				`spec.overrides.omitHuggingFaceTokenSecretRefs: Invalid value: "nvcr.io/nvidia/ai-dynamo/dynamo-planner:1.5.0": requires a profiler image with Dynamo version 1.6.0 or newer; image resolves to version 1.5.0`,
			},
		},
		{
			name: "credential opt-in rejects an older profiler image pinned through the profiling job override",
			request: betaDGDRForAdmission(func(request *nvidiacomv1beta1.DynamoGraphDeploymentRequest) {
				request.Spec.Image = "nvcr.io/nvidia/ai-dynamo/dynamo-planner:1.7.0"
				request.Spec.RuntimeVersionOverride = ""
				request.Spec.Overrides = &nvidiacomv1beta1.OverridesSpec{
					OmitHuggingFaceTokenSecretRefs: true,
					ProfilingJob: &batchv1.JobSpec{
						Template: corev1.PodTemplateSpec{
							Spec: corev1.PodSpec{
								Containers: []corev1.Container{
									{Name: consts.ProfilerContainerName, Image: "nvcr.io/nvidia/ai-dynamo/dynamo-planner:1.5.0"},
								},
							},
						},
					},
				}
			}),
			gpuDiscovery: true,
			wantWebhook: []string{
				`spec.overrides.omitHuggingFaceTokenSecretRefs: Invalid value: "nvcr.io/nvidia/ai-dynamo/dynamo-planner:1.5.0": requires a profiler image with Dynamo version 1.6.0 or newer; image resolves to version 1.5.0`,
			},
		},
		{
			name: "credential opt-in rejects an unversioned profiler image without a version source",
			request: betaDGDRForAdmission(func(request *nvidiacomv1beta1.DynamoGraphDeploymentRequest) {
				request.Spec.Image = "registry.example.com/profiler:latest"
				request.Spec.RuntimeVersionOverride = ""
				request.Spec.Overrides = &nvidiacomv1beta1.OverridesSpec{OmitHuggingFaceTokenSecretRefs: true}
			}),
			gpuDiscovery: true,
			wantWebhook: []string{
				"spec.runtimeVersionOverride: Required value: is required when spec.image has no parseable semantic-version tag",
				`spec.overrides.omitHuggingFaceTokenSecretRefs: Invalid value: "registry.example.com/profiler:latest": requires a profiler image with a parseable semantic-version tag, or spec.runtimeVersionOverride, to verify profiler support: could not resolve a Dynamo version from image "registry.example.com/profiler:latest"`,
			},
		},
		{
			name: "credential opt-in admits an unversioned profiler image with an explicit runtime version override",
			request: betaDGDRForAdmission(func(request *nvidiacomv1beta1.DynamoGraphDeploymentRequest) {
				request.Spec.RuntimeVersionOverride = "1.6.0"
				request.Spec.Overrides = &nvidiacomv1beta1.OverridesSpec{OmitHuggingFaceTokenSecretRefs: true}
			}),
			gpuDiscovery: true,
		},
		{
			name: "credential opt-in admits a current profiler image",
			request: betaDGDRForAdmission(func(request *nvidiacomv1beta1.DynamoGraphDeploymentRequest) {
				request.Spec.Image = "nvcr.io/nvidia/ai-dynamo/dynamo-planner:1.6.0"
				request.Spec.RuntimeVersionOverride = ""
				request.Spec.Overrides = &nvidiacomv1beta1.OverridesSpec{OmitHuggingFaceTokenSecretRefs: true}
			}),
			gpuDiscovery: true,
		},
		{
			name: "credential opt-in revalidates when an update pins an older profiler image",
			oldRequest: betaDGDRForAdmission(func(request *nvidiacomv1beta1.DynamoGraphDeploymentRequest) {
				request.Spec.Image = "nvcr.io/nvidia/ai-dynamo/dynamo-planner:1.7.0"
				request.Spec.RuntimeVersionOverride = ""
				request.Spec.Overrides = &nvidiacomv1beta1.OverridesSpec{OmitHuggingFaceTokenSecretRefs: true}
			}),
			request: betaDGDRForAdmission(func(request *nvidiacomv1beta1.DynamoGraphDeploymentRequest) {
				request.Spec.Image = "nvcr.io/nvidia/ai-dynamo/dynamo-planner:1.5.0"
				request.Spec.RuntimeVersionOverride = ""
				request.Spec.Overrides = &nvidiacomv1beta1.OverridesSpec{OmitHuggingFaceTokenSecretRefs: true}
			}),
			gpuDiscovery: true,
			wantWebhook: []string{
				`spec.overrides.omitHuggingFaceTokenSecretRefs: Invalid value: "nvcr.io/nvidia/ai-dynamo/dynamo-planner:1.5.0": requires a profiler image with Dynamo version 1.6.0 or newer; image resolves to version 1.5.0`,
			},
		},
		{
			name: "runtime version override must be canonical semver core",
			request: betaDGDRForAdmission(func(request *nvidiacomv1beta1.DynamoGraphDeploymentRequest) {
				request.Spec.RuntimeVersionOverride = "1.2"
			}),
			gpuDiscovery:  true,
			wantSchemaErr: `spec.runtimeVersionOverride: Invalid value: "1.2": spec.runtimeVersionOverride in body should match '^(0|[1-9][0-9]{0,3})\.(0|[1-9][0-9]{0,3})\.(0|[1-9][0-9]{0,3})$'`,
		},
		{
			name:         "valid v1alpha1 request converts through the production path",
			request:      alphaDGDRForAdmission(nil),
			gpuDiscovery: true,
		},
		{
			name:       "v1beta2 create bypasses legacy v1beta1 validation",
			request:    beta2DGDRForAdmission(setBeta2AdmissionHardware),
			discovered: discoveredH100,
		},
		{
			name:       "v1beta2 update bypasses legacy v1beta1 validation",
			oldRequest: beta2DGDRForAdmission(setBeta2AdmissionHardware),
			request: beta2DGDRForAdmission(func(request *nvidiacomv1beta2.DynamoGraphDeploymentRequest) {
				setBeta2AdmissionHardware(request)
				request.Labels = map[string]string{"updated": "true"}
			}),
			discovered: discoveredH100,
		},
		{
			name: "v1beta2 accepts explicit rerun intent",
			request: v1beta2DGDRForAdmission(func(spec map[string]any) {
				spec["rerun"] = map[string]any{"reason": "repeat after catalog refresh"}
			}),
			gpuDiscovery: true,
			discovered:   discoveredH200,
		},
		{
			name: "v1beta2 accepts a partial beta DGD override",
			request: beta2DGDRForAdmission(func(request *nvidiacomv1beta2.DynamoGraphDeploymentRequest) {
				setBeta2AdmissionHardware(request)
				request.Spec.Overrides = &nvidiacomv1beta2.OverridesSpec{DGD: &runtime.RawExtension{Raw: []byte(`{"apiVersion":"nvidia.com/v1beta1","kind":"DynamoGraphDeployment","spec":{"components":[{"name":"worker","replicas":2}]}}`)}}
			}),
		},
		{
			name: "v1beta2 rejects alpha overrides and incorrect kind independently",
			request: beta2DGDRForAdmission(func(request *nvidiacomv1beta2.DynamoGraphDeploymentRequest) {
				setBeta2AdmissionHardware(request)
				request.Spec.Overrides = &nvidiacomv1beta2.OverridesSpec{DGD: &runtime.RawExtension{Raw: []byte(`{"apiVersion":"nvidia.com/v1alpha1","kind":"ConfigMap","spec":{}}`)}}
			}),
			wantWebhook: []string{
				`spec.overrides.dgd.apiVersion: Unsupported value: "nvidia.com/v1alpha1": supported values: "nvidia.com/v1beta1"`,
				`spec.overrides.dgd.kind: Unsupported value: "ConfigMap": supported values: "DynamoGraphDeployment"`,
			},
		},
		{
			name: "v1beta2 rejects a DGD status override",
			request: beta2DGDRForAdmission(func(request *nvidiacomv1beta2.DynamoGraphDeploymentRequest) {
				setBeta2AdmissionHardware(request)
				request.Spec.Overrides = &nvidiacomv1beta2.OverridesSpec{DGD: &runtime.RawExtension{Raw: []byte(`{"apiVersion":"nvidia.com/v1beta1","kind":"DynamoGraphDeployment","status":{}}`)}}
			}),
			wantWebhook: []string{`spec.overrides.dgd.status: Forbidden: DGD status cannot be overridden`},
		},
		{
			name:       "v1beta2 update rejects an alpha override",
			oldRequest: beta2DGDRForAdmission(setBeta2AdmissionHardware),
			request: beta2DGDRForAdmission(func(request *nvidiacomv1beta2.DynamoGraphDeploymentRequest) {
				setBeta2AdmissionHardware(request)
				request.Spec.Overrides = &nvidiacomv1beta2.OverridesSpec{DGD: &runtime.RawExtension{Raw: []byte(`{"apiVersion":"nvidia.com/v1alpha1","kind":"DynamoGraphDeployment","spec":{}}`)}}
			}),
			discovered:  discoveredH100,
			wantWebhook: []string{`spec.overrides.dgd.apiVersion: Unsupported value: "nvidia.com/v1alpha1": supported values: "nvidia.com/v1beta1"`},
		},
		{
			name:       "v1beta2 update accepts a beta override",
			oldRequest: beta2DGDRForAdmission(setBeta2AdmissionHardware),
			request: beta2DGDRForAdmission(func(request *nvidiacomv1beta2.DynamoGraphDeploymentRequest) {
				setBeta2AdmissionHardware(request)
				request.Spec.Overrides = &nvidiacomv1beta2.OverridesSpec{DGD: &runtime.RawExtension{Raw: []byte(`{"apiVersion":"nvidia.com/v1beta1","kind":"DynamoGraphDeployment","spec":{"components":[{"name":"worker","replicas":2}]}}`)}}
			}),
			discovered: discoveredH100,
		},
		{
			name: "v1beta1 empty native representation is rejected by envelope validation",
			request: betaDGDRForAdmission(func(request *nvidiacomv1beta1.DynamoGraphDeploymentRequest) {
				request.Spec.Model = ""
			}),
			gpuDiscovery: true,
			wantCELErr:   `spec: Invalid value: exactly one of native v1beta1 fields or v1beta2 must be specified`,
		},
		{
			name: "v1beta2 envelope rejects runtime version override",
			request: betaDGDRForAdmission(func(request *nvidiacomv1beta1.DynamoGraphDeploymentRequest) {
				request.Spec = nvidiacomv1beta1.DynamoGraphDeploymentRequestSpec{
					RuntimeVersionOverride: "1.1.0",
					V1Beta2: &apiextensionsv1.JSON{
						Raw: []byte(`{"model":{"name":"Qwen/Qwen3-0.6B"}}`),
					},
				}
			}),
			gpuDiscovery: true,
			wantCELErr:   `spec: Invalid value: v1beta2 is mutually exclusive with native v1beta1 fields`,
		},
		{
			name: "v1beta1 SLA optimization enum is rejected by source schema",
			request: betaDGDRForAdmission(func(request *nvidiacomv1beta1.DynamoGraphDeploymentRequest) {
				optimization := nvidiacomv1beta1.OptimizationType("cost")
				request.Spec.SLA = &nvidiacomv1beta1.SLASpec{OptimizationType: &optimization}
			}),
			gpuDiscovery:  true,
			wantSchemaErr: `spec.sla.optimizationType: Unsupported value: "cost": supported values: "latency", "throughput"`,
		},
		{
			name: "v1alpha1 backend enum is rejected by source schema before conversion",
			request: alphaDGDRForAdmission(func(request *nvidiacomv1alpha1.DynamoGraphDeploymentRequest) {
				request.Spec.Backend = "unknown"
			}),
			gpuDiscovery:  true,
			wantSchemaErr: `spec.backend: Unsupported value: "unknown": supported values: "auto", "vllm", "sglang", "trtllm"`,
		},

		// Structural create rules.
		{
			name: "DGD-only metadata annotations are ignored",
			request: betaDGDRForAdmission(func(request *nvidiacomv1beta1.DynamoGraphDeploymentRequest) {
				request.Annotations = map[string]string{consts.KubeAnnotationDynamoOperatorOriginVersion: "not-semver"}
			}),
			gpuDiscovery: true,
		},
		{
			name: "thorough search requires a concrete backend",
			request: betaDGDRForAdmission(func(request *nvidiacomv1beta1.DynamoGraphDeploymentRequest) {
				request.Spec.Backend = nvidiacomv1beta1.BackendTypeAuto
				request.Spec.SearchStrategy = nvidiacomv1beta1.SearchStrategyThorough
			}),
			gpuDiscovery: true,
			wantWebhook: []string{
				`spec.searchStrategy: Invalid value: "thorough": is incompatible with spec.backend "auto"; set spec.backend to a specific backend (sglang, trtllm, or vllm)`,
			},
		},
		{
			name:         "GPU discovery permits omitted hardware",
			request:      betaDGDRForAdmission(nil),
			gpuDiscovery: true,
		},
		{
			name:    "disabled GPU discovery requires manual hardware",
			request: betaDGDRForAdmission(nil),
			wantWebhook: []string{
				"spec.hardware: Required value: GPU hardware configuration is required when GPU discovery is disabled",
			},
		},
		{
			name: "manual hardware permits disabled GPU discovery",
			request: betaDGDRForAdmission(func(request *nvidiacomv1beta1.DynamoGraphDeploymentRequest) {
				request.Spec.Hardware = &nvidiacomv1beta1.HardwareSpec{GPUSKU: nvidiacomv1beta1.GPUSKUTypeH100SXM}
			}),
		},
		{
			name: "B300 hardware is admitted",
			request: betaDGDRForAdmission(func(request *nvidiacomv1beta1.DynamoGraphDeploymentRequest) {
				request.Spec.Hardware = &nvidiacomv1beta1.HardwareSpec{GPUSKU: nvidiacomv1beta1.GPUSKUTypeB300SXM}
			}),
		},
		{
			name: "Vera Rubin NVL72 hardware is admitted",
			request: betaDGDRForAdmission(func(request *nvidiacomv1beta1.DynamoGraphDeploymentRequest) {
				request.Spec.Hardware = &nvidiacomv1beta1.HardwareSpec{GPUSKU: nvidiacomv1beta1.GPUSKUTypeVRNVL72}
			}),
		},
		{
			name: "canonical GB200 hardware is admitted",
			request: betaDGDRForAdmission(func(request *nvidiacomv1beta1.DynamoGraphDeploymentRequest) {
				request.Spec.Hardware = &nvidiacomv1beta1.HardwareSpec{GPUSKU: nvidiacomv1beta1.GPUSKUTypeGB200}
			}),
		},
		{
			name: "independent create failures aggregate in API declaration order",
			request: betaDGDRForAdmission(func(request *nvidiacomv1beta1.DynamoGraphDeploymentRequest) {
				request.Spec.Backend = nvidiacomv1beta1.BackendTypeAuto
				request.Spec.SearchStrategy = nvidiacomv1beta1.SearchStrategyThorough
			}),
			wantWebhook: []string{
				"spec.hardware: Required value: GPU hardware configuration is required when GPU discovery is disabled",
				`spec.searchStrategy: Invalid value: "thorough": is incompatible with spec.backend "auto"; set spec.backend to a specific backend (sglang, trtllm, or vllm)`,
			},
		},

		// Compatibility warnings.
		{
			name: "deprecated GB200 SXM SKU warns",
			request: betaDGDRForAdmission(func(request *nvidiacomv1beta1.DynamoGraphDeploymentRequest) {
				//nolint:staticcheck // SA1019: Exercise admission of the deprecated API value.
				request.Spec.Hardware = &nvidiacomv1beta1.HardwareSpec{GPUSKU: nvidiacomv1beta1.GPUSKUTypeGB200SXM}
			}),
			gpuDiscovery: true,
			wantWarnings: []string{
				`spec.hardware.gpuSku: "gb200_sxm" is deprecated; use "gb200". The legacy value will be removed in a future release`,
			},
		},
		{
			name: "deprecated v1beta1 DGD override component names warn",
			request: betaDGDRForAdmission(func(request *nvidiacomv1beta1.DynamoGraphDeploymentRequest) {
				request.Spec.Overrides = &nvidiacomv1beta1.OverridesSpec{
					DGD: &runtime.RawExtension{Raw: []byte(deprecatedV1beta1ComponentNames)},
				}
			}),
			gpuDiscovery: true,
			wantWarnings: []string{
				`spec.overrides.dgd.spec.components[name=SGLangDecodeWorker]: override target "SGLangDecodeWorker" is deprecated; use worker (aggregate) or decode (disaggregated). Legacy-name translation will be removed in a future release`,
				`spec.overrides.dgd.spec.components[name=TRTLLMPrefillWorker]: override target "TRTLLMPrefillWorker" is deprecated; use prefill. Legacy-name translation will be removed in a future release`,
				`spec.overrides.dgd.spec.components[name=VllmWorker]: override target "VllmWorker" is deprecated; use worker. Legacy-name translation will be removed in a future release`,
			},
		},
		{
			name: "deprecated v1alpha1 DGD override service names warn",
			request: betaDGDRForAdmission(func(request *nvidiacomv1beta1.DynamoGraphDeploymentRequest) {
				request.Spec.Overrides = &nvidiacomv1beta1.OverridesSpec{
					DGD: &runtime.RawExtension{Raw: []byte(deprecatedV1alpha1ServiceNames)},
				}
			}),
			gpuDiscovery: true,
			wantWarnings: []string{
				`spec.overrides.dgd.spec.services.TRTLLMDecodeWorker: override target "TRTLLMDecodeWorker" is deprecated; use decode. Legacy-name translation will be removed in a future release`,
				`spec.overrides.dgd.spec.services.VllmDecodeWorker: override target "VllmDecodeWorker" is deprecated; use worker (aggregate) or decode (disaggregated). Legacy-name translation will be removed in a future release`,
			},
		},

		// Structural update rules.
		{
			name:       "deprecated DGD override component name warns on update",
			oldRequest: betaDGDRForAdmission(nil),
			request: betaDGDRForAdmission(func(request *nvidiacomv1beta1.DynamoGraphDeploymentRequest) {
				request.Spec.Overrides = &nvidiacomv1beta1.OverridesSpec{
					DGD: &runtime.RawExtension{Raw: []byte(deprecatedUpdateComponentName)},
				}
			}),
			gpuDiscovery: true,
			wantWarnings: []string{
				`spec.overrides.dgd.spec.components[name=VllmPrefillWorker]: override target "VllmPrefillWorker" is deprecated; use prefill. Legacy-name translation will be removed in a future release`,
			},
		},
		{
			name: "unchanged spec is accepted during profiling",
			oldRequest: betaDGDRForAdmission(func(request *nvidiacomv1beta1.DynamoGraphDeploymentRequest) {
				request.Status.Phase = nvidiacomv1beta1.DGDRPhaseProfiling
			}),
			request:      betaDGDRForAdmission(nil),
			gpuDiscovery: true,
		},
		{
			name: "spec update is rejected during profiling",
			oldRequest: betaDGDRForAdmission(func(request *nvidiacomv1beta1.DynamoGraphDeploymentRequest) {
				request.Status.Phase = nvidiacomv1beta1.DGDRPhaseProfiling
			}),
			request: betaDGDRForAdmission(func(request *nvidiacomv1beta1.DynamoGraphDeploymentRequest) {
				request.Spec.Model = alternateAdmissionModel
			}),
			gpuDiscovery: true,
			wantWebhook: []string{
				`spec: Forbidden: updates are forbidden while the resource is in phase "Profiling"; delete and recreate the resource to change its spec`,
			},
		},
		{
			name: "auto apply can be enabled after reviewing a ready request",
			oldRequest: betaDGDRForAdmission(func(request *nvidiacomv1beta1.DynamoGraphDeploymentRequest) {
				request.Spec.AutoApply = new(false)
				request.Status.Phase = nvidiacomv1beta1.DGDRPhaseReady
			}),
			request: betaDGDRForAdmission(func(request *nvidiacomv1beta1.DynamoGraphDeploymentRequest) {
				request.Spec.AutoApply = new(true)
				request.Status.Phase = nvidiacomv1beta1.DGDRPhaseReady
			}),
			gpuDiscovery: true,
		},
		{
			name:               "auto apply activation can add a missing runtime version override",
			seedWithoutWebhook: true,
			oldRequest: betaDGDRForAdmission(func(request *nvidiacomv1beta1.DynamoGraphDeploymentRequest) {
				request.Spec.AutoApply = new(false)
				request.Spec.RuntimeVersionOverride = ""
				request.Status.Phase = nvidiacomv1beta1.DGDRPhaseReady
			}),
			request: betaDGDRForAdmission(func(request *nvidiacomv1beta1.DynamoGraphDeploymentRequest) {
				request.Spec.AutoApply = new(true)
				request.Status.Phase = nvidiacomv1beta1.DGDRPhaseReady
			}),
			gpuDiscovery: true,
		},
		{
			name:               "auto apply activation requires a missing runtime version override",
			seedWithoutWebhook: true,
			oldRequest: betaDGDRForAdmission(func(request *nvidiacomv1beta1.DynamoGraphDeploymentRequest) {
				request.Spec.AutoApply = new(false)
				request.Spec.RuntimeVersionOverride = ""
				request.Status.Phase = nvidiacomv1beta1.DGDRPhaseReady
			}),
			request: betaDGDRForAdmission(func(request *nvidiacomv1beta1.DynamoGraphDeploymentRequest) {
				request.Spec.AutoApply = new(true)
				request.Spec.RuntimeVersionOverride = ""
				request.Status.Phase = nvidiacomv1beta1.DGDRPhaseReady
			}),
			gpuDiscovery: true,
			wantWebhook: []string{
				"spec.runtimeVersionOverride: Required value: is required when spec.image has no parseable semantic-version tag",
			},
		},
		{
			name:               "runtime version override can be added while ready with auto apply disabled",
			seedWithoutWebhook: true,
			oldRequest: betaDGDRForAdmission(func(request *nvidiacomv1beta1.DynamoGraphDeploymentRequest) {
				request.Spec.AutoApply = new(false)
				request.Spec.RuntimeVersionOverride = ""
				request.Status.Phase = nvidiacomv1beta1.DGDRPhaseReady
			}),
			request: betaDGDRForAdmission(func(request *nvidiacomv1beta1.DynamoGraphDeploymentRequest) {
				request.Spec.AutoApply = new(false)
				request.Status.Phase = nvidiacomv1beta1.DGDRPhaseReady
			}),
			gpuDiscovery: true,
		},
		{
			name: "runtime version override can change while ready with auto apply disabled",
			oldRequest: betaDGDRForAdmission(func(request *nvidiacomv1beta1.DynamoGraphDeploymentRequest) {
				request.Spec.AutoApply = new(false)
				request.Status.Phase = nvidiacomv1beta1.DGDRPhaseReady
			}),
			request: betaDGDRForAdmission(func(request *nvidiacomv1beta1.DynamoGraphDeploymentRequest) {
				request.Spec.AutoApply = new(false)
				request.Spec.RuntimeVersionOverride = "1.2.0"
				request.Status.Phase = nvidiacomv1beta1.DGDRPhaseReady
			}),
			gpuDiscovery: true,
		},
		{
			name: "runtime version override can change while profiling with auto apply disabled",
			oldRequest: betaDGDRForAdmission(func(request *nvidiacomv1beta1.DynamoGraphDeploymentRequest) {
				request.Spec.AutoApply = new(false)
				request.Status.Phase = nvidiacomv1beta1.DGDRPhaseProfiling
			}),
			request: betaDGDRForAdmission(func(request *nvidiacomv1beta1.DynamoGraphDeploymentRequest) {
				request.Spec.AutoApply = new(false)
				request.Spec.RuntimeVersionOverride = "1.2.0"
				request.Status.Phase = nvidiacomv1beta1.DGDRPhaseProfiling
			}),
			gpuDiscovery: true,
		},
		{
			name: "other spec updates remain forbidden while ready with auto apply disabled",
			oldRequest: betaDGDRForAdmission(func(request *nvidiacomv1beta1.DynamoGraphDeploymentRequest) {
				request.Spec.AutoApply = new(false)
				request.Status.Phase = nvidiacomv1beta1.DGDRPhaseReady
			}),
			request: betaDGDRForAdmission(func(request *nvidiacomv1beta1.DynamoGraphDeploymentRequest) {
				request.Spec.AutoApply = new(false)
				request.Spec.Model = alternateAdmissionModel
				request.Status.Phase = nvidiacomv1beta1.DGDRPhaseReady
			}),
			gpuDiscovery: true,
			wantWebhook: []string{
				`spec: Forbidden: updates are forbidden while the resource is in phase "Ready"; delete and recreate the resource to change its spec`,
			},
		},
		{
			name: "spec update is rejected during deploying",
			oldRequest: betaDGDRForAdmission(func(request *nvidiacomv1beta1.DynamoGraphDeploymentRequest) {
				request.Status.Phase = nvidiacomv1beta1.DGDRPhaseDeploying
			}),
			request: betaDGDRForAdmission(func(request *nvidiacomv1beta1.DynamoGraphDeploymentRequest) {
				request.Spec.Model = alternateAdmissionModel
			}),
			gpuDiscovery: true,
			wantWebhook: []string{
				`spec: Forbidden: updates are forbidden while the resource is in phase "Deploying"; delete and recreate the resource to change its spec`,
			},
		},
		{
			name: "spec update is rejected during deployed",
			oldRequest: betaDGDRForAdmission(func(request *nvidiacomv1beta1.DynamoGraphDeploymentRequest) {
				request.Status.Phase = nvidiacomv1beta1.DGDRPhaseDeployed
			}),
			request: betaDGDRForAdmission(func(request *nvidiacomv1beta1.DynamoGraphDeploymentRequest) {
				request.Spec.Model = alternateAdmissionModel
			}),
			gpuDiscovery: true,
			wantWebhook: []string{
				`spec: Forbidden: updates are forbidden while the resource is in phase "Deployed"; delete and recreate the resource to change its spec`,
			},
		},
		{
			name: "spec update is accepted during failed phase",
			oldRequest: betaDGDRForAdmission(func(request *nvidiacomv1beta1.DynamoGraphDeploymentRequest) {
				request.Status.Phase = nvidiacomv1beta1.DGDRPhaseFailed
			}),
			request: betaDGDRForAdmission(func(request *nvidiacomv1beta1.DynamoGraphDeploymentRequest) {
				request.Spec.Model = alternateAdmissionModel
			}),
			gpuDiscovery: true,
		},
		{
			name:               "unchanged thorough and auto violation is ratcheted on update",
			seedWithoutWebhook: true,
			oldRequest: betaDGDRForAdmission(func(request *nvidiacomv1beta1.DynamoGraphDeploymentRequest) {
				request.Spec.Backend = nvidiacomv1beta1.BackendTypeAuto
				request.Spec.SearchStrategy = nvidiacomv1beta1.SearchStrategyThorough
			}),
			request: betaDGDRForAdmission(func(request *nvidiacomv1beta1.DynamoGraphDeploymentRequest) {
				request.Spec.Backend = nvidiacomv1beta1.BackendTypeAuto
				request.Spec.SearchStrategy = nvidiacomv1beta1.SearchStrategyThorough
				request.Labels = map[string]string{"updated": "true"}
			}),
			gpuDiscovery: true,
		},
		{
			name:               "unchanged legacy custom image without override is ratcheted on update",
			seedWithoutWebhook: true,
			oldRequest: betaDGDRForAdmission(func(request *nvidiacomv1beta1.DynamoGraphDeploymentRequest) {
				request.Spec.RuntimeVersionOverride = ""
				request.Status.Phase = nvidiacomv1beta1.DGDRPhaseDeployed
			}),
			request: betaDGDRForAdmission(func(request *nvidiacomv1beta1.DynamoGraphDeploymentRequest) {
				request.Spec.RuntimeVersionOverride = ""
				request.Status.Phase = nvidiacomv1beta1.DGDRPhaseDeployed
				request.Labels = map[string]string{"updated": "true"}
			}),
			gpuDiscovery: true,
		},
		{
			name:               "adding runtime version override is rejected after deployment",
			seedWithoutWebhook: true,
			oldRequest: betaDGDRForAdmission(func(request *nvidiacomv1beta1.DynamoGraphDeploymentRequest) {
				request.Spec.RuntimeVersionOverride = ""
				request.Status.Phase = nvidiacomv1beta1.DGDRPhaseDeployed
			}),
			request: betaDGDRForAdmission(func(request *nvidiacomv1beta1.DynamoGraphDeploymentRequest) {
				request.Status.Phase = nvidiacomv1beta1.DGDRPhaseDeployed
				request.Labels = map[string]string{"updated": "true"}
			}),
			gpuDiscovery: true,
			wantWebhook: []string{
				`spec: Forbidden: updates are forbidden while the resource is in phase "Deployed"; delete and recreate the resource to change its spec`,
			},
		},
		{
			name: "newly introduced custom image without override is rejected on update",
			oldRequest: betaDGDRForAdmission(func(request *nvidiacomv1beta1.DynamoGraphDeploymentRequest) {
				request.Spec.Image = "test-profiler:1.1.0"
				request.Spec.RuntimeVersionOverride = ""
			}),
			request: betaDGDRForAdmission(func(request *nvidiacomv1beta1.DynamoGraphDeploymentRequest) {
				request.Spec.RuntimeVersionOverride = ""
			}),
			gpuDiscovery: true,
			wantWebhook: []string{
				"spec.runtimeVersionOverride: Required value: is required when spec.image has no parseable semantic-version tag",
			},
		},
		{
			name:               "changing a legacy custom image without override is rejected on update",
			seedWithoutWebhook: true,
			oldRequest: betaDGDRForAdmission(func(request *nvidiacomv1beta1.DynamoGraphDeploymentRequest) {
				request.Spec.RuntimeVersionOverride = ""
			}),
			request: betaDGDRForAdmission(func(request *nvidiacomv1beta1.DynamoGraphDeploymentRequest) {
				request.Spec.Image = "test-profiler:other-custom"
				request.Spec.RuntimeVersionOverride = ""
			}),
			gpuDiscovery: true,
			wantWebhook: []string{
				"spec.runtimeVersionOverride: Required value: is required when spec.image has no parseable semantic-version tag",
			},
		},
		{
			name:       "missing hardware is ratcheted when GPU discovery becomes disabled",
			oldRequest: betaDGDRForAdmission(nil),
			request: betaDGDRForAdmission(func(request *nvidiacomv1beta1.DynamoGraphDeploymentRequest) {
				request.Labels = map[string]string{"updated": "true"}
			}),
		},
		{
			name: "removing manual hardware is rejected while GPU discovery is disabled",
			oldRequest: betaDGDRForAdmission(func(request *nvidiacomv1beta1.DynamoGraphDeploymentRequest) {
				request.Spec.Hardware = &nvidiacomv1beta1.HardwareSpec{GPUSKU: nvidiacomv1beta1.GPUSKUTypeH100SXM}
			}),
			request: betaDGDRForAdmission(nil),
			wantWebhook: []string{
				"spec.hardware: Required value: GPU hardware configuration is required when GPU discovery is disabled",
			},
		},
		{
			name:       "newly introduced search violation is rejected on update",
			oldRequest: betaDGDRForAdmission(nil),
			request: betaDGDRForAdmission(func(request *nvidiacomv1beta1.DynamoGraphDeploymentRequest) {
				request.Spec.Backend = nvidiacomv1beta1.BackendTypeAuto
				request.Spec.SearchStrategy = nvidiacomv1beta1.SearchStrategyThorough
			}),
			gpuDiscovery: true,
			wantWebhook: []string{
				`spec.searchStrategy: Invalid value: "thorough": is incompatible with spec.backend "auto"; set spec.backend to a specific backend (sglang, trtllm, or vllm)`,
			},
		},

		// Generated AISimulate schema validates the merged input and ratchets the whole spec.
		{
			name:       "v1beta2 merged input rejects a nonpositive trial budget",
			request:    beta2SchemaDGDRForAdmission(`{"optimizer":{"max_trials":-1}}`, nil),
			discovered: discoveredH100,
			wantWebhook: []string{
				`spec: Invalid value: "<redacted>": generated AISimulate input at /optimizer/max_trials violates JSON Schema keyword exclusiveMinimum`,
			},
		},
		{
			name:       "v1beta2 merged input rejects unknown root fields without exposing values",
			request:    beta2SchemaDGDRForAdmission(`{"unknown_field":"private-value"}`, nil),
			discovered: discoveredH100,
			wantWebhook: []string{
				`spec: Invalid value: "<redacted>": generated AISimulate input at / violates JSON Schema keyword additionalProperties: unknown unknown_field`,
			},
		},
		{
			name:       "v1beta2 merged input rejects deletion of the required model",
			request:    beta2SchemaDGDRForAdmission(`{"engine":{"model":null}}`, nil),
			discovered: discoveredH100,
			wantWebhook: []string{
				`spec: Invalid value: "<redacted>": generated AISimulate input at /engine violates JSON Schema keyword required: missing model`,
			},
		},
		{
			name:       "v1beta2 merged input rejects an invalid nested load union",
			request:    beta2SchemaDGDRForAdmission(`{"traffic":{"load":{"concurrency":false}}}`, nil),
			discovered: discoveredH100,
			wantWebhook: []string{
				`spec: Invalid value: "<redacted>": generated AISimulate input at /traffic violates JSON Schema keyword anyOf; alternatives reject /traffic/load, /traffic/load/concurrency`,
			},
		},
		{
			name:       "v1beta2 merged input aggregates independent schema errors",
			request:    beta2SchemaDGDRForAdmission(`{"engine":{"model":false},"optimizer":{"max_trials":-1}}`, nil),
			discovered: discoveredH100,
			wantWebhook: []string{
				`spec: Invalid value: "<redacted>": generated AISimulate input at /engine/model violates JSON Schema keyword type`,
				`spec: Invalid value: "<redacted>": generated AISimulate input at /optimizer/max_trials violates JSON Schema keyword exclusiveMinimum`,
			},
		},
		{
			name:       "v1beta2 structural and generated input errors are aggregated",
			request:    beta2SchemaDGDRForAdmission(`{"dgdr_run":{"namespace":"other"},"optimizer":{"max_trials":-1}}`, nil),
			discovered: discoveredH100,
			wantWebhook: []string{
				"spec.aisim.inputOverrides[dgdr_run][namespace]: Forbidden: is managed by the operator and cannot be overridden",
				`spec: Invalid value: "<redacted>": generated AISimulate input at /optimizer/max_trials violates JSON Schema keyword exclusiveMinimum`,
			},
		},
		{
			name:       "v1beta2 valid merged input may override typed model and load",
			request:    beta2SchemaDGDRForAdmission(`{"engine":{"model":"org/override-model"},"traffic":{"load":{"concurrency":3}}}`, nil),
			discovered: discoveredH100,
			check: func(t *testing.T, result *unstructured.Unstructured) {
				if got := v1beta2String(t, result, "spec", "model", "name"); got != v1beta2AdmissionModel {
					t.Fatalf("typed model = %q, want %q; input overrides must not rewrite it", got, v1beta2AdmissionModel)
				}
			},
		},
		{
			name:               "v1beta2 unchanged invalid input remains metadata-updatable after a schema upgrade",
			seedWithoutWebhook: true,
			oldRequest:         beta2SchemaDGDRForAdmission(`{"optimizer":{"max_trials":-1}}`, nil),
			request: beta2SchemaDGDRForAdmission(`{"optimizer":{"max_trials":-1}}`, func(request *nvidiacomv1beta2.DynamoGraphDeploymentRequest) {
				request.Labels = map[string]string{"updated": "true"}
			}),
			discovered: discoveredH100,
			check: func(t *testing.T, result *unstructured.Unstructured) {
				if result.GetGeneration() != 1 {
					t.Fatalf("generation = %d, want 1 for unchanged spec", result.GetGeneration())
				}
			},
		},
		{
			name:               "v1beta2 unchanged spec ratchets only upstream schema errors",
			seedWithoutWebhook: true,
			oldRequest:         beta2SchemaDGDRForAdmission(`{"dgdr_run":{"namespace":"other"},"optimizer":{"max_trials":-1}}`, nil),
			request: beta2SchemaDGDRForAdmission(`{"dgdr_run":{"namespace":"other"},"optimizer":{"max_trials":-1}}`, func(request *nvidiacomv1beta2.DynamoGraphDeploymentRequest) {
				request.Labels = map[string]string{"updated": "true"}
			}),
			discovered: discoveredH100,
			wantWebhook: []string{
				"spec.aisim.inputOverrides[dgdr_run][namespace]: Forbidden: is managed by the operator and cannot be overridden",
			},
		},
		{
			name:               "v1beta2 unchanged malformed marker cannot bypass override validation",
			seedWithoutWebhook: true,
			oldRequest:         beta2SchemaDGDRForAdmission(`{"dgdr_run":{"namespace":"other","settings":{"$null":false}}}`, nil),
			request: beta2SchemaDGDRForAdmission(`{"dgdr_run":{"namespace":"other","settings":{"$null":false}}}`, func(request *nvidiacomv1beta2.DynamoGraphDeploymentRequest) {
				request.Labels = map[string]string{"updated": "true"}
			}),
			wantFieldErrors: field.ErrorList{
				field.Invalid(overridesPath.Key("dgdr_run").Key("settings"), "<redacted>", malformedNull),
				field.Forbidden(overridesPath.Key("dgdr_run").Key("namespace"), "is managed by the operator and cannot be overridden"),
			},
		},
		{
			name:               "v1beta2 unchanged root marker remains invalid on metadata updates",
			seedWithoutWebhook: true,
			oldRequest:         beta2SchemaDGDRForAdmission(`{"$null":true}`, nil),
			request: beta2SchemaDGDRForAdmission(`{"$null":true}`, func(request *nvidiacomv1beta2.DynamoGraphDeploymentRequest) {
				request.Labels = map[string]string{"updated": "true"}
			}),
			wantFieldErrors: field.ErrorList{
				field.Forbidden(overridesPath, "$null is not allowed at the document root"),
			},
		},
		{
			name:               "v1beta2 unchanged array marker remains invalid on metadata updates",
			seedWithoutWebhook: true,
			oldRequest:         beta2SchemaDGDRForAdmission(`{"dgdr_run":{"settings":[{"$null":true}]}}`, nil),
			request: beta2SchemaDGDRForAdmission(`{"dgdr_run":{"settings":[{"$null":true}]}}`, func(request *nvidiacomv1beta2.DynamoGraphDeploymentRequest) {
				request.Labels = map[string]string{"updated": "true"}
			}),
			wantFieldErrors: field.ErrorList{
				field.Forbidden(overridesPath.Key("dgdr_run").Key("settings").Index(0), "$null is not allowed inside arrays"),
			},
		},
		{
			name:               "v1beta2 an unrelated spec edit requires repair of old invalid input",
			seedWithoutWebhook: true,
			oldRequest:         beta2SchemaDGDRForAdmission(`{"optimizer":{"max_trials":-1}}`, nil),
			request: beta2SchemaDGDRForAdmission(`{"optimizer":{"max_trials":-1}}`, func(request *nvidiacomv1beta2.DynamoGraphDeploymentRequest) {
				request.Spec.Recommendation.MaxCandidates = 2
			}),
			discovered: discoveredH100,
			wantWebhook: []string{
				`spec: Invalid value: "<redacted>": generated AISimulate input at /optimizer/max_trials violates JSON Schema keyword exclusiveMinimum`,
			},
		},
		{
			name:               "v1beta2 old invalid input can be repaired",
			seedWithoutWebhook: true,
			oldRequest:         beta2SchemaDGDRForAdmission(`{"optimizer":{"max_trials":-1}}`, nil),
			request:            beta2SchemaDGDRForAdmission(`{"optimizer":{"max_trials":1}}`, nil),
			discovered:         discoveredH100,
		},
		{
			name:       "v1beta2 a rollback cannot reintroduce invalid input",
			oldRequest: beta2SchemaDGDRForAdmission(`{"optimizer":{"max_trials":1}}`, nil),
			request:    beta2SchemaDGDRForAdmission(`{"optimizer":{"max_trials":-1}}`, nil),
			discovered: discoveredH100,
			wantWebhook: []string{
				`spec: Invalid value: "<redacted>": generated AISimulate input at /optimizer/max_trials violates JSON Schema keyword exclusiveMinimum`,
			},
		},
		{
			name: "v1beta2 unknown hardware without capacity or topology recommends the manual override",
			request: v1beta2DGDRForAdmission(func(spec map[string]any) {
				spec["hardware"] = map[string]any{"gpu": map[string]any{
					"sku": "future_accelerator",
				}}
			}),
			gpuDiscovery: true,
			wantWebhook: []string{
				`spec.hardware.gpu.budget: Required value: cannot discover GPU capacity or topology for SKU "future_accelerator" because it is not known to the bundled AISimulate catalog; set spec.hardware.gpu.budget and spec.hardware.numGpusPerNode explicitly`,
			},
		},
		{
			name: "v1beta2 unknown explicit hardware is passed through with a warning",
			request: v1beta2DGDRForAdmission(func(spec map[string]any) {
				spec["hardware"] = map[string]any{
					"gpu":            map[string]any{"sku": "future_accelerator", "budget": int64(4)},
					"numGpusPerNode": int64(2),
				}
			}),
			gpuDiscovery: true,
			discoveryErr: errors.New("discovery must not run for complete explicit hardware"),
			wantWarnings: []string{
				`spec.hardware.gpu.sku: "future_accelerator" is not known to the AISimulate release bundled with this operator; the value is passed through unchanged and may work with an external AISimulate systems catalog`,
			},
			check: func(t *testing.T, result *unstructured.Unstructured) {
				if got := v1beta2String(t, result, "spec", "hardware", "gpu", "sku"); got != "future_accelerator" {
					t.Fatalf("spec.hardware.gpu.sku = %q, want unchanged override", got)
				}
			},
		},
		{
			name: "v1beta2 bundled hardware does not warn",
			request: v1beta2DGDRForAdmission(func(spec map[string]any) {
				spec["hardware"] = map[string]any{
					"gpu":            map[string]any{"sku": "h200_sxm", "budget": int64(4)},
					"numGpusPerNode": int64(8),
				}
			}),
			gpuDiscovery: true,
			discoveryErr: errors.New("discovery must not run for complete explicit hardware"),
		},
		{
			name: "v1beta2 KV-transfer bandwidth must be positive",
			request: v1beta2DGDRForAdmission(func(spec map[string]any) {
				spec["hardware"] = map[string]any{"interconnect": map[string]any{"kvTransferBandwidthGBps": 0.0}}
			}),
			gpuDiscovery:  true,
			discovered:    discoveredH200,
			wantSchemaErr: `spec.hardware.interconnect.kvTransferBandwidthGBps: Invalid value: 0: spec.hardware.interconnect.kvTransferBandwidthGBps in body should be greater than 0`,
		},
		{
			name: "v1beta2 interconnect-only hardware still discovers GPU fields",
			request: v1beta2DGDRForAdmission(func(spec map[string]any) {
				spec["hardware"] = map[string]any{"interconnect": map[string]any{"kvTransferBandwidthGBps": 27.7}}
			}),
			gpuDiscovery: true,
			discovered:   discoveredH200,
			check: func(t *testing.T, result *unstructured.Unstructured) {
				if got := v1beta2String(t, result, "spec", "hardware", "gpu", "sku"); got != "h200_sxm" {
					t.Fatalf("spec.hardware.gpu.sku = %q, want the discovered h200_sxm", got)
				}
				assertKVTransferBandwidth(t, result, 27.7)
			},
		},
		{
			name: "v1beta2 KV-transfer bandwidth stays valid whatever the input overrides set",
			request: beta2SchemaDGDRForAdmission(`{"engine":{"mode":"aggregated"}}`, func(request *nvidiacomv1beta2.DynamoGraphDeploymentRequest) {
				request.Spec.Hardware.Interconnect = &nvidiacomv1beta2.InterconnectSpec{KVTransferBandwidthGBps: new(27.7)}
			}),
			discovered: discoveredH100,
			check: func(t *testing.T, result *unstructured.Unstructured) {
				assertKVTransferBandwidth(t, result, 27.7)
			},
		},

		{
			name:    "v1beta2 null sentinels survive admission and delete lowered fields",
			request: beta2SchemaDGDRForAdmission(`{"engine":{"mode":"aggregated","workers":{"prefill":{"$null":true},"decode":{"$null":true}}},"traffic":{"stop":{"requests":{"$null":true},"requests_per_load_unit":10}}}`, nil),
			check: func(t *testing.T, result *unstructured.Unstructured) {
				for _, role := range []string{"prefill", "decode"} {
					value, found, err := unstructured.NestedBool(result.Object, "spec", "aisim", "inputOverrides", "engine", "workers", role, "$null")
					if err != nil || !found || !value {
						t.Fatalf("stored %s sentinel = %v, found=%v err=%v", role, value, found, err)
					}
				}
			},
		},
		{
			name:    "v1beta2 rejects non-true null directives in opaque adapter input",
			request: beta2SchemaDGDRForAdmission(`{"dgdr_run":{"settings":{"$null":false}}}`, nil),
			wantFieldErrors: field.ErrorList{
				field.Invalid(overridesPath.Key("dgdr_run").Key("settings"), "<redacted>", malformedNull),
			},
		},
		{
			name:    "v1beta2 rejects other fields alongside a null directive",
			request: beta2SchemaDGDRForAdmission(`{"dgdr_run":{"settings":{"$null":true,"other":1}}}`, nil),
			wantFieldErrors: field.ErrorList{
				field.Invalid(overridesPath.Key("dgdr_run").Key("settings"), "<redacted>", malformedNull),
			},
		},
		{
			name:    "v1beta2 rejects a root null directive",
			request: beta2SchemaDGDRForAdmission(`{"$null":true}`, nil),
			wantFieldErrors: field.ErrorList{
				field.Forbidden(overridesPath, "$null is not allowed at the document root"),
			},
		},
		{
			name:    "v1beta2 rejects null directives anywhere inside an array",
			request: beta2SchemaDGDRForAdmission(`{"dgdr_run":{"settings":[{"nested":{"$null":true}}]}}`, nil),
			wantFieldErrors: field.ErrorList{
				field.Forbidden(overridesPath.Key("dgdr_run").Key("settings").Index(0).Key("nested"), "$null is not allowed inside arrays"),
			},
		},
		{
			name:    "v1beta2 aggregates marker and reserved-field errors in deterministic order",
			request: beta2SchemaDGDRForAdmission(`{"dgdr_run":{"namespace":"other","settings":{"z":{"$null":false},"a":[{"nested":{"$null":true}},{"$null":true}]}}}`, nil),
			wantFieldErrors: field.ErrorList{
				field.Forbidden(overridesPath.Key("dgdr_run").Key("settings").Key("a").Index(0).Key("nested"), "$null is not allowed inside arrays"),
				field.Forbidden(overridesPath.Key("dgdr_run").Key("settings").Key("a").Index(1), "$null is not allowed inside arrays"),
				field.Invalid(overridesPath.Key("dgdr_run").Key("settings").Key("z"), "<redacted>", malformedNull),
				field.Forbidden(overridesPath.Key("dgdr_run").Key("namespace"), "is managed by the operator and cannot be overridden"),
			},
		},
		{
			name:    "v1beta2 root marker does not hide independent nested errors",
			request: beta2SchemaDGDRForAdmission(`{"$null":true,"dgdr_run":{"namespace":"other","settings":{"$null":false}}}`, nil),
			wantFieldErrors: field.ErrorList{
				field.Forbidden(overridesPath, "$null is not allowed at the document root"),
				field.Invalid(overridesPath.Key("dgdr_run").Key("settings"), "<redacted>", malformedNull),
				field.Forbidden(overridesPath.Key("dgdr_run").Key("namespace"), "is managed by the operator and cannot be overridden"),
			},
		},
		{
			name:    "v1beta2 marker paths preserve punctuation in arbitrary map keys",
			request: beta2SchemaDGDRForAdmission(`{"a.b":{"c/d":{"$null":"secret"}}}`, nil),
			wantFieldErrors: field.ErrorList{
				field.Invalid(overridesPath.Key("a.b").Key("c/d"), "<redacted>", malformedNull),
			},
		},
		{
			name: "v1beta2 public input overrides may configure non-reserved dgdr run fields",
			request: v1beta2DGDRForAdmission(func(spec map[string]any) {
				setV1beta2InputOverrides(spec, map[string]any{"dgdr_run": map[string]any{
					"generator":                 "aic",
					"snapshot_interval_seconds": int64(30),
				}})
			}),
			gpuDiscovery: true,
			discovered:   discoveredH200,
			check: func(t *testing.T, result *unstructured.Unstructured) {
				if got := v1beta2String(t, result, "spec", "aisim", "inputOverrides", "dgdr_run", "generator"); got != "aic" {
					t.Fatalf("dgdr_run.generator = %q, want aic", got)
				}
			},
		},
		{
			name: "v1beta2 operator-owned dgdr run input cannot be overridden",
			request: v1beta2DGDRForAdmission(func(spec map[string]any) {
				setV1beta2InputOverrides(spec, map[string]any{"dgdr_run": map[string]any{
					"derive_runtime_images":    false,
					"max_candidates":           int64(3),
					"name":                     "foreign-run",
					"namespace":                "other",
					"num_gpus_per_node":        int64(4),
					"runtime_image":            "example.invalid/runtime:latest",
					"runtime_version_override": "1.2.3",
					"snapshot_dir":             "/tmp/snapshots",
				}})
			}),
			gpuDiscovery: true,
			discovered:   discoveredH200,
			wantWebhook: []string{
				"spec.aisim.inputOverrides[dgdr_run][derive_runtime_images]: Forbidden: is managed by the operator and cannot be overridden",
				"spec.aisim.inputOverrides[dgdr_run][max_candidates]: Forbidden: is managed by the operator and cannot be overridden",
				"spec.aisim.inputOverrides[dgdr_run][name]: Forbidden: is managed by the operator and cannot be overridden",
				"spec.aisim.inputOverrides[dgdr_run][namespace]: Forbidden: is managed by the operator and cannot be overridden",
				"spec.aisim.inputOverrides[dgdr_run][num_gpus_per_node]: Forbidden: is managed by the operator and cannot be overridden",
				"spec.aisim.inputOverrides[dgdr_run][runtime_image]: Forbidden: is managed by the operator and cannot be overridden",
				"spec.aisim.inputOverrides[dgdr_run][runtime_version_override]: Forbidden: is managed by the operator and cannot be overridden",
				"spec.aisim.inputOverrides[dgdr_run][snapshot_dir]: Forbidden: is managed by the operator and cannot be overridden",
			},
		},
		{
			name: "v1beta2 dgdr run input cannot be deleted",
			request: v1beta2DGDRForAdmission(func(spec map[string]any) {
				setV1beta2InputOverrides(spec, map[string]any{"dgdr_run": nil})
			}),
			gpuDiscovery: true,
			discovered:   discoveredH200,
			wantWebhook: []string{
				"spec.aisim.inputOverrides[dgdr_run]: Forbidden: must be an object because the operator owns required execution fields within it",
			},
		},
		{
			name:    "v1beta2 dgdr run input cannot be deleted by a null sentinel",
			request: beta2SchemaDGDRForAdmission(`{"dgdr_run":{"$null":true}}`, nil),
			wantWebhook: []string{
				"spec.aisim.inputOverrides[dgdr_run]: Forbidden: must be an object because the operator owns required execution fields within it",
			},
		},
		{
			name: "v1beta2 dgdr run input cannot be replaced by a scalar",
			request: v1beta2DGDRForAdmission(func(spec map[string]any) {
				setV1beta2InputOverrides(spec, map[string]any{"dgdr_run": "wrong"})
			}),
			gpuDiscovery: true,
			discovered:   discoveredH200,
			wantWebhook: []string{
				"spec.aisim.inputOverrides[dgdr_run]: Forbidden: must be an object because the operator owns required execution fields within it",
				`spec: Invalid value: "<redacted>": generated AISimulate input at /dgdr_run violates JSON Schema keyword type`,
			},
		},
		{
			name: "v1beta2 dgdr run input cannot be replaced by a list",
			request: v1beta2DGDRForAdmission(func(spec map[string]any) {
				setV1beta2InputOverrides(spec, map[string]any{"dgdr_run": []any{"wrong"}})
			}),
			gpuDiscovery: true,
			discovered:   discoveredH200,
			wantWebhook: []string{
				"spec.aisim.inputOverrides[dgdr_run]: Forbidden: must be an object because the operator owns required execution fields within it",
				`spec: Invalid value: "<redacted>": generated AISimulate input at /dgdr_run violates JSON Schema keyword type`,
			},
		},
		{
			name: "v1beta2 pareto objective with two metrics is accepted",
			request: v1beta2DGDRForAdmission(func(spec map[string]any) {
				spec["objective"] = map[string]any{"mode": "Pareto", "metrics": []any{"ThroughputPerGPU", "ThroughputPerUser"}}
			}),
			gpuDiscovery: true,
			discovered:   discoveredH200,
		},
		{
			name: "v1beta2 optimize rejects the Pareto metrics field",
			request: v1beta2DGDRForAdmission(func(spec map[string]any) {
				spec["objective"] = map[string]any{"mode": "Optimize", "metrics": []any{"ThroughputPerGPU", "ThroughputPerUser"}}
			}),
			gpuDiscovery: true,
			discovered:   discoveredH200,
			wantCELErr:   `spec.objective: Invalid value: Optimize mode uses metric, not metrics`,
		},
		{
			name: "v1beta2 duplicate backends are rejected on create",
			request: v1beta2DGDRForAdmission(func(spec map[string]any) {
				spec["backends"] = []any{"vllm", "vllm"}
			}),
			gpuDiscovery:  true,
			discovered:    discoveredH200,
			wantSchemaErr: `spec.backends[1]: Duplicate value: "vllm"`,
		},
		{
			name:         "v1beta2 missing model is rejected by the representation CEL",
			request:      v1beta2DGDRForAdmission(func(spec map[string]any) { delete(spec, "model") }),
			gpuDiscovery: true,
			discovered:   discoveredH200,
			wantCELErr:   `spec: Invalid value: exactly one of native v1beta2 fields or v1beta1 must be specified`,
		},
		{
			name: "v1beta2 empty rerun reason is rejected by the schema",
			request: v1beta2DGDRForAdmission(func(spec map[string]any) {
				spec["rerun"] = map[string]any{"reason": ""}
			}),
			gpuDiscovery:  true,
			discovered:    discoveredH200,
			wantSchemaErr: `spec.rerun.reason: Invalid value: "": spec.rerun.reason in body should be at least 1 chars long`,
		},
		{
			name: "v1beta2 empty model name is rejected by the schema",
			request: v1beta2DGDRForAdmission(func(spec map[string]any) {
				spec["model"] = map[string]any{"name": ""}
			}),
			gpuDiscovery:  true,
			discovered:    discoveredH200,
			wantSchemaErr: `spec.model.name: Invalid value: "": spec.model.name in body should be at least 1 chars long`,
		},
		{
			name: "v1beta2 KV capacity fraction range needs min below max",
			request: v1beta2DGDRForAdmission(func(spec map[string]any) {
				spec["workload"] = map[string]any{"static": map[string]any{"load": map[string]any{
					"kvCapacityFraction": map[string]any{"range": map[string]any{"min": 0.9, "max": 0.1}},
				}}}
			}),
			gpuDiscovery: true,
			discovered:   discoveredH200,
			wantCELErr:   `spec.workload.static.load.kvCapacityFraction.range: Invalid value: min must be less than max`,
		},
		{
			name: "v1beta2 KV capacity fraction must be positive",
			request: v1beta2DGDRForAdmission(func(spec map[string]any) {
				spec["workload"] = map[string]any{"static": map[string]any{"load": map[string]any{
					"kvCapacityFraction": map[string]any{"value": 0.0},
				}}}
			}),
			gpuDiscovery:  true,
			discovered:    discoveredH200,
			wantSchemaErr: `spec.workload.static.load.kvCapacityFraction.value: Invalid value: 0: spec.workload.static.load.kvCapacityFraction.value in body should be greater than 0`,
		},
		{
			name: "v1beta2 load requires exactly one variant",
			request: v1beta2DGDRForAdmission(func(spec map[string]any) {
				spec["workload"] = map[string]any{"static": map[string]any{"load": map[string]any{
					"concurrency": int64(10), "requestsPerSecond": 10.0,
				}}}
			}),
			gpuDiscovery: true,
			discovered:   discoveredH200,
			wantCELErr:   `spec.workload.static.load: Invalid value: exactly one of requestsPerSecond, concurrency, or kvCapacityFraction must be specified`,
		},
		{
			name: "v1beta2 empty load is not a second default opt-out",
			request: v1beta2DGDRForAdmission(func(spec map[string]any) {
				spec["workload"] = map[string]any{"static": map[string]any{"load": map[string]any{}}}
			}),
			gpuDiscovery: true,
			discovered:   discoveredH200,
			wantCELErr:   `spec.workload.static.load: Invalid value: exactly one of requestsPerSecond, concurrency, or kvCapacityFraction must be specified`,
		},
		// v1beta2 recorded-trace workload: the shared schema rules, the format default and overrides.
		{
			name: "v1beta2 trace workload is kept and receives no static default",
			request: v1beta2DGDRForAdmission(func(spec map[string]any) {
				spec["workload"] = map[string]any{"trace": v1beta2TraceForAdmission("retune/w-1.jsonl.gz")}
			}),
			gpuDiscovery: true,
			discovered:   discoveredH200,
			check: func(t *testing.T, result *unstructured.Unstructured) {
				if _, found := v1beta2Field(t, result, "spec", "workload", "static"); found {
					t.Fatal("workload.static was defaulted beside a trace")
				}
				if got := v1beta2String(t, result, "spec", "workload", "trace", "source", "persistentVolumeClaim", "subPath"); got != "retune/w-1.jsonl.gz" {
					t.Fatalf("workload.trace.source.persistentVolumeClaim.subPath = %q", got)
				}
				if got := v1beta2String(t, result, "spec", "workload", "trace", "format"); got != "Dynamo" {
					t.Fatalf("workload.trace.format = %q, want Dynamo", got)
				}
			},
		},
		{
			name: "v1beta2 trace subPath that leaves the claim is rejected by CEL",
			request: v1beta2DGDRForAdmission(func(spec map[string]any) {
				spec["workload"] = map[string]any{"trace": v1beta2TraceForAdmission("retune/../../w.jsonl")}
			}),
			gpuDiscovery: true,
			discovered:   discoveredH200,
			wantCELErr:   `spec.workload.trace.source.persistentVolumeClaim.subPath: Invalid value: "string": subPath must be relative to the claim root without empty, '.' or '..' segments`,
		},
		{
			name: "v1beta2 absolute trace subPath is rejected by CEL",
			request: v1beta2DGDRForAdmission(func(spec map[string]any) {
				spec["workload"] = map[string]any{"trace": v1beta2TraceForAdmission("/w.jsonl")}
			}),
			gpuDiscovery: true,
			discovered:   discoveredH200,
			wantCELErr:   `spec.workload.trace.source.persistentVolumeClaim.subPath: Invalid value: "string": subPath must be relative to the claim root without empty, '.' or '..' segments`,
		},
		{
			name: "v1beta2 trace subPath with an empty segment is rejected by CEL",
			request: v1beta2DGDRForAdmission(func(spec map[string]any) {
				spec["workload"] = map[string]any{"trace": v1beta2TraceForAdmission("retune//w.jsonl")}
			}),
			gpuDiscovery: true,
			discovered:   discoveredH200,
			wantCELErr:   `spec.workload.trace.source.persistentVolumeClaim.subPath: Invalid value: "string": subPath must be relative to the claim root without empty, '.' or '..' segments`,
		},
		{
			name: "v1beta2 trace subPath with a NUL character is rejected by CEL",
			request: v1beta2DGDRForAdmission(func(spec map[string]any) {
				spec["workload"] = map[string]any{"trace": v1beta2TraceForAdmission("retune/w\x00.jsonl")}
			}),
			gpuDiscovery: true,
			discovered:   discoveredH200,
			wantCELErr:   `spec.workload.trace.source.persistentVolumeClaim.subPath: Invalid value: "string": subPath must not contain a NUL character`,
		},
		{
			name: "v1beta2 trace claim name must be a DNS subdomain",
			request: v1beta2DGDRForAdmission(func(spec map[string]any) {
				trace := v1beta2TraceForAdmission("w.jsonl")
				trace["source"] = map[string]any{"persistentVolumeClaim": map[string]any{"claimName": "Bad_Claim", "subPath": "w.jsonl"}}
				spec["workload"] = map[string]any{"trace": trace}
			}),
			gpuDiscovery:  true,
			discovered:    discoveredH200,
			wantSchemaErr: `spec.workload.trace.source.persistentVolumeClaim.claimName: Invalid value: "Bad_Claim": spec.workload.trace.source.persistentVolumeClaim.claimName in body should match '^[a-z0-9]([-a-z0-9]*[a-z0-9])?(\.[a-z0-9]([-a-z0-9]*[a-z0-9])?)*$'`,
		},
		{
			name: "v1beta2 omitted trace format defaults to Dynamo",
			request: v1beta2DGDRForAdmission(func(spec map[string]any) {
				trace := v1beta2TraceForAdmission("w.jsonl")
				delete(trace, "format")
				spec["workload"] = map[string]any{"trace": trace}
			}),
			gpuDiscovery: true,
			discovered:   discoveredH200,
			check: func(t *testing.T, result *unstructured.Unstructured) {
				if got := v1beta2String(t, result, "spec", "workload", "trace", "format"); got != "Dynamo" {
					t.Fatalf("workload.trace.format = %q, want the Dynamo default", got)
				}
			},
		},
		{
			name: "v1beta2 trace format admits only dynamo",
			request: v1beta2DGDRForAdmission(func(spec map[string]any) {
				trace := v1beta2TraceForAdmission("w.jsonl")
				trace["format"] = "mooncake"
				spec["workload"] = map[string]any{"trace": trace}
			}),
			gpuDiscovery:  true,
			discovered:    discoveredH200,
			wantSchemaErr: `spec.workload.trace.format: Unsupported value: "mooncake": supported values: "Dynamo"`,
		},
		{
			name: "v1beta2 trace source requires a persistentVolumeClaim",
			request: v1beta2DGDRForAdmission(func(spec map[string]any) {
				trace := v1beta2TraceForAdmission("w.jsonl")
				trace["source"] = map[string]any{}
				spec["workload"] = map[string]any{"trace": trace}
			}),
			gpuDiscovery: true,
			discovered:   discoveredH200,
			wantCELErr:   `spec.workload.trace.source: Invalid value: persistentVolumeClaim is required`,
		},
		{
			name: "v1beta2 static and trace are mutually exclusive",
			request: v1beta2DGDRForAdmission(func(spec map[string]any) {
				spec["workload"] = map[string]any{"static": map[string]any{}, "trace": v1beta2TraceForAdmission("w.jsonl")}
			}),
			gpuDiscovery: true,
			discovered:   discoveredH200,
			wantCELErr:   `spec.workload: Invalid value: static and trace are mutually exclusive`,
		},
		{
			name: "v1beta2 input overrides may restate the trace source",
			request: v1beta2DGDRForAdmission(func(spec map[string]any) {
				spec["workload"] = map[string]any{"trace": v1beta2TraceForAdmission("w.jsonl.gz")}
				setV1beta2InputOverrides(spec, map[string]any{"traffic": map[string]any{
					"source": map[string]any{
						"type": "trace", "format": "dynamo", "paths": []any{"/var/run/aisimulate/trace/trace.jsonl.gz"},
					},
				}})
			}),
			gpuDiscovery: true,
			discovered:   discoveredH200,
		},
		{
			name: "v1beta2 input overrides may replace the trace source",
			request: v1beta2DGDRForAdmission(func(spec map[string]any) {
				spec["workload"] = map[string]any{"trace": v1beta2TraceForAdmission("w.jsonl")}
				setV1beta2InputOverrides(spec, map[string]any{"traffic": map[string]any{
					"source": map[string]any{"type": "synthetic", "format": nil, "paths": nil, "input_tokens": 512, "output_tokens": 64},
					"load":   map[string]any{"type": "constant_rate", "requests_per_second": 2.0},
					"stop":   map[string]any{"requests": 8},
				}})
			}),
			gpuDiscovery: true,
			discovered:   discoveredH200,
			check: func(t *testing.T, result *unstructured.Unstructured) {
				if got := v1beta2String(t, result, "spec", "aisim", "inputOverrides", "traffic", "source", "type"); got != "synthetic" {
					t.Fatalf("inputOverrides.traffic.source.type = %q, want the override kept", got)
				}
			},
		},
		{
			name: "v1beta2 source replacement must remove fields unsupported by the selected source",
			request: v1beta2DGDRForAdmission(func(spec map[string]any) {
				spec["workload"] = map[string]any{"trace": v1beta2TraceForAdmission("w.jsonl")}
				setV1beta2InputOverrides(spec, map[string]any{"traffic": map[string]any{
					"source": map[string]any{"type": "synthetic", "format": "mooncake", "paths": []any{"/etc/passwd"}},
				}})
			}),
			gpuDiscovery: true,
			discovered:   discoveredH200,
			wantWebhook: []string{
				`spec: Invalid value: "<redacted>": generated AISimulate input at /traffic violates JSON Schema keyword anyOf; alternatives reject /traffic/source, /traffic/source/type`,
			},
		},
		// A v1beta2 trace in a v1beta1 carrier stored without admission: CEL ratchets the unchanged
		// trace on the next v1beta2 write, so the structural webhook recursion rejects it.
		{
			name:               "v1beta2 carrier trace subPath with a NUL character",
			oldRequest:         v1beta1CarrierForAdmission(map[string]any{"trace": v1beta2TraceForAdmission("retune/w\x00.jsonl")}),
			request:            v1beta2TraceRequestForAdmission(map[string]any{"trace": v1beta2TraceForAdmission("retune/w\x00.jsonl")}),
			seedWithoutWebhook: true,
			gpuDiscovery:       true,
			discovered:         discoveredH200,
			wantWebhook: []string{
				"spec.workload.trace.source.persistentVolumeClaim.subPath: Invalid value: \"retune/w\\x00.jsonl\": subPath must not contain a NUL character",
			},
			// CEL ratchets the unchanged trace and reports what it tolerated as a warning.
			wantWarnings: []string{
				`spec.workload.trace.source.persistentVolumeClaim.subPath: Invalid value: "string": subPath must not contain a NUL character`,
			},
		},
		{
			name:               "v1beta2 carrier trace subPath longer than its limit",
			oldRequest:         v1beta1CarrierForAdmission(map[string]any{"trace": v1beta2TraceForAdmission(strings.Repeat("a", 1025))}),
			request:            v1beta2TraceRequestForAdmission(map[string]any{"trace": v1beta2TraceForAdmission(strings.Repeat("a", 1025))}),
			seedWithoutWebhook: true,
			gpuDiscovery:       true,
			discovered:         discoveredH200,
			wantWebhook: []string{
				"spec.workload.trace.source.persistentVolumeClaim.subPath: Too long: may not be more than 1024 characters",
			},
		},
		{
			name:               "v1beta2 carrier trace without a format receives the default on the next write",
			oldRequest:         v1beta1CarrierForAdmission(map[string]any{"trace": map[string]any{"source": map[string]any{"persistentVolumeClaim": map[string]any{"claimName": "request-traces", "subPath": "w.jsonl"}}}}),
			request:            v1beta2TraceRequestForAdmission(map[string]any{"trace": map[string]any{"source": map[string]any{"persistentVolumeClaim": map[string]any{"claimName": "request-traces", "subPath": "w.jsonl"}}}}),
			seedWithoutWebhook: true,
			gpuDiscovery:       true,
			discovered:         discoveredH200,
			check: func(t *testing.T, result *unstructured.Unstructured) {
				if got := v1beta2String(t, result, "spec", "workload", "trace", "format"); got != "Dynamo" {
					t.Fatalf("workload.trace.format = %q, want the Dynamo default", got)
				}
			},
		},
		{
			name:               "v1beta2 carrier trace source without a persistentVolumeClaim",
			oldRequest:         v1beta1CarrierForAdmission(map[string]any{"trace": map[string]any{"format": "Dynamo", "source": map[string]any{}}}),
			request:            v1beta2TraceRequestForAdmission(map[string]any{"trace": map[string]any{"format": "Dynamo", "source": map[string]any{}}}),
			seedWithoutWebhook: true,
			gpuDiscovery:       true,
			discovered:         discoveredH200,
			wantWebhook: []string{
				`spec.workload.trace.source.persistentVolumeClaim: Required value`,
				`spec: Invalid value: "<redacted>": generated AISimulate input at /traffic violates JSON Schema keyword anyOf; alternatives reject /traffic/source, /traffic/source/type`,
			},
			// CEL ratchets the unchanged trace and reports what it tolerated as a warning.
			wantWarnings: []string{
				`spec.workload.trace.source: Invalid value: "object": persistentVolumeClaim is required`,
			},
		},
		{
			name:               "v1beta2 carrier trace errors are reported together in field order",
			oldRequest:         v1beta1CarrierForAdmission(map[string]any{"static": map[string]any{}, "trace": map[string]any{"format": "mooncake", "source": map[string]any{"persistentVolumeClaim": map[string]any{"claimName": "Bad_Claim", "subPath": "../w.jsonl"}}, "replay": map[string]any{"arrivalSpeedupRatio": 0.0}}}),
			request:            v1beta2TraceRequestForAdmission(map[string]any{"static": map[string]any{}, "trace": map[string]any{"format": "mooncake", "source": map[string]any{"persistentVolumeClaim": map[string]any{"claimName": "Bad_Claim", "subPath": "../w.jsonl"}}, "replay": map[string]any{"arrivalSpeedupRatio": 0.0}}}),
			seedWithoutWebhook: true,
			gpuDiscovery:       true,
			discovered:         discoveredH200,
			wantWebhook: []string{
				`spec.workload: Forbidden: static and trace are mutually exclusive`,
				`spec.workload.trace.source.persistentVolumeClaim.claimName: Invalid value: "Bad_Claim": a lowercase RFC 1123 subdomain must consist of lower case alphanumeric characters, '-' or '.', and must start and end with an alphanumeric character (e.g. 'example.com', regex used for validation is '[a-z0-9]([-a-z0-9]*[a-z0-9])?(\.[a-z0-9]([-a-z0-9]*[a-z0-9])?)*')`,
				`spec.workload.trace.source.persistentVolumeClaim.subPath: Invalid value: "../w.jsonl": subPath must be relative to the claim root without empty, '.' or '..' segments`,
				`spec.workload.trace.replay.arrivalSpeedupRatio: Invalid value: 0: must be greater than 0`,
				`spec: Invalid value: "<redacted>": cannot be lowered to the public AISimulate recommendation input: spec.workload.trace.format: unsupported trace format "mooncake"`,
			},
			// CEL ratchets the unchanged trace and reports what it tolerated as a warning.
			wantWarnings: []string{
				`spec.workload: Invalid value: "object": static and trace are mutually exclusive`,
				`spec.workload.trace.source.persistentVolumeClaim.subPath: Invalid value: "string": subPath must be relative to the claim root without empty, '.' or '..' segments`,
			},
		},
		{
			name: "v1beta2 a trace accepts load, source and stop overrides",
			request: v1beta2DGDRForAdmission(func(spec map[string]any) {
				spec["workload"] = map[string]any{"trace": v1beta2TraceForAdmission("w.jsonl")}
				setV1beta2InputOverrides(spec, map[string]any{"traffic": map[string]any{
					"load":   map[string]any{"speedup": 2.0},
					"source": map[string]any{"block_size": 64},
					"stop":   map[string]any{"requests": 8},
				}})
			}),
			gpuDiscovery: true,
			discovered:   discoveredH200,
		},
		{
			name: "v1beta2 source overrides stay allowed without a trace",
			request: v1beta2DGDRForAdmission(func(spec map[string]any) {
				setV1beta2InputOverrides(spec, map[string]any{"traffic": map[string]any{
					"source": map[string]any{"type": "trace", "format": "dynamo", "paths": []any{"/x"}, "input_tokens": nil, "output_tokens": nil},
					"load":   map[string]any{"type": "trace_timestamps", "concurrency": nil},
					"stop":   map[string]any{"requests": nil},
				}})
			}),
			gpuDiscovery: true,
			discovered:   discoveredH200,
		},
		{
			name: "v1beta2 a null traffic override may delete the traffic a trace lowers",
			request: v1beta2DGDRForAdmission(func(spec map[string]any) {
				spec["workload"] = map[string]any{"trace": v1beta2TraceForAdmission("w.jsonl")}
				setV1beta2InputOverrides(spec, map[string]any{"traffic": nil})
			}),
			gpuDiscovery: true,
			discovered:   discoveredH200,
		},
		{
			name: "v1beta2 deleting a trace source without replacement fails input validation",
			request: v1beta2DGDRForAdmission(func(spec map[string]any) {
				spec["workload"] = map[string]any{"trace": v1beta2TraceForAdmission("w.jsonl")}
				setV1beta2InputOverrides(spec, map[string]any{"traffic": map[string]any{"source": nil}})
			}),
			gpuDiscovery: true,
			discovered:   discoveredH200,
			wantWebhook: []string{
				`spec: Invalid value: "<redacted>": generated AISimulate input at /traffic violates JSON Schema keyword anyOf`,
			},
		},
		{
			name:       "v1beta2 update to duplicate backends is rejected",
			oldRequest: v1beta2DGDRForAdmission(nil),
			request: v1beta2DGDRForAdmission(func(spec map[string]any) {
				spec["backends"] = []any{"sglang", "sglang"}
			}),
			gpuDiscovery:  true,
			discovered:    discoveredH200,
			wantSchemaErr: `spec.backends[1]: Duplicate value: "sglang"`,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			admissionHardware.set(tt.discovered, tt.discoveryErr)
			t.Cleanup(func() { admissionHardware.set(gpu.GPUInfo{}, nil) })

			gates := features.Gates{GPUDiscovery: tt.gpuDiscovery}
			test := admissionTestCase{
				object:             tt.request,
				oldObject:          tt.oldRequest,
				gates:              gates,
				seedWithoutWebhook: tt.seedWithoutWebhook,
				wantSchemaError:    tt.wantSchemaErr,
				wantCELError:       tt.wantCELErr,
				wantStatusError:    tt.wantStatusErr,
				wantWebhookErrors:  tt.wantWebhook,
				wantFieldErrors:    tt.wantFieldErrors,
				wantWarnings:       tt.wantWarnings,
				beforeUpdate:       tt.beforeUpdate,
			}

			if tt.oldRequest != nil && !tt.gpuDiscovery {
				seedGates := gates
				seedGates.GPUDiscovery = true
				test.seedGates = &seedGates
			}
			actual := runAdmissionTest(t, test)
			if tt.check != nil {
				tt.check(t, actual)
			}
			if tt.wantImage != "" {
				image, found, err := unstructured.NestedString(actual.Object, "spec", "image")
				if err != nil || !found {
					t.Fatalf("read defaulted spec.image: found=%v, err=%v", found, err)
				}
				if image != tt.wantImage {
					t.Fatalf("defaulted spec.image = %q, want %q", image, tt.wantImage)
				}
			}
		})
	}
}

func TestDynamoGraphDeploymentRequestStatusRepresentationMatchesSpec(t *testing.T) {
	tests := []struct {
		name         string
		createObject runtime.Object
		statusObject runtime.Object
		status       map[string]any
	}{
		{
			name:         "v1alpha1 native spec rejects v1beta2 status",
			createObject: alphaDGDRForAdmission(nil),
			statusObject: alphaDGDRForAdmission(nil),
			status:       map[string]any{"v1beta2": map[string]any{"observedGeneration": int64(1)}},
		},
		{
			name:         "v1alpha1 v1beta2 spec rejects native status",
			createObject: beta2DGDRForAdmission(setBeta2AdmissionHardware),
			statusObject: alphaDGDRForAdmission(nil),
			status:       map[string]any{"state": string(nvidiacomv1alpha1.DGDRStatePending)},
		},
		{
			name:         "v1beta1 native spec rejects v1beta2 status",
			createObject: betaDGDRForAdmission(nil),
			statusObject: betaDGDRForAdmission(nil),
			status:       map[string]any{"v1beta2": map[string]any{"observedGeneration": int64(1)}},
		},
		{
			name:         "v1beta1 v1beta2 spec rejects native status",
			createObject: beta2DGDRForAdmission(setBeta2AdmissionHardware),
			statusObject: betaDGDRForAdmission(nil),
			status:       map[string]any{"phase": string(nvidiacomv1beta1.DGDRPhasePending)},
		},
		{
			name:         "v1beta2 native spec rejects v1beta1 status",
			createObject: beta2DGDRForAdmission(setBeta2AdmissionHardware),
			statusObject: beta2DGDRForAdmission(nil),
			status:       map[string]any{"v1beta1": map[string]any{"phase": string(nvidiacomv1beta1.DGDRPhasePending)}},
		},
		{
			name:         "v1beta2 v1beta1 spec rejects native status",
			createObject: betaDGDRForAdmission(nil),
			statusObject: beta2DGDRForAdmission(nil),
			status:       map[string]any{"observedGeneration": int64(1)},
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			t.Log("Create a request through the production API and conversion path")
			env := admissionEnv.ForTest(t)
			admissionGate.set(features.Gates{GPUDiscovery: true})
			setAdmissionH100Topology()
			warnings := &warningRecorder{}
			createClient := newAdmissionResourceClient(t, env, test.createObject, "", warnings)
			object, _ := admissionObject(t, test.createObject, env.Namespace(), nil)
			created, err := createClient.Create(t.Context(), object, metav1.CreateOptions{})
			if err != nil {
				t.Fatalf("create request: %v", err)
			}

			t.Log("Read the request through the API version used for the status update")
			statusClient := newAdmissionResourceClient(t, env, test.statusObject, "", warnings)
			converted, err := statusClient.Get(t.Context(), created.GetName(), metav1.GetOptions{})
			if err != nil {
				t.Fatalf("get request for status update: %v", err)
			}

			t.Log("Replace status with the representation opposite to spec")
			if err := unstructured.SetNestedMap(converted.Object, test.status, "status"); err != nil {
				t.Fatalf("set mismatched status: %v", err)
			}
			_, err = statusClient.UpdateStatus(t.Context(), converted, metav1.UpdateOptions{})
			if err == nil || !strings.Contains(err.Error(), "nonempty status must use the representation selected by spec") {
				t.Fatalf("status update error = %v, want representation mismatch", err)
			}
		})
	}
}

func TestDynamoGraphDeploymentRequestV1Beta2EmptyStatusSurvivesV1Alpha1(t *testing.T) {
	t.Log("Create a native v1beta2 request with empty status")
	env := admissionEnv.ForTest(t)
	admissionGate.set(features.Gates{GPUDiscovery: true})
	setAdmissionH100Topology()
	warnings := &warningRecorder{}
	beta2Fixture := beta2DGDRForAdmission(func(request *nvidiacomv1beta2.DynamoGraphDeploymentRequest) {
		request.Name = "empty-status-alpha-bridge"
		setBeta2AdmissionHardware(request)
	})
	beta2Client := newAdmissionResourceClient(t, env, beta2Fixture, "", warnings)
	object, _ := admissionObject(t, beta2Fixture, env.Namespace(), nil)
	created, err := beta2Client.Create(t.Context(), object, metav1.CreateOptions{})
	if err != nil {
		t.Fatalf("create v1beta2 request: %v", err)
	}

	t.Log("Read and write the empty status through v1alpha1")
	alphaClient := newAdmissionResourceClient(t, env, alphaDGDRForAdmission(nil), "", warnings)
	alpha, err := alphaClient.Get(t.Context(), created.GetName(), metav1.GetOptions{})
	if err != nil {
		t.Fatalf("get request as v1alpha1: %v", err)
	}
	assertEmptyDGDRStatus(t, alpha)
	alpha, err = alphaClient.UpdateStatus(t.Context(), alpha, metav1.UpdateOptions{})
	if err != nil {
		t.Fatalf("write empty v1alpha1 status: %v", err)
	}

	t.Log("Read the request as v1beta2 and prove native status can still be written")
	converted, err := beta2Client.Get(t.Context(), alpha.GetName(), metav1.GetOptions{})
	if err != nil {
		t.Fatalf("get request as v1beta2: %v", err)
	}
	assertEmptyDGDRStatus(t, converted)
	if err := unstructured.SetNestedField(converted.Object, int64(1), "status", "observedGeneration"); err != nil {
		t.Fatalf("set native v1beta2 status: %v", err)
	}
	if _, err := beta2Client.UpdateStatus(t.Context(), converted, metav1.UpdateOptions{}); err != nil {
		t.Fatalf("write native v1beta2 status after v1alpha1 round-trip: %v", err)
	}
}

func assertEmptyDGDRStatus(t *testing.T, object *unstructured.Unstructured) {
	t.Helper()
	status, found, err := unstructured.NestedMap(object.Object, "status")
	if err != nil {
		t.Fatalf("read status: %v", err)
	}
	if found && len(status) != 0 {
		t.Fatalf("status = %v, want empty", status)
	}
}

func betaDGDRForAdmission(
	mutate func(*nvidiacomv1beta1.DynamoGraphDeploymentRequest),
) *nvidiacomv1beta1.DynamoGraphDeploymentRequest {
	request := &nvidiacomv1beta1.DynamoGraphDeploymentRequest{
		APIVersion: nvidiacomv1beta1.GroupVersion.String(),
		Kind:       "DynamoGraphDeploymentRequest",
		Name:       "test-dgdr", Namespace: "default",
		Spec: nvidiacomv1beta1.DynamoGraphDeploymentRequestSpec{
			Model:                  "Qwen/Qwen3-0.6B",
			Backend:                nvidiacomv1beta1.BackendTypeVllm,
			Image:                  "profiler:latest",
			RuntimeVersionOverride: "1.1.0",
			SearchStrategy:         nvidiacomv1beta1.SearchStrategyRapid,
		},
	}
	if mutate != nil {
		mutate(request)
	}
	return request
}

func alphaDGDRForAdmission(
	mutate func(*nvidiacomv1alpha1.DynamoGraphDeploymentRequest),
) *nvidiacomv1alpha1.DynamoGraphDeploymentRequest {
	request := &nvidiacomv1alpha1.DynamoGraphDeploymentRequest{
		APIVersion: nvidiacomv1alpha1.GroupVersion.String(),
		Kind:       "DynamoGraphDeploymentRequest",
		Name:       "test-dgdr", Namespace: "default",
		Spec: nvidiacomv1alpha1.DynamoGraphDeploymentRequestSpec{
			Model:                  "Qwen/Qwen3-0.6B",
			Backend:                "vllm",
			RuntimeVersionOverride: "1.1.0",
			ProfilingConfig: &nvidiacomv1alpha1.ProfilingConfigSpec{
				ProfilerImage: "profiler:latest",
			},
		},
	}
	if mutate != nil {
		mutate(request)
	}
	return request
}

func beta2DGDRForAdmission(
	mutate func(*nvidiacomv1beta2.DynamoGraphDeploymentRequest),
) *nvidiacomv1beta2.DynamoGraphDeploymentRequest {
	request := &nvidiacomv1beta2.DynamoGraphDeploymentRequest{
		APIVersion: nvidiacomv1beta2.GroupVersion.String(),
		Kind:       "DynamoGraphDeploymentRequest",
		Name:       "test-dgdr", Namespace: "default",
		Spec: nvidiacomv1beta2.DynamoGraphDeploymentRequestSpec{
			NativeSearchInput: nvidiacomv1beta2.NativeSearchInput{
				Model: &nvidiacomv1beta2.ModelSpec{Name: "Qwen/Qwen3-0.6B"},
			},
		},
	}
	if mutate != nil {
		mutate(request)
	}
	return request
}

// beta2SchemaDGDRForAdmission constructs explicit native input, including a tiny
// workload, so legacy seeds remain unchanged when current defaulting runs on UPDATE.
func beta2SchemaDGDRForAdmission(
	overrides string,
	mutate func(*nvidiacomv1beta2.DynamoGraphDeploymentRequest),
) *nvidiacomv1beta2.DynamoGraphDeploymentRequest {
	request := beta2DGDRForAdmission(setBeta2AdmissionHardware)
	request.Spec.Backends = []nvidiacomv1beta2.Backend{nvidiacomv1beta2.BackendVLLM}
	request.Spec.Workload = &nvidiacomv1beta2.WorkloadSpec{Static: &nvidiacomv1beta2.StaticWorkloadSpec{
		InputTokens: new(int32(2)), OutputTokens: new(int32(1)),
		Load: &nvidiacomv1beta2.StaticLoadSpec{Concurrency: new(int32(1))},
	}}
	request.Spec.Objective = &nvidiacomv1beta2.ObjectiveSpec{
		Mode:   nvidiacomv1beta2.ObjectiveModeOptimize,
		Metric: new(nvidiacomv1beta2.ObjectiveMetric("Throughput")),
		SLA:    &nvidiacomv1beta2.ObjectiveSLASpec{},
	}
	request.Spec.Recommendation = &nvidiacomv1beta2.RecommendationSpec{MaxCandidates: 1}
	request.Spec.AISim = &nvidiacomv1beta2.AISimSpec{
		InputOverrides: &runtime.RawExtension{Raw: []byte(overrides)},
	}
	if mutate != nil {
		mutate(request)
	}
	return request
}

const v1beta2AdmissionModel = "Qwen/Qwen3-0.6B"

// v1beta2DGDRForAdmission builds a v1beta2 Request as a client sends it, before the CRD
// defaults. It is unstructured on purpose: an omitted field,
// an explicit empty object and a null are different requests, and typed Go cannot tell them
// apart.
func v1beta2DGDRForAdmission(mutate func(spec map[string]any)) *unstructured.Unstructured {
	spec := map[string]any{"model": map[string]any{"name": v1beta2AdmissionModel}}
	if mutate != nil {
		mutate(spec)
	}
	metadata := map[string]any{"name": "test-v1beta2-dgdr", "namespace": "default"}
	return &unstructured.Unstructured{Object: map[string]any{
		"apiVersion": "nvidia.com/v1beta2",
		"kind":       "DynamoGraphDeploymentRequest",
		"metadata":   metadata,
		"spec":       spec,
	}}
}

// assertKVTransferBandwidth checks that admission stored the typed KV-transfer bandwidth unchanged.
func assertKVTransferBandwidth(t *testing.T, result *unstructured.Unstructured, want float64) {
	t.Helper()
	got, found, err := unstructured.NestedFloat64(result.Object, "spec", "hardware", "interconnect", "kvTransferBandwidthGBps")
	if err != nil || !found || got != want {
		t.Fatalf("spec.hardware.interconnect.kvTransferBandwidthGBps = %v, found=%v, err=%v; want %v", got, found, err, want)
	}
}

// v1beta1CarrierForAdmission is a v1beta1 Request carrying a v1beta2 spec with workload under the
// name v1beta2DGDRForAdmission uses. Only conversion writes such a carrier, so seed it without the
// webhook.
func v1beta1CarrierForAdmission(workload map[string]any) *unstructured.Unstructured {
	request := v1beta2TraceRequestForAdmission(workload)
	request.SetAPIVersion("nvidia.com/v1beta1")
	request.Object["spec"] = map[string]any{"v1beta2": request.Object["spec"]}
	return request
}

func v1beta2TraceRequestForAdmission(workload map[string]any) *unstructured.Unstructured {
	return v1beta2DGDRForAdmission(func(spec map[string]any) {
		spec["workload"] = workload
		spec["hardware"] = map[string]any{
			"gpu": map[string]any{"sku": "h200_sxm", "budget": int64(8)}, "numGpusPerNode": int64(8),
		}
	})
}

func v1beta2TraceForAdmission(subPath string) map[string]any {
	return map[string]any{
		"format": "Dynamo",
		"source": map[string]any{"persistentVolumeClaim": map[string]any{"claimName": "request-traces", "subPath": subPath}},
	}
}

func v1beta2Field(t *testing.T, obj *unstructured.Unstructured, path ...string) (any, bool) {
	t.Helper()
	value, found, err := unstructured.NestedFieldNoCopy(obj.Object, path...)
	if err != nil {
		t.Fatalf("read %v: %v", path, err)
	}
	return value, found
}

func v1beta2String(t *testing.T, obj *unstructured.Unstructured, path ...string) string {
	t.Helper()
	value, found := v1beta2Field(t, obj, path...)
	if !found {
		t.Fatalf("%v is not set", path)
	}
	text, ok := value.(string)
	if !ok {
		t.Fatalf("%v = %#v, want a string", path, value)
	}
	return text
}

// setV1beta2InputOverrides replaces any input overrides the fixture carried.
func setV1beta2InputOverrides(spec map[string]any, overrides map[string]any) {
	aisim, _ := spec["aisim"].(map[string]any)
	if aisim == nil {
		aisim = map[string]any{}
		spec["aisim"] = aisim
	}
	aisim["inputOverrides"] = overrides
}

// setBeta2AdmissionHardware names the hardware, so fixtures do not depend on GPU discovery.
func setBeta2AdmissionHardware(request *nvidiacomv1beta2.DynamoGraphDeploymentRequest) {
	sku, budget, numGPUsPerNode := "h100_sxm", int32(4), int32(4)
	request.Spec.Hardware = &nvidiacomv1beta2.HardwareSpec{
		GPU:            &nvidiacomv1beta2.GPUHardwareSpec{SKU: &sku, Budget: &budget},
		NumGPUsPerNode: &numGPUsPerNode,
	}
}
