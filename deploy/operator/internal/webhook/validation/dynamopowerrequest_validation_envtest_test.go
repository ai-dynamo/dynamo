/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package validation_test

import (
	"bufio"
	"bytes"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"testing"

	nvidiacomv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1alpha1"
	rbacv1 "k8s.io/api/rbac/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	utilyaml "k8s.io/apimachinery/pkg/util/yaml"
	"sigs.k8s.io/controller-runtime/pkg/client"
	sigsyaml "sigs.k8s.io/yaml"
)

const powerRequestTestGPU = "GPU-0b0a5d5a-ec0b-c0f1-d3e4-1234567890ab"

func TestDynamoPowerRequestSchema(t *testing.T) {
	tests := []struct {
		name string
		test admissionTestCase
	}{
		{
			name: "a complete request is accepted",
			test: admissionTestCase{object: powerRequestForAdmission()},
		},
		{
			name: "a request with only a default cap is accepted",
			test: admissionTestCase{object: func() *nvidiacomv1alpha1.DynamoPowerRequest {
				request := powerRequestForAdmission()
				request.Spec.PodCaps = nil
				request.Spec.GPUCaps = nil
				return request
			}()},
		},
		{
			name: "a cap of 0 W is refused",
			test: admissionTestCase{
				object: func() *nvidiacomv1alpha1.DynamoPowerRequest {
					request := powerRequestForAdmission()
					request.Spec.PodCaps[0].Watts = 0
					return request
				}(),
				wantSchemaError: `spec.podCaps[0].watts: Invalid value: 0: spec.podCaps[0].watts in body should be greater than or equal to 1`,
			},
		},
		{
			name: "a cap written in milliwatts is refused",
			test: admissionTestCase{
				object: func() *nvidiacomv1alpha1.DynamoPowerRequest {
					request := powerRequestForAdmission()
					request.Spec.GPUCaps[0].Watts = 600000
					return request
				}(),
				wantSchemaError: `spec.gpuCaps[0].watts: Invalid value: 600000: spec.gpuCaps[0].watts in body should be less than or equal to 10000`,
			},
		},
		{
			name: "a default cap of 0 W is refused",
			test: admissionTestCase{
				object: func() *nvidiacomv1alpha1.DynamoPowerRequest {
					request := powerRequestForAdmission()
					request.Spec.DefaultWatts = 0
					return request
				}(),
				wantSchemaError: `spec.defaultWatts: Invalid value: 0: spec.defaultWatts in body should be greater than or equal to 1`,
			},
		},
		{
			name: "a fallback timeout under 30 s is refused",
			test: admissionTestCase{
				object: func() *nvidiacomv1alpha1.DynamoPowerRequest {
					request := powerRequestForAdmission()
					request.Spec.Fallback.AfterSeconds = 10
					return request
				}(),
				wantSchemaError: `spec.fallback.afterSeconds: Invalid value: 10: spec.fallback.afterSeconds in body should be greater than or equal to 30`,
			},
		},
		{
			name: "a fallback timeout over one day is refused",
			test: admissionTestCase{
				object: func() *nvidiacomv1alpha1.DynamoPowerRequest {
					request := powerRequestForAdmission()
					request.Spec.Fallback.AfterSeconds = 86401
					return request
				}(),
				wantSchemaError: `spec.fallback.afterSeconds: Invalid value: 86401: spec.fallback.afterSeconds in body should be less than or equal to 86400`,
			},
		},
		{
			name: "a fallback cap of 0 W is refused",
			test: admissionTestCase{
				object: func() *nvidiacomv1alpha1.DynamoPowerRequest {
					request := powerRequestForAdmission()
					request.Spec.Fallback.Watts = 0
					return request
				}(),
				wantSchemaError: `spec.fallback.watts: Invalid value: 0: spec.fallback.watts in body should be greater than or equal to 1`,
			},
		},
		{
			name: "two entries for one Pod are refused",
			test: admissionTestCase{
				object: func() *nvidiacomv1alpha1.DynamoPowerRequest {
					request := powerRequestForAdmission()
					request.Spec.PodCaps = append(request.Spec.PodCaps, nvidiacomv1alpha1.DynamoPowerPodCap{
						PodName: "llama-decode-0", Watts: 600,
					})
					return request
				}(),
				wantSchemaError: `spec.podCaps[1]: Duplicate value: map[string]interface {}{"podName":"llama-decode-0"}`,
			},
		},
		{
			name: "two entries for one GPU are refused",
			test: admissionTestCase{
				object: func() *nvidiacomv1alpha1.DynamoPowerRequest {
					request := powerRequestForAdmission()
					request.Spec.GPUCaps = append(request.Spec.GPUCaps, nvidiacomv1alpha1.DynamoPowerGPUCap{
						GPUUUID: powerRequestTestGPU, Watts: 550,
					})
					return request
				}(),
				wantSchemaError: `spec.gpuCaps[1]: Duplicate value: map[string]interface {}{"gpuUUID":"` + powerRequestTestGPU + `"}`,
			},
		},
		{
			name: "more Pod entries than the limit are refused",
			test: admissionTestCase{
				object: func() *nvidiacomv1alpha1.DynamoPowerRequest {
					request := powerRequestForAdmission()
					request.Spec.PodCaps = make([]nvidiacomv1alpha1.DynamoPowerPodCap, 2049)
					for i := range request.Spec.PodCaps {
						request.Spec.PodCaps[i] = nvidiacomv1alpha1.DynamoPowerPodCap{PodName: fmt.Sprintf("llama-decode-%d", i), Watts: 650}
					}
					return request
				}(),
				wantSchemaError: `spec.podCaps: Too many: 2049: must have at most 2048 items`,
			},
		},
		{
			name: "a GPU UUID in upper case is refused",
			test: admissionTestCase{
				object: func() *nvidiacomv1alpha1.DynamoPowerRequest {
					request := powerRequestForAdmission()
					request.Spec.GPUCaps[0].GPUUUID = "GPU-0B0A5D5A-EC0B-C0F1-D3E4-1234567890AB"
					return request
				}(),
				wantSchemaError: `spec.gpuCaps[0].gpuUUID: Invalid value: "GPU-0B0A5D5A-EC0B-C0F1-D3E4-1234567890AB": spec.gpuCaps[0].gpuUUID in body should match '^GPU-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$'`,
			},
		},
		{
			name: "an empty podSelector is refused",
			test: admissionTestCase{
				object: func() *nvidiacomv1alpha1.DynamoPowerRequest {
					request := powerRequestForAdmission()
					request.Spec.PodSelector = metav1.LabelSelector{}
					return request
				}(),
				wantCELError: `spec.podSelector: Invalid value: podSelector must select by at least one label`,
			},
		},
		{
			name: "a podSelector with only an expression is accepted",
			test: admissionTestCase{object: func() *nvidiacomv1alpha1.DynamoPowerRequest {
				request := powerRequestForAdmission()
				request.Spec.PodSelector = metav1.LabelSelector{MatchExpressions: []metav1.LabelSelectorRequirement{{
					Key: "nvidia.com/dynamo-graph-deployment-name", Operator: metav1.LabelSelectorOpIn, Values: []string{"llama"},
				}}}
				return request
			}()},
		},
		{
			name: "a controller name with a slash is refused",
			test: admissionTestCase{
				object: func() *nvidiacomv1alpha1.DynamoPowerRequest {
					request := powerRequestForAdmission()
					request.Spec.Controller = "example.com/power"
					return request
				}(),
				wantSchemaError: `spec.controller: Invalid value: "example.com/power": spec.controller in body should match '^[a-z0-9]([-a-z0-9.]*[a-z0-9])?$'`,
			},
		},
		{
			name: "a higher decisionNumber is accepted",
			test: admissionTestCase{
				oldObject: powerRequestForAdmission(),
				object: func() *nvidiacomv1alpha1.DynamoPowerRequest {
					request := powerRequestForAdmission()
					request.Spec.DecisionNumber = 6
					request.Spec.PodCaps[0].Watts = 620
					return request
				}(),
			},
		},
		{
			name: "an unchanged decisionNumber is accepted on a label edit",
			test: admissionTestCase{
				oldObject: powerRequestForAdmission(),
				object: func() *nvidiacomv1alpha1.DynamoPowerRequest {
					request := powerRequestForAdmission()
					request.Labels = map[string]string{"team": "a"}
					return request
				}(),
			},
		},
		{
			name: "a lower decisionNumber is refused",
			test: admissionTestCase{
				oldObject: powerRequestForAdmission(),
				object: func() *nvidiacomv1alpha1.DynamoPowerRequest {
					request := powerRequestForAdmission()
					request.Spec.DecisionNumber = 4
					return request
				}(),
				wantCELError: `spec.decisionNumber: Invalid value: "integer": decisionNumber must not decrease`,
			},
		},
		{
			name: "a changed controller is refused",
			test: admissionTestCase{
				oldObject: powerRequestForAdmission(),
				object: func() *nvidiacomv1alpha1.DynamoPowerRequest {
					request := powerRequestForAdmission()
					request.Spec.Controller = "other.example.com"
					request.Spec.DecisionNumber = 6
					return request
				}(),
				wantCELError: `spec.controller: Invalid value: "string": controller is immutable`,
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			runAdmissionTest(t, tt.test)
		})
	}
}

// TestDynamoPowerRequestSampleAppliesCleanly reads every document of the published sample
// strictly, so a field the Go types do not know fails, and creates each one through the API server.
func TestDynamoPowerRequestSampleAppliesCleanly(t *testing.T) {
	t.Log("Read the sample's documents")
	content, err := os.ReadFile(filepath.Join("..", "..", "..", "samples", "dynamo-power-request.yaml"))
	if err != nil {
		t.Fatalf("read sample: %v", err)
	}
	reader := utilyaml.NewYAMLReader(bufio.NewReader(bytes.NewReader(content)))
	env := admissionEnv.ForTest(t)

	var kinds []string
	for {
		document, readErr := reader.Read()
		if errors.Is(readErr, io.EOF) {
			break
		}
		if readErr != nil {
			t.Fatalf("read sample document: %v", readErr)
		}

		t.Log("Decode the document strictly into its Go type")
		var typeMeta metav1.TypeMeta
		if err := sigsyaml.Unmarshal(document, &typeMeta); err != nil {
			t.Fatalf("read sample document kind: %v", err)
		}
		var object client.Object
		switch typeMeta.Kind {
		case "Role":
			object = &rbacv1.Role{}
		case "RoleBinding":
			object = &rbacv1.RoleBinding{}
		case "DynamoPowerRequest":
			object = &nvidiacomv1alpha1.DynamoPowerRequest{}
		default:
			t.Fatalf("sample has unexpected kind %q", typeMeta.Kind)
		}
		if err := sigsyaml.UnmarshalStrict(document, object); err != nil {
			t.Fatalf("decode sample %s strictly: %v", typeMeta.Kind, err)
		}

		t.Log("Create the document in an isolated namespace through the API server")
		object.SetNamespace(env.Namespace())
		if err := env.Client().Create(t.Context(), object); err != nil {
			t.Fatalf("create sample %s: %v", typeMeta.Kind, err)
		}
		kinds = append(kinds, typeMeta.Kind)
	}

	t.Log("Check that the sample still carries the request and the RBAC that lets a controller write it")
	if want := []string{"Role", "RoleBinding", "DynamoPowerRequest"}; !slices.Equal(kinds, want) {
		t.Fatalf("sample kinds = %v, want %v", kinds, want)
	}
}

// powerRequestForAdmission returns a request that the schema accepts.
func powerRequestForAdmission() *nvidiacomv1alpha1.DynamoPowerRequest {
	return &nvidiacomv1alpha1.DynamoPowerRequest{
		Name: "llama-decode", Namespace: "default",
		Spec: nvidiacomv1alpha1.DynamoPowerRequestSpec{
			Controller: "power.example.com",
			PodSelector: metav1.LabelSelector{MatchLabels: map[string]string{
				"nvidia.com/dynamo-graph-deployment-name": "llama",
				"nvidia.com/dynamo-component-type":        "decode",
			}},
			DecisionNumber: 5,
			DefaultWatts:   700,
			PodCaps:        []nvidiacomv1alpha1.DynamoPowerPodCap{{PodName: "llama-decode-0", Watts: 650}},
			GPUCaps:        []nvidiacomv1alpha1.DynamoPowerGPUCap{{GPUUUID: powerRequestTestGPU, Watts: 600}},
			Fallback:       nvidiacomv1alpha1.DynamoPowerFallback{Watts: 1000, AfterSeconds: 120},
		},
	}
}
