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
	"strings"
	"testing"

	nvidiacomv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1alpha1"
	rbacv1 "k8s.io/api/rbac/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	utilyaml "k8s.io/apimachinery/pkg/util/yaml"
	"sigs.k8s.io/controller-runtime/pkg/client"
	sigsyaml "sigs.k8s.io/yaml"
)

const (
	gpuSettingsTestGPU                 = "GPU-0b0a5d5a-ec0b-c0f1-d3e4-1234567890ab"
	gpuSettingsSelectorExpressionError = "podSelector expressions must use In or NotIn with values, or Exists or DoesNotExist without values"
)

func TestDynamoGPUSettingsSchema(t *testing.T) {
	tests := []struct {
		name string
		test admissionTestCase
	}{
		{
			name: "complete settings are accepted",
			test: admissionTestCase{object: gpuSettingsForAdmission()},
		},
		{
			name: "only default settings are accepted",
			test: admissionTestCase{object: func() *nvidiacomv1alpha1.DynamoGPUSettings {
				settings := gpuSettingsForAdmission()
				settings.Spec.Pods = nil
				settings.Spec.GPUs = nil
				return settings
			}()},
		},
		{
			name: "a power limit of 0 W is refused",
			test: admissionTestCase{
				object: func() *nvidiacomv1alpha1.DynamoGPUSettings {
					settings := gpuSettingsForAdmission()
					settings.Spec.Pods[0].PowerLimitWatts = 0
					return settings
				}(),
				wantSchemaError: `spec.pods[0].powerLimitWatts: Invalid value: 0: spec.pods[0].powerLimitWatts in body should be greater than or equal to 1`,
			},
		},
		{
			name: "a Pod power limit over 10,000 W is refused",
			test: admissionTestCase{
				object: func() *nvidiacomv1alpha1.DynamoGPUSettings {
					settings := gpuSettingsForAdmission()
					settings.Spec.Pods[0].PowerLimitWatts = 10001
					return settings
				}(),
				wantSchemaError: `spec.pods[0].powerLimitWatts: Invalid value: 10001: spec.pods[0].powerLimitWatts in body should be less than or equal to 10000`,
			},
		},
		{
			name: "a GPU power limit of 0 W is refused",
			test: admissionTestCase{
				object: func() *nvidiacomv1alpha1.DynamoGPUSettings {
					settings := gpuSettingsForAdmission()
					settings.Spec.GPUs[0].PowerLimitWatts = 0
					return settings
				}(),
				wantSchemaError: `spec.gpus[0].powerLimitWatts: Invalid value: 0: spec.gpus[0].powerLimitWatts in body should be greater than or equal to 1`,
			},
		},
		{
			name: "a power limit written in milliwatts is refused",
			test: admissionTestCase{
				object: func() *nvidiacomv1alpha1.DynamoGPUSettings {
					settings := gpuSettingsForAdmission()
					settings.Spec.GPUs[0].PowerLimitWatts = 600000
					return settings
				}(),
				wantSchemaError: `spec.gpus[0].powerLimitWatts: Invalid value: 600000: spec.gpus[0].powerLimitWatts in body should be less than or equal to 10000`,
			},
		},
		{
			name: "a default power limit of 0 W is refused",
			test: admissionTestCase{
				object: func() *nvidiacomv1alpha1.DynamoGPUSettings {
					settings := gpuSettingsForAdmission()
					settings.Spec.Default.PowerLimitWatts = 0
					return settings
				}(),
				wantSchemaError: `spec.default.powerLimitWatts: Invalid value: 0: spec.default.powerLimitWatts in body should be greater than or equal to 1`,
			},
		},
		{
			name: "a default power limit over 10,000 W is refused",
			test: admissionTestCase{
				object: func() *nvidiacomv1alpha1.DynamoGPUSettings {
					settings := gpuSettingsForAdmission()
					settings.Spec.Default.PowerLimitWatts = 10001
					return settings
				}(),
				wantSchemaError: `spec.default.powerLimitWatts: Invalid value: 10001: spec.default.powerLimitWatts in body should be less than or equal to 10000`,
			},
		},
		{
			name: "a fallback timeout under 30 s is refused",
			test: admissionTestCase{
				object: func() *nvidiacomv1alpha1.DynamoGPUSettings {
					settings := gpuSettingsForAdmission()
					settings.Spec.Fallback.AfterSeconds = 10
					return settings
				}(),
				wantSchemaError: `spec.fallback.afterSeconds: Invalid value: 10: spec.fallback.afterSeconds in body should be greater than or equal to 30`,
			},
		},
		{
			name: "a fallback timeout over one day is refused",
			test: admissionTestCase{
				object: func() *nvidiacomv1alpha1.DynamoGPUSettings {
					settings := gpuSettingsForAdmission()
					settings.Spec.Fallback.AfterSeconds = 86401
					return settings
				}(),
				wantSchemaError: `spec.fallback.afterSeconds: Invalid value: 86401: spec.fallback.afterSeconds in body should be less than or equal to 86400`,
			},
		},
		{
			name: "a fallback power limit of 0 W is refused",
			test: admissionTestCase{
				object: func() *nvidiacomv1alpha1.DynamoGPUSettings {
					settings := gpuSettingsForAdmission()
					settings.Spec.Fallback.PowerLimitWatts = 0
					return settings
				}(),
				wantSchemaError: `spec.fallback.powerLimitWatts: Invalid value: 0: spec.fallback.powerLimitWatts in body should be greater than or equal to 1`,
			},
		},
		{
			name: "a fallback power limit over 10,000 W is refused",
			test: admissionTestCase{
				object: func() *nvidiacomv1alpha1.DynamoGPUSettings {
					settings := gpuSettingsForAdmission()
					settings.Spec.Fallback.PowerLimitWatts = 10001
					return settings
				}(),
				wantSchemaError: `spec.fallback.powerLimitWatts: Invalid value: 10001: spec.fallback.powerLimitWatts in body should be less than or equal to 10000`,
			},
		},
		{
			name: "two entries for one Pod are refused",
			test: admissionTestCase{
				object: func() *nvidiacomv1alpha1.DynamoGPUSettings {
					settings := gpuSettingsForAdmission()
					settings.Spec.Pods = append(settings.Spec.Pods, nvidiacomv1alpha1.DynamoGPUSettingsPod{
						PodName: "llama-decode-0", PowerLimitWatts: 600,
					})
					return settings
				}(),
				wantSchemaError: `spec.pods[1]: Duplicate value: map[string]interface {}{"podName":"llama-decode-0"}`,
			},
		},
		{
			name: "two entries for one GPU are refused",
			test: admissionTestCase{
				object: func() *nvidiacomv1alpha1.DynamoGPUSettings {
					settings := gpuSettingsForAdmission()
					settings.Spec.GPUs = append(settings.Spec.GPUs, nvidiacomv1alpha1.DynamoGPUSettingsGPU{
						GPUUUID: gpuSettingsTestGPU, PowerLimitWatts: 550,
					})
					return settings
				}(),
				wantSchemaError: `spec.gpus[1]: Duplicate value: map[string]interface {}{"gpuUUID":"` + gpuSettingsTestGPU + `"}`,
			},
		},
		{
			name: "more Pod entries than the limit are refused",
			test: admissionTestCase{
				object: func() *nvidiacomv1alpha1.DynamoGPUSettings {
					settings := gpuSettingsForAdmission()
					settings.Spec.Pods = make([]nvidiacomv1alpha1.DynamoGPUSettingsPod, 2049)
					for i := range settings.Spec.Pods {
						settings.Spec.Pods[i] = nvidiacomv1alpha1.DynamoGPUSettingsPod{
							PodName: fmt.Sprintf("llama-decode-%d", i), PowerLimitWatts: 650,
						}
					}
					return settings
				}(),
				wantSchemaError: `spec.pods: Too many: 2049: must have at most 2048 items`,
			},
		},
		{
			name: "more GPU entries than the limit are refused",
			test: admissionTestCase{
				object: func() *nvidiacomv1alpha1.DynamoGPUSettings {
					settings := gpuSettingsForAdmission()
					settings.Spec.GPUs = make([]nvidiacomv1alpha1.DynamoGPUSettingsGPU, 4097)
					for i := range settings.Spec.GPUs {
						settings.Spec.GPUs[i] = nvidiacomv1alpha1.DynamoGPUSettingsGPU{
							GPUUUID: fmt.Sprintf("GPU-0b0a5d5a-ec0b-c0f1-d3e4-%012x", i), PowerLimitWatts: 600,
						}
					}
					return settings
				}(),
				wantSchemaError: `spec.gpus: Too many: 4097: must have at most 4096 items`,
			},
		},
		{
			name: "a Pod name in upper case is refused",
			test: admissionTestCase{
				object: func() *nvidiacomv1alpha1.DynamoGPUSettings {
					settings := gpuSettingsForAdmission()
					settings.Spec.Pods[0].PodName = "Llama-Decode-0"
					return settings
				}(),
				wantSchemaError: `spec.pods[0].podName: Invalid value: "Llama-Decode-0": spec.pods[0].podName in body should match '^[a-z0-9]([-a-z0-9]*[a-z0-9])?(\.[a-z0-9]([-a-z0-9]*[a-z0-9])?)*$'`,
			},
		},
		{
			name: "a Pod name longer than 253 characters is refused",
			test: admissionTestCase{
				object: func() *nvidiacomv1alpha1.DynamoGPUSettings {
					settings := gpuSettingsForAdmission()
					settings.Spec.Pods[0].PodName = strings.Repeat("a", 254)
					return settings
				}(),
				wantSchemaError: `spec.pods[0].podName: Too long: may not be longer than 253`,
			},
		},
		{
			name: "an empty Pod name is refused",
			test: admissionTestCase{
				object: func() *nvidiacomv1alpha1.DynamoGPUSettings {
					settings := gpuSettingsForAdmission()
					settings.Spec.Pods[0].PodName = ""
					return settings
				}(),
				wantSchemaError: `spec.pods[0].podName: Invalid value: "": spec.pods[0].podName in body should be at least 1 chars long`,
			},
		},
		{
			name: "a GPU UUID in upper case is refused",
			test: admissionTestCase{
				object: func() *nvidiacomv1alpha1.DynamoGPUSettings {
					settings := gpuSettingsForAdmission()
					settings.Spec.GPUs[0].GPUUUID = "GPU-0B0A5D5A-EC0B-C0F1-D3E4-1234567890AB"
					return settings
				}(),
				wantSchemaError: `spec.gpus[0].gpuUUID: Invalid value: "GPU-0B0A5D5A-EC0B-C0F1-D3E4-1234567890AB": spec.gpus[0].gpuUUID in body should match '^GPU-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$'`,
			},
		},
		{
			name: "a GPU UUID longer than 40 characters is refused",
			test: admissionTestCase{
				object: func() *nvidiacomv1alpha1.DynamoGPUSettings {
					settings := gpuSettingsForAdmission()
					settings.Spec.GPUs[0].GPUUUID = gpuSettingsTestGPU + "0"
					return settings
				}(),
				wantSchemaError: `spec.gpus[0].gpuUUID: Too long: may not be longer than 40`,
			},
		},
		{
			name: "an empty podSelector is refused",
			test: admissionTestCase{
				object: func() *nvidiacomv1alpha1.DynamoGPUSettings {
					settings := gpuSettingsForAdmission()
					settings.Spec.PodSelector = metav1.LabelSelector{}
					return settings
				}(),
				wantCELError: `spec.podSelector: Invalid value: podSelector must select by at least one label`,
			},
		},
		{
			name: "a podSelector with only an expression is accepted",
			test: admissionTestCase{object: func() *nvidiacomv1alpha1.DynamoGPUSettings {
				settings := gpuSettingsForAdmission()
				settings.Spec.PodSelector = metav1.LabelSelector{MatchExpressions: []metav1.LabelSelectorRequirement{{
					Key: "nvidia.com/dynamo-graph-deployment-name", Operator: metav1.LabelSelectorOpIn, Values: []string{"llama"},
				}}}
				return settings
			}()},
		},
		{
			name: "a podSelector Exists expression without values is accepted",
			test: admissionTestCase{object: func() *nvidiacomv1alpha1.DynamoGPUSettings {
				settings := gpuSettingsForAdmission()
				settings.Spec.PodSelector = metav1.LabelSelector{MatchExpressions: []metav1.LabelSelectorRequirement{{
					Key: "nvidia.com/dynamo-graph-deployment-name", Operator: metav1.LabelSelectorOpExists,
				}}}
				return settings
			}()},
		},
		{
			name: "a podSelector expression with an unknown operator is refused",
			test: admissionTestCase{
				object: func() *nvidiacomv1alpha1.DynamoGPUSettings {
					settings := gpuSettingsForAdmission()
					settings.Spec.PodSelector = metav1.LabelSelector{MatchExpressions: []metav1.LabelSelectorRequirement{{
						Key: "nvidia.com/dynamo-graph-deployment-name", Operator: "Bogus", Values: []string{"llama"},
					}}}
					return settings
				}(),
				wantCELError: `spec.podSelector: Invalid value: ` + gpuSettingsSelectorExpressionError,
			},
		},
		{
			name: "a podSelector In expression without values is refused",
			test: admissionTestCase{
				object: func() *nvidiacomv1alpha1.DynamoGPUSettings {
					settings := gpuSettingsForAdmission()
					settings.Spec.PodSelector = metav1.LabelSelector{MatchExpressions: []metav1.LabelSelectorRequirement{{
						Key: "nvidia.com/dynamo-graph-deployment-name", Operator: metav1.LabelSelectorOpIn,
					}}}
					return settings
				}(),
				wantCELError: `spec.podSelector: Invalid value: ` + gpuSettingsSelectorExpressionError,
			},
		},
		{
			name: "a podSelector Exists expression with values is refused",
			test: admissionTestCase{
				object: func() *nvidiacomv1alpha1.DynamoGPUSettings {
					settings := gpuSettingsForAdmission()
					settings.Spec.PodSelector = metav1.LabelSelector{MatchExpressions: []metav1.LabelSelectorRequirement{{
						Key: "nvidia.com/dynamo-graph-deployment-name", Operator: metav1.LabelSelectorOpExists, Values: []string{"llama"},
					}}}
					return settings
				}(),
				wantCELError: `spec.podSelector: Invalid value: ` + gpuSettingsSelectorExpressionError,
			},
		},
		{
			name: "a controller name with a slash is refused",
			test: admissionTestCase{
				object: func() *nvidiacomv1alpha1.DynamoGPUSettings {
					settings := gpuSettingsForAdmission()
					settings.Spec.Controller = "example.com/power"
					return settings
				}(),
				wantSchemaError: `spec.controller: Invalid value: "example.com/power": spec.controller in body should match '^[a-z0-9]([-a-z0-9.]*[a-z0-9])?$'`,
			},
		},
		{
			name: "a controller name longer than 63 characters is refused",
			test: admissionTestCase{
				object: func() *nvidiacomv1alpha1.DynamoGPUSettings {
					settings := gpuSettingsForAdmission()
					settings.Spec.Controller = strings.Repeat("a", 64)
					return settings
				}(),
				wantSchemaError: `spec.controller: Too long: may not be longer than 63`,
			},
		},
		{
			name: "an empty controller name is refused",
			test: admissionTestCase{
				object: func() *nvidiacomv1alpha1.DynamoGPUSettings {
					settings := gpuSettingsForAdmission()
					settings.Spec.Controller = ""
					return settings
				}(),
				wantSchemaError: `spec.controller: Invalid value: "": spec.controller in body should be at least 1 chars long`,
			},
		},
		{
			name: "a decisionNumber of 0 is refused",
			test: admissionTestCase{
				object: func() *nvidiacomv1alpha1.DynamoGPUSettings {
					settings := gpuSettingsForAdmission()
					settings.Spec.DecisionNumber = 0
					return settings
				}(),
				wantSchemaError: `spec.decisionNumber: Invalid value: 0: spec.decisionNumber in body should be greater than or equal to 1`,
			},
		},
		{
			name: "a higher decisionNumber is accepted",
			test: admissionTestCase{
				oldObject: gpuSettingsForAdmission(),
				object: func() *nvidiacomv1alpha1.DynamoGPUSettings {
					settings := gpuSettingsForAdmission()
					settings.Spec.DecisionNumber = 6
					settings.Spec.Pods[0].PowerLimitWatts = 620
					return settings
				}(),
			},
		},
		{
			name: "an unchanged decisionNumber is accepted on a label edit",
			test: admissionTestCase{
				oldObject: gpuSettingsForAdmission(),
				object: func() *nvidiacomv1alpha1.DynamoGPUSettings {
					settings := gpuSettingsForAdmission()
					settings.Labels = map[string]string{"team": "a"}
					return settings
				}(),
			},
		},
		{
			name: "a lower decisionNumber within the same term is refused",
			test: admissionTestCase{
				oldObject: gpuSettingsForAdmission(),
				object: func() *nvidiacomv1alpha1.DynamoGPUSettings {
					settings := gpuSettingsForAdmission()
					settings.Spec.DecisionNumber = 4
					return settings
				}(),
				wantCELError: `spec: Invalid value: powerControllerTerm must not decrease, and decisionNumber must not decrease within the same term`,
			},
		},
		{
			name: "a lower powerControllerTerm is refused even with a higher decisionNumber",
			test: admissionTestCase{
				oldObject: func() *nvidiacomv1alpha1.DynamoGPUSettings {
					settings := gpuSettingsForAdmission()
					settings.Spec.PowerControllerTerm = 3
					return settings
				}(),
				object: func() *nvidiacomv1alpha1.DynamoGPUSettings {
					settings := gpuSettingsForAdmission()
					settings.Spec.PowerControllerTerm = 2
					settings.Spec.DecisionNumber = 9
					return settings
				}(),
				wantCELError: `spec: Invalid value: powerControllerTerm must not decrease, and decisionNumber must not decrease within the same term`,
			},
		},
		{
			name: "a higher powerControllerTerm may start decisionNumber again at 1",
			test: admissionTestCase{
				oldObject: func() *nvidiacomv1alpha1.DynamoGPUSettings {
					settings := gpuSettingsForAdmission()
					settings.Spec.PowerControllerTerm = 3
					return settings
				}(),
				object: func() *nvidiacomv1alpha1.DynamoGPUSettings {
					settings := gpuSettingsForAdmission()
					settings.Spec.PowerControllerTerm = 4
					settings.Spec.DecisionNumber = 1
					return settings
				}(),
			},
		},
		{
			name: "a negative powerControllerTerm is refused",
			test: admissionTestCase{
				object: func() *nvidiacomv1alpha1.DynamoGPUSettings {
					settings := gpuSettingsForAdmission()
					settings.Spec.PowerControllerTerm = -1
					return settings
				}(),
				wantSchemaError: `spec.powerControllerTerm: Invalid value: -1: spec.powerControllerTerm in body should be greater than or equal to 0`,
			},
		},
		{
			name: "a changed controller is refused",
			test: admissionTestCase{
				oldObject: gpuSettingsForAdmission(),
				object: func() *nvidiacomv1alpha1.DynamoGPUSettings {
					settings := gpuSettingsForAdmission()
					settings.Spec.Controller = "other.example.com"
					settings.Spec.DecisionNumber = 6
					return settings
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

func TestDynamoGPUSettingsTermDefaultsToZero(t *testing.T) {
	t.Log("Create settings that leave powerControllerTerm out")
	result := runAdmissionTest(t, admissionTestCase{object: gpuSettingsForAdmission()})

	t.Log("Check that the API server stored the default term")
	term, found, err := unstructured.NestedInt64(result.Object, "spec", "powerControllerTerm")
	if err != nil || !found || term != 0 {
		t.Fatalf("spec.powerControllerTerm = %d, found=%v, err=%v; want the default 0", term, found, err)
	}
}

// TestDynamoGPUSettingsSampleAppliesCleanly reads every document of the published sample
// strictly, so a field the Go types do not know fails, and creates each one through the API server.
func TestDynamoGPUSettingsSampleAppliesCleanly(t *testing.T) {
	t.Log("Read the sample's documents")
	content, err := os.ReadFile(filepath.Join("..", "..", "..", "samples", "dynamo-gpu-settings.yaml"))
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
		case "DynamoGPUSettings":
			object = &nvidiacomv1alpha1.DynamoGPUSettings{}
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

	t.Log("Check that the sample still carries the settings and the RBAC that lets a controller write them")
	if want := []string{"Role", "RoleBinding", "DynamoGPUSettings"}; !slices.Equal(kinds, want) {
		t.Fatalf("sample kinds = %v, want %v", kinds, want)
	}
}

// gpuSettingsForAdmission returns settings that the schema accepts.
func gpuSettingsForAdmission() *nvidiacomv1alpha1.DynamoGPUSettings {
	return &nvidiacomv1alpha1.DynamoGPUSettings{
		Name: "llama-decode", Namespace: "default",
		Spec: nvidiacomv1alpha1.DynamoGPUSettingsSpec{
			Controller: "power.example.com",
			PodSelector: metav1.LabelSelector{MatchLabels: map[string]string{
				"nvidia.com/dynamo-graph-deployment-name": "llama",
				"nvidia.com/dynamo-component-type":        "decode",
			}},
			DecisionNumber: 5,
			Default:        nvidiacomv1alpha1.DynamoGPUSettingValues{PowerLimitWatts: 700},
			Pods:           []nvidiacomv1alpha1.DynamoGPUSettingsPod{{PodName: "llama-decode-0", PowerLimitWatts: 650}},
			GPUs:           []nvidiacomv1alpha1.DynamoGPUSettingsGPU{{GPUUUID: gpuSettingsTestGPU, PowerLimitWatts: 600}},
			Fallback:       nvidiacomv1alpha1.DynamoGPUSettingsFallback{AfterSeconds: 120, PowerLimitWatts: 1000},
		},
	}
}
