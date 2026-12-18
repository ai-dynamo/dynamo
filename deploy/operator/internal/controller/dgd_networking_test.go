// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package controller

import (
	"os"
	"testing"

	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/controller/networking"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo"
	"github.com/stretchr/testify/require"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/meta"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"
	"sigs.k8s.io/yaml"
)

const portableNetworkingSample = "../../../../recipes/qwen3-0.6b/vllm/disagg/dgd-high-speed.yaml"

func TestNetworkingEnrollment(t *testing.T) {
	for _, tc := range []struct {
		name, class, prior, want    string
		auto, legacy, fabric, alias bool
		multiConnector, manualClaim bool
	}{
		{name: "installation disabled", fabric: true},
		{name: "automatic enrollment leaves MultiConnector untouched", auto: true, fabric: true, multiConnector: true},
		{name: "claim-only GPUs keep a manual joint allocation", auto: true, fabric: true, manualClaim: true},
		{name: "opt out of prior enrollment with a manual joint allocation", auto: true, prior: "AutoResolved", class: "disabled", manualClaim: true},
		{name: "required high speed rejects MultiConnector", class: "high-speed", fabric: true, multiConnector: true, want: "NetworkingUnresolved"},
		{name: "explicit opt out", auto: true, class: "disabled", fabric: true},
		{name: "explicit opt out expands only the sample alias", auto: true, class: "disabled", fabric: true, alias: true},
		{name: "upgrade leaves existing workers alone", auto: true, legacy: true, fabric: true},
		{name: "removed explicit requirement", legacy: true, fabric: true, prior: "Resolved"},
		{name: "automatic without a fabric", auto: true, want: "AutoNoFabric"},
		{name: "required without a fabric", class: "high-speed", want: "NetworkingUnresolved"},
		{name: "auto retains a previous assignment on capability loss", auto: true, legacy: true, prior: "AutoResolved", want: "AutoNetworkingUnresolved"},
		{name: "explicit requirement independent of automatic enrollment", class: "high-speed", fabric: true, want: "Resolved"},
		{name: "automatic first deployment", auto: true, fabric: true, want: "AutoResolved"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Log("Load the portable graph with literal worker images unless alias behavior is under test")
			data, err := os.ReadFile(portableNetworkingSample)
			require.NoError(t, err)
			dgd := &v1beta1.DynamoGraphDeployment{}
			require.NoError(t, yaml.UnmarshalStrict(data, dgd))
			if !tc.alias {
				for i := range dgd.Spec.Components {
					dynamo.GetMainContainer(&dgd.Spec.Components[i]).Image = "registry.example.com/custom:v1.8.0"
				}
			}
			if tc.multiConnector {
				main := dynamo.GetMainContainer(&dgd.Spec.Components[1])
				main.Args = append(main.Args, "--kv-transfer-config", `{"kv_connector":"MultiConnector","kv_role":"kv_both"}`)
			}
			if tc.manualClaim {
				for i := 1; i < len(dgd.Spec.Components); i++ {
					c := &dgd.Spec.Components[i]
					c.PodTemplate.Spec.ResourceClaims = []corev1.PodResourceClaim{{Name: "paired", ResourceClaimTemplateName: new("manual-pairs")}}
					dynamo.GetMainContainer(c).Resources = corev1.ResourceRequirements{Claims: []corev1.ResourceClaim{{Name: "paired"}}}
				}
			}
			if tc.legacy {
				dgd.Annotations = map[string]string{consts.AnnotationCurrentWorkerHashV2: "previous"}
			}
			if tc.class != "" {
				dgd.Spec.Experimental = &v1beta1.DynamoGraphDeploymentExperimentalSpec{Networking: &v1beta1.NetworkingSpec{ClassName: tc.class}}
			}
			if tc.prior != "" {
				dgd.Status.Conditions = []metav1.Condition{{Type: networkingResolved, Status: metav1.ConditionTrue, Reason: tc.prior}}
			}
			original := dgd.DeepCopy()

			t.Log("Resolve against an eligible GPU node and replay the initial enrollment if present")
			node := &corev1.Node{ObjectMeta: metav1.ObjectMeta{Name: "gpu-node", Labels: map[string]string{"eks.amazonaws.com/nodegroup": "test"}}}
			node.Status.Allocatable = corev1.ResourceList{"nvidia.com/gpu": resource.MustParse("8")}
			if tc.fabric {
				node.Status.Allocatable["vpc.amazonaws.com/efa"] = resource.MustParse("32")
			}
			client := fake.NewClientBuilder().WithObjects(node).Build()
			net := networking.Reconciler{Reader: client, Writer: client, Auto: tc.auto}
			rollout := newDGDWorkerRolloutReconciler(client, nil)
			result := newWorkloadProgramResult(dgd)
			rendered := result.resolveNetworking(t.Context(), dgd, net, rollout)
			if meta.IsStatusConditionPresentAndEqual(result.Status.Conditions, networkingResolved, metav1.ConditionUnknown) {
				require.Nil(t, rendered)
				require.Positive(t, result.RequeueAfter)
				result.RequeueAfter = 0
				rendered = result.resolveNetworking(t.Context(), dgd, net, rollout)
			}
			require.Equal(t, original, dgd)
			resolved := meta.FindStatusCondition(result.Status.Conditions, networkingResolved)
			if tc.want == "" {
				require.Nil(t, resolved)
			} else {
				require.NotNil(t, resolved)
				require.Equal(t, tc.want, resolved.Reason)
			}
			if tc.want == "NetworkingUnresolved" || tc.want == "AutoNetworkingUnresolved" {
				require.Nil(t, rendered)
				require.Positive(t, result.RequeueAfter)
				if tc.multiConnector {
					require.Contains(t, resolved.Message, "must use NixlConnector")
				} else {
					require.Contains(t, resolved.Message, "no supported high-speed")
				}
			} else if tc.alias {
				main := dynamo.GetMainContainer(&rendered.Spec.Components[1])
				require.Equal(t, "nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.8.0", main.Image)
				require.Contains(t, main.Args, "--kv-transfer-config")
				require.Empty(t, main.Env)
			} else if tc.want == "Resolved" || tc.want == "AutoResolved" {
				main := dynamo.GetMainContainer(&rendered.Spec.Components[1])
				require.Equal(t, "registry.example.com/custom:v1.8.0", main.Image)
				require.EqualValues(t, 16, main.Resources.Limits.Name("vpc.amazonaws.com/efa", "").Value())
			} else {
				require.Equal(t, original, rendered)
			}
		})
	}
}
