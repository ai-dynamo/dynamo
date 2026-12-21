// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package networking

import (
	"testing"

	config "github.com/ai-dynamo/dynamo/deploy/operator/api/config/v1alpha1"
	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo"
	"github.com/stretchr/testify/require"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	"k8s.io/apimachinery/pkg/runtime"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"
)

func TestResolveInfiniBandSelection(t *testing.T) {
	const gpuProduct = "NVIDIA-H200"
	for _, tc := range []struct {
		name        string
		provider    string
		arch        string
		advertised  []corev1.ResourceName
		admin       bool
		explicit    corev1.ResourceName
		decodeOnly  bool
		extraHost   string
		invalid     bool
		conflicting bool
		zeroShared  bool
		sharedSlots int32
		want        corev1.ResourceName
		count       int64
		wantError   string
	}{
		{name: "shared wins without a provider hint", arch: "amd64", advertised: []corev1.ResourceName{sharedIB, ib}, want: sharedIB, count: 31},
		{name: "shared wins with a provider hint", provider: "azure", arch: "amd64", advertised: []corev1.ResourceName{sharedIB, ib}, want: sharedIB, count: 31},
		{name: "shared only", arch: "amd64", advertised: []corev1.ResourceName{sharedIB}, want: sharedIB, count: 31},
		{name: "dedicated only", provider: "azure", arch: "amd64", advertised: []corev1.ResourceName{ib}, want: ib, count: 4},
		{name: "dedicated only without a provider hint", arch: "amd64", advertised: []corev1.ResourceName{ib}, want: ib, count: 4},
		{name: "zero shared capacity leaves dedicated IB", arch: "amd64", advertised: []corev1.ResourceName{sharedIB, ib}, zeroShared: true, want: ib, count: 4},
		{name: "EFA with shared IB is ambiguous", provider: "azure", arch: "amd64", advertised: []corev1.ResourceName{efa, sharedIB}, wantError: "candidate fabrics"},
		{name: "EFA with dedicated IB is ambiguous", provider: "azure", arch: "amd64", advertised: []corev1.ResourceName{efa, ib}, wantError: "candidate fabrics"},
		{name: "admin selects dedicated IB", arch: "amd64", advertised: []corev1.ResourceName{sharedIB, ib}, admin: true, want: ib, count: 3},
		{name: "both workers explicitly select dedicated IB", provider: "azure", arch: "amd64", advertised: []corev1.ResourceName{sharedIB, ib}, explicit: ib, want: ib, count: 2},
		{name: "explicit dedicated IB excludes a shared-only host", arch: "amd64", advertised: []corev1.ResourceName{sharedIB, ib}, explicit: ib, extraHost: "other-fabric", want: ib, count: 2},
		{name: "explicit shared IB excludes a dedicated-only host", arch: "amd64", advertised: []corev1.ResourceName{sharedIB, ib}, explicit: sharedIB, extraHost: "other-fabric", want: sharedIB, count: 2},
		{name: "decode selects dedicated IB for both peers", arch: "amd64", advertised: []corev1.ResourceName{sharedIB, ib}, explicit: ib, decodeOnly: true, extraHost: "other-fabric", want: ib, count: 4},
		{name: "hosts with insufficient slots cannot cause ambiguity", arch: "amd64", advertised: []corev1.ResourceName{ib}, explicit: ib, extraHost: "insufficient", want: ib, count: 2},
		{name: "two compatible dedicated IB pools remain ambiguous", arch: "amd64", advertised: []corev1.ResourceName{ib}, explicit: ib, extraHost: "other-pool", wantError: "multiple matching GPU pools"},
		{name: "missing explicit dedicated IB does not fall back to shared", arch: "amd64", advertised: []corev1.ResourceName{sharedIB}, explicit: ib, wantError: "at least 2 rdma/ib"},
		{name: "zero explicit dedicated IB is invalid", arch: "amd64", advertised: []corev1.ResourceName{ib}, explicit: ib, invalid: true, wantError: "invalid or conflicting requests and limits"},
		{name: "worker roles cannot explicitly select different IB resources", arch: "amd64", advertised: []corev1.ResourceName{sharedIB, ib}, explicit: ib, conflicting: true, wantError: "conflicting InfiniBand resources"},
		{name: "workers override the proportional shared slot count", arch: "amd64", advertised: []corev1.ResourceName{sharedIB, ib}, sharedSlots: 2, want: sharedIB, count: 2},
		{name: "shared image alias requires known architecture", advertised: []corev1.ResourceName{sharedIB, ib}, wantError: "workerImage"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Log("Load the portable recipe and apply explicit user allocation only when requested")
			graph := readResolverSample(t)
			if tc.explicit != "" {
				quantity := resource.MustParse("2")
				if tc.invalid {
					quantity = resource.MustParse("0")
				}
				if !tc.decodeOnly {
					prefill := dynamo.GetMainContainer(&graph.Spec.Components[1])
					prefill.Resources.Limits[tc.explicit] = quantity
				}
				decode := dynamo.GetMainContainer(&graph.Spec.Components[2])
				decodeResource := tc.explicit
				if tc.conflicting {
					decodeResource = sharedIB
				}
				decode.Resources.Requests = corev1.ResourceList{decodeResource: quantity}
			}
			if tc.sharedSlots > 0 {
				graph.Spec.Experimental = &v1beta1.DynamoGraphDeploymentExperimentalSpec{
					Networking: &v1beta1.NetworkingSpec{ClassName: "high-speed"},
				}
				for i := 1; i < len(graph.Spec.Components); i++ {
					graph.Spec.Components[i].Experimental = &v1beta1.ExperimentalSpec{
						Networking: &v1beta1.ComponentNetworkingSpec{DevicesPerPod: tc.sharedSlots},
					}
				}
			}
			authored := graph.DeepCopy()

			t.Log("Publish the pool and any additional candidate host")
			node := &corev1.Node{
				Name: "worker-a", Labels: map[string]string{product: gpuProduct},
				Status: corev1.NodeStatus{Allocatable: corev1.ResourceList{gpu: resource.MustParse("8")}},
			}
			if tc.arch != "" {
				node.Labels[corev1.LabelArchStable] = tc.arch
			}
			if tc.provider != "" {
				node.Spec.ProviderID = tc.provider + ":///worker-a"
			}
			for _, name := range tc.advertised {
				count := "8"
				if name == sharedIB {
					count = "63"
					if tc.zeroShared {
						count = "0"
					}
				}
				node.Status.Allocatable[name] = resource.MustParse(count)
			}
			second := node.DeepCopy()
			second.Name = "worker-b"
			if tc.provider != "" {
				second.Spec.ProviderID = tc.provider + ":///worker-b"
			}
			scheme := runtime.NewScheme()
			require.NoError(t, corev1.AddToScheme(scheme))
			builder := fake.NewClientBuilder().WithScheme(scheme).WithObjects(node, second)
			if tc.extraHost != "" {
				other := node.DeepCopy()
				other.Name = "worker-c"
				switch tc.extraHost {
				case "other-fabric":
					delete(other.Status.Allocatable, tc.explicit)
				case "insufficient":
					other.Status.Allocatable[tc.explicit] = resource.MustParse("1")
				case "other-pool":
					other.Labels["karpenter.sh/nodepool"] = "other-pool"
				}
				builder.WithObjects(other)
			}
			c := builder.Build()
			r := Reconciler{Reader: c, Writer: c, Auto: true}
			if tc.admin {
				r.Profiles = []config.NetworkProfile{{
					Name: "admin-dedicated", ClassName: "high-speed", NodeSelector: map[string]string{product: gpuProduct},
					Transport: "ucx-ib", ResourceName: ib, DevicesPerPod: 3,
				}}
			}

			t.Log("Resolve both workers on the selected fabric without changing the authored graph or frontend")
			rendered, summary, err := r.Reconcile(t.Context(), graph)
			require.Equal(t, authored, graph)
			if tc.wantError != "" {
				require.ErrorContains(t, err, tc.wantError)
				require.Nil(t, rendered)
				return
			}
			require.NoError(t, err)
			require.Contains(t, summary, "KV=ucx-ib")
			require.Equal(t, authored.Spec.Components[0], rendered.Spec.Components[0])
			for i := 1; i < len(rendered.Spec.Components); i++ {
				main := dynamo.GetMainContainer(&rendered.Spec.Components[i])
				wantCount := tc.count
				if tc.decodeOnly && rendered.Spec.Components[i].ComponentType == v1beta1.ComponentTypeDecode {
					wantCount = 2
				}
				require.NotEmpty(t, main.Image)
				require.NotEqual(t, runtimeAlias, main.Image)
				for _, resources := range []corev1.ResourceList{main.Resources.Requests, main.Resources.Limits} {
					require.Equal(t, wantCount, resources.Name(tc.want, "").Value())
					for _, alternative := range []corev1.ResourceName{sharedIB, ib, efa} {
						if alternative != tc.want {
							require.NotContains(t, resources, alternative)
						}
					}
				}
			}
		})
	}
}
