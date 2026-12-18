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
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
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
		explicit    bool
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
		{name: "both workers explicitly select dedicated IB", provider: "azure", arch: "amd64", advertised: []corev1.ResourceName{sharedIB, ib}, explicit: true, want: ib, count: 2},
		{name: "workers override the proportional shared slot count", arch: "amd64", advertised: []corev1.ResourceName{sharedIB, ib}, sharedSlots: 2, want: sharedIB, count: 2},
		{name: "shared image alias requires known architecture", advertised: []corev1.ResourceName{sharedIB, ib}, wantError: "workerImage"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Log("Load the portable recipe and apply explicit user allocation only when requested")
			graph := readResolverSample(t)
			if tc.explicit {
				for i := 1; i < len(graph.Spec.Components); i++ {
					dynamo.GetMainContainer(&graph.Spec.Components[i]).Resources.Limits[ib] = resource.MustParse("2")
				}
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

			t.Log("Publish two hosts that each expose the scenario's resources")
			node := &corev1.Node{
				ObjectMeta: metav1.ObjectMeta{Name: "worker-a", Labels: map[string]string{product: gpuProduct}},
				Status:     corev1.NodeStatus{Allocatable: corev1.ResourceList{gpu: resource.MustParse("8")}},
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
			c := fake.NewClientBuilder().WithScheme(scheme).WithObjects(node, second).Build()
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
				require.NotEmpty(t, main.Image)
				require.NotEqual(t, runtimeAlias, main.Image)
				for _, resources := range []corev1.ResourceList{main.Resources.Requests, main.Resources.Limits} {
					require.Equal(t, tc.count, resources.Name(tc.want, "").Value())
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
