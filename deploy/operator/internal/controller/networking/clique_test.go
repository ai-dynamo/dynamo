// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package networking

import (
	"fmt"
	"testing"

	config "github.com/ai-dynamo/dynamo/deploy/operator/api/config/v1alpha1"
	"github.com/stretchr/testify/require"
	corev1 "k8s.io/api/core/v1"
	resourcev1 "k8s.io/api/resource/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/runtime"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"
)

func TestPreferNVLink(t *testing.T) {
	tests := []struct {
		name, want, pool, driver, pinned, placement     string
		noDRA, explicit, global, optOut, scale, mounted bool
		wantError                                       bool
	}{
		{name: "AWS chooses the same clique regardless of discovery order", want: "a"},
		{name: "GKE requests an automatic domain", pool: "gke-roce", want: "a"},
		{name: "four claims require four hosts even with spare GPUs", scale: true},
		{name: "retain existing choice even when another clique sorts first", pinned: "b", want: "b"},
		{name: "respect required affinity", placement: "affinity", want: "b"},
		{name: "respect node names", placement: "hostname", want: "b"},
		{name: "respect unschedulable and untolerated hosts", placement: "unavailable", want: "b"},
		{name: "leave split clique placement on RoCE", placement: "split"},
		{name: "do not select a different clique on update", pinned: "a", placement: "affinity", wantError: true},
		{name: "preserve explicit network profiles", explicit: true},
		{name: "preserve external peers", global: true},
		{name: "preserve an authored ComputeDomain channel", mounted: true},
		{name: "preserve explicit MNNVL opt-out", optOut: true},
		{name: "require DRA", noDRA: true},
		{name: "require a ComputeDomain class", driver: "absent"},
		{name: "reject another driver using this class name", driver: "other.example.com"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Log("Set up two cliques with two eight-GPU hosts each")
			nodes := []corev1.Node{}
			for _, clique := range []string{"b", "a"} {
				for _, host := range []string{"2", "1"} {
					name := clique + host
					nodes = append(nodes, corev1.Node{
						ObjectMeta: metav1.ObjectMeta{Name: name, Labels: map[string]string{
							testPoolLabel: "roce", gpuCliqueLabel: clique, corev1.LabelHostname: name,
						}},
						Status: corev1.NodeStatus{Allocatable: corev1.ResourceList{gpu: resource.MustParse("8")}},
					})
				}
			}
			scheme := runtime.NewScheme()
			require.NoError(t, resourcev1.AddToScheme(scheme))
			b := fake.NewClientBuilder().WithScheme(scheme)
			if tc.driver != "absent" {
				driver := tc.driver
				if driver == "" {
					driver = computeDomainDriver
				}
				expression := fmt.Sprintf("device.driver == %q", driver)
				b.WithObjects(&resourcev1.DeviceClass{
					ObjectMeta: metav1.ObjectMeta{Name: computeDomainClass},
					Spec: resourcev1.DeviceClassSpec{Selectors: []resourcev1.DeviceSelector{{CEL: &resourcev1.CELDeviceSelector{
						Expression: expression,
					}}}},
				})
			}
			p := pool{profile: config.NetworkProfile{Name: "aws-roce", Transport: transportRoCE,
				NodeSelector: map[string]string{testPoolLabel: "roce"},
			}}
			if tc.pool != "" {
				p.profile.Name = tc.pool
			}

			t.Log("Apply the authored worker settings and inventory for this case")
			graph := readResolverSample(t)
			prefill, decode := &graph.Spec.Components[1], &graph.Spec.Components[2]
			if tc.scale {
				// A spare GPU does not provide a second default channel on a host.
				decode.Replicas = new(int32(3))
				prefill.PodTemplate.Spec.Affinity = nil
				decode.PodTemplate.Spec.Affinity = nil
			}
			switch tc.placement {
			case "affinity":
				decode.PodTemplate.Spec.Affinity.NodeAffinity = &corev1.NodeAffinity{
					RequiredDuringSchedulingIgnoredDuringExecution: &corev1.NodeSelector{NodeSelectorTerms: []corev1.NodeSelectorTerm{
						{MatchExpressions: []corev1.NodeSelectorRequirement{
							{Key: gpuCliqueLabel, Operator: corev1.NodeSelectorOpIn, Values: []string{"b"}},
						}},
					}},
				}
			case "hostname":
				decode.PodTemplate.Spec.NodeName = "b2"
			case "unavailable":
				nodes[2].Spec.Unschedulable = true
				nodes[3].Spec.Taints = []corev1.Taint{{Key: "restricted", Effect: corev1.TaintEffectNoSchedule}}
			case "split":
				prefill.PodTemplate.Spec.NodeSelector = map[string]string{gpuCliqueLabel: "a"}
				decode.PodTemplate.Spec.NodeSelector = map[string]string{gpuCliqueLabel: "b"}
			}
			decode.GlobalDynamoNamespace = tc.global
			if tc.mounted {
				alias, channel := "workload-channel", "existing-domain-channel"
				main := &decode.PodTemplate.Spec.Containers[0]
				main.Resources.Claims = []corev1.ResourceClaim{{Name: alias}}
				decode.PodTemplate.Spec.ResourceClaims = []corev1.PodResourceClaim{{
					Name: alias, ResourceClaimTemplateName: new(channel),
				}}
				b.WithObjects(&resourcev1.ResourceClaimTemplate{
					ObjectMeta: metav1.ObjectMeta{Name: channel, Namespace: graph.Namespace},
					Spec: resourcev1.ResourceClaimTemplateSpec{Spec: resourcev1.ResourceClaimSpec{
						Devices: resourcev1.DeviceClaim{
							Requests: []resourcev1.DeviceRequest{{
								Name: "channel", Exactly: &resourcev1.ExactDeviceRequest{DeviceClassName: computeDomainClass},
							}},
							Config: []resourcev1.DeviceClaimConfiguration{{
								DeviceConfiguration: resourcev1.DeviceConfiguration{
									Opaque: &resourcev1.OpaqueDeviceConfiguration{
										Driver: computeDomainDriver,
										Parameters: runtime.RawExtension{Raw: []byte(
											`{"apiVersion":"resource.nvidia.com/v1beta1","kind":"ComputeDomainChannelConfig","domainID":"existing"}`,
										)},
									},
								},
							}},
						},
					}},
				})
			}
			if tc.optOut {
				graph.Spec.Env = []corev1.EnvVar{{Name: mnnvlEnv, Value: "n"}}
			}
			inv := inventory{reader: b.Build(), nodes: nodes, dra: !tc.noDRA, preferredClique: tc.pinned}
			if tc.explicit {
				inv.profiles = []config.NetworkProfile{p.profile}
			}

			t.Log("Select placement without changing authored configuration")
			before := graph.DeepCopy()
			got, err := inv.preferNVLink(t.Context(), graph, p)
			require.Equal(t, before, graph)
			require.NotContains(t, p.profile.NodeSelector, gpuCliqueLabel)
			if tc.wantError {
				require.ErrorContains(t, err, "cannot keep automatic NVLink placement")
				return
			}
			require.NoError(t, err)
			require.Equal(t, tc.want, got.profile.NodeSelector[gpuCliqueLabel])
			require.Equal(t, tc.want != "", got.profile.CreateComputeDomain)
		})
	}
}

func TestCliqueFitsMultinodeWorker(t *testing.T) {
	t.Log("Fit a three-host worker and reject reuse of the same channels for another replica")
	worker := cliqueWorker{replicas: 1, hostsPerReplica: 3, hosts: map[string][]string{"a": {"a1", "a2", "a3"}}}
	require.True(t, cliqueFitsWorkers("a", []cliqueWorker{worker}, false))
	worker.replicas = 2
	require.False(t, cliqueFitsWorkers("a", []cliqueWorker{worker}, false))
}

func TestOverlappingHostChoices(t *testing.T) {
	t.Log("Reassign a common host to satisfy both pairs of placement constraints")
	workers := []cliqueWorker{
		{replicas: 2, hostsPerReplica: 1, hosts: map[string][]string{"a": {"1", "2", "3"}}},
		{replicas: 2, hostsPerReplica: 1, hosts: map[string][]string{"a": {"1", "2", "4"}}},
	}
	require.True(t, cliqueFitsWorkers("a", workers, false))
}

func TestAutomaticGKEComputeDomainAcrossEquivalentPools(t *testing.T) {
	t.Log("Advertise equivalent GB200 pools with distinct cliques and normal scheduling taints")
	graph := readResolverSample(t)
	authored := graph.DeepCopy()
	scheme := runtime.NewScheme()
	require.NoError(t, corev1.AddToScheme(scheme))
	require.NoError(t, resourcev1.AddToScheme(scheme))
	b := fake.NewClientBuilder().WithScheme(scheme)
	const poolLabel = "cloud.google.com/gke-nodepool"
	for i, clique := range []string{"a", "a", "b", "b"} {
		name := fmt.Sprintf("gb200-%d", i)
		node := &corev1.Node{
			ObjectMeta: metav1.ObjectMeta{Name: name, Labels: map[string]string{
				poolLabel: "pool-" + clique, gpuCliqueLabel: clique, corev1.LabelHostname: name,
				"cloud.google.com/gke-accelerator": "nvidia-gb200", corev1.LabelArchStable: "arm64",
			}},
			Spec: corev1.NodeSpec{ProviderID: "gce://test/" + name, Taints: []corev1.Taint{
				{Key: gpu, Value: "present", Effect: corev1.TaintEffectNoSchedule},
				{Key: corev1.LabelArchStable, Value: "arm64", Effect: corev1.TaintEffectNoSchedule},
			}},
			Status: corev1.NodeStatus{Allocatable: corev1.ResourceList{gpu: resource.MustParse("4")}},
		}
		for j := range 4 {
			net := gke + fmt.Sprintf("rdma-%d", j)
			node.Status.Allocatable[corev1.ResourceName(net)] = resource.MustParse("1")
			node.Status.Allocatable[corev1.ResourceName(net+".IP")] = resource.MustParse("1")
		}
		b.WithObjects(node)
	}
	b.WithObjects(&resourcev1.DeviceClass{
		ObjectMeta: metav1.ObjectMeta{Name: computeDomainClass},
		Spec: resourcev1.DeviceClassSpec{Selectors: []resourcev1.DeviceSelector{{CEL: &resourcev1.CELDeviceSelector{
			Expression: "device.driver == 'compute-domain.nvidia.com' && device.attributes['compute-domain.nvidia.com'].type == 'channel' && device.attributes['compute-domain.nvidia.com'].id == 0",
		}}}},
	})
	c := b.Build()
	r := Reconciler{Reader: c, Writer: c, DRA: true, Auto: true}

	t.Log("Select a single clique for the unchanged sample before the NVIDIA channel exists")
	rendered, _, err := r.Reconcile(t.Context(), graph)
	require.ErrorIs(t, err, ErrDomainPending)
	require.Nil(t, rendered)
	domains := &unstructured.UnstructuredList{}
	domains.SetAPIVersion(computeDomainAPIVersion)
	domains.SetKind(computeDomainKind + "List")
	require.NoError(t, c.List(t.Context(), domains, client.InNamespace(graph.Namespace)))
	require.Len(t, domains.Items, 1)
	domain := &domains.Items[0]
	require.Equal(t, "a", domain.GetAnnotations()[domainClique])

	t.Log("Publish the driver channel so the rendering path can attach both workers")
	domain.SetUID("gke-domain")
	require.NoError(t, c.Update(t.Context(), domain))
	channel, found, err := unstructured.NestedString(domain.Object, "spec", "channel", "resourceClaimTemplate", "name")
	require.NoError(t, err)
	require.True(t, found)
	template := &resourcev1.ResourceClaimTemplate{
		ObjectMeta: metav1.ObjectMeta{Name: channel, Namespace: graph.Namespace},
		Spec: resourcev1.ResourceClaimTemplateSpec{Spec: resourcev1.ResourceClaimSpec{Devices: resourcev1.DeviceClaim{
			Requests: []resourcev1.DeviceRequest{{Name: "channel", Exactly: &resourcev1.ExactDeviceRequest{DeviceClassName: computeDomainClass, Count: 1}}},
			Config: []resourcev1.DeviceClaimConfiguration{{
				Requests: []string{"channel"},
				Opaque: &resourcev1.OpaqueDeviceConfiguration{
					Driver: computeDomainDriver,
					Parameters: runtime.RawExtension{Raw: []byte(
						`{"apiVersion":"resource.nvidia.com/v1beta1","kind":"ComputeDomainChannelConfig","domainID":"gke-domain","allocationMode":"Single"}`,
					)},
				},
			}},
		}}},
	}
	require.NoError(t, c.Create(t.Context(), template))

	t.Log("Render both workers with the selected clique, channel, and exact tolerations")
	rendered, _, err = r.Reconcile(t.Context(), graph)
	require.NoError(t, err)
	require.Equal(t, authored, graph)
	require.Equal(t, authored.Spec.Components[0], rendered.Spec.Components[0])
	for _, worker := range rendered.Spec.Components[1:] {
		pod := worker.PodTemplate.Spec
		require.Equal(t, "a", pod.NodeSelector[gpuCliqueLabel])
		require.NotContains(t, pod.NodeSelector, poolLabel)
		require.ElementsMatch(t, []corev1.Toleration{
			{Key: gpu, Operator: corev1.TolerationOpEqual, Value: "present", Effect: corev1.TaintEffectNoSchedule},
			{Key: corev1.LabelArchStable, Operator: corev1.TolerationOpEqual, Value: "arm64", Effect: corev1.TaintEffectNoSchedule},
		}, pod.Tolerations)
		require.Contains(t, pod.ResourceClaims, corev1.PodResourceClaim{Name: computeDomainClaimAlias, ResourceClaimTemplateName: &channel})
	}
}
