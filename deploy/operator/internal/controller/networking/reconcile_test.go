// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package networking

import (
	"context"
	"fmt"
	"slices"
	"testing"

	config "github.com/ai-dynamo/dynamo/deploy/operator/api/config/v1alpha1"
	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo"
	"github.com/stretchr/testify/require"
	corev1 "k8s.io/api/core/v1"
	resourcev1 "k8s.io/api/resource/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/utils/ptr"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"
	"sigs.k8s.io/controller-runtime/pkg/client/interceptor"
)

const testPoolLabel = "networking.example.com/test-pool"

func TestReconcileNetworkPoolSelection(t *testing.T) {
	for _, tc := range []struct {
		name             string
		pools            []string
		prefillSelector  string
		decodeAffinity   string
		adminDevices     int32
		workerDevices    int32
		explicitResource corev1.ResourceName
		explicitDevices  string
		explicitPrefill  bool
		denyNodes        bool
		denyDeviceClass  bool
		workerGPUs       int64
		deviceClass      string
		prefillCount     int64
		decodeCount      int64
		wantError        string
	}{
		{
			name: "selector and affinity choose the same pool", pools: []string{"efa", "ib"},
			prefillSelector: "efa", decodeAffinity: "efa", prefillCount: 8, decodeCount: 8,
		},
		{
			name: "partial worker gets a proportional share of EFA", pools: []string{"efa"}, workerGPUs: 2,
			prefillCount: 4, decodeCount: 4,
		},
		{
			name: "worker placement selects incompatible pools", pools: []string{"efa", "ib"},
			prefillSelector: "efa", decodeAffinity: "ib", wantError: "prefill and decode require one compatible GPU pool",
		},
		{
			name: "ambiguous mixed pools", pools: []string{"efa", "ib"},
			wantError: "multiple matching GPU pools",
		},
		{
			name: "administrator profile replaces built-in sizing", pools: []string{"efa", "ib"},
			adminDevices: 2, prefillCount: 2, decodeCount: 2,
		},
		{
			name: "explicit settings take precedence over profile counts", pools: []string{"efa"},
			adminDevices: 2, workerDevices: 3, explicitResource: efa, explicitDevices: "1", prefillCount: 3, decodeCount: 1,
		},
		{
			name: "explicit resource belongs to another fabric", pools: []string{"efa"},
			explicitResource: ib, explicitDevices: "1", wantError: "resource rdma/ib conflicts with network profile",
		},
		{
			name: "explicit worker count conflicts with device resource", pools: []string{"efa"},
			workerDevices: 2, explicitResource: efa, explicitDevices: "3", explicitPrefill: true,
			wantError: "devicesPerPod 2 conflicts with explicit allocation 3",
		},
		{
			name: "admin profile does not supply missing capability", pools: []string{"missing-efa"},
			adminDevices: 2, wantError: "missing allocatable resource vpc.amazonaws.com/efa",
		},
		{
			name: "node list forbidden", denyNodes: true,
			wantError: "list GPU nodes for networking: nodes is forbidden",
		},
		{
			name: "device class forbidden", pools: []string{"roce"}, denyDeviceClass: true,
			wantError: "deviceclasses.resource.k8s.io \"roce.networking.k8s.aws\" is forbidden",
		},
		{
			name: "partial AWS GB300 gets a proportional share of RoCE", pools: []string{"roce"}, workerGPUs: 2,
			deviceClass: awsRoCEClass, prefillCount: 4, decodeCount: 4,
		},
		{
			name: "partial B200 sizes from approved InfiniBand interfaces", pools: []string{"filtered-dra"},
			deviceClass: nscaleIBClass, prefillCount: 4, decodeCount: 4,
		},
		{
			name: "GKE missing its IP resource", pools: []string{"missing-gke-ip"},
			wantError: "missing allocatable resource networking.gke.io.networks/rdma-2.IP",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Log("Load the portable sample and apply the scenario's explicit worker settings")
			graph := readResolverSample(t)
			// The graph controller selects the class before it invokes the resolver.
			graph.Spec.Experimental = &v1beta1.DynamoGraphDeploymentExperimentalSpec{
				Networking: &v1beta1.NetworkingSpec{ClassName: "high-speed"},
			}
			prefill, decode := &graph.Spec.Components[1], &graph.Spec.Components[2]
			require.Equal(t, v1beta1.ComponentTypePrefill, prefill.ComponentType)
			require.Equal(t, v1beta1.ComponentTypeDecode, decode.ComponentType)
			if tc.prefillSelector != "" {
				prefill.PodTemplate.Spec.NodeSelector = map[string]string{testPoolLabel: tc.prefillSelector}
			}
			if tc.decodeAffinity != "" {
				decode.PodTemplate.Spec.Affinity = &corev1.Affinity{NodeAffinity: &corev1.NodeAffinity{
					RequiredDuringSchedulingIgnoredDuringExecution: &corev1.NodeSelector{NodeSelectorTerms: []corev1.NodeSelectorTerm{{
						MatchExpressions: []corev1.NodeSelectorRequirement{{Key: testPoolLabel, Operator: corev1.NodeSelectorOpIn, Values: []string{tc.decodeAffinity}}},
					}}},
				}}
			}
			if tc.workerDevices > 0 {
				prefill.Experimental = &v1beta1.ExperimentalSpec{Networking: &v1beta1.ComponentNetworkingSpec{DevicesPerPod: tc.workerDevices}}
			}
			if tc.explicitResource != "" {
				target := decode
				if tc.explicitPrefill {
					target = prefill
				}
				dynamo.GetMainContainer(target).Resources.Limits[tc.explicitResource] = resource.MustParse(tc.explicitDevices)
			}
			if tc.workerGPUs > 0 {
				for _, worker := range []*v1beta1.DynamoComponentDeploymentSharedSpec{prefill, decode} {
					main := dynamo.GetMainContainer(worker)
					main.Resources.Limits[gpu] = *resource.NewQuantity(tc.workerGPUs, resource.DecimalSI)
					index := slices.Index(main.Args, "--tensor-parallel-size")
					require.GreaterOrEqual(t, index, 0)
					main.Args[index+1] = fmt.Sprint(tc.workerGPUs)
				}
			}
			authored := graph.DeepCopy()

			t.Log("Publish pool labels, devices, and any cluster administrator profile")
			scheme := runtime.NewScheme()
			require.NoError(t, corev1.AddToScheme(scheme))
			require.NoError(t, resourcev1.AddToScheme(scheme))
			builder := fake.NewClientBuilder().WithScheme(scheme).WithInterceptorFuncs(interceptor.Funcs{
				List: func(ctx context.Context, c client.WithWatch, list client.ObjectList, opts ...client.ListOption) error {
					if _, nodes := list.(*corev1.NodeList); nodes && tc.denyNodes {
						return apierrors.NewForbidden(schema.GroupResource{Resource: "nodes"}, "", fmt.Errorf("networking test access denied"))
					}
					return c.List(ctx, list, opts...)
				},
				Get: func(ctx context.Context, c client.WithWatch, key client.ObjectKey, obj client.Object, opts ...client.GetOption) error {
					if _, class := obj.(*resourcev1.DeviceClass); class && tc.denyDeviceClass {
						return apierrors.NewForbidden(schema.GroupResource{Group: "resource.k8s.io", Resource: "deviceclasses"}, key.Name, fmt.Errorf("networking test access denied"))
					}
					return c.Get(ctx, key, obj, opts...)
				},
			})
			for _, name := range tc.pools {
				builder.WithObjects(testNetworkPoolObjects(name)...)
			}
			c := builder.Build()
			reconciler := Reconciler{Reader: c, Writer: c, DRA: true}
			if tc.adminDevices > 0 {
				reconciler.Profiles = []config.NetworkProfile{{
					Name: "administrator-efa", ClassName: "high-speed", Transport: "libfabric-efa", ResourceName: efa,
					NodeSelector: map[string]string{"eks.amazonaws.com/nodegroup": "efa"}, DevicesPerPod: tc.adminDevices,
				}}
			}
			if tc.deviceClass == nscaleIBClass {
				reconciler.Profiles = []config.NetworkProfile{{
					Name: "filtered-ib", ClassName: "high-speed", Transport: "ucx-ib", DeviceClassName: nscaleIBClass,
					NodeSelector: map[string]string{testPoolLabel: "filtered-dra"},
					Interfaces:   []string{"rail-0", "rail-1", "rail-2", "rail-3", "rail-4", "rail-5", "rail-6", "rail-7"},
				}}
			}

			t.Log("Resolve allocation on the copy and preserve the submitted sample")
			rendered, summary, err := reconciler.Reconcile(t.Context(), graph)
			require.Equal(t, authored, graph)
			if tc.wantError != "" {
				require.ErrorContains(t, err, tc.wantError)
				require.Nil(t, rendered)
				require.Empty(t, summary)
				var templates resourcev1.ResourceClaimTemplateList
				require.NoError(t, c.List(t.Context(), &templates))
				require.Empty(t, templates.Items)
				return
			}
			require.NoError(t, err)
			require.Equal(t, authored.Spec.Components[0], rendered.Spec.Components[0])
			for i, count := range []int64{tc.prefillCount, tc.decodeCount} {
				worker := &rendered.Spec.Components[i+1]
				if tc.deviceClass != "" {
					claim := workerClaim(t, c, graph.Namespace, worker, claimName)
					require.Equal(t, tc.deviceClass, claim.DeviceClassName)
					require.Equal(t, count, claim.Count)
				} else {
					main := dynamo.GetMainContainer(worker)
					require.Equal(t, count, main.Resources.Requests.Name(efa, "").Value())
					require.Equal(t, count, main.Resources.Limits.Name(efa, "").Value())
					require.Equal(t, "efa", worker.PodTemplate.Spec.NodeSelector["eks.amazonaws.com/nodegroup"])
				}
				require.Equal(t, authored.Spec.Components[i+1].PodTemplate.Spec.Affinity, worker.PodTemplate.Spec.Affinity)
				require.Contains(t, summary, fmt.Sprintf("%s=%d", worker.ComponentName, count))
			}
		})
	}
}

// testNetworkPoolObjects builds a simulated GPU node and its fabric advertisements.
func testNetworkPoolObjects(name string) []client.Object {
	node := &corev1.Node{
		ObjectMeta: metav1.ObjectMeta{Name: name, Labels: map[string]string{testPoolLabel: name}},
		Status:     corev1.NodeStatus{Allocatable: corev1.ResourceList{gpu: resource.MustParse("4")}},
	}
	switch name {
	case "efa", "missing-efa":
		node.Spec.ProviderID = "aws:///zone/" + name
		node.Labels["eks.amazonaws.com/nodegroup"] = "efa"
		if name == "efa" {
			node.Status.Allocatable[efa] = resource.MustParse("8")
		}
	case "ib":
		node.Spec.ProviderID = "azure:///zone/" + name
		node.Labels["kubernetes.azure.com/agentpool"] = "ib"
		node.Status.Allocatable[ib] = resource.MustParse("8")
	case "roce":
		node.Spec.ProviderID = "aws:///zone/" + name
		node.Labels["eks.amazonaws.com/nodegroup"] = "roce"
		node.Labels[product] = "NVIDIA-GB300"
		class := &resourcev1.DeviceClass{
			ObjectMeta: metav1.ObjectMeta{Name: awsRoCEClass},
			Spec: resourcev1.DeviceClassSpec{Selectors: []resourcev1.DeviceSelector{{CEL: &resourcev1.CELDeviceSelector{
				Expression: `device.driver == "dra.networking.k8s.aws" && device.attributes["dra.vpc.amazonaws.com"].deviceType == "roce"`,
			}}}},
		}
		slice := &resourcev1.ResourceSlice{
			ObjectMeta: metav1.ObjectMeta{Name: "roce-devices"},
			Spec: resourcev1.ResourceSliceSpec{
				Driver: awsDriver, Pool: resourcev1.ResourcePool{Name: name, ResourceSliceCount: 1},
				NodeName: ptr.To(node.Name), Devices: make([]resourcev1.Device, 8),
			},
		}
		for i := range slice.Spec.Devices {
			slice.Spec.Devices[i] = resourcev1.Device{
				Name: fmt.Sprintf("nic%d", i), Attributes: map[resourcev1.QualifiedName]resourcev1.DeviceAttribute{
					"dra.vpc.amazonaws.com/deviceType": {StringValue: ptr.To("roce")},
				},
			}
		}
		return []client.Object{node, class, slice}
	case "filtered-dra":
		node.Status.Allocatable[gpu] = resource.MustParse("8")
		class := &resourcev1.DeviceClass{
			ObjectMeta: metav1.ObjectMeta{Name: nscaleIBClass},
			Spec: resourcev1.DeviceClassSpec{Selectors: []resourcev1.DeviceSelector{{CEL: &resourcev1.CELDeviceSelector{
				Expression: `device.driver == "dra.net" && device.attributes["dra.net"].rdma == true`,
			}}}},
		}
		slice := &resourcev1.ResourceSlice{
			ObjectMeta: metav1.ObjectMeta{Name: "ib-devices"},
			Spec: resourcev1.ResourceSliceSpec{
				Driver: draNetDriver, Pool: resourcev1.ResourcePool{Name: name, ResourceSliceCount: 1},
				NodeName: ptr.To(node.Name),
			},
		}
		// The driver publishes twelve RDMA interfaces, but the profile approves only the eight worker rails.
		for i := range 12 {
			prefix := "rail"
			if i >= 8 {
				prefix = "other"
			}
			slice.Spec.Devices = append(slice.Spec.Devices, resourcev1.Device{
				Name: fmt.Sprintf("nic%d", i), Attributes: map[resourcev1.QualifiedName]resourcev1.DeviceAttribute{
					"rdma":   {BoolValue: ptr.To(true)},
					"ifName": {StringValue: ptr.To(fmt.Sprintf("%s-%d", prefix, i))},
				},
			})
		}
		return []client.Object{node, class, slice}
	case "missing-gke-ip":
		node.Spec.ProviderID = "gce:///zone/" + name
		node.Labels["cloud.google.com/gke-nodepool"] = "gb200"
		node.Labels[product] = "NVIDIA-GB200"
		for i := range 4 {
			key := corev1.ResourceName(fmt.Sprintf("%srdma-%d", gke, i))
			node.Status.Allocatable[key] = resource.MustParse("1")
			if i != 2 {
				node.Status.Allocatable[key+".IP"] = resource.MustParse("1")
			}
		}
	}
	return []client.Object{node}
}

func TestDedicatedNetworkShare(t *testing.T) {
	for _, tc := range []struct {
		name                        string
		request, capacity, eligible int64
		override                    int32
		want                        int64
		wantErr                     string
	}{
		{name: "two of eight GPUs on twelve dedicated devices", request: 2, capacity: 8, eligible: 12, want: 3},
		{name: "two of eight GPUs after filtering four devices", request: 2, capacity: 8, eligible: 8, want: 2},
		{name: "leave a fractional remainder unassigned", request: 1, capacity: 8, eligible: 12, want: 1},
		{name: "less than one needs an explicit count", request: 1, capacity: 8, eligible: 4, wantErr: "set devicesPerPod"},
		{name: "benchmark explicitly requests one", request: 1, capacity: 8, eligible: 4, override: 1, want: 1},
		{name: "benchmark requests more than its share", request: 2, capacity: 8, eligible: 12, override: 6, want: 6},
		{name: "benchmark exceeds host capacity", request: 2, capacity: 8, eligible: 12, override: 13, wantErr: "advertises 12"},
		{name: "missing capacity cannot be overridden", request: 2, capacity: 8, override: 1, wantErr: "cannot size"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Log("Size one worker from the eligible devices on one host")
			p := pool{profile: config.NetworkProfile{Name: "dedicated", ResourceName: ib}, gpus: tc.capacity, devices: tc.eligible}
			worker := &v1beta1.DynamoComponentDeploymentSharedSpec{}
			if tc.override != 0 {
				worker.Experimental = &v1beta1.ExperimentalSpec{Networking: &v1beta1.ComponentNetworkingSpec{DevicesPerPod: tc.override}}
			}
			count, err := p.size(worker, tc.request, 0, false)
			if tc.wantErr != "" {
				require.ErrorContains(t, err, tc.wantErr)
				return
			}
			require.NoError(t, err)
			require.Equal(t, tc.want, count)
		})
	}
}
