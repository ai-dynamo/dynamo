// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package networking

import (
	"testing"

	config "github.com/ai-dynamo/dynamo/deploy/operator/api/config/v1alpha1"
	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/stretchr/testify/require"
	corev1 "k8s.io/api/core/v1"
	resourcev1 "k8s.io/api/resource/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/utils/ptr"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"
)

func TestNetworkDeviceCounts(t *testing.T) {
	const awsDriver = "dra.networking.k8s.aws"
	for _, tc := range []struct {
		name           string
		class          string
		driver         string
		expected       string
		expression     string
		interfaces     []string
		slices         int64
		duplicate      bool
		includeNodeTwo bool
		wantErr        string
	}{
		{name: "AWS RoCE", class: awsRoCEClass, driver: awsDriver, expected: awsDriver, expression: `device.driver == "dra.networking.k8s.aws" && device.attributes["dra.vpc.amazonaws.com"].deviceType == 'roce'`, slices: 1},
		{name: "Nscale InfiniBand", class: nscaleIBClass, driver: "dra.net", expression: `device.driver == "dra.net" && device.attributes["dra.net"].rdma == true`, slices: 1, interfaces: []string{"ibs1", "ibs2"}},
		{name: "duplicate interface across pools on one node", class: nscaleIBClass, driver: "dra.net", expression: `device.driver == "dra.net" && device.attributes["dra.net"].rdma == true`, slices: 1, interfaces: []string{"ibs1"}, duplicate: true, wantErr: `duplicate approved interface "ibs1" on node "node1"`},
		{name: "a duplicate on one node leaves another node eligible", class: nscaleIBClass, driver: "dra.net", expression: `device.driver == "dra.net" && device.attributes["dra.net"].rdma == true`, slices: 1, interfaces: []string{"ibs1"}, duplicate: true, includeNodeTwo: true},
		{name: "incomplete newer pool hides old capacity", class: nscaleIBClass, driver: "dra.net", expression: `device.driver == "dra.net" && device.attributes["dra.net"].rdma == true`, slices: 2, wantErr: "no matching devices in complete"},
		{name: "unproven selector", class: nscaleIBClass, driver: "dra.net", expression: `device.driver == "dra.net" || device.driver == "vendor.example.com"`, slices: 1, wantErr: "unsupported device selector"},
		{name: "conflicting driver", class: nscaleIBClass, driver: "dra.net", expected: "vendor.example.com", expression: `device.driver == "dra.net"`, slices: 1, wantErr: "expected \"vendor.example.com\""},
		{name: "AWS driver alone cannot prove RoCE", class: awsRoCEClass, driver: awsDriver, expression: `device.driver == "dra.networking.k8s.aws"`, slices: 1, wantErr: "must select the AWS RoCE device type"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Log("Publish a DeviceClass and overlapping generations of the node-local slice")
			scheme := runtime.NewScheme()
			require.NoError(t, resourcev1.AddToScheme(scheme))
			class := &resourcev1.DeviceClass{
				ObjectMeta: metav1.ObjectMeta{Name: tc.class},
				Spec: resourcev1.DeviceClassSpec{Selectors: []resourcev1.DeviceSelector{
					{CEL: &resourcev1.CELDeviceSelector{Expression: tc.expression}},
				}},
			}
			newSlice := &resourcev1.ResourceSlice{
				ObjectMeta: metav1.ObjectMeta{Name: "new"},
				Spec: resourcev1.ResourceSliceSpec{
					Driver:   tc.driver,
					NodeName: ptr.To("node1"),
					Pool: resourcev1.ResourcePool{
						Name: "node1", Generation: 2, ResourceSliceCount: tc.slices,
					},
					Devices: []resourcev1.Device{
						{Name: "rdma", Attributes: map[resourcev1.QualifiedName]resourcev1.DeviceAttribute{
							"dra.vpc.amazonaws.com/deviceType": {StringValue: ptr.To("roce")},
							"rdma":                             {BoolValue: ptr.To(true)},
							"ifName":                           {StringValue: ptr.To("ibs1")},
							pcieRoot:                           {StringValue: ptr.To("pci0000:80")},
						}},
						{Name: "nic", Attributes: map[resourcev1.QualifiedName]resourcev1.DeviceAttribute{
							"dra.vpc.amazonaws.com/deviceType": {StringValue: ptr.To("ena")},
							"rdma":                             {BoolValue: ptr.To(false)},
						}},
						{Name: "ibs2", Attributes: map[resourcev1.QualifiedName]resourcev1.DeviceAttribute{
							"dra.vpc.amazonaws.com/deviceType": {StringValue: ptr.To("ena")},
							"rdma":                             {BoolValue: ptr.To(true)},
							"ifName":                           {StringValue: ptr.To("ibs255f0")},
							pcieRoot:                           {StringValue: ptr.To("pci0000:80")},
						}},
					},
				},
			}
			oldSlice := newSlice.DeepCopy()
			oldSlice.Name = "old"
			oldSlice.Spec.Pool.Generation--
			oldSlice.Spec.Pool.ResourceSliceCount = 1
			otherDriver := newSlice.DeepCopy()
			otherDriver.Name, otherDriver.Spec.Driver = "other", "vendor.example.com"
			builder := fake.NewClientBuilder().WithScheme(scheme).WithObjects(class, oldSlice, newSlice, otherDriver)
			if tc.duplicate {
				duplicate := newSlice.DeepCopy()
				duplicate.Name, duplicate.Spec.Pool.Name = "duplicate", "other-pool"
				duplicate.Spec.Devices[0].Name = "duplicate-rdma"
				builder.WithObjects(duplicate)
			}
			if tc.includeNodeTwo {
				second := newSlice.DeepCopy()
				second.Name, second.Spec.Pool.Name, second.Spec.NodeName = "second-node", "node2", ptr.To("node2")
				builder.WithObjects(second)
			}
			c := builder.Build()

			t.Log("Use only the eligible device in the complete current pool")
			got, err := deviceCounts(t.Context(), c, tc.class, tc.expected, tc.interfaces)
			if tc.wantErr != "" {
				require.ErrorContains(t, err, tc.wantErr)
				require.Nil(t, got)
				return
			}
			require.NoError(t, err)
			wantNode := "node1"
			if tc.includeNodeTwo {
				wantNode = "node2"
			}
			require.Equal(t, map[string]deviceInventory{wantNode: {count: 1, roots: map[string]int64{"pci0000:80": 1}}}, got)
		})
	}
}

func TestInterfaceSelector(t *testing.T) {
	t.Log("Render the same exact interface allowlist in stable order even when it contains duplicates")
	interfaces := []string{"ibs2", "ibs1", "ibs2"}
	require.Equal(t, []resourcev1.DeviceSelector{{CEL: &resourcev1.CELDeviceSelector{
		Expression: `has(device.attributes["dra.net"].ifName) && device.attributes["dra.net"].ifName in ["ibs1", "ibs2"]`,
	}}}, interfaceSelector(interfaces))
	require.Equal(t, []string{"ibs2", "ibs1", "ibs2"}, interfaces)
	require.Nil(t, interfaceSelector(nil))
}

func TestLegacyGPUCounts(t *testing.T) {
	for _, tc := range []struct {
		name               string
		extendedResource   string
		selector           string
		conflictingMapping bool
		wantErr            string
	}{
		{name: "one scalar mapping counts full GPUs", extendedResource: legacyGPUResource, selector: `device.driver == "gpu.nvidia.com" && device.attributes["gpu.nvidia.com"].type == "gpu"`},
		{name: "missing scalar mapping", extendedResource: "example.com/gpu", wantErr: "must map extended resource"},
		{name: "selector does not restrict to full GPUs", extendedResource: legacyGPUResource, selector: `device.driver == "gpu.nvidia.com"`, wantErr: "must select full"},
		{name: "mapping ambiguity", extendedResource: legacyGPUResource, conflictingMapping: true, wantErr: "conflicts with the expected"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Log("Publish a full GPU and a MIG instance beside the scalar DeviceClass bridge")
			scheme := runtime.NewScheme()
			require.NoError(t, resourcev1.AddToScheme(scheme))
			class := &resourcev1.DeviceClass{
				ObjectMeta: metav1.ObjectMeta{Name: legacyGPUClass},
				Spec: resourcev1.DeviceClassSpec{
					ExtendedResourceName: ptr.To(tc.extendedResource),
					Selectors:            []resourcev1.DeviceSelector{{CEL: &resourcev1.CELDeviceSelector{Expression: tc.selector}}},
				},
			}
			slice := &resourcev1.ResourceSlice{
				ObjectMeta: metav1.ObjectMeta{Name: "slice"},
				Spec: resourcev1.ResourceSliceSpec{
					Driver:   legacyGPUDriver,
					NodeName: ptr.To("node1"),
					Pool:     resourcev1.ResourcePool{Name: "node1", ResourceSliceCount: 1},
					Devices: []resourcev1.Device{
						{Name: "gpu", Attributes: map[resourcev1.QualifiedName]resourcev1.DeviceAttribute{
							"type":   {StringValue: ptr.To("gpu")},
							pcieRoot: {StringValue: ptr.To("pci0000:80")},
						}},
						{Name: "mig", Attributes: map[resourcev1.QualifiedName]resourcev1.DeviceAttribute{
							"type":   {StringValue: ptr.To("mig")},
							pcieRoot: {StringValue: ptr.To("pci0000:80")},
						}},
						{Name: "gpu-local-attribute", Attributes: map[resourcev1.QualifiedName]resourcev1.DeviceAttribute{
							"type":     {StringValue: ptr.To("gpu")},
							"pcieRoot": {StringValue: ptr.To("pci0000:80")},
						}},
						{Name: "gpu-wrong-type", Attributes: map[resourcev1.QualifiedName]resourcev1.DeviceAttribute{
							"type":   {StringValue: ptr.To("gpu")},
							pcieRoot: {BoolValue: ptr.To(true)},
						}},
						{Name: "gpu-empty-root", Attributes: map[resourcev1.QualifiedName]resourcev1.DeviceAttribute{
							"type":   {StringValue: ptr.To("gpu")},
							pcieRoot: {StringValue: ptr.To("")},
						}},
						{Name: "gpu-shared", AllowMultipleAllocations: ptr.To(true), Attributes: map[resourcev1.QualifiedName]resourcev1.DeviceAttribute{
							"type":   {StringValue: ptr.To("gpu")},
							pcieRoot: {StringValue: ptr.To("pci0000:80")},
						}},
					},
				},
			}
			second := slice.DeepCopy()
			second.Name, second.Spec.Pool.Name = "second", "second-pool"
			second.Spec.Devices = second.Spec.Devices[:1]
			builder := fake.NewClientBuilder().WithScheme(scheme).WithObjects(class, slice, second)
			if tc.conflictingMapping {
				conflict := class.DeepCopy()
				conflict.Name = "other-class.example.com"
				builder.WithObjects(conflict)
			}

			t.Log("Count unambiguous full GPUs and merge their qualified PCIe roots across pools")
			got, err := legacyGPUCounts(t.Context(), builder.Build())
			if tc.wantErr != "" {
				require.ErrorContains(t, err, tc.wantErr)
				return
			}
			require.NoError(t, err)
			require.Equal(t, map[string]deviceInventory{"node1": {count: 5, roots: map[string]int64{"pci0000:80": 2}}}, got)
		})
	}
}

func TestSharedComputeDomain(t *testing.T) {
	for _, tc := range []struct {
		name         string
		global       string
		decode       string
		tls          string
		decodeSelect string
		domainUID    string
		pending      bool
		unsetStatus  bool
		adminAccess  bool
		apply        bool
		unmounted    bool
		collective   bool
		partial      bool
		want         bool
		wantErr      string
	}{
		{name: "RDMA without a shared channel", unmounted: true},
		{name: "both roles use the live channel", global: "y", domainUID: "domain-uid", want: true},
		{name: "explicit UCX transport omits CUDA IPC", global: "y", tls: "rc,cuda_copy", domainUID: "domain-uid", wantErr: "include cuda_ipc or cuda in UCX_TLS"},
		{name: "one role opts out", global: "y", decode: "n", domainUID: "domain-uid", wantErr: "consistently"},
		{name: "fixed-size domain is valid while the nodes join", domainUID: "domain-uid", pending: true},
		{name: "template targets replaced domain", global: "y", domainUID: "new-domain-uid", wantErr: "does not match an active ComputeDomain"},
		{name: "decode selects another request in the claim", global: "y", decodeSelect: "different", domainUID: "domain-uid", wantErr: "must mount exactly one active ComputeDomain channel"},
		{name: "profile binds the Ready domain on both workers", global: "y", domainUID: "domain-uid", apply: true, unmounted: true, want: true},
		{name: "profile keeps explicit compatible bindings", global: "y", domainUID: "domain-uid", apply: true, want: true},
		{name: "profile preserves explicit opt-out", decode: "no", domainUID: "domain-uid", apply: true},
		{name: "profile binds the channel while the nodes join", domainUID: "domain-uid", apply: true, unmounted: true, pending: true},
		{name: "profile binds the channel before the driver publishes status", domainUID: "domain-uid", apply: true, unmounted: true, unsetStatus: true},
		{name: "profile rejects a channel referencing a stale UID", domainUID: "new-domain-uid", apply: true, wantErr: "different domain UID"},
		{name: "profile rejects privileged channel request", domainUID: "domain-uid", apply: true, adminAccess: true, wantErr: "requests AdminAccess"},
		{name: "mounted channel cannot request AdminAccess", global: "y", domainUID: "domain-uid", adminAccess: true, wantErr: "requests AdminAccess"},
		{name: "collective channel cannot select KV NVLink", domainUID: "domain-uid", collective: true},
		{name: "collective profile binds the channel without UCX flags", domainUID: "domain-uid", collective: true, apply: true, unmounted: true},
		{name: "collective without a mounted channel uses RDMA", collective: true, unmounted: true},
		{name: "partial channel mounting keeps RDMA", domainUID: "domain-uid", partial: true},
		{name: "collective channel remains mounted while the domain is pending", domainUID: "domain-uid", collective: true, pending: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Log("Prepare one channel template and two workers with a named main container")
			const namespace, templateName = "testing", "imex-channel"
			scheme := runtime.NewScheme()
			require.NoError(t, resourcev1.AddToScheme(scheme))
			template := &resourcev1.ResourceClaimTemplate{
				ObjectMeta: metav1.ObjectMeta{Name: templateName, Namespace: namespace},
				Spec: resourcev1.ResourceClaimTemplateSpec{
					Spec: resourcev1.ResourceClaimSpec{
						Devices: resourcev1.DeviceClaim{
							Requests: []resourcev1.DeviceRequest{
								{Name: "channel", Exactly: &resourcev1.ExactDeviceRequest{DeviceClassName: computeDomainClass}},
							},
							Config: []resourcev1.DeviceClaimConfiguration{
								{
									Requests: []string{"channel"},
									DeviceConfiguration: resourcev1.DeviceConfiguration{
										Opaque: &resourcev1.OpaqueDeviceConfiguration{
											Driver: computeDomainDriver,
											Parameters: runtime.RawExtension{Raw: []byte(
												`{"kind":"ComputeDomainChannelConfig","apiVersion":"resource.nvidia.com/v1beta1","domainID":"domain-uid","allocationMode":"Single"}`,
											)},
										},
									},
								},
							},
						},
					},
				},
			}
			if tc.adminAccess {
				template.Spec.Spec.Devices.Requests[0].Exactly.AdminAccess = ptr.To(true)
			}
			status := "Ready"
			if tc.pending {
				status = "NotReady"
			}
			domain := &unstructured.Unstructured{Object: map[string]any{
				"apiVersion": computeDomainAPIVersion,
				"kind":       computeDomainKind,
				"metadata":   map[string]any{"name": "domain", "uid": tc.domainUID, "namespace": namespace},
				"spec":       map[string]any{"numNodes": int64(2), "channel": map[string]any{"resourceClaimTemplate": map[string]any{"name": templateName}}},
				"status":     map[string]any{"status": status},
			}}
			if tc.unsetStatus {
				unstructured.RemoveNestedField(domain.Object, "status")
			}
			prefill := v1beta1.DynamoComponentDeploymentSharedSpec{
				ComponentName: "prefill", ComponentType: v1beta1.ComponentTypePrefill,
				PodTemplate: &corev1.PodTemplateSpec{Spec: corev1.PodSpec{
					Containers: []corev1.Container{
						{Name: "helper"},
						{Name: "main", Resources: corev1.ResourceRequirements{Claims: []corev1.ResourceClaim{{Name: "channel"}}}},
					},
					ResourceClaims: []corev1.PodResourceClaim{{Name: "channel", ResourceClaimTemplateName: ptr.To(templateName)}},
				}},
			}
			decode := prefill.DeepCopy()
			decode.ComponentName, decode.ComponentType = "decode", v1beta1.ComponentTypeDecode
			decode.PodTemplate.Spec.Containers[1].Resources.Claims[0].Request = tc.decodeSelect
			if tc.decode != "" {
				decode.PodTemplate.Spec.Containers[1].Env = []corev1.EnvVar{{Name: mnnvlEnv, Value: tc.decode}}
			}
			if tc.unmounted {
				for _, worker := range []*v1beta1.DynamoComponentDeploymentSharedSpec{&prefill, decode} {
					worker.PodTemplate.Spec.ResourceClaims = nil
					worker.PodTemplate.Spec.Containers[1].Resources.Claims = nil
				}
			}
			if tc.collective {
				for _, worker := range []*v1beta1.DynamoComponentDeploymentSharedSpec{&prefill, decode} {
					worker.ComponentType = v1beta1.ComponentTypeWorker
					worker.Multinode = &v1beta1.MultinodeSpec{NodeCount: 2}
				}
			}
			if tc.partial {
				decode.PodTemplate.Spec.Containers[1].Resources.Claims = nil
			}
			dgd := &v1beta1.DynamoGraphDeployment{
				ObjectMeta: metav1.ObjectMeta{Namespace: namespace},
				Spec: v1beta1.DynamoGraphDeploymentSpec{
					Components: []v1beta1.DynamoComponentDeploymentSharedSpec{prefill, *decode},
				},
			}
			if tc.global != "" {
				dgd.Spec.Env = append(dgd.Spec.Env, corev1.EnvVar{Name: mnnvlEnv, Value: tc.global})
			}
			if tc.tls != "" {
				dgd.Spec.Env = append(dgd.Spec.Env, corev1.EnvVar{Name: "UCX_TLS", Value: tc.tls})
			}
			c := fake.NewClientBuilder().WithScheme(scheme).WithObjects([]client.Object{template, domain}...).Build()

			t.Log("Apply an administrator profile if it selects this domain")
			if tc.apply {
				original := dgd.DeepCopy()
				ready, err := applyDomain(t.Context(), c, dgd, "domain")
				if tc.wantErr != "" {
					require.ErrorContains(t, err, tc.wantErr)
					return
				}
				require.NoError(t, err)
				require.Equal(t, !tc.pending && !tc.unsetStatus, ready)
				if !tc.unmounted {
					require.Equal(t, original, dgd)
				}
				for i, worker := range dgd.Spec.Components {
					require.Equal(t, original.Spec.Components[i].PodTemplate.Spec.Containers[1].Env, worker.PodTemplate.Spec.Containers[1].Env)
					if tc.unmounted {
						require.Equal(t, []corev1.PodResourceClaim{{Name: computeDomainClaimAlias, ResourceClaimTemplateName: ptr.To(templateName)}}, worker.PodTemplate.Spec.ResourceClaims)
						require.Equal(t, []corev1.ResourceClaim{{Name: computeDomainClaimAlias}}, worker.PodTemplate.Spec.Containers[1].Resources.Claims)
					}
				}
			}

			t.Log("Resolve the domain when both KV workers mount the matching channel")
			got, err := sharedKVDomain(t.Context(), c, dgd, config.NetworkProfile{})
			if tc.wantErr != "" {
				require.ErrorContains(t, err, tc.wantErr)
			} else {
				require.NoError(t, err)
			}
			require.Equal(t, tc.want, got)

			t.Log("Observe the driver reporting Ready after the requested nodes join")
			if tc.pending && !tc.collective {
				require.NoError(t, c.Get(t.Context(), client.ObjectKeyFromObject(domain), domain))
				require.NoError(t, unstructured.SetNestedField(domain.Object, "Ready", "status", "status"))
				require.NoError(t, c.Update(t.Context(), domain))
				ready, err := sharedKVDomain(t.Context(), c, dgd, config.NetworkProfile{})
				require.NoError(t, err)
				require.True(t, ready)
			}
		})
	}
}
