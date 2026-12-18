//go:build !clustertest

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package controller

import (
	"context"
	"crypto/sha256"
	"fmt"
	"maps"
	"os"
	"strings"
	"testing"
	"time"

	config "github.com/ai-dynamo/dynamo/deploy/operator/api/config/v1alpha1"
	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	commoncontroller "github.com/ai-dynamo/dynamo/deploy/operator/internal/controller_common"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/features"
	"github.com/stretchr/testify/require"
	appsv1 "k8s.io/api/apps/v1"
	corev1 "k8s.io/api/core/v1"
	resourcev1 "k8s.io/api/resource/v1"
	apiextensions "k8s.io/apiextensions-apiserver/pkg/apis/apiextensions/v1"
	"k8s.io/apimachinery/pkg/api/meta"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/labels"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/client-go/rest"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/envtest"
	"sigs.k8s.io/yaml"
)

const (
	gb300NVLink          = "dedicated-roce-nvlink"
	testChannelClass     = "compute-domain-default-channel.nvidia.com"
	testClique           = "trial-clique"
	testSharedIBImage    = "nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.7.0-mistral-large-4-dev.1"
	testGKEPrefix        = "networking.gke.io.networks/"
	testDedicatedIBClass = "rdma.nscale.com"
	testGPUClass         = "gpu-legacy.nvidia.com"
	testPCIeRoot         = "resource.kubernetes.io/pcieRoot"
)

type portablePoolCase struct {
	name, provider, product, scalar, class, driver, expression string
	gpus, devices, want                                        int
	clique, channel                                            string
	paired                                                     bool
}

func TestPortableNetworking(t *testing.T) {
	if existing := os.Getenv("USE_EXISTING_CLUSTER"); existing != "" && existing != "false" {
		t.Skip("synthetic network capabilities require an isolated envtest control plane")
	}
	t.Log("Read the same unmodified sample for every simulated pool")
	data, err := os.ReadFile(portableNetworkingSample)
	require.NoError(t, err)
	t.Logf("sample SHA-256 %x", sha256.Sum256(data))
	dedicatedIB := portablePoolCase{name: "dedicated-ib", class: testDedicatedIBClass, driver: "dra.net", expression: `device.driver == "dra.net" && device.attributes["dra.net"].rdma == true`, gpus: 8, devices: 12, want: 4}
	pairedIB := dedicatedIB
	pairedIB.name, pairedIB.paired = "paired-ib", true
	pools := []portablePoolCase{
		{name: "aws-h100", provider: "aws", product: "NVIDIA-H100-80GB-HBM3", scalar: "vpc.amazonaws.com/efa", gpus: 8, devices: 32, want: 16},
		{name: "dedicated-roce", provider: "aws", product: "NVIDIA-GB300", class: "roce.networking.k8s.aws", driver: "dra.networking.k8s.aws", expression: `device.driver == "dra.networking.k8s.aws" && device.attributes["dra.vpc.amazonaws.com"].deviceType == "roce"`, gpus: 4, devices: 8, want: 8},
		{name: "gke-gb200", provider: "gce", gpus: 4, devices: 4, want: 4},
		dedicatedIB,
		pairedIB,
		{name: "shared-ib", product: "NVIDIA-Graphics-Device", scalar: "rdma/shared_ib", gpus: 4, devices: 63, want: 63},
	}
	pools = append(pools, portablePoolCase{name: "shared-ib-imex", product: "NVIDIA-Graphics-Device", scalar: "rdma/shared_ib", gpus: 4, devices: 63, want: 1, clique: "simulated-clique"})
	// Reuse the bulk RoCE inventory, with one shared domain for the same two workers.
	local := pools[1]
	local.name, local.clique, local.want = gb300NVLink, testClique, 1
	pools = append(pools, local)
	for _, tc := range pools {
		t.Run(tc.name, func(t *testing.T) {
			ctx := t.Context()
			env := sharedEnv.ForTest(t)
			c := env.Client()
			cfg := env.OperatorConfig().DeepCopy()
			cfg.Namespace.Restricted = env.Namespace()
			cfg.AutoNetworking = true
			gates := features.Gates{GPUDiscovery: true, DRA: tc.class != ""}

			// The repository's legacy Kubernetes 1.30 test binaries lack the stable DRA API.
			if gates.DRA {
				_, err := c.RESTMapper().RESTMapping(resourcev1.SchemeGroupVersion.WithKind("ResourceSlice").GroupKind(), "v1")
				if meta.IsNoMatchError(err) {
					t.Skip("DRA matrix requires Kubernetes 1.34+ envtest assets")
				}
				require.NoError(t, err)
			}
			node := tc.publishHosts(t, c, cfg)
			if tc.name == gb300NVLink {
				t.Log("Install the simulated NVIDIA driver API without a pre-existing domain")
				installTestComputeDomain(t, env.RESTConfig(), c)
			}

			t.Log("Start production graph and component controllers and admit the portable sample")
			runtimeConfig := &commoncontroller.RuntimeConfig{Gate: gates}
			secrets := &mockDockerSecretRetriever{GetSecretsFunc: func(string, string) ([]string, error) { return nil, nil }}
			env.StartManager(func(mgr ctrl.Manager) error {
				if err := SetupDynamoComponentDeployment(mgr, DynamoComponentDeploymentSetupOptions{Config: cfg, RuntimeConfig: runtimeConfig, DockerSecretRetriever: secrets}); err != nil {
					return err
				}
				return SetupDynamoGraphDeployment(mgr, DynamoGraphDeploymentSetupOptions{Config: cfg, RuntimeConfig: runtimeConfig, DockerSecretRetriever: secrets})
			})
			dgd := &v1beta1.DynamoGraphDeployment{}
			require.NoError(t, yaml.UnmarshalStrict(data, dgd))
			require.Nil(t, dgd.Spec.Experimental)
			dgd.Namespace = env.Namespace()
			require.NoError(t, c.Create(ctx, dgd))
			submitted := dgd.DeepCopy()
			if tc.name == gb300NVLink {
				t.Log("Wait for Dynamo to create the domain, then simulate only the driver channel")
				tc.channel = publishTestChannel(t, c, dgd)
			}
			key := client.ObjectKeyFromObject(dgd)
			var deployments appsv1.DeploymentList
			require.Eventuallyf(t, func() bool {
				if c.Get(ctx, key, dgd) != nil || c.List(ctx, &deployments, client.InNamespace(env.Namespace())) != nil {
					return false
				}
				return meta.IsStatusConditionTrue(dgd.Status.Conditions, networkingResolved) && len(deployments.Items) == 3
			}, 20*time.Second, 150*time.Millisecond, "status %+v", &dgd.Status)
			require.Equal(t, submitted.Spec, dgd.Spec)
			t.Log(meta.FindStatusCondition(dgd.Status.Conditions, networkingResolved).Message)

			tc.checkDeployments(t, c, dgd, deployments.Items, node.Status.Allocatable)
			if tc.name == "gke-gb200" {
				t.Log("Remove one IP resource and wait for the node watch, retaining the running generation")
				old := deployments.DeepCopy()
				hash := currentWorkerHashes(dgd)
				const missing = testGKEPrefix + "rdma-2.IP"
				delete(node.Status.Allocatable, missing)
				delete(node.Status.Capacity, missing)
				require.NoError(t, c.Status().Update(ctx, node))
				require.Eventually(t, func() bool {
					return c.Get(ctx, key, dgd) == nil && meta.IsStatusConditionFalse(dgd.Status.Conditions, networkingResolved)
				}, 8*time.Second, 100*time.Millisecond)
				require.Contains(t, meta.FindStatusCondition(dgd.Status.Conditions, networkingResolved).Message, missing)
				require.True(t, meta.IsStatusConditionFalse(dgd.Status.Conditions, "Ready"))
				require.Equal(t, hash, currentWorkerHashes(dgd))
				for _, prior := range old.Items {
					var current appsv1.Deployment
					require.NoError(t, c.Get(ctx, client.ObjectKeyFromObject(&prior), &current))
					require.Equal(t, prior.UID, current.UID)
					require.Equal(t, prior.Spec, current.Spec)
				}

				t.Log("Restore the resource without editing the submitted graph")
				node.Status.Capacity[missing] = resource.MustParse("1")
				node.Status.Allocatable[missing] = resource.MustParse("1")
				require.NoError(t, c.Status().Update(ctx, node))
				require.Eventually(t, func() bool {
					return c.Get(ctx, key, dgd) == nil && meta.IsStatusConditionTrue(dgd.Status.Conditions, networkingResolved)
				}, 8*time.Second, 100*time.Millisecond)
				require.Equal(t, hash, currentWorkerHashes(dgd))
				require.Equal(t, submitted.Spec, dgd.Spec)
			}
		})
	}
}

// publishHosts creates two synthetic hosts. t, c and cfg must be non-nil.
func (tc portablePoolCase) publishHosts(t *testing.T, c client.Client, cfg *config.OperatorConfiguration) *corev1.Node {
	t.Helper()
	ctx := t.Context()
	t.Log("Advertise GPU pool capabilities without starting a scheduler or allocating devices")
	node := &corev1.Node{Name: tc.name, Labels: map[string]string{corev1.LabelHostname: tc.name}}
	if tc.product != "" {
		node.Labels["nvidia.com/gpu.product"] = tc.product
	}
	if tc.provider == "gce" {
		node.Labels["cloud.google.com/gke-accelerator"] = "nvidia-gb200"
	}
	if tc.class == testDedicatedIBClass {
		node.Labels["kubernetes.io/arch"] = "amd64"
	}
	if tc.clique != "" {
		node.Labels["nvidia.com/gpu.clique"] = tc.clique
	}
	if tc.provider != "" {
		node.Spec.ProviderID = tc.provider + ":///" + tc.name
	}
	require.NoError(t, c.Create(ctx, node))
	t.Cleanup(func() { require.NoError(t, c.Delete(context.Background(), node)) })
	var devices []*resourcev1.ResourceSlice
	resources := corev1.ResourceList{"nvidia.com/gpu": resource.MustParse(fmt.Sprint(tc.gpus))}
	switch {
	case tc.scalar != "":
		resources[corev1.ResourceName(tc.scalar)] = resource.MustParse(fmt.Sprint(tc.devices))
		if tc.scalar == "rdma/shared_ib" {
			profile := config.NetworkProfile{Name: tc.name, ClassName: "high-speed", NodeSelector: map[string]string{"nvidia.com/gpu.product": tc.product}, ResourceName: tc.scalar, Transport: "ucx-ib", WorkerImage: testSharedIBImage}
			if tc.clique != "" {
				profile.VerifiedIMEX = true
				profile.NodeSelector["nvidia.com/gpu.clique"] = tc.clique
			}
			cfg.NetworkProfiles = []config.NetworkProfile{profile}
		}
	case tc.class != "":
		class := &resourcev1.DeviceClass{Name: tc.class}
		class.Spec.Selectors = []resourcev1.DeviceSelector{{CEL: &resourcev1.CELDeviceSelector{Expression: tc.expression}}}
		require.NoError(t, c.Create(ctx, class))
		t.Cleanup(func() { require.NoError(t, c.Delete(context.Background(), class)) })
		slice := &resourcev1.ResourceSlice{Name: tc.name, Spec: resourcev1.ResourceSliceSpec{
			Driver: tc.driver, NodeName: &node.Name, Pool: resourcev1.ResourcePool{Name: tc.name, Generation: 1, ResourceSliceCount: 1},
		}}
		for i := range tc.devices {
			attrs := map[resourcev1.QualifiedName]resourcev1.DeviceAttribute{"dra.vpc.amazonaws.com/deviceType": {StringValue: new("roce")}}
			if tc.class == testDedicatedIBClass {
				name := fmt.Sprintf("ibs%d", i+1)
				if i >= 8 {
					name = fmt.Sprintf("excluded%d", i-8)
				}
				attrs = map[resourcev1.QualifiedName]resourcev1.DeviceAttribute{"rdma": {BoolValue: new(true)}, "ifName": {StringValue: &name}}
				if tc.paired && i < tc.gpus {
					attrs[testPCIeRoot] = resourcev1.DeviceAttribute{StringValue: new(fmt.Sprintf("pci0000:%02x", i))}
				}
			}
			slice.Spec.Devices = append(slice.Spec.Devices, resourcev1.Device{Name: fmt.Sprintf("nic-%d", i), Attributes: attrs})
		}
		devices = append(devices, slice)
		if tc.class == testDedicatedIBClass {
			delete(resources, "nvidia.com/gpu")
			class := &resourcev1.DeviceClass{Name: testGPUClass}
			class.Spec.ExtendedResourceName = new("nvidia.com/gpu")
			class.Spec.Selectors = []resourcev1.DeviceSelector{{CEL: &resourcev1.CELDeviceSelector{Expression: `device.driver == "gpu.nvidia.com" && device.attributes["gpu.nvidia.com"].type == "gpu"`}}}
			require.NoError(t, c.Create(ctx, class))
			t.Cleanup(func() { require.NoError(t, c.Delete(context.Background(), class)) })
			gpus := &resourcev1.ResourceSlice{Name: "gpu-b200", Spec: resourcev1.ResourceSliceSpec{
				Driver: "gpu.nvidia.com", NodeName: &node.Name, Pool: resourcev1.ResourcePool{Name: tc.name, Generation: 1, ResourceSliceCount: 1},
			}}
			for i := range tc.gpus {
				attrs := map[resourcev1.QualifiedName]resourcev1.DeviceAttribute{"type": {StringValue: new("gpu")}}
				if tc.paired {
					attrs[testPCIeRoot] = resourcev1.DeviceAttribute{StringValue: new(fmt.Sprintf("pci0000:%02x", i))}
				}
				gpus.Spec.Devices = append(gpus.Spec.Devices, resourcev1.Device{Name: fmt.Sprintf("gpu-%d", i), Attributes: attrs})
			}
			devices = append(devices, gpus)
			cfg.NetworkProfiles = []config.NetworkProfile{{Name: tc.name, ClassName: "high-speed", NodeSelector: map[string]string{"kubernetes.io/arch": "amd64"}, DeviceClassName: tc.class, Transport: "ucx-ib", Interfaces: []string{"ibs1", "ibs2", "ibs3", "ibs4", "ibs5", "ibs6", "ibs7", "ibs8"}}}
		}
	default:
		for i := range tc.devices {
			for _, suffix := range []string{"", ".IP"} {
				resources[corev1.ResourceName(fmt.Sprintf("%srdma-%d%s", testGKEPrefix, i, suffix))] = resource.MustParse("1")
			}
		}
	}
	t.Log("Publish two distinct hosts and their node-local devices for the required placement")
	second := &corev1.Node{Name: tc.name + "-2", Labels: maps.Clone(node.Labels)}
	second.Labels[corev1.LabelHostname] = second.Name
	if tc.provider != "" {
		second.Spec.ProviderID = tc.provider + ":///" + second.Name
	}
	require.NoError(t, c.Create(ctx, second))
	t.Cleanup(func() { require.NoError(t, c.Delete(context.Background(), second)) })
	for _, host := range []*corev1.Node{node, second} {
		// envtest has no node controller to clear the initial not-ready taint.
		if tc.name == gb300NVLink {
			t.Logf("Simulate a ready host for NVLink placement on %s", host.Name)
			host.Spec.Taints = nil
			require.NoError(t, c.Update(ctx, host))
			host.Status.Conditions = []corev1.NodeCondition{{Type: corev1.NodeReady, Status: corev1.ConditionTrue}}
		}
		host.Status.Capacity = resources.DeepCopy()
		host.Status.Allocatable = resources.DeepCopy()
		require.NoError(t, c.Status().Update(ctx, host))
		for _, source := range devices {
			slice := source.DeepCopy()
			slice.Spec.NodeName = &host.Name
			slice.Spec.Pool.Name = host.Name
			slice.Name = source.Name + "-" + host.Name
			require.NoError(t, c.Create(ctx, slice))
			t.Cleanup(func() { require.NoError(t, c.Delete(context.Background(), slice)) })
		}
	}

	return node
}

// checkDeployments inspects the rendered sample. t, c and dgd must be non-nil.
func (tc portablePoolCase) checkDeployments(t *testing.T, c client.Client, dgd *v1beta1.DynamoGraphDeployment, deployments []appsv1.Deployment, resources corev1.ResourceList) {
	t.Helper()
	ctx := t.Context()
	t.Log("Inspect actual Deployment Pod templates and referenced per-Pod claims")
	seen := map[string]bool{}
	pods := map[string]corev1.PodTemplateSpec{}
	for _, deployment := range deployments {
		template := deployment.Spec.Template
		role := template.Labels[consts.KubeLabelDynamoComponent]
		seen[role] = true
		pods[role] = template
		main := template.Spec.Containers[0]
		expectedImage := "nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.8.0"
		if role != "frontend" && tc.scalar == "vpc.amazonaws.com/efa" {
			expectedImage += "-efa"
		}
		if role != "frontend" && tc.scalar == "rdma/shared_ib" {
			expectedImage = testSharedIBImage
		}
		require.Equal(t, expectedImage, main.Image)
		t.Logf("%s image %s", role, main.Image)
		envs := map[string]string{}
		for _, e := range main.Env {
			envs[e.Name] = e.Value
		}
		require.NotContains(t, envs, "UCX_NET_DEVICES")
		if tc.clique != "" && role != "frontend" {
			require.Equal(t, tc.clique, template.Spec.NodeSelector["nvidia.com/gpu.clique"])
			require.Equal(t, "y", envs["UCX_CUDA_IPC_ENABLE_MNNVL"])
			require.Contains(t, main.Args, "--enable-cumem-allocator")
		} else {
			require.NotContains(t, envs, "UCX_CUDA_IPC_ENABLE_MNNVL")
		}
		if role == "frontend" {
			require.Empty(t, template.Spec.ResourceClaims)
			require.Empty(t, template.Spec.NodeSelector)
			require.NotContains(t, envs, "UCX_TLS")
			require.NotContains(t, envs, "FI_PROVIDER")
			require.NotContains(t, template.Annotations, "networking.gke.io/interfaces")
			continue
		}
		require.Equal(t, []string{"python3", "-m", "dynamo.vllm"}, main.Command)
		if tc.paired {
			require.NotContains(t, main.Resources.Limits, corev1.ResourceName("nvidia.com/gpu"))
			require.NotContains(t, main.Resources.Requests, corev1.ResourceName("nvidia.com/gpu"))
		} else {
			require.EqualValues(t, 4, main.Resources.Limits.Name("nvidia.com/gpu", "").Value())
		}
		require.NotEmpty(t, template.Spec.NodeSelector)
		if tc.name == "aws-h100" {
			require.Equal(t, "efa", envs["FI_PROVIDER"])
			require.Contains(t, fmt.Sprint(main.Args), "LIBFABRIC")
		} else {
			require.Equal(t, "rc_x,rc,cuda_copy,cuda_ipc", envs["UCX_TLS"])
			require.Contains(t, fmt.Sprint(main.Args), "UCX")
		}
		switch {
		case tc.class != "":
			workerClaims := template.Spec.ResourceClaims
			if tc.name == gb300NVLink {
				require.Len(t, workerClaims, 2)
				require.Equal(t, tc.channel, *workerClaims[0].ResourceClaimTemplateName)
				require.Contains(t, main.Resources.Claims, corev1.ResourceClaim{Name: workerClaims[0].Name})
				require.Len(t, main.Resources.Claims, 2)
				require.NotContains(t, envs, "NCCL_MNNVL_ENABLE")
				require.Nil(t, main.SecurityContext)
				workerClaims = workerClaims[1:]
			} else {
				require.Len(t, main.Resources.Claims, 1)
			}
			require.Len(t, workerClaims, 1)
			claim := workerClaims[0]
			require.NotNil(t, claim.ResourceClaimTemplateName)
			require.Contains(t, main.Resources.Claims, corev1.ResourceClaim{Name: claim.Name})
			var allocated resourcev1.ResourceClaimTemplate
			require.NoError(t, c.Get(ctx, client.ObjectKey{Namespace: dgd.Namespace, Name: *claim.ResourceClaimTemplateName}, &allocated))
			require.True(t, metav1.IsControlledBy(&allocated, dgd))
			if tc.paired {
				require.Equal(t, []corev1.ResourceClaim{{Name: claim.Name}}, main.Resources.Claims)
				checkPortablePairedClaim(t, allocated.Spec.Spec.Devices, tc.want)
				renderedComponent := &v1beta1.DynamoComponentDeploymentSharedSpec{PodTemplate: &template}
				gpus, err := dynamo.ResolveContainerGPUs(ctx, c, dgd.Namespace, renderedComponent)
				require.NoError(t, err)
				require.EqualValues(t, tc.want, gpus)
				continue
			}
			require.Len(t, allocated.Spec.Spec.Devices.Requests, 1)
			require.Empty(t, allocated.Spec.Spec.Devices.Constraints)
			request := allocated.Spec.Spec.Devices.Requests[0].Exactly
			require.NotNil(t, request)
			require.Equal(t, tc.class, request.DeviceClassName)
			require.EqualValues(t, tc.want, request.Count)
			if tc.class == testDedicatedIBClass {
				require.Len(t, request.Selectors, 1)
				require.NotNil(t, request.Selectors[0].CEL)
				expression := request.Selectors[0].CEL.Expression
				require.Contains(t, expression, "ibs8")
				require.NotContains(t, expression, "excluded")
				t.Logf("DRA selector %s", expression)
			}
		case tc.scalar != "":
			for _, list := range []corev1.ResourceList{main.Resources.Limits, main.Resources.Requests} {
				require.EqualValues(t, tc.want, list.Name(corev1.ResourceName(tc.scalar), "").Value())
			}
		default:
			require.Equal(t, "eth", envs["UCX_IB_ADDR_TYPE"])
			for k := range resources {
				if k == "nvidia.com/gpu" {
					continue
				}
				require.EqualValues(t, 1, main.Resources.Requests.Name(k, "").Value())
				require.EqualValues(t, 1, main.Resources.Limits.Name(k, "").Value())
			}
			require.Contains(t, template.Annotations["networking.gke.io/interfaces"], "rdma-3")
		}
	}
	require.Equal(t, map[string]bool{"frontend": true, "prefill": true, "decode": true}, seen)

	t.Log("Make sure each worker excludes the opposite role only in this graph and namespace")
	for role, peer := range map[string]string{"prefill": "decode", "decode": "prefill"} {
		affinity := pods[role].Spec.Affinity
		require.NotNil(t, affinity)
		require.NotNil(t, affinity.PodAntiAffinity)
		terms := affinity.PodAntiAffinity.RequiredDuringSchedulingIgnoredDuringExecution
		require.Len(t, terms, 1)
		term := terms[0]
		require.Equal(t, corev1.LabelHostname, term.TopologyKey)
		require.Nil(t, term.NamespaceSelector)
		require.Empty(t, term.Namespaces)
		require.Equal(t, &metav1.LabelSelector{MatchLabels: map[string]string{
			consts.KubeLabelDynamoGraphDeploymentName: dgd.Name,
			consts.KubeLabelDynamoComponent:           peer,
		}}, term.LabelSelector)
		selector, err := metav1.LabelSelectorAsSelector(term.LabelSelector)
		require.NoError(t, err)
		require.True(t, selector.Matches(labels.Set(pods[peer].Labels)))
		require.False(t, selector.Matches(labels.Set(pods[role].Labels)))
		require.False(t, selector.Matches(labels.Set(pods["frontend"].Labels)))
		otherGraph := maps.Clone(pods[peer].Labels)
		otherGraph[consts.KubeLabelDynamoGraphDeploymentName] = "other-graph"
		require.False(t, selector.Matches(labels.Set(otherGraph)))
		t.Logf("%s requires separation from %s with labels %s", role, peer, selector)
	}

}

func checkPortablePairedClaim(t *testing.T, claim resourcev1.DeviceClaim, count int) {
	t.Helper()
	t.Log("Inspect the exact GPU and NIC requests in the joint claim")
	require.Len(t, claim.Requests, 2*count)
	requestClasses := map[string]string{}
	classCounts := map[string]int{}
	for _, request := range claim.Requests {
		require.NotEmpty(t, request.Name)
		require.NotContains(t, requestClasses, request.Name)
		require.Empty(t, request.FirstAvailable)
		require.NotNil(t, request.Exactly)
		exact := request.Exactly
		require.Equal(t, resourcev1.DeviceAllocationModeExactCount, exact.AllocationMode)
		require.EqualValues(t, 1, exact.Count)
		requestClasses[request.Name] = exact.DeviceClassName
		classCounts[exact.DeviceClassName]++
		if exact.DeviceClassName == testDedicatedIBClass {
			require.Len(t, exact.Selectors, 1)
			require.NotNil(t, exact.Selectors[0].CEL)
			expression := exact.Selectors[0].CEL.Expression
			require.Contains(t, expression, "ibs1")
			require.Contains(t, expression, "ibs8")
			require.NotContains(t, expression, "excluded")
		}
	}
	require.Equal(t, map[string]int{testGPUClass: count, testDedicatedIBClass: count}, classCounts)

	t.Log("Make sure each constraint pairs one GPU and one NIC on the same PCIe root")
	require.Len(t, claim.Constraints, count)
	unpaired := maps.Clone(requestClasses)
	for _, constraint := range claim.Constraints {
		require.NotNil(t, constraint.MatchAttribute)
		require.Equal(t, testPCIeRoot, string(*constraint.MatchAttribute))
		require.Len(t, constraint.Requests, 2)
		var classes []string
		for _, request := range constraint.Requests {
			require.Contains(t, unpaired, request)
			classes = append(classes, unpaired[request])
			delete(unpaired, request)
		}
		require.ElementsMatch(t, []string{testGPUClass, testDedicatedIBClass}, classes)
	}
	require.Empty(t, unpaired)
}

func installTestComputeDomain(t *testing.T, cfg *rest.Config, c client.Client) {
	t.Helper()
	// Keep the synthetic driver API inside the local controller test.
	require.True(t, strings.HasPrefix(cfg.Host, "https://127.0.0.1:") || strings.HasPrefix(cfg.Host, "https://localhost:"))
	crd := &apiextensions.CustomResourceDefinition{
		Name: "computedomains.resource.nvidia.com",
		Spec: apiextensions.CustomResourceDefinitionSpec{
			Group: "resource.nvidia.com", Scope: apiextensions.NamespaceScoped,
			Names: apiextensions.CustomResourceDefinitionNames{Kind: "ComputeDomain", Plural: "computedomains", Singular: "computedomain"},
			Versions: []apiextensions.CustomResourceDefinitionVersion{{
				Name: "v1beta1", Served: true, Storage: true, Schema: &apiextensions.CustomResourceValidation{
					OpenAPIV3Schema: &apiextensions.JSONSchemaProps{Type: "object", XPreserveUnknownFields: new(true)},
				},
			}},
		},
	}
	options := envtest.CRDInstallOptions{CRDs: []*apiextensions.CustomResourceDefinition{crd}}
	_, err := envtest.InstallCRDs(cfg, options)
	require.NoError(t, err)
	t.Cleanup(func() { require.NoError(t, envtest.UninstallCRDs(cfg, options)) })

	class := &resourcev1.DeviceClass{Name: testChannelClass}
	class.Spec.Selectors = []resourcev1.DeviceSelector{{CEL: &resourcev1.CELDeviceSelector{Expression: `device.driver == "compute-domain.nvidia.com"`}}}
	require.NoError(t, c.Create(t.Context(), class))
	t.Cleanup(func() { require.NoError(t, c.Delete(context.Background(), class)) })
}

// publishTestChannel models NVIDIA channel publication with no global Ready signal.
// t, c and graph must be non-nil.
func publishTestChannel(t *testing.T, c client.Client, graph *v1beta1.DynamoGraphDeployment) string {
	t.Helper()
	ctx := t.Context()
	domains := &unstructured.UnstructuredList{}
	domains.SetAPIVersion("resource.nvidia.com/v1beta1")
	domains.SetKind("ComputeDomainList")
	require.Eventually(t, func() bool {
		return c.List(ctx, domains, client.InNamespace(graph.Namespace)) == nil && len(domains.Items) == 1
	}, 15*time.Second, 100*time.Millisecond)
	domain := &domains.Items[0]
	t.Cleanup(func() { require.NoError(t, c.Delete(context.Background(), domain)) })
	require.True(t, metav1.IsControlledBy(domain, graph))
	nodes, found, err := unstructured.NestedInt64(domain.Object, "spec", "numNodes")
	require.NoError(t, err)
	require.True(t, found)
	require.Zero(t, nodes)
	name, found, err := unstructured.NestedString(domain.Object, "spec", "channel", "resourceClaimTemplate", "name")
	require.NoError(t, err)
	require.True(t, found)
	t.Logf("Operator created ComputeDomain %s with numNodes=%d for %s", domain.GetName(), nodes, graph.Name)

	// Bind the claim to the real UID assigned by the isolated API server.
	channel := &resourcev1.ResourceClaimTemplate{Name: name, Namespace: graph.Namespace}
	channel.Spec.Spec.Devices.Requests = []resourcev1.DeviceRequest{{Name: "channel", Exactly: &resourcev1.ExactDeviceRequest{DeviceClassName: testChannelClass, Count: 1, AllocationMode: resourcev1.DeviceAllocationModeExactCount}}}
	channel.Spec.Spec.Devices.Config = []resourcev1.DeviceClaimConfiguration{{
		Requests: []string{"channel"},
		Opaque: &resourcev1.OpaqueDeviceConfiguration{
			Driver:     "compute-domain.nvidia.com",
			Parameters: runtime.RawExtension{Raw: fmt.Appendf(nil, `{"kind":"ComputeDomainChannelConfig","apiVersion":"resource.nvidia.com/v1beta1","domainID":%q,"allocationMode":"Single"}`, domain.GetUID())},
		},
	}}
	require.NoError(t, c.Create(t.Context(), channel))
	t.Cleanup(func() { require.NoError(t, c.Delete(context.Background(), channel)) })
	return name
}
