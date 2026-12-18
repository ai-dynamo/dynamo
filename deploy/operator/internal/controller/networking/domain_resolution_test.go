// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package networking

import (
	"fmt"
	"os"
	"slices"
	"strings"
	"testing"

	config "github.com/ai-dynamo/dynamo/deploy/operator/api/config/v1alpha1"
	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo"
	"github.com/stretchr/testify/require"
	corev1 "k8s.io/api/core/v1"
	resourcev1 "k8s.io/api/resource/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/utils/ptr"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"
	"sigs.k8s.io/yaml"
)

const (
	resolverClique = "nvidia.com/gpu.clique"
	resolverRack   = "83dd3189-b88d-436d-9673-7bbc30ebd674.1"
	resolverDomain = "ready-domain"
	resolverRCT    = "ready-domain-channel"
)

func TestResolveComputeDomainAcrossFabrics(t *testing.T) {
	for _, tc := range []struct {
		name       string
		pool       string
		nvlink     bool
		pinClique  bool
		wantRDMA   int64
		wantIBAddr string
		wantError  string
	}{
		{name: "AWS GB300 with NVLink", pool: "roce", nvlink: true, pinClique: true, wantRDMA: 1, wantIBAddr: "eth"},
		{name: "AWS GB300 with RDMA KV", pool: "roce", pinClique: true, wantRDMA: 8, wantIBAddr: "eth"},
		{name: "GKE GB200 with NVLink and named RoCE networks", pool: "gke", nvlink: true, pinClique: true, wantRDMA: 4, wantIBAddr: "eth"},
		{name: "simulated Rubin with NVLink and shared IB", pool: "rubin", nvlink: true, pinClique: true, wantRDMA: 1, wantIBAddr: "auto"},
		{name: "domain without hard clique placement", pool: "roce", nvlink: true, wantError: "pinned to the same nvidia.com/gpu.clique"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Log("Load the same portable DGD before adding only storage identity")
			graph := readResolverSample(t)
			authored := graph.DeepCopy()
			c, profile := domainResolverFixture(t, graph.Namespace, tc.pool, tc.nvlink, tc.pinClique)

			t.Log("Resolve the graph against the simulated pool and existing domain")
			r := Reconciler{Reader: c, Writer: c, Profiles: []config.NetworkProfile{profile}, DRA: true, Auto: true}
			rendered, summary, err := r.Reconcile(t.Context(), graph)
			require.Equal(t, authored, graph)
			if tc.wantError != "" {
				require.ErrorContains(t, err, tc.wantError)
				require.Nil(t, rendered)
				var templates resourcev1.ResourceClaimTemplateList
				require.NoError(t, c.List(t.Context(), &templates))
				require.Len(t, templates.Items, 1, "the only template is the pre-existing ComputeDomain channel")
				return
			}
			require.NoError(t, err)
			require.Equal(t, authored.Spec.Components[0], rendered.Spec.Components[0], "frontend")

			t.Log("Make sure both workers retain RDMA and opt in to CUDA IPC only when the domain is verified")
			for i := 1; i < len(rendered.Spec.Components); i++ {
				worker := &rendered.Spec.Components[i]
				main := dynamo.GetMainContainer(worker)
				wantMain := dynamo.GetMainContainer(&authored.Spec.Components[i])
				require.Equal(t, wantMain.Command, main.Command)
				require.GreaterOrEqual(t, len(main.Args), len(wantMain.Args))
				require.Equal(t, wantMain.Args, main.Args[:len(wantMain.Args)])
				require.Equal(t, resolverRack, worker.PodTemplate.Spec.NodeSelector[resolverClique])
				require.Contains(t, summary, fmt.Sprintf("%s=%d", worker.ComponentName, tc.wantRDMA))
				require.Contains(t, main.Env, corev1.EnvVar{Name: "UCX_IB_ADDR_TYPE", Value: tc.wantIBAddr})
				require.Contains(t, main.Env, corev1.EnvVar{Name: "UCX_TLS", Value: "rc_x,rc,cuda_copy,cuda_ipc"})
				raw, _, err := runtimeFlag(slices.Concat(main.Command, main.Args), kvTransferConfigFlag)
				require.NoError(t, err)
				require.Contains(t, raw, `"kv_connector":"NixlConnector"`)
				require.Contains(t, raw, `"backends":["UCX"]`)
				if tc.nvlink {
					require.Contains(t, main.Args, enableCuMemFlag)
					require.Contains(t, main.Env, corev1.EnvVar{Name: mnnvlEnv, Value: "y"})
					require.False(t, slices.ContainsFunc(main.Env, func(env corev1.EnvVar) bool {
						return strings.HasPrefix(env.Name, "NCCL_")
					}))
					require.Equal(t, computeDomainClass, workerClaim(t, c, graph.Namespace, worker, computeDomainClaimAlias).DeviceClassName)
				} else {
					require.NotContains(t, main.Args, enableCuMemFlag)
					require.False(t, slices.ContainsFunc(main.Env, func(env corev1.EnvVar) bool {
						return env.Name == mnnvlEnv || env.Name == "NCCL_MNNVL_ENABLE"
					}))
				}
				switch tc.pool {
				case "roce":
					req := workerClaim(t, c, graph.Namespace, worker, claimName)
					require.Equal(t, awsRoCEClass, req.DeviceClassName)
					require.Equal(t, tc.wantRDMA, req.Count)
				case "gke":
					require.Equal(t, "eth0", worker.PodTemplate.Annotations[defaultInterface])
					require.JSONEq(t, `[{"interfaceName":"eth0","network":"default"},{"interfaceName":"rdma0","network":"rdma-0"},{"interfaceName":"rdma1","network":"rdma-1"},{"interfaceName":"rdma2","network":"rdma-2"},{"interfaceName":"rdma3","network":"rdma-3"}]`,
						worker.PodTemplate.Annotations[interfaces])
					require.Contains(t, main.Env, corev1.EnvVar{Name: "UCX_IB_GID_INDEX", Value: "3"})
					for _, name := range profile.Networks {
						key := corev1.ResourceName(gke + name)
						for _, resources := range []corev1.ResourceList{main.Resources.Limits, main.Resources.Requests} {
							require.EqualValues(t, 1, resources.Name(key, "").Value())
							require.EqualValues(t, 1, resources.Name(key+".IP", "").Value())
						}
					}
				case "rubin":
					require.EqualValues(t, tc.wantRDMA, main.Resources.Requests.Name(sharedIB, "").Value())
					require.EqualValues(t, tc.wantRDMA, main.Resources.Limits.Name(sharedIB, "").Value())
					require.Equal(t, profile.WorkerImage, main.Image)
				}
			}
		})
	}
}

func TestResolveMultinodeCollectiveComputeDomain(t *testing.T) {
	for _, nvlink := range []bool{false, true} {
		t.Run(fmt.Sprintf("domain=%t", nvlink), func(t *testing.T) {
			t.Log("Declare a two-node expert-parallel worker with implicit role templates")
			graph := readResolverSample(t)
			worker := &graph.Spec.Components[1]
			worker.ComponentType, worker.ComponentName = v1beta1.ComponentTypeWorker, "experts"
			worker.Multinode = &v1beta1.MultinodeSpec{NodeCount: 2}
			main := dynamo.GetMainContainer(worker)
			main.Args = []string{"--model", "Qwen/Qwen3-30B-A3B", "--enable-expert-parallel",
				"--tensor-parallel-size", "4", "--data-parallel-size", "2", "--data-parallel-size-local", "1"}
			graph.Spec.Components = graph.Spec.Components[:2]
			authored := graph.DeepCopy()
			c, profile := domainResolverFixture(t, graph.Namespace, "roce", nvlink, true)

			t.Log("Keep the worker command, parallelism, UCX environment, and eight RDMA NICs")
			r := Reconciler{Reader: c, Writer: c, Profiles: []config.NetworkProfile{profile}, DRA: true, Auto: true}
			rendered, _, err := r.Reconcile(t.Context(), graph)
			require.NoError(t, err)
			require.Equal(t, authored, graph)
			require.Equal(t, authored.Spec.Components[0], rendered.Spec.Components[0])
			renderedWorker := &rendered.Spec.Components[1]
			got := dynamo.GetMainContainer(renderedWorker)
			require.Equal(t, main.Command, got.Command)
			require.Equal(t, main.Args, got.Args)
			require.EqualValues(t, 2, renderedWorker.GetNumberOfNodes())
			require.EqualValues(t, 8, workerClaim(t, c, graph.Namespace, renderedWorker, claimName).Count)
			require.False(t, slices.ContainsFunc(got.Env, func(env corev1.EnvVar) bool {
				return strings.HasPrefix(env.Name, "UCX_")
			}))
			if nvlink {
				require.Contains(t, got.Env, corev1.EnvVar{Name: "NCCL_MNNVL_ENABLE", Value: "2"})
				require.Contains(t, got.Env, corev1.EnvVar{Name: "NCCL_CUMEM_ENABLE", Value: "1"})
				require.Equal(t, computeDomainClass, workerClaim(t, c, graph.Namespace, renderedWorker, computeDomainClaimAlias).DeviceClassName)
			} else {
				require.Equal(t, main.Env, got.Env)
				require.Len(t, renderedWorker.PodTemplate.Spec.ResourceClaims, 1)
			}
		})
	}
}

func TestResolveRDMAKVAndNVLinkDecodeCollectives(t *testing.T) {
	t.Log("Give only the two-node expert-parallel decode group a channel and clique selector")
	graph := readResolverSample(t)
	decode := &graph.Spec.Components[2]
	decode.Multinode = &v1beta1.MultinodeSpec{NodeCount: 2}
	decode.PodTemplate.Spec.NodeSelector = map[string]string{resolverClique: resolverRack}
	decode.PodTemplate.Spec.ResourceClaims = []corev1.PodResourceClaim{
		{Name: computeDomainClaimAlias, ResourceClaimTemplateName: ptr.To(resolverRCT)},
	}
	main := dynamo.GetMainContainer(decode)
	main.Resources.Claims = []corev1.ResourceClaim{{Name: computeDomainClaimAlias}}
	main.Args = append(main.Args, "--enable-expert-parallel", "--data-parallel-size", "2", "--data-parallel-size-local", "1")
	authored := graph.DeepCopy()
	c, profile := domainResolverFixture(t, graph.Namespace, "roce", false, false)

	t.Log("Resolve RDMA for prefill to decode and verify NVLink eligibility within decode")
	r := Reconciler{Reader: c, Writer: c, Profiles: []config.NetworkProfile{profile}, DRA: true, Auto: true}
	rendered, summary, err := r.Reconcile(t.Context(), graph)
	require.NoError(t, err)
	require.Equal(t, authored, graph)
	require.Equal(t, authored.Spec.Components[0], rendered.Spec.Components[0])
	require.Contains(t, summary, "KV=ucx-roce")
	require.Contains(t, summary, "decode collectives=NCCL auto (NVLink eligible)")

	t.Log("Retain eight RoCE NICs per worker, with no change to the KV memory allocator")
	for i := 1; i < len(rendered.Spec.Components); i++ {
		worker := &rendered.Spec.Components[i]
		got := dynamo.GetMainContainer(worker)
		want := dynamo.GetMainContainer(&authored.Spec.Components[i])
		require.Equal(t, want.Command, got.Command)
		require.GreaterOrEqual(t, len(got.Args), len(want.Args))
		require.Equal(t, want.Args, got.Args[:len(want.Args)])
		require.NotContains(t, got.Args, enableCuMemFlag)
		require.EqualValues(t, 8, workerClaim(t, c, graph.Namespace, worker, claimName).Count)
		require.False(t, slices.ContainsFunc(got.Env, func(env corev1.EnvVar) bool {
			return env.Name == mnnvlEnv
		}))
		if worker.ComponentType == v1beta1.ComponentTypeDecode {
			require.Contains(t, got.Env, corev1.EnvVar{Name: "NCCL_MNNVL_ENABLE", Value: "2"})
			require.Equal(t, computeDomainClass, workerClaim(t, c, graph.Namespace, worker, computeDomainClaimAlias).DeviceClassName)
		} else {
			require.False(t, slices.ContainsFunc(got.Env, func(env corev1.EnvVar) bool {
				return env.Name == "NCCL_MNNVL_ENABLE"
			}))
		}
	}
}

func readResolverSample(t *testing.T) *v1beta1.DynamoGraphDeployment {
	t.Helper()
	data, err := os.ReadFile("../../../../../recipes/qwen3-0.6b/vllm/disagg/dgd-high-speed.yaml")
	require.NoError(t, err)
	var graph v1beta1.DynamoGraphDeployment
	require.NoError(t, yaml.UnmarshalStrict(data, &graph))
	graph.UID, graph.Namespace = "test-graph", "default"
	return &graph
}

func workerClaim(t *testing.T, c client.Reader, namespace string, worker *v1beta1.DynamoComponentDeploymentSharedSpec, alias string) *resourcev1.ExactDeviceRequest {
	t.Helper()
	claim := &resourcev1.ResourceClaimTemplate{}
	pod := &worker.PodTemplate.Spec
	i := slices.IndexFunc(pod.ResourceClaims, func(claim corev1.PodResourceClaim) bool { return claim.Name == alias })
	require.GreaterOrEqual(t, i, 0)
	require.Contains(t, dynamo.GetMainContainer(worker).Resources.Claims, corev1.ResourceClaim{Name: alias})
	ref := pod.ResourceClaims[i].ResourceClaimTemplateName
	require.NotNil(t, ref)
	require.NoError(t, c.Get(t.Context(), client.ObjectKey{Namespace: namespace, Name: *ref}, claim))
	require.Len(t, claim.Spec.Spec.Devices.Requests, 1)
	req := claim.Spec.Spec.Devices.Requests[0].Exactly
	require.NotNil(t, req)
	return req
}

func domainResolverFixture(t *testing.T, namespace, pool string, nvlink, pinClique bool) (client.Client, config.NetworkProfile) {
	t.Helper()
	profile := config.NetworkProfile{
		Name: pool, ClassName: "high-speed", Transport: "ucx-roce",
		NodeSelector: map[string]string{testPoolLabel: pool},
	}
	if nvlink {
		profile.ComputeDomainName = resolverDomain
	}
	if pinClique {
		profile.NodeSelector[resolverClique] = resolverRack
	}

	// Use a complete pair of GPU nodes with the same fabric capacity.
	var objects []client.Object
	switch pool {
	case "roce":
		objects = testNetworkPoolObjects("roce")
		profile.DeviceClassName, profile.Driver = awsRoCEClass, awsDriver
	case "gke":
		objects = testNetworkPoolObjects("missing-gke-ip")
		node := objects[0].(*corev1.Node)
		node.Labels[testPoolLabel] = pool
		node.Status.Allocatable[gke+"rdma-2.IP"] = resource.MustParse("1")
		profile.Networks = []string{"rdma-0", "rdma-1", "rdma-2", "rdma-3"}
		profile.GIDIndex = ptr.To(int32(3))
	case "rubin":
		node := &corev1.Node{
			ObjectMeta: metav1.ObjectMeta{Name: "rubin", Labels: map[string]string{testPoolLabel: "rubin", product: "NVIDIA-Rubin"}},
			Status: corev1.NodeStatus{Allocatable: corev1.ResourceList{
				gpu: resource.MustParse("4"), sharedIB: resource.MustParse("63"),
			}},
		}
		objects = []client.Object{node}
		profile.Transport, profile.ResourceName = "ucx-ib", sharedIB
		// This simulated profile exercises alias substitution without claiming image compatibility.
		profile.WorkerImage = "nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.8.1"
	default:
		t.Fatalf("unsupported test pool %s", pool)
	}

	// Give the second node its own pool when RDMA devices use DRA.
	for _, obj := range slices.Clone(objects) {
		switch item := obj.(type) {
		case *corev1.Node:
			item.Labels[resolverClique] = resolverRack
			second := item.DeepCopy()
			second.Name += "-2"
			objects = append(objects, second)
		case *resourcev1.ResourceSlice:
			second := item.DeepCopy()
			second.Name += "-2"
			second.Spec.Pool.Name += "-2"
			second.Spec.NodeName = ptr.To(*item.Spec.NodeName + "-2")
			objects = append(objects, second)
		}
	}

	// Model the original driver-created channel and the existing Ready domain.
	objects = append(objects,
		&unstructured.Unstructured{Object: map[string]any{
			"apiVersion": computeDomainAPIVersion,
			"kind":       computeDomainKind,
			"metadata":   map[string]any{"name": resolverDomain, "uid": "rack-domain", "namespace": namespace},
			"spec":       map[string]any{"channel": map[string]any{"resourceClaimTemplate": map[string]any{"name": resolverRCT}}},
			"status":     map[string]any{"status": "Ready"},
		}},
		&resourcev1.ResourceClaimTemplate{
			ObjectMeta: metav1.ObjectMeta{Name: resolverRCT, Namespace: namespace},
			Spec: resourcev1.ResourceClaimTemplateSpec{Spec: resourcev1.ResourceClaimSpec{Devices: resourcev1.DeviceClaim{
				Requests: []resourcev1.DeviceRequest{{Name: "channel", Exactly: &resourcev1.ExactDeviceRequest{DeviceClassName: computeDomainClass}}},
				Config: []resourcev1.DeviceClaimConfiguration{{
					Requests: []string{"channel"},
					DeviceConfiguration: resourcev1.DeviceConfiguration{Opaque: &resourcev1.OpaqueDeviceConfiguration{
						Driver: computeDomainDriver,
						Parameters: runtime.RawExtension{Raw: []byte(
							`{"kind":"ComputeDomainChannelConfig","apiVersion":"resource.nvidia.com/v1beta1","domainID":"rack-domain","allocationMode":"Single"}`,
						)},
					}},
				}},
			}}},
		},
	)
	scheme := runtime.NewScheme()
	require.NoError(t, corev1.AddToScheme(scheme))
	require.NoError(t, resourcev1.AddToScheme(scheme))
	return fake.NewClientBuilder().WithScheme(scheme).WithObjects(objects...).Build(), profile
}

func TestResolveIndependentKVAndCollectives(t *testing.T) {
	for _, tc := range []struct {
		name, nccl, ucx, mode string
		wantNICs              int64
	}{
		{name: "NCCL disabled with NVLink KV", nccl: "0", ucx: "y", mode: "NCCL NVLink disabled", wantNICs: 1},
		{name: "NVLink KV disabled with NCCL auto", nccl: "2", ucx: "n", mode: "NCCL auto", wantNICs: 8},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Log("Give a two-node decode group its own NCCL policy on a shared KV domain")
			graph := readResolverSample(t)
			decode := &graph.Spec.Components[2]
			decode.Multinode = &v1beta1.MultinodeSpec{NodeCount: 2}
			main := dynamo.GetMainContainer(decode)
			main.Env = []corev1.EnvVar{{Name: "NCCL_MNNVL_ENABLE", Value: tc.nccl}}
			graph.Spec.Env = []corev1.EnvVar{{Name: mnnvlEnv, Value: tc.ucx}}
			c, profile := domainResolverFixture(t, graph.Namespace, "roce", true, true)
			r := Reconciler{Reader: c, Writer: c, Profiles: []config.NetworkProfile{profile}, DRA: true}

			t.Log("Size RoCE only from the KV decision and respect the independent collective policy")
			rendered, summary, err := r.Reconcile(t.Context(), graph)
			require.NoError(t, err)
			require.Contains(t, summary, "decode collectives="+tc.mode)
			for i := 1; i <= 2; i++ {
				worker := &rendered.Spec.Components[i]
				require.Equal(t, tc.wantNICs, workerClaim(t, c, graph.Namespace, worker, claimName).Count)
				got := dynamo.GetMainContainer(worker)
				require.Equal(t, tc.ucx == "y", slices.Contains(got.Args, enableCuMemFlag))
				if i == 2 {
					require.Contains(t, got.Env, main.Env[0])
				}
			}
		})
	}
}

func TestResolvePendingDomain(t *testing.T) {
	t.Log("A fixed two-node domain needs both workers to submit their claims before it becomes Ready")
	graph := readResolverSample(t)
	c, profile := domainResolverFixture(t, graph.Namespace, "roce", true, true)
	r := Reconciler{Reader: c, Writer: c, Profiles: []config.NetworkProfile{profile}, DRA: true}
	domain := &unstructured.Unstructured{}
	domain.SetAPIVersion(computeDomainAPIVersion)
	domain.SetKind(computeDomainKind)
	require.NoError(t, c.Get(t.Context(), client.ObjectKey{Name: resolverDomain, Namespace: graph.Namespace}, domain))
	require.NoError(t, unstructured.SetNestedField(domain.Object, int64(2), "spec", "numNodes"))

	for _, status := range []string{"NotReady", "Ready"} {
		t.Logf("Mount the same channel and recompute KV allocation at status %s", status)
		require.NoError(t, unstructured.SetNestedField(domain.Object, status, "status", "status"))
		require.NoError(t, c.Update(t.Context(), domain))
		rendered, summary, err := r.Reconcile(t.Context(), graph)
		require.NoError(t, err)
		want := int64(8)
		if status == "Ready" {
			want = 1
			require.Contains(t, summary, "KV=NVLink eligible")
		} else {
			require.Contains(t, summary, "ComputeDomain "+resolverDomain+" pending")
		}
		for i := 1; i <= 2; i++ {
			worker := &rendered.Spec.Components[i]
			require.Equal(t, computeDomainClass, workerClaim(t, c, graph.Namespace, worker, computeDomainClaimAlias).DeviceClassName)
			require.Equal(t, want, workerClaim(t, c, graph.Namespace, worker, claimName).Count)
			main := dynamo.GetMainContainer(worker)
			require.Equal(t, status == "Ready", slices.Contains(main.Args, enableCuMemFlag))
			require.Equal(t, status == "Ready", slices.Contains(main.Env, corev1.EnvVar{Name: mnnvlEnv, Value: "y"}))
		}
	}
}

func TestResolveInvalidNVLinkEvidence(t *testing.T) {
	for _, tc := range []struct {
		name, pool, want string
	}{
		{"different worker domains", "roce", "all workers must mount the same ComputeDomain"},
		{"IMEX without hard clique", "rubin", "requires one nvidia.com/gpu.clique"},
		{"IMEX with a DRA channel", "rubin", "without a ComputeDomain"},
		{"Rubin missing a runtime", "rubin", "configure a pinned NVIDIA"},
		{"Rubin malformed image path", "rubin", "configure a pinned NVIDIA"},
		{"Rubin using standard image", "rubin", "default runtime is unverified"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Log("Start with the portable sample and a pool with RDMA access")
			graph := readResolverSample(t)
			c, profile := domainResolverFixture(t, graph.Namespace, tc.pool, false, true)
			switch tc.name {
			case "different worker domains":
				_, err := applyDomain(t.Context(), c, graph, resolverDomain)
				require.NoError(t, err)
				other := &resourcev1.ResourceClaimTemplate{}
				require.NoError(t, c.Get(t.Context(), client.ObjectKey{Namespace: graph.Namespace, Name: resolverRCT}, other))
				other.Name, other.ResourceVersion = "other-channel", ""
				other.Spec.Spec.Devices.Config[0].Opaque.Parameters.Raw = []byte(`{"kind":"ComputeDomainChannelConfig","apiVersion":"resource.nvidia.com/v1beta1","domainID":"other-uid","allocationMode":"Single"}`)
				require.NoError(t, c.Create(t.Context(), other))
				graph.Spec.Components[2].PodTemplate.Spec.ResourceClaims[0].ResourceClaimTemplateName = &other.Name
			case "IMEX without hard clique":
				profile.VerifiedIMEX = true
				delete(profile.NodeSelector, resolverClique)
			case "IMEX with a DRA channel":
				profile.VerifiedIMEX = true
				profile.ComputeDomainName = resolverDomain
			case "Rubin missing a runtime":
				profile.WorkerImage = ""
			case "Rubin malformed image path":
				profile.WorkerImage = "nvcr.io/nvidia/ai-dynamo/vllm-runtime:other/repo:1.8.1"
			case "Rubin using standard image":
				profile.WorkerImage = standardRuntime
			}

			t.Log("Reject the contradictory evidence before creating any network template")
			r := Reconciler{Reader: c, Writer: c, Profiles: []config.NetworkProfile{profile}, DRA: tc.pool == "roce"}
			rendered, _, err := r.Reconcile(t.Context(), graph)
			require.ErrorContains(t, err, tc.want)
			require.Nil(t, rendered)
			var templates resourcev1.ResourceClaimTemplateList
			require.NoError(t, c.List(t.Context(), &templates))
			for _, tmpl := range templates.Items {
				require.Equal(t, computeDomainClass, tmpl.Spec.Spec.Devices.Requests[0].Exactly.DeviceClassName)
			}
		})
	}
}
