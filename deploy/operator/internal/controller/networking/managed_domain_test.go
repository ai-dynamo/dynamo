// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package networking

import (
	"fmt"
	"slices"
	"testing"

	config "github.com/ai-dynamo/dynamo/deploy/operator/api/config/v1alpha1"
	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo"
	"github.com/stretchr/testify/require"
	corev1 "k8s.io/api/core/v1"
	resourcev1 "k8s.io/api/resource/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/runtime"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"
)

func TestReconcileManagedComputeDomainLifecycle(t *testing.T) {
	t.Log("Start with the portable graph and a RoCE profile that can create a domain")
	graph := readResolverSample(t)
	authored := graph.DeepCopy()
	c, reconciler := managedDomainFixture(t)
	domains := &unstructured.UnstructuredList{}
	domains.SetAPIVersion(computeDomainAPIVersion)
	domains.SetKind(computeDomainKind + "List")

	t.Log("Create one elastic domain owned by the graph and wait for the driver to publish its channel")
	rendered, _, err := reconciler.Reconcile(t.Context(), graph)
	require.ErrorIs(t, err, ErrDomainPending)
	require.Nil(t, rendered)
	require.NoError(t, c.List(t.Context(), domains, client.InNamespace(graph.Namespace)))
	require.Len(t, domains.Items, 1)
	domain := &domains.Items[0]
	owner := metav1.GetControllerOf(domain)
	require.NotNil(t, owner)
	require.Equal(t, graph.UID, owner.UID)
	require.Equal(t, graph.Name, owner.Name)
	require.Equal(t, graph.APIVersion, owner.APIVersion)
	require.Equal(t, graph.Kind, owner.Kind)
	nodes, found, err := unstructured.NestedInt64(domain.Object, "spec", "numNodes")
	require.NoError(t, err)
	require.True(t, found)
	require.Zero(t, nodes)
	allocationMode, found, err := unstructured.NestedString(domain.Object, "spec", "channel", "allocationMode")
	require.NoError(t, err)
	require.True(t, found)
	require.Equal(t, "Single", allocationMode)
	channel, found, err := unstructured.NestedString(domain.Object, "spec", "channel", "resourceClaimTemplate", "name")
	require.NoError(t, err)
	require.True(t, found)
	require.NotEmpty(t, channel)
	require.Equal(t, authored, graph)

	t.Log("Simulate the API assigning a domain UID and the NVIDIA driver publishing its channel")
	domain.SetUID("test-managed-domain")
	require.NoError(t, c.Update(t.Context(), domain))
	template := &resourcev1.ResourceClaimTemplate{
		Name: channel, Namespace: graph.Namespace,
		Finalizers: []string{"resource.nvidia.com/computeDomain"},
		Labels: map[string]string{
			"resource.nvidia.com/computeDomain":       string(domain.GetUID()),
			"resource.nvidia.com/computeDomainTarget": "Workload",
		},
		Spec: resourcev1.ResourceClaimTemplateSpec{Spec: resourcev1.ResourceClaimSpec{Devices: resourcev1.DeviceClaim{
			Requests: []resourcev1.DeviceRequest{{Name: "channel", Exactly: &resourcev1.ExactDeviceRequest{
				DeviceClassName: computeDomainClass, Count: 1,
			}}},
			Config: []resourcev1.DeviceClaimConfiguration{{
				Requests: []string{"channel"},
				Opaque:   &resourcev1.OpaqueDeviceConfiguration{Driver: computeDomainDriver},
			}},
		}}},
	}

	t.Log("Reject a template whose channel configuration points to a different domain UID")
	params := &template.Spec.Spec.Devices.Config[0].Opaque.Parameters
	const channelConfig = `{"kind":"ComputeDomainChannelConfig","apiVersion":%q,"domainID":%q,"allocationMode":"Single"}`
	params.Raw = fmt.Appendf(nil, channelConfig, computeDomainAPIVersion, "stale-domain")
	require.NoError(t, c.Create(t.Context(), template))
	rendered, _, err = reconciler.Reconcile(t.Context(), graph)
	require.Error(t, err)
	require.NotErrorIs(t, err, ErrDomainPending)
	require.Nil(t, rendered)
	var templates resourcev1.ResourceClaimTemplateList
	require.NoError(t, c.List(t.Context(), &templates, client.InNamespace(graph.Namespace)))
	require.Len(t, templates.Items, 1, "mismatched channel must prevent network template creation")

	t.Log("Mount the driver's channel and enable NVLink without waiting for global domain readiness")
	params.Raw = fmt.Appendf(nil, channelConfig, computeDomainAPIVersion, domain.GetUID())
	require.NoError(t, c.Update(t.Context(), template))
	require.NoError(t, unstructured.SetNestedField(domain.Object, "NotReady", "status", "status"))
	require.NoError(t, c.Update(t.Context(), domain))
	rendered, _, err = reconciler.Reconcile(t.Context(), graph)
	require.NoError(t, err)
	require.Equal(t, authored, graph)
	require.Equal(t, authored.Spec.Components[0], rendered.Spec.Components[0])
	for i := range rendered.Spec.Components {
		worker := &rendered.Spec.Components[i]
		if worker.ComponentType == v1beta1.ComponentTypeFrontend {
			continue
		}
		require.Contains(t, worker.PodTemplate.Spec.ResourceClaims, corev1.PodResourceClaim{
			Name: computeDomainClaimAlias, ResourceClaimTemplateName: &channel,
		})
		require.Equal(t, resolverRack, worker.PodTemplate.Spec.NodeSelector[resolverClique])
		require.Equal(t, computeDomainClass, workerClaim(t, c, graph.Namespace, worker, computeDomainClaimAlias).DeviceClassName)
		require.EqualValues(t, 1, workerClaim(t, c, graph.Namespace, worker, claimName).Count)
		main := dynamo.GetMainContainer(worker)
		require.Contains(t, main.Args, enableCuMemFlag)
		require.Contains(t, main.Env, corev1.EnvVar{Name: mnnvlEnv, Value: "y"})
	}

	t.Log("A domain status update must leave the rendered workload identical")
	initial := rendered
	require.NoError(t, unstructured.SetNestedField(domain.Object, "Ready", "status", "status"))
	require.NoError(t, c.Update(t.Context(), domain))
	rendered, _, err = reconciler.Reconcile(t.Context(), graph)
	require.NoError(t, err)
	require.Equal(t, initial, rendered)

	t.Log("Keep the existing domain and channel when decode scales up and back down")
	originalDomain := domain.DeepCopy()
	decodeIndex := slices.IndexFunc(graph.Spec.Components, func(component v1beta1.DynamoComponentDeploymentSharedSpec) bool {
		return component.ComponentType == v1beta1.ComponentTypeDecode
	})
	require.GreaterOrEqual(t, decodeIndex, 0)
	for _, replicas := range []int32{2, 1} {
		t.Logf("Reconcile %d decode replicas with the same elastic domain", replicas)
		graph.Spec.Components[decodeIndex].Replicas = new(replicas)
		expected := graph.DeepCopy()
		rendered, _, err = reconciler.Reconcile(t.Context(), graph)
		require.NoError(t, err)
		require.Equal(t, expected, graph)
		require.Equal(t, &replicas, rendered.Spec.Components[decodeIndex].Replicas)
		require.Contains(t, rendered.Spec.Components[decodeIndex].PodTemplate.Spec.ResourceClaims, corev1.PodResourceClaim{
			Name: computeDomainClaimAlias, ResourceClaimTemplateName: &channel,
		})
		require.NoError(t, c.List(t.Context(), domains, client.InNamespace(graph.Namespace)))
		require.Equal(t, []unstructured.Unstructured{*originalDomain}, domains.Items)
	}
}

func TestReconcileManagedComputeDomainRejectsForeignOwner(t *testing.T) {
	t.Log("Discover the name Dynamo allocates to the graph's domain")
	graph := readResolverSample(t)
	c, reconciler := managedDomainFixture(t)
	_, _, err := reconciler.Reconcile(t.Context(), graph)
	require.ErrorIs(t, err, ErrDomainPending)
	domains := &unstructured.UnstructuredList{}
	domains.SetAPIVersion(computeDomainAPIVersion)
	domains.SetKind(computeDomainKind + "List")
	require.NoError(t, c.List(t.Context(), domains, client.InNamespace(graph.Namespace)))
	require.Len(t, domains.Items, 1)
	domain := domains.Items[0].DeepCopy()

	t.Log("Simulate an existing domain with the same generated name and a different owner UID")
	owners := domain.GetOwnerReferences()
	require.Len(t, owners, 1)
	owners[0].UID = "foreign-deployment"
	domain.SetOwnerReferences(owners)
	domain.SetUID("test-foreign-domain")
	require.NoError(t, c.Update(t.Context(), domain))

	t.Log("Reject the collision without updating the existing domain or writing claims")
	rendered, _, err := reconciler.Reconcile(t.Context(), graph)
	require.Error(t, err)
	require.NotErrorIs(t, err, ErrDomainPending)
	require.Nil(t, rendered)
	require.NoError(t, c.List(t.Context(), domains, client.InNamespace(graph.Namespace)))
	require.Equal(t, []unstructured.Unstructured{*domain}, domains.Items)
	var claims resourcev1.ResourceClaimTemplateList
	require.NoError(t, c.List(t.Context(), &claims, client.InNamespace(graph.Namespace)))
	require.Empty(t, claims.Items)
}

func TestReconcileManagedComputeDomainBuiltInProfile(t *testing.T) {
	t.Log("Discover a GB300 clique and ComputeDomain channel class with no administrator profile")
	graph := readResolverSample(t)
	authored := graph.DeepCopy()
	c, reconciler := managedDomainFixture(t)
	reconciler.Profiles = nil
	channelClass := &resourcev1.DeviceClass{
		Name: computeDomainClass,
		Spec: resourcev1.DeviceClassSpec{Selectors: []resourcev1.DeviceSelector{{CEL: &resourcev1.CELDeviceSelector{
			Expression: `device.driver == 'compute-domain.nvidia.com' && device.attributes['compute-domain.nvidia.com'].type == 'channel' && device.attributes['compute-domain.nvidia.com'].id == 0`,
		}}}},
	}
	require.NoError(t, c.Create(t.Context(), channelClass))

	t.Log("Record the detected clique on one new domain and leave the recipe intact")
	rendered, _, err := reconciler.Reconcile(t.Context(), graph)
	require.ErrorIs(t, err, ErrDomainPending)
	require.Nil(t, rendered)
	require.Equal(t, authored, graph)
	domains := &unstructured.UnstructuredList{}
	domains.SetAPIVersion(computeDomainAPIVersion)
	domains.SetKind(computeDomainKind + "List")
	require.NoError(t, c.List(t.Context(), domains, client.InNamespace(graph.Namespace)))
	require.Len(t, domains.Items, 1)
	require.Equal(t, resolverRack, domains.Items[0].GetAnnotations()[domainClique])
}

func TestReconcileManagedComputeDomainRejectsConflictingProfiles(t *testing.T) {
	for _, tc := range []struct {
		name           string
		computeDomain  string
		verifiedIMEX   bool
		pinnedToClique bool
	}{
		{name: "administrator-provided domain", computeDomain: resolverDomain, pinnedToClique: true},
		{name: "pre-existing IMEX", verifiedIMEX: true, pinnedToClique: true},
		{name: "unknown clique"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Log("Combine managed domain creation with contradictory profile settings")
			graph := readResolverSample(t)
			c, reconciler := managedDomainFixture(t)
			profile := &reconciler.Profiles[0]
			profile.ComputeDomainName = tc.computeDomain
			profile.VerifiedIMEX = tc.verifiedIMEX
			if !tc.pinnedToClique {
				delete(profile.NodeSelector, resolverClique)
			}

			t.Log("Reject the profile before creating a domain")
			rendered, _, err := reconciler.Reconcile(t.Context(), graph)
			require.Error(t, err)
			require.NotErrorIs(t, err, ErrDomainPending)
			require.Nil(t, rendered)
			domains := &unstructured.UnstructuredList{}
			domains.SetAPIVersion(computeDomainAPIVersion)
			domains.SetKind(computeDomainKind + "List")
			require.NoError(t, c.List(t.Context(), domains, client.InNamespace(graph.Namespace)))
			require.Empty(t, domains.Items)
		})
	}
}

func managedDomainFixture(t *testing.T) (client.Client, Reconciler) {
	t.Helper()

	// Both workers can claim RoCE on separate hosts in the same NVLink clique.
	objects := testNetworkPoolObjects("roce")
	node := objects[0].(*corev1.Node)
	node.Labels[resolverClique] = resolverRack
	peer := node.DeepCopy()
	peer.Name = node.Name + "-peer"
	peer.Spec.ProviderID = node.Spec.ProviderID + "-peer"
	devices := objects[2].(*resourcev1.ResourceSlice).DeepCopy()
	devices.Name += "-peer"
	devices.Spec.Pool.Name += "-peer"
	devices.Spec.NodeName = &peer.Name
	objects = append(objects, peer, devices)

	// Register only APIs used by networking so the test needs no cluster.
	scheme := runtime.NewScheme()
	require.NoError(t, corev1.AddToScheme(scheme))
	require.NoError(t, resourcev1.AddToScheme(scheme))
	c := fake.NewClientBuilder().WithScheme(scheme).WithObjects(objects...).Build()
	return c, Reconciler{Reader: c, Writer: c, DRA: true, Auto: true, Profiles: []config.NetworkProfile{{
		Name: "roce", ClassName: "high-speed", Transport: transportRoCE,
		NodeSelector:    map[string]string{testPoolLabel: "roce", resolverClique: resolverRack},
		DeviceClassName: awsRoCEClass, Driver: awsDriver, CreateComputeDomain: true,
	}}}
}

func TestExpertOnlyDomainOptOut(t *testing.T) {
	t.Log("Disable NCCL multi-node NVLink on an aggregated worker with no KV peers")
	graph := readResolverSample(t)
	graph.Spec.Components = graph.Spec.Components[1:2]
	worker := &graph.Spec.Components[0]
	worker.ComponentType = v1beta1.ComponentTypeWorker
	worker.Multinode = &v1beta1.MultinodeSpec{NodeCount: 2}
	main := dynamo.GetMainContainer(worker)
	main.Env = []corev1.EnvVar{{Name: "NCCL_MNNVL_ENABLE", Value: "0"}}
	c, r := managedDomainFixture(t)
	rendered, _, err := r.Reconcile(t.Context(), graph)
	require.NoError(t, err)
	require.NotNil(t, rendered)
	domains := &unstructured.UnstructuredList{}
	domains.SetAPIVersion(computeDomainAPIVersion)
	domains.SetKind(computeDomainKind + "List")
	require.NoError(t, c.List(t.Context(), domains, client.InNamespace(graph.Namespace)))
	require.Empty(t, domains.Items)
}
