/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package poolrelay

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"maps"
	"reflect"
	"slices"
	"strings"
	"testing"

	v1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1alpha1"
	v1beta1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/multicluster"
	appsv1 "k8s.io/api/apps/v1"
	corev1 "k8s.io/api/core/v1"
	rbacv1 "k8s.io/api/rbac/v1"
	"k8s.io/apimachinery/pkg/api/equality"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/meta"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"
	"sigs.k8s.io/controller-runtime/pkg/client/interceptor"
	"sigs.k8s.io/controller-runtime/pkg/controller/controllerutil"
)

func relaySpec(clusterID string) v1alpha1.DynamoPoolRelaySpec {
	return v1alpha1.DynamoPoolRelaySpec{
		ClusterID: clusterID,
		PodTemplate: &corev1.PodTemplateSpec{Spec: corev1.PodSpec{
			Containers: []corev1.Container{{Name: mainContainer, Image: "relay:test"}},
		}},
	}
}

//nolint:gocyclo // This scenario verifies one Relay's dependent lifecycle transitions.
func TestOneDGDRelayLifecycle(t *testing.T) {
	ctx := context.Background()
	scheme := runtime.NewScheme()
	for _, add := range []func(*runtime.Scheme) error{
		v1alpha1.AddToScheme, v1beta1.AddToScheme, appsv1.AddToScheme, corev1.AddToScheme, rbacv1.AddToScheme,
	} {
		if err := add(scheme); err != nil {
			t.Fatal(err)
		}
	}
	key := types.NamespacedName{Namespace: "inference", Name: "green"}
	relayMeta := metav1.ObjectMeta{Name: key.Name, Namespace: key.Namespace, UID: "relay-uid"}
	dgdMeta := metav1.ObjectMeta{Name: key.Name, Namespace: key.Namespace}
	relay := &v1alpha1.DynamoPoolRelay{
		ObjectMeta: relayMeta,
		Spec:       relaySpec("east"),
	}
	dgd := &v1beta1.DynamoGraphDeployment{
		ObjectMeta: dgdMeta,
		Spec: v1beta1.DynamoGraphDeploymentSpec{Components: []v1beta1.DynamoComponentDeploymentSharedSpec{
			{ComponentName: "frontend", ComponentType: v1beta1.ComponentTypeFrontend},
			{ComponentName: "decode", ComponentType: v1beta1.ComponentTypeWorker},
		}},
		Status: v1beta1.DynamoGraphDeploymentStatus{Components: map[string]v1beta1.ComponentReplicaStatus{
			"decode": {RuntimeNamespace: "inference-green-hash"},
		}},
	}
	client := fake.NewClientBuilder().WithScheme(scheme).
		WithStatusSubresource(relay, dgd, &appsv1.Deployment{}).
		WithObjects(relay, dgd).Build()
	r := &reconciler{Client: client, scheme: scheme}
	childKey := types.NamespacedName{Namespace: key.Namespace, Name: "green-pool-relay"}

	t.Log("Publish one DGD's Relay Service, Deployment, and source file")
	if _, err := r.Reconcile(ctx, ctrl.Request{NamespacedName: key}); err != nil {
		t.Fatal(err)
	}
	var service corev1.Service
	if err := client.Get(ctx, childKey, &service); err != nil {
		t.Fatal(err)
	}
	if service.Spec.Ports[0].Port != relayPort || service.Spec.Selector["nvidia.com/relay-uid"] != string(relay.UID) {
		t.Fatalf("unexpected Relay service: %+v", service.Spec)
	}
	var deployment appsv1.Deployment
	if err := client.Get(ctx, childKey, &deployment); err != nil {
		t.Fatal(err)
	}
	if *deployment.Spec.Replicas != 2 || deployment.Spec.Template.Spec.Containers[0].Image != "relay:test" {
		t.Fatalf("unexpected Relay deployment: %+v", deployment.Spec)
	}
	container := deployment.Spec.Template.Spec.Containers[0]
	if !slices.Equal(container.Command, []string{"python3", "-m", "dynamo.pool_relay"}) ||
		!slices.Equal(container.Args, []string{"--cluster-id", "east", "--sources-file", sourcesFilePath, "--bind", "0.0.0.0:5561"}) {
		t.Fatalf("unexpected Relay process command: %v %v", container.Command, container.Args)
	}
	var sources corev1.ConfigMap
	if err := client.Get(ctx, childKey, &sources); err != nil {
		t.Fatal(err)
	}
	var sourceDocument sourcesDocument
	if err := json.Unmarshal([]byte(sources.Data["sources.json"]), &sourceDocument); err != nil {
		t.Fatal(err)
	}
	if len(sourceDocument.Sources) != 1 || sourceDocument.Sources[0].Namespace != "inference-green-hash" || sourceDocument.ConnectionRevision == "" {
		t.Fatalf("unexpected Relay source set: %s", sources.Data["sources.json"])
	}
	connectionRevision := sourceDocument.ConnectionRevision
	if !slices.ContainsFunc(container.Env, func(item corev1.EnvVar) bool {
		return item.Name == "DYN_RELAY_CONNECTION_REVISION" && item.Value == connectionRevision
	}) {
		t.Fatal("Relay Pod and source file have different connection revisions")
	}
	serviceVersion, deploymentVersion := service.ResourceVersion, deployment.ResourceVersion
	t.Log("Leave unchanged Relay resources untouched")
	if _, err := r.Reconcile(ctx, ctrl.Request{NamespacedName: key}); err != nil {
		t.Fatal(err)
	}
	if err := client.Get(ctx, childKey, &service); err != nil {
		t.Fatal(err)
	}
	if err := client.Get(ctx, childKey, &deployment); err != nil {
		t.Fatal(err)
	}
	if service.ResourceVersion != serviceVersion || deployment.ResourceVersion != deploymentVersion {
		t.Fatal("unchanged resources were rewritten on the second reconcile")
	}
	t.Log("Restore a source volume that no longer projects sources.json")
	deployment.Spec.Template.Spec.Volumes[0].ConfigMap.Items = []corev1.KeyToPath{{Key: "wrong", Path: "wrong.json"}}
	if err := client.Update(ctx, &deployment); err != nil {
		t.Fatal(err)
	}
	if _, err := r.Reconcile(ctx, ctrl.Request{NamespacedName: key}); err != nil {
		t.Fatal(err)
	}
	if err := client.Get(ctx, childKey, &deployment); err != nil {
		t.Fatal(err)
	}
	items := deployment.Spec.Template.Spec.Volumes[0].ConfigMap.Items
	if len(items) != 1 || items[0].Key != "sources.json" || items[0].Path != "sources.json" {
		t.Fatalf("Relay source projection was not restored: %+v", deployment.Spec.Template.Spec.Volumes[0].ConfigMap.Items)
	}
	t.Log("Restore Service publication settings after manual drift")
	if err := client.Get(ctx, childKey, &service); err != nil {
		t.Fatal(err)
	}
	service.Spec.PublishNotReadyAddresses = true
	if err := client.Update(ctx, &service); err != nil {
		t.Fatal(err)
	}
	if _, err := r.Reconcile(ctx, ctrl.Request{NamespacedName: key}); err != nil {
		t.Fatal(err)
	}
	if err := client.Get(ctx, childKey, &service); err != nil {
		t.Fatal(err)
	}
	if service.Spec.PublishNotReadyAddresses {
		t.Fatal("Relay Service still publishes unready Pod addresses")
	}
	t.Log("Pair the source file with the new Pod connection revision")
	if err := client.Get(ctx, key, relay); err != nil {
		t.Fatal(err)
	}
	relay.Spec.PodTemplate.Spec.Containers[0].Env = []corev1.EnvVar{{Name: "DYN_EVENT_PLANE", Value: "zmq"}}
	if err := client.Update(ctx, relay); err != nil {
		t.Fatal(err)
	}
	if _, err := r.Reconcile(ctx, ctrl.Request{NamespacedName: key}); err != nil {
		t.Fatal(err)
	}
	if err := client.Get(ctx, childKey, &sources); err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal([]byte(sources.Data["sources.json"]), &sourceDocument); err != nil {
		t.Fatal(err)
	}
	if sourceDocument.ConnectionRevision == connectionRevision {
		t.Fatal("connection change retained the old source revision")
	}
	if err := client.Get(ctx, childKey, &deployment); err != nil {
		t.Fatal(err)
	}
	if !slices.ContainsFunc(deployment.Spec.Template.Spec.Containers[0].Env, func(item corev1.EnvVar) bool {
		return item.Name == "DYN_RELAY_CONNECTION_REVISION" && item.Value == sourceDocument.ConnectionRevision
	}) {
		t.Fatal("new Relay Pod does not match the updated source file")
	}

	t.Log("Frontend status publication does not change Relay identity or roll Pods")
	beforeFrontendDeployment, beforeFrontendSources := deployment.DeepCopy(), sources.DeepCopy()
	if err := client.Get(ctx, key, dgd); err != nil {
		t.Fatal(err)
	}
	dgd.Status.Components["frontend"] = v1beta1.ComponentReplicaStatus{RuntimeNamespace: "opaque-load-scope"}
	if err := client.Status().Update(ctx, dgd); err != nil {
		t.Fatal(err)
	}
	if _, err := r.Reconcile(ctx, ctrl.Request{NamespacedName: key}); err != nil {
		t.Fatal(err)
	}
	if err := client.Get(ctx, childKey, &deployment); err != nil {
		t.Fatal(err)
	}
	if err := client.Get(ctx, childKey, &sources); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(*beforeFrontendDeployment, deployment) || !reflect.DeepEqual(*beforeFrontendSources, sources) {
		t.Fatal("frontend status publication changed Relay resources or source configuration")
	}

	t.Log("Make both listeners available before testing missing runtime bindings")
	deployment.Status = appsv1.DeploymentStatus{
		ObservedGeneration: deployment.Generation, Replicas: 2, UpdatedReplicas: 2, AvailableReplicas: 2,
	}
	if err := client.Status().Update(ctx, &deployment); err != nil {
		t.Fatal(err)
	}
	if _, err := r.Reconcile(ctx, ctrl.Request{NamespacedName: key}); err != nil {
		t.Fatal(err)
	}
	if err := client.Get(ctx, key, relay); err != nil {
		t.Fatal(err)
	}
	if condition := meta.FindStatusCondition(relay.Status.Conditions, "Ready"); condition == nil || condition.Status != metav1.ConditionTrue || relay.Status.AvailableReplicas != 2 {
		t.Fatalf("expected two available listeners: %+v", relay.Status)
	}
	if err := client.Get(ctx, childKey, &service); err != nil {
		t.Fatal(err)
	}
	if err := client.Get(ctx, childKey, &deployment); err != nil {
		t.Fatal(err)
	}
	beforeService, beforeDeployment, beforeSources := service.DeepCopy(), deployment.DeepCopy(), sources.DeepCopy()
	beforePending := relay.DeepCopy()

	t.Log("Preserve published listeners and the source file while a worker binding is unavailable")
	if err := client.Get(ctx, key, dgd); err != nil {
		t.Fatal(err)
	}
	dgd.Status.Components["decode"] = v1beta1.ComponentReplicaStatus{}
	if err := client.Status().Update(ctx, dgd); err != nil {
		t.Fatal(err)
	}
	if _, err := r.Reconcile(ctx, ctrl.Request{NamespacedName: key}); err != nil {
		t.Fatal(err)
	}
	if err := client.Get(ctx, childKey, &service); err != nil {
		t.Fatalf("Relay Service was withdrawn for pending target publication: %v", err)
	}
	if err := client.Get(ctx, childKey, &deployment); err != nil {
		t.Fatalf("Relay Deployment was withdrawn for pending target publication: %v", err)
	}
	if err := client.Get(ctx, childKey, &sources); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(*beforeService, service) || !reflect.DeepEqual(*beforeDeployment, deployment) || !reflect.DeepEqual(*beforeSources, sources) {
		t.Fatal("pending publication changed existing Relay resources")
	}
	if err := client.Get(ctx, key, relay); err != nil {
		t.Fatal(err)
	}
	if condition := meta.FindStatusCondition(relay.Status.Conditions, "Ready"); condition == nil || condition.Status != metav1.ConditionUnknown || condition.Reason != "RuntimeNamespacePending" {
		t.Fatalf("unexpected pending status: %+v", relay.Status)
	}
	if relay.Status.Endpoint != beforePending.Status.Endpoint || relay.Status.AvailableReplicas != beforePending.Status.AvailableReplicas || relay.Status.ObservedGeneration != beforePending.Status.ObservedGeneration {
		t.Fatalf("pending publication changed the published listener status: before=%+v after=%+v", beforePending.Status, relay.Status)
	}

	t.Log("Resume reconciliation when the published worker binding returns")
	dgd.Status.Components["decode"] = v1beta1.ComponentReplicaStatus{RuntimeNamespace: "inference-green-hash"}
	if err := client.Status().Update(ctx, dgd); err != nil {
		t.Fatal(err)
	}
	if _, err := r.Reconcile(ctx, ctrl.Request{NamespacedName: key}); err != nil {
		t.Fatal(err)
	}

	// The replica count is independent of local frontend replicas.
	if err := client.Get(ctx, key, relay); err != nil {
		t.Fatal(err)
	}
	three := int32(3)
	t.Log("Scale Relay independently of frontend replicas")
	relay.Spec.Replicas = &three
	if err := client.Update(ctx, relay); err != nil {
		t.Fatal(err)
	}
	if _, err := r.Reconcile(ctx, ctrl.Request{NamespacedName: key}); err != nil {
		t.Fatal(err)
	}
	if err := client.Get(ctx, childKey, &deployment); err != nil {
		t.Fatal(err)
	}
	if *deployment.Spec.Replicas != 3 {
		t.Fatalf("expected 3 Relay replicas, got %d", *deployment.Spec.Replicas)
	}

	// A DGD finalizer keeps the object readable while it terminates. Withdraw
	// its listener immediately, before final deletion completes.
	if err := client.Get(ctx, key, dgd); err != nil {
		t.Fatal(err)
	}
	dgd.Finalizers = []string{"test.nvidia.com/protect"}
	t.Log("Withdraw the listener while the DGD is terminating")
	if err := client.Update(ctx, dgd); err != nil {
		t.Fatal(err)
	}
	if err := client.Delete(ctx, dgd); err != nil {
		t.Fatal(err)
	}
	if err := client.Get(ctx, key, dgd); err != nil {
		t.Fatal(err)
	}
	if dgd.DeletionTimestamp.IsZero() {
		t.Fatal("DGD was removed before its finalizer completed")
	}
	if _, err := r.Reconcile(ctx, ctrl.Request{NamespacedName: key}); err != nil {
		t.Fatal(err)
	}
	if err := client.Get(ctx, childKey, &service); err == nil {
		t.Fatal("Service remained while the DGD was terminating")
	}
	if err := client.Get(ctx, childKey, &deployment); err == nil {
		t.Fatal("Deployment remained while the DGD was terminating")
	}
	if err := client.Get(ctx, key, relay); err != nil {
		t.Fatal(err)
	}
	if condition := meta.FindStatusCondition(relay.Status.Conditions, "Ready"); condition == nil || condition.Reason != "DGDTerminating" {
		t.Fatalf("unexpected status for terminating DGD: %+v", relay.Status)
	}

	dgd.Finalizers = nil
	t.Log("Keep the listener withdrawn after DGD deletion")
	if err := client.Update(ctx, dgd); err != nil {
		t.Fatal(err)
	}
	if _, err := r.Reconcile(ctx, ctrl.Request{NamespacedName: key}); err != nil {
		t.Fatal(err)
	}
	if err := client.Get(ctx, childKey, &service); err == nil {
		t.Fatal("Service remained after the DGD disappeared")
	}
	if err := client.Get(ctx, childKey, &deployment); err == nil {
		t.Fatal("Deployment remained after the DGD disappeared")
	}
	if err := client.Get(ctx, key, relay); err != nil {
		t.Fatal(err)
	}
	if condition := meta.FindStatusCondition(relay.Status.Conditions, "Ready"); relay.Status.Endpoint != "" || condition == nil || condition.Reason != "DGDNotFound" || meta.IsStatusConditionTrue(relay.Status.Conditions, "Ready") {
		t.Fatalf("Relay still advertises readiness after DGD deletion: %+v", relay.Status)
	}

	// A shared global runtime namespace cannot identify one DGD by namespace alone.
	globalDGD := &v1beta1.DynamoGraphDeployment{
		ObjectMeta: dgdMeta,
		Spec: v1beta1.DynamoGraphDeploymentSpec{Components: []v1beta1.DynamoComponentDeploymentSharedSpec{
			{ComponentName: "decode", ComponentType: v1beta1.ComponentTypeWorker, GlobalDynamoNamespace: true},
		}},
		Status: v1beta1.DynamoGraphDeploymentStatus{Components: map[string]v1beta1.ComponentReplicaStatus{
			"frontend": {RuntimeNamespace: "green-runtime"},
			"decode":   {RuntimeNamespace: "inference-green-previoushash"},
		}},
	}
	if err := client.Create(ctx, globalDGD); err != nil {
		t.Fatal(err)
	}
	t.Log("Reject workers in the shared global runtime namespace")
	if _, err := r.Reconcile(ctx, ctrl.Request{NamespacedName: key}); err != nil {
		t.Fatal(err)
	}
	if err := client.Get(ctx, childKey, &service); err == nil {
		t.Fatal("Relay Service was published for a shared global namespace")
	}
	if err := client.Get(ctx, key, relay); err != nil {
		t.Fatal(err)
	}
	if condition := meta.FindStatusCondition(relay.Status.Conditions, "Ready"); condition == nil || condition.Reason != "UnsupportedSourceScope" {
		t.Fatalf("unexpected status for shared global namespace: %+v", relay.Status)
	}

	t.Log("A global frontend with local workers must not advertise a Relay without frontend load")
	if err := client.Get(ctx, key, globalDGD); err != nil {
		t.Fatal(err)
	}
	globalDGD.Spec.Components = []v1beta1.DynamoComponentDeploymentSharedSpec{
		{ComponentName: "frontend", ComponentType: v1beta1.ComponentTypeFrontend, GlobalDynamoNamespace: true},
		{ComponentName: "decode", ComponentType: v1beta1.ComponentTypeWorker},
	}
	if err := client.Update(ctx, globalDGD); err != nil {
		t.Fatal(err)
	}
	if _, err := r.Reconcile(ctx, ctrl.Request{NamespacedName: key}); err != nil {
		t.Fatal(err)
	}
	if err := client.Get(ctx, childKey, &service); err == nil {
		t.Fatal("Relay Service was published for a global frontend")
	}
	if err := client.Get(ctx, key, relay); err != nil {
		t.Fatal(err)
	}
	if condition := meta.FindStatusCondition(relay.Status.Conditions, "Ready"); condition == nil || condition.Reason != "UnsupportedSourceScope" || !strings.Contains(condition.Message, "frontend load") {
		t.Fatalf("unexpected status for global frontend: %+v", relay.Status)
	}

	dottedKey := types.NamespacedName{Namespace: key.Namespace, Name: "green.blue"}
	dottedRelayMeta := metav1.ObjectMeta{Name: dottedKey.Name, Namespace: dottedKey.Namespace, UID: "dotted-relay-uid"}
	dottedDGDMeta := metav1.ObjectMeta{Name: dottedKey.Name, Namespace: dottedKey.Namespace}
	dottedRelay := &v1alpha1.DynamoPoolRelay{
		ObjectMeta: dottedRelayMeta,
		Spec:       relaySpec("east"),
	}
	dottedDGD := &v1beta1.DynamoGraphDeployment{
		ObjectMeta: dottedDGDMeta,
		Spec: v1beta1.DynamoGraphDeploymentSpec{Components: []v1beta1.DynamoComponentDeploymentSharedSpec{
			{ComponentName: "decode", ComponentType: v1beta1.ComponentTypeWorker},
		}},
		Status: v1beta1.DynamoGraphDeploymentStatus{Components: map[string]v1beta1.ComponentReplicaStatus{
			"decode": {RuntimeNamespace: "green-runtime"},
		}},
	}
	if err := client.Create(ctx, dottedRelay); err != nil {
		t.Fatal(err)
	}
	if err := client.Create(ctx, dottedDGD); err != nil {
		t.Fatal(err)
	}
	t.Log("Report an invalid DGD-derived Service name")
	if _, err := r.Reconcile(ctx, ctrl.Request{NamespacedName: dottedKey}); err != nil {
		t.Fatal(err)
	}
	if err := client.Get(ctx, dottedKey, dottedRelay); err != nil {
		t.Fatal(err)
	}
	condition := meta.FindStatusCondition(dottedRelay.Status.Conditions, "Ready")
	if condition == nil || condition.Reason != "InvalidConfiguration" || !strings.Contains(condition.Message, "green.blue-pool-relay") {
		t.Fatalf("unexpected status for invalid Service name: %+v", dottedRelay.Status)
	}
}

func TestDeploymentApplyUsesResponseWhenCacheIsStale(t *testing.T) {
	ctx := context.Background()
	scheme := runtime.NewScheme()
	for _, add := range []func(*runtime.Scheme) error{
		v1alpha1.AddToScheme, v1beta1.AddToScheme, appsv1.AddToScheme, corev1.AddToScheme, rbacv1.AddToScheme,
	} {
		if err := add(scheme); err != nil {
			t.Fatal(err)
		}
	}
	relay := &v1alpha1.DynamoPoolRelay{
		Name: "green", Namespace: "inference", UID: "relay-uid",
		Spec: relaySpec("east")}
	dgd := &v1beta1.DynamoGraphDeployment{
		Name: relay.Name, Namespace: relay.Namespace,
		Spec: v1beta1.DynamoGraphDeploymentSpec{Components: []v1beta1.DynamoComponentDeploymentSharedSpec{
			{ComponentName: "decode", ComponentType: v1beta1.ComponentTypeWorker},
		}},
		Status: v1beta1.DynamoGraphDeploymentStatus{Components: map[string]v1beta1.ComponentReplicaStatus{
			"decode": {RuntimeNamespace: "green-runtime"},
		}},
	}
	_, old, err := render(relay, []string{"green-runtime"})
	if err != nil {
		t.Fatal(err)
	}
	if err := controllerutil.SetControllerReference(relay, old, scheme); err != nil {
		t.Fatal(err)
	}
	old.UID = "deployment-uid"
	old.Generation = 1
	old.Status = appsv1.DeploymentStatus{
		ObservedGeneration: 1, Replicas: 2, UpdatedReplicas: 2, AvailableReplicas: 2,
	}
	stale := old.DeepCopy()
	relay.Spec.PodTemplate.Spec.Containers[0].Image = "relay:new"
	_, wanted, err := render(relay, []string{"green-runtime"})
	if err != nil {
		t.Fatal(err)
	}
	reads := 0
	apiClient := fake.NewClientBuilder().WithScheme(scheme).WithStatusSubresource(&appsv1.Deployment{}, relay, dgd).
		WithObjects(old, relay, dgd).WithInterceptorFuncs(interceptor.Funcs{
		Get: func(ctx context.Context, c client.WithWatch, key client.ObjectKey, obj client.Object, opts ...client.GetOption) error {
			if deployment, ok := obj.(*appsv1.Deployment); ok {
				reads++
				*deployment = *stale.DeepCopy()
				return nil
			}
			return c.Get(ctx, key, obj, opts...)
		},
		Apply: func(ctx context.Context, c client.WithWatch, obj runtime.ApplyConfiguration, opts ...client.ApplyOption) error {
			if err := c.Apply(ctx, obj, opts...); err != nil {
				return err
			}
			obj.(metav1.Object).SetGeneration(2)
			return nil
		},
	}).Build()
	r := &reconciler{Client: apiClient, scheme: scheme}
	observed, err := r.applyDeployment(ctx, relay, wanted)
	if err != nil {
		t.Fatal(err)
	}
	if reads != 1 || observed.Spec.Template.Spec.Containers[0].Image != "relay:new" ||
		observed.Generation != 2 || observed.Status.ObservedGeneration != 1 {
		t.Fatalf("used stale cached Deployment after apply: reads=%d, observed=%+v", reads, observed)
	}
	if _, err := r.Reconcile(ctx, ctrl.Request{
		Name: relay.Name, Namespace: relay.Namespace}); err != nil {
		t.Fatal(err)
	}
	if err := apiClient.Get(ctx, client.ObjectKeyFromObject(relay), relay); err != nil {
		t.Fatal(err)
	}
	condition := meta.FindStatusCondition(relay.Status.Conditions, "Ready")
	if condition == nil || condition.Status != metav1.ConditionFalse || condition.Reason != "DeploymentProgressing" {
		t.Fatalf("Relay reported the old listeners ready after apply: %+v", relay.Status)
	}
}

func TestAFieldMoveThatRacesANewerWriteRetriesWithoutFailingTheRelay(t *testing.T) {
	ctx := context.Background()
	scheme := runtime.NewScheme()
	for _, add := range []func(*runtime.Scheme) error{
		v1alpha1.AddToScheme, v1beta1.AddToScheme, appsv1.AddToScheme, corev1.AddToScheme, rbacv1.AddToScheme,
	} {
		if err := add(scheme); err != nil {
			t.Fatal(err)
		}
	}
	key := types.NamespacedName{Namespace: "inference", Name: "green"}
	relay := &v1alpha1.DynamoPoolRelay{
		Name: key.Name, Namespace: key.Namespace, UID: "relay-uid",
		Spec: relaySpec("east"),
	}
	dgd := &v1beta1.DynamoGraphDeployment{
		Name: key.Name, Namespace: key.Namespace,
		Spec: v1beta1.DynamoGraphDeploymentSpec{Components: []v1beta1.DynamoComponentDeploymentSharedSpec{
			{ComponentName: "decode", ComponentType: v1beta1.ComponentTypeWorker},
		}},
		Status: v1beta1.DynamoGraphDeploymentStatus{Components: map[string]v1beta1.ComponentReplicaStatus{
			"decode": {RuntimeNamespace: "green-runtime"},
		}},
	}
	childKey := types.NamespacedName{Namespace: key.Namespace, Name: multicluster.PoolRelayServiceName(key.Name)}
	// createdEarlier makes reads show the Update entry that a Create leaves, and
	// conflicts is how many moves of it into the apply manager race a newer write.
	createdEarlier, conflicts, moves := false, 0, 0
	apiClient := fake.NewClientBuilder().WithScheme(scheme).
		WithStatusSubresource(relay, dgd, &appsv1.Deployment{}).
		WithObjects(relay, dgd).WithInterceptorFuncs(interceptor.Funcs{
		Get: func(ctx context.Context, c client.WithWatch, key client.ObjectKey, obj client.Object, opts ...client.GetOption) error {
			if err := c.Get(ctx, key, obj, opts...); err != nil {
				return err
			}
			if deployment, ok := obj.(*appsv1.Deployment); ok && createdEarlier {
				deployment.ManagedFields = []metav1.ManagedFieldsEntry{{
					Manager: "dynamo-pool-relay", Operation: metav1.ManagedFieldsOperationUpdate, APIVersion: "apps/v1",
					FieldsType: "FieldsV1", FieldsV1: &metav1.FieldsV1{Raw: []byte(`{"f:spec":{"f:replicas":{}}}`)},
				}}
			}
			return nil
		},
		Patch: func(ctx context.Context, c client.WithWatch, obj client.Object, patch client.Patch, opts ...client.PatchOption) error {
			if _, ok := obj.(*appsv1.Deployment); !ok || patch.Type() != types.JSONPatchType {
				return c.Patch(ctx, obj, patch, opts...)
			}
			if conflicts > 0 {
				conflicts--
				return apierrors.NewConflict(appsv1.Resource("deployments"), obj.GetName(), errors.New("the object has been modified"))
			}
			createdEarlier = false
			moves++
			return nil
		},
	}).Build()
	r := &reconciler{Client: apiClient, scheme: scheme}

	t.Log("Publish the Relay with all its listeners available")
	if _, err := r.Reconcile(ctx, ctrl.Request{NamespacedName: key}); err != nil {
		t.Fatal(err)
	}
	var published appsv1.Deployment
	if err := apiClient.Get(ctx, childKey, &published); err != nil {
		t.Fatal(err)
	}
	published.Status = appsv1.DeploymentStatus{
		ObservedGeneration: published.Generation, Replicas: 2, UpdatedReplicas: 2, AvailableReplicas: 2,
	}
	if err := apiClient.Status().Update(ctx, &published); err != nil {
		t.Fatal(err)
	}
	if _, err := r.Reconcile(ctx, ctrl.Request{NamespacedName: key}); err != nil {
		t.Fatal(err)
	}
	if err := apiClient.Get(ctx, key, relay); err != nil {
		t.Fatal(err)
	}
	running := relay.Status.DeepCopy()

	t.Log("Moving an earlier Create's fields races a newer write: the Relay retries and keeps its status")
	createdEarlier, conflicts = true, 1
	if _, err := r.Reconcile(ctx, ctrl.Request{NamespacedName: key}); !apierrors.IsConflict(err) {
		t.Fatalf("expected the conflict to be retried, got %v", err)
	}
	if err := apiClient.Get(ctx, key, relay); err != nil {
		t.Fatal(err)
	}
	if !equality.Semantic.DeepEqual(relay.Status, *running) {
		t.Fatalf("Relay status changed from %+v to %+v", running, relay.Status)
	}

	t.Log("The retry moves the fields")
	if _, err := r.Reconcile(ctx, ctrl.Request{NamespacedName: key}); err != nil || moves != 1 {
		t.Fatalf("retry: moves=%d, err=%v", moves, err)
	}
}

func TestRelayEnvironmentOwnership(t *testing.T) {
	relayMeta := metav1.ObjectMeta{Name: "green", Namespace: "inference"}
	relay := &v1alpha1.DynamoPoolRelay{
		ObjectMeta: relayMeta,
		Spec:       relaySpec("east"),
	}
	relay.Spec.PodTemplate.Spec.ImagePullSecrets = []corev1.LocalObjectReference{{Name: "relay-registry"}}
	relay.Spec.PodTemplate.Spec.Containers[0].Env = []corev1.EnvVar{{Name: "DYN_RELAY_PUBLICATION_THRESHOLD", Value: "32"}}
	_, deployment, err := render(relay, []string{"green-runtime"})
	if err != nil {
		t.Fatalf("supported Relay tuning was rejected: %v", err)
	}
	if !slices.ContainsFunc(deployment.Spec.Template.Spec.Containers[0].Env, func(item corev1.EnvVar) bool {
		return item.Name == "DYN_RELAY_PUBLICATION_THRESHOLD" && item.Value == "32"
	}) {
		t.Fatal("supported Relay tuning was not forwarded")
	}
	if !slices.Equal(deployment.Spec.Template.Spec.ImagePullSecrets, relay.Spec.PodTemplate.Spec.ImagePullSecrets) {
		t.Fatal("PodTemplate image pull secrets were not preserved")
	}
	relay.Spec.PodTemplate.Spec.Containers[0].Env = []corev1.EnvVar{{Name: "DYN_RELAY_CONNECTION_REVISION", Value: "wrong"}}
	if _, _, err := render(relay, []string{"green-runtime"}); err == nil {
		t.Fatal("operator-owned connection revision was accepted")
	}
}

func TestRelayRegistersWithGlobalDiscovery(t *testing.T) {
	for _, tc := range []struct {
		name string
		// clusterID is the relay's clusterId; it defaults to east.
		clusterID       string
		globalDiscovery *v1alpha1.DynamoPoolRelayGlobalDiscovery
		// want are the registration settings in the Relay's Pod template.
		want map[string]string
		// wantArg is the Relay's --cluster-id argument; it defaults to the cluster ID.
		wantArg string
	}{
		{
			name: "without the block the operator sets nothing",
		},
		{
			name: "the block's settings and the frontends in order, with the pool named after the relay",
			globalDiscovery: &v1alpha1.DynamoPoolRelayGlobalDiscovery{
				URL: "http://discovery:8080/", Region: "us-west-2",
				Frontends: []string{"https://green-b.example.com", "http://green-a.example.com:8000"},
			},
			want: map[string]string{
				"DYN_RELAY_GLOBAL_DISCOVERY_URL":   "http://discovery:8080/",
				"DYN_RELAY_ROUTING_POOL":           "east/inference/green",
				"DYN_RELAY_ROUTING_POOL_REGION":    "us-west-2",
				"DYN_RELAY_ROUTING_POOL_FRONTENDS": "http://green-a.example.com:8000,https://green-b.example.com",
			},
		},
		{
			name:            "the URL alone sets no region and no frontends, so the pool is not registered",
			globalDiscovery: &v1alpha1.DynamoPoolRelayGlobalDiscovery{URL: "http://discovery:8080/"},
			want: map[string]string{
				"DYN_RELAY_GLOBAL_DISCOVERY_URL": "http://discovery:8080/",
				"DYN_RELAY_ROUTING_POOL":         "east/inference/green",
			},
		},
		{
			name:      "with the block, each $ reaches the Relay as it is, also in values whose schema rejects a $",
			clusterID: "$(POD_NAME)",
			globalDiscovery: &v1alpha1.DynamoPoolRelayGlobalDiscovery{
				URL: "http://discovery:8080/tenant$$/", Region: "$(POD_UID)",
				Frontends: []string{"http://green.example.com/$(POD_NAMESPACE)"},
			},
			want: map[string]string{
				"DYN_RELAY_GLOBAL_DISCOVERY_URL":   "http://discovery:8080/tenant$$$$/",
				"DYN_RELAY_ROUTING_POOL":           "$$(POD_NAME)/inference/green",
				"DYN_RELAY_ROUTING_POOL_REGION":    "$$(POD_UID)",
				"DYN_RELAY_ROUTING_POOL_FRONTENDS": "http://green.example.com/$$(POD_NAMESPACE)",
			},
			wantArg: "$$(POD_NAME)",
		},
		{
			name:      "without the block, a $ that an earlier operator stored in the cluster ID reaches the Relay as it is",
			clusterID: "$(POD_NAME)$$x",
			wantArg:   "$$(POD_NAME)$$$$x",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Log("Render the relay of DGD green")
			relay := &v1alpha1.DynamoPoolRelay{
				Name: "green", Namespace: "inference",
				Spec: relaySpec(cmp.Or(tc.clusterID, "east")),
			}
			relay.Spec.GlobalDiscovery = tc.globalDiscovery
			_, deployment, err := render(relay, []string{"green-runtime"})
			if err != nil {
				t.Fatal(err)
			}

			t.Log("Check the registration settings and the cluster ID that the Relay gets")
			if got := registrationEnvOf(t, deployment); !maps.Equal(got, tc.want) {
				t.Fatalf("registration settings = %v, want %v", got, tc.want)
			}
			if got, want := deployment.Spec.Template.Spec.Containers[0].Args[:2], []string{"--cluster-id", cmp.Or(tc.wantArg, relay.Spec.ClusterID)}; !slices.Equal(got, want) {
				t.Fatalf("Relay args start %q, want %q", got, want)
			}
		})
	}
}

func TestRegistrationNamesAreReservedOnlyWithTheBlock(t *testing.T) {
	for _, name := range registrationEnvNames {
		t.Run(name, func(t *testing.T) {
			t.Log("Without the block, a hand-set value reaches the Relay")
			relay := &v1alpha1.DynamoPoolRelay{
				Name: "green", Namespace: "inference",
				Spec: relaySpec("east"),
			}
			relay.Spec.PodTemplate.Spec.Containers[0].Env = []corev1.EnvVar{{Name: name, Value: "hand-set"}}
			_, deployment, err := render(relay, []string{"green-runtime"})
			if err != nil {
				t.Fatalf("render: %v", err)
			}
			if !slices.ContainsFunc(deployment.Spec.Template.Spec.Containers[0].Env, func(item corev1.EnvVar) bool {
				return item.Name == name && item.Value == "hand-set"
			}) {
				t.Fatalf("hand-set %s was not forwarded", name)
			}

			t.Log("With the block, the operator owns the name and refuses a hand-set value, also one that the block leaves unset")
			relay.Spec.GlobalDiscovery = &v1alpha1.DynamoPoolRelayGlobalDiscovery{URL: "http://discovery:8080/"}
			if _, _, err := render(relay, []string{"green-runtime"}); !errors.Is(err, errRegistrationEnvConflict) || !strings.Contains(err.Error(), "env "+name+" is reserved") {
				t.Fatalf("hand-set %s next to the block was not refused as a registration conflict: %v", name, err)
			}

			t.Log("Next to another problem, the error is that problem, so the Relay is withdrawn as for any invalid spec")
			relay.Spec.PodTemplate.Labels = map[string]string{"app.kubernetes.io/name": "other"}
			if _, _, err := render(relay, []string{"green-runtime"}); err == nil || errors.Is(err, errRegistrationEnvConflict) {
				t.Fatalf("a reserved label next to hand-set %s was reported as a registration conflict: %v", name, err)
			}
		})
	}
}

// registrationEnvOf returns the registration settings of deployment's Relay, and
// fails t when one is set twice.
func registrationEnvOf(t *testing.T, deployment *appsv1.Deployment) map[string]string {
	t.Helper()
	registered := map[string]string{}
	for _, item := range deployment.Spec.Template.Spec.Containers[0].Env {
		if !slices.Contains(registrationEnvNames, item.Name) {
			continue
		}
		if _, twice := registered[item.Name]; twice {
			t.Fatalf("%s is set twice", item.Name)
		}
		registered[item.Name] = item.Value
	}
	return registered
}

// connectionRevision returns the DYN_RELAY_CONNECTION_REVISION of the Relay
// that deployment runs.
func connectionRevision(t *testing.T, deployment *appsv1.Deployment) string {
	t.Helper()
	for _, item := range deployment.Spec.Template.Spec.Containers[0].Env {
		if item.Name == "DYN_RELAY_CONNECTION_REVISION" {
			return item.Value
		}
	}
	t.Fatal("the Relay has no connection revision")
	return ""
}

func TestRegisteringChangesTheConnectionRevision(t *testing.T) {
	relay := &v1alpha1.DynamoPoolRelay{
		Name: "green", Namespace: "inference",
		Spec: relaySpec("east"),
	}

	t.Log("Render the relay without the block")
	_, plain, err := render(relay, []string{"green-runtime"})
	if err != nil {
		t.Fatalf("render: %v", err)
	}

	t.Log("Registering rolls the Relay's Pods")
	relay.Spec.GlobalDiscovery = &v1alpha1.DynamoPoolRelayGlobalDiscovery{URL: "http://discovery:8080/"}
	_, registered, err := render(relay, []string{"green-runtime"})
	if err != nil {
		t.Fatalf("render: %v", err)
	}
	if connectionRevision(t, registered) == connectionRevision(t, plain) {
		t.Fatal("registering did not change the connection revision")
	}
}

func TestARegistrationSettingLeftInThePodTemplateKeepsTheRelay(t *testing.T) {
	ctx := context.Background()
	scheme := runtime.NewScheme()
	for _, add := range []func(*runtime.Scheme) error{
		v1alpha1.AddToScheme, v1beta1.AddToScheme, appsv1.AddToScheme, corev1.AddToScheme, rbacv1.AddToScheme,
	} {
		if err := add(scheme); err != nil {
			t.Fatal(err)
		}
	}
	key := types.NamespacedName{Namespace: "inference", Name: "green"}
	relay := &v1alpha1.DynamoPoolRelay{
		Name: key.Name, Namespace: key.Namespace, UID: "relay-uid", Generation: 1,
		Spec: relaySpec("east"),
	}
	relay.Spec.PodTemplate.Spec.Containers[0].Env = []corev1.EnvVar{{Name: "DYN_RELAY_GLOBAL_DISCOVERY_URL", Value: "http://hand-set:8080/"}}
	dgd := &v1beta1.DynamoGraphDeployment{
		Name: key.Name, Namespace: key.Namespace,
		Spec: v1beta1.DynamoGraphDeploymentSpec{Components: []v1beta1.DynamoComponentDeploymentSharedSpec{
			{ComponentName: "decode", ComponentType: v1beta1.ComponentTypeWorker},
		}},
		Status: v1beta1.DynamoGraphDeploymentStatus{Components: map[string]v1beta1.ComponentReplicaStatus{
			"decode": {RuntimeNamespace: "green-runtime"},
		}},
	}
	childKey := types.NamespacedName{Namespace: key.Namespace, Name: multicluster.PoolRelayServiceName(key.Name)}
	apiClient := fake.NewClientBuilder().WithScheme(scheme).
		WithStatusSubresource(relay, dgd, &appsv1.Deployment{}).
		WithObjects(relay, dgd).Build()
	r := &reconciler{Client: apiClient, scheme: scheme}

	t.Log("Publish a Relay that registers through a setting in its podTemplate")
	if _, err := r.Reconcile(ctx, ctrl.Request{NamespacedName: key}); err != nil {
		t.Fatal(err)
	}
	var service corev1.Service
	if err := apiClient.Get(ctx, childKey, &service); err != nil {
		t.Fatal(err)
	}
	var deployment appsv1.Deployment
	if err := apiClient.Get(ctx, childKey, &deployment); err != nil {
		t.Fatal(err)
	}
	if err := apiClient.Get(ctx, key, relay); err != nil {
		t.Fatal(err)
	}
	published := relay.Status.DeepCopy()

	t.Log("Add the block in an edit that leaves the setting in the podTemplate")
	relay.Generation = 2
	relay.Spec.GlobalDiscovery = &v1alpha1.DynamoPoolRelayGlobalDiscovery{URL: "http://discovery:8080/", Region: "us-east-1"}
	if err := apiClient.Update(ctx, relay); err != nil {
		t.Fatal(err)
	}
	if _, err := r.Reconcile(ctx, ctrl.Request{NamespacedName: key}); err != nil {
		t.Fatal(err)
	}

	t.Log("The Relay keeps running as last published, and its status reports the conflict")
	var keptService corev1.Service
	if err := apiClient.Get(ctx, childKey, &keptService); err != nil {
		t.Fatalf("the conflict withdrew the Relay Service: %v", err)
	}
	var keptDeployment appsv1.Deployment
	if err := apiClient.Get(ctx, childKey, &keptDeployment); err != nil {
		t.Fatalf("the conflict withdrew the Relay Deployment: %v", err)
	}
	if !reflect.DeepEqual(service, keptService) || !reflect.DeepEqual(deployment, keptDeployment) {
		t.Fatal("the conflict changed the published Relay")
	}
	if err := apiClient.Get(ctx, key, relay); err != nil {
		t.Fatal(err)
	}
	condition := meta.FindStatusCondition(relay.Status.Conditions, "Ready")
	if condition == nil || condition.Status != metav1.ConditionFalse || condition.Reason != "InvalidConfiguration" ||
		condition.ObservedGeneration != 2 || !strings.Contains(condition.Message, "env DYN_RELAY_GLOBAL_DISCOVERY_URL is reserved") {
		t.Fatalf("the conflict was not reported: %+v", relay.Status)
	}
	if relay.Status.ObservedGeneration != published.ObservedGeneration || relay.Status.Endpoint != published.Endpoint ||
		relay.Status.AvailableReplicas != published.AvailableReplicas {
		t.Fatalf("the conflict changed the published status: before=%+v after=%+v", *published, relay.Status)
	}

	t.Log("Removing the setting registers the pool with the block's settings")
	relay.Generation = 3
	relay.Spec.PodTemplate.Spec.Containers[0].Env = nil
	if err := apiClient.Update(ctx, relay); err != nil {
		t.Fatal(err)
	}
	if _, err := r.Reconcile(ctx, ctrl.Request{NamespacedName: key}); err != nil {
		t.Fatal(err)
	}
	if err := apiClient.Get(ctx, childKey, &deployment); err != nil {
		t.Fatal(err)
	}
	want := map[string]string{
		"DYN_RELAY_GLOBAL_DISCOVERY_URL": "http://discovery:8080/",
		"DYN_RELAY_ROUTING_POOL":         "east/inference/green",
		"DYN_RELAY_ROUTING_POOL_REGION":  "us-east-1",
	}
	if got := registrationEnvOf(t, &deployment); !maps.Equal(got, want) {
		t.Fatalf("the Relay registers with %v, want %v", got, want)
	}
	if err := apiClient.Get(ctx, key, relay); err != nil {
		t.Fatal(err)
	}
	if relay.Status.ObservedGeneration != 3 {
		t.Fatalf("the generation without the conflict was not observed: %+v", relay.Status)
	}
}

func TestApplyFailureWithdrawsStaleReadiness(t *testing.T) {
	ctx := context.Background()
	scheme := runtime.NewScheme()
	for _, add := range []func(*runtime.Scheme) error{
		v1alpha1.AddToScheme, v1beta1.AddToScheme, appsv1.AddToScheme, corev1.AddToScheme, rbacv1.AddToScheme,
	} {
		if err := add(scheme); err != nil {
			t.Fatal(err)
		}
	}
	key := types.NamespacedName{Namespace: "inference", Name: "green"}
	relay := &v1alpha1.DynamoPoolRelay{
		Name: key.Name, Namespace: key.Namespace, UID: "relay-uid", Generation: 2,
		Spec: relaySpec("east"),
	}
	dgd := &v1beta1.DynamoGraphDeployment{
		Name: key.Name, Namespace: key.Namespace,
		Spec: v1beta1.DynamoGraphDeploymentSpec{Components: []v1beta1.DynamoComponentDeploymentSharedSpec{
			{ComponentName: "decode", ComponentType: v1beta1.ComponentTypeWorker},
		}},
		Status: v1beta1.DynamoGraphDeploymentStatus{Components: map[string]v1beta1.ComponentReplicaStatus{
			"decode": {RuntimeNamespace: "green-runtime"},
		}},
	}
	childKey := types.NamespacedName{Namespace: key.Namespace, Name: multicluster.PoolRelayServiceName(key.Name)}
	denyDeployment := false
	apiClient := fake.NewClientBuilder().WithScheme(scheme).
		WithStatusSubresource(relay, dgd, &appsv1.Deployment{}).
		WithObjects(relay, dgd).
		WithInterceptorFuncs(interceptor.Funcs{
			Create: func(ctx context.Context, c client.WithWatch, obj client.Object, opts ...client.CreateOption) error {
				if _, ok := obj.(*appsv1.Deployment); ok && denyDeployment {
					return errors.New("admission denied Relay Deployment")
				}
				return c.Create(ctx, obj, opts...)
			},
		}).Build()
	r := &reconciler{Client: apiClient, scheme: scheme}
	t.Log("Publish the Relay and mark the current generation ready")
	if _, err := r.Reconcile(ctx, ctrl.Request{NamespacedName: key}); err != nil {
		t.Fatal(err)
	}
	var deployment appsv1.Deployment
	if err := apiClient.Get(ctx, childKey, &deployment); err != nil {
		t.Fatal(err)
	}
	deployment.Status.ObservedGeneration = deployment.Generation
	deployment.Status.Replicas = 2
	deployment.Status.UpdatedReplicas = 2
	deployment.Status.AvailableReplicas = 2
	if err := apiClient.Status().Update(ctx, &deployment); err != nil {
		t.Fatal(err)
	}
	if _, err := r.Reconcile(ctx, ctrl.Request{NamespacedName: key}); err != nil {
		t.Fatal(err)
	}
	if err := apiClient.Get(ctx, key, relay); err != nil {
		t.Fatal(err)
	}
	if !meta.IsStatusConditionTrue(relay.Status.Conditions, "Ready") {
		t.Fatal("Relay did not become ready")
	}
	observedGeneration := relay.Status.ObservedGeneration

	t.Log("An admission failure after Deployment loss clears stale readiness")
	if err := apiClient.Delete(ctx, &deployment); err != nil {
		t.Fatal(err)
	}
	denyDeployment = true
	if _, err := r.Reconcile(ctx, ctrl.Request{NamespacedName: key}); err == nil || !strings.Contains(err.Error(), "admission denied") {
		t.Fatalf("expected Deployment admission error, got %v", err)
	}
	if err := apiClient.Get(ctx, key, relay); err != nil {
		t.Fatal(err)
	}
	condition := meta.FindStatusCondition(relay.Status.Conditions, "Ready")
	if condition == nil || condition.Status != metav1.ConditionFalse || condition.Reason != "ReconcileFailed" ||
		relay.Status.Endpoint != "" || relay.Status.AvailableReplicas != 0 || relay.Status.ObservedGeneration != observedGeneration {
		t.Fatalf("Relay kept stale readiness after apply failure: %+v", relay.Status)
	}
}

func TestWithdrawUsesVerifiedUIDAndObservesGenerationOnlyOnSuccess(t *testing.T) {
	ctx := context.Background()
	scheme := runtime.NewScheme()
	for _, add := range []func(*runtime.Scheme) error{v1alpha1.AddToScheme, appsv1.AddToScheme, corev1.AddToScheme} {
		if err := add(scheme); err != nil {
			t.Fatal(err)
		}
	}
	relay := &v1alpha1.DynamoPoolRelay{
		Name: "green", Namespace: "inference", UID: "relay-uid", Generation: 3,
		Spec:   relaySpec("east"),
		Status: v1alpha1.DynamoPoolRelayStatus{ObservedGeneration: 2},
	}
	childKey := types.NamespacedName{Name: multicluster.PoolRelayServiceName(relay.Name), Namespace: relay.Namespace}
	service := &corev1.Service{Name: childKey.Name, Namespace: childKey.Namespace, UID: "old-service"}
	if err := controllerutil.SetControllerReference(relay, service, scheme); err != nil {
		t.Fatal(err)
	}
	var deleteUID *types.UID
	failDelete := true
	apiClient := fake.NewClientBuilder().WithScheme(scheme).WithStatusSubresource(relay).
		WithObjects(relay, service).
		WithInterceptorFuncs(interceptor.Funcs{
			Delete: func(ctx context.Context, c client.WithWatch, obj client.Object, opts ...client.DeleteOption) error {
				deleteUID = (&client.DeleteOptions{}).ApplyOptions(opts).Preconditions.UID
				if failDelete {
					return errors.New("delete failed")
				}
				return c.Delete(ctx, obj, opts...)
			},
		}).Build()
	r := &reconciler{Client: apiClient, scheme: scheme}

	t.Log("Withdraw while the API server refuses the delete: the error is returned, the delete is bound to the " +
		"checked Service UID, and generation 3 is not observed")
	if _, err := r.withdraw(ctx, relay, "DGDNotFound", "DGD is missing"); err == nil || !strings.Contains(err.Error(), "delete failed") {
		t.Fatalf("expected deletion error, got %v", err)
	}
	if deleteUID == nil || *deleteUID != service.UID {
		t.Fatalf("deletion was not bound to the checked Service UID: %v", deleteUID)
	}
	if err := apiClient.Get(ctx, types.NamespacedName{Name: relay.Name, Namespace: relay.Namespace}, relay); err != nil {
		t.Fatal(err)
	}
	if relay.Status.ObservedGeneration != 2 || meta.IsStatusConditionTrue(relay.Status.Conditions, "Ready") {
		t.Fatalf("failed withdrawal acknowledged generation 3: %+v", relay.Status)
	}

	t.Log("Withdraw once the delete succeeds: generation 3 is observed")
	failDelete = false
	if _, err := r.withdraw(ctx, relay, "DGDNotFound", "DGD is missing"); err != nil {
		t.Fatal(err)
	}
	if err := apiClient.Get(ctx, client.ObjectKeyFromObject(relay), relay); err != nil {
		t.Fatal(err)
	}
	if relay.Status.ObservedGeneration != 3 {
		t.Fatalf("successful withdrawal left observedGeneration at %d, want 3", relay.Status.ObservedGeneration)
	}
}

func TestPrerequisiteOwnershipConflictWithdrawsRelay(t *testing.T) {
	ctx := context.Background()
	scheme := runtime.NewScheme()
	for _, add := range []func(*runtime.Scheme) error{
		v1alpha1.AddToScheme, v1beta1.AddToScheme, appsv1.AddToScheme, corev1.AddToScheme, rbacv1.AddToScheme,
	} {
		if err := add(scheme); err != nil {
			t.Fatal(err)
		}
	}
	key := types.NamespacedName{Namespace: "inference", Name: "green"}
	childKey := types.NamespacedName{Namespace: key.Namespace, Name: multicluster.PoolRelayServiceName(key.Name)}
	relay := &v1alpha1.DynamoPoolRelay{
		Name: key.Name, Namespace: key.Namespace, UID: "relay-uid",
		Spec: relaySpec("east"),
	}
	dgd := &v1beta1.DynamoGraphDeployment{
		Name: key.Name, Namespace: key.Namespace,
		Spec: v1beta1.DynamoGraphDeploymentSpec{Components: []v1beta1.DynamoComponentDeploymentSharedSpec{
			{ComponentName: "decode", ComponentType: v1beta1.ComponentTypeWorker},
		}},
		Status: v1beta1.DynamoGraphDeploymentStatus{Components: map[string]v1beta1.ComponentReplicaStatus{
			"decode": {RuntimeNamespace: "green-runtime"},
		}},
	}
	apiClient := fake.NewClientBuilder().WithScheme(scheme).
		WithStatusSubresource(relay, dgd, &appsv1.Deployment{}).
		WithObjects(relay, dgd).Build()
	r := &reconciler{Client: apiClient, scheme: scheme}
	reconcile := func() error {
		_, err := r.Reconcile(ctx, ctrl.Request{NamespacedName: key})
		return err
	}
	if err := reconcile(); err != nil {
		t.Fatal(err)
	}
	var deployment appsv1.Deployment
	if err := apiClient.Get(ctx, childKey, &deployment); err != nil {
		t.Fatal(err)
	}
	deployment.Status.ObservedGeneration = deployment.Generation
	deployment.Status.UpdatedReplicas = 2
	deployment.Status.Replicas = 3
	deployment.Status.AvailableReplicas = 2
	if err := apiClient.Status().Update(ctx, &deployment); err != nil {
		t.Fatal(err)
	}
	if err := reconcile(); err != nil {
		t.Fatal(err)
	}
	if err := apiClient.Get(ctx, key, relay); err != nil {
		t.Fatal(err)
	}
	if meta.IsStatusConditionTrue(relay.Status.Conditions, "Ready") {
		t.Fatal("old surge replica was counted as current listener readiness")
	}
	if err := apiClient.Get(ctx, childKey, &deployment); err != nil {
		t.Fatal(err)
	}
	deployment.Status.Replicas = 2
	if err := apiClient.Status().Update(ctx, &deployment); err != nil {
		t.Fatal(err)
	}
	if err := reconcile(); err != nil {
		t.Fatal(err)
	}
	if err := apiClient.Get(ctx, key, relay); err != nil {
		t.Fatal(err)
	}
	if condition := meta.FindStatusCondition(relay.Status.Conditions, "Ready"); condition == nil || condition.Status != metav1.ConditionTrue {
		t.Fatalf("Relay was not ready before the collision: %+v", relay.Status)
	}

	var serviceAccount corev1.ServiceAccount
	if err := apiClient.Get(ctx, childKey, &serviceAccount); err != nil {
		t.Fatal(err)
	}
	if err := apiClient.Delete(ctx, &serviceAccount); err != nil {
		t.Fatal(err)
	}
	foreign := &corev1.ServiceAccount{Name: childKey.Name, Namespace: childKey.Namespace}
	if err := apiClient.Create(ctx, foreign); err != nil {
		t.Fatal(err)
	}
	if err := apiClient.Get(ctx, key, dgd); err != nil {
		t.Fatal(err)
	}
	component := dgd.Status.Components["decode"]
	component.RuntimeNamespace = "green-runtime-next"
	dgd.Status.Components["decode"] = component
	if err := apiClient.Status().Update(ctx, dgd); err != nil {
		t.Fatal(err)
	}
	if err := reconcile(); err == nil || !strings.Contains(err.Error(), "not owned") {
		t.Fatalf("expected ServiceAccount ownership conflict, got %v", err)
	}
	var service corev1.Service
	if err := apiClient.Get(ctx, childKey, &service); !apierrors.IsNotFound(err) {
		t.Fatalf("Relay Service remained published: %v", err)
	}
	if err := apiClient.Get(ctx, childKey, &deployment); !apierrors.IsNotFound(err) {
		t.Fatalf("Relay Deployment remained active: %v", err)
	}
	if err := apiClient.Get(ctx, childKey, foreign); err != nil {
		t.Fatalf("foreign ServiceAccount was removed: %v", err)
	}
	if err := apiClient.Get(ctx, key, relay); err != nil {
		t.Fatal(err)
	}
	if condition := meta.FindStatusCondition(relay.Status.Conditions, "Ready"); condition == nil || condition.Status != metav1.ConditionFalse || condition.Reason != "ResourceOwnershipConflict" || relay.Status.Endpoint != "" {
		t.Fatalf("Relay still advertises readiness: %+v", relay.Status)
	}
}

func TestWithdrawCleansOwnedDeploymentAfterForeignService(t *testing.T) {
	t.Log("Keep the foreign Service but delete the owned Deployment and withdraw Relay readiness")
	ctx := context.Background()
	scheme := runtime.NewScheme()
	for _, add := range []func(*runtime.Scheme) error{v1alpha1.AddToScheme, appsv1.AddToScheme, corev1.AddToScheme} {
		if err := add(scheme); err != nil {
			t.Fatal(err)
		}
	}
	relayMeta := metav1.ObjectMeta{Name: "green", Namespace: "inference", UID: "relay-uid"}
	relay := &v1alpha1.DynamoPoolRelay{
		ObjectMeta: relayMeta,
		Spec:       relaySpec("east"),
	}
	key := types.NamespacedName{Name: multicluster.PoolRelayServiceName(relay.Name), Namespace: relay.Namespace}
	resourceMeta := metav1.ObjectMeta{Name: key.Name, Namespace: key.Namespace}
	foreignService := &corev1.Service{ObjectMeta: resourceMeta}
	deployment := &appsv1.Deployment{ObjectMeta: resourceMeta}
	if err := controllerutil.SetControllerReference(relay, deployment, scheme); err != nil {
		t.Fatal(err)
	}
	apiClient := fake.NewClientBuilder().WithScheme(scheme).WithStatusSubresource(relay).
		WithObjects(relay, foreignService, deployment).Build()
	r := &reconciler{Client: apiClient, scheme: scheme}
	if _, err := r.withdraw(ctx, relay, "DGDNotFound", "DGD is missing"); err == nil || !strings.Contains(err.Error(), "not owned") {
		t.Fatalf("expected foreign Service conflict, got %v", err)
	}
	if err := apiClient.Get(ctx, key, foreignService); err != nil {
		t.Fatalf("foreign Service was removed: %v", err)
	}
	if err := apiClient.Get(ctx, key, deployment); !apierrors.IsNotFound(err) {
		t.Fatalf("owned Deployment remains: %v", err)
	}
	if err := apiClient.Get(ctx, types.NamespacedName{Name: relay.Name, Namespace: relay.Namespace}, relay); err != nil {
		t.Fatal(err)
	}
	if condition := meta.FindStatusCondition(relay.Status.Conditions, "Ready"); condition == nil || condition.Status != metav1.ConditionFalse || condition.Reason != "DGDNotFound" {
		t.Fatalf("Relay still advertises readiness: %+v", relay.Status)
	}
}
