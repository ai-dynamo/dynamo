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
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"reflect"
	"regexp"
	"slices"
	"strings"
	"testing"

	configv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/config/v1alpha1"
	configvalidation "github.com/ai-dynamo/dynamo/deploy/operator/api/config/validation"
	v1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1alpha1"
	v1beta1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	commonconsts "github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/multicluster"
	appsv1 "k8s.io/api/apps/v1"
	corev1 "k8s.io/api/core/v1"
	rbacv1 "k8s.io/api/rbac/v1"
	apiextensionsv1 "k8s.io/apiextensions-apiserver/pkg/apis/apiextensions/v1"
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
	"sigs.k8s.io/yaml"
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
	r := &reconciler{Client: client, scheme: scheme, defaultBackend: configv1alpha1.DiscoveryBackendKubernetes}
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
	t.Log("Relay listens for frontend load in the DGD base namespace while workers use a suffixed namespace")
	foundNamespace := false
	for _, item := range deployment.Spec.Template.Spec.Containers[0].Env {
		if item.Name == "DYN_NAMESPACE" {
			foundNamespace = true
			if item.Value != "inference-green" {
				t.Fatalf("unexpected Relay runtime namespace: %q", item.Value)
			}
		}
	}
	if !foundNamespace {
		t.Fatal("Relay runtime namespace was not configured")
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
	if err := client.Get(ctx, key, dgd); err != nil {
		t.Fatal(err)
	}
	dgd.Status.Components["decode"] = v1beta1.ComponentReplicaStatus{RuntimeNamespace: "green-runtime-next"}
	if err := client.Status().Update(ctx, dgd); err != nil {
		t.Fatal(err)
	}
	t.Log("Follow the worker runtime namespace without rolling Relay Pods")
	if _, err := r.Reconcile(ctx, ctrl.Request{NamespacedName: key}); err != nil {
		t.Fatal(err)
	}
	if err := client.Get(ctx, childKey, &sources); err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal([]byte(sources.Data["sources.json"]), &sourceDocument); err != nil {
		t.Fatal(err)
	}
	if len(sourceDocument.Sources) != 1 || sourceDocument.Sources[0].Namespace != "green-runtime-next" || sourceDocument.ConnectionRevision != connectionRevision {
		t.Fatalf("Relay did not follow the worker runtime namespace: %s", sources.Data["sources.json"])
	}
	if err := client.Get(ctx, childKey, &deployment); err != nil {
		t.Fatal(err)
	}
	if deployment.ResourceVersion != deploymentVersion {
		t.Fatal("changing the source file unexpectedly rolled the Relay Deployment")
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

	t.Log("Keep the Service when explicit runtime settings override container-mode defaults")
	if err := client.Get(ctx, key, dgd); err != nil {
		t.Fatal(err)
	}
	dgd.Annotations = map[string]string{commonconsts.KubeAnnotationDynamoKubeDiscoveryMode: "container"}
	for i := range dgd.Spec.Components {
		dgd.Spec.Components[i].PodTemplate = &corev1.PodTemplateSpec{Spec: corev1.PodSpec{Containers: []corev1.Container{{
			Name: commonconsts.MainContainerName,
			Env:  []corev1.EnvVar{{Name: "DYN_KUBE_DISCOVERY_MODE", Value: "pod"}},
		}}}}
	}
	if err := client.Update(ctx, dgd); err != nil {
		t.Fatal(err)
	}
	if _, err := r.Reconcile(ctx, ctrl.Request{NamespacedName: key}); err != nil {
		t.Fatal(err)
	}
	if err := client.Get(ctx, childKey, &service); err != nil {
		t.Fatalf("Relay Service was withdrawn despite explicit pod-mode discovery: %v", err)
	}
	t.Log("Withdraw the Service when no runtime override remains")
	if err := client.Get(ctx, key, dgd); err != nil {
		t.Fatal(err)
	}
	for i := range dgd.Spec.Components {
		dgd.Spec.Components[i].PodTemplate = nil
	}
	if err := client.Update(ctx, dgd); err != nil {
		t.Fatal(err)
	}
	if _, err := r.Reconcile(ctx, ctrl.Request{NamespacedName: key}); err != nil {
		t.Fatal(err)
	}
	if err := client.Get(ctx, childKey, &service); err == nil {
		t.Fatal("Relay Service remained published for container-mode discovery")
	}
	if err := client.Get(ctx, key, relay); err != nil {
		t.Fatal(err)
	}
	if condition := meta.FindStatusCondition(relay.Status.Conditions, "Ready"); condition == nil || condition.Reason != "UnsupportedDiscovery" {
		t.Fatalf("unexpected status for container-mode discovery: %+v", relay.Status)
	}
	if err := client.Get(ctx, key, dgd); err != nil {
		t.Fatal(err)
	}
	dgd.Annotations = nil
	if err := client.Update(ctx, dgd); err != nil {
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
			"decode": {RuntimeNamespace: "inference-green-previoushash"},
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

func TestDiscoveryModeFollowsPodTemplatePrecedence(t *testing.T) {
	t.Log("DGD spec annotations override metadata discovery defaults")
	dgdMeta := metav1.ObjectMeta{Annotations: map[string]string{
		commonconsts.KubeAnnotationDynamoKubeDiscoveryMode: "pod",
	}}
	dgd := &v1beta1.DynamoGraphDeployment{
		ObjectMeta: dgdMeta,
		Spec: v1beta1.DynamoGraphDeploymentSpec{
			Annotations: map[string]string{commonconsts.KubeAnnotationDynamoKubeDiscoveryMode: "container"},
			Components: []v1beta1.DynamoComponentDeploymentSharedSpec{{
				ComponentName: "decode", ComponentType: v1beta1.ComponentTypeWorker,
			}},
		},
	}
	if supported, err := supportsPodDiscovery(dgd, configv1alpha1.DiscoveryBackendKubernetes); err != nil || supported {
		t.Fatal("container-mode workers were accepted as pod-mode")
	}

	t.Log("A component PodTemplate overrides the DGD discovery default")
	podMeta := metav1.ObjectMeta{Annotations: map[string]string{
		commonconsts.KubeAnnotationDynamoKubeDiscoveryMode: "pod",
	}}
	dgd.Spec.Components[0].PodTemplate = &corev1.PodTemplateSpec{ObjectMeta: podMeta}
	if supported, err := supportsPodDiscovery(dgd, configv1alpha1.DiscoveryBackendKubernetes); err != nil || !supported {
		t.Fatalf("effective pod-mode setting was rejected: %v", err)
	}
	dgd.Spec.Annotations = nil
	if supported, err := supportsPodDiscovery(dgd, configv1alpha1.DiscoveryBackendKubernetes); err != nil || !supported {
		t.Fatal("consistent pod-mode discovery was rejected")
	}
	dgd.Spec.Components[0].PodTemplate.Annotations[commonconsts.KubeAnnotationDynamoKubeDiscoveryMode] = "container"
	dgd.Spec.Components[0].PodTemplate.Spec.Containers = []corev1.Container{{Name: commonconsts.MainContainerName, Env: []corev1.EnvVar{{Name: "DYN_KUBE_DISCOVERY_MODE", Value: "pod"}}}}
	if supported, err := supportsPodDiscovery(dgd, configv1alpha1.DiscoveryBackendKubernetes); err != nil || !supported {
		t.Fatalf("explicit pod mode did not override container-mode annotation: supported=%t err=%v", supported, err)
	}
	dgd.Spec.Components[0].PodTemplate.Annotations[commonconsts.KubeAnnotationDynamoKubeDiscoveryMode] = "pod"
	dgd.Spec.Components[0].PodTemplate.Spec.Containers = nil
	dgd.Annotations[commonconsts.KubeAnnotationDynamoDiscoveryBackend] = "etcd"
	if supported, err := supportsPodDiscovery(dgd, configv1alpha1.DiscoveryBackendKubernetes); err != nil || supported {
		t.Fatal("Grove's non-Kubernetes DGD backend was accepted")
	}
	dgd.Annotations = nil
	dgd.Spec.Components[0].PodTemplate.Spec.Containers = []corev1.Container{{Name: commonconsts.MainContainerName, Env: []corev1.EnvVar{{Name: "DYN_KUBE_DISCOVERY_MODE", Value: "container"}}}}
	if supported, err := supportsPodDiscovery(dgd, configv1alpha1.DiscoveryBackendKubernetes); err != nil || supported {
		t.Fatal("component environment override to container mode was accepted")
	}
	dgd.Spec.Components[0].PodTemplate.Spec.Containers = nil
	dgd.Spec.Env = []corev1.EnvVar{{Name: commonconsts.DynamoDiscoveryBackendEnvVar, Value: "etcd"}}
	if supported, err := supportsPodDiscovery(dgd, configv1alpha1.DiscoveryBackendKubernetes); err != nil || supported {
		t.Fatal("DGD environment override to etcd was accepted")
	}
	dgd.Spec.Components[0].PodTemplate.Spec.Containers = []corev1.Container{{Name: commonconsts.MainContainerName, Env: []corev1.EnvVar{{Name: commonconsts.DynamoDiscoveryBackendEnvVar, Value: "kubernetes"}}}}
	if supported, err := supportsPodDiscovery(dgd, configv1alpha1.DiscoveryBackendKubernetes); err != nil || !supported {
		t.Fatalf("runtime override of DGD environment was rejected: %v", err)
	}

	t.Log("Check every authored role template and its runtime init container")
	dgd.Spec.Env = nil
	dgd.Spec.Components[0].PodTemplate = nil
	dgd.Spec.Components[0].Roles = []v1beta1.ComponentRoleSpec{
		{Name: "leader", PodTemplate: &corev1.PodTemplateSpec{Spec: corev1.PodSpec{
			Containers: []corev1.Container{{Name: commonconsts.MainContainerName}},
		}}},
		{Name: "worker", PodTemplate: &corev1.PodTemplateSpec{Spec: corev1.PodSpec{
			Containers: []corev1.Container{{Name: commonconsts.MainContainerName}},
			InitContainers: []corev1.Container{{Name: commonconsts.RuntimeContainerName, Env: []corev1.EnvVar{
				{Name: "DYN_KUBE_DISCOVERY_MODE", Value: "container"},
			}}},
		}}},
	}
	if supported, err := supportsPodDiscovery(dgd, configv1alpha1.DiscoveryBackendKubernetes); err != nil || supported {
		t.Fatalf("container-mode role runtime was accepted: supported=%t err=%v", supported, err)
	}
	dgd.Spec.Components[0].Roles[1].PodTemplate.Spec.InitContainers[0].Env[0].Value = "pod"
	if supported, err := supportsPodDiscovery(dgd, configv1alpha1.DiscoveryBackendKubernetes); err != nil || !supported {
		t.Fatalf("pod-mode role runtimes were rejected: supported=%t err=%v", supported, err)
	}
}

func TestDiscoveryResolvesSemanticEnvironment(t *testing.T) {
	for _, tc := range []struct {
		name     string
		general  []corev1.EnvVar
		authored []corev1.EnvVar
		want     bool
		wantOld  bool
	}{
		{name: "cross layer mode", general: []corev1.EnvVar{{Name: "DYN_KUBE_DISCOVERY_MODE", Value: "$(MODE)"}}, authored: []corev1.EnvVar{{Name: "MODE", Value: "pod"}}, want: true},
		{name: "cross layer backend", general: []corev1.EnvVar{{Name: "DYN_DISCOVERY_BACKEND", Value: "$(BACKEND)"}}, authored: []corev1.EnvVar{{Name: "BACKEND", Value: "kubernetes"}}, want: true},
		{name: "same layer alias without main", general: []corev1.EnvVar{{Name: "MODE", Value: "pod"}, {Name: "DYN_KUBE_DISCOVERY_MODE", Value: "$(MODE)"}}, want: true},
		{name: "container mode without main", general: []corev1.EnvVar{{Name: "DYN_KUBE_DISCOVERY_MODE", Value: "container"}}},
		{name: "other backend without main", general: []corev1.EnvVar{{Name: "DYN_DISCOVERY_BACKEND", Value: "etcd"}}},
		{name: "unknown mode", general: []corev1.EnvVar{{Name: "DYN_KUBE_DISCOVERY_MODE", Value: "$(PROVIDER_MODE)"}}},
		{name: "opaque mode", general: []corev1.EnvVar{{Name: "DYN_KUBE_DISCOVERY_MODE", ValueFrom: &corev1.EnvVarSource{ConfigMapKeyRef: &corev1.ConfigMapKeySelector{Name: "discovery", Key: "mode"}}}}},
		{name: "container override", general: []corev1.EnvVar{{Name: "DYN_KUBE_DISCOVERY_MODE", Value: "container"}}, authored: []corev1.EnvVar{{Name: "DYN_KUBE_DISCOVERY_MODE", Value: "pod"}}, want: true, wantOld: true},
		{name: "literal discovery survives unrelated pending cycle", general: []corev1.EnvVar{{Name: "DYN_KUBE_DISCOVERY_MODE", Value: "pod"}, {Name: "DYNAMO_RANK", Value: "$(USER)"}}, authored: []corev1.EnvVar{{Name: "USER", Value: "$(DYNAMO_RANK)"}}, want: true, wantOld: true},
	} {
		for _, origin := range []string{"1.8.0", "1.7.99", ""} {
			t.Run(tc.name+"/origin="+origin, func(t *testing.T) {
				t.Log("Observe graph/container sources without changing authored configuration")
				component := v1beta1.DynamoComponentDeploymentSharedSpec{ComponentName: "worker", ComponentType: v1beta1.ComponentTypeWorker}
				if tc.authored != nil {
					component.PodTemplate = &corev1.PodTemplateSpec{Spec: corev1.PodSpec{Containers: []corev1.Container{{Name: commonconsts.MainContainerName, Env: tc.authored}}}}
				}
				dgd := &v1beta1.DynamoGraphDeployment{Annotations: map[string]string{commonconsts.KubeAnnotationDynamoOperatorOriginVersion: origin},
					Spec: v1beta1.DynamoGraphDeploymentSpec{Env: tc.general, Components: []v1beta1.DynamoComponentDeploymentSharedSpec{component}},
				}
				original := dgd.DeepCopy()
				supported, err := supportsPodDiscovery(dgd, configv1alpha1.DiscoveryBackendKubernetes)
				if err != nil {
					t.Fatal(err)
				}
				want := tc.want
				if origin != "1.8.0" {
					want = tc.wantOld
				}
				if supported != want {
					t.Fatalf("supported=%t, want=%t", supported, want)
				}
				if !reflect.DeepEqual(original, dgd) {
					t.Fatal("discovery lookup mutated the DGD")
				}
			})
		}
	}
}

func TestDiscoveryUsesPreservedServiceAnnotationsAndHubEnvironment(t *testing.T) {
	alpha := &v1alpha1.DynamoGraphDeployment{
		Spec: v1alpha1.DynamoGraphDeploymentSpec{Services: map[string]*v1alpha1.DynamoComponentDeploymentSharedSpec{
			"decode": {
				ServiceName:   "decode",
				ComponentType: "worker",
				Annotations:   map[string]string{commonconsts.KubeAnnotationDynamoKubeDiscoveryMode: "container"},
				Envs:          []corev1.EnvVar{{Name: "DYN_KUBE_DISCOVERY_MODE", Value: "container"}},
			},
		}},
	}
	var hub v1beta1.DynamoGraphDeployment
	if err := alpha.ConvertTo(&hub); err != nil {
		t.Fatal(err)
	}
	if supported, err := supportsPodDiscovery(&hub, configv1alpha1.DiscoveryBackendKubernetes); err != nil || supported {
		t.Fatalf("legacy service container-mode annotation was ignored: supported=%t err=%v", supported, err)
	}
	if len(hub.Spec.Components) != 1 {
		t.Fatalf("expected one hub component, got %d", len(hub.Spec.Components))
	}
	hub.Spec.Components[0].PodTemplate = &corev1.PodTemplateSpec{Annotations: map[string]string{
		commonconsts.KubeAnnotationDynamoKubeDiscoveryMode: "pod",
	}, Spec: corev1.PodSpec{Containers: []corev1.Container{{
		Name: commonconsts.MainContainerName,
		Env:  []corev1.EnvVar{{Name: "DYN_KUBE_DISCOVERY_MODE", Value: "pod"}},
	}}}}
	if supported, err := supportsPodDiscovery(&hub, configv1alpha1.DiscoveryBackendKubernetes); err != nil || !supported {
		t.Fatalf("hub PodTemplate did not override preserved alpha settings: supported=%t err=%v", supported, err)
	}
}

func TestDiscoveryUsesEffectiveLayeredDefinitions(t *testing.T) {
	for _, origin := range []string{"1.8.0", "1.7.0", "1.6.0", ""} {
		for _, runtimeSidecar := range []bool{false, true} {
			for _, sourcedOverride := range []bool{false, true} {
				t.Run(fmt.Sprintf("origin=%s/runtime=%t/sourced=%t", origin, runtimeSidecar, sourcedOverride), func(t *testing.T) {
					t.Log("A container definition replaces a graph-level valueFrom before discovery is inspected")
					sourced := &corev1.EnvVarSource{ConfigMapKeyRef: &corev1.ConfigMapKeySelector{
						Name: "discovery", Key: "value",
					}}
					runtime := corev1.Container{Name: "main", Image: "engine:test", Env: []corev1.EnvVar{
						{Name: commonconsts.DynamoDiscoveryBackendEnvVar, Value: "kubernetes"},
						{Name: "DYN_KUBE_DISCOVERY_MODE", Value: "pod"},
					}}
					if sourcedOverride {
						runtime.Env[1] = corev1.EnvVar{Name: "DYN_KUBE_DISCOVERY_MODE", ValueFrom: sourced.DeepCopy()}
					}
					pod := &corev1.PodTemplateSpec{Spec: corev1.PodSpec{Containers: []corev1.Container{runtime}}}
					if runtimeSidecar {
						runtime.Name = "runtime"
						policy := corev1.ContainerRestartPolicyAlways
						runtime.RestartPolicy = &policy
						pod.Spec.Containers = []corev1.Container{{Name: "main", Image: "engine:test"}}
						pod.Spec.InitContainers = []corev1.Container{runtime}
					}
					dgd := &v1beta1.DynamoGraphDeployment{Annotations: map[string]string{commonconsts.KubeAnnotationDynamoOperatorOriginVersion: origin},
						Spec: v1beta1.DynamoGraphDeploymentSpec{
							Env: []corev1.EnvVar{
								{Name: commonconsts.DynamoDiscoveryBackendEnvVar, ValueFrom: sourced.DeepCopy()},
								{Name: "DYN_KUBE_DISCOVERY_MODE", ValueFrom: sourced.DeepCopy()},
							},
							Components: []v1beta1.DynamoComponentDeploymentSharedSpec{{ComponentName: "worker", ComponentType: v1beta1.ComponentTypeWorker, PodTemplate: pod}},
						},
					}
					supported, err := supportsPodDiscovery(dgd, configv1alpha1.DiscoveryBackendKubernetes)
					if err != nil || supported == sourcedOverride {
						t.Fatalf("supported=%t, err=%v; want supported=%t", supported, err, !sourcedOverride)
					}
				})
			}
		}
	}
}

func TestDiscoveryEnvFromHonorsExplicitSettings(t *testing.T) {
	for _, test := range []struct {
		name      string
		mode      string
		env       []corev1.EnvVar
		supported bool
	}{
		{
			name: "explicit pod mode overrides container annotation and envFrom",
			mode: "container",
			env: []corev1.EnvVar{
				{Name: commonconsts.DynamoDiscoveryBackendEnvVar, Value: "kubernetes"},
				{Name: "DYN_KUBE_DISCOVERY_MODE", Value: "pod"},
			},
			supported: true,
		},
		{
			name: "pod discovery overrides envFrom",
			mode: "pod",
			env: []corev1.EnvVar{
				{Name: commonconsts.DynamoDiscoveryBackendEnvVar, Value: "kubernetes"},
				{Name: "DYN_KUBE_DISCOVERY_MODE", Value: "pod"},
			},
			supported: true,
		},
		{
			name: "explicit container mode is rejected",
			mode: "pod",
			env: []corev1.EnvVar{
				{Name: commonconsts.DynamoDiscoveryBackendEnvVar, Value: "kubernetes"},
				{Name: "DYN_KUBE_DISCOVERY_MODE", Value: "container"},
			},
		},
		{
			name: "unspecified mode could come from envFrom",
			mode: "pod",
			env:  []corev1.EnvVar{{Name: commonconsts.DynamoDiscoveryBackendEnvVar, Value: "kubernetes"}},
		},
	} {
		t.Run(test.name, func(t *testing.T) {
			dgd := &v1beta1.DynamoGraphDeployment{Spec: v1beta1.DynamoGraphDeploymentSpec{
				Components: []v1beta1.DynamoComponentDeploymentSharedSpec{{
					ComponentName: "decode", ComponentType: v1beta1.ComponentTypeWorker,
					PodTemplate: &corev1.PodTemplateSpec{Annotations: map[string]string{
						commonconsts.KubeAnnotationDynamoKubeDiscoveryMode: test.mode,
					}, Spec: corev1.PodSpec{Containers: []corev1.Container{{
						Name: commonconsts.MainContainerName,
						Env:  test.env,
						EnvFrom: []corev1.EnvFromSource{{SecretRef: &corev1.SecretEnvSource{
							Name: "worker-credentials",
						}}},
					}}}},
				}},
			}}
			supported, err := supportsPodDiscovery(dgd, configv1alpha1.DiscoveryBackendKubernetes)
			if err != nil || supported != test.supported {
				t.Fatalf("supported=%t, want %t, err=%v", supported, test.supported, err)
			}
		})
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
	}
	_, old, err := render(relay, relay.Spec.ClusterID, []string{"green-runtime"}, configv1alpha1.GlobalDiscoveryConfiguration{})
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
	_, wanted, err := render(relay, relay.Spec.ClusterID, []string{"green-runtime"}, configv1alpha1.GlobalDiscoveryConfiguration{})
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
	r := &reconciler{Client: apiClient, scheme: scheme, defaultBackend: configv1alpha1.DiscoveryBackendKubernetes}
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
	r := &reconciler{Client: apiClient, scheme: scheme, defaultBackend: configv1alpha1.DiscoveryBackendKubernetes}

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

func TestDiscoveryConversionErrorDoesNotWithdrawPublishedRelay(t *testing.T) {
	ctx := context.Background()
	scheme := runtime.NewScheme()
	for _, add := range []func(*runtime.Scheme) error{
		v1alpha1.AddToScheme, v1beta1.AddToScheme, appsv1.AddToScheme, corev1.AddToScheme,
	} {
		if err := add(scheme); err != nil {
			t.Fatal(err)
		}
	}
	key := types.NamespacedName{Name: "green", Namespace: "inference"}
	relay := &v1alpha1.DynamoPoolRelay{Name: key.Name, Namespace: key.Namespace, UID: "relay-uid", Spec: relaySpec("east")}
	dgd := &v1beta1.DynamoGraphDeployment{
		Name: key.Name, Namespace: key.Namespace, Annotations: map[string]string{"nvidia.com/dgd-status": "{"},
		Spec: v1beta1.DynamoGraphDeploymentSpec{Components: []v1beta1.DynamoComponentDeploymentSharedSpec{
			{ComponentName: "decode", ComponentType: v1beta1.ComponentTypeWorker},
		}},
	}
	childKey := types.NamespacedName{Name: multicluster.PoolRelayServiceName(key.Name), Namespace: key.Namespace}
	service := &corev1.Service{Name: childKey.Name, Namespace: childKey.Namespace}
	deployment := &appsv1.Deployment{Name: childKey.Name, Namespace: childKey.Namespace}
	for _, obj := range []client.Object{service, deployment} {
		if err := controllerutil.SetControllerReference(relay, obj, scheme); err != nil {
			t.Fatal(err)
		}
	}
	apiClient := fake.NewClientBuilder().WithScheme(scheme).WithStatusSubresource(relay).WithObjects(relay, dgd, service, deployment).Build()
	r := &reconciler{Client: apiClient, scheme: scheme, defaultBackend: configv1alpha1.DiscoveryBackendKubernetes}
	if _, err := r.Reconcile(ctx, ctrl.Request{NamespacedName: key}); err == nil || !strings.Contains(err.Error(), "nvidia.com/dgd-status") {
		t.Fatalf("expected preserved DGD annotation error, got %v", err)
	}
	if err := apiClient.Get(ctx, childKey, service); err != nil {
		t.Fatalf("Service was withdrawn for an unreadable DGD annotation: %v", err)
	}
	if err := apiClient.Get(ctx, childKey, deployment); err != nil {
		t.Fatalf("Deployment was withdrawn for an unreadable DGD annotation: %v", err)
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
	_, deployment, err := render(relay, relay.Spec.ClusterID, []string{"green-runtime"}, configv1alpha1.GlobalDiscoveryConfiguration{})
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
	if _, _, err := render(relay, relay.Spec.ClusterID, []string{"green-runtime"}, configv1alpha1.GlobalDiscoveryConfiguration{}); err == nil {
		t.Fatal("operator-owned connection revision was accepted")
	}
}

func TestRelayClusterIDRejectsSurroundingWhitespace(t *testing.T) {
	for _, clusterID := range []string{"", " ", " east", "east ", "\teast", "\u00a0east", "\x1ceast"} {
		t.Run(clusterID, func(t *testing.T) {
			t.Log("Reject a cluster ID that the Relay CLI cannot accept")
			relayMeta := metav1.ObjectMeta{Name: "green", Namespace: "inference"}
			relay := &v1alpha1.DynamoPoolRelay{
				ObjectMeta: relayMeta,
				Spec:       relaySpec(clusterID),
			}
			if _, _, err := render(relay, relay.Spec.ClusterID, []string{"green-runtime"}, configv1alpha1.GlobalDiscoveryConfiguration{}); err == nil {
				t.Fatalf("accepted cluster ID %q", clusterID)
			}
		})
	}
}

func TestRelayRegistersWithGlobalDiscovery(t *testing.T) {
	settings := configv1alpha1.GlobalDiscoveryConfiguration{URL: "http://discovery:8080/", Region: "us-west-2"}
	for _, tc := range []struct {
		name string
		// clusterID defaults to east.
		clusterID       string
		globalDiscovery *v1alpha1.DynamoPoolRelayGlobalDiscovery
		settings        configv1alpha1.GlobalDiscoveryConfiguration
		// want are the registration settings that the Relay gets.
		want map[string]string
		// wantArg is the Relay's --cluster-id argument; it defaults to the cluster ID.
		wantArg string
		// wantErr says render fails, and held that it fails only for want of the
		// operator's settings.
		wantErr, held bool
	}{
		{
			name:     "without the block the operator sets nothing",
			settings: settings,
		},
		{
			name:      "without the block, a cluster ID that cannot name a pool still deploys",
			clusterID: "aws/east",
			settings:  settings,
		},
		{
			name: "the operator's settings and the frontends in order, with the pool named after the relay",
			globalDiscovery: &v1alpha1.DynamoPoolRelayGlobalDiscovery{
				Frontends: []string{"https://green-b.example.com", "http://green-a.example.com:8000"},
			},
			settings: settings,
			want: map[string]string{
				"DYN_RELAY_GLOBAL_DISCOVERY_URL":   "http://discovery:8080/",
				"DYN_RELAY_ROUTING_POOL":           "east/inference/green",
				"DYN_RELAY_ROUTING_POOL_REGION":    "us-west-2",
				"DYN_RELAY_ROUTING_POOL_FRONTENDS": "http://green-a.example.com:8000,https://green-b.example.com",
			},
		},
		{
			name:            "no frontends sets no frontends",
			globalDiscovery: &v1alpha1.DynamoPoolRelayGlobalDiscovery{},
			settings:        settings,
			want: map[string]string{
				"DYN_RELAY_GLOBAL_DISCOVERY_URL": "http://discovery:8080/",
				"DYN_RELAY_ROUTING_POOL":         "east/inference/green",
				"DYN_RELAY_ROUTING_POOL_REGION":  "us-west-2",
			},
		},
		{
			name:            "a URL without a region sets no region, which only registrations need",
			globalDiscovery: &v1alpha1.DynamoPoolRelayGlobalDiscovery{},
			settings:        configv1alpha1.GlobalDiscoveryConfiguration{URL: "http://discovery:8080/"},
			want: map[string]string{
				"DYN_RELAY_GLOBAL_DISCOVERY_URL": "http://discovery:8080/",
				"DYN_RELAY_ROUTING_POOL":         "east/inference/green",
			},
		},
		{
			name:      "a $ reaches the Relay as it is, not as a reference to a variable such as POD_NAME",
			clusterID: "$(POD_NAME)",
			globalDiscovery: &v1alpha1.DynamoPoolRelayGlobalDiscovery{
				Frontends: []string{"http://green.example.com/$(POD_UID)"},
			},
			settings: configv1alpha1.GlobalDiscoveryConfiguration{URL: "http://discovery:8080/$(POD_NAMESPACE)/", Region: "$(POD_UID)"},
			want: map[string]string{
				"DYN_RELAY_GLOBAL_DISCOVERY_URL":   "http://discovery:8080/$$(POD_NAMESPACE)/",
				"DYN_RELAY_ROUTING_POOL":           "$$(POD_NAME)/inference/green",
				"DYN_RELAY_ROUTING_POOL_REGION":    "$$(POD_UID)",
				"DYN_RELAY_ROUTING_POOL_FRONTENDS": "http://green.example.com/$$(POD_UID)",
			},
			wantArg: "$$(POD_NAME)",
		},
		{
			name:            "the operator has no settings",
			globalDiscovery: &v1alpha1.DynamoPoolRelayGlobalDiscovery{},
			wantErr:         true,
			held:            true,
		},
		{
			name:            "a cluster ID that cannot name a pool is invalid even without operator settings",
			clusterID:       "aws/east",
			globalDiscovery: &v1alpha1.DynamoPoolRelayGlobalDiscovery{},
			wantErr:         true,
		},
		{
			name:            "a cluster ID with a slash cannot name a pool",
			clusterID:       "aws/east",
			globalDiscovery: &v1alpha1.DynamoPoolRelayGlobalDiscovery{},
			settings:        settings,
			wantErr:         true,
		},
		{
			name:            "a cluster ID with a control character cannot name a pool",
			clusterID:       "ea\x01st",
			globalDiscovery: &v1alpha1.DynamoPoolRelayGlobalDiscovery{},
			settings:        settings,
			wantErr:         true,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Log("Render the relay of DGD green")
			relay := &v1alpha1.DynamoPoolRelay{
				Name: "green", Namespace: "inference",
				Spec: relaySpec(cmp.Or(tc.clusterID, "east")),
			}
			relay.Spec.GlobalDiscovery = tc.globalDiscovery
			_, deployment, err := render(relay, relay.Spec.ClusterID, []string{"green-runtime"}, tc.settings)
			if tc.wantErr {
				if err == nil || errors.Is(err, errGlobalDiscoveryNotConfigured) != tc.held {
					t.Fatalf("render error = %v, want held = %v", err, tc.held)
				}
				return
			}
			if err != nil {
				t.Fatalf("render: %v", err)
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

func TestAMissingClusterIDHoldsOnlyAValidRelay(t *testing.T) {
	t.Log("Render a relay with the block, without a cluster ID or the operator's settings")
	relay := &v1alpha1.DynamoPoolRelay{
		Name: "green", Namespace: "inference",
		Spec: relaySpec(""),
	}
	relay.Spec.GlobalDiscovery = &v1alpha1.DynamoPoolRelayGlobalDiscovery{}
	none := configv1alpha1.GlobalDiscoveryConfiguration{}
	if _, _, err := render(relay, "", []string{"green-runtime"}, none); !errors.Is(err, errNoClusterID) {
		t.Fatalf("render error = %v, want the missing cluster ID ahead of the missing settings", err)
	}

	t.Log("An invalid spec fails ahead of the missing cluster ID")
	relay.Spec.PodTemplate.Spec.Containers[0].Env = []corev1.EnvVar{{Name: "DYN_CLUSTER_ID", Value: "east"}}
	if _, _, err := render(relay, "", []string{"green-runtime"}, none); err == nil || errors.Is(err, errNoClusterID) {
		t.Fatalf("render error = %v, want the spec error", err)
	}
}

func TestSchemaPatternsAreTheOperatorsChecks(t *testing.T) {
	t.Log("Read the DynamoPoolRelay schema from the generated CRD")
	data, err := os.ReadFile(filepath.Join("..", "..", "..", "config", "crd", "bases", "nvidia.com_dynamopoolrelays.yaml"))
	if err != nil {
		t.Fatal(err)
	}
	crd := &apiextensionsv1.CustomResourceDefinition{}
	if err := yaml.Unmarshal(data, crd); err != nil {
		t.Fatal(err)
	}
	spec := crd.Spec.Versions[0].Schema.OpenAPIV3Schema.Properties["spec"]

	t.Log("clusterId's schema accepts exactly what CheckClusterID accepts")
	clusterID := spec.Properties["clusterId"]
	if clusterID.MaxLength == nil || *clusterID.MaxLength != configvalidation.MaxClusterIDLength {
		t.Fatalf("clusterId's MaxLength is %v, but MaxClusterIDLength is %d", clusterID.MaxLength, configvalidation.MaxClusterIDLength)
	}
	pattern := regexp.MustCompile(clusterID.Pattern)
	for _, value := range []string{"aws-east", "a", "us east", " east", "east\u00a0", "east\x1f", "aws/east", "ea\tst", "ea\u0085st"} {
		if accepted := configvalidation.CheckClusterID(value) == nil; pattern.MatchString(value) != accepted {
			t.Errorf("for %q, the pattern says %v but CheckClusterID says %v", value, !accepted, accepted)
		}
	}

	t.Log("Each frontend must match the pattern that CheckHTTPURL uses for the operator's URL")
	frontends := spec.Properties["globalDiscovery"].Properties["frontends"]
	if frontends.Items == nil || frontends.Items.Schema == nil || frontends.Items.Schema.Pattern != configvalidation.HTTPURLPattern {
		t.Fatalf("the frontends' pattern is not HTTPURLPattern: %+v", frontends.Items)
	}
}

func TestRegistrationNamesAreReservedOnlyWithTheBlock(t *testing.T) {
	settings := configv1alpha1.GlobalDiscoveryConfiguration{URL: "http://discovery:8080/", Region: "us-east-1"}
	for _, name := range registrationEnvNames {
		t.Run(name, func(t *testing.T) {
			t.Log("Without the block, a hand-set value reaches the Relay")
			relay := &v1alpha1.DynamoPoolRelay{
				Name: "green", Namespace: "inference",
				Spec: relaySpec("east"),
			}
			relay.Spec.PodTemplate.Spec.Containers[0].Env = []corev1.EnvVar{{Name: name, Value: "hand-set"}}
			_, deployment, err := render(relay, relay.Spec.ClusterID, []string{"green-runtime"}, settings)
			if err != nil {
				t.Fatalf("render: %v", err)
			}
			if !slices.ContainsFunc(deployment.Spec.Template.Spec.Containers[0].Env, func(item corev1.EnvVar) bool {
				return item.Name == name && item.Value == "hand-set"
			}) {
				t.Fatalf("hand-set %s was not forwarded", name)
			}

			t.Log("With the block, the operator owns the name and refuses a hand-set value, with or without its settings")
			relay.Spec.GlobalDiscovery = &v1alpha1.DynamoPoolRelayGlobalDiscovery{}
			for _, operatorSettings := range []configv1alpha1.GlobalDiscoveryConfiguration{settings, {}} {
				if _, _, err := render(relay, relay.Spec.ClusterID, []string{"green-runtime"}, operatorSettings); err == nil || !strings.Contains(err.Error(), "env "+name+" is reserved") {
					t.Fatalf("hand-set %s next to the block was not refused as reserved: %v", name, err)
				}
			}
		})
	}
}

//nolint:gocyclo // This test follows one Relay through a hold and out of it.
func TestARelayThatRegistersWaitsForTheOperatorsSettings(t *testing.T) {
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
	}
	childKey := types.NamespacedName{Namespace: key.Namespace, Name: multicluster.PoolRelayServiceName(key.Name)}
	apiClient := fake.NewClientBuilder().WithScheme(scheme).
		WithStatusSubresource(relay, dgd, &appsv1.Deployment{}).
		WithObjects(relay, dgd).Build()
	r := &reconciler{Client: apiClient, scheme: scheme, defaultBackend: configv1alpha1.DiscoveryBackendKubernetes}

	t.Log("Publish the Relay without the block, with all its listeners available")
	if _, err := r.Reconcile(ctx, ctrl.Request{NamespacedName: key}); err != nil {
		t.Fatal(err)
	}
	var published appsv1.Deployment
	if err := apiClient.Get(ctx, childKey, &published); err != nil {
		t.Fatalf("Relay Deployment was not published: %v", err)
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
	if running.Endpoint == "" || running.AvailableReplicas != 2 {
		t.Fatalf("Relay is not running: %+v", running)
	}

	t.Log("Adding the block while the operator has no settings leaves the Relay as it is, and it reports why")
	relay.Spec.GlobalDiscovery = &v1alpha1.DynamoPoolRelayGlobalDiscovery{}
	relay.Generation++
	if err := apiClient.Update(ctx, relay); err != nil {
		t.Fatal(err)
	}
	if _, err := r.Reconcile(ctx, ctrl.Request{NamespacedName: key}); err != nil {
		t.Fatal(err)
	}
	var held appsv1.Deployment
	if err := apiClient.Get(ctx, childKey, &held); err != nil {
		t.Fatalf("Relay Deployment was removed: %v", err)
	}
	if !equality.Semantic.DeepEqual(held.Spec.Template, published.Spec.Template) {
		t.Fatal("the held Relay's Pods changed")
	}
	if err := apiClient.Get(ctx, childKey, &corev1.Service{}); err != nil {
		t.Fatalf("Relay Service was removed: %v", err)
	}
	if err := apiClient.Get(ctx, key, relay); err != nil {
		t.Fatal(err)
	}
	condition := meta.FindStatusCondition(relay.Status.Conditions, "Ready")
	if condition == nil || condition.Status != metav1.ConditionFalse || condition.Reason != "GlobalDiscoveryNotConfigured" ||
		relay.Status.Endpoint != running.Endpoint || relay.Status.AvailableReplicas != running.AvailableReplicas ||
		relay.Status.ObservedGeneration != running.ObservedGeneration {
		t.Fatalf("held Relay reports %+v", relay.Status)
	}

	t.Log("A held Relay reports the listeners that its Deployment still has")
	held.Status.AvailableReplicas = 1
	if err := apiClient.Status().Update(ctx, &held); err != nil {
		t.Fatal(err)
	}
	if _, err := r.Reconcile(ctx, ctrl.Request{NamespacedName: key}); err != nil {
		t.Fatal(err)
	}
	if err := apiClient.Get(ctx, key, relay); err != nil {
		t.Fatal(err)
	}
	if relay.Status.AvailableReplicas != 1 || meta.FindStatusCondition(relay.Status.Conditions, "Ready").Reason != "GlobalDiscoveryNotConfigured" {
		t.Fatalf("held Relay reports %+v", relay.Status)
	}

	t.Log("Once the operator has its settings, the Relay registers")
	r.globalDiscovery = configv1alpha1.GlobalDiscoveryConfiguration{URL: "http://discovery:8080/", Region: "us-east-1"}
	if _, err := r.Reconcile(ctx, ctrl.Request{NamespacedName: key}); err != nil {
		t.Fatal(err)
	}
	var registered appsv1.Deployment
	if err := apiClient.Get(ctx, childKey, &registered); err != nil {
		t.Fatal(err)
	}
	if got := registrationEnvOf(t, &registered); got["DYN_RELAY_GLOBAL_DISCOVERY_URL"] != "http://discovery:8080/" ||
		got["DYN_RELAY_ROUTING_POOL_REGION"] != "us-east-1" {
		t.Fatalf("the Relay registers with %v", got)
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
	settings := configv1alpha1.GlobalDiscoveryConfiguration{URL: "http://discovery:8080/", Region: "us-east-1"}

	t.Log("Operator settings do not roll a relay without the block")
	_, plain, err := render(relay, relay.Spec.ClusterID, []string{"green-runtime"}, configv1alpha1.GlobalDiscoveryConfiguration{})
	if err != nil {
		t.Fatalf("render: %v", err)
	}
	_, withSettings, err := render(relay, relay.Spec.ClusterID, []string{"green-runtime"}, settings)
	if err != nil {
		t.Fatalf("render: %v", err)
	}
	if connectionRevision(t, plain) != connectionRevision(t, withSettings) {
		t.Fatal("operator settings changed the revision of a relay that does not register")
	}

	t.Log("Registering rolls the Relay's Pods")
	relay.Spec.GlobalDiscovery = &v1alpha1.DynamoPoolRelayGlobalDiscovery{}
	_, registered, err := render(relay, relay.Spec.ClusterID, []string{"green-runtime"}, settings)
	if err != nil {
		t.Fatalf("render: %v", err)
	}
	if connectionRevision(t, registered) == connectionRevision(t, plain) {
		t.Fatal("registering did not change the connection revision")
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
	r := &reconciler{Client: apiClient, scheme: scheme, defaultBackend: configv1alpha1.DiscoveryBackendKubernetes}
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

func TestWithdrawUsesVerifiedUIDAndPreservesGenerationOnFailure(t *testing.T) {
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
	apiClient := fake.NewClientBuilder().WithScheme(scheme).WithStatusSubresource(relay).
		WithObjects(relay, service).
		WithInterceptorFuncs(interceptor.Funcs{
			Delete: func(ctx context.Context, c client.WithWatch, obj client.Object, opts ...client.DeleteOption) error {
				deleteUID = (&client.DeleteOptions{}).ApplyOptions(opts).Preconditions.UID
				return errors.New("delete failed")
			},
		}).Build()
	r := &reconciler{Client: apiClient, scheme: scheme}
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
	r := &reconciler{Client: apiClient, scheme: scheme, defaultBackend: configv1alpha1.DiscoveryBackendKubernetes}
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
	dgd.Status.Components["decode"] = v1beta1.ComponentReplicaStatus{RuntimeNamespace: "green-runtime-next"}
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
