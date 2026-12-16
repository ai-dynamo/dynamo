//go:build !clustertest

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package poolrelay

import (
	"os"
	"path/filepath"
	"testing"
	"time"

	v1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1alpha1"
	"github.com/stretchr/testify/require"
	corev1 "k8s.io/api/core/v1"
	rbacv1 "k8s.io/api/rbac/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/client-go/rest"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/envtest"
)

func TestRelayServiceAccountCanReplaceDiscoverySnapshot(t *testing.T) {
	if os.Getenv("KUBEBUILDER_ASSETS") == "" {
		t.Skip("KUBEBUILDER_ASSETS is needed for the discovery authorization test")
	}
	t.Log("Start an API server with RBAC and the real worker discovery CRD")
	environment := &envtest.Environment{CRDInstallOptions: envtest.CRDInstallOptions{Paths: []string{filepath.Join("..", "..", "..", "config", "crd", "bases", "nvidia.com_dynamoworkermetadatas.yaml")}}}
	config, err := environment.Start()
	require.NoError(t, err)
	t.Cleanup(func() { require.NoError(t, environment.Stop()) })
	scheme := runtime.NewScheme()
	require.NoError(t, corev1.AddToScheme(scheme))
	require.NoError(t, rbacv1.AddToScheme(scheme))
	admin, err := client.New(config, client.Options{Scheme: scheme})
	require.NoError(t, err)

	t.Log("Install exactly the discovery identity and permissions rendered for a Relay")
	relay := &v1alpha1.DynamoPoolRelay{ObjectMeta: metav1.ObjectMeta{Name: "green", Namespace: "default", UID: "relay-uid"}, Spec: relaySpec("east")}
	objects, deployment, err := render(relay, []string{"worker-runtime"})
	require.NoError(t, err)
	for _, object := range objects {
		switch object.(type) {
		case *corev1.ServiceAccount, *rbacv1.Role, *rbacv1.RoleBinding:
			require.NoError(t, admin.Create(t.Context(), object))
		}
	}
	identity := rest.CopyConfig(config)
	identity.Impersonate = rest.ImpersonationConfig{UserName: "system:serviceaccount:default:" + deployment.Spec.Template.Spec.ServiceAccountName, Groups: []string{"system:serviceaccounts", "system:serviceaccounts:default", "system:authenticated"}}
	relayClient, err := client.New(identity, client.Options{Scheme: scheme})
	require.NoError(t, err)
	snapshot := &unstructured.Unstructured{Object: map[string]interface{}{"apiVersion": "nvidia.com/v1alpha1", "kind": "DynamoWorkerMetadata", "metadata": map[string]interface{}{"name": "relay-discovery", "namespace": relay.Namespace}, "spec": map[string]interface{}{"data": map[string]interface{}{"revision": int64(1)}}}}

	t.Log("Create the initial discovery snapshot as the Relay service account")
	require.Eventually(t, func() bool {
		err = relayClient.Create(t.Context(), snapshot)
		return err == nil
	}, 10*time.Second, 100*time.Millisecond, "create discovery snapshot")

	t.Log("Read and replace the existing snapshot through the runtime's GET then PUT path")
	current := &unstructured.Unstructured{}
	current.SetGroupVersionKind(snapshot.GroupVersionKind())
	require.NoError(t, relayClient.Get(t.Context(), client.ObjectKeyFromObject(snapshot), current))
	previousVersion := current.GetResourceVersion()
	require.NoError(t, unstructured.SetNestedField(current.Object, int64(2), "spec", "data", "revision"))
	require.NoError(t, relayClient.Update(t.Context(), current))
	require.NotEqual(t, previousVersion, current.GetResourceVersion())
	stored := &unstructured.Unstructured{}
	stored.SetGroupVersionKind(snapshot.GroupVersionKind())
	require.NoError(t, admin.Get(t.Context(), client.ObjectKeyFromObject(snapshot), stored))
	revision, found, err := unstructured.NestedInt64(stored.Object, "spec", "data", "revision")
	require.NoError(t, err)
	require.True(t, found)
	require.Equal(t, int64(2), revision)

	t.Log("Keep discovery writes restricted to the Relay's Kubernetes namespace")
	other := &corev1.Namespace{ObjectMeta: metav1.ObjectMeta{Name: "other"}}
	require.NoError(t, admin.Create(t.Context(), other))
	outside := snapshot.DeepCopy()
	outside.SetNamespace(other.Name)
	outside.SetResourceVersion("")
	require.True(t, apierrors.IsForbidden(relayClient.Create(t.Context(), outside)))
}
