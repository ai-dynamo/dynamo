//go:build !clustertest

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package poolrelay

import (
	"context"
	"os"
	"path/filepath"
	"slices"
	"testing"

	v1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1alpha1"
	corev1 "k8s.io/api/core/v1"
	apiextensionsv1 "k8s.io/apiextensions-apiserver/pkg/apis/apiextensions/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/utils/ptr"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/envtest"
)

// TestRelayStoredWithAnOlderClusterIDKeepsWorking stores a relay under the
// clusterId rule of operator 1.7, then installs this revision's CRD over it.
func TestRelayStoredWithAnOlderClusterIDKeepsWorking(t *testing.T) {
	if os.Getenv("KUBEBUILDER_ASSETS") == "" {
		t.Skip("KUBEBUILDER_ASSETS is needed for the API test")
	}
	environment := &envtest.Environment{
		CRDDirectoryPaths:     []string{filepath.Join("..", "..", "..", "config", "crd", "bases")},
		ErrorIfCRDPathMissing: true,
	}
	config, err := environment.Start()
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := environment.Stop(); err != nil {
			t.Error(err)
		}
	})
	scheme := runtime.NewScheme()
	for _, add := range []func(*runtime.Scheme) error{v1alpha1.AddToScheme, apiextensionsv1.AddToScheme, corev1.AddToScheme} {
		if err := add(scheme); err != nil {
			t.Fatal(err)
		}
	}
	apiClient, err := client.New(config, client.Options{Scheme: scheme})
	if err != nil {
		t.Fatal(err)
	}
	ctx := context.Background()

	t.Log("Install the clusterId rules of operator 1.7: any value without surrounding white space, and no globalDiscovery rule")
	crdKey := client.ObjectKey{Name: "dynamopoolrelays.nvidia.com"}
	var crd apiextensionsv1.CustomResourceDefinition
	if err := apiClient.Get(ctx, crdKey, &crd); err != nil {
		t.Fatal(err)
	}
	currentSchema := crd.Spec.Versions[0].Schema.DeepCopy()
	spec := crd.Spec.Versions[0].Schema.OpenAPIV3Schema.Properties["spec"]
	clusterID := spec.Properties["clusterId"]
	clusterID.Pattern = `^[^[:space:]\p{Z}\x85\x1c-\x1f](.*[^[:space:]\p{Z}\x85\x1c-\x1f])?$`
	spec.Properties["clusterId"] = clusterID
	spec.XValidations = slices.DeleteFunc(spec.XValidations, func(rule apiextensionsv1.ValidationRule) bool {
		return rule.FieldPath == ".clusterId"
	})
	crd.Spec.Versions[0].Schema.OpenAPIV3Schema.Properties["spec"] = spec
	if err := apiClient.Update(ctx, &crd); err != nil {
		t.Fatal(err)
	}

	t.Log("Store a relay whose clusterId has a slash, which those rules accepted")
	relay := readSampleRelay(t)
	createNamespace(t, apiClient, relay.Namespace)
	relay.Spec.ClusterID = "aws/east"
	relay.Spec.GlobalDiscovery = nil
	eventually(t, "the API server to apply the rules of operator 1.7", func() (bool, error) {
		err := apiClient.Create(ctx, relay.DeepCopy())
		if apierrors.IsInvalid(err) {
			return false, nil
		}
		return err == nil, err
	})

	t.Log("Install this revision's rules again")
	if err := apiClient.Get(ctx, crdKey, &crd); err != nil {
		t.Fatal(err)
	}
	crd.Spec.Versions[0].Schema = currentSchema
	if err := apiClient.Update(ctx, &crd); err != nil {
		t.Fatal(err)
	}
	probe := relay.DeepCopy()
	probe.Name = "probe"
	eventually(t, "the API server to apply this revision's rules", func() (bool, error) {
		err := apiClient.Create(ctx, probe.DeepCopy(), client.DryRunAll)
		if apierrors.IsInvalid(err) {
			return true, nil
		}
		return false, err
	})

	t.Log("The stored relay keeps updating while its clusterId stays the same")
	stored := &v1alpha1.DynamoPoolRelay{}
	if err := apiClient.Get(ctx, client.ObjectKeyFromObject(relay), stored); err != nil {
		t.Fatal(err)
	}
	stored.Spec.Replicas = ptr.To[int32](3)
	if err := apiClient.Update(ctx, stored); err != nil {
		t.Fatalf("expected an update that keeps clusterId %q to pass, got %v", stored.Spec.ClusterID, err)
	}

	t.Log("It cannot set globalDiscovery while its clusterId is outside the format")
	withGlobalDiscovery := stored.DeepCopy()
	withGlobalDiscovery.Spec.GlobalDiscovery = &v1alpha1.DynamoPoolRelayGlobalDiscovery{URL: "http://discovery:8080/", Region: "us-east-1"}
	if err := apiClient.Update(ctx, withGlobalDiscovery); !apierrors.IsInvalid(err) {
		t.Fatalf("expected globalDiscovery with clusterId %q to be rejected, got %v", stored.Spec.ClusterID, err)
	}

	t.Log("Once its clusterId has the format, it can")
	stored.Spec.ClusterID = "aws-east"
	stored.Spec.GlobalDiscovery = withGlobalDiscovery.Spec.GlobalDiscovery
	if err := apiClient.Update(ctx, stored); err != nil {
		t.Fatal(err)
	}
}
