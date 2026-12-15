/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package multicluster

import (
	"context"
	"errors"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	commonconsts "github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	"k8s.io/apimachinery/pkg/api/equality"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/meta"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"
	"sigs.k8s.io/controller-runtime/pkg/client/interceptor"
)

func TestServiceNames(t *testing.T) {
	component := func(name string, componentType v1beta1.ComponentType) v1beta1.DynamoComponentDeploymentSharedSpec {
		return v1beta1.DynamoComponentDeploymentSharedSpec{ComponentName: name, ComponentType: componentType}
	}
	for _, tc := range []struct {
		name          string
		dgdName       string
		components    []v1beta1.DynamoComponentDeploymentSharedSpec
		wantFrontends []string
	}{
		{
			name:    "a frontend named Frontend gets the Service the Global Discovery Service expects by default",
			dgdName: "qwen",
			components: []v1beta1.DynamoComponentDeploymentSharedSpec{
				component("Frontend", v1beta1.ComponentTypeFrontend),
				component("VllmDecodeWorker", v1beta1.ComponentTypeDecode),
			},
			wantFrontends: []string{"qwen-frontend"},
		},
		{
			name:    "every frontend keeps its component's name, lowercased, with dots replaced",
			dgdName: "qwen3-0.6b",
			components: []v1beta1.DynamoComponentDeploymentSharedSpec{
				component("Web.v2", v1beta1.ComponentTypeFrontend),
				component("Frontend", v1beta1.ComponentTypeFrontend),
			},
			wantFrontends: []string{"qwen3-0-6b-web-v2", "qwen3-0-6b-frontend"},
		},
		{
			name:    "frontends whose Services share a name are listed once",
			dgdName: "qwen",
			components: []v1beta1.DynamoComponentDeploymentSharedSpec{
				component("Frontend", v1beta1.ComponentTypeFrontend),
				component("frontend", v1beta1.ComponentTypeFrontend),
			},
			wantFrontends: []string{"qwen-frontend"},
		},
		{
			name:       "a DGD without a frontend has only its PoolRelay Service",
			dgdName:    "qwen",
			components: []v1beta1.DynamoComponentDeploymentSharedSpec{component("Worker", v1beta1.ComponentTypeWorker)},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dgd := &v1beta1.DynamoGraphDeployment{Name: tc.dgdName, Spec: v1beta1.DynamoGraphDeploymentSpec{Components: tc.components}}

			t.Log("Name the frontend Services as the operator names its own")
			if got := FrontendServiceNames(dgd); !slices.Equal(got, tc.wantFrontends) {
				t.Errorf("FrontendServiceNames = %v, want %v", got, tc.wantFrontends)
			}

			t.Log("The pool's Services are its PoolRelay Service, then its frontend Services")
			want := append([]string{tc.dgdName + "-pool-relay"}, tc.wantFrontends...)
			if got := ServiceNames(dgd); !slices.Equal(got, want) {
				t.Errorf("ServiceNames = %v, want %v", got, want)
			}
		})
	}
}

func TestRenderServiceExport(t *testing.T) {
	t.Log("Render the export of pool qwen's PoolRelay Service at the version the gate resolved")
	export := RenderServiceExport("v1alpha1", "dynamo", "qwen-pool-relay", "qwen")
	if export.GetAPIVersion() != "multicluster.x-k8s.io/v1alpha1" || export.GetKind() != "ServiceExport" {
		t.Errorf("export type = %s %s, want multicluster.x-k8s.io/v1alpha1 ServiceExport", export.GetAPIVersion(), export.GetKind())
	}
	if export.GetNamespace() != "dynamo" || export.GetName() != "qwen-pool-relay" {
		t.Errorf("export = %s/%s, want dynamo/qwen-pool-relay", export.GetNamespace(), export.GetName())
	}
	if got := export.GetLabels()[commonconsts.KubeLabelDynamoGraphDeploymentName]; got != "qwen" {
		t.Errorf("DGD label = %q, want qwen", got)
	}
}

func TestCheckServiceName(t *testing.T) {
	for _, tc := range []struct {
		name    string
		service string
		want    NameProblem
		// wantDetail is part of the detail of a name that is not exported.
		wantDetail string
	}{
		{name: "a Service name", service: "qwen-pool-relay", want: NameExportable},
		{name: "a dot", service: "qwen3-0.6b-pool-relay", want: NameInvalid, wantDetail: "DNS-1035"},
		{name: "a leading digit", service: "3b-frontend", want: NameInvalid, wantDetail: "DNS-1035"},
		{name: "as long as every implementation imports", service: strings.Repeat("a", 55), want: NameExportable},
		{name: "one character longer", service: strings.Repeat("a", 56), want: NameTooLong, wantDetail: "longer than 55 characters"},
		{name: "as long as a Service name gets", service: strings.Repeat("a", 63), want: NameTooLong, wantDetail: "longer than 55 characters"},
		{name: "longer than any Service name", service: strings.Repeat("a", 64), want: NameInvalid, wantDetail: "no more than 63"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Log("Check whether the operator exports a Service of the name, whichever MCS implementation imports it")
			got, detail := CheckServiceName(tc.service)
			if got != tc.want || (got == NameExportable) != (detail == "") || !strings.Contains(detail, tc.wantDetail) {
				t.Errorf("CheckServiceName(%q) = %v, %q, want %v with %q", tc.service, got, detail, tc.want, tc.wantDetail)
			}
		})
	}
}

func TestListExports(t *testing.T) {
	t.Log("Store an export controlled by a DynamoPoolRelay that is being deleted, and one a user created")
	owned := RenderServiceExport("v1alpha1", "dynamo", "qwen-pool-relay", "qwen")
	owned.SetUID("export-1")
	owned.SetOwnerReferences([]metav1.OwnerReference{
		{APIVersion: "nvidia.com/v1alpha1", Kind: "DynamoPoolRelay", Name: "qwen", UID: "relay-1", Controller: new(true)},
	})
	owned.SetFinalizers([]string{"example.com/hold"})
	owned.SetDeletionTimestamp(&metav1.Time{Time: time.Now()})
	foreign := RenderServiceExport("v1alpha1", "dynamo", "qwen-frontend", "qwen")
	foreign.SetUID("export-2")
	elsewhere := RenderServiceExport("v1alpha1", "other", "qwen-frontend", "qwen")
	mapper := meta.NewDefaultRESTMapper(nil)
	mapper.Add(ServiceExportGroupKind.WithVersion("v1alpha1"), meta.RESTScopeNamespace)
	reader := fake.NewClientBuilder().
		WithScheme(runtime.NewScheme()).
		WithRESTMapper(mapper).
		WithObjects(owned, foreign, elsewhere).
		Build()

	t.Log("List the exports in namespace dynamo")
	got, err := ListExports(context.Background(), reader, "v1alpha1", "dynamo")
	if err != nil {
		t.Fatalf("ListExports: %v", err)
	}
	// The fake client gives the objects it starts with resourceVersion 999.
	labels := map[string]string{commonconsts.KubeLabelDynamoGraphDeploymentName: "qwen"}
	want := map[string]Export{
		"qwen-pool-relay": {
			Name: "qwen-pool-relay", UID: "export-1", ResourceVersion: "999", Labels: labels,
			Controller: &metav1.OwnerReference{
				APIVersion: "nvidia.com/v1alpha1", Kind: "DynamoPoolRelay", Name: "qwen", UID: "relay-1", Controller: new(true),
			},
			Deleting: true,
		},
		"qwen-frontend": {Name: "qwen-frontend", UID: "export-2", ResourceVersion: "999", Labels: labels},
	}
	if !equality.Semantic.DeepEqual(got, want) {
		t.Errorf("ListExports = %+v, want %+v", got, want)
	}
}

func TestReadClusterID(t *testing.T) {
	// The version at which the cluster serves ClusterProperties and the operator reads them.
	const version = "v1beta1"
	property := &unstructured.Unstructured{Object: map[string]any{"spec": map[string]any{"value": "west"}}}
	property.SetGroupVersionKind(ClusterPropertyGroupKind.WithVersion(version))
	property.SetName(ClusterIDProperty)
	otherProperty := property.DeepCopy()
	otherProperty.SetName("clusterset.k8s.io")
	failure := errors.New("connection refused")

	for _, tc := range []struct {
		name      string
		aboutAPI  bool
		objects   []client.Object
		getError  error
		want      string
		wantError bool
	}{
		{name: "the cluster's ID in its ClusterSet", aboutAPI: true, objects: []client.Object{property, otherProperty}, want: "west"},
		{name: "no cluster ID property", aboutAPI: true, objects: []client.Object{otherProperty}},
		{
			// A cache cannot match a kind that the cluster does not serve.
			name:     "no About API",
			getError: &meta.NoKindMatchError{GroupKind: ClusterPropertyGroupKind, SearchedVersions: []string{version}},
		},
		{
			name: "no permission is an error, not a missing ID", aboutAPI: true, wantError: true,
			getError: apierrors.NewForbidden(schema.GroupResource{Group: "about.k8s.io", Resource: "clusterproperties"}, ClusterIDProperty, failure),
		},
		{name: "another failure", aboutAPI: true, getError: failure, wantError: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Log("Serve the About API, or not, and fail reads as the case needs")
			mapper := meta.NewDefaultRESTMapper(nil)
			if tc.aboutAPI {
				mapper.Add(ClusterPropertyGroupKind.WithVersion(version), meta.RESTScopeRoot)
			}
			funcs := interceptor.Funcs{}
			if tc.getError != nil {
				funcs.Get = func(context.Context, client.WithWatch, client.ObjectKey, client.Object, ...client.GetOption) error {
					return tc.getError
				}
			}
			reader := fake.NewClientBuilder().
				WithScheme(runtime.NewScheme()).
				WithRESTMapper(mapper).
				WithObjects(tc.objects...).
				WithInterceptorFuncs(funcs).
				Build()

			t.Log("Read the property that holds the cluster's ID in its ClusterSet")
			property, err := ReadClusterIDProperty(context.Background(), reader, version)
			got := ""
			if property != nil {
				got = ClusterPropertyValue(property)
			}
			if (err != nil) != tc.wantError || got != tc.want {
				t.Errorf("ReadClusterIDProperty = %q, %v, want %q with error %v", got, err, tc.want, tc.wantError)
			}
			if tc.wantError && !strings.Contains(err.Error(), ClusterIDProperty) {
				t.Errorf("error %q does not name the property", err)
			}
		})
	}
}
