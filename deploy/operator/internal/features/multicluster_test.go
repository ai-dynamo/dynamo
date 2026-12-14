// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package features

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"sync"
	"testing"

	configv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/config/v1alpha1"
	"github.com/go-logr/logr/funcr"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/client-go/rest"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/log"
	metricsserver "sigs.k8s.io/controller-runtime/pkg/metrics/server"
)

// serveMultiClusterDiscovery serves the discovery of a cluster whose only API
// group is multicluster.x-k8s.io, at the versions in resources, each with the
// resources listed for it.
func serveMultiClusterDiscovery(t *testing.T, resources map[string][]string) *httptest.Server {
	t.Helper()
	var versions []metav1.GroupVersionForDiscovery
	for _, version := range serviceExportVersions {
		if _, served := resources[version]; served {
			versions = append(versions, metav1.GroupVersionForDiscovery{
				GroupVersion: "multicluster.x-k8s.io/" + version, Version: version,
			})
		}
	}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var response any
		version, isGroupVersion := strings.CutPrefix(r.URL.Path, "/apis/multicluster.x-k8s.io/")
		switch {
		case r.URL.Path == "/api":
			response = metav1.APIVersions{Kind: "APIVersions", Versions: []string{"v1"}}
		case r.URL.Path == "/apis":
			groups := metav1.APIGroupList{Kind: "APIGroupList", APIVersion: "v1"}
			if len(versions) > 0 {
				groups.Groups = []metav1.APIGroup{{
					Name: "multicluster.x-k8s.io", Versions: versions, PreferredVersion: versions[0],
				}}
			}
			response = groups
		case isGroupVersion && resources[version] != nil:
			list := metav1.APIResourceList{Kind: "APIResourceList", APIVersion: "v1", GroupVersion: "multicluster.x-k8s.io/" + version}
			for _, resource := range resources[version] {
				list.APIResources = append(list.APIResources, metav1.APIResource{Name: resource, Namespaced: true})
			}
			response = list
		default:
			http.NotFound(w, r)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		if err := json.NewEncoder(w).Encode(response); err != nil {
			t.Errorf("write discovery response: %v", err)
		}
	}))
	t.Cleanup(server.Close)
	return server
}

// recordedMessages returns a context whose logger records each message it logs,
// and a function that returns the messages recorded so far.
func recordedMessages(ctx context.Context) (context.Context, func() []string) {
	var mu sync.Mutex
	var messages []string
	logger := funcr.NewJSON(func(object string) {
		var entry struct {
			Message string `json:"msg"`
		}
		if err := json.Unmarshal([]byte(object), &entry); err == nil {
			mu.Lock()
			messages = append(messages, entry.Message)
			mu.Unlock()
		}
	}, funcr.Options{})
	return log.IntoContext(ctx, logger), func() []string {
		mu.Lock()
		defer mu.Unlock()
		return slices.Clone(messages)
	}
}

// countDeprecationWarnings returns how many messages warn that the setting is deprecated.
func countDeprecationWarnings(messages []string) int {
	count := 0
	for _, message := range messages {
		if strings.HasPrefix(message, "multiCluster.mcsImplementation is deprecated") {
			count++
		}
	}
	return count
}

func TestNewResolvesMultiClusterExport(t *testing.T) {
	for _, tc := range []struct {
		name           string
		resources      map[string][]string
		implementation configv1alpha1.MCSImplementation
		wantVersion    string
		wantErr        string
	}{
		{name: "a cluster without the ServiceExport API exports nothing"},
		{
			name:      "a cluster that serves ServiceExports turns the gate on without any setting",
			resources: map[string][]string{"v1alpha1": {"serviceexports"}}, wantVersion: "v1alpha1",
		},
		{
			name:      "a cluster that serves both versions is used at v1beta1",
			resources: map[string][]string{"v1alpha1": {"serviceexports"}, "v1beta1": {"serviceexports"}}, wantVersion: "v1beta1",
		},
		{
			name:      "the deprecated mcs setting works with the version the cluster serves",
			resources: map[string][]string{"v1beta1": {"serviceexports"}}, implementation: configv1alpha1.MCSImplementationStandard,
			wantVersion: "v1beta1",
		},
		{
			name:      "the deprecated karmada setting works the same",
			resources: map[string][]string{"v1alpha1": {"serviceexports"}}, implementation: configv1alpha1.MCSImplementationKarmada,
			wantVersion: "v1alpha1",
		},
		{
			name:           "the deprecated setting still refuses a cluster without the ServiceExport API",
			implementation: configv1alpha1.MCSImplementationKarmada,
			wantErr:        "multiCluster.mcsImplementation is set but the multicluster.x-k8s.io ServiceExport API was not detected",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Log("Serve discovery for a cluster whose only API group is multicluster.x-k8s.io, at the case's versions")
			server := serveMultiClusterDiscovery(t, tc.resources)
			manager, err := ctrl.NewManager(&rest.Config{Host: server.URL}, ctrl.Options{
				Metrics: metricsserver.Options{BindAddress: "0"},
			})
			if err != nil {
				t.Fatal(err)
			}

			t.Log("Resolve the gates with the case's deprecated setting")
			ctx, messages := recordedMessages(t.Context())
			gates, err := New(ctx, manager, &configv1alpha1.OperatorConfiguration{
				MultiCluster: configv1alpha1.MultiClusterConfiguration{MCSImplementation: tc.implementation},
			})
			if tc.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), tc.wantErr) {
					t.Fatalf("New() error = %v, want %q", err, tc.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatalf("New(): %v", err)
			}

			t.Log("The gate is on exactly when a version was detected, and the setting is warned about once when set")
			if gates.MultiClusterExport != (tc.wantVersion != "") || gates.ServiceExportVersion != tc.wantVersion {
				t.Errorf("New(): multiClusterExport %v at %q, want %v at %q",
					gates.MultiClusterExport, gates.ServiceExportVersion, tc.wantVersion != "", tc.wantVersion)
			}
			wantWarnings := 0
			if tc.implementation != configv1alpha1.MCSImplementationNone {
				wantWarnings = 1
			}
			if got := countDeprecationWarnings(messages()); got != wantWarnings {
				t.Errorf("New() logged %d deprecation warnings, want %d: %q", got, wantWarnings, messages())
			}
		})
	}
}

func TestResolveMultiClusterExport(t *testing.T) {
	const missingAPI = "multiCluster.mcsImplementation is set but the multicluster.x-k8s.io ServiceExport API " +
		"was not detected in the cluster at v1beta1 or v1alpha1"
	tests := []struct {
		name string
		// statuses are the discovery responses by version, 404 when absent;
		// resources are the resources that a version with 200 lists.
		statuses       map[string]int
		resources      map[string][]string
		implementation configv1alpha1.MCSImplementation
		wantVersion    string
		wantErr        string
	}{
		{
			name:        "both versions served",
			statuses:    map[string]int{"v1beta1": http.StatusOK, "v1alpha1": http.StatusOK},
			resources:   map[string][]string{"v1beta1": {"serviceexports"}, "v1alpha1": {"serviceexports"}},
			wantVersion: "v1beta1",
		},
		{
			name:        "only v1alpha1 served, as Karmada does",
			statuses:    map[string]int{"v1alpha1": http.StatusOK},
			resources:   map[string][]string{"v1alpha1": {"serviceexports"}},
			wantVersion: "v1alpha1",
		},
		{
			name:        "only ServiceImport served at v1beta1",
			statuses:    map[string]int{"v1beta1": http.StatusOK, "v1alpha1": http.StatusOK},
			resources:   map[string][]string{"v1beta1": {"serviceimports"}, "v1alpha1": {"serviceexports"}},
			wantVersion: "v1alpha1",
		},
		{name: "no version served", statuses: map[string]int{}},
		{
			name:           "no version served with the deprecated setting",
			statuses:       map[string]int{},
			implementation: configv1alpha1.MCSImplementationStandard,
			wantErr:        missingAPI,
		},
		{
			name:     "only ServiceImport served",
			statuses: map[string]int{"v1alpha1": http.StatusOK}, resources: map[string][]string{"v1alpha1": {"serviceimports"}},
			implementation: configv1alpha1.MCSImplementationKarmada,
			wantErr:        missingAPI,
		},
		{
			name:     "discovery forbidden",
			statuses: map[string]int{"v1beta1": http.StatusForbidden, "v1alpha1": http.StatusOK},
			wantErr:  "discover multicluster.x-k8s.io/v1beta1 API resources: Forbidden",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Log("Serve the multicluster.x-k8s.io discovery paths of the case")
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				version, found := strings.CutPrefix(r.URL.Path, "/apis/multicluster.x-k8s.io/")
				if !found || !slices.Contains(serviceExportVersions, version) {
					t.Errorf("unexpected discovery path %q", r.URL.Path)
					http.NotFound(w, r)
					return
				}
				status, served := tt.statuses[version]
				if !served {
					status = http.StatusNotFound
				}
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(status)
				var response any = metav1.Status{Kind: "Status", APIVersion: "v1", Status: metav1.StatusFailure, Code: int32(status), Message: http.StatusText(status)}
				if status == http.StatusOK {
					list := metav1.APIResourceList{Kind: "APIResourceList", APIVersion: "v1", GroupVersion: "multicluster.x-k8s.io/" + version}
					for _, resource := range tt.resources[version] {
						list.APIResources = append(list.APIResources, metav1.APIResource{Name: resource})
					}
					response = list
				}
				if err := json.NewEncoder(w).Encode(response); err != nil {
					t.Errorf("write discovery response: %v", err)
				}
			}))
			defer server.Close()

			t.Log("Return the most preferred version that serves ServiceExports, and preserve discovery failures")
			version, err := resolveMultiClusterExport(t.Context(), &rest.Config{Host: server.URL}, tt.implementation)
			if version != tt.wantVersion || (err == nil) != (tt.wantErr == "") {
				t.Fatalf("resolveMultiClusterExport() = %q, %v; want %q, error=%q", version, err, tt.wantVersion, tt.wantErr)
			}
			if err != nil && err.Error() != tt.wantErr {
				t.Errorf("resolveMultiClusterExport() error = %q, want %q", err, tt.wantErr)
			}
		})
	}
}
