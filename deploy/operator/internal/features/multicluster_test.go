// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package features

import (
	"context"
	"encoding/json"
	"maps"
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

// serveDiscovery serves the discovery of a cluster whose group index advertises
// each group version in resources, such as "about.k8s.io/v1alpha1", and lists
// the resources given for it. It refuses the discovery of each group version in
// forbidden, advertised or not. It returns the server's URL and a function that
// returns the group versions whose discovery was requested.
func serveDiscovery(t *testing.T, resources map[string][]string, forbidden ...string) (string, func() []string) {
	t.Helper()

	// The group index lists each group once, with every version advertised for it.
	versions := map[string][]metav1.GroupVersionForDiscovery{}
	for _, groupVersion := range slices.Sorted(maps.Keys(resources)) {
		group, version, _ := strings.Cut(groupVersion, "/")
		versions[group] = append(versions[group], metav1.GroupVersionForDiscovery{GroupVersion: groupVersion, Version: version})
	}
	index := metav1.APIGroupList{Kind: "APIGroupList", APIVersion: "v1"}
	for _, group := range slices.Sorted(maps.Keys(versions)) {
		index.Groups = append(index.Groups, metav1.APIGroup{Name: group, Versions: versions[group]})
	}

	// The server records each group version whose discovery is requested, then answers.
	var mu sync.Mutex
	var requested []string
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var response any
		status := http.StatusOK
		groupVersion, isGroupVersion := strings.CutPrefix(r.URL.Path, "/apis/")
		served, advertised := resources[groupVersion]
		if isGroupVersion {
			mu.Lock()
			requested = append(requested, groupVersion)
			mu.Unlock()
		}
		switch {
		case r.URL.Path == "/api":
			response = metav1.APIVersions{Kind: "APIVersions", Versions: []string{"v1"}}
		case r.URL.Path == "/apis":
			response = index
		case isGroupVersion && slices.Contains(forbidden, groupVersion):
			status = http.StatusForbidden
			response = metav1.Status{
				Kind: "Status", APIVersion: "v1", Status: metav1.StatusFailure,
				Code: http.StatusForbidden, Reason: metav1.StatusReasonForbidden, Message: http.StatusText(http.StatusForbidden),
			}
		case isGroupVersion && advertised:
			list := metav1.APIResourceList{Kind: "APIResourceList", APIVersion: "v1", GroupVersion: groupVersion}
			for _, resource := range served {
				list.APIResources = append(list.APIResources, metav1.APIResource{Name: resource})
			}
			response = list
		default:
			http.NotFound(w, r)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(status)
		if err := json.NewEncoder(w).Encode(response); err != nil {
			t.Errorf("write discovery response: %v", err)
		}
	}))
	t.Cleanup(server.Close)
	return server.URL, func() []string {
		mu.Lock()
		defer mu.Unlock()
		return slices.Clone(requested)
	}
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
	const (
		exportsAlpha    = "multicluster.x-k8s.io/v1alpha1"
		exportsBeta     = "multicluster.x-k8s.io/v1beta1"
		propertiesAlpha = "about.k8s.io/v1alpha1"
		propertiesBeta  = "about.k8s.io/v1beta1"
	)
	exports := []string{"serviceexports"}
	properties := []string{"clusterproperties"}
	for _, tc := range []struct {
		name           string
		resources      map[string][]string
		forbidden      []string
		implementation configv1alpha1.MCSImplementation
		wantExport     string
		wantProperty   string
		wantErr        string
	}{
		{
			name:      "a cluster without the ServiceExport API starts without exports and never looks up the About API",
			resources: map[string][]string{propertiesBeta: properties},
			forbidden: []string{exportsBeta, exportsAlpha, propertiesBeta},
		},
		{
			name:      "a cluster that serves ServiceExports turns the gate on without any setting",
			resources: map[string][]string{exportsAlpha: exports}, wantExport: "v1alpha1",
		},
		{
			name: "the newest version of each API is used",
			resources: map[string][]string{
				exportsAlpha: exports, exportsBeta: exports, propertiesAlpha: properties, propertiesBeta: properties,
			},
			wantExport: "v1beta1", wantProperty: "v1beta1",
		},
		{
			name:      "a version that serves only ServiceImports is skipped",
			resources: map[string][]string{exportsBeta: {"serviceimports"}, exportsAlpha: exports}, wantExport: "v1alpha1",
		},
		{
			name:      "a version the cluster does not advertise is never asked about, as the cluster may refuse that",
			resources: map[string][]string{exportsAlpha: exports, propertiesAlpha: properties},
			forbidden: []string{exportsBeta, propertiesBeta}, wantExport: "v1alpha1", wantProperty: "v1alpha1",
		},
		{
			name:           "the deprecated mcs setting works with the versions the cluster serves",
			resources:      map[string][]string{exportsBeta: exports, propertiesAlpha: properties},
			implementation: configv1alpha1.MCSImplementationStandard, wantExport: "v1beta1", wantProperty: "v1alpha1",
		},
		{
			name:           "the deprecated karmada setting still refuses a cluster without the ServiceExport API",
			resources:      map[string][]string{exportsAlpha: {"serviceimports"}},
			implementation: configv1alpha1.MCSImplementationKarmada,
			wantErr: "multiCluster.mcsImplementation is set but the multicluster.x-k8s.io ServiceExport API " +
				"was not detected in the cluster at v1beta1 or v1alpha1",
		},
		{
			name:      "a refused discovery of an advertised ServiceExport version stops the start",
			resources: map[string][]string{exportsBeta: exports, exportsAlpha: exports},
			forbidden: []string{exportsBeta},
			wantErr:   "discover multicluster.x-k8s.io/v1beta1 API resources: Forbidden",
		},
		{
			name:      "a refused discovery of an advertised About API version stops the start",
			resources: map[string][]string{exportsAlpha: exports, propertiesBeta: properties},
			forbidden: []string{propertiesBeta},
			wantErr:   "discover about.k8s.io/v1beta1 API resources: Forbidden",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Log("Serve discovery for a cluster with the case's API versions")
			url, requested := serveDiscovery(t, tc.resources, tc.forbidden...)
			manager, err := ctrl.NewManager(&rest.Config{Host: url}, ctrl.Options{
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

			t.Log("The operator asked only about versions that the cluster advertises")
			for _, groupVersion := range requested() {
				if _, advertised := tc.resources[groupVersion]; !advertised {
					t.Errorf("New() asked about %s, which the cluster does not advertise", groupVersion)
				}
			}
			if tc.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), tc.wantErr) {
					t.Fatalf("New() error = %v, want %q", err, tc.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatalf("New(): %v", err)
			}

			t.Log("The gate is on exactly when ServiceExports were found, at the versions found, and a set setting is warned about once")
			if gates.MultiClusterExport != (tc.wantExport != "") || gates.ServiceExportVersion != tc.wantExport ||
				gates.ClusterPropertyVersion != tc.wantProperty {
				t.Errorf("New(): multiClusterExport %v with ServiceExports at %q and ClusterProperties at %q, want %v, %q and %q",
					gates.MultiClusterExport, gates.ServiceExportVersion, gates.ClusterPropertyVersion,
					tc.wantExport != "", tc.wantExport, tc.wantProperty)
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
