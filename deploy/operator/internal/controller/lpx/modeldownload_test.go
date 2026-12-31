/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package lpx

import (
	"context"
	"fmt"
	"net/url"
	"slices"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"

	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1alpha1"
	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo/lpx"
)

const (
	modelDownloadTestBuildID       = "gs://bucket/model/build"
	modelDownloadTestSecondBuildID = "gs://bucket/model/second-build"
	modelDownloadTestLocalBuildID  = "file:///models/local-build"
)

func TestEnsureModelsDownloaded(t *testing.T) {
	t.Log("Own a mixed graph with reversed build order")
	pending := newModelDownloadDGD(modelDownloadTestSecondBuildID, modelDownloadTestBuildID)
	pending.Spec.Components = append([]v1beta1.DynamoComponentDeploymentSharedSpec{{
		ComponentName: "worker", ComponentType: v1beta1.ComponentTypeWorker,
	}}, pending.Spec.Components...)
	tests := []struct {
		name       string
		dgd        *v1beta1.DynamoGraphDeployment
		registry   lpx.ModelRegistry
		existing   []string
		wantReady  bool
		wantErr    string
		wantCalls  []string
		wantBuilds []string
	}{
		{
			name:      "local build does not call Model Express",
			dgd:       newModelDownloadDGD(modelDownloadTestLocalBuildID),
			registry:  newModelDownloadRegistry(t, nil, nil),
			wantReady: true,
		},
		{
			name:       "deduplicates the same build across draft and target",
			dgd:        newModelDownloadDGD(modelDownloadTestBuildID, modelDownloadTestBuildID),
			registry:   newModelDownloadRegistry(t, map[string]bool{modelDownloadTestBuildID: true}, nil),
			wantReady:  true,
			wantCalls:  []string{modelDownloadTestBuildID},
			wantBuilds: []string{modelDownloadTestBuildID},
		},
		{
			name:     "checks only uncached builds and drops unselected cached builds",
			dgd:      newModelDownloadDGD(modelDownloadTestBuildID, modelDownloadTestSecondBuildID),
			existing: []string{modelDownloadTestBuildID, "gs://bucket/removed/build"},
			registry: newModelDownloadRegistry(t, map[string]bool{
				modelDownloadTestBuildID:       true,
				modelDownloadTestSecondBuildID: true,
			}, nil),
			wantReady:  true,
			wantCalls:  []string{modelDownloadTestSecondBuildID},
			wantBuilds: []string{modelDownloadTestBuildID, modelDownloadTestSecondBuildID},
		},
		{
			name: "skips ordinary components, sorts remote builds and records partial progress",
			dgd:  pending,
			registry: newModelDownloadRegistry(t, map[string]bool{
				modelDownloadTestBuildID: true,
			}, nil),
			wantReady:  false,
			wantCalls:  []string{modelDownloadTestBuildID, modelDownloadTestSecondBuildID},
			wantBuilds: []string{modelDownloadTestBuildID},
		},
		{
			name:     "returns build URL resolution error",
			dgd:      newModelDownloadDGD("relative-build-id"),
			registry: newModelDownloadRegistry(t, nil, nil),
			wantErr:  "model registry URL is not configured",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Log("Check uncached selected builds without acquiring their compiler snapshots")
			selected, _, err := collectBuilds(tt.dgd, tt.registry)
			if tt.wantErr != "" {
				require.ErrorContains(t, err, tt.wantErr)
				return
			}
			require.NoError(t, err)
			check := ensureDownloaded(t.Context(), selected, tt.existing, &metav1.Time{Time: time.Now()}, "model", buildKey, tt.registry.EnsureDownloaded)
			builds, ready, err := check.downloaded, len(check.downloaded) == len(selected), check.err
			require.NoError(t, err)
			require.Equal(t, tt.wantReady, ready)
			require.True(t, slices.Equal(builds, tt.wantBuilds), "downloaded builds = %v, want %v", builds, tt.wantBuilds)
			if registry, ok := tt.registry.(*fakeModelDownloadRegistry); ok {
				require.Equal(t, tt.wantCalls, registry.calls)
				require.Zero(t, registry.acquireBuildCalls)
			}
		})
	}
}

func testBuildURLs(t *testing.T, dgd *v1beta1.DynamoGraphDeployment, registry lpx.ModelRegistry) []url.URL {
	t.Helper()
	builds, _, err := collectBuilds(dgd, registry)
	require.NoError(t, err)
	return builds
}

func TestModelDownloadStopsAtFirstFailure(t *testing.T) {
	t.Log("Report the first failure without waiting for another build to finish")
	dgd := newModelDownloadDGD(modelDownloadTestBuildID, modelDownloadTestSecondBuildID)
	missing := fmt.Errorf("build missing")
	registry := newModelDownloadRegistry(t, nil, map[string]error{modelDownloadTestBuildID: missing})
	r := &graphReconciler{modelRegistry: registry}
	child := &v1alpha1.LPXGraphDeployment{}
	builds := testBuildURLs(t, dgd, registry)
	result := r.downloadModels(t.Context(), child, builds)
	require.ErrorIs(t, result.err, missing)
	require.Equal(t, []string{modelDownloadTestBuildID}, registry.calls)

	t.Log("Keep a fresh confirmation for a later build on a failed retry")
	child.Status.ModelDownload = &v1alpha1.ModelDownloadStatus{Builds: []string{modelDownloadTestSecondBuildID}, LastCheckedAt: &metav1.Time{Time: time.Now()}}
	result = r.downloadModels(t.Context(), child, builds)
	require.Equal(t, child.Status.ModelDownload.Builds, result.downloaded)
}

func TestLocalLPXModelDownloads(t *testing.T) {
	t.Log("Local builds have no remote-download status or calls")
	dgd := newModelDownloadDGD(modelDownloadTestLocalBuildID)
	child := &v1alpha1.LPXGraphDeployment{}
	registry := newModelDownloadRegistry(t, map[string]bool{modelDownloadTestBuildID: true}, nil)
	r := &graphReconciler{modelRegistry: registry}
	for range 2 {
		result, err := r.downloadModels(t.Context(), child, testBuildURLs(t, dgd, registry)).applyModels(child, false)
		require.NoError(t, err)
		require.Zero(t, result)
		require.Nil(t, child.Status.ModelDownload)
	}
	require.Empty(t, registry.calls)

	t.Log("Selecting a remote build still checks its download")
	dgd.Spec.Components[0].LPX.BuildID = modelDownloadTestBuildID
	result, err := r.downloadModels(t.Context(), child, testBuildURLs(t, dgd, registry)).applyModels(child, false)
	require.NoError(t, err)
	require.Zero(t, result)
	require.Equal(t, []string{modelDownloadTestBuildID}, registry.calls)
	require.Equal(t, registry.calls, child.Status.ModelDownload.Builds)
	require.NotNil(t, child.Status.ModelDownload.LastCheckedAt)

	t.Log("Returning to a local build clears the remote cache without another download check")
	dgd.Spec.Components[0].LPX.BuildID = modelDownloadTestLocalBuildID
	result, err = r.downloadModels(t.Context(), child, testBuildURLs(t, dgd, registry)).applyModels(child, false)
	require.NoError(t, err)
	require.Zero(t, result)
	require.Nil(t, child.Status.ModelDownload)
	require.Equal(t, []string{modelDownloadTestBuildID}, registry.calls)
}

func TestRunningLPXModelDownloadRefresh(t *testing.T) {
	tests := []struct {
		name      string
		checkedAt time.Time
		ready     bool
		requeue   time.Duration
		err       error
		wantCalls int
	}{
		{
			name:      "fresh check skips ModelExpress",
			checkedAt: time.Now(),
			ready:     true,
		},
		{
			name:      "stale check calls ModelExpress",
			checkedAt: time.Now().Add(-modelDownloadRefreshInterval),
			ready:     true,
			wantCalls: 1,
		},
		{
			name:      "failed refresh preserves the confirmed download",
			checkedAt: time.Now().Add(-modelDownloadRefreshInterval),
			err:       fmt.Errorf("ModelExpress unavailable"),
			wantCalls: 2,
		},
		{
			name:      "pending refresh schedules another check",
			requeue:   modelDownloadRequeueAfter,
			checkedAt: time.Now().Add(-modelDownloadRefreshInterval),
			wantCalls: 2,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Log("Refresh a running workload while preserving its downloaded builds")
			dgd := newModelDownloadDGD(modelDownloadTestBuildID)
			child := &v1alpha1.LPXGraphDeployment{Generation: 1}
			child.Status.ModelDownload = &v1alpha1.ModelDownloadStatus{
				Builds: []string{modelDownloadTestBuildID}, LastCheckedAt: &metav1.Time{Time: tt.checkedAt},
			}
			registry := newModelDownloadRegistry(t,
				map[string]bool{modelDownloadTestBuildID: tt.ready},
				map[string]error{modelDownloadTestBuildID: tt.err},
			)

			lpx := &graphReconciler{modelRegistry: registry}
			for range 2 {
				result, err := lpx.downloadModels(t.Context(), child, testBuildURLs(t, dgd, registry)).applyModels(child, true)
				require.ErrorIs(t, err, tt.err)
				require.Equal(t, tt.requeue, result.RequeueAfter)
			}
			if len(registry.calls) != tt.wantCalls {
				t.Fatalf("ModelExpress calls = %d, want %d", len(registry.calls), tt.wantCalls)
			}

			t.Log("Only a successful refresh starts another 24-hour cache window")
			if tt.wantCalls > 0 && tt.ready {
				require.True(t, child.Status.ModelDownload.LastCheckedAt.After(tt.checkedAt))
			} else {
				require.Equal(t, tt.checkedAt, child.Status.ModelDownload.LastCheckedAt.Time)
			}

			if !slices.Equal(child.Status.ModelDownload.Builds, []string{modelDownloadTestBuildID}) {
				t.Fatalf("downloaded builds = %v, want preserved", child.Status.ModelDownload.Builds)
			}
		})
	}
}

func TestPartialModelDownloadCache(t *testing.T) {
	t.Log("Check two builds while only the first one is available")
	dgd := newModelDownloadDGD(modelDownloadTestBuildID, modelDownloadTestSecondBuildID)
	registry := newModelDownloadRegistry(t, map[string]bool{modelDownloadTestBuildID: true}, nil)
	r := &graphReconciler{modelRegistry: registry}
	child := &v1alpha1.LPXGraphDeployment{}
	builds := testBuildURLs(t, dgd, registry)
	result, err := r.downloadModels(t.Context(), child, builds).applyModels(child, false)
	require.NoError(t, err)
	require.Equal(t, modelDownloadRequeueAfter, result.RequeueAfter)
	first := child.Status.ModelDownload.LastCheckedAt

	t.Log("Poll only the pending build without extending the first confirmation")
	registry.calls = nil
	result, err = r.downloadModels(t.Context(), child, builds).applyModels(child, false)
	require.NoError(t, err)
	require.Equal(t, modelDownloadRequeueAfter, result.RequeueAfter)
	require.Equal(t, []string{modelDownloadTestSecondBuildID}, registry.calls)
	require.Equal(t, first, child.Status.ModelDownload.LastCheckedAt)

	t.Log("Check both builds again after the first confirmation expires")
	child.Status.ModelDownload.LastCheckedAt = &metav1.Time{Time: time.Now().Add(-modelDownloadRefreshInterval)}
	registry.calls = nil
	registry.ready[modelDownloadTestSecondBuildID] = true
	result, err = r.downloadModels(t.Context(), child, builds).applyModels(child, false)
	require.NoError(t, err)
	require.Zero(t, result)
	require.Equal(t, []string{modelDownloadTestBuildID, modelDownloadTestSecondBuildID}, registry.calls)

	t.Log("Refresh the expired pair and reuse the first confirmation until the second completes")
	child.Status.ModelDownload.LastCheckedAt = &metav1.Time{Time: time.Now().Add(-modelDownloadRefreshInterval)}
	registry.ready[modelDownloadTestSecondBuildID] = false
	result, err = r.downloadModels(t.Context(), child, builds).applyModels(child, true)
	require.NoError(t, err)
	require.Equal(t, modelDownloadRequeueAfter, result.RequeueAfter)
	registry.calls = nil
	registry.ready[modelDownloadTestSecondBuildID] = true
	result, err = r.downloadModels(t.Context(), child, builds).applyModels(child, true)
	require.NoError(t, err)
	require.Zero(t, result)
	require.Equal(t, []string{modelDownloadTestSecondBuildID}, registry.calls)
}

func TestModelDownloadCacheAcrossRevisions(t *testing.T) {
	for _, tc := range []struct {
		name       string
		build      string
		cacheAge   time.Duration
		wantCached bool
	}{
		{name: "unchanged build survives an input edit", build: modelDownloadTestBuildID, wantCached: true},
		{name: "new build is checked after an input edit", build: modelDownloadTestSecondBuildID},
		{name: "expired cache is checked after an input edit", build: modelDownloadTestBuildID, cacheAge: modelDownloadRefreshInterval},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Log("Retain a previous build's successful download while changing the desired input")
			dgd := newModelDownloadDGD(tc.build)
			child := &v1alpha1.LPXGraphDeployment{Generation: 1}
			checkedAt := metav1.NewTime(time.Now().Add(-tc.cacheAge))
			child.Status.ModelDownload = &v1alpha1.ModelDownloadStatus{
				Builds: []string{modelDownloadTestBuildID}, LastCheckedAt: &checkedAt,
			}
			registry := newModelDownloadRegistry(t, nil, map[string]error{tc.build: fmt.Errorf("ModelExpress unavailable")})
			r := &graphReconciler{modelRegistry: registry}

			t.Log("Reuse only fresh matching builds; new or expired builds must be checked successfully")
			result, err := r.downloadModels(t.Context(), child, testBuildURLs(t, dgd, registry)).applyModels(child, false)
			require.Zero(t, result)
			if tc.wantCached {
				require.NoError(t, err)
				require.Empty(t, registry.calls)
				require.Equal(t, &checkedAt, child.Status.ModelDownload.LastCheckedAt)
				require.Equal(t, []string{tc.build}, child.Status.ModelDownload.Builds)
			} else {
				require.ErrorContains(t, err, "ModelExpress unavailable")
				require.Equal(t, []string{tc.build}, registry.calls)
				require.Empty(t, child.Status.ModelDownload.Builds)
				require.Nil(t, child.Status.ModelDownload.LastCheckedAt)
			}
		})
	}
}

type fakeModelDownloadRegistry struct {
	lpx.ModelRegistry
	ready map[string]bool
	err   map[string]error
	calls []string

	checkpointCalls []string

	acquireBuildCalls int
}

func (r *fakeModelDownloadRegistry) AcquireBuild(ctx context.Context, id string) (*lpx.Build, error) {
	r.acquireBuildCalls++
	return r.ModelRegistry.AcquireBuild(ctx, id)
}

func (r *fakeModelDownloadRegistry) EnsureDownloaded(_ context.Context, buildURL url.URL) (bool, error) {
	build := buildURL.String()
	r.calls = append(r.calls, build)
	return r.ready[build], r.err[build]
}

func newModelDownloadRegistry(t *testing.T, ready map[string]bool, errs map[string]error) *fakeModelDownloadRegistry {
	t.Helper()

	registry, err := lpx.NewModelRegistry("", nil)
	require.NoError(t, err)
	return &fakeModelDownloadRegistry{ModelRegistry: registry, ready: ready, err: errs}
}

// newModelDownloadDGD supplies only the component-to-build mapping consumed by download checks.
func newModelDownloadDGD(buildIDs ...string) *v1beta1.DynamoGraphDeployment {
	dgd := &v1beta1.DynamoGraphDeployment{}
	for index, buildID := range buildIDs {
		dgd.Spec.Components = append(dgd.Spec.Components, v1beta1.DynamoComponentDeploymentSharedSpec{
			ComponentName: fmt.Sprintf("model-%d", index), ComponentType: v1beta1.ComponentTypeLPX,
			LPX: &v1beta1.LPXConfig{BuildID: buildID},
		})
	}
	return dgd
}
