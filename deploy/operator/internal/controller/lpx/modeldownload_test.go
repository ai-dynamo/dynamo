/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package lpx

import (
	"context"
	"errors"
	"fmt"
	"net/url"
	"slices"
	"sync"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"

	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo/lpx"
	"github.com/stretchr/testify/require"
	"sigs.k8s.io/controller-runtime/pkg/client"
)

const (
	modelDownloadTestBuildID       = "gs://bucket/model/build"
	modelDownloadTestSecondBuildID = "gs://bucket/model/second-build"
	modelDownloadTestLocalBuildID  = "file:///models/local-build"
)

func TestCollectBuilds(t *testing.T) {
	registry := newModelDownloadRegistry(t)
	dgd := newModelDownloadDGD(modelDownloadTestSecondBuildID, modelDownloadTestLocalBuildID, modelDownloadTestBuildID, modelDownloadTestBuildID)
	dgd.Spec.Components = append(dgd.Spec.Components, v1beta1.DynamoComponentDeploymentSharedSpec{ComponentName: "worker", ComponentType: v1beta1.ComponentTypeWorker})
	builds, _, err := collectBuilds(dgd, registry)
	require.NoError(t, err)
	require.Len(t, builds, 2)
	require.Equal(t, modelDownloadTestBuildID, builds[0].String())
	require.Equal(t, modelDownloadTestSecondBuildID, builds[1].String())
	_, _, err = collectBuilds(newModelDownloadDGD("relative-build-id"), registry)
	require.ErrorContains(t, err, "model registry URL is not configured")
}

func TestRemovedBuildDuringManifestFailure(t *testing.T) {
	child, dgd, _ := newLPXTestDGD(t, lpx.PipelineHybrid)
	registry := newModelDownloadRegistry(t)
	registry.ModelRegistry = &snapshotFailureRegistry{ModelRegistry: registry.ModelRegistry, err: errors.New("manifest offline")}
	registry.ready = map[string]bool{modelDownloadTestSecondBuildID: true}
	registry.err = map[string]error{modelDownloadTestBuildID: errors.New("download offline")}
	r := newLPXTestReconciler(t, registry, child, dgd)
	component := dgd.GetComponentByName("lpx")
	component.LPX.BuildID = modelDownloadTestBuildID
	_, _, err := r.prepareWorkloads(t.Context(), child, dgd, false)
	require.NoError(t, err)
	processDownloads(t, r.downloads)
	exhaustDownload(t, r.downloads, modelDownloadTestBuildID)

	t.Log("Keep a valid reference when a sibling URL is invalid")
	invalid := component.DeepCopy()
	invalid.ComponentName = "invalid"
	invalid.LPX.BuildID = "relative-build-id"
	dgd.Spec.Components = append(dgd.Spec.Components, *invalid)
	for range 2 {
		slices.Reverse(dgd.Spec.Components)
		_, progress, err := r.prepareWorkloads(t.Context(), child, dgd, false)
		require.ErrorContains(t, err, "relative-build-id")
		require.Empty(t, registry.acquired)
		require.True(t, progress.waiting)
		require.False(t, progress.retry)
		require.Equal(t, maxDownloadAttempts, r.downloads.jobs[modelDownloadTestBuildID].failures)
	}
	component = &dgd.Spec.Components[0]
	component.LPX.BuildID = "invalid"
	_, _, err = r.prepareWorkloads(t.Context(), child, dgd, false)
	require.Error(t, err)
	component.LPX.BuildID = modelDownloadTestBuildID
	_, progress, err := r.prepareWorkloads(t.Context(), child, dgd, false)
	require.ErrorContains(t, err, "relative-build-id")
	require.True(t, progress.retry)
	processDownloads(t, r.downloads)
	exhaustDownload(t, r.downloads, modelDownloadTestBuildID)
	dgd.Spec.Components = dgd.Spec.Components[:1]

	t.Log("Switch to a build already confirmed for a different owner")
	other := dgd.DeepCopy()
	other.Name = "other"
	other.GetComponentByName("lpx").LPX.BuildID = modelDownloadTestSecondBuildID
	_, _, err = r.prepareWorkloads(t.Context(), child, other, false)
	require.NoError(t, err)
	processDownloads(t, r.downloads)
	component.LPX.BuildID = modelDownloadTestSecondBuildID
	q := r.downloads
	active, cancel := context.WithCancel(t.Context())
	defer cancel()
	q.jobs[modelDownloadTestBuildID].cancel = cancel
	q.ensure(other, modelDownloadTestBuildID, nil)
	q.ensure(dgd, checkpointTestKey, nil, modelDownloadTestSecondBuildID)
	pin := q.jobs[checkpointTestKey]
	for _, shared := range []bool{true, false} {
		if !shared {
			q.ensure(dgd, modelDownloadTestBuildID, nil)
			q.releaseExcept(client.ObjectKeyFromObject(other), nil)
		}
		registry.beforeAcquire = func(context.Context) {
			require.Equal(t, shared, active.Err() == nil)
			require.Same(t, pin, q.jobs[checkpointTestKey])
			if shared {
				require.NotContains(t, q.jobs[modelDownloadTestBuildID].owners, client.ObjectKeyFromObject(dgd))
			}
		}
		_, _, err = r.prepareWorkloads(t.Context(), child, dgd, false)
		require.ErrorContains(t, err, "manifest offline")
	}
	registry.beforeAcquire = nil

	t.Log("The original build gets a fresh attempt after its last owner left")
	component.LPX.BuildID = modelDownloadTestBuildID
	registry.calls = nil
	_, _, err = r.prepareWorkloads(t.Context(), child, dgd, false)
	require.NoError(t, err)
	processDownloads(t, r.downloads)
	require.Equal(t, []string{modelDownloadTestBuildID}, registry.calls)
}

type fakeModelDownloadRegistry struct {
	lpx.ModelRegistry
	ready           map[string]bool
	err             map[string]error
	calls           []string
	checkpointCalls []string

	mu            sync.Mutex
	acquired      []string
	beforeAcquire func(context.Context)
	buildURL      *url.URL
	distinct      bool
	order         []string
}

func (r *fakeModelDownloadRegistry) AcquireBuild(ctx context.Context, id string) (*lpx.Build, error) {
	if r.beforeAcquire != nil {
		r.beforeAcquire(ctx)
	}
	r.mu.Lock()
	r.acquired = append(r.acquired, id)
	r.order = append(r.order, "snapshot")
	r.mu.Unlock()
	return r.ModelRegistry.AcquireBuild(ctx, id)
}

func (r *fakeModelDownloadRegistry) BuildURL(id string) (*url.URL, error) {
	if r.buildURL != nil && r.distinct {
		return r.buildURL.JoinPath(id), nil
	}
	if r.buildURL != nil {
		return r.buildURL, nil
	}
	return r.ModelRegistry.BuildURL(id)
}

func (r *fakeModelDownloadRegistry) EnsureDownloaded(ctx context.Context, buildURL url.URL) (bool, error) {
	build := buildURL.String()
	r.calls = append(r.calls, build)
	r.order = append(r.order, "download")

	return r.ready[build], r.err[build]
}

func newModelDownloadRegistry(t *testing.T) *fakeModelDownloadRegistry {
	t.Helper()

	registry, err := lpx.NewModelRegistry("", nil)
	require.NoError(t, err)
	return &fakeModelDownloadRegistry{ModelRegistry: registry}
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

func TestManifestFailureFollowsItsOwnDownload(t *testing.T) {
	for _, state := range []string{"retryable", "confirmed", "exhausted", "local"} {
		for _, name := range []string{"a", "z"} {
			t.Run(state+"/"+name, func(t *testing.T) {
				id := modelDownloadTestSecondBuildID
				if state == "local" {
					id = modelDownloadTestLocalBuildID
				}
				dgd := loadTestDGD(t, lpx.PipelineSingle, modelDownloadTestBuildID)
				other := dgd.Spec.Components[0].DeepCopy()
				other.ComponentName, other.LPX.BuildID = name, id
				dgd.Spec.Components = append(dgd.Spec.Components, *other)
				child := newLPXTestDeployment(t, dgd)
				registry := newModelDownloadRegistry(t)
				registry.ModelRegistry = &snapshotFailureRegistry{ModelRegistry: registry.ModelRegistry, err: errors.New("offline")}
				r := newLPXTestReconciler(t, registry, child, dgd)
				_, _, _ = r.prepareWorkloads(t.Context(), child, dgd, true)
				switch state {
				case "confirmed":
					registry.ready = map[string]bool{id: true}
					r.downloads.process(t.Context(), id)
				case "exhausted":
					registry.err = map[string]error{id: errors.New("offline")}
					exhaustDownload(t, r.downloads, id)
				}
				_, progress, err := r.prepareWorkloads(t.Context(), child, dgd, true)
				require.True(t, progress.incomplete)
				require.True(t, progress.retry)
				if state == "retryable" {
					require.NoError(t, err)
				} else {
					require.ErrorContains(t, err, id)
					require.NotContains(t, err.Error(), modelDownloadTestBuildID)
				}
			})
		}
	}
}

func TestLPXRemoteManifestBatches(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		registry := newModelDownloadRegistry(t)
		registry.ModelRegistry = &snapshotFailureRegistry{ModelRegistry: registry.ModelRegistry, err: errors.New("offline")}
		var first atomic.Int32
		start := time.Now()
		registry.beforeAcquire = func(ctx context.Context) {
			if time.Since(start) == 0 {
				first.Add(1)
			}
			time.Sleep(17 * time.Second)
			if ctx.Err() != nil {
				t.Error(ctx.Err())
			}
		}
		dgd := newModelDownloadDGD()
		for _, id := range []string{"a", "b", "c", "d", "e", "a"} {
			stage := loadTestDGD(t, lpx.PipelineSingle, "gs://bucket/"+id).Spec.Components[0]
			stage.ComponentName = fmt.Sprintf("model-%d", len(dgd.Spec.Components))
			dgd.Spec.Components = append(dgd.Spec.Components, stage)
		}
		_, _, failures := lpx.ResolveWorkloadGroups(t.Context(), nil, dgd, "pcs", registry)
		require.EqualValues(t, 4, first.Load())
		require.Len(t, failures, 6)
		require.Len(t, registry.acquired, 5)
		require.Equal(t, 34*time.Second, time.Since(start))
	})
}
