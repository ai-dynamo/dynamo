/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package lpx

import (
	"context"
	"fmt"
	"net/url"
	"testing"
	"time"

	grovev1alpha1 "github.com/ai-dynamo/grove/operator/api/core/v1alpha1"
	"github.com/stretchr/testify/require"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/meta"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/client-go/tools/events"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/client/interceptor"

	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1alpha1"
	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo/lpx"
	commoncapnpv1 "github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo/lpx/manifest/common/v1"
	deploymentcapnpv1 "github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo/lpx/manifest/deployment/v1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo/lpx/manifest/testfixture"
)

const (
	checkpointTestModel    = "openai/gpt-oss-20b"
	checkpointTestRevision = "6cee5e81ee83917806bbde320786a8fb61efebee"
	checkpointTestKey      = checkpointTestModel + "@" + checkpointTestRevision
	checkpointTestOtherKey = "openai/gpt-oss-120b@0000000000000000000000000000000000000000"

	checkpointTestModelExpressURL = "http://modelexpress.dynamo-system.svc.cluster.local:8001"
)

func TestEnsureCheckpointsDownloaded(t *testing.T) {
	tests := []struct {
		name           string
		ready          map[string]bool
		err            map[string]error
		existing       []string
		wantErr        string
		wantCalls      []string
		wantDownloaded []string
		wantPending    []pendingDownload
	}{
		{
			name:           "downloads every checkpoint",
			ready:          map[string]bool{checkpointTestKey: true, checkpointTestOtherKey: true},
			wantCalls:      []string{checkpointTestOtherKey, checkpointTestKey},
			wantDownloaded: []string{checkpointTestOtherKey, checkpointTestKey},
		},
		{
			name:           "waits for a checkpoint download in progress",
			ready:          map[string]bool{checkpointTestOtherKey: true},
			wantCalls:      []string{checkpointTestOtherKey, checkpointTestKey},
			wantDownloaded: []string{checkpointTestOtherKey},
			wantPending:    []pendingDownload{{1, checkpointTestKey}},
		},
		{
			name:           "reports a download error with the checkpoint identity",
			ready:          map[string]bool{checkpointTestOtherKey: true},
			err:            map[string]error{checkpointTestKey: fmt.Errorf("repository not found")},
			wantErr:        `checkpoint "` + checkpointTestKey + `" download failed: repository not found`,
			wantCalls:      []string{checkpointTestOtherKey, checkpointTestKey},
			wantDownloaded: []string{checkpointTestOtherKey},
		},
		{
			name:           "reuses fresh checkpoint downloads",
			existing:       []string{checkpointTestOtherKey, checkpointTestKey},
			wantDownloaded: []string{checkpointTestOtherKey, checkpointTestKey},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Log("Select two checkpoints in key order")
			checkpoints := []*lpx.Checkpoint{
				{Model: "openai/gpt-oss-120b", Revision: "0000000000000000000000000000000000000000"},
				{Model: checkpointTestModel, Revision: checkpointTestRevision},
			}
			registry := newModelDownloadRegistry(t, tt.ready, tt.err)
			check := ensureDownloaded(t.Context(), checkpoints, tt.existing, &metav1.Time{Time: time.Now()}, "checkpoint", (*lpx.Checkpoint).Key, registry.EnsureCheckpointDownloaded)
			if tt.wantErr != "" {
				require.EqualError(t, check.err, tt.wantErr)
			} else {
				require.NoError(t, check.err)
			}
			require.Equal(t, tt.wantCalls, registry.checkpointCalls)
			require.Equal(t, tt.wantDownloaded, check.downloaded)
			require.Equal(t, tt.wantPending, check.pending)
		})
	}
}

func TestPartialCheckpointRefresh(t *testing.T) {
	t.Log("Refresh two published checkpoints while one is still downloading")
	child := &v1alpha1.LPXGraphDeployment{}
	child.Status.CheckpointDownload = &v1alpha1.CheckpointDownloadStatus{
		Checkpoints:   []string{checkpointTestOtherKey, checkpointTestKey},
		LastCheckedAt: &metav1.Time{Time: time.Now().Add(-modelDownloadRefreshInterval)},
	}
	checkpoints := []*lpx.Checkpoint{
		{Model: "openai/gpt-oss-120b", Revision: "0000000000000000000000000000000000000000"},
		{Model: checkpointTestModel, Revision: checkpointTestRevision},
	}
	registry := newModelDownloadRegistry(t, map[string]bool{checkpointTestKey: true}, nil)
	r := &graphReconciler{modelRegistry: registry}
	result, err := r.downloadCheckpoints(t.Context(), child, checkpoints).applyCheckpoints(child, true)
	require.NoError(t, err)
	require.Equal(t, modelDownloadRequeueAfter, result.RequeueAfter)

	t.Log("Only the pending checkpoint needs another check")
	registry.checkpointCalls = nil
	registry.ready[checkpointTestOtherKey] = true
	result, err = r.downloadCheckpoints(t.Context(), child, checkpoints).applyCheckpoints(child, true)
	require.NoError(t, err)
	require.Zero(t, result)
	require.Equal(t, []string{checkpointTestOtherKey}, registry.checkpointCalls)
}

func TestHybridCheckpointDownloadGatesRendering(t *testing.T) {
	t.Log("Deploy a hybrid build whose deployment contract names a checkpoint that is still downloading")
	child, dgd, baseRegistry := newLPXCheckpointTestDGD(t, lpx.PipelineHybrid)
	build := &downloadOrderedLPXRegistry{ModelRegistry: baseRegistry, buildURL: url.URL{Scheme: "gs", Host: "bucket", Path: "/build-v1"}, downloaded: true}
	registry := &fakeModelDownloadRegistry{ModelRegistry: build, ready: map[string]bool{build.buildURL.String(): true}}
	reconciler := newLPXCheckpointTestReconciler(t, registry, child, dgd)
	request := ctrl.Request{NamespacedName: client.ObjectKeyFromObject(child)}

	t.Log("Hold the workload and name the pending checkpoint in the Ready condition")
	result, err := reconciler.Reconcile(t.Context(), request)
	require.NoError(t, err)
	require.Equal(t, modelDownloadRequeueAfter, result.RequeueAfter)
	require.Equal(t, []string{checkpointTestKey}, registry.checkpointCalls)
	require.NoError(t, reconciler.Get(t.Context(), request.NamespacedName, child))
	ready := meta.FindStatusCondition(child.Status.Conditions, v1alpha1.LPXReadyCondition)
	require.NotNil(t, ready)
	require.Equal(t, metav1.ConditionFalse, ready.Status)
	require.Equal(t, checkpointDownloadPendingMessage+": "+checkpointTestKey, ready.Message)
	require.NotNil(t, child.Status.CheckpointDownload)
	require.Empty(t, child.Status.CheckpointDownload.Checkpoints)
	sets := &grovev1alpha1.PodCliqueSetList{}
	require.NoError(t, reconciler.List(t.Context(), sets))
	require.Empty(t, sets.Items)

	t.Log("A manifest failure delays the next attempt to download the same checkpoint")
	warnings := reconciler.recorder.(*events.FakeRecorder).Events
	missing := fmt.Errorf("checkpoint unavailable")
	registry.err = map[string]error{checkpointTestKey: missing}
	checkLPXReconcile(t, reconciler, child, missing, v1alpha1.LPXReadyReasonFailed)
	offline := fmt.Errorf("manifest unavailable")
	reconciler.modelRegistry = &snapshotFailureRegistry{ModelRegistry: registry, err: offline}
	checkLPXReconcile(t, reconciler, child, offline, v1alpha1.LPXReadyReasonFailed)
	require.Contains(t, meta.FindStatusCondition(child.Status.Conditions, v1alpha1.LPXReadyCondition).Message, offline.Error())

	t.Log("The same checkpoint must wait for the expired build confirmation")
	reconciler.modelRegistry = registry
	registry.err = nil
	child.Status.ModelDownload.LastCheckedAt = &metav1.Time{Time: time.Now().Add(-modelDownloadRefreshInterval)}
	require.NoError(t, reconciler.Status().Update(t.Context(), child))
	registry.ready = nil
	checkLPXReconcile(t, reconciler, child, nil, v1alpha1.LPXReadyReasonPending)
	ready = meta.FindStatusCondition(child.Status.Conditions, v1alpha1.LPXReadyCondition)
	require.Contains(t, ready.Message, modelDownloadPendingMessage)
	require.Contains(t, ready.Message, missing.Error())

	t.Log("Warn the DGD for each failed build or checkpoint download")
	buildErr := fmt.Errorf("build unavailable")
	registry.err = map[string]error{build.buildURL.String(): buildErr, checkpointTestKey: missing}
	checkLPXReconcile(t, reconciler, child, buildErr, v1alpha1.LPXReadyReasonFailed)
	delete(registry.err, build.buildURL.String())
	registry.ready = map[string]bool{build.buildURL.String(): true}
	checkLPXReconcile(t, reconciler, child, missing, v1alpha1.LPXReadyReasonFailed)
	require.Len(t, warnings, 3)
	require.Contains(t, <-warnings, "Warning ModelExpressDownloadFailed checkpoint")
	require.Contains(t, <-warnings, buildErr.Error())
	require.Contains(t, <-warnings, missing.Error())

	t.Log("Show the last checkpoint error when the retry starts")
	registry.err = nil
	checkLPXReconcile(t, reconciler, child, nil, v1alpha1.LPXReadyReasonPending)
	require.Contains(t, meta.FindStatusCondition(child.Status.Conditions, v1alpha1.LPXReadyCondition).Message, missing.Error())

	t.Log("Render the workload with the checkpoint snapshot once Model Express completes it")
	registry.ready = map[string]bool{checkpointTestKey: true}
	_, err = reconciler.Reconcile(t.Context(), request)
	require.NoError(t, err)
	require.NoError(t, reconciler.Get(t.Context(), request.NamespacedName, child))
	require.Equal(t, []string{checkpointTestKey}, child.Status.CheckpointDownload.Checkpoints)
	require.NotNil(t, child.Status.CheckpointDownload.LastCheckedAt)
	require.NoError(t, reconciler.List(t.Context(), sets))
	require.Len(t, sets.Items, 1)
	require.Equal(t, []string{"/models/models--openai--gpt-oss-20b/snapshots/" + checkpointTestRevision}, renderedWeightsPaths(sets.Items[0]))
}

func TestLPUOnlyBuildIgnoresItsCheckpoint(t *testing.T) {
	t.Log("Deploy an LPU-only build whose deployment contract names a checkpoint")
	child, dgd, baseRegistry := newLPXCheckpointTestDGD(t, lpx.PipelineSingle)
	registry := &fakeModelDownloadRegistry{ModelRegistry: baseRegistry}
	reconciler := newLPXCheckpointTestReconciler(t, registry, child, dgd)

	t.Log("Render without a download because no Cyborg conductor reads the checkpoint")
	_, err := reconciler.Reconcile(t.Context(), ctrl.Request{NamespacedName: client.ObjectKeyFromObject(child)})
	require.NoError(t, err)
	require.Empty(t, registry.checkpointCalls)
	sets := &grovev1alpha1.PodCliqueSetList{}
	require.NoError(t, reconciler.List(t.Context(), sets))
	require.Len(t, sets.Items, 1)
	require.Empty(t, renderedWeightsPaths(sets.Items[0]))
}

func (r *fakeModelDownloadRegistry) EnsureCheckpointDownloaded(_ context.Context, checkpoint *lpx.Checkpoint) (bool, error) {
	key := checkpoint.Key()
	r.checkpointCalls = append(r.checkpointCalls, key)
	return r.ready[key], r.err[key]
}

func TestDownloadRefreshAt(t *testing.T) {
	buildCheck := metav1.NewTime(time.Date(2026, 10, 6, 12, 0, 0, 0, time.UTC))
	checkpointCheck := metav1.NewTime(buildCheck.Add(-time.Hour))
	tests := []struct {
		name          string
		status        v1alpha1.LPXGraphDeploymentStatus
		wantRefreshAt time.Time
		wantFound     bool
	}{
		{name: "no recorded check"},
		{
			name:          "build check only",
			status:        v1alpha1.LPXGraphDeploymentStatus{ModelDownload: &v1alpha1.ModelDownloadStatus{LastCheckedAt: &buildCheck}},
			wantRefreshAt: buildCheck.Add(modelDownloadRefreshInterval),
			wantFound:     true,
		},
		{
			name:          "checkpoint check with a local build",
			status:        v1alpha1.LPXGraphDeploymentStatus{CheckpointDownload: &v1alpha1.CheckpointDownloadStatus{LastCheckedAt: &checkpointCheck}},
			wantRefreshAt: checkpointCheck.Add(modelDownloadRefreshInterval),
			wantFound:     true,
		},
		{
			name: "earlier of both checks",
			status: v1alpha1.LPXGraphDeploymentStatus{
				ModelDownload:      &v1alpha1.ModelDownloadStatus{LastCheckedAt: &buildCheck},
				CheckpointDownload: &v1alpha1.CheckpointDownloadStatus{LastCheckedAt: &checkpointCheck},
			},
			wantRefreshAt: checkpointCheck.Add(modelDownloadRefreshInterval),
			wantFound:     true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Log("Schedule the Ready refresh from the earliest recorded download check")
			refreshAt, found := downloadRefreshAt(&tt.status)
			require.Equal(t, tt.wantFound, found)
			require.True(t, tt.wantRefreshAt.Equal(refreshAt), "refreshAt = %v, want %v", refreshAt, tt.wantRefreshAt)
		})
	}
}

func TestAdoptBuildCheckpoints(t *testing.T) {
	const modelExpressURL = checkpointTestModelExpressURL
	for _, test := range []struct {
		name            string
		modelExpressURL string
		observed        int64
		recorded        bool
		want            bool
	}{
		{name: "no Model Express ignores build checkpoints", observed: 1},
		{name: "new input adopts build checkpoints", modelExpressURL: modelExpressURL, observed: 1, want: true},
		{name: "operator upgrade leaves a running deployment alone", modelExpressURL: modelExpressURL, observed: 2},
		{name: "recorded adoption persists", modelExpressURL: modelExpressURL, observed: 2, recorded: true, want: true},
	} {
		t.Run(test.name, func(t *testing.T) {
			t.Log("Observe a deployment at generation 2")
			deployment := &v1alpha1.LPXGraphDeployment{Generation: 2}
			deployment.Status.ObservedGeneration = test.observed
			if test.recorded {
				deployment.Status.CheckpointDownload = &v1alpha1.CheckpointDownloadStatus{}
			}

			t.Log("Adopt build checkpoints only with Model Express, for new input or an existing record")
			markBuildCheckpointAdoption(test.modelExpressURL, deployment)
			require.Equal(t, test.want, adoptBuildCheckpoints(test.modelExpressURL, deployment))
		})
	}
}

func TestBuildCheckpointAdoptionSurvivesPendingBuildDownload(t *testing.T) {
	const modelExpressURL = checkpointTestModelExpressURL

	t.Log("Record adoption when a new deployment is first reconciled")
	deployment := &v1alpha1.LPXGraphDeployment{Generation: 1}
	markBuildCheckpointAdoption(modelExpressURL, deployment)

	t.Log("A reconcile that waits for the build download still observes the generation")
	deployment.Status.ObservedGeneration = deployment.Generation

	t.Log("Render after the build download with the build checkpoint adopted")
	markBuildCheckpointAdoption(modelExpressURL, deployment)
	require.True(t, adoptBuildCheckpoints(modelExpressURL, deployment))

	t.Log("A resolution without checkpoints keeps the record")
	r := &graphReconciler{}
	result, err := r.downloadCheckpoints(t.Context(), deployment, nil).applyCheckpoints(deployment, false)
	require.NoError(t, err)
	require.Zero(t, result)
	require.True(t, adoptBuildCheckpoints(modelExpressURL, deployment))

	t.Log("A deployment that never recorded adoption still has no record")
	upgraded := &v1alpha1.LPXGraphDeployment{Generation: 1}
	upgraded.Status.ObservedGeneration = upgraded.Generation
	_, err = r.downloadCheckpoints(t.Context(), upgraded, nil).applyCheckpoints(upgraded, false)
	require.NoError(t, err)
	require.Nil(t, upgraded.Status.CheckpointDownload)
}

func publishBeforeCheckpointAdoption(
	t *testing.T, child *v1alpha1.LPXGraphDeployment, dgd *v1beta1.DynamoGraphDeployment, base lpx.ModelRegistry,
) (*graphReconciler, *fakeModelDownloadRegistry) {
	t.Helper()
	child.Status.ObservedGeneration = child.Generation
	build := &downloadOrderedLPXRegistry{ModelRegistry: base, buildURL: url.URL{Scheme: "gs", Host: "bucket", Path: "/build-v1"}, downloaded: true}
	registry := &fakeModelDownloadRegistry{ModelRegistry: build, ready: map[string]bool{build.buildURL.String(): true}}
	r, selected := newPreparedLPXTestReconciler(t, lpx.WithoutBuildCheckpoints(registry), t.Context(), child, dgd)
	r.config.Infrastructure.ModelExpressURL = checkpointTestModelExpressURL
	publishBoundLPX(t, r, child, dgd, selected)
	r.modelRegistry = registry
	checkLPXReconcile(t, r, child, nil, v1alpha1.LPXReadyReasonReady)
	return r, registry
}

func TestCheckpointAdoptionBeforeCyborgRender(t *testing.T) {
	ctx := t.Context()
	root := t.TempDir()
	const buildID = "build-v1"
	writeTestGraphBuild(t, root, buildID, checkpointTestManifest(t, lpx.PipelineHybrid, checkpointTestModel, checkpointTestRevision, 2, 2))
	base, err := lpx.NewModelRegistry(root, nil)
	require.NoError(t, err)
	dgd := loadTestDGD(t, lpx.PipelineHybrid, buildID)
	dgd.Spec.Components[0].ComponentRole(v1beta1.ComponentRoleLPXConductor).Replicas = new(int32(4))
	child := newLPXTestDeployment(t, dgd)
	r, registry := publishBeforeCheckpointAdoption(t, child, dgd, base)

	t.Log("Adopt checkpoints while the manifest is unavailable, then restore the published width")
	edited := dgd.DeepCopy()
	edited.Spec.Components[0].ComponentRole(v1beta1.ComponentRoleLPXConductor).Replicas = new(int32(5))
	offline := status.Error(codes.Unavailable, "offline")
	outage := &snapshotFailureRegistry{ModelRegistry: registry, err: offline}
	r.modelRegistry = outage
	updateTestDGD(t, r, child, edited)
	checkLPXReconcile(t, r, child, offline, v1alpha1.LPXReadyReasonFailed)
	updateTestDGD(t, r, child, dgd)
	checkLPXReconcile(t, r, child, offline, v1alpha1.LPXReadyReasonFailed)
	require.EqualValues(t, 1, *child.Status.Components["lpx"].AvailableReplicas)

	t.Log("Confirm the checkpoint before the invalid conductor width blocks publication")
	before, err := getPodCliqueSet(ctx, r.Client, child)
	require.NoError(t, err)
	registry.ready[checkpointTestKey] = true
	updateTestDGD(t, r, child, edited)
	r.modelRegistry = registry
	_, err = r.Reconcile(ctx, ctrl.Request{NamespacedName: client.ObjectKeyFromObject(child)})
	require.ErrorContains(t, err, "must be divisible by ioFpgaCount 2")
	require.Equal(t, []string{checkpointTestKey}, registry.checkpointCalls)
	after, err := getPodCliqueSet(ctx, r.Client, child)
	require.NoError(t, err)
	require.Equal(t, before.ResourceVersion, after.ResourceVersion)
	require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(child), child))
	require.True(t, meta.IsStatusConditionTrue(child.Status.Conditions, checkpointMismatchCondition))
	updateTestDGD(t, r, child, dgd)
	r.modelRegistry = outage
	checkLPXReconcile(t, r, child, offline, v1alpha1.LPXReadyReasonFailed)
	require.EqualValues(t, 1, *child.Status.Components["lpx"].AvailableReplicas)
}

func TestCheckpointFreeHybridRollbackDuringOutage(t *testing.T) {
	const buildID = "build-v1"
	base := newLPXTestRegistryWithPartitionsAndPipeline(t, buildID, []int{7, 8}, lpx.PipelineHybrid)
	dgd := loadTestDGD(t, lpx.PipelineHybrid, buildID)
	child := newLPXTestDeployment(t, dgd)
	r, registry := publishBeforeCheckpointAdoption(t, child, dgd, base)
	before, err := getPodCliqueSet(t.Context(), r.Client, child)
	require.NoError(t, err)

	offline := status.Error(codes.Unavailable, "offline")
	r.modelRegistry = &snapshotFailureRegistry{ModelRegistry: registry, err: offline}
	edited := dgd.DeepCopy()
	edited.Spec.Components[0].ComponentRole(v1beta1.ComponentRoleLPXConductor).PodTemplate.Spec.Containers[0].Image = "cyborg:new"
	updateTestDGD(t, r, child, edited)
	checkLPXReconcile(t, r, child, offline, v1alpha1.LPXReadyReasonFailed)
	updateTestDGD(t, r, child, dgd)
	checkLPXReconcile(t, r, child, offline, v1alpha1.LPXReadyReasonReady)
	require.True(t, meta.IsStatusConditionTrue(child.Status.Conditions, refreshFailedCondition))
	require.Empty(t, registry.checkpointCalls)
	after, err := getPodCliqueSet(t.Context(), r.Client, child)
	require.NoError(t, err)
	require.Equal(t, before.ResourceVersion, after.ResourceVersion)
}

func TestCheckpointAdoptionSurvivesImageRollback(t *testing.T) {
	t.Log("Observe a serving hybrid that predates checkpoint adoption")
	child, dgd, base := newLPXCheckpointTestDGD(t, lpx.PipelineHybrid)
	r, registry := publishBeforeCheckpointAdoption(t, child, dgd, base)

	t.Log("Adopt a checkpoint during an image edit and revert before publication")
	edited := dgd.DeepCopy()
	edited.Spec.Components[0].ComponentRole(v1beta1.ComponentRoleLPXConductor).PodTemplate.Spec.Containers[0].Image = "cyborg:new"
	updateTestDGD(t, r, child, edited)
	missing := fmt.Errorf("checkpoint unavailable")
	registry.err = map[string]error{checkpointTestKey: missing}
	checkLPXReconcile(t, r, child, missing, v1alpha1.LPXReadyReasonFailed)
	updateTestDGD(t, r, child, dgd)

	t.Log("The manifest is unavailable on the first pass after rollback")
	offline := status.Error(codes.Unavailable, "offline")
	outage := &snapshotFailureRegistry{ModelRegistry: registry, err: offline}
	r.modelRegistry = outage
	checkLPXReconcile(t, r, child, offline, v1alpha1.LPXReadyReasonFailed)
	require.EqualValues(t, 1, *child.Status.Components["lpx"].AvailableReplicas)

	t.Log("A pending retry still needs to publish the checkpoint")
	r.modelRegistry = registry
	checkLPXReconcile(t, r, child, missing, v1alpha1.LPXReadyReasonFailed)
	registry.err = nil
	checkLPXReconcile(t, r, child, nil, v1alpha1.LPXReadyReasonPending)
	r.modelRegistry = outage
	checkLPXReconcile(t, r, child, offline, v1alpha1.LPXReadyReasonFailed)

	t.Log("The PCS publishes the checkpoint but the child status write fails")
	registry.ready[checkpointTestKey] = true
	r.modelRegistry = registry
	original := r.Client
	writeErr := fmt.Errorf("status write failed")
	r.Client = interceptor.NewClient(original.(client.WithWatch), interceptor.Funcs{
		SubResourceUpdate: func(context.Context, client.Client, string, client.Object, ...client.SubResourceUpdateOption) error {
			return writeErr
		},
	})
	_, err := r.Reconcile(t.Context(), ctrl.Request{NamespacedName: client.ObjectKeyFromObject(child)})
	require.ErrorIs(t, err, writeErr)
	r.Client = original
	r.modelRegistry = outage
	checkLPXReconcile(t, r, child, offline, v1alpha1.LPXReadyReasonReady)
	require.True(t, meta.IsStatusConditionTrue(child.Status.Conditions, refreshFailedCondition))
	require.Nil(t, meta.FindStatusCondition(child.Status.Conditions, checkpointDownloadFailedCondition))

	t.Log("Discard the rejected registry's checkpoint error while the original build is pending")
	root := t.TempDir()
	writeLPXCheckpointTestBuild(t, root, "build-v1", lpx.PipelineHybrid, "openai/gpt-oss-120b", "0000000000000000000000000000000000000000")
	rejected, err := lpx.NewModelRegistry(root, nil)
	require.NoError(t, err)
	build := registry.ModelRegistry
	other := &downloadOrderedLPXRegistry{ModelRegistry: rejected, buildURL: url.URL{Scheme: "gs", Host: "other", Path: "/build-v1"}, downloaded: true}
	registry.ModelRegistry = other
	registry.ready = map[string]bool{other.buildURL.String(): true}
	registry.err = map[string]error{checkpointTestOtherKey: missing}
	r.modelRegistry = registry
	checkLPXReconcile(t, r, child, missing, v1alpha1.LPXReadyReasonFailed)
	registry.ModelRegistry = build
	registry.ready = nil
	result := checkLPXReconcile(t, r, child, nil, v1alpha1.LPXReadyReasonReady)
	require.Equal(t, modelDownloadRequeueAfter, result.RequeueAfter)
	require.Nil(t, meta.FindStatusCondition(child.Status.Conditions, checkpointDownloadFailedCondition))
}

func TestCheckpointRefreshRequiresPublishedCheckpoint(t *testing.T) {
	t.Log("Publish a hybrid workload with a pinned checkpoint")
	ctx := t.Context()
	child, dgd, base := newLPXCheckpointTestDGD(t, lpx.PipelineHybrid)
	registry := &fakeModelDownloadRegistry{ModelRegistry: base, ready: map[string]bool{checkpointTestKey: true}}
	r, selected := newPreparedLPXTestReconciler(t, registry, ctx, child, dgd)
	r.config.Infrastructure.ModelExpressURL = checkpointTestModelExpressURL
	publishBoundLPX(t, r, child, dgd, selected)
	checkLPXReconcile(t, r, child, nil, v1alpha1.LPXReadyReasonReady)

	t.Log("Change the file root after the shared checkpoint expires")
	child.Status.CheckpointDownload.LastCheckedAt = &metav1.Time{Time: time.Now().Add(-modelDownloadRefreshInterval)}
	require.NoError(t, r.Status().Update(ctx, child))
	root := t.TempDir()
	writeLPXCheckpointTestBuild(t, root, "build-v1", lpx.PipelineHybrid, checkpointTestModel, checkpointTestRevision)
	other, err := lpx.NewModelRegistry(root, nil)
	require.NoError(t, err)
	registry.ModelRegistry = other
	registry.ready = nil
	checkLPXReconcile(t, r, child, nil, v1alpha1.LPXReadyReasonPending)
	offline := fmt.Errorf("offline")
	registry.err = map[string]error{checkpointTestKey: offline}
	checkLPXReconcile(t, r, child, offline, v1alpha1.LPXReadyReasonFailed)

	t.Log("Only the published root can retain readiness during the outage")
	registry.ModelRegistry = base
	checkLPXReconcile(t, r, child, offline, v1alpha1.LPXReadyReasonReady)

	t.Log("Publish the new root and allow refresh there")
	registry.ModelRegistry = other
	registry.ready = map[string]bool{checkpointTestKey: true}
	registry.err = nil
	checkLPXReconcile(t, r, child, nil, v1alpha1.LPXReadyReasonReady)
	child.Status.CheckpointDownload.LastCheckedAt = &metav1.Time{Time: time.Now().Add(-modelDownloadRefreshInterval)}
	require.NoError(t, r.Status().Update(ctx, child))
	registry.err = map[string]error{checkpointTestKey: offline}
	checkLPXReconcile(t, r, child, offline, v1alpha1.LPXReadyReasonReady)

	t.Log("Fail the PCS write after a different checkpoint at the same root downloads")
	old := time.Now().Add(-time.Hour)
	child.Status.CheckpointDownload.LastCheckedAt = &metav1.Time{Time: old}
	require.NoError(t, r.Status().Update(ctx, child))
	writeLPXCheckpointTestBuild(t, root, "build-v1", lpx.PipelineHybrid, "openai/gpt-oss-120b", "0000000000000000000000000000000000000000")
	registry.ready = map[string]bool{checkpointTestOtherKey: true}
	r.Client = interceptor.NewClient(r.Client.(client.WithWatch), interceptor.Funcs{
		Update: func(ctx context.Context, c client.WithWatch, obj client.Object, opts ...client.UpdateOption) error {
			if _, ok := obj.(*grovev1alpha1.PodCliqueSet); ok {
				return apierrors.NewConflict(schema.GroupResource{Resource: "podcliquesets"}, obj.GetName(), offline)
			}
			return c.Update(ctx, obj, opts...)
		},
	})
	checkLPXReconcile(t, r, child, nil, v1alpha1.LPXReadyReasonPending)
	require.Equal(t, []string{checkpointTestOtherKey}, child.Status.CheckpointDownload.Checkpoints)
	require.True(t, child.Status.CheckpointDownload.LastCheckedAt.After(old))

	t.Log("A failed check of the unpublished checkpoint must still fail the replacement")
	child.Status.CheckpointDownload.LastCheckedAt = &metav1.Time{Time: time.Now().Add(-modelDownloadRefreshInterval)}
	require.NoError(t, r.Status().Update(ctx, child))
	registry.err = map[string]error{checkpointTestOtherKey: offline}
	checkLPXReconcile(t, r, child, offline, v1alpha1.LPXReadyReasonFailed)
}

func TestCheckpointRefreshGatesExternalScaleOut(t *testing.T) {
	t.Log("Scale out a published workload with an expired checkpoint")
	ctx := t.Context()
	child, dgd, base := newLPXCheckpointTestDGD(t, lpx.PipelineHybrid)
	dgd.Spec.Components[0].Replicas = nil
	registry := &fakeModelDownloadRegistry{ModelRegistry: base, ready: map[string]bool{checkpointTestKey: true}}
	r, selected := newPreparedLPXTestReconciler(t, registry, ctx, child, dgd)
	r.config.Infrastructure.ModelExpressURL = checkpointTestModelExpressURL
	objects := publishBoundLPX(t, r, child, dgd, selected)
	pcs := findLPXTestPodCliqueSet(t, objects)
	checkLPXReconcile(t, r, child, nil, v1alpha1.LPXReadyReasonReady)
	child.Status.CheckpointDownload.LastCheckedAt = &metav1.Time{Time: time.Now().Add(-25 * time.Hour).Truncate(time.Second)}
	require.NoError(t, r.Status().Update(ctx, child))
	confirmed := child.Status.CheckpointDownload.DeepCopy()
	group := getResource[*grovev1alpha1.PodCliqueScalingGroup](t, objects, selected.workload.ScalingGroup())
	require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(group), group))
	group.Spec.Replicas = 2
	require.NoError(t, r.Update(ctx, group))
	scaled := materializeLPXTestPCS(t, child, pcs.DeepCopy(), map[string]int32{group.Name: 2})
	for _, name := range group.Spec.CliqueNames {
		clique := getResource[*grovev1alpha1.PodClique](t, scaled, group.Name+"-1-"+name)
		require.NoError(t, r.Create(ctx, clique))
	}

	t.Log("Block the second request until the checkpoint is confirmed again")
	registry.ready = nil
	for _, failure := range []error{fmt.Errorf("offline"), nil} {
		registry.err = map[string]error{checkpointTestKey: failure}
		result := checkLPXReconcile(t, r, child, failure, v1alpha1.LPXReadyReasonPending)
		if failure == nil {
			require.Equal(t, modelDownloadRequeueAfter, result.RequeueAfter)
		}
		require.Equal(t, confirmed, child.Status.CheckpointDownload)
		require.True(t, meta.IsStatusConditionTrue(child.Status.Conditions, "ModelExpressRefreshFailed"))
		requests, err := r.getPipelineRequests(ctx, pcs)
		require.NoError(t, err)
		require.Len(t, requests, 1)
	}
	registry.ready = map[string]bool{checkpointTestKey: true}
	checkLPXReconcile(t, r, child, nil, v1alpha1.LPXReadyReasonPending)
	require.True(t, meta.IsStatusConditionFalse(child.Status.Conditions, "ModelExpressRefreshFailed"))
	requests, err := r.getPipelineRequests(ctx, pcs)
	require.NoError(t, err)
	require.Len(t, requests, 2)
}

func TestPendingCheckpointKeepsReleasingAgentPods(t *testing.T) {
	for _, test := range []struct {
		name        string
		err         error
		wantRequeue time.Duration
		wantErr     string
	}{
		{name: "download in progress", wantRequeue: modelDownloadRequeueAfter},
		{
			name:    "download error",
			err:     fmt.Errorf("model express unavailable"),
			wantErr: fmt.Sprintf("checkpoint %q download failed: model express unavailable", checkpointTestKey),
		},
	} {
		t.Run(test.name, func(t *testing.T) {
			t.Log("Publish a hybrid workload whose checkpoint is not downloaded")
			ctx := t.Context()
			child, dgd, baseRegistry := newLPXCheckpointTestDGD(t, lpx.PipelineHybrid)
			registry := &fakeModelDownloadRegistry{ModelRegistry: baseRegistry, err: map[string]error{checkpointTestKey: test.err}}
			r, selected := newPreparedLPXTestReconciler(t, registry, ctx, child, dgd)
			r.config.Infrastructure.ModelExpressURL = checkpointTestModelExpressURL
			objects := lpxMaterializedObjects(t, r, child, dgd, selected)
			createLPXTestObjects(t, ctx, r.Client, objects...)
			publishSelectedLPXForTest(t, ctx, r, child, selected)

			t.Log("Journal one Agent Pod for release")
			agentClique := getResource[*grovev1alpha1.PodClique](t, objects, lpxTestAgentCliqueName(selected.workload, 0, 0))
			pod := &corev1.Pod{
				Namespace: child.Namespace, Name: "released", UID: "released-uid",
				OwnerReferences: []metav1.OwnerReference{*metav1.NewControllerRef(agentClique, grovev1alpha1.SchemeGroupVersion.WithKind("PodClique"))}}
			sibling := pod.DeepCopy()
			sibling.Name, sibling.UID = "sibling", "sibling-uid"
			createLPXTestObjects(t, ctx, r.Client, pod, sibling)
			request := getTestPipelineRequest(t, ctx, r, child.Namespace, selected.requests[0].Name)
			request.Status = newLPXTestReleaseRequest(pod).Status
			require.NoError(t, r.Update(ctx, request))

			t.Log("Release the journaled Pod once while the checkpoint holds forward publication")
			result, err := r.Reconcile(ctx, ctrl.Request{NamespacedName: client.ObjectKeyFromObject(child)})
			if test.wantErr != "" {
				require.EqualError(t, err, test.wantErr)
				warnings := r.recorder.(*events.FakeRecorder).Events
				require.Len(t, warnings, 1)
				require.Contains(t, <-warnings, "Warning ModelExpressDownloadFailed "+test.wantErr)
			} else {
				require.NoError(t, err)
				require.Equal(t, test.wantRequeue, result.RequeueAfter)
			}
			require.Equal(t, []string{checkpointTestKey}, registry.checkpointCalls)
			require.True(t, apierrors.IsNotFound(r.Get(ctx, client.ObjectKeyFromObject(pod), &corev1.Pod{})))
			require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(sibling), &corev1.Pod{}))
		})
	}
}

func TestPendingCheckpointHoldsAnAddedWorkload(t *testing.T) {
	t.Log("Publish one hybrid workload whose checkpoint is downloaded")
	ctx := t.Context()
	_, dgd, baseRegistry := newLPXCheckpointTestDGD(t, lpx.PipelineHybrid)
	dgd.Spec.Components[0].Replicas = new(int32(1))
	child := newLPXTestDeployment(t, dgd)
	registry := &fakeModelDownloadRegistry{ModelRegistry: baseRegistry, ready: map[string]bool{checkpointTestKey: true}}
	r, selected := newPreparedLPXTestReconciler(t, registry, ctx, child, dgd)
	r.config.Infrastructure.ModelExpressURL = checkpointTestModelExpressURL
	objects := lpxMaterializedObjects(t, r, child, dgd, selected)
	createLPXTestObjects(t, ctx, r.Client, objects...)
	publishSelectedLPXForTest(t, ctx, r, child, selected)
	key := ctrl.Request{NamespacedName: client.ObjectKeyFromObject(child)}
	_, err := r.Reconcile(ctx, key)
	require.NoError(t, err)
	before := findLPXTestPodCliqueSet(t, objects)

	t.Log("Add a second workload, which renames the scaling groups, while its checkpoint download is pending")
	require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(dgd), dgd))
	second := dgd.Spec.Components[0].DeepCopy()
	second.ComponentName = "second"
	dgd.Spec.Components = append(dgd.Spec.Components, *second)
	require.NoError(t, r.Update(ctx, dgd))
	require.NoError(t, r.Get(ctx, key.NamespacedName, child))
	child.Spec.InputRevision = mustLPXInputRevision(t, dgd)
	child.Generation++
	require.NoError(t, r.Update(ctx, child))
	child.Status.CheckpointDownload = &v1alpha1.CheckpointDownloadStatus{}
	require.NoError(t, r.Status().Update(ctx, child))
	registry.ready = nil

	t.Log("Hold the existing PodCliqueSet without deriving capacity for the new layout")
	result, err := r.Reconcile(ctx, key)
	require.NoError(t, err)
	require.Equal(t, modelDownloadRequeueAfter, result.RequeueAfter)
	live := &grovev1alpha1.PodCliqueSet{}
	require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(before), live))
	require.True(t, live.DeletionTimestamp.IsZero())
	require.Equal(t, before.Spec.Template.PodCliqueScalingGroupConfigs, live.Spec.Template.PodCliqueScalingGroupConfigs)
}

func TestPendingCheckpointReusesConfirmedCheckpoints(t *testing.T) {
	t.Log("Deploy two hybrid workloads whose builds name different checkpoints")
	const otherBuildID = "build-v1-other"
	root := t.TempDir()
	writeLPXCheckpointTestBuild(t, root, "build-v1", lpx.PipelineHybrid, checkpointTestModel, checkpointTestRevision)
	writeLPXCheckpointTestBuild(t, root, otherBuildID, lpx.PipelineHybrid, "openai/gpt-oss-120b", "0000000000000000000000000000000000000000")
	baseRegistry, err := lpx.NewModelRegistry((&url.URL{Scheme: lpx.BuildSchemeFile, Path: root}).String(), nil)
	require.NoError(t, err)
	dgd := loadTestDGD(t, lpx.PipelineHybrid, "build-v1")
	second := dgd.Spec.Components[0].DeepCopy()
	second.ComponentName = "second"
	second.LPX.BuildID = otherBuildID
	dgd.Spec.Components = append(dgd.Spec.Components, *second)
	child := newLPXTestDeployment(t, dgd)
	missing := fmt.Errorf("checkpoint not found")
	registry := &fakeModelDownloadRegistry{
		ModelRegistry: &downloadOrderedLPXRegistry{ModelRegistry: baseRegistry, buildURL: url.URL{Scheme: "gs", Host: "bucket"}, downloaded: true},
		ready:         map[string]bool{"gs://bucket/build-v1": true, "gs://bucket/" + otherBuildID: true},
		err:           map[string]error{checkpointTestOtherKey: missing},
	}
	reconciler := newLPXCheckpointTestReconciler(t, registry, child, dgd)

	t.Log("Keep the failed checkpoint visible while the other completes")
	checkLPXReconcile(t, reconciler, child, missing, v1alpha1.LPXReadyReasonFailed)
	registry.err = nil
	registry.ready = map[string]bool{checkpointTestKey: true}
	result := checkLPXReconcile(t, reconciler, child, nil, v1alpha1.LPXReadyReasonPending)
	require.Equal(t, modelDownloadRequeueAfter, result.RequeueAfter)
	ready := meta.FindStatusCondition(child.Status.Conditions, v1alpha1.LPXReadyCondition)
	require.Contains(t, ready.Message, checkpointDownloadPendingMessage+": "+checkpointTestOtherKey)
	require.Contains(t, ready.Message, missing.Error())
	failure := meta.FindStatusCondition(child.Status.Conditions, checkpointDownloadFailedCondition)
	require.NotNil(t, failure)
	require.Contains(t, failure.Message, missing.Error())
	require.Equal(t, []string{checkpointTestKey}, child.Status.CheckpointDownload.Checkpoints)
	confirmedAt := child.Status.CheckpointDownload.LastCheckedAt
	require.NotNil(t, confirmedAt)

	t.Log("Check only the pending checkpoint on the next pass and keep the original confirmation time")
	registry.checkpointCalls = nil
	checkLPXReconcile(t, reconciler, child, nil, v1alpha1.LPXReadyReasonPending)
	require.Equal(t, []string{checkpointTestOtherKey}, registry.checkpointCalls)
	require.True(t, confirmedAt.Equal(child.Status.CheckpointDownload.LastCheckedAt))

	t.Log("Keep the checkpoint error visible while rechecking the build")
	child.Status.ModelDownload.LastCheckedAt = &metav1.Time{Time: time.Now().Add(-modelDownloadRefreshInterval)}
	require.NoError(t, reconciler.Status().Update(t.Context(), child))
	checkLPXReconcile(t, reconciler, child, nil, v1alpha1.LPXReadyReasonPending)
	ready = meta.FindStatusCondition(child.Status.Conditions, v1alpha1.LPXReadyCondition)
	require.Contains(t, ready.Message, modelDownloadPendingMessage)
	require.Contains(t, ready.Message, missing.Error())
}

// newLPXCheckpointTestDGD returns a deployment of a deployment.v1 build that
// names the test checkpoint. The hybrid build adds a CUDA partition.
func newLPXCheckpointTestDGD(
	t *testing.T,
	pipeline lpx.Pipeline,
) (*v1alpha1.LPXGraphDeployment, *v1beta1.DynamoGraphDeployment, lpx.ModelRegistry) {
	t.Helper()
	const buildID = "build-v1"
	root := t.TempDir()
	writeLPXCheckpointTestBuild(t, root, buildID, pipeline, checkpointTestModel, checkpointTestRevision)
	registry, err := lpx.NewModelRegistry((&url.URL{Scheme: lpx.BuildSchemeFile, Path: root}).String(), nil)
	require.NoError(t, err)

	dgd := loadTestDGD(t, pipeline, buildID)
	return newLPXTestDeployment(t, dgd), dgd, registry
}

func writeLPXCheckpointTestBuild(
	t *testing.T,
	root, buildID string,
	pipeline lpx.Pipeline,
	model, revision string,
) {
	t.Helper()
	writeTestGraphBuild(t, root, buildID, checkpointTestManifest(t, pipeline, model, revision, 1, 1))
}

func checkpointTestManifest(t *testing.T, pipeline lpx.Pipeline, model, revision string, endpoints, fanout uint32) []byte {
	t.Helper()
	partitions := []testfixture.Partition{
		{ID: 7, DeviceType: commoncapnpv1.DeviceType_lpu, Architecture: deploymentcapnpv1.LpuArchitecture_lp20, DevicesPerNode: 8},
		{ID: 8, DeviceType: commoncapnpv1.DeviceType_lpu, Architecture: deploymentcapnpv1.LpuArchitecture_lp20, DevicesPerNode: 8},
	}
	if pipeline == lpx.PipelineHybrid {
		partitions = append(partitions, testfixture.Partition{ID: 2, DeviceType: commoncapnpv1.DeviceType_cuda})
	}
	deployment := testfixture.NewDeployment(t, partitions, connectedXTUnits(2, 7, 8), endpoints, fanout)
	checkpoint, err := deployment.NewCheckpoint()
	require.NoError(t, err)
	checkpoint.SetProvider(deploymentcapnpv1.CheckpointProvider_huggingface)
	require.NoError(t, checkpoint.SetModel(model))
	require.NoError(t, checkpoint.SetRevision(revision))

	payload, err := deployment.Message().Marshal()
	require.NoError(t, err)
	return payload
}

func newLPXCheckpointTestReconciler(
	t *testing.T,
	registry lpx.ModelRegistry,
	deployment *v1alpha1.LPXGraphDeployment,
	dgd *v1beta1.DynamoGraphDeployment,
) *graphReconciler {
	t.Helper()
	reconciler := newLPXTestReconciler(t, registry, deployment, dgd)
	reconciler.config.Infrastructure.ModelExpressURL = checkpointTestModelExpressURL
	return reconciler
}

func renderedWeightsPaths(set grovev1alpha1.PodCliqueSet) []string {
	var paths []string
	for _, clique := range set.Spec.Template.Cliques {
		for _, container := range clique.Spec.PodSpec.Containers {
			for _, variable := range container.Env {
				if variable.Name == "CYBORG_WEIGHTS_PATH" {
					paths = append(paths, variable.Value)
				}
			}
		}
	}
	return paths
}
