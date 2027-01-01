// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package lpx

import (
	"context"
	"fmt"
	"io"
	"net/url"
	"testing"
	"testing/synctest"
	"time"

	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1alpha1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo/lpx"
	lpxv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo/lpx/scheduler/v1alpha1"
	grovev1alpha1 "github.com/ai-dynamo/grove/operator/api/core/v1alpha1"
	modelpb "github.com/ai-dynamo/modelexpress/modelexpress_client/go/gen/modelexpress/model"
	"github.com/stretchr/testify/require"
	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
	"k8s.io/apimachinery/pkg/api/meta"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/client-go/tools/events"
	"k8s.io/client-go/util/workqueue"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/client/interceptor"
)

func startModelPreparations(t *testing.T, tasks *modelPreparations) {
	t.Helper()
	ctx, cancel := context.WithCancel(t.Context())
	stopped := make(chan error, 1)
	go func() { stopped <- tasks.Start(ctx) }()
	t.Cleanup(func() {
		cancel()
		select {
		case err := <-stopped:
			require.NoError(t, err)
		case <-time.After(5 * time.Second):
			t.Fatal("ModelExpress tasks did not stop")
		}
	})
}

func waitForModelExpressResult(t *testing.T, tasks *modelPreparations, child *v1alpha1.LPXGraphDeployment) {
	t.Helper()
	select {
	case e := <-tasks.completed:
		require.Equal(t, client.ObjectKeyFromObject(child), client.ObjectKeyFromObject(e.Object))
	case <-time.After(5 * time.Second):
		t.Fatal("ModelExpress did not wake the graph")
	}
}

type blockedCheckpoint struct {
	lpx.ModelRegistry
	started chan context.Context
	release chan struct{}
}

func (r *blockedCheckpoint) EnsureCheckpointDownloaded(ctx context.Context, checkpoint *lpx.Checkpoint) (bool, error) {
	r.started <- ctx
	select {
	case <-r.release:
		return r.ModelRegistry.EnsureCheckpointDownloaded(ctx, checkpoint)
	case <-ctx.Done():
		return false, ctx.Err()
	}
}

type stalledModelExpress struct {
	modelpb.ModelServiceClient
	downloads, reads     chan string
	endDownload, endRead chan struct{}
}

type stalledStream[T any] struct {
	grpc.ServerStreamingClient[T]
	ctx context.Context
	end <-chan struct{}
}

func (s *stalledStream[T]) Recv() (*T, error) {
	select {
	case <-s.ctx.Done():
		return nil, s.ctx.Err()
	case <-s.end:
		return nil, io.EOF
	}
}

func (s *stalledModelExpress) EnsureModelDownloaded(ctx context.Context, req *modelpb.ModelDownloadRequest, _ ...grpc.CallOption) (grpc.ServerStreamingClient[modelpb.ModelStatusUpdate], error) {
	s.downloads <- req.ModelName
	return &stalledStream[modelpb.ModelStatusUpdate]{ctx: ctx, end: s.endDownload}, nil
}

func (s *stalledModelExpress) StreamModelFiles(ctx context.Context, req *modelpb.ModelFilesRequest, _ ...grpc.CallOption) (grpc.ServerStreamingClient[modelpb.FileChunk], error) {
	s.reads <- req.ModelName
	return &stalledStream[modelpb.FileChunk]{ctx: ctx, end: s.endRead}, nil
}

func TestModelExpressPreparationLimits(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		mx := &stalledModelExpress{
			downloads: make(chan string, 10), reads: make(chan string, 3),
			endDownload: make(chan struct{}, 1), endRead: make(chan struct{}, 1),
		}
		registry, err := lpx.NewModelRegistry("", mx)
		require.NoError(t, err)
		tasks := newModelPreparations()
		startModelPreparations(t, tasks)
		startGraph := func(name string, cached bool) (*graphReconciler, *v1alpha1.LPXGraphDeployment) {
			build := "gs://bucket/" + name
			dgd := loadTestDGD(t, lpx.PipelineSingle, build)
			dgd.Name = name
			child := newLPXTestDeployment(t, dgd)
			if cached {
				child.Status.ModelDownload = &v1alpha1.ModelDownloadStatus{Builds: []string{build}, LastCheckedAt: &metav1.Time{Time: time.Now()}}
			}
			r := newLPXTestReconciler(t, registry, child, dgd)
			r.modelExpress = tasks
			checkLPXReconcile(t, r, child, nil, v1alpha1.LPXReadyReasonPending)
			return r, child
		}

		t.Log("Fill eight download slots and queue another graph and a checkpoint")
		for i := range 8 {
			startGraph(fmt.Sprintf("model-%d", i), false)
		}
		synctest.Wait()
		require.Len(t, mx.downloads, 8)
		for range 8 {
			<-mx.downloads
		}
		waiting, child := startGraph("waiting", false)
		synctest.Wait()
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		go func() {
			_, _ = registry.EnsureCheckpointDownloaded(ctx, &lpx.Checkpoint{Model: checkpointTestModel, Revision: checkpointTestRevision})
		}()

		t.Log("Two confirmed graphs can read manifests while the third waits")
		for i := range 3 {
			startGraph(fmt.Sprintf("cached-%d", i), true)
		}
		synctest.Wait()
		require.Empty(t, mx.downloads)
		require.Len(t, mx.reads, 2)

		t.Log("Cancel the waiting graph and admit the checkpoint and third manifest")
		require.NoError(t, waiting.Delete(t.Context(), child))
		_, err = waiting.Reconcile(t.Context(), ctrl.Request{NamespacedName: client.ObjectKeyFromObject(child)})
		require.NoError(t, err)
		synctest.Wait()
		mx.endDownload <- struct{}{}
		mx.endRead <- struct{}{}
		synctest.Wait()
		require.Len(t, mx.downloads, 1)
		require.Equal(t, checkpointTestModel, <-mx.downloads)
		require.Len(t, mx.reads, 3)
	})
}

func TestModelExpressPreparationTracksLiveHealth(t *testing.T) {
	t.Log("Publish a remote hybrid build with a confirmed checkpoint")
	ctx := t.Context()
	child, dgd, base := newLPXCheckpointTestDGD(t, lpx.PipelineHybrid)
	build := &downloadOrderedLPXRegistry{ModelRegistry: base, buildURL: url.URL{Scheme: "gs", Host: "bucket", Path: "/build"}, downloaded: true}
	registry := &fakeModelDownloadRegistry{ModelRegistry: build, ready: map[string]bool{build.buildURL.String(): true, checkpointTestKey: true}}
	r, selected := newPreparedLPXTestReconciler(t, registry, ctx, child, dgd)
	r.config.Infrastructure.ModelExpressURL = checkpointTestModelExpressURL
	objects := publishBoundLPX(t, r, child, dgd, selected)
	checkLPXReconcile(t, r, child, nil, v1alpha1.LPXReadyReasonReady)
	clique := getResource[*grovev1alpha1.PodClique](t, objects, lpxTestAgentCliqueName(selected.workload, 0, 0))
	require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(clique), clique))
	blocked := &blockedCheckpoint{ModelRegistry: registry, started: make(chan context.Context, 1), release: make(chan struct{})}
	r.modelRegistry = blocked
	r.modelExpress = newModelPreparations()
	registry.calls, registry.checkpointCalls, registry.acquireBuildCalls = nil, nil, 0

	t.Log("Expire both confirmations")
	old := metav1.NewTime(time.Now().Add(-25 * time.Hour))
	child.Status.ModelDownload.LastCheckedAt, child.Status.CheckpointDownload.LastCheckedAt = &old, &old
	require.NoError(t, r.Status().Update(ctx, child))

	t.Log("Start the graph refresh and wait for its checkpoint")
	startModelPreparations(t, r.modelExpress)
	checkLPXReconcile(t, r, child, nil, v1alpha1.LPXReadyReasonReady)
	select {
	case stream := <-blocked.started:
		_, hasDeadline := stream.Deadline()
		require.False(t, hasDeadline)
	case <-r.modelExpress.completed:
		t.Fatal("the worker returned before checkpoint confirmation")
	case <-time.After(5 * time.Second):
		t.Fatal("checkpoint refresh did not start")
	}

	t.Log("Observe Agent loss and recovery while the download is blocked")
	clique.Status.ReadyReplicas = 0
	require.NoError(t, r.Update(ctx, clique))
	checkLPXReconcile(t, r, child, nil, v1alpha1.LPXReadyReasonPending)

	clique.Status.ReadyReplicas = clique.Spec.Replicas
	require.NoError(t, r.Update(ctx, clique))
	checkLPXReconcile(t, r, child, nil, v1alpha1.LPXReadyReasonReady)

	t.Log("Report pipeline degradation and recovery during the same refresh")
	request := getTestPipelineRequest(t, ctx, r, child.Namespace, selected.requests[0].Name)
	request.Status.Phase = lpxv1alpha1.RequestPhaseDegraded
	require.NoError(t, r.Update(ctx, request))
	checkLPXReconcile(t, r, child, nil, v1alpha1.LPXReadyReasonPending)
	require.True(t, meta.IsStatusConditionFalse(child.Status.Components["lpx"].Conditions, v1alpha1.LPXReadyCondition))
	request.Status.Phase = lpxv1alpha1.RequestPhaseUnsupported
	require.NoError(t, r.Update(ctx, request))
	checkLPXReconcile(t, r, child, nil, v1alpha1.LPXReadyReasonFailed)
	request.Status.Phase = lpxv1alpha1.RequestPhaseBound
	require.NoError(t, r.Update(ctx, request))
	checkLPXReconcile(t, r, child, nil, v1alpha1.LPXReadyReasonReady)

	t.Log("Use one result for the build, manifest and checkpoint")
	close(blocked.release)
	waitForModelExpressResult(t, r.modelExpress, child)
	result := checkLPXReconcile(t, r, child, nil, v1alpha1.LPXReadyReasonReady)
	require.Greater(t, result.RequeueAfter, 23*time.Hour)
	require.Equal(t, []string{build.buildURL.String()}, registry.calls)
	require.Equal(t, 1, registry.acquireBuildCalls)
	require.Equal(t, []string{checkpointTestKey}, registry.checkpointCalls)

	t.Log("Keep a missing manifest visible during the next read")
	missing := status.Error(codes.NotFound, "missing manifest")
	r.modelRegistry = &snapshotFailureRegistry{ModelRegistry: registry, err: missing}
	checkLPXReconcile(t, r, child, nil, v1alpha1.LPXReadyReasonReady)
	waitForModelExpressResult(t, r.modelExpress, child)
	checkLPXReconcile(t, r, child, missing, v1alpha1.LPXReadyReasonFailed)

	t.Log("Keep the controller's backoff while the retry is in flight")
	req := ctrl.Request{NamespacedName: client.ObjectKeyFromObject(child)}
	backoff := preparationBackoff{workqueue.NewTypedItemExponentialFailureRateLimiter[ctrl.Request](time.Second, time.Minute), r.modelExpress}
	first := backoff.When(req)

	offline := status.Error(codes.Unavailable, "offline")
	r.modelRegistry = &snapshotFailureRegistry{ModelRegistry: registry, err: offline}
	checkLPXReconcile(t, r, child, nil, v1alpha1.LPXReadyReasonFailed)
	backoff.Forget(req)
	waitForModelExpressResult(t, r.modelExpress, child)
	request.Status.Phase = lpxv1alpha1.RequestPhaseUnsupported
	require.NoError(t, r.Update(ctx, request))
	checkLPXReconcile(t, r, child, offline, v1alpha1.LPXReadyReasonFailed)
	require.NotContains(t, meta.FindStatusCondition(child.Status.Conditions, v1alpha1.LPXReadyCondition).Message, "offline")
	require.Greater(t, backoff.When(req), first)
	require.True(t, meta.IsStatusConditionTrue(child.Status.Conditions, refreshFailedCondition))
	request.Status.Phase = lpxv1alpha1.RequestPhaseBound
	require.NoError(t, r.Update(ctx, request))
	r.modelRegistry = registry
	checkLPXReconcile(t, r, child, nil, v1alpha1.LPXReadyReasonReady)
	waitForModelExpressResult(t, r.modelExpress, child)
	checkLPXReconcile(t, r, child, nil, v1alpha1.LPXReadyReasonReady)
	require.True(t, meta.IsStatusConditionFalse(child.Status.Conditions, refreshFailedCondition))
	backoff.Forget(req)
	require.Zero(t, backoff.NumRequeues(req))
}

func TestModelExpressPreparationShutdown(t *testing.T) {
	t.Log("Stop the manager while a checkpoint stream is still open")
	child, dgd, base := newLPXCheckpointTestDGD(t, lpx.PipelineHybrid)
	blocked := &blockedCheckpoint{ModelRegistry: base, started: make(chan context.Context, 1)}
	r := newLPXCheckpointTestReconciler(t, blocked, child, dgd)
	r.modelExpress = newModelPreparations()
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	stopped := make(chan error, 1)
	go func() { stopped <- r.modelExpress.Start(ctx) }()
	checkLPXReconcile(t, r, child, nil, v1alpha1.LPXReadyReasonPending)
	select {
	case stream := <-blocked.started:
		cancel()
		select {
		case err := <-stopped:
			require.NoError(t, err)
			require.ErrorIs(t, stream.Err(), context.Canceled)
		case <-time.After(5 * time.Second):
			t.Fatal("shutdown blocked on the checkpoint stream")
		}
	case <-time.After(5 * time.Second):
		t.Fatal("checkpoint download did not start")
	}
}

func TestModelExpressPreparationDiscardsSupersededResults(t *testing.T) {
	t.Log("Finish a failed download before the next graph observation")
	child, dgd, base := newLPXTestDGD(t, lpx.PipelineSingle)
	build := &downloadOrderedLPXRegistry{ModelRegistry: base, buildURL: url.URL{Scheme: "gs", Host: "old", Path: "/build"}, downloaded: true}
	missing := status.Error(codes.NotFound, "old build missing")
	registry := &fakeModelDownloadRegistry{ModelRegistry: build, err: map[string]error{build.buildURL.String(): missing}}
	r := newLPXTestReconciler(t, registry, child, dgd)
	r.modelExpress = newModelPreparations()
	startModelPreparations(t, r.modelExpress)
	checkLPXReconcile(t, r, child, nil, v1alpha1.LPXReadyReasonPending)
	waitForModelExpressResult(t, r.modelExpress, child)
	t.Log("Retry a failed status write before reporting the download to the owner")
	conflict := status.Error(codes.Aborted, "status changed")
	baseClient := r.Client
	r.Client = interceptor.NewClient(baseClient.(client.WithWatch), interceptor.Funcs{
		SubResourceUpdate: func(context.Context, client.Client, string, client.Object, ...client.SubResourceUpdateOption) error {
			return conflict
		},
	})
	_, err := r.Reconcile(t.Context(), ctrl.Request{NamespacedName: client.ObjectKeyFromObject(child)})
	require.ErrorIs(t, err, conflict)
	warnings := r.recorder.(*events.FakeRecorder).Events
	require.Empty(t, warnings)
	r.Client = baseClient
	checkLPXReconcile(t, r, child, missing, v1alpha1.LPXReadyReasonFailed)
	require.Len(t, registry.calls, 1)
	require.Len(t, warnings, 1)

	t.Log("Show the last error while retrying and leave the success unconsumed")
	backoff := preparationBackoff{workqueue.DefaultTypedControllerRateLimiter[ctrl.Request](), r.modelExpress}
	req := ctrl.Request{NamespacedName: client.ObjectKeyFromObject(child)}
	backoff.When(req)
	registry.ready = map[string]bool{build.buildURL.String(): true}
	registry.err = nil
	checkLPXReconcile(t, r, child, nil, v1alpha1.LPXReadyReasonPending)
	require.Contains(t, meta.FindStatusCondition(child.Status.Conditions, v1alpha1.LPXReadyCondition).Message, "old build missing")
	waitForModelExpressResult(t, r.modelExpress, child)

	t.Log("Select a new registry before consuming the old success")
	build.buildURL.Host = "new"
	checkLPXReconcile(t, r, child, nil, v1alpha1.LPXReadyReasonPending)
	require.NotContains(t, meta.FindStatusCondition(child.Status.Conditions, v1alpha1.LPXReadyCondition).Message, "old build missing")
	backoff.Forget(req)
	require.Zero(t, backoff.NumRequeues(req))
	waitForModelExpressResult(t, r.modelExpress, child)
	checkLPXReconcile(t, r, child, nil, v1alpha1.LPXReadyReasonPending)
	require.Equal(t, "gs://new/build", registry.calls[len(registry.calls)-1])
	require.Empty(t, child.Status.ModelDownload.Builds)
	require.Equal(t, 1, registry.acquireBuildCalls, "only the old manifest was read")
}
