// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package lpx

import (
	"context"
	"errors"
	"testing"
	"testing/synctest"
	"time"

	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1alpha1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo/lpx"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/api/meta"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/client-go/tools/events"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/client"
)

func startTestDownloadQueue(t *testing.T, q *downloadQueue) {
	t.Helper()
	ctx, cancel := context.WithCancel(t.Context())
	done := make(chan error, 1)
	go func() { done <- q.Start(ctx) }()
	t.Cleanup(func() { cancel(); require.NoError(t, <-done) })
}

func TestSharedDownload(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		recorder := events.NewFakeRecorder(10)
		q := newDownloadQueue(recorder)
		startTestDownloadQueue(t, q)
		first, second := newModelDownloadDGD(modelDownloadTestBuildID), newModelDownloadDGD(modelDownloadTestBuildID)
		first.Name, second.Name = "first", "second"
		calls := 0
		run := func(context.Context) (bool, error) { calls++; return false, errors.New("unavailable") }
		ready, err := q.ensure(first, modelDownloadTestBuildID, run)
		require.NoError(t, err)
		require.False(t, ready)
		_, err = q.ensure(second, modelDownloadTestBuildID, run)
		require.NoError(t, err)
		synctest.Wait()
		require.Contains(t, <-recorder.Events, "Warning ModelDownloadFailed")
		require.Contains(t, <-recorder.Events, "unavailable")
		q.releaseExcept(client.ObjectKeyFromObject(first), nil)
		time.Sleep(time.Minute)
		synctest.Wait()
		require.Equal(t, 3, calls)
		require.Len(t, recorder.Events, 2)
		q.releaseExcept(client.ObjectKeyFromObject(second), nil)
		_, err = q.ensure(first, modelDownloadTestBuildID, run)
		require.ErrorIs(t, err, errDownloadExhausted)
		synctest.Wait()
		require.Equal(t, 3, calls)
	})
}

func TestEndpointChangeRequiresConfirmation(t *testing.T) {
	child, dgd, _ := newLPXTestDGD(t, lpx.PipelineSingle)
	dgd.Spec.Components[0].LPX.BuildID = modelDownloadTestBuildID
	registry := newModelDownloadRegistry(t, nil, map[string]error{modelDownloadTestBuildID: errors.New("unavailable")})
	r := newLPXTestReconciler(t, registry, child, dgd)
	child.Status.ModelDownload = &v1alpha1.ModelDownloadStatus{Builds: []string{modelDownloadTestBuildID}, LastCheckedAt: new(metav1.Now())}
	child.Status.ObservedGeneration = child.Generation
	require.NoError(t, r.Status().Update(t.Context(), child))
	r.config.Infrastructure.ModelExpressURL = checkpointTestModelExpressURL
	revision, err := dynamo.ConfiguredLPXInputRevision(dgd, "", r.config)
	require.NoError(t, err)
	require.NotEqual(t, child.Spec.InputRevision, revision)
	child.Spec.InputRevision = revision
	child.Generation++
	require.NoError(t, r.Update(t.Context(), child))

	recorder := events.NewFakeRecorder(10)
	r.downloads = newDownloadQueue(recorder)
	startTestDownloadQueue(t, r.downloads)
	ctx := t.Context()
	key := client.ObjectKeyFromObject(child)
	result, err := r.Reconcile(ctx, ctrl.Request{NamespacedName: key})
	require.NoError(t, err)
	require.Equal(t, modelDownloadRequeueAfter, result.RequeueAfter)
	select {
	case event := <-recorder.Events:
		require.Contains(t, event, "Warning ModelDownloadFailed")
		require.Contains(t, event, "unavailable")
	case <-time.After(5 * time.Second):
		t.Fatal("missing download warning")
	}
	require.NoError(t, r.Get(ctx, key, child))
	require.Equal(t, v1alpha1.LPXReadyReasonPending, meta.FindStatusCondition(child.Status.Conditions, v1alpha1.LPXReadyCondition).Reason)
	require.Empty(t, child.Status.ModelDownload.Builds)
}

func TestDownloadCapacityAndRelease(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		q := newDownloadQueue(events.NewFakeRecorder(1))
		startTestDownloadQueue(t, q)
		owner := newModelDownloadDGD()
		started := make(chan string, 5)
		for _, key := range []string{"one", "two", "three", "four", "five"} {
			ready, err := q.ensure(owner, key, func(ctx context.Context) (bool, error) {
				started <- key
				<-ctx.Done()
				return false, ctx.Err()
			})
			require.NoError(t, err)
			require.False(t, ready)
		}
		synctest.Wait()
		require.Len(t, started, 4)
		keep := map[string]bool{"one": true, "two": true, "three": true, "four": true, "five": true}
		delete(keep, <-started)
		q.releaseExcept(client.ObjectKeyFromObject(owner), keep)
		synctest.Wait()
		require.Len(t, started, 4)
		q.releaseExcept(client.ObjectKeyFromObject(owner), nil)
	})
}
