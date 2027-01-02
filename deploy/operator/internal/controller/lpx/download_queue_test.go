// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package lpx

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"
	"unicode/utf8"

	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1alpha1"
	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo/lpx"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/api/meta"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/client-go/tools/events"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/client"
)

func startTestDownloadQueue(t *testing.T, q *downloadQueue) {
	t.Helper()
	ctx, cancel := context.WithCancel(t.Context())
	done := make(chan error, 1)
	go func() { done <- q.Start(ctx) }()
	t.Cleanup(func() {
		cancel()
		select {
		case err := <-done:
			require.NoError(t, err)
		case <-time.After(5 * time.Second):
			t.Fatal("download workers did not stop")
		}
	})
}

func processDownloads(t *testing.T, q *downloadQueue) {
	t.Helper()
	for q.queue.Len() > 0 {
		key, shutdown := q.queue.Get()
		require.False(t, shutdown)
		q.process(t.Context(), key)
		q.queue.Done(key)
	}
}

func exhaustDownload(t *testing.T, q *downloadQueue, key string) {
	t.Helper()
	job := q.jobs[key]
	require.NotNil(t, job)
	for range maxDownloadAttempts - job.failures {
		job.nextAttempt = time.Time{}
		q.process(t.Context(), key)
	}
	require.Equal(t, maxDownloadAttempts, job.failures)
}

type downloadRecorder struct {
	events.EventRecorder
	warnings []string
}

func (r *downloadRecorder) Eventf(regarding, _ runtime.Object, eventType, reason, _, note string, args ...any) {
	owner := regarding.(*v1beta1.DynamoGraphDeployment)
	r.warnings = append(r.warnings, fmt.Sprintf("%s/%s/%s %s %s %s", owner.Namespace, owner.Name, owner.UID, eventType, reason, fmt.Sprintf(note, args...)))
}

func TestSharedDownload(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		recorder := &downloadRecorder{}
		q := newDownloadQueue(recorder)
		startTestDownloadQueue(t, q)
		first, second := newModelDownloadDGD(), newModelDownloadDGD()
		first.Namespace, first.Name, first.UID = "a", "graph", "first"
		second.Namespace, second.Name, second.UID = "b", "graph", "second"
		var calls atomic.Int32
		run := func(context.Context) (bool, error) { calls.Add(1); return false, errors.New("offline") }
		q.ensure(first, "build", run)
		q.ensure(second, "build", run)
		synctest.Wait()
		require.ElementsMatch(t, []string{
			"a/graph/first Warning ModelDownloadFailed Download \"build\" failed on attempt 1/3: offline",
			"b/graph/second Warning ModelDownloadFailed Download \"build\" failed on attempt 1/3: offline",
		}, recorder.warnings)
		q.releaseExcept(client.ObjectKeyFromObject(first), nil)
		time.Sleep(150 * time.Second)
		synctest.Wait()
		require.EqualValues(t, 3, calls.Load())
		require.Len(t, recorder.warnings, 4)
		require.Contains(t, recorder.warnings[2], "b/graph/second Warning ModelDownloadFailed")
		require.Contains(t, recorder.warnings[3], "b/graph/second Warning ModelDownloadExhausted")
		first.UID = "new"
		for range 2 {
			_, exhausted := q.ensure(first, "build", run)
			require.True(t, exhausted)
		}
		require.Len(t, recorder.warnings, 5)
		require.Contains(t, recorder.warnings[4], "a/graph/new Warning ModelDownloadExhausted")
		require.Contains(t, recorder.warnings[4], "offline")
		q.releaseExcept(client.ObjectKeyFromObject(first), nil)
		q.releaseExcept(client.ObjectKeyFromObject(second), nil)
		q.ensure(first, "build", func(ctx context.Context) (bool, error) {
			calls.Add(1)
			<-ctx.Done()
			return false, errors.New("late failure")
		})
		synctest.Wait()
		require.EqualValues(t, 4, calls.Load())
		time.Sleep(29 * time.Second)
		replacement := first.DeepCopy()
		replacement.UID = "recreated"
		q.ensure(replacement, "build", run)
		synctest.Wait()
		require.EqualValues(t, 5, calls.Load())
		t.Log("The old result must not shorten the replacement owner’s delay")
		time.Sleep(time.Second)
		synctest.Wait()
		require.EqualValues(t, 5, calls.Load())
		time.Sleep(29 * time.Second)
		synctest.Wait()
		require.EqualValues(t, 6, calls.Load())
		require.Len(t, recorder.warnings, 7)
		require.Contains(t, recorder.warnings[5], "recreated Warning ModelDownloadFailed")
		require.Contains(t, recorder.warnings[5], "attempt 1/3: offline")
		require.Contains(t, recorder.warnings[6], "attempt 2/3: offline")
		q.releaseExcept(client.ObjectKeyFromObject(replacement), nil)
		q.ensure(first, "build", run)
		synctest.Wait()
		time.Sleep(29 * time.Second)
		q.ensure(replacement, "build", run)
		synctest.Wait()
		time.Sleep(time.Second)
		synctest.Wait()
		require.EqualValues(t, 8, calls.Load())
		time.Sleep(29 * time.Second)
		synctest.Wait()
		require.EqualValues(t, 9, calls.Load())
	})
}

func TestSharedDownloadRefresh(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		q := newDownloadQueue(events.NewFakeRecorder(10))
		startTestDownloadQueue(t, q)
		first, second := newModelDownloadDGD(), newModelDownloadDGD()
		first.Name, second.Name = "first", "second"
		var calls atomic.Int32
		run := func(context.Context) (bool, error) {
			if calls.Add(1) == 2 {
				return true, nil
			}
			return false, context.DeadlineExceeded
		}
		q.ensure(first, "build", run)
		time.Sleep(29 * time.Second)
		synctest.Wait()
		require.EqualValues(t, 1, calls.Load())
		time.Sleep(time.Second)
		synctest.Wait()
		completed := time.Now()
		time.Sleep(23 * time.Hour)
		checked, _ := q.ensure(second, "build", run)
		require.Equal(t, completed, checked)
		q.releaseExcept(client.ObjectKeyFromObject(first), nil)
		time.Sleep(time.Hour)
		synctest.Wait()
		require.EqualValues(t, 3, calls.Load())
		time.Sleep(149 * time.Second)
		synctest.Wait()
		require.EqualValues(t, 4, calls.Load())
		time.Sleep(time.Second)
		synctest.Wait()
		_, exhausted := q.ensure(second, "build", run)
		require.True(t, exhausted)
		require.EqualValues(t, 5, calls.Load())
	})
}

func TestEndpointChangeRequiresConfirmation(t *testing.T) {
	buildID := modelDownloadTestBuildID + strings.Repeat("a", 1000)
	child, dgd, _ := newLPXTestDGD(t, lpx.PipelineSingle)
	dgd.Spec.Components[0].LPX.BuildID = buildID
	registry := newModelDownloadRegistry(t)
	registry.err = map[string]error{buildID: fmt.Errorf("model express download failed for %q: unavailable%s", buildID, strings.Repeat("界", 1000))}
	r := newLPXTestReconciler(t, registry, child, dgd)
	child.Status.ModelDownload = &v1alpha1.ModelDownloadStatus{Builds: []string{buildID}, LastCheckedAt: new(metav1.Now())}
	child.Status.ObservedGeneration = child.Generation
	require.NoError(t, r.Status().Update(t.Context(), child))
	r.config.Infrastructure.ModelExpressURL = checkpointTestModelExpressURL
	recorder := r.recorder.(*events.FakeRecorder)

	ctx := t.Context()
	key := client.ObjectKeyFromObject(child)
	result, err := r.Reconcile(ctx, ctrl.Request{NamespacedName: key})
	require.NoError(t, err)
	require.Equal(t, modelDownloadRequeueAfter, result.RequeueAfter)
	processDownloads(t, r.downloads)
	exhaustDownload(t, r.downloads, buildID)
	for _, reason := range []string{"ModelDownloadFailed", "ModelDownloadFailed", "ModelDownloadExhausted"} {
		require.NotEmpty(t, recorder.Events)
		event := <-recorder.Events
		prefix := "Warning " + reason + " "
		require.True(t, strings.HasPrefix(event, prefix))
		note := strings.TrimSpace(strings.TrimPrefix(event, prefix))
		require.Contains(t, note, "unavailable")
		require.LessOrEqual(t, len(note), 1024)
		require.True(t, utf8.ValidString(note))
		if reason == "ModelDownloadExhausted" {
			require.True(t, strings.HasSuffix(note, "... Restore access and restart the operator or remove all references before retrying."))
		} else {
			require.True(t, strings.HasSuffix(note, "..."))
		}
	}
	for _, attempt := range []int{1, maxDownloadAttempts} {
		var previous string
		for _, suffix := range []string{"1", "2"} {
			id := modelDownloadTestBuildID + "?key=" + strings.Repeat("\u00a0", 300) + suffix
			r.downloads.warn(dgd, id, &download{failures: attempt, err: errors.New("unavailable")})
			warning := <-recorder.Events
			require.Contains(t, warning, "unavailable")
			require.NotEqual(t, previous, warning)
			require.True(t, utf8.ValidString(warning))
			require.LessOrEqual(t, len(warning), 1024)
			previous = warning
		}
	}
	require.NoError(t, r.Get(ctx, key, child))
	require.Equal(t, v1alpha1.LPXReadyReasonPending, meta.FindStatusCondition(child.Status.Conditions, v1alpha1.LPXReadyCondition).Reason)
	require.Empty(t, child.Status.ModelDownload.Builds)
}

func TestDownloadCapacityAndRelease(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		recorder := events.NewFakeRecorder(10)
		q := newDownloadQueue(recorder)
		var stopped atomic.Int32
		t.Cleanup(func() {
			require.Empty(t, recorder.Events)
			require.EqualValues(t, 5, stopped.Load())
		})
		startTestDownloadQueue(t, q)
		owner := newModelDownloadDGD()
		started := make(chan string, 5)
		for _, key := range []string{"one", "two", "three", "four", "five"} {
			completed, exhausted := q.ensure(owner, key, func(ctx context.Context) (bool, error) {
				started <- key
				<-ctx.Done()
				stopped.Add(1)
				return false, ctx.Err()
			})
			require.False(t, exhausted)
			require.True(t, completed.IsZero())
		}
		synctest.Wait()
		require.Len(t, started, 4)
		keep := map[string]bool{"one": true, "two": true, "three": true, "four": true, "five": true}
		delete(keep, <-started)
		q.releaseExcept(client.ObjectKeyFromObject(owner), func(key string, _ downloadOwner) bool { return keep[key] })
		synctest.Wait()
		require.Len(t, started, 4)
	})
}
