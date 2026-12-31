// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package lpx

import (
	"context"
	"errors"
	"sync"
	"time"

	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1alpha1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo/lpx"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/util/workqueue"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/event"
)

var errModelExpressPending = errors.New("waiting for ModelExpress")

type modelExpressQueue struct {
	work      workqueue.TypedRateLimitingInterface[client.ObjectKey]
	completed chan event.GenericEvent
	mu        sync.Mutex
	graphs    map[client.ObjectKey]*modelExpressPass
}

// Keep results only until the graph consumes them together. A new child or
// different inputs invalidate the whole pass, including any running RPC.
type modelExpressPass struct {
	uid              types.UID
	generation       int64
	revision, builds string
	results          map[string]*modelExpressResult
	run              func(context.Context)
	cancel           context.CancelFunc
	retry            bool
	failure          string
}

type modelExpressResult struct {
	started             metav1.Time
	downloaded, pending []string
	workloads           []*lpx.Workload
	err                 error
}

func newModelExpressQueue() *modelExpressQueue {
	return &modelExpressQueue{
		work: workqueue.NewTypedRateLimitingQueueWithConfig(workqueue.DefaultTypedControllerRateLimiter[client.ObjectKey](),
			workqueue.TypedRateLimitingQueueConfig[client.ObjectKey]{Name: "lpx-modelexpress"}),
		completed: make(chan event.GenericEvent),
		graphs:    make(map[client.ObjectKey]*modelExpressPass),
	}
}

func (q *modelExpressQueue) begin(deployment *v1alpha1.LPXGraphDeployment, builds string) {
	key := client.ObjectKeyFromObject(deployment)
	q.mu.Lock()
	defer q.mu.Unlock()
	if current := q.graphs[key]; current != nil {
		if current.uid == deployment.UID && current.generation == deployment.Generation &&
			current.revision == deployment.Spec.InputRevision && current.builds == builds {
			return
		}
		q.forget(key)
	}
	q.graphs[key] = &modelExpressPass{
		uid: deployment.UID, generation: deployment.Generation,
		revision: deployment.Spec.InputRevision, builds: builds, results: make(map[string]*modelExpressResult),
	}
}

// Caller holds mu.
func (q *modelExpressQueue) forget(key client.ObjectKey) {
	if current := q.graphs[key]; current != nil && current.cancel != nil {
		current.cancel()
	}
	delete(q.graphs, key)
	q.work.Forget(key)
}

func (q *modelExpressQueue) finish(key client.ObjectKey, retry bool, failure string) {
	q.mu.Lock()
	defer q.mu.Unlock()
	if current := q.graphs[key]; current != nil && retry && len(current.results) > 0 && current.run == nil {
		// A health-only pass resets the graph controller's limiter. Retain the
		// ModelExpress backoff across wakeups until the whole pass succeeds.
		clear(current.results)
		current.retry = true
		current.failure = failure
		return
	}
	q.forget(key)
}

// A retry must not make a rejected manifest or publication look healthy.
func (q *modelExpressQueue) failure(key client.ObjectKey) string {
	q.mu.Lock()
	defer q.mu.Unlock()
	return q.graphs[key].failure
}

// Run at most one batch per graph. An expired confirmation can make another
// batch necessary while a manifest read is still queued.
func (q *modelExpressQueue) lookup(key client.ObjectKey, id string, run func(context.Context, *modelExpressResult)) *modelExpressResult {
	q.mu.Lock()
	defer q.mu.Unlock()
	pass := q.graphs[key]
	if result := pass.results[id]; result != nil && time.Since(result.started.Time) < modelDownloadRefreshInterval {
		return result
	}
	if pass.run != nil {
		return nil
	}
	pass.run = func(ctx context.Context) {
		result := &modelExpressResult{started: metav1.Now()}
		run(ctx, result)
		q.mu.Lock()
		defer q.mu.Unlock()
		pass.results[id] = result
		pass.run = nil
	}
	if pass.retry {
		pass.retry = false
		q.work.AddRateLimited(key)
	} else {
		q.work.Add(key)
	}
	return nil
}

func (q *modelExpressQueue) Start(ctx context.Context) error {
	var workers sync.WaitGroup
	for range 2 {
		workers.Go(func() {
			for {
				key, stopped := q.work.Get()
				if stopped {
					return
				}
				q.process(ctx, key)
				q.work.Done(key)
			}
		})
	}
	<-ctx.Done()
	q.work.ShutDown()
	workers.Wait()
	return nil
}

func (q *modelExpressQueue) process(ctx context.Context, key client.ObjectKey) {
	q.mu.Lock()
	pass := q.graphs[key]
	if pass == nil || pass.run == nil {
		q.mu.Unlock()
		return
	}
	run := pass.run
	runCtx, cancel := context.WithCancel(ctx)
	pass.cancel = cancel
	q.mu.Unlock()
	defer cancel()

	run(runCtx)
	if runCtx.Err() != nil {
		return
	}
	obj := &v1alpha1.LPXGraphDeployment{Namespace: key.Namespace, Name: key.Name}
	select {
	case q.completed <- event.GenericEvent{Object: obj}:
	case <-ctx.Done():
	}
}
