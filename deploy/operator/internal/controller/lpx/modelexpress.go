// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package lpx

import (
	"context"
	"errors"
	"net/url"
	"slices"
	"sync"

	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1alpha1"
	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo/lpx"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/util/workqueue"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/event"
)

const modelExpressWorkers = 8

var errModelExpressPending = errors.New("waiting for ModelExpress")

type modelExpressQueue struct {
	work      workqueue.TypedRateLimitingInterface[client.ObjectKey]
	completed chan event.GenericEvent
	mu        sync.Mutex
	graphs    map[client.ObjectKey]*modelExpressTask
}

type modelExpressTask struct {
	uid              types.UID
	generation       int64
	revision, builds string
	adopt            bool
	run              func(context.Context) *modelPreparation
	cancel           context.CancelFunc
	result           *modelPreparation
	failure          string
}

type modelPreparation struct {
	models, checkpoints            downloadResult
	workloads                      []*lpx.Workload
	manifestErr                    error
	hybridDigest, checkpointDigest string
}

// Prepare all inputs in one worker. Only the graph reconciler renders or publishes.
func (r *graphReconciler) prepareModels(ctx context.Context, deployment *v1alpha1.LPXGraphDeployment, dgd *v1beta1.DynamoGraphDeployment, builds []url.URL, adopt bool) *modelPreparation {
	result := &modelPreparation{models: r.downloadModels(ctx, deployment, builds)}
	if !result.models.complete() {
		return result
	}

	result.workloads, result.manifestErr = r.resolveWorkloads(ctx, deployment, dgd)
	if result.manifestErr != nil {
		return result
	}
	checkpoints := workloadCheckpoints(result.workloads)
	result.hybridDigest = downloadDigest(checkpoints, (*lpx.Checkpoint).Key)
	result.checkpointDigest = emptyCheckpointDigest
	if adopt {
		result.checkpointDigest = result.hybridDigest
		result.checkpoints = r.downloadCheckpoints(ctx, deployment, checkpoints)
	}
	return result
}

func newModelExpressQueue() *modelExpressQueue {
	return &modelExpressQueue{
		work: workqueue.NewTypedRateLimitingQueueWithConfig(workqueue.DefaultTypedControllerRateLimiter[client.ObjectKey](),
			workqueue.TypedRateLimitingQueueConfig[client.ObjectKey]{Name: "lpx-modelexpress"}),
		completed: make(chan event.GenericEvent),
		graphs:    make(map[client.ObjectKey]*modelExpressTask),
	}
}

// A local LPU-only graph cannot need a remote checkpoint. Keep it independent
// of the queue even if all workers are waiting on open streams.
func (r *graphReconciler) queuePreparation(ctx context.Context, deployment *v1alpha1.LPXGraphDeployment, dgd *v1beta1.DynamoGraphDeployment, builds []url.URL, digest string, adopt bool) *modelPreparation {
	q := r.modelExpress
	if q == nil || len(builds) == 0 && (!adopt || !slices.ContainsFunc(dgd.Spec.Components, func(c v1beta1.DynamoComponentDeploymentSharedSpec) bool {
		return c.LPX != nil && c.ComponentRole(v1beta1.ComponentRoleLPXConductor) != nil
	})) {
		return r.prepareModels(ctx, deployment, dgd, builds, adopt)
	}

	key := client.ObjectKeyFromObject(deployment)
	q.mu.Lock()
	defer q.mu.Unlock()
	task := q.graphs[key]
	if task != nil && (task.uid != deployment.UID || task.generation != deployment.Generation ||
		task.revision != deployment.Spec.InputRevision || task.builds != digest || task.adopt != adopt) {
		q.forget(key)
		task = nil
	}
	if task != nil && (task.run != nil || task.result != nil) {
		return task.result
	}

	// The worker outlives this reconciliation. Its confirmations must not
	// alias a status update from this or a later health check.
	input := deployment.DeepCopy()
	retry := task != nil
	if task == nil {
		task = &modelExpressTask{uid: deployment.UID, generation: deployment.Generation, revision: deployment.Spec.InputRevision, builds: digest, adopt: adopt}
		q.graphs[key] = task
	}
	task.run = func(ctx context.Context) *modelPreparation {
		return r.prepareModels(ctx, input, dgd, builds, adopt)
	}
	if retry {
		q.work.AddRateLimited(key)
	} else {
		q.work.Add(key)
	}
	return nil
}

// Caller holds mu.
func (q *modelExpressQueue) forget(key client.ObjectKey) {
	if task := q.graphs[key]; task != nil && task.cancel != nil {
		task.cancel()
	}
	delete(q.graphs, key)
	q.work.Forget(key)
}

func (q *modelExpressQueue) finish(key client.ObjectKey, retry bool, failure string) {
	q.mu.Lock()
	defer q.mu.Unlock()
	if task := q.graphs[key]; task != nil && retry && task.result != nil {
		// Health checks can reset the graph controller's backoff between attempts.
		task.result = nil
		task.failure = failure
		return
	}
	q.forget(key)
}

func (q *modelExpressQueue) failure(key client.ObjectKey) string {
	q.mu.Lock()
	defer q.mu.Unlock()
	return q.graphs[key].failure
}

func (q *modelExpressQueue) Start(ctx context.Context) error {
	var workers sync.WaitGroup
	for range modelExpressWorkers {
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
	task := q.graphs[key]
	if task == nil || task.run == nil {
		q.mu.Unlock()
		return
	}
	runCtx, cancel := context.WithCancel(ctx)
	task.cancel = cancel
	q.mu.Unlock()
	defer cancel()

	result := task.run(runCtx)
	q.mu.Lock()
	if runCtx.Err() != nil || q.graphs[key] != task {
		q.mu.Unlock()
		return
	}
	task.result, task.run = result, nil
	q.mu.Unlock()

	obj := &v1alpha1.LPXGraphDeployment{Namespace: key.Namespace, Name: key.Name}
	select {
	case q.completed <- event.GenericEvent{Object: obj}:
	case <-ctx.Done():
	}
}
