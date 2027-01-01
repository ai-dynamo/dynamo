// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package lpx

import (
	"context"
	"errors"
	"net/url"
	"sync"
	"time"

	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo/lpx"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/client-go/tools/events"
	"k8s.io/client-go/util/workqueue"
	"sigs.k8s.io/controller-runtime/pkg/client"
)

const maxDownloadAttempts = 3

var errDownloadExhausted = errors.New("download attempt limit reached")

type download struct {
	run       func(context.Context) (bool, error)
	owners    map[client.ObjectKey]*v1beta1.DynamoGraphDeployment
	cancel    context.CancelFunc
	completed time.Time
	err       error
}

type downloadQueue struct {
	mu   sync.Mutex
	jobs map[string]*download
	// Failed attempts outlive references so deleting a DGD cannot reset the limit.
	failures map[string]int
	queue    workqueue.TypedRateLimitingInterface[string]
	recorder events.EventRecorder
}

func newDownloadQueue(recorder events.EventRecorder) *downloadQueue {
	return &downloadQueue{jobs: make(map[string]*download), failures: make(map[string]int), recorder: recorder,
		queue: workqueue.NewTypedRateLimitingQueue(workqueue.NewTypedItemExponentialFailureRateLimiter[string](time.Second, time.Minute))}
}

func (q *downloadQueue) Start(ctx context.Context) error {
	var workers sync.WaitGroup
	for range 4 {
		workers.Go(func() {
			for {
				key, shutdown := q.queue.Get()
				if shutdown {
					return
				}
				q.process(ctx, key)
				q.queue.Done(key)
			}
		})
	}
	<-ctx.Done()
	q.queue.ShutDown()
	workers.Wait()
	return nil
}

func (q *downloadQueue) process(ctx context.Context, key string) {
	q.mu.Lock()
	job := q.jobs[key]
	if job == nil || !job.completed.IsZero() || q.failures[key] >= maxDownloadAttempts {
		q.mu.Unlock()
		return
	}
	ctx, cancel := context.WithCancel(ctx)
	job.cancel = cancel
	q.mu.Unlock()
	ready, err := job.run(ctx)
	cancel()

	q.mu.Lock()
	defer q.mu.Unlock()
	if job != q.jobs[key] {
		return
	}
	job.cancel = nil
	job.err = err
	if err != nil {
		q.failures[key]++
		for _, owner := range job.owners {
			q.warn(owner, key, err)
		}
		if q.failures[key] < maxDownloadAttempts {
			q.queue.AddRateLimited(key)
			return
		}
	} else if ready {
		job.completed = time.Now()
	} else {
		q.queue.AddAfter(key, modelDownloadRequeueAfter)
	}
	q.queue.Forget(key)
}

func (q *downloadQueue) warn(owner *v1beta1.DynamoGraphDeployment, key string, err error) {
	q.recorder.Eventf(owner, nil, corev1.EventTypeWarning, "ModelDownloadFailed", "Download", "Download %q failed: %v", key, err)
}

func (q *downloadQueue) ensure(owner *v1beta1.DynamoGraphDeployment, key string, run func(context.Context) (bool, error)) (bool, error) {
	q.mu.Lock()
	defer q.mu.Unlock()
	job := q.jobs[key]
	if job == nil {
		job = &download{run: run, owners: make(map[client.ObjectKey]*v1beta1.DynamoGraphDeployment)}
		q.jobs[key] = job
		if q.failures[key] >= maxDownloadAttempts {
			job.err = errDownloadExhausted
		} else {
			q.queue.Add(key)
		}
	} else if !job.completed.IsZero() && time.Since(job.completed) >= modelDownloadRefreshInterval {
		job.completed = time.Time{}
		q.queue.Add(key)
	}
	name := client.ObjectKeyFromObject(owner)
	if prev := job.owners[name]; prev == nil || prev.UID != owner.UID {
		job.owners[name] = owner
		if job.err != nil {
			q.warn(owner, key, job.err)
		}
	}
	if q.failures[key] >= maxDownloadAttempts {
		return false, errDownloadExhausted
	}
	return !job.completed.IsZero(), nil
}

func (q *downloadQueue) releaseExcept(owner client.ObjectKey, keep map[string]bool) {
	q.mu.Lock()
	defer q.mu.Unlock()
	for key, job := range q.jobs {
		if keep[key] {
			continue
		}
		delete(job.owners, owner)
		if len(job.owners) == 0 {
			if job.cancel != nil {
				job.cancel()
			}
			delete(q.jobs, key)
			q.queue.Forget(key)
		}
	}
}

// Each reconcile collects the references of one DGD. The worker uses the
// manager context because the reconcile ends before the RPC does.
type queuedRegistry struct {
	lpx.ModelRegistry
	queue *downloadQueue
	owner *v1beta1.DynamoGraphDeployment
	keys  map[string]bool
}

func (r *queuedRegistry) EnsureDownloaded(_ context.Context, build url.URL) (bool, error) {
	key := build.String()
	r.keys[key] = true
	registry := r.ModelRegistry
	return r.queue.ensure(r.owner, key, func(ctx context.Context) (bool, error) { return registry.EnsureDownloaded(ctx, build) })
}

func (r *queuedRegistry) EnsureCheckpointDownloaded(_ context.Context, checkpoint *lpx.Checkpoint) (bool, error) {
	key := checkpoint.Key()
	r.keys[key] = true
	registry := r.ModelRegistry
	return r.queue.ensure(r.owner, key, func(ctx context.Context) (bool, error) { return registry.EnsureCheckpointDownloaded(ctx, checkpoint) })
}
