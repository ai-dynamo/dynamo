// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package lpx

import (
	"context"
	"crypto/sha256"
	"fmt"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/client-go/tools/events"
	"k8s.io/client-go/util/workqueue"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/log"
)

var downloadRetryDelays = [...]time.Duration{30 * time.Second, 2 * time.Minute}

const maxDownloadAttempts = len(downloadRetryDelays) + 1

type downloadOwner struct {
	dgd               *v1beta1.DynamoGraphDeployment
	checkpointSources []string
}

type download struct {
	run         func(context.Context) (bool, error)
	owners      map[client.ObjectKey]downloadOwner
	cancel      context.CancelFunc
	completed   time.Time
	nextAttempt time.Time
	err         error
	failures    int
}

type downloadQueue struct {
	mu       sync.Mutex
	jobs     map[string]*download
	queue    workqueue.TypedDelayingInterface[string]
	recorder events.EventRecorder
}

func newDownloadQueue(recorder events.EventRecorder) *downloadQueue {
	return &downloadQueue{jobs: make(map[string]*download), recorder: recorder,
		queue: workqueue.NewTypedDelayingQueue[string]()}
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
	if ctx.Err() != nil || job == nil || job.failures >= maxDownloadAttempts {
		q.mu.Unlock()
		return
	}
	// A delayed wakeup can outlive the last owner and reach a new job for the same key.
	if remaining := time.Until(job.nextAttempt); remaining > 0 {
		q.mu.Unlock()
		q.queue.AddAfter(key, remaining)
		return
	}
	rpc, cancel := context.WithCancel(ctx)
	job.cancel = cancel
	q.mu.Unlock()
	ready, err := job.run(rpc)
	cancel()

	q.mu.Lock()
	defer q.mu.Unlock()
	if ctx.Err() != nil || job != q.jobs[key] {
		return
	}
	job.cancel = nil
	job.err = err
	if err != nil {
		job.failures++
		for _, owner := range job.owners {
			q.warn(owner.dgd, key, job)
		}
		if job.failures == maxDownloadAttempts {
			log.FromContext(ctx).Error(err, "Model download attempts exhausted", "key", key, "attempts", job.failures, "owners", len(job.owners))
			return
		}
		job.nextAttempt = time.Now().Add(downloadRetryDelays[job.failures-1])
	} else if ready {
		job.failures = 0
		job.completed = time.Now()
		job.nextAttempt = job.completed.Add(modelDownloadRefreshInterval)
	} else {
		job.nextAttempt = time.Now().Add(modelDownloadRequeueAfter)
	}
	q.queue.AddAfter(key, time.Until(job.nextAttempt))
}

func (q *downloadQueue) warn(owner *v1beta1.DynamoGraphDeployment, key string, job *download) {
	cause := strings.ReplaceAll(job.err.Error(), key, "this download")
	quoted := strconv.Quote(key)
	if len(quoted) > 512 {
		digest := sha256.Sum256([]byte(key))
		quoted = fmt.Sprintf("%s#%x\"", truncateMessage(quoted, 494), digest[:8])
	}
	reason := "ModelDownloadFailed"
	var note, action string
	if job.failures == maxDownloadAttempts {
		reason = "ModelDownloadExhausted"
		note = fmt.Sprintf("Download %s failed after %d attempts: %v", quoted, job.failures, cause)
		action = " Restore access and restart the operator or remove all references before retrying."
	} else {
		note = fmt.Sprintf("Download %s failed on attempt %d/%d: %v", quoted, job.failures, maxDownloadAttempts, cause)
	}
	q.recorder.Eventf(owner, nil, corev1.EventTypeWarning, reason, "Download", "%s%s", truncateMessage(note, 1024-len(action)), action)
}

// ensure returns the last success, even after expiry, so an existing graph can
// retire capacity. The worker uses the manager context. The owner and run must
// remain valid after reconciliation returns.
func (q *downloadQueue) ensure(owner *v1beta1.DynamoGraphDeployment, key string, run func(context.Context) (bool, error), sources ...string) (completed time.Time, exhausted bool) {
	q.mu.Lock()
	defer q.mu.Unlock()
	name := client.ObjectKeyFromObject(owner)
	job := q.jobs[key]
	// Deletion and recreation can coalesce into one watch notification.
	if job != nil && len(job.owners) == 1 {
		if previous := job.owners[name].dgd; previous != nil && previous.UID != owner.UID {
			q.drop(key, job)
			job = nil
		}
	}
	if job == nil {
		job = &download{run: run, owners: make(map[client.ObjectKey]downloadOwner)}
		q.jobs[key] = job
		q.queue.Add(key)
	}
	previous := job.owners[name].dgd
	job.owners[name] = downloadOwner{dgd: owner, checkpointSources: sources}
	if job.err != nil && (previous == nil || previous.UID != owner.UID) {
		q.warn(owner, key, job)
	}
	return job.completed, job.failures == maxDownloadAttempts
}

func (q *downloadQueue) releaseExcept(owner client.ObjectKey, keep func(string, downloadOwner) bool) {
	q.mu.Lock()
	defer q.mu.Unlock()
	for key, job := range q.jobs {
		if ref, ok := job.owners[owner]; !ok || keep != nil && keep(key, ref) {
			continue
		}
		delete(job.owners, owner)
		if len(job.owners) == 0 {
			q.drop(key, job)
		}
	}
}

func (q *downloadQueue) drop(key string, job *download) {
	if job.cancel != nil {
		job.cancel()
	}
	delete(q.jobs, key)
}
