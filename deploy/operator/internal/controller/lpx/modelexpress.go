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
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/util/workqueue"
	"k8s.io/utils/ptr"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/controller"
	"sigs.k8s.io/controller-runtime/pkg/controller/priorityqueue"
	"sigs.k8s.io/controller-runtime/pkg/event"
)

type modelPreparations struct {
	running   sync.WaitGroup
	completed chan event.GenericEvent
	mu        sync.Mutex
	graphs    map[client.ObjectKey]*modelExpressTask
}

type modelExpressTask struct {
	uid        types.UID
	generation int64
	builds     string
	adopt      bool
	cancel     context.CancelFunc
	retrying   bool
	result     *modelPreparation
	failure    string
}

type modelPreparation struct {
	models, checkpoints downloadResult
	err                 error
	failedKey           string
	outage              bool
	preparedWorkloads
}

type preparedWorkloads struct {
	workloads   []*lpx.Workload
	modelInputs string
}

// Resolution can also fail on local validation or Kubernetes reads.
func (p *modelPreparation) fail(err error, key string) {
	p.err = err
	if key == "" && !errors.Is(err, lpx.ErrBuildSnapshotAcquisition) {
		return
	}
	code := status.Code(err)
	if code == codes.Unavailable || code == codes.DeadlineExceeded || errors.Is(err, context.DeadlineExceeded) {
		p.outage = true
		return
	}
	p.failedKey = key
}

// Only the graph reconciler renders or publishes the prepared workloads.
func (r *graphReconciler) prepareModels(ctx context.Context, deployment *v1alpha1.LPXGraphDeployment, dgd *v1beta1.DynamoGraphDeployment, builds []url.URL, digest string, adopt bool) *modelPreparation {
	result := &modelPreparation{models: r.downloadModels(ctx, deployment, builds)}
	if result.models.err != nil {
		result.fail(result.models.err, result.models.failedKey)
		return result
	}
	if len(result.models.pending) != 0 {
		return result
	}

	workloads, err := r.resolveWorkloads(ctx, deployment, dgd)
	if err != nil {
		result.fail(err, "")
		return result
	}
	result.workloads = workloads
	checkpoints := workloadCheckpoints(workloads)
	switch {
	case len(checkpoints) == 0:
		result.modelInputs = digest + ":" + noCheckpoints
	case !adopt:
		result.modelInputs = digest + ":" + explicitWeights
	default:
		result.modelInputs = digest + ":" + adoptedCheckpoints
		result.checkpoints = r.downloadCheckpoints(ctx, deployment, checkpoints)
		if result.checkpoints.err != nil {
			result.fail(result.checkpoints.err, result.checkpoints.failedKey)
		}
	}
	return result
}

func newModelPreparations() *modelPreparations {
	return &modelPreparations{
		completed: make(chan event.GenericEvent),
		graphs:    make(map[client.ObjectKey]*modelExpressTask),
	}
}

func (r *graphReconciler) startPreparation(
	ctx context.Context, deployment *v1alpha1.LPXGraphDeployment, dgd *v1beta1.DynamoGraphDeployment,
	builds []url.URL, digest string, adopt bool,
) *modelPreparation {
	// Local LPU-only graphs cannot require remote checkpoints.
	p := r.modelExpress
	if p == nil || len(builds) == 0 && (!adopt || !slices.ContainsFunc(dgd.Spec.Components, func(c v1beta1.DynamoComponentDeploymentSharedSpec) bool {
		return c.LPX != nil && c.ComponentRole(v1beta1.ComponentRoleLPXConductor) != nil
	})) {
		return r.prepareModels(ctx, deployment, dgd, builds, digest, adopt)
	}

	key := client.ObjectKeyFromObject(deployment)
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.graphs == nil {
		return nil // The manager is stopping.
	}

	task := p.graphs[key]
	if task == nil || task.uid != deployment.UID || task.generation != deployment.Generation ||
		task.builds != digest || task.adopt != adopt {
		if task != nil && task.cancel != nil {
			task.cancel()
		}
		task = &modelExpressTask{uid: deployment.UID, generation: deployment.Generation, builds: digest, adopt: adopt}
		p.graphs[key] = task
	}
	if task.cancel != nil {
		return task.result
	}

	// Preparation outlives this pass. It owns its status snapshot until the
	// graph consumes the result, changes inputs, or the manager shuts down.
	input := deployment.DeepCopy()
	runCtx, cancel := context.WithCancel(context.WithoutCancel(ctx))
	task.cancel = cancel
	p.running.Go(func() {
		defer cancel()
		result := r.prepareModels(runCtx, input, dgd, builds, digest, adopt)
		p.mu.Lock()
		if runCtx.Err() != nil {
			p.mu.Unlock()
			return
		}
		task.result = result
		p.mu.Unlock()

		obj := &v1alpha1.LPXGraphDeployment{Namespace: key.Namespace, Name: key.Name}
		select {
		case p.completed <- event.GenericEvent{Object: obj}:
		case <-runCtx.Done():
		}
	})
	return nil
}

func (p *modelPreparations) finish(key client.ObjectKey, retry bool, failure string) {
	p.mu.Lock()
	defer p.mu.Unlock()
	task := p.graphs[key]
	if task != nil && task.cancel != nil {
		task.cancel()
		if retry && task.result != nil {
			task.retrying = true
			task.result, task.cancel, task.failure = nil, nil, failure
			return
		}
	}
	delete(p.graphs, key)
}

func (p *modelPreparations) failure(key client.ObjectKey) string {
	p.mu.Lock()
	defer p.mu.Unlock()
	if task := p.graphs[key]; task != nil {
		return task.failure
	}
	return ""
}

func (p *modelPreparations) Start(ctx context.Context) error {
	<-ctx.Done()
	p.mu.Lock()
	for _, task := range p.graphs {
		if task.cancel != nil {
			task.cancel()
		}
	}
	p.graphs = nil
	p.mu.Unlock()
	p.running.Wait()
	return nil
}

// A health check or the pass that starts a retry returns success while its
// preparation is still pending. Preserve the controller's failure count until
// it consumes the result. The controller alone schedules retries.
type preparationBackoff struct {
	workqueue.TypedRateLimiter[ctrl.Request]
	tasks *modelPreparations
}

func (b preparationBackoff) Forget(req ctrl.Request) {
	b.tasks.mu.Lock()
	defer b.tasks.mu.Unlock()
	if task := b.tasks.graphs[req.NamespacedName]; task == nil || !task.retrying {
		b.TypedRateLimiter.Forget(req)
	}
}

func (p *modelPreparations) controllerOptions(mgr ctrl.Manager) controller.Options {
	return controller.Options{NewQueue: func(name string, limiter workqueue.TypedRateLimiter[ctrl.Request]) workqueue.TypedRateLimitingInterface[ctrl.Request] {
		backoff := preparationBackoff{limiter, p}
		if !ptr.Deref(mgr.GetControllerOptions().UsePriorityQueue, true) {
			return workqueue.NewTypedRateLimitingQueueWithConfig[ctrl.Request](backoff, workqueue.TypedRateLimitingQueueConfig[ctrl.Request]{Name: name})
		}
		return priorityqueue.New(name, func(opts *priorityqueue.Opts[ctrl.Request]) {
			opts.Log = mgr.GetLogger().WithValues("controller", name)
			opts.RateLimiter = backoff
		})
	}}
}
