//go:build !clustertest

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package lpx

import (
	"context"
	"strconv"
	"sync"
	"testing"
	"time"

	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo/lpx"
	lpxv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo/lpx/scheduler/v1alpha1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/podcache"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/testing/operatorenv"
	grovev1alpha1 "github.com/ai-dynamo/grove/operator/api/core/v1alpha1"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/cache"
	"sigs.k8s.io/controller-runtime/pkg/client"
)

// TestLPXCyborgPlacementGateOnAPIServer checks the pin against the Pod update
// validation of Kubernetes, which fake clients do not enforce.
func TestLPXCyborgPlacementGateOnAPIServer(t *testing.T) {
	ctx := t.Context()

	t.Log("Start an API server that calls no admission webhook: the placement gate comes from the Pod template")
	env := operatorenv.New(operatorenv.Options{
		SetupWebhooks: func(ctrl.Manager, operatorenv.WebhookSetupOptions) error { return nil },
	}).RunT(t)
	r := &graphReconciler{Client: env.Client()}
	clique := &grovev1alpha1.PodClique{
		Name: "pcs-0-lpx-0-cond", Namespace: env.Namespace(), UID: "clique-uid",
		Labels:      map[string]string{cyborgPlacementLabel: cyborgPlacementPerFabricPod},
		Annotations: map[string]string{lpxv1alpha1.PodRoleAnnotation: lpxv1alpha1.PodRoleCyborgWorker, lpx.DeploymentNameAnnotation: "llama"},
	}
	groveGate, placementGate := corev1.PodSchedulingGate{Name: grovePodGangGate}, corev1.PodSchedulingGate{Name: cyborgPlacementGate}
	selector := map[string]string{fabricPodLabel: "a"}

	t.Log("Grove creates a Cyborg Pod with the placement gate of its template and then its own gate")
	held := newTestAPIServerCyborgPod(clique, 0)
	require.NoError(t, r.Create(ctx, held))
	require.Equal(t, []corev1.PodSchedulingGate{placementGate, groveGate}, held.Spec.SchedulingGates)

	t.Log("Grove removes its gate with a list of the gates that stay, and the placement gate still holds the Pod")
	observed := held.DeepCopy()
	held.Spec.SchedulingGates = []corev1.PodSchedulingGate{placementGate}
	require.NoError(t, r.Patch(ctx, held, client.MergeFrom(observed)))

	t.Log("The pin sets the node selector, records the rank and the replica index, and removes the last gate in one write")
	require.NoError(t, r.pinCyborgPod(ctx, held, "a", 1, 3))
	require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(held), held))
	require.Equal(t, selector, held.Spec.NodeSelector)
	require.Equal(t, "a", held.Labels[cyborgFabricPodLabel])
	require.Equal(t, []string{"1/3"}, testCyborgRanks([]*corev1.Pod{held}), "the containers of the Pod read these labels when they start")
	require.Empty(t, held.Spec.SchedulingGates)

	t.Log("A pin from an old observation of the Pod is refused and changes nothing")
	stale := newTestAPIServerCyborgPod(clique, 2)
	require.NoError(t, r.Create(ctx, stale))
	current := stale.DeepCopy()
	current.Annotations = map[string]string{"changed": "after-the-observation"}
	require.NoError(t, r.Patch(ctx, current, client.MergeFrom(stale)))
	require.True(t, apierrors.IsConflict(r.pinCyborgPod(ctx, stale, "a", 0, 0)), "the caller selects the conflict: the next Pod version starts a new pass")
	require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(current), current))
	require.Empty(t, current.Spec.NodeSelector)
	require.Equal(t, []string{"/"}, testCyborgRanks([]*corev1.Pod{current}))
	require.Equal(t, []corev1.PodSchedulingGate{placementGate, groveGate}, current.Spec.SchedulingGates)

	t.Log("Kubernetes accepts no selector on a Pod without a gate, so the controller does not pin such a Pod")
	floating := newTestAPIServerCyborgPod(clique, 4)
	floating.Spec.SchedulingGates = []corev1.PodSchedulingGate{groveGate}
	require.NoError(t, r.Create(ctx, floating))
	observed = floating.DeepCopy()
	floating.Spec.SchedulingGates = nil
	require.NoError(t, r.Patch(ctx, floating, client.MergeFrom(observed)))
	err := r.pinCyborgPod(ctx, floating, "a", 0, 0)
	require.True(t, apierrors.IsInvalid(err), "%v", err)
	require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(floating), floating))
	require.Empty(t, floating.Spec.NodeSelector)
	require.Empty(t, floating.Labels[cyborgFabricPodLabel])
}

func TestLPXCyborgPlacementWaitsForItsStageWrite(t *testing.T) {
	env := operatorenv.New(operatorenv.Options{
		SetupWebhooks: func(ctrl.Manager, operatorenv.WebhookSetupOptions) error { return nil },
	}).RunT(t)
	ctx, cancelSetup := context.WithTimeout(t.Context(), 30*time.Second)
	defer cancelSetup()
	clique := &grovev1alpha1.PodClique{
		Name: "pcs-0-lpx-0-cond", Namespace: env.Namespace(), UID: "clique-uid",
		Labels:      map[string]string{cyborgPlacementLabel: cyborgPlacementPerFabricPod},
		Annotations: map[string]string{lpxv1alpha1.PodRoleAnnotation: lpxv1alpha1.PodRoleCyborgWorker, lpx.DeploymentNameAnnotation: "llama"},
	}
	clique.Spec.Replicas = 2

	t.Log("Plan P1 gives fabric pod a the first of two stages; plan P2 has an other shape")
	p1 := pipelineStage{index: 0, count: 2, split: "1,1"}
	p2 := &cyborgPipeline{stages: map[string]pipelineStage{
		"a": {index: 1, count: 2, split: "2,1"},
		"b": {index: 0, count: 2, split: "2,1"},
	}}

	t.Log("The Pod cache holds the event of the Pod version with the P1 stage until the test releases it")
	pinned := func(index int, fabricPod string) *corev1.Pod {
		pod := newTestAPIServerCyborgPod(clique, index)
		pod.Labels[cyborgFabricPodLabel] = fabricPod
		pod.Labels[cyborgFabricPodRankLabel] = "0"
		pod.Labels[cyborgReplicaIndexLabel] = strconv.Itoa(index)
		return pod
	}
	b, a := pinned(0, "b"), pinned(1, "a")
	held := a.Name
	release := make(chan struct{})
	heldVersion := make(chan string, 1)
	var heldOnce sync.Once
	var releaseOnce sync.Once
	releaseCache := func() { releaseOnce.Do(func() { close(release) }) }
	podCache, err := cache.New(env.RESTConfig(), cache.Options{
		Scheme:            env.Scheme(),
		DefaultNamespaces: map[string]cache.Config{env.Namespace(): {}},
		ByObject: map[client.Object]cache.ByObject{&corev1.Pod{}: {Transform: func(obj any) (any, error) {
			if pod, ok := obj.(*corev1.Pod); ok && pod.Name == held && pod.Annotations[cyborgPipelineStageAnnotation] != "" {
				heldOnce.Do(func() { heldVersion <- pod.ResourceVersion })
				select {
				case <-release:
				case <-ctx.Done():
				}
			}
			return podcache.Transform(obj)
		}}},
	})
	require.NoError(t, err)
	_, err = podCache.GetInformer(ctx, &corev1.Pod{})
	require.NoError(t, err)
	cacheCtx, stopCache := context.WithCancel(context.Background())
	cacheDone := make(chan error, 1)
	go func() { cacheDone <- podCache.Start(cacheCtx) }()
	t.Cleanup(func() {
		releaseCache()
		stopCache()
		select {
		case err := <-cacheDone:
			require.NoError(t, err)
		case <-time.After(30 * time.Second):
			t.Error("the Pod cache did not stop")
		}
	})
	require.True(t, podCache.WaitForCacheSync(ctx))
	c, err := client.New(env.RESTConfig(), client.Options{Scheme: env.Scheme(), Cache: &client.CacheOptions{Reader: podCache}})
	require.NoError(t, err)
	r := newGraphReconciler(c)

	t.Log("Two placed Pods of rank 0 have no stage: B in fabric pod b with the lower Grove index, and A in fabric pod a")
	require.NoError(t, r.Create(ctx, b))
	require.NoError(t, r.Create(ctx, a))
	require.EventuallyWithT(t, func(t *assert.CollectT) {
		list := &corev1.PodList{}
		if assert.NoError(t, podCache.List(ctx, list, client.InNamespace(env.Namespace()))) {
			assert.Len(t, list.Items, 2)
		}
	}, 30*time.Second, 10*time.Millisecond)

	t.Log("P1 stages only A through the same reconciler that P2 will use")
	require.NoError(t, r.placeCyborgPods(ctx, clique, []string{"a", "b"}, 1, &cyborgPipeline{stages: map[string]pipelineStage{"a": p1}}))
	var rv string
	select {
	case rv = <-heldVersion:
	case <-ctx.Done():
		t.Fatal("the Pod cache did not hold the P1 stage event")
	}
	stale := &corev1.PodList{}
	require.NoError(t, podCache.List(ctx, stale, client.InNamespace(env.Namespace())))
	require.Len(t, stale.Items, 2)
	for _, pod := range stale.Items {
		require.Empty(t, pod.Annotations[cyborgPipelineStageAnnotation], "the cache of %s is stale", pod.Name)
	}

	t.Log("P2 returns a retry error while the cache holds A's acknowledged stage write")
	passCtx, cancelPass := context.WithTimeout(t.Context(), 30*time.Second)
	defer cancelPass()
	err = r.placeCyborgPods(passCtx, clique, []string{"a", "b"}, 1, p2)
	require.ErrorContains(t, err, "waiting to observe Pod "+client.ObjectKeyFromObject(a).String()+" resource version "+rv)

	t.Log("P2 succeeds once the cache observes the stage write")
	releaseCache()
	require.EventuallyWithT(t, func(t *assert.CollectT) {
		observed := &corev1.Pod{}
		if assert.NoError(t, podCache.Get(passCtx, client.ObjectKeyFromObject(a), observed)) {
			assert.Equal(t, rv, observed.ResourceVersion)
		}
	}, 30*time.Second, 10*time.Millisecond)
	require.NoError(t, r.placeCyborgPods(passCtx, clique, []string{"a", "b"}, 1, p2))

	t.Log("Then B waits for A, the Pod with a stage and the same rank, and A keeps only its P1 stage until it is gone")
	require.NoError(t, env.Client().Get(ctx, client.ObjectKeyFromObject(b), b))
	for _, key := range []string{cyborgPipelineStageAnnotation, cyborgPipelineStageCountAnnotation, cyborgPipelineStagesAnnotation} {
		require.NotContains(t, b.Annotations, key, "two Pods must not answer as one stage of one pipeline")
	}
	switch err := env.Client().Get(ctx, client.ObjectKeyFromObject(a), a); {
	case apierrors.IsNotFound(err):
	default:
		require.NoError(t, err)
		for key, value := range p1.annotations() {
			require.Equal(t, value, a.Annotations[key])
		}
	}
}

// newTestAPIServerCyborgPod returns the Pod that Grove creates for clique at index,
// in a form that an API server accepts: without a preset UID or creation time, and
// with a container.
func newTestAPIServerCyborgPod(clique *grovev1alpha1.PodClique, index int) *corev1.Pod {
	pod := newTestCyborgPod(clique, index)
	pod.UID, pod.CreationTimestamp = "", metav1.Time{}
	pod.Spec.Containers = []corev1.Container{{Name: "main", Image: "cyborg"}}
	return pod
}
