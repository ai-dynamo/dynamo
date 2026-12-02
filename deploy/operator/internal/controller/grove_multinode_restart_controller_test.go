/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package controller

import (
	"context"
	"errors"
	"testing"
	"time"

	nvidiacomv1beta1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	commonconsts "github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	grovev1alpha1 "github.com/ai-dynamo/grove/operator/api/core/v1alpha1"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/tools/events"
	"k8s.io/utils/ptr"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"
	"sigs.k8s.io/controller-runtime/pkg/client/interceptor"
	"sigs.k8s.io/controller-runtime/pkg/event"
)

const cascadeTestDGDName = "very-long-dynamo-graph-deployment-name-for-hash-check"

func controllerOwnerRef(apiVersion, kind, name string, uid types.UID) metav1.OwnerReference {
	return metav1.OwnerReference{
		APIVersion: apiVersion,
		Kind:       kind,
		Name:       name,
		UID:        uid,
		Controller: ptr.To(true),
	}
}

func newCascadeTestDGD(optIn bool, components ...nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec) *nvidiacomv1beta1.DynamoGraphDeployment {
	var annotations map[string]string
	if optIn {
		annotations = map[string]string{
			commonconsts.KubeAnnotationGroveRecreateGroupOnPodRestart: commonconsts.KubeLabelValueTrue,
		}
	}
	return &nvidiacomv1beta1.DynamoGraphDeployment{
		Name:        cascadeTestDGDName,
		Namespace:   cascadeTestNamespace,
		UID:         "uid-dgd",
		Annotations: annotations,
		Spec: nvidiacomv1beta1.DynamoGraphDeploymentSpec{
			Components: components,
		},
	}
}

func newGroveHierarchy(dgd *nvidiacomv1beta1.DynamoGraphDeployment, pcsName, pcsgName string) (*grovev1alpha1.PodCliqueSet, *grovev1alpha1.PodCliqueScalingGroup) {
	pcs := &grovev1alpha1.PodCliqueSet{
		Name:      pcsName,
		Namespace: dgd.Namespace,
		UID:       types.UID("uid-pcs-" + pcsName),
		OwnerReferences: []metav1.OwnerReference{
			controllerOwnerRef(nvidiacomv1beta1.GroupVersion.String(), "DynamoGraphDeployment", dgd.Name, dgd.UID),
		},
	}
	pcsg := &grovev1alpha1.PodCliqueScalingGroup{
		Name:      pcsgName,
		Namespace: dgd.Namespace,
		UID:       types.UID("uid-pcsg-" + pcsgName),
		OwnerReferences: []metav1.OwnerReference{
			controllerOwnerRef(grovev1alpha1.SchemeGroupVersion.String(), "PodCliqueSet", pcs.Name, pcs.UID),
		},
	}
	return pcs, pcsg
}

func newGrovePodClique(pcsg *grovev1alpha1.PodCliqueScalingGroup, name, component, replicaIdx string) *grovev1alpha1.PodClique {
	return &grovev1alpha1.PodClique{
		Name:      name,
		Namespace: pcsg.Namespace,
		UID:       types.UID("uid-pclq-" + name),
		Labels: map[string]string{
			commonconsts.KubeLabelDynamoComponent:   component,
			commonconsts.GroveLabelPCSGReplicaIndex: replicaIdx,
		},
		OwnerReferences: []metav1.OwnerReference{
			controllerOwnerRef(grovev1alpha1.SchemeGroupVersion.String(), "PodCliqueScalingGroup", pcsg.Name, pcsg.UID),
		},
	}
}

func newGroveMultinodePod(clique *grovev1alpha1.PodClique, dgdName, pcsgName, name, component, replicaIdx string, mainRestarts, sidecarRestarts int32) *corev1.Pod {
	var owners []metav1.OwnerReference
	if clique != nil {
		owners = []metav1.OwnerReference{
			controllerOwnerRef(grovev1alpha1.SchemeGroupVersion.String(), "PodClique", clique.Name, clique.UID),
		}
	}
	return &corev1.Pod{
		Name:            name,
		Namespace:       cascadeTestNamespace,
		UID:             types.UID("uid-" + name),
		OwnerReferences: owners,
		Labels: map[string]string{
			commonconsts.KubeLabelDynamoGraphDeploymentName: dgdName,
			commonconsts.KubeLabelDynamoComponent:           component,
			commonconsts.KubeLabelDynamoNamespace:           "test-ns-graph",
			commonconsts.GroveLabelPCSG:                     pcsgName,
			commonconsts.GroveLabelPCSGReplicaIndex:         replicaIdx,
		},
		Status: corev1.PodStatus{
			ContainerStatuses:     []corev1.ContainerStatus{{Name: "main", RestartCount: mainRestarts}},
			InitContainerStatuses: []corev1.ContainerStatus{{Name: "runtime", RestartCount: sidecarRestarts}},
		},
	}
}

func newGroveMultinodeRestartTestReconciler(now time.Time, funcs interceptor.Funcs, objs ...client.Object) (*groveMultinodeRestartReconciler, client.Client, *time.Time) {
	scheme := runtime.NewScheme()
	_ = corev1.AddToScheme(scheme)
	_ = nvidiacomv1beta1.AddToScheme(scheme)
	_ = grovev1alpha1.AddToScheme(scheme)
	cb := fake.NewClientBuilder().WithScheme(scheme).WithStatusSubresource(&corev1.Pod{}).WithInterceptorFuncs(funcs)
	for _, o := range objs {
		cb = cb.WithObjects(o)
	}
	c := cb.Build()
	cur := now
	return &groveMultinodeRestartReconciler{
		Client:   c,
		recorder: events.NewFakeRecorder(16),
		cooldown: 60 * time.Second,
		now:      func() time.Time { return cur },
	}, c, &cur
}

func TestGroveMultinodeRestart_DeletesOnlyAffectedGroupWithHashedPCSName(t *testing.T) {
	t.Log("Build an opted-in 3-node DGD with a hashed PCS name that does not share the DGD name prefix")
	dgd := newCascadeTestDGD(true, nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{
		ComponentName: "worker",
		Multinode:     &nvidiacomv1beta1.MultinodeSpec{NodeCount: 3},
	})
	pcs, pcsg := newGroveHierarchy(dgd, "short-a1b2", "short-a1b2-0-worker")
	ldrClique0 := newGrovePodClique(pcsg, "short-a1b2-0-worker-0-ldr", "worker", "0")
	wkrClique0 := newGrovePodClique(pcsg, "short-a1b2-0-worker-0-wkr", "worker", "0")
	ldrClique1 := newGrovePodClique(pcsg, "short-a1b2-0-worker-1-ldr", "worker", "1")

	leader := newGroveMultinodePod(ldrClique0, dgd.Name, pcsg.Name, "wkr-0-ldr", "worker", "0", 0, 1)
	worker0 := newGroveMultinodePod(wkrClique0, dgd.Name, pcsg.Name, "wkr-0-wkr-0", "worker", "0", 0, 0)
	worker1 := newGroveMultinodePod(wkrClique0, dgd.Name, pcsg.Name, "wkr-0-wkr-1", "worker", "0", 0, 0)
	otherReplica := newGroveMultinodePod(ldrClique1, dgd.Name, pcsg.Name, "wkr-1-ldr", "worker", "1", 0, 0)
	frontend := &corev1.Pod{
		Name:      "frontend-0",
		Namespace: cascadeTestNamespace,
		UID:       "uid-frontend",
		Labels: map[string]string{
			commonconsts.KubeLabelDynamoGraphDeploymentName: dgd.Name,
			commonconsts.KubeLabelDynamoComponent:           "frontend",
			commonconsts.KubeLabelDynamoNamespace:           "test-ns-graph",
		},
	}

	t.Log("Reconcile the restarted leader and verify only replica 0 pods are deleted")
	r, c, _ := newGroveMultinodeRestartTestReconciler(
		time.Unix(1000, 0), interceptor.Funcs{},
		dgd, pcs, pcsg, ldrClique0, wkrClique0, ldrClique1, leader, worker0, worker1, otherReplica, frontend,
	)
	res, err := r.Reconcile(context.Background(), ctrl.Request{Name: leader.Name, Namespace: cascadeTestNamespace})
	require.NoError(t, err)
	assert.Equal(t, ctrl.Result{}, res)

	var remaining corev1.PodList
	require.NoError(t, c.List(context.Background(), &remaining, client.InNamespace(cascadeTestNamespace)))
	names := make([]string, 0, len(remaining.Items))
	for _, p := range remaining.Items {
		names = append(names, p.Name)
	}
	assert.ElementsMatch(t, []string{"wkr-1-ldr", "frontend-0"}, names)
}

func TestGroveMultinodeRestart_RetryDeletesOriginalPeersAndSparesReplacement(t *testing.T) {
	t.Log("Build a 3-pod opted-in replica and fail worker-b deletion once")
	dgd := newCascadeTestDGD(true, nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{
		ComponentName: "worker",
		Multinode:     &nvidiacomv1beta1.MultinodeSpec{NodeCount: 3},
	})
	pcs, pcsg := newGroveHierarchy(dgd, "graph", "graph-0-worker")
	ldrClique := newGrovePodClique(pcsg, "graph-0-worker-0-ldr", "worker", "0")
	wkrClique := newGrovePodClique(pcsg, "graph-0-worker-0-wkr", "worker", "0")

	leader := newGroveMultinodePod(ldrClique, dgd.Name, pcsg.Name, "a-leader", "worker", "0", 1, 0)
	workerA := newGroveMultinodePod(wkrClique, dgd.Name, pcsg.Name, "b-worker-a", "worker", "0", 0, 0)
	workerB := newGroveMultinodePod(wkrClique, dgd.Name, pcsg.Name, "c-worker-b", "worker", "0", 0, 0)

	failWorkerBOnce := true
	funcs := interceptor.Funcs{
		Delete: func(ctx context.Context, cl client.WithWatch, obj client.Object, opts ...client.DeleteOption) error {
			if obj.GetName() == workerB.Name && failWorkerBOnce {
				failWorkerBOnce = false
				return errors.New("transient apiserver timeout")
			}
			// Enforce UID precondition against the fake client store.
			var delOpts client.DeleteOptions
			delOpts.ApplyOptions(opts)
			if delOpts.Preconditions != nil && delOpts.Preconditions.UID != nil {
				var cur corev1.Pod
				if err := cl.Get(ctx, client.ObjectKeyFromObject(obj), &cur); err == nil && cur.UID != *delOpts.Preconditions.UID {
					return apierrors.NewConflict(schema.GroupResource{Resource: "pods"}, obj.GetName(), errors.New("uid mismatch"))
				}
			}
			return cl.Delete(ctx, obj, opts...)
		},
	}

	r, c, _ := newGroveMultinodeRestartTestReconciler(
		time.Unix(1000, 0), funcs,
		dgd, pcs, pcsg, ldrClique, wkrClique, leader, workerA, workerB,
	)

	t.Log("First reconcile deletes worker-a, fails on worker-b, and keeps leader alive")
	_, err := r.Reconcile(context.Background(), ctrl.Request{Name: leader.Name, Namespace: cascadeTestNamespace})
	require.Error(t, err)

	var afterFirst corev1.PodList
	require.NoError(t, c.List(context.Background(), &afterFirst, client.InNamespace(cascadeTestNamespace)))
	firstNames := make([]string, 0, len(afterFirst.Items))
	for _, p := range afterFirst.Items {
		firstNames = append(firstNames, p.Name)
	}
	assert.ElementsMatch(t, []string{leader.Name, workerB.Name}, firstNames)

	t.Log("Simulate Grove recreating worker-a with the same name and a new UID")
	replacementA := newGroveMultinodePod(wkrClique, dgd.Name, pcsg.Name, workerA.Name, "worker", "0", 0, 0)
	replacementA.UID = "uid-replacement-a"
	require.NoError(t, c.Create(context.Background(), replacementA))

	t.Log("Retry finishes deleting original worker-b and leader without deleting replacement worker-a")
	res, err := r.Reconcile(context.Background(), ctrl.Request{Name: leader.Name, Namespace: cascadeTestNamespace})
	require.NoError(t, err)
	assert.Equal(t, ctrl.Result{}, res)

	var remaining corev1.PodList
	require.NoError(t, c.List(context.Background(), &remaining, client.InNamespace(cascadeTestNamespace)))
	require.Len(t, remaining.Items, 1)
	assert.Equal(t, workerA.Name, remaining.Items[0].Name)
	assert.Equal(t, types.UID("uid-replacement-a"), remaining.Items[0].UID)
}

func TestGroveMultinodeRestart_RejectsCrossReplicaSpoofedPod(t *testing.T) {
	t.Log("Build two replicas under one scaling group and a replica-1 pod whose labels claim replica 0")
	dgd := newCascadeTestDGD(true, nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{
		ComponentName: "worker",
		Multinode:     &nvidiacomv1beta1.MultinodeSpec{NodeCount: 2},
	})
	pcs, pcsg := newGroveHierarchy(dgd, "graph", "graph-0-worker")
	clique0 := newGrovePodClique(pcsg, "graph-0-worker-0-ldr", "worker", "0")
	clique1 := newGrovePodClique(pcsg, "graph-0-worker-1-ldr", "worker", "1")

	realReplica0 := newGroveMultinodePod(clique0, dgd.Name, pcsg.Name, "r0-ldr", "worker", "0", 0, 0)
	spoofedFromR1 := newGroveMultinodePod(clique1, dgd.Name, pcsg.Name, "r1-spoof", "worker", "0", 1, 0)

	t.Log("Reconcile the spoofed pod and verify replica 0 is not deleted")
	r, c, _ := newGroveMultinodeRestartTestReconciler(
		time.Unix(1000, 0), interceptor.Funcs{},
		dgd, pcs, pcsg, clique0, clique1, realReplica0, spoofedFromR1,
	)
	_, err := r.Reconcile(context.Background(), ctrl.Request{Name: spoofedFromR1.Name, Namespace: cascadeTestNamespace})
	require.NoError(t, err)

	var got corev1.Pod
	require.NoError(t, c.Get(context.Background(), client.ObjectKeyFromObject(realReplica0), &got))

	t.Log("Restart replica 0 and verify replica-1 pod carrying spoofed replica-0 labels is not deleted")
	realReplica0.Status.ContainerStatuses[0].RestartCount = 1
	require.NoError(t, c.Status().Update(context.Background(), realReplica0))
	// Recreate spoofed pod as replica 1 with spoofed replica 0 labels and 0 restarts.
	spoofedPeer := newGroveMultinodePod(clique1, dgd.Name, pcsg.Name, "r1-spoof-peer", "worker", "0", 0, 0)
	require.NoError(t, c.Create(context.Background(), spoofedPeer))

	_, err = r.Reconcile(context.Background(), ctrl.Request{Name: realReplica0.Name, Namespace: cascadeTestNamespace})
	require.NoError(t, err)

	require.NoError(t, c.Get(context.Background(), client.ObjectKeyFromObject(spoofedPeer), &got))
}

func TestGroveMultinodeRestart_DisabledByDefaultUnlessOptedIn(t *testing.T) {
	for _, tc := range []struct {
		name        string
		annotations map[string]string
	}{
		{name: "no annotation"},
		{name: "explicit false", annotations: map[string]string{commonconsts.KubeAnnotationGroveRecreateGroupOnPodRestart: "false"}},
		{name: "unrecognized value", annotations: map[string]string{commonconsts.KubeAnnotationGroveRecreateGroupOnPodRestart: "yes"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Log("Build a 2-node DGD without a valid opt-in annotation")
			dgd := newCascadeTestDGD(false, nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{
				ComponentName: "worker",
				Multinode:     &nvidiacomv1beta1.MultinodeSpec{NodeCount: 2},
			})
			dgd.Annotations = tc.annotations
			pcs, pcsg := newGroveHierarchy(dgd, "graph", "graph-0-worker")
			clique := newGrovePodClique(pcsg, "graph-0-worker-0-ldr", "worker", "0")
			leader := newGroveMultinodePod(clique, dgd.Name, pcsg.Name, "wkr-0-ldr", "worker", "0", 1, 0)
			worker := newGroveMultinodePod(clique, dgd.Name, pcsg.Name, "wkr-0-wkr", "worker", "0", 0, 0)

			t.Log("Reconcile the restarted leader and verify both pods remain untouched")
			r, c, _ := newGroveMultinodeRestartTestReconciler(
				time.Unix(1000, 0), interceptor.Funcs{},
				dgd, pcs, pcsg, clique, leader, worker,
			)
			res, err := r.Reconcile(context.Background(), ctrl.Request{Name: leader.Name, Namespace: cascadeTestNamespace})
			require.NoError(t, err)
			assert.Equal(t, ctrl.Result{}, res)

			var remaining corev1.PodList
			require.NoError(t, c.List(context.Background(), &remaining, client.InNamespace(cascadeTestNamespace)))
			assert.Len(t, remaining.Items, 2)
		})
	}
}

func TestGroveMultinodeRestart_SkipsStandaloneGMSFailoverAndLPX(t *testing.T) {
	t.Log("Build opted-in DGD with non-eligible PCSG components: standalone inter-pod GMS, failover GMS, and LPX")
	dgd := newCascadeTestDGD(
		true,
		nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{
			ComponentName: "gms-standalone",
			Experimental: &nvidiacomv1beta1.ExperimentalSpec{
				GPUMemoryService: &nvidiacomv1beta1.GPUMemoryServiceSpec{Mode: nvidiacomv1beta1.GMSModeInterPod},
			},
		},
		nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{
			ComponentName: "gms-failover",
			Multinode:     &nvidiacomv1beta1.MultinodeSpec{NodeCount: 2},
			Experimental: &nvidiacomv1beta1.ExperimentalSpec{
				Failover: &nvidiacomv1beta1.FailoverSpec{Mode: nvidiacomv1beta1.GMSModeInterPod},
			},
		},
		nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{
			ComponentName: "lpx-worker",
			Multinode:     &nvidiacomv1beta1.MultinodeSpec{NodeCount: 2},
			ComponentType: nvidiacomv1beta1.ComponentTypeLPX,
		},
	)
	pcs, pcsg := newGroveHierarchy(dgd, "graph", "graph-0-pcsg")
	gmsClique := newGrovePodClique(pcsg, "gms-clique", "gms-standalone", "0")
	failoverClique := newGrovePodClique(pcsg, "failover-clique", "gms-failover", "1")
	lpxClique := newGrovePodClique(pcsg, "lpx-clique", "lpx-worker", "2")

	gmsEngine := newGroveMultinodePod(gmsClique, dgd.Name, pcsg.Name, "gms-engine", "gms-standalone", "0", 1, 0)
	gmsServer := newGroveMultinodePod(gmsClique, dgd.Name, pcsg.Name, "gms-server", "gms-standalone", "0", 0, 0)
	failoverGMS := newGroveMultinodePod(failoverClique, dgd.Name, pcsg.Name, "failover-gms", "gms-failover", "1", 1, 0)
	failoverEngine := newGroveMultinodePod(failoverClique, dgd.Name, pcsg.Name, "failover-engine", "gms-failover", "1", 0, 0)
	lpxLdr := newGroveMultinodePod(lpxClique, dgd.Name, pcsg.Name, "lpx-ldr", "lpx-worker", "2", 1, 0)
	lpxWkr := newGroveMultinodePod(lpxClique, dgd.Name, pcsg.Name, "lpx-wkr", "lpx-worker", "2", 0, 0)

	t.Log("Reconcile each restarted pod and verify none of those groups are deleted")
	r, c, _ := newGroveMultinodeRestartTestReconciler(
		time.Unix(1000, 0), interceptor.Funcs{},
		dgd, pcs, pcsg, gmsClique, failoverClique, lpxClique,
		gmsEngine, gmsServer, failoverGMS, failoverEngine, lpxLdr, lpxWkr,
	)
	for _, name := range []string{gmsEngine.Name, failoverGMS.Name, lpxLdr.Name} {
		_, err := r.Reconcile(context.Background(), ctrl.Request{Name: name, Namespace: cascadeTestNamespace})
		require.NoError(t, err)
	}

	var remaining corev1.PodList
	require.NoError(t, c.List(context.Background(), &remaining, client.InNamespace(cascadeTestNamespace)))
	assert.Len(t, remaining.Items, 6)
}

func TestGroveMultinodeRestart_CooldownThrottlesAndPrunesExpiredEntries(t *testing.T) {
	t.Log("Cascade an opted-in 2-node group on its first restart")
	dgd := newCascadeTestDGD(true, nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{
		ComponentName: "worker",
		Multinode:     &nvidiacomv1beta1.MultinodeSpec{NodeCount: 2},
	})
	pcs, pcsg := newGroveHierarchy(dgd, "graph", "graph-0-worker")
	clique := newGrovePodClique(pcsg, "graph-0-worker-0-ldr", "worker", "0")
	leader := newGroveMultinodePod(clique, dgd.Name, pcsg.Name, "wkr-0-ldr", "worker", "0", 1, 0)
	worker := newGroveMultinodePod(clique, dgd.Name, pcsg.Name, "wkr-0-wkr", "worker", "0", 0, 0)

	r, c, cur := newGroveMultinodeRestartTestReconciler(
		time.Unix(1000, 0), interceptor.Funcs{},
		dgd, pcs, pcsg, clique, leader, worker,
	)
	res, err := r.Reconcile(context.Background(), ctrl.Request{Name: leader.Name, Namespace: cascadeTestNamespace})
	require.NoError(t, err)
	assert.Equal(t, ctrl.Result{}, res)

	t.Log("Verify a second fault 20s later is requeued for the remaining 40s cooldown")
	*cur = cur.Add(20 * time.Second)
	leader2 := newGroveMultinodePod(clique, dgd.Name, pcsg.Name, "wkr-0-ldr-2", "worker", "0", 1, 0)
	worker2 := newGroveMultinodePod(clique, dgd.Name, pcsg.Name, "wkr-0-wkr-2", "worker", "0", 0, 0)
	require.NoError(t, c.Create(context.Background(), leader2))
	require.NoError(t, c.Create(context.Background(), worker2))

	res, err = r.Reconcile(context.Background(), ctrl.Request{Name: leader2.Name, Namespace: cascadeTestNamespace})
	require.NoError(t, err)
	assert.Equal(t, 40*time.Second, res.RequeueAfter)

	t.Log("Advance past the cooldown and verify expired entries are pruned and cascade succeeds")
	r.lastCascade["stale/key/9"] = cur.Add(-2 * time.Minute)
	*cur = cur.Add(40 * time.Second)
	res, err = r.Reconcile(context.Background(), ctrl.Request{Name: leader2.Name, Namespace: cascadeTestNamespace})
	require.NoError(t, err)
	assert.Equal(t, ctrl.Result{}, res)

	assert.NotContains(t, r.lastCascade, "stale/key/9")
	var remaining corev1.PodList
	require.NoError(t, c.List(context.Background(), &remaining, client.InNamespace(cascadeTestNamespace)))
	assert.Empty(t, remaining.Items)
}

func TestGroveMultinodeRestart_PredicateIgnoresCreateAndTracksRestartIncreases(t *testing.T) {
	t.Log("Build pod snapshots with increasing restart counts")
	pred := groveMultinodeRestartPredicate()
	dgd := newCascadeTestDGD(true)
	_, pcsg := newGroveHierarchy(dgd, "graph", "graph-0-worker")
	clique := newGrovePodClique(pcsg, "graph-0-worker-0-ldr", "worker", "0")
	zero := newGroveMultinodePod(clique, dgd.Name, pcsg.Name, "ldr", "worker", "0", 0, 0)
	one := newGroveMultinodePod(clique, dgd.Name, pcsg.Name, "ldr", "worker", "0", 0, 1)
	two := newGroveMultinodePod(clique, dgd.Name, pcsg.Name, "ldr", "worker", "0", 1, 1)

	t.Log("Verify Create events are ignored even when pods have restart history")
	assert.False(t, pred.Create(event.CreateEvent{Object: zero}))
	assert.False(t, pred.Create(event.CreateEvent{Object: one}))

	t.Log("Verify Update triggers on every total restart-count increase and ignores no-op updates")
	assert.False(t, pred.Update(event.UpdateEvent{ObjectOld: zero, ObjectNew: zero}))
	assert.True(t, pred.Update(event.UpdateEvent{ObjectOld: zero, ObjectNew: one}))
	assert.True(t, pred.Update(event.UpdateEvent{ObjectOld: one, ObjectNew: two}))
	assert.False(t, pred.Update(event.UpdateEvent{ObjectOld: two, ObjectNew: two}))
}
