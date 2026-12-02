/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package controller

import (
	"context"
	"testing"
	"time"

	nvidiacomv1beta1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	commonconsts "github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/tools/events"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"
	"sigs.k8s.io/controller-runtime/pkg/event"
)

const cascadeTestDGDName = "test-graph"

func newGroveMultinodePod(name, component, replicaIdx string, mainRestarts, sidecarRestarts int32) *corev1.Pod {
	return &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			Name:      name,
			Namespace: cascadeTestNamespace,
			UID:       types.UID("uid-" + name),
			Labels: map[string]string{
				commonconsts.KubeLabelDynamoGraphDeploymentName: cascadeTestDGDName,
				commonconsts.KubeLabelDynamoComponent:           component,
				commonconsts.KubeLabelDynamoNamespace:           "test-ns-graph",
				commonconsts.GroveLabelPCSG:                     cascadeTestPCSG,
				commonconsts.GroveLabelPCSGReplicaIndex:         replicaIdx,
			},
		},
		Status: corev1.PodStatus{
			ContainerStatuses:     []corev1.ContainerStatus{{Name: "main", RestartCount: mainRestarts}},
			InitContainerStatuses: []corev1.ContainerStatus{{Name: "runtime", RestartCount: sidecarRestarts}},
		},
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
		ObjectMeta: metav1.ObjectMeta{
			Name:        cascadeTestDGDName,
			Namespace:   cascadeTestNamespace,
			Annotations: annotations,
		},
		Spec: nvidiacomv1beta1.DynamoGraphDeploymentSpec{
			Components: components,
		},
	}
}

func newGroveMultinodeRestartTestReconciler(now time.Time, objs ...client.Object) (*groveMultinodeRestartReconciler, client.Client, *time.Time) {
	scheme := runtime.NewScheme()
	_ = corev1.AddToScheme(scheme)
	_ = nvidiacomv1beta1.AddToScheme(scheme)
	cb := fake.NewClientBuilder().WithScheme(scheme).WithStatusSubresource(&corev1.Pod{})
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

func TestGroveMultinodeRestart_DeletesOnlyAffectedGroup(t *testing.T) {
	t.Log("Build an opted-in 3-node DGD worker component with two replicas and a standalone Frontend")
	dgd := newCascadeTestDGD(true, nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{
		ComponentName: "worker",
		Multinode:     &nvidiacomv1beta1.MultinodeSpec{NodeCount: 3},
	})
	leader := newGroveMultinodePod("wkr-0-ldr", "worker", "0", 0, 1)
	worker0 := newGroveMultinodePod("wkr-0-wkr-0", "worker", "0", 0, 0)
	worker1 := newGroveMultinodePod("wkr-0-wkr-1", "worker", "0", 0, 0)
	otherReplica := newGroveMultinodePod("wkr-1-ldr", "worker", "1", 0, 0)
	frontend := &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			Name:      "frontend-0",
			Namespace: cascadeTestNamespace,
			UID:       "uid-frontend",
			Labels: map[string]string{
				commonconsts.KubeLabelDynamoGraphDeploymentName: cascadeTestDGDName,
				commonconsts.KubeLabelDynamoComponent:           "frontend",
				commonconsts.KubeLabelDynamoNamespace:           "test-ns-graph",
			},
		},
	}

	t.Log("Reconcile the restarted leader and verify only replica 0 pods are deleted")
	r, c, _ := newGroveMultinodeRestartTestReconciler(time.Unix(1000, 0), dgd, leader, worker0, worker1, otherReplica, frontend)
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
			leader := newGroveMultinodePod("wkr-0-ldr", "worker", "0", 1, 0)
			worker := newGroveMultinodePod("wkr-0-wkr", "worker", "0", 0, 0)

			t.Log("Reconcile the restarted leader and verify both pods remain untouched")
			r, c, _ := newGroveMultinodeRestartTestReconciler(time.Unix(1000, 0), dgd, leader, worker)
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
	gmsEngine := newGroveMultinodePod("gms-engine", "gms-standalone", "0", 1, 0)
	gmsServer := newGroveMultinodePod("gms-server", "gms-standalone", "0", 0, 0)
	failoverGMS := newGroveMultinodePod("failover-gms", "gms-failover", "1", 1, 0)
	failoverEngine := newGroveMultinodePod("failover-engine", "gms-failover", "1", 0, 0)
	lpxLdr := newGroveMultinodePod("lpx-ldr", "lpx-worker", "2", 1, 0)
	lpxWkr := newGroveMultinodePod("lpx-wkr", "lpx-worker", "2", 0, 0)

	t.Log("Reconcile each restarted pod and verify none of those groups are deleted")
	r, c, _ := newGroveMultinodeRestartTestReconciler(
		time.Unix(1000, 0), dgd, gmsEngine, gmsServer, failoverGMS, failoverEngine, lpxLdr, lpxWkr,
	)
	for _, name := range []string{gmsEngine.Name, failoverGMS.Name, lpxLdr.Name} {
		_, err := r.Reconcile(context.Background(), ctrl.Request{Name: name, Namespace: cascadeTestNamespace})
		require.NoError(t, err)
	}

	var remaining corev1.PodList
	require.NoError(t, c.List(context.Background(), &remaining, client.InNamespace(cascadeTestNamespace)))
	assert.Len(t, remaining.Items, 6)
}

func TestGroveMultinodeRestart_CooldownThrottlesRepeatedCascades(t *testing.T) {
	t.Log("Cascade an opted-in 2-node group on its first restart")
	dgd := newCascadeTestDGD(true, nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{
		ComponentName: "worker",
		Multinode:     &nvidiacomv1beta1.MultinodeSpec{NodeCount: 2},
	})
	leader := newGroveMultinodePod("wkr-0-ldr", "worker", "0", 1, 0)
	worker := newGroveMultinodePod("wkr-0-wkr", "worker", "0", 0, 0)

	r, c, cur := newGroveMultinodeRestartTestReconciler(time.Unix(1000, 0), dgd, leader, worker)
	res, err := r.Reconcile(context.Background(), ctrl.Request{Name: leader.Name, Namespace: cascadeTestNamespace})
	require.NoError(t, err)
	assert.Equal(t, ctrl.Result{}, res)

	t.Log("Verify a second fault 20s later is requeued for the remaining 40s cooldown")
	*cur = cur.Add(20 * time.Second)
	leader2 := newGroveMultinodePod("wkr-0-ldr-2", "worker", "0", 1, 0)
	worker2 := newGroveMultinodePod("wkr-0-wkr-2", "worker", "0", 0, 0)
	require.NoError(t, c.Create(context.Background(), leader2))
	require.NoError(t, c.Create(context.Background(), worker2))

	res, err = r.Reconcile(context.Background(), ctrl.Request{Name: leader2.Name, Namespace: cascadeTestNamespace})
	require.NoError(t, err)
	assert.Equal(t, 40*time.Second, res.RequeueAfter)

	var remaining corev1.PodList
	require.NoError(t, c.List(context.Background(), &remaining, client.InNamespace(cascadeTestNamespace)))
	assert.Len(t, remaining.Items, 2)

	t.Log("Advance past the cooldown and verify the cascade deletes the recreated group")
	*cur = cur.Add(40 * time.Second)
	res, err = r.Reconcile(context.Background(), ctrl.Request{Name: leader2.Name, Namespace: cascadeTestNamespace})
	require.NoError(t, err)
	assert.Equal(t, ctrl.Result{}, res)

	require.NoError(t, c.List(context.Background(), &remaining, client.InNamespace(cascadeTestNamespace)))
	assert.Empty(t, remaining.Items)
}

func TestGroveMultinodeRestart_PredicateIgnoresCreateAndTracksRestartIncreases(t *testing.T) {
	t.Log("Build pod snapshots with increasing restart counts")
	pred := groveMultinodeRestartPredicate()
	zero := newGroveMultinodePod("ldr", "worker", "0", 0, 0)
	one := newGroveMultinodePod("ldr", "worker", "0", 0, 1)
	two := newGroveMultinodePod("ldr", "worker", "0", 1, 1)

	t.Log("Verify Create events are ignored even when pods have restart history")
	assert.False(t, pred.Create(event.CreateEvent{Object: zero}))
	assert.False(t, pred.Create(event.CreateEvent{Object: one}))

	t.Log("Verify Update triggers on every total restart-count increase and ignores no-op updates")
	assert.False(t, pred.Update(event.UpdateEvent{ObjectOld: zero, ObjectNew: zero}))
	assert.True(t, pred.Update(event.UpdateEvent{ObjectOld: zero, ObjectNew: one}))
	assert.True(t, pred.Update(event.UpdateEvent{ObjectOld: one, ObjectNew: two}))
	assert.False(t, pred.Update(event.UpdateEvent{ObjectOld: two, ObjectNew: two}))
}
