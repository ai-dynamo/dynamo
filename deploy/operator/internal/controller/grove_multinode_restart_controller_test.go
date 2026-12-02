/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package controller

import (
	"context"
	"testing"
	"time"

	commonconsts "github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/tools/events"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"
	"sigs.k8s.io/controller-runtime/pkg/event"
)

func newGroveMultinodePod(name, replicaIdx string, mainRestarts, sidecarRestarts int32) *corev1.Pod {
	return &corev1.Pod{
		Name:      name,
		Namespace: cascadeTestNamespace,
		UID:       types.UID("uid-" + name),
		Labels: map[string]string{
			commonconsts.KubeLabelDynamoComponent: "worker",
			commonconsts.KubeLabelDynamoNamespace: "test-ns-graph",
			groveLabelPCSG:                        cascadeTestPCSG,
			groveLabelPCSGReplicaIndex:            replicaIdx,
		},
		Status: corev1.PodStatus{
			ContainerStatuses:     []corev1.ContainerStatus{{Name: "main", RestartCount: mainRestarts}},
			InitContainerStatuses: []corev1.ContainerStatus{{Name: "runtime", RestartCount: sidecarRestarts}},
		},
	}
}

func newGroveMultinodeRestartTestReconciler(now time.Time, objs ...client.Object) (*groveMultinodeRestartReconciler, client.Client, *time.Time) {
	scheme := runtime.NewScheme()
	_ = corev1.AddToScheme(scheme)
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
	leader := newGroveMultinodePod("wkr-0-ldr", "0", 0, 1)
	worker0 := newGroveMultinodePod("wkr-0-wkr-0", "0", 0, 0)
	worker1 := newGroveMultinodePod("wkr-0-wkr-1", "0", 0, 0)
	otherReplica := newGroveMultinodePod("wkr-1-ldr", "1", 0, 0)
	frontend := &corev1.Pod{
		Name:      "frontend-0",
		Namespace: cascadeTestNamespace,
		UID:       "uid-frontend",
		Labels: map[string]string{
			commonconsts.KubeLabelDynamoComponent: "frontend",
			commonconsts.KubeLabelDynamoNamespace: "test-ns-graph",
		},
	}

	r, c, _ := newGroveMultinodeRestartTestReconciler(time.Unix(1000, 0), leader, worker0, worker1, otherReplica, frontend)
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

func TestGroveMultinodeRestart_SkipsSinglePodAndGMSFailover(t *testing.T) {
	solo := newGroveMultinodePod("solo-0", "0", 1, 0)
	gmsLdr := newGroveMultinodePod("gms-ldr", "1", 1, 0)
	gmsLdr.Labels[commonconsts.KubeLabelDynamoFailoverEngineGroupMember] = commonconsts.KubeLabelValueTrue
	gmsWkr := newGroveMultinodePod("gms-wkr", "1", 0, 0)
	gmsWkr.Labels[commonconsts.KubeLabelDynamoFailoverEngineGroupMember] = commonconsts.KubeLabelValueTrue

	r, c, _ := newGroveMultinodeRestartTestReconciler(time.Unix(1000, 0), solo, gmsLdr, gmsWkr)
	for _, name := range []string{solo.Name, gmsLdr.Name} {
		_, err := r.Reconcile(context.Background(), ctrl.Request{Name: name, Namespace: cascadeTestNamespace})
		require.NoError(t, err)
	}

	var remaining corev1.PodList
	require.NoError(t, c.List(context.Background(), &remaining, client.InNamespace(cascadeTestNamespace)))
	assert.Len(t, remaining.Items, 3)
}

func TestGroveMultinodeRestart_CooldownThrottlesRepeatedCascades(t *testing.T) {
	leader := newGroveMultinodePod("wkr-0-ldr", "0", 1, 0)
	worker := newGroveMultinodePod("wkr-0-wkr", "0", 0, 0)

	r, c, cur := newGroveMultinodeRestartTestReconciler(time.Unix(1000, 0), leader, worker)
	res, err := r.Reconcile(context.Background(), ctrl.Request{Name: leader.Name, Namespace: cascadeTestNamespace})
	require.NoError(t, err)
	assert.Equal(t, ctrl.Result{}, res)

	// Recreated pods fault again 20s later -> requeued for remaining 40s.
	*cur = cur.Add(20 * time.Second)
	leader2 := newGroveMultinodePod("wkr-0-ldr-2", "0", 1, 0)
	worker2 := newGroveMultinodePod("wkr-0-wkr-2", "0", 0, 0)
	require.NoError(t, c.Create(context.Background(), leader2))
	require.NoError(t, c.Create(context.Background(), worker2))

	res, err = r.Reconcile(context.Background(), ctrl.Request{Name: leader2.Name, Namespace: cascadeTestNamespace})
	require.NoError(t, err)
	assert.Equal(t, 40*time.Second, res.RequeueAfter)

	var remaining corev1.PodList
	require.NoError(t, c.List(context.Background(), &remaining, client.InNamespace(cascadeTestNamespace)))
	assert.Len(t, remaining.Items, 2)

	// After cooldown elapses, cascade succeeds.
	*cur = cur.Add(40 * time.Second)
	res, err = r.Reconcile(context.Background(), ctrl.Request{Name: leader2.Name, Namespace: cascadeTestNamespace})
	require.NoError(t, err)
	assert.Equal(t, ctrl.Result{}, res)

	require.NoError(t, c.List(context.Background(), &remaining, client.InNamespace(cascadeTestNamespace)))
	assert.Empty(t, remaining.Items)
}

func TestGroveMultinodeRestart_PredicateTriggersOnlyOnZeroToNonZero(t *testing.T) {
	pred := groveMultinodeRestartPredicate()
	zero := newGroveMultinodePod("ldr", "0", 0, 0)
	one := newGroveMultinodePod("ldr", "0", 0, 1)
	two := newGroveMultinodePod("ldr", "0", 0, 2)

	assert.False(t, pred.Update(event.UpdateEvent{ObjectOld: zero, ObjectNew: zero}))
	assert.True(t, pred.Update(event.UpdateEvent{ObjectOld: zero, ObjectNew: one}))
	assert.False(t, pred.Update(event.UpdateEvent{ObjectOld: one, ObjectNew: two}))
	assert.True(t, pred.Create(event.CreateEvent{Object: one}))
	assert.False(t, pred.Create(event.CreateEvent{Object: zero}))
}
