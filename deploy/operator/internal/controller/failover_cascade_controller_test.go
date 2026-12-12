/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package controller

import (
	"context"
	"testing"

	commonconsts "github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/labels"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/client-go/tools/events"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"
	"sigs.k8s.io/controller-runtime/pkg/client/interceptor"
)

const (
	cascadeTestNamespace = "test-ns"
	cascadeTestPCSG      = "my-pcsg"
)

func newFailoverPod(name string, phase corev1.PodPhase, replicaIdx, podIdx string) *corev1.Pod {
	return &corev1.Pod{
		Name:      name,
		Namespace: cascadeTestNamespace,
		Labels: map[string]string{
			commonconsts.KubeLabelDynamoFailoverEngineGroupMember: commonconsts.KubeLabelValueTrue,
			groveLabelPCSG:             cascadeTestPCSG,
			groveLabelPCSGReplicaIndex: replicaIdx,
			groveLabelPodIndex:         podIdx,
		},
		Status: corev1.PodStatus{Phase: phase},
	}
}

func newCascadeReconciler(objs ...client.Object) (*failoverCascadeReconciler, client.Client) {
	scheme := runtime.NewScheme()
	_ = corev1.AddToScheme(scheme)

	cb := fake.NewClientBuilder().WithScheme(scheme).WithStatusSubresource(&corev1.Pod{})
	for _, o := range objs {
		cb = cb.WithObjects(o)
	}
	c := cb.Build()

	return &failoverCascadeReconciler{
		Client:   c,
		recorder: events.NewFakeRecorder(16),
	}, c
}

func TestFailoverCascade_FailedPodDeletesEntireGroup(t *testing.T) {

	failedPod := newFailoverPod("ldr-0", corev1.PodFailed, "0", "0")
	sibling1 := newFailoverPod("gms-0-0", corev1.PodRunning, "0", "0")
	sibling2 := newFailoverPod("wkr-1-0", corev1.PodRunning, "0", "0")

	r, c := newCascadeReconciler(failedPod, sibling1, sibling2)

	result, err := r.Reconcile(context.Background(), ctrl.Request{
		Name: "ldr-0", Namespace: cascadeTestNamespace,
	})
	require.NoError(t, err)
	assert.Equal(t, ctrl.Result{}, result)

	var remaining corev1.PodList
	require.NoError(t, c.List(context.Background(), &remaining, client.InNamespace(cascadeTestNamespace)))
	assert.Empty(t, remaining.Items, "all pods in the engine group should be deleted")
}

func TestFailoverCascade_SucceededPodDeletesEntireGroup(t *testing.T) {

	succeededPod := newFailoverPod("ldr-0", corev1.PodSucceeded, "0", "0")
	sibling := newFailoverPod("gms-0-0", corev1.PodRunning, "0", "0")

	r, c := newCascadeReconciler(succeededPod, sibling)

	result, err := r.Reconcile(context.Background(), ctrl.Request{
		Name: "ldr-0", Namespace: cascadeTestNamespace,
	})
	require.NoError(t, err)
	assert.Equal(t, ctrl.Result{}, result)

	var remaining corev1.PodList
	require.NoError(t, c.List(context.Background(), &remaining, client.InNamespace(cascadeTestNamespace)))
	assert.Empty(t, remaining.Items, "succeeded pod should also trigger cascade")
}

func TestFailoverCascade_DifferentGroupUnaffected(t *testing.T) {
	t.Log("Build a failed trigger, exact sibling, and Pods differing in each selector dimension")
	failedPod := newFailoverPod("trigger", corev1.PodFailed, "0", "0")
	sibling := newFailoverPod("sibling", corev1.PodRunning, "0", "0")
	differentPCSG := newFailoverPod("different-pcsg", corev1.PodRunning, "0", "0")
	differentPCSG.Labels[groveLabelPCSG] = "other-pcsg"
	differentReplica := newFailoverPod("different-replica", corev1.PodRunning, "1", "0")
	differentPodIndex := newFailoverPod("different-pod-index", corev1.PodRunning, "0", "1")
	differentMember := newFailoverPod("different-member", corev1.PodRunning, "0", "0")
	differentMember.Labels[commonconsts.KubeLabelDynamoFailoverEngineGroupMember] = "false"
	differentNamespace := newFailoverPod("different-namespace", corev1.PodRunning, "0", "0")
	differentNamespace.Namespace = "other-ns"

	scheme := runtime.NewScheme()
	require.NoError(t, corev1.AddToScheme(scheme))

	var deleteOptions client.DeleteAllOfOptions
	c := fake.NewClientBuilder().
		WithScheme(scheme).
		WithStatusSubresource(&corev1.Pod{}).
		WithObjects(
			failedPod,
			sibling,
			differentPCSG,
			differentReplica,
			differentPodIndex,
			differentMember,
			differentNamespace,
		).
		WithInterceptorFuncs(interceptor.Funcs{
			DeleteAllOf: func(ctx context.Context, c client.WithWatch, obj client.Object, opts ...client.DeleteAllOfOption) error {
				deleteOptions.ApplyOptions(opts)
				return c.DeleteAllOf(ctx, obj, opts...)
			},
		}).
		Build()
	r := &failoverCascadeReconciler{Client: c, recorder: events.NewFakeRecorder(16)}

	t.Log("Reconcile the failed trigger and capture the destructive delete options")
	_, err := r.Reconcile(context.Background(), ctrl.Request{
		NamespacedName: client.ObjectKeyFromObject(failedPod),
	})
	require.NoError(t, err)

	t.Log("Verify the delete is namespace-scoped and uses zero grace")
	assert.Equal(t, cascadeTestNamespace, deleteOptions.Namespace)
	assert.True(t, deleteOptions.LabelSelector.Matches(labels.Set(failedPod.Labels)))
	assert.True(t, deleteOptions.LabelSelector.Matches(labels.Set(sibling.Labels)))
	require.NotNil(t, deleteOptions.GracePeriodSeconds)
	assert.Zero(t, *deleteOptions.GracePeriodSeconds)

	t.Log("Verify only the exact engine group was deleted")
	require.True(t, apierrors.IsNotFound(c.Get(context.Background(), client.ObjectKeyFromObject(failedPod), &corev1.Pod{})))
	require.True(t, apierrors.IsNotFound(c.Get(context.Background(), client.ObjectKeyFromObject(sibling), &corev1.Pod{})))
	for _, pod := range []*corev1.Pod{
		differentPCSG,
		differentReplica,
		differentPodIndex,
		differentMember,
		differentNamespace,
	} {
		require.NoError(t, c.Get(context.Background(), client.ObjectKeyFromObject(pod), &corev1.Pod{}))
	}
}

func TestFailoverCascade_MultipleFailedPodsAllDeleted(t *testing.T) {

	failedPod := newFailoverPod("ldr-0", corev1.PodFailed, "0", "0")
	alsoFailed := newFailoverPod("wkr-1-0", corev1.PodFailed, "0", "0")
	running := newFailoverPod("gms-0-0", corev1.PodRunning, "0", "0")

	r, c := newCascadeReconciler(failedPod, alsoFailed, running)

	_, err := r.Reconcile(context.Background(), ctrl.Request{
		Name: "ldr-0", Namespace: cascadeTestNamespace,
	})
	require.NoError(t, err)

	var remaining corev1.PodList
	require.NoError(t, c.List(context.Background(), &remaining, client.InNamespace(cascadeTestNamespace)))
	assert.Empty(t, remaining.Items, "all pods in the engine group should be deleted")
}

func TestFailoverCascade_MaxLostMembers(t *testing.T) {
	tests := []struct {
		name          string
		maxLost       string
		failedMembers int
		wantErr       bool
		wantRemaining int
	}{
		{name: "one lost member within a tolerance of one keeps the group", maxLost: "1", failedMembers: 1, wantRemaining: 4},
		{name: "two lost members within a tolerance of two keep the group", maxLost: "2", failedMembers: 2, wantRemaining: 4},
		{name: "two lost members beyond a tolerance of one delete the group", maxLost: "1", failedMembers: 2, wantRemaining: 0},
		{name: "an explicit tolerance of zero deletes the group", maxLost: "0", failedMembers: 1, wantRemaining: 0},
		{name: "an invalid tolerance is an error and deletes nothing", maxLost: "many", failedMembers: 1, wantErr: true, wantRemaining: 4},
		{name: "a negative tolerance is an error and deletes nothing", maxLost: "-1", failedMembers: 1, wantErr: true, wantRemaining: 4},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Log("Build a four-member engine group that carries the tolerance, with the first members failed")
			members := make([]client.Object, 0, 4)
			for i, name := range []string{"ldr-0", "wkr-1-0", "wkr-2-0", "wkr-3-0"} {
				phase := corev1.PodRunning
				if i < tt.failedMembers {
					phase = corev1.PodFailed
				}
				member := newFailoverPod(name, phase, "0", "0")
				member.Annotations = map[string]string{
					commonconsts.KubeAnnotationDynamoFailoverMaxLostMembers: tt.maxLost,
				}
				members = append(members, member)
			}
			r, c := newCascadeReconciler(members...)

			t.Log("Reconcile the member that failed last")
			_, err := r.Reconcile(context.Background(), ctrl.Request{
				NamespacedName: client.ObjectKeyFromObject(members[tt.failedMembers-1]),
			})
			if tt.wantErr {
				require.Error(t, err)
			} else {
				require.NoError(t, err)
			}

			t.Log("Verify the group is kept or deleted as a whole")
			var remaining corev1.PodList
			require.NoError(t, c.List(context.Background(), &remaining, client.InNamespace(cascadeTestNamespace)))
			assert.Len(t, remaining.Items, tt.wantRemaining)
		})
	}
}

func TestFailoverCascade_MaxLostMembersCountsOnlyOwnGroup(t *testing.T) {
	t.Log("Build a group with one failed member next to failed members of another engine and another replica")
	annotations := map[string]string{commonconsts.KubeAnnotationDynamoFailoverMaxLostMembers: "1"}
	failedPod := newFailoverPod("ldr-0", corev1.PodFailed, "0", "0")
	failedPod.Annotations = annotations
	sibling := newFailoverPod("wkr-1-0", corev1.PodRunning, "0", "0")
	sibling.Annotations = annotations
	otherEngine := newFailoverPod("ldr-1", corev1.PodFailed, "0", "1")
	otherEngine.Annotations = annotations
	otherReplica := newFailoverPod("ldr-r1-0", corev1.PodFailed, "1", "0")
	otherReplica.Annotations = annotations
	r, c := newCascadeReconciler(failedPod, sibling, otherEngine, otherReplica)

	t.Log("Reconcile the failed member")
	_, err := r.Reconcile(context.Background(), ctrl.Request{
		NamespacedName: client.ObjectKeyFromObject(failedPod),
	})
	require.NoError(t, err)

	t.Log("Verify failed pods of other groups did not count against this group")
	var remaining corev1.PodList
	require.NoError(t, c.List(context.Background(), &remaining, client.InNamespace(cascadeTestNamespace)))
	assert.Len(t, remaining.Items, 4)
}

func TestFailoverCascade_PodWithoutLabelIgnored(t *testing.T) {

	unlabeled := &corev1.Pod{
		Name:      "random-pod",
		Namespace: cascadeTestNamespace,
		Status:    corev1.PodStatus{Phase: corev1.PodFailed},
	}

	r, _ := newCascadeReconciler(unlabeled)

	result, err := r.Reconcile(context.Background(), ctrl.Request{
		Name: "random-pod", Namespace: cascadeTestNamespace,
	})
	require.NoError(t, err)
	assert.Equal(t, ctrl.Result{}, result)
}

func TestFailoverCascade_NonFailedPodIsNoop(t *testing.T) {

	runningPod := newFailoverPod("ldr-0", corev1.PodRunning, "0", "0")
	sibling := newFailoverPod("gms-0-0", corev1.PodRunning, "0", "0")

	r, c := newCascadeReconciler(runningPod, sibling)

	_, err := r.Reconcile(context.Background(), ctrl.Request{
		Name: "ldr-0", Namespace: cascadeTestNamespace,
	})
	require.NoError(t, err)

	var remaining corev1.PodList
	require.NoError(t, c.List(context.Background(), &remaining, client.InNamespace(cascadeTestNamespace)))
	assert.Len(t, remaining.Items, 2, "running pod should not trigger cascade")
}

func TestFailoverCascade_NotFoundPodIsNoop(t *testing.T) {
	r, _ := newCascadeReconciler()

	result, err := r.Reconcile(context.Background(), ctrl.Request{
		Name: "gone", Namespace: cascadeTestNamespace,
	})
	require.NoError(t, err)
	assert.Equal(t, ctrl.Result{}, result)
}

func TestFailoverCascade_MissingGroveLabelsIsNoop(t *testing.T) {

	pod := &corev1.Pod{
		Name:      "partial-labels",
		Namespace: cascadeTestNamespace,
		Labels: map[string]string{
			commonconsts.KubeLabelDynamoFailoverEngineGroupMember: commonconsts.KubeLabelValueTrue,
			groveLabelPCSG: cascadeTestPCSG,
		},
		Status: corev1.PodStatus{Phase: corev1.PodFailed},
	}

	r, _ := newCascadeReconciler(pod)

	result, err := r.Reconcile(context.Background(), ctrl.Request{
		Name: "partial-labels", Namespace: cascadeTestNamespace,
	})
	require.NoError(t, err)
	assert.Equal(t, ctrl.Result{}, result)
}

func TestFailoverCascade_DifferentPCSGReplicaUnaffected(t *testing.T) {

	failedPod := newFailoverPod("ldr-0", corev1.PodFailed, "0", "0")
	differentReplica := newFailoverPod("ldr-r1-0", corev1.PodRunning, "1", "0")

	r, c := newCascadeReconciler(failedPod, differentReplica)

	_, err := r.Reconcile(context.Background(), ctrl.Request{
		Name: "ldr-0", Namespace: cascadeTestNamespace,
	})
	require.NoError(t, err)

	var remaining corev1.PodList
	require.NoError(t, c.List(context.Background(), &remaining, client.InNamespace(cascadeTestNamespace)))
	assert.Len(t, remaining.Items, 1, "only the different PCSG replica pod should remain")
	assert.Equal(t, "ldr-r1-0", remaining.Items[0].Name)
}

func TestFailoverCascade_DeletingPodIsSkipped(t *testing.T) {

	now := metav1.Now()

	failedPod := newFailoverPod("ldr-0", corev1.PodFailed, "0", "0")
	failedPod.DeletionTimestamp = &now
	failedPod.DeletionGracePeriodSeconds = new(int64(0))
	failedPod.Finalizers = []string{"test-finalizer"}
	sibling := newFailoverPod("gms-0-0", corev1.PodRunning, "0", "0")

	r, c := newCascadeReconciler(failedPod, sibling)

	result, err := r.Reconcile(context.Background(), ctrl.Request{
		Name: "ldr-0", Namespace: cascadeTestNamespace,
	})
	require.NoError(t, err)
	assert.Equal(t, ctrl.Result{}, result)

	var remaining corev1.PodList
	require.NoError(t, c.List(context.Background(), &remaining, client.InNamespace(cascadeTestNamespace)))
	assert.Len(t, remaining.Items, 2, "already-deleting pod should not trigger a cascade")
}

func TestFailoverCascade_ConcurrentReconcileIsIdempotent(t *testing.T) {

	pod1 := newFailoverPod("ldr-0", corev1.PodFailed, "0", "0")
	pod2 := newFailoverPod("wkr-1-0", corev1.PodFailed, "0", "0")

	r, c := newCascadeReconciler(pod1, pod2)

	_, err := r.Reconcile(context.Background(), ctrl.Request{
		Name: "ldr-0", Namespace: cascadeTestNamespace,
	})
	require.NoError(t, err)

	// Second reconcile for the other pod — it's already gone (NotFound).
	_, err = r.Reconcile(context.Background(), ctrl.Request{
		Name: "wkr-1-0", Namespace: cascadeTestNamespace,
	})
	require.NoError(t, err)

	var remaining corev1.PodList
	require.NoError(t, c.List(context.Background(), &remaining, client.InNamespace(cascadeTestNamespace)))
	assert.Empty(t, remaining.Items)
}
