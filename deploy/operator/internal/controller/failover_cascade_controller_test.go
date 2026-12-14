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
	"errors"
	"sync/atomic"
	"testing"

	nvidiacomv1beta1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	commonconsts "github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	grovev1alpha1 "github.com/ai-dynamo/grove/operator/api/core/v1alpha1"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/tools/events"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"
	"sigs.k8s.io/controller-runtime/pkg/client/interceptor"
)

const (
	cascadeTestNamespace = "test-ns"
	cascadeTestPCSG      = "my-pcsg"
	cascadeTestPCSGUID   = "my-pcsg-uid"
)

// newCascadeClique builds a PodClique for one scaling-group replica, owned by
// the scaling group with the given UID.
func newCascadeClique(name, replicaIdx string, pcsgUID types.UID) *grovev1alpha1.PodClique {
	return &grovev1alpha1.PodClique{
		Name: name, Namespace: cascadeTestNamespace, UID: types.UID(name + "-uid"),
		Labels: map[string]string{
			commonconsts.KubeLabelDynamoComponent: "worker",
			groveLabelPCSGReplicaIndex:            replicaIdx,
		},
		OwnerReferences: groveOwner(grovev1alpha1.SchemeGroupVersion.String(), "PodCliqueScalingGroup", cascadeTestPCSG, pcsgUID),
	}
}

// newCascadeGroveChain builds the DGD -> PodCliqueSet -> PodCliqueScalingGroup
// chain and one PodClique per replica ("pclq-0", "pclq-1") that owns the Pods
// newFailoverPod creates.
func newCascadeGroveChain() []client.Object {
	dgd := &nvidiacomv1beta1.DynamoGraphDeployment{Name: "dgd", Namespace: cascadeTestNamespace, UID: "dgd-uid"}
	pcs := &grovev1alpha1.PodCliqueSet{
		Name: "dgd-0", Namespace: cascadeTestNamespace, UID: "pcs-uid",
		OwnerReferences: groveOwner(nvidiacomv1beta1.GroupVersion.String(), "DynamoGraphDeployment", dgd.Name, dgd.UID),
	}
	pcsg := &grovev1alpha1.PodCliqueScalingGroup{
		Name: cascadeTestPCSG, Namespace: cascadeTestNamespace, UID: cascadeTestPCSGUID,
		OwnerReferences: groveOwner(grovev1alpha1.SchemeGroupVersion.String(), "PodCliqueSet", pcs.Name, pcs.UID),
	}
	return []client.Object{
		dgd, pcs, pcsg,
		newCascadeClique("pclq-0", "0", cascadeTestPCSGUID),
		newCascadeClique("pclq-1", "1", cascadeTestPCSGUID),
	}
}

// newFailoverPod builds a failover member Pod owned by the PodClique of its
// replica ("pclq-<replicaIdx>").
func newFailoverPod(name string, phase corev1.PodPhase, replicaIdx, podIdx string) *corev1.Pod {
	clique := "pclq-" + replicaIdx
	return &corev1.Pod{
		Name:            name,
		Namespace:       cascadeTestNamespace,
		UID:             types.UID(name + "-uid"),
		OwnerReferences: groveOwner(grovev1alpha1.SchemeGroupVersion.String(), "PodClique", clique, types.UID(clique+"-uid")),
		Labels: map[string]string{
			commonconsts.KubeLabelDynamoFailoverEngineGroupMember: commonconsts.KubeLabelValueTrue,
			groveLabelPCSG:             cascadeTestPCSG,
			groveLabelPCSGReplicaIndex: replicaIdx,
			groveLabelPodIndex:         podIdx,
		},
		Status: corev1.PodStatus{Phase: phase},
	}
}

func newCascadeTestClient(fns interceptor.Funcs, objs ...client.Object) client.Client {
	scheme := runtime.NewScheme()
	_ = corev1.AddToScheme(scheme)
	_ = nvidiacomv1beta1.AddToScheme(scheme)
	_ = grovev1alpha1.AddToScheme(scheme)

	return fake.NewClientBuilder().
		WithScheme(scheme).
		WithStatusSubresource(&corev1.Pod{}).
		WithObjects(newCascadeGroveChain()...).
		WithObjects(objs...).
		WithInterceptorFuncs(fns).
		Build()
}

func newCascadeReconciler(objs ...client.Object) (*failoverCascadeReconciler, client.Client) {
	c := newCascadeTestClient(interceptor.Funcs{}, objs...)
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

	t.Log("Build Pods that match all four labels but fail one ownership check")
	unowned := newFailoverPod("unowned-copied-labels", corev1.PodRunning, "0", "0")
	unowned.OwnerReferences = nil
	foreignClique := newCascadeClique("pclq-foreign", "0", "foreign-pcsg-uid")
	foreignPCSG := newFailoverPod("foreign-pcsg-uid", corev1.PodRunning, "0", "0")
	foreignPCSG.OwnerReferences = groveOwner(grovev1alpha1.SchemeGroupVersion.String(), "PodClique", foreignClique.Name, foreignClique.UID)
	otherReplicaClique := newCascadeClique("pclq-mislabeled", "1", cascadeTestPCSGUID)
	cliqueReplicaMismatch := newFailoverPod("clique-replica-mismatch", corev1.PodRunning, "0", "0")
	cliqueReplicaMismatch.OwnerReferences = groveOwner(grovev1alpha1.SchemeGroupVersion.String(), "PodClique", otherReplicaClique.Name, otherReplicaClique.UID)

	deleteUIDs := map[string]types.UID{}
	c := newCascadeTestClient(interceptor.Funcs{
		Delete: func(ctx context.Context, c client.WithWatch, obj client.Object, opts ...client.DeleteOption) error {
			var deleteOptions client.DeleteOptions
			deleteOptions.ApplyOptions(opts)
			require.NotNil(t, deleteOptions.Preconditions)
			require.NotNil(t, deleteOptions.Preconditions.UID)
			require.NotNil(t, deleteOptions.GracePeriodSeconds)
			assert.Zero(t, *deleteOptions.GracePeriodSeconds)
			assert.Equal(t, cascadeTestNamespace, obj.GetNamespace())
			deleteUIDs[obj.GetName()] = *deleteOptions.Preconditions.UID
			return c.Delete(ctx, obj, opts...)
		},
	},
		failedPod,
		sibling,
		differentPCSG,
		differentReplica,
		differentPodIndex,
		differentMember,
		differentNamespace,
		unowned,
		foreignClique,
		foreignPCSG,
		otherReplicaClique,
		cliqueReplicaMismatch,
	)
	r := &failoverCascadeReconciler{Client: c, recorder: events.NewFakeRecorder(16)}

	t.Log("Reconcile the failed trigger and capture every destructive delete")
	_, err := r.Reconcile(context.Background(), ctrl.Request{
		NamespacedName: client.ObjectKeyFromObject(failedPod),
	})
	require.NoError(t, err)

	t.Log("Verify each delete is namespace-scoped, zero-grace, and pinned to the Pod UID")
	assert.Equal(t, map[string]types.UID{
		failedPod.Name: failedPod.UID,
		sibling.Name:   sibling.UID,
	}, deleteUIDs)

	t.Log("Verify only the exact engine group was deleted")
	require.True(t, apierrors.IsNotFound(c.Get(context.Background(), client.ObjectKeyFromObject(failedPod), &corev1.Pod{})))
	require.True(t, apierrors.IsNotFound(c.Get(context.Background(), client.ObjectKeyFromObject(sibling), &corev1.Pod{})))
	for _, pod := range []*corev1.Pod{
		differentPCSG,
		differentReplica,
		differentPodIndex,
		differentMember,
		differentNamespace,
		unowned,
		foreignPCSG,
		cliqueReplicaMismatch,
	} {
		require.NoError(t, c.Get(context.Background(), client.ObjectKeyFromObject(pod), &corev1.Pod{}), pod.Name)
	}
}

func TestFailoverCascade_UnverifiedTriggerIsNoop(t *testing.T) {
	for _, tc := range []struct {
		name       string
		ownerRefs  []metav1.OwnerReference
		extraOwner client.Object
	}{
		{name: "unowned Pod with copied labels"},
		{
			name:       "owned by a clique of another scaling group UID",
			ownerRefs:  groveOwner(grovev1alpha1.SchemeGroupVersion.String(), "PodClique", "pclq-foreign", "pclq-foreign-uid"),
			extraOwner: newCascadeClique("pclq-foreign", "0", "foreign-pcsg-uid"),
		},
		{
			name:      "owned by the clique of another replica",
			ownerRefs: groveOwner(grovev1alpha1.SchemeGroupVersion.String(), "PodClique", "pclq-1", "pclq-1-uid"),
		},
		{
			name:      "owner reference UID does not match the clique",
			ownerRefs: groveOwner(grovev1alpha1.SchemeGroupVersion.String(), "PodClique", "pclq-0", "stale-uid"),
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Log("Build a failed impostor with copied replica-0 labels next to a healthy owned group")
			impostor := newFailoverPod("impostor", corev1.PodFailed, "0", "0")
			impostor.OwnerReferences = tc.ownerRefs
			objs := []client.Object{
				impostor,
				newFailoverPod("ldr-0", corev1.PodRunning, "0", "0"),
				newFailoverPod("wkr-1-0", corev1.PodRunning, "0", "0"),
			}
			if tc.extraOwner != nil {
				objs = append(objs, tc.extraOwner)
			}
			r, c := newCascadeReconciler(objs...)

			t.Log("Reconcile the impostor")
			result, err := r.Reconcile(context.Background(), ctrl.Request{Name: "impostor", Namespace: cascadeTestNamespace})
			require.NoError(t, err)
			assert.Equal(t, ctrl.Result{}, result)

			t.Log("Verify no Pod was deleted")
			var remaining corev1.PodList
			require.NoError(t, c.List(context.Background(), &remaining, client.InNamespace(cascadeTestNamespace)))
			assert.Len(t, remaining.Items, 3)
		})
	}
}

func TestFailoverCascade_PartialDeleteRetriesSpareReplacement(t *testing.T) {
	t.Log("Build a failed trigger and two peers, and deny the second peer's delete once")
	trigger := newFailoverPod("ldr-0", corev1.PodFailed, "0", "0")
	peerA := newFailoverPod("a-wkr-0", corev1.PodRunning, "0", "0")
	peerB := newFailoverPod("b-wkr-0", corev1.PodRunning, "0", "0")
	var blockPeerB atomic.Bool
	blockPeerB.Store(true)
	var deleteUIDs []types.UID
	c := newCascadeTestClient(interceptor.Funcs{
		Delete: func(ctx context.Context, cl client.WithWatch, obj client.Object, opts ...client.DeleteOption) error {
			var deleteOptions client.DeleteOptions
			deleteOptions.ApplyOptions(opts)
			require.NotNil(t, deleteOptions.Preconditions)
			deleteUIDs = append(deleteUIDs, *deleteOptions.Preconditions.UID)
			if obj.GetName() == peerB.Name && blockPeerB.Load() {
				return errors.New("admission denied peer delete")
			}
			return cl.Delete(ctx, obj, opts...)
		},
	}, trigger, peerA, peerB)
	r := &failoverCascadeReconciler{Client: c, recorder: events.NewFakeRecorder(16)}

	t.Log("First reconcile deletes peer A, fails on peer B, and keeps the trigger")
	_, err := r.Reconcile(context.Background(), ctrl.Request{Name: trigger.Name, Namespace: cascadeTestNamespace})
	require.Error(t, err)
	assert.Equal(t, []string{"b-wkr-0", "ldr-0"}, remainingPodNames(t, c, cascadeTestNamespace))

	t.Log("Grove creates a replacement for peer A with the same labels and owner clique")
	replacement := newFailoverPod("a-wkr-0-new", corev1.PodRunning, "0", "0")
	require.NoError(t, c.Create(context.Background(), replacement))

	t.Log("Retry deletes only the frozen originals")
	blockPeerB.Store(false)
	_, err = r.Reconcile(context.Background(), ctrl.Request{Name: trigger.Name, Namespace: cascadeTestNamespace})
	require.NoError(t, err)
	assert.Equal(t, []string{"a-wkr-0-new"}, remainingPodNames(t, c, cascadeTestNamespace))
	assert.Equal(t, []types.UID{peerA.UID, peerB.UID, peerB.UID, trigger.UID}, deleteUIDs)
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
