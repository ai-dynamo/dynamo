/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package controller

import (
	"context"
	"errors"
	"slices"
	"sync/atomic"
	"testing"
	"time"

	nvidiacomv1beta1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	commonconsts "github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	podcontroller "github.com/ai-dynamo/dynamo/deploy/operator/internal/controller/pods"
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

func groveOwner(apiVersion, kind, name string, uid types.UID) []metav1.OwnerReference {
	return []metav1.OwnerReference{{
		APIVersion: apiVersion, Kind: kind, Name: name, UID: uid, Controller: new(true),
	}}
}

func newGroveRestartFixture(optIn string, components []nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec, triggerAge time.Duration, comp string) ([]client.Object, *grovev1alpha1.PodClique) {
	dgd := &nvidiacomv1beta1.DynamoGraphDeployment{
		Name: "dgd-a", Namespace: "ns", UID: "dgd-uid",
		Annotations: map[string]string{commonconsts.KubeAnnotationGroveRecreateGroupOnPodRestart: optIn},
		Spec:        nvidiacomv1beta1.DynamoGraphDeploymentSpec{Components: components},
	}
	pcs := &grovev1alpha1.PodCliqueSet{
		Name: "dgd-a-0", Namespace: "ns", UID: "pcs-uid",
		OwnerReferences: groveOwner(nvidiacomv1beta1.GroupVersion.String(), "DynamoGraphDeployment", dgd.Name, dgd.UID),
	}
	pcsg := &grovev1alpha1.PodCliqueScalingGroup{
		Name: "dgd-a-0-" + comp, Namespace: "ns", UID: "pcsg-uid",
		OwnerReferences: groveOwner(grovev1alpha1.SchemeGroupVersion.String(), "PodCliqueSet", pcs.Name, pcs.UID),
	}
	clique := func(name string, uid types.UID, replica string) *grovev1alpha1.PodClique {
		return &grovev1alpha1.PodClique{
			Name: name, Namespace: "ns", UID: uid,
			Labels:          map[string]string{commonconsts.KubeLabelDynamoComponent: comp, groveLabelPCSGReplicaIndex: replica},
			OwnerReferences: groveOwner(grovev1alpha1.SchemeGroupVersion.String(), "PodCliqueScalingGroup", pcsg.Name, pcsg.UID),
		}
	}
	c0Ldr, c0Wkr, c1Ldr := clique("pclq-0-ldr", "c0-ldr-uid", "0"), clique("pclq-0-wkr", "c0-wkr-uid", "0"), clique("pclq-1-ldr", "c1-ldr-uid", "1")
	podLabels := func(replica string) map[string]string {
		return map[string]string{
			commonconsts.KubeLabelDynamoGraphDeploymentName: dgd.Name,
			commonconsts.KubeLabelDynamoComponent:           comp,
			groveLabelPCSG:                                  pcsg.Name,
			groveLabelPCSGReplicaIndex:                      replica,
		}
	}
	ownedPod := func(name string, uid types.UID, c *grovev1alpha1.PodClique, replica string, age time.Duration, restarts int32) *corev1.Pod {
		return &corev1.Pod{
			Name: name, Namespace: "ns", UID: uid,
			CreationTimestamp: metav1.NewTime(time.Now().Add(-age)),
			OwnerReferences:   groveOwner(grovev1alpha1.SchemeGroupVersion.String(), "PodClique", c.Name, c.UID),
			Labels:            podLabels(replica),
			Status:            corev1.PodStatus{ContainerStatuses: []corev1.ContainerStatus{{Name: "main", RestartCount: restarts}}},
		}
	}
	spoofed := &corev1.Pod{
		Name: "spoofed-0", Namespace: "ns", UID: "spoofed-uid",
		CreationTimestamp: metav1.NewTime(time.Now().Add(-time.Hour)),
		Labels:            podLabels("0"),
		Status:            corev1.PodStatus{ContainerStatuses: []corev1.ContainerStatus{{Name: "main", RestartCount: 2}}},
	}
	frontend := &corev1.Pod{
		Name: "frontend", Namespace: "ns", UID: "frontend-uid",
		Labels: map[string]string{commonconsts.KubeLabelDynamoGraphDeploymentName: dgd.Name, commonconsts.KubeLabelDynamoComponent: "frontend"},
	}
	return []client.Object{
		dgd, pcs, pcsg, c0Ldr, c0Wkr, c1Ldr,
		ownedPod("wkr-0-ldr", "ldr-uid-1", c0Ldr, "0", triggerAge, 1),
		ownedPod("wkr-0-wkr", "wkr-uid-1", c0Wkr, "0", time.Hour, 0),
		ownedPod("wkr-1-ldr", "r1-uid-1", c1Ldr, "1", time.Hour, 0),
		spoofed, frontend,
	}, c0Wkr
}

func newGroveRestartTestClient(t *testing.T, objs []client.Object, fns interceptor.Funcs) (client.Client, *groveMultinodeRestartReconciler) {
	t.Helper()
	scheme := runtime.NewScheme()
	require.NoError(t, corev1.AddToScheme(scheme))
	require.NoError(t, nvidiacomv1beta1.AddToScheme(scheme))
	require.NoError(t, grovev1alpha1.AddToScheme(scheme))
	c := fake.NewClientBuilder().
		WithScheme(scheme).
		WithIndex(&corev1.Pod{}, podcontroller.ComponentIndex, podcontroller.ComponentIndexValues).
		WithObjects(objs...).
		WithInterceptorFuncs(fns).
		Build()
	return c, &groveMultinodeRestartReconciler{Client: c, recorder: events.NewFakeRecorder(4)}
}

func remainingPodNames(t *testing.T, c client.Client, namespace string) []string {
	t.Helper()
	var list corev1.PodList
	require.NoError(t, c.List(t.Context(), &list, client.InNamespace(namespace)))
	names := make([]string, 0, len(list.Items))
	for i := range list.Items {
		names = append(names, list.Items[i].Name)
	}
	slices.Sort(names)
	return names
}

func TestGroveMultinodeRestart_RecreatesOnlyOptedInReplica(t *testing.T) {
	multinode := nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{
		ComponentName: "worker", Multinode: &nvidiacomv1beta1.MultinodeSpec{NodeCount: 2},
	}
	failover := multinode
	failover.Experimental = &nvidiacomv1beta1.ExperimentalSpec{
		Failover: &nvidiacomv1beta1.FailoverSpec{Mode: nvidiacomv1beta1.GMSModeIntraPod},
	}
	forcedSingle := nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{
		ComponentName: "single-forced",
		Experimental:  &nvidiacomv1beta1.ExperimentalSpec{Grove: &nvidiacomv1beta1.GroveSpec{ForceScalingGroup: new(true)}},
	}
	allPods := []string{"frontend", "spoofed-0", "wkr-0-ldr", "wkr-0-wkr", "wkr-1-ldr"}

	for _, tc := range []struct {
		name, optIn, comp, trigger string
		components                 []nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec
		triggerAge                 time.Duration
		wantRequeue                bool
		wantRemaining              []string
	}{
		{"opted in deletes only owned replica 0", "true", "worker", "wkr-0-ldr", []nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{multinode}, time.Hour, false, []string{"frontend", "spoofed-0", "wkr-1-ldr"}},
		{"spoofed unowned trigger ignored", "true", "worker", "spoofed-0", []nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{multinode}, time.Hour, false, allPods},
		{"not opted in", "", "worker", "wkr-0-ldr", []nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{multinode}, time.Hour, false, allPods},
		{"single-node forceScalingGroup skipped", "true", "single-forced", "wkr-0-ldr", []nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{multinode, forcedSingle}, time.Hour, false, allPods},
		{"ineligible failover component skipped", "true", "worker", "wkr-0-ldr", []nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{failover}, time.Hour, false, allPods},
		{"within cooldown requeues", "true", "worker", "wkr-0-ldr", []nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{multinode}, time.Second, true, allPods},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Log("Reconcile trigger Pod against verified Grove ownership chain")
			objs, _ := newGroveRestartFixture(tc.optIn, tc.components, tc.triggerAge, tc.comp)
			c, r := newGroveRestartTestClient(t, objs, interceptor.Funcs{})
			res, err := r.Reconcile(t.Context(), ctrl.Request{Namespace: "ns", Name: tc.trigger})
			require.NoError(t, err)
			assert.Equal(t, tc.wantRequeue, res.RequeueAfter > 0)
			assert.Equal(t, tc.wantRemaining, remainingPodNames(t, c, "ns"))
		})
	}
}

func TestGroveMultinodeRestart_PartialDeleteRetries(t *testing.T) {
	multinode := []nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{{
		ComponentName: "worker", Multinode: &nvidiacomv1beta1.MultinodeSpec{NodeCount: 2},
	}}

	t.Run("follower blocked keeps leader alive for retry", func(t *testing.T) {
		t.Log("Deny follower deletion on first reconcile, then lift denial and retry leader")
		objs, _ := newGroveRestartFixture("true", multinode, time.Hour, "worker")
		var blockFollower atomic.Bool
		blockFollower.Store(true)
		var deleteUIDs []types.UID
		c, r := newGroveRestartTestClient(t, objs, interceptor.Funcs{
			Delete: func(ctx context.Context, cl client.WithWatch, obj client.Object, opts ...client.DeleteOption) error {
				var delOpts client.DeleteOptions
				delOpts.ApplyOptions(opts)
				require.NotNil(t, delOpts.Preconditions)
				deleteUIDs = append(deleteUIDs, *delOpts.Preconditions.UID)
				if obj.GetName() == "wkr-0-wkr" && blockFollower.Load() {
					return errors.New("admission denied follower delete")
				}
				return cl.Delete(ctx, obj, opts...)
			},
		})
		_, err := r.Reconcile(t.Context(), ctrl.Request{Namespace: "ns", Name: "wkr-0-ldr"})
		require.Error(t, err)
		assert.Equal(t, []string{"frontend", "spoofed-0", "wkr-0-ldr", "wkr-0-wkr", "wkr-1-ldr"}, remainingPodNames(t, c, "ns"))

		blockFollower.Store(false)
		_, err = r.Reconcile(t.Context(), ctrl.Request{Namespace: "ns", Name: "wkr-0-ldr"})
		require.NoError(t, err)
		assert.Equal(t, []string{"frontend", "spoofed-0", "wkr-1-ldr"}, remainingPodNames(t, c, "ns"))
		assert.Equal(t, []types.UID{"wkr-uid-1", "wkr-uid-1", "ldr-uid-1"}, deleteUIDs)
	})

	t.Run("leader blocked spares replacement follower on retry", func(t *testing.T) {
		t.Log("Allow follower delete, deny leader delete, create replacement follower, then retry leader")
		objs, c0Wkr := newGroveRestartFixture("true", multinode, time.Hour, "worker")
		var blockLeader atomic.Bool
		blockLeader.Store(true)
		var deletedNames []string
		c, r := newGroveRestartTestClient(t, objs, interceptor.Funcs{
			Delete: func(ctx context.Context, cl client.WithWatch, obj client.Object, opts ...client.DeleteOption) error {
				var delOpts client.DeleteOptions
				delOpts.ApplyOptions(opts)
				require.NotNil(t, delOpts.Preconditions)
				if obj.GetName() == "wkr-0-ldr" && blockLeader.Load() {
					return errors.New("admission denied leader delete")
				}
				deletedNames = append(deletedNames, obj.GetName())
				return cl.Delete(ctx, obj, opts...)
			},
		})
		_, err := r.Reconcile(t.Context(), ctrl.Request{Namespace: "ns", Name: "wkr-0-ldr"})
		require.Error(t, err)
		assert.Equal(t, []string{"frontend", "spoofed-0", "wkr-0-ldr", "wkr-1-ldr"}, remainingPodNames(t, c, "ns"))

		require.NoError(t, c.Create(t.Context(), &corev1.Pod{
			Name: "wkr-0-wkr-new", Namespace: "ns", UID: "wkr-uid-2",
			CreationTimestamp: metav1.NewTime(time.Now().Add(-time.Second)),
			OwnerReferences:   groveOwner(grovev1alpha1.SchemeGroupVersion.String(), "PodClique", c0Wkr.Name, c0Wkr.UID),
			Labels: map[string]string{
				commonconsts.KubeLabelDynamoGraphDeploymentName: "dgd-a",
				commonconsts.KubeLabelDynamoComponent:           "worker",
				groveLabelPCSG:                                  "dgd-a-0-worker",
				groveLabelPCSGReplicaIndex:                      "0",
			},
		}))

		blockLeader.Store(false)
		_, err = r.Reconcile(t.Context(), ctrl.Request{Namespace: "ns", Name: "wkr-0-ldr"})
		require.NoError(t, err)
		assert.Equal(t, []string{"frontend", "spoofed-0", "wkr-0-wkr-new", "wkr-1-ldr"}, remainingPodNames(t, c, "ns"))
		assert.Equal(t, []string{"wkr-0-wkr", "wkr-0-ldr"}, deletedNames)
	})
}

func TestGroveMultinodeRestart_MissingOwnerRequeues(t *testing.T) {
	for _, tc := range []struct {
		name, kind, ownerName string
	}{
		{"trigger clique", "PodClique", "pclq-0-ldr"},
		{"scaling group", "PodCliqueScalingGroup", "dgd-a-0-worker"},
		{"clique set", "PodCliqueSet", "dgd-a-0"},
		{"deployment", "DynamoGraphDeployment", "dgd-a"},
		{"peer clique", "PodClique", "pclq-0-wkr"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Log("Build an opted-in group with one restarted trigger")
			components := []nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{{
				ComponentName: "worker", Multinode: &nvidiacomv1beta1.MultinodeSpec{NodeCount: 2},
			}}
			objs, _ := newGroveRestartFixture("true", components, time.Hour, "worker")
			c, r := newGroveRestartTestClient(t, objs, interceptor.Funcs{})
			req := ctrl.Request{Namespace: "ns", Name: "wkr-0-ldr"}

			t.Log("Hide one owner to model a resource that has not reached the cache")
			var owner client.Object
			switch tc.kind {
			case "PodClique":
				owner = &grovev1alpha1.PodClique{}
			case "PodCliqueScalingGroup":
				owner = &grovev1alpha1.PodCliqueScalingGroup{}
			case "PodCliqueSet":
				owner = &grovev1alpha1.PodCliqueSet{}
			case "DynamoGraphDeployment":
				owner = &nvidiacomv1beta1.DynamoGraphDeployment{}
			}
			require.NoError(t, c.Get(t.Context(), types.NamespacedName{Namespace: "ns", Name: tc.ownerName}, owner))
			assert.Empty(t, r.enqueuePendingOwnerPods(t.Context(), owner), "historical restart counts do not queue healthy groups")
			require.NoError(t, c.Delete(t.Context(), owner))
			result, err := r.Reconcile(t.Context(), req)
			require.NoError(t, err)
			assert.Positive(t, result.RequeueAfter)
			assert.Equal(t, []string{"frontend", "spoofed-0", "wkr-0-ldr", "wkr-0-wkr", "wkr-1-ldr"}, remainingPodNames(t, c, "ns"))
			_, frozen := r.pending.lookup(req.NamespacedName)
			assert.False(t, frozen, "no deletion starts before every owner is verified")
			assert.Equal(t, []ctrl.Request{req}, r.enqueuePendingOwnerPods(t.Context(), owner))
			otherNamespace := owner.DeepCopyObject().(client.Object)
			otherNamespace.SetNamespace("other-ns")
			assert.Empty(t, r.enqueuePendingOwnerPods(t.Context(), otherNamespace))

			t.Log("Expose the same owner and retry without another container restart")
			owner.SetResourceVersion("")
			require.NoError(t, c.Create(t.Context(), owner))
			result, err = r.Reconcile(t.Context(), req)
			require.NoError(t, err)
			assert.Equal(t, ctrl.Result{}, result)
			assert.Empty(t, r.enqueuePendingOwnerPods(t.Context(), owner))
			assert.Equal(t, []string{"frontend", "spoofed-0", "wkr-1-ldr"}, remainingPodNames(t, c, "ns"))
		})
	}
}

func TestGroveMultinodeRestart_RetryAfterTriggerGone(t *testing.T) {
	for _, replaceTrigger := range []bool{false, true} {
		name := "trigger deleted"
		if replaceTrigger {
			name = "trigger replaced under the same name"
		}
		t.Run(name, func(t *testing.T) {
			t.Log("Build an opted-in group and deny the original follower's delete")
			components := []nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{{
				ComponentName: "worker", Multinode: &nvidiacomv1beta1.MultinodeSpec{NodeCount: 2},
			}}
			objs, _ := newGroveRestartFixture("true", components, time.Hour, "worker")
			blockFollower := true
			c, r := newGroveRestartTestClient(t, objs, interceptor.Funcs{
				Delete: func(ctx context.Context, cl client.WithWatch, obj client.Object, opts ...client.DeleteOption) error {
					if obj.GetName() == "wkr-0-wkr" && blockFollower {
						return errors.New("admission denied follower delete")
					}
					// The fake client ignores UID preconditions; model the API server's conflict.
					var delOpts client.DeleteOptions
					delOpts.ApplyOptions(opts)
					var current corev1.Pod
					if delOpts.Preconditions != nil && delOpts.Preconditions.UID != nil &&
						cl.Get(ctx, client.ObjectKeyFromObject(obj), &current) == nil && current.UID != *delOpts.Preconditions.UID {
						return apierrors.NewConflict(corev1.Resource("pods"), obj.GetName(), errors.New("UID precondition failed"))
					}
					return cl.Delete(ctx, obj, opts...)
				},
			})
			recorder := events.NewFakeRecorder(4)
			r.recorder = recorder
			req := ctrl.Request{Namespace: "ns", Name: "wkr-0-ldr"}
			var follower corev1.Pod
			require.NoError(t, c.Get(t.Context(), types.NamespacedName{Namespace: "ns", Name: "wkr-0-wkr"}, &follower))
			firstPeer := follower.DeepCopy()
			firstPeer.Name, firstPeer.UID, firstPeer.ResourceVersion = "wkr-0-a", "first-peer-uid", ""
			require.NoError(t, c.Create(t.Context(), firstPeer))

			t.Log("Delete the first peer, fail on the follower, and retain the frozen suffix")
			_, err := r.Reconcile(t.Context(), req)
			require.Error(t, err)
			assert.Equal(t, []string{"frontend", "spoofed-0", "wkr-0-ldr", "wkr-0-wkr", "wkr-1-ldr"}, remainingPodNames(t, c, "ns"))
			assert.Empty(t, recorder.Events)

			t.Log("Remove the trigger and create a replacement peer outside the frozen suffix")
			var trigger corev1.Pod
			require.NoError(t, c.Get(t.Context(), req.NamespacedName, &trigger))
			require.NoError(t, c.Delete(t.Context(), &trigger))
			firstPeer.UID, firstPeer.ResourceVersion = "replacement-peer-uid", ""
			require.NoError(t, c.Create(t.Context(), firstPeer))
			if replaceTrigger {
				trigger.UID, trigger.ResourceVersion = "replacement-trigger-uid", ""
				trigger.Status.ContainerStatuses[0].RestartCount = 0
				require.NoError(t, c.Create(t.Context(), &trigger))
			}

			t.Log("Finish the saved deletes, spare replacements, and clear pending work")
			blockFollower = false
			result, err := r.Reconcile(t.Context(), req)
			require.NoError(t, err)
			assert.Equal(t, replaceTrigger, result.Requeue)
			want := []string{"frontend", "spoofed-0", "wkr-0-a", "wkr-1-ldr"}
			if replaceTrigger {
				want = []string{"frontend", "spoofed-0", "wkr-0-a", "wkr-0-ldr", "wkr-1-ldr"}
				var kept corev1.Pod
				require.NoError(t, c.Get(t.Context(), req.NamespacedName, &kept))
				assert.Equal(t, trigger.UID, kept.UID)
			}
			assert.Equal(t, want, remainingPodNames(t, c, "ns"))
			_, pending := r.pending.lookup(req.NamespacedName)
			assert.False(t, pending)
			assert.Len(t, recorder.Events, 1, "the deployment reports the completed original cascade")
		})
	}
}

func TestGroveMultinodeRestart_EventsRequireSuccessfulDelete(t *testing.T) {
	for _, earlierSuccess := range []bool{false, true} {
		name := "all deletes return NotFound"
		if earlierSuccess {
			name = "successful delete before retry returns only NotFound"
		}
		t.Run(name, func(t *testing.T) {
			t.Log("Build an opted-in group and model targets disappearing during deletion")
			components := []nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{{
				ComponentName: "worker", Multinode: &nvidiacomv1beta1.MultinodeSpec{NodeCount: 2},
			}}
			firstAttempt := true
			objs, _ := newGroveRestartFixture("true", components, time.Hour, "worker")
			_, r := newGroveRestartTestClient(t, objs, interceptor.Funcs{
				Delete: func(ctx context.Context, cl client.WithWatch, obj client.Object, opts ...client.DeleteOption) error {
					if earlierSuccess && firstAttempt {
						if obj.GetName() == "wkr-0-ldr" {
							return errors.New("admission denied trigger delete")
						}
						return cl.Delete(ctx, obj, opts...)
					}
					return apierrors.NewNotFound(corev1.Resource("pods"), obj.GetName())
				},
			})
			recorder := events.NewFakeRecorder(4)
			r.recorder = recorder
			req := ctrl.Request{Namespace: "ns", Name: "wkr-0-ldr"}

			t.Log("Complete the cascade, retaining any success from its first attempt")
			_, err := r.Reconcile(t.Context(), req)
			if earlierSuccess {
				require.Error(t, err)
				assert.Empty(t, recorder.Events)
				firstAttempt = false
				_, err = r.Reconcile(t.Context(), req)
			}
			require.NoError(t, err)
			if earlierSuccess {
				assert.Len(t, recorder.Events, 1)
			} else {
				assert.Empty(t, recorder.Events)
			}
			_, pending := r.pending.lookup(req.NamespacedName)
			assert.False(t, pending)
		})
	}
}
