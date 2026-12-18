/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package controller

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"time"

	configv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/config/v1alpha1"
	nvidiacomv1beta1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	commonconsts "github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	podcontroller "github.com/ai-dynamo/dynamo/deploy/operator/internal/controller/pods"
	commoncontroller "github.com/ai-dynamo/dynamo/deploy/operator/internal/controller_common"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo"
	grovev1alpha1 "github.com/ai-dynamo/grove/operator/api/core/v1alpha1"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/tools/events"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/builder"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/event"
	"sigs.k8s.io/controller-runtime/pkg/handler"
	"sigs.k8s.io/controller-runtime/pkg/log"
	"sigs.k8s.io/controller-runtime/pkg/predicate"
	"sigs.k8s.io/controller-runtime/pkg/reconcile"
)

// Minimum trigger Pod age before cascading, limiting crash-loop recreation rate.
const groveMultinodeRestartCooldown = 60 * time.Second

// Temporary Grove workaround until Grove supports RecreateGroupOnPodRestart natively
// or engines reliably self-exit on peer loss.
type groveMultinodeRestartReconciler struct {
	client.Client
	config        *configv1alpha1.OperatorConfiguration
	runtimeConfig *commoncontroller.RuntimeConfig
	recorder      events.EventRecorder

	pending pendingCascades
	// Owner watches resume only observed restart requests, not historical restart counts.
	waitingForOwner sync.Map
}

// +kubebuilder:rbac:groups=core,resources=pods,verbs=get;list;watch;delete
// +kubebuilder:rbac:groups=nvidia.com,resources=dynamographdeployments,verbs=get;list;watch
// +kubebuilder:rbac:groups=grove.io,resources=podcliques;podcliquescalinggroups;podcliquesets,verbs=get;list;watch

func (r *groveMultinodeRestartReconciler) Reconcile(ctx context.Context, req ctrl.Request) (ctrl.Result, error) {
	// A retry uses its frozen targets even if the original trigger is gone.
	r.waitingForOwner.Delete(req.NamespacedName)
	var pod corev1.Pod
	triggerFound := true
	if err := r.Get(ctx, req.NamespacedName, &pod); err != nil {
		if !apierrors.IsNotFound(err) {
			return ctrl.Result{}, err
		}
		triggerFound = false
	}

	// Verify every owner before starting a new cascade.
	cascade, hasPending := r.pending.lookup(req.NamespacedName)
	if !hasPending {
		if !triggerFound || !isGroveMultinodeRestartCandidate(&pod) || totalRestartCount(&pod) == 0 {
			return ctrl.Result{}, nil
		}
		replica, ok, err := resolvePodReplica(ctx, r.Client, &pod, true)
		if errors.Is(err, errCascadeOwnerPending) {
			r.waitingForOwner.Store(req.NamespacedName, struct{}{})
			return ctrl.Result{RequeueAfter: 5 * time.Second}, nil
		}
		if err != nil || !ok || !isOptedInMultinodeComponent(replica) {
			return ctrl.Result{}, err
		}
		if wait := groveMultinodeRestartCooldown - time.Since(pod.CreationTimestamp.Time); wait > 0 {
			return ctrl.Result{RequeueAfter: wait}, nil
		}
		targets, err := r.snapshotReplicaTargets(ctx, &pod, replica)
		if errors.Is(err, errCascadeOwnerPending) {
			r.waitingForOwner.Store(req.NamespacedName, struct{}{})
			return ctrl.Result{RequeueAfter: 5 * time.Second}, nil
		}
		if err != nil || len(targets) == 0 {
			return ctrl.Result{}, err
		}
		cascade = pendingCascade{
			dgd: replica.dgd, triggerUID: pod.UID, pcsgName: replica.pcsg.Name,
			replicaIndex: replica.replicaIndex, targets: targets,
		}
		r.pending.set(req.NamespacedName, &cascade)
	}

	// Keep successful deletions across retries so ignored NotFound responses alone emit no event.
	remaining, deleted, err := deleteFrozenTargets(ctx, r.Client, req.Namespace, cascade.targets)
	cascade.deleted = cascade.deleted || deleted
	if err != nil {
		cascade.targets = remaining
		r.pending.set(req.NamespacedName, &cascade)
		return ctrl.Result{}, fmt.Errorf("delete pod %s/%s (uid %s) in Grove group %s replica %s: %w",
			req.Namespace, remaining[0].name, remaining[0].uid, cascade.pcsgName, cascade.replicaIndex, err)
	}

	// Report the original cascade on its deployment, without attaching a replacement trigger.
	r.pending.set(req.NamespacedName, nil)
	log.FromContext(ctx).Info("finished Grove multinode cascade after container restart",
		"trigger", req.Name, "pcsg", cascade.pcsgName, "pcsgReplica", cascade.replicaIndex)
	sameTrigger := triggerFound && pod.UID == cascade.triggerUID
	if cascade.deleted {
		var related client.Object
		if sameTrigger {
			related = &pod
		}
		r.recorder.Eventf(cascade.dgd, related, corev1.EventTypeWarning, "MultinodeRestartCascade", "Delete",
			"Container restarted in Pod %s; deleted Grove group %s replica %s", req.Name, cascade.pcsgName, cascade.replicaIndex)
	}
	return ctrl.Result{Requeue: triggerFound && !sameTrigger}, nil
}

func (r *groveMultinodeRestartReconciler) snapshotReplicaTargets(ctx context.Context, trigger *corev1.Pod, replica *grovePodReplica) ([]podDeleteTarget, error) {
	componentPods, err := podcontroller.ListComponentPods(ctx, r.Client, trigger.Namespace, replica.dgd.Name, replica.componentName)
	if err != nil {
		return nil, fmt.Errorf("list Grove multinode group pods: %w", err)
	}

	return freezeReplicaTargets(ctx, r.Client, trigger, componentPods, replica.pcsg.UID, replica.replicaIndex, false, true)
}

func isOptedInMultinodeComponent(replica *grovePodReplica) bool {
	if replica.dgd.Annotations[commonconsts.KubeAnnotationGroveRecreateGroupOnPodRestart] != commonconsts.KubeLabelValueTrue {
		return false
	}
	for i := range replica.dgd.Spec.Components {
		if comp := &replica.dgd.Spec.Components[i]; comp.ComponentName == replica.componentName {
			return dynamo.IsGroveMultinodeRestartEligibleComponent(comp)
		}
	}
	return false
}

func (r *groveMultinodeRestartReconciler) setupWithManager(mgr ctrl.Manager) error {
	return ctrl.NewControllerManagedBy(mgr).
		Named("grove-multinode-restart-cascade").
		For(&corev1.Pod{}, builder.WithPredicates(groveMultinodeRestartPredicate())).
		Watches(&grovev1alpha1.PodClique{}, handler.EnqueueRequestsFromMapFunc(r.enqueuePendingOwnerPods), builder.WithPredicates(predicate.ResourceVersionChangedPredicate{})).
		Watches(&grovev1alpha1.PodCliqueScalingGroup{}, handler.EnqueueRequestsFromMapFunc(r.enqueuePendingOwnerPods), builder.WithPredicates(predicate.ResourceVersionChangedPredicate{})).
		Watches(&grovev1alpha1.PodCliqueSet{}, handler.EnqueueRequestsFromMapFunc(r.enqueuePendingOwnerPods), builder.WithPredicates(predicate.ResourceVersionChangedPredicate{})).
		Watches(&nvidiacomv1beta1.DynamoGraphDeployment{}, handler.EnqueueRequestsFromMapFunc(r.enqueuePendingOwnerPods), builder.WithPredicates(predicate.ResourceVersionChangedPredicate{})).
		WithEventFilter(commoncontroller.EphemeralDeploymentEventFilter(r.config, r.runtimeConfig)).
		Complete(r)
}

// enqueuePendingOwnerPods resumes requests waiting for owners within the changed owner's namespace.
func (r *groveMultinodeRestartReconciler) enqueuePendingOwnerPods(_ context.Context, owner client.Object) []reconcile.Request {
	// Restrict owner events to requests already waiting, so an upgrade does not cascade healthy groups.
	var requests []reconcile.Request
	r.waitingForOwner.Range(func(key, _ any) bool {
		name := key.(types.NamespacedName)
		if name.Namespace == owner.GetNamespace() {
			requests = append(requests, reconcile.Request{NamespacedName: name})
		}
		return true
	})
	return requests
}

func isGroveMultinodeRestartCandidate(pod *corev1.Pod) bool {
	return pod.DeletionTimestamp.IsZero() &&
		pod.Labels[commonconsts.KubeLabelDynamoGraphDeploymentName] != "" &&
		pod.Labels[groveLabelPCSG] != "" &&
		pod.Labels[groveLabelPCSGReplicaIndex] != "" &&
		metav1.GetControllerOf(pod) != nil
}

func totalRestartCount(pod *corev1.Pod) int32 {
	var total int32
	for i := range pod.Status.InitContainerStatuses {
		total += pod.Status.InitContainerStatuses[i].RestartCount
	}
	for i := range pod.Status.ContainerStatuses {
		total += pod.Status.ContainerStatuses[i].RestartCount
	}
	return total
}

// Update-only, so an operator restart does not delete healthy Pods with historical restart counts.
func groveMultinodeRestartPredicate() predicate.Predicate {
	return predicate.Funcs{
		CreateFunc:  func(event.CreateEvent) bool { return false },
		DeleteFunc:  func(event.DeleteEvent) bool { return false },
		GenericFunc: func(event.GenericEvent) bool { return false },
		UpdateFunc: func(e event.UpdateEvent) bool {
			oldPod, okOld := e.ObjectOld.(*corev1.Pod)
			newPod, okNew := e.ObjectNew.(*corev1.Pod)
			return okOld && okNew &&
				isGroveMultinodeRestartCandidate(newPod) &&
				totalRestartCount(newPod) > totalRestartCount(oldPod)
		},
	}
}
