/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package controller

import (
	"context"
	"fmt"
	"time"

	configv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/config/v1alpha1"
	commonconsts "github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	podcontroller "github.com/ai-dynamo/dynamo/deploy/operator/internal/controller/pods"
	commoncontroller "github.com/ai-dynamo/dynamo/deploy/operator/internal/controller_common"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/client-go/tools/events"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/builder"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/event"
	"sigs.k8s.io/controller-runtime/pkg/log"
	"sigs.k8s.io/controller-runtime/pkg/predicate"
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
}

// +kubebuilder:rbac:groups=core,resources=pods,verbs=get;list;watch;delete
// +kubebuilder:rbac:groups=nvidia.com,resources=dynamographdeployments,verbs=get;list;watch
// +kubebuilder:rbac:groups=grove.io,resources=podcliques;podcliquescalinggroups;podcliquesets,verbs=get;list;watch

func (r *groveMultinodeRestartReconciler) Reconcile(ctx context.Context, req ctrl.Request) (ctrl.Result, error) {
	var pod corev1.Pod
	if err := r.Get(ctx, req.NamespacedName, &pod); err != nil {
		if apierrors.IsNotFound(err) {
			r.pending.set(req.NamespacedName, nil)
			return ctrl.Result{}, nil
		}
		return ctrl.Result{}, err
	}

	cascade, hasPending := r.pending.get(req.NamespacedName, pod.UID)
	if !hasPending {
		if !isGroveMultinodeRestartCandidate(&pod) || totalRestartCount(&pod) == 0 {
			return ctrl.Result{}, nil
		}
		replica, ok, err := resolvePodReplica(ctx, r.Client, &pod, false)
		if err != nil || !ok || !isOptedInMultinodeComponent(replica) {
			return ctrl.Result{}, err
		}
		if wait := groveMultinodeRestartCooldown - time.Since(pod.CreationTimestamp.Time); wait > 0 {
			return ctrl.Result{RequeueAfter: wait}, nil
		}
		targets, err := r.snapshotReplicaTargets(ctx, &pod, replica)
		if err != nil || len(targets) == 0 {
			return ctrl.Result{}, err
		}
		cascade = pendingCascade{
			dgd: replica.dgd, triggerUID: pod.UID, pcsgName: replica.pcsg.Name,
			replicaIndex: replica.replicaIndex, targets: targets,
		}
		r.pending.set(req.NamespacedName, &cascade)
	}

	remaining, _, err := deleteFrozenTargets(ctx, r.Client, pod.Namespace, cascade.targets)
	if err != nil {
		cascade.targets = remaining
		r.pending.set(req.NamespacedName, &cascade)
		return ctrl.Result{}, fmt.Errorf("delete pod %s/%s (uid %s) in Grove group %s replica %s: %w",
			pod.Namespace, remaining[0].name, remaining[0].uid, cascade.pcsgName, cascade.replicaIndex, err)
	}

	r.pending.set(req.NamespacedName, nil)
	log.FromContext(ctx).Info("cascade-deleted Grove multinode group after container restart",
		"trigger", pod.Name, "pcsg", cascade.pcsgName, "pcsgReplica", cascade.replicaIndex)
	r.recorder.Eventf(cascade.dgd, &pod, corev1.EventTypeWarning, "MultinodeRestartCascade", "Delete",
		"Container restarted in Pod %s; deleted Grove group %s replica %s", pod.Name, cascade.pcsgName, cascade.replicaIndex)
	return ctrl.Result{}, nil
}

func (r *groveMultinodeRestartReconciler) snapshotReplicaTargets(ctx context.Context, trigger *corev1.Pod, replica *grovePodReplica) ([]podDeleteTarget, error) {
	componentPods, err := podcontroller.ListComponentPods(ctx, r.Client, trigger.Namespace, replica.dgd.Name, replica.componentName)
	if err != nil {
		return nil, fmt.Errorf("list Grove multinode group pods: %w", err)
	}

	return freezeReplicaTargets(ctx, r.Client, trigger, componentPods, replica.pcsg.UID, replica.replicaIndex, false, false)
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
		WithEventFilter(commoncontroller.EphemeralDeploymentEventFilter(r.config, r.runtimeConfig)).
		Complete(r)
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
