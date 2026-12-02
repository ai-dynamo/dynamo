/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package controller

import (
	"context"
	"fmt"
	"sync"
	"time"

	configv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/config/v1alpha1"
	commonconsts "github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	commoncontroller "github.com/ai-dynamo/dynamo/deploy/operator/internal/controller_common"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/client-go/tools/events"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/builder"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/event"
	"sigs.k8s.io/controller-runtime/pkg/log"
	"sigs.k8s.io/controller-runtime/pkg/predicate"
)

const defaultMultinodeRestartCascadeCooldown = 60 * time.Second

// Temporary Grove workaround until Grove supports RecreateGroupOnPodRestart natively
// or engines reliably self-exit on peer loss.
type groveMultinodeRestartReconciler struct {
	client.Client
	config        *configv1alpha1.OperatorConfiguration
	runtimeConfig *commoncontroller.RuntimeConfig
	recorder      events.EventRecorder
	cooldown      time.Duration
	now           func() time.Time

	mu          sync.Mutex
	lastCascade map[string]time.Time
}

// +kubebuilder:rbac:groups=core,resources=pods,verbs=get;list;watch;delete

func (r *groveMultinodeRestartReconciler) Reconcile(ctx context.Context, req ctrl.Request) (ctrl.Result, error) {
	var pod corev1.Pod
	if err := r.Get(ctx, req.NamespacedName, &pod); err != nil {
		if apierrors.IsNotFound(err) {
			return ctrl.Result{}, nil
		}
		return ctrl.Result{}, err
	}

	if !isGroveMultinodeRestartEligible(&pod) || !hasRestartedContainer(&pod) {
		return ctrl.Result{}, nil
	}

	pcsg := pod.Labels[groveLabelPCSG]
	pcsgReplica := pod.Labels[groveLabelPCSGReplicaIndex]
	groupSelector := client.MatchingLabels{
		commonconsts.KubeLabelDynamoComponent: pod.Labels[commonconsts.KubeLabelDynamoComponent],
		commonconsts.KubeLabelDynamoNamespace: pod.Labels[commonconsts.KubeLabelDynamoNamespace],
		groveLabelPCSG:                        pcsg,
		groveLabelPCSGReplicaIndex:            pcsgReplica,
	}

	var groupPods corev1.PodList
	if err := r.List(ctx, &groupPods, client.InNamespace(pod.Namespace), groupSelector); err != nil {
		return ctrl.Result{}, fmt.Errorf("list Grove multinode group pods: %w", err)
	}
	if len(groupPods.Items) <= 1 {
		return ctrl.Result{}, nil
	}

	groupKey := pod.Namespace + "/" + pcsg + "/" + pcsgReplica
	if wait := r.claimCooldown(groupKey); wait > 0 {
		return ctrl.Result{RequeueAfter: wait}, nil
	}

	for i := range groupPods.Items {
		member := &groupPods.Items[i]
		if !member.DeletionTimestamp.IsZero() {
			continue
		}
		uid := member.UID
		if err := r.Delete(ctx, member, client.Preconditions{UID: &uid}); err != nil &&
			!apierrors.IsNotFound(err) && !apierrors.IsConflict(err) {
			r.clearCooldown(groupKey)
			return ctrl.Result{}, fmt.Errorf("delete Grove multinode peer %s/%s: %w", member.Namespace, member.Name, err)
		}
	}

	log.FromContext(ctx).Info("cascade-deleted Grove multinode group after container restart",
		"trigger", pod.Name, "pcsg", pcsg, "pcsgReplica", pcsgReplica, "podCount", len(groupPods.Items))
	if r.recorder != nil {
		r.recorder.Eventf(&pod, nil, corev1.EventTypeWarning, "MultinodeRestartCascade", "Delete",
			"Container restarted in Pod %s; deleted %d pods in Grove group (%s replica %s)",
			pod.Name, len(groupPods.Items), pcsg, pcsgReplica)
	}
	return ctrl.Result{}, nil
}

func (r *groveMultinodeRestartReconciler) setupWithManager(mgr ctrl.Manager) error {
	return ctrl.NewControllerManagedBy(mgr).
		Named("grove-multinode-restart-cascade").
		For(&corev1.Pod{}, builder.WithPredicates(groveMultinodeRestartPredicate())).
		WithEventFilter(commoncontroller.EphemeralDeploymentEventFilter(r.config, r.runtimeConfig)).
		Complete(r)
}

func (r *groveMultinodeRestartReconciler) claimCooldown(key string) time.Duration {
	cooldown := r.cooldown
	if cooldown == 0 {
		cooldown = defaultMultinodeRestartCascadeCooldown
	}
	nowFn := r.now
	if nowFn == nil {
		nowFn = time.Now
	}
	now := nowFn()

	r.mu.Lock()
	defer r.mu.Unlock()
	if r.lastCascade == nil {
		r.lastCascade = make(map[string]time.Time)
	}
	if prev, ok := r.lastCascade[key]; ok {
		if remaining := cooldown - now.Sub(prev); remaining > 0 {
			return remaining
		}
	}
	r.lastCascade[key] = now
	return 0
}

func (r *groveMultinodeRestartReconciler) clearCooldown(key string) {
	r.mu.Lock()
	defer r.mu.Unlock()
	delete(r.lastCascade, key)
}

func isGroveMultinodeRestartEligible(pod *corev1.Pod) bool {
	if pod == nil || !pod.DeletionTimestamp.IsZero() {
		return false
	}
	labels := pod.Labels
	return labels[commonconsts.KubeLabelDynamoComponent] != "" &&
		labels[commonconsts.KubeLabelDynamoNamespace] != "" &&
		labels[groveLabelPCSG] != "" &&
		labels[groveLabelPCSGReplicaIndex] != "" &&
		labels[commonconsts.KubeLabelDynamoFailoverEngineGroupMember] != commonconsts.KubeLabelValueTrue
}

func hasRestartedContainer(pod *corev1.Pod) bool {
	for i := range pod.Status.InitContainerStatuses {
		if pod.Status.InitContainerStatuses[i].RestartCount > 0 {
			return true
		}
	}
	for i := range pod.Status.ContainerStatuses {
		if pod.Status.ContainerStatuses[i].RestartCount > 0 {
			return true
		}
	}
	return false
}

func groveMultinodeRestartPredicate() predicate.Predicate {
	return predicate.Funcs{
		CreateFunc: func(e event.CreateEvent) bool {
			pod, ok := e.Object.(*corev1.Pod)
			return ok && isGroveMultinodeRestartEligible(pod) && hasRestartedContainer(pod)
		},
		DeleteFunc:  func(event.DeleteEvent) bool { return false },
		GenericFunc: func(event.GenericEvent) bool { return false },
		UpdateFunc: func(e event.UpdateEvent) bool {
			oldPod, okOld := e.ObjectOld.(*corev1.Pod)
			newPod, okNew := e.ObjectNew.(*corev1.Pod)
			return okOld && okNew &&
				isGroveMultinodeRestartEligible(newPod) &&
				!hasRestartedContainer(oldPod) &&
				hasRestartedContainer(newPod)
		},
	}
}
