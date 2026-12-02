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
	nvidiacomv1beta1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	commonconsts "github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	commoncontroller "github.com/ai-dynamo/dynamo/deploy/operator/internal/controller_common"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/types"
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
// +kubebuilder:rbac:groups=nvidia.com,resources=dynamographdeployments,verbs=get;list;watch

func (r *groveMultinodeRestartReconciler) Reconcile(ctx context.Context, req ctrl.Request) (ctrl.Result, error) {
	var pod corev1.Pod
	if err := r.Get(ctx, req.NamespacedName, &pod); err != nil {
		if apierrors.IsNotFound(err) {
			return ctrl.Result{}, nil
		}
		return ctrl.Result{}, err
	}

	if !isGroveMultinodeRestartEligible(&pod) || totalRestartCount(&pod) == 0 {
		return ctrl.Result{}, nil
	}

	eligible, err := r.isMultinodeCascadeComponent(ctx, &pod)
	if err != nil {
		return ctrl.Result{}, err
	}
	if !eligible {
		return ctrl.Result{}, nil
	}

	pcsg := pod.Labels[commonconsts.GroveLabelPCSG]
	pcsgReplica := pod.Labels[commonconsts.GroveLabelPCSGReplicaIndex]
	groupSelector := client.MatchingLabels{
		commonconsts.KubeLabelDynamoComponent:   pod.Labels[commonconsts.KubeLabelDynamoComponent],
		commonconsts.KubeLabelDynamoNamespace:   pod.Labels[commonconsts.KubeLabelDynamoNamespace],
		commonconsts.GroveLabelPCSG:             pcsg,
		commonconsts.GroveLabelPCSGReplicaIndex: pcsgReplica,
	}

	var groupPods corev1.PodList
	if err := r.List(ctx, &groupPods, client.InNamespace(pod.Namespace), groupSelector); err != nil {
		return ctrl.Result{}, fmt.Errorf("list Grove multinode group pods: %w", err)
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

func (r *groveMultinodeRestartReconciler) isMultinodeCascadeComponent(ctx context.Context, pod *corev1.Pod) (bool, error) {
	dgdName := pod.Labels[commonconsts.KubeLabelDynamoGraphDeploymentName]
	componentName := pod.Labels[commonconsts.KubeLabelDynamoComponent]
	if dgdName == "" || componentName == "" {
		return false, nil
	}

	var dgd nvidiacomv1beta1.DynamoGraphDeployment
	if err := r.Get(ctx, types.NamespacedName{Namespace: pod.Namespace, Name: dgdName}, &dgd); err != nil {
		if apierrors.IsNotFound(err) {
			return false, nil
		}
		return false, fmt.Errorf("get DynamoGraphDeployment %s/%s: %w", pod.Namespace, dgdName, err)
	}
	if !dgd.DeletionTimestamp.IsZero() {
		return false, nil
	}

	optIn, hasOptIn := dgd.Annotations[commonconsts.KubeAnnotationGroveRecreateGroupOnPodRestart]
	if !hasOptIn || optIn == "false" {
		return false, nil
	}
	if optIn != commonconsts.KubeLabelValueTrue {
		log.FromContext(ctx).Info("ignoring unrecognized Grove multinode restart cascade annotation value",
			"dgd", dgdName, "annotation", commonconsts.KubeAnnotationGroveRecreateGroupOnPodRestart, "value", optIn)
		return false, nil
	}

	for i := range dgd.Spec.Components {
		comp := &dgd.Spec.Components[i]
		if comp.ComponentName != componentName {
			continue
		}
		return comp.GetNumberOfNodes() > 1 &&
			!comp.IsInterPodGMSEnabled() &&
			!comp.IsInterPodFailoverEnabled() &&
			!comp.IsLPX(), nil
	}
	return false, nil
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
	return labels[commonconsts.KubeLabelDynamoGraphDeploymentName] != "" &&
		labels[commonconsts.KubeLabelDynamoComponent] != "" &&
		labels[commonconsts.KubeLabelDynamoNamespace] != "" &&
		labels[commonconsts.GroveLabelPCSG] != "" &&
		labels[commonconsts.GroveLabelPCSGReplicaIndex] != ""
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

// Intentionally edge-triggered on Update (CreateFunc=false) so operator restarts do not
// delete healthy Pods that carry historical restart counts.
func groveMultinodeRestartPredicate() predicate.Predicate {
	return predicate.Funcs{
		CreateFunc:  func(event.CreateEvent) bool { return false },
		DeleteFunc:  func(event.DeleteEvent) bool { return false },
		GenericFunc: func(event.GenericEvent) bool { return false },
		UpdateFunc: func(e event.UpdateEvent) bool {
			oldPod, okOld := e.ObjectOld.(*corev1.Pod)
			newPod, okNew := e.ObjectNew.(*corev1.Pod)
			return okOld && okNew &&
				isGroveMultinodeRestartEligible(newPod) &&
				totalRestartCount(newPod) > totalRestartCount(oldPod)
		},
	}
}
