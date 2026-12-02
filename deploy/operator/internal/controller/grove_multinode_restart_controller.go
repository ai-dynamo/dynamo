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
	nvidiacomv1beta1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	commonconsts "github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	commoncontroller "github.com/ai-dynamo/dynamo/deploy/operator/internal/controller_common"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/tools/events"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/builder"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/event"
	"sigs.k8s.io/controller-runtime/pkg/log"
	"sigs.k8s.io/controller-runtime/pkg/predicate"
)

// Minimum trigger Pod age, so a crash-looping group is recreated at most once per interval.
const groveMultinodeRestartCooldown = 60 * time.Second

// Temporary Grove workaround until Grove supports RecreateGroupOnPodRestart natively
// or engines reliably self-exit on peer loss.
type groveMultinodeRestartReconciler struct {
	client.Client
	config        *configv1alpha1.OperatorConfiguration
	runtimeConfig *commoncontroller.RuntimeConfig
	recorder      events.EventRecorder
}

// +kubebuilder:rbac:groups=core,resources=pods,verbs=get;list;watch;delete;deletecollection
// +kubebuilder:rbac:groups=nvidia.com,resources=dynamographdeployments,verbs=get;list;watch

func (r *groveMultinodeRestartReconciler) Reconcile(ctx context.Context, req ctrl.Request) (ctrl.Result, error) {
	var pod corev1.Pod
	if err := r.Get(ctx, req.NamespacedName, &pod); err != nil {
		return ctrl.Result{}, client.IgnoreNotFound(err)
	}
	if !isGroveMultinodeRestartCandidate(&pod) || totalRestartCount(&pod) == 0 {
		return ctrl.Result{}, nil
	}
	if optedIn, err := r.isOptedInMultinodeComponent(ctx, &pod); err != nil || !optedIn {
		return ctrl.Result{}, err
	}
	if wait := groveMultinodeRestartCooldown - time.Since(pod.CreationTimestamp.Time); wait > 0 {
		return ctrl.Result{RequeueAfter: wait}, nil
	}

	pcsg, pcsgReplica := pod.Labels[groveLabelPCSG], pod.Labels[groveLabelPCSGReplicaIndex]
	if err := r.DeleteAllOf(ctx, &corev1.Pod{}, client.InNamespace(pod.Namespace), client.MatchingLabels{
		commonconsts.KubeLabelDynamoGraphDeploymentName: pod.Labels[commonconsts.KubeLabelDynamoGraphDeploymentName],
		groveLabelPCSG:             pcsg,
		groveLabelPCSGReplicaIndex: pcsgReplica,
	}); err != nil {
		return ctrl.Result{}, fmt.Errorf("delete Grove multinode group %s replica %s: %w", pcsg, pcsgReplica, err)
	}

	log.FromContext(ctx).Info("cascade-deleted Grove multinode group after container restart",
		"trigger", pod.Name, "pcsg", pcsg, "pcsgReplica", pcsgReplica)
	r.recorder.Eventf(&pod, nil, corev1.EventTypeWarning, "MultinodeRestartCascade", "Delete",
		"Container restarted in Pod %s; deleted Grove group %s replica %s", pod.Name, pcsg, pcsgReplica)
	return ctrl.Result{}, nil
}

func (r *groveMultinodeRestartReconciler) isOptedInMultinodeComponent(ctx context.Context, pod *corev1.Pod) (bool, error) {
	var dgd nvidiacomv1beta1.DynamoGraphDeployment
	key := types.NamespacedName{Namespace: pod.Namespace, Name: pod.Labels[commonconsts.KubeLabelDynamoGraphDeploymentName]}
	if err := r.Get(ctx, key, &dgd); err != nil {
		return false, client.IgnoreNotFound(err)
	}
	if !dgd.DeletionTimestamp.IsZero() {
		return false, nil
	}
	if dgd.Annotations[commonconsts.KubeAnnotationGroveRecreateGroupOnPodRestart] != commonconsts.KubeLabelValueTrue {
		return false, nil
	}
	for i := range dgd.Spec.Components {
		comp := &dgd.Spec.Components[i]
		if comp.ComponentName == pod.Labels[commonconsts.KubeLabelDynamoComponent] {
			return comp.GetNumberOfNodes() > 1 &&
				!comp.IsInterPodGMSEnabled() &&
				!comp.IsInterPodFailoverEnabled() &&
				!comp.IsLPX(), nil
		}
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

func isGroveMultinodeRestartCandidate(pod *corev1.Pod) bool {
	return pod.DeletionTimestamp.IsZero() &&
		pod.Labels[commonconsts.KubeLabelDynamoGraphDeploymentName] != "" &&
		pod.Labels[groveLabelPCSG] != "" &&
		pod.Labels[groveLabelPCSGReplicaIndex] != ""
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
