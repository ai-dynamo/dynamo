/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package controller

import (
	"context"
	"fmt"
	"strings"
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
	"sigs.k8s.io/controller-runtime/pkg/log"
	"sigs.k8s.io/controller-runtime/pkg/predicate"
)

// Minimum trigger Pod age before cascading, limiting crash-loop recreation rate.
const groveMultinodeRestartCooldown = 60 * time.Second

type podDeleteTarget struct {
	name string
	uid  types.UID
}

type pendingCascade struct {
	dgd          *nvidiacomv1beta1.DynamoGraphDeployment
	triggerUID   types.UID
	pcsgName     string
	replicaIndex string
	targets      []podDeleteTarget
}

type grovePodReplica struct {
	dgd           *nvidiacomv1beta1.DynamoGraphDeployment
	pcsg          *grovev1alpha1.PodCliqueScalingGroup
	componentName string
	replicaIndex  string
}

// Temporary Grove workaround until Grove supports RecreateGroupOnPodRestart natively
// or engines reliably self-exit on peer loss.
type groveMultinodeRestartReconciler struct {
	client.Client
	config        *configv1alpha1.OperatorConfiguration
	runtimeConfig *commoncontroller.RuntimeConfig
	recorder      events.EventRecorder

	mu      sync.Mutex
	pending map[types.NamespacedName]pendingCascade
}

// +kubebuilder:rbac:groups=core,resources=pods,verbs=get;list;watch;delete
// +kubebuilder:rbac:groups=nvidia.com,resources=dynamographdeployments,verbs=get;list;watch
// +kubebuilder:rbac:groups=grove.io,resources=podcliques;podcliquescalinggroups;podcliquesets,verbs=get;list;watch

func (r *groveMultinodeRestartReconciler) Reconcile(ctx context.Context, req ctrl.Request) (ctrl.Result, error) {
	var pod corev1.Pod
	if err := r.Get(ctx, req.NamespacedName, &pod); err != nil {
		if apierrors.IsNotFound(err) {
			r.setPending(req.NamespacedName, nil)
			return ctrl.Result{}, nil
		}
		return ctrl.Result{}, err
	}

	cascade, hasPending := r.getPending(req.NamespacedName, pod.UID)
	if !hasPending {
		if !isGroveMultinodeRestartCandidate(&pod) || totalRestartCount(&pod) == 0 {
			return ctrl.Result{}, nil
		}
		replica, ok, err := r.resolvePodReplica(ctx, &pod)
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
		r.setPending(req.NamespacedName, &cascade)
	}

	for i, target := range cascade.targets {
		uid := target.uid
		err := r.Delete(ctx, &corev1.Pod{Namespace: pod.Namespace, Name: target.name},
			&client.DeleteOptions{Preconditions: &metav1.Preconditions{UID: &uid}})
		if err == nil || apierrors.IsNotFound(err) {
			continue
		}
		if gone, checkErr := r.isTargetAlreadyGone(ctx, pod.Namespace, target, err); checkErr == nil && gone {
			continue
		} else if checkErr != nil {
			err = checkErr
		}
		cascade.targets = cascade.targets[i:]
		r.setPending(req.NamespacedName, &cascade)
		return ctrl.Result{}, fmt.Errorf("delete pod %s/%s (uid %s) in Grove group %s replica %s: %w",
			pod.Namespace, target.name, target.uid, cascade.pcsgName, cascade.replicaIndex, err)
	}

	r.setPending(req.NamespacedName, nil)
	log.FromContext(ctx).Info("cascade-deleted Grove multinode group after container restart",
		"trigger", pod.Name, "pcsg", cascade.pcsgName, "pcsgReplica", cascade.replicaIndex)
	r.recorder.Eventf(cascade.dgd, &pod, corev1.EventTypeWarning, "MultinodeRestartCascade", "Delete",
		"Container restarted in Pod %s; deleted Grove group %s replica %s", pod.Name, cascade.pcsgName, cascade.replicaIndex)
	return ctrl.Result{}, nil
}

func (r *groveMultinodeRestartReconciler) getPending(key types.NamespacedName, uid types.UID) (pendingCascade, bool) {
	r.mu.Lock()
	defer r.mu.Unlock()
	cascade, ok := r.pending[key]
	if !ok || cascade.triggerUID != uid {
		delete(r.pending, key)
		return pendingCascade{}, false
	}
	return cascade, true
}

func (r *groveMultinodeRestartReconciler) setPending(key types.NamespacedName, cascade *pendingCascade) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if cascade == nil {
		delete(r.pending, key)
		return
	}
	if r.pending == nil {
		r.pending = make(map[types.NamespacedName]pendingCascade)
	}
	r.pending[key] = *cascade
}

func (r *groveMultinodeRestartReconciler) isTargetAlreadyGone(ctx context.Context, namespace string, target podDeleteTarget, deleteErr error) (bool, error) {
	if !apierrors.IsConflict(deleteErr) {
		return false, nil
	}
	var current corev1.Pod
	if err := r.Get(ctx, types.NamespacedName{Namespace: namespace, Name: target.name}, &current); err != nil {
		return apierrors.IsNotFound(err), client.IgnoreNotFound(err)
	}
	return current.UID != target.uid || !current.DeletionTimestamp.IsZero(), nil
}

func (r *groveMultinodeRestartReconciler) snapshotReplicaTargets(ctx context.Context, trigger *corev1.Pod, replica *grovePodReplica) ([]podDeleteTarget, error) {
	componentPods, err := podcontroller.ListComponentPods(ctx, r.Client, trigger.Namespace, replica.dgd.Name, replica.componentName)
	if err != nil {
		return nil, fmt.Errorf("list Grove multinode group pods: %w", err)
	}

	verifiedCliques := make(map[types.UID]bool)
	peers := make([]podDeleteTarget, 0, len(componentPods))
	var triggerTarget *podDeleteTarget
	for i := range componentPods {
		member := &componentPods[i]
		if !member.DeletionTimestamp.IsZero() {
			continue
		}
		belongs, err := r.podBelongsToReplica(ctx, member, replica.pcsg.UID, replica.replicaIndex, verifiedCliques)
		if err != nil {
			return nil, err
		}
		if !belongs {
			continue
		}
		target := podDeleteTarget{name: member.Name, uid: member.UID}
		if member.UID == trigger.UID {
			triggerTarget = &target
			continue
		}
		peers = append(peers, target)
	}
	// Delete peers before the trigger Pod so retry keeps the trigger alive until peers are gone.
	if triggerTarget != nil {
		peers = append(peers, *triggerTarget)
	}
	return peers, nil
}

func (r *groveMultinodeRestartReconciler) resolvePodReplica(ctx context.Context, pod *corev1.Pod) (*grovePodReplica, bool, error) {
	var clique grovev1alpha1.PodClique
	if ok, err := r.getControllerOwner(ctx, pod, grovev1alpha1.SchemeGroupVersion.Group, "PodClique", &clique); err != nil || !ok {
		return nil, false, err
	}
	componentName, replicaIndex := clique.Labels[commonconsts.KubeLabelDynamoComponent], clique.Labels[groveLabelPCSGReplicaIndex]
	if componentName == "" || replicaIndex == "" {
		return nil, false, nil
	}
	var pcsg grovev1alpha1.PodCliqueScalingGroup
	if ok, err := r.getControllerOwner(ctx, &clique, grovev1alpha1.SchemeGroupVersion.Group, "PodCliqueScalingGroup", &pcsg); err != nil || !ok {
		return nil, false, err
	}
	var pcs grovev1alpha1.PodCliqueSet
	if ok, err := r.getControllerOwner(ctx, &pcsg, grovev1alpha1.SchemeGroupVersion.Group, "PodCliqueSet", &pcs); err != nil || !ok {
		return nil, false, err
	}
	var dgd nvidiacomv1beta1.DynamoGraphDeployment
	if ok, err := r.getControllerOwner(ctx, &pcs, nvidiacomv1beta1.GroupVersion.Group, "DynamoGraphDeployment", &dgd); err != nil || !ok || !dgd.DeletionTimestamp.IsZero() {
		return nil, false, err
	}
	return &grovePodReplica{dgd: &dgd, pcsg: &pcsg, componentName: componentName, replicaIndex: replicaIndex}, true, nil
}

func (r *groveMultinodeRestartReconciler) podBelongsToReplica(
	ctx context.Context,
	pod *corev1.Pod,
	pcsgUID types.UID,
	replicaIndex string,
	verifiedCliques map[types.UID]bool,
) (bool, error) {
	cliqueRef := metav1.GetControllerOf(pod)
	if !hasControllerOwner(cliqueRef, grovev1alpha1.SchemeGroupVersion.Group, "PodClique") {
		return false, nil
	}
	if ok, cached := verifiedCliques[cliqueRef.UID]; cached {
		return ok, nil
	}
	var clique grovev1alpha1.PodClique
	ok, err := r.getControllerOwner(ctx, pod, grovev1alpha1.SchemeGroupVersion.Group, "PodClique", &clique)
	if err != nil {
		return false, err
	}
	pcsgRef := metav1.GetControllerOf(&clique)
	belongs := ok && clique.Labels[groveLabelPCSGReplicaIndex] == replicaIndex &&
		hasControllerOwner(pcsgRef, grovev1alpha1.SchemeGroupVersion.Group, "PodCliqueScalingGroup") &&
		pcsgRef.UID == pcsgUID
	verifiedCliques[cliqueRef.UID] = belongs
	return belongs, nil
}

func (r *groveMultinodeRestartReconciler) getControllerOwner(ctx context.Context, child client.Object, group, kind string, dst client.Object) (bool, error) {
	ref := metav1.GetControllerOf(child)
	if !hasControllerOwner(ref, group, kind) {
		return false, nil
	}
	if err := r.Get(ctx, types.NamespacedName{Namespace: child.GetNamespace(), Name: ref.Name}, dst); err != nil {
		if apierrors.IsNotFound(err) {
			return false, nil
		}
		return false, fmt.Errorf("get %s %s/%s: %w", kind, child.GetNamespace(), ref.Name, err)
	}
	return dst.GetUID() == ref.UID, nil
}

func hasControllerOwner(ref *metav1.OwnerReference, group, kind string) bool {
	return ref != nil && ref.Kind == kind && strings.HasPrefix(ref.APIVersion, group+"/")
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
