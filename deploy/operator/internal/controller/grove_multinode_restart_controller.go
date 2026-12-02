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
	nvidiacomv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1alpha1"
	nvidiacomv1beta1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	commonconsts "github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	commoncontroller "github.com/ai-dynamo/dynamo/deploy/operator/internal/controller_common"
	grovev1alpha1 "github.com/ai-dynamo/grove/operator/api/core/v1alpha1"
	grovev1beta1 "github.com/ai-dynamo/grove/operator/api/core/v1beta1"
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

const defaultMultinodeRestartCascadeCooldown = 60 * time.Second

type podDeleteTarget struct {
	name string
	uid  types.UID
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
	cooldown      time.Duration
	now           func() time.Time

	mu          sync.Mutex
	lastCascade map[string]time.Time
	pending     map[string][]podDeleteTarget
}

// +kubebuilder:rbac:groups=core,resources=pods,verbs=get;list;watch;delete
// +kubebuilder:rbac:groups=grove.io,resources=podcliques;podcliquescalinggroups;podcliquesets,verbs=get;list;watch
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

	replica, ok, err := r.resolvePodReplica(ctx, &pod)
	if err != nil {
		return ctrl.Result{}, err
	}
	if !ok || !r.isOptedInMultinodeComponent(ctx, replica) {
		return ctrl.Result{}, nil
	}

	groupKey := fmt.Sprintf("%s/%s/%s", pod.Namespace, replica.pcsg.UID, replica.replicaIndex)
	targets, hasPending := r.getPending(groupKey)
	if !hasPending {
		if wait := r.cooldownRemaining(groupKey); wait > 0 {
			return ctrl.Result{RequeueAfter: wait}, nil
		}
		targets, err = r.snapshotReplicaTargets(ctx, &pod, replica)
		if err != nil {
			return ctrl.Result{}, err
		}
		if len(targets) == 0 {
			return ctrl.Result{}, nil
		}
		r.setPending(groupKey, targets)
	}

	totalTargets := len(targets)
	for len(targets) > 0 {
		target := targets[0]
		uid := target.uid
		err := r.Delete(ctx, &corev1.Pod{
			Name:      target.name,
			Namespace: pod.Namespace,
		}, client.Preconditions{UID: &uid})
		if err != nil && !apierrors.IsNotFound(err) {
			done, checkErr := r.isTargetAlreadyGone(ctx, pod.Namespace, target, err)
			if checkErr != nil {
				r.setPending(groupKey, targets)
				return ctrl.Result{}, checkErr
			}
			if !done {
				r.setPending(groupKey, targets)
				return ctrl.Result{}, fmt.Errorf("delete Grove multinode peer %s/%s: %w", pod.Namespace, target.name, err)
			}
		}
		targets = targets[1:]
	}

	r.finishCascade(groupKey)
	log.FromContext(ctx).Info("cascade-deleted Grove multinode group after container restart",
		"trigger", pod.Name, "pcsg", replica.pcsg.Name, "pcsgReplica", replica.replicaIndex, "podCount", totalTargets)
	if r.recorder != nil {
		r.recorder.Eventf(&pod, nil, corev1.EventTypeWarning, "MultinodeRestartCascade", "Delete",
			"Container restarted in Pod %s; deleted %d pods in Grove group (%s replica %s)",
			pod.Name, totalTargets, replica.pcsg.Name, replica.replicaIndex)
	}
	return ctrl.Result{}, nil
}

func (r *groveMultinodeRestartReconciler) isTargetAlreadyGone(ctx context.Context, namespace string, target podDeleteTarget, deleteErr error) (bool, error) {
	if !apierrors.IsConflict(deleteErr) {
		return false, nil
	}
	var current corev1.Pod
	if err := r.Get(ctx, types.NamespacedName{Namespace: namespace, Name: target.name}, &current); err != nil {
		if apierrors.IsNotFound(err) {
			return true, nil
		}
		return false, err
	}
	return current.UID != target.uid || !current.DeletionTimestamp.IsZero(), nil
}

func (r *groveMultinodeRestartReconciler) snapshotReplicaTargets(ctx context.Context, trigger *corev1.Pod, replica *grovePodReplica) ([]podDeleteTarget, error) {
	groupSelector := client.MatchingLabels{
		commonconsts.KubeLabelDynamoGraphDeploymentName: replica.dgd.Name,
		commonconsts.KubeLabelDynamoComponent:           replica.componentName,
		commonconsts.KubeLabelDynamoNamespace:           trigger.Labels[commonconsts.KubeLabelDynamoNamespace],
		commonconsts.GroveLabelPCSG:                     replica.pcsg.Name,
		commonconsts.GroveLabelPCSGReplicaIndex:         replica.replicaIndex,
	}

	var groupPods corev1.PodList
	if err := r.List(ctx, &groupPods, client.InNamespace(trigger.Namespace), groupSelector); err != nil {
		return nil, fmt.Errorf("list Grove multinode group pods: %w", err)
	}

	verifiedCliques := make(map[types.UID]bool)
	peers := make([]podDeleteTarget, 0, len(groupPods.Items))
	var triggerTarget *podDeleteTarget
	for i := range groupPods.Items {
		member := &groupPods.Items[i]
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
	clique, ok, err := r.resolveOwningPodClique(ctx, pod)
	if err != nil || !ok {
		return nil, false, err
	}
	componentName := clique.Labels[commonconsts.KubeLabelDynamoComponent]
	replicaIndex := clique.Labels[commonconsts.GroveLabelPCSGReplicaIndex]
	if componentName == "" || replicaIndex == "" {
		return nil, false, nil
	}

	pcsgRef := metav1.GetControllerOf(clique)
	if !isGroveOwnerRef(pcsgRef, "PodCliqueScalingGroup") {
		return nil, false, nil
	}
	var pcsg grovev1alpha1.PodCliqueScalingGroup
	if err := r.Get(ctx, types.NamespacedName{Namespace: pod.Namespace, Name: pcsgRef.Name}, &pcsg); err != nil {
		if apierrors.IsNotFound(err) {
			return nil, false, nil
		}
		return nil, false, fmt.Errorf("get PodCliqueScalingGroup %s/%s: %w", pod.Namespace, pcsgRef.Name, err)
	}
	if pcsg.UID != pcsgRef.UID {
		return nil, false, nil
	}

	pcsRef := metav1.GetControllerOf(&pcsg)
	if !isGroveOwnerRef(pcsRef, "PodCliqueSet") {
		return nil, false, nil
	}
	var pcs grovev1alpha1.PodCliqueSet
	if err := r.Get(ctx, types.NamespacedName{Namespace: pod.Namespace, Name: pcsRef.Name}, &pcs); err != nil {
		if apierrors.IsNotFound(err) {
			return nil, false, nil
		}
		return nil, false, fmt.Errorf("get PodCliqueSet %s/%s: %w", pod.Namespace, pcsRef.Name, err)
	}
	if pcs.UID != pcsRef.UID {
		return nil, false, nil
	}

	dgdRef := metav1.GetControllerOf(&pcs)
	if !isDGDOwnerRef(dgdRef) {
		return nil, false, nil
	}
	var dgd nvidiacomv1beta1.DynamoGraphDeployment
	if err := r.Get(ctx, types.NamespacedName{Namespace: pod.Namespace, Name: dgdRef.Name}, &dgd); err != nil {
		if apierrors.IsNotFound(err) {
			return nil, false, nil
		}
		return nil, false, fmt.Errorf("get DynamoGraphDeployment %s/%s: %w", pod.Namespace, dgdRef.Name, err)
	}
	if dgd.UID != dgdRef.UID || !dgd.DeletionTimestamp.IsZero() {
		return nil, false, nil
	}

	return &grovePodReplica{
		dgd:           &dgd,
		pcsg:          &pcsg,
		componentName: componentName,
		replicaIndex:  replicaIndex,
	}, true, nil
}

func (r *groveMultinodeRestartReconciler) podBelongsToReplica(
	ctx context.Context,
	pod *corev1.Pod,
	pcsgUID types.UID,
	replicaIndex string,
	verifiedCliques map[types.UID]bool,
) (bool, error) {
	cliqueRef := metav1.GetControllerOf(pod)
	if !isGroveOwnerRef(cliqueRef, "PodClique") {
		return false, nil
	}
	if ok, cached := verifiedCliques[cliqueRef.UID]; cached {
		return ok, nil
	}
	clique, ok, err := r.resolveOwningPodClique(ctx, pod)
	if err != nil {
		return false, err
	}
	belongs := false
	if ok && clique.Labels[commonconsts.GroveLabelPCSGReplicaIndex] == replicaIndex {
		pcsgRef := metav1.GetControllerOf(clique)
		belongs = isGroveOwnerRef(pcsgRef, "PodCliqueScalingGroup") && pcsgRef.UID == pcsgUID
	}
	verifiedCliques[cliqueRef.UID] = belongs
	return belongs, nil
}

func (r *groveMultinodeRestartReconciler) resolveOwningPodClique(ctx context.Context, pod *corev1.Pod) (*grovev1alpha1.PodClique, bool, error) {
	cliqueRef := metav1.GetControllerOf(pod)
	if !isGroveOwnerRef(cliqueRef, "PodClique") {
		return nil, false, nil
	}
	var clique grovev1alpha1.PodClique
	if err := r.Get(ctx, types.NamespacedName{Namespace: pod.Namespace, Name: cliqueRef.Name}, &clique); err != nil {
		if apierrors.IsNotFound(err) {
			return nil, false, nil
		}
		return nil, false, fmt.Errorf("get PodClique %s/%s: %w", pod.Namespace, cliqueRef.Name, err)
	}
	if clique.UID != cliqueRef.UID {
		return nil, false, nil
	}
	return &clique, true, nil
}

func (r *groveMultinodeRestartReconciler) isOptedInMultinodeComponent(ctx context.Context, replica *grovePodReplica) bool {
	optIn, hasOptIn := replica.dgd.Annotations[commonconsts.KubeAnnotationGroveRecreateGroupOnPodRestart]
	if !hasOptIn || optIn == "false" {
		return false
	}
	if optIn != commonconsts.KubeLabelValueTrue {
		log.FromContext(ctx).Info("ignoring unrecognized Grove multinode restart cascade annotation value",
			"dgd", replica.dgd.Name, "annotation", commonconsts.KubeAnnotationGroveRecreateGroupOnPodRestart, "value", optIn)
		return false
	}
	for i := range replica.dgd.Spec.Components {
		comp := &replica.dgd.Spec.Components[i]
		if comp.ComponentName != replica.componentName {
			continue
		}
		return comp.GetNumberOfNodes() > 1 &&
			!comp.IsInterPodGMSEnabled() &&
			!comp.IsInterPodFailoverEnabled() &&
			!comp.IsLPX()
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

func (r *groveMultinodeRestartReconciler) effectiveCooldown() time.Duration {
	if r.cooldown == 0 {
		return defaultMultinodeRestartCascadeCooldown
	}
	return r.cooldown
}

func (r *groveMultinodeRestartReconciler) currentTime() time.Time {
	if r.now == nil {
		return time.Now()
	}
	return r.now()
}

func (r *groveMultinodeRestartReconciler) cooldownRemaining(key string) time.Duration {
	cooldown := r.effectiveCooldown()
	now := r.currentTime()

	r.mu.Lock()
	defer r.mu.Unlock()
	for k, ts := range r.lastCascade {
		if now.Sub(ts) >= cooldown {
			delete(r.lastCascade, k)
		}
	}
	if prev, ok := r.lastCascade[key]; ok {
		if remaining := cooldown - now.Sub(prev); remaining > 0 {
			return remaining
		}
	}
	return 0
}

func (r *groveMultinodeRestartReconciler) getPending(key string) ([]podDeleteTarget, bool) {
	r.mu.Lock()
	defer r.mu.Unlock()
	targets, ok := r.pending[key]
	if !ok || len(targets) == 0 {
		return nil, false
	}
	out := make([]podDeleteTarget, len(targets))
	copy(out, targets)
	return out, true
}

func (r *groveMultinodeRestartReconciler) setPending(key string, targets []podDeleteTarget) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.pending == nil {
		r.pending = make(map[string][]podDeleteTarget)
	}
	cp := make([]podDeleteTarget, len(targets))
	copy(cp, targets)
	r.pending[key] = cp
}

func (r *groveMultinodeRestartReconciler) finishCascade(key string) {
	cooldown := r.effectiveCooldown()
	now := r.currentTime()

	r.mu.Lock()
	defer r.mu.Unlock()
	delete(r.pending, key)
	if r.lastCascade == nil {
		r.lastCascade = make(map[string]time.Time)
	}
	for k, ts := range r.lastCascade {
		if now.Sub(ts) >= cooldown {
			delete(r.lastCascade, k)
		}
	}
	r.lastCascade[key] = now
}

func isGroveOwnerRef(ref *metav1.OwnerReference, kind string) bool {
	return ref != nil &&
		ref.Kind == kind &&
		(ref.APIVersion == grovev1alpha1.SchemeGroupVersion.String() ||
			ref.APIVersion == grovev1beta1.SchemeGroupVersion.String())
}

func isDGDOwnerRef(ref *metav1.OwnerReference) bool {
	return ref != nil &&
		ref.Kind == "DynamoGraphDeployment" &&
		(ref.APIVersion == nvidiacomv1beta1.GroupVersion.String() ||
			ref.APIVersion == nvidiacomv1alpha1.GroupVersion.String())
}

func isGroveMultinodeRestartEligible(pod *corev1.Pod) bool {
	if pod == nil || !pod.DeletionTimestamp.IsZero() {
		return false
	}
	labels := pod.Labels
	return labels[commonconsts.KubeLabelDynamoNamespace] != "" &&
		labels[commonconsts.GroveLabelPCSG] != "" &&
		labels[commonconsts.GroveLabelPCSGReplicaIndex] != "" &&
		isGroveOwnerRef(metav1.GetControllerOf(pod), "PodClique")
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
