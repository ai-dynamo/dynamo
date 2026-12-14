/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package controller

import (
	"context"
	"errors"
	"fmt"
	"time"

	nvidiacomv1beta1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	commonconsts "github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	grovev1alpha1 "github.com/ai-dynamo/grove/operator/api/core/v1alpha1"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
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

// Grove labels that together uniquely identify an "engine group" — the set of
// pods (one per rank in multi-node, or a single pod in single-node) that share
// the same pod index within a PCSG replica. When any one of them terminates,
// the whole group must be torn down so Grove can recreate it as a healthy unit.
const (
	groveLabelPCSG             = "grove.io/podcliquescalinggroup"
	groveLabelPCSGReplicaIndex = "grove.io/podcliquescalinggroup-replica-index"
	groveLabelPodIndex         = "grove.io/podclique-pod-index"
)

// failoverCascadeReconciler watches GMS failover pods (restartPolicy: Never)
// and cascade-deletes all pods in the same engine group when any member
// reaches a terminal phase (Failed or Succeeded). This ensures broken
// distributed inference groups are restarted cleanly by Grove.
//
// Only pods carrying the Dynamo failover engine-group-member label are
// considered; see failoverCascadePredicate.
type failoverCascadeReconciler struct {
	client.Client
	recorder events.EventRecorder

	pending pendingCascades
}

// +kubebuilder:rbac:groups=core,resources=pods,verbs=get;list;watch;delete
// +kubebuilder:rbac:groups=nvidia.com,resources=dynamographdeployments,verbs=get;list;watch
// +kubebuilder:rbac:groups=grove.io,resources=podcliques;podcliquescalinggroups;podcliquesets,verbs=get;list;watch

// Reconcile is called whenever a failover-eligible pod transitions to a
// terminal phase (see failoverCascadePredicate).
//
// Targets must be Grove-owned by the trigger's scaling group UID and replica; they are
// frozen and deleted with a UID precondition, so a retry after a partial failure does
// not delete a replacement Pod. A pending cascade is finished even if the trigger is
// deleted or replaced meanwhile, and dropped if the trigger loses its member label.
// The frozen set is in memory: after an operator restart the trigger is snapshotted again.
func (r *failoverCascadeReconciler) Reconcile(ctx context.Context, req ctrl.Request) (ctrl.Result, error) {
	logger := log.FromContext(ctx)

	var pod corev1.Pod
	triggerFound := true
	if err := r.Get(ctx, req.NamespacedName, &pod); err != nil {
		if !apierrors.IsNotFound(err) {
			return ctrl.Result{}, err
		}
		triggerFound = false
	}

	cascade, hasPending := r.pending.lookup(req.NamespacedName)
	sameTrigger := triggerFound && hasPending && pod.UID == cascade.triggerUID
	if sameTrigger && pod.Labels[commonconsts.KubeLabelDynamoFailoverEngineGroupMember] != commonconsts.KubeLabelValueTrue {
		// Unlabeling the trigger (e.g. manual quarantine) also stops a partly done cascade.
		r.pending.set(req.NamespacedName, nil)
		logger.Info("failover pod lost its engine-group-member label, dropping pending cascade",
			"pod", pod.Name, "pcsg", cascade.pcsgName, "pcsgReplica", cascade.replicaIndex)
		return ctrl.Result{}, nil
	}
	if !hasPending {
		if !triggerFound {
			return ctrl.Result{}, nil
		}
		frozen, ok, err := r.snapshotEngineGroup(ctx, &pod)
		if errors.Is(err, errCascadeOwnerPending) {
			return ctrl.Result{RequeueAfter: 5 * time.Second}, nil
		}
		if err != nil || !ok {
			return ctrl.Result{}, err
		}
		cascade = frozen
		r.pending.set(req.NamespacedName, &cascade)
		sameTrigger = true
	}
	podIndex := pod.Labels[groveLabelPodIndex]

	// Force delete (grace=0) intentionally: the distributed inference group is
	// already broken when we get here, so giving the surviving engines a SIGTERM
	// window only delays Grove's recreation of the cohort and risks leaving
	// half-torn-down NCCL/CUDA IPC state and stale UDS sockets on the shared
	// hostPath. We deliberately skip preStop hooks and the graceful shutdown
	// window; do NOT soften this to a positive grace period.
	remaining, deleted, err := deleteFrozenTargets(ctx, r.Client, req.Namespace, cascade.targets, client.GracePeriodSeconds(0))
	cascade.deleted = cascade.deleted || deleted
	if err != nil {
		cascade.targets = remaining
		r.pending.set(req.NamespacedName, &cascade)
		return ctrl.Result{}, fmt.Errorf("cascade-delete pod %s/%s (uid %s) in engine group (pcsg=%s, replica=%s, index=%s): %w",
			req.Namespace, remaining[0].name, remaining[0].uid, cascade.pcsgName, cascade.replicaIndex, podIndex, err)
	}
	r.pending.set(req.NamespacedName, nil)

	if !sameTrigger {
		logger.Info("finished pending cascade after its trigger pod was deleted or replaced",
			"trigger", req.Name,
			"pcsg", cascade.pcsgName,
			"pcsgReplica", cascade.replicaIndex,
			"podsThisAttempt", len(cascade.targets),
		)
		// A Pod that now has the trigger's name is a different Pod; reconcile it on its own.
		return ctrl.Result{Requeue: triggerFound}, nil
	}

	logger.Info("cascade-deleted engine group",
		"trigger", pod.Name,
		"pcsg", cascade.pcsgName,
		"pcsgReplica", cascade.replicaIndex,
		"podIndex", podIndex,
		"podsThisAttempt", len(cascade.targets),
	)
	if cascade.deleted {
		r.recorder.Eventf(&pod, nil, corev1.EventTypeWarning, "FailoverCascade", "Delete",
			"Pod %s terminated (phase=%s); cascade-deleted engine group (pcsg=%s, replica=%s, index=%s)",
			pod.Name, pod.Status.Phase, cascade.pcsgName, cascade.replicaIndex, podIndex,
		)
	}

	return ctrl.Result{}, nil
}

// snapshotEngineGroup returns the verified engine-group members to delete, or false
// when the trigger is not an eligible, Grove-owned, terminal group member.
func (r *failoverCascadeReconciler) snapshotEngineGroup(ctx context.Context, pod *corev1.Pod) (pendingCascade, bool, error) {
	logger := log.FromContext(ctx)

	if !isTerminalPhase(pod.Status.Phase) {
		return pendingCascade{}, false, nil
	}

	// Between predicate evaluation and reconcile execution, another reconcile
	// may have already cascade-deleted this pod. The pod still exists in the
	// API server but is marked for deletion — skip it.
	if pod.DeletionTimestamp != nil {
		return pendingCascade{}, false, nil
	}

	// Defensive re-check of the engine-group-member label: the predicate
	// already filters on it at the informer layer, but labels can be removed
	// between predicate evaluation and reconcile. We never want to cascade-
	// delete a pod that has been explicitly unlabeled (e.g. an operator
	// manually quarantining a pod).
	if pod.Labels[commonconsts.KubeLabelDynamoFailoverEngineGroupMember] != commonconsts.KubeLabelValueTrue {
		return pendingCascade{}, false, nil
	}

	pcsg := pod.Labels[groveLabelPCSG]
	pcsgReplica := pod.Labels[groveLabelPCSGReplicaIndex]
	podIndex := pod.Labels[groveLabelPodIndex]
	if pcsg == "" || pcsgReplica == "" || podIndex == "" {
		logger.Info("failover pod missing Grove labels, skipping cascade",
			"pod", pod.Name,
			groveLabelPCSG, pcsg,
			groveLabelPCSGReplicaIndex, pcsgReplica,
			groveLabelPodIndex, podIndex,
		)
		return pendingCascade{}, false, nil
	}

	// The labels must name the scaling group and replica the owner chain proves;
	// a Pod with copied labels and no Grove owner never starts a cascade.
	replica, ok, err := resolvePodReplica(ctx, r.Client, pod, true)
	if err != nil {
		return pendingCascade{}, false, err
	}
	if !ok || replica.pcsg.Name != pcsg || replica.replicaIndex != pcsgReplica {
		logger.Info("failover pod is not owned by its labeled Grove scaling group replica, skipping cascade",
			"pod", pod.Name,
			groveLabelPCSG, pcsg,
			groveLabelPCSGReplicaIndex, pcsgReplica,
		)
		return pendingCascade{}, false, nil
	}

	// The label selector keeps GMS weight-server Pods (no member label) and
	// other engine groups out; ownership then excludes Pods with copied labels.
	var candidates corev1.PodList
	if err := r.List(ctx, &candidates, client.InNamespace(pod.Namespace), client.MatchingLabels{
		commonconsts.KubeLabelDynamoFailoverEngineGroupMember: commonconsts.KubeLabelValueTrue,
		groveLabelPCSG:             pcsg,
		groveLabelPCSGReplicaIndex: pcsgReplica,
		groveLabelPodIndex:         podIndex,
	}); err != nil {
		return pendingCascade{}, false, fmt.Errorf("list engine group pods: %w", err)
	}
	// Peers already terminating with a positive grace period stay targets, so the
	// zero-grace delete in Reconcile shortens their grace period.
	targets, err := freezeReplicaTargets(ctx, r.Client, pod, candidates.Items, replica.pcsg.UID, replica.replicaIndex, true, true)
	if err != nil || len(targets) == 0 {
		return pendingCascade{}, false, err
	}

	return pendingCascade{
		dgd: replica.dgd, triggerUID: pod.UID, pcsgName: replica.pcsg.Name,
		replicaIndex: replica.replicaIndex, targets: targets,
	}, true, nil
}

func (r *failoverCascadeReconciler) setupWithManager(mgr ctrl.Manager) error {
	return ctrl.NewControllerManagedBy(mgr).
		Named("gms-failover-cascade").
		For(&corev1.Pod{}, builder.WithPredicates(failoverCascadePredicate())).
		Watches(&grovev1alpha1.PodClique{}, handler.EnqueueRequestsFromMapFunc(r.enqueueFailoverPods), builder.WithPredicates(predicate.ResourceVersionChangedPredicate{})).
		Watches(&grovev1alpha1.PodCliqueScalingGroup{}, handler.EnqueueRequestsFromMapFunc(r.enqueueFailoverPods), builder.WithPredicates(predicate.ResourceVersionChangedPredicate{})).
		Watches(&grovev1alpha1.PodCliqueSet{}, handler.EnqueueRequestsFromMapFunc(r.enqueueFailoverPods), builder.WithPredicates(predicate.ResourceVersionChangedPredicate{})).
		Watches(&nvidiacomv1beta1.DynamoGraphDeployment{}, handler.EnqueueRequestsFromMapFunc(r.enqueueFailoverPods), builder.WithPredicates(predicate.ResourceVersionChangedPredicate{})).
		Complete(r)
}

// enqueueFailoverPods retries terminal members when an owner becomes visible or changes.
func (r *failoverCascadeReconciler) enqueueFailoverPods(ctx context.Context, owner client.Object) []reconcile.Request {
	// Owner chains may still be incomplete, so select members within the owner namespace.
	var pods corev1.PodList
	if err := r.List(ctx, &pods, client.InNamespace(owner.GetNamespace()), client.MatchingLabels{
		commonconsts.KubeLabelDynamoFailoverEngineGroupMember: commonconsts.KubeLabelValueTrue,
	}); err != nil {
		log.FromContext(ctx).Error(err, "list failover pods for owner change")
		return nil
	}

	// Running members cannot start a cascade.
	requests := make([]reconcile.Request, 0, len(pods.Items))
	for i := range pods.Items {
		if isTerminalPhase(pods.Items[i].Status.Phase) {
			requests = append(requests, reconcile.Request{NamespacedName: client.ObjectKeyFromObject(&pods.Items[i])})
		}
	}
	return requests
}

func isTerminalPhase(phase corev1.PodPhase) bool {
	return phase == corev1.PodFailed || phase == corev1.PodSucceeded
}

// failoverCascadePredicate keeps the reconcile queue minimal by filtering
// events at the informer level, before they ever reach Reconcile.
//
// It accepts only pods carrying the Dynamo failover engine-group-member label
// and only when they reach a terminal phase:
//
//   - CreateFunc handles an informer observing an already-terminal pod.
//   - UpdateFunc handles a transition into a terminal phase.
//   - DeleteFunc and GenericFunc suppress events that cannot initiate failover.
func failoverCascadePredicate() predicate.Predicate {
	isEligible := func(labels map[string]string) bool {
		return labels[commonconsts.KubeLabelDynamoFailoverEngineGroupMember] == commonconsts.KubeLabelValueTrue
	}

	return predicate.Funcs{
		CreateFunc: func(e event.CreateEvent) bool {
			if !isEligible(e.Object.GetLabels()) {
				return false
			}
			pod, ok := e.Object.(*corev1.Pod)
			if !ok {
				return false
			}
			return isTerminalPhase(pod.Status.Phase)
		},
		DeleteFunc: func(event.DeleteEvent) bool {
			return false
		},
		GenericFunc: func(event.GenericEvent) bool {
			return false
		},
		UpdateFunc: func(e event.UpdateEvent) bool {
			if !isEligible(e.ObjectNew.GetLabels()) || e.ObjectNew.GetDeletionTimestamp() != nil {
				return false
			}
			newPod, ok := e.ObjectNew.(*corev1.Pod)
			if !ok {
				return false
			}
			oldPod, ok := e.ObjectOld.(*corev1.Pod)
			if !ok {
				return false
			}
			return !isTerminalPhase(oldPod.Status.Phase) && isTerminalPhase(newPod.Status.Phase)
		},
	}
}
