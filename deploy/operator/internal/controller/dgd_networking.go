// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package controller

import (
	"context"
	"errors"
	"maps"
	"strings"
	"time"

	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/controller/networking"
	authv1 "k8s.io/api/authorization/v1"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/equality"
	"k8s.io/apimachinery/pkg/api/meta"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/event"
	"sigs.k8s.io/controller-runtime/pkg/log"
	"sigs.k8s.io/controller-runtime/pkg/predicate"
)

const networkingResolved = "NetworkingResolved"

func (r *DynamoGraphDeploymentReconciler) networkReconciler() networking.Reconciler {
	// An optional cluster-wide informer can block cache sync indefinitely on forbidden reads.
	// Read discovery APIs directly to surface permission errors on the affected graph.
	reader := r.APIReader
	if reader == nil {
		reader = r.Client
	}
	n := networking.Reconciler{Reader: reader, Writer: r.Client, DRA: r.RuntimeConfig.Gate.DRA}
	if r.Config != nil {
		n.Profiles = r.Config.NetworkProfiles
		n.Auto = r.Config.AutoNetworking
	}
	return n
}

// resolveNetworking gates every workload mutation. dgd and rollout must be non-nil.
// A nil result means the program must return with the current workers untouched.
func (r *workloadProgramResult) resolveNetworking(ctx context.Context, dgd *v1beta1.DynamoGraphDeployment, n networking.Reconciler, rollout *dgdWorkerRolloutReconciler) *v1beta1.DynamoGraphDeployment {
	rollout.primary = nil
	explicit := dgd.Spec.Experimental != nil && dgd.Spec.Experimental.Networking != nil
	previous := meta.FindStatusCondition(r.Status.Conditions, networkingResolved)
	// Only graphs enrolled automatically retain the decision when className is absent.
	disabled := explicit && dgd.Spec.Experimental.Networking.ClassName == "disabled"
	if disabled || !explicit && previous != nil && !strings.HasPrefix(previous.Reason, "Auto") {
		meta.RemoveStatusCondition(&r.Status.Conditions, networkingResolved)
		rollout.primary = dgd
		return networking.OrdinaryWorkers(dgd)
	}
	if !explicit && previous == nil {
		// An install upgrade must not opt existing graphs into a new rollout.
		if !n.Auto || !currentWorkerHashes(dgd).empty() || dgd.Status.ObservedGeneration != 0 || len(dgd.Status.Components) > 0 || !networking.AutomaticCandidate(dgd) {
			graph := networking.OrdinaryWorkers(dgd)
			if graph != dgd {
				rollout.primary = dgd
			}
			return graph
		}

		// Persist enrollment before writing a rollout hash, even across an interrupted reconcile.
		meta.SetStatusCondition(&r.Status.Conditions, metav1.Condition{Type: networkingResolved, Status: metav1.ConditionUnknown, Reason: "AutoDetecting", ObservedGeneration: dgd.Generation, Message: "Detecting network devices for new workers"})
		r.RequeueAfter = time.Millisecond
		return nil
	}
	if !explicit && previous.Reason == "AutoNoFabric" {
		previous.ObservedGeneration = dgd.Generation
		rollout.primary = dgd
		return networking.OrdinaryWorkers(dgd)
	}

	// Revisit missing optional APIs and permission changes that may not produce a watch event.
	r.RequeueAfter = time.Minute
	rendered, message, err := n.Reconcile(ctx, dgd)
	condition := metav1.Condition{Type: networkingResolved, ObservedGeneration: dgd.Generation, Status: metav1.ConditionTrue, Reason: "Resolved", Message: message}
	if !explicit && errors.Is(err, networking.ErrNoFabric) && previous.Reason == "AutoDetecting" {
		// A graph that starts without a fabric keeps ordinary workers, including on later updates.
		condition.Status = metav1.ConditionFalse
		condition.Reason = "NoFabric"
		condition.Message = "No high-speed fabric advertised, using ordinary worker settings"
		r.RequeueAfter = 0
		rendered = networking.OrdinaryWorkers(dgd)
		rollout.primary = dgd
	} else if errors.Is(err, networking.ErrDomainPending) {
		// A driver-managed channel can appear after its domain. Keep the current workers during that gap.
		condition.Status = metav1.ConditionUnknown
		condition.Reason = "ComputeDomainPending"
		condition.Message = err.Error()
		r.RequeueAfter = 5 * time.Second
	} else if err != nil {
		condition.Status = metav1.ConditionFalse
		condition.Reason = "NetworkingUnresolved"
		condition.Message = err.Error()
		r.Fail(dgd.Generation, "NetworkingUnresolved", err)
		r.Status.State = v1beta1.DGDStatePending
		r.RequeueAfter = 15 * time.Second
	} else {
		rollout.primary = dgd
	}
	if !explicit {
		condition.Reason = "Auto" + condition.Reason
	}
	// Report changes once, including the first driver channel wait, without logging user arguments.
	if meta.SetStatusCondition(&r.Status.Conditions, condition) && (err == nil || errors.Is(err, networking.ErrDomainPending)) {
		log.FromContext(ctx).Info("Worker networking decision", "graph", client.ObjectKeyFromObject(dgd), "reason", condition.Reason, "decision", condition.Message)
	}
	return rendered
}

// canWatchNetworkResource prevents optional informers blocking startup on restricted installs.
// writer must be non-nil. Missing permissions remain visible via per-graph discovery.
func canWatchNetworkResource(writer client.Writer, group, resource, namespace string) bool {
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()
	for _, verb := range []string{"list", "watch"} {
		review := &authv1.SelfSubjectAccessReview{}
		review.Spec.ResourceAttributes = &authv1.ResourceAttributes{Group: group, Resource: resource, Namespace: namespace, Verb: verb}
		if err := writer.Create(ctx, review); err != nil || !review.Status.Allowed {
			return false
		}
	}
	return true
}

// networkNodeChanges ignores heartbeats that cannot change resolution.
func networkNodeChanges() predicate.Predicate {
	return predicate.Funcs{UpdateFunc: func(e event.UpdateEvent) bool {
		old, next := e.ObjectOld.(*corev1.Node), e.ObjectNew.(*corev1.Node)
		return old.Spec.ProviderID != next.Spec.ProviderID || old.Spec.Unschedulable != next.Spec.Unschedulable ||
			!maps.Equal(old.Labels, next.Labels) || !equality.Semantic.DeepEqual(old.Status.Allocatable, next.Status.Allocatable)
	}}
}
