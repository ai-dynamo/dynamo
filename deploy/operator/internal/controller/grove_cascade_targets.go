/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package controller

// Grove ownership checks and frozen per-Pod deletion for the Pod cascade controllers.
// Labels are only a lookup key; the controller owner chain decides what may be deleted.

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"sync"

	nvidiacomv1beta1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	commonconsts "github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	grovev1alpha1 "github.com/ai-dynamo/grove/operator/api/core/v1alpha1"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"sigs.k8s.io/controller-runtime/pkg/client"
)

var errCascadeOwnerPending = errors.New("cascade owner has not appeared in the cache")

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
	// deleted records whether any attempt has deleted a target.
	deleted bool
}

type grovePodReplica struct {
	dgd           *nvidiacomv1beta1.DynamoGraphDeployment
	pcsg          *grovev1alpha1.PodCliqueScalingGroup
	componentName string
	replicaIndex  string
}

// pendingCascades keeps a partly deleted cascade's frozen targets, keyed by trigger Pod,
// so a retry never re-selects replacements. In memory only: an operator restart drops it.
type pendingCascades struct {
	mu      sync.Mutex
	pending map[types.NamespacedName]pendingCascade
}

func (p *pendingCascades) get(key types.NamespacedName, uid types.UID) (pendingCascade, bool) {
	p.mu.Lock()
	defer p.mu.Unlock()
	cascade, ok := p.pending[key]
	if !ok || cascade.triggerUID != uid {
		delete(p.pending, key)
		return pendingCascade{}, false
	}
	return cascade, true
}

// lookup returns the pending cascade for a trigger Pod name, whatever Pod has that name now.
func (p *pendingCascades) lookup(key types.NamespacedName) (pendingCascade, bool) {
	p.mu.Lock()
	defer p.mu.Unlock()
	cascade, ok := p.pending[key]
	return cascade, ok
}

func (p *pendingCascades) set(key types.NamespacedName, cascade *pendingCascade) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if cascade == nil {
		delete(p.pending, key)
		return
	}
	if p.pending == nil {
		p.pending = make(map[types.NamespacedName]pendingCascade)
	}
	p.pending[key] = *cascade
}

// deleteFrozenTargets deletes each target in order with a UID precondition and reports
// whether any delete succeeded. On failure it returns the targets not yet deleted,
// starting with the one that failed.
func deleteFrozenTargets(ctx context.Context, c client.Client, namespace string, targets []podDeleteTarget, opts ...client.DeleteOption) ([]podDeleteTarget, bool, error) {
	deleted := false
	for i, target := range targets {
		uid := target.uid
		deleteOpts := append([]client.DeleteOption{client.Preconditions{UID: &uid}}, opts...)
		err := c.Delete(ctx, &corev1.Pod{Namespace: namespace, Name: target.name}, deleteOpts...)
		if err == nil {
			deleted = true
			continue
		}
		if apierrors.IsNotFound(err) {
			continue
		}
		if gone, checkErr := isTargetAlreadyGone(ctx, c, namespace, target, err); checkErr == nil && gone {
			continue
		} else if checkErr != nil {
			err = checkErr
		}
		return targets[i:], deleted, err
	}
	return nil, deleted, nil
}

func isTargetAlreadyGone(ctx context.Context, c client.Reader, namespace string, target podDeleteTarget, deleteErr error) (bool, error) {
	if !apierrors.IsConflict(deleteErr) {
		return false, nil
	}
	var current corev1.Pod
	if err := c.Get(ctx, types.NamespacedName{Namespace: namespace, Name: target.name}, &current); err != nil {
		return apierrors.IsNotFound(err), client.IgnoreNotFound(err)
	}
	return current.UID != target.uid || !current.DeletionTimestamp.IsZero(), nil
}

// freezeReplicaTargets keeps candidates owned by the scaling group UID and replica, peers
// first and the trigger last, so a retry keeps the trigger alive until its peers are gone.
// Terminating candidates are skipped, unless keepGraceful is set and their deletion grace
// period is positive, so that a zero-grace delete can shorten it. With waitForOwner,
// an unresolved peer blocks the whole snapshot until its owner can be checked.
func freezeReplicaTargets(ctx context.Context, c client.Reader, trigger *corev1.Pod, candidates []corev1.Pod, pcsgUID types.UID, replicaIndex string, keepGraceful, waitForOwner bool) ([]podDeleteTarget, error) {
	verifiedCliques := make(map[types.UID]bool)
	peers := make([]podDeleteTarget, 0, len(candidates))
	var triggerTarget *podDeleteTarget
	for i := range candidates {
		member := &candidates[i]
		if !member.DeletionTimestamp.IsZero() && (!keepGraceful || !hasPositiveDeletionGrace(member)) {
			continue
		}
		belongs, err := podBelongsToReplica(ctx, c, member, pcsgUID, replicaIndex, verifiedCliques, waitForOwner)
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
	if triggerTarget != nil {
		peers = append(peers, *triggerTarget)
	}
	return peers, nil
}

func hasPositiveDeletionGrace(pod *corev1.Pod) bool {
	return pod.DeletionGracePeriodSeconds != nil && *pod.DeletionGracePeriodSeconds > 0
}

// resolvePodReplica verifies the Pod -> PodClique -> PCSG -> PodCliqueSet -> DGD owner chain
// by UID. With waitForOwner, a referenced owner missing from the cache is pending;
// an absent reference, mismatched UID, or deleting DGD is not a member.
func resolvePodReplica(ctx context.Context, c client.Reader, pod *corev1.Pod, waitForOwner bool) (*grovePodReplica, bool, error) {
	var clique grovev1alpha1.PodClique
	if ok, err := getControllerOwner(ctx, c, pod, grovev1alpha1.SchemeGroupVersion.Group, "PodClique", &clique, waitForOwner); err != nil || !ok {
		return nil, false, err
	}
	componentName, replicaIndex := clique.Labels[commonconsts.KubeLabelDynamoComponent], clique.Labels[groveLabelPCSGReplicaIndex]
	if componentName == "" || replicaIndex == "" {
		return nil, false, nil
	}
	var pcsg grovev1alpha1.PodCliqueScalingGroup
	if ok, err := getControllerOwner(ctx, c, &clique, grovev1alpha1.SchemeGroupVersion.Group, "PodCliqueScalingGroup", &pcsg, waitForOwner); err != nil || !ok {
		return nil, false, err
	}
	var pcs grovev1alpha1.PodCliqueSet
	if ok, err := getControllerOwner(ctx, c, &pcsg, grovev1alpha1.SchemeGroupVersion.Group, "PodCliqueSet", &pcs, waitForOwner); err != nil || !ok {
		return nil, false, err
	}
	var dgd nvidiacomv1beta1.DynamoGraphDeployment
	if ok, err := getControllerOwner(ctx, c, &pcs, nvidiacomv1beta1.GroupVersion.Group, "DynamoGraphDeployment", &dgd, waitForOwner); err != nil || !ok || !dgd.DeletionTimestamp.IsZero() {
		return nil, false, err
	}
	return &grovePodReplica{dgd: &dgd, pcsg: &pcsg, componentName: componentName, replicaIndex: replicaIndex}, true, nil
}

func podBelongsToReplica(
	ctx context.Context,
	c client.Reader,
	pod *corev1.Pod,
	pcsgUID types.UID,
	replicaIndex string,
	verifiedCliques map[types.UID]bool,
	waitForOwner bool,
) (bool, error) {
	cliqueRef := metav1.GetControllerOf(pod)
	if !hasControllerOwner(cliqueRef, grovev1alpha1.SchemeGroupVersion.Group, "PodClique") {
		return false, nil
	}
	if ok, cached := verifiedCliques[cliqueRef.UID]; cached {
		return ok, nil
	}
	var clique grovev1alpha1.PodClique
	ok, err := getControllerOwner(ctx, c, pod, grovev1alpha1.SchemeGroupVersion.Group, "PodClique", &clique, waitForOwner)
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

func getControllerOwner(ctx context.Context, c client.Reader, child client.Object, group, kind string, dst client.Object, waitForOwner bool) (bool, error) {
	ref := metav1.GetControllerOf(child)
	if !hasControllerOwner(ref, group, kind) {
		return false, nil
	}
	if err := c.Get(ctx, types.NamespacedName{Namespace: child.GetNamespace(), Name: ref.Name}, dst); err != nil {
		if apierrors.IsNotFound(err) {
			if waitForOwner {
				return false, fmt.Errorf("%w: %s %s/%s", errCascadeOwnerPending, kind, child.GetNamespace(), ref.Name)
			}
			return false, nil
		}
		return false, fmt.Errorf("get %s %s/%s: %w", kind, child.GetNamespace(), ref.Name, err)
	}
	return dst.GetUID() == ref.UID, nil
}

func hasControllerOwner(ref *metav1.OwnerReference, group, kind string) bool {
	return ref != nil && ref.Kind == kind && strings.HasPrefix(ref.APIVersion, group+"/")
}
