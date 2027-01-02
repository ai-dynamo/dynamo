// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package dynamo

import (
	"cmp"
	"context"
	"fmt"
	"slices"

	v1beta1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	commonconsts "github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo/lpx"
	lpxv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo/lpx/scheduler/v1alpha1"
	grovecommon "github.com/ai-dynamo/grove/operator/api/common"
	groveconstants "github.com/ai-dynamo/grove/operator/api/common/constants"
	grovev1alpha1 "github.com/ai-dynamo/grove/operator/api/core/v1alpha1"
	"k8s.io/apimachinery/pkg/api/meta"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/utils/ptr"
	"sigs.k8s.io/controller-runtime/pkg/log"
)

func requestedAgents(requests map[string]*lpxv1alpha1.LPUPipelineRequest) map[string]bool {
	agents := make(map[string]bool, len(requests))
	for _, request := range requests {
		if local := request.Spec.NodeLocal; local != nil && request.DeletionTimestamp.IsZero() {
			agents[local.AgentPodCliqueRef.Name] = true
		}
	}
	return agents
}

// EvaluateLPXGroveReadiness evaluates every observed role and replica of one component group.
// source is non-nil and admitted; groupName and componentNames identify one entry
// from ComponentGroups. pcs and pcsg may be nil while materializing. The caller
// verifies ownership and deletion state before passing pclqs.
// Missing cliques are pending. Inputs remain read-only.
func EvaluateLPXGroveReadiness(ctx context.Context, source *v1beta1.DynamoGraphDeployment, groupName string, componentNames []string, pcs *grovev1alpha1.PodCliqueSet, pcsg *grovev1alpha1.PodCliqueScalingGroup, pclqs map[string]*grovev1alpha1.PodClique, requests map[string]*lpxv1alpha1.LPUPipelineRequest) GroveReadiness {
	agents := requestedAgents(requests)
	component := source.GetComponentByName(groupName)
	status := v1beta1.ComponentReplicaStatus{ComponentKind: v1beta1.ComponentKindPodCliqueScalingGroup}
	// Draft instances are counted from their own complete Agent cliques.
	statuses := make(map[string]v1beta1.ComponentReplicaStatus)
	for _, name := range componentNames {
		member := source.GetComponentByName(name)
		if member.ComponentName != component.ComponentName {
			statuses[member.ComponentName] = v1beta1.ComponentReplicaStatus{
				ComponentKind: v1beta1.ComponentKindPodClique,
			}
		}
	}
	verifiedAvailable := int32(0)
	completed := false
	result := func(ready bool, message string) GroveReadiness {
		if status.AvailableReplicas != nil {
			status.AvailableReplicas = new(min(*status.AvailableReplicas, verifiedAvailable))
		}
		statuses[component.ComponentName] = status
		if completed {
			setLPXRuntimeNamespaces(pcs, statuses)
		}
		return GroveReadiness{Ready: ready, Message: message, ComponentStatuses: statuses}
	}
	pending := func(message string) GroveReadiness {
		return result(false, message)
	}
	if pcs == nil {
		return pending("Waiting for the exact LPX PodCliqueSet")
	}
	hash := getAcceptedPCSRevisionHash(pcs)
	if hash == nil {
		return pending("Waiting for Grove to accept the LPX PodCliqueSet revision")
	}
	if pcsg == nil {
		return pending("Waiting for the LPX scaling group")
	}
	status.ComponentNames = []string{pcsg.Name}
	status.Replicas = pcsg.Status.Replicas
	status.AvailableReplicas = new(pcsg.Status.AvailableReplicas)
	groupObserved := ptr.Deref(pcsg.Status.ObservedGeneration, -1) == pcsg.Generation
	if groupObserved {
		status.ScheduledReplicas = new(pcsg.Status.ScheduledReplicas)
	}
	replicas := pcsg.Spec.Replicas
	groupCurrent := ptr.Deref(pcsg.Status.CurrentPodCliqueSetGenerationHash, "") == *hash
	if err := lpx.ValidateReplicas(replicas); err != nil {
		return pending(err.Error())
	}
	// Observe every member before returning so partial draft readiness remains visible.
	capacityMatches := ptr.Deref(component.Replicas, replicas) == replicas
	completed = groupObserved && groupCurrent && capacityMatches && groupFullyUpdated(pcsg, replicas)
	conductor := component.ComponentRole(v1beta1.ComponentRoleLPXConductor)
	var unreadyMessage, resizeMessage string
	for replica := range replicas {
		replicaReady, updated := groupCurrent, true
		for _, template := range pcs.Spec.Template.Cliques {
			if !slices.Contains(pcsg.Spec.CliqueNames, template.Name) {
				continue
			}
			name := grovecommon.GeneratePodCliqueName(grovecommon.ResourceNameReplica{Name: pcsg.Name, Replica: int(replica)}, template.Name)
			memberName := template.Labels[commonconsts.KubeLabelDynamoComponent]
			draft, isDraft := statuses[memberName]

			clique := pclqs[name]
			readiness := lpxCliqueReadiness(ctx, clique, name, *hash, isDraft)
			if workerCountPending(clique, template, conductor) {
				resizeMessage = cmp.Or(resizeMessage, fmt.Sprintf("Waiting for %s to apply the requested worker count", name))
			}
			if template.Annotations[lpxv1alpha1.PodRoleAnnotation] == lpxv1alpha1.PodRoleAgent && !agents[name] {
				readiness.ready = false
				readiness.reason = fmt.Sprintf("Waiting for the LPUPipelineRequest for %s", name)
			}
			updated = updated && lpxRevisionCurrent(readiness.revision)
			completed = completed && readiness.revision.hasCompletedAcceptedPCSRevision(hash)
			// Sum complete model instances, never physical Agent Pod counts.
			if isDraft {
				draft.ComponentNames = append(draft.ComponentNames, name)
				if readiness.status.ReadyReplicas != nil {
					draft.Replicas += readiness.status.Replicas
					draft.UpdatedReplicas += readiness.status.UpdatedReplicas
					draft.ScheduledReplicas = new(ptr.Deref(draft.ScheduledReplicas, 0) + ptr.Deref(readiness.status.ScheduledReplicas, 0))
					draft.ReadyReplicas = new(ptr.Deref(draft.ReadyReplicas, 0) + *readiness.status.ReadyReplicas)
				}
				statuses[memberName] = draft
			}
			if !readiness.ready {
				unreadyMessage = cmp.Or(unreadyMessage, readiness.reason)
				replicaReady = false
			}
		}
		if updated {
			status.UpdatedReplicas++
		}
		if replicaReady {
			verifiedAvailable++
		}
	}
	status.UpdatedReplicas = min(status.UpdatedReplicas, pcsg.Status.UpdatedReplicas)
	if !groupObserved {
		return pending("Waiting for the exact observed LPX scaling group")
	}
	if !groupCurrent {
		return pending("LPX scaling group has not applied the desired revision and capacity")
	}
	if unreadyMessage = cmp.Or(unreadyMessage, resizeMessage); unreadyMessage != "" {
		return pending(unreadyMessage)
	}
	if !capacityMatches {
		return pending("LPX scaling group has not applied the desired capacity")
	}
	return result(pcsgStatusReady(pcsg, replicas))
}

func workerCountPending(clique *grovev1alpha1.PodClique, template *grovev1alpha1.PodCliqueTemplateSpec, conductor *v1beta1.ComponentRoleSpec) bool {
	if conductor == nil || conductor.Replicas == nil || clique == nil || clique.Annotations[lpxv1alpha1.PodRoleAnnotation] != lpxv1alpha1.PodRoleCyborgWorker {
		return false
	}
	if clique.Labels[lpx.CyborgPlacementLabel] == lpx.CyborgPlacementPerFabricPod {
		return template.Spec.Replicas != *conductor.Replicas
	}
	return clique.Spec.Replicas != *conductor.Replicas
}

func lpxCliqueReadiness(ctx context.Context, pclq *grovev1alpha1.PodClique, name, hash string, draft bool) groveComponentReadiness {
	switch {
	case pclq == nil:
		return groveComponentReadiness{reason: fmt.Sprintf("Waiting for LPX role %s", name)}
	case pclq.Status.CurrentPodCliqueSetGenerationHash == nil || *pclq.Status.CurrentPodCliqueSetGenerationHash != hash:
		return groveComponentReadiness{reason: fmt.Sprintf("LPX role %s has not applied the desired revision", name)}
	case draft:
		return observeLPXRole(ctx, pclq)
	default:
		return podCliqueReadiness(pclq, log.FromContext(ctx))
	}
}

// observeLPXRole calculates readiness and complete-instance counts from a non-nil
// PodClique at the accepted PCS revision.
func observeLPXRole(ctx context.Context, pclq *grovev1alpha1.PodClique) groveComponentReadiness {
	role := groveComponentReadiness{}
	replicas := pclq.Spec.Replicas

	// A model instance is counted only after the complete build width is observed.
	readiness := podCliqueReadiness(pclq, log.FromContext(ctx))
	role.ready, role.reason, role.revision = readiness.ready, readiness.reason, readiness.revision
	if pclq.Status.ObservedGeneration == nil || *pclq.Status.ObservedGeneration != pclq.Generation {
		return role
	}
	if pclq.Status.Replicas >= replicas {
		role.status.Replicas = 1
	}
	if pclq.Status.UpdatedReplicas >= replicas {
		role.status.UpdatedReplicas = 1
	}
	scheduled, ready := int32(0), int32(0)
	if pclq.Status.ScheduledReplicas >= replicas || readiness.ready {
		scheduled = 1
	}
	if readiness.ready {
		ready = 1
	}
	role.status.ScheduledReplicas, role.status.ReadyReplicas = &scheduled, &ready
	return role
}

func pcsgStatusReady(pcsg *grovev1alpha1.PodCliqueScalingGroup, desiredReplicas int32) (bool, string) {
	if groupFullyUpdated(pcsg, desiredReplicas) &&
		pcsg.Status.AvailableReplicas == desiredReplicas {
		return true, ""
	}

	minAvailable := meta.FindStatusCondition(pcsg.Status.Conditions, groveconstants.ConditionTypeMinAvailableBreached)
	if minAvailable != nil && minAvailable.Status == metav1.ConditionFalse &&
		(minAvailable.Reason == groveconstants.ConditionReasonScheduledReplicasBelowMinAvailable ||
			minAvailable.Reason == legacyConditionReasonInsufficientScheduledPCSGReplicas) {
		return false, fmt.Sprintf("min-available breached (%s): %s", minAvailable.Reason, minAvailable.Message)
	}
	if scheduled := pcsg.Status.ScheduledReplicas; scheduled > 0 && scheduled < desiredReplicas {
		return false, fmt.Sprintf("insufficient scheduled replicas: scheduled=%d/%d", scheduled, desiredReplicas)
	}
	if pcsg.Status.UpdatedReplicas != desiredReplicas {
		return false, fmt.Sprintf("desired=%d, updated=%d", desiredReplicas, pcsg.Status.UpdatedReplicas)
	}
	if pcsg.Status.Replicas != desiredReplicas {
		return false, fmt.Sprintf("performing rolling update: desired=%d, replicas=%d", desiredReplicas, pcsg.Status.Replicas)
	}
	return false, fmt.Sprintf("scheduled but available=%d/%d", pcsg.Status.AvailableReplicas, desiredReplicas)
}

func setLPXRuntimeNamespaces(pcs *grovev1alpha1.PodCliqueSet, statuses map[string]v1beta1.ComponentReplicaStatus) {
	for name, memberStatus := range statuses {
		if clique := grovePodCliqueSetCliqueForComponent(pcs, name); clique != nil {
			memberStatus.RuntimeNamespace = clique.Labels[commonconsts.KubeLabelDynamoNamespace] + "-" + clique.Labels[commonconsts.KubeLabelDynamoWorkerHash]
		}
		statuses[name] = memberStatus
	}
}

func lpxRevisionCurrent(revision groveComponentRevisionState) bool {
	return revision.currentPCSRevisionHash != nil && revision.updatedReplicas > 0 && revision.updatedReplicas == revision.replicas && (!revision.updateInProgress || revision.updateEnded)
}

func groupFullyUpdated(group *grovev1alpha1.PodCliqueScalingGroup, desired int32) bool {
	return group.Status.Replicas == desired && group.Status.UpdatedReplicas == desired
}
