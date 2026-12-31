// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package dynamo

import (
	"context"
	"fmt"
	"slices"

	v1beta1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	commonconsts "github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	lpxv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo/lpx/scheduler/v1alpha1"
	grovecommon "github.com/ai-dynamo/grove/operator/api/common"
	groveconstants "github.com/ai-dynamo/grove/operator/api/common/constants"
	grovev1alpha1 "github.com/ai-dynamo/grove/operator/api/core/v1alpha1"
	"k8s.io/apimachinery/pkg/api/meta"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/utils/ptr"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/log"
)

const (
	LPXCyborgPlacementLabel        = "lpx.nvidia.com/cyborg-placement"
	LPXCyborgPlacementPerFabricPod = "per-fabric-pod"
)

// HasLPXCyborgPlacement identifies PodCliques and Pods whose capacity comes
// from fabric placement. An old user label on a different role is insufficient.
func HasLPXCyborgPlacement(obj client.Object) bool {
	return obj.GetLabels()[LPXCyborgPlacementLabel] == LPXCyborgPlacementPerFabricPod &&
		obj.GetAnnotations()[lpxv1alpha1.PodRoleAnnotation] == lpxv1alpha1.PodRoleCyborgWorker
}

// EvaluateLPXGroveReadiness evaluates every observed role and replica of one component group.
// source is non-nil and admitted; groupName and componentNames identify one entry
// from ComponentGroups. pcs and pcsg may be nil while materializing. The caller
// verifies ownership and deletion state before passing pclqs.
// Missing cliques are pending. Inputs remain read-only.
func EvaluateLPXGroveReadiness(ctx context.Context, source *v1beta1.DynamoGraphDeployment, groupName string, componentNames []string, pcs *grovev1alpha1.PodCliqueSet, pcsg *grovev1alpha1.PodCliqueScalingGroup, pclqs map[string]*grovev1alpha1.PodClique) GroveReadiness {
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
		for name, memberStatus := range statuses {
			memberStatus.RuntimeNamespace = source.Status.Components[name].RuntimeNamespace
			if clique := grovePodCliqueSetCliqueForComponent(pcs, name); completed && clique != nil {
				memberStatus.RuntimeNamespace = clique.Labels[commonconsts.KubeLabelDynamoNamespace] + "-" + clique.Labels[commonconsts.KubeLabelDynamoWorkerHash]
			}
			statuses[name] = memberStatus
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
	status.Replicas, status.UpdatedReplicas = pcsg.Status.Replicas, pcsg.Status.UpdatedReplicas
	status.AvailableReplicas = new(pcsg.Status.AvailableReplicas)
	if pcsg.Status.ObservedGeneration == nil || *pcsg.Status.ObservedGeneration != pcsg.Generation {
		return pending("Waiting for the exact observed LPX scaling group")
	}
	status.ScheduledReplicas = new(pcsg.Status.ScheduledReplicas)
	if pcsg.Status.CurrentPodCliqueSetGenerationHash == nil || *pcsg.Status.CurrentPodCliqueSetGenerationHash != *hash {
		return pending("LPX scaling group has not applied the desired revision and capacity")
	}
	// Count serving replicas even when a pending build blocks a change in capacity.
	replicas := pcsg.Spec.Replicas
	completed = pcsg.Status.Replicas == replicas && pcsg.Status.UpdatedReplicas == replicas
	conductor := component.ComponentRole(v1beta1.ComponentRoleLPXConductor)
	unreadyMessage, capacityMessage := "", ""
	for replica := range replicas {
		replicaReady := true
		for _, template := range pcs.Spec.Template.Cliques {
			if !slices.Contains(pcsg.Spec.CliqueNames, template.Name) {
				continue
			}
			name := grovecommon.GeneratePodCliqueName(grovecommon.ResourceNameReplica{Name: pcsg.Name, Replica: int(replica)}, template.Name)
			memberName := template.Labels[commonconsts.KubeLabelDynamoComponent]
			draft, isDraft := statuses[memberName]

			pclq := pclqs[name]
			readiness := observeLPXRole(ctx, name, hash, pclq, isDraft)
			if readiness.ready && capacityMessage == "" {
				capacityMessage = cyborgCapacityMessage(conductor, template, pclq)
			}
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
				if unreadyMessage == "" {
					unreadyMessage = readiness.reason
				}
				replicaReady = false
			}
		}
		if replicaReady {
			verifiedAvailable++
		}
	}
	if ptr.Deref(component.Replicas, replicas) != replicas {
		return pending("LPX scaling group has not applied the desired revision and capacity")
	}
	if unreadyMessage != "" {
		return pending(unreadyMessage)
	}
	if ready, message := pcsgStatusReady(pcsg, replicas); !ready {
		return pending(message)
	}
	if capacityMessage == "" {
		capacityMessage = draftCapacityMessage(source, groupName, componentNames, pcs, pcsg)
	}
	return result(capacityMessage == "", capacityMessage)
}

// A healthy clique can still run at the previous width while a new build downloads.
func cyborgCapacityMessage(conductor *v1beta1.ComponentRoleSpec, template *grovev1alpha1.PodCliqueTemplateSpec, clique *grovev1alpha1.PodClique) string {
	if conductor == nil || template.Annotations[lpxv1alpha1.PodRoleAnnotation] != lpxv1alpha1.PodRoleCyborgWorker || HasLPXCyborgPlacement(clique) {
		return ""
	}
	width := template.Spec.Replicas
	if want := conductor.Replicas; want != nil {
		if clique.Spec.Replicas != *want {
			return fmt.Sprintf("Cyborg PodClique %q has %d workers, expected %d", clique.Name, clique.Spec.Replicas, *want)
		}
	} else if width <= 0 || clique.Spec.Replicas%width != 0 {
		return fmt.Sprintf("Cyborg PodClique %q has %d workers, expected complete groups of %d", clique.Name, clique.Spec.Replicas, width)
	}
	return ""
}

// Agent templates identify the published draft models even at zero scale.
func draftCapacityMessage(source *v1beta1.DynamoGraphDeployment, groupName string, componentNames []string, pcs *grovev1alpha1.PodCliqueSet, pcsg *grovev1alpha1.PodCliqueScalingGroup) string {
	for _, member := range componentNames {
		if member == groupName {
			continue
		}
		var agents int32
		for _, template := range pcs.Spec.Template.Cliques {
			if template.Labels[commonconsts.KubeLabelDynamoComponent] == member &&
				template.Annotations[lpxv1alpha1.PodRoleAnnotation] == lpxv1alpha1.PodRoleAgent &&
				slices.Contains(pcsg.Spec.CliqueNames, template.Name) {
				agents++
			}
		}
		if want := ptr.Deref(source.GetComponentByName(member).Replicas, 1); agents != want {
			return fmt.Sprintf("Waiting for %d draft models for %q, observed %d", want, member, agents)
		}
	}
	return ""
}

// observeLPXRole counts complete instances at the live PodClique width.
// A pending download can defer a change to the requested capacity.
func observeLPXRole(ctx context.Context, name string, hash *string, pclq *grovev1alpha1.PodClique, draft bool) groveComponentReadiness {
	if pclq == nil {
		return groveComponentReadiness{reason: fmt.Sprintf("Waiting for LPX role %s", name)}
	}
	if pclq.Status.CurrentPodCliqueSetGenerationHash == nil || *pclq.Status.CurrentPodCliqueSetGenerationHash != *hash {
		return groveComponentReadiness{reason: fmt.Sprintf("LPX role %s has not applied the desired revision", name)}
	}
	readiness := podCliqueReadiness(pclq, log.FromContext(ctx))
	if !draft {
		return readiness
	}
	role := groveComponentReadiness{}
	replicas := pclq.Spec.Replicas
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
	if pcsg.Status.Replicas == desiredReplicas &&
		pcsg.Status.UpdatedReplicas == desiredReplicas &&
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
