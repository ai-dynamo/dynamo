// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package lpx

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"errors"
	"fmt"
	"hash"
	"maps"
	"slices"
	"strconv"
	"strings"

	v1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1alpha1"
	v1beta1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo/lpx"
	lpxv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo/lpx/scheduler/v1alpha1"
	grovecommon "github.com/ai-dynamo/grove/operator/api/common"
	grovev1alpha1 "github.com/ai-dynamo/grove/operator/api/core/v1alpha1"
	grovev1beta1 "github.com/ai-dynamo/grove/operator/api/core/v1beta1"
	corev1 "k8s.io/api/core/v1"
	apiequality "k8s.io/apimachinery/pkg/api/equality"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/utils/ptr"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/controller/controllerutil"
)

const (
	pipelineRequestModelAnnotation = "scheduling.lpu.nvidia.com/dynamo-model"
)

// getPipelineRequests returns only the non-nil PCS's requests, indexed by name.
// The UID index establishes ownership; callers do not recheck it. The supported
// foreground replacement path needs no discovery of LPRs after their PCS is gone.
func (r *graphReconciler) getPipelineRequests(ctx context.Context, pcs *grovev1alpha1.PodCliqueSet) (map[string]*lpxv1alpha1.LPUPipelineRequest, error) {
	requestList := &lpxv1alpha1.LPUPipelineRequestList{}
	if err := r.List(ctx, requestList, client.InNamespace(pcs.Namespace), client.MatchingFields{pipelineRequestPCSOwnerUIDIndex: string(pcs.UID)}); err != nil {
		return nil, err
	}
	requests := make(map[string]*lpxv1alpha1.LPUPipelineRequest)
	for i := range requestList.Items {
		request := &requestList.Items[i]
		requests[request.Name] = request
	}
	return requests, nil
}

// A restored request can match the applied Agent template above live capacity.
// Grove readiness and scheduler status each select their own replica range.
func appliedPipelineRequests(pcs *grovev1alpha1.PodCliqueSet, groups map[string]*grovev1alpha1.PodCliqueScalingGroup, requests map[string]*lpxv1alpha1.LPUPipelineRequest) map[string]*lpxv1alpha1.LPUPipelineRequest {
	current := make(map[string]*lpxv1alpha1.LPUPipelineRequest)
	for key, request := range requests {
		ref, local := request.Spec.MaterializationTarget.PodCliqueScalingGroupRef, request.Spec.NodeLocal
		if ref == nil || local == nil || !request.DeletionTimestamp.IsZero() {
			continue
		}
		group := groups[ref.Name]
		if group == nil || ref.ReplicaIndex < 0 || ref.ReplicaIndex >= lpx.MaxWorkloadReplicas {
			continue
		}
		for _, template := range pcs.Spec.Template.Cliques {
			if template.Annotations[lpxv1alpha1.PodRoleAnnotation] != lpxv1alpha1.PodRoleAgent || !slices.Contains(group.Spec.CliqueNames, template.Name) {
				continue
			}
			name := grovecommon.GeneratePodCliqueName(grovecommon.ResourceNameReplica{Name: group.Name, Replica: int(ref.ReplicaIndex)}, template.Name)
			digest := template.Annotations[lpx.WorkloadDigestAnnotation]
			if name == local.AgentPodCliqueRef.Name && digest != "" && digest == request.Annotations[lpx.WorkloadDigestAnnotation] {
				current[key] = request
				break
			}
		}
	}
	return current
}

type workloadRequests struct {
	workload *lpx.Workload
	retained map[string]*lpxv1alpha1.LPUPipelineRequest
	missing  []*lpxv1alpha1.LPUPipelineRequest
}

func (w workloadRequests) forStatus(appliedRequests map[string]*lpxv1alpha1.LPUPipelineRequest, group *grovev1alpha1.PodCliqueScalingGroup, pcs *grovev1alpha1.PodCliqueSet, dgd *v1beta1.DynamoGraphDeployment, name string, members int, applied bool) (requests map[string]*lpxv1alpha1.LPUPipelineRequest, matching, verified bool) {
	if w.workload != nil && len(w.workload.ComponentNames()) == members {
		return w.retained, w.matches(pcs, group), true
	}
	if !applied {
		return w.retained, w.projectionsMatch(pcs, group), false
	}
	// Only an unresolved model can borrow a receipt from the applied template.
	requests = make(map[string]*lpxv1alpha1.LPUPipelineRequest)
	maps.Copy(requests, w.retained)
	replicas := ptr.Deref(dgd.GetComponentByName(name).Replicas, group.Spec.Replicas)
	for key, request := range appliedRequests {
		ref := request.Spec.MaterializationTarget.PodCliqueScalingGroupRef
		if ref.Name != group.Name || ref.ReplicaIndex >= int64(replicas) {
			continue
		}
		if w.workload != nil && slices.ContainsFunc(w.workload.ModelProjections(), func(p *lpx.ModelProjection) bool {
			return p.Model() == request.Annotations[pipelineRequestModelAnnotation]
		}) {
			continue
		}
		requests[key] = request
	}
	return requests, w.projectionsMatch(pcs, group), true
}

func (w workloadRequests) projectionsMatch(pcs *grovev1alpha1.PodCliqueSet, group *grovev1alpha1.PodCliqueScalingGroup) bool {
	if w.workload != nil {
		for _, projection := range w.workload.ModelProjections() {
			if !slices.ContainsFunc(pcs.Spec.Template.Cliques, func(template *grovev1alpha1.PodCliqueTemplateSpec) bool {
				return slices.Contains(group.Spec.CliqueNames, template.Name) && template.Annotations[lpxv1alpha1.PodModelAnnotation] == projection.Model() && template.Annotations[lpx.WorkloadDigestAnnotation] == projection.Digest().String() && template.Annotations[lpxv1alpha1.CompilerSnapshotDigestAnnotation] == projection.CompilerSnapshotDigest()
			}) {
				return false
			}
		}
	}
	return true
}

func (w workloadRequests) matches(pcs *grovev1alpha1.PodCliqueSet, group *grovev1alpha1.PodCliqueScalingGroup) bool {
	digest := w.workload.Digest().String()
	if group.Annotations[lpx.WorkloadDigestAnnotation] != digest {
		return false
	}
	for _, config := range pcs.Spec.Template.PodCliqueScalingGroupConfigs {
		if grovecommon.GeneratePodCliqueScalingGroupName(grovecommon.ResourceNameReplica{Name: pcs.Name, Replica: 0}, config.Name) == group.Name {
			return config.Annotations[lpx.WorkloadDigestAnnotation] == digest
		}
	}
	return false
}

// A changed model can still have an owned sibling at the same ordinal.
// It participates in cleanup but cannot supply a deadline or a receipt.
func (w workloadRequests) observed(requests map[string]*lpxv1alpha1.LPUPipelineRequest, expired []*lpxv1alpha1.LPUPipelineRequest) []*lpxv1alpha1.LPUPipelineRequest {
	ordinals := make(map[int64]bool, len(expired))
	for _, request := range expired {
		ordinals[request.Spec.MaterializationTarget.PodCliqueScalingGroupRef.ReplicaIndex] = true
	}
	observed := slices.Collect(maps.Values(w.retained))
	for _, desired := range w.missing {
		current := requests[desired.Name]
		if current == nil || !current.DeletionTimestamp.IsZero() {
			continue
		}
		if ref := current.Spec.MaterializationTarget.PodCliqueScalingGroupRef; ref != nil && ordinals[ref.ReplicaIndex] && *ref == *desired.Spec.MaterializationTarget.PodCliqueScalingGroupRef {
			observed = append(observed, current)
		}
	}
	return observed
}

// A replaced engine above live capacity can block recovery after an interrupted
// scale-in. Leave expired ordinals to deadline cleanup and wait for all releases.
func retireReplacedRequests(groups map[string]*grovev1alpha1.PodCliqueScalingGroup, requests, desired map[string]*lpxv1alpha1.LPUPipelineRequest, missing, expired []*lpxv1alpha1.LPUPipelineRequest) {
	protected := make(map[lpxv1alpha1.PodCliqueScalingGroupReference]bool)
	for _, request := range expired {
		protected[*request.Spec.MaterializationTarget.PodCliqueScalingGroupRef] = true
	}
	for _, request := range missing {
		if current := requests[request.Name]; current != nil && pipelineRequestCommitted(current) {
			protected[*request.Spec.MaterializationTarget.PodCliqueScalingGroupRef] = true
		}
	}
	for _, request := range missing {
		ref := request.Spec.MaterializationTarget.PodCliqueScalingGroupRef
		current := requests[request.Name]
		if current == nil || protected[*ref] || ref.ReplicaIndex < int64(groups[ref.Name].Spec.Replicas) {
			continue
		}
		if old := current.Spec.MaterializationTarget.PodCliqueScalingGroupRef; old != nil && *old == *ref {
			delete(desired, request.Name)
		}
	}
}

func requestsByGroup(deployment *v1alpha1.LPXGraphDeployment, dgd *v1beta1.DynamoGraphDeployment, pcsgs map[string]*grovev1alpha1.PodCliqueScalingGroup, requests map[string]*lpxv1alpha1.LPUPipelineRequest, workloads []*lpx.Workload) map[string]workloadRequests {
	intent := make(map[string]workloadRequests, len(workloads))

	for _, workload := range workloads {
		group := pcsgs[workload.ScalingGroup()]
		if group == nil {
			continue
		}
		replicas := ptr.Deref(dgd.GetComponentByName(workload.ServingComponentName()).Replicas, group.Spec.Replicas)
		if lpx.ValidateReplicas(replicas) != nil {
			continue
		}
		retained, missing := resolvePipelineRequests(deployment, requests, workload, replicas)
		intent[group.Name] = workloadRequests{workload: workload, retained: retained, missing: missing}
	}
	return intent
}

// resolvePipelineRequests returns matching live requests and the requests that
// still need publication in replica/model order.
// Pointer inputs are non-nil; deployment has a validated DGD controller owner.
// currentRequests contains owned observations indexed by name and may be nil.
// Inputs are not mutated; owner references are added only on publication.
func resolvePipelineRequests(
	deployment *v1alpha1.LPXGraphDeployment,
	currentRequests map[string]*lpxv1alpha1.LPUPipelineRequest,
	workload *lpx.Workload,
	replicas int32,
) (map[string]*lpxv1alpha1.LPUPipelineRequest, []*lpxv1alpha1.LPUPipelineRequest) {
	// The reconcile boundary already validated the DGD owner; rendering uses that identity.
	dgdOwner := metav1.GetControllerOf(deployment)

	// Model projections are already ordered (default, or draft0..draft7 then target).
	projections := workload.ModelProjections()
	requests := make(map[string]*lpxv1alpha1.LPUPipelineRequest, len(projections)*int(replicas))
	var missing []*lpxv1alpha1.LPUPipelineRequest

	for replica := range replicas {
		for index, projection := range projections {
			if projection.AgentReplicas() == 0 {
				continue
			}
			digest := pipelineRequestIdentityDigest(deployment.Namespace, deployment.Name, deployment.UID, workload.Group(), projection.Model(), replica)

			request := &lpxv1alpha1.LPUPipelineRequest{
				Name: pipelineRequestName(deployment.Name, digest), Namespace: deployment.Namespace,
				Annotations: map[string]string{
					lpx.DeploymentNameAnnotation:                 deployment.Name,
					pipelineRequestModelAnnotation:               projection.Model(),
					lpx.WorkloadDigestAnnotation:                 projection.Digest().String(),
					lpxv1alpha1.CompilerSnapshotDigestAnnotation: projection.CompilerSnapshotDigest(),
				},
				Spec: workload.RequestSpec(index, replica),
			}

			if current := currentRequests[request.Name]; current != nil && current.DeletionTimestamp.IsZero() && pipelineRequestMatches(current, request) {
				requests[request.Name] = current
				continue
			}
			request.Labels = map[string]string{
				consts.KubeLabelDynamoGraphDeploymentName: dgdOwner.Name,
				deploymentUIDLabel:                        string(deployment.UID),
			}
			missing = append(missing, request)
		}
	}

	return requests, missing
}

// pipelineRequestIdentityDigest identifies a model and replica within an optional group.
// An empty group preserves the established single-workload identity.
// InputRevision and generation are deliberately absent: there is no publication batch.
func pipelineRequestIdentityDigest(
	namespace string,
	name string,
	uid types.UID,
	group string,
	model string,
	replicaIndex int32,
) string {
	h := sha256.New()
	writeIdentityHashField(h, "namespace", namespace)
	writeIdentityHashField(h, "name", name)
	writeIdentityHashField(h, "uid", string(uid))
	if group != "" {
		writeIdentityHashField(h, "group", group)
	}
	writeIdentityHashField(h, "model", model)
	if replicaIndex > 0 {
		writeIdentityHashField(h, "group-replica", strconv.FormatInt(int64(replicaIndex), 10))
	}
	return fmt.Sprintf("sha256:%x", h.Sum(nil))
}

func writeIdentityHashField(h hash.Hash, tag, value string) {
	var size [8]byte
	for _, field := range []string{tag, value} {
		binary.BigEndian.PutUint64(size[:], uint64(len(field)))
		_, _ = h.Write(size[:])
		_, _ = h.Write([]byte(field))
	}
}

func pipelineRequestName(deploymentName, digest string) string {
	prefix := strings.ReplaceAll(deploymentName, ".", "-")
	if len(prefix) > 23 {
		prefix = strings.TrimRight(prefix[:23], "-")
	}
	hexDigest := strings.TrimPrefix(digest, "sha256:")
	return fmt.Sprintf("lpx-%s-%s", prefix, hexDigest[:32])
}

// pipelineRequestMatches compares immutable intent after ownership was established
// by the LPR index. Both requests are non-nil.
func pipelineRequestMatches(observed, desired *lpxv1alpha1.LPUPipelineRequest) bool {
	for key, value := range desired.Annotations {
		if observed.Annotations[key] != value {
			return false
		}
	}
	return apiequality.Semantic.DeepEqual(observed.Spec, desired.Spec)
}

// reconcilePipelineRequests hands each complete Grove engine to LPX after its old requests finalize.
func (r *graphReconciler) reconcilePipelineRequests(
	ctx context.Context,
	deployment *v1alpha1.LPXGraphDeployment,
	pcs *grovev1alpha1.PodCliqueSet,
	pcsgs map[string]*grovev1alpha1.PodCliqueScalingGroup,
	pclqs map[string]*grovev1alpha1.PodClique,
	observed map[string]*lpxv1alpha1.LPUPipelineRequest,
	pending []*lpxv1alpha1.LPUPipelineRequest,
) error {
	for len(pending) > 0 {
		target := *pending[0].Spec.MaterializationTarget.PodCliqueScalingGroupRef
		end := 1
		for end < len(pending) && *pending[end].Spec.MaterializationTarget.PodCliqueScalingGroupRef == target {
			end++
		}
		engine := pending[:end]
		pending = pending[end:]
		if !replicaCliquesMatch(pcs, pcsgs[target.Name], pclqs, target.ReplicaIndex) {
			continue
		}
		var retiring []*lpxv1alpha1.LPUPipelineRequest
		for _, desired := range engine {
			if request := observed[desired.Name]; request != nil {
				retiring = append(retiring, request)
			}
		}
		if slices.ContainsFunc(retiring, pipelineRequestCommitted) {
			continue
		}
		if len(retiring) > 0 {
			if err := r.deletePipelineRequests(ctx, retiring); err != nil {
				return err
			}
			continue
		}
		for _, request := range engine {
			if err := controllerutil.SetControllerReference(pcs, request, r.Scheme()); err != nil {
				return fmt.Errorf("create LPX request %q: %w", request.Name, err)
			}
			// AlreadyExists is an observation delay, not permission to adopt an unseen request.
			if err := r.Create(ctx, request); err != nil && !apierrors.IsAlreadyExists(err) {
				return fmt.Errorf("create LPX request %q: %w", request.Name, err)
			}
		}
	}
	setWorkloadPending(deployment, "Waiting for Grove replicas and their LPX requests to reach the desired build")
	return nil
}

// validatePipelineRequests dry-run creates the missing requests under the observed, non-nil PCS.
// Only an Invalid response refuses a request. Any other failure of the dry run, such as
// a full object-count quota, says nothing about the request and does not stop the pass.
func (r *graphReconciler) validatePipelineRequests(ctx context.Context, pcs *grovev1alpha1.PodCliqueSet, missing []*lpxv1alpha1.LPUPipelineRequest) error {
	for _, request := range missing {
		// A generated name keeps the dry run clear of a live request that has the same name.
		probe := request.DeepCopy()
		probe.Name, probe.GenerateName = "", request.Name+"-"

		if err := controllerutil.SetControllerReference(pcs, probe, r.Scheme()); err != nil {
			return fmt.Errorf("validate LPX request %q: %w", request.Name, err)
		}

		if err := r.Create(ctx, probe, client.DryRunAll); apierrors.IsInvalid(err) {
			return fmt.Errorf("validate LPX request %q: %w", request.Name, err)
		}
	}
	return nil
}

// pipelineRequestsPendingDeletion selects removed requests and current terminating
// names that must disappear before publication. All requests belong to the observed PCS.
func pipelineRequestsPendingDeletion(
	requests map[string]*lpxv1alpha1.LPUPipelineRequest,
	desiredRequests map[string]*lpxv1alpha1.LPUPipelineRequest,
) []*lpxv1alpha1.LPUPipelineRequest {
	var pending []*lpxv1alpha1.LPUPipelineRequest
	for _, name := range slices.Sorted(maps.Keys(requests)) {
		request := requests[name]
		if _, desired := desiredRequests[request.Name]; !desired || !request.DeletionTimestamp.IsZero() {
			pending = append(pending, request)
		}
	}
	return pending
}

// A stale digest cannot authorize deletion. Without a manifest, only
// external scale-in can retire an excess request.
func (r *graphReconciler) retireExternalRequests(
	ctx context.Context, deployment *v1alpha1.LPXGraphDeployment, external map[string]bool,
	groups map[string]*grovev1alpha1.PodCliqueScalingGroup,
	requests map[string]*lpxv1alpha1.LPUPipelineRequest,
) error {
	var released []*lpxv1alpha1.LPUPipelineRequest
	for _, name := range slices.Sorted(maps.Keys(requests)) {
		request := requests[name]
		if !request.DeletionTimestamp.IsZero() {
			markRetiringRequests(deployment)
			continue
		}
		ref := request.Spec.MaterializationTarget.PodCliqueScalingGroupRef
		if ref == nil || groups[ref.Name] == nil || ref.ReplicaIndex < int64(groups[ref.Name].Spec.Replicas) {
			continue
		}
		markRetiringRequests(deployment)
		if external[ref.Name] && !pipelineRequestCommitted(request) {
			released = append(released, request)
		}
	}
	return r.deletePipelineRequests(ctx, released)
}

// pipelineRequestCommitted blocks retirement until LPX releases the plan;
// delete preconditions reject a newer commitment missing from the cache.
func pipelineRequestCommitted(request *lpxv1alpha1.LPUPipelineRequest) bool {
	return request.Status != nil && request.Status.Committed != nil
}

// removeReleasedAgentPods removes journaled Agent Pods for observed requests with
// an eligible release. Grove recreates the Pods, and the LPX scheduler completes
// release and replanning. The caller must complete DGD handoff and owned Grove-resource
// observation checks first. pcsgs and requests contain owned observations, rather than
// derived desired requests. Both maps may be nil before initial PCS creation.
func (r *graphReconciler) removeReleasedAgentPods(ctx context.Context, pcsgs map[string]*grovev1alpha1.PodCliqueScalingGroup, requests map[string]*lpxv1alpha1.LPUPipelineRequest) error {
	var cleanupErr error
	for _, name := range slices.Sorted(maps.Keys(requests)) {
		request := requests[name]
		status := request.Status
		if !request.DeletionTimestamp.IsZero() || status == nil || status.Phase != lpxv1alpha1.RequestPhaseReleasing || status.Committed == nil {
			continue
		}
		execution := &status.Committed.Execution
		if execution.NodeLocal == nil || execution.Release == nil {
			continue
		}
		switch execution.Release.Reason {
		case lpxv1alpha1.ReleaseReasonRequestChanged, lpxv1alpha1.ReleaseReasonDependencyChanged, lpxv1alpha1.ReleaseReasonBindingFailed:
		default:
			continue
		}

		// Include unbound targets and predecessors retained by plan replacement.
		var pods []lpxv1alpha1.ObjectReference
		for _, partition := range execution.NodeLocal.PartitionSelections {
			for _, row := range partition.SelectedRows {
				if row.Current != nil {
					pods = append(pods, row.Current.PodRef)
				}
				if row.Target != nil {
					pods = append(pods, row.Target.PodRef)
				}
			}
		}
		if replacement := execution.NodeLocal.PlanReplacement; replacement != nil {
			for _, member := range replacement.RealizeMembers {
				if old := member.Predecessor.OldOnly; old != nil {
					pods = append(pods, old.Current.PodRef)
				}
			}
		}

		// Never turn incomplete journal evidence into an unfenced or cross-namespace delete.
		for _, ref := range pods {
			if ref.Namespace != request.Namespace || ref.Name == "" || ref.UID == "" {
				return fmt.Errorf("LPUPipelineRequest %q has an invalid released Agent Pod reference", request.Name)
			}
		}
		for _, ref := range pods {
			// A stale entry must not prevent cleanup of the remaining journaled Pods.
			if err := r.removeReleasedAgentPod(ctx, pcsgs, ref); err != nil {
				cleanupErr = errors.Join(cleanupErr, err)
			}
		}
	}
	return cleanupErr
}

// removeReleasedAgentPod requires a valid journal reference and owned scaling groups.
func (r *graphReconciler) removeReleasedAgentPod(ctx context.Context, pcsgs map[string]*grovev1alpha1.PodCliqueScalingGroup, ref lpxv1alpha1.ObjectReference) error {
	// Cache misses must retry: this controller does not watch Pod cache arrivals.
	pod := &corev1.Pod{}
	if err := r.Get(ctx, client.ObjectKey{Namespace: ref.Namespace, Name: ref.Name}, pod); err != nil {
		return fmt.Errorf("observe released Agent Pod %q: %w", ref.Name, err)
	}
	if pod.UID != types.UID(ref.UID) {
		return nil
	}

	cliqueOwner := metav1.GetControllerOf(pod)
	// Converted children can carry either served Grove version in owner references.
	if cliqueOwner == nil ||
		(cliqueOwner.APIVersion != grovev1alpha1.SchemeGroupVersion.String() && cliqueOwner.APIVersion != grovev1beta1.SchemeGroupVersion.String()) ||
		cliqueOwner.Kind != "PodClique" {
		return fmt.Errorf("released Agent Pod %q has no PodClique controller", pod.Name)
	}
	clique := &grovev1alpha1.PodClique{}
	if err := r.Get(ctx, client.ObjectKey{Namespace: pod.Namespace, Name: cliqueOwner.Name}, clique); err != nil {
		return fmt.Errorf("observe released Agent Pod %q's PodClique: %w", pod.Name, err)
	}
	if clique.UID != cliqueOwner.UID {
		return fmt.Errorf("released Agent Pod %q's PodClique has a different UID", pod.Name)
	}

	groupOwner := metav1.GetControllerOf(clique)
	if groupOwner == nil ||
		(groupOwner.APIVersion != grovev1alpha1.SchemeGroupVersion.String() && groupOwner.APIVersion != grovev1beta1.SchemeGroupVersion.String()) ||
		groupOwner.Kind != "PodCliqueScalingGroup" {
		return fmt.Errorf("released Agent Pod %q's PodClique has no PodCliqueScalingGroup controller", pod.Name)
	}
	if group := pcsgs[groupOwner.Name]; group == nil || group.UID != groupOwner.UID {
		return fmt.Errorf("released Agent Pod %q is not controlled by an observed LPX PodCliqueScalingGroup", pod.Name)
	}

	// Fence both the recorded identity and the ownership observation.
	if err := client.IgnoreNotFound(r.Delete(ctx, pod, client.Preconditions{UID: &pod.UID, ResourceVersion: &pod.ResourceVersion})); err != nil {
		return fmt.Errorf("delete released Agent Pod %q: %w", pod.Name, err)
	}
	return nil
}

// deletePipelineRequests accepts already-validated LPRs. Terminating requests
// remain pending; Grove and garbage collection own Pod cleanup.
func (r *graphReconciler) deletePipelineRequests(ctx context.Context, requests []*lpxv1alpha1.LPUPipelineRequest) error {
	var failures error
	blocked := make(map[string]bool)
	for _, request := range requests {
		group := request.Spec.MaterializationTarget.PodCliqueScalingGroupRef.Name
		if blocked[group] {
			continue
		}
		if !request.DeletionTimestamp.IsZero() {
			continue
		}

		if err := client.IgnoreNotFound(r.Delete(ctx, request, client.Preconditions{UID: &request.UID, ResourceVersion: &request.ResourceVersion})); err != nil {
			blocked[group] = true
			failures = errors.Join(failures, fmt.Errorf("delete LPUPipelineRequest %q: %w", request.Name, err))
		}
	}

	return failures
}

// replicaCliquesMatch requires all roles at the desired revision, before Pods can schedule.
func replicaCliquesMatch(pcs *grovev1alpha1.PodCliqueSet, pcsg *grovev1alpha1.PodCliqueScalingGroup, pclqs map[string]*grovev1alpha1.PodClique, replica int64) bool {
	if replica >= int64(pcsg.Spec.Replicas) {
		return false
	}
	for _, templateName := range pcsg.Spec.CliqueNames {
		index := slices.IndexFunc(pcs.Spec.Template.Cliques, func(clique *grovev1alpha1.PodCliqueTemplateSpec) bool { return clique.Name == templateName })
		template := pcs.Spec.Template.Cliques[index]
		name := grovecommon.GeneratePodCliqueName(grovecommon.ResourceNameReplica{Name: pcsg.Name, Replica: int(replica)}, templateName)
		clique := pclqs[name]
		if clique == nil || clique.Labels[consts.KubeLabelDynamoWorkerHash] != template.Labels[consts.KubeLabelDynamoWorkerHash] ||
			clique.Annotations[lpx.WorkloadDigestAnnotation] != template.Annotations[lpx.WorkloadDigestAnnotation] {
			return false
		}
	}
	return true
}
