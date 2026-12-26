// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package dynamo

import (
	"encoding/json"
	"fmt"
	"regexp"
	"slices"
	"strings"

	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/provideroverride"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/runtimeversion"
	grove "github.com/ai-dynamo/grove/operator/api/core/v1alpha1"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/utils/ptr"
)

const (
	// GroveSidecarRequestAnnotation passes a single update authorization to Grove.
	GroveSidecarRequestAnnotation = "grove.io/in-place-sidecar-update"
)

var pinnedDigest = regexp.MustCompile("^sha256:[a-f0-9]{64}$")

type runtimeRevision struct {
	WorkerHash    string `json:"workerHash"`
	Digest        string `json:"digest"`
	DrainedPodUID string `json:"drainedPodUID,omitempty"`
}

type groveSidecarRequest struct {
	Clique    string `json:"clique"`
	Container string `json:"container"`
	Image     string `json:"image"`
	PodUID    string `json:"podUID"`
}

// GroveRuntimeUpdate identifies the sidecar in a validated Grove worker template.
type GroveRuntimeUpdate struct {
	WorkerName string
	WorkerHash string
	worker     *grove.PodCliqueTemplateSpec
	sidecar    *corev1.Container
	image      string
	podUID     string
	minimum    int32
	replicas   *int32
}

// ResolveGroveRuntimeUpdate binds the DGD revision to the rendered worker without changing either object.
// It returns nil for a DGD without a runtime revision. existing may be nil on creation.
func ResolveGroveRuntimeUpdate(dgd *v1beta1.DynamoGraphDeployment, pcs, existing *grove.PodCliqueSet) (*GroveRuntimeUpdate, error) {
	raw, enabled := dgd.Annotations[consts.KubeAnnotationGroveRuntimeUpdate]
	if !enabled {
		return nil, nil
	}

	// An older Grove controller must retain the running Pods even if it ignores the request.
	strategy, err := ParseGroveUpdateStrategy(dgd.Annotations[consts.KubeAnnotationGroveUpdateStrategy])
	if err != nil || strategy != grove.OnDeleteStrategy || !usesOnDelete(pcs) || (existing != nil && !usesOnDelete(existing)) {
		return nil, fmt.Errorf("%s requires OnDelete before changing the runtime", consts.KubeAnnotationGroveRuntimeUpdate)
	}
	if pcs.Spec.Replicas != 1 || (existing != nil && existing.Spec.Replicas != 1) {
		return nil, fmt.Errorf("%s requires one PodCliqueSet replica", consts.KubeAnnotationGroveRuntimeUpdate)
	}

	// Parse the independent revision without mutating the DGD.
	var update runtimeRevision
	if err := json.Unmarshal([]byte(raw), &update); err != nil {
		return nil, fmt.Errorf("invalid %s: %w", consts.KubeAnnotationGroveRuntimeUpdate, err)
	}
	if update.WorkerHash == "" || !pinnedDigest.MatchString(update.Digest) {
		return nil, fmt.Errorf("%s requires workerHash and a sha256 digest", consts.KubeAnnotationGroveRuntimeUpdate)
	}

	// Bind the revision to the current worker generation.
	worker, err := runtimeWorker(pcs, update.WorkerHash)
	if err != nil {
		return nil, err
	}

	// Restart rules could turn a sidecar restart into a whole-Pod restart.
	runtime := findRuntimeInitContainer(&worker.Spec.PodSpec)
	if runtime == nil || ptr.Deref(runtime.RestartPolicy, "") != corev1.ContainerRestartPolicyAlways || len(runtime.RestartPolicyRules) > 0 {
		return nil, fmt.Errorf("%s requires a native runtime sidecar without restart rules", consts.KubeAnnotationGroveRuntimeUpdate)
	}

	// Keep the repository and version tag used for version-gated rendering.
	ref, baseDigest, _ := strings.Cut(runtime.Image, "@")
	if _, err := runtimeversion.ParseImageVersion(ref); err != nil || !pinnedDigest.MatchString(baseDigest) {
		return nil, fmt.Errorf("%s requires a version-tagged, digest-pinned base runtime image", consts.KubeAnnotationGroveRuntimeUpdate)
	}

	// Include any native provider minimum that will be applied during serialization.
	minimum := ptr.Deref(worker.Spec.MinAvailable, int32(1))
	var replicas *int32
	for i := range dgd.Spec.Components {
		component := &dgd.Spec.Components[i]
		if strings.EqualFold(component.ComponentName, worker.Name) {
			minimum = max(minimum, provideroverride.EffectiveGroveMinAvailable(component))
			replicas = component.Replicas
			break
		}
	}
	return &GroveRuntimeUpdate{
		WorkerName: worker.Name, WorkerHash: update.WorkerHash, worker: worker,
		sidecar: runtime, image: ref + "@" + update.Digest, podUID: update.DrainedPodUID, minimum: minimum, replicas: replicas,
	}, nil
}

// HasSpareCapacity uses the rendered template for initial creation. For an existing PCS,
// live must be its owned standalone worker PodClique, whose replica count can differ from the template.
func (u *GroveRuntimeUpdate) HasSpareCapacity(existing *grove.PodCliqueSet, live *grove.PodClique) bool {
	// A requested scale-in can consume spare capacity before Grove handles the request.
	if u.replicas != nil && (*u.replicas < 2 || u.minimum >= *u.replicas) {
		return false
	}
	if existing == nil {
		return u.worker.Spec.Replicas >= 2 && u.minimum < u.worker.Spec.Replicas
	}
	return live != nil && live.Spec.Replicas >= 2 && max(u.minimum, ptr.Deref(live.Spec.MinAvailable, live.Spec.Replicas)) < live.Spec.Replicas
}

// Stage mutates only the rendered sidecar image. While waiting for capacity, it
// keeps the last compatible staged digest for replacements in the same worker generation.
func (u *GroveRuntimeUpdate) Stage(existing *grove.PodCliqueSet, hasCapacity bool) {
	if hasCapacity {
		u.sidecar.Image = u.image
		return
	}
	if existing == nil {
		return
	}

	// Retain a running revision only for the same worker and versioned repository.
	worker, err := runtimeWorker(existing, u.WorkerHash)
	if err != nil || worker.Name != u.WorkerName {
		return
	}
	prior := findRuntimeInitContainer(&worker.Spec.PodSpec)
	ref, _, _ := strings.Cut(u.image, "@")
	if prior != nil {
		priorRef, priorDigest, _ := strings.Cut(prior.Image, "@")
		if priorRef == ref && pinnedDigest.MatchString(priorDigest) {
			u.sidecar.Image = prior.Image
		}
	}
}

// Authorization returns the Grove request only once the selected digest is present in the template.
func (u *GroveRuntimeUpdate) Authorization() string {
	if u.podUID == "" || u.sidecar.Image != u.image {
		return ""
	}
	// The payload contains only strings, so JSON marshaling cannot fail.
	request, _ := json.Marshal(groveSidecarRequest{
		Clique: u.WorkerName, Container: u.sidecar.Name, Image: u.image, PodUID: u.podUID,
	})
	return string(request)
}

func usesOnDelete(pcs *grove.PodCliqueSet) bool {
	return pcs.Spec.UpdateStrategy != nil && pcs.Spec.UpdateStrategy.Type == grove.OnDeleteStrategy
}

func runtimeWorker(pcs *grove.PodCliqueSet, hash string) (*grove.PodCliqueTemplateSpec, error) {
	// A single worker generation can span multiple roles in a disaggregated graph.
	var worker *grove.PodCliqueTemplateSpec
	for _, clique := range pcs.Spec.Template.Cliques {
		role := clique.Labels[consts.KubeLabelDynamoComponentType]
		if !IsWorkerComponent(role) {
			continue
		}
		if worker != nil || role != consts.ComponentTypeWorker || clique.Labels[consts.KubeLabelDynamoSubComponentType] != "" {
			return nil, fmt.Errorf("%s requires one aggregate worker pool", consts.KubeAnnotationGroveRuntimeUpdate)
		}
		worker = clique
	}
	if worker == nil {
		return nil, fmt.Errorf("%s requires a standalone worker", consts.KubeAnnotationGroveRuntimeUpdate)
	}

	// The target worker must scale independently of all other cliques.
	for _, group := range pcs.Spec.Template.PodCliqueScalingGroupConfigs {
		if slices.Contains(group.CliqueNames, worker.Name) {
			return nil, fmt.Errorf("%s requires a standalone worker", consts.KubeAnnotationGroveRuntimeUpdate)
		}
	}
	if worker.Labels[consts.KubeLabelDynamoWorkerHash] != hash {
		return nil, fmt.Errorf("%s workerHash does not match the worker generation", consts.KubeAnnotationGroveRuntimeUpdate)
	}

	if len(worker.Spec.PodSpec.Containers) != 1 || worker.Spec.PodSpec.Containers[0].Name != consts.MainContainerName {
		return nil, fmt.Errorf("%s requires a single main engine container", consts.KubeAnnotationGroveRuntimeUpdate)
	}

	return worker, nil
}
