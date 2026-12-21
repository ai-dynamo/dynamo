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
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/runtimeversion"
	grove "github.com/ai-dynamo/grove/operator/api/core/v1alpha1"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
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

// applyGroveRuntimeUpdate keeps the base image in the DGD worker generation.
// The explicit digest is durable across reconciles, replacement Pods and scale-out.
// A drain acknowledgement authorizes exactly one Pod in that generation.
// existing is nil on initial creation.
func applyGroveRuntimeUpdate(dgd *v1beta1.DynamoGraphDeployment, pcs *grove.PodCliqueSet, existing *grove.PodCliqueSet) error {
	// Never accept a provider authorization via generic spec annotations.
	if _, ok := pcs.Annotations[GroveSidecarRequestAnnotation]; ok {
		return fmt.Errorf("%s is reserved for %s", GroveSidecarRequestAnnotation, consts.KubeAnnotationGroveRuntimeUpdate)
	}
	raw, enabled := dgd.Annotations[consts.KubeAnnotationGroveRuntimeUpdate]
	if !enabled {
		return nil
	}

	// An older Grove controller must retain the running Pods even if it ignores the request.
	if !usesOnDelete(pcs) || (existing != nil && !usesOnDelete(existing)) {
		return fmt.Errorf("%s requires OnDelete before changing the runtime", consts.KubeAnnotationGroveRuntimeUpdate)
	}

	// Parse the independent revision without mutating the DGD.
	var update runtimeRevision
	if err := json.Unmarshal([]byte(raw), &update); err != nil {
		return fmt.Errorf("invalid %s: %w", consts.KubeAnnotationGroveRuntimeUpdate, err)
	}
	if update.WorkerHash == "" || !pinnedDigest.MatchString(update.Digest) {
		return fmt.Errorf("%s requires workerHash and a sha256 digest", consts.KubeAnnotationGroveRuntimeUpdate)
	}

	// Bind the revision to the current worker generation.
	worker, err := runtimeWorker(pcs, update.WorkerHash)
	if err != nil {
		return err
	}

	// Restart rules could turn a sidecar restart into a whole-Pod restart.
	runtime := findRuntimeInitContainer(&worker.Spec.PodSpec)
	if runtime == nil || ptr.Deref(runtime.RestartPolicy, "") != corev1.ContainerRestartPolicyAlways || len(runtime.RestartPolicyRules) > 0 {
		return fmt.Errorf("%s requires a native runtime sidecar without restart rules", consts.KubeAnnotationGroveRuntimeUpdate)
	}

	// Keep the repository and version tag used for version-gated rendering.
	ref, baseDigest, _ := strings.Cut(runtime.Image, "@")
	if _, err := runtimeversion.ParseImageVersion(ref); err != nil || !pinnedDigest.MatchString(baseDigest) {
		return fmt.Errorf("%s requires a version-tagged, digest-pinned base runtime image", consts.KubeAnnotationGroveRuntimeUpdate)
	}
	runtime.Image = ref + "@" + update.Digest
	if update.DrainedPodUID == "" {
		return nil
	}

	// Keep the authorization off the Pod template so advancing it never changes its hash.
	request, err := json.Marshal(groveSidecarRequest{
		Clique: worker.Name, Container: runtime.Name,
		Image: runtime.Image, PodUID: update.DrainedPodUID,
	})
	if err != nil {
		return err
	}
	metav1.SetMetaDataAnnotation(&pcs.ObjectMeta, GroveSidecarRequestAnnotation, string(request))
	return nil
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

	// Require spare capacity before staging a revision for this worker pool.
	if worker.Spec.Replicas < 2 || ptr.Deref(worker.Spec.MinAvailable, worker.Spec.Replicas) >= worker.Spec.Replicas {
		return nil, fmt.Errorf("%s requires at least two workers and room for one unavailable replica", consts.KubeAnnotationGroveRuntimeUpdate)
	}
	if len(worker.Spec.PodSpec.Containers) != 1 || worker.Spec.PodSpec.Containers[0].Name != consts.MainContainerName {
		return nil, fmt.Errorf("%s requires a single main engine container", consts.KubeAnnotationGroveRuntimeUpdate)
	}

	return worker, nil
}
