// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package dynamo

import (
	"encoding/json"
	"fmt"
	"regexp"
	"strings"

	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/runtimeversion"
	grove "github.com/ai-dynamo/grove/operator/api/core/v1alpha1"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/utils/ptr"
)

const (
	runtimeUpdateAnnotation = "nvidia.com/grove-runtime-update"
	// GroveSidecarRequestAnnotation passes a single update authorization to Grove.
	GroveSidecarRequestAnnotation = "grove.io/in-place-sidecar-update"
)

var pinnedDigest = regexp.MustCompile("^sha256:[a-f0-9]{64}$")

// applyGroveRuntimeUpdate keeps the base image in the DGD worker generation.
// The explicit digest is durable across reconciles, replacement Pods and scale-out.
// A drain acknowledgement authorizes exactly one Pod in that generation.
// existing is nil on initial creation.
func applyGroveRuntimeUpdate(dgd *v1beta1.DynamoGraphDeployment, pcs *grove.PodCliqueSet, existing *grove.PodCliqueSet) error {
	// Never accept a provider authorization via generic spec annotations.
	if _, ok := pcs.Annotations[GroveSidecarRequestAnnotation]; ok {
		return fmt.Errorf("%s is reserved for %s", GroveSidecarRequestAnnotation, runtimeUpdateAnnotation)
	}
	raw, enabled := dgd.Annotations[runtimeUpdateAnnotation]
	if !enabled {
		return nil
	}

	// An older Grove controller must retain the running Pods even if it ignores the request.
	if pcs.Spec.UpdateStrategy == nil || pcs.Spec.UpdateStrategy.Type != grove.OnDeleteStrategy ||
		(existing != nil && (existing.Spec.UpdateStrategy == nil || existing.Spec.UpdateStrategy.Type != grove.OnDeleteStrategy)) {
		return fmt.Errorf("%s requires OnDelete before changing the runtime", runtimeUpdateAnnotation)
	}
	var update struct {
		WorkerHash    string
		Digest        string
		DrainedPodUID string
	}
	if err := json.Unmarshal([]byte(raw), &update); err != nil {
		return fmt.Errorf("invalid %s: %w", runtimeUpdateAnnotation, err)
	}
	if update.WorkerHash == "" || !pinnedDigest.MatchString(update.Digest) {
		return fmt.Errorf("%s requires workerHash and a sha256 digest", runtimeUpdateAnnotation)
	}

	// Keep the first release limited to one standalone aggregate worker pool.
	var worker *grove.PodCliqueTemplateSpec
	for _, clique := range pcs.Spec.Template.Cliques {
		role := clique.Labels[consts.KubeLabelDynamoComponentType]
		if !IsWorkerComponent(role) {
			continue
		}
		if worker != nil || role != consts.ComponentTypeWorker || clique.Labels[consts.KubeLabelDynamoSubComponentType] != "" {
			return fmt.Errorf("%s requires one aggregate worker pool", runtimeUpdateAnnotation)
		}
		worker = clique
	}
	if worker == nil || len(pcs.Spec.Template.PodCliqueScalingGroupConfigs) > 0 || worker.Labels[consts.KubeLabelDynamoWorkerHash] != update.WorkerHash {
		return fmt.Errorf("%s requires a standalone worker with the requested workerHash", runtimeUpdateAnnotation)
	}

	// Require spare capacity before staging a revision for this worker pool.
	if worker.Spec.Replicas < 2 || ptr.Deref(worker.Spec.MinAvailable, worker.Spec.Replicas) >= worker.Spec.Replicas {
		return fmt.Errorf("%s requires at least two workers and room for one unavailable replica", runtimeUpdateAnnotation)
	}
	if len(worker.Spec.PodSpec.Containers) != 1 || worker.Spec.PodSpec.Containers[0].Name != consts.MainContainerName {
		return fmt.Errorf("%s requires a single main engine container", runtimeUpdateAnnotation)
	}

	// Change only the digest. The base repository, version tag and version-gated rendering stay fixed.
	runtime := findRuntimeInitContainer(&worker.Spec.PodSpec)
	if runtime == nil || ptr.Deref(runtime.RestartPolicy, "") != corev1.ContainerRestartPolicyAlways || len(runtime.RestartPolicyRules) > 0 {
		return fmt.Errorf("%s requires a native runtime sidecar without restart rules", runtimeUpdateAnnotation)
	}
	ref, baseDigest, _ := strings.Cut(runtime.Image, "@")
	if _, err := runtimeversion.ParseImageVersion(ref); err != nil || !pinnedDigest.MatchString(baseDigest) {
		return fmt.Errorf("%s requires a version-tagged, digest-pinned base runtime image", runtimeUpdateAnnotation)
	}
	runtime.Image = ref + "@" + update.Digest
	if update.DrainedPodUID == "" {
		return nil
	}

	// Keep the authorization off the Pod template so advancing it never changes its hash.
	request, err := json.Marshal(map[string]string{"clique": worker.Name, "container": runtime.Name, "image": runtime.Image, "podUID": update.DrainedPodUID})
	if err != nil {
		return err
	}
	if pcs.Annotations == nil {
		pcs.Annotations = make(map[string]string)
	}
	pcs.Annotations[GroveSidecarRequestAnnotation] = string(request)
	return nil
}
