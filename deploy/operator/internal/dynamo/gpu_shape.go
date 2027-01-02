/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package dynamo

import (
	"context"
	"fmt"
	"strings"

	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	commonconsts "github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dra"
	grovev1alpha1 "github.com/ai-dynamo/grove/operator/api/core/v1alpha1"
	corev1 "k8s.io/api/core/v1"
	"sigs.k8s.io/controller-runtime/pkg/client"
)

// GPUShape separates inference-engine width from the unique GPU allocation
// added when the component scales by one replica.
type GPUShape struct {
	GPUsPerEngine  int64
	GPUsPerReplica int64
}

// ResolveGroveGPUShapes computes one GPU shape per Grove-managed component.
// Structural role multiplicities are used so checkpoint gating to zero does
// not erase the future cost of one component replica.
func ResolveGroveGPUShapes(
	ctx context.Context,
	reader client.Reader,
	dgd *v1beta1.DynamoGraphDeployment,
	isDelegated func(*v1beta1.DynamoComponentDeploymentSharedSpec) bool,
	pcs *grovev1alpha1.PodCliqueSet,
) (map[string]GPUShape, error) {
	shapes := make(map[string]GPUShape)
	for i := range dgd.Spec.Components {
		component := &dgd.Spec.Components[i]
		if isDelegatedComponent(component, isDelegated) {
			continue
		}
		roleCounts := make(map[string]int32)
		for _, role := range expandRolesForComponent(
			component.ComponentName,
			component.Replicas,
			component.GetNumberOfNodes(),
			component,
		) {
			roleCounts[strings.ToLower(role.Name)] = role.Replicas
		}

		pods := make([]PodSpecMultiplicity, 0)
		for cliqueIndex := range pcs.Spec.Template.Cliques {
			clique := pcs.Spec.Template.Cliques[cliqueIndex]
			if clique == nil {
				continue
			}
			if clique.Labels[commonconsts.KubeLabelDynamoComponent] != component.ComponentName {
				continue
			}
			multiplicity := int32(1)
			if component.UsesPCSG() {
				multiplicity = roleCounts[clique.Name]
			}
			pods = append(pods, PodSpecMultiplicity{
				PodSpec:     &clique.Spec.PodSpec,
				Count:       multiplicity,
				Labels:      clique.Labels,
				Annotations: clique.Annotations,
			})
		}
		if len(pods) == 0 {
			continue
		}

		shape, err := ResolveGPUShape(ctx, reader, dgd.Namespace, component, pods)
		if err != nil {
			return nil, fmt.Errorf("resolve Grove GPU shape for component %q: %w", component.ComponentName, err)
		}
		if shape == nil {
			continue
		}
		if component.IsInterPodGMSEnabled() {
			shape.GPUsPerReplica += shape.GPUsPerEngine
		}
		shapes[component.ComponentName] = *shape
	}
	return shapes, nil
}

type PodSpecMultiplicity = dra.PodSpecMultiplicity

// RenderedPods preserves sharing metadata from the non-nil workload template.
func RenderedPods(template *corev1.PodTemplateSpec, count int32) PodSpecMultiplicity {
	return PodSpecMultiplicity{
		PodSpec:     &template.Spec,
		Count:       count,
		Labels:      template.Labels,
		Annotations: template.Annotations,
	}
}

// ResolveGPUShape computes the engine width from the component's main
// containers and the replica cost from rendered Pod specs. Mixed or partitioned
// Ascend resources have no single device budget and return a nil shape.
func ResolveGPUShape(
	ctx context.Context,
	reader client.Reader,
	namespace string,
	component *v1beta1.DynamoComponentDeploymentSharedSpec,
	pods []PodSpecMultiplicity,
) (*GPUShape, error) {
	if component == nil {
		return nil, fmt.Errorf("component is nil")
	}

	// Resolve both views before deciding whether the component is homogeneous.
	enginePods, err := engineMainContainerPods(component)
	if err != nil {
		return nil, err
	}
	engine, err := dra.ResolvePodSetAcceleratorCounts(ctx, reader, namespace, enginePods)
	if err != nil {
		return nil, err
	}
	replica, err := dra.ResolvePodSetAcceleratorCounts(ctx, reader, namespace, pods)
	if err != nil {
		return nil, err
	}

	// Omit both fields for mixed devices without blocking workload reconciliation.
	// A device-free component still publishes explicit zeros.
	if engine.Unsupported || replica.Unsupported {
		return nil, nil
	}
	if engine.AscendResource != "" && replica.AscendResource != "" && engine.AscendResource != replica.AscendResource {
		return nil, nil
	}

	// Sharing can be declared by the component or inherited during rendering.
	if engine.NPUs > 0 || replica.NPUs > 0 {
		if engine.GPUs > 0 || replica.GPUs > 0 || engine.HasOtherGPU || replica.HasOtherGPU {
			return nil, nil
		}
		for _, template := range ComponentPodTemplates(component) {
			if hasAscendSharing(template.Labels, template.Annotations) {
				return nil, nil
			}
		}
		for _, pod := range pods {
			if hasAscendSharing(pod.Labels, pod.Annotations) {
				return nil, nil
			}
		}
	}
	return &GPUShape{
		GPUsPerEngine:  int64(engine.GPUs + engine.NPUs),
		GPUsPerReplica: int64(replica.GPUs + replica.NPUs),
	}, nil
}

func hasAscendSharing(labels, annotations map[string]string) bool {
	// MindCluster's scheduler reads labels and its device plugin reads annotations.
	if annotations["huawei.com/schedule_policy"] == "chip1-softShareDev" {
		return true
	}
	for _, fields := range []map[string]string{labels, annotations} {
		for key := range fields {
			if strings.HasPrefix(key, "huawei.com/scheduler.softShareDev.") {
				return true
			}
		}
	}

	// HAMi template mode still requires a separate resource for partial memory.
	_, policy := annotations["huawei.com/enpu-policy"]
	mode := strings.TrimSpace(annotations["huawei.com/vnpu-mode"])
	return policy || (mode != "" && mode != "template")
}

// engineMainContainerPods returns only the engine containers and their
// structural role multiplicities. Sidecar GPUs contribute to replica cost but
// are not part of the inference-engine width.
func engineMainContainerPods(component *v1beta1.DynamoComponentDeploymentSharedSpec) ([]dra.PodSpecMultiplicity, error) {
	if !HasRolePodTemplates(component) {
		return []dra.PodSpecMultiplicity{{
			PodSpec: mainContainerPodSpec(component),
			Count:   component.GetNumberOfNodes(),
		}}, nil
	}

	roleCounts := []struct {
		role  Role
		count int32
	}{
		{role: RoleLeader, count: 1},
		{role: RoleWorker, count: component.GetNumberOfNodes() - 1},
	}
	enginePods := make([]dra.PodSpecMultiplicity, 0, len(roleCounts))
	for _, roleCount := range roleCounts {
		effective, err := EffectiveComponentForRole(component, roleCount.role)
		if err != nil {
			return nil, err
		}
		enginePods = append(enginePods, dra.PodSpecMultiplicity{
			PodSpec: mainContainerPodSpec(effective),
			Count:   roleCount.count,
		})
	}
	return enginePods, nil
}

func mainContainerPodSpec(component *v1beta1.DynamoComponentDeploymentSharedSpec) *corev1.PodSpec {
	podSpec := &corev1.PodSpec{}
	if component.PodTemplate == nil {
		return podSpec
	}
	podSpec = component.PodTemplate.Spec.DeepCopy()
	podSpec.Containers = nil
	podSpec.InitContainers = nil
	if main := GetMainContainer(component); main != nil {
		podSpec.Containers = []corev1.Container{*main.DeepCopy()}
	}
	return podSpec
}
