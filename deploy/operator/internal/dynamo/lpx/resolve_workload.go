/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package lpx

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"math"
	"slices"
	"sync"

	"github.com/ai-dynamo/dynamo/deploy/operator/internal/provideroverride"

	"k8s.io/utils/ptr"
	"sigs.k8s.io/controller-runtime/pkg/client"

	dynamov1beta1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/common"
	commonconsts "github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dra"
)

const (
	// MaxSpecDecodeNumDrafts bounds the supported speculative-decoding draft fanout.
	MaxSpecDecodeNumDrafts = 8

	runtimeModelDraft  = "draft"
	runtimeModelTarget = "target"
)

// ErrUnsupportedRuntime identifies input that the supported LPX runtimes cannot materialize.
var ErrUnsupportedRuntime = errors.New("unsupported LPX runtime")

// ErrBuildSnapshotAcquisition identifies retryable failures while reading the
// immutable build snapshot from its backing store.
var ErrBuildSnapshotAcquisition = errors.New("acquiring immutable LPX build snapshot")

// BuildSnapshotError identifies the component whose manifest could not be read.
type BuildSnapshotError struct {
	Component string
	Err       error
}

func (e *BuildSnapshotError) Error() string { return e.Err.Error() }
func (e *BuildSnapshotError) Unwrap() error { return e.Err }

// WorkloadEvidence survives validation errors that prevent rendering a group.
type WorkloadEvidence struct {
	Checkpoints   map[string]*Checkpoint
	InvalidGroups map[string]bool
}

// ResolveWorkloadGroups returns independent observations even if another group
// fails. Checkpoint pins survive later configuration errors. Only a complete result can be used to render the PodCliqueSet.
func ResolveWorkloadGroups(ctx context.Context, reader client.Reader, dgd *dynamov1beta1.DynamoGraphDeployment, pcsName string, registry ModelRegistry) ([]*Workload, WorkloadEvidence, []error) {
	// A component that serves no endpoint is the draft of the one serving component. With no serving
	// component, it owns its workload.
	components := Components(dgd)
	serving := 0
	for _, component := range components {
		if ServesEndpoint(component) {
			serving++
		}
	}
	if serving != 0 && serving != len(components) && (len(components) != 2 || serving != 1) {
		return nil, WorkloadEvidence{}, []error{fmt.Errorf(
			"%w: %d of %d LPX components serve an endpoint; a component with no conductor role and no agent %q sidecar requires exactly one serving component as its target, or none",
			ErrUnsupportedRuntime, serving, len(components), commonconsts.RuntimeContainerName,
		)}
	}

	acquire := acquireSnapshots(ctx, registry, components)
	var failures []error
	evidence := WorkloadEvidence{Checkpoints: make(map[string]*Checkpoint), InvalidGroups: make(map[string]bool)}
	conflicts := map[string]bool{}
	groups := ComponentGroups(dgd)
	workloads := make([]*Workload, 0, len(groups))
	for _, name := range slices.Sorted(maps.Keys(groups)) {
		workload, errs := resolveWorkload(ctx, reader, dgd, groups[name], acquire, evidence.Checkpoints, pcsName, len(groups) > 1)
		failures = append(failures, errs...)
		for _, err := range errs {
			if !errors.Is(err, ErrBuildSnapshotAcquisition) {
				evidence.InvalidGroups[name] = true
			}
		}
		if workload == nil {
			continue
		}

		// Finalized names must be unique among all workloads in the same PCS.
		for _, previous := range workloads {
			if previous.ScalingGroup() == workload.ScalingGroup() || previous.ResourcePrefix() == workload.ResourcePrefix() {
				failures = append(failures, fmt.Errorf("LPX components %q and %q resolve to conflicting resource names; rename one component", previous.ServingComponentName(), name))
				conflicts[name] = true
				conflicts[previous.ServingComponentName()] = true
				evidence.InvalidGroups[name] = true
				evidence.InvalidGroups[previous.ServingComponentName()] = true
			}
		}
		workloads = append(workloads, workload)
	}
	workloads = slices.DeleteFunc(workloads, func(w *Workload) bool { return conflicts[w.ServingComponentName()] })
	return workloads, evidence, failures
}

// Resolve aliases once and give each remote read its own timeout, including later batches.
func acquireSnapshots(ctx context.Context, registry ModelRegistry, components []*dynamov1beta1.DynamoComponentDeploymentSharedSpec) func(string) (*Build, error) {
	type snapshot struct {
		build *Build
		err   error
	}
	ids, urls := map[string]*snapshot{}, map[string]*snapshot{}
	slots := make(chan struct{}, 4)
	var reads sync.WaitGroup
	for _, stage := range components {
		id := stage.LPX.BuildID
		u, err := registry.BuildURL(id)
		if err != nil {
			ids[id] = &snapshot{err: err}
			continue
		}
		key := u.String()
		result := urls[key]
		if result == nil {
			result = &snapshot{}
			urls[key] = result
			if u.Scheme == BuildSchemeGCS && len(components) > 1 {
				slots <- struct{}{}
				reads.Go(func() {
					defer func() { <-slots }()
					result.build, result.err = registry.AcquireBuild(ctx, id)
				})
			} else {
				result.build, result.err = registry.AcquireBuild(ctx, id)
			}
		}
		ids[id] = result
	}
	reads.Wait()
	return func(id string) (*Build, error) { return ids[id].build, ids[id].err }
}

// CanUseCheckpoint excludes roles that cannot run the hybrid runtime.
func CanUseCheckpoint(stage *dynamov1beta1.DynamoComponentDeploymentSharedSpec) bool {
	conductor := stage.ComponentRole(dynamov1beta1.ComponentRoleLPXConductor)
	return conductor != nil && conductor.PodTemplate != nil && common.FindContainerByName(conductor.PodTemplate.Spec.InitContainers, commonconsts.RuntimeContainerName) != nil
}

// resolveWorkload projects one admitted component group against immutable builds
// and names it in its PodCliqueSet.
// reader, dgd and acquire must be non-nil. componentNames must contain exactly the members
// of one ComponentGroups entry from the admitted dgd, in any order.
// shared reports that the dgd has other component groups in the same PCS.
// Inputs are read without mutation.
func resolveWorkload(
	ctx context.Context,
	reader client.Reader,
	dgd *dynamov1beta1.DynamoGraphDeployment,
	componentNames []string,
	acquire func(string) (*Build, error),
	checkpoints map[string]*Checkpoint,
	pcsName string,
	shared bool,
) (*Workload, []error) {
	// Resolve only this group's native components from the unchanged graph.
	components := make([]*dynamov1beta1.DynamoComponentDeploymentSharedSpec, 0, len(componentNames))
	for _, name := range componentNames {
		components = append(components, dgd.GetComponentByName(name))
	}

	// Preserve draft-before-target runtime identities independently of authored order.
	if len(components) == 2 && ServesEndpoint(components[0]) {
		components[0], components[1] = components[1], components[0]
	}

	// Acquire each build and expand its models in canonical runtime order.
	var (
		failures []error
		snapshot *Build
		pipeline Pipeline

		projections = make([]*ModelProjection, 0, len(components))
	)

	for _, stage := range components {
		model := stage.LPX
		configuredModel := stage.ComponentName

		acquired, err := acquire(model.BuildID)
		if err != nil {
			if errors.Is(err, errInvalidBuildManifest) {
				failures = append(failures, fmt.Errorf("invalid LPX build for model %q build %q: %w", configuredModel, model.BuildID, err))
			} else {
				failures = append(failures, &BuildSnapshotError{Component: configuredModel, Err: fmt.Errorf("%w for model %q build %q: %w", ErrBuildSnapshotAcquisition, configuredModel, model.BuildID, err)})
			}
			continue
		}
		snapshot = acquired

		// Validated model cardinality fixes one runtime shape for the selected workload.
		if pipeline == "" {
			pipeline = PipelineSingle
			if len(components) == 2 {
				pipeline = PipelineSpecDecode
			} else if snapshot.hasCUDAPartitions {
				pipeline = PipelineHybrid
			}
		}

		if pipeline == PipelineHybrid && snapshot.checkpoint != nil && CanUseCheckpoint(stage) {
			checkpoints[configuredModel] = snapshot.checkpoint
		}
		if err := validateWorkloadConductor(ctx, reader, dgd.Namespace, stage, pipeline, snapshot.hasCUDAPartitions); err != nil {
			failures = append(failures, err)
			if errors.Is(err, ErrUnsupportedRuntime) {
				continue
			}
			// Resource validation does not change the immutable projection.
		}

		// Project the component's models from its build once.
		modelNames := expandedModelNames(len(components), ServesEndpoint(stage), int(ptr.Deref(stage.Replicas, 1)))
		intent := ModelProjectionInput{
			Pipeline:        pipeline,
			Models:          modelNames,
			Stage:           stage.ComponentName,
			RuntimeBuildRef: model.BuildID,
			Build:           snapshot,
			LocalPartitions: model.LocalPartitions(),
		}
		projected, err := projectModels(intent)
		if err != nil {
			failures = append(failures, fmt.Errorf("project LPX model %q from build %q: %w", modelNames[0], model.BuildID, err))
			continue
		}

		// Component geometry fixes the Agent count independently of draft fanout.
		if count := stage.ComponentRole(dynamov1beta1.ComponentRoleLPXAgent).Replicas; count != nil && int(*count) != projected[0].agentReplicas {
			failures = append(failures, fmt.Errorf("component %q agent replicas %d must match the compiled count %d", configuredModel, *count, projected[0].agentReplicas))
		}
		projections = append(projections, projected...)
	}

	if len(projections) == 0 {
		return nil, failures
	}
	// The serving component owns explicit capacity or the initial native seed, and the conductor width.
	serving := components[len(components)-1]
	scalingGroupReplicas := ptr.Deref(serving.Replicas, provideroverride.EffectiveGroveMinAvailable(serving))
	conductorReplicas, err := resolveConductorReplicas(serving.ComponentRole(dynamov1beta1.ComponentRoleLPXConductor), pipeline, snapshot)
	if err != nil {
		return nil, append(failures, err)
	}
	workload, err := newWorkload(pcsName, shared, projections, scalingGroupReplicas, conductorReplicas)
	if err != nil {
		return nil, append(failures, err)
	}
	if len(failures) > 0 {
		// A readable target keeps its Agent position even when the draft manifest is unavailable.
		workload.serving = serving.ComponentName
		if len(projections) < len(components) && projections[0].stage == workload.serving {
			workload.agentOffset = int(ptr.Deref(components[0].Replicas, 1))
		}
	}
	return workload, failures
}

// resolveConductorReplicas returns the conductor width of a hybrid workload, and zero for any other
// workload, which has no conductor. An omitted width starts with one complete compiled client
// group. role is the validated conductor role of a hybrid workload; build is its non-nil build.
func resolveConductorReplicas(role *dynamov1beta1.ComponentRoleSpec, pipeline Pipeline, build *Build) (int32, error) {
	if pipeline != PipelineHybrid {
		return 0, nil
	}
	minimum := int64(build.ioFPGACount) * int64(build.ioFanoutFactor)
	if minimum > math.MaxInt32 {
		return 0, fmt.Errorf("minimum Cyborg replicas %d exceeds the PodClique replica limit %d", minimum, math.MaxInt32)
	}
	return ptr.Deref(role.Replicas, int32(minimum)), nil
}

// validateWorkloadConductor checks role requirements that depend on the immutable build.
// reader and component must be non-nil.
func validateWorkloadConductor(
	ctx context.Context,
	reader client.Reader,
	namespace string,
	component *dynamov1beta1.DynamoComponentDeploymentSharedSpec,
	pipeline Pipeline,
	requiresGPU bool,
) error {
	// An LPU-only engine runs in the Agent Pods with its runtime sidecar, alone or with its draft.
	if agentRuntimeSidecar(component) != nil && pipeline == PipelineHybrid {
		return fmt.Errorf(
			"%w: component %q agent %q sidecar requires an LPU-only build; declare the conductor role instead",
			ErrUnsupportedRuntime, component.ComponentName, commonconsts.RuntimeContainerName,
		)
	}

	conductor := component.ComponentRole(dynamov1beta1.ComponentRoleLPXConductor)

	// Validate the selected hybrid runtime's GPU resources and claim bindings.
	if requiresGPU {
		if pipeline == PipelineSpecDecode {
			return fmt.Errorf("%w: the shared speculative runtime requires LPU-only builds", ErrUnsupportedRuntime)
		}
		if conductor == nil {
			return fmt.Errorf("%w: component %q has a hybrid build, which requires the conductor role", ErrUnsupportedRuntime, component.ComponentName)
		}
		template := conductor.PodTemplate
		// The hybrid GPU engine serves only through the LPX sidecar.
		if !CanUseCheckpoint(component) {
			return fmt.Errorf("%w: component %q conductor of a hybrid build requires the LPX sidecar; declare the %q init container",
				ErrUnsupportedRuntime, component.ComponentName, commonconsts.RuntimeContainerName)
		}
		container := common.FindContainerByName(template.Spec.Containers, commonconsts.MainContainerName)
		count, err := dra.ResolveLPXGPUCount(ctx, reader, namespace, &template.Spec, container.Resources)
		if err != nil {
			return fmt.Errorf("component %q conductor resources: %w", component.ComponentName, err)
		}
		if count > 0 {
			return nil
		}
		return fmt.Errorf("component %q conductor main container requires a positive GPU count from scalar resources or resourceClaims", component.ComponentName)
	}

	// Only a hybrid build has a conductor: Cyborg that runs its GPU engine.
	if conductor != nil {
		return fmt.Errorf(
			"%w: component %q conductor requires a hybrid build; an LPU-only engine serves from its agent role through the %q sidecar",
			ErrUnsupportedRuntime, component.ComponentName, commonconsts.RuntimeContainerName,
		)
	}

	return nil
}

func expandedModelNames(componentCount int, target bool, draftCount int) []string {
	// Component membership retains the established default/draft/target identities.
	if componentCount == 1 {
		return []string{"default"}
	}
	if target {
		return []string{runtimeModelTarget}
	}
	names := make([]string, draftCount)
	for index := range names {
		names[index] = fmt.Sprintf("%s%d", runtimeModelDraft, index)
	}
	return names
}
