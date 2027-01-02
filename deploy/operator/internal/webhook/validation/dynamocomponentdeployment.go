/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package validation

import (
	"context"
	"fmt"
	"strings"

	nvidiacomv1beta1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/util/validation/field"
	"sigs.k8s.io/controller-runtime/pkg/webhook/admission"
)

// DynamoComponentDeploymentValidator validates v1beta1 DynamoComponentDeployment resources.
type DynamoComponentDeploymentValidator struct{}

// NewDynamoComponentDeploymentValidator creates a validator for v1beta1 DynamoComponentDeployment.
func NewDynamoComponentDeploymentValidator() *DynamoComponentDeploymentValidator {
	return &DynamoComponentDeploymentValidator{}
}

// dynamoComponentDeploymentValidation carries DCD-specific request state.
// API values and derived traversal state remain explicit validator arguments.
type dynamoComponentDeploymentValidation struct {
	sharedValidation
}

// Validate performs stateless validation on the v1beta1 DynamoComponentDeployment.
// ctx and dcd must not be nil.
func (v *DynamoComponentDeploymentValidator) Validate(
	ctx context.Context,
	dcd *nvidiacomv1beta1.DynamoComponentDeployment,
) (admission.Warnings, error) {
	return v.validate(ctx, dcd, runtimeVersionSourceV1Beta1)
}

func (v *DynamoComponentDeploymentValidator) validate(
	ctx context.Context,
	dcd *nvidiacomv1beta1.DynamoComponentDeployment,
	runtimeVersionSource runtimeVersionValidationSource,
) (admission.Warnings, error) {
	validation := &dynamoComponentDeploymentValidation{
		ctx:                                ctx,
		runtimeVersionSource:               runtimeVersionSource,
		allowMissingRuntimeVersionOverride: true,
	}

	allErrs := validation.validateDynamoComponentDeployment(dcd, nil)
	allErrs = append(allErrs, validation.validateWorkerClassCheckpointOwnership(dcd)...)
	alpha, err := alphaDynamoComponentDeploymentForValidation(dcd)
	if err != nil {
		return nil, fmt.Errorf("cannot validate preserved v1alpha1 DynamoComponentDeployment fields: %w", err)
	}
	allErrs = append(allErrs, validation.validateDynamoComponentDeploymentV1alpha1(alpha, nil, dynamo.DCDUsesOrderedEnvironment(dcd))...)

	return validation.warnings, invalidDynamoComponentDeploymentError(dcd, allErrs)
}

// ValidateUpdate performs complete validation of an updated v1beta1 DCD and
// compares its state with the previous object.
// Shared rules run on converted values for every source API. Alpha validation
// supplements source-only inputs and information lost by conversion, never shared semantics.
// ctx, oldDCD, and newDCD must not be nil. runtimeVersionSource identifies the request's source API.
func (v *DynamoComponentDeploymentValidator) ValidateUpdate(
	ctx context.Context,
	oldDCD *nvidiacomv1beta1.DynamoComponentDeployment,
	newDCD *nvidiacomv1beta1.DynamoComponentDeployment,
	runtimeVersionSource runtimeVersionValidationSource,
) (admission.Warnings, error) {
	validation := &dynamoComponentDeploymentValidation{
		ctx:                                ctx,
		runtimeVersionSource:               runtimeVersionSource,
		ratchetRuntimeVersion:              true,
		allowMissingRuntimeVersionOverride: true,
	}

	allErrs := validation.validateDynamoComponentDeployment(newDCD, oldDCD)
	allErrs = append(allErrs, validation.validateWorkerClassCheckpointOwnership(newDCD)...)
	newAlpha, err := alphaDynamoComponentDeploymentForValidation(newDCD)
	if err != nil {
		return nil, fmt.Errorf("cannot validate preserved v1alpha1 DynamoComponentDeployment fields: %w", err)
	}
	var oldEnv []corev1.EnvVar
	if validation.runtimeVersionSource == runtimeVersionSourceV1Alpha1 {
		oldAlpha, err := alphaDynamoComponentDeploymentForValidation(oldDCD)
		if err != nil {
			return nil, fmt.Errorf("cannot validate old preserved v1alpha1 DynamoComponentDeployment fields: %w", err)
		}
		oldEnv = oldAlpha.Spec.Envs
	}
	allErrs = append(allErrs, validation.validateDynamoComponentDeploymentV1alpha1(newAlpha, oldEnv, dynamo.DCDUsesOrderedEnvironment(newDCD))...)

	allErrs = append(allErrs, validation.validateDynamoComponentDeploymentUpdate(newDCD, oldDCD)...)
	return validation.warnings, invalidDynamoComponentDeploymentError(newDCD, allErrs)
}

// validateWorkerClassCheckpointOwnership limits worker checkpointRef and native sidecar checkpointing to
// DCDs marked as DGD-controller-owned, the supported source for worker
// compatibility. The owner reference selects behavior; it is not an
// authorization boundary for Snapshot access.
func (v *dynamoComponentDeploymentValidation) validateWorkerClassCheckpointOwnership(
	dcd *nvidiacomv1beta1.DynamoComponentDeployment,
) field.ErrorList {
	switch dcd.Spec.ComponentType {
	case nvidiacomv1beta1.ComponentTypeWorker,
		nvidiacomv1beta1.ComponentTypePrefill,
		nvidiacomv1beta1.ComponentTypeDecode:
	default:
		return nil
	}
	component := &dcd.Spec.DynamoComponentDeploymentSharedSpec
	if component.Experimental == nil || component.Experimental.Checkpoint == nil || dcd.GetGraphDeploymentController() != nil {
		return nil
	}
	cfg := component.Experimental.Checkpoint
	checkpointPath := field.NewPath("spec", "experimental", "checkpoint")
	if v.runtimeVersionSource == runtimeVersionSourceV1Alpha1 {
		checkpointPath = field.NewPath("spec", "checkpoint")
	}
	if cfg.Enabled && dynamo.GetComponentDynamoSidecar(component) != nil {
		return field.ErrorList{field.Forbidden(checkpointPath.Child("enabled"), "native sidecar checkpointing requires a DynamoGraphDeployment-managed component")}
	}
	if cfg.CheckpointRef == nil || strings.TrimSpace(*cfg.CheckpointRef) == "" {
		return nil
	}
	return field.ErrorList{field.Forbidden(
		checkpointPath.Child("checkpointRef"),
		"worker-class checkpointRef is supported only on DynamoGraphDeployment-managed components",
	)}
}

// validateDynamoComponentDeployment validates dcd. dcd must not be nil.
func (v *dynamoComponentDeploymentValidation) validateDynamoComponentDeployment(
	dcd *nvidiacomv1beta1.DynamoComponentDeployment,
	oldDCD *nvidiacomv1beta1.DynamoComponentDeployment,
) field.ErrorList {
	var oldSpec *nvidiacomv1beta1.DynamoComponentDeploymentSpec
	var oldMeta *metav1.ObjectMeta
	if oldDCD != nil {
		oldSpec = &oldDCD.Spec
		oldMeta = &oldDCD.ObjectMeta
	}
	allErrs := v.validateObjectMeta(&dcd.ObjectMeta, oldMeta, field.NewPath("metadata"))

	// A standalone component cannot supply the graph's frontend/Planner wiring.
	if dcd.Spec.Retune != nil && dcd.Spec.Retune.Enabled && dcd.GetGraphDeploymentController() == nil {
		allErrs = append(allErrs, field.Forbidden(field.NewPath("spec", "retune"), "enabled Retune is supported only on DynamoGraphDeployment-managed components"))
	}
	return append(allErrs, v.validateDynamoComponentDeploymentSpec(
		&dcd.Spec, oldSpec, field.NewPath("spec"),
		dynamo.DCDUsesOrderedEnvironment(dcd), oldDCD != nil && dynamo.DCDUsesOrderedEnvironment(oldDCD),
	)...)
}

// validateDynamoComponentDeploymentSpec validates spec. spec and fldPath must not be nil.
// oldSpec is nil on create; the booleans select the new and old rendering contracts.
func (v *dynamoComponentDeploymentValidation) validateDynamoComponentDeploymentSpec(
	spec *nvidiacomv1beta1.DynamoComponentDeploymentSpec,
	oldSpec *nvidiacomv1beta1.DynamoComponentDeploymentSpec,
	fldPath *field.Path,
	orderedEnvironment, oldOrderedEnvironment bool,
) field.ErrorList {
	// Standalone DCDs use neither Grove nor live InferencePool discovery.
	const (
		grovePathway                      = false
		validateInferencePoolAvailability = false
	)
	var oldSharedSpec *nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec
	if oldSpec != nil {
		oldSharedSpec = &oldSpec.DynamoComponentDeploymentSharedSpec
	}

	var allErrs field.ErrorList

	// Runtime power is owned by the graph's power controller.
	if spec.Experimental != nil && spec.Experimental.Power != nil {
		allErrs = append(allErrs, field.Forbidden(fldPath.Child("experimental", "power"), "runtime power limits are supported only on DynamoGraphDeployment components"))
	}

	// Report the backend framework resolution failure rendering would hit, so no admitted component fails later.
	if _, err := dynamo.DetermineBackendFrameworkForComponent(&spec.DynamoComponentDeploymentSharedSpec, spec.BackendFramework); err != nil {
		allErrs = append(allErrs, field.Invalid(fldPath.Child("backendFramework"), spec.BackendFramework, err.Error()))
	}

	// Entering the semantic contract does not grandfather an ineligible legacy list.
	if orderedEnvironment {
		var oldEnv []corev1.EnvVar
		if oldSpec != nil && oldOrderedEnvironment {
			oldEnv = oldSpec.Env
		}
		allErrs = append(allErrs, v.validateEnvVars(spec.Env, oldEnv, fldPath.Child("env"), orderedEnvironment)...)
	}
	allErrs = append(allErrs, validateElasticEPRequiresCommand(spec.BackendFramework, &spec.DynamoComponentDeploymentSharedSpec, fldPath)...)
	allErrs = append(allErrs, dynamo.ValidateSnapshotFailover(&spec.DynamoComponentDeploymentSharedSpec, fldPath, spec.BackendFramework)...)
	allErrs = append(allErrs, v.validateDynamoComponentDeploymentSharedSpec(
		&spec.DynamoComponentDeploymentSharedSpec,
		fldPath,
		dynamoComponentDeploymentSharedSpecValidationOptions{
			sourcePath:                        fldPath,
			grovePathway:                      grovePathway,
			validateInferencePoolAvailability: validateInferencePoolAvailability,
			backendFramework:                  spec.BackendFramework,
			oldComponent:                      oldSharedSpec,
		},
	)...)
	return allErrs
}

// validateDynamoComponentDeploymentUpdate validates an update. newDCD and oldDCD must not be nil.
func (v *dynamoComponentDeploymentValidation) validateDynamoComponentDeploymentUpdate(
	newDCD *nvidiacomv1beta1.DynamoComponentDeployment,
	oldDCD *nvidiacomv1beta1.DynamoComponentDeployment,
) field.ErrorList {
	allErrs := v.validateObjectMetaUpdate(&newDCD.ObjectMeta, &oldDCD.ObjectMeta, field.NewPath("metadata"))
	return append(allErrs, v.validateDynamoComponentDeploymentSpecUpdate(
		&newDCD.Spec,
		&oldDCD.Spec,
		field.NewPath("spec"),
	)...)
}

// validateDynamoComponentDeploymentSpecUpdate validates a spec update.
// newSpec, oldSpec, and fldPath must not be nil.
func (v *dynamoComponentDeploymentValidation) validateDynamoComponentDeploymentSpecUpdate(
	newSpec *nvidiacomv1beta1.DynamoComponentDeploymentSpec,
	oldSpec *nvidiacomv1beta1.DynamoComponentDeploymentSpec,
	fldPath *field.Path,
) field.ErrorList {
	// Standalone DCD updates preserve direct replica modification.
	const canModifyReplicas = true

	allErrs := field.ErrorList{}
	if newSpec.BackendFramework != oldSpec.BackendFramework {
		v.warn("Changing spec.backendFramework may cause unexpected behavior")
		allErrs = append(allErrs, field.Invalid(
			fldPath.Child("backendFramework"),
			newSpec.BackendFramework,
			"is immutable and cannot be changed after creation",
		))
	}

	allErrs = append(allErrs, v.validateDynamoComponentDeploymentSharedSpecUpdate(
		&newSpec.DynamoComponentDeploymentSharedSpec,
		&oldSpec.DynamoComponentDeploymentSharedSpec,
		fldPath,
		fldPath,
		canModifyReplicas,
		nvidiacomv1beta1.DynamoComponentDeploymentGVK.GroupKind(),
	)...)
	return allErrs
}
