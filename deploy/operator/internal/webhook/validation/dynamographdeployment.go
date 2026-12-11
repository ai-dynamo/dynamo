/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
	"slices"
	"sort"
	"strings"

	nvidiacomv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1alpha1"
	nvidiacomv1beta1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	disaggregatedset "github.com/ai-dynamo/dynamo/deploy/operator/internal/controller/disaggregatedset"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo"
	dynamolpx "github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo/lpx"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/features"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/features/compatibility"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/provideroverride"
	internalwebhook "github.com/ai-dynamo/dynamo/deploy/operator/internal/webhook"
	grovev1alpha1 "github.com/ai-dynamo/grove/operator/api/core/v1alpha1"
	authenticationv1 "k8s.io/api/authentication/v1"
	corev1 "k8s.io/api/core/v1"
	k8serrors "k8s.io/apimachinery/pkg/api/errors"
	apivalidation "k8s.io/apimachinery/pkg/api/validation"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	k8svalidation "k8s.io/apimachinery/pkg/util/validation"
	"k8s.io/apimachinery/pkg/util/validation/field"
	k8sptr "k8s.io/utils/ptr"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/webhook/admission"
)

// DynamoGraphDeploymentValidator validates v1beta1 DynamoGraphDeployment resources.
type DynamoGraphDeploymentValidator struct {
	mgr ctrl.Manager
}

// NewDynamoGraphDeploymentValidator creates a validator for v1beta1 DynamoGraphDeployment.
// mgr must not be nil.
func NewDynamoGraphDeploymentValidator(mgr ctrl.Manager) *DynamoGraphDeploymentValidator {
	return &DynamoGraphDeploymentValidator{mgr: mgr}
}

// dynamoGraphDeploymentValidation carries DGD-specific request state.
// API values and derived traversal state remain explicit validator arguments.
type dynamoGraphDeploymentValidation struct {
	sharedValidation
	userInfo          *authenticationv1.UserInfo
	operatorPrincipal string
}

type dynamoGraphDeploymentSpecValidationOptions struct {
	alphaServices           map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec
	pcsName                 string
	generation              int64
	workloadProvider        string
	componentFrameworks     map[string]string
	backendFrameworkErr     error
	grovePathway            bool
	grovePathwayRequirement string
	oldComponents           map[string]*nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec
	oldEnv                  []corev1.EnvVar
	orderedEnvironment      bool
	groveUpdateStrategy     grovev1alpha1.UpdateStrategyType
	oldGroveUpdateStrategy  grovev1alpha1.UpdateStrategyType
}

// Validate validates current state on a converted storage-version DynamoGraphDeployment.
// Shared rules run for every source API; Alpha validation only supplements inputs
// unavailable after conversion.
// ctx and deployment must not be nil.
func (v *DynamoGraphDeploymentValidator) Validate(
	ctx context.Context,
	deployment *nvidiacomv1beta1.DynamoGraphDeployment,
	runtimeVersionSource runtimeVersionValidationSource,
) (admission.Warnings, error) {
	validation := &dynamoGraphDeploymentValidation{
		ctx:                  ctx,
		mgr:                  v.mgr,
		runtimeVersionSource: runtimeVersionSource,
	}

	alpha, err := alphaDynamoGraphDeploymentForValidation(deployment)
	if err != nil {
		return nil, fmt.Errorf("cannot validate preserved v1alpha1 DynamoGraphDeployment fields: %w", err)
	}
	allErrs := validation.validateDynamoGraphDeployment(deployment, nil, alpha.Spec.Services)
	allErrs = append(allErrs, validation.validateDynamoGraphDeploymentV1alpha1(alpha, nil)...)

	return validation.warnings, invalidDynamoGraphDeploymentError(deployment, allErrs)
}

// ValidateUpdate performs complete validation and compares old and new v1beta1 DGD objects.
// Shared rules consume converted values for every source API. Alpha validation is
// supplemental; submitted field paths do not change shared rule ownership.
// ctx, oldDGD, and newDGD must not be nil. runtimeVersionSource identifies the request's source API.
// If userInfo is nil, replica changes for DGDSA-enabled components fail closed.
func (v *DynamoGraphDeploymentValidator) ValidateUpdate(
	ctx context.Context,
	oldDGD *nvidiacomv1beta1.DynamoGraphDeployment,
	newDGD *nvidiacomv1beta1.DynamoGraphDeployment,
	userInfo *authenticationv1.UserInfo,
	operatorPrincipal string,
	runtimeVersionSource runtimeVersionValidationSource,
) (admission.Warnings, error) {
	validation := &dynamoGraphDeploymentValidation{
		ctx:                   ctx,
		mgr:                   v.mgr,
		runtimeVersionSource:  runtimeVersionSource,
		ratchetRuntimeVersion: true,
		userInfo:              userInfo,
		operatorPrincipal:     operatorPrincipal,
	}

	newAlpha, err := alphaDynamoGraphDeploymentForValidation(newDGD)
	if err != nil {
		return nil, fmt.Errorf("cannot validate preserved v1alpha1 DynamoGraphDeployment fields: %w", err)
	}
	allErrs := validation.validateDynamoGraphDeployment(newDGD, oldDGD, newAlpha.Spec.Services)

	// Alpha source lists retain their complete ordered old values for ratcheting.
	var oldAlpha *nvidiacomv1alpha1.DynamoGraphDeployment
	if validation.runtimeVersionSource == runtimeVersionSourceV1Alpha1 {
		oldAlpha, err = alphaDynamoGraphDeploymentForValidation(oldDGD)
		if err != nil {
			return nil, fmt.Errorf("cannot validate old preserved v1alpha1 DynamoGraphDeployment fields: %w", err)
		}
	}
	allErrs = append(allErrs, validation.validateDynamoGraphDeploymentV1alpha1(newAlpha, oldAlpha)...)

	// New-state failures must not hide independent update errors.
	allErrs = append(allErrs, validation.validateDynamoGraphDeploymentUpdate(newDGD, oldDGD)...)
	if validation.runtimeVersionSource == runtimeVersionSourceV1Alpha1 {
		allErrs = append(allErrs, validation.validateDynamoGraphDeploymentSpecUpdateV1alpha1(
			&newAlpha.Spec,
			&oldAlpha.Spec,
			field.NewPath("spec"),
		)...)
	}
	return validation.warnings, invalidDynamoGraphDeploymentError(newDGD, allErrs)
}

// ValidateTerminatingUpdate validates an update to a DynamoGraphDeployment that
// already carries a deletionTimestamp.
//
// Only the metadata update rules run. A finalizer can hold an object terminating
// for an arbitrary period, so durable controller-owned metadata still has to be
// protected, but any rule that judges the new object on its own can refuse the
// cleanup update a legacy object needs and leave it impossible to finalize. The
// v1alpha1 compatibility view returns a hard error for an object that cannot
// round-trip.
//
// ctx, oldDGD, and newDGD must not be nil. If userInfo is nil, provider
// materialization fails closed.
func (v *DynamoGraphDeploymentValidator) ValidateTerminatingUpdate(
	ctx context.Context,
	oldDGD *nvidiacomv1beta1.DynamoGraphDeployment,
	newDGD *nvidiacomv1beta1.DynamoGraphDeployment,
	userInfo *authenticationv1.UserInfo,
	operatorPrincipal string,
) (admission.Warnings, error) {
	// runtimeVersionSource is inert here: the metadata-only path never consults
	// it, and the Disabled variant went away when runtime-version validation
	// moved to the ratchet flag, so this carries the v1beta1 default.
	validation := &dynamoGraphDeploymentValidation{
		ctx:                  ctx,
		mgr:                  v.mgr,
		runtimeVersionSource: runtimeVersionSourceV1Beta1,
		userInfo:             userInfo,
		operatorPrincipal:    operatorPrincipal,
	}

	allErrs := validation.validateObjectMetaUpdate(
		&newDGD.ObjectMeta,
		&oldDGD.ObjectMeta,
		field.NewPath("metadata"),
	)
	return validation.warnings, invalidDynamoGraphDeploymentError(newDGD, allErrs)
}

// validateDynamoGraphDeployment validates dgd. dgd must not be nil.
func (v *dynamoGraphDeploymentValidation) validateDynamoGraphDeployment(
	dgd *nvidiacomv1beta1.DynamoGraphDeployment,
	oldDGD *nvidiacomv1beta1.DynamoGraphDeployment,
	alphaServices map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec,
) field.ErrorList {
	allErrs := field.ErrorList{}
	allErrs = append(allErrs, v.validateObjectMeta(
		&dgd.ObjectMeta,
		field.NewPath("metadata"),
		hasIntraPodFailover(&dgd.Spec),
		dgd.HasLPXComponent(),
	)...)

	// Validate desired strategy intent; admission has no observed PCS rollout state.
	updateStrategy, err := dynamo.ResolveGroveUpdateStrategy(dgd, nil)
	if err != nil {
		// The metadata validator reports an invalid annotation at its exact path.
		updateStrategy = nil
	}

	// Compare desired strategy intent to suppress repeated warnings on unrelated updates.
	oldStrategy := grovev1alpha1.RollingRecreateStrategy
	if oldDGD != nil {
		resolved, oldErr := dynamo.ResolveGroveUpdateStrategy(oldDGD, nil)
		if oldErr == nil {
			oldStrategy = k8sptr.Deref(resolved, grovev1alpha1.RollingRecreateStrategy)
		}
	}

	groveEnabled := features.MustGateFrom(v.ctx).Enabled(features.Grove)
	grovePathway, grovePathwayRequirement := grovePathwayForDynamoGraphDeployment(groveEnabled, dgd)
	workloadProvider := dgd.Annotations[consts.KubeAnnotationWorkloadProvider]
	var oldComponents map[string]*nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec
	if oldDGD != nil {
		oldComponents = componentsByName(oldDGD.Spec.Components)
	}
	// Resolve the framework the generated DCDs carry so admission matches rendering.
	graphBackendFramework, frameworkErr := dynamo.BackendFrameworkForGeneratedDCDs(dgd)
	if frameworkErr != nil {
		graphBackendFramework = dgd.Spec.BackendFramework
	}

	// Resolve each component against the framework its serving rendering path uses.
	var dsSelection map[string]string
	if workloadProvider == consts.WorkloadProviderDisaggregatedSet {
		selection, _ := disaggregatedset.Select(dgd)
		dsSelection = selection.ComponentToRole
	}
	componentFrameworks := make(map[string]string, len(dgd.Spec.Components))
	for i := range dgd.Spec.Components {
		component := &dgd.Spec.Components[i]
		componentFrameworks[component.ComponentName] = dynamo.ServingPathBackendFramework(
			dgd, component, graphBackendFramework, grovePathway, dsSelection,
		)
	}
	specOpts := dynamoGraphDeploymentSpecValidationOptions{
		alphaServices:           alphaServices,
		generation:              dgd.Generation,
		workloadProvider:        workloadProvider,
		componentFrameworks:     componentFrameworks,
		backendFrameworkErr:     frameworkErr,
		grovePathway:            grovePathway,
		grovePathwayRequirement: grovePathwayRequirement,
		oldComponents:           oldComponents,
		orderedEnvironment:      compatibility.OrderedEnvironmentVariables.Enabled(dgd.Annotations),
		groveUpdateStrategy:     k8sptr.Deref(updateStrategy, grovev1alpha1.RollingRecreateStrategy),
		oldGroveUpdateStrategy:  oldStrategy,
	}
	// Preserve the full old list; duplicate-name ratcheting is limited to legacy origins.
	if oldDGD != nil {
		specOpts.oldEnv = oldDGD.Spec.Env
	}
	if grovePathway {
		specOpts.pcsName = dynamo.PCSNameForDGD(
			dgd,
			(*nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec).ManagedByExternalController,
		)
	}
	allErrs = append(allErrs, v.validateDynamoGraphDeploymentSpec(&dgd.Spec, field.NewPath("spec"), specOpts)...)

	// LPX children require the Grove route for materialization.
	if dgd.HasLPXComponent() && !grovePathway {
		allErrs = append(allErrs, field.Forbidden(field.NewPath("spec", "components"), grovePathwayRequirement))
	}
	allErrs = append(allErrs, validateGroveMultinodeRestartAnnotation(dgd, grovePathway, grovePathwayRequirement)...)

	return allErrs
}

// validateObjectMeta validates DGD objectMeta. objectMeta and fldPath must not be nil.
func (v *dynamoGraphDeploymentValidation) validateObjectMeta(
	objectMeta *metav1.ObjectMeta,
	fldPath *field.Path,
	hasIntraPodFailover bool,
	hasLPXComponent bool,
) field.ErrorList {
	allErrs := field.ErrorList{}
	annotationsPath := fldPath.Child("annotations")
	allErrs = append(allErrs, v.sharedValidation.validateObjectMeta(objectMeta, nil, fldPath)...)
	if value, invalid := invalidVLLMDistributedExecutorBackendAnnotation(objectMeta.Annotations); invalid {
		allErrs = append(allErrs, field.Invalid(
			annotationsPath.Key(consts.KubeAnnotationVLLMDistributedExecutorBackend),
			value,
			`must be "mp" or "ray"`,
		))
	}
	// Parse strategy annotations with the same value set used by the renderer.
	if value, exists := objectMeta.Annotations[consts.KubeAnnotationGroveUpdateStrategy]; exists {
		strategy, err := dynamo.ParseGroveUpdateStrategy(value)
		if err != nil {
			allErrs = append(allErrs, field.NotSupported(annotationsPath.Key(consts.KubeAnnotationGroveUpdateStrategy), value, dynamo.SupportedGroveUpdateStrategies()))
		}

		// OnDelete leaves LPX Pods on stale templates, which the LPX scheduler treats as dependency loss.
		if hasLPXComponent && strategy == grovev1alpha1.OnDeleteStrategy {
			allErrs = append(allErrs, field.Invalid(
				annotationsPath.Key(consts.KubeAnnotationGroveUpdateStrategy),
				value,
				`must be "Coherent" or "RollingRecreate" when LPX components are configured`,
			))
		}
	}
	if value, exists := objectMeta.Annotations[consts.KubeAnnotationDynamoKubeDiscoveryMode]; exists && value != "pod" && value != "container" {
		allErrs = append(allErrs, field.NotSupported(
			annotationsPath.Key(consts.KubeAnnotationDynamoKubeDiscoveryMode),
			value,
			[]string{"pod", "container"},
		))
	}
	// Restrict the durable workload provider to programs implemented by the controller.
	if value, exists := objectMeta.Annotations[consts.KubeAnnotationWorkloadProvider]; exists &&
		!isSupportedWorkloadProvider(value) {
		allErrs = append(allErrs, field.NotSupported(
			annotationsPath.Key(consts.KubeAnnotationWorkloadProvider),
			value,
			supportedWorkloadProviders(),
		))
	}

	if hasIntraPodFailover && objectMeta.Annotations[consts.KubeAnnotationDynamoKubeDiscoveryMode] != "container" {
		allErrs = append(allErrs, field.Invalid(
			annotationsPath.Key(consts.KubeAnnotationDynamoKubeDiscoveryMode),
			objectMeta.Annotations[consts.KubeAnnotationDynamoKubeDiscoveryMode],
			`must be "container" when intra-pod failover is configured`,
		))
	}

	return allErrs
}

// validateDynamoGraphDeploymentSpec validates dgd.Spec. dgd and fldPath must not be nil.
//
//nolint:gocyclo // Keep the complete graph validation pass and its field paths together.
func (v *dynamoGraphDeploymentValidation) validateDynamoGraphDeploymentSpec(
	spec *nvidiacomv1beta1.DynamoGraphDeploymentSpec,
	fldPath *field.Path,
	opts dynamoGraphDeploymentSpecValidationOptions,
) field.ErrorList {
	const validateInferencePoolAvailability = true

	allErrs := field.ErrorList{}

	// Count graph-scoped owners before validating each component's local fields.
	lpxComponentCount, independentEngineCount, frontendCount, plannerCount := 0, 0, 0, 0
	for i := range spec.Components {
		component := &spec.Components[i]
		if component.ComponentType == nvidiacomv1beta1.ComponentTypeFrontend {
			frontendCount++
		}
		if component.ComponentType == nvidiacomv1beta1.ComponentTypePlanner {
			plannerCount++
		}
		if spec.Components[i].IsLPX() {
			lpxComponentCount++
			if dynamolpx.ServesEndpoint(&spec.Components[i]) {
				independentEngineCount++
			}
		}
	}

	// Validate the root provider fragment against the selected graph workload program.
	if spec.ProviderOverride != nil && lpxComponentCount > 0 {
		allErrs = append(allErrs, field.Forbidden(fldPath.Child("providerOverride"), "LPX does not support Grove topology overrides on the deployment"))
	} else if spec.ProviderOverride != nil {
		allErrs = append(allErrs, v.validateProviderOverride(
			spec.ProviderOverride,
			fldPath.Child("providerOverride"),
			providerOverrideValidationOptions{
				supported:        true,
				workloadProvider: opts.workloadProvider,
				scope:            provideroverride.ScopeRoot,
			},
		)...)
	}

	if spec.PriorityClassName != "" && !opts.grovePathway {
		allErrs = append(allErrs, field.Forbidden(fldPath.Child("priorityClassName"), opts.grovePathwayRequirement))
	}

	componentsPath := fldPath.Child("components")
	if len(spec.Components) == 0 {
		allErrs = append(allErrs, field.Required(componentsPath, "must have at least one component"))
	}
	// Keep availability defaulting consistent while migrating the graph to its native minimum form.
	hasLegacyMinimum := false
	for i := range spec.Components {
		hasLegacyMinimum = hasLegacyMinimum || spec.Components[i].MinAvailable != nil
	}
	if hasLegacyMinimum {
		for i := range spec.Components {
			component := &spec.Components[i]
			if component.ProviderOverride == nil {
				continue
			}
			if _, native := provideroverride.GroveMinAvailable(component.ProviderOverride.Value.Raw); native {
				allErrs = append(allErrs, field.Forbidden(componentsPath.Index(i).Child("providerOverride", "value"), "cannot mix provider-native minAvailable with deprecated component minAvailable; migrate all components together"))
			}
		}
	}

	components := componentsByName(spec.Components)
	hasLPXComponent := lpxComponentCount > 0
	for i := range spec.Components {
		component := &spec.Components[i]
		componentPath := componentsPath.Index(i)

		// Ordinary Planners also attempt cleanup against the graph's Retune Leases.
		if component.Retune != nil && component.Retune.Enabled {
			retunePath := componentPath.Child("retune")
			if frontendCount != 1 {
				allErrs = append(allErrs, field.Forbidden(retunePath, "enabled Retune requires exactly one frontend component selected by type"))
			}
			if plannerCount != 1 {
				allErrs = append(allErrs, field.Forbidden(retunePath, "enabled Retune requires exactly one Planner component in the DGD"))
			}
		}

		// Draft fanout expands models; the target owns the shared endpoint and availability.
		if lpxComponentCount == 2 && independentEngineCount == 1 && component.IsLPX() {
			replicas := k8sptr.Deref(component.Replicas, 1)
			if !dynamolpx.ServesEndpoint(component) {
				if replicas > dynamolpx.MaxSpecDecodeNumDrafts {
					allErrs = append(allErrs, field.Invalid(componentPath.Child("replicas"), replicas, "draft replicas must be between 1 and 8"))
				}
				if component.ModelRef != nil {
					allErrs = append(allErrs, field.Forbidden(componentPath.Child("modelRef"), "the shared target owns the serving endpoint"))
				}
				if component.ProviderOverride != nil {
					allErrs = append(allErrs, field.Forbidden(componentPath.Child("providerOverride"), "shared LPX draft has no independent Grove scaling group; configure providerOverride on the target component"))
				}
				if k8sptr.Deref(component.MinAvailable, 1) != 1 {
					allErrs = append(allErrs, field.Forbidden(componentPath.Child("minAvailable"), "draft minAvailable must be omitted or 1; the shared target owns minimum availability"))
				}
			} else if replicas != 1 {
				// Draft replicas count models; the target stands for the one shared engine.
				allErrs = append(allErrs, field.Invalid(componentPath.Child("replicas"), replicas, "shared target replicas must be one"))
			}
		}

		// Externally managed components validate their generated names in their own controller.
		if opts.grovePathway && !component.ManagedByExternalController() {
			combinedLength := len(opts.pcsName) + dynamo.ComponentNameBudget(component)
			if combinedLength > consts.MaxCombinedGroveResourceNameLength {
				allErrs = append(allErrs, field.Invalid(
					componentPath.Child("name"),
					component.ComponentName,
					fmt.Sprintf(
						"combined Grove resource name length %d exceeds the %d-character limit; shorten the deployment or component name",
						combinedLength,
						consts.MaxCombinedGroveResourceNameLength,
					),
				))
			}
		}

		// Ordinary components cannot select the scheduler reserved for LPX-managed Pods.
		if !component.ManagedByExternalController() && component.PodTemplate != nil &&
			component.PodTemplate.Spec.SchedulerName == nvidiacomv1alpha1.LPXSchedulerName {
			allErrs = append(allErrs, field.Forbidden(
				componentPath.Child("podTemplate", "spec", "schedulerName"),
				"LPX schedulerName is controller-owned; declare an LPX component instead",
			))
		}

		gms := gpuMemoryServiceFor(component)
		if gms != nil && effectiveGMSMode(gms.Mode) == nvidiacomv1beta1.GMSModeInterPod {
			modePath := componentPath.Child("experimental", "gpuMemoryService", "mode")
			if !opts.grovePathway {
				allErrs = append(allErrs, field.Forbidden(modePath, opts.grovePathwayRequirement))
			}
			if spec.BackendFramework != string(dynamo.BackendFrameworkVLLM) {
				detected := spec.BackendFramework
				if detected == "" {
					detected = unsetValue
				}
				allErrs = append(allErrs, field.Invalid(
					modePath,
					gms.Mode,
					fmt.Sprintf("the inter-pod GMS layout is currently supported only for vLLM (detected backend: %s)", detected),
				))
			}
		}

		// Phase-1 power accounting reads scalar GPU resources and cannot account for DRA devices.
		allErrs = append(allErrs, v.validateDGDComponentPowerAnnotation(component, componentPath)...)

		// Runtime power is compatible only with its own annotation writer and serving pathways.
		if component.Experimental != nil && component.Experimental.Power != nil {
			powerPath := componentPath.Child("experimental", "power")
			if !dynamo.IsWorkerComponent(string(component.ComponentType)) {
				allErrs = append(allErrs, field.Forbidden(powerPath, "runtime power limits require a worker, prefill, or decode component; LPX is outside this scope"))
			}
			if plannerCount > 0 {
				allErrs = append(allErrs, field.Forbidden(powerPath, "runtime power limits are unsupported with Planner, which reads power limits at startup"))
			}
			if opts.workloadProvider == consts.WorkloadProviderDisaggregatedSet ||
				(opts.workloadProvider == consts.WorkloadProviderComponent && component.IsMultinode()) {
				allErrs = append(allErrs, field.Forbidden(powerPath, "runtime power limits are outside the validated scope for the selected workload provider and component topology"))
			}
			if _, exists := dgdPowerLimit(component); exists {
				source := componentPath.Child("podTemplate", "metadata", "annotations").Key(consts.KubeAnnotationGPUPowerLimit)
				allErrs = append(allErrs, field.Forbidden(powerPath, "conflicts with "+source.String()))
			}
			if _, exists := spec.Annotations[consts.KubeAnnotationGPUPowerLimit]; exists {
				source := fldPath.Child("annotations").Key(consts.KubeAnnotationGPUPowerLimit)
				allErrs = append(allErrs, field.Forbidden(powerPath, "conflicts with "+source.String()))
			}
			if service := opts.alphaServices[component.ComponentName]; service != nil {
				if _, exists := service.Annotations[consts.KubeAnnotationGPUPowerLimit]; exists {
					source := fldPath.Child("services").Key(component.ComponentName).Child("annotations").Key(consts.KubeAnnotationGPUPowerLimit)
					allErrs = append(allErrs, field.Forbidden(powerPath, "conflicts with preserved v1alpha1 "+source.String()))
				}
			}
		}

		componentFramework := opts.componentFrameworks[component.ComponentName]
		allErrs = append(allErrs, validateElasticEPRequiresCommand(componentFramework, component, componentPath)...)
		allErrs = append(allErrs, dynamo.ValidateSnapshotFailover(component, componentPath, componentFramework)...)

		// Allow existing LPX components to survive disablement without accepting new or changed specs.
		allErrs = append(allErrs, lpxComponentGateErrors(
			v.ctx, component, opts.oldComponents[component.ComponentName], componentPath, v.runtimeVersionSource,
		)...)

		// Shared semantics stay on converted values; only diagnostics use the source collection.
		sourcePath := componentPath
		if v.runtimeVersionSource == runtimeVersionSourceV1Alpha1 {
			sourcePath = fldPath.Child("services").Key(component.ComponentName)
		}
		allErrs = append(allErrs, v.validateDynamoComponentDeploymentSharedSpec(
			component,
			componentPath,
			dynamoComponentDeploymentSharedSpecValidationOptions{
				sourcePath:                        sourcePath,
				grovePathway:                      opts.grovePathway,
				validateInferencePoolAvailability: validateInferencePoolAvailability,
				providerOverridesSupported:        true,
				workloadProvider:                  opts.workloadProvider,
				backendFramework:                  componentFramework,
				oldComponent:                      opts.oldComponents[component.ComponentName],
				groveUpdateStrategy:               opts.groveUpdateStrategy,
				groveStrategyChanged:              opts.oldGroveUpdateStrategy != opts.groveUpdateStrategy,
			},
		)...)
	}
	allErrs = append(allErrs, validateRolePodTemplatesPlannerRuntime(spec, fldPath, v.runtimeVersionSource)...)

	// Validate conductor requirements on the converted graph.
	for index := range spec.Components {
		component := &spec.Components[index]
		if !component.IsLPX() {
			continue
		}
		for roleIndex, role := range component.Roles {
			if role.Name != nvidiacomv1beta1.ComponentRoleLPXConductor {
				continue
			}
			if role.PodTemplate == nil {
				allErrs = append(allErrs, field.Required(componentsPath.Index(index).Child("roles").Index(roleIndex).Child("podTemplate"), "LPX conductor requires an explicit podTemplate"))
			}
		}
	}

	// The source-alpha recursion owns its differently named root envs field.
	if v.runtimeVersionSource != runtimeVersionSourceV1Alpha1 {
		allErrs = append(allErrs, v.validateEnvVars(spec.Env, opts.oldEnv, fldPath.Child("env"), opts.orderedEnvironment)...)
	}

	// Report every backend framework resolution failure rendering would hit, so no admitted graph fails later.
	backendFrameworkPath := fldPath.Child("backendFramework")
	if opts.backendFrameworkErr != nil {
		allErrs = append(allErrs, field.Invalid(backendFrameworkPath, spec.BackendFramework, opts.backendFrameworkErr.Error()))
	} else if spec.BackendFramework != "" {
		// Graph resolution returns an explicit value without detection, so check each component against it.
		for i := range spec.Components {
			component := &spec.Components[i]
			if _, err := dynamo.DetermineBackendFrameworkForComponent(component, spec.BackendFramework); err != nil {
				allErrs = append(allErrs, field.Invalid(
					backendFrameworkPath,
					spec.BackendFramework,
					fmt.Sprintf("component %q: %v", component.ComponentName, err),
				))
			}
		}
	}

	if spec.Restart != nil {
		allErrs = append(allErrs, v.validateRestart(spec.Restart, fldPath.Child("restart"), components)...)
	}

	constraintPath := fldPath.Child("topologyConstraint")
	if hasLPXComponent && spec.TopologyConstraint != nil {
		allErrs = append(allErrs, field.Forbidden(constraintPath, "LPX does not support Grove topologyConstraint"))
	}
	hasComponentConstraint := false
	for i := range spec.Components {
		if spec.Components[i].TopologyConstraint != nil {
			hasComponentConstraint = true
			break
		}
	}
	hasAnyConstraint := spec.TopologyConstraint != nil || hasComponentConstraint
	if hasAnyConstraint {
		allErrs = append(allErrs, groveTopologyOverrideCompositionErrors(
			spec,
			opts.workloadProvider,
			fldPath,
		)...)
		topologyErrs := field.ErrorList{}
		if spec.TopologyConstraint == nil {
			topologyErrs = append(topologyErrs, field.Required(
				constraintPath,
				"is required when any component topology constraint is set",
			))
		} else {
			if spec.TopologyConstraint.PackDomain == "" && !hasComponentConstraint {
				topologyErrs = append(topologyErrs, field.Required(
					constraintPath.Child("packDomain"),
					"is required when no component topologyConstraint is set",
				))
			}

			var topologyInfo *clusterTopologyInfo
			if spec.TopologyConstraint.ClusterTopologyName != "" &&
				opts.generation <= 1 && opts.grovePathway {
				var err error
				topologyInfo, err = readGroveClusterTopology(v.ctx, v.mgr, spec.TopologyConstraint.ClusterTopologyName)
				if err != nil {
					detail := fmt.Sprintf("failed to read ClusterTopologyBinding: %v", err)
					if k8serrors.IsNotFound(err) {
						detail = "references a ClusterTopologyBinding resource that was not found"
					}
					topologyErrs = append(topologyErrs, field.Invalid(
						constraintPath.Child("clusterTopologyName"),
						spec.TopologyConstraint.ClusterTopologyName,
						detail,
					))
				}
			}

			topologyErrs = append(topologyErrs, v.validateSpecTopologyConstraint(
				spec.TopologyConstraint,
				constraintPath,
				topologyInfo,
			)...)
			for i := range spec.Components {
				componentConstraint := spec.Components[i].TopologyConstraint
				if componentConstraint == nil {
					continue
				}
				topologyErrs = append(topologyErrs, v.validateTopologyConstraint(
					componentConstraint,
					componentsPath.Index(i).Child("topologyConstraint"),
					spec.TopologyConstraint,
					topologyInfo,
				)...)
			}
		}
		allErrs = append(allErrs, topologyErrs...)
	}

	if spec.Experimental != nil {
		allErrs = append(allErrs, v.validateDynamoGraphDeploymentExperimentalSpec(
			spec.Experimental,
			fldPath.Child("experimental"),
			opts.generation,
			opts.grovePathway,
			opts.grovePathwayRequirement,
		)...)
		// A deployment-wide KV policy cannot be applied consistently once LPX owns a serving component.
		if hasLPXComponent && spec.Experimental.KvTransferPolicy != nil {
			allErrs = append(allErrs, field.Forbidden(
				fldPath.Child("experimental", "kvTransferPolicy"),
				"is not supported when an LPX component is selected",
			))
		}
	}

	return allErrs
}

// groveTopologyOverrideCompositionErrors returns conflicts between the typed
// and provider-native topology APIs. spec and fldPath must not be nil.
func groveTopologyOverrideCompositionErrors(
	spec *nvidiacomv1beta1.DynamoGraphDeploymentSpec,
	provider string,
	fldPath *field.Path,
) field.ErrorList {
	if provider != consts.WorkloadProviderGrove {
		return nil
	}
	detail := "cannot be combined with spec.topologyConstraint or components[].topologyConstraint; use either the typed topology API or provider-native Grove topology overrides"
	allErrs := field.ErrorList{}
	if providerOverrideWritesGroveTopology(spec.ProviderOverride, provider, provideroverride.ScopeRoot, nil) {
		allErrs = append(allErrs, field.Forbidden(fldPath.Child("providerOverride", "value"), detail))
	}
	componentsPath := fldPath.Child("components")
	for i := range spec.Components {
		component := &spec.Components[i]
		componentPath := componentsPath.Index(i)
		if providerOverrideWritesGroveTopology(component.ProviderOverride, provider, provideroverride.ScopeComponent, component) {
			allErrs = append(allErrs, field.Forbidden(componentPath.Child("providerOverride", "value"), detail))
		}
		for roleIndex := range component.Roles {
			role := &component.Roles[roleIndex]
			scope, ok := provideroverride.ScopeForComponentRole(role.Name)
			if ok && providerOverrideWritesGroveTopology(role.ProviderOverride, provider, scope, component) {
				allErrs = append(allErrs, field.Forbidden(componentPath.Child("roles").Index(roleIndex).Child("providerOverride", "value"), detail))
			}
		}
	}
	return allErrs
}

// providerOverrideWritesGroveTopology reports whether an optional override
// writes topology. component may be nil only for ScopeRoot.
func providerOverrideWritesGroveTopology(
	override *nvidiacomv1beta1.ProviderOverride,
	provider string,
	scope provideroverride.Scope,
	component *nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec,
) bool {
	if override == nil {
		return false
	}
	target := override.Target
	if target == "" {
		resolved, err := provideroverride.ExpectedTarget(provider, override.APIVersion, scope, component)
		if err != nil {
			return false
		}
		target = resolved
	}
	return provideroverride.WritesGroveTopology(target, override.Value.Raw)
}

// validateRestart validates restart. restart and fldPath must not be nil.
func (v *dynamoGraphDeploymentValidation) validateRestart(
	restart *nvidiacomv1beta1.Restart,
	fldPath *field.Path,
	components map[string]*nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec,
) field.ErrorList {
	if restart.Strategy == nil {
		return nil
	}
	return v.validateRestartStrategy(restart.Strategy, fldPath.Child("strategy"), components)
}

// validateRestartStrategy validates strategy. strategy and fldPath must not be nil.
func (v *dynamoGraphDeploymentValidation) validateRestartStrategy(
	strategy *nvidiacomv1beta1.RestartStrategy,
	fldPath *field.Path,
	components map[string]*nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec,
) field.ErrorList {
	if len(strategy.Order) == 0 {
		return nil
	}

	orderPath := fldPath.Child("order")
	if strategy.Type == nvidiacomv1beta1.RestartStrategyTypeParallel {
		return field.ErrorList{field.Forbidden(orderPath, "cannot be specified when strategy is parallel")}
	}

	allErrs := field.ErrorList{}
	uniqueOrder := getUnique(strategy.Order)
	if len(uniqueOrder) != len(strategy.Order) {
		allErrs = append(allErrs, field.Invalid(orderPath, strategy.Order, "must be unique"))
	}
	if len(uniqueOrder) != len(components) {
		allErrs = append(allErrs, field.Invalid(
			orderPath,
			strategy.Order,
			"must have the same number of unique components as the deployment",
		))
	}
	for i, componentName := range strategy.Order {
		if _, exists := components[componentName]; !exists {
			allErrs = append(allErrs, field.NotSupported(orderPath.Index(i), componentName, sortedComponentNames(components)))
		}
	}
	return allErrs
}

// validateSpecTopologyConstraint validates constraint. constraint and fldPath must not be nil.
// topologyInfo may be nil when live topology validation is not applicable.
func (v *dynamoGraphDeploymentValidation) validateSpecTopologyConstraint(
	constraint *nvidiacomv1beta1.SpecTopologyConstraint,
	fldPath *field.Path,
	topologyInfo *clusterTopologyInfo,
) field.ErrorList {
	if topologyInfo == nil || constraint.PackDomain == "" {
		return nil
	}
	if _, exists := topologyInfo.domainIndex[string(constraint.PackDomain)]; exists {
		return nil
	}
	return field.ErrorList{field.Invalid(
		fldPath.Child("packDomain"),
		constraint.PackDomain,
		fmt.Sprintf("does not exist in ClusterTopologyBinding %q; available domains: %v", topologyInfo.name, topologyInfo.domains),
	)}
}

// validateDynamoGraphDeploymentExperimentalSpec validates experimental. experimental and fldPath must not be nil.
func (v *dynamoGraphDeploymentValidation) validateDynamoGraphDeploymentExperimentalSpec(
	experimental *nvidiacomv1beta1.DynamoGraphDeploymentExperimentalSpec,
	fldPath *field.Path,
	generation int64,
	grovePathway bool,
	grovePathwayRequirement string,
) field.ErrorList {
	if experimental.KvTransferPolicy != nil {
		return v.validateKvTransferPolicy(
			experimental.KvTransferPolicy,
			fldPath.Child("kvTransferPolicy"),
			generation,
			grovePathway,
			grovePathwayRequirement,
		)
	}
	return nil
}

// validateKvTransferPolicy validates policy. policy and fldPath must not be nil.
func (v *dynamoGraphDeploymentValidation) validateKvTransferPolicy(
	policy *nvidiacomv1beta1.KvTransferPolicy,
	fldPath *field.Path,
	generation int64,
	grovePathway bool,
	grovePathwayRequirement string,
) field.ErrorList {
	if policy.ClusterTopologyName == "" {
		return nil
	}

	allErrs := field.ErrorList{}
	namePath := fldPath.Child("clusterTopologyName")
	if nameErrs := k8svalidation.IsDNS1123Subdomain(policy.ClusterTopologyName); len(nameErrs) > 0 {
		allErrs = append(allErrs, field.Invalid(
			namePath,
			policy.ClusterTopologyName,
			strings.Join(nameErrs, "; "),
		))
	}
	if !grovePathway {
		allErrs = append(allErrs, field.Forbidden(namePath, grovePathwayRequirement))
	}
	if len(allErrs) != 0 || generation > 1 {
		return allErrs
	}

	topologyInfo, err := readGroveClusterTopology(v.ctx, v.mgr, policy.ClusterTopologyName)
	if err != nil {
		detail := fmt.Sprintf("failed to read ClusterTopologyBinding: %v", err)
		if k8serrors.IsNotFound(err) {
			detail = "references a ClusterTopologyBinding resource that was not found"
		}
		return append(allErrs, field.Invalid(namePath, policy.ClusterTopologyName, detail))
	}
	if _, exists := topologyInfo.domainIndex[string(policy.Domain)]; !exists {
		allErrs = append(allErrs, field.Invalid(
			fldPath.Child("domain"),
			policy.Domain,
			fmt.Sprintf("does not exist in ClusterTopologyBinding %q; available domains: %v", topologyInfo.name, topologyInfo.domains),
		))
	}
	return allErrs
}

// validateDynamoGraphDeploymentUpdate validates an update. newDGD and oldDGD must not be nil.
func (v *dynamoGraphDeploymentValidation) validateDynamoGraphDeploymentUpdate(
	newDGD *nvidiacomv1beta1.DynamoGraphDeployment,
	oldDGD *nvidiacomv1beta1.DynamoGraphDeployment,
) field.ErrorList {
	allErrs := field.ErrorList{}
	allErrs = append(allErrs, v.validateObjectMetaUpdate(
		&newDGD.ObjectMeta,
		&oldDGD.ObjectMeta,
		field.NewPath("metadata"),
	)...)
	allErrs = append(allErrs, v.validateDynamoGraphDeploymentSpecUpdate(
		newDGD,
		&oldDGD.Spec,
		field.NewPath("spec"),
		strings.ToLower(newDGD.Annotations[consts.KubeAnnotationEnableBackendFrameworkChange]) == consts.KubeLabelValueTrue,
		oldDGD.Annotations[consts.AnnotationCurrentWorkerHash] != "" && oldDGD.Annotations[consts.AnnotationCurrentWorkerHashV2] == "",
	)...)
	if oldDGD.Status.RollingUpdate != nil {
		phase := oldDGD.Status.RollingUpdate.Phase
		if phase == nvidiacomv1beta1.RollingUpdatePhasePending || phase == nvidiacomv1beta1.RollingUpdatePhaseInProgress {
			oldID := k8sptr.Deref(oldDGD.Spec.Restart, nvidiacomv1beta1.Restart{}).ID
			newID := k8sptr.Deref(newDGD.Spec.Restart, nvidiacomv1beta1.Restart{}).ID
			if oldID != newID {
				allErrs = append(allErrs, field.Invalid(
					field.NewPath("spec", "restart", "id"),
					newID,
					fmt.Sprintf("cannot be changed while a rolling update is %s", phase),
				))
			}
		}
	}
	return allErrs
}

// validateObjectMetaUpdate validates a DGD metadata update.
// newObjectMeta, oldObjectMeta, and fldPath must not be nil.
func (v *dynamoGraphDeploymentValidation) validateObjectMetaUpdate(
	newObjectMeta *metav1.ObjectMeta,
	oldObjectMeta *metav1.ObjectMeta,
	fldPath *field.Path,
) field.ErrorList {
	allErrs := field.ErrorList{}
	annotationsPath := fldPath.Child("annotations")
	newProvider, newProviderExists := newObjectMeta.Annotations[consts.KubeAnnotationWorkloadProvider]
	oldProvider, oldProviderExists := oldObjectMeta.Annotations[consts.KubeAnnotationWorkloadProvider]

	allErrs = append(allErrs, v.sharedValidation.validateObjectMetaUpdate(newObjectMeta, oldObjectMeta, fldPath)...)

	// Reserve the initial legacy-provider materialization for the configured operator identity.
	if !oldProviderExists && newProviderExists && v.operatorPrincipal != "" &&
		(v.userInfo == nil || v.userInfo.Username != v.operatorPrincipal) {
		allErrs = append(allErrs, field.Forbidden(
			annotationsPath.Key(consts.KubeAnnotationWorkloadProvider),
			"may only be materialized by the Dynamo operator",
		))
	}

	// Ordinary updates validate provider values in the new-state traversal.
	// Terminating updates skip it, so newly materialized values still need checking here.
	if !newObjectMeta.DeletionTimestamp.IsZero() && !oldProviderExists && newProviderExists &&
		!isSupportedWorkloadProvider(newProvider) {
		allErrs = append(allErrs, field.NotSupported(
			annotationsPath.Key(consts.KubeAnnotationWorkloadProvider),
			newProvider,
			supportedWorkloadProviders(),
		))
	}

	// Once materialized, the workload provider cannot be replaced or removed.
	if oldProviderExists && (!newProviderExists || newProvider != oldProvider) {
		var invalidValue any
		if newProviderExists {
			invalidValue = newProvider
		}
		allErrs = append(allErrs, field.Invalid(
			annotationsPath.Key(consts.KubeAnnotationWorkloadProvider),
			invalidValue,
			apivalidation.FieldImmutableErrorMsg,
		))
	}

	return allErrs
}

// validateDynamoGraphDeploymentSpecUpdate validates a spec update. newDGD, oldSpec, and fldPath must not be nil.
// backendFrameworkChangeEnabled reports whether the graph opted in to changing spec.backendFramework.
// workerHashMigrationPending reports whether the stored graph carries only the v1 worker hash.
func (v *dynamoGraphDeploymentValidation) validateDynamoGraphDeploymentSpecUpdate(
	newDGD *nvidiacomv1beta1.DynamoGraphDeployment,
	oldSpec *nvidiacomv1beta1.DynamoGraphDeploymentSpec,
	fldPath *field.Path,
	backendFrameworkChangeEnabled bool,
	workerHashMigrationPending bool,
) field.ErrorList {
	allErrs := field.ErrorList{}
	newSpec := &newDGD.Spec
	groveOverrides := newDGD.Annotations[consts.KubeAnnotationWorkloadProvider] == consts.WorkloadProviderGrove

	// Keep an existing root provider identity stable across updates.
	if newSpec.ProviderOverride != nil && oldSpec.ProviderOverride != nil {
		allErrs = append(allErrs, validateProviderOverrideUpdate(
			newSpec.ProviderOverride,
			oldSpec.ProviderOverride,
			fldPath.Child("providerOverride"),
		)...)
	}

	if groveOverrides && !newDGD.HasLPXComponent() {
		allErrs = append(allErrs, validateGroveTopologyOverrideUpdate(
			newSpec.ProviderOverride, oldSpec.ProviderOverride, provideroverride.ScopeRoot,
			nil, nil, fldPath.Child("providerOverride"),
		)...)
	}

	newComponents := componentsByName(newSpec.Components)
	oldComponents := componentsByName(oldSpec.Components)

	added := difference(componentNameSet(newComponents), componentNameSet(oldComponents))
	removed := difference(componentNameSet(oldComponents), componentNameSet(newComponents))
	sort.Strings(added)
	sort.Strings(removed)
	if len(added) != 0 || len(removed) != 0 {
		detail := "component topology is immutable and cannot be modified after creation"
		switch {
		case len(added) != 0 && len(removed) != 0:
			detail = fmt.Sprintf("%s: components added: %v, components removed: %v", detail, added, removed)
		case len(added) != 0:
			detail = fmt.Sprintf("%s: components added: %v", detail, added)
		default:
			detail = fmt.Sprintf("%s: components removed: %v", detail, removed)
		}
		allErrs = append(allErrs, field.Forbidden(fldPath.Child("components"), detail))
	}

	canModifyReplicas := v.userInfo != nil && internalwebhook.CanModifyDGDReplicas(v.operatorPrincipal, *v.userInfo)
	componentsPath := fldPath.Child("components")
	for i := range newSpec.Components {
		newComponent := &newSpec.Components[i]
		oldComponent, exists := oldComponents[newComponent.ComponentName]
		if !exists {
			continue
		}

		// Preserve submitted field paths without reimplementing shared rules in Alpha.
		sourcePath := componentsPath.Index(i)
		if v.runtimeVersionSource == runtimeVersionSourceV1Alpha1 {
			sourcePath = fldPath.Child("services").Key(newComponent.ComponentName)
		}

		// Compare existing components after the complete new-state traversal.
		allErrs = append(allErrs, v.validateDynamoComponentDeploymentSharedSpecUpdate(
			newComponent,
			oldComponent,
			componentsPath.Index(i),
			sourcePath,
			canModifyReplicas,
			nvidiacomv1beta1.DynamoGraphDeploymentGVK.GroupKind(),
		)...)
		if groveOverrides && !newComponent.IsLPX() {
			allErrs = append(allErrs, validateGroveComponentTopologyOverrideUpdates(newComponent, oldComponent, sourcePath)...)
		}
		allErrs = append(allErrs, v.validateDynamoGraphDeploymentSharedSpecUpdate(
			newComponent,
			oldComponent,
			componentsPath.Index(i),
		)...)
	}

	// A backend framework change is opt-in and stays rejected while a component depends on the framework.
	if newSpec.BackendFramework != oldSpec.BackendFramework {
		backendFrameworkPath := fldPath.Child("backendFramework")
		if !backendFrameworkChangeEnabled {
			v.warn("Changing spec.backendFramework may cause unexpected behavior")
			allErrs = append(allErrs, field.Invalid(
				backendFrameworkPath,
				newSpec.BackendFramework,
				"is immutable and cannot be changed after creation",
			))
		} else {
			// Migration records the submitted spec as the running generation, so a change before it reuses the old worker DCD.
			if workerHashMigrationPending {
				allErrs = append(allErrs, field.Forbidden(
					backendFrameworkPath,
					fmt.Sprintf("cannot be changed until the operator sets annotation %s; retry after its next reconcile", consts.AnnotationCurrentWorkerHashV2),
				))
			}
			for i := range newSpec.Components {
				newComponent := &newSpec.Components[i]
				for _, blocker := range backendFrameworkChangeBlockers(newComponent, oldComponents[newComponent.ComponentName]) {
					allErrs = append(allErrs, field.Forbidden(
						backendFrameworkPath,
						fmt.Sprintf("cannot be changed while component %q %s before or after the update", newComponent.ComponentName, blocker),
					))
				}
			}
		}
	}

	topologyPath := fldPath.Child("topologyConstraint")
	if newSpec.TopologyConstraint != nil {
		allErrs = append(allErrs, v.validateSpecTopologyConstraintUpdate(
			newSpec.TopologyConstraint,
			oldSpec.TopologyConstraint,
			topologyPath,
		)...)
	} else if oldSpec.TopologyConstraint != nil {
		allErrs = append(allErrs, field.Invalid(
			topologyPath,
			newSpec.TopologyConstraint,
			"is immutable and cannot be added, removed, or changed after creation; delete and recreate the DynamoGraphDeployment to change topology constraints",
		))
	}

	if newSpec.Experimental != nil || oldSpec.Experimental != nil {
		allErrs = append(allErrs, v.validateDynamoGraphDeploymentExperimentalSpecUpdate(
			newSpec.Experimental,
			oldSpec.Experimental,
			fldPath.Child("experimental"),
		)...)
	}

	return allErrs
}

// validateGroveComponentTopologyOverrideUpdates checks each existing Grove topology owner.
func validateGroveComponentTopologyOverrideUpdates(
	newComponent, oldComponent *nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec,
	fldPath *field.Path,
) field.ErrorList {
	allErrs := validateGroveTopologyOverrideUpdate(
		newComponent.ProviderOverride, oldComponent.ProviderOverride, provideroverride.ScopeComponent,
		newComponent, oldComponent, fldPath.Child("providerOverride"),
	)

	rolesPath := fldPath.Child("roles")
	for _, name := range []string{nvidiacomv1beta1.ComponentRoleLeader, nvidiacomv1beta1.ComponentRoleWorker} {
		scope, _ := provideroverride.ScopeForComponentRole(name)
		matchRole := func(role nvidiacomv1beta1.ComponentRoleSpec) bool { return role.Name == name }
		oldIndex := slices.IndexFunc(oldComponent.Roles, matchRole)
		newIndex := slices.IndexFunc(newComponent.Roles, matchRole)
		var oldOverride, newOverride *nvidiacomv1beta1.ProviderOverride
		if oldIndex >= 0 {
			oldOverride = oldComponent.Roles[oldIndex].ProviderOverride
		}
		overridePath := rolesPath
		if newIndex >= 0 {
			newOverride = newComponent.Roles[newIndex].ProviderOverride
			overridePath = rolesPath.Index(newIndex).Child("providerOverride")
		}
		allErrs = append(allErrs, validateGroveTopologyOverrideUpdate(
			newOverride, oldOverride, scope, newComponent, oldComponent, overridePath,
		)...)
	}
	return allErrs
}

func validateGroveTopologyOverrideUpdate(
	newOverride, oldOverride *nvidiacomv1beta1.ProviderOverride,
	scope provideroverride.Scope,
	newComponent, oldComponent *nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec,
	fldPath *field.Path,
) field.ErrorList {
	effective := func(override *nvidiacomv1beta1.ProviderOverride, component *nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec) (provideroverride.GroveTopology, error) {
		if override == nil {
			return provideroverride.GroveTopology{}, nil
		}
		target, err := provideroverride.ExpectedTarget(consts.WorkloadProviderGrove, override.APIVersion, scope, component)
		if err != nil {
			return provideroverride.GroveTopology{}, err
		}
		if override.Target != "" && override.Target != target {
			return provideroverride.GroveTopology{}, fmt.Errorf("unexpected Grove override target %q", override.Target)
		}
		return provideroverride.EffectiveGroveTopology(target, override.Value.Raw)
	}
	oldTopology, oldErr := effective(oldOverride, oldComponent)
	newTopology, newErr := effective(newOverride, newComponent)
	// New-state validation reports malformed values. An unreadable legacy value may be repaired.
	if oldErr == nil && newErr == nil && oldTopology != newTopology {
		return field.ErrorList{field.Forbidden(fldPath,
			"native Grove topology constraints cannot be added, removed, or changed after creation. Delete and recreate the DynamoGraphDeployment to change them")}
	}
	return nil
}

// validateDynamoGraphDeploymentSharedSpecUpdate validates DGD-specific component fields on update.
// newComponent, oldComponent, and fldPath must not be nil.
func (v *dynamoGraphDeploymentValidation) validateDynamoGraphDeploymentSharedSpecUpdate(
	newComponent *nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec,
	oldComponent *nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec,
	fldPath *field.Path,
) field.ErrorList {
	allErrs := field.ErrorList{}
	newPowerLimit, newHasPowerLimit := dgdPowerLimit(newComponent)
	oldPowerLimit, oldHasPowerLimit := dgdPowerLimit(oldComponent)

	// Reject transitions into, out of, or within the power-annotation contract.
	if newHasPowerLimit != oldHasPowerLimit ||
		(newHasPowerLimit && newPowerLimit != oldPowerLimit) {
		var invalidValue any
		if newHasPowerLimit {
			invalidValue = newPowerLimit
		}
		allErrs = append(allErrs, field.Invalid(
			fldPath.Child("podTemplate", "metadata", "annotations").Key(consts.KubeAnnotationGPUPowerLimit),
			invalidValue,
			apivalidation.FieldImmutableErrorMsg,
		))
	}

	if oldHasPowerLimit {
		// Keep the Planner's cached main-container GPU input stable.
		newNumberOfGPUs := effectiveNumberOfGPUsV1Beta1(newComponent, fldPath)
		oldNumberOfGPUs := effectiveNumberOfGPUsV1Beta1(oldComponent, fldPath)
		if !newNumberOfGPUs.equal(oldNumberOfGPUs) {
			allErrs = append(allErrs, field.Invalid(
				newNumberOfGPUs.path,
				newNumberOfGPUs.invalidValue(),
				apivalidation.FieldImmutableErrorMsg,
			))
			return allErrs
		}

		// Keep auxiliary-container GPU allocations used by the cached per-replica cost stable.
		newPodGPUs, newErr := effectivePodGPUCountV1Beta1(v.ctx, newComponent, fldPath)
		oldPodGPUs, oldErr := effectivePodGPUCountV1Beta1(v.ctx, oldComponent, fldPath)
		if newErr == nil && oldErr == nil && !newPodGPUs.equal(oldPodGPUs) {
			allErrs = append(allErrs, field.Invalid(
				newPodGPUs.path,
				newPodGPUs.invalidValue(),
				apivalidation.FieldImmutableErrorMsg,
			))
		}
	}
	return allErrs
}

// validateSpecTopologyConstraintUpdate validates a topology constraint update.
// newConstraint and fldPath must not be nil; oldConstraint may be nil for an addition.
func (v *dynamoGraphDeploymentValidation) validateSpecTopologyConstraintUpdate(
	newConstraint *nvidiacomv1beta1.SpecTopologyConstraint,
	oldConstraint *nvidiacomv1beta1.SpecTopologyConstraint,
	fldPath *field.Path,
) field.ErrorList {
	if oldConstraint != nil &&
		newConstraint.ClusterTopologyName == oldConstraint.ClusterTopologyName &&
		newConstraint.PackDomain == oldConstraint.PackDomain {
		return nil
	}
	return field.ErrorList{field.Invalid(
		fldPath,
		newConstraint,
		"is immutable and cannot be added, removed, or changed after creation; delete and recreate the DynamoGraphDeployment to change topology constraints",
	)}
}

// validateDynamoGraphDeploymentExperimentalSpecUpdate validates an experimental
// spec update. fldPath must not be nil; either experimental value may be nil.
func (v *dynamoGraphDeploymentValidation) validateDynamoGraphDeploymentExperimentalSpecUpdate(
	newExperimental *nvidiacomv1beta1.DynamoGraphDeploymentExperimentalSpec,
	oldExperimental *nvidiacomv1beta1.DynamoGraphDeploymentExperimentalSpec,
	fldPath *field.Path,
) field.ErrorList {
	newPolicy := kvTransferPolicyFor(newExperimental)
	oldPolicy := kvTransferPolicyFor(oldExperimental)
	if newPolicy != nil {
		return v.validateKvTransferPolicyUpdate(newPolicy, oldPolicy, fldPath.Child("kvTransferPolicy"))
	}
	if oldPolicy == nil {
		return nil
	}
	return field.ErrorList{field.Invalid(
		fldPath.Child("kvTransferPolicy"),
		newPolicy,
		"is immutable and cannot be added, removed, or changed after creation; delete and recreate the DynamoGraphDeployment to change the KV transfer policy",
	)}
}

// validateKvTransferPolicyUpdate validates a policy update.
// newPolicy and fldPath must not be nil; oldPolicy may be nil for an addition.
func (v *dynamoGraphDeploymentValidation) validateKvTransferPolicyUpdate(
	newPolicy *nvidiacomv1beta1.KvTransferPolicy,
	oldPolicy *nvidiacomv1beta1.KvTransferPolicy,
	fldPath *field.Path,
) field.ErrorList {
	if kvTransferPoliciesEqual(newPolicy, oldPolicy) {
		return nil
	}
	return field.ErrorList{field.Invalid(
		fldPath,
		newPolicy,
		"is immutable and cannot be added, removed, or changed after creation; delete and recreate the DynamoGraphDeployment to change the KV transfer policy",
	)}
}

// validateDGDComponentPowerAnnotation validates the power-limit annotation value and
// its incompatibility with DRA-backed GPU allocation on a single component.
// component and componentPath must not be nil.
func (v *dynamoGraphDeploymentValidation) validateDGDComponentPowerAnnotation(
	component *nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec,
	componentPath *field.Path,
) field.ErrorList {
	powerLimitValue, hasPowerLimit := dgdPowerLimit(component)
	if !hasPowerLimit {
		return nil
	}
	var allErrs field.ErrorList
	powerLimitPath := componentPath.Child("podTemplate", "metadata", "annotations").Key(consts.KubeAnnotationGPUPowerLimit)
	if err := validateDGDPowerLimitValue(powerLimitValue, powerLimitPath); err != nil {
		allErrs = append(allErrs, err)
	}
	if draPath := dgdDRAPath(component, componentPath); draPath != nil {
		allErrs = append(allErrs, field.Forbidden(
			draPath,
			fmt.Sprintf(
				"cannot be combined with annotation %q: power-aware planning does not support DRA-backed device allocation",
				consts.KubeAnnotationGPUPowerLimit,
			),
		))
	}
	return allErrs
}

func validateGroveMultinodeRestartAnnotation(
	dgd *nvidiacomv1beta1.DynamoGraphDeployment,
	grovePathway bool,
	grovePathwayRequirement string,
) field.ErrorList {
	value, exists := dgd.Annotations[consts.KubeAnnotationGroveRecreateGroupOnPodRestart]
	if !exists || value == consts.KubeLabelValueFalse {
		return nil
	}
	annotationPath := field.NewPath("metadata", "annotations").Key(consts.KubeAnnotationGroveRecreateGroupOnPodRestart)
	if value != consts.KubeLabelValueTrue {
		return field.ErrorList{field.NotSupported(
			annotationPath,
			value,
			[]string{consts.KubeLabelValueTrue, consts.KubeLabelValueFalse},
		)}
	}
	var allErrs field.ErrorList
	if !grovePathway {
		allErrs = append(allErrs, field.Invalid(annotationPath, value, grovePathwayRequirement))
	}
	hasMultinode := false
	for i := range dgd.Spec.Components {
		comp := &dgd.Spec.Components[i]
		if comp.GetNumberOfNodes() <= 1 {
			continue
		}
		hasMultinode = true
		if reason := dynamo.GroveMultinodeRestartUnsupportedReason(comp); reason != "" {
			allErrs = append(allErrs, field.Invalid(
				field.NewPath("spec", "components").Index(i),
				comp.ComponentName,
				fmt.Sprintf("component %q uses %s, which is not supported with annotation %q",
					comp.ComponentName, reason, consts.KubeAnnotationGroveRecreateGroupOnPodRestart),
			))
		}
	}
	if !hasMultinode {
		allErrs = append(allErrs, field.Invalid(annotationPath, value, "requires at least one multinode component"))
	}
	return allErrs
}
