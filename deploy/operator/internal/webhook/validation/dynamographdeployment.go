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
	"sort"
	"strings"

	configv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/config/v1alpha1"
	nvidiacomv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1alpha1"
	nvidiacomv1beta1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	componentdeployment "github.com/ai-dynamo/dynamo/deploy/operator/internal/controller/component"
	disaggregatedset "github.com/ai-dynamo/dynamo/deploy/operator/internal/controller/disaggregatedset"
	grove "github.com/ai-dynamo/dynamo/deploy/operator/internal/controller/grove"
	commoncontroller "github.com/ai-dynamo/dynamo/deploy/operator/internal/controller_common"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo"
	dynamolpx "github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo/lpx"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/features"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/features/compatibility"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/provideroverride"
	internalwebhook "github.com/ai-dynamo/dynamo/deploy/operator/internal/webhook"
	grovecommon "github.com/ai-dynamo/grove/operator/api/common"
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
	mgr              ctrl.Manager
	discoveryBackend configv1alpha1.DiscoveryBackend
}

// NewDynamoGraphDeploymentValidator creates a validator for v1beta1 DynamoGraphDeployment.
// mgr must be non-nil; discoveryBackend is the operator default used by Service rendering.
func NewDynamoGraphDeploymentValidator(mgr ctrl.Manager, discoveryBackend configv1alpha1.DiscoveryBackend) *DynamoGraphDeploymentValidator {
	return &DynamoGraphDeploymentValidator{mgr: mgr, discoveryBackend: discoveryBackend}
}

// dynamoGraphDeploymentValidation carries DGD-specific request state.
// API values and derived traversal state remain explicit validator arguments.
type dynamoGraphDeploymentValidation struct {
	sharedValidation
	userInfo          *authenticationv1.UserInfo
	operatorPrincipal string
}

type dynamoGraphDeploymentSpecValidationOptions struct {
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
		discoveryBackend:     v.discoveryBackend,
	}

	// Prepare actual component inputs once for storage and compatibility validation.
	newRendering, renderErr := prepareDynamoGraphDeploymentComponents(deployment, features.MustGateFrom(ctx).Enabled(features.Grove))
	var oldRendering dynamoGraphDeploymentComponents
	allErrs := validation.validateDynamoGraphDeployment(deployment, nil, newRendering, oldRendering, renderErr)
	alpha, err := alphaDynamoGraphDeploymentForValidation(deployment)
	if err != nil {
		return nil, fmt.Errorf("cannot validate preserved v1alpha1 DynamoGraphDeployment fields: %w", err)
	}
	allErrs = append(allErrs, validation.validateDynamoGraphDeploymentV1alpha1(alpha, nil, newRendering, oldRendering)...)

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
		discoveryBackend:      v.discoveryBackend,
		ratchetRuntimeVersion: true,
		userInfo:              userInfo,
		operatorPrincipal:     operatorPrincipal,
	}

	// Compare names produced by each version's selected lowering.
	groveEnabled := features.MustGateFrom(ctx).Enabled(features.Grove)
	newRendering, renderErr := prepareDynamoGraphDeploymentComponents(newDGD, groveEnabled)
	var oldRendering dynamoGraphDeploymentComponents
	if newRendering.provider != consts.WorkloadProviderGrove {
		var oldRenderErr error
		oldRendering, oldRenderErr = prepareDynamoGraphDeploymentComponents(oldDGD, groveEnabled)

		// Only a newly introduced lowering failure blocks an update.
		if oldRenderErr != nil {
			renderErr = nil
		}
	}
	allErrs := validation.validateDynamoGraphDeployment(newDGD, oldDGD, newRendering, oldRendering, renderErr)
	newAlpha, err := alphaDynamoGraphDeploymentForValidation(newDGD)
	if err != nil {
		return nil, fmt.Errorf("cannot validate preserved v1alpha1 DynamoGraphDeployment fields: %w", err)
	}

	// An unreadable old Beta view supplies no Ingress identity to grandfather.
	oldAlpha, err := alphaDynamoGraphDeploymentForValidation(oldDGD)
	if err != nil {
		if validation.runtimeVersionSource == runtimeVersionSourceV1Alpha1 {
			return nil, fmt.Errorf("cannot validate old preserved v1alpha1 DynamoGraphDeployment fields: %w", err)
		}
		oldAlpha = nil
	}
	allErrs = append(allErrs, validation.validateDynamoGraphDeploymentV1alpha1(newAlpha, oldAlpha, newRendering, oldRendering)...)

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

// validateDynamoGraphDeployment validates dgd with its prepared component inputs.
// dgd must be non-nil; oldDGD is nil on create. renderErr reports a lowering failure that was absent from the old state.
func (v *dynamoGraphDeploymentValidation) validateDynamoGraphDeployment(
	dgd *nvidiacomv1beta1.DynamoGraphDeployment,
	oldDGD *nvidiacomv1beta1.DynamoGraphDeployment,
	newRendering, oldRendering dynamoGraphDeploymentComponents,
	renderErr error,
) field.ErrorList {
	allErrs := field.ErrorList{}
	allErrs = append(allErrs, v.validateDynamoGraphDeploymentMetadata(dgd, oldDGD, field.NewPath("metadata"))...)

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

		// DCD normalization stops on this prerequisite; spec.backendFramework owns its error.
		renderErr = nil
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
	allErrs = append(allErrs, v.validateDynamoGraphDeploymentComponents(dgd, oldDGD, field.NewPath("spec", "components"), newRendering, oldRendering, renderErr)...)

	// LPX children require the Grove route for materialization.
	if dgd.HasLPXComponent() && !grovePathway {
		allErrs = append(allErrs, field.Forbidden(field.NewPath("spec", "components"), grovePathwayRequirement))
	}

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

		// Conversion preserves the logical identity, including alpha map keys.
		if opts.oldComponents[component.ComponentName] == nil {
			namePath := componentPath.Child("name")
			if v.runtimeVersionSource == runtimeVersionSourceV1Alpha1 {
				namePath = field.NewPath("spec", "services").Key(component.ComponentName)
			}
			if component.ComponentName == "" {
				allErrs = append(allErrs, field.Required(namePath, "component name must not be empty"))
			} else if messages := k8svalidation.IsValidLabelValue(component.ComponentName); len(messages) > 0 {
				allErrs = append(allErrs, field.Invalid(namePath, component.ComponentName, "generated "+consts.KubeLabelDynamoComponent+" label value is invalid: "+strings.Join(messages, "; ")))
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
		&newDGD.Spec,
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

// validateDynamoGraphDeploymentSpecUpdate validates a spec update. newSpec, oldSpec, and fldPath must not be nil.
// backendFrameworkChangeEnabled reports whether the graph opted in to changing spec.backendFramework.
// workerHashMigrationPending reports whether the stored graph carries only the v1 worker hash.
func (v *dynamoGraphDeploymentValidation) validateDynamoGraphDeploymentSpecUpdate(
	newSpec *nvidiacomv1beta1.DynamoGraphDeploymentSpec,
	oldSpec *nvidiacomv1beta1.DynamoGraphDeploymentSpec,
	fldPath *field.Path,
	backendFrameworkChangeEnabled bool,
	workerHashMigrationPending bool,
) field.ErrorList {
	allErrs := field.ErrorList{}

	// Keep an existing root provider identity stable across updates.
	if newSpec.ProviderOverride != nil && oldSpec.ProviderOverride != nil {
		allErrs = append(allErrs, validateProviderOverrideUpdate(
			newSpec.ProviderOverride,
			oldSpec.ProviderOverride,
			fldPath.Child("providerOverride"),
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

// validateDynamoGraphDeploymentMetadata adds graph-specific rules to ObjectMeta validation.
// newDGD and fldPath must be non-nil; oldDGD is nil on create.
func (v *dynamoGraphDeploymentValidation) validateDynamoGraphDeploymentMetadata(newDGD, oldDGD *nvidiacomv1beta1.DynamoGraphDeployment, fldPath *field.Path) field.ErrorList {
	allErrs := v.validateObjectMeta(&newDGD.ObjectMeta, fldPath, hasIntraPodFailover(&newDGD.Spec), newDGD.HasLPXComponent())
	if oldDGD == nil || newDGD.Name != oldDGD.Name {
		if messages := k8svalidation.IsValidLabelValue(newDGD.Name); len(messages) > 0 {
			allErrs = append(allErrs, field.Invalid(fldPath.Child("name"), newDGD.Name, "invalid as the "+consts.KubeLabelDynamoGraphDeploymentName+" label value: "+strings.Join(messages, "; ")+"; choose a shorter graph name"))
		}
	}
	return allErrs
}

// validateDynamoGraphDeploymentComponents checks prepared resources at their source component fields.
// newDGD and fldPath must be non-nil; oldDGD is nil on create. renderErr reports a lowering failure that was absent from the old state.
func (v *dynamoGraphDeploymentValidation) validateDynamoGraphDeploymentComponents(
	newDGD, oldDGD *nvidiacomv1beta1.DynamoGraphDeployment,
	fldPath *field.Path,
	newRendering, oldRendering dynamoGraphDeploymentComponents,
	renderErr error,
) field.ErrorList {
	// Grove compares only identities from a previous Grove lowering.
	if newRendering.provider == consts.WorkloadProviderGrove {
		if oldDGD != nil {
			oldGrove, _ := grovePathwayForDynamoGraphDeployment(features.MustGateFrom(v.ctx).Enabled(features.Grove), oldDGD)
			if !oldGrove {
				oldDGD = nil
			}
		}
		return v.validateDynamoGraphDeploymentComponentsGrove(newDGD, oldDGD, fldPath)
	}

	// Provider-native identities do not depend on prepared DCD children.
	disaggregatedSet := newRendering.provider == consts.WorkloadProviderDisaggregatedSet
	oldDisaggregatedSet := oldRendering.provider == consts.WorkloadProviderDisaggregatedSet
	var allErrs field.ErrorList
	if disaggregatedSet {
		var oldDS *nvidiacomv1beta1.DynamoGraphDeployment
		if oldDisaggregatedSet {
			oldDS = oldDGD
		}
		allErrs = append(allErrs, v.validateDynamoGraphDeploymentComponentsDisaggregatedSet(newDGD, oldDS, fldPath)...)
	}

	// Collection-level failures must refer to fields present in the submitted version.
	if v.runtimeVersionSource == runtimeVersionSourceV1Alpha1 {
		fldPath = field.NewPath("spec", "services")
	}
	if renderErr != nil {
		return append(allErrs, field.Forbidden(fldPath, "cannot render component resources: "+renderErr.Error()))
	}

	// A previously failing lowering supplies no new DCD identities to inspect.
	if newRendering.deployments == nil {
		return allErrs
	}

	// Old DS children remain available for discovery Services, but not Deployment or LWS identities.
	deployments, oldDeployments := newRendering.deployments, oldRendering.deployments
	for i := range newDGD.Spec.Components {
		component := &newDGD.Spec.Components[i]
		if component.ManagedByExternalController() {
			continue
		}
		namePath := fldPath.Index(i).Child("name")
		if v.runtimeVersionSource == runtimeVersionSourceV1Alpha1 {
			namePath = field.NewPath("spec", "services").Key(component.ComponentName)
		}
		dcd := deployments[component.ComponentName]
		oldDCD := oldDeployments[component.ComponentName]
		dsOwnsComponent := disaggregatedSet && disaggregatedset.Owns(component)
		if !dsOwnsComponent && oldDCD != nil && oldDisaggregatedSet && disaggregatedset.Owns(&oldDCD.Spec.DynamoComponentDeploymentSharedSpec) {
			oldDCD = nil
		}

		// Alpha keys also become the generated beta child's spec.name, which excludes dots and underscores.
		if !dsOwnsComponent && (oldDCD == nil || dcd.Spec.ComponentName != oldDCD.Spec.ComponentName) {
			messages := k8svalidation.IsDNS1123Label(strings.ToLower(dcd.Spec.ComponentName))
			messages = append(messages, k8svalidation.IsValidLabelValue(dcd.Spec.ComponentName)...)
			if len(messages) > 0 {
				allErrs = append(allErrs, field.Invalid(namePath, dcd.Spec.ComponentName, "generated DynamoComponentDeployment spec.name is invalid: "+strings.Join(messages, "; ")))
			}
		}
		firstError := len(allErrs)
		if dsOwnsComponent {
			// DS owns these Pods directly; the shared component renderer still owns discovery Services.
			params := componentdeployment.ServiceParams{ServiceName: dcd.Name, ComponentType: string(component.ComponentType), IsK8sDiscovery: commoncontroller.IsK8sDiscoveryEnabled(v.discoveryBackend, dynamo.GetDGDComponentResourceAnnotations(newDGD, component.ComponentName, &dcd.Spec.DynamoComponentDeploymentSharedSpec))}
			service, _ := componentdeployment.RenderService(params)
			if service != nil {
				var oldService *corev1.Service
				if oldDCD != nil {
					oldService, _ = componentdeployment.RenderService(componentdeployment.ServiceParams{ServiceName: oldDCD.Name, ComponentType: string(oldDCD.Spec.ComponentType), IsK8sDiscovery: commoncontroller.IsK8sDiscoveryEnabled(v.discoveryBackend, dynamo.GetDGDComponentResourceAnnotations(oldDGD, component.ComponentName, &oldDCD.Spec.DynamoComponentDeploymentSharedSpec))})
				}
				allErrs = append(allErrs, v.validateService(service, oldService, namePath)...)
			}
		} else {
			allErrs = append(allErrs, v.validateDynamoComponentDeploymentRendered(dcd, oldDCD, namePath)...)
		}
		if dynamo.IsWorkerComponent(string(component.ComponentType)) {
			for _, err := range allErrs[firstError:] {
				err.Detail += "; worker hash is shown as zeros"
			}
		}

	}
	return allErrs
}

// validateDynamoGraphDeploymentComponentsDisaggregatedSet checks native identities independently of DCD preparation.
// newDGD and fldPath must be non-nil; oldDGD is nil when no previous DS lowering existed.
func (v *dynamoGraphDeploymentValidation) validateDynamoGraphDeploymentComponentsDisaggregatedSet(newDGD, oldDGD *nvidiacomv1beta1.DynamoGraphDeployment, fldPath *field.Path) field.ErrorList {
	var oldService *corev1.Service
	if oldDGD != nil {
		oldService = &corev1.Service{Name: disaggregatedset.Name(oldDGD)}
	}
	allErrs := v.validateService(&corev1.Service{Name: disaggregatedset.Name(newDGD)}, oldService, field.NewPath("metadata", "name"))

	// Match only identities from complete provider selections, never partial failed selections.
	selection, diagnostic := disaggregatedset.Select(newDGD)
	if diagnostic != "" {
		return allErrs
	}
	var oldRoleNames map[string]string
	if oldDGD != nil {
		if oldSelection, oldDiagnostic := disaggregatedset.Select(oldDGD); oldDiagnostic == "" {
			oldRoleNames = oldSelection.ComponentToRole
		}
	}
	for i := range newDGD.Spec.Components {
		component := &newDGD.Spec.Components[i]
		name, selected := selection.ComponentToRole[component.ComponentName]
		if !selected {
			continue
		}
		oldName, existed := oldRoleNames[component.ComponentName]
		if existed && name == oldName {
			continue
		}
		if messages := k8svalidation.IsDNS1123Label(name); len(messages) > 0 {
			namePath := fldPath.Index(i).Child("name")
			if v.runtimeVersionSource == runtimeVersionSourceV1Alpha1 {
				namePath = field.NewPath("spec", "services").Key(component.ComponentName)
			}
			allErrs = append(allErrs, field.Invalid(namePath, name, "generated DisaggregatedSet role name is invalid: "+strings.Join(messages, "; ")))
		}
	}
	return allErrs
}

// validateDynamoGraphDeploymentComponentsGrove checks Grove child names, Pod metadata, and optional Services.
// newDGD and fldPath must be non-nil; oldDGD is nil on create.
func (v *dynamoGraphDeploymentValidation) validateDynamoGraphDeploymentComponentsGrove(newDGD, oldDGD *nvidiacomv1beta1.DynamoGraphDeployment, fldPath *field.Path) field.ErrorList {
	var allErrs field.ErrorList
	hasOrdinaryWorkload := false
	pcsName := dynamo.PCSNameForDGD(newDGD, (*nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec).ManagedByExternalController)
	var oldPCSName string
	if oldDGD != nil {
		oldPCSName = dynamo.PCSNameForDGD(oldDGD, (*nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec).ManagedByExternalController)
	}
	for i := range newDGD.Spec.Components {
		component := &newDGD.Spec.Components[i]
		hasOrdinaryWorkload = hasOrdinaryWorkload || !component.ManagedByExternalController()
		namePath := fldPath.Index(i).Child("name")
		if v.runtimeVersionSource == runtimeVersionSourceV1Alpha1 {
			namePath = field.NewPath("spec", "services").Key(component.ComponentName)
		}
		metadata := grove.RenderPodMetadata(newDGD.Name, dynamo.GetDCDResourceName(newDGD, component.ComponentName, ""), metav1.ObjectMeta{})
		var oldMetadata *metav1.ObjectMeta
		var oldComponent *nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec
		if oldDGD != nil {
			oldComponent = oldDGD.GetComponentByName(component.ComponentName)
			if oldComponent != nil {
				oldMeta := grove.RenderPodMetadata(oldDGD.Name, dynamo.GetDCDResourceName(oldDGD, component.ComponentName, ""), metav1.ObjectMeta{})
				oldMetadata = &oldMeta
			}
		}
		allErrs = append(allErrs, v.validateComponentPodMetadata(&metadata, oldMetadata, namePath)...)
		if component.ManagedByExternalController() {
			continue
		}

		// The provider's PodClique or scaling-group child has its own metadata.name constraint.
		childName := dynamo.GroveComponentResourceName(pcsName, component.ComponentName)
		unchangedChildName := oldComponent != nil && !oldComponent.ManagedByExternalController() &&
			childName == dynamo.GroveComponentResourceName(oldPCSName, oldComponent.ComponentName)
		if !unchangedChildName {
			if messages := k8svalidation.IsDNS1123Subdomain(childName); len(messages) > 0 {
				allErrs = append(allErrs, field.Invalid(namePath, childName, "generated Grove child name is invalid: "+strings.Join(messages, "; ")))
			}
		}

		params := componentdeployment.ServiceParams{ServiceName: dynamo.GetDCDResourceName(newDGD, component.ComponentName, ""), ComponentType: string(component.ComponentType), IsK8sDiscovery: commoncontroller.IsK8sDiscoveryEnabled(v.discoveryBackend, newDGD.Annotations)}
		service, _ := componentdeployment.RenderService(params)
		var oldService *corev1.Service
		if oldComponent != nil && !oldComponent.ManagedByExternalController() {
			oldService, _ = componentdeployment.RenderService(componentdeployment.ServiceParams{ServiceName: dynamo.GetDCDResourceName(oldDGD, component.ComponentName, ""), ComponentType: string(oldComponent.ComponentType), IsK8sDiscovery: commoncontroller.IsK8sDiscoveryEnabled(v.discoveryBackend, oldDGD.Annotations)})
		}
		if service != nil {
			allErrs = append(allErrs, v.validateService(service, oldService, namePath)...)
		}

		// The shared renderer decides whether a single-pod Ray leader gets its additional Service.
		main := dynamo.GetMainContainer(component)
		service = grove.RenderElasticEPLeaderService(component, params, main != nil && dynamo.IsElasticEPRayLaunch(main))
		if service != nil {
			oldService = nil
			if oldComponent != nil {
				oldMain := dynamo.GetMainContainer(oldComponent)
				oldService = grove.RenderElasticEPLeaderService(oldComponent, componentdeployment.ServiceParams{ServiceName: dynamo.GetDCDResourceName(oldDGD, component.ComponentName, "")}, oldMain != nil && dynamo.IsElasticEPRayLaunch(oldMain))
			}
			allErrs = append(allErrs, v.validateService(service, oldService, namePath)...)
		}
	}
	if hasOrdinaryWorkload {
		service := &corev1.Service{Name: grovecommon.GenerateHeadlessServiceName(grovecommon.ResourceNameReplica{Name: pcsName})}
		var oldService *corev1.Service
		if oldDGD != nil {
			for i := range oldDGD.Spec.Components {
				if !oldDGD.Spec.Components[i].ManagedByExternalController() {
					oldService = &corev1.Service{Name: grovecommon.GenerateHeadlessServiceName(grovecommon.ResourceNameReplica{Name: oldPCSName})}
					break
				}
			}
		}
		allErrs = append(allErrs, v.validateService(service, oldService, field.NewPath("metadata", "name"))...)
	}
	return allErrs
}
