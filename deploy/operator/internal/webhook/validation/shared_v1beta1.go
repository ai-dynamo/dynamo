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
	"math"
	"slices"
	"strings"

	semver "github.com/Masterminds/semver/v3"
	nvidiacomv1beta1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/checkpoint"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dra"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo/epp"
	dynamolpx "github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo/lpx"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/features"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/provideroverride"
	grovev1alpha1 "github.com/ai-dynamo/grove/operator/api/core/v1alpha1"
	corev1 "k8s.io/api/core/v1"
	apiequality "k8s.io/apimachinery/pkg/api/equality"
	apivalidation "k8s.io/apimachinery/pkg/api/validation"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/util/validation/field"
	k8sptr "k8s.io/utils/ptr"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/webhook/admission"
)

// validateEnvVars requires unique names and valid value/source combinations.
// Only unchanged lists ratchet; semantic ordering never ratchets duplicate names.
// fldPath must not be nil; nil oldEnv means there is no previously eligible list.
func (v *sharedValidation) validateEnvVars(env, oldEnv []corev1.EnvVar, fldPath *field.Path, orderedEnvironment bool) field.ErrorList {
	unchanged := apiequality.Semantic.DeepEqual(env, oldEnv)
	if unchanged && !orderedEnvironment {
		return nil
	}

	// Check each source independently; equal names in different layers are valid overrides.
	var allErrs field.ErrorList
	seen := make(map[string]bool, len(env))
	for i, entry := range env {
		if seen[entry.Name] {
			allErrs = append(allErrs, field.Duplicate(fldPath.Index(i).Child("name"), entry.Name))
		}
		seen[entry.Name] = true
		if !unchanged && entry.Value != "" && entry.ValueFrom != nil {
			allErrs = append(allErrs, field.Forbidden(fldPath.Index(i).Child("valueFrom"), "may not be specified when value is non-empty"))
		}
	}
	return allErrs
}

// validatePodTemplateSpec checks LPX role templates beyond the admitted Pod schema.
// template and fldPath are non-nil; hostsEngine is whether the role's Pods host the engine.
func (v *sharedValidation) validatePodTemplateSpec(template *corev1.PodTemplateSpec, fldPath *field.Path, role string, hostsEngine bool) field.ErrorList {
	allErrs := apivalidation.ValidateAnnotations(template.Annotations, fldPath.Child("metadata", "annotations"))
	return append(allErrs, v.validatePodSpec(&template.Spec, fldPath.Child("spec"), role, hostsEngine)...)
}

// validatePodSpec requires an LPX runtime container and protects controller-owned addressing and placement.
// spec and fldPath are non-nil; Kubernetes schema validation runs before this method.
// hostsEngine is whether the role's Pods host the engine, and so may run the Dynamo runtime sidecar.
func (v *sharedValidation) validatePodSpec(spec *corev1.PodSpec, fldPath *field.Path, role string, hostsEngine bool) field.ErrorList {
	var allErrs field.ErrorList
	if !hasContainerNamed(spec.Containers, consts.MainContainerName) {
		allErrs = append(allErrs, field.Required(fldPath.Child("containers"), fmt.Sprintf("LPX %s component requires a %q runtime container", role, consts.MainContainerName)))
	}

	// Validate every container; only init containers of the role hosting the engine may be the runtime sidecar.
	for _, group := range []struct {
		name           string
		containers     []corev1.Container
		runtimeSidecar bool
	}{
		{"containers", spec.Containers, false},
		{"initContainers", spec.InitContainers, hostsEngine},
	} {
		for index := range group.containers {
			allErrs = append(allErrs, v.validateContainer(&group.containers[index], fldPath.Child(group.name).Index(index), group.runtimeSidecar)...)
		}
	}

	// Every LPX role uses controller-owned addressing and scheduler selection.
	if spec.SchedulerName != "" && spec.SchedulerName != corev1.DefaultSchedulerName {
		allErrs = append(allErrs, field.Forbidden(fldPath.Child("schedulerName"), "LPX owns role scheduler selection"))
	}
	for _, entry := range []struct{ name, value string }{
		{"hostname", spec.Hostname}, {"subdomain", spec.Subdomain}, {"nodeName", spec.NodeName},
	} {
		if entry.value != "" {
			allErrs = append(allErrs, field.Forbidden(fldPath.Child(entry.name), "LPX owns role addressing and placement"))
		}
	}
	if len(spec.TopologySpreadConstraints) != 0 {
		allErrs = append(allErrs, field.Forbidden(fldPath.Child("topologySpreadConstraints"), "LPX owns role placement"))
	}
	if role != nvidiacomv1beta1.ComponentRoleLPXAgent {
		return allErrs
	}

	// Required node affinity is the only authored Agent placement constraint.
	if len(spec.NodeSelector) != 0 {
		allErrs = append(allErrs, field.Forbidden(fldPath.Child("nodeSelector"), "LPX exclusively owns Agent node selection"))
	}
	if a := spec.Affinity; a != nil &&
		((a.NodeAffinity != nil && len(a.NodeAffinity.PreferredDuringSchedulingIgnoredDuringExecution) != 0) ||
			(a.PodAffinity != nil && (len(a.PodAffinity.RequiredDuringSchedulingIgnoredDuringExecution) != 0 || len(a.PodAffinity.PreferredDuringSchedulingIgnoredDuringExecution) != 0)) ||
			(a.PodAntiAffinity != nil && (len(a.PodAntiAffinity.RequiredDuringSchedulingIgnoredDuringExecution) != 0 || len(a.PodAntiAffinity.PreferredDuringSchedulingIgnoredDuringExecution) != 0))) {
		allErrs = append(allErrs, field.Forbidden(fldPath.Child("affinity"), "node-local LPX supports only required nodeAffinity"))
	}
	if len(spec.SchedulingGates) != 0 {
		allErrs = append(allErrs, field.Forbidden(fldPath.Child("schedulingGates"), "Grove and LPX own Agent scheduling gates"))
	}
	if len(spec.ResourceClaims) != 0 {
		allErrs = append(allErrs, field.Forbidden(fldPath.Child("resourceClaims"), "node-local LPX Agents cannot use ResourceClaims"))
	}
	return allErrs
}

// validateContainer requires an image, and restartPolicy Always on the Dynamo runtime sidecar.
// container and fldPath are non-nil; runtimeSidecar is whether container is an init container of the role hosting the engine.
func (v *sharedValidation) validateContainer(container *corev1.Container, fldPath *field.Path, runtimeSidecar bool) field.ErrorList {
	var allErrs field.ErrorList
	if strings.TrimSpace(container.Image) == "" {
		allErrs = append(allErrs, field.Required(fldPath.Child("image"), "must specify a non-empty image"))
	}

	// The runtime sidecar must keep running beside the engine for the Pod's lifetime.
	if runtimeSidecar && container.Name == consts.RuntimeContainerName && k8sptr.Deref(container.RestartPolicy, "") != corev1.ContainerRestartPolicyAlways {
		allErrs = append(allErrs, field.Invalid(
			fldPath.Child("restartPolicy"),
			k8sptr.Deref(container.RestartPolicy, ""),
			"must be Always for the LPX runtime init container",
		))
	}
	return allErrs
}

// validateLPXConfig validates the build reference. config and fldPath must be non-nil.
func (v *sharedValidation) validateLPXConfig(config *nvidiacomv1beta1.LPXConfig, fldPath *field.Path) field.ErrorList {
	if strings.TrimSpace(config.BuildID) == "" {
		return field.ErrorList{field.Required(fldPath.Child("buildId"), "LPX component requires a buildId")}
	}
	return nil
}

// sharedValidation carries request-wide dependencies and accumulation used by
// validation for API types shared by multiple resources.
type sharedValidation struct {
	ctx                                context.Context
	mgr                                ctrl.Manager
	warnings                           admission.Warnings
	runtimeVersionSource               runtimeVersionValidationSource
	ratchetRuntimeVersion              bool
	allowMissingRuntimeVersionOverride bool
}

func (v *sharedValidation) warn(message string) {
	v.warnings = append(v.warnings, message)
}

func (v *sharedValidation) warnf(format string, args ...any) {
	v.warn(fmt.Sprintf(format, args...))
}

type dynamoComponentDeploymentSharedSpecValidationOptions struct {
	sourcePath                        *field.Path
	backendFramework                  string
	parentEnv                         []corev1.EnvVar
	hasRootOverride                   bool
	grovePathway                      bool
	validateInferencePoolAvailability bool
	providerOverridesSupported        bool
	workloadProvider                  string
	oldComponent                      *nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec
	groveUpdateStrategy               grovev1alpha1.UpdateStrategyType
	groveStrategyChanged              bool
	engineGroupsSupported             bool
}

type componentEngineGroupSpecValidationOptions struct {
	component        *nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec
	backendFramework string
	parentEnv        []corev1.EnvVar
	hasRootOverride  bool
	grovePathway     bool
}

// validateComponentEngineGroupSpec validates the child against its component and graph context.
// spec, options.component and fldPath must not be nil; spec must be options.component.EngineGroup.
func (v *sharedValidation) validateComponentEngineGroupSpec(
	spec *nvidiacomv1beta1.ComponentEngineGroupSpec,
	fldPath *field.Path,
	options componentEngineGroupSpecValidationOptions,
) field.ErrorList {
	allErrs := field.ErrorList{}

	// Validate graph prerequisites independently of the physical launch geometry.
	if options.hasRootOverride {
		allErrs = append(allErrs, field.Forbidden(fldPath, "Engine Group workload overrides cannot bypass the resolved launch profile"))
	}

	// Resolving geometry requires a positive explicit creation seed, not the runtime's infer-size convention.
	if spec.InitialSize < 1 {
		allErrs = append(allErrs, field.Invalid(fldPath.Child("initialSize"), spec.InitialSize, "must be positive"))
	}

	// Native launch validation requires an implemented DGD workload pathway.
	if !options.grovePathway {
		return allErrs
	}

	// Backend-owned resolvers prove the effective geometry; neither runtime is a fallback for the other.
	var err error
	switch dynamo.BackendFramework(options.backendFramework) {
	case dynamo.BackendFrameworkVLLM:
		main := dynamo.GetMainContainer(options.component)
		if main == nil || !dynamo.IsVLLMWorkerLaunch(dynamo.VLLMProfileGeometrySource{Command: main.Command, Args: main.Args}) {
			allErrs = append(allErrs, field.Forbidden(fldPath, "vLLM Engine Groups require the supported Python-worker profile"))
		} else {
			_, _, err = dynamo.ResolveVLLMComponentEngineGroup(options.component, options.parentEnv)
		}
	default:
		allErrs = append(allErrs, field.Forbidden(fldPath, "Engine Groups require a supported SGLang or vLLM backend"))
	}
	if err != nil {
		allErrs = append(allErrs, field.Forbidden(fldPath, err.Error()))
	}
	// Workload prerequisites are independent of native geometry and remain provider-owned.
	if options.grovePathway && options.component.PodTemplate != nil {
		if err := dynamo.ValidateGroveEngineGroupTemplate(options.component.PodTemplate, options.parentEnv); err != nil {
			allErrs = append(allErrs, field.Forbidden(fldPath, err.Error()))
		}
		if dynamo.BackendFramework(options.backendFramework) == dynamo.BackendFrameworkVLLM {
			if err := dynamo.RequireGroveEngineGroupRetentionGate(options.component.PodTemplate); err != nil {
				allErrs = append(allErrs, field.Forbidden(fldPath, err.Error()))
			}
		}
	}
	return allErrs
}

// validateDynamoComponentDeploymentSharedSpec validates spec. spec and fldPath must not be nil.
// All served versions use this storage-version owner after conversion.
// options.sourcePath must not be nil; it selects submitted-version diagnostics only.
//
//nolint:gocyclo // Shared validation reports the combined upstream and LPX contracts in one pass.
func (v *sharedValidation) validateDynamoComponentDeploymentSharedSpec(
	spec *nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec,
	fldPath *field.Path,
	options dynamoComponentDeploymentSharedSpecValidationOptions,
) field.ErrorList {
	allErrs := field.ErrorList{}

	// Validate the provider-native fragment in this component context.
	if spec.ProviderOverride != nil && spec.IsLPX() && provideroverride.WritesGroveTopology(spec.ProviderOverride.Target, spec.ProviderOverride.Value.Raw) {
		allErrs = append(allErrs, field.Forbidden(fldPath.Child("providerOverride"), "LPX component does not support Grove topology overrides"))
	} else if spec.ProviderOverride != nil {
		allErrs = append(allErrs, v.validateProviderOverride(
			spec.ProviderOverride,
			fldPath.Child("providerOverride"),
			providerOverrideValidationOptions{
				supported:        options.providerOverridesSupported,
				workloadProvider: options.workloadProvider,
				scope:            provideroverride.ScopeComponent,
				component:        spec,
				updateStrategy:   options.groveUpdateStrategy,
			},
		)...)
	}

	// Retune is an explicit Planner-owned capability, not an inferred Pod recipe.
	if spec.Retune != nil {
		retunePath := fldPath.Child("retune")
		if spec.ComponentType != nvidiacomv1beta1.ComponentTypePlanner {
			allErrs = append(allErrs, field.Forbidden(retunePath, "may only be set when type is planner"))
		}
		allErrs = append(allErrs, v.validateRetuneSpec(spec.Retune, retunePath)...)
	}

	// Preserve the LPX role-template boundary after conversion from the alpha schema.
	if spec.IsLPX() && spec.PodTemplate != nil {
		allErrs = append(allErrs, field.Forbidden(fldPath.Child("podTemplate"), "LPX Pod templates belong to roles"))
	}
	if spec.IsLPX() && spec.TopologyConstraint != nil {
		allErrs = append(allErrs, field.Forbidden(fldPath.Child("topologyConstraint"), "LPX does not support Grove topologyConstraint"))
	}
	if spec.LPX != nil {
		allErrs = append(allErrs, v.validateLPXConfig(spec.LPX, fldPath.Child("lpx"))...)
	}

	// Validate the creation contract from the shared component owner.
	if spec.EngineGroup != nil {
		allErrs = append(allErrs, v.validateComponentEngineGroupSpec(spec.EngineGroup, fldPath.Child("engineGroup"), componentEngineGroupSpecValidationOptions{
			component: spec, backendFramework: options.backendFramework, parentEnv: options.parentEnv,
			hasRootOverride: options.hasRootOverride,
			grovePathway:    options.grovePathway,
		})...)
	}

	// Only the DGD's Grove program owns independently scalable world creation.
	if spec.EngineGroup != nil && !options.engineGroupsSupported {
		allErrs = append(allErrs, field.Forbidden(
			fldPath.Child("engineGroup"),
			"Engine Groups require the DGD Grove workload pathway",
		))
	}

	// Enforce Grove-only availability semantics before validating later fields.
	if spec.MinAvailable != nil && !options.grovePathway {
		allErrs = append(allErrs, field.Forbidden(
			fldPath.Child("minAvailable"),
			"is currently supported only for Grove-backed DynamoGraphDeployment components",
		))
	}

	// Warn when a deprecated minimum is introduced or changed, regardless of strategy.
	if spec.MinAvailable != nil && options.grovePathway && (options.oldComponent == nil || !k8sptr.Equal(spec.MinAvailable, options.oldComponent.MinAvailable)) {
		minimumPath := fldPath.Child("minAvailable")
		if spec.IsLPX() && !dynamolpx.ServesEndpoint(spec) {
			v.warnf("%s (%q) is deprecated; use %s, or remove this field when the component is the draft of a speculative pair, whose minimum belongs to the target component", minimumPath.String(), spec.ComponentName, groveNativeMinimumPath(spec, fldPath).String())
		} else {
			replacement := groveNativeMinimumPath(spec, fldPath)
			v.warnf("%s (%q) is deprecated; use %s and migrate all component minima together without changing their effective values", minimumPath.String(), spec.ComponentName, replacement.String())
		}
	}

	// Native availability has the same replica envelope as the deprecated typed field.
	if spec.ProviderOverride != nil {
		minimum, exists := provideroverride.GroveMinAvailable(spec.ProviderOverride.Value.Raw)
		replicas := k8sptr.Deref(spec.Replicas, 1)
		if exists && minimum > 0 && replicas > 0 && !(spec.IsLPX() && spec.Replicas == nil) && minimum > replicas {
			minimumPath := groveNativeMinimumPath(spec, fldPath)
			allErrs = append(allErrs, field.Invalid(minimumPath, minimum, "minAvailable must be less than or equal to replicas unless replicas is 0"))
		}
	}

	// Explicit RollingRecreate budgets introduce outage risk beyond its established default.
	warnForStrategy := options.groveUpdateStrategy == grovev1alpha1.CoherentStrategy
	if options.groveUpdateStrategy == grovev1alpha1.RollingRecreateStrategy && spec.ProviderOverride != nil {
		_, warnForStrategy = provideroverride.GroveMaxUnavailable(spec.ProviderOverride.Value.Raw)
	}

	// Warn for complete-component disruption only when admission knows the serving capacity.
	if options.grovePathway && warnForStrategy && len(allErrs) == 0 && !(spec.IsLPX() && (spec.Replicas == nil || !dynamolpx.ServesEndpoint(spec))) {
		replicas := k8sptr.Deref(spec.Replicas, 1)
		minimum := provideroverride.EffectiveGroveMinAvailable(spec)
		budget := provideroverride.EffectiveGroveMaxUnavailable(spec, options.groveUpdateStrategy)
		old := options.oldComponent
		relevantChange := old == nil || options.groveStrategyChanged
		if old != nil {
			oldBudget := provideroverride.EffectiveGroveMaxUnavailable(old, options.groveUpdateStrategy)
			oldReplicas := k8sptr.Deref(old.Replicas, 1)
			// Replica-only edits warn when they introduce full-component disruption risk.
			replicaRiskIntroduced := oldReplicas != replicas && (oldReplicas <= 0 || oldBudget < oldReplicas)
			relevantChange = relevantChange || replicaRiskIntroduced || oldBudget != budget ||
				!apiequality.Semantic.DeepEqual(old.PodTemplate, spec.PodTemplate) || !apiequality.Semantic.DeepEqual(old.Roles, spec.Roles)
		}
		if relevantChange && replicas > 0 && budget >= replicas && minimum > 0 {
			if options.groveUpdateStrategy == grovev1alpha1.CoherentStrategy {
				v.warnf("%s (%q): Coherent updates may temporarily make this entire component unavailable (replicas=%d, minAvailable=%d, maxUnavailable=%d); provision spare serving capacity before updating", fldPath.String(), spec.ComponentName, replicas, minimum, budget)
			} else {
				v.warnf("%s (%q): RollingRecreate updates may temporarily make this entire component unavailable (replicas=%d, maxUnavailable=%d); provision spare serving capacity before updating", fldPath.String(), spec.ComponentName, replicas, budget)
			}
		}
	}

	// Validate the complete role schema against the enclosing component shape.
	if spec.Roles != nil || spec.IsLPX() {
		allErrs = append(allErrs, v.validateComponentRoles(
			spec,
			fldPath.Child("roles"),
			options.providerOverridesSupported,
			options.workloadProvider,
		)...)
	}
	allErrs = append(allErrs, validateComponentPodTemplateMode(spec, fldPath)...)

	// Reject invalid shared-memory quantities before resource-specific validation.
	if spec.SharedMemorySize != nil && spec.SharedMemorySize.Sign() < 0 {
		allErrs = append(allErrs, field.Invalid(
			fldPath.Child("sharedMemorySize"),
			spec.SharedMemorySize.String(),
			"must be non-negative",
		))
	}

	// Ratchet unsupported legacy multinode combinations on update.
	allErrs = append(allErrs, validateMultinodeComponentType(spec, options.oldComponent, fldPath.Child("multinode"))...)

	if spec.ComponentType == nvidiacomv1beta1.ComponentTypeEPP {
		if options.validateInferencePoolAvailability {
			if err := inferencePoolAvailabilityError(v.ctx, v.mgr); err != nil {
				allErrs = append(allErrs, field.Forbidden(fldPath.Child("type"), fmt.Sprintf("cannot deploy EPP component: %v", err)))
			}
		}
		// Rust EPP supports load replication while the Go EPP does not.
		if epp.IsLegacyGoEPP(spec.EPPConfig) && spec.Replicas != nil && *spec.Replicas != 1 {
			allErrs = append(allErrs, field.Invalid(
				fldPath.Child("replicas"),
				*spec.Replicas,
				"EPP component must have exactly 1 replica",
			))
		}
	}
	// Conversion preserves the config-map reference for every source version.
	if spec.EPPConfig != nil {
		var oldConfig *nvidiacomv1beta1.EPPConfig
		if options.oldComponent != nil {
			oldConfig = options.oldComponent.EPPConfig
		}
		allErrs = append(allErrs, v.validateEPPConfig(spec.EPPConfig, oldConfig, options.sourcePath.Child("eppConfig"))...)
	}

	if spec.FrontendSidecar != nil {
		frontendSidecarPath := fldPath.Child("frontendSidecar")
		if *spec.FrontendSidecar == "" {
			allErrs = append(allErrs, field.Invalid(frontendSidecarPath, *spec.FrontendSidecar, "must not be empty"))
		} else if dynamo.HasRolePodTemplates(spec) {
			for i := range spec.Roles {
				role := &spec.Roles[i]
				if role.PodTemplate != nil && !hasContainerNamed(role.PodTemplate.Spec.Containers, *spec.FrontendSidecar) {
					allErrs = append(allErrs, field.Invalid(
						fldPath.Child("roles").Index(i).Child("podTemplate", "spec", "containers"),
						*spec.FrontendSidecar,
						"must contain the container named by frontendSidecar",
					))
				}
			}
		} else if spec.PodTemplate == nil {
			allErrs = append(allErrs, field.Required(
				fldPath.Child("podTemplate", "spec", "containers"),
				"is required when frontendSidecar is set",
			))
		} else if !hasContainerNamed(spec.PodTemplate.Spec.Containers, *spec.FrontendSidecar) {
			allErrs = append(allErrs, field.Invalid(
				frontendSidecarPath,
				*spec.FrontendSidecar,
				"must match a podTemplate.spec.containers name",
			))
		}
	}

	// Validate the compilation cache against the backend framework rendering resolves.
	if spec.CompilationCache != nil {
		compilationCachePath := fldPath.Child("compilationCache")
		backendFramework, err := dynamo.DetermineBackendFrameworkForComponent(spec, options.backendFramework)
		if err != nil {
			allErrs = append(allErrs, field.Forbidden(compilationCachePath, fmt.Sprintf("requires a resolvable backend framework: %v", err)))
		} else {
			allErrs = append(allErrs, v.validateCompilationCacheConfig(spec.CompilationCache, compilationCachePath, backendFramework)...)
		}
	}

	allErrs = append(allErrs, dynamo.ValidateComponentSidecarConfiguration(spec, fldPath)...)

	allErrs = append(allErrs, v.validateSharedExperimentalSpec(spec, fldPath, options.sourcePath, options.grovePathway)...)

	// Validate the converted runtime contract once, regardless of the submitted version.
	if !v.ratchetRuntimeVersion && !spec.IsLPX() {
		image, imagePath := runtimeVersionImageAndPath(spec, options.sourcePath, v.runtimeVersionSource)
		if err := eppRuntimeCompatibilityError(
			eppRuntimeContractV1Beta1(spec, image),
			options.sourcePath.Child("eppConfig"),
		); err != nil {
			allErrs = append(allErrs, err)
		}
		if dynamo.HasRolePodTemplates(spec) {
			allErrs = append(allErrs, v.validateRolePodTemplateRuntimeVersion(spec, options.sourcePath)...)
		} else if image == "" {
			allErrs = append(allErrs, field.Required(imagePath, "is required"))
		} else if !v.toleratesMissingRuntimeVersionOverride(string(spec.ComponentType)) &&
			runtimeVersionOverrideRequired(image, spec.RuntimeVersionOverride) {
			allErrs = append(allErrs, field.Required(
				options.sourcePath.Child("runtimeVersionOverride"),
				runtimeVersionOverrideRequiredMessage,
			))
		}
	}

	return allErrs
}

// validateCompilationCacheConfig validates config against the backend framework
// rendering resolves. config and fldPath must not be nil.
func (v *sharedValidation) validateCompilationCacheConfig(
	config *nvidiacomv1beta1.CompilationCacheConfig,
	fldPath *field.Path,
	backendFramework dynamo.BackendFramework,
) field.ErrorList {
	var allErrs field.ErrorList

	if config.MountPath == "" && dynamo.DefaultCompilationCacheMountPoint(backendFramework) == "" {
		allErrs = append(allErrs, field.Required(fldPath.Child("mountPath"), fmt.Sprintf("is required for backend framework %s (no default available)", backendFramework)))
	}

	if config.MountPath != "" && (backendFramework == dynamo.BackendFrameworkSGLang || backendFramework == dynamo.BackendFrameworkTRTLLM) {
		v.warnf("%s: the operator mounts the PVC but sets no compilation cache environment for backend framework %s", fldPath.String(), backendFramework)
	}

	return allErrs
}

// validateRetuneSpec validates operator-owned wiring intent. spec and fldPath must not be nil.
func (v *sharedValidation) validateRetuneSpec(spec *nvidiacomv1beta1.RetuneSpec, fldPath *field.Path) field.ErrorList {
	var allErrs field.ErrorList
	if spec.TraceStorage != nil {
		allErrs = append(allErrs, v.validateRetuneTraceStorageSpec(spec.TraceStorage, fldPath.Child("traceStorage"))...)
	} else if spec.Enabled {
		allErrs = append(allErrs, field.Required(fldPath.Child("traceStorage"), "must reference the trace PVC when Retune is enabled"))
	}

	// Validate numeric inputs even when this optional feature is disabled.
	if router := spec.Router; router != nil {
		for _, setting := range []struct {
			name  string
			value *float64
		}{
			{"overlapScoreCredit", router.OverlapScoreCredit},
			{"prefillLoadScale", router.PrefillLoadScale},
			{"temperature", router.Temperature},
		} {
			if setting.value != nil && (math.IsNaN(*setting.value) || math.IsInf(*setting.value, 0) || *setting.value < 0) {
				allErrs = append(allErrs, field.Invalid(fldPath.Child("router", setting.name), *setting.value, "must be finite and non-negative"))
			}
		}
	}
	return allErrs
}

// validateRetuneTraceStorageSpec validates a PVC reference without reading the cluster.
// spec and fldPath must not be nil.
func (v *sharedValidation) validateRetuneTraceStorageSpec(spec *nvidiacomv1beta1.RetuneTraceStorageSpec, fldPath *field.Path) field.ErrorList {
	claimPath := fldPath.Child("claimName")
	if spec.ClaimName == "" {
		return field.ErrorList{field.Required(claimPath, "must specify the trace PVC name")}
	}

	// Missing or unbound claims remain ordinary workload scheduling concerns.
	var allErrs field.ErrorList
	for _, message := range apivalidation.NameIsDNSSubdomain(spec.ClaimName, false) {
		allErrs = append(allErrs, field.Invalid(claimPath, spec.ClaimName, message))
	}
	return allErrs
}

// validateSharedExperimentalSpec validates converted experimental children for every served version.
// spec, fldPath, and sourcePath must not be nil; sourcePath selects diagnostics only.
func (v *sharedValidation) validateSharedExperimentalSpec(
	spec *nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec,
	fldPath *field.Path,
	sourcePath *field.Path,
	grovePathway bool,
) field.ErrorList {
	if spec.Experimental == nil {
		return nil
	}

	allErrs := field.ErrorList{}
	experimentalPath := fldPath.Child("experimental")
	failoverPath := experimentalPath.Child("failover")
	if v.runtimeVersionSource == runtimeVersionSourceV1Alpha1 {
		failoverPath = sourcePath.Child("failover")
	}
	rolePodTemplates := dynamo.HasRolePodTemplates(spec)

	// Reject layouts whose launch contract still requires operator-generated role commands.
	if rolePodTemplates && spec.Experimental.GPUMemoryService != nil {
		allErrs = append(allErrs, field.Forbidden(
			experimentalPath.Child("gpuMemoryService"),
			"cannot be combined with role PodTemplates because this layout requires operator-managed launch wiring",
		))
	}
	if rolePodTemplates && spec.Experimental.Failover != nil {
		allErrs = append(allErrs, field.Forbidden(
			experimentalPath.Child("failover"),
			"cannot be combined with role PodTemplates because this layout requires operator-managed launch wiring",
		))
	}

	return append(allErrs, v.validateExperimentalSpec(
		spec.Experimental,
		experimentalPath,
		experimentalSpecValidationOptions{
			failoverPath:     failoverPath,
			componentType:    spec.ComponentType,
			resources:        dynamo.GetMainContainerResources(spec),
			containers:       podTemplateContainers(spec.PodTemplate),
			grovePathway:     grovePathway,
			rolePodTemplates: rolePodTemplates,
		},
	)...)
}

func supportsMultinodeComponentType(componentType nvidiacomv1beta1.ComponentType) bool {
	switch componentType {
	case nvidiacomv1beta1.ComponentTypeWorker,
		nvidiacomv1beta1.ComponentTypePrefill,
		nvidiacomv1beta1.ComponentTypeDecode:
		return true
	default:
		return false
	}
}

func hasUnsupportedMultinode(spec *nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec) bool {
	return spec != nil && spec.Multinode != nil && !supportsMultinodeComponentType(spec.ComponentType)
}

// validateMultinodeComponentType rejects unsupported new combinations and
// ratchets identical non-LPX legacy violations on update. fldPath points to multinode.
func validateMultinodeComponentType(
	newSpec *nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec,
	oldSpec *nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec,
	fldPath *field.Path,
) field.ErrorList {
	if !hasUnsupportedMultinode(newSpec) {
		return nil
	}
	if !newSpec.IsLPX() && oldSpec != nil && oldSpec.ComponentType == newSpec.ComponentType &&
		hasUnsupportedMultinode(oldSpec) &&
		apiequality.Semantic.DeepEqual(oldSpec.Multinode, newSpec.Multinode) {
		return nil
	}
	return field.ErrorList{field.Forbidden(
		fldPath,
		"multinode is supported only for worker, prefill, or decode components",
	)}
}

func removesUnsupportedMultinode(
	newSpec *nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec,
	oldSpec *nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec,
) bool {
	return hasUnsupportedMultinode(oldSpec) &&
		newSpec.Multinode == nil &&
		newSpec.ComponentType == oldSpec.ComponentType
}

// validateComponentPodTemplateMode enforces the two complete template-source
// modes: one component template or one template on every required role.
func validateComponentPodTemplateMode(
	component *nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec,
	fldPath *field.Path,
) field.ErrorList {
	if component.IsLPX() || !dynamo.HasRolePodTemplates(component) {
		return nil
	}

	allErrs := field.ErrorList{}
	if component.PodTemplate != nil {
		allErrs = append(allErrs, field.Forbidden(
			fldPath.Child("podTemplate"),
			"cannot be combined with roles[].podTemplate; choose one complete PodTemplate source mode",
		))
	}
	return allErrs
}

type providerOverrideValidationOptions struct {
	supported        bool
	workloadProvider string
	scope            provideroverride.Scope
	component        *nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec
	updateStrategy   grovev1alpha1.UpdateStrategyType
}

// validateProviderOverride validates override. override and fldPath must not be nil.
// options.component is nil only for the root DGD provider context.
func (v *sharedValidation) validateProviderOverride(
	override *nvidiacomv1beta1.ProviderOverride,
	fldPath *field.Path,
	options providerOverrideValidationOptions,
) field.ErrorList {
	// Reject provider fragments in API contexts that cannot lower them.
	if !options.supported {
		return field.ErrorList{field.Forbidden(
			fldPath,
			"provider overrides are supported only for components embedded in a DynamoGraphDeployment",
		)}
	}

	// Require the durable provider selection before interpreting the fragment.
	if options.workloadProvider == "" {
		return field.ErrorList{field.Forbidden(
			fldPath,
			fmt.Sprintf(
				"requires controller-owned annotation %q to be materialized; wait for controller adoption and retry",
				consts.KubeAnnotationWorkloadProvider,
			),
		)}
	}

	// Provider-native overrides currently target only Grove schemas.
	if options.workloadProvider != consts.WorkloadProviderGrove {
		return field.ErrorList{field.Forbidden(
			fldPath,
			fmt.Sprintf("requires workload provider %q, but %q is selected", consts.WorkloadProviderGrove, options.workloadProvider),
		)}
	}

	// Validate the explicit provider schema version before resolving its target.
	if override.APIVersion == "" {
		return field.ErrorList{field.Required(fldPath.Child("apiVersion"), "is required")}
	}
	if override.APIVersion != provideroverride.GroveAPIVersion {
		return field.ErrorList{field.NotSupported(
			fldPath.Child("apiVersion"),
			override.APIVersion,
			[]string{provideroverride.GroveAPIVersion},
		)}
	}

	// Resolve the only target valid for this provider context and component shape.
	expectedTarget, err := provideroverride.ExpectedTarget(
		options.workloadProvider,
		override.APIVersion,
		options.scope,
		options.component,
	)
	if err != nil {
		return field.ErrorList{field.Forbidden(fldPath, err.Error())}
	}
	if override.Target == "" {
		return field.ErrorList{field.Required(
			fldPath.Child("target"),
			"must be defaulted from the provider context",
		)}
	}
	if override.Target != expectedTarget {
		return field.ErrorList{field.Invalid(
			fldPath.Child("target"),
			override.Target,
			fmt.Sprintf("must match the provider-context target %q", expectedTarget),
		)}
	}

	// Map provider ownership and shape errors to exact Kubernetes field paths.
	valuePath := fldPath.Child("value")
	allErrs := field.ErrorList{}
	for _, valueErr := range provideroverride.ValidateValue(override.Target, override.Value.Raw) {
		errPath := valuePath
		if valueErr.Path != "" {
			parts := strings.Split(valueErr.Path, ".")
			errPath = valuePath.Child(parts[0], parts[1:]...)
		}
		if valueErr.OwnershipViolation {
			allErrs = append(allErrs, field.Forbidden(errPath, valueErr.Detail))
			continue
		}
		allErrs = append(allErrs, field.Invalid(errPath, nil, valueErr.Detail))
	}
	// Availability belongs to a complete component, never one multinode member role.
	if minimum, exists := provideroverride.GroveMinAvailable(override.Value.Raw); exists && options.scope != provideroverride.ScopeComponent {
		allErrs = append(allErrs, field.Forbidden(valuePath.Child("spec", "minAvailable"), fmt.Sprintf("minAvailable (%d) belongs to the owning component", minimum)))
	}

	// Validate the budget in its authored component context before Grove admission.
	if budget, exists := provideroverride.GroveMaxUnavailable(override.Value.Raw); exists && budget > 0 {
		budgetPath := valuePath.Child("rollingUpdate", "maxUnavailable")
		if options.scope != provideroverride.ScopeComponent {
			allErrs = append(allErrs, field.Forbidden(valuePath.Child("rollingUpdate"), "member cliques use the owning component's rollingUpdate budget"))
		} else {
			minAvailable := provideroverride.EffectiveGroveMinAvailable(options.component)
			if options.updateStrategy == grovev1alpha1.OnDeleteStrategy {
				allErrs = append(allErrs, field.Forbidden(valuePath.Child("rollingUpdate"), "must not be set when the update strategy is OnDelete"))
			}
			// A budget survives scaling; Grove caps disruption to the live replicas.
			if options.updateStrategy == grovev1alpha1.CoherentStrategy && budget < minAvailable {
				allErrs = append(allErrs, field.Invalid(budgetPath, budget, fmt.Sprintf("must not be less than minAvailable (%d) under the Coherent update strategy", minAvailable)))
			}
		}
	}
	return allErrs
}

// validateComponentRoles validates the role set defined by the enclosing
// component. component and fldPath must not be nil.
func (v *sharedValidation) validateComponentRoles(
	component *nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec,
	fldPath *field.Path,
	providerOverridesSupported bool,
	workloadProvider string,
) field.ErrorList {
	allErrs := field.ErrorList{}
	if !component.IsLPX() && component.Multinode == nil {
		return field.ErrorList{field.Forbidden(
			fldPath,
			"roles are supported only for component shapes that define a role schema; this release supports multinode and LPX components",
		)}
	}

	// Each component shape defines its supported roles and required subset.
	supportedRoles := []string{nvidiacomv1beta1.ComponentRoleLeader, nvidiacomv1beta1.ComponentRoleWorker}
	requiredRoles := supportedRoles
	if component.IsLPX() {
		supportedRoles = []string{nvidiacomv1beta1.ComponentRoleLPXConductor, nvidiacomv1beta1.ComponentRoleLPXAgent}
		requiredRoles = []string{nvidiacomv1beta1.ComponentRoleLPXAgent}
	}

	// Validate each authored role once, preserving its index in every error path.
	seen := make(map[string]struct{}, len(component.Roles))
	for i := range component.Roles {
		role := &component.Roles[i]
		rolePath := fldPath.Index(i)
		if !component.IsLPX() && dynamo.HasRolePodTemplates(component) && role.PodTemplate == nil {
			allErrs = append(allErrs, field.Required(
				rolePath.Child("podTemplate"),
				"is required on every role when role-specific PodTemplates are used",
			))
		}
		scope, knownRole := provideroverride.ScopeForComponentRole(role.Name)
		if component.IsLPX() {
			knownRole = slices.Contains(supportedRoles, role.Name)
		}
		if !knownRole {
			allErrs = append(allErrs, field.NotSupported(
				rolePath.Child("name"),
				role.Name,
				supportedRoles,
			))
		} else if _, exists := seen[role.Name]; exists {
			allErrs = append(allErrs, field.Duplicate(rolePath.Child("name"), role.Name))
		} else {
			seen[role.Name] = struct{}{}
		}

		if !component.IsLPX() && role.Replicas != nil && knownRole {
			expected := int32(1)
			if role.Name == nvidiacomv1beta1.ComponentRoleWorker {
				expected = component.Multinode.NodeCount - 1
			}
			if *role.Replicas != expected {
				allErrs = append(allErrs, field.Invalid(
					rolePath.Child("replicas"),
					*role.Replicas,
					fmt.Sprintf("must equal %d for multinode role %q", expected, role.Name),
				))
			}
		}

		if knownRole || component.IsLPX() {
			allErrs = append(allErrs, v.validateComponentRoleSpec(
				role,
				rolePath,
				componentRoleSpecValidationOptions{
					providerOverridesSupported: providerOverridesSupported,
					workloadProvider:           workloadProvider,
					scope:                      scope,
					component:                  component,
					podTemplateAllowed:         true,
				},
			)...)
		}
	}

	for _, requiredRole := range requiredRoles {
		if _, exists := seen[requiredRole]; !exists {
			allErrs = append(allErrs, field.Required(
				fldPath,
				fmt.Sprintf("must contain the %q role", requiredRole),
			))
		}
	}
	return allErrs
}

type componentRoleSpecValidationOptions struct {
	providerOverridesSupported bool
	workloadProvider           string
	scope                      provideroverride.Scope
	component                  *nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec
	podTemplateAllowed         bool
}

// validateComponentRoleSpec validates role. role and fldPath must not be nil;
// options.component and optional role fields may be nil.
func (v *sharedValidation) validateComponentRoleSpec(
	role *nvidiacomv1beta1.ComponentRoleSpec,
	fldPath *field.Path,
	options componentRoleSpecValidationOptions,
) field.ErrorList {
	allErrs := field.ErrorList{}
	lpx := options.component != nil && options.component.IsLPX()
	hostsEngine := lpx && role.Name == dynamolpx.RuntimeSidecarRole(options.component)

	// Only the LPX role whose Pods host the engine may run the Dynamo sidecar; reconciliation checks the build.
	if lpx && role.PodTemplate != nil && !hostsEngine {
		for i, container := range role.PodTemplate.Spec.InitContainers {
			if container.Name != consts.RuntimeContainerName {
				continue
			}

			// Point to the LPX role that may host the sidecar.
			detail := "Dynamo sidecar mode in role pod templates is supported only on the LPX role that hosts the engine: the conductor role when the component declares one, otherwise the agent role"
			allErrs = append(allErrs, field.Forbidden(fldPath.Child("podTemplate", "spec", "initContainers").Index(i).Child("name"), detail))
		}
	}

	// LPX renders role templates directly and has no provider-override lowering.
	if lpx {
		if role.PodTemplate != nil {
			allErrs = append(allErrs, v.validatePodTemplateSpec(role.PodTemplate, fldPath.Child("podTemplate"), role.Name, hostsEngine)...)
		} else if role.Name == nvidiacomv1beta1.ComponentRoleLPXAgent {
			allErrs = append(allErrs, field.Required(fldPath.Child("podTemplate"), "the LPX agent role requires a podTemplate"))
		}
		if role.ProviderOverride != nil {
			allErrs = append(allErrs, field.Forbidden(fldPath.Child("providerOverride"), "LPX roles do not support provider overrides"))
		}
		return allErrs
	}

	if role.PodTemplate != nil {
		podTemplatePath := fldPath.Child("podTemplate")
		if !options.podTemplateAllowed {
			allErrs = append(allErrs, field.Forbidden(
				podTemplatePath,
				"is not supported for this component role",
			))
		} else {
			allErrs = append(allErrs, apivalidation.ValidateAnnotations(
				role.PodTemplate.Annotations,
				podTemplatePath.Child("metadata", "annotations"),
			)...)
			if value, invalid := invalidVLLMDistributedExecutorBackendAnnotation(role.PodTemplate.Annotations); invalid {
				allErrs = append(allErrs, field.Invalid(
					podTemplatePath.Child("metadata", "annotations").Key(consts.KubeAnnotationVLLMDistributedExecutorBackend),
					value,
					`must be "mp" or "ray"`,
				))
			}
			if _, exists := role.PodTemplate.Annotations[consts.KubeAnnotationGPUPowerLimit]; exists {
				allErrs = append(allErrs, field.Forbidden(
					podTemplatePath.Child("metadata", "annotations").Key(consts.KubeAnnotationGPUPowerLimit),
					"role-specific power limits are not supported by power-aware planning",
				))
			}

			containersPath := podTemplatePath.Child("spec", "containers")
			for i := range role.PodTemplate.Spec.Containers {
				container := &role.PodTemplate.Spec.Containers[i]
				if container.Name != consts.MainContainerName && container.Image == "" {
					allErrs = append(allErrs, field.Required(
						containersPath.Index(i).Child("image"),
						"is required for sidecar containers",
					))
				}
			}
			for i := range role.PodTemplate.Spec.InitContainers {
				if role.PodTemplate.Spec.InitContainers[i].Image == "" {
					allErrs = append(allErrs, field.Required(
						podTemplatePath.Child("spec", "initContainers").Index(i).Child("image"),
						"is required for init containers",
					))
				}
			}
			mainIndex := mainContainerIndex(role.PodTemplate.Spec.Containers)
			if mainIndex < 0 {
				allErrs = append(allErrs, field.Required(containersPath, `must contain a container named "main"`))
			} else if role.PodTemplate.Spec.Containers[mainIndex].Image == "" {
				allErrs = append(allErrs, field.Required(containersPath.Index(mainIndex).Child("image"), "is required"))
			}
		}
	}

	// Validate the provider fragment against this exact multinode role.
	if role.ProviderOverride != nil {
		allErrs = append(allErrs, v.validateProviderOverride(
			role.ProviderOverride,
			fldPath.Child("providerOverride"),
			providerOverrideValidationOptions{
				supported:        options.providerOverridesSupported,
				workloadProvider: options.workloadProvider,
				scope:            options.scope,
				component:        options.component,
			},
		)...)
	}

	return allErrs
}

// validateEPPConfig validates converted Go-EPP settings for every source version.
// Beta updates ratchet unchanged configs; Alpha requests enforce their shape.
// config and fldPath must not be nil.
// oldConfig is nil on create or when the component previously had no EPP config.
func (v *sharedValidation) validateEPPConfig(
	config *nvidiacomv1beta1.EPPConfig,
	oldConfig *nvidiacomv1beta1.EPPConfig,
	fldPath *field.Path,
) field.ErrorList {
	if v.runtimeVersionSource == runtimeVersionSourceV1Beta1 && apiequality.Semantic.DeepEqual(config, oldConfig) {
		return nil
	}

	allErrs := field.ErrorList{}
	if (config.ConfigMapRef == nil) == (config.Config == nil) {
		allErrs = append(allErrs, field.Forbidden(fldPath, "exactly one of configMapRef or config is required"))
	}
	if config.ConfigMapRef != nil && config.ConfigMapRef.Name == "" {
		allErrs = append(allErrs, field.Required(fldPath.Child("configMapRef", "name"), "is required"))
	}
	return allErrs
}

// validateTopologyConstraint validates constraint. constraint, specConstraint, and fldPath must not be nil.
// topologyInfo may be nil when live topology validation is not applicable.
func (v *sharedValidation) validateTopologyConstraint(
	constraint *nvidiacomv1beta1.TopologyConstraint,
	fldPath *field.Path,
	specConstraint *nvidiacomv1beta1.SpecTopologyConstraint,
	topologyInfo *clusterTopologyInfo,
) field.ErrorList {
	if topologyInfo == nil {
		return nil
	}

	packDomainPath := fldPath.Child("packDomain")
	componentIndex, exists := topologyInfo.domainIndex[string(constraint.PackDomain)]
	if !exists {
		return field.ErrorList{field.Invalid(
			packDomainPath,
			constraint.PackDomain,
			fmt.Sprintf("does not exist in ClusterTopology %q; available domains: %v", topologyInfo.name, topologyInfo.domains),
		)}
	}
	if specConstraint.PackDomain == "" {
		return nil
	}
	specIndex, exists := topologyInfo.domainIndex[string(specConstraint.PackDomain)]
	if exists && componentIndex < specIndex {
		return field.ErrorList{field.Invalid(
			packDomainPath,
			constraint.PackDomain,
			fmt.Sprintf("must be equal to or narrower than the deployment-level domain %q", specConstraint.PackDomain),
		)}
	}
	return nil
}

type experimentalSpecValidationOptions struct {
	failoverPath     *field.Path
	componentType    nvidiacomv1beta1.ComponentType
	resources        corev1.ResourceRequirements
	containers       []corev1.Container
	grovePathway     bool
	rolePodTemplates bool
}

// validateExperimentalSpec validates experimental. experimental, fldPath, and options.failoverPath must not be nil.
func (v *sharedValidation) validateExperimentalSpec(
	experimental *nvidiacomv1beta1.ExperimentalSpec,
	fldPath *field.Path,
	options experimentalSpecValidationOptions,
) field.ErrorList {
	allErrs := field.ErrorList{}
	if experimental.GPUMemoryService != nil && !options.rolePodTemplates {
		allErrs = append(allErrs, v.validateGPUMemoryServiceSpec(
			experimental.GPUMemoryService,
			fldPath.Child("gpuMemoryService"),
			options.componentType,
			options.resources,
			options.containers,
		)...)
	}
	if experimental.Failover != nil {
		// Role templates have no single component GPU allocation to validate.
		var resources *corev1.ResourceRequirements
		if !options.rolePodTemplates {
			resources = &options.resources
		}
		allErrs = append(allErrs, v.validateFailoverSpec(
			experimental.Failover,
			options.failoverPath,
			experimental.GPUMemoryService,
			options.componentType,
			resources,
		)...)
	}
	if experimental.Grove != nil {
		allErrs = append(allErrs, v.validateGroveSpec(
			experimental.Grove,
			fldPath.Child("grove"),
			options.grovePathway,
		)...)
	}
	if experimental.Checkpoint != nil {
		allErrs = append(allErrs, v.validateComponentCheckpointConfig(
			experimental.Checkpoint,
			fldPath.Child("checkpoint"),
			experimental.GPUMemoryService,
			options.componentType,
		)...)
	}

	for _, err := range checkpoint.ValidateCheckpointCompatibility(experimental) {
		allErrs = append(allErrs, field.Forbidden(
			fldPath.Child("checkpoint"),
			err.Error(),
		))
	}
	return allErrs
}

// validateGPUMemoryServiceSpec validates gpuMemoryService. gpuMemoryService and fldPath must not be nil.
func (v *sharedValidation) validateGPUMemoryServiceSpec(
	gpuMemoryService *nvidiacomv1beta1.GPUMemoryServiceSpec,
	fldPath *field.Path,
	componentType nvidiacomv1beta1.ComponentType,
	resources corev1.ResourceRequirements,
	containers []corev1.Container,
) field.ErrorList {
	allErrs := field.ErrorList{}

	// Restrict GMS to component types that own GPU-backed workloads.
	switch componentType {
	case nvidiacomv1beta1.ComponentTypeWorker,
		nvidiacomv1beta1.ComponentTypePrefill,
		nvidiacomv1beta1.ComponentTypeDecode:
	default:
		allErrs = append(allErrs, field.Forbidden(
			fldPath,
			"GPU memory service is only supported for worker, prefill, or decode components",
		))
	}

	// Require the main container to expose at least one GPU to GMS.
	gpuCount, err := dra.ExtractGPUCountFromResourceRequirements(resources)
	if err != nil || gpuCount < 1 {
		allErrs = append(allErrs, field.Forbidden(
			fldPath,
			"GPU memory service requires podTemplate.spec.containers[main].resources.limits.nvidia.com/gpu >= 1",
		))
	}

	// Skip container-client validation for the inter-pod topology.
	if effectiveGMSMode(gpuMemoryService.Mode) != nvidiacomv1beta1.GMSModeIntraPod {
		return allErrs
	}

	// Validate every GMS client reference at its indexed field path.
	seen := make(map[string]struct{}, len(gpuMemoryService.ExtraClientContainers))
	extraClientContainersPath := fldPath.Child("extraClientContainers")
	for i, name := range gpuMemoryService.ExtraClientContainers {
		clientPath := extraClientContainersPath.Index(i)
		if _, exists := seen[name]; exists {
			allErrs = append(allErrs, field.Duplicate(clientPath, name))
			continue
		}
		seen[name] = struct{}{}
		if !hasContainerNamed(containers, name) {
			allErrs = append(allErrs, field.Invalid(
				clientPath,
				name,
				"does not name a container in podTemplate.spec.containers",
			))
		}
	}

	return allErrs
}

// validateFailoverSpec validates failover. failover and fldPath must not be nil.
// gms may be nil. Nil resources means role templates have no single component
// GPU allocation; scalar, sibling-mode, and component-type checks still run.
func (v *sharedValidation) validateFailoverSpec(
	failover *nvidiacomv1beta1.FailoverSpec,
	fldPath *field.Path,
	gms *nvidiacomv1beta1.GPUMemoryServiceSpec,
	componentType nvidiacomv1beta1.ComponentType,
	resources *corev1.ResourceRequirements,
) field.ErrorList {
	allErrs := field.ErrorList{}
	failoverMode := effectiveGMSMode(failover.Mode)
	if gms == nil {
		allErrs = append(allErrs, field.Forbidden(
			fldPath,
			fmt.Sprintf("gpuMemoryService is required when failover mode is %q", failoverMode),
		))
	} else if effectiveGMSMode(gms.Mode) != failoverMode {
		allErrs = append(allErrs, field.Invalid(
			fldPath.Child("mode"),
			failover.Mode,
			fmt.Sprintf("must match gpuMemoryService.mode %q", gms.Mode),
		))
	}

	if failoverMode == nvidiacomv1beta1.GMSModeIntraPod && failover.NumShadows > 1 {
		allErrs = append(allErrs, field.Invalid(
			fldPath.Child("numShadows"),
			failover.NumShadows,
			`is invalid for mode="intraPod": intraPod uses a fixed 1 primary + 1 shadow sidecar; use failover.mode="interPod" to configure numShadows`,
		))
	}

	if failoverMode == nvidiacomv1beta1.GMSModeInterPod {
		if resources != nil {
			gpuCount, err := dra.ExtractGPUCountFromResourceRequirements(*resources)
			if err != nil {
				allErrs = append(allErrs, field.Forbidden(
					fldPath,
					fmt.Sprintf("failed to read main-container GPU limit: %v", err),
				))
			} else if gpuCount < 1 {
				allErrs = append(allErrs, field.Forbidden(
					fldPath,
					"GMS failover requires at least 1 GPU in podTemplate.spec.containers[main].resources.limits.nvidia.com/gpu",
				))
			}
		}

		switch componentType {
		case nvidiacomv1beta1.ComponentTypeEPP,
			nvidiacomv1beta1.ComponentTypeFrontend,
			nvidiacomv1beta1.ComponentTypePlanner:
			allErrs = append(allErrs, field.Forbidden(
				fldPath,
				fmt.Sprintf("GMS failover is not supported for component type %q", componentType),
			))
		}
	}
	return allErrs
}

// validateGroveSpec validates grove. grove and fldPath must not be nil.
// grovePathway is supplied by the owning resource.
func (v *sharedValidation) validateGroveSpec(
	grove *nvidiacomv1beta1.GroveSpec,
	fldPath *field.Path,
	grovePathway bool,
) field.ErrorList {
	if k8sptr.Deref(grove.ForceScalingGroup, false) && !grovePathway {
		return field.ErrorList{field.Forbidden(
			fldPath.Child("forceScalingGroup"),
			"is currently supported only for Grove-backed DynamoGraphDeployment components",
		)}
	}
	return nil
}

// validateComponentCheckpointConfig validates checkpoint. checkpoint and fldPath must not be nil.
// gms may be nil because checkpoint validates that sibling relationship.
func (v *sharedValidation) validateComponentCheckpointConfig(
	checkpointConfig *nvidiacomv1beta1.ComponentCheckpointConfig,
	fldPath *field.Path,
	gms *nvidiacomv1beta1.GPUMemoryServiceSpec,
	componentType nvidiacomv1beta1.ComponentType,
) field.ErrorList {
	var allErrs field.ErrorList
	if checkpointConfig.Enabled && !features.MustGateFrom(v.ctx).Enabled(features.Checkpoint) {
		allErrs = append(allErrs, field.Forbidden(fldPath, "checkpoint functionality is disabled in the operator configuration"))
	}
	if checkpointConfig.Enabled && componentType == "" {
		allErrs = append(allErrs, field.Forbidden(
			fldPath,
			"checkpoint functionality requires component type to be explicitly set to worker, prefill, or decode",
		))
	} else if checkpointConfig.Enabled &&
		!dynamo.IsWorkerComponent(string(componentType)) {
		allErrs = append(allErrs, field.Forbidden(
			fldPath,
			"checkpoint functionality is supported only for worker, prefill, and decode components",
		))
	}
	if checkpointConfig.Job == nil {
		return allErrs
	}
	return append(allErrs, v.validateComponentCheckpointJobConfig(checkpointConfig.Job, fldPath.Child("job"), gms)...)
}

// validateComponentCheckpointJobConfig validates job. job and fldPath must not be nil.
// gms may be nil because the job validates that sibling relationship.
func (v *sharedValidation) validateComponentCheckpointJobConfig(
	job *nvidiacomv1beta1.ComponentCheckpointJobConfig,
	fldPath *field.Path,
	gms *nvidiacomv1beta1.GPUMemoryServiceSpec,
) field.ErrorList {
	if len(job.GMSClientContainers) == 0 {
		return nil
	}
	if gms == nil {
		return field.ErrorList{field.Forbidden(
			fldPath.Child("gmsClientContainers"),
			"requires gpuMemoryService to be set",
		)}
	}
	if effectiveGMSMode(gms.Mode) == nvidiacomv1beta1.GMSModeInterPod {
		return field.ErrorList{field.Forbidden(
			fldPath.Child("gmsClientContainers"),
			"is only supported with gpuMemoryService.mode=IntraPod",
		)}
	}
	return nil
}

// validateDynamoComponentDeploymentSharedSpecUpdate validates a component update.
// newComponent, oldComponent, fldPath, and sourcePath must not be nil; ownerKind.Kind must not be empty.
// Converted component values own all shared update rules; sourcePath selects diagnostics only.
//
//nolint:gocyclo // Update validation reports the combined upstream and LPX contracts in one pass.
func (v *sharedValidation) validateDynamoComponentDeploymentSharedSpecUpdate(
	newComponent *nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec,
	oldComponent *nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec,
	fldPath *field.Path,
	sourcePath *field.Path,
	canModifyReplicas bool,
	ownerKind schema.GroupKind,
) field.ErrorList {
	allErrs := field.ErrorList{}

	// Keep an existing component-level provider identity stable across updates.
	if newComponent.ProviderOverride != nil && oldComponent.ProviderOverride != nil {
		allErrs = append(allErrs, validateProviderOverrideUpdate(
			newComponent.ProviderOverride,
			oldComponent.ProviderOverride,
			fldPath.Child("providerOverride"),
		)...)
	}

	// Preserve the immutable effective minimum while allowing an explicit API-form migration.
	oldHasMinimum := oldComponent.MinAvailable != nil
	if oldComponent.ProviderOverride != nil {
		_, nativeMinimum := provideroverride.GroveMinAvailable(oldComponent.ProviderOverride.Value.Raw)
		oldHasMinimum = oldHasMinimum || nativeMinimum
	}
	newMinimum := provideroverride.EffectiveGroveMinAvailable(newComponent)
	if (oldHasMinimum || ownerKind.Kind == nvidiacomv1beta1.DynamoGraphDeploymentGVK.Kind) && newMinimum != provideroverride.EffectiveGroveMinAvailable(oldComponent) {
		minimumPath := fldPath.Child("minAvailable")
		if newComponent.MinAvailable == nil && (newComponent.ProviderOverride != nil || oldComponent.ProviderOverride != nil) {
			minimumPath = groveNativeMinimumPath(newComponent, fldPath)
		}
		allErrs = append(allErrs, field.Invalid(minimumPath, newMinimum, "minAvailable is immutable after creation"))
	}

	// Keep the component's multinode shape stable across updates. Permit
	// removing a legacy multinode value from an unsupported component type.
	if newComponent.IsMultinode() != oldComponent.IsMultinode() {
		if !removesUnsupportedMultinode(newComponent, oldComponent) {
			allErrs = append(allErrs, field.Invalid(
				fldPath.Child("multinode"),
				newComponent.Multinode,
				"cannot change node topology between single-node and multi-node after creation",
			))
		}
	} else {
		if !hasUnsupportedMultinode(newComponent) &&
			newComponent.Multinode != nil && oldComponent.Multinode != nil &&
			newComponent.Multinode.NodeCount != oldComponent.Multinode.NodeCount {
			allErrs = append(allErrs, field.Invalid(
				fldPath.Child("multinode", "nodeCount"),
				newComponent.Multinode.NodeCount,
				apivalidation.FieldImmutableErrorMsg,
			))
		}
		if !newComponent.IsLPX() && !oldComponent.IsLPX() {
			allErrs = append(allErrs, validateComponentRolesUpdate(
				newComponent,
				oldComponent,
				fldPath.Child("roles"),
			)...)
		}
	}

	if newComponent.IsLPX() != oldComponent.IsLPX() {
		allErrs = append(allErrs, field.Invalid(
			fldPath.Child("type"),
			newComponent.ComponentType,
			"cannot change node topology between LPX and non-LPX after creation",
		))
	}

	// Protect replica ownership when a scaling adapter is present in either state.
	if (newComponent.ScalingAdapter != nil || oldComponent.ScalingAdapter != nil) && !canModifyReplicas &&
		k8sptr.Deref(newComponent.Replicas, int32(1)) != k8sptr.Deref(oldComponent.Replicas, int32(1)) {
		allErrs = append(allErrs, field.Forbidden(
			fldPath.Child("replicas"),
			"cannot be modified directly when scaling adapter is enabled; scale or update the related DynamoGraphDeploymentScalingAdapter instead",
		))
	}

	topologyPath := fldPath.Child("topologyConstraint")
	if newComponent.TopologyConstraint != nil {
		allErrs = append(allErrs, v.validateTopologyConstraintUpdate(
			newComponent.TopologyConstraint,
			oldComponent.TopologyConstraint,
			topologyPath,
			ownerKind,
		)...)
	} else if oldComponent.TopologyConstraint != nil {
		allErrs = append(allErrs, field.Invalid(
			topologyPath,
			newComponent.TopologyConstraint,
			fmt.Sprintf("is immutable and cannot be added, removed, or changed after creation; delete and recreate the %s to change topology constraints", ownerKind.Kind),
		))
	}

	if newComponent.Experimental != nil {
		allErrs = append(allErrs, v.validateExperimentalSpecUpdate(
			newComponent.Experimental,
			oldComponent.Experimental,
			fldPath.Child("experimental"),
			ownerKind,
		)...)
	} else if oldComponent.Experimental != nil {
		oldGMS := gpuMemoryServiceForExperimental(oldComponent.Experimental)
		if isInterPodGMS(oldGMS) {
			allErrs = append(allErrs, field.Invalid(
				fldPath.Child("experimental", "gpuMemoryService", "mode"),
				nil,
				fmt.Sprintf("the inter-pod GMS layout cannot be toggled after creation; delete and recreate the %s", ownerKind.Kind),
			))
		}
		oldFailover := failoverForExperimental(oldComponent.Experimental)
		if isInterPodFailover(oldFailover) {
			allErrs = append(allErrs, field.Invalid(
				fldPath.Child("experimental", "failover"),
				nil,
				fmt.Sprintf("inter-pod GMS failover cannot be toggled after creation; delete and recreate the %s", ownerKind.Kind),
			))
		}
		if forceScalingGroupFor(oldComponent.Experimental) {
			allErrs = append(allErrs, field.Invalid(
				fldPath.Child("experimental", "grove", "forceScalingGroup"),
				nil,
				fmt.Sprintf("cannot be toggled after creation; delete and recreate the %s to change it", ownerKind.Kind),
			))
		}
	}

	// Ratchet the complete converted inputs, including normalized component types.
	if !newComponent.IsLPX() {
		newImage, imagePath := runtimeVersionImageAndPath(newComponent, sourcePath, v.runtimeVersionSource)
		oldImage, _ := runtimeVersionImageAndPath(oldComponent, sourcePath, v.runtimeVersionSource)
		overrideChanged := newComponent.RuntimeVersionOverride != oldComponent.RuntimeVersionOverride

		if dynamo.HasRolePodTemplates(newComponent) {
			allErrs = append(allErrs, v.validateRolePodTemplateRuntimeVersionUpdate(
				newComponent,
				oldComponent,
				sourcePath,
			)...)
		} else if newImage == "" && oldImage != "" {
			allErrs = append(allErrs, field.Required(imagePath, "is required"))
		} else if !v.toleratesMissingRuntimeVersionOverride(string(newComponent.ComponentType)) &&
			runtimeVersionOverrideRequired(newImage, newComponent.RuntimeVersionOverride) &&
			(newImage != oldImage || overrideChanged || newComponent.ComponentType != oldComponent.ComponentType) {
			allErrs = append(allErrs, field.Required(
				sourcePath.Child("runtimeVersionOverride"),
				runtimeVersionOverrideRequiredMessage,
			))
		}

		if err := eppRuntimeCompatibilityUpdateError(
			eppRuntimeContractV1Beta1(newComponent, newImage),
			eppRuntimeContractV1Beta1(oldComponent, oldImage),
			apiequality.Semantic.DeepEqual(newComponent.EPPConfig, oldComponent.EPPConfig),
			sourcePath.Child("eppConfig"),
		); err != nil {
			allErrs = append(allErrs, err)
		}
	}
	return allErrs
}

func (v *sharedValidation) validateRolePodTemplateRuntimeVersionUpdate(
	newComponent *nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec,
	oldComponent *nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec,
	fldPath *field.Path,
) field.ErrorList {
	if v.toleratesMissingRuntimeVersionOverride(string(newComponent.ComponentType)) || newComponent.RuntimeVersionOverride != "" {
		return nil
	}

	oldImages := make(map[string]string, len(oldComponent.Roles))
	for i := range oldComponent.Roles {
		oldImages[oldComponent.Roles[i].Name] = rolePodTemplateRuntimeImage(&oldComponent.Roles[i], dynamo.GetComponentDynamoSidecar(oldComponent) != nil)
	}
	for i := range newComponent.Roles {
		role := &newComponent.Roles[i]
		newImage := rolePodTemplateRuntimeImage(role, dynamo.GetComponentDynamoSidecar(newComponent) != nil)
		if newImage != "" && runtimeVersionOverrideRequired(newImage, newComponent.RuntimeVersionOverride) &&
			(newImage != oldImages[role.Name] || newComponent.RuntimeVersionOverride != oldComponent.RuntimeVersionOverride ||
				newComponent.ComponentType != oldComponent.ComponentType) {
			return field.ErrorList{field.Required(
				fldPath.Child("runtimeVersionOverride"),
				runtimeVersionOverrideRequiredMessage,
			)}
		}
	}
	return nil
}

func rolePodTemplateRuntimeImage(role *nvidiacomv1beta1.ComponentRoleSpec, sidecarMode bool) string {
	if role == nil || role.PodTemplate == nil {
		return ""
	}
	if sidecarMode {
		for _, container := range role.PodTemplate.Spec.InitContainers {
			if container.Name == consts.RuntimeContainerName {
				return container.Image
			}
		}
		return ""
	}
	index := mainContainerIndex(role.PodTemplate.Spec.Containers)
	if index < 0 {
		return ""
	}
	return role.PodTemplate.Spec.Containers[index].Image
}

func (v *sharedValidation) validateRolePodTemplateRuntimeVersion(
	component *nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec,
	fldPath *field.Path,
) field.ErrorList {
	if v.toleratesMissingRuntimeVersionOverride(string(component.ComponentType)) || component.RuntimeVersionOverride != "" {
		return nil
	}
	for i := range component.Roles {
		image := rolePodTemplateRuntimeImage(&component.Roles[i], dynamo.GetComponentDynamoSidecar(component) != nil)
		if image != "" && runtimeVersionOverrideRequired(image, component.RuntimeVersionOverride) {
			return field.ErrorList{field.Required(
				fldPath.Child("runtimeVersionOverride"),
				runtimeVersionOverrideRequiredMessage,
			)}
		}
	}
	return nil
}

// validateComponentRolesUpdate permits equivalent role-mode migrations and
// otherwise keeps explicit role names stable. Inputs must not be nil.
func validateComponentRolesUpdate(
	newComponent *nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec,
	oldComponent *nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec,
	fldPath *field.Path,
) field.ErrorList {
	// Permit implicit/explicit migrations with the same role cardinality.
	// Role PodTemplates may be introduced in the same update and create a
	// component rollout; provider identity changes remain separate.
	if (newComponent.Roles == nil) != (oldComponent.Roles == nil) {
		explicitComponent := newComponent
		implicitComponent := oldComponent
		if explicitComponent.Roles == nil {
			explicitComponent, implicitComponent = implicitComponent, explicitComponent
		}
		if explicitComponent.Multinode != nil && implicitComponent.Multinode != nil {
			roleShape := explicitComponent.DeepCopy()
			for i := range roleShape.Roles {
				roleShape.Roles[i].PodTemplate = nil
			}
			if dynamo.ExplicitMultinodeRolesMatchImplicit(roleShape) {
				return nil
			}
		}
		return field.ErrorList{field.Forbidden(
			fldPath,
			"cannot switch between implicit and explicit roles while changing the resolved role model; make the equivalent role structure explicit first",
		)}
	}

	// Match role-level provider identity by semantic name rather than list order.
	allErrs := field.ErrorList{}
	newRoles := newComponent.Roles
	oldRoles := oldComponent.Roles
	oldByName := make(map[string]*nvidiacomv1beta1.ComponentRoleSpec, len(oldRoles))
	for i := range oldRoles {
		oldByName[oldRoles[i].Name] = &oldRoles[i]
	}
	newNames := make(map[string]struct{}, len(newRoles))
	for i := range newRoles {
		newRole := &newRoles[i]
		newNames[newRole.Name] = struct{}{}
		oldRole, exists := oldByName[newRole.Name]
		if !exists {
			continue
		}
		allErrs = append(allErrs, validateComponentRoleSpecUpdate(
			newRole,
			oldRole,
			fldPath.Index(i),
		)...)
	}
	if len(newNames) != len(oldByName) {
		allErrs = append(allErrs, field.Forbidden(fldPath, "role names are immutable after creation"))
		return allErrs
	}
	for name := range oldByName {
		if _, exists := newNames[name]; !exists {
			allErrs = append(allErrs, field.Forbidden(fldPath, "role names are immutable after creation"))
			break
		}
	}
	return allErrs
}

// validateComponentRoleSpecUpdate validates a role update. newRole, oldRole,
// and fldPath must not be nil; either optional provider override may be nil.
func validateComponentRoleSpecUpdate(
	newRole *nvidiacomv1beta1.ComponentRoleSpec,
	oldRole *nvidiacomv1beta1.ComponentRoleSpec,
	fldPath *field.Path,
) field.ErrorList {
	if newRole.ProviderOverride == nil || oldRole.ProviderOverride == nil {
		return nil
	}

	// Keep an existing role-level provider identity stable across updates.
	return validateProviderOverrideUpdate(
		newRole.ProviderOverride,
		oldRole.ProviderOverride,
		fldPath.Child("providerOverride"),
	)
}

// validateProviderOverrideUpdate validates an override update. newOverride, oldOverride, and fldPath must not be nil.
func validateProviderOverrideUpdate(
	newOverride *nvidiacomv1beta1.ProviderOverride,
	oldOverride *nvidiacomv1beta1.ProviderOverride,
	fldPath *field.Path,
) field.ErrorList {
	allErrs := field.ErrorList{}

	// Keep the persisted provider schema version immutable.
	if newOverride.APIVersion != oldOverride.APIVersion {
		allErrs = append(allErrs, field.Invalid(
			fldPath.Child("apiVersion"),
			newOverride.APIVersion,
			apivalidation.FieldImmutableErrorMsg,
		))
	}

	// Keep the persisted lowering target immutable.
	if newOverride.Target != oldOverride.Target {
		allErrs = append(allErrs, field.Invalid(
			fldPath.Child("target"),
			newOverride.Target,
			apivalidation.FieldImmutableErrorMsg,
		))
	}
	return allErrs
}

// validateTopologyConstraintUpdate validates a topology constraint update.
// newConstraint and fldPath must not be nil; oldConstraint may be nil for an addition and ownerKind.Kind must not be empty.
func (v *sharedValidation) validateTopologyConstraintUpdate(
	newConstraint *nvidiacomv1beta1.TopologyConstraint,
	oldConstraint *nvidiacomv1beta1.TopologyConstraint,
	fldPath *field.Path,
	ownerKind schema.GroupKind,
) field.ErrorList {
	if oldConstraint != nil && newConstraint.PackDomain == oldConstraint.PackDomain {
		return nil
	}
	return field.ErrorList{field.Invalid(
		fldPath,
		newConstraint,
		fmt.Sprintf("is immutable and cannot be added, removed, or changed after creation; delete and recreate the %s to change topology constraints", ownerKind.Kind),
	)}
}

// validateExperimentalSpecUpdate validates an experimental spec update.
// newExperimental and fldPath must not be nil; oldExperimental may be nil for an addition and ownerKind.Kind must not be empty.
func (v *sharedValidation) validateExperimentalSpecUpdate(
	newExperimental *nvidiacomv1beta1.ExperimentalSpec,
	oldExperimental *nvidiacomv1beta1.ExperimentalSpec,
	fldPath *field.Path,
	ownerKind schema.GroupKind,
) field.ErrorList {
	allErrs := field.ErrorList{}
	newGMS := newExperimental.GPUMemoryService
	oldGMS := gpuMemoryServiceForExperimental(oldExperimental)
	if isInterPodGMS(newGMS) != isInterPodGMS(oldGMS) {
		allErrs = append(allErrs, field.Invalid(
			fldPath.Child("gpuMemoryService", "mode"),
			k8sptr.Deref(newGMS, nvidiacomv1beta1.GPUMemoryServiceSpec{}).Mode,
			fmt.Sprintf("the inter-pod GMS layout cannot be toggled after creation; delete and recreate the %s", ownerKind.Kind),
		))
	}

	newFailover := newExperimental.Failover
	oldFailover := failoverForExperimental(oldExperimental)
	if isInterPodFailover(newFailover) != isInterPodFailover(oldFailover) {
		allErrs = append(allErrs, field.Invalid(
			fldPath.Child("failover"),
			newFailover,
			fmt.Sprintf("inter-pod GMS failover cannot be toggled after creation; delete and recreate the %s", ownerKind.Kind),
		))
	}
	if isInterPodFailover(newFailover) && isInterPodFailover(oldFailover) &&
		effectiveNumShadows(newFailover) != effectiveNumShadows(oldFailover) {
		allErrs = append(allErrs, field.Invalid(
			fldPath.Child("failover", "numShadows"),
			newFailover.NumShadows,
			fmt.Sprintf("is immutable for inter-pod GMS failover; delete and recreate the %s to change it", ownerKind.Kind),
		))
	}

	oldGrove := groveForExperimental(oldExperimental)
	if newExperimental.Grove != nil {
		allErrs = append(allErrs, v.validateGroveSpecUpdate(
			newExperimental.Grove,
			oldGrove,
			fldPath.Child("grove"),
			ownerKind,
		)...)
	} else if oldGrove != nil && k8sptr.Deref(oldGrove.ForceScalingGroup, false) {
		allErrs = append(allErrs, field.Invalid(
			fldPath.Child("grove", "forceScalingGroup"),
			nil,
			fmt.Sprintf("cannot be toggled after creation; delete and recreate the %s to change it", ownerKind.Kind),
		))
	}
	return allErrs
}

// validateGroveSpecUpdate validates a grove update. newGrove and fldPath must
// not be nil; oldGrove may be nil for an addition. false and omitted both
// mean automatic selection, so only the effective opt-in is immutable.
func (v *sharedValidation) validateGroveSpecUpdate(
	newGrove *nvidiacomv1beta1.GroveSpec,
	oldGrove *nvidiacomv1beta1.GroveSpec,
	fldPath *field.Path,
	ownerKind schema.GroupKind,
) field.ErrorList {
	oldForced := oldGrove != nil && k8sptr.Deref(oldGrove.ForceScalingGroup, false)
	newForced := k8sptr.Deref(newGrove.ForceScalingGroup, false)
	if newForced == oldForced {
		return nil
	}
	return field.ErrorList{field.Invalid(
		fldPath.Child("forceScalingGroup"),
		newForced,
		fmt.Sprintf("cannot be toggled after creation; delete and recreate the %s to change it", ownerKind.Kind),
	)}
}

// validateObjectMeta checks creation provenance, preserving unchanged legacy DCD origins.
// objectMeta and fldPath are non-nil. A nil oldObjectMeta disables legacy-value ratcheting.
func (v *sharedValidation) validateObjectMeta(objectMeta, oldObjectMeta *metav1.ObjectMeta, fldPath *field.Path) field.ErrorList {
	var allErrs field.ErrorList
	annotationsPath := fldPath.Child("annotations")
	var oldOrigin string
	var hasOldOrigin bool
	if oldObjectMeta != nil {
		oldOrigin, hasOldOrigin = oldObjectMeta.Annotations[consts.KubeAnnotationDynamoOperatorOriginVersion]
	}
	if value, exists := objectMeta.Annotations[consts.KubeAnnotationDynamoOperatorOriginVersion]; exists && (!hasOldOrigin || value != oldOrigin) {
		if _, err := semver.NewVersion(value); err != nil {
			allErrs = append(allErrs, field.Invalid(
				annotationsPath.Key(consts.KubeAnnotationDynamoOperatorOriginVersion),
				value,
				"must be valid semver",
			))
		}
	}
	return allErrs
}

// validateObjectMetaUpdate preserves creation provenance, including legacy absence.
// newObjectMeta, oldObjectMeta, and fldPath are non-nil.
func (v *sharedValidation) validateObjectMetaUpdate(newObjectMeta, oldObjectMeta *metav1.ObjectMeta, fldPath *field.Path) field.ErrorList {
	var allErrs field.ErrorList
	annotationsPath := fldPath.Child("annotations")
	newOrigin, newOriginExists := newObjectMeta.Annotations[consts.KubeAnnotationDynamoOperatorOriginVersion]
	oldOrigin, oldOriginExists := oldObjectMeta.Annotations[consts.KubeAnnotationDynamoOperatorOriginVersion]
	if newOriginExists != oldOriginExists || newOrigin != oldOrigin {
		var invalidValue any
		if newOriginExists {
			invalidValue = newOrigin
		}
		allErrs = append(allErrs, field.Invalid(
			annotationsPath.Key(consts.KubeAnnotationDynamoOperatorOriginVersion),
			invalidValue,
			apivalidation.FieldImmutableErrorMsg,
		))
	}

	return allErrs
}
