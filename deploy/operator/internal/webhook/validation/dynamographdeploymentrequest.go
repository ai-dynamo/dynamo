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
	"encoding/json"
	"fmt"
	"sort"

	nvidiacomv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1alpha1"
	nvidiacomv1beta1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dgdoverride"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/features"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/runtimeversion"
	internalwebhook "github.com/ai-dynamo/dynamo/deploy/operator/internal/webhook"
	apiequality "k8s.io/apimachinery/pkg/api/equality"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	k8sruntime "k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/util/validation/field"
	"sigs.k8s.io/controller-runtime/pkg/webhook/admission"
)

// DynamoGraphDeploymentRequestValidator validates v1beta1 DynamoGraphDeploymentRequest resources.
type DynamoGraphDeploymentRequestValidator struct {
	// operatorVersion is the running operator's version, used to gate profiler-image
	// capabilities. An empty or unparseable version skips those gates.
	operatorVersion string
}

// NewDynamoGraphDeploymentRequestValidator creates a DynamoGraphDeploymentRequest validator.
func NewDynamoGraphDeploymentRequestValidator(operatorVersion string) *DynamoGraphDeploymentRequestValidator {
	return &DynamoGraphDeploymentRequestValidator{operatorVersion: operatorVersion}
}

// dynamoGraphDeploymentRequestValidation carries DGDR-specific request state.
// API values, paths, and accumulated errors remain explicit validator arguments.
type dynamoGraphDeploymentRequestValidation struct {
	sharedValidation
	// requestVersion is the API version the client used, resolved once from the admission
	// request. Every object delivered to the webhook is a converted v1beta1 object;
	// spec.v1beta2 says which represented spec it carries.
	requestVersion string
	// operatorVersion gates profiler-image capabilities that require matching profiler support.
	// Empty or unparseable values skip those gates.
	operatorVersion string
}

// Validate performs stateless validation on request. ctx must carry the admission request and
// request must not be nil.
func (v *DynamoGraphDeploymentRequestValidator) Validate(
	ctx context.Context,
	request *nvidiacomv1beta1.DynamoGraphDeploymentRequest,
) (admission.Warnings, error) {
	req, err := admission.RequestFromContext(ctx)
	if err != nil {
		return nil, fmt.Errorf("get admission request: %w", err)
	}
	validation := &dynamoGraphDeploymentRequestValidation{
		requestVersion:  internalwebhook.RequestedVersion(req),
		operatorVersion: v.operatorVersion,
	}
	validation.ctx = ctx
	allErrs := validation.validateDynamoGraphDeploymentRequest(request)
	return validation.warnings, invalidDynamoGraphDeploymentRequestError(request, allErrs)
}

// ValidateUpdate validates newRequest against oldRequest. ctx must carry the admission request;
// oldRequest and newRequest must not be nil.
func (v *DynamoGraphDeploymentRequestValidator) ValidateUpdate(
	ctx context.Context,
	oldRequest *nvidiacomv1beta1.DynamoGraphDeploymentRequest,
	newRequest *nvidiacomv1beta1.DynamoGraphDeploymentRequest,
) (admission.Warnings, error) {
	req, err := admission.RequestFromContext(ctx)
	if err != nil {
		return nil, fmt.Errorf("get admission request: %w", err)
	}
	validation := &dynamoGraphDeploymentRequestValidation{
		requestVersion:  internalwebhook.RequestedVersion(req),
		operatorVersion: v.operatorVersion,
	}
	validation.ctx = ctx
	allErrs := validation.validateDynamoGraphDeploymentRequestUpdate(newRequest, oldRequest)
	validation.warnDeprecatedDGDOverrideTargets(&newRequest.Spec)
	validation.warnDeprecatedGPUSKU(&newRequest.Spec)
	return validation.warnings, invalidDynamoGraphDeploymentRequestError(newRequest, allErrs)
}

// validateDynamoGraphDeploymentRequest validates request. request must not be nil.
func (v *dynamoGraphDeploymentRequestValidation) validateDynamoGraphDeploymentRequest(
	request *nvidiacomv1beta1.DynamoGraphDeploymentRequest,
) field.ErrorList {
	return v.validateDynamoGraphDeploymentRequestSpec(&request.Spec, field.NewPath("spec"))
}

// validateDynamoGraphDeploymentRequestSpec validates spec. spec and fldPath must not be nil.
func (v *dynamoGraphDeploymentRequestValidation) validateDynamoGraphDeploymentRequestSpec(
	spec *nvidiacomv1beta1.DynamoGraphDeploymentRequestSpec,
	fldPath *field.Path,
) field.ErrorList {
	// The requested API version decides what spec.v1beta2 means. A spec that only conversion
	// may produce is rejected on CREATE.
	if v.requestVersion == internalwebhook.VersionV1Beta2 && spec.V1Beta2 == nil {
		// A hub/v1beta1 representation was submitted through v1beta2.
		return foreignCreateErrors(fldPath, false)
	}
	if v.requestVersion != internalwebhook.VersionV1Beta2 && spec.V1Beta2 != nil {
		// A v1beta2 carrier was submitted through v1alpha1 or v1beta1.
		return foreignCreateErrors(fldPath, true)
	}
	// A v1beta2 Request reaches this webhook as a v1beta1 object carrying spec.v1beta2;
	// the v1beta1 rules below do not apply to it.
	if spec.V1Beta2 != nil {
		typedSpec, err := decodeDynamoGraphDeploymentRequestSpecV1beta2(spec.V1Beta2)
		if err != nil {
			return field.ErrorList{field.Invalid(fldPath.Child("v1beta2"), "<redacted>", "must be a valid v1beta2 spec: "+err.Error())}
		}
		return v.validateDynamoGraphDeploymentRequestSpecV1beta2(typedSpec, field.NewPath("spec"))
	}

	allErrs := field.ErrorList{}

	if !features.MustGateFrom(v.ctx).Enabled(features.GPUDiscovery) && !hasManualDGDRHardware(spec.Hardware) {
		allErrs = append(allErrs, field.Required(
			fldPath.Child("hardware"),
			"GPU hardware configuration is required when GPU discovery is disabled",
		))
	}

	if spec.SearchStrategy == nvidiacomv1beta1.SearchStrategyThorough &&
		spec.Backend == nvidiacomv1beta1.BackendTypeAuto {
		allErrs = append(allErrs, field.Invalid(
			fldPath.Child("searchStrategy"),
			spec.SearchStrategy,
			fmt.Sprintf("is incompatible with spec.backend %q; set spec.backend to a specific backend (sglang, trtllm, or vllm)", spec.Backend),
		))
	}

	if dgdrRuntimeVersionOverrideRequired(spec) {
		allErrs = append(allErrs, field.Required(
			fldPath.Child("runtimeVersionOverride"),
			"is required when spec.image has no parseable semantic-version tag",
		))
	}

	if spec.Overrides != nil {
		allErrs = append(allErrs, v.validateOverridesSpec(spec.Overrides, spec.Image, spec.RuntimeVersionOverride, fldPath.Child("overrides"))...)
	}

	v.warnDeprecatedDGDOverrideTargets(spec)
	v.warnDeprecatedGPUSKU(spec)

	return allErrs
}

func (v *dynamoGraphDeploymentRequestValidation) validateOverridesSpec(
	overrides *nvidiacomv1beta1.OverridesSpec,
	profilerImage, runtimeVersionOverride string,
	fldPath *field.Path,
) field.ErrorList {
	if !overrides.OmitHuggingFaceTokenSecretRefs {
		return nil
	}
	operatorVersion, err := runtimeversion.Parse(v.operatorVersion)
	if err != nil {
		return nil
	}
	effectiveImage := dgdrEffectiveProfilerImage(overrides, profilerImage)
	profilerVersion, err := dgdrProfilerDynamoVersion(effectiveImage, runtimeVersionOverride)
	if err != nil {
		return field.ErrorList{field.Invalid(
			fldPath.Child("omitHuggingFaceTokenSecretRefs"),
			effectiveImage,
			fmt.Sprintf("requires a profiler image with a parseable semantic-version tag, or spec.runtimeVersionOverride, to verify profiler support: %v", err),
		)}
	}
	if profilerVersion.Compare(operatorVersion) < 0 {
		return field.ErrorList{field.Invalid(
			fldPath.Child("omitHuggingFaceTokenSecretRefs"),
			effectiveImage,
			fmt.Sprintf("requires a profiler image with Dynamo version %s or newer; image resolves to version %s", operatorVersion, profilerVersion),
		)}
	}
	return nil
}

func (v *dynamoGraphDeploymentRequestValidation) warnDeprecatedGPUSKU(
	spec *nvidiacomv1beta1.DynamoGraphDeploymentRequestSpec,
) {
	//nolint:staticcheck // SA1019: Admission must warn when the deprecated value is used.
	if spec.Hardware == nil || spec.Hardware.GPUSKU != nvidiacomv1beta1.GPUSKUTypeGB200SXM {
		return
	}

	v.warn(`spec.hardware.gpuSku: "gb200_sxm" is deprecated; use "gb200". The legacy value will be removed in a future release`)
}

func (v *dynamoGraphDeploymentRequestValidation) warnDeprecatedDGDOverrideTargets(
	spec *nvidiacomv1beta1.DynamoGraphDeploymentRequestSpec,
) {
	if spec.Overrides == nil || spec.Overrides.DGD == nil {
		return
	}

	override, ok := rawExtensionToUnstructured(spec.Overrides.DGD)
	if !ok {
		return
	}

	type deprecatedTarget struct {
		name            string
		path            string
		replacementHint string
	}
	deprecated := make([]deprecatedTarget, 0)
	switch override.GetAPIVersion() {
	case nvidiacomv1alpha1.GroupVersion.String():
		services, _, err := unstructured.NestedMap(override.Object, "spec", "services")
		if err != nil {
			return
		}
		for name := range services {
			replacementHint, found := dgdoverride.DeprecatedDGDOverrideTargetReplacementHint(name)
			if found {
				deprecated = append(deprecated, deprecatedTarget{
					name:            name,
					path:            "spec.overrides.dgd.spec.services." + name,
					replacementHint: replacementHint,
				})
			}
		}
	case nvidiacomv1beta1.GroupVersion.String():
		components, _, err := unstructured.NestedSlice(override.Object, "spec", "components")
		if err != nil {
			return
		}
		for _, value := range components {
			component, ok := value.(map[string]any)
			if !ok {
				continue
			}
			name, _ := component["name"].(string)
			replacementHint, found := dgdoverride.DeprecatedDGDOverrideTargetReplacementHint(name)
			if found {
				deprecated = append(deprecated, deprecatedTarget{
					name:            name,
					path:            fmt.Sprintf("spec.overrides.dgd.spec.components[name=%s]", name),
					replacementHint: replacementHint,
				})
			}
		}
	default:
		return
	}

	sort.Slice(deprecated, func(i, j int) bool {
		return deprecated[i].path < deprecated[j].path
	})
	for _, item := range deprecated {
		v.warn(fmt.Sprintf(
			"%s: override target %q is deprecated; use %s. Legacy-name translation will be removed in a future release",
			item.path,
			item.name,
			item.replacementHint,
		))
	}
}

func rawExtensionToUnstructured(extension *k8sruntime.RawExtension) (*unstructured.Unstructured, bool) {
	if len(extension.Raw) > 0 {
		object := map[string]any{}
		if err := json.Unmarshal(extension.Raw, &object); err != nil {
			return nil, false
		}
		return &unstructured.Unstructured{Object: object}, true
	}
	if extension.Object == nil {
		return nil, false
	}
	object, err := k8sruntime.DefaultUnstructuredConverter.ToUnstructured(extension.Object)
	if err != nil {
		return nil, false
	}
	return &unstructured.Unstructured{Object: object}, true
}

// validateDynamoGraphDeploymentRequestUpdate validates an update. newRequest and oldRequest must not be nil.
func (v *dynamoGraphDeploymentRequestValidation) validateDynamoGraphDeploymentRequestUpdate(
	newRequest *nvidiacomv1beta1.DynamoGraphDeploymentRequest,
	oldRequest *nvidiacomv1beta1.DynamoGraphDeploymentRequest,
) field.ErrorList {
	return v.validateDynamoGraphDeploymentRequestSpecUpdate(
		&newRequest.Spec,
		&oldRequest.Spec,
		field.NewPath("spec"),
		oldRequest.Status.Phase,
	)
}

// validateDynamoGraphDeploymentRequestSpecUpdate validates a spec update.
// newSpec, oldSpec, and fldPath must not be nil; oldPhase comes from the owning old resource.
func (v *dynamoGraphDeploymentRequestValidation) validateDynamoGraphDeploymentRequestSpecUpdate(
	newSpec *nvidiacomv1beta1.DynamoGraphDeploymentRequestSpec,
	oldSpec *nvidiacomv1beta1.DynamoGraphDeploymentRequestSpec,
	fldPath *field.Path,
	oldPhase nvidiacomv1beta1.DGDRPhase,
) field.ErrorList {
	// A spec viewed through the API version that does not own it is read-only: an unchanged
	// spec round-trips, any other write is rejected.
	if v.requestVersion == internalwebhook.VersionV1Beta2 && newSpec.V1Beta2 == nil {
		return foreignUpdateVerdict(fldPath, newSpec, oldSpec)
	}
	if v.requestVersion != internalwebhook.VersionV1Beta2 && newSpec.V1Beta2 != nil {
		return foreignUpdateVerdict(fldPath, newSpec, oldSpec)
	}
	// A native v1beta2 spec is unconstrained by phase. Stateless validation of the new typed
	// spec runs on every CREATE and UPDATE. Only the generated AISimulate schema check is
	// ratcheted when the complete spec stays unchanged.
	if newSpec.V1Beta2 != nil {
		typedSpec, err := decodeDynamoGraphDeploymentRequestSpecV1beta2(newSpec.V1Beta2)
		if err != nil {
			return field.ErrorList{field.Invalid(fldPath.Child("v1beta2"), "<redacted>", "must be a valid v1beta2 spec: "+err.Error())}
		}
		if oldSpec.V1Beta2 == nil {
			return v.validateDynamoGraphDeploymentRequestSpecV1beta2(typedSpec, field.NewPath("spec"))
		}

		// Stored carriers originate from typed conversion. A decode failure is a data-consistency
		// error and must fail the update; only the AISimulate input-schema check may be ratcheted.
		oldTypedSpec, err := decodeDynamoGraphDeploymentRequestSpecV1beta2(oldSpec.V1Beta2)
		if err != nil {
			return field.ErrorList{field.InternalError(fldPath.Child("v1beta2"), fmt.Errorf("decode previous v1beta2 spec: %w", err))}
		}
		return v.validateDynamoGraphDeploymentRequestSpecUpdateV1beta2(typedSpec, oldTypedSpec, field.NewPath("spec"))
	}

	allErrs := field.ErrorList{}

	gpuDiscoveryEnabled := features.MustGateFrom(v.ctx).Enabled(features.GPUDiscovery)
	newRequiresHardware := !gpuDiscoveryEnabled && !hasManualDGDRHardware(newSpec.Hardware)
	oldRequiresHardware := !gpuDiscoveryEnabled && !hasManualDGDRHardware(oldSpec.Hardware)
	if newRequiresHardware && !oldRequiresHardware {
		allErrs = append(allErrs, field.Required(
			fldPath.Child("hardware"),
			"GPU hardware configuration is required when GPU discovery is disabled",
		))
	}

	newHasIncompatibleSearch := newSpec.SearchStrategy == nvidiacomv1beta1.SearchStrategyThorough &&
		newSpec.Backend == nvidiacomv1beta1.BackendTypeAuto
	oldHasIncompatibleSearch := oldSpec.SearchStrategy == nvidiacomv1beta1.SearchStrategyThorough &&
		oldSpec.Backend == nvidiacomv1beta1.BackendTypeAuto
	if newHasIncompatibleSearch && !oldHasIncompatibleSearch {
		allErrs = append(allErrs, field.Invalid(
			fldPath.Child("searchStrategy"),
			newSpec.SearchStrategy,
			fmt.Sprintf("is incompatible with spec.backend %q; set spec.backend to a specific backend (sglang, trtllm, or vllm)", newSpec.Backend),
		))
	}

	// Revalidate legacy image compatibility when autoApply creates a DGD.
	autoApplyActivated := oldSpec.AutoApply != nil && !*oldSpec.AutoApply &&
		(newSpec.AutoApply == nil || *newSpec.AutoApply)
	if dgdrRuntimeVersionOverrideRequired(newSpec) &&
		(newSpec.Image != oldSpec.Image ||
			newSpec.RuntimeVersionOverride != oldSpec.RuntimeVersionOverride ||
			autoApplyActivated) {
		allErrs = append(allErrs, field.Required(
			fldPath.Child("runtimeVersionOverride"),
			"is required when spec.image has no parseable semantic-version tag",
		))
	}

	if dgdrOmitHFSecretRefs(newSpec) && dgdrCredentialOptInInputsChanged(newSpec, oldSpec) {
		allErrs = append(allErrs, v.validateOverridesSpec(newSpec.Overrides, newSpec.Image, newSpec.RuntimeVersionOverride, fldPath.Child("overrides"))...)
	}

	if isImmutableDGDRPhase(oldPhase) &&
		!apiequality.Semantic.DeepEqual(newSpec, oldSpec) &&
		!isDGDRDeferredRuntimeVersionUpdate(newSpec, oldSpec, oldPhase) {
		allErrs = append(allErrs, field.Forbidden(
			fldPath,
			fmt.Sprintf("updates are forbidden while the resource is in phase %q; delete and recreate the resource to change its spec", oldPhase),
		))
	}

	return allErrs
}

func dgdrRuntimeVersionOverrideRequired(spec *nvidiacomv1beta1.DynamoGraphDeploymentRequestSpec) bool {
	if spec.Image == "" || spec.RuntimeVersionOverride != "" {
		return false
	}
	_, err := runtimeversion.ParseImageVersion(spec.Image)
	return err != nil
}

// isDGDRDeferredRuntimeVersionUpdate permits choosing the runtime version before deferred DGD creation.
func isDGDRDeferredRuntimeVersionUpdate(
	newSpec *nvidiacomv1beta1.DynamoGraphDeploymentRequestSpec,
	oldSpec *nvidiacomv1beta1.DynamoGraphDeploymentRequestSpec,
	oldPhase nvidiacomv1beta1.DGDRPhase,
) bool {
	if oldSpec.AutoApply == nil || *oldSpec.AutoApply ||
		(oldPhase != nvidiacomv1beta1.DGDRPhaseProfiling &&
			oldPhase != nvidiacomv1beta1.DGDRPhaseReady) {
		return false
	}

	// autoApply may only be activated once the generated snapshot is Ready.
	autoApplyActivated := newSpec.AutoApply == nil || *newSpec.AutoApply
	if autoApplyActivated && oldPhase != nvidiacomv1beta1.DGDRPhaseReady {
		return false
	}

	// Require every other field to remain unchanged.
	newWithoutDeferredFields := newSpec.DeepCopy()
	newWithoutDeferredFields.AutoApply = oldSpec.AutoApply
	newWithoutDeferredFields.RuntimeVersionOverride = oldSpec.RuntimeVersionOverride
	return apiequality.Semantic.DeepEqual(newWithoutDeferredFields, oldSpec)
}
