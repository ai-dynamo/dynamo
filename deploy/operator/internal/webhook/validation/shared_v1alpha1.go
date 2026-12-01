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
	"fmt"

	nvidiacomv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1alpha1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/features"
	corev1 "k8s.io/api/core/v1"
	apiequality "k8s.io/apimachinery/pkg/api/equality"
	"k8s.io/apimachinery/pkg/util/validation/field"
)

// validateDynamoComponentDeploymentSharedSpecV1alpha1 validates spec. spec and fldPath must not be nil.
// oldEnv is nil on create, otherwise it is the previous source-version envs list.
func (v *sharedValidation) validateDynamoComponentDeploymentSharedSpecV1alpha1(
	spec *nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec,
	fldPath *field.Path,
	dynamoNamespace string,
	oldEnv []corev1.EnvVar,
	orderedEnvironment bool,
) field.ErrorList {
	allErrs := field.ErrorList{}
	if value, invalid := invalidVLLMDistributedExecutorBackendAnnotation(spec.Annotations); invalid {
		allErrs = append(allErrs, field.Invalid(
			fldPath.Child("annotations").Key(consts.KubeAnnotationVLLMDistributedExecutorBackend),
			value,
			`must be "mp" or "ray"`,
		))
	}

	if spec.DynamoNamespace != nil && *spec.DynamoNamespace != "" {
		v.warnf(
			"%s.dynamoNamespace is deprecated and ignored. Value %q will be replaced with %q. Remove this field from your configuration",
			fldPath,
			*spec.DynamoNamespace,
			dynamoNamespace,
		)
	}
	//nolint:staticcheck // SA1019: Intentionally warning about a deprecated preserved field.
	if spec.Autoscaling != nil {
		v.warnf(
			"%s.autoscaling is deprecated and ignored. Use DynamoGraphDeploymentScalingAdapter with HPA, KEDA, or Planner for autoscaling instead. See https://docs.nvidia.com/dynamo/dev/kubernetes/model-deployment/deploy-with-dgd",
			fldPath,
		)
	}

	volumeMountsPath := fldPath.Child("volumeMounts")
	for i := range spec.VolumeMounts {
		allErrs = append(allErrs, v.validateVolumeMountV1alpha1(&spec.VolumeMounts[i], volumeMountsPath.Index(i))...)
	}

	// Alpha envs is not a map-list in the source schema, unlike the converted container env.
	if v.hasRuntimeVersionSource(runtimeVersionSourceV1Alpha1) {
		allErrs = append(allErrs, v.validateEnvVars(spec.Envs, oldEnv, fldPath.Child("envs"), orderedEnvironment)...)
	}
	if spec.Ingress != nil {
		allErrs = append(allErrs, v.validateIngressSpecV1alpha1(spec.Ingress, fldPath.Child("ingress"))...)
	}
	if spec.EPPConfig != nil && v.hasRuntimeVersionSource(runtimeVersionSourceV1Alpha1) {
		allErrs = append(allErrs, v.validateEPPConfigV1alpha1(spec.EPPConfig, fldPath.Child("eppConfig"))...)
	}
	if spec.FrontendSidecar != nil && spec.ExtraPodSpec != nil && spec.ExtraPodSpec.PodSpec != nil &&
		hasContainerNamed(spec.ExtraPodSpec.PodSpec.Containers, consts.FrontendSidecarContainerName) {
		allErrs = append(allErrs, field.Forbidden(
			fldPath.Child("frontendSidecar"),
			fmt.Sprintf("cannot inject frontend sidecar: a container named %q already exists in extraPodSpec.containers", consts.FrontendSidecarContainerName),
		))
	}
	if spec.Failover != nil {
		allErrs = append(allErrs, v.validateFailoverSpecV1alpha1(spec.Failover, fldPath.Child("failover"))...)
	}

	// Validate runtime compatibility against the source-version fields.
	if v.validatesRuntimeVersionFor(runtimeVersionSourceV1Alpha1) && !spec.IsLPX() {
		image, imagePath := runtimeVersionImageAndPathV1Alpha1(spec, fldPath)
		if err := eppRuntimeCompatibilityError(
			eppRuntimeContractV1Alpha1(spec, image),
			fldPath.Child("eppConfig"),
		); err != nil {
			allErrs = append(allErrs, err)
		}
		if hasRolePodTemplatesV1Alpha1(spec) {
			allErrs = append(allErrs, v.validateRolePodTemplateRuntimeVersionV1Alpha1(spec, fldPath)...)
		} else if image == "" {
			allErrs = append(allErrs, field.Required(imagePath, "is required"))
		} else if !v.toleratesMissingRuntimeVersionOverride(spec.ComponentType) &&
			runtimeVersionOverrideRequired(image, spec.RuntimeVersionOverride) {
			allErrs = append(allErrs, field.Required(
				fldPath.Child("runtimeVersionOverride"),
				runtimeVersionOverrideRequiredMessage,
			))
		}
	}

	return allErrs
}

// validateDynamoComponentDeploymentSharedSpecUpdateV1alpha1 validates a preserved v1alpha1 shared spec update.
// newSpec, oldSpec, and fldPath must not be nil.
func (v *sharedValidation) validateDynamoComponentDeploymentSharedSpecUpdateV1alpha1(
	newSpec *nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec,
	oldSpec *nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec,
	fldPath *field.Path,
) field.ErrorList {
	allErrs := field.ErrorList{}

	// Alpha-only fields are absent from the storage-version component comparison.
	if newSpec.IsLPX() && !features.MustGateFrom(v.ctx).Enabled(features.LPX) &&
		!apiequality.Semantic.DeepEqual(newSpec, oldSpec) {
		allErrs = append(allErrs, field.Forbidden(fldPath.Child("componentType"), "LPX components require lpx.enabled=true"))
	}

	// Ratchet only complete, unchanged source-version runtime contract violations.
	if v.hasRuntimeVersionSource(runtimeVersionSourceV1Alpha1) && !newSpec.IsLPX() {
		newImage, imagePath := runtimeVersionImageAndPathV1Alpha1(newSpec, fldPath)
		oldImage, _ := runtimeVersionImageAndPathV1Alpha1(oldSpec, fldPath)
		overrideChanged := newSpec.RuntimeVersionOverride != oldSpec.RuntimeVersionOverride

		if hasRolePodTemplatesV1Alpha1(newSpec) {
			allErrs = append(allErrs, v.validateRolePodTemplateRuntimeVersionUpdateV1Alpha1(newSpec, oldSpec, fldPath)...)
		} else if newImage == "" && oldImage != "" {
			allErrs = append(allErrs, field.Required(imagePath, "is required"))
		} else if !v.toleratesMissingRuntimeVersionOverride(newSpec.ComponentType) &&
			runtimeVersionOverrideRequired(newImage, newSpec.RuntimeVersionOverride) &&
			(newImage != oldImage || overrideChanged || newSpec.ComponentType != oldSpec.ComponentType) {
			allErrs = append(allErrs, field.Required(
				fldPath.Child("runtimeVersionOverride"),
				runtimeVersionOverrideRequiredMessage,
			))
		}

		if err := eppRuntimeCompatibilityUpdateError(
			eppRuntimeContractV1Alpha1(newSpec, newImage),
			eppRuntimeContractV1Alpha1(oldSpec, oldImage),
			apiequality.Semantic.DeepEqual(newSpec.EPPConfig, oldSpec.EPPConfig),
			fldPath.Child("eppConfig"),
		); err != nil {
			allErrs = append(allErrs, err)
		}
	}

	return allErrs
}

func (v *sharedValidation) validateRolePodTemplateRuntimeVersionV1Alpha1(
	spec *nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec,
	fldPath *field.Path,
) field.ErrorList {
	if v.toleratesMissingRuntimeVersionOverride(spec.ComponentType) || spec.RuntimeVersionOverride != "" {
		return nil
	}

	// Resolve the component-wide runtime mode once for all roles.
	sidecar := hasRoleSidecarV1Alpha1(spec)
	for i := range spec.Roles {
		image := rolePodTemplateRuntimeImageV1Alpha1(&spec.Roles[i], sidecar)
		if image != "" && runtimeVersionOverrideRequired(image, spec.RuntimeVersionOverride) {
			return field.ErrorList{field.Required(
				fldPath.Child("runtimeVersionOverride"),
				runtimeVersionOverrideRequiredMessage,
			)}
		}
	}
	return nil
}

func (v *sharedValidation) validateRolePodTemplateRuntimeVersionUpdateV1Alpha1(
	newSpec *nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec,
	oldSpec *nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec,
	fldPath *field.Path,
) field.ErrorList {
	if v.toleratesMissingRuntimeVersionOverride(newSpec.ComponentType) || newSpec.RuntimeVersionOverride != "" {
		return nil
	}

	// Resolve old role images using the old component-wide runtime mode.
	oldSidecar := hasRoleSidecarV1Alpha1(oldSpec)
	oldImages := make(map[string]string, len(oldSpec.Roles))
	for i := range oldSpec.Roles {
		oldImages[oldSpec.Roles[i].Name] = rolePodTemplateRuntimeImageV1Alpha1(&oldSpec.Roles[i], oldSidecar)
	}

	// Compare new role images using the new component-wide runtime mode.
	newSidecar := hasRoleSidecarV1Alpha1(newSpec)
	for i := range newSpec.Roles {
		role := &newSpec.Roles[i]
		newImage := rolePodTemplateRuntimeImageV1Alpha1(role, newSidecar)
		if newImage != "" && runtimeVersionOverrideRequired(newImage, newSpec.RuntimeVersionOverride) &&
			(newImage != oldImages[role.Name] || newSpec.RuntimeVersionOverride != oldSpec.RuntimeVersionOverride ||
				newSpec.ComponentType != oldSpec.ComponentType) {
			return field.ErrorList{field.Required(
				fldPath.Child("runtimeVersionOverride"),
				runtimeVersionOverrideRequiredMessage,
			)}
		}
	}
	return nil
}

func rolePodTemplateRuntimeImageV1Alpha1(role *nvidiacomv1alpha1.ComponentRoleSpec, sidecarMode bool) string {
	if role == nil || role.PodTemplate == nil {
		return ""
	}
	if sidecarMode {
		for _, container := range role.PodTemplate.Spec.InitContainers {
			if container.Name == "runtime" {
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

func hasRolePodTemplatesV1Alpha1(spec *nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec) bool {
	for i := range spec.Roles {
		if spec.Roles[i].PodTemplate != nil {
			return true
		}
	}
	return false
}

// validateVolumeMountV1alpha1 validates volumeMount. volumeMount and fldPath must not be nil.
func (v *sharedValidation) validateVolumeMountV1alpha1(
	volumeMount *nvidiacomv1alpha1.VolumeMount,
	fldPath *field.Path,
) field.ErrorList {
	if volumeMount.UseAsCompilationCache || volumeMount.MountPoint != "" {
		return nil
	}
	return field.ErrorList{field.Required(
		fldPath.Child("mountPoint"),
		"is required when useAsCompilationCache is false",
	)}
}

// validateIngressSpecV1alpha1 validates ingress. ingress and fldPath must not be nil.
func (v *sharedValidation) validateIngressSpecV1alpha1(
	ingress *nvidiacomv1alpha1.IngressSpec,
	fldPath *field.Path,
) field.ErrorList {
	if !ingress.Enabled || ingress.Host != "" {
		return nil
	}
	return field.ErrorList{field.Required(fldPath.Child("host"), "is required when ingress is enabled")}
}

// validateEPPConfigV1alpha1 validates deprecated Go-EPP config. config and fldPath must not be nil.
func (v *sharedValidation) validateEPPConfigV1alpha1(
	config *nvidiacomv1alpha1.EPPConfig,
	fldPath *field.Path,
) field.ErrorList {
	allErrs := field.ErrorList{}
	if (config.ConfigMapRef == nil) == (config.Config == nil) {
		allErrs = append(allErrs, field.Forbidden(
			fldPath,
			"exactly one of configMapRef or config is required",
		))
	}
	if config.ConfigMapRef != nil && config.ConfigMapRef.Name == "" {
		allErrs = append(allErrs, field.Required(fldPath.Child("configMapRef", "name"), "is required"))
	}
	return allErrs
}

// validateFailoverSpecV1alpha1 validates failover. failover and fldPath must not be nil.
func (v *sharedValidation) validateFailoverSpecV1alpha1(
	failover *nvidiacomv1alpha1.FailoverSpec,
	fldPath *field.Path,
) field.ErrorList {
	if !failover.Enabled || failover.Mode != nvidiacomv1alpha1.GMSModeIntraPod ||
		failover.NumShadows == 0 || failover.NumShadows == 1 {
		return nil
	}
	return field.ErrorList{field.Invalid(
		fldPath.Child("numShadows"),
		failover.NumShadows,
		fmt.Sprintf("is invalid for mode=%q: intraPod uses a fixed 1 primary + 1 shadow sidecar; use failover.mode=%q to configure numShadows", nvidiacomv1alpha1.GMSModeIntraPod, nvidiacomv1alpha1.GMSModeInterPod),
	)}
}
