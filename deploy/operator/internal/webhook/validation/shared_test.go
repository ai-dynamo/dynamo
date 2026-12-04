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
	"path/filepath"
	goruntime "runtime"
	"slices"
	"strings"
	"testing"

	configv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/config/v1alpha1"
	nvidiacomv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1alpha1"
	nvidiacomv1beta1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/features"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/provideroverride"
	internalwebhook "github.com/ai-dynamo/dynamo/deploy/operator/internal/webhook"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/apiextensions-apiserver/pkg/apis/apiextensions"
	apiextensionsv1 "k8s.io/apiextensions-apiserver/pkg/apis/apiextensions/v1"
	crdvalidation "k8s.io/apiextensions-apiserver/pkg/apis/apiextensions/validation"
	apiextensionsvalidation "k8s.io/apiextensions-apiserver/pkg/apiserver/validation"
	apitest "k8s.io/apiextensions-apiserver/pkg/test"
	k8serrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/resource"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/util/validation/field"
)

const alternateAdmissionModel = "Qwen/Qwen3-8B"

type crdRequestValidator struct {
	schemaValidator apiextensionsvalidation.SchemaValidator
	celValidator    apitest.CELValidateFunc
}

func requestValidatorsFromCRD(t *testing.T, crdFilename string) map[string]*crdRequestValidator {
	t.Helper()
	_, thisFile, _, ok := goruntime.Caller(0)
	if !ok {
		t.Fatal("runtime.Caller(0) failed")
	}
	crdPath := filepath.Join(filepath.Dir(thisFile), "../../../config/crd/bases", crdFilename)
	crd := apitest.MustLoadManifest[apiextensionsv1.CustomResourceDefinition](t, crdPath)
	internalCRD := &apiextensions.CustomResourceDefinition{}
	if err := apiextensionsv1.Convert_v1_CustomResourceDefinition_To_apiextensions_CustomResourceDefinition(crd, internalCRD, nil); err != nil {
		t.Fatalf("convert CRD %s: %v", crdFilename, err)
	}

	if internalCRD.Spec.Conversion != nil &&
		internalCRD.Spec.Conversion.WebhookClientConfig != nil &&
		internalCRD.Spec.Conversion.WebhookClientConfig.Service != nil {
		internalCRD.Spec.Conversion.WebhookClientConfig.Service.Port = 443
	}
	for _, version := range internalCRD.Spec.Versions {
		if version.Storage {
			internalCRD.Status.StoredVersions = append(internalCRD.Status.StoredVersions, version.Name)
		}
	}
	if errs := crdvalidation.ValidateCustomResourceDefinition(t.Context(), internalCRD); len(errs) != 0 {
		t.Fatalf("validate CRD %s: %v", crdFilename, errs)
	}

	celValidators := apitest.VersionValidatorsFromFile(t, crdPath)
	validators := make(map[string]*crdRequestValidator, len(crd.Spec.Versions))
	for _, version := range crd.Spec.Versions {
		var internalSchema apiextensions.JSONSchemaProps
		if err := apiextensionsv1.Convert_v1_JSONSchemaProps_To_apiextensions_JSONSchemaProps(
			version.Schema.OpenAPIV3Schema,
			&internalSchema,
			nil,
		); err != nil {
			t.Fatalf("convert %s schema for %s: %v", crdFilename, version.Name, err)
		}
		schemaValidator, _, err := apiextensionsvalidation.NewSchemaValidator(&internalSchema)
		if err != nil {
			t.Fatalf("compile %s schema validator for %s: %v", crdFilename, version.Name, err)
		}
		validators[version.Name] = &crdRequestValidator{
			schemaValidator: schemaValidator,
			celValidator:    celValidators[version.Name],
		}
	}
	return validators
}

func (v *crdRequestValidator) validateSchema(current, old map[string]any) field.ErrorList {
	if old == nil {
		return apiextensionsvalidation.ValidateCustomResource(nil, current, v.schemaValidator)
	}
	return apiextensionsvalidation.ValidateCustomResourceUpdate(nil, current, old, v.schemaValidator)
}

func admissionUnstructured(t *testing.T, deployment runtime.Object) map[string]any {
	t.Helper()
	request, err := runtime.DefaultUnstructuredConverter.ToUnstructured(deployment)
	if err != nil {
		t.Fatalf("convert %T to unstructured: %v", deployment, err)
	}
	delete(request, "status")
	return request
}

func admissionSourceVersion(t *testing.T, object runtime.Object) string {
	t.Helper()
	if version := object.GetObjectKind().GroupVersionKind().Version; version != "" {
		return version
	}
	switch object.(type) {
	case *nvidiacomv1alpha1.DynamoGraphDeployment,
		*nvidiacomv1alpha1.DynamoComponentDeployment,
		*nvidiacomv1alpha1.DynamoGraphDeploymentRequest,
		*nvidiacomv1alpha1.DynamoModel:
		return nvidiacomv1alpha1.GroupVersion.Version
	case *nvidiacomv1beta1.DynamoGraphDeployment,
		*nvidiacomv1beta1.DynamoComponentDeployment,
		*nvidiacomv1beta1.DynamoGraphDeploymentRequest:
		return nvidiacomv1beta1.GroupVersion.Version
	default:
		t.Fatalf("unsupported admission object type %T", object)
		return ""
	}
}

func TestRuntimeVersionImageAbsenceRatcheting(t *testing.T) {
	t.Run("v1beta1", func(t *testing.T) {
		validation := &sharedValidation{runtimeVersionSource: runtimeVersionSourceV1Beta1}
		oldSpec := &nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{}
		newSpec := &nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{}

		errs := validation.validateDynamoComponentDeploymentSharedSpecUpdate(
			newSpec,
			oldSpec,
			field.NewPath("spec"),
			true,
			schema.GroupKind{Group: nvidiacomv1beta1.GroupVersion.Group, Kind: "DynamoComponentDeployment"},
			false,
		)
		assertFieldPaths(t, errs, nil)
	})

	t.Run("v1alpha1", func(t *testing.T) {
		validation := &sharedValidation{runtimeVersionSource: runtimeVersionSourceV1Alpha1}
		oldSpec := &nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{}
		newSpec := &nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{}

		errs := validation.validateDynamoComponentDeploymentSharedSpecUpdateV1alpha1(
			newSpec,
			oldSpec,
			field.NewPath("spec"),
		)
		assertFieldPaths(t, errs, nil)
	})
}

func TestRolePodTemplateRuntimeVersionRatcheting(t *testing.T) {
	roleTemplate := func(image string) *corev1.PodTemplateSpec {
		return &corev1.PodTemplateSpec{Spec: corev1.PodSpec{Containers: []corev1.Container{{
			Name:  consts.MainContainerName,
			Image: image,
		}}}}
	}

	t.Run("v1beta1 unchanged legacy images remain valid", func(t *testing.T) {
		oldSpec := &nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{
			ComponentType: consts.ComponentTypeWorker,
			Roles: []nvidiacomv1beta1.ComponentRoleSpec{
				{Name: nvidiacomv1beta1.ComponentRoleLeader, PodTemplate: roleTemplate("registry.example/runtime:legacy")},
				{Name: nvidiacomv1beta1.ComponentRoleWorker, PodTemplate: roleTemplate("registry.example/runtime:legacy")},
			},
		}
		newSpec := oldSpec.DeepCopy()
		validation := &sharedValidation{runtimeVersionSource: runtimeVersionSourceV1Beta1}

		errs := validation.validateRolePodTemplateRuntimeVersionUpdate(newSpec, oldSpec, field.NewPath("spec"))
		assertFieldPaths(t, errs, nil)
	})

	t.Run("v1beta1 changed legacy image requires override", func(t *testing.T) {
		oldSpec := &nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{
			ComponentType: consts.ComponentTypeWorker,
			Roles: []nvidiacomv1beta1.ComponentRoleSpec{
				{Name: nvidiacomv1beta1.ComponentRoleLeader, PodTemplate: roleTemplate("registry.example/runtime:legacy")},
				{Name: nvidiacomv1beta1.ComponentRoleWorker, PodTemplate: roleTemplate("registry.example/runtime:legacy")},
			},
		}
		newSpec := oldSpec.DeepCopy()
		newSpec.Roles[1].PodTemplate.Spec.Containers[0].Image = "registry.example/runtime:other"
		validation := &sharedValidation{runtimeVersionSource: runtimeVersionSourceV1Beta1}

		errs := validation.validateRolePodTemplateRuntimeVersionUpdate(newSpec, oldSpec, field.NewPath("spec"))
		assertFieldPaths(t, errs, []string{"spec.runtimeVersionOverride"})
	})

	t.Run("v1alpha1 changed legacy image requires override", func(t *testing.T) {
		oldSpec := &nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
			ComponentType: consts.ComponentTypeWorker,
			Roles: []nvidiacomv1alpha1.ComponentRoleSpec{
				{Name: nvidiacomv1alpha1.ComponentRoleLeader, PodTemplate: roleTemplate("registry.example/runtime:legacy")},
				{Name: nvidiacomv1alpha1.ComponentRoleWorker, PodTemplate: roleTemplate("registry.example/runtime:legacy")},
			},
		}
		newSpec := oldSpec.DeepCopy()
		newSpec.Roles[0].PodTemplate.Spec.Containers[0].Image = "registry.example/runtime:other"
		validation := &sharedValidation{runtimeVersionSource: runtimeVersionSourceV1Alpha1}

		errs := validation.validateRolePodTemplateRuntimeVersionUpdateV1Alpha1(newSpec, oldSpec, field.NewPath("spec"))
		assertFieldPaths(t, errs, []string{"spec.runtimeVersionOverride"})
	})
}

func assertWebhookErrors(t *testing.T, err error, want []string) {
	t.Helper()
	if len(want) == 0 {
		if err != nil {
			t.Fatalf("webhook error = %v, want none", err)
		}
		return
	}
	if err == nil {
		t.Fatalf("webhook errors = nil, want %v", want)
	}
	statusErr, ok := err.(*k8serrors.StatusError)
	if !ok || !k8serrors.IsInvalid(err) {
		t.Fatalf("error = %T %v, want typed Kubernetes invalid error", err, err)
	}
	if statusErr.ErrStatus.Details == nil {
		t.Fatalf("error = %v, want typed field causes", err)
	}

	causes := statusErr.ErrStatus.Details.Causes
	got := make([]string, len(causes))
	for i, cause := range causes {
		if cause.Field == "" {
			t.Fatalf("error cause = %#v, want an exact field path", cause)
		}
		got[i] = fmt.Sprintf("%s: %s", cause.Field, cause.Message)
	}
	if !slices.Equal(got, want) {
		t.Fatalf("webhook errors = %v, want %v", got, want)
	}
}

func assertRequestValidationError(t *testing.T, got field.ErrorList, want string) {
	t.Helper()
	if len(got) != 1 {
		t.Fatalf("request errors = %v, want exactly %q", got, want)
	}
	if got[0].Error() != want {
		t.Fatalf("request error = %q, want %q", got[0], want)
	}
}

func TestValidateDynamoComponentDeploymentSharedSpecFieldPaths(t *testing.T) {
	minAvailable := int32(1)
	replicas := int32(2)
	frontendSidecar := "missing"
	sharedMemorySize := resource.MustParse("-1Gi")
	spec := &nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{
		ComponentName:          "epp",
		ComponentType:          nvidiacomv1beta1.ComponentTypeEPP,
		RuntimeVersionOverride: "1.1.0",
		PodTemplate: &corev1.PodTemplateSpec{
			Annotations: map[string]string{consts.KubeAnnotationVLLMDistributedExecutorBackend: "invalid"},
			Spec: corev1.PodSpec{
				Containers:     []corev1.Container{{Name: consts.MainContainerName, Image: "registry.example/runtime:1.1.0"}, {Name: "sidecar"}},
				InitContainers: []corev1.Container{{Name: "init"}},
			},
		},
		Replicas:         &replicas,
		MinAvailable:     &minAvailable,
		Multinode:        &nvidiacomv1beta1.MultinodeSpec{NodeCount: 2},
		SharedMemorySize: &sharedMemorySize,
		EPPConfig: &nvidiacomv1beta1.EPPConfig{
			ConfigMapRef: &corev1.ConfigMapKeySelector{},
		},
		FrontendSidecar: &frontendSidecar,
	}
	validation := &sharedValidation{ctx: context.Background(), mgr: newGroveTopologyTestManager(t)}

	errs := validation.validateDynamoComponentDeploymentSharedSpec(
		spec,
		field.NewPath("spec", "components").Index(0),
		dynamoComponentDeploymentSharedSpecValidationOptions{
			validateInferencePoolAvailability: true,
		},
	)
	assertFieldPaths(t, errs, []string{
		"spec.components[0].minAvailable",
		"spec.components[0].sharedMemorySize",
		"spec.components[0].multinode",
		"spec.components[0].type",
		"spec.components[0].replicas",
		"spec.components[0].eppConfig.configMapRef.name",
		"spec.components[0].frontendSidecar",
	})
}

func TestSupportsMultinodeComponentType(t *testing.T) {
	tests := []struct {
		componentType nvidiacomv1beta1.ComponentType
		allowed       bool
	}{
		{componentType: nvidiacomv1beta1.ComponentTypeWorker, allowed: true},
		{componentType: nvidiacomv1beta1.ComponentTypePrefill, allowed: true},
		{componentType: nvidiacomv1beta1.ComponentTypeDecode, allowed: true},
		{componentType: nvidiacomv1beta1.ComponentTypeFrontend},
		{componentType: nvidiacomv1beta1.ComponentTypePlanner},
		{componentType: nvidiacomv1beta1.ComponentTypeEPP},
	}

	for _, tt := range tests {
		t.Run(string(tt.componentType), func(t *testing.T) {
			if got := supportsMultinodeComponentType(tt.componentType); got != tt.allowed {
				t.Fatalf("supportsMultinodeComponentType(%q) = %t, want %t", tt.componentType, got, tt.allowed)
			}
		})
	}
}

func TestValidateProviderOverrideOutsideDGD(t *testing.T) {
	t.Log("Build an unpruned standalone DCD component with a provider override")
	spec := &nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{
		ProviderOverride: &nvidiacomv1beta1.ProviderOverride{
			APIVersion: provideroverride.GroveAPIVersion,
			Target:     provideroverride.TargetPodCliqueTemplateSpec,
			Value:      apiextensionsv1.JSON{Raw: []byte(`{"topologyConstraint":{}}`)},
		},
	}
	validation := &sharedValidation{
		ctx:                   context.Background(),
		runtimeVersionSource:  runtimeVersionSourceV1Beta1,
		ratchetRuntimeVersion: true,
	}

	t.Log("Validate the standalone component as defense in depth behind OpenAPI pruning")
	errs := validation.validateDynamoComponentDeploymentSharedSpec(
		spec,
		field.NewPath("spec"),
		dynamoComponentDeploymentSharedSpecValidationOptions{},
	)
	t.Log("Verify validation rejects the unsupported provider context")
	if len(errs) != 1 || errs[0].Field != "spec.providerOverride" {
		t.Fatalf("validation errors = %v, want one error for spec.providerOverride", errs)
	}
}

func TestValidateComponentRolesRejectsDuplicateMultinodeRole(t *testing.T) {
	t.Log("Build an explicit multinode role list with the leader declared twice")
	component := &nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{
		Multinode: &nvidiacomv1beta1.MultinodeSpec{NodeCount: 2},
		Roles: []nvidiacomv1beta1.ComponentRoleSpec{
			{Name: nvidiacomv1beta1.ComponentRoleLeader},
			{Name: nvidiacomv1beta1.ComponentRoleLeader},
		},
	}
	validation := &sharedValidation{ctx: context.Background()}

	t.Log("Validate the closed multinode role schema independently of OpenAPI list-map checks")
	errs := validation.validateComponentRoles(
		component,
		field.NewPath("spec", "components").Index(0).Child("roles"),
		false,
		"",
	)

	t.Log("Report both the duplicate entry and the missing mandatory worker role")
	assertFieldPaths(t, errs, []string{
		"spec.components[0].roles[1].name",
		"spec.components[0].roles",
	})
}

func TestValidateComponentRoleSpecPodTemplateCapability(t *testing.T) {
	validation := &sharedValidation{ctx: context.Background()}
	rolePath := field.NewPath("spec", "components").Index(0).Child("roles").Index(0)
	role := &nvidiacomv1beta1.ComponentRoleSpec{
		Name: nvidiacomv1beta1.ComponentRoleLeader,
		PodTemplate: &corev1.PodTemplateSpec{Spec: corev1.PodSpec{Containers: []corev1.Container{{
			Name: consts.MainContainerName, Image: "leader:1.6.0",
		}}}},
	}

	t.Log("Reject role PodTemplates unless the enclosing role schema opts in")
	errs := validation.validateComponentRoleSpec(role, rolePath, componentRoleSpecValidationOptions{})
	assertFieldPaths(t, errs, []string{"spec.components[0].roles[0].podTemplate"})

	t.Log("Allow a component-specific role schema to opt in without changing the shared validator")
	errs = validation.validateComponentRoleSpec(role, rolePath, componentRoleSpecValidationOptions{podTemplateAllowed: true})
	assertFieldPaths(t, errs, nil)
}

func TestValidateComponentRolePodTemplateModes(t *testing.T) {
	completeTemplate := func(image string) *corev1.PodTemplateSpec {
		return &corev1.PodTemplateSpec{Spec: corev1.PodSpec{Containers: []corev1.Container{{
			Name: consts.MainContainerName, Image: image,
		}}}}
	}
	component := func() *nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec {
		return &nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{
			ComponentType: nvidiacomv1beta1.ComponentTypeDecode,
			Multinode:     &nvidiacomv1beta1.MultinodeSpec{NodeCount: 2},
			Roles: []nvidiacomv1beta1.ComponentRoleSpec{
				{Name: nvidiacomv1beta1.ComponentRoleLeader, PodTemplate: completeTemplate("leader:1.5.0")},
				{Name: nvidiacomv1beta1.ComponentRoleWorker, PodTemplate: completeTemplate("worker:1.5.0")},
			},
		}
	}
	validation := &sharedValidation{ctx: context.Background()}
	fldPath := field.NewPath("spec", "components").Index(0)
	options := dynamoComponentDeploymentSharedSpecValidationOptions{}

	t.Run("complete role templates", func(t *testing.T) {
		errs := validation.validateDynamoComponentDeploymentSharedSpec(component(), fldPath, options)
		assertFieldPaths(t, errs, nil)
	})

	t.Run("component and role template sources cannot be mixed", func(t *testing.T) {
		candidate := component()
		candidate.PodTemplate = completeTemplate("global:1.5.0")
		errs := validation.validateDynamoComponentDeploymentSharedSpec(candidate, fldPath, options)
		assertFieldPaths(t, errs, []string{"spec.components[0].podTemplate"})
	})

	t.Run("every required role needs a template", func(t *testing.T) {
		candidate := component()
		candidate.Roles[1].PodTemplate = nil
		errs := validation.validateDynamoComponentDeploymentSharedSpec(candidate, fldPath, options)
		assertFieldPaths(t, errs, []string{"spec.components[0].roles[1].podTemplate"})
	})

	t.Run("role power annotations are rejected until the planner is role-aware", func(t *testing.T) {
		candidate := component()
		candidate.Roles[0].PodTemplate.Annotations = map[string]string{
			consts.KubeAnnotationGPUPowerLimit: "300",
		}
		errs := validation.validateDynamoComponentDeploymentSharedSpec(candidate, fldPath, options)
		assertFieldPaths(t, errs, []string{
			"spec.components[0].roles[0].podTemplate.metadata.annotations[dynamo.nvidia.com/gpu-power-limit]",
		})
	})

	t.Run("role backend annotations use the component validation contract", func(t *testing.T) {
		candidate := component()
		candidate.Roles[0].PodTemplate.Annotations = map[string]string{
			consts.KubeAnnotationVLLMDistributedExecutorBackend: "invalid",
		}
		errs := validation.validateDynamoComponentDeploymentSharedSpec(candidate, fldPath, options)
		assertFieldPaths(t, errs, []string{
			"spec.components[0].roles[0].podTemplate.metadata.annotations[nvidia.com/vllm-distributed-executor-backend]",
		})
	})

	t.Run("role sidecars and init containers require images", func(t *testing.T) {
		candidate := component()
		candidate.Roles[0].PodTemplate.Spec.Containers = append(
			candidate.Roles[0].PodTemplate.Spec.Containers,
			corev1.Container{Name: "sidecar"},
		)
		candidate.Roles[0].PodTemplate.Spec.InitContainers = []corev1.Container{{Name: "prepare"}}
		errs := validation.validateDynamoComponentDeploymentSharedSpec(candidate, fldPath, options)
		assertFieldPaths(t, errs, []string{
			"spec.components[0].roles[0].podTemplate.spec.containers[1].image",
			"spec.components[0].roles[0].podTemplate.spec.initContainers[0].image",
		})
	})

	t.Run("role template launch ownership rejects GMS and failover", func(t *testing.T) {
		candidate := component()
		for i := range candidate.Roles {
			candidate.Roles[i].PodTemplate.Spec.Containers[0].Resources.Limits = corev1.ResourceList{
				corev1.ResourceName(consts.KubeResourceGPUNvidia): resource.MustParse("1"),
			}
		}
		candidate.Experimental = &nvidiacomv1beta1.ExperimentalSpec{
			GPUMemoryService: &nvidiacomv1beta1.GPUMemoryServiceSpec{Mode: nvidiacomv1beta1.GMSModeInterPod},
			Failover:         &nvidiacomv1beta1.FailoverSpec{Mode: nvidiacomv1beta1.GMSModeInterPod},
		}
		errs := validation.validateDynamoComponentDeploymentSharedSpec(candidate, fldPath, options)
		assertFieldPaths(t, errs, []string{
			"spec.components[0].experimental.gpuMemoryService",
			"spec.components[0].experimental.failover",
		})
	})
}

func TestValidateComponentRolesUpdateAllowsRoleTemplateRollout(t *testing.T) {
	oldComponent := &nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{
		Multinode: &nvidiacomv1beta1.MultinodeSpec{NodeCount: 2},
		PodTemplate: &corev1.PodTemplateSpec{Spec: corev1.PodSpec{Containers: []corev1.Container{{
			Name: consts.MainContainerName, Image: "global:1.5.0",
		}}}},
	}
	newComponent := &nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{
		Multinode: &nvidiacomv1beta1.MultinodeSpec{NodeCount: 2},
		Roles: []nvidiacomv1beta1.ComponentRoleSpec{
			{
				Name: nvidiacomv1beta1.ComponentRoleLeader,
				PodTemplate: &corev1.PodTemplateSpec{Spec: corev1.PodSpec{Containers: []corev1.Container{{
					Name: consts.MainContainerName, Image: "leader:1.5.0",
				}}}},
			},
			{
				Name: nvidiacomv1beta1.ComponentRoleWorker,
				PodTemplate: &corev1.PodTemplateSpec{Spec: corev1.PodSpec{Containers: []corev1.Container{{
					Name: consts.MainContainerName, Image: "worker:1.5.0",
				}}}},
			},
		},
	}

	t.Log("Allow the template-source change because the resolved role cardinality is unchanged")
	errs := validateComponentRolesUpdate(newComponent, oldComponent, field.NewPath("spec", "roles"))
	assertFieldPaths(t, errs, nil)

	t.Log("Keep role provider identity out of the same representation transition")
	newComponent.Roles[1].ProviderOverride = &nvidiacomv1beta1.ProviderOverride{}
	errs = validateComponentRolesUpdate(newComponent, oldComponent, field.NewPath("spec", "roles"))
	assertFieldPaths(t, errs, []string{"spec.roles"})
}

func TestValidateDynamoComponentDeploymentSharedSpecFrontendSidecar(t *testing.T) {
	validation := &sharedValidation{ctx: context.Background(), mgr: newGroveTopologyTestManager(t)}
	componentPath := field.NewPath("spec", "components").Index(0)

	t.Run("requires pod template", func(t *testing.T) {
		name := "frontend"
		spec := &nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{RuntimeVersionOverride: "1.1.0", FrontendSidecar: &name}
		errs := validation.validateDynamoComponentDeploymentSharedSpec(
			spec,
			componentPath,
			dynamoComponentDeploymentSharedSpecValidationOptions{
				grovePathway:                      true,
				validateInferencePoolAvailability: true,
			},
		)
		assertFieldPaths(t, errs, []string{
			"spec.components[0].podTemplate.spec.containers",
			"spec.components[0].podTemplate.spec.containers",
		})
	})

	t.Run("rejects empty name", func(t *testing.T) {
		name := ""
		spec := &nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{
			PodTemplate:            &corev1.PodTemplateSpec{Spec: corev1.PodSpec{Containers: []corev1.Container{{Name: consts.MainContainerName, Image: "registry.example/runtime:1.1.0"}}}},
			FrontendSidecar:        &name,
			RuntimeVersionOverride: "1.1.0",
		}
		errs := validation.validateDynamoComponentDeploymentSharedSpec(
			spec,
			componentPath,
			dynamoComponentDeploymentSharedSpecValidationOptions{
				grovePathway:                      true,
				validateInferencePoolAvailability: true,
			},
		)
		assertFieldPaths(t, errs, []string{
			"spec.components[0].frontendSidecar",
		})
	})

	t.Run("accepts matching container", func(t *testing.T) {
		name := "frontend"
		spec := &nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{
			PodTemplate: &corev1.PodTemplateSpec{
				Spec: corev1.PodSpec{Containers: []corev1.Container{{Name: consts.MainContainerName, Image: "registry.example/runtime:1.1.0"}, {Name: name, Image: "frontend:latest"}}},
			},
			FrontendSidecar:        &name,
			RuntimeVersionOverride: "1.1.0",
		}
		errs := validation.validateDynamoComponentDeploymentSharedSpec(
			spec,
			componentPath,
			dynamoComponentDeploymentSharedSpecValidationOptions{
				grovePathway:                      true,
				validateInferencePoolAvailability: true,
			},
		)
		assertFieldPaths(t, errs, nil)
	})
}

func TestValidateComponentCheckpointJobConfigFieldPaths(t *testing.T) {
	validation := &sharedValidation{ctx: context.Background(), mgr: newGroveTopologyTestManager(t)}
	fldPath := field.NewPath("spec", "components").Index(0).Child("experimental", "checkpoint", "job")
	job := &nvidiacomv1beta1.ComponentCheckpointJobConfig{GMSClientContainers: []string{"saver"}}

	errs := validation.validateComponentCheckpointJobConfig(job, fldPath, nil)
	assertFieldPaths(t, errs, []string{
		"spec.components[0].experimental.checkpoint.job.gmsClientContainers",
	})
	errs = validation.validateComponentCheckpointJobConfig(
		job,
		fldPath,
		&nvidiacomv1beta1.GPUMemoryServiceSpec{Mode: nvidiacomv1beta1.GMSModeInterPod},
	)
	assertFieldPaths(t, errs, []string{"spec.components[0].experimental.checkpoint.job.gmsClientContainers"})
	errs = validation.validateComponentCheckpointJobConfig(
		job,
		fldPath,
		&nvidiacomv1beta1.GPUMemoryServiceSpec{Mode: nvidiacomv1beta1.GMSModeIntraPod},
	)
	assertFieldPaths(t, errs, nil)
	errs = validation.validateComponentCheckpointJobConfig(
		&nvidiacomv1beta1.ComponentCheckpointJobConfig{},
		fldPath,
		nil,
	)
	assertFieldPaths(t, errs, nil)
}

func TestValidateComponentCheckpointConfigRequiresWorkerType(t *testing.T) {
	validation := &sharedValidation{
		ctx: features.WithGate(context.Background(), features.Gates{Checkpoint: true}),
	}
	checkpointPath := field.NewPath("spec", "components").Index(0).Child("experimental", "checkpoint")

	errList := validation.validateComponentCheckpointConfig(
		&nvidiacomv1beta1.ComponentCheckpointConfig{Enabled: true},
		checkpointPath,
		nil,
		nvidiacomv1beta1.ComponentTypeFrontend,
	)
	assertFieldPaths(t, errList, []string{"spec.components[0].experimental.checkpoint"})
	if len(errList) != 1 || !strings.Contains(errList[0].Detail, "supported only for worker, prefill, and decode") {
		t.Fatalf("expected one unsupported component type error, got %v", errList)
	}

	errList = validation.validateComponentCheckpointConfig(
		&nvidiacomv1beta1.ComponentCheckpointConfig{Enabled: true},
		checkpointPath,
		nil,
		"",
	)
	assertFieldPaths(t, errList, []string{"spec.components[0].experimental.checkpoint"})
	if len(errList) != 1 || !strings.Contains(errList[0].Detail, "requires component type to be explicitly set") {
		t.Fatalf("expected one missing component type error, got %v", errList)
	}

	errList = validation.validateComponentCheckpointConfig(
		&nvidiacomv1beta1.ComponentCheckpointConfig{Enabled: true},
		checkpointPath,
		nil,
		nvidiacomv1beta1.ComponentTypeWorker,
	)
	assertFieldPaths(t, errList, nil)

	errList = validation.validateComponentCheckpointConfig(
		&nvidiacomv1beta1.ComponentCheckpointConfig{Enabled: false},
		checkpointPath,
		nil,
		nvidiacomv1beta1.ComponentTypeFrontend,
	)
	assertFieldPaths(t, errList, nil)
}

func TestValidateFrontendReadinessGate(t *testing.T) {
	const gatePath = "spec.components[0].experimental.frontendReadinessGate"
	const (
		typeErr          = gatePath + ": Forbidden: is supported only for worker, prefill, and decode components"
		multinodeErr     = gatePath + ": Forbidden: cannot be combined with multinode"
		sidecarErr       = gatePath + ": Forbidden: cannot be combined with frontendSidecar"
		etcdAnnotation   = gatePath + `: Forbidden: requires the "kubernetes" discovery backend, but annotation nvidia.com/dynamo-discovery-backend selects "etcd"`
		etcdDefault      = gatePath + `: Forbidden: requires the "kubernetes" discovery backend, but the operator's default discovery backend is "etcd"`
		unsetDefault     = gatePath + `: Forbidden: requires the "kubernetes" discovery backend, but the operator's default discovery backend is ""`
		containerModeErr = gatePath + `: Forbidden: requires the "pod" Kubernetes discovery mode, but annotation nvidia.com/dynamo-kube-discovery-mode selects "container"`
		unknownModeErr   = gatePath + `: Forbidden: requires the "pod" Kubernetes discovery mode, but annotation nvidia.com/dynamo-kube-discovery-mode selects "node"`
	)

	tests := []struct {
		name           string
		defaultBackend configv1alpha1.DiscoveryBackend
		options        frontendReadinessGateValidationOptions
		wantErrs       []string
	}{
		// Component types.
		{
			name:           "worker with the Kubernetes operator default is accepted",
			defaultBackend: configv1alpha1.DiscoveryBackendKubernetes,
			options:        frontendReadinessGateValidationOptions{componentType: nvidiacomv1beta1.ComponentTypeWorker},
		},
		{
			name:           "prefill is accepted",
			defaultBackend: configv1alpha1.DiscoveryBackendKubernetes,
			options:        frontendReadinessGateValidationOptions{componentType: nvidiacomv1beta1.ComponentTypePrefill},
		},
		{
			name:           "decode is accepted",
			defaultBackend: configv1alpha1.DiscoveryBackendKubernetes,
			options:        frontendReadinessGateValidationOptions{componentType: nvidiacomv1beta1.ComponentTypeDecode},
		},
		{
			name:           "frontend is rejected",
			defaultBackend: configv1alpha1.DiscoveryBackendKubernetes,
			options:        frontendReadinessGateValidationOptions{componentType: nvidiacomv1beta1.ComponentTypeFrontend},
			wantErrs:       []string{typeErr},
		},
		{
			name:           "planner is rejected",
			defaultBackend: configv1alpha1.DiscoveryBackendKubernetes,
			options:        frontendReadinessGateValidationOptions{componentType: nvidiacomv1beta1.ComponentTypePlanner},
			wantErrs:       []string{typeErr},
		},
		{
			name:           "component without a type is rejected",
			defaultBackend: configv1alpha1.DiscoveryBackendKubernetes,
			wantErrs:       []string{typeErr},
		},

		// Pod layouts.
		{
			name:           "multinode is rejected",
			defaultBackend: configv1alpha1.DiscoveryBackendKubernetes,
			options: frontendReadinessGateValidationOptions{
				componentType: nvidiacomv1beta1.ComponentTypeWorker,
				multinode:     true,
			},
			wantErrs: []string{multinodeErr},
		},
		{
			name:           "frontendSidecar is rejected",
			defaultBackend: configv1alpha1.DiscoveryBackendKubernetes,
			options: frontendReadinessGateValidationOptions{
				componentType:   nvidiacomv1beta1.ComponentTypeWorker,
				frontendSidecar: true,
			},
			wantErrs: []string{sidecarErr},
		},

		// Discovery backend.
		{
			name:           "etcd operator default is rejected and named",
			defaultBackend: configv1alpha1.DiscoveryBackendEtcd,
			options:        frontendReadinessGateValidationOptions{componentType: nvidiacomv1beta1.ComponentTypeWorker},
			wantErrs:       []string{etcdDefault},
		},
		{
			name:     "unset operator default is rejected and named",
			options:  frontendReadinessGateValidationOptions{componentType: nvidiacomv1beta1.ComponentTypeWorker},
			wantErrs: []string{unsetDefault},
		},
		{
			name:           "Kubernetes backend annotation overrides the etcd operator default",
			defaultBackend: configv1alpha1.DiscoveryBackendEtcd,
			options: frontendReadinessGateValidationOptions{
				componentType:  nvidiacomv1beta1.ComponentTypeWorker,
				podAnnotations: map[string]string{consts.KubeAnnotationDynamoDiscoveryBackend: "kubernetes"},
			},
		},
		{
			name:           "etcd backend annotation is rejected and named",
			defaultBackend: configv1alpha1.DiscoveryBackendKubernetes,
			options: frontendReadinessGateValidationOptions{
				componentType:  nvidiacomv1beta1.ComponentTypeWorker,
				podAnnotations: map[string]string{consts.KubeAnnotationDynamoDiscoveryBackend: "etcd"},
			},
			wantErrs: []string{etcdAnnotation},
		},

		// Kubernetes discovery mode.
		{
			name:           "pod mode annotation is accepted",
			defaultBackend: configv1alpha1.DiscoveryBackendKubernetes,
			options: frontendReadinessGateValidationOptions{
				componentType:  nvidiacomv1beta1.ComponentTypeWorker,
				podAnnotations: map[string]string{consts.KubeAnnotationDynamoKubeDiscoveryMode: "pod"},
			},
		},
		{
			name:           "container mode annotation is rejected and named",
			defaultBackend: configv1alpha1.DiscoveryBackendKubernetes,
			options: frontendReadinessGateValidationOptions{
				componentType:  nvidiacomv1beta1.ComponentTypeWorker,
				podAnnotations: map[string]string{consts.KubeAnnotationDynamoKubeDiscoveryMode: "container"},
			},
			wantErrs: []string{containerModeErr},
		},
		{
			name:           "unknown mode annotation is rejected and named",
			defaultBackend: configv1alpha1.DiscoveryBackendKubernetes,
			options: frontendReadinessGateValidationOptions{
				componentType:  nvidiacomv1beta1.ComponentTypeWorker,
				podAnnotations: map[string]string{consts.KubeAnnotationDynamoKubeDiscoveryMode: "node"},
			},
			wantErrs: []string{unknownModeErr},
		},

		// Aggregation.
		{
			name:           "every violated rule is reported in a fixed order",
			defaultBackend: configv1alpha1.DiscoveryBackendKubernetes,
			options: frontendReadinessGateValidationOptions{
				componentType:   nvidiacomv1beta1.ComponentTypeFrontend,
				multinode:       true,
				frontendSidecar: true,
				podAnnotations: map[string]string{
					consts.KubeAnnotationDynamoDiscoveryBackend:  "etcd",
					consts.KubeAnnotationDynamoKubeDiscoveryMode: "container",
				},
			},
			wantErrs: []string{typeErr, multinodeErr, sidecarErr, etcdAnnotation, containerModeErr},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Log("Attach the operator's default discovery backend to the request context")
			validation := &sharedValidation{
				ctx: internalwebhook.ContextWithDefaultDiscoveryBackend(context.Background(), tt.defaultBackend),
			}

			t.Log("Validate the marker against the facts of its component")
			errs := validation.validateFrontendReadinessGate(
				field.NewPath("spec", "components").Index(0).Child("experimental", "frontendReadinessGate"),
				tt.options,
			)

			t.Log("Verify the typed errors, their field path, and their order")
			var got []string
			for _, err := range errs {
				got = append(got, err.Error())
			}
			if !slices.Equal(got, tt.wantErrs) {
				t.Fatalf("errors = %q, want %q", got, tt.wantErrs)
			}
		})
	}
}

func TestValidateDynamoComponentDeploymentSharedSpecV1alpha1FrontendSidecarFieldPaths(t *testing.T) {
	validation := &sharedValidation{ctx: context.Background(), mgr: newGroveTopologyTestManager(t)}
	fldPath := field.NewPath("spec", "services").Key("frontend")
	frontendSidecar := &nvidiacomv1alpha1.FrontendSidecarSpec{
		Image: "frontend:latest",
		Envs:  []corev1.EnvVar{{Name: "TOKEN", Value: "do-not-leak-this-value"}},
	}
	spec := &nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{RuntimeVersionOverride: "1.1.0", FrontendSidecar: frontendSidecar, ExtraPodSpec: &nvidiacomv1alpha1.ExtraPodSpec{MainContainer: &corev1.Container{Image: "registry.example/runtime:1.1.0"}}}
	errs := validation.validateDynamoComponentDeploymentSharedSpecV1alpha1(spec, fldPath, "dynamo", nil, false)
	assertFieldPaths(t, errs, nil)
	spec.ExtraPodSpec = &nvidiacomv1alpha1.ExtraPodSpec{MainContainer: &corev1.Container{Image: "registry.example/runtime:1.1.0"}, PodSpec: &corev1.PodSpec{}}
	errs = validation.validateDynamoComponentDeploymentSharedSpecV1alpha1(spec, fldPath, "dynamo", nil, false)
	assertFieldPaths(t, errs, nil)
	spec.ExtraPodSpec.PodSpec.Containers = []corev1.Container{{Name: consts.FrontendSidecarContainerName}}
	errs = validation.validateDynamoComponentDeploymentSharedSpecV1alpha1(spec, fldPath, "dynamo", nil, false)
	assertFieldPaths(t, errs, []string{"spec.services[frontend].frontendSidecar"})
	if errs[0].BadValue != "" {
		t.Fatalf("error BadValue = %#v, want an empty non-sensitive scalar", errs[0].BadValue)
	}
	if strings.Contains(errs.ToAggregate().Error(), "do-not-leak-this-value") {
		t.Fatalf("error = %q, must not expose frontend sidecar environment values", errs.ToAggregate())
	}
}

func TestValidateExperimentalSpecDoesNotExposePodTemplate(t *testing.T) {
	validation := &sharedValidation{ctx: context.Background(), mgr: newGroveTopologyTestManager(t)}
	fldPath := field.NewPath("spec", "components").Index(0).Child("experimental")
	gms := &nvidiacomv1beta1.GPUMemoryServiceSpec{
		ExtraClientPods: []nvidiacomv1beta1.GMSClientPodSpec{{
			Name: "client",
			PodTemplate: corev1.PodTemplateSpec{Spec: corev1.PodSpec{Containers: []corev1.Container{{
				Name: consts.MainContainerName,
				Env:  []corev1.EnvVar{{Name: "TOKEN", Value: "do-not-leak-this-value"}},
			}}}},
		}},
	}

	errs := validation.validateExperimentalSpec(
		&nvidiacomv1beta1.ExperimentalSpec{GPUMemoryService: gms},
		fldPath,
		experimentalSpecValidationOptions{
			componentType: nvidiacomv1beta1.ComponentTypeWorker,
			grovePathway:  true,
		},
	)
	assertFieldPaths(t, errs, []string{"spec.components[0].experimental.gpuMemoryService"})
	if errs[0].BadValue != "" {
		t.Fatalf("error BadValue = %#v, want an empty non-sensitive scalar", errs[0].BadValue)
	}
	if strings.Contains(errs.ToAggregate().Error(), "do-not-leak-this-value") {
		t.Fatalf("error = %q, must not expose GPU memory service pod template values", errs.ToAggregate())
	}
}

func TestValidateDynamoComponentDeploymentSharedSpecV1alpha1WarningsAndErrors(t *testing.T) {
	legacyNamespace := "legacy"
	spec := &nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
		DynamoNamespace:        &legacyNamespace,
		RuntimeVersionOverride: "1.1.0",
		ExtraPodSpec:           &nvidiacomv1alpha1.ExtraPodSpec{MainContainer: &corev1.Container{Image: "registry.example/runtime:1.1.0"}},
		Annotations: map[string]string{
			consts.KubeAnnotationVLLMDistributedExecutorBackend: "invalid",
		},
	}

	//nolint:staticcheck // SA1019: Intentionally testing the deprecated compatibility warning.
	spec.Autoscaling = &nvidiacomv1alpha1.Autoscaling{Enabled: true}
	fldPath := field.NewPath("spec", "services").Key("worker")
	validation := &sharedValidation{ctx: context.Background(), mgr: newGroveTopologyTestManager(t)}

	errs := validation.validateDynamoComponentDeploymentSharedSpecV1alpha1(spec, fldPath, "replacement", nil, false)
	if len(validation.warnings) != 2 {
		t.Fatalf("warnings = %v, want 2 compatibility warnings", validation.warnings)
	}
	if !strings.Contains(validation.warnings[0], "spec.services[worker].dynamoNamespace") ||
		!strings.Contains(validation.warnings[1], "spec.services[worker].autoscaling") {
		t.Fatalf("warnings = %v, want structural field paths", validation.warnings)
	}
	assertFieldPaths(t, errs, []string{
		"spec.services[worker].annotations[nvidia.com/vllm-distributed-executor-backend]",
	})
}
