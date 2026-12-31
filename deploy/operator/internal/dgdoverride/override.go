/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Package dgdoverride applies versioned partial overrides to complete
// DynamoGraphDeployment blueprints.
package dgdoverride

import (
	"fmt"
	"sort"
	"strings"

	nvidiacomv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1alpha1"
	nvidiacomv1beta1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	apixv1 "k8s.io/apiextensions-apiserver/pkg/apis/apiextensions/v1"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
)

var (
	alphaGVK = nvidiacomv1alpha1.DynamoGraphDeploymentGVK
	betaGVK  = nvidiacomv1beta1.DynamoGraphDeploymentGVK
)

type deprecatedDGDOverrideTarget struct {
	backendFramework string
	replacementHint  string
	candidates       []string
}

// Keep migration guidance and topology-aware translation candidates together.
var deprecatedDGDOverrideTargets = map[string]deprecatedDGDOverrideTarget{
	"VllmWorker": {
		backendFramework: "vllm",
		replacementHint:  "worker",
		candidates:       []string{"worker"},
	},
	"VllmPrefillWorker": {
		backendFramework: "vllm",
		replacementHint:  "prefill",
		candidates:       []string{"prefill"},
	},
	"VllmDecodeWorker": {
		backendFramework: "vllm",
		replacementHint:  "worker (aggregate) or decode (disaggregated)",
		candidates:       []string{"worker", "decode"},
	},
	"TRTLLMPrefillWorker": {
		backendFramework: "trtllm",
		replacementHint:  "prefill",
		candidates:       []string{"prefill"},
	},
	"TRTLLMDecodeWorker": {
		backendFramework: "trtllm",
		replacementHint:  "decode",
		candidates:       []string{"decode"},
	},
	"SGLangPrefillWorker": {
		backendFramework: "sglang",
		replacementHint:  "prefill",
		candidates:       []string{"prefill"},
	},
	"SGLangDecodeWorker": {
		backendFramework: "sglang",
		replacementHint:  "worker (aggregate) or decode (disaggregated)",
		candidates:       []string{"worker", "decode"},
	},
	"SglangPrefillWorker": {
		backendFramework: "sglang",
		replacementHint:  "prefill",
		candidates:       []string{"prefill"},
	},
	"SglangDecodeWorker": {
		backendFramework: "sglang",
		replacementHint:  "worker (aggregate) or decode (disaggregated)",
		candidates:       []string{"worker", "decode"},
	},
}

// DeprecatedDGDOverrideTargetReplacementHint returns migration guidance for a deprecated target name.
func DeprecatedDGDOverrideTargetReplacementHint(name string) (string, bool) {
	target, found := deprecatedDGDOverrideTargets[name]
	if !found {
		return "", false
	}
	return target.replacementHint, true
}

// Warning describes a non-fatal compatibility translation or sanitization
// applied while preserving the generated blueprint identity and topology.
type Warning struct {
	Path    string
	Message string

	// Discarded reports sanitization that strict callers must reject atomically.
	Discarded bool
}

func (w Warning) String() string {
	if w.Path == "" {
		return w.Message
	}
	return w.Path + ": " + w.Message
}

// TargetNotFoundError identifies an override entry absent from the generated topology.
type TargetNotFoundError struct {
	Target string
}

func (e *TargetNotFoundError) Error() string {
	return fmt.Sprintf("override target %q is not present in the generated blueprint", e.Target)
}

// ApplyStrict applies a v1beta1 override atomically and rejects any discarded fields.
// It returns the merged DGD and the prepared override with canonical component names.
// Both inputs must be non-nil. Neither input is mutated, including when application fails.
func ApplyStrict(blueprint, override *unstructured.Unstructured) (*unstructured.Unstructured, *unstructured.Unstructured, error) {
	if override.GroupVersionKind() != betaGVK {
		return nil, nil, fmt.Errorf("override must be %s %s", betaGVK.GroupVersion(), betaGVK.Kind)
	}

	// The compatibility merge may translate legacy names, but strict callers never lose fields.
	merged, prepared, warnings, err := apply(blueprint, override)
	if err != nil {
		return nil, nil, err
	}
	for _, warning := range warnings {
		if warning.Discarded {
			return nil, nil, fmt.Errorf("override %s: %s", warning.Path, warning.Message)
		}
	}
	return merged, prepared, nil
}

// Apply overlays a partial DGD override onto a complete DGD blueprint.
//
// The merge happens in the override's API version. If the versions differ,
// Apply converts the complete blueprint before merging and converts the
// complete result back afterward. The returned object therefore always has
// the same GVK as blueprint. Neither input is mutated. Structural schema
// validation runs here; admission defaults and CEL validation remain the API
// server's responsibility when the resulting DGD is submitted.
func Apply(
	blueprint *unstructured.Unstructured,
	override *unstructured.Unstructured,
) (*unstructured.Unstructured, []Warning, error) {
	merged, _, warnings, err := apply(blueprint, override)
	return merged, warnings, err
}

// apply also returns the exact partial object passed to the structural merge.
func apply(
	blueprint, override *unstructured.Unstructured,
) (*unstructured.Unstructured, *unstructured.Unstructured, []Warning, error) {
	blueprintGVK, err := validateDGD(blueprint, "blueprint")
	if err != nil {
		return nil, nil, nil, err
	}
	overrideGVK, err := validateDGD(override, "override")
	if err != nil {
		return nil, nil, nil, err
	}
	schemas, err := loadDGDSchemas()
	if err != nil {
		return nil, nil, nil, err
	}

	crossVersion := blueprintGVK != overrideGVK
	if crossVersion {
		if _, err := schemas.typeConverter.ObjectToTyped(blueprint); err != nil {
			return nil, nil, nil, fmt.Errorf("validate %s blueprint before conversion: %w", blueprintGVK.GroupVersion(), err)
		}
	}

	working := blueprint.DeepCopy()
	if crossVersion {
		working, err = convertDGD(working, overrideGVK)
		if err != nil {
			return nil, nil, nil, fmt.Errorf(
				"convert complete blueprint from %s to %s: %w",
				blueprintGVK.GroupVersion(),
				overrideGVK.GroupVersion(),
				err,
			)
		}
	}

	partial, warnings, err := prepareOverride(
		working,
		override,
		overrideGVK,
		schemas.rootByAPIVersion[overrideGVK.Version],
	)
	if err != nil {
		return nil, nil, warnings, err
	}

	baseTyped, err := schemas.typeConverter.ObjectToTyped(working)
	if err != nil {
		return nil, nil, warnings, fmt.Errorf("validate %s blueprint for merge: %w", overrideGVK.GroupVersion(), err)
	}
	partialTyped, err := schemas.typeConverter.ObjectToTyped(partial)
	if err != nil {
		return nil, nil, warnings, fmt.Errorf("validate %s override: %w", overrideGVK.GroupVersion(), err)
	}
	mergedTyped, err := baseTyped.Merge(partialTyped)
	if err != nil {
		return nil, nil, warnings, fmt.Errorf("merge %s override: %w", overrideGVK.GroupVersion(), err)
	}
	mergedObject, err := schemas.typeConverter.TypedToObject(mergedTyped)
	if err != nil {
		return nil, nil, warnings, fmt.Errorf("materialize merged %s DGD: %w", overrideGVK.GroupVersion(), err)
	}
	merged, ok := mergedObject.(*unstructured.Unstructured)
	if !ok {
		return nil, nil, warnings, fmt.Errorf("materialize merged DGD: expected unstructured object, got %T", mergedObject)
	}
	merged.SetGroupVersionKind(overrideGVK)

	if crossVersion {
		merged, err = convertDGD(merged, blueprintGVK)
		if err != nil {
			return nil, nil, warnings, fmt.Errorf(
				"convert complete merged DGD from %s back to %s: %w",
				overrideGVK.GroupVersion(),
				blueprintGVK.GroupVersion(),
				err,
			)
		}
		merged.SetGroupVersionKind(blueprintGVK)
		if _, err := schemas.typeConverter.ObjectToTyped(merged); err != nil {
			return nil, nil, warnings, fmt.Errorf("validate final %s DGD: %w", blueprintGVK.GroupVersion(), err)
		}
	}
	return merged, partial, warnings, nil
}

func validateDGD(object *unstructured.Unstructured, role string) (schema.GroupVersionKind, error) {
	if object == nil {
		return schema.GroupVersionKind{}, fmt.Errorf("%s must not be nil", role)
	}
	gvk := object.GroupVersionKind()
	if gvk == alphaGVK || gvk == betaGVK {
		return gvk, nil
	}
	return schema.GroupVersionKind{}, fmt.Errorf(
		"%s must be %s or %s, got apiVersion %q kind %q",
		role,
		alphaGVK.GroupVersion(),
		betaGVK.GroupVersion(),
		object.GetAPIVersion(),
		object.GetKind(),
	)
}

func convertDGD(object *unstructured.Unstructured, target schema.GroupVersionKind) (*unstructured.Unstructured, error) {
	source := object.GroupVersionKind()
	var converted runtime.Object
	switch {
	case source == alphaGVK && target == betaGVK:
		alpha := &nvidiacomv1alpha1.DynamoGraphDeployment{}
		if err := runtime.DefaultUnstructuredConverter.FromUnstructured(object.Object, alpha); err != nil {
			return nil, fmt.Errorf("decode alpha DGD: %w", err)
		}
		beta := &nvidiacomv1beta1.DynamoGraphDeployment{}
		if err := alpha.ConvertTo(beta); err != nil {
			return nil, fmt.Errorf("convert alpha DGD to beta: %w", err)
		}
		converted = beta
	case source == betaGVK && target == alphaGVK:
		beta := &nvidiacomv1beta1.DynamoGraphDeployment{}
		if err := runtime.DefaultUnstructuredConverter.FromUnstructured(object.Object, beta); err != nil {
			return nil, fmt.Errorf("decode beta DGD: %w", err)
		}
		alpha := &nvidiacomv1alpha1.DynamoGraphDeployment{}
		if err := alpha.ConvertFrom(beta); err != nil {
			return nil, fmt.Errorf("convert beta DGD to alpha: %w", err)
		}
		converted = alpha
	default:
		return nil, fmt.Errorf("unsupported DGD conversion from %s to %s", source, target)
	}

	content, err := runtime.DefaultUnstructuredConverter.ToUnstructured(converted)
	if err != nil {
		return nil, fmt.Errorf("encode converted DGD: %w", err)
	}
	result := &unstructured.Unstructured{Object: content}
	result.SetGroupVersionKind(target)
	return result, nil
}

func prepareOverride(
	blueprint *unstructured.Unstructured,
	override *unstructured.Unstructured,
	gvk schema.GroupVersionKind,
	rootSchema *apixv1.JSONSchemaProps,
) (*unstructured.Unstructured, []Warning, error) {
	partial := override.DeepCopy()
	if _, found := partial.Object["status"]; found {
		return nil, nil, fmt.Errorf("override status is not supported")
	}
	warnings, err := sanitizeMetadata(partial)
	if err != nil {
		return nil, warnings, err
	}
	if err := rejectNullValues(partial.Object, "", rootSchema); err != nil {
		return nil, warnings, err
	}

	// Read the generated backend once so legacy aliases cannot cross backend boundaries.
	backendFramework, _, err := unstructured.NestedString(blueprint.Object, "spec", "backendFramework")
	if err != nil {
		return nil, warnings, fmt.Errorf("blueprint spec.backendFramework must be a string: %w", err)
	}

	switch gvk {
	case alphaGVK:
		more, err := prepareAlphaServices(blueprint, partial, backendFramework)
		warnings = append(warnings, more...)
		if err != nil {
			return nil, warnings, err
		}
	case betaGVK:
		more, err := prepareBetaComponents(blueprint, partial, backendFramework)
		warnings = append(warnings, more...)
		if err != nil {
			return nil, warnings, err
		}
	default:
		return nil, warnings, fmt.Errorf("unsupported override GVK %s", gvk)
	}

	return partial, warnings, nil
}

func sanitizeMetadata(override *unstructured.Unstructured) ([]Warning, error) {
	metadata, found, err := unstructured.NestedMap(override.Object, "metadata")
	if err != nil {
		return nil, fmt.Errorf("override metadata must be an object: %w", err)
	}
	if !found {
		return nil, nil
	}

	allowed := map[string]any{}
	for _, key := range []string{"annotations", "labels"} {
		if value, ok := metadata[key]; ok {
			allowed[key] = value
		}
	}
	warnings := make([]Warning, 0, 2)
	// Cross-version conversion stores round-trip state in reserved annotations.
	// Letting an override replace it could silently corrupt preserved fields.
	if value, ok := allowed["annotations"]; ok {
		if annotations, ok := value.(map[string]any); ok {
			reserved := make([]string, 0)
			for key := range annotations {
				if nvidiacomv1alpha1.IsDynamoGraphDeploymentConversionAnnotation(key) {
					reserved = append(reserved, key)
					delete(annotations, key)
				}
			}
			sort.Strings(reserved)
			if len(annotations) == 0 {
				delete(allowed, "annotations")
			}
			if len(reserved) > 0 {
				warnings = append(warnings, Warning{
					Discarded: true,
					Path:      "metadata.annotations",
					Message:   "ignored reserved operator keys: " + strings.Join(reserved, ", "),
				})
			}
		}
	}

	ignored := make([]string, 0, len(metadata))
	for key := range metadata {
		if key != "annotations" && key != "labels" {
			ignored = append(ignored, key)
		}
	}
	sort.Strings(ignored)

	if len(allowed) == 0 {
		unstructured.RemoveNestedField(override.Object, "metadata")
	} else if err := unstructured.SetNestedMap(override.Object, allowed, "metadata"); err != nil {
		return nil, fmt.Errorf("sanitize override metadata: %w", err)
	}
	if len(ignored) == 0 {
		return warnings, nil
	}
	warnings = append([]Warning{{
		Discarded: true,
		Path:      "metadata",
		Message:   "ignored identity/runtime fields: " + strings.Join(ignored, ", "),
	}}, warnings...)
	return warnings, nil
}

func rejectNullValues(value any, path string, openAPISchema *apixv1.JSONSchemaProps) error {
	if value == nil {
		if isUntypedPreservedSchema(openAPISchema) {
			return nil
		}
		return fmt.Errorf("override %s must not be null; field deletion is not supported", path)
	}

	switch typed := value.(type) {
	case map[string]any:
		keys := make([]string, 0, len(typed))
		for key := range typed {
			keys = append(keys, key)
		}
		sort.Strings(keys)
		for _, key := range keys {
			childPath := key
			if path != "" {
				childPath = path + "." + key
			}
			childSchema, opaque := schemaForMapKey(openAPISchema, key)
			if opaque {
				continue
			}
			if err := rejectNullValues(typed[key], childPath, childSchema); err != nil {
				return err
			}
		}
	case []any:
		var itemSchema *apixv1.JSONSchemaProps
		if openAPISchema != nil && openAPISchema.Items != nil {
			itemSchema = openAPISchema.Items.Schema
		}
		for i, item := range typed {
			childPath := fmt.Sprintf("%s[%d]", path, i)
			if err := rejectNullValues(item, childPath, itemSchema); err != nil {
				return err
			}
		}
	}
	return nil
}

func schemaForMapKey(
	openAPISchema *apixv1.JSONSchemaProps,
	key string,
) (*apixv1.JSONSchemaProps, bool) {
	if openAPISchema == nil {
		return nil, false
	}
	if property, found := openAPISchema.Properties[key]; found {
		return &property, false
	}
	if openAPISchema.AdditionalProperties != nil {
		if openAPISchema.AdditionalProperties.Schema != nil {
			return openAPISchema.AdditionalProperties.Schema, false
		}
		if openAPISchema.AdditionalProperties.Allows {
			return nil, true
		}
	}
	if openAPISchema.XPreserveUnknownFields != nil && *openAPISchema.XPreserveUnknownFields {
		return nil, true
	}
	return nil, false
}

func isUntypedPreservedSchema(openAPISchema *apixv1.JSONSchemaProps) bool {
	return openAPISchema != nil &&
		openAPISchema.XPreserveUnknownFields != nil &&
		*openAPISchema.XPreserveUnknownFields &&
		openAPISchema.Type == ""
}

func prepareAlphaServices(
	blueprint *unstructured.Unstructured,
	override *unstructured.Unstructured,
	backendFramework string,
) ([]Warning, error) {
	baseServices, _, err := unstructured.NestedMap(blueprint.Object, "spec", "services")
	if err != nil {
		return nil, fmt.Errorf("alpha blueprint spec.services must be an object: %w", err)
	}
	overrideServices, found, err := unstructured.NestedMap(override.Object, "spec", "services")
	if err != nil {
		return nil, fmt.Errorf("alpha override spec.services must be an object: %w", err)
	}
	if !found {
		return nil, nil
	}

	// Resolve map keys in deterministic order so warnings and failures are stable.
	names := make([]string, 0, len(overrideServices))
	for name := range overrideServices {
		names = append(names, name)
	}
	sort.Strings(names)

	baseNames := make(map[string]struct{}, len(baseServices))
	for name := range baseServices {
		baseNames[name] = struct{}{}
	}

	// Rebuild the sparse service map with every target matched or translated.
	resolvedServices := make(map[string]any, len(overrideServices))
	resolvedSources := make(map[string]string, len(overrideServices))
	warnings := make([]Warning, 0)
	for _, name := range names {
		resolvedName, translated, err := resolveDGDOverrideTarget(baseNames, backendFramework, name)
		if err != nil {
			return warnings, fmt.Errorf("spec.services.%s: %w", name, err)
		}
		if previous, exists := resolvedSources[resolvedName]; exists {
			return warnings, fmt.Errorf(
				"spec.services.%s: override targets %q and %q both resolve to generated service %q",
				name,
				previous,
				name,
				resolvedName,
			)
		}

		service := overrideServices[name]
		if translated {
			warnings = append(warnings, deprecatedTargetTranslationWarning("spec.services."+name, name, resolvedName))
		}
		if resolvedName != "Frontend" && resolvedName != "Planner" {
			if err := appendAlphaWorkerArgs(baseServices[resolvedName], service); err != nil {
				return warnings, fmt.Errorf("spec.services.%s.extraPodSpec.mainContainer.args: %w", name, err)
			}
		}
		resolvedServices[resolvedName] = service
		resolvedSources[resolvedName] = name
	}

	if err := unstructured.SetNestedMap(override.Object, resolvedServices, "spec", "services"); err != nil {
		return warnings, fmt.Errorf("prepare alpha override services: %w", err)
	}
	return warnings, nil
}

// appendAlphaWorkerArgs preserves the legacy v1alpha1 profiler contract, where
// worker args extend the generated command line. V1beta1 intentionally follows
// the CRD's atomic-list semantics and replaces container args instead.
func appendAlphaWorkerArgs(baseValue, overrideValue any) error {
	base, ok := baseValue.(map[string]any)
	if !ok {
		return fmt.Errorf("blueprint service must be an object, got %T", baseValue)
	}
	partial, ok := overrideValue.(map[string]any)
	if !ok {
		return fmt.Errorf("override service must be an object, got %T", overrideValue)
	}

	overrideArgs, found, err := unstructured.NestedStringSlice(
		partial,
		"extraPodSpec",
		"mainContainer",
		"args",
	)
	if err != nil {
		return fmt.Errorf("must be a list of strings: %w", err)
	}
	if !found {
		return nil
	}
	baseArgs, _, err := unstructured.NestedStringSlice(
		base,
		"extraPodSpec",
		"mainContainer",
		"args",
	)
	if err != nil {
		return fmt.Errorf("blueprint value must be a list of strings: %w", err)
	}
	combined := append(append([]string(nil), baseArgs...), overrideArgs...)
	if err := unstructured.SetNestedStringSlice(
		partial,
		combined,
		"extraPodSpec",
		"mainContainer",
		"args",
	); err != nil {
		return fmt.Errorf("set combined arguments: %w", err)
	}
	return nil
}

func prepareBetaComponents(
	blueprint *unstructured.Unstructured,
	override *unstructured.Unstructured,
	backendFramework string,
) ([]Warning, error) {
	baseComponents, _, err := unstructured.NestedSlice(blueprint.Object, "spec", "components")
	if err != nil {
		return nil, fmt.Errorf("beta blueprint spec.components must be a list: %w", err)
	}
	overrideComponents, found, err := unstructured.NestedSlice(override.Object, "spec", "components")
	if err != nil {
		return nil, fmt.Errorf("beta override spec.components must be a list: %w", err)
	}
	if !found {
		return nil, nil
	}

	// Index generated components once for target resolution and merge preparation.
	baseByName := make(map[string]map[string]any, len(baseComponents))
	baseNames := make(map[string]struct{}, len(baseComponents))
	for i, value := range baseComponents {
		component, ok := value.(map[string]any)
		if !ok {
			return nil, fmt.Errorf("beta blueprint spec.components[%d] must be an object, got %T", i, value)
		}
		name, ok := component["name"].(string)
		if !ok || name == "" {
			return nil, fmt.Errorf("beta blueprint spec.components[%d].name must be a non-empty string", i)
		}
		baseByName[name] = component
		baseNames[name] = struct{}{}
	}

	// Resolve every sparse component entry before structural merge can consume it.
	filtered := make([]any, 0, len(overrideComponents))
	resolvedSources := make(map[string]string, len(overrideComponents))
	warnings := make([]Warning, 0)
	for i, value := range overrideComponents {
		component, ok := value.(map[string]any)
		if !ok {
			return warnings, fmt.Errorf("beta override spec.components[%d] must be an object, got %T", i, value)
		}
		name, ok := component["name"].(string)
		if !ok || name == "" {
			return warnings, fmt.Errorf("beta override spec.components[%d].name must be a non-empty string", i)
		}

		resolvedName, translated, err := resolveDGDOverrideTarget(baseNames, backendFramework, name)
		if err != nil {
			return warnings, fmt.Errorf("spec.components[name=%s]: %w", name, err)
		}
		if previous, exists := resolvedSources[resolvedName]; exists {
			return warnings, fmt.Errorf(
				"spec.components[name=%s]: override targets %q and %q both resolve to generated component %q",
				name,
				previous,
				name,
				resolvedName,
			)
		}
		if translated {
			component["name"] = resolvedName
			warnings = append(warnings, deprecatedTargetTranslationWarning(
				fmt.Sprintf("spec.components[name=%s]", name),
				name,
				resolvedName,
			))
		}

		// Materialize explicit append directives before structural merge consumes them.
		if err := materializeBetaContainerArgsAppends(component, baseByName[resolvedName], i); err != nil {
			return warnings, err
		}
		filtered = append(filtered, component)
		resolvedSources[resolvedName] = name
	}

	if err := unstructured.SetNestedSlice(override.Object, filtered, "spec", "components"); err != nil {
		return warnings, fmt.Errorf("prepare beta override components: %w", err)
	}
	return warnings, nil
}

func resolveDGDOverrideTarget(
	baseNames map[string]struct{},
	backendFramework string,
	name string,
) (string, bool, error) {
	if _, exists := baseNames[name]; exists {
		return name, false, nil
	}

	deprecated, found := deprecatedDGDOverrideTargets[name]
	if !found {
		return "", false, &TargetNotFoundError{Target: name}
	}
	if deprecated.backendFramework != backendFramework {
		return "", false, fmt.Errorf(
			"deprecated override target %q belongs to backend %q and cannot be translated for generated backend %q",
			name,
			deprecated.backendFramework,
			backendFramework,
		)
	}

	// Match legacy aliases only against targets present in the selected topology.
	matches := make([]string, 0, len(deprecated.candidates))
	for _, candidate := range deprecated.candidates {
		if _, exists := baseNames[candidate]; exists {
			matches = append(matches, candidate)
		}
	}

	switch len(matches) {
	case 0:
		return "", false, fmt.Errorf(
			"deprecated override target %q cannot be translated because the generated blueprint contains none of the compatible targets: %s",
			name,
			strings.Join(deprecated.candidates, ", "),
		)
	case 1:
		return matches[0], true, nil
	default:
		return "", false, fmt.Errorf(
			"deprecated override target %q cannot be translated unambiguously because the generated blueprint contains multiple compatible targets: %s",
			name,
			strings.Join(matches, ", "),
		)
	}
}

func deprecatedTargetTranslationWarning(path, oldName, newName string) Warning {
	return Warning{
		Path: path,
		Message: fmt.Sprintf(
			"deprecated override target %q translated to %q; use %q directly. Legacy-name translation will be removed in a future release",
			oldName,
			newName,
			newName,
		),
	}
}

func materializeBetaContainerArgsAppends(
	component map[string]any,
	baseComponent map[string]any,
	componentIndex int,
) error {
	// Read the override containers that may carry append directives.
	containers, found, err := unstructured.NestedSlice(
		component,
		"podTemplate",
		"spec",
		"containers",
	)
	if err != nil {
		return fmt.Errorf("beta override spec.components[%d].podTemplate.spec.containers must be a list: %w", componentIndex, err)
	}
	if !found {
		return nil
	}

	modified := false
	for containerIndex, value := range containers {
		// Require object-shaped containers before inspecting custom modifiers.
		container, ok := value.(map[string]any)
		if !ok {
			return fmt.Errorf("beta override spec.components[%d].podTemplate.spec.containers[%d] must be an object, got %T", componentIndex, containerIndex, value)
		}
		modifier, hasModifier := container["$patch"]
		if !hasModifier {
			continue
		}

		// Keep the modifier surface intentionally limited to args append.
		modifierMap, ok := modifier.(map[string]any)
		if !ok || len(modifierMap) != 1 || modifierMap["args"] != "append" {
			return fmt.Errorf("beta override spec.components[%d].podTemplate.spec.containers[%d].$patch only supports args: append", componentIndex, containerIndex)
		}
		name, ok := container["name"].(string)
		if !ok || name == "" {
			return fmt.Errorf("beta override spec.components[%d].podTemplate.spec.containers[%d].name must be a non-empty string when $patch is used", componentIndex, containerIndex)
		}

		// Resolve the target from the generated blueprint before combining arguments.
		baseContainer, err := betaBlueprintContainerByName(baseComponent, name, componentIndex)
		if err != nil {
			return err
		}
		if baseContainer == nil {
			return fmt.Errorf("beta override spec.components[%d].podTemplate.spec.containers[%d].name %q is not present in the generated blueprint", componentIndex, containerIndex, name)
		}

		// Require a non-empty string list for the arguments to append.
		args, found, err := unstructured.NestedStringSlice(container, "args")
		if err != nil {
			return fmt.Errorf("beta override spec.components[%d].podTemplate.spec.containers[%d].args must be a list of strings: %w", componentIndex, containerIndex, err)
		}
		if !found || len(args) == 0 {
			return fmt.Errorf("beta override spec.components[%d].podTemplate.spec.containers[%d].args must be non-empty when $patch args is append", componentIndex, containerIndex)
		}

		// Reject empty entries before materializing the combined argument list.
		for argIndex, arg := range args {
			if arg == "" {
				return fmt.Errorf("beta override spec.components[%d].podTemplate.spec.containers[%d].args[%d] must be non-empty when $patch args is append", componentIndex, containerIndex, argIndex)
			}
		}

		// Append only to an explicit base list so implicit operator or image defaults stay intact.
		baseArgs, found, err := unstructured.NestedStringSlice(baseContainer, "args")
		if err != nil {
			return fmt.Errorf("beta blueprint spec.components[%d] container %q args must be a list of strings: %w", componentIndex, name, err)
		}
		if !found {
			return fmt.Errorf("beta blueprint spec.components[%d] container %q must define args explicitly before they can be appended", componentIndex, name)
		}

		// Replace the directive with the complete list consumed by structural merge.
		combinedArgs := append(append([]string(nil), baseArgs...), args...)
		delete(container, "$patch")
		if err := unstructured.SetNestedStringSlice(container, combinedArgs, "args"); err != nil {
			return fmt.Errorf("prepare beta override component container args: %w", err)
		}
		containers[containerIndex] = container
		modified = true
	}
	if !modified {
		return nil
	}

	// Persist the transformed containers for the normal structural merge.
	if err := unstructured.SetNestedSlice(component, containers, "podTemplate", "spec", "containers"); err != nil {
		return fmt.Errorf("prepare beta override component containers: %w", err)
	}
	return nil
}

func betaBlueprintContainerByName(
	component map[string]any,
	name string,
	componentIndex int,
) (map[string]any, error) {
	// Append targets must already exist in the generated blueprint.
	containers, found, err := unstructured.NestedSlice(
		component,
		"podTemplate",
		"spec",
		"containers",
	)
	if err != nil {
		return nil, fmt.Errorf("beta blueprint spec.components[%d].podTemplate.spec.containers must be a list: %w", componentIndex, err)
	}
	if !found {
		return nil, nil
	}

	// Match containers by the same name key used by structural merge.
	for containerIndex, value := range containers {
		container, ok := value.(map[string]any)
		if !ok {
			return nil, fmt.Errorf("beta blueprint spec.components[%d].podTemplate.spec.containers[%d] must be an object, got %T", componentIndex, containerIndex, value)
		}
		if container["name"] == name {
			return container, nil
		}
	}
	return nil, nil
}
