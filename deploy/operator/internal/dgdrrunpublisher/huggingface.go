/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package dgdrrunpublisher

import (
	"fmt"
	"slices"

	"github.com/ai-dynamo/dynamo/deploy/operator/internal/common"
	commonconsts "github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/runtime"
)

// setCandidateHuggingFaceToken replaces conventional whole-Secret imports in generated container
// specs with the optional HF_TOKEN key. dgd must not be nil. A nil override means no user overrides.
func setCandidateHuggingFaceToken(dgd, override *unstructured.Unstructured) error {
	token := common.HuggingFaceTokenEnv()
	tokenEnv, err := runtime.DefaultUnstructuredConverter.ToUnstructured(&token)
	if err != nil {
		return fmt.Errorf("encode Hugging Face token reference: %w", err)
	}

	// Keep the DGD unstructured so admission still sees the original fields and validates them.
	var overrideSpec map[string]any
	if override != nil {
		overrideSpec, _ = override.Object["spec"].(map[string]any)
	}
	spec, _ := dgd.Object["spec"].(map[string]any)
	graphHasToken := namedDGDEntry(spec["env"], tokenEnv["name"]) != nil
	components, _ := spec["components"].([]any)
	for _, entry := range components {
		component, _ := entry.(map[string]any)
		overrideComponent := namedDGDEntry(overrideSpec["components"], component["name"])
		setPodTemplateHuggingFaceToken(component, overrideComponent, tokenEnv, graphHasToken)

		// Compound components may also specify separate Pod templates per role.
		roles, _ := component["roles"].([]any)
		for _, entry := range roles {
			role, _ := entry.(map[string]any)
			overrideRole := namedDGDEntry(overrideComponent["roles"], role["name"])
			setPodTemplateHuggingFaceToken(role, overrideRole, tokenEnv, graphHasToken)
		}
	}
	return nil
}

// namedDGDEntry finds an entry in a DGD list keyed by name.
// Absent and malformed inputs have no matching entry.
func namedDGDEntry(field, key any) map[string]any {
	name, _ := key.(string)
	if name == "" {
		return nil
	}
	entries, _ := field.([]any)
	for _, entry := range entries {
		obj, _ := entry.(map[string]any)
		if obj["name"] == name {
			return obj
		}
	}
	return nil
}

// setPodTemplateHuggingFaceToken visits the containers in a component or role's Pod template.
// A nil owner has no template to update. A nil override has no authored envFrom list.
func setPodTemplateHuggingFaceToken(owner, override, tokenEnv map[string]any, graphHasToken bool) {
	template, _ := owner["podTemplate"].(map[string]any)
	pod, _ := template["spec"].(map[string]any)
	overrideTemplate, _ := override["podTemplate"].(map[string]any)
	overridePod, _ := overrideTemplate["spec"].(map[string]any)
	for _, field := range []string{"containers", "initContainers"} {
		containers, _ := pod[field].([]any)
		for _, entry := range containers {
			container, _ := entry.(map[string]any)
			overrideContainer := namedDGDEntry(overridePod[field], container["name"])

			// envFrom is an atomic list, so an override owns the whole list.
			if _, authored := overrideContainer["envFrom"]; authored {
				continue
			}

			// Only the main container and the declared runtime sidecar inherit spec.env.
			inheritsGraph := (field == "containers" && container["name"] == commonconsts.MainContainerName) ||
				(field == "initContainers" && container["name"] == commonconsts.RuntimeContainerName)
			setContainerHuggingFaceToken(container, tokenEnv, graphHasToken && inheritsGraph)
		}
	}
}

// setContainerHuggingFaceToken changes only unprefixed imports of the conventional Secret.
// A nil container has no fields to update. Explicit container and graph bindings take precedence.
func setContainerHuggingFaceToken(container, tokenEnv map[string]any, graphHasToken bool) {
	sources, _ := container["envFrom"].([]any)
	env, _ := container["env"].([]any)
	if container["env"] != nil && env == nil {
		return
	}

	// A prefixed reference may populate different variables and stays intact.
	remaining := slices.DeleteFunc(sources, func(value any) bool {
		source, _ := value.(map[string]any)
		secretRef, _ := source["secretRef"].(map[string]any)
		_, optional := secretRef["optional"].(bool)
		return secretRef["name"] == common.HuggingFaceTokenSecret &&
			(len(secretRef) == 1 || len(secretRef) == 2 && optional) &&
			(len(source) == 1 || len(source) == 2 && source["prefix"] == "")
	})
	if len(remaining) == len(sources) {
		return
	}
	if len(remaining) == 0 {
		delete(container, "envFrom")
	} else {
		container["envFrom"] = remaining
	}

	if !graphHasToken && namedDGDEntry(env, tokenEnv["name"]) == nil {
		// Keep the token available to dependent variables that used to read it from envFrom.
		container["env"] = slices.Insert(env, 0, runtime.DeepCopyJSONValue(tokenEnv))
	}
}
