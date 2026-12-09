/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package dgdrrunpublisher

import (
	"fmt"
	"slices"

	"github.com/ai-dynamo/dynamo/deploy/operator/internal/common"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/runtime"
)

// setCandidateHuggingFaceToken replaces conventional whole-Secret imports in generated container
// specs with the optional HF_TOKEN key. dgd must not be nil.
func setCandidateHuggingFaceToken(dgd *unstructured.Unstructured) error {
	token := common.HuggingFaceTokenEnv()
	tokenEnv, err := runtime.DefaultUnstructuredConverter.ToUnstructured(&token)
	if err != nil {
		return fmt.Errorf("encode Hugging Face token reference: %w", err)
	}

	// Keep the DGD unstructured so admission still sees the original fields and validates them.
	spec, _ := dgd.Object["spec"].(map[string]any)
	components, _ := spec["components"].([]any)
	for _, entry := range components {
		component, _ := entry.(map[string]any)
		setPodTemplateHuggingFaceToken(component, tokenEnv)

		// Compound components may also specify separate Pod templates per role.
		roles, _ := component["roles"].([]any)
		for _, entry := range roles {
			role, _ := entry.(map[string]any)
			setPodTemplateHuggingFaceToken(role, tokenEnv)
		}
	}
	return nil
}

// setPodTemplateHuggingFaceToken visits the containers in a component or role's Pod template.
// A nil owner has no template to update.
func setPodTemplateHuggingFaceToken(owner, tokenEnv map[string]any) {
	template, _ := owner["podTemplate"].(map[string]any)
	pod, _ := template["spec"].(map[string]any)
	for _, field := range []string{"containers", "initContainers"} {
		containers, _ := pod[field].([]any)
		for _, entry := range containers {
			container, _ := entry.(map[string]any)
			setContainerHuggingFaceToken(container, tokenEnv)
		}
	}
}

// setContainerHuggingFaceToken changes only unprefixed imports of the conventional Secret.
// A nil container has no fields to update. An explicit HF_TOKEN binding takes precedence.
func setContainerHuggingFaceToken(container, tokenEnv map[string]any) {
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

	// Preserve a token the renderer supplied explicitly.
	for _, value := range env {
		entry, _ := value.(map[string]any)
		if entry["name"] == tokenEnv["name"] {
			return
		}
	}
	container["env"] = append(env, runtime.DeepCopyJSON(tokenEnv))
}
