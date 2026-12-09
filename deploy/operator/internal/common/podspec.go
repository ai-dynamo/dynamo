/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package common

import corev1 "k8s.io/api/core/v1"

// FindContainerByName returns the first container with the given name.
func FindContainerByName(containers []corev1.Container, name string) *corev1.Container {
	for i := range containers {
		if containers[i].Name == name {
			return &containers[i]
		}
	}
	return nil
}

// HuggingFaceTokenSecret is the conventional namespace-local model download credential.
const HuggingFaceTokenSecret = "hf-token-secret"

// HuggingFaceTokenEnv returns the optional binding for the conventional Hugging Face credential.
func HuggingFaceTokenEnv() corev1.EnvVar {
	return corev1.EnvVar{
		Name: "HF_TOKEN",
		ValueFrom: &corev1.EnvVarSource{
			SecretKeyRef: &corev1.SecretKeySelector{
				Name:     HuggingFaceTokenSecret,
				Key:      "HF_TOKEN",
				Optional: new(true),
			},
		},
	}
}
