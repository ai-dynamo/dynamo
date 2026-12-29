/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package dgdrrunpublisher

import (
	"testing"

	v1beta1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/common"
	"github.com/google/go-cmp/cmp"
	"github.com/stretchr/testify/require"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"sigs.k8s.io/yaml"
)

func TestCandidateHuggingFaceToken(t *testing.T) {
	t.Log("Decode a Candidate with conventional, explicit, and unrelated environment sources")
	dgd, _, err := decodeManifest("candidate", headerAndContainers(`
        - name: main
          envFrom:
          - secretRef:
              name: hf-token-secret
          - configMapRef:
              name: preserved
        - name: explicit
          env:
          - name: HF_TOKEN
            valueFrom:
              secretKeyRef:
                name: other-token
                key: custom-key
          envFrom:
          - secretRef:
              name: hf-token-secret
        - name: prefixed
          envFrom:
          - prefix: OTHER_
            secretRef:
              name: hf-token-secret
        - name: unrelated
          envFrom:
          - secretRef:
              name: another-secret
`))
	if err != nil {
		t.Fatalf("decode Candidate: %v", err)
	}

	t.Log("Scope the conventional credential to one optional key and preserve other sources")
	if err := setCandidateHuggingFaceToken(dgd, nil); err != nil {
		t.Fatalf("prepare credential: %v", err)
	}

	var want map[string]any
	if err := yaml.Unmarshal([]byte(headerAndContainers(`
        - name: main
          env:
          - name: HF_TOKEN
            valueFrom:
              secretKeyRef:
                name: hf-token-secret
                key: HF_TOKEN
                optional: true
          envFrom:
          - configMapRef:
              name: preserved
        - name: explicit
          env:
          - name: HF_TOKEN
            valueFrom:
              secretKeyRef:
                name: other-token
                key: custom-key
        - name: prefixed
          envFrom:
          - prefix: OTHER_
            secretRef:
              name: hf-token-secret
        - name: unrelated
          envFrom:
          - secretRef:
              name: another-secret
`)), &want); err != nil {
		t.Fatalf("decode expected DGD: %v", err)
	}
	if diff := cmp.Diff(want, dgd.Object); diff != "" {
		t.Fatalf("Candidate credential differs (-want +got):\n%s", diff)
	}
}

func TestCandidateHuggingFaceTokenForLegacyPlanner(t *testing.T) {
	const manifest = `apiVersion: nvidia.com/v1alpha1
kind: DynamoGraphDeployment
spec:
  services:
    Planner:
      componentType: planner
      envFromSecret: hf-token-secret
      extraPodSpec:
        mainContainer:
          image: registry.example/planner:1.6.0
`
	dgd, _, err := decodeManifest("candidate", manifest)
	require.NoError(t, err)
	require.NoError(t, setCandidateHuggingFaceToken(dgd, nil))

	var deployment v1beta1.DynamoGraphDeployment
	require.NoError(t, runtime.DefaultUnstructuredConverter.FromUnstructured(dgd.Object, &deployment))
	require.Len(t, deployment.Spec.Components, 1)
	planner := deployment.Spec.Components[0]
	require.Equal(t, v1beta1.ComponentTypePlanner, planner.ComponentType)
	require.NotNil(t, planner.PodTemplate)
	require.Len(t, planner.PodTemplate.Spec.Containers, 1)
	container := planner.PodTemplate.Spec.Containers[0]
	require.Equal(t, []corev1.EnvVar{common.HuggingFaceTokenEnv()}, container.Env)
	require.Empty(t, container.EnvFrom)
}

func headerAndContainers(containers string) string {
	return `apiVersion: nvidia.com/v1beta1
kind: DynamoGraphDeployment
metadata:
  name: candidate
spec:
  components:
  - name: Worker
    type: worker
    podTemplate:
      spec:
        containers:` + containers
}
