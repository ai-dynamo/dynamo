/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package dgdrrunpublisher

import (
	"testing"

	"github.com/google/go-cmp/cmp"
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
	if err := setCandidateHuggingFaceToken(dgd); err != nil {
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
