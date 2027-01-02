/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package validation_test

import (
	"fmt"
	"testing"

	apivalidation "k8s.io/apimachinery/pkg/api/validation"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/util/validation/field"

	"github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
)

// rolloutStrategyMarkerDGDAdmissionCases checks that only the operator can add
// the rollout strategy migration marker, and that no caller can change or remove it.
func rolloutStrategyMarkerDGDAdmissionCases(t *testing.T) []dgdAdmissionTestCase {
	t.Helper()
	markerKey := consts.AnnotationWorkerHashExcludesRolloutStrategy
	markerPath := field.NewPath("metadata", "annotations").Key(markerKey)
	var tests []dgdAdmissionTestCase
	for _, terminating := range []bool{false, true} {
		for _, username := range []string{"system:serviceaccount:default:regular-user", admissionOperatorPrincipal} {
			for _, transition := range []string{"set true", "set other", "unchanged", "replace", "remove"} {
				old := betaDGDForAdmission(nil)
				if terminating {
					old = betaTerminatingDGDForAdmission(nil)
				}
				if old.Annotations == nil {
					old.Annotations = map[string]string{}
				}
				old.Annotations["example.com/owner"] = "test"
				if transition == "unchanged" || transition == "replace" || transition == "remove" {
					old.Annotations[markerKey] = consts.KubeLabelValueTrue
				}
				updated := old.DeepCopy()
				updated.Labels = map[string]string{"example.com/unrelated": "edit"}
				entry := dgdAdmissionTestCase{
					name:               fmt.Sprintf("rollout strategy marker terminating=%t caller=%s %s", terminating, username, transition),
					deployment:         updated,
					oldDeployment:      old,
					seedWithoutWebhook: true,
					terminating:        terminating,
					username:           username,
				}
				setMarker := func(value string) func(*testing.T, *unstructured.Unstructured) {
					return func(t *testing.T, current *unstructured.Unstructured) {
						t.Helper()
						annotations := current.GetAnnotations()
						if annotations == nil {
							annotations = map[string]string{}
						}
						annotations[markerKey] = value
						current.SetAnnotations(annotations)
					}
				}
				switch transition {
				case "set true", "set other":
					value := consts.KubeLabelValueTrue
					if transition == "set other" {
						value = "false"
					}
					entry.mutateUpdate = setMarker(value)
					if username != admissionOperatorPrincipal {
						entry.wantFieldErrors = append(entry.wantFieldErrors, field.Forbidden(markerPath, "may only be set by the Dynamo operator"))
					}
					if value != consts.KubeLabelValueTrue {
						entry.wantFieldErrors = append(entry.wantFieldErrors, field.Invalid(markerPath, value, `must be "true"`))
					}
				case "replace":
					entry.mutateUpdate = setMarker("false")
					entry.wantFieldErrors = field.ErrorList{field.Invalid(markerPath, "false", apivalidation.FieldImmutableErrorMsg)}
				case "remove":
					entry.mutateUpdate = func(t *testing.T, current *unstructured.Unstructured) {
						t.Helper()
						annotations := current.GetAnnotations()
						delete(annotations, markerKey)
						current.SetAnnotations(annotations)
					}
					entry.wantFieldErrors = field.ErrorList{field.Invalid(markerPath, nil, apivalidation.FieldImmutableErrorMsg)}
				}
				tests = append(tests, entry)
			}
		}
	}
	return tests
}
