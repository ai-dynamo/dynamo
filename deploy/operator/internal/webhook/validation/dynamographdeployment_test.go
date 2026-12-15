/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

package validation_test

import (
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	"k8s.io/apimachinery/pkg/util/validation/field"
)

// rollingUpdateDeadlineDGDAdmissionCases adds deadline rows to the shared DGD admission table.
func rollingUpdateDeadlineDGDAdmissionCases() []dgdAdmissionTestCase {
	// Exercise the same value rule on create and on updates to an existing opt-in.
	var tests []dgdAdmissionTestCase
	path := field.NewPath("metadata", "annotations").Key(consts.KubeAnnotationRollingUpdateProgressDeadlineSeconds)
	for _, test := range []struct {
		name    string
		value   *string
		invalid bool
	}{
		{name: "omitted"},
		{name: "positive integer", value: new("120")},
		{name: "empty", value: new(""), invalid: true},
		{name: "zero", value: new("0"), invalid: true},
		{name: "negative", value: new("-5"), invalid: true},
		{name: "non-integer", value: new("1.5"), invalid: true},
		{name: "whitespace", value: new(" 60 "), invalid: true},
		{name: "overflow", value: new("2147483648"), invalid: true},
	} {
		// Give each request its own graph and compare the typed cause for invalid values.
		for _, operation := range []string{"create", "update"} {
			dgd := betaDGDForAdmission(nil)
			// Keep the map present so the update delta removes only the deadline, not server defaults.
			dgd.Annotations = map[string]string{"example.com/preserved": "true"}
			if test.value != nil {
				dgd.Annotations[consts.KubeAnnotationRollingUpdateProgressDeadlineSeconds] = *test.value
			}
			row := dgdAdmissionTestCase{name: operation + " with rollout deadline " + test.name, deployment: dgd}
			if operation == "update" {
				old := betaDGDForAdmission(nil)
				old.Annotations = map[string]string{
					"example.com/preserved":                                   "true",
					consts.KubeAnnotationRollingUpdateProgressDeadlineSeconds: "60",
				}
				row.oldDeployment = old
			}
			if test.invalid {
				row.wantFieldErrors = field.ErrorList{field.Invalid(path, *test.value, "must be a base-10 integer between 1 and 2147483647 seconds")}
			}
			tests = append(tests, row)
		}
	}
	return tests
}
