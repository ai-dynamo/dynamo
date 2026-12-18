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

package dynamo

import (
	"math"
	"testing"
	"time"

	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
)

func TestResolveRollingUpdateProgressDeadline(t *testing.T) {
	t.Log("Exercise parsing and annotation presence through the shared resolver")
	for _, test := range []struct {
		name    string
		value   *string
		want    time.Duration
		invalid bool
	}{
		{name: "omitted"},
		{name: "minimum", value: new("1"), want: time.Second},
		{name: "maximum", value: new("2147483647"), want: math.MaxInt32 * time.Second},
		{name: "leading zeros", value: new("0010"), want: 10 * time.Second},
		{name: "empty", value: new(""), invalid: true},
		{name: "zero", value: new("0"), invalid: true},
		{name: "negative", value: new("-1"), invalid: true},
		{name: "explicit sign", value: new("+1"), invalid: true},
		{name: "fractional", value: new("1.5"), invalid: true},
		{name: "nondecimal", value: new("0x10"), invalid: true},
		{name: "leading whitespace", value: new(" 10"), invalid: true},
		{name: "trailing whitespace", value: new("10\n"), invalid: true},
		{name: "overflow", value: new("2147483648"), invalid: true},
	} {
		t.Run(test.name, func(t *testing.T) {
			t.Log("Set the annotation, preserving the distinction between empty and omitted")
			metadata := metav1.ObjectMeta{Annotations: map[string]string{}}
			dgd := &v1beta1.DynamoGraphDeployment{ObjectMeta: metadata}
			if test.value != nil {
				dgd.Annotations[consts.KubeAnnotationRollingUpdateProgressDeadlineSeconds] = *test.value
			}

			t.Log("Check the duration, presence, and validity independently")
			duration, present, err := ResolveRollingUpdateProgressDeadline(dgd)
			assert.Equal(t, test.want, duration)
			assert.Equal(t, test.value != nil, present)
			if test.invalid {
				require.Error(t, err)
			} else {
				require.NoError(t, err)
			}
		})
	}
}

func TestRollingUpdateProgressDeadlineDoesNotChangeWorkerHash(t *testing.T) {
	t.Log("Hash a graph with a worker and no progress deadline")
	metadata := metav1.ObjectMeta{Annotations: map[string]string{}}
	dgd := &v1beta1.DynamoGraphDeployment{
		ObjectMeta: metadata,
		Spec: v1beta1.DynamoGraphDeploymentSpec{
			Components: []v1beta1.DynamoComponentDeploymentSharedSpec{{ComponentName: "worker", ComponentType: consts.ComponentTypeWorker}},
		},
	}
	original, err := ComputeDGDWorkersSpecHash(dgd)
	require.NoError(t, err)
	require.NotEmpty(t, original)

	t.Log("Add, change, and remove the metadata annotation without changing the worker hash")
	for _, test := range []struct {
		name  string
		value string
	}{{name: "add", value: "30"}, {name: "change", value: "60"}, {name: "remove"}} {
		t.Logf("Apply annotation change: %s", test.name)
		if test.value == "" {
			delete(dgd.Annotations, consts.KubeAnnotationRollingUpdateProgressDeadlineSeconds)
		} else {
			dgd.Annotations[consts.KubeAnnotationRollingUpdateProgressDeadlineSeconds] = test.value
		}
		actual, err := ComputeDGDWorkersSpecHash(dgd)
		require.NoError(t, err)
		assert.Equal(t, original, actual)
	}
}
