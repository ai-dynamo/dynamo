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
	"errors"
	"math"
	"strconv"
	"time"

	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
)

// ParseRollingUpdateProgressDeadlineSeconds parses a decimal integer in [1, math.MaxInt32] as seconds.
func ParseRollingUpdateProgressDeadlineSeconds(value string) (time.Duration, error) {
	const invalidDeadline = "must be a base-10 integer between 1 and 2147483647 seconds"

	// ParseUint with an explicit base rejects signs, whitespace, and non-decimal syntax.
	seconds, err := strconv.ParseUint(value, 10, 32)
	if err != nil || seconds < 1 || seconds > math.MaxInt32 {
		return 0, errors.New(invalidDeadline)
	}
	return time.Duration(seconds) * time.Second, nil
}

// ResolveRollingUpdateProgressDeadline reports the deadline and whether its annotation is present.
// dgd must be non-nil.
func ResolveRollingUpdateProgressDeadline(dgd *v1beta1.DynamoGraphDeployment) (time.Duration, bool, error) {
	// Distinguish an omitted annotation from a present but invalid value.
	value, present := dgd.Annotations[consts.KubeAnnotationRollingUpdateProgressDeadlineSeconds]
	if !present {
		return 0, false, nil
	}

	// Parse the configured deadline and reject invalid annotation values.
	deadline, err := ParseRollingUpdateProgressDeadlineSeconds(value)
	return deadline, true, err
}
