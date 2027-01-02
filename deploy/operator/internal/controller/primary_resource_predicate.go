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

package controller

import (
	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	commoncontroller "github.com/ai-dynamo/dynamo/deploy/operator/internal/controller_common"
	"k8s.io/apimachinery/pkg/api/equality"
	"sigs.k8s.io/controller-runtime/pkg/event"
	"sigs.k8s.io/controller-runtime/pkg/predicate"
)

// A delayed parent status event can arrive after a newer LPX child observation.
func dgdPrimaryPredicate() predicate.Predicate {
	return predicate.Or(
		commoncontroller.GenerationOrDeletionChangedPredicate(),
		predicate.AnnotationChangedPredicate{},
		predicate.LabelChangedPredicate{},
		predicate.Funcs{UpdateFunc: func(e event.UpdateEvent) bool {
			old := e.ObjectOld.(*v1beta1.DynamoGraphDeployment)
			current := e.ObjectNew.(*v1beta1.DynamoGraphDeployment)
			if current.HasLPXComponent() && (old.Status.State != current.Status.State || !equality.Semantic.DeepEqual(old.Status.Conditions, current.Status.Conditions)) {
				return true
			}
			for _, component := range current.Spec.Components {
				name := component.ComponentName
				if component.IsLPX() && !equality.Semantic.DeepEqual(old.Status.Components[name], current.Status.Components[name]) {
					return true
				}
			}
			return false
		}},
	)
}
