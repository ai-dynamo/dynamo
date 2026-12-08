/*
 * SPDX-FileCopyrightText: Copyright (c) 2022 Atalaya Tech. Inc
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
 * Modifications Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES
 */

// Package v1alpha1 contains API Schema definitions for the nvidia.com v1alpha1 API group.
// +kubebuilder:object:generate=true
// +groupName=nvidia.com
package v1alpha1

import (
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
)

var (
	// GroupVersion is group version used to register these objects
	GroupVersion = schema.GroupVersion{Group: "nvidia.com", Version: "v1alpha1"}

	// DynamoComponentDeploymentGVK is the v1alpha1 DynamoComponentDeployment kind.
	DynamoComponentDeploymentGVK = GroupVersion.WithKind("DynamoComponentDeployment")

	// DynamoGraphDeploymentGVK is the v1alpha1 DynamoGraphDeployment kind.
	DynamoGraphDeploymentGVK = GroupVersion.WithKind("DynamoGraphDeployment")

	// LPXGraphDeploymentGVK identifies the operator-generated LPX child.
	LPXGraphDeploymentGVK = GroupVersion.WithKind("LPXGraphDeployment")

	// DynamoGraphDeploymentRequestGVK is the v1alpha1 DynamoGraphDeploymentRequest kind.
	DynamoGraphDeploymentRequestGVK = GroupVersion.WithKind("DynamoGraphDeploymentRequest")

	// DynamoPoolRelayGVK is the v1alpha1 DynamoPoolRelay kind.
	DynamoPoolRelayGVK = GroupVersion.WithKind("DynamoPoolRelay")

	// SchemeBuilder is used to add go types to the GroupVersionKind scheme
	SchemeBuilder = runtime.NewSchemeBuilder(addKnownTypes)

	// AddToScheme adds the types in this group-version to the given scheme.
	AddToScheme = SchemeBuilder.AddToScheme
)

func addKnownTypes(scheme *runtime.Scheme) error {
	scheme.AddKnownTypes(GroupVersion,
		&DynamoComponentDeployment{},
		&DynamoComponentDeploymentList{},
		&DynamoGraphDeployment{},
		&DynamoGraphDeploymentList{},
		&LPXGraphDeployment{},
		&LPXGraphDeploymentList{},
		&DynamoGraphDeploymentRequest{},
		&DynamoGraphDeploymentRequestList{},
		&DynamoGraphDeploymentScalingAdapter{},
		&DynamoGraphDeploymentScalingAdapterList{},
		&DynamoModel{},
		&DynamoModelList{},
		&DynamoPoolRelay{},
		&DynamoPoolRelayList{},
		&DynamoPowerRequest{},
		&DynamoPowerRequestList{},
	)
	metav1.AddToGroupVersion(scheme, GroupVersion)
	return nil
}
