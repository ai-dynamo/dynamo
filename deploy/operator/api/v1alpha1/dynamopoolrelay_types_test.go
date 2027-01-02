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

package v1alpha1

import (
	"path/filepath"
	"runtime"
	"testing"

	"github.com/stretchr/testify/require"
	apiextensionsv1 "k8s.io/apiextensions-apiserver/pkg/apis/apiextensions/v1"
	apitest "k8s.io/apiextensions-apiserver/pkg/test"
)

func TestDynamoPoolRelayCRDShortNames(t *testing.T) {
	t.Log("Load the generated DynamoPoolRelay CRD")
	_, thisFile, _, ok := runtime.Caller(0)
	require.True(t, ok, "runtime.Caller(0) failed")
	crdPath := filepath.Join(filepath.Dir(thisFile), "../../config/crd/bases/nvidia.com_dynamopoolrelays.yaml")
	crd := apitest.MustLoadManifest[apiextensionsv1.CustomResourceDefinition](t, crdPath)

	t.Log("The CRD keeps dprelay and adds the dpr alias")
	require.ElementsMatch(t, []string{"dprelay", "dpr"}, crd.Spec.Names.ShortNames)
}
