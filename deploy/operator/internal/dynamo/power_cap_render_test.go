// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package dynamo

import (
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"testing"

	configv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/config/v1alpha1"
	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1alpha1"
	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/controller_common"
	grovev1alpha1 "github.com/ai-dynamo/grove/operator/api/core/v1alpha1"
	"github.com/stretchr/testify/require"
	corev1 "k8s.io/api/core/v1"
)

func powerCapRenderInput(t *testing.T, provider, source, watts string) *v1beta1.DynamoGraphDeployment {
	t.Helper()
	image := "nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.5.0"
	dgd := betaDGDWithRuntimeVersion(t, image, "")
	if source == "beta" {
		dgd = &v1beta1.DynamoGraphDeployment{Name: dgd.Name, Namespace: dgd.Namespace, Spec: *dgd.Spec.DeepCopy()}
	}
	if source == "alpha" {
		alpha := baseDGD(map[string]*v1alpha1.DynamoComponentDeploymentSharedSpec{
			"worker": {ComponentType: consts.ComponentTypeWorker, Replicas: new(int32(1))},
		})
		worker := alpha.Spec.Services["worker"]
		worker.ExtraPodMetadata = &v1alpha1.ExtraPodMetadata{Annotations: map[string]string{"example.com/keep": "yes"}}
		if watts != "" {
			worker.ExtraPodMetadata.Annotations[consts.KubeAnnotationGPUPowerLimit] = watts
		}
		dgd = rawBetaDGD(t, alpha)
		dgd.Spec.Components[0].PodTemplate.Spec.Containers = []corev1.Container{{Name: consts.MainContainerName, Image: image}}
	} else {
		dgd.Spec.Components[0].PodTemplate.Annotations = map[string]string{"example.com/keep": "yes"}
		if watts != "" {
			dgd.Spec.Components[0].PodTemplate.Annotations[consts.KubeAnnotationGPUPowerLimit] = watts
		}
	}
	if dgd.Annotations == nil {
		dgd.Annotations = make(map[string]string)
	}
	dgd.Annotations[consts.KubeAnnotationWorkloadProvider] = provider
	return dgd
}

func renderPowerCapResources(t *testing.T, dgd *v1beta1.DynamoGraphDeployment) (string, *v1beta1.DynamoComponentDeployment, *grovev1alpha1.PodCliqueSet) {
	t.Helper()
	hash := mustComputeBetaDGDWorkersSpecHash(t, dgd)
	dcds, err := GenerateDynamoComponentsDeployments(dgd, nil, nil, RollingUpdateContext{NewWorkerHash: hash})
	require.NoError(t, err)
	pcs, err := GenerateGrovePodCliqueSet(t.Context(), dgd, nil, &configv1alpha1.OperatorConfiguration{}, &controller_common.RuntimeConfig{}, nil, &mockSecretsRetriever{}, nil, nil, true, nil)
	require.NoError(t, err)
	return hash, dcds["worker"], pcs
}

func powerCapRenderDigest(t *testing.T, resource any) string {
	t.Helper()
	data, err := json.Marshal(resource)
	require.NoError(t, err)
	return fmt.Sprintf("%x", sha256.Sum256(data))
}

func TestWorkerPowerCapUpgradeBaseline(t *testing.T) {
	type fixture struct {
		DGD                                                *v1beta1.DynamoGraphDeployment
		DCD                                                *v1beta1.DynamoComponentDeployment `json:",omitempty"`
		PCS                                                *grovev1alpha1.PodCliqueSet        `json:",omitempty"`
		UncappedHash, UncappedDCDDigest, UncappedPCSDigest string
	}
	for _, provider := range []string{consts.WorkloadProviderComponent, consts.WorkloadProviderGrove} {
		for _, source := range []string{"beta", "alpha"} {
			t.Run(provider+"/"+source, func(t *testing.T) {
				t.Log("Render capped and uncapped workers through the same path as the live operator")
				var result fixture
				uncapped := powerCapRenderInput(t, provider, source, "")
				hash, dcd, pcs := renderPowerCapResources(t, uncapped)
				result.UncappedHash, result.UncappedDCDDigest, result.UncappedPCSDigest = hash, powerCapRenderDigest(t, dcd), powerCapRenderDigest(t, pcs)
				filename := provider + "-" + source + ".json"
				dir := os.Getenv("DYNAMO_POWER_CAP_BASELINE_DIR")
				if dir == "" {
					data, err := os.ReadFile(filepath.Join("../controller/testdata/power-cap-upgrade", filename))
					require.NoError(t, err)
					var baseline fixture
					require.NoError(t, json.Unmarshal(data, &baseline))
					require.Equal(t, baseline.UncappedHash, result.UncappedHash)
					require.Equal(t, baseline.UncappedDCDDigest, result.UncappedDCDDigest)
					require.Equal(t, baseline.UncappedPCSDigest, result.UncappedPCSDigest)

					t.Log("Keep legacy caps in generated templates and retain the existing worker hash")
					legacyHash, legacyDCD, legacyPCS := renderPowerCapResources(t, baseline.DGD)
					require.Equal(t, baseline.DGD.Annotations[consts.AnnotationCurrentWorkerHashV2], legacyHash)
					if baseline.DCD != nil {
						require.Equal(t, powerCapRenderDigest(t, baseline.DCD), powerCapRenderDigest(t, legacyDCD))
					} else {
						require.Equal(t, powerCapRenderDigest(t, baseline.PCS), powerCapRenderDigest(t, legacyPCS))
					}
					require.Empty(t, DesiredWorkerPowerCaps(baseline.DGD))

					t.Log("Keep the hash and rendered resources identical across runtime power edits")
					for _, experimental := range []*v1beta1.ExperimentalSpec{nil, {}, {Checkpoint: &v1beta1.ComponentCheckpointConfig{Enabled: true}}} {
						component := &uncapped.Spec.Components[0]
						component.Experimental = experimental
						beforeHash, beforeDCD, beforePCS := renderPowerCapResources(t, uncapped)
						for _, power := range []*v1beta1.PowerSpec{{LimitWattsPerGPU: 300}, {LimitWattsPerGPU: 350}, nil} {
							component.Experimental = experimental.DeepCopy()
							if power != nil {
								if component.Experimental == nil {
									component.Experimental = &v1beta1.ExperimentalSpec{}
								}
								component.Experimental.Power = power
							}
							saved := uncapped.DeepCopy()
							newHash, newDCD, newPCS := renderPowerCapResources(t, uncapped)
							require.Equal(t, saved, uncapped)
							require.Equal(t, beforeHash, newHash)
							require.Equal(t, powerCapRenderDigest(t, beforeDCD), powerCapRenderDigest(t, newDCD))
							require.Equal(t, powerCapRenderDigest(t, beforePCS), powerCapRenderDigest(t, newPCS))
						}
					}

					t.Log("An image change with a power edit selects the same worker generation as the image change alone")
					uncapped.Spec.Components[0].Experimental = &v1beta1.ExperimentalSpec{Power: &v1beta1.PowerSpec{LimitWattsPerGPU: 350}}
					uncapped.Spec.Components[0].PodTemplate.Spec.Containers[0].Image = "nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.6.0"
					imageHash := mustComputeBetaDGDWorkersSpecHash(t, uncapped)
					require.NotEqual(t, hash, imageHash)
					uncapped.Spec.Components[0].Experimental = nil
					require.Equal(t, imageHash, mustComputeBetaDGDWorkersSpecHash(t, uncapped))
					return
				}

				t.Log("Capture the old resources for the upgrade regression")
				result.DGD = powerCapRenderInput(t, provider, source, "300")
				oldHash, oldDCD, oldPCS := renderPowerCapResources(t, result.DGD)
				result.DGD.Annotations[consts.AnnotationCurrentWorkerHashV2] = oldHash
				if provider == consts.WorkloadProviderGrove {
					result.PCS = oldPCS
				} else {
					result.DCD = oldDCD
				}
				data, err := json.MarshalIndent(result, "", "  ")
				require.NoError(t, err)
				require.NoError(t, os.WriteFile(filepath.Join(dir, filename), append(data, '\n'), 0644))
			})
		}
	}
}
