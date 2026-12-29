/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package validation

import (
	"context"
	"errors"
	"strings"
	"testing"

	configv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/config/v1alpha1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/controller_common"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/features"
	k8serrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
)

// TestDynamoGraphDeploymentBackendFrameworkAdmissionMatchesRendering pins the
// contract the admission chain cannot observe: a graph passes backend framework
// admission exactly when its workload path can resolve the backend framework.
func TestDynamoGraphDeploymentBackendFrameworkAdmissionMatchesRendering(t *testing.T) {
	vllmLauncher := []string{"python3", "-m", "dynamo.vllm"}
	sglangLauncher := []string{"python3", "-m", "dynamo.sglang"}
	tests := []struct {
		name             string
		backendFramework string
		workerCommand    []string
		workerArgs       []string
		siblingCommand   []string // adds a second worker when set
		wantResolvable   bool
	}{
		{name: "explicit framework matches the launcher", backendFramework: "vllm", workerCommand: vllmLauncher, wantResolvable: true},
		{name: "framework inferred from the launcher", workerCommand: vllmLauncher, wantResolvable: true},
		{name: "explicit framework with an undetected engine command", backendFramework: "sglang", workerCommand: []string{"python3", "-m", "sglang.launch_server"}, wantResolvable: true},
		{name: "no framework and an undetected engine command", workerCommand: []string{"vllm", "serve"}, wantResolvable: true},
		{name: "explicit framework with a commandless worker", backendFramework: "vllm", wantResolvable: true},
		{name: "commandless sibling beside an inferred worker", workerCommand: vllmLauncher, siblingCommand: []string{}, wantResolvable: true},
		{name: "launcher split across command and args", workerCommand: []string{"python3"}, workerArgs: []string{"-m", "dynamo.vllm"}, wantResolvable: true},
		{name: "explicit framework disagrees with the launcher", backendFramework: "sglang", workerCommand: vllmLauncher},
		{name: "explicit framework disagrees with a launcher split across command and args", backendFramework: "sglang", workerCommand: []string{"python3"}, workerArgs: []string{"-m", "dynamo.vllm"}},
		{name: "explicit framework disagrees with the sibling launcher", backendFramework: "vllm", workerCommand: vllmLauncher, siblingCommand: sglangLauncher},
		{name: "inferred frameworks differ between workers", workerCommand: vllmLauncher, siblingCommand: sglangLauncher},
		{name: "one command launches two frameworks", workerCommand: []string{"sh", "-c", "python3 -m dynamo.vllm; python3 -m dynamo.sglang"}},
	}
	paths := []struct {
		name          string
		provider      string
		originVersion string
	}{
		{name: "component path", provider: consts.WorkloadProviderComponent, originVersion: "1.8.0"},
		{name: "component path, origin before graph-wide inheritance", provider: consts.WorkloadProviderComponent, originVersion: "1.7.0"},
		{name: "Grove path", provider: consts.WorkloadProviderGrove, originVersion: "1.8.0"},
		{name: "Grove path, origin before graph-wide inheritance", provider: consts.WorkloadProviderGrove, originVersion: "1.7.0"},
	}

	for _, tt := range tests {
		for _, path := range paths {
			t.Run(tt.name+"/"+path.name, func(t *testing.T) {
				t.Log("Build the graph for this workload path and origin")
				dgd := newBetaDGDForValidation()
				dgd.Annotations = map[string]string{
					consts.KubeAnnotationWorkloadProvider:            path.provider,
					consts.KubeAnnotationDynamoOperatorOriginVersion: path.originVersion,
				}
				dgd.Spec.BackendFramework = tt.backendFramework
				worker := dgd.GetComponentByName("worker")
				worker.PodTemplate.Spec.Containers[0].Command = tt.workerCommand
				worker.PodTemplate.Spec.Containers[0].Args = tt.workerArgs
				if tt.siblingCommand != nil {
					sibling := worker.DeepCopy()
					sibling.ComponentName = "sibling"
					sibling.PodTemplate.Spec.Containers[0].Command = tt.siblingCommand
					dgd.Spec.Components = append(dgd.Spec.Components, *sibling)
				}

				t.Log("Resolve the backend framework as the workload path does")
				_, renderErr := dynamo.ComputeDGDWorkersSpecHash(dgd)
				if renderErr == nil && path.provider == consts.WorkloadProviderGrove {
					_, renderErr = dynamo.GenerateGrovePodCliqueSet(
						context.Background(), dgd, nil,
						&configv1alpha1.OperatorConfiguration{}, &controller_common.RuntimeConfig{},
						nil, nil, nil, nil, false, nil,
					)
				}
				if renderErr == nil && path.provider == consts.WorkloadProviderComponent {
					dcds, err := dynamo.GenerateDynamoComponentsDeployments(dgd, nil, nil, dynamo.RollingUpdateContext{NewWorkerHash: "hash"})
					renderErr = err
					for _, dcd := range dcds {
						if renderErr == nil {
							_, renderErr = dynamo.GetBackendFrameworkFromDynamoComponent(dcd)
						}
					}
				}
				if (renderErr == nil) != tt.wantResolvable {
					t.Fatalf("rendering resolution error = %v, want resolvable = %t", renderErr, tt.wantResolvable)
				}
				if renderErr != nil && !strings.Contains(renderErr.Error(), "backend framework") {
					t.Fatalf("rendering failed for another reason: %v", renderErr)
				}

				t.Log("Admission accepts a resolvable graph and reports only spec.backendFramework otherwise")
				ctx := features.WithGate(context.Background(), features.Gates{Grove: true})
				_, admissionErr := newDynamoGraphDeploymentTestValidator(t).Validate(ctx, dgd, runtimeVersionSourceV1Beta1)
				if tt.wantResolvable {
					if admissionErr != nil {
						t.Fatalf("admission error = %v, want none", admissionErr)
					}
					return
				}
				var statusErr *k8serrors.StatusError
				if !errors.As(admissionErr, &statusErr) || statusErr.ErrStatus.Details == nil {
					t.Fatalf("admission error = %v, want an invalid field error", admissionErr)
				}
				for _, cause := range statusErr.ErrStatus.Details.Causes {
					if cause.Field != "spec.backendFramework" || cause.Type != metav1.CauseTypeFieldValueInvalid {
						t.Fatalf("admission cause = %s %s: %s, want only an invalid spec.backendFramework", cause.Type, cause.Field, cause.Message)
					}
				}
				if len(statusErr.ErrStatus.Details.Causes) == 0 {
					t.Fatalf("admission error = %v, want an invalid spec.backendFramework cause", admissionErr)
				}
			})
		}
	}
}
