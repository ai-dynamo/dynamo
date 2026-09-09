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
	"slices"
	"testing"

	"github.com/google/go-cmp/cmp"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/resource"

	v1beta1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
)

func TestConvertToServiceCheckpointConfigSetsNilIdentity(t *testing.T) {
	var got ServiceCheckpointConfig
	ConvertToServiceCheckpointConfig(&v1beta1.ComponentCheckpointConfig{
		Enabled:       true,
		Mode:          v1beta1.CheckpointMode("auto"),
		CheckpointRef: new("checkpoint"),
	}, &got)
	if got.Identity != nil {
		t.Fatalf("ConvertToServiceCheckpointConfig().Identity = %#v, want nil", got.Identity)
	}
}

func TestConvertFromSharedMemorySpec(t *testing.T) {
	size := resource.MustParse("2Gi")
	tests := []struct {
		name string
		src  *SharedMemorySpec
		want string
	}{
		{name: "nil"},
		{name: "zero size", src: &SharedMemorySpec{}},
		{name: "disabled", src: &SharedMemorySpec{Disabled: true}, want: "0"},
		{name: "size", src: &SharedMemorySpec{Size: size}, want: "2Gi"},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var got v1beta1.DynamoComponentDeploymentSharedSpec
			if err := ConvertFromDynamoComponentDeploymentSharedSpec(&DynamoComponentDeploymentSharedSpec{SharedMemory: tt.src}, &got, nil, nil, DynamoComponentDeploymentSharedSpecConversionContext{}); err != nil {
				t.Fatalf("ConvertFromDynamoComponentDeploymentSharedSpec() error = %v", err)
			}
			if tt.want == "" {
				if got.SharedMemorySize != nil {
					t.Fatalf("ConvertFromDynamoComponentDeploymentSharedSpec().SharedMemorySize = %s, want nil", got.SharedMemorySize.String())
				}
				return
			}
			if got.SharedMemorySize == nil || got.SharedMemorySize.String() != tt.want {
				t.Fatalf("ConvertFromDynamoComponentDeploymentSharedSpec().SharedMemorySize = %v, want %s", got.SharedMemorySize, tt.want)
			}
		})
	}
}

func TestBugDGD_ExplicitFalseForceScalingGroupRoundTrips(t *testing.T) {
	t.Log("Build a hub DGD with forceScalingGroup explicitly disabled")
	in := &v1beta1.DynamoGraphDeployment{
		Name: "explicit-false", Namespace: "ns",
		Spec: v1beta1.DynamoGraphDeploymentSpec{
			Components: []v1beta1.DynamoComponentDeploymentSharedSpec{{
				ComponentName: "worker",
				ComponentType: v1beta1.ComponentTypeWorker,
				Experimental: &v1beta1.ExperimentalSpec{
					Grove: &v1beta1.GroveSpec{ForceScalingGroup: new(false)},
				},
			}},
		},
	}

	t.Log("Round-trip through the v1alpha1 conversion webhook representation")
	out := roundTripFromV1beta1(t, in)
	got := out.Spec.Components[0].Experimental.Grove.ForceScalingGroup
	if got == nil || *got {
		t.Fatalf("forceScalingGroup = %v, want explicit false", got)
	}
}

func TestBugDGD_AlphaCheckpointEditPreservesPower(t *testing.T) {
	t.Log("Convert a worker with native checkpoint settings and hub-only experimental fields")
	in := &v1beta1.DynamoGraphDeployment{
		Name: "power", Namespace: "ns",
		Spec: v1beta1.DynamoGraphDeploymentSpec{
			Components: []v1beta1.DynamoComponentDeploymentSharedSpec{{
				ComponentName: "worker",
				ComponentType: v1beta1.ComponentTypeWorker,
				Experimental: &v1beta1.ExperimentalSpec{
					Grove:      &v1beta1.GroveSpec{ForceScalingGroup: new(true)},
					Checkpoint: &v1beta1.ComponentCheckpointConfig{Enabled: true, CheckpointRef: new("old")},
					Power:      &v1beta1.PowerSpec{LimitWattsPerGPU: 350},
				},
			}},
		},
	}
	var alpha DynamoGraphDeployment
	if err := alpha.ConvertFrom(in); err != nil {
		t.Fatal(err)
	}

	t.Log("Edit a native alpha field and check that both hub-only fields survive")
	alpha.Spec.Services["worker"].Checkpoint.CheckpointRef = new("new")
	var out v1beta1.DynamoGraphDeployment
	if err := alpha.ConvertTo(&out); err != nil {
		t.Fatal(err)
	}
	want := in.Spec.Components[0].Experimental.DeepCopy()
	want.Checkpoint.CheckpointRef = new("new")
	if diff := cmp.Diff(want, out.Spec.Components[0].Experimental); diff != "" {
		t.Fatalf("experimental (-want +got):\n%s", diff)
	}
}

func TestBugDGD_SpokeServiceAndExtraVolumeMountsCompose(t *testing.T) {
	in := &DynamoGraphDeployment{
		Name: "volume-mounts", Namespace: "ns",
		Spec: DynamoGraphDeploymentSpec{
			Services: map[string]*DynamoComponentDeploymentSharedSpec{
				"worker": {
					ComponentType: "worker",
					VolumeMounts: []VolumeMount{
						{
							Name:                  "model-cache",
							MountPoint:            "/models",
							UseAsCompilationCache: true,
						},
						{
							Name:                  "compile-cache",
							MountPoint:            "/compile",
							UseAsCompilationCache: true,
						},
					},
					ExtraPodSpec: &ExtraPodSpec{
						PodSpec: &corev1.PodSpec{
							Volumes: []corev1.Volume{{
								Name:      "config",
								ConfigMap: &corev1.ConfigMapVolumeSource{},
							}},
						},
						MainContainer: &corev1.Container{
							VolumeMounts: []corev1.VolumeMount{{
								Name:      "config",
								MountPath: "/config",
							}},
						},
					},
				},
			},
		},
	}

	hub := &v1beta1.DynamoGraphDeployment{}
	if err := in.ConvertTo(hub); err != nil {
		t.Fatalf("ConvertTo() error = %v", err)
	}
	if len(hub.Spec.Components) != 1 || hub.Spec.Components[0].PodTemplate == nil {
		t.Fatalf("expected one converted component with a podTemplate, got %#v", hub.Spec.Components)
	}
	main, ok := findContainerByName(hub.Spec.Components[0].PodTemplate.Spec.Containers, mainContainerName)
	if !ok {
		t.Fatalf("expected converted main container, got %#v", hub.Spec.Components[0].PodTemplate.Spec.Containers)
	}
	wantHubMounts := []corev1.VolumeMount{
		{Name: "config", MountPath: "/config"},
		{Name: "model-cache", MountPath: "/models"},
		{Name: "compile-cache", MountPath: "/compile"},
	}
	if diff := cmp.Diff(wantHubMounts, main.VolumeMounts); diff != "" {
		t.Fatalf("converted main volume mounts mismatch (-want +got):\n%s", diff)
	}

	out := &DynamoGraphDeployment{}
	if err := out.ConvertFrom(hub); err != nil {
		t.Fatalf("ConvertFrom() error = %v", err)
	}
	got := out.Spec.Services["worker"]
	if got == nil || got.ExtraPodSpec == nil || got.ExtraPodSpec.MainContainer == nil {
		t.Fatalf("expected converted service and extra main container, got %#v", got)
	}
	if diff := cmp.Diff(in.Spec.Services["worker"].VolumeMounts, got.VolumeMounts); diff != "" {
		t.Fatalf("service volume mounts changed after round-trip (-want +got):\n%s", diff)
	}
	if diff := cmp.Diff(in.Spec.Services["worker"].ExtraPodSpec.MainContainer.VolumeMounts, got.ExtraPodSpec.MainContainer.VolumeMounts); diff != "" {
		t.Fatalf("extra main volume mounts changed after round-trip (-want +got):\n%s", diff)
	}
	if got.ExtraPodSpec.PodSpec == nil {
		t.Fatalf("expected converted ExtraPodSpec.PodSpec, got nil")
	}
	if diff := cmp.Diff(in.Spec.Services["worker"].ExtraPodSpec.PodSpec.Volumes, got.ExtraPodSpec.PodSpec.Volumes); diff != "" {
		t.Fatalf("extra pod volumes changed after round-trip (-want +got):\n%s", diff)
	}
}

func TestBugDGD_HubVolumeMountOrderWithCompilationCacheRoundTrip(t *testing.T) {
	t.Log("Build a hub component whose non-cache mount precedes its compilation-cache mount")
	in := &v1beta1.DynamoGraphDeployment{
		Name: "volume-mount-order", Namespace: "ns",
		Spec: v1beta1.DynamoGraphDeploymentSpec{
			Components: []v1beta1.DynamoComponentDeploymentSharedSpec{{
				ComponentName: "worker",
				ComponentType: v1beta1.ComponentTypeWorker,
				CompilationCache: &v1beta1.CompilationCacheConfig{
					PVCName:   "model-cache",
					MountPath: "/models",
				},
				PodTemplate: &corev1.PodTemplateSpec{Spec: corev1.PodSpec{Containers: []corev1.Container{{
					Name: "main",
					VolumeMounts: []corev1.VolumeMount{
						{Name: "config", MountPath: "/config", ReadOnly: true, SubPath: "settings"},
						{Name: "model-cache", MountPath: "/models"},
					},
				}}}},
			}},
		},
	}

	t.Log("Round-trip the hub component through v1alpha1")
	out := roundTripFromV1beta1(t, in)
	if diff := cmp.Diff(in, out); diff != "" {
		t.Fatalf("round-trip mismatch (-want +got):\n%s", diff)
	}
}

func TestBugDGD_HubCarrierMountOrderRespectsLiveEdits(t *testing.T) {
	t.Log("Define a compilation cache and native mounts with complete optional fields")
	recursiveReadOnly := corev1.RecursiveReadOnlyEnabled
	spoke := &DynamoGraphDeployment{
		Name: "live-volume-mount-order", Namespace: "ns",
		Spec: DynamoGraphDeploymentSpec{
			Services: map[string]*DynamoComponentDeploymentSharedSpec{
				"worker": {
					ComponentType: "worker",
					VolumeMounts: []VolumeMount{{
						Name:                  "compile-cache",
						MountPoint:            "/compile",
						UseAsCompilationCache: true,
					}},
					ExtraPodSpec: &ExtraPodSpec{
						MainContainer: &corev1.Container{
							Ports: []corev1.ContainerPort{},
							VolumeMounts: []corev1.VolumeMount{
								{
									Name:              "config-a",
									MountPath:         "/config-a",
									ReadOnly:          true,
									RecursiveReadOnly: &recursiveReadOnly,
									SubPath:           "worker",
								},
								{Name: "config-b", MountPath: "/config-b", SubPath: "worker"},
							},
						},
					},
				},
			},
		},
	}

	t.Log("Create a hub carrier whose mount order is lossy in v1alpha1")
	carrier := &v1beta1.DynamoGraphDeployment{}
	if err := spoke.ConvertTo(carrier); err != nil {
		t.Fatalf("ConvertTo() error = %v", err)
	}

	t.Log("Renaming invalidates the alpha-origin save; the hub payload must preserve mount order")
	carrier.Spec.Components[0].ComponentName = "renamed-worker"
	originalMain, ok := findContainerByName(carrier.Spec.Components[0].PodTemplate.Spec.Containers, mainContainerName)
	if !ok {
		t.Fatalf("expected carrier main container, got %#v", carrier.Spec.Components[0].PodTemplate.Spec.Containers)
	}
	originalMounts := cloneNativeVolumeMounts(originalMain.VolumeMounts)

	t.Log("Preserve explicit empty ports in the native hub carrier")
	if originalMain.Ports == nil {
		t.Fatalf("main.Ports = nil, want explicit empty slice")
	}
	if len(originalMain.Ports) != 0 {
		t.Fatalf("main.Ports = %#v, want empty", originalMain.Ports)
	}

	t.Log("Convert to the cache-first spoke projection")
	converted := &DynamoGraphDeployment{}
	if err := converted.ConvertFrom(carrier); err != nil {
		t.Fatalf("ConvertFrom() error = %v", err)
	}
	service := converted.Spec.Services["renamed-worker"]
	if service == nil || len(service.VolumeMounts) != 3 {
		t.Fatalf("expected three projected volume mounts, got %#v", service)
	}

	t.Log("Restore the saved hub order while the live projection is unchanged")
	unedited := &v1beta1.DynamoGraphDeployment{}
	if err := converted.ConvertTo(unedited); err != nil {
		t.Fatalf("ConvertTo() unedited error = %v", err)
	}
	if diff := cmp.Diff(originalMounts, unedited.Spec.Components[0].PodTemplate.Spec.Containers[0].VolumeMounts); diff != "" {
		t.Fatalf("main volume-mount order changed across hub carrier round-trip (-want +got):\n%s", diff)
	}

	t.Log("Reorder the live mounts without deleting the saved hub payload")
	service.VolumeMounts[1], service.VolumeMounts[2] = service.VolumeMounts[2], service.VolumeMounts[1]

	t.Log("Convert back without allowing the stale hub save to override the live order")
	restored := &v1beta1.DynamoGraphDeployment{}
	if err := converted.ConvertTo(restored); err != nil {
		t.Fatalf("ConvertTo() restored error = %v", err)
	}
	restoredMain, ok := findContainerByName(restored.Spec.Components[0].PodTemplate.Spec.Containers, mainContainerName)
	if !ok {
		t.Fatalf("expected restored main container, got %#v", restored.Spec.Components[0].PodTemplate.Spec.Containers)
	}
	want := []corev1.VolumeMount{originalMounts[2], originalMounts[1], originalMounts[0]}
	if diff := cmp.Diff(want, restoredMain.VolumeMounts); diff != "" {
		t.Fatalf("live main volume-mount order was overridden (-want +got):\n%s", diff)
	}
}

func addGeneratedFrontendSidecarHubOnlySecurityContext(t *testing.T, podTemplate *corev1.PodTemplateSpec) {
	t.Helper()
	if podTemplate == nil {
		t.Fatalf("expected generated frontend sidecar podTemplate, got nil")
	}
	for i := range podTemplate.Spec.Containers {
		if podTemplate.Spec.Containers[i].Name != defaultFrontendSidecarContainerName {
			continue
		}
		podTemplate.Spec.Containers[i].SecurityContext = &corev1.SecurityContext{
			RunAsNonRoot: new(true),
		}
		return
	}
	t.Fatalf("expected generated frontend sidecar in podTemplate, got %#v", podTemplate)
}

func TestBugDCD_HubSidecarOnlyPodTemplateRoundTrips(t *testing.T) {
	in := &v1beta1.DynamoComponentDeployment{
		Name: "sidecar-only", Namespace: "ns",
		Spec: v1beta1.DynamoComponentDeploymentSpec{
			DynamoComponentDeploymentSharedSpec: v1beta1.DynamoComponentDeploymentSharedSpec{
				ComponentName: "sidecar-only",
				PodTemplate: &corev1.PodTemplateSpec{
					Spec: corev1.PodSpec{
						NodeSelector: map[string]string{"accelerator": "h100"},
						Containers: []corev1.Container{{
							Name:  "metrics",
							Image: "busybox:1.36",
							Args:  []string{"sh", "-c", "sleep 3600"},
						}},
					},
				},
			},
		},
	}

	out := dcdRoundTripFromV1beta1(t, in)
	if diff := cmp.Diff(in.Spec.PodTemplate, out.Spec.PodTemplate); diff != "" {
		t.Fatalf("podTemplate mismatch (-want +got):\n%s", diff)
	}
}

func TestBugDCD_HubEmptyPodTemplateRoundTrips(t *testing.T) {
	in := &v1beta1.DynamoComponentDeployment{
		Name: "empty-pod-template", Namespace: "ns",
		Spec: v1beta1.DynamoComponentDeploymentSpec{
			DynamoComponentDeploymentSharedSpec: v1beta1.DynamoComponentDeploymentSharedSpec{
				ComponentName: "empty-pod-template",
				PodTemplate:   &corev1.PodTemplateSpec{},
			},
		},
	}

	out := dcdRoundTripFromV1beta1(t, in)
	if diff := cmp.Diff(in.Spec.PodTemplate, out.Spec.PodTemplate); diff != "" {
		t.Fatalf("podTemplate mismatch (-want +got):\n%s", diff)
	}
}

func TestBugDGD_HubEmptyPodTemplateRoundTrips(t *testing.T) {
	in := &v1beta1.DynamoGraphDeployment{
		Name: "empty-pod-template", Namespace: "ns",
		Spec: v1beta1.DynamoGraphDeploymentSpec{
			Components: []v1beta1.DynamoComponentDeploymentSharedSpec{{
				ComponentName: "empty-pod-template",
				PodTemplate:   &corev1.PodTemplateSpec{},
			}},
		},
	}

	out := roundTripFromV1beta1(t, in)
	if diff := cmp.Diff(in.Spec.Components[0].PodTemplate, out.Spec.Components[0].PodTemplate); diff != "" {
		t.Fatalf("podTemplate mismatch (-want +got):\n%s", diff)
	}
}

func TestBugDGD_SpokeMainContainerNameOnlyRoundTrips(t *testing.T) {
	in := &DynamoGraphDeployment{
		Name: "main-container-name-only", Namespace: "ns",
		Spec: DynamoGraphDeploymentSpec{
			Services: map[string]*DynamoComponentDeploymentSharedSpec{
				"worker": {
					ComponentType: "worker",
					ExtraPodSpec: &ExtraPodSpec{
						MainContainer: &corev1.Container{Name: mainContainerName},
					},
				},
			},
		},
	}
	hub := &v1beta1.DynamoGraphDeployment{}
	if err := in.ConvertTo(hub); err != nil {
		t.Fatalf("ConvertTo() error = %v", err)
	}
	out := &DynamoGraphDeployment{}
	if err := out.ConvertFrom(hub); err != nil {
		t.Fatalf("ConvertFrom() error = %v", err)
	}

	got := out.Spec.Services["worker"]
	if got == nil || got.ExtraPodSpec == nil || got.ExtraPodSpec.MainContainer == nil {
		t.Fatalf("mainContainer was lost after round-trip: %#v", got)
	}
	if got.ExtraPodSpec.MainContainer.Name != mainContainerName {
		t.Fatalf("mainContainer.name = %q, want %q", got.ExtraPodSpec.MainContainer.Name, mainContainerName)
	}
	if diff := cmp.Diff(in.Spec.Services["worker"], got); diff != "" {
		t.Fatalf("worker service changed after round-trip (-want +got):\n%s", diff)
	}
}

func TestBugDGD_SpokeMultipleCompilationCacheVolumeMountsRoundTrip(t *testing.T) {
	in := &DynamoGraphDeployment{
		Name: "multi-cache", Namespace: "ns",
		Spec: DynamoGraphDeploymentSpec{
			Services: map[string]*DynamoComponentDeploymentSharedSpec{
				"worker": {
					ComponentType: "worker",
					VolumeMounts: []VolumeMount{
						{Name: "model-cache", MountPoint: "/models", UseAsCompilationCache: true},
						{Name: "compile-cache", MountPoint: "/compile", UseAsCompilationCache: true},
					},
				},
			},
		},
	}
	hub := &v1beta1.DynamoGraphDeployment{}
	if err := in.ConvertTo(hub); err != nil {
		t.Fatalf("ConvertTo() error = %v", err)
	}
	if len(hub.Spec.Components) != 1 {
		t.Fatalf("expected one hub component, got %#v", hub.Spec.Components)
	}
	if got := hub.Spec.Components[0].CompilationCache; got == nil || got.PVCName != "model-cache" || got.MountPath != "/models" {
		t.Fatalf("expected first compilation cache to be visible in hub, got %#v", got)
	}
	preserved := mustRestoreDGDSpokeServiceSave(t, hub, "worker")
	if diff := cmp.Diff(in.Spec.Services["worker"].VolumeMounts, preserved.VolumeMounts); diff != "" {
		t.Fatalf("expected sparse save to preserve alpha volume mounts (-want +got):\n%s", diff)
	}

	out := &DynamoGraphDeployment{}
	if err := out.ConvertFrom(hub); err != nil {
		t.Fatalf("ConvertFrom() error = %v", err)
	}
	if diff := cmp.Diff(in.Spec.Services["worker"].VolumeMounts, out.Spec.Services["worker"].VolumeMounts); diff != "" {
		t.Fatalf("volume mounts changed after round-trip (-want +got):\n%s", diff)
	}
	if diff := cmp.Diff(in.Spec.Services["worker"], out.Spec.Services["worker"]); diff != "" {
		t.Fatalf("worker service changed after round-trip (-want +got):\n%s", diff)
	}
}

func TestBugDGD_ChangedCompilationCacheDoesNotRestoreStaleVolumeMounts(t *testing.T) {
	in := &DynamoGraphDeployment{
		Name: "multi-cache-edited", Namespace: "ns",
		Spec: DynamoGraphDeploymentSpec{
			Services: map[string]*DynamoComponentDeploymentSharedSpec{
				"worker": {
					ComponentType: "worker",
					VolumeMounts: []VolumeMount{
						{Name: "model-cache", MountPoint: "/models", UseAsCompilationCache: true},
						{Name: "compile-cache", MountPoint: "/compile", UseAsCompilationCache: true},
					},
				},
			},
		},
	}

	hub := &v1beta1.DynamoGraphDeployment{}
	if err := in.ConvertTo(hub); err != nil {
		t.Fatalf("ConvertTo() error = %v", err)
	}
	hub.Spec.Components[0].CompilationCache = &v1beta1.CompilationCacheConfig{
		PVCName:   "new-cache",
		MountPath: "/new-cache",
	}

	out := &DynamoGraphDeployment{}
	if err := out.ConvertFrom(hub); err != nil {
		t.Fatalf("ConvertFrom() error = %v", err)
	}
	want := []VolumeMount{{Name: "new-cache", MountPoint: "/new-cache", UseAsCompilationCache: true}}
	if diff := cmp.Diff(want, out.Spec.Services["worker"].VolumeMounts); diff != "" {
		t.Fatalf("stale preserved volume mounts were restored (-want +got):\n%s", diff)
	}
}

func TestBugDGD_ChangedCompilationCacheSubPathDoesNotRestoreStaleVolumeMount(t *testing.T) {
	in := &DynamoGraphDeployment{
		ObjectMeta: metav1.ObjectMeta{Name: "cache-subpath-changed", Namespace: "ns"},
		Spec: DynamoGraphDeploymentSpec{
			Services: map[string]*DynamoComponentDeploymentSharedSpec{
				"worker": {
					ComponentType: "worker",
					VolumeMounts: []VolumeMount{
						{Name: "model-cache", MountPoint: "/models", SubPath: "v1", UseAsCompilationCache: true},
					},
				},
			},
		},
	}

	hub := &v1beta1.DynamoGraphDeployment{}
	if err := in.ConvertTo(hub); err != nil {
		t.Fatalf("ConvertTo() error = %v", err)
	}
	// Change only the SubPath in the hub
	hub.Spec.Components[0].CompilationCache = &v1beta1.CompilationCacheConfig{
		PVCName:   "model-cache",
		MountPath: "/models",
		SubPath:   "v2",
	}

	out := &DynamoGraphDeployment{}
	if err := out.ConvertFrom(hub); err != nil {
		t.Fatalf("ConvertFrom() error = %v", err)
	}
	want := []VolumeMount{{Name: "model-cache", MountPoint: "/models", SubPath: "v2", UseAsCompilationCache: true}}
	if diff := cmp.Diff(want, out.Spec.Services["worker"].VolumeMounts); diff != "" {
		t.Fatalf("changed SubPath was not applied correctly (-want +got):\n%s", diff)
	}
}

func TestBugDGD_DeletedSecondaryCompilationCacheDoesNotRestore(t *testing.T) {
	in := &DynamoGraphDeployment{
		Name: "secondary-cache-deleted", Namespace: "ns",
		Spec: DynamoGraphDeploymentSpec{
			Services: map[string]*DynamoComponentDeploymentSharedSpec{
				"worker": {
					ComponentType: "worker",
					VolumeMounts: []VolumeMount{
						{Name: "model-cache", MountPoint: "/models", UseAsCompilationCache: true},
						{Name: "compile-cache", MountPoint: "/compile", UseAsCompilationCache: true},
					},
					ExtraPodSpec: &ExtraPodSpec{
						PodSpec: &corev1.PodSpec{
							Volumes: []corev1.Volume{{
								Name:      "config",
								ConfigMap: &corev1.ConfigMapVolumeSource{},
							}},
						},
						MainContainer: &corev1.Container{
							VolumeMounts: []corev1.VolumeMount{{Name: "config", MountPath: "/config"}},
						},
					},
				},
			},
		},
	}

	hub := &v1beta1.DynamoGraphDeployment{}
	if err := in.ConvertTo(hub); err != nil {
		t.Fatalf("ConvertTo() error = %v", err)
	}
	if len(hub.Spec.Components) != 1 || hub.Spec.Components[0].PodTemplate == nil {
		t.Fatalf("expected one hub component with a podTemplate, got %#v", hub.Spec.Components)
	}
	mainFound := false
	secondaryCacheDeleted := false
	for i := range hub.Spec.Components[0].PodTemplate.Spec.Containers {
		main := &hub.Spec.Components[0].PodTemplate.Spec.Containers[i]
		if main.Name != mainContainerName {
			continue
		}
		mainFound = true
		main.VolumeMounts = slices.DeleteFunc(main.VolumeMounts, func(mount corev1.VolumeMount) bool {
			deleted := mount.Name == "compile-cache" && mount.MountPath == "/compile"
			secondaryCacheDeleted = secondaryCacheDeleted || deleted
			return deleted
		})
	}
	if !mainFound || !secondaryCacheDeleted {
		t.Fatalf("expected to delete compile-cache from the hub main container, got %#v", hub.Spec.Components[0].PodTemplate.Spec.Containers)
	}

	assertDeletedCacheAbsent := func(stage string, got *DynamoGraphDeployment) {
		t.Helper()
		service := got.Spec.Services["worker"]
		if service == nil || service.ExtraPodSpec == nil || service.ExtraPodSpec.MainContainer == nil {
			t.Fatalf("%s: expected worker with extra main container, got %#v", stage, service)
		}
		wantServiceMounts := []VolumeMount{{Name: "model-cache", MountPoint: "/models", UseAsCompilationCache: true}}
		if diff := cmp.Diff(wantServiceMounts, service.VolumeMounts); diff != "" {
			t.Fatalf("%s: deleted compilation cache was restored in service mounts (-want +got):\n%s", stage, diff)
		}
		wantExtraMounts := []corev1.VolumeMount{{Name: "config", MountPath: "/config"}}
		if diff := cmp.Diff(wantExtraMounts, service.ExtraPodSpec.MainContainer.VolumeMounts); diff != "" {
			t.Fatalf("%s: deleted compilation cache was restored in extra main-container mounts (-want +got):\n%s", stage, diff)
		}
	}

	out := &DynamoGraphDeployment{}
	if err := out.ConvertFrom(hub); err != nil {
		t.Fatalf("ConvertFrom() error = %v", err)
	}
	assertDeletedCacheAbsent("first round-trip", out)

	hubAgain := &v1beta1.DynamoGraphDeployment{}
	if err := out.ConvertTo(hubAgain); err != nil {
		t.Fatalf("second ConvertTo() error = %v", err)
	}
	outAgain := &DynamoGraphDeployment{}
	if err := outAgain.ConvertFrom(hubAgain); err != nil {
		t.Fatalf("second ConvertFrom() error = %v", err)
	}
	assertDeletedCacheAbsent("second round-trip", outAgain)
}

func TestBugDGD_PodTemplateEditPreservesLiveMountsOnly(t *testing.T) {
	in := &DynamoGraphDeployment{
		Name: "multi-cache-edited-pod-template", Namespace: "ns",
		Spec: DynamoGraphDeploymentSpec{
			Services: map[string]*DynamoComponentDeploymentSharedSpec{
				"worker": {
					ComponentType: "worker",
					VolumeMounts: []VolumeMount{
						{Name: "model-cache", MountPoint: "/models", UseAsCompilationCache: true},
						{Name: "compile-cache", MountPoint: "/compile", UseAsCompilationCache: true},
					},
				},
			},
		},
	}

	hub := &v1beta1.DynamoGraphDeployment{}
	if err := in.ConvertTo(hub); err != nil {
		t.Fatalf("ConvertTo() error = %v", err)
	}
	hub.Spec.Components[0].PodTemplate = &corev1.PodTemplateSpec{
		Spec: corev1.PodSpec{
			Containers: []corev1.Container{{
				Name:         mainContainerName,
				VolumeMounts: []corev1.VolumeMount{{Name: "runtime-cache", MountPath: "/runtime"}},
			}},
		},
	}

	out := &DynamoGraphDeployment{}
	if err := out.ConvertFrom(hub); err != nil {
		t.Fatalf("ConvertFrom() error = %v", err)
	}
	want := []VolumeMount{
		{Name: "model-cache", MountPoint: "/models", UseAsCompilationCache: true},
		{Name: "runtime-cache", MountPoint: "/runtime"},
	}
	if diff := cmp.Diff(want, out.Spec.Services["worker"].VolumeMounts); diff != "" {
		t.Fatalf("volume mounts changed after podTemplate edit (-want +got):\n%s", diff)
	}
}

func TestBugDGD_HubOriginSpokeMainContainerEnvSplitRoundTrips(t *testing.T) {
	hub := &v1beta1.DynamoGraphDeployment{
		Name: "main-container-env-split", Namespace: "ns",
		Spec: v1beta1.DynamoGraphDeploymentSpec{
			Components: []v1beta1.DynamoComponentDeploymentSharedSpec{{
				ComponentName: "worker",
				ComponentType: v1beta1.ComponentTypeWorker,
				PodTemplate: &corev1.PodTemplateSpec{
					Name: "hub-origin-template",
				},
			}},
		},
	}

	spoke := &DynamoGraphDeployment{}
	if err := spoke.ConvertFrom(hub); err != nil {
		t.Fatalf("ConvertFrom hub: %v", err)
	}
	component := spoke.Spec.Services["worker"]
	if component == nil {
		t.Fatalf("expected worker service after ConvertFrom: %#v", spoke.Spec.Services)
	}

	// Stage 2 edit: the v1alpha1 object intentionally splits env between the
	// flat Envs field and the ExtraPodSpec main-container escape hatch.
	component.Envs = []corev1.EnvVar{{Name: "FLAT", Value: "flat"}}
	component.ExtraPodSpec = &ExtraPodSpec{
		MainContainer: &corev1.Container{
			Env: []corev1.EnvVar{{Name: "EXTRA", Value: "extra"}},
		},
	}

	restoredHub := &v1beta1.DynamoGraphDeployment{}
	if err := spoke.ConvertTo(restoredHub); err != nil {
		t.Fatalf("ConvertTo spoke: %v", err)
	}
	restoredSpoke := &DynamoGraphDeployment{}
	if err := restoredSpoke.ConvertFrom(restoredHub); err != nil {
		t.Fatalf("ConvertFrom restored hub: %v", err)
	}
	restoredComponent := restoredSpoke.Spec.Services["worker"]
	if restoredComponent == nil {
		t.Fatalf("expected restored worker service: %#v", restoredSpoke.Spec.Services)
	}
	if diff := cmp.Diff(component.Envs, restoredComponent.Envs); diff != "" {
		t.Fatalf("flat env origin mismatch (-want +got):\n%s", diff)
	}
	if component.ExtraPodSpec == nil || component.ExtraPodSpec.MainContainer == nil {
		t.Fatalf("test setup lost extra main-container env: %#v", component.ExtraPodSpec)
	}
	if restoredComponent.ExtraPodSpec == nil || restoredComponent.ExtraPodSpec.MainContainer == nil {
		t.Fatalf("extra main-container env collapsed into flat envs: %#v", restoredComponent)
	}
	if diff := cmp.Diff(component.ExtraPodSpec.MainContainer.Env, restoredComponent.ExtraPodSpec.MainContainer.Env); diff != "" {
		t.Fatalf("extra main-container env origin mismatch (-want +got):\n%s", diff)
	}
}

func TestBugDCD_HubPodTemplateWithoutContainersRoundTrips(t *testing.T) {
	in := &v1beta1.DynamoComponentDeployment{
		Name: "pod-template-no-containers", Namespace: "ns",
		Spec: v1beta1.DynamoComponentDeploymentSpec{
			DynamoComponentDeploymentSharedSpec: v1beta1.DynamoComponentDeploymentSharedSpec{
				ComponentName: "pod-template-no-containers",
				PodTemplate: &corev1.PodTemplateSpec{
					Spec: corev1.PodSpec{
						NodeSelector: map[string]string{"accelerator": "h100"},
					},
				},
			},
		},
	}

	out := dcdRoundTripFromV1beta1(t, in)
	if diff := cmp.Diff(in.Spec.PodTemplate, out.Spec.PodTemplate); diff != "" {
		t.Fatalf("podTemplate mismatch (-want +got):\n%s", diff)
	}
}

func TestBugDCD_HubPodTemplateContainerOrderRoundTrips(t *testing.T) {
	in := &v1beta1.DynamoComponentDeployment{
		Name: "container-order", Namespace: "ns",
		Spec: v1beta1.DynamoComponentDeploymentSpec{
			DynamoComponentDeploymentSharedSpec: v1beta1.DynamoComponentDeploymentSharedSpec{
				ComponentName: "container-order",
				PodTemplate: &corev1.PodTemplateSpec{
					Spec: corev1.PodSpec{
						Containers: []corev1.Container{
							{Name: "metrics", Image: "busybox:1.36"},
							{Name: "main", Image: "dynamo:latest"},
						},
					},
				},
			},
		},
	}

	out := dcdRoundTripFromV1beta1(t, in)
	if diff := cmp.Diff(in.Spec.PodTemplate, out.Spec.PodTemplate); diff != "" {
		t.Fatalf("podTemplate mismatch (-want +got):\n%s", diff)
	}
}

func TestBugDCD_MetadataOnlyPodTemplateSaveDoesNotFreezeContainerOrder(t *testing.T) {
	hub := &v1beta1.DynamoComponentDeployment{
		Name: "metadata-only-container-order", Namespace: "ns",
		Spec: v1beta1.DynamoComponentDeploymentSpec{
			DynamoComponentDeploymentSharedSpec: v1beta1.DynamoComponentDeploymentSharedSpec{
				ComponentName: "metadata-only-container-order",
				PodTemplate: &corev1.PodTemplateSpec{
					Name: testHubOnlyTemplateName,
					Spec: corev1.PodSpec{
						Containers: []corev1.Container{
							{Name: "main", Image: "worker:latest"},
							{Name: "metrics", Image: "metrics:latest"},
							{Name: "logger", Image: "logger:latest"},
						},
					},
				},
			},
		},
	}

	spoke := &DynamoComponentDeployment{}
	if err := spoke.ConvertFrom(hub); err != nil {
		t.Fatalf("ConvertFrom: %v", err)
	}
	raw := spoke.Annotations[annDCDSpec]
	if raw == "" {
		t.Fatalf("expected %s to preserve hub-only podTemplate metadata", annDCDSpec)
	}
	preserved, ok := restoreDCDHubSpec(raw)
	if !ok {
		t.Fatalf("failed to decode %s: %s", annDCDSpec, raw)
	}
	if preserved.PodTemplate == nil || preserved.PodTemplate.Name != testHubOnlyTemplateName {
		t.Fatalf("expected preserved podTemplate metadata, got %#v", preserved.PodTemplate)
	}
	if len(preserved.PodTemplate.Spec.Containers) != 0 {
		t.Fatalf("metadata-only podTemplate save preserved container order: %#v", preserved.PodTemplate.Spec.Containers)
	}

	if spoke.Spec.ExtraPodSpec == nil ||
		spoke.Spec.ExtraPodSpec.PodSpec == nil ||
		len(spoke.Spec.ExtraPodSpec.PodSpec.Containers) != 2 {
		t.Fatalf("expected two spoke sidecars, got %#v", spoke.Spec.ExtraPodSpec)
	}
	spoke.Spec.ExtraPodSpec.PodSpec.Containers[0], spoke.Spec.ExtraPodSpec.PodSpec.Containers[1] =
		spoke.Spec.ExtraPodSpec.PodSpec.Containers[1], spoke.Spec.ExtraPodSpec.PodSpec.Containers[0]

	restored := &v1beta1.DynamoComponentDeployment{}
	if err := spoke.ConvertTo(restored); err != nil {
		t.Fatalf("ConvertTo: %v", err)
	}
	gotOrder := make([]string, 0, len(restored.Spec.PodTemplate.Spec.Containers))
	for _, container := range restored.Spec.PodTemplate.Spec.Containers {
		gotOrder = append(gotOrder, container.Name)
	}
	wantOrder := []string{"main", "logger", "metrics"}
	if diff := cmp.Diff(wantOrder, gotOrder); diff != "" {
		t.Fatalf("container order mismatch after live spoke reorder (-want +got):\n%s", diff)
	}
	if restored.Spec.PodTemplate.Name != testHubOnlyTemplateName {
		t.Fatalf("podTemplate name = %q, want %s", restored.Spec.PodTemplate.Name, testHubOnlyTemplateName)
	}
}

func TestBugDCD_HubEditToEnvFromSecretOptionalRoundTrips(t *testing.T) {
	alpha := &DynamoComponentDeployment{
		Name: "env-from-secret", Namespace: "ns",
		Spec: DynamoComponentDeploymentSpec{
			DynamoComponentDeploymentSharedSpec: DynamoComponentDeploymentSharedSpec{
				ServiceName:   "env-from-secret",
				EnvFromSecret: new("secret-a"),
			},
		},
	}

	hub := &v1beta1.DynamoComponentDeployment{}
	if err := alpha.ConvertTo(hub); err != nil {
		t.Fatalf("ConvertTo: %v", err)
	}
	hub.Spec.PodTemplate.Spec.Containers[0].EnvFrom[0].SecretRef.Optional = new(true)

	spoke := &DynamoComponentDeployment{}
	if err := spoke.ConvertFrom(hub); err != nil {
		t.Fatalf("ConvertFrom: %v", err)
	}
	out := &v1beta1.DynamoComponentDeployment{}
	if err := spoke.ConvertTo(out); err != nil {
		t.Fatalf("ConvertTo: %v", err)
	}
	if diff := cmp.Diff(hub.Spec.PodTemplate, out.Spec.PodTemplate); diff != "" {
		t.Fatalf("podTemplate mismatch (-want +got):\n%s", diff)
	}
}

func TestBugDCD_HubEditToFrontendSidecarHubOnlyFieldRoundTrips(t *testing.T) {
	alpha := &DynamoComponentDeployment{
		Name: "frontend-sidecar-hub-only", Namespace: "ns",
		Spec: DynamoComponentDeploymentSpec{
			DynamoComponentDeploymentSharedSpec: DynamoComponentDeploymentSharedSpec{
				ServiceName: "frontend-sidecar-hub-only",
				FrontendSidecar: &FrontendSidecarSpec{
					Image: "frontend:v1",
				},
			},
		},
	}

	hub := &v1beta1.DynamoComponentDeployment{}
	if err := alpha.ConvertTo(hub); err != nil {
		t.Fatalf("ConvertTo: %v", err)
	}
	foundSidecar := false
	for i := range hub.Spec.PodTemplate.Spec.Containers {
		if hub.Spec.PodTemplate.Spec.Containers[i].Name == defaultFrontendSidecarContainerName {
			foundSidecar = true
			hub.Spec.PodTemplate.Spec.Containers[i].SecurityContext = &corev1.SecurityContext{
				RunAsNonRoot: new(true),
			}
		}
	}
	if !foundSidecar {
		t.Fatalf("expected generated frontend sidecar in hub podTemplate, got %#v", hub.Spec.PodTemplate)
	}

	spoke := &DynamoComponentDeployment{}
	if err := spoke.ConvertFrom(hub); err != nil {
		t.Fatalf("ConvertFrom: %v", err)
	}
	raw, ok := spoke.Annotations[annDCDSpec]
	if !ok {
		t.Fatalf("expected sparse hub preservation in %q, got %v", annDCDSpec, spoke.Annotations)
	}
	preserved, ok := restoreDCDHubSpec(raw)
	if !ok {
		t.Fatalf("failed to restore %q payload: %s", annDCDSpec, raw)
	}
	preservedSidecar, ok := findContainerByName(preserved.PodTemplate.Spec.Containers, defaultFrontendSidecarContainerName)
	if !ok {
		t.Fatalf("expected preserved frontend sidecar key, got %#v", preserved.PodTemplate)
	}
	if preservedSidecar.Image != "" || len(preservedSidecar.Args) > 0 || len(preservedSidecar.Env) > 0 || len(preservedSidecar.EnvFrom) > 0 {
		t.Fatalf("expected sparse frontend sidecar save, got %#v", preservedSidecar)
	}
	if preservedSidecar.SecurityContext == nil || preservedSidecar.SecurityContext.RunAsNonRoot == nil || !*preservedSidecar.SecurityContext.RunAsNonRoot {
		t.Fatalf("expected preserved hub-only securityContext, got %#v", preservedSidecar.SecurityContext)
	}
	out := &v1beta1.DynamoComponentDeployment{}
	if err := spoke.ConvertTo(out); err != nil {
		t.Fatalf("ConvertTo: %v", err)
	}
	if diff := cmp.Diff(hub.Spec.PodTemplate, out.Spec.PodTemplate); diff != "" {
		t.Fatalf("podTemplate mismatch (-want +got):\n%s", diff)
	}
}

func TestBugDCD_IntermediateSpokeDeletesGeneratedFrontendSidecarDropsHubOnlyContainer(t *testing.T) {
	alpha := &DynamoComponentDeployment{
		Name: "stale-generated-sidecar", Namespace: "ns",
		Spec: DynamoComponentDeploymentSpec{
			DynamoComponentDeploymentSharedSpec: DynamoComponentDeploymentSharedSpec{
				ServiceName: "stale-generated-sidecar",
				FrontendSidecar: &FrontendSidecarSpec{
					Image: "frontend:v1",
				},
			},
		},
	}

	hub := &v1beta1.DynamoComponentDeployment{}
	if err := alpha.ConvertTo(hub); err != nil {
		t.Fatalf("ConvertTo alpha: %v", err)
	}
	addGeneratedFrontendSidecarHubOnlySecurityContext(t, hub.Spec.PodTemplate)

	spoke := &DynamoComponentDeployment{}
	if err := spoke.ConvertFrom(hub); err != nil {
		t.Fatalf("ConvertFrom hub: %v", err)
	}
	raw, ok := spoke.Annotations[annDCDSpec]
	if !ok {
		t.Fatalf("expected sparse hub preservation in %q, got %v", annDCDSpec, spoke.Annotations)
	}
	preserved, ok := restoreDCDHubSpec(raw)
	if !ok {
		t.Fatalf("failed to restore %q payload: %s", annDCDSpec, raw)
	}
	if _, ok := findContainerByName(preserved.PodTemplate.Spec.Containers, defaultFrontendSidecarContainerName); !ok {
		t.Fatalf("expected preserved generated frontend sidecar remainder, got %#v", preserved.PodTemplate)
	}

	// Stage 2 edit: the v1alpha1 object removes the generated frontend sidecar
	// field but leaves preservation annotations untouched.
	spoke.Spec.FrontendSidecar = nil

	restoredHub := &v1beta1.DynamoComponentDeployment{}
	if err := spoke.ConvertTo(restoredHub); err != nil {
		t.Fatalf("ConvertTo spoke: %v", err)
	}
	if restoredHub.Spec.FrontendSidecar != nil {
		t.Fatalf("stale frontendSidecar reference was restored: %q", *restoredHub.Spec.FrontendSidecar)
	}
	if restoredHub.Spec.PodTemplate != nil {
		if _, ok := findContainerByName(restoredHub.Spec.PodTemplate.Spec.Containers, defaultFrontendSidecarContainerName); ok {
			t.Fatalf("stale generated sidecar container was restored: %#v", restoredHub.Spec.PodTemplate.Spec.Containers)
		}
	}
}

func TestDCD_IntermediateSpokeDeletesFrontendSidecarContainerDropsHubReference(t *testing.T) {
	sidecarName := "sidecar"
	src := &v1beta1.DynamoComponentDeployment{
		Name: "stale-sidecar", Namespace: "ns",
		Spec: v1beta1.DynamoComponentDeploymentSpec{
			DynamoComponentDeploymentSharedSpec: v1beta1.DynamoComponentDeploymentSharedSpec{
				ComponentName:   "stale-sidecar",
				ComponentType:   v1beta1.ComponentTypeFrontend,
				FrontendSidecar: new(sidecarName),
				PodTemplate: &corev1.PodTemplateSpec{
					Spec: corev1.PodSpec{
						Containers: []corev1.Container{
							{Name: "main", Image: "main:v1"},
							{Name: sidecarName, Image: "frontend:v1"},
						},
					},
				},
			},
		},
	}

	spoke := &DynamoComponentDeployment{}
	if err := spoke.ConvertFrom(src); err != nil {
		t.Fatalf("ConvertFrom: %v", err)
	}
	if spoke.Spec.ExtraPodSpec == nil || spoke.Spec.ExtraPodSpec.PodSpec == nil {
		t.Fatalf("expected sidecar container to be represented in ExtraPodSpec, got %#v", spoke.Spec.ExtraPodSpec)
	}
	if _, ok := findContainerByName(spoke.Spec.ExtraPodSpec.PodSpec.Containers, sidecarName); !ok {
		t.Fatalf("expected sidecar container in spoke ExtraPodSpec, got %#v", spoke.Spec.ExtraPodSpec.PodSpec.Containers)
	}
	raw, ok := spoke.Annotations[annDCDSpec]
	if !ok {
		t.Fatalf("expected sparse hub preservation in %q, got %v", annDCDSpec, spoke.Annotations)
	}
	preserved, ok := restoreDCDHubSpec(raw)
	if !ok {
		t.Fatalf("failed to restore %q payload: %s", annDCDSpec, raw)
	}
	preservedSidecar, ok := findContainerByName(preserved.PodTemplate.Spec.Containers, sidecarName)
	if !ok {
		t.Fatalf("expected preserved podTemplate to carry sidecar key, got %#v", preserved.PodTemplate)
	}
	if preservedSidecar.Image != "" {
		t.Fatalf("expected sparse preserved sidecar key only, got %#v", preservedSidecar)
	}

	// Stage 2 edit: the v1alpha1 object removes the representable sidecar
	// container but leaves preservation annotations untouched.
	spoke.Spec.ExtraPodSpec.PodSpec.Containers = nil

	restoredHub := &v1beta1.DynamoComponentDeployment{}
	if err := spoke.ConvertTo(restoredHub); err != nil {
		t.Fatalf("ConvertTo: %v", err)
	}
	if restoredHub.Spec.FrontendSidecar != nil {
		t.Fatalf("stale frontendSidecar reference was restored: %q", *restoredHub.Spec.FrontendSidecar)
	}
	if restoredHub.Spec.PodTemplate != nil {
		if _, ok := findContainerByName(restoredHub.Spec.PodTemplate.Spec.Containers, sidecarName); ok {
			t.Fatalf("stale sidecar container was restored: %#v", restoredHub.Spec.PodTemplate.Spec.Containers)
		}
	}
}

func TestBugDGD_IntermediateSpokeDeletesGeneratedFrontendSidecarDropsHubOnlyContainer(t *testing.T) {
	alpha := &DynamoGraphDeployment{
		Name: "stale-generated-sidecar", Namespace: "ns",
		Spec: DynamoGraphDeploymentSpec{
			Services: map[string]*DynamoComponentDeploymentSharedSpec{
				"frontend": {
					ServiceName: "frontend",
					FrontendSidecar: &FrontendSidecarSpec{
						Image: "frontend:v1",
					},
				},
			},
		},
	}

	hub := &v1beta1.DynamoGraphDeployment{}
	if err := alpha.ConvertTo(hub); err != nil {
		t.Fatalf("ConvertTo alpha: %v", err)
	}
	addGeneratedFrontendSidecarHubOnlySecurityContext(t, hub.Spec.Components[0].PodTemplate)

	spoke := &DynamoGraphDeployment{}
	if err := spoke.ConvertFrom(hub); err != nil {
		t.Fatalf("ConvertFrom hub: %v", err)
	}
	raw, ok := spoke.Annotations[annDGDSpec]
	if !ok {
		t.Fatalf("expected sparse hub preservation in %q, got %v", annDGDSpec, spoke.Annotations)
	}
	preserved, ok := restoreDGDHubSpec(raw)
	if !ok {
		t.Fatalf("failed to restore %q payload: %s", annDGDSpec, raw)
	}
	if _, ok := findContainerByName(preserved.Components[0].PodTemplate.Spec.Containers, defaultFrontendSidecarContainerName); !ok {
		t.Fatalf("expected preserved generated frontend sidecar remainder, got %#v", preserved.Components[0].PodTemplate)
	}

	// Stage 2 edit: the v1alpha1 object removes the generated frontend sidecar
	// field but leaves preservation annotations untouched.
	component := spoke.Spec.Services["frontend"]
	component.FrontendSidecar = nil

	restoredHub := &v1beta1.DynamoGraphDeployment{}
	if err := spoke.ConvertTo(restoredHub); err != nil {
		t.Fatalf("ConvertTo spoke: %v", err)
	}
	restoredComponent := restoredHub.Spec.Components[0]
	if restoredComponent.FrontendSidecar != nil {
		t.Fatalf("stale frontendSidecar reference was restored: %q", *restoredComponent.FrontendSidecar)
	}
	if restoredComponent.PodTemplate != nil {
		if _, ok := findContainerByName(restoredComponent.PodTemplate.Spec.Containers, defaultFrontendSidecarContainerName); ok {
			t.Fatalf("stale generated sidecar container was restored: %#v", restoredComponent.PodTemplate.Spec.Containers)
		}
	}
}

func TestDGD_IntermediateSpokeDeletesFrontendSidecarContainerDropsHubReference(t *testing.T) {
	sidecarName := "sidecar"
	src := &v1beta1.DynamoGraphDeployment{
		Name: "stale-sidecar", Namespace: "ns",
		Spec: v1beta1.DynamoGraphDeploymentSpec{
			Components: []v1beta1.DynamoComponentDeploymentSharedSpec{
				{
					ComponentName:   "frontend",
					ComponentType:   v1beta1.ComponentTypeFrontend,
					FrontendSidecar: new(sidecarName),
					PodTemplate: &corev1.PodTemplateSpec{
						Spec: corev1.PodSpec{
							Containers: []corev1.Container{
								{Name: "main", Image: "main:v1"},
								{Name: sidecarName, Image: "frontend:v1"},
							},
						},
					},
				},
			},
		},
	}

	spoke := &DynamoGraphDeployment{}
	if err := spoke.ConvertFrom(src); err != nil {
		t.Fatalf("ConvertFrom: %v", err)
	}
	component := spoke.Spec.Services["frontend"]
	if component == nil || component.ExtraPodSpec == nil || component.ExtraPodSpec.PodSpec == nil {
		t.Fatalf("expected sidecar container to be represented in ExtraPodSpec, got %#v", component)
	}
	if _, ok := findContainerByName(component.ExtraPodSpec.PodSpec.Containers, sidecarName); !ok {
		t.Fatalf("expected sidecar container in spoke ExtraPodSpec, got %#v", component.ExtraPodSpec.PodSpec.Containers)
	}
	raw, ok := spoke.Annotations[annDGDSpec]
	if !ok {
		t.Fatalf("expected sparse hub preservation in %q, got %v", annDGDSpec, spoke.Annotations)
	}
	preserved, ok := restoreDGDHubSpec(raw)
	if !ok {
		t.Fatalf("failed to restore %q payload: %s", annDGDSpec, raw)
	}
	if len(preserved.Components) != 1 {
		t.Fatalf("expected one preserved component, got %#v", preserved.Components)
	}
	preservedSidecar, ok := findContainerByName(preserved.Components[0].PodTemplate.Spec.Containers, sidecarName)
	if !ok {
		t.Fatalf("expected preserved podTemplate to carry sidecar key, got %#v", preserved.Components[0].PodTemplate)
	}
	if preservedSidecar.Image != "" {
		t.Fatalf("expected sparse preserved sidecar key only, got %#v", preservedSidecar)
	}

	// Stage 2 edit: the v1alpha1 object removes the representable sidecar
	// container but leaves preservation annotations untouched.
	component.ExtraPodSpec.PodSpec.Containers = nil

	restoredHub := &v1beta1.DynamoGraphDeployment{}
	if err := spoke.ConvertTo(restoredHub); err != nil {
		t.Fatalf("ConvertTo: %v", err)
	}
	if len(restoredHub.Spec.Components) != 1 {
		t.Fatalf("expected one restored component, got %#v", restoredHub.Spec.Components)
	}
	restoredComponent := restoredHub.Spec.Components[0]
	if restoredComponent.FrontendSidecar != nil {
		t.Fatalf("stale frontendSidecar reference was restored: %q", *restoredComponent.FrontendSidecar)
	}
	if restoredComponent.PodTemplate != nil {
		if _, ok := findContainerByName(restoredComponent.PodTemplate.Spec.Containers, sidecarName); ok {
			t.Fatalf("stale sidecar container was restored: %#v", restoredComponent.PodTemplate.Spec.Containers)
		}
	}
}

func TestBugDGD_BetaOnlyCompilationCacheSubPathUpdateRoundTrips(t *testing.T) {
	in := &DynamoGraphDeployment{
		ObjectMeta: metav1.ObjectMeta{Name: "beta-only-subpath", Namespace: "ns"},
		Spec: DynamoGraphDeploymentSpec{
			Services: map[string]*DynamoComponentDeploymentSharedSpec{
				"worker": {
					ComponentType: "worker",
					VolumeMounts: []VolumeMount{
						{Name: "cache", MountPoint: "/cache", SubPath: "v1", UseAsCompilationCache: true},
					},
				},
			},
		},
	}
	wantHash, err := ComputeDGDWorkersSpecHash(in)
	if err != nil {
		t.Fatalf("ComputeDGDWorkersSpecHash(in) error = %v", err)
	}

	hub := &v1beta1.DynamoGraphDeployment{}
	if err := in.ConvertTo(hub); err != nil {
		t.Fatalf("ConvertTo() error = %v", err)
	}
	if hub.Spec.Components[0].CompilationCache == nil || hub.Spec.Components[0].CompilationCache.SubPath != "v1" {
		t.Fatalf("expected SubPath to be preserved in hub, got %#v", hub.Spec.Components[0].CompilationCache)
	}

	// Update only the SubPath in the hub (beta-only field)
	hub.Spec.Components[0].CompilationCache.SubPath = "v2"

	out := &DynamoGraphDeployment{}
	if err := out.ConvertFrom(hub); err != nil {
		t.Fatalf("ConvertFrom() error = %v", err)
	}
	want := []VolumeMount{{Name: "cache", MountPoint: "/cache", SubPath: "v2", UseAsCompilationCache: true}}
	if diff := cmp.Diff(want, out.Spec.Services["worker"].VolumeMounts); diff != "" {
		t.Fatalf("SubPath update was not applied correctly (-want +got):\n%s", diff)
	}

	// Verify round-trip stability
	outHash, err := ComputeDGDWorkersSpecHash(out)
	if err != nil {
		t.Fatalf("ComputeDGDWorkersSpecHash(out) error = %v", err)
	}

	hubAgain := &v1beta1.DynamoGraphDeployment{}
	if err := out.ConvertTo(hubAgain); err != nil {
		t.Fatalf("second ConvertTo() error = %v", err)
	}
	if hubAgain.Spec.Components[0].CompilationCache == nil || hubAgain.Spec.Components[0].CompilationCache.SubPath != "v2" {
		t.Fatalf("expected SubPath v2 to be preserved in second hub, got %#v", hubAgain.Spec.Components[0].CompilationCache)
	}

	outAgain := &DynamoGraphDeployment{}
	if err := outAgain.ConvertFrom(hubAgain); err != nil {
		t.Fatalf("second ConvertFrom() error = %v", err)
	}
	if diff := cmp.Diff(want, outAgain.Spec.Services["worker"].VolumeMounts); diff != "" {
		t.Fatalf("SubPath changed after second round-trip (-want +got):\n%s", diff)
	}

	gotHash, err := ComputeDGDWorkersSpecHash(outAgain)
	if err != nil {
		t.Fatalf("ComputeDGDWorkersSpecHash(outAgain) error = %v", err)
	}
	if gotHash != outHash {
		t.Fatalf("second round-trip hash = %q, want %q", gotHash, outHash)
	}
	if gotHash == wantHash {
		t.Fatalf("round-trip hash should have changed after SubPath update, got %q (same as original)", gotHash)
	}
}
