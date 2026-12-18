/*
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
 */

package controller

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"sort"
	"testing"
	"time"

	podcontroller "github.com/ai-dynamo/dynamo/deploy/operator/internal/controller/pods"

	grovev1alpha1 "github.com/ai-dynamo/grove/operator/api/core/v1alpha1"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/meta"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/tools/events"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"
	"sigs.k8s.io/controller-runtime/pkg/client/interceptor"
	"sigs.k8s.io/controller-runtime/pkg/event"

	configv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/config/v1alpha1"
	nvidiacomv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1alpha1"
	nvidiacomv1beta1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/common"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	commonController "github.com/ai-dynamo/dynamo/deploy/operator/internal/controller_common"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo"
)

const (
	testOldWorkerHash = "oldhash1"
	testNewWorkerHash = "newhash2"
)

// createTestDGD creates a DynamoGraphDeployment for testing with the given services
func createTestDGD(name string, services map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec) *nvidiacomv1beta1.DynamoGraphDeployment {
	return mustBetaDGD(&nvidiacomv1alpha1.DynamoGraphDeployment{
		Name:      name,
		Namespace: "default",
		Spec: nvidiacomv1alpha1.DynamoGraphDeploymentSpec{
			Services: services,
		},
	})
}

// testScheme registers the v1beta1 types once for use in createTestDCD.
var testScheme = func() *runtime.Scheme {
	s := runtime.NewScheme()
	if err := nvidiacomv1beta1.AddToScheme(s); err != nil {
		panic(err)
	}
	return s
}()

func createTestDCD(t testing.TB, dgd *nvidiacomv1beta1.DynamoGraphDeployment, src *nvidiacomv1alpha1.DynamoComponentDeployment) *nvidiacomv1beta1.DynamoComponentDeployment {
	t.Helper()
	dcd := betaDCD(t, src)
	if err := ctrl.SetControllerReference(dgd, dcd, testScheme); err != nil {
		t.Fatalf("set controller reference on test DCD: %v", err)
	}
	return dcd
}

type testReconcilerOption func(*fake.ClientBuilder)

// withObjects seeds the rollout test client with runtime objects beyond the DGD.
func withObjects(objs ...runtime.Object) testReconcilerOption {
	return func(b *fake.ClientBuilder) {
		b.WithRuntimeObjects(objs...)
	}
}

// withInterceptor routes all client method calls through the supplied
// interceptor.Funcs, letting tests inject API errors on specific code paths.
func withInterceptor(funcs interceptor.Funcs) testReconcilerOption {
	return func(b *fake.ClientBuilder) {
		b.WithInterceptorFuncs(funcs)
	}
}

func createTestDGDReconcilerWithStatus(dgd *nvidiacomv1beta1.DynamoGraphDeployment, opts ...testReconcilerOption) *DynamoGraphDeploymentReconciler {
	scheme := runtime.NewScheme()
	_ = nvidiacomv1alpha1.AddToScheme(scheme)
	_ = nvidiacomv1beta1.AddToScheme(scheme)
	_ = grovev1alpha1.AddToScheme(scheme)
	_ = corev1.AddToScheme(scheme)

	builder := fake.NewClientBuilder().
		WithScheme(scheme).
		WithRuntimeObjects(dgd).
		WithIndex(&corev1.Pod{}, podcontroller.ComponentIndex, podcontroller.ComponentIndexValues).
		WithStatusSubresource(&nvidiacomv1beta1.DynamoGraphDeployment{})
	for _, opt := range opts {
		opt(builder)
	}

	return &DynamoGraphDeploymentReconciler{
		Client:        builder.Build(),
		Recorder:      events.NewFakeRecorder(10),
		Config:        &configv1alpha1.OperatorConfiguration{},
		RuntimeConfig: &commonController.RuntimeConfig{},
		DockerSecretRetriever: &mockDockerSecretRetriever{
			GetSecretsFunc: func(namespace, imageName string) ([]string, error) {
				return []string{}, nil
			},
		},
	}
}

func createTestReconcilerWithStatus(
	dgd *nvidiacomv1beta1.DynamoGraphDeployment,
	opts ...testReconcilerOption,
) *dgdWorkerRolloutReconciler {
	reconciler := createTestDGDReconcilerWithStatus(dgd, opts...)
	return newDGDWorkerRolloutReconciler(reconciler.Client, reconciler.Recorder)
}

func newTestComponentWorkloadsReconciler(
	rollout *dgdWorkerRolloutReconciler,
) *componentWorkloadsReconciler {
	return newComponentWorkloadsReconciler(rollout.Client, rollout.GetRecorder(), rollout)
}

func (r *dgdWorkerRolloutReconciler) deleteOldWorkerDCDs(
	ctx context.Context,
	dgd *nvidiacomv1beta1.DynamoGraphDeployment,
	newWorkerHash string,
) error {
	oldDCDs, err := r.listOldWorkerDCDs(ctx, dgd, newWorkerHash)
	if err != nil {
		return fmt.Errorf("failed to list non-current worker DCDs: %w", err)
	}
	return r.deleteWorkerDCDs(ctx, oldDCDs)
}

func TestGroveWorkerHashSuffixMigration(t *testing.T) {
	tests := []struct {
		name         string
		existing     bool
		existingHash string
		hashChanged  bool
		wantSuffix   bool
	}{
		{name: "new PCS renders a suffix without a worker generation change", wantSuffix: true},
		{name: "legacy PCS with no generation change remains unsuffixed", existing: true},
		{name: "legacy PCS renders a suffix after a worker generation change", existing: true, hashChanged: true, wantSuffix: true},
		{name: "suffixed PCS continues rendering the suffix", existing: true, existingHash: "active", wantSuffix: true},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Log("Build the existing worker PCS and worker-generation transition")
			dgd := createTestDGD("test-dgd", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				"worker": {ComponentType: consts.ComponentTypeWorker},
			})
			var existing *grovev1alpha1.PodCliqueSet
			if tt.existing {
				existing = &grovev1alpha1.PodCliqueSet{Spec: grovev1alpha1.PodCliqueSetSpec{Template: grovev1alpha1.PodCliqueSetTemplateSpec{
					Cliques: []*grovev1alpha1.PodCliqueTemplateSpec{{Labels: map[string]string{consts.KubeLabelDynamoComponent: "worker"}}},
				}}}
				if tt.existingHash != "" {
					existing.Spec.Template.Cliques[0].Labels[consts.KubeLabelDynamoWorkerHash] = tt.existingHash
				}
			}

			t.Log("Verify suffix rendering from the worker generation")
			if got := shouldRenderGroveWorkerHashSuffix(groveReconcileRequest{DGD: dgd, IsDelegated: (*nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec).ManagedByExternalController}, existing, tt.hashChanged); got != tt.wantSuffix {
				t.Fatalf("shouldRenderGroveWorkerHashSuffix() = %t, want %t", got, tt.wantSuffix)
			}
		})
	}
}

func TestPlanUnsupportedWorkerHashTransitionIgnoresScaling(t *testing.T) {
	t.Log("Build an active worker generation and apply a replica-only change")
	dgd := createTestDGD("test-dgd", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
		"worker": {ComponentType: consts.ComponentTypeWorker, Replicas: new(int32(1))},
	})
	activeHash, err := dynamo.ComputeDGDWorkersSpecHash(dgd)
	require.NoError(t, err)
	dgd.Annotations = map[string]string{consts.AnnotationCurrentWorkerHashV2: activeHash}
	dgd.GetComponentByName("worker").Replicas = new(int32(2))
	reconciler := createTestReconcilerWithStatus(dgd)

	t.Log("Plan the unsupported pathway transition")
	transition, err := reconciler.planUnsupportedWorkerHashTransition(dgd)
	require.NoError(t, err)

	t.Log("Verify scaling does not arm a worker generation migration")
	assert.False(t, transition.hashChanged)
	assert.False(t, transition.needsCommit())
}

func TestPlanUnsupportedWorkerHashTransitionDoesNotCommit(t *testing.T) {
	t.Log("Build a DGD with a persisted worker hash and a changed worker spec")
	dgd := createTestDGD("test-dgd", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
		"worker": {
			ComponentType: consts.ComponentTypeWorker,
			Envs:          []corev1.EnvVar{{Name: "WORKER_VERSION", Value: "old"}},
		},
	})
	currentHash, err := dynamo.ComputeDGDWorkersSpecHash(dgd)
	require.NoError(t, err)
	dgd.Annotations = map[string]string{consts.AnnotationCurrentWorkerHashV2: currentHash}
	worker := dgd.GetComponentByName("worker")
	require.NotNil(t, worker)
	require.NotNil(t, worker.PodTemplate)
	require.NotEmpty(t, worker.PodTemplate.Spec.Containers)
	worker.PodTemplate.Spec.Containers[0].Env[0].Value = "new"
	reconciler := createTestReconcilerWithStatus(dgd)

	t.Log("Plan the unsupported worker hash transition")
	transition, err := reconciler.planUnsupportedWorkerHashTransition(dgd)
	require.NoError(t, err)

	t.Log("Verify planning detects the transition without mutating the DGD")
	require.True(t, transition.hashChanged)
	assert.Equal(t, currentHash, currentWorkerHashV2(dgd), "planning must not commit the DGD hash")
}

func TestGenerateGrovePodCliqueSetWorkerHashSuffix(t *testing.T) {
	tests := []struct {
		name             string
		workerHashSuffix bool
	}{
		{
			name:             "enabled",
			workerHashSuffix: true,
		},
		{
			name: "disabled",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Log("Build a DGD with the requested Grove worker suffix state")
			dgd := createTestDGD("test-dgd", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				"worker": {ComponentType: consts.ComponentTypeWorker},
			})
			lpxSource := newLPXHandoffSource(t, "node-local-v2-hybrid")
			dgd.Spec.Components = append(dgd.Spec.Components, lpxSource.Spec.Components[0], nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{
				ComponentName: "frontend", ComponentType: nvidiacomv1beta1.ComponentTypeFrontend,
				PodTemplate: &corev1.PodTemplateSpec{Labels: map[string]string{"test": "original"}},
			})
			before := dgd.DeepCopy()

			t.Log("Render the managed Grove components")
			req := groveReconcileRequest{DGD: dgd, IsDelegated: (*nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec).ManagedByExternalController}
			pcs, err := dynamo.GenerateGrovePodCliqueSet(
				t.Context(), dgd, req.IsDelegated,
				&configv1alpha1.OperatorConfiguration{}, &commonController.RuntimeConfig{},
				nil, nil, nil, nil, tt.workerHashSuffix, nil,
			)
			require.NoError(t, err)
			worker := podCliqueSetCliqueForComponent(pcs, "worker")
			require.NotNil(t, worker)
			require.Len(t, pcs.Spec.Template.Cliques, 2)
			require.Nil(t, podCliqueSetCliqueForComponent(pcs, "lpx"))
			frontend := podCliqueSetCliqueForComponent(pcs, "frontend")
			require.NotNil(t, frontend)
			frontend.Labels["test"] = "rendered"

			t.Log("Verify the rendered suffix and source DGD immutability")
			if tt.workerHashSuffix {
				wantHash, err := dynamo.ComputeDGDWorkersSpecHash(dgd)
				require.NoError(t, err)
				assert.Equal(t, wantHash, worker.Labels[consts.KubeLabelDynamoWorkerHash])
			} else {
				assert.Empty(t, worker.Labels[consts.KubeLabelDynamoWorkerHash])
			}
			assert.Nil(t, dgd.GetComponentByName("worker").PodTemplate)
			assert.Equal(t, before, dgd)
		})
	}
}

func TestGenerateGrovePodCliqueSetWorkerHashSuffixAppliesToEveryRoleTemplate(t *testing.T) {
	t.Log("Build a multinode worker with complete leader and worker PodTemplates")
	dgd := createTestDGD("test-dgd", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
		"worker": {
			ComponentType: consts.ComponentTypeWorker,
			Multinode:     &nvidiacomv1alpha1.MultinodeSpec{NodeCount: 2},
			Roles: []nvidiacomv1alpha1.ComponentRoleSpec{
				{
					Name: nvidiacomv1alpha1.ComponentRoleLeader,
					PodTemplate: &corev1.PodTemplateSpec{Spec: corev1.PodSpec{Containers: []corev1.Container{{
						Name: consts.MainContainerName, Image: "leader:1.5.0",
					}}}},
				},
				{
					Name: nvidiacomv1alpha1.ComponentRoleWorker,
					PodTemplate: &corev1.PodTemplateSpec{Spec: corev1.PodSpec{Containers: []corev1.Container{{
						Name: consts.MainContainerName, Image: "worker:1.5.0",
					}}}},
				},
			},
		},
	})

	t.Log("Render the Grove worker hash suffix")
	pcs, err := dynamo.GenerateGrovePodCliqueSet(
		t.Context(), dgd, (*nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec).ManagedByExternalController,
		&configv1alpha1.OperatorConfiguration{}, &commonController.RuntimeConfig{},
		nil, nil, nil, nil, true, nil,
	)
	require.NoError(t, err)
	wantHash, err := dynamo.ComputeDGDWorkersSpecHash(dgd)
	require.NoError(t, err)

	t.Log("Verify both rendered role cliques receive the managed hash without mutating the source")
	require.Len(t, pcs.Spec.Template.Cliques, 2)
	for _, clique := range pcs.Spec.Template.Cliques {
		assert.Equal(t, wantHash, clique.Labels[consts.KubeLabelDynamoWorkerHash])
	}
	for i := range dgd.GetComponentByName("worker").Roles {
		assert.Empty(t, dgd.GetComponentByName("worker").Roles[i].PodTemplate.Labels)
	}
}

func TestShouldTriggerRollingUpdate(t *testing.T) {
	tests := []struct {
		name         string
		services     map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec
		existingHash string // empty means no annotation, "compute" means compute from services
		expected     bool
	}{
		{
			name: "new deployment - no hash annotation",
			services: map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				"worker": {
					ComponentType: consts.ComponentTypeWorker,
					Envs:          []corev1.EnvVar{{Name: "FOO", Value: "bar"}},
				},
			},
			existingHash: "",
			expected:     false,
		},
		{
			name: "hash unchanged - matches current spec",
			services: map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				"worker": {
					ComponentType: consts.ComponentTypeWorker,
					Envs:          []corev1.EnvVar{{Name: "FOO", Value: "bar"}},
				},
			},
			existingHash: "compute",
			expected:     false,
		},
		{
			name: "unversioned legacy alpha hash - compatible migration does not trigger rollout",
			services: map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				"worker": {
					ComponentType: consts.ComponentTypeWorker,
					Envs:          []corev1.EnvVar{{Name: "FOO", Value: "bar"}},
					Resources: &nvidiacomv1alpha1.Resources{
						Requests: &nvidiacomv1alpha1.ResourceItem{CPU: "1"},
					},
				},
			},
			existingHash: "legacy-compute",
			expected:     false,
		},
		{
			name: "hash changed - differs from current spec",
			services: map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				"worker": {
					ComponentType: consts.ComponentTypeWorker,
					Envs:          []corev1.EnvVar{{Name: "FOO", Value: "new-value"}},
				},
			},
			existingHash: "old-hash-12345678",
			expected:     true,
		},
		{
			name: "frontend-only change - hash unchanged",
			services: map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				"frontend": {
					ComponentType: consts.ComponentTypeFrontend,
					Envs:          []corev1.EnvVar{{Name: "FRONTEND_VAR", Value: "changed"}},
				},
				"worker": {
					ComponentType: consts.ComponentTypeWorker,
					Envs:          []corev1.EnvVar{{Name: "WORKER_VAR", Value: "unchanged"}},
				},
			},
			existingHash: "compute",
			expected:     false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			dgd := createTestDGD("test-dgd", tt.services)

			if tt.existingHash == "compute" {
				const hash = "1a2b3c4d" // opaque stored v1 generation hash
				dgd.Annotations = map[string]string{
					consts.AnnotationCurrentWorkerHash:   hash,
					consts.AnnotationCurrentWorkerHashV2: betaDGDWorkersSpecHash(t, dgd),
				}
			} else if tt.existingHash == "legacy-compute" {
				const hash = "1a2b3c4d" // opaque stored v1 generation hash
				dgd.Annotations = map[string]string{
					consts.AnnotationCurrentWorkerHash: hash,
				}
			} else if tt.existingHash != "" {
				dgd.Annotations = map[string]string{consts.AnnotationCurrentWorkerHashV2: tt.existingHash}
			}

			r := createTestReconcilerWithStatus(dgd)
			result, err := r.shouldTriggerRollingUpdate(dgd)
			require.NoError(t, err)

			if result != tt.expected {
				t.Errorf("shouldTriggerRollingUpdate() = %v, expected %v", result, tt.expected)
			}
		})
	}
}

func TestShouldTriggerRollingUpdate_IgnoresReplicaChanges(t *testing.T) {
	dgd := createTestDGD("test-dgd", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
		"worker": {
			ComponentType: consts.ComponentTypeWorker,
			Envs:          []corev1.EnvVar{{Name: "FOO", Value: "bar"}},
		},
	})
	const legacyHash = "1a2b3c4d" // opaque stored v1 generation hash
	v2Hash := betaDGDWorkersSpecHash(t, dgd)
	dgd.Annotations = map[string]string{
		consts.AnnotationCurrentWorkerHash:   legacyHash,
		consts.AnnotationCurrentWorkerHashV2: v2Hash,
	}

	dgd.Spec.Components[0].Replicas = new(int32(10))

	r := createTestReconcilerWithStatus(dgd)
	desired, err := desiredWorkerHashes(dgd)
	require.NoError(t, err)
	assert.Equal(t, legacyHash, desired.v1)
	assert.Equal(t, v2Hash, desired.v2)

	trigger, err := r.shouldTriggerRollingUpdate(dgd)
	require.NoError(t, err)
	assert.False(t, trigger)
}

func TestShouldTriggerRollingUpdate_UsesResolvedRuntimeVersion(t *testing.T) {
	t.Log("define rollout decisions from current and desired runtime versions")
	tests := []struct {
		name            string
		image           string
		currentOverride string
		desiredOverride string
		wantTrigger     bool
	}{
		{
			name:            "triggers when the resolved override changes",
			image:           "registry.example/dynamo:custom",
			currentOverride: "1.5.0",
			desiredOverride: "1.5.1",
			wantTrigger:     true,
		},
		{
			name:            "does not trigger for an equivalent image-derived override",
			image:           "registry.example/dynamo:1.5.0",
			desiredOverride: "1.5.0",
			wantTrigger:     false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Log("create a worker DGD at the current runtime version")
			dgd := createTestDGD("test-dgd", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				"worker": {ComponentType: consts.ComponentTypeWorker},
			})
			dgd.Spec.Components[0].RuntimeVersionOverride = tt.currentOverride
			dgd.Spec.Components[0].PodTemplate = &corev1.PodTemplateSpec{
				Spec: corev1.PodSpec{
					Containers: []corev1.Container{{
						Name:  consts.MainContainerName,
						Image: tt.image,
					}},
				},
			}

			t.Log("record the current v2 worker hash")
			dgd.Annotations = map[string]string{
				consts.AnnotationCurrentWorkerHashV2: betaDGDWorkersSpecHash(t, dgd),
			}

			t.Log("apply the desired runtime override")
			dgd.Spec.Components[0].RuntimeVersionOverride = tt.desiredOverride

			t.Log("evaluate whether the desired runtime requires rollout")
			r := createTestReconcilerWithStatus(dgd)
			trigger, err := r.shouldTriggerRollingUpdate(dgd)
			require.NoError(t, err)
			assert.Equal(t, tt.wantTrigger, trigger)
		})
	}
}

func TestCanonicalWorkerHashLifecycle_FirstDeploySpecChangeAndCompletion(t *testing.T) {
	dgd := createTestDGD("test-dgd", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
		"worker": {
			ComponentType: consts.ComponentTypeWorker,
			Envs: []corev1.EnvVar{
				{Name: "FOO", Value: "bar"},
			},
			Resources: &nvidiacomv1alpha1.Resources{
				Requests: &nvidiacomv1alpha1.ResourceItem{CPU: "1"},
			},
		},
	})

	// Create reconciler with DGD already in the fake client (simulates existing resource)
	r := createTestReconcilerWithStatus(dgd)
	ctx := context.Background()

	// Initialize the hash
	err := r.initializeWorkerHashIfNeeded(ctx, dgd)
	require.NoError(t, err)

	// Verify only the v2 hash was set.
	hash := currentWorkerHashV2(dgd)
	assert.NotEmpty(t, hash, "Hash should be set after initialization")
	assert.NotContains(t, dgd.Annotations, consts.AnnotationCurrentWorkerHash)

	// Fresh deployments store one canonical v2 hash.
	expectedV2Hash := betaDGDWorkersSpecHash(t, dgd)
	assert.Equal(t, expectedV2Hash, hash)

	// A later worker change rolls directly from one canonical v2 generation to the next.
	dgd.Spec.Components[0].PodTemplate.Spec.Containers[0].Env = append(
		dgd.Spec.Components[0].PodTemplate.Spec.Containers[0].Env,
		corev1.EnvVar{Name: "NEW_WORKER_SETTING", Value: "true"},
	)
	newV2Hash := betaDGDWorkersSpecHash(t, dgd)
	const legacyHash = "1a2b3c4d" // opaque stand-in for the retired v1 generation hash
	require.NotEqual(t, expectedV2Hash, newV2Hash)
	require.NotEqual(t, legacyHash, newV2Hash)

	trigger, err := r.shouldTriggerRollingUpdate(dgd)
	require.NoError(t, err)
	require.True(t, trigger)

	rollingCtx, err := r.buildRollingUpdateContext(ctx, dgd, rollingUpdatePhase(dgd.Status.RollingUpdate))
	require.NoError(t, err)
	require.Equal(t, newV2Hash, rollingCtx.NewWorkerHash)
	require.NotEqual(t, legacyHash, rollingCtx.NewWorkerHash)

	require.NoError(t, r.completeRollingUpdate(ctx, dgd, &dgd.Status, newV2Hash))
	require.NotContains(t, dgd.Annotations, consts.AnnotationCurrentWorkerHash)
	require.Equal(t, newV2Hash, dgd.Annotations[consts.AnnotationCurrentWorkerHashV2])
}

func TestInitializeWorkerHashIfNeeded_MigratesOpaqueV1WithoutRollout(t *testing.T) {
	t.Log("Build a v1-only DGD with an opaque stored worker suffix")
	const existingHash = "existing-hash"
	dgd := createTestDGD("test-dgd", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
		"worker": {
			ComponentType: consts.ComponentTypeWorker,
			Envs: []corev1.EnvVar{
				{Name: "FOO", Value: "bar"},
			},
		},
	})
	dgd.Annotations = map[string]string{
		consts.AnnotationCurrentWorkerHash: existingHash,
	}
	desiredV2 := betaDGDWorkersSpecHash(t, dgd)

	t.Log("Migrate the annotation state without interpreting or replacing v1")
	r := createTestReconcilerWithStatus(dgd)
	err := r.initializeWorkerHashIfNeeded(context.Background(), dgd)
	require.NoError(t, err)
	assert.Equal(t, existingHash, currentWorkerHash(dgd))
	assert.Equal(t, desiredV2, currentWorkerHashV2(dgd))

	t.Log("Verify recording v2 did not turn the operator upgrade into a worker rollout")
	trigger, err := r.shouldTriggerRollingUpdate(dgd)
	require.NoError(t, err)
	assert.False(t, trigger)
}

func TestActiveV1OnlyRolloutRerollsUnderV2(t *testing.T) {
	tests := []struct {
		name  string
		phase nvidiacomv1beta1.RollingUpdatePhase
	}{
		{
			name:  "pending",
			phase: nvidiacomv1beta1.RollingUpdatePhasePending,
		},
		{
			name:  "in progress",
			phase: nvidiacomv1beta1.RollingUpdatePhaseInProgress,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Log("Build a v1-only DGD with an active rollout and a partially created target generation")
			const activeV1 = "active-v1"
			const targetV1 = "target-v1"
			dgd := createTestDGD("test-dgd", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				"worker": {
					ComponentType: consts.ComponentTypeWorker,
					Replicas:      new(int32(1)),
				},
			})
			dgd.Annotations = map[string]string{
				consts.AnnotationCurrentWorkerHash: activeV1,
			}
			dgd.Status.RollingUpdate = &nvidiacomv1beta1.RollingUpdateStatus{Phase: tt.phase}
			desiredV2 := betaDGDWorkersSpecHash(t, dgd)

			targetDCD := createTestDCD(t, dgd, &nvidiacomv1alpha1.DynamoComponentDeployment{
				Name:      "test-dgd-worker-target-v1",
				Namespace: dgd.Namespace,
				Labels: map[string]string{
					consts.KubeLabelDynamoGraphDeploymentName: dgd.Name,
					consts.KubeLabelDynamoWorkerHash:          targetV1,
				},
				Spec: nvidiacomv1alpha1.DynamoComponentDeploymentSpec{
					DynamoComponentDeploymentSharedSpec: nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
						ComponentType: consts.ComponentTypeWorker,
						ServiceName:   "worker",
						Replicas:      new(int32(1)),
					},
				},
			})
			r := createTestReconcilerWithStatus(dgd, withObjects(targetDCD))

			t.Log("Run two migration and rollout passes so Pending also reaches the former stuck-rollout path")
			for range 2 {
				require.NoError(t, r.initializeWorkerHashIfNeeded(context.Background(), dgd))
				_, rolloutErr := r.reconcileRollingUpdate(context.Background(), dgd, &dgd.Status)
				require.NoError(t, rolloutErr)
			}

			t.Log("Verify the rollout remains active under v2 without committing or deleting the partial v1 target")
			assert.Equal(t, nvidiacomv1beta1.RollingUpdatePhaseInProgress, dgd.Status.RollingUpdate.Phase)
			assert.Equal(t, activeV1, dgd.Annotations[consts.AnnotationCurrentWorkerHash])
			assert.NotContains(t, dgd.Annotations, consts.AnnotationCurrentWorkerHashV2)
			desired, err := desiredWorkerHashes(dgd)
			require.NoError(t, err)
			assert.Equal(t, desiredV2, activeWorkerHashForDCDGeneration(dgd, desired))
			require.NoError(t, r.Get(
				context.Background(),
				client.ObjectKeyFromObject(targetDCD),
				&nvidiacomv1beta1.DynamoComponentDeployment{},
			))
		})
	}
}

func TestActiveWorkerHashCandidatesV2Only(t *testing.T) {
	t.Log("Build a normal v2-only generation")
	dgd := createTestDGD("test-dgd", nil)
	dgd.Annotations = map[string]string{
		consts.AnnotationCurrentWorkerHashV2: "v2",
	}

	t.Log("Verify candidate lookup cannot fall back to an empty legacy hash")
	assert.Equal(t, []string{"v2"}, activeWorkerHashCandidates(dgd, workerGenerationHashes{v2: "v2"}))
}

func TestInitializeWorkerHashIfNeeded_PreservesLegacyAlphaHash(t *testing.T) {
	alpha := &nvidiacomv1alpha1.DynamoGraphDeployment{
		Name:      "test-dgd",
		Namespace: "default",
		Annotations: map[string]string{
			consts.AnnotationCurrentWorkerHash: "old-alpha-hash",
		},
		Spec: nvidiacomv1alpha1.DynamoGraphDeploymentSpec{
			Services: map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				"worker": {
					ComponentType: consts.ComponentTypeWorker,
					Envs:          []corev1.EnvVar{{Name: "FOO", Value: "bar"}},
					Resources: &nvidiacomv1alpha1.Resources{
						Requests: &nvidiacomv1alpha1.ResourceItem{CPU: "1"},
					},
				},
			},
		},
	}
	dgd := &nvidiacomv1beta1.DynamoGraphDeployment{}
	require.NoError(t, alpha.ConvertTo(dgd))
	const legacyHash = "1a2b3c4d" // opaque stored v1 generation hash
	v2Hash := betaDGDWorkersSpecHash(t, dgd)
	require.NotEqual(t, legacyHash, v2Hash)
	if dgd.Annotations == nil {
		dgd.Annotations = map[string]string{}
	}
	dgd.Annotations[consts.AnnotationCurrentWorkerHash] = legacyHash

	r := createTestReconcilerWithStatus(dgd)
	err := r.initializeWorkerHashIfNeeded(context.Background(), dgd)
	require.NoError(t, err)

	assert.Equal(t, legacyHash, currentWorkerHash(dgd))
	assert.Equal(t, v2Hash, dgd.Annotations[consts.AnnotationCurrentWorkerHashV2])
	trigger, err := r.shouldTriggerRollingUpdate(dgd)
	require.NoError(t, err)
	assert.False(t, trigger)

	ctx, err := r.buildRollingUpdateContext(context.Background(), dgd, rollingUpdatePhase(dgd.Status.RollingUpdate))
	require.NoError(t, err)
	assert.Equal(t, legacyHash, ctx.NewWorkerHash)
	assert.False(t, ctx.InProgress())
	assert.NotEqual(t, v2Hash, ctx.NewWorkerHash)
}

func TestLegacyAlphaHashCompatibility_NoOpUpgradeUsesExistingWorkerGeneration(t *testing.T) {
	alpha := &nvidiacomv1alpha1.DynamoGraphDeployment{
		Name:      "qwen",
		Namespace: "default",
		Annotations: map[string]string{
			consts.AnnotationCurrentWorkerHash: "old-alpha-hash",
		},
		Spec: nvidiacomv1alpha1.DynamoGraphDeploymentSpec{
			BackendFramework: "vllm",
			Services: map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				"VllmDecodeWorker": {
					ComponentType:    consts.ComponentTypeWorker,
					SubComponentType: consts.ComponentTypeDecode,
					Envs:             []corev1.EnvVar{{Name: "MODEL_PATH", Value: "Qwen/Qwen3-0.6B"}},
					Resources: &nvidiacomv1alpha1.Resources{
						Requests: &nvidiacomv1alpha1.ResourceItem{GPU: "1"},
					},
				},
			},
		},
	}
	dgd := &nvidiacomv1beta1.DynamoGraphDeployment{}
	require.NoError(t, alpha.ConvertTo(dgd))
	const legacyHash = "1a2b3c4d" // opaque stored v1 generation hash
	v2Hash := betaDGDWorkersSpecHash(t, dgd)
	require.NotEqual(t, legacyHash, v2Hash)
	if dgd.Annotations == nil {
		dgd.Annotations = map[string]string{}
	}
	dgd.Annotations[consts.AnnotationCurrentWorkerHash] = legacyHash

	r := createTestReconcilerWithStatus(dgd)
	require.NoError(t, r.initializeWorkerHashIfNeeded(context.Background(), dgd))

	trigger, err := r.shouldTriggerRollingUpdate(dgd)
	require.NoError(t, err)
	require.False(t, trigger)

	rollingCtx, err := r.buildRollingUpdateContext(context.Background(), dgd, rollingUpdatePhase(dgd.Status.RollingUpdate))
	require.NoError(t, err)
	require.Equal(t, legacyHash, rollingCtx.NewWorkerHash)
	require.False(t, rollingCtx.InProgress())

	dcds, err := dynamo.GenerateDynamoComponentsDeployments(dgd, nil, nil, rollingCtx)
	require.NoError(t, err)
	require.Equal(t, "qwen-vllmdecodeworker-"+legacyHash, dcds["VllmDecodeWorker"].Name)
	require.NotEqual(t, "qwen-vllmdecodeworker-"+v2Hash, dcds["VllmDecodeWorker"].Name)
}

func TestLegacyAlphaHashCompatibility_WorkerSpecChangeUsesNewV2Generation(t *testing.T) {
	dgd := createTestDGD("test-dgd", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
		"worker": {
			ComponentType: consts.ComponentTypeWorker,
			Envs:          []corev1.EnvVar{{Name: "FOO", Value: "bar"}},
			Resources: &nvidiacomv1alpha1.Resources{
				Requests: &nvidiacomv1alpha1.ResourceItem{CPU: "1"},
			},
		},
	})
	const legacyHash = "1a2b3c4d" // opaque stored v1 generation hash
	v2Hash := betaDGDWorkersSpecHash(t, dgd)
	require.NotEqual(t, legacyHash, v2Hash)
	if dgd.Annotations == nil {
		dgd.Annotations = map[string]string{}
	}
	dgd.Annotations[consts.AnnotationCurrentWorkerHash] = legacyHash

	r := createTestReconcilerWithStatus(dgd)
	require.NoError(t, r.initializeWorkerHashIfNeeded(context.Background(), dgd))
	require.Equal(t, legacyHash, dgd.Annotations[consts.AnnotationCurrentWorkerHash])
	require.Equal(t, v2Hash, dgd.Annotations[consts.AnnotationCurrentWorkerHashV2])

	dgd.Spec.Components[0].PodTemplate.Spec.Containers[0].Env = append(
		dgd.Spec.Components[0].PodTemplate.Spec.Containers[0].Env,
		corev1.EnvVar{Name: "NEW_WORKER_SETTING", Value: "true"},
	)
	newV2Hash := betaDGDWorkersSpecHash(t, dgd)
	require.NotEqual(t, v2Hash, newV2Hash)

	require.NoError(t, r.migrateCurrentWorkerHashIfNeeded(context.Background(), dgd))

	trigger, err := r.shouldTriggerRollingUpdate(dgd)
	require.NoError(t, err)
	require.True(t, trigger)

	rollingCtx, err := r.buildRollingUpdateContext(context.Background(), dgd, rollingUpdatePhase(dgd.Status.RollingUpdate))
	require.NoError(t, err)
	require.Equal(t, newV2Hash, rollingCtx.NewWorkerHash)
	require.NotEqual(t, legacyHash, rollingCtx.NewWorkerHash)
}

func TestLegacyAlphaHashCompatibility_V2OnlyChangeUsesNewV2Generation(t *testing.T) {
	dgd := createTestDGD("test-dgd", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
		"worker": {
			ComponentType: consts.ComponentTypeWorker,
			Envs:          []corev1.EnvVar{{Name: "FOO", Value: "bar"}},
		},
	})
	dgd.Spec.BackendFramework = "vllm"
	const legacyHash = "1a2b3c4d" // opaque stored v1 generation hash
	v2Hash := betaDGDWorkersSpecHash(t, dgd)
	dgd.Annotations = map[string]string{
		consts.AnnotationCurrentWorkerHash:   legacyHash,
		consts.AnnotationCurrentWorkerHashV2: v2Hash,
	}

	r := createTestReconcilerWithStatus(dgd)
	dgd.Spec.BackendFramework = "sglang"

	newV2Hash := betaDGDWorkersSpecHash(t, dgd)
	require.NotEqual(t, v2Hash, newV2Hash)

	require.NoError(t, r.migrateCurrentWorkerHashIfNeeded(context.Background(), dgd))
	require.Equal(t, legacyHash, dgd.Annotations[consts.AnnotationCurrentWorkerHash])
	require.Equal(t, v2Hash, dgd.Annotations[consts.AnnotationCurrentWorkerHashV2])

	trigger, err := r.shouldTriggerRollingUpdate(dgd)
	require.NoError(t, err)
	require.True(t, trigger)

	rollingCtx, err := r.buildRollingUpdateContext(context.Background(), dgd, rollingUpdatePhase(dgd.Status.RollingUpdate))
	require.NoError(t, err)
	require.Equal(t, newV2Hash, rollingCtx.NewWorkerHash)
	require.NotEqual(t, legacyHash, rollingCtx.NewWorkerHash)

	require.NoError(t, r.completeRollingUpdate(context.Background(), dgd, &dgd.Status, newV2Hash))
	require.Empty(t, dgd.Annotations[consts.AnnotationCurrentWorkerHash])
	require.Equal(t, newV2Hash, dgd.Annotations[consts.AnnotationCurrentWorkerHashV2])
}

func TestUnsupportedPathwayMigratesV1OnlyAndKeepsV2OnlyGeneration(t *testing.T) {
	dgd := createTestDGD("test-dgd", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
		"worker": {
			ComponentType: consts.ComponentTypeWorker,
			Envs:          []corev1.EnvVar{{Name: "FOO", Value: "bar"}},
			Multinode:     &nvidiacomv1alpha1.MultinodeSpec{NodeCount: 2},
		},
	})
	dgd.Spec.BackendFramework = "vllm"
	const legacyHash = "1a2b3c4d" // opaque stored v1 generation hash
	v2Hash := betaDGDWorkersSpecHash(t, dgd)
	dgd.Annotations = map[string]string{
		consts.AnnotationCurrentWorkerHash: legacyHash,
	}

	r := createTestReconcilerWithStatus(dgd)
	require.False(t, supportsManagedRollingUpdate(dgd))

	require.NoError(t, r.migrateCurrentWorkerHashIfNeeded(context.Background(), dgd))
	require.Equal(t, legacyHash, dgd.Annotations[consts.AnnotationCurrentWorkerHash])
	require.Equal(t, v2Hash, dgd.Annotations[consts.AnnotationCurrentWorkerHashV2])

	trigger, err := r.shouldTriggerRollingUpdate(dgd)
	require.NoError(t, err)
	require.False(t, trigger)

	dgd.Spec.BackendFramework = "sglang"

	newV2Hash := betaDGDWorkersSpecHash(t, dgd)
	require.NotEqual(t, v2Hash, newV2Hash)

	require.NoError(t, r.migrateCurrentWorkerHashIfNeeded(context.Background(), dgd))
	require.Equal(t, legacyHash, dgd.Annotations[consts.AnnotationCurrentWorkerHash])
	require.Equal(t, v2Hash, dgd.Annotations[consts.AnnotationCurrentWorkerHashV2])

	desired, err := desiredWorkerHashes(dgd)
	require.NoError(t, err)
	completed := r.workerHashesForUnsupportedPathway(dgd, desired)
	require.Empty(t, completed.v1)
	require.Equal(t, newV2Hash, completed.v2)

	r.setCurrentWorkerHashes(dgd, completed)
	rollingCtx, err := r.buildRollingUpdateContext(context.Background(), dgd, rollingUpdatePhase(dgd.Status.RollingUpdate))
	require.NoError(t, err)
	require.Equal(t, newV2Hash, rollingCtx.NewWorkerHash)
}

func TestComponentProgram_SupportsManagedRollingUpdate(t *testing.T) {
	tests := []struct {
		name     string
		services map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec
		expected bool
	}{
		{
			name: "standard single-node deployment",
			services: map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				"worker": {ComponentType: consts.ComponentTypeWorker},
			},
			expected: true,
		},
		{
			name: "multinode deployment",
			services: map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				"worker": {
					ComponentType: consts.ComponentTypeWorker,
					Multinode:     &nvidiacomv1alpha1.MultinodeSpec{NodeCount: 4},
				},
			},
			expected: false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			dgd := createTestDGD("test-dgd", tt.services)

			result := supportsManagedRollingUpdate(dgd)
			if result != tt.expected {
				t.Errorf("supportsManagedRollingUpdate() = %v, expected %v", result, tt.expected)
			}
		})
	}
}

func TestWorkerHashChanges_OnlyWhenWorkerSpecChanges(t *testing.T) {
	// Test that hash only changes when worker specs change, not frontend specs
	workerEnvs := []corev1.EnvVar{{Name: "WORKER_VAR", Value: "value1"}}
	frontendEnvs := []corev1.EnvVar{{Name: "FRONTEND_VAR", Value: "value1"}}

	dgd1 := createTestDGD("test", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
		"worker":   {ComponentType: consts.ComponentTypeWorker, Envs: workerEnvs},
		"frontend": {ComponentType: consts.ComponentTypeFrontend, Envs: frontendEnvs},
	})

	hash1 := betaDGDWorkersSpecHash(t, dgd1)

	// Change only frontend envs
	dgd2 := createTestDGD("test", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
		"worker":   {ComponentType: consts.ComponentTypeWorker, Envs: workerEnvs},
		"frontend": {ComponentType: consts.ComponentTypeFrontend, Envs: []corev1.EnvVar{{Name: "FRONTEND_VAR", Value: "changed"}}},
	})

	hash2 := betaDGDWorkersSpecHash(t, dgd2)
	assert.Equal(t, hash1, hash2, "Hash should not change when only frontend changes")

	// Change worker envs
	dgd3 := createTestDGD("test", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
		"worker":   {ComponentType: consts.ComponentTypeWorker, Envs: []corev1.EnvVar{{Name: "WORKER_VAR", Value: "changed"}}},
		"frontend": {ComponentType: consts.ComponentTypeFrontend, Envs: frontendEnvs},
	})

	hash3 := betaDGDWorkersSpecHash(t, dgd3)
	assert.NotEqual(t, hash1, hash3, "Hash should change when worker specs change")
}

func TestWorkerHashChanges_PrefillAndDecode(t *testing.T) {
	// Test that prefill and decode component types are also considered workers
	dgd1 := createTestDGD("test", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
		"prefill": {ComponentType: consts.ComponentTypePrefill, Envs: []corev1.EnvVar{{Name: "VAR", Value: "v1"}}},
		"decode":  {ComponentType: consts.ComponentTypeDecode, Envs: []corev1.EnvVar{{Name: "VAR", Value: "v1"}}},
	})

	hash1 := betaDGDWorkersSpecHash(t, dgd1)
	assert.NotEmpty(t, hash1, "Hash should be computed for prefill/decode")

	// Change prefill spec
	dgd2 := createTestDGD("test", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
		"prefill": {ComponentType: consts.ComponentTypePrefill, Envs: []corev1.EnvVar{{Name: "VAR", Value: "v2"}}},
		"decode":  {ComponentType: consts.ComponentTypeDecode, Envs: []corev1.EnvVar{{Name: "VAR", Value: "v1"}}},
	})

	hash2 := betaDGDWorkersSpecHash(t, dgd2)
	assert.NotEqual(t, hash1, hash2, "Hash should change when prefill specs change")

	// Change decode spec
	dgd3 := createTestDGD("test", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
		"prefill": {ComponentType: consts.ComponentTypePrefill, Envs: []corev1.EnvVar{{Name: "VAR", Value: "v1"}}},
		"decode":  {ComponentType: consts.ComponentTypeDecode, Envs: []corev1.EnvVar{{Name: "VAR", Value: "v2"}}},
	})

	hash3 := betaDGDWorkersSpecHash(t, dgd3)
	assert.NotEqual(t, hash1, hash3, "Hash should change when decode specs change")
}

func TestGetOrCreateRollingUpdateStatus(t *testing.T) {
	tests := []struct {
		name           string
		existingStatus *nvidiacomv1beta1.RollingUpdateStatus
		expectedPhase  nvidiacomv1beta1.RollingUpdatePhase
	}{
		{
			name:           "creates new status when nil",
			existingStatus: nil,
			expectedPhase:  nvidiacomv1beta1.RollingUpdatePhaseNone,
		},
		{
			name: "returns existing status",
			existingStatus: &nvidiacomv1beta1.RollingUpdateStatus{
				Phase: nvidiacomv1beta1.RollingUpdatePhaseInProgress,
			},
			expectedPhase: nvidiacomv1beta1.RollingUpdatePhaseInProgress,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			dgd := createTestDGD("test-dgd", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				"worker": {ComponentType: consts.ComponentTypeWorker},
			})
			dgd.Status.RollingUpdate = tt.existingStatus

			r := createTestReconcilerWithStatus(dgd)
			status := r.getOrCreateRollingUpdateStatus(&dgd.Status)

			assert.NotNil(t, status)
			assert.Equal(t, tt.expectedPhase, status.Phase)
		})
	}
}

func TestIsRollingUpdateInProgress(t *testing.T) {
	tests := []struct {
		name     string
		status   *nvidiacomv1beta1.RollingUpdateStatus
		expected bool
	}{
		{
			name:     "nil status - not in progress",
			status:   nil,
			expected: false,
		},
		{
			name:     "phase none - not in progress",
			status:   &nvidiacomv1beta1.RollingUpdateStatus{Phase: nvidiacomv1beta1.RollingUpdatePhaseNone},
			expected: false,
		},
		{
			name:     "phase pending - in progress",
			status:   &nvidiacomv1beta1.RollingUpdateStatus{Phase: nvidiacomv1beta1.RollingUpdatePhasePending},
			expected: true,
		},
		{
			name:     "phase in progress - in progress",
			status:   &nvidiacomv1beta1.RollingUpdateStatus{Phase: nvidiacomv1beta1.RollingUpdatePhaseInProgress},
			expected: true,
		},
		{
			name:     "phase completed - not in progress",
			status:   &nvidiacomv1beta1.RollingUpdateStatus{Phase: nvidiacomv1beta1.RollingUpdatePhaseCompleted},
			expected: false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			dgd := createTestDGD("test-dgd", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				"worker": {ComponentType: consts.ComponentTypeWorker},
			})
			dgd.Status.RollingUpdate = tt.status

			result := isRollingUpdateInProgress(&dgd.Status)

			assert.Equal(t, tt.expected, result)
		})
	}
}

func TestGetDesiredWorkerReplicas(t *testing.T) {
	tests := []struct {
		name     string
		services map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec
		expected int32
	}{
		{
			name: "single worker with replicas",
			services: map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				"worker": {
					ComponentType: consts.ComponentTypeWorker,
					Replicas:      new(int32(3)),
				},
			},
			expected: 3,
		},
		{
			name: "single worker without replicas defaults to 1",
			services: map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				"worker": {
					ComponentType: consts.ComponentTypeWorker,
				},
			},
			expected: 1,
		},
		{
			name: "multiple workers",
			services: map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				"prefill": {
					ComponentType: consts.ComponentTypePrefill,
					Replicas:      new(int32(2)),
				},
				"decode": {
					ComponentType: consts.ComponentTypeDecode,
					Replicas:      new(int32(4)),
				},
			},
			expected: 6,
		},
		{
			name: "workers and frontend - only counts workers",
			services: map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				"frontend": {
					ComponentType: consts.ComponentTypeFrontend,
					Replicas:      new(int32(2)),
				},
				"worker": {
					ComponentType: consts.ComponentTypeWorker,
					Replicas:      new(int32(3)),
				},
			},
			expected: 3,
		},
		{
			name:     "no workers",
			services: map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{},
			expected: 0,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			dgd := createTestDGD("test-dgd", tt.services)
			r := createTestReconcilerWithStatus(dgd)

			result := r.getDesiredWorkerReplicas(dgd)
			assert.Equal(t, tt.expected, result)
		})
	}
}

func TestDeleteOldWorkerDCDs(t *testing.T) {
	newWorkerHash := testNewWorkerHash

	dgd := createTestDGD("test-dgd", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
		"worker": {ComponentType: consts.ComponentTypeWorker},
	})

	// Create DCD with old worker hash
	oldDCD1 := createTestDCD(t, dgd, &nvidiacomv1alpha1.DynamoComponentDeployment{
		Name:      "test-dgd-worker-oldhash1",
		UID:       types.UID("observed-old-generation"),
		Namespace: "default",
		Labels: map[string]string{
			consts.KubeLabelDynamoGraphDeploymentName: "test-dgd",
			consts.KubeLabelDynamoWorkerHash:          testOldWorkerHash,
		},
		Spec: nvidiacomv1alpha1.DynamoComponentDeploymentSpec{
			DynamoComponentDeploymentSharedSpec: nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: consts.ComponentTypeWorker,
			},
		},
	})

	// Create DCD with new worker hash (should not be deleted)
	newDCD := createTestDCD(t, dgd, &nvidiacomv1alpha1.DynamoComponentDeployment{
		Name:      "test-dgd-worker-newhash2",
		Namespace: "default",
		Labels: map[string]string{
			consts.KubeLabelDynamoGraphDeploymentName: "test-dgd",
			consts.KubeLabelDynamoWorkerHash:          newWorkerHash,
		},
		Spec: nvidiacomv1alpha1.DynamoComponentDeploymentSpec{
			DynamoComponentDeploymentSharedSpec: nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: consts.ComponentTypeWorker,
			},
		},
	})

	var deleteOptions client.DeleteOptions
	r := createTestReconcilerWithStatus(
		dgd,
		withObjects(oldDCD1, newDCD),
		withInterceptor(interceptor.Funcs{
			Delete: func(ctx context.Context, writer client.WithWatch, object client.Object, options ...client.DeleteOption) error {
				for _, option := range options {
					option.ApplyToDelete(&deleteOptions)
				}
				return writer.Delete(ctx, object, options...)
			},
		}),
	)
	ctx := context.Background()

	// Delete old worker DCDs
	err := r.deleteOldWorkerDCDs(ctx, dgd, newWorkerHash)
	require.NoError(t, err)
	require.NotNil(t, deleteOptions.Preconditions)
	require.NotNil(t, deleteOptions.Preconditions.UID)
	assert.Equal(t, oldDCD1.UID, *deleteOptions.Preconditions.UID)

	// Verify old DCD is deleted
	dcdList := &nvidiacomv1beta1.DynamoComponentDeploymentList{}
	err = r.List(ctx, dcdList)
	require.NoError(t, err)

	// Should only have the new DCD remaining
	assert.Len(t, dcdList.Items, 1)
	assert.Equal(t, "test-dgd-worker-newhash2", dcdList.Items[0].Name)
}

func TestDeleteOldWorkerDCDs_NoDCDsToDelete(t *testing.T) {
	dgd := createTestDGD("test-dgd", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
		"worker": {ComponentType: consts.ComponentTypeWorker},
	})

	r := createTestReconcilerWithStatus(dgd)
	ctx := context.Background()

	// Delete old worker DCDs when there are none - should not error
	err := r.deleteOldWorkerDCDs(ctx, dgd, "somehash")
	require.NoError(t, err)
}

func TestDCDObservesWorkerHash(t *testing.T) {
	const targetHash = "targethash"

	makeDCD := func(name, componentName, componentType, hash string) *nvidiacomv1alpha1.DynamoComponentDeployment {
		return &nvidiacomv1alpha1.DynamoComponentDeployment{
			Name:      name,
			Namespace: "default",
			Labels: map[string]string{
				consts.KubeLabelDynamoGraphDeploymentName: "test-dgd",
				consts.KubeLabelDynamoWorkerHash:          hash,
			},
			Spec: nvidiacomv1alpha1.DynamoComponentDeploymentSpec{
				DynamoComponentDeploymentSharedSpec: nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
					ComponentType: componentType,
					ServiceName:   componentName,
				},
			},
		}
	}

	// DCDs are constructed before dgd exists in the table loop; use a fixed-name DGD
	// (empty UID matches all test DGDs) so IsControlledBy passes inside the loop.
	ownerDGD := createTestDGD("test-dgd", nil)
	prefillDCD := betaDCD(t, makeDCD("test-dgd-prefill-"+targetHash, "prefill", string(consts.ComponentTypePrefill), targetHash))
	require.NoError(t, ctrl.SetControllerReference(ownerDGD, prefillDCD, testScheme))
	decodeDCD := betaDCD(t, makeDCD("test-dgd-decode-"+targetHash, "decode", string(consts.ComponentTypeDecode), targetHash))
	require.NoError(t, ctrl.SetControllerReference(ownerDGD, decodeDCD, testScheme))

	tests := []struct {
		name     string
		services map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec
		objs     []runtime.Object
		want     bool
	}{
		{
			name: "single worker component with matching DCD",
			services: map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				"prefill": {ComponentType: consts.ComponentTypePrefill},
			},
			objs: []runtime.Object{prefillDCD},
			want: true,
		},
		{
			name: "single worker component with no DCD in cache",
			services: map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				"prefill": {ComponentType: consts.ComponentTypePrefill},
			},
			objs: nil,
			want: false,
		},
		{
			name: "two worker components both observed",
			services: map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				"prefill": {ComponentType: consts.ComponentTypePrefill},
				"decode":  {ComponentType: consts.ComponentTypeDecode},
			},
			objs: []runtime.Object{prefillDCD, decodeDCD},
			want: true,
		},
		{
			name: "two worker components only one observed",
			services: map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				"prefill": {ComponentType: consts.ComponentTypePrefill},
				"decode":  {ComponentType: consts.ComponentTypeDecode},
			},
			objs: []runtime.Object{prefillDCD},
			want: false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			dgd := createTestDGD("test-dgd", tt.services)
			r := createTestReconcilerWithStatus(dgd, withObjects(tt.objs...))

			got, err := r.dcdObservesWorkerHash(context.Background(), dgd, targetHash)
			require.NoError(t, err)
			assert.Equal(t, tt.want, got)
		})
	}
}

func TestContinueRollingUpdate_UpdatedComponentsPartialCompletion(t *testing.T) {
	oldWorkerHash := testOldWorkerHash
	newWorkerHash := testNewWorkerHash

	dgd := createTestDGD("test-dgd", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
		"prefill": {
			ComponentType: consts.ComponentTypePrefill,
			Replicas:      new(int32(2)),
		},
		"decode": {
			ComponentType: consts.ComponentTypeDecode,
			Replicas:      new(int32(3)),
		},
	})
	dgd.Annotations = map[string]string{
		consts.AnnotationCurrentWorkerHash: oldWorkerHash,
	}
	dgd.Status.RollingUpdate = &nvidiacomv1beta1.RollingUpdateStatus{
		Phase: nvidiacomv1beta1.RollingUpdatePhaseInProgress,
	}

	// New DCDs: prefill fully ready, decode not ready yet
	newPrefillDCD := createTestDCD(t, dgd, &nvidiacomv1alpha1.DynamoComponentDeployment{
		Name:      "test-dgd-prefill-" + newWorkerHash[:8],
		Namespace: "default",
		Labels: map[string]string{
			consts.KubeLabelDynamoGraphDeploymentName: "test-dgd",
			consts.KubeLabelDynamoWorkerHash:          newWorkerHash,
		},
		Spec: nvidiacomv1alpha1.DynamoComponentDeploymentSpec{
			DynamoComponentDeploymentSharedSpec: nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: consts.ComponentTypePrefill,
				ServiceName:   "prefill",
				Replicas:      new(int32(2)),
			},
		},
		Status: nvidiacomv1alpha1.DynamoComponentDeploymentStatus{
			Service: &nvidiacomv1alpha1.ServiceReplicaStatus{
				ReadyReplicas: new(int32(2)),
			},
		},
	})

	newDecodeDCD := createTestDCD(t, dgd, &nvidiacomv1alpha1.DynamoComponentDeployment{
		Name:      "test-dgd-decode-" + newWorkerHash[:8],
		Namespace: "default",
		Labels: map[string]string{
			consts.KubeLabelDynamoGraphDeploymentName: "test-dgd",
			consts.KubeLabelDynamoWorkerHash:          newWorkerHash,
		},
		Spec: nvidiacomv1alpha1.DynamoComponentDeploymentSpec{
			DynamoComponentDeploymentSharedSpec: nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: consts.ComponentTypeDecode,
				ServiceName:   "decode",
				Replicas:      new(int32(3)),
			},
		},
		Status: nvidiacomv1alpha1.DynamoComponentDeploymentStatus{
			Service: &nvidiacomv1alpha1.ServiceReplicaStatus{
				ReadyReplicas: new(int32(1)), // Not yet fully ready
			},
		},
	})

	// Old DCDs: prefill gone, decode still has replicas
	oldDecodeDCD := createTestDCD(t, dgd, &nvidiacomv1alpha1.DynamoComponentDeployment{
		Name:      "test-dgd-decode-" + oldWorkerHash[:8],
		Namespace: "default",
		Labels: map[string]string{
			consts.KubeLabelDynamoGraphDeploymentName: "test-dgd",
			consts.KubeLabelDynamoWorkerHash:          oldWorkerHash,
		},
		Spec: nvidiacomv1alpha1.DynamoComponentDeploymentSpec{
			DynamoComponentDeploymentSharedSpec: nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: consts.ComponentTypeDecode,
				ServiceName:   "decode",
				Replicas:      new(int32(3)),
			},
		},
		Status: nvidiacomv1alpha1.DynamoComponentDeploymentStatus{
			Service: &nvidiacomv1alpha1.ServiceReplicaStatus{
				ReadyReplicas: new(int32(2)), // Still has old replicas
			},
		},
	})

	r := createTestReconcilerWithStatus(dgd, withObjects(newPrefillDCD, newDecodeDCD, oldDecodeDCD))
	ctx := context.Background()

	rollingUpdateStatus := dgd.Status.RollingUpdate
	_, err := r.continueRollingUpdate(ctx, dgd, &dgd.Status, newWorkerHash, r.now(), 0)
	require.NoError(t, err)

	// Prefill is updated (new ready >= desired, old gone), decode is not
	assert.Equal(t, []string{"prefill"}, rollingUpdateStatus.UpdatedComponents)
	// Rolling update should remain in progress since not all services are updated
	assert.Equal(t, nvidiacomv1beta1.RollingUpdatePhaseInProgress, rollingUpdateStatus.Phase)
}

func TestContinueRollingUpdate_AggregateReadyButPerServiceNot(t *testing.T) {
	oldWorkerHash := testOldWorkerHash
	newWorkerHash := testNewWorkerHash

	dgd := createTestDGD("test-dgd", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
		"prefill": {
			ComponentType: consts.ComponentTypePrefill,
			Replicas:      new(int32(2)),
		},
		"decode": {
			ComponentType: consts.ComponentTypeDecode,
			Replicas:      new(int32(3)),
		},
	})
	dgd.Annotations = map[string]string{
		consts.AnnotationCurrentWorkerHash: oldWorkerHash,
	}
	dgd.Status.RollingUpdate = &nvidiacomv1beta1.RollingUpdateStatus{
		Phase: nvidiacomv1beta1.RollingUpdatePhaseInProgress,
	}

	// New DCDs: prefill has excess ready replicas (5), decode has 0
	// Aggregate: 5 total new ready >= 5 desired, 0 old ready == 0
	// Per-service: prefill ready (5 >= 2), decode NOT ready (0 < 3)
	newPrefillDCD := createTestDCD(t, dgd, &nvidiacomv1alpha1.DynamoComponentDeployment{
		Name:      "test-dgd-prefill-" + newWorkerHash[:8],
		Namespace: "default",
		Labels: map[string]string{
			consts.KubeLabelDynamoGraphDeploymentName: "test-dgd",
			consts.KubeLabelDynamoWorkerHash:          newWorkerHash,
		},
		Spec: nvidiacomv1alpha1.DynamoComponentDeploymentSpec{
			DynamoComponentDeploymentSharedSpec: nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: consts.ComponentTypePrefill,
				ServiceName:   "prefill",
				Replicas:      new(int32(2)),
			},
		},
		Status: nvidiacomv1alpha1.DynamoComponentDeploymentStatus{
			Service: &nvidiacomv1alpha1.ServiceReplicaStatus{
				ReadyReplicas: new(int32(5)), // Excess ready replicas
			},
		},
	})

	newDecodeDCD := createTestDCD(t, dgd, &nvidiacomv1alpha1.DynamoComponentDeployment{
		Name:      "test-dgd-decode-" + newWorkerHash[:8],
		Namespace: "default",
		Labels: map[string]string{
			consts.KubeLabelDynamoGraphDeploymentName: "test-dgd",
			consts.KubeLabelDynamoWorkerHash:          newWorkerHash,
		},
		Spec: nvidiacomv1alpha1.DynamoComponentDeploymentSpec{
			DynamoComponentDeploymentSharedSpec: nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: consts.ComponentTypeDecode,
				ServiceName:   "decode",
				Replicas:      new(int32(3)),
			},
		},
		Status: nvidiacomv1alpha1.DynamoComponentDeploymentStatus{
			Service: &nvidiacomv1alpha1.ServiceReplicaStatus{
				ReadyReplicas: new(int32(0)), // No ready replicas
			},
		},
	})

	// No old DCDs — old workers are fully scaled down
	r := createTestReconcilerWithStatus(dgd, withObjects(newPrefillDCD, newDecodeDCD))
	ctx := context.Background()

	rollingUpdateStatus := r.getOrCreateRollingUpdateStatus(&dgd.Status)
	_, err := r.continueRollingUpdate(ctx, dgd, &dgd.Status, newWorkerHash, r.now(), 0)
	require.NoError(t, err)

	// Only prefill is updated; decode has 0 ready replicas
	assert.Equal(t, []string{"prefill"}, rollingUpdateStatus.UpdatedComponents)
	// Rolling update must NOT complete — decode is not ready
	assert.Equal(t, nvidiacomv1beta1.RollingUpdatePhaseInProgress, rollingUpdateStatus.Phase)
}

func TestStartRollingUpdate_UpdatedComponentsInitializedToNil(t *testing.T) {
	dgd := createTestDGD("test-dgd", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
		"worker": {
			ComponentType: consts.ComponentTypeWorker,
			Replicas:      new(int32(2)),
		},
	})
	dgd.Annotations = map[string]string{
		consts.AnnotationCurrentWorkerHash: testOldWorkerHash,
	}
	// Simulate a previous rolling update that had UpdatedComponents populated
	dgd.Status.RollingUpdate = &nvidiacomv1beta1.RollingUpdateStatus{
		Phase:             nvidiacomv1beta1.RollingUpdatePhaseNone,
		UpdatedComponents: []string{"worker"},
	}

	r := createTestReconcilerWithStatus(dgd)
	ctx := context.Background()

	r.startRollingUpdate(ctx, dgd, dgd.Status.RollingUpdate, testNewWorkerHash, r.now())

	rollingUpdateStatus := r.getOrCreateRollingUpdateStatus(&dgd.Status)
	assert.Nil(t, rollingUpdateStatus.UpdatedComponents)
	assert.Equal(t, nvidiacomv1beta1.RollingUpdatePhasePending, rollingUpdateStatus.Phase)
}

func TestCompleteRollingUpdate_UpdatedComponentsContainsAllWorkers(t *testing.T) {
	oldWorkerHash := testOldWorkerHash
	newWorkerHash := testNewWorkerHash

	dgd := createTestDGD("test-dgd", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
		"frontend": {
			ComponentType: consts.ComponentTypeFrontend,
			Replicas:      new(int32(1)),
		},
		"prefill": {
			ComponentType: consts.ComponentTypePrefill,
			Replicas:      new(int32(2)),
		},
		"decode": {
			ComponentType: consts.ComponentTypeDecode,
			Replicas:      new(int32(3)),
		},
	})
	dgd.Annotations = map[string]string{
		consts.AnnotationCurrentWorkerHash: oldWorkerHash,
	}
	dgd.Status.RollingUpdate = &nvidiacomv1beta1.RollingUpdateStatus{
		Phase: nvidiacomv1beta1.RollingUpdatePhaseInProgress,
	}

	r := createTestReconcilerWithStatus(dgd)
	ctx := context.Background()

	err := r.completeRollingUpdate(ctx, dgd, &dgd.Status, newWorkerHash)
	require.NoError(t, err)

	// Check dgd.Status.RollingUpdate directly because r.Update() inside completeRollingUpdate
	// decodes the API server response back into dgd, and status is re-set after the update.
	assert.Equal(t, []string{"decode", "prefill"}, dgd.Status.RollingUpdate.UpdatedComponents)
	assert.Equal(t, nvidiacomv1beta1.RollingUpdatePhaseCompleted, dgd.Status.RollingUpdate.Phase)
	assert.NotNil(t, dgd.Status.RollingUpdate.EndTime)
}

func TestContinueRollingUpdate_AllServicesUpdated(t *testing.T) {
	oldWorkerHash := testOldWorkerHash
	newWorkerHash := testNewWorkerHash

	dgd := createTestDGD("test-dgd", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
		"prefill": {
			ComponentType: consts.ComponentTypePrefill,
			Replicas:      new(int32(2)),
		},
		"decode": {
			ComponentType: consts.ComponentTypeDecode,
			Replicas:      new(int32(3)),
		},
	})
	dgd.Annotations = map[string]string{
		consts.AnnotationCurrentWorkerHash: oldWorkerHash,
	}
	dgd.Status.RollingUpdate = &nvidiacomv1beta1.RollingUpdateStatus{
		Phase: nvidiacomv1beta1.RollingUpdatePhaseInProgress,
	}

	// All new DCDs fully ready
	newPrefillDCD := createTestDCD(t, dgd, &nvidiacomv1alpha1.DynamoComponentDeployment{
		Name:      "test-dgd-prefill-" + newWorkerHash[:8],
		Namespace: "default",
		Labels: map[string]string{
			consts.KubeLabelDynamoGraphDeploymentName: "test-dgd",
			consts.KubeLabelDynamoWorkerHash:          newWorkerHash,
		},
		Spec: nvidiacomv1alpha1.DynamoComponentDeploymentSpec{
			DynamoComponentDeploymentSharedSpec: nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: consts.ComponentTypePrefill,
				ServiceName:   "prefill",
				Replicas:      new(int32(2)),
			},
		},
		Status: nvidiacomv1alpha1.DynamoComponentDeploymentStatus{
			Service: &nvidiacomv1alpha1.ServiceReplicaStatus{
				ReadyReplicas: new(int32(2)),
			},
		},
	})

	newDecodeDCD := createTestDCD(t, dgd, &nvidiacomv1alpha1.DynamoComponentDeployment{
		Name:      "test-dgd-decode-" + newWorkerHash[:8],
		Namespace: "default",
		Labels: map[string]string{
			consts.KubeLabelDynamoGraphDeploymentName: "test-dgd",
			consts.KubeLabelDynamoWorkerHash:          newWorkerHash,
		},
		Spec: nvidiacomv1alpha1.DynamoComponentDeploymentSpec{
			DynamoComponentDeploymentSharedSpec: nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: consts.ComponentTypeDecode,
				ServiceName:   "decode",
				Replicas:      new(int32(3)),
			},
		},
		Status: nvidiacomv1alpha1.DynamoComponentDeploymentStatus{
			Service: &nvidiacomv1alpha1.ServiceReplicaStatus{
				ReadyReplicas: new(int32(3)),
			},
		},
	})

	// No old DCDs (all scaled down and removed)

	r := createTestReconcilerWithStatus(dgd, withObjects(newPrefillDCD, newDecodeDCD))
	ctx := context.Background()

	_, err := r.continueRollingUpdate(ctx, dgd, &dgd.Status, newWorkerHash, r.now(), 0)
	require.NoError(t, err)

	// Rolling update should complete, and all services should be listed.
	// Check dgd.Status.RollingUpdate directly because r.Update() inside completeRollingUpdate
	// decodes the API server response back into dgd, and status is re-set after the update.
	assert.Equal(t, nvidiacomv1beta1.RollingUpdatePhaseCompleted, dgd.Status.RollingUpdate.Phase)
	assert.Equal(t, []string{"decode", "prefill"}, dgd.Status.RollingUpdate.UpdatedComponents)
}

func TestContinueRollingUpdate_AllWorkersRemoved(t *testing.T) {
	t.Log("DGD has all worker components removed; only a frontend remains")
	dgd := createTestDGD("test-dgd", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
		"frontend": {ComponentType: consts.ComponentTypeFrontend},
	})
	oldWorkerHash := testOldWorkerHash
	newWorkerHash := betaDGDWorkersSpecHash(t, dgd)
	dgd.Annotations = map[string]string{consts.AnnotationCurrentWorkerHashV2: oldWorkerHash}
	dgd.Status.RollingUpdate = &nvidiacomv1beta1.RollingUpdateStatus{
		Phase: nvidiacomv1beta1.RollingUpdatePhaseInProgress,
	}

	t.Log("Seed an old worker DCD that has been drained to zero replicas and all pods terminated")
	oldWorkerDCD := createTestDCD(t, dgd, &nvidiacomv1alpha1.DynamoComponentDeployment{
		Name:      "test-dgd-worker-" + oldWorkerHash[:8],
		Namespace: "default",
		Labels: map[string]string{
			consts.KubeLabelDynamoGraphDeploymentName: "test-dgd",
			consts.KubeLabelDynamoWorkerHash:          oldWorkerHash,
		},
		Spec: nvidiacomv1alpha1.DynamoComponentDeploymentSpec{
			DynamoComponentDeploymentSharedSpec: nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: consts.ComponentTypeWorker,
				ServiceName:   "worker",
				Replicas:      new(int32(0)),
			},
		},
		Status: nvidiacomv1alpha1.DynamoComponentDeploymentStatus{
			Service: &nvidiacomv1alpha1.ServiceReplicaStatus{
				ReadyReplicas: new(int32(0)),
			},
		},
	})

	r := createTestReconcilerWithStatus(dgd, withObjects(oldWorkerDCD))
	ctx := context.Background()

	t.Log("continueRollingUpdate: old DCD is drained so completeRollingUpdate deletes it and waits for cache")
	_, err := r.continueRollingUpdate(ctx, dgd, &dgd.Status, newWorkerHash, r.now(), 0)
	require.NoError(t, err)

	t.Log("Old DCD must be deleted from the fake client")
	dcdList := &nvidiacomv1beta1.DynamoComponentDeploymentList{}
	require.NoError(t, r.List(ctx, dcdList, client.InNamespace("default")))
	assert.Empty(t, dcdList.Items, "old worker DCD must be deleted after drain")

	t.Log("Phase must advance to Completed once the old DCD disappears from cache; run a second reconcile")
	_, err = r.continueRollingUpdate(ctx, dgd, &dgd.Status, newWorkerHash, r.now(), 0)
	require.NoError(t, err)
	assert.Equal(t, nvidiacomv1beta1.RollingUpdatePhaseCompleted, dgd.Status.RollingUpdate.Phase)
}

func TestReconcileRollingUpdate_RecreateAtZeroWaitsForOldPodTermination(t *testing.T) {
	const oldWorkerHash = "oldhash0"

	tests := []struct {
		name         string
		initialPhase nvidiacomv1beta1.RollingUpdatePhase
	}{
		{
			name:         "in-progress rollout",
			initialPhase: nvidiacomv1beta1.RollingUpdatePhaseInProgress,
		},
		{
			name:         "stale-annotation recovery",
			initialPhase: nvidiacomv1beta1.RollingUpdatePhaseCompleted,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			dgd := createTestDGD("test-dgd", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				"worker": {
					ComponentType: consts.ComponentTypeWorker,
					Replicas:      new(int32(0)),
					Envs:          []corev1.EnvVar{{Name: "REVISION", Value: "v2"}},
					Annotations: map[string]string{
						KubeAnnotationDeploymentStrategy: string(common.DeploymentStrategyRecreate),
					},
				},
			})
			dgd.Annotations = map[string]string{consts.AnnotationCurrentWorkerHashV2: oldWorkerHash}
			dgd.Status.RollingUpdate = &nvidiacomv1beta1.RollingUpdateStatus{
				Phase: tt.initialPhase,
			}
			newWorkerHash := betaDGDWorkersSpecHash(t, dgd)
			require.NotEqual(t, oldWorkerHash, newWorkerHash)

			makeZeroReplicaDCD := func(name, workerHash string) *nvidiacomv1beta1.DynamoComponentDeployment {
				dcd := &nvidiacomv1beta1.DynamoComponentDeployment{
					Name:       name,
					Namespace:  dgd.Namespace,
					Generation: 1,
					Labels: map[string]string{
						consts.KubeLabelDynamoGraphDeploymentName: dgd.Name,
						consts.KubeLabelDynamoWorkerHash:          workerHash,
					},
					Spec: nvidiacomv1beta1.DynamoComponentDeploymentSpec{
						DynamoComponentDeploymentSharedSpec: nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{
							ComponentName: "worker",
							ComponentType: consts.ComponentTypeWorker,
							Replicas:      new(int32(0)),
						},
					},
					Status: nvidiacomv1beta1.DynamoComponentDeploymentStatus{
						ObservedGeneration: 1,
						Component: &nvidiacomv1beta1.ComponentReplicaStatus{
							Replicas:      0,
							ReadyReplicas: new(int32(0)),
						},
					},
				}
				if err := ctrl.SetControllerReference(dgd, dcd, testScheme); err != nil {
					t.Fatalf("set controller reference: %v", err)
				}
				return dcd
			}
			oldDCD := makeZeroReplicaDCD(
				dynamo.GetDCDResourceName(dgd, "worker", oldWorkerHash),
				oldWorkerHash,
			)
			newDCD := makeZeroReplicaDCD(
				dynamo.GetDCDResourceName(dgd, "worker", newWorkerHash),
				newWorkerHash,
			)
			oldPod := &corev1.Pod{
				Name:              "terminating-old-worker",
				Namespace:         dgd.Namespace,
				DeletionTimestamp: new(metav1.Now()),
				Finalizers:        []string{"test.example/finalizer"},
				Labels: map[string]string{
					consts.KubeLabelDynamoGraphDeploymentName: dgd.Name,
					consts.KubeLabelDynamoComponent:           "worker",
					consts.KubeLabelDynamoComponentType:       consts.ComponentTypeWorker,
					consts.KubeLabelDynamoWorkerHash:          oldWorkerHash,
					consts.KubeLabelDynamoSelector:            oldDCD.Name,
				},
				Status: corev1.PodStatus{Phase: corev1.PodRunning},
			}

			r := createTestReconcilerWithStatus(dgd, withObjects(oldDCD, newDCD, oldPod))
			ctx := context.Background()

			// Zero ready replicas satisfy the status-only completion check, but the
			// running old Pod must keep both the rollout and its hash in place.
			_, rolloutErr := r.reconcileRollingUpdate(ctx, dgd, &dgd.Status)
			require.NoError(t, rolloutErr)
			assert.Equal(t, nvidiacomv1beta1.RollingUpdatePhaseInProgress, dgd.Status.RollingUpdate.Phase)
			assert.Equal(t, oldWorkerHash, dgd.Annotations[consts.AnnotationCurrentWorkerHashV2])
			require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(oldDCD), &nvidiacomv1beta1.DynamoComponentDeployment{}))

			// Once the old Pod reaches a terminal phase, the state machine deletes
			// the drained DCD but still waits for a later cache observation before
			// it projects completion.
			cachedPod := &corev1.Pod{}
			require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(oldPod), cachedPod))
			cachedPod.Status.Phase = corev1.PodSucceeded
			require.NoError(t, r.Status().Update(ctx, cachedPod))

			_, rolloutErr = r.reconcileRollingUpdate(ctx, dgd, &dgd.Status)
			require.NoError(t, rolloutErr)
			assert.Equal(t, nvidiacomv1beta1.RollingUpdatePhaseInProgress, dgd.Status.RollingUpdate.Phase)
			assert.Equal(t, oldWorkerHash, dgd.Annotations[consts.AnnotationCurrentWorkerHashV2])
			err := r.Get(ctx, client.ObjectKeyFromObject(oldDCD), &nvidiacomv1beta1.DynamoComponentDeployment{})
			assert.True(t, apierrors.IsNotFound(err))

			_, rolloutErr = r.reconcileRollingUpdate(ctx, dgd, &dgd.Status)
			require.NoError(t, rolloutErr)
			assert.Equal(t, nvidiacomv1beta1.RollingUpdatePhaseCompleted, dgd.Status.RollingUpdate.Phase)
			assert.True(t, r.currentWorkerHashes(dgd).contains(newWorkerHash))

			// Replicas are excluded from the worker hash. A later scale-up
			// therefore stays on the completed generation.
			dgd.Spec.Components[0].Replicas = new(int32(1))
			trigger, err := r.shouldTriggerRollingUpdate(dgd)
			require.NoError(t, err)
			assert.False(t, trigger)
			_, rolloutErr = r.reconcileRollingUpdate(ctx, dgd, &dgd.Status)
			require.NoError(t, rolloutErr)
			assert.Equal(t, nvidiacomv1beta1.RollingUpdatePhaseCompleted, dgd.Status.RollingUpdate.Phase)
			assert.True(t, r.currentWorkerHashes(dgd).contains(newWorkerHash))
		})
	}
}

func TestGetWorkerInfoForWorkerHash(t *testing.T) {
	workerHash := "hash1234"

	dgd := createTestDGD("test-dgd", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
		"prefill": {ComponentType: consts.ComponentTypePrefill},
		"decode":  {ComponentType: consts.ComponentTypeDecode},
	})

	// Create DCDs for prefill and decode with different ready counts
	prefillDCD := createTestDCD(t, dgd, &nvidiacomv1alpha1.DynamoComponentDeployment{
		Name:      "test-dgd-prefill-hash1234",
		Namespace: "default",
		Labels: map[string]string{
			consts.KubeLabelDynamoGraphDeploymentName: "test-dgd",
			consts.KubeLabelDynamoWorkerHash:          workerHash,
		},
		Spec: nvidiacomv1alpha1.DynamoComponentDeploymentSpec{
			DynamoComponentDeploymentSharedSpec: nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: consts.ComponentTypePrefill,
				ServiceName:   "prefill",
				Replicas:      new(int32(2)),
			},
		},
		Status: nvidiacomv1alpha1.DynamoComponentDeploymentStatus{
			Service: &nvidiacomv1alpha1.ServiceReplicaStatus{
				ReadyReplicas: new(int32(2)),
			},
		},
	})

	decodeDCD := createTestDCD(t, dgd, &nvidiacomv1alpha1.DynamoComponentDeployment{
		Name:      "test-dgd-decode-hash1234",
		Namespace: "default",
		Labels: map[string]string{
			consts.KubeLabelDynamoGraphDeploymentName: "test-dgd",
			consts.KubeLabelDynamoWorkerHash:          workerHash,
		},
		Spec: nvidiacomv1alpha1.DynamoComponentDeploymentSpec{
			DynamoComponentDeploymentSharedSpec: nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: consts.ComponentTypeDecode,
				ServiceName:   "decode",
				Replicas:      new(int32(3)),
			},
		},
		Status: nvidiacomv1alpha1.DynamoComponentDeploymentStatus{
			Service: &nvidiacomv1alpha1.ServiceReplicaStatus{
				ReadyReplicas: new(int32(1)),
			},
		},
	})

	r := createTestReconcilerWithStatus(dgd, withObjects(prefillDCD, decodeDCD))
	ctx := context.Background()

	status, err := r.getWorkerInfoForWorkerHash(ctx, dgd, workerHash)
	require.NoError(t, err)

	assert.Len(t, status.components, 2)
	assert.Equal(t, int32(2), status.components[consts.ComponentTypePrefill].readyReplicas)
	assert.Equal(t, int32(1), status.components[consts.ComponentTypeDecode].readyReplicas)
	assert.Equal(t, int32(3), status.totalReadyWorkers) // 2 + 1
}

func TestMergeWorkerComponentStatuses(t *testing.T) {
	tests := []struct {
		name              string
		componentStatuses map[string]nvidiacomv1beta1.ComponentReplicaStatus
		oldWorkerStatuses map[string]nvidiacomv1beta1.ComponentReplicaStatus
		expected          map[string]nvidiacomv1beta1.ComponentReplicaStatus
	}{
		{
			name: "merges old and new for a single worker service",
			componentStatuses: map[string]nvidiacomv1beta1.ComponentReplicaStatus{
				"prefill": {
					ComponentKind:        "Deployment",
					ComponentNames:       []string{"dgd-prefill-newhash1"},
					Replicas:             2,
					UpdatedReplicas:      2,
					ReadyReplicas:        new(int32(2)),
					AvailableReplicas:    new(int32(2)),
					RuntimeNamespace:     "dynamo-newhash1",
					ServedModelName:      "new-model",
					RuntimeComponentName: "new-prefill",
					GPUPowerLimitWatts:   new(int64(350)),
					GPUsPerEngine:        new(int64(8)),
					GPUsPerReplica:       new(int64(9)),
				},
			},
			oldWorkerStatuses: map[string]nvidiacomv1beta1.ComponentReplicaStatus{
				"prefill": {
					ComponentKind:        "Deployment",
					ComponentNames:       []string{"dgd-prefill-oldhash1"},
					Replicas:             1,
					UpdatedReplicas:      0,
					ReadyReplicas:        new(int32(1)),
					AvailableReplicas:    new(int32(1)),
					RuntimeNamespace:     "dynamo-oldhash1",
					ServedModelName:      "old-model",
					RuntimeComponentName: "old-prefill",
					GPUPowerLimitWatts:   new(int64(300)),
					GPUsPerEngine:        new(int64(4)),
					GPUsPerReplica:       new(int64(5)),
				},
			},
			expected: map[string]nvidiacomv1beta1.ComponentReplicaStatus{
				"prefill": {
					ComponentKind:        "Deployment",
					ComponentNames:       []string{"dgd-prefill-newhash1", "dgd-prefill-oldhash1"},
					Replicas:             3,
					UpdatedReplicas:      2, // Only new are "updated"
					ReadyReplicas:        new(int32(3)),
					AvailableReplicas:    new(int32(3)),
					RuntimeNamespace:     "dynamo-oldhash1",
					ServedModelName:      "old-model",
					RuntimeComponentName: "old-prefill",
					GPUPowerLimitWatts:   new(int64(300)),
					GPUsPerEngine:        new(int64(4)),
					GPUsPerReplica:       new(int64(5)),
				},
			},
		},
		{
			name: "preserves absent fields from the old active projection",
			componentStatuses: map[string]nvidiacomv1beta1.ComponentReplicaStatus{
				"decode": {
					ComponentNames:       []string{"dgd-decode-newhash1"},
					RuntimeNamespace:     "dynamo-newhash1",
					ServedModelName:      "new-model",
					RuntimeComponentName: "new-decode",
					GPUPowerLimitWatts:   new(int64(350)),
					GPUsPerEngine:        new(int64(8)),
					GPUsPerReplica:       new(int64(8)),
				},
			},
			oldWorkerStatuses: map[string]nvidiacomv1beta1.ComponentReplicaStatus{
				"decode": {ComponentNames: []string{"dgd-decode-oldhash1"}},
			},
			expected: map[string]nvidiacomv1beta1.ComponentReplicaStatus{
				"decode": {
					ComponentNames: []string{"dgd-decode-newhash1", "dgd-decode-oldhash1"},
				},
			},
		},
		{
			name: "no old statuses - no-op",
			componentStatuses: map[string]nvidiacomv1beta1.ComponentReplicaStatus{
				"prefill": {
					ComponentKind:  "Deployment",
					ComponentNames: []string{"dgd-prefill-newhash1"},
					Replicas:       2,
					ReadyReplicas:  new(int32(2)),
				},
			},
			oldWorkerStatuses: map[string]nvidiacomv1beta1.ComponentReplicaStatus{},
			expected: map[string]nvidiacomv1beta1.ComponentReplicaStatus{
				"prefill": {
					ComponentKind:  "Deployment",
					ComponentNames: []string{"dgd-prefill-newhash1"},
					Replicas:       2,
					ReadyReplicas:  new(int32(2)),
				},
			},
		},
		{
			name:              "old exists but new doesn't yet",
			componentStatuses: map[string]nvidiacomv1beta1.ComponentReplicaStatus{},
			oldWorkerStatuses: map[string]nvidiacomv1beta1.ComponentReplicaStatus{
				"prefill": {
					ComponentKind:     "Deployment",
					ComponentNames:    []string{"dgd-prefill-oldhash1"},
					Replicas:          2,
					UpdatedReplicas:   2,
					ReadyReplicas:     new(int32(2)),
					AvailableReplicas: new(int32(2)),
					RuntimeNamespace:  "dynamo-oldhash1",
				},
			},
			expected: map[string]nvidiacomv1beta1.ComponentReplicaStatus{
				"prefill": {
					ComponentKind:     "Deployment",
					ComponentNames:    []string{"dgd-prefill-oldhash1"},
					Replicas:          2,
					UpdatedReplicas:   0,
					ReadyReplicas:     new(int32(2)),
					AvailableReplicas: new(int32(2)),
					RuntimeNamespace:  "dynamo-oldhash1",
				},
			},
		},
		{
			name: "handles nil ReadyReplicas and AvailableReplicas on old",
			componentStatuses: map[string]nvidiacomv1beta1.ComponentReplicaStatus{
				"prefill": {
					ComponentKind:     "Deployment",
					ComponentNames:    []string{"dgd-prefill-newhash1"},
					Replicas:          2,
					ReadyReplicas:     new(int32(2)),
					AvailableReplicas: new(int32(1)),
				},
			},
			oldWorkerStatuses: map[string]nvidiacomv1beta1.ComponentReplicaStatus{
				"prefill": {
					ComponentKind:     "Deployment",
					ComponentNames:    []string{"dgd-prefill-oldhash1"},
					Replicas:          1,
					ReadyReplicas:     nil,
					AvailableReplicas: nil,
				},
			},
			expected: map[string]nvidiacomv1beta1.ComponentReplicaStatus{
				"prefill": {
					ComponentKind:     "Deployment",
					ComponentNames:    []string{"dgd-prefill-newhash1", "dgd-prefill-oldhash1"},
					Replicas:          3,
					ReadyReplicas:     new(int32(2)),
					AvailableReplicas: new(int32(1)),
				},
			},
		},
		{
			name: "frontend status untouched by merge",
			componentStatuses: map[string]nvidiacomv1beta1.ComponentReplicaStatus{
				"frontend": {
					ComponentKind:  "Deployment",
					ComponentNames: []string{"dgd-frontend"},
					Replicas:       1,
					ReadyReplicas:  new(int32(1)),
				},
				"prefill": {
					ComponentKind:  "Deployment",
					ComponentNames: []string{"dgd-prefill-newhash1"},
					Replicas:       2,
					ReadyReplicas:  new(int32(2)),
				},
			},
			oldWorkerStatuses: map[string]nvidiacomv1beta1.ComponentReplicaStatus{
				"prefill": {
					ComponentKind:  "Deployment",
					ComponentNames: []string{"dgd-prefill-oldhash1"},
					Replicas:       1,
					ReadyReplicas:  new(int32(1)),
				},
			},
			expected: map[string]nvidiacomv1beta1.ComponentReplicaStatus{
				"frontend": {
					ComponentKind:  "Deployment",
					ComponentNames: []string{"dgd-frontend"},
					Replicas:       1,
					ReadyReplicas:  new(int32(1)),
				},
				"prefill": {
					ComponentKind:  "Deployment",
					ComponentNames: []string{"dgd-prefill-newhash1", "dgd-prefill-oldhash1"},
					Replicas:       3,
					ReadyReplicas:  new(int32(3)),
				},
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			mergeWorkerComponentStatuses(tt.componentStatuses, tt.oldWorkerStatuses)
			assert.Equal(t, tt.expected, tt.componentStatuses)
		})
	}
}

func TestAggregateOldWorkerServiceStatuses(t *testing.T) {
	t.Run("old DCD exists with status", func(t *testing.T) {
		dgd := createTestDGD("test-dgd", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
			"prefill": {
				ComponentType: consts.ComponentTypePrefill,
				Replicas:      new(int32(2)),
			},
		})

		oldDCD := createTestDCD(t, dgd, &nvidiacomv1alpha1.DynamoComponentDeployment{
			Name:      "test-dgd-prefill-oldhash1",
			Namespace: "default",
			Labels: map[string]string{
				consts.KubeLabelDynamoGraphDeploymentName: "test-dgd",
				consts.KubeLabelDynamoNamespace:           "base",
				consts.KubeLabelDynamoWorkerHash:          testOldWorkerHash,
			},
			Spec: nvidiacomv1alpha1.DynamoComponentDeploymentSpec{
				DynamoComponentDeploymentSharedSpec: nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
					ComponentType: consts.ComponentTypePrefill,
					ServiceName:   "prefill",
					Replicas:      new(int32(1)),
				},
			},
			Status: nvidiacomv1alpha1.DynamoComponentDeploymentStatus{
				Service: &nvidiacomv1alpha1.ServiceReplicaStatus{
					ComponentKind:    "Deployment",
					ComponentNames:   []string{"test-dgd-prefill-oldhash1"},
					RuntimeNamespace: "base-oldhash1",
					Replicas:         1,
					UpdatedReplicas:  0,
					ReadyReplicas:    new(int32(1)),
				},
			},
		})

		r := createTestReconcilerWithStatus(dgd, withObjects(oldDCD))
		ctx := context.Background()

		rollingUpdateCtx := dynamo.RollingUpdateContext{
			NewWorkerHash:                      testNewWorkerHash,
			OldWorkerReplicaTargetsByComponent: map[string]int32{"prefill": 1},
			NewWorkerReplicaTargetsByComponent: map[string]int32{"prefill": 2},
		}

		statuses, err := r.aggregateOldWorkerComponentStatuses(ctx, dgd, rollingUpdateCtx)
		require.NoError(t, err)

		assert.Len(t, statuses, 1)
		assert.Equal(t, []string{"test-dgd-prefill-oldhash1"}, statuses["prefill"].ComponentNames)
		assert.Equal(t, int32(1), statuses["prefill"].Replicas)
		assert.Equal(t, new(int32(1)), statuses["prefill"].ReadyReplicas)
		assert.Equal(t, "base-oldhash1", statuses["prefill"].RuntimeNamespace)
	})

	t.Run("multiple old generations selects newest nonzero target runtime namespace", func(t *testing.T) {
		dgd := createTestDGD("test-dgd", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
			"worker": {
				ComponentType: consts.ComponentTypeWorker,
				Replicas:      new(int32(3)),
			},
		})

		now := metav1.Now()
		earlier := metav1.NewTime(now.Add(-1 * 60 * 1e9))

		oldestDCD := createTestDCD(t, dgd, &nvidiacomv1alpha1.DynamoComponentDeployment{
			Name:              "test-dgd-worker-hashaaaa",
			Namespace:         "default",
			CreationTimestamp: earlier,
			Labels: map[string]string{
				consts.KubeLabelDynamoGraphDeploymentName: "test-dgd",
				consts.KubeLabelDynamoWorkerHash:          "hashaaaa",
			},
			Spec: nvidiacomv1alpha1.DynamoComponentDeploymentSpec{
				DynamoComponentDeploymentSharedSpec: nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
					ComponentType: consts.ComponentTypeWorker,
					ServiceName:   "worker",
					Replicas:      new(int32(0)),
				},
			},
			Status: nvidiacomv1alpha1.DynamoComponentDeploymentStatus{
				Service: &nvidiacomv1alpha1.ServiceReplicaStatus{
					ComponentKind:    "Deployment",
					ComponentNames:   []string{"test-dgd-worker-hashaaaa"},
					RuntimeNamespace: "base-hashaaaa",
					Replicas:         0,
					ReadyReplicas:    new(int32(0)),
				},
			},
		})

		newerOldDCD := createTestDCD(t, dgd, &nvidiacomv1alpha1.DynamoComponentDeployment{
			Name:              "test-dgd-worker-hashbbbb",
			Namespace:         "default",
			CreationTimestamp: now,
			Labels: map[string]string{
				consts.KubeLabelDynamoGraphDeploymentName: "test-dgd",
				consts.KubeLabelDynamoNamespace:           "base",
				consts.KubeLabelDynamoWorkerHash:          "hashbbbb",
			},
			Spec: nvidiacomv1alpha1.DynamoComponentDeploymentSpec{
				DynamoComponentDeploymentSharedSpec: nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
					ComponentType: consts.ComponentTypeWorker,
					ServiceName:   "worker",
					Replicas:      new(int32(2)),
				},
			},
			Status: nvidiacomv1alpha1.DynamoComponentDeploymentStatus{
				Service: &nvidiacomv1alpha1.ServiceReplicaStatus{
					ComponentKind:  "Deployment",
					ComponentNames: []string{"test-dgd-worker-hashbbbb"},
					Replicas:       2,
					ReadyReplicas:  new(int32(2)),
				},
			},
		})

		r := createTestReconcilerWithStatus(dgd, withObjects(oldestDCD, newerOldDCD))
		ctx := context.Background()

		rollingUpdateCtx := dynamo.RollingUpdateContext{
			NewWorkerHash:                      "hashcccc",
			OldWorkerReplicaTargetsByComponent: map[string]int32{"worker": 2},
			OldWorkerReplicaTargetsByDCD: map[string]int32{
				"test-dgd-worker-hashaaaa": 0,
				"test-dgd-worker-hashbbbb": 2,
			},
		}

		statuses, err := r.aggregateOldWorkerComponentStatuses(ctx, dgd, rollingUpdateCtx)
		require.NoError(t, err)

		assert.Equal(t, int32(2), statuses["worker"].Replicas)
		assert.Equal(t, new(int32(2)), statuses["worker"].ReadyReplicas)
		assert.Equal(t, "base-hashbbbb", statuses["worker"].RuntimeNamespace)

		rollingUpdateCtx.OldWorkerReplicaTargetsByDCD = map[string]int32{
			"test-dgd-worker-hashaaaa": 0,
			"test-dgd-worker-hashbbbb": 0,
		}
		statuses, err = r.aggregateOldWorkerComponentStatuses(ctx, dgd, rollingUpdateCtx)
		require.NoError(t, err)
		assert.Equal(t, "base-hashbbbb", statuses["worker"].RuntimeNamespace)
	})

	t.Run("old DCD not found - skips gracefully", func(t *testing.T) {
		dgd := createTestDGD("test-dgd", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
			"prefill": {
				ComponentType: consts.ComponentTypePrefill,
				Replicas:      new(int32(2)),
			},
		})

		r := createTestReconcilerWithStatus(dgd)
		ctx := context.Background()

		rollingUpdateCtx := dynamo.RollingUpdateContext{
			NewWorkerHash:                      testNewWorkerHash,
			OldWorkerReplicaTargetsByComponent: map[string]int32{"prefill": 1},
			NewWorkerReplicaTargetsByComponent: map[string]int32{"prefill": 2},
		}

		statuses, err := r.aggregateOldWorkerComponentStatuses(ctx, dgd, rollingUpdateCtx)
		require.NoError(t, err)

		assert.Empty(t, statuses)
	})
}

func TestComponentWorkloadsReconciler_GetExistingRestartAnnotationsDCD(t *testing.T) {
	t.Run("worker DCD with hash suffix - finds annotation", func(t *testing.T) {
		dgd := createTestDGD("test-dgd", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
			"frontend": {
				ComponentType: consts.ComponentTypeFrontend,
			},
			"worker": {
				ComponentType: consts.ComponentTypeWorker,
			},
		})
		computedHash := betaDGDWorkersSpecHash(t, dgd)
		dgd.Annotations = map[string]string{
			consts.AnnotationCurrentWorkerHashV2: "oldhash",
		}

		frontendDCD := createTestDCD(t, dgd, &nvidiacomv1alpha1.DynamoComponentDeployment{
			Name:      "test-dgd-frontend",
			Namespace: "default",
			Spec: nvidiacomv1alpha1.DynamoComponentDeploymentSpec{
				DynamoComponentDeploymentSharedSpec: nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
					Annotations: map[string]string{
						consts.RestartAnnotation: "2025-01-01T00:00:00Z",
					},
				},
			},
		})

		workerDCD := createTestDCD(t, dgd, &nvidiacomv1alpha1.DynamoComponentDeployment{
			Name:      "test-dgd-worker-" + computedHash,
			Namespace: "default",
			Spec: nvidiacomv1alpha1.DynamoComponentDeploymentSpec{
				DynamoComponentDeploymentSharedSpec: nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
					Annotations: map[string]string{
						consts.RestartAnnotation: "2025-01-01T00:00:00Z",
					},
				},
			},
		})

		r := createTestReconcilerWithStatus(dgd, withObjects(frontendDCD, workerDCD))
		ctx := context.Background()

		annotations, err := newTestComponentWorkloadsReconciler(r).getExistingRestartAnnotationsDCD(ctx, dgd)
		require.NoError(t, err)

		assert.Equal(t, "2025-01-01T00:00:00Z", annotations["frontend"])
		assert.Equal(t, "2025-01-01T00:00:00Z", annotations["worker"])
	})

	t.Run("worker DCD with v2 hash suffix - finds annotation", func(t *testing.T) {
		dgd := createTestDGD("test-dgd", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
			"worker": {
				ComponentType: consts.ComponentTypeWorker,
			},
		})
		const legacyHash = "1a2b3c4d" // opaque stored v1 generation hash
		v2Hash := betaDGDWorkersSpecHash(t, dgd)
		dgd.Annotations = map[string]string{
			consts.AnnotationCurrentWorkerHash:   legacyHash,
			consts.AnnotationCurrentWorkerHashV2: v2Hash,
		}

		workerDCD := createTestDCD(t, dgd, &nvidiacomv1alpha1.DynamoComponentDeployment{
			Name:      "test-dgd-worker-" + v2Hash,
			Namespace: "default",
			Spec: nvidiacomv1alpha1.DynamoComponentDeploymentSpec{
				DynamoComponentDeploymentSharedSpec: nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
					Annotations: map[string]string{
						consts.RestartAnnotation: "2025-01-01T00:00:00Z",
					},
				},
			},
		})

		r := createTestReconcilerWithStatus(dgd, withObjects(workerDCD))
		ctx := context.Background()

		annotations, err := newTestComponentWorkloadsReconciler(r).getExistingRestartAnnotationsDCD(ctx, dgd)
		require.NoError(t, err)

		assert.Equal(t, "2025-01-01T00:00:00Z", annotations["worker"])
	})

	t.Run("worker DCD not found during rolling update - gracefully skips", func(t *testing.T) {
		dgd := createTestDGD("test-dgd", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
			"frontend": {
				ComponentType: consts.ComponentTypeFrontend,
			},
			"worker": {
				ComponentType: consts.ComponentTypeWorker,
			},
		})
		dgd.Annotations = map[string]string{
			consts.AnnotationCurrentWorkerHash: testOldWorkerHash,
		}

		frontendDCD := createTestDCD(t, dgd, &nvidiacomv1alpha1.DynamoComponentDeployment{
			Name:      "test-dgd-frontend",
			Namespace: "default",
			Spec: nvidiacomv1alpha1.DynamoComponentDeploymentSpec{
				DynamoComponentDeploymentSharedSpec: nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
					Annotations: map[string]string{
						consts.RestartAnnotation: "2025-01-01T00:00:00Z",
					},
				},
			},
		})

		r := createTestReconcilerWithStatus(dgd, withObjects(frontendDCD))
		ctx := context.Background()

		annotations, err := newTestComponentWorkloadsReconciler(r).getExistingRestartAnnotationsDCD(ctx, dgd)
		require.NoError(t, err)

		assert.Equal(t, "2025-01-01T00:00:00Z", annotations["frontend"])
		_, hasWorker := annotations["worker"]
		assert.False(t, hasWorker, "worker annotation should not be present when DCD doesn't exist")
	})

	t.Run("non-worker without hash suffix - found normally", func(t *testing.T) {
		dgd := createTestDGD("test-dgd", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
			"frontend": {
				ComponentType: consts.ComponentTypeFrontend,
			},
		})
		dgd.Annotations = map[string]string{
			consts.AnnotationCurrentWorkerHash: testOldWorkerHash,
		}

		frontendDCD := createTestDCD(t, dgd, &nvidiacomv1alpha1.DynamoComponentDeployment{
			Name:      "test-dgd-frontend",
			Namespace: "default",
			Spec: nvidiacomv1alpha1.DynamoComponentDeploymentSpec{
				DynamoComponentDeploymentSharedSpec: nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
					Annotations: map[string]string{
						consts.RestartAnnotation: "2025-01-01T00:00:00Z",
					},
				},
			},
		})

		r := createTestReconcilerWithStatus(dgd, withObjects(frontendDCD))
		ctx := context.Background()

		annotations, err := newTestComponentWorkloadsReconciler(r).getExistingRestartAnnotationsDCD(ctx, dgd)
		require.NoError(t, err)

		assert.Equal(t, "2025-01-01T00:00:00Z", annotations["frontend"])
	})
}

// TestComponentRestartProgressResolver_CheckComponentFullyUpdated checks
// ready restarted DCDs under stored worker hashes and stable component names.
func TestComponentRestartProgressResolver_CheckComponentFullyUpdated(t *testing.T) {
	t.Run("worker with hash suffix - finds DCD", func(t *testing.T) {
		dgd := createTestDGD("test-dgd", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
			"worker": {
				ComponentType: consts.ComponentTypeWorker,
			},
		})
		dgd.Spec.Restart = &nvidiacomv1beta1.Restart{ID: "restart-1"}
		const workerHash = "1a2b3c4d" // opaque stored v1 generation hash
		dgd.Annotations = map[string]string{
			consts.AnnotationCurrentWorkerHash: workerHash,
		}

		workerDCD := createTestDCD(t, dgd, &nvidiacomv1alpha1.DynamoComponentDeployment{
			Name:       "test-dgd-worker-" + workerHash,
			Namespace:  "default",
			Generation: 1,
			Spec: nvidiacomv1alpha1.DynamoComponentDeploymentSpec{
				DynamoComponentDeploymentSharedSpec: nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
					Annotations: map[string]string{consts.RestartAnnotation: "restart-1"},
				},
			},
			Status: nvidiacomv1alpha1.DynamoComponentDeploymentStatus{
				ObservedGeneration: 1,
				Conditions: []metav1.Condition{
					{
						Type:   nvidiacomv1alpha1.DynamoGraphDeploymentConditionTypeAvailable,
						Status: metav1.ConditionTrue,
					},
				},
			},
		})

		r := createTestReconcilerWithStatus(dgd, withObjects(workerDCD))
		ctx := context.Background()

		isReady, reason := newComponentRestartProgressResolver(r.Client).checkComponentFullyUpdated(ctx, dgd, "worker")
		assert.True(t, isReady, "worker DCD should be ready")
		assert.Empty(t, reason)
	})

	t.Run("worker with v2 hash suffix - finds DCD", func(t *testing.T) {
		dgd := createTestDGD("test-dgd", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
			"worker": {
				ComponentType: consts.ComponentTypeWorker,
			},
		})
		dgd.Spec.Restart = &nvidiacomv1beta1.Restart{ID: "restart-1"}
		const legacyHash = "1a2b3c4d" // opaque stored v1 generation hash
		v2Hash := betaDGDWorkersSpecHash(t, dgd)
		dgd.Annotations = map[string]string{
			consts.AnnotationCurrentWorkerHash:   legacyHash,
			consts.AnnotationCurrentWorkerHashV2: v2Hash,
		}

		workerDCD := createTestDCD(t, dgd, &nvidiacomv1alpha1.DynamoComponentDeployment{
			Name:       "test-dgd-worker-" + v2Hash,
			Namespace:  "default",
			Generation: 1,
			Spec: nvidiacomv1alpha1.DynamoComponentDeploymentSpec{
				DynamoComponentDeploymentSharedSpec: nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
					Annotations: map[string]string{consts.RestartAnnotation: "restart-1"},
				},
			},
			Status: nvidiacomv1alpha1.DynamoComponentDeploymentStatus{
				ObservedGeneration: 1,
				Conditions: []metav1.Condition{
					{
						Type:   nvidiacomv1alpha1.DynamoGraphDeploymentConditionTypeAvailable,
						Status: metav1.ConditionTrue,
					},
				},
			},
		})

		r := createTestReconcilerWithStatus(dgd, withObjects(workerDCD))
		ctx := context.Background()

		isReady, reason := newComponentRestartProgressResolver(r.Client).checkComponentFullyUpdated(ctx, dgd, "worker")
		assert.True(t, isReady, "worker DCD should be ready")
		assert.Empty(t, reason)
	})

	t.Run("non-worker without hash suffix - finds DCD", func(t *testing.T) {
		dgd := createTestDGD("test-dgd", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
			"frontend": {
				ComponentType: consts.ComponentTypeFrontend,
			},
		})
		dgd.Spec.Restart = &nvidiacomv1beta1.Restart{ID: "restart-1"}

		frontendDCD := createTestDCD(t, dgd, &nvidiacomv1alpha1.DynamoComponentDeployment{
			Name:       "test-dgd-frontend",
			Namespace:  "default",
			Generation: 1,
			Spec: nvidiacomv1alpha1.DynamoComponentDeploymentSpec{
				DynamoComponentDeploymentSharedSpec: nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
					Annotations: map[string]string{consts.RestartAnnotation: "restart-1"},
				},
			},
			Status: nvidiacomv1alpha1.DynamoComponentDeploymentStatus{
				ObservedGeneration: 1,
				Conditions: []metav1.Condition{
					{
						Type:   nvidiacomv1alpha1.DynamoGraphDeploymentConditionTypeAvailable,
						Status: metav1.ConditionTrue,
					},
				},
			},
		})

		r := createTestReconcilerWithStatus(dgd, withObjects(frontendDCD))
		ctx := context.Background()

		isReady, reason := newComponentRestartProgressResolver(r.Client).checkComponentFullyUpdated(ctx, dgd, "frontend")
		assert.True(t, isReady, "frontend DCD should be ready")
		assert.Empty(t, reason)
	})

	t.Run("worker without hash annotation - falls back to non-hash name", func(t *testing.T) {
		dgd := createTestDGD("test-dgd", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
			"worker": {
				ComponentType: consts.ComponentTypeWorker,
			},
		})
		dgd.Spec.Restart = &nvidiacomv1beta1.Restart{ID: "restart-1"}
		// No worker hash annotation

		workerDCD := createTestDCD(t, dgd, &nvidiacomv1alpha1.DynamoComponentDeployment{
			Name:       "test-dgd-worker",
			Namespace:  "default",
			Generation: 1,
			Spec: nvidiacomv1alpha1.DynamoComponentDeploymentSpec{
				DynamoComponentDeploymentSharedSpec: nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
					Annotations: map[string]string{consts.RestartAnnotation: "restart-1"},
				},
			},
			Status: nvidiacomv1alpha1.DynamoComponentDeploymentStatus{
				ObservedGeneration: 1,
				Conditions: []metav1.Condition{
					{
						Type:   nvidiacomv1alpha1.DynamoGraphDeploymentConditionTypeAvailable,
						Status: metav1.ConditionTrue,
					},
				},
			},
		})

		r := createTestReconcilerWithStatus(dgd, withObjects(workerDCD))
		ctx := context.Background()

		isReady, reason := newComponentRestartProgressResolver(r.Client).checkComponentFullyUpdated(ctx, dgd, "worker")
		assert.True(t, isReady, "worker DCD should be ready via fallback")
		assert.Empty(t, reason)
	})
}

func TestInitializeWorkerHashIfNeeded_LegacyDCDsMigration(t *testing.T) {
	dgd := createTestDGD("test-dgd", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
		"worker": {
			ComponentType: consts.ComponentTypeWorker,
			Envs:          []corev1.EnvVar{{Name: "FOO", Value: "bar"}},
		},
	})

	// Create a legacy worker DCD: has DGD name label but NO worker hash label.
	// This simulates a DCD created by a pre-rolling-update operator version.
	legacyWorkerDCD := createTestDCD(t, dgd, &nvidiacomv1alpha1.DynamoComponentDeployment{
		Name:      "test-dgd-worker",
		Namespace: "default",
		Labels: map[string]string{
			consts.KubeLabelDynamoGraphDeploymentName: "test-dgd",
			// Note: No KubeLabelDynamoWorkerHash label
		},
		Spec: nvidiacomv1alpha1.DynamoComponentDeploymentSpec{
			DynamoComponentDeploymentSharedSpec: nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: consts.ComponentTypeWorker,
				ServiceName:   "worker",
			},
		},
	})

	r := createTestReconcilerWithStatus(dgd, withObjects(legacyWorkerDCD))
	ctx := context.Background()

	err := r.initializeWorkerHashIfNeeded(ctx, dgd)
	require.NoError(t, err)

	// DGD annotation should be set to the legacy sentinel, NOT the computed hash
	hash := currentWorkerHash(dgd)
	assert.Equal(t, consts.LegacyWorkerHash, hash, "Hash should be legacy sentinel after migration")

	// Legacy DCD should now have the worker hash label backfilled
	updatedDCD := betaDCD(t, &nvidiacomv1alpha1.DynamoComponentDeployment{})
	err = r.Get(ctx, types.NamespacedName{Name: "test-dgd-worker", Namespace: "default"}, updatedDCD)
	require.NoError(t, err)
	assert.Equal(t, consts.LegacyWorkerHash, updatedDCD.Labels[consts.KubeLabelDynamoWorkerHash],
		"Legacy DCD should have worker hash label backfilled")

	trigger, err := r.shouldTriggerRollingUpdate(dgd)
	require.NoError(t, err)
	assert.True(t, trigger, "legacy migration must begin a managed rollout before projecting a new worker hash")
}

func TestInitializeWorkerHashIfNeeded_LegacyMultipleWorkers(t *testing.T) {
	dgd := createTestDGD("test-dgd", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
		"prefill": {
			ComponentType: consts.ComponentTypePrefill,
		},
		"decode": {
			ComponentType: consts.ComponentTypeDecode,
		},
		"frontend": {
			ComponentType: consts.ComponentTypeFrontend,
		},
	})

	// Legacy worker DCDs (no hash label)
	legacyPrefillDCD := createTestDCD(t, dgd, &nvidiacomv1alpha1.DynamoComponentDeployment{
		Name:      "test-dgd-prefill",
		Namespace: "default",
		Labels: map[string]string{
			consts.KubeLabelDynamoGraphDeploymentName: "test-dgd",
		},
		Spec: nvidiacomv1alpha1.DynamoComponentDeploymentSpec{
			DynamoComponentDeploymentSharedSpec: nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: consts.ComponentTypePrefill,
				ServiceName:   "prefill",
			},
		},
	})

	legacyDecodeDCD := createTestDCD(t, dgd, &nvidiacomv1alpha1.DynamoComponentDeployment{
		Name:      "test-dgd-decode",
		Namespace: "default",
		Labels: map[string]string{
			consts.KubeLabelDynamoGraphDeploymentName: "test-dgd",
		},
		Spec: nvidiacomv1alpha1.DynamoComponentDeploymentSpec{
			DynamoComponentDeploymentSharedSpec: nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: consts.ComponentTypeDecode,
				ServiceName:   "decode",
			},
		},
	})

	// Frontend DCD (not a worker, should not be touched)
	frontendDCD := createTestDCD(t, dgd, &nvidiacomv1alpha1.DynamoComponentDeployment{
		Name:      "test-dgd-frontend",
		Namespace: "default",
		Labels: map[string]string{
			consts.KubeLabelDynamoGraphDeploymentName: "test-dgd",
		},
		Spec: nvidiacomv1alpha1.DynamoComponentDeploymentSpec{
			DynamoComponentDeploymentSharedSpec: nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: consts.ComponentTypeFrontend,
				ServiceName:   "frontend",
			},
		},
	})

	r := createTestReconcilerWithStatus(dgd, withObjects(legacyPrefillDCD, legacyDecodeDCD, frontendDCD))
	ctx := context.Background()

	err := r.initializeWorkerHashIfNeeded(ctx, dgd)
	require.NoError(t, err)

	// DGD should have legacy sentinel hash
	assert.Equal(t, consts.LegacyWorkerHash, currentWorkerHash(dgd))

	// Both worker DCDs should have hash label backfilled
	for _, name := range []string{"test-dgd-prefill", "test-dgd-decode"} {
		dcd := betaDCD(t, &nvidiacomv1alpha1.DynamoComponentDeployment{})
		err = r.Get(ctx, types.NamespacedName{Name: name, Namespace: "default"}, dcd)
		require.NoError(t, err)
		assert.Equal(t, consts.LegacyWorkerHash, dcd.Labels[consts.KubeLabelDynamoWorkerHash],
			"Worker DCD %s should have legacy hash label", name)
	}

	// Frontend should NOT have hash label
	fe := betaDCD(t, &nvidiacomv1alpha1.DynamoComponentDeployment{})
	err = r.Get(ctx, types.NamespacedName{Name: "test-dgd-frontend", Namespace: "default"}, fe)
	require.NoError(t, err)
	assert.Empty(t, fe.Labels[consts.KubeLabelDynamoWorkerHash],
		"Frontend DCD should not have worker hash label")
}

func TestFindLegacyWorkerDCDs(t *testing.T) {
	t.Run("finds worker DCDs without hash label", func(t *testing.T) {
		dgd := createTestDGD("test-dgd", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
			"worker": {ComponentType: consts.ComponentTypeWorker},
		})

		legacyDCD := createTestDCD(t, dgd, &nvidiacomv1alpha1.DynamoComponentDeployment{
			Name:      "test-dgd-worker",
			Namespace: "default",
			Labels: map[string]string{
				consts.KubeLabelDynamoGraphDeploymentName: "test-dgd",
			},
			Spec: nvidiacomv1alpha1.DynamoComponentDeploymentSpec{
				DynamoComponentDeploymentSharedSpec: nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
					ComponentType: consts.ComponentTypeWorker,
				},
			},
		})

		r := createTestReconcilerWithStatus(dgd, withObjects(legacyDCD))
		ctx := context.Background()

		result, err := r.findLegacyWorkerDCDs(ctx, dgd)
		require.NoError(t, err)
		assert.Len(t, result, 1)
		assert.Equal(t, "test-dgd-worker", result[0].Name)
	})

	t.Run("ignores non-worker DCDs", func(t *testing.T) {
		dgd := createTestDGD("test-dgd", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
			"frontend": {ComponentType: consts.ComponentTypeFrontend},
		})

		frontendDCD := createTestDCD(t, dgd, &nvidiacomv1alpha1.DynamoComponentDeployment{
			Name:      "test-dgd-frontend",
			Namespace: "default",
			Labels: map[string]string{
				consts.KubeLabelDynamoGraphDeploymentName: "test-dgd",
			},
			Spec: nvidiacomv1alpha1.DynamoComponentDeploymentSpec{
				DynamoComponentDeploymentSharedSpec: nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
					ComponentType: consts.ComponentTypeFrontend,
				},
			},
		})

		r := createTestReconcilerWithStatus(dgd, withObjects(frontendDCD))
		ctx := context.Background()

		result, err := r.findLegacyWorkerDCDs(ctx, dgd)
		require.NoError(t, err)
		assert.Empty(t, result)
	})

	t.Run("ignores DCDs that already have hash label", func(t *testing.T) {
		dgd := createTestDGD("test-dgd", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
			"worker": {ComponentType: consts.ComponentTypeWorker},
		})

		hashedDCD := createTestDCD(t, dgd, &nvidiacomv1alpha1.DynamoComponentDeployment{
			Name:      "test-dgd-worker-abc12345",
			Namespace: "default",
			Labels: map[string]string{
				consts.KubeLabelDynamoGraphDeploymentName: "test-dgd",
				consts.KubeLabelDynamoWorkerHash:          "abc12345",
			},
			Spec: nvidiacomv1alpha1.DynamoComponentDeploymentSpec{
				DynamoComponentDeploymentSharedSpec: nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
					ComponentType: consts.ComponentTypeWorker,
				},
			},
		})

		r := createTestReconcilerWithStatus(dgd, withObjects(hashedDCD))
		ctx := context.Background()

		result, err := r.findLegacyWorkerDCDs(ctx, dgd)
		require.NoError(t, err)
		assert.Empty(t, result)
	})

	t.Run("ignores DCDs from other DGDs", func(t *testing.T) {
		dgd := createTestDGD("test-dgd", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
			"worker": {ComponentType: consts.ComponentTypeWorker},
		})

		otherDGDWorkerDCD := betaDCD(t, &nvidiacomv1alpha1.DynamoComponentDeployment{
			Name:      "other-dgd-worker",
			Namespace: "default",
			Labels: map[string]string{
				consts.KubeLabelDynamoGraphDeploymentName: "other-dgd",
			},
			Spec: nvidiacomv1alpha1.DynamoComponentDeploymentSpec{
				DynamoComponentDeploymentSharedSpec: nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
					ComponentType: consts.ComponentTypeWorker,
				},
			},
		})

		r := createTestReconcilerWithStatus(dgd, withObjects(otherDGDWorkerDCD))
		ctx := context.Background()

		result, err := r.findLegacyWorkerDCDs(ctx, dgd)
		require.NoError(t, err)
		assert.Empty(t, result)
	})

	t.Run("no DCDs at all", func(t *testing.T) {
		dgd := createTestDGD("test-dgd", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
			"worker": {ComponentType: consts.ComponentTypeWorker},
		})

		r := createTestReconcilerWithStatus(dgd)
		ctx := context.Background()

		result, err := r.findLegacyWorkerDCDs(ctx, dgd)
		require.NoError(t, err)
		assert.Empty(t, result)
	})

	t.Run("excludes ownerless DCD", func(t *testing.T) {
		t.Log("Seed a worker DCD that carries the DGD name label but has no controller owner reference")
		dgd := createTestDGD("test-dgd", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
			"worker": {ComponentType: consts.ComponentTypeWorker},
		})
		ownerlessDCD := betaDCD(t, &nvidiacomv1alpha1.DynamoComponentDeployment{
			Name:      "test-dgd-worker",
			Namespace: "default",
			Labels: map[string]string{
				consts.KubeLabelDynamoGraphDeploymentName: "test-dgd",
			},
			Spec: nvidiacomv1alpha1.DynamoComponentDeploymentSpec{
				DynamoComponentDeploymentSharedSpec: nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
					ComponentType: consts.ComponentTypeWorker,
				},
			},
		})

		t.Log("Build the reconciler directly, bypassing the auto-ref helper, to keep the DCD ownerless")
		dgdReconciler := createTestDGDReconcilerWithStatus(dgd, withObjects(ownerlessDCD))
		r := newDGDWorkerRolloutReconciler(dgdReconciler.Client, dgdReconciler.Recorder)

		result, err := r.findLegacyWorkerDCDs(context.Background(), dgd)
		require.NoError(t, err)
		assert.Empty(t, result, "ownerless DCD must not be treated as a legacy DCD")
	})

	t.Run("excludes DCD owned by a previous DGD UID", func(t *testing.T) {
		t.Log("Seed a worker DCD whose controller owner reference points to an old DGD UID")
		dgd := createTestDGD("test-dgd", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
			"worker": {ComponentType: consts.ComponentTypeWorker},
		})
		dgd.UID = "current-dgd-uid"

		isController := true
		staleDCD := betaDCD(t, &nvidiacomv1alpha1.DynamoComponentDeployment{
			Name:      "test-dgd-worker",
			Namespace: "default",
			Labels: map[string]string{
				consts.KubeLabelDynamoGraphDeploymentName: "test-dgd",
			},
			OwnerReferences: []metav1.OwnerReference{{
				APIVersion: nvidiacomv1beta1.GroupVersion.String(),
				Kind:       "DynamoGraphDeployment",
				Name:       "test-dgd",
				UID:        "previous-dgd-uid",
				Controller: &isController,
			}},
			Spec: nvidiacomv1alpha1.DynamoComponentDeploymentSpec{
				DynamoComponentDeploymentSharedSpec: nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
					ComponentType: consts.ComponentTypeWorker,
				},
			},
		})

		dgdReconciler := createTestDGDReconcilerWithStatus(dgd, withObjects(staleDCD))
		r := newDGDWorkerRolloutReconciler(dgdReconciler.Client, dgdReconciler.Recorder)

		result, err := r.findLegacyWorkerDCDs(context.Background(), dgd)
		require.NoError(t, err)
		assert.Empty(t, result, "DCD with stale owner UID must not be treated as a legacy DCD")
	})
}

func TestListOldWorkerDCDs(t *testing.T) {
	t.Run("finds legacy DCDs as old", func(t *testing.T) {
		dgd := createTestDGD("test-dgd", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
			"worker": {ComponentType: consts.ComponentTypeWorker},
		})

		// Legacy DCD with backfilled "legacy" hash label
		legacyDCD := createTestDCD(t, dgd, &nvidiacomv1alpha1.DynamoComponentDeployment{
			Name:      "test-dgd-worker",
			Namespace: "default",
			Labels: map[string]string{
				consts.KubeLabelDynamoGraphDeploymentName: "test-dgd",
				consts.KubeLabelDynamoWorkerHash:          consts.LegacyWorkerHash,
			},
			Spec: nvidiacomv1alpha1.DynamoComponentDeploymentSpec{
				DynamoComponentDeploymentSharedSpec: nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
					ComponentType: consts.ComponentTypeWorker,
					ServiceName:   "worker",
				},
			},
		})

		r := createTestReconcilerWithStatus(dgd, withObjects(legacyDCD))
		ctx := context.Background()

		result, err := r.listOldWorkerDCDs(ctx, dgd, "newhash1")
		require.NoError(t, err)
		assert.Len(t, result, 1)
		assert.Equal(t, "test-dgd-worker", result[0].Name)
	})

	t.Run("excludes current hash DCDs", func(t *testing.T) {
		dgd := createTestDGD("test-dgd", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
			"worker": {ComponentType: consts.ComponentTypeWorker},
		})

		currentDCD := createTestDCD(t, dgd, &nvidiacomv1alpha1.DynamoComponentDeployment{
			Name:      "test-dgd-worker-abc12345",
			Namespace: "default",
			Labels: map[string]string{
				consts.KubeLabelDynamoGraphDeploymentName: "test-dgd",
				consts.KubeLabelDynamoWorkerHash:          "abc12345",
			},
			Spec: nvidiacomv1alpha1.DynamoComponentDeploymentSpec{
				DynamoComponentDeploymentSharedSpec: nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
					ComponentType: consts.ComponentTypeWorker,
					ServiceName:   "worker",
				},
			},
		})

		r := createTestReconcilerWithStatus(dgd, withObjects(currentDCD))
		ctx := context.Background()

		result, err := r.listOldWorkerDCDs(ctx, dgd, "abc12345")
		require.NoError(t, err)
		assert.Empty(t, result)
	})

	t.Run("excludes non-worker DCDs", func(t *testing.T) {
		dgd := createTestDGD("test-dgd", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
			"frontend": {ComponentType: consts.ComponentTypeFrontend},
			"worker":   {ComponentType: consts.ComponentTypeWorker},
		})

		// A frontend DCD with non-matching hash (should be excluded as non-worker)
		frontendDCD := createTestDCD(t, dgd, &nvidiacomv1alpha1.DynamoComponentDeployment{
			Name:      "test-dgd-frontend",
			Namespace: "default",
			Labels: map[string]string{
				consts.KubeLabelDynamoGraphDeploymentName: "test-dgd",
				consts.KubeLabelDynamoWorkerHash:          testOldWorkerHash,
			},
			Spec: nvidiacomv1alpha1.DynamoComponentDeploymentSpec{
				DynamoComponentDeploymentSharedSpec: nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
					ComponentType: consts.ComponentTypeFrontend,
					ServiceName:   "frontend",
				},
			},
		})

		workerDCD := createTestDCD(t, dgd, &nvidiacomv1alpha1.DynamoComponentDeployment{
			Name:      "test-dgd-worker-oldhash1",
			Namespace: "default",
			Labels: map[string]string{
				consts.KubeLabelDynamoGraphDeploymentName: "test-dgd",
				consts.KubeLabelDynamoWorkerHash:          testOldWorkerHash,
			},
			Spec: nvidiacomv1alpha1.DynamoComponentDeploymentSpec{
				DynamoComponentDeploymentSharedSpec: nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
					ComponentType: consts.ComponentTypeWorker,
					ServiceName:   "worker",
				},
			},
		})

		r := createTestReconcilerWithStatus(dgd, withObjects(frontendDCD, workerDCD))
		ctx := context.Background()

		result, err := r.listOldWorkerDCDs(ctx, dgd, testNewWorkerHash)
		require.NoError(t, err)
		assert.Len(t, result, 1)
		assert.Equal(t, "test-dgd-worker-oldhash1", result[0].Name)
	})
}

func TestScaleOldWorkerDCDs_LegacyDCDs(t *testing.T) {
	t.Run("scales legacy-named DCD via label lookup", func(t *testing.T) {
		dgd := createTestDGD("test-dgd", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
			"worker": {
				ComponentType: consts.ComponentTypeWorker,
				Replicas:      new(int32(3)),
			},
		})

		// Legacy DCD with backfilled hash label but old-style name (no hash suffix)
		legacyDCD := createTestDCD(t, dgd, &nvidiacomv1alpha1.DynamoComponentDeployment{
			Name:      "test-dgd-worker",
			Namespace: "default",
			Labels: map[string]string{
				consts.KubeLabelDynamoGraphDeploymentName: "test-dgd",
				consts.KubeLabelDynamoWorkerHash:          consts.LegacyWorkerHash,
			},
			Spec: nvidiacomv1alpha1.DynamoComponentDeploymentSpec{
				DynamoComponentDeploymentSharedSpec: nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
					ComponentType: consts.ComponentTypeWorker,
					ServiceName:   "worker",
					Replicas:      new(int32(3)),
				},
			},
		})

		r := createTestReconcilerWithStatus(dgd, withObjects(legacyDCD))
		ctx := context.Background()

		rollingUpdateCtx := dynamo.RollingUpdateContext{
			NewWorkerHash:                      "newhash1",
			OldWorkerReplicaTargetsByComponent: map[string]int32{"worker": 1},
			OldWorkerReplicaTargetsByDCD:       map[string]int32{"test-dgd-worker": 1},
			NewWorkerReplicaTargetsByComponent: map[string]int32{"worker": 3},
		}

		err := r.scaleOldWorkerDCDs(ctx, dgd, rollingUpdateCtx)
		require.NoError(t, err)

		// Verify the legacy DCD was scaled down
		updatedDCD := betaDCD(t, &nvidiacomv1alpha1.DynamoComponentDeployment{})
		err = r.Get(ctx, types.NamespacedName{Name: "test-dgd-worker", Namespace: "default"}, updatedDCD)
		require.NoError(t, err)
		assert.Equal(t, int32(1), *updatedDCD.Spec.Replicas, "Legacy DCD should be scaled to 1")
	})

	t.Run("no-op when rolling update not in progress", func(t *testing.T) {
		dgd := createTestDGD("test-dgd", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
			"worker": {ComponentType: consts.ComponentTypeWorker},
		})

		r := createTestReconcilerWithStatus(dgd)
		ctx := context.Background()

		// Empty OldWorkerComponentReplicas = not in progress
		rollingUpdateCtx := dynamo.RollingUpdateContext{
			NewWorkerHash:                      "samehash",
			OldWorkerReplicaTargetsByComponent: map[string]int32{},
			OldWorkerReplicaTargetsByDCD:       map[string]int32{},
			NewWorkerReplicaTargetsByComponent: map[string]int32{},
		}

		err := r.scaleOldWorkerDCDs(ctx, dgd, rollingUpdateCtx)
		require.NoError(t, err)
	})

	t.Run("skips when replicas already at desired value", func(t *testing.T) {
		dgd := createTestDGD("test-dgd", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
			"worker": {
				ComponentType: consts.ComponentTypeWorker,
				Replicas:      new(int32(3)),
			},
		})

		legacyDCD := createTestDCD(t, dgd, &nvidiacomv1alpha1.DynamoComponentDeployment{
			Name:      "test-dgd-worker",
			Namespace: "default",
			Labels: map[string]string{
				consts.KubeLabelDynamoGraphDeploymentName: "test-dgd",
				consts.KubeLabelDynamoWorkerHash:          consts.LegacyWorkerHash,
			},
			Spec: nvidiacomv1alpha1.DynamoComponentDeploymentSpec{
				DynamoComponentDeploymentSharedSpec: nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
					ComponentType: consts.ComponentTypeWorker,
					ServiceName:   "worker",
					Replicas:      new(int32(1)),
				},
			},
		})

		r := createTestReconcilerWithStatus(dgd, withObjects(legacyDCD))
		ctx := context.Background()

		rollingUpdateCtx := dynamo.RollingUpdateContext{
			NewWorkerHash:                      "newhash1",
			OldWorkerReplicaTargetsByComponent: map[string]int32{"worker": 1},
			OldWorkerReplicaTargetsByDCD:       map[string]int32{"test-dgd-worker": 1},
			NewWorkerReplicaTargetsByComponent: map[string]int32{"worker": 3},
		}

		err := r.scaleOldWorkerDCDs(ctx, dgd, rollingUpdateCtx)
		require.NoError(t, err)

		// Replicas should remain at 1 (no patch needed)
		updatedDCD := betaDCD(t, &nvidiacomv1alpha1.DynamoComponentDeployment{})
		err = r.Get(ctx, types.NamespacedName{Name: "test-dgd-worker", Namespace: "default"}, updatedDCD)
		require.NoError(t, err)
		assert.Equal(t, int32(1), *updatedDCD.Spec.Replicas)
	})
}

func TestAggregateOldWorkerServiceStatuses_LegacyDCDs(t *testing.T) {
	t.Run("aggregates status from legacy-named DCD", func(t *testing.T) {
		dgd := createTestDGD("test-dgd", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
			"worker": {
				ComponentType: consts.ComponentTypeWorker,
				Replicas:      new(int32(3)),
			},
		})

		// Legacy DCD with old-style name but backfilled hash label
		legacyDCD := createTestDCD(t, dgd, &nvidiacomv1alpha1.DynamoComponentDeployment{
			Name:      "test-dgd-worker",
			Namespace: "default",
			Labels: map[string]string{
				consts.KubeLabelDynamoGraphDeploymentName: "test-dgd",
				consts.KubeLabelDynamoWorkerHash:          consts.LegacyWorkerHash,
			},
			Spec: nvidiacomv1alpha1.DynamoComponentDeploymentSpec{
				DynamoComponentDeploymentSharedSpec: nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
					ComponentType: consts.ComponentTypeWorker,
					ServiceName:   "worker",
					Replicas:      new(int32(2)),
				},
			},
			Status: nvidiacomv1alpha1.DynamoComponentDeploymentStatus{
				Service: &nvidiacomv1alpha1.ServiceReplicaStatus{
					ComponentKind:  "Deployment",
					ComponentNames: []string{"test-dgd-worker"},
					Replicas:       2,
					ReadyReplicas:  new(int32(2)),
				},
			},
		})

		r := createTestReconcilerWithStatus(dgd, withObjects(legacyDCD))
		ctx := context.Background()

		rollingUpdateCtx := dynamo.RollingUpdateContext{
			NewWorkerHash:                      "newhash1",
			OldWorkerReplicaTargetsByComponent: map[string]int32{"worker": 2},
			NewWorkerReplicaTargetsByComponent: map[string]int32{"worker": 3},
		}

		statuses, err := r.aggregateOldWorkerComponentStatuses(ctx, dgd, rollingUpdateCtx)
		require.NoError(t, err)

		assert.Len(t, statuses, 1)
		assert.Equal(t, []string{"test-dgd-worker"}, statuses["worker"].ComponentNames)
		assert.Equal(t, int32(2), statuses["worker"].Replicas)
		assert.Equal(t, new(int32(2)), statuses["worker"].ReadyReplicas)
	})

	t.Run("no legacy DCDs found - returns empty", func(t *testing.T) {
		dgd := createTestDGD("test-dgd", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
			"worker": {
				ComponentType: consts.ComponentTypeWorker,
			},
		})

		r := createTestReconcilerWithStatus(dgd)
		ctx := context.Background()

		rollingUpdateCtx := dynamo.RollingUpdateContext{
			NewWorkerHash:                      "newhash1",
			OldWorkerReplicaTargetsByComponent: map[string]int32{"worker": 1},
			NewWorkerReplicaTargetsByComponent: map[string]int32{"worker": 1},
		}

		statuses, err := r.aggregateOldWorkerComponentStatuses(ctx, dgd, rollingUpdateCtx)
		require.NoError(t, err)
		assert.Empty(t, statuses)
	})
}

func TestDeleteOldWorkerDCDs_LegacyDCDs(t *testing.T) {
	dgd := createTestDGD("test-dgd", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
		"worker": {ComponentType: consts.ComponentTypeWorker},
	})

	// Legacy DCD with backfilled hash label
	legacyDCD := createTestDCD(t, dgd, &nvidiacomv1alpha1.DynamoComponentDeployment{
		Name:      "test-dgd-worker",
		Namespace: "default",
		Labels: map[string]string{
			consts.KubeLabelDynamoGraphDeploymentName: "test-dgd",
			consts.KubeLabelDynamoWorkerHash:          consts.LegacyWorkerHash,
		},
		Spec: nvidiacomv1alpha1.DynamoComponentDeploymentSpec{
			DynamoComponentDeploymentSharedSpec: nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: consts.ComponentTypeWorker,
			},
		},
	})

	// New DCD with real hash (should NOT be deleted)
	newDCD := createTestDCD(t, dgd, &nvidiacomv1alpha1.DynamoComponentDeployment{
		Name:      "test-dgd-worker-abc12345",
		Namespace: "default",
		Labels: map[string]string{
			consts.KubeLabelDynamoGraphDeploymentName: "test-dgd",
			consts.KubeLabelDynamoWorkerHash:          "abc12345",
		},
		Spec: nvidiacomv1alpha1.DynamoComponentDeploymentSpec{
			DynamoComponentDeploymentSharedSpec: nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: consts.ComponentTypeWorker,
			},
		},
	})

	r := createTestReconcilerWithStatus(dgd, withObjects(legacyDCD, newDCD))
	ctx := context.Background()

	err := r.deleteOldWorkerDCDs(ctx, dgd, "abc12345")
	require.NoError(t, err)

	// Verify legacy DCD is deleted and new DCD remains
	dcdList := &nvidiacomv1beta1.DynamoComponentDeploymentList{}
	err = r.List(ctx, dcdList)
	require.NoError(t, err)

	assert.Len(t, dcdList.Items, 1)
	assert.Equal(t, "test-dgd-worker-abc12345", dcdList.Items[0].Name)
}

func TestDeleteOldWorkerDCDs_MultipleGenerations(t *testing.T) {
	dgd := createTestDGD("test-dgd", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
		"worker": {ComponentType: consts.ComponentTypeWorker},
	})

	// Generation A (legacy)
	legacyDCD := createTestDCD(t, dgd, &nvidiacomv1alpha1.DynamoComponentDeployment{
		Name:      "test-dgd-worker",
		Namespace: "default",
		Labels: map[string]string{
			consts.KubeLabelDynamoGraphDeploymentName: "test-dgd",
			consts.KubeLabelDynamoWorkerHash:          consts.LegacyWorkerHash,
		},
		Spec: nvidiacomv1alpha1.DynamoComponentDeploymentSpec{
			DynamoComponentDeploymentSharedSpec: nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: consts.ComponentTypeWorker,
			},
		},
	})

	// Generation B (intermediate)
	genBDCD := createTestDCD(t, dgd, &nvidiacomv1alpha1.DynamoComponentDeployment{
		Name:      "test-dgd-worker-hashbbbb",
		Namespace: "default",
		Labels: map[string]string{
			consts.KubeLabelDynamoGraphDeploymentName: "test-dgd",
			consts.KubeLabelDynamoWorkerHash:          "hashbbbb",
		},
		Spec: nvidiacomv1alpha1.DynamoComponentDeploymentSpec{
			DynamoComponentDeploymentSharedSpec: nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: consts.ComponentTypeWorker,
			},
		},
	})

	// Generation C (current)
	currentDCD := createTestDCD(t, dgd, &nvidiacomv1alpha1.DynamoComponentDeployment{
		Name:      "test-dgd-worker-hashcccc",
		Namespace: "default",
		Labels: map[string]string{
			consts.KubeLabelDynamoGraphDeploymentName: "test-dgd",
			consts.KubeLabelDynamoWorkerHash:          "hashcccc",
		},
		Spec: nvidiacomv1alpha1.DynamoComponentDeploymentSpec{
			DynamoComponentDeploymentSharedSpec: nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: consts.ComponentTypeWorker,
			},
		},
	})

	r := createTestReconcilerWithStatus(dgd, withObjects(legacyDCD, genBDCD, currentDCD))
	ctx := context.Background()

	err := r.deleteOldWorkerDCDs(ctx, dgd, "hashcccc")
	require.NoError(t, err)

	// Verify both old generations are deleted, only current remains
	dcdList := &nvidiacomv1beta1.DynamoComponentDeploymentList{}
	err = r.List(ctx, dcdList)
	require.NoError(t, err)

	assert.Len(t, dcdList.Items, 1)
	assert.Equal(t, "test-dgd-worker-hashcccc", dcdList.Items[0].Name)
}

func TestListOldWorkerDCDs_ExcludesCurrentHash(t *testing.T) {
	dgd := createTestDGD("test-dgd", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
		"worker": {ComponentType: consts.ComponentTypeWorker},
	})

	// Generation A
	genADCD := createTestDCD(t, dgd, &nvidiacomv1alpha1.DynamoComponentDeployment{
		Name:      "test-dgd-worker-hashaaaa",
		Namespace: "default",
		Labels: map[string]string{
			consts.KubeLabelDynamoGraphDeploymentName: "test-dgd",
			consts.KubeLabelDynamoWorkerHash:          "hashaaaa",
		},
		Spec: nvidiacomv1alpha1.DynamoComponentDeploymentSpec{
			DynamoComponentDeploymentSharedSpec: nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: consts.ComponentTypeWorker,
				ServiceName:   "worker",
			},
		},
	})

	// Generation B
	genBDCD := createTestDCD(t, dgd, &nvidiacomv1alpha1.DynamoComponentDeployment{
		Name:      "test-dgd-worker-hashbbbb",
		Namespace: "default",
		Labels: map[string]string{
			consts.KubeLabelDynamoGraphDeploymentName: "test-dgd",
			consts.KubeLabelDynamoWorkerHash:          "hashbbbb",
		},
		Spec: nvidiacomv1alpha1.DynamoComponentDeploymentSpec{
			DynamoComponentDeploymentSharedSpec: nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: consts.ComponentTypeWorker,
				ServiceName:   "worker",
			},
		},
	})

	// Generation C (current)
	genCDCD := createTestDCD(t, dgd, &nvidiacomv1alpha1.DynamoComponentDeployment{
		Name:      "test-dgd-worker-hashcccc",
		Namespace: "default",
		Labels: map[string]string{
			consts.KubeLabelDynamoGraphDeploymentName: "test-dgd",
			consts.KubeLabelDynamoWorkerHash:          "hashcccc",
		},
		Spec: nvidiacomv1alpha1.DynamoComponentDeploymentSpec{
			DynamoComponentDeploymentSharedSpec: nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: consts.ComponentTypeWorker,
				ServiceName:   "worker",
			},
		},
	})

	r := createTestReconcilerWithStatus(dgd, withObjects(genADCD, genBDCD, genCDCD))
	ctx := context.Background()

	result, err := r.listOldWorkerDCDs(ctx, dgd, "hashcccc")
	require.NoError(t, err)
	assert.Len(t, result, 2)

	names := []string{result[0].Name, result[1].Name}
	sort.Strings(names)
	assert.Equal(t, []string{"test-dgd-worker-hashaaaa", "test-dgd-worker-hashbbbb"}, names)
}

func TestScaleOldWorkerDCDs_MultipleOldGenerations(t *testing.T) {
	dgd := createTestDGD("test-dgd", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
		"worker": {
			ComponentType: consts.ComponentTypeWorker,
			Replicas:      new(int32(4)),
		},
	})

	now := metav1.Now()
	earlier := metav1.NewTime(now.Add(-1 * 60 * 1e9)) // 1 minute earlier

	// Generation A (oldest)
	genADCD := createTestDCD(t, dgd, &nvidiacomv1alpha1.DynamoComponentDeployment{
		Name:              "test-dgd-worker-hashaaaa",
		Namespace:         "default",
		CreationTimestamp: earlier,
		Labels: map[string]string{
			consts.KubeLabelDynamoGraphDeploymentName: "test-dgd",
			consts.KubeLabelDynamoWorkerHash:          "hashaaaa",
		},
		Spec: nvidiacomv1alpha1.DynamoComponentDeploymentSpec{
			DynamoComponentDeploymentSharedSpec: nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: consts.ComponentTypeWorker,
				ServiceName:   "worker",
				Replicas:      new(int32(2)),
			},
		},
	})

	// Generation B (newer old)
	genBDCD := createTestDCD(t, dgd, &nvidiacomv1alpha1.DynamoComponentDeployment{
		Name:              "test-dgd-worker-hashbbbb",
		Namespace:         "default",
		CreationTimestamp: now,
		Labels: map[string]string{
			consts.KubeLabelDynamoGraphDeploymentName: "test-dgd",
			consts.KubeLabelDynamoWorkerHash:          "hashbbbb",
		},
		Spec: nvidiacomv1alpha1.DynamoComponentDeploymentSpec{
			DynamoComponentDeploymentSharedSpec: nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: consts.ComponentTypeWorker,
				ServiceName:   "worker",
				Replicas:      new(int32(2)),
			},
		},
	})

	r := createTestReconcilerWithStatus(dgd, withObjects(genADCD, genBDCD))
	ctx := context.Background()

	// oldNeeded = 2: newest old (B) should get 2, oldest (A) should get 0
	rollingUpdateCtx := dynamo.RollingUpdateContext{
		NewWorkerHash:                      "hashcccc",
		OldWorkerReplicaTargetsByComponent: map[string]int32{"worker": 2},
		OldWorkerReplicaTargetsByDCD: map[string]int32{
			"test-dgd-worker-hashaaaa": 0,
			"test-dgd-worker-hashbbbb": 2,
		},
		NewWorkerReplicaTargetsByComponent: map[string]int32{"worker": 4},
	}

	err := r.scaleOldWorkerDCDs(ctx, dgd, rollingUpdateCtx)
	require.NoError(t, err)

	// Newest old (B) should keep replicas (up to 2)
	updatedB := betaDCD(t, &nvidiacomv1alpha1.DynamoComponentDeployment{})
	err = r.Get(ctx, types.NamespacedName{Name: "test-dgd-worker-hashbbbb", Namespace: "default"}, updatedB)
	require.NoError(t, err)
	assert.Equal(t, int32(2), *updatedB.Spec.Replicas, "Newest old DCD should have 2 replicas")

	// Oldest (A) should be drained to 0
	updatedA := betaDCD(t, &nvidiacomv1alpha1.DynamoComponentDeployment{})
	err = r.Get(ctx, types.NamespacedName{Name: "test-dgd-worker-hashaaaa", Namespace: "default"}, updatedA)
	require.NoError(t, err)
	assert.Equal(t, int32(0), *updatedA.Spec.Replicas, "Oldest old DCD should be drained to 0")
}

func TestAllocateOldWorkerDCDReplicas(t *testing.T) {
	now := metav1.Now()
	earlier := metav1.NewTime(now.Add(-1 * 60 * 1e9))

	dcd := func(name string, createdAt metav1.Time, spec, available int32) *nvidiacomv1beta1.DynamoComponentDeployment {
		return &nvidiacomv1beta1.DynamoComponentDeployment{
			Name:              name,
			CreationTimestamp: createdAt,
			Spec: nvidiacomv1beta1.DynamoComponentDeploymentSpec{
				DynamoComponentDeploymentSharedSpec: nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{
					Replicas: new(spec),
				},
			},
			Status: nvidiacomv1beta1.DynamoComponentDeploymentStatus{
				Component: &nvidiacomv1beta1.ComponentReplicaStatus{
					Replicas:          spec,
					AvailableReplicas: new(available),
				},
			},
		}
	}

	tests := []struct {
		name      string
		oldTarget int32
		dcds      []*nvidiacomv1beta1.DynamoComponentDeployment
		want      map[string]int32
	}{
		{
			name:      "overlapping update keeps healthy original and drops unavailable intermediate",
			oldTarget: 15,
			dcds: []*nvidiacomv1beta1.DynamoComponentDeployment{
				dcd("test-dgd-worker-hashaaaa", earlier, 15, 15),
				dcd("test-dgd-worker-hashbbbb", now, 10, 0),
			},
			want: map[string]int32{
				"test-dgd-worker-hashaaaa": 15,
				"test-dgd-worker-hashbbbb": 0,
			},
		},
		{
			name:      "available surplus removes replicas from oldest generation first",
			oldTarget: 3,
			dcds: []*nvidiacomv1beta1.DynamoComponentDeployment{
				dcd("test-dgd-worker-hashaaaa", earlier, 3, 3),
				dcd("test-dgd-worker-hashbbbb", now, 1, 1),
			},
			want: map[string]int32{
				"test-dgd-worker-hashaaaa": 2,
				"test-dgd-worker-hashbbbb": 1,
			},
		},
		{
			name:      "degraded original fills remaining target from newest old generation",
			oldTarget: 15,
			dcds: []*nvidiacomv1beta1.DynamoComponentDeployment{
				dcd("test-dgd-worker-hashaaaa", earlier, 15, 12),
				dcd("test-dgd-worker-hashbbbb", now, 10, 0),
			},
			want: map[string]int32{
				"test-dgd-worker-hashaaaa": 12,
				"test-dgd-worker-hashbbbb": 3,
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := allocateOldWorkerDCDReplicas(tt.dcds, tt.oldTarget, nil)
			assert.Equal(t, tt.want, got)
		})
	}
}

func TestScaleOldWorkerDCDs_MultipleOldGenerationsPreservesAvailableReplicas(t *testing.T) {
	dgd := createTestDGD("test-dgd", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
		"worker": {
			ComponentType: consts.ComponentTypeWorker,
			Replicas:      new(int32(20)),
		},
	})

	now := metav1.Now()
	earlier := metav1.NewTime(now.Add(-1 * 60 * 1e9)) // 1 minute earlier

	// Generation A (oldest): healthy and serving the minAvailable budget.
	genADCD := createTestDCD(t, dgd, &nvidiacomv1alpha1.DynamoComponentDeployment{
		Name:              "test-dgd-worker-hashaaaa",
		Namespace:         "default",
		CreationTimestamp: earlier,
		Labels: map[string]string{
			consts.KubeLabelDynamoGraphDeploymentName: "test-dgd",
			consts.KubeLabelDynamoWorkerHash:          "hashaaaa",
		},
		Spec: nvidiacomv1alpha1.DynamoComponentDeploymentSpec{
			DynamoComponentDeploymentSharedSpec: nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: consts.ComponentTypeWorker,
				ServiceName:   "worker",
				Replicas:      new(int32(15)),
			},
		},
		Status: nvidiacomv1alpha1.DynamoComponentDeploymentStatus{
			Service: &nvidiacomv1alpha1.ServiceReplicaStatus{
				Replicas:          15,
				AvailableReplicas: new(int32(15)),
			},
		},
	})

	// Generation B (newer old): spec consumes rollout budget but has no serving replicas.
	genBDCD := createTestDCD(t, dgd, &nvidiacomv1alpha1.DynamoComponentDeployment{
		Name:              "test-dgd-worker-hashbbbb",
		Namespace:         "default",
		CreationTimestamp: now,
		Labels: map[string]string{
			consts.KubeLabelDynamoGraphDeploymentName: "test-dgd",
			consts.KubeLabelDynamoWorkerHash:          "hashbbbb",
		},
		Spec: nvidiacomv1alpha1.DynamoComponentDeploymentSpec{
			DynamoComponentDeploymentSharedSpec: nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: consts.ComponentTypeWorker,
				ServiceName:   "worker",
				Replicas:      new(int32(10)),
			},
		},
		Status: nvidiacomv1alpha1.DynamoComponentDeploymentStatus{
			Service: &nvidiacomv1alpha1.ServiceReplicaStatus{
				Replicas:          10,
				AvailableReplicas: new(int32(0)),
			},
		},
	})

	dgd.Annotations = map[string]string{
		consts.AnnotationCurrentWorkerHashV2: "hashbbbb",
	}

	r := createTestReconcilerWithStatus(dgd, withObjects(genADCD, genBDCD))
	ctx := context.Background()

	rollingUpdateCtx, err := r.buildRollingUpdateContext(ctx, dgd, rollingUpdatePhase(dgd.Status.RollingUpdate))
	require.NoError(t, err)
	assert.Equal(t, int32(15), rollingUpdateCtx.OldWorkerReplicaTargetsByComponent["worker"])
	assert.Equal(t, int32(15), rollingUpdateCtx.OldWorkerReplicaTargetsByDCD["test-dgd-worker-hashaaaa"])
	assert.Equal(t, int32(0), rollingUpdateCtx.OldWorkerReplicaTargetsByDCD["test-dgd-worker-hashbbbb"])
	assert.Equal(t, int32(0), rollingUpdateCtx.NewWorkerReplicaTargetsByComponent["worker"])

	err = r.scaleOldWorkerDCDs(ctx, dgd, rollingUpdateCtx)
	require.NoError(t, err)

	updatedA := betaDCD(t, &nvidiacomv1alpha1.DynamoComponentDeployment{})
	err = r.Get(ctx, types.NamespacedName{Name: "test-dgd-worker-hashaaaa", Namespace: "default"}, updatedA)
	require.NoError(t, err)
	assert.Equal(t, int32(15), *updatedA.Spec.Replicas, "Healthy old DCD should continue serving minAvailable")

	updatedB := betaDCD(t, &nvidiacomv1alpha1.DynamoComponentDeployment{})
	err = r.Get(ctx, types.NamespacedName{Name: "test-dgd-worker-hashbbbb", Namespace: "default"}, updatedB)
	require.NoError(t, err)
	assert.Equal(t, int32(0), *updatedB.Spec.Replicas, "Unavailable newer old DCD should be drained first")
}

func TestAggregateOldWorkerServiceStatuses_MultipleOldGenerations(t *testing.T) {
	dgd := createTestDGD("test-dgd", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
		"worker": {
			ComponentType: consts.ComponentTypeWorker,
			Replicas:      new(int32(4)),
		},
	})
	now := metav1.Now()
	earlier := metav1.NewTime(now.Add(-time.Minute))

	// Generation A
	genADCD := createTestDCD(t, dgd, &nvidiacomv1alpha1.DynamoComponentDeployment{
		Name:              "test-dgd-worker-hashaaaa",
		Namespace:         "default",
		CreationTimestamp: earlier,
		Labels: map[string]string{
			consts.KubeLabelDynamoGraphDeploymentName: "test-dgd",
			consts.KubeLabelDynamoWorkerHash:          "hashaaaa",
		},
		Spec: nvidiacomv1alpha1.DynamoComponentDeploymentSpec{
			DynamoComponentDeploymentSharedSpec: nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: consts.ComponentTypeWorker,
				ServiceName:   "worker",
				Replicas:      new(int32(1)),
			},
		},
		Status: nvidiacomv1alpha1.DynamoComponentDeploymentStatus{
			Service: &nvidiacomv1alpha1.ServiceReplicaStatus{
				ComponentKind:        "Deployment",
				ComponentNames:       []string{"test-dgd-worker-hashaaaa"},
				Replicas:             1,
				ReadyReplicas:        new(int32(1)),
				RuntimeNamespace:     "runtime-a",
				ServedModelName:      "model-a",
				RuntimeComponentName: "worker-a",
				GPUPowerLimitWatts:   new(int64(300)),
				GPUsPerEngine:        new(int64(4)),
				GPUsPerReplica:       new(int64(5)),
			},
		},
	})

	// Generation B
	genBDCD := createTestDCD(t, dgd, &nvidiacomv1alpha1.DynamoComponentDeployment{
		Name:              "test-dgd-worker-hashbbbb",
		Namespace:         "default",
		CreationTimestamp: now,
		Labels: map[string]string{
			consts.KubeLabelDynamoGraphDeploymentName: "test-dgd",
			consts.KubeLabelDynamoWorkerHash:          "hashbbbb",
		},
		Spec: nvidiacomv1alpha1.DynamoComponentDeploymentSpec{
			DynamoComponentDeploymentSharedSpec: nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: consts.ComponentTypeWorker,
				ServiceName:   "worker",
				Replicas:      new(int32(2)),
			},
		},
		Status: nvidiacomv1alpha1.DynamoComponentDeploymentStatus{
			Service: &nvidiacomv1alpha1.ServiceReplicaStatus{
				ComponentKind:        "Deployment",
				ComponentNames:       []string{"test-dgd-worker-hashbbbb"},
				Replicas:             2,
				ReadyReplicas:        new(int32(2)),
				RuntimeNamespace:     "runtime-b",
				ServedModelName:      "model-b",
				RuntimeComponentName: "worker-b",
				GPUPowerLimitWatts:   new(int64(350)),
				GPUsPerEngine:        new(int64(8)),
				GPUsPerReplica:       new(int64(9)),
			},
		},
	})

	r := createTestReconcilerWithStatus(dgd, withObjects(genADCD, genBDCD))
	ctx := context.Background()

	rollingUpdateCtx := dynamo.RollingUpdateContext{
		NewWorkerHash:                      "hashcccc",
		OldWorkerReplicaTargetsByComponent: map[string]int32{"worker": 3},
		OldWorkerReplicaTargetsByDCD: map[string]int32{
			"test-dgd-worker-hashaaaa": 1,
			"test-dgd-worker-hashbbbb": 0,
		},
		NewWorkerReplicaTargetsByComponent: map[string]int32{"worker": 4},
	}

	statuses, err := r.aggregateOldWorkerComponentStatuses(ctx, dgd, rollingUpdateCtx)
	require.NoError(t, err)

	assert.Len(t, statuses, 1)
	// Replicas should be summed across both old generations
	assert.Equal(t, int32(3), statuses["worker"].Replicas)
	assert.Equal(t, new(int32(3)), statuses["worker"].ReadyReplicas)
	// ComponentNames should include both old DCDs
	assert.Len(t, statuses["worker"].ComponentNames, 2)
	// The full runtime projection comes from the older generation that still has a replica target.
	assert.Equal(t, "runtime-a", statuses["worker"].RuntimeNamespace)
	assert.Equal(t, "model-a", statuses["worker"].ServedModelName)
	assert.Equal(t, "worker-a", statuses["worker"].RuntimeComponentName)
	assert.Equal(t, new(int64(300)), statuses["worker"].GPUPowerLimitWatts)
	assert.Equal(t, new(int64(4)), statuses["worker"].GPUsPerEngine)
	assert.Equal(t, new(int64(5)), statuses["worker"].GPUsPerReplica)
}

func TestContinueRollingUpdate_CascadingSpecChange(t *testing.T) {
	// Scenario: A→B rolling update in progress, spec changes to C.
	// B DCDs should be treated as old alongside A DCDs.
	newWorkerHash := "hashcccc"

	dgd := createTestDGD("test-dgd", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
		"worker": {
			ComponentType: consts.ComponentTypeWorker,
			Replicas:      new(int32(2)),
		},
	})
	dgd.Annotations = map[string]string{
		consts.AnnotationCurrentWorkerHash: "hashaaaa",
	}
	dgd.Status.RollingUpdate = &nvidiacomv1beta1.RollingUpdateStatus{
		Phase: nvidiacomv1beta1.RollingUpdatePhaseInProgress,
	}

	// Generation A (old)
	genADCD := createTestDCD(t, dgd, &nvidiacomv1alpha1.DynamoComponentDeployment{
		Name:      "test-dgd-worker-hashaaaa",
		Namespace: "default",
		Labels: map[string]string{
			consts.KubeLabelDynamoGraphDeploymentName: "test-dgd",
			consts.KubeLabelDynamoWorkerHash:          "hashaaaa",
		},
		Spec: nvidiacomv1alpha1.DynamoComponentDeploymentSpec{
			DynamoComponentDeploymentSharedSpec: nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: consts.ComponentTypeWorker,
				ServiceName:   "worker",
				Replicas:      new(int32(1)),
			},
		},
		Status: nvidiacomv1alpha1.DynamoComponentDeploymentStatus{
			Service: &nvidiacomv1alpha1.ServiceReplicaStatus{
				ReadyReplicas: new(int32(1)),
			},
		},
	})

	// Generation B (intermediate, now also old)
	genBDCD := createTestDCD(t, dgd, &nvidiacomv1alpha1.DynamoComponentDeployment{
		Name:      "test-dgd-worker-hashbbbb",
		Namespace: "default",
		Labels: map[string]string{
			consts.KubeLabelDynamoGraphDeploymentName: "test-dgd",
			consts.KubeLabelDynamoWorkerHash:          "hashbbbb",
		},
		Spec: nvidiacomv1alpha1.DynamoComponentDeploymentSpec{
			DynamoComponentDeploymentSharedSpec: nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: consts.ComponentTypeWorker,
				ServiceName:   "worker",
				Replicas:      new(int32(1)),
			},
		},
		Status: nvidiacomv1alpha1.DynamoComponentDeploymentStatus{
			Service: &nvidiacomv1alpha1.ServiceReplicaStatus{
				ReadyReplicas: new(int32(1)),
			},
		},
	})

	// Generation C (new, not yet ready)
	genCDCD := createTestDCD(t, dgd, &nvidiacomv1alpha1.DynamoComponentDeployment{
		Name:      "test-dgd-worker-" + newWorkerHash[:8],
		Namespace: "default",
		Labels: map[string]string{
			consts.KubeLabelDynamoGraphDeploymentName: "test-dgd",
			consts.KubeLabelDynamoWorkerHash:          newWorkerHash,
		},
		Spec: nvidiacomv1alpha1.DynamoComponentDeploymentSpec{
			DynamoComponentDeploymentSharedSpec: nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: consts.ComponentTypeWorker,
				ServiceName:   "worker",
				Replicas:      new(int32(2)),
			},
		},
		Status: nvidiacomv1alpha1.DynamoComponentDeploymentStatus{
			Service: &nvidiacomv1alpha1.ServiceReplicaStatus{
				ReadyReplicas: new(int32(0)),
			},
		},
	})

	r := createTestReconcilerWithStatus(dgd, withObjects(genADCD, genBDCD, genCDCD))
	ctx := context.Background()

	_, err := r.continueRollingUpdate(ctx, dgd, &dgd.Status, newWorkerHash, r.now(), 0)
	require.NoError(t, err)

	// Both A and B have ready replicas, C has 0 — rolling update not complete
	rollingUpdateStatus := r.getOrCreateRollingUpdateStatus(&dgd.Status)
	assert.Equal(t, nvidiacomv1beta1.RollingUpdatePhaseInProgress, rollingUpdateStatus.Phase)
	assert.Empty(t, rollingUpdateStatus.UpdatedComponents, "No services should be fully updated yet")
}

func TestResolveRollingUpdateParams(t *testing.T) {
	tests := []struct {
		name            string
		annotations     map[string]string
		desiredReplicas int32
		expectedSurge   int32
		expectedUnavail int32
	}{
		{
			name:            "defaults - no annotations - 25%/25% of 4 = 1/1",
			annotations:     nil,
			desiredReplicas: 4,
			expectedSurge:   1,
			expectedUnavail: 1,
		},
		{
			name: "absolute maxSurge overrides default",
			annotations: map[string]string{
				KubeAnnotationDeploymentRollingUpdateMaxSurge: "2",
			},
			desiredReplicas: 4,
			expectedSurge:   2,
			expectedUnavail: 1,
		},
		{
			name: "absolute maxUnavailable overrides default",
			annotations: map[string]string{
				KubeAnnotationDeploymentRollingUpdateMaxUnavailable: "0",
			},
			desiredReplicas: 4,
			expectedSurge:   1,
			expectedUnavail: 0,
		},
		{
			name: "percentage maxSurge - 50% of 4 = 2",
			annotations: map[string]string{
				KubeAnnotationDeploymentRollingUpdateMaxSurge: "50%",
			},
			desiredReplicas: 4,
			expectedSurge:   2,
			expectedUnavail: 1,
		},
		{
			name: "percentage maxUnavailable - 50% of 4 = 2",
			annotations: map[string]string{
				KubeAnnotationDeploymentRollingUpdateMaxUnavailable: "50%",
			},
			desiredReplicas: 4,
			expectedSurge:   1,
			expectedUnavail: 2,
		},
		{
			name: "both annotations set with percentages",
			annotations: map[string]string{
				KubeAnnotationDeploymentRollingUpdateMaxSurge:       "50%",
				KubeAnnotationDeploymentRollingUpdateMaxUnavailable: "25%",
			},
			desiredReplicas: 4,
			expectedSurge:   2,
			expectedUnavail: 1,
		},
		{
			name: "both zero - force surge to 1 for progress",
			annotations: map[string]string{
				KubeAnnotationDeploymentRollingUpdateMaxSurge:       "0",
				KubeAnnotationDeploymentRollingUpdateMaxUnavailable: "0",
			},
			desiredReplicas: 4,
			expectedSurge:   1,
			expectedUnavail: 0,
		},
		{
			name: "maxSurge 0 with maxUnavailable 1 - allowed",
			annotations: map[string]string{
				KubeAnnotationDeploymentRollingUpdateMaxSurge:       "0",
				KubeAnnotationDeploymentRollingUpdateMaxUnavailable: "1",
			},
			desiredReplicas: 4,
			expectedSurge:   0,
			expectedUnavail: 1,
		},
		{
			name: "percentage surge rounds up - 34% of 3 rounds up to 2",
			annotations: map[string]string{
				KubeAnnotationDeploymentRollingUpdateMaxSurge: "34%",
			},
			desiredReplicas: 3,
			expectedSurge:   2,
			expectedUnavail: 0,
		},
		{
			name: "percentage unavailable rounds down - 34% of 3 rounds down to 1",
			annotations: map[string]string{
				KubeAnnotationDeploymentRollingUpdateMaxUnavailable: "34%",
			},
			desiredReplicas: 3,
			expectedSurge:   1,
			expectedUnavail: 1,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			surge, unavail := resolveRollingUpdateParams(tt.annotations, tt.desiredReplicas)
			assert.Equal(t, tt.expectedSurge, surge, "maxSurge")
			assert.Equal(t, tt.expectedUnavail, unavail, "maxUnavailable")
		})
	}
}

func TestOldWorkerDCDsAtZero(t *testing.T) {
	newDCD := func(specReplicas int32, generation, observedGeneration int64, statusReplicas *int32) *nvidiacomv1beta1.DynamoComponentDeployment {
		dcd := &nvidiacomv1beta1.DynamoComponentDeployment{
			Generation: generation,
			Spec: nvidiacomv1beta1.DynamoComponentDeploymentSpec{
				DynamoComponentDeploymentSharedSpec: nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{
					Replicas: new(specReplicas),
				},
			},
			Status: nvidiacomv1beta1.DynamoComponentDeploymentStatus{
				ObservedGeneration: observedGeneration,
			},
		}
		if statusReplicas != nil {
			dcd.Status.Component = &nvidiacomv1beta1.ComponentReplicaStatus{Replicas: *statusReplicas}
		}
		return dcd
	}

	tests := []struct {
		name     string
		dcds     []*nvidiacomv1beta1.DynamoComponentDeployment
		deleting bool
		want     bool
	}{
		{
			name: "no old generations",
			want: true,
		},
		{
			name: "old desired replicas have not been drained",
			dcds: []*nvidiacomv1beta1.DynamoComponentDeployment{
				newDCD(1, 1, 1, new(int32(1))),
			},
			want: false,
		},
		{
			name: "default desired replica has not been drained",
			dcds: []*nvidiacomv1beta1.DynamoComponentDeployment{
				{
					Generation: 1,
					Status: nvidiacomv1beta1.DynamoComponentDeploymentStatus{
						ObservedGeneration: 1,
						Component:          &nvidiacomv1beta1.ComponentReplicaStatus{},
					},
				},
			},
			want: false,
		},
		{
			name: "scale-down has not been observed",
			dcds: []*nvidiacomv1beta1.DynamoComponentDeployment{
				newDCD(0, 2, 1, new(int32(0))),
			},
			want: false,
		},
		{
			name: "deletion advances generation after scale-down was observed",
			dcds: []*nvidiacomv1beta1.DynamoComponentDeployment{
				newDCD(0, 3, 2, new(int32(0))),
			},
			deleting: true,
			want:     true,
		},
		{
			name: "deleting generation still reports non-terminated replicas",
			dcds: []*nvidiacomv1beta1.DynamoComponentDeployment{
				newDCD(0, 3, 2, new(int32(1))),
			},
			deleting: true,
			want:     false,
		},
		{
			name: "replica status has not been reported",
			dcds: []*nvidiacomv1beta1.DynamoComponentDeployment{
				newDCD(0, 2, 2, nil),
			},
			want: false,
		},
		{
			name: "old non-terminated replicas remain",
			dcds: []*nvidiacomv1beta1.DynamoComponentDeployment{
				newDCD(0, 2, 2, new(int32(1))),
			},
			want: false,
		},
		{
			name: "all old generations are observed at zero",
			dcds: []*nvidiacomv1beta1.DynamoComponentDeployment{
				newDCD(0, 2, 2, new(int32(0))),
				newDCD(0, 4, 4, new(int32(0))),
			},
			want: true,
		},
		{
			name: "one remaining old generation blocks cutover",
			dcds: []*nvidiacomv1beta1.DynamoComponentDeployment{
				newDCD(0, 2, 2, new(int32(0))),
				newDCD(0, 4, 4, new(int32(1))),
			},
			want: false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Log("Check drain status while live or waiting for deletion finalizers")
			if tt.deleting {
				for _, dcd := range tt.dcds {
					dcd.DeletionTimestamp = new(metav1.Now())
				}
			}
			assert.Equal(t, tt.want, oldWorkerDCDsAtZero(tt.dcds))
		})
	}
}

func TestOldWorkerPodsTerminated(t *testing.T) {
	t.Log("Define old generations with and without worker hashes")
	oldDCDs := []*nvidiacomv1beta1.DynamoComponentDeployment{
		{Name: "old-worker-a", Labels: map[string]string{consts.KubeLabelDynamoWorkerHash: "old-hash"}},
		{Name: "old-worker-b"},
	}
	newPod := func(name, selector string, phase corev1.PodPhase) corev1.Pod {
		return corev1.Pod{
			Name: name,
			Labels: map[string]string{
				consts.KubeLabelDynamoSelector: selector,
			},
			Status: corev1.PodStatus{Phase: phase},
		}
	}

	terminating := newPod("terminating", "old-worker-a", corev1.PodRunning)
	terminating.DeletionTimestamp = new(metav1.Now())

	tests := []struct {
		name string
		pods []corev1.Pod
		want bool
	}{
		{
			name: "no pods",
			want: true,
		},
		{
			name: "running old pod blocks",
			pods: []corev1.Pod{newPod("running", "old-worker-a", corev1.PodRunning)},
			want: false,
		},
		{
			name: "terminating running old pod blocks",
			pods: []corev1.Pod{terminating},
			want: false,
		},
		{
			name: "pending old pod blocks",
			pods: []corev1.Pod{newPod("pending", "old-worker-a", corev1.PodPending)},
			want: false,
		},
		{
			name: "unknown old pod blocks",
			pods: []corev1.Pod{newPod("unknown", "old-worker-a", corev1.PodUnknown)},
			want: false,
		},
		{
			name: "terminal old pods do not block",
			pods: []corev1.Pod{
				newPod("failed", "old-worker-a", corev1.PodFailed),
				newPod("succeeded", "old-worker-b", corev1.PodSucceeded),
			},
			want: true,
		},
		{
			name: "non-terminal new generation pod does not block",
			pods: []corev1.Pod{newPod("new", "new-worker", corev1.PodRunning)},
			want: true,
		},
		{
			name: "pod without a workload identity does not block",
			pods: []corev1.Pod{newPod("checkpoint", "", corev1.PodRunning)},
			want: true,
		},
		{
			name: "one non-terminal old generation blocks",
			pods: []corev1.Pod{
				newPod("failed", "old-worker-a", corev1.PodFailed),
				newPod("running", "old-worker-b", corev1.PodRunning),
			},
			want: false,
		},
		{
			name: "running native LWS pod blocks",
			pods: []corev1.Pod{{
				Labels: map[string]string{
					consts.KubeLabelDynamoGraphDeploymentName: "test-dgd",
					consts.KubeLabelDynamoComponent:           "worker",
					consts.KubeLabelDynamoComponentType:       consts.ComponentTypeWorker,
					consts.KubeLabelDynamoWorkerHash:          "old-hash",
				},
				Status: corev1.PodStatus{Phase: corev1.PodRunning},
			}},
			want: false,
		},
		{
			name: "terminal native LWS pod does not block",
			pods: []corev1.Pod{{
				Labels: map[string]string{
					consts.KubeLabelDynamoGraphDeploymentName: "test-dgd",
					consts.KubeLabelDynamoComponent:           "worker",
					consts.KubeLabelDynamoComponentType:       consts.ComponentTypeWorker,
					consts.KubeLabelDynamoWorkerHash:          "old-hash",
				},
				Status: corev1.PodStatus{Phase: corev1.PodSucceeded},
			}},
			want: true,
		},
		{
			name: "native LWS pod from a new generation does not block",
			pods: []corev1.Pod{{
				Labels: map[string]string{
					consts.KubeLabelDynamoGraphDeploymentName: "test-dgd",
					consts.KubeLabelDynamoComponent:           "worker",
					consts.KubeLabelDynamoComponentType:       consts.ComponentTypeWorker,
					consts.KubeLabelDynamoWorkerHash:          "new-hash",
				},
				Status: corev1.PodStatus{Phase: corev1.PodRunning},
			}},
			want: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Log("Check whether any old-generation pod still blocks cleanup")
			assert.Equal(t, tt.want, oldWorkerPodsTerminated(oldDCDs, tt.pods))
		})
	}
}

func TestDGDWorkerPodEventPredicate(t *testing.T) {
	for _, tt := range []struct {
		name  string
		label string
	}{
		{name: "legacy selector", label: consts.KubeLabelDynamoSelector},
		{name: "native LWS worker hash", label: consts.KubeLabelDynamoWorkerHash},
	} {
		t.Run(tt.name, func(t *testing.T) {
			t.Log("Create worker pods with the selected generation identity")
			newPod := func(phase corev1.PodPhase) *corev1.Pod {
				return &corev1.Pod{
					Name:      "worker",
					Namespace: "default",
					Labels: map[string]string{
						consts.KubeLabelDynamoGraphDeploymentName: "test-dgd",
						consts.KubeLabelDynamoComponent:           "worker",
						consts.KubeLabelDynamoComponentType:       consts.ComponentTypeWorker,
						tt.label:                                  "old-worker",
					},
					Status: corev1.PodStatus{Phase: phase},
				}
			}

			pred := dgdWorkerPodEventPredicate()
			running := newPod(corev1.PodRunning)
			failed := newPod(corev1.PodFailed)
			succeeded := newPod(corev1.PodSucceeded)
			deleting := running.DeepCopy()
			deleting.DeletionTimestamp = new(metav1.Now())
			unrelated := running.DeepCopy()
			delete(unrelated.Labels, tt.label)
			frontend := running.DeepCopy()
			frontend.Labels[consts.KubeLabelDynamoComponentType] = consts.ComponentTypeFrontend
			moved := running.DeepCopy()
			moved.Labels[tt.label] = "another-old-worker"

			t.Log("Admit membership and terminality changes while ignoring unrelated events")
			assert.True(t, pred.Create(event.CreateEvent{Object: running}), "pod creation changes drain membership")
			assert.False(t, pred.Create(event.CreateEvent{Object: frontend}), "non-worker pods must be ignored")
			assert.True(t, pred.Delete(event.DeleteEvent{Object: running}), "pod deletion can unblock a drain")
			assert.False(t, pred.Delete(event.DeleteEvent{Object: unrelated}), "unmanaged pods must be ignored")
			assert.True(t, pred.Update(event.UpdateEvent{ObjectOld: running, ObjectNew: failed}), "transition to Failed can unblock a drain")
			assert.True(t, pred.Update(event.UpdateEvent{ObjectOld: running, ObjectNew: succeeded}), "transition to Succeeded can unblock a drain")
			assert.False(t, pred.Update(event.UpdateEvent{ObjectOld: running, ObjectNew: deleting}), "deletion timestamp alone does not make a pod terminal")
			assert.False(t, pred.Update(event.UpdateEvent{ObjectOld: failed, ObjectNew: succeeded}), "terminal-to-terminal transitions are irrelevant")
			assert.True(t, pred.Update(event.UpdateEvent{ObjectOld: running, ObjectNew: moved}), "generation identity changes move the pod between drain memberships")
			assert.True(t, pred.Update(event.UpdateEvent{ObjectOld: unrelated, ObjectNew: running}), "becoming a managed worker pod changes drain membership")
			assert.False(t, pred.Generic(event.GenericEvent{Object: running}))
		})
	}
}

func TestMapDGDWorkerPodToRequests(t *testing.T) {
	for _, tt := range []struct {
		name  string
		label string
	}{
		{name: "legacy selector", label: consts.KubeLabelDynamoSelector},
		{name: "native LWS worker hash", label: consts.KubeLabelDynamoWorkerHash},
	} {
		t.Run(tt.name, func(t *testing.T) {
			t.Log("Create a managed worker pod with the selected generation identity")
			pod := &corev1.Pod{
				Name:      "worker",
				Namespace: "default",
				Labels: map[string]string{
					consts.KubeLabelDynamoGraphDeploymentName: "test-dgd",
					consts.KubeLabelDynamoComponent:           "worker",
					consts.KubeLabelDynamoComponentType:       consts.ComponentTypeWorker,
					tt.label:                                  "old-worker",
				}}

			t.Log("Map the pod event to its graph deployment")
			requests := mapDGDWorkerPodToRequests(context.Background(), pod)
			require.Len(t, requests, 1)
			assert.Equal(t, types.NamespacedName{Namespace: "default", Name: "test-dgd"}, requests[0].NamespacedName)

			t.Log("Ignore pods without a parent graph deployment")
			delete(pod.Labels, consts.KubeLabelDynamoGraphDeploymentName)
			assert.Empty(t, mapDGDWorkerPodToRequests(context.Background(), pod))
		})
	}
}

// --- reconcileRollingUpdate state machine tests ---

func TestReconcileRollingUpdate_NoChange(t *testing.T) {
	dgd := createTestDGD("test-dgd", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
		"worker": {ComponentType: consts.ComponentTypeWorker},
	})
	const hash = "1a2b3c4d" // opaque stored v1 generation hash
	v2Hash := betaDGDWorkersSpecHash(t, dgd)
	dgd.Annotations = map[string]string{
		consts.AnnotationCurrentWorkerHash:   hash,
		consts.AnnotationCurrentWorkerHashV2: v2Hash,
	}
	dgd.Status.RollingUpdate = &nvidiacomv1beta1.RollingUpdateStatus{
		Phase: nvidiacomv1beta1.RollingUpdatePhaseCompleted,
	}

	r := createTestReconcilerWithStatus(dgd)
	_, err := r.reconcileRollingUpdate(context.Background(), dgd, &dgd.Status)
	require.NoError(t, err)
	// Phase should stay Completed — no spec change
	assert.Equal(t, nvidiacomv1beta1.RollingUpdatePhaseCompleted, dgd.Status.RollingUpdate.Phase)
}

func TestReconcileRollingUpdate_SpecChangeStartsRollout(t *testing.T) {
	dgd := createTestDGD("test-dgd", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
		"worker": {ComponentType: consts.ComponentTypeWorker},
	})
	dgd.Annotations = map[string]string{consts.AnnotationCurrentWorkerHashV2: "stale000"}
	dgd.Status.RollingUpdate = &nvidiacomv1beta1.RollingUpdateStatus{
		Phase: nvidiacomv1beta1.RollingUpdatePhaseCompleted,
	}

	r := createTestReconcilerWithStatus(dgd)
	_, err := r.reconcileRollingUpdate(context.Background(), dgd, &dgd.Status)
	require.NoError(t, err)
	// Should transition to Pending (new rollout started)
	assert.Equal(t, nvidiacomv1beta1.RollingUpdatePhasePending, dgd.Status.RollingUpdate.Phase)
	assert.NotNil(t, dgd.Status.RollingUpdate.StartTime)
}

func TestReconcileRollingUpdate_PendingToInProgress(t *testing.T) {
	dgd := createTestDGD("test-dgd", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
		"worker": {ComponentType: consts.ComponentTypeWorker},
	})
	dgd.Annotations = map[string]string{consts.AnnotationCurrentWorkerHashV2: "oldhash0"}
	dgd.Status.RollingUpdate = &nvidiacomv1beta1.RollingUpdateStatus{
		Phase: nvidiacomv1beta1.RollingUpdatePhasePending,
	}

	r := createTestReconcilerWithStatus(dgd)
	_, err := r.reconcileRollingUpdate(context.Background(), dgd, &dgd.Status)
	require.NoError(t, err)
	assert.Equal(t, nvidiacomv1beta1.RollingUpdatePhaseInProgress, dgd.Status.RollingUpdate.Phase)
}

func TestReconcileRollingUpdateProgressDeadline(t *testing.T) {
	const (
		pending    = nvidiacomv1beta1.RollingUpdatePhasePending
		inProgress = nvidiacomv1beta1.RollingUpdatePhaseInProgress
		failed     = nvidiacomv1beta1.RollingUpdatePhaseFailed
		completed  = nvidiacomv1beta1.RollingUpdatePhaseCompleted
	)

	t.Log("Cover deadline scheduling, failure, and same-target recovery without sleeping")
	for _, test := range []struct {
		name          string
		phase         nvidiacomv1beta1.RollingUpdatePhase
		deadline      *string
		elapsed       time.Duration
		targetReady   bool
		wantPhase     nvidiacomv1beta1.RollingUpdatePhase
		wantRequeue   time.Duration
		wantFreshTime bool
	}{
		{name: "start schedules the full deadline", phase: nvidiacomv1beta1.RollingUpdatePhaseNone, deadline: new("30"), wantPhase: pending, wantRequeue: 30 * time.Second, wantFreshTime: true},
		{name: "pending schedules remaining time", phase: pending, deadline: new("30"), elapsed: 5 * time.Second, wantPhase: inProgress, wantRequeue: 25 * time.Second},
		{name: "pending past deadline schedules immediate check", phase: pending, deadline: new("30"), elapsed: 31 * time.Second, wantPhase: inProgress, wantRequeue: time.Nanosecond},
		{name: "omitted deadline does not schedule or fail", phase: inProgress, elapsed: time.Hour, wantPhase: inProgress},
		{name: "admission-bypassed invalid deadline is ignored", phase: inProgress, deadline: new("0"), elapsed: time.Hour, wantPhase: inProgress},
		{name: "active deadline schedules remaining time", phase: inProgress, deadline: new("30"), elapsed: 12300 * time.Millisecond, wantPhase: inProgress, wantRequeue: 17700 * time.Millisecond},
		{name: "deadline expires exactly at the boundary", phase: inProgress, deadline: new("30"), elapsed: 30 * time.Second, wantPhase: failed},
		{name: "convergence wins at expiry", phase: inProgress, deadline: new("30"), elapsed: 30 * time.Second, targetReady: true, wantPhase: completed},
		{name: "expired target stays failed", phase: failed, deadline: new("30"), elapsed: time.Minute, wantPhase: failed},
		{name: "target recovers after failure", phase: failed, deadline: new("30"), elapsed: time.Minute, targetReady: true, wantPhase: completed},
		{name: "extended deadline resumes same attempt", phase: failed, deadline: new("90"), elapsed: time.Minute, wantPhase: inProgress, wantRequeue: 30 * time.Second},
		{name: "removed deadline resumes same attempt", phase: failed, elapsed: time.Minute, wantPhase: inProgress},
	} {
		t.Run(test.name, func(t *testing.T) {
			t.Log("Seed the rollout phase and an observed target at a fixed time")
			start := time.Unix(1000, 0)
			now := start.Add(test.elapsed)
			dgd := createTestDGD("graph", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				"worker": {ComponentType: consts.ComponentTypeWorker},
			})
			dgd.Annotations = map[string]string{consts.AnnotationCurrentWorkerHashV2: testOldWorkerHash}
			if test.deadline != nil {
				dgd.Annotations[consts.KubeAnnotationRollingUpdateProgressDeadlineSeconds] = *test.deadline
			}
			dgd.Status.RollingUpdate = &nvidiacomv1beta1.RollingUpdateStatus{Phase: test.phase}
			if test.phase != nvidiacomv1beta1.RollingUpdatePhaseNone {
				dgd.Status.RollingUpdate.StartTime = &metav1.Time{Time: start}
			}
			priorEnd := &metav1.Time{Time: start.Add(30 * time.Second)}
			if test.phase == failed {
				dgd.Status.RollingUpdate.EndTime = priorEnd
			}
			targetHash, err := dynamo.ComputeDGDWorkersSpecHash(dgd)
			require.NoError(t, err)
			target := deadlineTestWorkerDCD(t, dgd, targetHash, 1)
			if test.targetReady {
				target.Status.Component = &nvidiacomv1beta1.ComponentReplicaStatus{ReadyReplicas: new(int32(1))}
			}
			rollout := createTestReconcilerWithStatus(dgd, withObjects(target))
			rollout.now = func() time.Time { return now }

			t.Log("Reconcile and verify the phase, exact requeue, and durable timestamps")
			requeue, err := rollout.reconcileRollingUpdate(t.Context(), dgd, &dgd.Status)
			require.NoError(t, err)
			assert.Equal(t, test.wantRequeue, requeue)
			status := dgd.Status.RollingUpdate
			assert.Equal(t, test.wantPhase, status.Phase)
			require.NotNil(t, status.StartTime)
			if test.wantFreshTime {
				assert.Equal(t, now, status.StartTime.Time)
			} else {
				assert.Equal(t, start, status.StartTime.Time)
			}
			if test.wantPhase == failed && test.phase == failed {
				assert.Equal(t, priorEnd, status.EndTime)
			} else if test.wantPhase == failed || test.wantPhase == completed {
				assert.Equal(t, &metav1.Time{Time: now}, status.EndTime)
			} else {
				assert.Nil(t, status.EndTime)
			}

			t.Log("Advance the active hash only after completion")
			if test.wantPhase == completed {
				assert.Equal(t, targetHash, currentWorkerHashV2(dgd))
				assert.Equal(t, []string{"worker"}, status.UpdatedComponents)
			} else {
				assert.Equal(t, testOldWorkerHash, currentWorkerHashV2(dgd))
			}
		})
	}
}

func TestRollingUpdateDeadlineSurvivesStatusRoundTrip(t *testing.T) {
	t.Log("Start a one-second attempt 900 milliseconds into the second")
	start := time.Date(2026, time.January, 1, 12, 0, 0, 900_000_000, time.UTC)
	now := start
	dgd := createTestDGD("graph", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
		"worker": {ComponentType: consts.ComponentTypeWorker},
	})
	dgd.Annotations = map[string]string{
		consts.AnnotationCurrentWorkerHashV2:                      testOldWorkerHash,
		consts.KubeAnnotationRollingUpdateProgressDeadlineSeconds: "1",
	}
	rollout := createTestReconcilerWithStatus(dgd)
	rollout.now = func() time.Time { return now }
	for range 2 {
		_, err := rollout.reconcileRollingUpdate(t.Context(), dgd, &dgd.Status)
		require.NoError(t, err)
	}
	require.Equal(t, nvidiacomv1beta1.RollingUpdatePhaseInProgress, dgd.Status.RollingUpdate.Phase)

	t.Log("Round-trip the status through JSON as the API server does")
	encoded, err := json.Marshal(dgd.Status)
	require.NoError(t, err)
	var persisted nvidiacomv1beta1.DynamoGraphDeploymentStatus
	require.NoError(t, json.Unmarshal(encoded, &persisted))
	require.True(t, persisted.RollingUpdate.StartTime.Time.Equal(start.Truncate(time.Second)))

	t.Log("Wait 900 more milliseconds at 12:00:01.000 rather than failing early")
	now = start.Add(100 * time.Millisecond)
	requeue, err := rollout.reconcileRollingUpdate(t.Context(), dgd, &persisted)
	require.NoError(t, err)
	require.Equal(t, nvidiacomv1beta1.RollingUpdatePhaseInProgress, persisted.RollingUpdate.Phase)
	assert.Equal(t, 900*time.Millisecond, requeue)

	t.Log("Fail exactly at 12:00:01.900 when the full deadline has elapsed")
	now = start.Add(time.Second)
	requeue, err = rollout.reconcileRollingUpdate(t.Context(), dgd, &persisted)
	require.NoError(t, err)
	assert.Equal(t, nvidiacomv1beta1.RollingUpdatePhaseFailed, persisted.RollingUpdate.Phase)
	assert.Zero(t, requeue)
}

func TestTimedRolloutTargetClock(t *testing.T) {
	t.Log("Distinguish a replacement generation from changes to deadline metadata")
	for _, test := range []struct {
		name           string
		pending        bool
		changeTarget   bool
		initialSeconds string
		nextSeconds    string
		wantRequeue    time.Duration
	}{
		{name: "new target while pending", pending: true, changeTarget: true, initialSeconds: "30", nextSeconds: "30", wantRequeue: 30 * time.Second},
		{name: "new target while in progress", changeTarget: true, initialSeconds: "30", nextSeconds: "30", wantRequeue: 30 * time.Second},
		{name: "extend the deadline", initialSeconds: "30", nextSeconds: "60", wantRequeue: 31 * time.Second},
		{name: "add a deadline to an existing attempt", nextSeconds: "30", wantRequeue: time.Second},
		{name: "remove the deadline", initialSeconds: "30"},
	} {
		t.Run(test.name, func(t *testing.T) {
			t.Log("Start generation B and persist its attempted target")
			start := time.Unix(1000, 0)
			now := start
			dgd := createTestDGD("graph", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				"worker": {ComponentType: consts.ComponentTypeWorker, Envs: []corev1.EnvVar{{Name: "WORKER_VERSION", Value: "B"}}},
			})
			dgd.Annotations = map[string]string{consts.AnnotationCurrentWorkerHashV2: testOldWorkerHash}
			if test.initialSeconds != "" {
				dgd.Annotations[consts.KubeAnnotationRollingUpdateProgressDeadlineSeconds] = test.initialSeconds
			}
			rollout := createTestReconcilerWithStatus(dgd)
			rollout.now = func() time.Time { return now }
			_, err := rollout.reconcileRollingUpdate(t.Context(), dgd, &dgd.Status)
			require.NoError(t, err)
			if !test.pending {
				_, err = rollout.reconcileRollingUpdate(t.Context(), dgd, &dgd.Status)
				require.NoError(t, err)
			}

			t.Log("At t=29s, submit the spec or annotation change and check the remaining time")
			now = start.Add(29 * time.Second)
			wantStart := start
			if test.changeTarget {
				dgd.Spec.Components[0].PodTemplate.Spec.Containers[0].Env[0].Value = "C"
				wantStart = now
			}
			delete(dgd.Annotations, consts.KubeAnnotationRollingUpdateProgressDeadlineSeconds)
			if test.nextSeconds != "" {
				dgd.Annotations[consts.KubeAnnotationRollingUpdateProgressDeadlineSeconds] = test.nextSeconds
			}
			requeue, err := rollout.reconcileRollingUpdate(t.Context(), dgd, &dgd.Status)
			require.NoError(t, err)
			assert.Equal(t, test.wantRequeue, requeue)
			assert.Equal(t, wantStart, dgd.Status.RollingUpdate.StartTime.Time)

			t.Log("Keep the condition only for timed attempts, and record the attempted generation")
			condition := meta.FindStatusCondition(dgd.Status.Conditions, rollingUpdateDeadlineExceededCondition)
			if test.nextSeconds == "" {
				assert.Nil(t, condition)
			} else {
				require.NotNil(t, condition)
				assert.Equal(t, metav1.ConditionFalse, condition.Status)
				assert.Contains(t, condition.Message, betaDGDWorkersSpecHash(t, dgd))
			}
		})
	}
}

func TestTimedRolloutObservationErrorsAtExpiry(t *testing.T) {
	t.Log("Exercise each worker observation independently at the deadline")
	for _, test := range []struct {
		name      string
		errorList int
		failed    bool
	}{
		{name: "replacement readiness", errorList: 1},
		{name: "old readiness", errorList: 2},
		{name: "old replica targets during recovery", errorList: 3, failed: true},
	} {
		t.Run(test.name, func(t *testing.T) {
			t.Log("Seed a ready replacement and fail a single DCD observation")
			start := time.Unix(1000, 0)
			dgd := createTestDGD("graph", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				"worker": {ComponentType: consts.ComponentTypeWorker},
			})
			status := &nvidiacomv1beta1.RollingUpdateStatus{Phase: nvidiacomv1beta1.RollingUpdatePhaseInProgress, StartTime: &metav1.Time{Time: start}}
			dgd.Status.RollingUpdate = status
			old := deadlineTestWorkerDCD(t, dgd, testOldWorkerHash, 0)
			old.Status.Component = &nvidiacomv1beta1.ComponentReplicaStatus{}
			if test.failed {
				status.Phase = nvidiacomv1beta1.RollingUpdatePhaseFailed
				status.EndTime = &metav1.Time{Time: start.Add(30 * time.Second)}
				old.Spec.Replicas = new(int32(1))
				old.Status.Component.ReadyReplicas = new(int32(1))
			}
			targetHash := betaDGDWorkersSpecHash(t, dgd)
			target := deadlineTestWorkerDCD(t, dgd, targetHash, 1)
			target.Status.Component = &nvidiacomv1beta1.ComponentReplicaStatus{ReadyReplicas: new(int32(1))}
			readErr := errors.New("transient DCD list error")
			lists := 0
			rollout := createTestReconcilerWithStatus(dgd, withObjects(old, target), withInterceptor(interceptor.Funcs{
				List: func(ctx context.Context, kubeClient client.WithWatch, list client.ObjectList, opts ...client.ListOption) error {
					lists++
					if lists == test.errorList {
						return readErr
					}

					return kubeClient.List(ctx, list, opts...)
				},
			}))

			t.Log("Return the read error without deciding to expire, complete, or resume the rollout")
			previous := status.DeepCopy()
			requeue, err := rollout.continueRollingUpdate(t.Context(), dgd, &dgd.Status, targetHash, start.Add(30*time.Second), 30*time.Second)
			require.ErrorIs(t, err, readErr)
			assert.Zero(t, requeue)
			assert.Equal(t, previous.Phase, status.Phase)
			assert.Equal(t, previous.EndTime, status.EndTime)
		})
	}
}

func TestTimedRolloutCleanupKeepsDeadline(t *testing.T) {
	t.Log("Keep timing cleanup until old pods terminate and their DCD disappears")
	for _, blocker := range []string{"terminating pod", "unobserved DCD deletion"} {
		t.Run(blocker, func(t *testing.T) {
			t.Log("Seed a ready B and a zero-replica A with cleanup blocked")
			start := time.Unix(1000, 0)
			dgd := createTestDGD("graph", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				"worker": {ComponentType: consts.ComponentTypeWorker},
			})
			dgd.Status.RollingUpdate = &nvidiacomv1beta1.RollingUpdateStatus{Phase: nvidiacomv1beta1.RollingUpdatePhaseInProgress, StartTime: &metav1.Time{Time: start}}
			old := deadlineTestWorkerDCD(t, dgd, testOldWorkerHash, 0)
			old.Status.Component = &nvidiacomv1beta1.ComponentReplicaStatus{}
			targetHash := betaDGDWorkersSpecHash(t, dgd)
			target := deadlineTestWorkerDCD(t, dgd, targetHash, 1)
			target.Status.Component = &nvidiacomv1beta1.ComponentReplicaStatus{ReadyReplicas: new(int32(1))}
			objects := []runtime.Object{old, target}
			if blocker == "terminating pod" {
				metadata := metav1.ObjectMeta{
					Name: "old-worker", Namespace: dgd.Namespace, DeletionTimestamp: &metav1.Time{Time: start},
					Finalizers: []string{"test.example/cleanup"},
					Labels: map[string]string{
						consts.KubeLabelDynamoGraphDeploymentName: dgd.Name,
						consts.KubeLabelDynamoComponent:           "worker",
						consts.KubeLabelDynamoSelector:            old.Name,
					},
				}
				objects = append(objects, &corev1.Pod{
					ObjectMeta: metadata,
					Status:     corev1.PodStatus{Phase: corev1.PodRunning},
				})
			} else {
				old.Finalizers = []string{"test.example/cleanup"}
			}
			rollout := createTestReconcilerWithStatus(dgd, withObjects(objects...))

			t.Log("Wake at the deadline even when completion cannot finalize the rollout")
			deadline := 30 * time.Second
			requeue, err := rollout.continueRollingUpdate(t.Context(), dgd, &dgd.Status, targetHash, start.Add(29*time.Second), deadline)
			require.NoError(t, err)
			assert.Equal(t, time.Second, requeue)
			assert.Equal(t, nvidiacomv1beta1.RollingUpdatePhaseInProgress, dgd.Status.RollingUpdate.Phase)

			t.Log("At expiry and on the next pass, stay failed while the zero-replica DCD remains")
			for _, elapsed := range []time.Duration{deadline, deadline + time.Second} {
				t.Logf("Check blocked cleanup at t=%s", elapsed)
				requeue, err = rollout.continueRollingUpdate(t.Context(), dgd, &dgd.Status, targetHash, start.Add(elapsed), deadline)
				require.NoError(t, err)
				assert.Zero(t, requeue)
				assert.Equal(t, nvidiacomv1beta1.RollingUpdatePhaseFailed, dgd.Status.RollingUpdate.Phase)
				assert.Equal(t, &metav1.Time{Time: start.Add(deadline)}, dgd.Status.RollingUpdate.EndTime)
			}
		})
	}
}

func TestTimedRolloutResumesDrainWhenReplacementRecovers(t *testing.T) {
	t.Log("Resume draining A regardless of readiness while A still requests a replica")
	for _, test := range []struct {
		name             string
		oldReadyReplicas int32
	}{
		{name: "old worker remains ready", oldReadyReplicas: 1},
		{name: "old worker loses readiness", oldReadyReplicas: 0},
	} {
		t.Run(test.name, func(t *testing.T) {
			t.Log("Start a single-replica attempt with no unavailability allowed and A still serving")
			ctx := t.Context()
			start := time.Unix(1000, 0)
			now := start.Add(30 * time.Second)
			dgd := createTestDGD("graph", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				"worker": {ComponentType: consts.ComponentTypeWorker, Replicas: new(int32(1))},
			})
			dgd.Annotations = map[string]string{
				consts.AnnotationCurrentWorkerHashV2:                      testOldWorkerHash,
				consts.KubeAnnotationRollingUpdateProgressDeadlineSeconds: "30",
				KubeAnnotationDeploymentRollingUpdateMaxUnavailable:       "0",
				KubeAnnotationDeploymentRollingUpdateMaxSurge:             "1",
			}
			dgd.Status.RollingUpdate = &nvidiacomv1beta1.RollingUpdateStatus{Phase: nvidiacomv1beta1.RollingUpdatePhaseInProgress, StartTime: &metav1.Time{Time: start}}
			old := deadlineTestWorkerDCD(t, dgd, testOldWorkerHash, 1)
			old.Status.Component = &nvidiacomv1beta1.ComponentReplicaStatus{Replicas: 1, ReadyReplicas: new(int32(1))}
			targetHash := betaDGDWorkersSpecHash(t, dgd)
			target := deadlineTestWorkerDCD(t, dgd, targetHash, 1)
			rollout := createTestReconcilerWithStatus(dgd, withObjects(old, target))
			rollout.now = func() time.Time { return now }

			t.Log("Fail B while it is unready")
			_, err := rollout.reconcileRollingUpdate(ctx, dgd, &dgd.Status)
			require.NoError(t, err)
			require.Equal(t, nvidiacomv1beta1.RollingUpdatePhaseFailed, dgd.Status.RollingUpdate.Phase)
			condition := meta.FindStatusCondition(dgd.Status.Conditions, rollingUpdateDeadlineExceededCondition)
			require.NotNil(t, condition)
			assert.Equal(t, metav1.ConditionTrue, condition.Status)

			t.Log("Report A's readiness without changing its requested count, then make B fully ready")
			require.NoError(t, rollout.Get(ctx, client.ObjectKeyFromObject(old), old))
			require.Equal(t, int32(1), *old.Spec.Replicas)
			old.Status.Component.ReadyReplicas = &test.oldReadyReplicas
			require.NoError(t, rollout.Update(ctx, old))
			require.NoError(t, rollout.Get(ctx, client.ObjectKeyFromObject(target), target))
			target.Status.Component = &nvidiacomv1beta1.ComponentReplicaStatus{Replicas: 1, ReadyReplicas: new(int32(1))}
			require.NoError(t, rollout.Update(ctx, target))

			t.Log("Resume with a fresh window for draining A, without advancing the active hash")
			now = now.Add(time.Minute)
			requeue, err := rollout.reconcileRollingUpdate(ctx, dgd, &dgd.Status)
			require.NoError(t, err)
			require.Equal(t, nvidiacomv1beta1.RollingUpdatePhaseInProgress, dgd.Status.RollingUpdate.Phase)
			assert.Equal(t, 30*time.Second, requeue)
			assert.Equal(t, now, dgd.Status.RollingUpdate.StartTime.Time)
			assert.Nil(t, dgd.Status.RollingUpdate.EndTime)
			assert.Equal(t, testOldWorkerHash, currentWorkerHashV2(dgd))
			condition = meta.FindStatusCondition(dgd.Status.Conditions, rollingUpdateDeadlineExceededCondition)
			require.NotNil(t, condition)
			assert.Equal(t, metav1.ConditionFalse, condition.Status)

			t.Log("Apply the resumed drain plan and report A's scale-down")
			plan, err := rollout.buildRollingUpdateContext(ctx, dgd, dgd.Status.RollingUpdate.Phase)
			require.NoError(t, err)
			require.NoError(t, rollout.scaleOldWorkerDCDs(ctx, dgd, plan))
			require.NoError(t, rollout.Get(ctx, client.ObjectKeyFromObject(old), old))
			require.Zero(t, *old.Spec.Replicas)
			old.Status.Component = &nvidiacomv1beta1.ComponentReplicaStatus{}
			require.NoError(t, rollout.Update(ctx, old))

			t.Log("Delete A, observe its deletion, then complete and clear deadline tracking")
			for _, phase := range []nvidiacomv1beta1.RollingUpdatePhase{nvidiacomv1beta1.RollingUpdatePhaseInProgress, nvidiacomv1beta1.RollingUpdatePhaseCompleted} {
				t.Logf("Reconcile cleanup to %s", phase)
				_, err = rollout.reconcileRollingUpdate(ctx, dgd, &dgd.Status)
				require.NoError(t, err)
				assert.Equal(t, phase, dgd.Status.RollingUpdate.Phase)
			}
			assert.Equal(t, targetHash, currentWorkerHashV2(dgd))
			assert.Nil(t, meta.FindStatusCondition(dgd.Status.Conditions, rollingUpdateDeadlineExceededCondition))
		})
	}
}

func TestReconcileFailedRollingUpdateRestartsForDifferentTarget(t *testing.T) {
	t.Log("Classify untried and retired targets after a failed rollout")
	for _, test := range []struct {
		name          string
		targetIsOld   bool
		retiredTarget bool
		wantPhase     nvidiacomv1beta1.RollingUpdatePhase
	}{
		{name: "A to B failed then C is a fresh attempt", wantPhase: nvidiacomv1beta1.RollingUpdatePhasePending},
		{name: "A to B failed then C failed then retry retired B", retiredTarget: true, wantPhase: nvidiacomv1beta1.RollingUpdatePhasePending},
		{name: "revert to A with no abandoned DCDs completes", targetIsOld: true, wantPhase: nvidiacomv1beta1.RollingUpdatePhaseCompleted},
	} {
		t.Run(test.name, func(t *testing.T) {
			t.Log("Build the desired generation and the DCDs left by previous attempts")
			dgd := createTestDGD("graph", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				"worker": {ComponentType: consts.ComponentTypeWorker, Envs: []corev1.EnvVar{{Name: "WORKER_IMAGE_VERSION", Value: "target"}}},
			})
			targetHash, err := dynamo.ComputeDGDWorkersSpecHash(dgd)
			require.NoError(t, err)
			activeHash := testOldWorkerHash
			if test.targetIsOld {
				activeHash = targetHash
			}
			dgd.Annotations = map[string]string{
				consts.AnnotationCurrentWorkerHashV2:                      activeHash,
				consts.KubeAnnotationRollingUpdateProgressDeadlineSeconds: "30",
			}
			start := time.Unix(1000, 0)
			now := start.Add(time.Minute)
			dgd.Status.RollingUpdate = &nvidiacomv1beta1.RollingUpdateStatus{
				Phase:             nvidiacomv1beta1.RollingUpdatePhaseFailed,
				StartTime:         &metav1.Time{Time: start},
				EndTime:           &metav1.Time{Time: start.Add(30 * time.Second)},
				UpdatedComponents: []string{"stale-progress"},
			}
			dgd.Status.Conditions = []metav1.Condition{{
				Type:    rollingUpdateDeadlineExceededCondition,
				Status:  metav1.ConditionTrue,
				Reason:  string(reasonRollingUpdateDeadlineExceeded),
				Message: fmt.Sprintf(rollingUpdateDeadlineExceededMessage, testNewWorkerHash),
			}}
			objects := []runtime.Object{deadlineTestWorkerDCD(t, dgd, activeHash, 1)}
			if !test.targetIsOld {
				objects = append(objects, deadlineTestWorkerDCD(t, dgd, testNewWorkerHash, 1))
			}
			if test.retiredTarget {
				objects = append(objects, deadlineTestWorkerDCD(t, dgd, targetHash, 0))
			}
			rollout := createTestReconcilerWithStatus(dgd, withObjects(objects...))
			rollout.now = func() time.Time { return now }

			t.Log("Reconcile the new desired hash without advancing the active hash")
			requeue, err := rollout.reconcileRollingUpdate(t.Context(), dgd, &dgd.Status)
			require.NoError(t, err)
			assert.Equal(t, activeHash, currentWorkerHashV2(dgd))
			status := dgd.Status.RollingUpdate
			assert.Equal(t, test.wantPhase, status.Phase)
			condition := meta.FindStatusCondition(dgd.Status.Conditions, rollingUpdateDeadlineExceededCondition)
			if test.targetIsOld {
				assert.Nil(t, condition)
				assert.Zero(t, requeue)
				assert.Equal(t, &metav1.Time{Time: now}, status.EndTime)
			} else {
				require.NotNil(t, condition)
				assert.Equal(t, metav1.ConditionFalse, condition.Status)
				assert.Contains(t, condition.Message, targetHash)
				assert.Equal(t, 30*time.Second, requeue)
				assert.Equal(t, &metav1.Time{Time: now}, status.StartTime)
				assert.Nil(t, status.EndTime)
				assert.Empty(t, status.UpdatedComponents)
			}
		})
	}
}

func TestFailedRollingUpdateDoesNotRestartUnchangedTarget(t *testing.T) {
	t.Log("Exercise a failed rollback and missing, scaled-to-zero, and workerless targets")
	for _, test := range []struct {
		name           string
		isRevert       bool
		removeWorkers  bool
		targetReplicas *int32
	}{
		{name: "rollback while an abandoned generation reports stale readiness after scale-down", isRevert: true, targetReplicas: new(int32(1))},
		{name: "replacement DCD has not been observed"},
		{name: "replacement DCD is at zero", targetReplicas: new(int32(0))},
		{name: "removal of every worker while the old DCD cannot drain", removeWorkers: true},
	} {
		t.Run(test.name, func(t *testing.T) {
			t.Log("Seed an expired attempt with a previous generation that still has ready workers")
			ctx := t.Context()
			start := time.Unix(1000, 0)
			expired := start.Add(30 * time.Second)
			dgd := createTestDGD("graph", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				"worker": {ComponentType: consts.ComponentTypeWorker},
			})
			previousDCD := deadlineTestWorkerDCD(t, dgd, testOldWorkerHash, 1)
			previousDCD.Status.Component = &nvidiacomv1beta1.ComponentReplicaStatus{Replicas: 1, ReadyReplicas: new(int32(1))}
			if test.isRevert {
				previousDCD.Spec.Replicas = new(int32(0))
			}
			if test.removeWorkers {
				dgd.Spec.Components = []nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{{ComponentName: "frontend", ComponentType: consts.ComponentTypeFrontend}}
			}
			targetHash, err := dynamo.ComputeDGDWorkersSpecHash(dgd)
			require.NoError(t, err)
			activeHash := testOldWorkerHash
			if test.isRevert {
				activeHash = targetHash
			}
			dgd.Annotations = map[string]string{
				consts.AnnotationCurrentWorkerHashV2:                      activeHash,
				consts.KubeAnnotationRollingUpdateProgressDeadlineSeconds: "30",
			}
			dgd.Status.RollingUpdate = &nvidiacomv1beta1.RollingUpdateStatus{
				Phase: nvidiacomv1beta1.RollingUpdatePhaseInProgress, StartTime: &metav1.Time{Time: start},
			}
			objects := []runtime.Object{previousDCD}
			if test.targetReplicas != nil {
				target := deadlineTestWorkerDCD(t, dgd, targetHash, *test.targetReplicas)
				target.Status.Component = &nvidiacomv1beta1.ComponentReplicaStatus{ReadyReplicas: test.targetReplicas}
				objects = append(objects, target)
			}
			outer := createTestDGDReconcilerWithStatus(dgd, withObjects(objects...))
			key := client.ObjectKeyFromObject(dgd)

			t.Log("Reconcile through distinct program instances and persist the deadline failure across passes")
			for pass := range 3 {
				t.Logf("Verify failure remains terminal on pass %d", pass+1)
				require.NoError(t, outer.Get(ctx, key, dgd))
				previousPhase := rollingUpdatePhase(dgd.Status.RollingUpdate)
				program := outer.newComponentProgram()
				program.rollout.now = func() time.Time { return expired.Add(time.Duration(pass) * time.Minute) }
				result := newWorkloadProgramResult(dgd)
				requeue, err := program.reconcileWorkerRollout(ctx, dgd, &result.Status)
				require.NoError(t, err)
				assert.Zero(t, requeue)
				status := result.Status.RollingUpdate
				require.Equal(t, nvidiacomv1beta1.RollingUpdatePhaseFailed, status.Phase)
				assert.True(t, status.StartTime.Time.Equal(start))
				assert.True(t, status.EndTime.Time.Equal(expired))
				assert.Equal(t, activeHash, currentWorkerHashV2(dgd))
				failure := meta.FindStatusCondition(result.Status.Conditions, rollingUpdateDeadlineExceededCondition)
				require.NotNil(t, failure)
				assert.Contains(t, failure.Message, targetHash)
				program.recordRollingUpdateTransition(dgd, previousPhase, &result)
				if pass == 0 {
					require.Len(t, result.Events, 1)
					assert.Equal(t, "RollingUpdateFailed", result.Events[0].Reason)
				} else {
					assert.Empty(t, result.Events)
				}
				require.NoError(t, outer.persistWorkloadProgramResult(ctx, dgd, result))
			}

			if test.removeWorkers {
				t.Log("Allow the removal-only rollout to complete once its last old DCD is gone")
				require.NoError(t, outer.Delete(ctx, previousDCD))
				program := outer.newComponentProgram()
				program.rollout.now = func() time.Time { return expired.Add(3 * time.Minute) }
				result := newWorkloadProgramResult(dgd)
				_, err := program.reconcileWorkerRollout(ctx, dgd, &result.Status)
				require.NoError(t, err)
				assert.Equal(t, nvidiacomv1beta1.RollingUpdatePhaseCompleted, result.Status.RollingUpdate.Phase)
				assert.Equal(t, targetHash, currentWorkerHashV2(dgd))
				assert.Nil(t, meta.FindStatusCondition(result.Status.Conditions, rollingUpdateDeadlineExceededCondition))
			}
		})
	}
}

// deadlineTestWorkerDCD builds an observed generation for the test graph's worker.
// Both t and dgd must be non-nil.
func deadlineTestWorkerDCD(t *testing.T, dgd *nvidiacomv1beta1.DynamoGraphDeployment, hash string, replicas int32) *nvidiacomv1beta1.DynamoComponentDeployment {
	t.Helper()
	return createTestDCD(t, dgd, &nvidiacomv1alpha1.DynamoComponentDeployment{
		Name:      dynamo.GetDCDResourceName(dgd, "worker", hash),
		Namespace: dgd.Namespace,
		Labels: map[string]string{
			consts.KubeLabelDynamoGraphDeploymentName: dgd.Name,
			consts.KubeLabelDynamoWorkerHash:          hash,
		},
		Spec: nvidiacomv1alpha1.DynamoComponentDeploymentSpec{
			DynamoComponentDeploymentSharedSpec: nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: consts.ComponentTypeWorker,
				ServiceName:   "worker",
				Replicas:      &replicas,
			},
		},
	})
}

func TestReconcileRollingUpdate_HashMatchWithoutDrainRemainsInProgress(t *testing.T) {
	dgd := createTestDGD("test-dgd", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
		"worker": {ComponentType: consts.ComponentTypeWorker},
	})
	const hash = "1a2b3c4d" // opaque stored v1 generation hash
	// Hash matches current but phase is InProgress — stuck
	dgd.Annotations = map[string]string{
		consts.AnnotationCurrentWorkerHash:   hash,
		consts.AnnotationCurrentWorkerHashV2: betaDGDWorkersSpecHash(t, dgd),
	}
	dgd.Status.RollingUpdate = &nvidiacomv1beta1.RollingUpdateStatus{
		Phase: nvidiacomv1beta1.RollingUpdatePhaseInProgress,
	}

	r := createTestReconcilerWithStatus(dgd)
	_, err := r.reconcileRollingUpdate(context.Background(), dgd, &dgd.Status)
	require.NoError(t, err)
	// A parent hash match is not completion evidence without an observed target.
	assert.Equal(t, nvidiacomv1beta1.RollingUpdatePhaseInProgress, dgd.Status.RollingUpdate.Phase)
}

func TestReconcileRollingUpdate_NewRollingUpdate(t *testing.T) {
	newHash := "newhash1"
	dgd := createTestDGD("test-dgd", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
		"worker": {ComponentType: consts.ComponentTypeWorker},
	})
	dgd.Annotations = map[string]string{consts.AnnotationCurrentWorkerHashV2: "oldhash0"}
	dgd.Status.RollingUpdate = &nvidiacomv1beta1.RollingUpdateStatus{
		Phase: nvidiacomv1beta1.RollingUpdatePhaseCompleted,
	}

	// Create a DCD with the new hash that has ready replicas — stale annotation scenario
	newDCD := createTestDCD(t, dgd, &nvidiacomv1alpha1.DynamoComponentDeployment{
		Name:      "test-dgd-worker-" + newHash,
		Namespace: "default",
		Labels: map[string]string{
			consts.KubeLabelDynamoGraphDeploymentName: "test-dgd",
			consts.KubeLabelDynamoWorkerHash:          newHash,
		},
		Spec: nvidiacomv1alpha1.DynamoComponentDeploymentSpec{
			DynamoComponentDeploymentSharedSpec: nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: consts.ComponentTypeWorker,
				ServiceName:   "worker",
			},
		},
		Status: nvidiacomv1alpha1.DynamoComponentDeploymentStatus{
			Service: &nvidiacomv1alpha1.ServiceReplicaStatus{
				ReadyReplicas: new(int32(1)),
			},
		},
	})

	r := createTestReconcilerWithStatus(dgd, withObjects(newDCD))

	// When computed hash != current hash and no DCDs exist with computed hash, start rollout.
	_, err := r.reconcileRollingUpdate(context.Background(), dgd, &dgd.Status)
	require.NoError(t, err)
	// Should start a new rolling update (Pending) since computed hash DCDs don't exist
	assert.Equal(t, nvidiacomv1beta1.RollingUpdatePhasePending, dgd.Status.RollingUpdate.Phase)
}

func TestReconcileRollingUpdate_StaleAnnotationRequiresAllNewWorkersReady(t *testing.T) {
	dgd := createTestDGD("test-dgd", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
		"prefill": {ComponentType: consts.ComponentTypePrefill},
		"decode":  {ComponentType: consts.ComponentTypeDecode},
	})
	dgd.Annotations = map[string]string{consts.AnnotationCurrentWorkerHashV2: testOldWorkerHash}
	dgd.Status.RollingUpdate = &nvidiacomv1beta1.RollingUpdateStatus{
		Phase: nvidiacomv1beta1.RollingUpdatePhaseCompleted,
	}
	newHash := betaDGDWorkersSpecHash(t, dgd)
	require.NotEqual(t, testOldWorkerHash, newHash)

	newPrefillDCD := createTestDCD(t, dgd, &nvidiacomv1alpha1.DynamoComponentDeployment{
		Name:      dynamo.GetDCDResourceName(dgd, "prefill", newHash),
		Namespace: "default",
		Labels: map[string]string{
			consts.KubeLabelDynamoGraphDeploymentName: "test-dgd",
			consts.KubeLabelDynamoWorkerHash:          newHash,
		},
		Spec: nvidiacomv1alpha1.DynamoComponentDeploymentSpec{
			DynamoComponentDeploymentSharedSpec: nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: consts.ComponentTypePrefill,
				ServiceName:   "prefill",
			},
		},
		Status: nvidiacomv1alpha1.DynamoComponentDeploymentStatus{
			Service: &nvidiacomv1alpha1.ServiceReplicaStatus{
				ReadyReplicas: new(int32(1)),
			},
		},
	})
	r := createTestReconcilerWithStatus(dgd, withObjects(newPrefillDCD))

	_, err := r.reconcileRollingUpdate(context.Background(), dgd, &dgd.Status)
	require.NoError(t, err)

	assert.Equal(t, testOldWorkerHash, dgd.Annotations[consts.AnnotationCurrentWorkerHashV2])
	assert.Equal(t, nvidiacomv1beta1.RollingUpdatePhasePending, dgd.Status.RollingUpdate.Phase)
}

func TestReconcileRollingUpdate_StaleAnnotationUpdatesAfterAllNewWorkersReady(t *testing.T) {
	dgd := createTestDGD("test-dgd", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
		"prefill": {ComponentType: consts.ComponentTypePrefill},
		"decode":  {ComponentType: consts.ComponentTypeDecode},
	})
	dgd.Annotations = map[string]string{consts.AnnotationCurrentWorkerHashV2: testOldWorkerHash}
	dgd.Status.RollingUpdate = &nvidiacomv1beta1.RollingUpdateStatus{
		Phase: nvidiacomv1beta1.RollingUpdatePhaseCompleted,
	}
	newHash := betaDGDWorkersSpecHash(t, dgd)
	require.NotEqual(t, testOldWorkerHash, newHash)

	makeReadyDCD := func(componentName, componentType string) *nvidiacomv1beta1.DynamoComponentDeployment {
		return createTestDCD(t, dgd, &nvidiacomv1alpha1.DynamoComponentDeployment{
			Name:      dynamo.GetDCDResourceName(dgd, componentName, newHash),
			Namespace: "default",
			Labels: map[string]string{
				consts.KubeLabelDynamoGraphDeploymentName: "test-dgd",
				consts.KubeLabelDynamoWorkerHash:          newHash,
			},
			Spec: nvidiacomv1alpha1.DynamoComponentDeploymentSpec{
				DynamoComponentDeploymentSharedSpec: nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
					ComponentType: componentType,
					ServiceName:   componentName,
				},
			},
			Status: nvidiacomv1alpha1.DynamoComponentDeploymentStatus{
				Service: &nvidiacomv1alpha1.ServiceReplicaStatus{
					ReadyReplicas: new(int32(1)),
				},
			},
		})
	}
	r := createTestReconcilerWithStatus(
		dgd,
		withObjects(
			makeReadyDCD("prefill", consts.ComponentTypePrefill),
			makeReadyDCD("decode", consts.ComponentTypeDecode),
		),
	)

	_, err := r.reconcileRollingUpdate(context.Background(), dgd, &dgd.Status)
	require.NoError(t, err)

	assert.NotContains(t, dgd.Annotations, consts.AnnotationCurrentWorkerHash)
	assert.Equal(t, newHash, dgd.Annotations[consts.AnnotationCurrentWorkerHashV2])
	assert.Equal(t, nvidiacomv1beta1.RollingUpdatePhaseCompleted, dgd.Status.RollingUpdate.Phase)
}

func TestReconcileRollingUpdate_NonePhaseStartsRollout(t *testing.T) {
	dgd := createTestDGD("test-dgd", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
		"worker": {ComponentType: consts.ComponentTypeWorker},
	})
	dgd.Annotations = map[string]string{consts.AnnotationCurrentWorkerHashV2: "oldhash0"}
	dgd.Status.RollingUpdate = &nvidiacomv1beta1.RollingUpdateStatus{
		Phase: nvidiacomv1beta1.RollingUpdatePhaseNone,
	}

	r := createTestReconcilerWithStatus(dgd)
	_, err := r.reconcileRollingUpdate(context.Background(), dgd, &dgd.Status)
	require.NoError(t, err)
	assert.Equal(t, nvidiacomv1beta1.RollingUpdatePhasePending, dgd.Status.RollingUpdate.Phase)
	assert.NotNil(t, dgd.Status.RollingUpdate.StartTime)
	assert.Nil(t, dgd.Status.RollingUpdate.UpdatedComponents)
}

func TestReconcileRollingUpdate_InProgressAwaitsTargetDCDCacheObservation(t *testing.T) {
	// Hash annotations are parent-side receipts, not target-readiness evidence.
	// A resumed reconciliation must wait for the target DCD generation to exist
	// and report ready before it can enter completion.
	dgd := createTestDGD("test-dgd", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
		"prefill": {ComponentType: consts.ComponentTypePrefill},
		"decode":  {ComponentType: consts.ComponentTypeDecode},
	})
	const legacyHash = "1a2b3c4d" // opaque stored v1 generation hash
	v2Hash := betaDGDWorkersSpecHash(t, dgd)
	dgd.Annotations = map[string]string{
		consts.AnnotationCurrentWorkerHash:   legacyHash,
		consts.AnnotationCurrentWorkerHashV2: v2Hash,
	}
	dgd.Status.RollingUpdate = &nvidiacomv1beta1.RollingUpdateStatus{
		Phase: nvidiacomv1beta1.RollingUpdatePhaseInProgress,
	}

	r := createTestReconcilerWithStatus(dgd)
	_, err := r.reconcileRollingUpdate(context.Background(), dgd, &dgd.Status)
	require.NoError(t, err)

	assert.Equal(t, nvidiacomv1beta1.RollingUpdatePhaseInProgress, dgd.Status.RollingUpdate.Phase)
	assert.Nil(t, dgd.Status.RollingUpdate.EndTime)
	assert.Empty(t, dgd.Status.RollingUpdate.UpdatedComponents)
	assert.Equal(t, legacyHash, dgd.Annotations[consts.AnnotationCurrentWorkerHash])
	assert.Equal(t, v2Hash, dgd.Annotations[consts.AnnotationCurrentWorkerHashV2])
}

func TestBuildRollingUpdateContext(t *testing.T) {
	makeOldDCD := func(dgd *nvidiacomv1beta1.DynamoGraphDeployment, dgdName, serviceName, componentType, workerHash string, specReplicas, statusReplicas, availableReplicas int32) *nvidiacomv1beta1.DynamoComponentDeployment {
		if workerHash == "" {
			workerHash = testOldWorkerHash
		}
		return createTestDCD(t, dgd, &nvidiacomv1alpha1.DynamoComponentDeployment{
			Name:      dgdName + "-" + serviceName + "-" + workerHash[:8],
			Namespace: "default",
			Labels: map[string]string{
				consts.KubeLabelDynamoGraphDeploymentName: dgdName,
				consts.KubeLabelDynamoWorkerHash:          workerHash,
			},
			Spec: nvidiacomv1alpha1.DynamoComponentDeploymentSpec{
				DynamoComponentDeploymentSharedSpec: nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
					ComponentType: componentType,
					ServiceName:   serviceName,
					Replicas:      new(specReplicas),
				},
			},
			Status: nvidiacomv1alpha1.DynamoComponentDeploymentStatus{
				Service: &nvidiacomv1alpha1.ServiceReplicaStatus{
					Replicas:          statusReplicas,
					AvailableReplicas: new(availableReplicas),
				},
			},
		})
	}

	makeNewDCD := func(dgd *nvidiacomv1beta1.DynamoGraphDeployment, dgdName, serviceName, componentType, workerHash string, specReplicas, statusReplicas, availableReplicas int32) *nvidiacomv1beta1.DynamoComponentDeployment {
		return createTestDCD(t, dgd, &nvidiacomv1alpha1.DynamoComponentDeployment{
			Name:      dgdName + "-" + serviceName + "-" + workerHash[:8],
			Namespace: "default",
			Labels: map[string]string{
				consts.KubeLabelDynamoGraphDeploymentName: dgdName,
				consts.KubeLabelDynamoWorkerHash:          workerHash,
			},
			Spec: nvidiacomv1alpha1.DynamoComponentDeploymentSpec{
				DynamoComponentDeploymentSharedSpec: nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
					ComponentType: componentType,
					ServiceName:   serviceName,
					Replicas:      new(specReplicas),
				},
			},
			Status: nvidiacomv1alpha1.DynamoComponentDeploymentStatus{
				Service: &nvidiacomv1alpha1.ServiceReplicaStatus{
					Replicas:          statusReplicas,
					AvailableReplicas: new(availableReplicas),
				},
			},
		})
	}
	makeWorkerPod := func(name, dgdName, componentName, componentType, workerHash, selector string, phase corev1.PodPhase) *corev1.Pod {
		return &corev1.Pod{
			Name:      name,
			Namespace: "default",
			Labels: map[string]string{
				consts.KubeLabelDynamoGraphDeploymentName: dgdName,
				consts.KubeLabelDynamoComponent:           componentName,
				consts.KubeLabelDynamoComponentType:       componentType,
				consts.KubeLabelDynamoWorkerHash:          workerHash,
				consts.KubeLabelDynamoSelector:            selector,
			},
			Status: corev1.PodStatus{Phase: phase},
		}
	}
	makeDefaultReplicaOldDCD := func(dgd *nvidiacomv1beta1.DynamoGraphDeployment, dgdName, serviceName, componentType, workerHash string, statusReplicas, availableReplicas int32) *nvidiacomv1beta1.DynamoComponentDeployment {
		dcd := makeOldDCD(dgd, dgdName, serviceName, componentType, workerHash, 1, statusReplicas, availableReplicas)
		dcd.Spec.Replicas = nil
		return dcd
	}

	tests := []struct {
		name                           string
		services                       map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec
		dgdSpecAnnotations             map[string]string
		preserveAlphaComponentMetadata bool
		oldDCDs                        func(dgd *nvidiacomv1beta1.DynamoGraphDeployment, newHash string) []runtime.Object
		newDCDs                        func(dgd *nvidiacomv1beta1.DynamoGraphDeployment, newHash string) []runtime.Object
		pods                           func(newHash string) []runtime.Object
		expectedOld                    map[string]int32
		expectedNew                    map[string]int32
		expectedOldDCDSpec             map[string]int32
		expectedOldDCDTargets          map[string]int32
	}{
		{
			name: "normal rollout start - all old healthy, no new pods yet",
			// desired=10, maxSurge=0, maxUnavailable=2
			// old: spec=10, available=10, actual=10 | new: spec=0, available=0, actual=0
			services: map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				"worker": {
					ComponentType: consts.ComponentTypeWorker,
					Replicas:      new(int32(10)),
					Annotations: map[string]string{
						KubeAnnotationDeploymentRollingUpdateMaxSurge:       "0",
						KubeAnnotationDeploymentRollingUpdateMaxUnavailable: "2",
					},
				},
			},
			oldDCDs: func(dgd *nvidiacomv1beta1.DynamoGraphDeployment, _ string) []runtime.Object {
				return []runtime.Object{
					makeOldDCD(dgd, "test-dgd", "worker", consts.ComponentTypeWorker, "", 10, 10, 10),
				}
			},
			newDCDs:     func(_ *nvidiacomv1beta1.DynamoGraphDeployment, _ string) []runtime.Object { return nil },
			expectedOld: map[string]int32{"worker": 8},
			expectedNew: map[string]int32{"worker": 0}, // can't surge yet, need to wait for old replicas to be terminated
		},
		{
			name: "default old replica counts as one for maxUnavailable zero",
			services: map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				"worker": {
					ComponentType: consts.ComponentTypeWorker,
					Annotations: map[string]string{
						KubeAnnotationDeploymentRollingUpdateMaxSurge:       "1",
						KubeAnnotationDeploymentRollingUpdateMaxUnavailable: "0",
					},
				},
			},
			oldDCDs: func(dgd *nvidiacomv1beta1.DynamoGraphDeployment, _ string) []runtime.Object {
				return []runtime.Object{
					makeDefaultReplicaOldDCD(dgd, "test-dgd", "worker", consts.ComponentTypeWorker, "", 1, 1),
				}
			},
			newDCDs:     func(_ *nvidiacomv1beta1.DynamoGraphDeployment, _ string) []runtime.Object { return nil },
			expectedOld: map[string]int32{"worker": 1},
			expectedNew: map[string]int32{"worker": 1},
		},
		{
			name: "surge budget uses spec not actual",
			// desired=10, maxSurge=0, maxUnavailable=2
			// old: spec=8, available=8, actual=9 | new: spec=0, available=0, actual=0
			// Surge budget = 10+0-oldSpec(8)-newSpec(0) = 2 (actual is irrelevant for surge)
			services: map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				"worker": {
					ComponentType: consts.ComponentTypeWorker,
					Replicas:      new(int32(10)),
					Annotations: map[string]string{
						KubeAnnotationDeploymentRollingUpdateMaxSurge:       "0",
						KubeAnnotationDeploymentRollingUpdateMaxUnavailable: "2",
					},
				},
			},
			oldDCDs: func(dgd *nvidiacomv1beta1.DynamoGraphDeployment, _ string) []runtime.Object {
				return []runtime.Object{
					makeOldDCD(dgd, "test-dgd", "worker", consts.ComponentTypeWorker, "", 8, 9, 8),
				}
			},
			newDCDs:     func(_ *nvidiacomv1beta1.DynamoGraphDeployment, _ string) []runtime.Object { return nil },
			expectedOld: map[string]int32{"worker": 8},
			expectedNew: map[string]int32{"worker": 2}, // budget from Spec: 10+0-8-0=2
		},
		{
			name: "old fleet degraded - should protect healthy old pods",
			// desired=10, maxSurge=3, maxUnavailable=2
			// old: spec=8, available=4, actual=8 | new: spec=3, available=3, actual=3
			services: map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				"worker": {
					ComponentType: consts.ComponentTypeWorker,
					Replicas:      new(int32(10)),
					// Default annotations: 25% surge, 25% unavailable
				},
			},
			oldDCDs: func(dgd *nvidiacomv1beta1.DynamoGraphDeployment, _ string) []runtime.Object {
				return []runtime.Object{
					makeOldDCD(dgd, "test-dgd", "worker", consts.ComponentTypeWorker, "", 8, 8, 4),
				}
			},
			newDCDs: func(dgd *nvidiacomv1beta1.DynamoGraphDeployment, newHash string) []runtime.Object {
				return []runtime.Object{
					makeNewDCD(dgd, "test-dgd", "worker", consts.ComponentTypeWorker, newHash, 3, 3, 3),
				}
			},
			expectedOld: map[string]int32{"worker": 5},
			expectedNew: map[string]int32{"worker": 5},
		},
		{
			name: "some unhealthy old pods - cleanup frees resources",
			// desired=10, maxSurge=3, maxUnavailable=2
			// old: spec=10, available=6, actual=10 | new: spec=0, available=0, actual=0
			services: map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				"worker": {
					ComponentType: consts.ComponentTypeWorker,
					Replicas:      new(int32(10)),
				},
			},
			oldDCDs: func(dgd *nvidiacomv1beta1.DynamoGraphDeployment, _ string) []runtime.Object {
				return []runtime.Object{
					makeOldDCD(dgd, "test-dgd", "worker", consts.ComponentTypeWorker, "", 10, 10, 6),
				}
			},
			newDCDs:     func(_ *nvidiacomv1beta1.DynamoGraphDeployment, _ string) []runtime.Object { return nil },
			expectedOld: map[string]int32{"worker": 8},
			expectedNew: map[string]int32{"worker": 3},
		},
		{
			name: "terminating pods - surge uses spec, scheduler enforces resources",
			// desired=10, maxSurge=3, maxUnavailable=2
			// old: spec=5, available=5, actual=8 (3 Terminating, still holding GPUs)
			// new: spec=5, available=5, actual=5
			// Surge budget uses Spec: 10+3-5-5=3, newTarget=min(10,5+3)=8
			// Scheduler prevents new pods from scheduling until GPUs are freed.
			services: map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				"worker": {
					ComponentType: consts.ComponentTypeWorker,
					Replicas:      new(int32(10)),
				},
			},
			oldDCDs: func(dgd *nvidiacomv1beta1.DynamoGraphDeployment, _ string) []runtime.Object {
				return []runtime.Object{
					makeOldDCD(dgd, "test-dgd", "worker", consts.ComponentTypeWorker, "", 5, 8, 5),
				}
			},
			newDCDs: func(dgd *nvidiacomv1beta1.DynamoGraphDeployment, newHash string) []runtime.Object {
				return []runtime.Object{
					makeNewDCD(dgd, "test-dgd", "worker", consts.ComponentTypeWorker, newHash, 5, 5, 5),
				}
			},
			expectedOld: map[string]int32{"worker": 3},
			expectedNew: map[string]int32{"worker": 8},
		},
		{
			name: "multi-service independence - prefill done, decode mid-rollout",
			// prefill: desired=4, maxSurge=1, maxUnavailable=1
			//   old: spec=0, available=0, actual=0 | new: spec=4, available=4, actual=4
			// decode: desired=8, maxSurge=2, maxUnavailable=2
			//   old: spec=6, available=6, actual=6 | new: spec=2, available=0, actual=2
			services: map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				"prefill": {
					ComponentType: consts.ComponentTypePrefill,
					Replicas:      new(int32(4)),
				},
				"decode": {
					ComponentType: consts.ComponentTypeDecode,
					Replicas:      new(int32(8)),
				},
			},
			oldDCDs: func(dgd *nvidiacomv1beta1.DynamoGraphDeployment, _ string) []runtime.Object {
				return []runtime.Object{
					makeOldDCD(dgd, "test-dgd", "prefill", consts.ComponentTypePrefill, "", 0, 0, 0),
					makeOldDCD(dgd, "test-dgd", "decode", consts.ComponentTypeDecode, "", 6, 6, 6),
				}
			},
			newDCDs: func(dgd *nvidiacomv1beta1.DynamoGraphDeployment, newHash string) []runtime.Object {
				return []runtime.Object{
					makeNewDCD(dgd, "test-dgd", "prefill", consts.ComponentTypePrefill, newHash, 4, 4, 4),
					makeNewDCD(dgd, "test-dgd", "decode", consts.ComponentTypeDecode, newHash, 2, 2, 0),
				}
			},
			expectedOld: map[string]int32{"prefill": 0, "decode": 6},
			expectedNew: map[string]int32{"prefill": 4, "decode": 4},
		},
		{
			name: "new pods unavailable - hold old until new becomes Ready",
			// desired=10, maxSurge=3, maxUnavailable=2
			// old: spec=10, available=6, actual=10 | new: spec=4, available=0, actual=4
			services: map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				"worker": {
					ComponentType: consts.ComponentTypeWorker,
					Replicas:      new(int32(10)),
				},
			},
			oldDCDs: func(dgd *nvidiacomv1beta1.DynamoGraphDeployment, _ string) []runtime.Object {
				return []runtime.Object{
					makeOldDCD(dgd, "test-dgd", "worker", consts.ComponentTypeWorker, "", 10, 10, 6),
				}
			},
			newDCDs: func(dgd *nvidiacomv1beta1.DynamoGraphDeployment, newHash string) []runtime.Object {
				return []runtime.Object{
					makeNewDCD(dgd, "test-dgd", "worker", consts.ComponentTypeWorker, newHash, 4, 4, 0),
				}
			},
			expectedOld: map[string]int32{"worker": 8}, // newUnavailable shrinks scale-down budget; hold unhealthy old
			expectedNew: map[string]int32{"worker": 4}, // no surge: actual already at desired+maxSurge-1
		},
		{
			name: "multiple old generations - aggregate state across hashes",
			// desired=10, maxSurge=3, maxUnavailable=2
			// old (2 gens, 4+4): spec=8, available=8, actual=8 | new: spec=2, available=2, actual=2
			services: map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				"worker": {
					ComponentType: consts.ComponentTypeWorker,
					Replicas:      new(int32(10)),
				},
			},
			oldDCDs: func(dgd *nvidiacomv1beta1.DynamoGraphDeployment, _ string) []runtime.Object {
				return []runtime.Object{
					makeOldDCD(dgd, "test-dgd", "worker", consts.ComponentTypeWorker, "oldhash0", 4, 4, 4),
					makeOldDCD(dgd, "test-dgd", "worker", consts.ComponentTypeWorker, testOldWorkerHash, 4, 4, 4),
				}
			},
			newDCDs: func(dgd *nvidiacomv1beta1.DynamoGraphDeployment, newHash string) []runtime.Object {
				return []runtime.Object{
					makeNewDCD(dgd, "test-dgd", "worker", consts.ComponentTypeWorker, newHash, 2, 2, 2),
				}
			},
			expectedOld: map[string]int32{"worker": 6}, // aggregated across both old gens
			expectedNew: map[string]int32{"worker": 5},
		},
		{
			name: "recreate drains old generation before starting new generation",
			services: map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				"worker": {
					ComponentType: consts.ComponentTypeWorker,
					Replicas:      new(int32(3)),
					Annotations: map[string]string{
						KubeAnnotationDeploymentStrategy:                    string(common.DeploymentStrategyRecreate),
						KubeAnnotationDeploymentRollingUpdateMaxSurge:       "100%",
						KubeAnnotationDeploymentRollingUpdateMaxUnavailable: "0",
					},
				},
			},
			oldDCDs: func(dgd *nvidiacomv1beta1.DynamoGraphDeployment, _ string) []runtime.Object {
				return []runtime.Object{
					makeOldDCD(dgd, "test-dgd", "worker", consts.ComponentTypeWorker, "", 3, 3, 3),
				}
			},
			newDCDs: func(dgd *nvidiacomv1beta1.DynamoGraphDeployment, newHash string) []runtime.Object {
				return []runtime.Object{
					makeNewDCD(dgd, "test-dgd", "worker", consts.ComponentTypeWorker, newHash, 2, 2, 2),
				}
			},
			expectedOld: map[string]int32{"worker": 0},
			expectedNew: map[string]int32{"worker": 0},
		},
		{
			name: "recreate starts new generation after old generation reaches zero",
			services: map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				"worker": {
					ComponentType: consts.ComponentTypeWorker,
					Replicas:      new(int32(3)),
					Annotations: map[string]string{
						KubeAnnotationDeploymentStrategy: string(common.DeploymentStrategyRecreate),
					},
				},
			},
			oldDCDs: func(dgd *nvidiacomv1beta1.DynamoGraphDeployment, _ string) []runtime.Object {
				return []runtime.Object{
					makeOldDCD(dgd, "test-dgd", "worker", consts.ComponentTypeWorker, "", 0, 0, 0),
				}
			},
			newDCDs:     func(_ *nvidiacomv1beta1.DynamoGraphDeployment, _ string) []runtime.Object { return nil },
			expectedOld: map[string]int32{"worker": 0},
			expectedNew: map[string]int32{"worker": 3},
		},
		{
			name: "recreate preserves replacement replicas while old deletion advances generation",
			services: map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				"worker": {
					ComponentType: consts.ComponentTypeWorker,
					Replicas:      new(int32(3)),
					Annotations: map[string]string{
						KubeAnnotationDeploymentStrategy: string(common.DeploymentStrategyRecreate),
					},
				},
			},
			oldDCDs: func(dgd *nvidiacomv1beta1.DynamoGraphDeployment, _ string) []runtime.Object {
				oldDCD := makeOldDCD(dgd, "test-dgd", "worker", consts.ComponentTypeWorker, "", 0, 0, 0)
				oldDCD.Generation = 3
				oldDCD.Status.ObservedGeneration = 2
				oldDCD.DeletionTimestamp = new(metav1.Now())
				oldDCD.Finalizers = []string{"test.example/hold-deletion"}
				return []runtime.Object{oldDCD}
			},
			newDCDs: func(dgd *nvidiacomv1beta1.DynamoGraphDeployment, newHash string) []runtime.Object {
				return []runtime.Object{
					makeNewDCD(dgd, "test-dgd", "worker", consts.ComponentTypeWorker, newHash, 3, 3, 3),
				}
			},
			expectedOld: map[string]int32{"worker": 0},
			expectedNew: map[string]int32{"worker": 3},
		},
		{
			name: "recreate waits for terminating old pod after DCD reaches zero",
			services: map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				"worker": {
					ComponentType: consts.ComponentTypeWorker,
					Replicas:      new(int32(3)),
					Annotations: map[string]string{
						KubeAnnotationDeploymentStrategy: string(common.DeploymentStrategyRecreate),
					},
				},
			},
			oldDCDs: func(dgd *nvidiacomv1beta1.DynamoGraphDeployment, _ string) []runtime.Object {
				return []runtime.Object{
					makeOldDCD(dgd, "test-dgd", "worker", consts.ComponentTypeWorker, "", 0, 0, 0),
				}
			},
			pods: func(_ string) []runtime.Object {
				pod := makeWorkerPod(
					"terminating-old-worker",
					"test-dgd",
					"worker",
					consts.ComponentTypeWorker,
					testOldWorkerHash,
					"test-dgd-worker-"+testOldWorkerHash[:8],
					corev1.PodRunning,
				)
				pod.DeletionTimestamp = new(metav1.Now())
				pod.Finalizers = []string{"test.example/finalizer"}
				return []runtime.Object{pod}
			},
			newDCDs:     func(_ *nvidiacomv1beta1.DynamoGraphDeployment, _ string) []runtime.Object { return nil },
			expectedOld: map[string]int32{"worker": 0},
			expectedNew: map[string]int32{"worker": 0},
		},
		{
			name: "recreate inherited from DGD spec annotations drains old generation",
			services: map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				"worker": {
					ComponentType: consts.ComponentTypeWorker,
					Replicas:      new(int32(3)),
				},
			},
			dgdSpecAnnotations: map[string]string{
				KubeAnnotationDeploymentStrategy: string(common.DeploymentStrategyRecreate),
			},
			oldDCDs: func(dgd *nvidiacomv1beta1.DynamoGraphDeployment, _ string) []runtime.Object {
				return []runtime.Object{
					makeOldDCD(dgd, "test-dgd", "worker", consts.ComponentTypeWorker, "", 3, 3, 3),
				}
			},
			newDCDs:     func(_ *nvidiacomv1beta1.DynamoGraphDeployment, _ string) []runtime.Object { return nil },
			expectedOld: map[string]int32{"worker": 0},
			expectedNew: map[string]int32{"worker": 0},
		},
		{
			name: "recreate preserved from v1alpha1 component annotations drains old generation",
			services: map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				"worker": {
					ComponentType: consts.ComponentTypeWorker,
					Replicas:      new(int32(3)),
					Annotations: map[string]string{
						KubeAnnotationDeploymentStrategy: string(common.DeploymentStrategyRecreate),
					},
				},
			},
			preserveAlphaComponentMetadata: true,
			oldDCDs: func(dgd *nvidiacomv1beta1.DynamoGraphDeployment, _ string) []runtime.Object {
				return []runtime.Object{
					makeOldDCD(dgd, "test-dgd", "worker", consts.ComponentTypeWorker, "", 3, 3, 3),
				}
			},
			newDCDs:     func(_ *nvidiacomv1beta1.DynamoGraphDeployment, _ string) []runtime.Object { return nil },
			expectedOld: map[string]int32{"worker": 0},
			expectedNew: map[string]int32{"worker": 0},
		},
		{
			name: "recreate and rolling update components progress independently",
			services: map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				"prefill": {
					ComponentType: consts.ComponentTypePrefill,
					Replicas:      new(int32(2)),
					Annotations: map[string]string{
						KubeAnnotationDeploymentStrategy: string(common.DeploymentStrategyRecreate),
					},
				},
				"decode": {
					ComponentType: consts.ComponentTypeDecode,
					Replicas:      new(int32(4)),
				},
			},
			oldDCDs: func(dgd *nvidiacomv1beta1.DynamoGraphDeployment, _ string) []runtime.Object {
				return []runtime.Object{
					makeOldDCD(dgd, "test-dgd", "prefill", consts.ComponentTypePrefill, "", 2, 2, 2),
					makeOldDCD(dgd, "test-dgd", "decode", consts.ComponentTypeDecode, "", 4, 4, 4),
				}
			},
			newDCDs:     func(_ *nvidiacomv1beta1.DynamoGraphDeployment, _ string) []runtime.Object { return nil },
			expectedOld: map[string]int32{"prefill": 0, "decode": 3},
			expectedNew: map[string]int32{"prefill": 0, "decode": 1},
		},
		{
			name: "disagg - new prefill available, new decode unschedulable - keep old prefill",
			// prefill and decode: desired=1, maxSurge=1, maxUnavailable=0; old: spec=1, available=1
			// new prefill: spec=1, available=1 | new decode: spec=1, available=0 (Pending)
			services: map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				"prefill": {ComponentType: consts.ComponentTypePrefill, Replicas: new(int32(1))},
				"decode":  {ComponentType: consts.ComponentTypeDecode, Replicas: new(int32(1))},
			},
			oldDCDs: func(dgd *nvidiacomv1beta1.DynamoGraphDeployment, _ string) []runtime.Object {
				return []runtime.Object{
					makeOldDCD(dgd, "test-dgd", "prefill", consts.ComponentTypePrefill, "", 1, 1, 1),
					makeOldDCD(dgd, "test-dgd", "decode", consts.ComponentTypeDecode, "", 1, 1, 1),
				}
			},
			newDCDs: func(dgd *nvidiacomv1beta1.DynamoGraphDeployment, newHash string) []runtime.Object {
				return []runtime.Object{
					makeNewDCD(dgd, "test-dgd", "prefill", consts.ComponentTypePrefill, newHash, 1, 1, 1),
					makeNewDCD(dgd, "test-dgd", "decode", consts.ComponentTypeDecode, newHash, 1, 1, 0),
				}
			},
			expectedOld:        map[string]int32{"prefill": 1, "decode": 1},
			expectedNew:        map[string]int32{"prefill": 1, "decode": 1},
			expectedOldDCDSpec: map[string]int32{"prefill": 1, "decode": 1},
		},
		{
			name: "disagg - unmatched old hashes cannot serve - retire old prefill",
			services: map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				"prefill": {ComponentType: consts.ComponentTypePrefill, Replicas: new(int32(1))},
				"decode":  {ComponentType: consts.ComponentTypeDecode, Replicas: new(int32(1))},
			},
			oldDCDs: func(dgd *nvidiacomv1beta1.DynamoGraphDeployment, _ string) []runtime.Object {
				return []runtime.Object{
					makeOldDCD(dgd, "test-dgd", "prefill", consts.ComponentTypePrefill, "oldhash0", 0, 0, 0),
					makeOldDCD(dgd, "test-dgd", "decode", consts.ComponentTypeDecode, "oldhash0", 1, 1, 1),
					makeOldDCD(dgd, "test-dgd", "prefill", consts.ComponentTypePrefill, testOldWorkerHash, 1, 1, 1),
				}
			},
			newDCDs: func(dgd *nvidiacomv1beta1.DynamoGraphDeployment, newHash string) []runtime.Object {
				return []runtime.Object{
					makeNewDCD(dgd, "test-dgd", "prefill", consts.ComponentTypePrefill, newHash, 1, 1, 1),
					makeNewDCD(dgd, "test-dgd", "decode", consts.ComponentTypeDecode, newHash, 1, 1, 0),
				}
			},
			expectedOld: map[string]int32{"prefill": 0, "decode": 1},
			expectedNew: map[string]int32{"prefill": 1, "decode": 1},
			expectedOldDCDTargets: map[string]int32{
				"test-dgd-prefill-oldhash0": 0,
				"test-dgd-decode-oldhash0":  1,
				"test-dgd-prefill-oldhash1": 0,
			},
		},
		{
			name: "disagg - complete old hash with an incomplete hash - keep old prefill",
			services: map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				"prefill": {ComponentType: consts.ComponentTypePrefill, Replicas: new(int32(1))},
				"decode":  {ComponentType: consts.ComponentTypeDecode, Replicas: new(int32(1))},
			},
			oldDCDs: func(dgd *nvidiacomv1beta1.DynamoGraphDeployment, _ string) []runtime.Object {
				return []runtime.Object{
					makeOldDCD(dgd, "test-dgd", "prefill", consts.ComponentTypePrefill, "oldhash0", 0, 0, 0),
					makeOldDCD(dgd, "test-dgd", "decode", consts.ComponentTypeDecode, "oldhash0", 0, 0, 0),
					makeOldDCD(dgd, "test-dgd", "prefill", consts.ComponentTypePrefill, testOldWorkerHash, 1, 1, 1),
					makeOldDCD(dgd, "test-dgd", "decode", consts.ComponentTypeDecode, testOldWorkerHash, 1, 1, 1),
				}
			},
			newDCDs: func(dgd *nvidiacomv1beta1.DynamoGraphDeployment, newHash string) []runtime.Object {
				return []runtime.Object{
					makeNewDCD(dgd, "test-dgd", "prefill", consts.ComponentTypePrefill, newHash, 1, 1, 1),
					makeNewDCD(dgd, "test-dgd", "decode", consts.ComponentTypeDecode, newHash, 1, 1, 0),
				}
			},
			expectedOld:        map[string]int32{"prefill": 1, "decode": 1},
			expectedNew:        map[string]int32{"prefill": 1, "decode": 1},
			expectedOldDCDSpec: map[string]int32{"prefill": 1, "decode": 1},
		},
		{
			name: "disagg - recreate prefill drained, new prefill pending - retire old decode",
			// prefill: Recreate, old drained to 0 | decode: desired=1, maxSurge=1, maxUnavailable=0
			// new prefill: spec=1, available=0 (Pending) | decode: old and new available=1
			services: map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				"prefill": {
					ComponentType: consts.ComponentTypePrefill,
					Replicas:      new(int32(1)),
					Annotations: map[string]string{
						KubeAnnotationDeploymentStrategy: string(common.DeploymentStrategyRecreate),
					},
				},
				"decode": {ComponentType: consts.ComponentTypeDecode, Replicas: new(int32(1))},
			},
			oldDCDs: func(dgd *nvidiacomv1beta1.DynamoGraphDeployment, _ string) []runtime.Object {
				return []runtime.Object{
					makeOldDCD(dgd, "test-dgd", "prefill", consts.ComponentTypePrefill, "", 0, 0, 0),
					makeOldDCD(dgd, "test-dgd", "decode", consts.ComponentTypeDecode, "", 1, 1, 1),
				}
			},
			newDCDs: func(dgd *nvidiacomv1beta1.DynamoGraphDeployment, newHash string) []runtime.Object {
				return []runtime.Object{
					makeNewDCD(dgd, "test-dgd", "prefill", consts.ComponentTypePrefill, newHash, 1, 1, 0),
					makeNewDCD(dgd, "test-dgd", "decode", consts.ComponentTypeDecode, newHash, 1, 1, 1),
				}
			},
			expectedOld:        map[string]int32{"prefill": 0, "decode": 0},
			expectedNew:        map[string]int32{"prefill": 1, "decode": 1},
			expectedOldDCDSpec: map[string]int32{"prefill": 0, "decode": 0},
		},
		{
			name: "disagg - retire stalled hash before the serving oldest hash",
			services: map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				"prefill": {ComponentType: consts.ComponentTypePrefill, Replicas: new(int32(1))},
				"decode":  {ComponentType: consts.ComponentTypeDecode, Replicas: new(int32(1))},
			},
			oldDCDs: func(dgd *nvidiacomv1beta1.DynamoGraphDeployment, _ string) []runtime.Object {
				prefillA := makeOldDCD(dgd, "test-dgd", "prefill", consts.ComponentTypePrefill, "oldhash0", 1, 1, 1)
				decodeA := makeOldDCD(dgd, "test-dgd", "decode", consts.ComponentTypeDecode, "oldhash0", 1, 1, 1)
				prefillB := makeOldDCD(dgd, "test-dgd", "prefill", consts.ComponentTypePrefill, "oldhash1", 1, 1, 1)
				decodeB := makeOldDCD(dgd, "test-dgd", "decode", consts.ComponentTypeDecode, "oldhash1", 1, 1, 0)
				prefillA.CreationTimestamp = metav1.NewTime(time.Unix(1, 0))
				decodeA.CreationTimestamp = prefillA.CreationTimestamp
				prefillB.CreationTimestamp = metav1.NewTime(time.Unix(2, 0))
				decodeB.CreationTimestamp = prefillB.CreationTimestamp
				return []runtime.Object{prefillA, decodeA, prefillB, decodeB}
			},
			expectedOld: map[string]int32{"prefill": 1, "decode": 1},
			expectedNew: map[string]int32{"prefill": 0, "decode": 0},
			expectedOldDCDTargets: map[string]int32{
				"test-dgd-prefill-oldhash0": 1,
				"test-dgd-decode-oldhash0":  1,
				"test-dgd-prefill-oldhash1": 0,
				"test-dgd-decode-oldhash1":  0,
			},
		},
		{
			name: "disagg - restarting complete old hash survives an incomplete healthy hash",
			services: map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				"prefill": {ComponentType: consts.ComponentTypePrefill, Replicas: new(int32(1))},
				"decode":  {ComponentType: consts.ComponentTypeDecode, Replicas: new(int32(1))},
			},
			oldDCDs: func(dgd *nvidiacomv1beta1.DynamoGraphDeployment, _ string) []runtime.Object {
				prefillA := makeOldDCD(dgd, "test-dgd", "prefill", consts.ComponentTypePrefill, "oldhash0", 1, 1, 1)
				decodeA := makeOldDCD(dgd, "test-dgd", "decode", consts.ComponentTypeDecode, "oldhash0", 1, 1, 0)
				decodeB := makeOldDCD(dgd, "test-dgd", "decode", consts.ComponentTypeDecode, "oldhash1", 1, 1, 1)
				prefillA.CreationTimestamp = metav1.NewTime(time.Unix(1, 0))
				decodeA.CreationTimestamp = prefillA.CreationTimestamp
				decodeB.CreationTimestamp = metav1.NewTime(time.Unix(2, 0))
				return []runtime.Object{prefillA, decodeA, decodeB}
			},
			newDCDs: func(dgd *nvidiacomv1beta1.DynamoGraphDeployment, newHash string) []runtime.Object {
				return []runtime.Object{
					makeNewDCD(dgd, "test-dgd", "prefill", consts.ComponentTypePrefill, newHash, 1, 1, 1),
					makeNewDCD(dgd, "test-dgd", "decode", consts.ComponentTypeDecode, newHash, 1, 1, 0),
				}
			},
			expectedOld: map[string]int32{"prefill": 1, "decode": 1},
			expectedNew: map[string]int32{"prefill": 1, "decode": 1},
			expectedOldDCDTargets: map[string]int32{
				"test-dgd-prefill-oldhash0": 1,
				"test-dgd-decode-oldhash0":  1,
				"test-dgd-decode-oldhash1":  0,
			},
		},
		{
			name: "disagg - restarting old decode keeps old prefill",
			services: map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				"prefill": {ComponentType: consts.ComponentTypePrefill, Replicas: new(int32(1))},
				"decode":  {ComponentType: consts.ComponentTypeDecode, Replicas: new(int32(1))},
			},
			oldDCDs: func(dgd *nvidiacomv1beta1.DynamoGraphDeployment, _ string) []runtime.Object {
				return []runtime.Object{
					makeOldDCD(dgd, "test-dgd", "prefill", consts.ComponentTypePrefill, "", 1, 1, 1),
					makeOldDCD(dgd, "test-dgd", "decode", consts.ComponentTypeDecode, "", 1, 1, 0),
				}
			},
			newDCDs: func(dgd *nvidiacomv1beta1.DynamoGraphDeployment, newHash string) []runtime.Object {
				return []runtime.Object{
					makeNewDCD(dgd, "test-dgd", "prefill", consts.ComponentTypePrefill, newHash, 1, 1, 1),
					makeNewDCD(dgd, "test-dgd", "decode", consts.ComponentTypeDecode, newHash, 1, 1, 0),
				}
			},
			expectedOld:        map[string]int32{"prefill": 1, "decode": 1},
			expectedNew:        map[string]int32{"prefill": 1, "decode": 1},
			expectedOldDCDSpec: map[string]int32{"prefill": 1, "decode": 1},
		},
		{
			name: "disagg - added worker does not change old required roles",
			services: map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				"prefill": {ComponentType: consts.ComponentTypePrefill, Replicas: new(int32(1))},
				"decode":  {ComponentType: consts.ComponentTypeDecode, Replicas: new(int32(1))},
				"encode":  {ComponentType: consts.ComponentTypeWorker, Replicas: new(int32(1))},
			},
			oldDCDs: func(dgd *nvidiacomv1beta1.DynamoGraphDeployment, _ string) []runtime.Object {
				return []runtime.Object{
					makeOldDCD(dgd, "test-dgd", "prefill", consts.ComponentTypePrefill, "", 1, 1, 1),
					makeOldDCD(dgd, "test-dgd", "decode", consts.ComponentTypeDecode, "", 1, 1, 1),
				}
			},
			newDCDs: func(dgd *nvidiacomv1beta1.DynamoGraphDeployment, newHash string) []runtime.Object {
				return []runtime.Object{
					makeNewDCD(dgd, "test-dgd", "prefill", consts.ComponentTypePrefill, newHash, 1, 1, 1),
					makeNewDCD(dgd, "test-dgd", "decode", consts.ComponentTypeDecode, newHash, 1, 1, 0),
					makeNewDCD(dgd, "test-dgd", "encode", consts.ComponentTypeWorker, newHash, 1, 1, 1),
				}
			},
			expectedOld:        map[string]int32{"prefill": 1, "decode": 1},
			expectedNew:        map[string]int32{"prefill": 1, "decode": 1},
			expectedOldDCDSpec: map[string]int32{"prefill": 1, "decode": 1},
		},
		{
			name: "disagg - zero replica worker does not prevent hold",
			services: map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				"prefill":  {ComponentType: consts.ComponentTypePrefill, Replicas: new(int32(1))},
				"decode":   {ComponentType: consts.ComponentTypeDecode, Replicas: new(int32(1))},
				"disabled": {ComponentType: consts.ComponentTypeWorker, Replicas: new(int32(0))},
			},
			oldDCDs: func(dgd *nvidiacomv1beta1.DynamoGraphDeployment, _ string) []runtime.Object {
				return []runtime.Object{
					makeOldDCD(dgd, "test-dgd", "prefill", consts.ComponentTypePrefill, "", 1, 1, 1),
					makeOldDCD(dgd, "test-dgd", "decode", consts.ComponentTypeDecode, "", 1, 1, 1),
					makeOldDCD(dgd, "test-dgd", "disabled", consts.ComponentTypeWorker, "", 0, 0, 0),
				}
			},
			newDCDs: func(dgd *nvidiacomv1beta1.DynamoGraphDeployment, newHash string) []runtime.Object {
				return []runtime.Object{
					makeNewDCD(dgd, "test-dgd", "prefill", consts.ComponentTypePrefill, newHash, 1, 1, 1),
					makeNewDCD(dgd, "test-dgd", "decode", consts.ComponentTypeDecode, newHash, 1, 1, 0),
					makeNewDCD(dgd, "test-dgd", "disabled", consts.ComponentTypeWorker, newHash, 0, 0, 0),
				}
			},
			expectedOld:        map[string]int32{"prefill": 1, "decode": 1, "disabled": 0},
			expectedNew:        map[string]int32{"prefill": 1, "decode": 1, "disabled": 0},
			expectedOldDCDSpec: map[string]int32{"prefill": 1, "decode": 1, "disabled": 0},
		},
		{
			name: "aggregated - two worker components hold the old generation",
			services: map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				"wa": {ComponentType: consts.ComponentTypeWorker, Replicas: new(int32(1))},
				"wb": {ComponentType: consts.ComponentTypeWorker, Replicas: new(int32(1))},
			},
			oldDCDs: func(dgd *nvidiacomv1beta1.DynamoGraphDeployment, _ string) []runtime.Object {
				return []runtime.Object{
					makeOldDCD(dgd, "test-dgd", "wa", consts.ComponentTypeWorker, "", 1, 1, 1),
					makeOldDCD(dgd, "test-dgd", "wb", consts.ComponentTypeWorker, "", 1, 1, 1),
				}
			},
			newDCDs: func(dgd *nvidiacomv1beta1.DynamoGraphDeployment, newHash string) []runtime.Object {
				return []runtime.Object{
					makeNewDCD(dgd, "test-dgd", "wa", consts.ComponentTypeWorker, newHash, 1, 1, 1),
					makeNewDCD(dgd, "test-dgd", "wb", consts.ComponentTypeWorker, newHash, 1, 1, 0),
				}
			},
			expectedOld:        map[string]int32{"wa": 1, "wb": 1},
			expectedNew:        map[string]int32{"wa": 1, "wb": 1},
			expectedOldDCDSpec: map[string]int32{"wa": 1, "wb": 1},
		},
		{
			name: "disagg - hold eight old replicas at the default floor",
			services: map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				"prefill": {ComponentType: consts.ComponentTypePrefill, Replicas: new(int32(10))},
				"decode":  {ComponentType: consts.ComponentTypeDecode, Replicas: new(int32(10))},
			},
			oldDCDs: func(dgd *nvidiacomv1beta1.DynamoGraphDeployment, _ string) []runtime.Object {
				return []runtime.Object{
					makeOldDCD(dgd, "test-dgd", "prefill", consts.ComponentTypePrefill, "", 8, 8, 8),
					makeOldDCD(dgd, "test-dgd", "decode", consts.ComponentTypeDecode, "", 8, 8, 8),
				}
			},
			newDCDs: func(dgd *nvidiacomv1beta1.DynamoGraphDeployment, newHash string) []runtime.Object {
				return []runtime.Object{
					makeNewDCD(dgd, "test-dgd", "prefill", consts.ComponentTypePrefill, newHash, 3, 3, 3),
					makeNewDCD(dgd, "test-dgd", "decode", consts.ComponentTypeDecode, newHash, 3, 3, 0),
				}
			},
			expectedOld:        map[string]int32{"prefill": 8, "decode": 8},
			expectedNew:        map[string]int32{"prefill": 5, "decode": 5},
			expectedOldDCDSpec: map[string]int32{"prefill": 8, "decode": 8},
		},
		{
			name: "disagg - hold respects prefill maxUnavailable one",
			services: map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				"prefill": {
					ComponentType: consts.ComponentTypePrefill,
					Replicas:      new(int32(1)),
					Annotations:   map[string]string{KubeAnnotationDeploymentRollingUpdateMaxUnavailable: "1"},
				},
				"decode": {ComponentType: consts.ComponentTypeDecode, Replicas: new(int32(1))},
			},
			oldDCDs: func(dgd *nvidiacomv1beta1.DynamoGraphDeployment, _ string) []runtime.Object {
				return []runtime.Object{
					makeOldDCD(dgd, "test-dgd", "prefill", consts.ComponentTypePrefill, "", 1, 1, 1),
					makeOldDCD(dgd, "test-dgd", "decode", consts.ComponentTypeDecode, "", 1, 1, 1),
				}
			},
			newDCDs: func(dgd *nvidiacomv1beta1.DynamoGraphDeployment, newHash string) []runtime.Object {
				return []runtime.Object{
					makeNewDCD(dgd, "test-dgd", "prefill", consts.ComponentTypePrefill, newHash, 1, 1, 1),
					makeNewDCD(dgd, "test-dgd", "decode", consts.ComponentTypeDecode, newHash, 1, 1, 0),
				}
			},
			expectedOld:        map[string]int32{"prefill": 0, "decode": 1},
			expectedNew:        map[string]int32{"prefill": 1, "decode": 1},
			expectedOldDCDSpec: map[string]int32{"prefill": 0, "decode": 1},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var dgd *nvidiacomv1beta1.DynamoGraphDeployment
			if tt.preserveAlphaComponentMetadata {
				dgd = &nvidiacomv1beta1.DynamoGraphDeployment{}
				err := (&nvidiacomv1alpha1.DynamoGraphDeployment{
					Name: "test-dgd", Namespace: "default",
					Spec: nvidiacomv1alpha1.DynamoGraphDeploymentSpec{
						Services: tt.services,
					},
				}).ConvertTo(dgd)
				require.NoError(t, err)
				require.Len(t, dgd.Spec.Components, 1)
				require.Empty(t, dynamo.GetPodTemplateAnnotations(&dgd.Spec.Components[0])[KubeAnnotationDeploymentStrategy],
					"test setup must keep the v1alpha1 annotation in compatibility metadata")
			} else {
				dgd = createTestDGD("test-dgd", tt.services)
			}

			dgd.Spec.Annotations = tt.dgdSpecAnnotations
			if dgd.Annotations == nil {
				dgd.Annotations = make(map[string]string)
			}
			dgd.Annotations[consts.AnnotationCurrentWorkerHashV2] = testOldWorkerHash

			// Compute the actual new DCD label hash from the DGD spec.
			newHash := betaDGDWorkersSpecHash(t, dgd)
			require.NotEqual(t, testOldWorkerHash, newHash, "test setup: computed hash must differ from old hash")

			// Collect all mock objects
			var objs []runtime.Object
			if tt.oldDCDs != nil {
				objs = append(objs, tt.oldDCDs(dgd, newHash)...)
			}
			if tt.newDCDs != nil {
				objs = append(objs, tt.newDCDs(dgd, newHash)...)
			}
			if tt.pods != nil {
				objs = append(objs, tt.pods(newHash)...)
			}

			r := createTestReconcilerWithStatus(dgd, withObjects(objs...))
			ctx := context.Background()

			result, err := r.buildRollingUpdateContext(ctx, dgd, rollingUpdatePhase(dgd.Status.RollingUpdate))
			assert.NoError(t, err)

			assert.Equal(t, newHash, result.NewWorkerHash)
			for svc, expectedOld := range tt.expectedOld {
				assert.Equal(t, expectedOld, result.OldWorkerReplicaTargetsByComponent[svc],
					"old replicas for service %s", svc)
			}
			for svc, expectedNew := range tt.expectedNew {
				assert.Equal(t, expectedNew, result.NewWorkerReplicaTargetsByComponent[svc],
					"new replicas for service %s", svc)
			}

			if tt.expectedOldDCDTargets != nil {
				t.Log("Check replica targets for each old DCD")
				assert.Equal(t, tt.expectedOldDCDTargets, result.OldWorkerReplicaTargetsByDCD)
			}

			if tt.expectedOldDCDSpec != nil {
				require.NoError(t, r.scaleOldWorkerDCDs(ctx, dgd, result))
				for svc, expectedSpec := range tt.expectedOldDCDSpec {
					oldDCD := &nvidiacomv1beta1.DynamoComponentDeployment{}
					oldDCDName := "test-dgd-" + svc + "-" + testOldWorkerHash[:8]
					require.NoError(t, r.Get(ctx, types.NamespacedName{Name: oldDCDName, Namespace: "default"}, oldDCD))
					require.NotNil(t, oldDCD.Spec.Replicas)
					assert.Equal(t, expectedSpec, *oldDCD.Spec.Replicas, "old DCD spec.replicas for service %s", svc)
				}
			}
		})
	}
}

func TestBuildRollingUpdateContext_NoNewDCDExists(t *testing.T) {
	dgd := createTestDGD("test-dgd", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
		"worker": {
			ComponentType: consts.ComponentTypeWorker,
			Replicas:      new(int32(10)),
		},
	})
	dgd.Annotations = map[string]string{
		consts.AnnotationCurrentWorkerHashV2: testOldWorkerHash,
	}

	oldDCD := createTestDCD(t, dgd, &nvidiacomv1alpha1.DynamoComponentDeployment{
		Name:      "test-dgd-worker-" + testOldWorkerHash[:8],
		Namespace: "default",
		Labels: map[string]string{
			consts.KubeLabelDynamoGraphDeploymentName: "test-dgd",
			consts.KubeLabelDynamoWorkerHash:          testOldWorkerHash,
		},
		Spec: nvidiacomv1alpha1.DynamoComponentDeploymentSpec{
			DynamoComponentDeploymentSharedSpec: nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: consts.ComponentTypeWorker,
				ServiceName:   "worker",
				Replicas:      new(int32(10)),
			},
		},
		Status: nvidiacomv1alpha1.DynamoComponentDeploymentStatus{
			Service: &nvidiacomv1alpha1.ServiceReplicaStatus{
				Replicas:          10,
				AvailableReplicas: new(int32(10)),
			},
		},
	})

	newHash := betaDGDWorkersSpecHash(t, dgd)
	assert.NotEqual(t, testOldWorkerHash, newHash, "test setup: computed hash must differ from old hash")

	r := createTestReconcilerWithStatus(dgd, withObjects(oldDCD))
	ctx := context.Background()

	result, err := r.buildRollingUpdateContext(ctx, dgd, rollingUpdatePhase(dgd.Status.RollingUpdate))

	assert.NoError(t, err, "IsNotFound on the new-hash DCD must not produce an error")
	assert.Equal(t, newHash, result.NewWorkerHash)
	// Math runs with newState={0,0,0}: drain old to minAvailable, surge new from zero.
	assert.Equal(t, int32(8), result.OldWorkerReplicaTargetsByComponent["worker"])
	assert.Equal(t, int32(3), result.NewWorkerReplicaTargetsByComponent["worker"])
}

func TestBuildRollingUpdateContext_RollbackToSameHash(t *testing.T) {
	t.Log("Build a DGD whose annotation already matches the desired hash, simulating an A→B→A spec revert")
	dgd := createTestDGD("test-dgd", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
		"worker": {
			ComponentType: consts.ComponentTypeWorker,
			Replicas:      new(int32(3)),
		},
	})
	hashA := betaDGDWorkersSpecHash(t, dgd)
	dgd.Annotations = map[string]string{
		consts.AnnotationCurrentWorkerHashV2: hashA,
	}

	t.Log("Seed an orphaned B-gen DCD left over from the aborted A→B rollout")
	orphanedDCD := createTestDCD(t, dgd, &nvidiacomv1alpha1.DynamoComponentDeployment{
		Name:      "test-dgd-worker-bbbbbbbb",
		Namespace: "default",
		Labels: map[string]string{
			consts.KubeLabelDynamoGraphDeploymentName: "test-dgd",
			consts.KubeLabelDynamoWorkerHash:          "orphaned-b-gen-hash",
		},
		Spec: nvidiacomv1alpha1.DynamoComponentDeploymentSpec{
			DynamoComponentDeploymentSharedSpec: nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: consts.ComponentTypeWorker,
				ServiceName:   "worker",
				Replicas:      new(int32(3)),
			},
		},
		Status: nvidiacomv1alpha1.DynamoComponentDeploymentStatus{
			Service: &nvidiacomv1alpha1.ServiceReplicaStatus{
				Replicas:          3,
				AvailableReplicas: new(int32(3)),
			},
		},
	})

	r := createTestReconcilerWithStatus(dgd, withObjects(orphanedDCD))
	ctx := context.Background()

	t.Log("Build rolling update context: orphaned B-gen DCD must receive drain targets even though current hash matches desired")
	result, err := r.buildRollingUpdateContext(ctx, dgd, rollingUpdatePhase(dgd.Status.RollingUpdate))

	require.NoError(t, err)
	assert.Equal(t, hashA, result.NewWorkerHash)
	assert.NotEmpty(t, result.OldWorkerReplicaTargetsByComponent,
		"orphaned B-gen DCD must produce component drain targets")
	assert.Contains(t, result.OldWorkerReplicaTargetsByDCD, orphanedDCD.Name,
		"B-gen DCD must be individually tracked for draining")
}

func TestBuildRollingUpdateContext_ListOldDCDsError(t *testing.T) {
	dgd := createTestDGD("test-dgd", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
		"worker": {
			ComponentType: consts.ComponentTypeWorker,
			Replicas:      new(int32(10)),
		},
	})
	dgd.Annotations = map[string]string{
		consts.AnnotationCurrentWorkerHashV2: testOldWorkerHash,
	}

	assert.NotEqual(t, testOldWorkerHash, betaDGDWorkersSpecHash(t, dgd),
		"test setup: annotation must differ from computed hash so getOldWorkerDCDsByComponent finds old DCDs")

	injectedErr := errors.New("simulated apiserver list failure")
	funcs := interceptor.Funcs{
		List: func(_ context.Context, _ client.WithWatch, _ client.ObjectList, _ ...client.ListOption) error {
			return injectedErr
		},
	}
	r := createTestReconcilerWithStatus(dgd, withInterceptor(funcs))
	ctx := context.Background()

	_, err := r.buildRollingUpdateContext(ctx, dgd, rollingUpdatePhase(dgd.Status.RollingUpdate))

	assert.Error(t, err)
	assert.ErrorIs(t, err, injectedErr, "List error must be wrapped and propagated, not swallowed")
	assert.Contains(t, err.Error(), "failed to get old worker component states",
		"error must originate from the old-DCD List path, not some other call")
}

func TestBuildRollingUpdateContext_ListPodsError(t *testing.T) {
	dgd := createTestDGD("test-dgd", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
		"worker": {
			ComponentType: consts.ComponentTypeWorker,
			Replicas:      new(int32(3)),
			Annotations: map[string]string{
				KubeAnnotationDeploymentStrategy: string(common.DeploymentStrategyRecreate),
			},
		},
	})
	dgd.Annotations = map[string]string{
		consts.AnnotationCurrentWorkerHashV2: testOldWorkerHash,
	}
	oldDCD := createTestDCD(t, dgd, &nvidiacomv1alpha1.DynamoComponentDeployment{
		Name:      "test-dgd-worker-" + testOldWorkerHash[:8],
		Namespace: "default",
		Labels: map[string]string{
			consts.KubeLabelDynamoGraphDeploymentName: "test-dgd",
			consts.KubeLabelDynamoWorkerHash:          testOldWorkerHash,
		},
		Spec: nvidiacomv1alpha1.DynamoComponentDeploymentSpec{
			DynamoComponentDeploymentSharedSpec: nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: consts.ComponentTypeWorker,
				ServiceName:   "worker",
				Replicas:      new(int32(0)),
			},
		},
		Status: nvidiacomv1alpha1.DynamoComponentDeploymentStatus{
			Service: &nvidiacomv1alpha1.ServiceReplicaStatus{Replicas: 0},
		},
	})

	injectedErr := errors.New("simulated pod list failure")
	funcs := interceptor.Funcs{
		List: func(ctx context.Context, c client.WithWatch, list client.ObjectList, opts ...client.ListOption) error {
			if _, ok := list.(*corev1.PodList); ok {
				return injectedErr
			}
			return c.List(ctx, list, opts...)
		},
	}
	r := createTestReconcilerWithStatus(dgd, withObjects(oldDCD), withInterceptor(funcs))

	_, err := r.buildRollingUpdateContext(context.Background(), dgd, rollingUpdatePhase(dgd.Status.RollingUpdate))

	require.Error(t, err)
	assert.ErrorIs(t, err, injectedErr)
	assert.Contains(t, err.Error(), "failed to list pods for DGD test-dgd component worker")
}

func TestBuildRollingUpdateContext_GetNewDCDError(t *testing.T) {
	dgd := createTestDGD("test-dgd", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
		"worker": {
			ComponentType: consts.ComponentTypeWorker,
			Replicas:      new(int32(10)),
		},
	})
	dgd.Annotations = map[string]string{
		consts.AnnotationCurrentWorkerHashV2: testOldWorkerHash,
	}

	require.NotEqual(t, testOldWorkerHash, betaDGDWorkersSpecHash(t, dgd),
		"test setup: annotation must differ from computed hash so getNewWorkerDCDsByComponent looks up the new-gen DCD")

	t.Log("Seed an old-gen worker DCD so the loop body executes and reaches the new-DCD Get")
	oldDCD := createTestDCD(t, dgd, &nvidiacomv1alpha1.DynamoComponentDeployment{
		Name: "test-dgd-worker-" + testOldWorkerHash, Namespace: dgd.Namespace,
		Spec: nvidiacomv1alpha1.DynamoComponentDeploymentSpec{
			DynamoComponentDeploymentSharedSpec: nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: consts.ComponentTypeWorker,
				ServiceName:   "worker",
				Replicas:      new(int32(1)),
				Labels: map[string]string{
					consts.KubeLabelDynamoGraphDeploymentName: dgd.Name,
					consts.KubeLabelDynamoWorkerHash:          testOldWorkerHash,
				},
			},
		},
	})

	injectedErr := errors.New("simulated apiserver get failure")
	funcs := interceptor.Funcs{
		Get: func(_ context.Context, _ client.WithWatch, _ client.ObjectKey, _ client.Object, _ ...client.GetOption) error {
			return injectedErr
		},
	}
	r := createTestReconcilerWithStatus(dgd, withObjects(oldDCD), withInterceptor(funcs))
	ctx := context.Background()

	_, err := r.buildRollingUpdateContext(ctx, dgd, rollingUpdatePhase(dgd.Status.RollingUpdate))

	require.Error(t, err)
	assert.ErrorIs(t, err, injectedErr, "non-NotFound Get error must be wrapped and propagated")
	assert.Contains(t, err.Error(), "failed to get new worker DCD",
		"error must originate from the new-DCD Get path, not some other call")
}
