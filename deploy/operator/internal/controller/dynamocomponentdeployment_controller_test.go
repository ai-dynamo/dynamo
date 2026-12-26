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

package controller

import (
	stdcmp "cmp"
	"context"
	"errors"
	"fmt"
	"sort"
	"strings"
	"testing"
	"time"

	podcontroller "github.com/ai-dynamo/dynamo/deploy/operator/internal/controller/pods"

	configv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/config/v1alpha1"
	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1alpha1"
	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/checkpoint"
	commonconsts "github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	leaderworkerset "github.com/ai-dynamo/dynamo/deploy/operator/internal/controller/leaderworkerset"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/controller_common"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/features"
	snapshotv1alpha1 "github.com/ai-dynamo/snapshot/api/v1alpha1"
	"github.com/google/go-cmp/cmp"
	"github.com/onsi/gomega"
	"github.com/onsi/gomega/format"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	istioNetworking "istio.io/api/networking/v1beta1"
	networkingv1beta1 "istio.io/client-go/pkg/apis/networking/v1beta1"
	appsv1 "k8s.io/api/apps/v1"
	corev1 "k8s.io/api/core/v1"
	networkingv1 "k8s.io/api/networking/v1"
	resourcev1 "k8s.io/api/resource/v1"
	k8serrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/meta"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/intstr"
	"k8s.io/apimachinery/pkg/util/validation"
	"k8s.io/client-go/kubernetes/scheme"
	"k8s.io/client-go/tools/events"
	"k8s.io/utils/ptr"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"
	"sigs.k8s.io/controller-runtime/pkg/client/interceptor"
	leaderworkersetv1 "sigs.k8s.io/lws/api/leaderworkerset/v1"
)

func noContainerGPUs() dynamo.ContainerGPUCount {
	return func() (int64, error) { return 0, nil }
}

const (
	testDottedDCDName     = "service.1"
	testNormalizedDCDName = "service-1"
	testDGDUID            = "test-dgd-uid"
)

func init() {
	if err := v1beta1.AddToScheme(scheme.Scheme); err != nil {
		panic(err)
	}
}

func TestDynamoComponentDeploymentReconcileRejectsStoredCheckpointIncompatibilityBeforeSideEffects(t *testing.T) {
	dcd := &v1beta1.DynamoComponentDeployment{
		Name: "worker", Namespace: "default", Generation: 7,
		Spec: v1beta1.DynamoComponentDeploymentSpec{
			DynamoComponentDeploymentSharedSpec: v1beta1.DynamoComponentDeploymentSharedSpec{
				Experimental: &v1beta1.ExperimentalSpec{
					Checkpoint:       &v1beta1.ComponentCheckpointConfig{Enabled: true},
					GPUMemoryService: &v1beta1.GPUMemoryServiceSpec{Mode: v1beta1.GMSModeInterPod},
					Failover:         &v1beta1.FailoverSpec{},
				},
			},
		},
	}
	kubeClient := fake.NewClientBuilder().
		WithScheme(scheme.Scheme).
		WithObjects(dcd).
		WithStatusSubresource(&v1beta1.DynamoComponentDeployment{}).
		Build()
	reconciler := &DynamoComponentDeploymentReconciler{
		Client:        kubeClient,
		Recorder:      events.NewFakeRecorder(10),
		Config:        &configv1alpha1.OperatorConfiguration{},
		RuntimeConfig: &controller_common.RuntimeConfig{Gate: features.Gates{Checkpoint: true}},
	}

	result, err := reconciler.Reconcile(context.Background(), ctrl.Request{
		NamespacedName: client.ObjectKeyFromObject(dcd),
	})
	require.NoError(t, err)
	require.Equal(t, ctrl.Result{}, result)

	var stored v1beta1.DynamoComponentDeployment
	require.NoError(t, kubeClient.Get(context.Background(), client.ObjectKeyFromObject(dcd), &stored))
	require.False(t, controller_common.ContainsFinalizer(&stored))
	available := meta.FindStatusCondition(
		stored.Status.Conditions,
		v1beta1.DynamoComponentDeploymentConditionTypeAvailable,
	)
	require.NotNil(t, available)
	require.Equal(t, metav1.ConditionFalse, available.Status)
	require.Equal(t, dcd.Generation, available.ObservedGeneration)
	require.Equal(t, "InvalidCheckpointConfiguration", available.Reason)
	require.Equal(t,
		"Snapshot with gpuMemoryService.mode=InterPod is unsupported",
		available.Message,
	)
	require.Zero(t, stored.Status.ObservedGeneration)
}

func TestDynamoComponentDeploymentReconcileFinalizesDeletingStoredCheckpointIncompatibility(t *testing.T) {
	now := metav1.Now()
	dcd := &v1beta1.DynamoComponentDeployment{
		Name:              "worker",
		Namespace:         "default",
		DeletionTimestamp: &now,
		Spec: v1beta1.DynamoComponentDeploymentSpec{
			DynamoComponentDeploymentSharedSpec: v1beta1.DynamoComponentDeploymentSharedSpec{
				Experimental: &v1beta1.ExperimentalSpec{
					Checkpoint: &v1beta1.ComponentCheckpointConfig{Enabled: true},
					Failover:   &v1beta1.FailoverSpec{},
				},
			},
		},
	}
	controller_common.AddFinalizer(dcd)
	kubeClient := fake.NewClientBuilder().
		WithScheme(scheme.Scheme).
		WithObjects(dcd).
		WithStatusSubresource(&v1beta1.DynamoComponentDeployment{}).
		Build()
	reconciler := &DynamoComponentDeploymentReconciler{
		Client:   kubeClient,
		Recorder: events.NewFakeRecorder(10),
	}

	result, err := reconciler.Reconcile(context.Background(), ctrl.Request{
		NamespacedName: client.ObjectKeyFromObject(dcd),
	})
	require.NoError(t, err)
	require.Equal(t, ctrl.Result{}, result)

	var stored v1beta1.DynamoComponentDeployment
	err = kubeClient.Get(context.Background(), client.ObjectKeyFromObject(dcd), &stored)
	if !k8serrors.IsNotFound(err) {
		require.NoError(t, err)
		require.False(t, controller_common.ContainsFinalizer(&stored))
	}
}

// A DCD whose checkpointRef PodSnapshot was deleted cannot render; it must still
// scale its workload down so a DGD rolling update can finish.
func TestDynamoComponentDeploymentReconcileScalesDownUnrenderableWorkload(t *testing.T) {
	require.NoError(t, snapshotv1alpha1.AddToScheme(scheme.Scheme))
	require.NoError(t, leaderworkersetv1.AddToScheme(scheme.Scheme))
	tests := []struct {
		name             string
		dcdName          string
		multinode        bool
		legacyWorkload   bool // the LWS uses the legacy name, which is not selected while unready
		renderable       bool // no checkpointRef, so rendering succeeds and only the create fails
		readTimeout      bool // dependency read fails instead of reporting a missing snapshot
		patchConflict    bool
		statusTimeout    bool
		skipDrainStatus  bool // no new drain status was persisted
		replicas         int32
		workloadOwner    string // "dcd", "other", or "" for no existing workload
		workloadReplicas int32
		wantErr          string
		wantReplicas     int32
	}{
		{name: "Deployment of a DCD scaled to zero is scaled down", replicas: 0, workloadOwner: "dcd", workloadReplicas: 1, wantReplicas: 0},
		{name: "LeaderWorkerSet of a DCD scaled to zero is scaled down", multinode: true, replicas: 0, workloadOwner: "dcd", workloadReplicas: 1, wantReplicas: 0},
		{name: "missing Deployment of a DCD scaled to zero needs no scale-down", replicas: 0},
		{name: "Deployment above a DCD that still wants replicas is scaled down and keeps failing", replicas: 1, workloadOwner: "dcd", workloadReplicas: 2, wantErr: "get referenced PodSnapshot default/missing-snapshot", wantReplicas: 1},
		{name: "Deployment below a DCD that wants replicas is not scaled up", replicas: 1, workloadOwner: "dcd", workloadReplicas: 0, wantErr: "get referenced PodSnapshot default/missing-snapshot", wantReplicas: 0},
		{name: "LeaderWorkerSet of a DCD that wants replicas keeps failing", multinode: true, replicas: 1, workloadOwner: "dcd", workloadReplicas: 1, wantErr: "get referenced PodSnapshot default/missing-snapshot", wantReplicas: 1},
		{name: "Deployment controlled by another object is not scaled down", skipDrainStatus: true, replicas: 0, workloadOwner: "other", workloadReplicas: 1, wantErr: "already owned by another DynamoComponentDeployment", wantReplicas: 1},
		{name: "unready legacy LeaderWorkerSet of a DCD scaled to zero is scaled down", dcdName: strings.Repeat("a", 49), multinode: true, legacyWorkload: true, replicas: 0, workloadOwner: "dcd", workloadReplicas: 1, wantReplicas: 0},
		{name: "failed create of a rendered Deployment stays an error", skipDrainStatus: true, renderable: true, replicas: 0, wantErr: "injected create failure"},
		{name: "Deployment dependency timeout stays retryable at zero", skipDrainStatus: true, readTimeout: true, replicas: 0, workloadOwner: "dcd", workloadReplicas: 0, wantErr: "injected snapshot read timeout"},
		{name: "LeaderWorkerSet dependency timeout stays retryable at zero", skipDrainStatus: true, multinode: true, readTimeout: true, replicas: 0, workloadOwner: "dcd", workloadReplicas: 0, wantErr: "injected snapshot read timeout"},
		{name: "LeaderWorkerSet above a DCD target drains and keeps failing", multinode: true, replicas: 1, workloadOwner: "dcd", workloadReplicas: 2, wantErr: "get referenced PodSnapshot default/missing-snapshot", wantReplicas: 1},
		{name: "Deployment patch conflict preserves readiness", patchConflict: true, replicas: 0, workloadOwner: "dcd", workloadReplicas: 2, wantErr: "get referenced PodSnapshot default/missing-snapshot", wantReplicas: 2},
		{name: "LeaderWorkerSet patch conflict preserves readiness", multinode: true, patchConflict: true, replicas: 0, workloadOwner: "dcd", workloadReplicas: 2, wantErr: "get referenced PodSnapshot default/missing-snapshot", wantReplicas: 2},
		{name: "failed final status write preserves stored readiness and generation", statusTimeout: true, skipDrainStatus: true, replicas: 0, workloadOwner: "dcd", workloadReplicas: 2, wantErr: "injected final status timeout", wantReplicas: 0},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Log("Create a DCD whose checkpointRef names a PodSnapshot that no longer exists")
			ctx := context.Background()
			dcd := multinodeLWSTestDCD(t, stdcmp.Or(tt.dcdName, "worker"))
			if !tt.multinode {
				dcd.Spec.Multinode = nil
			}
			dcd.Generation = 2
			controller_common.AddFinalizer(dcd)
			dcd.Status.ObservedGeneration = 1
			priorReady := metav1.Condition{
				Type:   v1beta1.DynamoComponentDeploymentConditionTypeDynamoComponentReady,
				Status: metav1.ConditionTrue, Reason: "ComponentReady", Message: "DynamoComponent is ready",
				LastTransitionTime: metav1.NewTime(time.Unix(1, 0)),
			}
			meta.SetStatusCondition(&dcd.Status.Conditions, priorReady)
			priorReady = *meta.FindStatusCondition(dcd.Status.Conditions, priorReady.Type)
			dcd.Spec.Replicas = new(tt.replicas)
			if !tt.renderable {
				dcd.Spec.Experimental = &v1beta1.ExperimentalSpec{
					Checkpoint: &v1beta1.ComponentCheckpointConfig{Enabled: true, CheckpointRef: new("missing-snapshot")},
				}
			}
			if dcd.Spec.PodTemplate.Annotations == nil {
				dcd.Spec.PodTemplate.Annotations = map[string]string{}
			}
			dcd.Spec.PodTemplate.Annotations[commonconsts.SnapshotCandidateCompatibilityHashAnnotation] = "compatibility-v1"

			t.Log("Create the workload still running the old spec")
			var workload client.Object
			if tt.multinode {
				lwsName := leaderworkerset.Name(dcd.Name)
				if tt.legacyWorkload {
					lwsName = legacyLeaderWorkerSetName(dcd.Name)
				}
				workload = &leaderworkersetv1.LeaderWorkerSet{
					Name: lwsName, Namespace: "default",
					Spec:   leaderworkersetv1.LeaderWorkerSetSpec{Replicas: new(tt.workloadReplicas)},
					Status: leaderworkersetv1.LeaderWorkerSetStatus{Replicas: tt.workloadReplicas},
				}
			} else {
				workload = &appsv1.Deployment{
					Name: dcd.Name, Namespace: "default",
					Spec:   appsv1.DeploymentSpec{Replicas: new(tt.workloadReplicas)},
					Status: appsv1.DeploymentStatus{Replicas: tt.workloadReplicas},
				}
			}
			owner := dcd
			if tt.workloadOwner == "other" {
				owner = multinodeLWSTestDCD(t, "other-component")
			}
			workload.SetOwnerReferences([]metav1.OwnerReference{
				*metav1.NewControllerRef(owner, v1beta1.GroupVersion.WithKind("DynamoComponentDeployment")),
			})
			objects := []client.Object{dcd}
			if tt.workloadOwner != "" {
				objects = append(objects, workload)
			}

			statusWrites := 0
			patchErr := k8serrors.NewConflict(schema.GroupResource{Resource: "workloads"}, workload.GetName(), errors.New("injected patch conflict"))
			dependencyReadErr := k8serrors.NewTimeoutError("injected snapshot read timeout", 1)
			statusWriteErr := k8serrors.NewTimeoutError("injected final status timeout", 1)
			kubeClient := fake.NewClientBuilder().
				WithScheme(scheme.Scheme).
				WithIndex(&corev1.Pod{}, podcontroller.SelectorIndex, podcontroller.SelectorIndexValues).
				WithObjects(objects...).
				WithStatusSubresource(objects...).
				WithInterceptorFuncs(interceptor.Funcs{
					Patch: func(ctx context.Context, c client.WithWatch, obj client.Object, patch client.Patch, opts ...client.PatchOption) error {
						if tt.patchConflict && obj.GetName() == workload.GetName() {
							return patchErr
						}
						return c.Patch(ctx, obj, patch, opts...)
					},
					Get: func(ctx context.Context, c client.WithWatch, key client.ObjectKey, obj client.Object, opts ...client.GetOption) error {
						if _, ok := obj.(*snapshotv1alpha1.PodSnapshot); ok && tt.readTimeout {
							return dependencyReadErr
						}
						return c.Get(ctx, key, obj, opts...)
					},
					SubResourceUpdate: func(ctx context.Context, c client.Client, subResource string, obj client.Object, opts ...client.SubResourceUpdateOption) error {
						statusWrites++
						if tt.statusTimeout {
							return statusWriteErr
						}
						return c.SubResource(subResource).Update(ctx, obj, opts...)
					},
					Create: func(ctx context.Context, c client.WithWatch, obj client.Object, opts ...client.CreateOption) error {
						if _, ok := obj.(*appsv1.Deployment); ok && tt.renderable {
							return errors.New("injected create failure")
						}
						return c.Create(ctx, obj, opts...)
					},
				}).
				Build()
			recorder := events.NewFakeRecorder(100)
			reconciler := &DynamoComponentDeploymentReconciler{
				Client:        kubeClient,
				APIReader:     kubeClient,
				Recorder:      recorder,
				Config:        &configv1alpha1.OperatorConfiguration{},
				RuntimeConfig: &controller_common.RuntimeConfig{Gate: features.Gates{Checkpoint: true, LWS: true}},
				DockerSecretRetriever: &mockDockerSecretRetriever{
					GetSecretsFunc: func(namespace, imageName string) ([]string, error) { return nil, nil },
				},
			}

			t.Log("Reconcile the DCD")
			_, err := reconciler.Reconcile(ctx, ctrl.Request{NamespacedName: client.ObjectKeyFromObject(dcd)})
			var stored v1beta1.DynamoComponentDeployment
			require.NoError(t, kubeClient.Get(ctx, client.ObjectKeyFromObject(dcd), &stored))
			if tt.wantErr != "" {
				require.ErrorContains(t, err, tt.wantErr)
				require.Equal(t, &priorReady, meta.FindStatusCondition(stored.Status.Conditions, priorReady.Type), "errors preserve the complete readiness condition")
				require.Equal(t, int64(1), stored.Status.ObservedGeneration)
			} else {
				require.NoError(t, err)
			}
			if tt.patchConflict {
				require.ErrorIs(t, err, patchErr, "the joined error retains the injected conflict")
			}
			require.Equal(t, tt.readTimeout, errors.Is(err, dependencyReadErr), "the original dependency read error stays visible")
			require.Equal(t, tt.statusTimeout, errors.Is(err, statusWriteErr), "the final status write error stays visible")

			t.Log("Check the workload replicas")
			if tt.workloadOwner != "" {
				require.NoError(t, kubeClient.Get(ctx, client.ObjectKeyFromObject(workload), workload))
				switch live := workload.(type) {
				case *appsv1.Deployment:
					require.Equal(t, tt.wantReplicas, *live.Spec.Replicas)
				case *leaderworkersetv1.LeaderWorkerSet:
					require.Equal(t, tt.wantReplicas, *live.Spec.Replicas)
				}
			}
			require.Equal(t, 1, statusWrites, "one complete status is written per pass")
			if tt.skipDrainStatus {
				return
			}

			t.Log("Check the DCD reports the scale-down with the render error and observes its generation")
			require.Equal(t, tt.wantErr == "", stored.Status.ObservedGeneration == dcd.Generation,
				"only successful reconciliation observes the new generation")
			require.NotNil(t, stored.Status.Component)
			require.Equal(t, tt.workloadReplicas, stored.Status.Component.Replicas, "replica status comes from every observed owned workload")
			if tt.legacyWorkload {
				require.Equal(t, []string{workload.GetName()}, stored.Status.Component.ComponentNames)
			}
			available := meta.FindStatusCondition(stored.Status.Conditions, v1beta1.DynamoComponentDeploymentConditionTypeAvailable)
			require.NotNil(t, available)
			require.Equal(t, metav1.ConditionFalse, available.Status)
			if tt.wantErr == "" {
				require.Equal(t, dcdReasonScaledDownWithoutRender, available.Reason)
			} else {
				require.Equal(t, "Reconciling", available.Reason)
			}
			require.Zero(t, available.ObservedGeneration)
			ready := meta.FindStatusCondition(stored.Status.Conditions, v1beta1.DynamoComponentDeploymentConditionTypeDynamoComponentReady)
			require.NotNil(t, ready)
			require.Zero(t, ready.ObservedGeneration)
			require.Equal(t, tt.wantErr == "", ready.Status == metav1.ConditionFalse, "only a successful zero drain updates readiness")
			require.Contains(t, available.Message, "missing-snapshot")

			noChanges := false
			for len(recorder.Events) > 0 {
				if strings.Contains(<-recorder.Events, "No changes to dynamo deployment") {
					noChanges = true
				}
			}
			if tt.wantErr == "" {
				require.Equal(t, tt.workloadReplicas == tt.wantReplicas, noChanges)
			}

			t.Log("Report the workload controller's drain progress on the next reconcile")
			if tt.workloadOwner == "dcd" {
				switch live := workload.(type) {
				case *appsv1.Deployment:
					live.Status.Replicas = tt.wantReplicas
				case *leaderworkersetv1.LeaderWorkerSet:
					live.Status.Replicas = tt.wantReplicas
				}
				require.NoError(t, kubeClient.Status().Update(ctx, workload))
				_, err = reconciler.Reconcile(ctx, ctrl.Request{NamespacedName: client.ObjectKeyFromObject(dcd)})
				require.Equal(t, tt.wantErr != "", err != nil, "the render error remains retryable")
				require.NoError(t, kubeClient.Get(ctx, client.ObjectKeyFromObject(dcd), &stored))
				require.Equal(t, tt.wantReplicas, stored.Status.Component.Replicas)
			}
		})
	}
}

func TestDCDDrainsOwnedLWSDespiteForeignOtherName(t *testing.T) {
	require.NoError(t, snapshotv1alpha1.AddToScheme(scheme.Scheme))
	require.NoError(t, leaderworkersetv1.AddToScheme(scheme.Scheme))
	for _, foreignSelected := range []bool{false, true} {
		t.Run(fmt.Sprintf("foreignSelected=%t", foreignSelected), func(t *testing.T) {
			t.Log("Create an unrenderable DCD with one owned LWS and one foreign LWS")
			ctx := context.Background()
			dcd := multinodeLWSTestDCD(t, strings.Repeat("a", 49))
			dcd.Generation = 2
			dcd.Spec.Replicas = new(int32(0))
			dcd.Spec.Experimental = nativeCheckpointExperimental("missing-snapshot")
			dcd.Spec.PodTemplate.Annotations = map[string]string{commonconsts.SnapshotCandidateCompatibilityHashAnnotation: "compatibility-v1"}
			dcd.Status.ObservedGeneration = 1
			controller_common.AddFinalizer(dcd)
			ownedName, foreignName := leaderworkerset.Name(dcd.Name), legacyLeaderWorkerSetName(dcd.Name)
			if foreignSelected {
				ownedName, foreignName = foreignName, ownedName
			}
			owned := &leaderworkersetv1.LeaderWorkerSet{
				Name: ownedName, Namespace: dcd.Namespace,
				Spec:            leaderworkersetv1.LeaderWorkerSetSpec{Replicas: new(int32(1))},
				Status:          leaderworkersetv1.LeaderWorkerSetStatus{Replicas: 1},
				OwnerReferences: []metav1.OwnerReference{*metav1.NewControllerRef(dcd, v1beta1.GroupVersion.WithKind("DynamoComponentDeployment"))},
			}
			foreign := &leaderworkersetv1.LeaderWorkerSet{
				Name: foreignName, Namespace: dcd.Namespace,
				Spec:            leaderworkersetv1.LeaderWorkerSetSpec{Replicas: new(int32(1))},
				OwnerReferences: []metav1.OwnerReference{*metav1.NewControllerRef(multinodeLWSTestDCD(t, "foreign"), v1beta1.GroupVersion.WithKind("DynamoComponentDeployment"))},
			}
			reconciler := multinodeLWSTestReconciler(dcd, owned, foreign)
			reconciler.RuntimeConfig.Gate = features.Gates{Checkpoint: true, LWS: true}

			t.Log("Drain the owned workload and reject ownership only at the selected name")
			_, err := reconciler.Reconcile(ctx, ctrl.Request{NamespacedName: client.ObjectKeyFromObject(dcd)})
			if foreignSelected {
				require.ErrorContains(t, err, "already owned by another DynamoComponentDeployment")
			} else {
				require.NoError(t, err)
			}
			require.NoError(t, reconciler.Get(ctx, client.ObjectKeyFromObject(owned), owned))
			require.NoError(t, reconciler.Get(ctx, client.ObjectKeyFromObject(foreign), foreign))
			require.Equal(t, int32(0), *owned.Spec.Replicas)
			require.Equal(t, int32(1), *foreign.Spec.Replicas)

			t.Log("Publish the owned replica counts and advance generation only without a selected-name collision")
			require.NoError(t, reconciler.Get(ctx, client.ObjectKeyFromObject(dcd), dcd))
			require.NotNil(t, dcd.Status.Component)
			require.Equal(t, int32(1), dcd.Status.Component.Replicas)
			require.Equal(t, []string{owned.Name}, dcd.Status.Component.ComponentNames)
			available := meta.FindStatusCondition(dcd.Status.Conditions, v1beta1.DynamoComponentDeploymentConditionTypeAvailable)
			require.NotNil(t, available)
			if foreignSelected {
				require.Equal(t, int64(1), dcd.Status.ObservedGeneration)
				require.Equal(t, dcd.Generation, available.ObservedGeneration)
				require.Contains(t, available.Message, "already owned")
			} else {
				require.Equal(t, dcd.Generation, dcd.Status.ObservedGeneration)
				require.Equal(t, dcdReasonScaledDownWithoutRender, available.Reason)
			}
		})
	}
}

func normalizeLeaderWorkerSetForCompare(lws *leaderworkersetv1.LeaderWorkerSet) *leaderworkersetv1.LeaderWorkerSet {
	if lws == nil {
		return nil
	}
	out := lws.DeepCopy()
	sortContainers := func(containers []corev1.Container) {
		sort.SliceStable(containers, func(i, j int) bool {
			return containers[i].Name < containers[j].Name
		})
	}
	if out.Spec.LeaderWorkerTemplate.LeaderTemplate != nil {
		sortContainers(out.Spec.LeaderWorkerTemplate.LeaderTemplate.Spec.Containers)
	}
	sortContainers(out.Spec.LeaderWorkerTemplate.WorkerTemplate.Spec.Containers)
	return out
}

func TestIsDeploymentReady(t *testing.T) {
	type args struct {
		deployment *appsv1.Deployment
	}
	tests := []struct {
		name string
		args args
		want bool
	}{
		{
			name: "deployment is nil",
			args: args{
				deployment: nil,
			},
			want: false,
		},
		{
			name: "not ready",
			args: args{
				deployment: &appsv1.Deployment{
					Spec: appsv1.DeploymentSpec{},
					Status: appsv1.DeploymentStatus{
						Conditions: []appsv1.DeploymentCondition{
							{
								Type:   appsv1.DeploymentAvailable,
								Status: corev1.ConditionFalse,
							},
						},
					},
				},
			},
			want: false,
		},
		{
			name: "not ready (paused)",
			args: args{
				deployment: &appsv1.Deployment{
					Spec: appsv1.DeploymentSpec{
						Paused: true,
					},
				},
			},
			want: false,
		},
		{
			name: "not ready (surging)",
			args: args{
				deployment: &appsv1.Deployment{
					Generation: 1,
					Spec: appsv1.DeploymentSpec{
						Replicas: &[]int32{2}[0],
					},
					Status: appsv1.DeploymentStatus{
						ObservedGeneration: 1,
						UpdatedReplicas:    1,
						AvailableReplicas:  1,
						Replicas:           2,
					},
				},
			},
			want: false,
		},
		{
			name: "not ready (old replicas remain after update)",
			args: args{
				deployment: &appsv1.Deployment{
					Generation: 2,
					Spec: appsv1.DeploymentSpec{
						Replicas: &[]int32{2}[0],
					},
					Status: appsv1.DeploymentStatus{
						ObservedGeneration: 2,
						UpdatedReplicas:    2,
						ReadyReplicas:      2,
						AvailableReplicas:  2,
						Replicas:           3,
						Conditions: []appsv1.DeploymentCondition{
							{
								Type:   appsv1.DeploymentAvailable,
								Status: corev1.ConditionTrue,
							},
						},
					},
				},
			},
			want: false,
		},
		{
			name: "ready",
			args: args{
				deployment: &appsv1.Deployment{
					Generation: 1,
					Spec: appsv1.DeploymentSpec{
						Replicas: &[]int32{1}[0],
					},
					Status: appsv1.DeploymentStatus{
						ObservedGeneration: 1,
						UpdatedReplicas:    1,
						AvailableReplicas:  1,
						Replicas:           1,
						Conditions: []appsv1.DeploymentCondition{
							{
								Type:   appsv1.DeploymentAvailable,
								Status: corev1.ConditionTrue,
							},
						},
					},
				},
			},
			want: true,
		},
		{
			name: "ready (no desired replicas)",
			args: args{
				deployment: &appsv1.Deployment{
					Generation: 1,
					Spec: appsv1.DeploymentSpec{
						Replicas: &[]int32{0}[0],
					},
				},
			},
			want: true,
		},
		{
			name: "not ready (condition false)",
			args: args{
				deployment: &appsv1.Deployment{
					Generation: 1,
					Spec: appsv1.DeploymentSpec{
						Replicas: &[]int32{1}[0],
					},
					Status: appsv1.DeploymentStatus{
						ObservedGeneration: 1,
						UpdatedReplicas:    1,
						AvailableReplicas:  1,
						Conditions: []appsv1.DeploymentCondition{
							{
								Type:   appsv1.DeploymentAvailable,
								Status: corev1.ConditionFalse,
							},
						},
					},
				},
			},
			want: false,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := IsDeploymentReady(tt.args.deployment); got != tt.want {
				t.Errorf("IsDeploymentReady() = %v, want %v", got, tt.want)
			}
		})
	}
}

func TestDynamoComponentDeploymentReconciler_generateIngress(t *testing.T) {
	type fields struct {
	}
	type args struct {
		ctx context.Context
		opt generateResourceOption
	}
	tests := []struct {
		name    string
		fields  fields
		args    args
		want    *networkingv1.Ingress
		want1   bool
		wantErr bool
	}{
		{
			name:   "generate ingress",
			fields: fields{},
			args: args{
				ctx: context.Background(),
				opt: generateResourceOption{
					dynamoComponentDeployment: betaDCD(t, &v1alpha1.DynamoComponentDeployment{
						Name:      "service1",
						Namespace: "default",
						Spec: v1alpha1.DynamoComponentDeploymentSpec{
							DynamoComponentDeploymentSharedSpec: v1alpha1.DynamoComponentDeploymentSharedSpec{
								ServiceName:     "service1",
								DynamoNamespace: &[]string{"default"}[0],
								ComponentType:   commonconsts.ComponentTypeFrontend,
								Ingress: &v1alpha1.IngressSpec{
									Enabled:                    true,
									Host:                       "someservice",
									IngressControllerClassName: &[]string{"nginx"}[0],
									UseVirtualService:          false,
								},
							},
						},
					}),
				},
			},
			want: &networkingv1.Ingress{
				Name:      "service1",
				Namespace: "default",
				Spec: networkingv1.IngressSpec{
					IngressClassName: &[]string{"nginx"}[0],
					Rules: []networkingv1.IngressRule{
						{
							Host: "someservice.local",
							HTTP: &networkingv1.HTTPIngressRuleValue{
								Paths: []networkingv1.HTTPIngressPath{
									{
										Path:     "/",
										PathType: &[]networkingv1.PathType{networkingv1.PathTypePrefix}[0],
										Backend: networkingv1.IngressBackend{
											Service: &networkingv1.IngressServiceBackend{
												Name: "service1",
												Port: networkingv1.ServiceBackendPort{Number: commonconsts.DynamoServicePort},
											},
										},
									},
								},
							},
						},
					},
				},
			},
			want1:   false,
			wantErr: false,
		},
		{
			name:   "generate ingress, disabled",
			fields: fields{},
			args: args{
				ctx: context.Background(),
				opt: generateResourceOption{
					dynamoComponentDeployment: betaDCD(t, &v1alpha1.DynamoComponentDeployment{
						Name:      "service1",
						Namespace: "default",
						Spec: v1alpha1.DynamoComponentDeploymentSpec{
							DynamoComponentDeploymentSharedSpec: v1alpha1.DynamoComponentDeploymentSharedSpec{
								ServiceName:     "service1",
								DynamoNamespace: &[]string{"default"}[0],
								ComponentType:   commonconsts.ComponentTypeFrontend,
								Ingress: &v1alpha1.IngressSpec{
									Enabled: false,
								},
							},
						},
					}),
				},
			},
			want: &networkingv1.Ingress{
				Name:      "service1",
				Namespace: "default",
			},
			want1:   true,
			wantErr: false,
		},
		{
			name:   "generate ingress, disabled with dotted name",
			fields: fields{},
			args: args{
				ctx: context.Background(),
				opt: generateResourceOption{
					dynamoComponentDeployment: betaDCD(t, &v1alpha1.DynamoComponentDeployment{
						Name:      testDottedDCDName,
						Namespace: "default",
						Spec: v1alpha1.DynamoComponentDeploymentSpec{
							DynamoComponentDeploymentSharedSpec: v1alpha1.DynamoComponentDeploymentSharedSpec{
								ServiceName:     "service1",
								DynamoNamespace: &[]string{"default"}[0],
								ComponentType:   commonconsts.ComponentTypeFrontend,
								Ingress: &v1alpha1.IngressSpec{
									Enabled: false,
								},
							},
						},
					}),
				},
			},
			want: &networkingv1.Ingress{
				Name:      testNormalizedDCDName,
				Namespace: "default",
			},
			want1:   true,
			wantErr: false,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			g := gomega.NewGomegaWithT(t)
			r := &DynamoComponentDeploymentReconciler{}
			got, got1, err := r.generateIngress(tt.args.ctx, tt.args.opt)
			if (err != nil) != tt.wantErr {
				t.Errorf("DynamoComponentDeploymentReconciler.generateIngress() error = %v, wantErr %v", err, tt.wantErr)
				return
			}
			g.Expect(got).To(gomega.Equal(tt.want))
			g.Expect(got1).To(gomega.Equal(tt.want1))
		})
	}
}

func TestDynamoComponentDeploymentReconciler_dcdIngressSpecDefaultsFromParentDGD(t *testing.T) {
	const (
		dcdName               = "test-dgd-frontend"
		parentDGDName         = "test-dgd"
		frontendComponentName = "frontend"
		controllerClassName   = "nginx"
		hostSuffix            = "example.com"
	)
	r := &DynamoComponentDeploymentReconciler{
		Config: &configv1alpha1.OperatorConfiguration{
			Ingress: configv1alpha1.IngressConfiguration{
				ControllerClassName: controllerClassName,
				HostSuffix:          hostSuffix,
			},
		},
	}
	dcd := &v1beta1.DynamoComponentDeployment{
		Name:      dcdName,
		Namespace: "default",
		Labels: map[string]string{
			commonconsts.KubeLabelDynamoGraphDeploymentName: parentDGDName,
		},
		Spec: v1beta1.DynamoComponentDeploymentSpec{
			DynamoComponentDeploymentSharedSpec: v1beta1.DynamoComponentDeploymentSharedSpec{
				ComponentName: frontendComponentName,
				ComponentType: v1beta1.ComponentTypeFrontend,
			},
		},
	}

	ingressSpec, ok, err := r.dcdIngressSpec(dcd)
	require.NoError(t, err)
	require.True(t, ok)
	require.True(t, ingressSpec.Enabled)
	require.NotNil(t, ingressSpec.IngressControllerClassName)
	require.Equal(t, controllerClassName, *ingressSpec.IngressControllerClassName)
	require.Equal(t, parentDGDName, ingressSpec.Host)
	require.NotNil(t, ingressSpec.HostSuffix)
	require.Equal(t, hostSuffix, *ingressSpec.HostSuffix)
}

func TestDynamoComponentDeploymentReconciler_generateVirtualService(t *testing.T) {
	type fields struct {
	}
	type args struct {
		ctx context.Context
		opt generateResourceOption
	}
	tests := []struct {
		name    string
		fields  fields
		args    args
		want    *networkingv1beta1.VirtualService
		want1   bool
		wantErr bool
	}{
		{
			name:   "generate virtual service, disabled in operator config",
			fields: fields{},
			args: args{
				ctx: context.Background(),
				opt: generateResourceOption{
					dynamoComponentDeployment: betaDCD(t, &v1alpha1.DynamoComponentDeployment{
						Name:      "service1",
						Namespace: "default",
						Spec: v1alpha1.DynamoComponentDeploymentSpec{
							DynamoComponentDeploymentSharedSpec: v1alpha1.DynamoComponentDeploymentSharedSpec{
								ServiceName:     "service1",
								DynamoNamespace: &[]string{"default"}[0],
								ComponentType:   commonconsts.ComponentTypeFrontend,
								Ingress: &v1alpha1.IngressSpec{
									Enabled: true,
								},
							},
						},
					}),
				},
			},
			want: &networkingv1beta1.VirtualService{
				Name:      "service1",
				Namespace: "default",
			},
			want1:   true,
			wantErr: false,
		},
		{
			name:   "generate virtual service, enabled in operator config",
			fields: fields{},
			args: args{
				ctx: context.Background(),
				opt: generateResourceOption{
					dynamoComponentDeployment: betaDCD(t, &v1alpha1.DynamoComponentDeployment{
						Name:      "service1",
						Namespace: "default",
						Spec: v1alpha1.DynamoComponentDeploymentSpec{
							DynamoComponentDeploymentSharedSpec: v1alpha1.DynamoComponentDeploymentSharedSpec{
								ServiceName:     "service1",
								DynamoNamespace: &[]string{"default"}[0],
								ComponentType:   commonconsts.ComponentTypeFrontend,
								Ingress: &v1alpha1.IngressSpec{
									Enabled:               true,
									Host:                  "someservice",
									UseVirtualService:     true,
									VirtualServiceGateway: &[]string{"istio-system/ingress-alb"}[0],
								},
							},
						},
					}),
				},
			},
			want: &networkingv1beta1.VirtualService{
				Name:      "service1",
				Namespace: "default",
				Spec: istioNetworking.VirtualService{
					Hosts:    []string{"someservice.local"},
					Gateways: []string{"istio-system/ingress-alb"},
					Http: []*istioNetworking.HTTPRoute{
						{
							Match: []*istioNetworking.HTTPMatchRequest{
								{
									Uri: &istioNetworking.StringMatch{
										MatchType: &istioNetworking.StringMatch_Prefix{Prefix: "/"},
									},
								},
							},
							Route: []*istioNetworking.HTTPRouteDestination{
								{
									Destination: &istioNetworking.Destination{
										Host: "service1",
										Port: &istioNetworking.PortSelector{
											Number: commonconsts.DynamoServicePort,
										},
									},
								},
							},
						},
					},
				},
			},
			want1:   false,
			wantErr: false,
		},
		{
			name:   "generate virtual service, disabled with dotted name",
			fields: fields{},
			args: args{
				ctx: context.Background(),
				opt: generateResourceOption{
					dynamoComponentDeployment: betaDCD(t, &v1alpha1.DynamoComponentDeployment{
						Name:      testDottedDCDName,
						Namespace: "default",
						Spec: v1alpha1.DynamoComponentDeploymentSpec{
							DynamoComponentDeploymentSharedSpec: v1alpha1.DynamoComponentDeploymentSharedSpec{
								ServiceName:     "service1",
								DynamoNamespace: &[]string{"default"}[0],
								ComponentType:   commonconsts.ComponentTypeFrontend,
								Ingress: &v1alpha1.IngressSpec{
									Enabled: false,
								},
							},
						},
					}),
				},
			},
			want: &networkingv1beta1.VirtualService{
				Name:      testNormalizedDCDName,
				Namespace: "default",
			},
			want1:   true,
			wantErr: false,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			g := gomega.NewGomegaWithT(t)
			r := &DynamoComponentDeploymentReconciler{}
			got, got1, err := r.generateVirtualService(tt.args.ctx, tt.args.opt)
			if (err != nil) != tt.wantErr {
				t.Errorf("DynamoComponentDeploymentReconciler.generateVirtualService() error = %v, wantErr %v", err, tt.wantErr)
				return
			}
			g.Expect(got).To(gomega.Equal(tt.want))
			g.Expect(got1).To(gomega.Equal(tt.want1))
		})
	}
}

func TestDynamoComponentDeploymentReconciler_generateService_DottedDeleteStub(t *testing.T) {
	r := &DynamoComponentDeploymentReconciler{Config: &configv1alpha1.OperatorConfiguration{}}
	service, toDelete, err := r.generateService(context.Background(), generateResourceOption{
		dynamoComponentDeployment: betaDCD(t, &v1alpha1.DynamoComponentDeployment{
			Name:      testDottedDCDName,
			Namespace: "default",
			Spec: v1alpha1.DynamoComponentDeploymentSpec{
				DynamoComponentDeploymentSharedSpec: v1alpha1.DynamoComponentDeploymentSharedSpec{
					ServiceName:     "service1",
					DynamoNamespace: &[]string{"default"}[0],
					ComponentType:   commonconsts.ComponentTypeWorker,
				},
			},
		}),
	})
	require.NoError(t, err)
	require.True(t, toDelete)
	require.Equal(t, testNormalizedDCDName, service.Name)
}

func TestStandaloneDCDServiceRenderingCharacterization(t *testing.T) {
	t.Log("Arrange a standalone frontend DCD and its service-rendering configuration")
	dcd := &v1beta1.DynamoComponentDeployment{
		Name:      "frontend",
		Namespace: "default",
		UID:       "frontend-uid",
		Labels: map[string]string{
			commonconsts.KubeLabelDynamoComponent: "frontend",
			commonconsts.KubeLabelDynamoNamespace: "dynamo-graph",
		},
		Spec: v1beta1.DynamoComponentDeploymentSpec{
			DynamoComponentDeploymentSharedSpec: v1beta1.DynamoComponentDeploymentSharedSpec{
				ComponentName: "frontend",
				ComponentType: v1beta1.ComponentTypeFrontend,
			},
		},
	}
	r := &DynamoComponentDeploymentReconciler{
		Config: &configv1alpha1.OperatorConfiguration{},
	}

	t.Log("Act through the existing standalone DCD Service renderer")
	service, toDelete, err := r.generateService(context.Background(), generateResourceOption{
		dynamoComponentDeployment: dcd,
	})
	require.NoError(t, err)
	require.False(t, toDelete)

	t.Log("Assert standalone DCD naming, selector, port, and propagated metadata")
	require.Equal(t, "frontend", service.Name)
	require.Equal(t, dcd.Namespace, service.Namespace)
	require.Equal(t, map[string]string{
		commonconsts.KubeLabelDynamoComponentType: commonconsts.ComponentTypeFrontend,
		commonconsts.KubeLabelDynamoNamespace:     "dynamo-graph",
		commonconsts.KubeLabelDynamoComponent:     "frontend",
	}, service.Spec.Selector)
	require.Equal(t, commonconsts.DynamoServicePortName, service.Spec.Ports[0].Name)
	require.Equal(t, int32(commonconsts.DynamoServicePort), service.Spec.Ports[0].Port)
	require.Equal(t, dynamo.GetDCDKubeLabels(dcd), service.Labels)
	require.Equal(t, dynamo.GetDCDKubeAnnotations(dcd), service.Annotations)
}

func TestDynamoComponentDeploymentReconciler_LWSNameDoesNotCollideWithComponentService(t *testing.T) {
	t.Log("Build a multinode DCD and the dependencies shared by reconciliation and rendering")
	s := scheme.Scheme
	require.NoError(t, v1alpha1.AddToScheme(s))
	require.NoError(t, corev1.AddToScheme(s))
	require.NoError(t, leaderworkersetv1.AddToScheme(s))

	replicas := int32(1)
	dcd := betaDCD(t, &v1alpha1.DynamoComponentDeployment{
		Name:      "vllm-disagg-decode-4e5bb2af",
		Namespace: "default",
		Spec: v1alpha1.DynamoComponentDeploymentSpec{
			BackendFramework: string(dynamo.BackendFrameworkVLLM),
			DynamoComponentDeploymentSharedSpec: v1alpha1.DynamoComponentDeploymentSharedSpec{
				ServiceName:     "decode",
				DynamoNamespace: new("default"),
				ComponentType:   commonconsts.ComponentTypeDecode,
				Replicas:        &replicas,
				Multinode: &v1alpha1.MultinodeSpec{
					NodeCount: 2,
				},
				Resources: &v1alpha1.Resources{
					Limits: &v1alpha1.ResourceItem{
						GPU: "1",
					},
				},
				ExtraPodSpec: &v1alpha1.ExtraPodSpec{
					MainContainer: &corev1.Container{
						Image:   "test-image:latest",
						Command: []string{"python3"},
						Args:    []string{"-m", "dynamo.vllm"},
					},
				},
			},
		},
	})

	r := &DynamoComponentDeploymentReconciler{
		Client: fake.NewClientBuilder().
			WithScheme(s).
			WithObjects(dcd, &corev1.ServiceAccount{
				Name:      "default-test-sa",
				Namespace: "default",
				Labels: map[string]string{
					commonconsts.KubeLabelDynamoComponentPod: commonconsts.KubeLabelValueTrue,
				},
			}).
			Build(),
		Config: &configv1alpha1.OperatorConfiguration{
			Discovery: configv1alpha1.DiscoveryConfiguration{Backend: configv1alpha1.DiscoveryBackendKubernetes},
		},
		RuntimeConfig: &controller_common.RuntimeConfig{},
		DockerSecretRetriever: &mockDockerSecretRetriever{
			GetSecretsFunc: func(namespace, imageName string) ([]string, error) {
				return nil, nil
			},
		},
	}

	t.Log("Render the reusable component Service and multinode pod templates directly")
	renderer := newDCDWorkloadRenderer(r.Client, r.Config, r.RuntimeConfig, r.DockerSecretRetriever)
	renderedService, renderedServiceToDelete, err := renderer.generateService(context.Background(), dcd)
	require.NoError(t, err)
	require.False(t, renderedServiceToDelete)
	renderedLeaderTemplate, renderedWorkerTemplate, err := renderer.renderMultinodePodTemplateSpecs(context.Background(), dcd)
	require.NoError(t, err)

	t.Log("Compose the same resources through the DCD controller")
	service, toDelete, err := r.generateService(context.Background(), generateResourceOption{dynamoComponentDeployment: dcd})
	require.NoError(t, err)
	require.False(t, toDelete)

	lws, toDelete, err := r.generateLeaderWorkerSet(context.Background(), generateResourceOption{dynamoComponentDeployment: dcd}, leaderworkerset.Name(dcd.Name))
	require.NoError(t, err)
	require.False(t, toDelete)

	t.Log("Verify controller composition preserves the reusable renderer output")
	require.Equal(t, renderedService, service)
	require.Equal(t, renderedLeaderTemplate, lws.Spec.LeaderWorkerTemplate.LeaderTemplate)
	require.Equal(t, *renderedWorkerTemplate, lws.Spec.LeaderWorkerTemplate.WorkerTemplate)
	require.Equal(t, "vllm-disagg-decode-4e5bb2af", service.Name)
	require.Equal(t, "vllm-disagg-decode-4e5bb2af-0", lws.Name)
	require.NotEqual(t, service.Name, lws.Name)
}

// multinodeLWSTestDCD builds a two-node multinode DCD with the given name.
func multinodeLWSTestDCD(t *testing.T, name string) *v1beta1.DynamoComponentDeployment {
	t.Helper()
	replicas := int32(1)
	dcd := betaDCD(t, &v1alpha1.DynamoComponentDeployment{
		Name:      name,
		Namespace: "default",
		Spec: v1alpha1.DynamoComponentDeploymentSpec{
			BackendFramework: string(dynamo.BackendFrameworkSGLang),
			DynamoComponentDeploymentSharedSpec: v1alpha1.DynamoComponentDeploymentSharedSpec{
				ServiceName:     "PrefillWorker",
				DynamoNamespace: new("default"),
				ComponentType:   commonconsts.ComponentTypePrefill,
				Replicas:        &replicas,
				Multinode:       &v1alpha1.MultinodeSpec{NodeCount: 2},
				Resources:       &v1alpha1.Resources{Limits: &v1alpha1.ResourceItem{GPU: "1"}},
				ExtraPodSpec: &v1alpha1.ExtraPodSpec{
					MainContainer: &corev1.Container{
						Image:   "test-image:latest",
						Command: []string{"python3"},
						Args:    []string{"-m", "dynamo.sglang"},
					},
				},
			},
		},
	})
	dcd.UID = types.UID(name + "-uid")
	return dcd
}

func multinodeLWSTestReconciler(objects ...client.Object) *DynamoComponentDeploymentReconciler {
	objects = append(objects, &corev1.ServiceAccount{
		Name:      "default-test-sa",
		Namespace: "default",
		Labels: map[string]string{
			commonconsts.KubeLabelDynamoComponentPod: commonconsts.KubeLabelValueTrue,
		},
	})
	kubeClient := fake.NewClientBuilder().WithScheme(scheme.Scheme).WithObjects(objects...).WithStatusSubresource(objects...).Build()
	return &DynamoComponentDeploymentReconciler{
		Client:        kubeClient,
		APIReader:     kubeClient,
		Recorder:      events.NewFakeRecorder(100),
		Config:        &configv1alpha1.OperatorConfiguration{},
		RuntimeConfig: &controller_common.RuntimeConfig{},
		DockerSecretRetriever: &mockDockerSecretRetriever{
			GetSecretsFunc: func(namespace, imageName string) ([]string, error) { return nil, nil },
		},
	}
}

// controller-revision-hash=<statefulset>-<10-char hash> must fit 63 chars for
// the leader StatefulSet <lws> and each worker StatefulSet <lws>-<groupIndex>.
func TestDynamoComponentDeploymentReconciler_LeaderWorkerSetNameFitsStatefulSetRevisionLabels(t *testing.T) {
	require.NoError(t, leaderworkersetv1.AddToScheme(scheme.Scheme))
	maxRevisionHash := strings.Repeat("9", 10)

	tests := []struct {
		name    string
		dcdName string
	}{
		{name: "ticket prefill worker", dcdName: "kimi-k3-sglang-gb200-disagg-agentic-prefillworker-978c2008"},
		{name: "ticket decode worker", dcdName: "kimi-k3-sglang-gb200-disagg-agentic-decodeworker-978c2008"},
		{name: "longest name that fits every group", dcdName: strings.Repeat("a", 43)},
		{name: "first name requiring shortening", dcdName: strings.Repeat("a", 44)},
		{name: "old one-digit boundary", dcdName: strings.Repeat("a", 48)},
		{name: "one character over the boundary", dcdName: strings.Repeat("a", 49)},
		{name: "short name", dcdName: "test-component"},
	}

	lwsNames := map[string]string{}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Log("Render the workload twice to check stable, distinct names")
			dcd := multinodeLWSTestDCD(t, tt.dcdName)
			r := multinodeLWSTestReconciler(dcd)

			lws, toDelete, err := r.generateLeaderWorkerSet(context.Background(), generateResourceOption{dynamoComponentDeployment: dcd}, leaderworkerset.Name(dcd.Name))
			require.NoError(t, err)
			require.False(t, toDelete)
			again, _, err := r.generateLeaderWorkerSet(context.Background(), generateResourceOption{dynamoComponentDeployment: dcd}, leaderworkerset.Name(dcd.Name))
			require.NoError(t, err)
			require.Equal(t, lws.Name, again.Name, "LWS name must be deterministic")
			require.NotEqual(t, tt.dcdName, lws.Name, "LWS name must not collide with the component Service name")
			require.Empty(t, validation.IsDNS1035Label(lws.Name))

			t.Log("Validate revision labels at the first, two-digit, and largest group indexes")
			legacyName := tt.dcdName + "-0"
			fitsLegacy := len(legacyName)+len("-999999-")+len(maxRevisionHash) <= validation.LabelValueMaxLength
			groupIndexes := []string{"0", "10", "999999"}
			if fitsLegacy {
				require.Equal(t, legacyName, lws.Name, "names that already fit must not change")
			}

			statefulSetNames := []string{lws.Name}
			for _, groupIndex := range groupIndexes {
				statefulSetNames = append(statefulSetNames, lws.Name+"-"+groupIndex)
			}
			for _, statefulSetName := range statefulSetNames {
				require.Empty(t, validation.IsDNS1123Label(statefulSetName), statefulSetName)
				revisionLabel := statefulSetName + "-" + maxRevisionHash
				require.Empty(t, validation.IsValidLabelValue(revisionLabel),
					"controller-revision-hash %q is %d characters", revisionLabel, len(revisionLabel))
			}
			lwsNames[tt.dcdName] = lws.Name
		})
	}

	require.NotEqual(t,
		lwsNames["kimi-k3-sglang-gb200-disagg-agentic-prefillworker-978c2008"],
		lwsNames["kimi-k3-sglang-gb200-disagg-agentic-decodeworker-978c2008"])
}

// Test_reconcileLeaderWorkerSetResources_DeletesOversizedLegacyLeaderWorkerSet
// checks migration and scaling without interrupting supported or serving legacy workers.
func Test_reconcileLeaderWorkerSetResources_DeletesOversizedLegacyLeaderWorkerSet(t *testing.T) {
	require.NoError(t, leaderworkersetv1.AddToScheme(scheme.Scheme))
	const dcdName = "kimi-k3-sglang-gb200-disagg-agentic-prefillworker-978c2008"
	tests := []struct {
		name               string
		dcdName            string
		readyReplicas      int32
		ownedByDCD         bool
		failReplacementLWS bool
		replacementExists  bool
		wantLegacyGone     bool
		legacyBecomesReady bool
		foreignReplacement bool
	}{
		{name: "legacy LWS controlled by the DCD is deleted", ownedByDCD: true, wantLegacyGone: true},
		{name: "legacy LWS controlled by another object is kept", ownedByDCD: false, wantLegacyGone: false},
		{name: "legacy LWS is kept when the replacement fails to sync", ownedByDCD: true, failReplacementLWS: true, wantLegacyGone: false},
		{name: "serving 51-character legacy LWS is kept", dcdName: strings.Repeat("a", 49), readyReplicas: 1, ownedByDCD: true, replacementExists: true},
		{name: "serving 52-character legacy LWS is kept", dcdName: strings.Repeat("a", 50), readyReplicas: 1, ownedByDCD: true, replacementExists: true},
		{name: "partly serving legacy LWS is kept", readyReplicas: 1, ownedByDCD: true, replacementExists: true},
		{name: "old 50-character name is kept even while unready", dcdName: strings.Repeat("a", 48), ownedByDCD: true, replacementExists: true},
		{name: "legacy becomes ready while replacement is created", dcdName: strings.Repeat("a", 49), ownedByDCD: true, legacyBecomesReady: true},
		{name: "serving legacy keeps another component's replacement", readyReplicas: 1, ownedByDCD: true, replacementExists: true, foreignReplacement: true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Log("Create an existing legacy LWS and an unready replacement")
			ctx := context.Background()
			name := dcdName
			if tt.dcdName != "" {
				name = tt.dcdName
			}
			dcd := multinodeLWSTestDCD(t, name)
			legacyName := legacyLeaderWorkerSetName(name)
			legacy := &leaderworkersetv1.LeaderWorkerSet{
				Name: legacyName, Namespace: "default",
				Status: leaderworkersetv1.LeaderWorkerSetStatus{ReadyReplicas: tt.readyReplicas},
			}
			if tt.ownedByDCD {
				legacy.OwnerReferences = []metav1.OwnerReference{
					*metav1.NewControllerRef(dcd, v1beta1.GroupVersion.WithKind("DynamoComponentDeployment")),
				}
			} else {
				other := multinodeLWSTestDCD(t, "other-component")
				legacy.OwnerReferences = []metav1.OwnerReference{
					*metav1.NewControllerRef(other, v1beta1.GroupVersion.WithKind("DynamoComponentDeployment")),
				}
			}
			replacement := &leaderworkersetv1.LeaderWorkerSet{Name: leaderworkerset.Name(dcd.Name), Namespace: "default"}
			replacement.OwnerReferences = []metav1.OwnerReference{
				*metav1.NewControllerRef(dcd, v1beta1.GroupVersion.WithKind("DynamoComponentDeployment")),
			}
			if tt.foreignReplacement {
				other := multinodeLWSTestDCD(t, "replacement-owner")
				replacement.OwnerReferences = []metav1.OwnerReference{
					*metav1.NewControllerRef(other, v1beta1.GroupVersion.WithKind("DynamoComponentDeployment")),
				}
			}
			r := multinodeLWSTestReconciler(dcd, legacy)
			if tt.replacementExists {
				r = multinodeLWSTestReconciler(dcd, legacy, replacement)
			}
			if tt.failReplacementLWS || tt.legacyBecomesReady {
				r.Client = interceptor.NewClient(r.Client.(client.WithWatch), interceptor.Funcs{
					Create: func(ctx context.Context, c client.WithWatch, obj client.Object, opts ...client.CreateOption) error {
						if _, ok := obj.(*leaderworkersetv1.LeaderWorkerSet); ok {
							if tt.failReplacementLWS {
								return errors.New("injected LeaderWorkerSet create failure")
							}
							if err := c.Create(ctx, obj, opts...); err != nil {
								return err
							}

							// Expose legacy readiness between replacement sync and cleanup.
							current := &leaderworkersetv1.LeaderWorkerSet{}
							if err := c.Get(ctx, client.ObjectKeyFromObject(legacy), current); err != nil {
								return err
							}
							current.Status.ReadyReplicas = 1
							return c.Status().Update(ctx, current)
						}
						return c.Create(ctx, obj, opts...)
					},
				})
			}

			t.Log("Reconcile without deleting serving or previously supported legacy workers")
			result, err := r.reconcileLeaderWorkerSetResources(ctx, dcd)
			boundedName := leaderworkerset.Name(dcd.Name)
			require.NotEqual(t, legacyName, boundedName)
			if tt.failReplacementLWS {
				require.Error(t, err)
			} else {
				require.NoError(t, err)
			}

			t.Log("Reconcile again after readiness changes to converge on one managed LWS")
			if tt.legacyBecomesReady {
				for range 3 {
					result, err = r.reconcileLeaderWorkerSetResources(ctx, dcd)
					require.NoError(t, err)
				}
			}
			if !tt.failReplacementLWS {
				err = r.Get(ctx, client.ObjectKeyFromObject(replacement), &leaderworkersetv1.LeaderWorkerSet{})
				if tt.ownedByDCD && !tt.wantLegacyGone && !tt.foreignReplacement {
					require.True(t, k8serrors.IsNotFound(err), "unused replacement should be deleted, got %v", err)
				} else {
					require.NoError(t, err)
				}
			}

			t.Log("Check legacy ownership and serving groups still control cleanup")
			if tt.ownedByDCD && !tt.failReplacementLWS && !tt.wantLegacyGone {
				require.Equal(t, []string{legacyName}, result.serviceReplicaStatus.ComponentNames)
			}

			if !tt.failReplacementLWS {
				t.Log("Scale past group index 9 without renaming the selected LWS")
				dcd.Spec.Replicas = new(int32(11))
				again, err := r.reconcileLeaderWorkerSetResources(ctx, dcd)
				require.NoError(t, err)
				require.Equal(t, result.serviceReplicaStatus.ComponentNames, again.serviceReplicaStatus.ComponentNames)
			}
			err = r.Get(ctx, types.NamespacedName{Name: legacyName, Namespace: "default"}, &leaderworkersetv1.LeaderWorkerSet{})
			if tt.wantLegacyGone {
				require.True(t, k8serrors.IsNotFound(err), "legacy LWS should be deleted, got %v", err)
			} else {
				require.NoError(t, err)
			}
		})
	}
}

func TestDynamoComponentDeploymentReconciler_LegacyAlphaWorkloadComponentType(t *testing.T) {
	s := scheme.Scheme
	require.NoError(t, v1alpha1.AddToScheme(s))
	require.NoError(t, appsv1.AddToScheme(s))
	require.NoError(t, corev1.AddToScheme(s))

	dcd := betaDCD(t, &v1alpha1.DynamoComponentDeployment{
		Name:      "qwen-vllmdecodeworker-db6b6891",
		Namespace: "default",
		Labels: map[string]string{
			commonconsts.KubeLabelDynamoGraphDeploymentName: "qwen",
			commonconsts.KubeLabelDynamoWorkerHash:          "db6b6891",
			commonconsts.KubeLabelDynamoComponentType:       commonconsts.ComponentTypeDecode,
		},
		Spec: v1alpha1.DynamoComponentDeploymentSpec{
			BackendFramework: string(dynamo.BackendFrameworkVLLM),
			DynamoComponentDeploymentSharedSpec: v1alpha1.DynamoComponentDeploymentSharedSpec{
				ServiceName:      "VllmDecodeWorker",
				ComponentType:    commonconsts.ComponentTypeWorker,
				SubComponentType: commonconsts.ComponentTypeDecode,
				DynamoNamespace:  new("default"),
				ExtraPodSpec: &v1alpha1.ExtraPodSpec{
					MainContainer: &corev1.Container{
						Name:  commonconsts.MainContainerName,
						Image: "test-image:latest",
					},
				},
			},
		},
	})
	require.Equal(t, v1beta1.ComponentTypeDecode, dcd.Spec.ComponentType)

	existingDeployment := &appsv1.Deployment{
		Name:      "qwen-vllmdecodeworker-db6b6891",
		Namespace: "default",
		Spec: appsv1.DeploymentSpec{
			Template: corev1.PodTemplateSpec{
				ObjectMeta: metav1.ObjectMeta{
					Labels: map[string]string{
						commonconsts.KubeLabelDynamoComponentType:    commonconsts.ComponentTypeWorker,
						commonconsts.KubeLabelDynamoSubComponentType: commonconsts.ComponentTypeDecode,
					},
				},
			},
		},
	}

	r := &DynamoComponentDeploymentReconciler{
		Client: fake.NewClientBuilder().
			WithScheme(s).
			WithObjects(dcd, existingDeployment).
			Build(),
		Config: &configv1alpha1.OperatorConfiguration{
			Discovery: configv1alpha1.DiscoveryConfiguration{Backend: configv1alpha1.DiscoveryBackendKubernetes},
		},
		RuntimeConfig: &controller_common.RuntimeConfig{},
		DockerSecretRetriever: &mockDockerSecretRetriever{
			GetSecretsFunc: func(namespace, imageName string) ([]string, error) {
				return nil, nil
			},
		},
	}

	podTemplate, err := r.workloadRenderer().generatePodTemplateSpec(
		context.Background(),
		dcd,
		dynamo.RoleMain,
		noContainerGPUs(),
	)
	require.NoError(t, err)
	require.Equal(t, commonconsts.ComponentTypeWorker, podTemplate.Labels[commonconsts.KubeLabelDynamoComponentType])
	require.Equal(t, commonconsts.ComponentTypeDecode, podTemplate.Labels[commonconsts.KubeLabelDynamoSubComponentType])

	env := map[string]string{}
	for _, item := range podTemplate.Spec.Containers[0].Env {
		env[item.Name] = item.Value
	}
	require.Equal(t, commonconsts.ComponentTypeWorker, env[commonconsts.DynamoComponentEnvVar])
	require.Equal(t, "db6b6891", env[commonconsts.DynamoNamespaceWorkerSuffixEnvVar])

	service, toDelete, err := r.generateService(context.Background(), generateResourceOption{dynamoComponentDeployment: dcd})
	require.NoError(t, err)
	require.False(t, toDelete)
	require.Equal(t, commonconsts.ComponentTypeWorker, service.Spec.Selector[commonconsts.KubeLabelDynamoComponentType])
}

func TestDynamoComponentDeploymentReconciler_LegacyAlphaWorkloadComponentTypeWithoutWorkerHash(t *testing.T) {
	s := scheme.Scheme
	require.NoError(t, v1beta1.AddToScheme(s))
	require.NoError(t, appsv1.AddToScheme(s))

	dcd := &v1beta1.DynamoComponentDeployment{
		Name:      "qwen-vllmdecodeworker",
		Namespace: "default",
		Labels: map[string]string{
			commonconsts.KubeLabelDynamoGraphDeploymentName: "qwen",
			commonconsts.KubeLabelDynamoComponentType:       commonconsts.ComponentTypeDecode,
		},
		Spec: v1beta1.DynamoComponentDeploymentSpec{
			DynamoComponentDeploymentSharedSpec: v1beta1.DynamoComponentDeploymentSharedSpec{
				ComponentName: "VllmDecodeWorker",
				ComponentType: v1beta1.ComponentTypeDecode,
			},
		},
	}
	existingDeployment := &appsv1.Deployment{
		Name:      dcd.Name,
		Namespace: dcd.Namespace,
		Spec: appsv1.DeploymentSpec{
			Template: corev1.PodTemplateSpec{
				ObjectMeta: metav1.ObjectMeta{
					Labels: map[string]string{
						commonconsts.KubeLabelDynamoComponentType:    commonconsts.ComponentTypeWorker,
						commonconsts.KubeLabelDynamoSubComponentType: commonconsts.ComponentTypeDecode,
					},
				},
			},
		},
	}
	r := &DynamoComponentDeploymentReconciler{
		Client: fake.NewClientBuilder().
			WithScheme(s).
			WithObjects(dcd, existingDeployment).
			Build(),
	}

	componentType, err := r.getDCDWorkloadComponentType(context.Background(), dcd)
	require.NoError(t, err)
	require.Equal(t, commonconsts.ComponentTypeWorker, componentType)
}

// TestDynamoComponentDeploymentReconciler_LegacyAlphaWorkloadComponentTypeFromLeaderWorkerSet
// checks that a long legacy LWS preserves worker identity without a Service fallback.
func TestDynamoComponentDeploymentReconciler_LegacyAlphaWorkloadComponentTypeFromLeaderWorkerSet(t *testing.T) {
	t.Log("Create a long legacy LWS whose worker identity has no Service fallback")
	s := scheme.Scheme
	require.NoError(t, v1beta1.AddToScheme(s))
	require.NoError(t, leaderworkersetv1.AddToScheme(s))

	dcd := &v1beta1.DynamoComponentDeployment{
		Name:      strings.Repeat("a", 49),
		Namespace: "default",
		Labels: map[string]string{
			commonconsts.KubeLabelDynamoGraphDeploymentName: "qwen",
			commonconsts.KubeLabelDynamoComponentType:       commonconsts.ComponentTypeDecode,
		},
		Spec: v1beta1.DynamoComponentDeploymentSpec{
			DynamoComponentDeploymentSharedSpec: v1beta1.DynamoComponentDeploymentSharedSpec{
				ComponentName: "VllmDecodeWorker",
				ComponentType: v1beta1.ComponentTypeDecode,
				Multinode:     &v1beta1.MultinodeSpec{NodeCount: 2},
				Roles: []v1beta1.ComponentRoleSpec{
					{
						Name: v1beta1.ComponentRoleLeader,
						PodTemplate: &corev1.PodTemplateSpec{Spec: corev1.PodSpec{Containers: []corev1.Container{{
							Name: commonconsts.MainContainerName, Image: "leader:latest", Args: []string{"serve"},
						}}}},
					},
					{
						Name: v1beta1.ComponentRoleWorker,
						PodTemplate: &corev1.PodTemplateSpec{Spec: corev1.PodSpec{Containers: []corev1.Container{{
							Name: commonconsts.MainContainerName, Image: "worker:latest", Args: []string{"serve"},
						}}}},
					},
				},
			},
		},
	}
	existingLeaderWorkerSet := &leaderworkersetv1.LeaderWorkerSet{
		Name:      legacyLeaderWorkerSetName(dcd.Name),
		Namespace: dcd.Namespace,
		Spec: leaderworkersetv1.LeaderWorkerSetSpec{
			LeaderWorkerTemplate: leaderworkersetv1.LeaderWorkerTemplate{
				WorkerTemplate: corev1.PodTemplateSpec{
					ObjectMeta: metav1.ObjectMeta{
						Labels: map[string]string{
							commonconsts.KubeLabelDynamoComponentType:    commonconsts.ComponentTypeWorker,
							commonconsts.KubeLabelDynamoSubComponentType: commonconsts.ComponentTypeDecode,
						},
					},
				},
			},
		},
	}
	r := &DynamoComponentDeploymentReconciler{
		Client: fake.NewClientBuilder().
			WithScheme(s).
			WithObjects(dcd, existingLeaderWorkerSet).
			Build(),
		Config:        &configv1alpha1.OperatorConfiguration{},
		RuntimeConfig: &controller_common.RuntimeConfig{Gate: features.Gates{LWS: true}},
		DockerSecretRetriever: &mockDockerSecretRetriever{
			GetSecretsFunc: func(namespace, imageName string) ([]string, error) { return nil, nil },
		},
	}

	t.Log("Resolve worker identity and render both pod roles with the same identity")
	componentType, err := r.getDCDWorkloadComponentType(context.Background(), dcd)
	require.NoError(t, err)
	require.Equal(t, commonconsts.ComponentTypeWorker, componentType)

	leaderTemplate, workerTemplate, err := r.workloadRenderer().renderMultinodePodTemplateSpecs(context.Background(), dcd)
	require.NoError(t, err)
	for _, podTemplate := range []*corev1.PodTemplateSpec{leaderTemplate, workerTemplate} {
		require.Equal(t, commonconsts.ComponentTypeWorker,
			podTemplate.Labels[commonconsts.KubeLabelDynamoComponentType])
		require.Equal(t, commonconsts.ComponentTypeDecode,
			podTemplate.Labels[commonconsts.KubeLabelDynamoSubComponentType])
	}
}

func TestDynamoComponentDeploymentReconciler_BetaPrefillWorkloadComponentType(t *testing.T) {
	s := scheme.Scheme
	require.NoError(t, v1beta1.AddToScheme(s))
	require.NoError(t, corev1.AddToScheme(s))

	dcd := &v1beta1.DynamoComponentDeployment{
		Name:      "qwen-prefill-db6b6891",
		Namespace: "default",
		Labels: map[string]string{
			commonconsts.KubeLabelDynamoGraphDeploymentName: "qwen",
			commonconsts.KubeLabelDynamoWorkerHash:          "db6b6891",
			commonconsts.KubeLabelDynamoComponentType:       commonconsts.ComponentTypePrefill,
		},
		Spec: v1beta1.DynamoComponentDeploymentSpec{
			BackendFramework: string(dynamo.BackendFrameworkVLLM),
			DynamoComponentDeploymentSharedSpec: v1beta1.DynamoComponentDeploymentSharedSpec{
				ComponentName: "prefill",
				ComponentType: v1beta1.ComponentTypePrefill,
				PodTemplate:   &corev1.PodTemplateSpec{},
			},
		},
	}

	parentDGD := &v1beta1.DynamoGraphDeployment{
		Name:      "qwen",
		Namespace: "default",
		Annotations: map[string]string{
			commonconsts.AnnotationCurrentWorkerHash:   "db6b6891",
			commonconsts.AnnotationCurrentWorkerHashV2: "ea91a23f",
		},
	}

	r := &DynamoComponentDeploymentReconciler{
		Client: fake.NewClientBuilder().
			WithScheme(s).
			WithObjects(dcd, parentDGD).
			Build(),
		Config: &configv1alpha1.OperatorConfiguration{
			Discovery: configv1alpha1.DiscoveryConfiguration{Backend: configv1alpha1.DiscoveryBackendKubernetes},
		},
		RuntimeConfig: &controller_common.RuntimeConfig{},
		DockerSecretRetriever: &mockDockerSecretRetriever{
			GetSecretsFunc: func(namespace, imageName string) ([]string, error) {
				return nil, nil
			},
		},
	}

	podTemplate, err := r.workloadRenderer().generatePodTemplateSpec(
		context.Background(),
		dcd,
		dynamo.RoleMain,
		noContainerGPUs(),
	)
	require.NoError(t, err)
	require.Equal(t, commonconsts.ComponentTypePrefill, podTemplate.Labels[commonconsts.KubeLabelDynamoComponentType])

	env := map[string]string{}
	for _, item := range podTemplate.Spec.Containers[0].Env {
		env[item.Name] = item.Value
	}
	require.Equal(t, commonconsts.ComponentTypePrefill, env[commonconsts.DynamoComponentEnvVar])

	service, toDelete, err := r.generateService(context.Background(), generateResourceOption{dynamoComponentDeployment: dcd})
	require.NoError(t, err)
	require.False(t, toDelete)
	require.Equal(t, commonconsts.ComponentTypePrefill, service.Spec.Selector[commonconsts.KubeLabelDynamoComponentType])
}

func TestDynamoComponentDeploymentReconciler_getKubeAnnotations_DropsOperatorOriginVersion(t *testing.T) {
	dcd := &v1beta1.DynamoComponentDeployment{
		Spec: v1beta1.DynamoComponentDeploymentSpec{
			DynamoComponentDeploymentSharedSpec: v1beta1.DynamoComponentDeploymentSharedSpec{
				PodTemplate: &corev1.PodTemplateSpec{
					Annotations: map[string]string{
						commonconsts.KubeAnnotationDynamoOperatorOriginVersion: "1.2.0",
						commonconsts.KubeAnnotationDynamoDiscoveryBackend:      "kubernetes",
					},
				},
			},
		},
	}

	annotations := dynamo.GetDCDKubeAnnotations(dcd)

	require.NotContains(t, annotations, commonconsts.KubeAnnotationDynamoOperatorOriginVersion)
	require.Equal(t, "kubernetes", annotations[commonconsts.KubeAnnotationDynamoDiscoveryBackend])
}

func TestGetResourceAnnotations_PodTemplateOverridesPreservedAlpha(t *testing.T) {
	dcd := betaDCD(t, &v1alpha1.DynamoComponentDeployment{
		Name:      "test-dcd",
		Namespace: "default",
		Spec: v1alpha1.DynamoComponentDeploymentSpec{
			DynamoComponentDeploymentSharedSpec: v1alpha1.DynamoComponentDeploymentSharedSpec{
				ServiceName: "test-dcd",
				Annotations: map[string]string{
					KubeAnnotationDeploymentStrategy: "Recreate",
					"legacy-only":                    "kept",
				},
			},
		},
	})
	if dcd.Spec.PodTemplate == nil {
		dcd.Spec.PodTemplate = &corev1.PodTemplateSpec{}
	}
	dcd.Spec.PodTemplate.Annotations = map[string]string{
		KubeAnnotationDeploymentStrategy:              "RollingUpdate",
		KubeAnnotationDeploymentRollingUpdateMaxSurge: "50%",
	}

	annotations := getResourceAnnotations(dcd)

	require.Equal(t, "RollingUpdate", annotations[KubeAnnotationDeploymentStrategy])
	require.Equal(t, "50%", annotations[KubeAnnotationDeploymentRollingUpdateMaxSurge])
	require.Equal(t, "kept", annotations["legacy-only"])
}

type mockDockerSecretRetriever struct {
	GetSecretsFunc func(namespace, imageName string) ([]string, error)
}

func (m *mockDockerSecretRetriever) GetSecrets(namespace, imageName string) ([]string, error) {
	return m.GetSecretsFunc(namespace, imageName)
}

// TestDynamoComponentDeploymentReconciler_generateLeaderWorkerSet checks that the
// selected workload name and desired replica count reach the rendered resource.
func TestDynamoComponentDeploymentReconciler_generateLeaderWorkerSet(t *testing.T) {
	var limit = new(resource.MustParse("250Mi"))
	limit.SetMilli(new(resource.MustParse("1Gi")).MilliValue() / 2)
	type fields struct {
		Client                client.Client
		Recorder              events.EventRecorder
		Config                *configv1alpha1.OperatorConfiguration
		RuntimeConfig         *controller_common.RuntimeConfig
		DockerSecretRetriever *mockDockerSecretRetriever
	}
	type args struct {
		ctx context.Context
		opt generateResourceOption
		// Add expected ServiceAccountName if you want to verify it's picked up
		// For now, we'll ensure a default one exists for the happy path
		mockServiceAccounts []client.Object
	}
	tests := []struct {
		name    string
		fields  fields
		args    args
		want    *leaderworkersetv1.LeaderWorkerSet
		want1   bool // toDelete
		wantErr bool
	}{
		{
			name: "generateLeaderWorkerSet - nominal case",
			fields: fields{
				Recorder:      events.NewFakeRecorder(100),
				Config:        &configv1alpha1.OperatorConfiguration{},
				RuntimeConfig: &controller_common.RuntimeConfig{},
				DockerSecretRetriever: &mockDockerSecretRetriever{
					GetSecretsFunc: func(namespace, imageName string) ([]string, error) {
						return []string{}, nil
					},
				},
			},
			args: args{
				ctx: context.Background(),
				opt: generateResourceOption{
					dynamoComponentDeployment: betaDCD(t, &v1alpha1.DynamoComponentDeployment{
						Name:      "test-lws-deploy",
						Namespace: "default",
						OwnerReferences: []metav1.OwnerReference{
							{
								Kind: "DynamoGraphDeployment",
								Name: "test-lws-deploy",
							},
						},
						Spec: v1alpha1.DynamoComponentDeploymentSpec{
							BackendFramework: string(dynamo.BackendFrameworkVLLM),
							DynamoComponentDeploymentSharedSpec: v1alpha1.DynamoComponentDeploymentSharedSpec{
								Envs: []corev1.EnvVar{
									{
										Name:  "TEST_ENV_FROM_DYNAMO_COMPONENT_DEPLOYMENT_SPEC",
										Value: "test_value_from_dynamo_component_deployment_spec",
									},
								},
								ComponentType:    string(commonconsts.ComponentTypeWorker),
								SubComponentType: "test-sub-component",
								ServiceName:      "test-lws-deploy-service",
								DynamoNamespace:  &[]string{"default-test-lws-deploy"}[0],
								Multinode: &v1alpha1.MultinodeSpec{
									NodeCount: 2,
								},
								Resources: &v1alpha1.Resources{
									Requests: &v1alpha1.ResourceItem{
										CPU:    "300m",
										Memory: "500Mi",
									},
									Limits: &v1alpha1.ResourceItem{
										GPU:    "1",
										Memory: "20Gi",
										CPU:    "10",
									},
								},
								ExtraPodMetadata: &v1alpha1.ExtraPodMetadata{
									Annotations: map[string]string{
										"nvidia.com/annotation1": "annotation1",
									},
									Labels: map[string]string{
										"nvidia.com/label1": "label1",
									},
								},
								ExtraPodSpec: &v1alpha1.ExtraPodSpec{
									PodSpec: &corev1.PodSpec{
										TerminationGracePeriodSeconds: new(int64(10)),
										Containers: []corev1.Container{
											{
												Image: "another-image:latest",
											},
										},
									},
									MainContainer: &corev1.Container{
										Image: "test-image:1.5.0",
										Command: []string{
											"some",
											"dynamo",
											"command",
										},
										Args: []string{
											"--tensor-parallel-size",
											"4",
											"--pipeline-parallel-size",
											"1",
										},
										Env: []corev1.EnvVar{
											{
												Name:  "TEST_ENV_FROM_EXTRA_POD_SPEC",
												Value: "test_value_from_extra_pod_spec",
											},
										},
									},
								},
							},
						},
					}),
				},
				// Define a mock ServiceAccount that should be found by r.List
				mockServiceAccounts: []client.Object{
					&corev1.ServiceAccount{
						Name:      "default-test-sa", // Name it will be resolved to
						Namespace: "default",         // Must match dynamoComponentDeployment.Namespace
						Labels: map[string]string{
							commonconsts.KubeLabelDynamoComponentPod: commonconsts.KubeLabelValueTrue,
						},
					},
				},
			},
			want: &leaderworkersetv1.LeaderWorkerSet{
				Name:      "test-lws-deploy-0",
				Namespace: "default",
				Labels: map[string]string{
					"nvidia.com/label1":                          "label1",
					commonconsts.KubeLabelDynamoNamespace:        "default-test-lws-deploy",
					commonconsts.KubeLabelDynamoComponent:        "test-lws-deploy-service",
					commonconsts.KubeLabelDynamoSubComponentType: "test-sub-component",
				},
				Spec: leaderworkersetv1.LeaderWorkerSetSpec{
					Replicas:      new(int32(1)),
					StartupPolicy: leaderworkersetv1.LeaderCreatedStartupPolicy,
					LeaderWorkerTemplate: leaderworkersetv1.LeaderWorkerTemplate{
						Size: new(int32(2)),
						LeaderTemplate: &corev1.PodTemplateSpec{
							Labels: map[string]string{
								commonconsts.KubeLabelMetricsEnabled:            commonconsts.KubeLabelValueTrue,
								"role":                                          "leader",
								"nvidia.com/label1":                             "label1",
								commonconsts.KubeLabelDynamoNamespace:           "default-test-lws-deploy",
								commonconsts.KubeLabelDynamoComponent:           "test-lws-deploy-service",
								commonconsts.KubeLabelDynamoComponentType:       commonconsts.ComponentTypeWorker,
								commonconsts.KubeLabelDynamoSubComponentType:    "test-sub-component",
								commonconsts.KubeLabelDynamoGraphDeploymentName: "test-lws-deploy",
							},
							Annotations: map[string]string{
								"nvidia.com/annotation1": "annotation1",
							},
							Spec: corev1.PodSpec{
								TerminationGracePeriodSeconds: new(int64(10)),
								SecurityContext: &corev1.PodSecurityContext{
									FSGroup: ptr.To(int64(commonconsts.DefaultSecurityContextFSGroup)),
								},
								Volumes: []corev1.Volume{
									{
										Name: "shared-memory",
										EmptyDir: &corev1.EmptyDirVolumeSource{
											Medium:    corev1.StorageMediumMemory,
											SizeLimit: func() *resource.Quantity { q := resource.MustParse(commonconsts.DefaultSharedMemorySize); return &q }(),
										},
									},
								},
								RestartPolicy: corev1.RestartPolicyAlways,
								Containers: []corev1.Container{
									{
										Image: "another-image:latest",
									},
									{
										Name:    commonconsts.MainContainerName,
										Image:   "test-image:1.5.0",
										Command: []string{"/bin/sh", "-c"},
										Args:    []string{"ray start --head --port=6379 && some dynamo command --tensor-parallel-size 4 --pipeline-parallel-size 1 --distributed-executor-backend ray"},
										Env: []corev1.EnvVar{
											{Name: commonconsts.DynamoComponentEnvVar, Value: commonconsts.ComponentTypeWorker},
											{Name: commonconsts.DynamoDiscoveryBackendEnvVar, Value: "kubernetes"},
											{Name: "DYN_FORWARDPASS_METRIC_PORT", Value: "20380"},
											{Name: "DYN_HEALTH_CHECK_ENABLED", Value: "true"},
											{Name: commonconsts.DynamoNamespaceEnvVar, Value: "default-test-lws-deploy"},
											{Name: "DYN_PARENT_DGD_K8S_NAME", Value: "test-lws-deploy"},
											{Name: "DYN_PARENT_DGD_K8S_NAMESPACE", Value: "default"},
											{Name: "DYN_SYSTEM_ENABLED", Value: "true"},
											{Name: "DYN_SYSTEM_PORT", Value: "9090"},
											{Name: "DYN_SYSTEM_USE_ENDPOINT_HEALTH_STATUS", Value: "[\"generate\"]"},
											{Name: "NIXL_TELEMETRY_ENABLE", Value: "n"},
											{Name: "NIXL_TELEMETRY_EXPORTER", Value: "prometheus"},
											{Name: "NIXL_TELEMETRY_PROMETHEUS_PORT", Value: "19090"},
											{Name: "POD_NAME", ValueFrom: &corev1.EnvVarSource{
												FieldRef: &corev1.ObjectFieldSelector{
													FieldPath: "metadata.name",
												},
											}},
											{Name: "POD_NAMESPACE", ValueFrom: &corev1.EnvVarSource{
												FieldRef: &corev1.ObjectFieldSelector{
													FieldPath: "metadata.namespace",
												},
											}},
											{Name: "POD_UID", ValueFrom: &corev1.EnvVarSource{
												FieldRef: &corev1.ObjectFieldSelector{
													FieldPath: "metadata.uid",
												},
											}},
											{Name: "TEST_ENV_FROM_DYNAMO_COMPONENT_DEPLOYMENT_SPEC", Value: "test_value_from_dynamo_component_deployment_spec"},
											{Name: "TEST_ENV_FROM_EXTRA_POD_SPEC", Value: "test_value_from_extra_pod_spec"},
										},
										Ports: []corev1.ContainerPort{
											{
												Protocol: corev1.ProtocolTCP, Name: commonconsts.DynamoSystemPortName, ContainerPort: commonconsts.DynamoSystemPort,
											},
											{
												Protocol: corev1.ProtocolTCP, Name: commonconsts.DynamoNixlPortName, ContainerPort: commonconsts.DynamoNixlPort,
											},
										},
										VolumeMounts: []corev1.VolumeMount{
											{
												Name:      "shared-memory",
												MountPath: commonconsts.DefaultSharedMemoryMountPath,
											},
										},
										Resources: corev1.ResourceRequirements{
											Requests: corev1.ResourceList{
												corev1.ResourceCPU:    resource.MustParse("300m"),
												corev1.ResourceMemory: resource.MustParse("500Mi"),
											},
											Limits: corev1.ResourceList{
												corev1.ResourceMemory: resource.MustParse("20Gi"),
												corev1.ResourceCPU:    resource.MustParse("10"),
												corev1.ResourceName(commonconsts.KubeResourceGPUNvidia): resource.MustParse("1"),
											},
										},
										LivenessProbe: &corev1.Probe{
											HTTPGet: &corev1.HTTPGetAction{
												Path: "/live",
												Port: intstr.FromString(commonconsts.DynamoSystemPortName),
											},
											TimeoutSeconds:   4,
											PeriodSeconds:    5,
											SuccessThreshold: 0,
											FailureThreshold: 3,
										},
										ReadinessProbe: &corev1.Probe{
											HTTPGet: &corev1.HTTPGetAction{
												Path: "/health",
												Port: intstr.FromString(commonconsts.DynamoSystemPortName),
											},
											TimeoutSeconds:   4,
											PeriodSeconds:    10,
											SuccessThreshold: 0,
											FailureThreshold: 3,
										},
										StartupProbe: &corev1.Probe{
											HTTPGet: &corev1.HTTPGetAction{
												Path: "/live",
												Port: intstr.FromString(commonconsts.DynamoSystemPortName),
											},
											TimeoutSeconds:   5,
											PeriodSeconds:    10,
											SuccessThreshold: 0,
											FailureThreshold: 720,
										},
									},
								},
								ImagePullSecrets:   nil,               // Assuming default config gives empty secret name
								ServiceAccountName: "default-test-sa", // Updated to reflect mocked SA
							},
						},
						WorkerTemplate: corev1.PodTemplateSpec{
							ObjectMeta: metav1.ObjectMeta{
								Labels: map[string]string{
									commonconsts.KubeLabelMetricsEnabled:            commonconsts.KubeLabelValueTrue,
									"role":                                          "worker",
									"nvidia.com/label1":                             "label1",
									commonconsts.KubeLabelDynamoNamespace:           "default-test-lws-deploy",
									commonconsts.KubeLabelDynamoComponent:           "test-lws-deploy-service",
									commonconsts.KubeLabelDynamoComponentType:       commonconsts.ComponentTypeWorker,
									commonconsts.KubeLabelDynamoSubComponentType:    "test-sub-component",
									commonconsts.KubeLabelDynamoGraphDeploymentName: "test-lws-deploy",
								},
								Annotations: map[string]string{
									"nvidia.com/annotation1": "annotation1",
								},
							},
							Spec: corev1.PodSpec{
								TerminationGracePeriodSeconds: new(int64(10)),
								SecurityContext: &corev1.PodSecurityContext{
									FSGroup: ptr.To(int64(commonconsts.DefaultSecurityContextFSGroup)),
								},
								Volumes: []corev1.Volume{
									{
										Name: "shared-memory",
										EmptyDir: &corev1.EmptyDirVolumeSource{
											Medium:    corev1.StorageMediumMemory,
											SizeLimit: func() *resource.Quantity { q := resource.MustParse(commonconsts.DefaultSharedMemorySize); return &q }(),
										},
									},
								},
								RestartPolicy: corev1.RestartPolicyAlways,
								Containers: []corev1.Container{
									{
										Image: "another-image:latest",
									},
									{
										Name:    commonconsts.MainContainerName,
										Image:   "test-image:1.5.0",
										Command: []string{"/bin/sh", "-c"},
										Args:    []string{"ray start --address=$(LWS_LEADER_ADDRESS):6379 --block"},
										Env: []corev1.EnvVar{
											{Name: commonconsts.DynamoComponentEnvVar, Value: commonconsts.ComponentTypeWorker},
											{Name: commonconsts.DynamoDiscoveryBackendEnvVar, Value: "kubernetes"},
											{Name: "DYN_FORWARDPASS_METRIC_PORT", Value: "20380"},
											{Name: "DYN_HEALTH_CHECK_ENABLED", Value: "true"},
											{Name: commonconsts.DynamoNamespaceEnvVar, Value: "default-test-lws-deploy"},
											{Name: "DYN_PARENT_DGD_K8S_NAME", Value: "test-lws-deploy"},
											{Name: "DYN_PARENT_DGD_K8S_NAMESPACE", Value: "default"},
											{Name: "DYN_SYSTEM_ENABLED", Value: "true"},
											{Name: "DYN_SYSTEM_PORT", Value: "9090"},
											{Name: "DYN_SYSTEM_USE_ENDPOINT_HEALTH_STATUS", Value: "[\"generate\"]"},
											{Name: "NIXL_TELEMETRY_ENABLE", Value: "n"},
											{Name: "NIXL_TELEMETRY_EXPORTER", Value: "prometheus"},
											{Name: "NIXL_TELEMETRY_PROMETHEUS_PORT", Value: "19090"},
											{Name: "POD_NAME", ValueFrom: &corev1.EnvVarSource{
												FieldRef: &corev1.ObjectFieldSelector{
													FieldPath: "metadata.name",
												},
											}},
											{Name: "POD_NAMESPACE", ValueFrom: &corev1.EnvVarSource{
												FieldRef: &corev1.ObjectFieldSelector{
													FieldPath: "metadata.namespace",
												},
											}},
											{Name: "POD_UID", ValueFrom: &corev1.EnvVarSource{
												FieldRef: &corev1.ObjectFieldSelector{
													FieldPath: "metadata.uid",
												},
											}},
											{Name: "TEST_ENV_FROM_DYNAMO_COMPONENT_DEPLOYMENT_SPEC", Value: "test_value_from_dynamo_component_deployment_spec"},
											{Name: "TEST_ENV_FROM_EXTRA_POD_SPEC", Value: "test_value_from_extra_pod_spec"},
										},
										Ports: []corev1.ContainerPort{
											{
												Protocol: corev1.ProtocolTCP, Name: commonconsts.DynamoSystemPortName, ContainerPort: commonconsts.DynamoSystemPort,
											},
											{
												Protocol: corev1.ProtocolTCP, Name: commonconsts.DynamoNixlPortName, ContainerPort: commonconsts.DynamoNixlPort,
											},
										},
										VolumeMounts: []corev1.VolumeMount{
											{
												Name:      "shared-memory",
												MountPath: commonconsts.DefaultSharedMemoryMountPath,
											},
										},
										Resources: corev1.ResourceRequirements{
											Limits: corev1.ResourceList{
												corev1.ResourceMemory: resource.MustParse("20Gi"),
												corev1.ResourceCPU:    resource.MustParse("10"),
												"nvidia.com/gpu":      resource.MustParse("1"),
											},
											Requests: corev1.ResourceList{
												corev1.ResourceCPU:    resource.MustParse("300m"),
												corev1.ResourceMemory: resource.MustParse("500Mi"),
											},
										},
									},
								},
								ImagePullSecrets:   nil,
								ServiceAccountName: "default-test-sa", // Updated to reflect mocked SA
							},
						},
					},
				},
			},
			want1:   false,
			wantErr: false,
		},
		{
			name: "error from generateLeaderPodTemplateSpec", // This case involves an error from generatePodTemplateSpec
			fields: fields{
				Recorder:      events.NewFakeRecorder(100),
				Config:        &configv1alpha1.OperatorConfiguration{},
				RuntimeConfig: &controller_common.RuntimeConfig{},
				DockerSecretRetriever: &mockDockerSecretRetriever{
					GetSecretsFunc: func(namespace, imageName string) ([]string, error) {
						return []string{}, nil
					},
				},
			},
			args: args{
				ctx: context.Background(),
				opt: generateResourceOption{
					dynamoComponentDeployment: betaDCD(t, &v1alpha1.DynamoComponentDeployment{
						Name: "test-lws-leader-err", Namespace: "default",
						Spec: v1alpha1.DynamoComponentDeploymentSpec{
							DynamoComponentDeploymentSharedSpec: v1alpha1.DynamoComponentDeploymentSharedSpec{
								Multinode: &v1alpha1.MultinodeSpec{
									NodeCount: 2,
								},
								Resources: &v1alpha1.Resources{
									Limits: &v1alpha1.ResourceItem{
										GPU: "1",
									},
								},
								ExtraPodSpec: &v1alpha1.ExtraPodSpec{
									MainContainer: &corev1.Container{
										Image: "", // Image is missing, will cause error in generatePodTemplateSpec
									},
								},
							},
						},
					}),
				},
				// No specific SA needed if error is before SA listing, but good to be consistent
				mockServiceAccounts: []client.Object{
					&corev1.ServiceAccount{
						Name: "default-test-sa", Namespace: "default", // Match namespace
						Labels: map[string]string{commonconsts.KubeLabelDynamoComponentPod: commonconsts.KubeLabelValueTrue},
					},
				},
			},
			want:    nil,
			want1:   false,
			wantErr: true,
		},
	}

	// Initialize scheme & add API types
	s := scheme.Scheme
	if err := v1alpha1.AddToScheme(s); err != nil {
		t.Fatalf("Failed to add v1alpha1 to scheme: %v", err)
	}
	if err := corev1.AddToScheme(s); err != nil {
		t.Fatalf("Failed to add corev1 to scheme: %v", err)
	}
	// Add LeaderWorkerSet to scheme if not already present globally for tests
	if err := leaderworkersetv1.AddToScheme(s); err != nil {
		t.Fatalf("Failed to add leaderworkersetv1 to scheme: %v", err)
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			format.MaxLength = 0
			g := gomega.NewGomegaWithT(t)

			// Build initial objects for fake client for this test case
			var initialClientObjects []client.Object
			if tt.args.opt.dynamoComponentDeployment != nil {
				initialClientObjects = append(initialClientObjects, tt.args.opt.dynamoComponentDeployment)
			}
			if len(tt.args.mockServiceAccounts) > 0 {
				initialClientObjects = append(initialClientObjects, tt.args.mockServiceAccounts...)
			}

			fakeKubeClient := fake.NewClientBuilder().
				WithScheme(s).
				WithObjects(initialClientObjects...).
				Build()

			r := &DynamoComponentDeploymentReconciler{
				Client:                fakeKubeClient, // Use the fake client
				Recorder:              tt.fields.Recorder,
				Config:                tt.fields.Config,
				RuntimeConfig:         tt.fields.RuntimeConfig,
				DockerSecretRetriever: tt.fields.DockerSecretRetriever,
				// Scheme: s, // Pass scheme if reconciler uses it directly, often client uses it
			}
			got, got1, err := r.generateLeaderWorkerSet(tt.args.ctx, tt.args.opt, leaderworkerset.Name(tt.args.opt.dynamoComponentDeployment.Name))
			if (err != nil) != tt.wantErr {
				t.Errorf("DynamoComponentDeploymentReconciler.generateLeaderWorkerSet() error = %v, wantErr %v", err, tt.wantErr)
				return
			}
			normalizedWant := normalizeLeaderWorkerSetForCompare(tt.want)
			normalizedGot := normalizeLeaderWorkerSetForCompare(got)
			if diff := cmp.Diff(normalizedWant, normalizedGot); diff != "" {
				t.Errorf("Mismatch (-expected +actual):\n%s", diff)
			}
			// Use gomega.Equal for deep comparison of complex structs
			g.Expect(normalizedGot).To(gomega.BeEquivalentTo(normalizedWant))
			g.Expect(got1).To(gomega.BeEquivalentTo(tt.want1))
		})
	}
}

func TestDynamoComponentDeploymentReconciler_createOrUpdateOrDeleteDeployments_ReplicaReconciliation(t *testing.T) {
	ctx := context.Background()
	g := gomega.NewGomegaWithT(t)

	// Create a scheme with necessary types
	s := scheme.Scheme
	err := v1alpha1.AddToScheme(s)
	if err != nil {
		t.Fatalf("Failed to add v1alpha1 to scheme: %v", err)
	}
	err = appsv1.AddToScheme(s)
	if err != nil {
		t.Fatalf("Failed to add appsv1 to scheme: %v", err)
	}
	err = corev1.AddToScheme(s)
	if err != nil {
		t.Fatalf("Failed to add corev1 to scheme: %v", err)
	}

	// Create DynamoComponentDeployment with 1 replica
	replicaCount := int32(1)
	dcd := betaDCD(t, &v1alpha1.DynamoComponentDeployment{
		Name:      "test-component",
		Namespace: "default",
		Spec: v1alpha1.DynamoComponentDeploymentSpec{
			BackendFramework: string(dynamo.BackendFrameworkVLLM),
			DynamoComponentDeploymentSharedSpec: v1alpha1.DynamoComponentDeploymentSharedSpec{
				ServiceName:     "test-service",
				DynamoNamespace: new("default"),
				ComponentType:   string(commonconsts.ComponentTypeDecode),
				Replicas:        &replicaCount,
			},
		},
	})

	// Set up fake client with the DCD
	fakeKubeClient := fake.NewClientBuilder().
		WithScheme(s).
		WithObjects(dcd).
		Build()

	// Set up reconciler
	recorder := events.NewFakeRecorder(100)
	reconciler := &DynamoComponentDeploymentReconciler{
		Client:        fakeKubeClient,
		Recorder:      recorder,
		Config:        &configv1alpha1.OperatorConfiguration{},
		RuntimeConfig: &controller_common.RuntimeConfig{},
		DockerSecretRetriever: &mockDockerSecretRetriever{
			GetSecretsFunc: func(namespace, imageName string) ([]string, error) {
				return []string{}, nil
			},
		},
	}

	opt := generateResourceOption{
		dynamoComponentDeployment: dcd,
	}

	// Step 1: Create the deployment with 1 replica
	modified, deployment, err := reconciler.createOrUpdateOrDeleteDeployments(ctx, opt)
	g.Expect(err).NotTo(gomega.HaveOccurred())
	g.Expect(modified).To(gomega.BeTrue(), "Deployment should have been created")
	g.Expect(deployment).NotTo(gomega.BeNil())

	// Verify deployment was created with 1 replica
	deploymentName := "test-component"
	createdDeployment := &appsv1.Deployment{}
	err = fakeKubeClient.Get(ctx, client.ObjectKey{Name: deploymentName, Namespace: "default"}, createdDeployment)
	g.Expect(err).NotTo(gomega.HaveOccurred())
	g.Expect(createdDeployment.Spec.Replicas).NotTo(gomega.BeNil())
	g.Expect(*createdDeployment.Spec.Replicas).To(gomega.Equal(int32(1)), "Initial deployment should have 1 replica")

	// Step 2: Manually update the deployment to 2 replicas (simulating manual edit)
	// Note: Real Kubernetes API server increments generation on spec changes,
	// but the fake client doesn't, so we simulate it here.
	// The operator sets last-applied-generation=1 on create, so we need generation > 1
	// to trigger manual change detection.
	manualReplicaCount := int32(2)
	createdDeployment.Spec.Replicas = &manualReplicaCount
	createdDeployment.Generation = 2 // Simulate K8s incrementing generation on spec change
	err = fakeKubeClient.Update(ctx, createdDeployment)
	g.Expect(err).NotTo(gomega.HaveOccurred())

	// Verify the manual update
	updatedDeployment := &appsv1.Deployment{}
	err = fakeKubeClient.Get(ctx, client.ObjectKey{Name: deploymentName, Namespace: "default"}, updatedDeployment)
	g.Expect(err).NotTo(gomega.HaveOccurred())
	g.Expect(updatedDeployment.Spec.Replicas).NotTo(gomega.BeNil())
	g.Expect(*updatedDeployment.Spec.Replicas).To(gomega.Equal(int32(2)), "Deployment should have been manually updated to 2 replicas")

	// Step 3: Call createOrUpdateOrDeleteDeployments again - it should reconcile back to 1 replica
	modified2, deployment2, err := reconciler.createOrUpdateOrDeleteDeployments(ctx, opt)
	g.Expect(err).NotTo(gomega.HaveOccurred())
	g.Expect(modified2).To(gomega.BeTrue(), "Deployment should have been updated to reconcile replica count")
	g.Expect(deployment2).NotTo(gomega.BeNil())

	// Step 4: Verify the deployment was reconciled back to 1 replica
	reconciledDeployment := &appsv1.Deployment{}
	err = fakeKubeClient.Get(ctx, client.ObjectKey{Name: deploymentName, Namespace: "default"}, reconciledDeployment)
	g.Expect(err).NotTo(gomega.HaveOccurred())
	g.Expect(reconciledDeployment.Spec.Replicas).NotTo(gomega.BeNil())
	g.Expect(*reconciledDeployment.Spec.Replicas).To(gomega.Equal(int32(1)), "Deployment should have been reconciled back to 1 replica")

	// Step 5: Call createOrUpdateOrDeleteDeployments again - it should not be modified
	modified3, deployment3, err := reconciler.createOrUpdateOrDeleteDeployments(ctx, opt)
	g.Expect(err).NotTo(gomega.HaveOccurred())
	g.Expect(modified3).To(gomega.BeFalse(), "Deployment should have been not modified")
	g.Expect(deployment3).NotTo(gomega.BeNil())
}

func TestDynamoComponentDeploymentReconciler_generatePodTemplateSpec_RestoreLabels(t *testing.T) { //nolint:gocyclo
	s := scheme.Scheme
	if err := v1alpha1.AddToScheme(s); err != nil {
		t.Fatalf("Failed to add v1alpha1 to scheme: %v", err)
	}
	if err := corev1.AddToScheme(s); err != nil {
		t.Fatalf("Failed to add corev1 to scheme: %v", err)
	}
	if err := appsv1.AddToScheme(s); err != nil {
		t.Fatalf("Failed to add appsv1 to scheme: %v", err)
	}
	if err := snapshotv1alpha1.AddToScheme(s); err != nil {
		t.Fatalf("Failed to add Snapshot v1alpha1 to scheme: %v", err)
	}

	makeDCD := func(checkpointRef string) *v1beta1.DynamoComponentDeployment {
		dcd := betaDCD(t, &v1alpha1.DynamoComponentDeployment{
			Name:      "test-worker",
			Namespace: "default",
			OwnerReferences: []metav1.OwnerReference{{
				APIVersion: v1beta1.GroupVersion.String(),
				Kind:       v1beta1.DynamoGraphDeploymentGVK.Kind,
				Name:       "test-dgd",
				UID:        testDGDUID,
				Controller: new(true),
			}},
			Spec: v1alpha1.DynamoComponentDeploymentSpec{
				BackendFramework: string(dynamo.BackendFrameworkVLLM),
				DynamoComponentDeploymentSharedSpec: v1alpha1.DynamoComponentDeploymentSharedSpec{
					ServiceName:     "worker",
					ComponentType:   commonconsts.ComponentTypeWorker,
					DynamoNamespace: new("default"),
					Labels: map[string]string{
						commonconsts.KubeLabelDynamoGraphDeploymentName: "test-dgd",
						commonconsts.KubeLabelDynamoWorkerHash:          "workerhash",
					},
					Checkpoint: &v1alpha1.ServiceCheckpointConfig{
						Enabled:       true,
						CheckpointRef: &checkpointRef,
					},
					ExtraPodSpec: &v1alpha1.ExtraPodSpec{
						MainContainer: &corev1.Container{
							Name:    commonconsts.MainContainerName,
							Image:   "test-image:latest",
							Command: []string{"python3"},
							Args:    []string{"-m", "dynamo.vllm"},
						},
					},
				},
			},
		})
		if dcd.Spec.PodTemplate.Annotations == nil {
			dcd.Spec.PodTemplate.Annotations = map[string]string{}
		}
		dcd.Spec.PodTemplate.Annotations[commonconsts.SnapshotCandidateCompatibilityHashAnnotation] = "compatibility-v1"
		return dcd
	}

	makeReconciler := func(objs ...client.Object) *DynamoComponentDeploymentReconciler {
		return &DynamoComponentDeploymentReconciler{
			Client: fake.NewClientBuilder().
				WithScheme(s).
				WithObjects(objs...).
				Build(),
			Config: &configv1alpha1.OperatorConfiguration{
				Checkpoint: configv1alpha1.CheckpointConfiguration{
					Enabled: true,
				},
			},
			RuntimeConfig: &controller_common.RuntimeConfig{Gate: features.Gates{Checkpoint: true}},
		}
	}
	stampAutomaticCandidate := func(t *testing.T, dcd *v1beta1.DynamoComponentDeployment) {
		t.Helper()
		require.NotNil(t, dcd.Spec.PodTemplate)
		if dcd.Spec.PodTemplate.Annotations == nil {
			dcd.Spec.PodTemplate.Annotations = map[string]string{}
		}
		require.NoError(t, checkpoint.ApplyRestoreCandidateMetadata(
			dcd.Spec.PodTemplate.Annotations,
			&checkpoint.CheckpointInfo{
				Enabled:                   true,
				AutomaticCapture:          true,
				StartupPolicy:             v1alpha1.CheckpointStartupPolicyImmediate,
				SnapshotCompatibilityHash: "compatibility-v1",
				AutomaticSnapshotJob: &checkpoint.SnapshotJobReference{
					Name: "checkpoint-job",
					UID:  types.UID("snapshot-job-uid"),
				},
			},
		))
	}

	t.Run("role template preserves automatic SnapshotJob handoff", func(t *testing.T) {
		dcd := makeDCD("")
		stampAutomaticCandidate(t, dcd)
		roleTemplate := dcd.Spec.PodTemplate.DeepCopy()
		dcd.Spec.PodTemplate = nil
		dcd.Spec.Multinode = &v1beta1.MultinodeSpec{NodeCount: 2}
		dcd.Spec.Roles = []v1beta1.ComponentRoleSpec{
			{Name: v1beta1.ComponentRoleLeader, PodTemplate: roleTemplate.DeepCopy()},
			{Name: v1beta1.ComponentRoleWorker, PodTemplate: roleTemplate.DeepCopy()},
		}

		podTemplateSpec, err := makeReconciler(dcd).workloadRenderer().generatePodTemplateSpec(
			context.Background(), dcd, dynamo.RoleLeader, noContainerGPUs(),
		)

		require.NoError(t, err)
		assert.Equal(t, commonconsts.RestoreCandidateSourceSnapshotJob,
			podTemplateSpec.Annotations[commonconsts.RestoreCandidateSourceKindAnnotation])
		assert.Equal(t, "snapshot-job-uid",
			podTemplateSpec.Annotations[commonconsts.SnapshotJobCandidateUIDAnnotation])
	})

	t.Run("automatic capture completion does not change the Immediate Pod template", func(t *testing.T) {
		t.Log("Given the same custom-target DGD-managed SnapshotJob candidate before and after its PodSnapshot is Ready")
		pendingDCD := makeDCD("")
		pendingDCD.Spec.Experimental.Checkpoint.TargetContainerName = "engine-0"
		pendingDCD.Spec.PodTemplate.Spec.Containers = append(
			pendingDCD.Spec.PodTemplate.Spec.Containers,
			corev1.Container{Name: "engine-0", Image: "test-image:latest"},
		)
		stampAutomaticCandidate(t, pendingDCD)
		readyDCD := makeDCD("worker-snapshot")
		readyDCD.Spec.Experimental.Checkpoint.TargetContainerName = "engine-0"
		readyDCD.Spec.PodTemplate.Spec.Containers = append(
			readyDCD.Spec.PodTemplate.Spec.Containers,
			corev1.Container{Name: "engine-0", Image: "test-image:latest"},
		)
		stampAutomaticCandidate(t, readyDCD)
		snapshot := dgdTestPodSnapshot("worker-snapshot", "compatibility-v1", true)
		snapshot.Spec.Source.PodRef.Containers = []string{"engine-0"}
		snapshot.Annotations[commonconsts.CheckpointAutoAnnotation] = commonconsts.KubeLabelValueTrue
		snapshot.Annotations[commonconsts.CheckpointOwnerUIDAnnotation] = testDGDUID

		t.Log("When the pending and Ready DCDs render their workload Pod templates")
		pendingTemplate, err := makeReconciler(pendingDCD).workloadRenderer().generatePodTemplateSpec(
			context.Background(), pendingDCD, dynamo.RoleMain, noContainerGPUs(),
		)
		require.NoError(t, err)
		readyTemplate, err := makeReconciler(readyDCD, snapshot).workloadRenderer().generatePodTemplateSpec(
			context.Background(), readyDCD, dynamo.RoleMain, noContainerGPUs(),
		)
		require.NoError(t, err)

		t.Log("Then readiness changes controller state without triggering a worker rollout")
		assert.Equal(t, pendingTemplate, readyTemplate)
		assert.Equal(t, commonconsts.RestoreCandidateSourceSnapshotJob,
			readyTemplate.Annotations[commonconsts.RestoreCandidateSourceKindAnnotation])
		assert.Equal(t, "checkpoint-job", readyTemplate.Annotations[commonconsts.CheckpointNameAnnotation])
		assert.Equal(t, "engine-0", readyTemplate.Annotations[commonconsts.RestoreCandidateTargetContainersAnnotation])
	})

	t.Run("DGD-managed checkpointRef resolves only a native PodSnapshot", func(t *testing.T) {
		t.Log("Given a DGD-managed DCD reference and a Ready compatible PodSnapshot")
		dcd := makeDCD("worker-snapshot")
		snapshot := dgdTestPodSnapshot("worker-snapshot", "compatibility-v1", true)
		r := makeReconciler(dcd, snapshot)

		t.Log("When the DCD workload template is rendered")
		podTemplateSpec, err := r.workloadRenderer().generatePodTemplateSpec(
			context.Background(),
			dcd,
			dynamo.RoleMain,
			noContainerGPUs(),
		)

		t.Log("Then native identity is pinned for admission without legacy artifact metadata")
		require.NoError(t, err)
		assert.Equal(t, commonconsts.RestoreCandidateSourcePodSnapshot,
			podTemplateSpec.Annotations[commonconsts.RestoreCandidateSourceKindAnnotation])
		assert.Equal(t, string(snapshot.UID), podTemplateSpec.Annotations[commonconsts.SnapshotCandidateUIDAnnotation])
		assert.Equal(t, "content-a", podTemplateSpec.Annotations[commonconsts.SnapshotCandidateContentAnnotation])
		assert.Equal(t, commonconsts.MainContainerName, podTemplateSpec.Annotations[commonconsts.RestoreCandidateTargetContainersAnnotation])
	})

	t.Run("pending explicit snapshot keeps Immediate workload cold-start shaped", func(t *testing.T) {
		t.Log("Given an Immediate DCD referencing a compatible PodSnapshot that is not Ready")
		dcd := makeDCD("worker-snapshot")
		snapshot := dgdTestPodSnapshot("worker-snapshot", "compatibility-v1", false)
		r := makeReconciler(dcd, snapshot)

		t.Log("When the DCD workload template is rendered")
		podTemplateSpec, err := r.workloadRenderer().generatePodTemplateSpec(
			context.Background(),
			dcd,
			dynamo.RoleMain,
			noContainerGPUs(),
		)

		t.Log("Then the workload can cold-start without restore-candidate metadata")
		require.NoError(t, err)
		assert.NotContains(t, podTemplateSpec.Annotations, commonconsts.CheckpointRestoreCandidateAnnotation)
		assert.NotContains(t, podTemplateSpec.Annotations, commonconsts.SnapshotCandidateUIDAnnotation)
	})

	t.Run("native wait policy remains an admission candidate", func(t *testing.T) {
		t.Log("Given a WaitForCheckpoint DCD and a Ready compatible PodSnapshot with no legacy checkpoint")
		dcd := makeDCD("worker-snapshot")
		dcd.Spec.Experimental.Checkpoint.StartupPolicy = v1beta1.CheckpointStartupPolicyWaitForCheckpoint
		snapshot := dgdTestPodSnapshot("worker-snapshot", "compatibility-v1", true)
		r := makeReconciler(dcd, snapshot)

		t.Log("When the DCD workload template is rendered after the startup gate opens")
		podTemplateSpec, err := r.workloadRenderer().generatePodTemplateSpec(
			context.Background(),
			dcd,
			dynamo.RoleMain,
			noContainerGPUs(),
		)

		t.Log("Then restore remains on native admission without resolving or injecting legacy storage")
		require.NoError(t, err)
		assert.Equal(t, commonconsts.KubeLabelValueTrue, podTemplateSpec.Annotations[commonconsts.CheckpointRestoreCandidateAnnotation])
		assert.Equal(t, string(snapshot.UID), podTemplateSpec.Annotations[commonconsts.SnapshotCandidateUIDAnnotation])
		assert.Equal(t, "compatibility-v1", podTemplateSpec.Annotations[commonconsts.SnapshotCandidateCompatibilityHashAnnotation])
		assert.Equal(t, commonconsts.MainContainerName, podTemplateSpec.Annotations[commonconsts.RestoreCandidateTargetContainersAnnotation])
	})

	t.Run("owning DGD can render its retained automatic checkpoint", func(t *testing.T) {
		t.Log("Given a WaitForCheckpoint DCD and its owning DGD's retained automatic PodSnapshot")
		dcd := makeDCD("worker-snapshot")
		dcd.Spec.Experimental.Checkpoint.StartupPolicy = v1beta1.CheckpointStartupPolicyWaitForCheckpoint
		require.NoError(t, (&componentWorkloadsReconciler{}).applyCheckpointStartupPolicy(
			dcd,
			&checkpoint.CheckpointInfo{
				Enabled:                   true,
				Exists:                    true,
				Ready:                     true,
				AutomaticCapture:          true,
				CheckpointName:            "worker-snapshot",
				StartupPolicy:             v1alpha1.CheckpointStartupPolicyWaitForCheckpoint,
				SnapshotCompatibilityHash: "compatibility-v1",
				AutomaticSnapshotJob: &checkpoint.SnapshotJobReference{
					Name: "checkpoint-job",
					UID:  types.UID("snapshot-job-uid"),
				},
			},
		))
		snapshot := dgdTestPodSnapshot("worker-snapshot", "compatibility-v1", true)
		snapshot.Annotations[commonconsts.CheckpointAutoAnnotation] = commonconsts.KubeLabelValueTrue
		snapshot.Annotations[commonconsts.CheckpointDeletionPolicyAnnotation] = string(v1alpha1.CheckpointDeletionPolicyRetain)
		snapshot.Annotations[commonconsts.CheckpointOwnerUIDAnnotation] = testDGDUID
		r := makeReconciler(dcd, snapshot)

		t.Log("When the DCD workload template is rendered")
		podTemplateSpec, err := r.workloadRenderer().generatePodTemplateSpec(
			context.Background(),
			dcd,
			dynamo.RoleMain,
			noContainerGPUs(),
		)

		t.Log("Then the owning DGD continues through its pinned automatic SnapshotJob")
		require.NoError(t, err)
		assert.Equal(t, commonconsts.RestoreCandidateSourceSnapshotJob,
			podTemplateSpec.Annotations[commonconsts.RestoreCandidateSourceKindAnnotation])
		assert.Equal(t, "snapshot-job-uid", podTemplateSpec.Annotations[commonconsts.SnapshotJobCandidateUIDAnnotation])
	})

	t.Run("different DGD cannot render a retained automatic checkpoint", func(t *testing.T) {
		t.Log("Given a generated DCD referencing another DGD's retained automatic PodSnapshot")
		dcd := makeDCD("worker-snapshot")
		stampAutomaticCandidate(t, dcd)
		snapshot := dgdTestPodSnapshot("worker-snapshot", "compatibility-v1", true)
		snapshot.Annotations[commonconsts.CheckpointAutoAnnotation] = commonconsts.KubeLabelValueTrue
		snapshot.Annotations[commonconsts.CheckpointDeletionPolicyAnnotation] = string(v1alpha1.CheckpointDeletionPolicyRetain)
		snapshot.Annotations[commonconsts.CheckpointOwnerUIDAnnotation] = "different-dgd-uid"
		r := makeReconciler(dcd, snapshot)

		t.Log("When the DCD workload template is rendered")
		_, err := r.workloadRenderer().generatePodTemplateSpec(
			context.Background(),
			dcd,
			dynamo.RoleMain,
			noContainerGPUs(),
		)

		t.Log("Then the DCD cannot adopt the other graph incarnation's snapshot")
		require.ErrorContains(t, err, "belongs to DGD uid")
	})

	t.Run("DGD explicit checkpointRef cannot adopt a retained automatic checkpoint", func(t *testing.T) {
		t.Log("Given a generated DCD with an explicit reference to a retained automatic PodSnapshot")
		dcd := makeDCD("worker-snapshot")
		snapshot := dgdTestPodSnapshot("worker-snapshot", "compatibility-v1", true)
		snapshot.Annotations[commonconsts.CheckpointAutoAnnotation] = commonconsts.KubeLabelValueTrue
		snapshot.Annotations[commonconsts.CheckpointDeletionPolicyAnnotation] = string(v1alpha1.CheckpointDeletionPolicyRetain)
		snapshot.Annotations[commonconsts.CheckpointOwnerUIDAnnotation] = testDGDUID
		r := makeReconciler(dcd, snapshot)

		t.Log("When the DCD workload template is rendered")
		_, err := r.workloadRenderer().generatePodTemplateSpec(
			context.Background(),
			dcd,
			dynamo.RoleMain,
			noContainerGPUs(),
		)

		t.Log("Then the public checkpointRef contract rejects the retained artifact")
		require.ErrorContains(t, err, "retained automatic checkpoint")
	})

	t.Run("standalone DCD cannot render a retained automatic checkpoint", func(t *testing.T) {
		t.Log("Given a standalone DCD referencing a retained automatic PodSnapshot")
		dcd := makeDCD("worker-snapshot")
		dcd.OwnerReferences = nil
		snapshot := dgdTestPodSnapshot("worker-snapshot", "compatibility-v1", true)
		snapshot.Annotations[commonconsts.CheckpointAutoAnnotation] = commonconsts.KubeLabelValueTrue
		snapshot.Annotations[commonconsts.CheckpointDeletionPolicyAnnotation] = string(v1alpha1.CheckpointDeletionPolicyRetain)
		snapshot.Annotations[commonconsts.CheckpointOwnerUIDAnnotation] = testDGDUID
		r := makeReconciler(dcd, snapshot)

		t.Log("When the DCD workload template is rendered")
		_, err := r.workloadRenderer().generatePodTemplateSpec(
			context.Background(),
			dcd,
			dynamo.RoleMain,
			noContainerGPUs(),
		)

		t.Log("Then the public checkpointRef contract rejects the retained artifact")
		require.ErrorContains(t, err, "retained automatic checkpoint")
	})
}

func Test_createOrUpdateOrDeleteDeployments_K8sAPIDefaults(t *testing.T) {
	g := gomega.NewGomegaWithT(t)
	ctx := context.Background()

	// Set up scheme
	s := scheme.Scheme
	err := v1alpha1.AddToScheme(s)
	g.Expect(err).NotTo(gomega.HaveOccurred())
	err = appsv1.AddToScheme(s)
	g.Expect(err).NotTo(gomega.HaveOccurred())
	err = corev1.AddToScheme(s)
	g.Expect(err).NotTo(gomega.HaveOccurred())

	name := "test-component"
	namespace := "test-namespace"

	// Create DynamoComponentDeployment
	replicaCount := int32(3)
	dcd := betaDCD(t, &v1alpha1.DynamoComponentDeployment{
		Name:      name,
		Namespace: namespace,
		Spec: v1alpha1.DynamoComponentDeploymentSpec{
			BackendFramework: string(dynamo.BackendFrameworkVLLM),
			DynamoComponentDeploymentSharedSpec: v1alpha1.DynamoComponentDeploymentSharedSpec{
				ServiceName:     "test-service",
				DynamoNamespace: new("default"),
				ComponentType:   string(commonconsts.ComponentTypeDecode),
				Replicas:        &replicaCount,
			},
		},
	})

	fakeKubeClient := fake.NewClientBuilder().
		WithScheme(s).
		WithObjects(dcd).
		Build()

	recorder := events.NewFakeRecorder(100)
	reconciler := &DynamoComponentDeploymentReconciler{
		Client:        fakeKubeClient,
		Recorder:      recorder,
		Config:        &configv1alpha1.OperatorConfiguration{},
		RuntimeConfig: &controller_common.RuntimeConfig{},
		DockerSecretRetriever: &mockDockerSecretRetriever{
			GetSecretsFunc: func(namespace, imageName string) ([]string, error) {
				return []string{}, nil
			},
		},
	}

	opt := generateResourceOption{
		dynamoComponentDeployment: dcd,
	}

	t.Log("=== Step 1: Create deployment (operator's first apply) ===")

	modified1, deployment1, err := reconciler.createOrUpdateOrDeleteDeployments(ctx, opt)
	g.Expect(err).NotTo(gomega.HaveOccurred())
	g.Expect(modified1).To(gomega.BeTrue(), "First create should report as modified")
	g.Expect(deployment1).NotTo(gomega.BeNil())
	g.Expect(deployment1.Spec.RevisionHistoryLimit).To(gomega.BeNil())

	operatorCreatedDeployment := &appsv1.Deployment{}
	err = fakeKubeClient.Get(ctx, client.ObjectKey{Name: name, Namespace: namespace}, operatorCreatedDeployment)
	g.Expect(err).NotTo(gomega.HaveOccurred())
	g.Expect(*operatorCreatedDeployment.Spec.Replicas).To(gomega.Equal(replicaCount))

	annotations := operatorCreatedDeployment.GetAnnotations()
	g.Expect(annotations).NotTo(gomega.BeNil())
	originalHash, hasHash := annotations[controller_common.NvidiaAnnotationHashKey]
	g.Expect(hasHash).To(gomega.BeTrue(), "Hash annotation should be set")
	t.Logf("Hash annotation after create: %s", originalHash)

	t.Log("\n=== Step 2: Simulate K8s adding defaults ===")

	// Operator does not set RevisionHistoryLimit but the k8s API defaults to 10
	operatorCreatedDeployment.Spec.RevisionHistoryLimit = new(int32(10))
	err = fakeKubeClient.Update(ctx, operatorCreatedDeployment)
	g.Expect(err).NotTo(gomega.HaveOccurred())

	// The deployment should not be modified because the spec is the same
	modified2, deployment2, err := reconciler.createOrUpdateOrDeleteDeployments(ctx, opt)
	g.Expect(err).NotTo(gomega.HaveOccurred())
	g.Expect(modified2).To(gomega.BeFalse(), "Second create should report as not modified")
	g.Expect(deployment2).NotTo(gomega.BeNil())

	modified3, deployment3, err := reconciler.createOrUpdateOrDeleteDeployments(ctx, opt)
	g.Expect(err).NotTo(gomega.HaveOccurred())
	g.Expect(modified3).To(gomega.BeFalse(), "Third create should report as not modified")
	g.Expect(deployment3).NotTo(gomega.BeNil())
}

func Test_reconcileLeaderWorkerSetResources(t *testing.T) {
	ctx := context.Background()

	tests := []struct {
		name                         string
		replicas                     int32
		existingLeaderWorkerSets     []*leaderworkersetv1.LeaderWorkerSet
		wantComponentReconcileResult ComponentReconcileResult
	}{
		{
			name:     "singular LWS replica ready",
			replicas: 1,
			existingLeaderWorkerSets: []*leaderworkersetv1.LeaderWorkerSet{
				{
					Name:      "test-component-0",
					Namespace: "default",
					Spec: leaderworkersetv1.LeaderWorkerSetSpec{
						Replicas: new(int32(1)),
					},
					Status: leaderworkersetv1.LeaderWorkerSetStatus{
						ReadyReplicas:   1,
						UpdatedReplicas: 1,
						Replicas:        1,
						Conditions: []metav1.Condition{
							{
								Type:   string(leaderworkersetv1.LeaderWorkerSetAvailable),
								Status: metav1.ConditionTrue,
							},
						},
					},
				},
			},
			wantComponentReconcileResult: ComponentReconcileResult{
				modified: true,
				status:   metav1.ConditionTrue,
				reason:   "LeaderWorkerSetReady",
				message:  "LeaderWorkerSet is ready",
				serviceReplicaStatus: &v1beta1.ComponentReplicaStatus{
					ComponentKind:   v1beta1.ComponentKindLeaderWorkerSet,
					ComponentNames:  []string{"test-component-0"},
					ReadyReplicas:   new(int32(1)),
					UpdatedReplicas: 1,
					Replicas:        1,
				},
			},
		},
		{
			name:     "multiple LWS replicas - at least one is unready",
			replicas: 3,
			existingLeaderWorkerSets: []*leaderworkersetv1.LeaderWorkerSet{
				{
					Name:      "test-component-0",
					Namespace: "default",
					Spec: leaderworkersetv1.LeaderWorkerSetSpec{
						Replicas: new(int32(3)),
					},
					Status: leaderworkersetv1.LeaderWorkerSetStatus{
						ReadyReplicas:   2, // one replica not ready
						Replicas:        3,
						UpdatedReplicas: 2,
						Conditions: []metav1.Condition{
							{
								Type:   string(leaderworkersetv1.LeaderWorkerSetAvailable),
								Status: metav1.ConditionFalse,
							},
						},
					},
				},
			},
			wantComponentReconcileResult: ComponentReconcileResult{
				modified: true,
				status:   metav1.ConditionFalse,
				reason:   "LeaderWorkerSetNotReady",
				message:  "LeaderWorkerSet is not ready",
				serviceReplicaStatus: &v1beta1.ComponentReplicaStatus{
					ComponentKind:   v1beta1.ComponentKindLeaderWorkerSet,
					ComponentNames:  []string{"test-component-0"},
					ReadyReplicas:   new(int32(2)),
					UpdatedReplicas: 2,
					Replicas:        3,
				},
			},
		},
		{
			name:     "multiple LWS replicas - all ready",
			replicas: 3,
			existingLeaderWorkerSets: []*leaderworkersetv1.LeaderWorkerSet{
				{
					Name:      "test-component-0",
					Namespace: "default",
					Spec: leaderworkersetv1.LeaderWorkerSetSpec{
						Replicas: new(int32(3)),
					},
					Status: leaderworkersetv1.LeaderWorkerSetStatus{
						ReadyReplicas:   3,
						Replicas:        3,
						UpdatedReplicas: 3,
						Conditions: []metav1.Condition{
							{
								Type:   string(leaderworkersetv1.LeaderWorkerSetAvailable),
								Status: metav1.ConditionTrue,
							},
						},
					},
				},
			},
			wantComponentReconcileResult: ComponentReconcileResult{
				modified: true,
				status:   metav1.ConditionTrue,
				reason:   "LeaderWorkerSetReady",
				message:  "LeaderWorkerSet is ready",
				serviceReplicaStatus: &v1beta1.ComponentReplicaStatus{
					ComponentKind:   v1beta1.ComponentKindLeaderWorkerSet,
					ComponentNames:  []string{"test-component-0"},
					ReadyReplicas:   new(int32(3)),
					UpdatedReplicas: 3,
					Replicas:        3,
				},
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			g := gomega.NewGomegaWithT(t)

			// Create a scheme with necessary types
			s := scheme.Scheme
			err := v1alpha1.AddToScheme(s)
			g.Expect(err).NotTo(gomega.HaveOccurred())
			err = leaderworkersetv1.AddToScheme(s)
			g.Expect(err).NotTo(gomega.HaveOccurred())

			// Create DynamoComponentDeployment
			dcd := betaDCD(t, &v1alpha1.DynamoComponentDeployment{
				Name:      "test-component",
				Namespace: "default",
				Spec: v1alpha1.DynamoComponentDeploymentSpec{
					BackendFramework: string(dynamo.BackendFrameworkVLLM),
					DynamoComponentDeploymentSharedSpec: v1alpha1.DynamoComponentDeploymentSharedSpec{
						ServiceName:     "test-service",
						DynamoNamespace: new("default"),
						ComponentType:   string(commonconsts.ComponentTypeDecode),
						Replicas:        &tt.replicas,
						Multinode: &v1alpha1.MultinodeSpec{
							NodeCount: 2,
						},
						Resources: &v1alpha1.Resources{
							Limits: &v1alpha1.ResourceItem{
								GPU: "1",
							},
						},
						ExtraPodSpec: &v1alpha1.ExtraPodSpec{
							MainContainer: &corev1.Container{
								Image: "test-image:latest",
								Args: []string{
									"--test-arg",
								},
							},
						},
					},
				},
			})

			// Prepare objects for fake client
			var objects []client.Object
			objects = append(objects, dcd)
			t.Log("Attach the DCD owner to existing LeaderWorkerSet fixtures")
			// Attach the DCD controller owner before inserting existing LeaderWorkerSets.
			for _, lws := range tt.existingLeaderWorkerSets {
				ownedLWS := lws.DeepCopy()
				ownedLWS.OwnerReferences = []metav1.OwnerReference{
					*metav1.NewControllerRef(dcd, v1beta1.GroupVersion.WithKind("DynamoComponentDeployment")),
				}
				objects = append(objects, ownedLWS)
			}
			// Add a mock ServiceAccount that the generateLeaderWorkerSet function needs
			objects = append(objects, &corev1.ServiceAccount{
				Name:      "default-test-sa",
				Namespace: "default",
				Labels: map[string]string{
					commonconsts.KubeLabelDynamoComponentPod: commonconsts.KubeLabelValueTrue,
				},
			})

			// Set up fake client with the DCD and existing LWS objects
			fakeKubeClient := fake.NewClientBuilder().
				WithScheme(s).
				WithObjects(objects...).
				WithStatusSubresource(objects...).
				Build()

			// Set up reconciler
			recorder := events.NewFakeRecorder(100)
			reconciler := &DynamoComponentDeploymentReconciler{
				Client:        fakeKubeClient,
				Recorder:      recorder,
				Config:        &configv1alpha1.OperatorConfiguration{},
				RuntimeConfig: &controller_common.RuntimeConfig{},
				DockerSecretRetriever: &mockDockerSecretRetriever{
					GetSecretsFunc: func(namespace, imageName string) ([]string, error) {
						return []string{}, nil
					},
				},
			}

			// Call the function under test
			result, err := reconciler.reconcileLeaderWorkerSetResources(ctx, dcd)
			g.Expect(err).NotTo(gomega.HaveOccurred())

			tt.wantComponentReconcileResult.serviceReplicaStatus.RuntimeNamespace = dynamo.GetDCDRuntimeNamespace(dcd)
			tt.wantComponentReconcileResult.gpuShape = &dynamo.GPUShape{
				GPUsPerEngine:  2,
				GPUsPerReplica: 2,
			}

			// Assert the ComponentReconcileResult
			g.Expect(result).To(gomega.Equal(tt.wantComponentReconcileResult))
		})
	}
}

func Test_reconcileDeploymentResources(t *testing.T) {
	ctx := context.Background()

	tests := []struct {
		name                         string
		replicas                     int32
		existingDeployment           *appsv1.Deployment
		existingObjects              []client.Object
		wantComponentReconcileResult ComponentReconcileResult
	}{
		{
			name:     "ready deployment",
			replicas: 2,
			existingDeployment: &appsv1.Deployment{
				Name:       "test-component",
				Namespace:  "default",
				Generation: 1,
				Spec: appsv1.DeploymentSpec{
					Replicas: new(int32(2)),
				},
				Status: appsv1.DeploymentStatus{
					ObservedGeneration: 1,
					Replicas:           2,
					UpdatedReplicas:    2,
					ReadyReplicas:      2,
					AvailableReplicas:  2,
					Conditions: []appsv1.DeploymentCondition{
						{
							Type:   appsv1.DeploymentAvailable,
							Status: corev1.ConditionTrue,
						},
					},
				},
			},
			wantComponentReconcileResult: ComponentReconcileResult{
				modified: true,
				status:   metav1.ConditionTrue,
				reason:   "DeploymentReady",
				message:  "Deployment is ready",
				serviceReplicaStatus: &v1beta1.ComponentReplicaStatus{
					ComponentKind:     v1beta1.ComponentKindDeployment,
					ComponentNames:    []string{"test-component"},
					Replicas:          2,
					UpdatedReplicas:   2,
					ReadyReplicas:     new(int32(2)),
					AvailableReplicas: new(int32(2)),
				},
			},
		},
		{
			name:     "unready deployment",
			replicas: 1,
			existingDeployment: &appsv1.Deployment{
				Name:       "test-component",
				Namespace:  "default",
				Generation: 1,
				Spec: appsv1.DeploymentSpec{
					Replicas: new(int32(1)),
				},
				Status: appsv1.DeploymentStatus{
					ObservedGeneration: 1,
					Replicas:           1,
					UpdatedReplicas:    1,
					ReadyReplicas:      1,
					AvailableReplicas:  0, // Not available
					Conditions: []appsv1.DeploymentCondition{
						{
							Type:   appsv1.DeploymentAvailable,
							Status: corev1.ConditionFalse,
						},
					},
				},
			},
			wantComponentReconcileResult: ComponentReconcileResult{
				modified: true,
				status:   metav1.ConditionFalse,
				reason:   "DeploymentNotReady",
				message:  "Deployment is not ready",
				serviceReplicaStatus: &v1beta1.ComponentReplicaStatus{
					ComponentKind:     v1beta1.ComponentKindDeployment,
					ComponentNames:    []string{"test-component"},
					Replicas:          1,
					UpdatedReplicas:   1,
					ReadyReplicas:     new(int32(1)),
					AvailableReplicas: new(int32(0)),
				},
			},
		},
		{
			name:               "crash-looping Pod the Deployment selects",
			replicas:           1,
			existingDeployment: crashLoopTestDeployment(),
			existingObjects: []client.Object{
				crashLoopTestPod("test-component-a", crashLoopTestDCDName),
			},
			wantComponentReconcileResult: ComponentReconcileResult{
				modified: true,
				status:   metav1.ConditionFalse,
				reason:   dcdReasonContainerCrashLooping,
				message:  "pod test-component-a container main restarted 3 times, last exit code 1 (Error)",
				serviceReplicaStatus: &v1beta1.ComponentReplicaStatus{
					ComponentKind:     v1beta1.ComponentKindDeployment,
					ComponentNames:    []string{"test-component"},
					Replicas:          1,
					UpdatedReplicas:   1,
					ReadyReplicas:     new(int32(0)),
					AvailableReplicas: new(int32(0)),
				},
			},
		},
		{
			name:               "crash-looping Pod outside the Deployment's selector",
			replicas:           1,
			existingDeployment: crashLoopTestDeployment(),
			existingObjects: []client.Object{
				crashLoopTestPod("other-component-a", "other-component"),
			},
			wantComponentReconcileResult: ComponentReconcileResult{
				modified: true,
				status:   metav1.ConditionFalse,
				reason:   "DeploymentNotReady",
				message:  "Deployment is not ready",
				serviceReplicaStatus: &v1beta1.ComponentReplicaStatus{
					ComponentKind:     v1beta1.ComponentKindDeployment,
					ComponentNames:    []string{"test-component"},
					Replicas:          1,
					UpdatedReplicas:   1,
					ReadyReplicas:     new(int32(0)),
					AvailableReplicas: new(int32(0)),
				},
			},
		},
		{
			name:               "terminating crash-looping Pod during a rollout",
			replicas:           1,
			existingDeployment: crashLoopTestDeployment(),
			existingObjects:    []client.Object{crashLoopTestTerminatingPod()},
			wantComponentReconcileResult: ComponentReconcileResult{
				modified: true,
				status:   metav1.ConditionFalse,
				reason:   "DeploymentNotReady",
				message:  "Deployment is not ready",
				serviceReplicaStatus: &v1beta1.ComponentReplicaStatus{
					ComponentKind:     v1beta1.ComponentKindDeployment,
					ComponentNames:    []string{"test-component"},
					Replicas:          1,
					UpdatedReplicas:   1,
					ReadyReplicas:     new(int32(0)),
					AvailableReplicas: new(int32(0)),
				},
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			g := gomega.NewGomegaWithT(t)

			// Create a scheme with necessary types
			s := scheme.Scheme
			err := v1alpha1.AddToScheme(s)
			g.Expect(err).NotTo(gomega.HaveOccurred())
			err = appsv1.AddToScheme(s)
			g.Expect(err).NotTo(gomega.HaveOccurred())
			err = corev1.AddToScheme(s)
			g.Expect(err).NotTo(gomega.HaveOccurred())

			// Create DynamoComponentDeployment
			dcd := betaDCD(t, &v1alpha1.DynamoComponentDeployment{
				Name:      "test-component",
				Namespace: "default",
				Spec: v1alpha1.DynamoComponentDeploymentSpec{
					BackendFramework: string(dynamo.BackendFrameworkVLLM),
					DynamoComponentDeploymentSharedSpec: v1alpha1.DynamoComponentDeploymentSharedSpec{
						ServiceName:     "test-service",
						DynamoNamespace: new("default"),
						ComponentType:   string(commonconsts.ComponentTypeDecode),
						Replicas:        &tt.replicas,
						ExtraPodSpec: &v1alpha1.ExtraPodSpec{
							MainContainer: &corev1.Container{
								Image: "test-image:latest",
								Args: []string{
									"--test-arg",
								},
							},
						},
					},
				},
			})

			// Prepare objects for fake client
			t.Log("Attach the DCD owner to the existing Deployment fixture")
			// Attach the DCD controller owner before inserting the existing Deployment.
			var objects []client.Object
			objects = append(objects, dcd)
			if tt.existingDeployment != nil {
				ownedDeployment := tt.existingDeployment.DeepCopy()
				ownedDeployment.OwnerReferences = []metav1.OwnerReference{
					*metav1.NewControllerRef(dcd, v1beta1.GroupVersion.WithKind("DynamoComponentDeployment")),
				}
				objects = append(objects, ownedDeployment)
			}
			objects = append(objects, tt.existingObjects...)

			// Set up fake client with the DCD and existing Deployment
			fakeKubeClient := fake.NewClientBuilder().
				WithIndex(&corev1.Pod{}, podcontroller.SelectorIndex, podcontroller.SelectorIndexValues).
				WithScheme(s).
				WithObjects(objects...).
				WithStatusSubresource(objects...).
				Build()

			// Set up reconciler
			recorder := events.NewFakeRecorder(100)
			reconciler := &DynamoComponentDeploymentReconciler{
				Client:        fakeKubeClient,
				Recorder:      recorder,
				Config:        &configv1alpha1.OperatorConfiguration{},
				RuntimeConfig: &controller_common.RuntimeConfig{},
				DockerSecretRetriever: &mockDockerSecretRetriever{
					GetSecretsFunc: func(namespace, imageName string) ([]string, error) {
						return []string{}, nil
					},
				},
			}

			// Call the function under test
			result, err := reconciler.reconcileDeploymentResources(ctx, dcd)
			g.Expect(err).NotTo(gomega.HaveOccurred())

			// Assert the ComponentReconcileResult
			tt.wantComponentReconcileResult.serviceReplicaStatus.RuntimeNamespace = dynamo.GetDCDRuntimeNamespace(dcd)
			tt.wantComponentReconcileResult.gpuShape = &dynamo.GPUShape{}

			g.Expect(result).To(gomega.Equal(tt.wantComponentReconcileResult))
		})
	}
}

// The DCD whose Deployment the crash-loop cases reconcile.
const (
	crashLoopTestDCDName   = "test-component"
	crashLoopTestNamespace = "default"
)

// crashLoopTestDeployment describes the unready Deployment of the crash-loop
// cases' DCD.
func crashLoopTestDeployment() *appsv1.Deployment {
	return &appsv1.Deployment{
		Name:       crashLoopTestDCDName,
		Namespace:  crashLoopTestNamespace,
		Generation: 1,
		Spec: appsv1.DeploymentSpec{
			Replicas: new(int32(1)),
		},
		Status: appsv1.DeploymentStatus{
			ObservedGeneration: 1,
			Replicas:           1,
			UpdatedReplicas:    1,
		},
	}
}

// crashLoopTestTerminatingPod describes a crash-looping Pod of the crash-loop
// cases' DCD that a rollout is deleting.
func crashLoopTestTerminatingPod() *corev1.Pod {
	pod := crashLoopTestPod("test-component-previous-a", crashLoopTestDCDName)
	pod.DeletionTimestamp = new(metav1.Now())
	// The fake client refuses a deleted object that no finalizer holds.
	pod.Finalizers = []string{"test.nvidia.com/hold"}
	return pod
}

func Test_reconcileDeploymentResources_DoesNotRecycleFailedRestorePods(t *testing.T) {
	ctx := context.Background()
	g := gomega.NewGomegaWithT(t)

	s := scheme.Scheme
	g.Expect(v1alpha1.AddToScheme(s)).To(gomega.Succeed())
	g.Expect(appsv1.AddToScheme(s)).To(gomega.Succeed())
	g.Expect(corev1.AddToScheme(s)).To(gomega.Succeed())

	replicas := int32(1)
	dcd := betaDCD(t, &v1alpha1.DynamoComponentDeployment{
		Name:      "test-component",
		Namespace: "default",
		Spec: v1alpha1.DynamoComponentDeploymentSpec{
			BackendFramework: string(dynamo.BackendFrameworkVLLM),
			DynamoComponentDeploymentSharedSpec: v1alpha1.DynamoComponentDeploymentSharedSpec{
				ServiceName:     "test-service",
				DynamoNamespace: new("default"),
				ComponentType:   string(commonconsts.ComponentTypeDecode),
				Replicas:        &replicas,
				ExtraPodSpec: &v1alpha1.ExtraPodSpec{
					MainContainer: &corev1.Container{
						Image: "test-image:latest",
						Args:  []string{"--test-arg"},
					},
				},
			},
		},
	})

	deployment := &appsv1.Deployment{
		Name:       "test-component",
		Namespace:  "default",
		Generation: 1,
		Spec: appsv1.DeploymentSpec{
			Replicas: new(int32(1)),
		},
		Status: appsv1.DeploymentStatus{
			ObservedGeneration: 1,
			Replicas:           1,
			UpdatedReplicas:    1,
			ReadyReplicas:      0,
			AvailableReplicas:  0,
			Conditions: []appsv1.DeploymentCondition{
				{
					Type:   appsv1.DeploymentAvailable,
					Status: corev1.ConditionFalse,
				},
			},
		},
	}
	t.Log("Attach the DCD owner to the failed-restore Deployment fixture")
	// Attach the DCD controller owner before reconciling the failed-restore fixture.
	deployment.OwnerReferences = []metav1.OwnerReference{
		*metav1.NewControllerRef(dcd, v1beta1.GroupVersion.WithKind("DynamoComponentDeployment")),
	}

	fakeKubeClient := fake.NewClientBuilder().
		WithIndex(&corev1.Pod{}, podcontroller.SelectorIndex, podcontroller.SelectorIndexValues).
		WithScheme(s).
		WithObjects(dcd, deployment).
		WithStatusSubresource(dcd, deployment).
		Build()

	reconciler := &DynamoComponentDeploymentReconciler{
		Client:        fakeKubeClient,
		Recorder:      events.NewFakeRecorder(100),
		Config:        &configv1alpha1.OperatorConfiguration{},
		RuntimeConfig: &controller_common.RuntimeConfig{},
		DockerSecretRetriever: &mockDockerSecretRetriever{
			GetSecretsFunc: func(namespace, imageName string) ([]string, error) {
				return []string{}, nil
			},
		},
	}

	result, err := reconciler.reconcileDeploymentResources(ctx, dcd)
	g.Expect(err).NotTo(gomega.HaveOccurred())
	g.Expect(result).To(gomega.Equal(ComponentReconcileResult{
		modified: true,
		status:   metav1.ConditionFalse,
		reason:   "DeploymentNotReady",
		message:  "Deployment is not ready",
		serviceReplicaStatus: &v1beta1.ComponentReplicaStatus{
			ComponentKind:     v1beta1.ComponentKindDeployment,
			ComponentNames:    []string{"test-component"},
			RuntimeNamespace:  "default",
			Replicas:          1,
			UpdatedReplicas:   1,
			ReadyReplicas:     new(int32(0)),
			AvailableReplicas: new(int32(0)),
		},
		gpuShape: &dynamo.GPUShape{},
	}))

}

func Test_setStatusConditionAndServiceReplicaStatus(t *testing.T) {
	ctx := context.Background()

	tests := []struct {
		name                     string
		componentReconcileResult ComponentReconcileResult
		wantConditions           []metav1.Condition
		wantServiceReplicaStatus *v1beta1.ComponentReplicaStatus
		wantObservedGeneration   int64
	}{
		{
			name: "deployment backed DCD that is unready",
			componentReconcileResult: ComponentReconcileResult{
				modified: true,
				status:   metav1.ConditionFalse,
				reason:   "DeploymentNotReady",
				message:  "Deployment is not ready",
				serviceReplicaStatus: &v1beta1.ComponentReplicaStatus{
					ComponentKind:     v1beta1.ComponentKindDeployment,
					Replicas:          1,
					UpdatedReplicas:   1,
					ReadyReplicas:     new(int32(1)),
					AvailableReplicas: new(int32(0)),
				},
			},
			wantConditions: []metav1.Condition{
				{
					Type:    v1alpha1.DynamoGraphDeploymentConditionTypeAvailable,
					Status:  metav1.ConditionFalse,
					Reason:  "DeploymentNotReady",
					Message: "Deployment is not ready",
				},
				{
					Type:    v1alpha1.DynamoGraphDeploymentConditionTypeDynamoComponentReady,
					Status:  metav1.ConditionFalse,
					Reason:  "ComponentNotReady",
					Message: "DynamoComponent is not ready",
				},
			},
			wantServiceReplicaStatus: &v1beta1.ComponentReplicaStatus{
				ComponentKind:     v1beta1.ComponentKindDeployment,
				Replicas:          1,
				UpdatedReplicas:   1,
				ReadyReplicas:     new(int32(1)),
				AvailableReplicas: new(int32(0)),
			},
		},
		{
			name: "deployment backed DCD that is ready",
			componentReconcileResult: ComponentReconcileResult{
				modified: true,
				status:   metav1.ConditionTrue,
				reason:   "DeploymentReady",
				message:  "Deployment is ready",
				serviceReplicaStatus: &v1beta1.ComponentReplicaStatus{
					ComponentKind:     v1beta1.ComponentKindDeployment,
					Replicas:          2,
					UpdatedReplicas:   2,
					ReadyReplicas:     new(int32(2)),
					AvailableReplicas: new(int32(2)),
				},
			},
			wantConditions: []metav1.Condition{
				{
					Type:    v1alpha1.DynamoGraphDeploymentConditionTypeAvailable,
					Status:  metav1.ConditionTrue,
					Reason:  "DeploymentReady",
					Message: "Deployment is ready",
				},
				{
					Type:    v1alpha1.DynamoGraphDeploymentConditionTypeDynamoComponentReady,
					Status:  metav1.ConditionTrue,
					Reason:  "ComponentReady",
					Message: "DynamoComponent is ready",
				},
			},
			wantServiceReplicaStatus: &v1beta1.ComponentReplicaStatus{
				ComponentKind:     v1beta1.ComponentKindDeployment,
				Replicas:          2,
				UpdatedReplicas:   2,
				ReadyReplicas:     new(int32(2)),
				AvailableReplicas: new(int32(2)),
			},
		},
		{
			name: "LWS backed DCD that is unready",
			componentReconcileResult: ComponentReconcileResult{
				modified: true,
				status:   metav1.ConditionFalse,
				reason:   "SomeLeaderWorkerSetsNotReady",
				message:  "Some LeaderWorkerSets are not ready",
				serviceReplicaStatus: &v1beta1.ComponentReplicaStatus{
					ComponentKind:   v1beta1.ComponentKindLeaderWorkerSet,
					Replicas:        3,
					UpdatedReplicas: 2,
					ReadyReplicas:   new(int32(2)),
				},
			},
			wantConditions: []metav1.Condition{
				{
					Type:    v1alpha1.DynamoGraphDeploymentConditionTypeAvailable,
					Status:  metav1.ConditionFalse,
					Reason:  "SomeLeaderWorkerSetsNotReady",
					Message: "Some LeaderWorkerSets are not ready",
				},
				{
					Type:    v1alpha1.DynamoGraphDeploymentConditionTypeDynamoComponentReady,
					Status:  metav1.ConditionFalse,
					Reason:  "ComponentNotReady",
					Message: "DynamoComponent is not ready",
				},
			},
			wantServiceReplicaStatus: &v1beta1.ComponentReplicaStatus{
				ComponentKind:   v1beta1.ComponentKindLeaderWorkerSet,
				Replicas:        3,
				UpdatedReplicas: 2,
				ReadyReplicas:   new(int32(2)),
			},
		},
		{
			name: "LWS backed DCD that is ready",
			componentReconcileResult: ComponentReconcileResult{
				modified: true,
				status:   metav1.ConditionTrue,
				reason:   "AllLeaderWorkerSetsReady",
				message:  "All LeaderWorkerSets are ready",
				serviceReplicaStatus: &v1beta1.ComponentReplicaStatus{
					ComponentKind:   v1beta1.ComponentKindLeaderWorkerSet,
					Replicas:        3,
					UpdatedReplicas: 3,
					ReadyReplicas:   new(int32(3)),
				},
			},
			wantConditions: []metav1.Condition{
				{
					Type:    v1alpha1.DynamoGraphDeploymentConditionTypeAvailable,
					Status:  metav1.ConditionTrue,
					Reason:  "AllLeaderWorkerSetsReady",
					Message: "All LeaderWorkerSets are ready",
				},
				{
					Type:    v1alpha1.DynamoGraphDeploymentConditionTypeDynamoComponentReady,
					Status:  metav1.ConditionTrue,
					Reason:  "ComponentReady",
					Message: "DynamoComponent is ready",
				},
			},
			wantServiceReplicaStatus: &v1beta1.ComponentReplicaStatus{
				ComponentKind:   v1beta1.ComponentKindLeaderWorkerSet,
				Replicas:        3,
				UpdatedReplicas: 3,
				ReadyReplicas:   new(int32(3)),
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			g := gomega.NewGomegaWithT(t)

			// Create a scheme with necessary types
			s := scheme.Scheme
			err := v1alpha1.AddToScheme(s)
			g.Expect(err).NotTo(gomega.HaveOccurred())

			// Create DynamoComponentDeployment
			generation := int64(5)
			dcd := betaDCD(t, &v1alpha1.DynamoComponentDeployment{
				Name:       "test-component",
				Namespace:  "default",
				Generation: generation,
				Spec: v1alpha1.DynamoComponentDeploymentSpec{
					BackendFramework: string(dynamo.BackendFrameworkVLLM),
					DynamoComponentDeploymentSharedSpec: v1alpha1.DynamoComponentDeploymentSharedSpec{
						ServiceName:     "test-service",
						DynamoNamespace: new("default"),
						ComponentType:   string(commonconsts.ComponentTypeDecode),
					},
				},
			})

			// Set up fake client with the DCD
			fakeKubeClient := fake.NewClientBuilder().
				WithScheme(s).
				WithObjects(dcd).
				WithStatusSubresource(dcd).
				Build()

			// Set up reconciler
			recorder := events.NewFakeRecorder(100)
			reconciler := &DynamoComponentDeploymentReconciler{
				Client:   fakeKubeClient,
				Recorder: recorder,
			}

			// Create the request
			req := ctrl.Request{
				Name:      "test-component",
				Namespace: "default",
			}

			err = reconciler.setStatusConditionAndServiceReplicaStatus(ctx, dcd, tt.componentReconcileResult, true)
			g.Expect(err).NotTo(gomega.HaveOccurred())

			// Fetch the updated DCD to verify status was set
			updatedDCD := betaDCD(t, &v1alpha1.DynamoComponentDeployment{})
			err = fakeKubeClient.Get(ctx, req.NamespacedName, updatedDCD)
			g.Expect(err).NotTo(gomega.HaveOccurred())

			// Assert the status conditions
			g.Expect(updatedDCD.Status.Conditions).To(gomega.HaveLen(len(tt.wantConditions)))

			// Clear LastTransitionTime from actual conditions for comparison
			actualConditions := make([]metav1.Condition, len(updatedDCD.Status.Conditions))
			for i, cond := range updatedDCD.Status.Conditions {
				cond.LastTransitionTime = metav1.Time{}
				actualConditions[i] = cond
			}

			g.Expect(actualConditions).To(gomega.ConsistOf(tt.wantConditions))
			// Assert the service replica status
			g.Expect(updatedDCD.Status.Component).To(gomega.Equal(tt.wantServiceReplicaStatus))

			// Assert the observed generation
			g.Expect(updatedDCD.Status.ObservedGeneration).To(gomega.Equal(generation))
		})
	}
}

func TestSetStatusConditionAndServiceReplicaStatusPublishesGPUShape(t *testing.T) {
	t.Log("Build a component and a provider-resolved GPU shape")
	dcd := &v1beta1.DynamoComponentDeployment{
		Name:       "dra-worker",
		Namespace:  "default",
		Generation: 1,
		Spec:       v1beta1.DynamoComponentDeploymentSpec{},
	}
	kubeClient := fake.NewClientBuilder().
		WithScheme(scheme.Scheme).
		WithObjects(dcd).
		WithStatusSubresource(dcd).
		Build()
	reconciler := &DynamoComponentDeploymentReconciler{Client: kubeClient}
	componentStatus := &v1beta1.ComponentReplicaStatus{
		ComponentKind: v1beta1.ComponentKindDeployment,
	}
	reconcileResult := ComponentReconcileResult{
		status:               metav1.ConditionTrue,
		reason:               "DeploymentReady",
		message:              "Deployment is ready",
		serviceReplicaStatus: componentStatus,
		gpuShape: &dynamo.GPUShape{
			GPUsPerEngine:  2,
			GPUsPerReplica: 3,
		},
	}

	t.Log("Publish the renderer-provided shape in DCD status")
	require.NoError(t, reconciler.setStatusConditionAndServiceReplicaStatus(t.Context(), dcd, reconcileResult, true))
	updated := &v1beta1.DynamoComponentDeployment{}
	require.NoError(t, kubeClient.Get(t.Context(), client.ObjectKeyFromObject(dcd), updated))
	require.NotNil(t, updated.Status.Component.GPUsPerEngine)
	require.NotNil(t, updated.Status.Component.GPUsPerReplica)
	assert.Equal(t, int64(2), *updated.Status.Component.GPUsPerEngine)
	assert.Equal(t, int64(3), *updated.Status.Component.GPUsPerReplica)

	t.Log("Publish an explicit zero after a successful non-GPU observation")
	reconcileResult.gpuShape = &dynamo.GPUShape{}
	require.NoError(t, reconciler.setStatusConditionAndServiceReplicaStatus(t.Context(), dcd, reconcileResult, true))
	require.NoError(t, kubeClient.Get(t.Context(), client.ObjectKeyFromObject(dcd), updated))
	require.NotNil(t, updated.Status.Component.GPUsPerEngine)
	require.NotNil(t, updated.Status.Component.GPUsPerReplica)
	assert.Equal(t, int64(0), *updated.Status.Component.GPUsPerEngine)
	assert.Equal(t, int64(0), *updated.Status.Component.GPUsPerReplica)

	t.Log("Clear both fields before reporting a later provider failure")
	require.NoError(t, reconciler.clearDCDComponentProjections(t.Context(), ctrl.Request{
		NamespacedName: client.ObjectKeyFromObject(dcd),
	}))
	require.NoError(t, kubeClient.Get(t.Context(), client.ObjectKeyFromObject(dcd), updated))
	assert.Nil(t, updated.Status.Component.GPUsPerEngine)
	assert.Nil(t, updated.Status.Component.GPUsPerReplica)
}

func assertFailedReconcileStatusWrite(t *testing.T, failedGen int64, obj client.Object) {
	t.Helper()
	stored, ok := obj.(*v1beta1.DynamoComponentDeployment)
	if !ok {
		return
	}
	if ready, _ := stored.IsReady(); ready {
		t.Errorf("status write reports generation %d as Available while its reconcile failed", stored.Generation)
	}
	if stored.Status.ObservedGeneration == failedGen {
		available := meta.FindStatusCondition(stored.Status.Conditions, v1beta1.DynamoComponentDeploymentConditionTypeAvailable)
		if available == nil || available.Status != metav1.ConditionFalse {
			t.Errorf("status write records failed generation %d without Available=False: %#v", failedGen, available)
		}
		componentReady := meta.FindStatusCondition(stored.Status.Conditions, v1beta1.DynamoComponentDeploymentConditionTypeDynamoComponentReady)
		if componentReady == nil || componentReady.Status != metav1.ConditionUnknown {
			t.Errorf("status write records failed generation %d without DynamoComponentReady=Unknown: %#v", failedGen, componentReady)
		}
	}
}

func TestReconcileRecordsWorkloadReplicasWhenGPUShapeFails(t *testing.T) {
	tests := []struct {
		name               string
		backend            dynamo.BackendFramework
		multinode          bool
		deployment         *appsv1.Deployment
		lws                *leaderworkersetv1.LeaderWorkerSet
		wantKind           v1beta1.ComponentKind
		wantObservedGen    int64
		wantReplicas       int32
		wantUpdated        int32
		wantReady          int32
		wantAvailable      *int32
		wantComponentReady metav1.ConditionStatus
		wantDrained        bool
	}{
		{
			name:    "Deployment drained to zero",
			backend: dynamo.BackendFrameworkVLLM,
			deployment: &appsv1.Deployment{
				Name:       "worker-old",
				Namespace:  "default",
				Generation: 2,
				Spec:       appsv1.DeploymentSpec{Replicas: new(int32(2))},
				Status: appsv1.DeploymentStatus{
					ObservedGeneration: 2,
					Replicas:           0,
					UpdatedReplicas:    0,
					ReadyReplicas:      0,
					AvailableReplicas:  0,
				},
			},
			wantKind:           v1beta1.ComponentKindDeployment,
			wantObservedGen:    3,
			wantAvailable:      new(int32(0)),
			wantComponentReady: metav1.ConditionUnknown,
			wantDrained:        true,
		},
		{
			name:    "Deployment with a Pod still running",
			backend: dynamo.BackendFrameworkVLLM,
			deployment: &appsv1.Deployment{
				Name:       "worker-old",
				Namespace:  "default",
				Generation: 2,
				Spec:       appsv1.DeploymentSpec{Replicas: new(int32(2))},
				Status: appsv1.DeploymentStatus{
					ObservedGeneration: 2,
					Replicas:           1,
					UpdatedReplicas:    1,
					ReadyReplicas:      1,
					AvailableReplicas:  1,
				},
			},
			wantKind:           v1beta1.ComponentKindDeployment,
			wantObservedGen:    3,
			wantReplicas:       1,
			wantUpdated:        1,
			wantReady:          1,
			wantAvailable:      new(int32(1)),
			wantComponentReady: metav1.ConditionUnknown,
		},
		{
			name:    "Deployment has not yet observed scale-to-zero spec",
			backend: dynamo.BackendFrameworkVLLM,
			deployment: &appsv1.Deployment{
				Name:       "worker-old",
				Namespace:  "default",
				Generation: 2,
				Spec:       appsv1.DeploymentSpec{Replicas: new(int32(2))},
				Status: appsv1.DeploymentStatus{
					ObservedGeneration: 1,
					Replicas:           0,
					UpdatedReplicas:    0,
					ReadyReplicas:      0,
					AvailableReplicas:  0,
				},
			},
			wantKind:           v1beta1.ComponentKindDeployment,
			wantObservedGen:    1,
			wantReplicas:       2,
			wantUpdated:        2,
			wantReady:          2,
			wantAvailable:      new(int32(2)),
			wantComponentReady: metav1.ConditionTrue,
		},
		{
			name:      "LeaderWorkerSet drained to zero",
			backend:   dynamo.BackendFrameworkSGLang,
			multinode: true,
			lws: &leaderworkersetv1.LeaderWorkerSet{
				Name:       "worker-old-0",
				Namespace:  "default",
				Generation: 2,
				Spec:       leaderworkersetv1.LeaderWorkerSetSpec{Replicas: new(int32(2))},
				Status: leaderworkersetv1.LeaderWorkerSetStatus{
					ObservedGeneration: 2,
					Replicas:           0,
					UpdatedReplicas:    0,
					ReadyReplicas:      0,
				},
			},
			wantKind:           v1beta1.ComponentKindLeaderWorkerSet,
			wantObservedGen:    3,
			wantComponentReady: metav1.ConditionUnknown,
			wantDrained:        true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Log("Create a worker DCD scaled to zero whose ResourceClaimTemplate is already deleted and whose status holds stale replicas and projections")
			s := scheme.Scheme
			require.NoError(t, resourcev1.AddToScheme(s))
			require.NoError(t, leaderworkersetv1.AddToScheme(s))
			dcd := &v1beta1.DynamoComponentDeployment{
				Name:       "worker-old",
				Namespace:  "default",
				Generation: 3,
				Spec: v1beta1.DynamoComponentDeploymentSpec{
					BackendFramework: string(tt.backend),
					DynamoComponentDeploymentSharedSpec: v1beta1.DynamoComponentDeploymentSharedSpec{
						ComponentName: "worker",
						ComponentType: v1beta1.ComponentTypeWorker,
						Replicas:      new(int32(0)),
						PodTemplate: &corev1.PodTemplateSpec{
							Spec: corev1.PodSpec{
								ResourceClaims: []corev1.PodResourceClaim{{
									Name:                      "gpus",
									ResourceClaimTemplateName: new("worker-gpu"),
								}},
								Containers: []corev1.Container{{
									Name:    commonconsts.MainContainerName,
									Image:   "worker-test",
									Command: []string{"python3"},
									Args:    []string{"-m", "dynamo." + string(tt.backend), "--tensor-parallel-size", "2"},
									Resources: corev1.ResourceRequirements{
										Claims: []corev1.ResourceClaim{{Name: "gpus"}},
									},
								}},
							},
						},
					},
				},
				Status: v1beta1.DynamoComponentDeploymentStatus{
					ObservedGeneration: 1,
					Conditions: []metav1.Condition{
						{
							Type:               v1beta1.DynamoComponentDeploymentConditionTypeAvailable,
							Status:             metav1.ConditionTrue,
							Reason:             "DeploymentReady",
							Message:            "Deployment is ready",
							LastTransitionTime: metav1.Now(),
						},
						{
							Type:               v1beta1.DynamoComponentDeploymentConditionTypeDynamoComponentReady,
							Status:             metav1.ConditionTrue,
							Reason:             "ComponentReady",
							Message:            "DynamoComponent is ready",
							LastTransitionTime: metav1.Now(),
						},
					},
					Component: &v1beta1.ComponentReplicaStatus{
						ComponentKind:        tt.wantKind,
						ComponentNames:       []string{"worker-old"},
						Replicas:             2,
						UpdatedReplicas:      2,
						ReadyReplicas:        new(int32(2)),
						AvailableReplicas:    new(int32(2)),
						GPUsPerEngine:        new(int64(2)),
						GPUsPerReplica:       new(int64(2)),
						ServedModelName:      "meta-llama/Llama-3",
						RuntimeComponentName: "worker",
						GPUPowerLimitWatts:   new(int64(700)),
					},
				},
			}
			if tt.multinode {
				dcd.Spec.Multinode = &v1beta1.MultinodeSpec{NodeCount: 2}
			}
			objects := []client.Object{dcd, &resourcev1.DeviceClass{Name: "gpu.nvidia.com"}}
			if tt.deployment != nil {
				deployment := tt.deployment.DeepCopy()
				deployment.OwnerReferences = []metav1.OwnerReference{
					*metav1.NewControllerRef(dcd, v1beta1.GroupVersion.WithKind("DynamoComponentDeployment")),
				}
				objects = append(objects, deployment)
			}
			if tt.lws != nil {
				lws := tt.lws.DeepCopy()
				lws.OwnerReferences = []metav1.OwnerReference{
					*metav1.NewControllerRef(dcd, v1beta1.GroupVersion.WithKind("DynamoComponentDeployment")),
				}
				objects = append(objects, lws)
			}

			t.Log("Reject any status write that reports the new generation as Available or DynamoComponentReady=True while its reconcile failed")
			base := fake.NewClientBuilder().
				WithIndex(&corev1.Pod{}, podcontroller.SelectorIndex, podcontroller.SelectorIndexValues).
				WithScheme(s).
				WithObjects(objects...).
				WithStatusSubresource(&v1beta1.DynamoComponentDeployment{}, &appsv1.Deployment{}, &leaderworkersetv1.LeaderWorkerSet{}).
				Build()
			kubeClient := interceptor.NewClient(base, interceptor.Funcs{
				SubResourceUpdate: func(ctx context.Context, c client.Client, subResource string, obj client.Object, opts ...client.SubResourceUpdateOption) error {
					assertFailedReconcileStatusWrite(t, dcd.Generation, obj)
					return c.SubResource(subResource).Update(ctx, obj, opts...)
				},
				SubResourcePatch: func(ctx context.Context, c client.Client, subResource string, obj client.Object, patch client.Patch, opts ...client.SubResourcePatchOption) error {
					assertFailedReconcileStatusWrite(t, dcd.Generation, obj)
					return c.SubResource(subResource).Patch(ctx, obj, patch, opts...)
				},
			})
			reconciler := &DynamoComponentDeploymentReconciler{
				Client:        kubeClient,
				Recorder:      events.NewFakeRecorder(100),
				Config:        &configv1alpha1.OperatorConfiguration{},
				RuntimeConfig: &controller_common.RuntimeConfig{Gate: features.Gates{LWS: tt.multinode}},
				DockerSecretRetriever: &mockDockerSecretRetriever{
					GetSecretsFunc: func(namespace, imageName string) ([]string, error) {
						return nil, nil
					},
				},
			}

			t.Log("Reconcile, which scales the existing workload to zero and then fails to resolve its GPU shape")
			_, err := reconciler.Reconcile(t.Context(), ctrl.Request{NamespacedName: client.ObjectKeyFromObject(dcd)})
			require.ErrorContains(t, err, "GPU shape")

			t.Log("Verify the underlying workload was scaled to zero")
			if tt.deployment != nil {
				deployment := &appsv1.Deployment{}
				require.NoError(t, kubeClient.Get(t.Context(), client.ObjectKeyFromObject(tt.deployment), deployment))
				require.NotNil(t, deployment.Spec.Replicas)
				assert.Equal(t, int32(0), *deployment.Spec.Replicas)
			}
			if tt.lws != nil {
				lws := &leaderworkersetv1.LeaderWorkerSet{}
				require.NoError(t, kubeClient.Get(t.Context(), client.ObjectKeyFromObject(tt.lws), lws))
				require.NotNil(t, lws.Spec.Replicas)
				assert.Equal(t, int32(0), *lws.Spec.Replicas)
			}

			t.Log("Verify the status reports observed replicas when the workload observed its spec and clears stale projections")
			stored := &v1beta1.DynamoComponentDeployment{}
			require.NoError(t, kubeClient.Get(t.Context(), client.ObjectKeyFromObject(dcd), stored))
			assert.Equal(t, tt.wantObservedGen, stored.Status.ObservedGeneration)
			require.NotNil(t, stored.Status.Component)
			assert.Equal(t, tt.wantKind, stored.Status.Component.ComponentKind)
			assert.Equal(t, tt.wantReplicas, stored.Status.Component.Replicas)
			assert.Equal(t, tt.wantUpdated, stored.Status.Component.UpdatedReplicas)
			require.NotNil(t, stored.Status.Component.ReadyReplicas)
			assert.Equal(t, tt.wantReady, *stored.Status.Component.ReadyReplicas)
			assert.Equal(t, tt.wantAvailable, stored.Status.Component.AvailableReplicas)
			assert.Nil(t, stored.Status.Component.GPUsPerEngine)
			assert.Nil(t, stored.Status.Component.GPUsPerReplica)
			assert.Empty(t, stored.Status.Component.ServedModelName)
			assert.Empty(t, stored.Status.Component.RuntimeComponentName)
			assert.Nil(t, stored.Status.Component.GPUPowerLimitWatts)

			t.Log("Verify the failure is reported as unavailable and not ready")
			ready, _ := stored.IsReady()
			assert.False(t, ready)
			available := meta.FindStatusCondition(stored.Status.Conditions, v1beta1.DynamoComponentDeploymentConditionTypeAvailable)
			require.NotNil(t, available)
			assert.Equal(t, metav1.ConditionFalse, available.Status)
			assert.Equal(t, "Reconciling", available.Reason)
			assert.Contains(t, available.Message, `"worker-gpu" not found`)
			componentReady := meta.FindStatusCondition(stored.Status.Conditions, v1beta1.DynamoComponentDeploymentConditionTypeDynamoComponentReady)
			require.NotNil(t, componentReady)
			assert.Equal(t, tt.wantComponentReady, componentReady.Status)

			t.Log("Verify the rollout's drain gate sees the workload's replicas")
			assert.Equal(t, tt.wantDrained, oldWorkerDCDsAtZero([]*v1beta1.DynamoComponentDeployment{stored}))
		})
	}
}

func TestReconcileErrorStatusPreservation(t *testing.T) {
	tests := []struct {
		name               string
		failDeployment     bool
		failService        bool
		bumpGeneration     bool
		wantErrContains    string
		wantGeneration     int64
		wantObservedGen    int64
		wantReplicas       int32
		wantReady          int32
		wantAvailable      int32
		wantComponentReady metav1.ConditionStatus
		wantDrained        bool
		wantStatusKept     bool
	}{
		{
			name:               "failure before workload sync preserves observed generation and replicas",
			failDeployment:     true,
			wantErrContains:    "deployment update blocked",
			wantGeneration:     3,
			wantObservedGen:    1,
			wantReplicas:       2,
			wantReady:          2,
			wantAvailable:      2,
			wantComponentReady: metav1.ConditionTrue,
		},
		{
			name:               "failure during service sync still records synced workload replicas",
			failService:        true,
			wantErrContains:    "service sync blocked",
			wantGeneration:     3,
			wantObservedGen:    3,
			wantComponentReady: metav1.ConditionUnknown,
			wantDrained:        true,
		},
		{
			name:            "concurrent spec bump leaves status for the next reconcile",
			failService:     true,
			bumpGeneration:  true,
			wantErrContains: "service sync blocked",
			wantGeneration:  4,
			wantObservedGen: 1,
			wantReplicas:    2,
			wantStatusKept:  true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Log("Seed a worker DCD with stale replicas and projections alongside an existing drained Deployment")
			s := scheme.Scheme
			require.NoError(t, resourcev1.AddToScheme(s))
			dcd := &v1beta1.DynamoComponentDeployment{
				Name:       "worker-old",
				Namespace:  "default",
				Generation: 3,
				Spec: v1beta1.DynamoComponentDeploymentSpec{
					BackendFramework: string(dynamo.BackendFrameworkVLLM),
					DynamoComponentDeploymentSharedSpec: v1beta1.DynamoComponentDeploymentSharedSpec{
						ComponentName: "worker",
						ComponentType: v1beta1.ComponentTypeWorker,
						Replicas:      new(int32(0)),
						PodTemplate: &corev1.PodTemplateSpec{
							Spec: corev1.PodSpec{
								Containers: []corev1.Container{{
									Name:    commonconsts.MainContainerName,
									Image:   "vllm-test",
									Command: []string{"python3"},
									Args:    []string{"-m", "dynamo.vllm"},
								}},
							},
						},
					},
				},
				Status: v1beta1.DynamoComponentDeploymentStatus{
					ObservedGeneration: 1,
					Conditions: []metav1.Condition{
						{
							Type:               v1beta1.DynamoComponentDeploymentConditionTypeAvailable,
							Status:             metav1.ConditionTrue,
							Reason:             "DeploymentReady",
							Message:            "Deployment is ready",
							LastTransitionTime: metav1.Now(),
						},
						{
							Type:               v1beta1.DynamoComponentDeploymentConditionTypeDynamoComponentReady,
							Status:             metav1.ConditionTrue,
							Reason:             "ComponentReady",
							Message:            "DynamoComponent is ready",
							LastTransitionTime: metav1.Now(),
						},
					},
					Component: &v1beta1.ComponentReplicaStatus{
						ComponentKind:        v1beta1.ComponentKindDeployment,
						ComponentNames:       []string{"worker-old"},
						Replicas:             2,
						UpdatedReplicas:      2,
						ReadyReplicas:        new(int32(2)),
						AvailableReplicas:    new(int32(2)),
						GPUsPerEngine:        new(int64(2)),
						GPUsPerReplica:       new(int64(2)),
						ServedModelName:      "meta-llama/Llama-3",
						RuntimeComponentName: "worker",
						GPUPowerLimitWatts:   new(int64(700)),
					},
				},
			}
			deployment := &appsv1.Deployment{
				Name:       "worker-old",
				Namespace:  "default",
				Generation: 2,
				OwnerReferences: []metav1.OwnerReference{
					*metav1.NewControllerRef(dcd, v1beta1.GroupVersion.WithKind("DynamoComponentDeployment")),
				},
				Spec: appsv1.DeploymentSpec{Replicas: new(int32(2))},
				Status: appsv1.DeploymentStatus{
					ObservedGeneration: 2,
					Replicas:           0,
					UpdatedReplicas:    0,
					ReadyReplicas:      0,
					AvailableReplicas:  0,
				},
			}

			t.Log("Inject the targeted reconcile failure and reject any status write that marks the failed generation ready")
			base := fake.NewClientBuilder().
				WithIndex(&corev1.Pod{}, podcontroller.SelectorIndex, podcontroller.SelectorIndexValues).
				WithScheme(s).
				WithObjects(dcd, deployment).
				WithStatusSubresource(&v1beta1.DynamoComponentDeployment{}, &appsv1.Deployment{}).
				Build()
			kubeClient := interceptor.NewClient(base, interceptor.Funcs{
				Get: func(ctx context.Context, c client.WithWatch, key client.ObjectKey, obj client.Object, opts ...client.GetOption) error {
					if tt.failService {
						if _, ok := obj.(*corev1.Service); ok {
							if tt.bumpGeneration {
								live := &v1beta1.DynamoComponentDeployment{}
								require.NoError(t, c.Get(ctx, client.ObjectKeyFromObject(dcd), live))
								live.Generation = 4
								require.NoError(t, c.Update(ctx, live))
							}
							return errors.New("service sync blocked")
						}
					}
					return c.Get(ctx, key, obj, opts...)
				},
				Update: func(ctx context.Context, c client.WithWatch, obj client.Object, opts ...client.UpdateOption) error {
					if tt.failDeployment {
						if _, ok := obj.(*appsv1.Deployment); ok {
							return errors.New("deployment update blocked")
						}
					}
					return c.Update(ctx, obj, opts...)
				},
				SubResourceUpdate: func(ctx context.Context, c client.Client, subResource string, obj client.Object, opts ...client.SubResourceUpdateOption) error {
					assertFailedReconcileStatusWrite(t, dcd.Generation, obj)
					return c.SubResource(subResource).Update(ctx, obj, opts...)
				},
				SubResourcePatch: func(ctx context.Context, c client.Client, subResource string, obj client.Object, patch client.Patch, opts ...client.SubResourcePatchOption) error {
					assertFailedReconcileStatusWrite(t, dcd.Generation, obj)
					return c.SubResource(subResource).Patch(ctx, obj, patch, opts...)
				},
			})
			reconciler := &DynamoComponentDeploymentReconciler{
				Client:        kubeClient,
				Recorder:      events.NewFakeRecorder(100),
				Config:        &configv1alpha1.OperatorConfiguration{},
				RuntimeConfig: &controller_common.RuntimeConfig{},
				DockerSecretRetriever: &mockDockerSecretRetriever{
					GetSecretsFunc: func(namespace, imageName string) ([]string, error) {
						return nil, nil
					},
				},
			}

			t.Log("Reconcile and confirm the injected failure is returned")
			_, err := reconciler.Reconcile(t.Context(), ctrl.Request{NamespacedName: client.ObjectKeyFromObject(dcd)})
			require.ErrorContains(t, err, tt.wantErrContains)

			t.Log("Verify generation, observedGeneration, replica counts, projections, and readiness conditions")
			stored := &v1beta1.DynamoComponentDeployment{}
			require.NoError(t, kubeClient.Get(t.Context(), client.ObjectKeyFromObject(dcd), stored))
			assert.Equal(t, tt.wantGeneration, stored.Generation)
			assert.Equal(t, tt.wantObservedGen, stored.Status.ObservedGeneration)
			require.NotNil(t, stored.Status.Component)
			assert.Equal(t, tt.wantReplicas, stored.Status.Component.Replicas)
			ready, _ := stored.IsReady()
			assert.False(t, ready)
			if tt.wantStatusKept {
				t.Log("Verify the conflicting failure write left the seeded status for the bumped generation's reconcile")
				assert.Equal(t, dcd.Status.Conditions[0].Status, meta.FindStatusCondition(stored.Status.Conditions, v1beta1.DynamoComponentDeploymentConditionTypeAvailable).Status)
				assert.Equal(t, dcd.Status.Component.ServedModelName, stored.Status.Component.ServedModelName)
				return
			}
			require.NotNil(t, stored.Status.Component.ReadyReplicas)
			assert.Equal(t, tt.wantReady, *stored.Status.Component.ReadyReplicas)
			require.NotNil(t, stored.Status.Component.AvailableReplicas)
			assert.Equal(t, tt.wantAvailable, *stored.Status.Component.AvailableReplicas)
			assert.Nil(t, stored.Status.Component.GPUsPerEngine)
			assert.Nil(t, stored.Status.Component.GPUsPerReplica)
			assert.Empty(t, stored.Status.Component.ServedModelName)
			assert.Empty(t, stored.Status.Component.RuntimeComponentName)
			assert.Nil(t, stored.Status.Component.GPUPowerLimitWatts)

			available := meta.FindStatusCondition(stored.Status.Conditions, v1beta1.DynamoComponentDeploymentConditionTypeAvailable)
			require.NotNil(t, available)
			assert.Equal(t, metav1.ConditionFalse, available.Status)
			assert.Equal(t, "Reconciling", available.Reason)
			assert.Contains(t, available.Message, tt.wantErrContains)
			componentReady := meta.FindStatusCondition(stored.Status.Conditions, v1beta1.DynamoComponentDeploymentConditionTypeDynamoComponentReady)
			require.NotNil(t, componentReady)
			assert.Equal(t, tt.wantComponentReady, componentReady.Status)
			assert.Equal(t, tt.wantDrained, oldWorkerDCDsAtZero([]*v1beta1.DynamoComponentDeployment{stored}))
		})
	}
}

func Test_generateDeployment_Strategy(t *testing.T) {
	type args struct {
		annotations map[string]string
	}
	tests := []struct {
		name         string
		args         args
		wantStrategy appsv1.DeploymentStrategy
	}{
		{
			name: "no annotations - default RollingUpdate with default maxSurge and maxUnavailable",
			args: args{
				annotations: nil,
			},
			wantStrategy: appsv1.DeploymentStrategy{
				Type: appsv1.RollingUpdateDeploymentStrategyType,
				RollingUpdate: &appsv1.RollingUpdateDeployment{
					MaxSurge:       new(intstr.FromString("25%")),
					MaxUnavailable: new(intstr.FromString("25%")),
				},
			},
		},
		{
			name: "deployment-strategy annotation with Recreate - strategy is Recreate",
			args: args{
				annotations: map[string]string{
					KubeAnnotationDeploymentStrategy: "Recreate",
				},
			},
			wantStrategy: appsv1.DeploymentStrategy{
				Type: appsv1.RecreateDeploymentStrategyType,
			},
		},
		{
			name: "deployment-strategy Recreate with maxSurge/maxUnavailable - maxSurge/maxUnavailable are ignored",
			args: args{
				annotations: map[string]string{
					KubeAnnotationDeploymentStrategy:                    "Recreate",
					KubeAnnotationDeploymentRollingUpdateMaxSurge:       "50%",
					KubeAnnotationDeploymentRollingUpdateMaxUnavailable: "30%",
				},
			},
			wantStrategy: appsv1.DeploymentStrategy{
				Type: appsv1.RecreateDeploymentStrategyType,
			},
		},
		{
			name: "deployment-strategy RollingUpdate with only maxSurge",
			args: args{
				annotations: map[string]string{
					KubeAnnotationDeploymentStrategy:              "RollingUpdate",
					KubeAnnotationDeploymentRollingUpdateMaxSurge: "50%",
				},
			},
			wantStrategy: appsv1.DeploymentStrategy{
				Type: appsv1.RollingUpdateDeploymentStrategyType,
				RollingUpdate: &appsv1.RollingUpdateDeployment{
					MaxSurge:       new(intstr.FromString("50%")),
					MaxUnavailable: new(intstr.FromString("25%")),
				},
			},
		},
		{
			name: "deployment-strategy RollingUpdate with only maxUnavailable",
			args: args{
				annotations: map[string]string{
					KubeAnnotationDeploymentStrategy:                    "RollingUpdate",
					KubeAnnotationDeploymentRollingUpdateMaxUnavailable: "10%",
				},
			},
			wantStrategy: appsv1.DeploymentStrategy{
				Type: appsv1.RollingUpdateDeploymentStrategyType,
				RollingUpdate: &appsv1.RollingUpdateDeployment{
					MaxSurge:       new(intstr.FromString("25%")),
					MaxUnavailable: new(intstr.FromString("10%")),
				},
			},
		},
		{
			name: "deployment-strategy RollingUpdate with both maxSurge and maxUnavailable",
			args: args{
				annotations: map[string]string{
					KubeAnnotationDeploymentStrategy:                    "RollingUpdate",
					KubeAnnotationDeploymentRollingUpdateMaxSurge:       "40%",
					KubeAnnotationDeploymentRollingUpdateMaxUnavailable: "20%",
				},
			},
			wantStrategy: appsv1.DeploymentStrategy{
				Type: appsv1.RollingUpdateDeploymentStrategyType,
				RollingUpdate: &appsv1.RollingUpdateDeployment{
					MaxSurge:       new(intstr.FromString("40%")),
					MaxUnavailable: new(intstr.FromString("20%")),
				},
			},
		},
		{
			name: "deployment-strategy RollingUpdate with integer maxSurge and maxUnavailable (not percentages)",
			args: args{
				annotations: map[string]string{
					KubeAnnotationDeploymentStrategy:                    "RollingUpdate",
					KubeAnnotationDeploymentRollingUpdateMaxSurge:       "1",
					KubeAnnotationDeploymentRollingUpdateMaxUnavailable: "0",
				},
			},
			wantStrategy: appsv1.DeploymentStrategy{
				Type: appsv1.RollingUpdateDeploymentStrategyType,
				RollingUpdate: &appsv1.RollingUpdateDeployment{
					MaxSurge:       new(intstr.FromInt(1)),
					MaxUnavailable: new(intstr.FromInt(0)),
				},
			},
		},
	}

	// Initialize scheme & add API types
	s := scheme.Scheme
	if err := v1alpha1.AddToScheme(s); err != nil {
		t.Fatalf("Failed to add v1alpha1 to scheme: %v", err)
	}
	if err := corev1.AddToScheme(s); err != nil {
		t.Fatalf("Failed to add corev1 to scheme: %v", err)
	}
	if err := appsv1.AddToScheme(s); err != nil {
		t.Fatalf("Failed to add appsv1 to scheme: %v", err)
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			g := gomega.NewGomegaWithT(t)

			dcd := betaDCD(t, &v1alpha1.DynamoComponentDeployment{
				Name:      "test-deployment-strategy",
				Namespace: "default",
				Spec: v1alpha1.DynamoComponentDeploymentSpec{
					BackendFramework: string(dynamo.BackendFrameworkVLLM),
					DynamoComponentDeploymentSharedSpec: v1alpha1.DynamoComponentDeploymentSharedSpec{
						ServiceName:     "test-service",
						DynamoNamespace: new("default"),
						ComponentType:   string(commonconsts.ComponentTypeDecode),
						Replicas:        new(int32(1)),
						Annotations:     tt.args.annotations,
						ExtraPodSpec: &v1alpha1.ExtraPodSpec{
							MainContainer: &corev1.Container{
								Image: "test-image:latest",
							},
						},
					},
				},
			})

			fakeKubeClient := fake.NewClientBuilder().
				WithScheme(s).
				WithObjects(dcd).
				Build()

			recorder := events.NewFakeRecorder(100)
			reconciler := &DynamoComponentDeploymentReconciler{
				Client:        fakeKubeClient,
				Recorder:      recorder,
				Config:        &configv1alpha1.OperatorConfiguration{},
				RuntimeConfig: &controller_common.RuntimeConfig{},
				DockerSecretRetriever: &mockDockerSecretRetriever{
					GetSecretsFunc: func(namespace, imageName string) ([]string, error) {
						return []string{}, nil
					},
				},
			}

			opt := generateResourceOption{
				dynamoComponentDeployment: dcd,
			}

			deployment, toDelete, err := reconciler.generateDeployment(context.Background(), opt)
			g.Expect(err).NotTo(gomega.HaveOccurred())
			g.Expect(toDelete).To(gomega.BeFalse())
			g.Expect(deployment).NotTo(gomega.BeNil())
			g.Expect(deployment.Spec.Strategy).To(gomega.Equal(tt.wantStrategy))
		})
	}
}

func TestGenerateWorkerPodTemplateSpecDoesNotRequireGPUResource(t *testing.T) {
	s := scheme.Scheme
	require.NoError(t, v1beta1.AddToScheme(s))
	require.NoError(t, corev1.AddToScheme(s))

	dcd := &v1beta1.DynamoComponentDeployment{
		Name:      "worker-no-gpu-check",
		Namespace: "default",
		Spec: v1beta1.DynamoComponentDeploymentSpec{
			BackendFramework: string(dynamo.BackendFrameworkVLLM),
			DynamoComponentDeploymentSharedSpec: v1beta1.DynamoComponentDeploymentSharedSpec{
				ComponentName: "decode",
				ComponentType: v1beta1.ComponentTypeDecode,
				PodTemplate: &corev1.PodTemplateSpec{
					Spec: corev1.PodSpec{
						Containers: []corev1.Container{
							{
								Name:  commonconsts.MainContainerName,
								Image: "nvcr.io/nvidia/dynamo:latest",
								Command: []string{
									"python3",
								},
								Args: []string{
									"-m",
									"dynamo.vllm",
								},
								Resources: corev1.ResourceRequirements{
									Requests: corev1.ResourceList{"cpu": resource.MustParse("1")},
									Limits:   corev1.ResourceList{"cpu": resource.MustParse("1")},
								},
							},
						},
					},
				},
			},
		},
	}

	reconciler := &DynamoComponentDeploymentReconciler{
		Client: fake.NewClientBuilder().
			WithScheme(s).
			WithObjects(dcd).
			Build(),
		Config: &configv1alpha1.OperatorConfiguration{
			Discovery: configv1alpha1.DiscoveryConfiguration{Backend: configv1alpha1.DiscoveryBackendKubernetes},
		},
		RuntimeConfig: &controller_common.RuntimeConfig{},
		DockerSecretRetriever: &mockDockerSecretRetriever{
			GetSecretsFunc: func(namespace, imageName string) ([]string, error) {
				return nil, nil
			},
		},
	}

	got, err := reconciler.workloadRenderer().generateWorkerPodTemplateSpec(
		context.Background(),
		dcd,
		noContainerGPUs(),
	)
	require.NoError(t, err)
	require.NotNil(t, got)
	require.Equal(t, "worker", got.Labels["role"])
	require.Equal(t, commonconsts.MainContainerName, got.Spec.Containers[0].Name)
}

type draReadCounter struct {
	client.Reader
	claimTemplateGets int
	deviceClassGets   int
}

func (r *draReadCounter) Get(ctx context.Context, key client.ObjectKey, obj client.Object, opts ...client.GetOption) error {
	switch obj.(type) {
	case *resourcev1.ResourceClaimTemplate:
		r.claimTemplateGets++
	case *resourcev1.DeviceClass:
		r.deviceClassGets++
	}
	return r.Reader.Get(ctx, key, obj, opts...)
}

func TestRenderMultinodePodTemplateSpecs_VLLMMultinodeDRA(t *testing.T) {
	t.Log("Create a one-GPU ResourceClaimTemplate")
	s := scheme.Scheme
	require.NoError(t, resourcev1.AddToScheme(s))
	claimTemplate := &resourcev1.ResourceClaimTemplate{
		Name: "one-gpu", Namespace: "default",
		Spec: resourcev1.ResourceClaimTemplateSpec{
			Spec: resourcev1.ResourceClaimSpec{
				Devices: resourcev1.DeviceClaim{
					Requests: []resourcev1.DeviceRequest{{
						Name: "gpu",
						Exactly: &resourcev1.ExactDeviceRequest{
							DeviceClassName: "gpu.nvidia.com",
							AllocationMode:  resourcev1.DeviceAllocationModeExactCount,
							Count:           1,
						},
					}},
				},
			},
		},
	}
	deviceClass := &resourcev1.DeviceClass{Name: "gpu.nvidia.com"}

	t.Log("Create an LWS-backed two-node TP=2 vLLM component using only DRA")
	dcd := &v1beta1.DynamoComponentDeployment{
		Name: "dra-test-agg", Namespace: "default",
		Spec: v1beta1.DynamoComponentDeploymentSpec{
			BackendFramework: string(dynamo.BackendFrameworkVLLM),
			DynamoComponentDeploymentSharedSpec: v1beta1.DynamoComponentDeploymentSharedSpec{
				ComponentName: "agg",
				ComponentType: v1beta1.ComponentTypeWorker,
				Multinode:     &v1beta1.MultinodeSpec{NodeCount: 2},
				PodTemplate: &corev1.PodTemplateSpec{
					Annotations: map[string]string{
						commonconsts.KubeAnnotationVLLMDistributedExecutorBackend: "mp",
					},
					Spec: corev1.PodSpec{
						ResourceClaims: []corev1.PodResourceClaim{{
							Name:                      "gpu",
							ResourceClaimTemplateName: new("one-gpu"),
						}},
						Containers: []corev1.Container{{
							Name:    commonconsts.MainContainerName,
							Image:   "vllm-test",
							Command: []string{"python3"},
							Args:    []string{"-m", "dynamo.vllm", "--tensor-parallel-size", "2"},
							Resources: corev1.ResourceRequirements{
								Claims: []corev1.ResourceClaim{{Name: "gpu"}},
							},
						}},
					},
				},
			},
		},
	}
	reconciler := &DynamoComponentDeploymentReconciler{
		Client: fake.NewClientBuilder().
			WithScheme(s).
			WithObjects(dcd, claimTemplate, deviceClass).
			Build(),
		Config:        &configv1alpha1.OperatorConfiguration{},
		RuntimeConfig: &controller_common.RuntimeConfig{},
		DockerSecretRetriever: &mockDockerSecretRetriever{
			GetSecretsFunc: func(namespace, imageName string) ([]string, error) {
				return nil, nil
			},
		},
	}
	t.Log("Resolve DRA once and render both LWS roles")
	reader := &draReadCounter{Reader: reconciler.Client}
	renderer := reconciler.workloadRenderer()
	renderer.reader = reader
	leaderTemplate, workerTemplate, err := renderer.renderMultinodePodTemplateSpecs(t.Context(), dcd)
	require.NoError(t, err)
	assert.Equal(t, 1, reader.claimTemplateGets)
	assert.Equal(t, 1, reader.deviceClassGets)

	t.Log("Verify role-specific MP launch flags and preserved DRA claims")
	leader := leaderTemplate.Spec.Containers[0]
	worker := workerTemplate.Spec.Containers[0]
	assert.Contains(t, leader.Args, "--nnodes")
	assert.Contains(t, leader.Args, "--node-rank")
	assert.Contains(t, leader.Args, "0")
	assert.Contains(t, worker.Args, "--headless")
	assert.Contains(t, worker.Args, "$(LWS_WORKER_INDEX)")
	assert.Equal(t, []corev1.ResourceClaim{{Name: "gpu"}}, leader.Resources.Claims)
	assert.Equal(t, []corev1.ResourceClaim{{Name: "gpu"}}, worker.Resources.Claims)
}

func TestRenderMultinodePodTemplateSpecs_TRTLLMMPISSHSecret(t *testing.T) {
	for _, tc := range []struct {
		name       string
		directDGD  bool
		origin     string
		owners     []metav1.OwnerReference
		authored   *corev1.Volume
		secretName string
		mode       int32
	}{
		{
			name:       "DGD created by operator 1.7 keeps the shared Secret",
			origin:     "1.7.0",
			owners:     []metav1.OwnerReference{{APIVersion: "nvidia.com/v1beta1", Kind: "DynamoGraphDeployment", Name: "graph", UID: "uid-graph", Controller: new(true)}},
			secretName: "mpi-run-ssh-secret", mode: 0644,
		},
		{
			name:       "DGD created by operator 1.8 keeps the shared Secret",
			origin:     "1.8.0",
			owners:     []metav1.OwnerReference{{APIVersion: "nvidia.com/v1beta1", Kind: "DynamoGraphDeployment", Name: "graph", UID: "uid-graph", Controller: new(true)}},
			secretName: "mpi-run-ssh-secret", mode: 0o644,
		},
		{
			name:       "DGD created by operator 1.8 renders both roles with the shared Secret",
			directDGD:  true,
			origin:     "1.8.0",
			secretName: "mpi-run-ssh-secret", mode: 0o644,
		},
		{name: "standalone DCD keeps the shared Secret", secretName: "mpi-run-ssh-secret", mode: 0o644},
		{
			name: "standalone native sidecar DCD keeps its authored Secret volume",
			authored: &corev1.Volume{Name: "mpi-run-ssh-secret", Secret: &corev1.SecretVolumeSource{
				SecretName: "graph-worker-mpi-ssh", DefaultMode: new(int32(0o400)),
			}},
			secretName: "graph-worker-mpi-ssh",
			mode:       0o400,
		},
		{
			name:       "native sidecar DGD child keeps its authored shared Secret",
			owners:     []metav1.OwnerReference{{APIVersion: "nvidia.com/v1beta1", Kind: "DynamoGraphDeployment", Name: "graph", UID: "uid-graph", Controller: new(true)}},
			authored:   &corev1.Volume{Name: "mpi-run-ssh-secret", Secret: &corev1.SecretVolumeSource{SecretName: "mpi-run-ssh-secret", DefaultMode: new(int32(0o644)), Items: []corev1.KeyToPath{{Key: "known_hosts", Path: "known_hosts"}}}},
			secretName: "mpi-run-ssh-secret",
			mode:       0o644,
		},
		{
			name:       "DGD component renders both roles directly",
			directDGD:  true,
			secretName: "mpi-ssh-uid-graph",
			mode:       0o644,
		},
		{
			name:       "DGD child mounts the DGD's own Secret",
			owners:     []metav1.OwnerReference{{APIVersion: "nvidia.com/v1beta1", Kind: "DynamoGraphDeployment", Name: "graph", UID: "uid-graph", Controller: new(true)}},
			secretName: "mpi-ssh-uid-graph",
			mode:       0o644,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Log("Create a two-node TRT-LLM DCD with a recorded operator origin")
			origin := tc.origin
			if origin == "" {
				origin = "1.9.0"
			}
			dcd := &v1beta1.DynamoComponentDeployment{
				Name: "graph-worker", Namespace: "default", OwnerReferences: tc.owners,
				Annotations: map[string]string{commonconsts.KubeAnnotationDynamoOperatorOriginVersion: origin},
				Spec: v1beta1.DynamoComponentDeploymentSpec{
					BackendFramework: string(dynamo.BackendFrameworkTRTLLM),
					DynamoComponentDeploymentSharedSpec: v1beta1.DynamoComponentDeploymentSharedSpec{
						ComponentName: "worker",
						ComponentType: v1beta1.ComponentTypeWorker,
						Multinode:     &v1beta1.MultinodeSpec{NodeCount: 2},
						PodTemplate: &corev1.PodTemplateSpec{
							Annotations: map[string]string{commonconsts.KubeAnnotationDynamoOperatorOriginVersion: origin},
							Spec: corev1.PodSpec{Containers: []corev1.Container{{
								Name:    commonconsts.MainContainerName,
								Image:   "trtllm-test",
								Command: []string{"python3", "-m", "dynamo.trtllm"},
							}}},
						},
					},
				},
			}
			if tc.authored != nil {
				t.Log("Switch to native sidecar role templates that author the SSH volume")
				leader, worker := dcd.Spec.PodTemplate.DeepCopy(), dcd.Spec.PodTemplate.DeepCopy()
				leader.Spec.InitContainers = []corev1.Container{{Name: commonconsts.RuntimeContainerName, Image: "sidecar", RestartPolicy: new(corev1.ContainerRestartPolicyAlways)}}
				leader.Spec.Containers[0].Args = []string{"mpirun"}
				worker.Spec.Containers[0].Args = []string{"sshd"}
				leader.Spec.Volumes = []corev1.Volume{*tc.authored}
				worker.Spec.Volumes = []corev1.Volume{*tc.authored}
				dcd.Spec.PodTemplate = nil
				dcd.Spec.Roles = []v1beta1.ComponentRoleSpec{
					{Name: v1beta1.ComponentRoleLeader, PodTemplate: leader},
					{Name: v1beta1.ComponentRoleWorker, PodTemplate: worker},
				}
			}
			t.Log("Provide the graph's public key for eligible rendered volumes")
			identity := &corev1.Secret{
				Name: "mpi-ssh-uid-graph", Namespace: "default",
				OwnerReferences: []metav1.OwnerReference{{APIVersion: "nvidia.com/v1beta1", Kind: "DynamoGraphDeployment", Name: "graph", UID: "uid-graph", Controller: new(true)}},
				Data:            map[string][]byte{"private.key.pub": []byte("public-key")},
			}
			reconciler := &DynamoComponentDeploymentReconciler{
				Client: fake.NewClientBuilder().WithScheme(scheme.Scheme).WithObjects(dcd, identity).Build(),
				Config: &configv1alpha1.OperatorConfiguration{
					MPI: configv1alpha1.MPIConfiguration{SSHSecretName: "mpi-run-ssh-secret", SSHSecretNamespace: "dynamo-system"},
				},
				RuntimeConfig: &controller_common.RuntimeConfig{},
				DockerSecretRetriever: &mockDockerSecretRetriever{
					GetSecretsFunc: func(namespace, imageName string) ([]string, error) { return nil, nil },
				},
			}

			t.Log("Render both LWS roles")
			leader, worker, err := reconciler.workloadRenderer().renderMultinodePodTemplateSpecs(t.Context(), dcd)
			if tc.directDGD {
				dgd := &v1beta1.DynamoGraphDeployment{Name: "graph", Namespace: "default", UID: "uid-graph", Annotations: dcd.Annotations}
				leader, worker, err = reconciler.workloadRenderer().renderMultinodePodTemplateSpecsForDGDComponent(
					t.Context(), dgd, &dcd.Spec.DynamoComponentDeploymentSharedSpec, "worker", "graph-worker", "default", dynamo.BackendFrameworkTRTLLM, nil,
				)
			}
			require.NoError(t, err)

			t.Log("Both roles mount the expected MPI SSH Secret with the expected mode")
			for _, template := range []*corev1.PodTemplateSpec{leader, worker} {
				var volume *corev1.Volume
				for i := range template.Spec.Volumes {
					if template.Spec.Volumes[i].Name == "mpi-run-ssh-secret" {
						volume = &template.Spec.Volumes[i]
					}
				}
				require.NotNil(t, volume)
				require.Equal(t, tc.secretName, volume.Secret.SecretName)
				require.Equal(t, tc.mode, *volume.Secret.DefaultMode)
				if tc.authored != nil {
					require.Equal(t, tc.authored.Secret, volume.Secret)
				}
			}
		})
	}
}

func TestRenderMultinodePodTemplateSpecs_UsesCompleteRolePodTemplates(t *testing.T) {
	t.Log("Create an LWS component with distinct complete leader and worker templates")
	dcd := &v1beta1.DynamoComponentDeployment{
		Name:      "role-templates",
		Namespace: "default",
		Labels:    map[string]string{"template-source": "dcd"},
		Spec: v1beta1.DynamoComponentDeploymentSpec{
			BackendFramework: string(dynamo.BackendFrameworkSGLang),
			DynamoComponentDeploymentSharedSpec: v1beta1.DynamoComponentDeploymentSharedSpec{
				ComponentName: "decode",
				ComponentType: v1beta1.ComponentTypeDecode,
				Multinode:     &v1beta1.MultinodeSpec{NodeCount: 2},
				Roles: []v1beta1.ComponentRoleSpec{
					{
						Name: v1beta1.ComponentRoleLeader,
						PodTemplate: &corev1.PodTemplateSpec{
							Labels: map[string]string{"template-source": "leader"},
							Annotations: map[string]string{
								commonconsts.KubeAnnotationDynamoOperatorOriginVersion: "1.5.0",
							},
							Spec: corev1.PodSpec{
								ResourceClaims: []corev1.PodResourceClaim{{Name: "devices", ResourceClaimTemplateName: new("leader-devices")}},
								Containers: []corev1.Container{{
									Name:    commonconsts.MainContainerName,
									Image:   "sglang-leader:1.5.0",
									Command: []string{"python3"},
									Args: []string{
										"-m", "dynamo.sglang",
										"--nnodes", "2",
										"--node-rank", "$(DYNAMO_RANK)",
										"--dist-init-addr", "$(DYNAMO_LEADER_ADDRESS):29500",
										"--user-owned-launch", "leader",
									},
									Resources: corev1.ResourceRequirements{Claims: []corev1.ResourceClaim{{Name: "devices"}}},
								}},
							},
						},
					},
					{
						Name: v1beta1.ComponentRoleWorker,
						PodTemplate: &corev1.PodTemplateSpec{
							Labels: map[string]string{"template-source": "worker"},
							Annotations: map[string]string{
								commonconsts.KubeAnnotationDynamoOperatorOriginVersion: "1.5.0",
							},
							Spec: corev1.PodSpec{
								ResourceClaims: []corev1.PodResourceClaim{{Name: "devices", ResourceClaimTemplateName: new("worker-devices")}},
								Containers: []corev1.Container{{
									Name:    commonconsts.MainContainerName,
									Image:   "sglang-worker:1.5.0",
									Command: []string{"python3"},
									Args: []string{
										"-m", "dynamo.sglang",
										"--nnodes", "2",
										"--node-rank", "$(DYNAMO_RANK)",
										"--dist-init-addr", "$(DYNAMO_LEADER_ADDRESS):29500",
										"--user-owned-launch", "worker",
									},
									Resources: corev1.ResourceRequirements{Claims: []corev1.ResourceClaim{{Name: "devices"}}},
								}},
							},
						},
					},
				},
			},
		},
	}
	reconciler := &DynamoComponentDeploymentReconciler{
		Client:        fake.NewClientBuilder().WithScheme(scheme.Scheme).WithObjects(dcd).Build(),
		Config:        &configv1alpha1.OperatorConfiguration{},
		RuntimeConfig: &controller_common.RuntimeConfig{},
		DockerSecretRetriever: &mockDockerSecretRetriever{
			GetSecretsFunc: func(namespace, imageName string) ([]string, error) { return nil, nil },
		},
	}

	leader, worker, err := reconciler.workloadRenderer().renderMultinodePodTemplateSpecs(t.Context(), dcd)
	require.NoError(t, err)

	t.Log("Verify LWS receives each complete role template and preserves user-owned launch arguments")
	assert.Equal(t, "sglang-leader:1.5.0", leader.Spec.Containers[0].Image)
	assert.Equal(t, "leader", leader.Labels["template-source"])
	assert.Equal(t, "leader-devices", *leader.Spec.ResourceClaims[0].ResourceClaimTemplateName)
	assert.Equal(t, []string{
		"-m", "dynamo.sglang",
		"--nnodes", "2",
		"--node-rank", "$(DYNAMO_RANK)",
		"--dist-init-addr", "$(DYNAMO_LEADER_ADDRESS):29500",
		"--user-owned-launch", "leader",
	}, leader.Spec.Containers[0].Args)
	assert.NotContains(t, strings.Join(leader.Spec.Containers[0].Args, " "), "LWS_")
	assert.Equal(t, "sglang-worker:1.5.0", worker.Spec.Containers[0].Image)
	assert.Equal(t, "worker", worker.Labels["template-source"])
	assert.Equal(t, "worker-devices", *worker.Spec.ResourceClaims[0].ResourceClaimTemplateName)
	assert.Equal(t, []string{
		"-m", "dynamo.sglang",
		"--nnodes", "2",
		"--node-rank", "$(DYNAMO_RANK)",
		"--dist-init-addr", "$(DYNAMO_LEADER_ADDRESS):29500",
		"--user-owned-launch", "worker",
	}, worker.Spec.Containers[0].Args)
	assert.NotContains(t, strings.Join(worker.Spec.Containers[0].Args, " "), "LWS_")

}

func TestDCDWorkloadRenderer_FrontendStartupProbeOrigin(t *testing.T) {
	for _, tt := range []struct {
		name           string
		origin         string
		templateOrigin string
		graphChild     bool
		roleTemplate   bool
		wantEnabled    bool
	}{
		{name: "legacy standalone ignores authored origin", templateOrigin: "1.7.0"},
		{name: "new standalone overrides old template origin", origin: "1.7.0", templateOrigin: "1.6.0", wantEnabled: true},
		{name: "role template uses standalone origin", origin: "1.7.0", templateOrigin: "1.6.0", roleTemplate: true, wantEnabled: true},
		{name: "role template cannot enable legacy standalone", templateOrigin: "1.7.0", roleTemplate: true},
		{name: "new graph child uses parent origin", templateOrigin: "1.7.0", graphChild: true, wantEnabled: true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			t.Log("Build a DCD with conflicting metadata and template origins")
			dcd := &v1beta1.DynamoComponentDeployment{
				Name: "frontend", Namespace: "default",
				Spec: v1beta1.DynamoComponentDeploymentSpec{DynamoComponentDeploymentSharedSpec: v1beta1.DynamoComponentDeploymentSharedSpec{
					ComponentName: "frontend", ComponentType: v1beta1.ComponentTypeFrontend,
					PodTemplate: &corev1.PodTemplateSpec{
						Annotations: map[string]string{commonconsts.KubeAnnotationDynamoOperatorOriginVersion: tt.templateOrigin},
						Spec:        corev1.PodSpec{Containers: []corev1.Container{{Name: commonconsts.MainContainerName, Image: "frontend:1.6.0"}}},
					},
				}},
			}
			if tt.origin != "" {
				dcd.Annotations = map[string]string{commonconsts.KubeAnnotationDynamoOperatorOriginVersion: tt.origin}
			}
			if tt.graphChild {
				dcd.OwnerReferences = []metav1.OwnerReference{{APIVersion: v1beta1.GroupVersion.String(), Kind: "DynamoGraphDeployment", Name: "graph", UID: "graph", Controller: new(true)}}
			}
			role := dynamo.RoleMain
			if tt.roleTemplate {
				dcd.Spec.Roles = []v1beta1.ComponentRoleSpec{{Name: v1beta1.ComponentRoleLeader, PodTemplate: dcd.Spec.PodTemplate}}
				dcd.Spec.PodTemplate = nil
				role = dynamo.RoleLeader
			}
			original := dcd.DeepCopy()
			t.Log("Render through the controller workload path without mutating the DCD")
			renderer := newDCDWorkloadRenderer(fake.NewClientBuilder().WithScheme(scheme.Scheme).Build(),
				&configv1alpha1.OperatorConfiguration{}, &controller_common.RuntimeConfig{}, &mockDockerSecretRetriever{GetSecretsFunc: func(string, string) ([]string, error) { return nil, nil }})
			pod, err := renderer.generatePodTemplateSpec(t.Context(), dcd, role, noContainerGPUs())
			require.NoError(t, err)
			require.Equal(t, tt.wantEnabled, pod.Spec.Containers[0].StartupProbe != nil)
			require.Equal(t, original, dcd)
		})
	}
}

func TestDCDZeroTargetDrainsBothLWSSetsDespitePatchConflict(t *testing.T) {
	require.NoError(t, snapshotv1alpha1.AddToScheme(scheme.Scheme))
	require.NoError(t, leaderworkersetv1.AddToScheme(scheme.Scheme))
	for _, conflictOnLegacy := range []bool{false, true} {
		t.Run(map[bool]string{false: "bounded conflict", true: "legacy conflict"}[conflictOnLegacy], func(t *testing.T) {
			t.Log("Create a zero-target DCD with two owned sets and a serving legacy set")
			ctx := context.Background()
			dcd := multinodeLWSTestDCD(t, strings.Repeat("a", 49))
			dcd.Spec.Replicas = new(int32(0))
			dcd.Spec.Experimental = nativeCheckpointExperimental("missing-snapshot")
			legacy := &leaderworkersetv1.LeaderWorkerSet{
				Name: legacyLeaderWorkerSetName(dcd.Name), Namespace: dcd.Namespace,
				Spec:   leaderworkersetv1.LeaderWorkerSetSpec{Replicas: new(int32(1))},
				Status: leaderworkersetv1.LeaderWorkerSetStatus{ReadyReplicas: 1},
			}
			bounded := &leaderworkersetv1.LeaderWorkerSet{
				Name: leaderworkerset.Name(dcd.Name), Namespace: dcd.Namespace,
				Spec: leaderworkersetv1.LeaderWorkerSetSpec{Replicas: new(int32(1))},
			}
			for _, set := range []*leaderworkersetv1.LeaderWorkerSet{legacy, bounded} {
				set.OwnerReferences = []metav1.OwnerReference{*metav1.NewControllerRef(dcd, v1beta1.GroupVersion.WithKind("DynamoComponentDeployment"))}
			}
			failing, independent := bounded, legacy
			if conflictOnLegacy {
				failing, independent = legacy, bounded
			}
			apiClient := fake.NewClientBuilder().WithScheme(scheme.Scheme).WithObjects(dcd, legacy, bounded).Build()
			reconciler := multinodeLWSTestReconciler()
			reconciler.APIReader = apiClient
			reconciler.Client = interceptor.NewClient(apiClient, interceptor.Funcs{
				Patch: func(ctx context.Context, c client.WithWatch, obj client.Object, patch client.Patch, opts ...client.PatchOption) error {
					if obj.GetName() == failing.Name {
						return k8serrors.NewConflict(schema.GroupResource{Resource: "leaderworkersets"}, obj.GetName(), errors.New("injected patch conflict"))
					}
					return c.Patch(ctx, obj, patch, opts...)
				},
			})
			reconciler.RuntimeConfig.Gate = features.Gates{Checkpoint: true, LWS: true}

			t.Log("Keep the conflict retryable and drain the independent set in the same pass")
			_, err := reconciler.reconcileLeaderWorkerSetResources(ctx, dcd)
			require.True(t, k8serrors.IsConflict(err))
			require.NoError(t, apiClient.Get(ctx, client.ObjectKeyFromObject(independent), independent))
			require.Equal(t, int32(0), *independent.Spec.Replicas)
			require.NoError(t, apiClient.Get(ctx, client.ObjectKeyFromObject(failing), failing))
			require.Equal(t, int32(1), *failing.Spec.Replicas)

			t.Log("Retry without the conflict and drain the remaining set")
			reconciler.Client = apiClient
			_, err = reconciler.reconcileLeaderWorkerSetResources(ctx, dcd)
			require.NoError(t, err)
			require.NoError(t, apiClient.Get(ctx, client.ObjectKeyFromObject(failing), failing))
			require.Equal(t, int32(0), *failing.Spec.Replicas)
		})
	}
}

func TestDCDScaleDownChecksLiveIntent(t *testing.T) {
	require.NoError(t, snapshotv1alpha1.AddToScheme(scheme.Scheme))
	require.NoError(t, leaderworkersetv1.AddToScheme(scheme.Scheme))
	for _, multinode := range []bool{false, true} {
		for _, change := range []string{"generation", "target", "UID", "deleting", "implicit target", "read timeout"} {
			t.Run(fmt.Sprintf("multinode=%t/%s", multinode, change), func(t *testing.T) {
				t.Log("Create a cached zero target and an owned workload with two replicas")
				dcd := multinodeLWSTestDCD(t, "worker")
				dcd.Generation = 2
				dcd.Spec.Replicas = new(int32(0))
				dcd.Spec.Experimental = nativeCheckpointExperimental("missing-snapshot")
				dcd.Spec.PodTemplate.Annotations = map[string]string{commonconsts.SnapshotCandidateCompatibilityHashAnnotation: "compatibility-v1"}
				dcd.Status.ObservedGeneration = 1
				ready := metav1.Condition{
					Type:   v1beta1.DynamoComponentDeploymentConditionTypeDynamoComponentReady,
					Status: metav1.ConditionTrue, Reason: "ComponentReady", Message: "DynamoComponent is ready",
				}
				meta.SetStatusCondition(&dcd.Status.Conditions, ready)
				controller_common.AddFinalizer(dcd)
				if !multinode {
					dcd.Spec.Multinode = nil
				}
				var workload client.Object = &appsv1.Deployment{
					Name: dcd.Name, Namespace: dcd.Namespace,
					Spec:   appsv1.DeploymentSpec{Replicas: new(int32(2))},
					Status: appsv1.DeploymentStatus{Replicas: 2, ReadyReplicas: 2},
				}
				if multinode {
					workload = &leaderworkersetv1.LeaderWorkerSet{
						Name: leaderworkerset.Name(dcd.Name), Namespace: dcd.Namespace,
						Spec:   leaderworkersetv1.LeaderWorkerSetSpec{Replicas: new(int32(2))},
						Status: leaderworkersetv1.LeaderWorkerSetStatus{Replicas: 2, ReadyReplicas: 2},
					}
				}
				workload.SetOwnerReferences([]metav1.OwnerReference{*metav1.NewControllerRef(dcd, v1beta1.GroupVersion.WithKind("DynamoComponentDeployment"))})
				kubeClient := fake.NewClientBuilder().WithScheme(scheme.Scheme).WithObjects(dcd, workload).WithStatusSubresource(dcd).Build()
				reconciler := multinodeLWSTestReconciler()
				reconciler.Client = kubeClient
				reconciler.RuntimeConfig.Gate = features.Gates{Checkpoint: true, LWS: true}

				t.Log("Supply a different live DCD immediately before the replica patch")
				liveReads := 0
				liveReadErr := k8serrors.NewTimeoutError("injected live DCD read timeout", 1)
				reconciler.APIReader = interceptor.NewClient(kubeClient, interceptor.Funcs{
					Get: func(ctx context.Context, c client.WithWatch, key client.ObjectKey, obj client.Object, opts ...client.GetOption) error {
						liveReads++
						if change == "read timeout" {
							return liveReadErr
						}
						if err := c.Get(ctx, key, obj, opts...); err != nil {
							return err
						}
						live := obj.(*v1beta1.DynamoComponentDeployment)
						switch change {
						case "generation":
							live.Generation++
						case "target":
							live.Spec.Replicas = new(int32(1))
						case "UID":
							live.UID = "replacement-dcd"
						case "deleting":
							live.DeletionTimestamp = new(metav1.Now())
						case "implicit target":
							live.Spec.Replicas = nil
						}
						return nil
					},
				})

				t.Log("Keep the render error, reject stale intent, and leave replicas unchanged")
				_, err := reconciler.Reconcile(t.Context(), ctrl.Request{NamespacedName: client.ObjectKeyFromObject(dcd)})
				require.ErrorContains(t, err, "missing-snapshot")
				require.Equal(t, 1, liveReads)
				if change == "read timeout" {
					require.ErrorIs(t, err, liveReadErr, "the joined error retains the exact failed live read")
				}
				require.NoError(t, kubeClient.Get(t.Context(), client.ObjectKeyFromObject(workload), workload))
				switch live := workload.(type) {
				case *appsv1.Deployment:
					require.Equal(t, int32(2), *live.Spec.Replicas)
				case *leaderworkersetv1.LeaderWorkerSet:
					require.Equal(t, int32(2), *live.Spec.Replicas)
				}
				require.NoError(t, kubeClient.Get(t.Context(), client.ObjectKeyFromObject(dcd), dcd))
				require.Equal(t, int64(1), dcd.Status.ObservedGeneration)

				t.Log("Publish observed counts without clearing readiness after the rejected live check")
				require.NotNil(t, dcd.Status.Component)
				require.Equal(t, int32(2), dcd.Status.Component.Replicas)
				require.Equal(t, int32(2), *dcd.Status.Component.ReadyReplicas)
				condition := meta.FindStatusCondition(dcd.Status.Conditions, ready.Type)
				require.NotNil(t, condition)
				require.Equal(t, ready.Status, condition.Status)
				require.Equal(t, ready.Reason, condition.Reason)
				require.Equal(t, ready.Message, condition.Message)
			})
		}
	}
}

func TestDCDPositiveTargetLeavesBothOwnedLWSSetsUnchanged(t *testing.T) {
	require.NoError(t, snapshotv1alpha1.AddToScheme(scheme.Scheme))
	require.NoError(t, leaderworkersetv1.AddToScheme(scheme.Scheme))
	t.Log("Create two owned LWS names whose combined replicas exceed a positive target")
	dcd := multinodeLWSTestDCD(t, strings.Repeat("a", 49))
	dcd.Spec.Replicas = new(int32(1))
	dcd.Spec.Experimental = nativeCheckpointExperimental("missing-snapshot")
	dcd.Spec.PodTemplate.Annotations = map[string]string{commonconsts.SnapshotCandidateCompatibilityHashAnnotation: "compatibility-v1"}
	legacy := &leaderworkersetv1.LeaderWorkerSet{
		Name: legacyLeaderWorkerSetName(dcd.Name), Namespace: dcd.Namespace,
		Spec:   leaderworkersetv1.LeaderWorkerSetSpec{Replicas: new(int32(2))},
		Status: leaderworkersetv1.LeaderWorkerSetStatus{Replicas: 2, ReadyReplicas: 1},
	}
	bounded := &leaderworkersetv1.LeaderWorkerSet{
		Name: leaderworkerset.Name(dcd.Name), Namespace: dcd.Namespace,
		Spec:   leaderworkersetv1.LeaderWorkerSetSpec{Replicas: new(int32(1))},
		Status: leaderworkersetv1.LeaderWorkerSetStatus{Replicas: 1},
	}
	for _, set := range []*leaderworkersetv1.LeaderWorkerSet{legacy, bounded} {
		set.OwnerReferences = []metav1.OwnerReference{*metav1.NewControllerRef(dcd, v1beta1.GroupVersion.WithKind("DynamoComponentDeployment"))}
	}
	reconciler := multinodeLWSTestReconciler(dcd, legacy, bounded)
	reconciler.RuntimeConfig.Gate = features.Gates{Checkpoint: true, LWS: true}

	t.Log("Return the render error without choosing a replica budget for either set")
	result, err := reconciler.reconcileLeaderWorkerSetResources(t.Context(), dcd)
	require.ErrorContains(t, err, "missing-snapshot")
	require.False(t, result.modified)
	require.Equal(t, int32(3), result.serviceReplicaStatus.Replicas)
	require.NoError(t, reconciler.Get(t.Context(), client.ObjectKeyFromObject(legacy), legacy))
	require.NoError(t, reconciler.Get(t.Context(), client.ObjectKeyFromObject(bounded), bounded))
	require.Equal(t, int32(2), *legacy.Spec.Replicas)
	require.Equal(t, int32(1), *bounded.Spec.Replicas)
}

func TestDCDFailedDependencyReadPreservesReadiness(t *testing.T) {
	require.NoError(t, snapshotv1alpha1.AddToScheme(scheme.Scheme))
	t.Log("Create a ready DCD whose snapshot read will time out")
	dcd := multinodeLWSTestDCD(t, "worker")
	dcd.Spec.Multinode = nil
	dcd.Generation = 2
	dcd.Status.ObservedGeneration = 1
	dcd.Spec.Experimental = nativeCheckpointExperimental("snapshot")
	dcd.Spec.PodTemplate.Annotations = map[string]string{commonconsts.SnapshotCandidateCompatibilityHashAnnotation: "compatibility-v1"}
	controller_common.AddFinalizer(dcd)
	ready := metav1.Condition{
		Type:   v1beta1.DynamoComponentDeploymentConditionTypeDynamoComponentReady,
		Status: metav1.ConditionTrue, Reason: "ComponentReady", Message: "DynamoComponent is ready",
	}
	meta.SetStatusCondition(&dcd.Status.Conditions, ready)
	kubeClient := fake.NewClientBuilder().WithScheme(scheme.Scheme).WithObjects(dcd).WithStatusSubresource(dcd).
		WithInterceptorFuncs(interceptor.Funcs{
			Get: func(ctx context.Context, c client.WithWatch, key client.ObjectKey, obj client.Object, opts ...client.GetOption) error {
				if _, ok := obj.(*snapshotv1alpha1.PodSnapshot); ok {
					return k8serrors.NewTimeoutError("injected dependency timeout", 1)
				}
				return c.Get(ctx, key, obj, opts...)
			},
		}).Build()
	reconciler := multinodeLWSTestReconciler()
	reconciler.Client = kubeClient
	reconciler.RuntimeConfig.Gate = features.Gates{Checkpoint: true}

	t.Log("Report failure without inventing a new readiness observation or advancing the generation")
	_, err := reconciler.Reconcile(t.Context(), ctrl.Request{NamespacedName: client.ObjectKeyFromObject(dcd)})
	require.True(t, k8serrors.IsTimeout(err))
	require.NoError(t, kubeClient.Get(t.Context(), client.ObjectKeyFromObject(dcd), dcd))
	condition := meta.FindStatusCondition(dcd.Status.Conditions, ready.Type)
	require.NotNil(t, condition)
	require.Equal(t, metav1.ConditionTrue, condition.Status)
	require.Equal(t, ready.Reason, condition.Reason)
	require.Equal(t, int64(1), dcd.Status.ObservedGeneration)
}
