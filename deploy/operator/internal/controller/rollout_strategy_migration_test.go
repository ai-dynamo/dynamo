/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package controller

import (
	"context"
	"testing"

	"github.com/stretchr/testify/require"
	appsv1 "k8s.io/api/apps/v1"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/equality"
	k8serrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/util/intstr"
	"k8s.io/client-go/tools/events"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"
	"sigs.k8s.io/controller-runtime/pkg/client/interceptor"

	configv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/config/v1alpha1"
	nvidiacomv1beta1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	controller_common "github.com/ai-dynamo/dynamo/deploy/operator/internal/controller_common"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo"
)

// legacyRolloutStrategyFixture is a Deployment-backed DGD that a 1.8.0
// operator created and left in steady state: 4 ready workers, maxUnavailable 1.
type legacyRolloutStrategyFixture struct {
	dgd        *nvidiacomv1beta1.DynamoGraphDeployment
	legacyHash string
	client     client.Client
	rollout    *dgdWorkerRolloutReconciler
	workloads  *componentWorkloadsReconciler
	program    *componentProgram
	dcd        *DynamoComponentDeploymentReconciler
	activeDCD  *nvidiacomv1beta1.DynamoComponentDeployment
	activeDepl *appsv1.Deployment
}

func newLegacyRolloutStrategyFixture(t *testing.T) *legacyRolloutStrategyFixture {
	t.Helper()
	dgd := &nvidiacomv1beta1.DynamoGraphDeployment{
		Name: "graph", Namespace: "default", UID: "graph-uid",
		Annotations: map[string]string{consts.KubeAnnotationDynamoOperatorOriginVersion: "1.8.0"},
		Spec: nvidiacomv1beta1.DynamoGraphDeploymentSpec{
			BackendFramework: "vllm",
			Components: []nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{{
				ComponentName: "worker",
				ComponentType: nvidiacomv1beta1.ComponentTypeWorker,
				Replicas:      new(int32(4)),
				PodTemplate: &corev1.PodTemplateSpec{
					Annotations: map[string]string{
						KubeAnnotationDeploymentStrategy:                    "RollingUpdate",
						KubeAnnotationDeploymentRollingUpdateMaxSurge:       "0",
						KubeAnnotationDeploymentRollingUpdateMaxUnavailable: "1",
					},
					Spec: corev1.PodSpec{Containers: []corev1.Container{{Name: consts.MainContainerName, Image: "worker:1.8.0"}}},
				},
			}},
		},
	}
	legacyHash, err := dynamo.ComputeDGDWorkersSpecHash(dgd)
	require.NoError(t, err)
	dgd.Annotations[consts.AnnotationCurrentWorkerHashV2] = legacyHash

	scheme := newDynamoGraphDeploymentControllerTestScheme(t)
	kubeClient := fake.NewClientBuilder().WithScheme(scheme).
		WithStatusSubresource(dgd, &nvidiacomv1beta1.DynamoComponentDeployment{}).WithObjects(dgd).Build()
	recorder := events.NewFakeRecorder(100)
	rollout := newDGDWorkerRolloutReconciler(kubeClient, recorder)
	f := &legacyRolloutStrategyFixture{
		dgd:        dgd,
		legacyHash: legacyHash,
		client:     kubeClient,
		rollout:    rollout,
		workloads:  newComponentWorkloadsReconciler(kubeClient, recorder, rollout),
		program:    &componentProgram{rollout: rollout},
		dcd: &DynamoComponentDeploymentReconciler{
			Client: kubeClient, Recorder: recorder,
			Config: &configv1alpha1.OperatorConfiguration{}, RuntimeConfig: &controller_common.RuntimeConfig{},
			DockerSecretRetriever: &mockDockerSecretRetriever{GetSecretsFunc: func(_, _ string) ([]string, error) { return nil, nil }},
		},
	}

	_, err = f.workloads.Reconcile(t.Context(), dgd, nil, nil)
	require.NoError(t, err)
	dcds := f.listWorkerDCDs(t)
	require.Len(t, dcds, 1)
	f.activeDCD = dcds[0].DeepCopy()
	require.Equal(t, dynamo.GetDCDResourceName(dgd, "worker", legacyHash), f.activeDCD.Name)
	_, f.activeDepl, err = f.dcd.createOrUpdateOrDeleteDeployments(t.Context(), generateResourceOption{dynamoComponentDeployment: f.activeDCD})
	require.NoError(t, err)
	f.activeDCD.Status.Component = &nvidiacomv1beta1.ComponentReplicaStatus{Replicas: 4, AvailableReplicas: new(int32(4))}
	require.NoError(t, kubeClient.Status().Update(t.Context(), f.activeDCD))
	return f
}

func (f *legacyRolloutStrategyFixture) listWorkerDCDs(t *testing.T) []nvidiacomv1beta1.DynamoComponentDeployment {
	t.Helper()
	list := &nvidiacomv1beta1.DynamoComponentDeploymentList{}
	require.NoError(t, f.client.List(t.Context(), list))
	return list.Items
}

func TestRolloutStrategyMigration_UpgradeKeepsWorkers(t *testing.T) {
	t.Log("Start from a 1.8.0-origin DGD in steady state")
	f := newLegacyRolloutStrategyFixture(t)
	status := f.dgd.DeepCopy().Status

	t.Log("Run the first worker rollout reconcile of the new operator")
	require.NoError(t, f.program.reconcileWorkerRollout(t.Context(), f.dgd, &status))
	newFormHash := f.dgd.Annotations[consts.AnnotationCurrentWorkerHashV2]
	t.Logf("legacy hash %s; after migration v1=%s v2=%s marker=%s", f.legacyHash,
		f.dgd.Annotations[consts.AnnotationCurrentWorkerHash], newFormHash,
		f.dgd.Annotations[consts.AnnotationWorkerHashExcludesRolloutStrategy])
	require.Equal(t, consts.KubeLabelValueTrue, f.dgd.Annotations[consts.AnnotationWorkerHashExcludesRolloutStrategy])
	require.Equal(t, f.legacyHash, f.dgd.Annotations[consts.AnnotationCurrentWorkerHash], "v1 keeps the active DCD suffix")
	require.NotEqual(t, f.legacyHash, newFormHash)
	require.Nil(t, status.RollingUpdate, "the migration must not start a rolling update")

	t.Log("Check that the DCD name, the DCD spec and the Deployment do not change")
	trigger, err := f.rollout.shouldTriggerRollingUpdate(f.dgd)
	require.NoError(t, err)
	require.False(t, trigger)
	_, err = f.workloads.Reconcile(t.Context(), f.dgd, nil, nil)
	require.NoError(t, err)
	dcds := f.listWorkerDCDs(t)
	require.Len(t, dcds, 1)
	require.Equal(t, f.activeDCD.Name, dcds[0].Name)
	require.True(t, equality.Semantic.DeepEqual(f.activeDCD.Spec, dcds[0].Spec), "the DCD spec must not change")
	modified, depl, err := f.dcd.createOrUpdateOrDeleteDeployments(t.Context(), generateResourceOption{dynamoComponentDeployment: dcds[0].DeepCopy()})
	require.NoError(t, err)
	require.False(t, modified, "the Deployment must not change")
	require.True(t, equality.Semantic.DeepEqual(f.activeDepl.Spec.Template, depl.Spec.Template))
}

func TestRolloutStrategyMigration_SecondReconcileIsNoOp(t *testing.T) {
	f := newLegacyRolloutStrategyFixture(t)
	status := f.dgd.DeepCopy().Status
	require.NoError(t, f.program.reconcileWorkerRollout(t.Context(), f.dgd, &status))
	_, err := f.workloads.Reconcile(t.Context(), f.dgd, nil, nil)
	require.NoError(t, err)

	t.Log("Record the stored DGD, DCD and Deployment after the migration")
	storedDGD := &nvidiacomv1beta1.DynamoGraphDeployment{}
	require.NoError(t, f.client.Get(t.Context(), client.ObjectKeyFromObject(f.dgd), storedDGD))
	storedDCD := f.listWorkerDCDs(t)[0]

	t.Log("Run the worker rollout, workload and Deployment reconciles again")
	require.NoError(t, f.program.reconcileWorkerRollout(t.Context(), f.dgd, &status))
	_, err = f.workloads.Reconcile(t.Context(), f.dgd, nil, nil)
	require.NoError(t, err)
	modified, _, err := f.dcd.createOrUpdateOrDeleteDeployments(t.Context(), generateResourceOption{dynamoComponentDeployment: storedDCD.DeepCopy()})
	require.NoError(t, err)

	t.Log("Check that no object changed")
	againDGD := &nvidiacomv1beta1.DynamoGraphDeployment{}
	require.NoError(t, f.client.Get(t.Context(), client.ObjectKeyFromObject(f.dgd), againDGD))
	require.Equal(t, storedDGD.ResourceVersion, againDGD.ResourceVersion, "the DGD must not be written again")
	require.Equal(t, storedDGD.Annotations, againDGD.Annotations)
	dcds := f.listWorkerDCDs(t)
	require.Len(t, dcds, 1)
	require.Equal(t, storedDCD.ResourceVersion, dcds[0].ResourceVersion, "the DCD must not be written again")
	require.False(t, modified, "the Deployment must not be written again")
	require.Nil(t, status.RollingUpdate)
}

func TestRolloutStrategyMigration_NextImageUpdateUsesRevisedMaxUnavailable(t *testing.T) {
	f := newLegacyRolloutStrategyFixture(t)
	status := f.dgd.DeepCopy().Status
	require.NoError(t, f.program.reconcileWorkerRollout(t.Context(), f.dgd, &status))

	t.Log("Change only max-unavailable from 1 to 2")
	f.dgd.Spec.Components[0].PodTemplate.Annotations[KubeAnnotationDeploymentRollingUpdateMaxUnavailable] = "2"
	require.NoError(t, f.client.Update(t.Context(), f.dgd))
	trigger, err := f.rollout.shouldTriggerRollingUpdate(f.dgd)
	require.NoError(t, err)
	require.False(t, trigger, "a strategy-only edit must not start a worker rollout")
	_, err = f.workloads.Reconcile(t.Context(), f.dgd, nil, nil)
	require.NoError(t, err)
	dcds := f.listWorkerDCDs(t)
	require.Len(t, dcds, 1)
	require.Equal(t, f.activeDCD.Name, dcds[0].Name)
	require.Equal(t, "2", dynamo.GetDCDKubeAnnotations(&dcds[0])[KubeAnnotationDeploymentRollingUpdateMaxUnavailable])

	t.Log("Check that only Deployment.Spec.Strategy changes")
	modified, depl, err := f.dcd.createOrUpdateOrDeleteDeployments(t.Context(), generateResourceOption{dynamoComponentDeployment: dcds[0].DeepCopy()})
	require.NoError(t, err)
	require.True(t, modified)
	require.Equal(t, intstr.FromInt(2), *depl.Spec.Strategy.RollingUpdate.MaxUnavailable)
	require.True(t, equality.Semantic.DeepEqual(f.activeDepl.Spec.Template, depl.Spec.Template), "the pod template must not change")
	modified, _, err = f.dcd.createOrUpdateOrDeleteDeployments(t.Context(), generateResourceOption{dynamoComponentDeployment: dcds[0].DeepCopy()})
	require.NoError(t, err)
	require.False(t, modified, "the next Deployment reconcile is a no-op")

	t.Log("Update the worker image")
	f.dgd.Spec.Components[0].PodTemplate.Spec.Containers[0].Image = "worker:1.9.0"
	require.NoError(t, f.client.Update(t.Context(), f.dgd))
	trigger, err = f.rollout.shouldTriggerRollingUpdate(f.dgd)
	require.NoError(t, err)
	require.True(t, trigger)
	rolloutCtx, err := f.rollout.buildRollingUpdateContext(t.Context(), f.dgd)
	require.NoError(t, err)
	t.Logf("image update: new worker hash %s, old target %d", rolloutCtx.NewWorkerHash, rolloutCtx.OldWorkerReplicaTargetsByComponent["worker"])
	require.NotEqual(t, f.legacyHash, rolloutCtx.NewWorkerHash)
	require.Equal(t, int32(2), rolloutCtx.OldWorkerReplicaTargetsByComponent["worker"],
		"the image rollout must use the revised maxUnavailable=2 (4 -> 2, not 4 -> 3)")

	t.Log("Check that the new generation gets a new Deployment with the current values")
	newDCDs, err := dynamo.GenerateDynamoComponentsDeployments(f.dgd, nil, nil, rolloutCtx)
	require.NoError(t, err)
	require.NotEqual(t, f.activeDCD.Name, newDCDs["worker"].Name)
	newDepl, _, err := f.dcd.generateDeployment(t.Context(), generateResourceOption{dynamoComponentDeployment: newDCDs["worker"]})
	require.NoError(t, err)
	require.Equal(t, intstr.FromInt(2), *newDepl.Spec.Strategy.RollingUpdate.MaxUnavailable)
	require.Equal(t, "2", newDepl.Spec.Template.Annotations[KubeAnnotationDeploymentRollingUpdateMaxUnavailable])
}

func TestRolloutStrategyMigration_WaitsForPendingWorkerChange(t *testing.T) {
	f := newLegacyRolloutStrategyFixture(t)

	t.Log("Change the image before the first reconcile of the new operator")
	f.dgd.Spec.Components[0].PodTemplate.Spec.Containers[0].Image = "worker:1.9.0"
	require.NoError(t, f.client.Update(t.Context(), f.dgd))
	require.NoError(t, f.rollout.migrateRolloutStrategyWorkerHashIfNeeded(t.Context(), f.dgd))

	t.Log("Check that the pending change rolls with the legacy hash")
	require.Empty(t, f.dgd.Annotations[consts.AnnotationWorkerHashExcludesRolloutStrategy])
	require.Equal(t, f.legacyHash, f.dgd.Annotations[consts.AnnotationCurrentWorkerHashV2])
	trigger, err := f.rollout.shouldTriggerRollingUpdate(f.dgd)
	require.NoError(t, err)
	require.True(t, trigger)
}

// A strategy-only edit that lands before the first reconcile of the new
// operator changes the legacy hash too. The migration cannot tell it from a
// worker change, so the workers roll once with the legacy hash. This test
// records that known limit.
func TestRolloutStrategyMigration_StrategyEditBeforeFirstReconcileTriggersRollout(t *testing.T) {
	f := newLegacyRolloutStrategyFixture(t)

	t.Log("Change only max-unavailable before the first reconcile of the new operator")
	f.dgd.Spec.Components[0].PodTemplate.Annotations[KubeAnnotationDeploymentRollingUpdateMaxUnavailable] = "2"
	require.NoError(t, f.client.Update(t.Context(), f.dgd))
	require.NoError(t, f.rollout.migrateRolloutStrategyWorkerHashIfNeeded(t.Context(), f.dgd))

	t.Log("Check that the migration waits and the edit triggers a worker rollout")
	require.Empty(t, f.dgd.Annotations[consts.AnnotationWorkerHashExcludesRolloutStrategy])
	require.Equal(t, f.legacyHash, f.dgd.Annotations[consts.AnnotationCurrentWorkerHashV2])
	trigger, err := f.rollout.shouldTriggerRollingUpdate(f.dgd)
	require.NoError(t, err)
	require.True(t, trigger)
}

func TestRolloutStrategyMigration_WaitsForOldWorkerGeneration(t *testing.T) {
	f := newLegacyRolloutStrategyFixture(t)

	t.Log("Add a worker DCD of an old generation that is not cleaned up yet")
	old := f.activeDCD.DeepCopy()
	old.ResourceVersion = ""
	old.Name = dynamo.GetDCDResourceName(f.dgd, "worker", "0ld0ld00")
	old.Labels[consts.KubeLabelDynamoWorkerHash] = "0ld0ld00"
	require.NoError(t, f.client.Create(t.Context(), old))
	require.NoError(t, f.rollout.migrateRolloutStrategyWorkerHashIfNeeded(t.Context(), f.dgd))

	t.Log("Check that the migration waits")
	require.Empty(t, f.dgd.Annotations[consts.AnnotationWorkerHashExcludesRolloutStrategy])
	require.Equal(t, f.legacyHash, f.dgd.Annotations[consts.AnnotationCurrentWorkerHashV2])
}

func TestRolloutStrategyMigration_OperatorWithoutMarkerKeepsActiveDCDName(t *testing.T) {
	f := newLegacyRolloutStrategyFixture(t)
	require.NoError(t, f.rollout.migrateRolloutStrategyWorkerHashIfNeeded(t.Context(), f.dgd))

	t.Log("Compute what an operator that ignores the marker selects")
	ignored := f.dgd.DeepCopy()
	delete(ignored.Annotations, consts.AnnotationWorkerHashExcludesRolloutStrategy)
	rolloutCtx, err := f.rollout.buildRollingUpdateContext(t.Context(), ignored)
	require.NoError(t, err)
	require.Equal(t, f.legacyHash, rolloutCtx.NewWorkerHash, "the selected generation is the active DCD")
	require.False(t, rolloutCtx.InProgress())
	_, err = f.workloads.Reconcile(t.Context(), ignored, nil, nil)
	require.NoError(t, err)
	dcds := f.listWorkerDCDs(t)
	require.Len(t, dcds, 1)
	require.Equal(t, f.activeDCD.Name, dcds[0].Name)
}

// failFirstDeploymentGet returns a client whose first Get of a Deployment returns
// failure; every later call goes to the fake client.
func failFirstDeploymentGet(t *testing.T, base client.Client, failure error) client.Client {
	t.Helper()
	withWatch, ok := base.(client.WithWatch)
	require.True(t, ok)
	failed := false
	return interceptor.NewClient(withWatch, interceptor.Funcs{
		Get: func(ctx context.Context, c client.WithWatch, key client.ObjectKey, obj client.Object, opts ...client.GetOption) error {
			if _, isDeployment := obj.(*appsv1.Deployment); isDeployment && !failed {
				failed = true
				return failure
			}
			return c.Get(ctx, key, obj, opts...)
		},
	})
}

// strategyEditDCD changes only max-unavailable from 1 to 2 on the migrated fixture
// and returns the reconciled worker DCD.
func strategyEditDCD(t *testing.T, f *legacyRolloutStrategyFixture) *nvidiacomv1beta1.DynamoComponentDeployment {
	t.Helper()
	status := f.dgd.DeepCopy().Status
	require.NoError(t, f.program.reconcileWorkerRollout(t.Context(), f.dgd, &status))
	f.dgd.Spec.Components[0].PodTemplate.Annotations[KubeAnnotationDeploymentRollingUpdateMaxUnavailable] = "2"
	require.NoError(t, f.client.Update(t.Context(), f.dgd))
	_, err := f.workloads.Reconcile(t.Context(), f.dgd, nil, nil)
	require.NoError(t, err)
	dcds := f.listWorkerDCDs(t)
	require.Len(t, dcds, 1)
	return dcds[0].DeepCopy()
}

func TestRolloutStrategyMigration_StrategyEditKeepsTemplateWhenFirstReadIsNotFound(t *testing.T) {
	for _, tc := range []struct {
		name      string
		firstRead error
	}{
		{name: "control: the reads succeed"},
		{name: "first Deployment read returns NotFound", firstRead: k8serrors.NewNotFound(appsv1.Resource("deployments"), "any")},
	} {
		t.Run(tc.name, func(t *testing.T) {
			f := newLegacyRolloutStrategyFixture(t)
			dcd := strategyEditDCD(t, f)
			if tc.firstRead != nil {
				f.dcd.Client = failFirstDeploymentGet(t, f.client, tc.firstRead)
			}
			_, _, err := f.dcd.createOrUpdateOrDeleteDeployments(t.Context(), generateResourceOption{dynamoComponentDeployment: dcd.DeepCopy()})
			f.dcd.Client = f.client
			t.Logf("sync with the first read %v: err=%v", tc.firstRead, err)
			if tc.firstRead == nil {
				require.NoError(t, err)
			} else {
				require.True(t, k8serrors.IsAlreadyExists(err),
					"a stale NotFound read must end in AlreadyExists, so the reconcile retries: %v", err)
			}

			t.Log("Check the stored Deployment: the pod template keeps max-unavailable 1")
			stored := &appsv1.Deployment{}
			require.NoError(t, f.client.Get(t.Context(), client.ObjectKeyFromObject(f.activeDepl), stored))
			require.Equal(t, "1", stored.Spec.Template.Annotations[KubeAnnotationDeploymentRollingUpdateMaxUnavailable],
				"a strategy-only edit must not change the pod template")

			t.Log("Reconcile again with good reads: the template stays, the strategy gets 2")
			_, depl, err := f.dcd.createOrUpdateOrDeleteDeployments(t.Context(), generateResourceOption{dynamoComponentDeployment: dcd.DeepCopy()})
			require.NoError(t, err)
			require.True(t, equality.Semantic.DeepEqual(f.activeDepl.Spec.Template, depl.Spec.Template), "the pod template must not change")
			require.Equal(t, intstr.FromInt(2), *depl.Spec.Strategy.RollingUpdate.MaxUnavailable)
		})
	}
}

func TestRolloutStrategyMigration_ReadErrorDuringScaleDownStaysRetryable(t *testing.T) {
	for _, tc := range []struct {
		name      string
		firstRead error
	}{
		{name: "control: the reads succeed"},
		{name: "first Deployment read returns ServiceUnavailable", firstRead: k8serrors.NewServiceUnavailable("apiserver unavailable")},
	} {
		t.Run(tc.name, func(t *testing.T) {
			f := newLegacyRolloutStrategyFixture(t)
			f.dcd.APIReader = f.client
			dcd := &nvidiacomv1beta1.DynamoComponentDeployment{}
			require.NoError(t, f.client.Get(t.Context(), client.ObjectKeyFromObject(f.activeDCD), dcd))
			t.Log("Request a scale-down from 4 to 0")
			dcd.Spec.Replicas = new(int32(0))
			require.NoError(t, f.client.Update(t.Context(), dcd))
			if tc.firstRead != nil {
				f.dcd.Client = failFirstDeploymentGet(t, f.client, tc.firstRead)
			}
			_, err := f.dcd.reconcileDeploymentResources(t.Context(), dcd)
			f.dcd.Client = f.client
			t.Logf("reconcile with the first read %v: err=%v", tc.firstRead, err)

			stored := &appsv1.Deployment{}
			require.NoError(t, f.client.Get(t.Context(), client.ObjectKeyFromObject(f.activeDepl), stored))
			if tc.firstRead == nil {
				require.NoError(t, err)
				require.Equal(t, int32(0), *stored.Spec.Replicas, "control: a good read applies the scale-down")
				return
			}
			require.Error(t, err, "a failed read must return an error, so the reconcile retries")
			require.True(t, k8serrors.IsServiceUnavailable(err), "the read error must stay visible: %v", err)
			require.Equal(t, int32(4), *stored.Spec.Replicas, "a failed read must not patch the replicas")
		})
	}
}
