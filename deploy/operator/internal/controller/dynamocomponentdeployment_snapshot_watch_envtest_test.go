//go:build !clustertest

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package controller

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	configv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/config/v1alpha1"
	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	commoncontroller "github.com/ai-dynamo/dynamo/deploy/operator/internal/controller_common"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/features"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/testing/operatorenv"
	snapshotcrds "github.com/ai-dynamo/snapshot/api/v1alpha1/crds"
	"github.com/stretchr/testify/require"
	appsv1 "k8s.io/api/apps/v1"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/meta"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/yaml"
)

func TestDCDSnapshotDeletionWatchAllowsWorkloadDrain(t *testing.T) {
	ctx := context.Background()
	t.Log("Load the upstream PodSnapshot CRD for the dependency watch")
	snapshotDir := t.TempDir()
	snapshotPath := filepath.Join(snapshotDir, "podsnapshots.yaml")
	for _, manifest := range snapshotcrds.All() {
		metadata := &metav1.PartialObjectMetadata{}
		require.NoError(t, yaml.Unmarshal([]byte(manifest), metadata))
		if metadata.Name == "podsnapshots.nvidia.com" {
			require.NoError(t, os.WriteFile(snapshotPath, []byte(manifest), 0o600))
		}
	}
	require.FileExists(t, snapshotPath)

	t.Log("Start the production DCD controller with the Snapshot API enabled")
	env := operatorenv.New(operatorenv.Options{
		CRDDirectoryPaths: []string{filepath.Join("..", "..", "config", "crd", "bases"), snapshotDir},
		SetupWebhooks:     setupProductionWebhooks,
		Config:            &configv1alpha1.OperatorConfiguration{Checkpoint: configv1alpha1.CheckpointConfiguration{Enabled: true}},
	}).RunT(t)
	config := env.OperatorConfig().DeepCopy()
	config.Namespace.Restricted = env.Namespace()
	env.StartManager(func(mgr ctrl.Manager) error {
		return SetupDynamoComponentDeployment(mgr, DynamoComponentDeploymentSetupOptions{
			Config: config, RuntimeConfig: &commoncontroller.RuntimeConfig{Gate: features.Gates{Checkpoint: true}},
			DockerSecretRetriever: &mockDockerSecretRetriever{
				GetSecretsFunc: func(namespace, imageName string) ([]string, error) { return nil, nil },
			},
		})
	})

	t.Log("Create a ready PodSnapshot and a DCD that restores it")
	snapshot := dgdTestPodSnapshot("drain-snapshot", "compatibility-v1", true)
	snapshot.Namespace = env.Namespace()
	snapshot.UID = ""
	snapshotStatus := snapshot.Status
	snapshotStatus.Conditions[0].LastTransitionTime = metav1.Now()
	snapshotStatus.Conditions[0].Reason = "Ready"
	snapshotStatus.Conditions[0].Message = "Snapshot is ready"
	require.NoError(t, env.Client().Create(ctx, snapshot))
	snapshot.Status = snapshotStatus
	require.NoError(t, env.Client().Status().Update(ctx, snapshot))
	dcd := &v1beta1.DynamoComponentDeployment{
		Name: "snapshot-drain", Namespace: env.Namespace(),
		Spec: v1beta1.DynamoComponentDeploymentSpec{
			BackendFramework: "sglang",
			DynamoComponentDeploymentSharedSpec: v1beta1.DynamoComponentDeploymentSharedSpec{
				ComponentName: "worker", ComponentType: v1beta1.ComponentTypePrefill,
				Replicas: new(int32(1)), Experimental: nativeCheckpointExperimental(snapshot.Name),
				PodTemplate: &corev1.PodTemplateSpec{
					Annotations: map[string]string{consts.SnapshotCandidateCompatibilityHashAnnotation: "compatibility-v1"},
					Spec:        corev1.PodSpec{Containers: []corev1.Container{{Name: consts.MainContainerName, Image: "registry.example/dynamo-sglang:test"}}},
				},
			},
		},
	}
	require.NoError(t, env.Client().Create(ctx, dcd))
	key := client.ObjectKeyFromObject(dcd)
	deployment := &appsv1.Deployment{}
	require.Eventually(t, func() bool {
		current := &v1beta1.DynamoComponentDeployment{}
		return env.Client().Get(ctx, key, deployment) == nil && env.Client().Get(ctx, key, current) == nil &&
			current.Status.ObservedGeneration == current.Generation
	}, 10*time.Second, 100*time.Millisecond)
	originalUID := deployment.UID

	t.Log("Delete only the snapshot and observe the production dependency watch report failure")
	require.NoError(t, env.Client().Delete(ctx, snapshot))
	require.Eventually(t, func() bool {
		current := &v1beta1.DynamoComponentDeployment{}
		if env.Client().Get(ctx, key, current) != nil {
			return false
		}
		condition := meta.FindStatusCondition(current.Status.Conditions, v1beta1.DynamoComponentDeploymentConditionTypeAvailable)
		return condition != nil && condition.Status == metav1.ConditionFalse && strings.Contains(condition.Message, snapshot.Name)
	}, 10*time.Second, 100*time.Millisecond)

	t.Log("Request retirement and verify the same workload drains despite the missing snapshot")
	require.NoError(t, env.Client().Get(ctx, key, dcd))
	dcd.Spec.Replicas = new(int32(0))
	require.NoError(t, env.Client().Update(ctx, dcd))
	require.Eventually(t, func() bool {
		current := &v1beta1.DynamoComponentDeployment{}
		if env.Client().Get(ctx, key, deployment) != nil || env.Client().Get(ctx, key, current) != nil {
			return false
		}
		condition := meta.FindStatusCondition(current.Status.Conditions, v1beta1.DynamoComponentDeploymentConditionTypeAvailable)
		return deployment.UID == originalUID && *deployment.Spec.Replicas == 0 && condition != nil &&
			condition.Reason == dcdReasonScaledDownWithoutRender
	}, 10*time.Second, 100*time.Millisecond)
}
