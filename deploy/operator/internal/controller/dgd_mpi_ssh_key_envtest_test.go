//go:build !clustertest

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package controller

import (
	"context"
	"sync/atomic"
	"testing"
	"time"

	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	commoncontroller "github.com/ai-dynamo/dynamo/deploy/operator/internal/controller_common"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/features"
	"github.com/stretchr/testify/require"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	ctrl "sigs.k8s.io/controller-runtime"
)

// mpiSSHWatchCounter observes production event routing without writes or periodic retries.
type mpiSSHWatchCounter struct {
	calls atomic.Int64
}

func (r *mpiSSHWatchCounter) Reconcile(context.Context, ctrl.Request) (ctrl.Result, error) {
	r.calls.Add(1)
	return ctrl.Result{}, nil
}

func TestMPISSHSecretEventsReachGraphAndComponentControllers(t *testing.T) {
	t.Log("Register both production controllers with no-op reconciliation counters")
	env := sharedEnv.ForTest(t)
	config := env.OperatorConfig().DeepCopy()
	config.Namespace.Restricted = env.Namespace()
	runtimeConfig := &commoncontroller.RuntimeConfig{Gate: features.Gates{}}
	graphCounter, componentCounter := &mpiSSHWatchCounter{}, &mpiSSHWatchCounter{}
	env.StartManager(func(mgr ctrl.Manager) error {
		graph := &DynamoGraphDeploymentReconciler{Client: mgr.GetClient(), Config: config, RuntimeConfig: runtimeConfig}
		graphBuilder, err := graph.controllerBuilder(mgr)
		if err != nil {
			return err
		}
		if err := graphBuilder.Complete(graphCounter); err != nil {
			return err
		}
		component := &DynamoComponentDeploymentReconciler{Client: mgr.GetClient(), Config: config, RuntimeConfig: runtimeConfig}
		componentBuilder, err := component.controllerBuilder(mgr)
		if err != nil {
			return err
		}
		return componentBuilder.Complete(componentCounter)
	})

	t.Log("Create one graph and consume its initial event before creating its child")
	dgd := newMPISSHTestDGD(env.Namespace(), "key-watch", "", "")
	dgd.Annotations = nil
	dgd.Spec.Components[0].Multinode = nil
	require.NoError(t, env.Client().Create(t.Context(), dgd))
	require.Eventually(t, func() bool { return graphCounter.calls.Load() == 1 }, 10*time.Second, 25*time.Millisecond)
	dcd := &v1beta1.DynamoComponentDeployment{
		Name: "key-watch-worker", Namespace: env.Namespace(),
		Labels:          map[string]string{consts.KubeLabelDynamoGraphDeploymentName: dgd.Name},
		OwnerReferences: []metav1.OwnerReference{{APIVersion: "nvidia.com/v1beta1", Kind: "DynamoGraphDeployment", Name: dgd.Name, UID: dgd.UID, Controller: new(true)}},
		Spec: v1beta1.DynamoComponentDeploymentSpec{
			BackendFramework:                    "trtllm",
			DynamoComponentDeploymentSharedSpec: *dgd.Spec.Components[0].DeepCopy(),
		},
	}
	require.NoError(t, env.Client().Create(t.Context(), dcd))
	require.Eventually(t, func() bool { return graphCounter.calls.Load() == 2 && componentCounter.calls.Load() == 1 }, 10*time.Second, 25*time.Millisecond)

	t.Log("Creating only the owned MPI key wakes the graph and its unchanged child")
	identity := &corev1.Secret{
		Name: dynamo.MPISSHSecretName(dgd.UID), Namespace: env.Namespace(),
		OwnerReferences: dcd.OwnerReferences,
	}
	require.NoError(t, env.Client().Create(t.Context(), identity))
	require.Eventually(t, func() bool { return graphCounter.calls.Load() == 3 && componentCounter.calls.Load() == 2 }, 10*time.Second, 25*time.Millisecond)

	t.Log("Deleting only that key also wakes both controllers without a manual reconcile")
	require.NoError(t, env.Client().Delete(t.Context(), identity))
	require.Eventually(t, func() bool { return graphCounter.calls.Load() == 4 && componentCounter.calls.Load() == 3 }, 10*time.Second, 25*time.Millisecond)
}
