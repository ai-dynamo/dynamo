//go:build !clustertest

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package controller

import (
	"strings"
	"testing"
	"time"

	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	commoncontroller "github.com/ai-dynamo/dynamo/deploy/operator/internal/controller_common"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/features"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/secret"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/testing/operatorenv"
	"github.com/stretchr/testify/require"
	corev1 "k8s.io/api/core/v1"
	rbacv1 "k8s.io/api/rbac/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/meta"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/envtest"
)

func TestDGDMPISSHKeyLifecycleThroughAdmissionAndController(t *testing.T) {
	const operatorPrincipal = "system:serviceaccount:dynamo-system:mpi-key-operator"
	t.Log("Start production admission with the current origin and an operator identity")
	runtimeConfig := &commoncontroller.RuntimeConfig{Gate: features.Gates{Grove: true}}
	env := operatorenv.New(operatorenv.Options{
		Admission:         operatorenv.AdmissionWebhooks{Mutating: true, Validating: true},
		SetupWebhooks:     setupProductionWebhooks,
		OperatorVersion:   mpiSSHTestOriginVersion,
		OperatorPrincipal: operatorPrincipal,
		RuntimeConfig:     runtimeConfig,
	}).RunT(t)
	operatorRESTConfig, err := env.AddUser(envtest.User{Name: operatorPrincipal, Groups: []string{"system:masters"}})
	require.NoError(t, err)
	config := env.OperatorConfig().DeepCopy()
	config.Namespace.Restricted = env.Namespace()
	config.RBAC.PlannerClusterRoleName = "mpi-key-planner"
	require.NoError(t, env.Client().Create(t.Context(), &rbacv1.ClusterRole{Name: config.RBAC.PlannerClusterRoleName}))
	env.StartManager(func(mgr ctrl.Manager) error {
		operatorClient, err := client.New(operatorRESTConfig, client.Options{
			Scheme: mgr.GetScheme(), Cache: &client.CacheOptions{Reader: mgr.GetCache()},
		})
		if err != nil {
			return err
		}
		return (&DynamoGraphDeploymentReconciler{
			Client: operatorClient, Config: config, RuntimeConfig: runtimeConfig,
			Recorder:      mgr.GetEventRecorder("mpi-key-test"),
			SSHKeyManager: secret.NewSSHKeyManager(operatorClient, config.MPI),
			DockerSecretRetriever: &mockDockerSecretRetriever{
				GetSecretsFunc: func(namespace, imageName string) ([]string, error) { return nil, nil },
			},
		}).SetupWithManager(mgr)
	})

	t.Log("Create a graph and wait for its marker and generated workloads")
	dgd := newMPISSHTestDGD(env.Namespace(), "mpi-key-lifecycle", "", "")
	require.NoError(t, env.Client().Create(t.Context(), dgd))
	key := client.ObjectKeyFromObject(dgd)
	require.Eventually(t, func() bool {
		if env.Client().Get(t.Context(), key, dgd) != nil {
			return false
		}
		return dgd.Annotations[mpiSSHKeyCreatedAnnotation] == string(dgd.UID) &&
			dgd.Status.ObservedGeneration == dgd.Generation
	}, 20*time.Second, 50*time.Millisecond)
	identity := mountedMPISSHSecret(t, env.Client(), dgd)
	require.Equal(t, dynamo.MPISSHSecretName(dgd.UID), identity.Name)

	t.Log("Admission refuses to remove the marker")
	before := dgd.DeepCopy()
	delete(dgd.Annotations, mpiSSHKeyCreatedAnnotation)
	require.True(t, apierrors.IsInvalid(env.Client().Patch(t.Context(), dgd, client.MergeFrom(before))))
	require.NoError(t, env.Client().Get(t.Context(), key, dgd))

	t.Log("Deleting only the owned Secret enqueues the unchanged graph and reports confirmed key loss")
	require.NoError(t, env.Client().Delete(t.Context(), identity))
	require.Eventually(t, func() bool {
		if env.Client().Get(t.Context(), key, dgd) != nil {
			return false
		}
		ready := meta.FindStatusCondition(dgd.Status.Conditions, "Ready")
		return dgd.Status.State == v1beta1.DGDStateFailed && ready != nil &&
			strings.Contains(ready.Message, "recreate the DGD") &&
			dgd.Annotations[mpiSSHKeyCreatedAnnotation] == string(dgd.UID)
	}, 20*time.Second, 50*time.Millisecond)
	require.True(t, apierrors.IsNotFound(env.Client().Get(t.Context(), client.ObjectKeyFromObject(identity), &corev1.Secret{})))
}
