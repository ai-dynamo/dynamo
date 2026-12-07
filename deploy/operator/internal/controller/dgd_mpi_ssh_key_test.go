// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package controller

import (
	"bytes"
	"context"
	"crypto/sha256"
	"fmt"
	"testing"

	configv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/config/v1alpha1"
	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	commonconsts "github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	podcontroller "github.com/ai-dynamo/dynamo/deploy/operator/internal/controller/pods"
	controller_common "github.com/ai-dynamo/dynamo/deploy/operator/internal/controller_common"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/features"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/secret"
	grovev1alpha1 "github.com/ai-dynamo/grove/operator/api/core/v1alpha1"
	"github.com/stretchr/testify/require"
	corev1 "k8s.io/api/core/v1"
	rbacv1 "k8s.io/api/rbac/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/meta"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/tools/events"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"
	"sigs.k8s.io/controller-runtime/pkg/client/interceptor"
)

const (
	mpiSSHTestSecretName      = "mpi-run-ssh-secret"
	mpiSSHTestSecretNamespace = "dynamo-system"
	mpiSSHTestOriginVersion   = "1.8.0"
)

// newMPISSHTestDGD describes an aggregated TRT-LLM graph whose worker spans two nodes on Grove.
func newMPISSHTestDGD(namespace, name string, uid types.UID, originVersion string) *v1beta1.DynamoGraphDeployment {
	annotations := map[string]string{"nvidia.com/enable-grove": "true"}
	if originVersion != "" {
		annotations["nvidia.com/dynamo-operator-origin-version"] = originVersion
	}
	return &v1beta1.DynamoGraphDeployment{
		Name: name, Namespace: namespace, UID: uid, Annotations: annotations,
		Spec: v1beta1.DynamoGraphDeploymentSpec{
			BackendFramework: "trtllm",
			Components: []v1beta1.DynamoComponentDeploymentSharedSpec{{
				ComponentName: "worker",
				ComponentType: v1beta1.ComponentTypeWorker,
				Replicas:      new(int32(1)),
				Multinode:     &v1beta1.MultinodeSpec{NodeCount: 2},
				PodTemplate: &corev1.PodTemplateSpec{Spec: corev1.PodSpec{Containers: []corev1.Container{{
					Name:    "main",
					Image:   "nvcr.io/nvidia/ai-dynamo/trtllm-runtime:1.6.0",
					Command: []string{"python3", "-m", "dynamo.trtllm"},
					Args:    []string{"--model-path", "Qwen/Qwen3-0.6B"},
				}}}},
			}},
		},
	}
}

// newMPISSHTestReconciler runs the production DGD reconciler with Grove and the MPI SSH key manager.
func newMPISSHTestReconciler(t *testing.T, objects ...client.Object) *DynamoGraphDeploymentReconciler {
	t.Helper()
	scheme := newDynamoGraphDeploymentControllerTestScheme(t)
	require.NoError(t, rbacv1.AddToScheme(scheme))
	plannerRole := &rbacv1.ClusterRole{Name: "planner"}

	// Emulate Grove scale reads while keeping the fake client's normal DGD status writes.
	scaleReads := groveScaleInterceptor(interceptor.Funcs{}, nil)
	scaleReads.SubResourceUpdate = nil
	kubeClient := fake.NewClientBuilder().
		WithScheme(scheme).
		WithRESTMapper(groveScaleRESTMapper()).
		WithInterceptorFuncs(scaleReads).
		WithObjects(append(objects, plannerRole)...).
		WithIndex(&corev1.Pod{}, podcontroller.ComponentIndex, podcontroller.ComponentIndexValues).
		WithStatusSubresource(&v1beta1.DynamoGraphDeployment{}).
		Build()
	mpi := configv1alpha1.MPIConfiguration{SSHSecretName: mpiSSHTestSecretName, SSHSecretNamespace: mpiSSHTestSecretNamespace}
	return &DynamoGraphDeploymentReconciler{
		Client:   kubeClient,
		Recorder: events.NewFakeRecorder(100),
		Config: &configv1alpha1.OperatorConfiguration{
			MPI:  mpi,
			RBAC: configv1alpha1.RBACConfiguration{PlannerClusterRoleName: "planner"},
		},
		RuntimeConfig: &controller_common.RuntimeConfig{Gate: features.Gates{Grove: true}},
		DockerSecretRetriever: &mockDockerSecretRetriever{
			GetSecretsFunc: func(namespace, imageName string) ([]string, error) { return nil, nil },
		},
		SSHKeyManager: secret.NewSSHKeyManager(kubeClient, mpi),
	}
}

// reconcileMPISSHTestDGD runs one DGD reconcile, which writes its shared resources and PodCliqueSet.
func reconcileMPISSHTestDGD(t *testing.T, reconciler *DynamoGraphDeploymentReconciler, dgd *v1beta1.DynamoGraphDeployment) {
	t.Helper()
	_, err := reconciler.Reconcile(t.Context(), ctrl.Request{NamespacedName: client.ObjectKeyFromObject(dgd)})
	require.NoError(t, err)
}

// mpiSSHVolumes returns, per rendered Grove clique of the DGD, the Secret volume mounted at /ssh-pk.
func mpiSSHVolumes(t *testing.T, kubeClient client.Client, dgd *v1beta1.DynamoGraphDeployment) map[string]corev1.SecretVolumeSource {
	t.Helper()
	sets := &grovev1alpha1.PodCliqueSetList{}
	require.NoError(t, kubeClient.List(t.Context(), sets, client.InNamespace(dgd.Namespace)))
	volumes := map[string]corev1.SecretVolumeSource{}
	for _, pcs := range sets.Items {
		if !metav1.IsControlledBy(&pcs, dgd) {
			continue
		}
		for _, clique := range pcs.Spec.Template.Cliques {
			spec := clique.Spec.PodSpec
			for _, container := range spec.Containers {
				for _, mount := range container.VolumeMounts {
					if mount.MountPath != "/ssh-pk" {
						continue
					}
					for _, volume := range spec.Volumes {
						if volume.Name == mount.Name {
							require.NotNil(t, volume.Secret, "clique %s mounts /ssh-pk from a non-Secret volume", clique.Name)
							volumes[clique.Name] = *volume.Secret
						}
					}
				}
			}
		}
	}
	require.Len(t, volumes, 2, "expected the leader and worker cliques to mount /ssh-pk")
	return volumes
}

// mountedMPISSHSecret follows the single Secret that all of the DGD's /ssh-pk volumes reference.
func mountedMPISSHSecret(t *testing.T, kubeClient client.Client, dgd *v1beta1.DynamoGraphDeployment) *corev1.Secret {
	t.Helper()
	names := map[string]bool{}
	for _, volume := range mpiSSHVolumes(t, kubeClient, dgd) {
		names[volume.SecretName] = true
	}
	require.Len(t, names, 1, "leader and worker must mount the same Secret")
	mounted := &corev1.Secret{}
	for name := range names {
		require.NoError(t, kubeClient.Get(t.Context(), client.ObjectKey{Namespace: dgd.Namespace, Name: name}, mounted))
	}
	return mounted
}

func TestDGDReconcileGivesEachTRTLLMMultinodeDGDItsOwnMPISSHKey(t *testing.T) {
	t.Run("leader_and_worker_mount_the_same_secret", func(t *testing.T) {
		t.Log("Reconcile one TRT-LLM multinode DGD")
		dgd := newMPISSHTestDGD("team-a", "graph", "uid-a", mpiSSHTestOriginVersion)
		reconciler := newMPISSHTestReconciler(t, dgd)
		reconcileMPISSHTestDGD(t, reconciler, dgd)

		t.Log("The leader and worker cliques mount one Secret that this DGD controls")
		mounted := mountedMPISSHSecret(t, reconciler.Client, dgd)
		require.True(t, metav1.IsControlledBy(mounted, dgd), "Secret %s is not controlled by the DGD", mounted.Name)
		require.NotEmpty(t, mounted.Data["private.key"])
		require.NotEmpty(t, mounted.Data["private.key.pub"])
		require.True(t, apierrors.IsNotFound(reconciler.Get(t.Context(), client.ObjectKey{Namespace: dgd.Namespace, Name: mpiSSHTestSecretName}, &corev1.Secret{})))

		t.Log("The serving cliques identify the current public key")
		before := &grovev1alpha1.PodCliqueSet{}
		require.NoError(t, reconciler.Get(t.Context(), client.ObjectKey{Namespace: dgd.Namespace, Name: dynamo.PCSNameForDGD(dgd, nil)}, before))
		marker := fmt.Sprintf("%s/%x", mounted.Name, sha256.Sum256(mounted.Data["private.key.pub"]))
		for _, clique := range before.Spec.Template.Cliques {
			require.Equal(t, marker, clique.Annotations[dynamo.MPISSHKeyAnnotation])
		}

		t.Log("Recreate the Secret and reconcile to update both templates together")
		require.NoError(t, reconciler.Delete(t.Context(), mounted))
		reconcileMPISSHTestDGD(t, reconciler, dgd)
		after := &grovev1alpha1.PodCliqueSet{}
		require.NoError(t, reconciler.Get(t.Context(), client.ObjectKeyFromObject(before), after))
		newKey := mountedMPISSHSecret(t, reconciler.Client, dgd)
		newMarker := fmt.Sprintf("%s/%x", newKey.Name, sha256.Sum256(newKey.Data["private.key.pub"]))
		require.NotEqual(t, marker, newMarker)
		for _, clique := range after.Spec.Template.Cliques {
			require.Equal(t, newMarker, clique.Annotations[dynamo.MPISSHKeyAnnotation])
		}
	})

	t.Run("recreated_dgd_gets_a_new_key_pair", func(t *testing.T) {
		t.Log("Reconcile a DGD and record its mounted key pair")
		original := newMPISSHTestDGD("team-a", "graph", "uid-original", mpiSSHTestOriginVersion)
		reconciler := newMPISSHTestReconciler(t, original)
		reconcileMPISSHTestDGD(t, reconciler, original)
		before := mountedMPISSHSecret(t, reconciler.Client, original)

		t.Log("Recreate the DGD under the same name before garbage collection removes the earlier DGD's Secret")
		leftover := before.DeepCopy()
		leftover.ResourceVersion = ""
		recreated := newMPISSHTestDGD("team-a", "graph", "uid-recreated", mpiSSHTestOriginVersion)
		reconciler = newMPISSHTestReconciler(t, recreated, leftover)
		reconcileMPISSHTestDGD(t, reconciler, recreated)

		t.Log("The recreated DGD mounts a different Secret and key pair that it controls")
		after := mountedMPISSHSecret(t, reconciler.Client, recreated)
		require.NotEqual(t, before.Name, after.Name)
		preserved := &corev1.Secret{}
		require.NoError(t, reconciler.Get(t.Context(), client.ObjectKeyFromObject(leftover), preserved))
		require.Equal(t, before.Data, preserved.Data)
		reconcileMPISSHTestDGD(t, reconciler, recreated)
		require.Equal(t, after.Data, mountedMPISSHSecret(t, reconciler.Client, recreated).Data)
		require.True(t, metav1.IsControlledBy(after, recreated), "Secret %s is not controlled by the recreated DGD", after.Name)
		require.False(t, bytes.Equal(before.Data["private.key"], after.Data["private.key"]), "the two Secrets hold the same private.key")
		require.False(t, bytes.Equal(before.Data["private.key.pub"], after.Data["private.key.pub"]), "the two Secrets hold the same private.key.pub")
	})

	t.Run("dgds_in_different_namespaces_use_different_private_keys", func(t *testing.T) {
		t.Log("Reconcile two TRT-LLM multinode DGDs in different namespaces")
		first := newMPISSHTestDGD("team-a", "graph", "uid-a", mpiSSHTestOriginVersion)
		second := newMPISSHTestDGD("team-b", "graph", "uid-b", mpiSSHTestOriginVersion)
		reconciler := newMPISSHTestReconciler(t, first, second)
		reconcileMPISSHTestDGD(t, reconciler, first)
		reconcileMPISSHTestDGD(t, reconciler, second)

		t.Log("Their mounted Secrets hold different private keys")
		firstSecret := mountedMPISSHSecret(t, reconciler.Client, first)
		secondSecret := mountedMPISSHSecret(t, reconciler.Client, second)
		require.False(t, bytes.Equal(firstSecret.Data["private.key"], secondSecret.Data["private.key"]), "the two Secrets hold the same private.key")
	})

	t.Run("dgds_in_the_same_namespace_use_different_private_keys", func(t *testing.T) {
		t.Log("Reconcile two TRT-LLM multinode DGDs in one namespace")
		first := newMPISSHTestDGD("team-a", "graph-one", "uid-one", mpiSSHTestOriginVersion)
		second := newMPISSHTestDGD("team-a", "graph-two", "uid-two", mpiSSHTestOriginVersion)
		reconciler := newMPISSHTestReconciler(t, first, second)
		reconcileMPISSHTestDGD(t, reconciler, first)
		reconcileMPISSHTestDGD(t, reconciler, second)

		t.Log("Their mounted Secrets hold different private keys")
		firstSecret := mountedMPISSHSecret(t, reconciler.Client, first)
		secondSecret := mountedMPISSHSecret(t, reconciler.Client, second)
		require.False(t, bytes.Equal(firstSecret.Data["private.key"], secondSecret.Data["private.key"]), "the two Secrets hold the same private.key")
	})

	for _, origin := range []string{"", "1.7.0"} {
		t.Run("older_dgd_keeps_the_shared_secret_"+origin, func(t *testing.T) {
			t.Log("Reconcile a DGD created before the operator recorded origin versions")
			dgd := newMPISSHTestDGD("team-a", "graph", "uid-a", origin)
			reconciler := newMPISSHTestReconciler(t, dgd)
			reconcileMPISSHTestDGD(t, reconciler, dgd)

			t.Log("Its Pods keep the shared replica with the mode they were created with, so an upgrade does not roll them")
			for clique, volume := range mpiSSHVolumes(t, reconciler.Client, dgd) {
				require.Equal(t, mpiSSHTestSecretName, volume.SecretName, "clique %s", clique)
				require.Equal(t, int32(0o644), *volume.DefaultMode, "clique %s", clique)
			}
			require.NoError(t, reconciler.Get(t.Context(), client.ObjectKey{Namespace: dgd.Namespace, Name: mpiSSHTestSecretName}, &corev1.Secret{}))
		})
	}

	for _, backend := range []string{"vllm", "sglang"} {
		t.Run(backend+"_does_not_create_an_unused_graph_key", func(t *testing.T) {
			t.Log("Check a multinode backend with no MPI Secret reference")
			dgd := newMPISSHTestDGD("team-a", "graph", "uid-a", mpiSSHTestOriginVersion)
			dgd.Spec.BackendFramework = backend
			dgd.Spec.Components[0].PodTemplate.Spec.Containers[0].Command = []string{"python3", "-m", "dynamo." + backend}
			reconciler := newMPISSHTestReconciler(t, dgd)
			sshKeys := newDGDSSHKeysReconciler(reconciler.Client, reconciler.Client, mpiSSHTestSecretName, reconciler.SSHKeyManager)
			require.NoError(t, sshKeys.Reconcile(t.Context(), dgd))
			err := reconciler.Get(t.Context(), client.ObjectKey{Namespace: dgd.Namespace, Name: dynamo.MPISSHSecretName(dgd.UID)}, &corev1.Secret{})
			require.True(t, apierrors.IsNotFound(err))
			err = reconciler.Get(t.Context(), client.ObjectKey{Namespace: dgd.Namespace, Name: mpiSSHTestSecretName}, &corev1.Secret{})
			require.True(t, apierrors.IsNotFound(err))
		})
	}
}

func TestDGDMPISSHSecretForAuthoredVolume(t *testing.T) {
	for _, tc := range []struct {
		name       string
		secretName string
		origin     string
		checkpoint *v1beta1.ComponentCheckpointConfig
		wantSecret bool
		wantShared bool
	}{
		{name: "authored shared reference", secretName: mpiSSHTestSecretName, origin: mpiSSHTestOriginVersion, wantSecret: true},
		{name: "legacy authored shared reference", secretName: mpiSSHTestSecretName, origin: "1.7.0", wantShared: true},
		{name: "authored custom reference", secretName: "custom-ssh", origin: mpiSSHTestOriginVersion},
		{name: "automatic snapshot retains shared reference", secretName: mpiSSHTestSecretName, origin: mpiSSHTestOriginVersion, checkpoint: &v1beta1.ComponentCheckpointConfig{Enabled: true}, wantSecret: true, wantShared: true},
		{name: "explicit snapshot uses no authored capture volume", secretName: mpiSSHTestSecretName, origin: mpiSSHTestOriginVersion, checkpoint: &v1beta1.ComponentCheckpointConfig{Enabled: true, CheckpointRef: new("existing")}, wantSecret: true},
		{
			name: "snapshot override needs shared reference", secretName: "custom-ssh", origin: mpiSSHTestOriginVersion, wantShared: true,
			checkpoint: &v1beta1.ComponentCheckpointConfig{Enabled: true, Job: &v1beta1.ComponentCheckpointJobConfig{PodTemplate: &corev1.PodTemplateSpec{Spec: corev1.PodSpec{Volumes: []corev1.Volume{{Name: "ssh", Secret: &corev1.SecretVolumeSource{SecretName: mpiSSHTestSecretName}}}}}}},
		},
		{
			name: "snapshot override replaces shared reference", secretName: mpiSSHTestSecretName, origin: mpiSSHTestOriginVersion, wantSecret: true,
			checkpoint: &v1beta1.ComponentCheckpointConfig{Enabled: true, Job: &v1beta1.ComponentCheckpointJobConfig{PodTemplate: &corev1.PodTemplateSpec{Spec: corev1.PodSpec{Volumes: []corev1.Volume{{Name: "ssh", Secret: &corev1.SecretVolumeSource{SecretName: "custom-ssh"}}}}}}},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Log("Create a single-node graph with an authored projected SSH volume")
			dgd := newMPISSHTestDGD("team-a", "graph", "uid-a", tc.origin)
			component := &dgd.Spec.Components[0]
			component.Multinode = nil
			if tc.checkpoint != nil {
				component.Experimental = &v1beta1.ExperimentalSpec{Checkpoint: tc.checkpoint}
			}
			component.PodTemplate.Spec.Volumes = []corev1.Volume{{Name: "ssh", Projected: &corev1.ProjectedVolumeSource{Sources: []corev1.VolumeProjection{{Secret: &corev1.SecretProjection{Name: tc.secretName}}}}}}
			reconciler := newMPISSHTestReconciler(t, dgd)

			t.Log("Create a graph key only for the shared reference, without changing the authored template")
			before := component.DeepCopy()
			sshKeys := newDGDSSHKeysReconciler(reconciler.Client, reconciler.Client, mpiSSHTestSecretName, reconciler.SSHKeyManager)
			require.NoError(t, sshKeys.Reconcile(t.Context(), dgd))
			require.Equal(t, before, component)
			mounted := &corev1.Secret{}
			err := reconciler.Get(t.Context(), client.ObjectKey{Namespace: dgd.Namespace, Name: dynamo.MPISSHSecretName(dgd.UID)}, mounted)
			if tc.wantSecret {
				require.NoError(t, err)
				require.True(t, metav1.IsControlledBy(mounted, dgd))
			} else {
				require.True(t, apierrors.IsNotFound(err))
			}
			err = reconciler.Get(t.Context(), client.ObjectKey{Namespace: dgd.Namespace, Name: mpiSSHTestSecretName}, &corev1.Secret{})
			if tc.wantShared {
				require.NoError(t, err)
			} else {
				require.True(t, apierrors.IsNotFound(err))
			}
		})
	}
}

func TestMapMPISSHSecretToDCDRequests(t *testing.T) {
	t.Log("Create graph children, an earlier graph's child, and unrelated components")
	owner := metav1.OwnerReference{APIVersion: "nvidia.com/v1beta1", Kind: "DynamoGraphDeployment", Name: "graph", UID: "current", Controller: new(true)}
	child := &v1beta1.DynamoComponentDeployment{
		Name: "worker", Namespace: "team-a", OwnerReferences: []metav1.OwnerReference{owner},
		Labels: map[string]string{commonconsts.KubeLabelDynamoGraphDeploymentName: "graph"},
	}
	older := child.DeepCopy()
	older.Name = "older-worker"
	older.OwnerReferences[0].UID = "earlier"
	standalone := child.DeepCopy()
	standalone.Name = "standalone"
	standalone.OwnerReferences = nil
	elsewhere := child.DeepCopy()
	elsewhere.Namespace = "team-b"
	scheme := newDynamoGraphDeploymentControllerTestScheme(t)
	r := &DynamoComponentDeploymentReconciler{Client: fake.NewClientBuilder().WithScheme(scheme).WithObjects(child, older, standalone, elsewhere).Build()}

	for _, tc := range []struct {
		name       string
		secretName string
		apiVersion string
		want       []ctrl.Request
	}{
		{name: "replacement key refreshes only current graph children", secretName: "mpi-ssh-current", apiVersion: "nvidia.com/v1beta1", want: []ctrl.Request{{Namespace: "team-a", Name: "worker"}}},
		{name: "other graph-owned Secret is ignored", secretName: "other", apiVersion: "nvidia.com/v1beta1"},
		{name: "other API group is ignored", secretName: "mpi-ssh-current", apiVersion: "example.com/v1"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Log("Map the key event to components that must render their key marker again")
			identity := &corev1.Secret{Name: tc.secretName, Namespace: "team-a", OwnerReferences: []metav1.OwnerReference{owner}}
			identity.OwnerReferences[0].APIVersion = tc.apiVersion
			require.Equal(t, tc.want, r.mapMPISSHSecretToDCDRequests(t.Context(), identity))
		})
	}
}

func TestDGDMPISSHSecretForInheritedBackend(t *testing.T) {
	for _, tc := range []struct {
		provider string
		origin   string
		want     string
	}{
		{provider: commonconsts.WorkloadProviderComponent, origin: "1.7.0", want: mpiSSHTestSecretName},
		{provider: commonconsts.WorkloadProviderComponent, origin: "1.8.0", want: "mpi-ssh-uid-a"},
		{provider: commonconsts.WorkloadProviderGrove, origin: "1.7.0"},
		{provider: commonconsts.WorkloadProviderGrove, origin: "1.8.0", want: "mpi-ssh-uid-a"},
		{provider: commonconsts.WorkloadProviderDisaggregatedSet, origin: "1.7.0"},
		{provider: commonconsts.WorkloadProviderDisaggregatedSet, origin: "1.8.0", want: "mpi-ssh-uid-a"},
	} {
		t.Run(tc.provider+"_"+tc.origin, func(t *testing.T) {
			t.Log("Create an opaque multinode prefill worker with a detectable single-node sibling")
			dgd := newMPISSHTestDGD("team-a", "graph", "uid-a", tc.origin)
			dgd.Spec.BackendFramework = ""
			dgd.Annotations[commonconsts.KubeAnnotationWorkloadProvider] = tc.provider
			prefill := &dgd.Spec.Components[0]
			prefill.ComponentName = "prefill"
			prefill.ComponentType = v1beta1.ComponentTypePrefill
			decode := prefill.DeepCopy()
			decode.ComponentName = "decode"
			decode.ComponentType = v1beta1.ComponentTypeDecode
			decode.Multinode = nil
			prefill.PodTemplate.Spec.Containers[0].Command = []string{"python3", "-m", "my_custom_worker"}
			dgd.Spec.Components = append(dgd.Spec.Components, *decode)
			reconciler := newMPISSHTestReconciler(t, dgd)
			sshKeys := newDGDSSHKeysReconciler(reconciler.Client, reconciler.Client, mpiSSHTestSecretName, reconciler.SSHKeyManager)

			t.Log("Provision the serving path's key while preserving older provider behavior")
			require.NoError(t, sshKeys.Reconcile(t.Context(), dgd))
			for _, name := range []string{mpiSSHTestSecretName, "mpi-ssh-uid-a"} {
				identity := &corev1.Secret{}
				err := reconciler.Get(t.Context(), client.ObjectKey{Namespace: dgd.Namespace, Name: name}, identity)
				if name == tc.want {
					require.NoError(t, err)
					require.NotEmpty(t, identity.Data["private.key"])
				} else {
					require.True(t, apierrors.IsNotFound(err))
				}
			}
		})
	}
}

func TestDGDWaitsForMPISSHKeyCacheVisibility(t *testing.T) {
	t.Log("Keep an owned key on the API server while the serving cache cannot see it")
	dgd := newMPISSHTestDGD("team-a", "graph", "uid-a", mpiSSHTestOriginVersion)
	dgd.Generation = 2
	dgd.Status.ObservedGeneration = 1
	identity := &corev1.Secret{
		Name: "mpi-ssh-uid-a", Namespace: "team-a",
		OwnerReferences: []metav1.OwnerReference{{APIVersion: "nvidia.com/v1beta1", Kind: "DynamoGraphDeployment", Name: dgd.Name, UID: dgd.UID, Controller: new(true)}},
		Data:            map[string][]byte{"private.key.pub": []byte("public-key")},
	}
	reconciler := newMPISSHTestReconciler(t, dgd, identity)
	apiClient := reconciler.Client.(client.WithWatch)
	reconciler.APIReader = apiClient
	reconciler.Client = interceptor.NewClient(apiClient, interceptor.Funcs{
		Get: func(ctx context.Context, cached client.WithWatch, key client.ObjectKey, obj client.Object, opts ...client.GetOption) error {
			if _, isSecret := obj.(*corev1.Secret); isSecret && key.Name == identity.Name {
				return apierrors.NewNotFound(corev1.Resource("secrets"), key.Name)
			}
			return cached.Get(ctx, key, obj, opts...)
		},
	})

	t.Log("Rendering waits without reporting failure or acknowledging the unrendered generation")
	result, err := reconciler.newGroveProgram().Reconcile(t.Context(), workloadProgramRequest{DGD: dgd})
	require.NoError(t, err)
	require.Equal(t, v1beta1.DGDStatePending, result.Status.State)
	require.Equal(t, int64(1), result.Status.ObservedGeneration)
	ready := meta.FindStatusCondition(result.Status.Conditions, "Ready")
	require.NotNil(t, ready)
	require.Equal(t, "WaitingForMPISSHKey", ready.Reason)

	t.Log("Once the cache sees the key, the same graph renders both serving roles")
	reconciler.Client = apiClient
	_, err = reconciler.newGroveProgram().Reconcile(t.Context(), workloadProgramRequest{DGD: dgd})
	require.NoError(t, err)
	require.Len(t, mpiSSHVolumes(t, apiClient, dgd), 2)
}

func TestDGDMPISSHSecretLegacyMixedGroveBackends(t *testing.T) {
	t.Log("Load a legacy Grove graph whose workers infer different backends")
	dgd := newMPISSHTestDGD("team-a", "mixed-backends", "uid-mixed", "1.7.0")
	dgd.Spec.BackendFramework = ""
	dgd.Annotations[commonconsts.KubeAnnotationWorkloadProvider] = commonconsts.WorkloadProviderGrove
	worker := &dgd.Spec.Components[0]
	worker.ComponentName = "vllm-worker"
	worker.Multinode = nil
	worker.PodTemplate.Spec.Containers[0].Command = []string{"python3", "-m", "dynamo.vllm"}
	worker.PodTemplate.Spec.Containers[0].Image = "nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.7.0"
	other := worker.DeepCopy()
	other.ComponentName = "sglang-worker"
	other.PodTemplate.Spec.Containers[0].Command = []string{"python3", "-m", "dynamo.sglang"}
	other.PodTemplate.Spec.Containers[0].Image = "nvcr.io/nvidia/ai-dynamo/sglang-runtime:1.7.0"
	dgd.Spec.Components = append(dgd.Spec.Components, *other)
	reconciler := newMPISSHTestReconciler(t, dgd)

	t.Log("Match key selection to legacy serving rendering without requiring graph-wide inference")
	sshKeys := newDGDSSHKeysReconciler(reconciler.Client, reconciler.Client, mpiSSHTestSecretName, reconciler.SSHKeyManager)
	require.NoError(t, sshKeys.Reconcile(t.Context(), dgd))
	pcs, err := dynamo.GenerateGrovePodCliqueSet(t.Context(), dgd, nil, reconciler.Config, reconciler.RuntimeConfig, reconciler.Client, reconciler.DockerSecretRetriever, nil, nil, false, nil)
	require.NoError(t, err)
	require.Len(t, pcs.Spec.Template.Cliques, 2)
	secrets := &corev1.SecretList{}
	require.NoError(t, reconciler.List(t.Context(), secrets, client.InNamespace(dgd.Namespace)))
	require.Empty(t, secrets.Items)

	t.Log("Newer origins still require one inferred graph framework")
	newer := dgd.DeepCopy()
	newer.Annotations["nvidia.com/dynamo-operator-origin-version"] = "1.8.0"
	require.ErrorContains(t, sshKeys.Reconcile(t.Context(), newer), "multiple backend frameworks")
}
