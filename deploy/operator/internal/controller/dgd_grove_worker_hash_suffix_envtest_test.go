//go:build !clustertest

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package controller

import (
	"context"
	"fmt"
	"strings"
	"testing"
	"time"

	nvidiacomv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1alpha1"
	nvidiacomv1beta1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	commoncontroller "github.com/ai-dynamo/dynamo/deploy/operator/internal/controller_common"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/features"
	dynamotesting "github.com/ai-dynamo/dynamo/deploy/operator/internal/testing"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/testing/operatorenv"
	groveconstants "github.com/ai-dynamo/grove/operator/api/common/constants"
	grovev1alpha1 "github.com/ai-dynamo/grove/operator/api/core/v1alpha1"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	corev1 "k8s.io/api/core/v1"
	apiextensionsv1 "k8s.io/apiextensions-apiserver/pkg/apis/apiextensions/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/util/retry"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/client"
)

const (
	groveSuffixTestTimeout  = 10 * time.Second
	groveSuffixTestInterval = 100 * time.Millisecond
	legacyGroveDGDSeeder    = "operatorenv-grove-legacy-seeder"
	forceReconcileValue     = "true"
)

func TestGroveWorkerHashSuffixForNewDGD(t *testing.T) {
	ctx := context.Background()
	t.Log("Start an operator environment with Grove admission enabled")
	env := newGroveWorkerHashSuffixTestEnv(t)
	startGroveWorkerHashSuffixTestController(t, env)

	t.Log("Create a new Grove DGD without a pre-existing PodCliqueSet")
	dgd := newGroveWorkerHashSuffixTestDGD(env.Namespace(), "new-without-pcs")
	require.NoError(t, env.Client().Create(ctx, dgd))

	createdDGD := &nvidiacomv1beta1.DynamoGraphDeployment{}
	require.NoError(t, env.Client().Get(ctx, types.NamespacedName{Name: dgd.Name, Namespace: env.Namespace()}, createdDGD))

	t.Log("Wait for the rendered Grove workers to carry the canonical suffix")
	wantHash, err := dynamo.ComputeDGDWorkersSpecHash(createdDGD)
	require.NoError(t, err)
	waitForGroveWorkerHashSuffixes(t, ctx, env, createdDGD, wantHash)

	t.Log("Wait for the DGD to commit the rendered worker hash")
	waitForGroveWorkerHash(t, ctx, env, createdDGD, wantHash)
}

func TestGroveWorkerHashSuffixForExistingDGD(t *testing.T) {
	ctx := context.Background()
	t.Log("Start an operator environment and seed a legacy Grove DGD")
	env := newGroveWorkerHashSuffixTestEnv(t)
	dgd := newGroveWorkerHashSuffixTestDGD(env.Namespace(), "existing-without-suffix")
	createLegacyGroveWorkerHashSuffixTestDGD(t, ctx, env, dgd)

	t.Log("Start reconciliation and verify the legacy workers remain unsuffixed")
	startGroveWorkerHashSuffixTestController(t, env)
	key := client.ObjectKeyFromObject(dgd)
	require.NoError(t, retry.RetryOnConflict(retry.DefaultRetry, func() error {
		current := &nvidiacomv1beta1.DynamoGraphDeployment{}
		if err := env.Client().Get(ctx, key, current); err != nil {
			return err
		}

		if current.Annotations == nil {
			current.Annotations = make(map[string]string)
		}
		current.Annotations["operatorenv.dynamo.nvidia.com/reconcile"] = forceReconcileValue
		return env.Client().Update(ctx, current)
	}))
	waitForGroveWorkerHashSuffixes(t, ctx, env, dgd, "")

	t.Log("Read the baseline DGD and wait for its worker hash commit")
	current := &nvidiacomv1beta1.DynamoGraphDeployment{}
	require.NoError(t, env.Client().Get(ctx, key, current))
	initialWorkerHash, err := dynamo.ComputeDGDWorkersSpecHash(current)
	require.NoError(t, err)
	waitForGroveWorkerHash(t, ctx, env, current, initialWorkerHash)

	t.Log("Apply a frontend-only update")
	require.NoError(t, retry.RetryOnConflict(retry.DefaultRetry, func() error {
		current := &nvidiacomv1beta1.DynamoGraphDeployment{}
		if err := env.Client().Get(ctx, key, current); err != nil {
			return err
		}

		frontend := current.GetComponentByName("frontend")
		frontend.PodTemplate.Spec.Containers[0].Env = append(frontend.PodTemplate.Spec.Containers[0].Env,
			corev1.EnvVar{Name: "FRONTEND_CONFIG_REVISION", Value: "2"})
		return env.Client().Update(ctx, current)
	}))

	t.Log("Verify the frontend update preserves the legacy worker hash state")
	require.NoError(t, env.Client().Get(ctx, key, current))
	waitForGroveFrontendEnv(t, ctx, env, current, "FRONTEND_CONFIG_REVISION", "2")
	waitForGroveWorkerHashSuffixes(t, ctx, env, current, "")
	waitForGroveWorkerHash(t, ctx, env, current, initialWorkerHash)

	t.Log("Apply a worker update and verify it starts the suffix migration")
	require.NoError(t, retry.RetryOnConflict(retry.DefaultRetry, func() error {
		current := &nvidiacomv1beta1.DynamoGraphDeployment{}
		if err := env.Client().Get(ctx, key, current); err != nil {
			return err
		}

		prefill := current.GetComponentByName("prefill")
		prefill.PodTemplate.Spec.Containers[0].Env[0].Value = "8192"
		return env.Client().Update(ctx, current)
	}))
	t.Log("Read the updated DGD and wait for its PCS suffix and hash commit")
	require.NoError(t, env.Client().Get(ctx, key, current))
	wantHash, err := dynamo.ComputeDGDWorkersSpecHash(current)
	require.NoError(t, err)
	require.NotEqual(t, initialWorkerHash, wantHash)
	waitForGroveWorkerHashSuffixes(t, ctx, env, current, wantHash)
	waitForGroveWorkerHash(t, ctx, env, current, wantHash)
}

func newGroveWorkerHashSuffixTestEnv(t *testing.T) *operatorenv.TestEnv {
	t.Helper()
	return operatorenv.New(operatorenv.Options{
		Admission: operatorenv.AdmissionWebhooks{
			Mutating:            true,
			Validating:          true,
			MutatingBypassUsers: []string{legacyGroveDGDSeeder},
		},
		SetupWebhooks: setupProductionWebhooks,
		RuntimeConfig: &commoncontroller.RuntimeConfig{Gate: features.Gates{Grove: true}},
	}).RunT(t)
}

func createLegacyGroveWorkerHashSuffixTestDGD(
	t *testing.T,
	ctx context.Context,
	env *operatorenv.TestEnv,
	dgd *nvidiacomv1beta1.DynamoGraphDeployment,
) {
	t.Helper()
	config := env.RESTConfig()
	config.Impersonate.UserName = legacyGroveDGDSeeder
	config.Impersonate.Groups = []string{"system:masters"}
	legacyClient, err := client.New(config, client.Options{Scheme: env.Client().Scheme()})
	require.NoError(t, err)
	if dgd.Annotations == nil {
		dgd.Annotations = make(map[string]string)
	}
	dgd.Annotations[consts.KubeAnnotationWorkloadProvider] = consts.WorkloadProviderGrove
	require.NoError(t, legacyClient.Create(ctx, dgd))

	legacyPCS := &grovev1alpha1.PodCliqueSet{
		Name:      dynamo.PCSNameForDGD(dgd, nil),
		Namespace: dgd.Namespace,
		OwnerReferences: []metav1.OwnerReference{
			*metav1.NewControllerRef(dgd, nvidiacomv1beta1.GroupVersion.WithKind("DynamoGraphDeployment")),
		},
		Spec: grovev1alpha1.PodCliqueSetSpec{Template: grovev1alpha1.PodCliqueSetTemplateSpec{
			Cliques: []*grovev1alpha1.PodCliqueTemplateSpec{
				{Labels: map[string]string{consts.KubeLabelDynamoComponent: "prefill"}},
				{Labels: map[string]string{consts.KubeLabelDynamoComponent: "decode"}},
				{Labels: map[string]string{consts.KubeLabelDynamoComponent: "frontend"}},
			},
		}},
	}
	require.NoError(t, ctrl.SetControllerReference(dgd, legacyPCS, env.Client().Scheme()))
	require.NoError(t, legacyClient.Create(ctx, legacyPCS))
}

func startGroveWorkerHashSuffixTestController(t *testing.T, env *operatorenv.TestEnv) {
	t.Helper()
	config := env.OperatorConfig().DeepCopy()
	config.Namespace.Restricted = env.Namespace()
	runtimeConfig := &commoncontroller.RuntimeConfig{Gate: features.Gates{Grove: true}}
	env.StartManager(func(mgr ctrl.Manager) error {
		return SetupDynamoGraphDeployment(mgr, DynamoGraphDeploymentSetupOptions{
			Config:        config,
			RuntimeConfig: runtimeConfig,
		})
	})
}

func newGroveWorkerHashSuffixTestDGD(namespace, name string) *nvidiacomv1beta1.DynamoGraphDeployment {
	prefill := groveWorkerHashSuffixTestComponent("prefill", nvidiacomv1beta1.ComponentTypePrefill, "registry.example/dynamo-worker:1.4.0")
	prefill.PodTemplate.Spec.Containers[0].Env = []corev1.EnvVar{{Name: "MODEL_MAX_LEN", Value: "4096"}}
	decode := groveWorkerHashSuffixTestComponent("decode", nvidiacomv1beta1.ComponentTypeDecode, "registry.example/dynamo-worker:1.4.0")
	frontend := groveWorkerHashSuffixTestComponent("frontend", nvidiacomv1beta1.ComponentTypeFrontend, "registry.example/dynamo-frontend:1.4.0")

	return &nvidiacomv1beta1.DynamoGraphDeployment{
		Name: name, Namespace: namespace,
		Spec: nvidiacomv1beta1.DynamoGraphDeploymentSpec{
			BackendFramework: "vllm",
			Components:       []nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{prefill, decode, frontend},
		},
	}
}

func groveWorkerHashSuffixTestComponent(
	name string,
	componentType nvidiacomv1beta1.ComponentType,
	image string,
) nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec {
	return nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{
		ComponentName: name,
		ComponentType: componentType,
		PodTemplate: &corev1.PodTemplateSpec{
			Spec: corev1.PodSpec{Containers: []corev1.Container{{
				Name:  consts.MainContainerName,
				Image: image,
			}}},
		},
	}
}

func waitForGroveWorkerHash(
	t *testing.T,
	ctx context.Context,
	env *operatorenv.TestEnv,
	dgd *nvidiacomv1beta1.DynamoGraphDeployment,
	want string,
) {
	t.Helper()
	dynamotesting.Eventually(t, func() (bool, string) {
		current := &nvidiacomv1beta1.DynamoGraphDeployment{}
		key := types.NamespacedName{Name: dgd.Name, Namespace: dgd.Namespace}
		if err := env.Client().Get(ctx, key, current); err != nil {
			return false, fmt.Sprintf("get DynamoGraphDeployment: %v", err)
		}
		if got := current.GetAnnotations()[consts.AnnotationCurrentWorkerHashV2]; got != want {
			return false, fmt.Sprintf(
				"DynamoGraphDeployment current worker hash = %q, want %q (state=%s, conditions=%v)",
				got, want, current.Status.State, current.Status.Conditions,
			)
		}
		return true, "DynamoGraphDeployment recorded the expected worker hash"
	}, groveSuffixTestTimeout, groveSuffixTestInterval, "Grove did not commit the expected worker hash")
}

func waitForGroveWorkerHashSuffixes(
	t *testing.T,
	ctx context.Context,
	env *operatorenv.TestEnv,
	dgd *nvidiacomv1beta1.DynamoGraphDeployment,
	want string,
) {
	t.Helper()
	dynamotesting.Eventually(t, func() (bool, string) {
		return checkGroveWorkerHashSuffixes(t, ctx, env, dgd, want)
	}, groveSuffixTestTimeout, groveSuffixTestInterval, "Grove worker cliques did not reach the expected worker suffix state")
}

func checkGroveWorkerHashSuffixes(
	t *testing.T,
	ctx context.Context,
	env *operatorenv.TestEnv,
	dgd *nvidiacomv1beta1.DynamoGraphDeployment,
	want string,
) (bool, string) {
	t.Helper()
	key := types.NamespacedName{
		Name:      dynamo.PCSNameForDGD(dgd, nil),
		Namespace: dgd.Namespace,
	}
	pcs := &grovev1alpha1.PodCliqueSet{}
	if err := env.Client().Get(ctx, key, pcs); err != nil {
		return false, fmt.Sprintf("get PodCliqueSet: %v", err)
	}
	seenWorkers := map[string]bool{"prefill": false, "decode": false}
	for _, clique := range pcs.Spec.Template.Cliques {
		component := clique.Labels[consts.KubeLabelDynamoComponent]
		if component != "prefill" && component != "decode" {
			continue
		}
		seenWorkers[component] = true
		if got := clique.Labels[consts.KubeLabelDynamoWorkerHash]; got != want {
			return false, fmt.Sprintf("%s clique %q worker hash label=%q, want %q", component, clique.Name, got, want)
		}
		main := findMainContainer(clique.Spec.PodSpec.Containers)
		if main == nil {
			return false, fmt.Sprintf("%s clique %q has no main container", component, clique.Name)
		}
		suffix := findEnv(main.Env, consts.DynamoNamespaceWorkerSuffixEnvVar)
		if want == "" {
			if suffix != nil {
				return false, fmt.Sprintf("%s clique %q unexpectedly has worker suffix %q", component, clique.Name, suffix.Value)
			}
			continue
		}
		if suffix == nil {
			return false, fmt.Sprintf("%s clique %q has no worker suffix", component, clique.Name)
		}
		if suffix.Value != want {
			return false, fmt.Sprintf("%s clique %q suffix=%q, want %q", component, clique.Name, suffix.Value, want)
		}
	}
	for component, found := range seenWorkers {
		if !found {
			return false, fmt.Sprintf("PodCliqueSet has no %s clique", component)
		}
	}
	return true, "Grove worker cliques have the expected worker suffix state"
}

func waitForGroveFrontendEnv(
	t *testing.T,
	ctx context.Context,
	env *operatorenv.TestEnv,
	dgd *nvidiacomv1beta1.DynamoGraphDeployment,
	name, want string,
) {
	t.Helper()
	key := types.NamespacedName{
		Name:      dynamo.PCSNameForDGD(dgd, nil),
		Namespace: dgd.Namespace,
	}
	dynamotesting.Eventually(t, func() (bool, string) {
		pcs := &grovev1alpha1.PodCliqueSet{}
		if err := env.Client().Get(ctx, key, pcs); err != nil {
			return false, fmt.Sprintf("get PodCliqueSet: %v", err)
		}
		for _, clique := range pcs.Spec.Template.Cliques {
			if clique.Labels[consts.KubeLabelDynamoComponent] != "frontend" {
				continue
			}
			main := findMainContainer(clique.Spec.PodSpec.Containers)
			if main == nil {
				return false, fmt.Sprintf("frontend clique %q has no main container", clique.Name)
			}
			env := findEnv(main.Env, name)
			if env == nil || env.Value != want {
				return false, fmt.Sprintf("frontend clique %q env %s = %v, want %q", clique.Name, name, env, want)
			}
			return true, "frontend update reconciled"
		}
		return false, "PodCliqueSet has no frontend clique"
	}, groveSuffixTestTimeout, groveSuffixTestInterval, "frontend update was not reconciled")
}

func findMainContainer(containers []corev1.Container) *corev1.Container {
	for i := range containers {
		if containers[i].Name == consts.MainContainerName {
			return &containers[i]
		}
	}
	return nil
}

func TestGroveRuntimeRevisionController(t *testing.T) {
	t.Log("Enable Grove's scale subresource on the isolated envtest fixture")
	ctx := t.Context()
	env := newGroveWorkerHashSuffixTestEnv(t)
	podCliqueCRD := &apiextensionsv1.CustomResourceDefinition{}
	require.NoError(t, env.Client().Get(ctx, client.ObjectKey{Name: "podcliques.grove.io"}, podCliqueCRD))
	podCliqueCRD.Spec.Versions[0].Subresources = &apiextensionsv1.CustomResourceSubresources{
		Scale: &apiextensionsv1.CustomResourceSubresourceScale{SpecReplicasPath: ".spec.replicas", StatusReplicasPath: ".status.replicas"},
	}
	require.NoError(t, env.Client().Update(ctx, podCliqueCRD))

	t.Log("Start the DGD reconciler and create a native sidecar pool")
	startGroveWorkerHashSuffixTestController(t, env)
	ref := "registry.example/runtime:1.8.0@"
	digest := "sha256:" + strings.Repeat("b", 64)
	worker := groveWorkerHashSuffixTestComponent("worker", nvidiacomv1beta1.ComponentTypeWorker, "registry.example/engine:1.8.0")
	worker.Replicas = new(int32(1))
	worker.PodTemplate.Spec.InitContainers = []corev1.Container{{
		Name: "runtime", Image: ref + "sha256:" + strings.Repeat("a", 64),
		RestartPolicy: new(corev1.ContainerRestartPolicyAlways),
		Command:       []string{"dynamo-vllm-sidecar"},
	}}
	dgd := &nvidiacomv1beta1.DynamoGraphDeployment{
		Name: "runtime-revision", Namespace: env.Namespace(),
		Annotations: map[string]string{consts.KubeAnnotationGroveUpdateStrategy: "OnDelete"},
		Spec: nvidiacomv1beta1.DynamoGraphDeploymentSpec{
			BackendFramework: "vllm",
			Components:       []nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{worker},
		},
	}
	require.NoError(t, env.Client().Create(ctx, dgd))
	hash, err := dynamo.ComputeDGDWorkersSpecHash(dgd)
	require.NoError(t, err)
	waitForGroveWorkerHash(t, ctx, env, dgd, hash)

	t.Log("Capture the admitted worker template and the original PCS identity")
	key := types.NamespacedName{Name: dynamo.PCSNameForDGD(dgd, nil), Namespace: dgd.Namespace}
	before := &grovev1alpha1.PodCliqueSet{}
	require.NoError(t, env.Client().Get(ctx, key, before))
	want := before.DeepCopy()
	want.Spec.Template.Cliques[0].Spec.PodSpec.InitContainers[0].Image = ref + digest

	t.Log("Create the owned one-replica worker and withhold staging while it has no spare slot")
	liveWorker := &grovev1alpha1.PodClique{
		Name: dynamo.GroveComponentResourceName(before.Name, "worker"), Namespace: dgd.Namespace,
		OwnerReferences: []metav1.OwnerReference{
			*metav1.NewControllerRef(before, grovev1alpha1.SchemeGroupVersion.WithKind(groveconstants.KindPodCliqueSet)),
		},
		Spec: *before.Spec.Template.Cliques[0].Spec.DeepCopy(),
	}
	liveWorker.Spec.MinAvailable = new(int32(1))
	require.NoError(t, env.Client().Create(ctx, liveWorker))
	require.NoError(t, retry.RetryOnConflict(retry.DefaultRetry, func() error {
		current := &nvidiacomv1beta1.DynamoGraphDeployment{}
		if err := env.Client().Get(ctx, client.ObjectKeyFromObject(dgd), current); err != nil {
			return err
		}
		current.Annotations[consts.KubeAnnotationGroveRuntimeUpdate] = fmt.Sprintf(`{"workerHash":%q,"digest":%q,"drainedPodUID":"uid-pending"}`, hash, digest)
		return env.Client().Update(ctx, current)
	}))
	require.Never(t, func() bool {
		got := &grovev1alpha1.PodCliqueSet{}
		require.NoError(t, env.Client().Get(ctx, key, got))
		return got.Spec.Template.Cliques[0].Spec.PodSpec.InitContainers[0].Image == ref+digest ||
			got.Annotations[dynamo.GroveSidecarRequestAnnotation] != ""
	}, 500*time.Millisecond, groveSuffixTestInterval)

	t.Log("Scale normally and authorize from the live count while the PCS template remains at one")
	require.NoError(t, retry.RetryOnConflict(retry.DefaultRetry, func() error {
		current := &nvidiacomv1beta1.DynamoGraphDeployment{}
		if err := env.Client().Get(ctx, client.ObjectKeyFromObject(dgd), current); err != nil {
			return err
		}
		current.Spec.Components[0].Replicas = new(int32(2))
		return env.Client().Update(ctx, current)
	}))
	require.EventuallyWithT(t, func(check *assert.CollectT) {
		worker := &grovev1alpha1.PodClique{}
		require.NoError(check, env.Client().Get(ctx, client.ObjectKeyFromObject(liveWorker), worker))
		require.EqualValues(check, 2, worker.Spec.Replicas)
		got := &grovev1alpha1.PodCliqueSet{}
		require.NoError(check, env.Client().Get(ctx, key, got))
		require.EqualValues(check, 1, got.Spec.Template.Cliques[0].Spec.Replicas)
		require.Equal(check, want.Spec, got.Spec)
		require.Contains(check, got.Annotations[dynamo.GroveSidecarRequestAnnotation], "uid-pending")
	}, groveSuffixTestTimeout, groveSuffixTestInterval)

	t.Log("Withdraw permission when the live availability minimum uses every slot")
	require.NoError(t, retry.RetryOnConflict(retry.DefaultRetry, func() error {
		current := &grovev1alpha1.PodClique{}
		if err := env.Client().Get(ctx, client.ObjectKeyFromObject(liveWorker), current); err != nil {
			return err
		}
		current.Spec.MinAvailable = new(int32(2))
		return env.Client().Update(ctx, current)
	}))
	require.EventuallyWithT(t, func(check *assert.CollectT) {
		got := &grovev1alpha1.PodCliqueSet{}
		require.NoError(check, env.Client().Get(ctx, key, got))
		require.NotContains(check, got.Annotations, dynamo.GroveSidecarRequestAnnotation)
		require.Equal(check, want.Spec, got.Spec)
	}, groveSuffixTestTimeout, groveSuffixTestInterval)

	t.Log("Restore spare capacity without changing the DGD request")
	require.NoError(t, retry.RetryOnConflict(retry.DefaultRetry, func() error {
		current := &grovev1alpha1.PodClique{}
		if err := env.Client().Get(ctx, client.ObjectKeyFromObject(liveWorker), current); err != nil {
			return err
		}
		current.Spec.MinAvailable = new(int32(1))
		return env.Client().Update(ctx, current)
	}))
	require.EventuallyWithT(t, func(check *assert.CollectT) {
		got := &grovev1alpha1.PodCliqueSet{}
		require.NoError(check, env.Client().Get(ctx, key, got))
		require.Contains(check, got.Annotations[dynamo.GroveSidecarRequestAnnotation], "uid-pending")
	}, groveSuffixTestTimeout, groveSuffixTestInterval)

	t.Log("Verify annotation-only DGD edits reach the same PCS and revoke cleanly")
	for _, step := range []struct{ hash, uid string }{
		{hash, ""}, {hash, "uid-a"}, {hash, "uid-b"}, {hash, ""}, {hash, "uid-a"}, {"stale", ""}, {hash, "uid-before-pvc"},
	} {
		t.Logf("Set worker hash %q and drained UID %q", step.hash, step.uid)
		require.NoError(t, retry.RetryOnConflict(retry.DefaultRetry, func() error {
			current := &nvidiacomv1beta1.DynamoGraphDeployment{}
			if err := env.Client().Get(ctx, client.ObjectKeyFromObject(dgd), current); err != nil {
				return err
			}
			current.Annotations[consts.KubeAnnotationGroveRuntimeUpdate] = fmt.Sprintf(`{"workerHash":%q,"digest":%q,"drainedPodUID":%q}`, step.hash, digest, step.uid)
			return env.Client().Update(ctx, current)
		}))
		t.Log("Verify the last valid template and the exact authorization, including on rejection")
		require.EventuallyWithT(t, func(check *assert.CollectT) {
			got := &grovev1alpha1.PodCliqueSet{}
			require.NoError(check, env.Client().Get(ctx, key, got))
			require.Equal(check, before.UID, got.UID)
			require.Equal(check, want.Spec, got.Spec)
			if step.uid == "" {
				require.NotContains(check, got.Annotations, dynamo.GroveSidecarRequestAnnotation)
			} else {
				require.JSONEq(check, fmt.Sprintf(`{"clique":"worker","container":"runtime","image":%q,"podUID":%q}`,
					ref+digest, step.uid), got.Annotations[dynamo.GroveSidecarRequestAnnotation])
			}
		}, groveSuffixTestTimeout, groveSuffixTestInterval)
	}

	t.Log("An unchanged authorized revision remains current across a subsequent reconcile")
	granted := &grovev1alpha1.PodCliqueSet{}
	require.NoError(t, env.Client().Get(ctx, key, granted))
	require.NoError(t, retry.RetryOnConflict(retry.DefaultRetry, func() error {
		current := &nvidiacomv1beta1.DynamoGraphDeployment{}
		if err := env.Client().Get(ctx, client.ObjectKeyFromObject(dgd), current); err != nil {
			return err
		}
		current.Annotations[consts.KubeAnnotationGroveRuntimeUpdate] = fmt.Sprintf(`{ "workerHash": %q, "digest": %q, "drainedPodUID": "uid-before-pvc" }`, hash, digest)
		return env.Client().Update(ctx, current)
	}))
	require.Never(t, func() bool {
		got := &grovev1alpha1.PodCliqueSet{}
		require.NoError(t, env.Client().Get(ctx, key, got))
		return got.ResourceVersion != granted.ResourceVersion
	}, 500*time.Millisecond, groveSuffixTestInterval)

	t.Log("Withdraw permission even when a missing legacy PVC blocks ordinary reconciliation")
	staleDGD := &nvidiacomv1beta1.DynamoGraphDeployment{}
	require.NoError(t, env.Client().Get(ctx, client.ObjectKeyFromObject(dgd), staleDGD))
	require.NoError(t, retry.RetryOnConflict(retry.DefaultRetry, func() error {
		current := &nvidiacomv1alpha1.DynamoGraphDeployment{}
		if err := env.Client().Get(ctx, client.ObjectKeyFromObject(dgd), current); err != nil {
			return err
		}
		current.Spec.PVCs = []nvidiacomv1alpha1.PVC{{Name: new("missing-runtime-test-pvc")}}
		current.Annotations[consts.KubeAnnotationGroveRuntimeUpdate] = fmt.Sprintf(`{"workerHash":%q,"digest":%q}`, hash, digest)
		return env.Client().Update(ctx, current)
	}))
	require.EventuallyWithT(t, func(check *assert.CollectT) {
		current := &nvidiacomv1beta1.DynamoGraphDeployment{}
		require.NoError(check, env.Client().Get(ctx, client.ObjectKeyFromObject(dgd), current))
		require.Len(check, dynamo.GetDGDPreservedAlphaPVCs(current), 1)
		require.Equal(check, nvidiacomv1beta1.DGDStateFailed, current.Status.State)
		got := &grovev1alpha1.PodCliqueSet{}
		require.NoError(check, env.Client().Get(ctx, key, got))
		require.NotContains(check, got.Annotations, dynamo.GroveSidecarRequestAnnotation)
		require.Equal(check, want.Spec, got.Spec)
	}, groveSuffixTestTimeout, groveSuffixTestInterval)

	t.Log("A cached DGD snapshot cannot reauthorize the withdrawn request")
	oldPermission, err := groveRuntimeAuthorization(ctx, env.Client(), staleDGD, granted)
	require.NoError(t, err)
	require.Contains(t, oldPermission, "uid-before-pvc")
	reconciler := &groveWorkloadsReconciler{apiReader: env.Client()}
	permission, err := reconciler.currentRuntimeAuthorization(ctx, staleDGD, granted)
	require.NoError(t, err)
	require.Empty(t, permission)
}
