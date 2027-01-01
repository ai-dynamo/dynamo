//go:build !clustertest

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package controller

import (
	"context"
	"net"
	"net/url"
	"os"
	"path/filepath"
	"testing"
	"time"

	configv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/config/v1alpha1"
	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1alpha1"
	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	commoncontroller "github.com/ai-dynamo/dynamo/deploy/operator/internal/controller_common"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo"
	commoncapnpv1 "github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo/lpx/manifest/common/v1"
	deploymentcapnpv1 "github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo/lpx/manifest/deployment/v1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo/lpx/manifest/testfixture"
	lpxv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo/lpx/scheduler/v1alpha1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/features"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/testing/golden"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/testing/operatorenv"
	grovev1alpha1 "github.com/ai-dynamo/grove/operator/api/core/v1alpha1"
	modelpb "github.com/ai-dynamo/modelexpress/modelexpress_client/go/gen/modelexpress/model"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"google.golang.org/grpc"
	corev1 "k8s.io/api/core/v1"
	apiextensionsv1 "k8s.io/apiextensions-apiserver/pkg/apis/apiextensions/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/meta"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/client-go/util/retry"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/envtest"
)

func TestSetupDynamoGraphDeploymentWithoutLPXCRDs(t *testing.T) {
	t.Log("Install only the public DGD workload CRDs with LPX disabled")
	env := operatorenv.New(operatorenv.Options{
		RuntimeConfig: &commoncontroller.RuntimeConfig{},
		SetupWebhooks: setupProductionWebhooks,
		CRDDirectoryPaths: []string{
			filepath.Join("..", "..", "config", "crd", "bases", "nvidia.com_dynamographdeployments.yaml"),
			filepath.Join("..", "..", "config", "crd", "bases", "nvidia.com_dynamocomponentdeployments.yaml"),
			filepath.Join("..", "..", "config", "crd", "bases", "nvidia.com_dynamographdeploymentscalingadapters.yaml"),
		},
	}).RunT(t)
	err := env.Client().List(t.Context(), &v1alpha1.LPXGraphDeploymentList{})
	require.True(t, meta.IsNoMatchError(err), "private LPX API must be absent: %v", err)

	t.Log("Start the production DGD controller setup without LPX watches or indexes")
	config := env.OperatorConfig().DeepCopy()
	config.Namespace.Restricted = env.Namespace()
	env.StartManager(func(mgr ctrl.Manager) error {
		return SetupDynamoGraphDeployment(mgr, DynamoGraphDeploymentSetupOptions{
			Config: config, RuntimeConfig: env.RuntimeConfig()})
	})

	t.Log("Verify an ordinary DGD still creates its component workloads")
	golden.ApplyManifests(t, "testdata/dgd/components/input.yaml", env.Client(), env.Namespace())
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		components := &v1beta1.DynamoComponentDeploymentList{}
		assert.NoError(c, env.Client().List(t.Context(), components, client.InNamespace(env.Namespace())))
		assert.Len(c, components.Items, 2)
	}, 20*time.Second, 50*time.Millisecond)
}

type pendingModelDownload struct {
	modelpb.UnimplementedModelServiceServer
	started chan context.Context
	fail    chan struct{}
}

func (s *pendingModelDownload) EnsureModelDownloaded(_ *modelpb.ModelDownloadRequest, stream grpc.ServerStreamingServer[modelpb.ModelStatusUpdate]) error {
	if err := stream.Send(&modelpb.ModelStatusUpdate{Status: modelpb.ModelStatus_DOWNLOADING}); err != nil {
		return err
	}
	ctx := stream.Context()
	select {
	case s.started <- ctx:
		select {
		case <-s.fail:
			return stream.Send(&modelpb.ModelStatusUpdate{Status: modelpb.ModelStatus_ERROR, Message: new("build does not exist")})
		case <-ctx.Done():
		}
	case <-ctx.Done():
	}
	return ctx.Err()
}

func TestLPXPublicationFailureReachesDGDThroughSetup(t *testing.T) {
	t.Log("Encode a real two-partition LPU build owned by this test")
	buildDir := t.TempDir()
	manifest := testfixture.NewDeployment(t, []testfixture.Partition{
		{ID: 7, DeviceType: commoncapnpv1.DeviceType_lpu, Architecture: deploymentcapnpv1.LpuArchitecture_lp20, DevicesPerNode: 8},
		{ID: 8, DeviceType: commoncapnpv1.DeviceType_lpu, Architecture: deploymentcapnpv1.LpuArchitecture_lp20, DevicesPerNode: 8},
	}, []testfixture.Unit{{Reservations: []testfixture.Reservation{{IDs: []uint32{7}, Nodes: 2}, {IDs: []uint32{8}, Nodes: 2}}, Connectors: []testfixture.Connector{{}}}}, 1, 1)
	payload, err := manifest.Message().Marshal()
	require.NoError(t, err)
	require.NoError(t, os.WriteFile(filepath.Join(buildDir, "deployment.v1.capnp.bin"), payload, 0o600))

	t.Log("Start an isolated API server and register the external kinds needed only for watches")
	config := &configv1alpha1.OperatorConfiguration{}
	config.LPX.Enabled = true
	config.MPI.SSHSecretName = "ssh-secret"
	runtimeConfig := &commoncontroller.RuntimeConfig{Gate: features.Gates{Grove: true, LPX: true}}
	env := operatorenv.New(operatorenv.Options{
		Config: config, RuntimeConfig: runtimeConfig,
		Admission: operatorenv.AdmissionWebhooks{Mutating: true, Validating: true},
		SetupWebhooks: func(mgr ctrl.Manager, opts operatorenv.WebhookSetupOptions) error {
			if err := lpxv1alpha1.AddToScheme(mgr.GetScheme()); err != nil {
				return err
			}
			return setupProductionWebhooks(mgr, opts)
		},
	}).RunT(t)
	lprCRD := &apiextensionsv1.CustomResourceDefinition{
		Name: "lpupipelinerequests." + lpxv1alpha1.APIGroup,
		Spec: apiextensionsv1.CustomResourceDefinitionSpec{
			Group: lpxv1alpha1.APIGroup, Scope: apiextensionsv1.NamespaceScoped,
			Names: apiextensionsv1.CustomResourceDefinitionNames{Kind: "LpuPipelineRequest", ListKind: "LpuPipelineRequestList", Plural: "lpupipelinerequests"},
			Versions: []apiextensionsv1.CustomResourceDefinitionVersion{{
				Name: "v1alpha1", Served: true, Storage: true,
				Schema: &apiextensionsv1.CustomResourceValidation{OpenAPIV3Schema: &apiextensionsv1.JSONSchemaProps{Type: "object", XPreserveUnknownFields: new(true)}},
			}},
		},
	}
	_, err = envtest.InstallCRDs(env.RESTConfig(), envtest.CRDInstallOptions{CRDs: []*apiextensionsv1.CustomResourceDefinition{lprCRD}})
	require.NoError(t, err)

	t.Log("Deny Grove publication with real namespace quota admission, not a mocked client")
	quotaResource := corev1.ResourceName("count/podcliquesets.grove.io")
	quota := &corev1.ResourceQuota{
		Name: "block-lpx-publication", Namespace: env.Namespace(),
		Spec: corev1.ResourceQuotaSpec{Hard: corev1.ResourceList{quotaResource: resource.MustParse("0")}},
	}
	require.NoError(t, env.Client().Create(t.Context(), quota))
	quota.Status = corev1.ResourceQuotaStatus{Hard: quota.Spec.Hard.DeepCopy(), Used: corev1.ResourceList{quotaResource: resource.MustParse("0")}}
	require.NoError(t, env.Client().Status().Update(t.Context(), quota))
	t.Log("Use all eight ModelExpress download slots")
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err)
	server := grpc.NewServer()
	defer server.Stop()
	download := &pendingModelDownload{started: make(chan context.Context), fail: make(chan struct{})}
	modelpb.RegisterModelServiceServer(server, download)
	go func() { _ = server.Serve(listener) }()

	config = env.OperatorConfig().DeepCopy()
	config.Infrastructure.ModelExpressURL = "http://" + listener.Addr().String()
	config.Namespace.Restricted = env.Namespace()
	env.StartManager(func(mgr ctrl.Manager) error {
		return SetupDynamoGraphDeployment(mgr, DynamoGraphDeploymentSetupOptions{
			Config: config, RuntimeConfig: runtimeConfig,
		})
	})

	t.Log("Start the download through a public DGD")
	source := &v1beta1.DynamoGraphDeployment{
		Name: "publication-failure", Namespace: env.Namespace(),
		Spec: v1beta1.DynamoGraphDeploymentSpec{Components: []v1beta1.DynamoComponentDeploymentSharedSpec{{
			ComponentName: "lpx", ComponentType: v1beta1.ComponentTypeLPX,
			LPX: &v1beta1.LPXConfig{BuildID: (&url.URL{Scheme: "file", Path: buildDir}).String()},
			Roles: []v1beta1.ComponentRoleSpec{{
				Name: v1beta1.ComponentRoleLPXAgent,
				PodTemplate: &corev1.PodTemplateSpec{Spec: corev1.PodSpec{
					InitContainers: []corev1.Container{{
						Name: consts.RuntimeContainerName, Image: "example/dynamo-sidecar:1.4.0",
						RestartPolicy: new(corev1.ContainerRestartPolicyAlways),
						Args:          []string{"lpx", "--model-path", "$(LPX_MODEL_PATH)/tokenizer"},
						VolumeMounts:  []corev1.VolumeMount{{Name: v1alpha1.ModelStorageVolumeName, MountPath: "/models", ReadOnly: true}},
					}},
					Containers: []corev1.Container{{
						Name: consts.MainContainerName, Image: "example/lpu-runtime:1.4.0",
						VolumeMounts: []corev1.VolumeMount{
							{Name: v1alpha1.ModelStorageVolumeName, MountPath: "/models"},
							{Name: "host-dev", MountPath: "/dev"},
							{Name: "host-sys", MountPath: "/sys"},
							{Name: "hugepages", MountPath: "/dev/hugepages"},
							{Name: "ssh-secret", MountPath: "/ssh-pk", ReadOnly: true},
							{Name: "single-v2-ssh-key", MountPath: "/tmp/dynamo-lpu-ssh"},
						},
					}},
					Volumes: []corev1.Volume{
						{Name: v1alpha1.ModelStorageVolumeName, EmptyDir: &corev1.EmptyDirVolumeSource{}},
						{Name: "host-dev", HostPath: &corev1.HostPathVolumeSource{Path: "/dev"}},
						{Name: "host-sys", HostPath: &corev1.HostPathVolumeSource{Path: "/sys"}},
						{Name: "hugepages", EmptyDir: &corev1.EmptyDirVolumeSource{Medium: corev1.StorageMediumHugePages}},
						{Name: "ssh-secret", Secret: &corev1.SecretVolumeSource{SecretName: "ssh-secret"}},
						{Name: "single-v2-ssh-key", EmptyDir: &corev1.EmptyDirVolumeSource{}},
					},
				}},
			}},
		}}},
	}
	var streams []context.Context
	for _, name := range []string{"slow-a", "slow-b", "slow-c", "slow-d", "slow-e", "slow-f", "slow-g", "slow-h"} {
		slow := source.DeepCopy()
		slow.Name = name
		slow.Spec.Components[0].LPX.BuildID = "gs://bucket/" + name
		require.NoError(t, env.Client().Create(t.Context(), slow))
		select {
		case stream := <-download.started:
			_, hasDeadline := stream.Deadline()
			require.False(t, hasDeadline)
			streams = append(streams, stream)
		case <-time.After(20 * time.Second):
			t.Fatal("ModelExpress download did not start")
		}
	}

	t.Log("Report a file-backed graph's publication failure while all eight streams remain open")
	require.NoError(t, env.Client().Create(t.Context(), source))
	key := client.ObjectKeyFromObject(source)
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		if !assert.NoError(c, env.Client().Get(t.Context(), key, source)) {
			return
		}
		ready := meta.FindStatusCondition(source.Status.Conditions, "Ready")
		if assert.NotNil(c, ready) {
			assert.Contains(c, ready.Message, "exceeded quota: block-lpx-publication")
		}
	}, 20*time.Second, 50*time.Millisecond)

	for _, stream := range streams {
		require.NoError(t, stream.Err())
	}

	t.Log("Cancel only the edited graph when its image changes and the build URL stays the same")
	other := &v1beta1.DynamoGraphDeployment{Name: "slow-b", Namespace: env.Namespace()}
	require.NoError(t, retry.RetryOnConflict(retry.DefaultRetry, func() error {
		if err := env.Client().Get(t.Context(), client.ObjectKeyFromObject(other), other); err != nil {
			return err
		}
		other.Spec.Components[0].ComponentRole(v1beta1.ComponentRoleLPXAgent).PodTemplate.Spec.Containers[0].Image = "example/lpu-runtime:1.4.1"
		return env.Client().Update(t.Context(), other)
	}))
	select {
	case <-streams[1].Done():
	case <-time.After(10 * time.Second):
		t.Fatal("superseded stream did not stop")
	}
	require.NoError(t, streams[0].Err())

	t.Log("Deliver the terminal error to the owning DGD")
	close(download.fail)
	slow := &v1beta1.DynamoGraphDeployment{Name: "slow-a", Namespace: env.Namespace()}
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		if !assert.NoError(c, env.Client().Get(t.Context(), client.ObjectKeyFromObject(slow), slow)) {
			return
		}
		ready := meta.FindStatusCondition(slow.Status.Conditions, "Ready")
		if assert.NotNil(c, ready) {
			assert.Contains(c, ready.Message, "build does not exist")
		}
	}, 20*time.Second, 50*time.Millisecond)

	t.Log("Change LPX intent so the failing child generation is newer than its completed observation")
	require.NoError(t, retry.RetryOnConflict(retry.DefaultRetry, func() error {
		if err := env.Client().Get(t.Context(), key, source); err != nil {
			return err
		}
		source.Spec.Components[0].ComponentRole(v1beta1.ComponentRoleLPXAgent).PodTemplate.Spec.Containers[0].Image = "example/lpu-runtime:1.4.1"
		return env.Client().Update(t.Context(), source)
	}))
	child := &v1alpha1.LPXGraphDeployment{}
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		if !assert.NoError(c, env.Client().Get(t.Context(), key, source)) || !assert.NoError(c, env.Client().Get(t.Context(), key, child)) {
			return
		}
		failed := meta.FindStatusCondition(child.Status.Conditions, "Ready")
		ready := meta.FindStatusCondition(source.Status.Conditions, "Ready")
		if !assert.NotNil(c, failed) || !assert.NotNil(c, ready) {
			return
		}
		assert.Greater(c, child.Generation, child.Status.ObservedGeneration)
		assert.Equal(c, child.Generation, failed.ObservedGeneration)
		assert.Equal(c, metav1.ConditionFalse, failed.Status)
		assert.Len(c, child.Status.Conditions, 1)
		assert.Equal(c, v1alpha1.LPXReadyReasonFailed, failed.Reason)
		assert.Contains(c, failed.Message, "exceeded quota: block-lpx-publication")
		assert.Equal(c, v1beta1.DGDStateFailed, source.Status.State)
		assert.Equal(c, source.Generation, ready.ObservedGeneration)
		assert.Equal(c, metav1.ConditionFalse, ready.Status)
		assert.Equal(c, failed.Reason, ready.Reason)
		assert.Equal(c, failed.Message, ready.Message)
		assert.Nil(c, child.Status.ModelDownload)
	}, 20*time.Second, 50*time.Millisecond)

	t.Log("The rejected publication created neither Grove workloads nor scheduler requests")
	cliques := &grovev1alpha1.PodCliqueSetList{}
	require.NoError(t, env.Client().List(t.Context(), cliques, client.InNamespace(env.Namespace())))
	require.Empty(t, cliques.Items)
	requests := &lpxv1alpha1.LPUPipelineRequestList{}
	require.NoError(t, env.Client().List(t.Context(), requests, client.InNamespace(env.Namespace())))
	require.Empty(t, requests.Items)

	t.Log("Reject invalid placement at admission without changing the source or child revision")
	sourceGeneration, childGeneration := source.Generation, child.Generation
	err = retry.RetryOnConflict(retry.DefaultRetry, func() error {
		if err := env.Client().Get(t.Context(), key, source); err != nil {
			return err
		}
		source.Spec.Components[0].ComponentRole(v1beta1.ComponentRoleLPXAgent).PodTemplate.Spec.NodeName = "manual-placement"
		return env.Client().Update(t.Context(), source)
	})
	require.True(t, apierrors.IsInvalid(err), "%v", err)
	require.ErrorContains(t, err, "spec.components[0].roles[0].podTemplate.spec.nodeName")
	require.ErrorContains(t, err, "LPX owns role addressing and placement")
	require.NoError(t, env.Client().Get(t.Context(), key, source))
	require.NoError(t, env.Client().Get(t.Context(), key, child))
	require.Equal(t, sourceGeneration, source.Generation)
	require.Equal(t, childGeneration, child.Generation)
	require.Empty(t, source.Spec.Components[0].ComponentRole(v1beta1.ComponentRoleLPXAgent).PodTemplate.Spec.NodeName)

	t.Log("Release quota and observe alpha LGD ownership of the published PCS and runtime resources without waiting for scheduling")
	require.NoError(t, env.Client().Delete(t.Context(), quota))
	pcs := &grovev1alpha1.PodCliqueSet{Name: dynamo.PCSNameForLPX(child), Namespace: source.Namespace}
	service := &corev1.Service{Name: pcs.Name + "-serve", Namespace: source.Namespace}
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		if !assert.NoError(c, env.Client().Get(t.Context(), client.ObjectKeyFromObject(pcs), pcs)) {
			return
		}
		for _, resource := range []client.Object{pcs, service} {
			if assert.NoError(c, env.Client().Get(t.Context(), client.ObjectKeyFromObject(resource), resource)) {
				assert.Equal(c, metav1.NewControllerRef(child, v1alpha1.LPXGraphDeploymentGVK), metav1.GetControllerOf(resource))
			}
		}
	}, 20*time.Second, 50*time.Millisecond)
}

func TestLPXGraphDeploymentAPIHandoff(t *testing.T) {
	t.Log("Install the real CRDs in an isolated API server; no runtime controllers or cluster workloads")
	env := operatorenv.New(operatorenv.Options{SetupWebhooks: setupProductionWebhooks}).RunT(t)
	require.True(t, env.Client().Scheme().Recognizes(v1alpha1.LPXGraphDeploymentGVK))
	require.False(t, env.Client().Scheme().Recognizes(v1beta1.GroupVersion.WithKind("LPXGraphDeployment")))
	source := newLPXHandoffSource(t, "node-local-v2-lpu-only")
	source.Namespace, source.UID, source.Generation = env.Namespace(), "", 0
	require.NoError(t, env.Client().Create(t.Context(), source))

	t.Log("Hand off the beta source to one independently observed alpha child with its beta DGD owner")
	handoff := &dgdLPXHandoff{client: env.Client()}
	child, err := handoff.Reconcile(t.Context(), source)
	require.NoError(t, err)
	require.Equal(t, int64(1), child.Generation)
	require.NotEmpty(t, child.UID)
	require.NotEqual(t, source.UID, child.UID)
	require.Equal(t, metav1.NewControllerRef(source, v1beta1.DynamoGraphDeploymentGVK), metav1.GetControllerOf(child))
	revision, err := dynamo.LPXInputRevision(source, child.Annotations[dynamo.LPXRestartAnnotation])
	require.NoError(t, err)
	require.Equal(t, revision, child.Spec.InputRevision)

	t.Log("Persist the pending component projection using the real DGD status schema")
	result := mergeLPXChildStatus(source, child, ReconcileResult{})
	source.Status.Components = result.ComponentStatus
	source.Status.State = result.State
	require.NoError(t, env.Client().Status().Update(t.Context(), source))
	require.Equal(t, v1beta1.ComponentKindPodCliqueScalingGroup, source.Status.Components["lpx"].ComponentKind)
	require.Zero(t, source.Status.Components["lpx"].Replicas)

	t.Log("Persist the child's download payload and project its actionable failure")
	child.Status.ObservedGeneration = child.Generation
	child.Status.ModelDownload = &v1alpha1.ModelDownloadStatus{Builds: []string{"downloaded-build"}}
	child.Status.Conditions = []metav1.Condition{{Type: "Ready", Status: metav1.ConditionFalse, ObservedGeneration: child.Generation,
		LastTransitionTime: metav1.Now(), Reason: v1alpha1.LPXReadyReasonFailed, Message: "Check the namespace quota"}}
	child.Status.Components = map[string]v1alpha1.LPXComponentStatus{
		"lpx": {
			ComponentReplicaStatus: v1beta1.ComponentReplicaStatus{ComponentKind: v1beta1.ComponentKindPodCliqueScalingGroup},
			Conditions:             []metav1.Condition{child.Status.Conditions[0]},
		},
	}
	failureTime := metav1.NewTime(time.Now().Add(-time.Minute).UTC().Truncate(time.Second))
	meta.SetStatusCondition(&child.Status.Conditions, metav1.Condition{
		Type: "SchedulingFailed", Status: metav1.ConditionTrue, ObservedGeneration: child.Generation,
		LastTransitionTime: failureTime, Reason: "LPXSchedulingDeadlineExceeded", Message: "An LPX request exceeded its scheduling deadline",
	})
	require.NoError(t, env.Client().Status().Update(t.Context(), child))
	require.NoError(t, env.Client().Get(t.Context(), client.ObjectKeyFromObject(child), child))
	require.Equal(t, child.Status.Conditions[:1], child.Status.Components["lpx"].Conditions)
	require.Len(t, child.Status.Conditions, 2)
	schedulingFailed := meta.FindStatusCondition(child.Status.Conditions, "SchedulingFailed")
	require.NotNil(t, schedulingFailed)
	require.True(t, failureTime.Equal(&schedulingFailed.LastTransitionTime))
	require.Equal(t, child.Generation, schedulingFailed.ObservedGeneration)
	result = mergeLPXChildStatus(source, child, ReconcileResult{State: v1beta1.DGDStateSuccessful})
	require.Equal(t, v1beta1.DGDStateFailed, result.State)
	require.Equal(t, Reason(child.Status.Conditions[0].Reason), result.Reason)
	require.Equal(t, Message(child.Status.Conditions[0].Message), result.Message)

	t.Log("Ordinary source metadata does not advance the child generation or frozen source identity")
	source.Labels = map[string]string{"unrelated": "metadata"}
	require.NoError(t, env.Client().Update(t.Context(), source))
	unchanged, err := handoff.Reconcile(t.Context(), source)
	require.NoError(t, err)
	require.Equal(t, child.ResourceVersion, unchanged.ResourceVersion)
	require.Equal(t, child.Annotations, unchanged.Annotations)
	result = mergeLPXChildStatus(source, unchanged, ReconcileResult{State: v1beta1.DGDStateSuccessful})
	require.Equal(t, v1beta1.DGDStateFailed, result.State)

	t.Log("An LPX template edit advances the real child generation and invalidates the old observation")
	source.GetComponentByName("lpx").ComponentRole(v1beta1.ComponentRoleLPXAgent).PodTemplate.Spec.Containers[0].Image = "lpu-runtime:next"
	require.NoError(t, env.Client().Update(t.Context(), source))
	updated, err := handoff.Reconcile(t.Context(), source)
	require.NoError(t, err)
	require.Equal(t, child.Generation+1, updated.Generation)
	require.NotEqual(t, child.Spec.InputRevision, updated.Spec.InputRevision)
	revision, err = dynamo.LPXInputRevision(source, updated.Annotations[dynamo.LPXRestartAnnotation])
	require.NoError(t, err)
	require.Equal(t, revision, updated.Spec.InputRevision)
	require.Equal(t, child.Status.ObservedGeneration, updated.Status.ObservedGeneration)
	result = mergeLPXChildStatus(source, updated, ReconcileResult{State: v1beta1.DGDStateSuccessful})
	require.Equal(t, v1beta1.DGDStatePending, result.State)
	require.Equal(t, Reason("LPXChildPending"), result.Reason)

	t.Log("Reject malformed revision hashes in the API server")
	invalid := updated.DeepCopy()
	invalid.Spec.InputRevision = "unversioned"
	require.True(t, apierrors.IsInvalid(env.Client().Update(t.Context(), invalid)))

	t.Log("The status subresource retains child observations without rewriting source DGD status")
	updated.Status.ObservedGeneration = updated.Generation
	updated.Status.Conditions[0].ObservedGeneration = updated.Generation
	require.NoError(t, env.Client().Status().Update(t.Context(), updated))
	stored := &v1alpha1.LPXGraphDeployment{}
	require.NoError(t, env.Client().Get(t.Context(), client.ObjectKeyFromObject(updated), stored))
	require.Equal(t, updated.Status, stored.Status)
	result = mergeLPXChildStatus(source, stored, ReconcileResult{State: v1beta1.DGDStateSuccessful})
	require.Equal(t, v1beta1.DGDStateFailed, result.State)
	storedSource := &v1beta1.DynamoGraphDeployment{}
	require.NoError(t, env.Client().Get(t.Context(), client.ObjectKeyFromObject(source), storedSource))
	require.Equal(t, source.Status, storedSource.Status)
}
