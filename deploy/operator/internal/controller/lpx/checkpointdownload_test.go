/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package lpx

import (
	"context"
	"errors"
	"net/url"
	"os"
	"path/filepath"
	"testing"
	"testing/synctest"
	"time"

	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1alpha1"
	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo/lpx"
	commoncapnpv1 "github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo/lpx/manifest/common/v1"
	deploymentcapnpv1 "github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo/lpx/manifest/deployment/v1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo/lpx/manifest/testfixture"
	grovev1alpha1 "github.com/ai-dynamo/grove/operator/api/core/v1alpha1"
	"github.com/stretchr/testify/require"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/meta"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/client"
)

const (
	checkpointTestModel    = "openai/gpt-oss-20b"
	checkpointTestRevision = "6cee5e81ee83917806bbde320786a8fb61efebee"
	checkpointTestKey      = checkpointTestModel + "@" + checkpointTestRevision
	checkpointTestOtherKey = "openai/gpt-oss-120b@0000000000000000000000000000000000000000"

	checkpointTestModelExpressURL = "http://modelexpress.dynamo-system.svc.cluster.local:8001"
)

func TestLPXBuildExpiresDuringCheckpointDiscovery(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		child, dgd, base := newLPXCheckpointTestDGD(t, lpx.PipelineHybrid)
		registry := &fakeModelDownloadRegistry{ModelRegistry: base, ready: map[string]bool{modelDownloadTestBuildID: true, checkpointTestKey: true}, buildURL: &url.URL{Scheme: "gs", Host: "bucket", Path: "/model/build"}}
		r := newLPXCheckpointTestReconciler(t, registry, child, dgd)
		r.beginObservation(child)
		_, _, err := r.prepareWorkloads(t.Context(), child, dgd, true)
		require.NoError(t, err)
		processDownloads(t, r.downloads)
		time.Sleep(24*time.Hour - time.Second)
		registry.beforeAcquire = func(context.Context) {
			time.Sleep(2 * time.Second)
			r.downloads.process(t.Context(), checkpointTestKey)
		}
		_, progress, err := r.prepareWorkloads(t.Context(), child, dgd, false)
		require.NoError(t, err)
		require.True(t, progress.waiting)
		require.True(t, progress.retry)
	})
}

func TestHybridCheckpointDownloadGatesRendering(t *testing.T) {
	t.Log("Deploy a hybrid build whose deployment contract names a checkpoint that is still downloading")
	child, dgd, baseRegistry := newLPXCheckpointTestDGD(t, lpx.PipelineHybrid)
	registry := &fakeModelDownloadRegistry{ModelRegistry: baseRegistry}
	reconciler := newLPXCheckpointTestReconciler(t, registry, child, dgd)

	t.Log("Hold the workload and name the pending checkpoint in the Ready condition")
	result := reconcileAndReload(t, reconciler, child)
	require.Equal(t, modelDownloadRequeueAfter, result.RequeueAfter)
	require.Empty(t, registry.checkpointCalls)
	ready := meta.FindStatusCondition(child.Status.Conditions, v1alpha1.LPXReadyCondition)
	require.NotNil(t, ready)
	require.Equal(t, metav1.ConditionFalse, ready.Status)
	require.Equal(t, checkpointDownloadPendingMessage+": "+checkpointTestKey, ready.Message)
	require.NotNil(t, child.Status.CheckpointDownload)
	require.Empty(t, child.Status.CheckpointDownload.Checkpoints)
	sets := &grovev1alpha1.PodCliqueSetList{}
	require.NoError(t, reconciler.List(t.Context(), sets))
	require.Empty(t, sets.Items)

	t.Log("Render the workload with the checkpoint snapshot once Model Express completes it")
	registry.ready = map[string]bool{checkpointTestKey: true}
	processDownloads(t, reconciler.downloads)
	reconcileAndReload(t, reconciler, child)
	require.Equal(t, []string{checkpointTestKey}, child.Status.CheckpointDownload.Checkpoints)
	require.NotNil(t, child.Status.CheckpointDownload.LastCheckedAt)
	require.NoError(t, reconciler.List(t.Context(), sets))
	require.Len(t, sets.Items, 1)
	require.Equal(t, []string{"/models/models--openai--gpt-oss-20b/snapshots/" + checkpointTestRevision}, renderedWeightsPaths(sets.Items[0]))
}

func TestLPUOnlyBuildIgnoresItsCheckpoint(t *testing.T) {
	t.Log("Deploy an LPU-only build whose deployment contract names a checkpoint")
	child, dgd, baseRegistry := newLPXCheckpointTestDGD(t, lpx.PipelineSingle)
	registry := &fakeModelDownloadRegistry{ModelRegistry: baseRegistry}
	reconciler := newLPXCheckpointTestReconciler(t, registry, child, dgd)

	t.Log("Render without a download because no Cyborg conductor reads the checkpoint")
	_, err := reconciler.Reconcile(t.Context(), ctrl.Request{NamespacedName: client.ObjectKeyFromObject(child)})
	require.NoError(t, err)
	require.Empty(t, registry.checkpointCalls)
	sets := &grovev1alpha1.PodCliqueSetList{}
	require.NoError(t, reconciler.List(t.Context(), sets))
	require.Len(t, sets.Items, 1)
	require.Empty(t, renderedWeightsPaths(sets.Items[0]))
}

func (r *fakeModelDownloadRegistry) EnsureCheckpointDownloaded(ctx context.Context, checkpoint *lpx.Checkpoint) (bool, error) {
	key := checkpoint.Key()
	r.checkpointCalls = append(r.checkpointCalls, key)

	return r.ready[key], r.err[key]
}

func TestAdoptBuildCheckpoints(t *testing.T) {
	const modelExpressURL = checkpointTestModelExpressURL
	for _, test := range []struct {
		name            string
		modelExpressURL string
		observed        int64
		recorded        bool
		want            bool
	}{
		{name: "no Model Express ignores build checkpoints", observed: 1},
		{name: "new input adopts build checkpoints", modelExpressURL: modelExpressURL, observed: 1, want: true},
		{name: "operator upgrade leaves a running deployment alone", modelExpressURL: modelExpressURL, observed: 2},
		{name: "recorded adoption persists", modelExpressURL: modelExpressURL, observed: 2, recorded: true, want: true},
	} {
		t.Run(test.name, func(t *testing.T) {
			t.Log("Observe a deployment at generation 2")
			deployment := &v1alpha1.LPXGraphDeployment{Generation: 2}
			deployment.Status.ObservedGeneration = test.observed
			if test.recorded {
				deployment.Status.CheckpointDownload = &v1alpha1.CheckpointDownloadStatus{}
			}

			t.Log("Adopt build checkpoints only with Model Express, for new input or an existing record")
			markBuildCheckpointAdoption(test.modelExpressURL, deployment)
			require.Equal(t, test.want, adoptBuildCheckpoints(test.modelExpressURL, deployment))
		})
	}
}

func TestBuildCheckpointAdoptionSurvivesPendingBuildDownload(t *testing.T) {
	const modelExpressURL = checkpointTestModelExpressURL

	t.Log("Record adoption when a new deployment is first reconciled")
	deployment := &v1alpha1.LPXGraphDeployment{Generation: 1}
	markBuildCheckpointAdoption(modelExpressURL, deployment)

	t.Log("A reconcile that waits for the build download still observes the generation")
	deployment.Status.ObservedGeneration = deployment.Generation

	t.Log("Render after the build download with the build checkpoint adopted")
	markBuildCheckpointAdoption(modelExpressURL, deployment)
	require.True(t, adoptBuildCheckpoints(modelExpressURL, deployment))

}

func TestPendingCheckpointKeepsReleasingAgentPods(t *testing.T) {
	t.Log("Publish a hybrid workload whose checkpoint is not downloaded")
	ctx := t.Context()
	child, dgd, baseRegistry := newLPXCheckpointTestDGD(t, lpx.PipelineHybrid)
	registry := &fakeModelDownloadRegistry{ModelRegistry: baseRegistry}
	r := newLPXCheckpointTestReconciler(t, registry, child, dgd)
	selected := resolveLPXTestWorkload(t, r, ctx, child, dgd)
	objects := lpxMaterializedObjects(t, r, child, dgd, selected)
	createLPXTestObjects(t, ctx, r.Client, objects...)
	publishSelectedLPXForTest(t, ctx, r, child, selected)

	t.Log("Journal one Agent Pod for release")
	pod, _ := journalLPXTestAgent(t, r, child, selected, objects, 0)
	sibling := pod.DeepCopy()
	sibling.ResourceVersion = ""
	sibling.Name, sibling.UID = "sibling", "sibling-uid"
	require.NoError(t, r.Create(ctx, sibling))

	t.Log("Release the journaled Pod once while the checkpoint holds forward publication")
	result, err := r.Reconcile(ctx, ctrl.Request{NamespacedName: client.ObjectKeyFromObject(child)})
	require.NoError(t, err)
	require.Equal(t, modelDownloadRequeueAfter, result.RequeueAfter)
	require.Empty(t, registry.checkpointCalls)
	require.True(t, apierrors.IsNotFound(r.Get(ctx, client.ObjectKeyFromObject(pod), &corev1.Pod{})))
	require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(sibling), &corev1.Pod{}))
}

func TestCheckpointOwnershipAcrossBuildChanges(t *testing.T) {
	root := t.TempDir()
	for _, build := range []string{"first", "second"} {
		writeLPXCheckpointTestBuild(t, root, build, lpx.PipelineHybrid, checkpointTestModel, checkpointTestRevision)
	}
	t.Run("unrelated successor beside cold build", func(t *testing.T) {
		writeLPXCheckpointTestBuild(t, root, "next", lpx.PipelineHybrid, "openai/gpt-oss-120b", "0000000000000000000000000000000000000000")
		dgd := loadTestDGD(t, lpx.PipelineHybrid, filepath.Join(root, "first"))
		sibling := dgd.Spec.Components[0].DeepCopy()
		sibling.ComponentName = "other"
		dgd.Spec.Components = append(dgd.Spec.Components, *sibling)
		child := newLPXTestDeployment(t, dgd)
		r := newLPXCheckpointTestReconciler(t, newModelDownloadRegistry(t), child, dgd)
		r.beginObservation(child)
		_, _, err := r.prepareWorkloads(t.Context(), child, dgd, true)
		require.NoError(t, err)
		require.Contains(t, r.downloads.jobs, checkpointTestKey)
		dgd.Spec.Components[0].LPX.BuildID = filepath.Join(root, "next")
		dgd.Spec.Components[1].LPX.BuildID = modelDownloadTestBuildID
		_, progress, err := r.prepareWorkloads(t.Context(), child, dgd, false)
		require.NoError(t, err)
		require.True(t, progress.waiting)
		require.NotContains(t, r.downloads.jobs, checkpointTestKey)
		require.NotContains(t, r.downloads.jobs, checkpointTestOtherKey)
	})
	t.Run("removed hybrid runtime", func(t *testing.T) {
		dgd := loadTestDGD(t, lpx.PipelineHybrid, filepath.Join(root, "first"))
		child := newLPXTestDeployment(t, dgd)
		r := newLPXCheckpointTestReconciler(t, newModelDownloadRegistry(t), child, dgd)
		r.beginObservation(child)
		_, _, err := r.prepareWorkloads(t.Context(), child, dgd, true)
		require.NoError(t, err)
		require.Contains(t, r.downloads.jobs, checkpointTestKey)
		dgd.Spec.Components[0].ComponentRole(v1beta1.ComponentRoleLPXConductor).PodTemplate.Spec.InitContainers = nil
		for range 2 {
			_, _, err = r.prepareWorkloads(t.Context(), child, dgd, true)
			require.ErrorContains(t, err, "onductor")
			require.Empty(t, r.downloads.jobs)
			dgd.Spec.Components[0] = loadTestDGD(t, lpx.PipelineSingle, filepath.Join(root, "first")).Spec.Components[0]
		}
	})
	for _, tc := range []struct {
		name      string
		exhausted bool
	}{
		{"confirmed", false}, {"exhausted", true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dgd := loadTestDGD(t, lpx.PipelineHybrid, filepath.Join(root, "first"))
			sibling := dgd.Spec.Components[0].DeepCopy()
			sibling.ComponentName = "a"
			if tc.exhausted {
				sibling.ComponentName = "z"
			}
			dgd.Spec.Components = append(dgd.Spec.Components, *sibling)
			child := newLPXTestDeployment(t, dgd)
			registry := newModelDownloadRegistry(t)
			registry.ready = map[string]bool{checkpointTestKey: true}
			r := newLPXCheckpointTestReconciler(t, registry, child, dgd)
			r.beginObservation(child)
			_, _, err := r.prepareWorkloads(t.Context(), child, dgd, true)
			require.NoError(t, err)
			if tc.exhausted {
				registry.err = map[string]error{checkpointTestKey: errors.New("offline")}
				exhaustDownload(t, r.downloads, checkpointTestKey)
			} else {
				processDownloads(t, r.downloads)
			}
			pin := r.downloads.jobs[checkpointTestKey]
			dgd.Spec.Components[0].LPX.BuildID = filepath.Join(root, "second")
			dgd.Spec.Components[1].LPX.BuildID = modelDownloadTestBuildID
			registry.acquired = nil
			resolved, waiting, err := r.prepareWorkloads(t.Context(), child, dgd, false)
			require.Equal(t, []string{filepath.Join(root, "second")}, registry.acquired)
			require.NoError(t, err)
			require.Nil(t, resolved)
			require.True(t, waiting.waiting)
			require.Same(t, pin, r.downloads.jobs[checkpointTestKey])
			dgd.Spec.Components[1].LPX.BuildID = "relative-without-registry"
			dgd.Spec.Components[0].LPX.BuildID = filepath.Join(root, "first")
			conductor := dgd.Spec.Components[0].ComponentRole(v1beta1.ComponentRoleLPXConductor)
			prior := conductor.PodTemplate.DeepCopy()
			pod := &conductor.PodTemplate.Spec
			pod.ResourceClaims = []corev1.PodResourceClaim{{Name: "gpu", ResourceClaimName: new("missing")}}
			pod.Containers[0].Resources = corev1.ResourceRequirements{Claims: []corev1.ResourceClaim{{Name: "gpu"}}}
			attempts := pin.failures
			_, _, err = r.prepareWorkloads(t.Context(), child, dgd, true)
			require.ErrorContains(t, err, "failed to get ResourceClaim")
			require.Same(t, pin, r.downloads.jobs[checkpointTestKey])
			require.Equal(t, attempts, pin.failures)
			conductor.PodTemplate = prior
			dgd.Spec.Components[0].ComponentRole(v1beta1.ComponentRoleLPXAgent).Replicas = new(int32(50))
			_, _, err = r.prepareWorkloads(t.Context(), child, dgd, true)
			require.Error(t, err)
			require.Same(t, pin, r.downloads.jobs[checkpointTestKey])
			dgd.Spec.Components[0].ComponentRole(v1beta1.ComponentRoleLPXAgent).Replicas = nil
			dgd.Spec.Components[1].LPX.BuildID = filepath.Join(root, "unreadable")
			resolved, _, err = r.prepareWorkloads(t.Context(), child, dgd, true)
			require.ErrorIs(t, err, lpx.ErrBuildSnapshotAcquisition)
			require.Len(t, resolved, 1)
			require.Same(t, pin, r.downloads.jobs[checkpointTestKey])
			dgd.Spec.Components[1].LPX.BuildID = filepath.Join(root, "first")
			_, progress, err := r.prepareWorkloads(t.Context(), child, dgd, true)
			require.NoError(t, err)
			require.Equal(t, tc.exhausted, progress.waiting)
			if !tc.exhausted {
				require.Equal(t, []string{checkpointTestKey}, child.Status.CheckpointDownload.Checkpoints)
			}
			require.False(t, progress.retry)

			t.Log("A replacement owner cannot inherit a checkpoint through an unreadable manifest")
			registry.ModelRegistry = &snapshotFailureRegistry{ModelRegistry: registry.ModelRegistry, err: errors.New("manifest offline")}
			_, _, err = r.prepareWorkloads(t.Context(), child, dgd, true)
			require.ErrorContains(t, err, "manifest offline")
			require.Contains(t, r.downloads.jobs, checkpointTestKey)
			if !tc.exhausted {
				agent := dgd.Spec.Components[1].ComponentRole(v1beta1.ComponentRoleLPXAgent)
				agent.PodTemplate.Spec.InitContainers = nil
				dgd.Spec.Components[1].Roles = []v1beta1.ComponentRoleSpec{*agent}
				checked := false
				registry.beforeAcquire = func(context.Context) {
					checked = true
					require.NotContains(t, r.downloads.jobs, checkpointTestKey)
				}
				_, _, err = r.prepareWorkloads(t.Context(), child, dgd, true)
				require.Error(t, err)
				require.True(t, checked)
				return
			}
			dgd = dgd.DeepCopy()
			dgd.UID = "replacement"
			_, _, err = r.prepareWorkloads(t.Context(), child, dgd, true)
			require.ErrorContains(t, err, "manifest offline")
			require.NotContains(t, r.downloads.jobs, checkpointTestKey)
		})
	}
}

func TestCheckpointBuildURLAliases(t *testing.T) {
	root := t.TempDir()
	writeLPXCheckpointTestBuild(t, root, "model", lpx.PipelineHybrid, checkpointTestModel, checkpointTestRevision)
	source, err := lpx.NewModelRegistry(root, nil)
	require.NoError(t, err)
	absolute, err := source.BuildURL("model")
	require.NoError(t, err)
	dgd := loadTestDGD(t, lpx.PipelineHybrid, "model")
	other := dgd.Spec.Components[0].DeepCopy()
	other.ComponentName = "a"
	dgd.Spec.Components = append(dgd.Spec.Components, *other)
	child := newLPXTestDeployment(t, dgd)
	registry := &fakeModelDownloadRegistry{ModelRegistry: source}
	r := newLPXCheckpointTestReconciler(t, registry, child, dgd)
	r.beginObservation(child)
	var pin *download
	for _, ids := range [][2]string{{"model", "./model"}, {"model", absolute.String()}, {absolute.String(), "model"}, {"model", "./model"}} {
		dgd.Spec.Components[0].LPX.BuildID, dgd.Spec.Components[1].LPX.BuildID = ids[0], ids[1]
		registry.acquired = nil
		_, _, err := r.prepareWorkloads(t.Context(), child, dgd, true)
		if ids[0] == absolute.String() || ids[1] == absolute.String() {
			require.ErrorContains(t, err, "must be relative")
		} else {
			require.NoError(t, err)
		}
		require.Len(t, registry.acquired, 1)
		require.NotEqual(t, absolute.String(), registry.acquired[0])
		if pin == nil {
			pin = r.downloads.jobs[checkpointTestKey]
			require.NotNil(t, pin)
		}
		require.Same(t, pin, r.downloads.jobs[checkpointTestKey])
	}
	dgd.Spec.Components = dgd.Spec.Components[:1]
	registry.ready = map[string]bool{checkpointTestKey: true}
	processDownloads(t, r.downloads)
	completed := pin.completed
	require.False(t, completed.IsZero())
	registry.ModelRegistry = &snapshotFailureRegistry{ModelRegistry: source, err: errors.New("manifest offline")}
	for _, id := range []string{"model", "./model"} {
		dgd.Spec.Components[0].LPX.BuildID = id
		_, _, err = r.prepareWorkloads(t.Context(), child, dgd, true)
		require.ErrorContains(t, err, "manifest offline")
		require.Same(t, pin, r.downloads.jobs[checkpointTestKey])
		require.Equal(t, completed, pin.completed)
	}
}

func TestPartialCheckpointDiscovery(t *testing.T) {
	root := t.TempDir()
	for _, id := range []string{"first", "second"} {
		writeLPXCheckpointTestBuild(t, root, id, lpx.PipelineHybrid, checkpointTestModel, checkpointTestRevision)
	}
	writeLPXCheckpointTestBuild(t, root, "next", lpx.PipelineHybrid, "openai/gpt-oss-120b", "0000000000000000000000000000000000000000")
	for _, name := range []string{"a", "z"} {
		t.Run(name, func(t *testing.T) {
			dgd := loadTestDGD(t, lpx.PipelineHybrid, filepath.Join(root, "first"))
			other := dgd.Spec.Components[0].DeepCopy()
			other.ComponentName = name
			other.LPX.BuildID = filepath.Join(root, "second")
			dgd.Spec.Components = append(dgd.Spec.Components, *other)
			child := newLPXTestDeployment(t, dgd)
			registry := newModelDownloadRegistry(t)
			registry.ready = map[string]bool{checkpointTestKey: true, checkpointTestOtherKey: true}
			r := newLPXCheckpointTestReconciler(t, registry, child, dgd)
			r.beginObservation(child)
			_, _, err := r.prepareWorkloads(t.Context(), child, dgd, true)
			require.NoError(t, err)
			processDownloads(t, r.downloads)
			pin := r.downloads.jobs[checkpointTestKey]
			pin.completed = time.Now().Add(-time.Hour).Truncate(time.Second)
			registry.ModelRegistry = &snapshotFailureRegistry{ModelRegistry: registry.ModelRegistry, id: other.LPX.BuildID, err: errors.New("manifest offline")}
			dgd.Spec.Components[0].LPX.BuildID = filepath.Join(root, "next")
			for pass := range 2 {
				_, _, err = r.prepareWorkloads(t.Context(), child, dgd, true)
				require.ErrorContains(t, err, "manifest offline")
				if pass == 0 {
					require.Equal(t, []string{checkpointTestKey}, child.Status.CheckpointDownload.Checkpoints)
					require.Equal(t, pin.completed, child.Status.CheckpointDownload.LastCheckedAt.Time)
				}
				processDownloads(t, r.downloads)
			}
			require.Same(t, pin, r.downloads.jobs[checkpointTestKey])
			status := child.Status.CheckpointDownload
			require.Equal(t, []string{checkpointTestOtherKey, checkpointTestKey}, status.Checkpoints)
			require.Equal(t, pin.completed, status.LastCheckedAt.Time)
			otherPin := r.downloads.jobs[checkpointTestOtherKey]
			otherPin.completed = pin.completed.Add(-time.Hour)
			offline := registry.ModelRegistry
			for _, source := range []lpx.ModelRegistry{offline, offline.(*snapshotFailureRegistry).ModelRegistry} {
				registry.ModelRegistry = source
				_, _, err = r.prepareWorkloads(t.Context(), child, dgd, true)
				if source == offline {
					require.ErrorIs(t, err, lpx.ErrBuildSnapshotAcquisition)
				} else {
					require.NoError(t, err)
				}
				require.Equal(t, otherPin.completed, child.Status.CheckpointDownload.LastCheckedAt.Time)
			}
			registry.ModelRegistry = offline
			pin.completed = time.Now().Add(-modelDownloadRefreshInterval - time.Minute)
			_, _, err = r.prepareWorkloads(t.Context(), child, dgd, true)
			require.ErrorIs(t, err, lpx.ErrBuildSnapshotAcquisition)
			require.Equal(t, []string{checkpointTestOtherKey}, child.Status.CheckpointDownload.Checkpoints)
			require.Same(t, pin, r.downloads.jobs[checkpointTestKey])
			dgd.Spec.Components[1].LPX.BuildID = filepath.Join(root, "unavailable")
			_, _, err = r.prepareWorkloads(t.Context(), child, dgd, true)
			require.ErrorIs(t, err, lpx.ErrBuildSnapshotAcquisition)
			require.NotContains(t, r.downloads.jobs, checkpointTestKey)
			require.Equal(t, []string{checkpointTestOtherKey}, child.Status.CheckpointDownload.Checkpoints)
		})
	}
}

func TestPendingCheckpointHoldsReplacement(t *testing.T) {
	t.Log("Publish one hybrid workload whose checkpoint is downloaded")
	ctx := t.Context()
	root := t.TempDir()
	writeLPXCheckpointTestBuild(t, root, "first", lpx.PipelineHybrid, checkpointTestModel, checkpointTestRevision)
	writeLPXCheckpointTestBuild(t, root, "second", lpx.PipelineHybrid, "openai/gpt-oss-120b", "0000000000000000000000000000000000000000")
	dgd := loadTestDGD(t, lpx.PipelineHybrid, filepath.Join(root, "first"))
	dgd.Spec.Components[0].Replicas = new(int32(2))
	child := newLPXTestDeployment(t, dgd)
	registry := newModelDownloadRegistry(t)
	registry.ready = map[string]bool{checkpointTestKey: true}
	r := newLPXCheckpointTestReconciler(t, registry, child, dgd)
	selected := resolveLPXTestWorkload(t, r, ctx, child, dgd)
	objects := lpxMaterializedObjects(t, r, child, dgd, selected)
	markLPXTestObjectsReady(objects)
	createLPXTestObjects(t, ctx, r.Client, objects...)
	before := findLPXTestPodCliqueSet(t, objects)
	publishBoundLPXForTest(t, r, child, selected, before)
	reconcileAndReload(t, r, child)
	processDownloads(t, r.downloads)
	reconcileAndReload(t, r, child)
	require.True(t, meta.IsStatusConditionTrue(child.Status.Conditions, v1alpha1.LPXReadyCondition))
	require.Equal(t, []string{checkpointTestKey}, child.Status.CheckpointDownload.Checkpoints)
	require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(before), before))

	t.Log("Replace the build under the same component name")
	dgd.Spec.Components[0].LPX.BuildID = modelDownloadTestBuildID
	updateTestDGD(t, r, child, dgd)
	registry.checkpointCalls = nil

	t.Log("Hold the replacement during a cold manifest read")
	reconcileAndReload(t, r, child)
	processDownloads(t, r.downloads)
	require.Equal(t, []string{modelDownloadTestBuildID}, registry.calls)

	require.Equal(t, child.Generation, child.Status.ObservedGeneration)
	require.Equal(t, v1alpha1.LPXReadyReasonPending, meta.FindStatusCondition(child.Status.Conditions, v1alpha1.LPXReadyCondition).Reason)
	require.NotEmpty(t, child.Status.Components[dgd.Spec.Components[0].ComponentName].ComponentNames)
	dgd.Spec.Components[0].LPX.BuildID = filepath.Join(root, "second")
	dgd.Spec.Components[0].LPX.Experimental = &v1beta1.LPXExperimentalSpec{LocalPartitions: &v1beta1.LPXLocalPartitions{Mode: v1beta1.LPXLocalPartitionsModeAll}}
	updateTestDGD(t, r, child, dgd)

	t.Log("Hold the existing PodCliqueSet until the replacement checkpoint is confirmed")
	result := reconcileAndReload(t, r, child)
	require.Equal(t, v1alpha1.LPXReadyReasonPending, meta.FindStatusCondition(child.Status.Components["lpx"].Conditions, v1alpha1.LPXReadyCondition).Reason)
	require.Equal(t, new(int32(2)), child.Status.Components["lpx"].AvailableReplicas)
	require.Equal(t, v1alpha1.LPXReadyReasonPending, meta.FindStatusCondition(child.Status.Conditions, v1alpha1.LPXReadyCondition).Reason)
	require.Equal(t, modelDownloadRequeueAfter, result.RequeueAfter)
	processDownloads(t, r.downloads)
	require.Equal(t, []string{checkpointTestOtherKey}, registry.checkpointCalls)
	live := &grovev1alpha1.PodCliqueSet{}
	require.NoError(t, r.Get(ctx, client.ObjectKeyFromObject(before), live))
	require.True(t, live.DeletionTimestamp.IsZero())
	require.Equal(t, before.Spec.Template, live.Spec.Template)
}

func TestPendingCheckpointReusesConfirmedCheckpoints(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		t.Log("Deploy two hybrid workloads whose builds name different checkpoints")
		const otherBuildID = "build-v1-other"
		root := t.TempDir()
		writeLPXCheckpointTestBuild(t, root, "build-v1", lpx.PipelineHybrid, checkpointTestModel, checkpointTestRevision)
		writeLPXCheckpointTestBuild(t, root, otherBuildID, lpx.PipelineHybrid, "openai/gpt-oss-120b", "0000000000000000000000000000000000000000")
		baseRegistry, err := lpx.NewModelRegistry((&url.URL{Scheme: lpx.BuildSchemeFile, Path: root}).String(), nil)
		require.NoError(t, err)
		dgd := loadTestDGD(t, lpx.PipelineHybrid, "build-v1")
		second := dgd.Spec.Components[0].DeepCopy()
		second.ComponentName = "second"
		second.LPX.BuildID = otherBuildID
		dgd.Spec.Components = append(dgd.Spec.Components, *second)
		child := newLPXTestDeployment(t, dgd)
		registry := &fakeModelDownloadRegistry{ModelRegistry: baseRegistry, ready: map[string]bool{checkpointTestKey: true}}
		reconciler := newLPXCheckpointTestReconciler(t, registry, child, dgd)

		_, err = reconciler.Reconcile(t.Context(), ctrl.Request{NamespacedName: client.ObjectKeyFromObject(child)})
		require.NoError(t, err)
		processDownloads(t, reconciler.downloads)
		require.Equal(t, []string{checkpointTestOtherKey, checkpointTestKey}, registry.checkpointCalls)
		t.Log("Record the confirmed checkpoint and its confirmation time while the other downloads")
		result := reconcileAndReload(t, reconciler, child)
		require.Equal(t, modelDownloadRequeueAfter, result.RequeueAfter)
		require.Equal(t, []string{checkpointTestKey}, child.Status.CheckpointDownload.Checkpoints)
		confirmedAt := child.Status.CheckpointDownload.LastCheckedAt
		require.NotNil(t, confirmedAt)

		t.Log("Check only the pending checkpoint on the next pass and keep the original confirmation time")
		registry.checkpointCalls = nil
		time.Sleep(modelDownloadRequeueAfter)
		synctest.Wait()
		processDownloads(t, reconciler.downloads)
		require.Equal(t, []string{checkpointTestOtherKey}, registry.checkpointCalls)
		reconcileAndReload(t, reconciler, child)
		require.True(t, confirmedAt.Equal(child.Status.CheckpointDownload.LastCheckedAt))
	})
}

// newLPXCheckpointTestDGD returns a deployment of a deployment.v1 build that
// names the test checkpoint. The hybrid build adds a CUDA partition.
func newLPXCheckpointTestDGD(
	t *testing.T,
	pipeline lpx.Pipeline,
) (*v1alpha1.LPXGraphDeployment, *v1beta1.DynamoGraphDeployment, lpx.ModelRegistry) {
	t.Helper()
	const buildID = "build-v1"
	root := t.TempDir()
	writeLPXCheckpointTestBuild(t, root, buildID, pipeline, checkpointTestModel, checkpointTestRevision)
	registry, err := lpx.NewModelRegistry((&url.URL{Scheme: lpx.BuildSchemeFile, Path: root}).String(), nil)
	require.NoError(t, err)

	dgd := loadTestDGD(t, pipeline, buildID)
	return newLPXTestDeployment(t, dgd), dgd, registry
}

func writeLPXCheckpointTestBuild(
	t *testing.T,
	root, buildID string,
	pipeline lpx.Pipeline,
	model, revision string,
) {
	t.Helper()
	partitions := []testfixture.Partition{
		{ID: 7, DeviceType: commoncapnpv1.DeviceType_lpu, Architecture: deploymentcapnpv1.LpuArchitecture_lp20, DevicesPerNode: 8},
		{ID: 8, DeviceType: commoncapnpv1.DeviceType_lpu, Architecture: deploymentcapnpv1.LpuArchitecture_lp20, DevicesPerNode: 8},
	}
	if pipeline == lpx.PipelineHybrid {
		partitions = append(partitions, testfixture.Partition{ID: 2, DeviceType: commoncapnpv1.DeviceType_cuda})
	}
	deployment := testfixture.NewDeployment(t, partitions, connectedXTUnits(2, 7, 8), 1, 1)
	checkpoint, err := deployment.NewCheckpoint()
	require.NoError(t, err)
	checkpoint.SetProvider(deploymentcapnpv1.CheckpointProvider_huggingface)
	require.NoError(t, checkpoint.SetModel(model))
	require.NoError(t, checkpoint.SetRevision(revision))

	t.Log("Publish the build in the file registry")
	payload, err := deployment.Message().Marshal()
	require.NoError(t, err)
	require.NoError(t, os.Mkdir(filepath.Join(root, buildID), 0o700))
	require.NoError(t, os.WriteFile(filepath.Join(root, buildID, "deployment.v1.capnp.bin"), payload, 0o600))
}

func newLPXCheckpointTestReconciler(
	t *testing.T,
	registry lpx.ModelRegistry,
	deployment *v1alpha1.LPXGraphDeployment,
	dgd *v1beta1.DynamoGraphDeployment,
) *graphReconciler {
	t.Helper()
	reconciler := newLPXTestReconciler(t, registry, deployment, dgd)
	reconciler.config.Infrastructure.ModelExpressURL = checkpointTestModelExpressURL
	return reconciler
}

func renderedWeightsPaths(set grovev1alpha1.PodCliqueSet) []string {
	var paths []string
	for _, clique := range set.Spec.Template.Cliques {
		for _, container := range clique.Spec.PodSpec.Containers {
			for _, variable := range container.Env {
				if variable.Name == "CYBORG_WEIGHTS_PATH" {
					paths = append(paths, variable.Value)
				}
			}
		}
	}
	return paths
}
