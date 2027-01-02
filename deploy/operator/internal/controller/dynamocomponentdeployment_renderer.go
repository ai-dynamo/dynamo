/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
	"fmt"
	"maps"
	"sync"

	"emperror.dev/errors"
	configv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/config/v1alpha1"
	nvidiacomv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1alpha1"
	nvidiacomv1beta1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/checkpoint"
	commonconsts "github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	componentdeployment "github.com/ai-dynamo/dynamo/deploy/operator/internal/controller/component"
	leaderworkerset "github.com/ai-dynamo/dynamo/deploy/operator/internal/controller/leaderworkerset"
	commonController "github.com/ai-dynamo/dynamo/deploy/operator/internal/controller_common"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/features"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/features/compatibility"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/gms"
	appsv1 "k8s.io/api/apps/v1"
	corev1 "k8s.io/api/core/v1"
	k8serrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/types"
	"sigs.k8s.io/controller-runtime/pkg/client"
	leaderworkersetv1 "sigs.k8s.io/lws/api/leaderworkerset/v1"
)

const dcdWorkloadRoleLabel = "role"

// dcdWorkloadRenderer contains the dependencies required to render the
// workload-facing resources of a DynamoComponentDeployment. It deliberately
// does not own reconciliation, watches, finalizers, or status.
//
// Keeping this concrete and package-private establishes a reusable rendering
// boundary without committing to a public provider framework. Composite
// workload programs can reuse this unit without constructing a
// DynamoComponentDeploymentReconciler.
type dcdWorkloadRenderer struct {
	reader                client.Reader
	config                *configv1alpha1.OperatorConfiguration
	runtimeConfig         *commonController.RuntimeConfig
	dockerSecretRetriever DockerSecretRetriever
}

func newDCDWorkloadRenderer(
	reader client.Reader,
	config *configv1alpha1.OperatorConfiguration,
	runtimeConfig *commonController.RuntimeConfig,
	dockerSecretRetriever DockerSecretRetriever,
) *dcdWorkloadRenderer {
	return &dcdWorkloadRenderer{
		reader:                reader,
		config:                config,
		runtimeConfig:         runtimeConfig,
		dockerSecretRetriever: dockerSecretRetriever,
	}
}

// workloadDependencyReadError keeps failed dependency reads retryable during rendering.
type workloadDependencyReadError struct{ error }

func (e workloadDependencyReadError) Unwrap() error { return e.error }

// workloadDependencyReader distinguishes read failures from invalid render inputs.
type workloadDependencyReader struct{ client.Reader }

func (r workloadDependencyReader) Get(ctx context.Context, key client.ObjectKey, obj client.Object, opts ...client.GetOption) error {
	if err := r.Reader.Get(ctx, key, obj, opts...); err != nil {
		if k8serrors.IsNotFound(err) {
			return err
		}
		return workloadDependencyReadError{err}
	}
	return nil
}

func (r workloadDependencyReader) List(ctx context.Context, list client.ObjectList, opts ...client.ListOption) error {
	if err := r.Reader.List(ctx, list, opts...); err != nil {
		return workloadDependencyReadError{err}
	}
	return nil
}

func (r *DynamoComponentDeploymentReconciler) workloadRenderer() *dcdWorkloadRenderer {
	return newDCDWorkloadRenderer(workloadDependencyReader{r.Client}, r.Config, r.RuntimeConfig, r.DockerSecretRetriever)
}

// renderMultinodePodTemplateSpecs renders the leader and worker pod templates
// shared by LWS and composite multinode workload resources. The caller remains
// responsible for composing those templates into its provider-native object.
func (r *dcdWorkloadRenderer) renderMultinodePodTemplateSpecs(
	ctx context.Context,
	dcd *nvidiacomv1beta1.DynamoComponentDeployment,
) (*corev1.PodTemplateSpec, *corev1.PodTemplateSpec, error) {
	leaderContainerGPUs := r.containerGPUCountForRole(ctx, dcd, dynamo.RoleLeader)
	workerContainerGPUs := leaderContainerGPUs
	if dynamo.HasRolePodTemplates(&dcd.Spec.DynamoComponentDeploymentSharedSpec) {
		workerContainerGPUs = r.containerGPUCountForRole(ctx, dcd, dynamo.RoleWorker)
	}
	leaderPodTemplateSpec, err := r.generateLeaderPodTemplateSpec(
		ctx,
		dcd,
		leaderContainerGPUs,
	)
	if err != nil {
		return nil, nil, err
	}

	workerPodTemplateSpec, err := r.generateWorkerPodTemplateSpec(
		ctx,
		dcd,
		workerContainerGPUs,
	)
	if err != nil {
		return nil, nil, err
	}

	return leaderPodTemplateSpec, workerPodTemplateSpec, nil
}

// renderMultinodePodTemplateSpecsForDGDComponent renders a selected DS role
// directly from the normalized DGD component instead of materializing a DCD.
func (r *dcdWorkloadRenderer) renderMultinodePodTemplateSpecsForDGDComponent(
	ctx context.Context,
	dgd *nvidiacomv1beta1.DynamoGraphDeployment,
	component *nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec,
	componentName string,
	workloadName string,
	dynamoNamespace string,
	backendFramework dynamo.BackendFramework,
	checkpointInfo *checkpoint.CheckpointInfo,
) (*corev1.PodTemplateSpec, *corev1.PodTemplateSpec, error) {
	templates := make(map[dynamo.Role]*corev1.PodTemplateSpec, 2)
	sharedContainerGPUs := sync.OnceValues(func() (int64, error) {
		return dynamo.ResolveContainerGPUs(ctx, r.reader, dgd.Namespace, component)
	})

	// Resolve each complete role source before applying graph metadata and rendering.
	for _, role := range []dynamo.Role{dynamo.RoleLeader, dynamo.RoleWorker} {
		effective, err := dynamo.EffectiveComponentForRole(component, role)
		if err != nil {
			return nil, nil, errors.Wrap(err, "failed to resolve role pod template")
		}
		podLabels := dynamo.GetDGDComponentPodLabels(dgd, componentName, effective)
		podAnnotations := dynamo.ApplyDGDComponentTopologyAnnotations(
			dynamo.GetDGDComponentResourceAnnotations(dgd, componentName, effective),
			dgd,
			effective,
		)

		// Legacy normalization already merged graph env and removed absent policy settings.
		environmentOptions := dynamo.GenerateBasePodSpecOptions{}
		if backendFramework == dynamo.BackendFrameworkTRTLLM && component.GetNumberOfNodes() > 1 && dynamo.GetComponentDynamoSidecar(component) == nil && dgd.UID != "" && compatibility.TRTLLMPerDGDMPISSHKey.Enabled(dgd.Annotations) {
			environmentOptions.MPISSHSecretName = dynamo.MPISSHSecretName(dgd.UID)
		}
		if compatibility.OrderedEnvironmentVariables.Enabled(dgd.Annotations) {
			environmentOptions.GeneralEnvironment = dgd.Spec.Env
		}
		if podAnnotations[commonconsts.KubeAnnotationTopologyLabelKey] != "" || podAnnotations[commonconsts.KubeAnnotationTopologyClusterTopologyName] != "" {
			environmentOptions.KVTransferPolicy = dynamo.KVTransferPolicyEnvironment(dgd.Spec.Experimental.KvTransferPolicy)
		}
		podLabels[commonconsts.KubeLabelDynamoGraphDeploymentName] = dgd.Name
		podLabels[commonconsts.KubeLabelDynamoComponent] = componentName
		podLabels[commonconsts.KubeLabelDynamoNamespace] = dynamoNamespace
		dynamo.AddBaseModelLabel(podLabels, effective.ModelRef)
		dynamo.AddBaseModelAnnotation(podAnnotations, effective.ModelRef)
		componentType, err := r.getWorkloadComponentType(
			ctx, dgd.Namespace, workloadName, string(effective.ComponentType), podLabels,
		)
		if err != nil {
			return nil, nil, err
		}

		// Complete role templates may request different GPU quantities.
		containerGPUs := sharedContainerGPUs
		if dynamo.HasRolePodTemplates(component) {
			containerGPUs = sync.OnceValues(func() (int64, error) {
				return dynamo.ResolveContainerGPUs(ctx, r.reader, dgd.Namespace, effective)
			})
		}
		template, err := r.generateComponentRolePodTemplateSpec(
			ctx,
			component,
			maps.Clone(podLabels),
			podAnnotations,
			componentType,
			workloadName,
			dgd.Name,
			dgd.Namespace,
			componentName,
			dynamoNamespace,
			backendFramework,
			role,
			podLabels,
			checkpointInfo,
			containerGPUs,
			environmentOptions,
		)
		if err != nil {
			return nil, nil, errors.Wrapf(err, "failed to generate %s pod template", role)
		}
		templates[role] = template
	}
	return templates[dynamo.RoleLeader], templates[dynamo.RoleWorker], nil
}

func (r *dcdWorkloadRenderer) generateComponentRolePodTemplateSpec(
	ctx context.Context,
	component *nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec,
	podLabels map[string]string,
	podAnnotations map[string]string,
	componentType string,
	workloadName string,
	parentGraphDeploymentName string,
	namespace string,
	componentName string,
	dynamoNamespace string,
	backendFramework dynamo.BackendFramework,
	role dynamo.Role,
	labels map[string]string,
	checkpointInfo *checkpoint.CheckpointInfo,
	containerGPUs dynamo.ContainerGPUCount,
	environmentOptions dynamo.GenerateBasePodSpecOptions,
) (*corev1.PodTemplateSpec, error) {
	podTemplate, err := r.generateComponentPodTemplateSpec(
		ctx,
		component,
		podLabels,
		podAnnotations,
		componentType,
		workloadName,
		parentGraphDeploymentName,
		namespace,
		componentName,
		dynamoNamespace,
		backendFramework,
		role,
		checkpointInfo,
		containerGPUs,
		environmentOptions,
	)
	if err != nil {
		return nil, err
	}
	maps.Copy(podTemplate.ObjectMeta.Labels, labels)
	podTemplate.ObjectMeta.Labels[dcdWorkloadRoleLabel] = string(role)
	delete(podTemplate.ObjectMeta.Labels, commonconsts.KubeLabelDynamoSelector)
	if err := checkMainContainer(&podTemplate.Spec); err != nil {
		return nil, err
	}
	return podTemplate, nil
}

func (r *dcdWorkloadRenderer) containerGPUCount(
	ctx context.Context,
	dcd *nvidiacomv1beta1.DynamoComponentDeployment,
) dynamo.ContainerGPUCount {
	return r.containerGPUCountForRole(ctx, dcd, dynamo.RoleMain)
}

func (r *dcdWorkloadRenderer) containerGPUCountForRole(
	ctx context.Context,
	dcd *nvidiacomv1beta1.DynamoComponentDeployment,
	role dynamo.Role,
) dynamo.ContainerGPUCount {
	return sync.OnceValues(func() (int64, error) {
		component, err := dynamo.EffectiveComponentForRole(&dcd.Spec.DynamoComponentDeploymentSharedSpec, role)
		if err != nil {
			return 0, err
		}
		return dynamo.ResolveContainerGPUs(ctx, r.reader, dcd.Namespace, component)
	})
}

func (r *dcdWorkloadRenderer) generateLeaderPodTemplateSpec(
	ctx context.Context,
	dcd *nvidiacomv1beta1.DynamoComponentDeployment,
	containerGPUs dynamo.ContainerGPUCount,
) (*corev1.PodTemplateSpec, error) {
	leaderPodTemplateSpec, err := r.generatePodTemplateSpec(ctx, dcd, dynamo.RoleLeader, containerGPUs)
	if err != nil {
		return nil, errors.Wrap(err, "failed to generate leader pod template")
	}

	leaderPodTemplateSpec.ObjectMeta.Labels[dcdWorkloadRoleLabel] = string(dynamo.RoleLeader)

	if err := checkMainContainer(&leaderPodTemplateSpec.Spec); err != nil {
		return nil, errors.Wrap(err, "generateLeaderPodTemplateSpec: failed to check main container")
	}

	return leaderworkerset.RenderPodTemplate(leaderPodTemplateSpec), nil
}

func (r *dcdWorkloadRenderer) generateWorkerPodTemplateSpec(
	ctx context.Context,
	dcd *nvidiacomv1beta1.DynamoComponentDeployment,
	containerGPUs dynamo.ContainerGPUCount,
) (*corev1.PodTemplateSpec, error) {
	workerPodTemplateSpec, err := r.generatePodTemplateSpec(ctx, dcd, dynamo.RoleWorker, containerGPUs)
	if err != nil {
		return nil, errors.Wrap(err, "failed to generate worker pod template")
	}

	workerPodTemplateSpec.ObjectMeta.Labels[dcdWorkloadRoleLabel] = string(dynamo.RoleWorker)

	if err := checkMainContainer(&workerPodTemplateSpec.Spec); err != nil {
		return nil, errors.Wrap(err, "generateWorkerPodTemplateSpec: failed to check LWS worker main container")
	}

	return leaderworkerset.RenderPodTemplate(workerPodTemplateSpec), nil
}

func (r *dcdWorkloadRenderer) generatePodTemplateSpec(
	ctx context.Context,
	dcd *nvidiacomv1beta1.DynamoComponentDeployment,
	role dynamo.Role,
	containerGPUs dynamo.ContainerGPUCount,
) (*corev1.PodTemplateSpec, error) {
	component, err := dynamo.EffectiveComponentForRole(&dcd.Spec.DynamoComponentDeploymentSharedSpec, role)
	if err != nil {
		return nil, errors.Wrap(err, "failed to resolve role pod template")
	}
	componentType, err := r.getDCDWorkloadComponentType(ctx, dcd)
	if err != nil {
		return nil, err
	}
	podLabels := getDCDWorkloadPodLabels(dcd, component, componentType)
	podAnnotations := dynamo.GetDCDKubeAnnotationsForComponent(dcd, component)
	if parentName := dcd.GetParentGraphDeploymentName(); podLabels[commonconsts.KubeLabelDynamoGraphDeploymentName] == "" && parentName != "" {
		podLabels[commonconsts.KubeLabelDynamoGraphDeploymentName] = parentName
	}
	if workerHash := dynamo.GetDCDEffectiveWorkerHash(dcd); workerHash != "" && dynamo.IsWorkerComponent(componentType) {
		if component.PodTemplate == nil {
			component.PodTemplate = &corev1.PodTemplateSpec{}
		}
		if component.PodTemplate.Labels == nil {
			component.PodTemplate.Labels = map[string]string{}
		}
		component.PodTemplate.Labels[commonconsts.KubeLabelDynamoWorkerHash] = workerHash
	}

	checkpointInfo, err := r.resolveCheckpointInfo(ctx, dcd, component)
	if err != nil {
		return nil, err
	}
	backendFramework, err := dynamo.GetBackendFrameworkFromDynamoComponent(dcd)
	if err != nil {
		return nil, err
	}
	parentGraphDeploymentName := dcd.GetParentGraphDeploymentName()
	if parentGraphDeploymentName == "" {
		parentGraphDeploymentName = dcd.Name
	}

	// Keep authored role sources available so the shared renderer preserves launch ownership.
	componentForRendering := dcd.Spec.DynamoComponentDeploymentSharedSpec.DeepCopy()

	// Standalone defaults use immutable DCD origin; graph children keep their inherited origin.
	if dcd.GetGraphDeploymentController() == nil {
		origin, exists := dcd.Annotations[commonconsts.KubeAnnotationDynamoOperatorOriginVersion]
		for _, template := range dynamo.EnsureComponentPodTemplates(componentForRendering) {
			delete(template.Annotations, commonconsts.KubeAnnotationDynamoOperatorOriginVersion)
			if exists {
				template.Annotations[commonconsts.KubeAnnotationDynamoOperatorOriginVersion] = origin
			}
		}
	}

	if workerHash := dynamo.GetDCDEffectiveWorkerHash(dcd); workerHash != "" && dynamo.IsWorkerComponent(componentType) {
		for _, podTemplate := range dynamo.EnsureComponentPodTemplates(componentForRendering) {
			podTemplate.Labels[commonconsts.KubeLabelDynamoWorkerHash] = workerHash
		}
	}
	// Graph children select an owned key only for generated TRT-LLM MPI volumes.
	environmentOptions := dynamo.GenerateBasePodSpecOptions{
		GeneralEnvironment: dcd.Spec.Env,
		KVTransferPolicy:   dynamo.DCDKVTransferPolicyEnvironment(dcd, component),
	}
	if uid, managed := managedDGDUIDForDCD(dcd); managed && backendFramework == dynamo.BackendFrameworkTRTLLM && component.GetNumberOfNodes() > 1 && dynamo.GetComponentDynamoSidecar(component) == nil && compatibility.TRTLLMPerDGDMPISSHKey.Enabled(dynamo.GetPodTemplateAnnotations(component)) {
		environmentOptions.MPISSHSecretName = dynamo.MPISSHSecretName(uid)
	}
	template, err := r.generateComponentPodTemplateSpec(
		ctx,
		componentForRendering,
		podLabels,
		podAnnotations,
		componentType,
		dcd.Name,
		parentGraphDeploymentName,
		dcd.Namespace,
		dynamo.GetDCDComponentName(dcd),
		dynamo.GetDCDDynamoNamespace(dcd),
		backendFramework,
		role,
		checkpointInfo,
		containerGPUs,
		environmentOptions,
	)
	if err != nil {
		return nil, err
	}

	return template, nil
}

func (r *dcdWorkloadRenderer) generateComponentPodTemplateSpec(
	ctx context.Context,
	component *nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec,
	podLabels map[string]string,
	podAnnotations map[string]string,
	componentType string,
	workloadName string,
	parentGraphDeploymentName string,
	namespace string,
	componentName string,
	dynamoNamespace string,
	backendFramework dynamo.BackendFramework,
	role dynamo.Role,
	checkpointInfo *checkpoint.CheckpointInfo,
	containerGPUs dynamo.ContainerGPUCount,
	environmentOptions dynamo.GenerateBasePodSpecOptions,
) (*corev1.PodTemplateSpec, error) {
	component = component.DeepCopy()
	if componentType != "" {
		component.ComponentType = nvidiacomv1beta1.ComponentType(componentType)
	}
	if dynamoNamespace == "" {
		return nil, fmt.Errorf("expected workload %s to have a dynamoNamespace", workloadName)
	}

	if podAnnotations[commonconsts.KubeAnnotationEnableMetrics] != commonconsts.KubeLabelValueFalse {
		podLabels[commonconsts.KubeLabelMetricsEnabled] = commonconsts.KubeLabelValueTrue
	}
	if componentType != "" {
		podLabels[commonconsts.KubeLabelDynamoComponentType] = componentType
	}
	if componentName != "" {
		podLabels[commonconsts.KubeLabelDynamoComponent] = componentName
	}
	if dynamoNamespace != "" {
		podLabels[commonconsts.KubeLabelDynamoNamespace] = dynamoNamespace
	}

	podSpec, err := dynamo.GenerateBasePodSpec(
		component,
		backendFramework,
		r.dockerSecretRetriever,
		parentGraphDeploymentName,
		namespace,
		role,
		component.GetNumberOfNodes(),
		r.config,
		commonconsts.MultinodeDeploymentTypeLWS,
		componentName,
		nil,
		containerGPUs,
		environmentOptions,
	)
	if err != nil {
		return nil, errors.Wrap(err, "failed to generate base pod spec")
	}
	if len(podSpec.Containers) == 0 {
		return nil, errors.New("no containers found in base pod spec")
	}

	podLabels[commonconsts.KubeLabelDynamoSelector] = workloadName
	if commonController.IsK8sDiscoveryEnabled(r.config.Discovery.Backend, podAnnotations) {
		podLabels[commonconsts.KubeLabelDynamoDiscoveryBackend] = "kubernetes"
		podLabels[commonconsts.KubeLabelDynamoDiscoveryEnabled] = commonconsts.KubeLabelValueTrue
	}
	if r.runtimeConfig.Gate.Enabled(features.Checkpoint) {
		if err := checkpoint.ApplyRestoreCandidateMetadata(podAnnotations, checkpointInfo); err != nil {
			return nil, errors.Wrap(err, "failed to apply checkpoint candidate metadata")
		}
	}

	if podSpec.ServiceAccountName == "" {
		serviceAccounts := &corev1.ServiceAccountList{}
		if err := r.reader.List(ctx, serviceAccounts, client.InNamespace(namespace), client.MatchingLabels{commonconsts.KubeLabelDynamoComponentPod: commonconsts.KubeLabelValueTrue}); err != nil {
			return nil, errors.Wrapf(err, "failed to list service accounts in namespace %s", namespace)
		}
		if len(serviceAccounts.Items) > 0 {
			podSpec.ServiceAccountName = serviceAccounts.Items[0].Name
		} else {
			podSpec.ServiceAccountName = DefaultServiceAccountName
		}
	}

	return &corev1.PodTemplateSpec{Labels: podLabels, Annotations: podAnnotations, Spec: *podSpec}, nil
}

func (r *dcdWorkloadRenderer) resolveCheckpointInfo(
	ctx context.Context,
	dcd *nvidiacomv1beta1.DynamoComponentDeployment,
	component *nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec,
) (*checkpoint.CheckpointInfo, error) {
	checkpointConfig := dynamo.GetCheckpoint(component)
	if !r.runtimeConfig.Gate.Enabled(features.Checkpoint) || checkpointConfig == nil {
		return nil, nil
	}

	alphaCheckpointConfig := dynamo.ToAlphaCheckpointConfig(checkpointConfig)
	expectedCompatibilityHash := dynamo.GetPodTemplateAnnotations(component)[commonconsts.SnapshotCandidateCompatibilityHashAnnotation]
	automaticSnapshotJob, err := automaticSnapshotJobReferenceForDCD(dcd, component)
	if err != nil {
		return nil, err
	}
	var info *checkpoint.CheckpointInfo
	if checkpointConfig.CheckpointRef == nil || *checkpointConfig.CheckpointRef == "" {
		// A DGD-generated DCD temporarily has no reference while its automatic
		// SnapshotJob is pending.
		startupPolicy := alphaCheckpointConfig.StartupPolicy
		if startupPolicy == "" {
			startupPolicy = nvidiacomv1alpha1.CheckpointStartupPolicyImmediate
		}
		info = &checkpoint.CheckpointInfo{
			Enabled:                   true,
			AutomaticCapture:          automaticSnapshotJob != nil,
			StartupPolicy:             startupPolicy,
			SnapshotCompatibilityHash: expectedCompatibilityHash,
			AutomaticSnapshotJob:      automaticSnapshotJob,
		}
		// Preserve an explicit capture target across the pending-to-Ready handoff.
		if alphaCheckpointConfig.TargetContainerName != "" {
			info.RestoreTargetContainers = []string{alphaCheckpointConfig.TargetContainerName}
		}
	} else {
		info, err = checkpoint.ResolvePodSnapshotForService(
			ctx,
			r.reader,
			dcd.Namespace,
			alphaCheckpointConfig,
			expectedCompatibilityHash,
			podSnapshotUseForDCD(dcd, automaticSnapshotJob),
		)
		if err != nil {
			return nil, errors.Wrap(err, "failed to resolve checkpoint")
		}
		if automaticSnapshotJob != nil {
			info.AutomaticCapture = true
			info.AutomaticSnapshotJob = automaticSnapshotJob
		}
	}
	if dynamo.IsIntraPodFailoverEnabled(&dcd.Spec.DynamoComponentDeploymentSharedSpec) {
		info.RestoreTargetContainers = dynamo.IntraPodFailoverEngineContainerNames()
	}

	serviceGMS := dynamo.GetGPUMemoryService(component)
	if info.NativeSnapshot != nil {
		err = gms.OverlayCompatibleSnapshotClients(&info.GPUMemoryService, info.CheckpointName, serviceGMS)
	} else {
		err = gms.OverlayClients(&info.GPUMemoryService, info.CheckpointName, info.Exists, serviceGMS)
	}
	if err != nil {
		return nil, errors.Wrap(err, "failed to apply checkpoint gpuMemoryService config")
	}
	return info, nil
}

func podSnapshotUseForDCD(
	dcd *nvidiacomv1beta1.DynamoComponentDeployment,
	automaticSnapshotJob *checkpoint.SnapshotJobReference,
) checkpoint.PodSnapshotUse {
	if automaticSnapshotJob == nil {
		return checkpoint.ExplicitPodSnapshotUse()
	}
	ownerUID, managed := managedDGDUIDForDCD(dcd)
	if !managed {
		return checkpoint.ExplicitPodSnapshotUse()
	}
	return checkpoint.ManagedPodSnapshotUse(ownerUID)
}

func automaticSnapshotJobReferenceForDCD(
	dcd *nvidiacomv1beta1.DynamoComponentDeployment,
	component *nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec,
) (*checkpoint.SnapshotJobReference, error) {
	if _, managed := managedDGDUIDForDCD(dcd); !managed {
		return nil, nil
	}
	reference, found, err := checkpoint.AutomaticSnapshotJobReferenceFromAnnotations(
		dynamo.GetPodTemplateAnnotations(component),
	)
	if err != nil {
		return nil, errors.Wrap(err, "invalid automatic SnapshotJob restore candidate")
	}
	if !found {
		return nil, nil
	}
	return reference, nil
}

func managedDGDUIDForDCD(dcd *nvidiacomv1beta1.DynamoComponentDeployment) (types.UID, bool) {
	// A concrete DGD controller reference selects the supported managed path;
	// Kubernetes authorization remains the security boundary for Snapshot access.
	controller := metav1.GetControllerOf(dcd)
	if controller == nil ||
		controller.Kind != nvidiacomv1beta1.DynamoGraphDeploymentGVK.Kind ||
		controller.UID == "" {
		return "", false
	}

	// Accept any served DGD API version from Dynamo's API group.
	groupVersion, err := schema.ParseGroupVersion(controller.APIVersion)
	if err != nil || groupVersion.Group != nvidiacomv1beta1.GroupVersion.Group {
		return "", false
	}

	return controller.UID, true
}

func (r *dcdWorkloadRenderer) generateService(
	ctx context.Context,
	dcd *nvidiacomv1beta1.DynamoComponentDeployment,
) (*corev1.Service, bool, error) {
	deleteStub := &corev1.Service{
		Name:      dynamo.NormalizeKubeResourceName(dcd.Name),
		Namespace: dcd.Namespace,
	}

	annotations := dynamo.GetDCDKubeAnnotations(dcd)
	isK8sDiscovery := commonController.IsK8sDiscoveryEnabled(r.config.Discovery.Backend, annotations)

	if !componentdeployment.ServiceEnabled(string(dcd.Spec.ComponentType), isK8sDiscovery) {
		return deleteStub, true, nil
	}

	dynamoNamespace := dynamo.GetDCDDynamoNamespace(dcd)
	if dynamoNamespace == "" {
		return nil, false, fmt.Errorf("expected DynamoComponentDeployment %s to have a dynamoNamespace", dcd.Name)
	}

	componentType, err := r.getDCDWorkloadComponentType(ctx, dcd)
	if err != nil {
		return nil, false, err
	}

	// A managed DCD's pod template carries the current authored labels. Its object
	// labels may still contain keys removed from the parent, because SyncResource copies only spec.
	serviceDCD := dcd
	if _, managed := managedDGDUIDForDCD(dcd); managed {
		serviceDCD = dcd.DeepCopy()
		serviceDCD.Labels = map[string]string{}
		for _, key := range []string{
			commonconsts.KubeLabelDynamoComponent,
			commonconsts.KubeLabelDynamoNamespace,
			commonconsts.KubeLabelDynamoGraphDeploymentName,
			commonconsts.KubeLabelDynamoWorkerHash,
			commonconsts.KubeLabelDynamoComponentClass,
		} {
			if value, ok := dcd.Labels[key]; ok {
				serviceDCD.Labels[key] = value
			}
		}
	}

	svc, err := componentdeployment.RenderService(componentdeployment.ServiceParams{
		ServiceName:     dcd.Name,
		Namespace:       dcd.Namespace,
		ComponentType:   componentType,
		DynamoNamespace: dynamoNamespace,
		ComponentName:   dynamo.GetDCDComponentName(dcd),
		Labels:          dynamo.GetDCDKubeLabels(serviceDCD),
		Annotations:     annotations,
		IsK8sDiscovery:  isK8sDiscovery,
	})
	if err != nil {
		return nil, false, err
	}
	if dcd.IsMultinode() {
		svc.Spec.Selector[dcdWorkloadRoleLabel] = string(dynamo.RoleLeader)
	}
	return svc, false, nil
}

func (r *dcdWorkloadRenderer) generateServiceForDGDComponent(
	ctx context.Context,
	dgd *nvidiacomv1beta1.DynamoGraphDeployment,
	component *nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec,
	componentName string,
	serviceName string,
) (*corev1.Service, bool, error) {
	annotations := dynamo.GetDGDComponentResourceAnnotations(dgd, componentName, component)
	labels := dynamo.GetDGDComponentResourceLabels(dgd, componentName, component)
	labels[commonconsts.KubeLabelDynamoGraphDeploymentName] = dgd.Name
	labels[commonconsts.KubeLabelDynamoComponent] = componentName
	labels[commonconsts.KubeLabelDynamoNamespace] = dynamo.GetDynamoNamespace(dgd, component)
	dynamo.AddBaseModelLabel(labels, component.ModelRef)
	dynamo.AddBaseModelAnnotation(annotations, component.ModelRef)
	isK8sDiscovery := commonController.IsK8sDiscoveryEnabled(r.config.Discovery.Backend, annotations)
	componentType := string(component.ComponentType)
	if !componentdeployment.ServiceEnabled(componentType, isK8sDiscovery) {
		return &corev1.Service{Name: dynamo.NormalizeKubeResourceName(serviceName), Namespace: dgd.Namespace}, true, nil
	}
	dynamoNamespace := dynamo.GetDynamoNamespace(dgd, component)
	if dynamoNamespace == "" {
		return nil, false, fmt.Errorf("expected component %s to have a dynamoNamespace", componentName)
	}
	workloadComponentType, err := r.getWorkloadComponentType(ctx, dgd.Namespace, serviceName, componentType, labels)
	if err != nil {
		return nil, false, err
	}
	service, err := componentdeployment.RenderService(componentdeployment.ServiceParams{
		ServiceName:     serviceName,
		Namespace:       dgd.Namespace,
		ComponentType:   workloadComponentType,
		DynamoNamespace: dynamoNamespace,
		ComponentName:   componentName,
		Labels:          labels,
		Annotations:     annotations,
		IsK8sDiscovery:  isK8sDiscovery,
	})
	if err != nil {
		return nil, false, err
	}
	if component.IsMultinode() {
		service.Spec.Selector[dcdWorkloadRoleLabel] = string(dynamo.RoleLeader)
	}
	return service, false, nil
}

func getDCDWorkloadPodLabels(
	dcd *nvidiacomv1beta1.DynamoComponentDeployment,
	component *nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec,
	componentType string,
) map[string]string {
	labels := dynamo.GetDCDKubeLabelsForComponent(dcd, component)
	if componentType == "" {
		return labels
	}
	labels[commonconsts.KubeLabelDynamoComponentType] = componentType
	specType := string(dcd.Spec.ComponentType)
	if componentType == commonconsts.ComponentTypeWorker &&
		(specType == commonconsts.ComponentTypePrefill || specType == commonconsts.ComponentTypeDecode) &&
		labels[commonconsts.KubeLabelDynamoSubComponentType] == "" {
		labels[commonconsts.KubeLabelDynamoSubComponentType] = specType
	}
	return labels
}

// getDCDWorkloadComponentType returns the component type that should be
// rendered into pod metadata, env, and service selectors for this DCD. It keeps
// legacy-compatible worker generations as "worker" even when the v1beta1 DCD
// spec is represented as a more specific prefill/decode worker component.
func (r *dcdWorkloadRenderer) getDCDWorkloadComponentType(
	ctx context.Context,
	dcd *nvidiacomv1beta1.DynamoComponentDeployment,
) (string, error) {
	if dcd == nil {
		return "", nil
	}

	return r.getWorkloadComponentType(
		ctx,
		dcd.Namespace,
		dcd.Name,
		dynamo.GetDCDWorkloadComponentType(dcd),
		dcd.GetLabels(),
	)
}

func (r *dcdWorkloadRenderer) getWorkloadComponentType(
	ctx context.Context,
	namespace string,
	workloadName string,
	componentType string,
	labels map[string]string,
) (string, error) {
	if componentType == commonconsts.ComponentTypeWorker || !dynamo.IsWorkerComponent(componentType) {
		return componentType, nil
	}

	if hasLegacyWorkerSelector(labels, componentType) {
		return commonconsts.ComponentTypeWorker, nil
	}

	legacy, err := r.hasExistingLegacyWorkerSelector(ctx, namespace, workloadName, componentType)
	if err != nil {
		return "", err
	}
	if legacy {
		return commonconsts.ComponentTypeWorker, nil
	}

	return componentType, nil
}

// hasExistingLegacyWorkerSelector checks existing Deployments, both LWS names, and
// the component Service to preserve the worker identity used by earlier operators.
func (r *dcdWorkloadRenderer) hasExistingLegacyWorkerSelector(
	ctx context.Context,
	namespace string,
	workloadName string,
	componentType string,
) (bool, error) {
	if r == nil || r.reader == nil {
		return false, nil
	}

	deployment := &appsv1.Deployment{}
	if err := r.reader.Get(ctx, types.NamespacedName{Name: workloadName, Namespace: namespace}, deployment); err == nil {
		if hasLegacyWorkerSelector(deployment.Spec.Template.Labels, componentType) {
			return true, nil
		}
	} else if !k8serrors.IsNotFound(err) {
		return false, fmt.Errorf("failed to get deployment %s/%s: %w", namespace, workloadName, err)
	}

	if r.runtimeConfig.Gate.Enabled(features.LWS) {
		// Both old and bounded resource names can carry the worker identity during upgrades.
		lwsNames := []string{leaderworkerset.Name(workloadName)}
		if legacyName := legacyLeaderWorkerSetName(workloadName); legacyName != lwsNames[0] {
			lwsNames = append(lwsNames, legacyName)
		}

		// Preserve either pod role's existing worker selector before falling back to a Service.
		for _, lwsName := range lwsNames {
			leaderWorkerSet := &leaderworkersetv1.LeaderWorkerSet{}
			if err := r.reader.Get(ctx, types.NamespacedName{Name: lwsName, Namespace: namespace}, leaderWorkerSet); err == nil {
				template := leaderWorkerSet.Spec.LeaderWorkerTemplate
				if template.LeaderTemplate != nil && hasLegacyWorkerSelector(template.LeaderTemplate.Labels, componentType) {
					return true, nil
				}
				if hasLegacyWorkerSelector(template.WorkerTemplate.Labels, componentType) {
					return true, nil
				}
			} else if !k8serrors.IsNotFound(err) {
				return false, fmt.Errorf("failed to get leaderworkerset %s/%s: %w", namespace, lwsName, err)
			}
		}
	}

	serviceName := dynamo.NormalizeKubeResourceName(workloadName)
	service := &corev1.Service{}
	if err := r.reader.Get(ctx, types.NamespacedName{Name: serviceName, Namespace: namespace}, service); err == nil {
		return hasLegacyWorkerSelector(service.Spec.Selector, componentType), nil
	} else if !k8serrors.IsNotFound(err) {
		return false, fmt.Errorf("failed to get service %s/%s: %w", namespace, serviceName, err)
	}

	return false, nil
}
