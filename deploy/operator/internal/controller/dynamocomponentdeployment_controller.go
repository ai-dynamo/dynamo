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
	"context"
	"encoding/json"
	stderrors "errors"
	"fmt"
	"maps"
	"time"

	podcontroller "github.com/ai-dynamo/dynamo/deploy/operator/internal/controller/pods"

	appsv1 "k8s.io/api/apps/v1"
	autoscalingv2 "k8s.io/api/autoscaling/v2"
	corev1 "k8s.io/api/core/v1"
	networkingv1 "k8s.io/api/networking/v1"
	resourcev1 "k8s.io/api/resource/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"

	"emperror.dev/errors"
	configv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/config/v1alpha1"
	nvidiacomv1beta1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/checkpoint"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/common"
	commonconsts "github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	commonController "github.com/ai-dynamo/dynamo/deploy/operator/internal/controller_common"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/features"
	snapshotv1alpha1 "github.com/ai-dynamo/snapshot/api/v1alpha1"
	networkingv1beta1 "istio.io/client-go/pkg/apis/networking/v1beta1"
	k8serrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/meta"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/intstr"
	"k8s.io/apimachinery/pkg/util/validation/field"
	"k8s.io/client-go/tools/events"
	"k8s.io/utils/ptr"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/builder"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/event"
	"sigs.k8s.io/controller-runtime/pkg/handler"
	"sigs.k8s.io/controller-runtime/pkg/log"
	"sigs.k8s.io/controller-runtime/pkg/predicate"

	componentdeployment "github.com/ai-dynamo/dynamo/deploy/operator/internal/controller/component"
	leaderworkerset "github.com/ai-dynamo/dynamo/deploy/operator/internal/controller/leaderworkerset"
	leaderworkersetv1 "sigs.k8s.io/lws/api/leaderworkerset/v1"
)

const (
	dcdReasonReconciling      = "Reconciling"
	DefaultClusterName        = "default"
	DefaultServiceAccountName = "default"
)

// DynamoComponentDeploymentReconciler reconciles a DynamoComponentDeployment object
type DynamoComponentDeploymentReconciler struct {
	client.Client
	// APIReader is uncached; nil uses Client when the client has no informer cache.
	APIReader             client.Reader
	Recorder              events.EventRecorder
	Config                *configv1alpha1.OperatorConfiguration
	RuntimeConfig         *commonController.RuntimeConfig
	DockerSecretRetriever DockerSecretRetriever
}

// +kubebuilder:rbac:groups=nvidia.com,resources=dynamocomponentdeployments,verbs=get;list;watch;create;update;patch;delete
// +kubebuilder:rbac:groups=nvidia.com,resources=dynamocomponentdeployments/status,verbs=get;update;patch
// +kubebuilder:rbac:groups=nvidia.com,resources=dynamocomponentdeployments/finalizers,verbs=update
// +kubebuilder:rbac:groups=apps,resources=daemonsets,verbs=get;list;watch

//+kubebuilder:rbac:groups=apps,resources=deployments,verbs=get;list;watch;create;update;patch;delete
//+kubebuilder:rbac:groups=nvidia.com,resources=dynamographdeployments,verbs=get;list;watch
//+kubebuilder:rbac:groups=core,resources=pods,verbs=get;list;watch
//+kubebuilder:rbac:groups=core,resources=services,verbs=get;list;watch;create;update;patch;delete
//+kubebuilder:rbac:groups=core,resources=configmaps,verbs=get;list;watch;create;update;patch;delete
//+kubebuilder:rbac:groups=core,resources=events,verbs=get;list;watch;create;update;patch;delete
//+kubebuilder:rbac:groups=autoscaling,resources=horizontalpodautoscalers,verbs=get;list;watch;create;update;patch;delete
//+kubebuilder:rbac:groups=networking.k8s.io,resources=ingressclasses,verbs=get;list;watch;create;update;patch;delete
//+kubebuilder:rbac:groups=networking.k8s.io,resources=ingresses,verbs=get;list;watch;create;update;patch;delete
//+kubebuilder:rbac:groups=events.k8s.io,resources=events,verbs=get;list;watch;create;update;patch;delete
//+kubebuilder:rbac:groups=coordination.k8s.io,resources=leases,verbs=get;list;watch;create;update;patch;delete
//+kubebuilder:rbac:groups=networking.istio.io,resources=virtualservices,verbs=get;list;watch;create;update;patch;delete

// +kubebuilder:rbac:groups=leaderworkerset.x-k8s.io,resources=leaderworkersets,verbs=get;list;watch;create;update;patch;delete

// Reconcile is part of the main kubernetes reconciliation loop which aims to
// move the current state of the cluster closer to the desired state.
// TODO(user): Modify the Reconcile function to compare the state specified by
// the DynamoComponentDeployment object against the actual cluster state, and then
// perform operations to make the cluster state reflect the state specified by
// the user.
//
// For more details, check Reconcile and its Result here:
// - https://pkg.go.dev/sigs.k8s.io/controller-runtime@v0.18.2/pkg/reconcile
//
//nolint:gocyclo,nakedret
func (r *DynamoComponentDeploymentReconciler) Reconcile(ctx context.Context, req ctrl.Request) (result ctrl.Result, err error) {
	logs := log.FromContext(ctx)

	dynamoComponentDeployment := &nvidiacomv1beta1.DynamoComponentDeployment{}
	err = r.Get(ctx, req.NamespacedName, dynamoComponentDeployment)
	if err != nil {
		if k8serrors.IsNotFound(err) {
			// Object not found, return.  Created objects are automatically garbage collected.
			// For additional cleanup logic use finalizers.
			logs.Info("DynamoComponentDeployment resource not found. Ignoring since object must be deleted.")
			err = nil
			return
		}
		// Error reading the object - requeue the request.
		logs.Error(err, "Failed to get DynamoComponentDeployment.")
		return
	}

	logs = logs.WithValues("dynamoComponentDeployment", dynamoComponentDeployment.Name, "namespace", dynamoComponentDeployment.Namespace)

	// Finalize deleting resources before validating their now-immutable live configuration.
	if !dynamoComponentDeployment.GetDeletionTimestamp().IsZero() {
		_, err = commonController.HandleFinalizer(ctx, dynamoComponentDeployment, r.Client, r)
		if err != nil {
			logs.Error(err, "Failed to handle finalizer")
		}
		return ctrl.Result{}, err
	}

	// Reject unsupported stored snapshot topologies before rendering workloads.
	compatibilityErrors := checkpoint.ValidateCheckpointCompatibility(dynamoComponentDeployment.Spec.Experimental)
	if snapshotFailoverErr := dynamo.ValidateSnapshotFailover(
		&dynamoComponentDeployment.Spec.DynamoComponentDeploymentSharedSpec, field.NewPath("spec"),
		dynamoComponentDeployment.Spec.BackendFramework,
	).ToAggregate(); snapshotFailoverErr != nil {
		compatibilityErrors = append(compatibilityErrors, snapshotFailoverErr)
	}
	if compatibilityErr := stderrors.Join(compatibilityErrors...); compatibilityErr != nil {
		if clearErr := r.clearDCDComponentProjections(ctx, req); clearErr != nil {
			return ctrl.Result{}, fmt.Errorf("clear component projections for invalid checkpoint configuration: %w", clearErr)
		}
		if _, statusErr := r.setStatusConditions(ctx, req,
			metav1.Condition{
				Type:               nvidiacomv1beta1.DynamoComponentDeploymentConditionTypeAvailable,
				Status:             metav1.ConditionFalse,
				ObservedGeneration: dynamoComponentDeployment.Generation,
				Reason:             "InvalidCheckpointConfiguration",
				Message:            compatibilityErr.Error(),
			},
		); statusErr != nil {
			return ctrl.Result{}, statusErr
		}
		return ctrl.Result{}, nil
	}

	// Carry observed workload progress into the single failure status write.
	var componentReconcileResult ComponentReconcileResult

	// Setup defer to handle errors and update status
	defer func() {
		if err == nil {
			return
		}
		r.recordReconcileError(ctx, dynamoComponentDeployment, componentReconcileResult, err)
	}()

	if _, err = commonController.HandleFinalizer(ctx, dynamoComponentDeployment, r.Client, r); err != nil {
		logs.Error(err, "Failed to handle finalizer")
		return ctrl.Result{}, err
	}

	if len(dynamoComponentDeployment.Status.Conditions) == 0 {
		logs.Info("Starting to reconcile DynamoComponentDeployment")
		logs.Info("Initializing DynamoComponentDeployment status")
		r.Recorder.Eventf(dynamoComponentDeployment, nil, corev1.EventTypeNormal, "Reconciling", "Reconcile", "Starting to reconcile DynamoComponentDeployment")
		meta.SetStatusCondition(&dynamoComponentDeployment.Status.Conditions, metav1.Condition{
			Type:   nvidiacomv1beta1.DynamoComponentDeploymentConditionTypeAvailable,
			Status: metav1.ConditionUnknown, Reason: dcdReasonReconciling,
			Message: "Starting to reconcile DynamoComponentDeployment",
		})
		meta.SetStatusCondition(&dynamoComponentDeployment.Status.Conditions, metav1.Condition{
			Type:   nvidiacomv1beta1.DynamoComponentDeploymentConditionTypeDynamoComponentReady,
			Status: metav1.ConditionUnknown, Reason: dcdReasonReconciling,
			Message: "Starting to reconcile DynamoComponentDeployment",
		})
	}

	// Create the appropriate workload resource based on deployment type
	if r.RuntimeConfig.Gate.Enabled(features.LWS) && dynamoComponentDeployment.IsMultinode() {
		componentReconcileResult, err = r.reconcileLeaderWorkerSetResources(ctx, dynamoComponentDeployment)
	} else {
		componentReconcileResult, err = r.reconcileDeploymentResources(ctx, dynamoComponentDeployment)
	}
	if err != nil {
		return ctrl.Result{}, fmt.Errorf("failed to reconcile the resources: %w", err)
	}
	modified := componentReconcileResult.modified

	serviceModified := false
	disaggregatedSetBacked, err := r.isDisaggregatedSetBacked(ctx, dynamoComponentDeployment)
	if err != nil {
		return ctrl.Result{}, fmt.Errorf("failed to determine workload provider: %w", err)
	}
	if !disaggregatedSetBacked {
		// Graph-level Services are rendered and owned by the DGD when the DS
		// provider is selected. Standalone/component DCDs retain this path.
		serviceModified, err = r.createOrUpdateOrDeleteServices(ctx, generateResourceOption{
			dynamoComponentDeployment: dynamoComponentDeployment,
		})
		if err != nil {
			return ctrl.Result{}, fmt.Errorf("failed to create or update the service: %w", err)
		}

		componentName := dynamo.GetDCDComponentName(dynamoComponentDeployment)
		componentMap := map[string]*nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{
			componentName: &dynamoComponentDeployment.Spec.DynamoComponentDeploymentSharedSpec,
		}
		if err := dynamo.ReconcileModelServicesForComponents(ctx, r, dynamoComponentDeployment, componentMap, dynamoComponentDeployment.Namespace); err != nil {
			logs.Error(err, "Failed to reconcile model service")
			return ctrl.Result{}, err
		}
	}

	// create or update api-server ingresses
	ingressModified, err := r.createOrUpdateOrDeleteIngress(ctx, generateResourceOption{
		dynamoComponentDeployment: dynamoComponentDeployment,
	})
	if err != nil {
		return ctrl.Result{}, fmt.Errorf("failed to create or update the ingress: %w", err)
	}

	if serviceModified || ingressModified {
		modified = true
	}

	if !modified {
		r.Recorder.Eventf(dynamoComponentDeployment, nil, corev1.EventTypeNormal, "UpdateDynamoGraphDeployment", "Update", "No changes to dynamo deployment %s", dynamoComponentDeployment.Name)
	}

	logs.Info("Finished reconciling.")
	r.Recorder.Eventf(dynamoComponentDeployment, nil, corev1.EventTypeNormal, "Update", "Update", "All resources updated!")

	ownershipConflictCondition, _ := applyOwnershipConflict(dynamoComponentDeployment.Status.Conditions, dynamoComponentDeployment.Generation, nil)
	if ownershipConflictCondition != nil {
		meta.SetStatusCondition(&dynamoComponentDeployment.Status.Conditions, *ownershipConflictCondition)
	}
	err = r.setStatusConditionAndServiceReplicaStatus(ctx, dynamoComponentDeployment, componentReconcileResult, true)
	if err != nil {
		return ctrl.Result{}, fmt.Errorf("failed to set status condition and service replica status: %w", err)
	}

	return
}

func (r *DynamoComponentDeploymentReconciler) isDisaggregatedSetBacked(
	ctx context.Context,
	dcd *nvidiacomv1beta1.DynamoComponentDeployment,
) (bool, error) {
	owner := metav1.GetControllerOf(dcd)
	if owner == nil || owner.Kind != dynamoGraphDeploymentKind || owner.APIVersion != nvidiacomv1beta1.GroupVersion.String() {
		return false, nil
	}
	dgd := &nvidiacomv1beta1.DynamoGraphDeployment{}
	if err := r.Get(ctx, client.ObjectKey{Namespace: dcd.Namespace, Name: owner.Name}, dgd); err != nil {
		if k8serrors.IsNotFound(err) {
			return false, nil
		}
		return false, err
	}
	return dgd.Annotations[commonconsts.KubeAnnotationWorkloadProvider] == commonconsts.WorkloadProviderDisaggregatedSet, nil
}

type ComponentReconcileResult struct {
	modified             bool
	status               metav1.ConditionStatus
	reason               string
	message              string
	serviceReplicaStatus *nvidiacomv1beta1.ComponentReplicaStatus
	gpuShape             *dynamo.GPUShape
}

func (r *DynamoComponentDeploymentReconciler) recordReconcileError(
	ctx context.Context,
	dcd *nvidiacomv1beta1.DynamoComponentDeployment,
	componentResult ComponentReconcileResult,
	reconcileErr error,
) {
	logs := log.FromContext(ctx)
	logs.Error(reconcileErr, "Failed to reconcile DynamoComponentDeployment.")
	// Preserve the current status and include every observed owned workload on failure.
	if dcd.Status.Component != nil {
		dcd.Status.Component.GPUsPerEngine = nil
		dcd.Status.Component.GPUsPerReplica = nil
		dcd.Status.Component.ServedModelName = ""
		dcd.Status.Component.RuntimeComponentName = ""
		dcd.Status.Component.GPUPowerLimitWatts = nil
	}
	if componentResult.serviceReplicaStatus == nil {
		componentResult.serviceReplicaStatus = dcd.Status.Component
	}
	componentResult.status = metav1.ConditionFalse
	componentResult.reason = dcdReasonReconciling
	componentResult.message = fmt.Sprintf("Failed to reconcile DynamoComponentDeployment: %v", reconcileErr)

	// Report an ownership collision alongside progress from independent owned workloads.
	ownershipCondition, transition := applyOwnershipConflict(dcd.Status.Conditions, dcd.Generation, reconcileErr)
	if ownershipCondition != nil {
		meta.SetStatusCondition(&dcd.Status.Conditions, *ownershipCondition)
		componentResult.reason = ownershipCondition.Reason
		componentResult.message = ownershipCondition.Message
	}
	if statusErr := r.setStatusConditionAndServiceReplicaStatus(ctx, dcd, componentResult, false); statusErr != nil {
		logs.Error(statusErr, "Failed to update DynamoComponentDeployment status after reconcile error")
		return
	}

	if transition == ownershipConflictRaised && r.Recorder != nil {
		r.Recorder.Eventf(dcd, nil, corev1.EventTypeWarning, ownershipCondition.Reason, "Reconcile",
			"Refusing to reconcile a resource with conflicting controller ownership: %s", ownershipCondition.Message)
	} else if ownershipCondition == nil && r.Recorder != nil {
		r.Recorder.Eventf(dcd, nil, corev1.EventTypeWarning, "ReconcileError", "Reconcile",
			"Failed to reconcile DynamoComponentDeployment: %v", reconcileErr)
	}
}

// reconcileDeploymentResources syncs the DCD's Deployment and reports its
// availability, including a crash-looping container among its Pods.
func (r *DynamoComponentDeploymentReconciler) reconcileDeploymentResources(ctx context.Context, dynamoComponentDeployment *nvidiacomv1beta1.DynamoComponentDeployment) (ComponentReconcileResult, error) {
	logger := log.FromContext(ctx)
	deploymentModified, deployment, err := r.createOrUpdateOrDeleteDeployments(ctx, generateResourceOption{
		dynamoComponentDeployment: dynamoComponentDeployment,
	})
	if err != nil {
		if !scaleDownWithoutRenderApplies(dynamoComponentDeployment, err) {
			return ComponentReconcileResult{}, fmt.Errorf("failed to create or update the deployment: %w", err)
		}

		deployment = &appsv1.Deployment{Name: dynamoComponentDeployment.Name, Namespace: dynamoComponentDeployment.Namespace}
		scaled, _, scaleErr := r.scaleDownWithoutRender(ctx, r.Client, dynamoComponentDeployment, deployment, *dynamoComponentDeployment.Spec.Replicas)
		if scaleErr != nil {
			return ComponentReconcileResult{}, fmt.Errorf("failed to create or update the deployment: %w", stderrors.Join(err, scaleErr))
		}
		result := ComponentReconcileResult{
			modified: scaled,
			status:   metav1.ConditionFalse,
			reason:   dcdReasonScaledDownWithoutRender,
			message:  fmt.Sprintf("Deployment scaled to 0 replicas without rendering its spec: %v", err),
			serviceReplicaStatus: &nvidiacomv1beta1.ComponentReplicaStatus{
				ComponentKind:     nvidiacomv1beta1.ComponentKindDeployment,
				ComponentNames:    []string{deployment.Name},
				RuntimeNamespace:  dynamo.GetDCDRuntimeNamespace(dynamoComponentDeployment),
				Replicas:          deployment.Status.Replicas,
				UpdatedReplicas:   deployment.Status.UpdatedReplicas,
				ReadyReplicas:     &deployment.Status.ReadyReplicas,
				AvailableReplicas: &deployment.Status.AvailableReplicas,
			},
		}
		if *dynamoComponentDeployment.Spec.Replicas > 0 {
			result.reason = dcdReasonReconciling
			result.message = fmt.Sprintf("Failed to render Deployment: %v", err)
			return result, err
		}
		return result, nil
	}

	logger.V(1).Info("Deployment sync completed",
		"deploymentModified", deploymentModified,
		"deploymentName", deployment.Name,
		"deploymentGeneration", deployment.Generation,
		"deploymentObservedGeneration", deployment.Status.ObservedGeneration,
		"deploymentReplicas", deployment.Status.Replicas,
		"deploymentUpdatedReplicas", deployment.Status.UpdatedReplicas,
		"deploymentAvailableReplicas", deployment.Status.AvailableReplicas,
		"deploymentReadyReplicas", deployment.Status.ReadyReplicas)

	ready := IsDeploymentReady(deployment)
	serviceReplicaStatus := &nvidiacomv1beta1.ComponentReplicaStatus{
		ComponentKind:     nvidiacomv1beta1.ComponentKindDeployment,
		ComponentNames:    []string{deployment.Name},
		RuntimeNamespace:  dynamo.GetDCDRuntimeNamespace(dynamoComponentDeployment),
		Replicas:          deployment.Status.Replicas,
		UpdatedReplicas:   deployment.Status.UpdatedReplicas,
		ReadyReplicas:     &deployment.Status.ReadyReplicas,
		AvailableReplicas: &deployment.Status.AvailableReplicas,
	}
	applyComponentRuntimeStatus(serviceReplicaStatus, dynamo.ResolveComponentRuntimeStatus(
		&deployment.Spec.Template.Spec,
		deployment.Spec.Template.Annotations,
	))
	gpuShape, err := dynamo.ResolveGPUShape(
		ctx,
		r.Client,
		dynamoComponentDeployment.Namespace,
		&dynamoComponentDeployment.Spec.DynamoComponentDeploymentSharedSpec,
		[]dynamo.PodSpecMultiplicity{{PodSpec: &deployment.Spec.Template.Spec, Count: 1}},
	)
	if err != nil {
		return ComponentReconcileResult{}, fmt.Errorf("resolve Deployment GPU shape: %w", err)
	}
	gpuShapeStatus := &gpuShape

	if ready {
		return ComponentReconcileResult{
			modified:             deploymentModified,
			status:               metav1.ConditionTrue,
			reason:               "DeploymentReady",
			message:              "Deployment is ready",
			serviceReplicaStatus: serviceReplicaStatus,
			gpuShape:             gpuShapeStatus,
		}, nil
	}
	crashLoop, crashLooping, err := podcontroller.FindDeploymentCrashLoop(ctx, r.Client, deployment)
	if err != nil {
		return ComponentReconcileResult{}, err
	}
	if crashLooping {
		return ComponentReconcileResult{
			modified:             deploymentModified,
			status:               metav1.ConditionFalse,
			reason:               dcdReasonContainerCrashLooping,
			message:              crashLoop.String(),
			serviceReplicaStatus: serviceReplicaStatus,
			gpuShape:             gpuShapeStatus,
		}, nil
	}
	return ComponentReconcileResult{
		modified:             deploymentModified,
		status:               metav1.ConditionFalse,
		reason:               "DeploymentNotReady",
		message:              "Deployment is not ready",
		serviceReplicaStatus: serviceReplicaStatus,
		gpuShape:             gpuShapeStatus,
	}, nil
}

// reconcileLeaderWorkerSetResources syncs the selected LWS and removes unused controlled
// resources without deleting serving legacy groups before reporting workload status.
func (r *DynamoComponentDeploymentReconciler) reconcileLeaderWorkerSetResources(ctx context.Context, dynamoComponentDeployment *nvidiacomv1beta1.DynamoComponentDeployment) (ComponentReconcileResult, error) {
	// Reuse an existing supported or serving LWS so an operator upgrade does not restart it.
	selectedName := leaderworkerset.Name(dynamoComponentDeployment.Name)
	legacy := &leaderworkersetv1.LeaderWorkerSet{}
	legacyKey := types.NamespacedName{Name: legacyLeaderWorkerSetName(dynamoComponentDeployment.Name), Namespace: dynamoComponentDeployment.Namespace}
	if legacyKey.Name != selectedName {
		if err := r.Get(ctx, legacyKey, legacy); err == nil {
			if metav1.IsControlledBy(legacy, dynamoComponentDeployment) && preserveLegacyLeaderWorkerSet(legacy) {
				selectedName = legacy.Name
			}
		} else if !k8serrors.IsNotFound(err) {
			return ComponentReconcileResult{}, fmt.Errorf("failed to sync the LeaderWorkerSet: get legacy LeaderWorkerSet: %w", err)
		}
	}

	// Construct and sync the selected workload before cleaning up the unused name.
	leaderWorkerSetModified, lwsObj, err := commonController.SyncResource(ctx, r, dynamoComponentDeployment, markRenderErrors(func(ctx context.Context) (*leaderworkersetv1.LeaderWorkerSet, bool, error) {
		return r.generateLeaderWorkerSet(ctx, generateResourceOption{
			dynamoComponentDeployment: dynamoComponentDeployment,
		}, selectedName)
	}), commonController.WithPreservedListOrder(dynamo.DCDUsesOrderedEnvironment(dynamoComponentDeployment)),
		commonController.WithRemovedAnnotations(dcdScaleDownRecoveryAnnotation))
	if err != nil {
		if !scaleDownWithoutRenderApplies(dynamoComponentDeployment, err) {
			return ComponentReconcileResult{}, fmt.Errorf("failed to sync the LeaderWorkerSet: %w", err)
		}

		return r.reconcileUnrenderableLeaderWorkerSets(ctx, dynamoComponentDeployment, selectedName, err)
	}

	// Clean up the unused name after sync so later readiness changes still converge.
	if err := r.deleteUnselectedLeaderWorkerSet(ctx, dynamoComponentDeployment, lwsObj.Name); err != nil {
		return ComponentReconcileResult{}, fmt.Errorf("failed to delete the unused LeaderWorkerSet: %w", err)
	}

	lwsReplicaStatus := getLeaderWorkerSetReplicasStatus(lwsObj)
	lwsReplicaStatus.RuntimeNamespace = dynamo.GetDCDRuntimeNamespace(dynamoComponentDeployment)
	applyComponentRuntimeStatus(&lwsReplicaStatus, dynamo.ResolveComponentRuntimeStatus(
		&lwsObj.Spec.LeaderWorkerTemplate.LeaderTemplate.Spec,
		lwsObj.Spec.LeaderWorkerTemplate.LeaderTemplate.Annotations,
	))
	groupSize := dynamoComponentDeployment.GetNumberOfNodes()
	gpuShape, err := dynamo.ResolveGPUShape(
		ctx,
		r.Client,
		dynamoComponentDeployment.Namespace,
		&dynamoComponentDeployment.Spec.DynamoComponentDeploymentSharedSpec,
		[]dynamo.PodSpecMultiplicity{
			{PodSpec: &lwsObj.Spec.LeaderWorkerTemplate.LeaderTemplate.Spec, Count: 1},
			{PodSpec: &lwsObj.Spec.LeaderWorkerTemplate.WorkerTemplate.Spec, Count: groupSize - 1},
		},
	)
	if err != nil {
		return ComponentReconcileResult{}, fmt.Errorf("resolve LeaderWorkerSet GPU shape: %w", err)
	}
	gpuShapeStatus := &gpuShape
	if IsLeaderWorkerSetReady(lwsObj) {
		return ComponentReconcileResult{
			modified:             leaderWorkerSetModified,
			status:               metav1.ConditionTrue,
			reason:               "LeaderWorkerSetReady",
			message:              "LeaderWorkerSet is ready",
			serviceReplicaStatus: &lwsReplicaStatus,
			gpuShape:             gpuShapeStatus,
		}, nil
	}

	return ComponentReconcileResult{
		modified:             leaderWorkerSetModified,
		status:               metav1.ConditionFalse,
		reason:               "LeaderWorkerSetNotReady",
		message:              "LeaderWorkerSet is not ready",
		serviceReplicaStatus: &lwsReplicaStatus,
		gpuShape:             gpuShapeStatus,
	}, nil
}

// reconcileUnrenderableLeaderWorkerSets shares the replica target between owned sets
// while preserving serving legacy groups and retrying the render failure.
func (r *DynamoComponentDeploymentReconciler) reconcileUnrenderableLeaderWorkerSets(ctx context.Context, dynamoComponentDeployment *nvidiacomv1beta1.DynamoComponentDeployment, selectedName string, renderErr error) (ComponentReconcileResult, error) {
	target := *dynamoComponentDeployment.Spec.Replicas
	// Stale child counts can permit recovery above the shared target without a conflict.
	// Read both uncached for positive targets; watches cannot fence the other child's write.
	reader := client.Reader(r.Client)
	if target > 0 && r.APIReader != nil {
		reader = r.APIReader
	}

	// Observe the selected set before choosing which workload to preserve.
	lwsObj := &leaderworkersetv1.LeaderWorkerSet{Name: selectedName, Namespace: dynamoComponentDeployment.Namespace}
	found := false
	if target > 0 {
		if err := reader.Get(ctx, client.ObjectKeyFromObject(lwsObj), lwsObj); err != nil {
			if !k8serrors.IsNotFound(err) {
				return ComponentReconcileResult{}, stderrors.Join(renderErr, err)
			}
		} else if err := commonController.CheckControllerOwnership(lwsObj, dynamoComponentDeployment, r.Scheme()); err != nil {
			return ComponentReconcileResult{}, stderrors.Join(renderErr, err)
		} else {
			found = true
		}
	}

	unused, unusedFound, readErr := r.getUnselectedLeaderWorkerSet(ctx, reader, dynamoComponentDeployment, selectedName)
	if readErr != nil && target > 0 {
		return ComponentReconcileResult{}, stderrors.Join(renderErr, readErr)
	}

	// Choose the serving set from the same observations that reserve its replica budget.
	preserveSelected := false
	if target > 0 {
		legacyName := legacyLeaderWorkerSetName(dynamoComponentDeployment.Name)
		preserveSelected = found && lwsObj.Name == legacyName && preserveLegacyLeaderWorkerSet(lwsObj)
		preserveUnused := unusedFound && unused.Name == legacyName && preserveLegacyLeaderWorkerSet(unused)
		if preserveUnused || (lwsObj.Name == legacyName && !preserveSelected && unusedFound) {
			lwsObj, unused = unused, lwsObj
			found, unusedFound = unusedFound, found
			preserveSelected = preserveUnused
		}
		preserveSelected = preserveSelected || (found && lwsObj.Status.ReadyReplicas > 0)
	}

	// Preserve the serving set by draining the unused set first.
	unusedScaled := false
	if unusedFound && preserveSelected {
		unusedScaled, readErr = r.reconcileWorkloadReplicasWithoutRender(ctx, dynamoComponentDeployment, unused, 0)
		if readErr != nil {
			return ComponentReconcileResult{}, stderrors.Join(renderErr, readErr)
		}
	}

	// Reserve the other owned set's remaining groups before recovering the selected set.
	selectedTarget := target
	if unusedFound {
		selectedTarget = max(0, target-ptr.Deref(unused.Spec.Replicas, 1))
	}
	var scaled bool
	var scaleErr error
	if target == 0 {
		scaled, found, scaleErr = r.scaleDownWithoutRender(ctx, reader, dynamoComponentDeployment, lwsObj, selectedTarget)
	} else if found {
		scaled, scaleErr = r.reconcileWorkloadReplicasWithoutRender(ctx, dynamoComponentDeployment, lwsObj, selectedTarget)
	}
	scaled = scaled || unusedScaled
	lwsReplicaStatus := nvidiacomv1beta1.ComponentReplicaStatus{
		ComponentKind:    nvidiacomv1beta1.ComponentKindLeaderWorkerSet,
		RuntimeNamespace: dynamo.GetDCDRuntimeNamespace(dynamoComponentDeployment),
	}
	if found {
		lwsReplicaStatus = getLeaderWorkerSetReplicasStatus(lwsObj)
		lwsReplicaStatus.RuntimeNamespace = dynamo.GetDCDRuntimeNamespace(dynamoComponentDeployment)
	}

	// Include the other owned name until its observed replicas have drained.
	scaleErr = stderrors.Join(scaleErr, readErr)
	if unusedFound {
		// A failed selected write leaves its replica budget uncertain until the cache catches up.
		if !preserveSelected && (target == 0 || (scaleErr == nil && unused.Annotations[dcdScaleDownRecoveryAnnotation] != "")) {
			var unusedScaled bool
			unusedTarget := target
			if found {
				unusedTarget = max(0, target-ptr.Deref(lwsObj.Spec.Replicas, 1))
			}
			unusedScaled, readErr = r.reconcileWorkloadReplicasWithoutRender(ctx, dynamoComponentDeployment, unused, unusedTarget)
			scaleErr = stderrors.Join(scaleErr, readErr)
			scaled = scaled || unusedScaled
		}
		lwsReplicaStatus.ComponentNames = append(lwsReplicaStatus.ComponentNames, unused.Name)
		lwsReplicaStatus.Replicas += unused.Status.Replicas
		lwsReplicaStatus.UpdatedReplicas += unused.Status.UpdatedReplicas
		lwsReplicaStatus.ReadyReplicas = new(ptr.Deref(lwsReplicaStatus.ReadyReplicas, 0) + unused.Status.ReadyReplicas)
	}

	result := ComponentReconcileResult{
		modified:             scaled,
		status:               metav1.ConditionFalse,
		reason:               dcdReasonScaledDownWithoutRender,
		message:              fmt.Sprintf("LeaderWorkerSet scaled to 0 replicas without rendering its spec: %v", renderErr),
		serviceReplicaStatus: &lwsReplicaStatus,
	}
	if scaleErr != nil || *dynamoComponentDeployment.Spec.Replicas > 0 {
		result.reason = dcdReasonReconciling
		result.message = fmt.Sprintf("Failed to render LeaderWorkerSet: %v", renderErr)
		return result, stderrors.Join(renderErr, scaleErr)
	}
	return result, nil
}

func (r *DynamoComponentDeploymentReconciler) setStatusConditionAndServiceReplicaStatus(ctx context.Context, dynamoComponentDeployment *nvidiacomv1beta1.DynamoComponentDeployment, componentReconcileResult ComponentReconcileResult, reconciled bool) error {
	if componentReconcileResult.serviceReplicaStatus != nil {
		componentReconcileResult.serviceReplicaStatus.GPUsPerEngine = nil
		componentReconcileResult.serviceReplicaStatus.GPUsPerReplica = nil
		if componentReconcileResult.gpuShape != nil {
			componentReconcileResult.serviceReplicaStatus.GPUsPerEngine = new(componentReconcileResult.gpuShape.GPUsPerEngine)
			componentReconcileResult.serviceReplicaStatus.GPUsPerReplica = new(componentReconcileResult.gpuShape.GPUsPerReplica)
		}
	}

	availableCondition := metav1.Condition{
		Type:               nvidiacomv1beta1.DynamoComponentDeploymentConditionTypeAvailable,
		ObservedGeneration: dynamoComponentDeployment.Generation,
		Status:             componentReconcileResult.status,
		Reason:             componentReconcileResult.reason,
		Message:            componentReconcileResult.message,
	}

	var componentReadyReason, componentReadyMessage string
	if componentReconcileResult.status == metav1.ConditionTrue {
		componentReadyReason = "ComponentReady"
		componentReadyMessage = "DynamoComponent is ready"
	} else {
		componentReadyReason = "ComponentNotReady"
		componentReadyMessage = "DynamoComponent is not ready"
	}

	componentReadyCondition := metav1.Condition{
		Type:               nvidiacomv1beta1.DynamoComponentDeploymentConditionTypeDynamoComponentReady,
		ObservedGeneration: dynamoComponentDeployment.Generation,
		Status:             componentReconcileResult.status,
		Reason:             componentReadyReason,
		Message:            componentReadyMessage,
	}

	meta.SetStatusCondition(&dynamoComponentDeployment.Status.Conditions, availableCondition)
	meta.SetStatusCondition(&dynamoComponentDeployment.Status.Conditions, componentReadyCondition)
	dynamoComponentDeployment.Status.Component = componentReconcileResult.serviceReplicaStatus
	if reconciled {
		dynamoComponentDeployment.Status.ObservedGeneration = dynamoComponentDeployment.Generation
	}

	err := r.Status().Update(ctx, dynamoComponentDeployment)
	if err != nil {
		return fmt.Errorf("failed to update DynamoComponentDeployment status: %w", err)
	}
	return nil
}

func (r *DynamoComponentDeploymentReconciler) clearDCDComponentProjections(ctx context.Context, req ctrl.Request) error {
	dcd := &nvidiacomv1beta1.DynamoComponentDeployment{}
	if err := r.Get(ctx, req.NamespacedName, dcd); err != nil {
		return err
	}
	if dcd.Status.Component == nil ||
		(dcd.Status.Component.GPUsPerEngine == nil &&
			dcd.Status.Component.GPUsPerReplica == nil &&
			dcd.Status.Component.ServedModelName == "" &&
			dcd.Status.Component.RuntimeComponentName == "" &&
			dcd.Status.Component.GPUPowerLimitWatts == nil) {
		return nil
	}
	original := dcd.DeepCopy()
	dcd.Status.Component.GPUsPerEngine = nil
	dcd.Status.Component.GPUsPerReplica = nil
	dcd.Status.Component.ServedModelName = ""
	dcd.Status.Component.RuntimeComponentName = ""
	dcd.Status.Component.GPUPowerLimitWatts = nil
	return r.Status().Patch(ctx, dcd, client.MergeFrom(original))
}

// dcdReasonScaledDownWithoutRender reports a DCD whose workload was scaled to
// zero even though its spec failed to render.
const dcdReasonScaledDownWithoutRender = "ScaledDownWithoutRender"

// workloadRenderError marks a workload sync that failed while rendering, before any write.
type workloadRenderError struct{ error }

func (e workloadRenderError) Unwrap() error { return e.error }

func markRenderErrors[T client.Object](generate commonController.ResourceGenerator[T]) commonController.ResourceGenerator[T] {
	return func(ctx context.Context) (T, bool, error) {
		resource, toDelete, err := generate(ctx)
		if err != nil {
			if _, failedRead := stderrors.AsType[workloadDependencyReadError](err); failedRead {
				return resource, toDelete, err
			}
			return resource, toDelete, workloadRenderError{err}
		}
		return resource, toDelete, nil
	}
}

// scaleDownWithoutRenderApplies reports whether a failed workload sync may still
// lower the workload to the DCD's explicit replicas. Only render failures qualify;
// API errors stay retryable.
func scaleDownWithoutRenderApplies(dcd *nvidiacomv1beta1.DynamoComponentDeployment, syncErr error) bool {
	var renderErr workloadRenderError
	return dcd.Spec.Replicas != nil && stderrors.As(syncErr, &renderErr)
}

// scaleDownWithoutRender lowers an owned workload or recovers a canceled drain
// without rendering; workload names the object and receives its live state.
// It reports whether it patched the workload and whether it found an owned workload.
func (r *DynamoComponentDeploymentReconciler) scaleDownWithoutRender(ctx context.Context, reader client.Reader, dcd *nvidiacomv1beta1.DynamoComponentDeployment, workload client.Object, target int32) (bool, bool, error) {
	if err := reader.Get(ctx, client.ObjectKeyFromObject(workload), workload); err != nil {
		return false, false, client.IgnoreNotFound(err)
	}
	if err := commonController.CheckControllerOwnership(workload, dcd, r.Scheme()); err != nil {
		return false, false, err
	}
	modified, err := r.reconcileWorkloadReplicasWithoutRender(ctx, dcd, workload, target)
	return modified, true, err
}

const dcdScaleDownRecoveryAnnotation = "nvidia.com/render-failure-scale-down"

type workloadScaleDownRecovery struct {
	Generation int64 `json:"generation"`
	Replicas   int32 `json:"replicas"`
}

// reconcileWorkloadReplicasWithoutRender lowers a live workload, or restores replicas removed by an
// earlier generation's canceled drain. Both changes use the observed resourceVersion.
func (r *DynamoComponentDeploymentReconciler) reconcileWorkloadReplicasWithoutRender(ctx context.Context, dcd *nvidiacomv1beta1.DynamoComponentDeployment, workload client.Object, target int32) (bool, error) {
	var liveReplicas *int32
	switch w := workload.(type) {
	case *appsv1.Deployment:
		liveReplicas = w.Spec.Replicas
	case *leaderworkersetv1.LeaderWorkerSet:
		liveReplicas = w.Spec.Replicas
	default:
		return false, fmt.Errorf("cannot scale %T without rendering", workload)
	}
	// Remember the first replica count in this drain so a later generation can cancel it.
	live := ptr.Deref(liveReplicas, 1)
	recovery := workloadScaleDownRecovery{Generation: dcd.Generation, Replicas: live}
	marker := workload.GetAnnotations()[dcdScaleDownRecoveryAnnotation]
	if marker != "" {
		if err := json.Unmarshal([]byte(marker), &recovery); err != nil {
			return false, fmt.Errorf("read workload scale-down recovery: %w", err)
		}
		if dcd.Generation < recovery.Generation {
			return false, nil
		}
	}

	// Restore only replicas that this fallback removed, after the desired generation changed.
	if live < target {
		if marker == "" || dcd.Generation <= recovery.Generation {
			return false, nil
		}
		target = min(target, recovery.Replicas)
		if live >= target {
			return false, nil
		}
	} else if live == target {
		return false, nil
	} else if dcd.Generation > recovery.Generation {
		recovery = workloadScaleDownRecovery{Generation: dcd.Generation, Replicas: max(recovery.Replicas, live)}
	}

	// Fence the replica count and recovery marker with the same child observation.
	markerBytes, err := json.Marshal(recovery)
	if err != nil {
		return false, err
	}
	patch := fmt.Appendf(nil, `{"metadata":{"resourceVersion":%q,"annotations":{%q:%q}},"spec":{"replicas":%d}}`, workload.GetResourceVersion(), dcdScaleDownRecoveryAnnotation, markerBytes, target)
	if err := r.Patch(ctx, workload, client.RawPatch(types.MergePatchType, patch)); err != nil {
		return false, err
	}
	return true, nil
}

func getLeaderWorkerSetReplicasStatus(leaderWorkerSet *leaderworkersetv1.LeaderWorkerSet) nvidiacomv1beta1.ComponentReplicaStatus {
	return nvidiacomv1beta1.ComponentReplicaStatus{
		ComponentKind:   nvidiacomv1beta1.ComponentKindLeaderWorkerSet,
		ComponentNames:  []string{leaderWorkerSet.Name},
		Replicas:        leaderWorkerSet.Status.Replicas,
		UpdatedReplicas: leaderWorkerSet.Status.UpdatedReplicas,
		ReadyReplicas:   &leaderWorkerSet.Status.ReadyReplicas,
	}
}

// IsLeaderWorkerSetReady determines if a LeaderWorkerSet is fully ready and available
func IsLeaderWorkerSetReady(leaderWorkerSet *leaderworkersetv1.LeaderWorkerSet) bool {
	if leaderWorkerSet == nil {
		return false
	}

	desiredReplicas := int32(1)
	if leaderWorkerSet.Spec.Replicas != nil {
		desiredReplicas = *leaderWorkerSet.Spec.Replicas
	}

	// Special case: if no replicas are desired, the LeaderWorkerSet is considered ready
	if desiredReplicas == 0 {
		return true
	}

	status := leaderWorkerSet.Status

	if status.ReadyReplicas < desiredReplicas {
		return false
	}

	// Look for the Available condition specifically - this is defined in the CRD for LeaderWorkerSet
	for _, cond := range leaderWorkerSet.Status.Conditions {
		if cond.Type == string(leaderworkersetv1.LeaderWorkerSetAvailable) {
			return cond.Status == metav1.ConditionTrue
		}
	}

	return false
}

func checkMainContainer(spec *corev1.PodSpec) error {

	if len(spec.Containers) == 0 {
		return errors.New("No containers found in pod spec")
	}

	mainContainerFound := false
	for _, container := range spec.Containers {
		if container.Name != commonconsts.MainContainerName {
			continue
		}

		if len(container.Command) == 0 {
			return errors.New("container Command cannot be nil for LWS pod")
		}

		if len(container.Args) == 0 {
			return errors.New("container Args cannot be empty for LWS pod")
		}

		mainContainerFound = true
		break
	}

	if !mainContainerFound {
		return errors.New("main container not found in pod spec")
	}

	return nil
}

// generateLeaderWorkerSet creates a single LeaderWorkerSet resource from the DynamoComponentDeployment
// using the name selected by reconciliation and the desired replica count for native scaling.
func (r *DynamoComponentDeploymentReconciler) generateLeaderWorkerSet(ctx context.Context, opt generateResourceOption, selectedName string) (*leaderworkersetv1.LeaderWorkerSet, bool, error) {
	logs := log.FromContext(ctx)
	logs.Info("Generating LeaderWorkerSet")

	leaderPodTemplateSpec, workerPodTemplateSpec, err := r.workloadRenderer().renderMultinodePodTemplateSpecs(ctx, opt.dynamoComponentDeployment)
	if err != nil {
		return nil, false, errors.Wrap(err, "generateLeaderWorkerSet: failed to render multinode pod templates")
	}

	return leaderworkerset.Render(opt.dynamoComponentDeployment, selectedName, metav1.ObjectMeta{Labels: dynamo.GetDCDKubeLabels(opt.dynamoComponentDeployment)}, leaderPodTemplateSpec, workerPodTemplateSpec), false, nil
}

// Pod label controller-revision-hash=<statefulset>-<10-char hash> must fit 63 chars, and LWS
// names its StatefulSets <lws> and <lws>-<groupIndex>, so the LWS name leaves room for both.
const (
	maxLeaderWorkerSetLabelValueLength  = 63
	leaderWorkerSetRevisionHashLength   = 10
	leaderWorkerSetRevisionSuffixLength = 2*len("-") + leaderWorkerSetRevisionHashLength
	maxLegacyLeaderWorkerSetGroupDigits = len("9")
	maxLegacyLeaderWorkerSetNameLength  = maxLeaderWorkerSetLabelValueLength - leaderWorkerSetRevisionSuffixLength - maxLegacyLeaderWorkerSetGroupDigits
	legacyLeaderWorkerSetNameSuffix     = "-0"
)

// legacyLeaderWorkerSetName matches the name used by earlier operators.
func legacyLeaderWorkerSetName(workloadName string) string {
	return workloadName + legacyLeaderWorkerSetNameSuffix
}

// preserveLegacyLeaderWorkerSet avoids renaming previously supported workloads and
// keeps any serving groups alive when a longer name happens to have a short revision hash.
func preserveLegacyLeaderWorkerSet(legacy *leaderworkersetv1.LeaderWorkerSet) bool {
	return len(legacy.Name) <= maxLegacyLeaderWorkerSetNameLength || legacy.Status.ReadyReplicas > 0
}

// getUnselectedLeaderWorkerSet reads the DCD's LWS under the name that was not selected.
// found is false when both names are the same, the LWS is missing, or the DCD does not control it.
func (r *DynamoComponentDeploymentReconciler) getUnselectedLeaderWorkerSet(ctx context.Context, reader client.Reader, dcd *nvidiacomv1beta1.DynamoComponentDeployment, selectedName string) (unused *leaderworkersetv1.LeaderWorkerSet, found bool, err error) {
	legacyName := legacyLeaderWorkerSetName(dcd.Name)
	boundedName := leaderworkerset.Name(dcd.Name)
	if legacyName == boundedName {
		return nil, false, nil
	}

	// If serving legacy groups won selection, the bounded replacement is the unused name.
	unusedName := legacyName
	if selectedName == legacyName {
		unusedName = boundedName
	}
	unused = &leaderworkersetv1.LeaderWorkerSet{}
	if err := reader.Get(ctx, types.NamespacedName{Name: unusedName, Namespace: dcd.Namespace}, unused); err != nil {
		return nil, false, client.IgnoreNotFound(err)
	}
	if !metav1.IsControlledBy(unused, dcd) {
		return nil, false, nil
	}
	return unused, true, nil
}

// deleteUnselectedLeaderWorkerSet removes the unused controlled LWS after the selected
// resource syncs. It preserves serving legacy groups; dcd must be non-nil.
func (r *DynamoComponentDeploymentReconciler) deleteUnselectedLeaderWorkerSet(ctx context.Context, dcd *nvidiacomv1beta1.DynamoComponentDeployment, selectedName string) error {
	unused, found, err := r.getUnselectedLeaderWorkerSet(ctx, r.Client, dcd, selectedName)
	if err != nil || !found {
		return err
	}
	if unused.Name == legacyLeaderWorkerSetName(dcd.Name) && preserveLegacyLeaderWorkerSet(unused) {
		return nil
	}
	log.FromContext(ctx).Info("Deleting unused LeaderWorkerSet after workload selection", "name", unused.Name)

	// Reject deletion if the checked resource's ownership or readiness has changed.
	return client.IgnoreNotFound(r.Delete(ctx, unused, client.Preconditions{
		UID: &unused.UID, ResourceVersion: &unused.ResourceVersion,
	}))
}

func (r *DynamoComponentDeploymentReconciler) FinalizeResource(ctx context.Context, dynamoComponentDeployment *nvidiacomv1beta1.DynamoComponentDeployment) error {
	logger := log.FromContext(ctx)
	logger.Info("Finalizing the DynamoComponentDeployment", "dynamoComponentDeployment", dynamoComponentDeployment)

	return nil
}

// IsDeploymentReady determines if a Kubernetes Deployment is fully ready and available.
// It checks various status fields to ensure all replicas are available and the deployment
// configuration has been fully applied.
func IsDeploymentReady(deployment *appsv1.Deployment) bool {
	if deployment == nil {
		return false
	}
	// Paused deployments should not be considered ready
	if deployment.Spec.Paused {
		return false
	}
	// Default to 1 replica if not specified
	desiredReplicas := int32(1)
	if deployment.Spec.Replicas != nil {
		desiredReplicas = *deployment.Spec.Replicas
	}
	// Special case: if no replicas are desired, the deployment is considered ready
	if desiredReplicas == 0 {
		return true
	}
	status := deployment.Status
	// Check all basic status requirements:
	// 1. ObservedGeneration: Deployment controller has observed the latest configuration
	// 2. UpdatedReplicas: All replicas have been updated to the latest version
	// 3. AvailableReplicas: All desired replicas are available (schedulable and healthy)
	// 4. Replicas: Total replicas equals desired (no surge pods remaining from rolling update)
	if status.ObservedGeneration < deployment.Generation ||
		status.UpdatedReplicas < desiredReplicas ||
		status.AvailableReplicas < desiredReplicas ||
		status.Replicas != desiredReplicas {
		return false
	}
	// Finally, check for the DeploymentAvailable condition
	// This is Kubernetes' own assessment that the deployment is available
	for _, cond := range deployment.Status.Conditions {
		if cond.Type == appsv1.DeploymentAvailable && cond.Status == corev1.ConditionTrue {
			return true
		}
	}
	// If we get here, the basic checks passed but the Available condition wasn't found
	return false
}

func (r *DynamoComponentDeploymentReconciler) setStatusConditions(ctx context.Context, req ctrl.Request, conditions ...metav1.Condition) (dynamoComponentDeployment *nvidiacomv1beta1.DynamoComponentDeployment, err error) {
	dynamoComponentDeployment = &nvidiacomv1beta1.DynamoComponentDeployment{}
	maxRetries := 3
	for range maxRetries - 1 {
		if err = r.Get(ctx, req.NamespacedName, dynamoComponentDeployment); err != nil {
			err = errors.Wrap(err, "Failed to re-fetch DynamoComponentDeployment")
			return
		}
		for _, condition := range conditions {
			meta.SetStatusCondition(&dynamoComponentDeployment.Status.Conditions, condition)
		}
		if err = r.Status().Update(ctx, dynamoComponentDeployment); err != nil {
			if k8serrors.IsConflict(err) {
				time.Sleep(100 * time.Millisecond)
				continue
			}
			break
		} else {
			break
		}
	}
	if err != nil {
		err = errors.Wrap(err, "Failed to update DynamoComponentDeployment status")
		return
	}
	if err = r.Get(ctx, req.NamespacedName, dynamoComponentDeployment); err != nil {
		err = errors.Wrap(err, "Failed to re-fetch DynamoComponentDeployment")
		return
	}
	return
}

func (r *DynamoComponentDeploymentReconciler) createOrUpdateOrDeleteDeployments(ctx context.Context, opt generateResourceOption) (bool, *appsv1.Deployment, error) {
	modified, depl, err := commonController.SyncResource(ctx, r, opt.dynamoComponentDeployment, markRenderErrors(func(ctx context.Context) (*appsv1.Deployment, bool, error) {
		return r.generateDeployment(ctx, opt)
	}), commonController.WithPreservedListOrder(dynamo.DCDUsesOrderedEnvironment(opt.dynamoComponentDeployment)),
		commonController.WithRemovedAnnotations(dcdScaleDownRecoveryAnnotation))
	if err != nil {
		return false, nil, errors.Wrap(err, "create or update deployment")
	}
	return modified, depl, nil
}

func getResourceAnnotations(dynamoComponentDeployment *nvidiacomv1beta1.DynamoComponentDeployment) map[string]string {
	resourceAnnotations := map[string]string{}
	if dynamoComponentDeployment != nil {
		maps.Copy(resourceAnnotations, dynamo.GetDCDPreservedAlphaAnnotations(dynamoComponentDeployment))
		maps.Copy(resourceAnnotations, dynamo.GetPodTemplateAnnotations(&dynamoComponentDeployment.Spec.DynamoComponentDeploymentSharedSpec))
	}

	return resourceAnnotations
}

func (r *DynamoComponentDeploymentReconciler) createOrUpdateOrDeleteServices(ctx context.Context, opt generateResourceOption) (bool, error) {
	modified, _, err := commonController.SyncResource(ctx, r, opt.dynamoComponentDeployment, func(ctx context.Context) (*corev1.Service, bool, error) {
		return r.generateService(ctx, opt)
	})
	if err != nil {
		return false, err
	}
	return modified, nil
}

func (r *DynamoComponentDeploymentReconciler) createOrUpdateOrDeleteIngress(ctx context.Context, opt generateResourceOption) (bool, error) {
	modified, _, err := commonController.SyncResource(ctx, r, opt.dynamoComponentDeployment, func(ctx context.Context) (*networkingv1.Ingress, bool, error) {
		return r.generateIngress(ctx, opt)
	})
	if err != nil {
		return false, err
	}
	if r.Config.Ingress.UseVirtualService() {
		modified_, _, err := commonController.SyncResource(ctx, r, opt.dynamoComponentDeployment, func(ctx context.Context) (*networkingv1beta1.VirtualService, bool, error) {
			return r.generateVirtualService(ctx, opt)
		})
		if err != nil {
			return false, err
		}
		return modified || modified_, nil
	}
	return modified, nil
}

func (r *DynamoComponentDeploymentReconciler) generateIngress(ctx context.Context, opt generateResourceOption) (*networkingv1.Ingress, bool, error) {
	log := log.FromContext(ctx)
	log.Info("Starting generateIngress")

	ingressSpec, hasIngressSpec, err := r.dcdIngressSpec(opt.dynamoComponentDeployment)
	if err != nil {
		return nil, false, err
	}
	ingress := &networkingv1.Ingress{
		Name:      dynamo.NormalizeKubeResourceName(opt.dynamoComponentDeployment.Name),
		Namespace: opt.dynamoComponentDeployment.Namespace,
	}

	if !hasIngressSpec || !ingressSpec.Enabled || ingressSpec.IngressControllerClassName == nil {
		log.Info("Ingress is not enabled")
		return ingress, true, nil
	}
	return dynamo.GenerateComponentIngress(ctx, opt.dynamoComponentDeployment.Name, opt.dynamoComponentDeployment.Namespace, ingressSpec), false, nil
}

func (r *DynamoComponentDeploymentReconciler) generateVirtualService(ctx context.Context, opt generateResourceOption) (*networkingv1beta1.VirtualService, bool, error) {
	log := log.FromContext(ctx)
	log.Info("Starting generateVirtualService")

	ingressSpec, hasIngressSpec, err := r.dcdIngressSpec(opt.dynamoComponentDeployment)
	if err != nil {
		return nil, false, err
	}
	vs := &networkingv1beta1.VirtualService{
		Name:      dynamo.NormalizeKubeResourceName(opt.dynamoComponentDeployment.Name),
		Namespace: opt.dynamoComponentDeployment.Namespace,
	}

	if !hasIngressSpec || !ingressSpec.IsVirtualServiceEnabled() {
		log.Info("VirtualService is not enabled")
		return vs, true, nil
	}
	return dynamo.GenerateComponentVirtualService(ctx, opt.dynamoComponentDeployment.Name, opt.dynamoComponentDeployment.Namespace, ingressSpec), false, nil
}

func preservedAlphaIngressSpec(dcd *nvidiacomv1beta1.DynamoComponentDeployment) (dynamo.IngressSpec, bool, error) {
	return dynamo.GetDCDPreservedAlphaIngressSpec(dcd)
}

func (r *DynamoComponentDeploymentReconciler) dcdIngressSpec(dcd *nvidiacomv1beta1.DynamoComponentDeployment) (dynamo.IngressSpec, bool, error) {
	ingressSpec, ok, err := preservedAlphaIngressSpec(dcd)
	if err != nil || ok {
		return ingressSpec, ok, err
	}
	if dcd == nil || !dcd.IsFrontendComponent() {
		return dynamo.IngressSpec{}, false, nil
	}
	parentDGDName := dcd.GetParentGraphDeploymentName()
	if parentDGDName == "" && dcd.Labels != nil {
		parentDGDName = dcd.Labels[commonconsts.KubeLabelDynamoGraphDeploymentName]
	}
	if parentDGDName == "" {
		return dynamo.IngressSpec{}, false, nil
	}
	if r == nil || r.Config == nil {
		return dynamo.IngressSpec{}, false, nil
	}
	parentDGD := &nvidiacomv1beta1.DynamoGraphDeployment{
		Name:      parentDGDName,
		Namespace: dcd.Namespace,
	}
	return dynamo.GenerateDefaultIngressSpec(parentDGD, r.Config.Ingress), true, nil
}

//nolint:nakedret
func (r *DynamoComponentDeploymentReconciler) generateDeployment(ctx context.Context, opt generateResourceOption) (kubeDeployment *appsv1.Deployment, toDelete bool, err error) {
	annotations := dynamo.GetDCDKubeAnnotations(opt.dynamoComponentDeployment)

	renderer := r.workloadRenderer()
	containerGPUs := renderer.containerGPUCount(ctx, opt.dynamoComponentDeployment)
	// nolint: staticcheck
	podTemplateSpec, err := renderer.generatePodTemplateSpec(ctx, opt.dynamoComponentDeployment, dynamo.RoleMain, containerGPUs)
	if err != nil {
		return
	}

	maxSurge, maxUnavailable := getDeploymentRollingUpdateMaxSurgeAndMaxUnavailable(annotations)

	strategy := appsv1.DeploymentStrategy{
		Type: appsv1.RollingUpdateDeploymentStrategyType,
		RollingUpdate: &appsv1.RollingUpdateDeployment{
			MaxSurge:       &maxSurge,
			MaxUnavailable: &maxUnavailable,
		},
	}

	if deploymentStrategyFromAnnotations(getResourceAnnotations(opt.dynamoComponentDeployment)) == common.DeploymentStrategyRecreate {
		strategy = appsv1.DeploymentStrategy{
			Type: appsv1.RecreateDeploymentStrategyType,
		}
	}

	kubeDeployment = componentdeployment.Render(opt.dynamoComponentDeployment, metav1.ObjectMeta{Labels: dynamo.GetDCDKubeLabels(opt.dynamoComponentDeployment), Annotations: annotations}, podTemplateSpec, strategy)

	return
}

func getDeploymentRollingUpdateMaxSurgeAndMaxUnavailable(annotations map[string]string) (intstr.IntOrString, intstr.IntOrString) {
	maxSurge := intstr.FromString("25%")
	maxUnavailable := intstr.FromString("25%")

	if annotations[KubeAnnotationDeploymentRollingUpdateMaxSurge] != "" {
		maxSurge = intstr.Parse(annotations[KubeAnnotationDeploymentRollingUpdateMaxSurge])
	}
	if annotations[KubeAnnotationDeploymentRollingUpdateMaxUnavailable] != "" {
		maxUnavailable = intstr.Parse(annotations[KubeAnnotationDeploymentRollingUpdateMaxUnavailable])
	}

	return maxSurge, maxUnavailable
}

type generateResourceOption struct {
	dynamoComponentDeployment *nvidiacomv1beta1.DynamoComponentDeployment
}

func (r *DynamoComponentDeploymentReconciler) generateService(ctx context.Context, opt generateResourceOption) (*corev1.Service, bool, error) {
	return r.workloadRenderer().generateService(ctx, opt.dynamoComponentDeployment)
}

// getDCDWorkloadComponentType returns the component type that should be
// rendered into pod metadata, env, and service selectors for this DCD. It keeps
// legacy-compatible worker generations as "worker" even when the v1beta1 DCD
// spec is represented as a more specific prefill/decode worker component.
func (r *DynamoComponentDeploymentReconciler) getDCDWorkloadComponentType(
	ctx context.Context,
	dcd *nvidiacomv1beta1.DynamoComponentDeployment,
) (string, error) {
	return r.workloadRenderer().getDCDWorkloadComponentType(ctx, dcd)
}

func hasLegacyWorkerSelector(labels map[string]string, componentType string) bool {
	if labels[commonconsts.KubeLabelDynamoComponentType] != commonconsts.ComponentTypeWorker {
		return false
	}
	if componentType != commonconsts.ComponentTypePrefill && componentType != commonconsts.ComponentTypeDecode {
		return false
	}
	subComponentType := labels[commonconsts.KubeLabelDynamoSubComponentType]
	return subComponentType == "" || subComponentType == componentType
}

// SetupWithManager sets up the controller with the Manager.
func (r *DynamoComponentDeploymentReconciler) SetupWithManager(mgr ctrl.Manager) error {
	controller, err := r.controllerBuilder(mgr)
	if err != nil {
		return err
	}
	return controller.Complete(r)
}

// controllerBuilder shares the production watches and indexes with instrumented reconcilers.
func (r *DynamoComponentDeploymentReconciler) controllerBuilder(mgr ctrl.Manager) (*builder.Builder, error) {
	if err := mgr.GetFieldIndexer().IndexField(
		context.Background(),
		&corev1.Pod{},
		podcontroller.SelectorIndex,
		podcontroller.SelectorIndexValues,
	); err != nil {
		return nil, fmt.Errorf("register Pod selector index: %w", err)
	}

	// Index native PodSnapshot references so dependency events can find affected DCDs.
	if r.RuntimeConfig.Gate.Enabled(features.Checkpoint) {
		if err := mgr.GetFieldIndexer().IndexField(
			context.Background(),
			&nvidiacomv1beta1.DynamoComponentDeployment{},
			dcdPodSnapshotRefIndex,
			dcdPodSnapshotRefIndexValues,
		); err != nil {
			return nil, fmt.Errorf("register DCD PodSnapshot reference index: %w", err)
		}
	}

	m := ctrl.NewControllerManagedBy(mgr).
		For(&nvidiacomv1beta1.DynamoComponentDeployment{}, builder.WithPredicates(commonController.GenerationOrDeletionChangedPredicate())).
		Named(commonconsts.ResourceTypeDynamoComponentDeployment).
		Owns(&appsv1.Deployment{}, builder.WithPredicates(predicate.Funcs{
			// ignore creation cause we don't want to be called again after we create the deployment
			CreateFunc:  func(ce event.CreateEvent) bool { return false },
			DeleteFunc:  func(de event.DeleteEvent) bool { return true },
			UpdateFunc:  func(de event.UpdateEvent) bool { return true },
			GenericFunc: func(ge event.GenericEvent) bool { return true },
		})).
		Watches(
			&corev1.Pod{},
			podcontroller.EnqueueOwners(podcontroller.DCDName),
			builder.WithPredicates(podcontroller.CrashLoopPredicate(podcontroller.DCDName)),
		).
		Owns(&corev1.Service{}, builder.WithPredicates(predicate.GenerationChangedPredicate{})).
		Owns(&networkingv1.Ingress{}, builder.WithPredicates(predicate.GenerationChangedPredicate{})).
		WithEventFilter(deploymentEventFilter(r.Config, r.RuntimeConfig))

	// Watch PodSnapshot changes that can unblock native DCD restore reconciliation.
	if r.RuntimeConfig.Gate.Enabled(features.Checkpoint) {
		m = m.Watches(
			&snapshotv1alpha1.PodSnapshot{},
			handler.EnqueueRequestsFromMapFunc(r.mapPodSnapshotToDCDRequests),
			builder.WithPredicates(predicate.ResourceVersionChangedPredicate{}),
		)
	}

	if r.RuntimeConfig.Gate.Enabled(features.DRA) {
		m = m.Watches(
			&resourcev1.ResourceClaim{},
			handler.EnqueueRequestsFromMapFunc(r.mapResourceClaimToDCDRequests),
			builder.WithPredicates(predicate.GenerationChangedPredicate{}),
		).Watches(
			&resourcev1.ResourceClaimTemplate{},
			handler.EnqueueRequestsFromMapFunc(r.mapResourceClaimTemplateToDCDRequests),
			builder.WithPredicates(predicate.GenerationChangedPredicate{}),
		).Watches(
			&resourcev1.DeviceClass{},
			handler.EnqueueRequestsFromMapFunc(r.mapDeviceClassToDCDRequests),
			builder.WithPredicates(predicate.GenerationChangedPredicate{}),
		)
	}

	if r.RuntimeConfig.Gate.Enabled(features.LWS) {
		m.Owns(&leaderworkersetv1.LeaderWorkerSet{}, builder.WithPredicates(predicate.Funcs{
			// ignore creation cause we don't want to be called again after we create the LeaderWorkerSet
			CreateFunc:  func(ce event.CreateEvent) bool { return false },
			DeleteFunc:  func(de event.DeleteEvent) bool { return true },
			UpdateFunc:  func(de event.UpdateEvent) bool { return true },
			GenericFunc: func(ge event.GenericEvent) bool { return true },
		}))
	}

	if r.Config.Ingress.UseVirtualService() {
		m.Owns(&networkingv1beta1.VirtualService{}, builder.WithPredicates(predicate.GenerationChangedPredicate{}))
	}
	m.Owns(&autoscalingv2.HorizontalPodAutoscaler{})
	return m, nil
}

func (r *DynamoComponentDeploymentReconciler) GetRecorder() events.EventRecorder {
	return r.Recorder
}
