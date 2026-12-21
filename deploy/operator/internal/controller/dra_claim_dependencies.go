/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package controller

import (
	"context"

	configv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/config/v1alpha1"
	nvidiacomv1beta1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	commonController "github.com/ai-dynamo/dynamo/deploy/operator/internal/controller_common"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dra"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo"
	corev1 "k8s.io/api/core/v1"
	resourcev1 "k8s.io/api/resource/v1"
	"k8s.io/apimachinery/pkg/api/meta"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/log"
	"sigs.k8s.io/controller-runtime/pkg/predicate"
)

// +kubebuilder:rbac:groups=resource.k8s.io,resources=resourceclaims,verbs=get;list;watch
// +kubebuilder:rbac:groups=resource.k8s.io,resources=deviceclasses,verbs=get;list;watch

func deploymentEventFilter(
	config *configv1alpha1.OperatorConfiguration,
	runtimeConfig *commonController.RuntimeConfig,
) predicate.Predicate {
	return predicate.NewPredicateFuncs(func(obj client.Object) bool {
		switch obj.(type) {
		case *resourcev1.DeviceClass, *resourcev1.ResourceSlice, *corev1.Node:
			return true
		}
		return commonController.NamespaceAllowed(config, runtimeConfig, obj, obj.GetNamespace())
	})
}

// componentReferencesDRAClaim reports whether any application or init container in the
// non-nil component references the named claim or claim template.
func componentReferencesDRAClaim(
	component *nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec,
	objectName string,
	template bool,
) bool {
	if component == nil {
		return false
	}
	for _, podTemplate := range dynamo.ComponentPodTemplates(component) {
		containerClaimNames := make(map[string]struct{})
		for _, container := range dra.AllContainers(&podTemplate.Spec) {
			for _, claim := range container.Resources.Claims {
				containerClaimNames[claim.Name] = struct{}{}
			}
		}
		if len(containerClaimNames) == 0 {
			continue
		}

		for _, podClaim := range podTemplate.Spec.ResourceClaims {
			if _, ok := containerClaimNames[podClaim.Name]; !ok {
				continue
			}
			if template && podClaim.ResourceClaimTemplateName != nil && *podClaim.ResourceClaimTemplateName == objectName {
				return true
			}
			if !template && podClaim.ResourceClaimName != nil && *podClaim.ResourceClaimName == objectName {
				return true
			}
		}
	}
	return false
}

// componentUsesDRAClaims reports whether any application or init container in the non-nil
// component references DRA claims.
func componentUsesDRAClaims(component *nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec) bool {
	if component == nil {
		return false
	}
	for _, podTemplate := range dynamo.ComponentPodTemplates(component) {
		for _, container := range dra.AllContainers(&podTemplate.Spec) {
			if len(container.Resources.Claims) > 0 {
				return true
			}
		}
	}
	return false
}

func (r *DynamoComponentDeploymentReconciler) mapResourceClaimToDCDRequests(
	ctx context.Context,
	obj client.Object,
) []ctrl.Request {
	return r.mapDRAClaimToDCDRequests(ctx, obj, false)
}

func (r *DynamoComponentDeploymentReconciler) mapResourceClaimTemplateToDCDRequests(
	ctx context.Context,
	obj client.Object,
) []ctrl.Request {
	return r.mapDRAClaimToDCDRequests(ctx, obj, true)
}

func (r *DynamoComponentDeploymentReconciler) mapDRAClaimToDCDRequests(
	ctx context.Context,
	obj client.Object,
	template bool,
) []ctrl.Request {
	deployments := &nvidiacomv1beta1.DynamoComponentDeploymentList{}
	if err := r.List(ctx, deployments, client.InNamespace(obj.GetNamespace())); err != nil {
		log.FromContext(ctx).Error(err, "Failed to list DynamoComponentDeployments for DRA claim event")
		return nil
	}

	requests := make([]ctrl.Request, 0)
	for i := range deployments.Items {
		deployment := &deployments.Items[i]
		if componentReferencesDRAClaim(&deployment.Spec.DynamoComponentDeploymentSharedSpec, obj.GetName(), template) {
			requests = append(requests, ctrl.Request{
				Namespace: deployment.Namespace,
				Name:      deployment.Name})
		}
	}
	return requests
}

func (r *DynamoComponentDeploymentReconciler) mapDeviceClassToDCDRequests(
	ctx context.Context,
	_ client.Object,
) []ctrl.Request {
	deployments := &nvidiacomv1beta1.DynamoComponentDeploymentList{}
	if err := r.List(ctx, deployments); err != nil {
		log.FromContext(ctx).Error(err, "Failed to list DynamoComponentDeployments for DeviceClass event")
		return nil
	}

	requests := make([]ctrl.Request, 0)
	for i := range deployments.Items {
		deployment := &deployments.Items[i]
		if commonController.NamespaceAllowed(r.Config, r.RuntimeConfig, deployment, deployment.Namespace) &&
			componentUsesDRAClaims(&deployment.Spec.DynamoComponentDeploymentSharedSpec) {
			requests = append(requests, ctrl.Request{
				Namespace: deployment.Namespace,
				Name:      deployment.Name})
		}
	}
	return requests
}

func (r *DynamoGraphDeploymentReconciler) mapResourceClaimToDGDRequests(
	ctx context.Context,
	obj client.Object,
) []ctrl.Request {
	return r.mapDRAClaimToDGDRequests(ctx, obj, false)
}

func (r *DynamoGraphDeploymentReconciler) mapResourceClaimTemplateToDGDRequests(
	ctx context.Context,
	obj client.Object,
) []ctrl.Request {
	return r.mapDRAClaimToDGDRequests(ctx, obj, true)
}

func (r *DynamoGraphDeploymentReconciler) mapDRAClaimToDGDRequests(
	ctx context.Context,
	obj client.Object,
	template bool,
) []ctrl.Request {
	deployments := &nvidiacomv1beta1.DynamoGraphDeploymentList{}
	if err := r.List(ctx, deployments, client.InNamespace(obj.GetNamespace())); err != nil {
		log.FromContext(ctx).Error(err, "Failed to list DynamoGraphDeployments for DRA claim event")
		return nil
	}

	requests := make([]ctrl.Request, 0)
	for i := range deployments.Items {
		deployment := &deployments.Items[i]
		if template && observesNetworking(deployment) {
			requests = append(requests, ctrl.Request{NamespacedName: client.ObjectKeyFromObject(deployment)})
			continue
		}
		for componentIndex := range deployment.Spec.Components {
			if componentReferencesDRAClaim(&deployment.Spec.Components[componentIndex], obj.GetName(), template) {
				requests = append(requests, ctrl.Request{
					Namespace: deployment.Namespace,
					Name:      deployment.Name})
				break
			}
		}
	}
	return requests
}

func (r *DynamoGraphDeploymentReconciler) mapDeviceClassToDGDRequests(
	ctx context.Context,
	obj client.Object,
) []ctrl.Request {
	deployments := &nvidiacomv1beta1.DynamoGraphDeploymentList{}
	if err := r.List(ctx, deployments, client.InNamespace(obj.GetNamespace())); err != nil {
		log.FromContext(ctx).Error(err, "Failed to list DynamoGraphDeployments for networking dependency")
		return nil
	}

	requests := make([]ctrl.Request, 0)
	for i := range deployments.Items {
		deployment := &deployments.Items[i]
		if !commonController.NamespaceAllowed(r.Config, r.RuntimeConfig, deployment, deployment.Namespace) {
			continue
		}
		if observesNetworking(deployment) {
			requests = append(requests, ctrl.Request{NamespacedName: client.ObjectKeyFromObject(deployment)})
			continue
		}
		if _, deviceClass := obj.(*resourcev1.DeviceClass); !deviceClass {
			continue
		}
		for componentIndex := range deployment.Spec.Components {
			if componentUsesDRAClaims(&deployment.Spec.Components[componentIndex]) {
				requests = append(requests, ctrl.Request{
					Namespace: deployment.Namespace,
					Name:      deployment.Name})
				break
			}
		}
	}
	return requests
}

// observesNetworking excludes legacy and ordinary graphs from cluster-wide wakeups.
// dgd must be non-nil.
func observesNetworking(dgd *nvidiacomv1beta1.DynamoGraphDeployment) bool {
	if dgd.Spec.Experimental != nil && dgd.Spec.Experimental.Networking != nil {
		return dgd.Spec.Experimental.Networking.ClassName == "high-speed"
	}
	c := meta.FindStatusCondition(dgd.Status.Conditions, networkingResolved)
	return c != nil && c.Reason != "AutoNoFabric"
}
