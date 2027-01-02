// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package controller

import (
	"context"
	"fmt"

	v1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1alpha1"
	v1beta1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/client"
)

// dgdLPXHandoff owns only convergence of the generated child resource family.
// Build, Grove and scheduler lifecycles are exclusively the LPX controller's concern.
type dgdLPXHandoff struct {
	client client.Client
	reader client.Reader
}

// Reconcile requires a source that selects LPX.
func (r *dgdLPXHandoff) Reconcile(ctx context.Context, source *v1beta1.DynamoGraphDeployment) (*v1alpha1.LPXGraphDeployment, error) {
	child := &v1alpha1.LPXGraphDeployment{}
	err := r.client.Get(ctx, client.ObjectKeyFromObject(source), child)
	if err != nil && !apierrors.IsNotFound(err) {
		return nil, err
	}
	exists := err == nil
	if exists && !metav1.IsControlledBy(child, source) {
		return nil, fmt.Errorf("LPXGraphDeployment %q belongs to a different source; adoption is not supported", child.Name)
	}
	if exists && !child.DeletionTimestamp.IsZero() {
		return child, nil
	}

	restart := dynamo.LPXRestartToken(source, child.Annotations[dynamo.LPXRestartAnnotation])
	revision, err := dynamo.LPXInputRevision(source, restart)
	if err != nil {
		return nil, err
	}
	selection := dynamo.LPXRestartPending(source, child)
	if exists && selection == 0 && child.Spec.InputRevision == revision &&
		child.Annotations[dynamo.LPXRestartAnnotation] == restart {
		return child, nil
	}
	if r.reader != nil {
		latest := &v1beta1.DynamoGraphDeployment{}
		if err := r.reader.Get(ctx, client.ObjectKeyFromObject(source), latest); err != nil {
			return nil, err
		}
		if latest.ResourceVersion != source.ResourceVersion || latest.UID != source.UID || !latest.DeletionTimestamp.IsZero() {
			return nil, fmt.Errorf("DynamoGraphDeployment %q changed before LPX handoff", source.Name)
		}
	}
	if !exists {
		child = &v1alpha1.LPXGraphDeployment{
			Name: source.Name, Namespace: source.Namespace,
		}
		if err := ctrl.SetControllerReference(source, child, r.client.Scheme()); err != nil {
			return nil, err
		}
	}
	child.Spec.InputRevision = revision
	if selection != 0 || restart != "" && restart != child.Annotations[dynamo.LPXRestartAnnotation] {
		child.Spec.RestartGeneration = selection
		marker := fmt.Sprintf("%s/%d", dynamo.NewLPXRestartRevision(restart), selection)
		metav1.SetMetaDataAnnotation(&child.ObjectMeta, dynamo.LPXRestartRevisionAnnotation, marker)
	}
	metav1.SetMetaDataAnnotation(&child.ObjectMeta, dynamo.LPXRestartAnnotation, restart)
	if exists {
		err = r.client.Update(ctx, child)
	} else {
		err = r.client.Create(ctx, child)
	}
	return child, err
}
