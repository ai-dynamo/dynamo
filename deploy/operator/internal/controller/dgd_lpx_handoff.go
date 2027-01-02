// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package controller

import (
	"context"
	"fmt"

	v1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1alpha1"
	v1beta1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo"
	grovev1alpha1 "github.com/ai-dynamo/grove/operator/api/core/v1alpha1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/meta"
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
	legacy, err := r.legacyRestart(ctx, source, child, restart, selection)
	if err != nil {
		return nil, err
	}
	if exists && !legacy && selection == 0 && child.Spec.InputRevision == revision &&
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
	if legacy {
		metav1.SetMetaDataAnnotation(&child.ObjectMeta, dynamo.LPXRestartRevisionAnnotation, fmt.Sprintf("legacy/%d", max(selection, dynamo.LPXRestartGeneration(child))))
	} else if selection != 0 || restart != "" && restart != child.Annotations[dynamo.LPXRestartAnnotation] {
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

func restartTemplates(ctx context.Context, reader client.Reader, child *v1alpha1.LPXGraphDeployment) (*grovev1alpha1.PodCliqueSet, error) {
	pcs := &grovev1alpha1.PodCliqueSet{}
	err := reader.Get(ctx, client.ObjectKey{Namespace: child.Namespace, Name: dynamo.PCSNameForLPX(child)}, pcs)
	if err != nil || !metav1.IsControlledBy(pcs, child) || !pcs.DeletionTimestamp.IsZero() {
		return nil, client.IgnoreNotFound(err)
	}
	return pcs, nil
}

func (r *dgdLPXHandoff) restartReader() client.Reader {
	if r.reader != nil {
		return r.reader
	}
	return r.client
}

func (r *dgdLPXHandoff) recordRestartSelection(ctx context.Context, source *v1beta1.DynamoGraphDeployment, status *v1beta1.DynamoGraphDeploymentStatus) error {
	previous, selected := source.Status.Restart, status.Restart
	if !source.HasLPXComponent() || selected == nil || selected.Phase != v1beta1.RestartPhaseRestarting || previous != nil && previous.ObservedID == selected.ObservedID {
		return nil
	}
	condition := metav1.Condition{Type: dynamo.LPXRestartSelected, Status: metav1.ConditionTrue, ObservedGeneration: source.Generation, Reason: "RestartSelected", Message: "Selected a restart for a graph with LPX components"}
	reader := r.restartReader()
	child := &v1alpha1.LPXGraphDeployment{}
	if err := reader.Get(ctx, client.ObjectKeyFromObject(source), child); client.IgnoreNotFound(err) != nil {
		return err
	} else if err == nil && metav1.IsControlledBy(child, source) && child.DeletionTimestamp.IsZero() {
		pcs, err := restartTemplates(ctx, reader, child)
		if err != nil {
			return err
		}
		if pcs != nil {
			for _, c := range pcs.Spec.Template.Cliques {
				if c.Annotations[consts.RestartAnnotation] != selected.ObservedID {
					condition.Reason = dynamo.LPXRestartTokenChanged
					break
				}
			}
		}
	}
	meta.SetStatusCondition(&status.Conditions, condition)
	return nil
}

func (r *dgdLPXHandoff) legacyRestart(ctx context.Context, source *v1beta1.DynamoGraphDeployment, child *v1alpha1.LPXGraphDeployment, restart string, selection int64) (bool, error) {
	if restart == "" || child.Annotations[dynamo.LPXRestartAnnotation] != restart || source.Status.Restart == nil || selection == 0 && dynamo.LPXRestartRevision(child.Annotations) == "" {
		return false, nil
	}
	for _, reader := range []client.Reader{r.client, r.reader} {
		if reader == nil {
			continue
		}
		pcs, err := restartTemplates(ctx, reader, child)
		if err != nil || pcs == nil || !dynamo.LPXLegacyRestart(source, child, pcs) {
			return false, err
		}
	}
	return true, nil
}
