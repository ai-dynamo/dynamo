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
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"maps"

	batchv1 "k8s.io/api/batch/v1"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/util/validation/field"
	"k8s.io/utils/ptr"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/controller/controllerutil"
	"sigs.k8s.io/controller-runtime/pkg/log"

	nvidiacomv1beta1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo"
)

const (
	// cudaGraphArchiveJobLabel marks the capture Jobs of CUDA graph archives.
	cudaGraphArchiveJobLabel = "nvidia.com/cuda-graph-archive-capture"
	// A capture loads the model and captures every graph once, like a
	// Snapshot capture.
	cudaGraphArchiveJobDeadlineSeconds = int64(3600)
	// One retry absorbs a transient pod failure; workers start natively
	// meanwhile.
	cudaGraphArchiveJobBackoffLimit = int32(1)
)

// dgdCUDAGraphArchivesReconciler keeps one capture Job per DGD component with
// a CUDA graph archive store. The Job runs the component's engine once in save
// mode. The engine keys its archive by its own fingerprint, so it either writes
// the archive into the store or exits at once when the store already holds it.
// Workers never wait for the Job: until the archive exists they capture their
// graphs normally.
type dgdCUDAGraphArchivesReconciler struct {
	dgdResourceSyncer
	// templates renders a component's engine as a single capture pod.
	templates *dgdCheckpointsReconciler
}

func newDGDCUDAGraphArchivesReconciler(
	syncer dgdResourceSyncer,
	templates *dgdCheckpointsReconciler,
) *dgdCUDAGraphArchivesReconciler {
	return &dgdCUDAGraphArchivesReconciler{dgdResourceSyncer: syncer, templates: templates}
}

// Reconcile creates the capture Job of every archived component's current
// engine and deletes the Jobs of engines the DGD no longer runs. dgd must not
// be nil.
func (r *dgdCUDAGraphArchivesReconciler) Reconcile(
	ctx context.Context,
	dgd *nvidiacomv1beta1.DynamoGraphDeployment,
) error {
	wanted := map[string]struct{}{}
	for i := range dgd.Spec.Components {
		component := &dgd.Spec.Components[i]
		archive := dynamo.GetCUDAGraphArchive(component)
		if archive == nil {
			continue
		}
		backend, err := checkpointBackendFramework(dgd, component)
		if err != nil {
			return fmt.Errorf("component %s: determine backend framework: %w", component.ComponentName, err)
		}
		path := field.NewPath("spec", "components").Index(i).Child("experimental", "cudaGraphArchive")
		if errs := dynamo.ValidateCUDAGraphArchive(archive, path, component, backend); len(errs) > 0 {
			return errs.ToAggregate()
		}
		// A separate pod cannot import this pod's GMS weights. Only the
		// read-only shadow can capture a matching layout for its replacements.
		if dynamo.IsIntraPodFailoverEnabled(component) {
			continue
		}
		job, err := r.desiredCaptureJob(dgd, component, archive, backend)
		if err != nil {
			return fmt.Errorf("component %s: CUDA graph archive capture Job: %w", component.ComponentName, err)
		}
		wanted[job.Name] = struct{}{}
		if err := r.ensureCaptureJob(ctx, dgd, job); err != nil {
			return err
		}
	}
	// Also remove the last Job when the field disappears or failover takes over.
	return r.deleteStaleCaptureJobs(ctx, dgd, wanted)
}

// desiredCaptureJob renders the component's engine as a save-mode Job. dgd,
// component, and archive must not be nil.
func (r *dgdCUDAGraphArchivesReconciler) desiredCaptureJob(
	dgd *nvidiacomv1beta1.DynamoGraphDeployment,
	component *nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec,
	archive *nvidiacomv1beta1.CUDAGraphArchiveSpec,
	backendFramework dynamo.BackendFramework,
) (*batchv1.Job, error) {
	template, err := r.templates.buildCheckpointJobPodTemplate(dgd, component, component.ComponentName, backendFramework)
	if err != nil {
		return nil, err
	}
	engine, err := findPodTemplateContainer(&template, consts.MainContainerName)
	if err != nil {
		return nil, err
	}
	// The save run exits before it starts the runtime or its health server.
	engine.LivenessProbe = nil
	engine.ReadinessProbe = nil
	engine.StartupProbe = nil
	if err := dynamo.MountCUDAGraphCaptureStore(&template.Spec, engine, archive); err != nil {
		return nil, err
	}

	labels := map[string]string{
		cudaGraphArchiveJobLabel:                  consts.KubeLabelValueTrue,
		consts.KubeLabelDynamoGraphDeploymentName: dgd.Name,
		consts.KubeLabelDynamoComponent:           component.ComponentName,
	}
	if template.Labels == nil {
		template.Labels = map[string]string{}
	}
	maps.Copy(template.Labels, labels)

	// The name follows the rendered engine, so any change to it runs a new
	// capture, and an unchanged engine is never captured twice.
	identity, err := json.Marshal(struct {
		Namespace string                 `json:"namespace"`
		DGD       string                 `json:"dgd"`
		UID       string                 `json:"uid"`
		Component string                 `json:"component"`
		Template  corev1.PodTemplateSpec `json:"template"`
	}{dgd.Namespace, dgd.Name, string(dgd.UID), component.ComponentName, template})
	if err != nil {
		return nil, fmt.Errorf("marshal capture identity: %w", err)
	}
	digest := sha256.Sum256(identity)

	return &batchv1.Job{
		ObjectMeta: metav1.ObjectMeta{
			Name:      "cuda-graph-archive-" + hex.EncodeToString(digest[:])[:16],
			Namespace: dgd.Namespace,
			Labels:    labels,
		},
		Spec: batchv1.JobSpec{
			BackoffLimit:          ptr.To(cudaGraphArchiveJobBackoffLimit),
			ActiveDeadlineSeconds: ptr.To(cudaGraphArchiveJobDeadlineSeconds),
			Template:              template,
		},
	}, nil
}

// ensureCaptureJob creates job unless it exists. A Job's spec is immutable
// and its name covers its spec, so an existing Job is already up to date.
func (r *dgdCUDAGraphArchivesReconciler) ensureCaptureJob(
	ctx context.Context,
	dgd *nvidiacomv1beta1.DynamoGraphDeployment,
	job *batchv1.Job,
) error {
	existing := &batchv1.Job{}
	err := r.Get(ctx, client.ObjectKeyFromObject(job), existing)
	if err == nil {
		if !metav1.IsControlledBy(existing, dgd) {
			return fmt.Errorf("job %s/%s exists and is not controlled by this DynamoGraphDeployment", job.Namespace, job.Name)
		}
		return nil
	}
	if !apierrors.IsNotFound(err) {
		return fmt.Errorf("get CUDA graph archive capture Job %s/%s: %w", job.Namespace, job.Name, err)
	}
	if err := controllerutil.SetControllerReference(dgd, job, r.Scheme()); err != nil {
		return fmt.Errorf("set owner of CUDA graph archive capture Job %s: %w", job.Name, err)
	}
	if err := r.Create(ctx, job); err != nil {
		return fmt.Errorf("create CUDA graph archive capture Job %s/%s: %w", job.Namespace, job.Name, err)
	}
	log.FromContext(ctx).Info("Created CUDA graph archive capture Job",
		"job", job.Name, "component", job.Labels[consts.KubeLabelDynamoComponent])
	r.GetRecorder().Eventf(dgd, job, corev1.EventTypeNormal, "CUDAGraphArchiveCapture", "Create",
		"Created Job %s to write the CUDA graph archive of component %s",
		job.Name, job.Labels[consts.KubeLabelDynamoComponent])
	return nil
}

// deleteStaleCaptureJobs deletes this DGD's capture Jobs that wanted does not
// name. Their archives stay in the store.
func (r *dgdCUDAGraphArchivesReconciler) deleteStaleCaptureJobs(
	ctx context.Context,
	dgd *nvidiacomv1beta1.DynamoGraphDeployment,
	wanted map[string]struct{},
) error {
	jobs := &batchv1.JobList{}
	if err := r.List(ctx, jobs, client.InNamespace(dgd.Namespace), client.MatchingLabels{
		cudaGraphArchiveJobLabel:                  consts.KubeLabelValueTrue,
		consts.KubeLabelDynamoGraphDeploymentName: dgd.Name,
	}); err != nil {
		return fmt.Errorf("list CUDA graph archive capture Jobs: %w", err)
	}
	for i := range jobs.Items {
		job := &jobs.Items[i]
		if _, keep := wanted[job.Name]; keep || !metav1.IsControlledBy(job, dgd) {
			continue
		}
		err := r.Delete(ctx, job,
			client.PropagationPolicy(metav1.DeletePropagationBackground),
			client.Preconditions{UID: &job.UID})
		if err != nil && !apierrors.IsNotFound(err) {
			return fmt.Errorf("delete stale CUDA graph archive capture Job %s: %w", job.Name, err)
		}
	}
	return nil
}
