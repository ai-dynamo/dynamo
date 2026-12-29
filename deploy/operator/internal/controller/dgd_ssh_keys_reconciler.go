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
	"errors"
	"fmt"

	nvidiacomv1beta1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	commonconsts "github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/features/compatibility"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/secret"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/controller/controllerutil"
	"sigs.k8s.io/controller-runtime/pkg/log"
)

const mpiSSHKeyCreatedAnnotation = commonconsts.KubeAnnotationMPISSHKeyCreated

var errMPISSHKeyPending = errors.New("waiting for MPI SSH key provisioning")

// dgdSSHKeysReconciler owns multinode MPI SSH key material: the shared namespace
// replica and, for gated DGDs, the DGD's own key pair.
type dgdSSHKeysReconciler struct {
	client     client.Client
	apiReader  client.Reader
	sharedName string
	manager    *secret.SSHKeyManager
}

// A nil apiReader uses kubeClient for reconcilers without a manager cache.
func newDGDSSHKeysReconciler(kubeClient client.Client, apiReader client.Reader, sharedName string, manager *secret.SSHKeyManager) *dgdSSHKeysReconciler {
	if apiReader == nil {
		apiReader = kubeClient
	}
	return &dgdSSHKeysReconciler{client: kubeClient, apiReader: apiReader, sharedName: sharedName, manager: manager}
}

func (r *dgdSSHKeysReconciler) Reconcile(
	ctx context.Context,
	dgd *nvidiacomv1beta1.DynamoGraphDeployment,
) error {
	if r.manager == nil {
		return nil
	}

	// Preserve namespace replication for every legacy multinode graph, including authored dependencies.
	if !compatibility.TRTLLMPerDGDMPISSHKey.Enabled(dgd.Annotations) {
		if !dgd.HasAnyMultinodeComponent() {
			return nil
		}
		return r.manager.EnsureAndReplicate(ctx, dgd.Namespace)
	}

	// Generated and authored workloads can coexist; authored references keep the shared replica.
	graphKey, sharedKey, err := r.requiredSecrets(dgd)
	if err != nil {
		return err
	}
	if sharedKey {
		if err := r.manager.EnsureAndReplicate(ctx, dgd.Namespace); err != nil {
			return fmt.Errorf("failed to ensure MPI SSH key secret: %w", err)
		}
	}
	if !graphKey {
		return nil
	}
	if err := r.ensureDGDSecret(ctx, dgd); err != nil {
		log.FromContext(ctx).Error(err, "Failed to ensure the DGD's MPI SSH key secret", "namespace", dgd.Namespace)
		return fmt.Errorf("failed to ensure the DGD's MPI SSH key secret: %w", err)
	}

	// Record provisioning before any workload is rendered so a lost key is never replaced by name.
	if dgd.Annotations[mpiSSHKeyCreatedAnnotation] != string(dgd.UID) {
		before := dgd.DeepCopy()
		if dgd.Annotations == nil {
			dgd.Annotations = make(map[string]string)
		}
		dgd.Annotations[mpiSSHKeyCreatedAnnotation] = string(dgd.UID)
		if err := r.client.Patch(ctx, dgd, client.MergeFromWithOptions(before, client.MergeFromWithOptimisticLock{})); err != nil {
			return err
		}
		return errMPISSHKeyPending
	}
	return nil
}

// requiredSecrets limits graph keys to generated TRT-LLM multinode volumes.
func (r *dgdSSHKeysReconciler) requiredSecrets(dgd *nvidiacomv1beta1.DynamoGraphDeployment) (graphKey, sharedKey bool, err error) {
	// Backend selection must match the serving path's inheritance rules.
	graphBackendFramework := dgd.Spec.BackendFramework
	if dgd.Annotations[commonconsts.KubeAnnotationWorkloadProvider] != commonconsts.WorkloadProviderGrove || compatibility.GraphWideBackendInheritance.Enabled(dgd.Annotations) {
		graphBackendFramework, err = dynamo.BackendFrameworkForGeneratedDCDs(dgd)
		if err != nil {
			return false, false, err
		}
	}
	for i := range dgd.Spec.Components {
		component := &dgd.Spec.Components[i]
		if component.ManagedByExternalController() {
			continue
		}
		backend, err := dynamo.DetermineBackendFrameworkForComponent(component, servingPathFrameworkForComponent(dgd, component, graphBackendFramework))
		if err != nil {
			return false, false, err
		}

		// Only generated MPI volumes select the graph key.
		if component.GetNumberOfNodes() > 1 {
			if backend == dynamo.BackendFrameworkTRTLLM && dynamo.GetComponentDynamoSidecar(component) == nil {
				graphKey = true
			} else {
				sharedKey = true
			}
		}

		// Authored dependencies retain their configured shared Secret.
		for _, template := range dynamo.ComponentPodTemplates(component) {
			sharedKey = podReferencesMPISSHSecret(&template.Spec, r.sharedName) || sharedKey
		}

		// Snapshot overrides retain their authored shared Secret dependencies.
		if checkpoint := dynamo.GetCheckpoint(component); checkpoint != nil && checkpoint.Job != nil && checkpoint.Job.PodTemplate != nil {
			sharedKey = podReferencesMPISSHSecret(&checkpoint.Job.PodTemplate.Spec, r.sharedName) || sharedKey
		}
	}
	return graphKey, sharedKey, nil
}

// podReferencesMPISSHSecret includes authored volume and environment dependencies.
func podReferencesMPISSHSecret(pod *corev1.PodSpec, name string) bool {
	for _, volume := range pod.Volumes {
		if volume.Secret != nil && volume.Secret.SecretName == name {
			return true
		}
		if volume.Projected != nil {
			for _, source := range volume.Projected.Sources {
				if source.Secret != nil && source.Secret.Name == name {
					return true
				}
			}
		}
	}

	// Both ordinary and init containers can consume the shared key through environment variables.
	for _, containers := range [][]corev1.Container{pod.Containers, pod.InitContainers} {
		for _, container := range containers {
			for _, env := range container.Env {
				if env.ValueFrom != nil && env.ValueFrom.SecretKeyRef != nil && env.ValueFrom.SecretKeyRef.Name == name {
					return true
				}
			}
			for _, env := range container.EnvFrom {
				if env.SecretRef != nil && env.SecretRef.Name == name {
					return true
				}
			}
		}
	}
	return false
}

// ensureDGDSecret creates the DGD's immutable key once and never adopts another owner's Secret.
func (r *dgdSSHKeysReconciler) ensureDGDSecret(ctx context.Context, dgd *nvidiacomv1beta1.DynamoGraphDeployment) error {
	key := client.ObjectKey{Namespace: dgd.Namespace, Name: dynamo.MPISSHSecretName(dgd.UID)}
	existing := &corev1.Secret{}
	err := r.client.Get(ctx, key, existing)
	if err == nil {
		if !metav1.IsControlledBy(existing, dgd) {
			return fmt.Errorf("secret %s exists and is not controlled by this DGD", key)
		}
		return nil
	}
	if !apierrors.IsNotFound(err) {
		return err
	}

	// The Secret informer can observe deletion before the DGD informer observes the marker.
	// Confirm the live record before generating a key so stale metadata cannot replace a recorded key.
	recorded := dgd.Annotations[mpiSSHKeyCreatedAnnotation] == string(dgd.UID)
	if !recorded {
		current := &nvidiacomv1beta1.DynamoGraphDeployment{}
		if err := r.apiReader.Get(ctx, client.ObjectKeyFromObject(dgd), current); err != nil {
			return err
		}
		if current.UID != dgd.UID {
			return fmt.Errorf("DGD identity changed while provisioning MPI SSH key")
		}
		recorded = current.Annotations[mpiSSHKeyCreatedAnnotation] == string(dgd.UID)
	}

	// A durable marker can reach the cache before its Secret. Confirm loss before requiring recreation;
	// the owned Secret watch drives later cache convergence without regenerating a marked key.
	if recorded {
		if err := r.apiReader.Get(ctx, key, existing); err != nil {
			if apierrors.IsNotFound(err) {
				return fmt.Errorf("MPI SSH key %s is missing; recreate the DGD to provision a new key", key)
			}
			return err
		}
		if !metav1.IsControlledBy(existing, dgd) {
			return fmt.Errorf("secret %s exists and is not controlled by this DGD", key)
		}
		return nil
	}

	// Generate a new key pair under the shared Secret's key names, so the launch scripts are unchanged.
	privateKey, publicKey, err := secret.GenerateSSHKeyPair()
	if err != nil {
		return fmt.Errorf("generating SSH key pair: %w", err)
	}
	desired := &corev1.Secret{
		Name:      key.Name,
		Namespace: key.Namespace,
		Labels: map[string]string{
			"app.kubernetes.io/managed-by": "dynamo-operator",
		},
		Type: corev1.SecretTypeOpaque,
		// The key pair is never rewritten, so nobody may swap it in place either.
		Immutable: new(true),
		Data: map[string][]byte{
			"private.key":     privateKey,
			"private.key.pub": publicKey,
		},
	}
	if err := controllerutil.SetControllerReference(dgd, desired, r.client.Scheme()); err != nil {
		return err
	}

	// An earlier reconcile may have created it before the cache observed it; check that one's owner.
	err = r.client.Create(ctx, desired)
	if !apierrors.IsAlreadyExists(err) {
		return err
	}

	// Ownership must be checked before publishing Pods that mount the key. No Secret watch
	// can prove ownership while the cache is stale after a competing create.
	created := &corev1.Secret{}
	if err := r.apiReader.Get(ctx, key, created); err != nil {
		return err
	}
	if !metav1.IsControlledBy(created, dgd) {
		return fmt.Errorf("secret %s exists and is not controlled by this DGD", key)
	}
	return nil
}
