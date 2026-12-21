// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package networking

import (
	"context"
	"errors"
	"fmt"
	"slices"

	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo"
	corev1 "k8s.io/api/core/v1"
	resourcev1 "k8s.io/api/resource/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/meta"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"sigs.k8s.io/controller-runtime/pkg/client"
)

const domainClique = "nvidia.com/dynamo-nvlink-clique"

// ErrDomainPending distinguishes driver provisioning from a rejected network configuration.
var ErrDomainPending = errors.New("waiting for the NVIDIA driver to publish the ComputeDomain channel")

// reconcileDomain creates at most one elastic domain and binds the validated channel to the
// rendering copy. inv and graph must be non-nil. Explicit profiles control their own domain policy.
func (r Reconciler) reconcileDomain(ctx context.Context, inv *inventory, graph *v1beta1.DynamoGraphDeployment, selected pool) (pool, error) {
	automatic := len(r.Profiles) == 0 && selected.profile.Transport == transportRoCE && r.DRA
	if !automatic && !selected.profile.CreateComputeDomain {
		return selected, nil
	}
	if !r.DRA {
		return pool{}, fmt.Errorf("createComputeDomain requires DRA")
	}

	// Leave authored channels and KV opt-outs to the existing per-peer and collective checks.
	want, err := wantsDomain(ctx, r.Reader, graph)
	if err != nil || !want {
		selected.profile.CreateComputeDomain = false
		return selected, err
	}

	// Remember placement on the domain, never in the submitted graph or a transient node list.
	current := &unstructured.Unstructured{}
	current.SetAPIVersion(computeDomainAPIVersion)
	current.SetKind(computeDomainKind)
	key := client.ObjectKey{Namespace: graph.Namespace, Name: domainName(graph)}
	err = r.Reader.Get(ctx, key, current)
	exists := err == nil
	switch {
	case exists:
		inv.preferredClique = current.GetAnnotations()[domainClique]
		if inv.preferredClique == "" || !metav1.IsControlledBy(current, graph) || current.GetDeletionTimestamp() != nil {
			return pool{}, fmt.Errorf("conflicting owner or placement on ComputeDomain %s", key)
		}
	case automatic && meta.IsNoMatchError(err):
		return selected, nil
	case !apierrors.IsNotFound(err):
		return pool{}, fmt.Errorf("read ComputeDomain %s: %w", key, err)
	}

	// A cluster without the NVIDIA driver or a common clique retains the bulk RDMA path.
	if automatic {
		selected, err = inv.preferNVLink(ctx, graph, selected)
		if err != nil || !selected.profile.CreateComputeDomain {
			return selected, err
		}
	}
	if graph.UID == "" || !confinedToClique(graph, selected.profile.NodeSelector) {
		return pool{}, fmt.Errorf("createComputeDomain requires a persisted graph with local workers pinned to the same nvidia.com/gpu.clique")
	}

	// Do not let the driver replace a pre-existing channel. Wait for its watch after creation.
	clique := selected.profile.NodeSelector["nvidia.com/gpu.clique"]
	if !exists {
		channel := client.ObjectKey{Namespace: key.Namespace, Name: key.Name + "-channel"}
		if err := r.Reader.Get(ctx, channel, &resourcev1.ResourceClaimTemplate{}); err == nil {
			return pool{}, fmt.Errorf("ComputeDomain channel %s already exists", channel)
		} else if !apierrors.IsNotFound(err) {
			return pool{}, fmt.Errorf("read ComputeDomain channel %s: %w", channel, err)
		}
		if err := r.Writer.Create(ctx, renderDomain(graph, clique)); err != nil && !apierrors.IsAlreadyExists(err) {
			return pool{}, fmt.Errorf("create ComputeDomain %s: %w", key, err)
		}
		return pool{}, fmt.Errorf("%w for %s", ErrDomainPending, key)
	}

	// Only the driver's single elastic channel qualifies for the local IMEX startup guarantee.
	name, _, err := domainTemplate(current)
	if err != nil {
		return pool{}, err
	}
	mode, _, modeErr := unstructured.NestedString(current.Object, "spec", "channel", "allocationMode")
	nodes, _, nodesErr := unstructured.NestedInt64(current.Object, "spec", "numNodes")
	if clique != inv.preferredClique || name != key.Name+"-channel" || modeErr != nil || mode != "Single" || nodesErr != nil || nodes != 0 {
		return pool{}, fmt.Errorf("conflicting placement or channel on ComputeDomain %s", key)
	}
	if _, err := bindDomain(ctx, r.Reader, graph, current); err != nil {
		if apierrors.IsNotFound(err) {
			return pool{}, fmt.Errorf("%w for %s", ErrDomainPending, key)
		}
		return pool{}, err
	}
	return selected, nil
}

// wantsDomain preserves explicit bindings and transport choices. reader and graph must be non-nil.
func wantsDomain(ctx context.Context, reader client.Reader, graph *v1beta1.DynamoGraphDeployment) (bool, error) {
	var kv, disabled, collective bool
	for i := range graph.Spec.Components {
		c := &graph.Spec.Components[i]
		if c.ComponentType != v1beta1.ComponentTypePrefill && c.ComponentType != v1beta1.ComponentTypeDecode && !collectiveWorker(c) {
			continue
		}

		// An existing channel can be specific to a local expert group.
		template, _, err := computeDomainChannel(ctx, reader, graph.Namespace, c)
		if err != nil || template != "" || c.GlobalDynamoNamespace {
			return false, err
		}
		if c.IsMultinode() {
			// Respect a per-group NCCL opt-out even on graphs without KV peers.
			enabled := true
			for _, layer := range [][]corev1.EnvVar{graph.Spec.Env, dynamo.GetMainContainer(c).Env} {
				if i := slices.IndexFunc(layer, func(e corev1.EnvVar) bool { return e.Name == "NCCL_MNNVL_ENABLE" }); i >= 0 {
					enabled = layer[i].Value != "0"
				}
			}
			collective = collective || enabled
		}
		if !collectiveWorker(c) {
			kv = true
			enabled, set, err := workerMNNVL(graph.Spec.Env, c)
			if err != nil {
				return false, err
			}
			disabled = disabled || set && !enabled
		}
	}
	return collective || kv && !disabled, nil
}
