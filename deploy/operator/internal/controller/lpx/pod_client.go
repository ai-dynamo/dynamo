// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package lpx

import (
	"context"
	"fmt"
	"maps"
	"math/big"
	"sync"

	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/labels"
	"sigs.k8s.io/controller-runtime/pkg/client"
)

// graphPodClient retries stale placement observations without waiting on kind-wide events.
type graphPodClient struct {
	client.Client
	mu      sync.Mutex
	pending map[client.ObjectKey]metav1.ObjectMeta
}

func (c *graphPodClient) Patch(ctx context.Context, obj client.Object, patch client.Patch, opts ...client.PatchOption) error {
	pod, ok := obj.(*corev1.Pod)
	if !ok {
		return c.Client.Patch(ctx, obj, patch, opts...)
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if err := c.Client.Patch(ctx, obj, patch, opts...); err != nil {
		return err
	}

	// Only acknowledged Pod patches can make a later placement observation stale.
	if pod.ResourceVersion != "" && len((&client.PatchOptions{}).ApplyOptions(opts).DryRun) == 0 {
		c.pending[client.ObjectKeyFromObject(pod)] = metav1.ObjectMeta{
			UID: pod.UID, ResourceVersion: pod.ResourceVersion, Labels: maps.Clone(pod.Labels),
		}
	}
	return nil
}

//nolint:gocyclo // Keep the list snapshot and acknowledged patch checks together.
func (c *graphPodClient) List(ctx context.Context, list client.ObjectList, opts ...client.ListOption) error {
	pods, ok := list.(*corev1.PodList)
	if !ok {
		return c.Client.List(ctx, list, opts...)
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if err := c.Client.List(ctx, pods, opts...); err != nil {
		return err
	}

	// Forget deleted UIDs even after their clique stops being selected.
	options := (&client.ListOptions{}).ApplyOptions(opts)
	for key, written := range c.pending {
		observed := &corev1.Pod{}
		err := c.Client.Get(ctx, key, observed)
		if apierrors.IsNotFound(err) || err == nil && observed.UID != written.UID {
			delete(c.pending, key)
			continue
		}
		if options.Namespace != "" && key.Namespace != options.Namespace ||
			options.LabelSelector != nil && !options.LabelSelector.Matches(labels.Set(written.Labels)) {
			continue
		}
		if err != nil {
			return err
		}

		// Core Kubernetes Pod versions are decimal integers, as in the consistency client.
		want, wantOK := new(big.Int).SetString(written.ResourceVersion, 10)
		got, gotOK := new(big.Int).SetString(observed.ResourceVersion, 10)
		if !wantOK || !gotOK {
			return fmt.Errorf("invalid Pod resource versions: written %q, cached %q", written.ResourceVersion, observed.ResourceVersion)
		}
		if got.Cmp(want) < 0 {
			return fmt.Errorf("waiting to observe Pod %s resource version %s", key, written.ResourceVersion)
		}

		// The list must also contain a fresh version; Get and List are separate observations.
		found := false
		for i := range pods.Items {
			pod := &pods.Items[i]
			if pod.UID == written.UID {
				found = true
				listed, valid := new(big.Int).SetString(pod.ResourceVersion, 10)
				if !valid || listed.Cmp(want) < 0 {
					return fmt.Errorf("waiting to observe Pod %s resource version %s", key, written.ResourceVersion)
				}
			}
		}
		if !found {
			return fmt.Errorf("waiting to observe Pod %s resource version %s", key, written.ResourceVersion)
		}
		delete(c.pending, key)
	}
	return nil
}
