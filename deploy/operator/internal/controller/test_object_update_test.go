// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package controller

import (
	"context"

	"k8s.io/client-go/util/retry"
	"sigs.k8s.io/controller-runtime/pkg/client"
)

// updateTestObject reapplies mutate to a fresh copy on every conflict and
// returns the successful API response through the non-nil object.
func updateTestObject[T any, P interface {
	*T
	client.Object
}](ctx context.Context, c client.Client, object P, mutate func(P) error) error {
	key := client.ObjectKeyFromObject(object)
	gvk := object.GetObjectKind().GroupVersionKind()
	return retry.RetryOnConflict(retry.DefaultRetry, func() error {
		// Allocate anew so a field removed between attempts cannot survive decoding.
		current := P(new(T))
		current.GetObjectKind().SetGroupVersionKind(gvk)
		if err := c.Get(ctx, key, current); err != nil {
			return err
		}

		// The update uses the version just read and leaves other writers' changes intact.
		if err := mutate(current); err != nil {
			return err
		}
		if err := c.Update(ctx, current); err != nil {
			return err
		}
		*object = *current
		return nil
	})
}
