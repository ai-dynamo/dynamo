/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package secrets

import (
	"context"
	"errors"
	"fmt"

	"github.com/go-logr/logr"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/fields"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/client-go/rest"
	k8sCache "k8s.io/client-go/tools/cache"
	"sigs.k8s.io/controller-runtime/pkg/cache"
	"sigs.k8s.io/controller-runtime/pkg/client"
)

// StartDockerSecretIndex returns a DockerSecretIndexer that reads from its own
// cache of docker config Secrets. The API server selects those Secrets by type,
// in every namespace when restrictedNamespace is empty and in restrictedNamespace
// otherwise, so the index never receives or holds any other Secret. The cache is
// separate from the manager's cache, which also serves reads of other Secrets.
//
// The index is built from the synced cache before the function returns, and
// rebuilt whenever a docker config Secret is created, changed or deleted. The
// cache runs until ctx is done. cfg and scheme must be non-nil.
func StartDockerSecretIndex(
	ctx context.Context,
	cfg *rest.Config,
	scheme *runtime.Scheme,
	restrictedNamespace string,
	logger logr.Logger,
) (*DockerSecretIndexer, error) {
	// Ask the API server for docker config Secrets only, within the restricted namespace when one is set.
	options := cache.Options{
		Scheme: scheme,
		ByObject: map[client.Object]cache.ByObject{
			&corev1.Secret{}: {
				Field: fields.OneTermEqualSelector("type", string(corev1.SecretTypeDockerConfigJson)),
			},
		},
	}
	if restrictedNamespace != "" {
		options.DefaultNamespaces = map[string]cache.Config{restrictedNamespace: {}}
	}
	secretCache, err := cache.New(cfg, options)
	if err != nil {
		return nil, fmt.Errorf("unable to create docker secret cache: %w", err)
	}

	// Register the event handler before the cache starts so that it sees every change after the initial list.
	indexer := NewDockerSecretIndexer(secretCache, restrictedNamespace)
	secretInformer, err := secretCache.GetInformer(ctx, &corev1.Secret{})
	if err != nil {
		return nil, fmt.Errorf("unable to get secret informer: %w", err)
	}
	if _, err := secretInformer.AddEventHandler(dockerSecretEventHandler(ctx, indexer, logger)); err != nil {
		return nil, fmt.Errorf("unable to add event handler to secret informer: %w", err)
	}

	// Start the cache and wait for its initial list of docker config Secrets.
	go func() {
		if err := secretCache.Start(ctx); err != nil {
			logger.Error(err, "docker secret cache stopped")
		}
	}()
	if !secretCache.WaitForCacheSync(ctx) {
		return nil, errors.New("failed to sync secret informer cache")
	}
	logger.Info("Secret informer cache synced and ready")

	// Build the index once from the synced cache. Malformed Secrets are reported and skipped.
	if err := indexer.RefreshIndex(ctx); err != nil {
		logger.Error(err, "initial docker secrets index refresh completed with errors; continuing startup")
	} else {
		logger.Info("initial docker secrets index refreshed")
	}
	return indexer, nil
}

// dockerSecretEventHandler returns the handler that rebuilds the index of
// indexer when a Secret in its cache is created, changed or deleted. The cache
// holds docker config Secrets only, so every event concerns one of them.
// indexer must be non-nil.
func dockerSecretEventHandler(
	ctx context.Context,
	indexer *DockerSecretIndexer,
	logger logr.Logger,
) k8sCache.ResourceEventHandler {
	return k8sCache.ResourceEventHandlerDetailedFuncs{
		AddFunc: func(_ any, isInInitialList bool) {
			// The index build that follows the initial sync covers every Secret listed at startup.
			if isInInitialList {
				return
			}

			// Rebuild the index so that it includes the new Secret.
			logger.Info("refreshing docker secrets index after secret creation...")
			err := indexer.RefreshIndex(ctx)
			if err != nil {
				logger.Error(err, "unable to refresh docker secrets index after secret creation")
			} else {
				logger.Info("docker secrets index refreshed after secret creation")
			}
		},
		UpdateFunc: func(oldObj, newObj any) {
			// A periodic resync delivers every cached Secret again with an unchanged resourceVersion.
			if oldObj.(*corev1.Secret).ResourceVersion == newObj.(*corev1.Secret).ResourceVersion {
				return
			}

			// Rebuild the index so that it reflects the changed Secret.
			logger.Info("refreshing docker secrets index after secret update...")
			err := indexer.RefreshIndex(ctx)
			if err != nil {
				logger.Error(err, "unable to refresh docker secrets index after secret update")
			} else {
				logger.Info("docker secrets index refreshed after secret update")
			}
		},
		DeleteFunc: func(any) {
			// The object can be a DeletedFinalStateUnknown tombstone, and the rebuild does not read it.
			logger.Info("refreshing docker secrets index after secret deletion...")
			err := indexer.RefreshIndex(ctx)
			if err != nil {
				logger.Error(err, "unable to refresh docker secrets index after secret deletion")
			} else {
				logger.Info("docker secrets index refreshed after secret deletion")
			}
		},
	}
}
