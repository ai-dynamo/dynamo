/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package lpx

import (
	"context"
	"errors"
	"fmt"
	"net/url"
	"sort"
	"strings"
	"time"

	configv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/config/v1alpha1"
	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo/lpx"
	modelpb "github.com/ai-dynamo/modelexpress/modelexpress_client/go/gen/modelexpress/model"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"sigs.k8s.io/controller-runtime/pkg/log"
)

const (
	modelDownloadRequeueAfter          = 5 * time.Second
	modelDownloadPendingMessage string = "Waiting for model downloads to complete"

	modelDownloadRefreshInterval = 24 * time.Hour
)

// newLPXModelRegistry constructs a registry from the non-nil operator configuration.
func newLPXModelRegistry(config *configv1alpha1.OperatorConfiguration) (lpx.ModelRegistry, error) {
	// Configure the optional Model Express client.
	var mxClient modelpb.ModelServiceClient
	var err error
	if config.Infrastructure.ModelExpressURL != "" {
		mxClient, err = lpx.NewModelExpressClient(config.Infrastructure.ModelExpressURL)
		if err != nil {
			return nil, fmt.Errorf("unable to create Model Express client: %w", err)
		}
		log.Log.WithName("setup").Info("LPX Model Express client configured", "modelExpressURL", config.Infrastructure.ModelExpressURL)
	}

	// Construct the registry with the configured download client.
	registry, err := lpx.NewModelRegistry(config.LPX.ModelRegistryURL, mxClient)
	if err != nil {
		return nil, fmt.Errorf("unable to create LPX model registry client: %w", err)
	}
	return registry, nil
}

type downloadProgress struct {
	invalidGroups     map[string]bool
	selected          map[string]bool // The value is true while the job can retry.
	checkpointSources map[string][]string
	incomplete        bool
	expires           time.Time
	waiting           bool
	retry             bool
}

func checkDownloads[T any](q *downloadQueue, owner *v1beta1.DynamoGraphDeployment, progress *downloadProgress, items []T, key func(T) string, run func(context.Context, T) (bool, error)) (confirmed, pending []string, oldest *metav1.Time) {
	for _, item := range items {
		k := key(item)
		progress.selected[k] = false
		completed, exhausted := q.ensure(owner, k, func(ctx context.Context) (bool, error) { return run(ctx, item) }, progress.checkpointSources[k]...)
		if time.Since(completed) >= modelDownloadRefreshInterval {
			pending = append(pending, k)
			progress.selected[k] = !exhausted
			progress.waiting = true
			progress.retry = progress.retry || !exhausted
			continue
		}
		if expires := completed.Add(modelDownloadRefreshInterval); progress.expires.IsZero() || expires.Before(progress.expires) {
			progress.expires = expires
		}
		confirmed = append(confirmed, k)
		if oldest == nil || completed.Before(oldest.Time) {
			oldest = &metav1.Time{Time: completed.Truncate(time.Second)}
		}
	}
	return confirmed, pending, oldest
}

func collectBuilds(dgd *v1beta1.DynamoGraphDeployment, registry lpx.ModelRegistry) ([]url.URL, map[string]string, error) {
	var errs []error
	byComponent := make(map[string]string)
	buildsByKey := make(map[string]url.URL)

	for _, component := range dgd.Spec.Components {
		config := component.LPX
		if config == nil {
			continue
		}

		// Each LPX component owns one build, including an agent-only draft.
		buildURL, err := registry.BuildURL(config.BuildID)
		if err != nil {
			errs = append(errs, fmt.Errorf("resolve LPX build URL %q: %w", config.BuildID, err))
			continue
		}

		byComponent[component.ComponentName] = buildURL.String()
		if buildURL.Scheme == lpx.BuildSchemeGCS {
			buildsByKey[buildURL.String()] = *buildURL
		}
	}

	builds := make([]url.URL, 0, len(buildsByKey))
	for _, build := range buildsByKey {
		builds = append(builds, build)
	}
	sort.Slice(builds, func(i, j int) bool {
		return builds[i].String() < builds[j].String()
	})

	return builds, byComponent, errors.Join(errs...)
}

func (p *downloadProgress) checkExpiry() {
	if !p.waiting && !p.expires.IsZero() && !time.Now().Before(p.expires) {
		p.waiting, p.retry = true, true
	}
}

func checkpointMessage(pending []string) string {
	if len(pending) == 0 {
		return ""
	}
	return checkpointDownloadPendingMessage + ": " + strings.Join(pending, ", ")
}
