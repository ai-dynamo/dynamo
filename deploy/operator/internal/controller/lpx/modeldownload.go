/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package lpx

import (
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"net/url"
	"slices"
	"sort"
	"time"

	configv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/config/v1alpha1"
	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1alpha1"
	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo/lpx"
	modelpb "github.com/ai-dynamo/modelexpress/modelexpress_client/go/gen/modelexpress/model"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/log"
)

const (
	modelDownloadRequeueAfter          = 5 * time.Second
	modelDownloadPendingMessage string = "Waiting for model downloads to complete"

	modelDownloadRefreshInterval = 24 * time.Hour
)

var errRefreshFailed = errors.New("ModelExpress refresh failed")

func manifestUnavailable(err error) bool {
	return errors.Is(err, lpx.ErrBuildSnapshotAcquisition) &&
		(status.Code(err) == codes.Unavailable || status.Code(err) == codes.DeadlineExceeded)
}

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

// Hash the sorted download keys without exposing registry paths on the PCS.
func downloadDigest[T any](items []T, key func(T) string) string {
	h := sha256.New()
	for _, item := range items {
		_, _ = fmt.Fprintf(h, "%q", key(item))
	}
	return fmt.Sprintf("sha256:%x", h.Sum(nil))
}

func buildKey(build url.URL) string { return build.String() }

type downloadResult struct {
	downloaded    []string
	pending       []pendingDownload
	lastCheckedAt *metav1.Time
	err           error
}

func (d downloadResult) complete() bool { return d.err == nil && len(d.pending) == 0 }

type pendingDownload struct {
	index int
	key   string
}

type downloadFailure struct {
	error
	index int
}

func (e *downloadFailure) Unwrap() error { return e.error }

func ensureDownloaded[T any](
	ctx context.Context, items []T, existing []string, checkedAt *metav1.Time,
	kind string, key func(T) string, download func(context.Context, T) (bool, error),
) downloadResult {
	var result downloadResult
	for index, item := range items {
		if ctx.Err() != nil {
			result.err = ctx.Err()
			return result
		}

		name := key(item)
		if checkedAt != nil && time.Since(checkedAt.Time) < modelDownloadRefreshInterval && slices.Contains(existing, name) {
			result.downloaded = append(result.downloaded, name)
			result.lastCheckedAt = checkedAt
			continue
		}

		// Keep other cached confirmations, but do not start another stream after a failure.
		if result.err != nil {
			continue
		}
		ready, err := download(ctx, item)
		if err != nil {
			result.err = &downloadFailure{fmt.Errorf("%s %q download failed: %w", kind, name, err), index}
			continue
		}
		if !ready {
			result.pending = append(result.pending, pendingDownload{index, name})
			continue
		}
		result.downloaded = append(result.downloaded, name)
		if result.lastCheckedAt == nil {
			now := metav1.Now()
			result.lastCheckedAt = &now
		}
	}
	return result
}

func (r *graphReconciler) downloadModels(ctx context.Context, deployment *v1alpha1.LPXGraphDeployment, builds []url.URL) downloadResult {
	if len(builds) == 0 {
		return downloadResult{}
	}
	previous := deployment.Status.ModelDownload
	if previous == nil {
		previous = &v1alpha1.ModelDownloadStatus{}
	}
	return ensureDownloaded(ctx, builds, previous.Builds, previous.LastCheckedAt, "model", buildKey, r.modelRegistry.EnsureDownloaded)
}

func (d downloadResult) applyModels(deployment *v1alpha1.LPXGraphDeployment, refresh bool) (ctrl.Result, error) {
	if d.complete() && len(d.downloaded) == 0 {
		deployment.Status.ModelDownload = nil
	} else if !refresh || len(d.downloaded) > 0 {
		deployment.Status.ModelDownload = &v1alpha1.ModelDownloadStatus{Builds: d.downloaded, LastCheckedAt: d.lastCheckedAt}
	}
	return d.outcome(deployment, refresh, modelDownloadPendingMessage)
}

func (d downloadResult) outcome(deployment *v1alpha1.LPXGraphDeployment, refresh bool, message string) (ctrl.Result, error) {
	if d.err != nil {
		if refresh {
			return ctrl.Result{}, fmt.Errorf("%w: %w", errRefreshFailed, d.err)
		}
		return ctrl.Result{}, d.err
	}
	if len(d.pending) == 0 {
		return ctrl.Result{}, nil
	}
	if !refresh {
		setReadyCondition(deployment, v1beta1.DGDStatePending, message)
	}
	return ctrl.Result{RequeueAfter: modelDownloadRequeueAfter}, nil
}

// Local builds affect publication identity but need no ModelExpress download.
func collectBuilds(dgd *v1beta1.DynamoGraphDeployment, registry lpx.ModelRegistry) ([]url.URL, string, error) {
	buildsByKey := make(map[string]url.URL)

	for _, component := range dgd.Spec.Components {
		config := component.LPX
		if config == nil {
			continue
		}

		// Each LPX component owns one build, including an agent-only draft.
		buildURL, err := registry.BuildURL(config.BuildID)
		if err != nil {
			return nil, "", fmt.Errorf("resolve LPX build URL %q: %w", config.BuildID, err)
		}
		buildsByKey[buildURL.String()] = *buildURL
	}

	builds := make([]url.URL, 0, len(buildsByKey))
	for _, build := range buildsByKey {
		builds = append(builds, build)
	}
	sort.Slice(builds, func(i, j int) bool {
		return builds[i].String() < builds[j].String()
	})

	digest := downloadDigest(builds, buildKey)
	remote := slices.DeleteFunc(builds, func(build url.URL) bool { return build.Scheme != lpx.BuildSchemeGCS })
	return remote, digest, nil
}
