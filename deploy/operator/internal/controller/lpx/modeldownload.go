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
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/log"
)

const (
	modelDownloadRequeueAfter          = 5 * time.Second
	modelDownloadPendingMessage string = "Waiting for model downloads to complete"

	modelDownloadRefreshInterval = 24 * time.Hour
	modelDownloadCheckTimeout    = 30 * time.Second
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

// Cached items share the original confirmation time even across queue wakeups.
func checkDownloads[T any](ctx context.Context, q *modelExpressQueue, deployment *v1alpha1.LPXGraphDeployment,
	items []T, existing []string, kind string, key func(T) string, download func(context.Context, T) (bool, error),
) *modelExpressResult {
	if len(items) == 0 {
		return &modelExpressResult{}
	}
	run := func(ctx context.Context, result *modelExpressResult) {
		result.downloaded, result.pending, result.err = ensureDownloaded(ctx, items, existing, kind, key, download)
	}
	if q != nil && slices.ContainsFunc(items, func(item T) bool { return !slices.Contains(existing, key(item)) }) {
		id := kind + downloadDigest(items, key) + downloadDigest(existing, func(s string) string { return s })
		// The status writer can reuse the confirmation slice while the worker runs.
		existing = slices.Clone(existing)
		return q.lookup(client.ObjectKeyFromObject(deployment), id, run)
	}
	result := &modelExpressResult{started: metav1.Now()}
	run(ctx, result)
	return result
}

// Both cases block publication. Only a refresh keeps live readiness.
func waitForDownload(deployment *v1alpha1.LPXGraphDeployment, refresh bool, message string, err error) (ctrl.Result, error) {
	if err != nil && err != errModelExpressPending {
		if refresh {
			err = fmt.Errorf("%w: %w", errRefreshFailed, err)
		}
		return ctrl.Result{}, err
	}
	if !refresh {
		setReadyCondition(deployment, v1beta1.DGDStatePending, message)
	}
	if err == errModelExpressPending {
		return ctrl.Result{}, err
	}
	return ctrl.Result{RequeueAfter: modelDownloadRequeueAfter}, nil
}

func (r *graphReconciler) reconcileModelDownloads(
	ctx context.Context,
	deployment *v1alpha1.LPXGraphDeployment,
	builds []url.URL,
	refresh bool,
) (ctrl.Result, error) {
	if len(builds) == 0 {
		deployment.Status.ModelDownload = nil
		return ctrl.Result{}, nil
	}
	var (
		lastCheckedAt  *metav1.Time
		existingBuilds []string
	)

	if modelDownload := deployment.Status.ModelDownload; modelDownload != nil {
		lastCheckedAt = modelDownload.LastCheckedAt
		if lastCheckedAt != nil && time.Since(lastCheckedAt.Time) < modelDownloadRefreshInterval {
			existingBuilds = modelDownload.Builds
		}
	}

	check := checkDownloads(ctx, r.modelExpress, deployment, builds, existingBuilds, "model", buildKey, r.modelRegistry.EnsureDownloaded)
	if check == nil {
		return waitForDownload(deployment, refresh, modelDownloadPendingMessage, errModelExpressPending)
	}
	downloaded, ready, err := check.downloaded, len(check.downloaded) == len(builds), check.err
	lastCheckedAt = confirmationTime(downloaded, existingBuilds, lastCheckedAt, check.started)
	if err != nil || !ready {
		if !refresh || len(downloaded) > 0 {
			deployment.Status.ModelDownload = &v1alpha1.ModelDownloadStatus{Builds: downloaded, LastCheckedAt: lastCheckedAt}
		}
		return waitForDownload(deployment, refresh, modelDownloadPendingMessage, err)
	}

	deployment.Status.ModelDownload = &v1alpha1.ModelDownloadStatus{Builds: downloaded, LastCheckedAt: lastCheckedAt}
	return ctrl.Result{}, nil
}

// A slow transfer can finish long after another key was confirmed. Use the batch start as a lower bound.
func confirmationTime(downloaded, existing []string, previous *metav1.Time, started metav1.Time) *metav1.Time {
	if len(downloaded) == 0 {
		return nil
	}
	if previous != nil && previous.Before(&started) && slices.ContainsFunc(downloaded, func(key string) bool { return slices.Contains(existing, key) }) {
		return previous
	}
	return &started
}

// Report the whole batch on failure, but retain only the last cause for a pending retry.
type downloadFailures struct {
	indices []int
	causes  []error
	warning error
}

func (e *downloadFailures) Error() string   { return errors.Join(e.causes...).Error() }
func (e *downloadFailures) Unwrap() []error { return e.causes }

// ensureDownloaded returns downloaded and pending keys in input order, plus joined
// download errors. Cached items count when dividing the shared timeout budget.
// items must be non-empty, and key and download must be non-nil.
func ensureDownloaded[T any](
	ctx context.Context,
	items []T,
	existing []string,
	kind string,
	key func(T) string,
	download func(context.Context, T) (bool, error),
) ([]string, []string, error) {
	var (
		downloaded = make([]string, 0, len(items))
		pending    []string
		failures   downloadFailures
	)

	ctx, cancel := context.WithTimeout(ctx, modelDownloadCheckTimeout)
	defer cancel()

	perItemTimeout := modelDownloadCheckTimeout / time.Duration(len(items))

	for i, item := range items {
		itemKey := key(item)

		if slices.Contains(existing, itemKey) {
			downloaded = append(downloaded, itemKey)
			continue
		}

		ctx, cancel := context.WithTimeout(ctx, perItemTimeout)
		itemDownloaded, err := download(ctx, item)
		cancel()

		if err != nil {
			failures.indices = append(failures.indices, i)
			failures.causes = append(failures.causes, fmt.Errorf("%s %q download failed: %w", kind, itemKey, err))
			continue
		}
		if !itemDownloaded {
			pending = append(pending, itemKey)
			continue
		}

		downloaded = append(downloaded, itemKey)
	}

	if len(failures.causes) > 0 {
		return downloaded, pending, &failures
	}
	return downloaded, pending, nil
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
