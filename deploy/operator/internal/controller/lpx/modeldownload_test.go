/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package lpx

import (
	"context"
	"fmt"
	"net/url"
	"testing"

	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo/lpx"
	"github.com/stretchr/testify/require"
)

const (
	modelDownloadTestBuildID       = "gs://bucket/model/build"
	modelDownloadTestSecondBuildID = "gs://bucket/model/second-build"
	modelDownloadTestLocalBuildID  = "file:///models/local-build"
)

func TestCollectBuilds(t *testing.T) {
	registry := newModelDownloadRegistry(t)
	dgd := newModelDownloadDGD(modelDownloadTestSecondBuildID, modelDownloadTestLocalBuildID, modelDownloadTestBuildID, modelDownloadTestBuildID)
	dgd.Spec.Components = append(dgd.Spec.Components, v1beta1.DynamoComponentDeploymentSharedSpec{ComponentName: "worker", ComponentType: v1beta1.ComponentTypeWorker})
	builds, err := collectBuilds(dgd, registry)
	require.NoError(t, err)
	require.Len(t, builds, 2)
	require.Equal(t, modelDownloadTestBuildID, builds[0].String())
	require.Equal(t, modelDownloadTestSecondBuildID, builds[1].String())
	_, err = collectBuilds(newModelDownloadDGD("relative-build-id"), registry)
	require.ErrorContains(t, err, "model registry URL is not configured")
}

type fakeModelDownloadRegistry struct {
	lpx.ModelRegistry
	ready           map[string]bool
	err             map[string]error
	calls           []string
	checkpointCalls []string

	acquireBuildCalls int
}

func (r *fakeModelDownloadRegistry) AcquireBuild(ctx context.Context, id string) (*lpx.Build, error) {
	r.acquireBuildCalls++
	return r.ModelRegistry.AcquireBuild(ctx, id)
}

func (r *fakeModelDownloadRegistry) EnsureDownloaded(ctx context.Context, buildURL url.URL) (bool, error) {
	build := buildURL.String()
	r.calls = append(r.calls, build)

	return r.ready[build], r.err[build]
}

func newModelDownloadRegistry(t *testing.T) *fakeModelDownloadRegistry {
	t.Helper()

	registry, err := lpx.NewModelRegistry("", nil)
	require.NoError(t, err)
	return &fakeModelDownloadRegistry{ModelRegistry: registry}
}

// newModelDownloadDGD supplies only the component-to-build mapping consumed by download checks.
func newModelDownloadDGD(buildIDs ...string) *v1beta1.DynamoGraphDeployment {
	dgd := &v1beta1.DynamoGraphDeployment{}
	for index, buildID := range buildIDs {
		dgd.Spec.Components = append(dgd.Spec.Components, v1beta1.DynamoComponentDeploymentSharedSpec{
			ComponentName: fmt.Sprintf("model-%d", index), ComponentType: v1beta1.ComponentTypeLPX,
			LPX: &v1beta1.LPXConfig{BuildID: buildID},
		})
	}
	return dgd
}
