/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package lpx

import (
	"context"
	"errors"
	"io"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"syscall"
	"testing"
	"testing/synctest"
	"time"

	modelpb "github.com/ai-dynamo/modelexpress/modelexpress_client/go/gen/modelexpress/model"
	"github.com/stretchr/testify/require"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
)

func TestRegistryBuildURL(t *testing.T) {
	t.Parallel()

	t.Log("Reject unsupported registry schemes at construction")
	_, err := NewModelRegistry("https://unsupported.invalid", nil)
	require.EqualError(t, err, `unsupported model registry URL scheme "https"`)

	t.Log("Define absolute and registry-relative model build references")
	tests := []struct {
		name           string
		registryURL    string
		id             string
		want           string
		wantErrMessage string
	}{
		{name: "direct gcs url", id: "gs://bucket/model/build", want: "gs://bucket/model/build"},
		{name: "direct file url", id: "file:///models/build", want: "file:///models/build"},
		{name: "relative id with gcs registry", registryURL: "gs://bucket/registry", id: "model/build", want: "gs://bucket/registry/model/build"},
		{name: "relative id with file registry", registryURL: "file:///registry", id: "model/build", want: "file:///registry/model/build"},
		{name: "absolute path", id: "/models/build", want: "file:///models/build"},
		{name: "gcs url with gcs registry", registryURL: "gs://bucket/registry", id: "gs://other-bucket/build", wantErrMessage: `build ID "gs://other-bucket/build" must be relative when model registry URL is configured`},
		{name: "file url with gcs registry", registryURL: "gs://bucket/registry", id: "file:///models/build", wantErrMessage: `build ID "file:///models/build" must be relative when model registry URL is configured`},
		{name: "absolute path with gcs registry", registryURL: "gs://bucket/registry", id: "/models/build", wantErrMessage: `build ID "/models/build" must be relative when model registry URL is configured`},
		{name: "gcs url with file registry", registryURL: "file:///registry", id: "gs://bucket/build", wantErrMessage: `build ID "gs://bucket/build" must be relative when model registry URL is configured`},
		{name: "file url with file registry", registryURL: "file:///registry", id: "file:///models/build", wantErrMessage: `build ID "file:///models/build" must be relative when model registry URL is configured`},
		{name: "absolute path with file registry", registryURL: "file:///registry", id: "/models/build", wantErrMessage: `build ID "/models/build" must be relative when model registry URL is configured`},
		{name: "absolute url within registry", registryURL: "gs://bucket/registry", id: "gs://bucket/registry/build", wantErrMessage: `build ID "gs://bucket/registry/build" must be relative when model registry URL is configured`},
		{name: "padded absolute path", registryURL: "file:///registry", id: " /models/build ", wantErrMessage: `build ID " /models/build " must be relative when model registry URL is configured`},
		{name: "relative id escaping registry", registryURL: "gs://bucket/registry", id: "../model/build", wantErrMessage: "build ID \"../model/build\" must remain within the configured model registry"},
		{name: "relative id without registry", id: "model/build", wantErrMessage: "model registry URL is not configured"},
		{name: "empty id", wantErrMessage: "empty ref"},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()

			t.Log("Construct the selected model registry")
			registry, err := NewModelRegistry(tt.registryURL, nil)
			require.NoError(t, err)

			t.Log("Resolve the selected build reference")
			buildURL, err := registry.BuildURL(tt.id)
			if tt.wantErrMessage != "" {
				require.EqualError(t, err, tt.wantErrMessage)
				return
			}
			require.NoError(t, err)
			require.Equal(t, tt.want, buildURL.String())
		})
	}
}

func TestLocalModelRegistrySnapshot_DanglingGbuildCapnpSymlinkFailsClosed(t *testing.T) {
	t.Parallel()

	t.Log("Create a dangling symlink for the required binary manifest")
	registryDir := t.TempDir()
	buildDir := filepath.Join(registryDir, "build-id")
	require.NoError(t, os.MkdirAll(buildDir, 0o700))
	require.NoError(t, os.Symlink("missing-deployment.v1.capnp.bin", filepath.Join(buildDir, gbuildDeploymentV1CapnpFile)))

	t.Log("Normalize the local registry build")
	registry, err := NewModelRegistry(registryDir, nil)
	require.NoError(t, err)
	_, err = normalizeRegistryFixtureBuild(t.Context(), registry, "build-id")

	t.Log("Fail closed while preserving the missing manifest identity")
	require.ErrorContains(t, err, gbuildDeploymentV1CapnpFile)
}

func TestLocalModelRegistrySnapshot_ReportsMetadataDirectories(t *testing.T) {
	t.Parallel()

	t.Log("Create a directory where compiler metadata must be a regular file")
	registryDir := t.TempDir()
	buildDir := filepath.Join(registryDir, "build-id")
	require.NoError(t, os.MkdirAll(buildDir, 0o700))
	require.NoError(t, os.WriteFile(filepath.Join(buildDir, gbuildManifestJSONFile), []byte(`{}`), 0o600))
	require.NoError(t, os.Mkdir(filepath.Join(buildDir, gbuildDeploymentV1CapnpFile), 0o755))

	t.Log("Normalize the invalid local registry build")
	registry, err := NewModelRegistry(registryDir, nil)
	require.NoError(t, err)
	_, err = normalizeRegistryFixtureBuild(t.Context(), registry, "build-id")

	t.Log("Report the invalid metadata path")
	require.Error(t, err)
	require.ErrorContains(t, err, gbuildDeploymentV1CapnpFile)
}

func TestAcquireLocalBuildSnapshotCancellation(t *testing.T) {
	t.Parallel()

	for _, tt := range []struct {
		name    string
		timeout time.Duration
		wantErr error
	}{
		{name: "canceled", timeout: time.Hour, wantErr: context.Canceled},
		{name: "expired", timeout: -time.Second, wantErr: context.DeadlineExceeded},
	} {
		t.Run(tt.name, func(t *testing.T) {
			t.Log("Create a valid local build with an already canceled or expired acquisition context")
			buildDir := t.TempDir()
			writeDeploymentPayload(t, buildDir, deploymentPayload(t))
			ctx, cancel := context.WithTimeout(t.Context(), tt.timeout)
			defer cancel()
			if tt.wantErr == context.Canceled {
				cancel()
			}

			t.Log("Reject the acquisition without returning a snapshot")
			registry := &defaultModelRegistry{}
			snapshot, err := registry.AcquireBuild(ctx, buildDir)
			require.ErrorIs(t, err, tt.wantErr)
			require.Nil(t, snapshot)
		})
	}
}

func TestAcquireLocalBuildSnapshotRejectsFIFOManifest(t *testing.T) {
	t.Parallel()

	const buildDirEnv = "DYNAMO_TEST_FIFO_MANIFEST_BUILD_DIR"
	if buildDir := os.Getenv(buildDirEnv); buildDir != "" {
		t.Log("Reject the FIFO manifest while the acquisition context is still active")
		ctx, cancel := context.WithTimeout(t.Context(), time.Second)
		defer cancel()
		snapshot, err := (&defaultModelRegistry{}).AcquireBuild(ctx, buildDir)
		require.ErrorContains(t, err, "not a regular file")
		require.ErrorContains(t, err, gbuildDeploymentV1CapnpFile)
		require.Nil(t, snapshot)
		require.NoError(t, ctx.Err())
		return
	}

	t.Log("Create a valid build directory containing a FIFO manifest with no writer")
	buildDir := t.TempDir()
	require.NoError(t, syscall.Mkfifo(filepath.Join(buildDir, gbuildDeploymentV1CapnpFile), 0o600))

	t.Log("Bound the subprocess so a regressed FIFO open cannot hang or leak a goroutine")
	executable, err := os.Executable()
	require.NoError(t, err)
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, executable, "-test.run=^"+t.Name()+"$", "-test.v")
	cmd.Env = append(os.Environ(), buildDirEnv+"="+buildDir)
	output, err := cmd.CombinedOutput()
	require.NoError(t, ctx.Err(), "FIFO manifest acquisition blocked past its deadline: %s", output)
	require.NoError(t, err, "%s", output)
}

func TestReadBuildFileBoundsLocalFileAtAcquisition(t *testing.T) {
	t.Parallel()

	t.Log("Create a five-byte local compiler metadata file")
	buildDir := t.TempDir()
	const metadataFile = "metadata.bin"
	require.NoError(t, os.WriteFile(filepath.Join(buildDir, metadataFile), []byte("12345"), 0o600))
	buildURL := &url.URL{Scheme: BuildSchemeFile, Path: buildDir}
	registry := &defaultModelRegistry{}

	t.Log("Read the file at the inclusive acquisition limit")
	data, err := registry.readBuildFileBounded(t.Context(), buildURL, metadataFile, 5)
	require.NoError(t, err)
	require.Equal(t, []byte("12345"), data)

	t.Log("Read the same metadata through a symlink at the inclusive acquisition limit")
	const metadataLink = "metadata-link.bin"
	require.NoError(t, os.Symlink(metadataFile, filepath.Join(buildDir, metadataLink)))
	data, err = registry.readBuildFileBounded(t.Context(), buildURL, metadataLink, 5)
	require.NoError(t, err)
	require.Equal(t, []byte("12345"), data)

	t.Log("Reject the same file above a four-byte limit")
	_, err = registry.readBuildFileBounded(t.Context(), buildURL, metadataFile, 4)
	require.ErrorIs(t, err, errBuildFileTooLarge)
}

func TestReadBuildFileBoundsGCSAccumulatedChunks(t *testing.T) {
	t.Parallel()

	t.Log("Create a GCS metadata stream whose chunks exceed the aggregate limit")
	const metadataFile = "metadata.bin"
	client := &fakeModelServiceClient{
		fileStreams: []*fakeModelFileStream{
			{chunks: modelFileChunks(metadataFile, "12", "345")},
		},
	}
	registry := &defaultModelRegistry{mxClient: client}
	buildURL := &url.URL{Scheme: BuildSchemeGCS, Host: "bucket", Path: "/model/build"}

	t.Log("Reject the accumulated stream before accepting oversized metadata")
	_, err := registry.readBuildFileBounded(t.Context(), buildURL, metadataFile, 4)
	require.ErrorIs(t, err, errBuildFileTooLarge)
	require.ErrorContains(t, err, "larger than 4 bytes")

	t.Log("Release the rejected metadata stream without canceling the caller")
	require.ErrorIs(t, client.filesContext.Err(), context.Canceled)
	require.NoError(t, t.Context().Err())
}

func TestGCSModelRegistrySnapshot_RequiresModelExpressClient(t *testing.T) {
	t.Parallel()

	t.Log("Construct a GCS registry without a Model Express client")
	registry, err := NewModelRegistry("gs://bucket/registry", nil)
	if err != nil {
		t.Fatalf("NewModelRegistry() error = %v", err)
	}

	t.Log("Attempt to normalize a remote build")
	_, err = normalizeRegistryFixtureBuild(context.Background(), registry, "model/build")
	if err == nil {
		t.Fatal("snapshot normalization error = nil, want error")
	}

	t.Log("Require Model Express for GCS registry reads")
	if !strings.Contains(err.Error(), "Model Express client is required for GCS model registry reads") {
		t.Fatalf("snapshot normalization error = %v, want Model Express required error", err)
	}
}

func TestGCSModelRegistrySnapshot_StreamFailures(t *testing.T) {
	t.Parallel()

	t.Log("Define Model Express RPC and chunk-stream failures")
	rpcErr := errors.New("rpc unavailable")
	recvErr := errors.New("stream interrupted")

	tests := []struct {
		name            string
		filesErr        error
		recvErr         error
		chunkPath       string
		chunkData       string
		chunkOffset     uint64
		chunkSize       uint64
		lastChunk       bool
		wantErr         error
		wantErrContains string
	}{
		{
			name:     "stream rpc error",
			filesErr: rpcErr,
			wantErr:  rpcErr,
		},
		{
			name:    "receive error",
			recvErr: recvErr,
			wantErr: recvErr,
		},
		{
			name:            "empty stream",
			wantErrContains: "returned no chunks",
		},
		{
			name: "unexpected relative path", chunkPath: "other.json", chunkData: "{}", chunkSize: 2, lastChunk: true,
			wantErrContains: `unexpected file "other.json"`,
		},
		{
			name: "out of order chunk", chunkPath: gbuildDeploymentV1CapnpFile, chunkData: "{}",
			chunkOffset: 1, chunkSize: 2, lastChunk: true,
			wantErrContains: "out-of-order chunk",
		},
		{
			name: "missing final chunk", chunkPath: gbuildDeploymentV1CapnpFile, chunkData: `{"topologies":[]}`,
			wantErrContains: "ended before final chunk",
		},
		{
			name: "final size mismatch", chunkPath: gbuildDeploymentV1CapnpFile, chunkData: "{}",
			chunkSize: 3, lastChunk: true,
			wantErrContains: "incomplete",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()

			t.Log("Construct the selected Model Express stream failure")
			client := &fakeModelServiceClient{filesErr: tt.filesErr}
			if tt.filesErr == nil {
				stream := &fakeModelFileStream{err: tt.recvErr}
				if tt.chunkPath != "" {
					stream.chunks = []*modelpb.FileChunk{{
						RelativePath: tt.chunkPath, Data: []byte(tt.chunkData), Offset: tt.chunkOffset,
						TotalSize: tt.chunkSize, IsLastChunk: tt.lastChunk,
					}}
				}
				client.fileStreams = []*fakeModelFileStream{stream}
			}

			registry, err := NewModelRegistry("gs://bucket/registry", client)
			if err != nil {
				t.Fatalf("NewModelRegistry() error = %v", err)
			}

			t.Log("Normalize through the selected failing stream")
			_, err = normalizeRegistryFixtureBuild(context.Background(), registry, "model/build")
			if err == nil {
				t.Fatal("snapshot normalization error = nil, want error")
			}

			t.Log("Preserve the selected transport or protocol failure")
			if tt.wantErr != nil && !errors.Is(err, tt.wantErr) {
				t.Fatalf("snapshot normalization error = %v, want %v", err, tt.wantErr)
			}
			if tt.wantErrContains != "" && !strings.Contains(err.Error(), tt.wantErrContains) {
				t.Fatalf("snapshot normalization error = %v, want substring %q", err, tt.wantErrContains)
			}
		})
	}
}

func TestRegistryEnsureDownloadedSkipsLocalBuilds(t *testing.T) {
	t.Log("Construct a registry without Model Express")
	registry, err := NewModelRegistry("", nil)
	require.NoError(t, err)

	t.Log("Accept an already-local build")
	ready, err := registry.EnsureDownloaded(context.Background(), mustParseURL(t, "file:///models/build"))
	require.NoError(t, err)
	require.True(t, ready)
}

func TestRegistryEnsureDownloaded(t *testing.T) {
	t.Log("Define terminal and in-progress first Model Express statuses")
	tests := []struct {
		name    string
		status  modelpb.ModelStatus
		message string
	}{
		{name: "downloaded", status: modelpb.ModelStatus_DOWNLOADED},
		{name: "downloading", status: modelpb.ModelStatus_DOWNLOADING},
		{name: "error", status: modelpb.ModelStatus_ERROR, message: "download failed"},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Log("Construct the selected first-status Model Express stream")
			client := &fakeModelServiceClient{
				stream: &fakeModelDownloadStream{
					updates: []*modelpb.ModelStatusUpdate{{Status: tt.status, Message: new(tt.message)}},
				},
			}
			registry := &defaultModelRegistry{mxClient: client}
			buildURL := mustParseURL(t, "gs://bucket/models/build")

			t.Log("Classify the first Model Express download status")
			ready, err := registry.EnsureDownloaded(context.Background(), buildURL)
			require.NotNil(t, client.request)
			require.Equal(t, buildURL.String(), client.request.ModelName)
			require.Equal(t, modelpb.ModelProvider_GCS, client.request.Provider)
			if tt.status == modelpb.ModelStatus_ERROR {
				require.ErrorContains(t, err, tt.message)
				require.False(t, ready)
				return
			}
			require.NoError(t, err)
			require.Equal(t, tt.status == modelpb.ModelStatus_DOWNLOADED, ready)
		})
	}
}

func TestRegistryDownloadDeadline(t *testing.T) {
	progress := &modelpb.ModelStatusUpdate{Status: modelpb.ModelStatus_DOWNLOADING}
	done := &modelpb.ModelStatusUpdate{Status: modelpb.ModelStatus_DOWNLOADED}
	failed := &modelpb.ModelStatusUpdate{Status: modelpb.ModelStatus_ERROR, Message: new("missing build")}
	for _, tc := range []struct {
		name    string
		stream  fakeModelDownloadStream
		ready   bool
		wantErr string
		elapsed time.Duration
	}{
		{name: "success", stream: fakeModelDownloadStream{updates: []*modelpb.ModelStatusUpdate{progress, done}}, ready: true},
		{name: "late error", stream: fakeModelDownloadStream{updates: []*modelpb.ModelStatusUpdate{progress, progress, failed}, delays: []time.Duration{2 * time.Second, 2 * time.Second, 6*time.Second - time.Millisecond}}, wantErr: "missing build", elapsed: 10*time.Second - time.Millisecond},
		{name: "no reply", stream: fakeModelDownloadStream{delays: []time.Duration{time.Minute}}, wantErr: "deadline exceeded", elapsed: 10 * time.Second},
		{name: "still downloading", stream: fakeModelDownloadStream{updates: []*modelpb.ModelStatusUpdate{progress, done}, delays: []time.Duration{2 * time.Second, 9 * time.Second}}, elapsed: 10 * time.Second},
		{name: "server deadline", stream: fakeModelDownloadStream{updates: []*modelpb.ModelStatusUpdate{progress}, err: status.Error(codes.DeadlineExceeded, "server timeout")}, wantErr: "server timeout"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				t.Log("Read past progress until completion or the caller's deadline")
				ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
				defer cancel()
				registry := &defaultModelRegistry{mxClient: &fakeModelServiceClient{stream: &tc.stream}}
				start := time.Now()
				ready, err := registry.EnsureDownloaded(ctx, mustParseURL(t, "gs://bucket/build"))
				require.Equal(t, tc.elapsed, time.Since(start))
				require.Equal(t, tc.ready, ready)
				if tc.wantErr != "" {
					require.ErrorContains(t, err, tc.wantErr)
				} else {
					require.NoError(t, err)
				}
			})
		})
	}
}

func TestRegistryEnsureDownloadedPropagatesTransportFailures(t *testing.T) {
	for _, scenario := range []struct {
		name string
		rpc  bool
		err  error
	}{
		{name: "RPC failure", rpc: true, err: errors.New("rpc unavailable")},
		{name: "receive failure", err: errors.New("stream interrupted")},
		{name: "empty stream", err: io.EOF},
	} {
		t.Run(scenario.name, func(t *testing.T) {
			t.Log("Construct the selected transport failure")
			client := &fakeModelServiceClient{stream: &fakeModelDownloadStream{err: scenario.err}}
			if scenario.rpc {
				client.err = scenario.err
			}
			registry := &defaultModelRegistry{mxClient: client}

			t.Log("Reject the failed or empty stream before classifying readiness")
			ready, err := registry.EnsureDownloaded(t.Context(), mustParseURL(t, "gs://bucket/models/build"))
			if scenario.err == io.EOF {
				require.ErrorContains(t, err, "returned no status")
			} else {
				require.ErrorIs(t, err, scenario.err)
			}
			require.False(t, ready)
		})
	}
}

func TestRegistryEnsureCheckpointDownloaded(t *testing.T) {
	const revision = "6cee5e81ee83917806bbde320786a8fb61efebee"
	t.Log("Define first Model Express statuses for a pinned checkpoint")
	tests := []struct {
		name           string
		status         modelpb.ModelStatus
		progress       *modelpb.ModelStatusUpdate
		resolved       *string
		wantDownloaded bool
		wantErr        string
	}{
		{name: "downloaded", status: modelpb.ModelStatus_DOWNLOADED, resolved: new(revision), wantDownloaded: true},
		{name: "downloading", status: modelpb.ModelStatus_DOWNLOADING, resolved: new(revision)},
		{name: "invalid progress before success", progress: &modelpb.ModelStatusUpdate{Status: modelpb.ModelStatus_DOWNLOADING, ResolvedRevision: new("other")}, status: modelpb.ModelStatus_DOWNLOADED, resolved: new(revision), wantErr: "other"},
		{
			name:    "server without revision support",
			status:  modelpb.ModelStatus_DOWNLOADED,
			wantErr: "checkpoint downloads require Model Express 0.6.0 or later",
		},
		{
			name:     "different resolved revision after progress",
			progress: &modelpb.ModelStatusUpdate{Status: modelpb.ModelStatus_DOWNLOADING, ResolvedRevision: new(revision)},
			status:   modelpb.ModelStatus_DOWNLOADED,
			resolved: new("0000000000000000000000000000000000000000"),
			wantErr:  `resolved "openai/gpt-oss-20b" to revision "0000000000000000000000000000000000000000", want "` + revision + `"`,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			stream := &fakeModelDownloadStream{}
			if tt.progress != nil {
				stream.updates = append(stream.updates, tt.progress)
			}
			stream.updates = append(stream.updates, &modelpb.ModelStatusUpdate{Status: tt.status, ResolvedRevision: tt.resolved})
			client := &fakeModelServiceClient{stream: stream}
			registry := &defaultModelRegistry{mxClient: client}
			checkpoint := &Checkpoint{
				Model:    "openai/gpt-oss-20b",
				Revision: revision,
			}

			t.Log("Request the pinned Hugging Face revision with weights")
			downloaded, err := registry.EnsureCheckpointDownloaded(t.Context(), checkpoint)
			require.NotNil(t, client.request)
			require.Equal(t, "openai/gpt-oss-20b", client.request.GetModelName())
			require.Equal(t, modelpb.ModelProvider_HUGGING_FACE, client.request.GetProvider())
			require.Equal(t, revision, client.request.GetRevision())
			require.False(t, client.request.GetIgnoreWeights())

			t.Log("Accept only the requested revision")
			if tt.wantErr != "" {
				require.ErrorContains(t, err, tt.wantErr)
			} else {
				require.NoError(t, err)
			}
			require.Equal(t, tt.wantDownloaded, downloaded)
		})
	}
}

func TestRegistryEnsureCheckpointDownloadedRequiresModelExpress(t *testing.T) {
	t.Log("Construct a registry without Model Express")
	registry, err := NewModelRegistry("", nil)
	require.NoError(t, err)

	t.Log("Reject the checkpoint with the missing operator setting")
	downloaded, err := registry.EnsureCheckpointDownloaded(t.Context(), &Checkpoint{
		Model:    "openai/gpt-oss-20b",
		Revision: "6cee5e81ee83917806bbde320786a8fb61efebee",
	})
	require.EqualError(t, err,
		`checkpoint "openai/gpt-oss-20b@6cee5e81ee83917806bbde320786a8fb61efebee" requires Model Express; configure infrastructure.modelExpressURL`)
	require.False(t, downloaded)
}
