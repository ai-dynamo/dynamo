/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package secrets

import (
	"context"
	"net/http"
	"net/url"
	"os"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/go-logr/zapr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.uber.org/zap"
	"go.uber.org/zap/zapcore"
	"go.uber.org/zap/zaptest/observer"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/client-go/kubernetes/scheme"
	"k8s.io/client-go/rest"
	k8sCache "k8s.io/client-go/tools/cache"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"
	"sigs.k8s.io/controller-runtime/pkg/envtest"
)

// loggedMessages returns the messages of the log entries observed so far,
// oldest first.
func loggedMessages(observed *observer.ObservedLogs) []string {
	var messages []string
	for _, entry := range observed.All() {
		messages = append(messages, entry.Message)
	}
	return messages
}

// secretRequests records the URL of every request for Secrets that is sent
// through a transport it wraps.
type secretRequests struct {
	mu   sync.Mutex
	urls []url.URL
}

// wrap returns a transport that records requests for Secrets and sends every
// request on through next.
func (r *secretRequests) wrap(next http.RoundTripper) http.RoundTripper {
	return secretRequestTransport{requests: r, next: next}
}

// recorded returns the URLs of the requests for Secrets sent so far.
func (r *secretRequests) recorded() []url.URL {
	r.mu.Lock()
	defer r.mu.Unlock()
	return slices.Clone(r.urls)
}

type secretRequestTransport struct {
	requests *secretRequests
	next     http.RoundTripper
}

func (t secretRequestTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	if strings.Contains(req.URL.Path, "/secrets") {
		t.requests.mu.Lock()
		t.requests.urls = append(t.requests.urls, *req.URL)
		t.requests.mu.Unlock()
	}
	return t.next.RoundTrip(req)
}

func TestStartDockerSecretIndex(t *testing.T) {
	if os.Getenv("KUBEBUILDER_ASSETS") == "" {
		t.Skip("KUBEBUILDER_ASSETS is not set")
	}

	t.Log("Start a local API server")
	env := &envtest.Environment{UseExistingCluster: new(false)}
	cfg, err := env.Start()
	require.NoError(t, err)
	t.Cleanup(func() { require.NoError(t, env.Stop()) })
	writer, err := client.New(cfg, client.Options{Scheme: scheme.Scheme})
	require.NoError(t, err)

	t.Log("Create registry Secrets, one of them malformed, and unrelated Opaque Secrets in two namespaces")
	const registry = "registry.example.com"
	registryConfig := map[string][]byte{corev1.DockerConfigJsonKey: []byte(`{"auths":{"registry.example.com":{}}}`)}
	malformedConfig := map[string][]byte{corev1.DockerConfigJsonKey: []byte(`{"auths":"not a map of registries"}`)}
	unrelatedData := map[string][]byte{"payload": []byte("not a registry credential")}
	fixture := []client.Object{
		&corev1.Namespace{Name: "target"},
		&corev1.Namespace{Name: "other"},
		&corev1.Secret{Name: "pull-a", Namespace: "target", Type: corev1.SecretTypeDockerConfigJson, Data: registryConfig},
		&corev1.Secret{Name: "pull-b", Namespace: "target", Type: corev1.SecretTypeDockerConfigJson, Data: registryConfig},
		&corev1.Secret{Name: "pull-c", Namespace: "other", Type: corev1.SecretTypeDockerConfigJson, Data: registryConfig},
		&corev1.Secret{Name: "pull-malformed", Namespace: "other", Type: corev1.SecretTypeDockerConfigJson, Data: malformedConfig},
		&corev1.Secret{Name: "unrelated", Namespace: "target", Type: corev1.SecretTypeOpaque, Data: unrelatedData},
		&corev1.Secret{Name: "unrelated", Namespace: "other", Type: corev1.SecretTypeOpaque, Data: unrelatedData},
	}
	for _, object := range fixture {
		require.NoError(t, writer.Create(t.Context(), object))
	}

	tests := []struct {
		name                string
		restrictedNamespace string
		wantRequestPath     string
		wantCached          []string
		wantOtherSecrets    []string
		wantStartupMessages []string
		wantLiveMessages    []string
	}{
		{
			name:             "cluster-wide with a malformed registry Secret in scope",
			wantRequestPath:  "/api/v1/secrets",
			wantCached:       []string{"other/pull-c", "other/pull-malformed", "target/pull-a", "target/pull-b"},
			wantOtherSecrets: []string{"pull-c"},
			wantStartupMessages: []string{
				"Secret informer cache synced and ready",
				"initial docker secrets index refresh completed with errors; continuing startup",
			},
			// Every rebuild reports the malformed Secret and still indexes the others.
			wantLiveMessages: []string{
				"refreshing docker secrets index after secret creation...",
				"unable to refresh docker secrets index after secret creation",
				"refreshing docker secrets index after secret update...",
				"unable to refresh docker secrets index after secret update",
				"refreshing docker secrets index after secret deletion...",
				"unable to refresh docker secrets index after secret deletion",
			},
		},
		{
			name:                "restricted namespace",
			restrictedNamespace: "target",
			wantRequestPath:     "/api/v1/namespaces/target/secrets",
			wantCached:          []string{"target/pull-a", "target/pull-b"},
			wantStartupMessages: []string{
				"Secret informer cache synced and ready",
				"initial docker secrets index refreshed",
			},
			wantLiveMessages: []string{
				"refreshing docker secrets index after secret creation...",
				"docker secrets index refreshed after secret creation",
				"refreshing docker secrets index after secret update...",
				"docker secrets index refreshed after secret update",
				"refreshing docker secrets index after secret deletion...",
				"docker secrets index refreshed after secret deletion",
			},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			ctx := t.Context()

			t.Log("Start the index while recording its requests for Secrets and its log messages")
			requests := &secretRequests{}
			recordedCfg := rest.CopyConfig(cfg)
			recordedCfg.Wrap(requests.wrap)
			core, logged := observer.New(zapcore.InfoLevel)
			indexer, err := StartDockerSecretIndex(
				ctx, recordedCfg, scheme.Scheme, tc.restrictedNamespace, zapr.NewLogger(zap.New(core)),
			)
			require.NoError(t, err)

			t.Log("Verify the index answers with the well-formed registry Secrets in scope")
			got, err := indexer.GetSecrets("target", registry)
			require.NoError(t, err)
			assert.Equal(t, []string{"pull-a", "pull-b"}, got)
			got, err = indexer.GetSecrets("other", registry)
			require.NoError(t, err)
			assert.Equal(t, tc.wantOtherSecrets, got)

			t.Log("Verify the cache holds the registry Secrets in scope and no other Secret")
			cached := &corev1.SecretList{}
			require.NoError(t, indexer.client.List(ctx, cached))
			cachedNames := make([]string, 0, len(cached.Items))
			for _, secret := range cached.Items {
				assert.Equal(t, corev1.SecretTypeDockerConfigJson, secret.Type)
				cachedNames = append(cachedNames, secret.Namespace+"/"+secret.Name)
			}
			slices.Sort(cachedNames)
			assert.Equal(t, tc.wantCached, cachedNames)

			t.Log("Verify startup built the index once and not once more per existing registry Secret")
			assert.Equal(t, tc.wantStartupMessages, loggedMessages(logged))

			t.Log("Create a registry Secret and wait for the index to list it")
			live := &corev1.Secret{
				Name: "pull-live", Namespace: "target", Type: corev1.SecretTypeDockerConfigJson, Data: registryConfig,
			}
			require.NoError(t, writer.Create(ctx, live))
			t.Cleanup(func() {
				require.NoError(t, client.IgnoreNotFound(writer.Delete(context.Background(), live)))
			})
			require.EventuallyWithT(t, func(c *assert.CollectT) {
				got, err := indexer.GetSecrets("target", registry)
				require.NoError(c, err)
				assert.Equal(c, []string{"pull-a", "pull-b", "pull-live"}, got)
			}, 10*time.Second, 50*time.Millisecond)

			t.Log("Point that Secret at another registry host and wait for the index to follow")
			live.Data = map[string][]byte{corev1.DockerConfigJsonKey: []byte(`{"auths":{"mirror.example.com":{}}}`)}
			require.NoError(t, writer.Update(ctx, live))
			require.EventuallyWithT(t, func(c *assert.CollectT) {
				got, err := indexer.GetSecrets("target", "mirror.example.com")
				require.NoError(c, err)
				assert.Equal(c, []string{"pull-live"}, got)
				got, err = indexer.GetSecrets("target", registry)
				require.NoError(c, err)
				assert.Equal(c, []string{"pull-a", "pull-b"}, got)
			}, 10*time.Second, 50*time.Millisecond)

			t.Log("Delete that Secret and wait for the index to drop it")
			require.NoError(t, writer.Delete(ctx, live))
			require.EventuallyWithT(t, func(c *assert.CollectT) {
				got, err := indexer.GetSecrets("target", "mirror.example.com")
				require.NoError(c, err)
				assert.Empty(c, got)
			}, 10*time.Second, 50*time.Millisecond)

			t.Log("Verify each of the three changes rebuilt the index exactly once")
			wantMessages := slices.Concat(tc.wantStartupMessages, tc.wantLiveMessages)
			require.EventuallyWithT(t, func(c *assert.CollectT) {
				assert.Equal(c, wantMessages, loggedMessages(logged))
			}, 10*time.Second, 50*time.Millisecond)

			t.Log("Verify every request for Secrets carried the type selector and stayed in scope")
			requestURLs := requests.recorded()
			require.NotEmpty(t, requestURLs)
			for _, requestURL := range requestURLs {
				assert.Equal(t, tc.wantRequestPath, requestURL.Path)
				assert.Equal(t, "type=kubernetes.io/dockerconfigjson", requestURL.Query().Get("fieldSelector"))
			}
		})
	}
}

func TestDockerSecretEventHandler(t *testing.T) {
	pullSecret := &corev1.Secret{
		Name:            "pull",
		Namespace:       "default",
		ResourceVersion: "1",
		Type:            corev1.SecretTypeDockerConfigJson,
		Data:            map[string][]byte{corev1.DockerConfigJsonKey: []byte(`{"auths":{"registry.example.com":{}}}`)},
	}
	changedPullSecret := pullSecret.DeepCopy()
	changedPullSecret.ResourceVersion = "2"

	tests := []struct {
		name            string
		event           string
		oldObj          any
		obj             any
		isInInitialList bool
		wantSecrets     []string
		wantMessages    []string
	}{
		{
			name:            "add from the initial list is skipped",
			event:           "add",
			obj:             pullSecret,
			isInInitialList: true,
		},
		{
			name:        "add after the initial list rebuilds the index",
			event:       "add",
			obj:         pullSecret,
			wantSecrets: []string{"pull"},
			wantMessages: []string{
				"refreshing docker secrets index after secret creation...",
				"docker secrets index refreshed after secret creation",
			},
		},
		{
			name:   "update from a resync is skipped",
			event:  "update",
			oldObj: pullSecret,
			obj:    pullSecret,
		},
		{
			name:        "update with a new resourceVersion rebuilds the index",
			event:       "update",
			oldObj:      pullSecret,
			obj:         changedPullSecret,
			wantSecrets: []string{"pull"},
			wantMessages: []string{
				"refreshing docker secrets index after secret update...",
				"docker secrets index refreshed after secret update",
			},
		},
		{
			name:        "delete rebuilds the index",
			event:       "delete",
			obj:         pullSecret,
			wantSecrets: []string{"pull"},
			wantMessages: []string{
				"refreshing docker secrets index after secret deletion...",
				"docker secrets index refreshed after secret deletion",
			},
		},
		{
			name:        "delete delivered as a tombstone rebuilds the index",
			event:       "delete",
			obj:         k8sCache.DeletedFinalStateUnknown{Key: "default/pull", Obj: pullSecret},
			wantSecrets: []string{"pull"},
			wantMessages: []string{
				"refreshing docker secrets index after secret deletion...",
				"docker secrets index refreshed after secret deletion",
			},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Log("Build an empty index over a reader that holds one registry Secret")
			reader := fake.NewClientBuilder().WithScheme(scheme.Scheme).WithObjects(pullSecret.DeepCopy()).Build()
			indexer := NewDockerSecretIndexer(reader, "")
			core, logged := observer.New(zapcore.InfoLevel)
			handler := dockerSecretEventHandler(t.Context(), indexer, zapr.NewLogger(zap.New(core)))

			t.Log("Deliver the event to the handler")
			switch tc.event {
			case "add":
				handler.OnAdd(tc.obj, tc.isInInitialList)
			case "update":
				handler.OnUpdate(tc.oldObj, tc.obj)
			case "delete":
				handler.OnDelete(tc.obj)
			default:
				t.Fatalf("unknown event %q", tc.event)
			}

			t.Log("Verify the index picked up the reader's Secret only when the event calls for a rebuild")
			got, err := indexer.GetSecrets("default", "registry.example.com")
			require.NoError(t, err)
			assert.Equal(t, tc.wantSecrets, got)
			assert.Equal(t, tc.wantMessages, loggedMessages(logged))
		})
	}
}
