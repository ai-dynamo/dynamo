/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package webhook

import (
	"context"
	"net/http"
	"testing"

	configv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/config/v1alpha1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/features"
	authenticationv1 "k8s.io/api/authentication/v1"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"sigs.k8s.io/controller-runtime/pkg/webhook/admission"
)

type testExcludedNamespaces map[string]bool

func (e testExcludedNamespaces) Contains(namespace string) bool {
	return e[namespace]
}

type countingDefaulter struct {
	calls int
}

func (d *countingDefaulter) Default(context.Context, runtime.Object) error {
	d.calls++
	return nil
}

func TestLeaseAwareDefaulter(t *testing.T) {
	defaulter := &countingDefaulter{}
	wrapped := NewLeaseAwareDefaulter(defaulter, testExcludedNamespaces{"claimed": true})

	if err := wrapped.Default(context.Background(), &corev1.ConfigMap{
		Namespace: "claimed",
	}); err != nil {
		t.Fatalf("defaulting excluded namespace: %v", err)
	}
	if defaulter.calls != 0 {
		t.Fatalf("excluded namespace called defaulter %d times, want 0", defaulter.calls)
	}

	if err := wrapped.Default(context.Background(), &corev1.ConfigMap{
		Namespace: "unclaimed",
	}); err != nil {
		t.Fatalf("defaulting unclaimed namespace: %v", err)
	}
	if defaulter.calls != 1 {
		t.Fatalf("unclaimed namespace called defaulter %d times, want 1", defaulter.calls)
	}
}

func TestLeaseAwareDefaulterWithoutChecker(t *testing.T) {
	defaulter := &countingDefaulter{}
	wrapped := NewLeaseAwareDefaulter(defaulter, nil)
	if wrapped != defaulter {
		t.Fatal("defaulter without a checker should be returned unchanged")
	}
}

func TestWithGate(t *testing.T) {
	webhook := WithGate(&admission.Webhook{Handler: admission.HandlerFunc(func(context.Context, admission.Request) admission.Response {
		return admission.Allowed("handled")
	})}, features.Gates{Grove: true})
	ctx := webhook.WithContextFunc(context.Background(), &http.Request{})
	if !features.MustGateFrom(ctx).Enabled(features.Grove) {
		t.Fatal("Grove gate missing from webhook context")
	}
	if response := webhook.Handler.Handle(ctx, admission.Request{}); !response.Allowed {
		t.Fatal("handler rejected request with gate context")
	}
}

func TestWithGateRequiresGateContext(t *testing.T) {
	webhook := WithGate(&admission.Webhook{Handler: admission.HandlerFunc(func(context.Context, admission.Request) admission.Response {
		return admission.Allowed("handled")
	})}, features.Defaults())
	defer func() {
		if recover() == nil {
			t.Fatal("handler did not panic without gate context")
		}
	}()
	webhook.Handler.Handle(context.Background(), admission.Request{})
}

func TestWithDefaultDiscoveryBackend(t *testing.T) {
	tests := []struct {
		name    string
		backend configv1alpha1.DiscoveryBackend
	}{
		{name: "kubernetes", backend: configv1alpha1.DiscoveryBackendKubernetes},
		{name: "etcd", backend: configv1alpha1.DiscoveryBackendEtcd},
		{name: "unset operator default stays distinguishable from a missing context value"},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Log("Wrap a webhook that already attaches the feature gates")
			webhook := WithDefaultDiscoveryBackend(
				WithGate(&admission.Webhook{Handler: admission.HandlerFunc(func(context.Context, admission.Request) admission.Response {
					return admission.Allowed("handled")
				})}, features.Gates{Grove: true}),
				tt.backend,
			)

			t.Log("Verify the request context carries both the backend and the gates")
			ctx := webhook.WithContextFunc(context.Background(), &http.Request{})
			if got := MustDefaultDiscoveryBackendFrom(ctx); got != tt.backend {
				t.Fatalf("default discovery backend = %q, want %q", got, tt.backend)
			}
			if !features.MustGateFrom(ctx).Enabled(features.Grove) {
				t.Fatal("Grove gate missing from webhook context")
			}

			t.Log("Verify the handler runs with that context")
			if response := webhook.Handler.Handle(ctx, admission.Request{}); !response.Allowed {
				t.Fatal("handler rejected request with the default discovery backend context")
			}
		})
	}
}

func TestWithDefaultDiscoveryBackendRequiresContext(t *testing.T) {
	t.Log("Wrap a webhook that attaches no other context")
	webhook := WithDefaultDiscoveryBackend(&admission.Webhook{Handler: admission.HandlerFunc(func(context.Context, admission.Request) admission.Response {
		return admission.Allowed("handled")
	})}, configv1alpha1.DiscoveryBackendKubernetes)

	t.Log("Verify the handler panics when the request context was not built by the webhook")
	defer func() {
		if recover() == nil {
			t.Fatal("handler did not panic without the default discovery backend context")
		}
	}()
	webhook.Handler.Handle(context.Background(), admission.Request{})
}

func TestCanModifyDGDReplicas(t *testing.T) {
	tests := []struct {
		name          string
		principal     string
		username      string
		expectAllowed bool
	}{
		{
			name:          "operator SA with standard Helm release (dynamo-platform)",
			principal:     "system:serviceaccount:dynamo-system:dynamo-platform-dynamo-operator-controller-manager",
			username:      "system:serviceaccount:dynamo-system:dynamo-platform-dynamo-operator-controller-manager",
			expectAllowed: true,
		},
		{
			name:          "operator SA with collapsed Helm release (dynamo-operator) — the bug scenario",
			principal:     "system:serviceaccount:dynamo-system:dynamo-operator-controller-manager",
			username:      "system:serviceaccount:dynamo-system:dynamo-operator-controller-manager",
			expectAllowed: true,
		},
		{
			name:          "operator SA auto-detected from downward API",
			principal:     "system:serviceaccount:custom-ns:my-release-controller-manager",
			username:      "system:serviceaccount:custom-ns:my-release-controller-manager",
			expectAllowed: true,
		},
		{
			name:          "operator SA wrong namespace is rejected",
			principal:     "system:serviceaccount:dynamo-system:dynamo-operator-controller-manager",
			username:      "system:serviceaccount:other-ns:dynamo-operator-controller-manager",
			expectAllowed: false,
		},
		{
			name:          "planner SA allowed in any namespace (well-known name)",
			principal:     "system:serviceaccount:dynamo-system:dynamo-operator-controller-manager",
			username:      "system:serviceaccount:user-ns:planner-serviceaccount",
			expectAllowed: true,
		},
		{
			name:          "planner SA allowed with no operator principal set",
			principal:     "",
			username:      "system:serviceaccount:other-ns:planner-serviceaccount",
			expectAllowed: true,
		},
		{
			name:          "unauthorized SA rejected",
			principal:     "system:serviceaccount:dynamo-system:dynamo-operator-controller-manager",
			username:      "system:serviceaccount:user-ns:some-random-sa",
			expectAllowed: false,
		},
		{
			name:          "non-SA user rejected",
			principal:     "system:serviceaccount:dynamo-system:dynamo-operator-controller-manager",
			username:      "admin@example.com",
			expectAllowed: false,
		},
		{
			name:          "malformed SA username rejected",
			principal:     "system:serviceaccount:dynamo-system:dynamo-operator-controller-manager",
			username:      "system:serviceaccount:only-three-parts",
			expectAllowed: false,
		},
		{
			name:          "empty operator principal still permits planner",
			principal:     "",
			username:      "system:serviceaccount:ns:planner-serviceaccount",
			expectAllowed: true,
		},
		{
			name:          "empty operator principal rejects other SA",
			principal:     "",
			username:      "system:serviceaccount:ns:dynamo-operator-controller-manager",
			expectAllowed: false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			userInfo := authenticationv1.UserInfo{Username: tt.username}
			got := CanModifyDGDReplicas(tt.principal, userInfo)
			if got != tt.expectAllowed {
				t.Errorf("CanModifyDGDReplicas() = %v, want %v", got, tt.expectAllowed)
			}
		})
	}
}
