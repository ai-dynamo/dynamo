/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package webhook

import (
	"context"
	"net/http"
	"strings"

	configv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/config/v1alpha1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/features"
	authenticationv1 "k8s.io/api/authentication/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"sigs.k8s.io/controller-runtime/pkg/client"
	logf "sigs.k8s.io/controller-runtime/pkg/log"
	"sigs.k8s.io/controller-runtime/pkg/webhook/admission"
)

var webhookCommonLog = logf.Log.WithName("webhook-common")

// ExcludedNamespacesChecker defines the interface for checking namespace exclusions
// This matches controller_common.ExcludedNamespacesInterface to allow reuse of the
// lease-based coordination mechanism.
type ExcludedNamespacesChecker interface {
	Contains(namespace string) bool
}

// webhookExcludedNamespaces holds the excluded namespaces checker (usually leaseWatcher).
// This is set by main.go and shared across admission handlers.
var webhookExcludedNamespaces ExcludedNamespacesChecker

// SetExcludedNamespaces sets the excluded namespaces checker for all webhooks.
// This should be called from main.go before starting the webhook server.
func SetExcludedNamespaces(checker ExcludedNamespacesChecker) {
	webhookExcludedNamespaces = checker
}

// GetExcludedNamespaces returns the current excluded namespaces checker.
func GetExcludedNamespaces() ExcludedNamespacesChecker {
	return webhookExcludedNamespaces
}

// LeaseAwareValidator wraps a Validator and adds lease-based namespace exclusion logic.
// It checks if a namespace-restricted operator is managing the namespace (via active lease)
// before delegating validation to the underlying validator.
//
// This implements the Decorator pattern to transparently add coordination logic without
// modifying the actual validation implementations.
type LeaseAwareValidator[T client.Object] struct {
	validator          admission.Validator[T]
	excludedNamespaces ExcludedNamespacesChecker
}

// LeaseAwareDefaulter skips defaulting in namespaces owned by namespace-restricted operators.
type LeaseAwareDefaulter struct {
	defaulter          admission.Defaulter[runtime.Object]
	excludedNamespaces ExcludedNamespacesChecker
}

// WithGate makes gate available through the admission request context and fails if it is missing.
func WithGate(webhook *admission.Webhook, gate features.Gate) *admission.Webhook {
	handler := webhook.Handler
	webhook.Handler = admission.HandlerFunc(func(ctx context.Context, req admission.Request) admission.Response {
		features.MustGateFrom(ctx)
		return handler.Handle(ctx, req)
	})
	webhook.WithContextFunc = func(ctx context.Context, _ *http.Request) context.Context {
		return features.WithGate(ctx, gate)
	}
	return webhook
}

type defaultDiscoveryBackendContextKey struct{}

// WithDefaultDiscoveryBackend makes the operator's default discovery backend available through
// the admission request context and fails if it is missing. It keeps the context that webhook
// already attaches, so it composes with WithGate.
func WithDefaultDiscoveryBackend(webhook *admission.Webhook, backend configv1alpha1.DiscoveryBackend) *admission.Webhook {
	handler := webhook.Handler
	webhook.Handler = admission.HandlerFunc(func(ctx context.Context, req admission.Request) admission.Response {
		MustDefaultDiscoveryBackendFrom(ctx)
		return handler.Handle(ctx, req)
	})
	contextFunc := webhook.WithContextFunc
	webhook.WithContextFunc = func(ctx context.Context, request *http.Request) context.Context {
		if contextFunc != nil {
			ctx = contextFunc(ctx, request)
		}
		return ContextWithDefaultDiscoveryBackend(ctx, backend)
	}
	return webhook
}

// ContextWithDefaultDiscoveryBackend attaches the operator's default discovery backend to a request context.
func ContextWithDefaultDiscoveryBackend(ctx context.Context, backend configv1alpha1.DiscoveryBackend) context.Context {
	return context.WithValue(ctx, defaultDiscoveryBackendContextKey{}, backend)
}

// MustDefaultDiscoveryBackendFrom returns the operator's default discovery backend or panics when
// none is attached, so broken context plumbing fails immediately.
func MustDefaultDiscoveryBackendFrom(ctx context.Context) configv1alpha1.DiscoveryBackend {
	backend, ok := ctx.Value(defaultDiscoveryBackendContextKey{}).(configv1alpha1.DiscoveryBackend)
	if !ok {
		panic("default discovery backend missing from context")
	}
	return backend
}

// NewLeaseAwareValidator creates a new LeaseAwareValidator that wraps the given validator.
// If excludedNamespaces is nil, the wrapper acts as a pass-through (no filtering).
func NewLeaseAwareValidator[T client.Object](validator admission.Validator[T], excludedNamespaces ExcludedNamespacesChecker) admission.Validator[T] {
	if excludedNamespaces == nil {
		// No exclusion logic needed, return validator as-is
		return validator
	}
	return &LeaseAwareValidator[T]{
		validator:          validator,
		excludedNamespaces: excludedNamespaces,
	}
}

// NewLeaseAwareDefaulter creates a defaulter that skips namespaces claimed by a Lease.
// If excludedNamespaces is nil, the defaulter is returned unchanged.
func NewLeaseAwareDefaulter(defaulter admission.Defaulter[runtime.Object], excludedNamespaces ExcludedNamespacesChecker) admission.Defaulter[runtime.Object] {
	if excludedNamespaces == nil {
		return defaulter
	}
	return &LeaseAwareDefaulter{
		defaulter:          defaulter,
		excludedNamespaces: excludedNamespaces,
	}
}

// ValidateCreate implements admission.Validator.
func (v *LeaseAwareValidator[T]) ValidateCreate(ctx context.Context, obj T) (admission.Warnings, error) {
	if shouldSkipAdmission(obj, v.excludedNamespaces) {
		return nil, nil
	}
	return v.validator.ValidateCreate(ctx, obj)
}

// ValidateUpdate implements admission.Validator.
func (v *LeaseAwareValidator[T]) ValidateUpdate(ctx context.Context, oldObj, newObj T) (admission.Warnings, error) {
	if shouldSkipAdmission(newObj, v.excludedNamespaces) {
		return nil, nil
	}
	return v.validator.ValidateUpdate(ctx, oldObj, newObj)
}

// ValidateDelete implements admission.Validator.
func (v *LeaseAwareValidator[T]) ValidateDelete(ctx context.Context, obj T) (admission.Warnings, error) {
	if shouldSkipAdmission(obj, v.excludedNamespaces) {
		return nil, nil
	}
	return v.validator.ValidateDelete(ctx, obj)
}

// Default implements admission.CustomDefaulter.
func (d *LeaseAwareDefaulter) Default(ctx context.Context, obj runtime.Object) error {
	if shouldSkipAdmission(obj, d.excludedNamespaces) {
		return nil
	}
	return d.defaulter.Default(ctx, obj)
}

func shouldSkipAdmission(obj runtime.Object, excludedNamespaces ExcludedNamespacesChecker) bool {
	// Try to extract namespace from object using client.Object interface
	clientObj, ok := obj.(client.Object)
	if !ok {
		// If we can't determine the namespace, don't skip (fail-safe)
		return false
	}

	namespace := clientObj.GetNamespace()
	if excludedNamespaces.Contains(namespace) {
		webhookCommonLog.Info("skipping admission - namespace has namespace-restricted operator",
			"name", clientObj.GetName(),
			"namespace", namespace,
			"kind", obj.GetObjectKind().GroupVersionKind().Kind)
		return true
	}

	return false
}

// CanModifyDGDReplicas checks if the request comes from a service account authorized
// to modify DGD replicas when scaling adapter is enabled.
//
// operatorPrincipal is the full Kubernetes username
// (system:serviceaccount:<namespace>:<name>) of the operator's own service account,
// auto-detected at startup via the Kubernetes Downward API. It may be empty if
// the Downward API env vars were not set.
//
// Authorization is checked in two ways:
//  1. Exact match against operatorPrincipal.
//  2. Name-only match for the planner SA, which the operator creates in every DGD
//     namespace with a well-known constant name. Because the namespace is only known
//     at runtime, it cannot be enumerated statically.
func CanModifyDGDReplicas(operatorPrincipal string, userInfo authenticationv1.UserInfo) bool {
	username := userInfo.Username

	if !strings.HasPrefix(username, "system:serviceaccount:") {
		return false
	}

	if operatorPrincipal != "" && username == operatorPrincipal {
		webhookCommonLog.V(1).Info("allowing DGD replicas modification",
			"username", username,
			"matchType", "operatorPrincipal")
		return true
	}

	parts := strings.Split(username, ":")
	if len(parts) == 4 && parts[3] == consts.PlannerServiceAccountName {
		webhookCommonLog.V(1).Info("allowing DGD replicas modification",
			"username", username,
			"matchType", "plannerSA")
		return true
	}

	return false
}
