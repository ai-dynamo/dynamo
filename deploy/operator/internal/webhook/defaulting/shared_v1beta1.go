/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package defaulting

import (
	nvidiacomv1beta1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/provideroverride"
	"k8s.io/utils/ptr"
)

type dynamoComponentDeploymentSharedSpecDefaultOptions struct {
	defaultReplicas        bool
	defaultProviderTargets bool
	provider               string
	providerSelected       bool
	providerMinimum        bool
	// storedReplicas is the stored object's replica count for this component on
	// UPDATE, and nil on CREATE or when the stored object has no count for it.
	storedReplicas *int32
}

func defaultDynamoComponentDeploymentSharedSpec(
	component *nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec,
	opts dynamoComponentDeploymentSharedSpecDefaultOptions,
) {
	if opts.defaultProviderTargets && component.ProviderOverride != nil {
		provideroverride.DefaultTarget(
			component.ProviderOverride,
			opts.provider,
			provideroverride.ScopeComponent,
			component,
		)
	}

	// The scaling adapter owns an adapter-managed count, so an UPDATE that omits it
	// keeps the stored count; every other omitted count defaults to 1.
	if opts.defaultReplicas && !component.IsLPX() && component.Replicas == nil {
		if component.ScalingAdapter != nil {
			component.Replicas = new(ptr.Deref(opts.storedReplicas, int32(1)))
		} else {
			component.Replicas = new(int32(1))
		}
	}
	if opts.providerSelected && opts.provider == consts.WorkloadProviderGrove &&
		!opts.providerMinimum && component.MinAvailable == nil {
		component.MinAvailable = new(int32(1))
	}

	for i := range component.Roles {
		defaultComponentRoleSpec(&component.Roles[i], componentRoleSpecDefaultOptions{
			component:              component,
			defaultProviderTargets: opts.defaultProviderTargets,
			provider:               opts.provider,
		})
	}
}

type componentRoleSpecDefaultOptions struct {
	component              *nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec
	defaultProviderTargets bool
	provider               string
}

func defaultComponentRoleSpec(
	role *nvidiacomv1beta1.ComponentRoleSpec,
	opts componentRoleSpecDefaultOptions,
) {
	if opts.component.Multinode != nil && role.Replicas == nil {
		switch role.Name {
		case nvidiacomv1beta1.ComponentRoleLeader:
			role.Replicas = new(int32(1))
		case nvidiacomv1beta1.ComponentRoleWorker:
			if opts.component.Multinode.NodeCount >= 2 {
				role.Replicas = new(opts.component.Multinode.NodeCount - 1)
			}
		}
	}

	if !opts.defaultProviderTargets || role.ProviderOverride == nil {
		return
	}
	scope, ok := provideroverride.ScopeForComponentRole(role.Name)
	if ok {
		provideroverride.DefaultTarget(role.ProviderOverride, opts.provider, scope, opts.component)
	}
}
