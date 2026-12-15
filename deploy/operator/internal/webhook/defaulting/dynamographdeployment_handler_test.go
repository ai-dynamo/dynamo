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

package defaulting

import (
	"context"
	"encoding/json"
	"reflect"
	"testing"

	nvidiacomv1beta1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/features"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/provideroverride"
	admissionv1 "k8s.io/api/admission/v1"
	apiextensionsv1 "k8s.io/apiextensions-apiserver/pkg/apis/apiextensions/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/utils/ptr"
	"sigs.k8s.io/controller-runtime/pkg/webhook/admission"
)

// admissionCtx builds a context carrying an admission request for the given operation and kind.
func admissionCtx(op admissionv1.Operation, kind schema.GroupVersionKind) context.Context {
	ctx := admission.NewContextWithRequest(context.Background(), admission.Request{
		Operation: op,
		Kind: metav1.GroupVersionKind{
			Group:   kind.Group,
			Version: kind.Version,
			Kind:    kind.Kind,
		},
	})
	return features.WithGate(ctx, features.Defaults())
}

func TestDGDDefaulter_Default(t *testing.T) {
	const testVersion = "0.8.0"

	tests := []struct {
		name            string
		operatorVersion string
		ctx             context.Context
		dgd             *nvidiacomv1beta1.DynamoGraphDeployment
		wantAnnotation  string
		wantErr         bool
	}{
		{
			name:            "CREATE stamps operator version on new DGD without annotations",
			operatorVersion: testVersion,
			ctx:             admissionCtx(admissionv1.Create, nvidiacomv1beta1.DynamoGraphDeploymentGVK),
			dgd: &nvidiacomv1beta1.DynamoGraphDeployment{
				Name:      "test-dgd",
				Namespace: "default",
			},
			wantAnnotation: testVersion,
		},
		{
			name:            "CREATE stamps operator version on DGD with existing annotations",
			operatorVersion: testVersion,
			ctx:             admissionCtx(admissionv1.Create, nvidiacomv1beta1.DynamoGraphDeploymentGVK),
			dgd: &nvidiacomv1beta1.DynamoGraphDeployment{
				Name:      "test-dgd",
				Namespace: "default",
				Annotations: map[string]string{
					"some-other-annotation": "some-value",
				},
			},
			wantAnnotation: testVersion,
		},
		{
			name:            "CREATE overwrites user-supplied origin version",
			operatorVersion: testVersion,
			ctx:             admissionCtx(admissionv1.Create, nvidiacomv1beta1.DynamoGraphDeploymentGVK),
			dgd: &nvidiacomv1beta1.DynamoGraphDeployment{
				Name:      "test-dgd",
				Namespace: "default",
				Annotations: map[string]string{
					consts.KubeAnnotationDynamoOperatorOriginVersion: "0.7.0",
				},
			},
			wantAnnotation: testVersion,
		},
		{
			name:            "UPDATE does not stamp annotation",
			operatorVersion: testVersion,
			ctx:             admissionCtx(admissionv1.Update, nvidiacomv1beta1.DynamoGraphDeploymentGVK),
			dgd: &nvidiacomv1beta1.DynamoGraphDeployment{
				Name:      "test-dgd",
				Namespace: "default",
			},
			wantAnnotation: "",
		},
		{
			name:            "UPDATE preserves existing annotation",
			operatorVersion: testVersion,
			ctx:             admissionCtx(admissionv1.Update, nvidiacomv1beta1.DynamoGraphDeploymentGVK),
			dgd: &nvidiacomv1beta1.DynamoGraphDeployment{
				Name:      "test-dgd",
				Namespace: "default",
				Annotations: map[string]string{
					consts.KubeAnnotationDynamoOperatorOriginVersion: "0.7.0",
				},
			},
			wantAnnotation: "0.7.0",
		},
		{
			name:            "DELETE does not stamp annotation",
			operatorVersion: testVersion,
			ctx:             admissionCtx(admissionv1.Delete, nvidiacomv1beta1.DynamoGraphDeploymentGVK),
			dgd: &nvidiacomv1beta1.DynamoGraphDeployment{
				Name:      "test-dgd",
				Namespace: "default",
			},
			wantAnnotation: "",
		},
		{
			name:            "no admission request in context fails closed",
			operatorVersion: testVersion,
			ctx:             context.Background(),
			dgd: &nvidiacomv1beta1.DynamoGraphDeployment{
				Name:      "test-dgd",
				Namespace: "default",
			},
			wantAnnotation: "",
			wantErr:        true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			defaulter := NewDGDDefaulter(tt.operatorVersion)

			err := defaulter.Default(tt.ctx, tt.dgd)
			if (err != nil) != tt.wantErr {
				t.Errorf("Default() error = %v, wantErr %v", err, tt.wantErr)
				return
			}

			got := ""
			if tt.dgd.Annotations != nil {
				got = tt.dgd.Annotations[consts.KubeAnnotationDynamoOperatorOriginVersion]
			}

			if got != tt.wantAnnotation {
				t.Errorf("annotation %q = %q, want %q",
					consts.KubeAnnotationDynamoOperatorOriginVersion, got, tt.wantAnnotation)
			}
		})
	}
}

func TestDGDDefaulter_DefaultsNilReplicas(t *testing.T) {
	tests := []struct {
		name         string
		op           admissionv1.Operation
		components   []nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec
		wantReplicas map[string]int32
	}{
		{
			name: "CREATE defaults nil replicas to 1",
			op:   admissionv1.Create,
			components: []nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{
				{ComponentName: "Frontend", Replicas: nil},
				{ComponentName: "worker", Replicas: new(int32(3))},
				{ComponentName: "NewComponent", Replicas: nil},
			},
			wantReplicas: map[string]int32{
				"Frontend":     1,
				"worker":       3,
				"NewComponent": 1,
			},
		},
		{
			name: "UPDATE defaults nil replicas to 1",
			op:   admissionv1.Update,
			components: []nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{
				{ComponentName: "NewComponent", Replicas: nil},
			},
			wantReplicas: map[string]int32{
				"NewComponent": 1,
			},
		},
		{
			name: "does not overwrite explicit replicas",
			op:   admissionv1.Create,
			components: []nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{
				{ComponentName: "Worker", Replicas: new(int32(5))},
			},
			wantReplicas: map[string]int32{
				"Worker": 5,
			},
		},
		{
			name: "preserves explicit zero replicas",
			op:   admissionv1.Create,
			components: []nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{
				{ComponentName: "Idle", Replicas: new(int32(0))},
			},
			wantReplicas: map[string]int32{
				"Idle": 0,
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			defaulter := NewDGDDefaulter("0.9.0")
			dgd := &nvidiacomv1beta1.DynamoGraphDeployment{
				Name: "test", Namespace: "default",
				Spec: nvidiacomv1beta1.DynamoGraphDeploymentSpec{
					Components: tt.components,
				},
			}

			if err := defaulter.Default(admissionCtx(tt.op, nvidiacomv1beta1.DynamoGraphDeploymentGVK), dgd); err != nil {
				t.Fatalf("Default() unexpected error: %v", err)
			}

			for name, want := range tt.wantReplicas {
				component := dgd.GetComponentByName(name)
				if component == nil {
					t.Fatalf("component %q not found", name)
				}
				if component.Replicas == nil {
					t.Errorf("component %q: replicas is nil, want %d", name, want)
					continue
				}
				if *component.Replicas != want {
					t.Errorf("component %q: replicas = %d, want %d", name, *component.Replicas, want)
				}
			}
		})
	}
}

func TestDGDDefaulter_KeepsScalingAdapterReplicasOnUpdate(t *testing.T) {
	adapter := &nvidiacomv1beta1.ScalingAdapter{}
	stored := []nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{
		{ComponentName: "worker", Replicas: new(int32(9)), ScalingAdapter: adapter},
		{ComponentName: "plain", Replicas: new(int32(9))},
	}
	tests := []struct {
		name         string
		op           admissionv1.Operation
		components   []nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec
		wantReplicas map[string]int32
	}{
		{
			name: "UPDATE keeps the stored count for an adapter-owned component that omits replicas",
			op:   admissionv1.Update,
			components: []nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{
				{ComponentName: "worker", ScalingAdapter: adapter},
			},
			wantReplicas: map[string]int32{"worker": 9},
		},
		{
			name: "UPDATE keeps an explicit adapter-owned count",
			op:   admissionv1.Update,
			components: []nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{
				{ComponentName: "worker", Replicas: new(int32(10)), ScalingAdapter: adapter},
			},
			wantReplicas: map[string]int32{"worker": 10},
		},
		{
			name: "CREATE defaults an adapter-owned component that omits replicas to 1",
			op:   admissionv1.Create,
			components: []nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{
				{ComponentName: "worker", ScalingAdapter: adapter},
			},
			wantReplicas: map[string]int32{"worker": 1},
		},
		{
			name: "UPDATE defaults a component without a scaling adapter to 1",
			op:   admissionv1.Update,
			components: []nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{
				{ComponentName: "plain"},
			},
			wantReplicas: map[string]int32{"plain": 1},
		},
		{
			name: "UPDATE defaults an adapter-owned component the stored object lacks to 1",
			op:   admissionv1.Update,
			components: []nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{
				{ComponentName: "added", ScalingAdapter: adapter},
			},
			wantReplicas: map[string]int32{"added": 1},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Log("Build the admission request with the stored object")
			old := &nvidiacomv1beta1.DynamoGraphDeployment{
				Name: "test", Namespace: "default",
				Spec: nvidiacomv1beta1.DynamoGraphDeploymentSpec{Components: stored},
			}
			oldRaw, err := json.Marshal(old)
			if err != nil {
				t.Fatalf("marshal stored object: %v", err)
			}
			request := admission.Request{
				Operation: tt.op,
				Kind: metav1.GroupVersionKind{
					Group:   nvidiacomv1beta1.DynamoGraphDeploymentGVK.Group,
					Version: nvidiacomv1beta1.DynamoGraphDeploymentGVK.Version,
					Kind:    nvidiacomv1beta1.DynamoGraphDeploymentGVK.Kind,
				},
			}
			if tt.op == admissionv1.Update {
				request.OldObject = runtime.RawExtension{Raw: oldRaw}
			}
			ctx := features.WithGate(admission.NewContextWithRequest(context.Background(), request), features.Defaults())
			dgd := &nvidiacomv1beta1.DynamoGraphDeployment{
				Name: "test", Namespace: "default",
				Spec: nvidiacomv1beta1.DynamoGraphDeploymentSpec{Components: tt.components},
			}

			t.Log("Default the object and check each component's count")
			defaulter := NewDGDDefaulter("0.9.0")
			if err := defaulter.Default(ctx, dgd); err != nil {
				t.Fatalf("Default() unexpected error: %v", err)
			}
			for name, want := range tt.wantReplicas {
				component := dgd.GetComponentByName(name)
				if component == nil {
					t.Fatalf("component %q not found", name)
				}
				if !ptr.Equal(component.Replicas, &want) {
					t.Errorf("component %q: replicas = %d, want %d", name, ptr.Deref(component.Replicas, -1), want)
				}
			}

			t.Log("A second pass changes nothing")
			once := dgd.DeepCopy()
			if err := defaulter.Default(ctx, dgd); err != nil {
				t.Fatalf("second Default() unexpected error: %v", err)
			}
			if !reflect.DeepEqual(once, dgd) {
				t.Errorf("second pass changed the object: %+v != %+v", once.Spec.Components, dgd.Spec.Components)
			}
		})
	}
}

func TestDGDDefaulter_DefaultsMultinodeRoleReplicas(t *testing.T) {
	dgd := &nvidiacomv1beta1.DynamoGraphDeployment{
		Name: "test", Namespace: "default",
		Spec: nvidiacomv1beta1.DynamoGraphDeploymentSpec{
			Components: []nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{
				{
					ComponentName: "worker",
					Multinode:     &nvidiacomv1beta1.MultinodeSpec{NodeCount: 4},
					Roles: []nvidiacomv1beta1.ComponentRoleSpec{
						{Name: nvidiacomv1beta1.ComponentRoleLeader},
						{Name: nvidiacomv1beta1.ComponentRoleWorker},
					},
				},
			},
		},
	}

	defaulter := NewDGDDefaulter("0.9.0")
	if err := defaulter.Default(admissionCtx(admissionv1.Update, nvidiacomv1beta1.DynamoGraphDeploymentGVK), dgd); err != nil {
		t.Fatalf("Default() unexpected error: %v", err)
	}

	roles := dgd.Spec.Components[0].Roles
	if got := ptr.Deref(roles[0].Replicas, 0); got != 1 {
		t.Fatalf("leader replicas = %d, want 1", got)
	}
	if got := ptr.Deref(roles[1].Replicas, 0); got != 3 {
		t.Fatalf("worker replicas = %d, want 3", got)
	}
}

func TestDGDDefaulter_DefaultsProviderOverrideTargets(t *testing.T) {
	t.Log("Build a DGD with omitted targets at every supported provider context")
	dgd := &nvidiacomv1beta1.DynamoGraphDeployment{
		Name: "test", Namespace: "default",
		Spec: nvidiacomv1beta1.DynamoGraphDeploymentSpec{
			ProviderOverride: providerOverrideForDefaulting(`{"spec":{"template":{"topologyConstraint":{"topologyName":"cluster","pack":{"required":"rack"}}}}}`),
			Components: []nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{
				{
					ComponentName:    "frontend",
					ProviderOverride: providerOverrideForDefaulting(`{"topologyConstraint":{"topologyName":"cluster","pack":{"required":"host"}}}`),
				},
				{
					ComponentName:    "worker",
					ProviderOverride: providerOverrideForDefaulting(`{"topologyConstraint":{"topologyName":"cluster","pack":{"required":"rack"}}}`),
					Multinode:        &nvidiacomv1beta1.MultinodeSpec{NodeCount: 2},
					Roles: []nvidiacomv1beta1.ComponentRoleSpec{
						{
							Name:             nvidiacomv1beta1.ComponentRoleLeader,
							ProviderOverride: providerOverrideForDefaulting(`{"topologyConstraint":{"topologyName":"cluster","pack":{"required":"host"}}}`),
						},
						{
							Name:             nvidiacomv1beta1.ComponentRoleWorker,
							ProviderOverride: providerOverrideForDefaulting(`{"topologyConstraint":{"topologyName":"cluster","pack":{"required":"host"}}}`),
						},
					},
				},
			},
		},
	}
	ctx := admissionCtx(admissionv1.Create, nvidiacomv1beta1.DynamoGraphDeploymentGVK)
	ctx = features.WithGate(ctx, features.Gates{Grove: true})

	t.Log("Default the provider targets from workload pathway, scope, and component shape")
	if err := NewDGDDefaulter("0.9.0").Default(ctx, dgd); err != nil {
		t.Fatalf("Default() unexpected error: %v", err)
	}

	t.Log("Verify each context received its stable provider target")
	if got := dgd.Spec.ProviderOverride.Target; got != provideroverride.TargetPodCliqueSet {
		t.Errorf("root target = %q, want %q", got, provideroverride.TargetPodCliqueSet)
	}
	if got := dgd.Spec.Components[0].ProviderOverride.Target; got != provideroverride.TargetPodCliqueTemplateSpec {
		t.Errorf("single-node component target = %q, want %q", got, provideroverride.TargetPodCliqueTemplateSpec)
	}
	multinode := dgd.Spec.Components[1]
	if got := multinode.ProviderOverride.Target; got != provideroverride.TargetPodCliqueScalingGroupConfig {
		t.Errorf("multinode component target = %q, want %q", got, provideroverride.TargetPodCliqueScalingGroupConfig)
	}
	if got := multinode.Roles[0].ProviderOverride.Target; got != provideroverride.TargetPodCliqueTemplateSpec {
		t.Errorf("leader target = %q, want %q", got, provideroverride.TargetPodCliqueTemplateSpec)
	}
	if got := multinode.Roles[1].ProviderOverride.Target; got != provideroverride.TargetPodCliqueTemplateSpec {
		t.Errorf("worker target = %q, want %q", got, provideroverride.TargetPodCliqueTemplateSpec)
	}
}

func providerOverrideForDefaulting(value string) *nvidiacomv1beta1.ProviderOverride {
	return &nvidiacomv1beta1.ProviderOverride{
		APIVersion: provideroverride.GroveAPIVersion,
		Value:      apiextensionsv1.JSON{Raw: []byte(value)},
	}
}

func TestDGDDefaulter_DefaultsGroveMinAvailable(t *testing.T) {
	tests := []struct {
		name             string
		version          string
		wantNative       map[string]int32
		wantOverrideRaw  map[string]string
		op               admissionv1.Operation
		groveEnabled     bool
		annotations      map[string]string
		components       []nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec
		wantMinAvailable map[string]*int32
		wantProvider     string
		wantUnselected   bool
	}{
		{
			name:         "CREATE defaults nil replicas to minAvailable 1 on Grove pathway",
			op:           admissionv1.Create,
			groveEnabled: true,
			components: []nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{
				{ComponentName: "Worker", Replicas: nil},
			},
			wantMinAvailable: map[string]*int32{
				"Worker": new(int32(1)),
			},
		},
		{
			name:         "CREATE ignores a user-supplied provider and follows routing intent",
			op:           admissionv1.Create,
			groveEnabled: true,
			annotations: map[string]string{
				consts.KubeAnnotationWorkloadProvider: consts.WorkloadProviderGrove,
				consts.KubeAnnotationEnableGrove:      consts.KubeLabelValueFalse,
			},
			components: []nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{
				{ComponentName: "Worker", Replicas: new(int32(3))},
			},
			wantMinAvailable: map[string]*int32{
				"Worker": nil,
			},
			wantProvider: consts.WorkloadProviderComponent,
		},
		{
			name:         "legacy UPDATE remains unselected for controller adoption",
			op:           admissionv1.Update,
			groveEnabled: true,
			components: []nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{
				{ComponentName: "Worker", Replicas: new(int32(3))},
			},
			wantMinAvailable: map[string]*int32{
				"Worker": nil,
			},
			wantUnselected: true,
		},
		{
			name:         "defaults zero replicas to minAvailable 1 on Grove pathway",
			op:           admissionv1.Create,
			groveEnabled: true,
			components: []nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{
				{ComponentName: "Idle", Replicas: new(int32(0))},
			},
			wantMinAvailable: map[string]*int32{
				"Idle": new(int32(1)),
			},
		},
		{
			name:         "CREATE selects DisaggregatedSet after Grove opt-out",
			op:           admissionv1.Create,
			groveEnabled: true,
			annotations: map[string]string{
				consts.KubeAnnotationEnableGrove:            consts.KubeLabelValueFalse,
				consts.KubeAnnotationEnableDisaggregatedSet: consts.KubeLabelValueTrue,
			},
			components: []nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{
				{ComponentName: "Worker", Replicas: new(int32(3))},
			},
			wantMinAvailable: map[string]*int32{
				"Worker": nil,
			},
			wantProvider: consts.WorkloadProviderDisaggregatedSet,
		},
		{
			name:         "preserves explicit minAvailable",
			op:           admissionv1.Create,
			groveEnabled: true,
			components: []nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{
				{ComponentName: "Worker", Replicas: new(int32(3)), MinAvailable: new(int32(2))},
			},
			wantMinAvailable: map[string]*int32{
				"Worker": new(int32(2)),
			},
		},
		{
			name:         "CREATE preserves explicit zero minAvailable for validation",
			op:           admissionv1.Create,
			groveEnabled: true,
			components: []nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{
				{ComponentName: "Worker", Replicas: new(int32(1)), MinAvailable: new(int32(0))},
			},
			wantMinAvailable: map[string]*int32{
				"Worker": new(int32(0)),
			},
		},
		{
			name:         "UPDATE preserves minAvailable when replicas become positive",
			op:           admissionv1.Update,
			groveEnabled: true,
			components: []nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{
				{ComponentName: "Worker", Replicas: new(int32(3)), MinAvailable: new(int32(2))},
			},
			wantMinAvailable: map[string]*int32{
				"Worker": new(int32(2)),
			},
		},
		{
			name:         "UPDATE preserves minAvailable when replicas become zero",
			op:           admissionv1.Update,
			groveEnabled: true,
			components: []nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{
				{ComponentName: "Worker", Replicas: new(int32(0)), MinAvailable: new(int32(1))},
			},
			wantMinAvailable: map[string]*int32{
				"Worker": new(int32(1)),
			},
		},
		{
			name:         "UPDATE preserves explicit minAvailable away from zero boundary",
			op:           admissionv1.Update,
			groveEnabled: true,
			components: []nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{
				{ComponentName: "Worker", Replicas: new(int32(4)), MinAvailable: new(int32(2))},
			},
			wantMinAvailable: map[string]*int32{
				"Worker": new(int32(2)),
			},
		},
		{
			name:         "UPDATE preserves explicit zero minAvailable for validation",
			op:           admissionv1.Update,
			groveEnabled: true,
			components: []nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{
				{ComponentName: "Worker", Replicas: new(int32(1)), MinAvailable: new(int32(0))},
			},
			wantMinAvailable: map[string]*int32{
				"Worker": new(int32(0)),
			},
		},
		{
			name:         "does not default minAvailable when operator disables Grove",
			op:           admissionv1.Create,
			groveEnabled: false,
			components: []nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{
				{ComponentName: "Worker", Replicas: new(int32(3))},
			},
			wantMinAvailable: map[string]*int32{
				"Worker": nil,
			},
		},
		{
			name:         "does not default minAvailable when DGD opts out of Grove",
			op:           admissionv1.Create,
			groveEnabled: true,
			annotations: map[string]string{
				consts.KubeAnnotationEnableGrove: "false",
			},
			components: []nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{
				{ComponentName: "Worker", Replicas: new(int32(3))},
			},
			wantMinAvailable: map[string]*int32{
				"Worker": nil,
			},
		},
		{
			name:         "selected Grove provider remains authoritative when the feature gate is disabled",
			op:           admissionv1.Update,
			groveEnabled: false,
			annotations: map[string]string{
				consts.KubeAnnotationWorkloadProvider: consts.WorkloadProviderGrove,
				consts.KubeAnnotationEnableGrove:      consts.KubeLabelValueFalse,
			},
			components: []nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{
				{ComponentName: "Worker", Replicas: new(int32(3))},
			},
			wantMinAvailable: map[string]*int32{
				"Worker": new(int32(1)),
			},
		},
		{
			name:         "selected component provider remains authoritative when Grove is enabled",
			op:           admissionv1.Update,
			groveEnabled: true,
			annotations: map[string]string{
				consts.KubeAnnotationWorkloadProvider: consts.WorkloadProviderComponent,
			},
			components: []nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{
				{ComponentName: "Worker", Replicas: new(int32(3))},
			},
			wantMinAvailable: map[string]*int32{
				"Worker": nil,
			},
		},
		{
			name:    "new Grove graph resolves minimum one without materializing P and D overrides",
			version: "1.6.0", op: admissionv1.Create, groveEnabled: true,
			components:       []nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{{ComponentName: "P"}, {ComponentName: "D", Multinode: &nvidiacomv1beta1.MultinodeSpec{NodeCount: 2}}},
			wantMinAvailable: map[string]*int32{"P": nil, "D": nil},
		},
		{
			name:    "legacy value on P preserves legacy defaulting for D in a new graph",
			version: "1.6.0", op: admissionv1.Create, groveEnabled: true,
			components:       []nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{{ComponentName: "P", MinAvailable: new(int32(2)), Replicas: new(int32(4))}, {ComponentName: "D"}},
			wantMinAvailable: map[string]*int32{"P": new(int32(2)), "D": new(int32(1))},
		},
		{
			name:    "operator upgrade preserves old defaulted fields",
			version: "1.6.0", op: admissionv1.Update, groveEnabled: true,
			annotations:      map[string]string{consts.KubeAnnotationWorkloadProvider: consts.WorkloadProviderGrove, consts.KubeAnnotationDynamoOperatorOriginVersion: "1.1.0"},
			components:       []nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{{ComponentName: "P", MinAvailable: new(int32(1))}, {ComponentName: "D", MinAvailable: new(int32(1))}},
			wantMinAvailable: map[string]*int32{"P": new(int32(1)), "D": new(int32(1))},
		},
		{
			name:    "native minimum selects the native API form without recreating legacy defaults",
			version: "1.6.0", op: admissionv1.Update, groveEnabled: true,
			annotations:      map[string]string{consts.KubeAnnotationWorkloadProvider: consts.WorkloadProviderGrove, consts.KubeAnnotationDynamoOperatorOriginVersion: "1.1.0"},
			components:       []nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{{ComponentName: "P", Replicas: new(int32(4)), ProviderOverride: providerOverrideForDefaulting(`{"spec":{"minAvailable":2}}`)}, {ComponentName: "D"}},
			wantMinAvailable: map[string]*int32{"P": nil, "D": nil}, wantNative: map[string]int32{"P": 2},
		},
		{
			name:    "new topology-only override retains opaque topology without gaining minimum",
			version: "1.6.0", op: admissionv1.Create, groveEnabled: true,
			components:       []nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{{ComponentName: "Worker", ProviderOverride: providerOverrideForDefaulting(`{"topologyConstraint":{"topologyName":"cluster","newField":{"keep":true}}}`)}},
			wantMinAvailable: map[string]*int32{"Worker": nil}, wantOverrideRaw: map[string]string{"Worker": `{"topologyConstraint":{"topologyName":"cluster","newField":{"keep":true}}}`},
		},
		{
			name:    "new LPX target and shared draft resolve minimum one without overrides",
			version: "1.6.0", op: admissionv1.Create, groveEnabled: true,
			components:       []nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{{ComponentName: "draft", ComponentType: nvidiacomv1beta1.ComponentTypeLPX}, {ComponentName: "target", ComponentType: nvidiacomv1beta1.ComponentTypeLPX, Roles: []nvidiacomv1beta1.ComponentRoleSpec{{Name: nvidiacomv1beta1.ComponentRoleLPXConductor}}}},
			wantMinAvailable: map[string]*int32{"draft": nil, "target": nil},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Log("Build a DGD and defaulter for the provider-defaulting scenario")
			version := tt.version
			if version == "" {
				version = "0.9.0"
			}
			defaulter := NewDGDDefaulter(version)
			dgd := &nvidiacomv1beta1.DynamoGraphDeployment{
				Name:        "test",
				Namespace:   "default",
				Annotations: tt.annotations,
				Spec: nvidiacomv1beta1.DynamoGraphDeploymentSpec{
					Components: tt.components,
				},
			}
			ctx := admissionCtx(tt.op, nvidiacomv1beta1.DynamoGraphDeploymentGVK)
			ctx = features.WithGate(ctx, features.Gates{Grove: tt.groveEnabled})

			t.Log("Apply level-based component defaults")
			if err := defaulter.Default(ctx, dgd); err != nil {
				t.Fatalf("Default() unexpected error: %v", err)
			}

			t.Log("Verify provider selection and component minimum availability")
			if tt.wantProvider != "" {
				if got := dgd.Annotations[consts.KubeAnnotationWorkloadProvider]; got != tt.wantProvider {
					t.Errorf("workload provider = %q, want %q", got, tt.wantProvider)
				}
			}
			t.Log("Check native availability and defaulting idempotence")
			for i := range dgd.Spec.Components {
				component := &dgd.Spec.Components[i]
				want, native := tt.wantNative[component.ComponentName]
				if !native {
					if raw, expected := tt.wantOverrideRaw[component.ComponentName]; expected {
						if component.ProviderOverride == nil || string(component.ProviderOverride.Value.Raw) != raw {
							t.Fatalf("topology-only override changed for %s", component.ComponentName)
						}
					} else if component.ProviderOverride != nil {
						t.Fatalf("unexpected native override for %s", component.ComponentName)
					}
					if component.MinAvailable == nil && provideroverride.EffectiveGroveMinAvailable(component) != 1 {
						t.Fatalf("omitted native minimum must resolve to one for %s", component.ComponentName)
					}
					continue
				}
				got, exists := provideroverride.GroveMinAvailable(component.ProviderOverride.Value.Raw)
				if !exists || got != want {
					t.Fatalf("native minimum for %s = %d/%t, want %d", component.ComponentName, got, exists, want)
				}
			}
			before := dgd.DeepCopy()
			if err := defaulter.Default(ctx, dgd); err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(before, dgd) {
				t.Fatal("defaulting is not idempotent")
			}

			if tt.wantUnselected {
				if _, exists := dgd.Annotations[consts.KubeAnnotationWorkloadProvider]; exists {
					t.Errorf("provider annotation was materialized before controller adoption")
				}
			}
			for name, want := range tt.wantMinAvailable {
				component := dgd.GetComponentByName(name)
				if component == nil {
					t.Fatalf("component %q not found", name)
				}
				if want == nil {
					if component.MinAvailable != nil {
						t.Errorf("component %q: minAvailable = %d, want nil", name, *component.MinAvailable)
					}
					continue
				}
				if component.MinAvailable == nil {
					t.Errorf("component %q: minAvailable is nil, want %d", name, *want)
					continue
				}
				if *component.MinAvailable != *want {
					t.Errorf("component %q: minAvailable = %d, want %d", name, *component.MinAvailable, *want)
				}
			}
		})
	}
}
