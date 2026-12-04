/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package validation

import (
	"context"
	"fmt"
	"slices"
	"strings"
	"testing"

	configv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/config/v1alpha1"
	nvidiacomv1beta1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/features"
	internalwebhook "github.com/ai-dynamo/dynamo/deploy/operator/internal/webhook"
	grovev1alpha1 "github.com/ai-dynamo/grove/operator/api/core/v1alpha1"
	corev1 "k8s.io/api/core/v1"
	apiequality "k8s.io/apimachinery/pkg/api/equality"
	k8serrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/resource"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/util/validation/field"
	"k8s.io/client-go/rest"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"
	ctrlwebhook "sigs.k8s.io/controller-runtime/pkg/webhook"
)

const sglangBackendFramework = "sglang"

func TestDynamoGraphDeploymentConversionFailureIsFatal(t *testing.T) {
	dgd := newBetaDGDForValidation()
	dgd.Spec.Components = append(dgd.Spec.Components, dgd.Spec.Components[0])

	validator := newDynamoGraphDeploymentTestValidator(t)
	ctx := features.WithGate(context.Background(), features.Gates{Grove: true})
	_, err := validator.Validate(ctx, dgd, runtimeVersionSourceV1Beta1)
	if err == nil || !strings.Contains(err.Error(), "failed to reconstruct compatibility view") {
		t.Fatalf("Validate() error = %v, want fatal conversion error", err)
	}
	if k8serrors.IsInvalid(err) {
		t.Fatalf("Validate() error = %v, want fatal conversion error rather than field validation error", err)
	}
}

// The public handler rejects changed LPX specs before reaching its independent update validator.
func TestDynamoGraphDeploymentValidateUpdateLPXGate(t *testing.T) {
	t.Log("Change an existing LPX component while LPX is disabled")
	oldDGD := newBetaDGDForValidation()
	oldDGD.Spec.Components[0].ComponentType = nvidiacomv1beta1.ComponentTypeLPX
	newDGD := oldDGD.DeepCopy()
	newDGD.Spec.Components[0].Replicas = new(int32(2))

	t.Log("Invoke the stateful validator independently of the handler's new-state traversal")
	ctx := features.WithGate(t.Context(), features.Gates{Grove: true})
	_, err := newDynamoGraphDeploymentTestValidator(t).ValidateUpdate(ctx, oldDGD, newDGD, nil, "", runtimeVersionSourceV1Beta1)
	assertBetaValidationErrors(t, err, []string{"spec.components[0].type: Forbidden: LPX components require lpx.enabled=true"})
}

func assertFieldPaths(t *testing.T, errs field.ErrorList, want []string) {
	t.Helper()
	got := make([]string, len(errs))
	for i := range errs {
		got[i] = errs[i].Field
	}
	if !slices.Equal(got, want) {
		t.Fatalf("field paths = %v, want %v", got, want)
	}
}

func newBetaDGDForValidation() *nvidiacomv1beta1.DynamoGraphDeployment {
	return &nvidiacomv1beta1.DynamoGraphDeployment{
		Name:      "test-graph",
		Namespace: "default",
		Spec: nvidiacomv1beta1.DynamoGraphDeploymentSpec{
			BackendFramework: "vllm",
			Components: []nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{
				{
					ComponentName:          "frontend",
					ComponentType:          nvidiacomv1beta1.ComponentTypeFrontend,
					RuntimeVersionOverride: "1.1.0",
					Replicas:               new(int32(1)),
					PodTemplate: &corev1.PodTemplateSpec{Spec: corev1.PodSpec{
						Containers: []corev1.Container{{Name: consts.MainContainerName, Image: "registry.example/runtime:1.1.0"}},
					}},
				},
				{
					ComponentName:          "worker",
					ComponentType:          nvidiacomv1beta1.ComponentTypeWorker,
					RuntimeVersionOverride: "1.1.0",
					Replicas:               new(int32(2)),
					PodTemplate: &corev1.PodTemplateSpec{Spec: corev1.PodSpec{
						Containers: []corev1.Container{{Name: consts.MainContainerName, Image: "registry.example/runtime:1.1.0"}},
					}},
				},
			},
		},
	}
}

type fakeManager struct {
	ctrl.Manager
	client        client.Client
	config        *rest.Config
	scheme        *runtime.Scheme
	webhookServer ctrlwebhook.Server
}

func (m *fakeManager) GetClient() client.Client             { return m.client }
func (m *fakeManager) GetConfig() *rest.Config              { return m.config }
func (m *fakeManager) GetScheme() *runtime.Scheme           { return m.scheme }
func (m *fakeManager) GetWebhookServer() ctrlwebhook.Server { return m.webhookServer }

func newDynamoGraphDeploymentTestValidator(t *testing.T) *DynamoGraphDeploymentValidator {
	t.Helper()
	return NewDynamoGraphDeploymentValidator(newGroveTopologyTestManager(t))
}

func newGroveTopologyTestManager(t *testing.T) ctrl.Manager {
	t.Helper()
	scheme := runtime.NewScheme()
	if err := grovev1alpha1.AddToScheme(scheme); err != nil {
		t.Fatalf("add Grove scheme: %v", err)
	}
	return &fakeManager{
		client: fake.NewClientBuilder().WithScheme(scheme).Build(),
		config: &rest.Config{},
	}
}

func assertBetaValidationErrors(t *testing.T, err error, wantErrs []string) {
	t.Helper()
	if len(wantErrs) == 0 {
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		return
	}
	if err == nil {
		t.Fatalf("expected errors %v but got nil", wantErrs)
	}
	statusErr, ok := err.(*k8serrors.StatusError)
	if !ok || !k8serrors.IsInvalid(err) {
		t.Fatalf("error = %T %v, want typed Kubernetes invalid error", err, err)
	}
	if statusErr.ErrStatus.Details == nil {
		t.Fatalf("error = %v, want typed field causes", err)
	}

	causes := statusErr.ErrStatus.Details.Causes
	gotErrs := make([]string, len(causes))
	for i, cause := range causes {
		if cause.Field == "" {
			t.Fatalf("error cause = %#v, want an exact field path", cause)
		}
		gotErrs[i] = fmt.Sprintf("%s: %s", cause.Field, cause.Message)
	}
	if !slices.Equal(gotErrs, wantErrs) {
		t.Fatalf("webhook errors = %v, want %v", gotErrs, wantErrs)
	}
}

func elasticEPSharedSpec(command, args []string) *nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec {
	return &nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{
		PodTemplate: &corev1.PodTemplateSpec{Spec: corev1.PodSpec{
			Containers: []corev1.Container{{
				Name:    consts.MainContainerName,
				Command: command,
				Args:    args,
			}},
		}},
	}
}

func elasticEPRoleSharedSpec(leaderCommand, leaderArgs, workerCommand, workerArgs []string) *nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec {
	roleTemplate := func(command, args []string) *corev1.PodTemplateSpec {
		return &corev1.PodTemplateSpec{Spec: corev1.PodSpec{
			Containers: []corev1.Container{{
				Name:    consts.MainContainerName,
				Command: command,
				Args:    args,
			}},
		}}
	}
	return &nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{
		Roles: []nvidiacomv1beta1.ComponentRoleSpec{
			{Name: nvidiacomv1beta1.ComponentRoleLeader, PodTemplate: roleTemplate(leaderCommand, leaderArgs)},
			{Name: nvidiacomv1beta1.ComponentRoleWorker, PodTemplate: roleTemplate(workerCommand, workerArgs)},
		},
	}
}

func TestValidateElasticEPRequiresCommand(t *testing.T) {
	const vllm = "vllm"
	rayArgs := []string{"--model", "test", "--data-parallel-backend", "ray", "--enable-elastic-ep"}
	fldPath := field.NewPath("spec")
	const commandPath = "spec.podTemplate.spec.containers[0].command"

	tests := []struct {
		name    string
		backend string
		spec    *nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec
		want    []string
	}{
		{
			name:    "vllm elastic-EP ray with empty command is rejected",
			backend: vllm,
			spec:    elasticEPSharedSpec(nil, rayArgs),
			want:    []string{commandPath},
		},
		{
			name:    "vllm elastic-EP with -dpb=ray alias and empty command is rejected",
			backend: vllm,
			spec:    elasticEPSharedSpec(nil, []string{"--model", "test", "-dpb=ray", "--enable-elastic-ep"}),
			want:    []string{commandPath},
		},
		{
			name:    "explicit command is accepted",
			backend: vllm,
			spec:    elasticEPSharedSpec([]string{"python3", "-m", "dynamo.vllm"}, rayArgs),
			want:    nil,
		},
		{
			name:    "elastic-EP flags carried in Command are accepted",
			backend: vllm,
			spec:    elasticEPSharedSpec([]string{"python3", "-m", "dynamo.vllm", "--data-parallel-backend", "ray", "--enable-elastic-ep"}, nil),
			want:    nil,
		},
		{
			name:    "non-vllm backend is not validated",
			backend: sglangBackendFramework,
			spec:    elasticEPSharedSpec(nil, rayArgs),
			want:    nil,
		},
		{
			name:    "vllm without elastic-EP is accepted",
			backend: vllm,
			spec:    elasticEPSharedSpec(nil, []string{"--model", "test"}),
			want:    nil,
		},
		{
			name:    "vllm elastic-EP on a non-ray backend is accepted",
			backend: vllm,
			spec:    elasticEPSharedSpec(nil, []string{"--model", "test", "--data-parallel-backend", "mp", "--enable-elastic-ep"}),
			want:    nil,
		},
		{
			name:    "nil pod template is ignored",
			backend: vllm,
			spec:    &nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{},
			want:    nil,
		},
		{
			name:    "role templates own launch and do not require an operator rewrite command",
			backend: vllm,
			spec:    elasticEPRoleSharedSpec(nil, rayArgs, []string{"python3"}, rayArgs),
			want:    nil,
		},
		{
			name:    "role worker without command is accepted",
			backend: vllm,
			spec:    elasticEPRoleSharedSpec([]string{"python3"}, rayArgs, nil, rayArgs),
			want:    nil,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assertFieldPaths(t, validateElasticEPRequiresCommand(tt.backend, tt.spec, fldPath), tt.want)
		})
	}
}

func TestDynamoGraphDeploymentUpdateAllowsUnchangedRoleGMSState(t *testing.T) {
	one := int32(1)
	roleTemplate := func(image string) *corev1.PodTemplateSpec {
		return &corev1.PodTemplateSpec{Spec: corev1.PodSpec{Containers: []corev1.Container{{
			Name:  consts.MainContainerName,
			Image: image,
			Resources: corev1.ResourceRequirements{Limits: corev1.ResourceList{
				corev1.ResourceName(consts.KubeResourceGPUNvidia): resource.MustParse("1"),
			}},
		}}}}
	}
	oldDGD := &nvidiacomv1beta1.DynamoGraphDeployment{
		Name: "roles", Namespace: "default",
		Spec: nvidiacomv1beta1.DynamoGraphDeploymentSpec{
			BackendFramework: "vllm",
			Components: []nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{{
				ComponentName:          "engine",
				ComponentType:          nvidiacomv1beta1.ComponentTypeDecode,
				RuntimeVersionOverride: "1.5.0",
				Replicas:               &one,
				Multinode:              &nvidiacomv1beta1.MultinodeSpec{NodeCount: 2},
				Roles: []nvidiacomv1beta1.ComponentRoleSpec{
					{Name: nvidiacomv1beta1.ComponentRoleLeader, PodTemplate: roleTemplate("leader:1.5.0")},
					{Name: nvidiacomv1beta1.ComponentRoleWorker, PodTemplate: roleTemplate("worker:1.5.0")},
				},
				Experimental: &nvidiacomv1beta1.ExperimentalSpec{
					GPUMemoryService: &nvidiacomv1beta1.GPUMemoryServiceSpec{Mode: nvidiacomv1beta1.GMSModeInterPod},
				},
			}},
		},
	}
	validation := &dynamoGraphDeploymentValidation{
		ctx:                  features.WithGate(context.Background(), features.Gates{Grove: true}),
		runtimeVersionSource: runtimeVersionSourceV1Beta1}

	newDGD := oldDGD.DeepCopy()
	assertFieldPaths(t, validation.validateDynamoGraphDeploymentUpdate(newDGD, oldDGD), nil)
}

// TestDynamoGraphDeploymentRejectsElasticEPWithoutCommand proves the rule is
// wired into the DGD admission path end to end, not just callable in isolation.
func TestDynamoGraphDeploymentRejectsElasticEPWithoutCommand(t *testing.T) {
	dgd := newBetaDGDForValidation()
	// components[1] is the worker; make it request elastic-EP Ray with no command.
	dgd.Spec.Components[1].PodTemplate.Spec.Containers[0].Args = []string{
		"--model", "test", "--data-parallel-backend", "ray", "--enable-elastic-ep",
	}

	validator := newDynamoGraphDeploymentTestValidator(t)
	ctx := features.WithGate(context.Background(), features.Gates{Grove: true})
	_, err := validator.Validate(ctx, dgd, runtimeVersionSourceV1Beta1)
	if err == nil || !k8serrors.IsInvalid(err) {
		t.Fatalf("Validate() error = %v, want invalid field error", err)
	}
	if !strings.Contains(err.Error(), "requires an explicit container command") {
		t.Fatalf("Validate() error = %v, want elastic-EP command requirement", err)
	}
}

func TestFrontendReadinessGatePodAnnotations(t *testing.T) {
	const (
		backendKey = consts.KubeAnnotationDynamoDiscoveryBackend
		modeKey    = consts.KubeAnnotationDynamoKubeDiscoveryMode
	)

	tests := []struct {
		name            string
		dgdAnnotations  map[string]string
		specAnnotations map[string]string
		podAnnotations  map[string]string
		grovePathway    bool
		// want holds the discovery annotations resolved for the gated worker.
		want map[string]string
	}{
		{
			name: "no discovery annotation resolves none",
			want: map[string]string{},
		},
		{
			name:           "DGD annotations are the component defaults",
			dgdAnnotations: map[string]string{backendKey: "etcd", modeKey: "container"},
			want:           map[string]string{backendKey: "etcd", modeKey: "container"},
		},
		{
			name:           "component annotations win over DGD annotations",
			dgdAnnotations: map[string]string{backendKey: "etcd", modeKey: "container"},
			podAnnotations: map[string]string{backendKey: "kubernetes", modeKey: "pod"},
			want:           map[string]string{backendKey: "kubernetes", modeKey: "pod"},
		},
		{
			name:            "graph spec annotations reach the component",
			specAnnotations: map[string]string{modeKey: "container"},
			want:            map[string]string{modeKey: "container"},
		},
		{
			name:           "Grove renders the graph backend over the component backend",
			dgdAnnotations: map[string]string{backendKey: "kubernetes"},
			podAnnotations: map[string]string{backendKey: "etcd", modeKey: "container"},
			grovePathway:   true,
			want:           map[string]string{backendKey: "kubernetes", modeKey: "container"},
		},
		{
			name:           "Grove leaves the backend to the operator default when the graph sets none",
			podAnnotations: map[string]string{backendKey: "etcd"},
			grovePathway:   true,
			want:           map[string]string{},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Log("Build a graph whose worker opts into the frontend readiness gate")
			dgd := newBetaDGDForValidation()
			dgd.Annotations = tt.dgdAnnotations
			dgd.Spec.Annotations = tt.specAnnotations
			worker := &dgd.Spec.Components[1]
			worker.Experimental = &nvidiacomv1beta1.ExperimentalSpec{
				FrontendReadinessGate: &nvidiacomv1beta1.FrontendReadinessGate{},
			}
			worker.PodTemplate.Annotations = tt.podAnnotations
			original := dgd.DeepCopy()

			t.Log("Resolve the annotations that rendering reads discovery settings from")
			got, err := frontendReadinessGatePodAnnotations(dgd, tt.grovePathway)
			if err != nil {
				t.Fatalf("frontendReadinessGatePodAnnotations() error = %v", err)
			}

			t.Log("Verify only the gated worker is resolved, with the expected discovery annotations")
			if len(got) != 1 {
				t.Fatalf("resolved components = %v, want only %q", got, worker.ComponentName)
			}
			discovery := map[string]string{}
			for _, key := range []string{backendKey, modeKey} {
				if value, exists := got[worker.ComponentName][key]; exists {
					discovery[key] = value
				}
			}
			if !apiequality.Semantic.DeepEqual(discovery, tt.want) {
				t.Fatalf("discovery annotations = %v, want %v", discovery, tt.want)
			}

			t.Log("Verify the graph is not mutated")
			if !apiequality.Semantic.DeepEqual(dgd, original) {
				t.Fatal("frontendReadinessGatePodAnnotations() mutated the DynamoGraphDeployment")
			}
		})
	}
}

// The admission chain of the shared test environment runs with the Kubernetes
// operator default, so other defaults are exercised against the validators directly.
func TestFrontendReadinessGateUsesOperatorDefaultDiscoveryBackend(t *testing.T) {
	const etcdDefault = `Forbidden: requires the "kubernetes" discovery backend, but the operator's default discovery backend is "etcd"`

	tests := []struct {
		name           string
		defaultBackend configv1alpha1.DiscoveryBackend
		// annotations are set on the DGD object and on the standalone DCD Pod template.
		annotations map[string]string
		wantDGDErrs []string
		wantDCDErrs []string
	}{
		{
			name:           "Kubernetes operator default admits the gate",
			defaultBackend: configv1alpha1.DiscoveryBackendKubernetes,
		},
		{
			name:           "etcd operator default rejects the gate",
			defaultBackend: configv1alpha1.DiscoveryBackendEtcd,
			wantDGDErrs:    []string{"spec.components[1].experimental.frontendReadinessGate: " + etcdDefault},
			wantDCDErrs:    []string{"spec.experimental.frontendReadinessGate: " + etcdDefault},
		},
		{
			name:           "Kubernetes backend annotation overrides the etcd operator default",
			defaultBackend: configv1alpha1.DiscoveryBackendEtcd,
			annotations:    map[string]string{consts.KubeAnnotationDynamoDiscoveryBackend: "kubernetes"},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Log("Attach the feature gates and the operator's default discovery backend to the request context")
			ctx := internalwebhook.ContextWithDefaultDiscoveryBackend(
				features.WithGate(context.Background(), features.Gates{Grove: true}),
				tt.defaultBackend,
			)

			t.Log("Validate a graph whose worker opts into the frontend readiness gate")
			dgd := newBetaDGDForValidation()
			dgd.Annotations = tt.annotations
			dgd.Spec.Components[1].Experimental = &nvidiacomv1beta1.ExperimentalSpec{
				FrontendReadinessGate: &nvidiacomv1beta1.FrontendReadinessGate{},
			}
			_, err := newDynamoGraphDeploymentTestValidator(t).Validate(ctx, dgd, runtimeVersionSourceV1Beta1)
			assertBetaValidationErrors(t, err, tt.wantDGDErrs)

			t.Log("Validate a standalone component that opts into the frontend readiness gate")
			dcd := &nvidiacomv1beta1.DynamoComponentDeployment{
				Name: "worker", Namespace: "default",
				Spec: nvidiacomv1beta1.DynamoComponentDeploymentSpec{
					BackendFramework: "vllm",
					DynamoComponentDeploymentSharedSpec: nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{
						ComponentName:          "worker",
						ComponentType:          nvidiacomv1beta1.ComponentTypeWorker,
						RuntimeVersionOverride: "1.1.0",
						PodTemplate: &corev1.PodTemplateSpec{
							Annotations: tt.annotations,
							Spec: corev1.PodSpec{
								Containers: []corev1.Container{{Name: consts.MainContainerName, Image: "registry.example/runtime:1.1.0"}},
							},
						},
						Experimental: &nvidiacomv1beta1.ExperimentalSpec{
							FrontendReadinessGate: &nvidiacomv1beta1.FrontendReadinessGate{},
						},
					},
				},
			}
			_, err = NewDynamoComponentDeploymentValidator().Validate(ctx, dcd)
			assertBetaValidationErrors(t, err, tt.wantDCDErrs)
		})
	}
}
