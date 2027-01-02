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

package dynamo

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"hash/fnv"
	"maps"
	"regexp"
	"slices"
	"sort"
	"strconv"
	"strings"
	"sync"

	"github.com/ai-dynamo/dynamo/deploy/operator/internal/provideroverride"

	configv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/config/v1alpha1"
	v1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1alpha1"
	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/checkpoint"
	commonconsts "github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/controller/components/planner"
	grove "github.com/ai-dynamo/dynamo/deploy/operator/internal/controller/grove"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/controller_common"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/discovery"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dra"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/features"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/features/compatibility"
	gms "github.com/ai-dynamo/dynamo/deploy/operator/internal/gms"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/runtimeversion"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/semanticenv"
	grovev1alpha1 "github.com/ai-dynamo/grove/operator/api/core/v1alpha1"
	"github.com/imdario/mergo"
	"google.golang.org/protobuf/types/known/wrapperspb"
	istioNetworking "istio.io/api/networking/v1beta1"
	networkingv1beta1 "istio.io/client-go/pkg/apis/networking/v1beta1"
	corev1 "k8s.io/api/core/v1"
	networkingv1 "k8s.io/api/networking/v1"
	k8serrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/validation/field"
	"k8s.io/utils/ptr"
	ctrlclient "sigs.k8s.io/controller-runtime/pkg/client"
)

// RestartState holds the restart state for DGD components.
type RestartState struct {
	// Timestamp is the restart timestamp to apply as the annotation value.
	// Format: RFC3339
	Timestamp string
	// ComponentsToAnnotate is the set of component names that should have the restart annotation.
	ComponentsToAnnotate map[string]bool
}

// ShouldAnnotateComponent returns true if the given component should have a restart annotation.
func (s *RestartState) ShouldAnnotateComponent(componentName string) bool {
	if s == nil || s.ComponentsToAnnotate == nil {
		return false
	}
	return s.ComponentsToAnnotate[componentName]
}

// DetermineRestartState computes the restart state for DGD components.
func DetermineRestartState(dgd *v1beta1.DynamoGraphDeployment, restartStatus *v1beta1.RestartStatus) *RestartState {
	if restartStatus == nil {
		return nil
	}

	if dgd.Spec.Restart == nil || dgd.Spec.Restart.ID == "" {
		// Check if there's a completed restart we need to preserve
		if restartStatus.ObservedID != "" {
			return &RestartState{
				Timestamp:            restartStatus.ObservedID,
				ComponentsToAnnotate: getAllComponentNames(dgd),
			}
		}
		return nil
	}

	specID := dgd.Spec.Restart.ID

	isNewRestart := restartStatus.ObservedID == "" ||
		dgd.Spec.Restart.ID != restartStatus.ObservedID

	if !isNewRestart && restartStatus.Phase == v1beta1.RestartPhaseSuperseded {
		// Superseded: don't push any new annotations. Existing annotations
		// are preserved via the existingRestartAnnotations fallback path.
		return nil
	}

	if !isNewRestart && restartStatus.Phase == v1beta1.RestartPhaseCompleted {
		return &RestartState{
			Timestamp:            specID,
			ComponentsToAnnotate: getAllComponentNames(dgd),
		}
	}

	if IsParallelRestart(dgd) {
		return &RestartState{
			Timestamp:            specID,
			ComponentsToAnnotate: getAllComponentNames(dgd),
		}
	}

	// Sequential restart (default or specified)
	return &RestartState{
		Timestamp:            specID,
		ComponentsToAnnotate: getComponentsToAnnotateForSequentialRestart(dgd, restartStatus),
	}
}

// getAllComponentNames returns a map of all component names in the DGD.
func getAllComponentNames(dgd *v1beta1.DynamoGraphDeployment) map[string]bool {
	components := make(map[string]bool, len(dgd.Spec.Components))
	for i := range dgd.Spec.Components {
		components[dgd.Spec.Components[i].ComponentName] = true
	}
	return components
}

// IsParallelRestart returns true if the restart strategy is parallel.
func IsParallelRestart(dgd *v1beta1.DynamoGraphDeployment) bool {
	if dgd.Spec.Restart == nil || dgd.Spec.Restart.Strategy == nil {
		return false // Default is sequential
	}
	return dgd.Spec.Restart.Strategy.Type == v1beta1.RestartStrategyTypeParallel
}

// getComponentsToAnnotateForSequentialRestart determines which components should be annotated
// for a sequential restart in progress.
func getComponentsToAnnotateForSequentialRestart(dgd *v1beta1.DynamoGraphDeployment, status *v1beta1.RestartStatus) map[string]bool {
	components := make(map[string]bool)

	order := GetRestartOrder(dgd)
	if len(order) == 0 {
		return components
	}

	// New restart or Pending phase - only first component needs to be annotated.
	if status == nil ||
		status.Phase == v1beta1.RestartPhasePending ||
		len(status.InProgress) == 0 {
		components[order[0]] = true
		return components
	}

	// Find the max index among in-progress components.
	inProgress := make(map[string]bool)
	for _, componentName := range status.InProgress {
		inProgress[componentName] = true
	}

	maxIndex := -1
	for i, componentName := range order {
		if inProgress[componentName] {
			if i > maxIndex {
				maxIndex = i
			}
		}
	}

	// Add all components up to and including maxIndex.
	// Components before the in-progress one have completed and need their annotation preserved.
	if maxIndex >= 0 {
		for i := 0; i <= maxIndex; i++ {
			components[order[i]] = true
		}
	}

	return components
}

// GetRestartOrder returns the order of components for sequential restart.
// If not specified, returns a deterministic alphabetical order.
func GetRestartOrder(dgd *v1beta1.DynamoGraphDeployment) []string {
	if dgd.Spec.Restart != nil && dgd.Spec.Restart.Strategy != nil && len(dgd.Spec.Restart.Strategy.Order) > 0 {
		return dgd.Spec.Restart.Strategy.Order
	}

	order := make([]string, 0, len(dgd.Spec.Components))
	for i := range dgd.Spec.Components {
		order = append(order, dgd.Spec.Components[i].ComponentName)
	}
	sort.Strings(order)
	return order
}

type Resources struct {
	CPU    *string           `yaml:"cpu,omitempty" json:"cpu,omitempty"`
	Memory *string           `yaml:"memory,omitempty" json:"memory,omitempty"`
	GPU    *string           `yaml:"gpu,omitempty" json:"gpu,omitempty"`
	Custom map[string]string `yaml:"custom,omitempty" json:"custom,omitempty"`
}

type DynDeploymentConfig = map[string]*DynDeploymentServiceConfig

// DynDeploymentServiceConfig represents the configuration for a specific service.
type DynDeploymentServiceConfig struct {
	ServiceArgs *ServiceArgs `json:"ServiceArgs,omitempty"`
}

// ServiceArgs represents the arguments that can be passed to any service
type ServiceArgs struct {
	Workers   *int32     `json:"workers,omitempty"`
	Resources *Resources `json:"resources,omitempty"`
}

func ParseDynDeploymentConfig(jsonContent []byte) (DynDeploymentConfig, error) {
	var config DynDeploymentConfig
	err := json.Unmarshal(jsonContent, &config)
	return config, err
}

func (r RollingUpdateContext) InProgress() bool {
	return len(r.OldWorkerReplicaTargetsByComponent) > 0
}

// RollingUpdateContext provides information about an in-progress rolling update.
type RollingUpdateContext struct {
	// NewWorkerHash is the short hash (8 chars) for the new worker spec, used for DCD naming
	NewWorkerHash string

	// Aggregate desired replica targets for old worker generations, keyed by logical component name.
	// Example: worker -> 3 means all old DCDs for component "worker" should sum to 3 replicas.
	OldWorkerReplicaTargetsByComponent map[string]int32

	// Concrete desired replica targets for each old worker DCD, keyed by DCD object name.
	// Example: dgd-worker-a -> 3, dgd-worker-b -> 0.
	OldWorkerReplicaTargetsByDCD map[string]int32

	// Desired replica targets for the new worker generation, keyed by logical component name.
	NewWorkerReplicaTargetsByComponent map[string]int32
}

// GenerateDynamoComponentsDeployments generates a map of DynamoComponentDeployments from a DynamoGraphConfig.
// The map key is the component name.
func GenerateDynamoComponentsDeployments(
	parentDGD *v1beta1.DynamoGraphDeployment,
	restartState *RestartState,
	existingRestartAnnotations map[string]string,
	rollingUpdateCtx RollingUpdateContext,
) (map[string]*v1beta1.DynamoComponentDeployment, error) {
	components, err := NormalizeDynamoGraphDeploymentComponents(
		parentDGD,
		restartState,
		existingRestartAnnotations,
		rollingUpdateCtx,
	)
	if err != nil {
		return nil, err
	}
	return GenerateDynamoComponentsDeploymentsFromNormalized(parentDGD, components, rollingUpdateCtx)
}

// NormalizeDynamoGraphDeploymentComponents applies the component-level
// defaults and rollout mutations shared by all workload lowerings.
func NormalizeDynamoGraphDeploymentComponents(
	parentDGD *v1beta1.DynamoGraphDeployment,
	restartState *RestartState,
	existingRestartAnnotations map[string]string,
	rollingUpdateCtx RollingUpdateContext,
) (map[string]*v1beta1.DynamoComponentDeploymentSharedSpec, error) {
	components := make(map[string]*v1beta1.DynamoComponentDeploymentSharedSpec)
	if _, err := BackendFrameworkForGeneratedDCDs(parentDGD); err != nil {
		return nil, err
	}

	// Generate DCDs for each component.
	for i := range parentDGD.Spec.Components {
		component := &parentDGD.Spec.Components[i]
		componentName := component.ComponentName

		// Reject invalid GMS client references before synchronizing any DCDs.
		gmsSpec := GetGPUMemoryService(component)
		if gmsSpec != nil && !component.IsInterPodGMSEnabled() {
			for _, podTemplate := range ComponentPodTemplates(component) {
				if err := gmsExtraClientContainersError(gmsSpec, podTemplate.Spec.Containers); err != nil {
					return nil, fmt.Errorf("component %q: %w", componentName, err)
				}
			}
		}

		normalized, err := normalizeDGDComponent(
			parentDGD,
			componentName,
			component,
			restartState,
			existingRestartAnnotations,
			rollingUpdateCtx,
		)
		if err != nil {
			return nil, err
		}
		components[componentName] = normalized
	}

	return components, nil
}

// GenerateDynamoComponentsDeploymentsFromNormalized lowers the supplied
// normalized component specs into real DCD API objects. Callers that own a
// different provider can lower only the components that remain on the DCD
// path without first materializing DCDs for their own components.
func GenerateDynamoComponentsDeploymentsFromNormalized(
	parentDGD *v1beta1.DynamoGraphDeployment,
	components map[string]*v1beta1.DynamoComponentDeploymentSharedSpec,
	rollingUpdateCtx RollingUpdateContext,
) (map[string]*v1beta1.DynamoComponentDeployment, error) {
	deployments := make(map[string]*v1beta1.DynamoComponentDeployment, len(components))
	backendFramework, err := BackendFrameworkForGeneratedDCDs(parentDGD)
	if err != nil {
		return nil, err
	}
	for componentName, component := range components {
		if component == nil {
			return nil, fmt.Errorf("normalized component %q is nil", componentName)
		}
		dynamoNamespace := parentDGD.GetDynamoNamespaceForComponent(component)
		dcd, err := generateSingleDCDFromNormalized(
			parentDGD,
			componentName,
			component,
			dynamoNamespace,
			backendFramework,
			rollingUpdateCtx,
		)
		if err != nil {
			return nil, err
		}
		deployments[componentName] = dcd
	}
	return deployments, nil
}

// gmsExtraClientContainersError returns a deterministic error for invalid
// intra-pod GMS client references.
func gmsExtraClientContainersError(
	gmsSpec *v1beta1.GPUMemoryServiceSpec,
	containers []corev1.Container,
) error {
	// Index declared container names for constant-time client lookup.
	containerNames := make(map[string]struct{}, len(containers))
	for i := range containers {
		containerNames[containers[i].Name] = struct{}{}
	}

	// Scan the requested clients for duplicate and unresolved references.
	seenClients := make(map[string]struct{}, len(gmsSpec.ExtraClientContainers))
	missingClients := make([]string, 0)
	duplicateClients := make([]string, 0)
	for _, name := range gmsSpec.ExtraClientContainers {
		if _, duplicate := seenClients[name]; duplicate {
			duplicateClients = append(duplicateClients, name)
			continue
		}
		seenClients[name] = struct{}{}
		if _, exists := containerNames[name]; !exists {
			missingClients = append(missingClients, name)
		}
	}

	// Return one stable error that names every invalid client reference.
	if len(missingClients) == 0 && len(duplicateClients) == 0 {
		return nil
	}
	sort.Strings(missingClients)
	sort.Strings(duplicateClients)
	problems := make([]string, 0, 2)
	if len(duplicateClients) > 0 {
		problems = append(problems, fmt.Sprintf("contains duplicate names %q", duplicateClients))
	}
	if len(missingClients) > 0 {
		problems = append(problems, fmt.Sprintf("references missing pod containers %q", missingClients))
	}
	return fmt.Errorf("gpuMemoryService.extraClientContainers %s", strings.Join(problems, "; "))
}

// BackendFrameworkForGeneratedDCDs returns the explicit graph framework, or
// the framework detected consistently across worker components. parentDGD
// must not be nil.
func BackendFrameworkForGeneratedDCDs(parentDGD *v1beta1.DynamoGraphDeployment) (string, error) {
	if parentDGD.Spec.BackendFramework != "" {
		return parentDGD.Spec.BackendFramework, nil
	}

	var detected BackendFramework
	for i := range parentDGD.Spec.Components {
		component := &parentDGD.Spec.Components[i]
		if !IsWorkerComponent(string(component.ComponentType)) {
			continue
		}

		backendFramework, err := getBackendFrameworkFromComponent(component, parentDGD)
		if err != nil {
			return "", fmt.Errorf("failed to determine backend framework for component %s: %w", component.ComponentName, err)
		}
		if backendFramework == "" || backendFramework == BackendFrameworkNoop {
			continue
		}
		if detected != "" && detected != backendFramework {
			return "", fmt.Errorf("multiple backend frameworks detected for generated DynamoComponentDeployments: %s and %s", detected, backendFramework)
		}
		detected = backendFramework
	}

	return string(detected), nil
}

// BackendFrameworkForComponent returns the framework used to render a specific
// DGD component. It is exported for controllers that need to build resources
// from a component without going through DCD generation.
func BackendFrameworkForComponent(
	component *v1beta1.DynamoComponentDeploymentSharedSpec,
	dynamoDeployment *v1beta1.DynamoGraphDeployment,
) (BackendFramework, error) {
	return getBackendFrameworkFromComponent(component, dynamoDeployment)
}

// ServingPathBackendFramework returns the explicit framework the component's
// serving rendering path resolves against: Grove and DisaggregatedSet
// components on origins before GraphWideBackendInheritance keep the authored
// graph framework, matching their gated renderers; all other components
// inherit graphBackendFramework. dsSelection holds the DisaggregatedSet
// selected component names, nil when that provider is not used.
// dgd and component must not be nil.
func ServingPathBackendFramework(
	dgd *v1beta1.DynamoGraphDeployment,
	component *v1beta1.DynamoComponentDeploymentSharedSpec,
	graphBackendFramework string,
	grovePathway bool,
	dsSelection map[string]string,
) string {
	if compatibility.GraphWideBackendInheritance.Enabled(dgd.Annotations) {
		return graphBackendFramework
	}

	gated := grovePathway && !component.ManagedByExternalController()
	if _, selected := dsSelection[component.ComponentName]; selected {
		gated = true
	}
	if gated {
		return dgd.Spec.BackendFramework
	}

	return graphBackendFramework
}

func GetDynamoNamespace(object metav1.Object, service *v1beta1.DynamoComponentDeploymentSharedSpec) string {
	return v1beta1.ComputeDynamoNamespace(service.GlobalDynamoNamespace, object.GetNamespace(), object.GetName())
}

func normalizeDGDComponent(
	parentDGD *v1beta1.DynamoGraphDeployment,
	componentName string,
	component *v1beta1.DynamoComponentDeploymentSharedSpec,
	restartState *RestartState,
	existingRestartAnnotations map[string]string,
	rollingUpdateCtx RollingUpdateContext,
) (*v1beta1.DynamoComponentDeploymentSharedSpec, error) {
	normalized := component.DeepCopy()

	// Keep the EPP mTLS safety default in the component input before graph-wide
	// metadata is merged so a graph annotation cannot override it.
	if normalized.ComponentType == commonconsts.ComponentTypeEPP {
		podTemplate := ensurePodTemplate(normalized)
		if _, exists := podTemplate.Annotations[commonconsts.KubeAnnotationIstioSidecarInject]; !exists {
			podTemplate.Annotations[commonconsts.KubeAnnotationIstioSidecarInject] = "false"
		}
	}

	// The lowering creates a global template only when no authored source exists.
	if len(ComponentPodTemplates(normalized)) == 0 {
		normalized.PodTemplate = &corev1.PodTemplateSpec{}
	}
	applyDGDTemplateDefaults(normalized, parentDGD, nil, GetComponentDynamoSidecar(normalized) != nil)
	plannerName, retune, err := planner.ResolveRetuneConfiguration(parentDGD)
	if err != nil {
		return nil, err
	}
	if retune != nil && (normalized.ComponentName == plannerName || normalized.ComponentName == retune.FrontendComponentName) {
		// Retune applies only after this lowering has selected and prepared its targets.
		for _, template := range ComponentPodTemplates(normalized) {
			main := GetMainContainerFromPodSpec(&template.Spec)
			if main == nil {
				template.Spec.Containers = append([]corev1.Container{{Name: commonconsts.MainContainerName}}, template.Spec.Containers...)
				main = &template.Spec.Containers[0]
			}
			if err := retune.Apply(normalized, parentDGD.Name, &template.Spec, main); err != nil {
				return nil, err
			}
		}
	}

	for _, podTemplate := range EnsureComponentPodTemplates(normalized) {
		if IsWorkerComponent(string(normalized.ComponentType)) {
			podTemplate.Labels[commonconsts.KubeLabelDynamoWorkerHash] = rollingUpdateCtx.NewWorkerHash
			if parentDGD.HasEPPComponent() {
				podTemplate.Labels[commonconsts.KubeLabelDynamoComponentClass] = commonconsts.ComponentClassWorker
			}
		}
		if restartState.ShouldAnnotateComponent(componentName) {
			podTemplate.Annotations[commonconsts.RestartAnnotation] = restartState.Timestamp
		} else if existingRestartAt := existingRestartAnnotations[componentName]; existingRestartAt != "" {
			podTemplate.Annotations[commonconsts.RestartAnnotation] = existingRestartAt
		}
		if normalized.ComponentType == commonconsts.ComponentTypePlanner {
			podTemplate.Spec.ServiceAccountName = commonconsts.PlannerServiceAccountName
		}
	}

	if err := applyDynDeploymentConfigToComponent(
		normalized,
		componentName,
		normalized.ComponentType == commonconsts.ComponentTypeFrontend,
		parentDGD.Spec.Env,
	); err != nil {
		return nil, err
	}

	if newReplicas, ok := rollingUpdateCtx.NewWorkerReplicaTargetsByComponent[componentName]; rollingUpdateCtx.InProgress() && IsWorkerComponent(string(normalized.ComponentType)) && ok {
		normalized.Replicas = new(newReplicas)
	}

	return normalized, nil
}

func generateSingleDCDFromNormalized(
	parentDGD *v1beta1.DynamoGraphDeployment,
	componentName string,
	component *v1beta1.DynamoComponentDeploymentSharedSpec,
	dynamoNamespace string,
	backendFramework string,
	rollingUpdateCtx RollingUpdateContext,
) (*v1beta1.DynamoComponentDeployment, error) {
	deployment := &v1beta1.DynamoComponentDeployment{}
	deployment.Spec.DynamoComponentDeploymentSharedSpec = *component.DeepCopy()
	deployment.Name = GetDCDResourceName(parentDGD, componentName, rollingUpdateCtx.NewWorkerHash)
	deployment.Spec.BackendFramework = backendFramework
	if compatibility.OrderedEnvironmentVariables.Enabled(parentDGD.Annotations) {
		general, err := rewriteFrontendGeneralEnvironment(component, componentName, parentDGD.Spec.Env)
		if err != nil {
			return nil, err
		}
		for _, env := range general {
			deployment.Spec.Env = append(deployment.Spec.Env, *env.DeepCopy())
		}
	}
	deployment.Namespace = parentDGD.Namespace
	component = &deployment.Spec.DynamoComponentDeploymentSharedSpec

	// Keep graph-level power intent out of the child spec and worker identity.
	if component.Experimental != nil {
		component.Experimental.Power = nil
		if *component.Experimental == (v1beta1.ExperimentalSpec{}) {
			component.Experimental = nil
		}
	}

	// Persist the policy snapshot only at the child API boundary; in-memory
	// normalized components retain authored environment provenance.
	if compatibility.OrderedEnvironmentVariables.Enabled(parentDGD.Annotations) && shouldApplyKvTransferPolicyToWorkerComponent(component, parentDGD) {
		compileWorkerKVTransferPolicyEnvironment(component, parentDGD.Spec.Experimental.KvTransferPolicy, parentDGD.Annotations)
	}

	if err := applyDGDComponentAlphaCompatibilityToDCD(parentDGD, componentName, deployment); err != nil {
		return nil, err
	}
	deployment.Annotations = ApplyDGDComponentTopologyAnnotations(deployment.Annotations, parentDGD, component)

	labels := make(map[string]string)
	maps.Copy(labels, GetPodTemplateLabels(component))
	labels[commonconsts.KubeLabelDynamoComponent] = componentName
	labels[commonconsts.KubeLabelDynamoNamespace] = dynamoNamespace
	labels[commonconsts.KubeLabelDynamoGraphDeploymentName] = parentDGD.Name
	deployment.Labels = labels

	// only label worker DCDs with their hash for cleanup during rolling updates
	if IsWorkerComponent(string(component.ComponentType)) {
		labels[commonconsts.KubeLabelDynamoWorkerHash] = rollingUpdateCtx.NewWorkerHash
		for _, podTemplate := range EnsureComponentPodTemplates(&deployment.Spec.DynamoComponentDeploymentSharedSpec) {
			podTemplate.Labels[commonconsts.KubeLabelDynamoWorkerHash] = rollingUpdateCtx.NewWorkerHash
		}
		if parentDGD.HasEPPComponent() {
			labels[commonconsts.KubeLabelDynamoComponentClass] = commonconsts.ComponentClassWorker
			for _, podTemplate := range EnsureComponentPodTemplates(&deployment.Spec.DynamoComponentDeploymentSharedSpec) {
				podTemplate.Labels[commonconsts.KubeLabelDynamoComponentClass] = commonconsts.ComponentClassWorker
			}
		}
	}

	if component.Replicas != nil {
		deployment.Spec.Replicas = component.Replicas
	}

	return deployment, nil
}

func applyDGDComponentAlphaCompatibilityToDCD(parentDGD *v1beta1.DynamoGraphDeployment, componentName string, dcd *v1beta1.DynamoComponentDeployment) error {
	component := getDGDAlphaComponent(parentDGD, componentName)
	if dcd == nil || component == nil {
		return nil
	}
	alphaDCD := &v1alpha1.DynamoComponentDeployment{
		Name:      dcd.Name,
		Namespace: dcd.Namespace,
		Spec: v1alpha1.DynamoComponentDeploymentSpec{
			BackendFramework:                    dcd.Spec.BackendFramework,
			DynamoComponentDeploymentSharedSpec: *component.DeepCopy(),
		},
	}
	carrier := &v1beta1.DynamoComponentDeployment{}
	if err := alphaDCD.ConvertTo(carrier); err != nil {
		return err
	}
	if len(carrier.Annotations) == 0 {
		return nil
	}
	if dcd.Annotations == nil {
		dcd.Annotations = map[string]string{}
	}
	maps.Copy(dcd.Annotations, carrier.Annotations)
	return nil
}

// GetDGDComponentResourceLabels returns labels that should be applied to resources
// created directly for a DGD component.
func GetDGDComponentResourceLabels(dgd *v1beta1.DynamoGraphDeployment, componentName string, component *v1beta1.DynamoComponentDeploymentSharedSpec) map[string]string {
	labels := map[string]string{}
	if dgd != nil {
		maps.Copy(labels, dgd.Spec.Labels)
		maps.Copy(labels, getDGDComponentAlphaLabels(dgd, componentName))
	}
	maps.Copy(labels, GetPodTemplateLabels(component))
	return labels
}

// GetDGDComponentPodLabels preserves alpha worker identity for workload pods,
// without adding conversion-derived labels to stable Services.
func GetDGDComponentPodLabels(dgd *v1beta1.DynamoGraphDeployment, componentName string, component *v1beta1.DynamoComponentDeploymentSharedSpec) map[string]string {
	labels := GetDGDComponentResourceLabels(dgd, componentName, component)
	if alphaComponent := getDGDAlphaComponent(dgd, componentName); alphaComponent != nil && alphaComponent.SubComponentType != "" {
		labels[commonconsts.KubeLabelDynamoSubComponentType] = alphaComponent.SubComponentType
	}
	maps.Copy(labels, GetPodTemplateLabels(component))
	return labels
}

// GetDGDComponentResourceAnnotations returns annotations that should be applied to resources
// created directly for a DGD component.
func GetDGDComponentResourceAnnotations(dgd *v1beta1.DynamoGraphDeployment, componentName string, component *v1beta1.DynamoComponentDeploymentSharedSpec) map[string]string {
	annotations := map[string]string{}
	if dgd != nil {
		maps.Copy(annotations, dgd.Spec.Annotations)
		maps.Copy(annotations, getDGDComponentAlphaAnnotations(dgd, componentName))
	}
	maps.Copy(annotations, GetPodTemplateAnnotations(component))
	return annotations
}

// GetDGDComponentPreservedIngressSpec returns an alpha component ingress spec that
// was preserved during conversion to v1beta1.
func GetDGDComponentPreservedIngressSpec(dgd *v1beta1.DynamoGraphDeployment, componentName string) (IngressSpec, bool) {
	component := getDGDAlphaComponent(dgd, componentName)
	if component == nil || component.Ingress == nil {
		return IngressSpec{}, false
	}
	raw, err := json.Marshal(component.Ingress)
	if err != nil {
		return IngressSpec{}, false
	}
	var ingressSpec IngressSpec
	if err := json.Unmarshal(raw, &ingressSpec); err != nil {
		return IngressSpec{}, false
	}
	return ingressSpec, true
}

func applyDynDeploymentConfig(dcd *v1beta1.DynamoComponentDeployment) error {
	return applyDynDeploymentConfigToComponent(
		&dcd.Spec.DynamoComponentDeploymentSharedSpec,
		GetDCDComponentName(dcd),
		dcd.IsFrontendComponent(),
		dcd.Spec.Env,
	)
}

func applyDynDeploymentConfigToComponent(
	component *v1beta1.DynamoComponentDeploymentSharedSpec,
	componentName string,
	isFrontend bool,
	generalEnvironment []corev1.EnvVar,
) error {
	var configuredWorkers *int32
	for templateIndex, podTemplate := range ComponentPodTemplates(component) {
		main := GetMainContainer(&v1beta1.DynamoComponentDeploymentSharedSpec{PodTemplate: podTemplate})
		ordered := compatibility.OrderedEnvironmentVariables.Enabled(podTemplate.Annotations)
		if main == nil && !ordered {
			continue
		}

		// Semantic graph defaults are separate even when no main was authored.
		var rawConfig []byte
		if ordered {
			var authored []corev1.EnvVar
			if main != nil {
				authored = main.Env
			}
			value, exists := ResolveEnvironmentValue(generalEnvironment, authored, commonconsts.DynamoDeploymentConfigEnvVar)
			if !exists || !value.Known {
				continue
			}
			rawConfig = []byte(value.Value)
		} else {
			rawConfig = getDynamoDeploymentConfig(main)
		}
		if rawConfig == nil {
			continue
		}
		if isFrontend {
			updatedConfig, err := updateDynDeploymentConfigBytes(rawConfig, componentName, commonconsts.DynamoServicePort)
			if err != nil {
				return err
			}
			if main != nil {
				setDynamoDeploymentConfig(main, updatedConfig, podTemplate.Annotations)
			}
			rawConfig = updatedConfig
		}
		config, err := ParseDynDeploymentConfig(rawConfig)
		if err != nil {
			return fmt.Errorf("parse deployment config from pod template %d: %w", templateIndex, err)
		}
		serviceConfig := getDynDeploymentServiceConfig(config, componentName, isFrontend)
		if serviceConfig == nil || serviceConfig.ServiceArgs == nil {
			continue
		}
		if workers := serviceConfig.ServiceArgs.Workers; component.Replicas == nil && workers != nil {
			if configuredWorkers != nil && *configuredWorkers != *workers {
				return fmt.Errorf("pod templates configure conflicting worker counts %d and %d", *configuredWorkers, *workers)
			}
			configuredWorkers = new(*workers)
		}
		if main == nil && serviceConfig.ServiceArgs.Resources != nil {
			main = ensureMainContainer(podTemplate)
		}
		if main != nil {
			if err := applyDynDeploymentResources(main, serviceConfig.ServiceArgs.Resources); err != nil {
				return fmt.Errorf("apply deployment config resources to pod template %d: %w", templateIndex, err)
			}
		}
	}
	if component.Replicas == nil && configuredWorkers != nil {
		component.Replicas = configuredWorkers
	}
	return nil
}

func getDynDeploymentServiceConfig(config DynDeploymentConfig, componentName string, isFrontend bool) *DynDeploymentServiceConfig {
	if serviceConfig := config[componentName]; serviceConfig != nil {
		return serviceConfig
	}
	if !isFrontend {
		return nil
	}
	for name, serviceConfig := range config {
		if strings.EqualFold(name, commonconsts.ComponentTypeFrontend) {
			return serviceConfig
		}
	}
	return nil
}

func getDynamoDeploymentConfig(container *corev1.Container) []byte {
	for _, env := range container.Env {
		if env.Name == commonconsts.DynamoDeploymentConfigEnvVar {
			return []byte(env.Value)
		}
	}
	return nil
}

func setDynamoDeploymentConfig(container *corev1.Container, config []byte, annotations map[string]string) {
	// Rewrite an authored binding in place; graph bindings stay in their general source.
	if compatibility.OrderedEnvironmentVariables.Enabled(annotations) {
		binding := corev1.EnvVar{Name: commonconsts.DynamoDeploymentConfigEnvVar, Value: strings.ReplaceAll(string(config), "$", "$$")}
		if current := findEnvVar(container.Env, binding.Name); current != nil {
			*current = binding
		}
		return
	}

	// Preserve the legacy first-match update, including no append when absent.
	for i := range container.Env {
		if container.Env[i].Name == commonconsts.DynamoDeploymentConfigEnvVar {
			container.Env[i].Value = string(config)
			return
		}
	}
}

func updateDynDeploymentConfigBytes(rawConfig []byte, serviceName string, newPort int) ([]byte, error) {
	var config map[string]map[string]any
	if err := json.Unmarshal(rawConfig, &config); err != nil {
		return nil, err
	}
	if frontend, ok := config[serviceName]; ok {
		if frontend == nil {
			return nil, fmt.Errorf("deployment config service %q must be an object", serviceName)
		}
		frontend["port"] = newPort
	} else {
		for name, frontend := range config {
			if strings.EqualFold(name, commonconsts.ComponentTypeFrontend) {
				if frontend == nil {
					return nil, fmt.Errorf("deployment config service %q must be an object", name)
				}
				frontend["port"] = newPort
				break
			}
		}
	}
	return json.Marshal(config)
}

func applyDynDeploymentResources(container *corev1.Container, resources *Resources) error {
	if resources == nil {
		return nil
	}
	if container.Resources.Requests == nil {
		container.Resources.Requests = corev1.ResourceList{}
	}
	if container.Resources.Limits == nil {
		container.Resources.Limits = corev1.ResourceList{}
	}
	applyResourceQuantity := func(name corev1.ResourceName, value *string) error {
		if value == nil || *value == "" {
			return nil
		}
		quantity, err := resource.ParseQuantity(*value)
		if err != nil {
			return fmt.Errorf("parse resource %s quantity %q: %w", name, *value, err)
		}
		container.Resources.Requests[name] = quantity
		container.Resources.Limits[name] = quantity
		return nil
	}
	if err := applyResourceQuantity(corev1.ResourceCPU, resources.CPU); err != nil {
		return err
	}
	if err := applyResourceQuantity(corev1.ResourceMemory, resources.Memory); err != nil {
		return err
	}
	if err := applyResourceQuantity(corev1.ResourceName(commonconsts.KubeResourceGPUNvidia), resources.GPU); err != nil {
		return err
	}
	for name, value := range resources.Custom {
		resourceName := corev1.ResourceName(name)
		quantity, err := resource.ParseQuantity(value)
		if err != nil {
			return fmt.Errorf("parse resource %s quantity %q: %w", name, value, err)
		}
		container.Resources.Requests[resourceName] = quantity
		container.Resources.Limits[resourceName] = quantity
	}
	return nil
}

// MergeEnvsForOrigin stages environment values for renderer/backend readers.
// Semantic callers retain the original layers and finalize with semanticenv;
// staging must not select overrides or invent intermediate ordering constraints.
// Legacy origins retain their sorted and de-duplicated rendering.
func MergeEnvsForOrigin(annotations map[string]string, system, user []corev1.EnvVar) []corev1.EnvVar {
	if compatibility.OrderedEnvironmentVariables.Enabled(annotations) {
		return slices.Concat(system, user)
	}
	return mergeEnvsLegacy(system, user)
}

func mergeEnvsLegacy(common, specific []corev1.EnvVar) []corev1.EnvVar {
	envMap := make(map[string]corev1.EnvVar)

	// Add all common environment variables.
	for _, env := range common {
		envMap[env.Name] = env
	}

	// Override or add with service-specific environment variables.
	for _, env := range specific {
		envMap[env.Name] = env
	}

	// Convert the map back to a slice.
	merged := make([]corev1.EnvVar, 0, len(envMap))
	for _, env := range envMap {
		merged = append(merged, env)
	}
	sort.Slice(merged, func(i, j int) bool {
		return merged[i].Name < merged[j].Name
	})
	return merged
}

// GetDCDResourceName returns the Kubernetes resource name for a DynamoComponentDeployment.
// If using for a non DCD resource (i.e. Ingress or VirtualService), use the empty string for the workerSuffix.
// For DCD Resources, Worker components include the workerSuffix; for non-workers, workerSuffix is ignored
func GetDCDResourceName(dgd *v1beta1.DynamoGraphDeployment, componentName string, workerSuffix string) string {
	baseName := fmt.Sprintf("%s-%s", dgd.Name, strings.ToLower(componentName))
	if spec := dgd.GetComponentByName(componentName); spec != nil && IsWorkerComponent(string(spec.ComponentType)) && workerSuffix != "" {
		return baseName + "-" + workerSuffix
	}
	return baseName
}

// NormalizeKubeResourceName preserves the existing Dynamo resource naming
// contract while making names acceptable for Kubernetes resources that reject
// dots, such as Services.
func NormalizeKubeResourceName(name string) string {
	return strings.ToLower(strings.ReplaceAll(name, ".", "-"))
}

type SecretsRetriever interface {
	GetSecrets(namespace, registry string) ([]string, error)
}

func resolveImagePullSecrets(retriever SecretsRetriever, namespace, image string) []corev1.LocalObjectReference {
	names, err := retriever.GetSecrets(namespace, image)
	if err != nil {
		return nil
	}
	refs := make([]corev1.LocalObjectReference, 0, len(names))
	for _, name := range names {
		refs = append(refs, corev1.LocalObjectReference{Name: name})
	}
	return refs
}

// applyCliqueStartupDependencies configures StartsAfter dependencies for cliques in a PodCliqueSet
// based on the backend framework, multinode deployment patterns, and the
// inter-pod GMS layout.
//
// Rules:
//   - For TRTLLM multinode: leader clique starts after worker cliques
//   - For inter-pod GMS: engine PCLQs start after their corresponding GMS PCLQ
//     (per rank). This applies both to the standalone inter-pod layout and to
//     the inter-pod layout with failover; the ordering reflects that engines
//     load weights from the weight-server pod regardless of whether shadows are
//     present.
//   - Sets the PodCliqueSet StartupType to Explicit if any dependencies are configured
func applyCliqueStartupDependencies(
	gangSet *grovev1alpha1.PodCliqueSet,
	roles []ServiceRole,
	backendFramework BackendFramework,
	numberOfNodes int32,
	isInterPodGMS bool,
) {
	enabledMultinode := backendFramework == BackendFrameworkTRTLLM && numberOfNodes > 1
	if !enabledMultinode && !isInterPodGMS {
		return
	}

	var leaderCliqueName string
	var workerCliqueNames []string
	// For GMS: map rank -> GMS clique name
	gmsCliqueByRank := map[int32]string{}

	for _, r := range roles {
		cliqueName := strings.ToLower(r.Name)
		switch r.Role {
		case RoleLeader:
			leaderCliqueName = cliqueName
		case RoleWorker:
			workerCliqueNames = append(workerCliqueNames, cliqueName)
		case RoleGMS:
			gmsCliqueByRank[r.Rank] = cliqueName
		}
	}

	hasDependencies := false
	for _, clique := range gangSet.Spec.Template.Cliques {
		var cliqueRole Role
		var cliqueRank int32
		found := false
		for _, r := range roles {
			if strings.ToLower(r.Name) == clique.Name {
				cliqueRole = r.Role
				cliqueRank = r.Rank
				found = true
				break
			}
		}
		if !found {
			continue
		}

		var startsAfter []string

		// GMS dependencies: engine PCLQs start after their rank's GMS PCLQ
		if isInterPodGMS && cliqueRole != RoleGMS {
			if gmsName, ok := gmsCliqueByRank[cliqueRank]; ok {
				startsAfter = append(startsAfter, gmsName)
			}
		}

		// Existing multinode dependencies
		if enabledMultinode {
			multiDeps := getCliqueStartupDependencies(cliqueRole, backendFramework, leaderCliqueName, workerCliqueNames)
			startsAfter = append(startsAfter, multiDeps...)
		}

		if len(startsAfter) > 0 {
			clique.Spec.StartsAfter = startsAfter
			hasDependencies = true
		}
	}

	if hasDependencies {
		explicitStartupType := grovev1alpha1.CliqueStartupTypeExplicit
		gangSet.Spec.Template.StartupType = &explicitStartupType
	}
}

// getCliqueStartupDependencies determines the StartsAfter dependencies for a clique
// based on its role, backend framework, and available leader/worker clique names.
//
// Rules:
// - For VLLM and SGLang: worker cliques start after leader clique
// - For TRTLLM: leader clique starts after worker cliques
// - For other backends or single-node deployments: no dependencies
func getCliqueStartupDependencies(
	role Role,
	backendFramework BackendFramework,
	leaderCliqueName string,
	workerCliqueNames []string,
) []string {
	switch backendFramework {
	case BackendFrameworkVLLM, BackendFrameworkSGLang:
		// For vllm and sglang: worker cliques start after leader clique
		if role == RoleWorker && leaderCliqueName != "" {
			return []string{leaderCliqueName}
		}
	case BackendFrameworkTRTLLM:
		// For trtllm: leader clique starts after worker cliques
		if role == RoleLeader && len(workerCliqueNames) > 0 {
			return workerCliqueNames
		}
	}

	// No dependencies for other cases
	return nil
}

func GenerateComponentIngress(ctx context.Context, componentName, componentNamespace string, ingressSpec IngressSpec) *networkingv1.Ingress {
	resourceName := NormalizeKubeResourceName(componentName)
	ingress := &networkingv1.Ingress{
		Name:      resourceName,
		Namespace: componentNamespace,
	}
	host := getIngressHost(ingressSpec)
	ingress.Spec = networkingv1.IngressSpec{
		IngressClassName: ingressSpec.IngressControllerClassName,
		Rules: []networkingv1.IngressRule{
			{
				Host: host,
				HTTP: &networkingv1.HTTPIngressRuleValue{
					Paths: []networkingv1.HTTPIngressPath{
						{
							Path:     "/",
							PathType: &[]networkingv1.PathType{networkingv1.PathTypePrefix}[0],
							Backend: networkingv1.IngressBackend{
								Service: &networkingv1.IngressServiceBackend{
									Name: resourceName,
									Port: networkingv1.ServiceBackendPort{
										Number: commonconsts.DynamoServicePort,
									},
								},
							},
						},
					},
				},
			},
		},
	}
	if ingressSpec.TLS != nil {
		ingress.Spec.TLS = []networkingv1.IngressTLS{
			{
				Hosts:      []string{host},
				SecretName: ingressSpec.TLS.SecretName,
			},
		}
	}
	return ingress
}

func getIngressHost(ingressSpec IngressSpec) string {
	host := ingressSpec.Host
	if ingressSpec.HostPrefix != nil {
		host = *ingressSpec.HostPrefix + host
	}
	ingressSuffix := commonconsts.DefaultIngressSuffix
	if ingressSpec.HostSuffix != nil {
		ingressSuffix = *ingressSpec.HostSuffix
	}
	return fmt.Sprintf("%s.%s", host, ingressSuffix)
}

func GenerateComponentVirtualService(ctx context.Context, componentName, componentNamespace string, ingressSpec IngressSpec) *networkingv1beta1.VirtualService {
	resourceName := NormalizeKubeResourceName(componentName)
	vs := &networkingv1beta1.VirtualService{
		Name:      resourceName,
		Namespace: componentNamespace,
	}
	if ingressSpec.IsVirtualServiceEnabled() {
		vs.Spec = istioNetworking.VirtualService{
			Hosts: []string{
				getIngressHost(ingressSpec),
			},
			Gateways: []string{*ingressSpec.VirtualServiceGateway},
			Http: []*istioNetworking.HTTPRoute{
				{
					Match: []*istioNetworking.HTTPMatchRequest{
						{
							Uri: &istioNetworking.StringMatch{
								MatchType: &istioNetworking.StringMatch_Prefix{Prefix: "/"},
							},
						},
					},
					Route: []*istioNetworking.HTTPRouteDestination{
						{
							Destination: &istioNetworking.Destination{
								Host: resourceName,
								Port: &istioNetworking.PortSelector{
									Number: commonconsts.DynamoServicePort,
								},
							},
						},
					},
				},
			},
		}
	}
	return vs
}

// GenerateEPPDestinationRule builds an Istio DestinationRule for an EPP service.
// This tells the mesh sidecar how to connect to the EPP's gRPC endpoint,
// avoiding double-TLS issues when the EPP serves TLS (SecureServing=true).
func GenerateEPPDestinationRule(serviceName, namespace string, meshConfig configv1alpha1.ServiceMeshConfiguration) *networkingv1beta1.DestinationRule {
	// Normalize the service name the same way componentdeployment.RenderService does
	// so the DestinationRule host matches the actual Service DNS name.
	normalizedName := NormalizeKubeResourceName(serviceName)

	dr := &networkingv1beta1.DestinationRule{
		Name:      normalizedName,
		Namespace: namespace,
	}

	if configv1alpha1.ServiceMeshProvider(meshConfig.Provider) != configv1alpha1.ServiceMeshProviderIstio || meshConfig.Istio == nil {
		return dr
	}

	tlsMode := istioNetworking.ClientTLSSettings_SIMPLE
	switch meshConfig.Istio.TLSMode {
	case "DISABLE":
		tlsMode = istioNetworking.ClientTLSSettings_DISABLE
	case "ISTIO_MUTUAL":
		tlsMode = istioNetworking.ClientTLSSettings_ISTIO_MUTUAL
	case "MUTUAL":
		tlsMode = istioNetworking.ClientTLSSettings_MUTUAL
	}

	skipVerify := true
	if meshConfig.Istio.InsecureSkipVerify != nil {
		skipVerify = *meshConfig.Istio.InsecureSkipVerify
	}

	tls := &istioNetworking.ClientTLSSettings{
		Mode:               tlsMode,
		InsecureSkipVerify: wrapperspb.Bool(skipVerify),
	}
	// Istio's validation webhook requires ClientCertificate and PrivateKey for
	// MUTUAL mode (CaCertificates is optional). Plumb through the operator
	// config values so the DR is accepted; for other modes these fields must
	// remain empty per the Istio proto spec.
	if tlsMode == istioNetworking.ClientTLSSettings_MUTUAL {
		tls.ClientCertificate = meshConfig.Istio.ClientCertificate
		tls.PrivateKey = meshConfig.Istio.PrivateKey
		tls.CaCertificates = meshConfig.Istio.CaCertificates
	}

	dr.Spec = istioNetworking.DestinationRule{
		Host: fmt.Sprintf("%s.%s.svc.cluster.local", normalizedName, namespace),
		TrafficPolicy: &istioNetworking.TrafficPolicy{
			Tls: tls,
		},
	}
	return dr
}

func GenerateDefaultIngressSpec(dynamoDeployment *v1beta1.DynamoGraphDeployment, ingressConfig configv1alpha1.IngressConfiguration) IngressSpec {
	res := IngressSpec{
		Enabled:           ingressConfig.VirtualServiceGateway != "" || ingressConfig.ControllerClassName != "",
		Host:              dynamoDeployment.Name,
		UseVirtualService: ingressConfig.VirtualServiceGateway != "",
	}
	if ingressConfig.ControllerClassName != "" {
		res.IngressControllerClassName = &ingressConfig.ControllerClassName
	}
	if ingressConfig.ControllerTLSSecretName != "" {
		res.TLS = &IngressTLSSpec{
			SecretName: ingressConfig.ControllerTLSSecretName,
		}
	}
	if ingressConfig.HostSuffix != "" {
		res.HostSuffix = &ingressConfig.HostSuffix
	}
	if ingressConfig.VirtualServiceGateway != "" {
		res.VirtualServiceGateway = &ingressConfig.VirtualServiceGateway
	}
	return res
}

// Define Role enum for leader/worker/main
// Use this type everywhere instead of string for role

type Role string

const (
	RoleLeader     Role = "leader"
	RoleWorker     Role = "worker"
	RoleMain       Role = "main"
	RoleCheckpoint Role = "checkpoint"
	RoleGMS        Role = "gms"
)

// ServiceRole describes one PodClique (PCLQ) to be materialised for a
// service. A single DynamoComponentDeploymentSharedSpec can expand into
// multiple ServiceRoles depending on the deployment topology:
//
//   - single-node, no GMS: 1 role (RoleMain)
//   - single-node, forceScalingGroup: 1 role (RoleMain with a single pod;
//     the PCSG replica count carries the horizontal scale)
//   - multinode, no GMS:    2 roles (RoleLeader + RoleWorker)
//   - single-node, inter-pod GMS: 1 engine PCLQ (replicated) + 1 RoleGMS
//     weight-server PCLQ
//   - multinode, inter-pod GMS: N engine PCLQs (one per rank, replicated)
//   - 1 RoleGMS weight-server PCLQ
//
// The fields carry the information buildCliqueForRole needs to produce a
// concrete PodCliqueTemplateSpec:
//
//   - Name: PCLQ name suffix used for Grove resource naming and hostname
//     derivation.
//   - Role:     the pod's semantic role (main/leader/worker/gms). Drives
//     backend-specific wiring (e.g. --load-format, --node-rank, discovery
//     labels).
//   - Replicas: the PCLQ replica count. For GMS this is the number of
//     engine pods per rank (primary + NumShadows shadows); for non-GMS
//     roles it is typically 1 (the PCSG-level serviceReplicas controls
//     horizontal scaling).
//   - Rank:     static node rank (0 = leader/main, 1..N-1 = workers).
//     Non-trivial for inter-pod GMS because each rank becomes its own
//     PCLQ and shares a pod index across shadows; for non-GMS multinode
//     pods the rank is derived dynamically from GROVE_PCLQ_POD_INDEX.
type ServiceRole struct {
	Name     string
	Role     Role
	Replicas int32
	Rank     int32 // node rank: 0 = leader/main, 1..N-1 = workers
}

// expandRolesForComponent turns a component's (numberOfNodes,
// gpuMemoryService.mode, failover.mode, replicas) tuple into the concrete
// list of ServiceRole entries the rest of the Grove rendering pipeline
// iterates over. It is the single place that decides how many PodCliques a
// component produces and what each PCLQ looks like (name, role, replicas,
// static rank).
//
// The inter-pod GMS branch is selected by IsInterPodGMSEnabled() (layout)
// rather than IsInterPodFailoverEnabled() (hot-spares): both the standalone
// inter-pod layout (1 engine pod + 1 weight-server pod per rank) and the
// inter-pod layout with failover (primary + N shadows + 1 weight-server pod
// per rank) use the same PCLQ topology, differing only in the per-rank engine
// clique's Replicas (derived from GetTotalEnginePods).
//
// Callers that iterate "engine roles" must still gate on
// IsInterPodGMSEnabled() — this function emits the GMS weight-server PCLQ
// as a regular ServiceRole, not as a separate concept.
func expandRolesForComponent(componentName string, componentReplicas *int32, numberOfNodes int32, component *v1beta1.DynamoComponentDeploymentSharedSpec) []ServiceRole {
	isInterPodGMS := component.IsInterPodGMSEnabled()
	isMultinode := numberOfNodes > 1

	switch {
	case isMultinode && isInterPodGMS:
		return expandMultinodeGMSRoles(componentName, numberOfNodes, component.GetTotalEnginePods())
	case isMultinode:
		return expandMultinodeRoles(componentName, numberOfNodes)
	case isInterPodGMS:
		return expandSingleNodeGMSRoles(componentName, component.GetTotalEnginePods())
	case component.IsGroveScalingGroupForced():
		return expandSingleNodeScalingGroupRoles(componentName)
	default:
		return expandSingleNodeRoles(componentName, componentReplicas)
	}
}

func expandSingleNodeRoles(componentName string, componentReplicas *int32) []ServiceRole {
	replicas := int32(1)
	if componentReplicas != nil {
		replicas = *componentReplicas
	}
	return []ServiceRole{
		{Name: componentName, Role: RoleMain, Replicas: replicas},
	}
}

func expandSingleNodeScalingGroupRoles(componentName string) []ServiceRole {
	return []ServiceRole{
		{Name: componentName, Role: RoleMain, Replicas: 1},
	}
}

func expandMultinodeRoles(componentName string, numberOfNodes int32) []ServiceRole {
	return []ServiceRole{
		{Name: componentName + "-" + commonconsts.GroveRoleSuffixLeader, Role: RoleLeader, Replicas: 1},
		{Name: componentName + "-" + commonconsts.GroveRoleSuffixWorker, Role: RoleWorker, Replicas: numberOfNodes - 1},
	}
}

// ExplicitMultinodeRolesMatchImplicit reports whether the authored roles carry
// exactly the established cardinality-only multinode structure.
// component must not be nil.
func ExplicitMultinodeRolesMatchImplicit(component *v1beta1.DynamoComponentDeploymentSharedSpec) bool {
	if component.Multinode == nil || len(component.Roles) != 2 {
		return false
	}

	// Require each role exactly once with no role-specific behavior.
	seen := map[string]bool{}
	for i := range component.Roles {
		role := &component.Roles[i]
		if seen[role.Name] || role.ProviderOverride != nil || role.PodTemplate != nil {
			return false
		}
		seen[role.Name] = true

		var expected int32
		switch role.Name {
		case v1beta1.ComponentRoleLeader:
			expected = 1
		case v1beta1.ComponentRoleWorker:
			expected = component.Multinode.NodeCount - 1
		default:
			return false
		}
		if role.Replicas != nil && *role.Replicas != expected {
			return false
		}
	}
	return true
}

func expandSingleNodeGMSRoles(componentName string, totalEnginePods int32) []ServiceRole {
	return []ServiceRole{
		{Name: fmt.Sprintf("%s-%s-0", componentName, commonconsts.GroveRoleSuffixGMS), Role: RoleGMS, Replicas: 1, Rank: 0},
		{Name: componentName, Role: RoleMain, Replicas: totalEnginePods, Rank: 0},
	}
}

func expandMultinodeGMSRoles(componentName string, numberOfNodes int32, totalEnginePods int32) []ServiceRole {
	roles := make([]ServiceRole, 0, int(numberOfNodes)*2)
	for rank := range numberOfNodes {
		gmsName := fmt.Sprintf("%s-%s-%d", componentName, commonconsts.GroveRoleSuffixGMS, rank)
		roles = append(roles, ServiceRole{Name: gmsName, Role: RoleGMS, Replicas: 1, Rank: rank})

		var engineName string
		var engineRole Role
		if rank == 0 {
			engineName = componentName + "-" + commonconsts.GroveRoleSuffixLeader
			engineRole = RoleLeader
		} else {
			engineName = fmt.Sprintf("%s-%s-%d", componentName, commonconsts.GroveRoleSuffixWorker, rank)
			engineRole = RoleWorker
		}
		roles = append(roles, ServiceRole{Name: engineName, Role: engineRole, Replicas: totalEnginePods, Rank: rank})
	}
	return roles
}

// PCSNameForDGD computes the PodCliqueSet name for a DGD, auto-truncating if
// the DGD name is too long to fit within Grove's combined resource name limit.
//
// For short DGD names the PCS name equals the DGD name (backwards compatible).
// For long names, the PCS name is truncated with a deterministic 4-char hash
// suffix to guarantee uniqueness and reconcile-loop stability.
func PCSNameForDGD(
	dgd *v1beta1.DynamoGraphDeployment,
	isDelegated func(*v1beta1.DynamoComponentDeploymentSharedSpec) bool,
) string {
	maxComponentBudget := 0
	for i := range dgd.Spec.Components {
		component := &dgd.Spec.Components[i]
		if isDelegatedComponent(component, isDelegated) {
			continue
		}
		budget := ComponentNameBudget(component)
		if budget > maxComponentBudget {
			maxComponentBudget = budget
		}
	}

	pcsBudget := commonconsts.MaxCombinedGroveResourceNameLength - maxComponentBudget
	// Clamp to a minimum so we always produce a usable name
	const minPCSNameLength = 8
	if pcsBudget < minPCSNameLength {
		pcsBudget = minPCSNameLength
	}

	if len(dgd.Name) <= pcsBudget {
		return dgd.Name
	}

	// Truncate with a deterministic hash suffix for uniqueness
	hash := fnv.New32a()
	hash.Write([]byte(dgd.Name))
	suffix := fmt.Sprintf("%04x", hash.Sum32()&0xFFFF)
	// Trim only dots, since ".-" is not a valid DNS-1123 subdomain. Trimming "-"
	// too would rename the PodCliqueSet of a running DGD.
	prefix := strings.TrimRight(dgd.Name[:pcsBudget-5], ".")
	return prefix + "-" + suffix
}

func isDelegatedComponent(
	component *v1beta1.DynamoComponentDeploymentSharedSpec,
	isDelegated func(*v1beta1.DynamoComponentDeploymentSharedSpec) bool,
) bool {
	return isDelegated != nil && isDelegated(component)
}

// Define BackendFramework enum for sglang, vllm, trtllm

type BackendFramework string

const (
	BackendFrameworkSGLang BackendFramework = "sglang"
	BackendFrameworkVLLM   BackendFramework = "vllm"
	BackendFrameworkTRTLLM BackendFramework = "trtllm"
	BackendFrameworkNoop   BackendFramework = "noop"
)

// ContainerGPUCount lazily resolves the main container's scalar or DRA-backed
// GPU count. The same resolver can be shared across all roles of a component.
type ContainerGPUCount func() (int64, error)

// roleLaunchOwnership identifies who owns backend-specific Leader and Worker
// commands and topology arguments for a multinode component.
type roleLaunchOwnership int

const (
	// roleLaunchOwnedByOperator preserves the existing backend launch generation.
	roleLaunchOwnedByOperator roleLaunchOwnership = iota
	// roleLaunchOwnedByPodTemplate preserves complete role-authored launch commands.
	roleLaunchOwnedByPodTemplate
)

// Backend applies framework-specific container and pod mutations. Environment
// mutations use the backend's podEnvironment so retained sources and staged
// container values stay synchronized; its nil receiver retains legacy mutations.
type Backend interface {
	UpdateContainer(container *corev1.Container, numberOfNodes int32, role Role, component *v1beta1.DynamoComponentDeploymentSharedSpec, serviceName string, multinodeDeployer MultinodeDeployer, containerGPUs ContainerGPUCount) error
	UpdatePodSpec(podSpec *corev1.PodSpec, numberOfNodes int32, role Role, component *v1beta1.DynamoComponentDeploymentSharedSpec, serviceName string, multinodeDeployer MultinodeDeployer)
}

// NoopBackend does no processing - used for non-worker components like frontend, planner, router
type NoopBackend struct{}

func (b *NoopBackend) UpdateContainer(container *corev1.Container, numberOfNodes int32, role Role, component *v1beta1.DynamoComponentDeploymentSharedSpec, serviceName string, multinodeDeployer MultinodeDeployer, _ ContainerGPUCount) error {
	// No-op: frontend, planner, router, etc. don't need backend-specific processing
	return nil
}

func (b *NoopBackend) UpdatePodSpec(podSpec *corev1.PodSpec, numberOfNodes int32, role Role, component *v1beta1.DynamoComponentDeploymentSharedSpec, serviceName string, multinodeDeployer MultinodeDeployer) {
	// No-op: frontend, planner, router, etc. don't need backend-specific processing
}

type MultinodeDeployer interface {
	GetLeaderHostname(serviceName string) string
	GetHostNames(serviceName string, numberOfNodes int32) []string
	GetNodeRank() (string, bool) // returns (rank, needsShellInterpretation)
	GetPodRank() string          // returns the current pod's absolute rank in Kubernetes env-var syntax
	NeedsDNSWait() bool          // returns true if DNS wait is needed to launch multinode components
}

// BackendFactory creates backend instances based on the framework type
func BackendFactory(
	backendFramework BackendFramework,
	operatorConfig *configv1alpha1.OperatorConfiguration,
	parentGraphDeploymentName string,
	roleLaunchOwnership roleLaunchOwnership,
	environment *podEnvironment,
	mpiSSHSecretName string,
) Backend {
	switch backendFramework {
	case BackendFrameworkSGLang:
		return &SGLangBackend{roleLaunchOwnership: roleLaunchOwnership, environment: environment}
	case BackendFrameworkVLLM:
		return &VLLMBackend{
			ParentGraphDeploymentName: parentGraphDeploymentName,
			roleLaunchOwnership:       roleLaunchOwnership,
			environment:               environment,
		}
	case BackendFrameworkTRTLLM:
		return &TRTLLMBackend{
			MpiRunSecretName:    operatorConfig.MPI.SSHSecretName,
			MPISSHSecretName:    mpiSSHSecretName,
			roleLaunchOwnership: roleLaunchOwnership,
			environment:         environment,
		}
	case BackendFrameworkNoop:
		return &NoopBackend{}
	default:
		return nil
	}
}

func MultinodeDeployerFactory(multinodeDeploymentType commonconsts.MultinodeDeploymentType) MultinodeDeployer {
	switch multinodeDeploymentType {
	case commonconsts.MultinodeDeploymentTypeGrove:
		return &GroveMultinodeDeployer{}
	case commonconsts.MultinodeDeploymentTypeLWS:
		return &LWSMultinodeDeployer{}
	default:
		return nil
	}
}

// IsWorkerComponent checks if a component is a worker that needs backend framework detection
func IsWorkerComponent(componentType string) bool {
	return componentType == commonconsts.ComponentTypeWorker ||
		componentType == commonconsts.ComponentTypePrefill ||
		componentType == commonconsts.ComponentTypeDecode
}

// usesMultinodeTopologyAliases keeps environment and command-line injection on
// the same per-DGD compatibility boundary.
func usesMultinodeTopologyAliases(annotations map[string]string) bool {
	return compatibility.MultinodeTopologyAliases.Enabled(annotations)
}

func multinodeTopologyEnvironment(serviceName string, deployer MultinodeDeployer) []corev1.EnvVar {
	return []corev1.EnvVar{
		{Name: commonconsts.DynamoLeaderAddressEnvVar, Value: deployer.GetLeaderHostname(serviceName)},
		{Name: commonconsts.DynamoRankEnvVar, Value: deployer.GetPodRank()},
	}
}

// addLegacyMultinodeTopologyEnvVars preserves the pre-semantic alias rendering.
func addLegacyMultinodeTopologyEnvVars(
	container *corev1.Container,
	numberOfNodes int32,
	serviceName string,
	multinodeDeployer MultinodeDeployer,
	annotations map[string]string,
) {
	if numberOfNodes <= 1 || !usesMultinodeTopologyAliases(annotations) {
		return
	}

	// The aliases are operator-owned so their topology-derived values override
	// any same-named entries supplied by the component pod template.
	container.Env = mergeEnvsLegacy(container.Env, multinodeTopologyEnvironment(serviceName, multinodeDeployer))
}

// applyDefaultSecurityContext sets secure defaults for pod security context.
// Currently only sets fsGroup to solve volume permission issues.
// Does NOT set runAsUser/runAsGroup/runAsNonRoot to maintain backward compatibility
// with images that may expect to run as root.
// User-provided security context values (via extraPodSpec) will override these defaults.
//
// Note: OpenShift's restricted-v2 SCC rejects pods with fsGroup outside the
// namespace's allocated UID range. To run on OpenShift, bind a permissive SCC
// (anyuid / anyuid-v2) to the workload service account, or have the user
// supply an extraPodSpec.securityContext with an in-range value.
func applyDefaultSecurityContext(podSpec *corev1.PodSpec) {
	// Initialize SecurityContext if not present
	if podSpec.SecurityContext == nil {
		podSpec.SecurityContext = &corev1.PodSecurityContext{}
	}

	// Only set fsGroup by default
	// This fixes volume permission issues without forcing a specific UID/GID
	// which maintains compatibility with both root and non-root images
	if podSpec.SecurityContext.FSGroup == nil {
		podSpec.SecurityContext.FSGroup = ptr.To(int64(commonconsts.DefaultSecurityContextFSGroup))
	}
}

// GenerateBasePodSpecOptions supplies graph defaults and their policy ownership.
type GenerateBasePodSpecOptions struct {
	GeneralEnvironment []corev1.EnvVar

	// MPISSHSecretName selects the key for an operator-generated TRT-LLM volume.
	// An empty name preserves the configured shared key.
	MPISSHSecretName string

	// KVTransferPolicy contains the compiled runtime bindings, if a graph policy
	// owns them. The renderer removes authored policy inputs before registering
	// this source; nil leaves standalone topology configuration user-owned.
	KVTransferPolicy []corev1.EnvVar
}

// GenerateBasePodSpec creates a basic PodSpec with common logic shared between controller and grove.
// Includes standard environment variables (DYNAMO_PORT, NATS_SERVER, ETCD_ENDPOINTS).
// containerGPUs lazily resolves the main container's scalar or DRA-backed GPU count.
// component and operatorConfig must be non-nil. At most one options value is accepted.
func GenerateBasePodSpec(
	component *v1beta1.DynamoComponentDeploymentSharedSpec,
	backendFramework BackendFramework,
	secretsRetriever SecretsRetriever,
	parentGraphDeploymentName string,
	namespace string,
	role Role,
	numberOfNodes int32,
	operatorConfig *configv1alpha1.OperatorConfiguration,
	multinodeDeploymentType commonconsts.MultinodeDeploymentType,
	serviceName string,
	deployerOverride MultinodeDeployer, // Optional: overrides factory-created deployer when non-nil
	containerGPUs ContainerGPUCount,
	options ...GenerateBasePodSpecOptions,
) (*corev1.PodSpec, error) {
	// Keep optional rendering inputs together without changing existing callers.
	if len(options) > 1 {
		return nil, fmt.Errorf("expected at most one base pod spec options value")
	}
	var opts GenerateBasePodSpecOptions
	if len(options) == 1 {
		opts = options[0]
	}
	generalEnvironment := opts.GeneralEnvironment

	// Validate the complete component before selecting its authored role template.
	component, roleLaunchOwnership, nativeSidecar, err := lowerComponentForRole(component, role)
	if err != nil {
		return nil, err
	}
	environment := newPodEnvironment(GetPodTemplateAnnotations(component), generalEnvironment)
	environment.ownKVTransferPolicy(component, nativeSidecar, opts.KVTransferPolicy)
	if environment == nil && len(generalEnvironment) > 0 {
		component = component.DeepCopy()
		applyLegacyGeneralEnvironment(component, generalEnvironment)
	}
	pod, err := generateBasePodSpec(
		component,
		backendFramework,
		secretsRetriever,
		parentGraphDeploymentName,
		namespace,
		role,
		numberOfNodes,
		operatorConfig,
		multinodeDeploymentType,
		serviceName,
		deployerOverride,
		roleLaunchOwnership,
		nativeSidecar,
		containerGPUs,
		environment,
		opts.MPISSHSecretName,
	)
	if err != nil {
		return nil, err
	}
	if err := FinalizePodEnvironment(pod, environment.capture(pod), backendFramework, GetPodTemplateAnnotations(component), combinedRuntimeEngineContainerNames(component, nativeSidecar), containerGPUs); err != nil {
		return nil, err
	}
	return pod, nil
}

// generateBasePodSpecWithDefaults requires non-nil component and operatorConfig.
func generateBasePodSpecWithDefaults(
	component *v1beta1.DynamoComponentDeploymentSharedSpec,
	backendFramework BackendFramework,
	secretsRetriever SecretsRetriever,
	parentGraphDeploymentName string,
	namespace string,
	role Role,
	numberOfNodes int32,
	operatorConfig *configv1alpha1.OperatorConfiguration,
	multinodeDeploymentType commonconsts.MultinodeDeploymentType,
	serviceName string,
	deployerOverride MultinodeDeployer,
	componentDefaults ComponentDefaults,
	containerGPUs ContainerGPUCount,
	options GenerateBasePodSpecOptions,
) (*corev1.PodSpec, *semanticenv.ContainerLayers, error) {
	// Stored objects must satisfy admission invariants before defaults are applied.
	if errs := ValidateComponentSidecarConfiguration(component, field.NewPath("spec")); len(errs) > 0 {
		return nil, nil, errs.ToAggregate()
	}

	// Selected LPX GPU roles own the same graph policy as ordinary worker runtimes.
	nativeSidecar := GetComponentDynamoSidecar(component) != nil
	environment := newPodEnvironment(GetPodTemplateAnnotations(component), options.GeneralEnvironment)
	environment.ownKVTransferPolicy(component, nativeSidecar, options.KVTransferPolicy)
	pod, err := generateBasePodSpecWithDefaultsAndOwnership(
		component,
		backendFramework,
		secretsRetriever,
		parentGraphDeploymentName,
		namespace,
		role,
		numberOfNodes,
		operatorConfig,
		multinodeDeploymentType,
		serviceName,
		deployerOverride,
		componentDefaults,
		roleLaunchOwnedByOperator,
		nativeSidecar,
		containerGPUs,
		environment,
		options.MPISSHSecretName,
	)
	if err != nil {
		return nil, nil, err
	}
	return pod, environment.capture(pod), nil
}

func generateBasePodSpec(
	component *v1beta1.DynamoComponentDeploymentSharedSpec,
	backendFramework BackendFramework,
	secretsRetriever SecretsRetriever,
	parentGraphDeploymentName string,
	namespace string,
	role Role,
	numberOfNodes int32,
	operatorConfig *configv1alpha1.OperatorConfiguration,
	multinodeDeploymentType commonconsts.MultinodeDeploymentType,
	serviceName string,
	deployerOverride MultinodeDeployer,
	roleLaunchOwnership roleLaunchOwnership,
	nativeSidecar bool,
	containerGPUs ContainerGPUCount,
	environment *podEnvironment,
	mpiSSHSecretName string,
) (*corev1.PodSpec, error) {
	return generateBasePodSpecWithDefaultsAndOwnership(
		component,
		backendFramework,
		secretsRetriever,
		parentGraphDeploymentName,
		namespace,
		role,
		numberOfNodes,
		operatorConfig,
		multinodeDeploymentType,
		serviceName,
		deployerOverride,
		ComponentDefaultsFactory(string(component.ComponentType)),
		roleLaunchOwnership,
		nativeSidecar,
		containerGPUs,
		environment,
		mpiSSHSecretName,
	)
}

type preparedMainContainer struct {
	container             corev1.Container
	componentContext      ComponentContext
	annotations           map[string]string
	multinodeDeployer     MultinodeDeployer
	backend               Backend
	frontendSidecarMounts []corev1.VolumeMount
}

// rolePodTemplateSource identifies the template used in environment diagnostics.
func rolePodTemplateSource(role Role, ownership roleLaunchOwnership) string {
	if ownership == roleLaunchOwnedByPodTemplate && (role == RoleLeader || role == RoleWorker) {
		return "roles[name=" + string(role) + "].podTemplate"
	}
	return "podTemplate"
}

// prepareMainContainer builds the main container's final launch for both Pod rendering and admission.
// component and operatorConfig must be non-nil.
func prepareMainContainer(
	component *v1beta1.DynamoComponentDeploymentSharedSpec,
	backendFramework BackendFramework,
	parentGraphDeploymentName string,
	namespace string,
	role Role,
	numberOfNodes int32,
	operatorConfig *configv1alpha1.OperatorConfiguration,
	multinodeDeploymentType commonconsts.MultinodeDeploymentType,
	serviceName string,
	deployerOverride MultinodeDeployer,
	componentDefaults ComponentDefaults,
	roleLaunchOwnership roleLaunchOwnership,
	nativeSidecar bool,
	containerGPUs ContainerGPUCount,
	environment *podEnvironment,
	mpiSSHSecretName string,
) (*preparedMainContainer, error) {
	// Use the selected runtime sidecar's image, or main in combined-runtime mode.
	// A compute-only role's engine image does not describe a Dynamo version.
	annotations := GetPodTemplateAnnotations(component)
	var runtimeImage string
	if runtime := GetDynamoSidecar(component); runtime != nil {
		runtimeImage = runtime.Image
	} else if !nativeSidecar {
		if main := GetMainContainer(component); main != nil {
			runtimeImage = main.Image
		}
	}
	componentContext, err := generateComponentContext(component, parentGraphDeploymentName, namespace, numberOfNodes, NewDiscoveryContext(operatorConfig.Discovery.Backend, annotations), operatorConfig.Infrastructure, runtimeImage, nativeSidecar)
	if err != nil {
		return nil, err
	}

	// Native-sidecar engines retain their image entrypoint and user configuration.
	container := corev1.Container{Name: commonconsts.MainContainerName}
	if !nativeSidecar {
		container, err = componentDefaults.GetBaseContainer(componentContext)
		if err != nil {
			return nil, fmt.Errorf("failed to get base container: %w", err)
		}
	}

	baseEnvironment := container.Env
	templateSource := rolePodTemplateSource(role, roleLaunchOwnership)
	var authoredEnvironment []corev1.EnvVar
	if main := GetMainContainer(component); main != nil {
		authoredEnvironment = main.Env

		// Copy the authored container before merging fields and environment variables.
		main = main.DeepCopy()

		// Authored frontend commands replace the default invocation; other components retain their launch arguments.
		if component.ComponentType == v1beta1.ComponentTypeFrontend && len(main.Command) > 0 {
			container.Args = nil
		}

		// Merge authored fields and environment variables into the component defaults.
		baseEnv := container.Env
		if err := mergo.Merge(&container, *main, mergo.WithOverride); err != nil {
			return nil, fmt.Errorf("failed to merge podTemplate main container: %w", err)
		}
		container.Env = MergeEnvsForOrigin(annotations, baseEnv, main.Env)

		// An explicitly empty port list clears generated ports as well.
		if main.Ports != nil {
			container.Ports = main.Ports
		}

		// Replace probes in full so authored handlers do not retain generated handlers.
		if main.LivenessProbe != nil {
			container.LivenessProbe = main.LivenessProbe
		}
		if main.ReadinessProbe != nil {
			container.ReadinessProbe = main.ReadinessProbe
		}
		if main.StartupProbe != nil {
			container.StartupProbe = main.StartupProbe
		}
	}
	if environment != nil {
		// Rewrite the winning frontend binding without changing its source layer.
		if component.ComponentType == v1beta1.ComponentTypeFrontend {
			environment.general, authoredEnvironment, err = rewriteFrontendDeploymentConfig(environment.general, authoredEnvironment, serviceName)
			if err != nil {
				return nil, err
			}
		}
		environment.register(&container, templateSource+".spec.containers[name=main].env", baseEnvironment, environment.general, authoredEnvironment)
	}

	if err := applyCompilationCache(&container, component, backendFramework); err != nil {
		return nil, err
	}
	if err := validateContainerVolumeMounts(container.VolumeMounts); err != nil {
		return nil, err
	}

	// Preserve legacy environment rendering before backend-specific additions.
	container.Env = MergeEnvsForOrigin(annotations, nil, container.Env)
	frontendSidecarMounts := append([]corev1.VolumeMount(nil), container.VolumeMounts...)

	// Apply backend-specific container modifications
	multinodeDeployer := deployerOverride
	if multinodeDeployer == nil {
		multinodeDeployer = MultinodeDeployerFactory(multinodeDeploymentType)
		if multinodeDeployer == nil {
			return nil, fmt.Errorf("unsupported multinode deployment type: %s", multinodeDeploymentType)
		}
	}

	// Main receives topology bindings in both combined-runtime and native-sidecar modes.
	if environment == nil {
		addLegacyMultinodeTopologyEnvVars(&container, numberOfNodes, serviceName, multinodeDeployer, annotations)
	} else if numberOfNodes > 1 && usesMultinodeTopologyAliases(annotations) {
		bindings := multinodeTopologyEnvironment(serviceName, multinodeDeployer)
		environment.bind(&container, "operator.multinode", bindings)
	}

	backend := BackendFactory(backendFramework, operatorConfig, parentGraphDeploymentName, roleLaunchOwnership, environment, mpiSSHSecretName)
	if backend == nil {
		return nil, fmt.Errorf("unsupported backend framework: %s", backendFramework)
	}

	// Native engines retain their authored launch, probes, and ports.
	if !nativeSidecar {
		if err := backend.UpdateContainer(&container, numberOfNodes, role, component, serviceName, multinodeDeployer, containerGPUs); err != nil {
			return nil, fmt.Errorf("failed to update container for backend %s: %w", backendFramework, err)
		}
	}

	// Cache env remains a backend addition in both worker modes, preserving legacy ordering.
	if backendFramework == BackendFrameworkVLLM && component.CompilationCache != nil {
		environment.appendDefaults(&container, []corev1.EnvVar{{Name: "VLLM_CACHE_ROOT", Value: component.CompilationCache.MountPath}})
	}

	return &preparedMainContainer{
		container:             container,
		componentContext:      componentContext,
		annotations:           annotations,
		multinodeDeployer:     multinodeDeployer,
		backend:               backend,
		frontendSidecarMounts: frontendSidecarMounts,
	}, nil
}

// generateBasePodSpecWithDefaultsAndOwnership requires non-nil component and operatorConfig.
//
//nolint:gocyclo
func generateBasePodSpecWithDefaultsAndOwnership(
	component *v1beta1.DynamoComponentDeploymentSharedSpec,
	backendFramework BackendFramework,
	secretsRetriever SecretsRetriever,
	parentGraphDeploymentName string,
	namespace string,
	role Role,
	numberOfNodes int32,
	operatorConfig *configv1alpha1.OperatorConfiguration,
	multinodeDeploymentType commonconsts.MultinodeDeploymentType,
	serviceName string,
	deployerOverride MultinodeDeployer,
	componentDefaults ComponentDefaults,
	roleLaunchOwnership roleLaunchOwnership,
	nativeSidecar bool,
	containerGPUs ContainerGPUCount,
	environment *podEnvironment,
	mpiSSHSecretName string,
) (*corev1.PodSpec, error) {
	prepared, err := prepareMainContainer(
		component,
		backendFramework,
		parentGraphDeploymentName,
		namespace,
		role,
		numberOfNodes,
		operatorConfig,
		multinodeDeploymentType,
		serviceName,
		deployerOverride,
		componentDefaults,
		roleLaunchOwnership,
		nativeSidecar,
		containerGPUs,
		environment,
		mpiSSHSecretName,
	)
	if err != nil {
		return nil, err
	}
	container := prepared.container
	componentContext := prepared.componentContext
	annotations := prepared.annotations
	multinodeDeployer := prepared.multinodeDeployer
	backend := prepared.backend
	frontendSidecarMounts := prepared.frontendSidecarMounts

	// Keep runtime sidecar diagnostics tied to the selected template.
	templateSource := rolePodTemplateSource(role, roleLaunchOwnership)

	// get base podspec from component
	podSpec, err := componentDefaults.GetBasePodSpec(componentContext)
	if err != nil {
		return nil, fmt.Errorf("failed to get base podspec: %w", err)
	}

	// Check if user provided their own security context before merging
	userProvidedSecurityContext := component.PodTemplate != nil && component.PodTemplate.Spec.SecurityContext != nil
	sidecars := make([]corev1.Container, 0)

	if component.PodTemplate != nil {
		podSpecOverride := component.PodTemplate.Spec.DeepCopy()
		for _, userContainer := range podSpecOverride.Containers {
			if userContainer.Name != commonconsts.MainContainerName {
				sidecars = append(sidecars, userContainer)
			}
		}

		podSpecOverride.Containers = nil
		if err := mergo.Merge(&podSpec, podSpecOverride, mergo.WithOverride); err != nil {
			return nil, fmt.Errorf("failed to merge podTemplate spec: %w", err)
		}
	}

	// Apply default security context ONLY if user didn't provide any security context
	// If user provides ANY securityContext (even partial), they get full control with no defaults injected
	// This allows users to intentionally set fields to nil (e.g., to run as root)
	if !userProvidedSecurityContext {
		applyDefaultSecurityContext(&podSpec)
	}

	if controller_common.IsK8sDiscoveryEnabled(operatorConfig.Discovery.Backend, annotations) {
		if podSpec.ServiceAccountName == "" {
			podSpec.ServiceAccountName = discovery.GetK8sDiscoveryServiceAccountName(parentGraphDeploymentName)
		}
	}

	if err := applyCompilationCacheVolume(&podSpec, component.CompilationCache); err != nil {
		return nil, err
	}

	ApplySharedMemoryVolumeAndMount(&podSpec, &container, component.SharedMemorySize)
	podSpec.Containers = append([]corev1.Container{container}, sidecars...)

	// Native sidecar templates own backend-specific Pod setup.
	if !nativeSidecar {
		backend.UpdatePodSpec(&podSpec, numberOfNodes, role, component, serviceName, multinodeDeployer)
	}

	// A declared sidecar receives Dynamo defaults and the same topology bindings as main.
	if runtime := findRuntimeInitContainer(&podSpec); runtime != nil {
		var authored []corev1.EnvVar
		if environment != nil {
			authored = runtime.Env
		}
		if err := mergeDynamoSidecarDefaults(runtime, componentContext); err != nil {
			return nil, err
		}
		if environment != nil {
			base := dynamoSidecarBaseContainer(componentContext)
			environment.register(runtime, templateSource+".spec.initContainers[name=runtime].env", base.Env, environment.general, authored)
		}
		if environment == nil {
			addLegacyMultinodeTopologyEnvVars(runtime, numberOfNodes, serviceName, multinodeDeployer, annotations)
		} else if numberOfNodes > 1 && usesMultinodeTopologyAliases(annotations) {
			environment.bind(runtime, "operator.multinode", multinodeTopologyEnvironment(serviceName, multinodeDeployer))
		}
	}

	if component.FrontendSidecar != nil {
		if err := mergeFrontendSidecarDefaults(&podSpec, *component.FrontendSidecar, componentContext, frontendSidecarMounts, environment); err != nil {
			return nil, err
		}
	}

	podSpec.Volumes = appendMissingPVCVolumesForMounts(podSpec.Volumes, podSpec.Containers[0].VolumeMounts)

	shouldDisableImagePullSecret := annotations[commonconsts.KubeAnnotationDisableImagePullSecretDiscovery] == commonconsts.KubeLabelValueTrue
	if !shouldDisableImagePullSecret && secretsRetriever != nil {
		imagePullSecrets := []corev1.LocalObjectReference{}
		for _, ctr := range slices.Concat(podSpec.Containers, podSpec.InitContainers) {
			if ctr.Image != "" {
				imagePullSecrets = controller_common.AppendUniqueImagePullSecrets(imagePullSecrets, resolveImagePullSecrets(secretsRetriever, namespace, ctr.Image))
			}
		}
		podSpec.ImagePullSecrets = controller_common.AppendUniqueImagePullSecrets(podSpec.ImagePullSecrets, imagePullSecrets)
	}

	// Intra-pod GMS: replace nvidia.com/gpu with a shared DRA claim and add the server
	// sidecar directly into this pod.
	//
	// Inter-pod GMS (gpuMemoryService.mode=interPod, with or without failover)
	// must be skipped here — that layout wires DRA claims and the GMS server
	// on a dedicated weight-server pod at the PCSG level (see
	// generateGrovePodCliqueSet → gmsWeightServerPodSpec); re-applying the
	// claim and injecting a sidecar here would produce a double-wired engine
	// pod (stray GMS sidecar, conflicting claim).
	snapshotEnabled := GetCheckpoint(component) != nil
	gmsSpec := GetGPUMemoryService(component)
	if gmsSpec != nil && !component.IsInterPodGMSEnabled() {
		// Recheck rendered containers to protect direct or legacy DCDs that bypass admission.
		if err := gmsExtraClientContainersError(gmsSpec, podSpec.Containers); err != nil {
			return nil, err
		}

		claimTemplateName := dra.ResourceClaimTemplateName(parentGraphDeploymentName, serviceName)
		if err := dra.ApplyClaim(&podSpec, claimTemplateName); err != nil {
			return nil, fmt.Errorf("failed to apply DRA claim for GMS: %w", err)
		}
		// Snapshot workers use GMS V1; snapshot-less workers retain GMS V0.
		if environment == nil {
			gms.EnsureServerSidecar(&podSpec, &podSpec.Containers[0], snapshotEnabled)
		} else {
			environment.capture(&podSpec)
			gms.EnsureServerSidecarResources(&podSpec, &podSpec.Containers[0], snapshotEnabled)
			environment.bind(&podSpec.Containers[0], "operator.gpuMemoryService", gms.ClientEnvironment(snapshotEnabled))
		}
		for _, name := range gmsSpec.ExtraClientContainers {
			var container *corev1.Container
			for i := range podSpec.Containers {
				if podSpec.Containers[i].Name == name {
					container = &podSpec.Containers[i]
					break
				}
			}
			if container == nil {
				return nil, fmt.Errorf("gpuMemoryService extra client container %q disappeared while rendering the pod", name)
			}
			if environment == nil {
				gms.EnsureClient(&podSpec, container)
				if snapshotEnabled {
					gms.EnableV1(container)
				}
			} else {
				gms.EnsureClientResources(&podSpec, container)
				environment.bind(container, "operator.gpuMemoryService", gms.ClientEnvironment(snapshotEnabled))
			}
		}
	}

	// Select the failover path once, after GMS has attached the shared resources.
	// Snapshot: vLLM/SGLang restored election. No snapshot: cold-start failover, vLLM with GMS V0 shadow mode.
	if IsIntraPodFailoverEnabled(component) {
		var err error
		if snapshotEnabled {
			err = buildSnapshotFailoverPod(&podSpec, numberOfNodes, backendFramework, environment)
		} else {
			err = buildColdStartFailoverPod(&podSpec, numberOfNodes, backendFramework, environment)
		}
		if err != nil {
			return nil, fmt.Errorf("failed to build failover pod: %w", err)
		}
	}

	return &podSpec, nil
}

func validateContainerVolumeMounts(volumeMounts []corev1.VolumeMount) error {
	for _, mount := range volumeMounts {
		if mount.Name == "" {
			return fmt.Errorf("volumeMount.name is required")
		}
		if mount.MountPath == "" {
			return fmt.Errorf("volumeMount.mountPath is required for %s", mount.Name)
		}
	}
	return nil
}

func mergeContainerByName(base *corev1.Container, override *corev1.Container, annotations map[string]string) error {
	if override == nil {
		return nil
	}
	user := override.DeepCopy()
	user.Name = base.Name
	baseEnv := base.Env
	if err := mergo.Merge(base, *user, mergo.WithOverride); err != nil {
		return err
	}
	base.Env = MergeEnvsForOrigin(annotations, baseEnv, user.Env)
	if user.LivenessProbe != nil {
		base.LivenessProbe = user.LivenessProbe.DeepCopy()
	}
	if user.ReadinessProbe != nil {
		base.ReadinessProbe = user.ReadinessProbe.DeepCopy()
	}
	if user.StartupProbe != nil {
		base.StartupProbe = user.StartupProbe
	}
	return nil
}

func applyCompilationCache(container *corev1.Container, component *v1beta1.DynamoComponentDeploymentSharedSpec, backendFramework BackendFramework) error {
	if component.CompilationCache == nil {
		return nil
	}
	compilationCache := component.CompilationCache
	if compilationCache.PVCName == "" {
		return fmt.Errorf("compilationCache.pvcName is required when compilationCache is set")
	}
	mountPath := compilationCache.MountPath
	if mountPath == "" {
		mountPath = DefaultCompilationCacheMountPoint(backendFramework)
		if mountPath == "" {
			return fmt.Errorf("compilationCache.mountPath is required for backend framework %s (no default available)", backendFramework)
		}
		compilationCache.MountPath = mountPath
	}

	// Normalize cache mounts left by older conversions before validating the container.
	normalizedMounts := make([]corev1.VolumeMount, 0, len(container.VolumeMounts)+1)
	alreadyMounted := false
	for _, mount := range container.VolumeMounts {
		if mount.Name == compilationCache.PVCName && mount.MountPath == "" {
			mount.MountPath = mountPath
		}
		if mount.MountPath != mountPath {
			normalizedMounts = append(normalizedMounts, mount)
			continue
		}
		if mount.Name != compilationCache.PVCName {
			return fmt.Errorf("compilationCache.mountPath %q is already used by volume %q", mountPath, mount.Name)
		}
		if mount.ReadOnly {
			return fmt.Errorf("compilation cache volume %q at %q must be writable", compilationCache.PVCName, mountPath)
		}
		if alreadyMounted {
			continue
		}
		normalizedMounts = append(normalizedMounts, mount)
		alreadyMounted = true
	}
	if !alreadyMounted {
		normalizedMounts = append(normalizedMounts, corev1.VolumeMount{
			Name:      compilationCache.PVCName,
			MountPath: mountPath,
		})
	}
	container.VolumeMounts = normalizedMounts

	return nil
}

func applyCompilationCacheVolume(podSpec *corev1.PodSpec, compilationCache *v1beta1.CompilationCacheConfig) error {
	if compilationCache == nil {
		return nil
	}
	found := false
	for i := range podSpec.Volumes {
		volume := &podSpec.Volumes[i]
		if volume.Name != compilationCache.PVCName {
			continue
		}
		if volume.PersistentVolumeClaim == nil {
			return fmt.Errorf("compilation cache volume %q must reference PVC %q", volume.Name, compilationCache.PVCName)
		}
		if volume.PersistentVolumeClaim.ClaimName != compilationCache.PVCName {
			return fmt.Errorf("compilation cache volume %q references PVC %q instead of %q", volume.Name, volume.PersistentVolumeClaim.ClaimName, compilationCache.PVCName)
		}
		if volume.PersistentVolumeClaim.ReadOnly {
			return fmt.Errorf("compilation cache PVC %q must be writable", compilationCache.PVCName)
		}
		if found {
			return fmt.Errorf("compilation cache volume %q is defined more than once", compilationCache.PVCName)
		}
		found = true
	}
	if found {
		return nil
	}
	podSpec.Volumes = append(podSpec.Volumes, corev1.Volume{
		Name: compilationCache.PVCName,
		PersistentVolumeClaim: &corev1.PersistentVolumeClaimVolumeSource{
			ClaimName: compilationCache.PVCName,
		},
	})
	return nil
}

func appendMissingPVCVolumesForMounts(volumes []corev1.Volume, mounts []corev1.VolumeMount) []corev1.Volume {
	volumesByName := make(map[string]corev1.Volume, len(volumes))
	for _, volume := range volumes {
		volumesByName[volume.Name] = volume
	}

	ordered := make([]corev1.Volume, 0, len(volumes)+len(mounts))
	seen := make(map[string]struct{}, len(volumes)+len(mounts))
	for _, mount := range mounts {
		if mount.Name == "" {
			continue
		}
		if _, ok := seen[mount.Name]; ok {
			continue
		}
		if volume, ok := volumesByName[mount.Name]; ok {
			ordered = append(ordered, volume)
			seen[mount.Name] = struct{}{}
			continue
		}
		ordered = append(ordered, corev1.Volume{
			Name: mount.Name,
			PersistentVolumeClaim: &corev1.PersistentVolumeClaimVolumeSource{
				ClaimName: mount.Name,
			},
		})
		seen[mount.Name] = struct{}{}
	}
	for _, volume := range volumes {
		if _, ok := seen[volume.Name]; ok {
			continue
		}
		ordered = append(ordered, volume)
	}
	return ordered
}

func mergeFrontendSidecarDefaults(podSpec *corev1.PodSpec, sidecarName string, parentContext ComponentContext, parentMounts []corev1.VolumeMount, environment *podEnvironment) error {
	for i := range podSpec.Containers {
		if podSpec.Containers[i].Name != sidecarName {
			continue
		}

		// Resolve the frontend image independently of the component runtime.
		var resolvedRuntimeVersion *runtimeversion.Version
		if version, err := runtimeversion.ParseImageVersion(podSpec.Containers[i].Image); err == nil {
			resolvedRuntimeVersion = &version
		}

		// Co-located frontend discovery uses its own identity in both worker layouts.
		frontendContext := ComponentContext{
			numberOfNodes:                  1,
			RuntimeContainerName:           sidecarName,
			ComponentType:                  commonconsts.ComponentTypeFrontend,
			ParentGraphDeploymentName:      parentContext.ParentGraphDeploymentName,
			ParentGraphDeploymentNamespace: parentContext.ParentGraphDeploymentNamespace,
			Discovery:                      parentContext.Discovery,
			Infrastructure:                 parentContext.Infrastructure,
			DynamoNamespace:                parentContext.DynamoNamespace,
			RuntimeVersion:                 resolvedRuntimeVersion,
			Annotations:                    parentContext.Annotations,
		}

		frontendDefaults := NewFrontendDefaults()
		base, err := frontendDefaults.GetBaseContainer(frontendContext)
		if err != nil {
			return fmt.Errorf("failed to get frontend sidecar defaults: %w", err)
		}
		base.Name = sidecarName
		baseEnv := base.Env
		user := podSpec.Containers[i].DeepCopy()
		// An authored command owns the argv; mergo would keep default args under it.
		if len(user.Command) > 0 {
			base.Args = nil
		}
		if err := mergo.Merge(&base, *user, mergo.WithOverride); err != nil {
			return fmt.Errorf("failed to merge frontend sidecar %q: %w", sidecarName, err)
		}
		base.Env = MergeEnvsForOrigin(parentContext.Annotations, baseEnv, user.Env)
		environment.register(&base, "podTemplate.spec.containers[name="+sidecarName+"].env", baseEnv, nil, user.Env)

		// Replace complete probes so handlers cannot merge with the defaults.
		// Workloads created before operator 1.7.0 keep the field merge above so an
		// operator-only upgrade does not change their rendered probes.
		if compatibility.FrontendSidecarProbeReplacement.Enabled(parentContext.Annotations) {
			if user.LivenessProbe != nil {
				base.LivenessProbe = user.LivenessProbe.DeepCopy()
			}
			if user.ReadinessProbe != nil {
				base.ReadinessProbe = user.ReadinessProbe.DeepCopy()
			}
			if user.StartupProbe != nil {
				base.StartupProbe = user.StartupProbe.DeepCopy()
			}
		}

		base.VolumeMounts = appendMissingVolumeMounts(base.VolumeMounts, parentMounts)
		podSpec.Containers[i] = base
		return nil
	}
	return fmt.Errorf("frontendSidecar %q does not match any podTemplate container", sidecarName)
}

func appendMissingVolumeMounts(dst, mounts []corev1.VolumeMount) []corev1.VolumeMount {
	if len(mounts) == 0 {
		return dst
	}
	seen := make(map[string]struct{}, len(dst))
	for _, mount := range dst {
		seen[mount.Name] = struct{}{}
	}
	for _, mount := range mounts {
		if _, ok := seen[mount.Name]; ok {
			continue
		}
		dst = append(dst, mount)
		seen[mount.Name] = struct{}{}
	}
	return dst
}

func setMetricsLabels(labels map[string]string, dynamoGraphDeployment *v1beta1.DynamoGraphDeployment) {
	// Convert user-provided metrics annotation into controller-managed label
	// By default (no annotation), metrics are enabled
	if metricsAnnotationValue, ok := dynamoGraphDeployment.Annotations[commonconsts.KubeAnnotationEnableMetrics]; ok && metricsAnnotationValue == commonconsts.KubeLabelValueFalse {
		// Explicitly disabled, don't add the label
		return
	}
	// Any other value (including empty) enables metrics
	labels[commonconsts.KubeLabelMetricsEnabled] = commonconsts.KubeLabelValueTrue
}

// generateComponentContext resolves Dynamo defaults independently of native engine images.
// component must not be nil. runtimeImage and nativeSidecar are resolved by the caller.
func generateComponentContext(component *v1beta1.DynamoComponentDeploymentSharedSpec, parentGraphDeploymentName string, namespace string, numberOfNodes int32, discovery DiscoveryContext, infrastructure configv1alpha1.InfrastructureConfiguration, runtimeImage string, nativeSidecar bool) (ComponentContext, error) {
	dynamoNamespace := v1beta1.ComputeDynamoNamespace(component.GlobalDynamoNamespace, namespace, parentGraphDeploymentName)
	var workerHashSuffix string
	labels := GetPodTemplateLabels(component)
	if workerHash := labels[commonconsts.KubeLabelDynamoWorkerHash]; (IsWorkerComponent(string(component.ComponentType)) || component.IsLPX()) && workerHash != "" {
		workerHashSuffix = workerHash
	}

	var resolvedRuntimeVersion *runtimeversion.Version
	if version, err := runtimeversion.Resolve(runtimeImage, component.RuntimeVersionOverride); err == nil {
		resolvedRuntimeVersion = &version
	} else if component.RuntimeVersionOverride != "" {
		return ComponentContext{}, fmt.Errorf("resolve runtime version override: %w", err)
	}

	// Main hosts the runtime unless the component selects a native Dynamo sidecar.
	componentContext := ComponentContext{
		numberOfNodes:                  numberOfNodes,
		RuntimeContainerName:           commonconsts.MainContainerName,
		ComponentType:                  string(component.ComponentType),
		ParentGraphDeploymentName:      parentGraphDeploymentName,
		ParentGraphDeploymentNamespace: namespace,
		Discovery:                      discovery,
		Infrastructure:                 infrastructure,
		DynamoNamespace:                dynamoNamespace,
		EPPConfig:                      component.EPPConfig,
		WorkerHashSuffix:               workerHashSuffix,
		RuntimeVersion:                 resolvedRuntimeVersion,
		Annotations:                    GetPodTemplateAnnotations(component),
	}

	// A native sidecar owns the worker runtime identity.
	if nativeSidecar {
		componentContext.RuntimeContainerName = commonconsts.RuntimeContainerName
	}
	return componentContext, nil
}

// GeneratePodSpecForComponentStaged retains source layers for providers that
// still add bindings or omit containers. After those transformations, callers must
// call FinalizePodEnvironment with the selected backend and combined-runtime engines.
// Nil layers retain legacy rendering, including its earlier backend processing.
// overrides may be nil; otherwise it supplies one more-specific user layer per container.
func GeneratePodSpecForComponentStaged(
	component *v1beta1.DynamoComponentDeploymentSharedSpec,
	backendFramework BackendFramework,
	secretsRetriever SecretsRetriever,
	dynamoDeployment *v1beta1.DynamoGraphDeployment,
	role Role,
	numberOfNodes int32,
	operatorConfig *configv1alpha1.OperatorConfiguration,
	multinodeDeploymentType commonconsts.MultinodeDeploymentType,
	serviceName string,
	deployerOverride MultinodeDeployer,
	containerGPUs ContainerGPUCount,
	overrides map[string]semanticenv.Layer,
) (*corev1.PodSpec, *semanticenv.ContainerLayers, error) {
	// Validate the complete component before selecting its authored role template.
	component, ownership, nativeSidecar, err := lowerComponentForRole(component, role)
	if err != nil {
		return nil, nil, err
	}
	environment := newPodEnvironment(dynamoDeployment.Annotations, dynamoDeployment.Spec.Env)
	if environment != nil {
		environment.overrides = overrides
	}
	pod, err := generatePodSpecForComponent(
		component, backendFramework, secretsRetriever, dynamoDeployment,
		role, numberOfNodes, operatorConfig, multinodeDeploymentType,
		serviceName, deployerOverride, ownership, nativeSidecar, nil, containerGPUs, environment,
	)
	if err != nil {
		return nil, nil, err
	}
	return pod, environment.capture(pod), nil
}

func generatePodSpecForComponent(
	component *v1beta1.DynamoComponentDeploymentSharedSpec,
	backendFramework BackendFramework,
	secretsRetriever SecretsRetriever,
	dynamoDeployment *v1beta1.DynamoGraphDeployment,
	role Role,
	numberOfNodes int32,
	operatorConfig *configv1alpha1.OperatorConfiguration,
	multinodeDeploymentType commonconsts.MultinodeDeploymentType,
	serviceName string,
	deployerOverride MultinodeDeployer,
	roleLaunchOwnership roleLaunchOwnership,
	nativeSidecar bool,
	groveClusterTopologyDomains []v1beta1.TopologyDomain,
	containerGPUs ContainerGPUCount,
	environment *podEnvironment,
) (*corev1.PodSpec, error) {
	if component == nil {
		return nil, fmt.Errorf("component is nil")
	}
	if dynamoDeployment == nil {
		return nil, fmt.Errorf("dynamoDeployment is nil")
	}
	component = component.DeepCopy()
	if shouldApplyKvTransferPolicyToWorkerComponent(component, dynamoDeployment) {
		environment.ownKVTransferPolicy(component, nativeSidecar, KVTransferPolicyEnvironment(dynamoDeployment.Spec.Experimental.KvTransferPolicy))
	}

	// Direct rendering prepares its template before applying graph defaults or features.
	if len(ComponentPodTemplates(component)) == 0 {
		component.PodTemplate = &corev1.PodTemplateSpec{}
	}
	applyDGDTemplateDefaults(component, dynamoDeployment, groveClusterTopologyDomains, nativeSidecar)
	plannerName, retune, err := planner.ResolveRetuneConfiguration(dynamoDeployment)
	if err != nil {
		return nil, err
	}
	if retune != nil && (component.ComponentName == plannerName || component.ComponentName == retune.FrontendComponentName) {
		// Direct rendering owns the same explicit preparation as the child-DCD path.
		for _, template := range ComponentPodTemplates(component) {
			main := GetMainContainerFromPodSpec(&template.Spec)
			if main == nil {
				template.Spec.Containers = append([]corev1.Container{{Name: commonconsts.MainContainerName}}, template.Spec.Containers...)
				main = &template.Spec.Containers[0]
			}
			if err := retune.Apply(component, dynamoDeployment.Name, &template.Spec, main); err != nil {
				return nil, err
			}
		}
	}
	if operatorConfig == nil {
		operatorConfig = &configv1alpha1.OperatorConfiguration{}
	}

	// Only generated TRT-LLM MPI volumes select the graph's owned key.
	mpiSSHSecretName := ""
	if backendFramework == BackendFrameworkTRTLLM && numberOfNodes > 1 && !nativeSidecar && dynamoDeployment.UID != "" && compatibility.TRTLLMPerDGDMPISSHKey.Enabled(dynamoDeployment.Annotations) {
		mpiSSHSecretName = MPISSHSecretName(dynamoDeployment.UID)
	}
	podSpec, err := generateBasePodSpec(component, backendFramework, secretsRetriever, dynamoDeployment.Name, dynamoDeployment.Namespace, role, numberOfNodes, operatorConfig, multinodeDeploymentType, serviceName, deployerOverride, roleLaunchOwnership, nativeSidecar, containerGPUs, environment, mpiSSHSecretName)
	if err != nil {
		return nil, err
	}
	return podSpec, nil
}

// RoleMainContainer is the main container prepared for one engine Pod role.
type RoleMainContainer struct {
	Role      Role
	Container corev1.Container
}

// Limit admission's MPI hostname allocation; this does not bound the general multinode API.
const maxRestoreLaunchMPIHosts = 1024

// PrepareDGDComponentMainContainers prepares each engine role's main container as its workload provider renders it.
// ctx, reader, dgd, component, and operatorConfig must be non-nil.
func PrepareDGDComponentMainContainers(
	ctx context.Context,
	reader ctrlclient.Reader,
	dgd *v1beta1.DynamoGraphDeployment,
	component *v1beta1.DynamoComponentDeploymentSharedSpec,
	operatorConfig *configv1alpha1.OperatorConfiguration,
	multinodeDeploymentType commonconsts.MultinodeDeploymentType,
) ([]RoleMainContainer, error) {
	grove := multinodeDeploymentType == commonconsts.MultinodeDeploymentTypeGrove

	// Match Grove's origin-gated inheritance and the graph-wide backend used by generated DCDs.
	explicitBackend := dgd.Spec.BackendFramework
	if !grove || compatibility.GraphWideBackendInheritance.Enabled(dgd.Annotations) {
		graphBackend, err := BackendFrameworkForGeneratedDCDs(dgd)
		if err != nil {
			return nil, err
		}
		explicitBackend = graphBackend
	}
	backendFramework, err := DetermineBackendFrameworkForComponent(component, explicitBackend)
	if err != nil {
		return nil, fmt.Errorf("failed to determine backend framework for component %s: %w", component.ComponentName, err)
	}
	numberOfNodes := component.GetNumberOfNodes()
	interPodGMSMultinode := grove && component.IsInterPodGMSEnabled() && numberOfNodes > 1

	// Non-Grove providers apply DGD defaults once, before selecting a role.
	source := component
	if !grove {
		source, err = normalizeDGDComponent(dgd, component.ComponentName, component, nil, nil, RollingUpdateContext{})
		if err != nil {
			return nil, fmt.Errorf("failed to normalize component %s: %w", component.ComponentName, err)
		}
	}

	// Two nodes already yield every role, so a large nodeCount does not expand one entry per rank.
	// Engine roles only: inter-pod GMS weight servers have no engine launch.
	var prepared []RoleMainContainer
	var errs []error
	for _, serviceRole := range expandRolesForComponent(component.ComponentName, component.Replicas, min(numberOfNodes, 2), component) {
		role := serviceRole.Role
		if role == RoleGMS || slices.ContainsFunc(prepared, func(p RoleMainContainer) bool { return p.Role == role }) {
			continue
		}

		var effective *v1beta1.DynamoComponentDeploymentSharedSpec
		var ownership roleLaunchOwnership
		var nativeSidecar bool
		if grove {
			effective, ownership, nativeSidecar, err = lowerGroveComponentForRole(source, dgd, role)
		} else {
			effective, ownership, nativeSidecar, err = lowerComponentForRole(source, role)
		}
		if err != nil {
			errs = append(errs, fmt.Errorf("failed to resolve component for role %s: %w", role, err))
			continue
		}

		// Operator-owned MPI leaders allocate one hostname per node before their shell launch can be checked.
		if backendFramework == BackendFrameworkTRTLLM && role == RoleLeader && !nativeSidecar &&
			ownership == roleLaunchOwnedByOperator && numberOfNodes > maxRestoreLaunchMPIHosts {
			errs = append(errs, fmt.Errorf("restore launch rendering supports at most %d MPI hosts for an operator-managed multinode TensorRT-LLM leader", maxRestoreLaunchMPIHosts))
			continue
		}

		// Resolve GPUs from the role's template before Grove applies DGD defaults.
		gpuSource := effective.DeepCopy()
		containerGPUs := sync.OnceValues(func() (int64, error) {
			return ResolveContainerGPUs(ctx, reader, dgd.Namespace, gpuSource)
		})
		if grove {
			applyDGDTemplateDefaults(effective, dgd, nil, nativeSidecar)
		}

		// Grove renders multinode inter-pod GMS engines with a rank-aware deployer.
		var deployer MultinodeDeployer
		if interPodGMSMultinode {
			deployer = &GroveMultinodeDeployer{IsInterPodGMS: true, Rank: serviceRole.Rank}
		}

		// Retain the same environment sources and policy bindings as the workload renderer.
		annotations := dgd.Annotations
		if !grove {
			annotations = GetPodTemplateAnnotations(effective)
		}
		environment := newPodEnvironment(annotations, dgd.Spec.Env)
		if shouldApplyKvTransferPolicyToWorkerComponent(effective, dgd) {
			environment.ownKVTransferPolicy(effective, nativeSidecar, KVTransferPolicyEnvironment(dgd.Spec.Experimental.KvTransferPolicy))
		}

		main, err := prepareMainContainer(
			effective,
			backendFramework,
			dgd.Name,
			dgd.Namespace,
			role,
			numberOfNodes,
			operatorConfig,
			multinodeDeploymentType,
			component.ComponentName,
			deployer,
			ComponentDefaultsFactory(string(effective.ComponentType)),
			ownership,
			nativeSidecar,
			containerGPUs,
			environment,
			MPISSHSecretName(dgd.UID),
		)
		if err != nil {
			errs = append(errs, fmt.Errorf("failed to prepare main container for role %s: %w", role, err))
			continue
		}

		// Complete environment-dependent backend preparation before accepting this role.
		pod := &corev1.PodSpec{Containers: []corev1.Container{main.container}}
		if err := FinalizePodEnvironment(pod, environment.capture(pod), backendFramework, annotations, combinedRuntimeEngineContainerNames(effective, nativeSidecar), containerGPUs); err != nil {
			errs = append(errs, fmt.Errorf("failed to prepare main container for role %s: %w", role, err))
			continue
		}
		prepared = append(prepared, RoleMainContainer{Role: role, Container: pod.Containers[0]})
	}
	return prepared, errors.Join(errs...)
}

// ResolveContainerGPUs returns the GPU count requested by the main container,
// whether expressed as scalar resources or DRA ResourceClaims.
func ResolveContainerGPUs(
	ctx context.Context,
	reader ctrlclient.Reader,
	namespace string,
	component *v1beta1.DynamoComponentDeploymentSharedSpec,
) (int64, error) {
	if component == nil {
		return 0, fmt.Errorf("component is nil")
	}

	podSpec := &corev1.PodSpec{}
	if component.PodTemplate != nil {
		podSpec = &component.PodTemplate.Spec
	}
	gpuCount, err := dra.ResolveGPUCount(
		ctx,
		reader,
		namespace,
		podSpec,
		GetMainContainerResources(component),
	)
	if err != nil {
		return 0, err
	}
	return int64(gpuCount), nil
}

// applyLegacyGeneralEnvironment retains the legacy graph-to-container flattening.
// component must not be nil. Semantic origins keep these layers separate.
func applyLegacyGeneralEnvironment(component *v1beta1.DynamoComponentDeploymentSharedSpec, general []corev1.EnvVar) {
	for _, podTemplate := range EnsureComponentPodTemplates(component) {
		main := ensureMainContainer(podTemplate)
		main.Env = mergeEnvsLegacy(general, main.Env)
		for i := range podTemplate.Spec.InitContainers {
			runtime := &podTemplate.Spec.InitContainers[i]
			if runtime.Name == commonconsts.RuntimeContainerName {
				runtime.Env = mergeEnvsLegacy(general, runtime.Env)
			}
		}
	}
}

func applyDGDTemplateDefaults(
	component *v1beta1.DynamoComponentDeploymentSharedSpec,
	dynamoDeployment *v1beta1.DynamoGraphDeployment,
	groveClusterTopologyDomains []v1beta1.TopologyDomain,
	sidecarMode bool,
) {
	if component == nil || dynamoDeployment == nil {
		return
	}
	if len(dynamoDeployment.Spec.Env) > 0 && !compatibility.OrderedEnvironmentVariables.Enabled(dynamoDeployment.Annotations) {
		applyLegacyGeneralEnvironment(component, dynamoDeployment.Spec.Env)
	}

	// Bake KV transfer policy env vars and topology projection into worker pod
	// templates so they survive DGD -> DCD materialization (the DCD controller
	// lacks the parent DGD). Workers publish these in their MDC so the router
	// reads policy per-worker.
	if shouldApplyKvTransferPolicyToWorkerComponent(component, dynamoDeployment) {
		applyKvTransferPolicyToWorkerComponent(component, dynamoDeployment.Spec.Experimental.KvTransferPolicy, groveClusterTopologyDomains, sidecarMode, dynamoDeployment.Annotations)
	}

	propagateDGDSpecMetadata(dynamoDeployment, component)
	propagateDGDAnnotations(dynamoDeployment.GetAnnotations(), component)
}

// EffectiveDGDComponentTemplates applies graph defaults for input consumers and
// leaves the stored DGD unchanged. Semantic general/container source lists remain
// separate: final operator bindings are only available in Pod rendering.
func EffectiveDGDComponentTemplates(dgd *v1beta1.DynamoGraphDeployment, component *v1beta1.DynamoComponentDeploymentSharedSpec) ([]*corev1.PodTemplateSpec, error) {
	var alpha v1alpha1.DynamoGraphDeployment
	if err := alpha.ConvertFrom(dgd); err != nil {
		return nil, fmt.Errorf("read preserved DGD service settings: %w", err)
	}
	effective := component.DeepCopy()
	applyDGDTemplateDefaults(effective, dgd, nil, GetComponentDynamoSidecar(effective) != nil)
	if compatibility.OrderedEnvironmentVariables.Enabled(dgd.Annotations) {
		// Runtime defaults exist even when the author omitted the main container.
		for _, template := range EnsureComponentPodTemplates(effective) {
			ensureMainContainer(template)
		}
	}
	return ComponentPodTemplates(effective), nil
}

func shouldApplyKvTransferPolicyToWorkerComponent(
	component *v1beta1.DynamoComponentDeploymentSharedSpec,
	dynamoDeployment *v1beta1.DynamoGraphDeployment,
) bool {
	return component != nil &&
		dynamoDeployment != nil &&
		dynamoDeployment.Spec.Experimental != nil &&
		dynamoDeployment.Spec.Experimental.KvTransferPolicy != nil &&
		(dynamoDeployment.Spec.Experimental.KvTransferPolicy.LabelKey != "" ||
			dynamoDeployment.Spec.Experimental.KvTransferPolicy.ClusterTopologyName != "") &&
		IsWorkerComponent(string(component.ComponentType))
}

func applyKvTransferPolicyToWorkerComponent(
	component *v1beta1.DynamoComponentDeploymentSharedSpec,
	kvt *v1beta1.KvTransferPolicy,
	groveClusterTopologyDomains []v1beta1.TopologyDomain,
	sidecarMode bool,
	annotations map[string]string,
) {
	if component == nil || kvt == nil {
		return
	}
	for _, podTemplate := range EnsureComponentPodTemplates(component) {
		// The runtime publishes routing topology; the engine does not consume this projection.
		runtime := ensureMainContainer(podTemplate)
		if sidecar := findRuntimeInitContainer(&podTemplate.Spec); sidecar != nil {
			runtime = sidecar
		}
		if sidecarMode && runtime.Name != commonconsts.RuntimeContainerName {
			continue
		}
		if !compatibility.OrderedEnvironmentVariables.Enabled(annotations) {
			runtime.Env = mergeEnvsLegacy(KVTransferPolicyEnvironment(kvt), removeWorkerKvTransferPolicyEnvVars(runtime.Env))
		}
		runtime.VolumeMounts = appendTopologyLabelVolumeMount(runtime.VolumeMounts, TopologyLabelVolumeMount())
		podTemplate.Spec.Volumes = appendTopologyLabelVolume(podTemplate.Spec.Volumes, TopologyLabelVolume(kvt, groveClusterTopologyDomains))
	}
}

// compileWorkerKVTransferPolicyEnvironment snapshots graph-owned runtime values
// into persisted child templates without changing in-memory normalized sources.
func compileWorkerKVTransferPolicyEnvironment(component *v1beta1.DynamoComponentDeploymentSharedSpec, policy *v1beta1.KvTransferPolicy, annotations map[string]string) {
	native := GetComponentDynamoSidecar(component) != nil
	for _, template := range ComponentPodTemplates(component) {
		runtime := findRuntimeInitContainer(&template.Spec)
		if runtime == nil && !native {
			runtime = ensureMainContainer(template)
		}
		if runtime != nil {
			runtime.Env = MergeEnvsForOrigin(annotations, KVTransferPolicyEnvironment(policy), removeWorkerKvTransferPolicyEnvVars(runtime.Env))
		}
	}
}

func applyKvTransferPolicyTopologyAnnotations(annotations map[string]string, kvt *v1beta1.KvTransferPolicy) {
	if annotations == nil {
		return
	}
	for _, annotationKey := range commonconsts.KubeTopologySourceAnnotationKeys() {
		delete(annotations, annotationKey)
	}
	if kvt == nil {
		return
	}
	if kvt.LabelKey != "" {
		annotations[commonconsts.KubeAnnotationTopologyLabelKey] = kvt.LabelKey
	}
	if kvt.ClusterTopologyName != "" {
		annotations[commonconsts.KubeAnnotationTopologyClusterTopologyName] = kvt.ClusterTopologyName
	}
}

// ApplyDGDComponentTopologyAnnotations returns workload annotations with the
// topology source derived from the graph's KV-transfer policy. User-supplied
// topology source annotations are removed so every workload provider observes
// the same controller-owned policy.
func ApplyDGDComponentTopologyAnnotations(
	annotations map[string]string,
	dgd *v1beta1.DynamoGraphDeployment,
	component *v1beta1.DynamoComponentDeploymentSharedSpec,
) map[string]string {
	result := maps.Clone(annotations)
	if result == nil {
		result = map[string]string{}
	}
	for _, annotationKey := range commonconsts.KubeTopologySourceAnnotationKeys() {
		delete(result, annotationKey)
	}
	if dgd != nil && shouldApplyKvTransferPolicyToWorkerComponent(component, dgd) {
		applyKvTransferPolicyTopologyAnnotations(result, dgd.Spec.Experimental.KvTransferPolicy)
	}
	return result
}

// KVTransferPolicyEnvironment returns the runtime bindings compiled from a graph
// policy. kvt must not be nil; optional settings remain absent when unset.
func KVTransferPolicyEnvironment(kvt *v1beta1.KvTransferPolicy) []corev1.EnvVar {
	enforcement := string(kvt.Enforcement)
	if enforcement == "" {
		enforcement = string(v1beta1.KvTransferEnforcementRequired)
	}
	policyEnvs := []corev1.EnvVar{
		{Name: commonconsts.EnvKvTransferDomain, Value: string(kvt.Domain)},
		{Name: commonconsts.EnvKvTransferEnforcement, Value: enforcement},
		{Name: commonconsts.EnvTopologyEnabled, Value: "true"},
		{Name: commonconsts.EnvTopologyMountPath, Value: topologyMountPath},
	}
	if kvt.PreferredWeight != nil {
		policyEnvs = append(policyEnvs, corev1.EnvVar{
			Name:  commonconsts.EnvKvTransferPreferredWeight,
			Value: strconv.FormatFloat(float64(*kvt.PreferredWeight), 'f', -1, 32),
		})
	}
	return policyEnvs
}

func removeWorkerKvTransferPolicyEnvVars(envs []corev1.EnvVar) []corev1.EnvVar {
	if len(envs) == 0 {
		return envs
	}
	filtered := make([]corev1.EnvVar, 0, len(envs))
	for _, env := range envs {
		if slices.Contains(workerKvTransferPolicyEnvNames, env.Name) {
			continue
		}
		filtered = append(filtered, env)
	}
	return filtered
}

var workerKvTransferPolicyEnvNames = []string{
	commonconsts.EnvKvTransferDomain,
	commonconsts.EnvKvTransferEnforcement,
	commonconsts.EnvKvTransferPreferredWeight,
	commonconsts.EnvTopologyEnabled,
	commonconsts.EnvTopologyMountPath,
}

func appendTopologyLabelVolumeMount(mounts []corev1.VolumeMount, mount corev1.VolumeMount) []corev1.VolumeMount {
	filtered := make([]corev1.VolumeMount, 0, len(mounts)+1)
	for _, existing := range mounts {
		if existing.Name == mount.Name || existing.MountPath == mount.MountPath {
			continue
		}
		filtered = append(filtered, existing)
	}
	return append(filtered, mount)
}

func appendTopologyLabelVolume(volumes []corev1.Volume, vol corev1.Volume) []corev1.Volume {
	filtered := make([]corev1.Volume, 0, len(volumes)+1)
	for _, v := range volumes {
		if v.Name == vol.Name {
			continue
		}
		filtered = append(filtered, v)
	}
	return append(filtered, vol)
}

// dgdPropagatedAnnotationKeys lists DGD metadata annotations that supply
// component defaults for both the DCD/controller and Grove paths.
var dgdPropagatedAnnotationKeys = []string{
	commonconsts.KubeAnnotationEnableMetrics,
	commonconsts.KubeAnnotationDynamoDiscoveryBackend,
	commonconsts.KubeAnnotationDynamoKubeDiscoveryMode,
	commonconsts.KubeAnnotationVLLMDistributedExecutorBackend,
}

// propagateDGDAnnotations copies DGD-level annotations into the component so
// downstream logic can read them uniformly. Component annotations override
// defaults, while the immutable DGD origin remains controller-authoritative.
func propagateDGDAnnotations(dgdAnnotations map[string]string, component *v1beta1.DynamoComponentDeploymentSharedSpec) {
	for _, podTemplate := range EnsureComponentPodTemplates(component) {
		// Replace any component value with the authoritative DGD origin, including absence.
		delete(podTemplate.Annotations, commonconsts.KubeAnnotationDynamoOperatorOriginVersion)
		if origin, exists := dgdAnnotations[commonconsts.KubeAnnotationDynamoOperatorOriginVersion]; exists {
			podTemplate.Annotations[commonconsts.KubeAnnotationDynamoOperatorOriginVersion] = origin
		}
		for _, key := range dgdPropagatedAnnotationKeys {
			if val, exists := dgdAnnotations[key]; exists {
				if _, serviceHas := podTemplate.Annotations[key]; !serviceHas {
					podTemplate.Annotations[key] = val
				}
			}
		}
	}
}

// propagateDGDSpecMetadata materializes graph and preserved v1alpha1 service
// metadata into every selected PodTemplate with explicit template metadata
// taking precedence.
func propagateDGDSpecMetadata(dgd *v1beta1.DynamoGraphDeployment, component *v1beta1.DynamoComponentDeploymentSharedSpec) {
	// Recover service metadata stored only in the alpha compatibility payload.
	var serviceAnnotations, serviceLabels map[string]string
	if alphaComponent := getDGDAlphaComponent(dgd, component.ComponentName); alphaComponent != nil {
		serviceAnnotations = alphaComponent.Annotations
		serviceLabels = alphaComponent.Labels
	}

	// Compose graph < alpha service < explicit pod-template precedence.
	annotations := mergeLowPriorityMetadata(maps.Clone(serviceAnnotations), dgd.Spec.Annotations)
	labels := mergeLowPriorityMetadata(maps.Clone(serviceLabels), dgd.Spec.Labels)
	for _, podTemplate := range EnsureComponentPodTemplates(component) {
		podTemplate.Annotations = mergeLowPriorityMetadata(podTemplate.Annotations, annotations)
		podTemplate.Labels = mergeLowPriorityMetadata(podTemplate.Labels, labels)
	}
}

// EnsureComponentPodTemplates returns the authored complete template sources
// and allocates the legacy global source only when none exists.
func EnsureComponentPodTemplates(component *v1beta1.DynamoComponentDeploymentSharedSpec) []*corev1.PodTemplateSpec {
	templates := ComponentPodTemplates(component)
	if len(templates) > 0 {
		for _, podTemplate := range templates {
			if podTemplate.Labels == nil {
				podTemplate.Labels = map[string]string{}
			}
			if podTemplate.Annotations == nil {
				podTemplate.Annotations = map[string]string{}
			}
		}
		return templates
	}
	return []*corev1.PodTemplateSpec{ensurePodTemplate(component)}
}

// cliqueParams groups the context needed to build a single PodClique template
// from a ServiceRole. All fields come from the enclosing Grove render
// loop iteration and are read-only.
type cliqueParams struct {
	ctx                         context.Context
	reader                      ctrlclient.Reader
	r                           ServiceRole
	component                   *v1beta1.DynamoComponentDeploymentSharedSpec
	backendFramework            BackendFramework
	secretsRetriever            SecretsRetriever
	dynamoDeployment            *v1beta1.DynamoGraphDeployment
	numberOfNodes               int32
	operatorConfig              *configv1alpha1.OperatorConfiguration
	runtimeConfig               *controller_common.RuntimeConfig
	componentName               string
	checkpointInfo              *checkpoint.CheckpointInfo
	isMultinode                 bool
	usesPCSG                    bool
	isInterPodGMS               bool
	isInterPodFailover          bool
	discoveryBackend            configv1alpha1.DiscoveryBackend
	discoveryContext            DiscoveryContext
	restartState                *RestartState
	existingRestartAnnotations  map[string]string
	validatedQueueName          string
	groveClusterTopologyDomains []v1beta1.TopologyDomain
	containerGPUs               ContainerGPUCount
}

// lowerGroveComponentForRole selects a Grove role's component; DGD metadata annotations take precedence over spec.annotations.
// component and dgd must not be nil. The returned component is an independent copy.
func lowerGroveComponentForRole(
	component *v1beta1.DynamoComponentDeploymentSharedSpec,
	dgd *v1beta1.DynamoGraphDeployment,
	role Role,
) (*v1beta1.DynamoComponentDeploymentSharedSpec, roleLaunchOwnership, bool, error) {
	effective, ownership, nativeSidecar, err := lowerComponentForRole(component, role)
	if err != nil {
		return nil, ownership, nativeSidecar, err
	}
	propagateDGDAnnotations(dgd.GetAnnotations(), effective)
	return effective, ownership, nativeSidecar, nil
}

// buildCliqueForRole generates a single PodCliqueTemplateSpec for the given role,
// injecting labels, annotations, checkpoint config, and scheduler settings.
func buildCliqueForRole(p cliqueParams) (*grovev1alpha1.PodCliqueTemplateSpec, error) {
	templateRole := p.r.Role
	if templateRole == RoleGMS && HasRolePodTemplates(p.component) {
		templateRole = RoleWorker
		if p.r.Rank == 0 {
			templateRole = RoleLeader
		}
	}
	effectiveComponent, roleLaunchOwnership, nativeSidecar, err := lowerGroveComponentForRole(p.component, p.dynamoDeployment, templateRole)
	if err != nil {
		return nil, fmt.Errorf("failed to resolve component for role %s: %w", p.r.Name, err)
	}
	p.component = effectiveComponent
	podTemplate := ensurePodTemplate(p.component)
	podTemplate.Labels[commonconsts.KubeLabelDynamoNamespace] = GetDynamoNamespace(p.dynamoDeployment, p.component)
	if p.discoveryBackend != "" {
		podTemplate.Annotations[commonconsts.KubeAnnotationDynamoDiscoveryBackend] = string(p.discoveryBackend)
	}
	containerGPUs := p.containerGPUs
	if containerGPUs == nil {
		containerGPUs = sync.OnceValues(func() (int64, error) {
			return ResolveContainerGPUs(p.ctx, p.reader, p.dynamoDeployment.Namespace, p.component)
		})
	}

	podSpec, err := generatePodSpecForRole(
		p.r, p.component, p.backendFramework, p.secretsRetriever,
		p.dynamoDeployment, p.numberOfNodes, p.operatorConfig, p.componentName,
		roleLaunchOwnership, nativeSidecar, p.groveClusterTopologyDomains, containerGPUs,
	)
	if err != nil {
		return nil, fmt.Errorf("failed to generate podSpec for role %s: %w", p.r.Name, err)
	}

	// Decorate the completed ordinary template through shared clique assembly.
	return buildCliqueFromTemplate(p, corev1.PodTemplateSpec{
		ObjectMeta: generatePodMetadata(p.component, p.dynamoDeployment, getDGDAlphaComponent(p.dynamoDeployment, p.componentName), p.componentName, p.discoveryContext),
		Spec:       *podSpec,
	})
}

// buildCliqueFromTemplate consumes a completed Pod template and its owned metadata.
//
//nolint:gocyclo
func buildCliqueFromTemplate(p cliqueParams, template corev1.PodTemplateSpec) (*grovev1alpha1.PodCliqueTemplateSpec, error) {
	// MinAvailable serves two purposes for Grove PCLQ:
	// 1. It defines the minimum number of pods that are guaranteed to be gang scheduled.
	// 2. It defines the minimum requirement of available pods in a PodClique. Violation of this threshold will result
	// in termination of the PodGang that it belongs to.
	minAvailable := int32(1)
	// A component without a scaling group owns the availability threshold on its PCLQ.
	if !p.usesPCSG {
		minAvailable = provideroverride.EffectiveGroveMinAvailable(p.component)
	}
	// pclqs that are part of a multi-node component set minAvailable to their
	// replica count. Plain multi-node needs every leader/worker rank ready for
	// collective operations. multi-node inter-pod GMS without failover creates
	// one replica per rank PCLQ, so this also evaluates to minAvailable=1.
	if p.isMultinode && (!p.isInterPodFailover || !p.component.IsInterPodGMSEnabled()) {
		minAvailable = p.r.Replicas
	}
	replicas := p.r.Replicas
	// if checkpoint is enabled and not ready, set replicas to 0
	// to prevent the engine clique from being scheduled
	if p.r.Role != RoleGMS &&
		p.checkpointInfo != nil &&
		p.checkpointInfo.Enabled &&
		p.checkpointInfo.StartupPolicy == v1alpha1.CheckpointStartupPolicyWaitForCheckpoint &&
		!p.checkpointInfo.Ready {
		replicas = 0
	}

	clique := &grovev1alpha1.PodCliqueTemplateSpec{
		Name: strings.ToLower(p.r.Name),
		Spec: grovev1alpha1.PodCliqueSpec{
			RoleName:     strings.ToLower(p.r.Name),
			Replicas:     replicas,
			MinAvailable: new(minAvailable),
			PodSpec:      template.Spec,
		},
	}

	if !p.usesPCSG {
		clique.TopologyConstraint = toGroveTopologyConstraint(
			p.component.TopologyConstraint,
			p.dynamoDeployment.Spec.TopologyConstraint,
		)
	}

	clique.Labels = template.Labels
	if p.isInterPodFailover && p.r.Role != RoleGMS {
		clique.Labels[commonconsts.KubeLabelDynamoFailoverEngineGroupMember] = commonconsts.KubeLabelValueTrue
	}
	// Strip discovery labels from RoleGMS pods. generatePodMetadata applies them
	// unconditionally to every role for container-mode Pod reflector filtering
	// (see #8067), but GMS weight-server pods run gpu_memory_service.cli.server
	// — not the dynamo runtime — and never register a DynamoWorkerMetadata CR.
	// Leaving the labels on them would make the Rust discovery daemon include
	// them in its reflector store for no purpose and wake its debounce loop on
	// every GMS restart/fast-kill event.
	if p.r.Role == RoleGMS {
		delete(clique.Labels, commonconsts.KubeLabelDynamoDiscoveryBackend)
		delete(clique.Labels, commonconsts.KubeLabelDynamoDiscoveryEnabled)
	}

	annotations := template.Annotations
	for _, annotationKey := range commonconsts.KubeTopologySourceAnnotationKeys() {
		delete(annotations, annotationKey)
	}
	if p.r.Role != RoleGMS && shouldApplyKvTransferPolicyToWorkerComponent(p.component, p.dynamoDeployment) {
		applyKvTransferPolicyTopologyAnnotations(annotations, p.dynamoDeployment.Spec.Experimental.KvTransferPolicy)
	}
	if p.r.Role != RoleGMS {
		if p.runtimeConfig.Gate.Enabled(features.Checkpoint) {
			if err := checkpoint.ApplyRestoreCandidateMetadata(annotations, p.checkpointInfo); err != nil {
				return nil, fmt.Errorf("failed to apply checkpoint candidate metadata for role %s: %w", p.r.Name, err)
			}
		}
	}
	annotations = applyRestartAnnotation(annotations, p.componentName, p.restartState, p.existingRestartAnnotations)
	clique.Annotations = annotations

	injectKaiSchedulerIfEnabled(clique, p.runtimeConfig, p.validatedQueueName, p.operatorConfig.Orchestrators.KaiScheduler.SchedulerName)
	injectVolcanoSchedulerIfEnabled(clique, p.runtimeConfig)
	return clique, nil
}

// applyRestartAnnotation adds the restart annotation to the map if needed,
// creating the map when it is nil.
func applyRestartAnnotation(annotations map[string]string, componentName string, restartState *RestartState, existingRestartAnnotations map[string]string) map[string]string {
	if restartState.ShouldAnnotateComponent(componentName) {
		if annotations == nil {
			annotations = make(map[string]string)
		}
		annotations[commonconsts.RestartAnnotation] = restartState.Timestamp
	} else if existingRestartAnnotations != nil {
		if existingTimestamp, ok := existingRestartAnnotations[componentName]; ok {
			if annotations == nil {
				annotations = make(map[string]string)
			}
			annotations[commonconsts.RestartAnnotation] = existingTimestamp
		}
	}
	return annotations
}

func resolveGroveClusterTopologyDomains(ctx context.Context, reader ctrlclient.Reader, kvt *v1beta1.KvTransferPolicy) ([]v1beta1.TopologyDomain, error) {
	if kvt == nil || kvt.ClusterTopologyName == "" {
		return nil, nil
	}
	if reader == nil {
		return nil, fmt.Errorf("spec.experimental.kvTransferPolicy.clusterTopologyName %q requires a Kubernetes client to read ClusterTopologyBinding", kvt.ClusterTopologyName)
	}

	ct := &grovev1alpha1.ClusterTopologyBinding{}
	if err := reader.Get(ctx, types.NamespacedName{Name: kvt.ClusterTopologyName}, ct); err != nil {
		if k8serrors.IsNotFound(err) {
			return nil, fmt.Errorf("spec.experimental.kvTransferPolicy.clusterTopologyName %q references a ClusterTopologyBinding resource that was not found", kvt.ClusterTopologyName)
		}
		return nil, fmt.Errorf("failed to read ClusterTopologyBinding %q for kvTransferPolicy: %w", kvt.ClusterTopologyName, err)
	}

	domains := topologyDomainsFromClusterTopology(ct)
	if !slices.Contains(domains, kvt.Domain) {
		return nil, fmt.Errorf("spec.experimental.kvTransferPolicy.domain %q does not exist in ClusterTopologyBinding %q; available domains: %v",
			kvt.Domain, kvt.ClusterTopologyName, domains)
	}
	return domains, nil
}

func topologyDomainsFromClusterTopology(ct *grovev1alpha1.ClusterTopologyBinding) []v1beta1.TopologyDomain {
	if ct == nil {
		return nil
	}
	domains := make([]v1beta1.TopologyDomain, 0, len(ct.Spec.Levels))
	for _, level := range ct.Spec.Levels {
		domains = append(domains, v1beta1.TopologyDomain(level.Domain))
	}
	return domains
}

func resolveGroveSchedulerQueue(
	ctx context.Context,
	annotations map[string]string,
	runtimeConfig *controller_common.RuntimeConfig,
) (string, error) {
	if runtimeConfig.Gate.Enabled(features.Grove) && runtimeConfig.Gate.Enabled(features.KaiScheduler) && runtimeConfig.Gate.Enabled(features.VolcanoScheduler) {
		return "", fmt.Errorf("kai-scheduler and volcano scheduler integrations cannot both be enabled for Grove")
	}
	if !runtimeConfig.Gate.Enabled(features.Grove) || !runtimeConfig.Gate.Enabled(features.KaiScheduler) {
		return "", nil
	}

	queueName, err := DetermineKaiSchedulerQueue(ctx, annotations)
	if err != nil {
		return "", fmt.Errorf("failed to determine kai-scheduler queue: %w", err)
	}
	return queueName, nil
}

// GenerateGrovePodCliqueSet reads the provider inputs needed to construct the
// desired PodCliqueSet. The predicate excludes components delegated to another
// controller while the complete DGD remains available for graph-wide settings.
func GenerateGrovePodCliqueSet(
	ctx context.Context,
	dynamoDeployment *v1beta1.DynamoGraphDeployment,
	isDelegated func(*v1beta1.DynamoComponentDeploymentSharedSpec) bool,
	operatorConfig *configv1alpha1.OperatorConfiguration,
	runtimeConfig *controller_common.RuntimeConfig,
	reader ctrlclient.Reader,
	secretsRetriever SecretsRetriever,
	restartState *RestartState,
	existingPodCliqueSet *grovev1alpha1.PodCliqueSet,
	workerHashSuffix bool,
	checkpointInfoByComponent map[string]*checkpoint.CheckpointInfo,
) (*grovev1alpha1.PodCliqueSet, error) {
	// Construct the common PCS envelope before rendering ordinary components.
	gangSet, err := newGrovePodCliqueSet(dynamoDeployment, operatorConfig, runtimeConfig, existingPodCliqueSet)
	if err != nil {
		return nil, err
	}
	gangSet.Name = PCSNameForDGD(dynamoDeployment, isDelegated)

	validatedQueueName, err := resolveGroveSchedulerQueue(ctx, dynamoDeployment.Annotations, runtimeConfig)
	if err != nil {
		return nil, err
	}

	discoveryBackend := controller_common.GetDiscoveryBackend(operatorConfig.Discovery.Backend, dynamoDeployment.Annotations)
	discoveryContext := NewDiscoveryContext(operatorConfig.Discovery.Backend, dynamoDeployment.Annotations)

	var groveClusterTopologyDomains []v1beta1.TopologyDomain
	if dynamoDeployment.Spec.Experimental != nil {
		var err error
		groveClusterTopologyDomains, err = resolveGroveClusterTopologyDomains(ctx, reader, dynamoDeployment.Spec.Experimental.KvTransferPolicy)
		if err != nil {
			return nil, err
		}
	}

	//nolint:prealloc
	var (
		scalingGroups          []grovev1alpha1.PodCliqueScalingGroupConfig
		resourceClaimTemplates []grovev1alpha1.ResourceClaimTemplateConfig
	)
	existingRestartAnnotations := groveRestartAnnotations(existingPodCliqueSet)
	workerHash := ""
	if workerHashSuffix {
		workerHash, err = ComputeDGDWorkersSpecHash(dynamoDeployment)
		if err != nil {
			return nil, fmt.Errorf("compute Grove worker hash suffix: %w", err)
		}
	}

	// New origins match DCD generation so a commandless component inherits the
	// sibling's engine; legacy origins keep per-component resolution.
	graphBackendFramework := dynamoDeployment.Spec.BackendFramework
	if compatibility.GraphWideBackendInheritance.Enabled(dynamoDeployment.Annotations) {
		graphBackendFramework, err = BackendFrameworkForGeneratedDCDs(dynamoDeployment)
		if err != nil {
			return nil, fmt.Errorf("failed to determine graph backend framework: %w", err)
		}
	}

	for i := range dynamoDeployment.Spec.Components {
		sourceComponent := &dynamoDeployment.Spec.Components[i]
		if isDelegatedComponent(sourceComponent, isDelegated) {
			continue
		}
		component := sourceComponent.DeepCopy()
		prepareGroveComponentForRendering(component, existingPodCliqueSet, workerHash)
		componentName := component.ComponentName
		backendFramework, err := DetermineBackendFrameworkForComponent(component, graphBackendFramework)
		if err != nil {
			return nil, fmt.Errorf("failed to determine backend framework for component %s: %w", componentName, err)
		}

		// Get checkpoint info for this component if available.
		var checkpointInfo *checkpoint.CheckpointInfo
		if checkpointInfoByComponent != nil {
			checkpointInfo = checkpointInfoByComponent[componentName]
		}
		numberOfNodes := component.GetNumberOfNodes()
		isMultinode := numberOfNodes > 1
		isInterPodGMS := component.IsInterPodGMSEnabled()
		isInterPodFailover := component.IsInterPodFailoverEnabled()
		usesPCSG := component.UsesPCSG()
		roles := expandRolesForComponent(componentName, component.Replicas, numberOfNodes, component)
		var cliqueNames []string
		var sharedContainerGPUs ContainerGPUCount
		if !HasRolePodTemplates(component) {
			sharedContainerGPUs = sync.OnceValues(func() (int64, error) {
				return ResolveContainerGPUs(ctx, reader, dynamoDeployment.Namespace, component)
			})
		}
		for _, r := range roles {
			clique, err := buildCliqueForRole(cliqueParams{
				ctx:                         ctx,
				reader:                      reader,
				r:                           r,
				component:                   component,
				backendFramework:            backendFramework,
				secretsRetriever:            secretsRetriever,
				dynamoDeployment:            dynamoDeployment,
				numberOfNodes:               numberOfNodes,
				operatorConfig:              operatorConfig,
				runtimeConfig:               runtimeConfig,
				componentName:               componentName,
				checkpointInfo:              checkpointInfo,
				isMultinode:                 isMultinode,
				usesPCSG:                    usesPCSG,
				isInterPodGMS:               isInterPodGMS,
				isInterPodFailover:          isInterPodFailover,
				discoveryBackend:            discoveryBackend,
				discoveryContext:            discoveryContext,
				restartState:                restartState,
				existingRestartAnnotations:  existingRestartAnnotations,
				validatedQueueName:          validatedQueueName,
				groveClusterTopologyDomains: groveClusterTopologyDomains,
				containerGPUs:               sharedContainerGPUs,
			})
			if err != nil {
				return nil, err
			}
			gangSet.Spec.Template.Cliques = append(gangSet.Spec.Template.Cliques, clique)
			cliqueNames = append(cliqueNames, strings.ToLower(r.Name))
		}

		applyCliqueStartupDependencies(gangSet, roles, backendFramework, numberOfNodes, isInterPodGMS)

		if isInterPodGMS {
			configs, err := gmsResourceClaimTemplateConfigs(componentName, GetGPUMemoryService(component), component, roles)
			if err != nil {
				return nil, fmt.Errorf("failed to build GMS ResourceClaimTemplate configs for component %s: %w", componentName, err)
			}
			resourceClaimTemplates = append(resourceClaimTemplates, configs...)
		}

		if usesPCSG {
			scalingGroups = append(scalingGroups, buildGroveScalingGroupConfig(
				componentName,
				component,
				dynamoDeployment.Spec.TopologyConstraint,
				roles,
				cliqueNames,
				checkpointInfo,
				isInterPodGMS,
			))
		}
	}

	gangSet.Spec.Template.PodCliqueScalingGroupConfigs = scalingGroups
	gangSet.Spec.Template.ResourceClaimTemplates = resourceClaimTemplates
	return gangSet, nil
}

func prepareGroveComponentForRendering(
	component *v1beta1.DynamoComponentDeploymentSharedSpec,
	existingPodCliqueSet *grovev1alpha1.PodCliqueSet,
	workerHash string,
) {
	componentType := string(component.ComponentType)
	if grovePodCliqueSetUsesLegacyWorkerSelector(existingPodCliqueSet, component.ComponentName, componentType) {
		component.ComponentType = v1beta1.ComponentTypeWorker
		for _, podTemplate := range EnsureComponentPodTemplates(component) {
			if _, ok := podTemplate.Labels[commonconsts.KubeLabelDynamoSubComponentType]; !ok {
				podTemplate.Labels[commonconsts.KubeLabelDynamoSubComponentType] = componentType
			}
		}
	}
	if workerHash != "" && IsWorkerComponent(string(component.ComponentType)) {
		for _, podTemplate := range EnsureComponentPodTemplates(component) {
			podTemplate.Labels[commonconsts.KubeLabelDynamoWorkerHash] = workerHash
		}
	}
}

func grovePodCliqueSetUsesLegacyWorkerSelector(
	pcs *grovev1alpha1.PodCliqueSet,
	componentName string,
	componentType string,
) bool {
	if pcs == nil || (componentType != commonconsts.ComponentTypePrefill && componentType != commonconsts.ComponentTypeDecode) {
		return false
	}
	for _, clique := range pcs.Spec.Template.Cliques {
		if clique == nil || clique.Labels[commonconsts.KubeLabelDynamoComponent] != componentName {
			continue
		}
		if clique.Labels[commonconsts.KubeLabelDynamoComponentType] != commonconsts.ComponentTypeWorker {
			continue
		}
		subComponentType := clique.Labels[commonconsts.KubeLabelDynamoSubComponentType]
		if subComponentType == "" || subComponentType == componentType {
			return true
		}
	}
	return false
}

func groveRestartAnnotations(pcs *grovev1alpha1.PodCliqueSet) map[string]string {
	restartAnnotations := make(map[string]string)
	if pcs == nil {
		return restartAnnotations
	}
	for _, clique := range pcs.Spec.Template.Cliques {
		if clique == nil {
			continue
		}
		timestamp, hasTimestamp := clique.Annotations[commonconsts.RestartAnnotation]
		componentName, hasComponent := clique.Labels[commonconsts.KubeLabelDynamoComponent]
		if hasTimestamp && hasComponent {
			restartAnnotations[componentName] = timestamp
		}
	}
	return restartAnnotations
}

// newGrovePodCliqueSet constructs the shared Grove envelope. The caller assigns
// the workload identity and fills its cliques. Inputs are not mutated.
// existingPCS may be nil on creation; other pointer inputs must be non-nil.
func newGrovePodCliqueSet(
	dynamoDeployment *v1beta1.DynamoGraphDeployment,
	operatorConfig *configv1alpha1.OperatorConfiguration,
	runtimeConfig *controller_common.RuntimeConfig,
	existingPCS *grovev1alpha1.PodCliqueSet,
) (*grovev1alpha1.PodCliqueSet, error) {
	// Build the shared Grove object before rendering its component cliques.
	gangSet := &grovev1alpha1.PodCliqueSet{}
	gangSet.Namespace = dynamoDeployment.Namespace
	gangSet.Labels = maps.Clone(dynamoDeployment.Spec.Labels)
	if gangSet.Labels == nil {
		gangSet.Labels = make(map[string]string)
	}
	gangSet.Labels[commonconsts.KubeLabelDynamoGraphDeploymentName] = dynamoDeployment.Name
	gangSet.Annotations = maps.Clone(dynamoDeployment.Spec.Annotations)
	// Volcano queue selection is consumed by Grove from the PodCliqueSet annotation.
	// KAI-Scheduler is injected later on each clique via schedulerName and queue label.
	injectVolcanoQueueAnnotation(gangSet, dynamoDeployment.Annotations, runtimeConfig)
	gangSet.Spec.Replicas = 1
	updateStrategy, err := ResolveGroveUpdateStrategy(dynamoDeployment, existingPCS)
	if err != nil {
		return nil, err
	}
	if updateStrategy != nil {
		gangSet.Spec.UpdateStrategy = &grovev1alpha1.PodCliqueSetUpdateStrategy{
			Type: *updateStrategy,
		}
	}
	gangSet.Spec.Template.HeadlessServiceConfig = &grovev1alpha1.HeadlessServiceConfig{
		PublishNotReadyAddresses: true,
	}
	gangSet.Spec.Template.StartupType = ptr.To(grovev1alpha1.CliqueStartupTypeAnyOrder)
	gangSet.Spec.Template.PriorityClassName = dynamoDeployment.Spec.PriorityClassName
	if operatorConfig.Orchestrators.Grove.TerminationDelay.Duration > 0 {
		gangSet.Spec.Template.TerminationDelay = &operatorConfig.Orchestrators.Grove.TerminationDelay
	}
	gangSet.Spec.Template.TopologyConstraint = specToGroveTopologyConstraint(dynamoDeployment.Spec.TopologyConstraint)

	return gangSet, nil
}

func buildGroveScalingGroupConfig(
	componentName string,
	component *v1beta1.DynamoComponentDeploymentSharedSpec,
	deploymentTopologyConstraint *v1beta1.SpecTopologyConstraint,
	roles []ServiceRole,
	cliqueNames []string,
	checkpointInfo *checkpoint.CheckpointInfo,
	isInterPodGMS bool,
) grovev1alpha1.PodCliqueScalingGroupConfig {
	replicas := component.Replicas
	minAvailable := new(provideroverride.EffectiveGroveMinAvailable(component))
	if shouldGateGroveScalingGroupReplicas(checkpointInfo) {
		replicas = new(int32(0))
	}
	pcsg := grovev1alpha1.PodCliqueScalingGroupConfig{
		Name:               strings.ToLower(componentName),
		CliqueNames:        cliqueNames,
		Replicas:           replicas,
		MinAvailable:       minAvailable,
		TopologyConstraint: toGroveTopologyConstraint(component.TopologyConstraint, deploymentTopologyConstraint),
	}
	if isInterPodGMS {
		pcsg.ResourceSharing = gmsResourceSharingEntries(componentName, roles)
	}
	return pcsg
}

func shouldGateGroveScalingGroupReplicas(checkpointInfo *checkpoint.CheckpointInfo) bool {
	return checkpointInfo != nil &&
		checkpointInfo.Enabled &&
		checkpointInfo.StartupPolicy == v1alpha1.CheckpointStartupPolicyWaitForCheckpoint &&
		!checkpointInfo.Ready
}

// generatePodSpecForRole builds the pod spec for a single role, handling GMS
// weight server pods and GMS engine pods differently from regular pods.
func generatePodSpecForRole(
	r ServiceRole,
	component *v1beta1.DynamoComponentDeploymentSharedSpec,
	backendFramework BackendFramework,
	secretsRetriever SecretsRetriever,
	dynamoDeployment *v1beta1.DynamoGraphDeployment,
	numberOfNodes int32,
	operatorConfig *configv1alpha1.OperatorConfiguration,
	serviceName string,
	roleLaunchOwnership roleLaunchOwnership,
	nativeSidecar bool,
	groveClusterTopologyDomains []v1beta1.TopologyDomain,
	containerGPUs ContainerGPUCount,
) (*corev1.PodSpec, error) {
	isInterPodGMS := component.IsInterPodGMSEnabled()
	environment := newPodEnvironment(dynamoDeployment.Annotations, dynamoDeployment.Spec.Env)

	if r.Role == RoleGMS {
		// GMS weight server: generate a base engine spec then transform it
		basePodSpec, err := generatePodSpecForComponent(
			component, backendFramework, secretsRetriever, dynamoDeployment,
			RoleMain, 1, operatorConfig,
			commonconsts.MultinodeDeploymentTypeGrove, serviceName, nil,
			roleLaunchOwnership, nativeSidecar, groveClusterTopologyDomains, containerGPUs, environment,
		)
		if err != nil {
			return nil, fmt.Errorf("failed to generate base podSpec for GMS: %w", err)
		}
		gpuCount, err := getGPUCount(GetMainContainerResources(component))
		if err != nil {
			return nil, fmt.Errorf("failed to get GPU count for GMS weight server: %w", err)
		}
		gmsPodSpec := gmsWeightServerPodSpec(basePodSpec, r.Rank, int(gpuCount), environment)
		if err := FinalizePodEnvironment(gmsPodSpec, environment.capture(gmsPodSpec), backendFramework, dynamoDeployment.Annotations, nil, containerGPUs); err != nil {
			return nil, err
		}
		return gmsPodSpec, nil
	}

	// Engine pod (or non-GMS pod): optionally use a rank-aware deployer for multinode inter-pod GMS
	var deployer MultinodeDeployer
	if isInterPodGMS && numberOfNodes > 1 {
		deployer = &GroveMultinodeDeployer{IsInterPodGMS: true, Rank: r.Rank}
	}

	podSpec, err := generatePodSpecForComponent(
		component, backendFramework, secretsRetriever, dynamoDeployment,
		r.Role, numberOfNodes, operatorConfig,
		commonconsts.MultinodeDeploymentTypeGrove, serviceName, deployer,
		roleLaunchOwnership, nativeSidecar, groveClusterTopologyDomains, containerGPUs, environment,
	)
	if err != nil {
		return nil, err
	}

	if isInterPodGMS {
		augmentEngineForGMS(podSpec, r.Rank, component.IsInterPodFailoverEnabled(), environment)
	}
	if err := FinalizePodEnvironment(podSpec, environment.capture(podSpec), backendFramework, dynamoDeployment.Annotations, combinedRuntimeEngineContainerNames(component, nativeSidecar), containerGPUs); err != nil {
		return nil, err
	}

	return podSpec, nil
}

// generatePodMetadata builds owned label and annotation maps from nonnil component and DGD inputs.
// alphaComponent may be nil when no converted alpha component is available.
func generatePodMetadata(
	component *v1beta1.DynamoComponentDeploymentSharedSpec,
	dynamoDeployment *v1beta1.DynamoGraphDeployment,
	alphaComponent *v1alpha1.DynamoComponentDeploymentSharedSpec,
	componentName string,
	discovery DiscoveryContext,
) metav1.ObjectMeta {
	labels := make(map[string]string)
	annotations := make(map[string]string)
	// Add base model label if modelRef is specified
	AddBaseModelLabel(labels, component.ModelRef)
	// Merge user-supplied labels first so they cannot overwrite checkpoint labels.
	setMetricsLabels(labels, dynamoDeployment)
	maps.Copy(labels, dynamoDeployment.Spec.Labels)
	maps.Copy(annotations, dynamoDeployment.Spec.Annotations)
	if alphaComponent != nil {
		maps.Copy(labels, alphaComponent.Labels)
		maps.Copy(annotations, alphaComponent.Annotations)
	}
	maps.Copy(labels, GetPodTemplateLabels(component))
	maps.Copy(annotations, GetPodTemplateAnnotations(component))
	// Apply system labels after user merge to prevent override
	labels[commonconsts.KubeLabelDynamoComponent] = componentName
	if component.ComponentType != "" {
		labels[commonconsts.KubeLabelDynamoComponentType] = string(component.ComponentType)
	}
	if dynamoDeployment.HasEPPComponent() && IsWorkerComponent(string(component.ComponentType)) {
		labels[commonconsts.KubeLabelDynamoComponentClass] = commonconsts.ComponentClassWorker
	}
	if alphaComponent != nil && alphaComponent.SubComponentType != "" {
		labels[commonconsts.KubeLabelDynamoSubComponentType] = alphaComponent.SubComponentType
	}
	labels[commonconsts.KubeLabelDynamoNamespace] = GetDynamoNamespace(dynamoDeployment, component)
	if workerHash := GetPodTemplateLabels(component)[commonconsts.KubeLabelDynamoWorkerHash]; workerHash != "" {
		labels[commonconsts.KubeLabelDynamoWorkerHash] = workerHash
	}
	// Discovery labels on pod template — needed for Pod reflector filtering in
	// container mode (see lib/runtime/src/discovery/kube/daemon.rs). Applied to
	// every role by default because any role may host the dynamo runtime — for
	// example, multinode vLLM workers in data-parallel hybrid-lb mode run their
	// own API server (see RoleWorker branch in injectDataParallelLaunchFlags).
	// Callers that render non-dynamo pods (specifically the RoleGMS weight
	// server, which runs gpu_memory_service.cli.server and never registers a
	// DynamoWorkerMetadata CR) are responsible for stripping these labels after
	// the fact — see buildCliqueForRole.
	if discovery.Backend == configv1alpha1.DiscoveryBackendKubernetes {
		labels[commonconsts.KubeLabelDynamoDiscoveryBackend] = commonconsts.DiscoveryBackendKubernetes
		labels[commonconsts.KubeLabelDynamoDiscoveryEnabled] = commonconsts.KubeLabelValueTrue
	}
	return grove.RenderPodMetadata(dynamoDeployment.Name, GetDCDResourceName(dynamoDeployment, componentName, ""), metav1.ObjectMeta{Labels: labels, Annotations: annotations})
}

func getDGDComponentAlphaLabels(dgd *v1beta1.DynamoGraphDeployment, componentName string) map[string]string {
	component := getDGDAlphaComponent(dgd, componentName)
	if component == nil {
		return nil
	}
	return component.Labels
}

func getDGDComponentAlphaAnnotations(dgd *v1beta1.DynamoGraphDeployment, componentName string) map[string]string {
	component := getDGDAlphaComponent(dgd, componentName)
	if component == nil {
		return nil
	}
	return component.Annotations
}

func getDGDAlphaComponent(dgd *v1beta1.DynamoGraphDeployment, componentName string) *v1alpha1.DynamoComponentDeploymentSharedSpec {
	alpha := getDGDAlpha(dgd)
	if alpha == nil {
		return nil
	}
	return alpha.Spec.Services[componentName]
}

// getDGDAlpha returns a read-only projection that may share data with dgd.
func getDGDAlpha(dgd *v1beta1.DynamoGraphDeployment) *v1alpha1.DynamoGraphDeployment {
	if dgd == nil {
		return nil
	}
	alpha := &v1alpha1.DynamoGraphDeployment{}
	if err := alpha.ConvertFrom(dgd); err != nil {
		return nil
	}
	return alpha
}

// GetDGDPreservedAlphaPVCs returns legacy v1alpha1 top-level PVC declarations
// preserved on a converted v1beta1 DynamoGraphDeployment.
func GetDGDPreservedAlphaPVCs(dgd *v1beta1.DynamoGraphDeployment) []v1alpha1.PVC {
	alpha := getDGDAlpha(dgd)
	if alpha == nil || len(alpha.Spec.PVCs) == 0 {
		return nil
	}
	return append([]v1alpha1.PVC(nil), alpha.Spec.PVCs...)
}

// DetectBackendFrameworkFromArgs detects the backend framework from the Dynamo
// launcher in command/args. Native engine commands such as vllm-rs are not
// detected: the resolved backend is persisted on the child DCD and hashed into
// the worker generation, so a new launcher heuristic would roll existing
// workloads (#17543). Native engines set backendFramework explicitly.
func DetectBackendFrameworkFromArgs(command []string, args []string) (BackendFramework, error) {
	// Combine command and args to search through all parts
	allParts := slices.Concat(command, args)
	fullCommand := strings.Join(allParts, " ")

	patterns := map[BackendFramework]*regexp.Regexp{
		BackendFrameworkVLLM:   regexp.MustCompile(`python[0-9.]*\s+[^|&;]*-m\s+[^|&;]*dynamo\.vllm[^|&;]*`),
		BackendFrameworkSGLang: regexp.MustCompile(`python[0-9.]*\s+[^|&;]*-m\s+[^|&;]*dynamo\.sglang[^|&;]*`),
		BackendFrameworkTRTLLM: regexp.MustCompile(`python[0-9.]*\s+[^|&;]*-m\s+[^|&;]*dynamo\.trtllm[^|&;]*`),
	}

	var detected []BackendFramework
	for framework, pattern := range patterns {
		if pattern.MatchString(fullCommand) {
			detected = append(detected, framework)
		}
	}

	if len(detected) == 0 {
		return BackendFrameworkNoop, nil
	}

	// Admission returns this error: keep the order stable and never echo the container command.
	if len(detected) > 1 {
		slices.Sort(detected)
		return "", fmt.Errorf("multiple backend frameworks detected from command: %v", detected)
	}

	return detected[0], nil
}

// determineBackendFramework is the core logic for hybrid backend framework detection
// Takes extracted parameters and applies the detection logic
func determineBackendFramework(
	componentType string,
	command []string,
	args []string,
	explicitBackendFramework string,
) (BackendFramework, error) {
	// Check if this is a worker component - if not, use noop backend
	if !IsWorkerComponent(componentType) {
		return BackendFrameworkNoop, nil
	}

	// Worker component - apply backend framework detection
	var detectedFramework BackendFramework
	var detectionError error

	// Try to detect from command/args
	if len(command) > 0 || len(args) > 0 {
		detected, err := DetectBackendFrameworkFromArgs(command, args)
		if err == nil {
			detectedFramework = detected
		} else {
			detectionError = err
		}
	}

	// Get explicit framework
	var explicitFramework BackendFramework
	if explicitBackendFramework != "" {
		explicitFramework = BackendFramework(explicitBackendFramework)
	}

	// Validate consistency if both detected and explicit exist
	if detectedFramework != "" && detectedFramework != BackendFrameworkNoop && explicitFramework != "" && detectedFramework != explicitFramework {
		return "", fmt.Errorf("backend framework mismatch: detected %q from command but explicitly configured as %q",
			detectedFramework, explicitFramework)
	}

	// Return in order of preference: detected > explicit > error
	if detectedFramework != "" && detectedFramework != BackendFrameworkNoop {
		return detectedFramework, nil
	}

	if explicitFramework != "" {
		return explicitFramework, nil
	}

	// If we couldn't detect and no explicit config, return error
	if detectionError != nil {
		return "", fmt.Errorf("could not determine backend framework: %w", detectionError)
	}

	// No command/args to detect from and no explicit config
	return BackendFrameworkNoop, nil
}

// DetermineBackendFrameworkForComponent inspects every complete authored
// PodTemplate source. Role-template mode may omit the component-level template,
// so backend detection must not depend on that legacy location. A nil component
// resolves to the noop backend.
func DetermineBackendFrameworkForComponent(
	component *v1beta1.DynamoComponentDeploymentSharedSpec,
	explicitBackendFramework string,
) (BackendFramework, error) {
	if component == nil {
		return BackendFrameworkNoop, nil
	}

	templates := ComponentPodTemplates(component)
	if len(templates) == 0 {
		return determineBackendFramework(string(component.ComponentType), nil, nil, explicitBackendFramework)
	}

	var selected BackendFramework
	for _, podTemplate := range templates {
		effective := component.DeepCopy()
		effective.PodTemplate = podTemplate
		effective.Roles = nil

		var command, args []string
		if main := GetMainContainer(effective); main != nil {
			command = main.Command
			args = main.Args
		}
		framework, err := determineBackendFramework(
			string(component.ComponentType),
			command,
			args,
			explicitBackendFramework,
		)
		if err != nil {
			return "", err
		}
		if framework == "" || framework == BackendFrameworkNoop {
			continue
		}
		if selected != "" && selected != framework {
			return "", fmt.Errorf("multiple backend frameworks detected across pod templates: %s and %s", selected, framework)
		}
		selected = framework
	}
	if selected != "" {
		return selected, nil
	}
	return determineBackendFramework(string(component.ComponentType), nil, nil, explicitBackendFramework)
}

// getBackendFrameworkFromComponent attempts to determine backend framework using hybrid approach:
// 1. Check if component is a worker - if not, return noop
// 2. For workers: try to detect from command/args, fall back to explicit config
// 3. Return error if worker has neither detection nor explicit config
// Also validates consistency between detected and explicit if both exist
func getBackendFrameworkFromComponent(
	component *v1beta1.DynamoComponentDeploymentSharedSpec,
	dynamoDeployment *v1beta1.DynamoGraphDeployment,
) (BackendFramework, error) {
	return DetermineBackendFrameworkForComponent(component, dynamoDeployment.Spec.BackendFramework)
}

// GetBackendFrameworkFromDynamoComponent determines backend framework for a DynamoComponentDeployment
func GetBackendFrameworkFromDynamoComponent(dynComponent *v1beta1.DynamoComponentDeployment) (BackendFramework, error) {
	return DetermineBackendFrameworkForComponent(
		&dynComponent.Spec.DynamoComponentDeploymentSharedSpec,
		dynComponent.Spec.BackendFramework,
	)
}

// DefaultCompilationCacheMountPoint returns the default mount point for compilation cache based on backend framework
func DefaultCompilationCacheMountPoint(backendFramework BackendFramework) string {
	switch backendFramework {
	case BackendFrameworkVLLM:
		return commonconsts.DefaultVLLMCacheMountPoint
	case BackendFrameworkSGLang, BackendFrameworkTRTLLM:
		// SGLang and TensorRT-LLM don't currently support compilation caches
		// Return empty string as these should not be used
		return ""
	default:
		// For unknown backends, don't assume compilation cache support
		return ""
	}
}
