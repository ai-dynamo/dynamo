/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package poolrelay

import (
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"slices"
	"strings"
	"time"
	"unicode"

	configv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/config/v1alpha1"
	configvalidation "github.com/ai-dynamo/dynamo/deploy/operator/api/config/validation"
	v1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1alpha1"
	v1beta1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	commonconsts "github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	commoncontroller "github.com/ai-dynamo/dynamo/deploy/operator/internal/controller_common"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/features"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/features/compatibility"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/multicluster"
	appsv1 "k8s.io/api/apps/v1"
	corev1 "k8s.io/api/core/v1"
	rbacv1 "k8s.io/api/rbac/v1"
	"k8s.io/apimachinery/pkg/api/equality"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/meta"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/intstr"
	"k8s.io/apimachinery/pkg/util/sets"
	"k8s.io/apimachinery/pkg/util/validation"
	"k8s.io/client-go/util/csaupgrade"
	"k8s.io/utils/ptr"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/controller/controllerutil"
	"sigs.k8s.io/controller-runtime/pkg/handler"
)

const (
	relayPort       = int32(5561)
	recoveryPort    = int32(5562)
	systemPort      = int32(8081)
	sourcesFilePath = "/var/run/dynamo-relay/sources/sources.json"
	mainContainer   = "main"
)

var errOwnershipConflict = errors.New("Relay resource ownership conflict")

// errGlobalDiscoveryNotConfigured holds a relay with spec.globalDiscovery until
// the operator has a Global Discovery URL.
var errGlobalDiscoveryNotConfigured = errors.New("the operator has no Global Discovery URL: " +
	"set the Helm value dynamo-operator.dynamo.globalDiscovery.url")

type reconciler struct {
	client.Client
	scheme         *runtime.Scheme
	defaultBackend configv1alpha1.DiscoveryBackend
	// clusterID is the operator's multiCluster.clusterId: the cluster ID of a Relay
	// that omits its clusterId, if set.
	clusterID string
	// globalDiscovery is the Global Discovery Service of relays with spec.globalDiscovery.
	globalDiscovery configv1alpha1.GlobalDiscoveryConfiguration
	// exports configures the pool's ServiceExports, which the controller maintains
	// when the multiClusterExport gate is on, and is nil otherwise.
	exports *exportSettings
}

// Setup registers the one-DGD Relay controller and its DGD dependency watch, and,
// when the multiClusterExport gate is on, the watches of the pool's exports.
func Setup(mgr ctrl.Manager, config *configv1alpha1.OperatorConfiguration, runtimeConfig *commoncontroller.RuntimeConfig) error {
	r := &reconciler{
		Client:          mgr.GetClient(),
		scheme:          mgr.GetScheme(),
		defaultBackend:  config.Discovery.Backend,
		clusterID:       config.MultiCluster.ClusterID,
		globalDiscovery: config.GlobalDiscovery,
	}
	controllerBuilder := ctrl.NewControllerManagedBy(mgr).
		For(&v1alpha1.DynamoPoolRelay{}).
		WithEventFilter(eventFilter(config, runtimeConfig)).
		Watches(&v1beta1.DynamoGraphDeployment{}, handler.EnqueueRequestsFromMapFunc(func(_ context.Context, object client.Object) []ctrl.Request {
			key := types.NamespacedName{Namespace: object.GetNamespace(), Name: object.GetName()}
			return []ctrl.Request{{NamespacedName: key}}
		})).
		Owns(&appsv1.Deployment{}).
		Owns(&corev1.Service{}).
		Owns(&corev1.ConfigMap{}).
		Owns(&corev1.ServiceAccount{}).
		Owns(&rbacv1.Role{}).
		Owns(&rbacv1.RoleBinding{})
	if runtimeConfig.Gate.Enabled(features.MultiClusterExport) {
		var err error
		if controllerBuilder, err = r.watchExports(mgr, controllerBuilder, config, runtimeConfig); err != nil {
			return err
		}
	}
	return controllerBuilder.Complete(r)
}

// +kubebuilder:rbac:groups=nvidia.com,resources=dynamopoolrelays,verbs=get;list;watch
// +kubebuilder:rbac:groups=nvidia.com,resources=dynamopoolrelays/status,verbs=get;update;patch
// +kubebuilder:rbac:groups=nvidia.com,resources=dynamopoolrelays/finalizers,verbs=update
// +kubebuilder:rbac:groups=nvidia.com,resources=dynamographdeployments,verbs=get;list;watch
// +kubebuilder:rbac:groups=nvidia.com,resources=dynamoworkermetadatas,verbs=get;list;watch;create;update;patch;delete
// +kubebuilder:rbac:groups=apps,resources=deployments,verbs=get;list;watch;create;patch;delete
// +kubebuilder:rbac:groups=core,resources=services,verbs=get;list;watch;create;update;delete
// +kubebuilder:rbac:groups=core,resources=configmaps;serviceaccounts,verbs=get;list;watch;create;update
// +kubebuilder:rbac:groups=rbac.authorization.k8s.io,resources=roles;rolebindings,verbs=get;list;watch;create;update

// Reconcile keeps one Relay Deployment and Service in step with its named DGD, and
// the pool's exports with them.
func (r *reconciler) Reconcile(ctx context.Context, request ctrl.Request) (ctrl.Result, error) {
	var relay v1alpha1.DynamoPoolRelay
	if err := r.Get(ctx, request.NamespacedName, &relay); err != nil {
		return ctrl.Result{}, client.IgnoreNotFound(err)
	}
	if !relay.DeletionTimestamp.IsZero() {
		return ctrl.Result{}, nil
	}

	// A missing or unsupported DGD must withdraw its discoverable listener.
	var dgd v1beta1.DynamoGraphDeployment
	if err := r.Get(ctx, request.NamespacedName, &dgd); err != nil {
		if !apierrors.IsNotFound(err) {
			return ctrl.Result{}, err
		}
		return r.withdraw(ctx, &relay, "DGDNotFound", "The named DGD does not exist")
	}
	if !dgd.DeletionTimestamp.IsZero() {
		return r.withdraw(ctx, &relay, "DGDTerminating", "The named DGD is terminating")
	}
	supported, err := supportsPodDiscovery(&dgd, r.defaultBackend)
	if err != nil {
		return ctrl.Result{}, fmt.Errorf("resolve DGD discovery settings: %w", err)
	}
	if !supported {
		return r.withdraw(ctx, &relay, "UnsupportedDiscovery", "The named DGD must use Kubernetes pod-mode discovery")
	}
	for _, component := range dgd.Spec.Components {
		if !component.GlobalDynamoNamespace {
			continue
		}
		if dynamo.IsWorkerComponent(string(component.ComponentType)) {
			return r.withdraw(ctx, &relay, "UnsupportedSourceScope", "The Relay source file cannot isolate a DGD in the shared global Dynamo namespace")
		}
		if component.ComponentType == v1beta1.ComponentTypeFrontend {
			return r.withdraw(ctx, &relay, "UnsupportedSourceScope", "The Relay cannot isolate frontend load in the shared global Dynamo namespace")
		}
	}
	namespaces := sourceNamespaces(&dgd)
	if len(namespaces) == 0 {
		return r.withdraw(ctx, &relay, "NoWorkers", "The named DGD has no worker components")
	}
	if slices.Contains(namespaces, v1beta1.ComputeDynamoNamespace(true, dgd.Namespace, dgd.Name)) {
		return r.withdraw(ctx, &relay, "UnsupportedSourceScope", "The Relay source file cannot isolate a DGD in the shared global Dynamo namespace")
	}

	// An invalid spec withdraws the Relay. Otherwise, a missing cluster ID, whose
	// resolution error says why, and then a missing Global Discovery URL hold it as it is.
	clusterID, _, clusterIDErr := r.resolveClusterID(ctx, &relay)
	if clusterIDErr != nil && !errors.Is(clusterIDErr, errNoClusterID) {
		return ctrl.Result{}, clusterIDErr
	}
	resources, desiredDeployment, err := render(&relay, clusterID, namespaces, r.globalDiscovery)
	if errors.Is(err, errNoClusterID) {
		return ctrl.Result{}, r.reportHeld(ctx, &relay, "ClusterIDUnavailable", clusterIDErr)
	}
	if errors.Is(err, errGlobalDiscoveryNotConfigured) {
		return ctrl.Result{}, r.reportHeld(ctx, &relay, "GlobalDiscoveryNotConfigured", err)
	}
	if err != nil {
		return r.withdraw(ctx, &relay, "InvalidConfiguration", err.Error())
	}
	result, err := r.publish(ctx, &relay, resources, desiredDeployment)
	if errors.Is(err, errOwnershipConflict) {
		// publish withdrew the Relay, and with it the pool's exports.
		return result, err
	}
	// The pool's exports follow the DGD whether or not the Relay's own resources
	// applied: a failure of one does not hold back the other.
	if err := errors.Join(err, r.reconcileExports(ctx, &relay, &dgd)); err != nil {
		// An error requeues the Relay with backoff, which replaces the result.
		return ctrl.Result{}, err
	}
	return result, nil
}

// publish applies the Relay's resources and Deployment, and reports the
// Deployment's progress in the Relay's status. A resource that another owner
// controls withdraws the Relay, with an error that wraps errOwnershipConflict.
func (r *reconciler) publish(
	ctx context.Context,
	relay *v1alpha1.DynamoPoolRelay,
	resources []client.Object,
	desiredDeployment *appsv1.Deployment,
) (ctrl.Result, error) {
	for _, resource := range resources {
		if err := r.apply(ctx, relay, resource); err != nil {
			return r.reportWriteFailure(ctx, relay, err)
		}
	}
	deployment, err := r.applyDeployment(ctx, relay, desiredDeployment)
	if err != nil {
		return r.reportWriteFailure(ctx, relay, err)
	}

	// Deployment status is listener availability, never model or KV readiness.
	available := deployment.Status.AvailableReplicas
	desired := ptr.Deref(relay.Spec.Replicas, 2)
	ready := deployment.Status.ObservedGeneration >= deployment.Generation &&
		deployment.Status.UpdatedReplicas == desired &&
		deployment.Status.Replicas == desired && available == desired
	reason, message := "DeploymentProgressing", "Waiting for Relay listeners"
	if ready {
		reason, message = "ListenerAvailable", "All requested Relay listeners are available"
	}
	if err := r.setStatus(ctx, relay, ready, reason, message, multicluster.PoolRelayServiceName(relay.Name), available, true); err != nil {
		return ctrl.Result{}, err
	}
	if !ready {
		return ctrl.Result{RequeueAfter: 15 * time.Second}, nil
	}
	return ctrl.Result{}, nil
}

func supportsPodDiscovery(dgd *v1beta1.DynamoGraphDeployment, defaultBackend configv1alpha1.DiscoveryBackend) (bool, error) {
	// Grove uses the DGD's own backend. Component PodTemplates can override
	// graph defaults, so inspect the templates after normal DGD propagation.
	if commoncontroller.GetDiscoveryBackend(defaultBackend, dgd.Annotations) != configv1alpha1.DiscoveryBackendKubernetes {
		return false, nil
	}
	for i := range dgd.Spec.Components {
		component := &dgd.Spec.Components[i]
		if !dynamo.IsWorkerComponent(string(component.ComponentType)) && component.ComponentType != v1beta1.ComponentTypeFrontend {
			continue
		}
		templates, err := dynamo.EffectiveDGDComponentTemplates(dgd, component)
		if err != nil {
			return false, err
		}
		for _, template := range templates {
			discovery := dynamo.NewDiscoveryContext(defaultBackend, template.Annotations)
			var runtime *corev1.Container
			for i := range template.Spec.Containers {
				if template.Spec.Containers[i].Name == commonconsts.MainContainerName {
					runtime = &template.Spec.Containers[i]
				}
			}
			for i := range template.Spec.InitContainers {
				if template.Spec.InitContainers[i].Name == commonconsts.RuntimeContainerName {
					runtime = &template.Spec.InitContainers[i]
				}
			}
			if runtime != nil {
				hasBackend, hasMode := false, false

				// Resolve known semantic aliases; runtime inputs remain unsupported.
				if compatibility.OrderedEnvironmentVariables.Enabled(dgd.Annotations) {
					backend, exists := dynamo.ResolveEnvironmentValue(dgd.Spec.Env, runtime.Env, commonconsts.DynamoDiscoveryBackendEnvVar)
					hasBackend = exists
					if exists {
						if !backend.Known {
							return false, nil
						}
						discovery.Backend = configv1alpha1.DiscoveryBackend(backend.Value)
					}
					mode, exists := dynamo.ResolveEnvironmentValue(dgd.Spec.Env, runtime.Env, "DYN_KUBE_DISCOVERY_MODE")
					hasMode = exists
					if exists {
						if !mode.Known {
							return false, nil
						}
						discovery.Mode = configv1alpha1.KubeDiscoveryMode(mode.Value)
					}
				} else {
					// Preserve the legacy raw reader and its duplicate handling.
					for _, item := range runtime.Env {
						switch item.Name {
						case commonconsts.DynamoDiscoveryBackendEnvVar:
							hasBackend = true
							if item.ValueFrom != nil {
								return false, nil
							}
							discovery.Backend = configv1alpha1.DiscoveryBackend(item.Value)
						case "DYN_KUBE_DISCOVERY_MODE":
							hasMode = true
							if item.ValueFrom != nil {
								return false, nil
							}
							discovery.Mode = configv1alpha1.KubeDiscoveryMode(item.Value)
						}
					}
				}
				// Explicit env values override envFrom; missing keys could still come from it.
				if len(runtime.EnvFrom) != 0 && (!hasBackend || !hasMode) {
					return false, nil
				}
			}
			if discovery.Backend != configv1alpha1.DiscoveryBackendKubernetes || discovery.Mode != configv1alpha1.KubeDiscoveryModePod {
				return false, nil
			}
		}
	}
	return true, nil
}

// withdraw removes the publication endpoint before reporting an unresolved source.
func (r *reconciler) withdraw(ctx context.Context, relay *v1alpha1.DynamoPoolRelay, reason, message string) (ctrl.Result, error) {
	name := multicluster.PoolRelayServiceName(relay.Name)
	metadata := metav1.ObjectMeta{Name: name, Namespace: relay.Namespace}
	var cleanupErrors []error
	for _, object := range []client.Object{
		&corev1.Service{ObjectMeta: metadata},
		&appsv1.Deployment{ObjectMeta: metadata},
	} {
		if err := r.Get(ctx, client.ObjectKeyFromObject(object), object); err != nil {
			if apierrors.IsNotFound(err) {
				continue
			}
			cleanupErrors = append(cleanupErrors, err)
			continue
		}
		if !metav1.IsControlledBy(object, relay) {
			cleanupErrors = append(cleanupErrors, fmt.Errorf("%T %s is not owned by DynamoPoolRelay %s", object, name, relay.Name))
			continue
		}
		uid := object.GetUID()
		if err := r.Delete(ctx, object, client.Preconditions{UID: &uid}); err != nil && !apierrors.IsNotFound(err) {
			cleanupErrors = append(cleanupErrors, err)
		}
	}
	// The pool's exports go with the Relay's Service, whatever the reason.
	if err := r.withdrawExports(ctx, relay); err != nil {
		cleanupErrors = append(cleanupErrors, err)
	}
	if err := r.setStatus(ctx, relay, false, reason, message, "", 0, len(cleanupErrors) == 0); err != nil {
		cleanupErrors = append(cleanupErrors, err)
	}
	return ctrl.Result{}, errors.Join(cleanupErrors...)
}

// apply changes only resources controlled by this Relay; foreign objects are never adopted.
func (r *reconciler) apply(ctx context.Context, relay *v1alpha1.DynamoPoolRelay, desired client.Object) error {
	current := desired.DeepCopyObject().(client.Object)
	key := client.ObjectKeyFromObject(desired)
	if err := r.Get(ctx, key, current); err != nil {
		if !apierrors.IsNotFound(err) {
			return err
		}
		if err := controllerutil.SetControllerReference(relay, desired, r.scheme); err != nil {
			return err
		}
		return r.Create(ctx, desired)
	}
	if !metav1.IsControlledBy(current, relay) {
		return fmt.Errorf("%w: %T %s is not owned by DynamoPoolRelay %s", errOwnershipConflict, current, key, relay.Name)
	}
	if !current.GetDeletionTimestamp().IsZero() {
		return fmt.Errorf("%T %s is being deleted", current, key)
	}
	before := current.DeepCopyObject().(client.Object)

	// Restore controller-owned fields, including values removed from the Relay spec.
	switch object := current.(type) {
	case *corev1.ServiceAccount:
	case *rbacv1.Role:
		object.Rules = desired.(*rbacv1.Role).Rules
	case *rbacv1.RoleBinding:
		object.RoleRef = desired.(*rbacv1.RoleBinding).RoleRef
		object.Subjects = desired.(*rbacv1.RoleBinding).Subjects
	case *corev1.Service:
		object.Spec.Type = corev1.ServiceTypeClusterIP
		object.Spec.Selector = desired.(*corev1.Service).Spec.Selector
		object.Spec.Ports = desired.(*corev1.Service).Spec.Ports
		object.Spec.PublishNotReadyAddresses = false
	case *corev1.ConfigMap:
		object.Data = desired.(*corev1.ConfigMap).Data
	default:
		return fmt.Errorf("unsupported Relay resource %T", current)
	}
	current.SetLabels(desired.GetLabels())
	if equality.Semantic.DeepEqual(before, current) {
		return nil
	}
	if err := r.Update(ctx, current); err != nil {
		return fmt.Errorf("update %T %s: %w", current, key, err)
	}
	return nil
}

// applyDeployment lets the API server merge PodTemplate fields and preserve defaults.
// It returns the observed Deployment without changing the desired object.
func (r *reconciler) applyDeployment(ctx context.Context, relay *v1alpha1.DynamoPoolRelay, desired *appsv1.Deployment) (*appsv1.Deployment, error) {
	const fieldManager = "dynamo-pool-relay"
	key := client.ObjectKeyFromObject(desired)
	var current appsv1.Deployment
	createdNew := false
	if err := r.Get(ctx, key, &current); err != nil {
		if !apierrors.IsNotFound(err) {
			return nil, err
		}
		created := desired.DeepCopy()
		if err := controllerutil.SetControllerReference(relay, created, r.scheme); err != nil {
			return nil, err
		}
		// Create first so a same-name foreign workload cannot be adopted in a race.
		if err := r.Create(ctx, created, client.FieldOwner(fieldManager)); err != nil {
			return nil, fmt.Errorf("create Relay Deployment %s: %w", key, err)
		}
		current = *created
		createdNew = true
	} else if !metav1.IsControlledBy(&current, relay) {
		return nil, fmt.Errorf("%w: Deployment %s is not owned by DynamoPoolRelay %s", errOwnershipConflict, key, relay.Name)
	}
	if !current.DeletionTimestamp.IsZero() {
		return nil, fmt.Errorf("Deployment %s is being deleted", key)
	}
	// Create records an Update entry that Apply cannot shrink; move it into the
	// Apply entry so a later Apply removes what it no longer sets.
	if patch, err := csaupgrade.UpgradeManagedFieldsPatch(&current, sets.New(fieldManager), fieldManager); err != nil {
		return nil, fmt.Errorf("move Relay Deployment %s fields to the apply manager: %w", key, err)
	} else if patch != nil {
		if err := r.Patch(ctx, &current, client.RawPatch(types.JSONPatchType, patch)); err != nil {
			return nil, fmt.Errorf("move Relay Deployment %s fields to the apply manager: %w", key, err)
		}
	}

	intent := desired.DeepCopy()
	if err := controllerutil.SetControllerReference(relay, intent, r.scheme); err != nil {
		return nil, err
	}
	if !createdNew && equality.Semantic.DeepEqual(current.Spec, intent.Spec) &&
		equality.Semantic.DeepEqual(current.Labels, intent.Labels) &&
		equality.Semantic.DeepEqual(current.OwnerReferences, intent.OwnerReferences) {
		return &current, nil
	}
	intent.TypeMeta = metav1.TypeMeta{APIVersion: appsv1.SchemeGroupVersion.String(), Kind: "Deployment"}
	intent.UID = current.UID
	fields, err := runtime.DefaultUnstructuredConverter.ToUnstructured(intent)
	if err != nil {
		return nil, fmt.Errorf("build Relay Deployment apply configuration: %w", err)
	}
	// A false bool is omitted by typed JSON, but the controller owns this safety setting.
	if err := unstructured.SetNestedField(fields, false, "spec", "template", "spec", "hostNetwork"); err != nil {
		return nil, err
	}
	applyObject := &unstructured.Unstructured{Object: fields}
	if err := r.Apply(ctx, client.ApplyConfigurationFromUnstructured(applyObject), client.FieldOwner(fieldManager), client.ForceOwnership); err != nil {
		return nil, fmt.Errorf("apply Relay Deployment %s: %w", key, err)
	}
	observed := &appsv1.Deployment{}
	if err := runtime.DefaultUnstructuredConverter.FromUnstructured(applyObject.Object, observed); err != nil {
		return nil, fmt.Errorf("decode applied Relay Deployment %s: %w", key, err)
	}
	return observed, nil
}

// reportWriteFailure handles a failed write of one of the Relay's resources. An
// ownership conflict withdraws the Relay, a write that raced a newer object
// retries without failing it, and any other error reports it unready.
func (r *reconciler) reportWriteFailure(ctx context.Context, relay *v1alpha1.DynamoPoolRelay, err error) (ctrl.Result, error) {
	if errors.Is(err, errOwnershipConflict) {
		_, withdrawErr := r.withdraw(ctx, relay, "ResourceOwnershipConflict", err.Error())
		return ctrl.Result{}, errors.Join(err, withdrawErr)
	}
	if apierrors.IsConflict(err) {
		return ctrl.Result{}, err
	}
	return ctrl.Result{}, errors.Join(err, r.reportApplyFailure(ctx, relay, err))
}

// reportHeld reports a Relay that the controller leaves as it is while a setting
// that it needs is missing. Its resources keep running, so the status shows what
// the cache holds of its Service and Deployment.
func (r *reconciler) reportHeld(ctx context.Context, relay *v1alpha1.DynamoPoolRelay, reason string, problem error) error {
	// The Service gives the endpoint, and the Deployment the available replicas.
	key := types.NamespacedName{Namespace: relay.Namespace, Name: multicluster.PoolRelayServiceName(relay.Name)}
	endpoint, available := "", int32(0)
	var service corev1.Service
	if err := r.Get(ctx, key, &service); err == nil && metav1.IsControlledBy(&service, relay) {
		endpoint = key.Name
	} else if err != nil && !apierrors.IsNotFound(err) {
		return err
	}
	var deployment appsv1.Deployment
	if err := r.Get(ctx, key, &deployment); err == nil && metav1.IsControlledBy(&deployment, relay) {
		available = deployment.Status.AvailableReplicas
	} else if err != nil && !apierrors.IsNotFound(err) {
		return err
	}
	return r.setStatus(ctx, relay, false, reason, truncate(problem.Error(), maxConditionMessage), endpoint, available, false)
}

// An apply error makes the current Relay condition unready without claiming
// that this generation's required resources were reconciled.
func (r *reconciler) reportApplyFailure(ctx context.Context, relay *v1alpha1.DynamoPoolRelay, operationErr error) error {
	before := relay.DeepCopy()
	relay.Status.Endpoint = ""
	relay.Status.AvailableReplicas = 0
	meta.SetStatusCondition(&relay.Status.Conditions, metav1.Condition{
		Type: "Ready", Status: metav1.ConditionFalse, Reason: "ReconcileFailed",
		Message: operationErr.Error(), ObservedGeneration: relay.Generation,
	})
	if equality.Semantic.DeepEqual(before.Status, relay.Status) {
		return nil
	}
	return r.Status().Update(ctx, relay)
}

func (r *reconciler) setStatus(ctx context.Context, relay *v1alpha1.DynamoPoolRelay, ready bool, reason, message, endpoint string, available int32, advanceGeneration bool) error {
	before := relay.DeepCopy()
	condition := metav1.Condition{Type: "Ready", Status: metav1.ConditionFalse, Reason: reason, Message: message, ObservedGeneration: relay.Generation}
	if ready {
		condition.Status = metav1.ConditionTrue
	}
	meta.SetStatusCondition(&relay.Status.Conditions, condition)
	if advanceGeneration {
		relay.Status.ObservedGeneration = relay.Generation
	}
	relay.Status.AvailableReplicas = available
	relay.Status.Endpoint = ""
	if endpoint != "" {
		relay.Status.Endpoint = fmt.Sprintf("%s.%s.svc:%d", endpoint, relay.Namespace, relayPort)
	}
	if !equality.Semantic.DeepEqual(before.Status, relay.Status) {
		return r.Status().Update(ctx, relay)
	}
	return nil
}

func sourceNamespaces(dgd *v1beta1.DynamoGraphDeployment) []string {
	unique := map[string]struct{}{}
	for i := range dgd.Spec.Components {
		component := &dgd.Spec.Components[i]
		if !dynamo.IsWorkerComponent(string(component.ComponentType)) {
			continue
		}
		namespace := dgd.Status.Components[component.ComponentName].RuntimeNamespace
		if namespace == "" {
			namespace = dgd.GetDynamoNamespaceForComponent(component)
		}
		unique[namespace] = struct{}{}
	}
	namespaces := make([]string, 0, len(unique))
	for namespace := range unique {
		namespaces = append(namespaces, namespace)
	}
	slices.Sort(namespaces)
	return namespaces
}

type sourcesDocument struct {
	Version            int    `json:"version"`
	ConnectionRevision string `json:"connectionRevision"`
	Sources            []struct {
		Namespace string `json:"namespace"`
	} `json:"sources"`
}

func sourceJSON(namespaces []string, connectionRevision string) string {
	document := sourcesDocument{Version: 1, ConnectionRevision: connectionRevision}
	for _, namespace := range namespaces {
		document.Sources = append(document.Sources, struct {
			Namespace string `json:"namespace"`
		}{Namespace: namespace})
	}
	encoded, _ := json.Marshal(document)
	return string(encoded)
}

// errNoClusterID marks a Relay whose cluster ID the controller cannot settle:
// its clusterId is omitted, and neither the operator nor the About API stands in.
var errNoClusterID = errors.New("the Relay has no cluster ID")

// clusterIDSource names where a Relay's cluster ID comes from, in messages.
type clusterIDSource string

const (
	clusterIDFromSpec       clusterIDSource = "clusterId"
	clusterIDFromOperator   clusterIDSource = "the operator's multiCluster.clusterId"
	clusterIDFromClusterSet clusterIDSource = "the cluster's ID in its ClusterSet"
)

// resolveClusterID returns the cluster ID that relay runs under and its source,
// in the same order in every Global Discovery mode: its clusterId, the
// operator's multiCluster.clusterId, or the cluster's ID in its ClusterSet, from
// the About API's ClusterProperty that the controller watches with standard MCS.
// The error wraps errNoClusterID when none gives an ID that the Relay can use.
func (r *reconciler) resolveClusterID(ctx context.Context, relay *v1alpha1.DynamoPoolRelay) (string, clusterIDSource, error) {
	if relay.Spec.ClusterID != "" {
		return relay.Spec.ClusterID, clusterIDFromSpec, nil
	}

	// A registration that names its cluster itself cannot follow an ID that can change.
	if podTemplate := relay.Spec.PodTemplate; podTemplate != nil {
		for _, container := range podTemplate.Spec.Containers {
			if container.Name == mainContainer && slices.ContainsFunc(container.Env, func(item corev1.EnvVar) bool {
				return item.Name == "DYN_RELAY_ROUTING_POOL"
			}) {
				return "", "", fmt.Errorf("%w: clusterId is omitted, but the main container sets DYN_RELAY_ROUTING_POOL, "+
					"whose cluster must equal the Relay's cluster ID; set clusterId", errNoClusterID)
			}
		}
	}
	if r.clusterID != "" {
		return r.clusterID, clusterIDFromOperator, nil
	}
	if r.exports == nil || !r.exports.clusterPropertyWatched {
		remedy := "set clusterId or multiCluster.clusterId"
		if r.exports != nil && multicluster.UsesClusterSetID(r.exports.config.MultiCluster.MCSImplementation) {
			remedy += ", or install the About API and restart the operator"
		}
		return "", "", fmt.Errorf("%w: clusterId is omitted, and the operator has neither multiCluster.clusterId nor "+
			"the cluster's ID in its ClusterSet; %s", errNoClusterID, remedy)
	}

	// The watch of the property requeues the Relay when the property changes.
	property, err := multicluster.ReadClusterIDProperty(ctx, r.exports.cache)
	if err != nil {
		return "", "", err
	}
	if property == nil {
		return "", "", fmt.Errorf("%w: clusterId is omitted, and ClusterProperty %s does not exist; create it, or set clusterId",
			errNoClusterID, multicluster.ClusterIDProperty)
	}
	clusterID := multicluster.ClusterPropertyValue(property)
	if err := configvalidation.CheckClusterID(clusterID); err != nil {
		return "", "", fmt.Errorf("%w: clusterId is omitted, and ClusterProperty %s gives %q, which a cluster ID cannot be: it %w",
			errNoClusterID, multicluster.ClusterIDProperty, clusterID, err)
	}
	return clusterID, clusterIDFromClusterSet, nil
}

// render returns the Relay's resources and its Deployment, which runs under
// clusterID. After the spec checks, it returns errNoClusterID for an empty clusterID,
// and then, for a relay with a globalDiscovery block, errGlobalDiscoveryNotConfigured
// while globalDiscovery, the operator's settings, has no URL.
func render(
	relay *v1alpha1.DynamoPoolRelay,
	clusterID string,
	namespaces []string,
	globalDiscovery configv1alpha1.GlobalDiscoveryConfiguration,
) ([]client.Object, *appsv1.Deployment, error) {
	name := multicluster.PoolRelayServiceName(relay.Name)
	if problems := validation.IsDNS1035Label(name); len(problems) != 0 {
		return nil, nil, fmt.Errorf("DGD name %q cannot produce a valid <dgd>-pool-relay Service name %q: %s", relay.Name, name, strings.Join(problems, "; "))
	}
	if configvalidation.HasSurroundingSpace(clusterID) {
		return nil, nil, fmt.Errorf("clusterId must have no surrounding whitespace")
	}
	if relay.Spec.PodTemplate == nil {
		return nil, nil, fmt.Errorf("podTemplate with a main container is required")
	}
	podTemplate := relay.Spec.PodTemplate.DeepCopy()
	replicas := ptr.Deref(relay.Spec.Replicas, 2)
	if replicas < 1 {
		return nil, nil, fmt.Errorf("replicas must be at least one")
	}
	labels := map[string]string{"app.kubernetes.io/name": "pool-relay", "nvidia.com/relay-uid": string(relay.UID)}
	metadata := metav1.ObjectMeta{Name: name, Namespace: relay.Namespace, Labels: labels}

	// Listen for frontend load in the DGD's base runtime namespace even when Grove workers use suffixed namespaces.
	runtimeNamespace := v1beta1.ComputeDynamoNamespace(false, relay.Namespace, relay.Name)

	// Runtime-managed values cannot be replaced by transport configuration.
	env := []corev1.EnvVar{
		{Name: "DYN_NAMESPACE", Value: runtimeNamespace},
		{Name: "DYN_DISCOVERY_BACKEND", Value: "kubernetes"},
		{Name: "DYN_KUBE_DISCOVERY_MODE", Value: "pod"},
		{Name: "DYN_SYSTEM_PORT", Value: fmt.Sprint(systemPort)},
		{Name: "DYN_TCP_RESPONSE_STREAM_PORT", Value: fmt.Sprint(recoveryPort)},
		{Name: "POD_NAME", ValueFrom: &corev1.EnvVarSource{FieldRef: &corev1.ObjectFieldSelector{APIVersion: "v1", FieldPath: "metadata.name"}}},
		{Name: "POD_NAMESPACE", ValueFrom: &corev1.EnvVarSource{FieldRef: &corev1.ObjectFieldSelector{APIVersion: "v1", FieldPath: "metadata.namespace"}}},
		{Name: "POD_UID", ValueFrom: &corev1.EnvVarSource{FieldRef: &corev1.ObjectFieldSelector{APIVersion: "v1", FieldPath: "metadata.uid"}}},
		{Name: "DYN_TCP_RESPONSE_STREAM_HOST", ValueFrom: &corev1.EnvVarSource{FieldRef: &corev1.ObjectFieldSelector{APIVersion: "v1", FieldPath: "status.podIP"}}},
	}
	reserved := map[string]bool{}
	for _, item := range env {
		reserved[item.Name] = true
	}
	for _, name := range []string{
		"DYN_CLUSTER_ID", "DYN_RELAY_BIND", "DYN_RELAY_CONNECTION_REVISION",
		"DYN_RELAY_NAMESPACES", "DYN_RELAY_WATCH_ALL", "DYN_RELAY_ENDPOINT_PREFIXES",
	} {
		reserved[name] = true
	}

	// Registration names are reserved only with a globalDiscovery block, so a
	// relay that sets them by hand keeps working.
	if relay.Spec.GlobalDiscovery != nil {
		for _, name := range registrationEnvNames {
			reserved[name] = true
		}
	}
	mainIndex, userEnv, err := validateRelayPodTemplate(podTemplate, reserved)
	if err != nil {
		return nil, nil, err
	}

	// The controller's Pod labels win, and the podTemplate cannot change them.
	podLabels := maps.Clone(podTemplate.Labels)
	if podLabels == nil {
		podLabels = map[string]string{}
	}
	for key, value := range labels {
		if supplied, exists := podLabels[key]; exists && supplied != value {
			return nil, nil, fmt.Errorf("podTemplate label %s is reserved for the Relay controller", key)
		}
		podLabels[key] = value
	}
	podLabels["nvidia.com/dynamo-discovery-backend"] = "kubernetes"
	podLabels["nvidia.com/dynamo-discovery-enabled"] = "true"

	// Missing settings come after every spec check, so that only an otherwise valid
	// relay waits for them: first its cluster ID, then the operator's Global Discovery.
	if clusterID == "" {
		return nil, nil, errNoClusterID
	}
	if relay.Spec.GlobalDiscovery != nil {
		registration, err := registrationEnv(relay, clusterID, globalDiscovery)
		if err != nil {
			return nil, nil, err
		}
		env = append(env, registration...)
	}
	env = append(env, userEnv...)
	main := &podTemplate.Spec.Containers[mainIndex]
	connection, err := json.Marshal(struct {
		ClusterID string
		Image     string
		Env       []corev1.EnvVar
	}{clusterID, main.Image, env})
	if err != nil {
		return nil, nil, fmt.Errorf("encode Relay connection settings: %w", err)
	}
	connectionRevision := fmt.Sprintf("%x", sha256.Sum256(connection))
	env = append(env, corev1.EnvVar{Name: "DYN_RELAY_CONNECTION_REVISION", Value: connectionRevision})

	// Every replica receives the same file; the runtime watches projected changes.
	serviceAccount := &corev1.ServiceAccount{ObjectMeta: *metadata.DeepCopy()}
	role := &rbacv1.Role{ObjectMeta: *metadata.DeepCopy(), Rules: []rbacv1.PolicyRule{
		{APIGroups: []string{"nvidia.com"}, Resources: []string{"dynamoworkermetadatas"}, Verbs: []string{"get", "list", "watch", "create", "patch", "delete"}},
		{APIGroups: []string{"discovery.k8s.io"}, Resources: []string{"endpointslices"}, Verbs: []string{"get", "list", "watch"}},
	}}
	binding := &rbacv1.RoleBinding{ObjectMeta: *metadata.DeepCopy(), RoleRef: rbacv1.RoleRef{APIGroup: rbacv1.GroupName, Kind: "Role", Name: name}, Subjects: []rbacv1.Subject{{Kind: "ServiceAccount", Name: name, Namespace: relay.Namespace}}}
	configMap := &corev1.ConfigMap{ObjectMeta: *metadata.DeepCopy(), Data: map[string]string{"sources.json": sourceJSON(namespaces, connectionRevision)}}
	service := &corev1.Service{ObjectMeta: *metadata.DeepCopy(), Spec: corev1.ServiceSpec{Type: corev1.ServiceTypeClusterIP, Selector: labels, Ports: []corev1.ServicePort{{Name: "grpc", Port: relayPort, TargetPort: intstr.FromString("grpc"), Protocol: corev1.ProtocolTCP}}}}
	service.Labels["nvidia.com/dynamo-discovery-backend"] = "kubernetes"
	service.Labels["nvidia.com/dynamo-discovery-enabled"] = "true"
	probeHandler := corev1.ProbeHandler{GRPC: &corev1.GRPCAction{Port: relayPort, Service: new("dynamo.kvrelay.v1.KvEventRelay")}}
	container := *main.DeepCopy()
	container.Command = []string{"python3", "-m", "dynamo.pool_relay"}
	container.Args = []string{"--cluster-id", literal(clusterID), "--sources-file", sourcesFilePath, "--bind", fmt.Sprintf("0.0.0.0:%d", relayPort)}
	container.Env = env
	container.Ports = append(container.Ports, corev1.ContainerPort{Name: "grpc", ContainerPort: relayPort, Protocol: corev1.ProtocolTCP}, corev1.ContainerPort{Name: "system", ContainerPort: systemPort, Protocol: corev1.ProtocolTCP}, corev1.ContainerPort{Name: "recovery", ContainerPort: recoveryPort, Protocol: corev1.ProtocolTCP})
	container.VolumeMounts = append(container.VolumeMounts, corev1.VolumeMount{Name: "relay-sources", MountPath: "/var/run/dynamo-relay/sources", ReadOnly: true})
	if len(container.Resources.Requests) == 0 && len(container.Resources.Limits) == 0 {
		container.Resources = corev1.ResourceRequirements{
			Requests: corev1.ResourceList{corev1.ResourceCPU: resource.MustParse("1"), corev1.ResourceMemory: resource.MustParse("1Gi")},
			Limits:   corev1.ResourceList{corev1.ResourceMemory: resource.MustParse("4Gi")},
		}
	}
	container.StartupProbe = &corev1.Probe{ProbeHandler: probeHandler, PeriodSeconds: 5, TimeoutSeconds: 1, SuccessThreshold: 1, FailureThreshold: 60}
	container.ReadinessProbe = &corev1.Probe{ProbeHandler: probeHandler, PeriodSeconds: 10, TimeoutSeconds: 1, SuccessThreshold: 1, FailureThreshold: 3}
	sourceReference := corev1.LocalObjectReference{Name: name}
	sourceConfigMap := &corev1.ConfigMapVolumeSource{
		LocalObjectReference: sourceReference,
		Items:                []corev1.KeyToPath{{Key: "sources.json", Path: "sources.json"}},
	}
	sourceVolume := corev1.VolumeSource{ConfigMap: sourceConfigMap}
	sourcesVolume := corev1.Volume{Name: "relay-sources", VolumeSource: sourceVolume}
	podTemplate.Spec.Containers[mainIndex] = container
	podTemplate.Spec.Volumes = append(podTemplate.Spec.Volumes, sourcesVolume)
	podTemplate.Spec.ServiceAccountName = name
	if podTemplate.Spec.TerminationGracePeriodSeconds == nil {
		podTemplate.Spec.TerminationGracePeriodSeconds = new(int64(60))
	}
	podTemplate.Spec.HostNetwork = false
	podTemplate.Labels = podLabels
	deployment := &appsv1.Deployment{ObjectMeta: *metadata.DeepCopy(), Spec: appsv1.DeploymentSpec{
		Replicas: new(replicas), Selector: &metav1.LabelSelector{MatchLabels: labels},
		Strategy: appsv1.DeploymentStrategy{Type: appsv1.RollingUpdateDeploymentStrategyType, RollingUpdate: &appsv1.RollingUpdateDeployment{MaxUnavailable: new(intstr.FromInt32(0)), MaxSurge: new(intstr.FromInt32(1))}},
		Template: *podTemplate,
	}}
	return []client.Object{serviceAccount, role, binding, configMap, service}, deployment, nil
}

// registrationEnvNames are the Relay's settings for registering its pool with a
// Global Discovery Service.
var registrationEnvNames = []string{
	"DYN_RELAY_GLOBAL_DISCOVERY_URL", "DYN_RELAY_ROUTING_POOL",
	"DYN_RELAY_ROUTING_POOL_REGION", "DYN_RELAY_ROUTING_POOL_FRONTENDS",
}

// registrationEnv returns the settings that publish the relay's pool as
// <clusterID>/<namespace>/<name>, or errGlobalDiscoveryNotConfigured for a relay
// that is otherwise valid while the operator has no Global Discovery URL. Only a
// service that takes registrations needs the region. relay.Spec.GlobalDiscovery must be set.
func registrationEnv(
	relay *v1alpha1.DynamoPoolRelay,
	clusterID string,
	settings configv1alpha1.GlobalDiscoveryConfiguration,
) ([]corev1.EnvVar, error) {
	// The pool key's fields hold no slash or control character, as the Relay checks.
	if strings.Contains(clusterID, "/") || strings.ContainsFunc(clusterID, unicode.IsControl) {
		return nil, fmt.Errorf("clusterId %q cannot name a routing pool: it holds a slash or a control character", clusterID)
	}
	if settings.URL == "" {
		return nil, errGlobalDiscoveryNotConfigured
	}
	env := []corev1.EnvVar{
		{Name: "DYN_RELAY_GLOBAL_DISCOVERY_URL", Value: literal(settings.URL)},
		{Name: "DYN_RELAY_ROUTING_POOL", Value: literal(clusterID + "/" + relay.Namespace + "/" + relay.Name)},
	}

	// The Relay refuses an empty region, which it needs only to register the pool.
	if settings.Region != "" {
		env = append(env, corev1.EnvVar{Name: "DYN_RELAY_ROUTING_POOL_REGION", Value: literal(settings.Region)})
	}

	// The schema keeps commas, white space and repeats out of the frontends, a set
	// whose order must not roll the Relay.
	if frontends := relay.Spec.GlobalDiscovery.Frontends; len(frontends) > 0 {
		sorted := slices.Sorted(slices.Values(frontends))
		env = append(env, corev1.EnvVar{Name: "DYN_RELAY_ROUTING_POOL_FRONTENDS", Value: literal(strings.Join(sorted, ","))})
	}
	return env, nil
}

// literal escapes each $ in value, so that Kubernetes passes it to the Relay as it is
// rather than expanding $(NAME) to one of the container's variables, such as POD_NAME.
func literal(value string) string {
	return strings.ReplaceAll(value, "$", "$$")
}

func validateRelayPodTemplate(podTemplate *corev1.PodTemplateSpec, reserved map[string]bool) (int, []corev1.EnvVar, error) {
	mainIndex := -1
	for i := range podTemplate.Spec.Containers {
		if podTemplate.Spec.Containers[i].Name == mainContainer {
			if mainIndex != -1 {
				return 0, nil, fmt.Errorf("podTemplate has more than one main container")
			}
			mainIndex = i
		}
	}
	if mainIndex == -1 || strings.TrimSpace(podTemplate.Spec.Containers[mainIndex].Image) == "" {
		return 0, nil, fmt.Errorf("podTemplate requires a main container with an image")
	}
	main := &podTemplate.Spec.Containers[mainIndex]
	if len(main.Command) != 0 || len(main.Args) != 0 || main.StartupProbe != nil || main.ReadinessProbe != nil {
		return 0, nil, fmt.Errorf("podTemplate main command, args, startup probe, and readiness probe are managed by the Relay controller")
	}
	if len(main.EnvFrom) != 0 {
		return 0, nil, fmt.Errorf("podTemplate main envFrom can override controller-managed Relay settings; use env entries instead")
	}
	for _, port := range main.Ports {
		if port.Name == "grpc" || port.Name == "system" || port.Name == "recovery" ||
			port.ContainerPort == relayPort || port.ContainerPort == systemPort || port.ContainerPort == recoveryPort {
			return 0, nil, fmt.Errorf("podTemplate main port %q:%d conflicts with a Relay listener", port.Name, port.ContainerPort)
		}
	}
	for _, mount := range main.VolumeMounts {
		if mount.Name == "relay-sources" || mount.MountPath == "/var/run/dynamo-relay/sources" {
			return 0, nil, fmt.Errorf("podTemplate main mount %q at %q conflicts with the Relay source file", mount.Name, mount.MountPath)
		}
	}
	var userEnv []corev1.EnvVar
	for _, item := range main.Env {
		if reserved[item.Name] {
			return 0, nil, fmt.Errorf("env %s is reserved for the Relay controller", item.Name)
		}
		copy := item.DeepCopy()
		if copy.ValueFrom != nil && copy.ValueFrom.FieldRef != nil && copy.ValueFrom.FieldRef.APIVersion == "" {
			copy.ValueFrom.FieldRef.APIVersion = "v1"
		}
		userEnv = append(userEnv, *copy)
	}
	if podTemplate.Spec.ServiceAccountName != "" || podTemplate.Spec.HostNetwork {
		return 0, nil, fmt.Errorf("podTemplate cannot set the Relay service account or host networking")
	}
	for _, volume := range podTemplate.Spec.Volumes {
		if volume.Name == "relay-sources" {
			return 0, nil, fmt.Errorf("podTemplate volume %s is reserved for the Relay controller", volume.Name)
		}
	}
	return mainIndex, userEnv, nil
}
