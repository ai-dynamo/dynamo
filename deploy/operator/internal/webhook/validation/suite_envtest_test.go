/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package validation_test

import (
	"context"
	"fmt"
	"os"
	"reflect"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	nvidiacomv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1alpha1"
	nvidiacomv1beta1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	nvidiacomv1beta2 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta2"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/features"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/gpu"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/provideroverride"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/testing/operatorenv"
	webhookdefaulting "github.com/ai-dynamo/dynamo/deploy/operator/internal/webhook/defaulting"
	webhooksetup "github.com/ai-dynamo/dynamo/deploy/operator/internal/webhook/setup"
	grovev1alpha1 "github.com/ai-dynamo/grove/operator/api/core/v1alpha1"
	resourcev1 "k8s.io/api/resource/v1"
	apiextensionsv1 "k8s.io/apiextensions-apiserver/pkg/apis/apiextensions/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/util/validation/field"
	"k8s.io/apimachinery/pkg/util/wait"
	"k8s.io/client-go/dynamic"
	"k8s.io/client-go/rest"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/client"
)

const (
	admissionOperatorPrincipal = "system:serviceaccount:dynamo-system:dynamo-operator"
	customRuntimeImage         = "registry.example/runtime:custom"
	frontendImage150           = "registry.example/dynamo-frontend:1.5.0"
	legacyEPPImage140          = "registry.example/epp-image:1.4.0"
	legacySeedUsername         = "operatorenv-legacy-seeder"
)

func groveProviderOverride(target, value string) *nvidiacomv1beta1.ProviderOverride {
	return &nvidiacomv1beta1.ProviderOverride{
		APIVersion: provideroverride.GroveAPIVersion,
		Target:     target,
		Value:      apiextensionsv1.JSON{Raw: []byte(value)},
	}
}

func alphaGroveProviderOverride(target, value string) *nvidiacomv1alpha1.ProviderOverride {
	return &nvidiacomv1alpha1.ProviderOverride{
		APIVersion: provideroverride.GroveAPIVersion,
		Target:     target,
		Value:      apiextensionsv1.JSON{Raw: []byte(value)},
	}
}

var (
	// Fixture barriers observe the same cache used by webhook validation.
	admissionReader client.Reader

	// Hardware that the v1beta2 defaulter discovers; tests set it before each case.
	admissionHardware         = &fakeHardwareDiscoverer{}
	admissionClaimReadFailure struct {
		mu  sync.RWMutex
		err error
	}

	// Admission cases must remain sequential because they share this gate and a cluster-scoped topology fixture.
	admissionGate = &mutableFeatureGate{}
	admissionEnv  = operatorenv.New(operatorenv.Options{
		Admission: operatorenv.AdmissionWebhooks{
			Mutating:    true,
			Validating:  true,
			BypassUsers: []string{legacySeedUsername},
		},
		SetupWebhooks:     setupAdmissionWebhooks,
		OperatorVersion:   "1.6.0",
		OperatorPrincipal: admissionOperatorPrincipal,
	})
)

func TestMain(m *testing.M) {
	os.Exit(admissionEnv.RunM(m))
}

func setupAdmissionWebhooks(mgr ctrl.Manager, opts operatorenv.WebhookSetupOptions) error {
	admissionReader = mgr.GetClient()
	return webhooksetup.Setup(&admissionReadManager{Manager: mgr}, webhooksetup.Options{
		Config:            opts.OperatorConfig,
		RuntimeConfig:     opts.RuntimeConfig,
		OperatorVersion:   opts.OperatorVersion,
		OperatorPrincipal: opts.OperatorPrincipal,
		Gate:              admissionGate,
		DGDRV1beta2: webhookdefaulting.DGDRV1beta2Options{
			Hardware: admissionHardware,
		},
	})
}

// Inject read failures while requests still pass through the API server and production handlers.
// Exhausting the webhook process's sockets would disrupt every admission case in this suite.
type admissionReadManager struct {
	ctrl.Manager
}

func (m *admissionReadManager) GetAPIReader() client.Reader {
	return &admissionClaimReader{Reader: m.Manager.GetAPIReader()}
}

type admissionClaimReader struct {
	client.Reader
}

func (r *admissionClaimReader) Get(ctx context.Context, key client.ObjectKey, obj client.Object, opts ...client.GetOption) error {
	if _, claim := obj.(*resourcev1.ResourceClaimTemplate); claim {
		admissionClaimReadFailure.mu.RLock()
		err := admissionClaimReadFailure.err
		admissionClaimReadFailure.mu.RUnlock()
		if err != nil {
			return err
		}
	}
	return r.Reader.Get(ctx, key, obj, opts...)
}

// fakeHardwareDiscoverer stands in for the cluster's GPU discovery. Cases run sequentially,
// so a plain mutex-guarded value is enough.
type fakeHardwareDiscoverer struct {
	mu    sync.Mutex
	found gpu.GPUInfo
	err   error
}

func (f *fakeHardwareDiscoverer) set(found gpu.GPUInfo, err error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.found, f.err = found, err
}

func (f *fakeHardwareDiscoverer) Discover(context.Context, nvidiacomv1beta1.GPUSKUType) (*gpu.GPUInfo, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	found := f.found
	return &found, f.err
}

func setAdmissionH100Topology() {
	admissionHardware.set(gpu.GPUInfo{
		System: "h100_sxm", GPUsPerNode: 8, NodesWithGPUs: 1, TotalGPUs: 8, SelectedShapeGPUs: 8,
	}, nil)
}

type mutableFeatureGate struct {
	mu    sync.RWMutex
	gates features.Gate
}

func (g *mutableFeatureGate) Enabled(name features.Name) bool {
	g.mu.RLock()
	defer g.mu.RUnlock()
	return g.gates.Enabled(name)
}

func (g *mutableFeatureGate) set(gates features.Gate) {
	g.mu.Lock()
	defer g.mu.Unlock()
	g.gates = gates
}

type admissionTestCase struct {
	object             runtime.Object
	oldObject          runtime.Object
	oldBeforeUpdate    runtime.Object
	mutateObject       func(*testing.T, map[string]any)
	mutateUpdateObject func(*testing.T, *unstructured.Unstructured) // sees the stored UID after fixture changes
	gates              features.Gate
	seedGates          *features.Gates
	seedWithoutWebhook bool
	statusOnly         bool
	terminating        bool
	username           string
	claimReadError     error

	// beforeUpdate runs after the old state is seeded and before the update is submitted. Use
	// it to change what the webhooks see between the two writes, such as hardware discovery.
	beforeUpdate func(*testing.T)

	wantSchemaError   string
	wantCELError      string
	wantStatusError   string
	wantStatusCode    int32
	wantAdmissionErrs []string
	wantWebhookErrors []string
	wantFieldErrors   field.ErrorList
	wantWarnings      []string
	notWantError      string
}

func runAdmissionTest(t *testing.T, test admissionTestCase) *unstructured.Unstructured {
	t.Helper()

	t.Log("Create an isolated namespace in the shared operator environment")
	env := admissionEnv.ForTest(t)
	admissionClaimReadFailure.mu.Lock()
	admissionClaimReadFailure.err = test.claimReadError
	admissionClaimReadFailure.mu.Unlock()
	t.Cleanup(func() {
		admissionClaimReadFailure.mu.Lock()
		admissionClaimReadFailure.err = nil
		admissionClaimReadFailure.mu.Unlock()
	})
	warnings := &warningRecorder{}
	resourceClient := newAdmissionResourceClient(t, env, test.object, test.username, warnings)

	admissionGate.set(test.gates)
	current, originalNamespace := admissionObject(t, test.object, env.Namespace(), test.mutateObject)

	var (
		result *unstructured.Unstructured
		err    error
	)
	if test.oldObject == nil {
		t.Log("Submit the create request through the Kubernetes API server")
		result, err = resourceClient.Create(t.Context(), current, metav1.CreateOptions{})
	} else {
		t.Log("Create the old resource state through the Kubernetes API server")
		seedGates := test.gates
		if test.seedGates != nil {
			seedGates = *test.seedGates
		}
		admissionGate.set(seedGates)
		seedClient := resourceClient
		if test.seedWithoutWebhook {
			seedClient = newAdmissionResourceClient(t, env, test.oldObject, legacySeedUsername, warnings)
		}
		old := seedAdmissionObject(t, seedClient, test, env.Namespace())
		admissionGate.set(test.gates)
		if test.terminating {
			old = beginTermination(t, seedClient, old)
		}

		if test.beforeUpdate != nil {
			test.beforeUpdate(t)
		}

		t.Log("Submit the update request through the Kubernetes API server")
		warnings.clear()
		oldFixture, _ := admissionObject(t, test.oldObject, env.Namespace(), nil)
		current = applyAdmissionFixtureChanges(old, oldFixture, current)
		current.SetResourceVersion(old.GetResourceVersion())
		if test.mutateUpdateObject != nil {
			test.mutateUpdateObject(t, current)
		}
		if test.statusOnly {
			t.Log("Write the status subresource while leaving the immutable spec unchanged")
			status, found, statusErr := unstructured.NestedMap(mustUnstructured(t, test.object), "status")
			if statusErr != nil || !found {
				t.Fatalf("read status update fixture: found=%v, err=%v", found, statusErr)
			}
			if statusErr := unstructured.SetNestedMap(current.Object, status, "status"); statusErr != nil {
				t.Fatalf("set status update fixture: %v", statusErr)
			}
			result, err = resourceClient.UpdateStatus(t.Context(), current, metav1.UpdateOptions{})
		} else {
			result, err = resourceClient.Update(t.Context(), current, metav1.UpdateOptions{})
		}
	}

	t.Log("Compare the API server admission result with the table expectations")
	wantErrors := expectedAdmissionErrors(t, test)
	wantErrors = rewriteExpectedNamespace(wantErrors, originalNamespace, env.Namespace())
	if test.wantStatusError != "" {
		wantStatusError := rewriteExpectedNamespace(
			[]string{test.wantStatusError},
			originalNamespace,
			env.Namespace(),
		)[0]
		assertAdmissionStatusError(t, err, wantStatusError, test.wantStatusCode)
	} else {
		assertAdmissionErrors(t, err, wantErrors, test.notWantError)
	}
	if len(test.wantFieldErrors) != 0 {
		assertAdmissionFieldErrors(t, err, test.wantFieldErrors)
	}
	wantWarnings := rewriteExpectedNamespace(test.wantWarnings, originalNamespace, env.Namespace())
	if got := warnings.list(); !slices.Equal(got, wantWarnings) {
		t.Fatalf("warnings = %v, want %v", got, wantWarnings)
	}
	return result
}

// beginTermination deletes the seeded resource and reloads it, so the update
// under test runs against a deletionTimestamp the API server owns and reports on
// both the old and the new object. Manufacturing that timestamp on the new object
// alone does not reach the same request: a client cannot set it, and the old
// object carries it too once deletion is pending.
//
// The seeded object must already hold a finalizer, otherwise the delete removes
// it outright and there is no terminating state left to update.
func beginTermination(
	t *testing.T,
	resourceClient dynamic.ResourceInterface,
	seeded *unstructured.Unstructured,
) *unstructured.Unstructured {
	t.Helper()
	if len(seeded.GetFinalizers()) == 0 {
		t.Fatalf("terminating case needs a finalizer on the seeded object, or the delete completes immediately")
	}
	t.Log("Delete the seeded resource so the API server marks it terminating")
	if err := resourceClient.Delete(t.Context(), seeded.GetName(), metav1.DeleteOptions{}); err != nil {
		t.Fatalf("delete seeded resource: %v", err)
	}
	terminating, err := resourceClient.Get(t.Context(), seeded.GetName(), metav1.GetOptions{})
	if err != nil {
		t.Fatalf("reload terminating resource: %v", err)
	}
	if terminating.GetDeletionTimestamp() == nil {
		t.Fatalf("API server left %s without a deletionTimestamp", seeded.GetName())
	}
	return terminating
}

func newAdmissionResourceClient(
	t *testing.T,
	env *operatorenv.TestEnv,
	object runtime.Object,
	username string,
	warnings rest.WarningHandler,
) dynamic.ResourceInterface {
	t.Helper()
	config := env.RESTConfig()
	config.WarningHandler = warnings
	if username != "" {
		config.Impersonate.UserName = username
		config.Impersonate.Groups = []string{"system:masters"}
	}
	client, err := dynamic.NewForConfig(config)
	if err != nil {
		t.Fatalf("create dynamic client: %v", err)
	}
	gvk := admissionGVK(t, object)
	resource := schema.GroupVersionResource{
		Group:    gvk.Group,
		Version:  gvk.Version,
		Resource: admissionResource(t, gvk.Kind),
	}
	return client.Resource(resource).Namespace(env.Namespace())
}

func admissionResource(t *testing.T, kind string) string {
	t.Helper()
	switch kind {
	case "DynamoComponentDeployment":
		return "dynamocomponentdeployments"
	case "DynamoGraphDeployment":
		return "dynamographdeployments"
	case "DynamoGraphDeploymentRequest":
		return "dynamographdeploymentrequests"
	case "DynamoGraphDeploymentRun":
		return "dynamographdeploymentruns"
	case "DynamoGraphDeploymentCandidate":
		return "dynamographdeploymentcandidates"
	default:
		t.Fatalf("unsupported admission kind %q", kind)
		return ""
	}
}

func admissionGVK(t *testing.T, object runtime.Object) schema.GroupVersionKind {
	t.Helper()
	if gvk := object.GetObjectKind().GroupVersionKind(); !gvk.Empty() {
		return gvk
	}
	switch object.(type) {
	case *nvidiacomv1alpha1.DynamoComponentDeployment:
		return nvidiacomv1alpha1.DynamoComponentDeploymentGVK
	case *nvidiacomv1beta1.DynamoComponentDeployment:
		return nvidiacomv1beta1.DynamoComponentDeploymentGVK
	case *nvidiacomv1alpha1.DynamoGraphDeployment:
		return nvidiacomv1alpha1.DynamoGraphDeploymentGVK
	case *nvidiacomv1beta1.DynamoGraphDeployment:
		return nvidiacomv1beta1.DynamoGraphDeploymentGVK
	case *nvidiacomv1alpha1.DynamoGraphDeploymentRequest:
		return nvidiacomv1alpha1.DynamoGraphDeploymentRequestGVK
	case *nvidiacomv1beta1.DynamoGraphDeploymentRequest:
		return nvidiacomv1beta1.DynamoGraphDeploymentRequestGVK
	case *nvidiacomv1beta2.DynamoGraphDeploymentRequest:
		return nvidiacomv1beta2.DynamoGraphDeploymentRequestGVK
	case *nvidiacomv1beta2.DynamoGraphDeploymentRun:
		return nvidiacomv1beta2.DynamoGraphDeploymentRunGVK
	case *nvidiacomv1beta2.DynamoGraphDeploymentCandidate:
		return nvidiacomv1beta2.DynamoGraphDeploymentCandidateGVK
	default:
		t.Fatalf("unsupported admission object type %T", object)
		return schema.GroupVersionKind{}
	}
}

func admissionObject(
	t *testing.T,
	object runtime.Object,
	namespace string,
	mutate func(*testing.T, map[string]any),
) (*unstructured.Unstructured, string) {
	t.Helper()
	value, err := runtime.DefaultUnstructuredConverter.ToUnstructured(object)
	if err != nil {
		t.Fatalf("convert %T to unstructured: %v", object, err)
	}
	gvk := admissionGVK(t, object)
	value["apiVersion"] = gvk.GroupVersion().String()
	value["kind"] = gvk.Kind
	delete(value, "status")
	metadata, ok := value["metadata"].(map[string]any)
	if !ok {
		t.Fatalf("%T metadata is missing or not an object", object)
	}
	originalNamespace, _ := metadata["namespace"].(string)
	metadata["namespace"] = namespace
	delete(metadata, "resourceVersion")
	delete(metadata, "uid")
	delete(metadata, "generation")
	delete(metadata, "creationTimestamp")
	delete(metadata, "managedFields")
	if mutate != nil {
		mutate(t, value)
	}
	return &unstructured.Unstructured{Object: value}, originalNamespace
}

func seedAdmissionObject(
	t *testing.T,
	resourceClient dynamic.ResourceInterface,
	test admissionTestCase,
	namespace string,
) *unstructured.Unstructured {
	t.Helper()
	seedObject := test.oldObject
	if test.oldBeforeUpdate != nil {
		seedObject = test.oldBeforeUpdate
	}
	seed, _ := admissionObject(t, seedObject, namespace, nil)
	created, err := resourceClient.Create(t.Context(), seed, metav1.CreateOptions{})
	if err != nil {
		t.Fatalf("create old resource state: %v", err)
	}
	if test.oldBeforeUpdate != nil {
		before, _ := admissionObject(t, test.oldBeforeUpdate, namespace, nil)
		oldFixture, _ := admissionObject(t, test.oldObject, namespace, nil)
		old := applyAdmissionFixtureChanges(created, before, oldFixture)
		old.SetResourceVersion(created.GetResourceVersion())
		created, err = resourceClient.Update(t.Context(), old, metav1.UpdateOptions{})
		if err != nil {
			t.Fatalf("update old resource state: %v", err)
		}
	}
	status, found, err := unstructured.NestedMap(mustUnstructured(t, test.oldObject), "status")
	if err != nil {
		t.Fatalf("read old resource status: %v", err)
	}
	prunedStatus, nonZero := pruneZeroValues(status)
	if found && nonZero {
		if err := unstructured.SetNestedMap(created.Object, prunedStatus.(map[string]any), "status"); err != nil {
			t.Fatalf("set old resource status: %v", err)
		}
		created, err = resourceClient.UpdateStatus(t.Context(), created, metav1.UpdateOptions{})
		if err != nil {
			t.Fatalf("update old resource status: %v", err)
		}
	}
	return created
}

func applyAdmissionFixtureChanges(
	live *unstructured.Unstructured,
	oldFixture *unstructured.Unstructured,
	newFixture *unstructured.Unstructured,
) *unstructured.Unstructured {
	updated := live.DeepCopy()
	updated.Object = applyAdmissionFixtureValueChanges(
		updated.Object,
		oldFixture.Object,
		newFixture.Object,
	).(map[string]any)
	return updated
}

func applyAdmissionFixtureValueChanges(live, oldFixture, newFixture any) any {
	if reflect.DeepEqual(oldFixture, newFixture) {
		return runtime.DeepCopyJSONValue(live)
	}

	oldMap, oldIsMap := oldFixture.(map[string]any)
	newMap, newIsMap := newFixture.(map[string]any)
	liveMap, liveIsMap := live.(map[string]any)
	if oldIsMap && newIsMap && liveIsMap {
		updated := runtime.DeepCopyJSONValue(liveMap).(map[string]any)
		for key := range oldMap {
			if _, exists := newMap[key]; !exists {
				delete(updated, key)
			}
		}
		for key, newValue := range newMap {
			oldValue, existed := oldMap[key]
			if !existed {
				updated[key] = runtime.DeepCopyJSONValue(newValue)
				continue
			}
			updated[key] = applyAdmissionFixtureValueChanges(updated[key], oldValue, newValue)
		}
		return updated
	}

	oldList, oldIsList := oldFixture.([]any)
	newList, newIsList := newFixture.([]any)
	liveList, liveIsList := live.([]any)
	if oldIsList && newIsList && liveIsList {
		updated := make([]any, len(newList))
		for i, newValue := range newList {
			if i < len(oldList) && i < len(liveList) {
				updated[i] = applyAdmissionFixtureValueChanges(liveList[i], oldList[i], newValue)
				continue
			}
			updated[i] = runtime.DeepCopyJSONValue(newValue)
		}
		return updated
	}

	return runtime.DeepCopyJSONValue(newFixture)
}

func pruneZeroValues(value any) (any, bool) {
	switch value := value.(type) {
	case nil:
		return nil, false
	case bool:
		return value, value
	case string:
		return value, value != ""
	case int64:
		return value, value != 0
	case float64:
		return value, value != 0
	case []any:
		result := make([]any, 0, len(value))
		for _, item := range value {
			if pruned, ok := pruneZeroValues(item); ok {
				result = append(result, pruned)
			}
		}
		return result, len(result) > 0
	case map[string]any:
		result := make(map[string]any, len(value))
		for key, item := range value {
			if pruned, ok := pruneZeroValues(item); ok {
				result[key] = pruned
			}
		}
		return result, len(result) > 0
	default:
		return value, true
	}
}

func mustUnstructured(t *testing.T, object runtime.Object) map[string]any {
	t.Helper()
	value, err := runtime.DefaultUnstructuredConverter.ToUnstructured(object)
	if err != nil {
		t.Fatalf("convert %T to unstructured: %v", object, err)
	}
	return value
}

func createTestClusterTopology(t *testing.T, env *operatorenv.TestEnv) {
	t.Helper()

	t.Log("Create the DGD table's immutable cluster topology")
	topology := &grovev1alpha1.ClusterTopologyBinding{
		Name: "grove-topology",
		Spec: grovev1alpha1.ClusterTopologyBindingSpec{
			Levels: []grovev1alpha1.TopologyLevel{
				{Domain: grovev1alpha1.TopologyDomainZone, Key: "topology.kubernetes.io/zone"},
				{Domain: grovev1alpha1.TopologyDomainRack, Key: "nvidia.com/rack"},
			},
		},
	}
	if err := env.Client().Create(t.Context(), topology); err != nil {
		t.Fatalf("create cluster topology: %v", err)
	}
	key := client.ObjectKeyFromObject(topology)

	// Observe deletion before another test invocation can reuse this cluster-scoped name.
	t.Cleanup(func() {
		ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		if err := env.Client().Delete(ctx, topology); err != nil {
			t.Errorf("delete cluster topology: %v", err)
			return
		}
		if err := wait.PollUntilContextCancel(ctx, 10*time.Millisecond, true, func(ctx context.Context) (bool, error) {
			err := admissionReader.Get(ctx, key, &grovev1alpha1.ClusterTopologyBinding{})
			return apierrors.IsNotFound(err), client.IgnoreNotFound(err)
		}); err != nil {
			t.Errorf("wait for deleted cluster topology to leave webhook cache: %v", err)
		}
	})

	t.Log("Wait for the webhook cache to observe this exact topology incarnation")
	if err := wait.PollUntilContextTimeout(t.Context(), 10*time.Millisecond, 10*time.Second, true,
		func(ctx context.Context) (bool, error) {
			observed := &grovev1alpha1.ClusterTopologyBinding{}
			err := admissionReader.Get(ctx, key, observed)
			return err == nil && observed.UID == topology.UID, client.IgnoreNotFound(err)
		}); err != nil {
		t.Fatalf("wait for created cluster topology in webhook cache: %v", err)
	}
}

func expectedAdmissionErrors(t *testing.T, test admissionTestCase) []string {
	t.Helper()
	categories := 0
	if test.wantSchemaError != "" {
		categories++
	}
	if test.wantCELError != "" {
		categories++
	}
	if test.wantStatusError != "" {
		categories++
	}
	if len(test.wantAdmissionErrs) != 0 {
		categories++
	}
	if len(test.wantWebhookErrors) != 0 {
		categories++
	}
	if len(test.wantFieldErrors) != 0 {
		categories++
	}
	if categories > 1 {
		t.Fatal("one admission stage cannot have multiple error expectations")
	}
	if test.wantSchemaError != "" {
		return []string{test.wantSchemaError}
	}
	if test.wantCELError != "" {
		return []string{test.wantCELError}
	}
	if len(test.wantAdmissionErrs) != 0 {
		return test.wantAdmissionErrs
	}
	if len(test.wantFieldErrors) != 0 {
		messages := make([]string, len(test.wantFieldErrors))
		for i, err := range test.wantFieldErrors {
			messages[i] = err.Error()
		}
		return messages
	}
	return test.wantWebhookErrors
}

func assertAdmissionFieldErrors(t *testing.T, err error, want field.ErrorList) {
	t.Helper()
	status, ok := err.(apierrors.APIStatus)
	if !ok || status.Status().Details == nil {
		t.Fatalf("admission error = %T %v, want typed field causes", err, err)
	}

	// Compare cause types and paths as well as messages, preserving traversal order.
	causes := make([]metav1.StatusCause, len(want))
	for i, expected := range want {
		causes[i] = metav1.StatusCause{
			Type: metav1.CauseType(expected.Type), Field: expected.Field, Message: expected.ErrorBody(),
		}
	}
	if got := status.Status().Details.Causes; !reflect.DeepEqual(got, causes) {
		t.Fatalf("admission field causes = %#v, want %#v", got, causes)
	}
}

func assertAdmissionStatusError(t *testing.T, err error, want string, wantCode int32) {
	t.Helper()
	if err == nil {
		t.Fatalf("admission error = nil, want status error containing %q", want)
	}
	statusError, ok := err.(interface{ Status() metav1.Status })
	if !ok {
		t.Fatalf("admission error = %T %v, want Kubernetes status error", err, err)
	}
	if message := statusError.Status().Message; !strings.Contains(message, want) {
		t.Fatalf("admission status error = %q, want substring %q", message, want)
	}
	if wantCode != 0 && statusError.Status().Code != wantCode {
		t.Fatalf("admission status code = %d, want %d", statusError.Status().Code, wantCode)
	}
}

func assertAdmissionErrors(t *testing.T, err error, want []string, notWant string) {
	t.Helper()
	if len(want) == 0 {
		if err != nil {
			t.Fatalf("admission error = %v, want none", err)
		}
		return
	}
	if err == nil {
		t.Fatalf("admission error = nil, want %v", want)
	}
	if notWant != "" && strings.Contains(err.Error(), notWant) {
		t.Fatalf("admission error = %q, must not contain %q", err, notWant)
	}
	status, ok := err.(interface{ Status() metav1.Status })
	if !ok {
		t.Fatalf("admission error = %T %v, want Kubernetes status error", err, err)
	}
	details := status.Status().Details
	if details == nil {
		t.Fatalf("admission error = %v, want field causes", err)
	}
	got := make([]string, 0, len(details.Causes))
	for _, cause := range details.Causes {
		if (cause.Field == "" || cause.Field == "<nil>") && strings.Contains(cause.Message, "some validation rules were not checked because the object was invalid") {
			continue
		}
		if cause.Field == "" {
			t.Fatalf("admission cause = %#v, want field path", cause)
		}
		message := strings.Replace(cause.Message, `Invalid value: "object": `, "Invalid value: ", 1)
		message = strings.Replace(message, `Invalid value: "array": `, "Invalid value: ", 1)
		got = append(got, fmt.Sprintf("%s: %s", cause.Field, message))
	}
	if !slices.Equal(got, want) {
		t.Fatalf("admission errors = %v, want %v; full error: %v", got, want, err)
	}
}

func rewriteExpectedNamespace(values []string, oldNamespace, newNamespace string) []string {
	if oldNamespace == "" || oldNamespace == newNamespace {
		return values
	}
	rewritten := make([]string, len(values))
	for i, value := range values {
		rewritten[i] = strings.ReplaceAll(value, oldNamespace+"-", newNamespace+"-")
	}
	return rewritten
}

type warningRecorder struct {
	mu       sync.Mutex
	warnings []string
}

func (r *warningRecorder) HandleWarningHeader(code int, _ string, message string) {
	if code != 299 {
		return
	}
	if strings.HasPrefix(message, "nvidia.com/v1alpha1 ") && strings.Contains(message, " is deprecated; use nvidia.com/v1beta1 ") {
		return
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	r.warnings = append(r.warnings, message)
}

func (r *warningRecorder) clear() {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.warnings = nil
}

func (r *warningRecorder) list() []string {
	r.mu.Lock()
	defer r.mu.Unlock()
	return slices.Clone(r.warnings)
}
