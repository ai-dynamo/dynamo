/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package controller

import (
	"context"
	"errors"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/tools/events"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"

	configv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/config/v1alpha1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	commonController "github.com/ai-dynamo/dynamo/deploy/operator/internal/controller_common"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/frontendadmission"
)

const (
	frontendAdmissionTestNamespace = "inference"
	frontendAdmissionTestGraph     = "graph"
	frontendAdmissionTestWorker    = "worker-0"
)

// frontendAdmissionTestProber answers admission probes from a table keyed by frontend address.
type frontendAdmissionTestProber struct {
	answers map[string]frontendadmission.Answer
	errs    map[string]error

	mu     sync.Mutex
	probed []string
}

func (p *frontendAdmissionTestProber) Probe(_ context.Context, address string, _ uint64) (frontendadmission.Answer, error) {
	p.mu.Lock()
	p.probed = append(p.probed, address)
	p.mu.Unlock()

	answer, known := p.answers[address]
	if !known {
		return frontendadmission.Unreachable, errors.New("the test has no answer for " + address)
	}
	return answer, p.errs[address]
}

// frontendAdmissionGatedWorker describes a running worker Pod that declares the frontend
// readiness gate and that the kubelet holds unready.
func frontendAdmissionGatedWorker(name string, uid types.UID) *corev1.Pod {
	return &corev1.Pod{
		Name:      name,
		Namespace: frontendAdmissionTestNamespace,
		UID:       uid,
		Labels: map[string]string{
			consts.KubeLabelDynamoGraphDeploymentName: frontendAdmissionTestGraph,
			consts.KubeLabelDynamoComponentType:       consts.ComponentTypeWorker,
		},
		Spec: corev1.PodSpec{
			ReadinessGates: []corev1.PodReadinessGate{{ConditionType: consts.KubePodConditionDynamoFrontendAdmitted}},
		},
		Status: corev1.PodStatus{
			Phase: corev1.PodRunning,
			Conditions: []corev1.PodCondition{
				{Type: corev1.ContainersReady, Status: corev1.ConditionTrue},
				{Type: corev1.PodReady, Status: corev1.ConditionFalse, Reason: "ReadinessGatesNotReady"},
			},
		},
	}
}

// frontendAdmissionFrontend describes a running frontend Pod of the test graph.
func frontendAdmissionFrontend(name, podIP string) *corev1.Pod {
	return &corev1.Pod{
		Name:      name,
		Namespace: frontendAdmissionTestNamespace,
		Labels: map[string]string{
			consts.KubeLabelDynamoGraphDeploymentName: frontendAdmissionTestGraph,
			consts.KubeLabelDynamoComponentType:       consts.ComponentTypeFrontend,
		},
		Status: corev1.PodStatus{Phase: corev1.PodRunning, PodIP: podIP},
	}
}

// frontendAdmissionWorkerMetadata describes the DynamoWorkerMetadata of the test worker Pod as
// the worker process of the Pod with ownerUID wrote it, with one endpoint record for each
// instance ID.
func frontendAdmissionWorkerMetadata(ownerUID types.UID, instanceIDs ...int64) *unstructured.Unstructured {
	endpoints := map[string]any{}
	for i, instanceID := range instanceIDs {
		endpoints["ns/component/endpoint-"+string(rune('a'+i))] = map[string]any{"instance_id": instanceID}
	}
	metadata := &unstructured.Unstructured{Object: map[string]any{
		"spec": map[string]any{"data": map[string]any{"endpoints": endpoints}},
	}}
	metadata.SetGroupVersionKind(dynamoWorkerMetadataGVK)
	metadata.SetNamespace(frontendAdmissionTestNamespace)
	metadata.SetName(frontendAdmissionTestWorker)
	metadata.SetOwnerReferences([]metav1.OwnerReference{{APIVersion: "v1", Kind: "Pod", Name: frontendAdmissionTestWorker, UID: ownerUID}})
	return metadata
}

func frontendAdmissionTestScheme(t *testing.T) *runtime.Scheme {
	t.Helper()
	scheme := runtime.NewScheme()
	require.NoError(t, corev1.AddToScheme(scheme))
	scheme.AddKnownTypeWithName(dynamoWorkerMetadataGVK, &unstructured.Unstructured{})
	return scheme
}

func TestFrontendAdmissionReconcile(t *testing.T) {
	now := time.Date(2026, 12, 3, 10, 0, 0, 0, time.UTC)
	const worker = frontendAdmissionTestWorker
	const workerUID = types.UID("worker-uid")

	tests := []struct {
		name string
		// mutateWorker changes the gated worker Pod before the test stores it.
		mutateWorker func(pod *corev1.Pod)
		objects      []client.Object
		answers      map[string]frontendadmission.Answer
		errs         map[string]error
		restricted   string

		wantStatus          corev1.ConditionStatus
		wantReason          string
		wantMessageContains []string
		wantNoCondition     bool
		wantRequeue         time.Duration
		wantProbed          []string
		wantEventContains   string
	}{
		{
			name: "a Pod without the gate is left alone",
			mutateWorker: func(pod *corev1.Pod) {
				pod.Spec.ReadinessGates = nil
			},
			objects:         []client.Object{frontendAdmissionWorkerMetadata(workerUID, 7), frontendAdmissionFrontend("frontend-a", "10.0.0.1")},
			wantNoCondition: true,
		},
		{
			name: "a Pod that is being deleted is left alone",
			mutateWorker: func(pod *corev1.Pod) {
				deleted := metav1.NewTime(now)
				pod.DeletionTimestamp = &deleted
				pod.Finalizers = []string{"test.example/finalizer"}
			},
			objects:         []client.Object{frontendAdmissionWorkerMetadata(workerUID, 7), frontendAdmissionFrontend("frontend-a", "10.0.0.1")},
			wantNoCondition: true,
		},
		{
			name: "a Pod outside the operator's namespace is left alone",
			objects: []client.Object{
				frontendAdmissionWorkerMetadata(workerUID, 7),
				frontendAdmissionFrontend("frontend-a", "10.0.0.1"),
			},
			restricted:      "another-namespace",
			wantNoCondition: true,
		},
		{
			name: "an admitted Pod is not asked again",
			mutateWorker: func(pod *corev1.Pod) {
				pod.Status.Conditions = append(pod.Status.Conditions, corev1.PodCondition{
					Type: consts.KubePodConditionDynamoFrontendAdmitted, Status: corev1.ConditionTrue, Reason: frontendAdmissionReasonAdmitted,
				})
			},
			objects:    []client.Object{frontendAdmissionWorkerMetadata(workerUID, 7), frontendAdmissionFrontend("frontend-a", "10.0.0.1")},
			answers:    map[string]frontendadmission.Answer{"10.0.0.1:8000": frontendadmission.NotAdmitted},
			wantStatus: corev1.ConditionTrue,
			wantReason: frontendAdmissionReasonAdmitted,
		},
		{
			name:        "a worker that has not registered waits",
			objects:     []client.Object{frontendAdmissionFrontend("frontend-a", "10.0.0.1")},
			wantStatus:  corev1.ConditionFalse,
			wantReason:  frontendAdmissionReasonWorkerNotRegistered,
			wantRequeue: frontendAdmissionMinRequeue,
		},
		{
			name: "metadata of an earlier Pod of the same name does not count",
			objects: []client.Object{
				frontendAdmissionWorkerMetadata("previous-uid", 7),
				frontendAdmissionFrontend("frontend-a", "10.0.0.1"),
			},
			answers:     map[string]frontendadmission.Answer{"10.0.0.1:8000": frontendadmission.Admitted},
			wantStatus:  corev1.ConditionFalse,
			wantReason:  frontendAdmissionReasonWorkerNotRegistered,
			wantRequeue: frontendAdmissionMinRequeue,
		},
		{
			name: "a graph with no running frontend admits at once",
			objects: []client.Object{
				frontendAdmissionWorkerMetadata(workerUID, 7),
				func() *corev1.Pod {
					pending := frontendAdmissionFrontend("frontend-pending", "")
					pending.Status.Phase = corev1.PodPending
					return pending
				}(),
				func() *corev1.Pod {
					terminating := frontendAdmissionFrontend("frontend-terminating", "10.0.0.2")
					deleted := metav1.NewTime(now)
					terminating.DeletionTimestamp = &deleted
					terminating.Finalizers = []string{"test.example/finalizer"}
					return terminating
				}(),
				func() *corev1.Pod {
					other := frontendAdmissionFrontend("frontend-of-another-graph", "10.0.0.3")
					other.Labels[consts.KubeLabelDynamoGraphDeploymentName] = "another-graph"
					return other
				}(),
			},
			wantStatus:        corev1.ConditionTrue,
			wantReason:        frontendAdmissionReasonNoFrontends,
			wantEventContains: "Normal NoFrontends",
		},
		{
			name: "the gate opens when every running frontend has admitted the worker",
			objects: []client.Object{
				frontendAdmissionWorkerMetadata(workerUID, 7),
				frontendAdmissionFrontend("frontend-a", "10.0.0.1"),
				frontendAdmissionFrontend("frontend-b", "10.0.0.2"),
			},
			answers: map[string]frontendadmission.Answer{
				"10.0.0.1:8000": frontendadmission.Admitted,
				"10.0.0.2:8000": frontendadmission.Admitted,
			},
			wantStatus:          corev1.ConditionTrue,
			wantReason:          frontendAdmissionReasonAdmitted,
			wantMessageContains: []string{"All 2 running frontend Pods"},
			wantProbed:          []string{"10.0.0.1:8000", "10.0.0.2:8000"},
			wantEventContains:   "Normal FrontendsAdmitted",
		},
		{
			name: "one frontend that has not admitted the worker keeps the gate closed",
			objects: []client.Object{
				frontendAdmissionWorkerMetadata(workerUID, 7),
				frontendAdmissionFrontend("frontend-a", "10.0.0.1"),
				frontendAdmissionFrontend("frontend-b", "10.0.0.2"),
			},
			answers: map[string]frontendadmission.Answer{
				"10.0.0.1:8000": frontendadmission.Admitted,
				"10.0.0.2:8000": frontendadmission.NotAdmitted,
			},
			wantStatus:          corev1.ConditionFalse,
			wantReason:          frontendAdmissionReasonWaiting,
			wantMessageContains: []string{"Waiting for 1 of 2", "frontend-b (has not admitted the worker yet)"},
			wantRequeue:         frontendAdmissionMinRequeue,
		},
		{
			name: "a frontend without the admission route is reported",
			objects: []client.Object{
				frontendAdmissionWorkerMetadata(workerUID, 7),
				frontendAdmissionFrontend("frontend-a", "10.0.0.1"),
			},
			answers:             map[string]frontendadmission.Answer{"10.0.0.1:8000": frontendadmission.Unsupported},
			wantStatus:          corev1.ConditionFalse,
			wantReason:          frontendAdmissionReasonUnsupported,
			wantMessageContains: []string{"frontend-a (does not serve the admission route"},
			wantRequeue:         frontendAdmissionMinRequeue,
			wantEventContains:   "Warning FrontendUnsupported",
		},
		{
			name: "a frontend that does not answer is reported with the cause",
			objects: []client.Object{
				frontendAdmissionWorkerMetadata(workerUID, 7),
				frontendAdmissionFrontend("frontend-a", "10.0.0.1"),
			},
			answers:             map[string]frontendadmission.Answer{"10.0.0.1:8000": frontendadmission.Unreachable},
			errs:                map[string]error{"10.0.0.1:8000": errors.New("connection refused")},
			wantStatus:          corev1.ConditionFalse,
			wantReason:          frontendAdmissionReasonUnreachable,
			wantMessageContains: []string{"frontend-a (probe failed: connection refused)"},
			wantRequeue:         frontendAdmissionMinRequeue,
			wantEventContains:   "Warning FrontendUnreachable",
		},
		{
			name: "the frontend is asked on its container port named http",
			objects: []client.Object{
				frontendAdmissionWorkerMetadata(workerUID, 7),
				func() *corev1.Pod {
					frontend := frontendAdmissionFrontend("frontend-a", "10.0.0.1")
					frontend.Spec.Containers = []corev1.Container{{
						Name:  consts.MainContainerName,
						Ports: []corev1.ContainerPort{{Name: "metrics", ContainerPort: 9090}, {Name: consts.DynamoContainerPortName, ContainerPort: 9000}},
					}}
					return frontend
				}(),
			},
			answers:           map[string]frontendadmission.Answer{"10.0.0.1:9000": frontendadmission.Admitted},
			wantStatus:        corev1.ConditionTrue,
			wantReason:        frontendAdmissionReasonAdmitted,
			wantProbed:        []string{"10.0.0.1:9000"},
			wantEventContains: "Normal FrontendsAdmitted",
		},
		{
			name: "a pending Pod keeps the start of its wait and is asked less often",
			mutateWorker: func(pod *corev1.Pod) {
				pod.Status.Conditions = append(pod.Status.Conditions, corev1.PodCondition{
					Type:               consts.KubePodConditionDynamoFrontendAdmitted,
					Status:             corev1.ConditionFalse,
					Reason:             frontendAdmissionReasonWaiting,
					Message:            "Waiting for 1 of 1 running frontend Pods: frontend-a (has not admitted the worker yet).",
					LastTransitionTime: metav1.NewTime(now.Add(-80 * time.Second)),
				})
			},
			objects: []client.Object{
				frontendAdmissionWorkerMetadata(workerUID, 7),
				frontendAdmissionFrontend("frontend-a", "10.0.0.1"),
			},
			answers:     map[string]frontendadmission.Answer{"10.0.0.1:8000": frontendadmission.NotAdmitted},
			wantStatus:  corev1.ConditionFalse,
			wantReason:  frontendAdmissionReasonWaiting,
			wantRequeue: 10 * time.Second,
		},
		{
			name: "a gate that stays closed is reported once",
			mutateWorker: func(pod *corev1.Pod) {
				pod.Status.Conditions = append(pod.Status.Conditions, corev1.PodCondition{
					Type:               consts.KubePodConditionDynamoFrontendAdmitted,
					Status:             corev1.ConditionFalse,
					Reason:             frontendAdmissionReasonWaiting,
					Message:            "Waiting for 1 of 1 running frontend Pods: frontend-a (has not admitted the worker yet).",
					LastTransitionTime: metav1.NewTime(now.Add(-6 * time.Minute)),
				})
			},
			objects: []client.Object{
				frontendAdmissionWorkerMetadata(workerUID, 7),
				frontendAdmissionFrontend("frontend-a", "10.0.0.1"),
			},
			answers:             map[string]frontendadmission.Answer{"10.0.0.1:8000": frontendadmission.NotAdmitted},
			wantStatus:          corev1.ConditionFalse,
			wantReason:          frontendAdmissionReasonWaiting,
			wantMessageContains: []string{"Admission has been pending for more than 5m0s."},
			wantRequeue:         frontendAdmissionMaxRequeue,
			wantEventContains:   "Warning FrontendAdmissionStalled",
		},
		{
			name: "a stall that was reported is not reported again",
			mutateWorker: func(pod *corev1.Pod) {
				pod.Status.Conditions = append(pod.Status.Conditions, corev1.PodCondition{
					Type:               consts.KubePodConditionDynamoFrontendAdmitted,
					Status:             corev1.ConditionFalse,
					Reason:             frontendAdmissionReasonWaiting,
					Message:            "Waiting for 1 of 1 running frontend Pods: frontend-a (has not admitted the worker yet)." + frontendAdmissionStalledNote,
					LastTransitionTime: metav1.NewTime(now.Add(-7 * time.Minute)),
				})
			},
			objects: []client.Object{
				frontendAdmissionWorkerMetadata(workerUID, 7),
				frontendAdmissionFrontend("frontend-a", "10.0.0.1"),
			},
			answers:     map[string]frontendadmission.Answer{"10.0.0.1:8000": frontendadmission.NotAdmitted},
			wantStatus:  corev1.ConditionFalse,
			wantReason:  frontendAdmissionReasonWaiting,
			wantRequeue: frontendAdmissionMaxRequeue,
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			t.Log("Store the gated worker Pod and the objects of the scenario")
			pod := frontendAdmissionGatedWorker(worker, workerUID)
			if test.mutateWorker != nil {
				test.mutateWorker(pod)
			}
			stored := pod.DeepCopy()
			c := fake.NewClientBuilder().
				WithScheme(frontendAdmissionTestScheme(t)).
				WithStatusSubresource(&corev1.Pod{}).
				WithObjects(append([]client.Object{pod}, test.objects...)...).
				Build()
			prober := &frontendAdmissionTestProber{answers: test.answers, errs: test.errs}
			recorder := events.NewFakeRecorder(4)
			reconciler := &FrontendAdmissionReconciler{
				Client:        c,
				Config:        &configv1alpha1.OperatorConfiguration{Namespace: configv1alpha1.NamespaceConfiguration{Restricted: test.restricted}},
				RuntimeConfig: &commonController.RuntimeConfig{},
				Recorder:      recorder,
				Prober:        prober,
				Now:           func() time.Time { return now },
			}

			t.Log("Reconcile the worker Pod")
			result, err := reconciler.Reconcile(context.Background(), ctrl.Request{NamespacedName: client.ObjectKeyFromObject(pod)})
			require.NoError(t, err)
			assert.Equal(t, test.wantRequeue, result.RequeueAfter)

			t.Log("Check the admission condition and that the other conditions are kept")
			var got corev1.Pod
			require.NoError(t, c.Get(context.Background(), client.ObjectKeyFromObject(pod), &got))
			condition := frontendAdmittedCondition(&got)
			if test.wantNoCondition {
				assert.Nil(t, condition)
			} else {
				require.NotNil(t, condition)
				assert.Equal(t, test.wantStatus, condition.Status)
				assert.Equal(t, test.wantReason, condition.Reason)
				for _, part := range test.wantMessageContains {
					assert.Contains(t, condition.Message, part)
				}
				if storedCondition := frontendAdmittedCondition(stored); storedCondition != nil && storedCondition.Status == condition.Status {
					assert.True(t, storedCondition.LastTransitionTime.Equal(&condition.LastTransitionTime), "the start of the wait must not move")
				}
			}
			for _, kept := range []corev1.PodConditionType{corev1.ContainersReady, corev1.PodReady} {
				assert.Contains(t, podConditionTypes(got.Status.Conditions), kept)
			}

			t.Log("Check which frontends were asked and which event was emitted")
			if test.wantProbed != nil {
				assert.ElementsMatch(t, test.wantProbed, prober.probed)
			}
			if test.wantNoCondition || test.wantReason == frontendAdmissionReasonWorkerNotRegistered {
				assert.Empty(t, prober.probed)
			}
			select {
			case event := <-recorder.Events:
				require.NotEmpty(t, test.wantEventContains, "unexpected event %q", event)
				assert.Contains(t, event, test.wantEventContains)
			default:
				assert.Empty(t, test.wantEventContains, "the expected event was not emitted")
			}
		})
	}
}

func podConditionTypes(conditions []corev1.PodCondition) []corev1.PodConditionType {
	conditionTypes := make([]corev1.PodConditionType, 0, len(conditions))
	for _, condition := range conditions {
		conditionTypes = append(conditionTypes, condition.Type)
	}
	return conditionTypes
}

func TestFrontendAdmissionNeedsEveryInstanceOfTheWorker(t *testing.T) {
	now := time.Date(2026, 12, 3, 10, 0, 0, 0, time.UTC)

	t.Log("Store a worker that registered two instances and one frontend that has admitted only the first")
	pod := frontendAdmissionGatedWorker(frontendAdmissionTestWorker, "worker-uid")
	c := fake.NewClientBuilder().
		WithScheme(frontendAdmissionTestScheme(t)).
		WithStatusSubresource(&corev1.Pod{}).
		WithObjects(pod, frontendAdmissionWorkerMetadata("worker-uid", 7, 8), frontendAdmissionFrontend("frontend-a", "10.0.0.1")).
		Build()
	prober := &frontendAdmissionInstanceProber{admitted: map[uint64]bool{7: true}}
	reconciler := &FrontendAdmissionReconciler{
		Client:        c,
		Config:        &configv1alpha1.OperatorConfiguration{},
		RuntimeConfig: &commonController.RuntimeConfig{},
		Prober:        prober,
		Now:           func() time.Time { return now },
	}

	t.Log("Reconcile and check that the gate stays closed")
	_, err := reconciler.Reconcile(context.Background(), ctrl.Request{NamespacedName: client.ObjectKeyFromObject(pod)})
	require.NoError(t, err)
	var pending corev1.Pod
	require.NoError(t, c.Get(context.Background(), client.ObjectKeyFromObject(pod), &pending))
	require.NotNil(t, frontendAdmittedCondition(&pending))
	assert.Equal(t, corev1.ConditionFalse, frontendAdmittedCondition(&pending).Status)

	t.Log("Let the frontend admit the second instance, reconcile, and check that the gate opens")
	prober.admitted[8] = true
	_, err = reconciler.Reconcile(context.Background(), ctrl.Request{NamespacedName: client.ObjectKeyFromObject(pod)})
	require.NoError(t, err)
	var admitted corev1.Pod
	require.NoError(t, c.Get(context.Background(), client.ObjectKeyFromObject(pod), &admitted))
	assert.Equal(t, corev1.ConditionTrue, frontendAdmittedCondition(&admitted).Status)
}

// frontendAdmissionInstanceProber answers by instance ID.
type frontendAdmissionInstanceProber struct {
	admitted map[uint64]bool
}

func (p *frontendAdmissionInstanceProber) Probe(_ context.Context, _ string, instanceID uint64) (frontendadmission.Answer, error) {
	if p.admitted[instanceID] {
		return frontendadmission.Admitted, nil
	}
	return frontendadmission.NotAdmitted, nil
}

func TestFrontendAdmissionRequeueAfter(t *testing.T) {
	tests := []struct {
		pending time.Duration
		want    time.Duration
	}{
		{pending: 0, want: time.Second},
		{pending: 8 * time.Second, want: time.Second},
		{pending: 40 * time.Second, want: 5 * time.Second},
		{pending: 2 * time.Minute, want: 15 * time.Second},
		{pending: 4 * time.Minute, want: 30 * time.Second},
		{pending: time.Hour, want: 30 * time.Second},
	}
	for _, test := range tests {
		assert.Equal(t, test.want, frontendAdmissionRequeueAfter(test.pending), "pending %s", test.pending)
	}
}

func TestFrontendAdmissionEnqueuesThePendingWorkersOfAFrontend(t *testing.T) {
	t.Log("Store one pending worker, one admitted worker, and one pending worker of another graph")
	pending := frontendAdmissionGatedWorker("worker-pending", "uid-pending")
	admitted := frontendAdmissionGatedWorker("worker-admitted", "uid-admitted")
	admitted.Status.Conditions = append(admitted.Status.Conditions, corev1.PodCondition{
		Type: consts.KubePodConditionDynamoFrontendAdmitted, Status: corev1.ConditionTrue,
	})
	other := frontendAdmissionGatedWorker("worker-of-another-graph", "uid-other")
	other.Labels[consts.KubeLabelDynamoGraphDeploymentName] = "another-graph"
	frontend := frontendAdmissionFrontend("frontend-a", "10.0.0.1")
	c := fake.NewClientBuilder().
		WithScheme(frontendAdmissionTestScheme(t)).
		WithObjects(pending, admitted, other, frontend).
		Build()
	reconciler := &FrontendAdmissionReconciler{Client: c}

	t.Log("Map a change of the frontend to reconcile requests")
	requests := reconciler.workersAwaitingFrontend(context.Background(), frontend)

	t.Log("Check that only the pending worker of the frontend's graph is asked again")
	require.Len(t, requests, 1)
	assert.Equal(t, client.ObjectKeyFromObject(pending), requests[0].NamespacedName)
}
