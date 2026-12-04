/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package controller

import (
	"context"
	"encoding/json"
	"fmt"
	"net"
	"slices"
	"strconv"
	"strings"
	"time"

	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/tools/events"
	"k8s.io/client-go/util/workqueue"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/builder"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/handler"
	"sigs.k8s.io/controller-runtime/pkg/log"
	"sigs.k8s.io/controller-runtime/pkg/predicate"
	"sigs.k8s.io/controller-runtime/pkg/reconcile"

	configv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/config/v1alpha1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	commonController "github.com/ai-dynamo/dynamo/deploy/operator/internal/controller_common"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/frontendadmission"
)

const (
	frontendAdmissionControllerName = "frontend-admission"

	// Reasons of the nvidia.com/dynamo-frontend-admitted Pod condition.
	frontendAdmissionReasonAdmitted            = "FrontendsAdmitted"
	frontendAdmissionReasonNoFrontends         = "NoFrontends"
	frontendAdmissionReasonWorkerNotRegistered = "WorkerNotRegistered"
	frontendAdmissionReasonWaiting             = "WaitingForFrontends"
	frontendAdmissionReasonUnsupported         = "FrontendUnsupported"
	frontendAdmissionReasonUnreachable         = "FrontendUnreachable"

	// frontendAdmissionReasonStalled is the reason of the Warning event for a gate that stays closed.
	frontendAdmissionReasonStalled = "FrontendAdmissionStalled"

	// A pending Pod is asked again after an eighth of the time it has waited, within these bounds.
	frontendAdmissionMinRequeue = time.Second
	frontendAdmissionMaxRequeue = 30 * time.Second

	// frontendAdmissionStallThreshold is how long a gate stays closed before the controller warns.
	frontendAdmissionStallThreshold = 5 * time.Minute

	// frontendAdmissionStalledNote marks a condition message whose stall the controller has reported.
	frontendAdmissionStalledNote = " Admission has been pending for more than 5m0s."

	// frontendAdmissionMaxNamedFrontends bounds the frontend Pods that a condition message names.
	frontendAdmissionMaxNamedFrontends = 5
)

// dynamoWorkerMetadataGVK identifies the resource that a worker writes for Kubernetes discovery.
var dynamoWorkerMetadataGVK = schema.GroupVersionKind{Group: "nvidia.com", Version: "v1alpha1", Kind: "DynamoWorkerMetadata"}

// FrontendAdmissionReconciler opens the readiness gate nvidia.com/dynamo-frontend-admitted of
// worker Pods. A Pod that declares the gate stays unready until every running frontend Pod of
// the same DynamoGraphDeployment answers that it has admitted the worker in that Pod. The
// condition is never set back to False once it is True.
type FrontendAdmissionReconciler struct {
	client.Client
	Config        *configv1alpha1.OperatorConfiguration
	RuntimeConfig *commonController.RuntimeConfig
	Recorder      events.EventRecorder
	// Prober asks a frontend Pod whether it has admitted a worker instance.
	Prober frontendadmission.Prober
	// Now reads the clock that dates the condition and paces the retries.
	Now func() time.Time
}

// frontendAdmissionVerdict is what the frontends of a worker Pod said about it.
type frontendAdmissionVerdict struct {
	admitted bool
	reason   string
	message  string
}

// frontendTarget is one frontend Pod that must admit the worker.
type frontendTarget struct {
	name    string
	address string
}

// frontendAnswer is what one frontend Pod said about the worker.
type frontendAnswer struct {
	answer frontendadmission.Answer
	err    error
}

// +kubebuilder:rbac:groups="",resources=pods,verbs=get;list;watch
// +kubebuilder:rbac:groups="",resources=pods/status,verbs=patch
// +kubebuilder:rbac:groups=nvidia.com,resources=dynamoworkermetadatas,verbs=get;list;watch

func (r *FrontendAdmissionReconciler) Reconcile(ctx context.Context, req ctrl.Request) (ctrl.Result, error) {
	var pod corev1.Pod
	if err := r.Get(ctx, req.NamespacedName, &pod); err != nil {
		return ctrl.Result{}, client.IgnoreNotFound(err)
	}

	// A requeued request does not pass the event filter again, so the namespace is checked here too.
	if !commonController.NamespaceAllowed(r.Config, r.RuntimeConfig, &pod, pod.Namespace) || !awaitsFrontendAdmission(&pod) {
		return ctrl.Result{}, nil
	}

	verdict, err := r.askFrontends(ctx, &pod)
	if err != nil {
		return ctrl.Result{}, err
	}

	pending, err := r.recordFrontendAdmission(ctx, &pod, verdict)
	if err != nil {
		return ctrl.Result{}, err
	}
	if verdict.admitted {
		return ctrl.Result{}, nil
	}
	return ctrl.Result{RequeueAfter: frontendAdmissionRequeueAfter(pending)}, nil
}

// awaitsFrontendAdmission reports whether pod declares the frontend readiness gate, is not
// being deleted, and has not been admitted yet. pod must not be nil.
func awaitsFrontendAdmission(pod *corev1.Pod) bool {
	declaresGate := slices.ContainsFunc(pod.Spec.ReadinessGates, func(gate corev1.PodReadinessGate) bool {
		return gate.ConditionType == consts.KubePodConditionDynamoFrontendAdmitted
	})
	if !declaresGate || pod.DeletionTimestamp != nil {
		return false
	}

	condition := frontendAdmittedCondition(pod)
	return condition == nil || condition.Status != corev1.ConditionTrue
}

// frontendAdmittedCondition returns the stored admission condition of pod, or nil when the
// controller has not written one yet. pod must not be nil.
func frontendAdmittedCondition(pod *corev1.Pod) *corev1.PodCondition {
	for i := range pod.Status.Conditions {
		if pod.Status.Conditions[i].Type == consts.KubePodConditionDynamoFrontendAdmitted {
			return &pod.Status.Conditions[i]
		}
	}
	return nil
}

// askFrontends asks every required frontend whether it has admitted the worker in pod.
func (r *FrontendAdmissionReconciler) askFrontends(ctx context.Context, pod *corev1.Pod) (frontendAdmissionVerdict, error) {
	instanceIDs, err := r.workerInstanceIDs(ctx, pod)
	if err != nil {
		return frontendAdmissionVerdict{}, err
	}
	if len(instanceIDs) == 0 {
		return frontendAdmissionVerdict{
			reason:  frontendAdmissionReasonWorkerNotRegistered,
			message: "The worker in this Pod has not registered an endpoint with Kubernetes discovery yet.",
		}, nil
	}

	frontends, err := r.requiredFrontends(ctx, pod)
	if err != nil {
		return frontendAdmissionVerdict{}, err
	}
	if len(frontends) == 0 {
		return frontendAdmissionVerdict{
			admitted: true,
			reason:   frontendAdmissionReasonNoFrontends,
			message:  "No frontend Pod of the DynamoGraphDeployment is running, so no frontend was asked.",
		}, nil
	}

	// Ask the frontends side by side: one slow frontend must not delay the others.
	answers := make([]frontendAnswer, len(frontends))
	workqueue.ParallelizeUntil(ctx, frontendadmission.MaxConcurrentProbes, len(frontends), func(i int) {
		answers[i] = r.askFrontend(ctx, frontends[i], instanceIDs)
	})
	return summarizeFrontendAnswers(frontends, answers), nil
}

// workerInstanceIDs returns the Dynamo instance IDs that the worker in pod registered, sorted.
// It returns none while the worker has not written its DynamoWorkerMetadata, and while the
// metadata of that name still belongs to an earlier Pod of the same name.
func (r *FrontendAdmissionReconciler) workerInstanceIDs(ctx context.Context, pod *corev1.Pod) ([]uint64, error) {
	metadata := &unstructured.Unstructured{}
	metadata.SetGroupVersionKind(dynamoWorkerMetadataGVK)
	if err := r.Get(ctx, client.ObjectKeyFromObject(pod), metadata); err != nil {
		if apierrors.IsNotFound(err) {
			return nil, nil
		}
		return nil, fmt.Errorf("get DynamoWorkerMetadata %s: %w", client.ObjectKeyFromObject(pod), err)
	}

	ownedByPod := slices.ContainsFunc(metadata.GetOwnerReferences(), func(owner metav1.OwnerReference) bool {
		return owner.Kind == "Pod" && owner.UID == pod.UID
	})
	if !ownedByPod {
		return nil, nil
	}

	endpoints, _, err := unstructured.NestedMap(metadata.Object, "spec", "data", "endpoints")
	if err != nil {
		return nil, fmt.Errorf("read endpoints of DynamoWorkerMetadata %s: %w", client.ObjectKeyFromObject(pod), err)
	}

	// Every endpoint of one worker process carries the same instance ID, so duplicates are dropped.
	var instanceIDs []uint64
	for _, endpoint := range endpoints {
		fields, ok := endpoint.(map[string]any)
		if !ok {
			continue
		}
		instanceID, ok := dynamoInstanceID(fields["instance_id"])
		if ok && !slices.Contains(instanceIDs, instanceID) {
			instanceIDs = append(instanceIDs, instanceID)
		}
	}
	slices.Sort(instanceIDs)
	return instanceIDs, nil
}

// dynamoInstanceID converts the instance ID of a decoded endpoint record. The ID is a
// non-negative integer of at most 53 bits, which JSON decoding yields as int64 or float64.
func dynamoInstanceID(value any) (uint64, bool) {
	switch id := value.(type) {
	case int64:
		return uint64(id), id >= 0
	case float64:
		return uint64(id), id >= 0 && id == float64(uint64(id))
	default:
		return 0, false
	}
}

// requiredFrontends returns the frontend Pods that must admit the worker in pod, sorted by
// name: the frontend Pods of the same DynamoGraphDeployment that are running and not being deleted.
func (r *FrontendAdmissionReconciler) requiredFrontends(ctx context.Context, pod *corev1.Pod) ([]frontendTarget, error) {
	graph := pod.Labels[consts.KubeLabelDynamoGraphDeploymentName]
	if graph == "" {
		return nil, nil
	}

	var pods corev1.PodList
	if err := r.List(ctx, &pods, client.InNamespace(pod.Namespace), client.MatchingLabels{
		consts.KubeLabelDynamoGraphDeploymentName: graph,
		consts.KubeLabelDynamoComponentType:       consts.ComponentTypeFrontend,
	}); err != nil {
		return nil, fmt.Errorf("list frontend Pods of DynamoGraphDeployment %s/%s: %w", pod.Namespace, graph, err)
	}

	var frontends []frontendTarget
	for i := range pods.Items {
		frontend := &pods.Items[i]
		if frontend.DeletionTimestamp != nil || frontend.Status.Phase != corev1.PodRunning || frontend.Status.PodIP == "" {
			continue
		}
		frontends = append(frontends, frontendTarget{
			name:    frontend.Name,
			address: net.JoinHostPort(frontend.Status.PodIP, strconv.Itoa(int(frontendHTTPPort(frontend)))),
		})
	}
	slices.SortFunc(frontends, func(a, b frontendTarget) int { return strings.Compare(a.name, b.name) })
	return frontends, nil
}

// frontendHTTPPort returns the container port named http of frontend, or the default
// frontend port when the Pod declares none. frontend must not be nil.
func frontendHTTPPort(frontend *corev1.Pod) int32 {
	for i := range frontend.Spec.Containers {
		for _, port := range frontend.Spec.Containers[i].Ports {
			if port.Name == consts.DynamoContainerPortName {
				return port.ContainerPort
			}
		}
	}
	return consts.DynamoServicePort
}

// askFrontend asks one frontend about every instance of the worker and returns its least
// favorable answer.
func (r *FrontendAdmissionReconciler) askFrontend(ctx context.Context, frontend frontendTarget, instanceIDs []uint64) frontendAnswer {
	for _, instanceID := range instanceIDs {
		answer, err := r.Prober.Probe(ctx, frontend.address, instanceID)
		if answer != frontendadmission.Admitted {
			return frontendAnswer{answer: answer, err: err}
		}
	}
	return frontendAnswer{answer: frontendadmission.Admitted}
}

// summarizeFrontendAnswers turns the answers of the frontends into one verdict. answers[i] is
// the answer of frontends[i], and frontends is not empty.
func summarizeFrontendAnswers(frontends []frontendTarget, answers []frontendAnswer) frontendAdmissionVerdict {
	// Collect the frontends that have not admitted the worker, and the reason that explains most.
	reason := frontendAdmissionReasonAdmitted
	var pending []string
	for i, answer := range answers {
		switch answer.answer {
		case frontendadmission.Admitted:
			continue
		case frontendadmission.NotAdmitted:
			pending = append(pending, frontends[i].name+" (has not admitted the worker yet)")
			if reason == frontendAdmissionReasonAdmitted {
				reason = frontendAdmissionReasonWaiting
			}
		case frontendadmission.Unsupported:
			pending = append(pending, frontends[i].name+" (does not serve the admission route; it needs a newer Dynamo version)")
			reason = frontendAdmissionReasonUnsupported
		case frontendadmission.Unreachable:
			pending = append(pending, fmt.Sprintf("%s (probe failed: %v)", frontends[i].name, answer.err))
			if reason != frontendAdmissionReasonUnsupported {
				reason = frontendAdmissionReasonUnreachable
			}
		}
	}
	if len(pending) == 0 {
		return frontendAdmissionVerdict{
			admitted: true,
			reason:   frontendAdmissionReasonAdmitted,
			message:  fmt.Sprintf("All %d running frontend Pods of the DynamoGraphDeployment have admitted the worker.", len(frontends)),
		}
	}

	// Name a bounded number of frontends so the message stays readable in a large deployment.
	named := pending
	if len(named) > frontendAdmissionMaxNamedFrontends {
		named = append(slices.Clone(named[:frontendAdmissionMaxNamedFrontends]),
			fmt.Sprintf("and %d more", len(pending)-frontendAdmissionMaxNamedFrontends))
	}
	return frontendAdmissionVerdict{
		reason: reason,
		message: fmt.Sprintf("Waiting for %d of %d running frontend Pods: %s.",
			len(pending), len(frontends), strings.Join(named, "; ")),
	}
}

// recordFrontendAdmission writes verdict to the admission condition of pod when it differs
// from the stored condition, and emits the events for the changes. It returns how long the
// Pod has been pending.
func (r *FrontendAdmissionReconciler) recordFrontendAdmission(ctx context.Context, pod *corev1.Pod, verdict frontendAdmissionVerdict) (time.Duration, error) {
	now := metav1.NewTime(r.Now())
	stored := frontendAdmittedCondition(pod)
	condition := corev1.PodCondition{
		Type:               consts.KubePodConditionDynamoFrontendAdmitted,
		Status:             corev1.ConditionFalse,
		Reason:             verdict.reason,
		Message:            verdict.message,
		LastTransitionTime: now,
	}
	if verdict.admitted {
		condition.Status = corev1.ConditionTrue
	}

	// The transition time only moves when the status changes, so it dates the start of the wait.
	if stored != nil && stored.Status == condition.Status && !stored.LastTransitionTime.IsZero() {
		condition.LastTransitionTime = stored.LastTransitionTime
	}
	pending := now.Sub(condition.LastTransitionTime.Time)
	stalled := !verdict.admitted && pending >= frontendAdmissionStallThreshold
	if stalled {
		condition.Message += frontendAdmissionStalledNote
	}

	if stored != nil && stored.Status == condition.Status && stored.Reason == condition.Reason && stored.Message == condition.Message {
		return pending, nil
	}
	if err := r.patchFrontendAdmittedCondition(ctx, pod, condition); err != nil {
		return pending, err
	}

	// Events follow the changes of the stored condition, not the reconcile requests.
	if r.Recorder == nil {
		return pending, nil
	}
	switch {
	case verdict.admitted:
		r.Recorder.Eventf(pod, nil, corev1.EventTypeNormal, condition.Reason, "Admit", condition.Message)
	case stalled && (stored == nil || !strings.HasSuffix(stored.Message, frontendAdmissionStalledNote)):
		r.Recorder.Eventf(pod, nil, corev1.EventTypeWarning, frontendAdmissionReasonStalled, "Probe", condition.Message)
	case (stored == nil || stored.Reason != condition.Reason) &&
		(condition.Reason == frontendAdmissionReasonUnsupported || condition.Reason == frontendAdmissionReasonUnreachable):
		r.Recorder.Eventf(pod, nil, corev1.EventTypeWarning, condition.Reason, "Probe", condition.Message)
	}
	return pending, nil
}

// patchFrontendAdmittedCondition writes condition to the status of pod.
func (r *FrontendAdmissionReconciler) patchFrontendAdmittedCondition(ctx context.Context, pod *corev1.Pod, condition corev1.PodCondition) error {
	// A strategic merge patch merges conditions by type, so the kubelet's conditions stay. The
	// UID keeps the write off a later Pod of the same name.
	patch, err := json.Marshal(map[string]any{
		"metadata": map[string]any{"uid": pod.UID},
		"status":   map[string]any{"conditions": []corev1.PodCondition{condition}},
	})
	if err != nil {
		return fmt.Errorf("encode frontend admission condition: %w", err)
	}

	target := &corev1.Pod{Namespace: pod.Namespace, Name: pod.Name}
	err = r.Status().Patch(ctx, target, client.RawPatch(types.StrategicMergePatchType, patch))

	// The Pod is gone or was replaced. The event of the new Pod starts its own admission.
	if apierrors.IsNotFound(err) || apierrors.IsInvalid(err) || apierrors.IsConflict(err) {
		log.FromContext(ctx).V(1).Info("Skipped frontend admission condition for a Pod that changed", "pod", client.ObjectKeyFromObject(pod), "error", err)
		return nil
	}
	if err != nil {
		return fmt.Errorf("patch frontend admission condition of Pod %s: %w", client.ObjectKeyFromObject(pod), err)
	}
	return nil
}

// frontendAdmissionRequeueAfter returns when to ask the frontends again for a Pod that has
// been pending for the given time.
func frontendAdmissionRequeueAfter(pending time.Duration) time.Duration {
	return min(max(pending/8, frontendAdmissionMinRequeue), frontendAdmissionMaxRequeue)
}

func (r *FrontendAdmissionReconciler) SetupWithManager(mgr ctrl.Manager) error {
	workerMetadata := &unstructured.Unstructured{}
	workerMetadata.SetGroupVersionKind(dynamoWorkerMetadataGVK)

	return ctrl.NewControllerManagedBy(mgr).
		Named(frontendAdmissionControllerName).
		For(&corev1.Pod{}, builder.WithPredicates(predicate.NewPredicateFuncs(func(object client.Object) bool {
			pod, ok := object.(*corev1.Pod)
			return ok && awaitsFrontendAdmission(pod)
		}))).
		// A frontend that starts, stops or changes its address changes the set that is asked.
		Watches(&corev1.Pod{}, handler.EnqueueRequestsFromMapFunc(r.workersAwaitingFrontend),
			builder.WithPredicates(predicate.NewPredicateFuncs(isFrontendPod))).
		// A worker becomes askable when it writes its metadata, which is named after its Pod.
		Watches(workerMetadata, handler.EnqueueRequestsFromMapFunc(func(_ context.Context, metadata client.Object) []reconcile.Request {
			return []reconcile.Request{{NamespacedName: client.ObjectKeyFromObject(metadata)}}
		})).
		WithEventFilter(commonController.EphemeralDeploymentEventFilter(r.Config, r.RuntimeConfig)).
		Complete(r)
}

// isFrontendPod reports whether object is a Pod of a frontend component.
func isFrontendPod(object client.Object) bool {
	return object.GetLabels()[consts.KubeLabelDynamoComponentType] == consts.ComponentTypeFrontend
}

// workersAwaitingFrontend maps a frontend Pod to the worker Pods of its DynamoGraphDeployment
// that still wait for frontend admission.
func (r *FrontendAdmissionReconciler) workersAwaitingFrontend(ctx context.Context, frontend client.Object) []reconcile.Request {
	graph := frontend.GetLabels()[consts.KubeLabelDynamoGraphDeploymentName]
	if graph == "" {
		return nil
	}

	var pods corev1.PodList
	if err := r.List(ctx, &pods, client.InNamespace(frontend.GetNamespace()), client.MatchingLabels{
		consts.KubeLabelDynamoGraphDeploymentName: graph,
	}); err != nil {
		log.FromContext(ctx).Error(err, "Failed to list the worker Pods of a frontend", "frontend", client.ObjectKeyFromObject(frontend))
		return nil
	}

	var requests []reconcile.Request
	for i := range pods.Items {
		if awaitsFrontendAdmission(&pods.Items[i]) {
			requests = append(requests, reconcile.Request{NamespacedName: client.ObjectKeyFromObject(&pods.Items[i])})
		}
	}
	return requests
}
