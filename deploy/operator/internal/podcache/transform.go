/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Package podcache defines the Pod representation retained by the shared
// controller-runtime cache.
package podcache

import (
	"fmt"

	podcontract "github.com/ai-dynamo/snapshot/api/podcontract"
	corev1 "k8s.io/api/core/v1"
	"sigs.k8s.io/controller-runtime/pkg/cache"
	"sigs.k8s.io/controller-runtime/pkg/client"

	"github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/gms"
)

// Configure installs Transform on the single typed Pod cache while preserving
// any namespace or selector configuration already attached to that cache.
func Configure(options *cache.Options) error {
	if options == nil {
		return nil
	}
	if options.ByObject == nil {
		options.ByObject = make(map[client.Object]cache.ByObject)
	}

	var podKey client.Object
	for obj := range options.ByObject {
		if _, ok := obj.(*corev1.Pod); !ok {
			continue
		}
		if podKey != nil {
			return fmt.Errorf("multiple Pod cache configurations are not supported")
		}
		podKey = obj
	}

	if podKey == nil {
		options.ByObject[&corev1.Pod{}] = cache.ByObject{Transform: Transform}
		return nil
	}

	podOptions := options.ByObject[podKey]
	podOptions.Transform = Transform
	options.ByObject[podKey] = podOptions
	return nil
}

// Transform projects Pods to the fields used by operator controllers before
// the objects enter the shared informer cache. It is intentionally idempotent.
func Transform(obj any) (any, error) {
	pod, ok := obj.(*corev1.Pod)
	if !ok {
		return obj, nil
	}
	return Project(pod), nil
}

// Project reduces pod in place to the shared cache contract.
//
// Pods read from the cached client are partial objects. Callers must use narrow
// Patch/Delete operations, or use the manager APIReader before an Update or
// whenever a field outside this projection is required.
func Project(pod *corev1.Pod) *corev1.Pod {
	if pod == nil {
		return nil
	}

	// All labels, annotations, owner references, identity, finalizers, and
	// deletion state are retained. ManagedFields is the large metadata field no
	// controller consumes.
	pod.ManagedFields = nil
	pod.Spec = projectSpec(pod.Spec)
	pod.Status = projectStatus(pod.Status)
	return pod
}

func projectSpec(in corev1.PodSpec) corev1.PodSpec {
	return corev1.PodSpec{
		// Topology and snapshot controllers require the assigned node.
		NodeName: in.NodeName,
		// LPX Cyborg placement pins a Pod after Grove has removed its scheduling gate.
		SchedulingGates: in.SchedulingGates,
		// Model endpoint classification requires the main container's command
		// and arguments.
		Containers: projectContainers(in.Containers),
		// GMS Pod replacement requires native init-sidecar identity.
		InitContainers: projectInitContainers(in.InitContainers),
		// Topology label discovery inspects DownwardAPI label field paths.
		Volumes: projectTopologyVolumes(in.Volumes),
		// Frontend admission acts on Pods that declare its readiness gate.
		ReadinessGates: in.ReadinessGates,
	}
}

func projectContainers(in []corev1.Container) []corev1.Container {
	if len(in) == 0 {
		return nil
	}
	out := make([]corev1.Container, len(in))
	for i := range in {
		out[i] = corev1.Container{
			Name:    in[i].Name,
			Command: in[i].Command,
			Args:    in[i].Args,
			// Frontend admission probes a frontend on its HTTP port.
			Ports: projectHTTPPorts(in[i].Ports),
		}
	}
	return out
}

// projectHTTPPorts keeps the number of the container port that serves HTTP.
func projectHTTPPorts(in []corev1.ContainerPort) []corev1.ContainerPort {
	for i := range in {
		if in[i].Name != consts.DynamoContainerPortName {
			continue
		}
		return []corev1.ContainerPort{{
			Name:          in[i].Name,
			ContainerPort: in[i].ContainerPort,
		}}
	}
	return nil
}

func projectInitContainers(in []corev1.Container) []corev1.Container {
	for i := range in {
		if in[i].Name != gms.ServerContainerName {
			continue
		}
		return []corev1.Container{{
			Name:          in[i].Name,
			RestartPolicy: in[i].RestartPolicy,
		}}
	}
	return nil
}

func projectTopologyVolumes(in []corev1.Volume) []corev1.Volume {
	out := make([]corev1.Volume, 0, len(in))
	for i := range in {
		if in[i].DownwardAPI == nil {
			continue
		}

		var items []corev1.DownwardAPIVolumeFile
		for j := range in[i].DownwardAPI.Items {
			item := &in[i].DownwardAPI.Items[j]
			if item.FieldRef == nil {
				continue
			}
			items = append(items, corev1.DownwardAPIVolumeFile{
				Path: item.Path,
				FieldRef: &corev1.ObjectFieldSelector{
					APIVersion: item.FieldRef.APIVersion,
					FieldPath:  item.FieldRef.FieldPath,
				},
				Mode: item.Mode,
			})
		}
		if len(items) == 0 {
			continue
		}

		out = append(out, corev1.Volume{
			Name: in[i].Name,
			DownwardAPI: &corev1.DownwardAPIVolumeSource{
				Items:       items,
				DefaultMode: in[i].DownwardAPI.DefaultMode,
			},
		})
	}
	return out
}

// projectStatus keeps the Pod status fields that controllers read.
func projectStatus(in corev1.PodStatus) corev1.PodStatus {
	return corev1.PodStatus{
		// Failover, DGDR diagnostics, and Recreate drain barriers require the
		// lifecycle phase.
		Phase: in.Phase,
		// Model endpoint classification requires Ready; Snapshot-aware GMS
		// replacement requires the public restore outcome; frontend admission
		// requires the state of its readiness gate.
		Conditions: projectConditions(in.Conditions),
		// Frontend admission probes a frontend on its Pod IP.
		PodIP: in.PodIP,
		// DGDR diagnostics inspect container failures; GMS Pod replacement and
		// DCD crash-loop detection inspect restarts.
		ContainerStatuses:     projectContainerStatuses(in.ContainerStatuses),
		InitContainerStatuses: projectContainerStatuses(in.InitContainerStatuses),
	}
}

func projectConditions(in []corev1.PodCondition) []corev1.PodCondition {
	out := make([]corev1.PodCondition, 0, len(in))
	for i := range in {
		if in[i].Type != corev1.PodReady &&
			in[i].Type != corev1.PodConditionType(podcontract.RestoredCondition) &&
			in[i].Type != corev1.PodConditionType(consts.KubePodConditionDynamoFrontendAdmitted) {
			continue
		}
		condition := corev1.PodCondition{
			Type:   in[i].Type,
			Status: in[i].Status,
		}
		if in[i].Type == corev1.PodConditionType(podcontract.RestoredCondition) {
			condition.Reason = in[i].Reason
		}

		// Frontend admission rewrites its condition only when the stored one differs.
		if in[i].Type == corev1.PodConditionType(consts.KubePodConditionDynamoFrontendAdmitted) {
			condition.Reason = in[i].Reason
			condition.Message = in[i].Message
			condition.LastTransitionTime = in[i].LastTransitionTime
		}
		out = append(out, condition)
	}
	return out
}

// projectContainerStatuses keeps each container's state, restart count and
// last termination.
func projectContainerStatuses(in []corev1.ContainerStatus) []corev1.ContainerStatus {
	if len(in) == 0 {
		return nil
	}
	out := make([]corev1.ContainerStatus, len(in))
	for i := range in {
		out[i] = corev1.ContainerStatus{
			Name:                 in[i].Name,
			State:                projectContainerState(in[i].State),
			LastTerminationState: projectLastTerminationState(in[i].LastTerminationState),
			RestartCount:         in[i].RestartCount,
		}
	}
	return out
}

// projectLastTerminationState keeps the exit code and reason of the last termination.
func projectLastTerminationState(in corev1.ContainerState) corev1.ContainerState {
	if in.Terminated == nil {
		return corev1.ContainerState{}
	}
	return corev1.ContainerState{Terminated: &corev1.ContainerStateTerminated{
		ExitCode: in.Terminated.ExitCode,
		Reason:   in.Terminated.Reason,
	}}
}

func projectContainerState(in corev1.ContainerState) corev1.ContainerState {
	out := corev1.ContainerState{}
	if in.Waiting != nil {
		out.Waiting = &corev1.ContainerStateWaiting{
			Reason:  in.Waiting.Reason,
			Message: in.Waiting.Message,
		}
	}
	if in.Terminated != nil {
		out.Terminated = &corev1.ContainerStateTerminated{
			ExitCode: in.Terminated.ExitCode,
			Reason:   in.Terminated.Reason,
			Message:  in.Terminated.Message,
		}
	}
	return out
}
