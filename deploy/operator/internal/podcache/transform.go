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
		// Model discovery resolves literal runtime ports on host-network Pods.
		HostNetwork: in.HostNetwork,
		// LPX Cyborg placement pins a Pod after Grove has removed its scheduling gate.
		SchedulingGates: in.SchedulingGates,
		// Model endpoint classification requires the main container's command
		// and arguments.
		Containers: projectContainers(in.Containers),
		// GMS replacement needs sidecar identity; model discovery needs runtime ports.
		InitContainers: projectInitContainers(in.InitContainers),
		// Topology label discovery inspects DownwardAPI label field paths.
		Volumes: projectTopologyVolumes(in.Volumes),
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
		}
	}
	return out
}

func projectInitContainers(in []corev1.Container) []corev1.Container {
	var out []corev1.Container
	for i := range in {
		switch in[i].Name {
		case gms.ServerContainerName:
			out = append(out, corev1.Container{Name: in[i].Name, RestartPolicy: in[i].RestartPolicy})
		case consts.RuntimeContainerName:
			// Keep only the fields needed to resolve a serving runtime's system port.
			runtime := corev1.Container{Name: in[i].Name}
			for _, port := range in[i].Ports {
				if port.Name == consts.DynamoSystemPortName {
					runtime.Ports = append(runtime.Ports, corev1.ContainerPort{Name: port.Name, ContainerPort: port.ContainerPort})
				}
			}
			for j := len(in[i].Env) - 1; j >= 0; j-- {
				if in[i].Env[j].Name == "DYN_SYSTEM_PORT" {
					runtime.Env = []corev1.EnvVar{*in[i].Env[j].DeepCopy()}
					break
				}
			}
			out = append(out, runtime)
		}
	}
	return out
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
		// replacement requires the public restore outcome.
		Conditions: projectConditions(in.Conditions),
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
			in[i].Type != corev1.PodConditionType(podcontract.RestoredCondition) {
			continue
		}
		condition := corev1.PodCondition{
			Type:   in[i].Type,
			Status: in[i].Status,
		}
		if in[i].Type == corev1.PodConditionType(podcontract.RestoredCondition) {
			condition.Reason = in[i].Reason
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
