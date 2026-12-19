/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package dynamo

import (
	"fmt"
	"slices"
	"strings"

	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/util/validation"
	"k8s.io/apimachinery/pkg/util/validation/field"
)

const (
	// CUDAGraphArchiveVolumeName names the archive store volume in worker and capture pods.
	CUDAGraphArchiveVolumeName = "cuda-graph-archive"
	// CUDAGraphArchiveMountPath is where the engine container sees the archive store.
	CUDAGraphArchiveMountPath = "/var/lib/dynamo/cuda-graph-archive"
	// CUDAGraphArchiveEnv names the archive store for dynamo.vllm (--cuda-graph-archive).
	CUDAGraphArchiveEnv = "DYN_VLLM_CUDA_GRAPH_ARCHIVE"
	// CUDAGraphArchiveSaveEnv makes dynamo.vllm write its archive and exit (--cuda-graph-archive-save).
	CUDAGraphArchiveSaveEnv = "DYN_VLLM_CUDA_GRAPH_ARCHIVE_SAVE"
)

// GetCUDAGraphArchive returns the component's CUDA graph archive store, or nil.
func GetCUDAGraphArchive(component *v1beta1.DynamoComponentDeploymentSharedSpec) *v1beta1.CUDAGraphArchiveSpec {
	if component == nil || component.Experimental == nil {
		return nil
	}
	return component.Experimental.CUDAGraphArchive
}

// ValidateCUDAGraphArchive checks admission and direct rendering with the
// resolved backend. Component, archive and path must be non-nil.
func ValidateCUDAGraphArchive(archive *v1beta1.CUDAGraphArchiveSpec, fld *field.Path, component *v1beta1.DynamoComponentDeploymentSharedSpec, backend BackendFramework) field.ErrorList {
	var errs field.ErrorList

	// Only a single-node dynamo.vllm worker can run a matching capture.
	switch component.ComponentType {
	case v1beta1.ComponentTypeWorker, v1beta1.ComponentTypePrefill, v1beta1.ComponentTypeDecode:
	default:
		errs = append(errs, field.Forbidden(fld, "CUDA graph archives are only supported for worker, prefill, or decode components"))
	}
	if backend != BackendFrameworkVLLM {
		errs = append(errs, field.Forbidden(fld, "CUDA graph archives require the vLLM backend"))
	}
	if GetComponentDynamoSidecar(component) != nil {
		errs = append(errs, field.Forbidden(fld, "CUDA graph archives require dynamo.vllm in the main container"))
	}
	if component.IsMultinode() || HasRolePodTemplates(component) {
		errs = append(errs, field.Forbidden(fld, "CUDA graph archives are not supported for multinode components or role pod templates"))
	}
	if GetCheckpoint(component) != nil {
		errs = append(errs, field.Forbidden(fld, "cannot be combined with checkpoint because a checkpoint restore already contains the CUDA graphs"))
	}

	// Only a read-only GMS shadow in the same pod can produce a shadow archive.
	shadow := IsIntraPodFailoverEnabled(component)
	if GetGPUMemoryService(component) != nil || component.Experimental.Failover != nil {
		if !shadow || GetGPUMemoryService(component) == nil || component.IsInterPodGMSEnabled() {
			errs = append(errs, field.Forbidden(fld, "GMS archives require intra-pod failover with intra-pod gpuMemoryService"))
		}
	}

	// A pod-local volume cannot connect an ordinary worker to a capture Job.
	if archive.ClaimName == "" {
		if !shadow {
			errs = append(errs, field.Required(fld.Child("claimName"), "ordinary workers need a shared archive claim"))
		}
		if archive.SubPath != "" {
			errs = append(errs, field.Forbidden(fld.Child("subPath"), "requires claimName"))
		}
		if archive.SizeLimit != nil && archive.SizeLimit.Sign() <= 0 {
			errs = append(errs, field.Invalid(fld.Child("sizeLimit"), archive.SizeLimit.String(), "must be positive"))
		}
	} else {
		if problems := validation.IsDNS1123Subdomain(archive.ClaimName); len(problems) > 0 {
			errs = append(errs, field.Invalid(fld.Child("claimName"), archive.ClaimName, strings.Join(problems, ", ")))
		}
		if archive.SizeLimit != nil {
			errs = append(errs, field.Forbidden(fld.Child("sizeLimit"), "only applies to a pod-local emptyDir"))
		}
		if strings.HasPrefix(archive.SubPath, "/") || slices.Contains(strings.Split(archive.SubPath, "/"), "..") {
			errs = append(errs, field.Invalid(fld.Child("subPath"), archive.SubPath, "must be a relative path without '..'"))
		}
	}
	return errs
}

// MountCUDAGraphCaptureStore configures an ordinary worker's capture Job.
// pod, engine, and archive must be non-nil. Mutates pod and engine.
func MountCUDAGraphCaptureStore(pod *corev1.PodSpec, engine *corev1.Container, archive *v1beta1.CUDAGraphArchiveSpec) error {
	if archive.ClaimName == "" {
		return fmt.Errorf("CUDA graph capture Job requires a shared archive claim")
	}
	return mountCUDAGraphArchive(pod, engine, archive, false, true, nil)
}

// mountCUDAGraphArchive mutates the given pod and engine. All pointers must be
// non-nil except environment, which is nil for already-rendered templates.
func mountCUDAGraphArchive(pod *corev1.PodSpec, engine *corev1.Container, archive *v1beta1.CUDAGraphArchiveSpec, shadow, save bool, environment *podEnvironment) error {
	// Refuse collisions rather than redirect another container's mount.
	for _, v := range pod.Volumes {
		if v.Name == CUDAGraphArchiveVolumeName {
			return fmt.Errorf("cudaGraphArchive volume name %q is already used", v.Name)
		}
	}
	for _, m := range engine.VolumeMounts {
		if m.Name == CUDAGraphArchiveVolumeName || m.MountPath == CUDAGraphArchiveMountPath {
			return fmt.Errorf("cudaGraphArchive mount path %q is already used by volume %q", CUDAGraphArchiveMountPath, m.Name)
		}
	}

	// Jobs write ordinary archives. In failover the engines coordinate
	// publication, so both need write access even when loading.
	readOnly := !shadow && !save
	volume := corev1.Volume{Name: CUDAGraphArchiveVolumeName}
	if archive.ClaimName != "" {
		volume.PersistentVolumeClaim = &corev1.PersistentVolumeClaimVolumeSource{ClaimName: archive.ClaimName, ReadOnly: readOnly}
	} else {
		volume.EmptyDir = &corev1.EmptyDirVolumeSource{}
		if archive.SizeLimit != nil {
			limit := archive.SizeLimit.DeepCopy()
			volume.EmptyDir.SizeLimit = &limit
		}
	}
	pod.Volumes = append(pod.Volumes, volume)
	engine.VolumeMounts = append(engine.VolumeMounts, corev1.VolumeMount{Name: volume.Name, MountPath: CUDAGraphArchiveMountPath, SubPath: archive.SubPath, ReadOnly: readOnly})

	// Override inherited settings so a serving worker cannot become a Job.
	environment.omit(engine, CUDAGraphArchiveEnv, CUDAGraphArchiveSaveEnv)
	vars := []corev1.EnvVar{{Name: CUDAGraphArchiveEnv, Value: CUDAGraphArchiveMountPath}}
	if save {
		vars = append(vars, corev1.EnvVar{Name: CUDAGraphArchiveSaveEnv, Value: "true"})
	}
	environment.bind(engine, "operator.cudaGraphArchive", vars)
	return nil
}
