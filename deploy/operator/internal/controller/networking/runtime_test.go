// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package networking

import (
	"encoding/json"
	"slices"
	"testing"

	v1beta1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/stretchr/testify/require"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/utils/ptr"
)

func TestApplyRuntime(t *testing.T) {
	const (
		config     = "--kv-transfer-config"
		compatible = `{"kv_connector":"NixlConnector","kv_role":"kv_both","kv_connector_extra_config":{"backends":["UCX"],"num_threads":3}}`
	)
	for _, tc := range []struct {
		name, transport, wantBackend, wantError string
		backend                                 string
		command, args                           []string
		graphEnv, workerEnv, addedEnv           []corev1.EnvVar
		gid                                     *int32
		decode, localKV                         bool
	}{
		{
			name: "IB defaults", transport: "ucx-ib", wantBackend: "UCX",
			addedEnv: []corev1.EnvVar{{Name: "UCX_TLS", Value: "rc_x,rc,cuda_copy,cuda_ipc"}, {Name: "UCX_IB_ADDR_TYPE", Value: "auto"}},
		},
		{
			name: "RoCE profile GID", transport: "ucx-roce", gid: ptr.To[int32](3), wantBackend: "UCX",
			addedEnv: []corev1.EnvVar{{Name: "UCX_TLS", Value: "rc_x,rc,cuda_copy,cuda_ipc"}, {Name: "UCX_IB_ADDR_TYPE", Value: "eth"}, {Name: "UCX_IB_GID_INDEX", Value: "3"}},
		},
		{
			name: "worker and graph values precede profile defaults", transport: "ucx-roce", gid: ptr.To[int32](3), wantBackend: "UCX",
			args:      []string{config + "=" + compatible},
			graphEnv:  []corev1.EnvVar{{Name: "UCX_TLS", Value: "all"}, {Name: "UCX_IB_ADDR_TYPE", Value: "eth"}},
			workerEnv: []corev1.EnvVar{{Name: "UCX_TLS", Value: "rc,cuda"}, {Name: "UCX_IB_GID_INDEX", Value: "0"}, {Name: "UCX_NET_DEVICES", Value: "device:1"}},
		},
		{
			name: "EFA augments connector JSON", transport: "libfabric-efa", wantBackend: "LIBFABRIC", decode: true,
			command: []string{"/usr/bin/python3"},
			args:    []string{"-m", "dynamo.vllm", config, `{"kv_connector":"NixlConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"num_threads":3,"plugin_setting":"a=b"}}`},
			addedEnv: []corev1.EnvVar{
				{Name: "FI_PROVIDER", Value: "efa"},
				{Name: "FI_EFA_USE_DEVICE_RDMA", Value: "1"},
				{Name: "FI_EFA_ENABLE_SHM_TRANSFER", Value: "0"},
			},
		},
		{
			name: "existing backend conflict", transport: "libfabric-efa", wantError: `backends must be ["LIBFABRIC"]`,
			args: []string{config, compatible},
		},
		{
			name: "role conflict", transport: "ucx-ib", wantError: "kv_role kv_producer or kv_both",
			args: []string{config, `{"kv_connector":"NixlConnector","kv_role":"kv_consumer"}`},
		},
		{
			name: "unchecked shell", transport: "ucx-ib", wantError: "direct python3 -m dynamo.vllm",
			command: []string{"bash", "-c"}, args: []string{"exec python3 -m dynamo.vllm"},
		},
		{
			name: "unchecked framework", transport: "ucx-ib", wantError: "in-process vLLM",
			backend: "sglang",
		},
		{
			name: "dotted connector flag", transport: "ucx-ib", wantError: "cannot verify",
			args: []string{config + ".kv_connector_extra_config.backends+", "GDS"},
		},
		{
			name: "duplicate connector", transport: "ucx-ib", wantError: "only once",
			args: []string{config, compatible, config + "=" + compatible},
		},
		{
			name: "TCP fallback", transport: "ucx-ib", wantError: "UCX_TLS must be a literal value",
			graphEnv: []corev1.EnvVar{{Name: "UCX_TLS", Value: "rc,cuda,tcp"}},
		},
		{
			name: "missing CUDA", transport: "ucx-ib", wantError: "UCX_TLS must be a literal value",
			workerEnv: []corev1.EnvVar{{Name: "UCX_TLS", Value: "rc,cuda_ipc"}},
		},
		{
			name: "dynamic fallback unknown", transport: "ucx-ib", wantError: "UCX_TLS must be a literal value",
			workerEnv: []corev1.EnvVar{{Name: "UCX_TLS", ValueFrom: &corev1.EnvVarSource{}}},
		},
		{
			name: "shared NVLink and RDMA control defaults", transport: "ucx-roce", localKV: true, wantBackend: "UCX",
			addedEnv: []corev1.EnvVar{
				{Name: "UCX_TLS", Value: "rc_x,rc,cuda_copy,cuda_ipc"}, {Name: "UCX_IB_ADDR_TYPE", Value: "eth"},
				{Name: mnnvlEnv, Value: "y"},
			},
		},
		{
			name: "keep compatible explicit NVLink settings", transport: "ucx-roce", localKV: true, wantBackend: "UCX",
			args:      []string{enableCuMemFlag},
			graphEnv:  []corev1.EnvVar{{Name: "NCCL_MNNVL_ENABLE", Value: "1"}, {Name: "UCX_TLS", Value: "rc,cuda"}},
			workerEnv: []corev1.EnvVar{{Name: "NCCL_CUMEM_ENABLE", Value: "1"}, {Name: mnnvlEnv, Value: "yes"}},
			addedEnv:  []corev1.EnvVar{{Name: "UCX_IB_ADDR_TYPE", Value: "eth"}},
		},
		{
			name: "shared NVLink needs CUDA IPC", transport: "ucx-roce", localKV: true, wantError: "UCX_TLS must be a literal value",
			workerEnv: []corev1.EnvVar{{Name: "UCX_TLS", Value: "rc,cuda_copy"}},
		},
		{
			name: "shared NVLink rejects disabled allocator", transport: "ucx-roce", localKV: true, wantError: "--disable-cumem-allocator conflicts",
			args: []string{"--disable-cumem-allocator"},
		},
		{
			name: "shared NVLink rejects host KV buffers", transport: "ucx-roce", localKV: true, wantError: "kv_buffer_device must be cuda",
			args: []string{config, `{"kv_connector":"NixlConnector","kv_role":"kv_both","kv_buffer_device":"cpu"}`},
		},
		{
			name: "UCX NVLink KV with NCCL NVLink and cuMem disabled", transport: "ucx-roce", localKV: true, wantBackend: "UCX",
			workerEnv: []corev1.EnvVar{{Name: "NCCL_MNNVL_ENABLE", Value: "0"}, {Name: "NCCL_CUMEM_ENABLE", Value: "0"}},
			addedEnv:  []corev1.EnvVar{{Name: "UCX_TLS", Value: "rc_x,rc,cuda_copy,cuda_ipc"}, {Name: "UCX_IB_ADDR_TYPE", Value: "eth"}, {Name: mnnvlEnv, Value: "y"}},
		},
		{
			name: "RDMA KV with explicit NCCL NVLink", transport: "ucx-roce", wantBackend: "UCX",
			workerEnv: []corev1.EnvVar{{Name: "NCCL_MNNVL_ENABLE", Value: "1"}, {Name: "NCCL_CUMEM_ENABLE", Value: "1"}, {Name: mnnvlEnv, Value: "n"}, {Name: "UCX_TLS", Value: "rc,cuda_copy"}},
			addedEnv:  []corev1.EnvVar{{Name: "UCX_IB_ADDR_TYPE", Value: "eth"}},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Log("Declare one worker with the original command and environment")
			mode, role := v1beta1.ComponentTypePrefill, "kv_producer"
			if tc.decode {
				mode, role = v1beta1.ComponentTypeDecode, "kv_consumer"
			}
			command := slices.Clone(tc.command)
			if command == nil {
				command = []string{"python3", "-m", "dynamo.vllm"}
			}
			container := corev1.Container{
				Name: v1beta1.MainContainerName, Image: "runtime:1.8.0", Command: command,
				Args: append(slices.Clone(tc.args), "--disaggregation-mode", string(mode), "--model", "test"),
				Env:  slices.Clone(tc.workerEnv),
			}
			dgd := &v1beta1.DynamoGraphDeployment{Spec: v1beta1.DynamoGraphDeploymentSpec{
				BackendFramework: tc.backend, Env: tc.graphEnv,
				Components: []v1beta1.DynamoComponentDeploymentSharedSpec{
					{ComponentName: string(mode), ComponentType: mode, PodTemplate: &corev1.PodTemplateSpec{Spec: corev1.PodSpec{Containers: []corev1.Container{container}}}},
				},
			}}
			before := dgd.DeepCopy()

			t.Log("Resolve the runtime or preserve the entire render input on error")
			worker := &dgd.Spec.Components[0]
			err := applyRuntime(dgd, worker, tc.transport, tc.gid, tc.localKV)
			if tc.wantError != "" {
				require.ErrorContains(t, err, tc.wantError)
				require.Equal(t, before, dgd)
				return
			}
			require.NoError(t, err)
			main := &worker.PodTemplate.Spec.Containers[0]
			require.Equal(t, before.Spec.Components[0].PodTemplate.Spec.Containers[0].Command, main.Command)
			require.Equal(t, container.Image, main.Image)
			require.Nil(t, main.SecurityContext)
			require.Equal(t, before.Spec.Env, dgd.Spec.Env)
			require.Equal(t, append(slices.Clone(tc.workerEnv), tc.addedEnv...), main.Env)
			if tc.localKV {
				require.Contains(t, main.Args, enableCuMemFlag)
			} else {
				require.NotContains(t, main.Args, enableCuMemFlag)
			}

			t.Log("Read the selected connector and reconcile it again")
			raw, _, err := runtimeFlag(slices.Concat(main.Command, main.Args), config)
			require.NoError(t, err)
			var kv struct {
				Connector string `json:"kv_connector"`
				Role      string `json:"kv_role"`
				Extra     struct {
					Backends []string `json:"backends"`
					Threads  int      `json:"num_threads"`
				} `json:"kv_connector_extra_config"`
			}
			require.NoError(t, json.Unmarshal([]byte(raw), &kv))
			require.Equal(t, "NixlConnector", kv.Connector)
			require.Contains(t, []string{role, "kv_both"}, kv.Role)
			require.Equal(t, []string{tc.wantBackend}, kv.Extra.Backends)
			if slices.Contains(tc.args, config+"="+compatible) {
				require.Equal(t, compatible, raw)
			}
			if tc.decode {
				require.Equal(t, 3, kv.Extra.Threads)
				require.Contains(t, raw, `"plugin_setting":"a=b"`)
			}
			rendered := dgd.DeepCopy()
			require.NoError(t, applyRuntime(dgd, worker, tc.transport, tc.gid, tc.localKV))
			require.Equal(t, rendered, dgd)
		})
	}
}

func TestNCCLDomainDefaultsKeepRDMAKV(t *testing.T) {
	t.Log("Keep the worker's UCX setting when enabling NCCL NVLink detection")
	worker := []corev1.EnvVar{{Name: mnnvlEnv, Value: "n"}, {Name: "UCX_TLS", Value: "rc,cuda_copy"}}
	before := slices.Clone(worker)
	extra, err := resolveRuntimeEnv(nil, worker, ncclDomainDefaults())
	require.NoError(t, err)
	require.Equal(t, before, worker)
	require.Equal(t, []corev1.EnvVar{{Name: "NCCL_MNNVL_ENABLE", Value: "2"}, {Name: "NCCL_CUMEM_ENABLE", Value: "1"}}, extra)
}
