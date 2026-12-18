// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package networking

import (
	"encoding/json"
	"fmt"
	"path"
	"slices"
	"strconv"
	"strings"

	v1beta1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo"
	corev1 "k8s.io/api/core/v1"
)

const (
	kvTransferConfigFlag = "--kv-transfer-config"
	enableCuMemFlag      = "--enable-cumem-allocator"
	ucxAuto              = "auto"
)

// applyRuntime configures a prefill or decode worker on the rendering copy.
// dgd and component must be non-nil. A nil gidIndex leaves GID selection to UCX.
// localKV requires verified placement in one shared ComputeDomain and NVLink clique.
func applyRuntime(dgd *v1beta1.DynamoGraphDeployment, component *v1beta1.DynamoComponentDeploymentSharedSpec, transport string, gidIndex *int32, localKV bool) error {
	// This preview can verify direct, in-process Dynamo vLLM launches only.
	main := dynamo.GetMainContainer(component)
	if main == nil || dynamo.GetComponentDynamoSidecar(component) != nil ||
		(dgd.Spec.BackendFramework != "" && dgd.Spec.BackendFramework != "vllm") {
		return fmt.Errorf("high-speed networking requires an in-process vLLM main container")
	}
	if len(main.Command) == 0 {
		return fmt.Errorf("high-speed networking requires an explicit python3 -m dynamo.vllm command")
	}
	argv := slices.Concat(main.Command, main.Args)
	python := path.Base(argv[0])
	if (python != "python3" && python != "python") ||
		len(argv) < 3 || argv[1] != "-m" || argv[2] != "dynamo.vllm" {
		return fmt.Errorf("high-speed networking requires a direct python3 -m dynamo.vllm command")
	}

	role, err := disaggregationRole(component, argv)
	if err != nil {
		return err
	}

	// The selected transport owns the remote backend, even when the user chose the connector.
	backend := "UCX"
	var defaults []runtimeEnvDefault
	switch transport {
	case transportEFA:
		backend = "LIBFABRIC"
		defaults = []runtimeEnvDefault{
			{name: "FI_PROVIDER", value: "efa"},
			{name: "FI_EFA_USE_DEVICE_RDMA", value: "1", accepts: func(s string) bool { return s == "1" || s == "true" }},
			{name: "FI_EFA_ENABLE_SHM_TRANSFER", value: "0", accepts: func(s string) bool { return s == "0" || s == "false" }},
		}
	case transportIB, transportRoCE:
		defaults, err = ucxRuntimeDefaults(transport, gidIndex, localKV)
		if err != nil {
			return err
		}
	default:
		return fmt.Errorf("unsupported high-speed transport %q", transport)
	}

	// NIXL needs CUDA virtual memory and CUDA IPC for cross-node NVLink.
	var addCuMem bool
	if localKV {
		if backend != "UCX" {
			return fmt.Errorf("multi-node NVLink KV requires the UCX backend")
		}
		addCuMem, err = requireCuMemAllocator(argv[3:])
		if err != nil {
			return err
		}
		defaults = append(defaults,
			runtimeEnvDefault{name: mnnvlEnv, value: "y", accepts: func(s string) bool {
				return strings.EqualFold(s, "y") || strings.EqualFold(s, "yes")
			}},
		)
	}

	// Validate the entire launch before changing the rendered container.
	extraEnv, err := resolveRuntimeEnv(dgd.Spec.Env, main.Env, defaults)
	if err != nil {
		return err
	}
	flags, err := resolveConnectorArgs(argv, main.Command, role, backend, localKV)
	if err != nil {
		return err
	}
	if addCuMem {
		flags = append(flags, enableCuMemFlag)
	}
	main.Args = flags
	main.Env = append(main.Env, extraEnv...)
	return nil
}

// ucxRuntimeDefaults configures RDMA over InfiniBand or RoCE.
// A nil gidIndex leaves GID selection to UCX.
func ucxRuntimeDefaults(transport string, gidIndex *int32, localKV bool) ([]runtimeEnvDefault, error) {
	// UCX discovers the visible RDMA devices at runtime. Its allowlist excludes TCP.
	tls := runtimeEnvDefault{name: "UCX_TLS", value: "rc_x,rc,cuda_copy,cuda_ipc", accepts: func(value string) bool {
		return rdmaOnlyUCX(value, localKV)
	}}
	address := runtimeEnvDefault{name: "UCX_IB_ADDR_TYPE", value: ucxAuto, accepts: func(s string) bool {
		return s == ucxAuto || s == "ib_local" || s == "ib_site_local" || s == "ib_global"
	}}
	if transport == transportRoCE {
		address.value = "eth"
		address.accepts = func(s string) bool { return s == "eth" || s == ucxAuto }
	}

	// Only a configured profile supplies a fixed GID index.
	gid := runtimeEnvDefault{name: "UCX_IB_GID_INDEX", accepts: func(s string) bool {
		_, err := strconv.ParseUint(s, 10, 8)
		return s == ucxAuto || err == nil
	}}
	if gidIndex != nil {
		if *gidIndex < 0 || *gidIndex > 255 {
			return nil, fmt.Errorf("networking profile GID index must be between 0 and 255")
		}
		gid.value = strconv.FormatInt(int64(*gidIndex), 10)
	}
	return []runtimeEnvDefault{tls, address, gid}, nil
}

// applyCollectiveDefaults mutates only the selected multinode group. main must be non-nil.
// A user can disable NCCL NVLink independently of UCX CUDA IPC.
func applyCollectiveDefaults(general []corev1.EnvVar, main *corev1.Container) (string, error) {
	mode := "NCCL auto (NVLink eligible)"
	for _, layer := range [][]corev1.EnvVar{main.Env, general} {
		i := slices.IndexFunc(layer, func(e corev1.EnvVar) bool { return e.Name == "NCCL_MNNVL_ENABLE" })
		if i < 0 {
			continue
		}
		if layer[i].Value == "0" {
			_, err := resolveRuntimeEnv(general, main.Env, []runtimeEnvDefault{{name: "NCCL_MNNVL_ENABLE", value: "0"}})
			return "NCCL NVLink disabled", err
		}
		if layer[i].Value == "1" {
			mode = "NCCL NVLink required"
		}
		break
	}

	// Never add a second binding or override user-supplied NCCL tuning.
	extra, err := resolveRuntimeEnv(general, main.Env, ncclDomainDefaults())
	if err != nil {
		return "", err
	}
	main.Env = append(main.Env, extra...)
	return mode, nil
}

// NCCL detects NVLink independently of the UCX transport used by NIXL.
func ncclDomainDefaults() []runtimeEnvDefault {
	return []runtimeEnvDefault{
		{name: "NCCL_MNNVL_ENABLE", value: "2", accepts: func(s string) bool { return s == "1" || s == "2" }},
		{name: "NCCL_CUMEM_ENABLE", value: "1"},
	}
}

// requireCuMemAllocator reports whether the vLLM argument needs to be added.
// args may be nil. This function never modifies them.
func requireCuMemAllocator(args []string) (bool, error) {
	found := false
	for _, arg := range args {
		name, _, inline := strings.Cut(arg, "=")
		switch strings.ReplaceAll(name, "_", "-") {
		case enableCuMemFlag:
			if inline {
				return false, fmt.Errorf("use %s without a value for multi-node NVLink KV", enableCuMemFlag)
			}
			found = true
		case "--disable-cumem-allocator", "--no-enable-cumem-allocator":
			return false, fmt.Errorf("%s conflicts with multi-node NVLink KV", name)
		}
	}
	return !found, nil
}

// runtimeFlag returns a flag's value, its argument index, and any parse error.
// An index of -1 indicates absence. The index points at the whole token for --flag=value.
func runtimeFlag(argv []string, name string) (string, int, error) {
	value, index := "", -1

	// Scan argument tokens without shell expansion or argparse abbreviation.
	for i := 3; i < len(argv); i++ {
		key, token, inline := strings.Cut(argv[i], "=")
		if key != name && !(name == kvTransferConfigFlag && key == "--kv_transfer_config") {
			continue
		}
		if index != -1 {
			return "", -1, fmt.Errorf("specify %s only once", name)
		}
		if !inline {
			i++
			if i == len(argv) || strings.HasPrefix(argv[i], "--") {
				return "", -1, fmt.Errorf("%s requires a value", name)
			}
			token = argv[i]
		}
		value, index = token, i
	}
	return value, index, nil
}

// disaggregationRole requires a direct vLLM launch with a matching worker role.
func disaggregationRole(component *v1beta1.DynamoComponentDeploymentSharedSpec, argv []string) (string, error) {
	// Bind each role to the connector mode declared on its component.
	role := "kv_producer"
	switch component.ComponentType {
	case v1beta1.ComponentTypePrefill:
	case v1beta1.ComponentTypeDecode:
		role = "kv_consumer"
	default:
		return "", fmt.Errorf("high-speed networking applies only to prefill and decode components")
	}
	mode, _, err := runtimeFlag(argv, "--disaggregation-mode")
	if err != nil {
		return "", err
	}
	if mode != string(component.ComponentType) {
		return "", fmt.Errorf("set --disaggregation-mode %s on the vLLM command", component.ComponentType)
	}

	// An indirect configuration can change which connector vLLM loads.
	for _, arg := range argv[3:] {
		name, _, _ := strings.Cut(arg, "=")
		name = strings.ReplaceAll(name, "_", "-")
		if name == "--config" || name == "--connector" || name == "--" || strings.HasPrefix(name, kvTransferConfigFlag+".") {
			return "", fmt.Errorf("high-speed networking cannot verify a vLLM launch with %q", name)
		}
	}
	return role, nil
}

// parseConnector checks the explicit launch before automatic enrollment or transport selection.
func parseConnector(argv []string, role string, localKV bool) (map[string]json.RawMessage, int, error) {
	const flag = kvTransferConfigFlag
	raw, index, err := runtimeFlag(argv, flag)
	if err != nil {
		return nil, -1, err
	}
	config := map[string]json.RawMessage{
		"kv_connector": json.RawMessage(`"NixlConnector"`),
		"kv_role":      json.RawMessage(strconv.Quote(role)),
	}

	// Do not reinterpret connectors or replace an explicitly selected backend.
	if index != -1 {
		config = nil
		if err := json.Unmarshal([]byte(raw), &config); err != nil || config == nil || strings.Contains(raw, "$(") {
			return nil, -1, fmt.Errorf("%s must be a literal JSON object", flag)
		}
		var connector, kvRole string
		if json.Unmarshal(config["kv_connector"], &connector) != nil || connector != "NixlConnector" {
			return nil, -1, fmt.Errorf("%s must use NixlConnector for high-speed networking", flag)
		}
		if json.Unmarshal(config["kv_role"], &kvRole) != nil || (kvRole != role && kvRole != "kv_both") {
			return nil, -1, fmt.Errorf("%s must use kv_role %s or kv_both", flag, role)
		}
		if entry, exists := config["kv_connector_module_path"]; exists && string(entry) != "null" {
			return nil, -1, fmt.Errorf("%s cannot use a custom connector module with high-speed networking", flag)
		}
		if buffer, exists := config["kv_buffer_device"]; exists && localKV {
			var device string
			if json.Unmarshal(buffer, &device) != nil || device != "cuda" {
				return nil, -1, fmt.Errorf("%s kv_buffer_device must be cuda for multi-node NVLink KV", flag)
			}
		}
	}
	return config, index, nil
}

// resolveConnectorArgs returns the container args with a role-correct NIXL backend.
// The non-nil argv starts with python -m dynamo.vllm. Command and argv are read-only.
func resolveConnectorArgs(argv, command []string, role, backend string, localKV bool) ([]string, error) {
	const flag = kvTransferConfigFlag
	config, index, err := parseConnector(argv, role, localKV)
	if err != nil {
		return nil, err
	}

	// Preserve explicit settings when the selected backend is already present.
	extra := map[string]json.RawMessage{}
	if rawExtra, exists := config["kv_connector_extra_config"]; exists {
		if err := json.Unmarshal(rawExtra, &extra); err != nil || extra == nil {
			return nil, fmt.Errorf("%s kv_connector_extra_config must be an object", flag)
		}
	}
	if rawBackends, exists := extra["backends"]; exists {
		var backends []string
		if err := json.Unmarshal(rawBackends, &backends); err != nil || !slices.Equal(backends, []string{backend}) {
			return nil, fmt.Errorf("%s backends must be [%q] on this pool", flag, backend)
		}
		return argv[len(command):], nil
	}

	// The operator can augment args but must leave the authored command untouched.
	if index >= 0 && index < len(command) {
		return nil, fmt.Errorf("move %s to container args or set backends to [%q] explicitly", flag, backend)
	}
	extra["backends"] = json.RawMessage("[" + strconv.Quote(backend) + "]")
	config["kv_connector_extra_config"], err = json.Marshal(extra)
	if err != nil {
		return nil, err
	}
	rendered, err := json.Marshal(config)
	if err != nil {
		return nil, err
	}
	args := slices.Clone(argv[len(command):])
	if index == -1 {
		return append(args, flag, string(rendered)), nil
	}
	argIndex := index - len(command)
	if key, _, inline := strings.Cut(args[argIndex], "="); inline && (key == flag || key == "--kv_transfer_config") {
		args[argIndex] = key + "=" + string(rendered)
	} else {
		args[argIndex] = string(rendered)
	}
	return args, nil
}

type runtimeEnvDefault struct {
	name    string
	value   string
	accepts func(string) bool
}

// resolveRuntimeEnv validates declared transport bindings and returns missing defaults.
// Lists may be nil and are read-only. The worker binding wins over the graph binding.
func resolveRuntimeEnv(general, worker []corev1.EnvVar, defaults []runtimeEnvDefault) ([]corev1.EnvVar, error) {
	var extra []corev1.EnvVar

	// Only literal bindings can prove that a user setting excludes fallback.
	for _, setting := range defaults {
		var selected *corev1.EnvVar
		for _, env := range [][]corev1.EnvVar{worker, general} {
			for i := range env {
				if env[i].Name != setting.name {
					continue
				}
				if selected != nil {
					return nil, fmt.Errorf("declare %s only once in its environment", setting.name)
				}
				selected = &env[i]
			}
			if selected != nil {
				break
			}
		}
		if selected == nil {
			if setting.value != "" {
				extra = append(extra, corev1.EnvVar{Name: setting.name, Value: setting.value})
			}
			continue
		}
		compatible := selected.Value == setting.value
		if setting.accepts != nil {
			compatible = setting.accepts(selected.Value)
		}
		if selected.ValueFrom != nil || !compatible {
			return nil, fmt.Errorf("%s must be a literal value compatible with the selected high-speed transport", setting.name)
		}
	}
	return extra, nil
}

// rdmaOnlyUCX checks the allowlist for RDMA and CUDA memory support.
// The localKV path also requires CUDA IPC.
func rdmaOnlyUCX(value string, localKV bool) bool {
	rdma, cuda, ipc := false, false, false
	for transport := range strings.SplitSeq(value, ",") {
		switch transport {
		case "rc", "rc_x", "rc_v", "rc_verbs", "rc_mlx5", "dc", "dc_x", "dc_mlx5", "ib":
			rdma = true
		case cudaTransport:
			cuda, ipc = true, true
		case "cuda_copy":
			cuda = true
		case "cuda_ipc":
			ipc = true
		case "gdr_copy", "self":
		default:
			return false
		}
	}
	return rdma && cuda && (!localKV || ipc)
}
