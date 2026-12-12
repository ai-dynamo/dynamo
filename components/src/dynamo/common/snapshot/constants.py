# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Constants shared by Dynamo snapshot helpers."""

KUBERNETES_REQUIRED_ENV_NAMES = {
    "DYN_NAMESPACE",
    "DYN_COMPONENT",
    "DYN_PARENT_DGD_K8S_NAME",
    "DYN_PARENT_DGD_K8S_NAMESPACE",
    "POD_NAME",
    "POD_NAMESPACE",
    "POD_UID",
}
KUBERNETES_OPTIONAL_ENV_NAMES = {"DYN_NAMESPACE_WORKER_SUFFIX"}
SNAPSHOT_CONTROL_DIR_ENV = "DYN_SNAPSHOT_CONTROL_DIR"
SNAPSHOT_CONTROL_DIR = "/snapshot-control"
SNAPSHOT_RESTORE_CONTEXT_FILE = "restore-context.json"
SNAPSHOT_RESTORE_STANDBY_ENV = "SNAPSHOT_RESTORE_STANDBY"
SNAPSHOT_RESTORE_PROXY_BINARY = "snapshot-restore-proxy"

# Must match the public file-name constants in
# github.com/ai-dynamo/snapshot/api/podcontract.
SNAPSHOT_COMPLETE_FILE = "snapshot-complete"
RESTORE_COMPLETE_FILE = "restore-complete"
RESTORE_FAILED_FILE = "restore-failed"
READY_FOR_SNAPSHOT_FILE = "ready-for-snapshot"

RESTORE_RUNTIME_ENV_NAMES = {
    # Parsed Python runtime config that must also refresh the in-memory config
    # passed to create_runtime().
    "DYN_DISCOVERY_BACKEND",
    "DYN_REQUEST_PLANE",
    "DYN_EVENT_PLANE",
    # Destination policy replaces the temporary capture-time offline override.
    "HF_HUB_OFFLINE",
    # DistributedRuntime infrastructure env read after restore.
    "DYN_EVENT_PLANE_HOST",
    "DYN_TCP_RPC_HOST",
    "DYN_TCP_RPC_PORT",
    "DYN_TCP_RESPONSE_STREAM_HOST",
    "DYN_TCP_RESPONSE_STREAM_PORT",
    "DYN_TCP_LISTEN_BACKLOG",
    "NATS_SERVER",
    "ETCD_ENDPOINTS",
    # Runtime system server/readiness env read after restore.
    "DYN_SYSTEM_PORT",
    "DYN_HEALTH_CHECK_ENABLED",
    "DYN_SYSTEM_STARTING_HEALTH_STATUS",
    "DYN_SYSTEM_USE_ENDPOINT_HEALTH_STATUS",
    "DYN_SYSTEM_HOST",
    "DYN_SYSTEM_HEALTH_PATH",
    "DYN_SYSTEM_LIVE_PATH",
    # Kubernetes discovery mode env read when the restored runtime registers.
    "DYN_KUBE_DISCOVERY_MODE",
    "CONTAINER_NAME",
    # Served model name a restored worker registers under: one snapshot can
    # back many deployments, each naming its model.
    "DYN_SERVED_MODEL_NAME",
    # Target identity and failover policy consumed after engine construction.
    "ENGINE_ID",
    "FAILOVER_LOCK_PATH",
    "DYN_VLLM_GMS_SHADOW_MODE",
    "DYN_GMS_USE_V1",
    # Optional non-secret platform endpoints that may be consumed after restore.
    "MODEL_EXPRESS_URL",
    "PROMETHEUS_ENDPOINT",
}
