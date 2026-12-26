# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from dataclasses import dataclass
from typing import Optional

from dynamo.planner.config.backend_components import WORKER_COMPONENT_NAMES
from dynamo.planner.config.defaults import SubComponentType
from dynamo.planner.core.types import PrefillKVLayout


@dataclass
class WorkerInfo:
    """Consolidated worker metadata for the planner.

    Populated from MDC (DynamoWorkerMetadata CRs) in Kubernetes mode,
    with fallback to DGD container-arg parsing, then hard-coded defaults.
    """

    # Component / endpoint names used for scaling and runtime client creation
    k8s_name: Optional[str] = None
    component_name: Optional[str] = None
    endpoint: Optional[str] = None

    # Runtime configuration from MDC
    model_name: Optional[str] = None
    total_kv_blocks: Optional[int] = None
    kv_cache_block_size: Optional[int] = None
    prefill_kv_allocation: Optional[PrefillKVLayout] = None
    max_num_seqs: Optional[int] = None
    max_num_batched_tokens: Optional[int] = None
    context_length: Optional[int] = None
    speculative_nextn: Optional[int] = None
    sglang_mixed_chunk: Optional[bool] = None
    sglang_prefill_chunk_size: Optional[int] = None
    sglang_prefill_page_size: Optional[int] = None

    @property
    def max_kv_tokens(self) -> Optional[int]:
        if self.total_kv_blocks is not None and self.kv_cache_block_size is not None:
            return self.total_kv_blocks * self.kv_cache_block_size
        return None

    def summary(self) -> str:
        parts = [f"k8s_name={self.k8s_name}"]
        parts.append(f"component={self.component_name}")
        parts.append(f"endpoint={self.endpoint}")
        if self.model_name is not None:
            parts.append(f"model={self.model_name}")
        if self.max_kv_tokens is not None:
            parts.append(f"max_kv_tokens={self.max_kv_tokens}")
        if self.max_num_seqs is not None:
            parts.append(f"max_num_seqs(max_bs)={self.max_num_seqs}")
        if self.max_num_batched_tokens is not None:
            parts.append(f"max_num_batched_tokens={self.max_num_batched_tokens}")
        if self.context_length is not None:
            parts.append(f"context_length={self.context_length}")
        if self.speculative_nextn is not None:
            parts.append(f"speculative_nextn={self.speculative_nextn}")
        return ", ".join(parts)


def build_worker_info_from_defaults(
    backend: str, sub_component_type: SubComponentType
) -> WorkerInfo:
    """Build a WorkerInfo populated only from hard-coded backend defaults."""
    names = WORKER_COMPONENT_NAMES.get(backend)
    if names is None:
        return WorkerInfo()
    if sub_component_type == SubComponentType.PREFILL:
        return WorkerInfo(
            k8s_name=names.prefill_worker_k8s_name,
            component_name=names.prefill_worker_component_name,
            endpoint=names.prefill_worker_endpoint,
        )
    else:
        return WorkerInfo(
            k8s_name=names.decode_worker_k8s_name,
            component_name=names.decode_worker_component_name,
            endpoint=names.decode_worker_endpoint,
        )
