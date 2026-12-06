# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Parallelization config shared between the profiler and the planner.

``PickedParallelConfig`` stores the full ``(tp, pp, dp, moe_tp, moe_ep, cp)``
tuple that AIConfigurator's picker emits. Both the profiler (which picks) and the
planner (which consumes the pick to bootstrap perf models) need this type, so
it lives under ``dynamo.planner.config`` rather than the profiler tree.

It is a pydantic ``BaseModel`` so it serialises cleanly into the planner
ConfigMap as part of ``AICInterpolationSpec``.
"""

from pydantic import BaseModel, ConfigDict

from dynamo.common.gpu_topology import physical_gpu_count


class PickedParallelConfig(BaseModel):
    """Lightweight representation of a picked parallelization config.

    Uses the same ``(tp, pp, dp, moe_tp, moe_ep, cp)`` tuple that AIC's
    enumeration and picking pipelines produce. Frozen so instances are hashable.

    ``cp`` is the picked context-parallel size (the picker's ``(p)cp``
    column). It defaults to 1 so picks without CP, and planner ConfigMaps
    serialised before the field existed, keep loading unchanged.
    """

    model_config = ConfigDict(frozen=True)

    tp: int = 1
    pp: int = 1
    dp: int = 1
    moe_tp: int = 1
    moe_ep: int = 1
    cp: int = 1

    @property
    def num_gpus(self) -> int:
        """Physical GPU count per engine across all pipeline stages.

        ``dp`` models attention-DP for AIC and interpolation purposes. When
        attention-DP is layered on top of tensor parallelism it reuses the
        existing TP ranks rather than multiplying the engine width again, so we
        treat the widest parallel axis per pipeline stage as the physical width.

        For dense picks this reduces to ``max(tp, dp)``; for MoE picks the
        expert width ``moe_tp * moe_ep`` captures the same physical engine
        width and keeps pure DEP / hybrid MoE picks at the expected GPU count.
        """
        return physical_gpu_count(
            tensor=self.tp,
            pipeline=self.pp,
            attention_data=self.dp,
            moe_tensor=self.moe_tp,
            moe_expert=self.moe_ep,
        )

    @property
    def tp_size(self) -> int:
        """Effective TP for KV-head splitting (TP or TEP; 1 for DEP).

        .. warning::
            KV-head-split semantics ONLY. This is **NOT** the same quantity as
            AIConfigurator's ``ModelConfig.tp_size`` (which is attention TP
            per rank). Never pass this value into AIC kwargs — use
            :func:`picked_to_aic_model_config_kwargs` instead.
        """
        if self.moe_ep > 1:
            return 1
        if self.moe_tp > 1:
            return self.moe_tp
        return self.tp

    def label(self) -> str:
        """Build a label that is injective across all six parallel dimensions.

        Encodes ``(tp, pp, dp, moe_tp, moe_ep, cp)`` so distinct topologies
        never collide. Default-1 dimensions are omitted for readability.

        Examples (MoE picks)::

            (tp=2, dp=1, moe_tp=2, moe_ep=1) -> "tp2-moetp2"
            (tp=2, dp=1, moe_tp=1, moe_ep=2) -> "tp2-moeep2"
            (tp=1, dp=2, moe_tp=1, moe_ep=2) -> "tp1-dp2-moeep2"
            (tp=4, dp=1, moe_tp=4, moe_ep=1) -> "tp4-moetp4"
            (tp=1, dp=1, moe_tp=4, moe_ep=1, cp=4) -> "tp1-moetp4-cp4"

        The prior 3-bucket form (``dep{moe_ep}`` / ``tep{moe_tp}`` / ``tp{tp}``)
        collapsed ``(tp=2, moe_ep=2)`` and ``(tp=1, dp=2, moe_ep=2)`` to the
        same ``"dep2"`` string, which corrupted ``thorough.py`` work_dir
        naming and ``dynamo.profiler.aic.picking`` ``groupby("parallel")``
        dedup.
        """
        parts = [f"tp{self.tp}"]
        if self.pp > 1:
            parts.append(f"pp{self.pp}")
        if self.dp > 1:
            parts.append(f"dp{self.dp}")
        if self.moe_tp > 1:
            parts.append(f"moetp{self.moe_tp}")
        if self.moe_ep > 1:
            parts.append(f"moeep{self.moe_ep}")
        if self.cp > 1:
            parts.append(f"cp{self.cp}")
        return "-".join(parts)


def picked_to_aic_model_config_kwargs(p: PickedParallelConfig) -> dict[str, int]:
    """Map a ``PickedParallelConfig`` to AIConfigurator ``ModelConfig`` kwargs.

    Returned keys: ``tp_size``, ``pp_size``, ``moe_tp_size``, ``moe_ep_size``,
    ``attention_dp_size``, ``cp_size``.

    For MoE picks AIC's picker always emits
    ``tp × dp × cp == moe_tp × moe_ep`` (the attention-layer GPU width matches
    the MoE-layer GPU width per replica), so the mapping is simply:

    * ``tp_size = p.tp`` (AIC's attention TP per rank)
    * ``attention_dp_size = p.dp``
    * ``cp_size = p.cp``
    * ``moe_tp_size = p.moe_tp``
    * ``moe_ep_size = p.moe_ep``
    * ``pp_size = p.pp``

    This satisfies AIC's MoE-only assertion
    ``tp_size × attention_dp_size × cp_size == moe_tp_size × moe_ep_size`` by
    construction. For dense picks (``moe_tp = moe_ep = 1``) the assertion
    does not apply — AIC's ``BaseModel`` ignores the MoE fields.

    Do **not** derive ``tp_size`` from :attr:`PickedParallelConfig.tp_size`
    — that property has KV-head-split semantics that conflict with AIC's
    definition (it returns 1 for DEP, which breaks the identity).
    """
    return {
        "tp_size": p.tp,
        "pp_size": p.pp,
        "moe_tp_size": p.moe_tp,
        "moe_ep_size": p.moe_ep,
        "attention_dp_size": p.dp,
        "cp_size": p.cp,
    }
