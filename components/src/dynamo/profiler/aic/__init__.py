# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""AIConfigurator's task, sweep and selection code for the DGDR v1beta1 profiler.

Copied from the ``aisim`` wheel 0.15.0.dev202611230000000114, where it was
``aisim.sdk.{task_v2,task_v1_compat,sweep,inference_session,pareto_analysis,
picking,predict,predictor,speculative,moe_comm_resolver}``,
``aisim.generator.{enumerate,module_bridge}``, ``aisim.legacy_cli.utils``, and
``build_default_tasks`` and ``_execute_tasks`` with their four helpers from
``aisim.legacy_cli.main``. AISimulate is removing those modules, and this profiler
is their last user. The performance model and its data stay in ``aisim_core``.

The code differs from the source only in its imports. Terminal reporting (the summary table
and the plots) and the deprecation warning on the sweep functions are left out.
Delete this package together with the v1beta1 profiler.
"""
