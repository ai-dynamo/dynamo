# SPDX-FileCopyrightText: Copyright (c) 2025-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Back-compat import path for ``PickedParallelConfig``.

``PickedParallelConfig`` has been relocated to
``dynamo.planner.config.parallelization`` so both the profiler and the planner
can share it. It is re-exported here for back-compat.
"""

from dynamo.planner.config.parallelization import PickedParallelConfig

__all__ = ["PickedParallelConfig"]
