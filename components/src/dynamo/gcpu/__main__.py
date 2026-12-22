# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dynamo.common.backend.run import run
from dynamo.gcpu.engine import GcpuEngine

if __name__ == "__main__":
    run(GcpuEngine)
