# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os

if "PYTHONHASHSEED" not in os.environ:
    os.environ["PYTHONHASHSEED"] = "0"

# Transformers 5.25+ from_pretrained enables Hub kernels unless USE_HUB_KERNELS is off,
# and fetching them fails under HF_HUB_OFFLINE=1.
os.environ.setdefault("USE_HUB_KERNELS", "0")

if __name__ == "__main__":
    from dynamo.common.snapshot.restore_context import maybe_run_restore_standby_mode

    # Check before importing dynamo.vllm.main: restore standby mode must capture
    # env and hold without importing vLLM or constructing backend/runtime state.
    maybe_run_restore_standby_mode()

    from dynamo.vllm.main import main

    main()
