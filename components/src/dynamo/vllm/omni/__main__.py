# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os

if "PYTHONHASHSEED" not in os.environ:
    os.environ["PYTHONHASHSEED"] = "0"

# Transformers 5.25+ from_pretrained enables Hub kernels unless USE_HUB_KERNELS is off,
# and fetching them fails under HF_HUB_OFFLINE=1.
os.environ.setdefault("USE_HUB_KERNELS", "0")

from dynamo.vllm.omni.main import main

if __name__ == "__main__":
    main()
