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

# ARM64 manifest for the public lmsysorg/sglang:glm-5.4 image.
ARG GLM54_PLATFORM=linux/arm64
FROM --platform=${GLM54_PLATFORM} lmsysorg/sglang@sha256:220cc7a976afd21b8ebeb9d3277d1dba80a7e1b757b8b5bdb2fb24d8e9e8831f

COPY requirements.txt /tmp/glm54-dynamo-requirements.txt
# Preserve SGLang's model-specific engine, kernels, and framework dependencies.
RUN python3 -m pip install --no-cache-dir --no-deps --require-hashes \
        -r /tmp/glm54-dynamo-requirements.txt \
    && python3 -c 'import dynamo.llm'

ENTRYPOINT []
CMD ["python3", "--version"]
