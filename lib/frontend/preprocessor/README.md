<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# dynamo-preprocessor

`dynamo-preprocessor` transforms incoming client requests into tokenized `PreprocessedRequest` payloads (chat templates, tool choice, structural tags, media decoding, multimodal routing metadata, and speculative prefill) and detokenizes engine output streams back into API responses.
