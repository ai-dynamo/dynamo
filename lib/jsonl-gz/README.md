<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# dynamo-jsonl-gz

A rotating gzip JSONL file writer. Records sent to a `JsonlGzipWriter` are batched off the
caller's task and appended to numbered `.jsonl.gz` segments, which roll over by size or line
count and can be pruned to a fixed number.

Dynamo's request trace (`dynamo-telemetry`) and forward-pass metrics trace (`dynamo-fpm`)
write their files with it.
