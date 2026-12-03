<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# dynamo-fpm

`dynamo-fpm` publishes worker Forward Pass Metrics (FPM) to the Dynamo event plane, providing both `FpmEventRelay` for raw ZMQ streams from engine schedulers and `FpmDirectPublisher` for in-process engines.
