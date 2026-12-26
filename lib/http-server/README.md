<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# dynamo-http-server

`dynamo-http-server` provides the plane-independent HTTP server machinery for Dynamo services, including the TCP/TLS listener, write deadlines, service lifecycle stages, client disconnect monitor, and Prometheus `/metrics` scrape route.
