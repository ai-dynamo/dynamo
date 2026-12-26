#  SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#  SPDX-License-Identifier: Apache-2.0

"""The Dynamo CPU Scheduler runs agents' tool calls in sandboxes, on any
sandbox runtime that has a driver.

Experimental: the interface can change between releases. This package holds
the driver interface (`dynamo.cpu_scheduler.driver`), its types
(`dynamo.cpu_scheduler.types`), a reference driver that runs nothing
(`dynamo.cpu_scheduler.drivers.noop`) and checks any driver can run against
itself (`dynamo.cpu_scheduler.conformance`).
"""
