# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Topology B of disaggregated speculative decoding: the adapter between Dynamo and one draft
decoder's session service.

- ``python -m dynamo.spec_decode_adapter`` runs an adapter for one draft decoder
  (:mod:`.engine`), or a standby on a node rank other than 0 (:mod:`.standby`).
- ``python -m dynamo.spec_decode_adapter.prefill_server`` registers a draft prefill server
  for the frontend to choose (:mod:`.prefill_server`).
- ``python -m dynamo.spec_decode_adapter.fake_service`` runs a fake session service for tests
  (:mod:`.fake_service`), with a fault channel (:mod:`.faults`).

:mod:`.protocol` holds what the adapter shares with the frontend, and the
:class:`~.protocol.SessionClient` interface. :mod:`.line_protocol` is the reference session
protocol, version 2, which :mod:`.tcp_client` speaks.

Importing this package loads no Dynamo runtime; :mod:`.engine`, :mod:`.standby` and
:mod:`.prefill_server` do.
"""
