// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! KV-transfer domains, for both settings: which prefill workers can push KV to a decoder, and
//! the pin that keeps a prefill in a decoder's domain in routing modes that ignore taints.
//!
//! Domains compare as [`check_kv_transfer_domains`] compares them: by their required taints.

use std::collections::HashSet;

use dynamo_frontend_protocols::worker::llm_backend::PreprocessedRequest;
use dynamo_scheduler::host::RoutingConstraints;

use super::super::{PrefillBinding, PrefillRouter, decode_first::check_kv_transfer_domains};

/// A decoder that prefills push KV to.
pub(super) struct Decoder {
    pub(super) worker_id: u64,
    /// Its KV-transfer constraints; `None` when it has no KV-transfer domain.
    pub(super) constraints: Option<RoutingConstraints>,
}

impl Decoder {
    /// Whether one of `domains` is this decoder's.
    pub(super) fn in_any(&self, domains: &[HashSet<String>]) -> bool {
        let required = self
            .constraints
            .as_ref()
            .map(|constraints| constraints.required_taints.clone())
            .unwrap_or_default();
        domains.contains(&required)
    }
}

impl PrefillRouter {
    /// Whether `binding` has a live worker in the decoder's KV-transfer domain; any live worker
    /// while the decoder is unknown.
    pub(super) fn can_push_to(&self, binding: &PrefillBinding, decoder: Option<&Decoder>) -> bool {
        match decoder {
            Some(decoder) => !self.workers_in_domain(binding, decoder).1.is_empty(),
            None => !binding.router.available_worker_ids().is_empty(),
        }
    }

    /// How many live workers `binding` has, and those of them in the decoder's KV-transfer
    /// domain.
    pub(super) fn workers_in_domain(
        &self,
        binding: &PrefillBinding,
        decoder: &Decoder,
    ) -> (usize, Vec<u64>) {
        let live = binding.router.available_worker_ids();
        let in_domain = live
            .iter()
            .copied()
            .filter(|&worker_id| {
                self.provider
                    .prefill_worker_info(&binding.endpoint_id, worker_id)
                    .is_ok_and(|info| {
                        check_kv_transfer_domains(
                            info.kv_transfer_constraints.as_ref(),
                            decoder.constraints.as_ref(),
                        )
                        .is_ok()
                    })
            })
            .collect();
        (live.len(), in_domain)
    }

    /// The KV-transfer domains of the prefill workers of `binding` that `request` can reach:
    /// the worker it names, or every live one. A worker without a domain has the empty one; a
    /// worker whose domain cannot be derived has none.
    pub(super) fn prefill_domains(
        &self,
        binding: &PrefillBinding,
        request: &PreprocessedRequest,
    ) -> Vec<HashSet<String>> {
        let named = request
            .routing
            .as_ref()
            .and_then(|routing| routing.prefill_worker_id);
        let workers = match named {
            Some(worker_id) => vec![worker_id],
            None => binding.router.available_worker_ids().into_iter().collect(),
        };
        let mut domains: Vec<HashSet<String>> = Vec::new();
        for worker_id in workers {
            let Ok(info) = self
                .provider
                .prefill_worker_info(&binding.endpoint_id, worker_id)
            else {
                continue;
            };
            let domain = info
                .kv_transfer_constraints
                .map(|constraints| constraints.required_taints)
                .unwrap_or_default();
            if !domains.contains(&domain) {
                domains.push(domain);
            }
        }
        domains
    }

    /// KV-aware routing honors the decoder's KV-transfer domain when it picks a prefill
    /// worker; round-robin and random routing don't. For those, pick a worker in the domain
    /// here, at random, and pin the prefill to it, so the domain holds in every routing mode.
    /// A request that already names its prefill worker, or a binding whose live workers are
    /// all in the domain, is left to the routing mode.
    pub(super) fn pin_prefill_in_domain(
        &self,
        binding: &PrefillBinding,
        decoder: &Decoder,
        request: &mut PreprocessedRequest,
    ) {
        if binding.router.kv_router_if_enabled().is_some()
            || binding.prefill_router_mode.is_direct_routing()
            || request.routing.as_ref().is_some_and(|routing| {
                routing.prefill_worker_id.is_some() || routing.backend_instance_id.is_some()
            })
        {
            return;
        }
        let (live, in_domain) = self.workers_in_domain(binding, decoder);
        if in_domain.is_empty() || in_domain.len() == live {
            return;
        }
        let worker_id = in_domain[rand::random_range(0..in_domain.len())];
        request.routing_mut().prefill_worker_id = Some(worker_id);
    }
}
