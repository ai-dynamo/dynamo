// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

pub use dynamo_kv_indexer::host::RouterHintSourceMetadata;
pub use dynamo_router_protocol::identity::CacheOwnerId;
pub use dynamo_state_sync::membership::kv_state_agent::KvStateIngressProtocol;

mod attachment_owner;
pub use attachment_owner::{KvStateAttachmentDescriptor, KvStateAttachmentOwner};
use dynamo_router_protocol::worker::WorkerWithDpRank;
use dynamo_runtime::protocols::EndpointId;

#[derive(Clone)]
pub struct InventorySource {
    pub owner: CacheOwnerId,
    pub dp_rank: u32,
    pub block_size: u32,
    pub ingress_protocol: KvStateIngressProtocol,
    pub raw_endpoint: String,
    pub raw_topic: String,
    pub image_token_id: Option<u32>,
    pub engine_owned_mm_identity: bool,
    pub process_local_inventory: bool,
    pub router_hint_source: Option<RouterHintSourceMetadata>,
}

impl InventorySource {
    pub(crate) fn descriptor(
        self,
        worker_id: u64,
        endpoint: EndpointId,
    ) -> KvStateAttachmentDescriptor {
        KvStateAttachmentDescriptor {
            cache_owner_id: self.owner,
            worker: WorkerWithDpRank {
                worker_id,
                dp_rank: self.dp_rank,
            },
            kv_state_endpoint: endpoint,
            indexer_domain_id: self.owner.pool().indexer_domain(),
            kv_block_size: self.block_size,
            ingress_protocol: self.ingress_protocol,
            raw_zmq_endpoint: self.raw_endpoint,
            raw_topic: self.raw_topic,
            image_token_id: self.image_token_id,
            video_token_id: None,
            engine_owned_mm_identity: self.engine_owned_mm_identity,
            process_local_inventory: self.process_local_inventory,
            router_hint_source: self.router_hint_source,
        }
    }
}
