// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use bytes::Bytes;
use dynamo_kv_indexer::cuckoo::{DcCkfDelta, DcCkfFormatIdentity, ProducerIdentity};

use super::cbi1 as images;
use super::hub::HubSnapshot;

/// Lets drivers distinguish snapshot bootstrap from live deltas without decoding CBI1.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PublicationFrameKind {
    /// One bounded, ordered chunk of a full CKF snapshot.
    SnapshotChunk,
    /// One contiguous CKF delta containing absolute bucket images.
    Delta,
}

/// Canonical, transport-independent publication for one producer generation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PublicationFrame {
    identity: ProducerIdentity,
    base_sequence: u64,
    sequence: u64,
    kind: PublicationFrameKind,
    payload: Bytes,
}

impl PublicationFrame {
    /// Producer generation that owns this frame.
    pub(crate) const fn identity(&self) -> ProducerIdentity {
        self.identity
    }

    /// Sequence that must already be applied before this frame.
    pub(crate) const fn base_sequence(&self) -> u64 {
        self.base_sequence
    }

    /// Sequence after this frame is applied.
    pub(crate) const fn sequence(&self) -> u64 {
        self.sequence
    }

    /// Snapshot or delta semantics of this frame.
    pub(crate) const fn kind(&self) -> PublicationFrameKind {
        self.kind
    }

    /// Opaque canonical CBI1 payload for transport by a driver.
    pub(crate) const fn payload(&self) -> &Bytes {
        &self.payload
    }

    pub(crate) fn queued_bytes(&self) -> usize {
        // Reserve envelope headroom so per-subscriber byte limits also bound framing overhead.
        self.payload.len().saturating_add(256)
    }

    #[cfg(test)]
    pub(crate) fn test_frame(
        identity: ProducerIdentity,
        base_sequence: u64,
        sequence: u64,
        kind: PublicationFrameKind,
    ) -> Self {
        Self {
            identity,
            base_sequence,
            sequence,
            kind,
            payload: Bytes::new(),
        }
    }
}

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub(crate) enum Cbi1AdapterError {
    #[error(transparent)]
    Format(#[from] images::FormatError),
    #[error(transparent)]
    Wire(#[from] images::ImagesWireError),
    #[error(
        "unsupported CKF format identity: version={format_version}, fingerprint_bits={fingerprint_bits}, slots_per_bucket={slots_per_bucket}"
    )]
    UnsupportedFormatIdentity {
        format_version: u16,
        fingerprint_bits: u8,
        slots_per_bucket: u8,
    },
    #[error("snapshot has {actual} buckets, format declares {expected}")]
    SnapshotBucketCount { expected: usize, actual: usize },
    #[error("delta bucket index {0} exceeds the CBI1 u32 address space")]
    BucketIndexOverflow(usize),
}

pub(crate) struct Cbi1SnapshotFrames {
    snapshot: HubSnapshot,
    format: images::FilterFormat,
    next_chunk: usize,
    chunk_count: usize,
}

impl Iterator for Cbi1SnapshotFrames {
    type Item = PublicationFrame;

    fn next(&mut self) -> Option<Self::Item> {
        if self.next_chunk == self.chunk_count {
            return None;
        }
        let chunk_index = self.next_chunk;
        self.next_chunk += 1;
        let start = chunk_index * images::SNAPSHOT_CHUNK_BUCKETS;
        let end = (start + images::SNAPSHOT_CHUNK_BUCKETS).min(self.snapshot.buckets().len());
        let identity = self.snapshot.identity();
        let sequence = self.snapshot.sequence();
        Some(PublicationFrame {
            identity,
            base_sequence: sequence,
            sequence,
            kind: PublicationFrameKind::SnapshotChunk,
            payload: images::encode_snapshot_chunk(
                self.format,
                identity.cluster_id().get(),
                sequence,
                chunk_index,
                self.chunk_count as u32,
                &self.snapshot.buckets()[start..end],
            )
            .into(),
        })
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.chunk_count - self.next_chunk;
        (remaining, Some(remaining))
    }
}

impl ExactSizeIterator for Cbi1SnapshotFrames {}

pub(crate) fn encode_snapshot(
    snapshot: HubSnapshot,
) -> Result<Cbi1SnapshotFrames, Cbi1AdapterError> {
    let format = filter_format(snapshot.identity().format())?;
    if snapshot.buckets().len() != format.bucket_count {
        return Err(Cbi1AdapterError::SnapshotBucketCount {
            expected: format.bucket_count,
            actual: snapshot.buckets().len(),
        });
    }
    Ok(Cbi1SnapshotFrames {
        chunk_count: snapshot
            .buckets()
            .len()
            .div_ceil(images::SNAPSHOT_CHUNK_BUCKETS),
        snapshot,
        format,
        next_chunk: 0,
    })
}

pub(crate) fn encode_delta(delta: &DcCkfDelta) -> Result<PublicationFrame, Cbi1AdapterError> {
    let identity = delta.identity();
    let format = filter_format(identity.format())?;
    let mut bucket_images = Vec::with_capacity(delta.images().len());
    for image in delta.images() {
        bucket_images.push(images::BucketImage {
            bucket: u32::try_from(image.bucket())
                .map_err(|_| Cbi1AdapterError::BucketIndexOverflow(image.bucket()))?,
            value: image.value(),
        });
    }
    Ok(PublicationFrame {
        identity,
        base_sequence: delta.base_sequence(),
        sequence: delta.sequence(),
        kind: PublicationFrameKind::Delta,
        payload: images::encode_delta(
            format,
            identity.cluster_id().get(),
            delta.base_sequence(),
            delta.sequence(),
            &bucket_images,
        )?
        .into(),
    })
}

fn filter_format(format: DcCkfFormatIdentity) -> Result<images::FilterFormat, Cbi1AdapterError> {
    if format.format_version() != images::FORMAT_VERSION
        || format.fingerprint_bits() != images::FINGERPRINT_BITS
        || format.slots_per_bucket() != images::SLOTS_PER_BUCKET
    {
        return Err(Cbi1AdapterError::UnsupportedFormatIdentity {
            format_version: format.format_version(),
            fingerprint_bits: format.fingerprint_bits(),
            slots_per_bucket: format.slots_per_bucket(),
        });
    }
    Ok(images::FilterFormat::new(
        format.seed(),
        format.bucket_count(),
    )?)
}

#[cfg(test)]
mod tests {
    use dynamo_kv_events::event::{
        KvCacheEvent, KvCacheEventData, KvCacheStoreData, KvCacheStoredBlockData, RouterEvent,
    };
    use dynamo_kv_hashing::routing::{
        BlockHashOptions, compute_block_hash_for_seq, compute_seq_hash_for_block,
    };
    use dynamo_kv_hashing::{ExternalSequenceBlockHash, LocalBlockHash};
    use dynamo_kv_indexer::cuckoo::{
        CkfConfig, ConsumerInstanceId, DcCkfState, LaneLease, ProducerIdentity,
    };
    use dynamo_router_protocol::identity::{
        CacheSemanticsId, ClusterId, IdentitySource, IndexerDomainId, PoolId, RoutingScopeId,
    };

    use super::*;
    use crate::identity::{
        CanonicalModelId, CanonicalModelRegistration, KvQueryHashFormat, KvQuerySemantics,
        ModelAlias, ModelTarget,
    };

    fn pool_id(seed: u8) -> PoolId {
        PoolId::new(
            IndexerDomainId::new(
                CacheSemanticsId::new([seed; 16], IdentitySource::Explicit),
                RoutingScopeId::new([seed.wrapping_add(1); 16], IdentitySource::Explicit),
            ),
            ClusterId::new(7),
        )
    }

    fn stored_event(
        event_id: u64,
        parent_sequence_hash: Option<u64>,
        local_hashes: &[LocalBlockHash],
        sequence_hashes: &[u64],
    ) -> RouterEvent {
        const EXTERNAL_MASK: u64 = 0xC0DE_CAFE_D15C_0A11;
        RouterEvent::new(
            1,
            KvCacheEvent {
                event_id,
                data: KvCacheEventData::Stored(KvCacheStoreData {
                    parent_hash: parent_sequence_hash
                        .map(|hash| ExternalSequenceBlockHash(hash ^ EXTERNAL_MASK)),
                    start_position: None,
                    blocks: local_hashes
                        .iter()
                        .zip(sequence_hashes)
                        .map(|(local_hash, sequence_hash)| KvCacheStoredBlockData {
                            block_hash: ExternalSequenceBlockHash(*sequence_hash ^ EXTERNAL_MASK),
                            tokens_hash: *local_hash,
                            mm_extra_info: None,
                            lookahead_tokens_hash: None,
                        })
                        .collect(),
                }),
                dp_rank: 0,
            },
        )
    }

    fn resolve_registration<'a>(
        registrations: &'a [CanonicalModelRegistration],
        requested_model: &str,
    ) -> &'a CanonicalModelRegistration {
        registrations
            .iter()
            .find(|registration| {
                registration.model().as_str() == requested_model
                    || registration
                        .aliases()
                        .iter()
                        .any(|alias| alias.as_str() == requested_model)
            })
            .expect("request must resolve through the advertised registration")
    }

    fn assert_cbi1_query_round_trip(hash_format: KvQueryHashFormat, via_lora_alias: bool) {
        let semantics = KvQuerySemantics::new(4, hash_format).unwrap();
        let base_model = CanonicalModelId::new("llama").unwrap();
        let registration = if via_lora_alias {
            let adapter = CanonicalModelId::new("tenant-a").unwrap();
            CanonicalModelRegistration::with_target(
                adapter.clone(),
                ModelTarget::Lora {
                    base_model,
                    adapter,
                },
                vec![ModelAlias::new("tenant-chat").unwrap()],
            )
        } else {
            CanonicalModelRegistration::with_target(
                base_model.clone(),
                ModelTarget::Base { base_model },
                Vec::new(),
            )
        };
        let requested_model = if via_lora_alias {
            "tenant-chat"
        } else {
            "llama"
        };
        let registrations = [registration];
        let resolved = resolve_registration(&registrations, requested_model);
        let canonical_lora = match resolved.target() {
            ModelTarget::Lora { adapter, .. } => Some(adapter.as_str()),
            ModelTarget::Base { .. } => None,
        };
        let hash_options = BlockHashOptions {
            lora_name: canonical_lora,
            cache_namespace: Some("tenant-ns"),
            lookahead_tokens: Some(u32::from(
                semantics.hash_format() == KvQueryHashFormat::DynamoEagleV1,
            )),
            ..Default::default()
        };
        let initial_tokens = (0..13).collect::<Vec<u32>>();
        let expanded_tokens = (0..21).collect::<Vec<u32>>();
        let initial_local =
            compute_block_hash_for_seq(&initial_tokens, semantics.kv_block_size(), hash_options);
        let expanded_local =
            compute_block_hash_for_seq(&expanded_tokens, semantics.kv_block_size(), hash_options);
        assert!(expanded_local.starts_with(&initial_local));
        assert!(expanded_local.len() > initial_local.len());
        let initial_sequence = compute_seq_hash_for_block(&initial_local);
        let expanded_sequence = compute_seq_hash_for_block(&expanded_local);

        let mut config = CkfConfig::new(64);
        config.publish_every_n_events = 1;
        let mut producer = DcCkfState::new(config).unwrap();
        let initial =
            producer.apply_event(stored_event(1, None, &initial_local, &initial_sequence));
        assert!(initial.first_error().is_none());
        assert!(initial.publication().is_some());
        let (_, buckets) = producer.barrier_snapshot().unwrap();

        let pool_id =
            pool_id(hash_format.identity_version() as u8 + if via_lora_alias { 10 } else { 0 });
        let identity = ProducerIdentity::new(pool_id, 11, 1, producer.format());
        let consumer_instance = ConsumerInstanceId::new(13);
        let lease = LaneLease::new(consumer_instance, 0, 1);
        let hub_snapshot = HubSnapshot::from_actor(identity, lease, 1, &buckets);
        let wire_format =
            images::FilterFormat::new(identity.format().seed(), identity.format().bucket_count())
                .unwrap();
        let mut assembly = images::SnapshotAssembly::new(wire_format);
        let mut assembled = None;
        for frame in encode_snapshot(hub_snapshot).unwrap() {
            assert_eq!(frame.identity, identity);
            assert_eq!(frame.kind, PublicationFrameKind::SnapshotChunk);
            let decoded = images::decode(wire_format, &frame.payload).unwrap();
            if let Some(snapshot) = assembly.absorb(&decoded).unwrap() {
                assembled = Some(snapshot);
            }
        }
        let (snapshot_sequence, snapshot_images) =
            assembled.expect("all CBI1 snapshot chunks must assemble");
        let mut decoded_buckets = vec![0; wire_format.bucket_count];
        for image in snapshot_images {
            decoded_buckets[image.bucket as usize] = image.value;
        }
        assert_eq!(snapshot_sequence, 1);
        assert_eq!(decoded_buckets.as_slice(), buckets.as_ref());

        let delta_outcome = producer.apply_event(stored_event(
            2,
            initial_sequence.last().copied(),
            &expanded_local[initial_local.len()..],
            &expanded_sequence[initial_sequence.len()..],
        ));
        assert!(delta_outcome.first_error().is_none());
        let batch = delta_outcome
            .into_publication()
            .expect("publication threshold emits the delta");
        let producer_delta = DcCkfDelta::new(identity, lease, 1, 2, batch.images().to_vec());
        let delta_frame = encode_delta(&producer_delta).unwrap();
        assert_eq!(delta_frame.kind, PublicationFrameKind::Delta);
        let decoded = images::decode(wire_format, &delta_frame.payload).unwrap();
        let images::ImagesFrame::Delta {
            header,
            base_epoch,
            images,
        } = decoded
        else {
            panic!("encoded Relay delta decoded as a snapshot chunk");
        };
        assert_eq!(header.cluster_id, identity.cluster_id().get());
        assert_eq!(base_epoch, 1);
        assert_eq!(header.epoch, 2);
        for image in images {
            decoded_buckets[image.bucket as usize] = image.value;
        }
        let (_, expected_buckets) = producer.barrier_snapshot().unwrap();
        assert_eq!(decoded_buckets.as_slice(), expected_buckets.as_ref());
    }

    #[test]
    fn cbi1_snapshot_and_delta_preserve_standard_eagle_and_lora_query_spaces() {
        for hash_format in [
            KvQueryHashFormat::DynamoStandardV1,
            KvQueryHashFormat::DynamoEagleV1,
        ] {
            assert_cbi1_query_round_trip(hash_format, false);
            assert_cbi1_query_round_trip(hash_format, true);
        }
    }
}
