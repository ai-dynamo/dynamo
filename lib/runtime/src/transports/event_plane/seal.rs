// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Authenticated encryption of ZMQ event frames under a key shared by the event plane.
//!
//! A sealed frame is
//! `[SEALED_FRAME_VERSION | payload_len u32 | salt | counter u64 | ciphertext | tag]`.
//! Each publishing socket derives its own ChaCha20-Poly1305 key from the shared key, a
//! random salt and its topic, and numbers its frames, so no key and nonce pair is used
//! twice; publishers that share a socket share its counter. The frame header, publisher
//! ID and sequence are authenticated as associated data.

use std::collections::HashMap;
use std::ffi::OsString;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context as _, Result, anyhow, bail};
use bytes::Bytes;
use once_cell::sync::OnceCell;
use ring::aead::{Aad, CHACHA20_POLY1305, LessSafeKey, NONCE_LEN, Nonce, UnboundKey};
use ring::hkdf;
use ring::rand::{SecureRandom, SystemRandom};

use super::frame::{FRAME_HEADER_SIZE, SEALED_FRAME_VERSION};
use crate::config::environment_names::event_plane::DYN_EVENT_PLANE_KEY_PATH;
use crate::discovery::EventTransportKind;

const KEY_LEN: usize = 32;
const SALT_LEN: usize = 16;
const COUNTER_LEN: usize = size_of::<u64>();
const TAG_LEN: usize = 16;
const CIPHERTEXT_START: usize = FRAME_HEADER_SIZE + SALT_LEN + COUNTER_LEN;
const SEAL_OVERHEAD: usize = SALT_LEN + COUNTER_LEN + TAG_LEN;
const AAD_LEN: usize = FRAME_HEADER_SIZE + 2 * size_of::<u64>();
const HKDF_SALT: &[u8] = b"dynamo-event-plane-v1";
const MAX_CACHED_KEYS: usize = 4096;
const DROP_REPORT_INTERVAL: Duration = Duration::from_secs(10);
const MAX_LOGGED_TOPIC_LEN: usize = 256;

/// Read the event-plane key when the runtime is built, so a bad key file fails it before
/// any event transport exists, whichever event plane is used.
pub(crate) fn init_event_plane_key(kind: EventTransportKind) -> Result<()> {
    let key = EventPlaneKey::configured()?;
    if key.is_some() && matches!(kind, EventTransportKind::Nats) {
        tracing::warn!(
            variable = DYN_EVENT_PLANE_KEY_PATH,
            "The event-plane key encrypts only ZMQ event sockets; use NATS_TLS_* to secure NATS"
        );
    }
    Ok(())
}

fn key_path() -> Option<OsString> {
    std::env::var_os(DYN_EVENT_PLANE_KEY_PATH).filter(|path| !path.is_empty())
}

pub(crate) struct EventPlaneKey {
    prk: hkdf::Prk,
}

impl EventPlaneKey {
    /// The process's key, or `None` without `DYN_EVENT_PLANE_KEY_PATH`. A key file that
    /// fails to load is read again on the next call.
    pub(crate) fn configured() -> Result<Option<&'static Self>> {
        static KEY: OnceCell<Option<EventPlaneKey>> = OnceCell::new();
        KEY.get_or_try_init(|| {
            let Some(path) = key_path() else {
                return Ok(None);
            };
            let path = Path::new(&path);
            let key = Self::from_file(path)?;
            tracing::info!(path = %path.display(), "ZMQ event-plane encryption enabled");
            Ok(Some(key))
        })
        .map(Option::as_ref)
    }

    /// Read a key file of exactly 32 raw bytes, the format of `DYN_ROUTER_TRACKING_KEY_FILE`.
    fn from_file(path: &Path) -> Result<Self> {
        let key = std::fs::read(path).with_context(|| {
            format!(
                "Failed to read {DYN_EVENT_PLANE_KEY_PATH} file {}",
                path.display()
            )
        })?;
        if key.len() != KEY_LEN {
            bail!(
                "{DYN_EVENT_PLANE_KEY_PATH} file {} must contain exactly {KEY_LEN} raw bytes; found {}",
                path.display(),
                key.len()
            );
        }
        Ok(Self::from_bytes(&key))
    }

    fn from_bytes(key: &[u8]) -> Self {
        Self {
            prk: hkdf::Salt::new(hkdf::HKDF_SHA256, HKDF_SALT).extract(key),
        }
    }

    fn subkey(&self, salt: &[u8], topic: &[u8]) -> Result<LessSafeKey> {
        let info = [salt, topic];
        let okm = self
            .prk
            .expand(&info, &CHACHA20_POLY1305)
            .map_err(|_| anyhow!("Failed to derive an event-plane frame key"))?;
        Ok(LessSafeKey::new(UnboundKey::from(okm)))
    }

    /// Start sealing the frames of a new publishing socket on `topic`.
    pub(crate) fn sealer(&self, topic: &[u8]) -> Result<Sealer> {
        let mut salt = [0; SALT_LEN];
        SystemRandom::new()
            .fill(&mut salt)
            .map_err(|_| anyhow!("Failed to generate an event-plane salt"))?;
        Ok(Sealer {
            key: self.subkey(&salt, topic)?,
            salt,
            counter: AtomicU64::new(0),
        })
    }
}

pub(crate) struct Sealer {
    key: LessSafeKey,
    salt: [u8; SALT_LEN],
    counter: AtomicU64,
}

impl Sealer {
    /// A sealer under the configured key, or `None` when the event plane is not encrypted.
    pub(crate) fn configured(topic: &str) -> Result<Option<Self>> {
        EventPlaneKey::configured()?
            .map(|key| key.sealer(topic.as_bytes()))
            .transpose()
    }

    pub(crate) fn seal(
        &self,
        publisher_id: u64,
        sequence: u64,
        plaintext: &[u8],
    ) -> Result<Vec<u8>> {
        let counter = self
            .counter
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |counter| {
                counter.checked_add(1)
            })
            .map_err(|_| anyhow!("Event-plane frame counter exhausted"))?;
        let payload_len = u32::try_from(SEAL_OVERHEAD + plaintext.len())
            .context("Event too large for a sealed frame")?;
        let mut header = [0; FRAME_HEADER_SIZE];
        header[0] = SEALED_FRAME_VERSION;
        header[1..].copy_from_slice(&payload_len.to_be_bytes());

        let mut frame = Vec::with_capacity(FRAME_HEADER_SIZE + payload_len as usize);
        frame.extend_from_slice(&header);
        frame.extend_from_slice(&self.salt);
        frame.extend_from_slice(&counter.to_be_bytes());
        frame.extend_from_slice(plaintext);
        let tag = self
            .key
            .seal_in_place_separate_tag(
                nonce(counter.to_be_bytes()),
                aad(&header, publisher_id, sequence),
                &mut frame[CIPHERTEXT_START..],
            )
            .map_err(|_| anyhow!("Failed to seal event frame"))?;
        frame.extend_from_slice(tag.as_ref());
        Ok(frame)
    }
}

/// Opens the frames of one receive loop under the event-plane key.
pub(crate) struct Unsealer {
    key: Option<&'static EventPlaneKey>,
    // Keys that authenticated a frame, by salt, with the topic each was derived for.
    subkeys: HashMap<[u8; SALT_LEN], (Box<[u8]>, LessSafeKey)>,
    dropped: u64,
    last_drop_report: Option<Instant>,
}

impl Unsealer {
    pub(crate) fn configured() -> Result<Self> {
        Ok(Self::new(EventPlaneKey::configured()?))
    }

    pub(crate) fn new(key: Option<&'static EventPlaneKey>) -> Self {
        Self {
            key,
            subkeys: HashMap::new(),
            dropped: 0,
            last_drop_report: None,
        }
    }

    pub(crate) fn needs_open(&self, frame: &[u8]) -> bool {
        self.key.is_some() || frame.first() == Some(&SEALED_FRAME_VERSION)
    }

    /// Open a frame that [`Self::needs_open`]. Returns `None` when the frame is dropped: it is
    /// sealed but this process has no key, unsealed under a key, or fails authentication.
    pub(crate) fn open(
        &mut self,
        frame: &[u8],
        topic: &[u8],
        publisher_id: u64,
        sequence: u64,
    ) -> Option<Bytes> {
        let opened = match self.key {
            Some(key) if frame.first() == Some(&SEALED_FRAME_VERSION) => {
                self.open_sealed(key, frame, topic, publisher_id, sequence)
            }
            Some(_) => Err("unsealed frame, and DYN_EVENT_PLANE_KEY_PATH is set"),
            None => Err("sealed frame, and DYN_EVENT_PLANE_KEY_PATH is not set"),
        };
        match opened {
            Ok(plaintext) => Some(plaintext),
            Err(reason) => {
                self.report_drop(reason, topic, publisher_id);
                None
            }
        }
    }

    fn open_sealed(
        &mut self,
        key: &EventPlaneKey,
        frame: &[u8],
        topic: &[u8],
        publisher_id: u64,
        sequence: u64,
    ) -> Result<Bytes, &'static str> {
        const MALFORMED: &str = "malformed sealed frame";
        let (header, rest) = frame
            .split_first_chunk::<FRAME_HEADER_SIZE>()
            .ok_or(MALFORMED)?;
        let [_, payload_len @ ..] = *header;
        let (salt, rest) = rest.split_first_chunk::<SALT_LEN>().ok_or(MALFORMED)?;
        let (counter, sealed) = rest.split_first_chunk::<COUNTER_LEN>().ok_or(MALFORMED)?;
        if sealed.len() < TAG_LEN
            || u32::from_be_bytes(payload_len) as usize != frame.len() - FRAME_HEADER_SIZE
        {
            return Err(MALFORMED);
        }
        let nonce = nonce(*counter);
        let aad = aad(header, publisher_id, sequence);

        // Decrypt a copy: libzmq can hand one received message to several subscribers.
        let mut plaintext = sealed.to_vec();
        let cached = self
            .subkeys
            .get(salt)
            .filter(|(cached_topic, _)| **cached_topic == *topic);
        let opened = match cached {
            Some((_, subkey)) => subkey
                .open_in_place(nonce, aad, &mut plaintext)
                .map(|plaintext| plaintext.len()),
            None => {
                let subkey = key
                    .subkey(salt, topic)
                    .map_err(|_| "event-plane key derivation failed")?;
                let opened = subkey
                    .open_in_place(nonce, aad, &mut plaintext)
                    .map(|plaintext| plaintext.len());
                // Cache only keys that authenticated a frame, so forged salts can't fill it.
                if opened.is_ok() {
                    if self.subkeys.len() >= MAX_CACHED_KEYS {
                        self.subkeys.clear();
                    }
                    self.subkeys.insert(*salt, (topic.into(), subkey));
                }
                opened
            }
        };
        let len = opened.map_err(|_| "sealed frame failed authentication")?;
        plaintext.truncate(len);
        Ok(Bytes::from(plaintext))
    }

    /// Log dropped frames at most once per interval for this receive loop, with the number
    /// dropped since the last report.
    fn report_drop(&mut self, reason: &'static str, topic: &[u8], publisher_id: u64) {
        self.dropped += 1;
        let now = Instant::now();
        if self
            .last_drop_report
            .is_some_and(|last| now.duration_since(last) < DROP_REPORT_INTERVAL)
        {
            return;
        }
        self.last_drop_report = Some(now);
        let topic = &topic[..topic.len().min(MAX_LOGGED_TOPIC_LEN)];
        tracing::warn!(
            dropped_since_last_report = std::mem::take(&mut self.dropped),
            latest_reason = reason,
            latest_topic = ?String::from_utf8_lossy(topic),
            latest_publisher_id = publisher_id,
            "Dropping ZMQ event frames that fail the event-plane key check"
        );
    }
}

fn nonce(counter: [u8; COUNTER_LEN]) -> Nonce {
    let mut nonce = [0; NONCE_LEN];
    nonce[NONCE_LEN - COUNTER_LEN..].copy_from_slice(&counter);
    Nonce::assume_unique_for_key(nonce)
}

fn aad(header: &[u8; FRAME_HEADER_SIZE], publisher_id: u64, sequence: u64) -> Aad<[u8; AAD_LEN]> {
    let mut aad = [0; AAD_LEN];
    let (head, ids) = aad.split_at_mut(FRAME_HEADER_SIZE);
    head.copy_from_slice(header);
    let (publisher, seq) = ids.split_at_mut(size_of::<u64>());
    publisher.copy_from_slice(&publisher_id.to_be_bytes());
    seq.copy_from_slice(&sequence.to_be_bytes());
    Aad::from(aad)
}

#[cfg(test)]
pub(crate) fn test_key(byte: u8) -> &'static EventPlaneKey {
    Box::leak(Box::new(EventPlaneKey::from_bytes(&[byte; KEY_LEN])))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_opens_only_unchanged_under_its_key_topic_and_identity() {
        let sealer = test_key(1).sealer(b"kv").unwrap();
        let frame = sealer.seal(7, 9, b"event").unwrap();
        assert_ne!(frame, sealer.seal(7, 9, b"event").unwrap());

        // The first open caches the publisher's key; every check below runs with it cached.
        let mut unsealer = Unsealer::new(Some(test_key(1)));
        let event = Some(&b"event"[..]);
        assert_eq!(unsealer.open(&frame, b"kv", 7, 9).as_deref(), event);

        for (topic, publisher_id, sequence) in [("kv2", 7, 9), ("kv", 8, 9), ("kv", 7, 10)] {
            let opened = unsealer.open(&frame, topic.as_bytes(), publisher_id, sequence);
            assert!(opened.is_none());
        }
        assert!(
            Unsealer::new(Some(test_key(2)))
                .open(&frame, b"kv", 7, 9)
                .is_none()
        );
        assert!(Unsealer::new(None).open(&frame, b"kv", 7, 9).is_none());

        let last = frame.len() - 1;
        for index in [
            0,
            1,
            FRAME_HEADER_SIZE,
            CIPHERTEXT_START - 1,
            CIPHERTEXT_START,
            last,
        ] {
            let mut tampered = frame.clone();
            tampered[index] ^= 1;
            assert!(unsealer.open(&tampered, b"kv", 7, 9).is_none());
        }
        for len in [last, CIPHERTEXT_START + TAG_LEN - 1] {
            assert!(unsealer.open(&frame[..len], b"kv", 7, 9).is_none());
        }
        assert_eq!(unsealer.open(&frame, b"kv", 7, 9).as_deref(), event);
    }
}
