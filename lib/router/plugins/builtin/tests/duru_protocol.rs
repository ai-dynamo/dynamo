// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(target_os = "linux")]

use dynamo_router_policies::duru::{events::EventData, transport::Receiver};
use std::io::Write;
use std::os::unix::net::UnixListener;

#[test]
fn json_frames_support_fragmentation_and_reject_truncation() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("events.sock");
    let listener = UnixListener::bind(&path).unwrap();
    let mut receiver = Receiver::connect(&path).unwrap();
    let (mut producer, _) = listener.accept().unwrap();
    let frame = br#"{"sequence":1,"time":12.0,"event":"header","schema":1}"#;
    let length = (frame.len() as u32).to_be_bytes();
    producer.write_all(&length[..2]).unwrap();
    assert!(receiver.read().unwrap().is_empty());
    producer.write_all(&length[2..]).unwrap();
    producer.write_all(frame).unwrap();
    let events = receiver.read().unwrap();
    assert!(matches!(events[0].data, EventData::Header { schema: 1 }));
    producer.write_all(&[0, 0, 0, 10, b'{']).unwrap();
    drop(producer);
    assert!(receiver.read().is_err());
}

#[test]
fn valid_prefix_is_delivered_before_a_sticky_truncation_error() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("events.sock");
    let listener = UnixListener::bind(&path).unwrap();
    let mut receiver = Receiver::connect(&path).unwrap();
    let (mut producer, _) = listener.accept().unwrap();
    let frame = br#"{"sequence":1,"time":12.0,"event":"header","schema":1}"#;
    producer
        .write_all(&(frame.len() as u32).to_be_bytes())
        .unwrap();
    producer.write_all(frame).unwrap();
    producer.write_all(&[0, 0, 0, 10, b'{']).unwrap();
    drop(producer);
    assert_eq!(receiver.read().unwrap().len(), 1);
    assert!(receiver.read().is_err());
    assert!(receiver.read().is_err());
}
