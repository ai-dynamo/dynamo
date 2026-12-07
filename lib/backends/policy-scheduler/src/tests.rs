// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use dynamo_runtime::pipeline::{Context, RequestStream};
use std::sync::atomic::AtomicU64;
use tokio_stream::wrappers::TcpListenerStream;
use tonic::{Request, Response, Status};
use wire::{
    Prediction,
    policy_scheduler_server::{PolicyScheduler, PolicySchedulerServer},
};

struct Replica {
    name: &'static [u8],
    estimate: Arc<AtomicU64>,
}
#[tonic::async_trait]
impl PolicyScheduler for Replica {
    async fn describe(&self, _: Request<DescribeRequest>) -> Result<Response<PolicyInfo>, Status> {
        Ok(Response::new(PolicyInfo {
            model: "test".into(),
            max_batch: 2,
            metadata: Bytes::from_static(self.name),
            estimated_finish_ms: self.estimate.load(Ordering::Relaxed),
            ..Default::default()
        }))
    }
    async fn predict(&self, request: Request<Observation>) -> Result<Response<Prediction>, Status> {
        let request = request.into_inner();
        Ok(Response::new(Prediction {
            request_id: request.request_id,
            action: Bytes::from_static(self.name),
        }))
    }
}

async fn replica(name: &'static [u8], delay: u64) -> (Client, Arc<AtomicU64>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let estimate = Arc::new(AtomicU64::new(delay));
    let replica = Replica {
        name,
        estimate: estimate.clone(),
    };
    tokio::spawn(
        tonic::transport::Server::builder()
            .add_service(PolicySchedulerServer::new(replica))
            .serve_with_incoming(TcpListenerStream::new(listener)),
    );
    (
        Client::connect(format!("http://{address}")).await.unwrap(),
        estimate,
    )
}

#[tokio::test]
async fn new_sessions_follow_load_and_open_sessions_stay_on_their_replica() {
    let (a, estimate) = replica(b"a", 1).await;
    let (b, _) = replica(b"b", 20).await;
    let policy = Policy {
        clients: vec![a, b],
        closed: CancellationToken::new(),
        model: "test".into(),
        next: AtomicUsize::new(0),
    };
    let input = || {
        Context::new(RequestStream::new(Box::pin(futures::stream::iter([
            ActionFrame::binary(vec![0x80]),
        ]))))
    };
    let mut existing = policy.generate(input()).await.unwrap();
    assert_eq!(
        existing.next().await.unwrap().0.data.unwrap().data.as_ref(),
        b"a"
    );
    estimate.store(100, Ordering::Relaxed);
    let mut next = policy.generate(input()).await.unwrap();
    assert_eq!(
        next.next().await.unwrap().0.data.unwrap().data.as_ref(),
        b"b"
    );
    assert_eq!(
        existing.next().await.unwrap().0.data.unwrap().data.as_ref(),
        b"a"
    );
    policy.cleanup().await.unwrap();
    assert!(next.next().await.is_none());
    assert!(policy.generate(input()).await.is_err());
}
