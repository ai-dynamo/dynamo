// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use async_trait::async_trait;
use tokio::sync::Semaphore;
use tokio::task::JoinError;

use super::{AffinityBinding, AffinityError, AffinityKey, AffinityStore, Expected, WriteOutcome};

/// Runs each call to a remote store as a task of its own, so a request that
/// stops waiting at its affinity deadline does not cancel the call.
///
/// The deadline is a cap on routing latency, and a call that needs a new
/// connection (a DNS lookup, a TCP connect, a TLS handshake) can take longer
/// than the whole budget. Cancelled at the deadline, the call drops the
/// connection it was opening, so after a store restart or a network
/// interruption every call starts cold again, and the selector's breaker never
/// sees a success. Run to completion instead, the call leaves an open
/// connection in the client's pool for the next request. The backend's own
/// timeout, not the request's deadline, bounds how long it runs.
///
/// At most `max_detached` calls run detached at once. Beyond that a call runs
/// in the caller's task as it would without this wrapper, so a slow store
/// cannot accumulate unbounded background work.
///
/// A write that finishes after its request stopped waiting still applies:
/// that is within the store contract, under which an error or a timeout never
/// proves a write did not commit.
pub struct DetachedAffinityStore {
    inner: Arc<dyn AffinityStore>,
    permits: Arc<Semaphore>,
}

impl DetachedAffinityStore {
    pub fn new(inner: Arc<dyn AffinityStore>, max_detached: usize) -> Result<Self, AffinityError> {
        if max_detached == 0 {
            return Err(AffinityError::Configuration(
                "the number of detached affinity store calls must be positive".into(),
            ));
        }
        Ok(Self {
            inner,
            permits: Arc::new(Semaphore::new(max_detached)),
        })
    }
}

/// A detached call's result, with a task that panicked or was aborted
/// reported as a backend failure.
fn joined<T>(result: Result<Result<T, AffinityError>, JoinError>) -> Result<T, AffinityError> {
    result.unwrap_or_else(|error| {
        Err(AffinityError::Backend(format!(
            "affinity store call failed: {error}"
        )))
    })
}

#[async_trait]
impl AffinityStore for DetachedAffinityStore {
    async fn read(&self, key: &AffinityKey) -> Result<Option<AffinityBinding>, AffinityError> {
        let Ok(permit) = self.permits.clone().try_acquire_owned() else {
            return self.inner.read(key).await;
        };
        let inner = self.inner.clone();
        let key = key.clone();
        joined(
            tokio::spawn(async move {
                let _permit = permit;
                inner.read(&key).await
            })
            .await,
        )
    }

    async fn compare_exchange(
        &self,
        key: &AffinityKey,
        expected: &Expected,
        binding: &AffinityBinding,
    ) -> Result<WriteOutcome, AffinityError> {
        let Ok(permit) = self.permits.clone().try_acquire_owned() else {
            return self.inner.compare_exchange(key, expected, binding).await;
        };
        let inner = self.inner.clone();
        let (key, expected, binding) = (key.clone(), expected.clone(), binding.clone());
        joined(
            tokio::spawn(async move {
                let _permit = permit;
                inner.compare_exchange(&key, &expected, &binding).await
            })
            .await,
        )
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
    use std::time::Duration;

    use dynamo_global_common::{PoolIdDeriver, PoolKey, V1PoolIdDeriver};

    use super::*;
    use crate::affinity::InMemoryAffinityStore;

    /// A remote store reached over one pooled connection. While it has none,
    /// a call first spends `connect` opening one; a call cancelled before
    /// then leaves it unopened, as a dropped connect future does.
    pub(crate) struct ColdStore {
        inner: InMemoryAffinityStore,
        connect: Duration,
        connected: AtomicBool,
        pub(crate) connects: AtomicU32,
    }

    impl ColdStore {
        pub(crate) fn new(connect: Duration) -> Self {
            Self {
                inner: InMemoryAffinityStore::default(),
                connect,
                connected: AtomicBool::new(false),
                connects: AtomicU32::new(0),
            }
        }

        pub(crate) fn connected(&self) -> bool {
            self.connected.load(Ordering::Relaxed)
        }

        async fn connection(&self) {
            if !self.connected() {
                tokio::time::sleep(self.connect).await;
                self.connected.store(true, Ordering::Relaxed);
                self.connects.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    #[async_trait]
    impl AffinityStore for ColdStore {
        async fn read(&self, key: &AffinityKey) -> Result<Option<AffinityBinding>, AffinityError> {
            self.connection().await;
            self.inner.read(key).await
        }

        async fn compare_exchange(
            &self,
            key: &AffinityKey,
            expected: &Expected,
            binding: &AffinityBinding,
        ) -> Result<WriteOutcome, AffinityError> {
            self.connection().await;
            self.inner.compare_exchange(key, expected, binding).await
        }
    }

    fn key() -> AffinityKey {
        AffinityKey {
            scope: "scope".into(),
            tenant: "tenant".into(),
            policy: "policy".into(),
            model: "model".into(),
            session: "session".into(),
        }
    }

    const DEADLINE: Duration = Duration::from_millis(20);
    const CONNECT: Duration = Duration::from_millis(50);

    #[tokio::test(start_paused = true)]
    async fn a_call_cancelled_at_the_deadline_never_opens_a_connection() {
        let store = ColdStore::new(CONNECT);
        for _ in 0..3 {
            assert!(
                tokio::time::timeout(DEADLINE, store.read(&key()))
                    .await
                    .is_err()
            );
            tokio::time::sleep(CONNECT * 2).await;
        }
        assert!(!store.connected());
    }

    #[tokio::test(start_paused = true)]
    async fn a_detached_call_opens_the_connection_after_its_caller_gives_up() {
        let cold = Arc::new(ColdStore::new(CONNECT));
        let store = DetachedAffinityStore::new(cold.clone(), 4).unwrap();
        assert!(
            tokio::time::timeout(DEADLINE, store.read(&key()))
                .await
                .is_err()
        );
        tokio::time::sleep(CONNECT).await;
        assert!(cold.connected());
        // The next call finds the connection open and fits the deadline.
        let read = tokio::time::timeout(DEADLINE, store.read(&key())).await;
        assert!(matches!(read, Ok(Ok(None))));
        assert_eq!(cold.connects.load(Ordering::Relaxed), 1);
    }

    #[tokio::test(start_paused = true)]
    async fn a_write_its_caller_gave_up_on_still_applies() {
        let cold = Arc::new(ColdStore::new(CONNECT));
        let store = DetachedAffinityStore::new(cold.clone(), 4).unwrap();
        let binding = AffinityBinding {
            pool: V1PoolIdDeriver.derive(&PoolKey::new("ohio", "dynamo", "blue").unwrap()),
            revision: "r1".into(),
            updated_at: 1,
            expires_at: 2,
        };
        let key = key();
        let write = store.compare_exchange(&key, &Expected::Absent, &binding);
        assert!(tokio::time::timeout(DEADLINE, write).await.is_err());
        tokio::time::sleep(CONNECT).await;
        assert_eq!(store.read(&key).await.unwrap(), Some(binding));
    }

    #[tokio::test(start_paused = true)]
    async fn past_the_limit_a_call_runs_in_its_caller() {
        let cold = Arc::new(ColdStore::new(CONNECT));
        let store = Arc::new(DetachedAffinityStore::new(cold.clone(), 1).unwrap());
        // The one permit is held by a call still opening the connection.
        let first = tokio::spawn({
            let store = store.clone();
            async move { store.read(&key()).await }
        });
        tokio::task::yield_now().await;
        assert_eq!(store.permits.available_permits(), 0);
        // A second call is not detached, so it still answers.
        assert!(matches!(store.read(&key()).await, Ok(None)));
        assert!(matches!(first.await.unwrap(), Ok(None)));
        assert_eq!(store.permits.available_permits(), 1);
    }

    #[test]
    fn needs_at_least_one_detached_call() {
        let store = Arc::new(InMemoryAffinityStore::default());
        assert!(matches!(
            DetachedAffinityStore::new(store, 0),
            Err(AffinityError::Configuration(_))
        ));
    }
}
