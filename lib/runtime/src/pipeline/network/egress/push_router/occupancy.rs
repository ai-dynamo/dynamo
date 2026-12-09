// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{pin::Pin, sync::Arc, task::Poll};

use futures::Stream;

use crate::{
    engine::{AsyncEngineContext, AsyncEngineContextProvider, Data, ResponseStream},
    pipeline::ManyOut,
    protocols::maybe_error::MaybeError,
    routing_policy::OccupancyReservation,
};

/// Attach an [`OccupancyReservation`] to `stream` so its counter is decremented
/// on EOF, error response, or stream drop.
pub(super) fn track_occupancy_stream<U: Data + MaybeError>(
    reservation: OccupancyReservation,
    stream: ManyOut<U>,
) -> ManyOut<U> {
    let engine_ctx = stream.context();
    ResponseStream::new(
        Box::pin(OccupancyTrackedStream {
            inner: stream,
            reservation: Some(reservation),
        }),
        engine_ctx,
    )
}

struct OccupancyTrackedStream<U: Data + MaybeError> {
    inner: ManyOut<U>,
    reservation: Option<OccupancyReservation>,
}

impl<U: Data + MaybeError> OccupancyTrackedStream<U> {
    fn release(&mut self) {
        drop(self.reservation.take());
    }
}

impl<U: Data + MaybeError> Drop for OccupancyTrackedStream<U> {
    fn drop(&mut self) {
        self.release();
    }
}

impl<U: Data + MaybeError> std::fmt::Debug for OccupancyTrackedStream<U> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OccupancyTrackedStream")
            .field(
                "instance_id",
                &self
                    .reservation
                    .as_ref()
                    .map(OccupancyReservation::worker_id),
            )
            .finish()
    }
}

impl<U: Data + MaybeError> Stream for OccupancyTrackedStream<U> {
    type Item = U;

    fn poll_next(
        mut self: Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> Poll<Option<Self::Item>> {
        let poll = self.inner.as_mut().poll_next(cx);
        if matches!(&poll, Poll::Ready(None))
            || matches!(&poll, Poll::Ready(Some(item)) if item.err().is_some())
        {
            self.release();
        }
        poll
    }
}

impl<U: Data + MaybeError> AsyncEngineContextProvider for OccupancyTrackedStream<U> {
    fn context(&self) -> Arc<dyn AsyncEngineContext> {
        self.inner.context()
    }
}

impl<U: Data + MaybeError> crate::engine::AsyncEngineStream<U> for OccupancyTrackedStream<U> {}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio_stream::StreamExt;

    use crate::{
        error::{DynamoError, ErrorType},
        pipeline::{
            ResponseStream,
            context::Controller,
            network::egress::push_router::test_support::{TestResponse, TestSelector},
        },
        routing_policy::{InstanceSelector, RoutingOccupancyState},
    };

    #[test]
    fn occupancy_permit_decrements_before_stream_creation() {
        let state = Arc::new(RoutingOccupancyState::default());
        let counter = state.increment(42);
        let reservation = OccupancyReservation::from_counter(state.clone(), 42, counter);
        assert_eq!(state.load(42), 1);
        drop(reservation);
        assert_eq!(state.load(42), 0);
    }

    #[test]
    fn occupancy_tracked_stream_decrements_on_drop() {
        let state = Arc::new(RoutingOccupancyState::default());
        let counter = state.increment(7);
        let reservation = OccupancyReservation::from_counter(state.clone(), 7, counter);
        let ctx: Arc<dyn AsyncEngineContext> = Arc::new(Controller::default());
        let stream = track_occupancy_stream(
            reservation,
            ResponseStream::new(
                Box::pin(tokio_stream::iter(vec![TestResponse { error: None }])),
                ctx,
            ),
        );
        assert_eq!(state.load(7), 1);
        drop(stream);
        assert_eq!(state.load(7), 0);
    }

    #[tokio::test]
    async fn occupancy_tracked_stream_decrements_on_completion() {
        let state = Arc::new(RoutingOccupancyState::default());
        let counter = state.increment(7);
        let reservation = OccupancyReservation::from_counter(state.clone(), 7, counter);
        let ctx: Arc<dyn AsyncEngineContext> = Arc::new(Controller::default());
        let mut stream = track_occupancy_stream(
            reservation,
            ResponseStream::new(
                Box::pin(tokio_stream::iter(vec![TestResponse { error: None }])),
                ctx,
            ),
        );

        assert!(stream.next().await.unwrap().err().is_none());
        assert_eq!(state.load(7), 1);
        assert!(stream.next().await.is_none());
        assert_eq!(state.load(7), 0);
        drop(stream);
        assert_eq!(state.load(7), 0, "drop must not release twice after EOF");
    }

    #[tokio::test]
    async fn occupancy_tracked_stream_releases_before_yielding_error() {
        let state = Arc::new(RoutingOccupancyState::default());
        let counter = state.increment(7);
        let reservation = OccupancyReservation::from_counter(state.clone(), 7, counter);
        let ctx: Arc<dyn AsyncEngineContext> = Arc::new(Controller::default());
        let error = DynamoError::builder()
            .error_type(ErrorType::WorkerOverloaded)
            .message("worker queue full")
            .build();
        let mut stream = track_occupancy_stream(
            reservation,
            ResponseStream::new(
                Box::pin(tokio_stream::iter(vec![TestResponse {
                    error: Some(error),
                }])),
                ctx,
            ),
        );

        let response = stream.next().await.expect("error response");
        assert!(response.err().is_some());
        assert_eq!(
            state.load(7),
            0,
            "occupancy must be released before retry observes the error"
        );
    }

    #[test]
    fn same_id_readd_keeps_existing_permit_accounting() {
        let state = Arc::new(RoutingOccupancyState::default());
        state.retain(&[7]);
        let old_counter = state.increment(7);
        let old_reservation = OccupancyReservation::from_counter(state.clone(), 7, old_counter);

        state.retain(&[]);
        assert_eq!(state.load(7), 1);
        state.retain(&[7]);
        let new_reservation = state.reserve(7);
        assert_eq!(state.load(7), 2);

        drop(old_reservation);
        assert_eq!(
            state.load(7),
            1,
            "re-added worker must retain the still-live request"
        );
        drop(new_reservation);
        assert_eq!(state.load(7), 0);
    }

    #[test]
    fn occupancy_permits_track_inflight_counts_with_shared_tracker() {
        let state = Arc::new(RoutingOccupancyState::default());
        let mut reservations = Vec::new();
        for selected in [1, 2, 1, 2, 1] {
            reservations.push(state.reserve(selected));
        }

        let total = state.load(1) + state.load(2);
        assert_eq!(total, 5, "5 in-flight requests should be tracked");

        drop(reservations);
        let total = state.load(1) + state.load(2);
        assert_eq!(total, 0, "All guards dropped, counts should be 0");
    }

    #[tokio::test]
    async fn load_reading_selection_books_its_pick_until_the_permit_drops() {
        let state = Arc::new(RoutingOccupancyState::default());
        state.increment(1);
        state.increment(1);
        state.increment(2);

        let selector = TestSelector::new(true);
        let selection = state
            .select_and_reserve_with(&[1, 2, 3], |active_requests| {
                selector
                    .select_instance(&[1, 2, 3], active_requests, false)
                    .ok_or(())
            })
            .unwrap();
        let selected = selection.worker_id();
        assert_eq!(selected, 3);

        let reservation = selection.into_reservation();
        assert_eq!(state.load(selected), 1);
        drop(reservation);
        assert_eq!(state.load(selected), 0);
    }
}
