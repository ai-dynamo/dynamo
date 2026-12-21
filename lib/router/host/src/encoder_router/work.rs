// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Media accounting for one resolved encoder policy, shared by its consumers.

use std::{collections::HashMap, sync::Arc};

use anyhow::{Context, Result};
use dynamo_frontend_protocols::worker::{
    decoded_media::DecodedMediaMetadata,
    preprocessor::{MultimodalData, PreprocessedRequest},
};
use dynamo_runtime::pipeline::{OccupancyReservation, SingleIn};
use dynamo_worker_selection::{experimental::encoder_work::EncoderWork, host::encoder_work};
use parking_lot::Mutex;

use super::EncodePushRouter;
use crate::plugins::{HostedInstanceSelector, worker_device};

// Keep the unknown count separately so completing one unshaped request restores
// the known total. Widen sums so an overflow can likewise be undone on release.
#[derive(Default, Copy, Clone)]
struct Total {
    known: u128,
    unknown: usize,
}

impl Total {
    fn add(&mut self, value: Option<u64>) {
        match value {
            Some(value) => self.known += u128::from(value),
            None => self.unknown += 1,
        }
    }

    fn remove(&mut self, value: Option<u64>) {
        match value {
            Some(value) => self.known -= u128::from(value),
            None => self.unknown -= 1,
        }
    }

    fn value(&self) -> Option<u64> {
        (self.unknown == 0)
            .then(|| u64::try_from(self.known).ok())
            .flatten()
    }
}

#[derive(Default, Copy, Clone)]
struct Work {
    images: usize,
    videos: usize,
    audio: usize,
    other: usize,
    image_pixels: Total,
    video_frames: Total,
    video_pixels: Total,
}

impl Work {
    fn summary(&self) -> EncoderWork {
        encoder_work(
            self.images,
            self.videos,
            self.audio,
            self.other,
            self.image_pixels.value(),
            self.video_frames.value().zip(self.video_pixels.value()),
        )
    }

    fn incoming(request: &PreprocessedRequest) -> EncoderWork {
        let mut work = Self::default();
        for (kind, items) in request.multi_modal_data.iter().flat_map(|m| m.iter()) {
            match kind.as_str() {
                "image_url" | "image" => {
                    work.images += items.len();
                    for item in items {
                        work.image_pixels
                            .add(pixels(item, false).map(|(_, pixels)| pixels));
                    }
                }
                "video_url" | "video" => {
                    work.videos += items.len();
                    for item in items {
                        let shape = pixels(item, true);
                        work.video_frames.add(shape.map(|(frames, _)| frames));
                        work.video_pixels.add(shape.map(|(_, pixels)| pixels));
                    }
                }
                "audio_url" | "audio" | "input_audio" => work.audio += items.len(),
                _ => work.other += items.len(),
            }
        }
        work.summary()
    }

    fn add(&mut self, work: EncoderWork) {
        self.images += work.images();
        self.videos += work.videos();
        self.audio += work.audio_clips();
        self.other += work.other_items();
        self.image_pixels.add(work.image_pixels());
        self.video_frames.add(work.video_frames());
        self.video_pixels.add(work.video_pixels());
    }

    fn remove(&mut self, work: EncoderWork) {
        self.images -= work.images();
        self.videos -= work.videos();
        self.audio -= work.audio_clips();
        self.other -= work.other_items();
        self.image_pixels.remove(work.image_pixels());
        self.video_frames.remove(work.video_frames());
        self.video_pixels.remove(work.video_pixels());
    }
}

fn pixels(item: &MultimodalData, video: bool) -> Option<(u64, u64)> {
    let MultimodalData::Decoded(media) = item else {
        return None;
    };
    let info = &media.tensor_info;
    let (frames, height, width) = match (video, info.shape.as_slice(), &info.metadata) {
        (false, &[h, w, 1..=4], None | Some(DecodedMediaMetadata::Image(_))) => (1, h, w),
        (true, &[t, h, w, 3], None | Some(DecodedMediaMetadata::Video(_))) => (t, h, w),
        _ => return None,
    };
    let pixels = frames.checked_mul(height)?.checked_mul(width)?;
    (pixels > 0).then_some((frames as u64, pixels as u64))
}

type Outstanding = HashMap<u64, Work>;

pub(super) struct WorkPicker {
    selector: Arc<HostedInstanceSelector>,
    outstanding: Mutex<Outstanding>,
}

impl WorkPicker {
    pub(super) fn new(selector: Arc<HostedInstanceSelector>) -> Self {
        Self {
            selector,
            outstanding: Mutex::default(),
        }
    }

    pub(super) fn name(&self) -> &str {
        self.selector.name.as_deref().unwrap_or("encode")
    }

    pub(super) fn reserve(
        &self,
        router: &EncodePushRouter,
        request: &SingleIn<PreprocessedRequest>,
    ) -> Result<(u64, WorkReservation<'_>)> {
        let incoming = Work::incoming(request.content());
        let occupancy = router
            .routing_occupancy_state()
            .context("missing encoder occupancy")?;
        let devices = router.device_type_lookup();
        let idle = Work::default().summary();
        let mut workers = self.outstanding.lock();
        let selected = router.with_selectable_worker_ids(|ids| {
            occupancy.select_and_reserve_with(ids, |active| {
                self.selector.picker.select_encoder(
                    ids,
                    active,
                    &|id| devices(id).map(worker_device),
                    &incoming,
                    &|id| workers.get(&id).map_or(idle, Work::summary),
                )
            })
        })??;
        let worker = selected.worker_id();
        workers.entry(worker).or_default().add(incoming);
        drop(workers);
        let candidate_count = selected.candidate_count();
        let load = selected.load();
        let reservation = WorkReservation {
            outstanding: &self.outstanding,
            occupancy: Some(selected.into_reservation()),
            incoming,
        };
        tracing::info!(
            router_mode = self.name(),
            worker_id = worker,
            candidate_count,
            load,
            "Selected worker"
        );
        Ok((worker, reservation))
    }
}

// Always take the media lock before updating endpoint occupancy. A picker
// reading both inputs must not observe half of a move or a release.
pub(super) struct WorkReservation<'a> {
    outstanding: &'a Mutex<Outstanding>,
    occupancy: Option<OccupancyReservation>,
    incoming: EncoderWork,
}

impl WorkReservation<'_> {
    fn release(&self, workers: &mut Outstanding, worker: u64) {
        if let Some(work) = workers.get_mut(&worker) {
            work.remove(self.incoming);
            if work.images == 0 && work.videos == 0 && work.audio == 0 && work.other == 0 {
                workers.remove(&worker);
            }
        }
    }

    pub(super) fn retarget(&mut self, worker: u64) {
        if let Some(occupancy) = &mut self.occupancy
            && occupancy.worker_id() != worker
        {
            let mut workers = self.outstanding.lock();
            let previous = occupancy.worker_id();
            occupancy.retarget(worker);
            self.release(&mut workers, previous);
            workers.entry(worker).or_default().add(self.incoming);
        }
    }
}

impl Drop for WorkReservation<'_> {
    fn drop(&mut self) {
        if let Some(occupancy) = self.occupancy.take() {
            let mut workers = self.outstanding.lock();
            self.release(&mut workers, occupancy.worker_id());
            drop(occupancy);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encoder_router::tests::multimodal_request;

    fn decoded(shape: &[usize]) -> MultimodalData {
        MultimodalData::Decoded(
            serde_json::from_value(serde_json::json!({
                "nixl_metadata": "",
                "nixl_descriptor": {"addr": 0, "size": 0, "mem_type": "Dram", "device_id": 0},
                "shape": shape, "dtype": "UINT8"
            }))
            .unwrap(),
        )
    }

    #[test]
    fn overflowing_pixel_sum_recovers_after_release() {
        let mut total = Total::default();
        total.add(Some(u64::MAX));
        total.add(Some(1));
        assert_eq!(total.value(), None);
        total.remove(Some(1));
        assert_eq!(total.value(), Some(u64::MAX));
    }

    #[test]
    fn unknown_shapes_affect_only_their_modality_until_release() {
        let mut request = multimodal_request();
        request.multi_modal_data = Some(Arc::new(HashMap::from([
            (
                "image_url".into(),
                vec![decoded(&[12, 10, 3]), decoded(&[2, 5, 1])],
            ),
            (
                "video_url".into(),
                vec![decoded(&[4, 10, 20, 3]), decoded(&[2, 3, 4, 3])],
            ),
            (
                "audio_url".into(),
                vec![MultimodalData::RawUrl("data:audio/wav;base64,AA==".into())],
            ),
        ])));
        let known = Work::incoming(&request);
        assert_eq!(known, encoder_work(2, 2, 1, 0, Some(130), Some((6, 824))));
        let mut active = Work::default();
        active.add(known);
        let data = Arc::make_mut(request.multi_modal_data.as_mut().unwrap());
        data.get_mut("image_url")
            .unwrap()
            .push(MultimodalData::UuidOnly("id".into()));
        let partial = Work::incoming(&request);
        active.add(partial);
        assert_eq!(
            active.summary(),
            encoder_work(5, 4, 2, 0, None, Some((12, 1648)))
        );
        active.remove(partial);
        assert_eq!(active.summary(), known);

        for bad in [
            &[0, 1, 1, 3][..],
            &[usize::MAX, 2, 2, 3],
            &[2, 2, 3],
            &[4, 1, 1, 1],
        ] {
            Arc::make_mut(request.multi_modal_data.as_mut().unwrap())
                .insert("video_url".into(), vec![decoded(bad)]);
            assert_eq!(Work::incoming(&request).video_pixels(), None);
        }
    }
}
