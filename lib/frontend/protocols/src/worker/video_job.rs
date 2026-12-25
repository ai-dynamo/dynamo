// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A video worker's reports on an unfinished job, for a frontend that keeps video jobs.
//!
//! The frontend asks for them by putting [`VIDEO_JOB_ANNOTATION`] in the request's
//! `nvext.annotations`. A worker that supports them reports the job as annotation events of
//! that name, each with a [`VideoJobEvent`] as its comment: one when its engine accepts the
//! job, and one whenever the job's status or progress changes. The job's result stays the
//! stream's one data item, so a frontend that does not ask, or that skips annotations, folds
//! the stream as before, and a worker that does not support them ignores the request.

use serde::{Deserialize, Serialize};

/// The annotation a frontend asks a video worker for, and the event name of its reports.
pub const VIDEO_JOB_ANNOTATION: &str = "video_job";

/// A report on an unfinished video job: the comment of a [`VIDEO_JOB_ANNOTATION`] event.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
pub struct VideoJobEvent {
    /// The engine's own id for the job.
    pub id: String,

    /// `queued` or `in_progress`.
    pub status: String,

    /// Progress percentage while the job runs (0-99).
    #[serde(default)]
    pub progress: i32,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_report_round_trips_and_tolerates_missing_and_unknown_fields() {
        let event = VideoJobEvent {
            id: "0b7f".to_string(),
            status: "in_progress".to_string(),
            progress: 40,
        };
        let json = serde_json::to_string(&event).unwrap();
        assert_eq!(
            json,
            r#"{"id":"0b7f","status":"in_progress","progress":40}"#
        );
        assert_eq!(serde_json::from_str::<VideoJobEvent>(&json).unwrap(), event);

        let sparse: VideoJobEvent =
            serde_json::from_str(r#"{"id":"0b7f","status":"queued","eta_s":3}"#).unwrap();
        assert_eq!(sparse.progress, 0);
        assert_eq!(sparse.status, "queued");
    }
}
