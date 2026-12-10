// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use dynamo_error::annotated::AnnotationsProvider;
use serde::{Deserialize, Serialize};
use utoipa::ToSchema;
use validator::Validate;

use super::MediaDelivery;
use crate::ValidateRequest;

mod aggregator;
mod nvext;

pub use nvext::NvExt;

/// Request for audio speech generation (/v1/audio/speech endpoint).
///
/// Follows vLLM-Omni's OpenAICreateSpeechRequest format with TTS-specific
/// parameters as top-level fields.
#[derive(ToSchema, Serialize, Deserialize, Validate, Debug, Clone)]
pub struct NvCreateAudioSpeechRequest {
    /// The text to synthesize into speech (required)
    pub input: String,

    /// The TTS model to use
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,

    /// Voice/speaker name (e.g., "vivian", "ryan", "aiden")
    #[serde(skip_serializing_if = "Option::is_none")]
    pub voice: Option<String>,

    /// Delivery mode of the generated audio. Absent means [`MediaDelivery::B64Json`].
    /// Image and video generation use `response_format` for this choice. The
    /// OpenAI audio API uses `response_format` for the codec. Audio uses a
    /// separate field for the delivery mode.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data_source: Option<MediaDelivery>,

    /// Output codec: "wav", "mp3", "pcm", "flac", "aac", "opus" (default: "wav")
    #[serde(skip_serializing_if = "Option::is_none")]
    pub response_format: Option<String>,

    /// Speed factor, 0.25 to 4.0. An omitted `speed` and an explicit `null`
    /// both mean 1.0, as they did when this field was an `Option`. The
    /// frontend rejects a value outside the range and always forwards a
    /// number, so the worker-side contract is a non-null `speed`.
    #[serde(default = "default_speed", deserialize_with = "speed_or_default")]
    #[schema(default = default_speed, minimum = 0.25, maximum = 4.0)]
    #[validate(range(min = 0.25, max = 4.0, message = "speed must be between 0.25 and 4.0"))]
    pub speed: f64,

    // Qwen3-TTS specific parameters (top-level, matching vLLM-Omni)
    /// TTS task type: "CustomVoice", "VoiceDesign", or "Base"
    #[serde(skip_serializing_if = "Option::is_none")]
    pub task_type: Option<String>,

    /// Language: "Auto", "Chinese", "English", "Japanese", etc.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,

    /// Voice style/emotion instructions (for VoiceDesign)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub instructions: Option<String>,

    /// Reference audio URL or base64 (for voice cloning with Base task)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ref_audio: Option<String>,

    /// Reference transcript (for voice cloning with Base task)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ref_text: Option<String>,

    /// Maximum tokens to generate (default: 2048)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_new_tokens: Option<i32>,

    /// Optional user identifier
    #[serde(skip_serializing_if = "Option::is_none")]
    pub user: Option<String>,

    /// NVIDIA extensions (reserved for future use)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub nvext: Option<NvExt>,

    /// Worker-boundary contract, not a public field: the frontend moves
    /// `passthrough` under `extra_args["media_passthrough"]` before
    /// dispatch (see [`Self::nest_passthrough`]) so workers read one
    /// explicit nested entry. A client-sent `extra_args` lands in
    /// `passthrough` like any other unknown field.
    #[serde(default, skip_deserializing, skip_serializing_if = "Option::is_none")]
    pub extra_args: Option<serde_json::Map<String, serde_json::Value>>,

    /// Unknown top-level fields are retained here and forwarded to the
    /// backend without strict validation. This matches the OpenAI client's
    /// extra_body option, which merges into the top level of the body.
    /// Stable knobs can be promoted to typed fields over time.
    #[serde(default, flatten)]
    #[schema(ignore)]
    pub passthrough: serde_json::Map<String, serde_json::Value>,
}

impl NvCreateAudioSpeechRequest {
    /// Nest captured top-level unknowns under `extra_args["media_passthrough"]`
    /// for dispatch to a worker.
    pub fn nest_passthrough(&mut self) {
        super::nest_media_passthrough(&mut self.passthrough, &mut self.extra_args);
    }
}

/// Audio data in response
#[derive(ToSchema, Serialize, Deserialize, Debug, Clone)]
pub struct AudioData {
    /// Actual codec used for this audio: "wav", "mp3", "pcm", "flac", "aac", "opus"
    pub output_format: String,

    /// URL of the generated audio (if data_source is "url")
    #[serde(skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,

    /// Base64-encoded audio data (if data_source is "b64_json")
    #[serde(skip_serializing_if = "Option::is_none")]
    pub b64_json: Option<String>,
}

/// Response structure for audio speech generation
#[derive(ToSchema, Serialize, Deserialize, Debug, Clone)]
pub struct NvAudioSpeechResponse {
    /// Unique identifier for the response
    pub id: String,

    /// Object type (always "audio.speech")
    #[serde(default = "default_object_type")]
    #[schema(default = default_object_type)]
    pub object: String,

    /// Model used for generation
    pub model: String,

    /// Status of the generation ("completed", "failed", etc.)
    #[serde(default = "default_status")]
    #[schema(default = default_status)]
    pub status: String,

    /// Progress percentage (0-100)
    #[serde(default = "default_progress")]
    #[schema(default = default_progress)]
    pub progress: i32,

    /// Unix timestamp of creation
    pub created: i64,

    /// Generated audio data
    #[serde(default)]
    #[schema(default = json!([]))]
    pub data: Vec<AudioData>,

    /// Error message if generation failed
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,

    /// Inference time in seconds
    #[serde(skip_serializing_if = "Option::is_none")]
    pub inference_time_s: Option<f64>,
}

fn default_speed() -> f64 {
    1.0
}

/// `null` reads as the default speed. Serde's `default` covers only an
/// absent key; this covers a present key with a `null` value.
fn speed_or_default<'de, D>(deserializer: D) -> Result<f64, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Ok(Option::<f64>::deserialize(deserializer)?.unwrap_or_else(default_speed))
}

fn default_object_type() -> String {
    "audio.speech".to_string()
}

fn default_status() -> String {
    "completed".to_string()
}

fn default_progress() -> i32 {
    100
}

impl NvAudioSpeechResponse {
    pub fn empty() -> Self {
        Self {
            id: String::new(),
            object: "audio.speech".to_string(),
            model: String::new(),
            status: "completed".to_string(),
            progress: 100,
            created: 0,
            data: vec![],
            error: None,
            inference_time_s: None,
        }
    }
}

impl ValidateRequest for NvCreateAudioSpeechRequest {
    fn validate(&self) -> Result<(), anyhow::Error> {
        // `Validate` and `ValidateRequest` share the method name, so the
        // call names the trait.
        Validate::validate(self).map_err(anyhow::Error::from)
    }
}

/// Implements `AnnotationsProvider` for `NvCreateAudioSpeechRequest`.
impl AnnotationsProvider for NvCreateAudioSpeechRequest {
    fn annotations(&self) -> Option<Vec<String>> {
        self.nvext
            .as_ref()
            .and_then(|nvext| nvext.annotations.clone())
    }

    fn has_annotation(&self, annotation: &str) -> bool {
        self.nvext
            .as_ref()
            .and_then(|nvext| nvext.annotations.as_ref())
            .map(|annotations| annotations.contains(&annotation.to_string()))
            .unwrap_or(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn audio_request_data_source_and_response_format_cases() {
        for (json, expected_source, expected_format) in [
            (
                r#"{"input":"hello","data_source":"url"}"#,
                Some(MediaDelivery::Url),
                None,
            ),
            (
                r#"{"input":"hi","data_source":"b64_json"}"#,
                Some(MediaDelivery::B64Json),
                None,
            ),
            (
                r#"{"input":"hi","data_source":"url","response_format":"mp3"}"#,
                Some(MediaDelivery::Url),
                Some("mp3"),
            ),
        ] {
            let req: NvCreateAudioSpeechRequest = serde_json::from_str(json).unwrap();
            assert_eq!(req.data_source, expected_source);
            assert_eq!(req.response_format.as_deref(), expected_format);
            let out = serde_json::to_value(&req).unwrap();
            if expected_source == Some(MediaDelivery::Url) {
                assert_eq!(out["data_source"], "url");
            }
        }

        let err = serde_json::from_str::<NvCreateAudioSpeechRequest>(
            r#"{"input":"hi","data_source":"ftp"}"#,
        )
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("url") && err.contains("b64_json"),
            "expected the parse error to list the valid values; got: {err}"
        );
    }

    #[test]
    fn audio_request_speed_serde_and_validation() {
        // Both spellings of "no speed" mean 1.0, and explicit speed is kept.
        for (json, expected_speed) in [
            (r#"{"input":"hi"}"#, 1.0),
            (r#"{"input":"hi","speed":null}"#, 1.0),
            (r#"{"input":"hi","speed":2.5}"#, 2.5),
        ] {
            let req: NvCreateAudioSpeechRequest = serde_json::from_str(json).unwrap();
            assert_eq!(req.speed, expected_speed, "for {json}");
            let out: serde_json::Value = serde_json::to_value(&req).unwrap();
            assert_eq!(
                out["speed"],
                serde_json::json!(expected_speed),
                "for {json}"
            );
        }

        // `null` is the one non-number `speed` accepts.
        for json in [
            r#"{"input":"hi","speed":"1.0"}"#,
            r#"{"input":"hi","speed":true}"#,
        ] {
            let err = serde_json::from_str::<NvCreateAudioSpeechRequest>(json).unwrap_err();
            assert!(
                err.to_string().contains("expected f64"),
                "for {json}: {err}"
            );
        }

        // The bounds [0.25, 4.0] are inclusive.
        for (json, should_pass) in [
            (r#"{"input":"hi"}"#, true),
            (r#"{"input":"hi","speed":0.25}"#, true),
            (r#"{"input":"hi","speed":1.0}"#, true),
            (r#"{"input":"hi","speed":4.0}"#, true),
            (r#"{"input":"hi","speed":0.1}"#, false),
            (r#"{"input":"hi","speed":5.0}"#, false),
        ] {
            let req: NvCreateAudioSpeechRequest = serde_json::from_str(json).unwrap();
            if should_pass {
                assert!(ValidateRequest::validate(&req).is_ok(), "for {json}");
            } else {
                let message = ValidateRequest::validate(&req).unwrap_err().to_string();
                assert!(message.contains("speed"), "for {json}: {message}");
            }
        }
    }

    #[test]
    fn audio_request_chunking_capability_round_trips() {
        let json = r#"{"input":"hi","nvext":{"frontend_accepts_audio_chunks":true}}"#;
        let req: NvCreateAudioSpeechRequest = serde_json::from_str(json).unwrap();
        assert_eq!(
            req.nvext
                .and_then(|nvext| nvext.frontend_accepts_audio_chunks),
            Some(true)
        );
    }

    #[test]
    fn audio_request_cfg_scale_nvext_and_top_level_handling() {
        // Unknown nvext keys are dropped silently, so `cfg_scale` under `nvext` must survive.
        let with_cfg: NvCreateAudioSpeechRequest =
            serde_json::from_str(r#"{"input":"hi","nvext":{"cfg_scale":1.5}}"#).unwrap();
        assert_eq!(with_cfg.nvext.as_ref().and_then(|n| n.cfg_scale), Some(1.5));
        assert!(
            serde_json::to_string(&with_cfg)
                .unwrap()
                .contains("\"cfg_scale\":1.5")
        );

        let without_cfg: NvCreateAudioSpeechRequest =
            serde_json::from_str(r#"{"input":"hi","nvext":{}}"#).unwrap();
        assert_eq!(without_cfg.nvext.as_ref().and_then(|n| n.cfg_scale), None);
        assert!(
            !serde_json::to_string(&without_cfg)
                .unwrap()
                .contains("cfg_scale")
        );

        // Top-level cfg_scale lands in passthrough rather than typed nvext.
        let top_level: NvCreateAudioSpeechRequest =
            serde_json::from_str(r#"{"input":"hi","cfg_scale":1.5}"#).unwrap();
        assert!(top_level.nvext.is_none());
        assert_eq!(top_level.passthrough["cfg_scale"], serde_json::json!(1.5));
    }

    #[test]
    fn audio_request_passthrough_capture_and_worker_nesting() {
        let empty: NvCreateAudioSpeechRequest =
            serde_json::from_str(r#"{"input":"hello"}"#).unwrap();
        assert!(empty.passthrough.is_empty());
        assert_eq!(
            serde_json::to_value(&empty).unwrap(),
            serde_json::json!({"input":"hello","speed":1.0})
        );

        let mut req: NvCreateAudioSpeechRequest =
            serde_json::from_str(r#"{"input":"hello","emotion":"calm","pitch":1.2}"#).unwrap();
        assert_eq!(req.passthrough["emotion"], serde_json::json!("calm"));
        assert_eq!(req.passthrough["pitch"], serde_json::json!(1.2));
        assert!(!req.passthrough.contains_key("input"));

        let out = serde_json::to_string(&req).unwrap();
        let back: NvCreateAudioSpeechRequest = serde_json::from_str(&out).unwrap();
        assert_eq!(back.passthrough, req.passthrough);

        req.nest_passthrough();
        assert!(req.passthrough.is_empty());
        let nested = serde_json::to_value(&req).unwrap();
        assert_eq!(
            nested["extra_args"]["media_passthrough"]["emotion"],
            serde_json::json!("calm")
        );
        assert!(nested.get("emotion").is_none());
    }

    #[test]
    fn audio_data_serde_cases() {
        assert!(serde_json::from_str::<AudioData>(r#"{"b64_json":"abc=="}"#).is_err());

        let from_b64: AudioData =
            serde_json::from_str(r#"{"output_format":"mp3","b64_json":"abc=="}"#).unwrap();
        assert_eq!(from_b64.output_format, "mp3");
        assert_eq!(from_b64.b64_json.as_deref(), Some("abc=="));

        let b64_only = AudioData {
            output_format: "wav".into(),
            url: None,
            b64_json: Some("xyz==".into()),
        };
        let b64_json = serde_json::to_string(&b64_only).unwrap();
        assert!(!b64_json.contains("\"url\""));
        assert!(b64_json.contains("b64_json"));

        let url_only = AudioData {
            output_format: "opus".into(),
            url: Some("http://x/a.ogg".into()),
            b64_json: None,
        };
        let round_trip: AudioData =
            serde_json::from_str(&serde_json::to_string(&url_only).unwrap()).unwrap();
        assert_eq!(round_trip.output_format, "opus");
        assert_eq!(round_trip.url.as_deref(), Some("http://x/a.ogg"));
        assert!(round_trip.b64_json.is_none());
    }
}
