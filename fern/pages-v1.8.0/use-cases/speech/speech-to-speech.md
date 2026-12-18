---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Speech-to-Speech
subtitle: Stream audio to a vLLM-Omni model and receive spoken responses over /v1/realtime
---

A vLLM-Omni model such as Qwen3-Omni can take spoken input and answer with
synthesized speech in one model, instead of a cascaded ASR, LLM, and TTS
pipeline. Clients stream audio over the `/v1/realtime` WebSocket with
`session.type="realtime"` and receive both the response transcript and the
response audio.

<Note>
Before you begin, set up vLLM-Omni as described in
[Voice Pipelines › Set up the backend](voice-pipelines.md#set-up-the-backend).
</Note>

## Launch

```bash
bash examples/backends/vllm/launch/agg_omni_realtime.sh
```

The launcher serves `Qwen/Qwen3-Omni-30B-A3B-Instruct` with
`python -m dynamo.vllm.omni --endpoint-types realtime --output-modalities audio`. The worker
runs each committed utterance as a vLLM-Omni duplex session, so it needs a deploy
profile with `session_mode: duplex`. For Qwen3-Omni it uses vLLM-Omni's
`qwen3_omni_duplex_mrv2.yaml`, which places the thinker on one GPU and the
talker and Code2Wav on a second GPU. To serve a different duplex-capable Omni
model, pass the launcher's `--model` option. Other models use their upstream
default profile, so no explicit path is needed when that profile is already
duplex. To use another profile, or when the model's default profile uses turn
mode, pass `--stage-configs-path` (or set `DYN_OMNI_STAGE_CONFIGS_PATH`).
vLLM-Omni validates the selected profile and stops at startup if it does not
support duplex sessions.

Set `DYN_ENDPOINT_TYPES=realtime` as an environment alternative to
`--endpoint-types realtime`. The worker rejects mixed chat and realtime
endpoints, such as `--endpoint-types chat,realtime`.

<Warning>
**Deprecated.** `--realtime` and `DYN_OMNI_REALTIME=true` remain aliases.
Use `--endpoint-types realtime` or `DYN_ENDPOINT_TYPES=realtime` for new deployments.
</Warning>

## Stream Audio

In another terminal, stream an audio file and save the spoken response:

```bash
python examples/backends/vllm/launch/realtime_audio_client.py \
  --session-type realtime \
  --url ws://localhost:8000/v1/realtime \
  --model Qwen/Qwen3-Omni-30B-A3B-Instruct \
  --input-audio question.wav \
  --output-dir dynamo-realtime
```

Omit `--input-audio` to send a short sample clip. The client sends 16 kHz PCM16
audio, prints `response.output_audio_transcript.delta` text as it arrives, and
writes each `response.output_audio.delta` chunk as a WAV file in `--output-dir`.

To receive text without spoken audio, set `modalities: ["text"]` in
`session.update`. Accepted text-only settings advertise `output_modalities: ["text"]`
on the response, and model text arrives as `response.output_text.delta`.
For audio responses, transcript text arrives as
`response.output_audio_transcript.delta`.

For another PCM16 input rate, set it in `session.update` before sending audio.
The worker passes the accepted input rate to the model for each audio chunk;
the default is 16 kHz. Send PCM16 samples at the rate your session uses.
The worker validates session settings for the served model before sending
`session.updated`. An invalid update returns an `error` and leaves the last
accepted settings in place.

## Limitations

- Each committed utterance is handled independently. This path does not keep
  multi-turn conversation history; your application must manage it.
- Utterances on one connection are answered one at a time, in commit order.
  Audio sent while a response is streaming is used for the next utterance.
- A connection takes one of the profile's session slots when it sends its
  first event, and holds the slot until it closes. The default profile has one
  slot, so it serves one connection at a time. While all slots are held, a new
  connection gets an `error` event with code `resource_exhausted` when it sends
  its first event, and is closed.
- Server VAD (`turn_detection`), `response.create`, `response.cancel`, and
  `conversation.item.*` events are ignored. Commit each utterance with
  `input_audio_buffer.commit`.
- Tool calls are not supported. A `session.update` with a nonempty `tools` list
  returns an `error`, because this path cannot accept function results.
- An idle engine session can expire before you commit its buffered audio.
  The worker returns an `error` with code `input_audio_buffer_expired` if that
  utterance has been lost. Send `input_audio_buffer.clear`, then resend the
  entire utterance before committing;
  appending only the remaining audio cannot recover it.
- On vLLM-Omni 0.34.0, committing pure silence can stall the connection
  until the engine session ends.
- Session recovery across worker failures is not provided.

## Next Steps

- [Voice Pipelines](voice-pipelines.md): build a cascaded ASR, LLM, and TTS pipeline instead.
- [Text-to-Speech](text-to-speech.md): synthesize speech from text.
