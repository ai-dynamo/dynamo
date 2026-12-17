# Media decoding in the frontend


This component performs media download, base64 decoding, media decoding and NIXL registration. Today, this is used in the OpenAI preprocessor, to transform multimodal inputs (image_url, video_url, audio_url) into fully decoded data (pixel values, ...) accessible to the backends via NIXL.

Media that cannot be fetched or decoded (an unreachable URL, a timeout, bad base64, an empty `data:` URL, or bytes that are not a valid image or video) is rejected with HTTP 400 and a short reason. The full cause is logged at debug level. A NIXL registration failure is a server fault and returns 500. So are local file-descriptor or memory exhaustion failures from the HTTP client, and host faults during decoding: a video decode that `dynamo-multimodal` reports as an internal error (memory, a failed read), a host without the CPU video decoder (libvpx), and failing to reserve memory for a decoded JPEG within the configured limits. A truncated or malformed video is the client's input and returns 400.

## Usage

Media decoding is enabled when registering the MDC:

Set HTTP download options:

```python
from dynamo.llm import MediaFetcher
fetcher = MediaFetcher()
fetcher.user_agent("dynamo")
fetcher.timeout_ms(15000)
fetcher.allow_direct_ip(True)
fetcher.allow_direct_port(False)
fetcher.allowed_media_domains(["google.com"])
```

Set media decoding default options and limits:

```python
from dynamo.llm import MediaDecoder
decoder = MediaDecoder()
decoder.enable_image({"limits": {"max_image_width": 4096, "max_image_height": 4096, "max_alloc": 16*1024*1024}})
decoder.enable_video({"fps": 2.0, "num_frames": 128, "limits": {"max_alloc": 1024*1024*128*3}})
```

If `enable_image` or `enable_video` are not called, requests containing the corresponding modality will be rejected.

Register the LLM as usual, adding the media configuration:

```python
register_model(
  ...,
  media_decoder=decoder,
  media_fetcher=fetcher,
)
```


## Known Limitations

> [!WARNING]
> **Incompatible with `Dockerfile.frontend`**: Frontend media decoding, including libjpeg-turbo image decoding, is not supported when using `Dockerfile.frontend`. The standalone frontend image does not include the required NIXL/UCX dependencies or `libturbojpeg` runtime library.

> [!WARNING]
> **Requires GPU node**: The frontend must run on a node with GPU access. During media processing, decoded tensors are written to GPU memory via NIXL, which requires `libcuda.so.1` to be available. Running the frontend on a CPU-only node will fail with something like: `add UCX backend to media-loader NIXL agent: No UCX plugin found`.

> [!NOTE]
> **NIXL progress thread**: `DYN_MM_NIXL_PROGRESS_DELAY_US` sets how long the progress thread of the frontend's NIXL agent sleeps between polls (default 1000 µs). `0` trades one CPU core per agent for lower read latency over TCP. See [NIXL Progress Thread](../../../../../docs/fern/pages/use-cases/image-understanding/vlm-performance-optimization/frontend-media-decoding.md#nixl-progress-thread) for the trade-off.

> [!WARNING]
> **Video decoding**: Video decoding needs to be enabled via the `dynamo-preprocessor/media-ffmpeg` rust feature. The feature keeps its name, but nothing links FFmpeg: videos are decoded by `dynamo-multimodal`'s `video_decode` with libvpx, which is loaded at run time. `libvpx.so.9` (or `.8`, `.7`) must be available on the system; without it Dynamo logs a one-time warning when a model with a video decoder is loaded, and video requests fail with HTTP 500. Decoding works on 64-bit Linux only.

> [!WARNING]
> **Supported input codecs**: The frontend decodes VP8 and VP9 video in mp4/webm/mkv, 8-bit 4:2:0, on the CPU. Other codecs, including H.264 and H.265, are intentionally **not** decodable in software and are refused with HTTP 400; send them to the backend, which decodes them in hardware. Decoding them in the frontend would require NVDEC, which is not wired up today.

## Image decoding options

### JPEG decoding
- The frontend uses libjpeg-turbo's TurboJPEG API for JPEG inputs by default. Set `DYN_MM_ENABLE_LIBJPEG=0` on the frontend process to use `image::ImageReader` instead.
- Dynamo backend runtime images include `libturbojpeg`; custom images must provide `libturbojpeg.so.0` or Dynamo logs a one-time warning and falls back to `image::ImageReader`. The standalone frontend image is excluded as described above. Non-JPEG inputs and JPEGs that TurboJPEG cannot decode also fall back to `image::ImageReader`.

### Limits (not overridable at runtime via `media_io_kwargs`)
- **limits.max_image_width** (uint32, > 0): If the image width exceeds this value, abort the decoding.
- **limits.max_image_height** (uint32, > 0): If the image height exceeds this value, abort the decoding.
- **limits.max_alloc** (uint64, > 0): Maximum allowed total allocation (RAM) of the decoder in bytes

## Video decoding options

The frontend decodes a video in place of the worker's engine. The worker must get what the engine's own video loader would have decoded, so the frontend follows that loader's rules, which it takes from `dynamo-multimodal`: which frames to keep, what the clip's frame count, rate and duration are, and what to do with a damaged file. A worker names its engine's loader in its runtime data (`frontend_video_loader`: `vllm` or `sglang`). A worker that does not name one gets vLLM's.

### Sampling for a vLLM worker

The options are the keys of vLLM's `media_io_kwargs["video"]`, read as vLLM's default video loader reads them (`VideoBackend` on OpenCV, vLLM v0.35.0):

- **num_frames** (uint64): keep at most this many frames. `32` when neither the worker nor the request sets it. `0` keeps every frame.
- **fps** (float64, > 0): keep at most this many frames per second of video.
- Both may be set. The loader keeps `min(num_frames, total frames, floor(duration * fps))` frames, at least one, spread evenly over the clip by frame index (`np.linspace(0, total - 1, n, dtype=int)`). One frame is the first frame.
- A request's options merge into the worker's as vLLM merges them: a request key replaces the worker's; a request with `num_frames` and no `fps` drops the worker's `fps`; a request with `fps` and no `num_frames` drops the worker's `num_frames`, which is then `32`.
- **max_frames** (uint64): deprecated. It is Dynamo's older name for `num_frames`; no engine loader reads a `max_frames`. It is still accepted and means the same bound. With both set, the lower one holds. The workers still register `max_frames` (from `DYN_MM_VIDEO_NUM_FRAMES`), because a frontend up to v1.8 fails a clip that has fewer frames than a worker's `num_frames`. They can register `num_frames` once those frontends are outside the N-2 window.

### Sampling for an SGLang worker

SGLang's loader keeps no frames itself: it hands the whole clip to the model's processor, which picks frames by index. So the frontend sends the whole clip unless an option bounds it, and the processor picks what it would pick in SGLang alone.

- **num_frames** / **max_frames** (uint64): send at most this many frames. The lower one holds; `0` is no bound. The SGLang worker registers `max_frames` (32 by default, `DYN_MM_VIDEO_NUM_FRAMES`).
- **fps** (float64, > 0): send at most this many frames per second of video.
- When a bound binds, the frames are spread over the clip by frame index with the arithmetic of SGLang's `sample_video_frames` (SGLang v1.0.0).
- A request's options replace the worker's. SGLang has no merge rule to follow.

> [!WARNING]
> **Clips over the bound are sampled twice for SGLang.** SGLang has no input for frames that are already sampled, so the worker presents the frames it received as a clip of its own, at the rate their spacing gives, and SGLang's processor samples again over them. For a clip with more frames than the bound, the frames the model sees are then not the frames SGLang would pick from the source clip. A clip within the bound is not affected. Raising `DYN_MM_VIDEO_NUM_FRAMES` moves the bound, at the cost of decoding and transferring more frames. The fix is in the worker or in SGLang: an input that carries pre-sampled frames with their source indices and rate, or a worker that tells the frontend the processor's own frame rule and skips the processor's sampling.

### Others
- **strict** (bool): for a vLLM worker, strict mode fails the request when a requested frame fails to decode. Without it the frontend does what vLLM's default loader does: a frame that fails to decode is left out, together with the requested frames after it up to the next key frame, where decoding goes on; and an MP4 whose media data is cut short is taken as the frames that arrived whole, when its index (`moov`) comes first. The worker is told which frames it got. No engine loader has this option: `false` is vLLM's default loader, and `true` behaves like vLLM's `torchcodec` backend, which fails. For an SGLang worker the option has no effect: SGLang's loader always fails, so the frontend always decodes strictly.

### What the worker receives

`[T, H, W, 3]` `uint8` RGB frames at the clip's own size, and the metadata of vLLM's loader under Dynamo's field names:

| Field | Meaning | vLLM's name |
| --- | --- | --- |
| `frames_indices` | The source frame of each frame sent, from 0 | `frames_indices` |
| `total_num_frames` | Frames in the clip | `total_num_frames` |
| `source_fps` | Frames per second, as the loader's library reports it (OpenCV for vLLM, torchcodec for SGLang) | `fps` |
| `source_duration` | Seconds, as that library reports it | `duration` |
| `sampled_timestamps` | Legacy: `frames_indices[i] / source_fps`. For workers that predate `frames_indices` and compute `round(timestamp * source_fps)` | none |

### Limits (not overridable at runtime via `media_io_kwargs`)
- **limits.max_alloc** (usize, > 0): If the total number of bytes in the decoded frames would exceed this value, abort the decoding.
- Fixed limits of the decoder: frames of at most 8192x8192, a WebM / Matroska file of at most 512 MiB, at most 2^23 frames, and an MP4 sample of at most 64 MiB.


## Runtime media decoding options (`media_io_kwargs`)

Parameters of the decoders, can also be set at runtime via an extension to the OpenAI chat completions API. Limits defined in the MDC such as maximum image size, maximum RAM allocation, cannot be overridden at runtime.

This can be used for example to set the video sampling strategy for a request, that differs from the default one registered in the MDC:

```bash
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": ...,
    "messages": ...,
    "media_io_kwargs": {
        "video": {
            "fps": 1.0,
            "num_frames": 16
        }
    }
  }'
```

## TODOs

### Modalities

- [x] Image decoding
- [x] Video decoding
- [ ] Audio decoding

### Performance

- [x] Image SW decoding
- [ ] Video HW decoding (NVDEC)
- [ ] JPEG HW decoding (nvJPEG)
- [x] Sparse video sampling (seek-forward)
- [ ] Memory slab pre-allocation/registration

### Memory management
- [ ] Memory spilling to lower storage tiers
- [ ] Early-free memory on client notifications

### Misc
- [ ] Observability on performance, memory usage and input distributions
- [x] Per-request decoding options
