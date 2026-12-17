# Media decoding in the frontend


This component performs media download, base64 decoding, media decoding and NIXL registration. Today, this is used in the OpenAI preprocessor, to transform multimodal inputs (image_url, video_url, audio_url) into fully decoded data (pixel values, ...) accessible to the backends via NIXL.

Media that cannot be fetched or decoded (an unreachable URL, a timeout, bad base64, an empty `data:` URL, or bytes that are not a valid image or video) is rejected with HTTP 400 and a short reason. The full cause is logged at debug level. A NIXL registration failure is a server fault and returns 500. So are local file-descriptor or memory exhaustion failures from the HTTP client, and host faults during decoding: failing to create the in-memory file the video decoder reads from, FFmpeg running out of memory or file descriptors or reporting an internal bug, and failing to reserve memory for a decoded JPEG or WebP image within the configured limits. FFmpeg's `EIO` alone does not identify a host fault because the Matroska demuxer also uses it for truncated WebM input.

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
decoder.enable_video({"fps": 2.0, "max_frames": 128, "limits": {"max_alloc": 1024*1024*128*3}})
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
> **Incompatible with `Dockerfile.frontend`**: Frontend media decoding is not supported when using `Dockerfile.frontend`. The standalone frontend image does not include the required NIXL/UCX dependencies.

> [!WARNING]
> **Requires GPU node**: The frontend must run on a node with GPU access. During media processing, decoded tensors are written to GPU memory via NIXL, which requires `libcuda.so.1` to be available. Running the frontend on a CPU-only node will fail with something like: `add UCX backend to media-loader NIXL agent: No UCX plugin found`.

> [!NOTE]
> **NIXL progress thread**: `DYN_MM_NIXL_PROGRESS_DELAY_US` sets how long the progress thread of the frontend's NIXL agent sleeps between polls (default 1000 µs). `0` trades one CPU core per agent for lower read latency over TCP. See [NIXL Progress Thread](../../../../../docs/fern/pages/use-cases/image-understanding/vlm-performance-optimization/frontend-media-decoding.md#nixl-progress-thread) for the trade-off.

> [!WARNING]
> **Video decoding**: Video decoding needs to be enabled via the `dynamo-preprocessor/media-ffmpeg` rust feature. The following ffmpeg dynamic libraries must be available on the system: `libavcodec`, `libavdevice`, `libavfilter`, `libavformat`, `libswresample`, `libswscale`. These are available in dynamo dockerfiles rendered with `enable_media_ffmpeg` set to true in `container/context.yaml`.

> [!WARNING]
> **Supported input codecs**: The in-tree ffmpeg is built with a narrow decoder allowlist (VP8/VP9 video in mp4/webm/mkv) — it carries only the media formats we build and use, not ffmpeg's full default set (see `container/templates/wheel_builder.Dockerfile`). Other codecs, including H.264 and H.265, are intentionally **not** decodable in software; decoding them would require enabling the NVDEC hardware decoders (`h264_cuvid`/`hevc_cuvid`), which is not wired up today.

## Image decoding options

### Decoders
- Images decode with `decode_channels` of the [`dynamo-multimodal`](https://github.com/ai-dynamo/frontend-crates/tree/main/multimodal) crate, to the image that Pillow's `Image.open` loads. That is where the image loader of an engine starts, so the worker applies the rest of its loader (the conversion to RGB, the paste of transparency on a background color) to the same image. Workers receive 8-bit pixels as gray, gray with alpha, RGB or RGBA, by the mode that Pillow opens the file in: a palette is RGB; a transparent color (a PNG `tRNS` chunk, the transparent index of a GIF) becomes an alpha channel; a 16-bit gray PNG with alpha is RGBA; a GIF or BMP whose palette is the gray ramp is gray.
- JPEG decodes with libjpeg-turbo and WebP with libwebp. Both are compiled into the frontend, so the host needs no `libturbojpeg` package. There is no second JPEG decoder: a JPEG that libjpeg-turbo refuses or warns about (a truncated file, for example), or one with more than 500 scans, is rejected with HTTP 400.
- GIF decodes to the first frame on the canvas that Pillow uses. PNG, BMP, TIFF, ICO, PNM and QOI decode with the `image` crate. A TIFF is turned by its Orientation tag, with or without `apply_exif_orientation`, as Pillow turns it. Every other format is rejected with HTTP 400, including DDS, Radiance HDR, OpenEXR and farbfeld.
- `DYN_MM_ENABLE_LIBJPEG` no longer selects a JPEG decoder. The frontend accepts the variable, ignores its value, and logs one warning when it is set. Remove it from the frontend's environment.

### Limits (not overridable at runtime via `media_io_kwargs`)
- **limits.max_image_width** (uint32, > 0): If the image width exceeds this value, abort the decoding.
- **limits.max_image_height** (uint32, > 0): If the image height exceeds this value, abort the decoding.
- **limits.max_alloc** (uint64, > 0): Maximum allowed total allocation (RAM) of the decoder in bytes. It bounds the decoded buffer (`width * height * channels`) and the pixel memory of the decode. An animated WebP counts three RGBA canvases (`width * height * 12`), and a CMYK JPEG counts four bytes per pixel.

When the model card sets `apply_exif_orientation`, the width and height limits apply to the image after the turn.

## Video decoding options
### Sampling
There are two ways to configure video sampling: either with a fixed number of frames, or with FPS-based sampling. Sampled frames are distributed uniformly in both cases.

- **num_frames** (uint32, > 0): Attempt to decode exactly this number of frames from the input video.
- **fps** (float32, > 0) and optionally **max_frames** (uint32, > 0): Attempt to decode at a given framerate, with a potential cap on the number of decoded frames.

### Others
- **strict** (bool): if strict mode is enabled, any failure to decode a requested frame will abort the whole video decoding and error out. When strict mode is disabled, it is possible that the decoding of some requested frame fails, and the resulting set of decoded frames might container fewer frames than expected.

### Limits (not overridable at runtime via `media_io_kwargs`)
- **limits.max_alloc** (usize, > 0): If the total number of bytes in the decoded frames would exceed this value, abort the decoding.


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
            "max_frames": 16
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
