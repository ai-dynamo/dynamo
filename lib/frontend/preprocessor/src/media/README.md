# Media decoding in the frontend


This component performs media download, base64 decoding, media decoding and NIXL registration. Today, this is used in the OpenAI preprocessor, to transform multimodal inputs (image_url, video_url, audio_url) into fully decoded data (pixel values, ...) accessible to the backends via NIXL.

Media that cannot be fetched or decoded (an unreachable URL, a timeout, bad base64, an empty `data:` URL, or bytes that are not a valid image or video) is rejected with HTTP 400 and a short reason. The full cause is logged at debug level. A NIXL registration failure is a server fault and returns 500. So are local file-descriptor or memory exhaustion failures from the HTTP client, and host faults during decoding: a video decode that `dynamo-multimodal` reports as an internal error (memory, a failed read), a host without the CPU video decoder (libvpx), and failing to reserve memory for a decoded JPEG or WebP image within the configured limits. A truncated or malformed video is the client's input and returns 400.

## URL policy

Media is fetched by `dynamo_multimodal::fetch::MediaFetcher`, from the `fetch` feature of the [`dynamo-multimodal`](https://github.com/ai-dynamo/frontend-crates/tree/main/multimodal) crate. The crate owns the URL policy, the blocked names and address ranges, the DNS filter and the HTTP client. `MediaFetchClient` in `loader.rs` builds that fetcher from the `MediaFetcher` settings and adds Dynamo's own rules. `check_media_url` checks a URL against the same policy without a fetcher, for a caller that hands the URL to another process. A URL that the policy refuses fails the request with HTTP 400.

- Only `http`, `https` and `data:` URLs are fetched. A `data:` URL must be base64 (`data:image/png;base64,...`).
- A host given as an IP address and an explicit port are refused unless `allow_direct_ip` and `allow_direct_port` are set.
- A URL with embedded credentials (`https://user:password@host/`) and an `http(s)` URL longer than 16 KiB are refused.
- Internal destinations are refused unless `allow_private_ips` is set: a blocked name (`localhost`, `metadata.google.internal`, a name that ends in `.local`, `.internal`, `.localhost` or `.localdomain`, and others), an address in a private, loopback, link-local or other reserved range, and a hostname that resolves to such an address. The lists are in the crate.
- `allowed_media_domains`, when set, names the only hosts that may be fetched. The match ignores letter case and a trailing dot.
- At most three redirects are followed. Each target is checked against the policy again, and gets no `Referer` header.
- The timeout covers the whole fetch, the DNS lookup included.
- `DYN_MM_ALLOW_INTERNAL=1` sets `allow_direct_ip`, `allow_direct_port` and `allow_private_ips`. `DYN_MM_ALLOW_REMOTE_URLS=0` refuses every `http(s)` URL.
- `HTTP_PROXY`, `HTTPS_PROXY`, `ALL_PROXY` and `NO_PROXY` are honored. A proxy resolves the destination of the requests it carries, so it must enforce its own destination policy. Unless `allow_private_ips` is set, the frontend still resolves the destination itself first, so a name that only the proxy can resolve fails.
- A download has no size limit. `DYN_MM_MAX_DATA_URL_MB` limits a `data:` URL.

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
> **Incompatible with `Dockerfile.frontend`**: Frontend media decoding is not supported when using `Dockerfile.frontend`. The standalone frontend image does not include the required NIXL/UCX dependencies.

> [!WARNING]
> **Requires GPU node**: The frontend must run on a node with GPU access. During media processing, decoded tensors are written to GPU memory via NIXL, which requires `libcuda.so.1` to be available. Running the frontend on a CPU-only node will fail with something like: `add UCX backend to media-loader NIXL agent: No UCX plugin found`.

> [!NOTE]
> **NIXL progress thread**: `DYN_MM_NIXL_PROGRESS_DELAY_US` sets how long the progress thread of the frontend's NIXL agent sleeps between polls (default 1000 µs). `0` trades one CPU core per agent for lower read latency over TCP. See [NIXL Progress Thread](../../../../../docs/fern/pages/use-cases/image-understanding/vlm-performance-optimization/frontend-media-decoding.md#nixl-progress-thread) for the trade-off.

> [!WARNING]
> **Video decoding**: Video decoding needs to be enabled via the `dynamo-preprocessor/media-video` rust feature (`media-ffmpeg` is its deprecated name and turns on the same code). Nothing links FFmpeg: videos are decoded by `dynamo-multimodal`'s `video_decode` with libvpx, which is loaded at run time. `libvpx.so.9` (or `.8`, `.7`) must be available on the system; without it Dynamo logs a one-time warning when a model with a video decoder is loaded, and video requests fail with HTTP 500. Decoding works on 64-bit Linux only.

> [!WARNING]
> **Supported input codecs**: The frontend decodes VP8 and VP9 video in mp4/webm/mkv, 8-bit 4:2:0, on the CPU. Other codecs, including H.264 and H.265, are intentionally **not** decodable in software and are refused with HTTP 400; send them to the backend, which decodes them in hardware. Decoding them in the frontend would require NVDEC, which is not wired up today.

> [!NOTE]
> **Color conversion depends on the height of the video**: For a video of even height, of any width, the frames the frontend sends are the bytes that the engine's own loader libraries (OpenCV for vLLM, torchcodec for SGLang) return. For a video whose height is an odd number of pixels they are not. Those libraries convert such frames with FFmpeg's scaler and return pixels that differ from each other, and the frontend reproduces neither. It does not refuse the video, because the worker's own loader accepts it: a request that succeeds without frontend decoding must not fail with it. It converts the video with its own color equations instead. The frames show the same picture with small differences in pixel values: on test clips about 1 level of 255 on average, which is also how far the two libraries are from each other, and more where the color changes sharply. A model's reading of the content is expected to be resilient to that, but its output is not guaranteed to equal the output without frontend decoding. For the exact pixels of the engine's loader, re-encode the video to an even height or send it to a worker that does not use frontend decoding.

## Image decoding options

### Decoders
- Images decode with `decode_channels` of the [`dynamo-multimodal`](https://github.com/ai-dynamo/frontend-crates/tree/main/multimodal) crate, to the image that Pillow's `Image.open` loads. That is where the image loader of an engine starts, so the worker applies the rest of its loader (the conversion to RGB, the paste of transparency on a background color) to the same image. Workers receive 8-bit pixels as gray, gray with alpha, RGB or RGBA, by the mode that Pillow opens the file in: a palette is RGB; a transparent color (a PNG `tRNS` chunk, the transparent index of a GIF) becomes an alpha channel; a 16-bit gray PNG with alpha is RGBA; a GIF or an 8-bit BMP whose palette is the gray ramp is gray. Where Pillow reads a file otherwise than the file is written, the worker gets Pillow's reading: the last `tRNS` chunk of a palette PNG gives its alpha, before or after the pixel data, and a GIF frame whose own color table is the gray ramp takes the colors of the file's global color table.
- JPEG decodes with libjpeg-turbo and WebP with libwebp. Both are compiled into the frontend, so the host needs no `libturbojpeg` package. There is no second JPEG decoder: a JPEG that libjpeg-turbo refuses or warns about (a truncated file, for example), or one with more than 500 scans, is rejected with HTTP 400.
- GIF decodes to the first frame on the canvas that Pillow uses. PNG, BMP, TIFF, ICO, PNM and QOI decode with the `image` crate. A TIFF is turned by its Orientation tag, with or without `apply_exif_orientation`, as Pillow turns it. Every other format is rejected with HTTP 400, including DDS, Radiance HDR, OpenEXR and farbfeld.
- Three forms that Pillow reads otherwise than they are written, in a way that the crate does not follow, are rejected with HTTP 400, because a worker that loads such a file itself gets an error or other pixels than the file holds: a PNG with a text chunk named `interlace` before its pixel data; a BMP with four bits per pixel whose palette is the gray ramp; and a palette PNG whose last `tRNS` chunk has more entries than the palette and follows the pixel data or another `tRNS` chunk.
- `DYN_MM_ENABLE_LIBJPEG` no longer selects a JPEG decoder. The frontend accepts the variable, ignores its value, and logs one warning when it is set. Remove it from the frontend's environment.

### Limits (not overridable at runtime via `media_io_kwargs`)
- **limits.max_image_width** (uint32, > 0): If the image width exceeds this value, abort the decoding.
- **limits.max_image_height** (uint32, > 0): If the image height exceeds this value, abort the decoding.
- **limits.max_alloc** (uint64, > 0): Maximum allowed total allocation (RAM) of the decoder in bytes. It bounds the decoded buffer (`width * height * channels`) and the pixel memory of the decode. An animated WebP counts three RGBA canvases (`width * height * 12`), and a CMYK JPEG counts four bytes per pixel.

When the model card sets `apply_exif_orientation`, the width and height limits apply to the image after the turn.

### EXIF orientation (set by the worker, not overridable at runtime via `media_io_kwargs`)

The worker receives pixels and no metadata, so the frontend turns an image by its EXIF orientation when the image loader of the worker's engine would. Two fields of the model card's media decoder (`MediaDecoder` in the Python bindings) say so:

- **apply_exif_orientation** (bool, default `false`): turn the image by its EXIF orientation.
- **exif_sources** (`"vllm_rs"` or `"pillow"`, default `"vllm_rs"`): the EXIF data that the orientation is read from, as `ExifSources` of `dynamo-multimodal` defines the two sets. `"vllm_rs"` is what the Rust frontend that vLLM ships reads. `"pillow"` is what Pillow's `ImageOps.exif_transpose` reads: it also reads a PNG `eXIf` chunk after the pixel data (the last `eXIf` chunk of the file decides), the legacy PNG `Raw profile type exif` text chunk, and a PNG or WebP EXIF block that starts with the `Exif\0\0` of a JPEG segment; of several JPEG EXIF segments, the first with a TIFF block decides (`"vllm_rs"`: the last); and when the EXIF data holds no orientation, it reads `tiff:Orientation` of an XMP packet (a JPEG APP1 segment, a PNG text chunk `XML:com.adobe.xmp`, a WebP `XMP ` chunk that the `VP8X` chunk flags).

With `"pillow"`, a PNG whose XMP packet is compressed (`zTXt`, or `iTXt` with its compression flag) and whose EXIF data holds no orientation is rejected with HTTP 400: Pillow reads the packet and `dynamo-multimodal` does not, so the frontend cannot tell how the worker's loader would turn the image. `"vllm_rs"` reads no XMP.

A card without `exif_sources` means `"vllm_rs"`, and a worker that leaves the default does not write the field. A frontend that predates the field ignores it and reads `"vllm_rs"`.

## Video decoding options

The frontend decodes a video in place of the worker's engine. The worker must get what the engine's own video loader would have decoded, so the frontend follows that loader's rules, which it takes from `dynamo-multimodal`: which frames to keep, what the clip's frame count, rate and duration are, and what to do with a damaged file. A worker names its engine's loader in its runtime data (`frontend_video_loader`: `vllm` or `sglang`). A worker that does not name one gets vLLM's.

### Sampling for a vLLM worker

The options are the keys of vLLM's `media_io_kwargs["video"]`, read as vLLM's default video loader reads them (`VideoBackend` on OpenCV, vLLM v0.35.0):

- **num_frames** (uint64): keep at most this many frames. `32` when neither the worker nor the request sets it. `0` keeps every frame.
- **fps** (float64, > 0): keep at most this many frames per second of video.
- Both may be set. The loader keeps `min(num_frames, total frames, floor(duration * fps))` frames, at least one, spread evenly over the clip by frame index (`np.linspace(0, total - 1, n, dtype=int)`). One frame is the first frame.
- A request's options merge into the worker's as vLLM merges them: a request key replaces the worker's; a request with `num_frames` and no `fps` drops the worker's `fps`; a request with `fps` and no `num_frames` drops the worker's `num_frames`, which is then `32`.
- The vLLM worker hands vLLM the frames with the metadata of vLLM's loader, `do_sample_frames` included, which that loader sets when it kept every frame of the clip (`len(frames_indices) == total_num_frames`). So when the frontend kept every frame, a model whose processor samples frames itself samples them, as it does without frontend decoding: the Qwen3-VL processor keeps 2 frames per second, at least 4. When the frontend picked frames, or sends fewer frames than `total_num_frames` because the container counts a frame that the video does not have, the processor takes them as they are, as with vLLM's loader. The worker says this to the frontend's exact video routing (`frame_sampling: complete_clips` in its Qwen video contract), which then predicts the prompt for the frames that the processor keeps.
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
- **strict** (bool): for a vLLM worker, strict mode fails the request when a requested frame fails to decode. Without it the frontend does what vLLM's default loader does: a frame that fails to decode is left out, together with the requested frames after it up to the next key frame, where decoding goes on; an MP4 whose media data is cut short is taken as the frames that arrived whole, when its index (`moov`) comes first; and a picked frame that the video does not have is left out (see `total_num_frames` below). The worker is told which frames it got. In strict mode each of these fails the request with HTTP 400. No engine loader has this option: `false` is vLLM's default loader, and `true` behaves like vLLM's `torchcodec` backend, which fails. For an SGLang worker the option has no effect: SGLang's loader always fails, so the frontend always decodes strictly.

### What the worker receives

`[T, H, W, 3]` `uint8` RGB frames at the clip's own size, and the metadata of vLLM's loader under Dynamo's field names:

| Field | Meaning | vLLM's name |
| --- | --- | --- |
| `frames_indices` | The source frame of each frame sent, from 0 | `frames_indices` |
| `total_num_frames` | Frames in the clip, as the loader's library counts them | `total_num_frames` |
| `source_fps` | Frames per second, as the loader's library reports it (OpenCV for vLLM, torchcodec for SGLang) | `fps` |
| `source_duration` | Seconds, as that library reports it | `duration` |
| `sampled_timestamps` | Legacy: `frames_indices[i] / source_fps`. For workers that predate `frames_indices` and compute `round(timestamp * source_fps)` | none |

For a vLLM worker, `total_num_frames` is the count that vLLM's loader takes from the container through OpenCV: the samples of an MP4, or the `Duration` of a WebM / Matroska file times its frame rate. For most files that is the number of frames the video has. It is one more for an MP4 whose edit list cuts a frame and for a WebM whose first frame comes half a frame or more after time 0, and it can be more or fewer for a video with uneven frame times. vLLM's loader picks frames over that count and leaves out a picked frame that the video does not have, so the frontend does the same: `frames_indices` then has fewer entries than were picked, and `source_duration` is the count over the rate.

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
