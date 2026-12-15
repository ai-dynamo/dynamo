---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Multimodal KV Routing
subtitle: Route repeated images and videos to the worker that already holds their KV cache
---

## Overview

Multimodal KV routing extends Dynamo's KV-aware router to account for image or video content when calculating cache overlap. The frontend assigns each supported media object a stable hash and includes its identity in the routing view of the prompt.

When media appears again, its identity contributes to each worker's KV overlap. The router balances that cache credit against projected prefill and decode load, so the worker with the largest overlap does not necessarily win when it is busy. Cache-aware placement increases prefix reuse without abandoning load balancing.

<Info>
The KV cache stores attention key/value state so a worker can skip repeated prefill work. The embedding cache stores vision encoder outputs so the encoder can skip repeated image processing. You can use both features together. See [Embedding Cache](./embedding-cache.md).
</Info>

## When to Use

Use multimodal KV routing when:

- Multiple backend workers serve multimodal requests.
- Images or videos repeat across requests, such as product photos, shared reference images, or several questions about the same video.
- You want to maximize KV cache reuse for multimodal content.

Single-worker deployments do not need routing, and workloads with entirely unique media receive little media-specific cache benefit.

<Note>
This section covers image routing. For video, see [Exact Video KV Routing](../../video-understanding/exact-video-kv-routing.md).
</Note>

## How It Works

The routing flow in general has three steps:

1. The frontend computes a stable identity for each supported media object.
2. The frontend represents the media in a routing-only token view. Dynamo translates backend cache events into that same view.
3. The KV router includes that overlap in its combined cache-and-load score, selects the lowest-cost eligible worker, and forwards the media and its routing metadata.

![A request with a repeated image reaches the frontend. The frontend hashes the image URL, reads the image size, counts image tokens, builds a routing-only prompt, and scores workers. Worker A, which holds the image's KV blocks, is selected; workers B and C are considered but not chosen.](../../../../assets/img/mm-kv-routing.svg)

## Image Identity

By default, an HTTP image's identity hashes the exact URL bytes, including its
query string. Reusing the identical URL produces the same identity, but two URLs
for the same image bytes do not. Enable `--frontend-decoding` when you need
content-stable identity across URLs; the frontend then hashes decoded image
content. Data URLs follow the same rule: the default path hashes the full data
URI string, while frontend decoding hashes the decoded bytes.


<Tabs>
  <Tab title="vLLM" language="vllm">
    vLLM provides two routing paths. Use the default Rust frontend for supported model families when you want minimal frontend processing. Use the Python chat processor when you need vLLM's broader model support or want the frontend to preprocess media and transfer the processed inputs to workers.

    **Default Rust frontend**

    For images, the frontend calculates only the identity and routing token layout unless frontend decoding is enabled. The selected worker still runs the model's multimodal processor. This path requires a model family that the Rust frontend supports; see the [support matrix](#support-matrix).

    **Alternative: Python chat processor**

    With `--dyn-chat-processor vllm`, the frontend runs vLLM's full multimodal processor. It derives routing positions from vLLM's processed image or video features without requiring a Dynamo Rust processor specification and can transfer processed inputs through shared memory or NIXL. This shifts preprocessing and transfer work to the frontend.

  </Tab>
  <Tab title="SGLang" language="sglang">
    On legacy SGLang builds, the frontend hashes each image and converts that hash into the same `pad_value` token that SGLang RadixAttention uses for its prefix-cache key. On wide-token builds, experimental [routing-label support](../../../developer-guide/knowledge-base/modular-components/backends/multimodal.mdx#routing-labels) lets Dynamo translate KV events into its routing view while SGLang keeps its own cache identity.

    Use an SGLang build that meets the linked routing-label and request-namespace prerequisites. Without the complete interface, wide-token builds exclude media blocks from predicted overlap, including with `--frontend-decoding`. On engines that scope the whole request by media, the leading text cannot match either. For video, see [Exact Video KV Routing](../../video-understanding/exact-video-kv-routing.md).
  </Tab>
  <Tab title="TensorRT-LLM" language="trtllm">
    The frontend hashes each image, represents that identity in its routing token view, and forwards the hash as `multi_modal_uuids`. TensorRT-LLM workers publish matching KV events so the router can identify cached image blocks.

    Exact video routing is not available on this path; video requests use text-prefix routing.

  </Tab>
</Tabs>

## Launch

<Tabs>
  <Tab title="vLLM" language="vllm">
    Use the Python chat processor when you need vLLM's model-native multimodal processor or want to transfer processed multimodal inputs from the frontend. Otherwise, use the default Rust frontend.

    **Default Rust frontend**

    ```bash
    cd $DYNAMO_HOME
    bash examples/backends/vllm/launch/agg_multimodal_router.sh
    ```

    **Alternative: Python chat processor**

    ```bash
    cd $DYNAMO_HOME
    bash examples/backends/vllm/launch/agg_multimodal_router_chat_processor.sh
    ```

    See [vLLM Multimodal](../../../developer-guide/knowledge-base/modular-components/backends/multimodal.mdx#multimodal-kv-routing) for model support, hashing behavior, transfer modes, and configuration.
  </Tab>
  <Tab title="SGLang" language="sglang">
    ```bash
    cd $DYNAMO_HOME
    bash examples/backends/sglang/launch/agg_multimodal_router.sh
    ```

    The launcher enables `--frontend-decoding`, configures KV events, and sets matching frontend and worker block sizes.

    See [SGLang Multimodal](../../../developer-guide/knowledge-base/modular-components/backends/multimodal.mdx#multimodal-kv-routing) for prerequisites, configuration, fallback behavior, and verification.
  </Tab>
  <Tab title="TensorRT-LLM" language="trtllm">
    ```bash
    cd $DYNAMO_HOME
    bash examples/backends/trtllm/launch/agg_multimodal_router.sh
    ```

    The launcher enables multimodal serving, KV event publishing, block reuse, and KV-aware routing.

    See [TensorRT-LLM Multimodal](../../../developer-guide/knowledge-base/modular-components/backends/multimodal.mdx#multimodal-kv-routing) for worker requirements, supported models, and limitations.
  </Tab>
</Tabs>


## Send an Image Request

Send the same image twice. The first request populates the selected worker's KV
cache, and the second should be routed back to it while workers are idle:

```bash
for i in 1 2; do
  curl -s http://localhost:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
      "model": "Qwen/Qwen3-VL-2B-Instruct",
      "messages": [{
        "role": "user",
        "content": [
          {"type": "text", "text": "Describe this image."},
          {"type": "image_url", "image_url": {"url": "https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen-VL/assets/demo.jpeg"}}
        ]
      }],
      "max_tokens": 32
    }' > /dev/null
done
```

Set `"model"` to the model your launcher serves. With
`DYN_LOG=info,dynamo_scheduler=debug,dynamo_admission=debug,dynamo_worker_selection=debug,dynamo_state_sync=debug,dynamo_router_host=debug,dynamo_discovery::shared_cache=debug,dynamo_backend_common::kv_publisher=debug,dynamo_kv_state_agent=debug`, the frontend logs a
`[ROUTING] Best: worker_<id> … with <n>/<total> blocks overlap` line for each
request; the second request should report more overlap than the first.

## Support Matrix

| Backend | Routing Path | Status | Notes |
|---------|--------------|--------|-------|
| [vLLM](../../../developer-guide/knowledge-base/modular-components/backends/multimodal.mdx#multimodal-kv-routing) | Rust frontend (default) | <Badge intent="success" minimal>Yes</Badge> | Exact image routing supports Qwen2-VL, Qwen2.5-VL, Qwen3-VL, Qwen3.5, Qwen3.6, Qwen3-Omni, Kimi K2.5 and K2.6, Kimi K3 and K3.1, Nemotron 3 Nano Omni, and GLM-5.3-Flash (see the note below the table). Exact video routing requires frontend decoding and supports Qwen3-VL, Qwen3.5, and Nemotron 3 Nano Omni. Other models and media layouts use text-prefix routing. |
| [vLLM](../../../developer-guide/knowledge-base/modular-components/backends/multimodal.mdx#multimodal-kv-routing) | Python chat processor | <Badge intent="success" minimal>Yes</Badge> | Uses vLLM's multimodal processor to derive image and video feature hashes and positions for models supported by vLLM. |
| [SGLang](../../../developer-guide/knowledge-base/modular-components/backends/multimodal.mdx#multimodal-kv-routing) | Rust frontend (default) | <Badge intent="note" minimal>Conditional</Badge> | Requires matching legacy routing tokens or the experimental [routing-label and request-namespace prerequisites](../../../developer-guide/knowledge-base/modular-components/backends/multimodal.mdx#routing-labels). Unsupported builds omit media overlap, and media-scoped engines also lose leading-text overlap. Exact video routing supports aggregated Qwen3-VL and Qwen3.5 workers on CUDA with frontend decoding. |
| [TensorRT-LLM](../../../developer-guide/knowledge-base/modular-components/backends/multimodal.mdx#multimodal-kv-routing) | Rust frontend (default) | <Badge intent="success" minimal>Images</Badge> | Exact image routing supports Qwen2-VL, Qwen2.5-VL, Qwen3-VL, and Kimi K2.5/K2.6. Video requests and other models use text-prefix routing. |

Nemotron 3 Nano Omni exact image and video routing currently requires the vLLM backend. Other backends fall back to text-prefix routing for this model.

GLM-5.3-Flash image requests on the vLLM backend need a vLLM build that can process GLM-5-Next images in Python. Starting with vLLM 0.35.0, only vLLM's Rust frontend processes them, so the Dynamo vLLM worker cannot serve GLM-5.3-Flash images. On those builds, the vLLM multimodal launch scripts exit with an error before starting the worker unless images and video are disabled, for example with `--language-model-only`.
