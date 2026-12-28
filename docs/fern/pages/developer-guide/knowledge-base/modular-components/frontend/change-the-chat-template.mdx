---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Change the Chat Template
subtitle: Replace a model's chat template, set template defaults for every request, and check the prompt the frontend renders
---

The frontend renders each chat request into a prompt with the model's Jinja chat template, then tokenizes it. Change the template when a model ships none, when its template does not render tools, or when you want a different default, such as thinking off. Three settings control the result, applied in this order:

| Setting | Where | Scope |
|---|---|---|
| `--custom-jinja-template` | Worker or sidecar | Replaces the model's template for that model |
| `--default-chat-template-kwargs` | Frontend | Variables passed to the template on every chat request, for every model |
| `chat_template_kwargs` | Request body | Variables for one request; they override the frontend defaults |

For thinking on or off only, a worker can also set `--dyn-default-thinking-mode`; the frontend defaults and request controls take precedence over it. See [Deployment-Level Thinking Default](../../../../use-cases/tool-calling-and-reasoning/reasoning-parsing.mdx#deployment-level-thinking-default).

This page applies to the default `dynamo` chat processor. With `--dyn-chat-processor vllm` or `sglang`, the engine's own processor renders the prompt. See [Chat Processors](../../../../use-cases/tool-calling-and-reasoning/chat-processors.mdx).

## Before You Begin

- A frontend and a worker running, for example from the [CLI quickstart](../../../../cli/getting-started/quickstart.mdx).
- The worker's system port set (`DYN_SYSTEM_PORT`). The worker then serves the template file to the frontend with the model's other files, so the frontend needs no copy of it. The operator sets the system port on Kubernetes.

## Change the Template

<Steps>
<Step title="Replace the model's template">

Write the template to a file the worker can read. This example renders Qwen-style turns and, when `enable_thinking` is false, closes the thinking block before the model starts:

```jinja title="plain-chat.jinja"
{%- for message in messages -%}
<|im_start|>{{ message.role }}
{{ message.content }}<|im_end|>
{% endfor -%}
{%- if add_generation_prompt -%}
<|im_start|>assistant
{% if enable_thinking is defined and enable_thinking is false %}<think>

</think>

{% endif -%}
{%- endif -%}
```

Pass it to the worker:

<Tabs>
<Tab title="In-process worker">

```bash
DYN_SYSTEM_PORT=8081 python3 -m dynamo.vllm --discovery-backend file \
  --model Qwen/Qwen3-0.6B --custom-jinja-template /path/to/plain-chat.jinja
```

`dynamo.sglang` and `dynamo.trtllm` take the same flag. A vLLM worker refuses it together with `--use-vllm-tokenizer`.

</Tab>
<Tab title="Sidecar">

Add the flag to the sidecar command, not to the engine:

```bash
DYN_SYSTEM_PORT=8081 dynamo-vllm-sidecar --grpc-endpoint 127.0.0.1:30001 \
  --custom-jinja-template /path/to/plain-chat.jinja
```

</Tab>
</Tabs>

A template that renders tools must also emit the format your tool-call parser expects; see [Tool Call Parsing](../../../../use-cases/tool-calling-and-reasoning/tool-call-parsing.mdx).

</Step>
<Step title="Set template defaults on the frontend">

`--default-chat-template-kwargs` takes a JSON object. Every chat request the frontend serves gets these variables, for every model:

```bash
python3 -m dynamo.frontend --discovery-backend file \
  --default-chat-template-kwargs '{"enable_thinking": false}'
```

The object cannot set `chat_template`; replace the template on the worker instead. Thinking controls in a request, such as `reasoning_effort`, replace the thinking keys in these defaults; see [Deployment-Level Thinking Default](../../../../use-cases/tool-calling-and-reasoning/reasoning-parsing.mdx#deployment-level-thinking-default).

</Step>
<Step title="Check the rendered prompt">

Ask for the `formatted_prompt` annotation on a streaming request. The frontend sends the rendered prompt as an SSE event before the first token:

```bash
curl -sN localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "Qwen/Qwen3-0.6B", "stream": true, "max_tokens": 8,
  "messages": [{"role": "user", "content": "Hello"}],
  "nvext": {"annotations": ["formatted_prompt"]}
}' | grep -A1 '^event: formatted_prompt'
```

With the template and default above:

```text
event: formatted_prompt
: "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
```

</Step>
<Step title="Override the default for one request">

Add `chat_template_kwargs` to the request body:

```bash
curl -sN localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "Qwen/Qwen3-0.6B", "stream": true, "max_tokens": 8,
  "chat_template_kwargs": {"enable_thinking": true},
  "messages": [{"role": "user", "content": "Hello"}],
  "nvext": {"annotations": ["formatted_prompt"]}
}' | grep -A1 '^event: formatted_prompt'
```

```text
event: formatted_prompt
: "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n"
```

A request key wins over the frontend default unless its value is `null` or `"auto"`.

</Step>
</Steps>

## Related Topics

- [Tokenizer](tokenizer.md): the tokenizer backend that encodes the rendered prompt.
- [Reasoning Parsing](../../../../use-cases/tool-calling-and-reasoning/reasoning-parsing.mdx): thinking controls and parsers.
- [NVIDIA Request Extensions](../../../additional-resources/nvidia-request-extensions-nvext.md): `annotations` and the other `nvext` fields.
