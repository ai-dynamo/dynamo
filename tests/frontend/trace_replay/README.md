<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Experimental frontend trace replay

Replay recorded or authored requests through the installed `dynamo.frontend`, observe the actual `PreprocessedRequest` at a registered CPU token worker, and inject raw worker token IDs before frontend decoding and parsing. This exercises the real HTTP, renderer, tokenizer, stop filter, reasoning/tool parser and response aggregation paths without model weights, GPUs or an inference engine. The public advisory nightly runs 17 reviewed cases in three separate jobs.

| Corpus | Reference | Coverage | Executions |
|---|---|---|---:|
| [deepseek_v41](fixtures/deepseek_v41/manifest.json) | DeepSeek V4.1 Flash `2cba9e42` | Seven stock vLLM BFCL captures, including two reasoning-to-content transitions | 42 |
| [deepseek_v41_authored](fixtures/deepseek_v41_authored/manifest.json) | DeepSeek V4.1 Flash `314113f8` | Three thinking controls, two tool histories, assistant continuation and two calls at the length limit | 42 |
| [gpt_oss](fixtures/gpt_oss/manifest.json) | GPT-OSS-120B `b5c939de` | Two tool terminals and an ordinary final answer | 18 |

The checks establish the covered frontend contracts, not model quality or backend correctness. They do not exercise real sampling, engine grammar enforcement, GPU kernels, multimodal processing or distributed KV transfer. The synthetic schedules regroup fixed output IDs without simulating inference timing.

## Run

Use the target image's Python interpreter. The helper checkout must supply `tests/` without putting `components/src` on `PYTHONPATH`, installing the checkout, or replacing the target package. The runner uses existing `ManagedProcess` and port/readiness helpers; helper-only archives must include `tests/__init__.py`, `tests/frontend/__init__.py`, this package, and `tests/utils/{managed_process,constants,http_checks,output_paths,port_utils}.py`.

```bash
REPLAY_ROOT=$(mktemp -d)
for name in deepseek_v41 deepseek_v41_authored gpt_oss; do
  corpus="tests/frontend/trace_replay/fixtures/$name"
  python -m tests.frontend.trace_replay prepare-assets \
    --corpus "$corpus" --model-dir "$REPLAY_ROOT/$name/assets"
  python -m tests.frontend.trace_replay run \
    --corpus "$corpus" --model-dir "$REPLAY_ROOT/$name/assets" \
    --output-dir "$REPLAY_ROOT/$name/results" \
    --modes unary,sse --schedules whole,one_token,interval4 --concurrency 1
done
```

Use fresh absolute output paths. `prepare-assets` checks each file against its SHA-256. V4 requires the four native tokenizer/config files. V4.1 permits its three-file bundle without generation config. GPT-OSS requires all four, a frozen template and the Harmony vocabulary. The downloader uses `HF_TOKEN` when supplied for Hugging Face, and sends no credentials to the OpenAI vocabulary host. `run` verifies the files again and runs offline. The frontend and worker use file discovery, loopback TCP and ZMQ, so they require neither etcd nor NATS. No model weights are requested or loaded.

The target environment needs its installed `ai-dynamo`/`ai-dynamo-runtime` and frontend dependencies (including `uvloop`). The replay helpers additionally use `requests` and `psutil`, already present in Dynamo test images. No stock vLLM/SGLang package, reference renderer or Rust compilation is needed at replay time. The runner itself does not import Dynamo; only its worker subprocess imports the target bindings. A frontend import from `components/src` is refused.

The subprocess environment drops inherited `DYN_*` controls and supplies only the replay's discovery/transport settings. Frontend migration is explicitly disabled with `--migration-limit 0`. The report's `build.execution` records both commands and the runner-owned environment values; inherited credentials are excluded. CI metadata is read separately from the parent environment.

Together the three jobs perform 17 cases × two modes × three schedules = 102 executions. `--limit N` selects the first N corpus records, while still validating all shard hashes, records and declared counts. Omit the limit for the complete corpus. A corpus argument can be a manifest or a directory containing `manifest.json`; `.jsonl.gz` shards are read transparently and their compressed bytes are hashed.

The default schedules are `whole`, `one_token` and `interval4`. `whole` sends all IDs in one worker frame; `one_token` sends one ID per frame. `interval4` sends the first token immediately, then batches four tokens, flushing any remainder on completion. Six output IDs therefore arrive in groups of 1, 4 and 1, with terminal metadata only on the final group. Each schedule preserves the token sequence, including terminal EOS when present.

`interval4` represents ordinary token-at-a-time generation with interval buffering, as supported by stock vLLM and stock SGLang. It does not reproduce engine scheduling, speculative bursts, stop-prefix buffering or elapsed time, and it does not test forwarding an engine's `--stream-interval` option. The runner exercises the Rust chat processor; the Python chat processors' additional buffering controls are outside this coverage.

Optional schedules are `fixed32` (groups of at most 32 IDs) and `recorded` (the supplied worker frames unchanged). The capture command currently uses unary HTTP and does not capture real streaming frame boundaries. Changing schedules or harness code makes prior baselines `baseline_not_comparable`.

## What the reviewed cases distinguish

**DeepSeek V4.1.** Each thinking control injects `[19923, 2058, 3]` (`Hello world!`) at a three-token cap. Enabled and omitted end the 31-token prompt in `<think>` and send all text to reasoning. Disabled ends the five-token prompt in `</think>` and sends all text to content. The history pair uses the [corrected encoder](https://github.com/ai-dynamo/frontend-crates/pull/535) to retain reasoning through a tool result and drop it on a new user turn. This leaves the original capture revision intact. A continuation returns just ` 5`. At the 158-token cap the complete parallel DSML block survives and the HTTP finish stays `length`. The captured leak case requires all 459 post-delimiter characters in visible content.

**GPT-OSS.** The upstream template calls the clock. Asset preparation verifies its original hash, substitutes the literal `"2026-01-01"` in a test copy, then verifies the frozen hash. The runner points `TIKTOKEN_ENCODINGS_BASE` at the verified local vocabulary. Independent OpenAI Harmony and Jinja renderings agree on 124 prompt IDs with tools and 70 without. Harmony parses both 28-token completions as `submit_report({"summary":"OK"})`. The first 27 IDs are identical.

To reproduce [#18194](https://github.com/ai-dynamo/dynamo/issues/18194), run the GPT-OSS command with this same helper checkout and assets using installed wheels from the parent `ffc709ebea58` and [the fix](https://github.com/ai-dynamo/dynamo/pull/18345) `24c7f0c38e27` in separate environments. Use fresh outputs for each. Check the worker stop sets separately from the HTTP finish and assembled message in `observations.jsonl`. On the parent, both tool requests hide `<|return|>` (200002). Only the tool completion ending with that token loses its call in unary. In SSE the arguments arrive provisionally but the stream finishes with `length`. A completed Harmony call requires `tool_calls`. The fix exposes both 200002 and `<|call|>` (200012) to the parser for tool requests. The ordinary `OK` control keeps all three EOS IDs hidden.

## Build a corpus with one command

The repository launcher combines capture and independent preparation. It requires `uv`, which provides Python 3.12 and the pinned preparation dependencies in an isolated environment. Use it directly from the checkout, or add its directory to `PATH`:

```bash
export PATH="/absolute/path/to/dynamo/tests/frontend/trace_replay:$PATH"

frontend-replay build-corpus \
  --requests requests.jsonl \
  --reference-url http://127.0.0.1:8000 \
  --profile deepseek-v41 \
  --output corpus/
```

It connects to an already-running reference server. Prepared requests have the `id`, `source` and `request` fields described below. The exact bare alias `deepseek-v41` resolves to the committed V4.1 fixture manifest's model and encoder pins. A profile file or corpus directory can also be supplied; use an explicit path such as `./deepseek-v41` when a local filename matches the alias. Relative paths are resolved from the caller's working directory.

Before contacting the reference server, the command freezes the input bytes, checks every request against the supported capture/preparation subset, verifies dependencies and any reviewed-corpus pins, fetches the declared assets, and independently computes all prompts. Unsupported inputs fail before inference. Only tokenizer/config files and the pinned official encoder are downloaded.

Assets live under `${XDG_CACHE_HOME:-~/.cache}/dynamo/frontend-replay/<identity-digest>/`. `--cache-dir` overrides the cache root. Every reused file is hash-verified; corrupted entries fail instead of being silently replaced. Asset downloads honor proxy and CA-bundle environment settings and explicit `HF_TOKEN`, while ignoring implicit netrc credentials. Reference-server authentication uses `--api-key-env ENVIRONMENT_VARIABLE_NAME`.

A successful fresh output contains:

```text
corpus/
  manifest.json
  cases.jsonl
  evidence/
    inputs/
    capture/
```

The root manifest is published only after capture is complete and preparation succeeds. Raw captures and frozen inputs remain available for inspection and offline preparation. An incomplete capture skips preparation; failures retain any available evidence. The command requires a fresh output and does not resume or overwrite another run.

New responses remain unjudged by default. Optional `--reviewed-corpus <approved-corpus>` delegates the existing exact approval bindings; it does not approve fresh responses. `--timeout` and `--concurrency` retain capture defaults of 600 seconds and two requests. Worker-frame schedules and unary/SSE modes are selected later during replay.

On success the command prints a complete replay command using the cached assets and a fresh `corpus/replay-results` directory. Run that command with the target image's installed Python and the printed checkout/corpus/cache paths available there. The isolated build environment provides preparation tools; the target environment provides `dynamo.frontend`.

After `uv` starts the tool, exit codes are **0** for a prepared corpus, **1** for incomplete capture, and **2** for input, dependency, download, startup or preparation errors. The standalone capture and preparation commands below remain available for debugging and renderer-only fixtures.

## Capture and prepare fixtures

Capture and preparation run separately from replay. Capture calls an **already running** reference server with `/version`, `/v1/models`, and `/v1/chat/completions`. It requires a response that returns `prompt_token_ids` and `choices[0].token_ids` when `return_token_ids` is true. It does not deploy an engine. Preparation uses a pinned vendor reference on CPU; replay does not import that reference or require its Python dependencies.

Start with UTF-8 JSONL requests without a BOM, with each record containing `id`, `source` and `request`, with optional diagnostic `reference`. The following example extracts the seven captured requests without copying their expectations.

```bash
REPLAY_WORK=$(mktemp -d)
python - "$REPLAY_WORK/requests.jsonl" <<'PYTHON'
import sys
from pathlib import Path
from tests.frontend.trace_replay.contract import dumps, loads

source = Path("tests/frontend/trace_replay/fixtures/deepseek_v41/cases.jsonl")
with Path(sys.argv[1]).open("w", encoding="utf-8") as destination:
    for line in source.read_text(encoding="utf-8").split("\n"):
        if not line.strip():
            continue
        record = loads(line)
        destination.write(dumps({key: record[key] for key in ("id", "source", "request")}) + "\n")
PYTHON

python -m tests.frontend.trace_replay.capture \
  --requests "$REPLAY_WORK/requests.jsonl" \
  --profile tests/frontend/trace_replay/fixtures/deepseek_v41/manifest.json \
  --url http://127.0.0.1:8000 --output "$REPLAY_WORK/capture"
```

Each request must explicitly name the profile's model alias. The tool preflights the complete seed set before sending requests, uses unary transport and requests token IDs, and refuses conflicting capture selectors. Choose a fresh output directory: this MVP does not resume captures. Optional authentication uses `--api-key-env ENVIRONMENT_VARIABLE_NAME`; the token is excluded from artifacts and requires HTTPS outside loopback. Environment proxies and implicit credentials are disabled, and redirects fail.

`capture/requests.jsonl` preserves exact seed bytes. Hash-named records preserve the original request, exact sent bytes, exact received bytes, lossless parsed JSON and their hashes. `capture.json` is written last and identifies complete coverage or per-case failures. A partial capture exits nonzero and cannot be prepared as a smaller passing corpus. Reported server metadata is diagnostic; a declared model pin does not prove what weights the server loaded. Captured API replies and API finish reasons are not native Dynamo worker observations.

Prepare the native model assets as described above. Download the official encoder separately at the manifest's pinned revision; preparation checks its hash before executing its exact verified bytes:

```bash
curl --fail --location \
  https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/resolve/2cba9e42aa026125f3ed06c6d98c1db82f7ca027/encoding/encoding.py \
  --output "$REPLAY_WORK/encoding.py"

uv run --no-project --python 3.12 --with tokenizers==0.21.4 \
  python -m tests.frontend.trace_replay.prepare \
  --profile tests/frontend/trace_replay/fixtures/deepseek_v41/manifest.json \
  --model-dir /absolute/verified/native/assets --encoder "$REPLAY_WORK/encoding.py" \
  --capture-dir "$REPLAY_WORK/capture" --output "$REPLAY_WORK/corpus"
```

The optional preparation dependency is `tokenizers==0.21.4`. The profile may be an existing corpus manifest, using `provenance.golden_review.encoder` and its sibling `tokenizers_version`, or a small document with `schema:dynamo-frontend-replay/v1`, `profile` and `reference`. The reference descriptor carries `repo_id`, `revision`, `path`, `sha256` and `tokenizers_version`; it must bind to the profile's immutable model revision. All native assets are checked before reference execution. Unsupported rendering inputs fail explicitly rather than acquiring guessed expectations.

Preparation independently renders and tokenizes each prompt with `add_special_tokens=False`, then requires exact equality with captured prompt IDs. It verifies request/response hashes and usage, retains EOS in output IDs, and derives worker termination from verified model assets and capture evidence. It refuses ambiguous terminal evidence and unsupported stop controls. The exported request retains its actual input shape; a successful reviewed binding uses the approved request's serialization as described below. Array-valued reasoning is supported only with captured prompt evidence that verifies the documented reference adaptation; reference-only mode refuses that extension and array content.

Preparation declares these worker-ingress checks. It rejects both cap aliases in one request and requires `n` to be one when supplied.

| Input | Expected IR pointer |
| --- | --- |
| `temperature` | `/sampling_options/temperature` |
| `top_p` | `/sampling_options/top_p` |
| `seed` | `/sampling_options/seed` |
| `n` | `/sampling_options/n` |
| `max_tokens` or `max_completion_tokens` | `/stop_conditions/max_tokens` |
| EOS from verified config/tokenizer assets | `/eos_token_ids` and `/stop_conditions/stop_token_ids_hidden` |

DeepSeek preparation accepts `chat_template_kwargs.thinking_mode` (`chat` or `thinking`) or its Boolean `thinking` alias. If both are present they must agree. V4 requires an explicit mode. V4.1 defaults to thinking and also supports a final assistant text prefix with `continue_final_message:true` and `add_generation_prompt:false`. Only the vendor input copy gets `wo_eos`. Put optional `reasoning_effort` in the same kwargs object. The supported protocol is text Chat Completions with OpenAI function tools and `tool_choice:auto`. Top-level effort, `chat_template_args`, response-format controls, parallel-tool controls, message names/prefixes, multimodal blocks and undeclared fields require a future explicit adapter. Seed sampling values remain exact JSON values.

The new corpus contains deterministic `cases.jsonl` and a checksummed manifest. Identical frozen evidence and tool code produce identical exports across directories. Fresh model inference may produce different tokens. For complete EOS captures the pinned vendor parser can propose `reference.preparation.candidate_response` when parsing and re-rendering reproduce the decoded completion byte for byte. Captures with unknown token IDs, truncated output or a failed round trip receive no proposal. The judge reads only `expect.response`. Captured parsed responses stay diagnostic, so new captures have unjudged responses by default. `--reviewed-corpus <approved-corpus>` may reuse an explicitly approved response only when its model/reference, request, prompt IDs, output IDs and terminal binding match. Supplying expectations in request seeds never approves them. Original seed `reference` metadata is preserved; generated diagnostics are nested under `reference.preparation`. A seed that already uses that reserved preparation key is rejected before capture sends any HTTP request.

To approve a response, independently review it and commit it to a checksummed corpus with `provenance.golden_review.ids`, the encoder/version pins, and `approved_capture_identities`. That ledger has a `source` object containing `repo_id`, `revision`, `encoder_sha256` and `tokenizer_sha256`; each approved ID maps to `request_bytes_sha256`, `prompt_token_ids_sha256` and `output_token_ids_sha256`. Token-array hashes use the UTF-8 bytes of compact lossless `dumps(ids)`. Request hashes use compact lossless request JSON after removing the capture selectors and appending `return_token_ids:true` followed by `stream:false`; this is also the capture client's wire order. After the semantic binding checks pass, the export retains the approved request's key order and number spelling so the copied legacy ledger remains valid. This capture's exact request bytes remain in its evidence, with their hash retained at `reference.preparation.capture.request_sha256`. The reviewed corpus loader checks its own ledger before a new capture can reuse its responses; writing a ledger alone does not perform independent review.

For a renderer check without inference, replace `--capture-dir` with `--requests`:

```bash
uv run --no-project --python 3.12 --with tokenizers==0.21.4 \
  python -m tests.frontend.trace_replay.prepare \
  --profile tests/frontend/trace_replay/fixtures/deepseek_v41/manifest.json \
  --model-dir /absolute/verified/native/assets --encoder "$REPLAY_WORK/encoding.py" \
  --requests "$REPLAY_WORK/requests.jsonl" --output "$REPLAY_WORK/renderer-corpus"

python - "$REPLAY_WORK/renderer-corpus" <<'PYTHON'
import sys
from pathlib import Path
from tests.frontend.trace_replay.contract import load_corpus

approved = load_corpus(Path("tests/frontend/trace_replay/fixtures/deepseek_v41"))
prepared = load_corpus(Path(sys.argv[1]))
expected = {case.identifier: case.expected_preprocessed["token_ids"] for case in approved.cases}
actual = {case.identifier: case.expected_preprocessed["token_ids"] for case in prepared.cases}
if actual != expected:
    raise SystemExit("prepared prompts differ from the seven independently verified fixtures")
print("All seven prepared prompt ID arrays match")
PYTHON
```

This independently reproduces the seven captured prompts and emits a vendor-rendered synthetic completion that fits the request cap, marked synthetic in each record and the manifest. It does not capture model inference or approve response semantics. Run either exported corpus with the installed target frontend using the existing `run` command. Unary/SSE and rechunking are execution choices, not corpus preparation choices.

## Corpus contract

Manifest schema is `dynamo-frontend-replay/v1`:

```json
{"schema":"dynamo-frontend-replay/v1","profile":{"name":"deepseek-v41","model_name":"deepseek-v41-flash","model":{"repo_id":"deepseek-ai/DeepSeek-V4.1-Flash","revision":"<40-character commit>","assets":{"config.json":"<sha256>","tokenizer.json":"<sha256>","tokenizer_config.json":"<sha256>"}},"runtime_config":{"tool_call_parser":"deepseek_v41","reasoning_parser":"deepseek_v41","context_length":32768}},"traces":[{"path":"cases.jsonl","sha256":"<sha256>","count":7}]}
```

Each JSONL object has `id`, `source`, `request`, `replay.worker_events` and `expect.preprocessed`. `source.kind` is required and is exactly one of `benchmark`, `production`, `custom_report`, `agent_report`, `authored`. `source.context` is an optional object; its optional `ref`, `pr`, `issue` values are strings. Both `{"kind":"authored"}` and `{"kind":"benchmark","context":{}}` are valid. No URL or nonempty-string constraint is imposed on context values.

`expect.preprocessed.token_ids` is the independently established prompt. `expect.preprocessed.fields_equal` maps JSON Pointers to specific effective worker fields, such as `/stop_conditions/max_tokens`. Missing values differ from null. Only the three ID arrays at `/eos_token_ids`, `/stop_conditions/stop_token_ids_visible` and `/stop_conditions/stop_token_ids_hidden` ignore ordering. Moving an ID between visible and hidden, duplicating an ID or reordering prompt IDs fails the comparison. The whole observed IR is retained even when a field has no independent expectation.

`replay.worker_events` holds raw token-output frames, not parsed API responses. Every frame has `token_ids`, and the final frame carries the sole `stop` or `length` finish. Keep terminal EOS IDs in that frame. The worker leaves `tokens` and `text` null for frontend detokenization. A stock engine's parsed API `tool_calls` finish is normalized to worker `stop` only when the capture's EOS evidence establishes that mapping; the frontend must independently produce `tool_calls` again. These seven captures have EOS 1, worker finish `stop` and null stop reason. The worker never injects captured usage as the answer to an accounting check.

Optional `expect.response` contains `http_status`, a canonical assistant `message`, `finish_reason` and independently expected usage fields. Canonical tool calls contain `type:function` and `function:{name,arguments}`, with typed JSON arguments rather than generated call IDs. `reference.message` is retained as diagnostic provenance, never promoted to a golden. A missing response expectation is reported as `unjudged` even if consistency checks pass.

Optional `expect.response.sse_order` lists transitions such as `["reasoning_content","content","tool_calls[0]","tool_calls[1]"]`. Adjacent nonempty fragments of one channel or tool index merge. Whitespace counts. Empty fragments, roles, usage and terminal metadata do not create transitions. A single delta mixing active text channels or text with tools is ambiguous for an ordered case. Tool entries in one array retain their order. The SSE observation records the sequence separately so unary comparison and delivery fingerprints still use the assembled response alone.

The reviewed V4.1 goldens use the pinned vendor encoder, not candidate Dynamo output or unreviewed peer parsing. The five original JSONL records are preserved byte-for-byte. The vendor format owns the two newlines before a DSML call block, so those structural newlines are excluded from visible content. The fixture manifest records the seven prompt checks inline and retains approved request/prompt/output identities in its golden-review ledger. The audit's request-set hash identifies the full source capture set of 9,392 requests; that full capture and source audit are not public. Source hashes and reference/capture provenance remain in the manifest and [NOTICE.md](fixtures/NOTICE.md).

## Judgments and results

Prompt IDs and explicitly declared effective controls are compared at worker ingress. Response content, reasoning, tool names/order, typed arguments, finish reason and selected usage fields are judged independently. JSON number values are compared losslessly (`1` equals `1.0`); booleans and strings remain distinct. Object-key order and argument JSON formatting are irrelevant, while string whitespace and array order are preserved. Content null differs from an empty string. The optional wire `reasoning_content` and `tool_calls` fields normalize absent/null to no reasoning/no calls; emitting the wrong `reasoning` key is rejected. Generated tool IDs must be present, unique and stable across streaming deltas, but independent executions may choose different IDs.

Every case must also preserve its semantic IR/response across selected modes and chunk groupings. SSE is accumulated independently and checked for one terminal per choice, contiguous tool indexes, valid JSON arguments, stable IDs and a completed `[DONE]` event. Source request controls used only for capture are removed explicitly and listed with the actual sent request in each wire artifact.

Outputs are `summary.json`, `junit.xml`, `observations.jsonl`, complete `wire/` replies, `worker/` ingress/emission observations and process `logs/`. Output files use private permissions; choose a fresh output directory. Summary identity includes corpus/profile/asset hashes, selected IDs, schedules, modes and the runner policy/code fingerprint. Build identity records actual installed package paths/version and binding hash. `DYN_REPLAY_HARNESS_REVISION` and `DYN_REPLAY_IMAGE` add the harness revision and image reference supplied by CI.

Use `--baseline <previous-run-directory>` to compare identical corpus, policy and delivery identities. It distinguishes new golden failures, fixes, unchanged failures and unjudged behavior changes. Missing baselines are `baseline_unavailable`; changed harness/corpus identities are `baseline_not_comparable`, not regressions. A previous infrastructure failure or missing execution rows is `baseline_incomplete` and produces no product-review attention. Individual infrastructure observations are `infrastructure_unjudged`. The delivery invariance check and the baseline share one IR fingerprint, which excludes only generated replay annotations, model-card checksums, selected worker instance IDs and the router's `elapsed_since_arrival_ms` dispatch timing (the raw value stays in `observations.jsonl`). The baseline also excludes generated response IDs/timestamps and chunk-estimated reasoning-token accounting from semantic response comparisons.

Exit codes: **0** means the selected declared checks passed without new baseline attention; **1** means product failures or unjudged changes requiring review; **2** means invalid corpus/assets, missing dependencies, failed startup or incomplete replay instrumentation. Zero does not turn unjudged responses into verified answers. The live replay is experimental: it runs only in an advisory nightly job, outside required PR and release checks, and its results and coverage stay visible even though that job never fails the nightly. The harness tests are different. They carry the `pre_merge` and `parallel` markers, so the required `dynamo-runtime / test / parallel` job runs them on every PR.

The `frontend-replay` matrix in the Nightly CI Pipeline (`.github/workflows/nightly-ci.yml`) runs after `frontend-build`, inside the frontend image that run just pushed to the internal registry, with the harness checked out at the same source commit. Release staging copies this same image with `crane copy`, which keeps its digest. Each corpus has a distinct artifact containing its report and evidence. A failed corpus leaves the others running. When the frontend build fails the matrix is skipped. If the replay leaves no result, `python -m tests.frontend.trace_replay report --output-dir DIR` records an infrastructure result before the evidence is uploaded.

## Tests

```bash
python -m pytest tests/frontend/test_trace_replay_contract.py \
  tests/frontend/test_trace_capture.py tests/frontend/test_trace_prepare.py \
  tests/frontend/test_trace_assets.py tests/frontend/test_trace_build_corpus.py \
  tests/frontend/test_trace_launcher.py -q
DYN_RUN_FRONTEND_REPLAY=1 \
  DYN_REPLAY_MODEL_DIR=/absolute/deepseek-v41/bundle \
  DYN_REPLAY_GPT_OSS_MODEL_DIR=/absolute/gpt-oss/bundle \
  python -m pytest tests/frontend/test_trace_replay.py -q
```

Launcher, asset and builder tests cover checkout selection, verified caching, preflight before reference HTTP, frozen inputs, partial captures and manifest publication. The launcher bounds dependency resolution with a reviewed November 11, 2026 cutoff; update it together with dependency pins. Capture/preparation tests exercise local HTTP evidence, completeness, independent source and asset pins, reviewed bindings, synthetic outputs, and deterministic exports without requiring the optional tokenizer package. The contract tests cover provenance validation, lossless typed comparisons, missing-versus-null JSON Pointers, stable IR exclusions, gzip/count/limit handling, planted prompt/argument failures, EOS-preserving schedules, malformed SSE and baseline classification. The live test is skipped unless explicitly enabled and is excluded from the existing nightly selector. Set `DYN_RUN_FRONTEND_REPLAY=1`, `DYN_REPLAY_MODEL_DIR` (both V4.1 revisions share the native bytes) and `DYN_REPLAY_GPT_OSS_MODEL_DIR` for the opt-in matrix. Its initial timeout is 300 seconds and should be tuned from measured execution times.
