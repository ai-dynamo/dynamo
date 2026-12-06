<!--
SPDX-FileCopyrightText: Copyright (c) 2026 Dynamo contributors
SPDX-License-Identifier: Apache-2.0
-->

## Candidate stream admission validation

This example runs one private chat completion against a candidate frontend and rejects a stream that starts producing text but ends before the answer is complete. It is a standalone admission probe, not a traffic controller: endpoint discovery, traffic weighting, rollback, and Kubernetes integration remain the caller's responsibility.

The probe passes only when all of these conditions hold:

- the HTTP response status is `200`;
- the concatenated visible `choices[0].delta.content` matches the expected answer;
- the stream reports `finish_reason: "stop"`;
- the stream terminates with `data: [DONE]` before the deadline.

An early EOF fails even if the received text already matches the expected answer.

## Run the probe

Use a short expected answer that the selected model can reproduce reliably. Set `DYNAMO_API_KEY` only when the frontend requires a bearer token.

```bash
python3 examples/frontend-validation/validate_chat_stream.py \
  --url http://127.0.0.1:8000/v1/chat/completions \
  --model MODEL_NAME \
  --expected admission-ok \
  --timeout 10
```

The command prints a JSON result and exits `0` on success. It exits `1` with a `FAIL:` message when the candidate returns an error, times out, omits the finish event or `[DONE]`, or returns different visible content. A rollout controller can use that exit status to keep customer traffic on the stable revision.

## Run the loopback tests

The tests use only the Python standard library and a local HTTP server. They cover a complete stream, an early EOF after the first content chunk, a mismatched answer, and a non-200 response.

```bash
python3 -m unittest discover \
  -s examples/frontend-validation/tests \
  -p 'test_*.py' \
  -v
```

See issue [#20136](https://github.com/ai-dynamo/dynamo/issues/20136) for the admission-check background and the broader rollout context.
