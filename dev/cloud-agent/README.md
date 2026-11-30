# Cloud Agent development environment

Scripts here configure the Dynamo source tree for Cloud Agents (CPU-only VMs with no GPU).

## Install (`install.sh`)

Follows the [Building from Source](../../docs/fern/pages/developer-guide/advanced-customizations/building-from-source.md) path from the repository README:

- Ubuntu build dependencies (including `libstdc++-14-dev` for Clang-based C++ builds)
- Rust 1.96.1, `uv`, Python 3.12 venv
- `maturin develop` with CI wheel features (KV indexer, slot tracker, AISimulate, and related flags)
- Editable `ai-dynamo` and test requirements
- `etcd` and `nats-server` binaries on `PATH` for integration tests

Activate the venv before running Dynamo commands:

```bash
source .venv/bin/activate
```

## Start (`start.sh`)

Starts local **etcd** (2379) and **NATS** (4222) using `dev/nats-server.conf`, unless those ports are already in use.

## GPU-free end-to-end demo (file discovery)

Matches the [Mocker live simulation](https://docs.nvidia.com/dynamo/dev/cli/operations/simulation-with-dynosim/mocker-live-simulation) tutorial without Hugging Face downloads:

```bash
source .venv/bin/activate
MODEL=lib/llm/tests/data/sample-models/TinyLlama_v1.1

python3 -m dynamo.frontend --http-port 8000 --discovery-backend file &
python3 -m dynamo.mocker --model-path "$MODEL" --model-name TinyLlama_v1.1 --discovery-backend file &
curl -s localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"TinyLlama_v1.1","messages":[{"role":"user","content":"Hello!"}],"max_tokens":32}'
```

For real engine backends (vLLM/SGLang), use a GPU environment and the README container or PyPI quick start.