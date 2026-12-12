#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Runs one pytest stage of a shared-test.yml job, inside the job container.
# It replaces the former .github/actions/pytest-local composite action: loading
# that action made the runner download the whole repository for every job, and
# the k8s-novolume hook then copied it into the GPU pod file by file.
#
# Configured through the step environment. Never interpolate workflow
# expressions into this file (zizmor "template-injection").
#   Required: PYTEST_MARKS, CONTAINER_WORKSPACE, TEST_SUITE_NAME, TEST_TYPE,
#             PLATFORM_ARCH, PARALLEL_MODE (auto | none | 0 | <workers>),
#             JOB_CHECK_RUN_ID
#   Optional: ENABLE_COVERAGE=true, GPU_TESTS=true, VERIFY_GPU=false (skips the
#             MinIO and GPU checks), MAX_VRAM_GIB, PYTEST_DD_FLAKY_RETRY_ENABLED
#
# The distroless planner test image ships only the tools listed in
# container/Dockerfile.test, so stay on bash builtins and those tools.
set -euo pipefail

for var in PYTEST_MARKS CONTAINER_WORKSPACE TEST_SUITE_NAME TEST_TYPE \
  PLATFORM_ARCH PARALLEL_MODE JOB_CHECK_RUN_ID; do
  if [[ -z "${!var:-}" ]]; then
    echo "::error::pytest-local.sh: ${var} is not set"
    exit 1
  fi
done

# Read by tests/conftest.py for Allure labels.
export DYNAMO_TEST_PLATFORM="${PLATFORM_ARCH}"
export DYNAMO_TEST_TYPE="${TEST_TYPE}"
export DYNAMO_TEST_WORKFLOW="${GITHUB_WORKFLOW}"
export HF_XET_HIGH_PERFORMANCE=1

if [[ "${GPU_TESTS:-}" == "true" && "${VERIFY_GPU:-}" != "false" && "${PYTEST_MARKS}" != *"triton_qa"* ]]; then
  # Only GPU tests require MinIO (LoRA tests). Wait for the job service.
  echo "⏳ Waiting for MinIO to be ready..."
  for attempt in {1..30}; do
    curl -sf http://localhost:9000/minio/health/live > /dev/null 2>&1 && break
    if (( attempt == 30 )); then
      echo "❌ MinIO failed to start within 30s"
      exit 1
    fi
    sleep 1
  done
  echo "✅ MinIO is ready (attempt ${attempt})"

  # Verify GPU visibility before spending time on collection.
  python - <<'PY'
import sys
import torch
available = torch.cuda.is_available()
count = torch.cuda.device_count() if available else 0
name = torch.cuda.get_device_name(0) if available else "None"
print(f"Python version: {sys.version}")
print(f"Is CUDA available? {available}")
print(f"GPU count: {count}")
print(f"GPU Name: {name}")
if not available:
    sys.exit("GPU tests requested but torch.cuda.is_available() is False")
PY
fi

# TRT-LLM starts MPI ranks and several runtime processes per test.
# Higher slot counts can starve startup even when VRAM fits.
# xdist resolves `-n auto` from this variable before tests/conftest.py
# saves the result as the GPU scheduler slot count.
if [[ -n "${MAX_VRAM_GIB:-}" && "${TEST_SUITE_NAME}" == trtllm* ]]; then
  export PYTEST_XDIST_AUTO_NUM_WORKERS=2
  echo "📊 TRT-LLM GPU parallelism: capping at 2 concurrent tests"
fi

if [[ -n "${PYTEST_DD_FLAKY_RETRY_ENABLED:-}" ]]; then
  export DD_CIVISIBILITY_FLAKY_RETRY_ENABLED="${PYTEST_DD_FLAKY_RETRY_ENABLED}"
fi
echo "Datadog flaky retries enabled: ${DD_CIVISIBILITY_FLAKY_RETRY_ENABLED:-unset}"

# Artifacts go to the GitHub Actions checkout so the uploads in
# shared-test.yml can find them.
TEST_RESULTS_DIR="${GITHUB_WORKSPACE}/test-results"
mkdir -p "${TEST_RESULTS_DIR}/status"
chmod 777 "${TEST_RESULTS_DIR}"
echo "📁 Test results will be saved to: ${TEST_RESULTS_DIR}"

# Emptied up front so the file read at the end of the job can only have
# come from this run of this stage. Truncated rather than removed: the
# distroless planner test image ships no rm (see the tool list in
# container/Dockerfile.test), and an empty file is the better signal
# anyway - absent means the stage never started, empty means it started
# and was cut off before recording an exit code.
STATUS_FILE="${TEST_RESULTS_DIR}/status/${TEST_TYPE}.exitcode"
: > "${STATUS_FILE}"

# GPU runners mount /scratch (nvme-scratch emptyDir, NVMe-backed via
# instanceStorePolicy: RAID0). CPU/ARM runners have no /scratch mount.
WORK_DIR=/tmp
if [[ -d /scratch ]]; then
  WORK_DIR=/scratch
  echo "✅ NVMe scratch available"
fi

# Prefer the shared model cache at /models when this job container can
# write it; mkdir errors are expected on runners without that mount.
if mkdir -p /models 2>/dev/null && [[ -w /models ]]; then
  export HF_HOME=/models
  echo "✅ HF cache available at ${HF_HOME}"
else
  export HF_HOME="${WORK_DIR}/.cache/huggingface"
  mkdir -p "${HF_HOME}"
  echo "⚠️  HF cache '/models' unavailable or not writable; using ${HF_HOME}"
fi
echo "HF_HOME=${HF_HOME}" >> "${GITHUB_ENV}"

# HOME must stay at GITHUB_WORKSPACE: ARC, upload-artifact, and checkout require it.
# The ARC runner uid (1001) may have no /etc/passwd entry, causing the shell
# to set HOME=/ by default. Pin HOME to GITHUB_WORKSPACE so downstream code
# that reads HOME (git, getpass.getuser) gets a writable path.
export HOME="${GITHUB_WORKSPACE}"

# XDG cache (flashinfer JIT, torch compile) → NVMe when available
export XDG_CACHE_HOME="${WORK_DIR}/.cache"
mkdir -p "${XDG_CACHE_HOME}"
echo "XDG_CACHE_HOME=${XDG_CACHE_HOME}" >> "${GITHUB_ENV}"

if [[ ! -d "${CONTAINER_WORKSPACE}" ]]; then
  echo "❌ container_workspace '${CONTAINER_WORKSPACE}' not found inside container"
  exit 1
fi
echo "📦 Running pytest from container workspace: ${CONTAINER_WORKSPACE}"

case "${PARALLEL_MODE}" in
  auto)
    worker_args=(-n auto)
    echo "📊 Parallelization: auto (use all available cores)"
    ;;
  none | 0)
    worker_args=(-n 0)
    echo "📊 Parallelization: disabled (sequential execution)"
    ;;
  *)
    worker_args=(-n "${PARALLEL_MODE}")
    echo "📊 Parallelization: ${PARALLEL_MODE} workers"
    ;;
esac

USE_LOADSCOPE=true
if [[ -n "${MAX_VRAM_GIB:-}" ]]; then
  # The GPU-parallel orchestrator (tests/utils/pytest_parallel_gpu.py via
  # tests/conftest.py) consumes --max-vram-gib plus -n, disables xdist, and
  # runs tests as VRAM-aware subprocesses, so --dist=loadscope is omitted.
  worker_args+=("--max-vram-gib=${MAX_VRAM_GIB}")
  USE_LOADSCOPE=false
  echo "🧮 GPU-parallel mode: --max-vram-gib=${MAX_VRAM_GIB} (xdist replaced by VRAM-aware orchestrator)"
fi

JUNIT_FILE="${TEST_RESULTS_DIR}/pytest_test_report.xml"
common_args=(
  --continue-on-collection-errors -v --tb=short
  "--basetemp=${WORK_DIR}/pytest_temp"
  -o "cache_dir=${WORK_DIR}/.pytest_cache"
  "--alluredir=${TEST_RESULTS_DIR}/allure-results"
  --durations=10
)

if [[ "${ENABLE_COVERAGE:-}" == "true" ]]; then
  echo "📊 Coverage collection enabled"
  # Suffix the data file per stage: the job uploads test-results/ once
  # at the end, so stages must not overwrite each other. The nightly
  # merge globs `.coverage*` and combines whatever it finds.
  export COVERAGE_FILE="${TEST_RESULTS_DIR}/.coverage.${TEST_TYPE}"
  export PYTHONPATH="${CONTAINER_WORKSPACE}/components/src:${CONTAINER_WORKSPACE}/lib/bindings/python/src${PYTHONPATH:+:${PYTHONPATH}}"
fi

GOLDEN_TEST_PATH="components/src/dynamo/aisimulate/tests/dgd/e2e/test_cases.py"
RUN_GOLDEN_SEPARATELY=false
MAIN_MARKS="${PYTEST_MARKS}"
if [[ "${TEST_SUITE_NAME}" == "planner" && "${GPU_TESTS:-}" != "true" && -z "${MAX_VRAM_GIB:-}" && -f "${CONTAINER_WORKSPACE}/${GOLDEN_TEST_PATH}" ]]; then
  RUN_GOLDEN_SEPARATELY=true
  MAIN_MARKS="(${PYTEST_MARKS}) and not aisimulate_golden"
fi

pytest_args=(
  "${worker_args[@]}"
)
if [[ "${USE_LOADSCOPE}" == "true" ]]; then
  # Group stateful tests by module/class; only the stateless suite below uses load.
  pytest_args+=(--dist=loadscope)
fi
pytest_args+=(
  "${common_args[@]}"
  "--junitxml=${JUNIT_FILE}"
)
if [[ "${ENABLE_COVERAGE:-}" == "true" ]]; then
  pytest_args+=(--cov=components/src/dynamo --cov=lib/bindings/python/src/dynamo --cov-report=)
fi
pytest_args+=(-m "${MAIN_MARKS}")

echo "▶️ Executing (cwd=${CONTAINER_WORKSPACE}): python -m pytest ${pytest_args[*]}"
umask 0022
cd "${CONTAINER_WORKSPACE}"
# Record pytest's exit code rather than failing here, so results are still
# renamed and the status file is written.
TEST_EXIT_CODE=0
python -m pytest "${pytest_args[@]}" || TEST_EXIT_CODE=$?
echo "🧪 Tests completed with exit code: ${TEST_EXIT_CODE}"

GOLDEN_JUNIT_FILE=""
if [[ "${RUN_GOLDEN_SEPARATELY}" == "true" ]]; then
  GOLDEN_JUNIT_FILE="${TEST_RESULTS_DIR}/pytest_test_report_aisimulate_golden.xml"
  golden_args=(
    "${worker_args[@]}"
    --dist=load
    "${common_args[@]}"
    "--junitxml=${GOLDEN_JUNIT_FILE}"
  )
  if [[ "${ENABLE_COVERAGE:-}" == "true" ]]; then
    golden_args+=(--cov=components/src/dynamo --cov=lib/bindings/python/src/dynamo --cov-report= --cov-append)
  fi
  golden_args+=(-m "${PYTEST_MARKS}" "${GOLDEN_TEST_PATH}")
  echo "▶️ Executing independent AISimulate cases: python -m pytest ${golden_args[*]}"
  GOLDEN_EXIT_CODE=0
  python -m pytest "${golden_args[@]}" || GOLDEN_EXIT_CODE=$?
  echo "🧪 AISimulate cases completed with exit code: ${GOLDEN_EXIT_CODE}"
  if (( GOLDEN_EXIT_CODE != 0 )); then
    TEST_EXIT_CODE="${GOLDEN_EXIT_CODE}"
  fi
fi

rename_junit() {
  local source="$1"
  local suffix="$2"
  if [[ -f "${source}" ]]; then
    local name="pytest_test_report_${TEST_SUITE_NAME}_${TEST_TYPE}${suffix}_${PLATFORM_ARCH}_${GITHUB_RUN_ID}_${JOB_CHECK_RUN_ID}.xml"
    mv "${source}" "${TEST_RESULTS_DIR}/${name}"
    echo "📝 Renamed JUnit XML to: ${name}"
  else
    echo "⚠️  JUnit XML file not found at ${source} - test results may not be available for upload"
  fi
}

# Unique per-stage names let several stages and the separately scheduled
# stateless corpus share one test-results/ directory and one upload.
rename_junit "${JUNIT_FILE}" ""
if [[ -n "${GOLDEN_JUNIT_FILE}" ]]; then
  rename_junit "${GOLDEN_JUNIT_FILE}" "_aisimulate_golden"
fi

# Checked by "Verify test stages completed" in shared-test.yml, which
# cannot use the exit below or $GITHUB_ENV: a truncated script is still
# reported as a successful step and its $GITHUB_ENV writes are dropped.
# Keep this last - its absence is what proves the script was truncated.
echo "${TEST_EXIT_CODE}" > "${STATUS_FILE}"

exit "${TEST_EXIT_CODE}"
