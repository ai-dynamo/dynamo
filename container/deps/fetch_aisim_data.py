# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compose the op-latency tables that the installed AISim pins, and copy them into the image.

Usage: python fetch_aisim_data.py <download cache> <image data root>

AISim downloads the pinned dataset into the download cache and composes the
tables there. The image build passes a BuildKit cache mount, so a builder that
already holds the dataset downloads nothing. Only the composed tables go into
the image: when they exist, default_systems_path() returns them without
reading the downloaded files.
"""

import os
import shutil
import sys
import time
from pathlib import Path

ATTEMPTS = 3
# Hugging Face counts rate limits over 5-minute windows. A pause of half a
# window lets a rate-limited download continue. A new attempt fetches only
# the files that are not in the cache yet.
PAUSE_SECONDS = 150


def main() -> None:
    cache, image_root = Path(sys.argv[1]), Path(sys.argv[2])
    os.environ["AISIM_DATA_CACHE"] = str(cache)
    # Keep the cache files of huggingface_hub in the download cache, out of the image.
    os.environ["HF_HOME"] = str(cache / "huggingface")
    from aisim_core.data.default_systems import default_systems_path
    from aisim_core.data.ensure import MissingDataError
    from aisim_core.data.systems import PACKAGED_SYSTEMS_DIR

    # AISim names the composed tables after the size and st_mtime_ns of its
    # packaged spec files. Image layers keep whole seconds only, so a container
    # sees other times than this build step and would compose the tables again.
    # Drop the fractions here, so that both see the same name.
    for path in PACKAGED_SYSTEMS_DIR.rglob("*"):
        if path.is_file():
            st = path.stat()
            whole_seconds = st.st_mtime_ns // 1_000_000_000 * 1_000_000_000
            if whole_seconds != st.st_mtime_ns:
                os.utime(path, ns=(st.st_atime_ns, whole_seconds))

    start = time.monotonic()
    for attempt in range(1, ATTEMPTS + 1):
        try:
            composed = Path(default_systems_path())
            break
        except MissingDataError as exc:
            elapsed = time.monotonic() - start
            print(
                f"AISim data: attempt {attempt} of {ATTEMPTS} failed after {elapsed:.0f} s: {str(exc)[:500]}",
                flush=True,
            )
            if attempt == ATTEMPTS:
                raise
            time.sleep(PAUSE_SECONDS)
    print(
        f"AISim data: {composed.name} ready after {time.monotonic() - start:.0f} s",
        flush=True,
    )
    shutil.copytree(composed, image_root / "systems" / composed.name)
    # The name changes with each base image, so remove the copy from the cache
    # mount. The downloaded dataset stays there for the next build.
    shutil.rmtree(composed)


if __name__ == "__main__":
    main()
