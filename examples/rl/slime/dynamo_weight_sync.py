# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Disk weight-sync hook for Slime with Dynamo-managed SGLang engines.

With ``--update-weight-transport disk``, Slime saves each policy version as a
Hugging Face checkpoint under ``--update-weight-disk-dir`` and asks every engine
to reload it from there. Pass this hook so the engines can read the files:

    --custom-update-weight-post-write-path dynamo_weight_sync.make_weights_readable

The hook is a workaround. Delete it, and the flag, once Slime writes weight
shards that other users can read.
"""

import os
import stat


def make_weights_readable(args, version_dir: str, rollout_engines) -> None:
    """Make one saved policy version readable by the SGLang engines.

    safetensors writes each shard to a temporary file created with mode 0600
    and then renames it, so a umask cannot widen the mode. The Slime image
    trains as root, and the Dynamo SGLang runtime runs as uid 1000, so without
    this hook the engines cannot open the shards: the reload fails with
    FileNotFoundError and the engine exits.

    Slime calls the hook on every trainer rank after the version is written and
    before the engines reload it. The hook sets ``version_dir`` and every
    directory under it to 0755 and every regular file to 0644. Other users of
    the shared volume may be able to create files in it, so the hook never
    follows a symbolic link: it changes modes through file descriptors, skips
    links and special files, and fails when ``version_dir`` is not a directory.
    ``args`` and ``rollout_engines`` are part of Slime's hook signature and are
    not used.
    """
    walked = False
    # fwalk does not follow symbolic links, and it yields a descriptor for each
    # directory it walks, so a link swapped in during the walk changes nothing.
    for _, _, files, dir_fd in os.fwalk(version_dir, onerror=_raise):
        walked = True
        os.fchmod(dir_fd, 0o755)
        for name in files:
            _make_file_readable(name, dir_fd)
    if not walked:
        raise NotADirectoryError(f"{version_dir} is not a directory")


def _make_file_readable(name: str, dir_fd: int) -> None:
    # Skip symbolic links and special files, such as FIFOs, without opening them.
    if not stat.S_ISREG(os.stat(name, dir_fd=dir_fd, follow_symlinks=False).st_mode):
        return
    # O_NOFOLLOW fails on a link swapped in after the check above.
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=dir_fd)
    try:
        if stat.S_ISREG(os.fstat(fd).st_mode):
            os.fchmod(fd, 0o644)
    finally:
        os.close(fd)


def _raise(error: OSError) -> None:
    raise error
