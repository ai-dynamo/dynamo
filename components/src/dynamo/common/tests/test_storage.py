# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for dynamo.common.storage module."""

from unittest.mock import MagicMock, patch

import pytest

from dynamo.common.storage import get_fs, get_media_url, upload_to_fs

pytestmark = [
    pytest.mark.unit,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
]


class TestGetFs:
    """Tests for get_fs() filesystem initialization."""

    @pytest.mark.parametrize("use_file_scheme", [True, False])
    def test_local_file_url(self, tmp_path, use_file_scheme):
        """file:// and bare paths return DirFileSystem with file protocol and auto_mkdir."""
        media_dir = tmp_path / "test_media"
        fs_url = f"file://{media_dir}" if use_file_scheme else str(media_dir)
        fs = get_fs(fs_url)
        assert fs.path == str(media_dir)
        assert fs.fs.auto_mkdir is True
        protocol = fs.fs.protocol
        if isinstance(protocol, (list, tuple)):
            protocol = protocol[0]
        assert protocol == "file"

    @pytest.mark.parametrize(
        ("fs_url", "expected_protocol", "expected_path"),
        [
            ("s3://my-bucket/prefix", "s3", "my-bucket/prefix"),
            ("gs://my-gcs-bucket/data", "gs", "my-gcs-bucket/data"),
        ],
    )
    def test_remote_url_protocol(self, fs_url, expected_protocol, expected_path):
        """Remote URLs extract the scheme as fsspec protocol and bucket/prefix path."""
        with (
            patch("dynamo.common.storage.fsspec.filesystem") as mock_fsspec,
            patch("dynamo.common.storage.DirFileSystem") as mock_dirfs,
        ):
            mock_inner_fs = MagicMock(protocol=expected_protocol)
            mock_fsspec.return_value = mock_inner_fs
            get_fs(fs_url)
            mock_fsspec.assert_called_once_with(expected_protocol)
            mock_dirfs.assert_called_once_with(fs=mock_inner_fs, path=expected_path)


class TestGetMediaUrl:
    """Tests for get_media_url() URL construction."""

    def _make_fs(self, protocol="file", path="/tmp/media"):  # noqa: S108
        """Create a mock DirFileSystem."""
        fs = MagicMock()
        fs.fs.protocol = protocol
        fs.path = path
        return fs

    @pytest.mark.parametrize(
        ("protocol", "fs_path", "storage_path", "base_url", "expected"),
        [
            (
                "file",
                "/tmp/media",  # noqa: S108
                "videos/req-123.mp4",
                "https://cdn.example.com/media",
                "https://cdn.example.com/media/videos/req-123.mp4",
            ),
            (
                "file",
                "/tmp/media",  # noqa: S108
                "images/test.png",
                "https://cdn.example.com/",
                "https://cdn.example.com/images/test.png",
            ),
            (
                "file",
                "/tmp/dynamo_media",  # noqa: S108
                "videos/req-123.mp4",
                None,
                "file:///tmp/dynamo_media/videos/req-123.mp4",
            ),
            (
                "s3",
                "my-bucket/prefix",
                "images/img.png",
                None,
                "s3://my-bucket/prefix/images/img.png",
            ),
            (
                ("s3", "s3a"),
                "my-bucket",
                "file.mp4",
                None,
                "s3://my-bucket/file.mp4",
            ),
            (
                ["gs", "gcs"],
                "my-gcs-bucket",
                "file.mp4",
                None,
                "gs://my-gcs-bucket/file.mp4",
            ),
            (
                "file",
                "/tmp/media",  # noqa: S108
                "test.png",
                "",
                "file:///tmp/media/test.png",
            ),
        ],
    )
    def test_get_media_url(self, protocol, fs_path, storage_path, base_url, expected):
        fs = self._make_fs(protocol=protocol, path=fs_path)
        assert get_media_url(fs, storage_path, base_url=base_url) == expected


class TestUploadToFs:
    """Tests for upload_to_fs() async upload + URL construction."""

    def _make_fs(self, protocol="file", path="/tmp/media"):  # noqa: S108
        """Create a mock DirFileSystem."""
        fs = MagicMock()
        fs.fs.protocol = protocol
        fs.path = path
        fs.pipe = MagicMock()
        return fs

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("protocol", "fs_path", "storage_path", "data", "base_url", "expected_url"),
        [
            (
                "file",
                "/tmp/media",  # noqa: S108
                "images/test.png",
                b"test image bytes",
                None,
                "file:///tmp/media/images/test.png",
            ),
            (
                "file",
                "/tmp/media",  # noqa: S108
                "videos/req-123.mp4",
                b"video",
                "https://cdn.example.com",
                "https://cdn.example.com/videos/req-123.mp4",
            ),
            (
                "s3",
                "my-bucket/prefix",
                "images/img.png",
                b"image",
                None,
                "s3://my-bucket/prefix/images/img.png",
            ),
        ],
    )
    async def test_upload_to_fs(
        self, protocol, fs_path, storage_path, data, base_url, expected_url
    ):
        fs = self._make_fs(protocol=protocol, path=fs_path)
        url = await upload_to_fs(fs, storage_path, data, base_url=base_url)
        fs.pipe.assert_called_once_with(storage_path, data)
        assert url == expected_url
