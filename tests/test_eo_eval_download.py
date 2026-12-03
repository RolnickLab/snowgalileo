"""The url-mode cube download never leaves a truncated cube behind."""

from __future__ import annotations

import io
from pathlib import Path

import pytest

from snow_galileo.data.earthengine.eo_eval import _write_atomically

_CUBE_NAME = "PR_20260215_46.09_6.92.tif_EPSG:2056.tif"


class _InterruptedStream(io.RawIOBase):
    """Yields some bytes, then fails like a dropped connection."""

    def __init__(self) -> None:
        self._sent = False

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: bytearray) -> int:  # type: ignore[override]
        if self._sent:
            raise ConnectionError("connection dropped")
        self._sent = True
        buffer[:4] = b"II*\x00"
        return 4


def test_complete_download_lands_under_final_name(tmp_path: Path) -> None:
    local_path = tmp_path / _CUBE_NAME

    _write_atomically(stream=io.BytesIO(b"cube bytes"), local_path=local_path)

    assert local_path.read_bytes() == b"cube bytes"
    assert [p.name for p in tmp_path.iterdir()] == [_CUBE_NAME]


def test_interrupted_download_leaves_nothing_a_rerun_would_skip(tmp_path: Path) -> None:
    local_path = tmp_path / _CUBE_NAME

    with pytest.raises(ConnectionError):
        _write_atomically(stream=_InterruptedStream(), local_path=local_path)

    # The exporter treats any "*.tif*" in the folder as done; nothing may be left there.
    assert list(tmp_path.glob("*.tif*")) == []
    assert list(tmp_path.iterdir()) == []
