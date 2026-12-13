"""Lossless PNG export with parallel compression for large RGB images."""

from __future__ import annotations

import os
import struct
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import BinaryIO

import numpy as np
from PIL import Image

_SLAB_BYTES = 2 << 20
_MAX_WORKERS = 8
_ADLER_BASE = 65521
_LEVEL = 6
_ZLIB_HEADER = b"\x78\x9c"  # zlib wrapper for a 32 KiB window at level 6


def _write_chunk(handle: BinaryIO, tag: bytes, data: bytes) -> None:
    handle.write(struct.pack(">I", len(data)))
    handle.write(tag)
    handle.write(data)
    handle.write(struct.pack(">I", zlib.crc32(data, zlib.crc32(tag))))


def _combine_adler32(previous: int, current: int, size: int) -> int:
    """Combine the Adler-32 checksums of two consecutive scanline ranges."""
    previous_low = previous & 0xFFFF
    low = (previous_low + (current & 0xFFFF) - 1) % _ADLER_BASE
    high = ((previous >> 16) + (current >> 16) + (previous_low - 1) * size) % _ADLER_BASE
    return (high << 16) | low


def _write_rgb(handle: BinaryIO, image: Image.Image) -> None:
    width, height = image.size
    row_bytes = width * 3
    rows = np.asarray(image).reshape(height, row_bytes)
    rows_per_slab = max(1, _SLAB_BYTES // (row_bytes + 1))
    starts = range(0, height, rows_per_slab)

    def compress(start: int) -> tuple[bytes, int, int]:
        slab = rows[start : start + rows_per_slab]
        scanlines = np.empty((len(slab), row_bytes + 1), dtype=np.uint8)
        scanlines[:, 0] = 2  # PNG Up filter, including the row before this slab
        np.subtract(slab[0], rows[start - 1] if start else 0, out=scanlines[0, 1:])
        np.subtract(slab[1:], slab[:-1], out=scanlines[1:, 1:])
        data = scanlines.tobytes()
        compressor = zlib.compressobj(_LEVEL, zlib.DEFLATED, -zlib.MAX_WBITS)
        block = compressor.compress(data) + compressor.flush(zlib.Z_SYNC_FLUSH)
        return block, zlib.adler32(data), len(data)

    handle.write(b"\x89PNG\r\n\x1a\n")
    _write_chunk(handle, b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
    _write_chunk(handle, b"IDAT", _ZLIB_HEADER)

    # Sync-flushed raw blocks concatenate into one zlib stream. Only the tail
    # carries the final bit and the checksum of the complete filtered image.
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    checksum = 1
    with ThreadPoolExecutor(max_workers=min(_MAX_WORKERS, cpus, len(starts))) as pool:
        for block, adler, size in pool.map(compress, starts):
            _write_chunk(handle, b"IDAT", block)
            checksum = _combine_adler32(checksum, adler, size)
    tail = zlib.compressobj(_LEVEL, zlib.DEFLATED, -zlib.MAX_WBITS).flush(zlib.Z_FINISH)
    _write_chunk(handle, b"IDAT", tail + struct.pack(">I", checksum))
    _write_chunk(handle, b"IEND", b"")


def save_png(image: Image.Image, path: Path) -> None:
    """Save a lossless PNG, keeping Pillow for small images and other image modes."""
    with TemporaryDirectory(dir=path.parent) as directory:
        temp = Path(directory) / path.name
        if (
            image.mode != "RGB"
            or image.width * image.height * 3 <= _SLAB_BYTES
            or image.info.get("icc_profile")
            or image.info.get("transparency") is not None
        ):
            image.save(temp, format="PNG")
        else:
            with temp.open("wb") as handle:
                _write_rgb(handle, image)
        temp.replace(path)
