"""Chunked (resumable-friendly) upload staging for large videos.

A single multipart POST to /api/analyze has to survive one HTTP request. Cloud
tunnels cut long requests, so a 125 MB phone video never arrives. This module
stages the file in fixed-size chunks, each its own short request, and only hands
the assembled file to the existing validation path once every chunk is present.

Chunks are stored as separate part files, so a retried chunk simply overwrites
its own part and the assembly order never depends on arrival order.
"""
from __future__ import annotations

import shutil
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional


class ChunkUploadError(RuntimeError):
    """Raised for an unknown, expired, oversized or out-of-order upload."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass
class ChunkUpload:
    upload_id: str
    filename: str
    expected_bytes: int
    target_class: str
    params: Dict[str, object]
    chunk_size: int
    created_at: float = field(default_factory=time.time)
    received_bytes: int = 0
    received: Dict[int, int] = field(default_factory=dict)  # index -> byte count
    dir_path: Optional[Path] = None

    @property
    def total_chunks(self) -> int:
        if self.expected_bytes <= 0:
            return 0
        return (self.expected_bytes + self.chunk_size - 1) // self.chunk_size

    def is_complete(self) -> bool:
        return len(self.received) == self.total_chunks and self.received_bytes == self.expected_bytes

    def next_missing(self) -> Optional[int]:
        for index in range(self.total_chunks):
            if index not in self.received:
                return index
        return None

    def to_public(self) -> Dict[str, object]:
        return {
            "upload_id": self.upload_id,
            "chunk_size": self.chunk_size,
            "total_chunks": self.total_chunks,
            "received_chunks": sorted(self.received),
            "received_bytes": self.received_bytes,
            "next_missing": self.next_missing(),
            "complete": self.is_complete(),
        }


class ChunkStore:
    """In-memory registry with on-disk parts, scoped to one API process."""

    def __init__(self, root: Path, chunk_size: int, ttl_sec: int = 6 * 3600, max_items: int = 8) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.chunk_size = int(chunk_size)
        self.ttl_sec = int(ttl_sec)
        self.max_items = int(max_items)
        self._items: Dict[str, ChunkUpload] = {}

    # -- housekeeping -------------------------------------------------
    def _sweep(self) -> None:
        now = time.time()
        for upload_id in list(self._items):
            item = self._items[upload_id]
            if now - item.created_at > self.ttl_sec:
                self.discard(upload_id)
        while len(self._items) >= self.max_items:
            oldest = min(self._items.values(), key=lambda i: i.created_at)
            self.discard(oldest.upload_id)

    # -- lifecycle ----------------------------------------------------
    def create(self, filename: str, expected_bytes: int, target_class: str,
               params: Dict[str, object]) -> ChunkUpload:
        if expected_bytes <= 0:
            raise ChunkUploadError("invalid_size", "The declared file size must be greater than zero.")
        self._sweep()
        upload_id = uuid.uuid4().hex[:16]
        dir_path = (self.root / upload_id).resolve()
        if not str(dir_path).startswith(str(self.root.resolve())):
            raise ChunkUploadError("unsafe_path", "Unsafe upload path.")
        dir_path.mkdir(parents=True, exist_ok=True)
        item = ChunkUpload(
            upload_id=upload_id,
            filename=filename,
            expected_bytes=int(expected_bytes),
            target_class=target_class,
            params=dict(params),
            chunk_size=self.chunk_size,
            dir_path=dir_path,
        )
        self._items[upload_id] = item
        return item

    def get(self, upload_id: str) -> ChunkUpload:
        item = self._items.get(upload_id)
        if item is None:
            raise ChunkUploadError("unknown_upload", "Unknown or expired upload. Start the upload again.")
        return item

    def put_chunk(self, upload_id: str, index: int, data: bytes) -> ChunkUpload:
        item = self.get(upload_id)
        if index < 0 or index >= item.total_chunks:
            raise ChunkUploadError("bad_index", f"Chunk index {index} is outside 0..{item.total_chunks - 1}.")
        part = item.dir_path / f"part_{index:05d}.bin"
        previous = item.received.get(index, 0)
        part.write_bytes(data)
        item.received[index] = len(data)
        item.received_bytes += len(data) - previous
        if item.received_bytes > item.expected_bytes:
            self.discard(upload_id)
            raise ChunkUploadError("size_mismatch", "Uploaded bytes exceed the declared file size.")
        return item

    def assemble(self, upload_id: str) -> Path:
        item = self.get(upload_id)
        missing = item.next_missing()
        if missing is not None:
            raise ChunkUploadError("incomplete", f"Chunk {missing} has not arrived yet.")
        assembled = item.dir_path / "assembled.bin"
        with assembled.open("wb") as out:
            for index in range(item.total_chunks):
                out.write((item.dir_path / f"part_{index:05d}.bin").read_bytes())
        size = assembled.stat().st_size
        if size != item.expected_bytes:
            raise ChunkUploadError("size_mismatch", f"Assembled {size} bytes but {item.expected_bytes} were declared.")
        return assembled

    def discard(self, upload_id: str) -> None:
        item = self._items.pop(upload_id, None)
        if item is not None and item.dir_path is not None:
            shutil.rmtree(item.dir_path, ignore_errors=True)
