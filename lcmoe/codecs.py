"""Lossless codecs for BF16 weight tensors (viewed as little-endian uint16).

BF16 bit layout, MSB first: 1 sign | 8 exponent | 7 mantissa.
As two little-endian bytes: hi = sign + exponent[7:1], lo = exponent[0] + mantissa.

Transforms (applied before a general-purpose byte compressor):
  raw         bytes as stored
  bytesplit   two streams: all hi bytes, all lo bytes
  fieldsplit  two streams: exponent byte, (sign<<7 | mantissa) byte  (DFloat11 layout)

Every codec is bit-exact: decompress(compress(x)) == x.
"""
from __future__ import annotations

import heapq

import lz4.block
import numpy as np
import zstandard


# ---- byte compressors -------------------------------------------------------
class Zstd:
    def __init__(self, level: int):
        self.name = f"zstd-{level}"
        self._c = zstandard.ZstdCompressor(level=level)
        self._d = zstandard.ZstdDecompressor()

    def compress(self, b) -> bytes:
        return self._c.compress(b)

    def decompress(self, b, n: int) -> bytes:
        return self._d.decompress(b, max_output_size=n)


class Lz4:
    name = "lz4"

    def compress(self, b) -> bytes:
        return lz4.block.compress(b, store_size=False)

    def decompress(self, b, n: int) -> bytes:
        return lz4.block.decompress(b, uncompressed_size=n)


# ---- transforms on uint16 arrays --------------------------------------------
def split_raw(u16: np.ndarray) -> list[np.ndarray]:
    return [u16.view(np.uint8)]


def merge_raw(streams: list[np.ndarray]) -> np.ndarray:
    return streams[0].view(np.uint16)


def split_bytes(u16: np.ndarray) -> list[np.ndarray]:
    b = u16.view(np.uint8).reshape(-1, 2)
    return [np.ascontiguousarray(b[:, 1]), np.ascontiguousarray(b[:, 0])]  # hi, lo


def merge_bytes(streams: list[np.ndarray]) -> np.ndarray:
    out = np.empty((streams[0].size, 2), dtype=np.uint8)
    out[:, 1] = streams[0]
    out[:, 0] = streams[1]
    return out.reshape(-1).view(np.uint16)


def split_fields(u16: np.ndarray) -> list[np.ndarray]:
    exp = (u16 >> 7).astype(np.uint8)                       # low 8 bits = exponent
    sm = (((u16 >> 8) & 0x80) | (u16 & 0x7F)).astype(np.uint8)
    return [exp, sm]


def merge_fields(streams: list[np.ndarray]) -> np.ndarray:
    exp, sm = streams
    out = exp.astype(np.uint16) << 7
    out |= (sm & 0x80).astype(np.uint16) << 8
    out |= sm & 0x7F
    return out


TRANSFORMS = {
    "raw": (split_raw, merge_raw),
    "bytesplit": (split_bytes, merge_bytes),
    "fieldsplit": (split_fields, merge_fields),
}


class TensorCodec:
    """transform + byte compressor, operating on flat uint16 arrays."""

    def __init__(self, transform: str, comp):
        self.split, self.merge = TRANSFORMS[transform]
        self.comp = comp
        self.name = comp.name if transform == "raw" else f"{transform}+{comp.name}"

    def compress(self, u16: np.ndarray) -> list[bytes]:
        return [self.comp.compress(memoryview(s)) for s in self.split(u16)]

    def decompress(self, blobs: list[bytes], n_values: int) -> np.ndarray:
        n_stream = n_values * 2 // len(blobs)
        streams = [np.frombuffer(self.comp.decompress(b, n_stream), dtype=np.uint8)
                   for b in blobs]
        return self.merge(streams)


def bf16_codecs() -> list[TensorCodec]:
    out = []
    for t in ("raw", "bytesplit", "fieldsplit"):
        for c in (Lz4(), Zstd(3), Zstd(19)):
            out.append(TensorCodec(t, c))
    return out


# ---- entropy / Huffman accounting -------------------------------------------
def entropy_bits(counts: np.ndarray) -> float:
    """Shannon entropy (bits/symbol) of a histogram."""
    c = counts[counts > 0].astype(np.float64)
    p = c / c.sum()
    return float(-(p * np.log2(p)).sum())


def huffman_bits(counts: np.ndarray) -> int:
    """Exact total bits of an optimal Huffman code for this histogram."""
    heap = [int(c) for c in counts if c > 0]
    if len(heap) == 1:
        return heap[0]
    heapq.heapify(heap)
    total = 0
    while len(heap) > 1:
        a, b = heapq.heappop(heap), heapq.heappop(heap)
        total += a + b
        heapq.heappush(heap, a + b)
    return total


def field_hists(joint: np.ndarray) -> dict[str, np.ndarray]:
    """Marginal histograms of sign / exponent / mantissa from a 65536-bin joint."""
    j = joint.reshape(2, 256, 128)  # [sign, exponent, mantissa]
    return {"sign": j.sum((1, 2)), "exponent": j.sum((0, 2)), "mantissa": j.sum((0, 1)),
            "hi_byte": joint.reshape(256, 256).sum(1), "lo_byte": joint.reshape(256, 256).sum(0)}
