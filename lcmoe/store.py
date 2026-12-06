"""On-disk cache of compressed expert weights, read through a memory map.

Built once per (model, backend); later runs find the cache by fingerprint and
only map it. The compressed bytes then live in the OS page cache: shared
between processes, not counted as the process's own memory, and dropped by the
kernel under memory pressure (they are re-read from disk on the next access).

Layout of a cache directory:
  index.json   backend, parameters, source fingerprint, and per tensor the
               shape and the (offset, length) of every compressed piece
  data.bin     the compressed pieces, back to back

Backends:
  zstd   bytesplit + zstd, each stream cut into independent chunks. Decoded on
         CPU threads. Works on any machine.
  ans    nvCOMP ANS, 16-bit float mode, one blob per tensor. Encoded and
         decoded on a CUDA GPU only.
"""
from __future__ import annotations

import hashlib
import json
import mmap
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import zstandard

FORMAT_VERSION = 1
PARTS = ("gate_proj", "up_proj", "down_proj")
_tls = threading.local()


def expert_tensor_names(layer: int, expert: int) -> list[str]:
    return [f"model.layers.{layer}.mlp.experts.{expert}.{p}.weight" for p in PARTS]


def source_fingerprint(model_dir: Path) -> str:
    """Cheap identity of the source weights: shard names, sizes and mtimes."""
    h = hashlib.sha256()
    for shard in sorted(Path(model_dir).glob("*.safetensors")):
        st = shard.stat()
        h.update(f"{shard.name}:{st.st_size}:{st.st_mtime_ns};".encode())
    return h.hexdigest()[:16]


def default_params(backend: str) -> dict:
    return {"zstd": {"level": 19, "chunk_kib": 256},
            "ans": {"chunk_kib": 64, "compaction": 1}}[backend]


def cache_dir_for(root: Path, model_dir: Path, backend: str, params: dict) -> Path:
    tag = "-".join(f"{k}{v}" for k, v in sorted(params.items()))
    return Path(root) / f"{Path(model_dir).name}.{source_fingerprint(model_dir)}.{backend}.{tag}"


def _ans_codec(params):
    from nvidia import nvcomp
    return nvcomp.Codec(algorithm="ANS", data_type="<f2", uncomp_chunk_size=params["chunk_kib"] * 1024,
                        enable_compaction=params["compaction"])


def build(model_dir: Path, out_dir: Path, backend: str, params: dict, names: list[str] | None = None,
          threads: int | None = None, log=print) -> dict:
    """Compress expert tensors into out_dir. Returns the index. Skips work if a matching cache exists."""
    import torch
    from safetensors import safe_open
    out_dir = Path(out_dir)
    fp = source_fingerprint(model_dir)
    index_path = out_dir / "index.json"
    shard_of = {}
    for shard in sorted(Path(model_dir).glob("*.safetensors")):
        with safe_open(shard, "pt") as f:
            shard_of.update({k: shard for k in f.keys() if ".mlp.experts." in k})
    names = sorted(shard_of) if names is None else names
    if index_path.exists():
        idx = json.loads(index_path.read_text())
        if (idx.get("version"), idx.get("backend"), idx.get("params"), idx.get("source")) == \
                (FORMAT_VERSION, backend, params, fp) and set(names) <= set(idx["tensors"]):
            log(f"[store] cache hit: {out_dir}")
            return idx
    out_dir.mkdir(parents=True, exist_ok=True)
    tensors, offset, raw, t0 = {}, 0, 0, time.time()
    handles = {}
    if backend == "ans":
        import cupy as cp
        from nvidia import nvcomp
        codec = _ans_codec(params)
    pool = ThreadPoolExecutor(threads or os.cpu_count())
    with open(out_dir / "data.bin.tmp", "wb") as out:
        for i, name in enumerate(names):
            shard = shard_of[name]
            if shard not in handles:
                handles[shard] = safe_open(shard, "pt")
            t = handles[shard].get_tensor(name)
            assert t.dtype == torch.bfloat16, name
            u16 = t.contiguous().view(torch.int16).numpy().view(np.uint16).reshape(-1)
            raw += u16.nbytes
            if backend == "zstd":
                b = u16.view(np.uint8).reshape(-1, 2)
                hi, lo = np.ascontiguousarray(b[:, 1]), np.ascontiguousarray(b[:, 0])
                step = params["chunk_kib"] * 1024
                bounds = [(s, min(s + step, u16.size)) for s in range(0, u16.size, step)]

                def comp(a):
                    return zstandard.ZstdCompressor(level=params["level"]).compress(memoryview(a))
                blobs = list(pool.map(comp, [s[a:z] for a, z in bounds for s in (hi, lo)]))
                pieces = []
                for j, (a, z) in enumerate(bounds):
                    bh, bl = blobs[2 * j], blobs[2 * j + 1]
                    pieces.append([offset, len(bh), len(bl), z - a])
                    out.write(bh); out.write(bl)
                    offset += len(bh) + len(bl)
            else:
                enc = codec.encode(nvcomp.as_array(cp.asarray(u16).view(cp.uint8)))
                blob = cp.asnumpy(cp.asarray(enc).view(cp.uint8)).tobytes()
                pieces = [[offset, len(blob)]]
                out.write(blob)
                offset += len(blob)
            tensors[name] = {"shape": list(t.shape), "pieces": pieces}
            if i % 256 == 0 or i == len(names) - 1:
                log(f"[store] {backend}: {i + 1}/{len(names)} tensors, {raw / 1e9:.2f} GB -> "
                    f"{offset / 1e9:.2f} GB, {time.time() - t0:.0f}s")
    pool.shutdown()
    idx = {"version": FORMAT_VERSION, "backend": backend, "params": params, "source": fp,
           "model": Path(model_dir).name, "raw_bytes": raw, "compressed_bytes": offset,
           "build_seconds": round(time.time() - t0, 1), "tensors": tensors}
    os.replace(out_dir / "data.bin.tmp", out_dir / "data.bin")
    index_path.write_text(json.dumps(idx))
    return idx


def _scratch(n: int):
    if getattr(_tls, "n", 0) < n:
        _tls.d = zstandard.ZstdDecompressor()
        _tls.a, _tls.b, _tls.n = np.empty(n, np.uint8), np.empty(n, np.uint8), n
    return _tls.d, _tls.a[:n], _tls.b[:n]


def _into(d, blob, buf):
    mv, got = memoryview(buf), 0
    with d.stream_reader(blob) as r:
        while got < len(mv):
            k = r.readinto(mv[got:])
            if not k:
                raise ValueError("short zstd frame")
            got += k


def _zstd_job(job):
    mm, off, len_hi, len_lo, n, out = job
    d, hi, lo = _scratch(n)
    _into(d, mm[off:off + len_hi], hi)
    _into(d, mm[off + len_hi:off + len_hi + len_lo], lo)
    o = out.view(np.uint8).reshape(-1, 2)
    o[:, 1] = hi
    o[:, 0] = lo


class ExpertStore:
    """Read side: memory-maps data.bin; nothing is read from disk until a tensor is asked for."""

    def __init__(self, cache_dir: Path, threads: int = 8):
        self.dir = Path(cache_dir)
        self.index = json.loads((self.dir / "index.json").read_text())
        self.backend, self.params = self.index["backend"], self.index["params"]
        self.tensors = self.index["tensors"]
        self._f = open(self.dir / "data.bin", "rb")
        self.mm = memoryview(mmap.mmap(self._f.fileno(), 0, access=mmap.ACCESS_READ))
        self.pool = ThreadPoolExecutor(threads) if threads > 1 else None
        self._codec = None

    def n_values(self, name: str) -> int:
        return int(np.prod(self.tensors[name]["shape"]))

    def compressed_size(self, names: list[str]) -> int:
        return sum(sum(p[1:3]) if self.backend == "zstd" else p[1]
                   for n in names for p in self.tensors[n]["pieces"])

    # ---- zstd backend: decode on CPU threads into a caller-provided uint16 array
    def decode_into(self, names: list[str], outs: list[np.ndarray]) -> None:
        assert self.backend == "zstd"
        jobs = []
        for name, out in zip(names, outs):
            pos = 0
            for off, len_hi, len_lo, n in self.tensors[name]["pieces"]:
                jobs.append((self.mm, off, len_hi, len_lo, n, out[pos:pos + n]))
                pos += n
        if self.pool is None:
            for j in jobs:
                _zstd_job(j)
        else:
            list(self.pool.map(_zstd_job, jobs))

    # ---- ans backend: raw compressed bytes (a view of the page cache) for a GPU decoder
    def blob(self, name: str) -> memoryview:
        assert self.backend == "ans"
        off, n = self.tensors[name]["pieces"][0]
        return self.mm[off:off + n]

    def ans_codec(self):
        if self._codec is None:
            self._codec = _ans_codec(self.params)
        return self._codec

    def close(self):
        if self.pool:
            self.pool.shutdown()
        self.mm.release()
        self._f.close()


def evict(path: Path) -> None:
    """Ask the kernel to drop a file's pages from the page cache (no root needed for clean, unmapped pages)."""
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def cached_fraction(path: Path) -> float | None:
    """Fraction of a file currently in the page cache, via util-linux fincore; None if unavailable."""
    import subprocess
    try:
        out = subprocess.check_output(["fincore", "--bytes", "--noheadings", "--output", "RES,SIZE", str(path)],
                                      text=True, stderr=subprocess.DEVNULL).split()
        return int(out[0]) / max(int(out[1]), 1)
    except Exception:
        return None
