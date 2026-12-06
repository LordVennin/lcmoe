"""Shared helpers: seeding, environment capture, result writing."""
from __future__ import annotations

import datetime as _dt
import importlib.metadata as _md
import json
import os
import platform
import random
import shutil
import subprocess
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
RESULTS = REPO / "results"
DEFAULT_MODEL_DIR = REPO / "models" / "OLMoE-1B-7B-0924"
SEED = 0

_LIBS = ["numpy", "torch", "transformers", "safetensors", "zstandard", "lz4",
         "pandas", "matplotlib", "psutil", "dfloat11",
         "cupy-cuda13x", "nvidia-nvcomp-cu13", "bitsandbytes", "accelerate"]


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def _cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def _git_commit() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO,
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return None


def env_info(seed: int = SEED) -> dict:
    """Hardware + library versions, recorded in every results file."""
    import psutil
    info = {
        "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "seed": seed,
        "git_commit": _git_commit(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu_model": _cpu_model(),
        "cpu_cores": os.cpu_count(),
        "ram_gb": round(psutil.virtual_memory().total / 2**30, 1),
        "disk_free_gb": round(shutil.disk_usage(REPO).free / 2**30, 1),
        "gpu": None,
        "libs": {},
    }
    for lib in _LIBS:
        try:
            info["libs"][lib] = _md.version(lib)
        except _md.PackageNotFoundError:
            info["libs"][lib] = None
    try:
        import torch
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            info["gpu"] = {"name": p.name, "vram_gb": round(p.total_memory / 2**30, 1),
                           "cuda": torch.version.cuda}
    except ImportError:
        pass
    return info


def write_json(name: str, payload: dict, seed: int = SEED) -> Path:
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / name
    path.write_text(json.dumps({"env": env_info(seed), **payload}, indent=2))
    return path


def write_csv(name: str, df, seed: int = SEED) -> Path:
    """CSV with the environment recorded as a leading '#' comment line."""
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / name
    with path.open("w") as f:
        f.write("# env: " + json.dumps(env_info(seed)) + "\n")
        df.to_csv(f, index=False)
    return path
