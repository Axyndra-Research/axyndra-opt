"""Cross-platform NVRTC + CUDA Driver API loader (Windows x86_64, Linux x86_64, Linux aarch64/SBSA)."""

from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path

import torch


def load_cuda_and_nvrtc() -> tuple[ctypes.CDLL, ctypes.CDLL]:
    """Load `(cuda_driver_lib, nvrtc_lib)` cleanly on Windows or Linux without requiring `nvcc`."""
    override = os.environ.get("NVRTC_PATH", "").strip()

    if sys.platform == "win32":
        cuda = ctypes.CDLL("nvcuda.dll")
        candidates: list[str] = []
        if override:
            candidates.append(override)
        # Prefer PyTorch / nvidia-cuda-nvrtc bundled DLLs first, then CUDA Toolkit installations
        t_dir = Path(torch.__file__).resolve().parent
        for root in (t_dir / "lib", t_dir.parent / "nvidia"):
            if root.exists():
                for hit in sorted(root.rglob("nvrtc64_*.dll"), reverse=True):
                    candidates.append(str(hit))
        cuda_root = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA")
        if cuda_root.exists():
            for ver_dir in sorted(cuda_root.glob("v*"), reverse=True):
                for sub in ("bin/x64", "bin"):
                    d = ver_dir / sub
                    if d.exists():
                        for hit in sorted(d.glob("nvrtc64_*.dll"), reverse=True):
                            candidates.append(str(hit))
        candidates.extend(["nvrtc64_130_0.dll", "nvrtc64_120_0.dll", "nvrtc64_112_0.dll"])
    else:
        cuda = None
        for cname in (
            "libcuda.so.1",
            "libcuda.so",
            "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
            "/usr/lib/aarch64-linux-gnu/libcuda.so.1",
        ):
            try:
                cuda = ctypes.CDLL(cname)
                break
            except OSError:
                continue
        if cuda is None:
            raise RuntimeError("Could not load CUDA driver library (libcuda.so.1).")

        candidates = []
        if override:
            candidates.append(override)
        # 1. PyTorch & nvidia-cuda-nvrtc site-packages libs
        t_dir = Path(torch.__file__).resolve().parent
        for root in (t_dir / "lib", t_dir.parent / "nvidia"):
            if root.exists():
                for hit in sorted(root.rglob("libnvrtc.so*"), reverse=True):
                    if ".so" in hit.name and "builtins" not in hit.name:
                        candidates.append(str(hit))
        # 2. CUDA_HOME / CUDA_PATH / /usr/local/cuda* (including SBSA aarch64 targets)
        cuda_dirs: list[Path] = []
        for env_k in ("CUDA_HOME", "CUDA_PATH"):
            v = os.environ.get(env_k, "").strip()
            if v:
                cuda_dirs.append(Path(v))
        cuda_dirs.append(Path("/usr/local/cuda"))
        if Path("/usr/local").exists():
            cuda_dirs.extend(sorted(Path("/usr/local").glob("cuda-*"), reverse=True))
        for cdir in cuda_dirs:
            for sub in ("lib64", "targets/sbsa-linux/lib", "targets/x86_64-linux/lib", "targets/aarch64-linux/lib"):
                d = cdir / sub
                if d.exists():
                    for hit in sorted(d.glob("libnvrtc.so*"), reverse=True):
                        if "builtins" not in hit.name:
                            candidates.append(str(hit))
        for sys_d in (Path("/usr/lib/x86_64-linux-gnu"), Path("/usr/lib/aarch64-linux-gnu")):
            if sys_d.exists():
                for hit in sorted(sys_d.glob("libnvrtc.so*"), reverse=True):
                    if "builtins" not in hit.name:
                        candidates.append(str(hit))
        candidates.extend(["libnvrtc.so.13", "libnvrtc.so.12", "libnvrtc.so.11.2", "libnvrtc.so"])

    seen: set[str] = set()
    for cand in candidates:
        if cand in seen:
            continue
        seen.add(cand)
        try:
            nvrtc = ctypes.CDLL(cand)
            return cuda, nvrtc
        except OSError:
            continue

    raise RuntimeError(
        "Could not locate NVRTC runtime library (libnvrtc.so / nvrtc64_*.dll). "
        "Install CUDA runtime / nvidia-cuda-nvrtc-cu12 or set NVRTC_PATH."
    )
