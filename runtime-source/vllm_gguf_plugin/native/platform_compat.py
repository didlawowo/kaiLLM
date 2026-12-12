# SPDX-License-Identifier: Apache-2.0
"""Cross-platform runtime helpers (Linux & native Windows) for vllm_gguf_plugin.

Zero overhead and 100% unchanged behavior on Linux; provides clean MSVC / Win32 API
equivalents (`msvcrt`, `GlobalMemoryStatusEx`, `os.add_dll_directory`, `nvcuda.dll`,
`cudart64_*.dll`, `nvcc.exe`, `cl.exe`, `subprocess.run`) on Windows.
"""

from __future__ import annotations

from contextlib import contextmanager
import ctypes
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Iterator

IS_WINDOWS = sys.platform == "win32"


def shared_lib_name(stem: str) -> str:
    return f"{stem}.dll" if IS_WINDOWS else f"lib{stem}.so"


def cache_root() -> Path:
    env_xdg = os.getenv("XDG_CACHE_HOME")
    if env_xdg:
        return Path(env_xdg)
    if IS_WINDOWS:
        local = os.getenv("LOCALAPPDATA")
        if local:
            return Path(local) / "kaillm" / "cache"
    return Path.home() / ".cache"


@contextmanager
def exclusive_file_lock(file_obj) -> Iterator[None]:
    """Exclusive advisory file lock (`fcntl.flock` on POSIX, `msvcrt.locking` on Windows)."""
    if IS_WINDOWS:
        import msvcrt

        fd = file_obj.fileno()
        file_obj.seek(0)
        if os.fstat(fd).st_size == 0:
            file_obj.write("0")
            file_obj.flush()
            file_obj.seek(0)
        msvcrt.locking(fd, msvcrt.LK_LOCK, 1)
        try:
            yield
        finally:
            try:
                file_obj.seek(0)
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
            except OSError:
                pass
    else:
        import fcntl

        fcntl.flock(file_obj, fcntl.LOCK_EX)
        try:
            yield
        finally:
            try:
                fcntl.flock(file_obj, fcntl.LOCK_UN)
            except OSError:
                pass


def exec_or_run(command: list[str], environment: dict[str, str]) -> int:
    """Replace process on POSIX (`os.execve`); supervise child cleanly on Windows."""
    if not IS_WINDOWS:
        os.execve(command[0], command, environment)
        return 0
    try:
        completed = subprocess.run(command, env=environment)
        return int(completed.returncode)
    except KeyboardInterrupt:
        return 130


def find_nvcc(cuda_home: str | Path | None = None) -> str | None:
    exe = "nvcc.exe" if IS_WINDOWS else "nvcc"
    home = cuda_home or os.getenv("CUDA_HOME") or (os.getenv("CUDA_PATH") if IS_WINDOWS else None)
    if home:
        cand = Path(home) / "bin" / exe
        if cand.is_file():
            return str(cand)
    found = shutil.which(exe) or shutil.which("nvcc")
    if found:
        return found
    for p in sys.path:
        if not p:
            continue
        for sub in ("nvidia/cu13/bin", "nvidia/cuda_nvcc/bin"):
            cand = Path(p) / sub / exe
            if cand.is_file():
                return str(cand)
    if IS_WINDOWS:
        base = Path(os.getenv("ProgramFiles", r"C:\Program Files")) / "NVIDIA GPU Computing Toolkit" / "CUDA"
        if base.is_dir():
            for ver_dir in sorted(base.glob("v*"), reverse=True):
                cand = ver_dir / "bin" / exe
                if cand.is_file():
                    return str(cand)
    else:
        cand = Path("/usr/local/cuda/bin/nvcc")
        if cand.is_file():
            return str(cand)
    return None


def find_cuda_lib_dir(cuda_home: Path) -> Path | None:
    if IS_WINDOWS:
        for rel in ("lib/x64", "lib", "bin"):
            cand = cuda_home / rel
            if cand.is_dir() and any(cand.glob("cudart*.lib")):
                return cand
        for rel in ("lib/x64", "lib"):
            cand = cuda_home / rel
            if cand.is_dir():
                return cand
        return None
    import platform

    machine = platform.machine().lower()
    machine = {"arm64": "aarch64", "amd64": "x86_64"}.get(machine, machine)
    for cand in (
        cuda_home / "lib",
        cuda_home / "lib64",
        cuda_home / "targets" / f"{machine}-linux" / "lib",
    ):
        if cand.is_dir() and any(cand.glob("libcudart.so*")):
            return cand
    return None


def register_windows_dll_dirs(extra_dirs: list[Path] | None = None) -> list[object]:
    """Register CUDA and target directories with `os.add_dll_directory` on Windows (Python 3.8+)."""
    if not IS_WINDOWS or not hasattr(os, "add_dll_directory"):
        return []
    handles: list[object] = []
    seen: set[str] = set()
    candidates: list[Path] = list(extra_dirs or [])
    for env_key in ("CUDA_HOME", "CUDA_PATH"):
        val = os.getenv(env_key)
        if val:
            candidates.append(Path(val) / "bin")
    for p in sys.path:
        if not p:
            continue
        for sub in ("nvidia/cu13/bin", "nvidia/cuda_runtime/bin", "torch/lib"):
            candidates.append(Path(p) / sub)
    for d in candidates:
        try:
            key = str(d.resolve())
        except OSError:
            continue
        if key not in seen and d.is_dir():
            seen.add(key)
            try:
                handles.append(os.add_dll_directory(key))
            except OSError:
                pass
    return handles


_DLL_DIR_HANDLES: list[object] = []


def load_shared_library(path: str | Path, mode: int | None = None) -> ctypes.CDLL:
    """Load a compiled native `.so` or `.dll` safely across Linux and Windows."""
    lib_path = Path(path)
    if IS_WINDOWS:
        _DLL_DIR_HANDLES.extend(register_windows_dll_dirs([lib_path.parent]))
        return ctypes.CDLL(str(lib_path))
    if mode is not None:
        return ctypes.CDLL(str(lib_path), mode=mode)
    return ctypes.CDLL(str(lib_path))


def load_cuda_driver() -> ctypes.CDLL:
    """Load CUDA driver API library (`nvcuda.dll` on Windows, `libcuda.so.1` on Linux)."""
    if IS_WINDOWS:
        return ctypes.WinDLL("nvcuda.dll")
    return ctypes.CDLL("libcuda.so.1")


def load_cudart_handles() -> list[ctypes.CDLL]:
    """Return loaded CUDA runtime library handles for draining `cudaGetLastError()`."""
    handles: list[ctypes.CDLL] = []
    if IS_WINDOWS:
        kernel32 = getattr(ctypes, "windll", None)
        get_mod = getattr(getattr(kernel32, "kernel32", None), "GetModuleHandleW", None)
        for name in (
            "cudart64_13.dll",
            "cudart64_130.dll",
            "cudart64_12.dll",
            "cudart64_120.dll",
            "cudart64_110.dll",
        ):
            try:
                if get_mod is not None and not get_mod(name):
                    continue
                handles.append(ctypes.CDLL(name))
            except OSError:
                pass
        return handles
    seen: set[str] = set()
    try:
        with open("/proc/self/maps", "r", encoding="utf-8") as f:
            for line in f:
                if "libcudart" not in line:
                    continue
                parts = line.strip().split(None, 5)
                if len(parts) < 6:
                    continue
                lib_path = parts[5].strip()
                if lib_path.endswith(" (deleted)") or lib_path in seen:
                    continue
                seen.add(lib_path)
                try:
                    handles.append(ctypes.CDLL(lib_path))
                except OSError:
                    pass
    except OSError:
        pass
    try:
        handles.append(ctypes.CDLL(None))
    except OSError:
        pass
    return handles


def prepare_windows_export_source(source: Path, dest: Path) -> Path:
    """Create a Windows-staged copy of a CUDA/C++ source with `__declspec(dllexport)` on `extern \"C\"` APIs.

    Leaves the repository's `.cu` files byte-identical on Linux (preserving SHA-256 hashes in
    `native-assets.json` and `source-lock.json`) while ensuring MSVC exports every `ctypes` entry point.
    """
    import re

    raw = Path(source).read_text(encoding="utf-8", errors="replace")
    # Match single-declaration `extern "C" <ret> <name>(` (including macro definitions) but NOT `extern "C" {`.
    patched = re.sub(
        r'\bextern\s+"C"\s+(?!\{)(?!__declspec\s*\()',
        'extern "C" __declspec(dllexport) ',
        raw,
    )
    # Also export declarations inside `extern "C" { ... }` blocks by prefixing non-static function defs.
    if 'extern "C" {' in patched or 'extern "C"\n{' in patched:
        out_lines = []
        in_block = False
        depth = 0
        for line in patched.splitlines(keepends=True):
            stripped = line.strip()
            if not in_block and re.match(r'^extern\s+"C"\s*\{', stripped):
                in_block = True
                depth = line.count("{") - line.count("}")
                out_lines.append(line)
                continue
            if in_block:
                if depth == 1 and re.match(r"^(?:const\s+)?(?:int|void|float|double|size_t|int64_t|uint64_t|const\s+char\s*\*|char\s*\*)\s+[A-Za-z_]\w*\s*\(", stripped):
                    if "__declspec" not in line and not stripped.startswith("static "):
                        line = line.replace(stripped, "__declspec(dllexport) " + stripped, 1)
                depth += line.count("{") - line.count("}")
                if depth <= 0:
                    in_block = False
                out_lines.append(line)
            else:
                out_lines.append(line)
        patched = "".join(out_lines)
    dest.parent.mkdir(parents=True, exist_ok=True)
    header = f'#line 1 "{str(Path(source).resolve()).replace(chr(92), "/")}"\n'
    dest.write_text(header + patched, encoding="utf-8")
    return dest


def host_memory_bytes() -> tuple[int | None, int | None]:
    """Return `(available_bytes, total_bytes)` of host RAM across Linux and Windows."""
    if IS_WINDOWS:
        try:
            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return int(stat.ullAvailPhys), int(stat.ullTotalPhys)
        except Exception:
            return None, None
        return None, None
    avail: int | None = None
    total: int | None = None
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    avail = int(line.split()[1]) * 1024
                elif line.startswith("MemTotal:"):
                    total = int(line.split()[1]) * 1024
    except OSError:
        return None, None
    return avail, total
