# SPDX-License-Identifier: Apache-2.0
"""Cross-platform (Linux & native Windows) helpers for kaiLLM CLI and installer.

Preserves 100% of existing Linux behavior while removing hard POSIX assumptions
(os.execve, fcntl, venv/bin, LD_LIBRARY_PATH, libcuda.so.1) on Windows (`sys.platform == "win32"`).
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


def venv_scripts_dir(venv_root: str | Path) -> Path:
    """Return `Scripts` on Windows, `bin` on POSIX."""
    return Path(venv_root) / ("Scripts" if IS_WINDOWS else "bin")


def venv_python(venv_root: str | Path) -> Path:
    return venv_scripts_dir(venv_root) / ("python.exe" if IS_WINDOWS else "python")


def venv_kaillm(venv_root: str | Path) -> Path:
    return venv_scripts_dir(venv_root) / ("kaillm.exe" if IS_WINDOWS else "kaillm")


def shared_lib_name(stem: str) -> str:
    """Return `stem.dll` on Windows, `libstem.so` on Linux."""
    return f"{stem}.dll" if IS_WINDOWS else f"lib{stem}.so"


def extension_name(stem: str) -> str:
    """Return `stem.pyd` on Windows, `stem.abi3.so` on Linux."""
    return f"{stem}.pyd" if IS_WINDOWS else f"{stem}.abi3.so"


def cache_root() -> Path:
    env_xdg = os.getenv("XDG_CACHE_HOME")
    if env_xdg:
        return Path(env_xdg)
    if IS_WINDOWS:
        local = os.getenv("LOCALAPPDATA")
        if local:
            return Path(local) / "kaillm" / "cache"
    return Path.home() / ".cache"


def exec_or_run(command: list[str], environment: dict[str, str]) -> int:
    """Replace current process on POSIX (`os.execve`); run child cleanly on Windows.

    On Windows `os.execve` spawns an asynchronous child and returns control to the
    parent shell immediately, breaking Ctrl+C, exit codes, and scripts. Running via
    `subprocess.run` and exiting with its return code preserves terminal semantics.
    """
    if not IS_WINDOWS:
        os.execve(command[0], command, environment)
        return 0  # unreachable on POSIX
    try:
        completed = subprocess.run(command, env=environment)
        return int(completed.returncode)
    except KeyboardInterrupt:
        return 130


@contextmanager
def exclusive_file_lock(file_obj) -> Iterator[None]:
    """Cross-platform exclusive advisory file lock (`fcntl.flock` on POSIX, `msvcrt.locking` on Windows)."""
    if IS_WINDOWS:
        import msvcrt

        fd = file_obj.fileno()
        file_obj.seek(0)
        # Ensure at least 1 byte exists for msvcrt byte-range lock.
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


def find_nvcc(environment: dict[str, str] | None = None, cuda_home: str | Path | None = None) -> str | None:
    """Locate `nvcc` (or `nvcc.exe` on Windows) across explicit CUDA_HOME, CUDA_PATH, wheels, and PATH."""
    env = os.environ if environment is None else environment
    exe = "nvcc.exe" if IS_WINDOWS else "nvcc"
    home = cuda_home or env.get("CUDA_HOME") or (env.get("CUDA_PATH") if IS_WINDOWS else None)
    if home:
        cand = Path(home) / "bin" / exe
        if cand.is_file():
            return str(cand)
    # Check pip nvidia-cuda-nvcc wheel layout
    for p in sys.path:
        if not p:
            continue
        for sub in ("nvidia/cu13/bin", "nvidia/cuda_nvcc/bin"):
            cand = Path(p) / sub / exe
            if cand.is_file():
                return str(cand)
    search = env.get("PATH", os.defpath)
    if home:
        search = str(Path(home).absolute() / "bin") + os.pathsep + search
    found = shutil.which(exe, path=search) or shutil.which("nvcc", path=search)
    if found:
        return found
    if IS_WINDOWS:
        base = Path(env.get("ProgramFiles", r"C:\Program Files")) / "NVIDIA GPU Computing Toolkit" / "CUDA"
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


def find_vswhere(environment: dict[str, str] | None = None) -> Path | None:
    """Locate Microsoft Visual Studio's `vswhere.exe` on Windows."""
    if not IS_WINDOWS:
        return None
    env = os.environ if environment is None else environment
    candidates = [
        Path(env.get("ProgramFiles(x86)", r"C:\Program Files (x86)"))
        / "Microsoft Visual Studio"
        / "Installer"
        / "vswhere.exe",
        Path(env.get("ProgramFiles", r"C:\Program Files"))
        / "Microsoft Visual Studio"
        / "Installer"
        / "vswhere.exe",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    found = shutil.which("vswhere.exe", path=env.get("PATH", ""))
    return Path(found) if found else None


def find_msvc_cl(environment: dict[str, str] | None = None) -> str | None:
    """Locate MSVC `cl.exe` on Windows via PATH or `vswhere.exe`."""
    if not IS_WINDOWS:
        return None
    env = os.environ if environment is None else environment
    found = shutil.which("cl.exe", path=env.get("PATH", ""))
    if found:
        return found
    vswhere = find_vswhere(env)
    if vswhere is None:
        return None
    try:
        install = subprocess.run(
            [
                str(vswhere),
                "-latest",
                "-products",
                "*",
                "-requires",
                "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                "-property",
                "installationPath",
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    if not install:
        return None
    msvc_root = Path(install) / "VC" / "Tools" / "MSVC"
    if not msvc_root.is_dir():
        return None
    for ver in sorted(msvc_root.iterdir(), reverse=True):
        cl = ver / "bin" / "Hostx64" / "x64" / "cl.exe"
        if cl.is_file():
            return str(cl)
    return None


def load_cuda_driver() -> ctypes.CDLL:
    """Load CUDA driver API library (`nvcuda.dll` on Windows, `libcuda.so.1` on Linux)."""
    if IS_WINDOWS:
        return ctypes.WinDLL("nvcuda.dll")
    return ctypes.CDLL("libcuda.so.1")
