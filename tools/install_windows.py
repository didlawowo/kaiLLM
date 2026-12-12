#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Install kaiLLM natively on Windows x86-64 (CPython 3.12 + CUDA 13 + Triton-Windows).

Creates an isolated virtual environment under `%LOCALAPPDATA%\\kaillm\\venv` (or `--prefix`),
installs PyTorch CUDA 13, Windows-compatible runtime dependencies (`requirements-windows.txt`),
a native Windows vLLM wheel (`--vllm-wheel` or `--vllm-index`), overlays `runtime-source/`,
writes a managed `kaillm.cmd` launcher, optionally builds `_C_gguf.pyd` for Turing/Ampere GPUs,
and runs `kaillm doctor`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from kaillm._platform import IS_WINDOWS, find_msvc_cl, find_nvcc, venv_python, venv_scripts_dir  # noqa: E402

DEFAULT_VLLM_SPEC = "vllm"


def default_prefix() -> Path:
    local = os.getenv("LOCALAPPDATA")
    if local:
        return Path(local) / "kaillm"
    return Path.home() / "AppData" / "Local" / "kaillm"


def check_platform(*, allow_non_windows: bool = False) -> None:
    if not allow_non_windows and not IS_WINDOWS:
        raise ValueError("tools/install_windows.py targets native Windows x86-64 (use install.sh on Linux)")
    arch = platform.machine().lower()
    if not allow_non_windows and arch not in ("amd64", "x86_64"):
        raise ValueError(f"Unsupported Windows CPU architecture: {arch} (x86_64 / AMD64 required)")


def discover_toolchain(env: dict[str, str] | None = None) -> dict[str, str | None]:
    env = dict(os.environ) if env is None else env
    return {
        "nvcc": find_nvcc(env),
        "msvc_cl": find_msvc_cl(env),
        "uv": shutil.which("uv", path=env.get("PATH", "")),
        "nvidia_smi": shutil.which("nvidia-smi", path=env.get("PATH", "")),
    }


def build_install_plan(
    *,
    prefix: Path,
    python_version: str = "3.12",
    vllm_wheel: str | None = None,
    vllm_index: str | None = None,
    skip_torch: bool = False,
    skip_gguf_ext: bool = False,
) -> dict:
    """Compute the deterministic Windows installation plan (pure CPU, testable on any OS)."""
    venv_dir = prefix / "venv"
    py = venv_dir / "Scripts" / "python.exe"
    launcher = prefix / "bin" / "kaillm.cmd"
    torch_req = PROJECT / "requirements-torch.txt"
    win_req = PROJECT / "requirements-windows.txt"
    vllm_target = vllm_wheel or DEFAULT_VLLM_SPEC

    steps: list[dict] = [
        {"step": "create_venv", "venv": str(venv_dir), "python_version": python_version},
    ]
    if not skip_torch:
        steps.append({
            "step": "install_torch",
            "requirements": str(torch_req),
        })
    steps.append({
        "step": "install_runtime_deps",
        "requirements": str(win_req),
    })
    steps.append({
        "step": "install_vllm_windows",
        "target": vllm_target,
        "extra_index_url": vllm_index,
    })
    steps.append({
        "step": "install_kaillm_package",
        "project": str(PROJECT),
        "runtime_source": str(PROJECT / "runtime-source"),
    })
    steps.append({
        "step": "write_launcher",
        "path": str(launcher),
        "target": str(venv_dir / "Scripts" / "kaillm.exe"),
    })
    if not skip_gguf_ext:
        steps.append({
            "step": "build_gguf_extension",
            "command": [str(py), "-IBu", "-m", "kaillm.gguf_extension", "build"],
        })
    steps.append({
        "step": "doctor",
        "command": [str(py), "-m", "kaillm.cli", "doctor"],
    })
    return {
        "schema": "kaillm-windows-install-plan-v1",
        "prefix": str(prefix),
        "venv": str(venv_dir),
        "launcher": str(launcher),
        "steps": steps,
    }


def write_windows_launcher(launcher_path: Path, target_exe: Path) -> None:
    """Write a managed `kaillm.cmd` wrapper next to `%LOCALAPPDATA%\\kaillm\\bin`."""
    launcher_path.parent.mkdir(parents=True, exist_ok=True)
    content = (
        "@echo off\r\n"
        "REM Managed by kaiLLM Windows installer.\r\n"
        f'"{target_exe}" %*\r\n'
    )
    launcher_path.write_text(content, encoding="utf-8")


def copy_runtime_payload(project: Path, site_packages: Path) -> Path:
    """Overlay checked-out `runtime-source/` into `kaillm/_runtime/` inside site-packages."""
    src = project / "runtime-source"
    dst = site_packages / "kaillm" / "_runtime"
    dst.mkdir(parents=True, exist_ok=True)
    for rel in ("deployment", "gguf-reader", "vllm_gguf_plugin"):
        s = src / rel
        if s.is_dir():
            shutil.copytree(s, dst / rel, dirs_exist_ok=True)
    # Write checkout source stamp
    lock = src / "source-lock.json"
    if lock.is_file():
        stamp = hashlib.sha256(lock.read_bytes()).hexdigest()
        (dst / "checkout-source.sha256").write_text(stamp + "\n", encoding="utf-8")
    return dst


def run_install(args: argparse.Namespace) -> int:
    check_platform(allow_non_windows=args.dry_run)
    prefix = Path(args.prefix).expanduser().resolve()
    plan = build_install_plan(
        prefix=prefix,
        python_version=args.python_version,
        vllm_wheel=args.vllm_wheel,
        vllm_index=args.vllm_index,
        skip_torch=args.skip_torch,
        skip_gguf_ext=args.skip_gguf_ext,
    )
    toolchain = discover_toolchain()
    if args.dry_run:
        print(json.dumps({"plan": plan, "toolchain": toolchain}, indent=2))
        return 0

    prefix.mkdir(parents=True, exist_ok=True)
    (prefix / ".kaillm-installation").write_text("kaiLLM Windows native installation\n", encoding="utf-8")
    venv_dir = Path(plan["venv"])
    uv = toolchain["uv"]

    def pip_install(pip_args: list[str]) -> None:
        if uv:
            cmd = [uv, "pip", "install", "--python", str(venv_python(venv_dir)), *pip_args]
        else:
            cmd = [str(venv_python(venv_dir)), "-m", "pip", "install", *pip_args]
        subprocess.run(cmd, check=True)

    if not venv_python(venv_dir).is_file():
        if uv:
            subprocess.run([uv, "venv", "--python", args.python_version, str(venv_dir)], check=True)
        else:
            subprocess.run([sys.executable, "-m", "venv", str(venv_dir)], check=True)

    if not args.skip_torch:
        pip_install(["-r", str(PROJECT / "requirements-torch.txt")])

    pip_install(["-r", str(PROJECT / "requirements-windows.txt")])

    vllm_cmd = ["--no-deps"] if args.vllm_no_deps else []
    if args.vllm_index:
        vllm_cmd.extend(["--extra-index-url", args.vllm_index])
    vllm_cmd.append(args.vllm_wheel or DEFAULT_VLLM_SPEC)
    pip_install(vllm_cmd)

    pip_install(["--no-deps", "--no-build-isolation", str(PROJECT)])

    purelib = Path(
        subprocess.check_output(
            [str(venv_python(venv_dir)), "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
            text=True,
        ).strip()
    )
    copy_runtime_payload(PROJECT, purelib)

    launcher_path = Path(plan["launcher"])
    target_exe = venv_scripts_dir(venv_dir) / "kaillm.exe"
    write_windows_launcher(launcher_path, target_exe)

    if not args.skip_gguf_ext:
        log = prefix / "gguf-extension-build.log"
        subprocess.run(
            [str(venv_python(venv_dir)), "-IBu", "-m", "kaillm.gguf_extension", "build", "--log", str(log)],
            check=False,
        )

    print(f"\nkaiLLM installed to {prefix}")
    print(f"Launcher: {launcher_path}")
    print(f"Add {launcher_path.parent} to your User PATH to run `kaillm` from any terminal.\n")
    return subprocess.run([str(venv_python(venv_dir)), "-m", "kaillm.cli", "doctor"], check=False).returncode


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prefix", default=str(default_prefix()), help="Installation directory (default: %%LOCALAPPDATA%%\\kaillm)")
    ap.add_argument("--python-version", default="3.12", help="Python version for uv venv (default: 3.12)")
    ap.add_argument("--vllm-wheel", help="Path or URL to a native Windows vLLM wheel (e.g. from SystemPanic/vllm-windows)")
    ap.add_argument("--vllm-index", help="Optional extra pip index URL hosting Windows vLLM wheels")
    ap.add_argument("--vllm-no-deps", action="store_true", help="Pass --no-deps when installing the Windows vLLM wheel")
    ap.add_argument("--skip-torch", action="store_true", help="Skip installing PyTorch CUDA 13 wheels")
    ap.add_argument("--skip-gguf-ext", action="store_true", help="Skip building optional _C_gguf.pyd extension")
    ap.add_argument("--dry-run", action="store_true", help="Print installation plan and detected toolchain without modifying disk")
    args = ap.parse_args(argv)
    return run_install(args)


if __name__ == "__main__":
    raise SystemExit(main())
