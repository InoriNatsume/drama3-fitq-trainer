"""Preflight for the Colab CUDA runtime. No downloads or directory creation."""

import os
import platform
import re
import shutil
import subprocess
from importlib import import_module
from pathlib import Path

from drama_trainer.config import Config


def _gpu() -> dict[str, object]:
    try:
        torch = import_module("torch")
        result: dict[str, object] = {
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
        }
        if not torch.version.cuda or not torch.cuda.is_available():
            return {**result, "error": "cuda_unavailable"}
        free, total = torch.cuda.mem_get_info()
        result.update(
            name=torch.cuda.get_device_name(),
            free_bytes=free,
            total_bytes=total,
            native_bf16=torch.cuda.is_bf16_supported(including_emulation=False),
        )
        if not result["native_bf16"]:
            result["error"] = "native_bf16_unavailable"
        return result
    except (
        ImportError,
        OSError,
        RuntimeError,
        AttributeError,
        TypeError,
        AssertionError,
    ):
        return {"error": "torch_probe_failed"}


def _available_ram() -> int | None:
    try:
        for line in Path("/proc/meminfo").read_text(encoding="ascii").splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


def _disk(path: Path) -> int | None:
    try:
        parent = path.resolve()
        while not parent.exists() and parent != parent.parent:
            parent = parent.parent
        if parent.is_dir() and os.access(parent, os.W_OK | os.X_OK):
            return shutil.disk_usage(parent).free
    except (OSError, RuntimeError):
        pass
    return None


def _version(tool: str, pattern: str) -> tuple[int, int] | None:
    try:
        proc = subprocess.run(
            [tool, "--version"],
            capture_output=True,
            text=True,
            errors="replace",
            check=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    match = re.search(pattern, proc.stdout)
    return (int(match[1]), int(match[2])) if match else None


def diagnose(config: Config) -> tuple[dict[str, object], list[str], list[str]]:
    gpu = _gpu()
    ram = _available_ram()
    disks = {
        "model": _disk(config.model_dir),
        "cache": _disk(config.cache_dir),
        "output": _disk(config.output_dir),
    }
    cmake = _version("cmake", r"cmake version (\d+)\.(\d+)")
    nvcc = _version("nvcc", r"release (\d+)\.(\d+)")
    tools = {
        "cmake": cmake,
        "nvcc": nvcc,
        "cc": shutil.which("cc"),
        "c++": shutil.which("c++"),
        "builder": shutil.which("ninja") or shutil.which("make"),
        "git": shutil.which("git"),
        "tar": shutil.which("tar"),
        "patch": shutil.which("patch"),
    }
    resources = []
    if "error" in gpu:
        resources.append(str(gpu["error"]))
    if not ram:
        resources.append("ram_unavailable")
    for name, free in disks.items():
        if not free:
            resources.append(f"{name}_disk_unavailable")
    if not cmake or cmake < (3, 27):
        resources.append("cmake_3_27_required")
    if not nvcc or nvcc < (12, 0):
        resources.append("cuda_toolkit_12_required")
    for name in ("cc", "c++", "builder", "git", "tar", "patch"):
        if not tools[name]:
            resources.append(f"missing_{name}")

    data = config.dataset
    inputs = {
        "audio_dir": data.audio_dir.is_dir()
        and os.access(data.audio_dir, os.R_OK | os.X_OK),
        "metadata": data.metadata.is_file() and os.access(data.metadata, os.R_OK),
    }
    report = {
        "python": platform.python_version(),
        "gpu": gpu,
        "available_ram_bytes": ram,
        "free_disk_bytes": disks,
        "tools": tools,
        "inputs": inputs,
    }
    return report, resources, [name for name, ok in inputs.items() if not ok]
