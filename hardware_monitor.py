"""Read hardware metrics for the desktop sidebar."""

import math
import subprocess

import psutil
import requests


def nvidia_stats():
    try:
        result = subprocess.run(
            ["nvidia-smi", "--id=0", "--query-gpu=utilization.gpu,memory.used,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True, timeout=2,
        )
        usage, used, total = map(float, result.stdout.strip().split(","))
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    if not all(math.isfinite(value) for value in (usage, used, total)):
        return None
    if not (0 <= usage <= 100 and 0 <= used <= total and total > 0):
        return None
    return {"utilization": usage, "memory_used_gb": used / 1024, "memory_total_gb": total / 1024}


def ollama_vram_gb(base_url):
    try:
        response = requests.get(f"{base_url.rstrip('/')}/api/ps", timeout=(1, 2))
        response.raise_for_status()
        models = response.json()["models"]
        if not isinstance(models, list):
            return None
        sizes = [entry["size_vram"] for entry in models]
        if any(type(size) is not int or size < 0 for size in sizes):
            return None
        return sum(sizes) / 1024**3
    except (requests.RequestException, KeyError, TypeError, ValueError, OverflowError):
        return None


def get_hardware_stats(ollama_url):
    memory = psutil.virtual_memory()
    return {
        "cpu_percent": psutil.cpu_percent(interval=0.1),
        "ram_percent": memory.percent,
        "ram_used_gb": (memory.total - memory.available) / 1024**3,
        "ram_total_gb": memory.total / 1024**3,
        "gpu": nvidia_stats(),
        "ollama_vram_gb": ollama_vram_gb(ollama_url),
    }
