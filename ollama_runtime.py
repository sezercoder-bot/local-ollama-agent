"""Ollama model discovery and lifecycle for the terminal and desktop clients."""

import os
import subprocess
import threading
from urllib.parse import urlsplit

import requests


def installed_models(base_url: str) -> list[str]:
    response = requests.get(f"{base_url.rstrip('/')}/api/tags", timeout=(3, 5))
    response.raise_for_status()
    data = response.json()
    models = data.get("models") if isinstance(data, dict) else None
    if not isinstance(models, list):
        raise ValueError("Ollama model listesi geçersiz.")
    names = set()
    for entry in models:
        name = entry.get("name") if isinstance(entry, dict) else None
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Ollama model etiketi geçersiz.")
        names.add(name)
    return sorted(names)


class OllamaRuntime:
    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip("/")
        self._process = None
        self._lock = threading.Lock()
        self._closed = False

    def ensure_running(self, shutdown_event: threading.Event) -> list[str]:
        with self._lock:
            if shutdown_event.is_set() or self._closed:
                return []
            try:
                return installed_models(self.base_url)
            except requests.ConnectionError:
                url = urlsplit(self.base_url)
                if (url.scheme != "http" or url.hostname not in ("localhost", "127.0.0.1")
                        or url.port != 11434 or url.path or url.query or url.fragment):
                    raise

            if self._process is None or self._process.poll() is not None:
                try:
                    self._process = subprocess.Popen(
                        ["ollama", "serve"],
                        env={**os.environ, "OLLAMA_HOST": "127.0.0.1:11434"},
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                except OSError as error:
                    raise RuntimeError("Ollama başlatılamadı. Kurulumu ve PATH ayarını kontrol et.") from error

            for _ in range(40):
                if shutdown_event.wait(0.25):
                    return []
                try:
                    return installed_models(self.base_url)
                except requests.ConnectionError:
                    if self._process.poll() is not None:
                        break
            raise RuntimeError("Ollama hazır değil. 'ollama serve' çıktısını kontrol et.")

    def unload_model_and_stop(self, model: str) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            try:
                requests.post(
                    f"{self.base_url}/api/generate",
                    json={"model": model, "keep_alive": 0},
                    timeout=(2, 5),
                ).raise_for_status()
            except requests.RequestException:
                pass  # Shutdown must also work while the server is offline.
            process = self._process
            if process is not None and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
