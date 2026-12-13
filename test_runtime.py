import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import requests

from hardware_monitor import get_hardware_stats, nvidia_stats
from local_ollama_agent import GitHubTools, check_ollama
from ollama_runtime import OllamaRuntime, installed_models


URL = "http://127.0.0.1:11434"


class RuntimeTests(unittest.TestCase):
    @patch("ollama_runtime.requests.get")
    def test_tags_and_doctor(self, get):
        get.return_value.json.return_value = {"models": [{"name": "demo:latest"}]}
        self.assertEqual(check_ollama(URL + "/", "demo"), 0)
        get.assert_called_with(URL + "/api/tags", timeout=(3, 5))
        self.assertEqual(check_ollama(URL, "demo:other"), 3)
        get.return_value.json.return_value = {"models": [None]}
        self.assertEqual(check_ollama(URL, "demo"), 1)
        get.side_effect = requests.ConnectionError()
        self.assertEqual(check_ollama(URL, "demo"), 1)

    @patch("ollama_runtime.requests.get")
    def test_rejects_malformed_lists(self, get):
        for payload in (None, {}, {"models": {}}, {"models": [{"name": 123}]}):
            get.return_value.json.return_value = payload
            with self.assertRaises(ValueError):
                installed_models(URL)

    @patch("ollama_runtime.requests.post")
    @patch("ollama_runtime.subprocess.Popen")
    @patch("ollama_runtime.installed_models")
    def test_only_own_process_stops_and_only_once(self, models, popen, post):
        models.side_effect = [requests.ConnectionError(), ["demo"]]
        runtime = OllamaRuntime(URL)
        self.assertEqual(runtime.ensure_running(threading.Event()), ["demo"])
        popen.return_value.poll.return_value = None
        post.side_effect = requests.Timeout()
        runtime.unload_model_and_stop("demo")
        runtime.unload_model_and_stop("demo")
        popen.return_value.terminate.assert_called_once()
        post.assert_called_once()

    @patch("ollama_runtime.subprocess.Popen")
    @patch("ollama_runtime.installed_models", side_effect=requests.ConnectionError())
    def test_custom_endpoint_never_starts_local_service(self, models, popen):
        with self.assertRaises(requests.ConnectionError):
            OllamaRuntime("http://localhost:11435").ensure_running(threading.Event())
        popen.assert_not_called()

    @patch("hardware_monitor.subprocess.run", side_effect=FileNotFoundError())
    @patch("hardware_monitor.requests.get")
    def test_stats_with_no_gpu_utility(self, get, run):
        get.return_value.json.return_value = {"models": [{"size_vram": 2**30}, {"size_vram": 2**29}]}
        stats = get_hardware_stats(URL)
        self.assertIsNone(stats["gpu"])
        self.assertEqual(stats["ollama_vram_gb"], 1.5)
        self.assertGreater(stats["ram_total_gb"], 0)

    @patch("hardware_monitor.subprocess.run")
    def test_gpu_reading(self, run):
        run.return_value.stdout = "55, 2048, 6144"
        self.assertEqual(nvidia_stats()["memory_used_gb"], 2)
        run.return_value.stdout = "[N/A], 2048, 6144"
        self.assertIsNone(nvidia_stats())

    def test_manifest_files_exist(self):
        for name in GitHubTools.PROJECT_FILES:
            self.assertTrue((Path(__file__).parent / name).is_file(), name)
