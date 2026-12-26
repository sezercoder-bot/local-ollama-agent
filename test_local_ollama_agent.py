import unittest
from unittest.mock import patch

from local_ollama_agent import (
    DEFAULT_MODEL,
    ToolRunner,
    normalize_model_name,
    parse_ollama_tool_call,
    parse_response,
)
from main import choose_mode


class AgentTests(unittest.TestCase):
    """Guard critical parsing, workspace, and command-approval behavior."""
    @patch("local_ollama_agent.subprocess.run")
    def test_command_outside_allowlist_is_rejected_before_approval(self, run):
        with patch("builtins.input") as prompt:
            result = ToolRunner(".").run_shell("echo test")
        self.assertIn("Komut reddedildi", result)
        prompt.assert_not_called()
        run.assert_not_called()

    def test_normalizes_user_model_spelling(self):
        self.assertEqual(normalize_model_name("qwen2.5coder7b"), "qwen2.5-coder:7b")

    def test_parses_tool_json(self):
        tool, final = parse_response('{"tool":"list_dir","args":{"path":"."}}')
        self.assertEqual(tool, {"tool": "list_dir", "args": {"path": "."}})
        self.assertIsNone(final)

    def test_parses_final_json(self):
        tool, final = parse_response('{"final":"Bitti."}')
        self.assertIsNone(tool)
        self.assertEqual(final, "Bitti.")

    def test_parses_fenced_tool_json_with_nested_arguments(self):
        tool, final = parse_response(
            '```json\n{"tool":"write_file","args":{"path":"a.txt","content":"{}"}}\n```'
        )
        self.assertEqual(
            tool,
            {"tool": "write_file", "args": {"path": "a.txt", "content": "{}"}},
        )
        self.assertIsNone(final)

    def test_rejects_workspace_escape(self):
        with self.assertRaises(ValueError):
            ToolRunner(".")._inside_workspace("../outside.txt")

    @patch("builtins.input", return_value="hayır")
    @patch("local_ollama_agent.subprocess.run")
    def test_denied_shell_command_is_not_run(self, run, _input):
        result = ToolRunner(".").run_shell("python -m unittest discover")
        self.assertIn("onay vermedi", result)
        run.assert_not_called()

    @patch("builtins.input", return_value="evet")
    @patch("local_ollama_agent.subprocess.run")
    def test_shell_command_requires_confirmation(self, run, _input):
        run.return_value.stdout = "ok"
        run.return_value.stderr = ""
        run.return_value.returncode = 0
        result = ToolRunner(".").run_shell("python -m unittest discover")
        self.assertIn("ok", result)
        run.assert_called_once()

    @patch("builtins.input", return_value="hayır")
    @patch("local_ollama_agent.GitHubTools.publish_project")
    def test_github_publish_requires_confirmation(self, publish, _input):
        result = ToolRunner(".").publish_github_project("example", private=False)
        self.assertIn("onay vermedi", result)
        publish.assert_not_called()

    def test_normalize_model_name_empty_falls_back_to_default(self):
        self.assertEqual(normalize_model_name("   "), DEFAULT_MODEL)
        self.assertEqual(normalize_model_name("llama3.2:latest"), "llama3.2:latest")

    def test_parse_response_rejects_invalid_and_non_dict_json(self):
        for raw in ("", "not json", "[1, 2, 3]", '{"unknown": 1}', '{"tool": "x"}'):
            tool, final = parse_response(raw)
            self.assertIsNone(tool)
            self.assertIsNone(final)

    def test_parse_ollama_tool_call_edge_cases(self):
        self.assertIsNone(parse_ollama_tool_call({}))
        self.assertIsNone(parse_ollama_tool_call({"tool_calls": []}))
        parsed = parse_ollama_tool_call(
            {"tool_calls": [{"function": {"name": "read_file", "arguments": '{"path": "a.py"}'}}]}
        )
        self.assertEqual(parsed, {"tool": "read_file", "args": {"path": "a.py"}})
        with self.assertRaises(ValueError):
            parse_ollama_tool_call({"tool_calls": [{"function": {"name": 123, "arguments": {}}}]})

    def test_rejects_absolute_workspace_escape(self):
        with self.assertRaises(ValueError):
            ToolRunner(".")._inside_workspace("/etc/passwd")

    def test_choose_mode_retries_invalid_then_quits(self):
        answers = iter(["invalid", "  q  "])
        self.assertIsNone(choose_mode(lambda _prompt: next(answers)))


if __name__ == "__main__":
    unittest.main()
