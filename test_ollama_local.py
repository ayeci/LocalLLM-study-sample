"""Smoke-test the demo entry points without Ollama, a model, or internet access."""
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import StringIO
import json
import os
from pathlib import Path
import runpy
from threading import Thread
import unittest
from unittest.mock import patch

import ollama_local


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.seen.append((self.path, self.headers.get("Authorization")))
        data = {
            "model": body["model"],
            "response": "テスト",
            "message": {"role": "assistant", "content": "テスト"},
            "done": True,
            "eval_count": 1,
            "eval_duration": 1_000_000_000,
        }
        payload = (json.dumps(data) + "\n").encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson" if body.get("stream") else "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *_args):
        pass


class LocalExamplesTest(unittest.TestCase):
    def test_examples_send_their_requests_to_loopback(self):
        self.assertEqual(ollama_local.OLLAMA_HOST, "http://127.0.0.1:11434")
        # Use only loopback for both the test server and the environment fixtures.
        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            server.seen = []
            loopback = f"http://127.0.0.1:{server.server_port}"
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                scripts = {
                    "stream_test.py": ["/api/generate"] * 2,
                    "ollama_lib_test.py": ["/api/generate"] + ["/api/chat"] * 4,
                    "ollama_lib_test_gemma4e4b.py": ["/api/generate"] + ["/api/chat"] * 4,
                    "ollama_lib_test_qwen.py": ["/api/generate"] + ["/api/chat"] * 4,
                    "ollama_lib_test_deepseek.py": ["/api/generate"] + ["/api/chat"] * 4 + ["/api/generate"],
                }
                test_env = {
                    **{key: "" for name in ("http_proxy", "https_proxy", "all_proxy", "no_proxy") for key in (name, name.upper())},
                    "HTTP_PROXY": "http://127.0.0.1:1",
                    "OLLAMA_API_KEY": "fake-test-value",
                }
                for script, expected in scripts.items():
                    with self.subTest(script=script):
                        server.seen.clear()
                        with patch.object(ollama_local, "OLLAMA_HOST", loopback), patch.dict(
                            os.environ, test_env
                        ), redirect_stdout(StringIO()) as output:
                            runpy.run_path(str(Path(__file__).with_name(script)), run_name="__main__")
                        self.assertIn("テスト", output.getvalue())
                        self.assertEqual(server.seen, [(path, None) for path in expected])
            finally:
                server.shutdown()
                thread.join()
