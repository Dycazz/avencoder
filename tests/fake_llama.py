"""A stand-in for llama-server, for tests. Never used outside them."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


DEFAULT = object()


class FakeLlama:
    """props=None makes /props answer 404, like a proxy that isn't llama-server."""

    def __init__(self, answer: str = "", props=DEFAULT, tokens_per_image: int = 920):
        self.answer = answer
        self.props = props if props is not DEFAULT else {
            "default_generation_settings": {"n_ctx": 16384},
            "model_path": "/models/Qwen3VL-8B-Instruct-Q4_K_M.gguf",
            "build_info": "b9999-abc1234",
            "modalities": {"vision": True},
        }
        self.tokens_per_image = tokens_per_image
        self.requests: list[dict] = []
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, code: int, body) -> None:
                raw = json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                if self.path == "/props" and fake.props is not None:
                    self._send(200, fake.props)
                elif self.path == "/health":
                    self._send(200, {"status": "ok"})
                else:
                    self._send(404, {"error": "not found"})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.requests.append({"path": self.path, "body": body})
                if self.path != "/v1/chat/completions":
                    return self._send(404, {"error": "not found"})
                content = body["messages"][-1]["content"]
                n_images = sum(1 for part in content if part["type"] == "image_url")
                text = " ".join(part["text"] for part in content if part["type"] == "text")
                prompt_tokens = len(text.split()) + n_images * fake.tokens_per_image
                answer = fake.answer if n_images else "ok"
                self._send(200, {
                    "choices": [{"message": {"role": "assistant", "content": answer}}],
                    "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": len(answer.split())},
                    "timings": {},
                })

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self) -> "FakeLlama":
        self.thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self.server.shutdown()
        self.server.server_close()
