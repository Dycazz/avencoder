"""Client for the reader: an OpenAI-style /chat/completions address.

Frames, audio and transcripts never leave this PC. The client refuses any
address outside this machine and the local network, and refuses any server
that isn't llama.cpp's llama-server, so a local proxy that forwards to hosted
models (LiteLLM in front of NVIDIA NIM, for example) can't be used by mistake.
"""

from __future__ import annotations

import ipaddress
import json
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field

from vm.config import Config

# Keys that llama-server's /props answer carries. LiteLLM and hosted APIs have no /props.
LLAMA_PROPS_KEYS = {"default_generation_settings", "total_slots", "model_path", "build_info"}


class ReaderError(Exception):
    pass


class ReaderHTTPError(ReaderError):
    """The server answered, with an HTTP error."""


def check_local(url: str) -> list[str]:
    """Raise unless every address the URL's host resolves to is local."""
    parts = urllib.parse.urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ReaderError(f"reader url must look like http://127.0.0.1:8080/v1, got {url!r}")
    try:
        infos = socket.getaddrinfo(parts.hostname, parts.port or 80, proto=socket.IPPROTO_TCP)
    except socket.gaierror as e:
        raise ReaderError(f"can't resolve the reader host {parts.hostname!r}: {e}") from e
    addresses = sorted({info[4][0] for info in infos})
    for address in addresses:
        ip = ipaddress.ip_address(address.split("%")[0])
        if not (ip.is_loopback or ip.is_private or ip.is_link_local):
            raise ReaderError(
                f"refusing reader {url}: {parts.hostname} is {address}, which is not this PC "
                "or the local network. The reader must run locally; frames, audio and "
                "transcripts may not go to a hosted model."
            )
    return addresses


def root_url(url: str) -> str:
    url = url.rstrip("/")
    return url[: -len("/v1")] if url.endswith("/v1") else url


@dataclass
class Reply:
    text: str
    seconds: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    timings: dict = field(default_factory=dict)


class Reader:
    def __init__(self, name: str, url: str, timeout: float = 300, model: str = "reader"):
        self.name = name
        self.url = url.rstrip("/")
        self.root = root_url(url)
        self.timeout = timeout
        self.model = model
        self._props: dict | None = None
        # No proxies: the reader is local, and nothing should route through anything else.
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    @classmethod
    def from_config(cls, cfg: Config, name: str | None = None) -> "Reader":
        name, block = cfg.reader(name)
        return cls(
            name,
            block["url"],
            timeout=float(block.get("timeout_seconds", 300)),
            model=block.get("model", name),
        )

    def _request(self, method: str, url: str, body: dict | None = None, timeout: float | None = None):
        data = json.dumps(body).encode() if body is not None else None
        request = urllib.request.Request(
            url, data=data, method=method, headers={"Content-Type": "application/json"}
        )
        try:
            with self._opener.open(request, timeout=timeout or self.timeout) as response:
                raw = response.read()
        except urllib.error.HTTPError as e:
            detail = e.read()[:400].decode(errors="replace")
            raise ReaderHTTPError(f"{method} {url} failed with HTTP {e.code}: {detail}") from e
        except (urllib.error.URLError, OSError) as e:
            reason = getattr(e, "reason", e)
            raise ReaderError(f"can't reach the reader at {url}: {reason}") from e
        try:
            return json.loads(raw) if raw else None
        except json.JSONDecodeError as e:
            raise ReaderError(f"{method} {url} did not return JSON: {raw[:200]!r}") from e

    def connect(self) -> dict:
        """Check the address is local and is llama-server; return its /props."""
        if self._props is not None:
            return self._props
        check_local(self.url)
        not_llama = (
            f"{self.root}/props didn't answer like llama.cpp's llama-server. "
            "vm only sends frames to llama-server, so a proxy that could forward "
            "to a hosted model can't be used by mistake."
        )
        try:
            props = self._request("GET", self.root + "/props", timeout=15)
        except ReaderHTTPError as e:
            raise ReaderError(f"{not_llama}\n{e}") from e
        except ReaderError as e:
            raise ReaderError(
                f"{e}\nIs the reader running? Start it with `vm reader start`, "
                "or check the url in config.toml."
            ) from e
        if not isinstance(props, dict) or not LLAMA_PROPS_KEYS & props.keys():
            raise ReaderError(not_llama)
        self._props = props
        return props

    def info(self) -> dict:
        props = self.connect()
        settings = props.get("default_generation_settings") or {}
        modalities = props.get("modalities") or {}
        return {
            "model_path": props.get("model_path"),
            "build": props.get("build_info"),
            "context": props.get("n_ctx") or settings.get("n_ctx"),
            "vision": modalities.get("vision"),
            "router": props.get("role") == "router",
        }

    def chat(
        self,
        text: str,
        images: list[str] = (),
        max_tokens: int = 512,
        temperature: float = 0.0,
        system: str | None = None,
    ) -> Reply:
        """Send images (data URLs) first, then the text. Return the answer."""
        self.connect()
        content = [{"type": "image_url", "image_url": {"url": url}} for url in images]
        content.append({"type": "text", "text": text})
        messages = [{"role": "system", "content": system}] if system else []
        messages.append({"role": "user", "content": content})
        body = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "seed": 0,
        }
        start = time.perf_counter()
        response = self._request("POST", self.url + "/chat/completions", body)
        seconds = time.perf_counter() - start
        try:
            message = response["choices"][0]["message"]
        except (KeyError, IndexError, TypeError) as e:
            raise ReaderError(f"unexpected answer from the reader: {str(response)[:300]}") from e
        usage = response.get("usage") or {}
        return Reply(
            text=(message.get("content") or "").strip(),
            seconds=seconds,
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            timings=response.get("timings") or {},
        )
