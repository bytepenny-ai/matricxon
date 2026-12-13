"""`scripts/run.sh hf.co/<repo>[:<quant>]`: start Matricxon if needed, pull a Hugging Face GGUF
model, chat in the terminal. A thin client of /api/version, /api/pull and /api/chat."""

import argparse
import json
import os
import subprocess
import sys
import time
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import TextIO
from urllib.parse import urlparse

import httpx

from app.server.admin_auth import NONCE_HEADER, SIGNATURE_HEADER, TIME_HEADER, AdminAuth

DEFAULT_QUANT = "Q4_K_M"  # used when the tag names no file or quant, like Ollama's default pick
EXIT_WORDS = {"/bye", "/exit", "/quit"}
PROJECT_DIR = Path(__file__).resolve().parents[2]
LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}  # only a server here can be started by start.sh


class RunModelError(Exception):
    """A step failed; the message is shown to the user as is."""


class ModelTagNormalizer:
    """Turns what a user pastes into a `hf.co/<repo>:<suffix>` tag /api/pull accepts."""

    PREFIXES = ("https://huggingface.co/", "http://huggingface.co/", "huggingface.co/", "hf.co/")

    def normalize(self, raw: str) -> str:
        tag = raw.strip()
        for prefix in self.PREFIXES:
            if tag.startswith(prefix):
                tag = tag[len(prefix) :]
                break
        repo, _, suffix = tag.partition(":")
        if repo.count("/") != 1 or not all(repo.split("/")):
            raise RunModelError(f"Expected hf.co/<owner>/<repo>[:<quant or file>], got: {raw!r}")
        return f"hf.co/{repo}:{suffix or DEFAULT_QUANT}"


class ServerLauncher:
    """Makes sure a Matricxon server answers at `base_url`; starts a local one with start.sh."""

    def __init__(
        self,
        client: httpx.Client,
        base_url: str,
        starter: Callable[[], int] | None = None,
        wait_seconds: float = 180.0,
    ) -> None:
        self._client = client
        self._base_url = base_url
        self._starter = starter or self._run_start_script
        self._wait_seconds = wait_seconds

    def is_up(self) -> bool:
        try:
            return self._client.get(f"{self._base_url}/api/version", timeout=3.0).status_code == 200
        except httpx.HTTPError:
            return False

    def ensure_running(self, out: TextIO) -> None:
        if self.is_up():
            return
        if urlparse(self._base_url).hostname not in LOCAL_HOSTS:
            raise RunModelError(f"Matricxon is not answering at {self._base_url}")
        out.write("Starting Matricxon...\n")
        if self._starter() != 0:
            raise RunModelError("Matricxon did not start: see logs/matricxon.log")
        deadline = time.monotonic() + self._wait_seconds
        while time.monotonic() < deadline:
            if self.is_up():
                return
            time.sleep(1.0)
        raise RunModelError(
            f"Matricxon is not answering at {self._base_url}: see logs/matricxon.log"
        )

    @staticmethod
    def _run_start_script() -> int:
        return subprocess.call([str(PROJECT_DIR / "scripts" / "start.sh")])


class ModelPuller:
    """Streams /api/pull and prints one progress line that updates in place. Pulling is an admin
    route: signed when this checkout has an admin secret (a fresh install has none)."""

    def __init__(
        self, client: httpx.Client, base_url: str, admin_secret: str | None = None
    ) -> None:
        self._client = client
        self._base_url = base_url
        self._admin_secret = admin_secret

    def pull(self, tag: str, out: TextIO) -> None:
        body = json.dumps({"model": tag}).encode()
        headers = {"Content-Type": "application/json", **self._signature(body)}
        with self._client.stream(
            "POST", f"{self._base_url}/api/pull", content=body, headers=headers, timeout=None
        ) as response:
            for event in _ndjson(response):
                if event.get("error"):
                    raise RunModelError(f"Pull failed: {event['error']}")
                out.write(f"\r{self._line(event)}\x1b[K")
                out.flush()
        out.write("\n")

    def _signature(self, body: bytes) -> dict[str, str]:
        if not self._admin_secret:
            return {}
        stamp, nonce = str(time.time()), uuid.uuid4().hex
        signed = AdminAuth.sign(self._admin_secret, "POST", "/api/pull", body, stamp, nonce)
        return {TIME_HEADER: stamp, NONCE_HEADER: nonce, SIGNATURE_HEADER: signed}

    @staticmethod
    def _line(event: dict) -> str:
        status = str(event.get("status", ""))
        total, done = event.get("total"), event.get("completed")
        if total and done is not None:
            return f"{status}: {done / total:6.1%} of {total / 1e9:.2f} GB"
        return status


class TerminalChat:
    """A chat loop on /api/chat: keeps the conversation, streams each answer as it comes."""

    def __init__(self, client: httpx.Client, base_url: str, model: str) -> None:
        self._client = client
        self._base_url = base_url
        self._model = model
        self._messages: list[dict] = []

    def ask(self, prompt: str, out: TextIO) -> str:
        self._messages.append({"role": "user", "content": prompt})
        parts: list[str] = []
        body = {"model": self._model, "messages": self._messages, "stream": True}
        with self._client.stream(
            "POST", f"{self._base_url}/api/chat", json=body, timeout=None
        ) as response:
            for event in _ndjson(response):
                if event.get("error"):
                    self._messages.pop()
                    raise RunModelError(f"Chat failed: {event['error']}")
                piece = event.get("message", {}).get("content", "")
                parts.append(piece)
                out.write(piece)
                out.flush()
        out.write("\n")
        answer = "".join(parts)
        self._messages.append({"role": "assistant", "content": answer})
        return answer

    def loop(self, read_line: Callable[[], str | None], out: TextIO) -> None:
        out.write("Type a message, or /bye to leave.\n")
        while True:
            line = read_line()
            if line is None or line.strip() in EXIT_WORDS:
                return
            if line.strip():
                self.ask(line, out)


class RunModelCommand:
    """Normalize the tag, start the server, pull, then chat or answer one prompt."""

    def __init__(
        self,
        client: httpx.Client,
        base_url: str,
        launcher: ServerLauncher | None = None,
        admin_secret: str | None = None,
    ) -> None:
        self._client = client
        self._base_url = base_url.rstrip("/")
        self._launcher = launcher or ServerLauncher(client, self._base_url)
        self._admin_secret = admin_secret

    def run(self, raw_tag: str, prompt: str | None, out: TextIO) -> int:
        tag = ModelTagNormalizer().normalize(raw_tag)
        self._launcher.ensure_running(out)
        ModelPuller(self._client, self._base_url, self._admin_secret).pull(tag, out)
        chat = TerminalChat(self._client, self._base_url, tag)
        if prompt is not None:
            chat.ask(prompt, out)
        else:
            chat.loop(_read_input, out)
        return 0


def _ndjson(response: httpx.Response) -> Iterator[dict]:
    if response.status_code >= 400:
        response.read()
        try:
            detail = response.json().get("error", response.text)
        except ValueError:
            detail = response.text
        raise RunModelError(
            f"{response.request.url.path} answered {response.status_code}: {detail}"
        )
    for line in response.iter_lines():
        if line.strip():
            yield json.loads(line)


def _local_credentials() -> tuple[str | None, str | None]:
    """This checkout's admin secret and an API key (MATRICXON_API_KEY, else the first of
    MATRICXON_API_KEYS), from the environment or .env; both unset on a fresh install."""
    from app.config import settings  # loads .env from the project folder

    keys = [k.strip() for k in settings.api_keys.split(",") if k.strip()]
    return settings.admin_secret, os.environ.get("MATRICXON_API_KEY") or next(iter(keys), None)


def _read_input() -> str | None:
    try:
        return input(">>> ")
    except EOFError:
        return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="scripts/run.sh", description=__doc__)
    parser.add_argument(
        "model", help="hf.co/<owner>/<repo>[:<quant or file>], e.g. hf.co/Qwen/Qwen3-0.6B-GGUF:Q8_0"
    )
    parser.add_argument("-p", "--prompt", help="answer this one prompt and exit, instead of a chat")
    parser.add_argument("--url", default="http://127.0.0.1:8420", help="Matricxon's address")
    args = parser.parse_args(argv)
    try:
        secret, key = _local_credentials()
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        with httpx.Client(headers=headers) as client:
            command = RunModelCommand(client, args.url, admin_secret=secret)
            return command.run(args.model, args.prompt, sys.stdout)
    except RunModelError as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print()
        return 130


if __name__ == "__main__":
    sys.exit(main())
