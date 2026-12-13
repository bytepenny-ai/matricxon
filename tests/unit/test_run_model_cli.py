"""scripts/run.sh's client (app.cli.run_model) against a fake Matricxon: tag, start, pull, chat."""

import io
import json

import httpx
import pytest

from app.cli.run_model import (
    DEFAULT_QUANT,
    ModelPuller,
    ModelTagNormalizer,
    RunModelCommand,
    RunModelError,
    ServerLauncher,
    TerminalChat,
)

BASE = "http://127.0.0.1:8420"


class FakeMatricxon:
    """A MockTransport handler answering /api/version, /api/pull and /api/chat like the server."""

    def __init__(self, up: bool = True, pull_error: str | None = None) -> None:
        self.up = up
        self.pull_error = pull_error
        self.pulled: list[str] = []
        self.chats: list[list[dict]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/version":
            if not self.up:
                raise httpx.ConnectError("refused", request=request)
            return httpx.Response(200, json={"version": "test"})
        body = json.loads(request.content)
        if request.url.path == "/api/pull":
            self.pulled.append(body["model"])
            self.pull_headers = dict(request.headers)
            events = (
                [{"status": "error", "error": self.pull_error}]
                if self.pull_error
                else [
                    {"status": "pulling x.gguf", "completed": 50, "total": 100},
                    {"status": "success"},
                ]
            )
            return self._ndjson(events)
        if request.url.path == "/api/chat":
            self.chats.append(list(body["messages"]))
            return self._ndjson(
                [
                    {"message": {"role": "assistant", "content": "Hel"}, "done": False},
                    {"message": {"role": "assistant", "content": "lo"}, "done": True},
                ]
            )
        return httpx.Response(404, json={"error": "not found"})

    @staticmethod
    def _ndjson(events: list[dict]) -> httpx.Response:
        return httpx.Response(200, content="\n".join(json.dumps(e) for e in events).encode())


def _client(fake: FakeMatricxon) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(fake))


class TestModelTagNormalizer:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("hf.co/Qwen/Qwen3-0.6B-GGUF:Q8_0", "hf.co/Qwen/Qwen3-0.6B-GGUF:Q8_0"),
            ("Qwen/Qwen3-0.6B-GGUF:Q8_0", "hf.co/Qwen/Qwen3-0.6B-GGUF:Q8_0"),
            (
                "https://huggingface.co/Qwen/Qwen3-0.6B-GGUF",
                f"hf.co/Qwen/Qwen3-0.6B-GGUF:{DEFAULT_QUANT}",
            ),
            ("hf.co/a/b", f"hf.co/a/b:{DEFAULT_QUANT}"),
        ],
    )
    def test_normalizes(self, raw: str, expected: str) -> None:
        assert ModelTagNormalizer().normalize(raw) == expected

    @pytest.mark.parametrize(
        "raw", ["llama3.2:1b", "hf.co/only-owner", "hf.co/a/b/c:Q4_0", "hf.co//b"]
    )
    def test_rejects_non_repo_tags(self, raw: str) -> None:
        with pytest.raises(RunModelError):
            ModelTagNormalizer().normalize(raw)


class TestServerLauncher:
    def test_running_server_is_not_started_again(self) -> None:
        starts: list[int] = []
        launcher = ServerLauncher(
            _client(FakeMatricxon()), BASE, starter=lambda: starts.append(1) or 0
        )
        launcher.ensure_running(io.StringIO())
        assert starts == []

    def test_starts_a_local_server_and_waits_for_it(self) -> None:
        fake = FakeMatricxon(up=False)

        def start() -> int:
            fake.up = True
            return 0

        ServerLauncher(_client(fake), BASE, starter=start).ensure_running(io.StringIO())
        assert fake.up

    def test_failed_start_is_reported(self) -> None:
        launcher = ServerLauncher(_client(FakeMatricxon(up=False)), BASE, starter=lambda: 1)
        with pytest.raises(RunModelError, match="did not start"):
            launcher.ensure_running(io.StringIO())

    def test_remote_server_is_never_started(self) -> None:
        starts: list[int] = []
        launcher = ServerLauncher(
            _client(FakeMatricxon(up=False)),
            "http://10.0.0.5:8420",
            starter=lambda: starts.append(1) or 0,
        )
        with pytest.raises(RunModelError, match="not answering"):
            launcher.ensure_running(io.StringIO())
        assert starts == []


class TestModelPuller:
    def test_shows_progress(self) -> None:
        fake, out = FakeMatricxon(), io.StringIO()
        ModelPuller(_client(fake), BASE).pull("hf.co/a/b:Q4_0", out)
        assert fake.pulled == ["hf.co/a/b:Q4_0"]
        assert "50.0%" in out.getvalue() and "success" in out.getvalue()

    def test_pull_error_stops(self) -> None:
        with pytest.raises(RunModelError, match="no such file"):
            ModelPuller(_client(FakeMatricxon(pull_error="no such file")), BASE).pull(
                "hf.co/a/b:Q4_0", io.StringIO()
            )


class TestTerminalChat:
    def test_keeps_the_conversation(self) -> None:
        fake, out = FakeMatricxon(), io.StringIO()
        chat = TerminalChat(_client(fake), BASE, "hf.co/a/b:Q4_0")
        assert chat.ask("hi", out) == "Hello"
        chat.ask("again", out)
        assert [m["content"] for m in fake.chats[1]] == ["hi", "Hello", "again"]

    def test_loop_ends_on_bye_or_end_of_input(self) -> None:
        fake = FakeMatricxon()
        lines = iter(["hi", "", "/bye", "never sent"])
        TerminalChat(_client(fake), BASE, "m").loop(lambda: next(lines), io.StringIO())
        assert len(fake.chats) == 1
        TerminalChat(_client(fake), BASE, "m").loop(lambda: None, io.StringIO())
        assert len(fake.chats) == 1


def test_command_runs_one_prompt_end_to_end() -> None:
    fake, out = FakeMatricxon(), io.StringIO()
    code = RunModelCommand(_client(fake), BASE).run("Qwen/Qwen3-0.6B-GGUF", "hi", out)
    assert code == 0
    assert fake.pulled == [f"hf.co/Qwen/Qwen3-0.6B-GGUF:{DEFAULT_QUANT}"]
    assert out.getvalue().rstrip().endswith("Hello")


def test_pull_is_signed_when_a_secret_is_set() -> None:
    from app.server.admin_auth import NONCE_HEADER, SIGNATURE_HEADER, TIME_HEADER, AdminAuth

    fake = FakeMatricxon()
    ModelPuller(_client(fake), BASE, admin_secret="s3cret").pull("hf.co/a/b:Q4_0", io.StringIO())
    h = {k.lower(): v for k, v in fake.pull_headers.items()}
    body = json.dumps({"model": "hf.co/a/b:Q4_0"}).encode()
    expected = AdminAuth.sign(
        "s3cret", "POST", "/api/pull", body, h[TIME_HEADER.lower()], h[NONCE_HEADER.lower()]
    )
    assert h[SIGNATURE_HEADER.lower()] == expected


def test_pull_is_unsigned_without_a_secret() -> None:
    fake = FakeMatricxon()
    ModelPuller(_client(fake), BASE).pull("hf.co/a/b:Q4_0", io.StringIO())
    assert "x-matricxon-signature" not in {k.lower() for k in fake.pull_headers}
