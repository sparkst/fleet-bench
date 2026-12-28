"""Shared helpers: a fake chat server, free ports and process checks.

No model weights, no real model server. Every socket is on loopback.
"""

from __future__ import annotations

import json
import os
import random
import socket
import socketserver
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from fleetbench import serve_run

REPO_ROOT = Path(__file__).resolve().parents[1]


def free_port() -> int:
    """A port that is free on every address and stays free until a test uses it.

    It comes from below the ephemeral ranges, so no bind to port 0 and no
    outgoing connection can take it in between.
    """
    while True:
        port = random.randrange(20000, 30000)
        if serve_run._bindable(port):
            return port


def port_open(port: int) -> bool:
    with socket.socket() as sock:
        sock.settimeout(1)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    try:  # a zombie waiting for its reaper is gone for our purpose
        stat = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return True
    return stat.rsplit(")", 1)[1].split()[0] != "Z"


class LoopbackServer(ThreadingHTTPServer):
    def server_bind(self):
        socketserver.TCPServer.server_bind(self)  # skip getfqdn: 35 s on some Macs
        self.server_name, self.server_port = self.server_address[:2]


class FakeChat:
    """An OpenAI-compatible endpoint that records what it receives."""

    def __init__(self, reply="fruit", finish_reason="stop", redirect_to=None):
        self.requests: list[dict] = []
        self.paths: list[str] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", 0))
                outer.paths.append(self.path)
                outer.requests.append(json.loads(self.rfile.read(length)))
                if redirect_to:
                    self.send_response(302)
                    self.send_header("Location", redirect_to)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                body = json.dumps({
                    "choices": [{"message": {"content": reply}, "finish_reason": finish_reason}],
                    "usage": {"prompt_tokens": 3, "completion_tokens": 1},
                }).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        self.server = LoopbackServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}/v1"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def fake_chat():
    made: list[FakeChat] = []

    def make(**kwargs) -> FakeChat:
        made.append(FakeChat(**kwargs))
        return made[-1]

    yield make
    for server in made:
        server.close()
