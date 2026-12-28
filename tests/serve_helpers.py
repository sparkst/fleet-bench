"""Drive `serve-run` as a real process against the fake server."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import yaml

from conftest import REPO_ROOT, alive, free_port

HERE = Path(__file__).resolve().parent


class Rig:
    def __init__(self, tmp_path: Path):
        self.tmp = tmp_path
        self.port = free_port()
        self.server_pids_file = tmp_path / "server.pids"
        self.command_pids_file = tmp_path / "command.pids"
        self.procs: list[subprocess.Popen] = []

    def config(self, *server_args, **changes) -> str:
        cfg = {
            "server_cmd": [
                sys.executable, str(HERE / "fake_model_server.py"),
                "--port", str(self.port), "--host", "127.0.0.1",
                "--pidfile", str(self.server_pids_file), *server_args,
            ],
            "port": self.port,
            "health_path": "/health",
            "start_timeout_s": 20,
            "must_be_free_ports": [],
            "model_id": "fake-model",
            "context_window": 4096,
            "runtime_version": "fake-1",
        }
        cfg.update(changes)
        cfg = {k: v for k, v in cfg.items() if v is not None}
        path = self.tmp / "server.yaml"
        path.write_text(yaml.safe_dump(cfg))
        return str(path)

    def command(self, *args) -> list[str]:
        return [sys.executable, str(HERE / "fake_command.py"),
                "--pidfile", str(self.command_pids_file), *args]

    def start(self, config, command, prelude=None, root=REPO_ROOT) -> subprocess.Popen:
        if prelude:  # run with a patched wrapper (the control case)
            head = [sys.executable, "-c",
                    f"import sys; sys.path.insert(0, {str(root)!r}); {prelude}; "
                    "import bench; sys.exit(bench.main(sys.argv[1:]))"]
        else:
            head = [sys.executable, str(root / "bench.py")]
        proc = subprocess.Popen(
            [*head, "serve-run", "--config", config, "--", *command],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        self.procs.append(proc)
        return proc

    def run(self, config, command, **kwargs):
        proc = self.start(config, command, **kwargs)
        out, err = proc.communicate(timeout=60)
        return proc.returncode, out, err

    def wait_for(self, path: Path, proc: subprocess.Popen) -> dict:
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            if path.exists() and path.read_text():
                return json.loads(path.read_text())
            assert proc.poll() is None, proc.communicate()[1]
            time.sleep(0.05)
        raise AssertionError(f"{path.name} never appeared")

    def read(self, path: Path) -> dict:
        return json.loads(path.read_text())

    def pids(self) -> list[int]:
        found = []
        for path in (self.server_pids_file, self.command_pids_file):
            if path.exists():
                data = self.read(path)
                found += [v for k, v in data.items() if k != "env"]
        return found

    def assert_gone(self, expected: int) -> None:
        pids = self.pids()
        assert len(pids) == expected
        assert [pid for pid in pids if alive(pid)] == []

    def cleanup(self) -> None:
        for proc in self.procs:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=10)
        for pid in self.pids():
            if alive(pid):
                os.kill(pid, signal.SIGKILL)
