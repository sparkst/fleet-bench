"""The wrapper stops the model server however the wrapped command ends."""

from __future__ import annotations

import signal

import pytest

from conftest import alive, port_open
from serve_helpers import Rig

pytestmark = pytest.mark.allow_hosts(["127.0.0.1"])

NO_CLEANUP = "from fleetbench import serve_run; serve_run.stop_group = lambda *a, **k: True"


@pytest.fixture
def rig(tmp_path):
    rig = Rig(tmp_path)
    yield rig
    rig.cleanup()


@pytest.mark.parametrize("code", [0, 1])
def test_server_is_stopped_when_the_command_ends(rig, code):
    rc, _, err = rig.run(rig.config(), rig.command("--exit", str(code)))
    assert rc == code, err
    rig.assert_gone(4)  # server, its child, command, its child
    assert not port_open(rig.port)


@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGINT, signal.SIGHUP])
def test_server_is_stopped_when_the_wrapper_is_signalled(rig, signum):
    proc = rig.start(rig.config(), rig.command("--sleep", "600"))
    rig.wait_for(rig.command_pids_file, proc)
    proc.send_signal(signum)
    proc.communicate(timeout=60)
    assert proc.returncode == 128 + signum
    rig.assert_gone(4)
    assert not port_open(rig.port)


def test_signal_during_start_stops_the_server(rig):
    proc = rig.start(rig.config("--mode", "unhealthy"), rig.command())
    rig.wait_for(rig.server_pids_file, proc)
    proc.send_signal(signal.SIGTERM)
    proc.communicate(timeout=60)
    assert proc.returncode == 128 + signal.SIGTERM
    rig.assert_gone(2)
    assert not rig.command_pids_file.exists()


def test_control_without_cleanup_leaves_them_alive(rig):
    proc = rig.start(rig.config(), rig.command(), prelude=NO_CLEANUP)
    # wait(), not communicate(): the server left alive still holds the pipes.
    assert proc.wait(timeout=60) == 0
    server = rig.read(rig.server_pids_file)
    assert alive(server["server"]) and alive(server["child"])
    assert port_open(rig.port)


def test_server_output_stays_off_the_command_stdout(rig):
    rc, out, err = rig.run(rig.config(), rig.command())
    assert rc == 0, err
    assert out == "command output\n"
    assert "fake server log line" in err
