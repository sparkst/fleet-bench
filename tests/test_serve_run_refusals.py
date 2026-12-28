"""The wrapper refuses to load a model: busy port, held lock, non-local bind."""

from __future__ import annotations

import os
import shlex
import socket
import sys

import pytest

from conftest import free_port, port_open
from fleetbench import serve_run
from serve_helpers import Rig

pytestmark = pytest.mark.allow_hosts(["127.0.0.1"])


@pytest.fixture
def rig(tmp_path):
    rig = Rig(tmp_path)
    yield rig
    rig.cleanup()


def spawn_spy(log):
    """Code that records every process launch, before it happens.

    A pid file is not proof: a server that is started and killed at once never
    gets far enough to write it.
    """
    return (
        "sys.addaudithook(lambda event, args: event == 'subprocess.Popen' and "
        f"open({str(log)!r}, 'a').write(repr(args[1]) + chr(10)))"
    )


def run_spied(rig, config, command, patch=""):
    log = rig.tmp / "spawned.log"
    prelude = f"{spawn_spy(log)}; {patch}" if patch else spawn_spy(log)
    rc, _, err = rig.run(config, command, prelude=prelude)
    return rc, err, log.read_text() if log.exists() else ""


def patched(statement):
    return f"from fleetbench import serve_run; {statement}"


NO_LSOF_LISTENERS = patched("serve_run.lsof_listeners = lambda *a, **k: []")


def assert_refused(rig, config, code, *words, command=None, patch=""):
    command = rig.command() if command is None else command
    rc, err, spawned = run_spied(rig, config, command, patch)
    assert rc == code, err
    for word in words:
        assert word in err
    assert "fake_model_server" not in spawned  # the server command never started
    assert "fake_command" not in spawned


def test_spy_records_a_server_that_does_start(rig):
    rc, err, spawned = run_spied(rig, rig.config(), rig.command())
    assert rc == 0, err
    assert "fake_model_server" in spawned
    assert "fake_command" in spawned


def listener(family, address):
    sock = socket.socket(family, socket.SOCK_STREAM)
    sock.bind((address, 0))
    sock.listen()
    return sock


@pytest.mark.parametrize("family,address", [
    (socket.AF_INET, "127.0.0.1"), (socket.AF_INET6, "::1"),
])
def test_listed_port_in_use(rig, family, address):
    with listener(family, address) as sock:
        port = sock.getsockname()[1]
        assert_refused(rig, rig.config(must_be_free_ports=[port]), 69, str(port), "in use")


def test_own_port_in_use(rig):
    with listener(socket.AF_INET, "127.0.0.1") as sock:
        port = sock.getsockname()[1]
        assert_refused(rig, rig.config(port=port), 69, str(port), "in use")


@pytest.mark.parametrize("family,address", [
    (socket.AF_INET, "127.0.0.1"),
    (socket.AF_INET6, "::1"),
    pytest.param(socket.AF_INET, "127.0.0.2", marks=pytest.mark.skipif(
        sys.platform != "linux", reason="only Linux has this address by default")),
])
def test_port_in_use_by_a_listener_lsof_cannot_see(rig, family, address):
    # Without root, lsof does not list another user's sockets; binding still fails.
    with listener(family, address) as sock:
        port = sock.getsockname()[1]
        patch = f"{NO_LSOF_LISTENERS}; serve_run.BIND_WAIT_S = 0"
        assert_refused(rig, rig.config(must_be_free_ports=[port]), 69, "in use", patch=patch)


def test_a_free_port_is_not_reported_as_taken():
    assert serve_run.port_taken(free_port()) is False


def test_port_check_that_cannot_run_counts_as_busy(rig):
    patch = patched(f"serve_run.LSOF = {str(rig.tmp / 'missing')!r}")
    assert_refused(rig, rig.config(), 69, "lsof", patch=patch)


def test_healthy_port_with_no_listener_in_the_server_group_is_refused(rig):
    # An empty listener table cannot show the bind address, so it is not trusted.
    rc, err, spawned = run_spied(rig, rig.config(), rig.command(), NO_LSOF_LISTENERS)
    assert rc == 70, err
    assert "no listener" in err
    assert "fake_command" not in spawned
    rig.assert_gone(2)
    assert not port_open(rig.port)


# The shape `lsof -w -nP -iTCP:PORT -sTCP:LISTEN -Fn` prints: one `p` line per
# process, then an `f` and an `n` line per socket.
LSOF_TEXT = (
    "p512\nf7\nn127.0.0.1:8080\nf8\nn[::1]:8080\n"
    "p600\nf3\nn*:8080\nf4\nn10.0.0.5:8080\nf5\nn[fe80::1%lo0]:8080\n"
)


def test_lsof_text_is_parsed():
    assert serve_run.parse_lsof(LSOF_TEXT) == ["127.0.0.1", "::1", "*", "10.0.0.5", "fe80::1"]
    assert [serve_run.is_loopback(a) for a in serve_run.parse_lsof(LSOF_TEXT)] == [
        True, True, False, False, False,
    ]


def test_empty_lsof_text_has_no_listeners():
    assert serve_run.parse_lsof("") == []


def test_lsof_sees_a_listener_of_this_process_group():
    with listener(socket.AF_INET, "127.0.0.1") as sock:
        port = sock.getsockname()[1]
        assert serve_run.lsof_listeners(port, os.getpgrp()) == ["127.0.0.1"]
        assert serve_run.lsof_listeners(port) == ["127.0.0.1"]
        assert serve_run.lsof_listeners(free_port()) == []


def test_held_lock(rig):
    lock = rig.tmp / "hold.lock"
    with lock.open("w"):
        assert_refused(rig, rig.config(hold_lock_path=str(lock)), 69, "lock", "held")


def test_lock_file_that_is_not_open_does_not_refuse(rig):
    lock = rig.tmp / "hold.lock"
    lock.write_text("left over")
    rc, _, err = rig.run(rig.config(hold_lock_path=str(lock)), rig.command())
    assert rc == 0, err


def test_lock_check_that_cannot_run_counts_as_held(tmp_path, monkeypatch):
    lock = tmp_path / "hold.lock"
    lock.write_text("")
    assert serve_run.lock_held(str(lock)) is False
    monkeypatch.setattr(serve_run, "LSOF", str(tmp_path / "missing"))
    assert serve_run.lock_held(str(lock)) is True


@pytest.mark.parametrize("extra", [
    ["--host", "0.0.0.0"], ["--host=::"], ["--bind", "10.0.0.5"], ["--host"],
])
def test_server_command_naming_another_bind_address(rig, extra):
    assert_refused(rig, rig.config(*extra), 64, "bind address")


@pytest.mark.parametrize("key", ["host", "bind", "bind_address"])
def test_config_key_naming_another_bind_address(rig, key):
    assert_refused(rig, rig.config(**{key: "0.0.0.0"}), 64, "bind address")


def test_server_that_listens_on_all_addresses_is_stopped(rig):
    rc, err, spawned = run_spied(rig, rig.config("--listen-all"), rig.command())
    assert rc == 64, err
    assert "bind address" in err
    assert "fake_command" not in spawned  # the wrapped command never ran
    rig.assert_gone(2)
    assert not port_open(rig.port)


def test_second_listener_beyond_loopback_is_stopped(rig):
    # The configured port is on loopback; another port is open on all addresses.
    config = rig.config("--second-listener", "0.0.0.0")
    rc, err, spawned = run_spied(rig, config, rig.command())
    assert rc == 64, err
    [message] = [line for line in err.splitlines() if line.startswith("serve-run: ")]
    assert "the server listens beyond this machine" in message
    assert str(rig.port) not in message  # the configured port is on loopback
    assert "fake_command" not in spawned  # the wrapped command never ran
    rig.assert_gone(2)
    assert not port_open(rig.port)


def test_second_listener_on_loopback_is_allowed(rig):
    config = rig.config("--second-listener", "127.0.0.1")
    rc, err, spawned = run_spied(rig, config, rig.command())
    assert rc == 0, err
    assert "fake_command" in spawned


def test_all_port_listener_query_that_fails_is_refused(rig):
    # An lsof that answers for one port and fails when asked for every port.
    lsof = rig.tmp / "lsof"
    lsof.write_text(
        "#!/bin/sh\n"
        'for arg in "$@"; do\n'
        '  if [ "$arg" = "-iTCP" ]; then echo "lsof failed" >&2; exit 1; fi\n'
        "done\n"
        f'exec {shlex.quote(serve_run.LSOF)} "$@"\n'
    )
    lsof.chmod(0o755)
    patch = patched(f"serve_run.LSOF = {str(lsof)!r}")
    rc, err, spawned = run_spied(rig, rig.config(), rig.command(), patch)
    assert rc == 70, err
    assert "cannot read the server's listening address" in err
    assert "fake_command" not in spawned
    assert not port_open(rig.port)


def test_configured_port_served_from_outside_the_server_group_is_refused(rig):
    # The group's only listener is a loopback one on another port.
    config = rig.config("--second-listener", "127.0.0.1", "--serve-outside-group")
    rc, err, spawned = run_spied(rig, config, rig.command())
    assert rc == 70, err
    assert "hold no listener" in err
    assert "fake_command" not in spawned
    assert port_open(rig.port)  # still served, by a process serve-run does not own


@pytest.mark.parametrize("change", [
    {"server_cmd": None}, {"port": "8080"}, {"port": 70000}, {"health_path": "health"},
    {"start_timeout_s": 0}, {"must_be_free_ports": 8080}, {"model_id": None},
    {"context_window": None}, {"runtime_version": None},
])
def test_bad_config(rig, change):
    [key] = change
    assert_refused(rig, rig.config(**change), 64, key)


def test_missing_config_file(rig):
    assert_refused(rig, str(rig.tmp / "absent.yaml"), 64)


@pytest.mark.parametrize("command", [[], ["no-such-command-here"]])
def test_bad_command_is_refused_before_loading(rig, command):
    assert_refused(rig, rig.config(), 64, command=command)


def test_missing_config_flag_is_64():
    import bench

    with pytest.raises(SystemExit) as exc:
        bench.main(["serve-run", "--", "true"])
    assert exc.value.code == 64


@pytest.mark.parametrize("address,local", [
    ("127.0.0.1", True), ("::1", True), ("::ffff:127.0.0.1", True),
    ("0.0.0.0", False), ("::", False), ("10.0.0.5", False), ("fe80::1", False), ("garbled", False),
])
def test_is_loopback(address, local):
    assert serve_run.is_loopback(address) is local
