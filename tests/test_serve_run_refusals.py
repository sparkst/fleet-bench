"""The wrapper refuses to load a model: busy port, held lock, non-local bind."""

from __future__ import annotations

import socket

import pytest

from conftest import port_open
from fleetbench import serve_run
from serve_helpers import Rig

pytestmark = pytest.mark.allow_hosts(["127.0.0.1"])


@pytest.fixture
def rig(tmp_path):
    rig = Rig(tmp_path)
    yield rig
    rig.cleanup()


def assert_refused(rig, config, code, *words):
    rc, _, err = rig.run(config, rig.command())
    assert rc == code, err
    for word in words:
        assert word in err
    assert not rig.server_pids_file.exists()  # the server command never started
    assert not rig.command_pids_file.exists()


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
    rc, _, err = rig.run(rig.config("--listen-all"), rig.command())
    assert rc == 64, err
    assert "bind address" in err
    assert not rig.command_pids_file.exists()
    rig.assert_gone(2)
    assert not port_open(rig.port)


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
    rc, _, err = rig.run(rig.config(), command)
    assert rc == 64, err
    assert not rig.server_pids_file.exists()


def test_missing_config_flag_is_64():
    import bench

    with pytest.raises(SystemExit) as exc:
        bench.main(["serve-run", "--", "true"])
    assert exc.value.code == 64


def test_proc_net_listeners():
    text = (
        "  sl  local_address rem_address   st\n"
        "   0: 0100007F:1F90 00000000:0000 0A\n"
        "   1: 00000000:1F91 00000000:0000 0A\n"
        "   2: 0100007F:1F92 0100007F:0016 01\n"
    )
    assert serve_run.parse_proc_net(text) == [("127.0.0.1", 8080), ("0.0.0.0", 8081)]
    v6 = "header\n 0: 00000000000000000000000001000000:1F90 0:0 0A\n"
    assert serve_run.parse_proc_net(v6) == [("::1", 8080)]


def test_netstat_listeners():
    text = (
        "Active Internet connections (including servers)\n"
        "Proto Recv-Q Send-Q  Local Address          Foreign Address        (state)\n"
        "tcp4       0      0  127.0.0.1.8080         *.*                    LISTEN\n"
        "tcp4       0      0  *.8081                 *.*                    LISTEN\n"
        "tcp6       0      0  *.8082                 *.*                    LISTEN\n"
        "tcp6       0      0  fe80::1%lo0.8083       *.*                    LISTEN\n"
        "tcp4       0      0  127.0.0.1.8084         127.0.0.1.50000        ESTABLISHED\n"
    )
    assert serve_run.parse_netstat(text) == [
        ("127.0.0.1", 8080), ("0.0.0.0", 8081), ("::", 8082), ("fe80::1", 8083),
    ]


@pytest.mark.parametrize("address,local", [
    ("127.0.0.1", True), ("::1", True), ("::ffff:127.0.0.1", True),
    ("0.0.0.0", False), ("::", False), ("10.0.0.5", False), ("fe80::1", False), ("garbled", False),
])
def test_is_loopback(address, local):
    assert serve_run.is_loopback(address) is local
