"""Exit codes and exported variables of `serve-run`, including a failing server."""

from __future__ import annotations

import re
import shutil
import subprocess

import pytest

from conftest import REPO_ROOT, port_open
from serve_helpers import Rig

pytestmark = pytest.mark.allow_hosts(["127.0.0.1"])


@pytest.fixture
def rig(tmp_path):
    rig = Rig(tmp_path)
    yield rig
    rig.cleanup()


def test_server_exits_at_start(rig):
    rc, _, err = rig.run(rig.config("--mode", "exit"), rig.command())
    assert rc == 70, err
    assert not rig.command_pids_file.exists()
    rig.assert_gone(2)


def test_server_never_healthy(rig):
    config = rig.config("--mode", "unhealthy", start_timeout_s=1.5)
    rc, _, err = rig.run(config, rig.command())
    assert rc == 70, err
    assert not rig.command_pids_file.exists()
    rig.assert_gone(2)
    assert not port_open(rig.port)


def test_server_dies_mid_command(rig):
    die = rig.tmp / "die-now"
    config = rig.config("--mode", "die", "--die-file", str(die))
    rc, _, err = rig.run(config, rig.command("--touch", str(die), "--sleep", "600"))
    assert rc == 70, err
    rig.assert_gone(4)


def test_missing_server_program_is_70(rig):
    rc, _, err = rig.run(rig.config(server_cmd=["no-such-model-server"]), rig.command())
    assert rc == 70, err
    assert not rig.command_pids_file.exists()


def test_command_exit_code_comes_back(rig):
    rc, _, err = rig.run(rig.config(), rig.command("--exit", "7"))
    assert rc == 7, err


def seen_env(rig, *server_args, root=REPO_ROOT):
    rc, _, err = rig.run(rig.config(*server_args), rig.command(), root=root)
    assert rc == 0, err
    env = rig.read(rig.command_pids_file)["env"]
    env["server_pid"] = rig.read(rig.server_pids_file)["server"]
    return env


def test_command_sees_all_four_variables(rig):
    env = seen_env(rig)
    assert env["FLEETBENCH_LOCAL_BASE_URL"] == f"http://127.0.0.1:{rig.port}/v1"
    assert env["FLEETBENCH_SERVER_PID"] == str(env["server_pid"])
    assert re.fullmatch(r"[0-9a-f]{64}", env["FLEETBENCH_SERVER_CONFIG_HASH"])
    assert re.fullmatch(r"[0-9a-f]{40}(-dirty)?", env["FLEETBENCH_SHA"])


@pytest.mark.parametrize("flag", ["--model", "--model="])
def test_config_hash_ignores_only_the_model_folder(rig, flag):
    def digest(path):
        args = [flag + path] if flag.endswith("=") else [flag, path]
        return seen_env(rig, *args)["FLEETBENCH_SERVER_CONFIG_HASH"]

    first = digest("/models/a/weights.gguf")
    assert digest("/elsewhere/b/weights.gguf") == first
    assert digest("/models/a/other.gguf") != first


def test_config_hash_keeps_a_repo_style_model_name(rig):
    def digest(name):
        return seen_env(rig, "--model", name)["FLEETBENCH_SERVER_CONFIG_HASH"]

    assert digest("org-a/model-x") != digest("org-b/model-x")


def git(root, *args):
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
        cwd=root, check=True, capture_output=True,
    )


def test_sha_ends_in_dirty_after_an_edit(rig):
    root = rig.tmp / "checkout"
    shutil.copytree(REPO_ROOT / "fleetbench", root / "fleetbench",
                    ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(REPO_ROOT / "bench.py", root / "bench.py")
    (root / ".gitignore").write_text("__pycache__/\n")
    git(root, "init", "-q")
    git(root, "add", ".")
    git(root, "commit", "-q", "-m", "base")
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, check=True,
                          capture_output=True, text=True).stdout.strip()
    assert seen_env(rig, root=root)["FLEETBENCH_SHA"] == head
    with (root / "fleetbench" / "scrub.py").open("a") as fh:
        fh.write("# edited\n")
    assert seen_env(rig, root=root)["FLEETBENCH_SHA"] == head + "-dirty"
