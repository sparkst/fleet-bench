"""`run` with provider `local` cannot write result rows into the public checkout."""

from __future__ import annotations

import shutil

import pytest

import bench
from conftest import REPO_ROOT
from test_local_provider import VAR, local_entry, read_rows, write_config

pytestmark = pytest.mark.allow_hosts(["127.0.0.1"])

PROBE = "results-probe-never-written"


@pytest.fixture
def server(monkeypatch, fake_chat):
    chat = fake_chat()
    monkeypatch.setenv(VAR, chat.url)
    yield chat
    shutil.rmtree(REPO_ROOT / PROBE, ignore_errors=True)


def refused(config, server, capsys, *extra):
    assert bench.main(["run", "--config", config, *extra]) == 64
    assert "results" in capsys.readouterr().err
    assert server.requests == []


def test_default_folder_is_refused(tmp_path, monkeypatch, capsys, server):
    monkeypatch.chdir(REPO_ROOT)
    refused(write_config(tmp_path, [local_entry()]), server, capsys)
    assert not (REPO_ROOT / "results" / "2026-01-01-t").exists()


def test_path_inside_checkout_is_refused(tmp_path, capsys, server):
    config = write_config(tmp_path, [local_entry()])
    refused(config, server, capsys, "--results", str(REPO_ROOT / PROBE))
    assert not (REPO_ROOT / PROBE).exists()


def test_symlink_into_checkout_is_refused(tmp_path, capsys, server):
    link = tmp_path / "elsewhere"
    link.symlink_to(REPO_ROOT)
    config = write_config(tmp_path, [local_entry()])
    refused(config, server, capsys, "--results", str(link / PROBE))
    assert not (REPO_ROOT / PROBE).exists()


@pytest.mark.parametrize("name", ["2026-01-01-t", "2026-01-01-t/results-primary.jsonl",
                                  "2026-01-01-t/manifest-primary.json"])
def test_symlinked_output_below_an_outside_folder_is_refused(tmp_path, capsys, server, name):
    link = tmp_path / "out" / name
    link.parent.mkdir(parents=True)
    link.symlink_to(REPO_ROOT / PROBE)
    config = write_config(tmp_path, [local_entry()])
    refused(config, server, capsys, "--results", str(tmp_path / "out"))
    assert not (REPO_ROOT / PROBE).exists()


def make_checkout(path):
    (path / "fleetbench").mkdir(parents=True)
    (path / "bench.py").write_text("")
    return path


def test_a_second_clone_is_refused(tmp_path, capsys, server):
    clone = make_checkout(tmp_path / "clone")
    config = write_config(tmp_path, [local_entry()])
    refused(config, server, capsys, "--results", str(clone / "results"))
    assert not (clone / "results").exists()


def test_outside_path_runs_normally(tmp_path, server):
    config = write_config(tmp_path, [local_entry()])
    assert bench.main(["run", "--config", config, "--results", str(tmp_path / "out")]) == 0
    [row] = read_rows(tmp_path / "out")
    assert row["na_reason"] is None


def test_hosted_run_keeps_its_default(tmp_path, monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    clone = make_checkout(tmp_path / "clone")
    monkeypatch.chdir(clone)
    config = write_config(tmp_path, [{"name": "groq", "models": ["m"]}])
    assert bench.main(["run", "--config", config]) == 0
    assert read_rows(clone / "results")
