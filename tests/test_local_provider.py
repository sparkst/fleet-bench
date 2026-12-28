"""Provider `local`: a server on this machine, named by an environment variable."""

from __future__ import annotations

import json

import pytest
import yaml

import bench
from fleetbench.providers import build_provider, provider_names

pytestmark = pytest.mark.allow_hosts(["127.0.0.1"])

VAR = "FLEETBENCH_LOCAL_BASE_URL"


def write_config(tmp_path, providers, judge=None, datasets=None):
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump({
        "suite": "t", "date": "2026-01-01", "host": "primary",
        "datasets": datasets or {"sanity": 1},
        "providers": providers,
        "judge": judge or {},
    }))
    return str(path)


def local_entry(**overrides):
    return {"name": "local", "overrides": {"models": ["some-model"], **overrides}}


def read_rows(results_root):
    path = results_root / "2026-01-01-t" / "results-primary.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_local_is_registered():
    assert "local" in provider_names()


def test_one_item_is_graded(tmp_path, monkeypatch, fake_chat):
    server = fake_chat(reply="fruit")
    monkeypatch.setenv(VAR, server.url)
    config = write_config(tmp_path, [local_entry()])
    assert bench.main(["run", "--config", config, "--results", str(tmp_path / "out")]) == 0
    [row] = read_rows(tmp_path / "out")
    assert row["provider"] == "local"
    assert row["model"] == "some-model"
    assert row["na_reason"] is None
    assert row["passed"] in (True, False)
    assert server.paths == ["/v1/chat/completions"]


def test_models_come_from_the_run_config(monkeypatch):
    monkeypatch.setenv(VAR, "http://127.0.0.1:1/v1")
    provider = build_provider("local", {"models": ["a", "b"]})
    assert provider.available_models() == ["a", "b"]


def test_unset_variable_exits_64_and_names_it(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv(VAR, raising=False)
    config = write_config(tmp_path, [local_entry()])
    assert bench.main(["run", "--config", config, "--results", str(tmp_path / "out")]) == 64
    assert VAR in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("overrides", [{}, {"models": []}, {"models": "some-model"}])
def test_missing_model_list_exits_64(tmp_path, monkeypatch, capsys, overrides):
    monkeypatch.setenv(VAR, "http://127.0.0.1:1/v1")
    config = write_config(tmp_path, [{"name": "local", "overrides": overrides}])
    assert bench.main(["run", "--config", config, "--results", str(tmp_path / "out")]) == 64
    assert "overrides.models" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("judge", [
    {"provider": "local", "model": "j"},
    {"provider": "groq", "model": "j", "calibration_provider": "local", "calibration_model": "c"},
])
def test_local_as_judge_needs_the_variable(tmp_path, monkeypatch, capsys, judge):
    monkeypatch.delenv(VAR, raising=False)
    config = write_config(tmp_path, [{"name": "groq"}], judge=judge)
    assert bench.main(["run", "--config", config, "--results", str(tmp_path / "out")]) == 64
    assert VAR in capsys.readouterr().err


@pytest.mark.parametrize("local_overrides", [{"models": ["m"]}, {}])
def test_a_local_entry_for_another_host_is_ignored(tmp_path, monkeypatch, local_overrides):
    monkeypatch.delenv(VAR, raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    config = write_config(tmp_path, [
        {"name": "groq", "host": "primary", "models": ["m"]},
        {"name": "local", "host": "another-machine", "overrides": local_overrides},
    ])
    assert bench.main(["run", "--config", config, "--results", str(tmp_path / "out")]) == 0
    assert [row["provider"] for row in read_rows(tmp_path / "out")] == ["groq"]


def test_hosted_config_with_an_empty_judge_key(tmp_path, monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    config = tmp_path / "run.yaml"
    config.write_text(
        "suite: t\ndate: '2026-01-01'\nhost: primary\ndatasets: {sanity: 1}\n"
        "providers: [{name: groq, models: [m]}]\njudge:\n"
    )
    assert bench.main(["run", "--config", str(config), "--results", str(tmp_path / "out")]) == 0


def test_hosted_config_behaves_as_before(tmp_path, monkeypatch):
    monkeypatch.delenv(VAR, raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    config = write_config(tmp_path, [{"name": "groq", "models": ["m"]}])
    assert bench.main(["run", "--config", config, "--results", str(tmp_path / "out")]) == 0
    [row] = read_rows(tmp_path / "out")
    assert row["na_reason"]
    assert "cut" not in row
