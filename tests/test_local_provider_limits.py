"""Provider `local`: loopback only, no proxy, configured output and time limits."""

from __future__ import annotations

import urllib.request

import pytest

import bench
from fleetbench.providers import build_provider
from test_local_provider import VAR, local_entry, read_rows, write_config

pytestmark = pytest.mark.allow_hosts(["127.0.0.1"])


@pytest.mark.parametrize("url", [
    "http://10.0.0.1:8080/v1",
    "http://example.com/v1",
    "http://0.0.0.0:8080/v1",
    "http://[::]:8080/v1",
    "http://127.0.0.1.example.com/v1",
    "http://127.0.0.1@example.com/v1",
    "http://localhost.example.com/v1",
    "ftp://127.0.0.1/v1",
    "127.0.0.1:8080/v1",
    "",
])
def test_non_loopback_url_is_refused(tmp_path, monkeypatch, capsys, url):
    monkeypatch.setenv(VAR, url)
    with pytest.raises(ValueError):
        build_provider("local", {"models": ["m"]})
    config = write_config(tmp_path, [local_entry()])
    assert bench.main(["run", "--config", config, "--results", str(tmp_path / "out")]) == 64
    assert VAR in capsys.readouterr().err


@pytest.mark.parametrize("url", [
    # A zone id is free text, and the HTTP client percent-decodes the authority.
    "http://[::1%2eexample.com]/v1",
    "http://[::1%25lo0]:8080/v1",
    "http://[::1]:%38080/v1",
    "http://127.0.0.1:%38080/v1",
    "http://local%68ost:8080/v1",  # a host name that is not an IPv6 address
])
def test_percent_in_the_authority_is_refused(monkeypatch, url):
    monkeypatch.setenv(VAR, url)
    with pytest.raises(ValueError, match="loopback host"):
        build_provider("local", {"models": ["m"]})


@pytest.mark.parametrize("url", [
    "http://127.0.0.1:8080/v1", "http://localhost:8080/v1", "http://[::1]:8080/v1",
    "http://[::1]:8080/a%20path",  # only the authority part is restricted
])
def test_loopback_url_is_accepted(monkeypatch, url):
    monkeypatch.setenv(VAR, url)
    assert build_provider("local", {"models": ["m"]}).base_url == url


def test_run_config_cannot_set_the_base_url(monkeypatch):
    monkeypatch.setenv(VAR, "http://127.0.0.1:1/v1")
    with pytest.raises((TypeError, ValueError)):
        build_provider("local", {"models": ["m"], "base_url": "http://example.com/v1"})


def test_shell_proxy_is_not_used(monkeypatch, fake_chat):
    server, proxy = fake_chat(reply="direct"), fake_chat(reply="via-proxy")
    for name in ("no_proxy", "NO_PROXY"):
        monkeypatch.delenv(name, raising=False)
    for name in ("http_proxy", "HTTP_PROXY", "all_proxy", "ALL_PROXY"):
        monkeypatch.setenv(name, f"http://127.0.0.1:{proxy.port}")
    # Control: a default opener does go through this proxy.
    req = urllib.request.Request(f"{server.url}/chat/completions", data=b"{}")
    urllib.request.build_opener().open(req, timeout=5).read()
    assert len(proxy.requests) == 1
    monkeypatch.setenv(VAR, server.url)
    assert build_provider("local", {"models": ["m"]}).call("m", "hi").text == "direct"
    assert len(proxy.requests) == 1


def test_redirect_is_not_followed(monkeypatch, fake_chat):
    target = fake_chat()
    server = fake_chat(redirect_to=f"{target.url}/chat/completions")
    monkeypatch.setenv(VAR, server.url)
    completion = build_provider("local", {"models": ["m"]}).run_item("m", "hi")
    assert completion.is_na
    assert target.requests == []


def test_configured_limits_are_used(tmp_path, monkeypatch, fake_chat):
    server = fake_chat()
    monkeypatch.setenv(VAR, server.url)
    seen = []
    real_open = urllib.request.OpenerDirector.open

    def spy(self, req, data=None, timeout=None):
        seen.append(timeout)
        return real_open(self, req, data=data, timeout=timeout)

    monkeypatch.setattr(urllib.request.OpenerDirector, "open", spy)
    config = write_config(tmp_path, [local_entry(max_tokens=16384, timeout_s=900)])
    assert bench.main(["run", "--config", config, "--results", str(tmp_path / "out")]) == 0
    assert server.requests[0]["max_tokens"] == 16384
    assert seen == [900]


@pytest.mark.parametrize("finish_reason,cut", [("length", True), ("stop", None)])
def test_cut_reply_is_marked_in_the_row(tmp_path, monkeypatch, fake_chat, finish_reason, cut):
    monkeypatch.setenv(VAR, fake_chat(finish_reason=finish_reason).url)
    config = write_config(tmp_path, [local_entry()])
    assert bench.main(["run", "--config", config, "--results", str(tmp_path / "out")]) == 0
    [row] = read_rows(tmp_path / "out")
    assert row.get("cut") is cut
