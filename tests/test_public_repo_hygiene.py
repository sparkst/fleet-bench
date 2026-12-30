"""Public-repo hygiene: no secrets, no internal identifiers, ASCII only.

Scans tracked plus untracked-not-ignored files. This is the gate the public repo
relies on in CI. The patterns live in scripts/prepush_check.py so the CI gate and
the local pre-push hook cannot drift apart. Planted cases are built from
fragments, so this file never matches them itself.

The private name list is not committed. Point FLEETBENCH_PRIVATE_NAMES_FILE at
it to run the name scan; without it that scan is reported as skipped.
"""

from __future__ import annotations

import os
import subprocess

import pytest

import prepush_check as pc
from conftest import REPO_ROOT
from fleetbench.providers.hetzner import HetznerProvider

EM_DASH = chr(0x2014)
EN_DASH = chr(0x2013)

# Planted keys. Each has the shortest length its shape allows, unless it says more.
BOT_URL = "https://api.telegram.org/bot"
BOT_SECRET = ":AA" + "b1_-" * 8 + "c"  # holds both - and _
DOPPLER_BODY = "a1B2" * 10
DOPPLER_TYPES = ("ct", "pt", "st", "sa", "said", "scim", "audit")

PLANTED = {
    "secrets": [
        "sk-" + "a" * 30,
        "sk-" + "proj-" + "Ab1" * 10,
        "sk-" + "ant-api03-" + "Xy9_" * 8,
        "hf_" + "Q" * 34,
        "gh" + "p_" + "a1" * 20,
        "org_" + "abc1234567890def",
        "key=AI" + "za" + "Ab1_-" * 7,  # Google API, holds both - and _
        # Telegram bot: 6, 10 and 20 digits, alone and in a web address.
        "123456" + BOT_SECRET,
        BOT_URL + "123456" + BOT_SECRET + "/getMe",
        "1234567890" + BOT_SECRET,
        BOT_URL + "1234567890" + BOT_SECRET + "/getMe",
        "12345678901234567890" + BOT_SECRET,
        # Doppler: each token type, then a service token with a config name.
        *("dp." + kind + "." + DOPPLER_BODY for kind in DOPPLER_TYPES),
        "dp." + "st.dev_a-b." + DOPPLER_BODY,
        "tv" + "ly-" + "a1_-" * 6,  # Tavily
        "tv" + "ly-dev-" + "a1B2" * 5,
    ],
    "home-path": [
        "/Us" + "ers/alice/x", "path=/ho" + "me/bob", "log\\n/ho" + "me/bob/x",
        # A compiler flag letter right before the path.
        "cc -I/Us" + "ers/alice/include", "-L/ho" + "me/bob/lib",
        "gcc -isystem/ho" + "me/bob/include",
        "-I/ho" + "me/b", "-L/Us" + "ers/b", "-I/ro" + "ot", "-L/va" + "r/ho" + "me/b",
        # Under a mount.
        "/va" + "r/ho" + "me/b", "/mn" + "t/a/Us" + "ers/b",
        "/va" + "r/a.b_c-d/e/f/Us" + "ers/b",
        "/va" + "r/ho" + "me/bob/x", "/mn" + "t/c/Us" + "ers/alice",
        "-I/mn" + "t/data/ho" + "me/bob",
        # The root user's home.
        "/ro" + "ot", 'cd "/ro' + 'ot"', "/ro" + "ot/f", "/va" + "r/ro" + "ot",
        "/va" + "r/ro" + "ot/f", "the home is /ro" + "ot.",
        "HOME=/ro" + "ot", "cat /ro" + "ot/.netrc", "/private/va" + "r/ro" + "ot/notes",
    ],
    "tailnet-address": [
        "100." + "64.0.1", "100." + "101.102.103", "http://100." + "127.255.254:8080",
        "fd7a:" + "115c:a1e0::1", "http://[FD7A:" + "115C:A1E0:ab12::53]:8080",
        "fd7a:" + "115c:a1e0:ab12:4843:cd96:6258:b1f9",  # all eight groups
    ],
    "internal-identifier": ["x.ts" + ".net", "192." + "168.1.1"],
}

NOT_PLANTED = [
    "/Us" + "ers/[user]/x",
    "/ho" + "me/<you>",
    'r"/Us' + 'ers/[^/\\s]+"',
    "https://example.com/ho" + "me/page",
    "100." + "63.255.255",
    "100." + "128.0.1",
    "version 2100." + "64.0.1",
    "task-runner-configuration-options-2026",
    "hf_hub_download_with_a_long_function_name",
    "cc -I/usr/include -L/usr/lib",
    "/va" + "r/log/system.log",
    "/mn" + "t/data/models",
    "./ro" + "otfs/etc and /ro" + "otfs",
    "/ro" + "otfs",
    "/ro" + "ot-x",
    "/ro" + "ot.x",
    "https://example.com/ro" + "ot/page",
    "https://example.com/va" + "r/ho" + "me",
    "AI" + "za-prefixed keys",
    "12:34:56 and port 123456:8080",
    "dp." + "st.dev.<token>",
    "tv" + "ly-<your-key>",
    "fd00::1 and fd7a:" + "115c:beef::1",
]

NAMES = {
    "hosts": ["quux-box"], "account": ["zed"],
    "repos": ["example-org/hidden-thing"], "tasks": ["TASK-0042"],
}


def plant(tmp_path, text):
    path = tmp_path / "planted.txt"
    path.write_text("first line\n" + text + "\n", encoding="utf-8")
    return path


@pytest.mark.parametrize("kind,text", [(k, t) for k, texts in PLANTED.items() for t in texts])
def test_planted_case_fails_with_file_and_line(tmp_path, kind, text):
    findings = pc.scan_files([plant(tmp_path, text)], tmp_path)
    assert findings == [f"planted.txt:2: {kind}"]


@pytest.mark.parametrize("text", NOT_PLANTED)
def test_lookalikes_pass(tmp_path, text):
    assert pc.scan_files([plant(tmp_path, text)], tmp_path) == []


@pytest.mark.parametrize("kind,text", [
    ("hosts", "ssh QUUX-BOX.local"),
    ("account", "owner: zed"),
    ("repos", "see example-org/hidden-thing#1"),
    ("tasks", "closes task-0042"),
])
def test_planted_name_fails_without_printing_it(tmp_path, kind, text):
    findings = pc.scan_files([plant(tmp_path, text)], tmp_path, NAMES)
    assert findings == [f"planted.txt:2: {kind}"]


@pytest.mark.parametrize("encoding", ["utf-16", "utf-16-le", "utf-16-be"])
def test_utf16_text_is_scanned(tmp_path, encoding):
    path = tmp_path / "planted.txt"
    path.write_bytes(("ssh quux-box\n").encode(encoding))
    assert pc.scan_files([path], tmp_path, NAMES) == ["planted.txt:1: hosts"]


def test_account_name_is_matched_case_sensitively(tmp_path):
    assert pc.scan_files([plant(tmp_path, "Copyright Zed Example")], tmp_path, NAMES) == []


@pytest.mark.parametrize("text", [
    "example-org/hidden-thing-bench", "example-org/hidden-thing_2",
])
def test_a_longer_repository_name_is_another_repository(tmp_path, text):
    assert pc.scan_files([plant(tmp_path, text)], tmp_path, NAMES) == []


@pytest.mark.parametrize("text", [
    "example-org/hidden-thing.git", "in example-org/hidden-thing.", "example-org/hidden-thing",
])
def test_repository_name_followed_by_punctuation_is_found(tmp_path, text):
    assert pc.scan_files([plant(tmp_path, text)], tmp_path, NAMES) == ["planted.txt:2: repos"]


def test_planted_name_in_a_path_is_withheld(tmp_path):
    path = tmp_path / "quux-box.txt"
    path.write_text("nothing\n")
    findings = pc.scan_files([path], tmp_path, NAMES)
    assert findings == ["<path withheld>: hosts"]


def _tracked_files():
    # Tracked plus untracked-but-not-ignored, so the gate covers new files
    # before they are committed. Ignored paths (.venv, caches) are excluded.
    out = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=REPO_ROOT, capture_output=True, text=True, check=True,
    )
    return [p for p in (REPO_ROOT / n for n in out.stdout.split("\0") if n) if p.is_file()]


def test_clean_tree():
    findings = pc.scan_files(_tracked_files(), REPO_ROOT)
    assert not findings, "\n".join(findings)


def test_no_private_names():
    listing = os.environ.get(pc.NAMES_VAR)
    if not listing:
        pytest.skip("name scan not run")
    findings = pc.scan_files(_tracked_files(), REPO_ROOT, pc.load_names(listing))
    assert not findings, "\n".join(findings)


def test_name_scan_says_why_it_skipped(monkeypatch):
    monkeypatch.delenv(pc.NAMES_VAR, raising=False)
    with pytest.raises(pytest.skip.Exception, match="name scan not run"):
        test_no_private_names()


def test_md_and_py_are_ascii_no_dashes():
    # The ASCII/no-dash house style applies to human-authored prose and config.
    # Raw model responses in results/*.jsonl are DATA, not prose, and a model may
    # legitimately emit non-ASCII; those are deliberately exempt from this check
    # (they are still covered by the secret and identifier scans above).
    offenders = []
    for path in _tracked_files():
        if path.suffix.lower() not in {".md", ".py", ".yaml", ".yml", ".json", ".toml"}:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        if EM_DASH in text or EN_DASH in text:
            offenders.append(f"{path.relative_to(REPO_ROOT)}: dash")
        try:
            text.encode("ascii")
        except UnicodeEncodeError:
            offenders.append(f"{path.relative_to(REPO_ROOT)}: non-ascii")
    assert not offenders, f"style violations: {offenders}"


def test_hetzner_ledger_default_path_is_gitignored():
    # The ledger holds run-accounting data and must never be committed. Assert the
    # default path from the provider is covered by an active .gitignore pattern, so
    # renaming either side is caught.
    default_path = HetznerProvider().ledger_path
    result = subprocess.run(
        ["git", "check-ignore", default_path],
        cwd=REPO_ROOT, capture_output=True, text=True,
    )
    assert result.returncode == 0, f"ledger path not gitignored: {default_path}"
