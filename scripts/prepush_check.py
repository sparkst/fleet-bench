#!/usr/bin/env python3
"""Refuse a push that would publish a secret, an identifier or a private name.

Usage:
  prepush_check.py --install         make this the clone's git pre-push hook
  prepush_check.py --text FILE...    check pull request title and body text

The CI test tests/test_public_repo_hygiene.py imports the patterns from here.
The hook also reads a private name list, named by FLEETBENCH_PRIVATE_NAMES_FILE
and never committed: one [hosts], [account], [repos] and [tasks] section, one
entry per line, none empty. Findings give a place and a kind, never the text.

Stdlib only, so it runs under any Python 3.11+.
"""

from __future__ import annotations

import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

NAMES_VAR = "FLEETBENCH_PRIVATE_NAMES_FILE"
NAME_KINDS = ("hosts", "account", "repos", "tasks")
HOOK_MARKER = "# fleet-bench prepush_check"

# A word start, also right after an escaped newline or tab inside a JSON string.
_START = r"(?:(?<![A-Za-z0-9])|(?<=\\[nrt]))"
# Where an absolute path starts: not inside a longer word or a URL, or right after
# a compiler flag such as -I or -L.
_PATH_START = (
    r"(?:(?<![A-Za-z0-9._-])|(?<=\\[nrt])"
    r"|(?:(?<![A-Za-z0-9._/-])|(?<=\\[nrt]))-{1,2}[A-Za-z]+)"
)

# Each pattern needs a realistic suffix, or is split, so that no literal in this
# file matches itself.
PATTERNS = {
    "secrets": [
        r"sk-[A-Za-z0-9]{24,}",
        r"sk-or-v1-[0-9a-f]{24,}",
        _START + r"sk-(?=[A-Za-z0-9_-]*\d)[A-Za-z0-9]+[-_][A-Za-z0-9_-]{16,}",
        _START + r"hf_[A-Za-z0-9]{20,}",
        r"gh[pousr]_[A-Za-z0-9]{36,}",
        r"github_pat_[A-Za-z0-9_]{50,}",
        r"xox[baprs]-[A-Za-z0-9-]{20,}",
        r"AKIA[0-9A-Z]{16}",
        r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
        r"gsk_[A-Za-z0-9]{40,}",
        # Provider account ids; a digit is required so plain words pass.
        r"\b(?:org|acct|account)[_-](?=[A-Za-z0-9]*\d)[A-Za-z0-9]{6,}\b",
        # Google API, Telegram bot, Doppler and Tavily.
        r"AIza[0-9A-Za-z_-]{35}",
        r"\d{6}:A[A-Za-z0-9_-]{34}",  # no start rule: 6 or more digits, also after bot
        r"dp\.(?:st|pt|ct|sa|said|scim|audit)\.(?:[A-Za-z0-9_-]+\.)?[A-Za-z0-9]{40,}",
        r"tvly-[A-Za-z0-9_-]{24,}",
    ],
    "home-path": [
        # A real user segment, also below /var or /mnt. Placeholders such as
        # [user] or <you> do not match.
        _PATH_START
        + r"(?:(?:(?:/private)?/var|/mnt)(?:/[A-Za-z0-9._-]+)*)?"
        + r"/(?:Users|home)/[A-Za-z0-9_]",
        # The root user's home, which has no user segment.
        _PATH_START + r"(?:(?:/private)?/var)?/ro" + r"ot(?![A-Za-z0-9_-]|\.[A-Za-z0-9])",
    ],
    # The carrier-grade NAT range and the IPv6 range that tailnets use.
    "tailnet-address": [
        r"(?<![\d.])100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])(?:\.\d{1,3}){2}(?!\d|\.\d)",
        r"(?i:fd7a" + r":115c:a1e0):",
    ],
    "internal-identifier": [
        re.escape(token)
        for token in (
            ".ts" + ".net",
            "ancon" + "-cliff",
            "192." + "168.",
            "hooks.sparkry" + ".ai",
        )
    ],
}


class CheckError(Exception):
    """The check cannot give a pass. Messages never carry scanned text."""


# --- rules and scanning -------------------------------------------------------
def load_names(path: str) -> dict[str, list[str]]:
    try:
        text = Path(path).read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        raise CheckError("name list cannot be read")
    names: dict[str, list[str]] = {}
    section = None
    for line in (raw.strip() for raw in text.splitlines()):
        if not line or line.startswith("#"):
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1].strip()
            if section not in NAME_KINDS:
                raise CheckError("name list has an unknown section")
            names.setdefault(section, [])
        elif section is None:
            raise CheckError("name list has an entry before the first section")
        else:
            names[section].append(line)
    lacking = [kind for kind in NAME_KINDS if not names.get(kind)]
    if lacking:
        raise CheckError(f"name list lacks entries for: {', '.join(lacking)}")
    return names


def names_from_env() -> dict[str, list[str]]:
    path = os.environ.get(NAMES_VAR)
    if not path:
        raise CheckError(f"name list is required: {NAMES_VAR} is not set")
    return load_names(path)


def compile_rules(names: dict | None = None) -> list[tuple[str, re.Pattern]]:
    rules = [(kind, re.compile(p)) for kind, patterns in PATTERNS.items() for p in patterns]
    for kind, entries in (names or {}).items():
        # The account name is matched as written, so that a public author name
        # that differs only in capitals is not refused.
        flags = 0 if kind == "account" else re.IGNORECASE
        # A repository name runs on through - and _: name-bench is another one.
        end = r"(?![A-Za-z0-9]|[-_][A-Za-z0-9])" if kind == "repos" else r"(?![A-Za-z0-9])"
        for entry in entries:
            rules.append((kind, re.compile(_START + re.escape(entry) + end, flags)))
    return rules


def kinds_in(line: str, rules: list) -> list[str]:
    # Dropping NULs as well catches UTF-16 text; keeping them catches binaries.
    forms = (line, line.replace("\0", "")) if "\0" in line else (line,)
    return list(
        dict.fromkeys(kind for kind, pattern in rules if any(map(pattern.search, forms)))
    )


def scan_text(text: str, rules: list) -> list[tuple[int, str]]:
    return [
        (number, kind)
        for number, line in enumerate(text.split("\n"), 1)
        for kind in kinds_in(line, rules)
    ]


def scan_files(paths: list, root: Path, names: dict | None = None) -> list[str]:
    """Findings as `file:line: kind`, for files under ``root``."""
    rules = compile_rules(names)
    findings = []
    for path in paths:
        relative = Path(path).relative_to(root).as_posix()
        in_path = kinds_in(relative, rules)
        shown = "<path withheld>" if in_path else relative
        findings += [f"{shown}: {kind}" for kind in in_path]
        text = Path(path).read_bytes().decode("utf-8", errors="replace")
        findings += [f"{shown}:{n}: {kind}" for n, kind in scan_text(text, rules)]
    return findings


# --- what a push would publish ------------------------------------------------
def git(*args: str, ok: tuple = (0,)) -> subprocess.CompletedProcess:
    # Replace refs could make the scanned content differ from the pushed content.
    done = subprocess.run(
        ["git", "--no-replace-objects", "--literal-pathspecs", *args], capture_output=True
    )
    if done.returncode not in ok:
        raise CheckError(f"a git command failed (exit {done.returncode})")
    return done


def out(*args: str) -> str:
    return git(*args).stdout.decode("utf-8", errors="replace")


def tree_entry(revision: str, path: str) -> list:
    """[mode, type, object id, ...] of ``path`` at ``revision``; empty when absent."""
    return git("ls-tree", "-z", revision, "--", path).stdout.split()


def blob(revision: str, path: str) -> str | None:
    """The file's content at ``revision``; None when it is not a file there."""
    entry = tree_entry(revision, path)
    if len(entry) < 3 or entry[1] != b"blob":
        return None
    return out("cat-file", "blob", entry[2].decode("ascii"))


def commit_findings(sha: str, rules: list) -> list[str]:
    """Scan one commit: its object (names, message) and every line it adds."""
    short = sha[:12]
    raw = out("cat-file", "commit", sha)
    findings = [f"commit {short} header or message line {n}: {k}" for n, k in scan_text(raw, rules)]
    parents = out("rev-list", "--parents", "-n", "1", sha).split()[1:]
    changed = git(
        "diff-tree", "-r", "--root", "-m", "--no-renames", "--no-commit-id", "--name-only", "-z", sha
    ).stdout
    for encoded in sorted(set(changed.split(b"\0")) - {b""}):
        path = os.fsdecode(encoded)
        if not tree_entry(sha, path):  # deleted
            continue
        in_path = kinds_in(path, rules)
        shown = "<path withheld>" if in_path else path
        if not any(tree_entry(parent, path) for parent in parents):
            findings += [f"commit {short} {shown} (file name): {kind}" for kind in in_path]
        new = blob(sha, path)
        if new is None:  # a submodule link publishes only its path
            continue
        old = [content for parent in parents if (content := blob(parent, path)) is not None]
        # A line any parent already has is not added by this commit.
        known = {line for content in old for line in content.split("\n")}
        for number, line in enumerate(new.split("\n"), 1):
            if line not in known:
                findings += [f"commit {short} {shown}:{number}: {k}" for k in kinds_in(line, rules)]
    return findings


def ref_findings(local_ref, local_sha, remote_ref, remote_sha, remote, rules):
    """(findings, report lines) for one ref that is being pushed."""
    if set(local_sha) == {"0"}:
        return [], ["deleting a ref publishes nothing"]
    findings = [
        f"ref name: {kind}" for ref in (local_ref, remote_ref) for kind in kinds_in(ref, rules)
    ]
    target = local_sha
    while (object_type := out("cat-file", "-t", target).strip()) == "tag":
        raw = out("cat-file", "tag", target)
        findings += [f"tag {target[:12]} line {n}: {k}" for n, k in scan_text(raw, rules)]
        target = raw.split()[1]  # "object <sha>"
    if object_type != "commit":
        raise CheckError("a pushed ref is not a commit, so it cannot be checked")

    published = [f"--remotes={remote}"]
    if set(remote_sha) != {"0"}:
        if git("cat-file", "-e", f"{remote_sha}^{{commit}}", ok=(0, 1, 128)).returncode == 0:
            published.append(remote_sha)
    commits = out("rev-list", target, "--not", *published).split()
    for sha in commits:
        findings += commit_findings(sha, rules)

    base = "new" if set(remote_sha) == {"0"} else remote_sha[:12]
    count = f"{len(commits)} commit{'' if len(commits) == 1 else 's'}"
    return findings, [f"range {base}..{local_sha[:12]} ({count})", f"head {target}"]


def report(findings: list[str], summary: list[str], names: dict, stream) -> int:
    if findings:
        for finding in findings:
            print(f"prepush: {finding}", file=stream)
        print(f"prepush: REFUSED, {len(findings)} finding(s)", file=stream)
        return 1
    summary = summary + [f"name list entries: {sum(map(len, names.values()))}"]
    summary += [f"pass: {kind}" for kind in (*PATTERNS, *NAME_KINDS)]
    for line in summary:
        print(f"prepush: {line}", file=stream)
    return 0


# --- commands -----------------------------------------------------------------
def hook(remote: str) -> int:
    names = names_from_env()
    rules = compile_rules(names)
    findings: list[str] = []
    summary: list[str] = []
    for line in sys.stdin.read().splitlines():
        if not line.strip():
            continue
        found, lines = ref_findings(*line.split(), remote, rules)
        findings += found
        summary += lines
    return report(findings, summary, names, sys.stderr)


def check_texts(paths: list[str]) -> int:
    if not paths:
        raise CheckError("--text needs at least one file")
    names = names_from_env()
    rules = compile_rules(names)
    findings = []
    for path in paths:
        text = Path(path).read_bytes().decode("utf-8", errors="replace")
        shown = "<path withheld>" if kinds_in(path, rules) else path
        findings += [f"{shown}:{n}: {kind}" for n, kind in scan_text(text, rules)]
    return report(findings, [f"text files checked: {len(paths)}"], names, sys.stdout)


def install() -> int:
    if git("config", "--get", "core.hooksPath", ok=(0, 1)).stdout.strip():
        raise CheckError("core.hooksPath is set; refusing to write into a shared hooks folder")
    target = Path(os.fsdecode(git("rev-parse", "--git-path", "hooks/pre-push").stdout.strip()))
    if target.exists() and HOOK_MARKER not in target.read_text(errors="replace"):
        raise CheckError("another pre-push hook exists; remove or merge it by hand")
    script = shlex.quote(str(Path(__file__).resolve()))
    python = shlex.quote(sys.executable)
    target.parent.mkdir(parents=True, exist_ok=True)
    # A missing script or interpreter exits non-zero, which refuses the push.
    target.write_text(f'#!/bin/sh\n{HOOK_MARKER}\nexec {python} {script} --hook "$@"\n')
    target.chmod(0o755)
    print("prepush: installed as the pre-push hook of this clone")
    return 0


def main(argv: list[str]) -> int:
    try:
        if argv == ["--install"]:
            return install()
        if argv[:1] == ["--text"]:
            return check_texts(argv[1:])
        if argv[:1] == ["--hook"] and len(argv) >= 2:
            return hook(argv[1])
        print(__doc__, file=sys.stderr)
        return 2
    except CheckError as exc:
        print(f"prepush: REFUSED, {exc}", file=sys.stderr)
    except Exception as exc:  # anything unexpected must refuse, not pass
        print(f"prepush: REFUSED, the check could not run ({type(exc).__name__})", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
