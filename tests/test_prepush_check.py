"""The installed pre-push hook, exercised with real pushes to a scratch bare repo."""

from __future__ import annotations

import shutil
import subprocess
import sys

import pytest

from conftest import REPO_ROOT

HOST, ACCOUNT, REPO, TASK = "quux-box", "zedacct", "hidden-thing", "TASK-0042"
ENTRIES = [HOST, ACCOUNT, REPO, TASK]
NAME_LIST = f"# private\n[hosts]\n{HOST}\n[account]\n{ACCOUNT}\n[repos]\n{REPO}\n[tasks]\n{TASK}\n"

HOME_PATH = "/ho" + "me/alice/notes"
KEY = "sk-" + "proj-" + "Ab1" * 10
ADDRESS = "100." + "101.102.103"


class Clone:
    def __init__(self, tmp_path):
        self.tmp = tmp_path
        self.work = tmp_path / "work"
        self.bare = tmp_path / "bare.git"
        self.names = tmp_path / "names.txt"
        self.names.write_text(NAME_LIST)
        (self.work / "scripts").mkdir(parents=True)
        shutil.copy(REPO_ROOT / "scripts" / "prepush_check.py", self.work / "scripts")
        self.env = {
            "PATH": "/usr/local/bin:/usr/bin:/bin",
            "HOME": str(tmp_path),
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": "/dev/null",
            "GIT_AUTHOR_NAME": "Sample Author", "GIT_AUTHOR_EMAIL": "a@example.invalid",
            "GIT_COMMITTER_NAME": "Sample Author", "GIT_COMMITTER_EMAIL": "a@example.invalid",
            "FLEETBENCH_PRIVATE_NAMES_FILE": str(self.names),
        }
        self.git("init", "-q", "--bare", str(self.bare), cwd=tmp_path)
        self.git("init", "-q", "-b", "main")
        self.git("remote", "add", "origin", str(self.bare))
        self.commit("base.txt", "base\n")
        self.git("push", "-q", "origin", "main")
        self.install()

    def git(self, *args, cwd=None, check=True, env=None):
        proc = subprocess.run(["git", *args], cwd=cwd or self.work, capture_output=True,
                              text=True, env={**self.env, **(env or {})})
        if check:
            assert proc.returncode == 0, proc.stderr
        return proc

    def script(self, *args):
        return subprocess.run(
            [sys.executable, str(self.work / "scripts" / "prepush_check.py"), *args],
            cwd=self.work, capture_output=True, text=True, env=self.env,
        )

    def install(self):
        proc = self.script("--install")
        assert proc.returncode == 0, proc.stderr

    def commit(self, name, content, message="change", env=None):
        path = self.work / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
        self.git("add", "--", name)
        self.git("commit", "-q", "-m", message, env=env)

    def head(self):
        return self.git("rev-parse", "HEAD").stdout.strip()

    def refs(self):
        return self.git("for-each-ref", cwd=self.bare).stdout

    def push(self, *refspec, env=None):
        return self.git("push", "origin", *(refspec or ["main"]), check=False, env=env)

    def assert_refused(self, *refspec, kind=None, env=None):
        before = self.refs()
        proc = self.push(*refspec, env=env)
        assert proc.returncode != 0, proc.stderr
        assert self.refs() == before
        output = proc.stdout + proc.stderr
        if kind:
            assert f": {kind}" in output, output
        return output


@pytest.fixture
def clone(tmp_path):
    return Clone(tmp_path)


def never_prints(output, *texts):
    lowered = output.lower()
    for text in texts:
        assert text.lower() not in lowered


@pytest.mark.parametrize("text,kind", [
    (HOME_PATH, "home-path"), (KEY, "secrets"), (ADDRESS, "tailnet-address"),
])
def test_added_then_removed_is_still_refused(clone, text, kind):
    clone.commit("notes.txt", f"one\n{text}\n")
    clone.commit("notes.txt", "one\n")
    output = clone.assert_refused(kind=kind)
    assert "notes.txt:2" in output
    never_prints(output, text)


def test_key_in_a_commit_message(clone):
    clone.commit("a.txt", "a\n", message=f"note\n\n{KEY}")
    never_prints(clone.assert_refused(kind="secrets"), KEY)


def test_name_in_a_path(clone):
    clone.commit(f"docs/{HOST}.txt", "a\n")
    never_prints(clone.assert_refused(kind="hosts"), HOST)


def test_name_in_a_message(clone):
    clone.commit("a.txt", "a\n", message=f"fix for {TASK}")
    never_prints(clone.assert_refused(kind="tasks"), TASK)


@pytest.mark.parametrize("field", ["GIT_AUTHOR_NAME", "GIT_COMMITTER_EMAIL"])
def test_name_in_an_author_field(clone, field):
    clone.commit("a.txt", "a\n", env={field: f"{ACCOUNT}@example.invalid"})
    never_prints(clone.assert_refused(kind="account"), ACCOUNT)


def test_name_in_a_branch_name(clone):
    clone.commit("a.txt", "a\n")
    output = clone.assert_refused(f"main:refs/heads/feat/{REPO}", kind="repos")
    # git itself echoes the refspec; the check's own lines must not.
    never_prints("\n".join(l for l in output.splitlines() if l.startswith("prepush")), REPO)


def test_name_in_a_tag_message(clone):
    clone.commit("a.txt", "a\n")
    clone.git("tag", "-a", "v1", "-m", f"built on {HOST}")
    never_prints(clone.assert_refused("v1", kind="hosts"), HOST)


def test_content_added_by_a_merge_resolution(clone):
    clone.git("checkout", "-q", "-b", "side")
    clone.commit("base.txt", "side\n")
    clone.git("checkout", "-q", "main")
    clone.commit("base.txt", "main\n")
    clone.git("merge", "side", check=False)
    clone.commit("base.txt", f"merged {HOME_PATH}\n")
    clone.commit("base.txt", "merged\n")
    clone.assert_refused(kind="home-path")


def test_name_in_a_submodule_path(clone):
    # A submodule entry has no content here, only a path. Added, then removed.
    path = f"vendor/{HOST}"
    clone.git("update-index", "--add", "--cacheinfo", f"160000,{clone.head()},{path}")
    clone.git("commit", "-q", "-m", "add an entry")
    clone.git("update-index", "--force-remove", path)
    clone.git("commit", "-q", "-m", "remove it")
    never_prints(clone.assert_refused(kind="hosts"), HOST)


def test_binary_file_is_scanned(clone):
    clone.commit("blob.bin", f"\0\1{KEY}\0")
    clone.assert_refused(kind="secrets")


@pytest.mark.parametrize("content", [
    None, "", NAME_LIST.replace(f"[tasks]\n{TASK}\n", ""), NAME_LIST.replace(f"{TASK}\n", ""),
    NAME_LIST + "[other]\nx\n", "stray\n" + NAME_LIST,
])
def test_bad_name_list_refuses(clone, content):
    clone.commit("a.txt", "a\n")
    if content is None:
        clone.names.unlink()
    else:
        clone.names.write_text(content)
    assert "name list" in clone.assert_refused()


def test_unset_name_list_refuses(clone):
    clone.commit("a.txt", "a\n")
    clone.assert_refused(env={"FLEETBENCH_PRIVATE_NAMES_FILE": ""})


def test_check_that_cannot_run_refuses(clone):
    clone.commit("a.txt", "a\n")
    (clone.work / "scripts" / "prepush_check.py").unlink()
    clone.assert_refused()


def test_clean_push_succeeds_and_reports(clone):
    base = clone.head()
    clone.commit("a.txt", "a\n")
    head = clone.head()
    proc = clone.push()
    assert proc.returncode == 0, proc.stderr
    assert head in clone.refs()
    output = proc.stdout + proc.stderr
    assert f"range {base[:12]}..{head[:12]} (1 commit)" in output
    assert f"head {head}" in output
    assert "name list entries: 4" in output
    for kind in ("secrets", "home-path", "tailnet-address", "internal-identifier",
                 "hosts", "account", "repos", "tasks"):
        assert f"pass: {kind}" in output
    never_prints(output, *ENTRIES)


def test_new_branch_scans_only_unpublished_commits(clone):
    clone.commit("a.txt", "a\n")
    proc = clone.push("main:refs/heads/topic")
    assert proc.returncode == 0, proc.stderr
    assert "range new.." in proc.stderr and "(1 commit)" in proc.stderr


def test_deleting_a_branch_is_allowed(clone):
    assert clone.push("main:refs/heads/topic").returncode == 0
    assert clone.push(":refs/heads/topic").returncode == 0


@pytest.mark.parametrize("text,ok", [("## Change\n\nAdds a thing.\n", True),
                                     (f"Tested on {HOST}\n", False), (f"see {KEY}\n", False)])
def test_pr_text_file(clone, text, ok):
    body = clone.tmp / "body.md"
    body.write_text(text)
    proc = clone.script("--text", str(body))
    assert (proc.returncode == 0) is ok, proc.stdout + proc.stderr
    never_prints(proc.stdout + proc.stderr, HOST, KEY)
    if ok:
        assert "name list entries: 4" in proc.stdout


def test_install_keeps_an_existing_hook(clone):
    hook = clone.work / ".git" / "hooks" / "pre-push"
    hook.write_text("#!/bin/sh\nexit 0\n")
    proc = clone.script("--install")
    assert proc.returncode != 0
    assert hook.read_text() == "#!/bin/sh\nexit 0\n"


def test_install_refuses_a_shared_hooks_folder(clone):
    shared = clone.tmp / "shared-hooks"
    clone.git("config", "core.hooksPath", str(shared))
    assert clone.script("--install").returncode != 0
    assert not shared.exists()


def test_reinstall_is_allowed(clone):
    clone.install()
