"""`fleetbench serve-run`: own a local model server for the length of one command.

    fleetbench serve-run --config server.yaml -- <command> [args...]

The server and the command each start in a new process group. Both groups are
stopped when the command ends, when the server dies and when this process gets
SIGINT, SIGTERM, SIGHUP or SIGQUIT. Only those two groups are ever signalled, so
a server this tool did not start is never touched. SIGKILL of this process
cannot be handled and leaves the server running.

Exit codes: 64 bad config or refused argument, 69 port or lock busy, 70 the
server did not start or died. Otherwise the command's own exit code.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import ipaddress
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import yaml

from .providers.local import BASE_URL_VAR
from .providers.openai_compat import _NoRedirect

EX_CONFIG, EX_BUSY, EX_SERVER = 64, 69, 70

LSOF = shutil.which("lsof") or "/usr/sbin/lsof"
NETSTAT = "/usr/sbin/netstat"  # used on macOS; Linux reads /proc/net
PACKAGE_ROOT = Path(__file__).resolve().parent.parent

LOCAL_BIND = ("127.0.0.1", "localhost")
BIND_FLAGS = ("--host", "--bind", "--bind-address")
BIND_KEYS = ("host", "bind", "bind_address")
MODEL_FLAGS = ("-m", "--model", "--model-path", "-md", "--model-draft")


class Refusal(Exception):
    def __init__(self, code: int, reason: str):
        super().__init__(reason)
        self.code = code


# --- config -------------------------------------------------------------------
def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_port(value) -> bool:
    return _is_int(value) and 0 < value < 65536


def _is_text(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _is_command(value) -> bool:
    if isinstance(value, str):
        try:
            return bool(shlex.split(value))
        except ValueError:
            return False
    return isinstance(value, list) and bool(value)


_REQUIRED = {
    "server_cmd": _is_command,
    "port": _is_port,
    "health_path": lambda v: isinstance(v, str) and v.startswith("/"),
    "start_timeout_s": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0,
    "must_be_free_ports": lambda v: isinstance(v, list) and all(map(_is_port, v)),
    "model_id": _is_text,
    "context_window": lambda v: _is_int(v) and v > 0,
    "runtime_version": lambda v: _is_text(v) or isinstance(v, (int, float)),
}


def load_config(path: str) -> dict:
    try:
        cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise Refusal(EX_CONFIG, f"cannot read the config file ({type(exc).__name__})")
    if not isinstance(cfg, dict):
        raise Refusal(EX_CONFIG, "the config file is not a mapping")
    for key, valid in _REQUIRED.items():
        if key not in cfg or not valid(cfg[key]):
            raise Refusal(EX_CONFIG, f"config key {key} is missing or invalid")
    if "hold_lock_path" in cfg and not _is_text(cfg["hold_lock_path"]):
        raise Refusal(EX_CONFIG, "config key hold_lock_path is invalid")
    return cfg


def server_argv(cfg: dict) -> list[str]:
    command = cfg["server_cmd"]
    return shlex.split(command) if isinstance(command, str) else [str(a) for a in command]


def _flag_values(argv: list[str], flags: tuple):
    """Yield (index, prefix, value) for `--flag value` and `--flag=value`."""
    for index, arg in enumerate(argv):
        flag, equals, value = arg.partition("=")
        if flag not in flags:
            continue
        if equals:
            yield index, flag + equals, value
        else:
            yield index + 1, "", argv[index + 1] if index + 1 < len(argv) else ""


def config_hash(cfg: dict) -> str:
    """Hash of the config with each model path cut to its file name.

    A repository-style model name (org/model) is not a path and stays whole.
    """
    argv = server_argv(cfg)
    for index, prefix, value in _flag_values(argv, MODEL_FLAGS):
        if value.startswith(("/", "~", "./", "../")) or os.path.exists(value):
            argv[index] = prefix + os.path.basename(value.rstrip("/"))
    canonical = json.dumps({**cfg, "server_cmd": argv}, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def package_sha(root: Path = PACKAGE_ROOT) -> str:
    """Commit of the checkout that holds this package; `-dirty` with changes."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(root), *args],
            capture_output=True, text=True, timeout=30, check=True, env=env,
        ).stdout.strip()

    try:
        # An installed copy can sit inside some other repository; not our commit.
        if Path(git("rev-parse", "--show-toplevel")).resolve() != root:
            return "unknown"
        head = git("rev-parse", "HEAD")
        return head + ("-dirty" if git("status", "--porcelain") else "")
    except (OSError, subprocess.SubprocessError):
        return "unknown"


# --- what is already running ---------------------------------------------------
def lock_held(path: str) -> bool:
    """Held when any process has the file open. A check that cannot run is held."""
    target = os.path.expanduser(path)
    try:
        os.stat(target)
    except FileNotFoundError:
        return False
    except OSError:
        return True
    try:
        done = subprocess.run(
            [LSOF, "-w", "-t", "--", target], capture_output=True, timeout=30
        )
    except (OSError, subprocess.SubprocessError):
        return True
    # lsof exits 1 with no output when nobody has the file open.
    return not (done.returncode == 1 and not done.stdout and not done.stderr)


def parse_proc_net(text: str) -> list[tuple[str, int]]:
    """Listening (address, port) pairs from Linux /proc/net/tcp or tcp6."""
    found = []
    for line in text.splitlines()[1:]:
        fields = line.split()
        if len(fields) < 4 or fields[3] != "0A":  # 0A is LISTEN
            continue
        address, port = fields[1].split(":")
        raw = bytes.fromhex(address)
        raw = b"".join(raw[i:i + 4][::-1] for i in range(0, len(raw), 4))
        found.append((str(ipaddress.ip_address(raw)), int(port, 16)))
    return found


def parse_netstat(text: str) -> list[tuple[str, int]]:
    """Listening (address, port) pairs from macOS `netstat -an -p tcp`."""
    found = []
    for line in text.splitlines():
        fields = line.split()
        if len(fields) < 6 or fields[-1] != "LISTEN" or not fields[0].startswith("tcp"):
            continue
        host, _, port = fields[3].rpartition(".")
        if not port.isdigit():
            continue
        host = host.split("%")[0]
        if host == "*":
            host = "0.0.0.0" if fields[0] == "tcp4" else "::"
        found.append((host, int(port)))
    return found


def listeners() -> list[tuple[str, int]]:
    """Every listening TCP socket on this machine, whoever owns it."""
    if sys.platform == "darwin":
        done = subprocess.run(
            [NETSTAT, "-an", "-p", "tcp"], capture_output=True, text=True, timeout=30, check=True
        )
        return parse_netstat(done.stdout)
    found = parse_proc_net(Path("/proc/net/tcp").read_text())
    ipv6 = Path("/proc/net/tcp6")
    if ipv6.exists():
        found += parse_proc_net(ipv6.read_text())
    return found


def _listeners_or_refuse(code: int) -> list[tuple[str, int]]:
    try:
        return listeners()
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        raise Refusal(code, f"cannot list listening ports ({type(exc).__name__})")


def is_loopback(address: str) -> bool:
    try:
        ip = ipaddress.ip_address(address)
    except ValueError:
        return False
    return (getattr(ip, "ipv4_mapped", None) or ip).is_loopback


# --- processes ----------------------------------------------------------------
def _signal_group(pgid: int, sig: int) -> bool:
    """False when the group has no process left."""
    try:
        os.killpg(pgid, sig)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass  # macOS reports this for a group of unreaped processes
    return True


def stop_group(proc: subprocess.Popen, grace_s: float = 10.0) -> bool:
    """Stop the process group created for ``proc``. True when it is empty."""
    for sig in (signal.SIGTERM, signal.SIGKILL):
        if not _signal_group(proc.pid, sig):
            break
        deadline = time.monotonic() + grace_s
        while time.monotonic() < deadline:
            proc.poll()  # reap the leader so it does not keep the group alive
            if not _signal_group(proc.pid, 0):
                return True
            time.sleep(0.05)
    proc.poll()
    return not _signal_group(proc.pid, 0)


def _wait_until_healthy(cfg: dict, server: subprocess.Popen, stop: list) -> None:
    """Return when healthy and listening on loopback only, or when ``stop`` fills."""
    port = cfg["port"]
    url = f"http://127.0.0.1:{port}{cfg['health_path']}"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect)
    deadline = time.monotonic() + cfg["start_timeout_s"]
    while not stop:
        if server.poll() is not None:
            raise Refusal(EX_SERVER, "the server exited before it was healthy")
        try:
            with opener.open(url, timeout=max(0.1, min(5.0, deadline - time.monotonic()))):
                healthy = True
        except (OSError, http.client.HTTPException):
            healthy = False
        bound = [a for a, p in _listeners_or_refuse(EX_SERVER) if p == port]
        if not all(map(is_loopback, bound)):
            raise Refusal(
                EX_CONFIG,
                f"server bind address is not localhost: port {port} listens beyond this machine",
            )
        if healthy and bound:
            return
        if time.monotonic() >= deadline:
            raise Refusal(EX_SERVER, "the server was not healthy within start_timeout_s")
        time.sleep(0.1)


# --- the wrapper --------------------------------------------------------------
def _refuse_before_start(cfg: dict, argv: list[str], command: list[str]) -> None:
    named = [value for _, _, value in _flag_values(argv, BIND_FLAGS)]
    named += [str(cfg[key]) for key in BIND_KEYS if key in cfg]
    if any(value not in LOCAL_BIND for value in named):
        raise Refusal(EX_CONFIG, "the bind address in the config is not localhost")
    if not command or shutil.which(command[0]) is None:
        raise Refusal(EX_CONFIG, "no runnable command after --")
    if "hold_lock_path" in cfg and lock_held(cfg["hold_lock_path"]):
        raise Refusal(EX_BUSY, "the hold lock is held")
    used = {port for _, port in _listeners_or_refuse(EX_BUSY)}
    for port in [cfg["port"], *cfg["must_be_free_ports"]]:
        if port in used:
            raise Refusal(EX_BUSY, f"port {port} is already in use")


def serve(cfg: dict, command: list[str]) -> int:
    argv = server_argv(cfg)
    _refuse_before_start(cfg, argv, command)
    exported = {
        BASE_URL_VAR: f"http://127.0.0.1:{cfg['port']}/v1",
        "FLEETBENCH_SERVER_CONFIG_HASH": config_hash(cfg),
        "FLEETBENCH_SHA": package_sha(),
    }

    stop: list[int] = []  # signals received; the loops below check it
    previous = {}
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGQUIT):
        if sig == signal.SIGHUP and signal.getsignal(sig) == signal.SIG_IGN:
            continue  # nohup
        previous[sig] = signal.signal(sig, lambda number, _frame: stop.append(number))

    server = child = None
    try:
        try:
            # Server output goes to stderr: stdout belongs to the command.
            server = subprocess.Popen(
                argv, start_new_session=True, stdin=subprocess.DEVNULL, stdout=2
            )
        except OSError as exc:
            raise Refusal(EX_SERVER, f"the server did not start ({type(exc).__name__})")
        _wait_until_healthy(cfg, server, stop)
        if not stop:
            exported["FLEETBENCH_SERVER_PID"] = str(server.pid)
            try:
                child = subprocess.Popen(
                    command, start_new_session=True, env={**os.environ, **exported}
                )
            except OSError as exc:
                raise Refusal(EX_CONFIG, f"the command did not start ({type(exc).__name__})")
        while not stop:
            code = child.poll()
            if server.poll() is not None:  # checked after the command on purpose
                raise Refusal(EX_SERVER, "the server died while the command was running")
            if code is not None:
                return code if code >= 0 else 128 - code
            time.sleep(0.1)
        return 128 + stop[0]
    finally:
        # The command first, so it never runs on without its server.
        left = [p for p in (child, server) if p is not None and not stop_group(p)]
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        if left:
            raise Refusal(EX_SERVER, "a process group could not be stopped")


def main(argv: list[str]) -> int:
    command: list[str] = []
    if "--" in argv:
        cut = argv.index("--")
        argv, command = argv[:cut], argv[cut + 1:]
    parser = argparse.ArgumentParser(
        prog="fleetbench serve-run",
        usage="%(prog)s --config SERVER_YAML -- command [args...]",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--config", required=True, help="path to the server config YAML")
    parser.error = lambda message: parser.exit(EX_CONFIG, f"{parser.prog}: {message}\n")
    args = parser.parse_args(argv)
    try:
        return serve(load_config(args.config), command)
    except Refusal as exc:
        print(f"serve-run: {exc}", file=sys.stderr)
        return exc.code
