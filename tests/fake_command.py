"""A stand-in wrapped command: records what it sees, starts a child, then ends."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--pidfile", required=True)
parser.add_argument("--exit", type=int, default=0)
parser.add_argument("--sleep", type=float, default=0.0)
parser.add_argument("--touch", default="")
args = parser.parse_args()

child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
env = {k: v for k, v in os.environ.items() if k.startswith("FLEETBENCH_")}
tmp = Path(args.pidfile + ".tmp")
tmp.write_text(json.dumps({"command": os.getpid(), "child": child.pid, "env": env}))
tmp.replace(args.pidfile)
print("command output", flush=True)
if args.touch:
    Path(args.touch).touch()
time.sleep(args.sleep)
raise SystemExit(args.exit)
