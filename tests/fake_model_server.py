"""A stand-in model server for the wrapper tests. It loads nothing.

It starts one child process (so cleanup of the whole process group is testable),
answers the health path, and can be told to misbehave.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import socketserver
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--model", default="")
    parser.add_argument("--pidfile", required=True)
    parser.add_argument("--mode", default="ok", choices=["ok", "exit", "unhealthy", "die"])
    parser.add_argument("--die-file", default="")
    parser.add_argument("--listen-all", action="store_true")
    parser.add_argument("--second-listener", default="", help="address of one more listener")
    args = parser.parse_args()

    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
    Path(args.pidfile).write_text(json.dumps({"server": os.getpid(), "child": child.pid}))
    print("fake server log line", flush=True)
    if args.mode == "exit":
        return 1

    status = 503 if args.mode == "unhealthy" else 200

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(status if self.path == "/health" else 404)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *a):
            pass

    class Server(ThreadingHTTPServer):
        # Even when told to listen on all addresses, serve this machine only.
        def verify_request(self, request, client_address):
            return client_address[0].startswith("127.")

        def server_bind(self):
            socketserver.TCPServer.server_bind(self)  # skip getfqdn: 35 s on some Macs
            self.server_name, self.server_port = self.server_address[:2]

    if args.second_listener:  # on another port; it never accepts, so it serves no one
        extra = socket.socket()
        extra.bind((args.second_listener, 0))
        extra.listen()

    server = Server(("0.0.0.0" if args.listen_all else "127.0.0.1", args.port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    while True:
        if args.die_file and os.path.exists(args.die_file):
            os._exit(1)
        time.sleep(0.05)


if __name__ == "__main__":
    raise SystemExit(main())
