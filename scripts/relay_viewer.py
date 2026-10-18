#!/usr/bin/env python3
"""Forward loopback HTTP through steps in an existing Slurm allocation.

The login node's listener is reached over the authenticated laptop SSH session.
Slurm carries each connection to the compute node; compute-node SSH is unused.
"""

import argparse
import os
import selectors
import signal
import socket
import socketserver
import subprocess
import sys
import threading


def bridge_stdio(port):
    with socket.create_connection(("127.0.0.1", port), timeout=10) as upstream:
        upstream.settimeout(None)
        with selectors.DefaultSelector() as selector:
            selector.register(sys.stdin.fileno(), selectors.EVENT_READ, "stdin")
            selector.register(upstream, selectors.EVENT_READ, "upstream")
            while True:
                for key, _ in selector.select():
                    if key.data == "stdin":
                        data = os.read(sys.stdin.fileno(), 65536)
                        if data:
                            upstream.sendall(data)
                        else:
                            selector.unregister(sys.stdin.fileno())
                            upstream.shutdown(socket.SHUT_WR)
                    else:
                        data = upstream.recv(65536)
                        if not data:
                            return
                        sys.stdout.buffer.write(data)
                        sys.stdout.buffer.flush()


def serve(job_id, port):
    active = set()
    lock = threading.Lock()
    slots = threading.Semaphore(8)
    stopping = threading.Event()

    class Handler(socketserver.BaseRequestHandler):
        def handle(self):
            with slots:
                with lock:
                    if stopping.is_set():
                        return
                    child = subprocess.Popen(
                        [
                            "srun", "--quiet", "--overlap", "--exact",
                            "--jobid=" + job_id, "--nodes=1", "--ntasks=1",
                            "--cpus-per-task=1", sys.executable,
                            os.path.abspath(__file__), "--stdio", "--port", str(port),
                        ],
                        stdin=self.request.fileno(), stdout=self.request.fileno(),
                    )
                    active.add(child)
                try:
                    child.wait()
                finally:
                    with lock:
                        active.discard(child)

    class Server(socketserver.ThreadingTCPServer):
        daemon_threads = True
        block_on_close = False

    def stop(signum, frame):
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    with Server(("127.0.0.1", 0), Handler) as server:
        print("SMARTCUT_RELAY", server.server_address[1], flush=True)
        try:
            server.serve_forever(poll_interval=0.2)
        finally:
            with lock:
                stopping.set()
                children = list(active)
            for child in children:
                child.terminate()
            for child in children:
                try:
                    child.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--job", help="Existing Slurm job owned by this session")
    mode.add_argument("--stdio", action="store_true")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if args.job is not None and (not args.job.isdigit() or int(args.job) <= 0):
        parser.error("--job must be a positive job ID")
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    if args.stdio:
        bridge_stdio(args.port)
    else:
        serve(args.job, args.port)
