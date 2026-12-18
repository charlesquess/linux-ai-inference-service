#!/usr/bin/env python3
import socket
import signal
import subprocess
import sys
import time

exe, model = sys.argv[1:]
with socket.socket() as probe:
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]

server = subprocess.Popen(
    [exe, "--model", model, "--host", "127.0.0.1", "--port", str(port),
     "--workers", "2", "--queue", "2"],
    stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)

def connect():
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(server.stderr.read())
        try:
            return socket.create_connection(("127.0.0.1", port), timeout=2)
        except OSError:
            time.sleep(0.02)
    raise TimeoutError("server did not listen")

def command(stream, text):
    stream.write(text.encode() + b"\n")
    return stream.readline().decode().strip()

try:
    with connect() as sock, sock.makefile("rwb", buffering=0) as sock_file:
        assert command(sock_file, "PING") == "PONG"
        assert command(sock_file, "INFER").startswith("OK value=")
        assert command(sock_file, "STATS").startswith("STATS completed=1")
        assert command(sock_file, "UNKNOWN") == "ERR unknown_command"
        sock.sendall(b"x" * 65 + b"\n")
        assert sock_file.readline().strip() == b"ERR line_too_long"
    for _ in range(80):
        with connect() as sock, sock.makefile("rwb", buffering=0) as stream:
            assert command(stream, "PING") == "PONG"
    with connect() as idle, idle.makefile("rwb", buffering=0) as stream:
        assert command(stream, "PING") == "PONG"
        server.send_signal(signal.SIGTERM)
        assert server.wait(timeout=5) == 0
finally:
    if server.poll() is None:
        server.kill()
        server.wait()
