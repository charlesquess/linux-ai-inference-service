#!/usr/bin/env python3
import socket
import sys

host = sys.argv[1] if len(sys.argv) > 1 else "127.0.0.1"
port = int(sys.argv[2]) if len(sys.argv) > 2 else 9090

with socket.create_connection((host, port), timeout=5) as sock:
    f = sock.makefile("rwb", buffering=0)
    for command in [b"PING\n", b"INFER\n", b"INFER\n", b"STATS\n", b"QUIT\n"]:
        if command == b"QUIT\n":
            sock.sendall(command)
            break
        sock.sendall(command)
        print(f.readline().decode().strip())
