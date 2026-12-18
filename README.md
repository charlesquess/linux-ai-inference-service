# ONNX Runtime behind a bounded queue

What happens when the producer outruns inference? The local benchmark waits
for queue space. The TCP handler uses `try_push` and replies `ERR queue_full`
instead. Both paths use one CPU session per worker, with one intra-op thread.

## Reproduce the worker sweep

Linux, C++17, CMake. The export script needs PyTorch and ONNX. Generate the
64 → 128 → 64 → 16 MLP **before** configuring so CTest finds the TCP test.

```sh
python3 scripts/export_tiny_model.py
bash scripts/fetch_onnxruntime.sh   # Linux x64
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
for workers in 1 2 4; do
  for run in 1 2 3 4 5 6 7; do
    ./build/infer_service --bench 5000 --workers "$workers" --queue 64
  done
done
```

For ARM64, skip the x64 download and pass `-DONNXRUNTIME_ROOT=/path/to/arm64/sdk`
with `include/` and `lib/` underneath.

WSL2 x86-64, ONNX Runtime 1.23.2. Medians of seven runs per configuration:

| Workers | 5,000 tasks (ms) | Successful tasks/s | Worker p99 (µs) |
|---:|---:|---:|---:|
| 1 | 37.25 | 134,214 | 5.6 |
| 2 | 69.40 | 72,044 | 16.3 |
| 4 | 27.15 | 184,142 | 10.7 |

Four workers finished first, but one had the lowest worker p99. The two-worker
dip was observed without CPU affinity; these runs don't identify its cause.
The tiny model makes input generation, wakeups and metrics locking significant
relative to one inference. Repeat with the target model before choosing a pool size.

`elapsed_ms` starts before input generation and stops after the workers drain
the queue and join. It excludes session construction. `p99_ms` times only the
worker's inference call. Neither number measures a TCP round trip. The old
2 ms completion poll is gone; a failed inference now fails the benchmark.

## Try a connection

```sh
./build/infer_service --port 19090 --workers 2 --queue 4
# From another terminal:
python3 scripts/smoke_client.py 127.0.0.1 19090
```

`INFER` generates input locally and returns the first output value. `STATS`
reports successful calls and rejected submissions. A two-second reply timeout
doesn't cancel queued work. `QUIT` closes the connection. SIGTERM stops
accepting clients, waits for handlers, then closes and drains the worker queue.

The server defaults to loopback, limits lines to 64 bytes and handles up to
64 concurrent connections. Latency samples accumulate until shutdown; use
short runs. `tools/rknn_probe.cpp` is a separate board tool, outside this path.
