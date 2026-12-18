# Linux AI Inference Service (C++17 + ONNX Runtime)

A small Linux C++ inference service prototype built to practice/demonstrate the kind of systems work relevant to edge-AI runtime roles:

- C++17 + **ONNX Runtime C++ API**
- Bounded multi-producer / multi-consumer queue with backpressure
- Per-worker ONNX Runtime session (`intra_op_num_threads=1`)
- TCP line protocol: `PING`, `INFER`, `STATS`, `QUIT`
- Overload shedding (`try_push` → `ERR queue_full`), graceful shutdown on `SIGINT`/`SIGTERM`
- p50/p95/p99 latency metrics and RSS reporting

> Status: personal demo / prototype. The included `tiny_mlp.onnx` is a synthetic model used to isolate queue/thread/ONNX Runtime overhead; it is not a production model.

## Architecture

```text
TCP clients
   │  accept + per-connection handler threads
   ▼
BoundedQueue<Task>  (mutex + condition_variable, capacity N)
   │  try_push / blocking push, close semantics
   ▼
Worker 0..N-1  ──►  InferenceEngine (Ort::Session per worker)
   │                      │
   │                      └─► ONNX Runtime CPU inference
   ▼
callback → promise/response or benchmark counter
```

Key files:

- `include/bounded_queue.hpp` — bounded MPMC queue with close/backpressure semantics
- `include/inference_engine.hpp` / `src/inference_engine.cpp` — ONNX Runtime C++ wrapper
- `include/metrics.hpp` — thread-safe latency collection and percentile summary
- `src/main.cpp` — CLI, worker pool, TCP server, benchmark mode, signal handling
- `tests/bounded_queue_test.cpp` — queue capacity/close wake-up tests

## Build

```bash
# 1) Export the synthetic benchmark model (requires torch + onnx/protobuf)
python3 scripts/export_tiny_model.py

# 2) Fetch official ONNX Runtime Linux x64 C++ package into third_party/onnxruntime
bash scripts/fetch_onnxruntime.sh

# 3) Build + test
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

Tested in WSL2 Ubuntu 22.04, GCC 11.4, ONNX Runtime 1.23.2.

## Run

### Benchmark mode

```bash
./build/infer_service --model models/tiny_mlp.onnx --bench 5000 --workers 1 --queue 64
./build/infer_service --model models/tiny_mlp.onnx --bench 5000 --workers 4 --queue 64
```

Measured in WSL2 Ubuntu 22.04 (synthetic tiny MLP; numbers show queue/thread/ORT overhead, not real model performance):

```text
workers=1: total=5000 elapsed_ms=42.6743 fps=117166.5299 dropped=0 avg_ms=0.0040 p50_ms=0.0030 p95_ms=0.0073 p99_ms=0.0081 max_ms=1.7567
workers=4: total=5000 elapsed_ms=40.5768 fps=123223.1985 dropped=0 avg_ms=0.0054 p50_ms=0.0027 p95_ms=0.0064 p99_ms=0.0107 max_ms=2.1471
```

### RK3588 aarch64 actual run (2026-12-18)

Built and ran on `ok3588` (RK3588, Ubuntu 22.04.5 aarch64, Linux 6.1.84, 16 GB RAM, GCC 11.4, ONNX Runtime aarch64 1.23.2; device had no CMake, built directly with `g++`):

```text
bounded_queue tests passed

workers=1: total=5000 elapsed_ms=69.7667 fps=71667.4010 dropped=0 rss_kb=23660 avg_ms=0.0117 p50_ms=0.0084 p95_ms=0.0417 p99_ms=0.0420 max_ms=0.3368
workers=2: total=5000 elapsed_ms=29.1498 fps=171527.8164 dropped=0 rss_kb=23520 avg_ms=0.0091 p50_ms=0.0090 p95_ms=0.0099 p99_ms=0.0105 max_ms=0.2066
workers=4: total=5000 elapsed_ms=38.2586 fps=130689.6046 dropped=0 rss_kb=24128 avg_ms=0.0239 p50_ms=0.0105 p95_ms=0.0425 p99_ms=0.0455 max_ms=0.3039
```

TCP smoke on RK3588 (`smoke_client.py`): `PONG`, `INFER` twice, `STATS` returned; worker-side latency ~0.21 ms on first requests (includes session warm-up). ONNX Runtime prints a harmless `GPU device discovery failed ... /sys/class/drm/card1/device/vendor` warning on RK3588; this demo explicitly uses the CPU execution provider.

Note: the tiny MLP is intentionally synthetic; the numbers mostly measure queue/thread/ONNX Runtime CPU overhead, not large-model inference throughput.

### Optional RK3588 NPU/RKNN C API probe

`tools/rknn_probe.cpp` is a separate small C++ probe that uses the Rockchip RKNN C API (`rknn_api.h`, `librknnrt`) to load an RKNN model, query input/output attrs and run repeated on-device inference with p50/p95/p99 latency reporting. The model file is **not** included in this repository (bring your own licensed RKNN model).

```bash
g++ -O2 -std=c++17 tools/rknn_probe.cpp -I/path/to/rknn_api.h -lrknnrt -o rknn_probe
./rknn_probe /path/to/model.rknn 500
```

This probe was also built/run on the RK3588 test device during local validation (private model not committed).

### TCP server mode

```bash
./build/infer_service --model models/tiny_mlp.onnx --port 19090 --workers 2 --queue 4
# another terminal:
python3 scripts/smoke_client.py 127.0.0.1 19090
```

Sample session:

```text
PONG
OK value=0.040183 latency_ms=2.762
OK value=0.018660 latency_ms=0.063
STATS completed=2 dropped=0 avg_ms=1.413 p50_ms=1.413 p95_ms=2.627 p99_ms=2.735
```

## Notes / limitations

- CPU ONNX Runtime only in this demo; model input/output shape is resolved for batch=1 for simplicity.
- One ONNX Runtime session per worker gives simple isolation; a production runtime would consider shared sessions, memory pools, zero-copy input, dynamic batching and backend-specific execution providers.
- TCP server is line-based and unauthenticated; it exists to demonstrate accept/handler threads, queue backpressure and graceful shutdown.
- The tiny MLP is intentionally small; use a real model for meaningful inference latency benchmarks.
