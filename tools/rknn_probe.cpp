#include "rknn_api.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
double percentile(const std::vector<double>& sorted, double p) {
  if (sorted.empty()) return 0;
  const double rank = (p / 100.0) * static_cast<double>(sorted.size() - 1);
  const size_t lo = static_cast<size_t>(std::floor(rank));
  const size_t hi = static_cast<size_t>(std::ceil(rank));
  if (lo == hi) return sorted[lo];
  const double t = rank - static_cast<double>(lo);
  return sorted[lo] * (1 - t) + sorted[hi] * t;
}

std::vector<uint8_t> read_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + path);
  f.seekg(0, std::ios::end);
  const auto size = f.tellg();
  f.seekg(0, std::ios::beg);
  std::vector<uint8_t> data(static_cast<size_t>(size));
  f.read(reinterpret_cast<char*>(data.data()), size);
  return data;
}

void check(int ret, const char* what) {
  if (ret != 0) {
    std::cerr << what << " failed: " << ret << '\n';
    std::exit(1);
  }
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "usage: rknn_bench <model.rknn> [iterations]\n";
    return 1;
  }
  const std::string model_path = argv[1];
  const int iterations = argc > 2 ? std::stoi(argv[2]) : 500;
  const std::vector<uint8_t> model = read_file(model_path);

  rknn_context ctx = 0;
  check(rknn_init(&ctx, const_cast<uint8_t*>(model.data()), static_cast<uint32_t>(model.size()), 0, nullptr), "rknn_init");

  rknn_input_output_num io_num{};
  check(rknn_query(ctx, RKNN_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num)), "query io_num");
  std::cout << "model=" << model_path << " inputs=" << io_num.n_input << " outputs=" << io_num.n_output << '\n';

  std::vector<rknn_tensor_attr> in_attrs(io_num.n_input);
  for (uint32_t i = 0; i < io_num.n_input; ++i) {
    std::memset(&in_attrs[i], 0, sizeof(rknn_tensor_attr));
    in_attrs[i].index = i;
    check(rknn_query(ctx, RKNN_QUERY_INPUT_ATTR, &in_attrs[i], sizeof(rknn_tensor_attr)), "query input attr");
    std::cout << "input[" << i << "] dims=";
    for (uint32_t d = 0; d < in_attrs[i].n_dims; ++d) std::cout << (d ? "x" : "") << in_attrs[i].dims[d];
    std::cout << " fmt=" << in_attrs[i].fmt << " type=" << in_attrs[i].type << " size=" << in_attrs[i].size << '\n';
  }
  std::vector<rknn_tensor_attr> out_attrs(io_num.n_output);
  for (uint32_t i = 0; i < io_num.n_output; ++i) {
    std::memset(&out_attrs[i], 0, sizeof(rknn_tensor_attr));
    out_attrs[i].index = i;
    check(rknn_query(ctx, RKNN_QUERY_OUTPUT_ATTR, &out_attrs[i], sizeof(rknn_tensor_attr)), "query output attr");
    std::cout << "output[" << i << "] dims=";
    for (uint32_t d = 0; d < out_attrs[i].n_dims; ++d) std::cout << (d ? "x" : "") << out_attrs[i].dims[d];
    std::cout << " fmt=" << out_attrs[i].fmt << " type=" << out_attrs[i].type << " size=" << out_attrs[i].size << '\n';
  }

  std::vector<std::vector<uint8_t>> in_bufs(io_num.n_input);
  std::vector<rknn_input> inputs(io_num.n_input);
  for (uint32_t i = 0; i < io_num.n_input; ++i) {
    const uint32_t bytes = in_attrs[i].size_with_stride > in_attrs[i].size ? in_attrs[i].size_with_stride : in_attrs[i].size;
    in_bufs[i].assign(bytes, static_cast<uint8_t>(i));
    std::memset(&inputs[i], 0, sizeof(rknn_input));
    inputs[i].index = i;
    inputs[i].buf = in_bufs[i].data();
    inputs[i].size = bytes;
    inputs[i].pass_through = 0;
    inputs[i].type = RKNN_TENSOR_UINT8;
    inputs[i].fmt = in_attrs[i].fmt;
  }

  std::vector<rknn_output> outputs(io_num.n_output);
  for (uint32_t i = 0; i < io_num.n_output; ++i) {
    std::memset(&outputs[i], 0, sizeof(rknn_output));
    outputs[i].index = i;
    outputs[i].want_float = 0;
    outputs[i].is_prealloc = 0;
  }

  auto run_once = [&]() {
    check(rknn_inputs_set(ctx, io_num.n_input, inputs.data()), "inputs_set");
    check(rknn_run(ctx, nullptr), "run");
    check(rknn_outputs_get(ctx, io_num.n_output, outputs.data(), nullptr), "outputs_get");
    rknn_outputs_release(ctx, io_num.n_output, outputs.data());
  };

  for (int i = 0; i < 10; ++i) run_once();
  std::vector<double> latencies;
  latencies.reserve(iterations);
  const auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < iterations; ++i) {
    const auto t0 = std::chrono::steady_clock::now();
    run_once();
    latencies.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
  }
  const double total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  std::sort(latencies.begin(), latencies.end());
  const double sum = std::accumulate(latencies.begin(), latencies.end(), 0.0);
  std::cout << std::fixed << std::setprecision(3)
            << "iterations=" << iterations << " total_ms=" << total_ms
            << " avg_ms=" << (sum / latencies.size())
            << " p50_ms=" << percentile(latencies, 50)
            << " p95_ms=" << percentile(latencies, 95)
            << " p99_ms=" << percentile(latencies, 99)
            << " max_ms=" << latencies.back()
            << " fps=" << (1000.0 * iterations / total_ms) << '\n';
  rknn_destroy(ctx);
  return 0;
}
