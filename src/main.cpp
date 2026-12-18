#include "bounded_queue.hpp"
#include "inference_engine.hpp"
#include "metrics.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstring>
#include <future>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using demo::BoundedQueue;
using demo::InferenceEngine;
using demo::LatencyMetrics;
using demo::LatencySummary;

volatile sig_atomic_t g_stop = 0;

void handle_signal(int) { g_stop = 1; }

struct Options {
  std::string model_path = "models/tiny_mlp.onnx";
  std::string host = "0.0.0.0";
  int port = 9090;
  int workers = 2;
  std::size_t queue_capacity = 64;
  std::size_t bench_messages = 0;
};

struct InferResult {
  float value = 0.0f;
  double latency_ms = 0.0;
};

struct Task {
  std::vector<float> input;
  std::function<void(InferResult)> on_done;
};

struct ServiceState {
  explicit ServiceState(std::size_t capacity) : queue(capacity) {}
  BoundedQueue<Task> queue;
  LatencyMetrics metrics;
  std::atomic<std::size_t> dropped{0};
  std::vector<std::unique_ptr<InferenceEngine>> engines;
};

std::vector<float> make_input(std::size_t size, int seed) {
  std::vector<float> input(size);
  for (std::size_t i = 0; i < size; ++i) {
    input[i] = std::sin(static_cast<float>(seed + static_cast<int>(i))) * 0.5f;
  }
  return input;
}

long read_rss_kb() {
  std::ifstream status("/proc/self/status");
  std::string line;
  while (std::getline(status, line)) {
    if (line.rfind("VmRSS:", 0) == 0) {
      std::istringstream iss(line.substr(6));
      long kb = 0;
      iss >> kb;
      return kb;
    }
  }
  return -1;
}

void print_summary(const std::string& label, const ServiceState& state, double elapsed_ms,
                   std::size_t total, double fps) {
  const LatencySummary s = state.metrics.summary();
  std::cout << std::fixed << std::setprecision(4) << "[" << label << "] total=" << total
            << " elapsed_ms=" << elapsed_ms << " fps=" << fps
            << " dropped=" << state.dropped.load() << " rss_kb=" << read_rss_kb()
            << " avg_ms=" << s.avg_ms << " p50_ms=" << s.p50_ms << " p95_ms=" << s.p95_ms
            << " p99_ms=" << s.p99_ms << " max_ms=" << s.max_ms << '\n';
}

std::vector<std::thread> start_workers(const std::shared_ptr<ServiceState>& state) {
  std::vector<std::thread> threads;
  threads.reserve(state->engines.size());
  for (std::size_t idx = 0; idx < state->engines.size(); ++idx) {
    threads.emplace_back([state, idx] {
      Task task;
      while (state->queue.pop(task)) {
        const auto start = std::chrono::steady_clock::now();
        try {
          const auto output = state->engines[idx]->run(task.input);
          const double ms =
              std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
                  .count();
          state->metrics.add(ms);
          if (task.on_done) {
            task.on_done({output.empty() ? 0.0f : output[0], ms});
          }
        } catch (const std::exception& error) {
          std::cerr << "[worker " << idx << "] inference failed: " << error.what() << '\n';
          if (task.on_done) task.on_done({-1.0f, 0.0});
        }
      }
    });
  }
  return threads;
}

void build_engines(const std::shared_ptr<ServiceState>& state, const Options& options) {
  for (int i = 0; i < options.workers; ++i) {
    state->engines.push_back(std::make_unique<InferenceEngine>(options.model_path, 1));
  }
}

int run_benchmark(const Options& options) {
  auto state = std::make_shared<ServiceState>(options.queue_capacity);
  build_engines(state, options);
  const std::size_t input_size = state->engines.front()->input_size();
  auto workers = start_workers(state);

  const std::size_t total = options.bench_messages;
  std::atomic<std::size_t> completed{0};
  const auto start = std::chrono::steady_clock::now();
  for (std::size_t i = 0; i < total; ++i) {
    Task task;
    task.input = make_input(input_size, static_cast<int>(i));
    task.on_done = [&completed](InferResult) { completed.fetch_add(1); };
    if (!state->queue.push(std::move(task))) {
      std::cerr << "queue closed before benchmark completed\n";
      break;
    }
  }
  while (completed.load() < total) {
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
  const double elapsed_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  state->queue.close();
  for (auto& t : workers) t.join();
  const double fps = elapsed_ms > 0 ? (static_cast<double>(total) / elapsed_ms) * 1000.0 : 0.0;
  print_summary("benchmark", *state, elapsed_ms, total, fps);
  return 0;
}

bool send_all(int fd, const std::string& data) {
  std::size_t sent = 0;
  while (sent < data.size()) {
    const ssize_t n = ::send(fd, data.data() + sent, data.size() - sent, MSG_NOSIGNAL);
    if (n <= 0) return false;
    sent += static_cast<std::size_t>(n);
  }
  return true;
}

std::string trim_cr(std::string line) {
  while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ')) {
    line.pop_back();
  }
  return line;
}

void handle_client(int fd, std::shared_ptr<ServiceState> state, std::size_t input_size) {
  std::string buffer;
  char chunk[1024];
  int request_seed = 1;
  while (true) {
    const ssize_t n = ::recv(fd, chunk, sizeof(chunk), 0);
    if (n <= 0) break;
    buffer.append(chunk, static_cast<std::size_t>(n));
    std::size_t pos = 0;
    while ((pos = buffer.find('\n')) != std::string::npos) {
      std::string line = trim_cr(buffer.substr(0, pos));
      buffer.erase(0, pos + 1);
      if (line.empty()) continue;
      if (line == "PING") {
        if (!send_all(fd, "PONG\n")) goto done;
      } else if (line == "QUIT") {
        goto done;
      } else if (line == "INFER") {
        auto promise = std::make_shared<std::promise<InferResult>>();
        auto future = promise->get_future();
        Task task;
        task.input = make_input(input_size, request_seed++);
        task.on_done = [promise](InferResult result) { promise->set_value(result); };
        if (!state->queue.try_push(std::move(task))) {
          state->dropped.fetch_add(1);
          if (!send_all(fd, "ERR queue_full\n")) goto done;
          continue;
        }
        if (future.wait_for(std::chrono::seconds(2)) != std::future_status::ready) {
          if (!send_all(fd, "ERR timeout\n")) goto done;
          continue;
        }
        const InferResult result = future.get();
        std::ostringstream out;
        out << std::fixed << std::setprecision(6) << "OK value=" << result.value
            << " latency_ms=" << std::setprecision(3) << result.latency_ms << '\n';
        if (!send_all(fd, out.str())) goto done;
      } else if (line == "STATS") {
        const auto s = state->metrics.summary();
        std::ostringstream out;
        out << std::fixed << std::setprecision(3) << "STATS completed=" << s.count
            << " dropped=" << state->dropped.load() << " avg_ms=" << s.avg_ms
            << " p50_ms=" << s.p50_ms << " p95_ms=" << s.p95_ms << " p99_ms=" << s.p99_ms
            << '\n';
        if (!send_all(fd, out.str())) goto done;
      } else {
        if (!send_all(fd, "ERR unknown_command\n")) goto done;
      }
    }
  }
done:
  ::close(fd);
}

int run_server(const Options& options) {
  auto state = std::make_shared<ServiceState>(options.queue_capacity);
  build_engines(state, options);
  const std::size_t input_size = state->engines.front()->input_size();
  auto workers = start_workers(state);

  const int listen_fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (listen_fd < 0) {
    std::perror("socket");
    return 1;
  }
  int yes = 1;
  ::setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(static_cast<uint16_t>(options.port));
  if (::inet_pton(AF_INET, options.host.c_str(), &addr.sin_addr) != 1) {
    std::cerr << "invalid host: " << options.host << '\n';
    ::close(listen_fd);
    return 1;
  }
  if (::bind(listen_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
    std::perror("bind");
    ::close(listen_fd);
    return 1;
  }
  if (::listen(listen_fd, 128) < 0) {
    std::perror("listen");
    ::close(listen_fd);
    return 1;
  }

  std::signal(SIGINT, handle_signal);
  std::signal(SIGTERM, handle_signal);
  std::cout << "listening on " << options.host << ":" << options.port
            << " workers=" << options.workers << " queue=" << options.queue_capacity
            << " input_size=" << input_size << std::endl;

  const auto start = std::chrono::steady_clock::now();
  while (!g_stop) {
    pollfd pfd{listen_fd, POLLIN, 0};
    const int ready = ::poll(&pfd, 1, 200);
    if (ready <= 0) continue;
    sockaddr_in peer{};
    socklen_t peer_len = sizeof(peer);
    const int client_fd = ::accept(listen_fd, reinterpret_cast<sockaddr*>(&peer), &peer_len);
    if (client_fd < 0) continue;
    std::thread(handle_client, client_fd, state, input_size).detach();
  }

  ::close(listen_fd);
  state->queue.close();
  for (auto& t : workers) t.join();
  const double elapsed_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  const std::size_t completed = state->metrics.summary().count;
  print_summary("server", *state, elapsed_ms, completed,
                elapsed_ms > 0 ? (static_cast<double>(completed) / elapsed_ms) * 1000.0 : 0.0);
  return 0;
}

Options parse_options(int argc, char** argv) {
  Options opts;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) throw std::runtime_error("missing value for " + arg);
      return argv[++i];
    };
    if (arg == "--model") opts.model_path = next();
    else if (arg == "--host") opts.host = next();
    else if (arg == "--port") opts.port = std::stoi(next());
    else if (arg == "--workers") opts.workers = std::stoi(next());
    else if (arg == "--queue") opts.queue_capacity = static_cast<std::size_t>(std::stoul(next()));
    else if (arg == "--bench") opts.bench_messages = static_cast<std::size_t>(std::stoull(next()));
    else if (arg == "--help" || arg == "-h") {
      std::cout << "Usage: infer_service [--model path] [--workers N] [--queue N] "
                   "[--port N] [--bench N]\n";
      std::exit(0);
    } else {
      throw std::runtime_error("unknown argument: " + arg);
    }
  }
  if (opts.workers <= 0) throw std::runtime_error("--workers must be > 0");
  if (opts.queue_capacity == 0) throw std::runtime_error("--queue must be > 0");
  return opts;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Options options = parse_options(argc, argv);
    if (options.bench_messages > 0) return run_benchmark(options);
    return run_server(options);
  } catch (const std::exception& error) {
    std::cerr << "fatal: " << error.what() << '\n';
    return 1;
  }
}
