#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace demo {

// Small RAII wrapper around ONNX Runtime C++ API.
// Each worker owns its own engine/session, so inference runs are isolated by worker.
class InferenceEngine {
 public:
  explicit InferenceEngine(const std::string& model_path, int intra_op_threads = 1);
  ~InferenceEngine();

  InferenceEngine(const InferenceEngine&) = delete;
  InferenceEngine& operator=(const InferenceEngine&) = delete;

  std::size_t input_size() const;
  std::vector<float> run(const std::vector<float>& input) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace demo
