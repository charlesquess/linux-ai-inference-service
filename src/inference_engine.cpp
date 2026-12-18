#include "inference_engine.hpp"

#include <onnxruntime_cxx_api.h>

#include <cstdint>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace demo {
namespace {

std::vector<int64_t> resolve_shape(const std::vector<int64_t>& shape) {
  std::vector<int64_t> out = shape;
  for (auto& dim : out) {
    if (dim <= 0) dim = 1;  // fixed batch=1 fallback for dynamic dimensions in this demo
  }
  return out;
}

std::size_t element_count(const std::vector<int64_t>& shape) {
  return static_cast<std::size_t>(
      std::accumulate(shape.begin(), shape.end(), int64_t{1}, std::multiplies<int64_t>()));
}

}  // namespace

struct InferenceEngine::Impl {
  Ort::Env env;
  Ort::Session session;
  std::string input_name;
  std::string output_name;
  std::vector<int64_t> input_shape;
  std::vector<int64_t> output_shape;
  Ort::MemoryInfo memory_info;

  Impl(const std::string& model_path, int intra_op_threads)
      : env(ORT_LOGGING_LEVEL_WARNING, "linux-ai-inference-service"),
        session(env, model_path.c_str(), make_options(intra_op_threads)),
        memory_info(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)) {
    Ort::AllocatorWithDefaultOptions allocator;
    if (session.GetInputCount() < 1 || session.GetOutputCount() < 1) {
      throw std::runtime_error("model must have at least one input and one output");
    }
    {
      auto name = session.GetInputNameAllocated(0, allocator);
      input_name = name.get();
      input_shape = resolve_shape(
          session.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape());
    }
    {
      auto name = session.GetOutputNameAllocated(0, allocator);
      output_name = name.get();
      output_shape = resolve_shape(
          session.GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape());
    }
  }

  static Ort::SessionOptions make_options(int intra_op_threads) {
    Ort::SessionOptions options;
    options.SetIntraOpNumThreads(intra_op_threads);
    options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    return options;
  }
};

InferenceEngine::InferenceEngine(const std::string& model_path, int intra_op_threads)
    : impl_(std::make_unique<Impl>(model_path, intra_op_threads)) {}

InferenceEngine::~InferenceEngine() = default;

std::size_t InferenceEngine::input_size() const {
  return element_count(impl_->input_shape);
}

std::vector<float> InferenceEngine::run(const std::vector<float>& input) const {
  if (input.size() != input_size()) {
    throw std::runtime_error("input size mismatch: model expects " +
                             std::to_string(input_size()) + ", got " +
                             std::to_string(input.size()));
  }

  std::vector<float> mutable_input = input;
  std::vector<Ort::Value> inputs;
  inputs.push_back(Ort::Value::CreateTensor<float>(
      impl_->memory_info, mutable_input.data(), mutable_input.size(),
      impl_->input_shape.data(), impl_->input_shape.size()));

  const char* input_names[] = {impl_->input_name.c_str()};
  const char* output_names[] = {impl_->output_name.c_str()};
  auto outputs = impl_->session.Run(Ort::RunOptions{nullptr}, input_names, inputs.data(),
                                    inputs.size(), output_names, 1);
  if (outputs.empty()) throw std::runtime_error("ONNX Runtime returned no outputs");
  auto info = outputs[0].GetTensorTypeAndShapeInfo();
  const std::size_t count = info.GetElementCount();
  const float* data = outputs[0].GetTensorMutableData<float>();
  return std::vector<float>(data, data + count);
}

}  // namespace demo
