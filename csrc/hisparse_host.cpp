// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#ifdef CANN_HISPARSE_HOST_CALLBACK
  #include <ATen/ATen.h>
  #include <torch/library.h>
  #include <torch_npu/csrc/core/npu/NPUStream.h>
  #include <acl/acl.h>
  #include <acl/acl_rt.h>
  #include <sched.h>
  #ifdef _OPENMP
    #include <omp.h>
  #endif
  #include <atomic>
  #include <memory>
  #include <mutex>
  #include <unordered_map>

  #include "attention/hisparse_resolve_residency/op_kernel/resolver_cpu.h"

namespace vllm_ascend::hisparse {
namespace {
using cpu::Group;
using cpu::Inputs;
using cpu::Resolver;

constexpr size_t kTensorCount = 19;
constexpr size_t kAttributeCount = 8;

template <typename T>
T* data(const at::Tensor& tensor) {
  return tensor.numel() ? static_cast<T*>(tensor.data_ptr()) : nullptr;
}

Inputs inputs_from(const std::vector<at::Tensor>& t, at::IntArrayRef a) {
  TORCH_CHECK(t.size() == kTensorCount && a.size() == kAttributeCount,
              "HiSparse Host resolver received an invalid argument count");
  for (size_t i = 0; i < t.size(); ++i) {
    const auto dtype = i == 8 ? at::kShort : (i == 18 ? at::kLong : at::kInt);
    TORCH_CHECK(t[i].device().is_cpu() && t[i].is_contiguous(),
                "HiSparse Host metadata must be contiguous CPU tensors");
    TORCH_CHECK(!t[i].numel() || t[i].scalar_type() == dtype ||
                    (i == 17 && (t[i].scalar_type() == at::kByte || t[i].scalar_type() == at::kBool)),
                "HiSparse Host metadata has an invalid dtype");
  }
  TORCH_CHECK(t[0].dim() == 2 && t[1].dim() == 2 && t[7].dim() == 2 && t[8].sizes() == t[7].sizes(),
              "HiSparse Host input shapes are invalid");
  Inputs in{};
  in.logical = data<int32_t>(t[0]);
  in.table = data<int32_t>(t[1]);
  in.requests = data<int32_t>(t[2]);
  in.states = data<int32_t>(t[3]);
  in.source = data<int32_t>(t[4]);
  in.resident = data<int32_t>(t[5]);
  in.live = data<int32_t>(t[6]);
  in.tags = data<int32_t>(t[7]);
  in.lru = data<int16_t>(t[8]);
  in.physical = data<int32_t>(t[9]);
  in.resolved = data<int32_t>(t[10]);
  in.errors = data<int32_t>(t[11]);
  in.attention = data<int32_t>(t[12]);
  in.counts = data<int32_t>(t[13]);
  in.swapHost = data<int32_t>(t[14]);
  in.swapDevice = data<int32_t>(t[15]);
  in.swaps = data<int32_t>(t[16]);
  in.mask = data<uint8_t>(t[17]);
  in.stats = data<int64_t>(t[18]);
  in.rows = t[0].size(0);
  in.topk = t[0].size(1);
  in.hot = t[7].size(1);
  in.stateRows = t[7].size(0);
  in.tableRows = t[1].size(0);
  in.requestRows = t[3].numel();
  for (size_t i : {size_t(4), size_t(5)}) {
    TORCH_CHECK(!t[i].numel() || t[i].dim() == 2, "HiSparse page tables must be matrices");
  }
  in.sourceRows = in.source ? t[4].size(0) : 0;
  in.sourceCols = in.source ? t[4].size(1) : 0;
  in.residentRows = in.resident ? t[5].size(0) : 0;
  in.residentCols = in.resident ? t[5].size(1) : 0;
  in.hostRows = a[0];
  in.hotBlock = a[1];
  in.sourceBlock = a[2];
  in.residentBlock = a[3];
  in.nullBlock = a[4];
  in.attentionGap = a[5];
  in.unionRows = a[6];
  in.capacity = a[7];
  in.logicalStride = in.topk;
  in.sourceStride = in.sourceCols;
  in.residentStride = in.residentCols;
  in.tableStride = t[1].size(1);
  in.attentionStride = in.attention && t[12].dim() > 1 ? t[12].stride(0) : in.topk;
  in.countsStride = 1;
  in.byteMask = t[17].element_size() == 1;
  TORCH_CHECK(in.rows > 0 && in.topk > 0 && in.rows <= INT32_MAX / in.topk && in.hot >= in.topk && in.hot <= 32768 &&
                  in.hotBlock > 0 && (!in.source || in.sourceBlock > 0) && (!in.resident || in.residentBlock > 0) &&
                  in.hostRows > 0 && in.hostRows <= INT32_MAX && in.unionRows > 0 && in.unionRows <= in.hot &&
                  in.tableStride >= (in.hot + in.hotBlock - 1) / in.hotBlock && in.capacity >= 0,
              "HiSparse Host resolver geometry is invalid");
  for (size_t i : {size_t(9), size_t(10), size_t(14), size_t(15), size_t(17)}) {
    TORCH_CHECK((i != 9 && i != 10 && !t[i].numel()) || t[i].numel() == in.rows * in.topk,
                "HiSparse Host row output has an invalid size");
  }
  TORCH_CHECK(
      !in.attention || (in.attentionStride >= in.topk && t[12].numel() >= (in.rows - 1) * in.attentionStride + in.topk),
      "HiSparse Host attention storage is too small");
  TORCH_CHECK(t[11].numel() == in.rows * 8 && (!in.requests || t[2].numel() == in.rows) &&
                  (!in.live || t[6].numel() == 1) && (!in.counts || t[13].numel() == in.rows) &&
                  (!in.swaps || t[16].numel() == in.rows) && (!in.stats || t[18].numel() == 2),
              "HiSparse Host row metadata has an invalid size");
  return in;
}

int thread_budget(int64_t requested) {
  TORCH_CHECK(requested > 0 && requested <= INT32_MAX, "HiSparse Host thread budget must be positive");
  cpu_set_t affinity;
  const int available = sched_getaffinity(0, sizeof(affinity), &affinity) == 0 ? CPU_COUNT(&affinity) : 1;
  #ifdef _OPENMP
  return std::max<int64_t>(1, std::min<int64_t>(requested, available));
  #else
  return 1;
  #endif
}

void resolve(const Inputs& in, int budget) {
  const int32_t valid = in.live ? std::clamp<int64_t>(*in.live, 0, in.rows) : in.rows;
  std::vector<Group> groups;
  std::vector<int32_t> chains;
  std::unordered_map<int32_t, int32_t> tails;
  for (int32_t row = 0; row < in.rows;) {
    const int32_t request = row < valid ? (in.requests ? in.requests[row] : row) : -1;
    int32_t end = row + 1;
    while (in.requests && end < valid && in.requests[end] == request) ++end;
    int32_t state = request;
    if (in.states) state = request >= 0 && request < in.requestRows ? in.states[request] : -1;
    if (state < 0 || state >= in.stateRows || request < 0 || request >= in.tableRows) state = -1;
    const int32_t index = groups.size();
    groups.push_back({row, end, request, state});
    auto previous = tails.find(state);
    if (previous == tails.end())
      chains.push_back(index);
    else
      groups[previous->second].next = index;
    tails[state] = index;
    row = end;
  }
  const int workers = std::min<int>(budget, chains.size());
  std::atomic<int32_t> next{0};
  // A state chain has one writer. All its nonadjacent groups keep their
  // invocation order, while unrelated states share the bounded worker team.
  #ifdef _OPENMP
    #pragma omp parallel num_threads(workers) if (workers > 1)
  #endif
  {
    // Each OpenMP worker retains only scratch, never request state. Avoid
    // allocating the hash and LRU partition on every layer and decode step.
    thread_local std::vector<int32_t> keys, values, order;
    Resolver resolver{in};
    resolver.keys.swap(keys);
    resolver.values.swap(values);
    resolver.order.swap(order);
    for (int32_t chain = next.fetch_add(1, std::memory_order_relaxed); chain < int32_t(chains.size());
         chain = next.fetch_add(1, std::memory_order_relaxed)) {
      for (int32_t index = chains[chain]; index >= 0; index = groups[index].next) {
        auto& group = groups[index];
        cpu::TranslateGroup(in, group);
        if (group.references) resolver.Resolve(group);
      }
    }
    resolver.keys.swap(keys);
    resolver.values.swap(values);
    resolver.order.swap(order);
  }
  if (in.stats) {
    for (const auto& group : groups) {
      in.stats[0] += in.errors[int64_t(group.first) * 8 + 1];
      in.stats[1] += in.errors[int64_t(group.first) * 8 + 2];
    }
  }
}

struct Payload {
  std::vector<at::Tensor> owners;
  Inputs inputs;
  int threads;
  bool deleteAfterRun;
};
struct Registry {
  aclmdlRI model;
  std::vector<std::unique_ptr<Payload>> payloads;
};
std::mutex& registry_mutex() {
  static auto* mutex = new std::mutex();
  return *mutex;
}
auto& registries() {
  // The runtime can destroy graphs after other static destructors have run.
  static auto* values = new std::unordered_map<aclmdlRI, std::unique_ptr<Registry>>();
  return *values;
}
void destroy_registry(void* value) noexcept {
  auto* registry = static_cast<Registry*>(value);
  std::unique_ptr<Registry> owner;
  {
    std::lock_guard<std::mutex> lock(registry_mutex());
    auto& values = registries();
    const auto it = values.find(registry->model);
    if (it != values.end() && it->second.get() == registry) {
      owner = std::move(it->second);
      values.erase(it);
    }
  }
}
void callback(void* value) noexcept {
  auto* payload = static_cast<Payload*>(value);
  resolve(payload->inputs, payload->threads);
  if (payload->deleteAfterRun) delete payload;
}
}  // namespace

void resolve_host_sync(std::vector<at::Tensor> tensors, at::IntArrayRef attributes, int64_t threads) {
  const auto inputs = inputs_from(tensors, attributes);
  resolve(inputs, thread_budget(threads));
}

void enqueue_resolve_host(std::vector<at::Tensor> tensors, at::IntArrayRef attributes, int64_t threads) {
  const auto inputs = inputs_from(tensors, attributes);
  for (const auto& tensor : tensors) {
    TORCH_CHECK(!tensor.numel() || tensor.is_pinned(), "HiSparse asynchronous Host metadata must be pinned");
  }
  const auto stream = c10_npu::getCurrentNPUStream().stream();
  aclmdlRICaptureStatus status = ACL_MODEL_RI_CAPTURE_STATUS_NONE;
  aclmdlRI model = nullptr;
  TORCH_CHECK(aclmdlRICaptureGetInfo(stream, &status, &model) == ACL_SUCCESS &&
                  status != ACL_MODEL_RI_CAPTURE_STATUS_INVALIDATED,
              "HiSparse Host resolver cannot query graph capture state");
  const bool captured = status == ACL_MODEL_RI_CAPTURE_STATUS_ACTIVE;
  TORCH_CHECK(!captured || model, "HiSparse Host resolver capture has no graph instance");
  auto payload = std::make_unique<Payload>(Payload{std::move(tensors), inputs, thread_budget(threads), !captured});
  auto* raw = payload.get();
  if (captured) {
    std::lock_guard<std::mutex> lock(registry_mutex());
    auto& values = registries();
    auto it = values.find(model);
    if (it == values.end()) {
      auto registry = std::make_unique<Registry>();
      registry->model = model;
      auto* pointer = registry.get();
      it = values.emplace(model, std::move(registry)).first;
      const auto error = aclmdlRIDestroyRegisterCallback(model, destroy_registry, pointer);
      if (error != ACL_SUCCESS) values.erase(it);
      TORCH_CHECK(error == ACL_SUCCESS, "HiSparse Host graph lifetime registration failed: ", error);
    }
    it->second->payloads.push_back(std::move(payload));
  }
  const auto error = aclrtLaunchHostFunc(stream, callback, raw);
  if (error == ACL_SUCCESS && !captured) payload.release();
  TORCH_CHECK(error == ACL_SUCCESS, "HiSparse Host callback launch failed: ", error);
}
}  // namespace vllm_ascend::hisparse

TORCH_LIBRARY_FRAGMENT(_C_ascend, ops) {
  ops.def("hisparse_resolve_residency_cpu(Tensor(a!)[] tensors, int[] attributes, int threads) -> ()");
  ops.impl("hisparse_resolve_residency_cpu", c10::DispatchKey::CompositeExplicitAutograd,
           &vllm_ascend::hisparse::resolve_host_sync);
  ops.def("hisparse_enqueue_residency_host(Tensor(a!)[] tensors, int[] attributes, int threads) -> ()");
  ops.impl("hisparse_enqueue_residency_host", c10::DispatchKey::CompositeExplicitAutograd,
           &vllm_ascend::hisparse::enqueue_resolve_host);
}
#endif  // CANN_HISPARSE_HOST_CALLBACK
