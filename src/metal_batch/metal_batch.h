#pragma once

#include "llm_backend/llm_backend.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>

namespace metal_batch {

struct KvPoolStats {
    bool initialized = false;
    std::string backend;              // "mlx-metal-pool" or "cpu-aligned-pool"
    std::size_t arena_bytes = 0;
    std::size_t single_doc_peak_bytes = 0;
    std::size_t batch_peak_bytes = 0;
    double vram_ratio = 1.0;          // batch_peak_bytes / single_doc_peak_bytes
    std::size_t allocations = 0;      // should stay 1 across whole batch
    std::size_t reallocations = 0;    // should stay 0 across sequential prompts
    std::size_t prefix_prefills = 0;  // 1 when shared system prompt prefilled once
    std::size_t prefix_reuses = 0;    // N-1 hits across N docs sharing system prompt
};

struct BatchInferOutput {
    bool ok = false;
    bool prefix_reused = false;
    std::string content;
    std::string error;
    double elapsed_ms = 0.0;
};

struct KvBenchmarkResult {
    bool passed = false;
    std::size_t num_docs = 30;
    KvPoolStats stats;
    double single_doc_ms = 0.0;
    double batch_ms = 0.0;
};

/// Single-context GPU/CPU KV buffer arena + persistent HTTP/LLM batch session.
/// Allocates KV cache buffers ONCE per batch, pools sequential slots without per-doc
/// reallocation, and prefills shared system prompts once for KV prefix reuse.
class BatchInferenceSession {
public:
    BatchInferenceSession();
    ~BatchInferenceSession();

    BatchInferenceSession(const BatchInferenceSession&) = delete;
    BatchInferenceSession& operator=(const BatchInferenceSession&) = delete;

    /// Initializes the KV buffer pool once and records/prefills the shared system prompt.
    bool begin(
        const LlmConfig& config,
        std::string_view shared_system_prompt,
        std::size_t layers = 16,
        std::size_t kv_tokens = 512,
        std::size_t kv_dim = 256);

    /// Runs a serialized single-context inference using the pooled KV buffer and cached prefix.
    /// When no live LLM server is configured/reachable, updates KV pool slots deterministically
    /// cleanly so pooling/prefix behavior can still be profiled or tested.
    BatchInferOutput infer(
        std::string_view doc_prompt,
        bool execute_llm = true);

    const KvPoolStats& stats() const noexcept;
    void end() noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

/// Benchmarks 1-doc baseline vs N-doc pooled KV execution (default N=30) to verify
/// < 1.5x peak VRAM ratio and 0 per-document KV reallocations.
KvBenchmarkResult run_kv_pool_benchmark(
    std::size_t num_docs = 30,
    std::size_t layers = 16,
    std::size_t kv_tokens = 512,
    std::size_t kv_dim = 256);

/// CLI entry point for `cscrape bench-kv [--docs 30]`.
int run_kv_benchmark_cli(int argc, const char* const argv[]);

} // namespace metal_batch
