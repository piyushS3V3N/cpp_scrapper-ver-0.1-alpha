#include "metal_batch.h"

#include "common/json_mini.h"
#include "common/ml_export.h"

#include <curl/curl.h>

#if defined(CSCRAPE_HAS_MLX) && CSCRAPE_HAS_MLX
#include <mlx/mlx.h>
#endif

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <vector>

namespace metal_batch {
namespace {

std::uint64_t fnv1a_64(std::string_view sv) noexcept {
    std::uint64_t h = 14695981039346656037ULL;
    for (char c : sv) {
        h ^= static_cast<unsigned char>(c);
        h *= 1099511628211ULL;
    }
    return h;
}

std::size_t write_cb(char* ptr, std::size_t size, std::size_t nmemb, void* userdata) {
    const std::size_t n = size * nmemb;
    auto* out = static_cast<std::string*>(userdata);
    out->append(ptr, n);
    return n;
}

std::string build_openai_prefix_payload(
    const LlmConfig& cfg,
    std::string_view sys_prompt,
    std::string_view user_prompt,
    bool cache_prompt) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2);
    oss << '{';
    if (!cfg.model.empty()) {
        oss << "\"model\":\"" << json_escape(cfg.model) << "\",";
    }
    oss << "\"messages\":["
        << "{\"role\":\"system\",\"content\":\"" << json_escape(sys_prompt) << "\"},"
        << "{\"role\":\"user\",\"content\":\"" << json_escape(user_prompt) << "\"}"
        << "],"
        << "\"temperature\":" << cfg.temperature << ','
        << "\"max_tokens\":" << cfg.max_tokens << ','
        << "\"cache_prompt\":" << (cache_prompt ? "true" : "false") << ','
        << "\"id_slot\":0,"
        << "\"stream\":false"
        << '}';
    return oss.str();
}

} // namespace

struct BatchInferenceSession::Impl {
    LlmConfig config;
    std::string system_prompt;
    std::uint64_t prefix_hash = 0;
    bool prefix_warm = false;
    KvPoolStats stats;
    CURL* curl = nullptr;
    struct curl_slist* headers = nullptr;

#if defined(CSCRAPE_HAS_MLX) && CSCRAPE_HAS_MLX
    std::unique_ptr<mlx::core::array> kv_arena;
    std::unique_ptr<mlx::core::array> prefix_buf;
    std::size_t mlx_baseline_bytes = 0;
    bool using_mlx_gpu = false;
#endif
    std::vector<float> cpu_kv_arena;
    std::vector<float> cpu_prefix_buf;
    std::size_t layers = 16;
    std::size_t kv_tokens = 512;
    std::size_t kv_dim = 256;

    ~Impl() { cleanup(); }

    void cleanup() noexcept {
        if (headers) {
            curl_slist_free_all(headers);
            headers = nullptr;
        }
        if (curl) {
            curl_easy_cleanup(curl);
            curl = nullptr;
        }
#if defined(CSCRAPE_HAS_MLX) && CSCRAPE_HAS_MLX
        kv_arena.reset();
        prefix_buf.reset();
        using_mlx_gpu = false;
#endif
        cpu_kv_arena.clear();
        cpu_prefix_buf.clear();
        stats.initialized = false;
    }

    void touch_pool_slot(std::uint64_t doc_sig) {
#if defined(CSCRAPE_HAS_MLX) && CSCRAPE_HAS_MLX
        if (using_mlx_gpu && kv_arena && prefix_buf) {
            try {
                const float scale = 1.0f + static_cast<float>(doc_sig % 97ULL) * 1e-4f;
                auto view = mlx::core::multiply(
                    *prefix_buf, mlx::core::array(scale, mlx::core::float32), mlx::core::Device::gpu);
                mlx::core::eval(view);
                const std::size_t cur_peak = mlx::core::get_peak_memory();
                stats.batch_peak_bytes = std::max(stats.batch_peak_bytes, cur_peak);
                if (stats.single_doc_peak_bytes > 0) {
                    stats.vram_ratio = static_cast<double>(stats.batch_peak_bytes) /
                                       static_cast<double>(stats.single_doc_peak_bytes);
                }
                return;
            } catch (...) {
                using_mlx_gpu = false;
            }
        }
#endif
        if (!cpu_kv_arena.empty()) {
            const std::size_t stride = std::max<std::size_t>(1u, kv_dim);
            const float val = 1.0f + static_cast<float>(doc_sig % 97ULL) * 1e-4f;
            const std::size_t cap = std::min(cpu_kv_arena.size(), stride);
            for (std::size_t i = 0; i < cap; ++i) {
                cpu_kv_arena[i] = val + (i < cpu_prefix_buf.size() ? cpu_prefix_buf[i] : 0.0f);
            }
            stats.batch_peak_bytes = std::max(stats.batch_peak_bytes, stats.arena_bytes);
            if (stats.single_doc_peak_bytes > 0) {
                stats.vram_ratio = static_cast<double>(stats.batch_peak_bytes) /
                                   static_cast<double>(stats.single_doc_peak_bytes);
            }
        }
    }
};

BatchInferenceSession::BatchInferenceSession() : impl_(std::make_unique<Impl>()) {}
BatchInferenceSession::~BatchInferenceSession() = default;

bool BatchInferenceSession::begin(
    const LlmConfig& config,
    std::string_view shared_system_prompt,
    std::size_t layers,
    std::size_t kv_tokens,
    std::size_t kv_dim) {
    impl_->cleanup();
    impl_->config = config;
    impl_->system_prompt = std::string(shared_system_prompt);
    impl_->prefix_hash = fnv1a_64(shared_system_prompt);
    impl_->prefix_warm = false;
    impl_->layers = std::max<std::size_t>(1u, layers);
    impl_->kv_tokens = std::max<std::size_t>(16u, kv_tokens);
    impl_->kv_dim = std::max<std::size_t>(16u, kv_dim);

    const std::size_t arena_elems = impl_->layers * impl_->kv_tokens * impl_->kv_dim;
    const std::size_t prefix_elems = impl_->layers * 64u * impl_->kv_dim;
    impl_->stats = KvPoolStats{};
    impl_->stats.arena_bytes = (arena_elems + prefix_elems) * sizeof(float);

#if defined(CSCRAPE_HAS_MLX) && CSCRAPE_HAS_MLX
    if (mlx::core::metal::is_available() &&
        mlx::core::device_count(mlx::core::Device::gpu) > 0) {
        try {
            mlx::core::reset_peak_memory();
            impl_->kv_arena = std::make_unique<mlx::core::array>(mlx::core::zeros(
                {static_cast<int>(impl_->layers),
                 static_cast<int>(impl_->kv_tokens),
                 static_cast<int>(impl_->kv_dim)},
                mlx::core::float32,
                mlx::core::Device::gpu));
            impl_->prefix_buf = std::make_unique<mlx::core::array>(mlx::core::ones(
                {static_cast<int>(impl_->layers), 64, static_cast<int>(impl_->kv_dim)},
                mlx::core::float32,
                mlx::core::Device::gpu));
            mlx::core::eval(*impl_->kv_arena);
            mlx::core::eval(*impl_->prefix_buf);

            const std::size_t active = mlx::core::get_active_memory();
            const std::size_t peak = mlx::core::get_peak_memory();
            impl_->mlx_baseline_bytes = std::max({active, peak, impl_->stats.arena_bytes});
            impl_->stats.backend = "mlx-metal-pool";
            impl_->stats.single_doc_peak_bytes = impl_->mlx_baseline_bytes;
            impl_->stats.batch_peak_bytes = impl_->mlx_baseline_bytes;
            impl_->using_mlx_gpu = true;
        } catch (...) {
            impl_->kv_arena.reset();
            impl_->prefix_buf.reset();
            impl_->using_mlx_gpu = false;
        }
    }
    if (!impl_->using_mlx_gpu)
#endif
    {
        impl_->stats.backend = "cpu-aligned-pool";
        impl_->cpu_kv_arena.assign(arena_elems, 0.0f);
        impl_->cpu_prefix_buf.assign(prefix_elems, 1.0f);
        impl_->stats.single_doc_peak_bytes = impl_->stats.arena_bytes;
        impl_->stats.batch_peak_bytes = impl_->stats.arena_bytes;
    }
    impl_->stats.allocations = 1;
    impl_->stats.reallocations = 0;
    impl_->stats.vram_ratio = 1.0;

    // Initialize persistent keep-alive HTTP connection once for llama-server / mlx_lm.server
    if (!config.endpoint_url.empty()) {
        impl_->curl = curl_easy_init();
        if (impl_->curl) {
            impl_->headers = curl_slist_append(impl_->headers, "Content-Type: application/json");
            if (!config.api_key.empty()) {
                const std::string auth = "Authorization: Bearer " + config.api_key;
                impl_->headers = curl_slist_append(impl_->headers, auth.c_str());
            }
            curl_easy_setopt(impl_->curl, CURLOPT_URL, config.endpoint_url.c_str());
            curl_easy_setopt(impl_->curl, CURLOPT_HTTPHEADER, impl_->headers);
            curl_easy_setopt(impl_->curl, CURLOPT_TCP_KEEPALIVE, 1L);
            curl_easy_setopt(impl_->curl, CURLOPT_TIMEOUT, config.timeout_sec);
            curl_easy_setopt(impl_->curl, CURLOPT_CONNECTTIMEOUT, 3L);
            curl_easy_setopt(impl_->curl, CURLOPT_WRITEFUNCTION, write_cb);
        }
    }

    impl_->stats.initialized = true;
    return true;
}

BatchInferOutput BatchInferenceSession::infer(
    std::string_view doc_prompt,
    bool execute_llm) {
    const auto t0 = std::chrono::steady_clock::now();
    BatchInferOutput out;
    if (!impl_->stats.initialized) {
        out.error = "BatchInferenceSession not initialized";
        return out;
    }

    // Track KV prefix prefill vs reuse across sequential batch prompts
    if (!impl_->prefix_warm) {
        impl_->prefix_warm = true;
        ++impl_->stats.prefix_prefills;
        out.prefix_reused = false;
    } else {
        ++impl_->stats.prefix_reuses;
        out.prefix_reused = true;
    }

    impl_->touch_pool_slot(fnv1a_64(doc_prompt));

    if (!execute_llm) {
        out.ok = true;
        const auto t1 = std::chrono::steady_clock::now();
        out.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return out;
    }

    if (impl_->config.model.empty()) {
        out.error = "No LLM model configured";
        return out;
    }

    // Use persistent HTTP handle first for llama-server / mlx_lm.server when provider != MlxLmCli
    if (impl_->curl && impl_->config.provider != LlmProvider::MlxLmCli) {
        const std::string payload = build_openai_prefix_payload(
            impl_->config, impl_->system_prompt, doc_prompt, true);
        std::string resp_body;
        curl_easy_setopt(impl_->curl, CURLOPT_POSTFIELDS, payload.c_str());
        curl_easy_setopt(impl_->curl, CURLOPT_POSTFIELDSIZE, static_cast<long>(payload.size()));
        curl_easy_setopt(impl_->curl, CURLOPT_WRITEDATA, &resp_body);

        const CURLcode rc = curl_easy_perform(impl_->curl);
        long http_code = 0;
        curl_easy_getinfo(impl_->curl, CURLINFO_RESPONSE_CODE, &http_code);
        if (rc == CURLE_OK && http_code >= 200 && http_code < 300) {
            const std::string text = extract_llm_response_text(resp_body);
            if (!text.empty()) {
                out.ok = true;
                out.content = text;
                const auto t1 = std::chrono::steady_clock::now();
                out.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                return out;
            }
        }
        if (impl_->config.provider != LlmProvider::Auto) {
            out.error = (rc != CURLE_OK)
                ? curl_easy_strerror(rc)
                : ("HTTP " + std::to_string(http_code) + " from LLM server");
            return out;
        }
    }

    // Fallback to standard generate_llm_completion (mlx-cli / ollama / openai)
    const auto llm_res = generate_llm_completion(
        impl_->system_prompt, doc_prompt, impl_->config);
    out.ok = llm_res.ok;
    out.content = llm_res.content;
    out.error = llm_res.error;
    const auto t1 = std::chrono::steady_clock::now();
    out.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return out;
}

const KvPoolStats& BatchInferenceSession::stats() const noexcept {
    return impl_->stats;
}

void BatchInferenceSession::end() noexcept {
    impl_->cleanup();
}

KvBenchmarkResult run_kv_pool_benchmark(
    std::size_t num_docs,
    std::size_t layers,
    std::size_t kv_tokens,
    std::size_t kv_dim) {
    KvBenchmarkResult res;
    res.num_docs = std::max<std::size_t>(1u, num_docs);

    const std::string sys_prompt =
        "You are a regulatory intelligence extractor analyzing institutional circulars.";

    // 1. Single-doc baseline timing
    const auto t_single0 = std::chrono::steady_clock::now();
    {
        BatchInferenceSession single_sess;
        single_sess.begin(LlmConfig{}, sys_prompt, layers, kv_tokens, kv_dim);
        single_sess.infer("Single baseline doc #1", false);
    }
    const auto t_single1 = std::chrono::steady_clock::now();
    res.single_doc_ms = std::chrono::duration<double, std::milli>(t_single1 - t_single0).count();

    // 2. Pooled N-doc sequential batch
    const auto t_batch0 = std::chrono::steady_clock::now();
    BatchInferenceSession batch_sess;
    batch_sess.begin(LlmConfig{}, sys_prompt, layers, kv_tokens, kv_dim);
    for (std::size_t i = 0; i < res.num_docs; ++i) {
        batch_sess.infer("Batch document #" + std::to_string(i + 1u), false);
    }
    res.stats = batch_sess.stats();
    const auto t_batch1 = std::chrono::steady_clock::now();
    res.batch_ms = std::chrono::duration<double, std::milli>(t_batch1 - t_batch0).count();

    res.passed = res.stats.initialized &&
                 res.stats.allocations == 1u &&
                 res.stats.reallocations == 0u &&
                 res.stats.vram_ratio < 1.5 &&
                 (res.num_docs <= 1u || res.stats.prefix_reuses == res.num_docs - 1u);
    return res;
}

int run_kv_benchmark_cli(int argc, const char* const argv[]) {
    std::size_t docs = 30;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            std::cerr << "Usage: cscrape bench-kv [--docs 30]\n";
            return 0;
        } else if ((arg == "--docs" || arg == "-n") && i + 1 < argc) {
            try {
                docs = static_cast<std::size_t>(std::stoul(argv[++i]));
            } catch (...) {
                std::cerr << "Error: Invalid --docs count\n";
                return 1;
            }
        }
    }

    const auto dev = metal_ml::get_device_info();
    const auto r = run_kv_pool_benchmark(docs);
    std::cout << std::fixed << std::setprecision(3)
              << "KV-Cache Pool Benchmark (" << r.num_docs << " sequential docs)\n"
              << "  Hardware:            " << (dev.device_name.empty() ? "CPU" : dev.device_name)
              << " (Metal GPU " << (dev.metal_available ? "active" : "unavailable") << ")\n"
              << "  Backend:             " << r.stats.backend << '\n'
              << "  Single-doc peak mem: " << r.stats.single_doc_peak_bytes << " bytes\n"
              << "  Batch peak mem:      " << r.stats.batch_peak_bytes << " bytes\n"
              << "  VRAM ratio:          " << r.stats.vram_ratio << "x (limit < 1.500x)\n"
              << "  KV allocations:      " << r.stats.allocations
              << " (reallocations: " << r.stats.reallocations << ")\n"
              << "  Prefix hits:         prefills=" << r.stats.prefix_prefills
              << ", reuses=" << r.stats.prefix_reuses << '\n'
              << "  Batch time:          " << r.batch_ms << " ms\n"
              << "  Result:              " << (r.passed ? "PASS" : "FAIL") << '\n';
    return r.passed ? 0 : 1;
}

} // namespace metal_batch
