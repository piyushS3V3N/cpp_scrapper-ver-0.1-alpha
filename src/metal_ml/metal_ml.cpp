#include "metal_ml.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

#if CSCRAPE_HAS_MLX
#include <mlx/mlx.h>
#endif

namespace metal_ml {
namespace {

uint64_t fnv1a_hash(std::string_view sv, uint64_t seed = 14695981039346656037ULL) noexcept {
    uint64_t hash = seed;
    for (const char ch : sv) {
        hash ^= static_cast<unsigned char>(ch);
        hash *= 1099511628211ULL;
    }
    return hash;
}

bool is_stopword(std::string_view token) {
    static const std::unordered_set<std::string_view> kStopwords = {
        "the", "and", "for", "that", "with", "this", "from", "are", "was", "were",
        "have", "has", "had", "not", "but", "you", "all", "can", "her", "his",
        "they", "will", "one", "about", "which", "when", "their", "there", "been",
        "more", "who", "into", "than", "its", "also", "only", "other", "such",
        "may", "some", "could", "would", "should", "what", "where", "while",
        "each", "these", "those", "over", "under", "between", "through", "during",
        "before", "after", "above", "below", "very", "just", "most", "like",
        "make", "made", "many", "much", "well", "even", "because", "being",
        "both", "does", "did", "doing", "down", "here", "how", "now", "off",
        "out", "own", "same", "she", "him", "our", "them", "then", "too",
        "use", "used", "using", "way", "why", "any", "get", "got", "new",
        "see", "two", "first", "last", "long", "great", "little", "still",
        "back", "around", "take", "every", "found", "http", "https", "www",
        "com", "org", "html", "net", "edu", "gov", "page", "site", "home",
        "read", "view", "click", "privacy", "policy", "terms", "cookies"
    };
    return kStopwords.find(token) != kStopwords.end();
}

void encode_text_into_row(
    std::string_view text,
    float* row,
    std::size_t dim,
    std::vector<uint8_t>& seen_buckets) {
    if (dim == 0 || text.empty()) return;

    std::fill(seen_buckets.begin(), seen_buckets.end(), 0);
    std::string prev_token;
    std::string cur_token;
    std::size_t pos = 0;

    auto add_signed_feature = [&](uint64_t h, float weight) {
        const std::size_t bucket = static_cast<std::size_t>(h % dim);
        const float sign = ((h >> 63) & 1ULL) ? -1.0f : 1.0f;
        row[bucket] += sign * weight;
        seen_buckets[bucket] = 1;
    };

    while (pos < text.size()) {
        while (pos < text.size() && !std::isalnum(static_cast<unsigned char>(text[pos]))) {
            ++pos;
        }
        if (pos >= text.size()) break;

        cur_token.clear();
        while (pos < text.size() && std::isalnum(static_cast<unsigned char>(text[pos]))) {
            cur_token.push_back(static_cast<char>(
                std::tolower(static_cast<unsigned char>(text[pos]))));
            ++pos;
        }

        if (cur_token.size() >= 2 && !is_stopword(cur_token)) {
            const uint64_t uni_hash = fnv1a_hash(cur_token);
            add_signed_feature(uni_hash, 1.0f);

            if (!prev_token.empty()) {
                const uint64_t bi_hash = fnv1a_hash(cur_token, fnv1a_hash(prev_token) ^ 0x9e3779b97f4a7c15ULL);
                add_signed_feature(bi_hash, 0.75f);
            }
            prev_token = cur_token;
        }
    }

    // Signed sublinear TF scaling preserves collision cancellation across buckets.
    for (std::size_t i = 0; i < dim; ++i) {
        if (row[i] != 0.0f) {
            const float mag = std::log1p(std::abs(row[i]));
            row[i] = (row[i] < 0.0f) ? -mag : mag;
        }
    }
}

std::vector<DocumentSemanticMetrics> extract_metrics_from_similarity_matrix(
    const float* sim_matrix,
    std::size_t rows,
    std::size_t num_docs,
    double duplicate_threshold) {
    std::vector<DocumentSemanticMetrics> metrics(num_docs);
    for (std::size_t d = 0; d < num_docs; ++d) {
        const std::size_t row_idx = d + 1; // row 0 is the query
        DocumentSemanticMetrics& m = metrics[d];

        const float raw_rel = sim_matrix[row_idx]; // sim[0, row_idx]
        m.query_relevance = std::clamp(static_cast<double>(raw_rel), 0.0, 1.0);

        double max_peer = 0.0;
        std::size_t best_peer_rank = 0;
        for (std::size_t prev = 0; prev < d; ++prev) {
            const std::size_t prev_row = prev + 1;
            const double sim = std::clamp(
                static_cast<double>(sim_matrix[row_idx * rows + prev_row]), 0.0, 1.0);
            if (sim > max_peer) {
                max_peer = sim;
                best_peer_rank = prev + 1;
            }
        }
        m.max_peer_similarity = max_peer;
        if (max_peer >= duplicate_threshold && best_peer_rank > 0) {
            m.is_near_duplicate = true;
            m.duplicate_of_rank = best_peer_rank;
        }
    }
    return metrics;
}

#if CSCRAPE_HAS_MLX

bool is_metal_gpu_usable(int* out_gpu_count = nullptr) {
    if (!mlx::core::metal::is_available()) {
        if (out_gpu_count) *out_gpu_count = 0;
        return false;
    }
    const int gpu_cnt = mlx::core::device_count(mlx::core::Device::gpu);
    if (out_gpu_count) *out_gpu_count = gpu_cnt;
    return gpu_cnt > 0;
}

#endif // CSCRAPE_HAS_MLX

} // namespace

MetalDeviceInfo get_device_info() {
    MetalDeviceInfo info_out;
#if CSCRAPE_HAS_MLX
    info_out.mlx_enabled = true;
    info_out.mlx_version = mlx::core::version();
    info_out.metal_available = is_metal_gpu_usable(&info_out.gpu_count);

    const mlx::core::Device dev = info_out.metal_available
        ? mlx::core::Device(mlx::core::Device::gpu, 0)
        : mlx::core::Device(mlx::core::Device::cpu, 0);

    try {
        const auto& dev_info = mlx::core::device_info(dev);
        if (auto it = dev_info.find("device_name"); it != dev_info.end()) {
            if (const auto* s = std::get_if<std::string>(&it->second)) {
                info_out.device_name = *s;
            }
        }
        if (auto it = dev_info.find("architecture"); it != dev_info.end()) {
            if (const auto* s = std::get_if<std::string>(&it->second)) {
                info_out.architecture = *s;
            }
        }
    } catch (...) {
    }
#endif
    return info_out;
}

BatchAnalysisResult analyze_relevance_and_duplicates(
    std::string_view query,
    const std::vector<std::string>& documents,
    double duplicate_threshold,
    std::size_t embedding_dim) {
    BatchAnalysisResult out;
    const std::size_t num_docs = documents.size();
    if (num_docs == 0 || embedding_dim == 0) {
        out.backend = CSCRAPE_HAS_MLX ? "mlx-metal-gpu" : "cpu-fallback";
        return out;
    }

    const std::size_t rows = num_docs + 1;
    std::vector<float> feature_matrix(rows * embedding_dim, 0.0f);
    std::vector<uint8_t> seen_buckets(embedding_dim, 0);
    std::vector<std::size_t> doc_freq(embedding_dim, 0);

    encode_text_into_row(query, feature_matrix.data(), embedding_dim, seen_buckets);
    for (std::size_t b = 0; b < embedding_dim; ++b) {
        doc_freq[b] += seen_buckets[b];
    }

    for (std::size_t i = 0; i < num_docs; ++i) {
        encode_text_into_row(
            documents[i],
            feature_matrix.data() + (i + 1) * embedding_dim,
            embedding_dim,
            seen_buckets);
        for (std::size_t b = 0; b < embedding_dim; ++b) {
            doc_freq[b] += seen_buckets[b];
        }
    }

    // Apply smooth IDF weighting across the batch so shared boilerplate terms are dampened.
    std::vector<float> idf(embedding_dim, 1.0f);
    for (std::size_t b = 0; b < embedding_dim; ++b) {
        idf[b] = static_cast<float>(
            std::log((1.0 + static_cast<double>(rows)) /
                     (1.0 + static_cast<double>(doc_freq[b]))) + 1.0);
    }
    for (std::size_t r = 0; r < rows; ++r) {
        float* row = feature_matrix.data() + r * embedding_dim;
        for (std::size_t b = 0; b < embedding_dim; ++b) {
            row[b] *= idf[b];
        }
    }

    const auto t_start = std::chrono::steady_clock::now();

#if CSCRAPE_HAS_MLX
    if (is_metal_gpu_usable()) {
        try {
            namespace mx = mlx::core;
            const mx::Stream gpu_stream = mx::default_stream(mx::Device::gpu);
            out.backend = "mlx-metal-gpu";

            mx::array x(
                feature_matrix.data(),
                {static_cast<int>(rows), static_cast<int>(embedding_dim)},
                mx::float32);
            mx::array eps(1e-8f);
            mx::array sq = mx::multiply(x, x, gpu_stream);
            mx::array sum_sq = mx::sum(sq, -1, true, gpu_stream);
            mx::array norms = mx::sqrt(sum_sq, gpu_stream);
            mx::array safe_norms = mx::maximum(norms, eps, gpu_stream);
            mx::array x_norm = mx::divide(x, safe_norms, gpu_stream);
            mx::array sim_matrix = mx::matmul(x_norm, mx::transpose(x_norm, gpu_stream), gpu_stream);
            sim_matrix.eval();

            if (const float* sim_ptr = sim_matrix.data<float>(); sim_ptr != nullptr) {
                out.metrics = extract_metrics_from_similarity_matrix(
                    sim_ptr, rows, num_docs, duplicate_threshold);
                const auto t_end = std::chrono::steady_clock::now();
                out.compute_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
                return out;
            }
        } catch (...) {
            // Fall through to CPU fallback on unexpected MLX runtime errors.
        }
    }
#endif

    // Portable CPU fallback when MLX-C is unavailable.
    out.backend = "cpu-fallback";
    for (std::size_t r = 0; r < rows; ++r) {
        float* row = feature_matrix.data() + r * embedding_dim;
        double sq_sum = 0.0;
        for (std::size_t c = 0; c < embedding_dim; ++c) {
            sq_sum += static_cast<double>(row[c]) * row[c];
        }
        const float norm = static_cast<float>(std::max(std::sqrt(sq_sum), 1e-8));
        for (std::size_t c = 0; c < embedding_dim; ++c) {
            row[c] /= norm;
        }
    }

    std::vector<float> sim_cpu(rows * rows, 0.0f);
    for (std::size_t i = 0; i < rows; ++i) {
        for (std::size_t j = 0; j < rows; ++j) {
            double dot = 0.0;
            for (std::size_t k = 0; k < embedding_dim; ++k) {
                dot += static_cast<double>(feature_matrix[i * embedding_dim + k]) *
                       feature_matrix[j * embedding_dim + k];
            }
            sim_cpu[i * rows + j] = static_cast<float>(dot);
        }
    }

    out.metrics = extract_metrics_from_similarity_matrix(
        sim_cpu.data(), rows, num_docs, duplicate_threshold);
    const auto t_end = std::chrono::steady_clock::now();
    out.compute_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    return out;
}

} // namespace metal_ml
