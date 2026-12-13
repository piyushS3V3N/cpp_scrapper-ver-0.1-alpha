#pragma once

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace metal_ml {

struct MetalDeviceInfo {
    bool mlx_enabled = false;
    bool metal_available = false;
    std::string mlx_version;
    std::string device_name;
    std::string architecture;
    int gpu_count = 0;
};

struct DocumentSemanticMetrics {
    double query_relevance = 0.0;      // Cosine similarity to search query in [0, 1]
    double max_peer_similarity = 0.0;  // Max cosine similarity to earlier documents
    bool is_near_duplicate = false;
    std::size_t duplicate_of_rank = 0; // 1-based rank of matching earlier doc, or 0
};

struct BatchAnalysisResult {
    std::string backend; // "mlx-metal-gpu", "mlx-cpu", or "cpu-fallback"
    double compute_ms = 0.0;
    std::vector<DocumentSemanticMetrics> metrics;
};

/// Queries Apple Metal / MLX-C availability and device properties.
MetalDeviceInfo get_device_info();

/// Encodes query + documents via hashed TF features and computes L2-normalized
/// cosine similarity on Apple Metal GPU (via mlx-c) when available.
BatchAnalysisResult analyze_relevance_and_duplicates(
    std::string_view query,
    const std::vector<std::string>& documents,
    double duplicate_threshold = 0.85,
    std::size_t embedding_dim = 4096);

} // namespace metal_ml
