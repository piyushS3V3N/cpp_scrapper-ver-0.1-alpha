#pragma once

#include "chain/chain_tracker.h"
#include "impact/impact_engine.h"
#include "intel/intel_engine.h"
#include "llm_backend/llm_backend.h"
#include "metal_batch/metal_batch.h"
#include "prefilter/section_prefilter.h"
#include "provenance/provenance.h"

#include <cstddef>
#include <filesystem>
#include <string>
#include <vector>

namespace batch {

struct BatchConfig {
    std::filesystem::path source_dir;
    std::filesystem::path corpus_dir;
    std::filesystem::path state_dir = ".cscrape";
    std::filesystem::path output_dir = "./reports";
    std::filesystem::path profile_path;
    std::vector<std::string> sectors;
    std::size_t top_k = 5;
    std::size_t workers = 0; // 0 = auto hardware_concurrency
    LlmConfig llm;
    bool show_progress = true;
};

struct BatchError {
    std::filesystem::path path;
    std::string stage;
    std::string error;
};

struct BatchDocResult {
    bool ok = false;
    std::filesystem::path path;
    std::string filename;
    std::string sha256;
    double extract_ms = 0.0;
    double prefilter_ms = 0.0;
    double llm_ms = 0.0;
    double total_ms = 0.0;
    std::vector<prefilter::ScoredSection> top_sections;
    std::vector<impact::ImpactEdge> impact_edges;
    std::vector<intel::ExtractedFinding> findings;
    std::vector<provenance::ProvenanceRecord> provenance;
};

struct BatchReport {
    std::size_t total_files = 0;
    std::size_t succeeded = 0;
    std::size_t failed = 0;
    double total_elapsed_ms = 0.0;
    metal_batch::KvPoolStats kv_stats;
    std::vector<BatchDocResult> documents;
    std::vector<BatchError> errors;
    std::filesystem::path xlsx_path;
    std::filesystem::path jsonl_path;
    std::filesystem::path md_path;
    std::filesystem::path errors_path;
};

/// Orchestrates all 6 pipeline stages across a directory of documents:
/// parallel CPU extract+prefilter -> serialized chain + impact + Metal KV batch LLM
/// -> provenance chain-of-custody -> Excel, JSONL, Markdown, and error isolation logs.
BatchReport run_batch_pipeline(const BatchConfig& config);

/// CLI entry point for `cscrape batch ...`.
int run_batch_cli(int argc, char* argv[]);

} // namespace batch
