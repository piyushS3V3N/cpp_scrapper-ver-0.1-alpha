#pragma once

#include "intel/intel_engine.h"
#include "llm_backend/llm_backend.h"

#include <cstddef>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace chain {

struct TrackedVersionRecord {
    int version_num = 0;
    std::string doc_hash;
    std::string filename;
    std::string stored_path;
    std::string title;
    std::string published_at;
    std::size_t word_count = 0;
    std::string ingested_at;
};

struct VersionTransition {
    int from_version = 0;
    int to_version = 0;
    std::string from_hash;
    std::string to_hash;
    std::string to_filename;
    std::vector<std::string> added_metrics;
    std::vector<std::string> removed_metrics;
    std::vector<std::string> added_clauses;
    std::vector<std::string> removed_clauses;
};

struct ClausePoint {
    int version_num = 0;
    double value = 0.0;
    std::string raw_value;
    std::string unit;
    std::string snippet;
};

enum class TrajectoryType {
    Stable,
    MonotonicallyIncreasing,
    MonotonicallyDecreasing,
    Oscillating
};

struct ClauseTrendSummary {
    std::string clause_key;
    std::string section_id;
    std::string unit;
    std::vector<ClausePoint> points;
    TrajectoryType trajectory = TrajectoryType::Stable;
    bool anomaly_flagged = false;
    double z_score = 0.0;
    int anomaly_version = 0;
    std::string anomaly_reason;
};

struct ChainTrackReport {
    bool ok = false;
    std::string error;
    std::string source_key;
    std::size_t versions_ingested = 0;
    std::vector<TrackedVersionRecord> versions;
    std::vector<VersionTransition> transitions;
    std::vector<ClauseTrendSummary> trends;
    std::string llm_narrative;
};

/// Returns human-readable trajectory label.
std::string trajectory_to_string(TrajectoryType t);

/// Evaluates trajectory classification and >2-sigma anomaly detection for a numeric sequence.
ClauseTrendSummary analyze_clause_series(
    std::string_view clause_key,
    std::string_view section_id,
    std::string_view unit,
    std::vector<ClausePoint> points);

/// Runs deterministic temporal chain tracking over a local directory/file or URL,
/// storing SHA-256 deduplicated versions in `.cscrape/chain.db` and `.cscrape/corpus/`.
ChainTrackReport track_document_chain(
    std::string_view url_or_dir,
    std::string_view interval = "weekly",
    std::size_t max_versions = 0,
    const std::filesystem::path& state_dir = ".cscrape",
    const LlmConfig* llm = nullptr);

/// Serializes one JSON object per version transition (`v_{n-1} -> v_n`) with anomaly metadata.
std::string serialize_transitions_jsonl(const ChainTrackReport& report);

/// Renders a Markdown trajectory & anomaly report across all tracked versions.
std::string render_chain_markdown_report(const ChainTrackReport& report);

/// CLI entry point for `cscrape chain ...`.
int run_chain_cli(int argc, char* argv[]);

} // namespace chain
