#pragma once

#include "html_parsing.h"
#include "llm_backend.h"
#include "pattern_analysis.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace intel {

struct IntelChunk {
    std::size_t source_index = 0; // 1-based source index
    std::string source_title;
    std::string publication_date;
    std::string source_url;
    std::string text;
    bool is_table = false;
    double score = 0.0;
};

struct PrefilterStats {
    std::size_t total_input_bytes = 0;
    std::size_t total_chunks = 0;
    std::size_t deduped_chunks = 0;
    std::size_t selected_chunks = 0;
    std::size_t selected_bytes = 0;
    double reduction_pct = 0.0;
};

struct ExtractedFinding {
    std::string key_date;
    std::string issuer;
    std::string domain;
    std::string topic;
    std::string quantitative_impact;
    std::string change_status = "NEW";
    std::string verbatim_quote;
    bool quote_verified = false;
    std::string source_title;
    std::string publication_date;
    std::string source_url;
};

struct ChangeAlert {
    std::string severity = "MEDIUM";
    std::string category;
    std::string summary;
    std::string previous_value;
    std::string current_value;
    std::string verbatim_quote;
    bool quote_verified = false;
    std::string source_title;
    std::string source_url;
};

struct SnapshotEntry {
    std::string url;
    std::string title;
    std::string published_at;
    std::uint64_t content_hash = 0;
    std::vector<std::string> metrics;
    std::vector<std::string> key_sentences;
};

struct CorpusSnapshot {
    std::string query;
    std::string captured_at_iso8601;
    std::vector<SnapshotEntry> entries;
};

struct SourceDiff {
    std::string url;
    std::string title;
    std::string status; // "NEW", "UPDATED", "REMOVED", "UNCHANGED"
    std::vector<std::string> added_metrics;
    std::vector<std::string> removed_metrics;
    std::vector<std::string> added_sentences;
    std::vector<std::string> removed_sentences;
};

struct IntelReport {
    PrefilterStats prefilter;
    std::vector<IntelChunk> selected_chunks;
    std::vector<SourceDiff> diffs;
    std::vector<ExtractedFinding> findings;
    std::vector<ChangeAlert> change_alerts;
    bool llm_used = false;
    std::string llm_model;
    std::string llm_provider;
    std::string llm_error;
};

/// Formats structured HTML tables into compact pipe-delimited Markdown/ASCII text.
std::string format_document_tables(const ExtractedDocument& doc);

/// High-speed C++ chunker, deduplicator, and keyword/regex pre-filter for large
/// PDFs, regulatory filings, and nested HTML tables prior to LLM invocation.
std::vector<IntelChunk> prefilter_intel_chunks(
    const std::vector<CorpusDocumentInput>& docs,
    const std::vector<std::string>& user_filters,
    std::size_t max_chunks = 24,
    std::size_t chunk_chars = 1800,
    PrefilterStats* out_stats = nullptr);

/// Builds a serializable snapshot of the current corpus for change-detection diff tracking.
CorpusSnapshot build_corpus_snapshot(
    std::string_view query,
    std::string_view timestamp_iso8601,
    const std::vector<CorpusDocumentInput>& docs);

/// Saves a corpus snapshot as JSON for future baseline comparisons.
bool save_snapshot_json(const CorpusSnapshot& snapshot, const std::filesystem::path& path);

/// Loads a previously saved baseline snapshot JSON file.
std::optional<CorpusSnapshot> load_snapshot_json(const std::filesystem::path& path);

/// Computes deterministic per-source diffs between a prior baseline and current run.
std::vector<SourceDiff> compute_corpus_diffs(
    const CorpusSnapshot& baseline,
    const CorpusSnapshot& current);

/// Builds a strict JSON-schema prompt mandating verbatim quotes, document titles,
/// publication dates, direct URLs, and change-detection analysis.
std::string build_intel_extraction_prompt(
    std::string_view query,
    const std::vector<IntelChunk>& chunks,
    const std::vector<SourceDiff>& diffs);

/// Parses strict LLM JSON output and verifies every verbatim_quote against actual
/// source text in C++ (backfilling authoritative title/date/URL metadata).
bool parse_and_verify_intel_json(
    std::string_view raw_llm_output,
    const std::vector<CorpusDocumentInput>& docs,
    std::vector<ExtractedFinding>& out_findings,
    std::vector<ChangeAlert>& out_alerts);

/// Deterministic C++ extractor used offline or as fallback when no LLM JSON is produced.
void extract_deterministic_intel_findings(
    const std::vector<CorpusDocumentInput>& docs,
    const std::vector<IntelChunk>& chunks,
    const std::vector<SourceDiff>& diffs,
    std::vector<ExtractedFinding>& out_findings,
    std::vector<ChangeAlert>& out_alerts);

/// End-to-end intelligence pipeline (pre-filter -> diff -> optional LLM -> verify/fallback).
IntelReport run_intel_pipeline(
    std::string_view query,
    const std::vector<CorpusDocumentInput>& docs,
    const std::vector<std::string>& user_filters,
    const CorpusSnapshot* baseline,
    const LlmConfig& llm_config,
    std::size_t max_chunks = 24,
    std::size_t chunk_chars = 1800);

} // namespace intel
