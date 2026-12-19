#pragma once

#include "common/doc_loader.h"

#include <cstddef>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace prefilter {

struct SectorProfile {
    std::vector<std::string> sectors;
    std::vector<std::string> keywords;
    std::vector<std::string> boost_phrases;
};

struct DocumentSection {
    std::size_t index = 0;
    std::string section_id;
    std::string heading;
    std::size_t page = 1;
    std::size_t char_start = 0;
    std::size_t char_end = 0;
    std::string text;
};

struct ScoredSection {
    DocumentSection section;
    double score = 0.0;
    double tfidf_cosine = 0.0;
    double trigger_score = 0.0;
    double numeric_score = 0.0;
    std::vector<std::string> matched_triggers;
    std::vector<std::string> numeric_signals;
};

struct PrefilterResult {
    bool ok = false;
    std::string error;
    std::string source_doc;
    std::string version_hash;
    std::size_t total_sections = 0;
    double elapsed_ms = 0.0;
    std::vector<ScoredSection> top_sections;
};

/// Loads sector keywords and trigger phrases from a JSON profile file.
bool load_sector_profile_json(
    const std::filesystem::path& path,
    const std::vector<std::string>& sectors,
    SectorProfile& out_profile);

/// Builds a profile from sector names + optional extra keywords (even without JSON file).
SectorProfile build_sector_profile(
    const std::vector<std::string>& sectors,
    const SectorProfile* custom = nullptr);

/// Splits raw text (with optional per-page slices) into regulatory sections
/// ("1.1", "3.2(b)", "Annexure A", "Part II", etc.) with 1-based page & offsets.
std::vector<DocumentSection> split_regulatory_sections(
    std::string_view full_text,
    const std::vector<std::string>& page_texts = {});

/// Scores and selects the top-K relevant sections using pure C++ TF-IDF cosine,
/// sector trigger matching, and numeric threshold relevance (zero LLM calls).
PrefilterResult score_and_filter_sections(
    std::string_view source_name,
    std::string_view version_hash,
    std::string_view full_text,
    const std::vector<std::string>& page_texts,
    const SectorProfile& profile,
    std::size_t top_k = 5);

/// High-level helper loading a local document and running deterministic prefilter.
PrefilterResult prefilter_document_file(
    const std::filesystem::path& doc_path,
    const std::vector<std::string>& sectors,
    const std::filesystem::path& profile_path = {},
    std::size_t top_k = 5);

/// Serializes scored sections as JSONL (one JSON object per line).
std::string serialize_prefilter_jsonl(const PrefilterResult& result);

/// CLI entry point for `cscrape prefilter ...`.
int run_prefilter_cli(int argc, char* argv[]);

} // namespace prefilter
