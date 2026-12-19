#pragma once

#include "llm_backend/llm_backend.h"

#include <cstddef>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace impact {

struct RegulatoryTerm {
    std::string term_type;   // "circular_ref", "section_ref", "defined_term", "obligation", "regulator"
    std::string key_text;
    double num_value = 0.0;
    bool has_number = false;
    std::string unit;
    std::string context;
};

struct DocumentFeatures {
    std::string doc_id;
    std::string path;
    std::string filename;
    std::string title;
    std::string doc_hash;
    std::vector<std::string> regulators; // SEBI, RBI, IFSCA, NPCI
    std::vector<RegulatoryTerm> terms;
};

struct GraphNode {
    std::string id;
    std::string label;
    std::string path;
    std::string role; // "new_doc" or "corpus_doc"
    std::vector<std::string> regulators;
};

struct ImpactEdge {
    std::string from_id;
    std::string to_id;
    std::string to_filename;
    std::string relation;     // "CITES_SAME_REF", "SHARES_DEFINED_TERM", "CONTRADICTS_THRESHOLD"
    std::string shared_term;
    std::string previous_value;
    std::string new_value;
    std::string impact_note;
};

struct ImpactReport {
    bool ok = false;
    std::string error;
    DocumentFeatures new_doc;
    std::size_t corpus_docs_indexed = 0;
    std::vector<GraphNode> nodes;
    std::vector<ImpactEdge> edges;
    std::string llm_narrative;
};

/// Deterministic extraction of circular/section refs, defined terms, obligation phrases
/// ("shall not exceed", "within N days", "not later than"), numeric thresholds, and
/// Indian regulatory entities (SEBI, RBI, IFSCA, NPCI).
DocumentFeatures extract_regulatory_features(
    std::string_view doc_id,
    std::string_view path,
    std::string_view title,
    std::string_view doc_hash,
    std::string_view text);

/// Indexes corpus directory into SQLite FTS5 (.cscrape/corpus.db) and propagates impact
/// edges from new_doc_path across affected corpus documents.
ImpactReport analyze_cross_document_impact(
    const std::filesystem::path& new_doc_path,
    const std::filesystem::path& corpus_dir,
    const std::filesystem::path& state_dir = ".cscrape",
    const LlmConfig* llm = nullptr);

/// Serializes dependency graph and impact notes to JSON (`impact_graph.json`).
std::string serialize_impact_graph_json(const ImpactReport& report);

/// Renders human-readable Markdown report (`impact_report.md`).
std::string render_impact_markdown_report(const ImpactReport& report);

/// CLI entry point for `cscrape impact ...`.
int run_impact_cli(int argc, char* argv[]);

} // namespace impact
