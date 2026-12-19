#pragma once

#include "common/doc_loader.h"
#include "intel/intel_engine.h"

#include <cstddef>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace provenance {

struct ProvenanceRecord {
    std::string claim;
    std::string quote;
    std::string source_doc;
    std::string version_hash;        // "sha256:..."
    std::string current_version_hash;
    std::size_t page = 1;
    std::string paragraph;           // e.g. "3.2(b)"
    std::size_t char_start = 0;
    std::size_t char_end = 0;
    std::string verified_at;         // ISO8601 UTC
    std::string model = "deterministic-cpp";
    double confidence = 0.0;
    std::string status = "UNVERIFIED"; // "VERIFIED", "STALE", "UNVERIFIED", "MISSING_SOURCE"
};

/// Resolves exact quote location (page, paragraph/section ID, char_offset, SHA-256)
/// against a loaded source document.
ProvenanceRecord verify_claim_against_document(
    std::string_view claim,
    std::string_view quote,
    const common::LoadedDocument& doc,
    std::string_view model_name,
    std::string_view expected_hash = {},
    std::string_view verified_at = {});

/// Attaches provenance chain-of-custody records to extracted findings using loaded docs.
std::vector<ProvenanceRecord> build_provenance_for_findings(
    const std::vector<intel::ExtractedFinding>& findings,
    const std::vector<common::LoadedDocument>& docs,
    std::string_view model_name);

/// Re-verifies every citation in report_jsonl against the current corpus directory/files,
/// flagging STALE citations whenever source document SHA-256 changed or claims fail check.
std::vector<ProvenanceRecord> reverify_report_provenance(
    const std::filesystem::path& report_jsonl,
    const std::filesystem::path& corpus_dir = {},
    std::string_view model_override = {});

/// Serializes provenance records to JSONL (`provenance_audit.jsonl`).
std::string serialize_provenance_jsonl(const std::vector<ProvenanceRecord>& records);

/// CLI entry point for `cscrape verify [--provenance] ...`.
int run_verify_cli(int argc, char* argv[]);

} // namespace provenance
