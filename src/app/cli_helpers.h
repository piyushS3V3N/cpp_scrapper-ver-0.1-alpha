#pragma once

#include "intel/intel_engine.h"
#include "llm_backend/llm_backend.h"
#include "sentiment_analysis/sentiment_analysis.h"
#include "common/ml_export.h"

#include <cstddef>
#include <filesystem>
#include <iostream>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace cli {

struct CliOptions {
    std::string query;
    std::size_t limit = 10;
    std::size_t concurrency = 6;
    long timeout_sec = 15;
    double dedup_threshold = 0.85;
    bool rank_gpu = false;
    bool gpu_info = false;
    bool doctor = false;
    bool interactive = false;
    bool init_config = false;
    bool no_config = false;
    bool jsonl_stdout = false;
    bool md_stdout = false;
    bool show_all = false;
    bool verbose = false;
    bool no_color = false;
    bool show_help = false;
    bool extract_mode = false;
    bool force_search = false;
    std::size_t max_chunks = 24;
    std::size_t chunk_chars = 1800;
    std::filesystem::path export_prefix;
    std::filesystem::path output_file;
    std::filesystem::path md_output_file;
    std::filesystem::path csv_output_file;
    std::filesystem::path alerts_csv_output_file;
    std::filesystem::path xlsx_output_file;
    std::filesystem::path baseline_snapshot;
    std::vector<std::filesystem::path> vs_paths;
    std::filesystem::path save_snapshot;
    std::filesystem::path lexicon_path;
    std::vector<std::filesystem::path> filings;
    std::vector<std::string> direct_urls;
    std::vector<std::string> filters;
    std::vector<std::string> presets;
    std::vector<std::filesystem::path> loaded_configs;
    LlmConfig llm;
};

/// Returns default user cache path for vader_lexicon.txt.
std::filesystem::path default_lexicon_cache_path();

/// Returns default user config path (~/.config/cscrape/config or $XDG_CONFIG_HOME/cscrape/config).
std::filesystem::path default_user_config_path();

/// Prints concise, grouped CLI help text.
void print_usage(std::string_view prog_name);

/// Checks if string has an HTTP/HTTPS URL scheme.
bool looks_like_http_url(std::string_view s) noexcept;

/// Case-insensitive suffix check ignoring URL query/fragment.
bool has_ci_suffix(std::string_view hay, std::string_view suffix);

/// Expands a named domain filter preset ("regulatory", "financial", "risk", "tech").
std::optional<std::vector<std::string>> expand_filter_preset(std::string_view name);

/// Converts an arbitrary query into a filesystem-safe slug for auto-named export bundles.
std::string make_filename_slug(std::string_view text);

/// Applies defaults from a key=value config file into opts.
bool apply_config_file(const std::filesystem::path& path, CliOptions& opts);

/// Writes a commented starter config template to path (creating parent directories).
bool write_starter_config(const std::filesystem::path& path);

/// Expands --export prefix/directory into individual CSV/AlertsCSV/XLSX/MD/JSONL/Snapshot paths
/// without overwriting any explicitly provided output path.
void resolve_export_bundle(CliOptions& opts);

/// Parses CLI arguments (and loads user/project config unless --no-config is set).
std::optional<CliOptions> parse_args(int argc, char* argv[]);

/// Collects supported local filing paths (.pdf, .html, .htm, .txt, .md) from files/directories.
std::vector<std::filesystem::path> collect_filing_paths(
    const std::vector<std::filesystem::path>& inputs);

/// Ingests local filings into ScrapedRecords + doc_texts (reused for current corpus and --vs baselines).
void ingest_local_filings(
    const std::vector<std::filesystem::path>& paths,
    std::string_view query,
    std::string_view timestamp,
    std::size_t rank_offset,
    const SentimentAnalyzer* analyzer,
    std::vector<ScrapedRecord>& out_records,
    std::vector<std::string>& out_doc_texts);

/// Builds a copy-pasteable equivalent CLI command for interactive runs.
std::string format_equivalent_command(const CliOptions& opts);

/// Runs --doctor readiness checks (Metal MLX, zlib PDF, VADER lexicon, LLM server/CLI, config).
int run_doctor_check(const CliOptions& opts);

/// Interactive wizard prompting on stdin/stdout to populate CliOptions.
std::optional<CliOptions> run_interactive_wizard(
    CliOptions base_opts,
    std::istream& in = std::cin,
    std::ostream& out = std::cout);

} // namespace cli
