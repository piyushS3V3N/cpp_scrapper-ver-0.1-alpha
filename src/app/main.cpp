#include "intel/intel_engine.h"
#include "intel/pdf_parser.h"
#include "intel/tabular_export.h"
#include "html_parsing/html_parsing.h"
#include "llm_backend/llm_backend.h"
#include "ui/markdown_ui.h"
#include "metal_ml/metal_ml.h"
#include "common/ml_export.h"
#include "pattern_analysis/pattern_analysis.h"
#include "sentiment_analysis/sentiment_analysis.h"
#include "web_scraping/web_scraping.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#if !defined(_WIN32)
#include <unistd.h>
#endif

namespace {

struct CliOptions {
    std::string query;
    std::size_t limit = 10;
    std::size_t concurrency = 6;
    long timeout_sec = 15;
    double dedup_threshold = 0.85;
    bool rank_gpu = false;
    bool gpu_info = false;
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
    std::filesystem::path output_file;
    std::filesystem::path md_output_file;
    std::filesystem::path csv_output_file;
    std::filesystem::path xlsx_output_file;
    std::filesystem::path baseline_snapshot;
    std::filesystem::path save_snapshot;
    std::filesystem::path lexicon_path;
    std::vector<std::filesystem::path> filings;
    std::vector<std::string> direct_urls;
    std::vector<std::string> filters;
    LlmConfig llm;
};

std::filesystem::path default_lexicon_cache_path() {
    if (const char* xdg = std::getenv("XDG_CACHE_HOME"); xdg && *xdg != '\0') {
        return std::filesystem::path(xdg) / "cscrape" / "vader_lexicon.txt";
    }
    if (const char* home = std::getenv("HOME"); home && *home != '\0') {
        return std::filesystem::path(home) / ".cache" / "cscrape" / "vader_lexicon.txt";
    }
    return std::filesystem::path(".cache") / "vader_lexicon.txt";
}

void print_usage(std::string_view prog_name) {
    std::cerr << "Usage: " << prog_name << " [options] <query>\n\n"
              << "Options:\n"
              << "  -q, --query <text>          Search query (or pass as positional arg)\n"
              << "  -n, --limit <count>         Max search results to fetch (default: 10)\n"
              << "  -j, --concurrency <n>       Concurrent HTTP workers (default: 6)\n"
              << "  -t, --timeout <sec>         Per-request timeout in seconds (default: 15)\n"
              << "      --lexicon <path>        Path to VADER lexicon file/cache\n"
              << "      --rank-gpu              Re-rank results by Metal GPU query relevance\n"
              << "      --dedup-threshold <x>   Near-duplicate cosine threshold [0..1] (default: 0.85)\n"
              << "      --gpu-info              Print Apple Metal / MLX GPU info and exit\n"
              << "      --llm <model>           Synthesize insights via mlx-lm (e.g. mlx-community/Qwen2.5-3B-Instruct-4bit)\n"
              << "      --llm-url <url>         LLM API URL (default: http://127.0.0.1:8080/v1/chat/completions)\n"
              << "      --llm-provider <p>      Backend: auto, mlx-server, mlx-cli, ollama, openai (default: auto)\n"
              << "      --llm-max-tokens <n>    Max tokens for LLM synthesis (default: 650)\n"
              << "      --mlx-cli <bin>         Path to mlx_lm.generate binary (default: mlx_lm.generate)\n"
              << "      --mlx-python <path>     Optional Python venv binary containing mlx_lm\n"
              << "      --llm-api-key <key>     Optional bearer token for OpenAI-compatible servers\n"
              << "      --md                    Emit raw Markdown report to stdout\n"
              << "      --md-out <file.md>      Write raw Markdown report to file\n"
              << "      --show-all              Include failed/403/empty sources in UI output\n"
              << "  -v, --verbose               Show detailed table columns, entities, and raw metrics\n"
              << "      --no-color              Disable ANSI color escapes in terminal UI\n"
              << "      --jsonl                 Emit ML-ready JSONL records to stdout\n"
              << "  -o, --out <file.jsonl>      Write ML-ready JSONL records + corpus summary to file\n\n"
              << "Document Intelligence, Filing & Export Options:\n"
              << "      --extract               Enable structured citation & change-tracking mode\n"
              << "      --filing <path>         Ingest local PDF/HTML/TXT/MD filing or directory (repeatable)\n"
              << "      --url <url>             Fetch direct document URL or PDF (repeatable)\n"
              << "      --search                Also run web search when --filing or --url is provided\n"
              << "      --filter <regex>        Pre-filter filing chunks by keyword/regex (repeatable)\n"
              << "      --max-chunks <n>        Max pre-filtered chunks sent to LLM (default: 24)\n"
              << "      --chunk-chars <n>       Target chunk size in chars (default: 1800)\n"
              << "      --csv <file.csv>        Export structured findings table to CSV\n"
              << "      --xlsx <file.xlsx>      Export multi-sheet Excel workbook (Findings/Alerts/Sources)\n"
              << "      --baseline <file.json>  Compare against prior snapshot for change-detection alerts\n"
              << "      --save-snapshot <file>  Save current snapshot JSON for future diffs\n"
              << "  -h, --help                  Show this help message\n";
}

bool parse_size_arg(const char* value, std::size_t& out) {
    if (!value || value[0] == '\0') return false;
    for (const char* p = value; *p != '\0'; ++p) {
        if (!std::isdigit(static_cast<unsigned char>(*p))) return false;
    }
    try {
        std::size_t idx = 0;
        const unsigned long parsed = std::stoul(value, &idx);
        if (value[idx] != '\0' || parsed == 0) return false;
        out = static_cast<std::size_t>(parsed);
        return true;
    } catch (...) {
        return false;
    }
}

bool parse_unit_double(const char* value, double& out) {
    if (!value || value[0] == '\0') return false;
    try {
        std::size_t idx = 0;
        const double parsed = std::stod(value, &idx);
        if (value[idx] != '\0' || !std::isfinite(parsed) || parsed < 0.0 || parsed > 1.0) {
            return false;
        }
        out = parsed;
        return true;
    } catch (...) {
        return false;
    }
}

std::optional<CliOptions> parse_args(int argc, char* argv[]) {
    CliOptions opts;
    if (const char* env_url = std::getenv("CSCRAPE_LLM_URL"); env_url && *env_url != '\0') {
        opts.llm.endpoint_url = env_url;
    }
    if (const char* env_cli = std::getenv("CSCRAPE_MLX_CLI"); env_cli && *env_cli != '\0') {
        opts.llm.mlx_cli_bin = env_cli;
    }
    if (const char* env_py = std::getenv("CSCRAPE_MLX_PYTHON"); env_py && *env_py != '\0') {
        opts.llm.mlx_python = env_py;
    }
    if (const char* env_key = std::getenv("CSCRAPE_LLM_API_KEY"); env_key && *env_key != '\0') {
        opts.llm.api_key = env_key;
    } else if (const char* openai_key = std::getenv("OPENAI_API_KEY"); openai_key && *openai_key != '\0') {
        opts.llm.api_key = openai_key;
    }

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        auto next_value = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) {
                std::cerr << "Error: Missing value for " << flag << '\n';
                return nullptr;
            }
            return argv[++i];
        };

        if (arg == "-h" || arg == "--help") {
            opts.show_help = true;
            return opts;
        } else if (arg == "--gpu-info") {
            opts.gpu_info = true;
        } else if (arg == "--rank-gpu") {
            opts.rank_gpu = true;
        } else if (arg == "--jsonl") {
            opts.jsonl_stdout = true;
        } else if (arg == "--md") {
            opts.md_stdout = true;
        } else if (arg == "--show-all") {
            opts.show_all = true;
        } else if (arg == "-v" || arg == "--verbose") {
            opts.verbose = true;
        } else if (arg == "--no-color") {
            opts.no_color = true;
        } else if (arg == "--extract") {
            opts.extract_mode = true;
        } else if (arg == "--search") {
            opts.force_search = true;
        } else if (arg == "--filing") {
            const char* val = next_value(argv[i]);
            if (!val) return std::nullopt;
            opts.filings.emplace_back(val);
            opts.extract_mode = true;
        } else if (arg == "--url") {
            const char* val = next_value(argv[i]);
            if (!val) return std::nullopt;
            opts.direct_urls.emplace_back(val);
        } else if (arg == "--filter") {
            const char* val = next_value(argv[i]);
            if (!val) return std::nullopt;
            opts.filters.emplace_back(val);
            opts.extract_mode = true;
        } else if (arg == "--max-chunks") {
            const char* val = next_value(argv[i]);
            if (!val || !parse_size_arg(val, opts.max_chunks)) {
                std::cerr << "Error: Invalid positive integer for --max-chunks\n";
                return std::nullopt;
            }
            opts.extract_mode = true;
        } else if (arg == "--chunk-chars") {
            const char* val = next_value(argv[i]);
            if (!val || !parse_size_arg(val, opts.chunk_chars)) {
                std::cerr << "Error: Invalid positive integer for --chunk-chars\n";
                return std::nullopt;
            }
            opts.extract_mode = true;
        } else if (arg == "--csv") {
            const char* val = next_value(argv[i]);
            if (!val) return std::nullopt;
            opts.csv_output_file = val;
            opts.extract_mode = true;
        } else if (arg == "--xlsx") {
            const char* val = next_value(argv[i]);
            if (!val) return std::nullopt;
            opts.xlsx_output_file = val;
            opts.extract_mode = true;
        } else if (arg == "--baseline") {
            const char* val = next_value(argv[i]);
            if (!val) return std::nullopt;
            opts.baseline_snapshot = val;
            opts.extract_mode = true;
        } else if (arg == "--save-snapshot") {
            const char* val = next_value(argv[i]);
            if (!val) return std::nullopt;
            opts.save_snapshot = val;
            opts.extract_mode = true;
        } else if (arg == "-q" || arg == "--query") {
            const char* val = next_value(argv[i]);
            if (!val) return std::nullopt;
            opts.query = val;
        } else if (arg == "-n" || arg == "--limit") {
            const char* val = next_value(argv[i]);
            if (!val || !parse_size_arg(val, opts.limit)) {
                std::cerr << "Error: Invalid positive integer for --limit\n";
                return std::nullopt;
            }
        } else if (arg == "-j" || arg == "--concurrency") {
            const char* val = next_value(argv[i]);
            if (!val || !parse_size_arg(val, opts.concurrency)) {
                std::cerr << "Error: Invalid positive integer for --concurrency\n";
                return std::nullopt;
            }
        } else if (arg == "-t" || arg == "--timeout") {
            const char* val = next_value(argv[i]);
            std::size_t tmp = 0;
            if (!val || !parse_size_arg(val, tmp)) {
                std::cerr << "Error: Invalid positive integer for --timeout\n";
                return std::nullopt;
            }
            opts.timeout_sec = static_cast<long>(tmp);
        } else if (arg == "--dedup-threshold") {
            const char* val = next_value(argv[i]);
            if (!val || !parse_unit_double(val, opts.dedup_threshold)) {
                std::cerr << "Error: --dedup-threshold must be in [0.0, 1.0]\n";
                return std::nullopt;
            }
        } else if (arg == "--lexicon") {
            const char* val = next_value(argv[i]);
            if (!val) return std::nullopt;
            opts.lexicon_path = val;
        } else if (arg == "--llm") {
            const char* val = next_value(argv[i]);
            if (!val) return std::nullopt;
            opts.llm.model = val;
        } else if (arg == "--llm-url") {
            const char* val = next_value(argv[i]);
            if (!val) return std::nullopt;
            opts.llm.endpoint_url = val;
        } else if (arg == "--llm-provider") {
            const char* val = next_value(argv[i]);
            if (!val) return std::nullopt;
            const std::string_view p = val;
            if (p == "auto") opts.llm.provider = LlmProvider::Auto;
            else if (p == "mlx-server") opts.llm.provider = LlmProvider::MlxLmServer;
            else if (p == "mlx-cli") opts.llm.provider = LlmProvider::MlxLmCli;
            else if (p == "ollama") opts.llm.provider = LlmProvider::Ollama;
            else if (p == "openai") opts.llm.provider = LlmProvider::OpenAI;
            else {
                std::cerr << "Error: --llm-provider must be auto, mlx-server, mlx-cli, ollama, or openai\n";
                return std::nullopt;
            }
        } else if (arg == "--llm-max-tokens") {
            const char* val = next_value(argv[i]);
            if (!val || !parse_size_arg(val, opts.llm.max_tokens)) {
                std::cerr << "Error: Invalid positive integer for --llm-max-tokens\n";
                return std::nullopt;
            }
        } else if (arg == "--mlx-cli") {
            const char* val = next_value(argv[i]);
            if (!val) return std::nullopt;
            opts.llm.mlx_cli_bin = val;
        } else if (arg == "--mlx-python") {
            const char* val = next_value(argv[i]);
            if (!val) return std::nullopt;
            opts.llm.mlx_python = val;
        } else if (arg == "--llm-api-key") {
            const char* val = next_value(argv[i]);
            if (!val) return std::nullopt;
            opts.llm.api_key = val;
        } else if (arg == "--md-out") {
            const char* val = next_value(argv[i]);
            if (!val) return std::nullopt;
            opts.md_output_file = val;
        } else if (arg == "-o" || arg == "--out") {
            const char* val = next_value(argv[i]);
            if (!val) return std::nullopt;
            opts.output_file = val;
        } else if (!arg.empty() && arg.front() == '-') {
            std::cerr << "Error: Unknown option '" << arg << "'\n";
            return std::nullopt;
        } else {
            if (!opts.query.empty()) opts.query.push_back(' ');
            opts.query.append(arg);
        }
    }

    if (opts.query.empty() && !opts.gpu_info) {
        if (!opts.filings.empty() || !opts.direct_urls.empty()) {
            opts.query = "document intelligence extraction";
        } else {
            std::cerr << "Error: Search query (or --filing / --url) is required.\n";
            return std::nullopt;
        }
    }
    return opts;
}

bool has_ci_suffix(std::string_view hay, std::string_view suffix) {
    const std::string_view path_part = hay.substr(0, hay.find_first_of("?#"));
    return path_part.size() >= suffix.size() &&
           std::equal(suffix.begin(), suffix.end(),
                      path_part.end() - static_cast<std::ptrdiff_t>(suffix.size()),
                      [](char a, char b) {
                          return std::tolower(static_cast<unsigned char>(a)) ==
                                 std::tolower(static_cast<unsigned char>(b));
                      });
}

bool is_pdf_response(std::string_view content_type, std::string_view url, std::string_view body) {
    auto lower_contains = [](std::string_view hay, std::string_view needle) {
        if (hay.size() < needle.size()) return false;
        return std::search(hay.begin(), hay.end(), needle.begin(), needle.end(),
                           [](char a, char b) {
                               return std::tolower(static_cast<unsigned char>(a)) ==
                                      std::tolower(static_cast<unsigned char>(b));
                           }) != hay.end();
    };
    return lower_contains(content_type, "application/pdf") ||
           has_ci_suffix(url, ".pdf") ||
           intel::looks_like_pdf(body);
}

bool is_parseable_text_response(std::string_view content_type, std::string_view url) {
    auto lower_contains = [](std::string_view hay, std::string_view needle) {
        if (hay.size() < needle.size()) return false;
        return std::search(hay.begin(), hay.end(), needle.begin(), needle.end(),
                           [](char a, char b) {
                               return std::tolower(static_cast<unsigned char>(a)) ==
                                      std::tolower(static_cast<unsigned char>(b));
                           }) != hay.end();
    };

    if (!content_type.empty()) {
        if (lower_contains(content_type, "image/") ||
            lower_contains(content_type, "audio/") ||
            lower_contains(content_type, "video/") ||
            lower_contains(content_type, "application/zip") ||
            lower_contains(content_type, "application/octet-stream")) {
            return false;
        }
        return lower_contains(content_type, "text/html") ||
               lower_contains(content_type, "application/xhtml") ||
               lower_contains(content_type, "text/plain") ||
               lower_contains(content_type, "application/pdf");
    }

    static constexpr const char* kBinaryExts[] = {
        ".zip", ".gz", ".tar", ".png", ".jpg", ".jpeg", ".gif",
        ".webp", ".svg", ".mp3", ".mp4", ".exe", ".dmg"
    };
    return std::none_of(std::begin(kBinaryExts), std::end(kBinaryExts), [&](const char* ext) {
        return has_ci_suffix(url, ext);
    });
}

std::vector<std::filesystem::path> collect_filing_paths(const std::vector<std::filesystem::path>& inputs) {
    std::vector<std::filesystem::path> out;
    auto is_supported = [&](const std::filesystem::path& p) {
        const std::string ext = p.extension().string();
        return has_ci_suffix(ext, ".pdf") || has_ci_suffix(ext, ".html") ||
               has_ci_suffix(ext, ".htm") || has_ci_suffix(ext, ".txt") ||
               has_ci_suffix(ext, ".md");
    };

    std::error_code ec;
    for (const auto& inp : inputs) {
        if (std::filesystem::is_directory(inp, ec)) {
            for (const auto& entry : std::filesystem::recursive_directory_iterator(inp, ec)) {
                if (entry.is_regular_file(ec) && is_supported(entry.path())) {
                    out.push_back(entry.path());
                }
            }
        } else if (std::filesystem::is_regular_file(inp, ec)) {
            out.push_back(inp);
        } else {
            std::cerr << "Warning: Filing path not found: " << inp.string() << '\n';
        }
    }
    std::sort(out.begin(), out.end());
    return out;
}

std::string read_file_bytes(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) return {};
    const auto sz = ifs.tellg();
    if (sz <= 0) return {};
    std::string data(static_cast<std::size_t>(sz), '\0');
    ifs.seekg(0);
    if (!ifs.read(data.data(), sz)) return {};
    return data;
}

void print_gpu_info() {
    const auto info = metal_ml::get_device_info();
    std::cout << "MLX enabled:     " << (info.mlx_enabled ? "yes" : "no") << '\n'
              << "MLX version:     " << (info.mlx_version.empty() ? "n/a" : info.mlx_version) << '\n'
              << "Metal available: " << (info.metal_available ? "yes" : "no") << '\n'
              << "GPU count:       " << info.gpu_count << '\n'
              << "Device name:     " << (info.device_name.empty() ? "n/a" : info.device_name) << '\n'
              << "Architecture:    " << (info.architecture.empty() ? "n/a" : info.architecture) << '\n';
}

bool stdout_supports_color(const CliOptions& opts) {
    if (opts.no_color || std::getenv("NO_COLOR") != nullptr) {
        return false;
    }
#if defined(_WIN32)
    return false;
#else
    return isatty(STDOUT_FILENO) == 1;
#endif
}

} // namespace

int main(int argc, char* argv[]) {
    const auto parsed = parse_args(argc, argv);
    if (!parsed.has_value()) {
        print_usage(argc > 0 ? argv[0] : "cscrape");
        return 1;
    }

    const CliOptions& opts = *parsed;
    if (opts.show_help) {
        print_usage(argc > 0 ? argv[0] : "cscrape");
        return 0;
    }

    if (opts.gpu_info) {
        print_gpu_info();
        if (opts.query.empty()) {
            return 0;
        }
    }

    const std::filesystem::path lexicon_cache =
        opts.lexicon_path.empty() ? default_lexicon_cache_path() : opts.lexicon_path;

    const auto analyzer = SentimentAnalyzer::load_or_fetch(lexicon_cache);
    if (!analyzer.has_value()) {
        std::cerr << "Warning: Unable to load VADER lexicon from '" << lexicon_cache.string()
                  << "'; sentiment scores will be null.\n";
    }

    FetchOptions fetch_opts;
    fetch_opts.total_timeout_sec = opts.timeout_sec;

    SearchResponse search_resp;
    const bool run_web_search =
        (opts.filings.empty() && opts.direct_urls.empty()) || opts.force_search;

    if (run_web_search) {
        search_resp = gather_search_results(opts.query, opts.limit, fetch_opts);
    } else if (!opts.filings.empty() && opts.direct_urls.empty()) {
        search_resp.provider = "local-filings";
    } else {
        search_resp.provider = "direct-url";
    }

    for (const auto& u : opts.direct_urls) {
        SearchResult sr;
        sr.url = u;
        sr.title = u;
        search_resp.results.push_back(std::move(sr));
    }

    const auto local_filings = collect_filing_paths(opts.filings);
    if (search_resp.results.empty() && local_filings.empty()) {
        std::cerr << "No search results or local filings found for \"" << opts.query << "\".\n";
        for (const auto& diag : search_resp.diagnostics) {
            std::cerr << "  - " << diag << '\n';
        }
        return 1;
    }

    std::vector<std::string> urls;
    urls.reserve(search_resp.results.size());
    std::transform(
        search_resp.results.begin(), search_resp.results.end(),
        std::back_inserter(urls),
        [](const SearchResult& sr) { return sr.url; });

    const auto fetched_pages = fetch_urls_concurrent(urls, opts.concurrency, fetch_opts);
    const std::string timestamp = current_iso8601_utc();

    const std::size_t total_sources = search_resp.results.size() + local_filings.size();
    std::vector<ScrapedRecord> records(total_sources);
    std::vector<std::string> doc_texts(total_sources);

    for (std::size_t idx = 0; idx < search_resp.results.size(); ++idx) {
        ScrapedRecord& record = records[idx];
        record.query = opts.query;
        record.rank = idx + 1;
        record.search_result = search_resp.results[idx];
        record.fetch_result = fetched_pages[idx];
        record.fetched_at_iso8601 = timestamp;

        if (record.fetch_result.ok() &&
            is_parseable_text_response(record.fetch_result.content_type, record.search_result.url)) {
            if (is_pdf_response(record.fetch_result.content_type,
                                record.search_result.url,
                                record.fetch_result.body)) {
                record.document = intel::extract_document_from_pdf(record.fetch_result.body);
                if (record.document.title.empty()) {
                    record.document.title = record.search_result.title;
                }
            } else {
                record.document = extract_document_from_html(record.fetch_result.body);
            }
            doc_texts[idx] = record.document.text.empty()
                ? record.search_result.snippet
                : record.document.text;
            if (analyzer.has_value() && !record.document.text.empty()) {
                record.sentiment = analyzer->analyze(record.document.text);
            }
        } else {
            doc_texts[idx] = record.search_result.snippet;
        }

        ExtractedDocument pattern_doc = record.document;
        if (pattern_doc.text.empty() && !record.search_result.snippet.empty()) {
            pattern_doc.text = record.search_result.snippet;
        }
        record.patterns = extract_document_patterns(
            record.search_result.url, opts.query, pattern_doc);
    }

    for (std::size_t f_idx = 0; f_idx < local_filings.size(); ++f_idx) {
        const std::size_t idx = search_resp.results.size() + f_idx;
        const std::filesystem::path& fpath = local_filings[f_idx];
        std::error_code ec;
        const std::string canonical_path = std::filesystem::weakly_canonical(fpath, ec).string();
        const std::string display_path = canonical_path.empty() ? fpath.string() : canonical_path;

        ScrapedRecord& record = records[idx];
        record.query = opts.query;
        record.rank = idx + 1;
        record.search_result.title = fpath.filename().string();
        record.search_result.url = display_path;
        record.fetched_at_iso8601 = timestamp;

        const std::string bytes = read_file_bytes(fpath);
        if (!bytes.empty()) {
            record.fetch_result.url = display_path;
            record.fetch_result.final_url = display_path;
            record.fetch_result.http_status = 200;
            record.fetch_result.body = "local-filing";
            if (has_ci_suffix(fpath.string(), ".pdf") || intel::looks_like_pdf(bytes)) {
                record.fetch_result.content_type = "application/pdf";
                record.document = intel::extract_document_from_pdf(bytes);
            } else if (has_ci_suffix(fpath.string(), ".html") || has_ci_suffix(fpath.string(), ".htm")) {
                record.fetch_result.content_type = "text/html";
                record.document = extract_document_from_html(bytes);
            } else {
                record.fetch_result.content_type = "text/plain";
                record.document.text = bytes;
                std::size_t wc = 0;
                bool in_w = false;
                for (const char ch : bytes) {
                    if (std::isspace(static_cast<unsigned char>(ch))) in_w = false;
                    else if (!in_w) { in_w = true; ++wc; }
                }
                record.document.word_count = wc;
            }
            if (record.document.title.empty()) {
                record.document.title = fpath.filename().string();
            }
            doc_texts[idx] = record.document.text;
            if (analyzer.has_value() && !record.document.text.empty()) {
                record.sentiment = analyzer->analyze(record.document.text);
            }
        } else {
            record.fetch_result.error = "Unable to read local filing";
        }
        record.patterns = extract_document_patterns(display_path, opts.query, record.document);
    }

    const auto batch_ml = metal_ml::analyze_relevance_and_duplicates(
        opts.query, doc_texts, opts.dedup_threshold);

    std::vector<CorpusDocumentInput> corpus_inputs;
    corpus_inputs.reserve(records.size());
    for (std::size_t idx = 0; idx < records.size(); ++idx) {
        records[idx].ml_backend = batch_ml.backend;
        if (idx < batch_ml.metrics.size()) {
            records[idx].semantic = batch_ml.metrics[idx];
        }

        CorpusDocumentInput ci;
        ci.url = records[idx].search_result.url;
        ci.document = records[idx].document;
        ci.patterns = records[idx].patterns;
        if (records[idx].sentiment.has_value()) {
            ci.sentiment_compound = records[idx].sentiment->compound;
        }
        ci.is_near_duplicate = records[idx].semantic.is_near_duplicate;
        ci.fetch_ok = records[idx].fetch_result.ok();
        if (!records[idx].fetch_result.ok()) {
            ci.status_note = "HTTP " + std::to_string(records[idx].fetch_result.http_status);
            if (!records[idx].fetch_result.error.empty()) {
                ci.status_note += " (" + records[idx].fetch_result.error + ")";
            }
        } else if (!is_parseable_text_response(
                       records[idx].fetch_result.content_type,
                       records[idx].search_result.url)) {
            ci.status_note = "skipped non-HTML (" +
                             (records[idx].fetch_result.content_type.empty()
                                  ? std::string("binary")
                                  : records[idx].fetch_result.content_type) +
                             ")";
        } else if (records[idx].document.word_count == 0) {
            ci.status_note = "0 words extracted (dynamic JS or empty page)";
        }
        corpus_inputs.push_back(std::move(ci));
    }

    const CorpusPatterns corpus = synthesize_corpus_patterns(corpus_inputs);

    LlmSynthesisResult llm_result;
    std::optional<intel::IntelReport> intel_report;

    if (opts.extract_mode) {
        std::optional<intel::CorpusSnapshot> baseline_snap;
        if (!opts.baseline_snapshot.empty()) {
            baseline_snap = intel::load_snapshot_json(opts.baseline_snapshot);
            if (!baseline_snap.has_value()) {
                std::cerr << "Warning: Could not load baseline snapshot '"
                          << opts.baseline_snapshot.string() << "'; skipping diff baseline.\n";
            }
        }

        if (!opts.llm.model.empty() && !opts.jsonl_stdout && !opts.md_stdout) {
            std::cerr << "[Extracting structured findings via " << opts.llm.model << "...]\n";
        }

        intel_report = intel::run_intel_pipeline(
            opts.query,
            corpus_inputs,
            opts.filters,
            baseline_snap.has_value() ? &(*baseline_snap) : nullptr,
            opts.llm,
            opts.max_chunks,
            opts.chunk_chars);

        if (!opts.save_snapshot.empty()) {
            const auto cur_snap = intel::build_corpus_snapshot(opts.query, timestamp, corpus_inputs);
            if (!intel::save_snapshot_json(cur_snap, opts.save_snapshot)) {
                std::cerr << "Error: Could not write snapshot '" << opts.save_snapshot.string() << "'.\n";
                return 1;
            }
        }

        if (!opts.csv_output_file.empty()) {
            if (!intel::write_findings_csv_file(intel_report->findings, opts.csv_output_file)) {
                std::cerr << "Error: Could not write CSV '" << opts.csv_output_file.string() << "'.\n";
                return 1;
            }
        }
    } else if (!opts.llm.model.empty()) {
        if (!opts.jsonl_stdout && !opts.md_stdout) {
            std::cerr << "[Synthesizing insights via " << opts.llm.model << "...]\n";
        }
        llm_result = synthesize_corpus_with_llm(opts.query, corpus_inputs, corpus, opts.llm);
    }

    if (opts.rank_gpu) {
        std::stable_sort(records.begin(), records.end(), [](const ScrapedRecord& a, const ScrapedRecord& b) {
            const bool a_has_text = a.fetch_result.ok() && a.document.word_count > 0;
            const bool b_has_text = b.fetch_result.ok() && b.document.word_count > 0;
            if (a_has_text != b_has_text) {
                return a_has_text;
            }
            return a.semantic.query_relevance > b.semantic.query_relevance;
        });
    }

    if (intel_report.has_value() && !opts.xlsx_output_file.empty()) {
        if (!intel::write_intel_xlsx_file(
                opts.query, *intel_report, records, opts.xlsx_output_file)) {
            std::cerr << "Error: Could not write XLSX '" << opts.xlsx_output_file.string() << "'.\n";
            return 1;
        }
    }

    std::ofstream file_out;
    if (!opts.output_file.empty()) {
        if (opts.output_file.has_parent_path()) {
            std::error_code ec;
            std::filesystem::create_directories(opts.output_file.parent_path(), ec);
        }
        file_out.open(opts.output_file, std::ios::trunc);
        if (!file_out.is_open()) {
            std::cerr << "Error: Could not open output file '" << opts.output_file.string() << "'.\n";
            return 1;
        }
    }

    if (opts.jsonl_stdout || file_out.is_open()) {
        for (const auto& record : records) {
            const std::string json_line = serialize_record_jsonl(record);
            if (opts.jsonl_stdout) std::cout << json_line << '\n';
            if (file_out.is_open()) file_out << json_line << '\n';
        }
        const std::string summary_line = serialize_corpus_summary_json(
            opts.query, corpus, opts.llm.model.empty() ? nullptr : &llm_result);
        if (opts.jsonl_stdout) std::cout << summary_line << '\n';
        if (file_out.is_open()) file_out << summary_line << '\n';
        if (intel_report.has_value()) {
            const std::string rep_json = intel::serialize_intel_report_json(
                opts.query, *intel_report);
            if (opts.jsonl_stdout) std::cout << rep_json;
            if (file_out.is_open()) file_out << rep_json;
        }
    }

    const std::string md_report = markdown_ui::build_markdown_report(
        opts.query,
        search_resp.provider,
        batch_ml.backend,
        batch_ml.compute_ms,
        records,
        corpus,
        opts.llm.model.empty() ? nullptr : &llm_result,
        opts.show_all,
        opts.verbose,
        intel_report.has_value() ? &(*intel_report) : nullptr);

    if (!opts.md_output_file.empty()) {
        if (opts.md_output_file.has_parent_path()) {
            std::error_code ec;
            std::filesystem::create_directories(opts.md_output_file.parent_path(), ec);
        }
        std::ofstream md_out(opts.md_output_file, std::ios::trunc);
        if (!md_out.is_open()) {
            std::cerr << "Error: Could not open Markdown output file '"
                      << opts.md_output_file.string() << "'.\n";
            return 1;
        }
        md_out << md_report;
    }

    if (opts.md_stdout) {
        std::cout << md_report;
    } else if (!opts.jsonl_stdout) {
        std::cout << markdown_ui::render_markdown_terminal(md_report, stdout_supports_color(opts));
        if (!opts.llm.model.empty()) {
            if (intel_report.has_value()) {
                if (!intel_report->llm_used && !intel_report->llm_error.empty()) {
                    std::cerr << "Structured LLM fallback to deterministic C++: "
                              << intel_report->llm_error << '\n';
                }
            } else if (!llm_result.ok) {
                std::cerr << "LLM Synthesis skipped: " << llm_result.error << '\n';
            }
        }
    }

    if (file_out.is_open() && !opts.jsonl_stdout) {
        std::cerr << "Saved " << records.size() << " JSONL records + corpus summary to "
                  << opts.output_file.string() << '\n';
    }
    if (!opts.md_output_file.empty() && !opts.jsonl_stdout) {
        std::cerr << "Saved Markdown report to " << opts.md_output_file.string() << '\n';
    }
    if (!opts.csv_output_file.empty() && !opts.jsonl_stdout) {
        std::cerr << "Saved CSV findings table to " << opts.csv_output_file.string() << '\n';
    }
    if (!opts.xlsx_output_file.empty() && !opts.jsonl_stdout) {
        std::cerr << "Saved Excel workbook to " << opts.xlsx_output_file.string() << '\n';
    }
    if (!opts.save_snapshot.empty() && !opts.jsonl_stdout) {
        std::cerr << "Saved corpus snapshot to " << opts.save_snapshot.string() << '\n';
    }

    return 0;
}
