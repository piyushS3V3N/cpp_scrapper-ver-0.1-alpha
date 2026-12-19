#include "cli_helpers.h"

#include "html_parsing/html_parsing.h"
#include "intel/pdf_parser.h"
#include "metal_ml/metal_ml.h"
#include "pattern_analysis/pattern_analysis.h"
#include "web_scraping/web_scraping.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <utility>

#if !defined(_WIN32)
#include <unistd.h>
#endif

namespace cli {
namespace {

std::string_view trim_sv(std::string_view sv) noexcept {
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.front()))) sv.remove_prefix(1);
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.back()))) sv.remove_suffix(1);
    return sv;
}

std::string to_lower_copy(std::string_view sv) {
    std::string out(sv.size(), '\0');
    std::transform(sv.begin(), sv.end(), out.begin(), [](char ch) {
        return static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    });
    return out;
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

bool parse_bool_str(std::string_view sv, bool& out) {
    const std::string lower = to_lower_copy(trim_sv(sv));
    if (lower == "1" || lower == "true" || lower == "yes" || lower == "on") {
        out = true;
        return true;
    }
    if (lower == "0" || lower == "false" || lower == "no" || lower == "off") {
        out = false;
        return true;
    }
    return false;
}

bool parse_provider_str(std::string_view sv, LlmProvider& out) {
    const std::string lower = to_lower_copy(trim_sv(sv));
    if (lower == "auto") { out = LlmProvider::Auto; return true; }
    if (lower == "mlx-server" || lower == "mlx_server") { out = LlmProvider::MlxLmServer; return true; }
    if (lower == "mlx-cli" || lower == "mlx_cli") { out = LlmProvider::MlxLmCli; return true; }
    if (lower == "ollama") { out = LlmProvider::Ollama; return true; }
    if (lower == "openai") { out = LlmProvider::OpenAI; return true; }
    return false;
}

void apply_env_defaults(CliOptions& opts) {
    if (const char* env_url = std::getenv("CSCRAPE_LLM_URL"); env_url && *env_url != '\0') {
        opts.llm.endpoint_url = env_url;
    }
    if (const char* env_model = std::getenv("CSCRAPE_LLM_MODEL"); env_model && *env_model != '\0') {
        opts.llm.model = env_model;
    }
    if (const char* env_prov = std::getenv("CSCRAPE_LLM_PROVIDER"); env_prov && *env_prov != '\0') {
        LlmProvider prov = opts.llm.provider;
        if (parse_provider_str(env_prov, prov)) {
            opts.llm.provider = prov;
        }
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

bool executable_exists_on_path(std::string_view bin) {
    if (bin.empty()) return false;
#if defined(_WIN32)
    (void)bin;
    return false;
#else
    std::error_code ec;
    if (bin.find('/') != std::string_view::npos) {
        return access(std::string(bin).c_str(), X_OK) == 0;
    }
    const char* path_env = std::getenv("PATH");
    if (!path_env) return false;
    std::string_view pv(path_env);
    std::size_t pos = 0;
    while (pos <= pv.size()) {
        std::size_t colon = pv.find(':', pos);
        if (colon == std::string_view::npos) colon = pv.size();
        const std::string_view dir = pv.substr(pos, colon - pos);
        if (!dir.empty()) {
            const std::filesystem::path cand = std::filesystem::path(dir) / std::string(bin);
            if (!std::filesystem::is_directory(cand, ec) && access(cand.c_str(), X_OK) == 0) {
                return true;
            }
        }
        if (colon == pv.size()) break;
        pos = colon + 1;
    }
    return false;
#endif
}

std::string shell_quote_if_needed(std::string_view s) {
    const bool simple = !s.empty() && std::all_of(s.begin(), s.end(), [](char c) {
        const auto uc = static_cast<unsigned char>(c);
        return std::isalnum(uc) || c == '/' || c == '.' || c == '-' || c == '_' || c == ':';
    });
    if (simple) return std::string(s);
    std::string out = "\"";
    for (char c : s) {
        if (c == '"' || c == '\\') out.push_back('\\');
        out.push_back(c);
    }
    out.push_back('"');
    return out;
}

} // namespace

std::filesystem::path default_lexicon_cache_path() {
    if (const char* xdg = std::getenv("XDG_CACHE_HOME"); xdg && *xdg != '\0') {
        return std::filesystem::path(xdg) / "cscrape" / "vader_lexicon.txt";
    }
    if (const char* home = std::getenv("HOME"); home && *home != '\0') {
        return std::filesystem::path(home) / ".cache" / "cscrape" / "vader_lexicon.txt";
    }
    return std::filesystem::path(".cache") / "vader_lexicon.txt";
}

std::filesystem::path default_user_config_path() {
    if (const char* xdg = std::getenv("XDG_CONFIG_HOME"); xdg && *xdg != '\0') {
        return std::filesystem::path(xdg) / "cscrape" / "config";
    }
    if (const char* home = std::getenv("HOME"); home && *home != '\0') {
        return std::filesystem::path(home) / ".config" / "cscrape" / "config";
    }
    return std::filesystem::path(".cscraperc");
}

void print_usage(std::string_view prog_name) {
    std::cerr << "Usage: " << prog_name << " [subcommand] [options] [files/folders/URLs/query...]\n\n"
              << "Subcommands:\n"
              << "  chain track <url_or_dir>    Temporal version tracking, SQLite history & >2-sigma anomaly detection\n"
              << "  impact <doc> --corpus <dir> Cross-document SQLite FTS5 impact graph & contradiction analysis\n"
              << "  prefilter <doc>             Deterministic TF-IDF/regex section filter (zero LLM calls)\n"
              << "  verify --provenance <jsonl> Citation chain-of-custody & stale-source re-verification audit\n"
              << "  batch --source <dir>        Full parallel+Metal pipeline orchestration with Excel/JSONL/MD\n"
              << "  bench-kv [--docs 30]        Metal/CPU KV-cache pooling & prefix-reuse benchmark\n\n"
              << "Quick Start:\n"
              << "  " << prog_name << "                                  Launch interactive wizard (on TTY)\n"
              << "  " << prog_name << " \"apple mlx metal\"                Web search + insights\n"
              << "  " << prog_name << " data/sample/q2_2026              Analyze local filings automatically\n"
              << "  " << prog_name << " data/sample/q2_2026 --vs data/sample/q1_2026 --export out/q2\n"
              << "  " << prog_name << " https://example.com/report.pdf --export out/report\n"
              << "  " << prog_name << " --doctor                         Check GPU, PDF, cache & LLM setup\n\n"
              << "Core Options:\n"
              << "  -q, --query <text>          Search query (or pass positional words)\n"
              << "  -i, --interactive           Run guided interactive setup wizard\n"
              << "      --doctor                Verify GPU, zlib PDF, VADER cache & LLM endpoints\n"
              << "      --init-config           Write starter config file (~/.config/cscrape/config)\n"
              << "      --no-config             Ignore ~/.config/cscrape/config and ./.cscraperc\n"
              << "  -n, --limit <count>         Max search results to fetch (default: 10)\n"
              << "  -j, --concurrency <n>       Concurrent HTTP workers (default: 6)\n"
              << "  -t, --timeout <sec>         Per-request HTTP timeout in seconds (default: 15)\n"
              << "      --rank-gpu              Re-rank results by Metal GPU query relevance\n"
              << "      --dedup-threshold <x>   Near-duplicate cosine threshold [0..1] (default: 0.85)\n"
              << "      --gpu-info              Print Apple Metal / MLX GPU device info and exit\n\n"
              << "Document Intelligence & Diff Options:\n"
              << "      --extract               Enable structured citation & change-tracking mode\n"
              << "      --filing <path>         Ingest local PDF/HTML/TXT/MD file or folder (auto-detected if positional)\n"
              << "      --url <url>             Fetch direct URL or PDF (auto-detected if positional)\n"
              << "      --vs <path>             Compare against prior folder, file, or snapshot .json\n"
              << "      --baseline <file.json>  Alias for snapshot JSON baseline comparison\n"
              << "      --preset <name>         Apply domain filter preset: regulatory, financial, risk, tech\n"
              << "      --filter <regex>        Pre-filter chunks by keyword/regex (repeatable)\n"
              << "      --search                Also run web search when files/URLs are provided\n"
              << "      --max-chunks <n>        Max pre-filtered chunks sent to LLM (default: 24)\n"
              << "      --chunk-chars <n>       Target chunk size in chars (default: 1800)\n\n"
              << "Outputs & Bundles:\n"
              << "      --export <prefix|dir>   One-shot export: .csv, _alerts.csv, .xlsx, .md, .jsonl, .snapshot.json\n"
              << "      --csv <file.csv>        Export structured findings table to CSV\n"
              << "      --alerts-csv <file.csv> Export change-detection alerts to CSV\n"
              << "      --xlsx <file.xlsx>      Export multi-sheet Excel workbook (Findings/Alerts/Sources)\n"
              << "      --save-snapshot <file>  Save current snapshot JSON for future diffs\n"
              << "      --md / --md-out <file>  Emit or save Markdown report\n"
              << "      --jsonl / -o <file>     Emit or save ML-ready JSONL records\n"
              << "      --show-all / -v         Show failed sources / verbose metrics & relevance\n"
              << "      --no-color              Disable ANSI color escapes in terminal UI\n\n"
              << "LLM Options:\n"
              << "      --llm <model>           LLM model (e.g. mlx-community/Qwen2.5-3B-Instruct-4bit)\n"
              << "      --llm-provider <p>      auto, mlx-server, mlx-cli, ollama, openai (default: auto)\n"
              << "      --llm-url <url>         LLM API URL (default: http://127.0.0.1:8080/v1/chat/completions)\n"
              << "      --llm-max-tokens <n>    Max generation tokens (default: 650)\n"
              << "      --mlx-cli <bin>         Path to mlx_lm.generate binary\n"
              << "      --mlx-python <path>     Python interpreter containing mlx_lm\n"
              << "      --llm-api-key <key>     Bearer token (or CSCRAPE_LLM_API_KEY / OPENAI_API_KEY)\n"
              << "      --lexicon <path>        Custom path to VADER lexicon file/cache\n"
              << "  -h, --help                  Show this help message\n";
}

bool looks_like_http_url(std::string_view s) noexcept {
    return s.rfind("http://", 0) == 0 || s.rfind("https://", 0) == 0;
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

std::optional<std::vector<std::string>> expand_filter_preset(std::string_view name) {
    const std::string lower = to_lower_copy(trim_sv(name));
    if (lower == "regulatory" || lower == "reg" || lower == "compliance") {
        return std::vector<std::string>{
            "effective|amendment|threshold|rule|regulation|compliance|requirement|deadline"
        };
    }
    if (lower == "financial" || lower == "finance" || lower == "actuarial") {
        return std::vector<std::string>{
            "rate|ratio|capital|solvency|mortality|reserve|basis points|percent|billion|million"
        };
    }
    if (lower == "risk" || lower == "security" || lower == "audit") {
        return std::vector<std::string>{
            "risk|vulnerability|exposure|security|cyber|incident|loss|breach|audit"
        };
    }
    if (lower == "tech" || lower == "engineering" || lower == "ml") {
        return std::vector<std::string>{
            "benchmark|latency|throughput|memory|gpu|kernel|api|release|version"
        };
    }
    return std::nullopt;
}

std::string make_filename_slug(std::string_view text) {
    std::string out;
    out.reserve(std::min<std::size_t>(text.size(), 48));
    bool last_dash = true;
    for (char ch : text) {
        const auto uc = static_cast<unsigned char>(ch);
        if (std::isalnum(uc)) {
            out.push_back(static_cast<char>(std::tolower(uc)));
            last_dash = false;
        } else if (!last_dash) {
            out.push_back('-');
            last_dash = true;
        }
        if (out.size() >= 48) break;
    }
    while (!out.empty() && out.back() == '-') out.pop_back();
    return out.empty() ? std::string("cscrape-report") : out;
}

bool apply_config_file(const std::filesystem::path& path, CliOptions& opts) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) return false;

    std::string line;
    while (std::getline(ifs, line)) {
        const std::string_view trimmed = trim_sv(line);
        if (trimmed.empty() || trimmed.front() == '#' || trimmed.front() == ';') {
            continue;
        }
        const std::size_t eq = trimmed.find('=');
        if (eq == std::string_view::npos) continue;

        const std::string key = to_lower_copy(trim_sv(trimmed.substr(0, eq)));
        std::string_view val_sv = trim_sv(trimmed.substr(eq + 1));
        if (val_sv.size() >= 2 &&
            ((val_sv.front() == '"' && val_sv.back() == '"') ||
             (val_sv.front() == '\'' && val_sv.back() == '\''))) {
            val_sv.remove_prefix(1);
            val_sv.remove_suffix(1);
        }
        const std::string val(val_sv);
        if (val.empty()) continue;

        if (key == "llm_model" || key == "model") {
            opts.llm.model = val;
        } else if (key == "llm_provider" || key == "provider") {
            parse_provider_str(val, opts.llm.provider);
        } else if (key == "llm_url") {
            opts.llm.endpoint_url = val;
        } else if (key == "llm_max_tokens") {
            parse_size_arg(val.c_str(), opts.llm.max_tokens);
        } else if (key == "mlx_cli") {
            opts.llm.mlx_cli_bin = val;
        } else if (key == "mlx_python") {
            opts.llm.mlx_python = val;
        } else if (key == "llm_api_key") {
            opts.llm.api_key = val;
        } else if (key == "limit") {
            parse_size_arg(val.c_str(), opts.limit);
        } else if (key == "concurrency") {
            parse_size_arg(val.c_str(), opts.concurrency);
        } else if (key == "timeout") {
            std::size_t tmp = 0;
            if (parse_size_arg(val.c_str(), tmp)) opts.timeout_sec = static_cast<long>(tmp);
        } else if (key == "max_chunks") {
            parse_size_arg(val.c_str(), opts.max_chunks);
        } else if (key == "chunk_chars") {
            parse_size_arg(val.c_str(), opts.chunk_chars);
        } else if (key == "dedup_threshold") {
            parse_unit_double(val.c_str(), opts.dedup_threshold);
        } else if (key == "lexicon") {
            opts.lexicon_path = val;
        } else if (key == "rank_gpu") {
            parse_bool_str(val, opts.rank_gpu);
        } else if (key == "extract") {
            parse_bool_str(val, opts.extract_mode);
        } else if (key == "no_color") {
            parse_bool_str(val, opts.no_color);
        } else if (key == "preset") {
            opts.presets.push_back(val);
        } else if (key == "filter") {
            opts.filters.push_back(val);
        }
    }

    opts.loaded_configs.push_back(path);
    return true;
}

bool write_starter_config(const std::filesystem::path& path) {
    if (path.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(path.parent_path(), ec);
    }
    std::ofstream ofs(path, std::ios::trunc);
    if (!ofs.is_open()) return false;
    ofs << "# cscrape configuration (~/.config/cscrape/config or ./.cscraperc)\n"
        << "# CLI flags always override values set here.\n\n"
        << "# llm_model = mlx-community/Qwen2.5-3B-Instruct-4bit\n"
        << "# llm_provider = auto\n"
        << "# llm_url = http://127.0.0.1:8080/v1/chat/completions\n"
        << "# llm_max_tokens = 650\n"
        << "# preset = regulatory\n"
        << "limit = 10\n"
        << "concurrency = 6\n"
        << "timeout = 15\n"
        << "rank_gpu = false\n";
    return ofs.good();
}

void resolve_export_bundle(CliOptions& opts) {
    if (opts.export_prefix.empty()) return;
    opts.extract_mode = true;

    std::filesystem::path base = opts.export_prefix;
    std::error_code ec;
    const std::string raw_str = opts.export_prefix.string();
    const bool ends_with_sep = !raw_str.empty() && (raw_str.back() == '/' || raw_str.back() == '\\');
    if (ends_with_sep || std::filesystem::is_directory(opts.export_prefix, ec)) {
        const std::string slug = make_filename_slug(
            opts.query.empty() ? std::string_view("cscrape-report") : std::string_view(opts.query));
        base = opts.export_prefix / slug;
    }

    const std::string pfx = base.string();
    if (opts.csv_output_file.empty())        opts.csv_output_file = pfx + ".csv";
    if (opts.alerts_csv_output_file.empty()) opts.alerts_csv_output_file = pfx + "_alerts.csv";
    if (opts.xlsx_output_file.empty())       opts.xlsx_output_file = pfx + ".xlsx";
    if (opts.md_output_file.empty())         opts.md_output_file = pfx + ".md";
    if (opts.output_file.empty())            opts.output_file = pfx + ".jsonl";
    if (opts.save_snapshot.empty())          opts.save_snapshot = pfx + ".snapshot.json";
}

std::optional<CliOptions> parse_args(int argc, char* argv[]) {
    CliOptions opts;

    bool disable_config = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--no-config") {
            disable_config = true;
            opts.no_config = true;
            break;
        }
    }
    if (!disable_config) {
        const auto user_cfg = default_user_config_path();
        if (std::filesystem::exists(user_cfg)) {
            apply_config_file(user_cfg, opts);
        }
        const std::filesystem::path local_cfg(".cscraperc");
        if (std::filesystem::exists(local_cfg) && local_cfg != user_cfg) {
            apply_config_file(local_cfg, opts);
        }
    }
    apply_env_defaults(opts);

    std::error_code ec;
    std::vector<std::string> raw_query_parts;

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
        } else if (arg == "--no-config") {
            opts.no_config = true;
        } else if (arg == "--init-config") {
            opts.init_config = true;
        } else if (arg == "--doctor") {
            opts.doctor = true;
        } else if (arg == "-i" || arg == "--interactive") {
            opts.interactive = true;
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
        } else if (arg == "--vs" || arg == "--compare-with") {
            const char* val = next_value(argv[i]);
            if (!val) return std::nullopt;
            opts.vs_paths.emplace_back(val);
            opts.extract_mode = true;
        } else if (arg == "--preset") {
            const char* val = next_value(argv[i]);
            if (!val) return std::nullopt;
            opts.presets.emplace_back(val);
            opts.extract_mode = true;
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
        } else if (arg == "--export") {
            const char* val = next_value(argv[i]);
            if (!val) return std::nullopt;
            opts.export_prefix = val;
            opts.extract_mode = true;
        } else if (arg == "--csv") {
            const char* val = next_value(argv[i]);
            if (!val) return std::nullopt;
            opts.csv_output_file = val;
            opts.extract_mode = true;
        } else if (arg == "--alerts-csv") {
            const char* val = next_value(argv[i]);
            if (!val) return std::nullopt;
            opts.alerts_csv_output_file = val;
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
            raw_query_parts.emplace_back(val);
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
            if (!val || !parse_provider_str(val, opts.llm.provider)) {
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
        } else if (looks_like_http_url(arg)) {
            opts.direct_urls.emplace_back(arg);
        } else if (std::filesystem::exists(std::filesystem::path(arg), ec)) {
            opts.filings.emplace_back(arg);
            opts.extract_mode = true;
        } else {
            raw_query_parts.emplace_back(arg);
        }
    }

    for (const auto& q : raw_query_parts) {
        if (!opts.query.empty()) opts.query.push_back(' ');
        opts.query.append(q);
    }

    for (const auto& pname : opts.presets) {
        const auto expanded = expand_filter_preset(pname);
        if (!expanded.has_value()) {
            std::cerr << "Error: Unknown preset '" << pname
                      << "' (valid presets: regulatory, financial, risk, tech)\n";
            return std::nullopt;
        }
        opts.filters.insert(opts.filters.end(), expanded->begin(), expanded->end());
    }

    if (opts.query.empty() && !opts.gpu_info && !opts.doctor && !opts.init_config && !opts.interactive) {
        if (!opts.filings.empty() || !opts.direct_urls.empty()) {
            opts.query = "document intelligence extraction";
        } else {
#if !defined(_WIN32)
            if (argc <= 1 && isatty(STDIN_FILENO) == 1 && isatty(STDOUT_FILENO) == 1) {
                opts.interactive = true;
            } else {
                std::cerr << "Error: Search query, file/directory, or URL is required.\n";
                return std::nullopt;
            }
#else
            std::cerr << "Error: Search query, file/directory, or URL is required.\n";
            return std::nullopt;
#endif
        }
    }

    resolve_export_bundle(opts);
    return opts;
}

std::vector<std::filesystem::path> collect_filing_paths(
    const std::vector<std::filesystem::path>& inputs) {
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

void ingest_local_filings(
    const std::vector<std::filesystem::path>& paths,
    std::string_view query,
    std::string_view timestamp,
    std::size_t rank_offset,
    const SentimentAnalyzer* analyzer,
    std::vector<ScrapedRecord>& out_records,
    std::vector<std::string>& out_doc_texts) {
    out_records.resize(paths.size());
    out_doc_texts.resize(paths.size());

    std::error_code ec;
    for (std::size_t f_idx = 0; f_idx < paths.size(); ++f_idx) {
        const std::filesystem::path& fpath = paths[f_idx];
        const std::string canonical_path = std::filesystem::weakly_canonical(fpath, ec).string();
        const std::string display_path = canonical_path.empty() ? fpath.string() : canonical_path;

        ScrapedRecord& record = out_records[f_idx];
        record.query = std::string(query);
        record.rank = rank_offset + f_idx + 1;
        record.search_result.title = fpath.filename().string();
        record.search_result.url = display_path;
        record.fetched_at_iso8601 = std::string(timestamp);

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
                record.document = extract_document_from_text(bytes, fpath.filename().string());
            }
            if (record.document.title.empty()) {
                record.document.title = fpath.filename().string();
            }
            out_doc_texts[f_idx] = record.document.text;
            if (analyzer != nullptr && !record.document.text.empty()) {
                record.sentiment = analyzer->analyze(record.document.text);
            }
        } else {
            record.fetch_result.error = "Unable to read local filing";
        }
        record.patterns = extract_document_patterns(display_path, query, record.document);
    }
}

std::string format_equivalent_command(const CliOptions& opts) {
    std::ostringstream oss;
    oss << "cscrape";
    for (const auto& f : opts.filings) {
        oss << ' ' << shell_quote_if_needed(f.string());
    }
    for (const auto& u : opts.direct_urls) {
        oss << ' ' << shell_quote_if_needed(u);
    }
    for (const auto& v : opts.vs_paths) {
        oss << " --vs " << shell_quote_if_needed(v.string());
    }
    if (!opts.baseline_snapshot.empty()) {
        oss << " --baseline " << shell_quote_if_needed(opts.baseline_snapshot.string());
    }
    for (const auto& p : opts.presets) {
        oss << " --preset " << shell_quote_if_needed(p);
    }
    if (!opts.query.empty() && opts.query != "document intelligence extraction") {
        oss << ' ' << shell_quote_if_needed(opts.query);
    }
    if (opts.extract_mode && opts.filings.empty() && opts.vs_paths.empty()) {
        oss << " --extract";
    }
    if (opts.rank_gpu) {
        oss << " --rank-gpu";
    }
    if (!opts.llm.model.empty()) {
        oss << " --llm " << shell_quote_if_needed(opts.llm.model);
    }
    if (!opts.export_prefix.empty()) {
        oss << " --export " << shell_quote_if_needed(opts.export_prefix.string());
    }
    return oss.str();
}

int run_doctor_check(const CliOptions& opts) {
    const auto gpu = metal_ml::get_device_info();
    const std::filesystem::path lex = opts.lexicon_path.empty()
        ? default_lexicon_cache_path()
        : opts.lexicon_path;
    const std::filesystem::path user_cfg = default_user_config_path();
    const std::filesystem::path local_cfg(".cscraperc");

    std::cout << "cscrape Doctor Readiness Check\n"
              << "==============================\n";
    std::cout << "[GPU / MLX]      ";
    if (!gpu.mlx_enabled) {
        std::cout << "INFO  CPU fallback active (MLX not linked)\n";
    } else if (gpu.metal_available) {
        std::cout << "PASS  MLX " << gpu.mlx_version << " (" << gpu.device_name
                  << ", Metal GPU active)\n";
    } else {
        std::cout << "INFO  MLX " << gpu.mlx_version << " ("
                  << (gpu.device_name.empty() ? "CPU" : gpu.device_name)
                  << ", Metal GPU unavailable in current session — CPU fallback)\n";
    }
#if defined(CSCRAPE_HAS_ZLIB) && CSCRAPE_HAS_ZLIB
    std::cout << "[PDF / zlib]     PASS  FlateDecode decompression enabled\n";
#else
    std::cout << "[PDF / zlib]     WARN  Built without zlib (compressed PDF streams limited)\n";
#endif

    std::error_code ec;
    const bool has_lex = std::filesystem::exists(lex, ec);
    std::cout << "[VADER Lexicon]  " << (has_lex ? "PASS  " : "INFO  ")
              << lex.string() << (has_lex ? " (cached)" : " (will download on first online run)")
              << '\n';

    const bool has_mlx_cli = executable_exists_on_path(opts.llm.mlx_cli_bin);
    const bool has_ollama = executable_exists_on_path("ollama");
    std::cout << "[LLM CLI]        "
              << ((has_mlx_cli || has_ollama) ? "PASS  " : "INFO  ")
              << opts.llm.mlx_cli_bin << (has_mlx_cli ? " (found)" : " (not in PATH)")
              << ", ollama" << (has_ollama ? " (found)" : " (not in PATH)") << '\n';

    FetchOptions ping_opts;
    ping_opts.total_timeout_sec = 2;
    ping_opts.connect_timeout_sec = 1;
    std::string ping_url = opts.llm.endpoint_url;
    if (const std::size_t slash = ping_url.find("/v1/"); slash != std::string::npos) {
        ping_url.replace(slash, ping_url.size() - slash, "/v1/models");
    }
    const auto ping = fetch_url(ping_url, ping_opts);
    std::cout << "[LLM Endpoint]   " << (ping.ok() ? "PASS  " : "INFO  ")
              << opts.llm.endpoint_url
              << (ping.ok() ? " (reachable)" : " (offline / start mlx_lm.server or pass --llm-provider mlx-cli)")
              << '\n';

    std::cout << "[Config Files]   ";
    if (opts.loaded_configs.empty()) {
        std::cout << "NONE  (checked " << user_cfg.string() << " and " << local_cfg.string()
                  << "; run `cscrape --init-config` to create)\n";
    } else {
        std::cout << "PASS  ";
        for (std::size_t i = 0; i < opts.loaded_configs.size(); ++i) {
            if (i > 0) std::cout << ", ";
            std::cout << opts.loaded_configs[i].string();
        }
        std::cout << '\n';
    }
    return 0;
}

std::optional<CliOptions> run_interactive_wizard(
    CliOptions opts,
    std::istream& in,
    std::ostream& out) {
    auto ask = [&](std::string_view prompt, std::string_view def_val = {}) -> std::optional<std::string> {
        out << prompt;
        if (!def_val.empty()) out << " [" << def_val << "]";
        out << ": " << std::flush;
        std::string line;
        if (!std::getline(in, line)) return std::nullopt;
        const std::string_view t = trim_sv(line);
        if (t.empty()) return std::string(def_val);
        return std::string(t);
    };

    out << "\n=== cscrape Interactive Setup ===\n"
        << "  1) Web search + insight synthesis\n"
        << "  2) Analyze local file(s) / folder (PDF, HTML, TXT, MD)\n"
        << "  3) Compare two folders or snapshots (current vs baseline)\n"
        << "  4) System readiness check (--doctor)\n";

    const auto choice_opt = ask("Choose mode (1-4)", "1");
    if (!choice_opt.has_value()) return std::nullopt;
    const std::string choice = *choice_opt;

    if (choice == "4") {
        opts.doctor = true;
        return opts;
    }

    if (choice == "2" || choice == "3") {
        opts.extract_mode = true;
        const auto cur_opt = ask("Path to file or folder to analyze", "data/sample/q2_2026");
        if (!cur_opt.has_value() || cur_opt->empty()) {
            out << "Aborted: input path is required.\n";
            return std::nullopt;
        }
        opts.filings.emplace_back(*cur_opt);

        if (choice == "3") {
            const auto prev_opt = ask("Path to baseline folder or snapshot .json", "data/sample/q1_2026");
            if (!prev_opt.has_value() || prev_opt->empty()) {
                out << "Aborted: baseline path is required.\n";
                return std::nullopt;
            }
            opts.vs_paths.emplace_back(*prev_opt);
        }

        const auto q_opt = ask("Focus query / topic", "regulatory and rate changes");
        if (!q_opt.has_value()) return std::nullopt;
        opts.query = q_opt->empty() ? "document intelligence extraction" : *q_opt;

        const auto preset_opt = ask("Filter preset (regulatory, financial, risk, tech, or blank)", "regulatory");
        if (!preset_opt.has_value()) return std::nullopt;
        if (!preset_opt->empty()) {
            const auto expanded = expand_filter_preset(*preset_opt);
            if (expanded.has_value()) {
                opts.presets.push_back(*preset_opt);
                opts.filters.insert(opts.filters.end(), expanded->begin(), expanded->end());
            } else {
                opts.filters.push_back(*preset_opt);
            }
        }

        const auto exp_opt = ask("Export bundle prefix (writes .csv/.xlsx/.md/.jsonl, blank=stdout only)", "out/report");
        if (!exp_opt.has_value()) return std::nullopt;
        if (!exp_opt->empty()) {
            opts.export_prefix = *exp_opt;
        }
    } else {
        const auto q_opt = ask("Search query or URL");
        if (!q_opt.has_value() || q_opt->empty()) {
            out << "Aborted: query is required.\n";
            return std::nullopt;
        }
        if (looks_like_http_url(*q_opt)) {
            opts.direct_urls.push_back(*q_opt);
            opts.query = "web document extraction";
        } else {
            opts.query = *q_opt;
        }

        const auto exp_opt = ask("Optional export bundle prefix (Enter for terminal view only)", "");
        if (!exp_opt.has_value()) return std::nullopt;
        if (!exp_opt->empty()) {
            opts.export_prefix = *exp_opt;
            opts.extract_mode = true;
        }
    }

    const auto llm_opt = ask("Optional LLM model (Enter to skip local deterministic mode)", opts.llm.model);
    if (!llm_opt.has_value()) return std::nullopt;
    opts.llm.model = *llm_opt;

    resolve_export_bundle(opts);
    out << "\nEquivalent CLI command:\n  " << format_equivalent_command(opts) << "\n\n";
    return opts;
}

} // namespace cli
