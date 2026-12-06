#include "html_parsing/html_parsing.h"
#include "llm_backend/llm_backend.h"
#include "metal_ml/metal_ml.h"
#include "ml_export.h"
#include "pattern_analysis/pattern_analysis.h"
#include "sentiment_analysis/sentiment_analysis.h"
#include "web_scraping/web_scraping.h"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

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
    bool show_help = false;
    std::filesystem::path output_file;
    std::filesystem::path lexicon_path;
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
              << "      --llm <model>           Synthesize patterns via mlx-lm (e.g. mlx-community/Qwen2.5-3B-Instruct-4bit)\n"
              << "      --llm-url <url>         LLM API URL (default: http://127.0.0.1:8080/v1/chat/completions)\n"
              << "      --llm-provider <p>      Backend: auto, mlx-server, mlx-cli, ollama, openai (default: auto)\n"
              << "      --llm-max-tokens <n>    Max tokens for LLM synthesis (default: 768)\n"
              << "      --mlx-cli <bin>         Path to mlx_lm.generate binary (default: mlx_lm.generate)\n"
              << "      --mlx-python <path>     Optional Python venv binary containing mlx_lm\n"
              << "      --llm-api-key <key>     Optional bearer token for OpenAI-compatible servers\n"
              << "      --jsonl                 Emit ML-ready JSONL records to stdout\n"
              << "  -o, --out <file.jsonl>      Write ML-ready JSONL records + corpus summary to file\n"
              << "  -h, --help                  Show this help message\n";
}

bool parse_size_arg(const char* value, std::size_t& out) {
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
    try {
        std::size_t idx = 0;
        const double parsed = std::stod(value, &idx);
        if (value[idx] != '\0' || parsed < 0.0 || parsed > 1.0) return false;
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
        std::cerr << "Error: Search query is required.\n";
        return std::nullopt;
    }
    return opts;
}

const char* color_for_label(std::string_view label) {
    if (label == "positive") return "\033[32m";
    if (label == "negative") return "\033[31m";
    return "\033[33m";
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
        if (lower_contains(content_type, "application/pdf") ||
            lower_contains(content_type, "image/") ||
            lower_contains(content_type, "audio/") ||
            lower_contains(content_type, "video/") ||
            lower_contains(content_type, "application/zip") ||
            lower_contains(content_type, "application/octet-stream")) {
            return false;
        }
        return lower_contains(content_type, "text/html") ||
               lower_contains(content_type, "application/xhtml") ||
               lower_contains(content_type, "text/plain");
    }

    return !lower_contains(url, ".pdf");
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

void print_corpus_patterns(const CorpusPatterns& corpus) {
    std::cout << "\033[35m=== Corpus Pattern Synthesis ===\033[0m\n"
              << "Sources: " << corpus.fetched_docs << "/" << corpus.total_docs
              << " fetched (" << corpus.unique_docs << " unique)\n";

    if (corpus.has_sentiment) {
        std::cout << std::fixed << std::setprecision(3)
                  << "Stance:  " << corpus.consensus_stance
                  << " (avg=" << corpus.avg_sentiment
                  << ", range=[" << corpus.min_sentiment << ", " << corpus.max_sentiment
                  << "], stddev=" << corpus.sentiment_stddev << ")\n";
    }

    if (!corpus.source_breakdown.empty()) {
        std::cout << "Source Mix: ";
        for (std::size_t i = 0; i < corpus.source_breakdown.size(); ++i) {
            const auto& cs = corpus.source_breakdown[i];
            if (i > 0) std::cout << " | ";
            std::cout << cs.category << "=" << cs.doc_count;
            if (cs.has_sentiment) {
                std::cout << " (avg=" << std::fixed << std::setprecision(2) << cs.avg_sentiment << ")";
            }
        }
        std::cout << '\n';
    }

    if (!corpus.top_entities.empty()) {
        std::cout << "Top Entities: ";
        for (std::size_t i = 0; i < corpus.top_entities.size() && i < 8; ++i) {
            if (i > 0) std::cout << ", ";
            std::cout << corpus.top_entities[i].value
                      << " (" << corpus.top_entities[i].doc_count << " docs)";
        }
        std::cout << '\n';
    }

    if (!corpus.notable_metrics.empty()) {
        std::cout << "Key Metrics:  ";
        for (std::size_t i = 0; i < corpus.notable_metrics.size() && i < 8; ++i) {
            if (i > 0) std::cout << ", ";
            std::cout << corpus.notable_metrics[i];
        }
        std::cout << '\n';
    }

    if (!corpus.top_years.empty()) {
        std::cout << "Timeline:     ";
        for (std::size_t i = 0; i < corpus.top_years.size() && i < 6; ++i) {
            if (i > 0) std::cout << ", ";
            std::cout << corpus.top_years[i].value;
        }
        std::cout << '\n';
    }
    std::cout << '\n';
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

    const auto search_results = scrape_duckduckgo(opts.query, opts.limit, fetch_opts);
    if (search_results.empty()) {
        std::cerr << "No search results found for \"" << opts.query << "\".\n";
        return 1;
    }

    std::vector<std::string> urls;
    urls.reserve(search_results.size());
    for (const auto& sr : search_results) {
        urls.push_back(sr.url);
    }

    const auto fetched_pages = fetch_urls_concurrent(urls, opts.concurrency, fetch_opts);
    const std::string timestamp = current_iso8601_utc();

    std::vector<ScrapedRecord> records(search_results.size());
    std::vector<std::string> doc_texts(search_results.size());

    for (std::size_t idx = 0; idx < search_results.size(); ++idx) {
        ScrapedRecord& record = records[idx];
        record.query = opts.query;
        record.rank = idx + 1;
        record.search_result = search_results[idx];
        record.fetch_result = fetched_pages[idx];
        record.fetched_at_iso8601 = timestamp;

        if (record.fetch_result.ok() &&
            is_parseable_text_response(record.fetch_result.content_type, record.search_result.url)) {
            record.document = extract_document_from_html(record.fetch_result.body);
            doc_texts[idx] = record.document.text.empty()
                ? record.search_result.snippet
                : record.document.text;
            if (analyzer.has_value() && !record.document.text.empty()) {
                record.sentiment = analyzer->analyze(record.document.text);
            }
        } else {
            doc_texts[idx] = record.search_result.snippet;
        }
        record.patterns = extract_document_patterns(
            record.search_result.url, opts.query, record.document);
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
        corpus_inputs.push_back(std::move(ci));
    }

    const CorpusPatterns corpus = synthesize_corpus_patterns(corpus_inputs);

    LlmSynthesisResult llm_result;
    if (!opts.llm.model.empty()) {
        if (!opts.jsonl_stdout) {
            std::cout << "\033[35m[Synthesizing corpus patterns via LLM '" << opts.llm.model
                      << "'...]\033[0m\n";
        }
        llm_result = synthesize_corpus_with_llm(opts.query, corpus_inputs, corpus, opts.llm);
    }

    if (opts.rank_gpu) {
        std::stable_sort(records.begin(), records.end(), [](const ScrapedRecord& a, const ScrapedRecord& b) {
            if (a.fetch_result.ok() != b.fetch_result.ok()) {
                return a.fetch_result.ok() > b.fetch_result.ok();
            }
            return a.semantic.query_relevance > b.semantic.query_relevance;
        });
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

    if (!opts.jsonl_stdout) {
        std::cout << "\033[35m[ML Backend: " << batch_ml.backend
                  << " | Batch similarity: " << std::fixed << std::setprecision(2)
                  << batch_ml.compute_ms << " ms]\033[0m\n\n";
    }

    for (const auto& record : records) {
        if (opts.jsonl_stdout || file_out.is_open()) {
            const std::string json_line = serialize_record_jsonl(record);
            if (opts.jsonl_stdout) {
                std::cout << json_line << '\n';
            }
            if (file_out.is_open()) {
                file_out << json_line << '\n';
            }
        }

        if (!opts.jsonl_stdout) {
            std::cout << "\033[33m" << record.rank << ". " << record.search_result.title << "\033[0m"
                      << " \033[90m[" << record.patterns.source_category
                      << " · " << record.patterns.domain << "]\033[0m\n"
                      << "   \033[36mURL:\033[0m " << record.search_result.url << '\n';

            if (!record.fetch_result.ok()) {
                std::cerr << "   \033[31mFetch Error:\033[0m HTTP " << record.fetch_result.http_status
                          << (record.fetch_result.error.empty() ? "" : (" (" + record.fetch_result.error + ")"))
                          << '\n';
            } else if (!is_parseable_text_response(record.fetch_result.content_type, record.search_result.url)) {
                std::cout << "   \033[90mSkipped binary/non-HTML body ("
                          << (record.fetch_result.content_type.empty() ? "binary" : record.fetch_result.content_type)
                          << ", " << static_cast<long>(record.fetch_result.elapsed_ms) << " ms)\033[0m\n";
            } else {
                std::cout << "   \033[36mWords:\033[0m " << record.document.word_count
                          << " (" << static_cast<long>(record.fetch_result.elapsed_ms) << " ms)"
                          << " | \033[36mRelevance:\033[0m " << std::fixed << std::setprecision(3)
                          << record.semantic.query_relevance;
                if (record.semantic.is_near_duplicate) {
                    std::cout << " \033[31m[near-duplicate of #"
                              << record.semantic.duplicate_of_rank << "]\033[0m";
                }
                std::cout << '\n';

                if (record.sentiment.has_value()) {
                    std::cout << "   \033[36mSentiment:\033[0m "
                              << color_for_label(record.sentiment->label) << record.sentiment->label << "\033[0m"
                              << " (compound=" << record.sentiment->compound
                              << ", mean=" << record.sentiment->mean_score
                              << ", matched=" << record.sentiment->matched_tokens
                              << "/" << record.sentiment->total_tokens << ")\n";
                } else {
                    std::cout << "   \033[36mSentiment:\033[0m unavailable (no lexicon matches)\n";
                }

                if (!record.patterns.entities.empty()) {
                    std::cout << "   \033[36mEntities:\033[0m ";
                    for (std::size_t i = 0; i < record.patterns.entities.size() && i < 5; ++i) {
                        if (i > 0) std::cout << ", ";
                        std::cout << record.patterns.entities[i];
                    }
                    std::cout << '\n';
                }
                if (!record.patterns.metrics.empty()) {
                    std::cout << "   \033[36mMetrics:\033[0m ";
                    for (std::size_t i = 0; i < record.patterns.metrics.size() && i < 5; ++i) {
                        if (i > 0) std::cout << ", ";
                        std::cout << record.patterns.metrics[i];
                    }
                    std::cout << '\n';
                }
                if (!record.patterns.key_sentences.empty()) {
                    std::cout << "   \033[36mHighlight:\033[0m "
                              << record.patterns.key_sentences.front() << '\n';
                }
            }
            std::cout << '\n';
        }
    }

    if (opts.jsonl_stdout || file_out.is_open()) {
        const std::string summary_line = serialize_corpus_summary_json(
            opts.query, corpus, opts.llm.model.empty() ? nullptr : &llm_result);
        if (opts.jsonl_stdout) {
            std::cout << summary_line << '\n';
        }
        if (file_out.is_open()) {
            file_out << summary_line << '\n';
        }
    }

    if (!opts.jsonl_stdout) {
        print_corpus_patterns(corpus);
        if (!opts.llm.model.empty()) {
            if (llm_result.ok) {
                std::cout << "\033[35m=== LLM Pattern Synthesis (" << llm_result.provider_used
                          << ": " << llm_result.model << ", "
                          << static_cast<long>(llm_result.elapsed_ms) << " ms) ===\033[0m\n"
                          << llm_result.content << "\n\n";
            } else {
                std::cerr << "\033[33mLLM Synthesis skipped:\033[0m " << llm_result.error << '\n';
            }
        }
    }

    if (file_out.is_open()) {
        std::cout << "Saved " << records.size() << " JSONL records + corpus summary to "
                  << opts.output_file.string() << '\n';
    }

    return 0;
}
