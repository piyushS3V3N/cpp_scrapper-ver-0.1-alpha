#include "app/cli_helpers.h"
#include "batch/batch_runner.h"
#include "chain/chain_tracker.h"
#include "common/ml_export.h"
#include "html_parsing/html_parsing.h"
#include "impact/impact_engine.h"
#include "intel/intel_engine.h"
#include "intel/pdf_parser.h"
#include "intel/tabular_export.h"
#include "llm_backend/llm_backend.h"
#include "metal_batch/metal_batch.h"
#include "metal_ml/metal_ml.h"
#include "pattern_analysis/pattern_analysis.h"
#include "prefilter/section_prefilter.h"
#include "provenance/provenance.h"
#include "sentiment_analysis/sentiment_analysis.h"
#include "ui/markdown_ui.h"
#include "web_scraping/web_scraping.h"

#include <algorithm>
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
           cli::has_ci_suffix(url, ".pdf") ||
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
        return cli::has_ci_suffix(url, ext);
    });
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

bool stdout_supports_color(const cli::CliOptions& opts) {
    if (opts.no_color || std::getenv("NO_COLOR") != nullptr) {
        return false;
    }
#if defined(_WIN32)
    return false;
#else
    return isatty(STDOUT_FILENO) == 1;
#endif
}

CorpusDocumentInput record_to_corpus_input(const ScrapedRecord& rec) {
    CorpusDocumentInput ci;
    ci.url = rec.search_result.url;
    ci.document = rec.document;
    ci.patterns = rec.patterns;
    if (rec.sentiment.has_value()) {
        ci.sentiment_compound = rec.sentiment->compound;
    }
    ci.is_near_duplicate = rec.semantic.is_near_duplicate;
    ci.fetch_ok = rec.fetch_result.ok();
    if (!rec.fetch_result.ok()) {
        ci.status_note = "HTTP " + std::to_string(rec.fetch_result.http_status);
        if (!rec.fetch_result.error.empty()) {
            ci.status_note += " (" + rec.fetch_result.error + ")";
        }
    } else if (!is_parseable_text_response(rec.fetch_result.content_type, rec.search_result.url)) {
        ci.status_note = "skipped non-HTML (" +
                         (rec.fetch_result.content_type.empty()
                              ? std::string("binary")
                              : rec.fetch_result.content_type) +
                         ")";
    } else if (rec.document.word_count == 0) {
        ci.status_note = "0 words extracted (dynamic JS or empty page)";
    }
    return ci;
}

std::optional<intel::CorpusSnapshot> load_or_build_baseline(
    const cli::CliOptions& opts,
    std::string_view timestamp,
    const SentimentAnalyzer* analyzer) {
    std::optional<intel::CorpusSnapshot> baseline;
    auto merge_snap = [&](intel::CorpusSnapshot next) {
        if (!baseline.has_value()) {
            baseline = std::move(next);
            return;
        }
        baseline->entries.insert(
            baseline->entries.end(),
            std::make_move_iterator(next.entries.begin()),
            std::make_move_iterator(next.entries.end()));
    };

    if (!opts.baseline_snapshot.empty()) {
        auto snap = intel::load_snapshot_json(opts.baseline_snapshot);
        if (snap.has_value()) {
            merge_snap(std::move(*snap));
        } else {
            std::cerr << "Warning: Could not load baseline snapshot '"
                      << opts.baseline_snapshot.string() << "'; skipping.\n";
        }
    }

    std::vector<std::filesystem::path> vs_filing_inputs;
    for (const auto& vp : opts.vs_paths) {
        std::error_code ec;
        if (cli::has_ci_suffix(vp.string(), ".json") && std::filesystem::is_regular_file(vp, ec)) {
            auto snap = intel::load_snapshot_json(vp);
            if (snap.has_value()) {
                merge_snap(std::move(*snap));
            } else {
                std::cerr << "Warning: Could not load baseline snapshot '" << vp.string() << "'.\n";
            }
        } else {
            vs_filing_inputs.push_back(vp);
        }
    }

    if (!vs_filing_inputs.empty()) {
        const auto vs_files = cli::collect_filing_paths(vs_filing_inputs);
        if (vs_files.empty()) {
            std::cerr << "Warning: No readable filings found under --vs baseline path(s).\n";
        } else {
            std::vector<ScrapedRecord> vs_records;
            std::vector<std::string> vs_texts;
            cli::ingest_local_filings(
                vs_files, opts.query, timestamp, 0, analyzer, vs_records, vs_texts);
            std::vector<CorpusDocumentInput> vs_inputs;
            vs_inputs.reserve(vs_records.size());
            std::transform(vs_records.begin(), vs_records.end(),
                           std::back_inserter(vs_inputs), record_to_corpus_input);
            merge_snap(intel::build_corpus_snapshot(opts.query, timestamp, vs_inputs));
        }
    }

    return baseline;
}

} // namespace

int main(int argc, char* argv[]) {
    if (argc >= 2) {
        const std::string_view subcmd = argv[1];
        if (subcmd == "chain") {
            return chain::run_chain_cli(argc - 1, argv + 1);
        }
        if (subcmd == "impact") {
            return impact::run_impact_cli(argc - 1, argv + 1);
        }
        if (subcmd == "prefilter") {
            return prefilter::run_prefilter_cli(argc - 1, argv + 1);
        }
        if (subcmd == "verify") {
            return provenance::run_verify_cli(argc - 1, argv + 1);
        }
        if (subcmd == "batch") {
            return batch::run_batch_cli(argc - 1, argv + 1);
        }
        if (subcmd == "bench-kv") {
            return metal_batch::run_kv_benchmark_cli(argc - 1, argv + 1);
        }
    }

    auto parsed = cli::parse_args(argc, argv);
    if (!parsed.has_value()) {
        cli::print_usage(argc > 0 ? argv[0] : "cscrape");
        return 1;
    }

    cli::CliOptions opts = std::move(*parsed);
    if (opts.show_help) {
        cli::print_usage(argc > 0 ? argv[0] : "cscrape");
        return 0;
    }

    if (opts.init_config) {
        const auto cfg_path = cli::default_user_config_path();
        if (!cli::write_starter_config(cfg_path)) {
            std::cerr << "Error: Could not write starter config to '" << cfg_path.string() << "'.\n";
            return 1;
        }
        std::cout << "Created starter config at: " << cfg_path.string() << '\n';
        if (opts.query.empty() && !opts.doctor && !opts.gpu_info && !opts.interactive) {
            return 0;
        }
    }

    if (opts.interactive) {
        auto wiz = cli::run_interactive_wizard(std::move(opts));
        if (!wiz.has_value()) {
            return 1;
        }
        opts = std::move(*wiz);
    }

    if (opts.doctor) {
        return cli::run_doctor_check(opts);
    }

    if (opts.gpu_info) {
        print_gpu_info();
        if (opts.query.empty()) {
            return 0;
        }
    }

    const std::filesystem::path lexicon_cache =
        opts.lexicon_path.empty() ? cli::default_lexicon_cache_path() : opts.lexicon_path;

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

    const auto local_filings = cli::collect_filing_paths(opts.filings);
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

    const std::size_t web_count = search_resp.results.size();
    std::vector<ScrapedRecord> records(web_count);
    std::vector<std::string> doc_texts(web_count);

    for (std::size_t idx = 0; idx < web_count; ++idx) {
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

    if (!local_filings.empty()) {
        std::vector<ScrapedRecord> local_records;
        std::vector<std::string> local_texts;
        cli::ingest_local_filings(
            local_filings,
            opts.query,
            timestamp,
            web_count,
            analyzer.has_value() ? &(*analyzer) : nullptr,
            local_records,
            local_texts);
        records.insert(records.end(),
                       std::make_move_iterator(local_records.begin()),
                       std::make_move_iterator(local_records.end()));
        doc_texts.insert(doc_texts.end(),
                         std::make_move_iterator(local_texts.begin()),
                         std::make_move_iterator(local_texts.end()));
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
        corpus_inputs.push_back(record_to_corpus_input(records[idx]));
    }

    const CorpusPatterns corpus = synthesize_corpus_patterns(corpus_inputs);

    LlmSynthesisResult llm_result;
    std::optional<intel::IntelReport> intel_report;

    if (opts.extract_mode) {
        const auto baseline_snap = load_or_build_baseline(
            opts, timestamp, analyzer.has_value() ? &(*analyzer) : nullptr);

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

        if (!opts.alerts_csv_output_file.empty()) {
            if (!intel::write_change_alerts_csv_file(
                    intel_report->change_alerts, opts.alerts_csv_output_file)) {
                std::cerr << "Error: Could not write alerts CSV '"
                          << opts.alerts_csv_output_file.string() << "'.\n";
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

    if (!opts.jsonl_stdout) {
        if (file_out.is_open()) {
            std::cerr << "Saved " << records.size() << " JSONL records + summary to "
                      << opts.output_file.string() << '\n';
        }
        if (!opts.md_output_file.empty()) {
            std::cerr << "Saved Markdown report to " << opts.md_output_file.string() << '\n';
        }
        if (!opts.csv_output_file.empty()) {
            std::cerr << "Saved CSV findings table to " << opts.csv_output_file.string() << '\n';
        }
        if (!opts.alerts_csv_output_file.empty()) {
            std::cerr << "Saved Change Alerts CSV to " << opts.alerts_csv_output_file.string() << '\n';
        }
        if (!opts.xlsx_output_file.empty()) {
            std::cerr << "Saved Excel workbook to " << opts.xlsx_output_file.string() << '\n';
        }
        if (!opts.save_snapshot.empty()) {
            std::cerr << "Saved corpus snapshot to " << opts.save_snapshot.string() << '\n';
        }
    }

    return 0;
}
