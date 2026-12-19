#include "batch_runner.h"

#include "common/doc_loader.h"
#include "common/ml_export.h"
#include "intel/tabular_export.h"
#include "pattern_analysis/pattern_analysis.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <thread>

namespace batch {
namespace {

std::string to_lower_ascii(std::string_view sv) {
    std::string out(sv.size(), '\0');
    std::transform(sv.begin(), sv.end(), out.begin(), [](char c) {
        return static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    });
    return out;
}

bool is_supported_batch_doc(const std::filesystem::path& p) {
    const std::string ext = to_lower_ascii(p.extension().string());
    return ext == ".pdf" || ext == ".html" || ext == ".htm" || ext == ".txt" || ext == ".md";
}

std::vector<std::string> split_sectors_csv(std::string_view sv) {
    std::vector<std::string> out;
    std::size_t pos = 0;
    while (pos < sv.size()) {
        std::size_t comma = sv.find(',', pos);
        if (comma == std::string_view::npos) comma = sv.size();
        std::string_view sub = sv.substr(pos, comma - pos);
        while (!sub.empty() && std::isspace(static_cast<unsigned char>(sub.front()))) sub.remove_prefix(1);
        while (!sub.empty() && std::isspace(static_cast<unsigned char>(sub.back()))) sub.remove_suffix(1);
        if (!sub.empty()) out.emplace_back(sub);
        pos = comma + 1;
    }
    return out;
}

void draw_progress(std::size_t done, std::size_t total, std::string_view label, double ms) {
    if (total == 0) return;
    constexpr int kWidth = 22;
    const int filled = static_cast<int>((done * kWidth) / total);
    std::cerr << '\r' << '[';
    for (int i = 0; i < kWidth; ++i) {
        std::cerr << (i < filled ? '=' : (i == filled ? '>' : ' '));
    }
    std::cerr << "] " << done << '/' << total << ' ' << label
              << " (" << std::fixed << std::setprecision(1) << ms << " ms)   " << std::flush;
    if (done == total) std::cerr << '\n';
}

struct WorkerItem {
    std::filesystem::path path;
    common::LoadedDocument loaded;
    prefilter::PrefilterResult prefilter_res;
    CorpusDocumentInput corpus_doc;
    double extract_ms = 0.0;
    double prefilter_ms = 0.0;
    std::string stage_failed;
    std::string error;
};

} // namespace

BatchReport run_batch_pipeline(const BatchConfig& config) {
    const auto t_start = std::chrono::steady_clock::now();
    BatchReport report;

    std::error_code ec;
    std::filesystem::create_directories(config.output_dir, ec);
    std::filesystem::create_directories(config.state_dir, ec);

    std::vector<std::filesystem::path> files;
    if (std::filesystem::is_directory(config.source_dir, ec)) {
        for (const auto& entry : std::filesystem::recursive_directory_iterator(config.source_dir, ec)) {
            if (entry.is_regular_file(ec) && is_supported_batch_doc(entry.path())) {
                files.push_back(entry.path());
            }
        }
    } else if (std::filesystem::is_regular_file(config.source_dir, ec)) {
        files.push_back(config.source_dir);
    }
    std::sort(files.begin(), files.end());
    report.total_files = files.size();

    prefilter::SectorProfile custom_profile;
    const bool has_custom_profile =
        !config.profile_path.empty() &&
        prefilter::load_sector_profile_json(config.profile_path, config.sectors, custom_profile);
    const auto profile = prefilter::build_sector_profile(
        config.sectors, has_custom_profile ? &custom_profile : nullptr);

    // Stage 1: Parallel deterministic extraction & TF-IDF/regex prefiltering across CPU cores
    std::vector<WorkerItem> work(files.size());
    for (std::size_t i = 0; i < files.size(); ++i) {
        work[i].path = files[i];
    }

    const std::size_t hw = std::max<std::size_t>(2u, std::thread::hardware_concurrency());
    const std::size_t num_workers = config.workers > 0
        ? std::min(config.workers, std::max<std::size_t>(1u, files.size()))
        : std::min(hw, std::max<std::size_t>(1u, files.size()));

    std::atomic<std::size_t> next_idx{0};
    std::vector<std::thread> pool;
    pool.reserve(num_workers);

    for (std::size_t w = 0; w < num_workers; ++w) {
        pool.emplace_back([&]() {
            while (true) {
                const std::size_t idx = next_idx.fetch_add(1u, std::memory_order_relaxed);
                if (idx >= work.size()) break;

                auto& item = work[idx];
                try {
                    const auto t_e0 = std::chrono::steady_clock::now();
                    item.loaded = common::load_local_document(item.path);
                    const auto t_e1 = std::chrono::steady_clock::now();
                    item.extract_ms = std::chrono::duration<double, std::milli>(t_e1 - t_e0).count();

                    if (!item.loaded.ok) {
                        item.stage_failed = "extract";
                        item.error = item.loaded.error;
                        continue;
                    }

                    const auto t_p0 = std::chrono::steady_clock::now();
                    item.prefilter_res = prefilter::score_and_filter_sections(
                        item.path.filename().string(),
                        "sha256:" + item.loaded.sha256,
                        item.loaded.doc.text,
                        item.loaded.page_texts,
                        profile,
                        config.top_k);
                    const auto t_p1 = std::chrono::steady_clock::now();
                    item.prefilter_ms = std::chrono::duration<double, std::milli>(t_p1 - t_p0).count();

                    item.corpus_doc.url = item.path.string();
                    item.corpus_doc.document = item.loaded.doc;
                    item.corpus_doc.patterns = extract_document_patterns(
                        item.path.string(), "batch intelligence", item.loaded.doc);
                    item.corpus_doc.fetch_ok = true;
                } catch (const std::exception& ex) {
                    item.stage_failed = "worker";
                    item.error = ex.what();
                } catch (...) {
                    item.stage_failed = "worker";
                    item.error = "Unknown extraction exception";
                }
            }
        });
    }
    for (auto& t : pool) t.join();

    // Stage 2: Serialized chain, impact, single-context Metal LLM batch, and provenance
    const std::string shared_sys_prompt =
        "You are a regulatory intelligence engine extracting structured findings, "
        "exact thresholds, dates, and verbatim citations from pre-filtered sections.";

    metal_batch::BatchInferenceSession llm_session;
    llm_session.begin(config.llm, shared_sys_prompt);

    intel::IntelReport aggregate_intel;
    std::vector<ScrapedRecord> aggregate_records;
    std::vector<common::LoadedDocument> loaded_docs_ok;

    for (std::size_t idx = 0; idx < work.size(); ++idx) {
        const auto& item = work[idx];
        if (!item.error.empty()) {
            ++report.failed;
            report.errors.push_back(BatchError{item.path, item.stage_failed, item.error});
            if (config.show_progress) {
                draw_progress(idx + 1u, work.size(), item.path.filename().string() + " [ERR]", item.extract_ms);
            }
            continue;
        }

        const auto t_d0 = std::chrono::steady_clock::now();
        BatchDocResult doc_res;
        doc_res.ok = true;
        doc_res.path = item.path;
        doc_res.filename = item.path.filename().string();
        doc_res.sha256 = item.loaded.sha256;
        doc_res.extract_ms = item.extract_ms;
        doc_res.prefilter_ms = item.prefilter_ms;
        doc_res.top_sections = item.prefilter_res.top_sections;

        // Track in chain.db (per document filename/source key)
        chain::track_document_chain(item.path.string(), "batch", 0, config.state_dir, nullptr);

        // Impact against corpus if specified
        if (!config.corpus_dir.empty()) {
            const auto imp = impact::analyze_cross_document_impact(
                item.path, config.corpus_dir, config.state_dir, nullptr);
            if (imp.ok) {
                doc_res.impact_edges = imp.edges;
            }
        }

        // Convert top-K prefiltered sections into IntelChunks for LLM or deterministic extraction
        std::vector<intel::IntelChunk> doc_chunks;
        doc_chunks.reserve(doc_res.top_sections.size());
        for (const auto& s : doc_res.top_sections) {
            intel::IntelChunk ch;
            ch.source_index = 1;
            ch.source_title = item.loaded.doc.title;
            ch.publication_date = item.loaded.doc.published_at.empty() ? "N/A" : item.loaded.doc.published_at;
            ch.source_url = item.path.string();
            ch.text = s.section.text;
            ch.score = s.score;
            doc_chunks.push_back(std::move(ch));
        }

        const std::vector<CorpusDocumentInput> single_corpus = {item.corpus_doc};
        std::vector<intel::ExtractedFinding> doc_findings;
        std::vector<intel::ChangeAlert> doc_alerts;

        const bool want_llm = !config.llm.model.empty();
        const std::string prompt = intel::build_intel_extraction_prompt(
            "regulatory compliance extraction", doc_chunks, {});
        const auto infer_out = llm_session.infer(prompt, want_llm);
        doc_res.llm_ms = infer_out.elapsed_ms;

        bool llm_parsed = false;
        if (want_llm && infer_out.ok) {
            llm_parsed = intel::parse_and_verify_intel_json(
                infer_out.content, single_corpus, doc_findings, doc_alerts);
        }
        if (!llm_parsed) {
            intel::extract_deterministic_intel_findings(
                single_corpus, doc_chunks, {}, doc_findings, doc_alerts);
        }

        // Attach provenance chain-of-custody (page, paragraph, char_offset, version_hash)
        const std::string model_label =
            llm_parsed ? config.llm.model : std::string("deterministic-cpp");
        doc_res.provenance = provenance::build_provenance_for_findings(
            doc_findings, {item.loaded}, model_label);
        doc_res.findings = doc_findings;

        for (auto& f : doc_findings) aggregate_intel.findings.push_back(std::move(f));
        for (auto& a : doc_alerts) aggregate_intel.change_alerts.push_back(std::move(a));

        aggregate_intel.prefilter.total_input_bytes += item.loaded.raw_bytes.size();
        aggregate_intel.prefilter.total_chunks += item.prefilter_res.total_sections;
        aggregate_intel.prefilter.selected_chunks += doc_chunks.size();
        for (const auto& c : doc_chunks) {
            aggregate_intel.prefilter.selected_bytes += c.text.size();
        }

        ScrapedRecord sr;
        sr.rank = report.succeeded + 1u;
        sr.query = "batch";
        sr.search_result.title = item.loaded.doc.title;
        sr.search_result.url = item.path.string();
        sr.fetch_result.http_status = 200;
        sr.document = item.loaded.doc;
        sr.patterns = item.corpus_doc.patterns;
        aggregate_records.push_back(std::move(sr));
        loaded_docs_ok.push_back(item.loaded);

        const auto t_d1 = std::chrono::steady_clock::now();
        doc_res.total_ms = item.extract_ms + item.prefilter_ms +
                           std::chrono::duration<double, std::milli>(t_d1 - t_d0).count();

        ++report.succeeded;
        if (config.show_progress) {
            draw_progress(idx + 1u, work.size(), doc_res.filename, doc_res.total_ms);
        }
        report.documents.push_back(std::move(doc_res));
    }

    report.kv_stats = llm_session.stats();
    llm_session.end();

    if (aggregate_intel.prefilter.total_input_bytes > 0) {
        const double kept = static_cast<double>(aggregate_intel.prefilter.selected_bytes) /
                            static_cast<double>(aggregate_intel.prefilter.total_input_bytes);
        aggregate_intel.prefilter.reduction_pct = std::max(0.0, (1.0 - kept) * 100.0);
    }

    // Export 3 formats (Excel summary, JSONL detail with provenance, Markdown narrative) + errors.jsonl
    report.xlsx_path = config.output_dir / "batch_summary.xlsx";
    report.jsonl_path = config.output_dir / "batch_detail.jsonl";
    report.md_path = config.output_dir / "batch_report.md";
    report.errors_path = config.output_dir / "errors.jsonl";

    intel::write_intel_xlsx_file(
        "Batch Document Intelligence", aggregate_intel, aggregate_records, report.xlsx_path);

    {
        std::ofstream jofs(report.jsonl_path, std::ios::trunc);
        jofs << std::fixed << std::setprecision(2);
        for (const auto& d : report.documents) {
            jofs << '{'
                 << "\"type\":\"batch_document\","
                 << "\"filename\":\"" << json_escape(d.filename) << "\","
                 << "\"path\":\"" << json_escape(d.path.string()) << "\","
                 << "\"version_hash\":\"sha256:" << json_escape(d.sha256) << "\","
                 << "\"timing_ms\":{"
                 << "\"extract\":" << d.extract_ms << ','
                 << "\"prefilter\":" << d.prefilter_ms << ','
                 << "\"llm\":" << d.llm_ms << ','
                 << "\"total\":" << d.total_ms << "},"
                 << "\"top_sections\":" << d.top_sections.size() << ','
                 << "\"impact_edges\":" << d.impact_edges.size() << ','
                 << "\"findings\":[";
            for (std::size_t fi = 0; fi < d.findings.size(); ++fi) {
                const auto& f = d.findings[fi];
                if (fi > 0) jofs << ',';
                jofs << "{\"topic\":\"" << json_escape(f.topic) << "\","
                     << "\"quantitative_impact\":\"" << json_escape(f.quantitative_impact) << "\","
                     << "\"verbatim_quote\":\"" << json_escape(f.verbatim_quote) << "\","
                     << "\"source_url\":\"" << json_escape(f.source_url) << "\"}";
            }
            jofs << "],\"provenance\":[";
            for (std::size_t pi = 0; pi < d.provenance.size(); ++pi) {
                const auto& pr = d.provenance[pi];
                if (pi > 0) jofs << ',';
                jofs << "{\"claim\":\"" << json_escape(pr.claim) << "\","
                     << "\"source_doc\":\"" << json_escape(pr.source_doc) << "\","
                     << "\"version_hash\":\"" << json_escape(pr.version_hash) << "\","
                     << "\"page\":" << pr.page << ','
                     << "\"paragraph\":\"" << json_escape(pr.paragraph) << "\","
                     << "\"char_offset\":[" << pr.char_start << ',' << pr.char_end << "],"
                     << "\"verified_at\":\"" << json_escape(pr.verified_at) << "\","
                     << "\"confidence\":" << pr.confidence << ','
                     << "\"status\":\"" << json_escape(pr.status) << "\"}";
            }
            jofs << "]}\n";
        }
    }

    {
        std::ofstream mofs(report.md_path, std::ios::trunc);
        mofs << std::fixed << std::setprecision(2);
        mofs << "# Batch Document Intelligence Report\n\n"
             << "> **Files:** `" << report.total_files << "`"
             << " | **Succeeded:** `" << report.succeeded << "`"
             << " | **Failed:** `" << report.failed << "`"
             << " | **KV Pool:** `" << report.kv_stats.backend << "` (`"
             << report.kv_stats.vram_ratio << "x` peak/baseline, reallocs=`"
             << report.kv_stats.reallocations << "`, prefix_reuses=`"
             << report.kv_stats.prefix_reuses << "`)\n\n";

        mofs << "## Per-Document Processing & Timing\n\n"
             << "| Document | Findings | Impacts | Extract (ms) | Prefilter (ms) | Total (ms) |\n"
             << "| --- | --- | --- | --- | --- | --- |\n";
        for (const auto& d : report.documents) {
            mofs << "| " << d.filename
                 << " | " << d.findings.size()
                 << " | " << d.impact_edges.size()
                 << " | " << d.extract_ms
                 << " | " << d.prefilter_ms
                 << " | " << d.total_ms << " |\n";
        }

        if (!report.errors.empty()) {
            mofs << "\n## Isolated Document Errors\n\n";
            for (const auto& er : report.errors) {
                mofs << "- `" << er.path.filename().string() << "` [" << er.stage << "]: "
                     << er.error << '\n';
            }
        }
    }

    {
        std::ofstream eofs(report.errors_path, std::ios::trunc);
        for (const auto& er : report.errors) {
            eofs << "{\"path\":\"" << json_escape(er.path.string()) << "\","
                 << "\"stage\":\"" << json_escape(er.stage) << "\","
                 << "\"error\":\"" << json_escape(er.error) << "\"}\n";
        }
    }

    const auto t_end = std::chrono::steady_clock::now();
    report.total_elapsed_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    return report;
}

int run_batch_cli(int argc, char* argv[]) {
    BatchConfig cfg;

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        auto next_val = [&](const char* f) -> const char* {
            if (i + 1 >= argc) {
                std::cerr << "Error: Missing value for " << f << '\n';
                return nullptr;
            }
            return argv[++i];
        };
        if (arg == "-h" || arg == "--help") {
            std::cerr << "Usage: cscrape batch --source ./inbox/ [--corpus ./circulars/] "
                      << "[--sectors \"NBFC\"] [--profile ./profile.json] "
                      << "[--model qwen3-8b.gguf] [--output ./reports/] [--top-k 5] [--quiet]\n";
            return 0;
        } else if (arg == "--source" || arg == "-s") {
            const char* v = next_val(argv[i]);
            if (!v) return 1;
            cfg.source_dir = v;
        } else if (arg == "--corpus") {
            const char* v = next_val(argv[i]);
            if (!v) return 1;
            cfg.corpus_dir = v;
        } else if (arg == "--sectors") {
            const char* v = next_val(argv[i]);
            if (!v) return 1;
            for (auto& s : split_sectors_csv(v)) cfg.sectors.push_back(std::move(s));
        } else if (arg == "--profile") {
            const char* v = next_val(argv[i]);
            if (!v) return 1;
            cfg.profile_path = v;
        } else if (arg == "--model" || arg == "--llm") {
            const char* v = next_val(argv[i]);
            if (!v) return 1;
            cfg.llm.model = v;
        } else if (arg == "--llm-url") {
            const char* v = next_val(argv[i]);
            if (!v) return 1;
            cfg.llm.endpoint_url = v;
        } else if (arg == "--output" || arg == "-o") {
            const char* v = next_val(argv[i]);
            if (!v) return 1;
            cfg.output_dir = v;
        } else if (arg == "--db-dir") {
            const char* v = next_val(argv[i]);
            if (!v) return 1;
            cfg.state_dir = v;
        } else if (arg == "--top-k" || arg == "-k") {
            const char* v = next_val(argv[i]);
            if (!v) return 1;
            try {
                cfg.top_k = static_cast<std::size_t>(std::stoul(v));
            } catch (...) {
                std::cerr << "Error: Invalid --top-k value\n";
                return 1;
            }
        } else if (arg == "--workers" || arg == "-j") {
            const char* v = next_val(argv[i]);
            if (!v) return 1;
            try {
                cfg.workers = static_cast<std::size_t>(std::stoul(v));
            } catch (...) {
                std::cerr << "Error: Invalid --workers value\n";
                return 1;
            }
        } else if (arg == "--quiet") {
            cfg.show_progress = false;
        } else if (cfg.source_dir.empty() && !arg.empty() && arg.front() != '-') {
            cfg.source_dir = arg;
        } else {
            std::cerr << "Error: Unknown argument '" << arg << "'\n";
            return 1;
        }
    }

    if (cfg.source_dir.empty()) {
        std::cerr << "Error: --source <dir> is required for `cscrape batch`.\n";
        return 1;
    }

    const auto rep = run_batch_pipeline(cfg);
    std::cout << std::fixed << std::setprecision(1)
              << "Batch Complete: " << rep.succeeded << '/' << rep.total_files
              << " succeeded (" << rep.failed << " failed) in " << rep.total_elapsed_ms << " ms\n"
              << "  Excel:   " << rep.xlsx_path.string() << '\n'
              << "  JSONL:   " << rep.jsonl_path.string() << '\n'
              << "  Report:  " << rep.md_path.string() << '\n';
    if (rep.failed > 0) {
        std::cout << "  Errors:  " << rep.errors_path.string() << '\n';
    }
    return rep.failed > 0 ? 1 : 0;
}

} // namespace batch
