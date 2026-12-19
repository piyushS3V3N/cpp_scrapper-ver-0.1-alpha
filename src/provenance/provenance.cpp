#include "provenance.h"

#include "common/json_mini.h"
#include "common/ml_export.h"
#include "prefilter/section_prefilter.h"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <unordered_map>

namespace provenance {
namespace {

std::string to_lower_ascii(std::string_view sv) {
    std::string out(sv.size(), '\0');
    std::transform(sv.begin(), sv.end(), out.begin(), [](char c) {
        return static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    });
    return out;
}

std::string collapse_ws(std::string_view sv, std::vector<std::size_t>* map_to_orig = nullptr) {
    std::string out;
    out.reserve(sv.size());
    bool in_ws = true;
    for (std::size_t i = 0; i < sv.size(); ++i) {
        const char ch = sv[i];
        if (std::isspace(static_cast<unsigned char>(ch))) {
            if (!in_ws) {
                out.push_back(' ');
                if (map_to_orig) map_to_orig->push_back(i);
                in_ws = true;
            }
        } else {
            out.push_back(ch);
            if (map_to_orig) map_to_orig->push_back(i);
            in_ws = false;
        }
    }
    if (!out.empty() && out.back() == ' ') {
        out.pop_back();
        if (map_to_orig && !map_to_orig->empty()) map_to_orig->pop_back();
    }
    return out;
}

std::size_t find_page_for_quote(
    std::string_view quote_needle,
    std::size_t char_start,
    const common::LoadedDocument& doc) {
    const std::string low_q = to_lower_ascii(collapse_ws(quote_needle));
    if (!doc.page_texts.empty() && !low_q.empty()) {
        for (std::size_t p = 0; p < doc.page_texts.size(); ++p) {
            const std::string low_p = to_lower_ascii(collapse_ws(doc.page_texts[p]));
            if (low_p.find(low_q) != std::string::npos) {
                return p + 1u;
            }
        }
        std::size_t cum = 0;
        for (std::size_t p = 0; p < doc.page_texts.size(); ++p) {
            cum += doc.page_texts[p].size() + 1u;
            if (char_start < cum) return p + 1u;
        }
        return doc.page_texts.size();
    }
    return (char_start / 2800u) + 1u;
}

std::string find_paragraph_for_offset(
    std::size_t char_start,
    const std::vector<prefilter::DocumentSection>& sections) {
    const auto it = std::find_if(sections.begin(), sections.end(), [char_start](const auto& s) {
        return char_start >= s.char_start && char_start <= s.char_end;
    });
    if (it != sections.end()) return it->section_id;
    return sections.empty() ? std::string("1") : sections.front().section_id;
}

std::string get_json_str(const json_mini::JsonValue& obj, const char* key, std::string_view def = {}) {
    if (const auto* v = obj.get(key)) {
        if (const auto* s = v->as_string()) return *s;
    }
    return std::string(def);
}

bool locate_doc_for_citation(
    std::string_view source_doc,
    const std::filesystem::path& report_dir,
    const std::filesystem::path& corpus_dir,
    std::filesystem::path& out_path) {
    std::error_code ec;
    const std::filesystem::path direct(source_doc);
    if (!source_doc.empty() && std::filesystem::is_regular_file(direct, ec)) {
        out_path = direct;
        return true;
    }
    const std::string fname = direct.filename().string();
    std::vector<std::filesystem::path> search_roots;
    if (!corpus_dir.empty()) search_roots.push_back(corpus_dir);
    if (!report_dir.empty()) search_roots.push_back(report_dir);
    search_roots.emplace_back(".");
    search_roots.emplace_back(".cscrape/corpus");

    for (const auto& root : search_roots) {
        if (!std::filesystem::exists(root, ec)) continue;
        if (std::filesystem::is_regular_file(root, ec) && root.filename().string() == fname) {
            out_path = root;
            return true;
        }
        if (std::filesystem::is_directory(root, ec)) {
            const std::filesystem::path direct_in_root = root / fname;
            if (std::filesystem::is_regular_file(direct_in_root, ec)) {
                out_path = direct_in_root;
                return true;
            }
            const std::filesystem::recursive_directory_iterator it_end;
            const auto found = std::find_if(
                std::filesystem::recursive_directory_iterator(root, ec), it_end,
                [&ec, &fname](const auto& entry) {
                    return entry.is_regular_file(ec) && entry.path().filename().string() == fname;
                });
            if (found != it_end) {
                out_path = found->path();
                return true;
            }
        }
    }
    return false;
}

} // namespace

ProvenanceRecord verify_claim_against_document(
    std::string_view claim,
    std::string_view quote,
    const common::LoadedDocument& doc,
    std::string_view model_name,
    std::string_view expected_hash,
    std::string_view verified_at) {
    ProvenanceRecord pr;
    pr.claim = std::string(claim);
    pr.quote = std::string(quote);
    pr.source_doc = doc.path.filename().string();
    pr.current_version_hash = "sha256:" + doc.sha256;
    pr.version_hash = expected_hash.empty() ? pr.current_version_hash : std::string(expected_hash);
    pr.verified_at = verified_at.empty() ? current_iso8601_utc() : std::string(verified_at);
    pr.model = model_name.empty() ? std::string("deterministic-cpp") : std::string(model_name);

    const std::string_view needle_sv = quote.empty() ? claim : quote;
    const std::string exact_hay = doc.doc.text;
    std::size_t pos = exact_hay.find(needle_sv);
    double conf = 0.0;

    if (pos != std::string::npos) {
        pr.char_start = pos;
        pr.char_end = pos + needle_sv.size();
        conf = 1.0;
    } else {
        std::vector<std::size_t> orig_map;
        const std::string norm_hay = to_lower_ascii(collapse_ws(exact_hay, &orig_map));
        const std::string norm_q = to_lower_ascii(collapse_ws(needle_sv));
        const std::size_t npos = norm_q.empty() ? std::string::npos : norm_hay.find(norm_q);
        if (npos != std::string::npos && npos < orig_map.size()) {
            const std::size_t end_norm_idx = std::min(orig_map.size() - 1u, npos + norm_q.size() - 1u);
            pr.char_start = orig_map[npos];
            pr.char_end = orig_map[end_norm_idx] + 1u;
            conf = 0.99;
        } else if (norm_q.size() >= 36) {
            const std::string_view prefix(norm_q.data(), 36);
            const std::size_t ppos = norm_hay.find(prefix);
            if (ppos != std::string::npos && ppos < orig_map.size()) {
                const std::size_t end_norm_idx = std::min(orig_map.size() - 1u, ppos + prefix.size() - 1u);
                pr.char_start = orig_map[ppos];
                pr.char_end = orig_map[end_norm_idx] + 1u;
                conf = 0.85;
            }
        }
    }

    const auto sections = prefilter::split_regulatory_sections(doc.doc.text, doc.page_texts);
    if (conf > 0.0) {
        pr.page = find_page_for_quote(needle_sv, pr.char_start, doc);
        pr.paragraph = find_paragraph_for_offset(pr.char_start, sections);
    } else {
        pr.page = 1;
        pr.paragraph = sections.empty() ? std::string("N/A") : sections.front().section_id;
    }

    pr.confidence = conf;
    const bool hash_changed = !expected_hash.empty() && expected_hash != pr.current_version_hash;
    if (hash_changed) {
        pr.status = "STALE";
        pr.confidence = std::min(pr.confidence, 0.50);
    } else if (conf > 0.0) {
        pr.status = "VERIFIED";
    } else {
        pr.status = "UNVERIFIED";
    }

    return pr;
}

std::vector<ProvenanceRecord> build_provenance_for_findings(
    const std::vector<intel::ExtractedFinding>& findings,
    const std::vector<common::LoadedDocument>& docs,
    std::string_view model_name) {
    std::vector<ProvenanceRecord> out;
    const std::string ts = current_iso8601_utc();

    for (const auto& f : findings) {
        const common::LoadedDocument* matched = nullptr;
        const std::string f_url = f.source_url;
        const std::string f_name = std::filesystem::path(f_url).filename().string();
        for (const auto& d : docs) {
            if (!d.ok) continue;
            if (d.path.string() == f_url || d.path.filename().string() == f_name ||
                (!f.source_title.empty() && d.doc.title == f.source_title)) {
                matched = &d;
                break;
            }
        }
        const std::string claim = f.topic +
            (f.quantitative_impact.empty() || f.quantitative_impact == "N/A"
                 ? "" : (" (" + f.quantitative_impact + ")"));
        if (matched != nullptr) {
            out.push_back(verify_claim_against_document(
                claim, f.verbatim_quote, *matched, model_name, {}, ts));
        } else {
            ProvenanceRecord missing;
            missing.claim = claim;
            missing.quote = f.verbatim_quote;
            missing.source_doc = f_name.empty() ? f.source_title : f_name;
            missing.verified_at = ts;
            missing.model = model_name.empty() ? "deterministic-cpp" : std::string(model_name);
            missing.status = "MISSING_SOURCE";
            out.push_back(std::move(missing));
        }
    }
    return out;
}

std::vector<ProvenanceRecord> reverify_report_provenance(
    const std::filesystem::path& report_jsonl,
    const std::filesystem::path& corpus_dir,
    std::string_view model_override) {
    std::vector<ProvenanceRecord> results;
    std::ifstream ifs(report_jsonl);
    if (!ifs.is_open()) return results;

    const std::filesystem::path report_dir = report_jsonl.parent_path();
    std::unordered_map<std::string, common::LoadedDocument> doc_cache;
    const std::string now_ts = current_iso8601_utc();

    auto verify_item = [&](std::string_view claim,
                           std::string_view quote,
                           std::string_view src_doc,
                           std::string_view exp_hash,
                           std::string_view item_model) {
        const std::string key(src_doc);
        auto cit = doc_cache.find(key);
        if (cit == doc_cache.end()) {
            std::filesystem::path resolved;
            if (locate_doc_for_citation(src_doc, report_dir, corpus_dir, resolved)) {
                cit = doc_cache.emplace(key, common::load_local_document(resolved)).first;
            }
        }
        const std::string model_to_use = !model_override.empty()
            ? std::string(model_override)
            : std::string(item_model.empty() ? std::string_view("deterministic-cpp") : item_model);

        if (cit != doc_cache.end() && cit->second.ok) {
            results.push_back(verify_claim_against_document(
                claim, quote, cit->second, model_to_use, exp_hash, now_ts));
        } else {
            ProvenanceRecord pr;
            pr.claim = std::string(claim);
            pr.quote = std::string(quote);
            pr.source_doc = std::filesystem::path(src_doc).filename().string();
            pr.version_hash = std::string(exp_hash);
            pr.verified_at = now_ts;
            pr.model = model_to_use;
            pr.status = "MISSING_SOURCE";
            results.push_back(std::move(pr));
        }
    };

    std::string line;
    while (std::getline(ifs, line)) {
        if (line.empty()) continue;
        const auto parsed = json_mini::parse(line);
        if (!parsed.has_value()) continue;

        if (const auto* f_val = parsed->get("findings")) {
            if (const auto* arr = f_val->as_array()) {
                const std::string rep_model = get_json_str(*parsed, "llm_model");
                for (const auto& f : *arr) {
                    const std::string topic = get_json_str(f, "topic", get_json_str(f, "claim"));
                    const std::string q = get_json_str(f, "verbatim_quote", get_json_str(f, "quote"));
                    std::string src = get_json_str(f, "source_doc");
                    if (src.empty()) src = get_json_str(f, "source_url");
                    if (src.empty()) src = get_json_str(f, "source_title");
                    const std::string exp_h = get_json_str(f, "version_hash");
                    verify_item(topic, q, src, exp_h, rep_model);
                }
                continue;
            }
        }

        const std::string claim = get_json_str(*parsed, "claim", get_json_str(*parsed, "topic"));
        const std::string quote = get_json_str(*parsed, "quote", get_json_str(*parsed, "verbatim_quote"));
        std::string src = get_json_str(*parsed, "source_doc");
        if (src.empty()) src = get_json_str(*parsed, "source_url");
        if (src.empty()) src = get_json_str(*parsed, "source");
        const std::string exp_h = get_json_str(*parsed, "version_hash");
        const std::string mdl = get_json_str(*parsed, "model");
        if (!claim.empty() || !quote.empty()) {
            verify_item(claim, quote, src, exp_h, mdl);
        }
    }

    return results;
}

std::string serialize_provenance_jsonl(const std::vector<ProvenanceRecord>& records) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2);
    for (const auto& r : records) {
        oss << '{'
            << "\"claim\":\"" << json_escape(r.claim) << "\","
            << "\"quote\":\"" << json_escape(r.quote) << "\","
            << "\"source_doc\":\"" << json_escape(r.source_doc) << "\","
            << "\"version_hash\":\"" << json_escape(r.version_hash) << "\","
            << "\"current_version_hash\":\"" << json_escape(r.current_version_hash) << "\","
            << "\"page\":" << r.page << ','
            << "\"paragraph\":\"" << json_escape(r.paragraph) << "\","
            << "\"char_offset\":[" << r.char_start << ',' << r.char_end << "],"
            << "\"verified_at\":\"" << json_escape(r.verified_at) << "\","
            << "\"model\":\"" << json_escape(r.model) << "\","
            << "\"confidence\":" << r.confidence << ','
            << "\"status\":\"" << json_escape(r.status) << "\"}\n";
    }
    return oss.str();
}

int run_verify_cli(int argc, char* argv[]) {
    bool provenance_mode = false;
    std::filesystem::path report_path;
    std::filesystem::path corpus_dir;
    std::filesystem::path output_path = "provenance_audit.jsonl";
    std::string model_override;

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
            std::cerr << "Usage: cscrape verify --provenance <report.jsonl> "
                      << "[--corpus ./circulars/] [--output provenance_audit.jsonl] [--model <name>]\n";
            return 0;
        } else if (arg == "--provenance") {
            provenance_mode = true;
        } else if (arg == "--corpus") {
            const char* v = next_val(argv[i]);
            if (!v) return 1;
            corpus_dir = v;
        } else if (arg == "--output" || arg == "-o") {
            const char* v = next_val(argv[i]);
            if (!v) return 1;
            output_path = v;
        } else if (arg == "--model" || arg == "--llm") {
            const char* v = next_val(argv[i]);
            if (!v) return 1;
            model_override = v;
        } else if (report_path.empty() && !arg.empty() && arg.front() != '-') {
            report_path = arg;
        } else {
            std::cerr << "Error: Unknown argument '" << arg << "'\n";
            return 1;
        }
    }

    (void)provenance_mode;
    if (report_path.empty()) {
        std::cerr << "Error: <report.jsonl> is required for `cscrape verify`.\n";
        return 1;
    }

    if (!std::filesystem::exists(report_path)) {
        std::cerr << "Error: Report file not found: " << report_path.string() << '\n';
        return 1;
    }

    const auto recs = reverify_report_provenance(report_path, corpus_dir, model_override);
    const std::string jsonl = serialize_provenance_jsonl(recs);

    if (output_path.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(output_path.parent_path(), ec);
    }
    std::ofstream ofs(output_path, std::ios::trunc);
    if (!ofs.is_open()) {
        std::cerr << "Error: Unable to open output file '" << output_path.string() << "'.\n";
        return 1;
    }
    ofs << jsonl;

    std::size_t verified = 0, stale = 0, missing = 0;
    for (const auto& r : recs) {
        if (r.status == "VERIFIED") ++verified;
        else if (r.status == "STALE") ++stale;
        else if (r.status == "MISSING_SOURCE") ++missing;
    }
    std::cout << jsonl;
    std::cerr << "Provenance audit complete (" << recs.size() << " citations: "
              << verified << " VERIFIED, " << stale << " STALE, "
              << missing << " MISSING) -> " << output_path.string() << '\n';
    return 0;
}

} // namespace provenance
