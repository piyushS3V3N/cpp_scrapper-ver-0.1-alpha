#include "section_prefilter.h"

#include "common/json_mini.h"
#include "common/ml_export.h"
#include "common/sqlite_raii.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <numeric>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace prefilter {
namespace {

std::string to_lower_ascii(std::string_view sv) {
    std::string out(sv.size(), '\0');
    std::transform(sv.begin(), sv.end(), out.begin(), [](char c) {
        return static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    });
    return out;
}

std::string_view trim_sv(std::string_view sv) noexcept {
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.front()))) sv.remove_prefix(1);
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.back()))) sv.remove_suffix(1);
    return sv;
}

bool starts_with_ci(std::string_view hay, std::string_view pfx) noexcept {
    if (hay.size() < pfx.size()) return false;
    return std::equal(pfx.begin(), pfx.end(), hay.begin(), [](char a, char b) {
        return std::tolower(static_cast<unsigned char>(a)) ==
               std::tolower(static_cast<unsigned char>(b));
    });
}

std::vector<std::string> tokenize_terms(std::string_view text) {
    std::vector<std::string> tokens;
    std::string cur;
    for (char ch : text) {
        const auto uc = static_cast<unsigned char>(ch);
        if (std::isalnum(uc)) {
            cur.push_back(static_cast<char>(std::tolower(uc)));
        } else if (!cur.empty()) {
            if (cur.size() >= 2) tokens.push_back(std::move(cur));
            cur.clear();
        }
    }
    if (!cur.empty() && cur.size() >= 2) {
        tokens.push_back(std::move(cur));
    }
    return tokens;
}

// Fast deterministic parser matching Indian regulatory & standard headings without regex backtracking:
// e.g. "1.1 ...", "3.2(b) ...", "3.2(b)(i) ...", "Annexure A", "Part II", "Chapter IV", "Section 5", "# Title"
bool parse_section_heading_line(
    std::string_view line,
    std::string& out_id,
    std::string& out_heading) {
    const std::string_view t = trim_sv(line);
    if (t.empty() || t.size() > 180) return false;

    if (t.front() == '#') {
        std::size_t hashes = 0;
        while (hashes < t.size() && t[hashes] == '#') ++hashes;
        const std::string_view rest = trim_sv(t.substr(hashes));
        if (!rest.empty()) {
            out_id = std::string(rest.substr(0, std::min<std::size_t>(24, rest.size())));
            out_heading = std::string(rest);
            return true;
        }
    }

    static constexpr const char* kKeywordHeads[] = {
        "annexure ", "annexure-", "appendix ", "appendix-",
        "part ", "chapter ", "section ", "schedule ", "regulation ", "clause ", "para "
    };
    for (const char* kw : kKeywordHeads) {
        if (starts_with_ci(t, kw)) {
            std::size_t id_end = std::strlen(kw);
            while (id_end < t.size() && !std::isspace(static_cast<unsigned char>(t[id_end])) &&
                   t[id_end] != ':' && t[id_end] != '-') {
                ++id_end;
            }
            if (id_end <= t.size()) {
                out_id = std::string(trim_sv(t.substr(0, id_end)));
                if (!out_id.empty() && (out_id.back() == ':' || out_id.back() == '-')) {
                    out_id.pop_back();
                }
                out_heading = std::string(t);
                return true;
            }
        }
    }

    // Numeric clause patterns: N.N, N.N.N, N(a), N.N(b), N.N(b)(i)
    if (std::isdigit(static_cast<unsigned char>(t.front()))) {
        std::size_t i = 0;
        while (i < t.size() && std::isdigit(static_cast<unsigned char>(t[i]))) ++i;
        bool has_hierarchy = false;
        while (i < t.size()) {
            if (t[i] == '.' && i + 1 < t.size() && std::isdigit(static_cast<unsigned char>(t[i + 1]))) {
                has_hierarchy = true;
                ++i;
                while (i < t.size() && std::isdigit(static_cast<unsigned char>(t[i]))) ++i;
            } else if (t[i] == '(' && i + 2 < t.size()) {
                const std::size_t close = t.find(')', i + 1);
                if (close != std::string_view::npos && close - i <= 5) {
                    has_hierarchy = true;
                    i = close + 1;
                } else {
                    break;
                }
            } else {
                break;
            }
        }
        // Reject percentages/years like "12.5%" or "2026-01-01" or currency
        if (has_hierarchy && i < t.size() &&
            (std::isspace(static_cast<unsigned char>(t[i])) || t[i] == '.' || t[i] == ':' || t[i] == ')')) {
            std::string_view id_sv = t.substr(0, i);
            while (!id_sv.empty() && (id_sv.back() == '.' || id_sv.back() == ':')) {
                id_sv.remove_suffix(1);
            }
            const std::string_view after = trim_sv(t.substr(i));
            // Must have meaningful title/clause text following the section number
            if (after.size() >= 3 && !id_sv.empty() && id_sv.size() <= 24) {
                out_id = std::string(id_sv);
                out_heading = std::string(t.substr(0, std::min<std::size_t>(t.size(), 96)));
                return true;
            }
        }
    }

    return false;
}

std::vector<std::string> sector_default_keywords(std::string_view sector_raw) {
    const std::string s = to_lower_ascii(trim_sv(sector_raw));
    if (s == "nbfc" || s == "nbfcs") {
        return {
            "nbfc", "non-banking", "net owned fund", "nof", "crar", "capital adequacy",
            "tier 1", "tier 2", "provisioning", "npa", "scale based", "rbi",
            "leverage ratio", "liquidity coverage", "lcr", "digital lending", "fair practices"
        };
    }
    if (s == "payments" || s == "payment" || s == "fintech") {
        return {
            "payment", "payments", "upi", "npci", "ppi", "prepaid", "settlement",
            "escrow", "kyc", "two-factor", "tokenisation", "payment aggregator",
            "pa", "pg", "interchange", "rbi", "within", "days"
        };
    }
    if (s == "banking" || s == "bank") {
        return {
            "bank", "banking", "basel", "crr", "slr", "capital", "solvency",
            "lcr", "nsfr", "rbi", "deposit", "exposure limit", "priority sector"
        };
    }
    if (s == "insurance" || s == "actuarial") {
        return {
            "insurance", "irdai", "eiopa", "naic", "solvency", "mortality", "morbidity",
            "reserve", "policy", "annuity", "lapse", "underwriting", "catastrophe"
        };
    }
    if (s == "sebi" || s == "capital markets" || s == "markets") {
        return {
            "sebi", "lodr", "disclosure", "mutual fund", "aif", "insider", "promoter",
            "listing", "margin", "clearing", "settlement", "ifsca"
        };
    }
    if (!s.empty()) {
        return {s};
    }
    return {};
}

std::vector<std::string> extract_numeric_signals(std::string_view text) {
    std::vector<std::string> out;
    std::unordered_set<std::string> seen;

    auto push_sig = [&](std::string sig) {
        if (seen.insert(sig).second && out.size() < 8) {
            out.push_back(std::move(sig));
        }
    };

    const std::string lower = to_lower_ascii(text);
    for (std::size_t i = 0; i < text.size(); ++i) {
        if (!std::isdigit(static_cast<unsigned char>(text[i]))) continue;
        const std::size_t num_start = i;
        while (i < text.size() &&
               (std::isdigit(static_cast<unsigned char>(text[i])) || text[i] == '.' || text[i] == ',')) {
            ++i;
        }
        std::string_view rest_l = trim_sv(std::string_view(lower).substr(i));
        std::size_t take_end = i;
        if (!rest_l.empty() && text[i] == '%') {
            take_end = i + 1;
        } else if (starts_with_ci(rest_l, "percent") || starts_with_ci(rest_l, "bps") ||
                   starts_with_ci(rest_l, "basis points") || starts_with_ci(rest_l, "crore") ||
                   starts_with_ci(rest_l, "lakh") || starts_with_ci(rest_l, "days") ||
                   starts_with_ci(rest_l, "months") || starts_with_ci(rest_l, "years") ||
                   starts_with_ci(rest_l, "million") || starts_with_ci(rest_l, "billion")) {
            const std::size_t gap = static_cast<std::size_t>(rest_l.data() - lower.data()) - i;
            const std::size_t sp = rest_l.find_first_of(" \t\r\n.,;:)");
            const std::size_t unit_len = (sp == std::string_view::npos) ? rest_l.size() : sp;
            take_end = i + gap + unit_len;
        }
        if (take_end > i) {
            push_sig(std::string(text.substr(num_start, take_end - num_start)));
        }
    }
    return out;
}

std::size_t infer_page_for_offset(
    std::size_t offset,
    const std::vector<std::pair<std::size_t, std::size_t>>& page_ranges) noexcept {
    const auto it = std::find_if(page_ranges.begin(), page_ranges.end(), [offset](const auto& r) {
        return offset >= r.first && offset < r.second;
    });
    if (it != page_ranges.end()) {
        return static_cast<std::size_t>(std::distance(page_ranges.begin(), it)) + 1u;
    }
    if (!page_ranges.empty()) {
        return page_ranges.size();
    }
    return (offset / 2800u) + 1u;
}

std::vector<std::string> split_comma_list(std::string_view sv) {
    std::vector<std::string> out;
    std::size_t pos = 0;
    while (pos < sv.size()) {
        std::size_t comma = sv.find(',', pos);
        if (comma == std::string_view::npos) comma = sv.size();
        const std::string_view item = trim_sv(sv.substr(pos, comma - pos));
        if (!item.empty()) out.emplace_back(item);
        pos = comma + 1;
    }
    return out;
}

} // namespace

bool load_sector_profile_json(
    const std::filesystem::path& path,
    const std::vector<std::string>& sectors,
    SectorProfile& out_profile) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) return false;
    std::ostringstream oss;
    oss << ifs.rdbuf();
    const auto parsed = json_mini::parse(oss.str());
    if (!parsed.has_value()) return false;

    auto append_str_arr = [](const json_mini::JsonValue* arr_val, std::vector<std::string>& dest) {
        if (!arr_val) return;
        if (const auto* arr = arr_val->as_array()) {
            for (const auto& elem : *arr) {
                if (const auto* s = elem.as_string(); s && !s->empty()) {
                    dest.push_back(*s);
                }
            }
        }
    };

    append_str_arr(parsed->get("keywords"), out_profile.keywords);
    append_str_arr(parsed->get("triggers"), out_profile.boost_phrases);
    append_str_arr(parsed->get("boost_phrases"), out_profile.boost_phrases);

    if (const auto* sec_map = parsed->get("sectors")) {
        if (const auto* obj = sec_map->as_object()) {
            for (const auto& [k, v] : *obj) {
                const bool selected = sectors.empty() || std::any_of(
                    sectors.begin(), sectors.end(), [&](const std::string& req) {
                        return to_lower_ascii(req) == to_lower_ascii(k);
                    });
                if (selected) {
                    append_str_arr(&v, out_profile.keywords);
                }
            }
        } else {
            append_str_arr(sec_map, out_profile.sectors);
        }
    }

    for (const auto& s : sectors) {
        out_profile.sectors.push_back(s);
    }
    return true;
}

SectorProfile build_sector_profile(
    const std::vector<std::string>& sectors,
    const SectorProfile* custom) {
    SectorProfile profile;
    if (custom) {
        profile = *custom;
    }
    for (const auto& s : sectors) {
        if (std::find(profile.sectors.begin(), profile.sectors.end(), s) == profile.sectors.end()) {
            profile.sectors.push_back(s);
        }
    }
    std::unordered_set<std::string> seen;
    auto add_kw = [&](const std::string& kw) {
        const std::string lower = to_lower_ascii(trim_sv(kw));
        if (!lower.empty() && seen.insert(lower).second) {
            profile.keywords.push_back(lower);
        }
    };
    std::transform(profile.keywords.begin(), profile.keywords.end(),
                   std::inserter(seen, seen.end()), to_lower_ascii);
    for (const auto& sec : profile.sectors) {
        for (const auto& def_kw : sector_default_keywords(sec)) {
            add_kw(def_kw);
        }
    }
    if (profile.keywords.empty()) {
        for (const auto& kw : std::vector<std::string>{
                 "circular", "shall", "minimum", "threshold", "days", "percent", "compliance"}) {
            add_kw(kw);
        }
    }
    return profile;
}

std::vector<DocumentSection> split_regulatory_sections(
    std::string_view full_text,
    const std::vector<std::string>& page_texts) {
    std::vector<DocumentSection> sections;
    if (trim_sv(full_text).empty()) return sections;

    // Build approximate cumulative byte ranges matching extracted page_texts
    std::vector<std::pair<std::size_t, std::size_t>> page_ranges;
    if (!page_texts.empty()) {
        std::size_t cursor = 0;
        for (const auto& pt : page_texts) {
            const std::size_t len = pt.size();
            page_ranges.emplace_back(cursor, cursor + len + 1u);
            cursor += len + 1u;
        }
    }

    DocumentSection current;
    current.index = 1;
    current.section_id = "Intro";
    current.heading = "Document Overview";
    current.page = 1;
    current.char_start = 0;

    std::ostringstream cur_buf;
    std::size_t pos = 0;
    std::size_t next_idx = 1;

    while (pos < full_text.size()) {
        std::size_t nl = full_text.find('\n', pos);
        if (nl == std::string_view::npos) nl = full_text.size();
        const std::string_view raw_line = full_text.substr(pos, nl - pos);
        const std::string_view line = trim_sv(raw_line);

        std::string new_id;
        std::string new_head;
        if (parse_section_heading_line(line, new_id, new_head)) {
            const std::string prev_text = std::string(trim_sv(cur_buf.str()));
            if (prev_text.size() >= 40) {
                current.text = prev_text;
                current.char_end = pos;
                sections.push_back(std::move(current));
                ++next_idx;
            }
            current = DocumentSection{};
            current.index = next_idx;
            current.section_id = std::move(new_id);
            current.heading = std::move(new_head);
            current.char_start = pos;
            current.page = infer_page_for_offset(pos, page_ranges);
            cur_buf.str("");
            cur_buf.clear();
            cur_buf << line << '\n';
        } else if (!line.empty()) {
            if (cur_buf.tellp() == 0) {
                current.char_start = pos;
                current.page = infer_page_for_offset(pos, page_ranges);
            }
            cur_buf << line << '\n';
        }

        pos = nl + 1;
    }

    const std::string tail = std::string(trim_sv(cur_buf.str()));
    if (!tail.empty()) {
        current.text = tail;
        current.char_end = full_text.size();
        sections.push_back(std::move(current));
    }

    // Fallback chunking if the document used a single giant block without newlines/headings
    if (sections.size() == 1 && sections[0].text.size() > 2600) {
        const std::string big = std::move(sections[0].text);
        sections.clear();
        std::size_t off = 0;
        std::size_t idx = 1;
        while (off < big.size()) {
            std::size_t end = std::min<std::size_t>(big.size(), off + 1800u);
            if (end < big.size()) {
                const std::size_t dot = big.rfind(". ", end);
                if (dot != std::string::npos && dot > off + 600u) end = dot + 1u;
            }
            DocumentSection ds;
            ds.index = idx++;
            ds.section_id = "Para " + std::to_string(ds.index);
            ds.heading = ds.section_id;
            ds.page = infer_page_for_offset(off, page_ranges);
            ds.char_start = off;
            ds.char_end = end;
            ds.text = std::string(trim_sv(std::string_view(big).substr(off, end - off)));
            if (!ds.text.empty()) sections.push_back(std::move(ds));
            off = end;
            while (off < big.size() && std::isspace(static_cast<unsigned char>(big[off]))) ++off;
        }
    }

    return sections;
}

PrefilterResult score_and_filter_sections(
    std::string_view source_name,
    std::string_view version_hash,
    std::string_view full_text,
    const std::vector<std::string>& page_texts,
    const SectorProfile& profile,
    std::size_t top_k) {
    const auto t0 = std::chrono::steady_clock::now();

    PrefilterResult res;
    res.source_doc = std::string(source_name);
    res.version_hash = std::string(version_hash);

    auto sections = split_regulatory_sections(full_text, page_texts);
    res.total_sections = sections.size();
    if (sections.empty()) {
        res.ok = true;
        return res;
    }

    // Build profile query terms & SQLite FTS5 verification index in-memory
    std::vector<std::string> query_terms;
    for (const auto& kw : profile.keywords) {
        auto toks = tokenize_terms(kw);
        std::move(toks.begin(), toks.end(), std::back_inserter(query_terms));
    }
    for (const auto& bp : profile.boost_phrases) {
        auto toks = tokenize_terms(bp);
        std::move(toks.begin(), toks.end(), std::back_inserter(query_terms));
    }

    common::SqliteDb fts_db;
    const bool has_fts = fts_db.open(":memory:") &&
                         fts_db.exec("CREATE VIRTUAL TABLE sec_fts USING fts5(idx UNINDEXED, body);");
    if (has_fts) {
        common::SqliteStmt ins(fts_db.get(), "INSERT INTO sec_fts(idx, body) VALUES(?1, ?2);");
        for (std::size_t i = 0; i < sections.size(); ++i) {
            ins.reset();
            ins.bind_int64(1, static_cast<std::int64_t>(i));
            ins.bind_text(2, sections[i].text);
            ins.step();
        }
    }

    // Compute per-section TF and corpus DF for pure C++ TF-IDF cosine similarity
    const std::size_t n_docs = sections.size();
    std::vector<std::unordered_map<std::string, double>> tf_maps(n_docs);
    std::unordered_map<std::string, std::size_t> df_map;

    for (std::size_t i = 0; i < n_docs; ++i) {
        const auto toks = tokenize_terms(sections[i].text);
        std::unordered_set<std::string> doc_seen;
        for (const auto& tok : toks) {
            tf_maps[i][tok] += 1.0;
            if (doc_seen.insert(tok).second) {
                ++df_map[tok];
            }
        }
    }

    auto idf_of = [&](const std::string& term) -> double {
        const auto it = df_map.find(term);
        const std::size_t df = (it == df_map.end()) ? 0u : it->second;
        return std::log(static_cast<double>(n_docs + 1u) / static_cast<double>(df + 1u)) + 1.0;
    };

    std::unordered_map<std::string, double> q_vec;
    for (const auto& qt : query_terms) {
        q_vec[qt] += 1.0;
    }
    double q_norm_sq = 0.0;
    for (auto& [term, w] : q_vec) {
        w *= idf_of(term);
        q_norm_sq += w * w;
    }
    const double q_norm = std::sqrt(q_norm_sq);

    std::unordered_set<std::size_t> fts_matched_indices;
    if (has_fts && !query_terms.empty()) {
        std::ostringstream fts_q;
        std::unordered_set<std::string> uniq_q;
        for (const auto& qt : query_terms) {
            if (uniq_q.insert(qt).second && uniq_q.size() <= 16) {
                if (uniq_q.size() > 1) fts_q << " OR ";
                fts_q << qt;
            }
        }
        common::SqliteStmt q_stmt(
            fts_db.get(), "SELECT idx FROM sec_fts WHERE sec_fts MATCH ?1;");
        q_stmt.bind_text(1, fts_q.str());
        while (q_stmt.step() == SQLITE_ROW) {
            const auto idx = static_cast<std::size_t>(q_stmt.col_int64(0));
            fts_matched_indices.insert(idx);
        }
    }

    std::vector<ScoredSection> scored;
    scored.reserve(n_docs);

    for (std::size_t i = 0; i < n_docs; ++i) {
        double dot = 0.0;
        double d_norm_sq = 0.0;
        for (const auto& [term, cnt] : tf_maps[i]) {
            const double w = cnt * idf_of(term);
            d_norm_sq += w * w;
            if (const auto qit = q_vec.find(term); qit != q_vec.end()) {
                dot += w * qit->second;
            }
        }
        const double d_norm = std::sqrt(d_norm_sq);
        const double cosine = (q_norm > 0.0 && d_norm > 0.0) ? (dot / (q_norm * d_norm)) : 0.0;

        const std::string lower = to_lower_ascii(sections[i].text);
        std::vector<std::string> matched;
        for (const auto& kw : profile.keywords) {
            const std::string kw_l = to_lower_ascii(kw);
            if (!kw_l.empty() && lower.find(kw_l) != std::string::npos) {
                matched.push_back(kw);
            }
        }
        for (const auto& bp : profile.boost_phrases) {
            const std::string bp_l = to_lower_ascii(bp);
            if (!bp_l.empty() && lower.find(bp_l) != std::string::npos) {
                matched.push_back(bp);
            }
        }
        const std::size_t denom = std::max<std::size_t>(1u, std::min<std::size_t>(6u, profile.keywords.size()));
        const double trig_sc = std::min(1.0, static_cast<double>(matched.size()) / static_cast<double>(denom));

        auto nums = extract_numeric_signals(sections[i].text);
        const double num_sc = std::min(1.0, static_cast<double>(nums.size()) / 4.0);
        const double fts_bonus = (fts_matched_indices.count(i) > 0u) ? 0.08 : 0.0;

        ScoredSection ss;
        ss.section = std::move(sections[i]);
        ss.tfidf_cosine = cosine;
        ss.trigger_score = trig_sc;
        ss.numeric_score = num_sc;
        ss.score = std::min(1.0, 0.45 * cosine + 0.35 * trig_sc + 0.20 * num_sc + fts_bonus);
        ss.matched_triggers = std::move(matched);
        ss.numeric_signals = std::move(nums);
        scored.push_back(std::move(ss));
    }

    std::stable_sort(scored.begin(), scored.end(), [](const ScoredSection& a, const ScoredSection& b) {
        if (std::abs(a.score - b.score) > 1e-9) return a.score > b.score;
        return a.section.index < b.section.index;
    });

    if (top_k > 0 && scored.size() > top_k) {
        scored.resize(top_k);
    }

    const auto t1 = std::chrono::steady_clock::now();
    res.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    res.top_sections = std::move(scored);
    res.ok = true;
    return res;
}

PrefilterResult prefilter_document_file(
    const std::filesystem::path& doc_path,
    const std::vector<std::string>& sectors,
    const std::filesystem::path& profile_path,
    std::size_t top_k) {
    PrefilterResult out;
    const auto loaded = common::load_local_document(doc_path);
    if (!loaded.ok) {
        out.error = loaded.error;
        return out;
    }

    SectorProfile custom;
    if (!profile_path.empty()) {
        if (!load_sector_profile_json(profile_path, sectors, custom)) {
            out.error = "Unable to load profile JSON: " + profile_path.string();
            return out;
        }
    }
    const SectorProfile profile = build_sector_profile(sectors, profile_path.empty() ? nullptr : &custom);
    return score_and_filter_sections(
        doc_path.filename().string(),
        "sha256:" + loaded.sha256,
        loaded.doc.text,
        loaded.page_texts,
        profile,
        top_k);
}

std::string serialize_prefilter_jsonl(const PrefilterResult& result) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(4);
    for (const auto& s : result.top_sections) {
        oss << '{'
            << "\"source_doc\":\"" << json_escape(result.source_doc) << "\","
            << "\"version_hash\":\"" << json_escape(result.version_hash) << "\","
            << "\"section_id\":\"" << json_escape(s.section.section_id) << "\","
            << "\"heading\":\"" << json_escape(s.section.heading) << "\","
            << "\"page\":" << s.section.page << ','
            << "\"char_offset\":[" << s.section.char_start << ',' << s.section.char_end << "],"
            << "\"score\":" << s.score << ','
            << "\"tfidf_cosine\":" << s.tfidf_cosine << ','
            << "\"trigger_score\":" << s.trigger_score << ','
            << "\"numeric_score\":" << s.numeric_score << ','
            << "\"matched_triggers\":[";
        for (std::size_t i = 0; i < s.matched_triggers.size(); ++i) {
            if (i > 0) oss << ',';
            oss << '"' << json_escape(s.matched_triggers[i]) << '"';
        }
        oss << "],\"numeric_signals\":[";
        for (std::size_t i = 0; i < s.numeric_signals.size(); ++i) {
            if (i > 0) oss << ',';
            oss << '"' << json_escape(s.numeric_signals[i]) << '"';
        }
        oss << "],\"text\":\"" << json_escape(s.section.text) << "\"}\n";
    }
    return oss.str();
}

int run_prefilter_cli(int argc, char* argv[]) {
    std::filesystem::path doc_path;
    std::filesystem::path profile_path;
    std::filesystem::path output_path;
    std::vector<std::string> sectors;
    std::size_t top_k = 5;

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
            std::cerr << "Usage: cscrape prefilter <doc.pdf> [--sectors \"NBFC,Payments\"] "
                      << "[--profile ./profile.json] [--top-k 5] [--output filtered.jsonl]\n";
            return 0;
        } else if (arg == "--sectors") {
            const char* v = next_val(argv[i]);
            if (!v) return 1;
            auto parsed_secs = split_comma_list(v);
            std::move(parsed_secs.begin(), parsed_secs.end(), std::back_inserter(sectors));
        } else if (arg == "--profile") {
            const char* v = next_val(argv[i]);
            if (!v) return 1;
            profile_path = v;
        } else if (arg == "--top-k" || arg == "-k") {
            const char* v = next_val(argv[i]);
            if (!v) return 1;
            try {
                top_k = static_cast<std::size_t>(std::stoul(v));
            } catch (...) {
                std::cerr << "Error: Invalid --top-k value\n";
                return 1;
            }
        } else if (arg == "--output" || arg == "-o") {
            const char* v = next_val(argv[i]);
            if (!v) return 1;
            output_path = v;
        } else if (doc_path.empty() && !arg.empty() && arg.front() != '-') {
            doc_path = arg;
        } else {
            std::cerr << "Error: Unknown or unexpected argument '" << arg << "'\n";
            return 1;
        }
    }

    if (doc_path.empty()) {
        std::cerr << "Error: Document path is required for `cscrape prefilter`.\n";
        return 1;
    }

    const auto res = prefilter_document_file(doc_path, sectors, profile_path, top_k);
    if (!res.ok) {
        std::cerr << "Error: " << res.error << '\n';
        return 1;
    }

    const std::string jsonl = serialize_prefilter_jsonl(res);
    if (!output_path.empty()) {
        if (output_path.has_parent_path()) {
            std::error_code ec;
            std::filesystem::create_directories(output_path.parent_path(), ec);
        }
        std::ofstream ofs(output_path, std::ios::trunc);
        if (!ofs.is_open()) {
            std::cerr << "Error: Unable to write " << output_path.string() << '\n';
            return 1;
        }
        ofs << jsonl;
        std::cerr << "Prefiltered " << res.top_sections.size() << "/" << res.total_sections
                  << " sections in " << std::fixed << std::setprecision(1) << res.elapsed_ms
                  << " ms -> " << output_path.string() << '\n';
    } else {
        std::cout << jsonl;
    }
    return 0;
}

} // namespace prefilter
