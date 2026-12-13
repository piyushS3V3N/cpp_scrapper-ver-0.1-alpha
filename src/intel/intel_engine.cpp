#include "intel_engine.h"
#include "common/json_mini.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <map>
#include <regex>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace intel {
namespace {

std::string to_lower_copy(std::string_view sv) {
    std::string out(sv.size(), '\0');
    std::transform(sv.begin(), sv.end(), out.begin(), [](const char ch) {
        return static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    });
    return out;
}

std::string normalize_ws_copy(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    bool in_ws = true;
    for (const char ch : sv) {
        if (std::isspace(static_cast<unsigned char>(ch))) {
            if (!in_ws) {
                out.push_back(' ');
                in_ws = true;
            }
        } else {
            out.push_back(ch);
            in_ws = false;
        }
    }
    if (!out.empty() && out.back() == ' ') out.pop_back();
    return out;
}

std::string json_escape_str(std::string_view input) {
    std::string out;
    out.reserve(input.size() + 8);
    for (const char raw_ch : input) {
        const auto ch = static_cast<unsigned char>(raw_ch);
        switch (ch) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (ch < 0x20u) {
                    char buf[7];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", ch);
                    out += buf;
                } else {
                    out.push_back(raw_ch);
                }
                break;
        }
    }
    return out;
}

std::uint64_t fnv1a_64(std::string_view sv) noexcept {
    std::uint64_t h = 14695981039346656037ULL;
    for (const char ch : sv) {
        h ^= static_cast<unsigned char>(ch);
        h *= 1099511628211ULL;
    }
    return h;
}

std::string format_hex_u64(std::uint64_t v) {
    std::ostringstream oss;
    oss << std::hex << std::setw(16) << std::setfill('0') << v;
    return oss.str();
}

std::uint64_t parse_hex_u64(std::string_view s) noexcept {
    try {
        return std::stoull(std::string(s), nullptr, 16);
    } catch (...) {
        return 0;
    }
}

struct CompiledFilter {
    std::string raw_lower;
    std::optional<std::regex> rx;
};

std::vector<CompiledFilter> compile_filters(const std::vector<std::string>& filters) {
    std::vector<CompiledFilter> out;
    out.reserve(filters.size());
    for (const auto& f : filters) {
        if (f.empty()) continue;
        CompiledFilter cf;
        cf.raw_lower = to_lower_copy(f);
        try {
            cf.rx.emplace(f, std::regex_constants::ECMAScript | std::regex_constants::icase);
        } catch (const std::regex_error&) {
            cf.rx.reset();
        }
        out.push_back(std::move(cf));
    }
    return out;
}

bool matches_filter(std::string_view text, const std::string& lower_text, const CompiledFilter& cf) {
    if (cf.rx.has_value()) {
        return std::regex_search(text.begin(), text.end(), *cf.rx);
    }
    return lower_text.find(cf.raw_lower) != std::string::npos;
}

bool is_non_substantive_sentence(std::string_view cand) {
    if (cand.size() < 24) return true;
    const std::string lower = to_lower_copy(cand);

    static constexpr const char* kNoiseSubstrs[] = {
        "for further information contact",
        "supplementary information:",
        "list of subjects",
        "table of contents",
        "authority: 12 u.s.c.",
        "authority: 49 u.s.c.",
        "* * * * *",
        "routine administrative",
        "copyright ©",
        "all rights reserved",
        "supra note",
        "journal of financial",
        "working paper",
        "document headings vary by document type",
        "https://www.",
        "http://www."
    };
    if (std::any_of(std::begin(kNoiseSubstrs), std::end(kNoiseSubstrs),
                    [&](const char* s) { return lower.find(s) != std::string::npos; })) {
        return true;
    }

    static constexpr const char* kNoisePrefixes[] = {
        "see ", "see, e.g.", "id. at", "ibid.", "addresses:", "dates:", "agency:",
        "action:", "12 cfr part", "49 cfr part", "44 cfr part", "appendix a ", "appendix b "
    };
    if (std::any_of(std::begin(kNoisePrefixes), std::end(kNoisePrefixes),
                    [&](const char* p) { return lower.rfind(p, 0) == 0; })) {
        return true;
    }

    // Reject pure CFR section headings or phone-number blocks
    if (lower.find("phone") != std::string::npos && lower.find("contact") != std::string::npos) {
        return true;
    }

    const bool is_table_row = cand.front() == '|' && cand.find('|', 1) != std::string_view::npos;
    if (!is_table_row) {
        std::size_t alpha_words = 0;
        bool in_w = false;
        bool has_alpha = false;
        for (const char ch : cand) {
            if (std::isspace(static_cast<unsigned char>(ch))) {
                if (in_w && has_alpha) ++alpha_words;
                in_w = false;
                has_alpha = false;
            } else {
                in_w = true;
                if (std::isalpha(static_cast<unsigned char>(ch))) has_alpha = true;
            }
        }
        if (in_w && has_alpha) ++alpha_words;
        if (alpha_words < 7) return true;
    }
    return false;
}

bool is_sentence_dot(std::string_view text, std::size_t start, std::size_t dot_pos) noexcept {
    const bool prev_digit = dot_pos > start && std::isdigit(static_cast<unsigned char>(text[dot_pos - 1]));
    const bool next_digit = dot_pos + 1 < text.size() && std::isdigit(static_cast<unsigned char>(text[dot_pos + 1]));
    if (prev_digit && next_digit) return false; // Decimal like 2.5 or 50.43

    // Do not split inside URLs or domains like https://www.soa.org
    if (dot_pos + 1 < text.size() && !std::isspace(static_cast<unsigned char>(text[dot_pos + 1]))) {
        return false;
    }

    std::size_t w_start = dot_pos;
    while (w_start > start && !std::isspace(static_cast<unsigned char>(text[w_start - 1]))) {
        --w_start;
    }
    const std::string_view word = text.substr(w_start, dot_pos - w_start);
    if (word.find("://") != std::string_view::npos || word.find("www.") != std::string_view::npos) {
        return false;
    }
    if (word.size() == 1 && std::isalpha(static_cast<unsigned char>(word[0]))) {
        return false;
    }
    const std::string lw = to_lower_copy(word);
    static constexpr const char* kAbbr[] = {
        "dr", "mr", "ms", "mrs", "prof", "no", "sec", "art", "fig", "vol", "pp", "p",
        "al", "e.g", "i.e", "u.s", "u.k", "inc", "corp", "co", "ltd", "et", "v", "cfr"
    };
    return std::none_of(std::begin(kAbbr), std::end(kAbbr), [&](const char* a) { return lw == a; });
}

std::vector<std::string> split_clean_sentences(std::string_view text) {
    std::vector<std::string> out;
    std::size_t start = 0;
    while (start < text.size()) {
        std::size_t end = start;
        while (end < text.size()) {
            const char ch = text[end];
            if (ch == '\n' || ch == '!' || ch == '?') {
                ++end;
                break;
            }
            if (ch == '.' && is_sentence_dot(text, start, end)) {
                ++end;
                break;
            }
            ++end;
        }
        std::string cand = normalize_ws_copy(text.substr(start, end - start));
        if (!cand.empty() && !is_non_substantive_sentence(cand)) {
            out.push_back(std::move(cand));
        }
        start = end;
    }
    return out;
}

double score_substantive_text(
    std::string_view text,
    bool is_table,
    const std::vector<CompiledFilter>& filters) {
    if (text.size() <= 320 && is_non_substantive_sentence(text)) {
        return -10.0;
    }

    const std::string lower = to_lower_copy(text);
    const std::size_t filter_hits = static_cast<std::size_t>(std::count_if(
        filters.begin(), filters.end(),
        [&](const CompiledFilter& f) { return matches_filter(text, lower, f); }));
    if (!filters.empty() && filter_hits == 0) {
        return -1.0;
    }

    double score = static_cast<double>(filter_hits) * 5.0;
    if (is_table) score += 2.0;

    static constexpr const char* kActionVerbs[] = {
        "require", "requires", "required", "propose", "proposes", "proposed",
        "adopt", "adopts", "adopted", "amend", "amends", "amended",
        "revise", "revises", "revised", "increase", "increases", "increased",
        "decrease", "decreases", "decreased", "cap", "caps", "capped",
        "limit", "limits", "maintain", "maintains", "maintained",
        "rescind", "establish", "calculate", "calculated", "adjust", "adjusted",
        "project", "projected", "effective", "must", "shall", "applicable"
    };
    std::size_t verb_hits = 0;
    for (const char* v : kActionVerbs) {
        if (lower.find(v) != std::string::npos) {
            ++verb_hits;
        }
    }
    score += std::min(4.5, static_cast<double>(verb_hits) * 1.1);

    static constexpr const char* kSignalTerms[] = {
        "mortality", "morbidity", "lapse", "longevity", "solvency", "reserve",
        "capital", "stress test", "rbc", "ifrs 17", "ldti", "vm20", "vm-20", "ag38",
        "discount rate", "pricing", "rate", "loss ratio", "tariff", "deductible",
        "sublimit", "endorsement", "policy wording", "basis points", "bps",
        "horizon", "scenario", "threshold", "minimum", "maximum", "flood", "broker",
        "billion", "million", "percent", "geometric average", "deterioration"
    };
    for (const char* kw : kSignalTerms) {
        if (lower.find(kw) != std::string::npos) {
            score += 1.2;
        }
    }

    // Real quantitative signals (%, $, bps, numeric metrics)
    std::size_t quant_markers = static_cast<std::size_t>(std::count_if(
        text.begin(), text.end(), [](char ch) { return ch == '%' || ch == '$'; }));
    if (lower.find("bps") != std::string::npos || lower.find("billion") != std::string::npos ||
        lower.find("million") != std::string::npos || lower.find("percent") != std::string::npos) {
        quant_markers += 2;
    }
    score += std::min(5.0, static_cast<double>(quant_markers) * 1.4);
    return score;
}

std::string infer_issuer(std::string_view text, std::string_view url) {
    const std::string lower = to_lower_copy(text);
    const std::string u_lower = to_lower_copy(url);
    struct IssuerEntry {
        const char* needle;
        const char* label;
    };
    static constexpr IssuerEntry kIssuers[] = {
        {"federal reserve", "Federal Reserve"},
        {"board of governors", "Federal Reserve"},
        {"fema", "FEMA / NFIP"},
        {"nfip", "FEMA / NFIP"},
        {"fmcsa", "DOT / FMCSA"},
        {"irdai", "IRDAI"},
        {"naic", "NAIC"},
        {"eiopa", "EIOPA"},
        {"osfi", "OSFI"},
        {"prudential regulation authority", "PRA"},
        {"bank of england", "PRA / BoE"},
        {"apra", "APRA"},
        {"sec.gov", "SEC"},
        {"fdic", "FDIC"},
        {"occ", "OCC"},
        {"society of actuaries", "SOA"},
        {"soa", "SOA"},
        {"casualty actuarial society", "CAS"},
        {"fasb", "FASB"},
        {"iasb", "IASB"}
    };
    if (const auto* it = std::find_if(std::begin(kIssuers), std::end(kIssuers), [&](const IssuerEntry& r) {
            return lower.find(r.needle) != std::string::npos ||
                   u_lower.find(r.needle) != std::string::npos;
        });
        it != std::end(kIssuers)) {
        return it->label;
    }
    if (u_lower.find("fr_") != std::string::npos || u_lower.find("federalregister") != std::string::npos) {
        return "Federal Register";
    }
    if (u_lower.find(".gov") != std::string::npos) {
        return "Government Agency";
    }
    return "N/A";
}

std::string infer_domain(std::string_view text, std::string_view title) {
    const std::string lower = to_lower_copy(text) + " " + to_lower_copy(title);
    if (lower.find("stress test") != std::string::npos || lower.find("capital buffer") != std::string::npos ||
        lower.find("bank holding") != std::string::npos || lower.find("12 cfr part 225") != std::string::npos) {
        return "Banking / Capital";
    }
    if (lower.find("mortality") != std::string::npos || lower.find("hmi") != std::string::npos ||
        lower.find("fmi") != std::string::npos || lower.find("vm20") != std::string::npos ||
        lower.find("vm-20") != std::string::npos || lower.find("ag38") != std::string::npos) {
        return "Life / Mortality";
    }
    if (lower.find("flood") != std::string::npos || lower.find("nfip") != std::string::npos ||
        lower.find("floodplain") != std::string::npos) {
        return "Flood / Catastrophe";
    }
    if (lower.find("broker") != std::string::npos || lower.find("motor carrier") != std::string::npos ||
        lower.find("freight") != std::string::npos) {
        return "Freight / Commercial";
    }
    if (lower.find("annuity") != std::string::npos || lower.find("longevity") != std::string::npos ||
        lower.find("pension") != std::string::npos) {
        return "Annuity / Pension";
    }
    if (lower.find("health") != std::string::npos || lower.find("morbidity") != std::string::npos ||
        lower.find("medicare") != std::string::npos) {
        return "Healthcare / Health";
    }
    if (lower.find("reinsurance") != std::string::npos || lower.find("treaty") != std::string::npos) {
        return "Reinsurance";
    }
    if (lower.find("property") != std::string::npos || lower.find("cyber") != std::string::npos ||
        lower.find("casualty") != std::string::npos) {
        return "P&C / Commercial";
    }
    return "Regulatory / Policy";
}

std::string infer_topic(std::string_view text) {
    const std::string lower = to_lower_copy(text);
    if (lower.find("mortality") != std::string::npos || lower.find("hmi") != std::string::npos ||
        lower.find("fmi") != std::string::npos) {
        return "Mortality Improvement";
    }
    if (lower.find("stress test") != std::string::npos || lower.find("capital buffer") != std::string::npos) {
        return "Stress Testing / Capital";
    }
    if (lower.find("solvency") != std::string::npos || lower.find("rbc") != std::string::npos ||
        lower.find("reserve") != std::string::npos) {
        return "Capital / Reserves";
    }
    if (lower.find("flood") != std::string::npos || lower.find("nfip") != std::string::npos) {
        return "Flood Hazard / NFIP";
    }
    if (lower.find("broker") != std::string::npos || lower.find("double brokering") != std::string::npos) {
        return "Broker Transparency";
    }
    if (lower.find("morbidity") != std::string::npos) {
        return "Morbidity";
    }
    if (lower.find("lapse") != std::string::npos || lower.find("surrender") != std::string::npos) {
        return "Lapse / Surrender";
    }
    if (lower.find("discount rate") != std::string::npos || lower.find("interest rate") != std::string::npos ||
        lower.find("ufr") != std::string::npos) {
        return "Interest / Discount Rate";
    }
    if (lower.find("rate") != std::string::npos || lower.find("wage") != std::string::npos ||
        lower.find("benefit") != std::string::npos || lower.find("cost") != std::string::npos ||
        lower.find("$") != std::string::npos) {
        return "Quantitative / Cost Impact";
    }
    return "Policy & Methodology";
}

std::string extract_key_date_hint(std::string_view text, std::string_view fallback_pub_date) {
    static const std::regex kExplicitCtxRx(
        R"(\b(?:effective|applicable|published|due|deadline|starting|from)\s+(?:on\s+|by\s+)?(20\d{2}-\d{2}-\d{2}|(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{1,2},?\s+20\d{2})\b)",
        std::regex_constants::icase);
    std::cmatch m;
    if (std::regex_search(text.data(), text.data() + text.size(), m, kExplicitCtxRx)) {
        return m[1].str();
    }
    static const std::regex kIsoRx(R"(\b(20\d{2}-\d{2}-\d{2})\b)");
    if (std::regex_search(text.data(), text.data() + text.size(), m, kIsoRx)) {
        return m[1].str();
    }
    static const std::regex kFullMonthDateRx(
        R"(\b((?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{1,2},?\s+20\d{2})\b)",
        std::regex_constants::icase);
    if (std::regex_search(text.data(), text.data() + text.size(), m, kFullMonthDateRx)) {
        return m[1].str();
    }
    return (!fallback_pub_date.empty() && fallback_pub_date != "N/A")
        ? std::string(fallback_pub_date)
        : "N/A";
}

std::string extract_quantitative_impact_hint(std::string_view text) {
    static const std::regex kQuantRx(
        R"(([$€£₹]\s*\d+(?:[.,]\d+)?(?:\s*(?:million|billion|trillion|crore|lakh))?|[+-]?\d+(?:\.\d+)?\s*(?:%|percent|bps|basis points|GW|MW)|(?:USD|INR|EUR|GBP)\s+\d+(?:[.,]\d+)?(?:\s*(?:million|billion|trillion|crore))?|\b\d+\s*(?:days|months|quarters?|years)\b|(?:nine|ten|three|six)-(?:quarter|year|month)))",
        std::regex_constants::icase);
    std::string combined;
    auto it = std::cregex_iterator(text.data(), text.data() + text.size(), kQuantRx);
    auto end = std::cregex_iterator();
    std::unordered_set<std::string> seen;
    for (; it != end && seen.size() < 4; ++it) {
        std::string hit = normalize_ws_copy((*it)[1].str());
        if (!hit.empty() && seen.insert(hit).second) {
            if (!combined.empty()) combined += "; ";
            combined += hit;
        }
    }
    return combined.empty() ? "Policy / Methodology Rule" : combined;
}

std::string strip_json_markdown_fences(std::string_view raw) {
    std::string_view sv = raw;
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.front()))) sv.remove_prefix(1);
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.back()))) sv.remove_suffix(1);

    if (sv.rfind("```", 0) == 0) {
        const std::size_t nl = sv.find('\n');
        if (nl != std::string_view::npos) {
            sv.remove_prefix(nl + 1);
        }
        if (const std::size_t close = sv.rfind("```"); close != std::string_view::npos) {
            sv = sv.substr(0, close);
        }
    }
    const std::size_t first_brace = sv.find('{');
    const std::size_t last_brace = sv.rfind('}');
    if (first_brace != std::string_view::npos && last_brace != std::string_view::npos &&
        last_brace > first_brace) {
        sv = sv.substr(first_brace, last_brace - first_brace + 1);
    }
    return std::string(sv);
}

std::string get_str_field(const json_mini::JsonValue& obj, std::string_view key, std::string_view def = "") {
    if (const auto* val = obj.get(key)) {
        if (const auto* s = val->as_string()) {
            return normalize_ws_copy(*s);
        }
    }
    return std::string(def);
}

bool verify_quote_against_corpus(
    std::string_view quote,
    const std::vector<CorpusDocumentInput>& docs,
    const std::vector<std::string>& normalized_doc_texts,
    std::string& io_title,
    std::string& io_pub_date,
    std::string& io_url) {
    const std::string norm_quote = normalize_ws_copy(quote);
    if (norm_quote.size() < 12) return false;

    auto matches_idx = [&](std::size_t idx) {
        return idx < normalized_doc_texts.size() &&
               normalized_doc_texts[idx].find(norm_quote) != std::string::npos;
    };

    for (std::size_t i = 0; i < docs.size(); ++i) {
        if ((!io_url.empty() && docs[i].url == io_url) ||
            (!io_title.empty() && docs[i].document.title == io_title)) {
            if (matches_idx(i)) {
                if (!docs[i].document.title.empty()) io_title = docs[i].document.title;
                if (!docs[i].document.published_at.empty()) io_pub_date = docs[i].document.published_at;
                io_url = docs[i].url;
                return true;
            }
        }
    }

    for (std::size_t i = 0; i < docs.size(); ++i) {
        if (matches_idx(i)) {
            if (!docs[i].document.title.empty()) io_title = docs[i].document.title;
            if (!docs[i].document.published_at.empty()) io_pub_date = docs[i].document.published_at;
            io_url = docs[i].url;
            return true;
        }
    }
    return false;
}

std::vector<std::string> build_normalized_doc_haystacks(const std::vector<CorpusDocumentInput>& docs) {
    std::vector<std::string> haystacks;
    haystacks.reserve(docs.size());
    for (const auto& d : docs) {
        std::string full = d.document.text;
        const std::string tables_txt = format_document_tables(d.document);
        if (!tables_txt.empty()) {
            if (!full.empty()) full.push_back(' ');
            full += tables_txt;
        }
        haystacks.push_back(normalize_ws_copy(full));
    }
    return haystacks;
}

std::string pick_best_sentence_for_quote(
    std::string_view text,
    const std::vector<CompiledFilter>& filters = {}) {
    const auto sentences = split_clean_sentences(text);
    std::string best;
    double best_score = -1e9;
    for (const auto& cand : sentences) {
        const double sc = score_substantive_text(cand, cand.front() == '|', filters);
        if (sc > best_score) {
            best_score = sc;
            best = cand;
        }
    }
    if (best.empty()) {
        best = normalize_ws_copy(text);
    }
    if (best.size() > 260) {
        const std::size_t cut = best.rfind(' ', 260);
        best.resize(cut != std::string::npos && cut > 80 ? cut : 260);
    }
    return best;
}

std::vector<std::string> collect_substantive_snapshot_sentences(
    const ExtractedDocument& doc,
    std::size_t max_count) {
    struct ScoredSent {
        double score = 0.0;
        std::string text;
    };
    std::vector<ScoredSent> scored;
    std::unordered_set<std::string> seen;

    auto add_from = [&](std::string_view src) {
        for (const auto& s : split_clean_sentences(src)) {
            if (s.size() < 30 || s.size() > 320 || !seen.insert(s).second) continue;
            const double sc = score_substantive_text(s, s.front() == '|', {});
            if (sc >= 1.5) {
                scored.push_back(ScoredSent{sc, s});
            }
        }
    };

    add_from(doc.text);
    add_from(format_document_tables(doc));

    std::sort(scored.begin(), scored.end(), [](const ScoredSent& a, const ScoredSent& b) {
        if (std::abs(a.score - b.score) > 1e-9) return a.score > b.score;
        return a.text.size() < b.text.size();
    });

    std::vector<std::string> out;
    for (std::size_t i = 0; i < scored.size() && i < max_count; ++i) {
        out.push_back(std::move(scored[i].text));
    }
    return out;
}

} // namespace

std::string format_document_tables(const ExtractedDocument& doc) {
    if (doc.tables.empty()) return {};
    std::ostringstream oss;
    for (std::size_t t = 0; t < doc.tables.size(); ++t) {
        const auto& tbl = doc.tables[t];
        if (tbl.rows.empty()) continue;
        if (t > 0) oss << '\n';
        if (!tbl.caption.empty()) {
            oss << "Table: " << tbl.caption << '\n';
        } else {
            oss << "Table #" << (t + 1) << '\n';
        }
        for (const auto& row : tbl.rows) {
            oss << "| ";
            for (std::size_t c = 0; c < row.size(); ++c) {
                if (c > 0) oss << " | ";
                oss << row[c];
            }
            oss << " |\n";
        }
    }
    return oss.str();
}

std::vector<IntelChunk> prefilter_intel_chunks(
    const std::vector<CorpusDocumentInput>& docs,
    const std::vector<std::string>& user_filters,
    std::size_t max_chunks,
    std::size_t chunk_chars,
    PrefilterStats* out_stats) {
    PrefilterStats stats;
    const auto compiled = compile_filters(user_filters);
    const std::size_t safe_chunk_chars = std::max<std::size_t>(chunk_chars, 300);

    std::vector<IntelChunk> candidates;
    std::unordered_set<std::uint64_t> seen_hashes;

    auto consider_chunk = [&](std::size_t src_idx,
                              const CorpusDocumentInput& doc,
                              std::string chunk_text,
                              bool is_table) {
        std::string norm = normalize_ws_copy(chunk_text);
        if (norm.size() < 25) return;
        ++stats.total_chunks;

        const std::uint64_t h = fnv1a_64(norm);
        if (!seen_hashes.insert(h).second) {
            ++stats.deduped_chunks;
            return;
        }

        const double sc = score_substantive_text(chunk_text, is_table, compiled);
        if (sc < 0.0) return;

        IntelChunk ch;
        ch.source_index = src_idx;
        ch.source_title = doc.document.title.empty() ? doc.url : doc.document.title;
        ch.publication_date = doc.document.published_at.empty() ? "N/A" : doc.document.published_at;
        ch.source_url = doc.url;
        ch.text = std::move(chunk_text);
        ch.is_table = is_table;
        ch.score = sc;
        candidates.push_back(std::move(ch));
    };

    for (std::size_t i = 0; i < docs.size(); ++i) {
        const auto& d = docs[i];
        if (!d.fetch_ok || d.document.text.empty()) continue;

        const std::string tables_str = format_document_tables(d.document);
        stats.total_input_bytes += d.document.text.size() + tables_str.size();

        for (const auto& tbl : d.document.tables) {
            if (tbl.rows.empty()) continue;
            std::ostringstream tbl_oss;
            if (!tbl.caption.empty()) tbl_oss << "Table: " << tbl.caption << '\n';
            for (const auto& row : tbl.rows) {
                tbl_oss << "| ";
                for (std::size_t c = 0; c < row.size(); ++c) {
                    if (c > 0) tbl_oss << " | ";
                    tbl_oss << row[c];
                }
                tbl_oss << " |\n";
                if (static_cast<std::size_t>(tbl_oss.tellp()) >= safe_chunk_chars) {
                    consider_chunk(i + 1, d, tbl_oss.str(), true);
                    tbl_oss.str("");
                    tbl_oss.clear();
                }
            }
            const std::string rem = tbl_oss.str();
            if (!rem.empty()) {
                consider_chunk(i + 1, d, rem, true);
            }
        }

        const std::string_view text = d.document.text;
        std::size_t pos = 0;
        while (pos < text.size()) {
            std::size_t end = std::min<std::size_t>(text.size(), pos + safe_chunk_chars);
            if (end < text.size()) {
                const std::size_t split_nl = text.rfind('\n', end);
                const std::size_t split_dot = text.rfind(". ", end);
                const std::size_t best_split = std::max(
                    (split_nl != std::string_view::npos && split_nl > pos + safe_chunk_chars / 2) ? split_nl + 1 : 0,
                    (split_dot != std::string_view::npos && split_dot > pos + safe_chunk_chars / 2) ? split_dot + 2 : 0);
                if (best_split > pos) {
                    end = best_split;
                } else {
                    const std::size_t ws = text.rfind(' ', end);
                    if (ws != std::string_view::npos && ws > pos + safe_chunk_chars / 2) {
                        end = ws + 1;
                    }
                }
            }
            consider_chunk(i + 1, d, std::string(text.substr(pos, end - pos)), false);
            if (end >= text.size()) break;
            const std::size_t overlap = std::min<std::size_t>(160, (end - pos) / 4);
            std::size_t next_pos = end - overlap;
            while (next_pos < end && !std::isspace(static_cast<unsigned char>(text[next_pos]))) {
                ++next_pos;
            }
            while (next_pos < end && std::isspace(static_cast<unsigned char>(text[next_pos]))) {
                ++next_pos;
            }
            pos = (next_pos > pos && next_pos < end) ? next_pos : end;
        }
    }

    // Balance across sources in round-robin rank order so one huge file doesn't crowd out smaller filings
    std::map<std::size_t, std::vector<IntelChunk>> by_source;
    for (auto& ch : candidates) {
        by_source[ch.source_index].push_back(std::move(ch));
    }
    for (auto& [src, vec] : by_source) {
        std::stable_sort(vec.begin(), vec.end(), [](const IntelChunk& a, const IntelChunk& b) {
            return a.score > b.score;
        });
    }

    std::vector<IntelChunk> selected;
    selected.reserve(std::min(max_chunks, candidates.size()));
    std::size_t tier = 0;
    while (selected.size() < max_chunks) {
        bool pushed_any = false;
        for (auto& [src, vec] : by_source) {
            if (tier < vec.size()) {
                selected.push_back(std::move(vec[tier]));
                pushed_any = true;
                if (selected.size() >= max_chunks) break;
            }
        }
        if (!pushed_any) break;
        ++tier;
    }

    std::stable_sort(selected.begin(), selected.end(), [](const IntelChunk& a, const IntelChunk& b) {
        if (std::abs(a.score - b.score) > 1e-9) return a.score > b.score;
        return a.source_index < b.source_index;
    });

    stats.selected_chunks = selected.size();
    for (const auto& c : selected) {
        stats.selected_bytes += c.text.size();
    }
    if (stats.total_input_bytes > 0) {
        const double kept = static_cast<double>(stats.selected_bytes) /
                            static_cast<double>(stats.total_input_bytes);
        stats.reduction_pct = std::max(0.0, (1.0 - kept) * 100.0);
    }

    if (out_stats) *out_stats = stats;
    return selected;
}

CorpusSnapshot build_corpus_snapshot(
    std::string_view query,
    std::string_view timestamp_iso8601,
    const std::vector<CorpusDocumentInput>& docs) {
    CorpusSnapshot snap;
    snap.query = std::string(query);
    snap.captured_at_iso8601 = std::string(timestamp_iso8601);

    for (const auto& d : docs) {
        if (!d.fetch_ok || d.document.text.empty()) continue;
        SnapshotEntry entry;
        entry.url = d.url;
        entry.title = d.document.title.empty() ? d.url : d.document.title;
        entry.published_at = d.document.published_at;
        std::string canonical = normalize_ws_copy(d.document.text);
        const std::string tables_str = format_document_tables(d.document);
        if (!tables_str.empty()) {
            canonical.push_back('\n');
            canonical += normalize_ws_copy(tables_str);
        }
        entry.content_hash = fnv1a_64(canonical);
        entry.metrics = d.patterns.metrics;
        entry.key_sentences = collect_substantive_snapshot_sentences(d.document, 10);
        if (entry.key_sentences.empty()) {
            entry.key_sentences = d.patterns.key_sentences;
        }
        snap.entries.push_back(std::move(entry));
    }
    return snap;
}

bool save_snapshot_json(const CorpusSnapshot& snapshot, const std::filesystem::path& path) {
    if (path.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(path.parent_path(), ec);
    }
    std::ofstream ofs(path, std::ios::trunc);
    if (!ofs.is_open()) return false;

    auto write_str_arr = [&](const std::vector<std::string>& items) {
        ofs << '[';
        for (std::size_t i = 0; i < items.size(); ++i) {
            if (i > 0) ofs << ',';
            ofs << '"' << json_escape_str(items[i]) << '"';
        }
        ofs << ']';
    };

    ofs << "{\n"
        << "  \"query\": \"" << json_escape_str(snapshot.query) << "\",\n"
        << "  \"captured_at\": \"" << json_escape_str(snapshot.captured_at_iso8601) << "\",\n"
        << "  \"entries\": [\n";
    for (std::size_t i = 0; i < snapshot.entries.size(); ++i) {
        const auto& e = snapshot.entries[i];
        ofs << "    {\n"
            << "      \"url\": \"" << json_escape_str(e.url) << "\",\n"
            << "      \"title\": \"" << json_escape_str(e.title) << "\",\n"
            << "      \"published_at\": \"" << json_escape_str(e.published_at) << "\",\n"
            << "      \"content_hash\": \"" << format_hex_u64(e.content_hash) << "\",\n"
            << "      \"metrics\": ";
        write_str_arr(e.metrics);
        ofs << ",\n      \"key_sentences\": ";
        write_str_arr(e.key_sentences);
        ofs << "\n    }" << (i + 1 < snapshot.entries.size() ? "," : "") << "\n";
    }
    ofs << "  ]\n}\n";
    return ofs.good();
}

std::optional<CorpusSnapshot> load_snapshot_json(const std::filesystem::path& path) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) return std::nullopt;
    std::ostringstream ss;
    ss << ifs.rdbuf();
    const auto parsed = json_mini::parse(ss.str());
    if (!parsed.has_value()) return std::nullopt;

    CorpusSnapshot snap;
    snap.query = get_str_field(*parsed, "query");
    snap.captured_at_iso8601 = get_str_field(*parsed, "captured_at");

    if (const auto* entries_val = parsed->get("entries")) {
        if (const auto* arr = entries_val->as_array()) {
            for (const auto& item : *arr) {
                SnapshotEntry e;
                e.url = get_str_field(item, "url");
                e.title = get_str_field(item, "title");
                e.published_at = get_str_field(item, "published_at");
                e.content_hash = parse_hex_u64(get_str_field(item, "content_hash"));
                if (const auto* m_arr = item.get("metrics") ? item.get("metrics")->as_array() : nullptr) {
                    for (const auto& m : *m_arr) {
                        if (const auto* s = m.as_string()) e.metrics.push_back(*s);
                    }
                }
                if (const auto* s_arr = item.get("key_sentences") ? item.get("key_sentences")->as_array() : nullptr) {
                    for (const auto& s_val : *s_arr) {
                        if (const auto* s = s_val.as_string()) e.key_sentences.push_back(*s);
                    }
                }
                if (!e.url.empty() || !e.title.empty()) {
                    snap.entries.push_back(std::move(e));
                }
            }
        }
    }
    return snap;
}

std::vector<SourceDiff> compute_corpus_diffs(
    const CorpusSnapshot& baseline,
    const CorpusSnapshot& current) {
    auto is_http_url = [](std::string_view u) noexcept {
        return u.rfind("http://", 0) == 0 || u.rfind("https://", 0) == 0;
    };
    auto local_filename = [&](std::string_view u) -> std::string {
        if (u.empty() || is_http_url(u)) return {};
        return std::filesystem::path(u).filename().string();
    };

    std::vector<SourceDiff> diffs;
    std::unordered_map<std::string, std::size_t> base_by_key;
    std::unordered_map<std::string, std::size_t> base_by_filename;
    for (std::size_t i = 0; i < baseline.entries.size(); ++i) {
        const auto& b = baseline.entries[i];
        const std::string key = !b.url.empty() ? b.url : b.title;
        base_by_key[key] = i;
        if (const std::string fn = local_filename(b.url); !fn.empty()) {
            base_by_filename.emplace(fn, i);
        }
    }

    std::vector<bool> base_matched(baseline.entries.size(), false);
    for (const auto& cur : current.entries) {
        const std::string key = !cur.url.empty() ? cur.url : cur.title;
        std::optional<std::size_t> match_idx;
        if (auto it = base_by_key.find(key); it != base_by_key.end() && !base_matched[it->second]) {
            match_idx = it->second;
        } else if (const std::string fn = local_filename(cur.url); !fn.empty()) {
            if (auto fit = base_by_filename.find(fn); fit != base_by_filename.end() && !base_matched[fit->second]) {
                match_idx = fit->second;
            }
        }

        if (!match_idx.has_value()) {
            SourceDiff d;
            d.url = cur.url;
            d.title = cur.title;
            d.status = "NEW";
            d.added_metrics = cur.metrics;
            d.added_sentences = cur.key_sentences;
            diffs.push_back(std::move(d));
            continue;
        }

        base_matched[*match_idx] = true;
        const SnapshotEntry& prev = baseline.entries[*match_idx];
        SourceDiff d;
        d.url = cur.url;
        d.title = cur.title;

        if (prev.content_hash == cur.content_hash) {
            d.status = "UNCHANGED";
            diffs.push_back(std::move(d));
            continue;
        }

        d.status = "UPDATED";
        const std::unordered_set<std::string> prev_m(prev.metrics.begin(), prev.metrics.end());
        const std::unordered_set<std::string> cur_m(cur.metrics.begin(), cur.metrics.end());
        for (const auto& m : cur.metrics) {
            if (prev_m.find(m) == prev_m.end()) d.added_metrics.push_back(m);
        }
        for (const auto& m : prev.metrics) {
            if (cur_m.find(m) == cur_m.end()) d.removed_metrics.push_back(m);
        }

        const std::unordered_set<std::string> prev_s(prev.key_sentences.begin(), prev.key_sentences.end());
        const std::unordered_set<std::string> cur_s(cur.key_sentences.begin(), cur.key_sentences.end());
        for (const auto& s : cur.key_sentences) {
            if (prev_s.find(s) == prev_s.end()) d.added_sentences.push_back(s);
        }
        for (const auto& s : prev.key_sentences) {
            if (cur_s.find(s) == cur_s.end()) d.removed_sentences.push_back(s);
        }
        diffs.push_back(std::move(d));
    }

    for (std::size_t i = 0; i < baseline.entries.size(); ++i) {
        if (!base_matched[i]) {
            const auto& b = baseline.entries[i];
            SourceDiff d;
            d.url = b.url;
            d.title = b.title;
            d.status = "REMOVED";
            d.removed_metrics = b.metrics;
            d.removed_sentences = b.key_sentences;
            diffs.push_back(std::move(d));
        }
    }

    return diffs;
}

std::string build_intel_extraction_prompt(
    std::string_view query,
    const std::vector<IntelChunk>& chunks,
    const std::vector<SourceDiff>& diffs) {
    std::ostringstream oss;
    oss << "Research / Extraction Query: \"" << query << "\"\n\n";
    oss << "PRE-FILTERED SOURCE CHUNKS:\n";
    for (std::size_t i = 0; i < chunks.size(); ++i) {
        const auto& c = chunks[i];
        oss << "[Chunk " << (i + 1) << "] Title: \"" << c.source_title
            << "\" | Published: \"" << c.publication_date
            << "\" | URL: \"" << c.source_url << "\"\n"
            << c.text << "\n---\n";
    }

    if (!diffs.empty()) {
        oss << "\nCHANGE-DETECTION DIFFS VS BASELINE:\n";
        for (const auto& d : diffs) {
            if (d.status == "UNCHANGED") continue;
            oss << "- [" << d.status << "] Title: \"" << d.title << "\" | URL: \"" << d.url << "\"\n";
            if (!d.removed_metrics.empty() || !d.added_metrics.empty()) {
                oss << "  Metrics removed: ";
                for (std::size_t k = 0; k < d.removed_metrics.size(); ++k) {
                    if (k > 0) oss << ", ";
                    oss << d.removed_metrics[k];
                }
                oss << " | Metrics added: ";
                for (std::size_t k = 0; k < d.added_metrics.size(); ++k) {
                    if (k > 0) oss << ", ";
                    oss << d.added_metrics[k];
                }
                oss << '\n';
            }
            for (const auto& s : d.added_sentences) {
                oss << "  + Added: " << s << '\n';
            }
            for (const auto& s : d.removed_sentences) {
                oss << "  - Removed: " << s << '\n';
            }
        }
    }

    oss << "\nSTRICT CITATION & JSON SCHEMA RULES:\n"
        << "1. Respond with ONLY valid JSON matching the schema below (no markdown prose).\n"
        << "2. Every item MUST contain a verbatim_quote copied EXACTLY word-for-word from one of the chunks above.\n"
        << "3. Every item MUST include exact source_title, publication_date, and source_url from the chunk header.\n"
        << "4. Skip contact blocks, legal footnotes, and boilerplate; extract only substantive rules, metrics, and changes.\n"
        << "5. Never guess or extrapolate numbers. If an explicit value is absent, write \"N/A\".\n\n"
        << "REQUIRED JSON SCHEMA:\n"
        << "{\n"
        << "  \"findings\": [\n"
        << "    {\n"
        << "      \"key_date\": \"YYYY-MM-DD or N/A\",\n"
        << "      \"issuer\": \"Issuing body / agency / org or N/A\",\n"
        << "      \"domain\": \"Sector or domain (e.g. Banking / Capital, Life / Mortality, Flood / Catastrophe)\",\n"
        << "      \"topic\": \"Specific rule, assumption, or risk topic\",\n"
        << "      \"quantitative_impact\": \"Exact numerical value/delta/threshold from source\",\n"
        << "      \"change_status\": \"NEW | UPDATED | UNCHANGED | REMOVED\",\n"
        << "      \"verbatim_quote\": \"Exact word-for-word quote from chunk\",\n"
        << "      \"source_title\": \"Exact document title\",\n"
        << "      \"publication_date\": \"YYYY-MM-DD or N/A\",\n"
        << "      \"source_url\": \"Exact source URL or path\"\n"
        << "    }\n"
        << "  ],\n"
        << "  \"change_alerts\": [\n"
        << "    {\n"
        << "      \"severity\": \"HIGH | MEDIUM | LOW\",\n"
        << "      \"category\": \"Regulation | Mortality Table | Policy Wording | Capital/Reserve | Pricing/Rate\",\n"
        << "      \"summary\": \"Specific update since baseline\",\n"
        << "      \"previous_value\": \"Prior value or N/A\",\n"
        << "      \"current_value\": \"Current value\",\n"
        << "      \"verbatim_quote\": \"Exact word-for-word quote from current chunk\",\n"
        << "      \"source_title\": \"Exact document title\",\n"
        << "      \"source_url\": \"Exact source URL or path\"\n"
        << "    }\n"
        << "  ]\n"
        << "}\n";
    return oss.str();
}

bool parse_and_verify_intel_json(
    std::string_view raw_llm_output,
    const std::vector<CorpusDocumentInput>& docs,
    std::vector<ExtractedFinding>& out_findings,
    std::vector<ChangeAlert>& out_alerts) {
    const std::string cleaned = strip_json_markdown_fences(raw_llm_output);
    const auto parsed = json_mini::parse(cleaned);
    if (!parsed.has_value()) return false;

    const auto haystacks = build_normalized_doc_haystacks(docs);
    bool extracted_any = false;

    const json_mini::JsonArray* arr = nullptr;
    if (const auto* f = parsed->get("findings")) arr = f->as_array();
    else if (const auto* a = parsed->get("assumptions")) arr = a->as_array();

    if (arr != nullptr) {
        for (const auto& item : *arr) {
            ExtractedFinding f;
            f.key_date = get_str_field(item, "key_date");
            if (f.key_date.empty()) f.key_date = get_str_field(item, "effective_date", "N/A");
            f.issuer = get_str_field(item, "issuer");
            if (f.issuer.empty()) f.issuer = get_str_field(item, "regulator", "N/A");
            f.domain = get_str_field(item, "domain");
            if (f.domain.empty()) f.domain = get_str_field(item, "line_of_business", "Regulatory / Policy");
            f.topic = get_str_field(item, "topic");
            if (f.topic.empty()) f.topic = get_str_field(item, "risk_factor", "Policy & Methodology");
            f.quantitative_impact = get_str_field(item, "quantitative_impact", "N/A");
            f.change_status = get_str_field(item, "change_status", "NEW");
            f.verbatim_quote = get_str_field(item, "verbatim_quote");
            f.source_title = get_str_field(item, "source_title");
            f.publication_date = get_str_field(item, "publication_date", "N/A");
            f.source_url = get_str_field(item, "source_url");

            if (f.verbatim_quote.empty()) continue;
            f.quote_verified = verify_quote_against_corpus(
                f.verbatim_quote, docs, haystacks, f.source_title, f.publication_date, f.source_url);
            out_findings.push_back(std::move(f));
            extracted_any = true;
        }
    }

    if (const auto* alert_arr = parsed->get("change_alerts") ? parsed->get("change_alerts")->as_array() : nullptr) {
        for (const auto& item : *alert_arr) {
            ChangeAlert al;
            al.severity = get_str_field(item, "severity", "MEDIUM");
            al.category = get_str_field(item, "category", "Regulation");
            al.summary = get_str_field(item, "summary");
            al.previous_value = get_str_field(item, "previous_value", "N/A");
            al.current_value = get_str_field(item, "current_value", "N/A");
            al.verbatim_quote = get_str_field(item, "verbatim_quote");
            al.source_title = get_str_field(item, "source_title");
            al.source_url = get_str_field(item, "source_url");

            if (al.summary.empty()) continue;
            std::string dummy_pub;
            al.quote_verified = verify_quote_against_corpus(
                al.verbatim_quote, docs, haystacks, al.source_title, dummy_pub, al.source_url);
            out_alerts.push_back(std::move(al));
            extracted_any = true;
        }
    }

    return extracted_any;
}

void extract_deterministic_intel_findings(
    const std::vector<CorpusDocumentInput>& docs,
    const std::vector<IntelChunk>& chunks,
    const std::vector<SourceDiff>& diffs,
    std::vector<ExtractedFinding>& out_findings,
    std::vector<ChangeAlert>& out_alerts) {
    std::unordered_map<std::string, std::string> diff_status_by_url;
    for (const auto& d : diffs) {
        diff_status_by_url[d.url] = d.status;
    }

    // Collect top substantive sentences per chunk, grouped by source for balanced output
    std::map<std::size_t, std::vector<std::pair<double, ExtractedFinding>>> candidates_by_source;
    std::unordered_set<std::string> seen_quotes;

    for (const auto& chunk : chunks) {
        const auto sents = split_clean_sentences(chunk.text);
        for (const auto& sent : sents) {
            const double sc = score_substantive_text(sent, sent.front() == '|', {});
            if (sc < 1.5 || !seen_quotes.insert(sent).second) continue;

            std::string impact = extract_quantitative_impact_hint(sent);
            if (impact == "Policy / Methodology Rule" && sc < 3.0) {
                continue; // Skip weak sentences lacking both numbers and strong rule verbs
            }

            ExtractedFinding f;
            f.source_title = chunk.source_title;
            f.publication_date = chunk.publication_date;
            f.source_url = chunk.source_url;
            f.key_date = extract_key_date_hint(sent, chunk.publication_date);
            f.issuer = infer_issuer(sent + " " + chunk.source_title, chunk.source_url);
            f.domain = infer_domain(sent, chunk.source_title);
            f.topic = infer_topic(sent);
            f.quantitative_impact = std::move(impact);
            if (auto it = diff_status_by_url.find(chunk.source_url); it != diff_status_by_url.end()) {
                f.change_status = it->second;
            } else {
                f.change_status = "NEW";
            }
            if (sent.size() <= 280) {
                f.verbatim_quote = sent;
            } else {
                const std::size_t cut = sent.rfind(' ', 280);
                f.verbatim_quote = sent.substr(0, (cut != std::string::npos && cut > 80) ? cut : 280);
            }
            f.quote_verified = true;

            const double bonus = (f.quantitative_impact != "Policy / Methodology Rule") ? 2.5 : 0.0;
            candidates_by_source[chunk.source_index].emplace_back(sc + bonus, std::move(f));
        }
    }

    for (auto& [src_idx, vec] : candidates_by_source) {
        std::sort(vec.begin(), vec.end(), [](const auto& a, const auto& b) {
            return a.first > b.first;
        });
    }

    // Round-robin pick up to 3 top findings per source (max 15 total)
    for (std::size_t tier = 0; tier < 3 && out_findings.size() < 15; ++tier) {
        for (auto& [src_idx, vec] : candidates_by_source) {
            if (tier < vec.size()) {
                out_findings.push_back(std::move(vec[tier].second));
                if (out_findings.size() >= 15) break;
            }
        }
    }

    for (const auto& d : diffs) {
        if (d.status == "UNCHANGED") continue;
        ChangeAlert al;
        al.source_title = d.title;
        al.source_url = d.url;

        if (d.status == "UPDATED") {
            const bool has_metric_shift = !d.added_metrics.empty() || !d.removed_metrics.empty();
            al.severity = has_metric_shift ? "HIGH" : "MEDIUM";

            std::string best_added_sent;
            double best_sent_score = -1e9;
            for (const auto& s : d.added_sentences) {
                if (is_non_substantive_sentence(s)) continue;
                double sc = score_substantive_text(s, s.front() == '|', {});
                const auto metric_hits = static_cast<double>(std::count_if(
                    d.added_metrics.begin(), d.added_metrics.end(),
                    [&s](const std::string& m) { return s.find(m) != std::string::npos; }));
                sc += metric_hits * 4.0;
                if (sc > best_sent_score) {
                    best_sent_score = sc;
                    best_added_sent = s;
                }
            }

            const std::string cat_probe = to_lower_copy(
                best_added_sent.empty() ? d.title : best_added_sent);
            if (cat_probe.find("mortality") != std::string::npos ||
                cat_probe.find("longevity") != std::string::npos) {
                al.category = "Mortality Table";
            } else if (has_metric_shift) {
                al.category = "Capital/Reserve";
            } else {
                al.category = "Policy Wording";
            }
            al.summary = "Updated filing content detected since baseline";
            if (!d.removed_metrics.empty()) {
                for (std::size_t i = 0; i < d.removed_metrics.size() && i < 4; ++i) {
                    if (!al.previous_value.empty()) al.previous_value += "; ";
                    al.previous_value += d.removed_metrics[i];
                }
            } else if (!d.removed_sentences.empty()) {
                al.previous_value = d.removed_sentences[0];
            } else {
                al.previous_value = "Prior revision";
            }

            if (!d.added_metrics.empty()) {
                for (std::size_t i = 0; i < d.added_metrics.size() && i < 4; ++i) {
                    if (!al.current_value.empty()) al.current_value += "; ";
                    al.current_value += d.added_metrics[i];
                }
            } else if (!best_added_sent.empty()) {
                al.current_value = best_added_sent;
            } else {
                al.current_value = "Modified text";
            }

            if (!best_added_sent.empty() && best_sent_score >= 2.0) {
                al.verbatim_quote = best_added_sent;
                al.quote_verified = true;
            } else if (const auto it = std::find_if(docs.begin(), docs.end(), [&](const CorpusDocumentInput& doc) {
                           return doc.url == d.url && !doc.document.text.empty();
                       });
                       it != docs.end()) {
                al.verbatim_quote = pick_best_sentence_for_quote(it->document.text);
                al.quote_verified = true;
            }
        } else if (d.status == "NEW") {
            al.severity = "MEDIUM";
            al.category = "Regulation";
            al.summary = "New source / filing detected since baseline";
            al.previous_value = "Not in baseline";
            al.current_value = d.added_metrics.empty() ? d.title : d.added_metrics[0];
            if (const auto it = std::find_if(d.added_sentences.begin(), d.added_sentences.end(),
                                             [](const std::string& s) { return !is_non_substantive_sentence(s); });
                it != d.added_sentences.end()) {
                al.verbatim_quote = *it;
                al.quote_verified = true;
            }
            if (al.verbatim_quote.empty()) {
                if (const auto it = std::find_if(docs.begin(), docs.end(), [&](const CorpusDocumentInput& doc) {
                        return doc.url == d.url && !doc.document.text.empty();
                    });
                    it != docs.end()) {
                    al.verbatim_quote = pick_best_sentence_for_quote(it->document.text);
                    al.quote_verified = true;
                }
            }
        } else if (d.status == "REMOVED") {
            al.severity = "LOW";
            al.category = "Source Inventory";
            al.summary = "Baseline source not present in current run";
            al.previous_value = d.title;
            al.current_value = "Absent";
            al.quote_verified = false;
        }
        out_alerts.push_back(std::move(al));
    }
}

IntelReport run_intel_pipeline(
    std::string_view query,
    const std::vector<CorpusDocumentInput>& docs,
    const std::vector<std::string>& user_filters,
    const CorpusSnapshot* baseline,
    const LlmConfig& llm_config,
    std::size_t max_chunks,
    std::size_t chunk_chars) {
    IntelReport report;
    report.selected_chunks = prefilter_intel_chunks(
        docs, user_filters, max_chunks, chunk_chars, &report.prefilter);

    if (baseline != nullptr) {
        const CorpusSnapshot current = build_corpus_snapshot(query, "", docs);
        report.diffs = compute_corpus_diffs(*baseline, current);
    }

    if (!llm_config.model.empty() && !report.selected_chunks.empty()) {
        const std::string prompt = build_intel_extraction_prompt(
            query, report.selected_chunks, report.diffs);
        const std::string system_msg =
            "You are a factual regulatory and document intelligence analyst. Output strictly valid JSON matching the requested schema. "
            "Every finding and change alert MUST include an exact verbatim_quote copied word-for-word from the source chunk, "
            "along with document title, publication date, and source URL. Skip footnotes and contact blocks. Never guess or fabricate numbers.";

        const LlmSynthesisResult llm_res = generate_llm_completion(system_msg, prompt, llm_config);
        report.llm_model = llm_res.model;
        report.llm_provider = llm_res.provider_used;
        if (llm_res.ok) {
            if (parse_and_verify_intel_json(
                    llm_res.content, docs, report.findings, report.change_alerts)) {
                report.llm_used = true;
                if (report.change_alerts.empty() && !report.diffs.empty()) {
                    std::vector<ExtractedFinding> unused_f;
                    extract_deterministic_intel_findings(
                        docs, {}, report.diffs, unused_f, report.change_alerts);
                }
                return report;
            }
            report.llm_error = "LLM response did not contain valid JSON matching schema; used deterministic C++ extraction";
        } else {
            report.llm_error = llm_res.error;
        }
    }

    extract_deterministic_intel_findings(
        docs, report.selected_chunks, report.diffs, report.findings, report.change_alerts);
    return report;
}

} // namespace intel
