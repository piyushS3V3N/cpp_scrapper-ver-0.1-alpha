#include "pattern_analysis.h"
#include "common/json_mini.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <numeric>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

// Zero-copy lowercase ASCII hash/equality for string_view maps without heap allocations.
struct LowerSvHash {
    using is_transparent = void;
    std::size_t operator()(std::string_view sv) const noexcept {
        std::size_t h = 14695981039346656037ULL;
        for (const char c : sv) {
            h ^= static_cast<unsigned char>(std::tolower(static_cast<unsigned char>(c)));
            h *= 1099511628211ULL;
        }
        return h;
    }
};

struct LowerSvEq {
    using is_transparent = void;
    bool operator()(std::string_view a, std::string_view b) const noexcept {
        if (a.size() != b.size()) return false;
        for (std::size_t i = 0; i < a.size(); ++i) {
            if (std::tolower(static_cast<unsigned char>(a[i])) !=
                std::tolower(static_cast<unsigned char>(b[i]))) {
                return false;
            }
        }
        return true;
    }
};

bool iequals(std::string_view a, std::string_view b) noexcept {
    return LowerSvEq{}(a, b);
}

std::string to_lower_ascii(std::string_view sv) {
    std::string out(sv.size(), '\0');
    std::transform(sv.begin(), sv.end(), out.begin(), [](unsigned char ch) {
        return static_cast<char>(std::tolower(ch));
    });
    return out;
}

bool contains_case_insensitive(std::string_view hay, std::string_view needle) noexcept {
    if (needle.empty() || hay.size() < needle.size()) return false;
    for (std::size_t i = 0; i + needle.size() <= hay.size(); ++i) {
        if (iequals(hay.substr(i, needle.size()), needle)) return true;
    }
    return false;
}

std::string extract_domain(std::string_view url) {
    std::size_t start = 0;
    if (const std::size_t scheme = url.find("://"); scheme != std::string_view::npos) {
        start = scheme + 3;
    }
    const std::size_t end = url.find_first_of("/?#", start);
    std::string host = to_lower_ascii(
        url.substr(start, end == std::string_view::npos ? end : end - start));
    if (host.rfind("www.", 0) == 0) {
        host.erase(0, 4);
    }
    return host;
}

bool ends_with(std::string_view str, std::string_view suffix) noexcept {
    return str.size() >= suffix.size() &&
           str.compare(str.size() - suffix.size(), suffix.size(), suffix) == 0;
}

std::string classify_domain(std::string_view domain) {
    if (domain.empty()) return "web";
    if (domain.find("wikipedia.org") != std::string_view::npos ||
        domain.find("britannica.com") != std::string_view::npos) {
        return "encyclopedia";
    }
    if (ends_with(domain, ".gov") || ends_with(domain, ".mil") ||
        domain.find(".gov.") != std::string_view::npos) {
        return "government";
    }
    if (ends_with(domain, ".edu") || domain.find(".ac.") != std::string_view::npos ||
        domain.find("arxiv.org") != std::string_view::npos ||
        domain.find("pubmed") != std::string_view::npos) {
        return "academic";
    }
    if (domain.find("worldometers") != std::string_view::npos ||
        domain.find("statista") != std::string_view::npos ||
        domain.find("ourworldindata") != std::string_view::npos ||
        domain.find("worldbank") != std::string_view::npos) {
        return "statistics";
    }
    if (domain.find("github.com") != std::string_view::npos ||
        domain.find("stackoverflow.com") != std::string_view::npos ||
        domain.find("developer.") != std::string_view::npos ||
        domain.find("docs.") != std::string_view::npos) {
        return "developer";
    }
    static constexpr const char* kNewsHints[] = {
        "news", "times", "reuters", "bbc", "cnn", "ndtv", "thehindu",
        "nytimes", "theguardian", "bloomberg", "cnbc", "forbes", "wsj", "apnews",
        "express", "aajtak", "hindustan", "tribune", "deccan", "livemint", "scroll",
        "indiatoday", "firstpost", "theprint", "moneycontrol", "outlookindia"
    };
    for (const char* hint : kNewsHints) {
        if (domain.find(hint) != std::string_view::npos) {
            return "news";
        }
    }
    return "web";
}

void collect_json_ld_types(
    const json_mini::JsonValue& val,
    std::unordered_set<std::string>& seen,
    std::vector<std::string>& out) {
    if (const auto* obj = val.as_object()) {
        for (const auto& [k, v] : *obj) {
            if (k == "@type") {
                if (const auto* s = v.as_string()) {
                    if (!s->empty() && seen.insert(*s).second) {
                        out.push_back(*s);
                    }
                } else if (const auto* arr = v.as_array()) {
                    for (const auto& item : *arr) {
                        if (const auto* item_s = item.as_string(); item_s && !item_s->empty()) {
                            if (seen.insert(*item_s).second) {
                                out.push_back(*item_s);
                            }
                        }
                    }
                }
            } else {
                collect_json_ld_types(v, seen, out);
            }
        }
    } else if (const auto* arr = val.as_array()) {
        for (const auto& elem : *arr) {
            collect_json_ld_types(elem, seen, out);
        }
    }
}

std::vector<std::string> extract_json_ld_types(const std::vector<std::string>& blocks) {
    std::vector<std::string> types;
    std::unordered_set<std::string> seen;

    for (const auto& block : blocks) {
        if (const auto parsed = json_mini::parse(block); parsed.has_value()) {
            collect_json_ld_types(*parsed, seen, types);
        }
    }
    return types;
}

bool is_common_stopword(std::string_view word) {
    static const std::unordered_set<std::string_view, LowerSvHash, LowerSvEq> kStops = {
        "the", "and", "for", "that", "with", "this", "from", "are", "was", "were",
        "have", "has", "had", "not", "but", "you", "all", "can", "her", "his",
        "they", "will", "one", "about", "which", "when", "their", "there", "been",
        "more", "who", "into", "than", "its", "also", "only", "other", "such",
        "may", "some", "could", "would", "should", "what", "where", "while",
        "each", "these", "those", "over", "under", "between", "through", "during",
        "before", "after", "above", "below", "very", "just", "most", "like",
        "make", "made", "many", "much", "well", "even", "because", "being",
        "both", "does", "did", "doing", "down", "here", "how", "now", "off",
        "out", "own", "same", "she", "him", "our", "them", "then", "too",
        "use", "used", "using", "way", "why", "any", "get", "got", "new",
        "see", "two", "three", "four", "five", "first", "last", "long", "great",
        "little", "still", "back", "around", "take", "every", "found", "however",
        "moreover", "although", "since", "until", "among", "against", "within",
        "without", "including", "according", "across", "toward", "towards"
    };
    return kStops.find(word) != kStops.end();
}

bool is_entity_stopword(std::string_view word) {
    if (is_common_stopword(word)) return true;
    static const std::unordered_set<std::string_view, LowerSvHash, LowerSvEq> kNonEntities = {
        "january", "february", "march", "april", "may", "june", "july", "august",
        "september", "october", "november", "december",
        "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
        "read", "home", "menu", "skip", "main", "content", "search", "sign",
        "login", "privacy", "policy", "cookie", "cookies", "terms", "copyright",
        "rights", "reserved", "jump", "edit", "bluesky", "email", "print",
        "share", "enroll", "subscribe", "download", "submit", "cancel", "close",
        "open", "next", "previous", "twitter", "facebook", "linkedin", "instagram",
        "youtube", "whatsapp", "reddit", "telegram", "pinterest", "tiktok",
        "loading", "click", "view", "page", "article", "section", "chapter",
        "figure", "table", "source", "sources", "today", "yesterday", "tomorrow",
        "overview", "introduction", "conclusion", "summary", "references", "notes"
    };
    return kNonEntities.find(word) != kNonEntities.end();
}

bool is_abbreviation_token(std::string_view raw_without_dot) {
    static const std::unordered_set<std::string_view, LowerSvHash, LowerSvEq> kAbbr = {
        "dr", "mr", "mrs", "ms", "prof", "sr", "jr", "st", "vs", "etc",
        "no", "rs", "sec", "art", "fig", "vol", "pp", "ed", "al",
        "e.g", "i.e", "u.s", "u.k", "u.n"
    };
    return kAbbr.find(raw_without_dot) != kAbbr.end();
}

struct TokenView {
    std::string_view raw;
    std::string_view clean;
    bool at_sentence_start = false;
    bool ends_clause = false;
};

std::string_view trim_token_punct(std::string_view tok) noexcept {
    while (!tok.empty()) {
        const unsigned char c = static_cast<unsigned char>(tok.front());
        const bool signed_num =
            (tok.front() == '-' || tok.front() == '+') &&
            tok.size() >= 2 &&
            std::isdigit(static_cast<unsigned char>(tok[1]));
        if (std::ispunct(c) && tok.front() != '$' && !signed_num) {
            tok.remove_prefix(1);
        } else {
            break;
        }
    }
    while (!tok.empty()) {
        const unsigned char c = static_cast<unsigned char>(tok.back());
        if (std::ispunct(c) && tok.back() != '%') {
            tok.remove_suffix(1);
        } else {
            break;
        }
    }
    return tok;
}

std::string_view strip_possessive(std::string_view sv) noexcept {
    if (sv.size() >= 3 && sv.substr(sv.size() - 2) == "'s") {
        sv.remove_suffix(2);
    } else if (sv.size() >= 5 && sv.substr(sv.size() - 4) == "\xE2\x80\x99s") {
        sv.remove_suffix(4);
    }
    return sv;
}

bool token_ends_clause(std::string_view raw) noexcept {
    if (raw.empty()) return false;
    const char c = raw.back();
    return c == ',' || c == ';' || c == ':' || c == '.' || c == '!' ||
           c == '?' || c == ')' || c == ']' || c == '/';
}

bool token_ends_sentence(std::string_view raw) noexcept {
    if (raw.empty()) return false;
    const char c = raw.back();
    if (c != '.' && c != '!' && c != '?') return false;
    if (c == '.') {
        std::string_view body = raw.substr(0, raw.size() - 1);
        if (body.size() == 1 && std::isalpha(static_cast<unsigned char>(body[0]))) {
            return false; // Initial like "A."
        }
        if (is_abbreviation_token(body)) {
            return false;
        }
    }
    return true;
}

std::vector<TokenView> tokenize_zero_copy(std::string_view text) {
    std::vector<TokenView> tokens;
    tokens.reserve(text.size() / 6 + 16);

    bool next_sentence_start = true;
    std::size_t i = 0;
    while (i < text.size()) {
        while (i < text.size() && std::isspace(static_cast<unsigned char>(text[i]))) {
            ++i;
        }
        if (i >= text.size()) break;
        std::size_t j = i;
        while (j < text.size() && !std::isspace(static_cast<unsigned char>(text[j]))) {
            ++j;
        }
        const std::string_view raw = text.substr(i, j - i);
        const std::string_view clean = trim_token_punct(raw);
        if (!clean.empty()) {
            tokens.push_back(TokenView{
                raw,
                clean,
                next_sentence_start,
                token_ends_clause(raw)
            });
            next_sentence_start = token_ends_sentence(raw);
        }
        i = j;
    }
    return tokens;
}

bool is_capitalized_name_token(std::string_view clean) noexcept {
    if (clean.size() < 2) return false;
    if (!std::isupper(static_cast<unsigned char>(clean[0]))) return false;
    bool has_lower = false;
    for (std::size_t i = 1; i < clean.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(clean[i]);
        if (std::islower(c)) {
            has_lower = true;
        } else if (!std::isalpha(c) && c != '-' && c != '\'') {
            return false;
        }
    }
    return has_lower && !is_entity_stopword(clean);
}

bool is_entity_connector(std::string_view clean) noexcept {
    return clean == "of" || clean == "and" || clean == "for";
}

bool is_acronym(std::string_view clean) noexcept {
    if (clean.size() < 2 || clean.size() > 6) return false;
    if (!std::all_of(clean.begin(), clean.end(), [](unsigned char c) {
            return std::isupper(c) != 0;
        })) {
        return false;
    }
    static const std::unordered_set<std::string_view> kNoiseAcronyms = {
        "AM", "PM", "OK", "VS", "BY", "CC", "ID", "UI", "UX",
        "PDF", "JPG", "JPEG", "PNG", "GIF", "SVG", "WEBP", "JFIF",
        "XLS", "XLSX", "DOC", "DOCX", "PPT", "CSV", "XML", "JSON",
        "HTML", "CSS", "URL", "URI", "HTTP", "HTTPS", "RSS", "FAQ",
        "TO", "OF", "IN", "ON", "AT", "OR", "AND", "THE", "FOR", "NO"
    };
    return kNoiseAcronyms.find(clean) == kNoiseAcronyms.end();
}

bool is_numeric_core(std::string_view s) noexcept {
    if (s.empty()) return false;
    std::size_t i = 0;
    if (s[0] == '$' || s[0] == '+' || s[0] == '-') ++i;
    bool saw_digit = false;
    for (; i < s.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (std::isdigit(c)) {
            saw_digit = true;
        } else if (c != ',' && c != '.' && c != '%') {
            return false;
        }
    }
    return saw_digit;
}

// Parses attached-unit tokens like "500GW", "12.5km", "86B" (digit prefix + unit suffix).
bool has_attached_numeric_unit(std::string_view s, std::size_t& split_pos) noexcept {
    if (s.size() < 3) return false;
    std::size_t i = (s[0] == '$') ? 1 : 0;
    bool saw_digit = false;
    while (i < s.size() && (std::isdigit(static_cast<unsigned char>(s[i])) || s[i] == ',' || s[i] == '.')) {
        if (std::isdigit(static_cast<unsigned char>(s[i]))) saw_digit = true;
        ++i;
    }
    if (!saw_digit || i >= s.size()) return false;
    split_pos = i;
    return true;
}

bool is_prefix_currency(std::string_view clean) noexcept {
    static const std::unordered_set<std::string_view, LowerSvHash, LowerSvEq> kCurr = {
        "usd", "inr", "eur", "gbp", "rs", "jpy", "aud", "cad", "$"
    };
    return kCurr.find(clean) != kCurr.end();
}

bool is_metric_unit_word(std::string_view clean) noexcept {
    static const std::unordered_set<std::string_view, LowerSvHash, LowerSvEq> kUnits = {
        "%", "percent", "percentage", "million", "billion", "trillion", "thousand",
        "crore", "lakh", "km", "km2", "miles", "meters", "kg", "tons", "tonnes",
        "usd", "inr", "eur", "gbp", "dollars", "rupees", "euros",
        "mw", "gw", "kw", "tw", "gb", "tb", "mb", "ms", "hz", "ghz", "mhz",
        "years", "months", "days", "people", "citizens", "inhabitants", "voters",
        "seats", "constituencies", "gigawatts", "megawatts"
    };
    return kUnits.find(clean) != kUnits.end();
}

bool is_valid_year(std::string_view clean) noexcept {
    if (clean.size() != 4) return false;
    int y = 0;
    for (const char raw_c : clean) {
        const auto c = static_cast<unsigned char>(raw_c);
        if (!std::isdigit(c)) return false;
        y = y * 10 + (c - '0');
    }
    return y >= 1800 && y <= 2099;
}

std::string normalize_metric_label(std::string raw) {
    if (const std::size_t pos = raw.find(" %"); pos != std::string::npos) {
        raw.erase(pos, 1);
    }
    return raw;
}

std::string build_metric_context(
    const std::vector<TokenView>& tokens,
    std::size_t left_idx,
    std::size_t right_idx) {
    const std::size_t start = (left_idx > 4) ? (left_idx - 4) : 0;
    const std::size_t end = std::min<std::size_t>(tokens.size(), right_idx + 4);
    std::string snippet;
    for (std::size_t k = start; k < end; ++k) {
        if (!snippet.empty()) snippet.push_back(' ');
        snippet.append(tokens[k].raw);
    }
    return snippet;
}

std::string strip_lead_noise(std::string_view sv) {
    // Strip short navigation/breadcrumb prefixes like "Overview * " or "Markets | "
    for (const std::string_view sep : {" * ", " | "}) {
        if (const std::size_t pos = sv.find(sep); pos != std::string_view::npos && pos <= 28) {
            const std::string_view prefix = sv.substr(0, pos);
            const auto spaces = static_cast<std::size_t>(std::count(prefix.begin(), prefix.end(), ' '));
            if (spaces <= 3) {
                sv.remove_prefix(pos + sep.size());
                break;
            }
        }
    }
    return std::string(sv);
}

bool looks_like_prose_sentence(std::string_view s) {
    if (s.size() < 45 || s.size() > 300) return false;
    if (s.ends_with("...")) return false;

    static constexpr std::string_view kBoilerplatePhrases[] = {
        "all rights reserved", "privacy policy", "terms of use", "terms and conditions",
        "cookie policy", "accept cookies", "does not take guarantee", "not responsible for",
        "subscribe to", "sign up for", "follow us on"
    };
    if (std::any_of(std::begin(kBoilerplatePhrases), std::end(kBoilerplatePhrases),
                    [s](std::string_view phrase) { return contains_case_insensitive(s, phrase); })) {
        return false;
    }

    std::size_t words = 0;
    std::size_t alpha_words = 0;
    std::size_t lowercase_start = 0;
    bool in_word = false;
    for (std::size_t i = 0; i < s.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (std::isspace(c)) {
            in_word = false;
        } else if (!in_word) {
            in_word = true;
            ++words;
            if (std::isalpha(c)) {
                ++alpha_words;
                if (std::islower(c)) ++lowercase_start;
            }
        }
    }
    return words >= 7 && lowercase_start >= 3 && (lowercase_start * 3 >= alpha_words);
}

// Abbreviation-aware sentence splitter scanning the entire document.
std::vector<std::string> split_sentences(std::string_view text) {
    std::vector<std::string> sentences;
    std::size_t start = 0;

    for (std::size_t i = 0; i < text.size(); ++i) {
        const char ch = text[i];
        if (ch != '.' && ch != '!' && ch != '?') continue;

        const bool next_is_boundary =
            (i + 1 == text.size()) ||
            std::isspace(static_cast<unsigned char>(text[i + 1]));
        if (!next_is_boundary) continue; // Decimal number like 299.25 or domain name

        if (ch == '.') {
            // Check word before '.' to avoid splitting on "Dr.", "U.S.", "A.", "No."
            std::size_t w_start = i;
            while (w_start > start && !std::isspace(static_cast<unsigned char>(text[w_start - 1]))) {
                --w_start;
            }
            const std::string_view prev_word = text.substr(w_start, i - w_start);
            if ((prev_word.size() == 1 && std::isalpha(static_cast<unsigned char>(prev_word[0]))) ||
                is_abbreviation_token(prev_word)) {
                continue;
            }
        }

        std::string_view cand = text.substr(start, i - start + 1);
        while (!cand.empty() && std::isspace(static_cast<unsigned char>(cand.front()))) {
            cand.remove_prefix(1);
        }
        std::string cleaned = strip_lead_noise(cand);
        if (looks_like_prose_sentence(cleaned)) {
            sentences.push_back(std::move(cleaned));
        }
        start = i + 1;
    }
    return sentences;
}

std::unordered_set<std::string, LowerSvHash, LowerSvEq> collect_query_terms(std::string_view query) {
    std::unordered_set<std::string, LowerSvHash, LowerSvEq> out;
    std::size_t i = 0;
    while (i < query.size()) {
        while (i < query.size() && !std::isalnum(static_cast<unsigned char>(query[i]))) ++i;
        if (i >= query.size()) break;
        std::size_t j = i;
        while (j < query.size() && std::isalnum(static_cast<unsigned char>(query[j]))) ++j;
        const std::string_view word = query.substr(i, j - i);
        if (word.size() >= 2 && !is_common_stopword(word)) {
            out.emplace(word);
        }
        i = j;
    }
    return out;
}

// Computes Jaccard word overlap between two sentences for MMR deduplication.
double sentence_jaccard_overlap(std::string_view a, std::string_view b) {
    auto extract_set = [](std::string_view sv) {
        std::unordered_set<std::string, LowerSvHash, LowerSvEq> s;
        std::size_t i = 0;
        while (i < sv.size()) {
            while (i < sv.size() && !std::isalnum(static_cast<unsigned char>(sv[i]))) ++i;
            if (i >= sv.size()) break;
            std::size_t j = i;
            while (j < sv.size() && std::isalnum(static_cast<unsigned char>(sv[j]))) ++j;
            const std::string_view w = sv.substr(i, j - i);
            if (w.size() >= 3 && !is_common_stopword(w)) s.emplace(w);
            i = j;
        }
        return s;
    };
    const auto sa = extract_set(a);
    const auto sb = extract_set(b);
    if (sa.empty() || sb.empty()) return 0.0;
    const std::size_t inter = static_cast<std::size_t>(std::count_if(
        sa.begin(), sa.end(),
        [&sb](const std::string& w) { return sb.find(w) != sb.end(); }));
    const std::size_t uni = sa.size() + sb.size() - inter;
    return uni > 0 ? static_cast<double>(inter) / static_cast<double>(uni) : 0.0;
}

struct EntityStats {
    std::size_t total_hits = 0;
    std::size_t mid_sentence_hits = 0;
    std::size_t word_count = 1;
};

} // namespace

DocumentPatterns extract_document_patterns(
    std::string_view url,
    std::string_view query,
    const ExtractedDocument& doc) {
    DocumentPatterns out;
    out.domain = extract_domain(url);
    out.source_category = classify_domain(out.domain);
    out.schema_types = extract_json_ld_types(doc.json_ld_blocks);

    const auto tokens = tokenize_zero_copy(doc.text);
    const std::size_t n_tokens = tokens.size();

    // Pass 1: Document-wide term frequency for salience scoring + year/entity/metric extraction.
    std::unordered_map<std::string_view, std::size_t, LowerSvHash, LowerSvEq> doc_tf;
    doc_tf.reserve(n_tokens / 4 + 16);
    for (const auto& t : tokens) {
        if (t.clean.size() >= 3 && !is_common_stopword(t.clean)) {
            doc_tf[t.clean]++;
        }
    }

    std::unordered_map<std::string, EntityStats> entity_map;
    std::unordered_map<std::string, std::size_t> year_counts;
    std::unordered_set<std::string> seen_metrics;

    for (std::size_t i = 0; i < n_tokens; ++i) {
        const TokenView& tok = tokens[i];
        const std::string_view clean = tok.clean;

        if (is_valid_year(clean)) {
            year_counts[std::string(clean)]++;
        }

        // Case A: Prefix currency before number (e.g., "USD 86 billion", "INR 500 crore")
        if (is_prefix_currency(clean) && i + 1 < n_tokens && is_numeric_core(tokens[i + 1].clean)) {
            std::string metric = std::string(clean) + " " + std::string(tokens[i + 1].clean);
            std::size_t right_idx = i + 2;
            if (i + 2 < n_tokens && is_metric_unit_word(tokens[i + 2].clean)) {
                metric.push_back(' ');
                metric.append(tokens[i + 2].clean);
                right_idx = i + 3;
            }
            metric = normalize_metric_label(std::move(metric));
            if (out.metrics.size() < 16 && seen_metrics.insert(metric).second) {
                out.metrics.push_back(metric);
                if (out.metric_contexts.size() < 8) {
                    out.metric_contexts.push_back(build_metric_context(tokens, i, right_idx));
                }
            }
        }
        // Case B: Number followed by unit/scale word (e.g., "299.25 GW", "15.04 %", "$3.9 trillion")
        else if (is_numeric_core(clean) && out.metrics.size() < 16) {
            std::string metric;
            std::size_t right_idx = i + 1;
            if (i + 1 < n_tokens && is_metric_unit_word(tokens[i + 1].clean)) {
                metric = std::string(clean) + " " + std::string(tokens[i + 1].clean);
                right_idx = i + 2;
            } else if ((clean.front() == '$' || clean.back() == '%') && clean.size() >= 2) {
                metric = std::string(clean);
            }
            if (!metric.empty()) {
                metric = normalize_metric_label(std::move(metric));
                if (seen_metrics.insert(metric).second) {
                    out.metrics.push_back(metric);
                    if (out.metric_contexts.size() < 8) {
                        out.metric_contexts.push_back(build_metric_context(tokens, i, right_idx));
                    }
                }
            }
        }
        // Case C: Attached numeric+unit token (e.g., "500GW", "12.5km")
        else {
            std::size_t split_pos = 0;
            if (has_attached_numeric_unit(clean, split_pos) && out.metrics.size() < 16) {
                const std::string_view unit_part = clean.substr(split_pos);
                if (is_metric_unit_word(unit_part)) {
                    std::string metric = std::string(clean.substr(0, split_pos)) + " " + std::string(unit_part);
                    if (seen_metrics.insert(metric).second) {
                        out.metrics.push_back(metric);
                        if (out.metric_contexts.size() < 8) {
                            out.metric_contexts.push_back(build_metric_context(tokens, i, i + 1));
                        }
                    }
                }
            }
        }

        // Entity extraction:
        // 1) Acronyms (BJP, AAP, MNRE, GDP, GW, ...)
        if (is_acronym(clean)) {
            auto& st = entity_map[std::string(clean)];
            ++st.total_hits;
            if (!tok.at_sentence_start) ++st.mid_sentence_hits;
            st.word_count = 1;
            continue;
        }

        // 2) Proper nouns (multi-word including "of"/"and"/"for" connectors, AND prominent single-word!)
        const std::string_view entity_clean = strip_possessive(clean);
        if (is_capitalized_name_token(entity_clean)) {
            std::string phrase(entity_clean);
            std::size_t words_in_phrase = 1;
            std::size_t end_idx = i;

            if (!tok.ends_clause) {
                std::string_view last_cap = entity_clean;
                std::size_t k = i + 1;
                while (k < n_tokens && words_in_phrase < 4) {
                    const TokenView& next = tokens[k];
                    const std::string_view next_ent = strip_possessive(next.clean);
                    if (is_capitalized_name_token(next_ent) && !iequals(next_ent, last_cap)) {
                        phrase.push_back(' ');
                        phrase.append(next_ent);
                        last_cap = next_ent;
                        ++words_in_phrase;
                        end_idx = k;
                        if (next.ends_clause) break;
                        ++k;
                    } else if (!next.ends_clause &&
                               is_entity_connector(next.clean) &&
                               k + 1 < n_tokens) {
                        const std::string_view after_ent = strip_possessive(tokens[k + 1].clean);
                        if (is_capitalized_name_token(after_ent) &&
                            !iequals(after_ent, last_cap)) {
                            phrase.push_back(' ');
                            phrase.append(next.clean);
                            phrase.push_back(' ');
                            phrase.append(after_ent);
                            last_cap = after_ent;
                            words_in_phrase += 2;
                            end_idx = k + 1;
                            if (tokens[k + 1].ends_clause) break;
                            k += 2;
                        } else {
                            break;
                        }
                    } else {
                        break;
                    }
                }
            }

            auto& st = entity_map[phrase];
            ++st.total_hits;
            if (!tok.at_sentence_start || words_in_phrase > 1) {
                ++st.mid_sentence_hits;
            }
            st.word_count = words_in_phrase;

            // Also credit strong single-word capitalized heads inside multi-word phrases? No,
            // keeping the full phrase avoids polluting entities with fragments.
            i = end_idx;
        }
    }

    // Rank entities logically: require either mid-sentence proof or >= 3 occurrences
    // (eliminating random sentence-starter noise while keeping India, Parliament, Modi, etc.).
    struct ScoredEntity {
        std::string name;
        double score = 0.0;
    };
    std::vector<ScoredEntity> scored_entities;
    scored_entities.reserve(entity_map.size());
    for (const auto& [name, st] : entity_map) {
        if (st.mid_sentence_hits == 0 && st.total_hits < 3) continue;
        const double length_bonus = (st.word_count >= 2) ? 1.35 : 1.0;
        const double score =
            (static_cast<double>(st.mid_sentence_hits) * 2.0 + static_cast<double>(st.total_hits)) *
            length_bonus;
        scored_entities.push_back(ScoredEntity{name, score});
    }
    std::sort(scored_entities.begin(), scored_entities.end(), [](const auto& a, const auto& b) {
        if (std::abs(a.score - b.score) > 1e-9) return a.score > b.score;
        return a.name < b.name;
    });
    for (std::size_t i = 0; i < scored_entities.size() && i < 12; ++i) {
        out.entities.push_back(std::move(scored_entities[i].name));
    }

    // Sort years by frequency descending, keeping top 8.
    std::vector<std::pair<std::string, std::size_t>> sorted_years(
        year_counts.begin(), year_counts.end());
    std::sort(sorted_years.begin(), sorted_years.end(), [](const auto& a, const auto& b) {
        if (a.second != b.second) return a.second > b.second;
        return a.first > b.first;
    });
    for (std::size_t i = 0; i < sorted_years.size() && i < 8; ++i) {
        out.years.push_back(std::move(sorted_years[i].first));
    }

    // Full-document TF salience + Query + Fact-Density + MMR sentence selection.
    const auto query_terms = collect_query_terms(query);
    const auto sentences = split_sentences(doc.text);
    const double max_tf_norm = std::max(1.0, std::log1p(static_cast<double>(n_tokens)));

    struct ScoredSentence {
        double score = 0.0;
        std::size_t idx = 0;
    };
    std::vector<ScoredSentence> candidates;
    candidates.reserve(sentences.size());

    for (std::size_t idx = 0; idx < sentences.size(); ++idx) {
        const std::string_view sent = sentences[idx];
        double query_hits = 0.0;
        double salience_sum = 0.0;
        std::size_t content_words = 0;
        bool has_digit = false;
        std::size_t mid_caps = 0;

        std::unordered_set<std::string_view, LowerSvHash, LowerSvEq> seen_in_sent;
        std::size_t p = 0;
        bool first_word = true;
        while (p < sent.size()) {
            while (p < sent.size() && !std::isalnum(static_cast<unsigned char>(sent[p]))) ++p;
            if (p >= sent.size()) break;
            std::size_t q = p;
            while (q < sent.size() && std::isalnum(static_cast<unsigned char>(sent[q]))) ++q;
            const std::string_view w = sent.substr(p, q - p);

            if (std::isdigit(static_cast<unsigned char>(w[0]))) {
                has_digit = true;
            } else if (!first_word && is_capitalized_name_token(w)) {
                ++mid_caps;
            }
            first_word = false;

            if (w.size() >= 2 && !is_common_stopword(w) && seen_in_sent.insert(w).second) {
                if (query_terms.find(w) != query_terms.end()) {
                    query_hits += 1.0;
                }
                if (auto it = doc_tf.find(w); it != doc_tf.end()) {
                    salience_sum += std::log1p(static_cast<double>(it->second)) / max_tf_norm;
                    ++content_words;
                }
            }
            p = q;
        }

        const double avg_salience = content_words > 0
            ? (salience_sum / std::sqrt(static_cast<double>(content_words)))
            : 0.0;
        const double fact_bonus = (has_digit ? 0.6 : 0.0) + std::min(0.8, 0.25 * static_cast<double>(mid_caps));
        const double lead_bonus = 1.0 / (1.0 + 0.08 * static_cast<double>(idx));
        const double total_score = query_hits * 2.5 + avg_salience * 3.0 + fact_bonus + lead_bonus;
        candidates.push_back(ScoredSentence{total_score, idx});
    }

    // MMR (Maximal Marginal Relevance): pick top 3 diverse, high-salience sentences.
    std::vector<std::size_t> selected_indices;
    std::vector<bool> used(candidates.size(), false);
    for (std::size_t pick = 0; pick < 3 && pick < candidates.size(); ++pick) {
        double best_mmr = -1e9;
        std::size_t best_pos = 0;
        bool found = false;
        for (std::size_t c = 0; c < candidates.size(); ++c) {
            if (used[c]) continue;
            const double max_sim = std::accumulate(
                selected_indices.begin(), selected_indices.end(), 0.0,
                [&](double acc, std::size_t sel_idx) {
                    return std::max(acc, sentence_jaccard_overlap(sentences[candidates[c].idx], sentences[sel_idx]));
                });
            const double mmr = 0.75 * candidates[c].score - 0.25 * (max_sim * 10.0);
            if (!found || mmr > best_mmr) {
                best_mmr = mmr;
                best_pos = c;
                found = true;
            }
        }
        if (!found) break;
        used[best_pos] = true;
        selected_indices.push_back(candidates[best_pos].idx);
    }

    std::sort(selected_indices.begin(), selected_indices.end());
    for (std::size_t idx : selected_indices) {
        out.key_sentences.push_back(sentences[idx]);
    }

    return out;
}

CorpusPatterns synthesize_corpus_patterns(const std::vector<CorpusDocumentInput>& docs) {
    CorpusPatterns summary;
    summary.total_docs = docs.size();

    std::unordered_map<std::string, std::pair<std::size_t, std::size_t>> entity_agg;
    std::unordered_map<std::string, std::pair<std::size_t, std::size_t>> year_agg;
    std::unordered_map<std::string, std::vector<double>> cat_sentiments;
    std::unordered_map<std::string, std::size_t> cat_counts;
    std::unordered_set<std::string> seen_metrics;
    std::vector<std::string> raw_takeaways;
    std::vector<double> all_sentiments;

    for (std::size_t doc_idx = 0; doc_idx < docs.size(); ++doc_idx) {
        const auto& d = docs[doc_idx];
        if (d.fetch_ok) {
            ++summary.fetched_docs;
        }
        if (!d.is_near_duplicate) {
            ++summary.unique_docs;
            if (d.fetch_ok && d.document.word_count > 0 &&
                summary.key_takeaways.size() < 4 && !d.patterns.key_sentences.empty()) {
                const std::string& lead = d.patterns.key_sentences.front();
                const bool too_similar = std::any_of(
                    raw_takeaways.begin(), raw_takeaways.end(),
                    [&lead](const std::string& existing) {
                        return sentence_jaccard_overlap(lead, existing) >= 0.65;
                    });
                if (!too_similar) {
                    raw_takeaways.push_back(lead);
                    summary.key_takeaways.push_back(
                        "[" + std::to_string(doc_idx + 1) + "] " + lead);
                }
            }
        }

        cat_counts[d.patterns.source_category]++;
        if (d.sentiment_compound.has_value()) {
            const double val = *d.sentiment_compound;
            all_sentiments.push_back(val);
            cat_sentiments[d.patterns.source_category].push_back(val);
        }

        std::unordered_set<std::string> doc_entities_seen;
        for (const auto& ent : d.patterns.entities) {
            auto& entry = entity_agg[ent];
            if (doc_entities_seen.insert(ent).second) {
                entry.first += 1;
            }
            entry.second += 1;
        }

        std::unordered_set<std::string> doc_years_seen;
        for (const auto& yr : d.patterns.years) {
            auto& entry = year_agg[yr];
            if (doc_years_seen.insert(yr).second) {
                entry.first += 1;
            }
            entry.second += 1;
        }

        for (const auto& m : d.patterns.metrics) {
            if (summary.notable_metrics.size() < 15 && seen_metrics.insert(m).second) {
                summary.notable_metrics.push_back(m);
            }
        }
    }

    if (!all_sentiments.empty()) {
        summary.has_sentiment = true;
        double sum = 0.0;
        summary.min_sentiment = all_sentiments[0];
        summary.max_sentiment = all_sentiments[0];
        for (double s : all_sentiments) {
            sum += s;
            summary.min_sentiment = std::min(summary.min_sentiment, s);
            summary.max_sentiment = std::max(summary.max_sentiment, s);
        }
        summary.avg_sentiment = sum / static_cast<double>(all_sentiments.size());

        double var_sum = 0.0;
        for (double s : all_sentiments) {
            const double diff = s - summary.avg_sentiment;
            var_sum += diff * diff;
        }
        summary.sentiment_stddev = std::sqrt(var_sum / static_cast<double>(all_sentiments.size()));

        if (summary.sentiment_stddev >= 0.45 && summary.min_sentiment < -0.1 && summary.max_sentiment > 0.1) {
            summary.consensus_stance = "mixed / polarized";
        } else if (summary.avg_sentiment >= 0.10) {
            summary.consensus_stance = "predominantly positive";
        } else if (summary.avg_sentiment <= -0.10) {
            summary.consensus_stance = "predominantly negative";
        } else {
            summary.consensus_stance = "neutral / balanced";
        }
    } else {
        summary.consensus_stance = "unavailable";
    }

    auto to_sorted_signals = [](const auto& map, std::size_t limit) {
        std::vector<RecurringSignal> vec;
        vec.reserve(map.size());
        for (const auto& [k, counts] : map) {
            vec.push_back(RecurringSignal{k, counts.first, counts.second});
        }
        std::sort(vec.begin(), vec.end(), [](const RecurringSignal& a, const RecurringSignal& b) {
            const double score_a = static_cast<double>(a.doc_count) * 3.0 + std::log1p(static_cast<double>(a.total_mentions));
            const double score_b = static_cast<double>(b.doc_count) * 3.0 + std::log1p(static_cast<double>(b.total_mentions));
            if (std::abs(score_a - score_b) > 1e-9) return score_a > score_b;
            return a.value < b.value;
        });
        if (vec.size() > limit) vec.resize(limit);
        return vec;
    };

    summary.top_entities = to_sorted_signals(entity_agg, 12);
    std::vector<RecurringSignal> recurring_entities;
    std::copy_if(
        summary.top_entities.begin(), summary.top_entities.end(),
        std::back_inserter(recurring_entities),
        [](const RecurringSignal& sig) { return sig.doc_count >= 2; });
    if (!recurring_entities.empty()) {
        summary.top_entities = std::move(recurring_entities);
    }
    summary.top_years = to_sorted_signals(year_agg, 8);

    for (const auto& [cat, count] : cat_counts) {
        CategorySummary cs;
        cs.category = cat;
        cs.doc_count = count;
        if (auto it = cat_sentiments.find(cat); it != cat_sentiments.end() && !it->second.empty()) {
            const double s = std::accumulate(it->second.begin(), it->second.end(), 0.0);
            cs.avg_sentiment = s / static_cast<double>(it->second.size());
            cs.has_sentiment = true;
        }
        summary.source_breakdown.push_back(std::move(cs));
    }
    std::sort(summary.source_breakdown.begin(), summary.source_breakdown.end(),
              [](const CategorySummary& a, const CategorySummary& b) {
                  if (a.doc_count != b.doc_count) return a.doc_count > b.doc_count;
                  return a.category < b.category;
              });

    return summary;
}
