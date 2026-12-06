#include "pattern_analysis.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

std::string to_lower_ascii(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (unsigned char ch : sv) {
        out.push_back(static_cast<char>(std::tolower(ch)));
    }
    return out;
}

std::string extract_domain(std::string_view url) {
    std::size_t start = 0;
    if (const std::size_t scheme = url.find("://"); scheme != std::string_view::npos) {
        start = scheme + 3;
    }
    std::size_t end = url.find_first_of("/?#", start);
    std::string host = to_lower_ascii(url.substr(start, end == std::string_view::npos ? end : end - start));
    if (host.rfind("www.", 0) == 0) {
        host.erase(0, 4);
    }
    return host;
}

bool ends_with(std::string_view str, std::string_view suffix) {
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
        "nytimes", "theguardian", "bloomberg", "cnbc", "forbes", "wsj", "apnews"
    };
    for (const char* hint : kNewsHints) {
        if (domain.find(hint) != std::string_view::npos) {
            return "news";
        }
    }
    return "web";
}

std::vector<std::string> extract_json_ld_types(const std::vector<std::string>& blocks) {
    std::vector<std::string> types;
    std::unordered_set<std::string> seen;

    for (const auto& block : blocks) {
        std::size_t pos = 0;
        while ((pos = block.find("\"@type\"", pos)) != std::string::npos) {
            pos += 7;
            while (pos < block.size() && (block[pos] == ' ' || block[pos] == ':' || block[pos] == '\t')) {
                ++pos;
            }
            if (pos < block.size() && block[pos] == '"') {
                ++pos;
                const std::size_t end = block.find('"', pos);
                if (end != std::string::npos && end > pos) {
                    std::string val = block.substr(pos, end - pos);
                    if (seen.insert(val).second) {
                        types.push_back(std::move(val));
                    }
                    pos = end + 1;
                }
            }
        }
    }
    return types;
}

bool is_entity_stopword(std::string_view word) {
    static const std::unordered_set<std::string_view> kNonEntities = {
        "The", "This", "That", "These", "Those", "There", "Here", "When", "Where",
        "While", "Which", "What", "Who", "How", "Why", "After", "Before", "During",
        "Under", "Over", "Between", "Through", "Also", "However", "Moreover",
        "Although", "Because", "Since", "Until", "About", "From", "Into", "With",
        "For", "And", "But", "Not", "All", "Some", "Many", "Most", "More", "Other",
        "Such", "Each", "Every", "Both", "January", "February", "March", "April",
        "May", "June", "July", "August", "September", "October", "November",
        "December", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday",
        "Saturday", "Sunday", "Read", "More", "Home", "Menu", "Skip", "Main",
        "Content", "Search", "Sign", "Login", "Privacy", "Policy", "Cookie",
        "Cookies", "Terms", "Copyright", "Rights", "Reserved", "Jump", "Edit",
        "Bluesky", "Email", "Print", "Share", "Enroll", "Now", "Subscribe",
        "Download", "Submit", "Cancel", "Close", "Open", "Next", "Previous"
    };
    return kNonEntities.find(word) != kNonEntities.end();
}

std::vector<std::string> split_raw_tokens(std::string_view text) {
    std::vector<std::string> tokens;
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
        tokens.emplace_back(text.substr(i, j - i));
        i = j;
    }
    return tokens;
}

std::string strip_edge_punct(std::string_view tok) {
    std::size_t start = 0;
    std::size_t end = tok.size();
    while (start < end && std::ispunct(static_cast<unsigned char>(tok[start])) &&
           tok[start] != '$' && tok[start] != '%') {
        ++start;
    }
    while (end > start && std::ispunct(static_cast<unsigned char>(tok[end - 1])) &&
           tok[end - 1] != '%') {
        --end;
    }
    return std::string(tok.substr(start, end - start));
}

bool ends_sentence(std::string_view raw_tok) {
    if (raw_tok.empty()) return false;
    const char last = raw_tok.back();
    return last == '.' || last == '!' || last == '?' || last == ';';
}

bool is_capitalized_name_token(std::string_view clean) {
    if (clean.size() < 2) return false;
    if (!std::isupper(static_cast<unsigned char>(clean[0]))) return false;
    bool has_lower = false;
    for (std::size_t i = 1; i < clean.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(clean[i]);
        if (std::islower(c)) has_lower = true;
        else if (!std::isalpha(c) && c != '-' && c != '\'') return false;
    }
    return has_lower && !is_entity_stopword(clean);
}

bool is_acronym(std::string_view clean) {
    if (clean.size() < 2 || clean.size() > 6) return false;
    for (unsigned char c : clean) {
        if (!std::isupper(c)) return false;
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

bool is_numeric_core(std::string_view s) {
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

bool is_metric_unit_word(std::string_view lower) {
    static const std::unordered_set<std::string_view> kUnits = {
        "%", "percent", "percentage", "million", "billion", "trillion", "thousand",
        "crore", "lakh", "km", "km2", "miles", "meters", "kg", "tons", "tonnes",
        "usd", "inr", "eur", "gbp", "dollars", "rupees", "euros",
        "mw", "gw", "kw", "gb", "tb", "mb", "ms", "hz", "ghz", "mhz",
        "years", "months", "days", "people", "citizens", "inhabitants", "rank"
    };
    return kUnits.find(lower) != kUnits.end();
}

bool is_valid_year(std::string_view clean, int& year_out) {
    if (clean.size() != 4) return false;
    for (unsigned char c : clean) {
        if (!std::isdigit(c)) return false;
    }
    const int y = std::stoi(std::string(clean));
    if (y >= 1800 && y <= 2099) {
        year_out = y;
        return true;
    }
    return false;
}

bool looks_like_prose_sentence(std::string_view s) {
    if (s.size() < 50 || s.size() > 320) return false;
    if (s.size() >= 3 && s.substr(s.size() - 3) == "...") return false;

    std::size_t words = 0;
    std::size_t lowercase_start = 0;
    bool in_word = false;
    for (std::size_t i = 0; i < s.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (std::isspace(c)) {
            in_word = false;
        } else if (!in_word) {
            in_word = true;
            ++words;
            if (std::islower(c)) ++lowercase_start;
        }
    }
    // Filter out Title-Cased navigation menus ("Countries Population Data Topics...")
    return words >= 7 && (lowercase_start * 2 >= words);
}

std::vector<std::string> split_sentences(std::string_view text) {
    std::vector<std::string> sentences;
    std::size_t start = 0;
    for (std::size_t i = 0; i < text.size(); ++i) {
        const char ch = text[i];
        if (ch == '.' || ch == '!' || ch == '?') {
            const bool next_is_boundary =
                (i + 1 == text.size()) ||
                std::isspace(static_cast<unsigned char>(text[i + 1]));
            if (next_is_boundary) {
                std::string_view cand = text.substr(start, i - start + 1);
                while (!cand.empty() && std::isspace(static_cast<unsigned char>(cand.front()))) {
                    cand.remove_prefix(1);
                }
                if (looks_like_prose_sentence(cand)) {
                    sentences.emplace_back(cand);
                }
                start = i + 1;
            }
        }
    }
    return sentences;
}

std::unordered_set<std::string> tokenize_lower_words(std::string_view text) {
    std::unordered_set<std::string> out;
    std::string cur;
    for (unsigned char ch : text) {
        if (std::isalnum(ch)) {
            cur.push_back(static_cast<char>(std::tolower(ch)));
        } else if (!cur.empty()) {
            if (cur.size() >= 2) out.insert(cur);
            cur.clear();
        }
    }
    if (cur.size() >= 2) out.insert(cur);
    return out;
}

} // namespace

DocumentPatterns extract_document_patterns(
    std::string_view url,
    std::string_view query,
    const ExtractedDocument& doc) {
    DocumentPatterns out;
    out.domain = extract_domain(url);
    out.source_category = classify_domain(out.domain);
    out.schema_types = extract_json_ld_types(doc.json_ld_blocks);

    // Cap token scan to the first ~12,000 tokens for predictable latency on huge pages.
    const auto raw_tokens = split_raw_tokens(doc.text);
    const std::size_t scan_limit = std::min<std::size_t>(raw_tokens.size(), 12000);

    std::unordered_map<std::string, std::size_t> entity_counts;
    std::unordered_map<std::string, std::size_t> year_counts;
    std::unordered_set<std::string> seen_metrics;

    for (std::size_t i = 0; i < scan_limit; ++i) {
        const std::string clean = strip_edge_punct(raw_tokens[i]);
        if (clean.empty()) continue;

        int year = 0;
        if (is_valid_year(clean, year)) {
            year_counts[clean]++;
        }

        // Multi-word capitalized entity phrases (up to 3 words), plus acronyms.
        if (is_capitalized_name_token(clean) && !ends_sentence(raw_tokens[i])) {
            std::string phrase = clean;
            std::size_t advance = 0;
            while (advance < 2 && i + advance + 1 < scan_limit) {
                const std::string next_clean = strip_edge_punct(raw_tokens[i + advance + 1]);
                if (!is_capitalized_name_token(next_clean)) break;
                phrase.push_back(' ');
                phrase += next_clean;
                ++advance;
                if (ends_sentence(raw_tokens[i + advance])) break;
            }
            if (advance >= 1) {
                entity_counts[phrase]++;
                i += advance;
                continue;
            }
        }
        if (is_acronym(clean)) {
            entity_counts[clean]++;
        }

        // Quantitative metric extraction (currency, percentages, scaled units).
        if (is_numeric_core(clean) && out.metrics.size() < 15) {
            std::string metric;
            const bool has_inline_unit = (clean.front() == '$' || clean.back() == '%');
            if (i + 1 < scan_limit) {
                const std::string next_clean = strip_edge_punct(raw_tokens[i + 1]);
                const std::string next_lower = to_lower_ascii(next_clean);
                if (is_metric_unit_word(next_lower)) {
                    metric = clean + " " + next_clean;
                }
            }
            if (metric.empty() && has_inline_unit && clean.size() >= 2) {
                metric = clean;
            }
            if (!metric.empty() && seen_metrics.insert(metric).second) {
                out.metrics.push_back(std::move(metric));
            }
        }
    }

    // Sort entities by frequency descending, keeping top 12.
    std::vector<std::pair<std::string, std::size_t>> sorted_entities(
        entity_counts.begin(), entity_counts.end());
    std::sort(sorted_entities.begin(), sorted_entities.end(), [](const auto& a, const auto& b) {
        if (a.second != b.second) return a.second > b.second;
        return a.first < b.first;
    });
    for (std::size_t i = 0; i < sorted_entities.size() && i < 12; ++i) {
        out.entities.push_back(sorted_entities[i].first);
    }

    // Sort years by frequency descending, keeping top 8.
    std::vector<std::pair<std::string, std::size_t>> sorted_years(
        year_counts.begin(), year_counts.end());
    std::sort(sorted_years.begin(), sorted_years.end(), [](const auto& a, const auto& b) {
        if (a.second != b.second) return a.second > b.second;
        return a.first > b.first;
    });
    for (std::size_t i = 0; i < sorted_years.size() && i < 8; ++i) {
        out.years.push_back(sorted_years[i].first);
    }

    // Extractive top-3 query-focused sentences.
    const auto query_words = tokenize_lower_words(query);
    const auto sentences = split_sentences(doc.text);
    std::vector<std::pair<double, std::size_t>> scored_sentences;
    scored_sentences.reserve(sentences.size());

    for (std::size_t idx = 0; idx < sentences.size() && idx < 250; ++idx) {
        const auto sent_words = tokenize_lower_words(sentences[idx]);
        double score = 0.0;
        for (const auto& qw : query_words) {
            if (sent_words.find(qw) != sent_words.end()) {
                score += 2.0;
            }
        }
        for (unsigned char ch : sentences[idx]) {
            if (std::isdigit(ch)) {
                score += 0.15;
                break;
            }
        }
        // Mild lead bias toward opening informative paragraphs.
        score += 1.0 / (1.0 + 0.1 * static_cast<double>(idx));
        scored_sentences.emplace_back(score, idx);
    }

    std::sort(scored_sentences.begin(), scored_sentences.end(), [](const auto& a, const auto& b) {
        return a.first > b.first;
    });

    std::vector<std::size_t> chosen_indices;
    for (std::size_t i = 0; i < scored_sentences.size() && i < 3; ++i) {
        chosen_indices.push_back(scored_sentences[i].second);
    }
    std::sort(chosen_indices.begin(), chosen_indices.end());
    for (std::size_t idx : chosen_indices) {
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
    std::vector<double> all_sentiments;

    for (const auto& d : docs) {
        if (d.fetch_ok) {
            ++summary.fetched_docs;
        }
        if (!d.is_near_duplicate) {
            ++summary.unique_docs;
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
            if (a.doc_count != b.doc_count) return a.doc_count > b.doc_count;
            if (a.total_mentions != b.total_mentions) return a.total_mentions > b.total_mentions;
            return a.value < b.value;
        });
        if (vec.size() > limit) vec.resize(limit);
        return vec;
    };

    summary.top_entities = to_sorted_signals(entity_agg, 12);
    summary.top_years = to_sorted_signals(year_agg, 8);

    for (const auto& [cat, count] : cat_counts) {
        CategorySummary cs;
        cs.category = cat;
        cs.doc_count = count;
        if (auto it = cat_sentiments.find(cat); it != cat_sentiments.end() && !it->second.empty()) {
            double s = 0.0;
            for (double v : it->second) s += v;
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
