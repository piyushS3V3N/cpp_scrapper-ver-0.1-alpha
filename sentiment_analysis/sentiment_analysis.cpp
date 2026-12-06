#include "sentiment_analysis.h"
#include "web_scraping.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <sstream>
#include <string>
#include <utility>

namespace {

std::string normalize_token(std::string_view raw) {
    std::string out;
    out.reserve(raw.size());
    for (unsigned char ch : raw) {
        if (!std::ispunct(ch)) {
            out.push_back(static_cast<char>(std::tolower(ch)));
        }
    }
    return out;
}

// Length-invariant compound score in [-1, 1] so long articles with mild
// mean polarity do not saturate to +/-1.0 like short-tweet VADER alpha=15.
double normalized_compound(double mean_score) noexcept {
    constexpr double kScaleSq = 0.25;
    const double denom = std::sqrt(mean_score * mean_score + kScaleSq);
    return denom > 0.0 ? std::clamp(mean_score / denom, -1.0, 1.0) : 0.0;
}

std::string classify_compound(double compound) {
    if (compound >= 0.05) return "positive";
    if (compound <= -0.05) return "negative";
    return "neutral";
}

} // namespace

std::optional<SentimentAnalyzer> SentimentAnalyzer::from_stream(std::istream& input) {
    std::unordered_map<std::string, double> lexicon;
    std::string line;
    while (std::getline(input, line)) {
        if (line.empty()) continue;
        std::istringstream iss_line(line);
        std::string word;
        double score = 0.0;
        if (iss_line >> word >> score) {
            std::string normalized = normalize_token(word);
            if (!normalized.empty()) {
                lexicon.emplace(std::move(normalized), score);
            }
        }
    }
    if (lexicon.empty()) {
        return std::nullopt;
    }
    return SentimentAnalyzer(std::move(lexicon));
}

std::optional<SentimentAnalyzer> SentimentAnalyzer::from_file(const std::filesystem::path& path) {
    std::ifstream file(path);
    if (!file.is_open()) {
        return std::nullopt;
    }
    return from_stream(file);
}

std::optional<SentimentAnalyzer> SentimentAnalyzer::load_or_fetch(
    const std::filesystem::path& cache_path,
    const std::string& url) {
    std::error_code ec;
    if (!cache_path.empty() && std::filesystem::exists(cache_path, ec) &&
        std::filesystem::file_size(cache_path, ec) > 0) {
        if (auto loaded = from_file(cache_path); loaded.has_value()) {
            return loaded;
        }
    }

    FetchOptions opts;
    opts.max_bytes = 4 * 1024 * 1024;
    FetchResult response = fetch_url(url, opts);
    if (!response.ok()) {
        return std::nullopt;
    }

    std::istringstream iss(response.body);
    auto analyzer = from_stream(iss);
    if (!analyzer.has_value()) {
        return std::nullopt;
    }

    if (!cache_path.empty()) {
        if (cache_path.has_parent_path()) {
            std::filesystem::create_directories(cache_path.parent_path(), ec);
        }
        std::ofstream out(cache_path, std::ios::trunc);
        if (out.is_open()) {
            out << response.body;
        }
    }

    return analyzer;
}

std::optional<SentimentResult> SentimentAnalyzer::analyze(std::string_view text) const {
    if (lexicon_.empty() || text.empty()) {
        return std::nullopt;
    }

    double total_score = 0.0;
    std::size_t matched_tokens = 0;
    std::size_t total_tokens = 0;

    std::size_t pos = 0;
    while (pos < text.size()) {
        while (pos < text.size() && std::isspace(static_cast<unsigned char>(text[pos]))) {
            ++pos;
        }
        if (pos >= text.size()) break;

        std::size_t end = pos;
        while (end < text.size() && !std::isspace(static_cast<unsigned char>(text[end]))) {
            ++end;
        }

        std::string token = normalize_token(text.substr(pos, end - pos));
        if (!token.empty()) {
            ++total_tokens;
            if (auto it = lexicon_.find(token); it != lexicon_.end()) {
                total_score += it->second;
                ++matched_tokens;
            }
        }
        pos = end;
    }

    if (matched_tokens == 0) {
        return std::nullopt;
    }

    SentimentResult result;
    result.mean_score = total_score / static_cast<double>(matched_tokens);
    result.compound = normalized_compound(result.mean_score);
    result.matched_tokens = matched_tokens;
    result.total_tokens = total_tokens;
    result.label = classify_compound(result.compound);
    return result;
}
