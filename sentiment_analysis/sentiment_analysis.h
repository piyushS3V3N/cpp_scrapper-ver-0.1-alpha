#pragma once

#include <cstddef>
#include <filesystem>
#include <istream>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>

struct SentimentResult {
    double mean_score = 0.0;
    double compound = 0.0;
    std::size_t matched_tokens = 0;
    std::size_t total_tokens = 0;
    std::string label;
};

class SentimentAnalyzer {
public:
    static constexpr const char* kDefaultLexiconUrl =
        "https://raw.githubusercontent.com/cjhutto/vaderSentiment/master/vaderSentiment/vader_lexicon.txt";

    SentimentAnalyzer() = default;

    /// Parses a VADER-formatted lexicon stream ("word\tscore\t...").
    static std::optional<SentimentAnalyzer> from_stream(std::istream& input);

    /// Loads a VADER lexicon from a local file.
    static std::optional<SentimentAnalyzer> from_file(const std::filesystem::path& path);

    /// Loads the lexicon from cache_path if present, otherwise downloads and caches it once.
    static std::optional<SentimentAnalyzer> load_or_fetch(
        const std::filesystem::path& cache_path,
        const std::string& url = kDefaultLexiconUrl);

    [[nodiscard]] bool empty() const noexcept { return lexicon_.empty(); }
    [[nodiscard]] std::size_t vocab_size() const noexcept { return lexicon_.size(); }

    /// Analyzes text sentiment; returns std::nullopt if no lexicon tokens matched.
    [[nodiscard]] std::optional<SentimentResult> analyze(std::string_view text) const;

private:
    explicit SentimentAnalyzer(std::unordered_map<std::string, double> lexicon)
        : lexicon_(std::move(lexicon)) {}

    std::unordered_map<std::string, double> lexicon_;
};
