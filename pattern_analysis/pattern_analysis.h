#pragma once

#include "html_parsing.h"

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

struct DocumentPatterns {
    std::string domain;
    std::string source_category;
    std::vector<std::string> schema_types;
    std::vector<std::string> entities;
    std::vector<std::string> metrics;
    std::vector<std::string> metric_contexts;
    std::vector<std::string> years;
    std::vector<std::string> key_sentences;
};

struct RecurringSignal {
    std::string value;
    std::size_t doc_count = 0;
    std::size_t total_mentions = 0;
};

struct CategorySummary {
    std::string category;
    std::size_t doc_count = 0;
    double avg_sentiment = 0.0;
    bool has_sentiment = false;
};

struct CorpusPatterns {
    std::size_t total_docs = 0;
    std::size_t fetched_docs = 0;
    std::size_t unique_docs = 0;
    double avg_sentiment = 0.0;
    double min_sentiment = 0.0;
    double max_sentiment = 0.0;
    double sentiment_stddev = 0.0;
    bool has_sentiment = false;
    std::string consensus_stance;
    std::vector<RecurringSignal> top_entities;
    std::vector<RecurringSignal> top_years;
    std::vector<std::string> notable_metrics;
    std::vector<std::string> key_takeaways;
    std::vector<CategorySummary> source_breakdown;
};

struct CorpusDocumentInput {
    std::string url;
    ExtractedDocument document;
    DocumentPatterns patterns;
    std::optional<double> sentiment_compound;
    bool is_near_duplicate = false;
    bool fetch_ok = false;
    std::string status_note;
};

/// Extracts domain, category, schema.org types, entities, numeric metrics, years,
/// and query-focused top sentences from a parsed HTML document.
DocumentPatterns extract_document_patterns(
    std::string_view url,
    std::string_view query,
    const ExtractedDocument& doc);

/// Aggregates cross-document entities, timelines, quantitative metrics, and
/// source-type sentiment divergence across the scraped corpus.
CorpusPatterns synthesize_corpus_patterns(
    const std::vector<CorpusDocumentInput>& docs);
