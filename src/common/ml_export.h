#pragma once

#include "html_parsing/html_parsing.h"
#include "llm_backend/llm_backend.h"
#include "metal_ml/metal_ml.h"
#include "pattern_analysis/pattern_analysis.h"
#include "sentiment_analysis/sentiment_analysis.h"
#include "web_scraping/web_scraping.h"

#include <chrono>
#include <cstdio>
#include <ctime>
#include <iomanip>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

struct ScrapedRecord {
    std::string query;
    std::size_t rank = 0;
    SearchResult search_result;
    FetchResult fetch_result;
    ExtractedDocument document;
    DocumentPatterns patterns;
    std::optional<SentimentResult> sentiment;
    metal_ml::DocumentSemanticMetrics semantic;
    std::string ml_backend;
    std::string fetched_at_iso8601;
};

inline std::string current_iso8601_utc() {
    const auto now = std::chrono::system_clock::now();
    const std::time_t t = std::chrono::system_clock::to_time_t(now);
    std::tm utc_tm{};
#if defined(_WIN32)
    gmtime_s(&utc_tm, &t);
#else
    gmtime_r(&t, &utc_tm);
#endif
    std::ostringstream oss;
    oss << std::put_time(&utc_tm, "%Y-%m-%dT%H:%M:%SZ");
    return oss.str();
}

inline std::string json_escape(std::string_view input) {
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
                if (ch < 0x20) {
                    char buf[7];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", ch);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(ch));
                }
                break;
        }
    }
    return out;
}

inline void append_json_string_array(std::ostringstream& oss, const std::vector<std::string>& items) {
    oss << '[';
    for (std::size_t i = 0; i < items.size(); ++i) {
        if (i > 0) oss << ',';
        oss << '"' << json_escape(items[i]) << '"';
    }
    oss << ']';
}

inline std::string serialize_record_jsonl(const ScrapedRecord& rec) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(4);
    oss << '{'
        << "\"query\":\"" << json_escape(rec.query) << "\","
        << "\"rank\":" << rec.rank << ','
        << "\"title\":\"" << json_escape(rec.document.title.empty() ? rec.search_result.title : rec.document.title) << "\","
        << "\"search_title\":\"" << json_escape(rec.search_result.title) << "\","
        << "\"url\":\"" << json_escape(rec.search_result.url) << "\","
        << "\"final_url\":\"" << json_escape(rec.fetch_result.final_url) << "\","
        << "\"snippet\":\"" << json_escape(rec.search_result.snippet) << "\","
        << "\"http_status\":" << rec.fetch_result.http_status << ','
        << "\"content_type\":\"" << json_escape(rec.fetch_result.content_type) << "\","
        << "\"fetch_ms\":" << rec.fetch_result.elapsed_ms << ','
        << "\"fetch_error\":\"" << json_escape(rec.fetch_result.error) << "\","
        << "\"word_count\":" << rec.document.word_count << ','
        << "\"text\":\"" << json_escape(rec.document.text) << "\","
        << "\"fetched_at\":\"" << json_escape(rec.fetched_at_iso8601) << "\",";

    oss << "\"metadata\":{"
        << "\"description\":\"" << json_escape(rec.document.description) << "\","
        << "\"canonical_url\":\"" << json_escape(rec.document.canonical_url) << "\","
        << "\"site_name\":\"" << json_escape(rec.document.site_name) << "\","
        << "\"published_at\":\"" << json_escape(rec.document.published_at) << "\","
        << "\"outbound_links\":" << rec.document.outbound_links << ','
        << "\"headings\":";
    append_json_string_array(oss, rec.document.headings);
    oss << "},";

    oss << "\"patterns\":{"
        << "\"domain\":\"" << json_escape(rec.patterns.domain) << "\","
        << "\"source_category\":\"" << json_escape(rec.patterns.source_category) << "\","
        << "\"schema_types\":";
    append_json_string_array(oss, rec.patterns.schema_types);
    oss << ",\"entities\":";
    append_json_string_array(oss, rec.patterns.entities);
    oss << ",\"metrics\":";
    append_json_string_array(oss, rec.patterns.metrics);
    oss << ",\"metric_contexts\":";
    append_json_string_array(oss, rec.patterns.metric_contexts);
    oss << ",\"years\":";
    append_json_string_array(oss, rec.patterns.years);
    oss << ",\"key_sentences\":";
    append_json_string_array(oss, rec.patterns.key_sentences);
    oss << "},";

    if (rec.sentiment.has_value()) {
        oss << "\"sentiment\":{"
            << "\"compound\":" << rec.sentiment->compound << ','
            << "\"mean_score\":" << rec.sentiment->mean_score << ','
            << "\"matched_tokens\":" << rec.sentiment->matched_tokens << ','
            << "\"total_tokens\":" << rec.sentiment->total_tokens << ','
            << "\"label\":\"" << json_escape(rec.sentiment->label) << "\""
            << "},";
    } else {
        oss << "\"sentiment\":null,";
    }

    oss << "\"ml_metrics\":{"
        << "\"backend\":\"" << json_escape(rec.ml_backend) << "\","
        << "\"query_relevance\":" << rec.semantic.query_relevance << ','
        << "\"max_peer_similarity\":" << rec.semantic.max_peer_similarity << ','
        << "\"is_near_duplicate\":" << (rec.semantic.is_near_duplicate ? "true" : "false") << ','
        << "\"duplicate_of_rank\":" << rec.semantic.duplicate_of_rank
        << '}'
        << '}';
    return oss.str();
}

inline std::string serialize_corpus_summary_json(
    std::string_view query,
    const CorpusPatterns& corpus,
    const LlmSynthesisResult* llm = nullptr) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(4);
    oss << '{'
        << "\"type\":\"corpus_summary\","
        << "\"query\":\"" << json_escape(query) << "\","
        << "\"total_docs\":" << corpus.total_docs << ','
        << "\"fetched_docs\":" << corpus.fetched_docs << ','
        << "\"unique_docs\":" << corpus.unique_docs << ','
        << "\"consensus_stance\":\"" << json_escape(corpus.consensus_stance) << "\",";
    if (corpus.has_sentiment) {
        oss << "\"sentiment_stats\":{"
            << "\"avg\":" << corpus.avg_sentiment << ','
            << "\"min\":" << corpus.min_sentiment << ','
            << "\"max\":" << corpus.max_sentiment << ','
            << "\"stddev\":" << corpus.sentiment_stddev
            << "},";
    } else {
        oss << "\"sentiment_stats\":null,";
    }

    oss << "\"top_entities\":[";
    for (std::size_t i = 0; i < corpus.top_entities.size(); ++i) {
        if (i > 0) oss << ',';
        oss << "{\"value\":\"" << json_escape(corpus.top_entities[i].value) << "\","
            << "\"doc_count\":" << corpus.top_entities[i].doc_count << ','
            << "\"mentions\":" << corpus.top_entities[i].total_mentions << '}';
    }
    oss << "],\"notable_metrics\":";
    append_json_string_array(oss, corpus.notable_metrics);

    oss << ",\"source_breakdown\":[";
    for (std::size_t i = 0; i < corpus.source_breakdown.size(); ++i) {
        const auto& cs = corpus.source_breakdown[i];
        if (i > 0) oss << ',';
        oss << "{\"category\":\"" << json_escape(cs.category) << "\","
            << "\"doc_count\":" << cs.doc_count << ',';
        if (cs.has_sentiment) {
            oss << "\"avg_sentiment\":" << cs.avg_sentiment;
        } else {
            oss << "\"avg_sentiment\":null";
        }
        oss << '}';
    }
    oss << ']';

    if (llm && llm->ok) {
        oss << ",\"llm_synthesis\":{"
            << "\"provider\":\"" << json_escape(llm->provider_used) << "\","
            << "\"model\":\"" << json_escape(llm->model) << "\","
            << "\"elapsed_ms\":" << llm->elapsed_ms << ','
            << "\"content\":\"" << json_escape(llm->content) << "\""
            << '}';
    }
    oss << '}';
    return oss.str();
}
