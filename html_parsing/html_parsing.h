#pragma once

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

struct SearchResult {
    std::string title;
    std::string url;
    std::string snippet;
};

struct ExtractedDocument {
    std::string title;
    std::string description;
    std::string canonical_url;
    std::string site_name;
    std::string published_at;
    std::vector<std::string> headings;
    std::vector<std::string> json_ld_blocks;
    std::size_t outbound_links = 0;
    std::string text;
    std::size_t word_count = 0;
};

/// Parses DuckDuckGo HTML or Lite search result pages into structured results.
std::vector<SearchResult> parse_search_results(std::string_view html_content);

/// Parses RSS 2.0 search feed items (<item><title>,<link>,<description>) into structured results.
std::vector<SearchResult> parse_rss_search_results(std::string_view xml_content);

/// Extracts clean main-content text, metadata, headings, and JSON-LD from HTML.
ExtractedDocument extract_document_from_html(std::string_view html_content);

/// Convenience wrapper returning normalized plain text from HTML.
std::string extract_text_from_html(std::string_view html_content);

/// Decodes DuckDuckGo redirect URLs (/l/?uddg=...) and ensures an HTTP(S) scheme.
std::string normalize_result_url(std::string_view raw_url);
