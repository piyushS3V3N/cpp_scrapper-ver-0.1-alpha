#pragma once

#include "html_parsing.h"
#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

struct FetchOptions {
    long connect_timeout_sec = 5;
    long total_timeout_sec = 15;
    long max_redirects = 5;
    std::size_t max_bytes = 8 * 1024 * 1024; // 8 MiB guard per page
    std::string user_agent =
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36";
};

struct FetchResult {
    std::string url;
    std::string final_url;
    std::string body;
    std::string content_type;
    std::string error;
    long http_status = 0;
    double elapsed_ms = 0.0;

    [[nodiscard]] bool ok() const noexcept {
        return error.empty() && http_status >= 200 && http_status < 400 && !body.empty();
    }
};

/// URL-encodes a query component using libcurl.
std::string url_encode(std::string_view value);

/// Fetches a single URL using RAII-managed libcurl with timeouts and decompression.
FetchResult fetch_url(const std::string& url, const FetchOptions& options = {});

/// Sends a JSON POST request using RAII-managed libcurl (used for local LLM APIs).
FetchResult post_json(
    const std::string& url,
    const std::string& json_body,
    const std::vector<std::string>& extra_headers = {},
    long timeout_sec = 60);

/// Fetches multiple URLs concurrently using a bounded worker pool, preserving input order.
std::vector<FetchResult> fetch_urls_concurrent(
    const std::vector<std::string>& urls,
    std::size_t max_concurrency = 6,
    const FetchOptions& options = {});

struct SearchResponse {
    std::string provider; // "duckduckgo-html", "duckduckgo-lite", "bing-rss"
    std::vector<SearchResult> results;
    std::vector<std::string> diagnostics;
};

/// Queries DuckDuckGo (with Lite and Bing RSS fallbacks on rate-limit) and deduplicates URLs.
SearchResponse gather_search_results(
    const std::string& query,
    std::size_t max_results = 15,
    const FetchOptions& options = {});

/// Convenience wrapper returning structured search results.
std::vector<SearchResult> scrape_duckduckgo(
    const std::string& query,
    std::size_t max_results = 15,
    const FetchOptions& options = {});
