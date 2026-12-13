#include "web_scraping.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <curl/curl.h>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

namespace {

void ensure_curl_global_init() {
    static std::once_flag init_flag;
    std::call_once(init_flag, [] {
        curl_global_init(CURL_GLOBAL_DEFAULT);
    });
}

struct CurlDeleter {
    void operator()(CURL* handle) const noexcept {
        if (handle) curl_easy_cleanup(handle);
    }
};

struct CurlSlistDeleter {
    void operator()(curl_slist* list) const noexcept {
        if (list) curl_slist_free_all(list);
    }
};

struct CurlStringDeleter {
    void operator()(char* str) const noexcept {
        if (str) curl_free(str);
    }
};

using UniqueCurl = std::unique_ptr<CURL, CurlDeleter>;
using UniqueCurlSlist = std::unique_ptr<curl_slist, CurlSlistDeleter>;
using UniqueCurlString = std::unique_ptr<char, CurlStringDeleter>;

struct WriteBuffer {
    std::string data;
    std::size_t max_bytes = 2 * 1024 * 1024;
    bool truncated = false;
};

size_t write_string_callback(void* contents, size_t size, size_t nmemb, void* userp) {
    const size_t realsize = size * nmemb;
    auto* buf = static_cast<WriteBuffer*>(userp);
    if (!buf || realsize == 0) return 0;

    if (buf->data.size() >= buf->max_bytes) {
        buf->truncated = true;
        return 0; // Abort transfer cleanly once max_bytes is reached
    }

    const std::size_t remaining = buf->max_bytes - buf->data.size();
    const std::size_t to_copy = std::min<std::size_t>(realsize, remaining);
    buf->data.append(static_cast<const char*>(contents), to_copy);

    if (to_copy < realsize) {
        buf->truncated = true;
        return 0;
    }
    return realsize;
}

void restrict_http_protocols(CURL* handle) noexcept {
#if LIBCURL_VERSION_NUM >= 0x075500
    curl_easy_setopt(handle, CURLOPT_PROTOCOLS_STR, "http,https");
    curl_easy_setopt(handle, CURLOPT_REDIR_PROTOCOLS_STR, "http,https");
#else
    curl_easy_setopt(handle, CURLOPT_PROTOCOLS, CURLPROTO_HTTP | CURLPROTO_HTTPS);
    curl_easy_setopt(handle, CURLOPT_REDIR_PROTOCOLS, CURLPROTO_HTTP | CURLPROTO_HTTPS);
#endif
}

bool is_valid_search_result_url(std::string_view url) noexcept {
    if (url.rfind("http://", 0) != 0 && url.rfind("https://", 0) != 0) {
        return false;
    }
    if (url.find("duckduckgo.com/y.js") != std::string_view::npos) {
        return false;
    }
    return true;
}

} // namespace

std::string url_encode(std::string_view value) {
    if (value.empty()) return {};
    if (value.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        return std::string(value);
    }
    ensure_curl_global_init();
    UniqueCurl curl(curl_easy_init());
    if (!curl) return std::string(value);

    UniqueCurlString encoded(curl_easy_escape(
        curl.get(),
        value.data(),
        static_cast<int>(value.size())));
    if (!encoded) return std::string(value);
    return std::string(encoded.get());
}

FetchResult fetch_url(const std::string& url, const FetchOptions& options) {
    ensure_curl_global_init();
    const auto start = std::chrono::steady_clock::now();

    FetchResult result;
    result.url = url;

    UniqueCurl curl(curl_easy_init());
    if (!curl) {
        result.error = "Unable to initialize libcurl handle";
        return result;
    }

    WriteBuffer buffer;
    buffer.max_bytes = options.max_bytes;

    UniqueCurlSlist headers(curl_slist_append(
        nullptr, "Accept: text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.8"));
    if (headers) {
        headers.reset(curl_slist_append(headers.release(), "Accept-Language: en-US,en;q=0.9"));
    }
    if (headers) {
        headers.reset(curl_slist_append(headers.release(), "Upgrade-Insecure-Requests: 1"));
    }

    const long connect_timeout = (options.total_timeout_sec > 0)
        ? std::min(options.connect_timeout_sec, options.total_timeout_sec)
        : options.connect_timeout_sec;

    restrict_http_protocols(curl.get());
    curl_easy_setopt(curl.get(), CURLOPT_URL, url.c_str());
    curl_easy_setopt(curl.get(), CURLOPT_USERAGENT, options.user_agent.c_str());
    curl_easy_setopt(curl.get(), CURLOPT_HTTPHEADER, headers.get());
    curl_easy_setopt(curl.get(), CURLOPT_COOKIEFILE, "");
    curl_easy_setopt(curl.get(), CURLOPT_FOLLOWLOCATION, 1L);
    curl_easy_setopt(curl.get(), CURLOPT_MAXREDIRS, options.max_redirects);
    curl_easy_setopt(curl.get(), CURLOPT_CONNECTTIMEOUT, connect_timeout);
    curl_easy_setopt(curl.get(), CURLOPT_TIMEOUT, options.total_timeout_sec);
    curl_easy_setopt(curl.get(), CURLOPT_NOSIGNAL, 1L);
    curl_easy_setopt(curl.get(), CURLOPT_ACCEPT_ENCODING, "");
    curl_easy_setopt(curl.get(), CURLOPT_WRITEFUNCTION, write_string_callback);
    curl_easy_setopt(curl.get(), CURLOPT_WRITEDATA, &buffer);

    const CURLcode res = curl_easy_perform(curl.get());

    const auto elapsed = std::chrono::steady_clock::now() - start;
    result.elapsed_ms = std::chrono::duration<double, std::milli>(elapsed).count();

    curl_easy_getinfo(curl.get(), CURLINFO_RESPONSE_CODE, &result.http_status);

    char* effective_url = nullptr;
    if (curl_easy_getinfo(curl.get(), CURLINFO_EFFECTIVE_URL, &effective_url) == CURLE_OK && effective_url) {
        result.final_url = effective_url;
    }
    char* content_type = nullptr;
    if (curl_easy_getinfo(curl.get(), CURLINFO_CONTENT_TYPE, &content_type) == CURLE_OK && content_type) {
        result.content_type = content_type;
    }

    if (res == CURLE_OK || (buffer.truncated && !buffer.data.empty())) {
        result.body = std::move(buffer.data);
    } else {
        result.error = curl_easy_strerror(res);
    }

    return result;
}

FetchResult post_json(
    const std::string& url,
    const std::string& json_body,
    const std::vector<std::string>& extra_headers,
    long timeout_sec) {
    ensure_curl_global_init();
    const auto start = std::chrono::steady_clock::now();

    FetchResult result;
    result.url = url;

    UniqueCurl curl(curl_easy_init());
    if (!curl) {
        result.error = "Unable to initialize libcurl handle";
        return result;
    }

    WriteBuffer buffer;
    buffer.max_bytes = 4 * 1024 * 1024;

    UniqueCurlSlist headers(curl_slist_append(nullptr, "Content-Type: application/json"));
    if (headers) {
        headers.reset(curl_slist_append(headers.release(), "Accept: application/json"));
    }
    for (const auto& hdr : extra_headers) {
        if (headers && !hdr.empty()) {
            headers.reset(curl_slist_append(headers.release(), hdr.c_str()));
        }
    }

    restrict_http_protocols(curl.get());
    curl_easy_setopt(curl.get(), CURLOPT_URL, url.c_str());
    curl_easy_setopt(curl.get(), CURLOPT_POST, 1L);
    curl_easy_setopt(curl.get(), CURLOPT_POSTFIELDS, json_body.data());
    curl_easy_setopt(curl.get(), CURLOPT_POSTFIELDSIZE, static_cast<long>(json_body.size()));
    curl_easy_setopt(curl.get(), CURLOPT_HTTPHEADER, headers.get());
    curl_easy_setopt(curl.get(), CURLOPT_CONNECTTIMEOUT, 5L);
    curl_easy_setopt(curl.get(), CURLOPT_TIMEOUT, timeout_sec);
    curl_easy_setopt(curl.get(), CURLOPT_NOSIGNAL, 1L);
    curl_easy_setopt(curl.get(), CURLOPT_WRITEFUNCTION, write_string_callback);
    curl_easy_setopt(curl.get(), CURLOPT_WRITEDATA, &buffer);

    const CURLcode res = curl_easy_perform(curl.get());
    const auto elapsed = std::chrono::steady_clock::now() - start;
    result.elapsed_ms = std::chrono::duration<double, std::milli>(elapsed).count();

    curl_easy_getinfo(curl.get(), CURLINFO_RESPONSE_CODE, &result.http_status);

    if (res == CURLE_OK || (buffer.truncated && !buffer.data.empty())) {
        result.body = std::move(buffer.data);
    } else {
        result.error = curl_easy_strerror(res);
    }

    return result;
}

std::vector<FetchResult> fetch_urls_concurrent(
    const std::vector<std::string>& urls,
    std::size_t max_concurrency,
    const FetchOptions& options) {
    std::vector<FetchResult> results(urls.size());
    if (urls.empty()) return results;

    ensure_curl_global_init();

    const std::size_t worker_count = std::min<std::size_t>(
        std::max<std::size_t>(1, max_concurrency),
        urls.size());

    std::atomic<std::size_t> next_index{0};
    std::vector<std::thread> workers;
    workers.reserve(worker_count);

    for (std::size_t w = 0; w < worker_count; ++w) {
        workers.emplace_back([&] {
            while (true) {
                const std::size_t idx = next_index.fetch_add(1, std::memory_order_relaxed);
                if (idx >= urls.size()) break;
                results[idx] = fetch_url(urls[idx], options);
            }
        });
    }

    for (auto& worker : workers) {
        worker.join();
    }

    return results;
}

SearchResponse gather_search_results(
    const std::string& query,
    std::size_t max_results,
    const FetchOptions& options) {
    SearchResponse out;
    const bool has_non_ws = std::any_of(query.begin(), query.end(), [](unsigned char c) {
        return !std::isspace(c);
    });
    if (!has_non_ws) {
        out.diagnostics.push_back("Empty search query");
        return out;
    }

    const std::string encoded = url_encode(query);
    std::unordered_set<std::string> seen_urls;

    auto append_unique = [&](std::vector<SearchResult> raw) -> std::size_t {
        std::size_t added = 0;
        for (auto& item : raw) {
            if (!is_valid_search_result_url(item.url)) {
                continue;
            }
            std::string canonical = item.url;
            while (canonical.size() > 8 && canonical.back() == '/') {
                canonical.pop_back();
            }
            if (seen_urls.insert(canonical).second) {
                out.results.push_back(std::move(item));
                ++added;
                if (max_results > 0 && out.results.size() >= max_results) {
                    break;
                }
            }
        }
        return added;
    };

    auto need_more = [&]() {
        return max_results == 0 || out.results.size() < max_results;
    };

    // 1. Primary: DuckDuckGo HTML endpoint
    {
        const FetchResult resp = fetch_url("https://html.duckduckgo.com/html/?q=" + encoded, options);
        if (resp.ok() && append_unique(parse_search_results(resp.body)) > 0) {
            out.provider = "duckduckgo-html";
        } else if (!resp.ok() || out.results.empty()) {
            out.diagnostics.push_back(
                "duckduckgo-html returned HTTP " + std::to_string(resp.http_status) +
                (resp.error.empty() ? " (0 results)" : (" (" + resp.error + ")")));
        }
    }

    // 2. Fallback / Supplement: DuckDuckGo Lite if empty or below max_results
    if (out.results.empty() || need_more()) {
        const FetchResult resp = fetch_url("https://lite.duckduckgo.com/lite/?q=" + encoded, options);
        if (resp.ok() && append_unique(parse_search_results(resp.body)) > 0) {
            out.provider = out.provider.empty() ? "duckduckgo-lite" : (out.provider + "+lite");
        } else if (out.results.empty()) {
            out.diagnostics.push_back(
                "duckduckgo-lite returned HTTP " + std::to_string(resp.http_status) +
                (resp.error.empty() ? " (0 results)" : (" (" + resp.error + ")")));
        }
    }

    // 3. Fallback / Supplement: Bing Search RSS feed
    if (out.results.empty() || need_more()) {
        const std::string count_param = max_results > 0 ? ("&count=" + std::to_string(max_results)) : "";
        const FetchResult resp = fetch_url(
            "https://www.bing.com/search?q=" + encoded + "&format=rss" + count_param, options);
        if (resp.ok() && append_unique(parse_rss_search_results(resp.body)) > 0) {
            out.provider = out.provider.empty() ? "bing-rss" : (out.provider + "+bing-rss");
        } else if (out.results.empty()) {
            out.diagnostics.push_back(
                "bing-rss returned HTTP " + std::to_string(resp.http_status) +
                (resp.error.empty() ? " (0 results)" : (" (" + resp.error + ")")));
        }
    }

    return out;
}
