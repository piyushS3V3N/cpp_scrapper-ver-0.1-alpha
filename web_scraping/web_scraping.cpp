#include "web_scraping.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <curl/curl.h>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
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

} // namespace

std::string url_encode(std::string_view value) {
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

    curl_easy_setopt(curl.get(), CURLOPT_URL, url.c_str());
    curl_easy_setopt(curl.get(), CURLOPT_USERAGENT, options.user_agent.c_str());
    curl_easy_setopt(curl.get(), CURLOPT_HTTPHEADER, headers.get());
    curl_easy_setopt(curl.get(), CURLOPT_COOKIEFILE, "");
    curl_easy_setopt(curl.get(), CURLOPT_FOLLOWLOCATION, 1L);
    curl_easy_setopt(curl.get(), CURLOPT_MAXREDIRS, options.max_redirects);
    curl_easy_setopt(curl.get(), CURLOPT_CONNECTTIMEOUT, options.connect_timeout_sec);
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

std::vector<SearchResult> scrape_duckduckgo(
    const std::string& query,
    std::size_t max_results,
    const FetchOptions& options) {
    const std::string search_url = "https://html.duckduckgo.com/html/?q=" + url_encode(query);
    FetchResult response = fetch_url(search_url, options);
    if (!response.ok()) {
        return {};
    }

    auto results = parse_search_results(response.body);
    if (max_results > 0 && results.size() > max_results) {
        results.resize(max_results);
    }
    return results;
}
