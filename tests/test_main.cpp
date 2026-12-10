#include "html_parsing/html_parsing.h"
#include "llm_backend/llm_backend.h"
#include "markdown_ui.h"
#include "metal_ml/metal_ml.h"
#include "ml_export.h"
#include "pattern_analysis/pattern_analysis.h"
#include "sentiment_analysis/sentiment_analysis.h"
#include "web_scraping/web_scraping.h"

#include <cmath>
#include <iostream>
#include <sstream>
#include <string>

namespace {

int failures = 0;

void expect_true(bool cond, const char* expr, int line) {
    if (!cond) {
        std::cerr << "FAIL (line " << line << "): " << expr << '\n';
        ++failures;
    }
}

#define EXPECT_TRUE(cond) expect_true((cond), #cond, __LINE__)
#define EXPECT_EQ(a, b) expect_true(((a) == (b)), #a " == " #b, __LINE__)

void test_normalize_url() {
    EXPECT_EQ(
        normalize_result_url("//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fa%3Fb%3D1&rut=xyz"),
        "https://example.com/a?b=1");
    EXPECT_EQ(normalize_result_url("  example.org/news "), "https://example.org/news");
    EXPECT_EQ(normalize_result_url("//cdn.example.org/page"), "https://cdn.example.org/page");
    EXPECT_EQ(normalize_result_url("   "), "");
}

void test_parse_search_results() {
    const std::string html = R"(
        <html><body>
            <div class="result__body">
                <a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fopenai.com%2Fresearch">OpenAI Research</a>
                <a class="result__snippet">Latest AI research papers.</a>
            </div>
            <div class="result__body">
                <a class="result__a" href="https://apple.com/mlx">Apple MLX</a>
            </div>
        </body></html>
    )";

    const auto results = parse_search_results(html);
    EXPECT_EQ(results.size(), 2u);
    EXPECT_EQ(results[0].title, "OpenAI Research");
    EXPECT_EQ(results[0].url, "https://openai.com/research");
    EXPECT_EQ(results[0].snippet, "Latest AI research papers.");
    EXPECT_EQ(results[1].title, "Apple MLX");
    EXPECT_EQ(results[1].url, "https://apple.com/mlx");

    // Malformed / missing URL nodes must not crash
    const auto broken = parse_search_results(R"(<a class="result__a">Orphan Title</a>)");
    EXPECT_EQ(broken.size(), 0u);
    EXPECT_EQ(parse_search_results("").size(), 0u);

    // DuckDuckGo Lite layout
    const std::string lite_html = R"(
        <table><tr>
            <td><a class="result-link" href="https://example.org/lite">Lite Result</a></td>
            <td class="result-snippet">Clean snippet text.</td>
        </tr></table>
    )";
    const auto lite_res = parse_search_results(lite_html);
    EXPECT_EQ(lite_res.size(), 1u);
    EXPECT_EQ(lite_res[0].title, "Lite Result");
    EXPECT_EQ(lite_res[0].url, "https://example.org/lite");
    EXPECT_EQ(lite_res[0].snippet, "Clean snippet text.");

    // RSS search fallback layout
    const std::string rss_xml = R"(<?xml version="1.0" encoding="utf-8"?>
        <rss version="2.0"><channel>
            <item>
                <title>RSS Item One</title>
                <link>https://example.org/rss-1</link>
                <description>RSS description body.</description>
            </item>
        </channel></rss>
    )";
    const auto rss_res = parse_rss_search_results(rss_xml);
    EXPECT_EQ(rss_res.size(), 1u);
    EXPECT_EQ(rss_res[0].title, "RSS Item One");
    EXPECT_EQ(rss_res[0].url, "https://example.org/rss-1");
    EXPECT_EQ(rss_res[0].snippet, "RSS description body.");
}

void test_extract_document() {
    const std::string html = R"(
        <html>
            <head>
                <title>  Apple   Metal Guide </title>
                <style>body { color: red; }</style>
                <script>console.log("ignore me");</script>
            </head>
            <body>
                <p>Hello</p><p>World</p>
                <noscript>No JS</noscript>
                <p>Café — fast GPU inference!</p>
            </body>
        </html>
    )";

    const ExtractedDocument doc = extract_document_from_html(html);
    EXPECT_EQ(doc.title, "Apple Metal Guide");
    EXPECT_TRUE(doc.text.find("Hello World") != std::string::npos);
    EXPECT_TRUE(doc.text.find("ignore me") == std::string::npos);
    EXPECT_TRUE(doc.text.find("color: red") == std::string::npos);
    EXPECT_TRUE(doc.text.find("No JS") == std::string::npos);
    EXPECT_TRUE(doc.text.find("Café") != std::string::npos);
    EXPECT_TRUE(doc.word_count >= 6);

    const ExtractedDocument empty_doc = extract_document_from_html("");
    EXPECT_EQ(empty_doc.word_count, 0u);
    EXPECT_EQ(empty_doc.text, "");
}

void test_sentiment_analyzer() {
    std::istringstream lexicon_data(
        "excellent\t3.2\t0.5\t[3,3]\n"
        "good\t1.9\t0.4\t[2,2]\n"
        "terrible\t-2.5\t0.6\t[-3,-2]\n"
        "bad\t-1.0\t0.2\t[-1,-1]\n");

    const auto analyzer = SentimentAnalyzer::from_stream(lexicon_data);
    EXPECT_TRUE(analyzer.has_value());
    EXPECT_EQ(analyzer->vocab_size(), 4u);

    const auto pos = analyzer->analyze("EXCELLENT, good work!");
    EXPECT_TRUE(pos.has_value());
    EXPECT_EQ(pos->matched_tokens, 2u);
    EXPECT_EQ(pos->total_tokens, 3u);
    EXPECT_EQ(pos->label, "positive");
    EXPECT_TRUE(pos->compound > 0.5);

    // Explicitly verify a -1.0 mean score is valid negative, NOT confused with failure
    const auto neg = analyzer->analyze("bad");
    EXPECT_TRUE(neg.has_value());
    EXPECT_TRUE(std::abs(neg->mean_score - (-1.0)) < 1e-6);
    EXPECT_EQ(neg->label, "negative");

    // Unmatched or empty text must return std::nullopt
    EXPECT_TRUE(!analyzer->analyze("unknown words only").has_value());
    EXPECT_TRUE(!analyzer->analyze("").has_value());
}

void test_ml_export() {
    EXPECT_EQ(json_escape("a\"b\\c\nd\te\x01"), "a\\\"b\\\\c\\nd\\te\\u0001");

    ScrapedRecord rec;
    rec.query = "apple mlx";
    rec.rank = 1;
    rec.search_result = {"Title", "https://example.com", "Snippet"};
    rec.fetch_result.http_status = 200;
    rec.fetch_result.elapsed_ms = 42.5;
    rec.document.title = "Page \"Title\"";
    rec.document.text = "line1\nline2";
    rec.document.word_count = 2;
    rec.fetched_at_iso8601 = "2026-12-06T00:00:00Z";

    const std::string line_null = serialize_record_jsonl(rec);
    EXPECT_TRUE(line_null.find('\n') == std::string::npos);
    EXPECT_TRUE(line_null.find("\"sentiment\":null") != std::string::npos);
    EXPECT_TRUE(line_null.find("\"title\":\"Page \\\"Title\\\"\"") != std::string::npos);

    rec.sentiment = SentimentResult{1.5, 0.45, 2, 5, "positive"};
    rec.ml_backend = "mlx-metal-gpu";
    rec.semantic = metal_ml::DocumentSemanticMetrics{0.75, 0.12, false, 0};
    const std::string line_sent = serialize_record_jsonl(rec);
    EXPECT_TRUE(line_sent.find("\"label\":\"positive\"") != std::string::npos);
    EXPECT_TRUE(line_sent.find("\"ml_metrics\":{\"backend\":\"mlx-metal-gpu\"") != std::string::npos);
}

void test_metal_ml_similarity() {
    const auto info = metal_ml::get_device_info();
#if CSCRAPE_HAS_MLX
    EXPECT_TRUE(info.mlx_enabled);
#else
    EXPECT_TRUE(!info.mlx_enabled);
#endif

    const std::vector<std::string> docs = {
        "Apple MLX framework accelerates machine learning models on Apple Silicon Metal GPU.",
        "Apple MLX framework accelerates machine learning models on Apple Silicon Metal GPU.",
        "India population statistics census demographic density urban growth rate forecast.",
        "Ancient Maurya Gupta empire architecture dynasties trade routes bronze sculptures."
    };

    const auto res = metal_ml::analyze_relevance_and_duplicates("apple metal gpu mlx", docs, 0.85);
    std::cout << "ML similarity backend: " << res.backend << " (" << res.compute_ms << " ms)\n";
    EXPECT_EQ(res.metrics.size(), 4u);
    EXPECT_TRUE(res.metrics[0].query_relevance > res.metrics[2].query_relevance);
    EXPECT_TRUE(!res.metrics[0].is_near_duplicate);
    EXPECT_TRUE(res.metrics[1].is_near_duplicate);
    EXPECT_EQ(res.metrics[1].duplicate_of_rank, 1u);
    EXPECT_TRUE(res.metrics[1].max_peer_similarity > 0.99);
    EXPECT_TRUE(!res.metrics[2].is_near_duplicate);
    EXPECT_TRUE(!res.metrics[3].is_near_duplicate);
    EXPECT_TRUE(res.metrics[3].max_peer_similarity < 0.5);
}

void test_rich_html_and_patterns() {
    const std::string rich_html = R"(
        <html>
            <head>
                <title>India Economic Outlook 2025</title>
                <meta name="description" content="Macro analysis of India GDP growth and digital infrastructure.">
                <meta property="og:site_name" content="Global Stats">
                <meta property="article:published_time" content="2025-04-12T08:00:00Z">
                <link rel="canonical" href="https://www.worldometers.info/india-outlook">
                <script type="application/ld+json">
                    {"@context":"https://schema.org","@type":"NewsArticle","headline":"India Outlook"}
                </script>
            </head>
            <body>
                <nav><a href="https://example.com/nav">Navigation Menu Ignored</a></nav>
                <main>
                    <h1>India Economic Outlook</h1>
                    <p>In 2025, New Delhi expanded digital infrastructure across major cities while GDP grew 7.2% year over year.</p>
                    <p>Reserve Bank officials reported $3.9 trillion in economic output and strong adoption of Unified Payments Interface across India.</p>
                    <a href="https://www.rbi.org.in">RBI</a>
                </main>
                <footer>Copyright 2025 Ignored Footer</footer>
            </body>
        </html>
    )";

    const ExtractedDocument doc = extract_document_from_html(rich_html);
    EXPECT_EQ(doc.description, "Macro analysis of India GDP growth and digital infrastructure.");
    EXPECT_EQ(doc.site_name, "Global Stats");
    EXPECT_EQ(doc.published_at, "2025-04-12T08:00:00Z");
    EXPECT_EQ(doc.canonical_url, "https://www.worldometers.info/india-outlook");
    EXPECT_EQ(doc.headings.size(), 1u);
    EXPECT_EQ(doc.headings[0], "India Economic Outlook");
    EXPECT_EQ(doc.json_ld_blocks.size(), 1u);
    EXPECT_EQ(doc.outbound_links, 2u);
    EXPECT_TRUE(doc.text.find("Navigation Menu Ignored") == std::string::npos);
    EXPECT_TRUE(doc.text.find("Ignored Footer") == std::string::npos);
    EXPECT_TRUE(doc.text.find("Unified Payments Interface") != std::string::npos);

    const DocumentPatterns pat = extract_document_patterns(
        "https://www.worldometers.info/india-outlook", "India GDP growth", doc);
    EXPECT_EQ(pat.domain, "worldometers.info");
    EXPECT_EQ(pat.source_category, "statistics");
    EXPECT_EQ(pat.schema_types.size(), 1u);
    EXPECT_EQ(pat.schema_types[0], "NewsArticle");
    EXPECT_TRUE(!pat.entities.empty());
    EXPECT_TRUE(!pat.metrics.empty());
    EXPECT_TRUE(!pat.years.empty());
    EXPECT_EQ(pat.years[0], "2025");
    EXPECT_TRUE(!pat.key_sentences.empty());

    CorpusDocumentInput ci1{"https://www.worldometers.info/india-outlook", doc, pat, 0.45, false, true, {}};
    DocumentPatterns pat2 = pat;
    pat2.domain = "india.gov.in";
    pat2.source_category = "government";
    CorpusDocumentInput ci2{"https://www.india.gov.in/economy", doc, pat2, 0.85, false, true, {}};

    const CorpusPatterns corpus = synthesize_corpus_patterns({ci1, ci2});
    EXPECT_EQ(corpus.total_docs, 2u);
    EXPECT_EQ(corpus.fetched_docs, 2u);
    EXPECT_EQ(corpus.consensus_stance, "predominantly positive");
    EXPECT_EQ(corpus.source_breakdown.size(), 2u);
    EXPECT_TRUE(!corpus.top_entities.empty());

    CorpusDocumentInput ci3{"https://blocked.example.com/news", ExtractedDocument{}, pat2, std::nullopt, false, false, "HTTP 403"};
    const std::string prompt = build_corpus_synthesis_prompt("India GDP growth", {ci1, ci2, ci3}, corpus);
    EXPECT_TRUE(prompt.find("India GDP growth") != std::string::npos);
    EXPECT_TRUE(prompt.find("worldometers.info") != std::string::npos);
    EXPECT_TRUE(prompt.find("Reference date (UTC):") != std::string::npos);
    EXPECT_TRUE(prompt.find("STRICT GROUNDING RULES:") != std::string::npos);
    EXPECT_TRUE(prompt.find("### Perspectives & Framing") != std::string::npos);
    EXPECT_TRUE(prompt.find("blocked.example.com") == std::string::npos);
}

void test_llm_response_parser() {
    const std::string ollama_json =
        R"({"model":"llama3.2","message":{"role":"assistant","content":"1. Consensus:\n- Growth is \"strong\" (7.2%)."},"done":true})";
    const std::string parsed_ollama = extract_llm_response_text(ollama_json);
    EXPECT_TRUE(parsed_ollama.find("1. Consensus:\n- Growth is \"strong\"") != std::string::npos);

    const std::string openai_json =
        R"({"id":"chatcmpl-1","choices":[{"index":0,"message":{"role":"assistant","content":"Summary line\u0021"}}]})";
    const std::string parsed_openai = extract_llm_response_text(openai_json);
    EXPECT_EQ(parsed_openai, "Summary line!");

    const std::string mlx_cli_double_sep =
        "Fetching files...\n"
        "==========\n"
        "1. Consensus: Growth is 7.2%.\n"
        "==========\n"
        "Prompt: 120.5 tokens-per-sec\n"
        "Generation: 45.2 tokens-per-sec\n";
    EXPECT_EQ(parse_mlx_cli_output(mlx_cli_double_sep), "1. Consensus: Growth is 7.2%.");

    const std::string mlx_cli_single_sep =
        "Consensus reached across 4 sources.\n"
        "==========\n"
        "Prompt: 100.0 tokens-per-sec\n";
    EXPECT_EQ(parse_mlx_cli_output(mlx_cli_single_sep), "Consensus reached across 4 sources.");
}

void test_markdown_ui_and_noise_stripping() {
    const std::string wiki_html = R"(
        <html><body><main>
            <p>India reached 299.25 GW capacity<sup class="reference">[24]</sup> and grew 15.04 % overall (15.04% CAGR).</p>
            <div class="navbox">Ignored Navbox Content</div>
        </main></body></html>
    )";
    const ExtractedDocument doc = extract_document_from_html(wiki_html);
    EXPECT_TRUE(doc.text.find("[24]") == std::string::npos);
    EXPECT_TRUE(doc.text.find("Ignored Navbox") == std::string::npos);

    const DocumentPatterns pat = extract_document_patterns(
        "https://en.wikipedia.org/wiki/Energy", "India capacity", doc);
    // "15.04 %" and "15.04%" should deduplicate into a single "15.04%" metric
    std::size_t count_1504 = 0;
    for (const auto& m : pat.metrics) {
        if (m == "15.04%") ++count_1504;
    }
    EXPECT_EQ(count_1504, 1u);
    EXPECT_TRUE(!pat.metric_contexts.empty());

    const std::string md =
        "# Title\n"
        "## Section\n"
        "| # | Source |\n"
        "| --- | --- |\n"
        "| [1] | **Example** `ok` |\n"
        "- Bullet with [1] citation\n";
    const std::string rendered_plain = markdown_ui::render_markdown_terminal(md, false);
    EXPECT_TRUE(rendered_plain.find("┌") != std::string::npos);
    EXPECT_TRUE(rendered_plain.find("* Bullet with [1] citation") != std::string::npos);
    EXPECT_TRUE(rendered_plain.find("**Example**") == std::string::npos);

    const std::string rendered_color = markdown_ui::render_markdown_terminal(md, true);
    EXPECT_TRUE(rendered_color.find("\033[") != std::string::npos);
    EXPECT_TRUE(rendered_color.find("•") != std::string::npos);

    // build_markdown_report hides HTTP 403 / 0-word failures by default (OK ones only)
    ScrapedRecord ok_rec;
    ok_rec.rank = 1;
    ok_rec.search_result = {"Good Page", "https://good.example.com", ""};
    ok_rec.fetch_result.http_status = 200;
    ok_rec.fetch_result.body = "<html>ok</html>";
    ok_rec.document.word_count = 120;
    ok_rec.patterns.domain = "good.example.com";
    ok_rec.patterns.source_category = "web";

    ScrapedRecord err_rec;
    err_rec.rank = 2;
    err_rec.search_result = {"Blocked Page", "https://blocked.example.com", ""};
    err_rec.fetch_result.http_status = 403;
    err_rec.patterns.domain = "blocked.example.com";
    err_rec.patterns.source_category = "news";

    CorpusPatterns cp;
    cp.total_docs = 2;
    cp.fetched_docs = 1;
    cp.unique_docs = 2;
    const std::string ok_only_md = markdown_ui::build_markdown_report(
        "test query", "duckduckgo-html", "mlx-metal-gpu", 1.5, {ok_rec, err_rec}, cp);
    EXPECT_TRUE(ok_only_md.find("Good Page") != std::string::npos);
    EXPECT_TRUE(ok_only_md.find("Blocked Page") == std::string::npos);
    EXPECT_TRUE(ok_only_md.find("HTTP 403") == std::string::npos);
}

void test_logical_pattern_extraction() {
    ExtractedDocument doc;
    doc.title = "Policy & Infrastructure Brief";

    // Test: abbreviations ("Dr.", "U.S."), single-word proper nouns ("Bengaluru", "Parliament"),
    // "X of Y" entities ("Election Commission of India"), prefix currency ("USD 86 billion"),
    // attached units ("500GW"), and content beyond 12,000 tokens.
    std::string text =
        "Dr. Sharma briefed Parliament in Bengaluru on clean grid modernization. "
        "The Election Commission of India reviewed electoral rolls across Karnataka and Maharashtra. "
        "Clean investments reached USD 86 billion toward a 500GW renewable target with U.S. partners. ";

    // Pad > 13,000 filler tokens to ensure we no longer truncate at 12,000 tokens.
    for (int i = 0; i < 4500; ++i) {
        text += "the system operates smoothly under normal conditions. ";
    }
    text += "In 2026, the Reserve Bank of India projected 7.4% GDP growth across Bengaluru startups.";
    doc.text = std::move(text);

    const DocumentPatterns pat = extract_document_patterns(
        "https://economictimes.indiatimes.com/news/policy",
        "Bengaluru GDP growth",
        doc);

    auto has_item = [](const std::vector<std::string>& v, std::string_view target) {
        return std::find(v.begin(), v.end(), target) != v.end();
    };

    // Single-word and "X of Y" entities captured
    EXPECT_TRUE(has_item(pat.entities, "Bengaluru"));
    EXPECT_TRUE(has_item(pat.entities, "Parliament"));
    EXPECT_TRUE(has_item(pat.entities, "Election Commission of India"));
    EXPECT_TRUE(has_item(pat.entities, "Reserve Bank of India"));

    // Prefix currency, attached unit, and tail-of-doc percentage captured
    EXPECT_TRUE(has_item(pat.metrics, "USD 86 billion"));
    EXPECT_TRUE(has_item(pat.metrics, "500 GW"));
    EXPECT_TRUE(has_item(pat.metrics, "7.4%"));
    EXPECT_TRUE(has_item(pat.years, "2026"));

    // Abbreviation-safe sentence splitting + tail-of-doc query salience
    bool found_dr_sharma = false;
    bool found_tail_rbi = false;
    for (const auto& s : pat.key_sentences) {
        if (s.find("Dr. Sharma briefed Parliament") != std::string::npos) found_dr_sharma = true;
        if (s.find("Reserve Bank of India projected 7.4%") != std::string::npos) found_tail_rbi = true;
    }
    EXPECT_TRUE(found_dr_sharma);
    EXPECT_TRUE(found_tail_rbi);
}

} // namespace

int main() {
    test_normalize_url();
    test_parse_search_results();
    test_extract_document();
    test_sentiment_analyzer();
    test_ml_export();
    test_metal_ml_similarity();
    test_rich_html_and_patterns();
    test_llm_response_parser();
    test_markdown_ui_and_noise_stripping();
    test_logical_pattern_extraction();

    if (failures > 0) {
        std::cerr << failures << " test assertion(s) failed.\n";
        return 1;
    }
    std::cout << "All unit tests passed.\n";
    return 0;
}
