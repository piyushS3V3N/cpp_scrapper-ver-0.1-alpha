#include "app/cli_helpers.h"
#include "batch/batch_runner.h"
#include "chain/chain_tracker.h"
#include "common/sha256.h"
#include "impact/impact_engine.h"
#include "intel/intel_engine.h"
#include "intel/pdf_parser.h"
#include "intel/tabular_export.h"
#include "html_parsing/html_parsing.h"
#include "common/json_mini.h"
#include "llm_backend/llm_backend.h"
#include "metal_batch/metal_batch.h"
#include "ui/markdown_ui.h"
#include "metal_ml/metal_ml.h"
#include "common/ml_export.h"
#include "pattern_analysis/pattern_analysis.h"
#include "prefilter/section_prefilter.h"
#include "provenance/provenance.h"
#include "sentiment_analysis/sentiment_analysis.h"
#include "web_scraping/web_scraping.h"

#include <gtest/gtest.h>

#if CSCRAPE_HAS_ZLIB
#include <zlib.h>
#endif

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

namespace {

class TempFileGuard {
public:
    explicit TempFileGuard(std::filesystem::path p) : path_(std::move(p)) {}
    ~TempFileGuard() {
        std::error_code ec;
        std::filesystem::remove(path_, ec);
    }
    const std::filesystem::path& path() const noexcept { return path_; }

private:
    std::filesystem::path path_;
};

TEST(HtmlParsingTest, NormalizesRedirectAndMissingSchemeUrls) {
    EXPECT_EQ(
        normalize_result_url("//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fa%3Fb%3D1&rut=xyz"),
        "https://example.com/a?b=1");
    EXPECT_EQ(normalize_result_url("  example.org/news "), "https://example.org/news");
    EXPECT_EQ(normalize_result_url("//cdn.example.org/page"), "https://cdn.example.org/page");
    EXPECT_EQ(normalize_result_url("http://legacy.example.org/doc"), "http://legacy.example.org/doc");
    EXPECT_EQ(normalize_result_url("   "), "");
    // Malformed percent-encoding should pass through safely without crashing
    EXPECT_EQ(
        normalize_result_url("https://duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2F%ZZ%2"),
        "https://example.com/%ZZ%2");
    // Disallowed schemes, fragments, relative paths, and DuckDuckGo ads must be rejected
    EXPECT_EQ(normalize_result_url("javascript:void(0)"), "");
    EXPECT_EQ(normalize_result_url("mailto:user@example.com"), "");
    EXPECT_EQ(normalize_result_url("#top"), "");
    EXPECT_EQ(normalize_result_url("/about"), "");
    EXPECT_EQ(normalize_result_url("//duckduckgo.com/y.js?ad_domain=ads.example"), "");
    // 'uddg=' inside a path (not a query parameter) must not hijack the URL
    EXPECT_EQ(normalize_result_url("https://example.com/path/uddg=123"), "https://example.com/path/uddg=123");
}

TEST(HtmlParsingTest, ParsesDuckDuckGoHtmlLiteAndRss) {
    const std::string html = R"(
        <html><body>
            <div class="result results_links result--ad">
                <div class="result__body">
                    <a class="result__a" href="//duckduckgo.com/y.js?ad_domain=ad.example">Sponsored Ad</a>
                </div>
            </div>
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
    ASSERT_EQ(results.size(), 2u);
    EXPECT_EQ(results[0].title, "OpenAI Research");
    EXPECT_EQ(results[0].url, "https://openai.com/research");
    EXPECT_EQ(results[0].snippet, "Latest AI research papers.");
    EXPECT_EQ(results[1].title, "Apple MLX");
    EXPECT_EQ(results[1].url, "https://apple.com/mlx");

    // Malformed / missing URL nodes must not crash
    const auto broken = parse_search_results(R"(<a class="result__a">Orphan Title</a>)");
    EXPECT_TRUE(broken.empty());
    EXPECT_TRUE(parse_search_results("").empty());

    // DuckDuckGo Lite layout
    const std::string lite_html = R"(
        <table><tr>
            <td><a class="result-link" href="https://example.org/lite">Lite Result</a></td>
            <td class="result-snippet">Clean snippet text.</td>
        </tr></table>
    )";
    const auto lite_res = parse_search_results(lite_html);
    ASSERT_EQ(lite_res.size(), 1u);
    EXPECT_EQ(lite_res[0].title, "Lite Result");
    EXPECT_EQ(lite_res[0].url, "https://example.org/lite");
    EXPECT_EQ(lite_res[0].snippet, "Clean snippet text.");

    // RSS search fallback layout (also ensures items without link/title are skipped)
    const std::string rss_xml = R"(<?xml version="1.0" encoding="utf-8"?>
        <rss version="2.0"><channel>
            <item>
                <title>RSS Item One</title>
                <link>https://example.org/rss-1</link>
                <description>RSS description body.</description>
            </item>
            <item>
                <title>Missing Link Item</title>
                <description>Should be skipped.</description>
            </item>
        </channel></rss>
    )";
    const auto rss_res = parse_rss_search_results(rss_xml);
    ASSERT_EQ(rss_res.size(), 1u);
    EXPECT_EQ(rss_res[0].title, "RSS Item One");
    EXPECT_EQ(rss_res[0].url, "https://example.org/rss-1");
    EXPECT_EQ(rss_res[0].snippet, "RSS description body.");
    EXPECT_TRUE(parse_rss_search_results("").empty());
}

TEST(HtmlParsingTest, ExtractsDocumentTextMetadataAndFallbackTitle) {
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
                <aside>Sidebar Noise</aside>
                <iframe src="https://ads.example.com">Iframe Fallback Noise</iframe>
                <div hidden>Hidden Attribute Noise</div>
                <div aria-hidden="true">Hidden Screenreader Noise</div>
                <p>Café — fast GPU inference!</p>
            </body>
        </html>
    )";

    const ExtractedDocument doc = extract_document_from_html(html);
    EXPECT_EQ(doc.title, "Apple Metal Guide");
    EXPECT_NE(doc.text.find("Hello World"), std::string::npos);
    EXPECT_EQ(doc.text.find("ignore me"), std::string::npos);
    EXPECT_EQ(doc.text.find("color: red"), std::string::npos);
    EXPECT_EQ(doc.text.find("No JS"), std::string::npos);
    EXPECT_EQ(doc.text.find("Sidebar Noise"), std::string::npos);
    EXPECT_EQ(doc.text.find("Iframe Fallback Noise"), std::string::npos);
    EXPECT_EQ(doc.text.find("Hidden Attribute Noise"), std::string::npos);
    EXPECT_EQ(doc.text.find("Hidden Screenreader Noise"), std::string::npos);
    EXPECT_NE(doc.text.find("Café"), std::string::npos);
    EXPECT_GE(doc.word_count, 6u);

    const ExtractedDocument og_doc = extract_document_from_html(R"(
        <html>
            <head><meta property="og:title" content="OG Fallback Title"></head>
            <body><h1>Heading Title</h1><p>Body text.</p></body>
        </html>
    )");
    EXPECT_EQ(og_doc.title, "OG Fallback Title");

    const ExtractedDocument h1_doc = extract_document_from_html(R"(
        <html><body><h1>H1 Fallback Title</h1><p>Body text.</p></body></html>
    )");
    EXPECT_EQ(h1_doc.title, "H1 Fallback Title");

    const ExtractedDocument empty_doc = extract_document_from_html("");
    EXPECT_EQ(empty_doc.word_count, 0u);
    EXPECT_TRUE(empty_doc.text.empty());

    // Declared ISO-8859-1 charset and undeclared Latin-1 bytes should decode cleanly to UTF-8.
    const ExtractedDocument meta_latin1 = extract_document_from_html(
        "<html><head><meta charset=\"iso-8859-1\"></head><body><p>Caf\xE9</p></body></html>");
    EXPECT_NE(meta_latin1.text.find("Café"), std::string::npos);

    const ExtractedDocument raw_latin1 = extract_document_from_html(
        "<html><body><p>Caf\xE9</p></body></html>");
    EXPECT_NE(raw_latin1.text.find("Café"), std::string::npos);
}

TEST(SentimentAnalysisTest, ScoresPositiveNegativeAndNeutralText) {
    std::istringstream lexicon_data(
        "excellent\t3.2\t0.5\t[3,3]\n"
        "good\t1.9\t0.4\t[2,2]\n"
        "okay\t0.0\t0.1\t[0,0]\n"
        "terrible\t-2.5\t0.6\t[-3,-2]\n"
        "bad\t-1.0\t0.2\t[-1,-1]\n");

    const auto analyzer = SentimentAnalyzer::from_stream(lexicon_data);
    ASSERT_TRUE(analyzer.has_value());
    EXPECT_EQ(analyzer->vocab_size(), 5u);
    EXPECT_FALSE(analyzer->empty());

    const auto pos = analyzer->analyze("EXCELLENT, good work!");
    ASSERT_TRUE(pos.has_value());
    EXPECT_EQ(pos->matched_tokens, 2u);
    EXPECT_EQ(pos->total_tokens, 3u);
    EXPECT_EQ(pos->label, "positive");
    EXPECT_GT(pos->compound, 0.5);

    // Explicitly verify a -1.0 mean score is valid negative, NOT confused with failure
    const auto neg = analyzer->analyze("bad");
    ASSERT_TRUE(neg.has_value());
    EXPECT_NEAR(neg->mean_score, -1.0, 1e-6);
    EXPECT_EQ(neg->label, "negative");

    const auto neu = analyzer->analyze("okay");
    ASSERT_TRUE(neu.has_value());
    EXPECT_NEAR(neu->compound, 0.0, 1e-6);
    EXPECT_EQ(neu->label, "neutral");

    // Unmatched or empty text must return std::nullopt
    EXPECT_FALSE(analyzer->analyze("unknown words only").has_value());
    EXPECT_FALSE(analyzer->analyze("").has_value());

    std::istringstream empty_lexicon("");
    EXPECT_FALSE(SentimentAnalyzer::from_stream(empty_lexicon).has_value());
}

TEST(SentimentAnalysisTest, HandlesNegationHyphensAndClauseBoundaries) {
    std::istringstream lexicon_data(
        "good\t2.0\t0.4\t[2,2]\n"
        "bad\t-2.0\t0.4\t[-2,-2]\n"
        "well-being\t1.8\t0.3\t[2,2]\n"
        "excellent\t3.0\t0.5\t[3,3]\n");

    const auto analyzer = SentimentAnalyzer::from_stream(lexicon_data);
    ASSERT_TRUE(analyzer.has_value());

    const auto neg_good = analyzer->analyze("This is not good");
    ASSERT_TRUE(neg_good.has_value());
    EXPECT_LT(neg_good->mean_score, 0.0);
    EXPECT_EQ(neg_good->label, "negative");

    const auto neg_bad = analyzer->analyze("not bad at all");
    ASSERT_TRUE(neg_bad.has_value());
    EXPECT_GT(neg_bad->mean_score, 0.0);
    EXPECT_EQ(neg_bad->label, "positive");

    // Clause break ("but") must reset negation before "excellent"
    const auto clause = analyzer->analyze("not good, but excellent");
    ASSERT_TRUE(clause.has_value());
    EXPECT_GT(clause->mean_score, 0.5);

    // Preserves hyphenated lexicon terms
    const auto hyphen = analyzer->analyze("Focus on well-being");
    ASSERT_TRUE(hyphen.has_value());
    EXPECT_EQ(hyphen->matched_tokens, 1u);
    EXPECT_EQ(hyphen->label, "positive");
}

TEST(SentimentAnalysisTest, LoadsFromFileAndLocalCache) {
    const std::filesystem::path tmp_path =
        std::filesystem::temp_directory_path() / "cscrape_gtest_vader_cache.txt";
    TempFileGuard guard(tmp_path);

    EXPECT_FALSE(SentimentAnalyzer::from_file(tmp_path).has_value());

    {
        std::ofstream out(tmp_path, std::ios::trunc);
        ASSERT_TRUE(out.is_open());
        out << "growth\t2.1\t0.3\t[2,2]\n"
            << "crisis\t-2.4\t0.5\t[-3,-2]\n";
    }

    const auto from_disk = SentimentAnalyzer::from_file(tmp_path);
    ASSERT_TRUE(from_disk.has_value());
    EXPECT_EQ(from_disk->vocab_size(), 2u);

    // Non-empty local cache must satisfy load_or_fetch without hitting network
    const auto from_cache = SentimentAnalyzer::load_or_fetch(
        tmp_path, "http://127.0.0.1:1/unreachable-lexicon.txt");
    ASSERT_TRUE(from_cache.has_value());
    const auto res = from_cache->analyze("Strong growth");
    ASSERT_TRUE(res.has_value());
    EXPECT_EQ(res->label, "positive");
}

TEST(MlExportTest, EscapesJsonAndSerializesRecordsAndCorpusSummary) {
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
    EXPECT_EQ(line_null.find('\n'), std::string::npos);
    EXPECT_NE(line_null.find("\"sentiment\":null"), std::string::npos);
    EXPECT_NE(line_null.find("\"title\":\"Page \\\"Title\\\"\""), std::string::npos);

    rec.sentiment = SentimentResult{1.5, 0.45, 2, 5, "positive"};
    rec.ml_backend = "mlx-metal-gpu";
    rec.semantic = metal_ml::DocumentSemanticMetrics{0.75, 0.12, false, 0};
    const std::string line_sent = serialize_record_jsonl(rec);
    EXPECT_NE(line_sent.find("\"label\":\"positive\""), std::string::npos);
    EXPECT_NE(line_sent.find("\"ml_metrics\":{\"backend\":\"mlx-metal-gpu\""), std::string::npos);

    CorpusPatterns corpus;
    corpus.total_docs = 2;
    corpus.fetched_docs = 2;
    corpus.unique_docs = 2;
    corpus.consensus_stance = "predominantly positive";
    corpus.has_sentiment = true;
    corpus.avg_sentiment = 0.42;
    corpus.min_sentiment = 0.20;
    corpus.max_sentiment = 0.64;
    corpus.sentiment_stddev = 0.22;
    corpus.top_entities.push_back(RecurringSignal{"India", 2, 5});
    corpus.notable_metrics.push_back("7.2%");
    corpus.source_breakdown.push_back(CategorySummary{"statistics", 2, 0.42, true});

    LlmSynthesisResult llm;
    llm.ok = true;
    llm.provider_used = "mlx-server";
    llm.model = "Qwen2.5-3B";
    llm.elapsed_ms = 123.4;
    llm.content = "Consensus summary.";

    const std::string summary_json = serialize_corpus_summary_json("apple mlx", corpus, &llm);
    EXPECT_NE(summary_json.find("\"type\":\"corpus_summary\""), std::string::npos);
    EXPECT_NE(summary_json.find("\"sentiment_stats\":{"), std::string::npos);
    EXPECT_NE(summary_json.find("\"llm_synthesis\":{"), std::string::npos);
    EXPECT_NE(summary_json.find("\"content\":\"Consensus summary.\""), std::string::npos);
}

TEST(MetalMlTest, ReportsDeviceInfoAndScoresRelevanceAndDuplicates) {
    const auto info = metal_ml::get_device_info();
#if CSCRAPE_HAS_MLX
    EXPECT_TRUE(info.mlx_enabled);
#else
    EXPECT_FALSE(info.mlx_enabled);
#endif

    const std::vector<std::string> docs = {
        "Apple MLX framework accelerates machine learning models on Apple Silicon Metal GPU.",
        "Apple MLX framework accelerates machine learning models on Apple Silicon Metal GPU.",
        "India population statistics census demographic density urban growth rate forecast.",
        "Ancient Maurya Gupta empire architecture dynasties trade routes bronze sculptures."
    };

    const auto res = metal_ml::analyze_relevance_and_duplicates("apple metal gpu mlx", docs, 0.85);
    ASSERT_EQ(res.metrics.size(), 4u);
    EXPECT_GT(res.metrics[0].query_relevance, res.metrics[2].query_relevance);
    EXPECT_FALSE(res.metrics[0].is_near_duplicate);
    EXPECT_TRUE(res.metrics[1].is_near_duplicate);
    EXPECT_EQ(res.metrics[1].duplicate_of_rank, 1u);
    EXPECT_GT(res.metrics[1].max_peer_similarity, 0.99);
    EXPECT_FALSE(res.metrics[2].is_near_duplicate);
    EXPECT_FALSE(res.metrics[3].is_near_duplicate);
    EXPECT_LT(res.metrics[3].max_peer_similarity, 0.5);
}

TEST(MetalMlTest, HandlesEmptyInputsAndZeroDimensionSafely) {
    const auto empty_docs = metal_ml::analyze_relevance_and_duplicates("query", {}, 0.85);
    EXPECT_TRUE(empty_docs.metrics.empty());

    const auto zero_dim = metal_ml::analyze_relevance_and_duplicates("query", {"hello world"}, 0.85, 0);
    EXPECT_TRUE(zero_dim.metrics.empty());

    const auto blank_docs = metal_ml::analyze_relevance_and_duplicates("", {"", "   "}, 0.85);
    ASSERT_EQ(blank_docs.metrics.size(), 2u);
    EXPECT_FALSE(blank_docs.metrics[0].is_near_duplicate);
}

TEST(PatternAnalysisTest, ExtractsRichMetadataAndSynthesizesCorpus) {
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
    ASSERT_EQ(doc.headings.size(), 1u);
    EXPECT_EQ(doc.headings[0], "India Economic Outlook");
    EXPECT_EQ(doc.json_ld_blocks.size(), 1u);
    EXPECT_EQ(doc.outbound_links, 2u);
    EXPECT_EQ(doc.text.find("Navigation Menu Ignored"), std::string::npos);
    EXPECT_EQ(doc.text.find("Ignored Footer"), std::string::npos);
    EXPECT_NE(doc.text.find("Unified Payments Interface"), std::string::npos);

    const DocumentPatterns pat = extract_document_patterns(
        "https://www.worldometers.info/india-outlook", "India GDP growth", doc);
    EXPECT_EQ(pat.domain, "worldometers.info");
    EXPECT_EQ(pat.source_category, "statistics");
    ASSERT_EQ(pat.schema_types.size(), 1u);
    EXPECT_EQ(pat.schema_types[0], "NewsArticle");
    EXPECT_FALSE(pat.entities.empty());
    EXPECT_FALSE(pat.metrics.empty());
    ASSERT_FALSE(pat.years.empty());
    EXPECT_EQ(pat.years[0], "2025");
    EXPECT_FALSE(pat.key_sentences.empty());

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
    EXPECT_FALSE(corpus.top_entities.empty());

    CorpusDocumentInput ci3{"https://blocked.example.com/news", ExtractedDocument{}, pat2, std::nullopt, false, false, "HTTP 403"};
    const std::string prompt = build_corpus_synthesis_prompt("India GDP growth", {ci1, ci2, ci3}, corpus);
    EXPECT_NE(prompt.find("India GDP growth"), std::string::npos);
    EXPECT_NE(prompt.find("worldometers.info"), std::string::npos);
    EXPECT_NE(prompt.find("Reference date (UTC):"), std::string::npos);
    EXPECT_NE(prompt.find("STRICT GROUNDING RULES:"), std::string::npos);
    EXPECT_NE(prompt.find("### Perspectives & Framing"), std::string::npos);
    EXPECT_EQ(prompt.find("blocked.example.com"), std::string::npos);
}

TEST(PatternAnalysisTest, DeduplicatesMetricsAndExtractsLogicalEntities) {
    const std::string wiki_html = R"(
        <html><body><main>
            <p>India reached 299.25 GW capacity<sup class="reference">[24]</sup> and grew 15.04 % overall (15.04% CAGR).</p>
            <div class="navbox">Ignored Navbox Content</div>
        </main></body></html>
    )";
    const ExtractedDocument wiki_doc = extract_document_from_html(wiki_html);
    EXPECT_EQ(wiki_doc.text.find("[24]"), std::string::npos);
    EXPECT_EQ(wiki_doc.text.find("Ignored Navbox"), std::string::npos);

    const DocumentPatterns wiki_pat = extract_document_patterns(
        "https://en.wikipedia.org/wiki/Energy", "India capacity", wiki_doc);
    const std::size_t count_1504 = static_cast<std::size_t>(std::count_if(
        wiki_pat.metrics.begin(), wiki_pat.metrics.end(),
        [](const std::string& m) { return m == "15.04%"; }));
    EXPECT_EQ(count_1504, 1u);
    EXPECT_FALSE(wiki_pat.metric_contexts.empty());

    ExtractedDocument doc;
    doc.title = "Policy & Infrastructure Brief";
    std::string text =
        "Dr. Sharma briefed Parliament in Bengaluru on clean grid modernization. "
        "The Election Commission of India reviewed electoral rolls across Karnataka and Maharashtra. "
        "Clean investments reached USD 86 billion toward a 500GW renewable target with U.S. partners. ";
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

    EXPECT_TRUE(has_item(pat.entities, "Bengaluru"));
    EXPECT_TRUE(has_item(pat.entities, "Parliament"));
    EXPECT_TRUE(has_item(pat.entities, "Election Commission of India"));
    EXPECT_TRUE(has_item(pat.entities, "Reserve Bank of India"));
    EXPECT_TRUE(has_item(pat.metrics, "USD 86 billion"));
    EXPECT_TRUE(has_item(pat.metrics, "500 GW"));
    EXPECT_TRUE(has_item(pat.metrics, "7.4%"));
    EXPECT_TRUE(has_item(pat.years, "2026"));

    bool found_dr_sharma = false;
    bool found_tail_rbi = false;
    for (const auto& s : pat.key_sentences) {
        if (s.find("Dr. Sharma briefed Parliament") != std::string::npos) found_dr_sharma = true;
        if (s.find("Reserve Bank of India projected 7.4%") != std::string::npos) found_tail_rbi = true;
    }
    EXPECT_TRUE(found_dr_sharma);
    EXPECT_TRUE(found_tail_rbi);
}

TEST(PatternAnalysisTest, SynthesizesPolarizedAndUnavailableStances) {
    const CorpusPatterns empty_corpus = synthesize_corpus_patterns({});
    EXPECT_EQ(empty_corpus.total_docs, 0u);
    EXPECT_FALSE(empty_corpus.has_sentiment);
    EXPECT_EQ(empty_corpus.consensus_stance, "unavailable");

    CorpusDocumentInput pos_doc;
    pos_doc.url = "https://a.example.com";
    pos_doc.fetch_ok = true;
    pos_doc.sentiment_compound = 0.70;
    pos_doc.patterns.source_category = "news";

    CorpusDocumentInput neg_doc;
    neg_doc.url = "https://b.example.com";
    neg_doc.fetch_ok = true;
    neg_doc.is_near_duplicate = true;
    neg_doc.sentiment_compound = -0.70;
    neg_doc.patterns.source_category = "blog";

    const CorpusPatterns polarized = synthesize_corpus_patterns({pos_doc, neg_doc});
    EXPECT_TRUE(polarized.has_sentiment);
    EXPECT_EQ(polarized.total_docs, 2u);
    EXPECT_EQ(polarized.unique_docs, 1u);
    EXPECT_EQ(polarized.consensus_stance, "mixed / polarized");
}

TEST(LlmBackendTest, ParsesOllamaOpenAiAndMlxCliResponses) {
    const std::string ollama_json =
        R"({"model":"llama3.2","message":{"role":"assistant","content":"1. Consensus:\n- Growth is \"strong\" (7.2%)."},"done":true})";
    const std::string parsed_ollama = extract_llm_response_text(ollama_json);
    EXPECT_NE(parsed_ollama.find("1. Consensus:\n- Growth is \"strong\""), std::string::npos);

    const std::string openai_json =
        R"({"id":"chatcmpl-1","choices":[{"index":0,"message":{"role":"assistant","content":"Summary line\u0021"}}]})";
    EXPECT_EQ(extract_llm_response_text(openai_json), "Summary line!");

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

    // Malformed / empty inputs must fail cleanly without out-of-bounds access
    EXPECT_TRUE(extract_llm_response_text("").empty());
    EXPECT_TRUE(extract_llm_response_text("{broken json").empty());
    EXPECT_EQ(parse_mlx_cli_output(""), "");
}

TEST(MarkdownUiTest, RendersPlainAndColoredMarkdownAndBuildsReport) {
    const std::string md =
        "# Title\n"
        "## Section\n"
        "| # | Source |\n"
        "| --- | --- |\n"
        "| [1] | **Example** `ok` |\n"
        "- Bullet with [1] citation\n";
    const std::string rendered_plain = markdown_ui::render_markdown_terminal(md, false);
    EXPECT_NE(rendered_plain.find("┌"), std::string::npos);
    EXPECT_NE(rendered_plain.find("* Bullet with [1] citation"), std::string::npos);
    EXPECT_EQ(rendered_plain.find("**Example**"), std::string::npos);

    const std::string rendered_color = markdown_ui::render_markdown_terminal(md, true);
    EXPECT_NE(rendered_color.find("\033["), std::string::npos);
    EXPECT_NE(rendered_color.find("•"), std::string::npos);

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
    EXPECT_NE(ok_only_md.find("Good Page"), std::string::npos);
    EXPECT_EQ(ok_only_md.find("Blocked Page"), std::string::npos);
    EXPECT_EQ(ok_only_md.find("HTTP 403"), std::string::npos);

    const std::string all_verbose_md = markdown_ui::build_markdown_report(
        "test query", "duckduckgo-html", "mlx-metal-gpu", 1.5, {ok_rec, err_rec}, cp, nullptr, true, true);
    EXPECT_NE(all_verbose_md.find("Blocked Page"), std::string::npos);
    EXPECT_NE(all_verbose_md.find("HTTP 403"), std::string::npos);
    EXPECT_NE(all_verbose_md.find("mlx-metal-gpu"), std::string::npos);

    const std::string code_md = "```cpp\n- not a bullet\n**not bold**\n```\n";
    const std::string rendered_code = markdown_ui::render_markdown_terminal(code_md, false);
    EXPECT_NE(rendered_code.find("  - not a bullet"), std::string::npos);
    EXPECT_NE(rendered_code.find("  **not bold**"), std::string::npos);
}

TEST(JsonMiniTest, ParsesNestedObjectsArraysAndSurrogatePairs) {
    const auto parsed = json_mini::parse(
        R"({"ok":true,"count":3,"items":["a",null],"emoji":"\uD83D\uDE80"})");
    ASSERT_TRUE(parsed.has_value());
    ASSERT_NE(parsed->get("emoji"), nullptr);
    ASSERT_NE(parsed->get("emoji")->as_string(), nullptr);
    EXPECT_EQ(*parsed->get("emoji")->as_string(), "\xF0\x9F\x9A\x80");
    EXPECT_FALSE(json_mini::parse("{unclosed").has_value());
    EXPECT_FALSE(json_mini::parse("{\"a\":1} trailing").has_value());
}

TEST(PatternAnalysisTest, ExtractsJsonLdArraysNegativeMetricsAndPossessives) {
    ExtractedDocument doc;
    doc.json_ld_blocks.push_back(
        R"({"@graph":[{"@type":["NewsArticle","AnalysisNewsArticle"]},{"@type":"Organization"}]})");
    doc.text =
        "Overview * India's inflation fell -4.5% in 2025 while Reserve Bank officials stabilized rates. "
        "Markets welcomed India policy continuity and Reserve Bank guidance across major sectors.";

    const DocumentPatterns pat = extract_document_patterns(
        "https://www.reuters.com/world/india", "India inflation", doc);
    EXPECT_EQ(pat.source_category, "news");
    ASSERT_EQ(pat.schema_types.size(), 3u);
    EXPECT_EQ(pat.schema_types[0], "NewsArticle");
    EXPECT_EQ(pat.schema_types[1], "AnalysisNewsArticle");
    EXPECT_EQ(pat.schema_types[2], "Organization");

    EXPECT_NE(std::find(pat.metrics.begin(), pat.metrics.end(), "-4.5%"), pat.metrics.end());
    EXPECT_NE(std::find(pat.entities.begin(), pat.entities.end(), "India"), pat.entities.end());
    EXPECT_EQ(std::find(pat.entities.begin(), pat.entities.end(), "India's"), pat.entities.end());
    ASSERT_FALSE(pat.key_sentences.empty());
    EXPECT_EQ(pat.key_sentences[0].rfind("Overview *", 0), std::string::npos);
}

TEST(LlmBackendTest, IgnoresEmbeddedContentStringsAndDecodesSurrogates) {
    const std::string nested_openai =
        R"({"id":"1","prompt":"ignored \"content\":\"wrong\"","choices":[{"index":0,"message":{"role":"assistant","reasoning":"\"content\":\"nope\"","content":"Real answer \uD83D\uDE80"}}]})";
    EXPECT_EQ(extract_llm_response_text(nested_openai), "Real answer \xF0\x9F\x9A\x80");

    const std::string empty_choice =
        R"({"choices":[{"index":0,"message":{"role":"assistant","content":null}}]})";
    EXPECT_TRUE(extract_llm_response_text(empty_choice).empty());
}

TEST(WebScrapingTest, HandlesEmptyInputsSafelyWithoutNetwork) {
    EXPECT_EQ(url_encode(""), "");
    EXPECT_EQ(url_encode("hello world"), "hello%20world");
    const SearchResponse blank = gather_search_results("   ", 5);
    EXPECT_TRUE(blank.results.empty());
    EXPECT_FALSE(blank.diagnostics.empty());
}

TEST(HtmlParsingTest, ExtractsNestedHtmlTablesCleanly) {
    const std::string html = R"(
        <html><body><main>
            <table>
                <caption>NAIC Mortality Adjustment Summary</caption>
                <tr><th>Line</th><th>Impact</th></tr>
                <tr>
                    <td>Term Life</td>
                    <td>
                        <table>
                            <tr><td>Age 30-45</td><td>-2.5%</td></tr>
                        </table>
                    </td>
                </tr>
            </table>
        </main></body></html>
    )";
    const ExtractedDocument doc = extract_document_from_html(html);
    ASSERT_EQ(doc.tables.size(), 2u);
    EXPECT_EQ(doc.tables[0].caption, "NAIC Mortality Adjustment Summary");
    ASSERT_EQ(doc.tables[0].rows.size(), 2u);
    EXPECT_EQ(doc.tables[0].rows[0][0], "Line");
    EXPECT_EQ(doc.tables[1].rows[0][0], "Age 30-45");
    EXPECT_EQ(doc.tables[1].rows[0][1], "-2.5%");
}

TEST(PdfParserTest, ExtractsUncompressedAndFlateCompressedPdfText) {
    const std::string content_stream =
        "BT\n"
        "/F1 12 Tf\n"
        "72 720 Td\n"
        "(NAIC Valuation Manual VM-20) Tj\n"
        "0 -18 Td\n"
        "[(Mortality) -250 (improvement) -250 (rate:) -250 (1.25%)] TJ\n"
        "ET\n";

    const std::string raw_pdf =
        "%PDF-1.4\n"
        "1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n"
        "2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n"
        "3 0 obj << /Type /Page /Parent 2 0 R /Contents 4 0 R >> endobj\n"
        "4 0 obj << /Length " + std::to_string(content_stream.size()) + " >>\n"
        "stream\n" + content_stream + "endstream\nendobj\n"
        "5 0 obj << /Title (NAIC Life Reserve Circular) /CreationDate (D:20260401120000Z) >> endobj\n"
        "%%EOF\n";

    intel::PdfExtractionInfo info;
    const ExtractedDocument doc = intel::extract_document_from_pdf(raw_pdf, &info);
    EXPECT_TRUE(info.is_pdf);
    EXPECT_EQ(info.page_count, 1u);
    EXPECT_EQ(doc.title, "NAIC Life Reserve Circular");
    EXPECT_EQ(doc.published_at, "2026-04-01");
    EXPECT_NE(doc.text.find("NAIC Valuation Manual VM-20"), std::string::npos);
    EXPECT_NE(doc.text.find("Mortality improvement rate: 1.25%"), std::string::npos);

#if CSCRAPE_HAS_ZLIB
    uLongf comp_bound = compressBound(static_cast<uLong>(content_stream.size()));
    std::string compressed(comp_bound, '\0');
    ASSERT_EQ(
        compress2(
            reinterpret_cast<Bytef*>(compressed.data()),
            &comp_bound,
            reinterpret_cast<const Bytef*>(content_stream.data()),
            static_cast<uLong>(content_stream.size()),
            Z_DEFAULT_COMPRESSION),
        Z_OK);
    compressed.resize(comp_bound);

    const std::string flate_pdf =
        "%PDF-1.4\n"
        "1 0 obj << /Type /Page >> endobj\n"
        "2 0 obj << /Filter /FlateDecode /Length " + std::to_string(compressed.size()) + " >>\n"
        "stream\n" + compressed + "\nendstream\nendobj\n%%EOF\n";

    intel::PdfExtractionInfo flate_info;
    const ExtractedDocument flate_doc = intel::extract_document_from_pdf(flate_pdf, &flate_info);
    EXPECT_EQ(flate_info.streams_decompressed, 1u);
    EXPECT_NE(flate_doc.text.find("Mortality improvement rate: 1.25%"), std::string::npos);
#endif

    const std::filesystem::path pdf_path =
        std::filesystem::temp_directory_path() / "cscrape_gtest_filing.pdf";
    TempFileGuard pdf_guard(pdf_path);
    {
        std::ofstream pdf_ofs(pdf_path, std::ios::binary | std::ios::trunc);
        pdf_ofs.write(raw_pdf.data(), static_cast<std::streamsize>(raw_pdf.size()));
    }
    const ExtractedDocument file_doc = intel::extract_document_from_pdf_file(pdf_path);
    EXPECT_NE(file_doc.text.find("NAIC Valuation Manual VM-20"), std::string::npos);
}

TEST(IntelEngineTest, PrefiltersHighVolumeDocsVerifiesQuotesAndDetectsDiffs) {
    ExtractedDocument doc1;
    doc1.title = "IRDAI Solvency Circular 2026";
    doc1.published_at = "2026-03-15";
    for (int i = 0; i < 40; ++i) {
        doc1.text += "Routine administrative filing governance notice regarding document submission schedules. ";
    }
    doc1.text += "Effective 2026-04-01, IRDAI revised minimum solvency margin for Life insurers by +50 bps to 150%. ";

    DocumentPatterns pat1 = extract_document_patterns(
        "https://irdai.gov.in/circular-2026", "solvency margin", doc1);
    CorpusDocumentInput ci1{"https://irdai.gov.in/circular-2026", doc1, pat1, 0.1, false, true, {}};

    intel::PrefilterStats stats;
    const auto chunks = intel::prefilter_intel_chunks(
        {ci1}, {"solvency|150%"}, 3, 400, &stats);
    ASSERT_FALSE(chunks.empty());
    EXPECT_GT(stats.reduction_pct, 30.0);
    EXPECT_NE(chunks[0].text.find("150%"), std::string::npos);

    const std::string prompt = intel::build_intel_extraction_prompt("solvency", chunks, {});
    EXPECT_NE(prompt.find("verbatim_quote"), std::string::npos);
    EXPECT_NE(prompt.find("https://irdai.gov.in/circular-2026"), std::string::npos);

    const std::string llm_json = R"({
        "findings": [
            {
                "key_date": "2026-04-01",
                "issuer": "IRDAI",
                "domain": "Life / Mortality",
                "topic": "Capital / Reserves",
                "quantitative_impact": "+50 bps to 150%",
                "change_status": "UPDATED",
                "verbatim_quote": "IRDAI revised minimum solvency margin for Life insurers by +50 bps to 150%.",
                "source_title": "Wrong Title From Model",
                "publication_date": "1999-01-01",
                "source_url": "https://irdai.gov.in/circular-2026"
            },
            {
                "key_date": "2026-04-01",
                "issuer": "IRDAI",
                "domain": "Life / Mortality",
                "topic": "Mortality",
                "quantitative_impact": "99% hallucinated",
                "change_status": "NEW",
                "verbatim_quote": "This sentence does not exist anywhere in the filing.",
                "source_title": "Fake",
                "publication_date": "2026-01-01",
                "source_url": "https://irdai.gov.in/circular-2026"
            }
        ],
        "change_alerts": []
    })";

    std::vector<intel::ExtractedFinding> parsed_findings;
    std::vector<intel::ChangeAlert> parsed_alerts;
    ASSERT_TRUE(intel::parse_and_verify_intel_json(
        llm_json, {ci1}, parsed_findings, parsed_alerts));
    ASSERT_EQ(parsed_findings.size(), 2u);
    EXPECT_TRUE(parsed_findings[0].quote_verified);
    EXPECT_EQ(parsed_findings[0].source_title, "IRDAI Solvency Circular 2026");
    EXPECT_EQ(parsed_findings[0].publication_date, "2026-03-15");
    EXPECT_FALSE(parsed_findings[1].quote_verified);

    ExtractedDocument doc1_q1 = doc1;
    doc1_q1.text = "Effective 2026-01-01, IRDAI set minimum solvency margin for Life insurers at 145%.";
    DocumentPatterns pat1_q1 = extract_document_patterns(
        "https://irdai.gov.in/circular-2026", "solvency margin", doc1_q1);
    CorpusDocumentInput ci1_q1{"https://irdai.gov.in/circular-2026", doc1_q1, pat1_q1, 0.0, false, true, {}};

    const std::filesystem::path snap_path =
        std::filesystem::temp_directory_path() / "cscrape_gtest_snapshot.json";
    TempFileGuard snap_guard(snap_path);

    const auto q1_snap = intel::build_corpus_snapshot("solvency", "2026-01-01T00:00:00Z", {ci1_q1});
    ASSERT_TRUE(intel::save_snapshot_json(q1_snap, snap_path));
    const auto loaded_snap = intel::load_snapshot_json(snap_path);
    ASSERT_TRUE(loaded_snap.has_value());

    const auto q2_snap = intel::build_corpus_snapshot("solvency", "2026-04-01T00:00:00Z", {ci1});
    const auto diffs = intel::compute_corpus_diffs(*loaded_snap, q2_snap);
    ASSERT_EQ(diffs.size(), 1u);
    EXPECT_EQ(diffs[0].status, "UPDATED");

    std::vector<intel::ExtractedFinding> det_findings;
    std::vector<intel::ChangeAlert> det_alerts;
    intel::extract_deterministic_intel_findings(
        {ci1}, chunks, diffs, det_findings, det_alerts);
    EXPECT_FALSE(det_findings.empty());
    ASSERT_EQ(det_alerts.size(), 1u);
    EXPECT_EQ(det_alerts[0].severity, "HIGH");
    EXPECT_TRUE(det_alerts[0].quote_verified);
}

TEST(TabularExportTest, WritesValidCsvAndMultiSheetXlsxWorkbook) {
    intel::IntelReport report;
    report.prefilter.total_input_bytes = 5000;
    report.prefilter.selected_bytes = 900;
    report.prefilter.total_chunks = 10;
    report.prefilter.selected_chunks = 2;
    report.prefilter.reduction_pct = 82.0;

    intel::ExtractedFinding f;
    f.key_date = "2026-04-01";
    f.issuer = "NAIC";
    f.domain = "Life / Mortality";
    f.topic = "Mortality Improvement";
    f.quantitative_impact = "-1.25% improvement";
    f.change_status = "UPDATED";
    f.quote_verified = true;
    f.verbatim_quote = "Mortality, \"table\" adjustment of -1.25% applies.";
    f.source_title = "NAIC VM-20 Update";
    f.publication_date = "2026-03-20";
    f.source_url = "https://content.naic.org/vm20";
    report.findings.push_back(f);

    intel::ChangeAlert al;
    al.severity = "HIGH";
    al.category = "Mortality Table";
    al.summary = "Updated mortality improvement scale";
    al.previous_value = "-1.00%";
    al.current_value = "-1.25%";
    al.quote_verified = true;
    al.verbatim_quote = f.verbatim_quote;
    al.source_title = f.source_title;
    al.source_url = f.source_url;
    report.change_alerts.push_back(al);

    const std::string csv = intel::serialize_findings_csv(report.findings);
    EXPECT_NE(csv.find("Key Date,Issuer,Domain,Topic"), std::string::npos);
    EXPECT_NE(csv.find("\"Mortality, \"\"table\"\" adjustment of -1.25% applies.\""), std::string::npos);
    EXPECT_NE(csv.find("VERIFIED"), std::string::npos);

    const std::string alerts_csv = intel::serialize_change_alerts_csv(report.change_alerts);
    EXPECT_NE(alerts_csv.find("Severity,Category,Summary"), std::string::npos);
    EXPECT_NE(alerts_csv.find("Mortality Table"), std::string::npos);

    const std::filesystem::path xlsx_path =
        std::filesystem::temp_directory_path() / "cscrape_gtest_intel.xlsx";
    TempFileGuard xlsx_guard(xlsx_path);

    ScrapedRecord rec;
    rec.rank = 1;
    rec.search_result = {"NAIC VM-20 Update", "https://content.naic.org/vm20", ""};
    rec.fetch_result.http_status = 200;
    rec.document.word_count = 400;
    rec.patterns.source_category = "government";

    ASSERT_TRUE(intel::write_intel_xlsx_file(
        "NAIC mortality", report, {rec}, xlsx_path));
    ASSERT_TRUE(std::filesystem::exists(xlsx_path));
    EXPECT_GT(std::filesystem::file_size(xlsx_path), 1000u);

    std::ifstream ifs(xlsx_path, std::ios::binary);
    std::string zip_data((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    EXPECT_EQ(zip_data.substr(0, 4), std::string("PK\x03\x04", 4));
    EXPECT_NE(zip_data.find("xl/worksheets/sheet1.xml"), std::string::npos);
    EXPECT_NE(zip_data.find("xl/worksheets/sheet2.xml"), std::string::npos);
    EXPECT_NE(zip_data.find("xl/worksheets/sheet3.xml"), std::string::npos);
    EXPECT_NE(zip_data.find("NAIC VM-20 Update"), std::string::npos);

    const std::filesystem::path alerts_csv_path =
        std::filesystem::temp_directory_path() / "cscrape_gtest_alerts.csv";
    TempFileGuard alerts_guard(alerts_csv_path);
    ASSERT_TRUE(intel::write_change_alerts_csv_file(report.change_alerts, alerts_csv_path));
    std::ifstream aifs(alerts_csv_path);
    std::string acontent((std::istreambuf_iterator<char>(aifs)), std::istreambuf_iterator<char>());
    EXPECT_NE(acontent.find("Mortality Table"), std::string::npos);
}

TEST(HtmlParsingTest, ExtractsMetadataFromPlainTextAndMarkdown) {
    const std::string md =
        "# EIOPA Risk-Free Rate Update\n\n"
        "Effective 2026-01-01, UFR remains 3.30%.\n"
        "## Solvency Impact\n"
        "Mass lapse calibration remains 40%.\n";
    const ExtractedDocument doc = extract_document_from_text(md, "fallback.txt");
    EXPECT_EQ(doc.title, "EIOPA Risk-Free Rate Update");
    EXPECT_EQ(doc.published_at, "2026-01-01");
    ASSERT_GE(doc.headings.size(), 2u);
    EXPECT_EQ(doc.headings[1], "Solvency Impact");
    EXPECT_GT(doc.word_count, 10u);

    const std::string plain =
        "EIOPA Solvency II Curve\n\n"
        "Effective 2026-03-31, capital ratio stands at 212%.\n";
    const ExtractedDocument plain_doc = extract_document_from_text(plain);
    EXPECT_EQ(plain_doc.title, "EIOPA Solvency II Curve");
    EXPECT_EQ(plain_doc.published_at, "2026-03-31");
}

TEST(CliHelpersTest, SmartPositionalArgsExportBundlesPresetsAndConfig) {
    const std::filesystem::path tmp_dir =
        std::filesystem::temp_directory_path() / "cscrape_cli_test_dir";
    std::filesystem::create_directories(tmp_dir);
    const std::filesystem::path sample_txt = tmp_dir / "note.txt";
    {
        std::ofstream ofs(sample_txt);
        ofs << "# Sample Filing Note\nDate: 2026-05-01\nCapital buffer threshold raised to 12.5%.\n";
    }
    const std::filesystem::path cfg_path = tmp_dir / "test.config";
    {
        std::ofstream ofs(cfg_path);
        ofs << "llm_model = qwen-test\n"
            << "llm_provider = mlx-cli\n"
            << "limit = 7\n"
            << "rank_gpu = true\n";
    }
    TempFileGuard dir_guard(tmp_dir);
    TempFileGuard note_guard(sample_txt);
    TempFileGuard cfg_guard(cfg_path);

    // Smart positional file + URL + --preset + --vs + --export
    std::string a0 = "cscrape";
    std::string a1 = "--no-config";
    std::string a2 = sample_txt.string();
    std::string a3 = "https://example.com/filing.pdf";
    std::string a4 = "--preset";
    std::string a5 = "regulatory";
    std::string a6 = "--vs";
    std::string a7 = sample_txt.string();
    std::string a8 = "--export";
    std::string a9 = (tmp_dir / "out_bundle").string();
    std::string a10 = "--csv";
    std::string a11 = (tmp_dir / "custom.csv").string();
    char* argv[] = {
        a0.data(), a1.data(), a2.data(), a3.data(), a4.data(), a5.data(),
        a6.data(), a7.data(), a8.data(), a9.data(), a10.data(), a11.data()
    };

    const auto opts = cli::parse_args(12, argv);
    ASSERT_TRUE(opts.has_value());
    EXPECT_TRUE(opts->extract_mode);
    ASSERT_EQ(opts->filings.size(), 1u);
    EXPECT_EQ(opts->filings[0], sample_txt);
    ASSERT_EQ(opts->direct_urls.size(), 1u);
    EXPECT_EQ(opts->direct_urls[0], "https://example.com/filing.pdf");
    ASSERT_EQ(opts->vs_paths.size(), 1u);
    EXPECT_FALSE(opts->filters.empty());
    EXPECT_EQ(opts->csv_output_file, tmp_dir / "custom.csv");
    EXPECT_EQ(opts->alerts_csv_output_file, tmp_dir / "out_bundle_alerts.csv");
    EXPECT_EQ(opts->xlsx_output_file, tmp_dir / "out_bundle.xlsx");
    EXPECT_EQ(opts->md_output_file, tmp_dir / "out_bundle.md");
    EXPECT_EQ(opts->output_file, tmp_dir / "out_bundle.jsonl");
    EXPECT_EQ(opts->save_snapshot, tmp_dir / "out_bundle.snapshot.json");

    // Config file application + directory export slug
    cli::CliOptions cfg_opts;
    ASSERT_TRUE(cli::apply_config_file(cfg_path, cfg_opts));
    EXPECT_EQ(cfg_opts.llm.model, "qwen-test");
    EXPECT_EQ(cfg_opts.llm.provider, LlmProvider::MlxLmCli);
    EXPECT_EQ(cfg_opts.limit, 7u);
    EXPECT_TRUE(cfg_opts.rank_gpu);

    // Local filing ingestion populates title and publication date
    std::vector<ScrapedRecord> ingested;
    std::vector<std::string> texts;
    cli::ingest_local_filings({sample_txt}, "capital threshold", "2026-05-02T00:00:00Z",
                              0, nullptr, ingested, texts);
    ASSERT_EQ(ingested.size(), 1u);
    EXPECT_EQ(ingested[0].document.title, "Sample Filing Note");
    EXPECT_EQ(ingested[0].document.published_at, "2026-05-01");

    // Interactive wizard flow (mode 3 compare)
    std::istringstream wiz_in("3\n" + sample_txt.string() + "\n" + sample_txt.string() +
                              "\ncapital review\nfinancial\n" + (tmp_dir / "").string() + "\n\n");
    std::ostringstream wiz_out;
    const auto wiz_opts = cli::run_interactive_wizard(cli::CliOptions{}, wiz_in, wiz_out);
    ASSERT_TRUE(wiz_opts.has_value());
    EXPECT_TRUE(wiz_opts->extract_mode);
    EXPECT_EQ(wiz_opts->query, "capital review");
    EXPECT_EQ(wiz_opts->xlsx_output_file, tmp_dir / "capital-review.xlsx");
    EXPECT_NE(wiz_out.str().find("Equivalent CLI command:"), std::string::npos);

    // Invalid preset fails cleanly
    std::string b1 = "--preset";
    std::string b2 = "nonexistent_preset";
    char* bad_argv[] = {a0.data(), a1.data(), b1.data(), b2.data()};
    EXPECT_FALSE(cli::parse_args(4, bad_argv).has_value());
}

struct TempDirGuard {
    std::filesystem::path dir;
    explicit TempDirGuard(std::filesystem::path p) : dir(std::move(p)) {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
        std::filesystem::create_directories(dir, ec);
    }
    ~TempDirGuard() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
};

std::string build_multi_page_test_pdf(
    const std::string& title,
    const std::vector<std::vector<std::string>>& page_lines) {
    auto esc_pdf = [](std::string_view s) {
        std::string out;
        for (char c : s) {
            if (c == '(' || c == ')' || c == '\\') out.push_back('\\');
            out.push_back(c);
        }
        return out;
    };

    std::ostringstream oss;
    oss << "%PDF-1.4\n"
        << "1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n"
        << "2 0 obj\n<< /Type /Pages /Count " << page_lines.size() << " >>\nendobj\n"
        << "3 0 obj\n<< /Title (" << esc_pdf(title) << ") >>\nendobj\n";

    std::size_t obj_id = 4;
    for (const auto& lines : page_lines) {
        oss << obj_id++ << " 0 obj\n<< /Length 256 >>\nstream\nBT\n";
        double y = 760.0;
        for (const auto& ln : lines) {
            oss << "/F1 11 Tf 40 " << static_cast<int>(y) << " Td (" << esc_pdf(ln) << ") Tj\n";
            y -= 16.0;
        }
        oss << "ET\nendstream\nendobj\n";
    }
    oss << "%%EOF\n";
    return oss.str();
}

void write_bytes_file(const std::filesystem::path& p, std::string_view bytes) {
    std::error_code ec;
    if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path(), ec);
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    ofs.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

TEST(Sha256Test, ComputesStandardNistVectors) {
    EXPECT_EQ(
        common::sha256_hex(""),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    EXPECT_EQ(
        common::sha256_hex("abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
}

TEST(PrefilterTest, SplitsIndianRegulatorySectionsScoresTfidfUnderTwoSeconds) {
    TempDirGuard root(std::filesystem::temp_directory_path() / "cscrape_gtest_prefilter");

    // Construct a 40-page PDF with Indian regulatory sections ("1.1", "3.2(b)", "Annexure A", "Part II")
    std::vector<std::vector<std::string>> pages(40);
    for (std::size_t p = 0; p < 40; ++p) {
        if (p == 0) {
            pages[p] = {"Part I Governance Schedule", "1.1 Routine administrative filing instructions."};
        } else if (p == 13) {
            pages[p] = {
                "3.2(b) NBFC Capital Adequacy and Net Owned Fund",
                "NBFC companies shall maintain minimum CRAR of 15% and Net Owned Fund of Rs. 200 crore.",
                "Liquidity Coverage Ratio threshold raised by 25 bps within 30 days."
            };
        } else if (p == 27) {
            pages[p] = {
                "Annexure A Digital Lending & NBFC Compliance",
                "Scale Based Regulation requires Tier 1 NBFC reporting within 15 days of quarter end."
            };
        } else {
            pages[p] = {
                std::to_string(p + 1) + ".1 General Office Maintenance Clause",
                "Archive schedules and stationery procurement records for administrative review."
            };
        }
    }

    const std::filesystem::path pdf_path = root.dir / "rbi_40page_master.pdf";
    write_bytes_file(pdf_path, build_multi_page_test_pdf("RBI Master Direction 40 Pages", pages));

    const auto res = prefilter::prefilter_document_file(pdf_path, {"NBFC"}, {}, 5);
    ASSERT_TRUE(res.ok) << res.error;
    EXPECT_LE(res.top_sections.size(), 5u);
    EXPECT_FALSE(res.top_sections.empty());
    EXPECT_LT(res.elapsed_ms, 2000.0);
    EXPECT_GT(res.top_sections[0].tfidf_cosine, 0.0);
    EXPECT_EQ(res.top_sections[0].section.section_id, "3.2(b)");
    EXPECT_EQ(res.top_sections[0].section.page, 14u);

    const std::string jsonl = prefilter::serialize_prefilter_jsonl(res);
    EXPECT_NE(jsonl.find("\"section_id\":\"3.2(b)\""), std::string::npos);
    EXPECT_NE(jsonl.find("\"page\":14"), std::string::npos);
}

TEST(ChainTrackerTest, TracksFivePdfVersionsDetectsTrendAndAnomalyInSqlite) {
    TempDirGuard root(std::filesystem::temp_directory_path() / "cscrape_gtest_chain");
    const std::filesystem::path versions_dir = root.dir / "versions";
    const std::filesystem::path state_dir = root.dir / ".cscrape";

    const std::vector<std::string> crar_values = {"10%", "12%", "14%", "16%", "35%"};
    for (std::size_t i = 0; i < crar_values.size(); ++i) {
        const std::string pdf = build_multi_page_test_pdf(
            "RBI NBFC CRAR v" + std::to_string(i + 1),
            {{
                "3.2(b) NBFC Capital Ratio Requirement",
                "Minimum CRAR capital adequacy requirement stands at " + crar_values[i] + " under RBI circular."
            }});
        write_bytes_file(versions_dir / ("circular_v" + std::to_string(i + 1) + ".pdf"), pdf);
    }

    const auto rep = chain::track_document_chain(
        versions_dir.string(), "weekly", 5, state_dir, nullptr);
    ASSERT_TRUE(rep.ok) << rep.error;
    EXPECT_EQ(rep.versions.size(), 5u);
    EXPECT_EQ(rep.versions_ingested, 5u);
    EXPECT_EQ(rep.transitions.size(), 4u);
    EXPECT_TRUE(std::filesystem::exists(state_dir / "chain.db"));

    // Verify all raw PDFs are archived by SHA-256 hash inside .cscrape/corpus/
    for (const auto& v : rep.versions) {
        EXPECT_TRUE(std::filesystem::exists(state_dir / "corpus" / (v.doc_hash + ".pdf")));
    }

    bool saw_anomaly = false;
    for (const auto& t : rep.trends) {
        EXPECT_EQ(t.trajectory, chain::TrajectoryType::MonotonicallyIncreasing);
        if (t.anomaly_flagged && t.anomaly_version == 5) {
            saw_anomaly = true;
            EXPECT_GT(t.z_score, 2.0);
        }
    }
    EXPECT_TRUE(saw_anomaly);

    // Re-running on unchanged versions must be SHA-256 idempotent
    const auto rep2 = chain::track_document_chain(
        versions_dir.string(), "weekly", 5, state_dir, nullptr);
    ASSERT_TRUE(rep2.ok);
    EXPECT_EQ(rep2.versions_ingested, 0u);
    EXPECT_EQ(rep2.versions.size(), 5u);

    const std::string md = chain::render_chain_markdown_report(rep);
    EXPECT_NE(md.find("ANOMALY"), std::string::npos);
}

TEST(ImpactPropagationTest, IndexesTwentyDocCorpusAndDetectsGraphEdgesAndContradictions) {
    TempDirGuard root(std::filesystem::temp_directory_path() / "cscrape_gtest_impact");
    const std::filesystem::path corpus_dir = root.dir / "corpus";
    const std::filesystem::path state_dir = root.dir / ".cscrape";

    for (int i = 1; i <= 20; ++i) {
        std::vector<std::string> lines;
        if (i == 3) {
            lines = {
                "RBI Master Direction RBI/2026-27/14 Implementation",
                "Reporting of Digital Lending breaches shall not exceed 15 days under Net Owned Fund governance."
            };
        } else if (i == 11) {
            lines = {
                "SEBI Circular Integration",
                "Payment Aggregator settlement escrow rules reference RBI/2026-27/14 compliance norms."
            };
        } else {
            lines = {
                "IFSCA Routine Circular #" + std::to_string(i),
                "General administrative reporting procedures apply to registered intermediaries."
            };
        }
        write_bytes_file(
            corpus_dir / ("circular_" + std::to_string(i) + ".pdf"),
            build_multi_page_test_pdf("Corpus Circular " + std::to_string(i), {lines}));
    }

    const std::filesystem::path new_doc = root.dir / "new_amendment.pdf";
    write_bytes_file(new_doc, build_multi_page_test_pdf("RBI Amendment Circular", {{
        "Amendment to RBI/2026-27/14",
        "\"Net Owned Fund\" means paid-up equity plus free reserves under RBI guidelines.",
        "Reporting of Digital Lending breaches shall not exceed 7 days across all regulated entities."
    }}));

    const auto rep = impact::analyze_cross_document_impact(new_doc, corpus_dir, state_dir, nullptr);
    ASSERT_TRUE(rep.ok) << rep.error;
    EXPECT_EQ(rep.corpus_docs_indexed, 20u);
    EXPECT_TRUE(std::filesystem::exists(state_dir / "corpus.db"));
    ASSERT_GE(rep.edges.size(), 1u);

    bool saw_ref = false;
    bool saw_contradiction = false;
    for (const auto& e : rep.edges) {
        if (e.relation == "CITES_SAME_REF" || e.relation == "SHARES_DEFINED_TERM") saw_ref = true;
        if (e.relation == "CONTRADICTS_THRESHOLD") {
            saw_contradiction = true;
            EXPECT_EQ(e.to_filename, "circular_3.pdf");
        }
    }
    EXPECT_TRUE(saw_ref);
    EXPECT_TRUE(saw_contradiction);

    const std::string graph_json = impact::serialize_impact_graph_json(rep);
    EXPECT_NE(graph_json.find("CONTRADICTS_THRESHOLD"), std::string::npos);
}

TEST(ProvenanceVerifyTest, RecordsChainOfCustodyAndFlagsStaleWhenSourceChanges) {
    TempDirGuard root(std::filesystem::temp_directory_path() / "cscrape_gtest_provenance");
    const std::filesystem::path doc_path = root.dir / "rbi_nbfc.pdf";

    const std::string v1_pdf = build_multi_page_test_pdf("RBI NBFC Rule", {
        {"1.1 Scope", "This master circular applies to NBFC entities."},
        {"3.2(b) Liquidity Reserve", "All Tier 1 NBFC entities shall hold 12.5% liquid asset buffer."}
    });
    write_bytes_file(doc_path, v1_pdf);

    const auto loaded = common::load_local_document(doc_path);
    ASSERT_TRUE(loaded.ok) << loaded.error;

    const auto pr = provenance::verify_claim_against_document(
        "Liquid asset buffer",
        "All Tier 1 NBFC entities shall hold 12.5% liquid asset buffer.",
        loaded,
        "qwen3-8b.gguf",
        {},
        "2026-12-19T00:00:00Z");
    EXPECT_EQ(pr.status, "VERIFIED");
    EXPECT_EQ(pr.page, 2u);
    EXPECT_EQ(pr.paragraph, "3.2(b)");
    EXPECT_LT(pr.char_start, pr.char_end);
    EXPECT_EQ(pr.version_hash, "sha256:" + loaded.sha256);
    EXPECT_GE(pr.confidence, 0.99);

    const std::filesystem::path report_jsonl = root.dir / "report.jsonl";
    write_bytes_file(report_jsonl, provenance::serialize_provenance_jsonl({pr}));

    // Re-verify while unchanged -> VERIFIED
    const auto audit_fresh = provenance::reverify_report_provenance(report_jsonl, root.dir);
    ASSERT_EQ(audit_fresh.size(), 1u);
    EXPECT_EQ(audit_fresh[0].status, "VERIFIED");
    EXPECT_EQ(audit_fresh[0].page, 2u);
    EXPECT_EQ(audit_fresh[0].paragraph, "3.2(b)");

    // Modify source document on disk -> re-verification must flag STALE
    const std::string v2_pdf = build_multi_page_test_pdf("RBI NBFC Rule Revised", {
        {"1.1 Scope", "This master circular applies to NBFC entities."},
        {"3.2(b) Liquidity Reserve", "All Tier 1 NBFC entities shall hold 15.0% liquid asset buffer."}
    });
    write_bytes_file(doc_path, v2_pdf);

    const auto audit_stale = provenance::reverify_report_provenance(report_jsonl, root.dir);
    ASSERT_EQ(audit_stale.size(), 1u);
    EXPECT_EQ(audit_stale[0].status, "STALE");
}

TEST(MetalBatchAndOrchestrationTest, BenchmarksKvPoolingAndIsolatesCorruptPdfInBatch) {
    // 1. Acceptance Criterion 6: 30-doc sequential KV pool benchmark uses <1.5x VRAM and 0 reallocs
    const auto bench = metal_batch::run_kv_pool_benchmark(30, 8, 256, 128);
    EXPECT_TRUE(bench.passed);
    EXPECT_EQ(bench.stats.allocations, 1u);
    EXPECT_EQ(bench.stats.reallocations, 0u);
    EXPECT_EQ(bench.stats.prefix_prefills, 1u);
    EXPECT_EQ(bench.stats.prefix_reuses, 29u);
    EXPECT_LT(bench.stats.vram_ratio, 1.5);

    // 2. Acceptance Criterion 5: Batch processes PDFs, exports 3 formats, isolates corrupt PDF
    TempDirGuard root(std::filesystem::temp_directory_path() / "cscrape_gtest_batch");
    const std::filesystem::path inbox = root.dir / "inbox";
    const std::filesystem::path out_dir = root.dir / "reports";

    for (int i = 1; i <= 5; ++i) {
        write_bytes_file(
            inbox / ("nbfc_filing_" + std::to_string(i) + ".pdf"),
            build_multi_page_test_pdf("NBFC Return #" + std::to_string(i), {{
                "3.2(b) NBFC Capital & CRAR",
                "NBFC portfolio #" + std::to_string(i) + " maintains 16.5% CRAR and Net Owned Fund Rs. 300 crore."
            }}));
    }
    write_bytes_file(inbox / "corrupt_broken.pdf", "NOT_A_REAL_PDF_CORRUPT_HEADER_0000");

    batch::BatchConfig cfg;
    cfg.source_dir = inbox;
    cfg.state_dir = root.dir / ".cscrape";
    cfg.output_dir = out_dir;
    cfg.sectors = {"NBFC"};
    cfg.show_progress = false;

    const auto rep = batch::run_batch_pipeline(cfg);
    EXPECT_EQ(rep.total_files, 6u);
    EXPECT_EQ(rep.succeeded, 5u);
    EXPECT_EQ(rep.failed, 1u);
    ASSERT_EQ(rep.errors.size(), 1u);
    EXPECT_EQ(rep.errors[0].path.filename().string(), "corrupt_broken.pdf");

    EXPECT_TRUE(std::filesystem::exists(rep.xlsx_path));
    EXPECT_TRUE(std::filesystem::exists(rep.jsonl_path));
    EXPECT_TRUE(std::filesystem::exists(rep.md_path));
    EXPECT_TRUE(std::filesystem::exists(rep.errors_path));
    EXPECT_LT(rep.kv_stats.vram_ratio, 1.5);
    EXPECT_EQ(rep.kv_stats.reallocations, 0u);
}

} // namespace
