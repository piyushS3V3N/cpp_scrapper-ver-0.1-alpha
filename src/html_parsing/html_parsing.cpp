#include "html_parsing.h"

#include <algorithm>
#include <cctype>
#include <iterator>
#include <limits>
#include <memory>
#include <string>
#include <string_view>

#include <libxml/HTMLparser.h>
#include <libxml/parser.h>
#include <libxml/xpath.h>

namespace {

struct XmlDocDeleter {
    void operator()(xmlDocPtr doc) const noexcept {
        if (doc) xmlFreeDoc(doc);
    }
};
struct XmlXPathCtxDeleter {
    void operator()(xmlXPathContextPtr ctx) const noexcept {
        if (ctx) xmlXPathFreeContext(ctx);
    }
};
struct XmlXPathObjDeleter {
    void operator()(xmlXPathObjectPtr obj) const noexcept {
        if (obj) xmlXPathFreeObject(obj);
    }
};
struct XmlCharDeleter {
    void operator()(xmlChar* ptr) const noexcept {
        if (ptr) xmlFree(ptr);
    }
};

using UniqueXmlDoc = std::unique_ptr<xmlDoc, XmlDocDeleter>;
using UniqueXPathCtx = std::unique_ptr<xmlXPathContext, XmlXPathCtxDeleter>;
using UniqueXPathObj = std::unique_ptr<xmlXPathObject, XmlXPathObjDeleter>;
using UniqueXmlChar = std::unique_ptr<xmlChar, XmlCharDeleter>;

std::string normalize_whitespace(std::string_view input) {
    std::string out;
    out.reserve(input.size());
    bool in_space = true;
    for (const char raw_ch : input) {
        if (std::isspace(static_cast<unsigned char>(raw_ch))) {
            if (!in_space) {
                out.push_back(' ');
                in_space = true;
            }
        } else {
            out.push_back(raw_ch);
            in_space = false;
        }
    }
    if (!out.empty() && out.back() == ' ') {
        out.pop_back();
    }
    return out;
}

int hex_value(char c) noexcept {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

std::string percent_decode(std::string_view input) {
    std::string out;
    out.reserve(input.size());
    for (std::size_t i = 0; i < input.size(); ++i) {
        if (input[i] == '%' && i + 2 < input.size()) {
            const int hi = hex_value(input[i + 1]);
            const int lo = hex_value(input[i + 2]);
            if (hi >= 0 && lo >= 0) {
                out.push_back(static_cast<char>((hi << 4) | lo));
                i += 2;
                continue;
            }
        }
        out.push_back(input[i]);
    }
    return out;
}

std::string node_text(xmlNodePtr node) {
    if (!node) return {};
    UniqueXmlChar content(xmlNodeGetContent(node));
    if (!content) return {};
    return normalize_whitespace(reinterpret_cast<const char*>(content.get()));
}

std::string node_attr(xmlNodePtr node, const char* attr_name) {
    if (!node) return {};
    UniqueXmlChar prop(xmlGetProp(node, reinterpret_cast<const xmlChar*>(attr_name)));
    if (!prop) return {};
    return normalize_whitespace(reinterpret_cast<const char*>(prop.get()));
}

bool tag_equals(const xmlChar* name, const char* target) {
    return name && xmlStrcasecmp(name, reinterpret_cast<const xmlChar*>(target)) == 0;
}

bool attr_contains(xmlNodePtr node, const char* attr_name, std::string_view substr) {
    const std::string val = node_attr(node, attr_name);
    if (val.empty()) return false;
    return val.find(substr) != std::string::npos;
}

bool is_ignored_tag(xmlNodePtr node) {
    if (!node || !node->name) return false;
    static constexpr const char* kIgnoredTags[] = {
        "head", "header", "script", "style", "noscript", "svg", "template",
        "nav", "footer", "aside", "form", "iframe", "dialog"
    };
    if (std::any_of(std::begin(kIgnoredTags), std::end(kIgnoredTags),
                    [node](const char* tag) { return tag_equals(node->name, tag); })) {
        return true;
    }
    if (xmlHasProp(node, reinterpret_cast<const xmlChar*>("hidden")) != nullptr) {
        return true;
    }
    const std::string role = node_attr(node, "role");
    if (role == "navigation" || role == "banner" || role == "contentinfo" || role == "complementary") {
        return true;
    }
    if (tag_equals(node->name, "sup") && attr_contains(node, "class", "reference")) {
        return true;
    }
    if (attr_contains(node, "aria-hidden", "true")) {
        return true;
    }
    static constexpr const char* kNoiseClasses[] = {
        "mw-editsection", "navbox", "catlinks", "reflist", "breadcrumb", "cookie"
    };
    if (std::any_of(std::begin(kNoiseClasses), std::end(kNoiseClasses),
                    [node](const char* cls) { return attr_contains(node, "class", cls); })) {
        return true;
    }
    return false;
}

void collect_text(xmlNodePtr node, std::string& out) {
    for (xmlNodePtr cur = node; cur != nullptr; cur = cur->next) {
        if (cur->type == XML_TEXT_NODE || cur->type == XML_CDATA_SECTION_NODE) {
            if (cur->content) {
                if (!out.empty() && !std::isspace(static_cast<unsigned char>(out.back()))) {
                    out.push_back(' ');
                }
                out.append(reinterpret_cast<const char*>(cur->content));
            }
        } else if (cur->type == XML_ELEMENT_NODE) {
            if (is_ignored_tag(cur)) {
                continue;
            }
            collect_text(cur->children, out);
        }
    }
}

void collect_table_rows_for_owner(
    xmlNodePtr cur,
    xmlNodePtr owner_table,
    std::vector<std::vector<std::string>>& rows) {
    for (xmlNodePtr node = cur; node != nullptr; node = node->next) {
        if (node->type != XML_ELEMENT_NODE || is_ignored_tag(node)) continue;
        if (tag_equals(node->name, "table") && node != owner_table) {
            // Nested table is extracted as its own HtmlTable entry.
            continue;
        }
        if (tag_equals(node->name, "tr")) {
            std::vector<std::string> cells;
            for (xmlNodePtr c = node->children; c != nullptr; c = c->next) {
                if (c->type != XML_ELEMENT_NODE || is_ignored_tag(c)) continue;
                if (tag_equals(c->name, "td") || tag_equals(c->name, "th")) {
                    std::string cell_raw;
                    collect_text(c->children, cell_raw);
                    cells.push_back(normalize_whitespace(cell_raw));
                }
            }
            const bool any_non_empty = std::any_of(cells.begin(), cells.end(), [](const std::string& s) {
                return !s.empty();
            });
            if (any_non_empty) {
                rows.push_back(std::move(cells));
            }
            continue;
        }
        collect_table_rows_for_owner(node->children, owner_table, rows);
    }
}

bool has_ignored_ancestor(xmlNodePtr node) {
    for (xmlNodePtr p = node; p != nullptr; p = p->parent) {
        if (p->type == XML_ELEMENT_NODE && is_ignored_tag(p)) {
            return true;
        }
    }
    return false;
}

std::vector<HtmlTable> extract_html_tables(xmlXPathContextPtr ctx) {
    std::vector<HtmlTable> tables;
    if (!ctx) return tables;
    ctx->node = nullptr;
    UniqueXPathObj tbl_obj(xmlXPathEvalExpression(
        reinterpret_cast<const xmlChar*>("//table"), ctx));
    if (!tbl_obj || !tbl_obj->nodesetval) return tables;

    for (int i = 0; i < tbl_obj->nodesetval->nodeNr && tables.size() < 40; ++i) {
        xmlNodePtr tbl = tbl_obj->nodesetval->nodeTab[i];
        if (!tbl || has_ignored_ancestor(tbl)) continue;

        HtmlTable ht;
        for (xmlNodePtr ch = tbl->children; ch != nullptr; ch = ch->next) {
            if (ch->type == XML_ELEMENT_NODE && tag_equals(ch->name, "caption")) {
                ht.caption = node_text(ch);
                break;
            }
        }
        collect_table_rows_for_owner(tbl->children, tbl, ht.rows);
        if (!ht.rows.empty()) {
            tables.push_back(std::move(ht));
        }
    }
    return tables;
}

std::size_t count_words(std::string_view text) {
    std::size_t count = 0;
    bool in_word = false;
    for (const char ch : text) {
        if (std::isspace(static_cast<unsigned char>(ch))) {
            in_word = false;
        } else if (!in_word) {
            in_word = true;
            ++count;
        }
    }
    return count;
}

std::string eval_first_attr(xmlXPathContextPtr ctx, const char* xpath_expr, const char* attr_name) {
    if (!ctx) return {};
    ctx->node = nullptr;
    UniqueXPathObj obj(xmlXPathEvalExpression(
        reinterpret_cast<const xmlChar*>(xpath_expr), ctx));
    if (!obj || !obj->nodesetval || obj->nodesetval->nodeNr == 0) {
        return {};
    }
    return node_attr(obj->nodesetval->nodeTab[0], attr_name);
}

std::string eval_first_text(xmlXPathContextPtr ctx, const char* xpath_expr) {
    if (!ctx) return {};
    ctx->node = nullptr;
    UniqueXPathObj obj(xmlXPathEvalExpression(
        reinterpret_cast<const xmlChar*>(xpath_expr), ctx));
    if (!obj || !obj->nodesetval || obj->nodesetval->nodeNr == 0) {
        return {};
    }
    return node_text(obj->nodesetval->nodeTab[0]);
}

bool is_valid_utf8(std::string_view sv) noexcept {
    std::size_t i = 0;
    while (i < sv.size()) {
        const auto b0 = static_cast<unsigned char>(sv[i]);
        if (b0 <= 0x7Fu) {
            ++i;
            continue;
        }
        if (b0 >= 0xC2u && b0 <= 0xDFu) {
            if (i + 1 >= sv.size()) return false;
            const auto b1 = static_cast<unsigned char>(sv[i + 1]);
            if (b1 < 0x80u || b1 > 0xBFu) return false;
            i += 2;
        } else if (b0 >= 0xE0u && b0 <= 0xEFu) {
            if (i + 2 >= sv.size()) return false;
            const auto b1 = static_cast<unsigned char>(sv[i + 1]);
            const auto b2 = static_cast<unsigned char>(sv[i + 2]);
            if (b1 < 0x80u || b1 > 0xBFu || b2 < 0x80u || b2 > 0xBFu) return false;
            if (b0 == 0xE0u && b1 < 0xA0u) return false; // overlong
            if (b0 == 0xEDu && b1 > 0x9Fu) return false; // UTF-16 surrogate
            i += 3;
        } else if (b0 >= 0xF0u && b0 <= 0xF4u) {
            if (i + 3 >= sv.size()) return false;
            const auto b1 = static_cast<unsigned char>(sv[i + 1]);
            const auto b2 = static_cast<unsigned char>(sv[i + 2]);
            const auto b3 = static_cast<unsigned char>(sv[i + 3]);
            if (b1 < 0x80u || b1 > 0xBFu || b2 < 0x80u || b2 > 0xBFu || b3 < 0x80u || b3 > 0xBFu) {
                return false;
            }
            if (b0 == 0xF0u && b1 < 0x90u) return false; // overlong
            if (b0 == 0xF4u && b1 > 0x8Fu) return false; // > U+10FFFF
            i += 4;
        } else {
            return false;
        }
    }
    return true;
}

bool contains_ci(std::string_view hay, std::string_view needle) noexcept {
    if (needle.empty() || hay.size() < needle.size()) return false;
    return std::search(hay.begin(), hay.end(), needle.begin(), needle.end(),
                       [](char a, char b) {
                           return std::tolower(static_cast<unsigned char>(a)) ==
                                  std::tolower(static_cast<unsigned char>(b));
                       }) != hay.end();
}

bool has_meta_charset_declaration(std::string_view html) noexcept {
    const std::string_view head_slice = html.substr(0, std::min<std::size_t>(html.size(), 8192));
    std::size_t pos = 0;
    while (pos < head_slice.size()) {
        const std::size_t lt = head_slice.find('<', pos);
        if (lt == std::string_view::npos) break;
        const std::size_t gt = head_slice.find('>', lt + 1);
        if (gt == std::string_view::npos) break;
        const std::string_view tag = head_slice.substr(lt, gt - lt + 1);
        if ((contains_ci(tag, "<meta") && contains_ci(tag, "charset")) ||
            (contains_ci(tag, "<?xml") && contains_ci(tag, "encoding"))) {
            return true;
        }
        pos = gt + 1;
    }
    return false;
}

const char* infer_html_encoding(std::string_view html) noexcept {
    // Let libxml2 handle explicit UTF-16/UTF-32 BOMs and explicit <meta charset=...> tags.
    if (html.size() >= 3 &&
        static_cast<unsigned char>(html[0]) == 0xEFu &&
        static_cast<unsigned char>(html[1]) == 0xBBu &&
        static_cast<unsigned char>(html[2]) == 0xBFu) {
        return "UTF-8";
    }
    if (html.size() >= 2 &&
        ((static_cast<unsigned char>(html[0]) == 0xFEu && static_cast<unsigned char>(html[1]) == 0xFFu) ||
         (static_cast<unsigned char>(html[0]) == 0xFFu && static_cast<unsigned char>(html[1]) == 0xFEu))) {
        return nullptr;
    }
    if (has_meta_charset_declaration(html)) {
        return nullptr;
    }
    return is_valid_utf8(html) ? "UTF-8" : "ISO-8859-1";
}

UniqueXmlDoc parse_html_doc(std::string_view html_content) {
    if (html_content.empty() ||
        html_content.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        return nullptr;
    }
    return UniqueXmlDoc(htmlReadMemory(
        html_content.data(),
        static_cast<int>(html_content.size()),
        nullptr,
        infer_html_encoding(html_content),
        HTML_PARSE_NOWARNING | HTML_PARSE_NOERROR | HTML_PARSE_NONET));
}

} // namespace

std::string normalize_result_url(std::string_view raw_url) {
    std::string cleaned = normalize_whitespace(raw_url);
    if (cleaned.empty()) {
        return {};
    }

    auto find_uddg_param = [](std::string_view s) -> std::size_t {
        if (s.rfind("uddg=", 0) == 0) return 0;
        if (const std::size_t q = s.find("?uddg="); q != std::string_view::npos) return q + 1;
        if (const std::size_t a = s.find("&uddg="); a != std::string_view::npos) return a + 1;
        return std::string_view::npos;
    };

    if (const std::size_t uddg_pos = find_uddg_param(cleaned); uddg_pos != std::string_view::npos) {
        std::string_view encoded = std::string_view(cleaned).substr(uddg_pos + 5);
        if (const std::size_t amp = encoded.find('&'); amp != std::string_view::npos) {
            encoded = encoded.substr(0, amp);
        }
        cleaned = normalize_whitespace(percent_decode(encoded));
        if (cleaned.empty()) return {};
    }

    // Reject fragments, relative paths, and non-HTTP schemes (javascript:, mailto:, data:, etc.)
    if (cleaned.front() == '#' ||
        (cleaned.front() == '/' && cleaned.rfind("//", 0) != 0)) {
        return {};
    }

    auto has_ci_prefix = [](std::string_view s, std::string_view p) {
        if (s.size() < p.size()) return false;
        return std::equal(p.begin(), p.end(), s.begin(), [](char a, char b) {
            return std::tolower(static_cast<unsigned char>(a)) ==
                   std::tolower(static_cast<unsigned char>(b));
        });
    };

    static constexpr const char* kDisallowedSchemes[] = {
        "javascript:", "mailto:", "tel:", "data:", "blob:", "ftp:", "file:"
    };
    if (std::any_of(std::begin(kDisallowedSchemes), std::end(kDisallowedSchemes),
                    [&](const char* scheme) { return has_ci_prefix(cleaned, scheme); })) {
        return {};
    }

    if (cleaned.rfind("//", 0) == 0) {
        cleaned.insert(0, "https:");
    } else if (!has_ci_prefix(cleaned, "http://") && !has_ci_prefix(cleaned, "https://")) {
        cleaned.insert(0, "https://");
    }

    if (cleaned.find("duckduckgo.com/y.js") != std::string::npos) {
        return {};
    }
    return cleaned;
}

std::vector<SearchResult> parse_search_results(std::string_view html_content) {
    std::vector<SearchResult> results;
    UniqueXmlDoc doc = parse_html_doc(html_content);
    if (!doc) return results;

    UniqueXPathCtx xpath_ctx(xmlXPathNewContext(doc.get()));
    if (!xpath_ctx) return results;

    UniqueXPathObj container_obj(xmlXPathEvalExpression(
        reinterpret_cast<const xmlChar*>(
            "//div[contains(@class, 'result__body') and not(ancestor::div[contains(@class, 'result--ad')])]"),
        xpath_ctx.get()));

    if (container_obj && container_obj->nodesetval && container_obj->nodesetval->nodeNr > 0) {
        xmlNodeSetPtr nodes = container_obj->nodesetval;
        for (int i = 0; i < nodes->nodeNr; ++i) {
            xpath_ctx->node = nodes->nodeTab[i];
            UniqueXPathObj title_obj(xmlXPathEvalExpression(
                reinterpret_cast<const xmlChar*>(".//a[contains(@class, 'result__a')]"),
                xpath_ctx.get()));
            if (!title_obj || !title_obj->nodesetval || title_obj->nodesetval->nodeNr == 0) {
                continue;
            }
            xmlNodePtr title_node = title_obj->nodesetval->nodeTab[0];
            std::string title = node_text(title_node);
            std::string url = normalize_result_url(node_attr(title_node, "href"));

            if (url.empty()) {
                UniqueXPathObj url_obj(xmlXPathEvalExpression(
                    reinterpret_cast<const xmlChar*>(".//a[contains(@class, 'result__url')]"),
                    xpath_ctx.get()));
                if (url_obj && url_obj->nodesetval && url_obj->nodesetval->nodeNr > 0) {
                    url = normalize_result_url(node_text(url_obj->nodesetval->nodeTab[0]));
                }
            }

            std::string snippet;
            UniqueXPathObj snippet_obj(xmlXPathEvalExpression(
                reinterpret_cast<const xmlChar*>(".//*[contains(@class, 'result__snippet')]"),
                xpath_ctx.get()));
            if (snippet_obj && snippet_obj->nodesetval && snippet_obj->nodesetval->nodeNr > 0) {
                snippet = node_text(snippet_obj->nodesetval->nodeTab[0]);
            }

            if (!title.empty() && !url.empty()) {
                results.push_back(SearchResult{std::move(title), std::move(url), std::move(snippet)});
            }
        }
        return results;
    }

    xpath_ctx->node = nullptr;
    UniqueXPathObj title_obj(xmlXPathEvalExpression(
        reinterpret_cast<const xmlChar*>("//a[contains(@class, 'result__a')]"),
        xpath_ctx.get()));
    UniqueXPathObj url_obj(xmlXPathEvalExpression(
        reinterpret_cast<const xmlChar*>("//a[contains(@class, 'result__url')]"),
        xpath_ctx.get()));

    if (!title_obj || !title_obj->nodesetval) return results;

    xmlNodeSetPtr title_nodes = title_obj->nodesetval;
    xmlNodeSetPtr url_nodes = url_obj ? url_obj->nodesetval : nullptr;

    for (int i = 0; i < title_nodes->nodeNr; ++i) {
        xmlNodePtr title_node = title_nodes->nodeTab[i];
        std::string title = node_text(title_node);
        std::string url = normalize_result_url(node_attr(title_node, "href"));
        if (url.empty() && url_nodes && i < url_nodes->nodeNr) {
            url = normalize_result_url(node_text(url_nodes->nodeTab[i]));
        }
        if (!title.empty() && !url.empty()) {
            results.push_back(SearchResult{std::move(title), std::move(url), {}});
        }
    }

    if (!results.empty()) {
        return results;
    }

    // DuckDuckGo Lite layout: <a class="result-link" href="...">Title</a> + <td class="result-snippet">
    xpath_ctx->node = nullptr;
    UniqueXPathObj lite_links(xmlXPathEvalExpression(
        reinterpret_cast<const xmlChar*>("//a[contains(@class, 'result-link')]"),
        xpath_ctx.get()));
    UniqueXPathObj lite_snippets(xmlXPathEvalExpression(
        reinterpret_cast<const xmlChar*>("//*[contains(@class, 'result-snippet')]"),
        xpath_ctx.get()));
    if (lite_links && lite_links->nodesetval) {
        xmlNodeSetPtr link_nodes = lite_links->nodesetval;
        xmlNodeSetPtr snip_nodes = lite_snippets ? lite_snippets->nodesetval : nullptr;
        for (int i = 0; i < link_nodes->nodeNr; ++i) {
            xmlNodePtr link_node = link_nodes->nodeTab[i];
            std::string title = node_text(link_node);
            std::string url = normalize_result_url(node_attr(link_node, "href"));
            std::string snippet = (snip_nodes && i < snip_nodes->nodeNr)
                ? node_text(snip_nodes->nodeTab[i])
                : std::string{};
            if (!title.empty() && !url.empty()) {
                results.push_back(SearchResult{std::move(title), std::move(url), std::move(snippet)});
            }
        }
    }

    return results;
}

std::vector<SearchResult> parse_rss_search_results(std::string_view xml_content) {
    std::vector<SearchResult> results;
    if (xml_content.empty() ||
        xml_content.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        return results;
    }

    UniqueXmlDoc doc(xmlReadMemory(
        xml_content.data(),
        static_cast<int>(xml_content.size()),
        nullptr,
        nullptr,
        XML_PARSE_NOWARNING | XML_PARSE_NOERROR | XML_PARSE_NONET | XML_PARSE_NOCDATA));
    if (!doc) return results;

    UniqueXPathCtx ctx(xmlXPathNewContext(doc.get()));
    if (!ctx) return results;

    UniqueXPathObj items(xmlXPathEvalExpression(
        reinterpret_cast<const xmlChar*>("//item"), ctx.get()));
    if (!items || !items->nodesetval) return results;

    for (int i = 0; i < items->nodesetval->nodeNr; ++i) {
        ctx->node = items->nodesetval->nodeTab[i];
        std::string title;
        std::string link;
        std::string desc;

        if (UniqueXPathObj t(xmlXPathEvalExpression(reinterpret_cast<const xmlChar*>("./title"), ctx.get()));
            t && t->nodesetval && t->nodesetval->nodeNr > 0) {
            title = node_text(t->nodesetval->nodeTab[0]);
        }
        if (UniqueXPathObj l(xmlXPathEvalExpression(reinterpret_cast<const xmlChar*>("./link"), ctx.get()));
            l && l->nodesetval && l->nodesetval->nodeNr > 0) {
            link = normalize_result_url(node_text(l->nodesetval->nodeTab[0]));
        }
        if (UniqueXPathObj d(xmlXPathEvalExpression(reinterpret_cast<const xmlChar*>("./description"), ctx.get()));
            d && d->nodesetval && d->nodesetval->nodeNr > 0) {
            desc = node_text(d->nodesetval->nodeTab[0]);
        }

        if (!title.empty() && !link.empty()) {
            results.push_back(SearchResult{std::move(title), std::move(link), std::move(desc)});
        }
    }
    return results;
}

ExtractedDocument extract_document_from_html(std::string_view html_content) {
    ExtractedDocument doc_out;
    UniqueXmlDoc doc = parse_html_doc(html_content);
    if (!doc) return doc_out;

    if (UniqueXPathCtx ctx(xmlXPathNewContext(doc.get())); ctx) {
        doc_out.title = eval_first_text(ctx.get(), "//title");
        if (doc_out.title.empty()) {
            doc_out.title = eval_first_attr(ctx.get(), "//meta[@property='og:title']", "content");
        }
        if (doc_out.title.empty()) {
            doc_out.title = eval_first_text(ctx.get(), "//h1");
        }

        doc_out.description = eval_first_attr(ctx.get(), "//meta[@name='description']", "content");
        if (doc_out.description.empty()) {
            doc_out.description = eval_first_attr(ctx.get(), "//meta[@property='og:description']", "content");
        }

        doc_out.canonical_url = eval_first_attr(ctx.get(), "//link[@rel='canonical']", "href");
        if (doc_out.canonical_url.empty()) {
            doc_out.canonical_url = eval_first_attr(ctx.get(), "//meta[@property='og:url']", "content");
        }

        doc_out.site_name = eval_first_attr(ctx.get(), "//meta[@property='og:site_name']", "content");

        doc_out.published_at = eval_first_attr(ctx.get(), "//meta[@property='article:published_time']", "content");
        if (doc_out.published_at.empty()) {
            doc_out.published_at = eval_first_attr(ctx.get(), "//meta[@name='date']", "content");
        }
        if (doc_out.published_at.empty()) {
            doc_out.published_at = eval_first_attr(ctx.get(), "//time[@datetime]", "datetime");
        }

        // Headings h1..h3 (capped at 20)
        ctx->node = nullptr;
        if (UniqueXPathObj h_obj(xmlXPathEvalExpression(
                reinterpret_cast<const xmlChar*>("//h1 | //h2 | //h3"), ctx.get()));
            h_obj && h_obj->nodesetval) {
            for (int i = 0; i < h_obj->nodesetval->nodeNr && doc_out.headings.size() < 20; ++i) {
                std::string h = node_text(h_obj->nodesetval->nodeTab[i]);
                if (!h.empty()) {
                    doc_out.headings.push_back(std::move(h));
                }
            }
        }

        // Embedded JSON-LD structured data blocks (capped at 5)
        ctx->node = nullptr;
        if (UniqueXPathObj ld_obj(xmlXPathEvalExpression(
                reinterpret_cast<const xmlChar*>("//script[@type='application/ld+json']"),
                ctx.get()));
            ld_obj && ld_obj->nodesetval) {
            for (int i = 0; i < ld_obj->nodesetval->nodeNr && doc_out.json_ld_blocks.size() < 5; ++i) {
                std::string block = node_text(ld_obj->nodesetval->nodeTab[i]);
                if (!block.empty()) {
                    doc_out.json_ld_blocks.push_back(std::move(block));
                }
            }
        }

        // Outbound HTTP(S) link count
        ctx->node = nullptr;
        if (UniqueXPathObj link_obj(xmlXPathEvalExpression(
                reinterpret_cast<const xmlChar*>("//a[starts-with(@href, 'http')]"),
                ctx.get()));
            link_obj && link_obj->nodesetval) {
            doc_out.outbound_links = static_cast<std::size_t>(link_obj->nodesetval->nodeNr);
        }

        // Extract structured HTML tables (including nested tables)
        doc_out.tables = extract_html_tables(ctx.get());

        // Prefer semantic main content container if substantial
        static constexpr const char* kMainSelectors[] = {
            "//main",
            "//article",
            "//*[@role='main']"
        };
        for (const char* sel : kMainSelectors) {
            ctx->node = nullptr;
            UniqueXPathObj main_obj(xmlXPathEvalExpression(
                reinterpret_cast<const xmlChar*>(sel), ctx.get()));
            if (main_obj && main_obj->nodesetval && main_obj->nodesetval->nodeNr > 0) {
                std::string candidate_raw;
                for (int i = 0; i < main_obj->nodesetval->nodeNr; ++i) {
                    collect_text(main_obj->nodesetval->nodeTab[i], candidate_raw);
                }
                std::string candidate = normalize_whitespace(candidate_raw);
                if (candidate.size() >= 80) {
                    doc_out.text = std::move(candidate);
                    break;
                }
            }
        }
    }

    if (doc_out.text.empty()) {
        if (xmlNodePtr root = xmlDocGetRootElement(doc.get()); root != nullptr) {
            std::string raw;
            collect_text(root, raw);
            doc_out.text = normalize_whitespace(raw);
        }
    }

    doc_out.word_count = count_words(doc_out.text);
    return doc_out;
}

ExtractedDocument extract_document_from_text(
    std::string_view text_content,
    std::string_view fallback_title) {
    ExtractedDocument doc_out;

    auto trim_sv = [](std::string_view sv) {
        while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.front()))) sv.remove_prefix(1);
        while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.back()))) sv.remove_suffix(1);
        return sv;
    };
    auto starts_with_ci = [](std::string_view hay, std::string_view pfx) {
        if (hay.size() < pfx.size()) return false;
        return std::equal(pfx.begin(), pfx.end(), hay.begin(), [](char a, char b) {
            return std::tolower(static_cast<unsigned char>(a)) ==
                   std::tolower(static_cast<unsigned char>(b));
        });
    };
    auto find_iso_date = [](std::string_view line) -> std::string {
        if (line.size() < 10) return {};
        for (std::size_t i = 0; i + 10 <= line.size(); ++i) {
            auto is_d = [&](std::size_t off) {
                return std::isdigit(static_cast<unsigned char>(line[i + off])) != 0;
            };
            if (i > 0 && std::isdigit(static_cast<unsigned char>(line[i - 1]))) continue;
            if (i + 10 < line.size() && std::isdigit(static_cast<unsigned char>(line[i + 10]))) continue;
            if (is_d(0) && is_d(1) && is_d(2) && is_d(3) &&
                line[i + 4] == '-' && is_d(5) && is_d(6) &&
                line[i + 7] == '-' && is_d(8) && is_d(9)) {
                const std::string_view yr = line.substr(i, 4);
                if (yr.rfind("19", 0) == 0 || yr.rfind("20", 0) == 0) {
                    return std::string(line.substr(i, 10));
                }
            }
        }
        return {};
    };

    const std::string_view trimmed = trim_sv(text_content);
    doc_out.text = std::string(trimmed);
    doc_out.word_count = count_words(doc_out.text);

    std::size_t pos = 0;
    std::size_t line_idx = 0;
    while (pos < trimmed.size()) {
        std::size_t nl = trimmed.find('\n', pos);
        if (nl == std::string_view::npos) nl = trimmed.size();
        const std::string_view line = trim_sv(trimmed.substr(pos, nl - pos));
        pos = nl + 1;
        if (line.empty()) continue;

        if (line.front() == '#') {
            std::size_t hashes = 0;
            while (hashes < line.size() && line[hashes] == '#') ++hashes;
            const std::string_view htext = trim_sv(line.substr(hashes));
            if (!htext.empty()) {
                if (hashes == 1 && doc_out.title.empty()) {
                    doc_out.title = std::string(htext);
                }
                if (doc_out.headings.size() < 20) {
                    doc_out.headings.push_back(std::string(htext));
                }
            }
        } else if (starts_with_ci(line, "title:") && doc_out.title.empty()) {
            const std::string_view val = trim_sv(line.substr(6));
            if (!val.empty()) doc_out.title = std::string(val);
        } else if (line_idx == 0 && doc_out.title.empty() && line.size() <= 160 &&
                   line.back() != '.' && line.front() != '-' && line.front() != '*') {
            doc_out.title = std::string(line);
        }

        if (doc_out.published_at.empty() && line_idx < 30) {
            if (const std::string dt = find_iso_date(line); !dt.empty()) {
                doc_out.published_at = dt;
            }
        }
        ++line_idx;
    }

    if (doc_out.title.empty() && !fallback_title.empty()) {
        doc_out.title = std::string(fallback_title);
    }
    return doc_out;
}
