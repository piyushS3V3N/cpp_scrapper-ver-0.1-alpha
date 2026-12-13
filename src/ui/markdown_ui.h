#pragma once

#include "intel/intel_engine.h"
#include "llm_backend/llm_backend.h"
#include "common/ml_export.h"
#include "pattern_analysis/pattern_analysis.h"

#include <algorithm>
#include <cctype>
#include <iomanip>
#include <numeric>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace markdown_ui {

namespace detail {

inline std::string trim_copy(std::string_view sv) {
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.front()))) {
        sv.remove_prefix(1);
    }
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.back()))) {
        sv.remove_suffix(1);
    }
    return std::string(sv);
}

inline std::size_t utf8_display_width(std::string_view sv) {
    return static_cast<std::size_t>(std::count_if(sv.begin(), sv.end(), [](unsigned char ch) {
        return (ch & 0xC0) != 0x80;
    }));
}

inline std::string sanitize_table_cell(std::string_view sv, std::size_t max_chars = 42) {
    std::string out;
    out.reserve(sv.size());
    for (const char ch : sv) {
        if (ch == '|' || ch == '\n' || ch == '\r') {
            out.push_back(' ');
        } else {
            out.push_back(ch);
        }
    }
    out = trim_copy(out);
    if (utf8_display_width(out) > max_chars && max_chars > 3) {
        std::size_t cut = 0;
        std::size_t chars = 0;
        const std::size_t target = max_chars - 3;
        while (cut < out.size()) {
            const unsigned char b = static_cast<unsigned char>(out[cut]);
            std::size_t cp_len = 1;
            if ((b & 0xE0) == 0xC0) cp_len = 2;
            else if ((b & 0xF0) == 0xE0) cp_len = 3;
            else if ((b & 0xF8) == 0xF0) cp_len = 4;
            if (chars >= target || cut + cp_len > out.size()) break;
            cut += cp_len;
            ++chars;
        }
        out.resize(cut);
        out = trim_copy(out) + "...";
    }
    return out;
}

inline std::string render_inline(std::string_view text, bool use_color, std::size_t* visible_len = nullptr) {
    std::string out;
    out.reserve(text.size() + 32);
    std::size_t vis = 0;

    auto ansi = [&](const char* code) {
        if (use_color) out += code;
    };

    for (std::size_t i = 0; i < text.size();) {
        // Bold **...**
        if (i + 1 < text.size() && text[i] == '*' && text[i + 1] == '*') {
            const std::size_t close = text.find("**", i + 2);
            if (close != std::string_view::npos) {
                const std::string_view inner = text.substr(i + 2, close - (i + 2));
                ansi("\033[1m");
                out.append(inner);
                ansi("\033[22m");
                vis += utf8_display_width(inner);
                i = close + 2;
                continue;
            }
        }

        // Inline code `...`
        if (text[i] == '`') {
            const std::size_t close = text.find('`', i + 1);
            if (close != std::string_view::npos) {
                const std::string_view inner = text.substr(i + 1, close - (i + 1));
                ansi("\033[36m");
                out.append(inner);
                ansi("\033[0m");
                vis += utf8_display_width(inner);
                i = close + 1;
                continue;
            }
        }

        // Link [label](url) or citation [1]
        if (text[i] == '[') {
            const std::size_t close_br = text.find(']', i + 1);
            if (close_br != std::string_view::npos) {
                const std::string_view label = text.substr(i + 1, close_br - (i + 1));
                if (close_br + 1 < text.size() && text[close_br + 1] == '(') {
                    const std::size_t close_par = text.find(')', close_br + 2);
                    if (close_par != std::string_view::npos) {
                        const std::string_view url = text.substr(close_br + 2, close_par - (close_br + 2));
                        ansi("\033[4;34m");
                        out.append(label);
                        ansi("\033[0m");
                        out += " (";
                        ansi("\033[90m");
                        out.append(url);
                        ansi("\033[0m");
                        out += ")";
                        vis += utf8_display_width(label) + 3 + utf8_display_width(url);
                        i = close_par + 1;
                        continue;
                    }
                }
                // Numeric citation like [1]
                const bool digits_only = !label.empty() && std::all_of(
                    label.begin(), label.end(),
                    [](unsigned char c) { return std::isdigit(c) != 0; });
                if (digits_only) {
                    ansi("\033[1;36m");
                    out.push_back('[');
                    out.append(label);
                    out.push_back(']');
                    ansi("\033[0m");
                    vis += 2 + label.size();
                    i = close_br + 1;
                    continue;
                }
            }
        }

        // Single *italic*
        if (text[i] == '*' && (i + 1 >= text.size() || !std::isspace(static_cast<unsigned char>(text[i + 1])))) {
            const std::size_t close = text.find('*', i + 1);
            if (close != std::string_view::npos && close > i + 1) {
                const std::string_view inner = text.substr(i + 1, close - (i + 1));
                ansi("\033[3m");
                out.append(inner);
                ansi("\033[23m");
                vis += utf8_display_width(inner);
                i = close + 1;
                continue;
            }
        }

        const unsigned char ch = static_cast<unsigned char>(text[i]);
        out.push_back(text[i]);
        if ((ch & 0xC0) != 0x80) {
            ++vis;
        }
        ++i;
    }

    if (visible_len) *visible_len = vis;
    return out;
}

inline std::vector<std::string> split_table_row(std::string_view line) {
    std::string_view trimmed = line;
    while (!trimmed.empty() && std::isspace(static_cast<unsigned char>(trimmed.front()))) {
        trimmed.remove_prefix(1);
    }
    while (!trimmed.empty() && std::isspace(static_cast<unsigned char>(trimmed.back()))) {
        trimmed.remove_suffix(1);
    }
    if (!trimmed.empty() && trimmed.front() == '|') trimmed.remove_prefix(1);
    if (!trimmed.empty() && trimmed.back() == '|') trimmed.remove_suffix(1);

    std::vector<std::string> cells;
    std::size_t start = 0;
    while (start <= trimmed.size()) {
        const std::size_t bar = trimmed.find('|', start);
        if (bar == std::string_view::npos) {
            cells.push_back(trim_copy(trimmed.substr(start)));
            break;
        }
        cells.push_back(trim_copy(trimmed.substr(start, bar - start)));
        start = bar + 1;
    }
    return cells;
}

inline bool is_table_separator(const std::vector<std::string>& cells) {
    if (cells.empty()) return false;
    return std::all_of(cells.begin(), cells.end(), [](const std::string& c) {
        if (c.empty()) return false;
        const bool valid_chars = std::all_of(c.begin(), c.end(), [](char ch) {
            return ch == '-' || ch == ':' || ch == ' ';
        });
        return valid_chars && c.find('-') != std::string::npos;
    });
}

inline std::string repeat_str(std::string_view unit, std::size_t n) {
    std::string out;
    out.reserve(unit.size() * n);
    for (std::size_t i = 0; i < n; ++i) out.append(unit);
    return out;
}

inline void render_table_block(
    const std::vector<std::vector<std::string>>& rows,
    bool use_color,
    std::ostringstream& out) {
    if (rows.empty()) return;

    const std::size_t num_cols = std::accumulate(
        rows.begin(), rows.end(), std::size_t{0},
        [](std::size_t acc, const std::vector<std::string>& r) {
            return std::max(acc, r.size());
        });
    if (num_cols == 0) return;

    std::vector<std::size_t> col_widths(num_cols, 1);
    std::vector<std::vector<std::pair<std::string, std::size_t>>> rendered_rows;
    std::vector<bool> row_is_sep(rows.size(), false);

    for (std::size_t r = 0; r < rows.size(); ++r) {
        if (r == 1 && is_table_separator(rows[r])) {
            row_is_sep[r] = true;
            rendered_rows.emplace_back();
            continue;
        }
        std::vector<std::pair<std::string, std::size_t>> rendered_cells(num_cols);
        for (std::size_t c = 0; c < num_cols; ++c) {
            const std::string_view cell = (c < rows[r].size()) ? std::string_view(rows[r][c]) : "";
            std::size_t vis = 0;
            std::string formatted = render_inline(cell, use_color && r > 0, &vis);
            col_widths[c] = std::max(col_widths[c], vis);
            rendered_cells[c] = {std::move(formatted), vis};
        }
        rendered_rows.push_back(std::move(rendered_cells));
    }

    auto draw_border = [&](std::string_view left, std::string_view mid, std::string_view right) {
        if (use_color) out << "\033[90m";
        out << left;
        for (std::size_t c = 0; c < num_cols; ++c) {
            if (c > 0) out << mid;
            out << repeat_str("─", col_widths[c] + 2);
        }
        out << right;
        if (use_color) out << "\033[0m";
        out << '\n';
    };

    draw_border("┌", "┬", "┐");
    for (std::size_t r = 0; r < rows.size(); ++r) {
        if (row_is_sep[r]) {
            draw_border("├", "┼", "┤");
            continue;
        }
        for (std::size_t c = 0; c < num_cols; ++c) {
            if (use_color) out << "\033[90m";
            out << (c == 0 ? "│ " : " │ ");
            if (use_color) out << "\033[0m";

            const auto& [text, vis] = rendered_rows[r][c];
            if (r == 0 && use_color) out << "\033[1;36m";
            out << text;
            if (r == 0 && use_color) out << "\033[0m";
            if (col_widths[c] > vis) {
                out << std::string(col_widths[c] - vis, ' ');
            }
        }
        if (use_color) out << "\033[90m";
        out << " │";
        if (use_color) out << "\033[0m";
        out << '\n';
    }
    draw_border("└", "┴", "┘");
}

} // namespace detail

/// Renders Markdown (headings, tables, bullets, blockquotes, inline bold/italic/code/links/citations)
/// into clean ANSI-styled terminal output.
inline std::string render_markdown_terminal(std::string_view markdown, bool use_color = true) {
    std::ostringstream out;
    std::vector<std::string_view> lines;
    {
        std::size_t start = 0;
        while (start <= markdown.size()) {
            const std::size_t nl = markdown.find('\n', start);
            if (nl == std::string_view::npos) {
                lines.push_back(markdown.substr(start));
                break;
            }
            std::string_view ln = markdown.substr(start, nl - start);
            if (!ln.empty() && ln.back() == '\r') ln.remove_suffix(1);
            lines.push_back(ln);
            start = nl + 1;
        }
    }

    bool in_code_block = false;
    for (std::size_t i = 0; i < lines.size(); ++i) {
        const std::string_view line = lines[i];
        const std::string trimmed = detail::trim_copy(line);

        // Fenced code block (``` ...)
        if (trimmed.rfind("```", 0) == 0) {
            in_code_block = !in_code_block;
            if (use_color) out << "\033[90m";
            out << detail::repeat_str("─", 40);
            if (use_color) out << "\033[0m";
            out << '\n';
            continue;
        }
        if (in_code_block) {
            if (use_color) out << "\033[36m";
            out << "  " << line;
            if (use_color) out << "\033[0m";
            out << '\n';
            continue;
        }

        // Table block
        if (!trimmed.empty() && trimmed.front() == '|') {
            std::vector<std::vector<std::string>> table_rows;
            while (i < lines.size()) {
                const std::string t = detail::trim_copy(lines[i]);
                if (t.empty() || t.front() != '|') {
                    --i;
                    break;
                }
                table_rows.push_back(detail::split_table_row(t));
                ++i;
            }
            detail::render_table_block(table_rows, use_color, out);
            continue;
        }

        // Horizontal rule
        if (trimmed == "---" || trimmed == "***" || trimmed == "___") {
            if (use_color) out << "\033[90m";
            out << detail::repeat_str("─", 60);
            if (use_color) out << "\033[0m";
            out << '\n';
            continue;
        }

        // Headings
        if (line.rfind("### ", 0) == 0) {
            const std::string_view title = line.substr(4);
            if (use_color) out << "\033[1;36m";
            out << detail::render_inline(title, false);
            if (use_color) out << "\033[0m";
            out << '\n';
            continue;
        }
        if (line.rfind("## ", 0) == 0) {
            const std::string_view title = line.substr(3);
            std::size_t vis = 0;
            const std::string rendered = detail::render_inline(title, false, &vis);
            if (use_color) out << "\033[1;33m";
            out << rendered;
            if (use_color) out << "\033[0m\033[90m";
            out << '\n' << detail::repeat_str("─", std::max<std::size_t>(vis, 12));
            if (use_color) out << "\033[0m";
            out << '\n';
            continue;
        }
        if (line.rfind("# ", 0) == 0) {
            const std::string_view title = line.substr(2);
            std::size_t vis = 0;
            const std::string rendered = detail::render_inline(title, false, &vis);
            if (use_color) out << "\033[1;35m";
            out << rendered;
            if (use_color) out << "\033[0m\033[35m";
            out << '\n' << detail::repeat_str("═", std::max<std::size_t>(vis, 16));
            if (use_color) out << "\033[0m";
            out << '\n';
            continue;
        }

        // Blockquote
        if (line.rfind("> ", 0) == 0) {
            if (use_color) out << "\033[90m│ \033[0m";
            else out << "| ";
            out << detail::render_inline(line.substr(2), use_color) << '\n';
            continue;
        }

        // Bullet list (supporting leading indentation)
        std::size_t indent = 0;
        while (indent < line.size() && line[indent] == ' ') ++indent;
        const std::string_view after_indent = line.substr(indent);
        if (after_indent.rfind("- ", 0) == 0 || after_indent.rfind("* ", 0) == 0) {
            out << std::string(indent, ' ');
            if (use_color) out << "\033[36m•\033[0m ";
            else out << "* ";
            out << detail::render_inline(after_indent.substr(2), use_color) << '\n';
            continue;
        }

        // Numbered list
        std::size_t num_len = 0;
        while (num_len < after_indent.size() && std::isdigit(static_cast<unsigned char>(after_indent[num_len]))) {
            ++num_len;
        }
        if (num_len > 0 && num_len + 1 < after_indent.size() &&
            after_indent[num_len] == '.' && after_indent[num_len + 1] == ' ') {
            out << std::string(indent, ' ');
            if (use_color) out << "\033[1;33m";
            out << after_indent.substr(0, num_len + 1);
            if (use_color) out << "\033[0m";
            out << ' ' << detail::render_inline(after_indent.substr(num_len + 2), use_color) << '\n';
            continue;
        }

        out << detail::render_inline(line, use_color) << '\n';
    }

    return out.str();
}

inline bool is_ok_record(const ScrapedRecord& rec) noexcept {
    return rec.fetch_result.ok() && rec.document.word_count > 0;
}

/// Builds a concise, structured Markdown report from scraped records, corpus patterns, and optional LLM output.
inline std::string build_markdown_report(
    std::string_view query,
    std::string_view search_provider,
    std::string_view ml_backend,
    double ml_compute_ms,
    const std::vector<ScrapedRecord>& records,
    const CorpusPatterns& corpus,
    const LlmSynthesisResult* llm = nullptr,
    bool include_failed = false,
    bool verbose = false,
    const intel::IntelReport* intel_rep = nullptr) {
    std::ostringstream md;
    md << std::fixed << std::setprecision(2);

    const std::size_t ok_count = static_cast<std::size_t>(
        std::count_if(records.begin(), records.end(), is_ok_record));

    md << "# " << query << "\n\n";
    md << "> **OK:** `" << ok_count << "/" << corpus.total_docs << "`";
    if (corpus.has_sentiment) {
        md << " | **Stance:** `" << corpus.consensus_stance << "` (`" << corpus.avg_sentiment << "`)";
    }
    if (verbose) {
        md << " | **Search:** `" << (search_provider.empty() ? "duckduckgo" : search_provider) << "`"
           << " | **ML:** `" << ml_backend << "` (`" << ml_compute_ms << " ms`)";
    }
    md << "\n\n";

    md << "## Sources\n\n";
    if (ok_count == 0 && !include_failed) {
        md << "> No accessible OK sources were extracted.\n\n";
    } else {
        if (verbose) {
            md << "| # | Source | Category | Words | Rel | Sentiment | Status |\n";
            md << "| --- | --- | --- | --- | --- | --- | --- |\n";
        } else {
            md << "| # | Source | Category | Sentiment |\n";
            md << "| --- | --- | --- | --- |\n";
        }
        for (const auto& rec : records) {
            if (!include_failed && !is_ok_record(rec)) continue;

            std::string status = "OK";
            if (!rec.fetch_result.ok()) {
                status = "HTTP " + std::to_string(rec.fetch_result.http_status);
            } else if (rec.document.word_count == 0 && rec.fetch_result.content_type.find("pdf") != std::string::npos) {
                status = "PDF skipped";
            } else if (rec.document.word_count == 0) {
                status = "0 words";
            } else if (rec.semantic.is_near_duplicate) {
                status = "Dup of #" + std::to_string(rec.semantic.duplicate_of_rank);
            }

            std::string sent_str = "n/a";
            if (rec.sentiment.has_value()) {
                std::ostringstream s_oss;
                s_oss << rec.sentiment->label << " (" << std::fixed << std::setprecision(2)
                      << rec.sentiment->compound << ")";
                sent_str = s_oss.str();
            }

            const std::string title = detail::sanitize_table_cell(
                rec.search_result.title.empty() ? rec.patterns.domain : rec.search_result.title, 42);
            const std::string domain_label = rec.patterns.domain.empty() ? "local" : rec.patterns.domain;

            if (verbose) {
                std::ostringstream rel_oss;
                rel_oss << std::fixed << std::setprecision(3) << rec.semantic.query_relevance;
                md << "| [" << rec.rank << "] | " << title
                   << " (`" << domain_label << "`)"
                   << " | `" << rec.patterns.source_category << "`"
                   << " | " << rec.document.word_count
                   << " | " << rel_oss.str()
                   << " | " << sent_str
                   << " | " << status << " |\n";
            } else {
                md << "| [" << rec.rank << "] | " << title
                   << " (`" << domain_label << "`)"
                   << " | `" << rec.patterns.source_category << "`"
                   << " | " << sent_str << " |\n";
            }
        }
        md << '\n';
    }

    if (intel_rep != nullptr) {
        md << "## Structured Extraction & Pre-Filter\n\n";
        md << "> **Prefilter:** `" << intel_rep->prefilter.selected_chunks << "/"
           << intel_rep->prefilter.total_chunks << "` chunks (`"
           << intel_rep->prefilter.total_input_bytes << " B` -> `"
           << intel_rep->prefilter.selected_bytes << " B`, `"
           << intel_rep->prefilter.reduction_pct << "%` reduction)"
           << " | **Mode:** `" << (intel_rep->llm_used ? intel_rep->llm_model : "deterministic-cpp")
           << "`\n\n";

        if (!intel_rep->findings.empty()) {
            md << "| Key Date | Issuer | Domain | Topic | Impact | Verified | Source |\n";
            md << "| --- | --- | --- | --- | --- | --- | --- |\n";
            for (const auto& f : intel_rep->findings) {
                md << "| " << detail::sanitize_table_cell(f.key_date, 16)
                   << " | " << detail::sanitize_table_cell(f.issuer, 18)
                   << " | " << detail::sanitize_table_cell(f.domain, 22)
                   << " | " << detail::sanitize_table_cell(f.topic, 22)
                   << " | " << detail::sanitize_table_cell(f.quantitative_impact, 26)
                   << " | `" << (f.quote_verified ? "VERIFIED" : "UNVERIFIED") << "`"
                   << " | " << detail::sanitize_table_cell(f.source_title, 28) << " |\n";
            }
            md << "\n### Verified Citations\n\n";
            for (std::size_t i = 0; i < intel_rep->findings.size(); ++i) {
                const auto& f = intel_rep->findings[i];
                md << "- **[" << (i + 1) << "] " << f.topic << "** (`"
                   << (f.quote_verified ? "VERIFIED" : "UNVERIFIED") << "`) — \""
                   << f.verbatim_quote << "\" — *" << f.source_title << "* ("
                   << f.publication_date << ", " << f.source_url << ")\n";
            }
            md << '\n';
        }

        if (!intel_rep->change_alerts.empty()) {
            md << "## Change-Detection Alerts\n\n";
            for (const auto& al : intel_rep->change_alerts) {
                md << "- **[" << al.severity << "] " << al.category << "**: " << al.summary
                   << " (`" << al.previous_value << "` -> `" << al.current_value << "`)"
                   << " — \"" << al.verbatim_quote << "\" (" << al.source_url << ")\n";
            }
            md << '\n';
        }
    }

    if (llm && llm->ok) {
        md << "## Insights (`" << llm->model << "`, `"
           << static_cast<long>(llm->elapsed_ms) << " ms`)\n\n"
           << llm->content << "\n\n";
    } else if (!corpus.key_takeaways.empty()) {
        md << "## Insights\n\n";
        for (const auto& takeaway : corpus.key_takeaways) {
            md << "- " << takeaway << '\n';
        }
        md << '\n';
    }

    if (verbose) {
        md << "## Corpus Details\n\n";
        if (!corpus.source_breakdown.empty()) {
            md << "- **Source Mix:** ";
            for (std::size_t i = 0; i < corpus.source_breakdown.size(); ++i) {
                const auto& cs = corpus.source_breakdown[i];
                if (i > 0) md << " | ";
                md << "`" << cs.category << "`=" << cs.doc_count;
                if (cs.has_sentiment) {
                    md << " (`avg=" << cs.avg_sentiment << "`)";
                }
            }
            md << '\n';
        }
        if (!corpus.top_entities.empty()) {
            md << "- **Recurring Entities:** ";
            for (std::size_t i = 0; i < corpus.top_entities.size() && i < 8; ++i) {
                if (i > 0) md << ", ";
                md << "`" << corpus.top_entities[i].value << "` (" << corpus.top_entities[i].doc_count << ")";
            }
            md << '\n';
        }
        if (!corpus.notable_metrics.empty()) {
            md << "- **Metrics:** ";
            for (std::size_t i = 0; i < corpus.notable_metrics.size() && i < 8; ++i) {
                if (i > 0) md << ", ";
                md << "`" << corpus.notable_metrics[i] << "`";
            }
            md << '\n';
        }
        if (!corpus.top_years.empty()) {
            md << "- **Years:** ";
            for (std::size_t i = 0; i < corpus.top_years.size() && i < 6; ++i) {
                if (i > 0) md << ", ";
                md << "`" << corpus.top_years[i].value << "`";
            }
            md << '\n';
        }
        md << '\n';
    }

    if (ok_count > 0 || include_failed) {
        md << "## Links\n\n";
        for (const auto& rec : records) {
            if (!include_failed && !is_ok_record(rec)) continue;
            md << "- [" << rec.rank << "] " << rec.search_result.url << '\n';
        }
    }

    return md.str();
}

} // namespace markdown_ui
