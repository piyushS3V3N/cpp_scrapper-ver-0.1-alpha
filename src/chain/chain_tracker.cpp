#include "chain_tracker.h"

#include "common/doc_loader.h"
#include "common/ml_export.h"
#include "common/sha256.h"
#include "common/sqlite_raii.h"
#include "html_parsing/html_parsing.h"
#include "intel/pdf_parser.h"
#include "pattern_analysis/pattern_analysis.h"
#include "prefilter/section_prefilter.h"
#include "web_scraping/web_scraping.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <sstream>
#include <unordered_set>

namespace chain {
namespace {

std::string to_lower_ascii(std::string_view sv) {
    std::string out(sv.size(), '\0');
    std::transform(sv.begin(), sv.end(), out.begin(), [](char c) {
        return static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    });
    return out;
}

std::string_view trim_sv(std::string_view sv) noexcept {
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.front()))) sv.remove_prefix(1);
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.back()))) sv.remove_suffix(1);
    return sv;
}

bool natural_path_less(const std::filesystem::path& a, const std::filesystem::path& b) {
    const std::string sa = a.filename().string();
    const std::string sb = b.filename().string();
    std::size_t ia = 0, ib = 0;
    while (ia < sa.size() && ib < sb.size()) {
        if (std::isdigit(static_cast<unsigned char>(sa[ia])) &&
            std::isdigit(static_cast<unsigned char>(sb[ib]))) {
            std::size_t ja = ia, jb = ib;
            while (ja < sa.size() && std::isdigit(static_cast<unsigned char>(sa[ja]))) ++ja;
            while (jb < sb.size() && std::isdigit(static_cast<unsigned char>(sb[jb]))) ++jb;
            const unsigned long na = std::stoul(sa.substr(ia, ja - ia));
            const unsigned long nb = std::stoul(sb.substr(ib, jb - ib));
            if (na != nb) return na < nb;
            ia = ja;
            ib = jb;
        } else {
            const char ca = static_cast<char>(std::tolower(static_cast<unsigned char>(sa[ia])));
            const char cb = static_cast<char>(std::tolower(static_cast<unsigned char>(sb[ib])));
            if (ca != cb) return ca < cb;
            ++ia;
            ++ib;
        }
    }
    return sa < sb;
}

bool is_supported_doc(const std::filesystem::path& p) {
    const std::string ext = to_lower_ascii(p.extension().string());
    return ext == ".pdf" || ext == ".html" || ext == ".htm" || ext == ".txt" || ext == ".md";
}

struct ExtractedClauseMetric {
    std::string key;
    std::string section_id;
    double value = 0.0;
    std::string raw_value;
    std::string unit;
    std::string snippet;
};

// Extract deterministic clause thresholds so versions can be aligned across time
std::vector<ExtractedClauseMetric> extract_clause_metrics(
    std::string_view full_text,
    const std::vector<std::string>& page_texts) {
    std::vector<ExtractedClauseMetric> out;
    const auto sections = prefilter::split_regulatory_sections(full_text, page_texts);
    std::unordered_set<std::string> seen_keys;

    auto normalize_unit = [](std::string_view u) -> std::string {
        const std::string low = to_lower_ascii(trim_sv(u));
        if (low == "%" || low == "percent") return "%";
        if (low == "bps" || low == "basis points") return "bps";
        if (low == "days" || low == "day") return "days";
        if (low == "crore" || low == "crores") return "crore";
        if (low == "lakh" || low == "lakhs") return "lakh";
        if (low == "million") return "million";
        if (low == "billion") return "billion";
        return low;
    };

    for (const auto& sec : sections) {
        std::size_t pos = 0;
        while (pos < sec.text.size()) {
            std::size_t nl = sec.text.find('\n', pos);
            if (nl == std::string_view::npos) nl = sec.text.size();
            const std::string_view line = trim_sv(std::string_view(sec.text).substr(pos, nl - pos));
            pos = nl + 1;
            if (line.size() < 8) continue;

            // Find first number with a unit in the clause line (skipping the leading section ID)
            std::size_t scan = 0;
            if (const std::size_t sp = line.find(' '); sp != std::string_view::npos && sp < 14) {
                const std::string_view lead = line.substr(0, sp);
                if (lead.find('.') != std::string_view::npos || lead.find('(') != std::string_view::npos) {
                    scan = sp + 1;
                }
            }

            while (scan < line.size()) {
                if (!std::isdigit(static_cast<unsigned char>(line[scan]))) {
                    ++scan;
                    continue;
                }
                const std::size_t num_start = scan;
                bool saw_dot = false;
                std::string cleaned_num;
                while (scan < line.size()) {
                    const char c = line[scan];
                    if (std::isdigit(static_cast<unsigned char>(c))) {
                        cleaned_num.push_back(c);
                    } else if (c == '.' && !saw_dot) {
                        saw_dot = true;
                        cleaned_num.push_back(c);
                    } else if (c == ',') {
                        // skip thousands separator
                    } else {
                        break;
                    }
                    ++scan;
                }
                if (cleaned_num.empty()) continue;

                const std::string_view tail = trim_sv(line.substr(scan));
                std::string unit;
                if (scan < line.size() && line[scan] == '%') {
                    unit = "%";
                    ++scan;
                } else {
                    static constexpr const char* kUnits[] = {
                        "percent", "bps", "basis points", "crores", "crore",
                        "lakhs", "lakh", "days", "day", "million", "billion"
                    };
                    for (const char* u : kUnits) {
                        const std::size_t ulen = std::strlen(u);
                        if (tail.size() >= ulen &&
                            to_lower_ascii(tail.substr(0, ulen)) == u &&
                            (tail.size() == ulen || !std::isalpha(static_cast<unsigned char>(tail[ulen])))) {
                            unit = normalize_unit(u);
                            break;
                        }
                    }
                }
                if (unit.empty()) continue;

                double val = 0.0;
                try {
                    val = std::stod(cleaned_num);
                } catch (...) {
                    continue;
                }

                // Derive stable clause key: section_id + first 3 alphabetic anchor words before the number
                std::string anchor;
                {
                    std::string cur;
                    int words = 0;
                    const std::string_view prefix = line.substr(0, num_start);
                    for (char ch : prefix) {
                        if (std::isalpha(static_cast<unsigned char>(ch))) {
                            cur.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
                        } else if (!cur.empty()) {
                            if (cur.size() >= 3 && words < 4) {
                                if (!anchor.empty()) anchor.push_back('_');
                                anchor += cur;
                                ++words;
                            }
                            cur.clear();
                        }
                    }
                    if (!cur.empty() && cur.size() >= 3 && words < 4) {
                        if (!anchor.empty()) anchor.push_back('_');
                        anchor += cur;
                    }
                }
                std::string full_key = sec.section_id + ":" + (anchor.empty() ? unit : anchor) + "[" + unit + "]";
                if (seen_keys.insert(full_key).second) {
                    ExtractedClauseMetric m;
                    m.key = std::move(full_key);
                    m.section_id = sec.section_id;
                    m.value = val;
                    m.raw_value = cleaned_num + (unit == "%" ? "%" : (" " + unit));
                    m.unit = unit;
                    m.snippet = std::string(line.substr(0, std::min<std::size_t>(line.size(), 160)));
                    out.push_back(std::move(m));
                }
                break; // one primary metric per clause line
            }
        }
    }
    return out;
}

bool ensure_chain_schema(const common::SqliteDb& db, std::string* err = nullptr) {
    static constexpr const char* kSchema = R"SQL(
        CREATE TABLE IF NOT EXISTS sources (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source_key TEXT UNIQUE NOT NULL,
            interval_name TEXT NOT NULL,
            last_checked_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS versions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source_id INTEGER NOT NULL REFERENCES sources(id),
            version_num INTEGER NOT NULL,
            doc_hash TEXT NOT NULL,
            filename TEXT NOT NULL,
            stored_path TEXT NOT NULL,
            title TEXT NOT NULL,
            published_at TEXT NOT NULL,
            word_count INTEGER NOT NULL,
            ingested_at TEXT NOT NULL,
            doc_text TEXT NOT NULL,
            UNIQUE(source_id, doc_hash)
        );
        CREATE TABLE IF NOT EXISTS clause_values (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            version_id INTEGER NOT NULL REFERENCES versions(id),
            clause_key TEXT NOT NULL,
            section_id TEXT NOT NULL,
            num_value REAL NOT NULL,
            raw_value TEXT NOT NULL,
            unit TEXT NOT NULL,
            snippet TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS transitions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source_id INTEGER NOT NULL REFERENCES sources(id),
            from_version INTEGER NOT NULL,
            to_version INTEGER NOT NULL,
            from_hash TEXT NOT NULL,
            to_hash TEXT NOT NULL,
            added_metrics TEXT NOT NULL,
            removed_metrics TEXT NOT NULL,
            transition_at TEXT NOT NULL,
            UNIQUE(source_id, from_version, to_version)
        );
    )SQL";
    return db.exec(kSchema, err);
}

std::string join_pipe(const std::vector<std::string>& items) {
    std::string out;
    for (std::size_t i = 0; i < items.size(); ++i) {
        if (i > 0) out += " | ";
        out += items[i];
    }
    return out;
}

} // namespace

std::string trajectory_to_string(TrajectoryType t) {
    switch (t) {
        case TrajectoryType::Stable: return "stable";
        case TrajectoryType::MonotonicallyIncreasing: return "monotonically_increasing";
        case TrajectoryType::MonotonicallyDecreasing: return "monotonically_decreasing";
        case TrajectoryType::Oscillating: return "oscillating";
    }
    return "stable";
}

ClauseTrendSummary analyze_clause_series(
    std::string_view clause_key,
    std::string_view section_id,
    std::string_view unit,
    std::vector<ClausePoint> points) {
    ClauseTrendSummary summary;
    summary.clause_key = std::string(clause_key);
    summary.section_id = std::string(section_id);
    summary.unit = std::string(unit);

    std::sort(points.begin(), points.end(), [](const ClausePoint& a, const ClausePoint& b) {
        return a.version_num < b.version_num;
    });
    summary.points = std::move(points);
    if (summary.points.size() < 2) {
        summary.trajectory = TrajectoryType::Stable;
        return summary;
    }

    constexpr double kEps = 1e-6;
    bool any_pos = false;
    bool any_neg = false;
    std::vector<double> deltas;
    deltas.reserve(summary.points.size() - 1u);

    for (std::size_t i = 1; i < summary.points.size(); ++i) {
        const double d = summary.points[i].value - summary.points[i - 1u].value;
        deltas.push_back(d);
        if (d > kEps) any_pos = true;
        else if (d < -kEps) any_neg = true;
    }

    if (!any_pos && !any_neg) {
        summary.trajectory = TrajectoryType::Stable;
    } else if (any_pos && !any_neg) {
        summary.trajectory = TrajectoryType::MonotonicallyIncreasing;
    } else if (any_neg && !any_pos) {
        summary.trajectory = TrajectoryType::MonotonicallyDecreasing;
    } else {
        summary.trajectory = TrajectoryType::Oscillating;
    }

    // Anomaly check requires >= 3 versions (>= 2 step transitions to establish baseline)
    if (deltas.size() >= 2) {
        for (std::size_t step_idx = 1; step_idx < deltas.size(); ++step_idx) {
            const double mean_d = std::accumulate(
                deltas.begin(), deltas.begin() + static_cast<std::ptrdiff_t>(step_idx), 0.0) /
                static_cast<double>(step_idx);

            double var_sum = 0.0;
            for (std::size_t k = 0; k < step_idx; ++k) {
                const double diff = deltas[k] - mean_d;
                var_sum += diff * diff;
            }
            const double sigma_d = std::sqrt(var_sum / static_cast<double>(step_idx));
            const double cur_d = deltas[step_idx];
            const double dev = std::abs(cur_d - mean_d);

            double z = 0.0;
            if (sigma_d > 1e-6) {
                z = dev / sigma_d;
            } else {
                const double scale = std::max({std::abs(mean_d), std::abs(summary.points[0].value) * 0.05, 0.25});
                z = dev / scale;
            }

            const bool direction_flip =
                ((mean_d > kEps && cur_d < -kEps) || (mean_d < -kEps && cur_d > kEps)) && z > 1.5;

            if (z > 2.0 || direction_flip) {
                if (z > summary.z_score) {
                    summary.anomaly_flagged = true;
                    summary.z_score = std::max(z, 2.01);
                    summary.anomaly_version = summary.points[step_idx + 1u].version_num;
                    std::ostringstream r;
                    r << std::fixed << std::setprecision(2);
                    if (direction_flip) {
                        r << "Direction reversal (" << mean_d << " -> " << cur_d
                          << " " << summary.unit << ", z=" << summary.z_score << ")";
                    } else {
                        r << "Magnitude deviation >2sigma (expected step ~" << mean_d
                          << ", observed " << cur_d << " " << summary.unit
                          << ", z=" << summary.z_score << ")";
                    }
                    summary.anomaly_reason = r.str();
                }
            }
        }
    }

    return summary;
}

ChainTrackReport track_document_chain(
    std::string_view url_or_dir,
    std::string_view interval,
    std::size_t max_versions,
    const std::filesystem::path& state_dir,
    const LlmConfig* llm) {
    ChainTrackReport rep;
    rep.source_key = std::string(url_or_dir);

    const std::filesystem::path db_path = state_dir / "chain.db";
    const std::filesystem::path corpus_dir = state_dir / "corpus";
    std::error_code ec;
    std::filesystem::create_directories(corpus_dir, ec);

    common::SqliteDb db;
    std::string db_err;
    if (!db.open(db_path, &db_err) || !ensure_chain_schema(db, &db_err)) {
        rep.error = "SQLite error opening chain.db: " + db_err;
        return rep;
    }

    const std::string now_ts = current_iso8601_utc();

    // Register or update source
    std::int64_t source_id = 0;
    {
        common::SqliteStmt ins(db.get(),
            "INSERT INTO sources(source_key, interval_name, last_checked_at) VALUES(?1, ?2, ?3) "
            "ON CONFLICT(source_key) DO UPDATE SET interval_name=excluded.interval_name, "
            "last_checked_at=excluded.last_checked_at;");
        ins.bind_text(1, url_or_dir);
        ins.bind_text(2, interval);
        ins.bind_text(3, now_ts);
        ins.step();

        common::SqliteStmt sel(db.get(), "SELECT id FROM sources WHERE source_key=?1;");
        sel.bind_text(1, url_or_dir);
        if (sel.step() == SQLITE_ROW) source_id = sel.col_int64(0);
    }

    struct PendingInput {
        std::string filename;
        std::string ext;
        std::string raw_bytes;
        std::string sha256;
        ExtractedDocument doc;
        std::vector<std::string> page_texts;
    };
    std::vector<PendingInput> candidates;

    if (url_or_dir.rfind("http://", 0) == 0 || url_or_dir.rfind("https://", 0) == 0) {
        FetchOptions fo;
        const auto fetched = fetch_url(std::string(url_or_dir), fo);
        if (!fetched.ok() || fetched.body.empty()) {
            rep.error = "Failed fetching URL: " + fetched.error;
            return rep;
        }
        PendingInput pi;
        pi.ext = (intel::looks_like_pdf(fetched.body) ||
                  fetched.content_type.find("pdf") != std::string::npos) ? ".pdf" : ".html";
        pi.filename = std::filesystem::path(url_or_dir).filename().string();
        if (pi.filename.empty()) pi.filename = "tracked_source" + pi.ext;
        pi.raw_bytes = fetched.body;
        pi.sha256 = common::sha256_hex(pi.raw_bytes);
        if (pi.ext == ".pdf") {
            intel::PdfExtractionInfo pinfo;
            pi.doc = intel::extract_document_from_pdf(pi.raw_bytes, &pinfo);
            pi.page_texts = std::move(pinfo.page_texts);
        } else {
            pi.doc = extract_document_from_html(pi.raw_bytes);
            if (!pi.doc.text.empty()) pi.page_texts.push_back(pi.doc.text);
        }
        if (pi.doc.title.empty()) pi.doc.title = pi.filename;
        candidates.push_back(std::move(pi));
    } else {
        const std::filesystem::path inp(url_or_dir);
        std::vector<std::filesystem::path> files;
        if (std::filesystem::is_directory(inp, ec)) {
            for (const auto& e : std::filesystem::directory_iterator(inp, ec)) {
                if (e.is_regular_file(ec) && is_supported_doc(e.path())) {
                    files.push_back(e.path());
                }
            }
            std::sort(files.begin(), files.end(), natural_path_less);
        } else if (std::filesystem::is_regular_file(inp, ec)) {
            files.push_back(inp);
        } else {
            rep.error = "Tracked path not found: " + std::string(url_or_dir);
            return rep;
        }

        if (max_versions > 0 && files.size() > max_versions) {
            files.erase(files.begin(), files.end() - static_cast<std::ptrdiff_t>(max_versions));
        }

        for (const auto& fp : files) {
            const auto loaded = common::load_local_document(fp);
            if (!loaded.ok) continue;
            PendingInput pi;
            pi.filename = fp.filename().string();
            pi.ext = loaded.extension.empty() ? ".pdf" : loaded.extension;
            pi.raw_bytes = loaded.raw_bytes;
            pi.sha256 = loaded.sha256;
            pi.doc = loaded.doc;
            pi.page_texts = loaded.page_texts;
            candidates.push_back(std::move(pi));
        }
    }

    int next_version_num = 1;
    {
        common::SqliteStmt max_v(db.get(),
            "SELECT COALESCE(MAX(version_num), 0) FROM versions WHERE source_id=?1;");
        max_v.bind_int64(1, source_id);
        if (max_v.step() == SQLITE_ROW) {
            next_version_num = static_cast<int>(max_v.col_int64(0)) + 1;
        }
    }

    // Ingest only versions whose SHA-256 hash has not been recorded for this source
    for (const auto& pi : candidates) {
        common::SqliteStmt exists_stmt(db.get(),
            "SELECT id FROM versions WHERE source_id=?1 AND doc_hash=?2;");
        exists_stmt.bind_int64(1, source_id);
        exists_stmt.bind_text(2, pi.sha256);
        if (exists_stmt.step() == SQLITE_ROW) {
            continue;
        }

        const std::filesystem::path stored_path = corpus_dir / (pi.sha256 + pi.ext);
        if (!std::filesystem::exists(stored_path, ec)) {
            std::ofstream ofs(stored_path, std::ios::binary | std::ios::trunc);
            if (ofs.is_open()) {
                ofs.write(pi.raw_bytes.data(), static_cast<std::streamsize>(pi.raw_bytes.size()));
            }
        }

        common::SqliteStmt ins_v(db.get(),
            "INSERT INTO versions(source_id, version_num, doc_hash, filename, stored_path, "
            "title, published_at, word_count, ingested_at, doc_text) "
            "VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10);");
        ins_v.bind_int64(1, source_id);
        ins_v.bind_int64(2, next_version_num);
        ins_v.bind_text(3, pi.sha256);
        ins_v.bind_text(4, pi.filename);
        ins_v.bind_text(5, stored_path.string());
        ins_v.bind_text(6, pi.doc.title);
        ins_v.bind_text(7, pi.doc.published_at);
        ins_v.bind_int64(8, static_cast<std::int64_t>(pi.doc.word_count));
        ins_v.bind_text(9, now_ts);
        ins_v.bind_text(10, pi.doc.text);
        if (ins_v.step() == SQLITE_DONE) {
            const std::int64_t vid = db.last_insert_rowid();
            const auto clauses = extract_clause_metrics(pi.doc.text, pi.page_texts);
            common::SqliteStmt ins_c(db.get(),
                "INSERT INTO clause_values(version_id, clause_key, section_id, num_value, raw_value, unit, snippet) "
                "VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7);");
            for (const auto& cm : clauses) {
                ins_c.reset();
                ins_c.bind_int64(1, vid);
                ins_c.bind_text(2, cm.key);
                ins_c.bind_text(3, cm.section_id);
                ins_c.bind_double(4, cm.value);
                ins_c.bind_text(5, cm.raw_value);
                ins_c.bind_text(6, cm.unit);
                ins_c.bind_text(7, cm.snippet);
                ins_c.step();
            }
            ++rep.versions_ingested;
            ++next_version_num;
        }
    }

    // Load all tracked versions for this source in ascending order
    struct StoredVer {
        std::int64_t id = 0;
        TrackedVersionRecord meta;
        std::string text;
    };
    std::vector<StoredVer> all_vers;
    {
        common::SqliteStmt q_v(db.get(),
            "SELECT id, version_num, doc_hash, filename, stored_path, title, published_at, "
            "word_count, ingested_at, doc_text FROM versions WHERE source_id=?1 "
            "ORDER BY version_num ASC;");
        q_v.bind_int64(1, source_id);
        while (q_v.step() == SQLITE_ROW) {
            StoredVer sv;
            sv.id = q_v.col_int64(0);
            sv.meta.version_num = static_cast<int>(q_v.col_int64(1));
            sv.meta.doc_hash = q_v.col_text(2);
            sv.meta.filename = q_v.col_text(3);
            sv.meta.stored_path = q_v.col_text(4);
            sv.meta.title = q_v.col_text(5);
            sv.meta.published_at = q_v.col_text(6);
            sv.meta.word_count = static_cast<std::size_t>(q_v.col_int64(7));
            sv.meta.ingested_at = q_v.col_text(8);
            sv.text = q_v.col_text(9);
            rep.versions.push_back(sv.meta);
            all_vers.push_back(std::move(sv));
        }
    }

    if (all_vers.empty()) {
        rep.error = "No readable versions found for '" + std::string(url_or_dir) + "'.";
        return rep;
    }

    // Compute pairwise diffs (v_{n-1} -> v_n) reusing intel::build_corpus_snapshot + compute_corpus_diffs
    for (std::size_t i = 1; i < all_vers.size(); ++i) {
        auto make_snap = [&](const StoredVer& sv) {
            CorpusDocumentInput ci;
            ci.url = "tracked://" + rep.source_key;
            ci.fetch_ok = true;
            ci.document.title = sv.meta.title;
            ci.document.published_at = sv.meta.published_at;
            ci.document.text = sv.text;
            ci.document.word_count = sv.meta.word_count;
            ci.patterns = extract_document_patterns(ci.url, rep.source_key, ci.document);
            return intel::build_corpus_snapshot(rep.source_key, sv.meta.ingested_at, {ci});
        };

        const auto prev_snap = make_snap(all_vers[i - 1u]);
        const auto cur_snap = make_snap(all_vers[i]);
        const auto diffs = intel::compute_corpus_diffs(prev_snap, cur_snap);

        VersionTransition tr;
        tr.from_version = all_vers[i - 1u].meta.version_num;
        tr.to_version = all_vers[i].meta.version_num;
        tr.from_hash = all_vers[i - 1u].meta.doc_hash;
        tr.to_hash = all_vers[i].meta.doc_hash;
        tr.to_filename = all_vers[i].meta.filename;
        if (!diffs.empty()) {
            tr.added_metrics = diffs[0].added_metrics;
            tr.removed_metrics = diffs[0].removed_metrics;
            tr.added_clauses = diffs[0].added_sentences;
            tr.removed_clauses = diffs[0].removed_sentences;
        }

        common::SqliteStmt ins_t(db.get(),
            "INSERT OR IGNORE INTO transitions(source_id, from_version, to_version, from_hash, to_hash, "
            "added_metrics, removed_metrics, transition_at) VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8);");
        ins_t.bind_int64(1, source_id);
        ins_t.bind_int64(2, tr.from_version);
        ins_t.bind_int64(3, tr.to_version);
        ins_t.bind_text(4, tr.from_hash);
        ins_t.bind_text(5, tr.to_hash);
        ins_t.bind_text(6, join_pipe(tr.added_metrics));
        ins_t.bind_text(7, join_pipe(tr.removed_metrics));
        ins_t.bind_text(8, all_vers[i].meta.ingested_at);
        ins_t.step();

        rep.transitions.push_back(std::move(tr));
    }

    // Build cross-version clause trend summaries + anomaly flags
    struct SeriesAccum {
        std::string section_id;
        std::string unit;
        std::vector<ClausePoint> points;
    };
    std::map<std::string, SeriesAccum> series_map;
    {
        common::SqliteStmt q_c(db.get(),
            "SELECT v.version_num, c.clause_key, c.section_id, c.num_value, c.raw_value, c.unit, c.snippet "
            "FROM clause_values c JOIN versions v ON c.version_id = v.id "
            "WHERE v.source_id=?1 ORDER BY v.version_num ASC;");
        q_c.bind_int64(1, source_id);
        while (q_c.step() == SQLITE_ROW) {
            const int vnum = static_cast<int>(q_c.col_int64(0));
            const std::string ckey = q_c.col_text(1);
            auto& acc = series_map[ckey];
            if (acc.section_id.empty()) {
                acc.section_id = q_c.col_text(2);
                acc.unit = q_c.col_text(5);
            }
            ClausePoint pt;
            pt.version_num = vnum;
            pt.value = q_c.col_double(3);
            pt.raw_value = q_c.col_text(4);
            pt.unit = q_c.col_text(5);
            pt.snippet = q_c.col_text(6);
            acc.points.push_back(std::move(pt));
        }
    }

    for (auto& [ckey, acc] : series_map) {
        if (acc.points.size() >= 2u) {
            rep.trends.push_back(
                analyze_clause_series(ckey, acc.section_id, acc.unit, std::move(acc.points)));
        }
    }

    // LLM called ONLY for narrative explanation of deterministic trends & anomalies
    if (llm != nullptr && !llm->model.empty() && !rep.trends.empty()) {
        std::ostringstream prompt;
        prompt << "Explain the following regulatory version trajectories and >2-sigma anomalies strictly using the values provided:\n\n";
        for (const auto& t : rep.trends) {
            prompt << "- " << t.clause_key << " (" << trajectory_to_string(t.trajectory) << "): ";
            for (std::size_t i = 0; i < t.points.size(); ++i) {
                if (i > 0) prompt << " -> ";
                prompt << "v" << t.points[i].version_num << "=" << t.points[i].raw_value;
            }
            if (t.anomaly_flagged) {
                prompt << " | ANOMALY at v" << t.anomaly_version << ": " << t.anomaly_reason;
            }
            prompt << '\n';
        }
        const auto res = generate_llm_completion(
            "You are a concise regulatory trend analyst. Summarize the deterministic trends and anomalies in 3-5 bullet points without inventing values.",
            prompt.str(),
            *llm);
        if (res.ok) {
            rep.llm_narrative = res.content;
        }
    }

    rep.ok = true;
    return rep;
}

std::string serialize_transitions_jsonl(const ChainTrackReport& report) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2);
    for (const auto& tr : report.transitions) {
        oss << '{'
            << "\"source\":\"" << json_escape(report.source_key) << "\","
            << "\"from_version\":" << tr.from_version << ','
            << "\"to_version\":" << tr.to_version << ','
            << "\"from_hash\":\"" << json_escape(tr.from_hash) << "\","
            << "\"to_hash\":\"" << json_escape(tr.to_hash) << "\","
            << "\"to_filename\":\"" << json_escape(tr.to_filename) << "\","
            << "\"added_metrics\":[";
        for (std::size_t i = 0; i < tr.added_metrics.size(); ++i) {
            if (i > 0) oss << ',';
            oss << '"' << json_escape(tr.added_metrics[i]) << '"';
        }
        oss << "],\"removed_metrics\":[";
        for (std::size_t i = 0; i < tr.removed_metrics.size(); ++i) {
            if (i > 0) oss << ',';
            oss << '"' << json_escape(tr.removed_metrics[i]) << '"';
        }
        oss << "],\"anomalies_at_version\":[";
        bool first_anom = true;
        for (const auto& t : report.trends) {
            if (t.anomaly_flagged && t.anomaly_version == tr.to_version) {
                if (!first_anom) oss << ',';
                first_anom = false;
                oss << "{\"clause\":\"" << json_escape(t.clause_key) << "\","
                    << "\"trajectory\":\"" << json_escape(trajectory_to_string(t.trajectory)) << "\","
                    << "\"z_score\":" << t.z_score << ','
                    << "\"reason\":\"" << json_escape(t.anomaly_reason) << "\"}";
            }
        }
        oss << "]}\n";
    }
    return oss.str();
}

std::string render_chain_markdown_report(const ChainTrackReport& report) {
    std::ostringstream md;
    md << std::fixed << std::setprecision(2);
    md << "# Temporal Chain Trajectory Report: `" << report.source_key << "`\n\n";
    md << "> **Tracked Versions:** `" << report.versions.size() << "`"
       << " | **Transitions:** `" << report.transitions.size() << "`"
       << " | **Tracked Clauses:** `" << report.trends.size() << "`\n\n";

    md << "## Version History\n\n"
       << "| Version | File | SHA-256 (prefix) | Words |\n"
       << "| --- | --- | --- | --- |\n";
    for (const auto& v : report.versions) {
        md << "| v" << v.version_num
           << " | " << v.filename
           << " | `" << v.doc_hash.substr(0, 12) << "`"
           << " | " << v.word_count << " |\n";
    }

    md << "\n## Clause Trajectory & Anomaly Summary\n\n";
    if (report.trends.empty()) {
        md << "_No recurring numeric clauses tracked across >= 2 versions._\n\n";
    } else {
        md << "| Clause / Metric | Section | Trajectory | Sequence | Anomaly |\n"
           << "| --- | --- | --- | --- | --- |\n";
        for (const auto& t : report.trends) {
            std::ostringstream seq;
            for (std::size_t i = 0; i < t.points.size(); ++i) {
                if (i > 0) seq << " -> ";
                seq << t.points[i].raw_value;
            }
            md << "| " << t.clause_key
               << " | " << t.section_id
               << " | `" << trajectory_to_string(t.trajectory) << "`"
               << " | " << seq.str()
               << " | " << (t.anomaly_flagged ? ("**ANOMALY (v" + std::to_string(t.anomaly_version) + ", z=" +
                                                 std::to_string(t.z_score).substr(0, 4) + ")**") : "Normal")
               << " |\n";
        }
        md << "\n### Flagged Anomalies (>2-sigma)\n\n";
        bool any = false;
        for (const auto& t : report.trends) {
            if (!t.anomaly_flagged) continue;
            any = true;
            md << "- **ANOMALY** `" << t.clause_key << "` at **v" << t.anomaly_version
               << "**: " << t.anomaly_reason << '\n';
        }
        if (!any) {
            md << "- None detected.\n";
        }
    }

    if (!report.llm_narrative.empty()) {
        md << "\n## LLM Trend Narrative\n\n" << report.llm_narrative << "\n";
    }
    return md.str();
}

int run_chain_cli(int argc, char* argv[]) {
    // Expect: cscrape chain track <url_or_dir> [options] (also accept `cscrape chain <url_or_dir>`)
    int arg_start = 1;
    if (argc >= 2 && std::string_view(argv[1]) == "track") {
        arg_start = 2;
    }

    std::string target;
    std::string interval = "weekly";
    std::size_t versions_limit = 0;
    std::filesystem::path state_dir = ".cscrape";
    std::filesystem::path output_jsonl;
    std::filesystem::path md_out;
    LlmConfig llm;

    for (int i = arg_start; i < argc; ++i) {
        const std::string_view arg = argv[i];
        auto next_val = [&](const char* f) -> const char* {
            if (i + 1 >= argc) {
                std::cerr << "Error: Missing value for " << f << '\n';
                return nullptr;
            }
            return argv[++i];
        };
        if (arg == "-h" || arg == "--help") {
            std::cerr << "Usage: cscrape chain track <url_or_dir> [--interval weekly] [--versions N] "
                      << "[--db-dir .cscrape] [--output transitions.jsonl] [--md-out trajectory.md] [--llm <model>]\n";
            return 0;
        } else if (arg == "--interval") {
            const char* v = next_val(argv[i]);
            if (!v) return 1;
            interval = v;
        } else if (arg == "--versions" || arg == "-n") {
            const char* v = next_val(argv[i]);
            if (!v) return 1;
            try {
                versions_limit = static_cast<std::size_t>(std::stoul(v));
            } catch (...) {
                std::cerr << "Error: Invalid --versions value\n";
                return 1;
            }
        } else if (arg == "--db-dir") {
            const char* v = next_val(argv[i]);
            if (!v) return 1;
            state_dir = v;
        } else if (arg == "--output" || arg == "-o") {
            const char* v = next_val(argv[i]);
            if (!v) return 1;
            output_jsonl = v;
        } else if (arg == "--md-out") {
            const char* v = next_val(argv[i]);
            if (!v) return 1;
            md_out = v;
        } else if (arg == "--llm" || arg == "--model") {
            const char* v = next_val(argv[i]);
            if (!v) return 1;
            llm.model = v;
        } else if (arg == "--llm-url") {
            const char* v = next_val(argv[i]);
            if (!v) return 1;
            llm.endpoint_url = v;
        } else if (target.empty() && !arg.empty() && arg.front() != '-') {
            target = std::string(arg);
        } else {
            std::cerr << "Error: Unknown argument '" << arg << "'\n";
            return 1;
        }
    }

    if (target.empty()) {
        std::cerr << "Error: <url_or_dir> is required for `cscrape chain track`.\n";
        return 1;
    }

    const auto rep = track_document_chain(
        target, interval, versions_limit, state_dir, llm.model.empty() ? nullptr : &llm);
    if (!rep.ok) {
        std::cerr << "Error: " << rep.error << '\n';
        return 1;
    }

    const std::string jsonl = serialize_transitions_jsonl(rep);
    const std::string md = render_chain_markdown_report(rep);

    if (!output_jsonl.empty()) {
        if (output_jsonl.has_parent_path()) {
            std::error_code ec;
            std::filesystem::create_directories(output_jsonl.parent_path(), ec);
        }
        std::ofstream ofs(output_jsonl, std::ios::trunc);
        ofs << jsonl;
    }
    if (!md_out.empty()) {
        if (md_out.has_parent_path()) {
            std::error_code ec;
            std::filesystem::create_directories(md_out.parent_path(), ec);
        }
        std::ofstream ofs(md_out, std::ios::trunc);
        ofs << md;
    } else {
        std::cout << md;
    }
    if (output_jsonl.empty() && !jsonl.empty()) {
        std::cout << "\n---\nTransitions JSONL:\n" << jsonl;
    }
    return 0;
}

} // namespace chain
