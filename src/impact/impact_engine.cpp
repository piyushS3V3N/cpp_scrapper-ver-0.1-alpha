#include "impact_engine.h"

#include "common/doc_loader.h"
#include "common/ml_export.h"
#include "common/sqlite_raii.h"
#include "metal_ml/metal_ml.h"
#include "pattern_analysis/pattern_analysis.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <regex>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace impact {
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

bool is_supported_doc(const std::filesystem::path& p) {
    const std::string ext = to_lower_ascii(p.extension().string());
    return ext == ".pdf" || ext == ".html" || ext == ".htm" || ext == ".txt" || ext == ".md";
}

bool ensure_corpus_schema(const common::SqliteDb& db, std::string* err = nullptr) {
    static constexpr const char* kSchema = R"SQL(
        CREATE TABLE IF NOT EXISTS documents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            path TEXT UNIQUE NOT NULL,
            filename TEXT NOT NULL,
            doc_hash TEXT NOT NULL,
            title TEXT NOT NULL,
            published_at TEXT NOT NULL,
            doc_text TEXT NOT NULL,
            indexed_at TEXT NOT NULL
        );
        CREATE VIRTUAL TABLE IF NOT EXISTS documents_fts USING fts5(
            doc_id UNINDEXED,
            title,
            path,
            content,
            tokenize='porter unicode61'
        );
        CREATE TABLE IF NOT EXISTS doc_terms (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            doc_id INTEGER NOT NULL REFERENCES documents(id),
            term_type TEXT NOT NULL,
            key_text TEXT NOT NULL,
            num_value REAL NOT NULL,
            has_number INTEGER NOT NULL,
            unit TEXT NOT NULL,
            context TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_doc_terms_key ON doc_terms(key_text);
        CREATE TABLE IF NOT EXISTS doc_embeddings (
            doc_id INTEGER PRIMARY KEY REFERENCES documents(id),
            model_name TEXT NOT NULL,
            vector_json TEXT NOT NULL
        );
    )SQL";
    return db.exec(kSchema, err);
}

std::string normalize_fts_query(std::string_view raw) {
    std::vector<std::string> toks;
    std::string cur;
    for (char ch : raw) {
        if (std::isalnum(static_cast<unsigned char>(ch))) {
            cur.push_back(ch);
        } else if (!cur.empty()) {
            if (cur.size() >= 2) toks.push_back(std::move(cur));
            cur.clear();
        }
    }
    if (!cur.empty() && cur.size() >= 2) toks.push_back(std::move(cur));
    if (toks.empty()) return {};
    std::ostringstream oss;
    oss << '"';
    for (std::size_t i = 0; i < toks.size(); ++i) {
        if (i > 0) oss << ' ';
        oss << toks[i];
    }
    oss << '"';
    return oss.str();
}

std::string make_obligation_subject(std::string_view line) {
    const std::string low = to_lower_ascii(line);
    static constexpr const char* kStop[] = {
        "the", "and", "for", "with", "that", "from", "shall", "must", "not",
        "exceed", "within", "days", "later", "than", "under", "this", "circular"
    };
    std::unordered_set<std::string> stop_set(std::begin(kStop), std::end(kStop));
    std::vector<std::string> words;
    std::string cur;
    for (char ch : low) {
        if (std::isalpha(static_cast<unsigned char>(ch))) {
            cur.push_back(ch);
        } else if (!cur.empty()) {
            if (cur.size() >= 3 && stop_set.count(cur) == 0u && words.size() < 4) {
                words.push_back(cur);
            }
            cur.clear();
        }
    }
    if (!cur.empty() && cur.size() >= 3 && stop_set.count(cur) == 0u && words.size() < 4) {
        words.push_back(cur);
    }
    std::string out;
    for (std::size_t i = 0; i < words.size(); ++i) {
        if (i > 0) out.push_back(' ');
        out += words[i];
    }
    return out;
}

double jaccard_words(std::string_view a, std::string_view b) {
    auto to_set = [](std::string_view s) {
        std::unordered_set<std::string> set;
        std::string cur;
        for (char c : s) {
            if (std::isalnum(static_cast<unsigned char>(c))) cur.push_back(c);
            else if (!cur.empty()) { set.insert(std::move(cur)); cur.clear(); }
        }
        if (!cur.empty()) set.insert(std::move(cur));
        return set;
    };
    const auto sa = to_set(a);
    const auto sb = to_set(b);
    if (sa.empty() || sb.empty()) return 0.0;
    const std::size_t inter = static_cast<std::size_t>(std::count_if(
        sa.begin(), sa.end(), [&sb](const std::string& w) { return sb.count(w) > 0u; }));
    return static_cast<double>(inter) / static_cast<double>(sa.size() + sb.size() - inter);
}

void add_unique_term(
    DocumentFeatures& feat,
    std::unordered_set<std::string>& dedup,
    RegulatoryTerm term) {
    const std::string key = term.term_type + "|" + to_lower_ascii(term.key_text);
    if (dedup.insert(key).second) {
        feat.terms.push_back(std::move(term));
    }
}

} // namespace

DocumentFeatures extract_regulatory_features(
    std::string_view doc_id,
    std::string_view path,
    std::string_view title,
    std::string_view doc_hash,
    std::string_view text) {
    DocumentFeatures feat;
    feat.doc_id = std::string(doc_id);
    feat.path = std::string(path);
    feat.filename = std::filesystem::path(path).filename().string();
    feat.title = title.empty() ? feat.filename : std::string(title);
    feat.doc_hash = std::string(doc_hash);

    // 1. Indian regulatory body detection (SEBI, RBI, IFSCA, NPCI)
    static constexpr const char* kRegulators[] = {"SEBI", "RBI", "IFSCA", "NPCI", "IRDAI", "PFRDA"};
    for (const char* reg : kRegulators) {
        if (text.find(reg) != std::string_view::npos) {
            feat.regulators.emplace_back(reg);
        }
    }

    std::unordered_set<std::string> dedup;
    const std::string text_str(text);

    // 2. Circular & section numbers (Indian regulatory patterns)
    static const std::regex kCircularRx(
        R"((?:(?:SEBI|RBI|IFSCA|NPCI)(?:/[A-Za-z0-9._-]+){1,5}|(?:Circular|Master Direction|Section|Regulation|Clause|Annexure)\s+(?:No\.?\s*)?[A-Za-z0-9./()-]{1,18}))",
        std::regex_constants::ECMAScript);
    for (std::sregex_iterator it(text_str.begin(), text_str.end(), kCircularRx), end;
         it != end && feat.terms.size() < 80; ++it) {
        const std::string m = std::string(trim_sv(it->str()));
        if (m.size() < 4) continue;
        RegulatoryTerm t;
        t.term_type = (m.find('/') != std::string::npos || m.rfind("Circular", 0) == 0 ||
                       m.rfind("Master", 0) == 0) ? "circular_ref" : "section_ref";
        t.key_text = m;
        t.context = m;
        add_unique_term(feat, dedup, std::move(t));
    }

    // 3. Defined terms: "Term" means ... / 'Term' shall mean ... / (hereinafter referred to as "Term")
    static const std::regex kDefinedRx(
        "[\"\xE2\x80\x9C]([A-Z][A-Za-z0-9 /-]{2,42})[\"\xE2\x80\x9D]\\s+(?:means|shall mean|refers to|denotes)",
        std::regex_constants::ECMAScript);
    for (std::sregex_iterator it(text_str.begin(), text_str.end(), kDefinedRx), end;
         it != end && feat.terms.size() < 120; ++it) {
        const std::string term_name = std::string(trim_sv((*it)[1].str()));
        if (term_name.size() < 3) continue;
        RegulatoryTerm t;
        t.term_type = "defined_term";
        t.key_text = term_name;
        t.context = std::string(trim_sv(it->str()));
        add_unique_term(feat, dedup, std::move(t));
    }

    static const std::regex kHereinafterRx(
        R"(referred to as\s+["']([A-Za-z0-9 /-]{2,42})["'])",
        std::regex_constants::ECMAScript | std::regex_constants::icase);
    for (std::sregex_iterator it(text_str.begin(), text_str.end(), kHereinafterRx), end;
         it != end && feat.terms.size() < 140; ++it) {
        const std::string term_name = std::string(trim_sv((*it)[1].str()));
        if (term_name.size() < 2) continue;
        RegulatoryTerm t;
        t.term_type = "defined_term";
        t.key_text = term_name;
        t.context = std::string(trim_sv(it->str()));
        add_unique_term(feat, dedup, std::move(t));
    }

    // Common capitalized regulatory key concepts when explicit quote syntax isn't used
    static constexpr const char* kConceptTerms[] = {
        "Net Owned Fund", "Capital Adequacy", "CRAR", "Tier 1 Capital", "Liquidity Coverage Ratio",
        "LCR", "Payment Aggregator", "UPI AutoPay", "Prepaid Payment Instrument", "Escrow Account",
        "Digital Lending", "KYC", "NBFC-UL", "NBFC-ML", "Scale Based Regulation"
    };
    const std::string lower_full = to_lower_ascii(text);
    for (const char* concept_term : kConceptTerms) {
        if (lower_full.find(to_lower_ascii(concept_term)) != std::string::npos) {
            RegulatoryTerm t;
            t.term_type = "defined_term";
            t.key_text = concept_term;
            t.context = concept_term;
            add_unique_term(feat, dedup, std::move(t));
        }
    }

    // 4. Obligation phrases + numeric thresholds ("shall not exceed X%", "within N days", "not later than")
    static const std::regex kObligRx(
        R"((?:shall not exceed|within|not later than|at least|minimum(?: of)?|capped at|raised to|reduced to)\s+(?:Rs\.?\s*|INR\s*)?([0-9]+(?:\.[0-9]+)?)\s*(%|percent|bps|basis points|days|months|years|crore|crores|lakh|lakhs)?)",
        std::regex_constants::ECMAScript | std::regex_constants::icase);

    std::size_t line_pos = 0;
    while (line_pos < text.size() && feat.terms.size() < 200) {
        std::size_t nl = text.find('\n', line_pos);
        if (nl == std::string_view::npos) nl = text.size();
        const std::string line(trim_sv(text.substr(line_pos, nl - line_pos)));
        line_pos = nl + 1;
        if (line.size() < 12) continue;

        std::smatch m;
        if (std::regex_search(line, m, kObligRx)) {
            double val = 0.0;
            bool has_num = false;
            try {
                val = std::stod(m[1].str());
                has_num = true;
            } catch (...) {
                has_num = false;
            }
            RegulatoryTerm t;
            t.term_type = "obligation";
            t.key_text = make_obligation_subject(line);
            if (t.key_text.empty()) t.key_text = m.str();
            t.num_value = val;
            t.has_number = has_num;
            t.unit = to_lower_ascii(trim_sv(m[2].str()));
            if (t.unit == "percent") t.unit = "%";
            if (t.unit == "crores") t.unit = "crore";
            if (t.unit == "lakhs") t.unit = "lakh";
            t.context = line.substr(0, std::min<std::size_t>(line.size(), 180));
            add_unique_term(feat, dedup, std::move(t));
        }
    }

    return feat;
}

ImpactReport analyze_cross_document_impact(
    const std::filesystem::path& new_doc_path,
    const std::filesystem::path& corpus_dir,
    const std::filesystem::path& state_dir,
    const LlmConfig* llm) {
    ImpactReport rep;

    const auto loaded_new = common::load_local_document(new_doc_path);
    if (!loaded_new.ok) {
        rep.error = loaded_new.error;
        return rep;
    }

    std::error_code ec;
    const std::string new_canon = std::filesystem::weakly_canonical(new_doc_path, ec).string();
    const std::string new_path_str = new_canon.empty() ? new_doc_path.string() : new_canon;

    rep.new_doc = extract_regulatory_features(
        "new_doc", new_path_str, loaded_new.doc.title, loaded_new.sha256, loaded_new.doc.text);

    GraphNode new_node;
    new_node.id = "new_doc";
    new_node.label = loaded_new.doc.title;
    new_node.path = new_path_str;
    new_node.role = "new_doc";
    new_node.regulators = rep.new_doc.regulators;
    rep.nodes.push_back(std::move(new_node));

    const std::filesystem::path db_path = state_dir / "corpus.db";
    common::SqliteDb db;
    std::string db_err;
    if (!db.open(db_path, &db_err) || !ensure_corpus_schema(db, &db_err)) {
        rep.error = "SQLite error opening corpus.db: " + db_err;
        return rep;
    }

    // Collect & index corpus documents into SQLite FTS5
    std::vector<std::filesystem::path> corpus_files;
    if (std::filesystem::is_directory(corpus_dir, ec)) {
        for (const auto& entry : std::filesystem::recursive_directory_iterator(corpus_dir, ec)) {
            if (entry.is_regular_file(ec) && is_supported_doc(entry.path())) {
                const std::string cand_canon = std::filesystem::weakly_canonical(entry.path(), ec).string();
                if (cand_canon != new_path_str) {
                    corpus_files.push_back(entry.path());
                }
            }
        }
    } else if (std::filesystem::is_regular_file(corpus_dir, ec)) {
        corpus_files.push_back(corpus_dir);
    } else {
        rep.error = "Corpus directory not found: " + corpus_dir.string();
        return rep;
    }
    std::sort(corpus_files.begin(), corpus_files.end());

    const std::string now_ts = current_iso8601_utc();
    for (const auto& fp : corpus_files) {
        const auto doc = common::load_local_document(fp);
        if (!doc.ok) continue;
        const std::string fp_canon = std::filesystem::weakly_canonical(fp, ec).string();
        const std::string fp_str = fp_canon.empty() ? fp.string() : fp_canon;

        bool same_hash_exists = false;
        {
            common::SqliteStmt chk(db.get(), "SELECT id, doc_hash FROM documents WHERE path=?1;");
            chk.bind_text(1, fp_str);
            if (chk.step() == SQLITE_ROW && chk.col_text(1) == doc.sha256) {
                same_hash_exists = true;
            }
        }
        if (!same_hash_exists) {
            common::SqliteStmt del_old_fts(db.get(),
                "DELETE FROM documents_fts WHERE doc_id IN (SELECT id FROM documents WHERE path=?1);");
            del_old_fts.bind_text(1, fp_str);
            del_old_fts.step();

            common::SqliteStmt del_old_terms(db.get(),
                "DELETE FROM doc_terms WHERE doc_id IN (SELECT id FROM documents WHERE path=?1);");
            del_old_terms.bind_text(1, fp_str);
            del_old_terms.step();

            common::SqliteStmt del_old_doc(db.get(), "DELETE FROM documents WHERE path=?1;");
            del_old_doc.bind_text(1, fp_str);
            del_old_doc.step();

            common::SqliteStmt ins_d(db.get(),
                "INSERT INTO documents(path, filename, doc_hash, title, published_at, doc_text, indexed_at) "
                "VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7);");
            ins_d.bind_text(1, fp_str);
            ins_d.bind_text(2, fp.filename().string());
            ins_d.bind_text(3, doc.sha256);
            ins_d.bind_text(4, doc.doc.title);
            ins_d.bind_text(5, doc.doc.published_at);
            ins_d.bind_text(6, doc.doc.text);
            ins_d.bind_text(7, now_ts);
            if (ins_d.step() == SQLITE_DONE) {
                const std::int64_t did = db.last_insert_rowid();
                common::SqliteStmt ins_fts(db.get(),
                    "INSERT INTO documents_fts(doc_id, title, path, content) VALUES(?1, ?2, ?3, ?4);");
                ins_fts.bind_int64(1, did);
                ins_fts.bind_text(2, doc.doc.title);
                ins_fts.bind_text(3, fp_str);
                ins_fts.bind_text(4, doc.doc.text);
                ins_fts.step();

                const auto feat = extract_regulatory_features(
                    std::to_string(did), fp_str, doc.doc.title, doc.sha256, doc.doc.text);
                common::SqliteStmt ins_t(db.get(),
                    "INSERT INTO doc_terms(doc_id, term_type, key_text, num_value, has_number, unit, context) "
                    "VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7);");
                for (const auto& t : feat.terms) {
                    ins_t.reset();
                    ins_t.bind_int64(1, did);
                    ins_t.bind_text(2, t.term_type);
                    ins_t.bind_text(3, t.key_text);
                    ins_t.bind_double(4, t.num_value);
                    ins_t.bind_int64(5, t.has_number ? 1 : 0);
                    ins_t.bind_text(6, t.unit);
                    ins_t.bind_text(7, t.context);
                    ins_t.step();
                }

                // Store lightweight normalized TF signature vector in SQLite doc_embeddings table
                std::array<double, 64> emb_vec{};
                std::string cur_tok;
                for (char ch : doc.doc.text) {
                    const auto uc = static_cast<unsigned char>(ch);
                    if (std::isalnum(uc)) {
                        cur_tok.push_back(static_cast<char>(std::tolower(uc)));
                    } else if (!cur_tok.empty()) {
                        if (cur_tok.size() >= 3) {
                            std::size_t h = 14695981039346656037ULL;
                            for (char tc : cur_tok) {
                                h ^= static_cast<unsigned char>(tc);
                                h *= 1099511628211ULL;
                            }
                            emb_vec[h % emb_vec.size()] += 1.0;
                        }
                        cur_tok.clear();
                    }
                }
                const double norm = std::sqrt(std::accumulate(
                    emb_vec.begin(), emb_vec.end(), 0.0,
                    [](double acc, double v) { return acc + v * v; }));
                std::ostringstream vj;
                vj << '[' << std::setprecision(4);
                for (std::size_t j = 0; j < emb_vec.size(); ++j) {
                    if (j > 0) vj << ',';
                    vj << (norm > 0.0 ? (emb_vec[j] / norm) : 0.0);
                }
                vj << ']';
                common::SqliteStmt ins_e(db.get(),
                    "INSERT OR REPLACE INTO doc_embeddings(doc_id, model_name, vector_json) VALUES(?1, ?2, ?3);");
                ins_e.bind_int64(1, did);
                ins_e.bind_text(2, "hashed-tf-64");
                ins_e.bind_text(3, vj.str());
                ins_e.step();
            }
        }
        ++rep.corpus_docs_indexed;
    }

    // Query indexed corpus for citation overlaps, defined terms, and threshold contradictions
    struct DocMeta {
        std::string id_str;
        std::string filename;
        std::string title;
        std::string path;
    };
    std::unordered_map<std::int64_t, DocMeta> meta_by_id;
    {
        common::SqliteStmt q(db.get(), "SELECT id, filename, title, path FROM documents;");
        while (q.step() == SQLITE_ROW) {
            DocMeta dm;
            const std::int64_t did = q.col_int64(0);
            dm.id_str = "doc_" + std::to_string(did);
            dm.filename = q.col_text(1);
            dm.title = q.col_text(2);
            dm.path = q.col_text(3);
            meta_by_id[did] = std::move(dm);
        }
    }

    std::unordered_set<std::string> seen_edges;
    std::unordered_set<std::int64_t> affected_doc_ids;

    // 1. Check circular_ref, section_ref, and defined_term via SQLite FTS5
    for (const auto& t : rep.new_doc.terms) {
        if (t.term_type != "circular_ref" && t.term_type != "section_ref" && t.term_type != "defined_term") {
            continue;
        }
        const std::string fts_q = normalize_fts_query(t.key_text);
        if (fts_q.empty()) continue;

        common::SqliteStmt q_fts(db.get(),
            "SELECT doc_id FROM documents_fts WHERE documents_fts MATCH ?1 LIMIT 25;");
        q_fts.bind_text(1, fts_q);
        while (q_fts.step() == SQLITE_ROW) {
            const std::int64_t did = q_fts.col_int64(0);
            const auto it = meta_by_id.find(did);
            if (it == meta_by_id.end() || it->second.path == new_path_str) continue;

            const std::string rel = (t.term_type == "defined_term")
                ? "SHARES_DEFINED_TERM"
                : "CITES_SAME_REF";
            const std::string edge_key = it->second.id_str + "|" + rel + "|" + to_lower_ascii(t.key_text);
            if (!seen_edges.insert(edge_key).second) continue;

            affected_doc_ids.insert(did);
            ImpactEdge edge;
            edge.from_id = "new_doc";
            edge.to_id = it->second.id_str;
            edge.to_filename = it->second.filename;
            edge.relation = rel;
            edge.shared_term = t.key_text;
            edge.impact_note = it->second.filename + " references `" + t.key_text +
                               "` (" + t.term_type + "); review alignment with " + rep.new_doc.filename + ".";
            rep.edges.push_back(std::move(edge));
        }
    }

    // 2. Detect numeric obligation threshold inconsistencies across documents
    {
        common::SqliteStmt q_ob(db.get(),
            "SELECT doc_id, key_text, num_value, unit, context FROM doc_terms "
            "WHERE term_type='obligation' AND has_number=1;");
        while (q_ob.step() == SQLITE_ROW) {
            const std::int64_t did = q_ob.col_int64(0);
            const auto it = meta_by_id.find(did);
            if (it == meta_by_id.end() || it->second.path == new_path_str) continue;

            const std::string c_subj = q_ob.col_text(1);
            const double c_val = q_ob.col_double(2);
            const std::string c_unit = q_ob.col_text(3);

            for (const auto& nt : rep.new_doc.terms) {
                if (nt.term_type != "obligation" || !nt.has_number) continue;
                if (!nt.unit.empty() && !c_unit.empty() && nt.unit != c_unit) continue;
                if (jaccard_words(nt.key_text, c_subj) < 0.45) continue;
                if (std::abs(nt.num_value - c_val) <= 1e-6) continue;

                const std::string edge_key = it->second.id_str + "|CONTRADICTS_THRESHOLD|" + to_lower_ascii(nt.key_text);
                if (!seen_edges.insert(edge_key).second) continue;

                affected_doc_ids.insert(did);
                std::ostringstream prev_s, new_s;
                prev_s << c_val << (c_unit.empty() ? "" : (" " + c_unit));
                new_s << nt.num_value << (nt.unit.empty() ? "" : (" " + nt.unit));

                ImpactEdge edge;
                edge.from_id = "new_doc";
                edge.to_id = it->second.id_str;
                edge.to_filename = it->second.filename;
                edge.relation = "CONTRADICTS_THRESHOLD";
                edge.shared_term = nt.key_text;
                edge.previous_value = prev_s.str();
                edge.new_value = new_s.str();
                edge.impact_note = it->second.filename + " sets `" + nt.key_text + "` to `" +
                                   edge.previous_value + "`, inconsistent with new threshold `" +
                                   edge.new_value + "`.";
                rep.edges.push_back(std::move(edge));
            }
        }
    }

    for (std::int64_t did : affected_doc_ids) {
        const auto& dm = meta_by_id[did];
        GraphNode node;
        node.id = dm.id_str;
        node.label = dm.title;
        node.path = dm.path;
        node.role = "corpus_doc";
        rep.nodes.push_back(std::move(node));
    }

    if (llm != nullptr && !llm->model.empty() && !rep.edges.empty()) {
        std::ostringstream prompt;
        prompt << "Summarize the cross-document regulatory impact of \"" << rep.new_doc.title
               << "\" based strictly on these deterministic graph edges:\n\n";
        for (std::size_t i = 0; i < rep.edges.size() && i < 20; ++i) {
            const auto& e = rep.edges[i];
            prompt << "- [" << e.relation << "] " << e.impact_note << '\n';
        }
        const auto res = generate_llm_completion(
            "You are a regulatory impact analyst. Provide a concise executive summary of affected circulars without inventing obligations.",
            prompt.str(),
            *llm);
        if (res.ok) {
            rep.llm_narrative = res.content;
        }
    }

    rep.ok = true;
    return rep;
}

std::string serialize_impact_graph_json(const ImpactReport& report) {
    std::ostringstream oss;
    oss << "{\n"
        << "  \"new_doc\": \"" << json_escape(report.new_doc.filename) << "\",\n"
        << "  \"corpus_docs_indexed\": " << report.corpus_docs_indexed << ",\n"
        << "  \"nodes\": [\n";
    for (std::size_t i = 0; i < report.nodes.size(); ++i) {
        const auto& n = report.nodes[i];
        oss << "    {\"id\":\"" << json_escape(n.id) << "\","
            << "\"label\":\"" << json_escape(n.label) << "\","
            << "\"role\":\"" << json_escape(n.role) << "\","
            << "\"path\":\"" << json_escape(n.path) << "\"}"
            << (i + 1 < report.nodes.size() ? "," : "") << '\n';
    }
    oss << "  ],\n  \"edges\": [\n";
    for (std::size_t i = 0; i < report.edges.size(); ++i) {
        const auto& e = report.edges[i];
        oss << "    {\"from\":\"" << json_escape(e.from_id) << "\","
            << "\"to\":\"" << json_escape(e.to_id) << "\","
            << "\"to_filename\":\"" << json_escape(e.to_filename) << "\","
            << "\"relation\":\"" << json_escape(e.relation) << "\","
            << "\"shared_term\":\"" << json_escape(e.shared_term) << "\","
            << "\"previous_value\":\"" << json_escape(e.previous_value) << "\","
            << "\"new_value\":\"" << json_escape(e.new_value) << "\","
            << "\"impact_note\":\"" << json_escape(e.impact_note) << "\"}"
            << (i + 1 < report.edges.size() ? "," : "") << '\n';
    }
    oss << "  ]\n}\n";
    return oss.str();
}

std::string render_impact_markdown_report(const ImpactReport& report) {
    std::ostringstream md;
    md << "# Cross-Document Impact Propagation: `" << report.new_doc.filename << "`\n\n";
    md << "> **Indexed Corpus Docs:** `" << report.corpus_docs_indexed << "`"
       << " | **Affected Docs:** `" << (report.nodes.size() > 0 ? report.nodes.size() - 1u : 0u) << "`"
       << " | **Dependency Edges:** `" << report.edges.size() << "`\n\n";

    if (!report.new_doc.regulators.empty()) {
        md << "- **Detected Regulatory Bodies:** ";
        for (std::size_t i = 0; i < report.new_doc.regulators.size(); ++i) {
            if (i > 0) md << ", ";
            md << "`" << report.new_doc.regulators[i] << "`";
        }
        md << '\n';
    }

    md << "\n## Affected Documents & Impact Notes\n\n";
    if (report.edges.empty()) {
        md << "_No conflicting thresholds, shared circular citations, or defined term overlaps found._\n";
    } else {
        md << "| Target Document | Relation | Shared Term / Rule | Delta | Impact Note |\n"
           << "| --- | --- | --- | --- | --- |\n";
        for (const auto& e : report.edges) {
            const std::string delta = e.previous_value.empty()
                ? "-"
                : (e.previous_value + " -> " + e.new_value);
            md << "| " << e.to_filename
               << " | `" << e.relation << "`"
               << " | " << e.shared_term
               << " | " << delta
               << " | " << e.impact_note << " |\n";
        }
    }

    if (!report.llm_narrative.empty()) {
        md << "\n## LLM Impact Narrative\n\n" << report.llm_narrative << "\n";
    }
    return md.str();
}

int run_impact_cli(int argc, char* argv[]) {
    std::filesystem::path new_doc;
    std::filesystem::path corpus_dir;
    std::filesystem::path state_dir = ".cscrape";
    std::filesystem::path out_dir = ".";
    LlmConfig llm;

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        auto next_val = [&](const char* f) -> const char* {
            if (i + 1 >= argc) {
                std::cerr << "Error: Missing value for " << f << '\n';
                return nullptr;
            }
            return argv[++i];
        };
        if (arg == "-h" || arg == "--help") {
            std::cerr << "Usage: cscrape impact <new_doc.pdf> --corpus ./circulars/ "
                      << "[--output ./out_dir] [--db-dir .cscrape] [--llm <model>]\n";
            return 0;
        } else if (arg == "--corpus") {
            const char* v = next_val(argv[i]);
            if (!v) return 1;
            corpus_dir = v;
        } else if (arg == "--output" || arg == "--out-dir" || arg == "-o") {
            const char* v = next_val(argv[i]);
            if (!v) return 1;
            out_dir = v;
        } else if (arg == "--db-dir") {
            const char* v = next_val(argv[i]);
            if (!v) return 1;
            state_dir = v;
        } else if (arg == "--llm" || arg == "--model") {
            const char* v = next_val(argv[i]);
            if (!v) return 1;
            llm.model = v;
        } else if (arg == "--llm-url") {
            const char* v = next_val(argv[i]);
            if (!v) return 1;
            llm.endpoint_url = v;
        } else if (new_doc.empty() && !arg.empty() && arg.front() != '-') {
            new_doc = arg;
        } else {
            std::cerr << "Error: Unknown argument '" << arg << "'\n";
            return 1;
        }
    }

    if (new_doc.empty() || corpus_dir.empty()) {
        std::cerr << "Error: Both <new_doc> and --corpus <dir> are required for `cscrape impact`.\n";
        return 1;
    }

    const auto rep = analyze_cross_document_impact(
        new_doc, corpus_dir, state_dir, llm.model.empty() ? nullptr : &llm);
    if (!rep.ok) {
        std::cerr << "Error: " << rep.error << '\n';
        return 1;
    }

    std::error_code ec;
    std::filesystem::create_directories(out_dir, ec);
    const std::filesystem::path graph_path = out_dir / "impact_graph.json";
    const std::filesystem::path md_path = out_dir / "impact_report.md";

    {
        std::ofstream gofs(graph_path, std::ios::trunc);
        gofs << serialize_impact_graph_json(rep);
    }
    const std::string md = render_impact_markdown_report(rep);
    {
        std::ofstream mofs(md_path, std::ios::trunc);
        mofs << md;
    }

    std::cout << md;
    std::cerr << "Saved impact graph -> " << graph_path.string() << '\n'
              << "Saved impact report -> " << md_path.string() << '\n';
    return 0;
}

} // namespace impact
