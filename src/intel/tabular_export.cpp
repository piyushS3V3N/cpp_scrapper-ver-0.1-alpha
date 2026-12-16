#include "tabular_export.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace intel {
namespace {

std::string csv_escape(std::string_view sv) {
    const bool needs_quotes = std::any_of(sv.begin(), sv.end(), [](char ch) {
        return ch == ',' || ch == '"' || ch == '\n' || ch == '\r';
    });
    if (!needs_quotes) return std::string(sv);

    std::string out;
    out.reserve(sv.size() + 4);
    out.push_back('"');
    for (const char ch : sv) {
        if (ch == '"') out += "\"\"";
        else out.push_back(ch);
    }
    out.push_back('"');
    return out;
}

std::string xml_escape(std::string_view sv) {
    std::string out;
    out.reserve(sv.size() + 16);
    for (const char raw_ch : sv) {
        const auto ch = static_cast<unsigned char>(raw_ch);
        if (ch < 0x20u && ch != '\t' && ch != '\n' && ch != '\r') {
            continue;
        }
        switch (raw_ch) {
            case '&':  out += "&amp;"; break;
            case '<':  out += "&lt;"; break;
            case '>':  out += "&gt;"; break;
            case '"':  out += "&quot;"; break;
            case '\'': out += "&apos;"; break;
            default:   out.push_back(raw_ch); break;
        }
    }
    return out;
}

std::string col_letter(std::size_t col_idx) {
    std::string res;
    std::size_t n = col_idx + 1;
    while (n > 0) {
        --n;
        res.push_back(static_cast<char>('A' + (n % 26)));
        n /= 26;
    }
    std::reverse(res.begin(), res.end());
    return res;
}

struct ZipEntry {
    std::string name;
    std::string data;
};

std::uint32_t crc32_ieee(std::string_view data) noexcept {
    static const std::array<std::uint32_t, 256> kTable = [] {
        std::array<std::uint32_t, 256> t{};
        for (std::uint32_t i = 0; i < 256; ++i) {
            std::uint32_t c = i;
            for (int k = 0; k < 8; ++k) {
                c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            }
            t[i] = c;
        }
        return t;
    }();

    std::uint32_t crc = 0xFFFFFFFFu;
    for (const char raw_ch : data) {
        const auto b = static_cast<unsigned char>(raw_ch);
        crc = kTable[(crc ^ b) & 0xFFu] ^ (crc >> 8);
    }
    return crc ^ 0xFFFFFFFFu;
}

void write_le16(std::string& out, std::uint16_t v) {
    out.push_back(static_cast<char>(v & 0xFFu));
    out.push_back(static_cast<char>((v >> 8) & 0xFFu));
}

void write_le32(std::string& out, std::uint32_t v) {
    out.push_back(static_cast<char>(v & 0xFFu));
    out.push_back(static_cast<char>((v >> 8) & 0xFFu));
    out.push_back(static_cast<char>((v >> 16) & 0xFFu));
    out.push_back(static_cast<char>((v >> 24) & 0xFFu));
}

std::string build_store_zip(const std::vector<ZipEntry>& entries) {
    std::string archive;
    std::string central_dir;

    for (const auto& entry : entries) {
        const std::uint32_t crc = crc32_ieee(entry.data);
        const std::uint32_t size = static_cast<std::uint32_t>(entry.data.size());
        const std::uint16_t name_len = static_cast<std::uint16_t>(entry.name.size());
        const std::uint32_t local_offset = static_cast<std::uint32_t>(archive.size());

        write_le32(archive, 0x04034B50u);
        write_le16(archive, 20);
        write_le16(archive, 0x0800u);
        write_le16(archive, 0);
        write_le16(archive, 0);
        write_le16(archive, 0x5421u);
        write_le32(archive, crc);
        write_le32(archive, size);
        write_le32(archive, size);
        write_le16(archive, name_len);
        write_le16(archive, 0);
        archive.append(entry.name);
        archive.append(entry.data);

        write_le32(central_dir, 0x02014B50u);
        write_le16(central_dir, 20);
        write_le16(central_dir, 20);
        write_le16(central_dir, 0x0800u);
        write_le16(central_dir, 0);
        write_le16(central_dir, 0);
        write_le16(central_dir, 0x5421u);
        write_le32(central_dir, crc);
        write_le32(central_dir, size);
        write_le32(central_dir, size);
        write_le16(central_dir, name_len);
        write_le16(central_dir, 0);
        write_le16(central_dir, 0);
        write_le16(central_dir, 0);
        write_le16(central_dir, 0);
        write_le32(central_dir, 0);
        write_le32(central_dir, local_offset);
        central_dir.append(entry.name);
    }

    const std::uint32_t cd_offset = static_cast<std::uint32_t>(archive.size());
    const std::uint32_t cd_size = static_cast<std::uint32_t>(central_dir.size());
    archive.append(central_dir);

    const std::uint16_t count = static_cast<std::uint16_t>(entries.size());
    write_le32(archive, 0x06054B50u);
    write_le16(archive, 0);
    write_le16(archive, 0);
    write_le16(archive, count);
    write_le16(archive, count);
    write_le32(archive, cd_size);
    write_le32(archive, cd_offset);
    write_le16(archive, 0);

    return archive;
}

std::string build_worksheet_xml(
    const std::vector<std::string>& headers,
    const std::vector<std::vector<std::string>>& rows,
    const std::vector<int>& col_widths) {
    std::ostringstream oss;
    oss << "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n"
        << "<worksheet xmlns=\"http://schemas.openxmlformats.org/spreadsheetml/2006/main\">\n"
        << "  <sheetViews><sheetView workbookViewId=\"0\">"
        << "<pane ySplit=\"1\" topLeftCell=\"A2\" activePane=\"bottomLeft\" state=\"frozen\"/>"
        << "</sheetView></sheetViews>\n";

    if (!col_widths.empty()) {
        oss << "  <cols>\n";
        for (std::size_t c = 0; c < col_widths.size(); ++c) {
            oss << "    <col min=\"" << (c + 1) << "\" max=\"" << (c + 1)
                << "\" width=\"" << col_widths[c] << "\" customWidth=\"1\"/>\n";
        }
        oss << "  </cols>\n";
    }

    oss << "  <sheetData>\n";

    auto emit_row = [&](std::size_t row_num, const std::vector<std::string>& cells, int style_id) {
        oss << "    <row r=\"" << row_num << "\">";
        for (std::size_t c = 0; c < cells.size(); ++c) {
            const std::string ref = col_letter(c) + std::to_string(row_num);
            oss << "<c r=\"" << ref << "\" t=\"inlineStr\" s=\"" << style_id << "\">"
                << "<is><t xml:space=\"preserve\">" << xml_escape(cells[c]) << "</t></is></c>";
        }
        oss << "</row>\n";
    };

    emit_row(1, headers, 1);
    for (std::size_t r = 0; r < rows.size(); ++r) {
        emit_row(r + 2, rows[r], 2);
    }

    oss << "  </sheetData>\n";
    if (!headers.empty()) {
        const std::size_t last_row = rows.size() + 1;
        const std::string last_col = col_letter(headers.size() - 1);
        oss << "  <autoFilter ref=\"A1:" << last_col << last_row << "\"/>\n";
    }
    oss << "</worksheet>\n";
    return oss.str();
}

bool write_binary_file(const std::filesystem::path& path, std::string_view content) {
    if (path.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(path.parent_path(), ec);
    }
    std::ofstream ofs(path, std::ios::trunc | std::ios::binary);
    if (!ofs.is_open()) return false;
    ofs.write(content.data(), static_cast<std::streamsize>(content.size()));
    return ofs.good();
}

} // namespace

std::string serialize_findings_csv(const std::vector<ExtractedFinding>& findings) {
    std::ostringstream oss;
    oss << "Key Date,Issuer,Domain,Topic,Quantitative Impact,"
        << "Change Status,Quote Verified,Verbatim Quote,Document Title,Published Date,Source URL\n";
    for (const auto& f : findings) {
        oss << csv_escape(f.key_date) << ','
            << csv_escape(f.issuer) << ','
            << csv_escape(f.domain) << ','
            << csv_escape(f.topic) << ','
            << csv_escape(f.quantitative_impact) << ','
            << csv_escape(f.change_status) << ','
            << (f.quote_verified ? "VERIFIED" : "UNVERIFIED") << ','
            << csv_escape(f.verbatim_quote) << ','
            << csv_escape(f.source_title) << ','
            << csv_escape(f.publication_date) << ','
            << csv_escape(f.source_url) << '\n';
    }
    return oss.str();
}

std::string serialize_change_alerts_csv(const std::vector<ChangeAlert>& alerts) {
    std::ostringstream oss;
    oss << "Severity,Category,Summary,Previous Value,Current Value,Quote Verified,"
        << "Verbatim Quote,Document Title,Source URL\n";
    for (const auto& al : alerts) {
        oss << csv_escape(al.severity) << ','
            << csv_escape(al.category) << ','
            << csv_escape(al.summary) << ','
            << csv_escape(al.previous_value) << ','
            << csv_escape(al.current_value) << ','
            << (al.quote_verified ? "VERIFIED" : "UNVERIFIED") << ','
            << csv_escape(al.verbatim_quote) << ','
            << csv_escape(al.source_title) << ','
            << csv_escape(al.source_url) << '\n';
    }
    return oss.str();
}

std::string serialize_intel_report_json(
    std::string_view query,
    const IntelReport& report) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2);
    oss << '{'
        << "\"type\":\"intel_report\","
        << "\"query\":\"" << json_escape(query) << "\","
        << "\"llm_used\":" << (report.llm_used ? "true" : "false") << ','
        << "\"llm_model\":\"" << json_escape(report.llm_model) << "\","
        << "\"prefilter\":{"
        << "\"total_input_bytes\":" << report.prefilter.total_input_bytes << ','
        << "\"total_chunks\":" << report.prefilter.total_chunks << ','
        << "\"deduped_chunks\":" << report.prefilter.deduped_chunks << ','
        << "\"selected_chunks\":" << report.prefilter.selected_chunks << ','
        << "\"selected_bytes\":" << report.prefilter.selected_bytes << ','
        << "\"reduction_pct\":" << report.prefilter.reduction_pct
        << "},\"findings\":[";
    for (std::size_t i = 0; i < report.findings.size(); ++i) {
        const auto& f = report.findings[i];
        if (i > 0) oss << ',';
        oss << "{\"key_date\":\"" << json_escape(f.key_date) << "\","
            << "\"issuer\":\"" << json_escape(f.issuer) << "\","
            << "\"domain\":\"" << json_escape(f.domain) << "\","
            << "\"topic\":\"" << json_escape(f.topic) << "\","
            << "\"quantitative_impact\":\"" << json_escape(f.quantitative_impact) << "\","
            << "\"change_status\":\"" << json_escape(f.change_status) << "\","
            << "\"quote_verified\":" << (f.quote_verified ? "true" : "false") << ','
            << "\"verbatim_quote\":\"" << json_escape(f.verbatim_quote) << "\","
            << "\"source_title\":\"" << json_escape(f.source_title) << "\","
            << "\"publication_date\":\"" << json_escape(f.publication_date) << "\","
            << "\"source_url\":\"" << json_escape(f.source_url) << "\"}";
    }
    oss << "],\"change_alerts\":[";
    for (std::size_t i = 0; i < report.change_alerts.size(); ++i) {
        const auto& al = report.change_alerts[i];
        if (i > 0) oss << ',';
        oss << "{\"severity\":\"" << json_escape(al.severity) << "\","
            << "\"category\":\"" << json_escape(al.category) << "\","
            << "\"summary\":\"" << json_escape(al.summary) << "\","
            << "\"previous_value\":\"" << json_escape(al.previous_value) << "\","
            << "\"current_value\":\"" << json_escape(al.current_value) << "\","
            << "\"quote_verified\":" << (al.quote_verified ? "true" : "false") << ','
            << "\"verbatim_quote\":\"" << json_escape(al.verbatim_quote) << "\","
            << "\"source_title\":\"" << json_escape(al.source_title) << "\","
            << "\"source_url\":\"" << json_escape(al.source_url) << "\"}";
    }
    oss << "]}\n";
    return oss.str();
}

bool write_findings_csv_file(
    const std::vector<ExtractedFinding>& findings,
    const std::filesystem::path& path) {
    return write_binary_file(path, serialize_findings_csv(findings));
}

bool write_change_alerts_csv_file(
    const std::vector<ChangeAlert>& alerts,
    const std::filesystem::path& path) {
    return write_binary_file(path, serialize_change_alerts_csv(alerts));
}

bool write_intel_xlsx_file(
    std::string_view query,
    const IntelReport& report,
    const std::vector<ScrapedRecord>& records,
    const std::filesystem::path& path) {

    const std::vector<std::string> finding_headers = {
        "Key Date", "Issuer", "Domain", "Topic",
        "Quantitative Impact", "Change Status", "Quote Verified",
        "Verbatim Quote", "Document Title", "Published Date", "Source URL"
    };
    const std::vector<int> finding_widths = {16, 18, 22, 24, 24, 14, 14, 58, 32, 16, 44};
    std::vector<std::vector<std::string>> finding_rows;
    finding_rows.reserve(report.findings.size());
    std::transform(
        report.findings.begin(), report.findings.end(),
        std::back_inserter(finding_rows),
        [](const ExtractedFinding& f) {
            return std::vector<std::string>{
                f.key_date,
                f.issuer,
                f.domain,
                f.topic,
                f.quantitative_impact,
                f.change_status,
                f.quote_verified ? "VERIFIED" : "UNVERIFIED",
                f.verbatim_quote,
                f.source_title,
                f.publication_date,
                f.source_url
            };
        });

    const std::vector<std::string> alert_headers = {
        "Severity", "Category", "Summary", "Previous Value", "Current Value",
        "Quote Verified", "Verbatim Quote", "Document Title", "Source URL"
    };
    const std::vector<int> alert_widths = {12, 18, 38, 24, 24, 14, 52, 30, 42};
    std::vector<std::vector<std::string>> alert_rows;
    alert_rows.reserve(report.change_alerts.size());
    std::transform(
        report.change_alerts.begin(), report.change_alerts.end(),
        std::back_inserter(alert_rows),
        [](const ChangeAlert& al) {
            return std::vector<std::string>{
                al.severity,
                al.category,
                al.summary,
                al.previous_value,
                al.current_value,
                al.quote_verified ? "VERIFIED" : "UNVERIFIED",
                al.verbatim_quote,
                al.source_title,
                al.source_url
            };
        });

    const std::vector<std::string> src_headers = {
        "Rank", "Title", "Source URL / Path", "Category", "HTTP Status",
        "Word Count", "Tables Found", "Published Date", "Prefilter Note"
    };
    const std::vector<int> src_widths = {8, 34, 46, 16, 13, 12, 13, 16, 42};
    std::vector<std::vector<std::string>> src_rows;
    src_rows.reserve(records.size());
    {
        std::ostringstream note;
        note << std::fixed << std::setprecision(1)
             << "Query=\"" << query << "\"; Input=" << report.prefilter.total_input_bytes
             << "B -> Selected=" << report.prefilter.selected_bytes << "B ("
             << report.prefilter.reduction_pct << "% reduction, "
             << report.prefilter.selected_chunks << "/" << report.prefilter.total_chunks << " chunks)";
        const std::string note_str = note.str();
        std::transform(
            records.begin(), records.end(),
            std::back_inserter(src_rows),
            [&note_str](const ScrapedRecord& r) {
                return std::vector<std::string>{
                    std::to_string(r.rank),
                    r.document.title.empty() ? r.search_result.title : r.document.title,
                    r.search_result.url,
                    r.patterns.source_category,
                    std::to_string(r.fetch_result.http_status),
                    std::to_string(r.document.word_count),
                    std::to_string(r.document.tables.size()),
                    r.document.published_at.empty() ? "N/A" : r.document.published_at,
                    note_str
                };
            });
    }

    const std::string content_types =
        "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n"
        "<Types xmlns=\"http://schemas.openxmlformats.org/package/2006/content-types\">\n"
        "  <Default Extension=\"rels\" ContentType=\"application/vnd.openxmlformats-package.relationships+xml\"/>\n"
        "  <Default Extension=\"xml\" ContentType=\"application/xml\"/>\n"
        "  <Override PartName=\"/xl/workbook.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml\"/>\n"
        "  <Override PartName=\"/xl/styles.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml\"/>\n"
        "  <Override PartName=\"/xl/worksheets/sheet1.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml\"/>\n"
        "  <Override PartName=\"/xl/worksheets/sheet2.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml\"/>\n"
        "  <Override PartName=\"/xl/worksheets/sheet3.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml\"/>\n"
        "</Types>\n";

    const std::string root_rels =
        "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n"
        "<Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\">\n"
        "  <Relationship Id=\"rId1\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument\" Target=\"xl/workbook.xml\"/>\n"
        "</Relationships>\n";

    const std::string workbook_xml =
        "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n"
        "<workbook xmlns=\"http://schemas.openxmlformats.org/spreadsheetml/2006/main\" "
        "xmlns:r=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships\">\n"
        "  <sheets>\n"
        "    <sheet name=\"Findings\" sheetId=\"1\" r:id=\"rId1\"/>\n"
        "    <sheet name=\"Change Alerts\" sheetId=\"2\" r:id=\"rId2\"/>\n"
        "    <sheet name=\"Sources &amp; Stats\" sheetId=\"3\" r:id=\"rId3\"/>\n"
        "  </sheets>\n"
        "</workbook>\n";

    const std::string workbook_rels =
        "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n"
        "<Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\">\n"
        "  <Relationship Id=\"rId1\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet\" Target=\"worksheets/sheet1.xml\"/>\n"
        "  <Relationship Id=\"rId2\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet\" Target=\"worksheets/sheet2.xml\"/>\n"
        "  <Relationship Id=\"rId3\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet\" Target=\"worksheets/sheet3.xml\"/>\n"
        "  <Relationship Id=\"rId4\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles\" Target=\"styles.xml\"/>\n"
        "</Relationships>\n";

    const std::string styles_xml =
        "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n"
        "<styleSheet xmlns=\"http://schemas.openxmlformats.org/spreadsheetml/2006/main\">\n"
        "  <fonts count=\"2\">\n"
        "    <font><sz val=\"11\"/><name val=\"Calibri\"/></font>\n"
        "    <font><b/><sz val=\"11\"/><color rgb=\"FFFFFFFF\"/><name val=\"Calibri\"/></font>\n"
        "  </fonts>\n"
        "  <fills count=\"3\">\n"
        "    <fill><patternFill patternType=\"none\"/></fill>\n"
        "    <fill><patternFill patternType=\"gray125\"/></fill>\n"
        "    <fill><patternFill patternType=\"solid\"><fgColor rgb=\"FF1F4E78\"/><bgColor indexed=\"64\"/></patternFill></fill>\n"
        "  </fills>\n"
        "  <borders count=\"1\">\n"
        "    <border><left/><right/><top/><bottom/><diagonal/></border>\n"
        "  </borders>\n"
        "  <cellStyleXfs count=\"1\"><xf numFmtId=\"0\" fontId=\"0\" fillId=\"0\" borderId=\"0\"/></cellStyleXfs>\n"
        "  <cellXfs count=\"3\">\n"
        "    <xf numFmtId=\"0\" fontId=\"0\" fillId=\"0\" borderId=\"0\" xfId=\"0\"/>\n"
        "    <xf numFmtId=\"0\" fontId=\"1\" fillId=\"2\" borderId=\"0\" xfId=\"0\" applyFont=\"1\" applyFill=\"1\"/>\n"
        "    <xf numFmtId=\"0\" fontId=\"0\" fillId=\"0\" borderId=\"0\" xfId=\"0\" applyAlignment=\"1\"><alignment vertical=\"top\" wrapText=\"1\"/></xf>\n"
        "  </cellXfs>\n"
        "</styleSheet>\n";

    const std::vector<ZipEntry> entries = {
        {"[Content_Types].xml", content_types},
        {"_rels/.rels", root_rels},
        {"xl/workbook.xml", workbook_xml},
        {"xl/_rels/workbook.xml.rels", workbook_rels},
        {"xl/styles.xml", styles_xml},
        {"xl/worksheets/sheet1.xml", build_worksheet_xml(finding_headers, finding_rows, finding_widths)},
        {"xl/worksheets/sheet2.xml", build_worksheet_xml(alert_headers, alert_rows, alert_widths)},
        {"xl/worksheets/sheet3.xml", build_worksheet_xml(src_headers, src_rows, src_widths)}
    };

    const std::string zip_bytes = build_store_zip(entries);
    return write_binary_file(path, zip_bytes);
}

} // namespace intel
