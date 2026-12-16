#pragma once

#include "intel_engine.h"
#include "common/ml_export.h"

#include <filesystem>
#include <string>
#include <vector>

namespace intel {

/// Exports verified findings to an RFC-4180 CSV string.
std::string serialize_findings_csv(const std::vector<ExtractedFinding>& findings);

/// Exports change-detection alerts to an RFC-4180 CSV string.
std::string serialize_change_alerts_csv(const std::vector<ChangeAlert>& alerts);

/// Exports the full structured intelligence report (prefilter stats, findings,
/// change alerts, and source diffs) as a compact JSON line.
std::string serialize_intel_report_json(
    std::string_view query,
    const IntelReport& report);

/// Writes structured findings to a .csv file.
bool write_findings_csv_file(
    const std::vector<ExtractedFinding>& findings,
    const std::filesystem::path& path);

/// Writes change-detection alerts to a .csv file.
bool write_change_alerts_csv_file(
    const std::vector<ChangeAlert>& alerts,
    const std::filesystem::path& path);

/// Writes a native multi-sheet Excel (.xlsx) OOXML workbook with three worksheets:
/// 1) Findings (key date, issuer, domain, topic, impact, quote, verification, source)
/// 2) Change Alerts (severity, category, summary, previous vs current, quote, source)
/// 3) Sources & Stats (ingested URLs/PDFs, pre-filter reduction, word/table counts)
bool write_intel_xlsx_file(
    std::string_view query,
    const IntelReport& report,
    const std::vector<ScrapedRecord>& records,
    const std::filesystem::path& path);

} // namespace intel
