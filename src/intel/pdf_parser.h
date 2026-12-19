#pragma once

#include "html_parsing.h"

#include <cstddef>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace intel {

struct PdfExtractionInfo {
    bool is_pdf = false;
    std::size_t page_count = 0;
    std::size_t streams_total = 0;
    std::size_t streams_decompressed = 0;
    std::string title;
    std::string author;
    std::string published_date;
    std::vector<std::string> page_texts;
};

/// Returns true if the buffer begins with a valid PDF header ("%PDF-").
bool looks_like_pdf(std::string_view bytes) noexcept;

/// Extracts text, page count, and PDF metadata from raw PDF bytes in-process
/// (supports uncompressed and FlateDecode-compressed content streams).
ExtractedDocument extract_document_from_pdf(
    std::string_view pdf_bytes,
    PdfExtractionInfo* out_info = nullptr);

/// Loads and extracts a local PDF file from disk.
ExtractedDocument extract_document_from_pdf_file(
    const std::filesystem::path& path,
    PdfExtractionInfo* out_info = nullptr);

} // namespace intel
