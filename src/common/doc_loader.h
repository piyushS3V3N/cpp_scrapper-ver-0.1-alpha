#pragma once

#include "common/sha256.h"
#include "html_parsing/html_parsing.h"
#include "intel/pdf_parser.h"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

namespace common {

struct LoadedDocument {
    bool ok = false;
    std::string error;
    std::filesystem::path path;
    std::string extension;
    std::string raw_bytes;
    std::string sha256;
    ExtractedDocument doc;
    intel::PdfExtractionInfo pdf_info;
    std::vector<std::string> page_texts;
};

inline bool has_ci_ext(std::string_view ext, std::string_view target) noexcept {
    if (ext.size() != target.size()) return false;
    return std::equal(ext.begin(), ext.end(), target.begin(), [](char a, char b) {
        return std::tolower(static_cast<unsigned char>(a)) ==
               std::tolower(static_cast<unsigned char>(b));
    });
}

inline LoadedDocument load_local_document(const std::filesystem::path& path) {
    LoadedDocument out;
    out.path = path;
    out.extension = path.extension().string();

    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        out.error = "Unable to open file: " + path.string();
        return out;
    }
    const auto sz = ifs.tellg();
    if (sz <= 0) {
        out.error = "Empty or unreadable file: " + path.string();
        return out;
    }
    out.raw_bytes.assign(static_cast<std::size_t>(sz), '\0');
    ifs.seekg(0);
    if (!ifs.read(out.raw_bytes.data(), sz)) {
        out.error = "Failed reading bytes from: " + path.string();
        return out;
    }
    out.sha256 = sha256_hex(out.raw_bytes);

    if (has_ci_ext(out.extension, ".pdf") || intel::looks_like_pdf(out.raw_bytes)) {
        if (!intel::looks_like_pdf(out.raw_bytes)) {
            out.error = "Corrupt or invalid PDF header: " + path.filename().string();
            return out;
        }
        out.doc = intel::extract_document_from_pdf(out.raw_bytes, &out.pdf_info);
        out.page_texts = out.pdf_info.page_texts;
        if (out.doc.word_count == 0) {
            out.error = "Corrupt or textless PDF (0 words extracted): " + path.filename().string();
            return out;
        }
    } else if (has_ci_ext(out.extension, ".html") || has_ci_ext(out.extension, ".htm")) {
        out.doc = extract_document_from_html(out.raw_bytes);
        if (!out.doc.text.empty()) {
            out.page_texts.push_back(out.doc.text);
        }
    } else {
        out.doc = extract_document_from_text(out.raw_bytes, path.filename().string());
        if (!out.doc.text.empty()) {
            out.page_texts.push_back(out.doc.text);
        }
    }

    if (out.doc.title.empty()) {
        out.doc.title = path.filename().string();
    }
    if (out.doc.word_count == 0) {
        out.error = "No readable text extracted from: " + path.filename().string();
        return out;
    }

    out.ok = true;
    return out;
}

} // namespace common
