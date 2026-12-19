#include "pdf_parser.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

#if CSCRAPE_HAS_ZLIB
#include <zlib.h>
#endif

namespace intel {
namespace {

constexpr std::size_t kMaxStreamOutBytes = 16 * 1024 * 1024;
constexpr std::size_t kMaxTotalPdfTextBytes = 64 * 1024 * 1024;

std::string trim_pdf_text(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    bool in_ws = true;
    bool pending_nl = false;
    for (const char raw_ch : sv) {
        const auto ch = static_cast<unsigned char>(raw_ch);
        if (raw_ch == '\n' || raw_ch == '\r') {
            if (!out.empty() && out.back() != '\n') {
                pending_nl = true;
            }
            in_ws = true;
        } else if (std::isspace(ch)) {
            if (!in_ws && !pending_nl) {
                out.push_back(' ');
                in_ws = true;
            }
        } else if (ch >= 0x20u) {
            if (pending_nl) {
                if (!out.empty() && out.back() == ' ') out.pop_back();
                if (!out.empty() && out.back() != '\n') out.push_back('\n');
                pending_nl = false;
            }
            out.push_back(raw_ch);
            in_ws = false;
        }
    }
    while (!out.empty() && (out.back() == ' ' || out.back() == '\n')) {
        out.pop_back();
    }
    return out;
}

std::size_t count_words_sv(std::string_view text) noexcept {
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

void append_utf8_cp(std::string& out, unsigned int cp) {
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | ((cp >> 6) & 0x1Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back(static_cast<char>(0xE0u | ((cp >> 12) & 0x0Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0x10FFFFu) {
        out.push_back(static_cast<char>(0xF0u | ((cp >> 18) & 0x07u)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

std::string decode_pdf_bytes_to_utf8(std::string_view raw) {
    if (raw.size() >= 2 &&
        static_cast<unsigned char>(raw[0]) == 0xFEu &&
        static_cast<unsigned char>(raw[1]) == 0xFFu) {
        std::string out;
        for (std::size_t i = 2; i + 1 < raw.size(); i += 2) {
            const unsigned int hi = static_cast<unsigned char>(raw[i]);
            const unsigned int lo = static_cast<unsigned char>(raw[i + 1]);
            unsigned int cp = (hi << 8) | lo;
            if (cp >= 0xD800u && cp <= 0xDBFFu && i + 3 < raw.size()) {
                const unsigned int l_hi = static_cast<unsigned char>(raw[i + 2]);
                const unsigned int l_lo = static_cast<unsigned char>(raw[i + 3]);
                const unsigned int low = (l_hi << 8) | l_lo;
                if (low >= 0xDC00u && low <= 0xDFFFu) {
                    cp = 0x10000u + (((cp - 0xD800u) << 10) | (low - 0xDC00u));
                    i += 2;
                }
            }
            if (cp != 0) append_utf8_cp(out, cp);
        }
        return out;
    }

    std::string out;
    out.reserve(raw.size());
    for (const char ch : raw) {
        const auto b = static_cast<unsigned char>(ch);
        if (b < 0x80u) {
            out.push_back(ch);
        } else {
            append_utf8_cp(out, b);
        }
    }
    return out;
}

std::string parse_pdf_literal_string(std::string_view src, std::size_t& pos) {
    if (pos >= src.size() || src[pos] != '(') return {};
    ++pos;
    std::string raw;
    int paren_depth = 1;
    while (pos < src.size() && paren_depth > 0) {
        const char c = src[pos++];
        if (c == '(') {
            ++paren_depth;
            raw.push_back('(');
        } else if (c == ')') {
            --paren_depth;
            if (paren_depth > 0) raw.push_back(')');
        } else if (c == '\\' && pos < src.size()) {
            const char esc = src[pos++];
            switch (esc) {
                case 'n':  raw.push_back('\n'); break;
                case 'r':  raw.push_back('\r'); break;
                case 't':  raw.push_back('\t'); break;
                case 'b':  raw.push_back('\b'); break;
                case 'f':  raw.push_back('\f'); break;
                case '(':  raw.push_back('('); break;
                case ')':  raw.push_back(')'); break;
                case '\\': raw.push_back('\\'); break;
                case '\r':
                    if (pos < src.size() && src[pos] == '\n') ++pos;
                    break;
                case '\n':
                    break;
                default:
                    if (esc >= '0' && esc <= '7') {
                        unsigned int oct = static_cast<unsigned int>(esc - '0');
                        for (int k = 0; k < 2 && pos < src.size(); ++k) {
                            const char d = src[pos];
                            if (d >= '0' && d <= '7') {
                                oct = (oct << 3) | static_cast<unsigned int>(d - '0');
                                ++pos;
                            } else {
                                break;
                            }
                        }
                        raw.push_back(static_cast<char>(oct & 0xFFu));
                    } else {
                        raw.push_back(esc);
                    }
                    break;
            }
        } else {
            raw.push_back(c);
        }
    }
    return decode_pdf_bytes_to_utf8(raw);
}

int hex_val(char c) noexcept {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

std::string parse_pdf_hex_string(std::string_view src, std::size_t& pos) {
    if (pos >= src.size() || src[pos] != '<') return {};
    ++pos;
    std::string raw;
    int hi = -1;
    while (pos < src.size()) {
        const char c = src[pos++];
        if (c == '>') break;
        if (std::isspace(static_cast<unsigned char>(c))) continue;
        const int v = hex_val(c);
        if (v < 0) continue;
        if (hi < 0) {
            hi = v;
        } else {
            raw.push_back(static_cast<char>((hi << 4) | v));
            hi = -1;
        }
    }
    if (hi >= 0) {
        raw.push_back(static_cast<char>(hi << 4));
    }
    return decode_pdf_bytes_to_utf8(raw);
}

#if CSCRAPE_HAS_ZLIB
bool decompress_flate_impl(std::string_view compressed, int window_bits, std::string& out) {
    out.clear();
    if (compressed.empty()) return false;

    z_stream zs{};
    zs.next_in = reinterpret_cast<Bytef*>(const_cast<char*>(compressed.data()));
    zs.avail_in = static_cast<uInt>(std::min<std::size_t>(
        compressed.size(), static_cast<std::size_t>(std::numeric_limits<uInt>::max())));

    if (inflateInit2(&zs, window_bits) != Z_OK) {
        return false;
    }

    char chunk[16384];
    int ret = Z_OK;
    do {
        zs.next_out = reinterpret_cast<Bytef*>(chunk);
        zs.avail_out = sizeof(chunk);
        ret = inflate(&zs, 0);
        const std::size_t produced = sizeof(chunk) - zs.avail_out;
        if (produced > 0) {
            if (out.size() + produced > kMaxStreamOutBytes) {
                const std::size_t rem = kMaxStreamOutBytes - out.size();
                out.append(chunk, rem);
                inflateEnd(&zs);
                return !out.empty();
            }
            out.append(chunk, produced);
        }
    } while (ret == Z_OK);

    inflateEnd(&zs);
    return (ret == Z_STREAM_END || !out.empty());
}

bool decompress_flate(std::string_view compressed, std::string& out) {
    if (decompress_flate_impl(compressed, MAX_WBITS, out)) {
        return true;
    }
    return decompress_flate_impl(compressed, -MAX_WBITS, out);
}
#endif

void extract_text_from_content_stream(std::string_view stream, std::string& out) {
    std::size_t pos = 0;
    const std::size_t n = stream.size();
    bool in_text_block = false;
    std::vector<std::string> pending_strings;
    std::vector<double> pending_nums;
    bool has_tm = false;
    double prev_tm_x = 0.0;
    double prev_tm_y = 0.0;
    bool emitted_since_move = false;

    auto flush_newline = [&]() {
        if (!out.empty() && out.back() != '\n') {
            out.push_back('\n');
        }
    };
    auto flush_space = [&]() {
        if (!out.empty() && !std::isspace(static_cast<unsigned char>(out.back()))) {
            out.push_back(' ');
        }
    };

    while (pos < n && out.size() < kMaxTotalPdfTextBytes) {
        const char ch = stream[pos];
        if (std::isspace(static_cast<unsigned char>(ch))) {
            ++pos;
            continue;
        }
        if (ch == '%') {
            while (pos < n && stream[pos] != '\n' && stream[pos] != '\r') ++pos;
            continue;
        }
        if (ch == '(') {
            std::string s = parse_pdf_literal_string(stream, pos);
            if (in_text_block) pending_strings.push_back(std::move(s));
            continue;
        }
        if (ch == '<') {
            if (pos + 1 < n && stream[pos + 1] == '<') {
                pos += 2;
                continue;
            }
            std::string s = parse_pdf_hex_string(stream, pos);
            if (in_text_block) pending_strings.push_back(std::move(s));
            continue;
        }
        if (ch == '[') {
            ++pos;
            std::string combined;
            bool need_space = false;
            while (pos < n && stream[pos] != ']') {
                if (std::isspace(static_cast<unsigned char>(stream[pos]))) {
                    ++pos;
                } else if (stream[pos] == '(') {
                    std::string seg = parse_pdf_literal_string(stream, pos);
                    if (need_space && !combined.empty() &&
                        !std::isspace(static_cast<unsigned char>(combined.back())) &&
                        !seg.empty() && !std::isspace(static_cast<unsigned char>(seg.front()))) {
                        combined.push_back(' ');
                    }
                    combined += seg;
                    need_space = false;
                } else if (stream[pos] == '<') {
                    std::string seg = parse_pdf_hex_string(stream, pos);
                    if (need_space && !combined.empty() &&
                        !std::isspace(static_cast<unsigned char>(combined.back())) &&
                        !seg.empty() && !std::isspace(static_cast<unsigned char>(seg.front()))) {
                        combined.push_back(' ');
                    }
                    combined += seg;
                    need_space = false;
                } else if (stream[pos] == '-' || stream[pos] == '+' ||
                           stream[pos] == '.' || std::isdigit(static_cast<unsigned char>(stream[pos]))) {
                    const std::size_t num_start = pos++;
                    while (pos < n && (std::isdigit(static_cast<unsigned char>(stream[pos])) ||
                                       stream[pos] == '.')) {
                        ++pos;
                    }
                    try {
                        const double kern = std::stod(std::string(stream.substr(num_start, pos - num_start)));
                        if (kern <= -150.0) {
                            need_space = true;
                        }
                    } catch (...) {
                    }
                } else {
                    ++pos;
                }
            }
            if (pos < n && stream[pos] == ']') ++pos;
            if (in_text_block) pending_strings.push_back(std::move(combined));
            continue;
        }
        if (ch == '>' || ch == ']') {
            ++pos;
            continue;
        }
        if (ch == '/') {
            ++pos;
            while (pos < n && !std::isspace(static_cast<unsigned char>(stream[pos])) &&
                   stream[pos] != '/' && stream[pos] != '[' && stream[pos] != '<' &&
                   stream[pos] != '(') {
                ++pos;
            }
            continue;
        }
        if (ch == '-' || ch == '+' || ch == '.' || std::isdigit(static_cast<unsigned char>(ch))) {
            const std::size_t start = pos++;
            while (pos < n && (std::isdigit(static_cast<unsigned char>(stream[pos])) ||
                               stream[pos] == '.')) {
                ++pos;
            }
            if (in_text_block) {
                try {
                    pending_nums.push_back(std::stod(std::string(stream.substr(start, pos - start))));
                } catch (...) {
                }
            }
            continue;
        }
        if (ch == '\'' || ch == '"') {
            const char op = stream[pos++];
            if (in_text_block && !pending_strings.empty()) {
                flush_newline();
                out += pending_strings.back();
                pending_strings.clear();
                emitted_since_move = true;
            }
            if (op == '"') pending_nums.clear();
            continue;
        }

        const std::size_t op_start = pos;
        while (pos < n && !std::isspace(static_cast<unsigned char>(stream[pos])) &&
               stream[pos] != '(' && stream[pos] != '<' && stream[pos] != '[' &&
               stream[pos] != '/' && stream[pos] != '%') {
            ++pos;
        }
        const std::string_view op = stream.substr(op_start, pos - op_start);
        if (op == "BT") {
            in_text_block = true;
            pending_strings.clear();
            pending_nums.clear();
            has_tm = false;
            emitted_since_move = false;
        } else if (op == "ET") {
            in_text_block = false;
            pending_strings.clear();
            pending_nums.clear();
            has_tm = false;
            flush_newline();
        } else if (in_text_block) {
            if (op == "Tj" || op == "TJ") {
                if (!pending_strings.empty()) {
                    out += pending_strings.back();
                    pending_strings.clear();
                    emitted_since_move = true;
                }
                pending_nums.clear();
            } else if (op == "T*") {
                flush_newline();
                emitted_since_move = false;
                pending_nums.clear();
            } else if (op == "Td" || op == "TD") {
                if (pending_nums.size() >= 2) {
                    const double dx = pending_nums[pending_nums.size() - 2];
                    const double dy = pending_nums[pending_nums.size() - 1];
                    if (std::abs(dy) >= 2.0) {
                        flush_newline();
                    } else if (emitted_since_move && std::abs(dx) >= 6.0) {
                        flush_space();
                    }
                    prev_tm_x += dx;
                    prev_tm_y += dy;
                    emitted_since_move = false;
                }
                pending_nums.clear();
            } else if (op == "Tm") {
                if (pending_nums.size() >= 6) {
                    const double new_x = pending_nums[pending_nums.size() - 2];
                    const double new_y = pending_nums[pending_nums.size() - 1];
                    if (has_tm) {
                        if (std::abs(new_y - prev_tm_y) >= 2.0) {
                            flush_newline();
                        } else if (emitted_since_move && std::abs(new_x - prev_tm_x) >= 6.0) {
                            flush_space();
                        }
                    }
                    prev_tm_x = new_x;
                    prev_tm_y = new_y;
                    has_tm = true;
                    emitted_since_move = false;
                }
                pending_nums.clear();
            } else {
                pending_nums.clear();
            }
        }
    }
}

std::string extract_info_string(std::string_view pdf_bytes, std::string_view key) {
    const std::string needle = "/" + std::string(key);
    std::size_t pos = 0;
    while ((pos = pdf_bytes.find(needle, pos)) != std::string_view::npos) {
        pos += needle.size();
        if (pos < pdf_bytes.size() && std::isalpha(static_cast<unsigned char>(pdf_bytes[pos]))) {
            continue;
        }
        while (pos < pdf_bytes.size() && std::isspace(static_cast<unsigned char>(pdf_bytes[pos]))) {
            ++pos;
        }
        if (pos < pdf_bytes.size() && pdf_bytes[pos] == '(') {
            return trim_pdf_text(parse_pdf_literal_string(pdf_bytes, pos));
        }
        if (pos < pdf_bytes.size() && pdf_bytes[pos] == '<' &&
            (pos + 1 >= pdf_bytes.size() || pdf_bytes[pos + 1] != '<')) {
            return trim_pdf_text(parse_pdf_hex_string(pdf_bytes, pos));
        }
    }
    return {};
}

std::string normalize_pdf_date(std::string_view raw_date) {
    if (raw_date.rfind("D:", 0) == 0) {
        raw_date.remove_prefix(2);
    }
    if (raw_date.size() >= 10 && raw_date[4] == '-' && raw_date[7] == '-') {
        return std::string(raw_date.substr(0, 10));
    }
    if (raw_date.size() >= 8) {
        const bool digits = std::all_of(raw_date.begin(), raw_date.begin() + 8, [](unsigned char c) {
            return std::isdigit(c) != 0;
        });
        if (digits) {
            return std::string(raw_date.substr(0, 4)) + "-" +
                   std::string(raw_date.substr(4, 2)) + "-" +
                   std::string(raw_date.substr(6, 2));
        }
    }
    return std::string(raw_date);
}

std::string extract_xmp_date(std::string_view pdf_bytes) {
    for (const std::string_view tag : {"<xmp:ModifyDate>", "<xmp:CreateDate>", "<pdf:CreationDate>"}) {
        if (const std::size_t p = pdf_bytes.find(tag); p != std::string_view::npos) {
            const std::size_t start = p + tag.size();
            if (const std::size_t end = pdf_bytes.find('<', start);
                end != std::string_view::npos && end > start && (end - start) <= 40) {
                return normalize_pdf_date(pdf_bytes.substr(start, end - start));
            }
        }
    }
    return {};
}

std::size_t count_pdf_pages(std::string_view pdf_bytes) noexcept {
    std::size_t count = 0;
    std::size_t pos = 0;
    while ((pos = pdf_bytes.find("/Type", pos)) != std::string_view::npos) {
        pos += 5;
        while (pos < pdf_bytes.size() && std::isspace(static_cast<unsigned char>(pdf_bytes[pos]))) {
            ++pos;
        }
        if (pdf_bytes.substr(pos, 5) == "/Page") {
            const std::size_t after = pos + 5;
            if (after >= pdf_bytes.size() ||
                (!std::isalpha(static_cast<unsigned char>(pdf_bytes[after])) &&
                 pdf_bytes[after] != 's')) {
                ++count;
            }
        }
    }
    return count;
}

} // namespace

bool looks_like_pdf(std::string_view bytes) noexcept {
    const std::string_view head = bytes.substr(0, std::min<std::size_t>(bytes.size(), 1024));
    return head.find("%PDF-") != std::string_view::npos;
}

ExtractedDocument extract_document_from_pdf(
    std::string_view pdf_bytes,
    PdfExtractionInfo* out_info) {
    ExtractedDocument doc;
    PdfExtractionInfo info;
    info.is_pdf = looks_like_pdf(pdf_bytes);
    if (!info.is_pdf) {
        if (out_info) *out_info = info;
        return doc;
    }

    info.title = extract_info_string(pdf_bytes, "Title");
    info.author = extract_info_string(pdf_bytes, "Author");
    std::string raw_date = extract_info_string(pdf_bytes, "ModDate");
    if (raw_date.empty()) {
        raw_date = extract_info_string(pdf_bytes, "CreationDate");
    }
    info.published_date = normalize_pdf_date(raw_date);
    if (info.published_date.empty()) {
        info.published_date = extract_xmp_date(pdf_bytes);
    }
    info.page_count = count_pdf_pages(pdf_bytes);

    doc.title = info.title;
    doc.published_at = info.published_date;

    std::string raw_extracted;
    std::size_t pos = 0;
    while ((pos = pdf_bytes.find("stream", pos)) != std::string_view::npos &&
           raw_extracted.size() < kMaxTotalPdfTextBytes) {
        if (pos > 0 && std::isalpha(static_cast<unsigned char>(pdf_bytes[pos - 1]))) {
            pos += 6;
            continue;
        }
        std::size_t data_start = pos + 6;
        if (data_start < pdf_bytes.size() && pdf_bytes[data_start] == '\r') ++data_start;
        if (data_start < pdf_bytes.size() && pdf_bytes[data_start] == '\n') {
            ++data_start;
        } else {
            pos += 6;
            continue;
        }

        const std::size_t end_pos = pdf_bytes.find("endstream", data_start);
        if (end_pos == std::string_view::npos) break;

        std::size_t data_end = end_pos;
        if (data_end > data_start && pdf_bytes[data_end - 1] == '\n') --data_end;
        if (data_end > data_start && pdf_bytes[data_end - 1] == '\r') --data_end;

        const std::size_t dict_search_start = (pos > 512) ? (pos - 512) : 0;
        const std::string_view dict_ctx = pdf_bytes.substr(dict_search_start, pos - dict_search_start);
        const bool is_non_text =
            dict_ctx.find("/Subtype /Image") != std::string_view::npos ||
            dict_ctx.find("/Subtype/Image") != std::string_view::npos ||
            dict_ctx.find("/Subtype /Type1C") != std::string_view::npos ||
            dict_ctx.find("/Subtype /CIDFontType0C") != std::string_view::npos ||
            dict_ctx.find("/Subtype /OpenType") != std::string_view::npos;

        ++info.streams_total;
        if (!is_non_text) {
            const std::string_view stream_payload = pdf_bytes.substr(data_start, data_end - data_start);
            const bool is_flate =
                dict_ctx.find("/FlateDecode") != std::string_view::npos ||
                dict_ctx.find("/Fl ") != std::string_view::npos;

            if (is_flate) {
#if CSCRAPE_HAS_ZLIB
                std::string decompressed;
                if (decompress_flate(stream_payload, decompressed)) {
                    ++info.streams_decompressed;
                    if (decompressed.find("BT") != std::string::npos) {
                        const std::size_t before = raw_extracted.size();
                        extract_text_from_content_stream(decompressed, raw_extracted);
                        if (raw_extracted.size() > before) {
                            std::string pg = trim_pdf_text(
                                std::string_view(raw_extracted).substr(before));
                            if (!pg.empty()) info.page_texts.push_back(std::move(pg));
                        }
                    }
                }
#endif
            } else if (stream_payload.find("BT") != std::string_view::npos) {
                const std::size_t before = raw_extracted.size();
                extract_text_from_content_stream(stream_payload, raw_extracted);
                if (raw_extracted.size() > before) {
                    std::string pg = trim_pdf_text(
                        std::string_view(raw_extracted).substr(before));
                    if (!pg.empty()) info.page_texts.push_back(std::move(pg));
                }
            }
        }

        pos = end_pos + 9;
    }

    doc.text = trim_pdf_text(raw_extracted);
    doc.word_count = count_words_sv(doc.text);

    if (out_info) *out_info = std::move(info);
    return doc;
}

ExtractedDocument extract_document_from_pdf_file(
    const std::filesystem::path& path,
    PdfExtractionInfo* out_info) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        if (out_info) *out_info = PdfExtractionInfo{};
        return {};
    }
    const auto sz = ifs.tellg();
    if (sz <= 0) {
        if (out_info) *out_info = PdfExtractionInfo{};
        return {};
    }
    std::string bytes(static_cast<std::size_t>(sz), '\0');
    ifs.seekg(0);
    if (!ifs.read(bytes.data(), sz)) {
        if (out_info) *out_info = PdfExtractionInfo{};
        return {};
    }
    ExtractedDocument doc = extract_document_from_pdf(bytes, out_info);
    if (doc.title.empty()) {
        doc.title = path.filename().string();
    }
    return doc;
}

} // namespace intel
