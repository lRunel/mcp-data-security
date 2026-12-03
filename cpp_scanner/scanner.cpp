#include "scanner.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace py = pybind11;

namespace struct_guard {

namespace {

inline bool is_utf8_lead_byte(unsigned char b) noexcept {
    return (b & 0xC0u) != 0x80u;
}

inline void append_utf8_codepoint(std::string& out, uint32_t cp) {
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | ((cp >> 6) & 0x1Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back(static_cast<char>(0xE0u | ((cp >> 12) & 0x0Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        out.push_back(static_cast<char>(0xF0u | ((cp >> 18) & 0x07u)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

bool is_sensitive_short_num_key(std::string_view key) noexcept {
    // Keys where <5 digit numbers CAN still be sensitive (e.g., 3-digit CVV, 4-digit PIN/OTP/SSN4)
    std::string lower;
    lower.reserve(key.size());
    for (unsigned char c : key) {
        lower.push_back(static_cast<char>(std::tolower(c)));
    }
    static constexpr std::array<std::string_view, 8> kSensitiveHints = {
        "cvv", "cvc", "pin", "otp", "passcode", "ssn", "secret", "security_code"
    };
    for (auto hint : kSensitiveHints) {
        if (lower == hint || lower.find(hint) != std::string::npos) {
            return true;
        }
    }
    return false;
}

std::array<float, 4> compute_features_view(std::string_view text) noexcept {
    if (text.empty()) {
        return {0.0f, 0.0f, 0.0f, 0.0f};
    }

    std::array<uint32_t, 256> counts{};
    std::size_t char_count = 0;
    std::size_t byte_len = text.size();
    std::size_t digits = 0;
    std::size_t uppers = 0;
    std::size_t specials = 0;

    for (unsigned char c : text) {
        counts[c]++;
        if (is_utf8_lead_byte(c)) {
            char_count++;
            if (c < 128u) {
                if (std::isdigit(c)) {
                    digits++;
                } else if (std::isupper(c)) {
                    uppers++;
                } else if (!std::islower(c) && !std::isspace(c)) {
                    specials++;
                }
            }
        }
    }

    if (char_count == 0) {
        char_count = byte_len;
    }

    float entropy = 0.0f;
    const float inv_bytes = 1.0f / static_cast<float>(byte_len);
    for (uint32_t cnt : counts) {
        if (cnt > 0) {
            const float p = static_cast<float>(cnt) * inv_bytes;
            entropy -= p * std::log2(p);
        }
    }

    const float inv_chars = 1.0f / static_cast<float>(char_count);
    return {
        entropy,
        static_cast<float>(digits) * inv_chars,
        static_cast<float>(uppers) * inv_chars,
        static_cast<float>(specials) * inv_chars
    };
}

std::vector<TokenSpan> extract_tokens(
    const std::string& decoded,
    const std::vector<std::size_t>& decoded_char_to_raw_start,
    const std::vector<std::size_t>& decoded_char_to_raw_end
) {
    std::vector<TokenSpan> tokens;
    const std::size_t n_bytes = decoded.size();
    if (n_bytes == 0) {
        return tokens;
    }

    std::size_t b_idx = 0;
    std::size_t c_idx = 0;

    while (b_idx < n_bytes) {
        // Skip whitespace
        while (b_idx < n_bytes) {
            unsigned char ch = static_cast<unsigned char>(decoded[b_idx]);
            if (ch < 128u && std::isspace(ch)) {
                b_idx++;
                c_idx++;
            } else {
                break;
            }
        }
        if (b_idx >= n_bytes) {
            break;
        }

        const std::size_t tok_byte_start = b_idx;
        const std::size_t tok_char_start = c_idx;

        while (b_idx < n_bytes) {
            unsigned char ch = static_cast<unsigned char>(decoded[b_idx]);
            if (ch < 128u && std::isspace(ch)) {
                break;
            }
            b_idx++;
            if (is_utf8_lead_byte(ch)) {
                c_idx++;
            }
        }

        const std::size_t tok_byte_end = b_idx;
        const std::size_t tok_char_end = c_idx;

        if (tok_char_end > tok_char_start) {
            TokenSpan span;
            span.text = decoded.substr(tok_byte_start, tok_byte_end - tok_byte_start);
            span.rel_start = tok_char_start;
            span.rel_end = tok_char_end;
            if (!decoded_char_to_raw_start.empty() && tok_char_start < decoded_char_to_raw_start.size()) {
                span.raw_start = decoded_char_to_raw_start[tok_char_start];
                span.raw_end = decoded_char_to_raw_end[tok_char_end - 1];
            }
            span.features = compute_features_view(span.text);
            tokens.push_back(std::move(span));
        }
    }

    return tokens;
}

struct ParsedString {
    std::string decoded;
    std::size_t content_char_start = 0;
    std::size_t content_char_end = 0;
    std::vector<std::size_t> char_raw_start;
    std::vector<std::size_t> char_raw_end;
};

class FastJsonScanner {
public:
    explicit FastJsonScanner(std::string_view src) : src_(src), len_(src.size()) {}

    std::vector<ScannedField> scan() {
        skip_ws();
        if (pos_ >= len_) {
            throw std::invalid_argument("Empty JSON payload");
        }
        parse_value("$", "$", "", 0);
        skip_ws();
        if (pos_ != len_) {
            throw std::invalid_argument("Trailing characters after JSON root value");
        }
        return std::move(fields_);
    }

private:
    std::string_view src_;
    std::size_t len_ = 0;
    std::size_t pos_ = 0;       // Current byte position
    std::size_t char_pos_ = 0;  // Current Unicode codepoint position
    std::vector<ScannedField> fields_;

    static constexpr int kMaxDepth = 128;

    inline void advance_ascii() noexcept {
        pos_++;
        char_pos_++;
    }

    inline void advance_one_byte() noexcept {
        unsigned char b = static_cast<unsigned char>(src_[pos_]);
        pos_++;
        if (is_utf8_lead_byte(b)) {
            char_pos_++;
        }
    }

    void skip_ws() noexcept {
        while (pos_ < len_) {
            unsigned char c = static_cast<unsigned char>(src_[pos_]);
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
                pos_++;
                char_pos_++;
            } else {
                break;
            }
        }
    }

    uint16_t parse_hex4() {
        if (pos_ + 4 > len_) {
            throw std::invalid_argument("Incomplete \\uXXXX escape in JSON string");
        }
        uint16_t val = 0;
        for (int i = 0; i < 4; ++i) {
            unsigned char c = static_cast<unsigned char>(src_[pos_]);
            val <<= 4;
            if (c >= '0' && c <= '9') {
                val |= static_cast<uint16_t>(c - '0');
            } else if (c >= 'a' && c <= 'f') {
                val |= static_cast<uint16_t>(c - 'a' + 10);
            } else if (c >= 'A' && c <= 'F') {
                val |= static_cast<uint16_t>(c - 'A' + 10);
            } else {
                throw std::invalid_argument("Invalid hex digit in \\uXXXX escape");
            }
            advance_ascii();
        }
        return val;
    }

    ParsedString parse_string(bool track_mapping) {
        if (pos_ >= len_ || src_[pos_] != '"') {
            throw std::invalid_argument("Expected '\"' at start of JSON string");
        }
        advance_ascii();  // skip opening '"'

        ParsedString out;
        out.content_char_start = char_pos_;
        out.decoded.reserve(32);
        if (track_mapping) {
            out.char_raw_start.reserve(32);
            out.char_raw_end.reserve(32);
        }

        while (pos_ < len_) {
            unsigned char c = static_cast<unsigned char>(src_[pos_]);
            if (c == '"') {
                out.content_char_end = char_pos_;
                advance_ascii();  // skip closing '"'
                return out;
            }
            if (c < 0x20u) {
                throw std::invalid_argument("Unescaped control character in JSON string");
            }
            if (c == '\\') {
                const std::size_t esc_raw_start = char_pos_;
                advance_ascii();  // skip '\'
                if (pos_ >= len_) {
                    throw std::invalid_argument("Unterminated escape sequence in JSON string");
                }
                unsigned char esc = static_cast<unsigned char>(src_[pos_]);
                advance_ascii();
                switch (esc) {
                    case '"': out.decoded.push_back('"'); break;
                    case '\\': out.decoded.push_back('\\'); break;
                    case '/': out.decoded.push_back('/'); break;
                    case 'b': out.decoded.push_back('\b'); break;
                    case 'f': out.decoded.push_back('\f'); break;
                    case 'n': out.decoded.push_back('\n'); break;
                    case 'r': out.decoded.push_back('\r'); break;
                    case 't': out.decoded.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = parse_hex4();
                        // Handle UTF-16 surrogate pair
                        if (cp >= 0xD800u && cp <= 0xDBFFu) {
                            if (pos_ + 2 <= len_ && src_[pos_] == '\\' && src_[pos_ + 1] == 'u') {
                                advance_ascii();
                                advance_ascii();
                                uint32_t low = parse_hex4();
                                if (low >= 0xDC00u && low <= 0xDFFFu) {
                                    cp = 0x10000u + (((cp - 0xD800u) << 10) | (low - 0xDC00u));
                                }
                            }
                        }
                        append_utf8_codepoint(out.decoded, cp);
                        break;
                    }
                    default:
                        throw std::invalid_argument("Invalid escape character in JSON string");
                }
                if (track_mapping) {
                    out.char_raw_start.push_back(esc_raw_start);
                    out.char_raw_end.push_back(char_pos_);
                }
            } else {
                const std::size_t cp_raw_start = char_pos_;
                // Copy full UTF-8 codepoint bytes
                out.decoded.push_back(static_cast<char>(c));
                advance_one_byte();
                while (pos_ < len_ && !is_utf8_lead_byte(static_cast<unsigned char>(src_[pos_]))) {
                    out.decoded.push_back(src_[pos_]);
                    pos_++;
                }
                if (track_mapping) {
                    out.char_raw_start.push_back(cp_raw_start);
                    out.char_raw_end.push_back(char_pos_);
                }
            }
        }
        throw std::invalid_argument("Unterminated JSON string");
    }

    void parse_object(const std::string& norm_path, const std::string& exact_path, int depth) {
        advance_ascii();  // skip '{'
        skip_ws();
        if (pos_ < len_ && src_[pos_] == '}') {
            advance_ascii();
            return;
        }

        while (pos_ < len_) {
            skip_ws();
            if (pos_ >= len_ || src_[pos_] != '"') {
                throw std::invalid_argument("Expected string key in JSON object");
            }
            ParsedString key_parsed = parse_string(false);
            skip_ws();
            if (pos_ >= len_ || src_[pos_] != ':') {
                throw std::invalid_argument("Expected ':' after object key");
            }
            advance_ascii();  // skip ':'
            skip_ws();

            std::string child_norm = norm_path + "." + key_parsed.decoded;
            std::string child_exact = exact_path + "." + key_parsed.decoded;
            parse_value(child_norm, child_exact, key_parsed.decoded, depth + 1);

            skip_ws();
            if (pos_ < len_ && src_[pos_] == ',') {
                advance_ascii();
                continue;
            }
            if (pos_ < len_ && src_[pos_] == '}') {
                advance_ascii();
                return;
            }
            throw std::invalid_argument("Expected ',' or '}' in JSON object");
        }
        throw std::invalid_argument("Unterminated JSON object");
    }

    void parse_array(const std::string& norm_path, const std::string& exact_path, const std::string& parent_key, int depth) {
        advance_ascii();  // skip '['
        skip_ws();
        if (pos_ < len_ && src_[pos_] == ']') {
            advance_ascii();
            return;
        }

        std::size_t idx = 0;
        const std::string child_norm = norm_path + "[*]";
        while (pos_ < len_) {
            skip_ws();
            std::string child_exact = exact_path + "[" + std::to_string(idx) + "]";
            parse_value(child_norm, child_exact, parent_key, depth + 1);
            idx++;

            skip_ws();
            if (pos_ < len_ && src_[pos_] == ',') {
                advance_ascii();
                continue;
            }
            if (pos_ < len_ && src_[pos_] == ']') {
                advance_ascii();
                return;
            }
            throw std::invalid_argument("Expected ',' or ']' in JSON array");
        }
        throw std::invalid_argument("Unterminated JSON array");
    }

    void parse_number(const std::string& norm_path, const std::string& exact_path, const std::string& key) {
        const std::size_t start_byte = pos_;
        const std::size_t start_char = char_pos_;
        std::size_t digit_count = 0;

        if (pos_ < len_ && src_[pos_] == '-') {
            advance_ascii();
        }
        if (pos_ >= len_ || !std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
            throw std::invalid_argument("Invalid number literal in JSON");
        }
        while (pos_ < len_ && std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
            digit_count++;
            advance_ascii();
        }
        if (pos_ < len_ && src_[pos_] == '.') {
            advance_ascii();
            if (pos_ >= len_ || !std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
                throw std::invalid_argument("Invalid fractional part in JSON number");
            }
            while (pos_ < len_ && std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
                digit_count++;
                advance_ascii();
            }
        }
        if (pos_ < len_ && (src_[pos_] == 'e' || src_[pos_] == 'E')) {
            advance_ascii();
            if (pos_ < len_ && (src_[pos_] == '+' || src_[pos_] == '-')) {
                advance_ascii();
            }
            if (pos_ >= len_ || !std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
                throw std::invalid_argument("Invalid exponent in JSON number");
            }
            while (pos_ < len_ && std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
                digit_count++;
                advance_ascii();
            }
        }

        const std::size_t end_byte = pos_;
        const std::size_t end_char = char_pos_;

        ScannedField field;
        field.json_path = norm_path;
        field.exact_path = exact_path;
        field.key = key;
        field.value = std::string(src_.substr(start_byte, end_byte - start_byte));
        field.char_start = start_char;
        field.char_end = end_char;
        field.value_type = "number";
        field.is_string = false;
        field.fast_skip = (digit_count < 5) && !is_sensitive_short_num_key(key);
        field.features = compute_features_view(field.value);

        if (!field.fast_skip) {
            TokenSpan span;
            span.text = field.value;
            span.rel_start = 0;
            span.rel_end = end_char - start_char;
            span.raw_start = start_char;
            span.raw_end = end_char;
            span.features = field.features;
            field.tokens.push_back(std::move(span));
        }

        fields_.push_back(std::move(field));
    }

    void parse_literal(
        std::string_view expected,
        const char* val_type,
        const std::string& norm_path,
        const std::string& exact_path,
        const std::string& key
    ) {
        if (pos_ + expected.size() > len_ || src_.substr(pos_, expected.size()) != expected) {
            throw std::invalid_argument("Invalid literal in JSON payload");
        }
        const std::size_t start_char = char_pos_;
        pos_ += expected.size();
        char_pos_ += expected.size();

        ScannedField field;
        field.json_path = norm_path;
        field.exact_path = exact_path;
        field.key = key;
        field.value = std::string(expected);
        field.char_start = start_char;
        field.char_end = char_pos_;
        field.value_type = val_type;
        field.is_string = false;
        field.fast_skip = true;
        field.features = compute_features_view(expected);
        fields_.push_back(std::move(field));
    }

    void parse_value(const std::string& norm_path, const std::string& exact_path, const std::string& key, int depth) {
        if (depth > kMaxDepth) {
            throw std::invalid_argument("JSON nesting depth exceeds maximum limit (128)");
        }
        skip_ws();
        if (pos_ >= len_) {
            throw std::invalid_argument("Unexpected end of JSON input");
        }

        char c = src_[pos_];
        switch (c) {
            case '{':
                parse_object(norm_path, exact_path, depth);
                break;
            case '[':
                parse_array(norm_path, exact_path, key, depth);
                break;
            case '"': {
                ParsedString s = parse_string(true);
                ScannedField field;
                field.json_path = norm_path;
                field.exact_path = exact_path;
                field.key = key;
                field.char_start = s.content_char_start;
                field.char_end = s.content_char_end;
                field.value_type = "string";
                field.is_string = true;
                field.features = compute_features_view(s.decoded);
                field.tokens = extract_tokens(s.decoded, s.char_raw_start, s.char_raw_end);

                // Fast-skip empty/whitespace-only strings or trivial boolean-like strings ("true"/"false"/"null"/"ok")
                if (field.tokens.empty()) {
                    field.fast_skip = true;
                } else if (s.decoded.size() <= 4 && !is_sensitive_short_num_key(key)) {
                    // Check if purely short digits (<5) or trivial status word without digits/uppers/specials
                    bool all_digits = std::all_of(s.decoded.begin(), s.decoded.end(), [](unsigned char ch) {
                        return std::isdigit(ch) != 0;
                    });
                    if (all_digits) {
                        field.fast_skip = true;
                    } else if (s.decoded == "true" || s.decoded == "false" || s.decoded == "null" ||
                               s.decoded == "none" || s.decoded == "ok" || s.decoded == "yes" || s.decoded == "no") {
                        field.fast_skip = true;
                    }
                }
                field.value = std::move(s.decoded);
                fields_.push_back(std::move(field));
                break;
            }
            case 't':
                parse_literal("true", "boolean", norm_path, exact_path, key);
                break;
            case 'f':
                parse_literal("false", "boolean", norm_path, exact_path, key);
                break;
            case 'n':
                parse_literal("null", "null", norm_path, exact_path, key);
                break;
            default:
                if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
                    parse_number(norm_path, exact_path, key);
                } else {
                    throw std::invalid_argument("Unexpected token in JSON payload");
                }
                break;
        }
    }
};

}  // namespace

std::array<float, 4> compute_math_features(const std::string& text) {
    return compute_features_view(text);
}

std::vector<ScannedField> scan_json(const std::string& raw_json) {
    FastJsonScanner scanner(raw_json);
    return scanner.scan();
}

}  // namespace struct_guard

PYBIND11_MODULE(_cpp_scanner, m) {
    m.doc() = "C++17 Fast-Path JSON Scanner & Token Math Feature Extractor for StructGuard";

    py::class_<struct_guard::TokenSpan>(m, "TokenSpan")
        .def_readonly("text", &struct_guard::TokenSpan::text)
        .def_readonly("rel_start", &struct_guard::TokenSpan::rel_start)
        .def_readonly("rel_end", &struct_guard::TokenSpan::rel_end)
        .def_readonly("raw_start", &struct_guard::TokenSpan::raw_start)
        .def_readonly("raw_end", &struct_guard::TokenSpan::raw_end)
        .def_readonly("features", &struct_guard::TokenSpan::features)
        .def("to_dict", [](const struct_guard::TokenSpan& t) {
            py::dict d;
            d["text"] = t.text;
            d["rel_start"] = t.rel_start;
            d["rel_end"] = t.rel_end;
            d["raw_start"] = t.raw_start;
            d["raw_end"] = t.raw_end;
            d["features"] = t.features;
            return d;
        });

    py::class_<struct_guard::ScannedField>(m, "ScannedField")
        .def_readonly("json_path", &struct_guard::ScannedField::json_path)
        .def_readonly("exact_path", &struct_guard::ScannedField::exact_path)
        .def_readonly("key", &struct_guard::ScannedField::key)
        .def_readonly("value", &struct_guard::ScannedField::value)
        .def_readonly("char_start", &struct_guard::ScannedField::char_start)
        .def_readonly("char_end", &struct_guard::ScannedField::char_end)
        .def_readonly("value_type", &struct_guard::ScannedField::value_type)
        .def_readonly("is_string", &struct_guard::ScannedField::is_string)
        .def_readonly("fast_skip", &struct_guard::ScannedField::fast_skip)
        .def_readonly("features", &struct_guard::ScannedField::features)
        .def_readonly("tokens", &struct_guard::ScannedField::tokens)
        .def("to_dict", [](const struct_guard::ScannedField& f) {
            py::dict d;
            d["json_path"] = f.json_path;
            d["exact_path"] = f.exact_path;
            d["key"] = f.key;
            d["value"] = f.value;
            d["char_start"] = f.char_start;
            d["char_end"] = f.char_end;
            d["value_type"] = f.value_type;
            d["is_string"] = f.is_string;
            d["fast_skip"] = f.fast_skip;
            d["features"] = f.features;
            py::list tok_list;
            for (const auto& t : f.tokens) {
                py::dict td;
                td["text"] = t.text;
                td["rel_start"] = t.rel_start;
                td["rel_end"] = t.rel_end;
                td["raw_start"] = t.raw_start;
                td["raw_end"] = t.raw_end;
                td["features"] = t.features;
                tok_list.append(std::move(td));
            }
            d["tokens"] = std::move(tok_list);
            return d;
        });

    m.def("compute_math_features", &struct_guard::compute_math_features, py::arg("text"),
          "Compute [shannon_entropy, digit_ratio, uppercase_ratio, special_char_ratio]");
    m.def("scan_json", &struct_guard::scan_json, py::arg("raw_json"),
          "Recursively scan JSON string into flattened ScannedField records with exact char spans");
}
