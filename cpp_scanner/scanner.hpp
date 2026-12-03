#pragma once

#include <array>
#include <cstddef>
#include <string>
#include <vector>

namespace struct_guard {

struct TokenSpan {
    std::string text;
    std::size_t rel_start = 0;   // Unicode codepoint start inside decoded field value
    std::size_t rel_end = 0;     // Unicode codepoint end inside decoded field value
    std::size_t raw_start = 0;   // Unicode codepoint start inside raw JSON payload
    std::size_t raw_end = 0;     // Unicode codepoint end inside raw JSON payload
    std::array<float, 4> features{0.0f, 0.0f, 0.0f, 0.0f};
};

struct ScannedField {
    std::string json_path;       // Normalized path, e.g. $.customer.billing.card or $.items[*].id
    std::string exact_path;      // Concrete path with array indices, e.g. $.items[0].id
    std::string key;             // Leaf object key (or parent key for array items)
    std::string value;           // Decoded UTF-8 string representation of primitive value
    std::size_t char_start = 0;  // Exact Unicode codepoint start in raw JSON (inside quotes for strings)
    std::size_t char_end = 0;    // Exact Unicode codepoint end in raw JSON (inside quotes for strings)
    std::string value_type;      // "string" | "number" | "boolean" | "null"
    bool is_string = false;      // True iff JSON value was a quoted string
    bool fast_skip = false;      // True iff safe primitive eligible to bypass neural stage
    std::array<float, 4> features{0.0f, 0.0f, 0.0f, 0.0f};
    std::vector<TokenSpan> tokens;
};

// Compute [shannon_entropy, digit_ratio, uppercase_ratio, special_char_ratio]
std::array<float, 4> compute_math_features(const std::string& text);

// Parse raw JSON string in single pass and flatten into ScannedField records
std::vector<ScannedField> scan_json(const std::string& raw_json);

}  // namespace struct_guard
