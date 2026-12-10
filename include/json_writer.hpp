#pragma once

#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

namespace gpucalib {

// Lightweight, zero-external-dependency JSON value & serializer for Hardware Profiles.
struct JsonValue {
    using Object = std::vector<std::pair<std::string, JsonValue>>;
    using Array = std::vector<JsonValue>;
    using Variant = std::variant<std::nullptr_t, bool, int64_t, double, std::string, Array, Object>;

    Variant data;

    JsonValue() : data(nullptr) {}
    JsonValue(std::nullptr_t) : data(nullptr) {}
    JsonValue(bool v) : data(v) {}
    JsonValue(int v) : data(static_cast<int64_t>(v)) {}
    JsonValue(int64_t v) : data(v) {}
    JsonValue(uint32_t v) : data(static_cast<int64_t>(v)) {}
    JsonValue(uint64_t v) : data(static_cast<int64_t>(v)) {}
    JsonValue(double v) : data(v) {}
    JsonValue(const char* s) : data(std::string(s)) {}
    JsonValue(std::string s) : data(std::move(s)) {}
    JsonValue(Array a) : data(std::move(a)) {}
    JsonValue(Object o) : data(std::move(o)) {}

    static JsonValue object() { return JsonValue(Object{}); }
    static JsonValue array() { return JsonValue(Array{}); }

    JsonValue& operator[](const std::string& key) {
        if (std::holds_alternative<std::nullptr_t>(data)) {
            data = Object{};
        }
        auto& obj = std::get<Object>(data);
        for (auto& kv : obj) {
            if (kv.first == key) {
                return kv.second;
            }
        }
        obj.emplace_back(key, JsonValue{});
        return obj.back().second;
    }

    void push_back(JsonValue val) {
        if (std::holds_alternative<std::nullptr_t>(data)) {
            data = Array{};
        }
        std::get<Array>(data).push_back(std::move(val));
    }

    bool is_null() const { return std::holds_alternative<std::nullptr_t>(data); }
    bool is_bool() const { return std::holds_alternative<bool>(data); }
    bool is_number() const {
        return std::holds_alternative<int64_t>(data) || std::holds_alternative<double>(data);
    }
    bool is_object() const { return std::holds_alternative<Object>(data); }
    bool is_array() const { return std::holds_alternative<Array>(data); }

    bool contains(const std::string& key) const {
        if (!is_object()) return false;
        const auto& obj = std::get<Object>(data);
        for (const auto& kv : obj) {
            if (kv.first == key) return true;
        }
        return false;
    }

    const JsonValue* find(const std::string& key) const {
        if (!is_object()) return nullptr;
        const auto& obj = std::get<Object>(data);
        for (const auto& kv : obj) {
            if (kv.first == key) return &kv.second;
        }
        return nullptr;
    }

    double as_double(double fallback = 0.0) const {
        if (std::holds_alternative<double>(data)) return std::get<double>(data);
        if (std::holds_alternative<int64_t>(data)) return static_cast<double>(std::get<int64_t>(data));
        return fallback;
    }

    int64_t as_int64(int64_t fallback = 0) const {
        if (std::holds_alternative<int64_t>(data)) return std::get<int64_t>(data);
        if (std::holds_alternative<double>(data)) return static_cast<int64_t>(std::get<double>(data));
        return fallback;
    }

    uint64_t as_uint64(uint64_t fallback = 0) const {
        if (std::holds_alternative<int64_t>(data)) return static_cast<uint64_t>(std::get<int64_t>(data));
        if (std::holds_alternative<double>(data)) return static_cast<uint64_t>(std::get<double>(data));
        return fallback;
    }

    bool as_bool(bool fallback = false) const {
        if (std::holds_alternative<bool>(data)) return std::get<bool>(data);
        return fallback;
    }

    std::string as_string(const std::string& fallback = "") const {
        if (std::holds_alternative<std::string>(data)) return std::get<std::string>(data);
        return fallback;
    }

    const Array& as_array() const {
        static const Array kEmpty{};
        return is_array() ? std::get<Array>(data) : kEmpty;
    }

    const Object& as_object() const {
        static const Object kEmpty{};
        return is_object() ? std::get<Object>(data) : kEmpty;
    }

    static std::string escape_string(const std::string& s) {
        std::ostringstream oss;
        for (char c : s) {
            switch (c) {
                case '"':  oss << "\\\""; break;
                case '\\': oss << "\\\\"; break;
                case '\b': oss << "\\b";  break;
                case '\f': oss << "\\f";  break;
                case '\n': oss << "\\n";  break;
                case '\r': oss << "\\r";  break;
                case '\t': oss << "\\t";  break;
                default:
                    if (static_cast<unsigned char>(c) < 0x20) {
                        oss << "\\u" << std::hex << std::setw(4) << std::setfill('0')
                            << static_cast<int>(static_cast<unsigned char>(c)) << std::dec;
                    } else {
                        oss << c;
                    }
            }
        }
        return oss.str();
    }

    void serialize(std::ostream& os, int indent = 2, int depth = 0) const {
        const std::string pad(depth * indent, ' ');
        const std::string child_pad((depth + 1) * indent, ' ');

        if (std::holds_alternative<std::nullptr_t>(data)) {
            os << "null";
        } else if (std::holds_alternative<bool>(data)) {
            os << (std::get<bool>(data) ? "true" : "false");
        } else if (std::holds_alternative<int64_t>(data)) {
            os << std::get<int64_t>(data);
        } else if (std::holds_alternative<double>(data)) {
            double v = std::get<double>(data);
            if (std::isnan(v) || std::isinf(v)) {
                os << "null";
            } else {
                std::ostringstream dss;
                dss << std::setprecision(6) << std::fixed << v;
                std::string str = dss.str();
                // Trim redundant trailing zeros while keeping at least one decimal place
                while (str.size() > 2 && str.back() == '0' && str[str.size() - 2] != '.') {
                    str.pop_back();
                }
                os << str;
            }
        } else if (std::holds_alternative<std::string>(data)) {
            os << "\"" << escape_string(std::get<std::string>(data)) << "\"";
        } else if (std::holds_alternative<Array>(data)) {
            const auto& arr = std::get<Array>(data);
            if (arr.empty()) {
                os << "[]";
                return;
            }
            os << "[\n";
            for (size_t i = 0; i < arr.size(); ++i) {
                os << child_pad;
                arr[i].serialize(os, indent, depth + 1);
                if (i + 1 < arr.size()) os << ",";
                os << "\n";
            }
            os << pad << "]";
        } else if (std::holds_alternative<Object>(data)) {
            const auto& obj = std::get<Object>(data);
            if (obj.empty()) {
                os << "{}";
                return;
            }
            os << "{\n";
            for (size_t i = 0; i < obj.size(); ++i) {
                os << child_pad << "\"" << escape_string(obj[i].first) << "\": ";
                obj[i].second.serialize(os, indent, depth + 1);
                if (i + 1 < obj.size()) os << ",";
                os << "\n";
            }
            os << pad << "}";
        }
    }

    std::string dump(int indent = 2) const {
        std::ostringstream oss;
        serialize(oss, indent, 0);
        oss << "\n";
        return oss.str();
    }

    void write_to_file(const std::string& path, int indent = 2) const {
        std::ofstream ofs(path);
        if (!ofs.is_open()) {
            throw std::runtime_error("Failed to open output JSON path: " + path);
        }
        ofs << dump(indent);
    }
};

}  // namespace gpucalib
