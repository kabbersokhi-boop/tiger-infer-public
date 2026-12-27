#pragma once

#include "model_config.hpp"
#include "tensor.hpp"

#include <map>
#include <variant>
#include <vector>

namespace tiger {

enum class MetadataType : std::uint32_t {
    u8, i8, u16, i16, u32, i32, f32, boolean, string, array, u64, i64, f64
};

using MetadataScalar = std::variant<std::uint64_t, std::int64_t, double, bool, std::string_view>;

class MetadataValue {
public:
    MetadataType type() const noexcept { return type_; }
    MetadataType element_type() const noexcept { return element_type_; }
    std::size_t count() const noexcept { return count_; }
    std::size_t encoded_bytes() const noexcept { return bytes_.size(); }
    bool same_encoding(const MetadataValue& other) const noexcept;
    MetadataScalar scalar() const;
    void visit_array(void (*visitor)(void*, MetadataScalar), void* context) const;

private:
    friend class GGUFModel;
    MetadataType type_;
    MetadataType element_type_;
    std::size_t count_;
    Bytes bytes_;
};

struct LoadStats {
    double mapping_ms;
    double open_and_admission_ms;
    double parsing_ms;
    double integrity_ms;
    std::size_t mapped_bytes;
    std::size_t tensor_bytes;
    std::size_t parser_owned_upper_bound;
};

class WorkGuard;

class GGUFModel {
public:
    explicit GGUFModel(const std::filesystem::path& path, WorkGuard* guard = nullptr);
    GGUFModel(const GGUFModel&) = delete;
    GGUFModel& operator=(const GGUFModel&) = delete;
    GGUFModel(GGUFModel&&) noexcept = default;
    GGUFModel& operator=(GGUFModel&&) noexcept = default;

    const auto& metadata() const noexcept { return metadata_; }
    const MetadataValue& metadata(std::string_view key) const;
    const auto& tensors() const noexcept { return tensors_; }
    TensorView tensor(std::string_view name) const;
    const ModelConfig& config() const noexcept { return config_; }
    const LoadStats& load_stats() const noexcept { return stats_; }
    std::size_t resident_bytes() const { return file_->resident_bytes(); }

private:
    std::shared_ptr<const MappedFile> file_;
    std::map<std::string_view, MetadataValue, std::less<>> metadata_;
    std::map<std::string_view, TensorInfo, std::less<>> tensors_;
    ModelConfig config_{};
    LoadStats stats_{};
};

}
