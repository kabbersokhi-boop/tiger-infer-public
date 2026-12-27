#include "gguf.hpp"
#include "gguf_reader.hpp"
#include "work_guard.hpp"

#include <algorithm>
#include <chrono>
#include <mutex>
#include <string>

namespace tiger {
namespace {

using gguf_detail::Reader;
using gguf_detail::add;
using gguf_detail::multiply;
using Clock = std::chrono::steady_clock;
constexpr std::size_t index_limit = 4096;
constexpr std::size_t encoded_metadata_limit = 32 * 1024 * 1024;
constexpr std::size_t array_limit = 1'000'000;

double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

MetadataType read_type(Reader& reader) {
    const auto value = reader.read<std::uint32_t>();
    if (value > static_cast<unsigned>(MetadataType::f64)) {
        throw std::invalid_argument("unknown GGUF metadata type");
    }
    return static_cast<MetadataType>(value);
}

MetadataScalar scalar(Reader& reader, MetadataType type) {
    switch (type) {
        case MetadataType::u8: return std::uint64_t(reader.read<std::uint8_t>());
        case MetadataType::i8: return std::int64_t(std::bit_cast<std::int8_t>(reader.read<std::uint8_t>()));
        case MetadataType::u16: return std::uint64_t(reader.read<std::uint16_t>());
        case MetadataType::i16: return std::int64_t(std::bit_cast<std::int16_t>(reader.read<std::uint16_t>()));
        case MetadataType::u32: return std::uint64_t(reader.read<std::uint32_t>());
        case MetadataType::i32: return std::int64_t(std::bit_cast<std::int32_t>(reader.read<std::uint32_t>()));
        case MetadataType::u64: return reader.read<std::uint64_t>();
        case MetadataType::i64: return std::bit_cast<std::int64_t>(reader.read<std::uint64_t>());
        case MetadataType::f32: return double(std::bit_cast<float>(reader.read<std::uint32_t>()));
        case MetadataType::f64: return std::bit_cast<double>(reader.read<std::uint64_t>());
        case MetadataType::string: return reader.string();
        case MetadataType::boolean: {
            const auto value = reader.read<std::uint8_t>();
            if (value <= 1) {
                return bool(value);
            }
            throw std::invalid_argument("invalid GGUF boolean");
        }
        case MetadataType::array: break;
    }
    throw std::invalid_argument("nested GGUF arrays are unsupported");
}

std::size_t aligned(std::size_t offset, std::size_t alignment) {
    return add(offset, (alignment - offset % alignment) % alignment);
}

void padding(Bytes bytes) {
    if (std::any_of(bytes.begin(), bytes.end(), [](auto byte) { return byte != 0; })) {
        throw std::invalid_argument("nonzero GGUF alignment padding");
    }
}

void identifier(std::string_view key) {
    if (key.empty() || !std::all_of(key.begin(), key.end(), [](char ch) {
            return (ch >= 'A' && ch <= 'Z') || (ch >= 'a' && ch <= 'z') ||
                   (ch >= '0' && ch <= '9') || ch == '_' || ch == '.';
        })) {
        throw std::invalid_argument("invalid GGUF identifier");
    }
}

}

bool MetadataValue::same_encoding(const MetadataValue& other) const noexcept {
    return type_ == other.type_ && element_type_ == other.element_type_ && count_ == other.count_ &&
        std::ranges::equal(bytes_, other.bytes_);
}

MetadataScalar MetadataValue::scalar() const {
    Reader reader(bytes_);
    return tiger::scalar(reader, type_);
}

void MetadataValue::visit_array(void (*visitor)(void*, MetadataScalar), void* context) const {
    if (type_ != MetadataType::array) {
        throw std::invalid_argument("GGUF metadata value is not an array");
    }
    Reader reader(bytes_);
    for (std::size_t i = 0; i < count_; ++i) {
        visitor(context, tiger::scalar(reader, element_type_));
    }
}

GGUFModel::GGUFModel(const std::filesystem::path& path, WorkGuard* guard) {
    // Serialize admissions and integrity scans within a process.
    static std::mutex load_mutex;
    const std::lock_guard load_lock(load_mutex);
    if (guard) { guard->check(nullptr, true); }
    auto start = Clock::now();
    file_ = std::make_shared<MappedFile>(path);
    stats_.mapping_ms = file_->mapping_ms();
    stats_.open_and_admission_ms = elapsed(start) - stats_.mapping_ms;
    const auto file = file_->bytes();
    stats_.mapped_bytes = file.size();

    start = Clock::now();
    Reader reader(file.first(std::min(file.size(), encoded_metadata_limit)));
    if (reader.read<std::uint32_t>() != 0x46554747u) {
        throw std::invalid_argument("bad GGUF magic");
    }
    if (reader.read<std::uint32_t>() != 3) {
        throw std::invalid_argument("GGUF requires little-endian version 3");
    }
    const auto tensors = reader.read<std::uint64_t>();
    const auto keys = reader.read<std::uint64_t>();
    if (tensors == 0 || tensors > index_limit || keys > index_limit) {
        throw std::invalid_argument("GGUF tensor or metadata count exceeds its limit");
    }
    stats_.parser_owned_upper_bound = (tensors + keys) * 256 + 4096;
    for (std::size_t i = 0; i < keys; ++i) {
        const auto key = reader.string(65535);
        identifier(key);
        MetadataValue value{};
        value.type_ = read_type(reader);
        value.element_type_ = value.type_;
        value.count_ = 1;
        if (value.type_ == MetadataType::array) {
            value.element_type_ = read_type(reader);
            value.count_ = reader.read<std::uint64_t>();
            if (value.count_ > array_limit || value.count_ > reader.remaining() ||
                value.element_type_ == MetadataType::array) {
                throw std::invalid_argument("invalid GGUF metadata array");
            }
        }
        const auto begin = reader.position();
        for (std::size_t j = 0; j < value.count_; ++j) {
            scalar(reader, value.element_type_);
        }
        value.bytes_ = file.subspan(begin, reader.position() - begin);
        if (!metadata_.emplace(key, value).second) {
            throw std::invalid_argument("duplicate GGUF metadata key");
        }
    }
    std::size_t alignment = 32;
    if (const auto it = metadata_.find("general.alignment"); it != metadata_.end()) {
        if (it->second.type() != MetadataType::u32) {
            throw std::invalid_argument("GGUF alignment must be uint32");
        }
        alignment = std::get<std::uint64_t>(it->second.scalar());
        if (alignment == 0 || alignment > 4096 || alignment % 8 != 0) {
            throw std::invalid_argument("unsupported GGUF alignment");
        }
    }
    if (metadata_.contains("split.count") || metadata_.contains("split.no") ||
        metadata_.contains("split.tensors.count")) {
        throw std::invalid_argument("GGUF shards are unsupported");
    }
    std::vector<TensorInfo*> by_offset;
    by_offset.reserve(tensors);
    for (std::size_t i = 0; i < tensors; ++i) {
        TensorInfo info{};
        info.name = reader.string(64);
        identifier(info.name);
        info.rank = reader.read<std::uint32_t>();
        if (info.rank == 0 || info.rank > info.dimensions.size()) {
            throw std::invalid_argument("invalid tensor rank");
        }
        info.rows = 1;
        for (std::size_t axis = 0; axis < info.rank; ++axis) {
            const auto dimension = reader.read<std::uint64_t>();
            if (dimension == 0) {
                throw std::invalid_argument("zero GGUF tensor dimension");
            }
            info.dimensions[axis] = dimension;
            if (axis > 0) {
                info.rows = multiply(info.rows, dimension);
            }
        }
        info.type = static_cast<TensorType>(reader.read<std::uint32_t>());
        const auto layout = tensor_layout(info.type);
        if (info.dimensions[0] % layout.block_elements != 0) {
            throw std::invalid_argument("GGUF first dimension does not contain whole quantization blocks");
        }
        info.row_bytes = multiply(info.dimensions[0] / layout.block_elements, layout.block_bytes);
        info.bytes = multiply(info.row_bytes, info.rows);
        info.relative_offset = reader.read<std::uint64_t>();
        if (info.relative_offset % alignment != 0) {
            throw std::invalid_argument("misaligned GGUF tensor offset");
        }
        const auto [entry, inserted] = tensors_.emplace(info.name, info);
        if (!inserted) {
            throw std::invalid_argument("duplicate GGUF tensor name");
        }
        by_offset.push_back(&entry->second);
    }

    const auto data_start = aligned(reader.position(), alignment);
    if (data_start > file.size()) {
        throw std::invalid_argument("truncated GGUF tensor data start");
    }
    padding(file.subspan(reader.position(), data_start - reader.position()));
    std::sort(by_offset.begin(), by_offset.end(), [](const auto* a, const auto* b) {
        return a->relative_offset < b->relative_offset;
    });
    std::size_t previous_end = data_start;
    for (auto* info : by_offset) {
        info->absolute_offset = add(data_start, info->relative_offset);
        const auto end = add(info->absolute_offset, info->bytes);
        if (info->absolute_offset != aligned(previous_end, alignment) || end > file.size()) {
            throw std::invalid_argument("overlap, gap or out-of-file GGUF tensor extent");
        }
        padding(file.subspan(previous_end, info->absolute_offset - previous_end));
        previous_end = end;
        stats_.tensor_bytes = add(stats_.tensor_bytes, info->bytes);
    }
    if (file.size() > aligned(previous_end, alignment)) {
        throw std::invalid_argument("excess bytes after GGUF tensors");
    }
    padding(file.subspan(previous_end));
    config_ = validate_qwen2(*this);
    stats_.parsing_ms = elapsed(start);

    start = Clock::now();
    for (const auto* info : by_offset) {
        validate_tensor_values(TensorView(*info, file_), guard);
    }
    if (guard) { guard->check(nullptr, true); }
    stats_.integrity_ms = elapsed(start);
    admit_memory(0);
}

const MetadataValue& GGUFModel::metadata(std::string_view key) const {
    const auto it = metadata_.find(key);
    if (it == metadata_.end()) {
        throw std::invalid_argument("missing GGUF metadata: " + std::string(key));
    }
    return it->second;
}

TensorView GGUFModel::tensor(std::string_view name) const {
    const auto it = tensors_.find(name);
    if (it == tensors_.end()) {
        throw std::invalid_argument("missing GGUF tensor: " + std::string(name));
    }
    return TensorView(it->second, file_);
}

}
