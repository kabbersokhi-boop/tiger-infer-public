#include "kernels.hpp"
#include "gguf.hpp"
#include "model.hpp"
#include "speculative.hpp"
#include "inference_error.hpp"
#include "internal.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string_view.h>

#include <memory>
#include <chrono>

#include <stdexcept>

namespace nb = nanobind;
using namespace nanobind::literals;

namespace {

using Packed = nb::ndarray<nb::numpy, const std::uint8_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using Read = nb::ndarray<nb::numpy, const float, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Write = nb::ndarray<nb::numpy, float, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

template <typename Array>
Array checked_view(nb::handle object, nb::handle array_type) {
    if (Py_TYPE(object.ptr()) != reinterpret_cast<PyTypeObject*>(array_type.ptr())) {
        throw nb::type_error("expected an exact numpy.ndarray");
    }
    Array view;
    if (!nb::try_cast(object, view, false)) {
        throw nb::type_error("expected native-endian dtype, rank, C-contiguous layout and writability");
    }
    if (reinterpret_cast<std::uintptr_t>(view.data()) % alignof(typename Array::Scalar) != 0) {
        throw std::invalid_argument("FP32 arrays must be aligned to alignof(float)");
    }
    return view;
}


nb::object metadata_scalar(tiger::MetadataScalar value) {
    return std::visit([](auto item) -> nb::object { return nb::cast(item); }, value);
}

tiger::Kernel selected_kernel(std::string_view name, bool allow_auto = false) {
    if (allow_auto && name == "auto") {
#ifdef TIGER_PORTABLE
        return tiger::hardware().avx2 ? tiger::Kernel::avx2 : tiger::Kernel::scalar;
#else
        return tiger::Kernel::avx2;
#endif
    }
    if (name == "scalar") {
        return tiger::Kernel::scalar;
    }
    if (name == "avx2") {
        return tiger::Kernel::avx2;
    }
    if (name == "avx512") {
        return tiger::Kernel::avx512;
    }
    throw std::invalid_argument("unknown tensor GEMV kernel");
}

tiger::ActivationPolicy selected_activation(std::string_view name) {
    if (name == "fp32") return tiger::ActivationPolicy::fp32;
    if (name == "int8_vnni") return tiger::ActivationPolicy::int8_vnni;
    throw std::invalid_argument("unknown activation policy");
}

struct Int8Workspace {
    explicit Int8Workspace(std::size_t columns) : scratch(columns) {}
    tiger::Q4ActivationWorkspace scratch;
    std::mutex writer;
};

void bind_int8(nb::module_& m, const nb::object& array_type) {
    using namespace tiger;
    nb::class_<Int8Workspace> workspace(m, "Int8Workspace");
    workspace.def("__init__", [](Int8Workspace* self, std::size_t columns) {
        nb::gil_scoped_release release;
        new (self) Int8Workspace(columns);
    }, "max_columns"_a);
    workspace.def_prop_ro("reserved_bytes", [](const Int8Workspace& self) {
        return self.scratch.reserved_bytes();
    });
    workspace.def("gemv", [array_type](Int8Workspace& self, nb::handle packed, nb::handle x,
                                       nb::handle out, std::string_view kernel) {
        const auto q = checked_view<Packed>(packed, array_type);
        const auto a = checked_view<Read>(x, array_type);
        const auto y = checked_view<Write>(out, array_type);
        const auto choice = kernel == "scalar" ? Int8Dot::scalar : kernel == "vnni" ? Int8Dot::vnni :
            throw std::invalid_argument("expected scalar or vnni INT8 kernel");
        const auto rows = q.shape(0), columns = a.size();
        const auto bytes = packed_size(rows, columns);
        if (q.shape(1) != bytes / rows || y.size() != rows) {
            throw std::invalid_argument("incorrect packed matrix or output shape");
        }
        detail::disallow_overlap(a.data(), columns * sizeof(float), y.data(), rows * sizeof(float));
        using Clock = std::chrono::steady_clock;
        Clock::time_point start, prepared, end;
        {
            nb::gil_scoped_release release;
            const std::unique_lock lock(self.writer, std::try_to_lock);
            if (!lock.owns_lock()) throw std::runtime_error("INT8 workspace is already active");
            start = Clock::now();
            self.scratch.prepare({a.data(), columns});
            prepared = Clock::now();
            self.scratch.gemv({q.data(), bytes}, {y.data(), rows}, choice);
            end = Clock::now();
        }
        nb::dict timing;
        timing["quantize_ms"] = std::chrono::duration<double, std::milli>(prepared - start).count();
        timing["product_ms"] = std::chrono::duration<double, std::milli>(end - prepared).count();
        return timing;
    }, "packed"_a, "x"_a, "out"_a, "kernel"_a = "vnni");
}

nb::dict config_dict(const tiger::ModelConfig& c) {
    nb::dict result;
    result["architecture"] = "qwen2";
    result["embedding"] = c.embedding;
    result["layers"] = c.layers;
    result["intermediate"] = c.intermediate;
    result["attention_heads"] = c.attention_heads;
    result["kv_heads"] = c.kv_heads;
    result["head_dimension"] = c.head_dimension;
    result["vocabulary"] = c.vocabulary;
    result["context"] = c.context;
    result["rope_dimension"] = c.rope_dimension;
    result["rope_base"] = c.rope_base;
    result["rms_epsilon"] = c.rms_epsilon;
    result["tied_embeddings"] = c.tied_embeddings;
    result["output_tensor"] = c.tied_embeddings ? "token_embd.weight" : "output.weight";
    result["tokenizer_model"] = nb::cast(c.tokenizer_model);
    result["tokenizer_pre"] = nb::cast(c.tokenizer_pre);
    result["bos"] = c.bos;
    result["eos"] = c.eos;
    result["padding"] = c.padding;
    result["add_bos"] = c.add_bos;
    result["add_eos"] = c.add_eos;
    result["kv_bytes_per_token_fp16"] = c.kv_bytes_per_token();
    return result;
}

void bind_gguf(nb::module_& m, const nb::object& array_type) {
    using Model = tiger::GGUFModel;
    using MappedBytes = nb::ndarray<nb::numpy, const std::uint8_t, nb::ndim<1>, nb::c_contig,
                                    nb::device::cpu>;
    nb::class_<Model> model(m, "GGUFModel");
    model.def("__init__", [](Model* self, const std::string& path) {
        nb::gil_scoped_release release;
        new (self) Model(path);
    }, "path"_a);
    model.def("metadata", [](const Model& self) {
        std::size_t estimated = self.metadata().size() * 512;
        for (const auto& [key, value] : self.metadata()) {
            if (value.type() == tiger::MetadataType::string) {
                estimated += 4 * value.encoded_bytes();
            }
            estimated += 2 * key.size();
        }
        tiger::admit_memory(estimated);
        nb::dict result;
        for (const auto& [key, value] : self.metadata()) {
            if (value.type() == tiger::MetadataType::array) {
                nb::dict descriptor;
                descriptor["count"] = value.count();
                descriptor["element_type_code"] = static_cast<unsigned>(value.element_type());
                result[nb::cast(key)] = descriptor;
            } else {
                result[nb::cast(key)] = metadata_scalar(value.scalar());
            }
        }
        return result;
    });
    model.def("metadata_array", [](const Model& self, std::string_view key) {
        const auto& value = self.metadata(key);
        tiger::admit_memory(value.count() * 96 + 4 * value.encoded_bytes());
        nb::list result;
        value.visit_array([](void* context, tiger::MetadataScalar item) {
            static_cast<nb::list*>(context)->append(metadata_scalar(item));
        }, &result);
        return result;
    }, "key"_a);
    model.def("tensor_names", [](const Model& self) {
        nb::list names;
        for (const auto& [name, info] : self.tensors()) {
            names.append(nb::cast(name));
        }
        return names;
    });
    model.def("tensor_info", [](const Model& self, std::string_view name) {
        const auto view = self.tensor(name);
        const auto& info = view.info();
        nb::dict result;
        nb::list dimensions;
        for (std::size_t i = 0; i < info.rank; ++i) {
            dimensions.append(info.dimensions[i]);
        }
        result["dimensions"] = dimensions;
        result["type"] = nb::cast(tiger::tensor_layout(info.type).name);
        result["type_code"] = static_cast<unsigned>(info.type);
        result["bytes"] = info.bytes;
        result["row_bytes"] = info.row_bytes;
        result["rows"] = info.rows;
        result["relative_offset"] = info.relative_offset;
        result["absolute_offset"] = info.absolute_offset;
        return result;
    }, "name"_a);
    model.def("tensor_bytes", [](const Model& self, std::string_view name) {
        auto view = std::make_unique<tiger::TensorView>(self.tensor(name));
        const auto bytes = view->bytes();
        nb::capsule owner(view.get(), [](void* ptr) noexcept { delete static_cast<tiger::TensorView*>(ptr); });
        view.release();
        return MappedBytes(bytes.data(), {bytes.size()}, owner);
    }, "name"_a, nb::rv_policy::reference);
    model.def("config", [](const Model& self) { return config_dict(self.config()); });
    model.def("memory", [](const Model& self) {
        const auto stats = self.load_stats();
        std::size_t resident;
        {
            nb::gil_scoped_release release;
            resident = self.resident_bytes();
        }
        nb::dict result;
        result["mapped_bytes"] = stats.mapped_bytes;
        result["tensor_bytes"] = stats.tensor_bytes;
        result["parser_owned_upper_bound_bytes"] = stats.parser_owned_upper_bound;
        result["resident_mapping_bytes"] = resident;
        result["native_gemv_scratch_heap_bytes"] = 0;
        result["mapping_ms"] = stats.mapping_ms;
        result["open_and_admission_ms"] = stats.open_and_admission_ms;
        result["parsing_ms_including_config"] = stats.parsing_ms;
        result["integrity_ms"] = stats.integrity_ms;
        return result;
    });
    model.def("read_row", [array_type](const Model& self, std::string_view name, std::size_t row,
                                     nb::handle output) {
        const auto y = checked_view<Write>(output, array_type);
        const auto view = self.tensor(name);
        nb::gil_scoped_release release;
        view.read_row(row, {y.data(), y.shape(0)});
    }, "name"_a, "row"_a, "out"_a);
    model.def("batch_rows", [array_type](const Model& self, std::string_view name,
                                            std::size_t first, nb::handle input,
                                            nb::handle output, std::string_view policy) {
        using X = nb::ndarray<nb::numpy, const float, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
        using Y = nb::ndarray<nb::numpy, float, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
        const auto x = checked_view<X>(input, array_type);
        const auto y = checked_view<Y>(output, array_type);
        const auto tensor = self.tensor(name);
        if (!x.shape(0) || x.shape(0) > tiger::max_batch || y.shape(0) != x.shape(0) ||
            x.shape(1) != tensor.info().dimensions[0] || y.shape(1) > tensor.info().rows) {
            throw std::invalid_argument("incorrect tensor batch shape");
        }
        const auto kernel = selected_kernel(policy);
        nb::gil_scoped_release release;
        tensor.batch_rows(first, y.shape(1), x.shape(0), {x.data(), x.size()},
                          {y.data(), y.size()}, y.shape(1), kernel);
    }, "name"_a, "first"_a, "x"_a, "out"_a, "kernel"_a = "avx2");
    model.def("gemv", [array_type](const Model& self, std::string_view name, nb::handle input,
                                 nb::handle output, std::string_view kernel) {
        const auto x = checked_view<Read>(input, array_type);
        const auto y = checked_view<Write>(output, array_type);
        const auto view = self.tensor(name);
        const auto choice = selected_kernel(kernel);
        nb::gil_scoped_release release;
        view.gemv({x.data(), x.shape(0)}, {y.data(), y.shape(0)}, choice);
    }, "name"_a, "x"_a, "out"_a, "kernel"_a = "avx512");
    model.def("gemv_rows", [array_type](const Model& self, std::string_view name, std::size_t first,
                                      nb::handle input, nb::handle output, std::string_view kernel) {
        const auto x = checked_view<Read>(input, array_type);
        const auto y = checked_view<Write>(output, array_type);
        const auto view = self.tensor(name);
        const auto choice = selected_kernel(kernel);
        nb::gil_scoped_release release;
        view.gemv_rows(first, {x.data(), x.shape(0)}, {y.data(), y.shape(0)}, choice);
    }, "name"_a, "first"_a, "x"_a, "out"_a, "kernel"_a = "avx512");
    m.def("process_memory", [] {
        tiger::ProcessMemory memory;
        {
            nb::gil_scoped_release release;
            memory = tiger::process_memory();
        }
        nb::dict result;
        result["rss_bytes"] = memory.rss;
        result["peak_rss_bytes"] = memory.peak_rss;
        result["anonymous_bytes"] = memory.anonymous;
        result["file_backed_bytes"] = memory.file_backed;
        result["swap_bytes"] = memory.swap;
        return result;
    });
}

nb::dict guard_dict(const tiger::GuardMetrics& g) {
    nb::dict result;
    result["peak_millicelsius"] = g.peak_millicelsius;
    result["cooldown_ms"] = g.cooldown_ms;
    result["pacing_ms"] = g.pacing_ms;
    result["thermal_samples"] = g.samples;
    result["thermal_pauses"] = g.pauses;
    result["paced_waits"] = g.paced_waits;
    result["host_swapout_pages"] = g.swapout_pages;
    return result;
}

tiger::CacheOptions cache_options(std::shared_ptr<tiger::CacheRuntime> runtime, std::string_view policy,
                                  bool reuse, std::string_view name, tiger::Kernel body, tiger::Kernel head) {
    tiger::PrefillPolicy selected;
    if (policy == "serial") {
        selected = tiger::PrefillPolicy::serial;
    } else if (policy == "batched") {
        selected = tiger::PrefillPolicy::batched;
    } else {
        throw std::invalid_argument("unknown prefill policy");
    }
    return {std::move(runtime), selected, reuse, tiger::prefix_key(body, head, name)};
}

nb::dict cache_dict(const tiger::CacheMetrics& metrics) {
    const auto& a = metrics.arena;
    nb::dict d;
    d["page_size"] = a.page_size;
    d["page_bytes"] = a.page_bytes;
    d["capacity_pages"] = a.capacity;
    d["allocated_pages"] = a.occupied;
    d["free_pages"] = a.free_pages;
    d["peak_occupied_pages"] = a.peak_occupied;
    d["active_private_pages"] = a.private_pages;
    d["shared_pages"] = a.shared_pages;
    d["cached_inactive_pages"] = a.inactive_cached_pages;
    d["active_references"] = a.active_references;
    d["cached_references"] = a.cached_references;
    nb::list refs;
    for (auto count : a.references_per_page) {
        refs.append(count);
    }
    d["references_per_page"] = refs;
    d["pool_bytes"] = a.pool_bytes;
    d["mapped_bytes"] = a.mapped_bytes;
    d["resident_bytes"] = a.resident_bytes;
    d["occupied_bytes"] = a.occupied_bytes;
    d["metadata_reservation_bytes"] = a.metadata_bytes + metrics.registry_bytes;
    d["context_capacity"] = metrics.context_capacity;
    d["allocation_attempts_failed"] = a.failed_allocations;
    d["allocations"] = a.allocations;
    d["releases"] = a.releases;
    d["allocation_ms"] = a.allocation_ms;
    d["release_ms"] = a.release_ms;
    d["prefix_entries"] = metrics.prefix_entries;
    d["prefix_capacity"] = metrics.prefix_capacity;
    d["prefix_lookups"] = metrics.prefix_lookups;
    d["prefix_hits"] = metrics.prefix_hits;
    d["prefix_misses"] = metrics.prefix_misses;
    d["reused_tokens"] = metrics.reused_tokens;
    d["recomputed_tokens"] = metrics.recomputed_tokens;
    d["evicted_entries"] = metrics.evicted_entries;
    d["cleared_entries"] = metrics.cleared_entries;
    d["logical_kv_bytes"] = metrics.active_logical_bytes;
    d["active_committed_tail_bytes"] = metrics.active_tail_bytes;
    d["shared_reference_bytes"] = metrics.shared_reference_bytes;
    d["cow_pages"] = metrics.cow_pages;
    d["cow_bytes"] = metrics.cow_bytes;
    d["suffix_pages_reclaimed"] = metrics.suffix_pages_reclaimed;
    d["prefix_lookup_ms"] = metrics.lookup_ms;
    d["rollback_ms"] = metrics.rollback_ms;
    return d;
}

void bind_inference(nb::module_& m, const nb::object& array_type) {
    using Model = tiger::Model;
    using Session = tiger::Session;
    using IDs = nb::ndarray<nb::numpy, const std::uint32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
    using States = nb::ndarray<nb::numpy, float, nb::ndim<2>, nb::c_contig, nb::device::cpu>;

    nb::class_<tiger::MemoryReservation>(m, "MemoryReservation").def(nb::init<std::size_t>());
    nb::class_<tiger::WorkGuard>(m, "WorkGuard")
        .def(nb::init<bool, int>(), "enabled"_a = true, "pause_millicelsius"_a = 86000)
        .def("check", [](tiger::WorkGuard& self, bool force) {
            nb::gil_scoped_release release;
            self.check(nullptr, force);
        }, "force"_a = true)
        .def("metrics", [](const tiger::WorkGuard& self) { return guard_dict(self.metrics()); });
    nb::class_<Model> model(m, "Model");
    model.def(nb::new_([](const std::string& path, bool guarded, int guard_pause) {
        nb::gil_scoped_release release;
        return std::make_shared<Model>(path, guarded, guard_pause);
    }), "path"_a, "guarded"_a = true, "guard_pause_millicelsius"_a = 86000);
    model.def("config", [](const Model& self) { return config_dict(self.config()); });
    model.def("load_guard", [](const Model& self) { return guard_dict(self.load_guard()); });
    model.def("token_mask", [](const Model& self) {
        const auto mask = self.token_mask();
        return nb::bytes(reinterpret_cast<const char*>(mask.data()), mask.size());
    });
    model.def("mapped_stats", [](const Model& self) {
        const auto& file = self.file();
        const auto& load = file.load_stats();
        std::size_t mapped_rss;
        {
            nb::gil_scoped_release release;
            mapped_rss = file.resident_bytes();
        }
        nb::dict d;
        d["mapped_bytes"] = load.mapped_bytes;
        d["mapped_rss_bytes"] = mapped_rss;
        d["parser_owned_upper_bound_bytes"] = load.parser_owned_upper_bound;
        d["model_extra_reservation_bytes"] = self.reserved_bytes();
        d["tensor_bytes"] = load.tensor_bytes;
        return d;
    });

    nb::class_<tiger::CacheRuntime> runtime(m, "CacheRuntime");
    runtime.def(nb::new_([](std::shared_ptr<Model> model, std::size_t page_size, std::size_t pages, std::size_t entries, std::size_t capacity) {
        nb::gil_scoped_release release;
        return std::make_shared<tiger::CacheRuntime>(std::move(model), page_size, pages, entries, capacity);
    }), "model"_a, "page_size"_a = 16, "pool_pages"_a = 0, "prefix_entries"_a = 8,
        "context_capacity"_a = tiger::default_context_capacity);
    runtime.def("cache_metrics", [](const tiger::CacheRuntime& self) {
        tiger::CacheMetrics metrics;
        {
            nb::gil_scoped_release release;
            metrics = self.metrics();
        }
        return cache_dict(metrics);
    });
    runtime.def("clear_prefix_cache", &tiger::CacheRuntime::clear_prefix_cache,
                nb::call_guard<nb::gil_scoped_release>());

    runtime.def("clear_namespace", &tiger::CacheRuntime::clear_namespace, "name"_a,
                nb::call_guard<nb::gil_scoped_release>());
    nb::class_<Session> session(m, "Session");
    session.def("__init__", [](Session* self, std::shared_ptr<Model> model, std::size_t capacity,
                               std::string_view kernel, std::string_view head_kernel, bool guarded,
                               std::shared_ptr<tiger::CacheRuntime> runtime, std::string_view policy,
                               bool reuse, std::string_view name, int guard_pause, std::string_view activation) {
        const auto body = selected_kernel(kernel, true);
        const auto head = head_kernel.empty() ? body : selected_kernel(head_kernel);
        auto cache = cache_options(std::move(runtime), policy, reuse, name, body, head);
        cache.activation = selected_activation(activation);
        nb::gil_scoped_release release;
        new (self) Session(std::move(model), capacity, body, head, guarded, std::move(cache), guard_pause);
    }, "model"_a, "context_capacity"_a = tiger::default_context_capacity, "kernel"_a = "auto",
       "head_kernel"_a = "", "guarded"_a = true, "runtime"_a.none() = nb::none(),
       "prefill_policy"_a = "serial", "prefix_cache"_a = false, "cache_namespace"_a = "local",
       "guard_pause_millicelsius"_a = 86000, "activation_policy"_a = "fp32");
    session.def("forward", [array_type](Session& self, std::uint32_t token, nb::handle output) {
        const auto out = checked_view<Write>(output, array_type);
        nb::gil_scoped_release release;
        self.forward(token, {out.data(), out.shape(0)});
    }, "token"_a, "logits_out"_a);
    session.def("prefill", [array_type](Session& self, nb::handle tokens, nb::handle output) {
        const auto ids = checked_view<IDs>(tokens, array_type);
        const auto out = checked_view<Write>(output, array_type);
        nb::gil_scoped_release release;
        self.prefill({ids.data(), ids.shape(0)}, {out.data(), out.shape(0)});
    }, "token_ids"_a, "logits_out"_a);
    session.def("trace", [array_type](Session& self, std::uint32_t token, nb::handle output,
                                     nb::handle selected, nb::handle states) {
        const auto out = checked_view<Write>(output, array_type);
        const auto indices = checked_view<IDs>(selected, array_type);
        const auto trace = checked_view<States>(states, array_type);
        if (trace.shape(0) == 0 || trace.shape(0) - 1 != indices.shape(0) ||
            trace.shape(1) != self.trace_width() || trace.shape(0) > 257) {
            throw std::invalid_argument("incorrect forward trace shape");
        }
        nb::gil_scoped_release release;
        self.trace(token, {out.data(), out.shape(0)}, {indices.data(), indices.shape(0)},
                   {trace.data(), trace.shape(0) * trace.shape(1)});
    }, "token"_a, "logits_out"_a, "layers"_a, "trace_out"_a);
    session.def_prop_ro("trace_width", &Session::trace_width);
    session.def("get_committed_logits", [array_type](const Session& self, nb::handle output) {
        const auto out = checked_view<Write>(output, array_type);
        nb::gil_scoped_release release;
        self.get_committed_logits({out.data(), out.shape(0)});
    }, "out"_a);
    session.def("stage_batch", [array_type](Session& self, nb::handle tokens, nb::handle output,
                                         bool optimized, bool trace) {
        const auto ids = checked_view<IDs>(tokens, array_type);
        const auto out = checked_view<States>(output, array_type);
        if (!ids.shape(0) || ids.shape(0) > tiger::max_batch ||
            out.shape(0) != ids.shape(0) || out.shape(1) != self.vocabulary()) {
            throw std::invalid_argument("expected uint32[K] and float32[K, vocabulary] for 1 <= K <= 8");
        }
        nb::gil_scoped_release release;
        return self.stage_batch({ids.data(), ids.shape(0)}, {out.data(), out.size()}, optimized, trace);
    }, "candidate_ids"_a, "logits_out"_a, "optimized"_a = true, "trace"_a = false);
    session.def("get_staged_trace", [array_type](const Session& self, std::uint64_t handle, nb::handle output) {
        using Trace = nb::ndarray<nb::numpy, float, nb::ndim<3>, nb::c_contig, nb::device::cpu>;
        const auto out = checked_view<Trace>(output, array_type);
        if (!out.shape(0) || out.shape(0) > tiger::max_batch ||
            out.shape(1) != self.batch_trace_rows() || out.shape(2) != self.trace_width()) {
            throw std::invalid_argument("incorrect batch diagnostic trace shape");
        }
        nb::gil_scoped_release release;
        self.get_staged_trace(handle, {out.data(), out.size()});
    }, "handle"_a, "out"_a);
    session.def("copy_committed_kv", [array_type](const Session& self, std::size_t position, nb::handle output) {
        using HalfBits = nb::ndarray<nb::numpy, std::uint16_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
        const auto out = checked_view<HalfBits>(output, array_type);
        nb::gil_scoped_release release;
        self.copy_committed_kv(position, {out.data(), out.size()});
    }, "position"_a, "out"_a);
    session.def_prop_ro("batch_trace_rows", &Session::batch_trace_rows);
    session.def("commit_prefix", &Session::commit_prefix, "handle"_a, "accepted_count"_a,
                nb::call_guard<nb::gil_scoped_release>());
    session.def("rollback", &Session::rollback, "handle"_a);
    session.def("next_token", [](const Session& self) {
        nb::gil_scoped_release release;
        return self.next_token();
    });
    session.def("reset", &Session::reset);
    session.def("truncate", &Session::truncate, "sequence_length"_a);
    session.def("cancel", &Session::cancel);
    session.def("metrics", [](const Session& self) {
        const auto name = [](tiger::Kernel kernel) {
            switch (kernel) {
                case tiger::Kernel::scalar: return "scalar";
                case tiger::Kernel::avx2: return "avx2";
                case tiger::Kernel::avx512: return "avx512";
            }
            return "unknown";
        };
        const auto state = self.metrics();
        auto result = guard_dict(state.guard);
        result["body_kernel"] = name(self.body_kernel());
        result["head_kernel"] = name(self.head_kernel());
        result["activation_policy"] = nb::cast(tiger::activation_name(self.activation_policy()));
        result["activation_workspace_bytes"] = state.activation_workspace_bytes;
        result["vnni_projections"] = state.vnni_projections;
        result["length"] = state.length;
        result["capacity"] = state.capacity;
        result["kv_bytes"] = state.kv_bytes;
        result["kv_backing_bytes"] = state.kv_backing_bytes;
        result["kv_blocks"] = state.kv_blocks;
        result["kv_page_size"] = state.kv_page_size;
        result["reused_prompt_tokens"] = state.reused_prompt_tokens;
        result["computed_prompt_tokens"] = state.computed_prompt_tokens;
        result["prefix_publish_failures"] = state.prefix_publish_failures;
        result["prefill_ms"] = state.prefill_ms;
        result["history_tokens"] = state.history_tokens;
        result["history_prefill_ms"] = state.history_prefill_ms;
        result["rope_bytes"] = state.rope_bytes;
        result["workspace_bytes"] = state.workspace_bytes;
        result["reserved_bytes"] = state.reserved_bytes;
        result["evaluated_tokens"] = state.evaluated_tokens;
        result["staged_tokens"] = state.staged_tokens;
        result["computed_stage_tokens"] = state.computed_stage_tokens;
        result["committed_tokens"] = state.committed_tokens;
        result["rejected_tokens"] = state.rejected_tokens;
        result["failed_stages"] = state.failed_stages;
        result["batch_workspace_bytes"] = state.batch_workspace_bytes;
        result["staged_logit_bytes"] = state.staged_logit_bytes;
        result["diagnostic_bytes"] = state.diagnostic_bytes;
        result["staged_kv_bytes"] = state.staged_kv_bytes;
        result["output_calls"] = state.output_calls;
        result["attention_ms"] = state.attention_ms;
        result["ffn_ms"] = state.ffn_ms;
        result["output_ms"] = state.output_ms;
        result["guarded_wall_ms"] = state.guarded_wall_ms;
        return result;
    });
}

template <class T>
nb::list list_of(std::span<const T> values) {
    nb::list result;
    for (const auto& value : values) {
        result.append(value);
    }
    return result;
}

nb::dict round_dict(const tiger::RoundRecord& r) {
    nb::dict d;
    d["round"] = r.id;
    d["source"] = nb::cast(r.source);
    d["fallback_reason"] = nb::cast(r.reason);
    d["selected_k"] = r.selected_k;
    d["proposed"] = r.proposed;
    d["accepted"] = r.accepted;
    d["candidate_ids"] = list_of(std::span<const std::uint32_t>(r.candidates).first(r.proposed));
    const bool abandoned = r.stop == tiger::StopReason::aborted;
    d["rejected_ids"] = abandoned ? nb::list() :
        list_of(std::span<const std::uint32_t>(r.candidates).first(r.proposed).subspan(r.accepted));
    d["first_rejected"] = r.accepted < r.proposed && r.stop != tiger::StopReason::aborted
        ? nb::cast(r.accepted) : nb::none();
    d["emitted_ids"] = list_of(std::span<const std::uint32_t>(r.emitted).first(r.emitted_count));
    d["logical_output_length"] = r.output_length;
    d["pending"] = !abandoned && r.pending ? nb::cast(*r.pending) : nb::none();
    d["target_frontier"] = abandoned ? nb::none() : nb::cast(r.target_frontier);
    d["draft_frontier"] = abandoned ? nb::none() : nb::cast(r.draft_frontier);
    d["correction"] = r.correction ? nb::cast(*r.correction) : nb::none();
    d["bonus"] = r.bonus ? nb::cast(*r.bonus) : nb::none();
    d["target_forwards"] = r.target_forwards;
    d["draft_forwards"] = r.draft_forwards;
    d["verification_rows"] = r.verification_rows;
    d["verification_policy"] = r.verify == tiger::Verify::serial ? "serial" : "batched";
    d["draft_sync_ms"] = r.draft_sync_ms;
    d["proposal_ms"] = r.proposal_ms;
    d["verification_ms"] = r.verification_ms;
    d["reconciliation_ms"] = r.reconciliation_ms;
    d["target_only_ms"] = r.target_only_ms;
    d["wall_ms"] = r.wall_ms;
    d["cooldown_ms"] = r.cooldown_ms;
    d["rss_bytes"] = r.memory.rss;
    d["peak_rss_bytes"] = r.memory.peak_rss;
    d["swap_bytes"] = r.memory.swap;
    d["stop"] = nb::cast(tiger::stop_name(r.stop));
    d["failure_code"] = r.failure_code.empty() ? nb::none() : nb::cast(r.failure_code);
    d["error"] = r.error[0] ? nb::cast(r.error.data()) : nb::none();
    return d;
}

void bind_decoder(nb::module_& m, const nb::object& array_type) {
    using namespace tiger;
    using IDs = nb::ndarray<nb::numpy, const std::uint32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
    nb::class_<Decoder> decoder(m, "Decoder");
    decoder.def("__init__", [array_type](Decoder* self, std::shared_ptr<Model> target,
                                        std::shared_ptr<Model> draft, nb::handle stop_ids, std::size_t capacity,
                                        std::size_t limit, std::string_view kernel, std::string_view mode,
                                        std::size_t k, std::string_view schedule, std::string_view verify,
                                        double temperature, std::uint64_t seed, bool guarded,
                                        std::shared_ptr<CacheRuntime> target_runtime,
                                        std::shared_ptr<CacheRuntime> draft_runtime, std::string_view policy,
                                        bool reuse, std::string_view name, int guard_pause, std::string_view activation) {
        const auto eos = checked_view<IDs>(stop_ids, array_type);
        DecodeOptions o;
        o.capacity = capacity;
        o.limit = limit;
        o.candidates = k;
        o.kernel = selected_kernel(kernel, true);
        if (mode == "speculative") o.mode = DecodeMode::speculative;
        else if (mode == "adaptive") o.mode = DecodeMode::adaptive;
        else if (mode == "lookup") o.mode = DecodeMode::lookup;
        else if (mode != "serial") throw std::invalid_argument("unknown decode mode");
        if (schedule == "delayed") o.schedule = Schedule::delayed;
        else if (schedule != "eager") throw std::invalid_argument("unknown speculative schedule");
        if (verify == "serial") o.verify = Verify::serial;
        else if (verify != "batched") throw std::invalid_argument("unknown verification policy");
        o.temperature = temperature;
        o.seed = seed;
        o.guarded = guarded;
        o.guard_pause = guard_pause;
        const bool draft_reuse = reuse && !!draft;
        o.target_cache = cache_options(std::move(target_runtime), policy, reuse, name, o.kernel, o.kernel);
        o.target_cache.activation = selected_activation(activation);
        o.draft_cache = cache_options(std::move(draft_runtime), policy, draft_reuse, name, o.kernel, o.kernel);
        nb::gil_scoped_release release;
        new (self) Decoder(std::move(target), std::move(draft), {eos.data(), eos.size()}, o);
    }, "target"_a, "draft"_a.none(), "eog_ids"_a, "context_capacity"_a = tiger::default_context_capacity,
       "limit"_a = 32, "kernel"_a = "auto", "mode"_a = "serial", "k"_a = 4,
       "schedule"_a = "eager", "verify"_a = "batched", "temperature"_a = 0.0, "seed"_a = 0,
       "guarded"_a = true, "target_runtime"_a.none() = nb::none(), "draft_runtime"_a.none() = nb::none(),
       "prefill_policy"_a = "serial", "prefix_cache"_a = false, "cache_namespace"_a = "local",
       "guard_pause_millicelsius"_a = 86000, "activation_policy"_a = "fp32");
    decoder.def("begin", [array_type](Decoder& self, nb::handle prompt) {
        const auto ids = checked_view<IDs>(prompt, array_type);
        nb::gil_scoped_release release;
        self.begin({ids.data(), ids.size()});
    }, "prompt_ids"_a);
    decoder.def("advance", [](Decoder& self) {
        RoundRecord r;
        {
            nb::gil_scoped_release release;
            r = self.advance();
        }
        return round_dict(r);
    });
    decoder.def("get_committed_logits", [array_type](const Decoder& self, nb::handle output) {
        const auto out = checked_view<Write>(output, array_type);
        nb::gil_scoped_release release;
        self.get_committed_logits({out.data(), out.size()});
    }, "out"_a);
    decoder.def("cancel", &Decoder::cancel);
    decoder.def("metrics", [](const Decoder& self) {
        const auto s = self.metrics();
        const auto limits = self.guard_limits();
        auto d = guard_dict(s.guard);
        d["guard_pause_millicelsius"] = limits[0];
        d["guard_resume_millicelsius"] = limits[1];
        d["guard_abort_millicelsius"] = limits[2];
        d["rounds"] = s.rounds;
        d["emitted"] = s.emitted;
        d["proposed"] = s.proposed;
        d["accepted"] = s.accepted;
        d["acceptance_rate"] = s.proposed ? static_cast<double>(s.accepted) / s.proposed : 0.;
        d["draft_forwards"] = s.draft_forwards;
        d["target_forwards"] = s.target_forwards;
        d["verification_batches"] = list_of(std::span<const std::size_t>(s.verification_batches));
        d["corrections"] = s.corrections;
        d["bonuses"] = s.bonuses;
        d["prefill_ms"] = s.prefill_ms;
        d["draft_prefill_ms"] = s.draft_prefill_ms;
        d["target_reused_prompt_tokens"] = s.target_reused;
        d["target_computed_prompt_tokens"] = s.target_prompt;
        d["draft_reused_prompt_tokens"] = s.draft_reused;
        d["draft_computed_prompt_tokens"] = s.draft_prompt;
        d["prefill_cooldown_ms"] = s.prefill_cooldown_ms;
        d["wall_ms"] = s.wall_ms;
        d["decode_cooldown_ms"] = s.cooldown_ms;
        d["excluding_cooldown_ms"] = std::max(0., s.wall_ms - s.cooldown_ms);
        d["wall_tokens_s"] = s.wall_ms > 0 ? 1000 * s.emitted / s.wall_ms : 0.;
        d["excluding_cooldown_tokens_s"] = s.wall_ms > s.cooldown_ms ?
            1000 * s.emitted / (s.wall_ms - s.cooldown_ms) : 0.;
        d["time_to_first_token_ms"] = s.emitted ? s.prefill_ms + s.first_round_ms : 0.;
        d["decoder_reservation_bytes"] = s.reserved_bytes;
        d["target_session_reservation_bytes"] = s.target_session_bytes;
        d["activation_policy"] = nb::cast(activation_name(self.activation_policy()));
        d["activation_workspace_bytes"] = s.activation_workspace_bytes;
        d["vnni_projections"] = s.vnni_projections;
        d["draft_session_reservation_bytes"] = s.draft_session_bytes;
        d["stop"] = nb::cast(stop_name(s.stop));
        return d;
    });
}

}

NB_MODULE(_tiger_core, m) {
    nb::exception<tiger::Cancelled>(m, "Cancelled", PyExc_RuntimeError);
    nb::exception<tiger::ThermalAbort>(m, "ThermalAbort", PyExc_RuntimeError);
    nb::exception<tiger::MemoryAbort>(m, "MemoryAbort", PyExc_RuntimeError);
    nb::exception<tiger::CacheExhausted>(m, "CacheExhausted", PyExc_RuntimeError);
    const nb::object array_type = nb::module_::import_("numpy").attr("ndarray");
    const auto gemv = [&](const char* name, tiger::Gemv kernel) {
        m.def(name, [array_type, kernel](nb::handle packed, nb::handle x, nb::handle out) {
            const auto q = checked_view<Packed>(packed, array_type);
            const auto a = checked_view<Read>(x, array_type);
            const auto y = checked_view<Write>(out, array_type);
            const auto rows = q.shape(0);
            const auto columns = a.shape(0);
            const auto bytes = tiger::packed_size(rows, columns);
            if (q.shape(1) != bytes / rows || y.shape(0) != rows) {
                throw std::invalid_argument("incorrect packed matrix or output shape");
            }
            nb::gil_scoped_release release;
            kernel({q.data(), bytes}, rows, columns, {a.data(), columns}, {y.data(), rows});
        }, "packed"_a, "x"_a, "out"_a);
    };
    gemv("gemv_scalar", tiger::gemv_scalar);
    gemv("gemv_avx2", tiger::gemv_avx2);
    gemv("gemv_avx512", tiger::gemv_avx512);
    bind_int8(m, array_type);
    bind_gguf(m, array_type);
    bind_inference(m, array_type);
    bind_decoder(m, array_type);

    const auto rmsnorm = [&](const char* name, auto kernel) {
        m.def(name, [array_type, kernel](nb::handle x, nb::handle weights, double epsilon, nb::handle out) {
            const auto a = checked_view<Read>(x, array_type);
            const auto w = checked_view<Read>(weights, array_type);
            const auto y = checked_view<Write>(out, array_type);
            nb::gil_scoped_release release;
            kernel({a.data(), a.shape(0)}, {w.data(), w.shape(0)}, epsilon, {y.data(), y.shape(0)});
        }, "x"_a, "weight"_a, "epsilon"_a, "out"_a);
    };
    rmsnorm("rmsnorm_scalar", tiger::rmsnorm_scalar);
    rmsnorm("rmsnorm", tiger::rmsnorm_avx2);

    m.def("swiglu", [array_type](nb::handle gate, nb::handle up, nb::handle out) {
        const auto g = checked_view<Read>(gate, array_type);
        const auto u = checked_view<Read>(up, array_type);
        const auto y = checked_view<Write>(out, array_type);
        nb::gil_scoped_release release;
        tiger::swiglu({g.data(), g.shape(0)}, {u.data(), u.shape(0)}, {y.data(), y.shape(0)});
    }, "gate"_a, "up"_a, "out"_a);

    m.def("hardware", [] {
        const auto hw = tiger::hardware();
        nb::dict result;
        result["tiger_lake"] = hw.tiger_lake;
        result["avx2"] = hw.avx2;
        result["avx512"] = hw.avx512;
        result["vnni"] = hw.vnni;
        result["tigerlake_isa"] = hw.tigerlake_isa;
        result["xcr0"] = hw.xcr0;
        return result;
    });
    m.def("runtime_info", [] {
        std::array<int, 4> cpus;
        {
            nb::gil_scoped_release release;
            cpus = tiger::verify_openmp();
        }
        nb::list workers;
        for (const auto cpu : cpus) {
            workers.append(cpu);
        }
        nb::dict result;
        result["worker_cpus"] = workers;
        result["physical_cores"] = cpus.size();
        result["dynamic"] = false;
        return result;
    });
}
