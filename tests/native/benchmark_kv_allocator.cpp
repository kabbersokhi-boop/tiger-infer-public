#include "attention.hpp"
#include "work_guard.hpp"

#include <chrono>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <unistd.h>

namespace {

using Clock = std::chrono::steady_clock;

double time_ms(Clock::time_point tick) {
    return std::chrono::duration<double, std::milli>(Clock::now() - tick).count();
}

tiger::ModelConfig geometry(std::string_view model) {
    tiger::ModelConfig c{};
    if (model == "draft") {
        c.layers = 24;
        c.head_dimension = 64;
        c.attention_heads = 14;
    } else if (model == "target") {
        c.layers = 28;
        c.head_dimension = 128;
        c.attention_heads = 12;
    } else {
        throw std::invalid_argument("unknown allocator geometry");
    }
    c.kv_heads = 2;
    return c;
}

}

int main(int argc, char** argv) {
    try {
        if (argc != 3) {
            throw std::invalid_argument("expected model geometry and page size (0 for contiguous)");
        }
        const auto c = geometry(argv[1]);
        const auto block = std::stoul(argv[2]);
        if (block != 0 && block != 8 && block != 16 && block != 32) {
            throw std::invalid_argument("invalid page size");
        }
        const auto os_page = sysconf(_SC_PAGESIZE);
        if (os_page <= 0) {
            throw std::runtime_error("cannot determine host page size");
        }
        tiger::WorkGuard guard;
        guard.check(nullptr, true);
        double pool_ms = 0;
        std::unique_ptr<tiger::KVArena> arena;
        if (block) {
            const auto tick = Clock::now();
            arena = std::make_unique<tiger::KVArena>(block, c.kv_bytes_per_token(), 1024 / block + 8);
            pool_ms = time_ms(tick);
        }
        std::cout << "{\"pool_creation_ms\":" << pool_ms << ",\"samples\":[\n";
        bool needs_comma = false;
        for (const auto length : {9u, 17u, 33u, 129u, 513u, 1024u}) {
            for (int run = 0; run < 3; ++run) {
                guard.check(nullptr, true);
                double allocation, rollback = 0, release, touch = 0;
                std::size_t occupied, resident = 0;
                std::size_t rollback_bytes = 0;
                if (arena) {
                    std::array<tiger::Page, 128> pages;
                    const auto count = (length + block - 1) / block;
                    auto tick = Clock::now();
                    for (std::size_t i = 0; i < count; ++i) {
                        pages[i] = *arena->acquire();
                    }
                    allocation = time_ms(tick);
                    tick = Clock::now();
                    // Touch one word per host page. This commits the physical
                    // pages without performing or simulating Transformer math.
                    for (std::size_t i = 0; i < count; ++i) {
                        for (std::size_t word = 0; word < arena->page_bytes() / 2; word += os_page / 2) {
                            static_cast<volatile std::uint16_t*>(pages[i].words)[word] = 1;
                        }
                    }
                    touch = time_ms(tick);
                    const auto state = arena->metrics();
                    occupied = state.occupied_bytes;
                    resident = state.resident_bytes;
                    const auto keep = (length / 2 + block - 1) / block;
                    tick = Clock::now();
                    for (auto i = keep; i < count; ++i) arena->release(pages[i].handle, tiger::PageOwner::session);
                    rollback = time_ms(tick);
                    rollback_bytes = (count - keep) * arena->page_bytes();
                    tick = Clock::now();
                    for (std::size_t i = 0; i < keep; ++i) arena->release(pages[i].handle, tiger::PageOwner::session);
                    release = time_ms(tick);
                    if (arena->metrics().occupied) throw std::logic_error("allocator leaked a page");
                } else {
                    const auto bytes = 1024 * c.kv_bytes_per_token();
                    tiger::MemoryReservation reservation(bytes + 65536);
                    auto tick = Clock::now();
                    auto contiguous = std::make_unique<tiger::KVCache>(c, 1024);
                    allocation = time_ms(tick);
                    occupied = contiguous->bytes();
                    tick = Clock::now();
                    contiguous.reset();
                    release = time_ms(tick);
                }
                const auto memory = tiger::process_memory();
                if (needs_comma) std::cout << ",\n";
                needs_comma = true;
                std::cout << "{\"length\":" << length << ",\"repetition\":" << run
                          << ",\"logical_bytes\":" << length * c.kv_bytes_per_token()
                          << ",\"occupied_bytes\":" << occupied
                          << ",\"unused_payload_bytes\":" << occupied - length * c.kv_bytes_per_token()
                          << ",\"allocation_ms\":" << allocation;
                if (arena) {
                    std::cout << ",\"resident_pool_bytes\":" << resident << ",\"touch_ms\":" << touch
                              << ",\"half_rollback_ms\":" << rollback
                              << ",\"half_rollback_reclaimed_bytes\":" << rollback_bytes;
                }
                std::cout                          << ",\"release_ms\":" << release << ",\"rss_bytes\":" << memory.rss
                          << ",\"peak_rss_bytes\":" << memory.peak_rss << ",\"process_swap_bytes\":" << memory.swap << "}";
            }
        }
        guard.check(nullptr, true);
        const auto thermal = guard.metrics();
        std::cout << "\n],\"pool_bytes\":" << (arena ? arena->metrics().pool_bytes : 0)
                  << ",\"resident_pool_after_release_bytes\":" << (arena ? arena->metrics().resident_bytes : 0)
                  << ",\"peak_millicelsius\":" << thermal.peak_millicelsius
                  << ",\"cooldown_ms\":" << thermal.cooldown_ms << ",\"host_swapout_pages\":" << thermal.swapout_pages << "}\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
