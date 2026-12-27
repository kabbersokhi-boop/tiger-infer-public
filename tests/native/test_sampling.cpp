#include "decoding_policy.hpp"
#include "sampler.hpp"
#include "speculative.hpp"

#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace {

void check(bool ok, const char* message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}

template <class F>
void rejects(F operation) {
    try {
        operation();
    } catch (const std::exception&) {
        return;
    }
    throw std::runtime_error("expected an exception");
}

void sampling() {
    tiger::Sampler s(96310132);
    using Distribution = std::array<double, 4>;
    const auto compare = [&](const Distribution& p, const Distribution& q) {
        std::array<int, 4> observed{};
        constexpr int n = 100'000;
        for (int i = 0; i < n; ++i) {
            const auto token = s.draw(q);
            ++observed[s.accept(token, p, q) ? token : s.correction(p, q)];
        }
        for (std::size_t i = 0; i < p.size(); ++i) {
            const double expected = n * p[i];
            const double sigma = std::sqrt(expected * (1 - p[i]));
            check(std::abs(observed[i] - expected) <= 6 * sigma, "categorical distribution differs from target");
        }
        std::cout << "Frequencies";
        for (auto count : observed) {
            std::cout << ' ' << count;
        }
        std::cout << '\n';
    };
    compare({0.1, 0.2, 0.4, 0.3}, {0.5, 0.3, 0.1, 0.1});
    compare({0.1, 0.2, 0.4, 0.3}, {0.1, 0.2, 0.4, 0.3});
    compare({0.2, 0.8, 0., 0.}, {0., 0., 0.7, 0.3});
    compare({0.25, 0., 0.75, 0.}, {0.25, 0.25, 0.25, 0.25});
    const Distribution p{0., 0., 1e-300, 0.}, q{0., 0., 0., 0.};
    check(s.correction(p, q) == 2, "small positive residual mass");
    rejects([&] { s.correction(q, q); });
    rejects([&] { s.accept(0, p, q); });
    rejects([&] { s.draw(q); });
    tiger::Sampler a(13), b(13);
    for (int i = 0; i < 128; ++i) {
        const auto u = a.uniform();
        check(u >= 0 && u < 1 && u == b.uniform(), "RNG interval and reproducibility");
    }
    const float inf = std::numeric_limits<float>::infinity();
    const float max = std::numeric_limits<float>::max();
    const std::array<float, 4> x{max, -max, inf, max};
    const std::array<std::uint8_t, 4> mask{1, 1, 0, 1};
    Distribution out{};
    tiger::temperature_distribution(x, mask, 1e-300, out);
    check(out == Distribution{0.5, 0, 0, 0.5}, "stable temperature normalization and masking");
    check(tiger::greedy_token(x, mask) == 0, "first assigned token breaks greedy ties");
    rejects([&] { tiger::temperature_distribution(x, std::array<std::uint8_t, 4>{1, 1, 1, 1}, 1, out); });
}

void scheduling() {
    for (std::size_t k = 1; k <= tiger::max_batch; ++k) {
        for (std::size_t reject = 0; reject <= k; ++reject) {
            tiger::RoundRecord r;
            r.proposed = k;
            std::iota(r.candidates.begin(), r.candidates.end(), 10);
            std::size_t checked = 0;
            tiger::resolve_candidates(r, k + 1,
                [&](std::size_t i) -> std::optional<std::uint32_t> {
                    check(checked++ == i, "incorrect verification positions");
                    return i == reject ? std::optional{100u} : std::nullopt;
                }, [] { return 200u; }, [](auto) { return false; });
            check(r.accepted == reject && r.emitted_count == reject + 1, "wrong accepted prefix length");
            check(checked == std::min(reject + 1, k), "checked after first rejection");
            check(r.emitted[reject] == (reject == k ? 200 : 100), "wrong correction or bonus");
            check(std::equal(r.candidates.begin(), r.candidates.begin() + reject, r.emitted.begin()),
                  "wrong candidate output order");
        }
        for (std::size_t stop = 0; stop < k; ++stop) {
            tiger::RoundRecord r;
            r.proposed = k;
            std::iota(r.candidates.begin(), r.candidates.end(), 10);
            tiger::resolve_candidates(r, k + 1,
                [](auto) -> std::optional<std::uint32_t> { return std::nullopt; },
                []() -> std::uint32_t { throw std::runtime_error("bonus after EOG"); },
                [&](auto id) { return id == stop + 10; });
            check(r.accepted == stop + 1 && r.emitted_count == stop + 1, "accepted EOG not terminal");
        }
    }
    tiger::AdaptivePolicy slow, fast;
    check(slow.choose(8, 20).k == 0, "adaptive starts serial");
    for (auto* policy : {&slow, &fast}) {
        for (int j = 0; j < 2; ++j) policy->observe_serial(100);
        check(policy->choose(8, 18).k == 2, "first adaptive probe");
        const double t = policy == &slow ? 550 : 140;
        policy->observe_round(2, 2, 1, 2, t, t);
        check(policy->choose(8, 15).k == 4, "second adaptive probe");
        policy->observe_round(4, 4, 3, 4, t, t);
    }
    check(slow.choose(8, 16).k == 0, "unprofitable speculation must retire");
    check(fast.choose(8, 16).k == 4, "profitable speculation should continue");
    const std::array<std::uint32_t, 9> ids{1, 2, 3, 4, 5, 7, 8, 1, 2};
    std::array<std::uint32_t, 3> out{};
    check(tiger::lookup_candidates(ids, out) == 3 && out == std::array<std::uint32_t, 3>{3, 4, 5},
          "lookup must follow a match in actual history");
    check(tiger::lookup_candidates(std::span(ids).first(6), out) == 0, "no matching history");
}

}

int main(int argc, char** argv) {
    try {
        if (argc != 2) throw std::invalid_argument("expected sampling or scheduling");
        if (std::string_view(argv[1]) == "sampling") sampling();
        else scheduling();
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
