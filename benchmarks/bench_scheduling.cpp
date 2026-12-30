#include "Engine.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <thread>
#include <vector>

namespace {

void run_mc_trials(const Hand* hands, int n, int trials, PCG32& rng, Deck& deck,
                   double* equity_out) noexcept {
    deck.reset();
    for (int i = 0; i < n; ++i) {
        deck.remove(hands[i].hi);
        deck.remove(hands[i].lo);
    }
    deck.save();

    double wins[4] = {};
    for (int t = 0; t < trials; ++t) {
        Card board[5];
        deck.draw_board(rng, board, 5);

        HandStrength strengths[4];
        HandStrength best = 0;
        for (int p = 0; p < n; ++p) {
            Card hole[2] = {hands[p].hi, hands[p].lo};
            strengths[p] = evaluate7(hole, board);
            if (strengths[p] > best) best = strengths[p];
        }

        int num_best = 0;
        for (int p = 0; p < n; ++p) num_best += (strengths[p] == best);
        double share = 1.0 / num_best;
        for (int p = 0; p < n; ++p)
            if (strengths[p] == best) wins[p] += share;
    }

    for (int p = 0; p < n; ++p) equity_out[p] = wins[p] / trials;
}

void sweep_2way(int hero_start, int hero_end, int trials,
                std::vector<uint16_t>& table, PCG32& rng, Deck& deck) noexcept {
    for (int hero = hero_start; hero < hero_end; ++hero) {
        for (int villain = hero; villain < 169; ++villain) {
            uint32_t idx = combo_index(hero, villain);
            if (hero == villain) {
                table[idx * 2 + 0] = static_cast<uint16_t>(0.5 * EQUITY_SCALE);
                table[idx * 2 + 1] = static_cast<uint16_t>(0.5 * EQUITY_SCALE);
                continue;
            }
            int classes[2] = {hero, villain};
            Hand hands[2];
            if (!canonicalize(classes, 2, hands)) continue;
            double eq[2] = {};
            run_mc_trials(hands, 2, trials, rng, deck, eq);
            table[idx * 2 + 0] = static_cast<uint16_t>(eq[0] * EQUITY_SCALE);
            table[idx * 2 + 1] = static_cast<uint16_t>(eq[1] * EQUITY_SCALE);
        }
    }
}

void sweep_3way(int hero_start, int hero_end, int trials,
                std::vector<uint16_t>& table, PCG32& rng, Deck& deck) noexcept {
    for (int hero = hero_start; hero < hero_end; ++hero) {
        for (int v1 = hero; v1 < 169; ++v1) {
            for (int v2 = v1; v2 < 169; ++v2) {
                uint32_t idx = combo_index(hero, v1, v2);
                int classes[3] = {hero, v1, v2};
                Hand hands[3];
                if (!canonicalize(classes, 3, hands)) continue;
                double eq[3] = {};
                run_mc_trials(hands, 3, trials, rng, deck, eq);
                table[idx * 3 + 0] = static_cast<uint16_t>(eq[0] * EQUITY_SCALE);
                table[idx * 3 + 1] = static_cast<uint16_t>(eq[1] * EQUITY_SCALE);
                table[idx * 3 + 2] = static_cast<uint16_t>(eq[2] * EQUITY_SCALE);
            }
        }
    }
}

} // namespace

int main() {
    using Clock = std::chrono::steady_clock;

    unsigned int hw = std::thread::hardware_concurrency();
    unsigned int n  = (hw > 1) ? (hw - 1) : 1;
    std::printf("hardware_concurrency=%u, using %u worker threads\n\n", hw, n);

    auto bench = [&](const char* label, auto sweep_fn, size_t table_len, int trials) {
        std::vector<uint16_t> table(table_len, 0);

        // Static equal-chunk partitioning (original main.cpp)
        auto t0 = Clock::now();
        {
            int chunk = 169 / static_cast<int>(n);
            std::vector<std::thread> threads;
            threads.reserve(n);
            for (unsigned int i = 0; i < n; ++i) {
                int start = static_cast<int>(i) * chunk;
                int end   = (i == n - 1) ? 169 : start + chunk;
                threads.emplace_back([&, i, start, end]() {
                    PCG32 rng(1000ULL + i, i + 1);
                    Deck deck;
                    sweep_fn(start, end, trials, table, rng, deck);
                });
            }
            for (auto& t : threads) t.join();
        }
        auto t1 = Clock::now();
        double static_sec = std::chrono::duration<double>(t1 - t0).count();

        // Dynamic atomic scheduling (new main.cpp)
        auto t2 = Clock::now();
        {
            std::atomic<int> next_hero{0};
            std::vector<std::thread> threads;
            threads.reserve(n);
            for (unsigned int i = 0; i < n; ++i) {
                threads.emplace_back([&, i]() {
                    PCG32 rng(1000ULL + i, i + 1);
                    Deck deck;
                    int hero;
                    while ((hero = next_hero.fetch_add(1, std::memory_order_relaxed)) < 169) {
                        sweep_fn(hero, hero + 1, trials, table, rng, deck);
                    }
                });
            }
            for (auto& t : threads) t.join();
        }
        auto t3 = Clock::now();
        double dynamic_sec = std::chrono::duration<double>(t3 - t2).count();

        std::printf("%-32s  static=%.3fs  dynamic=%.3fs  speedup=%.2fx\n",
                    label, static_sec, dynamic_sec, static_sec / dynamic_sec);
    };

    bench("2-way (14,365 x 5,000 trials)", sweep_2way, NUM_2WAY * 2, 5000);
    bench("3-way (818,805 x 100 trials)",  sweep_3way, NUM_3WAY * 3, 100);
    return 0;
}
