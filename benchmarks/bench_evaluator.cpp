#include "Evaluator.hpp"
#include "Cards.hpp"
#include "Random.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <vector>

int main() {
    using Clock = std::chrono::steady_clock;

    // 1. Exhaustive C(52,7) single-core benchmark
    {
        Card hole[2];
        Card board[5];
        uint64_t checksum = 0;
        uint64_t total = 0;

        auto t0 = Clock::now();
        for (Card c0 = 0; c0 < 46; ++c0) {
            hole[0] = c0;
            for (Card c1 = c0 + 1; c1 < 47; ++c1) {
                hole[1] = c1;
                for (Card c2 = c1 + 1; c2 < 48; ++c2) {
                    board[0] = c2;
                    for (Card c3 = c2 + 1; c3 < 49; ++c3) {
                        board[1] = c3;
                        for (Card c4 = c3 + 1; c4 < 50; ++c4) {
                            board[2] = c4;
                            for (Card c5 = c4 + 1; c5 < 51; ++c5) {
                                board[3] = c5;
                                for (Card c6 = c5 + 1; c6 < 52; ++c6) {
                                    board[4] = c6;
                                    checksum += evaluate7(hole, board);
                                    ++total;
                                }
                            }
                        }
                    }
                }
            }
        }
        auto t1 = Clock::now();
        double sec = std::chrono::duration<double>(t1 - t0).count();
        double mhands = (static_cast<double>(total) / 1e6) / sec;
        std::printf("[Exhaustive C(52,7), single-core] %llu hands in %.4f s -> %.2f M hands/sec (checksum=%llu)\n",
                    static_cast<unsigned long long>(total), sec, mhands,
                    static_cast<unsigned long long>(checksum));
    }

    // 2. Random 7-card hands single-core benchmark (realistic branch entropy)
    {
        constexpr size_t N_SAMPLES = 1'000'000;
        constexpr int    PASSES    = 50;
        std::vector<Card> hands(N_SAMPLES * 7);

        PCG32 rng;
        Deck deck;
        deck.save();
        for (size_t i = 0; i < N_SAMPLES; ++i) {
            deck.draw_board(rng, &hands[i * 7], 7);
        }

        uint64_t checksum = 0;
        auto t0 = Clock::now();
        for (int p = 0; p < PASSES; ++p) {
            for (size_t i = 0; i < N_SAMPLES; ++i) {
                const Card* h = &hands[i * 7];
                checksum += evaluate7(h, h + 2);
            }
        }
        auto t1 = Clock::now();
        uint64_t total = static_cast<uint64_t>(N_SAMPLES) * PASSES;
        double sec = std::chrono::duration<double>(t1 - t0).count();
        double mhands = (static_cast<double>(total) / 1e6) / sec;
        std::printf("[Random 7-card, single-core]      %llu hands in %.4f s -> %.2f M hands/sec (checksum=%llu)\n",
                    static_cast<unsigned long long>(total), sec, mhands,
                    static_cast<unsigned long long>(checksum));
    }

    return 0;
}
