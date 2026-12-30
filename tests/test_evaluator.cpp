#include "Evaluator.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <iostream>

namespace {

int g_failures = 0;

void check(bool cond, const char* label) {
    if (!cond) {
        std::cerr << "[FAIL] " << label << "\n";
        ++g_failures;
    }
}

void test_ranking_sanity() {
    auto eval = [](std::array<Card, 7> c) {
        return evaluate7(&c[0], &c[2]);
    };

    // Royal flush vs steel wheel
    auto royal = eval({
        make_card(12, 0), make_card(11, 0), make_card(10, 0), make_card(9, 0),
        make_card(8, 0),  make_card(0, 1),  make_card(1, 2)
    });
    auto steel_wheel = eval({
        make_card(12, 0), make_card(0, 0), make_card(1, 0), make_card(2, 0),
        make_card(3, 0),  make_card(11, 1), make_card(10, 2)
    });
    check((royal >> 20) == STRAIGHT_FLUSH, "royal_is_straight_flush");
    check((steel_wheel >> 20) == STRAIGHT_FLUSH, "steel_wheel_is_straight_flush");
    check(royal > steel_wheel, "royal_beats_steel_wheel");

    // 6-high straight > wheel A-2-3-4-5
    auto six_straight = eval({
        make_card(4, 0), make_card(3, 1), make_card(2, 2), make_card(1, 3),
        make_card(0, 0), make_card(11, 1), make_card(9, 2)
    });
    auto wheel = eval({
        make_card(12, 0), make_card(3, 1), make_card(2, 2), make_card(1, 3),
        make_card(0, 0),  make_card(11, 1), make_card(9, 2)
    });
    check((six_straight >> 20) == STRAIGHT, "six_straight_category");
    check((wheel >> 20) == STRAIGHT, "wheel_category");
    check(six_straight > wheel, "six_straight_beats_wheel");

    // Two trips form a full house (higher trips, lower pair)
    auto two_trips = eval({
        make_card(12, 0), make_card(12, 1), make_card(12, 2),
        make_card(11, 0), make_card(11, 1), make_card(11, 2),
        make_card(0, 3)
    });
    auto aces_full_tens = eval({
        make_card(12, 0), make_card(12, 1), make_card(12, 2),
        make_card(8, 0),  make_card(8, 1),  make_card(1, 2),
        make_card(0, 3)
    });
    check((two_trips >> 20) == FULL_HOUSE, "two_trips_is_full_house");
    check(two_trips > aces_full_tens, "aces_full_kings_beats_aces_full_tens");

    // Quads kicker tie-breaker
    auto quad_a_k = eval({
        make_card(12, 0), make_card(12, 1), make_card(12, 2), make_card(12, 3),
        make_card(11, 0), make_card(1, 1),  make_card(0, 2)
    });
    auto quad_a_q = eval({
        make_card(12, 0), make_card(12, 1), make_card(12, 2), make_card(12, 3),
        make_card(10, 0), make_card(1, 1),  make_card(0, 2)
    });
    check((quad_a_k >> 20) == QUADS, "quad_a_k_is_quads");
    check(quad_a_k > quad_a_q, "quad_a_k_beats_quad_a_q");
}

void test_exhaustive_7card() {
    static constexpr uint64_t EXPECTED[9] = {
        23294460ULL, // HIGH_CARD
        58627800ULL, // PAIR
        31433400ULL, // TWO_PAIR
         6461620ULL, // TRIPS
         6180020ULL, // STRAIGHT
         4047644ULL, // FLUSH
         3473184ULL, // FULL_HOUSE
          224848ULL, // QUADS
           41584ULL  // STRAIGHT_FLUSH
    };
    static constexpr const char* NAMES[9] = {
        "High Card", "Pair", "Two Pair", "Trips", "Straight",
        "Flush", "Full House", "Quads", "Straight Flush"
    };

    uint64_t counts[9] = {};
    uint64_t total = 0;

    Card hole[2];
    Card board[5];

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
                                HandStrength s = evaluate7(hole, board);
                                uint32_t cat = s >> 20;
                                if (cat < 9) ++counts[cat];
                                ++total;
                            }
                        }
                    }
                }
            }
        }
    }

    std::printf("Evaluated %llu 7-card hands:\n", static_cast<unsigned long long>(total));
    check(total == 133784560ULL, "total_hands_eq_C_52_7");

    for (int cat = 0; cat < 9; ++cat) {
        bool ok = (counts[cat] == EXPECTED[cat]);
        std::printf("  [%s] %-15s got=%10llu  expected=%10llu\n",
                    ok ? "PASS" : "FAIL",
                    NAMES[cat],
                    static_cast<unsigned long long>(counts[cat]),
                    static_cast<unsigned long long>(EXPECTED[cat]));
        if (!ok) ++g_failures;
    }
}

} // namespace

int main() {
    test_ranking_sanity();
    test_exhaustive_7card();

    if (g_failures > 0) {
        std::cerr << "\n" << g_failures << " failure(s).\n";
        return 1;
    }
    std::cout << "\nAll evaluator tests passed.\n";
    return 0;
}
