#include "Solver.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#ifndef JAMSOLVER_DOCS_DIR
#define JAMSOLVER_DOCS_DIR "../docs"
#endif

namespace {

constexpr uint32_t JAMS_MAGIC = 0x4A414D53;

void load_strategy_binary(const char* path, double out[NUM_STATES][NUM_HANDS]) {
    FILE* f = std::fopen(path, "rb");
    if (!f) { std::perror(path); std::exit(1); }

    uint32_t header[4] = {};
    if (std::fread(header, sizeof(uint32_t), 4, f) != 4 ||
        header[0] != JAMS_MAGIC ||
        header[2] != NUM_STATES ||
        header[3] != NUM_HANDS) {
        std::fprintf(stderr, "error: invalid strategy file %s\n", path);
        std::fclose(f);
        std::exit(1);
    }

    constexpr size_t N = NUM_STATES * NUM_HANDS;
    if (std::fread(out, sizeof(double), N, f) != N) {
        std::fprintf(stderr, "error: truncated strategy file %s\n", path);
        std::fclose(f);
        std::exit(1);
    }
    std::fclose(f);
}

// Exact conditional combo weight of villain class v given hero holds one concrete combo of class h.
// By suit symmetry, every concrete combo of class h has the same number of non-colliding combos in class v.
double cond_weight_2way(int h, int v) {
    const auto& hc = HAND_COMBOS[h];
    const auto& vc = HAND_COMBOS[v];
    uint64_t h_bits = (1ULL << hc.combos[0].hi) | (1ULL << hc.combos[0].lo);
    int valid = 0;
    for (int j = 0; j < vc.count; ++j) {
        uint64_t v_bits = (1ULL << vc.combos[j].hi) | (1ULL << vc.combos[j].lo);
        if ((h_bits & v_bits) == 0) ++valid;
    }
    return static_cast<double>(valid);
}

// Exact conditional joint combo count of (v1, v2) given hero holds concrete combo 0 of class h.
double cond_weight_3way(int h, int v1, int v2) {
    const auto& hc  = HAND_COMBOS[h];
    const auto& v1c = HAND_COMBOS[v1];
    const auto& v2c = HAND_COMBOS[v2];
    uint64_t h_bits = (1ULL << hc.combos[0].hi) | (1ULL << hc.combos[0].lo);
    int valid = 0;
    for (int i = 0; i < v1c.count; ++i) {
        uint64_t b1 = (1ULL << v1c.combos[i].hi) | (1ULL << v1c.combos[i].lo);
        if (h_bits & b1) continue;
        uint64_t m1 = h_bits | b1;
        for (int j = 0; j < v2c.count; ++j) {
            uint64_t b2 = (1ULL << v2c.combos[j].hi) | (1ULL << v2c.combos[j].lo);
            if ((m1 & b2) == 0) ++valid;
        }
    }
    return static_cast<double>(valid);
}

bool is_possible_3way(int a, int b, int c) {
    int cls[3] = {a, b, c};
    Hand hands[3];
    return canonicalize(cls, 3, hands);
}

bool is_possible_4way(int a, int b, int c, int d) {
    int cls[4] = {a, b, c, d};
    Hand hands[4];
    return canonicalize(cls, 4, hands);
}

const char* state_name(int s) {
    static constexpr const char* NAMES[NUM_STATES] = {
        "UTG", "BTN_F", "BTN_J", "SB_FF", "SB_FJ", "SB_JF", "SB_JJ",
        "BB_FFJ", "BB_FJF", "BB_FJJ", "BB_JFF", "BB_JFJ", "BB_JJF", "BB_JJJ"
    };
    return NAMES[s];
}

void analyze_exploitability() {
    fill_equity_cache();

    double p[NUM_STATES];
    for (int s = 0; s < NUM_STATES; ++s) p[s] = p_jam(static_cast<State>(s));

    double reach[NUM_STATES] = {};
    reach[UTG]    = 1.0;
    reach[BTN_F]  = 1.0 - p[UTG];
    reach[BTN_J]  = p[UTG];
    reach[SB_FF]  = (1.0 - p[UTG]) * (1.0 - p[BTN_F]);
    reach[SB_FJ]  = (1.0 - p[UTG]) * p[BTN_F];
    reach[SB_JF]  = p[UTG] * (1.0 - p[BTN_J]);
    reach[SB_JJ]  = p[UTG] * p[BTN_J];
    reach[BB_FFJ] = reach[SB_FF] * p[SB_FF];
    reach[BB_FJF] = reach[SB_FJ] * (1.0 - p[SB_FJ]);
    reach[BB_FJJ] = reach[SB_FJ] * p[SB_FJ];
    reach[BB_JFF] = reach[SB_JF] * (1.0 - p[SB_JF]);
    reach[BB_JFJ] = reach[SB_JF] * p[SB_JF];
    reach[BB_JJF] = reach[SB_JJ] * (1.0 - p[SB_JJ]);
    reach[BB_JJJ] = reach[SB_JJ] * p[SB_JJ];

    double pos_gain[4] = {}; // 0=UTG, 1=BTN, 2=SB, 3=BB
    auto state_pos = [](int s) {
        if (s == UTG) return 0;
        if (s <= BTN_J) return 1;
        if (s <= SB_JJ) return 2;
        return 3;
    };

    std::printf("=== Best-Response Gain Against docs/strategy.jams ===\n");
    std::printf("%-8s  %10s  %12s  %12s\n", "State", "Reach", "CondGain(bb)", "Uncond(mbb/h)");
    for (int s = 0; s < NUM_STATES; ++s) {
        double cond_gain = 0.0;
        for (int h = 0; h < NUM_HANDS; ++h) {
            double ev_j   = compute_ev_jam(static_cast<State>(s), h);
            double ev_f   = FOLD_EV[s];
            double sig    = strategy[s][h];
            double ev_cur = sig * ev_j + (1.0 - sig) * ev_f;
            double ev_br  = std::max(ev_j, ev_f);
            cond_gain += (combo_weight(h) / 1326.0) * (ev_br - ev_cur);
        }
        double uncond = reach[s] * cond_gain;
        pos_gain[state_pos(s)] += uncond;
        std::printf("%-8s  %10.6f  %12.6f  %12.4f\n",
                    state_name(s), reach[s], cond_gain, uncond * 1000.0);
    }

    static constexpr const char* POS_NAMES[4] = {"UTG", "BTN", "SB", "BB"};
    double total_nashconv = 0.0;
    std::printf("\nPer-position best-response gain:\n");
    for (int i = 0; i < 4; ++i) {
        total_nashconv += pos_gain[i];
        std::printf("  %-4s: %.3e bb/hand  (%.6f mbb/hand)\n",
                    POS_NAMES[i], pos_gain[i], pos_gain[i] * 1000.0);
    }
    std::printf("  Sum (4-player NashConv): %.3e bb/hand  (%.6f mbb/hand)\n\n",
                total_nashconv, total_nashconv * 1000.0);
}

void analyze_impossible_and_card_removal() {
    fill_equity_cache();

    // 1. Effect of excluding impossible matchups from 3-way and 4-way denominators
    std::printf("=== Effect of Impossible Matchups (zero-equity entries in denominator) ===\n");
    {
        static constexpr int PAIRS[][2] = {
            {BTN_F, SB_FJ}, {UTG, SB_JF}, {UTG, BTN_J}, {BTN_F, BB_FJJ},
            {UTG, BB_JFJ}, {SB_FJ, BB_FJJ}, {UTG, BB_JJF}, {BTN_J, SB_JJ},
            {BTN_J, BB_JJF}, {SB_JF, BB_JFJ}, {UTG, SB_JJ}
        };
        double max_diff_3 = 0.0;
        int max_pair = -1, max_h3 = -1;
        double aa_bb_jjf_orig = 0.0, aa_bb_jjf_fix = 0.0;

        for (int p = 0; p < 11; ++p) {
            State vs1 = static_cast<State>(PAIRS[p][0]);
            State vs2 = static_cast<State>(PAIRS[p][1]);
            for (int h = 0; h < NUM_HANDS; ++h) {
                double num = 0.0, denom_valid = 0.0;
                for (int v1 = 0; v1 < NUM_HANDS; ++v1) {
                    double w1 = combo_weight(v1) * strategy[vs1][v1];
                    if (w1 <= 1e-9) continue;
                    for (int v2 = 0; v2 < NUM_HANDS; ++v2) {
                        double w2 = combo_weight(v2) * strategy[vs2][v2];
                        if (w2 <= 1e-9) continue;
                        if (!is_possible_3way(h, v1, v2)) continue;
                        double w = w1 * w2;
                        num += w * get_equity_3way(h, v1, v2, 0);
                        denom_valid += w;
                    }
                }
                double eq_fix  = (denom_valid > 1e-12) ? num / denom_valid : 1.0 / 3.0;
                double eq_orig = eq_vs_two[vs1][vs2][h];
                double diff = std::abs(eq_fix - eq_orig);
                if (diff > max_diff_3) {
                    max_diff_3 = diff; max_pair = p; max_h3 = h;
                }
                if (vs1 == UTG && vs2 == BTN_J && h == 0) {
                    aa_bb_jjf_orig = eq_orig;
                    aa_bb_jjf_fix  = eq_fix;
                }
            }
        }
        std::printf("  3-way: max |delta eq| = %.4f (%.2f%%) at pair (%s,%s), hand=%d\n",
                    max_diff_3, max_diff_3 * 100.0,
                    state_name(PAIRS[max_pair][0]), state_name(PAIRS[max_pair][1]), max_h3);
        std::printf("  3-way AA in BB_JJF (vs UTG+BTN_J): orig=%.4f  excl_impossible=%.4f  (delta=%+.4f)\n",
                    aa_bb_jjf_orig, aa_bb_jjf_fix, aa_bb_jjf_fix - aa_bb_jjf_orig);
    }

    {
        static constexpr int TRIPLES[][3] = {
            {UTG, BTN_J, SB_JJ}, {UTG, BTN_J, BB_JJJ},
            {UTG, SB_JJ, BB_JJJ}, {BTN_J, SB_JJ, BB_JJJ}
        };
        double max_diff_4 = 0.0;
        int max_t = -1, max_h4 = -1;
        double aa_bb_jjj_orig = 0.0, aa_bb_jjj_fix = 0.0;

        for (int t = 0; t < 4; ++t) {
            State vs1 = static_cast<State>(TRIPLES[t][0]);
            State vs2 = static_cast<State>(TRIPLES[t][1]);
            State vs3 = static_cast<State>(TRIPLES[t][2]);
            for (int h = 0; h < NUM_HANDS; ++h) {
                double num = 0.0, denom_valid = 0.0;
                for (int v1 = 0; v1 < NUM_HANDS; ++v1) {
                    double w1 = combo_weight(v1) * strategy[vs1][v1];
                    if (w1 <= 1e-6) continue;
                    for (int v2 = 0; v2 < NUM_HANDS; ++v2) {
                        double w2 = combo_weight(v2) * strategy[vs2][v2];
                        if (w2 <= 1e-6) continue;
                        for (int v3 = 0; v3 < NUM_HANDS; ++v3) {
                            double w3 = combo_weight(v3) * strategy[vs3][v3];
                            if (w3 <= 1e-6) continue;
                            if (!is_possible_4way(h, v1, v2, v3)) continue;
                            double w = w1 * w2 * w3;
                            num += w * get_equity_4way(h, v1, v2, v3, 0);
                            denom_valid += w;
                        }
                    }
                }
                double eq_fix  = (denom_valid > 1e-12) ? num / denom_valid : 0.25;
                double eq_orig = eq_vs_three[vs1][vs2][vs3][h];
                double diff = std::abs(eq_fix - eq_orig);
                if (diff > max_diff_4) {
                    max_diff_4 = diff; max_t = t; max_h4 = h;
                }
                if (t == 0 && h == 0) {
                    aa_bb_jjj_orig = eq_orig;
                    aa_bb_jjj_fix  = eq_fix;
                }
            }
        }
        std::printf("  4-way: max |delta eq| = %.4f (%.2f%%) at triple (%s,%s,%s), hand=%d\n",
                    max_diff_4, max_diff_4 * 100.0,
                    state_name(TRIPLES[max_t][0]), state_name(TRIPLES[max_t][1]),
                    state_name(TRIPLES[max_t][2]), max_h4);
        std::printf("  4-way AA in BB_JJJ (vs UTG+BTN_J+SB_JJ): orig=%.4f  excl_impossible=%.4f  (delta=%+.4f)\n\n",
                    aa_bb_jjj_orig, aa_bb_jjj_fix, aa_bb_jjj_fix - aa_bb_jjj_orig);
    }

    // 2. Effect of full card removal on 2-way and 3-way cached equities + EVs
    std::printf("=== Effect of Card Removal (exact non-colliding combo weights) ===\n");
    {
        double max_eq2_diff = 0.0;
        int max_s2 = -1, max_h2 = -1;
        double aa_vs_btnj_orig = 0.0, aa_vs_btnj_cr = 0.0;

        for (int s = 0; s < NUM_STATES; ++s) {
            for (int h = 0; h < NUM_HANDS; ++h) {
                double num = 0.0, denom = 0.0;
                for (int v = 0; v < NUM_HANDS; ++v) {
                    double sig = strategy[s][v];
                    if (sig <= 1e-9) continue;
                    double w = cond_weight_2way(h, v) * sig;
                    num   += w * get_equity_2way(h, v, 0);
                    denom += w;
                }
                double eq_cr   = (denom > 1e-12) ? num / denom : 0.5;
                double eq_orig = eq_vs_one[s][h];
                double diff = std::abs(eq_cr - eq_orig);
                if (diff > max_eq2_diff) {
                    max_eq2_diff = diff; max_s2 = s; max_h2 = h;
                }
                if (s == BTN_J && h == 0) {
                    aa_vs_btnj_orig = eq_orig;
                    aa_vs_btnj_cr   = eq_cr;
                }
            }
        }
        std::printf("  2-way: max |delta eq| = %.4f (%.2f%%) at state %s, hand=%d\n",
                    max_eq2_diff, max_eq2_diff * 100.0, state_name(max_s2), max_h2);
        std::printf("  2-way AA vs BTN_J: orig=%.4f  card_removal=%.4f  (delta=%+.4f)\n",
                    aa_vs_btnj_orig, aa_vs_btnj_cr, aa_vs_btnj_cr - aa_vs_btnj_orig);

        // 3-way card removal check on BB_JJF (vs UTG + BTN_J)
        double max_eq3_diff = 0.0;
        int max_h3 = -1;
        double aa_3_orig = 0.0, aa_3_cr = 0.0;
        for (int h = 0; h < NUM_HANDS; ++h) {
            double num = 0.0, denom = 0.0;
            for (int v1 = 0; v1 < NUM_HANDS; ++v1) {
                double s1 = strategy[UTG][v1];
                if (s1 <= 1e-6) continue;
                for (int v2 = 0; v2 < NUM_HANDS; ++v2) {
                    double s2 = strategy[BTN_J][v2];
                    if (s2 <= 1e-6) continue;
                    double cw = cond_weight_3way(h, v1, v2);
                    if (cw == 0.0) continue;
                    double w = cw * s1 * s2;
                    num   += w * get_equity_3way(h, v1, v2, 0);
                    denom += w;
                }
            }
            double eq_cr   = (denom > 1e-12) ? num / denom : 1.0 / 3.0;
            double eq_orig = eq_vs_two[UTG][BTN_J][h];
            double diff = std::abs(eq_cr - eq_orig);
            if (diff > max_eq3_diff) { max_eq3_diff = diff; max_h3 = h; }
            if (h == 0) { aa_3_orig = eq_orig; aa_3_cr = eq_cr; }
        }
        std::printf("  3-way BB_JJF (vs UTG+BTN_J): max |delta eq| = %.4f (%.2f%%) at hand=%d\n",
                    max_eq3_diff, max_eq3_diff * 100.0, max_h3);
        std::printf("  3-way AA in BB_JJF: orig=%.4f  card_removal=%.4f  (delta=%+.4f)\n",
                    aa_3_orig, aa_3_cr, aa_3_cr - aa_3_orig);

        // Also check how many BB heads-up decisions flip sign under card removal
        int flips = 0;
        double max_ev_diff = 0.0;
        const State bb_hu[3] = {BB_FFJ, BB_FJF, BB_JFF};
        const State opp_hu[3] = {SB_FF, BTN_F, UTG};
        const double pot_hu[3] = {16.0, 16.5, 16.5};
        for (int k = 0; k < 3; ++k) {
            State bs = bb_hu[k], os = opp_hu[k];
            for (int h = 0; h < NUM_HANDS; ++h) {
                double num = 0.0, denom = 0.0;
                for (int v = 0; v < NUM_HANDS; ++v) {
                    double sig = strategy[os][v];
                    if (sig <= 1e-9) continue;
                    double w = cond_weight_2way(h, v) * sig;
                    num += w * get_equity_2way(h, v, 0);
                    denom += w;
                }
                double eq_cr   = (denom > 1e-12) ? num / denom : 0.5;
                double ev_orig = eq_vs_one[os][h] * (pot_hu[k] - RAKE) - STACK;
                double ev_cr   = eq_cr * (pot_hu[k] - RAKE) - STACK;
                max_ev_diff = std::max(max_ev_diff, std::abs(ev_cr - ev_orig));
                if ((ev_orig > FOLD_EV[bs]) != (ev_cr > FOLD_EV[bs])) ++flips;
            }
        }
        std::printf("  BB heads-up states (BB_FFJ/FJF/JFF, 507 hand-states): max |delta EV| = %.4f bb, sign flips = %d\n",
                    max_ev_diff, flips);
    }
}

} // namespace

int main(int argc, char** argv) {
    const char* data_dir = JAMSOLVER_DATA_DIR;
    std::string jams_path = std::string(JAMSOLVER_DOCS_DIR) + "/strategy.jams";

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--data-dir") == 0 && i + 1 < argc) {
            data_dir = argv[++i];
        } else if (std::strcmp(argv[i], "--strategy") == 0 && i + 1 < argc) {
            jams_path = argv[++i];
        }
    }

    load_equity(data_dir);
    load_strategy_binary(jams_path.c_str(), strategy);

    analyze_exploitability();
    analyze_impossible_and_card_removal();
    return 0;
}
