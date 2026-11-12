#pragma once
#include "consistency.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <omp.h>
#include <random>
#include <utility>
#include <vector>

namespace chorus {

struct Profile {
    std::vector<int> members;             // sequence indices in 0..N-1
    int width = 0;
    std::vector<std::vector<int>> pos;    // [m_idx][col] -> residue index 0..L-1 or -1 for gap
};

inline Profile make_single_profile(int seq_idx, int len) {
    Profile p;
    p.members = {seq_idx};
    p.width = len;
    p.pos.resize(1);
    p.pos[0].resize(len);
    for (int i = 0; i < len; ++i) p.pos[0][i] = i;
    return p;
}

inline Profile extract_subprofile(const Profile& full_prof, const std::vector<int>& subset_member_slots) {
    Profile sub;
    const int K = static_cast<int>(subset_member_slots.size());
    sub.members.resize(K);
    for (int k = 0; k < K; ++k) sub.members[k] = full_prof.members[subset_member_slots[k]];
    sub.pos.assign(K, {});
    for (int k = 0; k < K; ++k) sub.pos[k].reserve(full_prof.width);

    int new_w = 0;
    for (int c = 0; c < full_prof.width; ++c) {
        bool any_res = false;
        for (int k = 0; k < K; ++k) {
            if (full_prof.pos[subset_member_slots[k]][c] >= 0) {
                any_res = true;
                break;
            }
        }
        if (any_res) {
            for (int k = 0; k < K; ++k) {
                sub.pos[k].push_back(full_prof.pos[subset_member_slots[k]][c]);
            }
            ++new_w;
        }
    }
    sub.width = new_w;
    return sub;
}

struct AlignParams {
    double ama_gf = 0.012;     // Gentle specificity offset against pure noise in unrelated tails
    double gap_open = 0.060;   // Continuity & core-stiffness weighted internal gap-open penalty
    double gap_ext = 0.002;    // Tiny internal gap extension regularizer
};

inline Profile align_profiles(
    const Profile& A,
    const Profile& B,
    const std::vector<Sequence>& seqs,
    const PairwiseLibrary& lib,
    const EvolutionaryModel& model,
    const AlignParams& params
) {
    const int NA = static_cast<int>(A.members.size());
    const int NB = static_cast<int>(B.members.size());
    const int LA = A.width;
    const int LB = B.width;
    const int N = lib.N;

    Profile M;
    M.members.reserve(NA + NB);
    for (int x : A.members) M.members.push_back(x);
    for (int y : B.members) M.members.push_back(y);
    M.pos.assign(NA + NB, {});

    if (LA == 0 && LB == 0) { M.width = 0; return M; }
    if (LA == 0) {
        M.width = LB;
        for (int a = 0; a < NA; ++a) M.pos[a].assign(LB, -1);
        for (int b = 0; b < NB; ++b) M.pos[NA + b] = B.pos[b];
        return M;
    }
    if (LB == 0) {
        M.width = LA;
        for (int a = 0; a < NA; ++a) M.pos[a] = A.pos[a];
        for (int b = 0; b < NB; ++b) M.pos[NA + b].assign(LA, -1);
        return M;
    }

    double WA = 0.0, WB = 0.0;
    for (int x : A.members) WA += lib.seq_weight[x];
    for (int y : B.members) WB += lib.seq_weight[y];
    if (WA <= 0.0) WA = 1.0;
    if (WB <= 0.0) WB = 1.0;
    const double inv_WA = 1.0 / WA;
    const double inv_WB = 1.0 / WB;
    const double inv_WAB = inv_WA * inv_WB;

    std::vector<std::vector<int>> res_to_colA(NA);
    for (int a = 0; a < NA; ++a) {
        int x = A.members[a];
        res_to_colA[a].assign(seqs[x].aa.size(), -1);
        for (int c = 0; c < LA; ++c) {
            int r = A.pos[a][c];
            if (r >= 0) res_to_colA[a][r] = c;
        }
    }
    std::vector<std::vector<int>> res_to_colB(NB);
    for (int b = 0; b < NB; ++b) {
        int y = B.members[b];
        res_to_colB[b].assign(seqs[y].aa.size(), -1);
        for (int c = 0; c < LB; ++c) {
            int r = B.pos[b][c];
            if (r >= 0) res_to_colB[b][r] = c;
        }
    }

    std::vector<double> occA(LA, 0.0), occB(LB, 0.0);
    std::vector<double> lpA(LA, 0.0), lpB(LB, 0.0);
    for (int c = 0; c < LA; ++c) {
        double wsum_c = 0.0, lp_c = 0.0;
        for (int a = 0; a < NA; ++a) {
            int r = A.pos[a][c];
            if (r >= 0) {
                int x = A.members[a];
                double w = lib.seq_weight[x] * inv_WA;
                wsum_c += w;
                lp_c += w * model.loop_prop[seqs[x].aa[r]];
            }
        }
        occA[c] = wsum_c;
        lpA[c] = (wsum_c > 1e-9) ? (lp_c / wsum_c) : 0.0;
    }
    for (int c = 0; c < LB; ++c) {
        double wsum_c = 0.0, lp_c = 0.0;
        for (int b = 0; b < NB; ++b) {
            int r = B.pos[b][c];
            if (r >= 0) {
                int y = B.members[b];
                double w = lib.seq_weight[y] * inv_WB;
                wsum_c += w;
                lp_c += w * model.loop_prop[seqs[y].aa[r]];
            }
        }
        occB[c] = wsum_c;
        lpB[c] = (wsum_c > 1e-9) ? (lp_c / wsum_c) : 0.0;
    }

    const size_t sm_size = static_cast<size_t>(LA) * LB;
    std::vector<float> score_mat(sm_size, 0.0f);
    std::vector<std::vector<double>> uB_res(NA), uA_res(NB);
    for (int a = 0; a < NA; ++a) uB_res[a].assign(seqs[A.members[a]].aa.size(), 0.0);
    for (int b = 0; b < NB; ++b) uA_res[b].assign(seqs[B.members[b]].aa.size(), 0.0);

    if (static_cast<size_t>(NA) * NB >= 24 && sm_size <= 4000000ULL && !omp_in_parallel()) {
        #pragma omp parallel
        {
            std::vector<float> local_sm(sm_size, 0.0f);
            #pragma omp for schedule(dynamic, 1) nowait
            for (int a = 0; a < NA; ++a) {
                const int x = A.members[a];
                const double wx = lib.seq_weight[x];
                const int Lx = static_cast<int>(seqs[x].aa.size());
                const auto& colA = res_to_colA[a];
                for (int b = 0; b < NB; ++b) {
                    const int y = B.members[b];
                    const double wy = lib.seq_weight[y];
                    const auto& colB = res_to_colB[b];
                    const float w_pair = static_cast<float>(wx * wy * inv_WAB);
                    const SparseMatrix& pxy = lib.mat[static_cast<size_t>(x) * N + y];
                    for (int i = 0; i < Lx; ++i) {
                        uB_res[a][i] += (wy * inv_WB) * (1.0 - static_cast<double>(pxy.row_sum[i]));
                        const int cA = colA[i];
                        if (cA < 0) continue;
                        float* __restrict srow = local_sm.data() + static_cast<size_t>(cA) * LB;
                        const uint8_t aax = seqs[x].aa[i];
                        for (int k = pxy.row_ptr[i]; k < pxy.row_ptr[i + 1]; ++k) {
                            const int j = pxy.col_idx[k];
                            const int cB = colB[j];
                            if (cB >= 0) {
                                float sub_tie = static_cast<float>(0.015 * model.log_odds[1][aax][seqs[y].aa[j]]);
                                srow[cB] += w_pair * pxy.val[k] * (2.0f + sub_tie);
                            }
                        }
                    }
                }
            }
            #pragma omp for schedule(dynamic, 1) nowait
            for (int b = 0; b < NB; ++b) {
                const int y = B.members[b];
                const int Ly = static_cast<int>(seqs[y].aa.size());
                for (int a = 0; a < NA; ++a) {
                    const int x = A.members[a];
                    const double wx = lib.seq_weight[x];
                    const SparseMatrix& pyx = lib.mat[static_cast<size_t>(y) * N + x];
                    for (int j = 0; j < Ly; ++j) {
                        uA_res[b][j] += (wx * inv_WA) * (1.0 - static_cast<double>(pyx.row_sum[j]));
                    }
                }
            }
            #pragma omp critical
            {
                float* __restrict dst = score_mat.data();
                const float* __restrict src = local_sm.data();
                #pragma omp simd
                for (size_t idx = 0; idx < sm_size; ++idx) dst[idx] += src[idx];
            }
        }
    } else {
        for (int a = 0; a < NA; ++a) {
            const int x = A.members[a];
            const double wx = lib.seq_weight[x];
            const int Lx = static_cast<int>(seqs[x].aa.size());
            const auto& colA = res_to_colA[a];

            for (int b = 0; b < NB; ++b) {
                const int y = B.members[b];
                const double wy = lib.seq_weight[y];
                const int Ly = static_cast<int>(seqs[y].aa.size());
                const auto& colB = res_to_colB[b];

                const float w_pair = static_cast<float>(wx * wy * inv_WAB);
                const SparseMatrix& pxy = lib.mat[static_cast<size_t>(x) * N + y];
                const SparseMatrix& pyx = lib.mat[static_cast<size_t>(y) * N + x];

                for (int i = 0; i < Lx; ++i) {
                    uB_res[a][i] += (wy * inv_WB) * (1.0 - static_cast<double>(pxy.row_sum[i]));
                    const int cA = colA[i];
                    if (cA < 0) continue;
                    float* __restrict srow = score_mat.data() + static_cast<size_t>(cA) * LB;
                    const uint8_t aax = seqs[x].aa[i];
                    for (int k = pxy.row_ptr[i]; k < pxy.row_ptr[i + 1]; ++k) {
                        const int j = pxy.col_idx[k];
                        const int cB = colB[j];
                        if (cB >= 0) {
                            float sub_tie = static_cast<float>(0.015 * model.log_odds[1][aax][seqs[y].aa[j]]);
                            srow[cB] += w_pair * pxy.val[k] * (2.0f + sub_tie);
                        }
                    }
                }
                for (int j = 0; j < Ly; ++j) {
                    uA_res[b][j] += (wx * inv_WA) * (1.0 - static_cast<double>(pyx.row_sum[j]));
                }
            }
        }
    }

    std::vector<double> uA_col(LA, 0.0), uB_col(LB, 0.0);
    for (int c = 0; c < LA; ++c) {
        for (int a = 0; a < NA; ++a) {
            int r = A.pos[a][c];
            if (r >= 0) uA_col[c] += (lib.seq_weight[A.members[a]] * inv_WA) * uB_res[a][r];
        }
    }
    for (int c = 0; c < LB; ++c) {
        for (int b = 0; b < NB; ++b) {
            int r = B.pos[b][c];
            if (r >= 0) uB_col[c] += (lib.seq_weight[B.members[b]] * inv_WB) * uA_res[b][r];
        }
    }

    const float gf = static_cast<float>(params.ama_gf);
    for (int cA = 0; cA < LA; ++cA) {
        float* __restrict srow = score_mat.data() + static_cast<size_t>(cA) * LB;
        const float oA = static_cast<float>(occA[cA]);
        const float uAc = static_cast<float>(uA_col[cA]);
        for (int cB = 0; cB < LB; ++cB) {
            srow[cB] -= gf * (uAc * static_cast<float>(occB[cB]) + oA * static_cast<float>(uB_col[cB]));
        }
    }

    std::vector<double> stiffA(LA + 1, 1.0), stiffB(LB + 1, 1.0);
    if (LA > 1) {
        double ssum = 0.0;
        for (int i = 1; i < LA; ++i) {
            double bl = 0.15 * lpA[std::max(0, i - 2)] + 0.35 * lpA[i - 1]
                      + 0.35 * lpA[i] + 0.15 * lpA[std::min(LA - 1, i + 1)];
            stiffA[i] = std::exp(-0.35 * std::clamp(bl, -2.0, 2.0));
            ssum += stiffA[i];
        }
        double norm = static_cast<double>(LA - 1) / std::max(1e-12, ssum);
        for (int i = 1; i < LA; ++i) stiffA[i] = std::clamp(stiffA[i] * norm, 0.58, 1.65);
    }
    if (LB > 1) {
        double ssum = 0.0;
        for (int j = 1; j < LB; ++j) {
            double bl = 0.15 * lpB[std::max(0, j - 2)] + 0.35 * lpB[j - 1]
                      + 0.35 * lpB[j] + 0.15 * lpB[std::min(LB - 1, j + 1)];
            stiffB[j] = std::exp(-0.35 * std::clamp(bl, -2.0, 2.0));
            ssum += stiffB[j];
        }
        double norm = static_cast<double>(LB - 1) / std::max(1e-12, ssum);
        for (int j = 1; j < LB; ++j) stiffB[j] = std::clamp(stiffB[j] * norm, 0.58, 1.65);
    }

    std::vector<float> openA(LA + 1, 0.0f);
    for (int i = 1; i < LA; ++i) {
        double cont = 0.0;
        for (int a = 0; a < NA; ++a)
            if (A.pos[a][i - 1] >= 0 && A.pos[a][i] >= 0) cont += lib.seq_weight[A.members[a]] * inv_WA;
        double hom = 1.0 - 0.5 * (uA_col[i - 1] / std::max(1e-6, occA[i - 1]) +
                                  uA_col[i]     / std::max(1e-6, occA[i]));
        hom = std::clamp(hom, 0.15, 1.0);
        openA[i] = static_cast<float>(params.gap_open * cont * (0.4 + 0.6 * hom) * stiffA[i]);
    }
    std::vector<float> openB(LB + 1, 0.0f);
    for (int j = 1; j < LB; ++j) {
        double cont = 0.0;
        for (int b = 0; b < NB; ++b)
            if (B.pos[b][j - 1] >= 0 && B.pos[b][j] >= 0) cont += lib.seq_weight[B.members[b]] * inv_WB;
        double hom = 1.0 - 0.5 * (uB_col[j - 1] / std::max(1e-6, occB[j - 1]) +
                                  uB_col[j]     / std::max(1e-6, occB[j]));
        hom = std::clamp(hom, 0.15, 1.0);
        openB[j] = static_cast<float>(params.gap_open * cont * (0.4 + 0.6 * hom) * stiffB[j]);
    }

    const size_t stride = static_cast<size_t>(LB + 1);
    std::vector<uint8_t> tb(static_cast<size_t>(LA + 1) * stride, 0);
    const float NEG_INF = -1e30f;
    std::vector<float> dpM_prev(stride, NEG_INF), dpM_cur(stride, NEG_INF);
    std::vector<float> dpGA_prev(stride, NEG_INF), dpGA_cur(stride, NEG_INF);
    std::vector<float> dpGB_prev(stride, NEG_INF), dpGB_cur(stride, NEG_INF);

    std::vector<float> extB_arr(LB + 1, 0.0f);
    for (int j = 1; j <= LB; ++j) extB_arr[j] = static_cast<float>(params.gap_ext * occB[j - 1]);

    dpM_prev[0] = 0.0f;
    for (int j = 1; j <= LB; ++j) {
        if (j == 1) {
            dpGB_prev[j] = 0.0f;
            tb[j] = (0 << 4);
        } else {
            dpGB_prev[j] = dpGB_prev[j - 1];
            tb[j] = (2 << 4);
        }
    }

    for (int i = 1; i <= LA; ++i) {
        uint8_t* __restrict tb_row = tb.data() + static_cast<size_t>(i) * stride;
        const float* __restrict srow = score_mat.data() + static_cast<size_t>(i - 1) * LB;
        const float extA_i = (i < LA) ? static_cast<float>(params.gap_ext * occA[i - 1]) : 0.0f;
        const float opA_i = openA[i];
        const bool last_row = (i == LA);

        dpM_cur[0] = NEG_INF;
        dpGB_cur[0] = NEG_INF;
        dpGA_cur[0] = 0.0f;
        tb_row[0] = (i == 1) ? (0 << 2) : (1 << 2);

        const float* __restrict m_p = dpM_prev.data();
        const float* __restrict ga_p = dpGA_prev.data();
        const float* __restrict gb_p = dpGB_prev.data();
        float* __restrict m_c = dpM_cur.data();
        float* __restrict ga_c = dpGA_cur.data();
        float* __restrict gb_c = dpGB_cur.data();
        const float* __restrict opB = openB.data();

        // Loop 1: SIMD-vectorizable M and GA transitions (zero j-to-j dependency!)
        #pragma omp simd
        for (int j = 1; j < LB; ++j) {
            float bestM = m_p[j - 1];
            uint8_t srcM = 0;
            if (ga_p[j - 1] > bestM) { bestM = ga_p[j - 1]; srcM = 1; }
            if (gb_p[j - 1] > bestM) { bestM = gb_p[j - 1]; srcM = 2; }
            m_c[j] = bestM + srow[j - 1];

            float ga_from_M  = m_p[j] - opB[j] - extA_i;
            float ga_from_GA = ga_p[j] - extA_i;
            uint8_t srcGA = (ga_from_M >= ga_from_GA) ? 0 : (1 << 2);
            ga_c[j] = (ga_from_M >= ga_from_GA) ? ga_from_M : ga_from_GA;
            tb_row[j] = srcM | srcGA;
        }
        {
            const int j = LB;
            float bestM = m_p[j - 1];
            uint8_t srcM = 0;
            if (ga_p[j - 1] > bestM) { bestM = ga_p[j - 1]; srcM = 1; }
            if (gb_p[j - 1] > bestM) { bestM = gb_p[j - 1]; srcM = 2; }
            m_c[j] = bestM + srow[j - 1];

            float ga_from_M  = m_p[j] - opB[j];
            float ga_from_GA = ga_p[j];
            uint8_t srcGA = (ga_from_M >= ga_from_GA) ? 0 : (1 << 2);
            ga_c[j] = (ga_from_M >= ga_from_GA) ? ga_from_M : ga_from_GA;
            tb_row[j] = srcM | srcGA;
        }

        // Loop 2: Tight scalar scan for GB recurrence across j
        float gb_prev = NEG_INF;
        if (last_row) {
            for (int j = 1; j <= LB; ++j) {
                float gb_from_M  = m_c[j - 1]  - opA_i;
                float gb_from_GA = ga_c[j - 1] - opA_i;
                float bestGB = gb_from_M;
                uint8_t srcGB = 0;
                if (gb_from_GA > bestGB) { bestGB = gb_from_GA; srcGB = 1; }
                if (gb_prev > bestGB)    { bestGB = gb_prev;    srcGB = 2; }
                gb_c[j] = bestGB;
                tb_row[j] |= (srcGB << 4);
                gb_prev = bestGB;
            }
        } else {
            const float* __restrict extB_p = extB_arr.data();
            for (int j = 1; j <= LB; ++j) {
                const float extB = extB_p[j];
                float base_open = m_c[j - 1];
                uint8_t srcGB = 0;
                if (ga_c[j - 1] > base_open) { base_open = ga_c[j - 1]; srcGB = 1; }
                float bestGB = base_open - opA_i - extB;
                float gb_from_GB = gb_prev - extB;
                if (gb_from_GB > bestGB) { bestGB = gb_from_GB; srcGB = 2; }
                gb_c[j] = bestGB;
                tb_row[j] |= (srcGB << 4);
                gb_prev = bestGB;
            }
        }

        std::swap(dpM_prev, dpM_cur);
        std::swap(dpGA_prev, dpGA_cur);
        std::swap(dpGB_prev, dpGB_cur);
    }

    int state = 0;
    float best_end = dpM_prev[LB];
    if (dpGA_prev[LB] > best_end) { best_end = dpGA_prev[LB]; state = 1; }
    if (dpGB_prev[LB] > best_end) { best_end = dpGB_prev[LB]; state = 2; }

    std::vector<uint8_t> ops;
    ops.reserve(LA + LB);
    int ci = LA, cj = LB;
    while (ci > 0 || cj > 0) {
        uint8_t code = tb[static_cast<size_t>(ci) * stride + cj];
        if (state == 0) {
            ops.push_back(0);
            state = code & 0x3;
            --ci; --cj;
        } else if (state == 1) {
            ops.push_back(1);
            state = (code >> 2) & 0x3;
            --ci;
        } else {
            ops.push_back(2);
            state = (code >> 4) & 0x3;
            --cj;
        }
    }
    std::reverse(ops.begin(), ops.end());

    const int W = static_cast<int>(ops.size());
    M.width = W;
    for (int k = 0; k < NA + NB; ++k) M.pos[k].resize(W, -1);

    int ia = 0, ib = 0;
    for (int col = 0; col < W; ++col) {
        uint8_t op = ops[col];
        if (op == 0) {
            for (int a = 0; a < NA; ++a) M.pos[a][col] = A.pos[a][ia];
            for (int b = 0; b < NB; ++b) M.pos[NA + b][col] = B.pos[b][ib];
            ++ia; ++ib;
        } else if (op == 1) {
            for (int a = 0; a < NA; ++a) M.pos[a][col] = A.pos[a][ia];
            ++ia;
        } else {
            for (int b = 0; b < NB; ++b) M.pos[NA + b][col] = B.pos[b][ib];
            ++ib;
        }
    }
    return M;
}

// Fast exact cross-cut objective over pairs (x in A, y in B).
// Intra-A and intra-B pairwise alignments are invariant under 2-group re-alignment!
inline double evaluate_cross_objective(
    const Profile& msa,
    const std::vector<uint8_t>& in_A,
    const std::vector<Sequence>& seqs,
    const PairwiseLibrary& lib,
    const EvolutionaryModel& model,
    const AlignParams& params
) {
    const int N = lib.N;
    const int K = static_cast<int>(msa.members.size());
    if (K <= 1 || msa.width == 0) return 0.0;

    std::vector<int> seq_slot(N, -1);
    std::vector<int> groupA, groupB;
    groupA.reserve(K);
    groupB.reserve(K);
    for (int s = 0; s < K; ++s) {
        int x = msa.members[s];
        seq_slot[x] = s;
        if (in_A[x]) groupA.push_back(x);
        else groupB.push_back(x);
    }

    std::vector<std::vector<int>> res_colA(groupA.size());
    for (size_t ia = 0; ia < groupA.size(); ++ia) {
        int x = groupA[ia];
        int sx = seq_slot[x];
        res_colA[ia].assign(seqs[x].aa.size(), -1);
        for (int c = 0; c < msa.width; ++c) {
            int r = msa.pos[sx][c];
            if (r >= 0) res_colA[ia][r] = c;
        }
    }

    const int nA = static_cast<int>(groupA.size());
    const int nB = static_cast<int>(groupB.size());
    const int total_pairs = nA * nB;
    double total = 0.0;

    #pragma omp parallel for reduction(+:total) schedule(dynamic, 4) if(total_pairs >= 24 && !omp_in_parallel())
    for (int pidx = 0; pidx < total_pairs; ++pidx) {
        const int ia = pidx / nB;
        const int ib = pidx % nB;
        const int x = groupA[ia];
        const int y = groupB[ib];
        const int Lx = static_cast<int>(seqs[x].aa.size());
        const auto& col_x = res_colA[ia];

        const double wxy = lib.seq_weight[x] * lib.seq_weight[y];
        const SparseMatrix& pxy = lib.mat[static_cast<size_t>(x) * N + y];
        const SparseMatrix& pyx = lib.mat[static_cast<size_t>(y) * N + x];
        const int sy = seq_slot[y];

        double pair_score = 0.0;
        int prev_i = -1, prev_j = -1;
        int matched_cnt = 0;

        for (int i = 0; i < Lx; ++i) {
            int c = col_x[i];
            int j = msa.pos[sy][c];
            if (j >= 0) {
                const int beg_idx = pxy.row_ptr[i];
                const int end_idx = pxy.row_ptr[i + 1];
                for (int k = beg_idx; k < end_idx; ++k) {
                    int col = pxy.col_idx[k];
                    if (col == j) {
                        double sub_tie = 0.015 * model.log_odds[1][seqs[x].aa[i]][seqs[y].aa[j]];
                        pair_score += static_cast<double>(pxy.val[k]) * (2.0 + sub_tie);
                        break;
                    }
                    if (col > j) break;
                }
                double ux = 1.0 - pxy.row_sum[i];
                double uy = 1.0 - pyx.row_sum[j];
                pair_score -= params.ama_gf * (ux + uy);

                if (matched_cnt > 0) {
                    int di = i - prev_i;
                    int dj = j - prev_j;
                    if (di > 1) pair_score -= params.gap_open * 0.5 + params.gap_ext * (di - 1);
                    if (dj > 1) pair_score -= params.gap_open * 0.5 + params.gap_ext * (dj - 1);
                }
                prev_i = i;
                prev_j = j;
                ++matched_cnt;
            }
        }
        total += wxy * pair_score;
    }
    return total;
}

// Exact all-pairs MSA objective matching evaluate_cross_objective across every pair (x < y)
inline double evaluate_global_objective(
    const Profile& msa,
    const std::vector<Sequence>& seqs,
    const PairwiseLibrary& lib,
    const EvolutionaryModel& model,
    const AlignParams& params
) {
    const int N = lib.N;
    const int K = static_cast<int>(msa.members.size());
    if (K <= 1 || msa.width == 0) return 0.0;

    std::vector<int> seq_slot(N, -1);
    for (int s = 0; s < K; ++s) seq_slot[msa.members[s]] = s;

    std::vector<std::vector<int>> res_col(N);
    for (int x = 0; x < N; ++x) {
        int sx = seq_slot[x];
        if (sx < 0) continue;
        res_col[x].assign(seqs[x].aa.size(), -1);
        for (int c = 0; c < msa.width; ++c) {
            int r = msa.pos[sx][c];
            if (r >= 0) res_col[x][r] = c;
        }
    }

    std::vector<PairIdx> pairs;
    pairs.reserve(static_cast<size_t>(N) * (N - 1) / 2);
    for (int x = 0; x < N; ++x)
        for (int y = x + 1; y < N; ++y)
            pairs.push_back({x, y});

    const int np = static_cast<int>(pairs.size());
    double total = 0.0;

    #pragma omp parallel for reduction(+:total) schedule(dynamic, 4) if(np >= 24 && !omp_in_parallel())
    for (int pidx = 0; pidx < np; ++pidx) {
        const int x = pairs[pidx].x;
        const int y = pairs[pidx].y;
        const int sy = seq_slot[y];
        if (seq_slot[x] < 0 || sy < 0) continue;
        const int Lx = static_cast<int>(seqs[x].aa.size());
        const auto& col_x = res_col[x];
        const double wxy = lib.seq_weight[x] * lib.seq_weight[y];
        const SparseMatrix& pxy = lib.mat[static_cast<size_t>(x) * N + y];
        const SparseMatrix& pyx = lib.mat[static_cast<size_t>(y) * N + x];

        double pair_score = 0.0;
        int prev_i = -1, prev_j = -1;
        int matched_cnt = 0;

        for (int i = 0; i < Lx; ++i) {
            int c = col_x[i];
            int j = msa.pos[sy][c];
            if (j >= 0) {
                const int beg_idx = pxy.row_ptr[i];
                const int end_idx = pxy.row_ptr[i + 1];
                for (int k = beg_idx; k < end_idx; ++k) {
                    int col = pxy.col_idx[k];
                    if (col == j) {
                        double sub_tie = 0.015 * model.log_odds[1][seqs[x].aa[i]][seqs[y].aa[j]];
                        pair_score += static_cast<double>(pxy.val[k]) * (2.0 + sub_tie);
                        break;
                    }
                    if (col > j) break;
                }
                double ux = 1.0 - pxy.row_sum[i];
                double uy = 1.0 - pyx.row_sum[j];
                pair_score -= params.ama_gf * (ux + uy);

                if (matched_cnt > 0) {
                    int di = i - prev_i;
                    int dj = j - prev_j;
                    if (di > 1) pair_score -= params.gap_open * 0.5 + params.gap_ext * (di - 1);
                    if (dj > 1) pair_score -= params.gap_open * 0.5 + params.gap_ext * (dj - 1);
                }
                prev_i = i;
                prev_j = j;
                ++matched_cnt;
            }
        }
        total += wxy * pair_score;
    }
    return total;
}

struct TreeNode {
    int left = -1;
    int right = -1;
    std::vector<int> leaves;
};

inline std::vector<TreeNode> build_guide_tree_from_dist(
    int N,
    const std::vector<double>& dist_mat,
    int& root_out
) {
    std::vector<TreeNode> nodes(N);
    for (int i = 0; i < N; ++i) nodes[i].leaves = {i};
    if (N == 1) {
        root_out = 0;
        return nodes;
    }

    std::vector<int> active(N);
    std::iota(active.begin(), active.end(), 0);

    std::vector<double> d_avg(static_cast<size_t>(2 * N) * (2 * N), 0.0);
    std::vector<double> d_min(static_cast<size_t>(2 * N) * (2 * N), 0.0);
    const size_t cap = static_cast<size_t>(2 * N);

    for (int i = 0; i < N; ++i) {
        for (int j = i + 1; j < N; ++j) {
            double dist = dist_mat[static_cast<size_t>(i) * N + j];
            d_avg[i * cap + j] = d_avg[j * cap + i] = dist;
            d_min[i * cap + j] = d_min[j * cap + i] = dist;
        }
    }

    for (int step = 0; step < N - 1; ++step) {
        int best_a = 0, best_b = 1;
        double best_d = std::numeric_limits<double>::infinity();
        const int M = static_cast<int>(active.size());
        for (int ia = 0; ia < M; ++ia) {
            int u = active[ia];
            for (int ib = ia + 1; ib < M; ++ib) {
                int v = active[ib];
                double d = 0.85 * d_avg[u * cap + v] + 0.15 * d_min[u * cap + v];
                if (d < best_d) {
                    best_d = d;
                    best_a = ia;
                    best_b = ib;
                }
            }
        }

        int u = active[best_a];
        int v = active[best_b];
        int w = static_cast<int>(nodes.size());
        TreeNode merged;
        merged.left = u;
        merged.right = v;
        merged.leaves = nodes[u].leaves;
        merged.leaves.insert(merged.leaves.end(), nodes[v].leaves.begin(), nodes[v].leaves.end());
        nodes.push_back(std::move(merged));

        double wu = static_cast<double>(nodes[u].leaves.size());
        double wv = static_cast<double>(nodes[v].leaves.size());
        for (int idx = 0; idx < M; ++idx) {
            if (idx == best_a || idx == best_b) continue;
            int z = active[idx];
            double da = (wu * d_avg[u * cap + z] + wv * d_avg[v * cap + z]) / (wu + wv);
            double dm = std::min(d_min[u * cap + z], d_min[v * cap + z]);
            d_avg[w * cap + z] = d_avg[z * cap + w] = da;
            d_min[w * cap + z] = d_min[z * cap + w] = dm;
        }

        active[best_a] = w;
        active.erase(active.begin() + best_b);
    }

    root_out = active[0];
    return nodes;
}

inline std::vector<TreeNode> build_guide_tree(
    const PairwiseLibrary& lib,
    const std::vector<Sequence>& seqs,
    int& root_out,
    std::vector<double>* s_arch_out = nullptr
) {
    const int N = lib.N;
    std::vector<double> dist_mat(static_cast<size_t>(N) * N, 0.0);
    if (s_arch_out) s_arch_out->assign(static_cast<size_t>(N) * N, 1.0);
    for (int i = 0; i < N; ++i) {
        const double Li = static_cast<double>(seqs[i].aa.size());
        for (int j = i + 1; j < N; ++j) {
            const double Lj = static_cast<double>(seqs[j].aa.size());
            const double s_min = lib.sim[static_cast<size_t>(i) * N + j];
            const double minL = std::max(1.0, std::min(Li, Lj));
            const double sumL = std::max(2.0, Li + Lj);
            const double s_dice = s_min * (2.0 * minL / sumL);
            const double s_arch = 0.85 * s_min + 0.15 * s_dice;
            if (s_arch_out) {
                (*s_arch_out)[static_cast<size_t>(i) * N + j] = s_arch;
                (*s_arch_out)[static_cast<size_t>(j) * N + i] = s_arch;
            }
            dist_mat[static_cast<size_t>(i) * N + j] = 1.0 - s_arch;
            dist_mat[static_cast<size_t>(j) * N + i] = 1.0 - s_arch;
        }
    }
    return build_guide_tree_from_dist(N, dist_mat, root_out);
}

inline Profile progressive_from_tree(
    const std::vector<TreeNode>& tree,
    int root,
    int N,
    const std::vector<Sequence>& seqs,
    const PairwiseLibrary& lib,
    const EvolutionaryModel& model,
    const AlignParams& params
) {
    std::vector<Profile> node_prof(tree.size());
    for (int i = 0; i < N; ++i) {
        node_prof[i] = make_single_profile(i, static_cast<int>(seqs[i].aa.size()));
    }
    for (size_t u = N; u < tree.size(); ++u) {
        int l = tree[u].left;
        int r = tree[u].right;
        node_prof[u] = align_profiles(node_prof[l], node_prof[r], seqs, lib, model, params);
        node_prof[l] = Profile{};
        node_prof[r] = Profile{};
    }
    return std::move(node_prof[root]);
}

inline std::vector<std::string> run_chorus_msa(
    const std::vector<Sequence>& seqs,
    int threads
) {
    const int N = static_cast<int>(seqs.size());
    if (N == 0) return {};
    if (N == 1) return {seqs[0].raw};

    const int nthreads = std::max(1, threads);
    omp_set_num_threads(nthreads);

    EvolutionaryModel model;
    model.init();

    PairwiseLibrary lib = build_consistent_library(seqs, model, 2);

    int root = 0;
    std::vector<double> s_arch;
    std::vector<TreeNode> tree = build_guide_tree(lib, seqs, root, &s_arch);

    AlignParams params;
    Profile msa = progressive_from_tree(tree, root, N, seqs, lib, model, params);

    if (N <= 2) {
        std::vector<std::string> out(N);
        for (int s = 0; s < N; ++s) {
            int x = msa.members[s];
            out[x].assign(msa.width, '-');
            for (int c = 0; c < msa.width; ++c) {
                int r = msa.pos[s][c];
                if (r >= 0) out[x][c] = seqs[x].raw[r];
            }
        }
        return out;
    }

    // MUSCLE-style Stage-2 Guide-Tree Re-estimation directly from MSA1 co-aligned homolog similarity!
    int root2 = 0;
    std::vector<TreeNode> tree2;
    {
        std::vector<int> slot(N, 0);
        for (int s = 0; s < N; ++s) slot[msa.members[s]] = s;
        std::vector<double> dist2(static_cast<size_t>(N) * N, 0.0);
        for (int x = 0; x < N; ++x) {
            int sx = slot[x];
            double Lx = static_cast<double>(seqs[x].aa.size());
            for (int y = x + 1; y < N; ++y) {
                int sy = slot[y];
                double Ly = static_cast<double>(seqs[y].aa.size());
                const SparseMatrix& pxy = lib.mat[static_cast<size_t>(x) * N + y];
                double msa_sim_sum = 0.0;
                for (int c = 0; c < msa.width; ++c) {
                    int rx = msa.pos[sx][c];
                    int ry = msa.pos[sy][c];
                    if (rx >= 0 && ry >= 0) {
                        double pval = 0.0;
                        for (int k = pxy.row_ptr[rx]; k < pxy.row_ptr[rx + 1]; ++k) {
                            if (pxy.col_idx[k] == ry) { pval = pxy.val[k]; break; }
                            if (pxy.col_idx[k] > ry) break;
                        }
                        double bl = std::clamp(0.5 + 0.12 * model.log_odds[1][seqs[x].aa[rx]][seqs[y].aa[ry]], 0.1, 1.2);
                        msa_sim_sum += 0.65 * pval + 0.35 * bl;
                    }
                }
                double minL = std::max(1.0, std::min(Lx, Ly));
                double sumL = std::max(2.0, Lx + Ly);
                double sm = std::min(1.0, msa_sim_sum / minL);
                double sd = std::min(1.0, msa_sim_sum * 2.0 / sumL);
                double d = 1.0 - (0.85 * sm + 0.15 * sd);
                dist2[static_cast<size_t>(x) * N + y] = dist2[static_cast<size_t>(y) * N + x] = d;
            }
        }
        tree2 = build_guide_tree_from_dist(N, dist2, root2);
        if (N <= 65) {
            Profile msa2 = progressive_from_tree(tree2, root2, N, seqs, lib, model, params);
            double obj1 = evaluate_global_objective(msa, seqs, lib, model, params);
            double obj2 = evaluate_global_objective(msa2, seqs, lib, model, params);
            if (obj2 > obj1 + 1e-7) {
                msa = std::move(msa2);
            }
        }
    }

    // Canonical deduplicated bipartition masks (m[0] == 1 eliminates redundant complement cuts!)
    std::vector<std::vector<uint8_t>> base_masks;
    auto add_mask = [&](std::vector<uint8_t> m) {
        int cnt = 0;
        for (int i = 0; i < N; ++i) cnt += m[i];
        if (cnt <= 0 || cnt >= N) return;
        if (m[0] == 0) {
            for (int i = 0; i < N; ++i) m[i] ^= 1;
        }
        for (const auto& ex : base_masks) {
            if (ex == m) return;
        }
        base_masks.push_back(std::move(m));
    };

    for (size_t u = N; u + 1 < tree.size(); ++u) {
        std::vector<uint8_t> m(N, 0);
        for (int leaf : tree[u].leaves) m[leaf] = 1;
        add_mask(std::move(m));
    }
    for (size_t u = N; u + 1 < tree2.size(); ++u) {
        std::vector<uint8_t> m(N, 0);
        for (int leaf : tree2[u].leaves) m[leaf] = 1;
        add_mask(std::move(m));
    }

    // Add leaf edges (all for N<=45; top-24 lowest mean similarity / orphans for N>45)
    std::vector<std::pair<double, int>> leaf_order(N);
    for (int x = 0; x < N; ++x) {
        double mean_s = 0.0;
        for (int y = 0; y < N; ++y) if (y != x) mean_s += s_arch[static_cast<size_t>(x) * N + y];
        leaf_order[x] = {mean_s / std::max(1, N - 1), x};
    }
    std::sort(leaf_order.begin(), leaf_order.end());
    int max_leaves = (N <= 45) ? N : 24;
    for (int k = 0; k < max_leaves; ++k) {
        std::vector<uint8_t> m(N, 0);
        m[leaf_order[k].second] = 1;
        add_mask(std::move(m));
    }

    // Evolutionary k-Nearest-Neighbor neighborhood cuts around diverse seeds
    int max_seeds = std::min(N, (N <= 45) ? 8 : 6);
    int max_knn = std::min(N / 2, 4);
    for (int s_idx = 0; s_idx < max_seeds; ++s_idx) {
        int seed = leaf_order[s_idx].second;
        std::vector<std::pair<double, int>> nbrs;
        nbrs.reserve(N);
        for (int y = 0; y < N; ++y) {
            nbrs.push_back({s_arch[static_cast<size_t>(seed) * N + y], y});
        }
        std::sort(nbrs.begin(), nbrs.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        for (int k = 2; k <= max_knn; ++k) {
            std::vector<uint8_t> m(N, 0);
            for (int t = 0; t < k; ++t) m[nbrs[t].second] = 1;
            add_mask(std::move(m));
        }
    }

    const int max_passes = (N <= 45) ? 4 : 2;
    const int total_masks = static_cast<int>(base_masks.size());

    auto try_single_mask = [&](const std::vector<uint8_t>& mask) -> bool {
        std::vector<int> slotsA, slotsB;
        slotsA.reserve(N);
        slotsB.reserve(N);
        for (int s = 0; s < N; ++s) {
            if (mask[msa.members[s]]) slotsA.push_back(s);
            else slotsB.push_back(s);
        }
        if (slotsA.empty() || slotsB.empty()) return false;

        double cur_cross = evaluate_cross_objective(msa, mask, seqs, lib, model, params);
        Profile pA = extract_subprofile(msa, slotsA);
        Profile pB = extract_subprofile(msa, slotsB);
        Profile cand = align_profiles(pA, pB, seqs, lib, model, params);
        double new_cross = evaluate_cross_objective(cand, mask, seqs, lib, model, params);
        if (new_cross > cur_cross + 1e-7) {
            msa = std::move(cand);
            return true;
        }
        return false;
    };

    for (int pass = 0; pass < max_passes; ++pass) {
        bool any_improved = false;

        if (N <= 45 || nthreads <= 1) {
            for (int m_idx = 0; m_idx < total_masks; ++m_idx) {
                if (try_single_mask(base_masks[m_idx])) any_improved = true;
            }
        } else {
            // Parallel wave bipartition evaluation for large Collection-2 families (N > 45)
            std::vector<int> retry_indices;
            for (int base = 0; base < total_masks; base += nthreads) {
                const int batch = std::min(nthreads, total_masks - base);
                std::vector<Profile> cands(batch);
                std::vector<double> gains(batch, -1.0);

                #pragma omp parallel for schedule(static, 1)
                for (int b = 0; b < batch; ++b) {
                    const auto& mask = base_masks[base + b];
                    std::vector<int> slotsA, slotsB;
                    slotsA.reserve(N);
                    slotsB.reserve(N);
                    for (int s = 0; s < N; ++s) {
                        if (mask[msa.members[s]]) slotsA.push_back(s);
                        else slotsB.push_back(s);
                    }
                    if (slotsA.empty() || slotsB.empty()) continue;

                    double cur_c = evaluate_cross_objective(msa, mask, seqs, lib, model, params);
                    Profile pA = extract_subprofile(msa, slotsA);
                    Profile pB = extract_subprofile(msa, slotsB);
                    Profile cand = align_profiles(pA, pB, seqs, lib, model, params);
                    double new_c = evaluate_cross_objective(cand, mask, seqs, lib, model, params);
                    gains[b] = new_c - cur_c;
                    if (gains[b] > 1e-7) cands[b] = std::move(cand);
                }

                int best_b = -1;
                double best_gain = 1e-7;
                for (int b = 0; b < batch; ++b) {
                    if (gains[b] > best_gain) {
                        best_gain = gains[b];
                        best_b = b;
                    }
                }
                if (best_b >= 0) {
                    msa = std::move(cands[best_b]);
                    any_improved = true;
                    for (int b = 0; b < batch; ++b) {
                        if (b != best_b && gains[b] > 1e-7) {
                            retry_indices.push_back(base + b);
                        }
                    }
                }
            }
            for (int r_idx : retry_indices) {
                if (try_single_mask(base_masks[r_idx])) any_improved = true;
            }
        }

        if (!any_improved && pass >= 1) break;
    }

    std::vector<std::string> out(N);
    for (int s = 0; s < N; ++s) {
        int x = msa.members[s];
        out[x].assign(msa.width, '-');
        for (int c = 0; c < msa.width; ++c) {
            int r = msa.pos[s][c];
            if (r >= 0) out[x][c] = seqs[x].raw[r];
        }
    }
    return out;
}

} // namespace chorus
