#pragma once
#include "posterior.hpp"
#include <algorithm>
#include <cmath>
#include <omp.h>
#include <utility>
#include <vector>

namespace chorus {

struct PairwiseLibrary {
    int N = 0;
    std::vector<double> seq_weight;       // redundancy-corrected sequence weights (mean = 1.0)
    std::vector<double> raw_eff_weight;   // unnormalized effective uniqueness in (0, 1]
    std::vector<double> sim;              // N x N normalized similarity in [0, 1]
    std::vector<SparseMatrix> mat;        // N x N consistency-transformed sparse matrices
};

struct PairIdx { int x, y; };

inline void run_consistency_rounds(
    PairwiseLibrary& lib,
    const std::vector<Sequence>& seqs,
    const std::vector<PairIdx>& pairs,
    int rounds
) {
    const int N = lib.N;
    const int num_pairs = static_cast<int>(pairs.size());
    if (N <= 2 || rounds <= 0) return;

    const int max_bridges = (N <= 50) ? 36 : 24;

    for (int iter = 0; iter < rounds; ++iter) {
        std::vector<SparseMatrix> next_upper(num_pairs);

        #pragma omp parallel
        {
            std::vector<float> acc;
            std::vector<int> touched;
            std::vector<std::pair<float, int>> cand_z;
            std::vector<int> active_z;
            std::vector<float> active_bw;
            std::vector<float> mxz_i;
            std::vector<float> myz_flat;
            std::vector<const SparseMatrix*> pxz_ptrs;
            std::vector<const SparseMatrix*> pzy_ptrs;

            cand_z.reserve(N);
            active_z.reserve(max_bridges);
            active_bw.reserve(max_bridges);
            mxz_i.reserve(max_bridges);
            pxz_ptrs.reserve(max_bridges);
            pzy_ptrs.reserve(max_bridges);

            #pragma omp for schedule(dynamic, 1)
            for (int idx = 0; idx < num_pairs; ++idx) {
                const int x = pairs[idx].x;
                const int y = pairs[idx].y;
                const int Lx = static_cast<int>(seqs[x].aa.size());
                const int Ly = static_cast<int>(seqs[y].aa.size());

                SparseMatrix out;
                out.rows = Lx;
                out.cols = Ly;
                out.row_ptr.assign(Lx + 1, 0);
                if (Lx == 0 || Ly == 0) {
                    out.row_sum.assign(Lx, 0.0f);
                    next_upper[idx] = std::move(out);
                    continue;
                }

                if (static_cast<int>(acc.size()) < Ly) acc.assign(Ly, 0.0f);
                const float w_direct = static_cast<float>(lib.seq_weight[x] + lib.seq_weight[y]);

                cand_z.clear();
                for (int z = 0; z < N; ++z) {
                    if (z == x || z == y || seqs[z].aa.empty()) continue;
                    double sxz = lib.sim[static_cast<size_t>(x) * N + z];
                    double szy = lib.sim[static_cast<size_t>(z) * N + y];
                    float bw = static_cast<float>(2.0 * lib.seq_weight[z] * sxz * szy);
                    if (bw > 1e-6f) cand_z.push_back({bw, z});
                }
                if (static_cast<int>(cand_z.size()) > max_bridges) {
                    std::nth_element(cand_z.begin(), cand_z.begin() + max_bridges, cand_z.end(),
                                     [](const auto& a, const auto& b) { return a.first > b.first; });
                    cand_z.resize(max_bridges);
                }

                const int KZ = static_cast<int>(cand_z.size());
                active_z.resize(KZ);
                active_bw.resize(KZ);
                mxz_i.resize(KZ);
                pxz_ptrs.resize(KZ);
                pzy_ptrs.resize(KZ);
                for (int b = 0; b < KZ; ++b) {
                    active_bw[b] = cand_z[b].first;
                    int z = cand_z[b].second;
                    active_z[b] = z;
                    pxz_ptrs[b] = &lib.mat[static_cast<size_t>(x) * N + z];
                    pzy_ptrs[b] = &lib.mat[static_cast<size_t>(z) * N + y];
                }

                const size_t flat_sz = static_cast<size_t>(Ly) * KZ;
                if (myz_flat.size() < flat_sz) myz_flat.resize(flat_sz);
                for (int b = 0; b < KZ; ++b) {
                    const SparseMatrix& pyz = lib.mat[static_cast<size_t>(y) * N + active_z[b]];
                    for (int j = 0; j < Ly; ++j) {
                        myz_flat[static_cast<size_t>(j) * KZ + b] = pyz.row_sum[j];
                    }
                }

                const SparseMatrix& pxy = lib.mat[static_cast<size_t>(x) * N + y];
                out.col_idx.reserve(pxy.col_idx.size() + static_cast<size_t>(Lx) * 2);
                out.val.reserve(pxy.val.size() + static_cast<size_t>(Lx) * 2);

                const float* __restrict bw_arr = active_bw.data();
                float* __restrict mxz_arr = mxz_i.data();

                for (int i = 0; i < Lx; ++i) {
                    touched.clear();

                    for (int k = pxy.row_ptr[i]; k < pxy.row_ptr[i + 1]; ++k) {
                        int j = pxy.col_idx[k];
                        if (acc[j] == 0.0f) touched.push_back(j);
                        acc[j] += w_direct * pxy.val[k];
                    }

                    for (int b = 0; b < KZ; ++b) {
                        const float bw = bw_arr[b];
                        const SparseMatrix& pxz = *pxz_ptrs[b];
                        const SparseMatrix& pzy = *pzy_ptrs[b];
                        mxz_arr[b] = pxz.row_sum[i];

                        for (int k1 = pxz.row_ptr[i]; k1 < pxz.row_ptr[i + 1]; ++k1) {
                            const int k = pxz.col_idx[k1];
                            const float w_ik = bw * pxz.val[k1];
                            if (w_ik < 1e-5f) continue;
                            for (int k2 = pzy.row_ptr[k]; k2 < pzy.row_ptr[k + 1]; ++k2) {
                                const int j = pzy.col_idx[k2];
                                if (acc[j] == 0.0f) touched.push_back(j);
                                acc[j] += w_ik * pzy.val[k2];
                            }
                        }
                    }

                    std::sort(touched.begin(), touched.end());
                    for (int j : touched) {
                        float num = acc[j];
                        acc[j] = 0.0f;
                        const float* __restrict myz_j = myz_flat.data() + static_cast<size_t>(j) * KZ;
                        float denom = w_direct;
                        #pragma omp simd reduction(+:denom)
                        for (int b = 0; b < KZ; ++b) {
                            float m_max = (mxz_arr[b] >= myz_j[b]) ? mxz_arr[b] : myz_j[b];
                            denom += bw_arr[b] * m_max;
                        }
                        if (denom > 1e-12f) {
                            float p = num / denom;
                            if (p > 1.0f) p = 1.0f;
                            if (p >= POST_CUTOFF) {
                                out.col_idx.push_back(j);
                                out.val.push_back(p);
                            }
                        }
                    }
                    out.row_ptr[i + 1] = static_cast<int>(out.col_idx.size());
                }

                out.compute_marginals();
                next_upper[idx] = std::move(out);
            }
        }

        #pragma omp parallel for schedule(dynamic, 1)
        for (int idx = 0; idx < num_pairs; ++idx) {
            int x = pairs[idx].x;
            int y = pairs[idx].y;
            SparseMatrix pyx = next_upper[idx].transpose();
            lib.mat[static_cast<size_t>(x) * N + y] = std::move(next_upper[idx]);
            lib.mat[static_cast<size_t>(y) * N + x] = std::move(pyx);
        }
    }
}

inline void update_seq_weights(PairwiseLibrary& lib) {
    const int N = lib.N;
    double w_sum = 0.0;
    for (int x = 0; x < N; ++x) {
        double eff = 1.0;
        for (int z = 0; z < N; ++z) {
            if (z == x) continue;
            double s = lib.sim[static_cast<size_t>(x) * N + z];
            eff += s * s * s;
        }
        lib.raw_eff_weight[x] = 1.0 / eff;
        lib.seq_weight[x] = 1.0 / eff;
        w_sum += lib.seq_weight[x];
    }
    if (w_sum > 0.0) {
        double norm = static_cast<double>(N) / w_sum;
        for (int x = 0; x < N; ++x) lib.seq_weight[x] *= norm;
    }
}

inline std::vector<SeqProfile> build_seq_profiles(
    const PairwiseLibrary& lib,
    const std::vector<Sequence>& seqs,
    const EvolutionaryModel& model
) {
    const int N = lib.N;
    std::vector<SeqProfile> sprof(N);
    double inv_sqrt_bg[20];
    for (int r = 0; r < 20; ++r) inv_sqrt_bg[r] = 1.0 / std::sqrt(model.p_bg[r]);
    const double tau_pc = 2.5;

    #pragma omp parallel for schedule(dynamic, 1)
    for (int x = 0; x < N; ++x) {
        const int Lx = static_cast<int>(seqs[x].aa.size());
        SeqProfile sp;
        sp.L = Lx;
        for (int h = 0; h < EvolutionaryModel::NH; ++h) {
            sp.div_freq[h].resize(static_cast<size_t>(Lx) * 20, 0.0f);
        }
        sp.sfeat.assign(static_cast<size_t>(Lx) * 4, 0.0f);
        sp.g_bond.assign(static_cast<size_t>(Lx + 1), 1.0);
        if (Lx == 0) {
            sprof[x] = std::move(sp);
            continue;
        }

        std::vector<double> raw_sf(static_cast<size_t>(Lx) * 4, 0.0);
        std::vector<double> res_lp(static_cast<size_t>(Lx), 0.0);
        double counts[20];
        double emp[20];

        for (int i = 0; i < Lx; ++i) {
            for (int r = 0; r < 20; ++r) counts[r] = 0.0;
            double neff = lib.raw_eff_weight[x];
            uint8_t self_aa = seqs[x].aa[i];
            if (self_aa < 20) counts[self_aa] += lib.seq_weight[x];

            for (int z = 0; z < N; ++z) {
                if (z == x) continue;
                const SparseMatrix& pxz = lib.mat[static_cast<size_t>(x) * N + z];
                const double wz = lib.seq_weight[z];
                const double nez = lib.raw_eff_weight[z];
                for (int k = pxz.row_ptr[i]; k < pxz.row_ptr[i + 1]; ++k) {
                    float p = pxz.val[k];
                    if (p >= 0.12f) {
                        int col = pxz.col_idx[k];
                        uint8_t z_aa = seqs[z].aa[col];
                        if (z_aa < 20) {
                            double p2 = static_cast<double>(p) * static_cast<double>(p);
                            counts[z_aa] += 1.5 * wz * p2;
                            neff += nez * p2;
                        }
                    }
                }
            }

            double csum = 0.0;
            for (int r = 0; r < 20; ++r) csum += counts[r];
            if (csum > 0.0) {
                double inv = 1.0 / csum;
                for (int r = 0; r < 20; ++r) emp[r] = counts[r] * inv;
            } else {
                for (int r = 0; r < 20; ++r) emp[r] = model.p_bg[r];
            }

            for (int f = 0; f < 4; ++f) {
                double sv = 0.0;
                for (int r = 0; r < 20; ++r) sv += emp[r] * model.struct_feat[f][r];
                raw_sf[static_cast<size_t>(i) * 4 + f] = sv;
            }
            res_lp[i] = 0.55 * raw_sf[static_cast<size_t>(i) * 4 + 3]
                      - 0.45 * raw_sf[static_cast<size_t>(i) * 4 + 0];

            const double eff_extra = std::min(3.5, std::max(0.0, neff - 1.0));
            const double alpha = tau_pc / (eff_extra + tau_pc);
            for (int h = 0; h < EvolutionaryModel::NH; ++h) {
                float* dst = sp.div_freq[h].data() + static_cast<size_t>(i) * 20;
                for (int r = 0; r < 20; ++r) {
                    double diff_r = 0.0;
                    for (int b = 0; b < 20; ++b) diff_r += emp[b] * model.trans_half[h][b][r];
                    double pt = (1.0 - alpha) * emp[r] + alpha * diff_r;
                    dst[r] = static_cast<float>(pt * inv_sqrt_bg[r]);
                }
            }
        }

        const double kw[5] = {0.12, 0.22, 0.32, 0.22, 0.12};
        for (int i = 0; i < Lx; ++i) {
            for (int f = 0; f < 4; ++f) {
                double acc_s = 0.0, w_s = 0.0;
                for (int d = -2; d <= 2; ++d) {
                    int ii = i + d;
                    if (ii >= 0 && ii < Lx) {
                        double w = kw[d + 2];
                        acc_s += w * raw_sf[static_cast<size_t>(ii) * 4 + f];
                        w_s += w;
                    }
                }
                sp.sfeat[static_cast<size_t>(i) * 4 + f] = static_cast<float>(acc_s / w_s);
            }
        }

        compute_bond_gap_mult(res_lp.data(), Lx, 0.40, sp.g_bond.data());
        sprof[x] = std::move(sp);
    }
    return sprof;
}
// Merge two sparse matrices on identical dimensions (Lx x Ly) via convex combination
inline SparseMatrix blend_sparse(const SparseMatrix& A, const SparseMatrix& B, float wA, float wB) {
    SparseMatrix out;
    out.rows = A.rows;
    out.cols = A.cols;
    out.row_ptr.assign(A.rows + 1, 0);
    out.col_idx.reserve(A.col_idx.size() + B.col_idx.size());
    out.val.reserve(A.val.size() + B.val.size());

    for (int r = 0; r < A.rows; ++r) {
        int ia = A.row_ptr[r], ea = A.row_ptr[r + 1];
        int ib = B.row_ptr[r], eb = B.row_ptr[r + 1];
        while (ia < ea || ib < eb) {
            int ca = (ia < ea) ? A.col_idx[ia] : 1000000000;
            int cb = (ib < eb) ? B.col_idx[ib] : 1000000000;
            if (ca == cb) {
                float p = wA * A.val[ia] + wB * B.val[ib];
                if (p >= POST_CUTOFF) { out.col_idx.push_back(ca); out.val.push_back(p); }
                ++ia; ++ib;
            } else if (ca < cb) {
                float p = wA * A.val[ia];
                if (p >= POST_CUTOFF) { out.col_idx.push_back(ca); out.val.push_back(p); }
                ++ia;
            } else {
                float p = wB * B.val[ib];
                if (p >= POST_CUTOFF) { out.col_idx.push_back(cb); out.val.push_back(p); }
                ++ib;
            }
        }
        out.row_ptr[r + 1] = static_cast<int>(out.col_idx.size());
    }
    out.compute_marginals();
    return out;
}

inline PairwiseLibrary build_consistent_library(
    const std::vector<Sequence>& seqs,
    const EvolutionaryModel& model,
    int consistency_iters = 2
) {
    const int N = static_cast<int>(seqs.size());
    PairwiseLibrary lib;
    lib.N = N;
    lib.seq_weight.assign(N, 1.0);
    lib.raw_eff_weight.assign(N, 1.0);
    lib.sim.assign(static_cast<size_t>(N) * N, 0.0);
    lib.mat.resize(static_cast<size_t>(N) * N);

    if (N <= 1) {
        if (N == 1) lib.sim[0] = 1.0;
        return lib;
    }

    std::vector<PairIdx> pairs;
    pairs.reserve(static_cast<size_t>(N) * (N - 1) / 2);
    for (int x = 0; x < N; ++x)
        for (int y = x + 1; y < N; ++y)
            pairs.push_back({x, y});

    const int num_pairs = static_cast<int>(pairs.size());

    // Stage 1A: Initial pairwise multi-horizon posteriors
    const bool adaptive_h = (N > 50);
    std::vector<SparseMatrix> raw_upper(num_pairs);
    #pragma omp parallel
    {
        FBWorkspace ws;
        #pragma omp for schedule(dynamic, 1)
        for (int idx = 0; idx < num_pairs; ++idx) {
            int x = pairs[idx].x;
            int y = pairs[idx].y;
            SparseMatrix pxy = compute_pair_posterior_ws(seqs[x], seqs[y], model, ws, adaptive_h);
            SparseMatrix pyx = pxy.transpose();
            int minL = std::max(1, static_cast<int>(std::min(seqs[x].aa.size(), seqs[y].aa.size())));
            double s = std::min(1.0, pxy.expected_acc / static_cast<double>(minL));
            lib.sim[static_cast<size_t>(x) * N + y] = s;
            lib.sim[static_cast<size_t>(y) * N + x] = s;
            raw_upper[idx] = pxy;
            lib.mat[static_cast<size_t>(x) * N + y] = std::move(pxy);
            lib.mat[static_cast<size_t>(y) * N + x] = std::move(pyx);
        }
    }
    for (int x = 0; x < N; ++x) lib.sim[static_cast<size_t>(x) * N + x] = 1.0;
    update_seq_weights(lib);

    if (N == 2) return lib;

    // Stage 1B: 1 round of consistency to sharpen subfamily links before building sequence-centric profiles
    run_consistency_rounds(lib, seqs, pairs, 1);

    // Stage 1C: Build Sequence-Centric Posterior-Projected Profiles (SCP) Pass 1
    std::vector<SeqProfile> sprof = build_seq_profiles(lib, seqs, model);

    // Elect clean non-redundant clade representatives when N > 42:
    // Sorting by max_cov_frac elects clean core-domain members BEFORE extended fusion copies,
    // while every orphan (close_reps == 0) is still 100% guaranteed to be elected!
    std::vector<uint8_t> is_rep(N, 1);
    if (N > 42) {
        is_rep.assign(N, 0);
        std::vector<double> max_cov(N, 0.0);
        for (int idx = 0; idx < num_pairs; ++idx) {
            int x = pairs[idx].x;
            int y = pairs[idx].y;
            double acc = raw_upper[idx].expected_acc;
            double cx = acc / std::max(1.0, static_cast<double>(seqs[x].aa.size()));
            double cy = acc / std::max(1.0, static_cast<double>(seqs[y].aa.size()));
            if (cx > max_cov[x]) max_cov[x] = cx;
            if (cy > max_cov[y]) max_cov[y] = cy;
        }
        std::vector<int> ord(N);
        for (int i = 0; i < N; ++i) ord[i] = i;
        std::sort(ord.begin(), ord.end(), [&](int a, int b) {
            return max_cov[a] > max_cov[b];
        });
        std::vector<int> reps;
        reps.reserve(N);
        const double rep_thresh = (N > 75) ? 0.56 : 0.65;
        const int max_close_reps = (N > 75) ? 1 : 2;
        for (int x : ord) {
            double Lx = static_cast<double>(seqs[x].aa.size());
            int close_reps = 0;
            for (int r : reps) {
                double Lr = static_cast<double>(seqs[r].aa.size());
                double s_min = lib.sim[static_cast<size_t>(x) * N + r];
                double minL = std::max(1.0, std::min(Lx, Lr));
                double sumL = std::max(2.0, Lx + Lr);
                double s_arch = s_min * (0.85 + 0.15 * (2.0 * minL / sumL));
                if (s_arch >= rep_thresh) {
                    if (++close_reps >= max_close_reps) break;
                }
            }
            if (close_reps < max_close_reps) {
                is_rep[x] = 1;
                reps.push_back(x);
            }
        }
    }

    // Stage 1D: Re-estimate remote/divergent pairs (<0.62 similarity) via SCP-HMM
    // Every orphan and every clade medoid has is_rep == 1, so (is_rep[x] && is_rep[y]) covers
    // 100% of orphan-to-clade and clade-to-clade bridges while consistency propagates to redundant copies!
    #pragma omp parallel
    {
        FBWorkspace ws;
        #pragma omp for schedule(dynamic, 1)
        for (int idx = 0; idx < num_pairs; ++idx) {
            int x = pairs[idx].x;
            int y = pairs[idx].y;
            double s_init = lib.sim[static_cast<size_t>(x) * N + y];
            SparseMatrix merged;
            const bool run_scp = (s_init < 0.62) && ((N <= 42) || ((N <= 75) ? (is_rep[x] || is_rep[y]) : (is_rep[x] && is_rep[y])));
            if (run_scp) {
                SparseMatrix p_scp = compute_scp_pair_posterior_ws(sprof[x], sprof[y], model, ws, (N > 42 && s_init < 0.25));
                merged = blend_sparse(raw_upper[idx], p_scp, 0.35f, 0.65f);
            } else {
                merged = std::move(raw_upper[idx]);
            }
            SparseMatrix pyx = merged.transpose();
            int minL = std::max(1, static_cast<int>(std::min(seqs[x].aa.size(), seqs[y].aa.size())));
            double s = std::min(1.0, merged.expected_acc / static_cast<double>(minL));
            lib.sim[static_cast<size_t>(x) * N + y] = s;
            lib.sim[static_cast<size_t>(y) * N + x] = s;
            lib.mat[static_cast<size_t>(x) * N + y] = std::move(merged);
            lib.mat[static_cast<size_t>(y) * N + x] = std::move(pyx);
        }
    }
    raw_upper.clear();
    raw_upper.shrink_to_fit();
    sprof.clear();
    sprof.shrink_to_fit();

    update_seq_weights(lib);
    const int final_cons_iters = (N > 65) ? 1 : consistency_iters;
    run_consistency_rounds(lib, seqs, pairs, final_cons_iters);

    return lib;
}

} // namespace chorus
