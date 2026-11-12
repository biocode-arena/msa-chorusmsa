#pragma once
#include "model.hpp"
#include <algorithm>
#include <cmath>
#include <vector>

namespace chorus {

static constexpr float POST_CUTOFF = 0.005f;

struct SparseMatrix {
    int rows = 0;
    int cols = 0;
    std::vector<int> row_ptr;
    std::vector<int> col_idx;
    std::vector<float> val;
    std::vector<float> row_sum;
    double expected_acc = 0.0;

    void compute_marginals() {
        row_sum.assign(rows, 0.0f);
        double tot = 0.0;
        for (int r = 0; r < rows; ++r) {
            float s = 0.0f;
            for (int k = row_ptr[r]; k < row_ptr[r + 1]; ++k) s += val[k];
            if (s > 1.0f) s = 1.0f;
            row_sum[r] = s;
            tot += s;
        }
        expected_acc = tot;
    }

    SparseMatrix transpose() const {
        SparseMatrix T;
        T.rows = cols;
        T.cols = rows;
        T.expected_acc = expected_acc;
        T.row_ptr.assign(cols + 1, 0);
        for (int c : col_idx) T.row_ptr[c + 1]++;
        for (int r = 0; r < cols; ++r) T.row_ptr[r + 1] += T.row_ptr[r];
        int nnz = static_cast<int>(val.size());
        T.col_idx.resize(nnz);
        T.val.resize(nnz);
        std::vector<int> cur = T.row_ptr;
        for (int r = 0; r < rows; ++r) {
            for (int k = row_ptr[r]; k < row_ptr[r + 1]; ++k) {
                int c = col_idx[k];
                int dst = cur[c]++;
                T.col_idx[dst] = r;
                T.val[dst] = val[k];
            }
        }
        T.compute_marginals();
        return T;
    }
};

inline double log_sum_exp_vec(const std::vector<double>& v) {
    if (v.empty()) return -1e300;
    double m = *std::max_element(v.begin(), v.end());
    if (m <= -1e290) return -1e300;
    double s = 0.0;
    for (double x : v) {
        if (x - m > -700.0) s += std::exp(x - m);
    }
    return m + std::log(s);
}

struct TransducerParams {
    double eps_over;    // per-residue unilateral terminal extension factor
    double eps_both;    // per-pair simultaneous terminal skip factor
    double tau_start;
    double tau_end;
    double log_z_null;
    double t_MM;        // base M->M weight when gx=gy=0 (for stochastic HMM: 1.0; d_sum = t_MG1 + t_MG2)
    double d_sum;       // subtracted per (gx[i] + gy[j]) from t_MM to preserve exact stochastic sum=1
    double t_MG1, t_G1G1, t_G1M, t_X1Y1;
    double t_MG2, t_G2G2, t_G2M, t_X2Y2;
};

// Reusable thread-local buffers eliminating heap/mmap contention across thousands of pairs
struct FBWorkspace {
    std::vector<double> w_dense;
    std::vector<double> fM;
    std::vector<double> fX1_prev, fX1_cur, fX2_prev, fX2_cur;
    std::vector<double> fY1_prev, fY1_cur, fY2_prev, fY2_cur;
    std::vector<double> bM_next, bM_cur, bX1_next, bX1_cur, bX2_next, bX2_cur;
    std::vector<double> bY1_cur, bY2_cur;
    std::vector<double> log_f_pref, log_b_suff;
    std::vector<double> pow_over, pow_both;
    std::vector<double> gx, gy;
    std::vector<double> z_terms;
    std::vector<float> post_h[EvolutionaryModel::NH];
    std::vector<float> post_pf;
    std::vector<double> scp_sm, scp_c1, scp_c2;

    void ensure(int Lx, int Ly) {
        const size_t stride = static_cast<size_t>(Ly + 1);
        const size_t fm_sz = static_cast<size_t>(Lx + 1) * stride;
        const size_t d_sz = static_cast<size_t>(Lx) * static_cast<size_t>(Ly);
        if (w_dense.size() < d_sz) w_dense.resize(d_sz);
        if (fM.size() < fm_sz) fM.resize(fm_sz);
        for (int h = 0; h < EvolutionaryModel::NH; ++h) {
            if (post_h[h].size() < d_sz) post_h[h].resize(d_sz);
        }
        if (post_pf.size() < d_sz) post_pf.resize(d_sz);
        if (scp_sm.size() < d_sz) scp_sm.resize(d_sz);
        if (scp_c1.size() < d_sz) scp_c1.resize(d_sz);
        if (scp_c2.size() < d_sz) scp_c2.resize(d_sz);

        auto ens1 = [&](std::vector<double>& v, size_t n) { if (v.size() < n) v.resize(n); };
        ens1(fX1_prev, stride); ens1(fX1_cur, stride);
        ens1(fX2_prev, stride); ens1(fX2_cur, stride);
        ens1(fY1_prev, stride); ens1(fY1_cur, stride);
        ens1(fY2_prev, stride); ens1(fY2_cur, stride);
        ens1(bM_next, stride);  ens1(bM_cur, stride);
        ens1(bX1_next, stride); ens1(bX1_cur, stride);
        ens1(bX2_next, stride); ens1(bX2_cur, stride);
        ens1(bY1_cur, stride);  ens1(bY2_cur, stride);
        ens1(log_f_pref, static_cast<size_t>(Lx + 2));
        ens1(log_b_suff, static_cast<size_t>(Lx + 2));
        ens1(gx, static_cast<size_t>(Lx + 2));
        ens1(gy, static_cast<size_t>(Ly + 2));
        const size_t maxL = static_cast<size_t>(std::max(Lx, Ly) + 1);
        ens1(pow_over, maxL);
        ens1(pow_both, maxL);
    }
};

// Compute mean-1.0 bond-specific gap-open multipliers g[1..L] from per-residue loop propensities
inline void compute_bond_gap_mult(const double* res_loop, int L, double kappa, double* g_out) {
    g_out[0] = 1.0;
    if (L <= 1) {
        if (L == 1) g_out[1] = 1.0;
        return;
    }
    double sum = 0.0;
    for (int i = 1; i < L; ++i) {
        double l_m2 = res_loop[std::max(0, i - 2)];
        double l_m1 = res_loop[i - 1];
        double l_p0 = res_loop[i];
        double l_p1 = res_loop[std::min(L - 1, i + 1)];
        double bar_l = 0.15 * l_m2 + 0.35 * l_m1 + 0.35 * l_p0 + 0.15 * l_p1;
        bar_l = std::clamp(bar_l, -2.0, 2.0);
        double g = std::exp(kappa * bar_l);
        g_out[i] = g;
        sum += g;
    }
    const double norm = static_cast<double>(L - 1) / std::max(1e-12, sum);
    for (int i = 1; i < L; ++i) {
        g_out[i] = std::clamp(g_out[i] * norm, 0.45, 1.80);
    }
    g_out[L] = 1.0;
}

inline double forward_backward_5state_ws(
    int Lx, int Ly,
    const TransducerParams& tp,
    FBWorkspace& ws,
    float* out_post
) {
    const size_t stride = static_cast<size_t>(Ly + 1);
    std::fill_n(ws.fM.data(), stride, 0.0);
    std::fill_n(ws.fX1_prev.data(), stride, 0.0);
    std::fill_n(ws.fX2_prev.data(), stride, 0.0);
    std::fill_n(ws.fY1_prev.data(), stride, 0.0);
    std::fill_n(ws.fY2_prev.data(), stride, 0.0);

    const int maxL = std::max(Lx, Ly);
    ws.pow_over[0] = 1.0;
    ws.pow_both[0] = 1.0;
    for (int k = 1; k <= maxL; ++k) {
        ws.pow_over[k] = ws.pow_over[k - 1] * tp.eps_over;
        ws.pow_both[k] = ws.pow_both[k - 1] * tp.eps_both;
    }

    ws.z_terms.clear();
    if (tp.log_z_null > -1e200) {
        ws.z_terms.push_back(tp.log_z_null);
    }

    ws.log_f_pref[0] = 0.0;
    const double log_tau_start = std::log(tp.tau_start);
    const double log_tau_end = std::log(tp.tau_end);

    for (int i = 1; i <= Lx; ++i) {
        const double log_start_scale = log_tau_start + ws.log_f_pref[i - 1];
        const double start_scale = (log_start_scale > -700.0) ? std::exp(log_start_scale) : 0.0;

        const double* __restrict w_row = ws.w_dense.data() + static_cast<size_t>(i - 1) * static_cast<size_t>(Ly);
        double* __restrict fM_row = ws.fM.data() + static_cast<size_t>(i) * stride;
        const double* __restrict fM_prev = ws.fM.data() + static_cast<size_t>(i - 1) * stride;

        double* __restrict fX1_c = ws.fX1_cur.data();
        double* __restrict fX2_c = ws.fX2_cur.data();
        double* __restrict fY1_c = ws.fY1_cur.data();
        double* __restrict fY2_c = ws.fY2_cur.data();
        const double* __restrict fX1_p = ws.fX1_prev.data();
        const double* __restrict fX2_p = ws.fX2_prev.data();
        const double* __restrict fY1_p = ws.fY1_prev.data();
        const double* __restrict fY2_p = ws.fY2_prev.data();
        const double* __restrict p_over = ws.pow_over.data();
        const double* __restrict p_both = ws.pow_both.data();
        const double* __restrict gx = ws.gx.data();
        const double* __restrict gy = ws.gy.data();
        const double gxi = gx[i];
        const double gxi_prev = gx[i - 1];

        fM_row[0] = 0.0;
        fX1_c[0] = fX2_c[0] = fY1_c[0] = fY2_c[0] = 0.0;

        if (i == 1) {
            #pragma omp simd
            for (int j = 1; j <= Ly; ++j) {
                fX1_c[j] = 0.0;
                fX2_c[j] = 0.0;
                fM_row[j] = start_scale * p_over[j - 1] * w_row[j - 1];
            }
        } else {
            fX1_c[1] = (tp.t_MG1 * gy[1]) * fM_prev[1] + tp.t_G1G1 * fX1_p[1];
            fX2_c[1] = (tp.t_MG2 * gy[1]) * fM_prev[1] + tp.t_G2G2 * fX2_p[1];
            fM_row[1] = start_scale * p_over[i - 1] * w_row[0];

            const double t_mm_base = tp.t_MM - tp.d_sum * gxi_prev;
            const int j_split = std::min(i, Ly);

            #pragma omp simd
            for (int j = 2; j <= j_split; ++j) {
                const double gyj = gy[j];
                fX1_c[j] = (tp.t_MG1 * gyj) * fM_prev[j] + tp.t_G1G1 * fX1_p[j];
                fX2_c[j] = (tp.t_MG2 * gyj) * fM_prev[j] + tp.t_G2G2 * fX2_p[j];
                const double t_mm_ij = t_mm_base - tp.d_sum * gy[j - 1];
                const double m_pre = start_scale * p_over[i - j] * p_both[j - 1]
                                   + t_mm_ij * fM_prev[j - 1]
                                   + tp.t_G1M * (fX1_p[j - 1] + fY1_p[j - 1])
                                   + tp.t_G2M * (fX2_p[j - 1] + fY2_p[j - 1]);
                fM_row[j] = m_pre * w_row[j - 1];
            }

            const double start_both = start_scale * p_both[i - 1];
            const int j_hi_beg = std::max(2, i + 1);
            #pragma omp simd
            for (int j = j_hi_beg; j <= Ly; ++j) {
                const double gyj = gy[j];
                fX1_c[j] = (tp.t_MG1 * gyj) * fM_prev[j] + tp.t_G1G1 * fX1_p[j];
                fX2_c[j] = (tp.t_MG2 * gyj) * fM_prev[j] + tp.t_G2G2 * fX2_p[j];
                const double t_mm_ij = t_mm_base - tp.d_sum * gy[j - 1];
                const double m_pre = start_both * p_over[j - i]
                                   + t_mm_ij * fM_prev[j - 1]
                                   + tp.t_G1M * (fX1_p[j - 1] + fY1_p[j - 1])
                                   + tp.t_G2M * (fX2_p[j - 1] + fY2_p[j - 1]);
                fM_row[j] = m_pre * w_row[j - 1];
            }
        }

        fY1_c[1] = 0.0;
        fY2_c[1] = 0.0;
        double y1 = 0.0, y2 = 0.0;
        const double mg1_x = tp.t_MG1 * gxi;
        const double mg2_x = tp.t_MG2 * gxi;
        double row_max = std::max({fM_row[1], fX1_c[1], fX2_c[1]});
        for (int j = 2; j <= Ly; ++j) {
            y1 = mg1_x * fM_row[j - 1] + tp.t_G1G1 * y1 + tp.t_X1Y1 * fX1_c[j - 1];
            y2 = mg2_x * fM_row[j - 1] + tp.t_G2G2 * y2 + tp.t_X2Y2 * fX2_c[j - 1];
            fY1_c[j] = y1;
            fY2_c[j] = y2;
            double mx = fM_row[j];
            if (fX1_c[j] > mx) mx = fX1_c[j];
            if (fX2_c[j] > mx) mx = fX2_c[j];
            if (y1 > mx) mx = y1;
            if (y2 > mx) mx = y2;
            if (mx > row_max) row_max = mx;
        }

        if (row_max > 0.0) {
            const double sc = 1.0 / row_max;
            double m_end_sum = 0.0;
            const int rem_x = Lx - i;
            const int j_rem_split = std::max(0, Ly - rem_x);
            const double pb_rem_x = p_both[rem_x];
            #pragma omp simd reduction(+:m_end_sum)
            for (int j = 1; j <= j_rem_split; ++j) {
                fM_row[j] *= sc;
                fX1_c[j] *= sc;
                fX2_c[j] *= sc;
                fY1_c[j] *= sc;
                fY2_c[j] *= sc;
                m_end_sum += fM_row[j] * p_over[j_rem_split - j] * pb_rem_x;
            }
            #pragma omp simd reduction(+:m_end_sum)
            for (int j = j_rem_split + 1; j <= Ly; ++j) {
                fM_row[j] *= sc;
                fX1_c[j] *= sc;
                fX2_c[j] *= sc;
                fY1_c[j] *= sc;
                fY2_c[j] *= sc;
                m_end_sum += fM_row[j] * p_over[j - j_rem_split] * p_both[Ly - j];
            }
            ws.log_f_pref[i] = ws.log_f_pref[i - 1] + std::log(sc);
            if (m_end_sum > 0.0) {
                ws.z_terms.push_back(log_tau_end + std::log(m_end_sum) - ws.log_f_pref[i]);
            }
        } else {
            ws.log_f_pref[i] = ws.log_f_pref[i - 1];
        }

        std::swap(ws.fX1_prev, ws.fX1_cur);
        std::swap(ws.fX2_prev, ws.fX2_cur);
        std::swap(ws.fY1_prev, ws.fY1_cur);
        std::swap(ws.fY2_prev, ws.fY2_cur);
    }

    const double log_Z = log_sum_exp_vec(ws.z_terms);

    std::fill_n(ws.bM_next.data(), stride, 0.0);
    std::fill_n(ws.bX1_next.data(), stride, 0.0);
    std::fill_n(ws.bX2_next.data(), stride, 0.0);
    ws.log_b_suff[Lx + 1] = 0.0;

    for (int i = Lx; i >= 1; --i) {
        const double log_end_scale = log_tau_end + ws.log_b_suff[i + 1];
        const double end_scale = (log_end_scale > -700.0) ? std::exp(log_end_scale) : 0.0;
        const double* __restrict w_next_row = (i < Lx) ? (ws.w_dense.data() + static_cast<size_t>(i) * static_cast<size_t>(Ly)) : nullptr;

        double* __restrict bM_c = ws.bM_cur.data();
        double* __restrict bX1_c = ws.bX1_cur.data();
        double* __restrict bX2_c = ws.bX2_cur.data();
        double* __restrict bY1_c = ws.bY1_cur.data();
        double* __restrict bY2_c = ws.bY2_cur.data();
        const double* __restrict bM_n = ws.bM_next.data();
        const double* __restrict bX1_n = ws.bX1_next.data();
        const double* __restrict bX2_n = ws.bX2_next.data();
        const double* __restrict p_over = ws.pow_over.data();
        const double* __restrict p_both = ws.pow_both.data();
        const double* __restrict gx = ws.gx.data();
        const double* __restrict gy = ws.gy.data();
        const double gxi = gx[i];

        double b_row_max = 0.0;
        const int rem_x = Lx - i;

        if (i == Lx) {
            #pragma omp simd reduction(max:b_row_max)
            for (int j = 1; j <= Ly; ++j) {
                bY1_c[j] = 0.0;
                bY2_c[j] = 0.0;
                bX1_c[j] = 0.0;
                bX2_c[j] = 0.0;
                double bm = end_scale * p_over[Ly - j];
                bM_c[j] = bm;
                if (bm > b_row_max) b_row_max = bm;
            }
        } else {
            bY1_c[Ly] = 0.0;
            bY2_c[Ly] = 0.0;
            double by1_next = 0.0, by2_next = 0.0;
            for (int j = Ly - 1; j >= 1; --j) {
                const double diag = w_next_row[j] * bM_n[j + 1];
                by1_next = tp.t_G1G1 * by1_next + tp.t_G1M * diag;
                by2_next = tp.t_G2G2 * by2_next + tp.t_G2M * diag;
                bY1_c[j] = by1_next;
                bY2_c[j] = by2_next;
            }

            {
                const double bx1_L = tp.t_G1G1 * bX1_n[Ly];
                const double bx2_L = tp.t_G2G2 * bX2_n[Ly];
                const double bm_L = end_scale * p_over[rem_x]
                                  + gy[Ly] * (tp.t_MG1 * bX1_n[Ly] + tp.t_MG2 * bX2_n[Ly]);
                bX1_c[Ly] = bx1_L;
                bX2_c[Ly] = bx2_L;
                bM_c[Ly] = bm_L;
                b_row_max = std::max({bm_L, bx1_L, bx2_L});
            }

            const double t_mm_base = tp.t_MM - tp.d_sum * gxi;
            const double mg1_x = gxi * tp.t_MG1;
            const double mg2_x = gxi * tp.t_MG2;
            const int j_rem_split = std::min(Ly - 1, std::max(0, Ly - rem_x));
            const double end_both = end_scale * p_both[rem_x];
            const int split_pos = Ly - rem_x;

            #pragma omp simd reduction(max:b_row_max)
            for (int j = 1; j <= j_rem_split; ++j) {
                const double diag = w_next_row[j] * bM_n[j + 1];
                const double by1_n = bY1_c[j + 1];
                const double by2_n = bY2_c[j + 1];
                const double bx1 = tp.t_G1G1 * bX1_n[j] + tp.t_X1Y1 * by1_n + tp.t_G1M * diag;
                const double bx2 = tp.t_G2G2 * bX2_n[j] + tp.t_X2Y2 * by2_n + tp.t_G2M * diag;
                const double gyj = gy[j];
                const double t_mm_ij = t_mm_base - tp.d_sum * gyj;
                const double bm = end_both * p_over[split_pos - j] + t_mm_ij * diag
                                + gyj * (tp.t_MG1 * bX1_n[j] + tp.t_MG2 * bX2_n[j])
                                + (mg1_x * by1_n + mg2_x * by2_n);
                bX1_c[j] = bx1;
                bX2_c[j] = bx2;
                bM_c[j] = bm;
                double mx = bm;
                if (bx1 > mx) mx = bx1;
                if (bx2 > mx) mx = bx2;
                if (bY1_c[j] > mx) mx = bY1_c[j];
                if (bY2_c[j] > mx) mx = bY2_c[j];
                if (mx > b_row_max) b_row_max = mx;
            }

            #pragma omp simd reduction(max:b_row_max)
            for (int j = j_rem_split + 1; j <= Ly - 1; ++j) {
                const double diag = w_next_row[j] * bM_n[j + 1];
                const double by1_n = bY1_c[j + 1];
                const double by2_n = bY2_c[j + 1];
                const double bx1 = tp.t_G1G1 * bX1_n[j] + tp.t_X1Y1 * by1_n + tp.t_G1M * diag;
                const double bx2 = tp.t_G2G2 * bX2_n[j] + tp.t_X2Y2 * by2_n + tp.t_G2M * diag;
                const double gyj = gy[j];
                const double t_mm_ij = t_mm_base - tp.d_sum * gyj;
                const double bm = end_scale * p_over[j - split_pos] * p_both[Ly - j] + t_mm_ij * diag
                                + gyj * (tp.t_MG1 * bX1_n[j] + tp.t_MG2 * bX2_n[j])
                                + (mg1_x * by1_n + mg2_x * by2_n);
                bX1_c[j] = bx1;
                bX2_c[j] = bx2;
                bM_c[j] = bm;
                double mx = bm;
                if (bx1 > mx) mx = bx1;
                if (bx2 > mx) mx = bx2;
                if (bY1_c[j] > mx) mx = bY1_c[j];
                if (bY2_c[j] > mx) mx = bY2_c[j];
                if (mx > b_row_max) b_row_max = mx;
            }
        }

        if (b_row_max > 0.0) {
            const double bsc = 1.0 / b_row_max;
            for (int j = 1; j <= Ly; ++j) {
                bM_c[j] *= bsc;
                bX1_c[j] *= bsc;
                bX2_c[j] *= bsc;
                bY1_c[j] *= bsc;
                bY2_c[j] *= bsc;
            }
            ws.log_b_suff[i] = ws.log_b_suff[i + 1] + std::log(bsc);
        } else {
            ws.log_b_suff[i] = ws.log_b_suff[i + 1];
        }

        const double log_mult = -ws.log_f_pref[i] - ws.log_b_suff[i] - log_Z;
        const double* __restrict fM_row = ws.fM.data() + static_cast<size_t>(i) * stride;
        float* __restrict out_row = out_post + static_cast<size_t>(i - 1) * static_cast<size_t>(Ly);

        if (log_mult <= 600.0) {
            const double mult = (log_mult > -720.0) ? std::exp(log_mult) : 0.0;
            for (int j = 1; j <= Ly; ++j) {
                double p = fM_row[j] * bM_c[j] * mult;
                if (p > 1.0) p = 1.0;
                out_row[j - 1] = static_cast<float>(p);
            }
        } else {
            for (int j = 1; j <= Ly; ++j) {
                double prod = fM_row[j] * bM_c[j];
                double p = 0.0;
                if (prod > 0.0) {
                    double lp = std::log(prod) + log_mult;
                    p = (lp >= 0.0) ? 1.0 : ((lp > -720.0) ? std::exp(lp) : 0.0);
                }
                out_row[j - 1] = static_cast<float>(p);
            }
        }

        std::swap(ws.bM_next, ws.bM_cur);
        std::swap(ws.bX1_next, ws.bX1_cur);
        std::swap(ws.bX2_next, ws.bX2_cur);
    }

    return log_Z;
}

inline SparseMatrix compute_pair_posterior_ws(
    const Sequence& sx,
    const Sequence& sy,
    const EvolutionaryModel& model,
    FBWorkspace& ws,
    bool adaptive_horizons = false
) {
    const int Lx = static_cast<int>(sx.aa.size());
    const int Ly = static_cast<int>(sy.aa.size());
    SparseMatrix out;
    out.rows = Lx;
    out.cols = Ly;
    out.row_ptr.assign(Lx + 1, 0);
    if (Lx == 0 || Ly == 0) {
        out.row_sum.assign(Lx, 0.0f);
        return out;
    }

    ws.ensure(Lx, Ly);

    // Bond-specific loop/core indel modulation along ungapped polypeptides
    std::vector<double>& lx_tmp = ws.bY1_cur; // scratch size >= max(Ly+1); use local small vec if Lx > Ly
    double lx_stack[2048], ly_stack[2048];
    std::vector<double> lx_heap, ly_heap;
    double* lxp = (Lx <= 2048) ? lx_stack : (lx_heap.resize(Lx), lx_heap.data());
    double* lyp = (Ly <= 2048) ? ly_stack : (ly_heap.resize(Ly), ly_heap.data());
    (void)lx_tmp;
    for (int i = 0; i < Lx; ++i) lxp[i] = model.loop_prop[sx.aa[i]];
    for (int j = 0; j < Ly; ++j) lyp[j] = model.loop_prop[sy.aa[j]];
    compute_bond_gap_mult(lxp, Lx, 0.35, ws.gx.data());
    compute_bond_gap_mult(lyp, Ly, 0.35, ws.gy.data());

    // 1. Generative 5-State Double-Affine + Asymmetric-Overhang Pair-HMM
    TransducerParams hmm_tp;
    hmm_tp.eps_over   = 0.9985;
    hmm_tp.eps_both   = 0.935;
    hmm_tp.tau_start  = 1.0;
    hmm_tp.tau_end    = 1.0;
    hmm_tp.log_z_null = -1e300;

    const double d1 = 0.016;
    const double d2 = 0.0022;
    hmm_tp.t_MM   = 1.0;
    hmm_tp.d_sum  = d1 + d2;
    hmm_tp.t_MG1  = d1;
    hmm_tp.t_G1G1 = 0.74;
    hmm_tp.t_X1Y1 = 0.02;
    hmm_tp.t_G1M  = 1.0 - hmm_tp.t_G1G1 - 0.5 * hmm_tp.t_X1Y1;

    hmm_tp.t_MG2  = d2;
    hmm_tp.t_G2G2 = 0.978;
    hmm_tp.t_X2Y2 = 0.003;
    hmm_tp.t_G2M  = 1.0 - hmm_tp.t_G2G2 - 0.5 * hmm_tp.t_X2Y2;

    double log_Z_h[EvolutionaryModel::NH] = {-1e300, -1e300, -1e300};
    bool ran_h[EvolutionaryModel::NH] = {false, false, false};
    auto run_h = [&](int h) {
        for (int i = 0; i < Lx; ++i) {
            const double* __restrict erow = model.hmm_odds[h][sx.aa[i]];
            double* __restrict wr = ws.w_dense.data() + static_cast<size_t>(i) * static_cast<size_t>(Ly);
            for (int j = 0; j < Ly; ++j) wr[j] = erow[sy.aa[j]];
        }
        log_Z_h[h] = forward_backward_5state_ws(Lx, Ly, hmm_tp, ws, ws.post_h[h].data());
        ran_h[h] = true;
    };

    if (!adaptive_horizons) {
        for (int h = 0; h < EvolutionaryModel::NH; ++h) run_h(h);
    } else {
        // Evaluate medium horizon h=1 first; skip negligible opposite horizon on large N
        run_h(1);
        double acc1 = 0.0;
        const size_t tot1 = static_cast<size_t>(Lx) * static_cast<size_t>(Ly);
        const float* __restrict p1_tmp = ws.post_h[1].data();
        #pragma omp simd reduction(+:acc1)
        for (size_t k = 0; k < tot1; ++k) acc1 += p1_tmp[k];
        double s1 = acc1 / static_cast<double>(std::max(1, std::min(Lx, Ly)));
        if (s1 >= 0.24) run_h(0);
        if (s1 <= 0.68) run_h(2);
    }

    const double prior_h[3] = {0.20, 0.45, 0.35};
    const double eta = 0.35;
    double max_lz = std::max({log_Z_h[0], log_Z_h[1], log_Z_h[2]});
    double wh[3] = {0.0, 0.0, 0.0}, wsum = 0.0;
    for (int h = 0; h < 3; ++h) {
        if (!ran_h[h]) continue;
        wh[h] = prior_h[h] * std::exp(eta * (log_Z_h[h] - max_lz));
        wsum += wh[h];
    }
    for (int h = 0; h < 3; ++h) wh[h] /= wsum;

    // 2. Subcritical Boltzmann Partition Function component
    TransducerParams pf_tp;
    const double beta_pf = 0.36;
    pf_tp.eps_over   = 0.9985;
    pf_tp.eps_both   = 0.935;
    pf_tp.tau_start  = 1.0;
    pf_tp.tau_end    = 1.0;
    pf_tp.log_z_null = -1e300;

    pf_tp.t_MM   = std::exp(beta_pf * (-0.12));
    pf_tp.d_sum  = 0.0;
    pf_tp.t_MG1  = std::exp(beta_pf * (-10.5 - 0.85));
    pf_tp.t_G1G1 = std::exp(beta_pf * (-0.85));
    pf_tp.t_X1Y1 = std::exp(beta_pf * (-3.5 - 0.85));
    pf_tp.t_G1M  = 1.0;

    pf_tp.t_MG2  = std::exp(beta_pf * (-17.5 - 0.12));
    pf_tp.t_G2G2 = std::exp(beta_pf * (-0.12));
    pf_tp.t_X2Y2 = std::exp(beta_pf * (-2.0 - 0.12));
    pf_tp.t_G2M  = 1.0;

    for (int i = 0; i < Lx; ++i) {
        const double* __restrict erow = model.pf_exp[sx.aa[i]];
        double* __restrict wr = ws.w_dense.data() + static_cast<size_t>(i) * static_cast<size_t>(Ly);
        for (int j = 0; j < Ly; ++j) wr[j] = erow[sy.aa[j]];
    }
    forward_backward_5state_ws(Lx, Ly, pf_tp, ws, ws.post_pf.data());

    const float w0 = static_cast<float>(wh[0]);
    const float w1 = static_cast<float>(wh[1]);
    const float w2 = static_cast<float>(wh[2]);
    const float* __restrict p0 = ws.post_h[0].data();
    const float* __restrict p1 = ws.post_h[1].data();
    const float* __restrict p2 = ws.post_h[2].data();
    const float* __restrict ppf = ws.post_pf.data();

    out.col_idx.reserve(static_cast<size_t>(Lx) * 4);
    out.val.reserve(static_cast<size_t>(Lx) * 4);

    for (int i = 0; i < Lx; ++i) {
        const size_t base = static_cast<size_t>(i) * static_cast<size_t>(Ly);
        for (int j = 0; j < Ly; ++j) {
            float p_hmm = (ran_h[0] ? (w0 * p0[base + j]) : 0.0f)
                        + w1 * p1[base + j]
                        + (ran_h[2] ? (w2 * p2[base + j]) : 0.0f);
            float pf    = ppf[base + j];
            float p     = std::sqrt(0.60f * p_hmm * p_hmm + 0.40f * pf * pf);
            if (p >= POST_CUTOFF) {
                out.col_idx.push_back(j);
                out.val.push_back(p);
            }
        }
        out.row_ptr[i + 1] = static_cast<int>(out.col_idx.size());
    }
    out.compute_marginals();
    return out;
}

// Sequence-Centric Profile representation (ungapped length Lx, 3 horizons x 20 pre-scaled frequencies)
struct SeqProfile {
    int L = 0;
    // Layout: [h][i * 20 + r] = ptilde^{(h)}(i, r) / sqrt(p_bg[r])
    std::vector<float> div_freq[EvolutionaryModel::NH];
    // Layout: [i * 4 + f] = smoothed local structural propensity (zero-mean, unit-var)
    std::vector<float> sfeat;
    // Precomputed bond gap-open multipliers [0..L] from homolog-enriched loop propensity
    std::vector<double> g_bond;
};

inline SparseMatrix compute_scp_pair_posterior_ws(
    const SeqProfile& px,
    const SeqProfile& py,
    const EvolutionaryModel& model,
    FBWorkspace& ws,
    bool skip_h0 = false
) {
    const int Lx = px.L;
    const int Ly = py.L;
    SparseMatrix out;
    out.rows = Lx;
    out.cols = Ly;
    out.row_ptr.assign(Lx + 1, 0);
    if (Lx == 0 || Ly == 0) {
        out.row_sum.assign(Lx, 0.0f);
        return out;
    }

    ws.ensure(Lx, Ly);
    std::copy_n(px.g_bond.data(), Lx + 1, ws.gx.data());
    std::copy_n(py.g_bond.data(), Ly + 1, ws.gy.data());

    TransducerParams hmm_tp;
    hmm_tp.eps_over   = 0.9985;
    hmm_tp.eps_both   = 0.935;
    hmm_tp.tau_start  = 1.0;
    hmm_tp.tau_end    = 1.0;
    hmm_tp.log_z_null = -1e300;

    const double d1 = 0.016;
    const double d2 = 0.0022;
    hmm_tp.t_MM   = 1.0;
    hmm_tp.d_sum  = d1 + d2;
    hmm_tp.t_MG1  = d1;
    hmm_tp.t_G1G1 = 0.74;
    hmm_tp.t_X1Y1 = 0.02;
    hmm_tp.t_G1M  = 1.0 - hmm_tp.t_G1G1 - 0.5 * hmm_tp.t_X1Y1;

    hmm_tp.t_MG2  = d2;
    hmm_tp.t_G2G2 = 0.978;
    hmm_tp.t_X2Y2 = 0.003;
    hmm_tp.t_G2M  = 1.0 - hmm_tp.t_G2G2 - 0.5 * hmm_tp.t_X2Y2;

    const float gamma_s = 0.055f;
    for (int i = 0; i < Lx; ++i) {
        const float* __restrict sx_f = px.sfeat.data() + static_cast<size_t>(i) * 4;
        double* __restrict sm_row = ws.scp_sm.data() + static_cast<size_t>(i) * Ly;
        const float sx0 = sx_f[0], sx1 = sx_f[1], sx2 = sx_f[2], sx3 = sx_f[3];
        for (int j = 0; j < Ly; ++j) {
            const float* __restrict sy_f = py.sfeat.data() + static_cast<size_t>(j) * 4;
            float dot = 0.25f * (sx0 * sy_f[0] + sx1 * sy_f[1] + sx2 * sy_f[2] + sx3 * sy_f[3]);
            dot = std::clamp(dot, -2.5f, 2.5f);
            float x = gamma_s * dot - 0.0020f;
            // Exact to <3e-6 on |x| <= 0.14
            sm_row[j] = static_cast<double>(1.0f + x * (1.0f + x * (0.5f + x * 0.16666667f)));
        }
    }

    double log_Z_h[EvolutionaryModel::NH];
    const int h_start = skip_h0 ? 1 : 0;
    if (skip_h0) log_Z_h[0] = -1e300;
    for (int h = h_start; h < EvolutionaryModel::NH; ++h) {
        const float* __restrict dx = px.div_freq[h].data();
        const float* __restrict dy = py.div_freq[h].data();
        double* __restrict save_c = (h == 1) ? ws.scp_c1.data() : ((h == 2) ? ws.scp_c2.data() : nullptr);
        for (int i = 0; i < Lx; ++i) {
            const float* __restrict xrow = dx + static_cast<size_t>(i) * 20;
            const double* __restrict sm_row = ws.scp_sm.data() + static_cast<size_t>(i) * Ly;
            double* __restrict wr = ws.w_dense.data() + static_cast<size_t>(i) * Ly;
            double* __restrict sr = save_c ? (save_c + static_cast<size_t>(i) * Ly) : nullptr;
            for (int j = 0; j < Ly; ++j) {
                const float* __restrict yrow = dy + static_cast<size_t>(j) * 20;
                float coemit = 0.0f;
                #pragma omp simd reduction(+:coemit)
                for (int r = 0; r < 20; ++r) coemit += xrow[r] * yrow[r];
                double v = std::max(1e-8, static_cast<double>(coemit) * sm_row[j]);
                wr[j] = v;
                if (sr) sr[j] = v;
            }
        }
        log_Z_h[h] = forward_backward_5state_ws(Lx, Ly, hmm_tp, ws, ws.post_h[h].data());
    }

    const double prior_h[3] = {0.20, 0.45, 0.35};
    const double eta = 0.35;
    double max_lz = std::max({log_Z_h[0], log_Z_h[1], log_Z_h[2]});
    double wh[3], wsum = 0.0;
    for (int h = 0; h < 3; ++h) {
        wh[h] = prior_h[h] * std::exp(eta * (log_Z_h[h] - max_lz));
        wsum += wh[h];
    }
    for (int h = 0; h < 3; ++h) wh[h] /= wsum;

    // Subcritical Boltzmann Partition Function using HHsearch-style profile co-emission log-odds
    TransducerParams pf_tp;
    const double beta_pf = 0.36;
    const double pf_shift = 0.35;
    const double half_inv_lam = 0.5 / model.lam;
    pf_tp.eps_over   = 0.9985;
    pf_tp.eps_both   = 0.935;
    pf_tp.tau_start  = 1.0;
    pf_tp.tau_end    = 1.0;
    pf_tp.log_z_null = -1e300;

    pf_tp.t_MM   = std::exp(beta_pf * (-0.12));
    pf_tp.d_sum  = 0.0;
    pf_tp.t_MG1  = std::exp(beta_pf * (-10.5 - 0.85));
    pf_tp.t_G1G1 = std::exp(beta_pf * (-0.85));
    pf_tp.t_X1Y1 = std::exp(beta_pf * (-3.5 - 0.85));
    pf_tp.t_G1M  = 1.0;

    pf_tp.t_MG2  = std::exp(beta_pf * (-17.5 - 0.12));
    pf_tp.t_G2G2 = std::exp(beta_pf * (-0.12));
    pf_tp.t_X2Y2 = std::exp(beta_pf * (-2.0 - 0.12));
    pf_tp.t_G2M  = 1.0;

    const size_t total_cells = static_cast<size_t>(Lx) * static_cast<size_t>(Ly);
    const double* __restrict c1p = ws.scp_c1.data();
    const double* __restrict c2p = ws.scp_c2.data();
    double* __restrict wd = ws.w_dense.data();
    const double p_exp = beta_pf * half_inv_lam;
    const double beta_shift = beta_pf * pf_shift;
    for (size_t idx = 0; idx < total_cells; ++idx) {
        wd[idx] = std::exp(p_exp * std::log(c1p[idx] * c2p[idx]) - beta_shift);
    }
    forward_backward_5state_ws(Lx, Ly, pf_tp, ws, ws.post_pf.data());

    const float w0 = skip_h0 ? 0.0f : static_cast<float>(wh[0]);
    const float w1 = static_cast<float>(wh[1]);
    const float w2 = static_cast<float>(wh[2]);
    const float* __restrict p0 = ws.post_h[0].data();
    const float* __restrict p1 = ws.post_h[1].data();
    const float* __restrict p2 = ws.post_h[2].data();
    const float* __restrict ppf = ws.post_pf.data();

    out.col_idx.reserve(static_cast<size_t>(Lx) * 4);
    out.val.reserve(static_cast<size_t>(Lx) * 4);

    for (int i = 0; i < Lx; ++i) {
        const size_t base = static_cast<size_t>(i) * static_cast<size_t>(Ly);
        for (int j = 0; j < Ly; ++j) {
            float p_hmm = (skip_h0 ? 0.0f : (w0 * p0[base + j])) + w1 * p1[base + j] + w2 * p2[base + j];
            float pf    = ppf[base + j];
            float p     = std::sqrt(0.60f * p_hmm * p_hmm + 0.40f * pf * pf);
            if (p >= POST_CUTOFF) {
                out.col_idx.push_back(j);
                out.val.push_back(p);
            }
        }
        out.row_ptr[i + 1] = static_cast<int>(out.col_idx.size());
    }
    out.compute_marginals();
    return out;
}

} // namespace chorus
