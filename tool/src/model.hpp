#pragma once
#include "fasta.hpp"
#include <algorithm>
#include <cmath>

namespace chorus {

// Standard NCBI BLOSUM62 in ARNDCQEGHILKMFPSTWYV order
static const int BLOSUM62[20][20] = {
    { 4,-1,-2,-2, 0,-1,-1, 0,-2,-1,-1,-1,-1,-2,-1, 1, 0,-3,-2, 0},
    {-1, 5, 0,-2,-3, 1, 0,-2, 0,-3,-2, 2,-1,-3,-2,-1,-1,-3,-2,-3},
    {-2, 0, 6, 1,-3, 0, 0, 0, 1,-3,-3, 0,-2,-3,-2, 1, 0,-4,-2,-3},
    {-2,-2, 1, 6,-3, 0, 2,-1,-1,-3,-4,-1,-3,-3,-1, 0,-1,-4,-3,-3},
    { 0,-3,-3,-3, 9,-3,-4,-3,-3,-1,-1,-3,-1,-2,-3,-1,-1,-2,-2,-1},
    {-1, 1, 0, 0,-3, 5, 2,-2, 0,-3,-2, 1, 0,-3,-1, 0,-1,-2,-1,-2},
    {-1, 0, 0, 2,-4, 2, 5,-2, 0,-3,-3, 1,-2,-3,-1, 0,-1,-3,-2,-2},
    { 0,-2, 0,-1,-3,-2,-2, 6,-2,-4,-4,-2,-3,-3,-2, 0,-2,-2,-3,-3},
    {-2, 0, 1,-1,-3, 0, 0,-2, 8,-3,-3,-1,-2,-1,-2,-1,-2,-2, 2,-3},
    {-1,-3,-3,-3,-1,-3,-3,-4,-3, 4, 2,-3, 1, 0,-3,-2,-1,-3,-1, 3},
    {-1,-2,-3,-4,-1,-2,-3,-4,-3, 2, 4,-2, 2, 0,-3,-2,-1,-2,-1, 1},
    {-1, 2, 0,-1,-3, 1, 1,-2,-1,-3,-2, 5,-1,-3,-1, 0,-1,-3,-2,-2},
    {-1,-1,-2,-3,-1, 0,-2,-3,-2, 1, 2,-1, 5, 0,-2,-1,-1,-1,-1, 1},
    {-2,-3,-3,-3,-2,-3,-3,-3,-1, 0, 0,-3, 0, 6,-4,-2,-2, 1, 3,-1},
    {-1,-2,-2,-1,-3,-1,-1,-2,-2,-3,-3,-1,-2,-4, 7,-1,-1,-4,-3,-2},
    { 1,-1, 1, 0,-1, 0, 0, 0,-1,-2,-2, 0,-1,-2,-1, 4, 1,-3,-2,-2},
    { 0,-1, 0,-1,-1,-1,-1,-2,-2,-1,-1,-1,-1,-2,-1, 1, 5,-2,-2, 0},
    {-3,-3,-4,-4,-2,-2,-3,-2,-2,-3,-2,-3,-1, 1,-4,-3,-2,11, 2,-3},
    {-2,-2,-2,-3,-2,-1,-2,-3, 2,-1,-1,-2,-1, 3,-3,-2,-2, 2, 7,-1},
    { 0,-3,-3,-3,-1,-2,-2,-3,-3, 3, 1,-2, 1,-1,-2,-2, 0,-3,-1, 4}
};

// LG (Le & Gascuel 2008) stationary amino acid frequencies
static const double BG_FREQ[20] = {
    0.079066, 0.055941, 0.041977, 0.053052, 0.012937,
    0.040767, 0.071586, 0.057337, 0.022355, 0.062157,
    0.099081, 0.064600, 0.022951, 0.042302, 0.044040,
    0.061197, 0.053287, 0.012066, 0.034155, 0.069147
};

// Raw biophysical scales (ARNDCQEGHILKMFPSTWYV): Hydrophobicity (KD), Alpha, Beta, Turn (Chou-Fasman/Levitt)
static const double RAW_STRUCT_SCALES[4][20] = {
    { 1.8,-4.5,-3.5,-3.5, 2.5,-3.5,-3.5,-0.4,-3.2, 4.5, 3.8,-3.9, 1.9, 2.8,-1.6,-0.8,-0.7,-0.9,-1.3, 4.2},
    {1.42,0.98,0.67,1.01,0.70,1.11,1.51,0.57,1.00,1.08,1.21,1.16,1.45,1.13,0.57,0.77,0.83,1.08,0.69,1.06},
    {0.83,0.93,0.89,0.54,1.19,1.10,0.37,0.75,0.87,1.60,1.30,0.74,1.05,1.38,0.55,0.75,1.19,1.37,1.47,1.70},
    {0.66,0.95,1.56,1.46,1.19,0.98,0.74,1.56,0.95,0.47,0.59,1.01,0.60,0.60,1.52,1.43,0.96,0.96,1.14,0.50}
};

inline void jacobi_eigen_20(double A[20][20], double evals[20], double V[20][20]) {
    for (int i = 0; i < 20; ++i)
        for (int j = 0; j < 20; ++j) V[i][j] = (i == j) ? 1.0 : 0.0;

    for (int iter = 0; iter < 100; ++iter) {
        double max_off = 0.0;
        int p = 0, q = 1;
        for (int i = 0; i < 20; ++i) {
            for (int j = i + 1; j < 20; ++j) {
                if (std::abs(A[i][j]) > max_off) {
                    max_off = std::abs(A[i][j]);
                    p = i; q = j;
                }
            }
        }
        if (max_off < 1e-15) break;
        double diff = A[q][q] - A[p][p];
        double t;
        if (std::abs(A[p][q]) < 1e-30 * std::abs(diff)) {
            t = A[p][q] / diff;
        } else {
            double phi = diff / (2.0 * A[p][q]);
            t = 1.0 / (std::abs(phi) + std::sqrt(phi * phi + 1.0));
            if (phi < 0.0) t = -t;
        }
        double c = 1.0 / std::sqrt(t * t + 1.0);
        double s = t * c;
        double tau = s / (1.0 + c);
        double h = t * A[p][q];
        A[p][p] -= h;
        A[q][q] += h;
        A[p][q] = A[q][p] = 0.0;
        for (int j = 0; j < 20; ++j) {
            if (j != p && j != q) {
                double g = A[p][j];
                double hh = A[q][j];
                A[p][j] = A[j][p] = g - s * (hh + g * tau);
                A[q][j] = A[j][q] = hh + s * (g - hh * tau);
            }
        }
        for (int j = 0; j < 20; ++j) {
            double g = V[j][p];
            double hh = V[j][q];
            V[j][p] = g - s * (hh + g * tau);
            V[j][q] = hh + s * (g - hh * tau);
        }
    }
    for (int i = 0; i < 20; ++i) evals[i] = A[i][i];
}

struct EvolutionaryModel {
    static constexpr int NH = 3;
    double lam = 0.316;
    double p_bg[AA_EXT];
    double log_odds[NH][AA_EXT][AA_EXT];
    double hmm_odds[NH][AA_EXT][AA_EXT];
    double trans_half[NH][20][20];       // P_{tau_h / 2}(b -> r) for exact spectral profile pseudocounts
    double pf_exp[AA_EXT][AA_EXT];
    double struct_feat[4][AA_EXT];       // Zero-mean, unit-variance structural propensities under p_bg
    double loop_prop[AA_EXT];            // Positive in G/P/D/N/S turns, negative in buried I/V/L/F/W cores

    void init() {
        double psum = 0.0;
        for (int i = 0; i < 20; ++i) psum += BG_FREQ[i];
        for (int i = 0; i < 20; ++i) p_bg[i] = BG_FREQ[i] / psum;
        p_bg[20] = 0.0;

        // Standardize biophysical structural features under p_bg
        for (int f = 0; f < 4; ++f) {
            double mean = 0.0;
            for (int i = 0; i < 20; ++i) mean += p_bg[i] * RAW_STRUCT_SCALES[f][i];
            double var = 0.0;
            for (int i = 0; i < 20; ++i) {
                double d = RAW_STRUCT_SCALES[f][i] - mean;
                var += p_bg[i] * d * d;
            }
            double inv_sd = 1.0 / std::sqrt(std::max(1e-12, var));
            for (int i = 0; i < 20; ++i) {
                struct_feat[f][i] = (RAW_STRUCT_SCALES[f][i] - mean) * inv_sd;
            }
            struct_feat[f][20] = 0.0;
        }
        for (int i = 0; i < 20; ++i) {
            loop_prop[i] = 0.55 * struct_feat[3][i] - 0.45 * struct_feat[0][i];
        }
        loop_prop[20] = 0.0;

        // Helper to build Sinkhorn-equilibrated symmetric Markov eigensystem from an empirical score matrix
        auto build_spectral = [&](const int M[20][20], double& out_lam, double evals[20], double V[20][20]) {
            double lo = 0.05, hi = 0.8;
            for (int it = 0; it < 60; ++it) {
                double mid = 0.5 * (lo + hi);
                double s = 0.0;
                for (int i = 0; i < 20; ++i)
                    for (int j = 0; j < 20; ++j)
                        s += p_bg[i] * p_bg[j] * std::exp(mid * 0.5 * (M[i][j] + M[j][i]));
                if (s > 1.0) hi = mid; else lo = mid;
            }
            out_lam = 0.5 * (lo + hi);

            double K[20][20], u[20];
            for (int i = 0; i < 20; ++i) {
                u[i] = p_bg[i];
                for (int j = 0; j < 20; ++j) K[i][j] = std::exp(out_lam * 0.5 * (M[i][j] + M[j][i]));
            }
            for (int it = 0; it < 200; ++it) {
                for (int i = 0; i < 20; ++i) {
                    double denom = 0.0;
                    for (int j = 0; j < 20; ++j) denom += K[i][j] * u[j];
                    u[i] = p_bg[i] / denom;
                }
            }
            double A[20][20];
            for (int i = 0; i < 20; ++i)
                for (int j = 0; j < 20; ++j)
                    A[i][j] = (u[i] * u[j] * K[i][j]) / std::sqrt(p_bg[i] * p_bg[j]);

            jacobi_eigen_20(A, evals, V);
            int max_k = 0;
            for (int k = 1; k < 20; ++k) if (evals[k] > evals[max_k]) max_k = k;
            evals[max_k] = 1.0;
        };

        double evals_b[20], V_b[20][20];
        build_spectral(BLOSUM62, lam, evals_b, V_b);

        const double taus[NH] = {0.55, 1.05, 1.75};
        for (int h = 0; h < NH; ++h) {
            const double tau = taus[h];
            for (int i = 0; i < 20; ++i) {
                double rsum = 0.0;
                for (int j = 0; j < 20; ++j) {
                    double a_ij = 0.0;
                    double a_half = 0.0;
                    for (int k = 0; k < 20; ++k) {
                        double ek = std::max(1e-6, evals_b[k]);
                        a_ij   += V_b[i][k] * std::pow(ek, tau)       * V_b[j][k];
                        a_half += V_b[i][k] * std::pow(ek, 0.5 * tau) * V_b[j][k];
                    }
                    double odds = std::max(1e-8, a_ij / std::sqrt(p_bg[i] * p_bg[j]));
                    hmm_odds[h][i][j] = odds;
                    log_odds[h][i][j] = std::log(odds) / lam;

                    double tr = std::max(1e-10, a_half * std::sqrt(p_bg[j] / p_bg[i]));
                    trans_half[h][i][j] = tr;
                    rsum += tr;
                }
                for (int j = 0; j < 20; ++j) trans_half[h][i][j] /= rsum;
            }
            for (int i = 0; i <= 20; ++i) {
                hmm_odds[h][i][20] = hmm_odds[h][20][i] = 1.0;
                log_odds[h][i][20] = log_odds[h][20][i] = 0.0;
            }
        }

        const double beta_pf = 0.36;
        const double pf_shift = 0.35;
        for (int i = 0; i < 20; ++i) {
            for (int j = 0; j < 20; ++j) {
                double s_mid = 0.5 * (log_odds[1][i][j] + log_odds[2][i][j]);
                pf_exp[i][j] = std::exp(beta_pf * (s_mid - pf_shift));
            }
            pf_exp[i][20] = pf_exp[20][i] = std::exp(beta_pf * (-pf_shift));
        }
        pf_exp[20][20] = std::exp(beta_pf * (-pf_shift));
    }
};

} // namespace chorus
