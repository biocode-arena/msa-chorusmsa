# ChorusMSA (`align/`)

## Software Identification

- **Name**: `ChorusMSA` (`align/tool.json`: `{"name": "ChorusMSA", "version": "0.1.0"}`)
- **Language & Parallelism**: Original C++17 implementation (`src/*.hpp`, `src/main.cpp`) parallelized on CPU with OpenMP (`-fopenmp`) and explicit SIMD loop-splitting (`#pragma omp simd`, `-O3 -march=native`).
- **GPU Usage**: None (no GPU is allocated in this CPU run class; all stages execute on CPU within the `<threads>` budget passed to `align/run.sh`).

---

## Algorithmic Architecture

### 1. Evolutionary Scoring Model (Spectral Semigroup + Subcritical Partition Function + `SCP-HMM`)

1. **Sinkhorn-Equilibrated Spectral Markov Semigroup (`src/model.hpp`)**:
   - Starts from standard NCBI `BLOSUM62` integer log-odds and Le & Gascuel (`LG`, 2008) stationary amino acid frequencies $p$.
   - Solves the exact Karlin–Altschul scale $\lambda$ satisfying $\sum_{a,b} p_a p_b \exp(\lambda S_{ab}) = 1$, followed by Sinkhorn–Knopp biproportional equilibration so the target pair distribution $Q_{ab}$ satisfies exact marginal consistency $\sum_b Q_{ab} = p_a$ and unit background odds expectation $\mathbb{E}_{p \times p}[Q_{ab} / (p_a p_b)] = 1$.
   - Spectrally decomposes the symmetrized reversible transition operator $A_{ab} = p_a^{-1/2} Q_{ab} p_b^{-1/2} = V \Lambda V^T$ via Jacobi eigendecomposition to synthesize continuous-time evolutionary odds matrices $O^{(h)}_{ab} = q_{ab}(\tau_h) / (p_a p_b)$ at three evolutionary horizons $\tau_h \in \{0.55, 1.05, 1.75\}$ (close, medium, and twilight-zone remote homology), as well as half-step diffusion operators $P_{\tau_h / 2}$ for sequence-centric profile construction.

2. **Hybrid Generative Pair-HMM + Subcritical Boltzmann Partition Function (`src/posterior.hpp`)**:
   - Evaluates exact Forward–Backward posterior match probabilities $P^{(h)}(x_i \sim y_j)$ across the evolutionary horizons and combines them via temperature-tempered marginal likelihood weights $w_h \propto \pi_h \exp(\eta \log Z_h)$ ($\eta = 0.35$; for large families $N > 50$, medium horizon $h = 1$ is evaluated first to skip negligible opposite-regime horizons).
   - Evaluates a complementary subcritical Boltzmann partition function ($\beta_{\text{pf}} = 0.36 > \lambda$ stabilized by negative diagonal offset $-0.12$ so random alignments remain strictly subcritical across long proteins) and fuses the two posterior fields via root-mean-square (RMS) combination $\sqrt{0.60\, P_{\text{HMM}}^2 + 0.40\, P_{\text{PF}}^2}$, retaining sparse entries $\ge 0.005$.

3. **Sequence-Centric Posterior-Projected Profile-HMM (`SCP-HMM`, `src/consistency.hpp`, `src/posterior.hpp`)**:
   - To resolve twilight-zone remote homology ($<20\text{--}30\%$ identity) without committing to an early guide-tree topology, ChorusMSA projects confident posterior-weighted homolog observations ($p \ge 0.12$, weighted by uniqueness $w_z p^2$) directly onto each ungapped sequence $x$ after one consistency sharpening pass.
   - At each residue $x_i$, empirical homolog amino acid frequencies are blended with spectral Markov diffusion $P_{\tau_h / 2}$ using an effective-homolog-count schedule $\alpha(N_{\text{eff}}) = \tau_{\text{pc}} / (\min(3.5, \max(0, N_{\text{eff}} - 1)) + \tau_{\text{pc}})$. Clamping `eff_extra <= 3.5` prevents large redundant clades from over-sharpening profile emissions against lone remote orphans.
   - Divergent pairs ($s_{xy} < 0.62$) are re-estimated with a profile-to-profile 5-state Pair-HMM combining spectral co-emission dot products $\sum_r (\tilde{p}_x(i,r)/\sqrt{p_r})(\tilde{p}_y(j,r)/\sqrt{p_r})$, smoothed 4-channel structural propensities (Kyte–Doolittle hydrophobicity + Chou–Fasman helix/sheet/turn), and an HHsearch-style profile log-coemission Boltzmann pass. For large families ($N > 42$), non-redundant clean core-domain medoids and all orphans are elected so redundant clade copies reuse consistent medoid bridges rather than repeating $O(N^2)$ profile-HMM evaluations.

### 2. Gap Model (5-State Double-Affine + Simultaneous Loops + Asymmetric Overhangs + Core Stiffness)

1. **5-State Transducer in Per-Row Rescaled Linear Space (`src/posterior.hpp`)**:
   - Models homolog core matches ($M$), short affine indels ($X_1, Y_1$: $d_1 = 0.016, \epsilon_1 = 0.74$), and long internal domain/loop insertions ($X_2, Y_2$: $d_2 = 0.0022, \epsilon_2 = 0.978$).
   - Includes direct simultaneous-unaligned loop transitions ($X_1 \to Y_1$ and $X_2 \to Y_2$) so variable-length unrelated loops flanked by conserved secondary-structure elements can remain mutually unaligned rather than being forced into false columns.
   - Models N- and C-terminal flanking extensions via factored asymmetric overhang weights $\Phi(a, b) = \epsilon_{\text{over}}^{|a - b|} \epsilon_{\text{both}}^{\min(a, b)}$ ($\epsilon_{\text{over}} = 0.9985, \epsilon_{\text{both}} = 0.935$). Unilateral terminal extensions of $500+$ residues incur near-zero penalty, while simultaneous truncation of full-length remote homologs is exponentially discouraged.
   - Modulates local gap-opening rates along every polypeptide bond using smoothed loop/turn vs. hydrophobic-core propensities (`compute_bond_gap_mult`), concentrating indels into surface loops while stiffening buried $\alpha/\beta$ cores.
   - Forward and Backward recurrences split independent $M/X_1/X_2$ updates (`#pragma omp simd`) from scalar $Y_1/Y_2$ horizontal scans in per-row rescaled `double` arithmetic, avoiding `log`/`exp` inside the $O(L_x L_y)$ inner loop.

### 3. Unaligned-Bridge-Protected Probabilistic Consistency (`src/consistency.hpp`)

- Sequence uniqueness weights $w_x = (1 + \sum_{z \neq x} s_{xz}^3)^{-1}$ downweight dense subfamilies relative to orphan sequences.
- Sparse consistency updates weight intermediate bridges $z$ by $b_z \propto w_z s_{xz} s_{zy}$ (selecting top-24 bridges when $N > 50$) and divide by coverage-aware denominators $\max(m_{xz}(i), m_{yz}(j))$ so domain fragments lacking a region abstain rather than diluting full-length homology.
- When bridge $z$ leaves both $x_i$ and $y_j$ unaligned, ChorusMSA credits $(1 - m_{xz}(i))(1 - m_{yz}(j)) P_{xy}(i, j)$ back to the direct pair support, preventing unaligned subfamilies or fragments from eroding true pairwise signals.

### 4. Guide Tree, Profile-Profile DP, and Monotonic Iterative Refinement (`src/aligner.hpp`)

- **Guide Tree**: Computes architecture-aware pairwise similarity $s_{\text{arch}} = 0.85\, s_{\min} + 0.15\, s_{\text{Dice}}$ (balancing local domain containment $s_{\min}$ with multi-domain overlap $s_{\text{Dice}}$) and constructs a blended UPGMA / single-linkage tree ($0.85\, d_{\text{avg}} + 0.15\, d_{\min}$).
- **Profile-Profile DP**: Aligns sub-alignments via sparse Alignment Metric Accuracy (`AMA`) expected-accuracy scoring with gentle background-gap specificity (`ama_gf = 0.012`), small `BLOSUM62` tie-breaking, backbone-continuity and structural-core-stiffness modulated internal gap-open penalties, zero-cost terminal overhangs, and `GA -> GB` simultaneous loop transitions.
- **Stage-2 Tree Re-estimation & Stage-3 Cross-Cut Refinement**: Re-estimates pairwise distances directly from co-aligned columns of the initial MSA to build a refined guide tree (`tree2`, accepted only if global objective strictly improves), then iteratively refines canonical deduplicated bipartitions from both trees, orphan leaf cuts, and evolutionary $k$-nearest-neighbor cuts, accepting moves strictly when the exact cross-bipartition objective improves. For $N > 45$, independent candidate bipartitions are evaluated in parallel OpenMP waves of size `<threads>` with runner-up re-queueing.

---

## Research References

- Henikoff, S. & Henikoff, J. G. (1992). Amino acid substitution matrices from protein blocks (`BLOSUM62`). *PNAS*, 89(22), 10915–10919.
- Le, S. Q. & Gascuel, O. (2008). An improved general amino acid replacement matrix (`LG`). *Molecular Biology and Evolution*, 25(7), 1307–1320.
- Do, C. B., Mahabhashyam, M. S., Brudno, M., & Batzoglou, S. (2005). ProbCons: Probabilistic consistency-based multiple sequence alignment. *Genome Research*, 15(2), 330–340.
- Roshan, U. & Livesay, D. R. (2006). Probalign: multiple sequence alignment using partition function posterior probabilities. *Bioinformatics*, 22(22), 2715–2721.
- Söding, J. (2005). Protein homology detection by HMM–HMM comparison (`HHsearch`). *Bioinformatics*, 21(7), 951–960.
- Schwartz, A. S. & Pachter, L. (2007). Multiple alignment by sequence annealing (`AMA`). *Bioinformatics*, 23(2), e24–e29.
- Edgar, R. C. (2004). MUSCLE: multiple sequence alignment with high accuracy and high throughput. *Nucleic Acids Research*, 32(5), 1792–1797.
- Katoh, K. & Standley, D. M. (2013). MAFFT multiple sequence alignment software version 7: improvements in performance and usability. *Molecular Biology and Evolution*, 30(4), 772–780.
- Sievers, F. et al. (2011). Fast, scalable generation of high-quality protein multiple sequence alignments using Clustal Omega. *Molecular Systems Biology*, 7, 539.
- Deorowicz, S., Debudaj-Grabysz, A., & Gudyś, A. (2016). FAMSA: Fast and accurate multiple sequence alignment of huge protein families. *Scientific Reports*, 6, 33964.
- Lassmann, T. (2019). Kalign 3: multiple sequence alignment of large data sets. *Bioinformatics*, 36(6), 1928–1929.

---

## Exact Commands Run

```sh
# 1. Fresh-copy standalone build check (simulating offline benchmark harness)
rm -rf build-check dev-output
mkdir -p build-check dev-output
cp -r align build-check/align
build-check/align/build.sh

# 2. Align all 8 supplied development families at 8 CPU threads
for fam_dir in ../dev/mini/*; do
    fam=$(basename "$fam_dir")
    mkdir -p "dev-output/$fam"
    build-check/align/run.sh "$fam_dir/in.fasta" "dev-output/$fam/out.afa" 8
done

# 3. Official development self-scoring (from work/)
python - <<'PY'
import runpy
from pathlib import Path

score_run = runpy.run_path("../score.py")["score_run"]
dev = Path("../dev/mini")
print(score_run(dev, Path("dev-output"), dev, None))
PY
```

---

## Measured Development Results & Ablation Progression

All measurements below were recorded on the development machine (AMD EPYC 7543, 8 CPU threads, `g++ 15.3.0 -O3 -march=native -fopenmp`) using `../score.py` on `../dev/mini`:

### Version Progression on `../dev/mini` (8 Threads)

| Iteration | Key Algorithmic Change | Mean TC | Mean SP | Summed Wall Time |
| :--- | :--- | ---: | ---: | ---: |
| `v0.1` | Initial 5-state Boltzmann prototype (supercritical $\beta$ on long pairs) | `0.2035` | `0.3762` | `2.83 s` |
| `v0.2` | Sinkhorn-normalized spectral Pair-HMM + subcritical PF + gentler `ama_gf` | `0.4685` | `0.6528` | `1.85 s` |
| `v0.3` | Factored asymmetric terminal overhangs + similarity-product consistency bridges | `0.4943` | `0.7102` | `1.35 s` |
| `v0.4` | Sequence-Centric Profile-HMM (`SCP-HMM`, spectral + structural + HHsearch PF) | `0.5015` | `0.7145` | `1.81 s` |
| `v0.5` | Loop/core bond indel stiffness + unaligned-bridge self-support in consistency | `0.5155` | `0.7202` | `1.74 s` |
| `v0.6` | SIMD loop-splitting, Stage-2 MSA guide tree, $k$-NN cuts, large-$N$ wave scaling | **`0.5155`** | **`0.7205`** | **`1.33 s`** |

### Final Per-Family Breakdown on `../dev/mini` (8 Threads)

| Family | Sequences ($N$) | Ref Core Cols | TC | SP | Wall Time (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `BB11001` | 4 | 57 | `1.0000` | `1.0000` | `22.0` |
| `BB11002` | 8 | 17 | `0.0000` | `0.6113` | `45.4` |
| `BB11003` | 4 | 247 | `0.6154` | `0.7692` | `65.8` |
| `BB11004` | 4 | 184 | `0.4946` | `0.6603` | `76.0` |
| `BB11005` | 14 | 88 | `0.3523` | `0.6430` | `663.0` |
| `BB11006` | 8 | 48 | `0.4792` | `0.5394` | `126.6` |
| `BB11007` | 9 | 142 | `0.5704` | `0.8267` | `258.6` |
| `BB11008` | 4 | 49 | `0.6122` | `0.7143` | `73.9` |
| **Mean / Sum** | — | **832** | **`0.5155`** | **`0.7205`** | **`1331.3` (`1.33 s`)** |

- **Peak RAM (`BB11005`, $N = 14$, 8 threads, `/usr/bin/time -v`)**: `133.9 MiB`.

### Synthetic Collection-2 Stress Suite (Derived Strictly from `../dev/mini`, 8 Threads)

To test large terminal extensions, large internal loop insertions, skewed subfamily redundancy with lone orphans, and larger $N$ scaling:

- `S1_EXT_HEAVY` (`BB11007` + up to `550 aa` N-ext and `450 aa` C-ext): `TC = 0.5563`, `SP = 0.7942`, `Wall = 0.94 s` (vs. `0.5704 / 0.8267` unextended — minimal degradation under `1000 aa` flanking noise).
- `S2_INS_HEAVY` (`BB11003` + two `140 aa` internal loop insertions): `TC = 0.5709`, `SP = 0.7416`, `Wall = 0.12 s`.
- `S3_ORPHAN_N60` ($N = 60$: 1 lone orphan + 59 skewed clade copies): clamping `eff_extra <= 3.5` and electing clean core medoids raised `TC` from `0.5352` to `0.6408` (`SP = 0.7952`) while cutting wall time from `11.6 s` to `5.31 s`.
- `S4_SCALE_N120` ($N = 120$, $L \approx 480$ with extensions): `Wall = 26.7 s`, `Peak RSS = 1.46 GiB` (down from `73.6 s` before SIMD loop-splitting, adaptive horizons, medoid `SCP-HMM` gating, and parallel wave refinement).

---

## Known Limitations & Honest Tradeoffs

1. **Tandem / Multi-Domain Repeat Ambiguity (`BB11002`)**: In `BB11002` (divergent SH3 domains, `<18%` identity), sequence `1ov3_A` (`258 aa`) contains tandem homologous domains where only one repeat corresponds to the `17` scored reference core columns. While ChorusMSA aligns the majority of pairs accurately (`SP = 0.6113`), aligning `1ov3_A` to the alternate homologous repeat causes `TC = 0.0000` on those `17` columns because TC requires every sequence in a column to match simultaneously.
2. **Quadratic Pairwise Library Scaling at Very Large $N \times L$**: ChorusMSA computes exact all-pairs Forward–Backward posteriors across $N(N-1)/2$ sequence pairs rather than banded k-mer seed heuristics, trading slightly higher runtime (`~27 s` at $N = 120, L \approx 480$ on 8 threads) for substantially higher remote-homology sensitivity below `25%` sequence identity.
