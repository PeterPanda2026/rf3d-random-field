"""
benchmark_efficiency.py -- Computational cost of the rf3d simulators.

Measures (wall-clock, best of repeats) and fits power laws t ~ N^p:

  1. Circulant embedding (CE), unconditional: set-up and time per
     realisation vs number of grid nodes N, single-threaded and
     multi-threaded FFT; memory of the embedding.
  2. Cholesky (covariance-matrix decomposition) for comparison: set-up
     (matrix assembly + factorisation) and time per realisation; memory N^2.
  3. Conditional simulation: extra cost vs number of borehole data n_d
     (set-up, per realisation, and exact kriging-variance map).

Writes results/efficiency_report.md and results/efficiency_scaling.png.

    python benchmark_efficiency.py            (about 5-10 min)
    python benchmark_efficiency.py --quick    (smaller sizes)
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import scipy

import rf3d

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")


def best_time(fn, repeat=3, min_total=1.0, max_calls=50):
    """Best-of-`repeat` mean time of fn(), calling it enough times per repeat."""
    t0 = time.perf_counter()
    fn()
    t1 = time.perf_counter() - t0
    calls = int(np.clip(min_total / max(t1, 1e-6) / repeat, 1, max_calls))
    best = np.inf
    for _ in range(repeat):
        t0 = time.perf_counter()
        for _ in range(calls):
            fn()
        best = min(best, (time.perf_counter() - t0) / calls)
    return best


def fit_power(N, t):
    N, t = np.asarray(N, float), np.asarray(t, float)
    return np.polyfit(np.log(N), np.log(t), 1)[0]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(argv)
    os.makedirs(OUT, exist_ok=True)
    cov = rf3d.Separable(1.0, (10.0, 10.0, 2.0), "snx")
    sp = (0.5, 0.5, 0.25)
    lines = []

    def log(s=""):
        print(s, flush=True)
        lines.append(s)

    log("# rf3d computational efficiency\n")
    log(f"* machine: {os.cpu_count()} logical CPUs")
    log(f"* python {sys.version.split()[0]}, numpy {np.__version__}, "
        f"scipy {scipy.__version__}")
    log("* model: separable Markov, theta = (10, 10, 2) m, spacing (0.5, 0.5, 0.25) m")
    log("* times are wall-clock, best of 3 repeats\n")

    # ---------------------------------------------------------------- CE --
    sizes = [16, 24, 32, 48, 64, 96] if a.quick else [16, 24, 32, 48, 64, 96, 128]
    log("## 1. Circulant embedding (unconditional)\n")
    log("| grid | N nodes | embedding M | set-up (s) | per realisation, 1 thread (s) "
        "| per realisation, all threads (s) | realisations / s | embedding memory (MB) |")
    log("|---|---|---|---|---|---|---|---|")
    ce_rows = []
    for n in sizes:
        shape = (n, n, n // 2)
        N = int(np.prod(shape))
        t0 = time.perf_counter()
        ce = rf3d.CirculantEmbedding(cov, shape, sp, workers=-1)
        t_set = time.perf_counter() - t0
        M = int(np.prod(ce.embedding_shape))
        rng = np.random.default_rng(0)
        ce.workers = 1
        # sample() alternates a new FFT and the cached twin: time pairs
        t1 = best_time(lambda: (ce.sample(rng), ce.sample(rng))) / 2
        ce.workers = -1
        tm = best_time(lambda: (ce.sample(rng), ce.sample(rng))) / 2
        mem = (ce._sqrt_lam.nbytes + 2 * 16 * M) / 2 ** 20   # spectrum + work
        ce_rows.append((N, M, t_set, t1, tm, mem))
        log(f"| {shape} | {N:,} | {M:,} | {t_set:.3f} | {t1:.4f} | {tm:.4f} | "
            f"{1/tm:.1f} | {mem:.0f} |")
        del ce
    ce_rows = np.array(ce_rows)
    big = ce_rows[:, 0] >= 2e4
    p_ce1 = fit_power(ce_rows[big, 0], ce_rows[big, 3])
    p_cem = fit_power(ce_rows[big, 0], ce_rows[big, 4])
    log(f"\nFitted scaling (N >= 2e4): per realisation ~ N^{p_ce1:.2f} (1 thread), "
        f"N^{p_cem:.2f} (all threads); theory O(M log M) with M ~ 8N.")
    log(f"Multi-threading speed-up at the largest grid: "
        f"{ce_rows[-1, 3] / ce_rows[-1, 4]:.1f}x.")
    log("Note: one complex FFT yields two independent realisations, so the "
        "per-realisation time is half the FFT time.\n")

    # ---------------------------------------------------------- Cholesky --
    csizes = [6, 8, 10, 12, 14] if a.quick else [6, 8, 10, 12, 14, 16]
    log("## 2. Cholesky decomposition (reference method)\n")
    log("| grid | N nodes | set-up (s) | per realisation (s) | matrix memory (MB) "
        "| CE per realisation, same grid (s) |")
    log("|---|---|---|---|---|---|")
    ch_rows = []
    for n in csizes:
        shape = (n, n, n)
        N = int(np.prod(shape))
        t0 = time.perf_counter()
        ch = rf3d.CholeskySimulator(cov, shape, sp)
        t_set = time.perf_counter() - t0
        rng = np.random.default_rng(0)
        t_r = best_time(lambda: ch.samples(50, rng), min_total=0.5) / 50
        ce = rf3d.CirculantEmbedding(cov, shape, sp)
        t_ce = best_time(lambda: (ce.sample(rng), ce.sample(rng)), min_total=0.5) / 2
        ch_rows.append((N, t_set, t_r, ch.C.nbytes / 2 ** 20, t_ce))
        log(f"| {shape} | {N:,} | {t_set:.3f} | {t_r:.2e} | "
            f"{ch.C.nbytes/2**20:.0f} | {t_ce:.2e} |")
        del ch
    ch_rows = np.array(ch_rows)
    p_chs = fit_power(ch_rows[-4:, 0], ch_rows[-4:, 1])
    p_chr = fit_power(ch_rows[-4:, 0], ch_rows[-4:, 2])
    N_big = ce_rows[-1, 0]
    t_ext = ch_rows[-1, 1] * (N_big / ch_rows[-1, 0]) ** 3
    log(f"\nFitted scaling: set-up ~ N^{p_chs:.2f}, per realisation ~ N^{p_chr:.2f} "
        f"(theory N^3 and N^2; at these small N the O(N^2) matrix assembly still "
        f"dominates the set-up, so the N^3 factorisation term is not yet visible).")
    log(f"Extrapolated to the largest CE grid (N = {int(N_big):,}): Cholesky "
        f"needs {N_big**2*8/2**40:.1f} TiB for the matrix and ~{t_ext/86400:.0f} "
        f"days of factorisation (N^3 extrapolation), vs {ce_rows[-1, 2]:.1f} s "
        f"set-up and {ce_rows[-1, 4]:.2f} s per realisation for CE.\n")

    # ------------------------------------------------------- conditional --
    shape = (48, 48, 24) if a.quick else (64, 64, 32)
    nds = [10, 50, 200, 500, 1000] if a.quick else [10, 50, 200, 500, 1000, 2000]
    log(f"## 3. Conditional simulation, grid {shape} "
        f"(N = {int(np.prod(shape)):,})\n")
    rf = rf3d.RandomField3D(cov, shape, sp)
    rng = np.random.default_rng(0)
    t_unc = best_time(lambda: (rf.generator.sample(rng), rf.generator.sample(rng))) / 2
    log(f"Unconditional realisation on this grid: {t_unc:.4f} s\n")
    log("| data n_d | set-up (s) | per conditional realisation (s) | overhead vs "
        "unconditional | exact kriging-variance map (s) |")
    log("|---|---|---|---|---|")
    cd_rows = []
    zmax = shape[2] - 1
    for nd in nds:
        # boreholes of 25 data each on a regular plan grid
        nbh = int(np.ceil(nd / 25))
        side = int(np.ceil(np.sqrt(nbh)))
        pts = []
        for b in range(nbh):
            i = (b % side + 0.5) / side * (shape[0] - 1)
            j = (b // side + 0.5) / side * (shape[1] - 1)
            for k in np.linspace(0, zmax, 25):
                pts.append([round(i) * sp[0], round(j) * sp[1], round(k) * sp[2]])
        pts = np.unique(np.array(pts), axis=0)[:nd]
        vals = rng.standard_normal(len(pts))
        t0 = time.perf_counter()
        crf = rf3d.ConditionalRandomField(rf, pts, vals, nugget=1e-6)
        t_set = time.perf_counter() - t0
        t_c = best_time(lambda: (crf.sample_gaussian(rng), crf.sample_gaussian(rng))) / 2
        if nd <= 500:
            t0 = time.perf_counter()
            crf.kriging_variance()
            t_kv = f"{time.perf_counter() - t0:.2f}"
        else:
            t_kv = "skipped (O(N n_d^2))"
        cd_rows.append((crf.n_data, t_set, t_c))
        log(f"| {crf.n_data} | {t_set:.3f} | {t_c:.4f} | {t_c/t_unc:.2f}x | {t_kv} |")
    cd_rows = np.array(cd_rows)
    log("\nPer conditional realisation = one unconditional FFT realisation + one "
        "real FFT convolution (kriging of the residual) + an O(n_d^2) solve. "
        "Dense kriging would instead need an N x n_d matrix "
        f"({np.prod(shape)*nds[-1]*8/2**30:.1f} GB for n_d = {nds[-1]}).")

    # --------------------------------------------------------------- figure --
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(1, 2, figsize=(11, 4))
        ax = axs[0]
        ax.loglog(ce_rows[:, 0], ce_rows[:, 3], "o-", label="CE per realisation, 1 thread")
        ax.loglog(ce_rows[:, 0], ce_rows[:, 4], "s-", label="CE per realisation, all threads")
        ax.loglog(ce_rows[:, 0], ce_rows[:, 2], "^--", label="CE set-up")
        ax.loglog(ch_rows[:, 0], ch_rows[:, 1], "v-", label="Cholesky set-up")
        ax.loglog(ch_rows[:, 0], ch_rows[:, 2], "d-", label="Cholesky per realisation")
        Nr = np.logspace(2.3, 6.5, 20)
        ax.loglog(Nr, ch_rows[-1, 1] * (Nr / ch_rows[-1, 0]) ** 3, "k:", lw=0.8,
                  label=r"$N^3$ guide")
        ax.loglog(Nr, ce_rows[-1, 4] * (Nr / ce_rows[-1, 0]), "k--", lw=0.8,
                  label=r"$N$ guide")
        ax.set_ylim(1e-6, 1e3)
        ax.set_xlabel("number of grid nodes N")
        ax.set_ylabel("time (s)")
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=7)
        ax = axs[1]
        ax.plot(cd_rows[:, 0], cd_rows[:, 2] / t_unc, "o-")
        ax.set_xlabel("number of conditioning data $n_d$")
        ax.set_ylabel("conditional / unconditional time")
        ax.set_title(f"grid {shape}", fontsize=9)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, "efficiency_scaling.png"), dpi=130)
    except ImportError:
        pass

    with open(os.path.join(OUT, "efficiency_report.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
