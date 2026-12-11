"""
verify_2d.py -- Verification, timing and demonstration of rf2d.py.

D1  Exactness: covariance reproduced by the embedding equals the target
    for all 10 models (deterministic, machine precision).
D2  Ensemble covariance vs theory along x, z and the diagonal, 10 models.
D3  Independent method: circulant embedding vs Cholesky decomposition, full
    covariance matrix, 10 models.
D4  Published benchmark: variance function of local averages of a separable
    2D Markov field, gamma(Tx, Tz) = g(Tx) g(Tz) with the closed form
    g(T) = (theta^2/2T^2)(2T/theta - 1 + exp(-2T/theta)); compared with the
    exact discrete theory (z-test) and with the closed form (within sampling
    error + quadrature error of the nodal average).
D5  Lognormal marginal: mean, std, skewness, KS test.
D6  Conditional simulation: data honoured; FFT kriging = dense kriging;
    conditional variance = 1 - rho(h)^2 (single datum, all models) and
    1 - rho_x(dx)^2 (full-depth borehole, separable models); ensemble
    variance vs distance from a borehole.
T   Timing of 2D generation vs grid size.
Demo: conditional cross-section from 3 synthetic boreholes.

    python verify_2d.py          (writes results/verification_2d_report.txt
                                  and results/2d_*.png)
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
from scipy import stats

import rf2d
import rf3d

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
DATA = os.path.join(HERE, "data")
Z_CRIT = 4.5

THETA = {"snx": (4, 1), "csx": (4, 1), "smk": (4, 1), "sqx": (4, 1),
         "bin": (4, 1), "exponential": (2, .5), "gaussian": (2, .5),
         "matern": (2, .5), "spherical": (6, 1.5), "cauchy": (1, .25)}

LINES, RES = [], []


def log(s=""):
    print(s, flush=True)
    LINES.append(s)


def record(name, ok, detail):
    RES.append(bool(ok))
    log(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")


def lag_products(f, v, k):
    """Per-realisation mean of f(x) f(x + k v), f shape (n, nx, nz)."""
    sx, sz = v[0] * k, v[1] * k
    a = f[:, :f.shape[1] - sx, :f.shape[2] - sz]
    b = f[:, sx:, sz:]
    return (a * b).mean(axis=(1, 2))


def gamma_disc(k, d, theta):
    l = np.arange(1, k)
    return (k + 2 * np.sum((k - l) * np.exp(-2 * l * d / theta))) / k ** 2


# ---------------------------------------------------------------------------
def d1_d2(rng, n_real=3000):
    log(f"\nD1/D2  Exactness and ensemble covariance, grid (64, 32), spacing "
        f"(0.5, 0.25), {n_real} realisations per model")
    shape, sp = (64, 32), (0.5, 0.25)
    dirs = {"x": (1, 0), "z": (0, 1), "diag": (1, 1)}
    curves = {}
    for m in rf2d.MODELS:
        rf = rf2d.RandomField2D(m, THETA[m], shape, sp)
        err = rf.generator.embedded_covariance_error()
        record(f"D1 {m}", err < 1e-10,
               f"embedding {rf.generator.embedding_shape[::2]}, "
               f"max|C_CE - C| = {err:.1e}")
        f = np.stack([rf.sample_gaussian(rng) for _ in range(n_real)])
        zs, curves[m] = [], {}
        for dn, v in dirs.items():
            kmax = min(n // 2 for n, a in zip(shape, v) if a)
            ks = np.arange(kmax + 1)
            est, se = np.empty(len(ks)), np.empty(len(ks))
            for i, k in enumerate(ks):
                p = lag_products(f, v, k)
                est[i], se[i] = p.mean(), p.std(ddof=1) / np.sqrt(n_real)
            th = rf.correlation(ks * v[0] * sp[0], ks * v[1] * sp[1])
            zs.extend((est - th) / se)
            curves[m][dn] = (ks * np.hypot(v[0] * sp[0], v[1] * sp[1]), est, se, th)
        zs = np.abs(zs)
        record(f"D2 {m}", zs.max() < Z_CRIT,
               f"{len(zs)} lags, max|z| = {zs.max():.2f}, rms z = "
               f"{np.sqrt(np.mean(zs**2)):.2f}, var = {f.var():.4f}")
    return curves


def d3_cholesky(rng, n_real=10000):
    log(f"\nD3  Circulant embedding vs Cholesky, full covariance matrix, grid "
        f"(14, 12), {n_real} realisations per method")
    shape, sp = (14, 12), (0.5, 0.25)
    for m in rf2d.MODELS:
        rf = rf2d.RandomField2D(m, THETA[m], shape, sp)
        ch = rf3d.CholeskySimulator(rf.cov, (shape[0], 1, shape[1]),
                                    (sp[0], 1.0, sp[1]), jitter=1e-8)
        C = ch.C
        se = np.sqrt((C ** 2 + np.outer(np.diag(C), np.diag(C))) / n_real)
        X1 = np.stack([rf.sample_gaussian(rng).ravel() for _ in range(n_real)])
        X2 = ch.samples(n_real, rng).reshape(n_real, -1)
        E1, E2 = X1.T @ X1 / n_real, X2.T @ X2 / n_real
        z1 = np.abs(E1 - C) / se
        z2 = np.abs(E2 - C) / se
        z12 = np.abs(E1 - E2) / (np.sqrt(2) * se)
        record(f"D3 {m}", max(z1.max(), z2.max(), z12.max()) < 5.0,
               f"{C.size} entries; max|z| CE {z1.max():.2f}, Cholesky "
               f"{z2.max():.2f}, CE-vs-Cholesky {z12.max():.2f}")


def d4_variance_function(rng, n_real=1000):
    log(f"\nD4  Variance function of local averages, separable 2D Markov, "
        f"theta = 1, dx = dz = theta/16, {n_real} realisations")
    theta, d, n = 1.0, 1 / 16, 256
    rf = rf2d.RandomField2D("snx", (theta, theta), (n, n), (d, d))
    ks = [1, 2, 4, 8, 16, 32, 64, 128, 256]
    acc = {k: np.empty(n_real) for k in ks}
    for r in range(n_real):
        g = rf.sample_gaussian(rng)
        for k in ks:
            b = g.reshape(n // k, k, n // k, k).mean(axis=(1, 3))
            acc[k][r] = np.mean(b ** 2)
    ok_d, ok_c, rows = True, True, []
    for k in ks:
        T = k * d
        gd = gamma_disc(k, d, theta) ** 2
        gc = float(rf3d.markov_variance_function_1d(T, theta)) ** 2
        est, se = acc[k].mean(), acc[k].std(ddof=1) / np.sqrt(n_real)
        z = (est - gd) / se
        rel = est / gc - 1
        tol = 4.5 * se / gc + abs(gd / gc - 1)
        ok_d &= abs(z) < Z_CRIT
        ok_c &= abs(rel) < tol
        rows.append((T / theta, est, se, gd, gc))
        log(f"    T/theta={T/theta:7.4f}  sim={est:.5f}+-{se:.5f}  "
            f"discrete={gd:.5f}  closed form={gc:.5f}  z={z:+.2f}  "
            f"rel={100*rel:+.2f}% (tol {100*tol:.2f}%)")
    record("D4 vs exact discrete theory", ok_d, f"all |z| < {Z_CRIT}")
    record("D4 vs closed-form variance function", ok_c,
           "within 4.5 SE + quadrature error at every T")
    return np.array(rows)


def d5_lognormal(rng, n_real=4000):
    log(f"\nD5  Lognormal marginal ({n_real} independent realisations)")
    mean, cv = 20.0, 0.3
    rf = rf2d.RandomField2D("csx", (10, 2), (40, 20), (0.5, 0.25), mean=mean,
                            std=cv * mean, marginal="lognormal")
    v = np.array([rf.sample(rng)[13, 7] for _ in range(n_real)])
    zm = (v.mean() - mean) / (cv * mean / np.sqrt(n_real))
    rs = v.std(ddof=1) / (cv * mean) - 1
    sk = stats.skew(v)
    mu, s = rf3d.lognormal_params(mean, cv)
    ks = stats.kstest(np.log(v), stats.norm(mu, s).cdf)
    record("D5 lognormal mean", abs(zm) < Z_CRIT, f"{v.mean():.3f} (target 20), z = {zm:+.2f}")
    record("D5 lognormal std", abs(rs) < 0.05, f"{v.std(ddof=1):.3f} (target 6), {100*rs:+.2f}%")
    record("D5 lognormal skewness", abs(sk - (3 * cv + cv ** 3)) < 0.15,
           f"{sk:.3f} (target {3*cv+cv**3:.3f})")
    record("D5 KS test on ln X", ks.pvalue > 1e-3, f"p = {ks.pvalue:.3f}")


def d6_conditional(rng, n_real=2000):
    log("\nD6  Conditional simulation")
    shape, sp = (40, 24), (0.5, 0.25)
    # honour data
    for marg in ("normal", "lognormal"):
        rf = rf2d.RandomField2D("smk", (6, 1.5), shape, sp, mean=20, std=6,
                                marginal=marg)
        truth = rf.sample(rng)
        xz = np.array([[2.0, z] for z in np.arange(0, 5.76, 0.25)]
                      + [[15.0, z] for z in np.arange(0, 5.76, 0.5)])
        idx = tuple(np.rint(xz / np.array(sp)).astype(int).T)
        crf = rf.condition(xz, truth[idx])
        err = max(np.abs(crf.sample(rng)[idx] - truth[idx]).max() for _ in range(20))
        record(f"D6 data honoured ({marg})", err < 1e-9 * np.abs(truth).max(),
               f"{crf.n_data} data, max |sim - obs| = {err:.1e}")
    # FFT kriging vs dense kriging, with nugget
    sh2 = (14, 10)
    rf = rf2d.RandomField2D("matern", (2, .5), sh2, sp)
    xz = np.array([[1.0, z] for z in np.arange(0, 2.3, 0.25)] + [[5.0, 1.0]])
    crf = rf.condition(xz, rng.standard_normal(len(xz)), nugget=0.2)
    C = rf3d.CholeskySimulator(rf.cov, (sh2[0], 1, sh2[1]), (sp[0], 1, sp[1])).C
    dn = np.ravel_multi_index(crf.nodes.T, sh2)
    K = np.linalg.solve(C[np.ix_(dn, dn)] + np.diag(crf._c3.noise_var), C[dn, :])
    em = np.abs(crf.mean_gaussian.ravel() - K.T @ crf._c3.g_obs).max()
    ev = np.abs(crf.kriging_variance().ravel() - np.diag(C - C[:, dn] @ K)).max()
    record("D6 FFT kriging = dense kriging (nugget 0.2)", em < 1e-10 and ev < 1e-10,
           f"max|mean diff| = {em:.1e}, max|var diff| = {ev:.1e}")
    # analytical conditional variance
    X, Z = np.meshgrid(*(np.arange(n) * d for n, d in zip(shape, sp)), indexing="ij")
    x0, z0 = 3.0, 2.0
    zs = np.arange(shape[1]) * sp[1]
    for m in rf2d.MODELS:
        rf = rf2d.RandomField2D(m, THETA[m], shape, sp)
        crf = rf.condition([[x0, z0]], [0.5])
        e1 = np.abs(crf.kriging_variance() - (1 - rf.correlation(X - x0, Z - z0) ** 2)).max()
        msg, ok = f"single datum: max|var - (1-rho^2)| = {e1:.1e}", e1 < 1e-10
        if m in rf2d.SEPARABLE:
            crf = rf.condition(np.column_stack([np.full(len(zs), x0), zs]),
                               rng.standard_normal(len(zs)))
            e2 = np.abs(crf.kriging_variance()
                        - (1 - rf.correlation(X - x0, 0 * Z) ** 2)).max()
            ok &= e2 < 1e-9
            msg += f"; full borehole: max|var - (1-rho_x^2)| = {e2:.1e}"
        record(f"D6 {m}", ok, msg)
    # ensemble variance vs distance from a full-depth borehole
    rf = rf2d.RandomField2D("snx", THETA["snx"], shape, sp)
    crf = rf.condition(np.column_stack([np.full(len(zs), x0), zs]),
                       rng.standard_normal(len(zs)))
    acc = np.empty((n_real, shape[0]))
    for r in range(n_real):
        acc[r] = ((crf.sample_gaussian(rng) - crf.mean_gaussian) ** 2).mean(axis=1)
    est, se = acc.mean(0), acc.std(0, ddof=1) / np.sqrt(n_real)
    dx = np.arange(shape[0]) * sp[0] - x0
    th = 1 - rf.correlation(dx, 0 * dx) ** 2
    keep = th > 1e-8
    z = (est - th)[keep] / se[keep]
    record("D6 ensemble variance vs 1 - rho_x(d)^2", np.abs(z).max() < Z_CRIT,
           f"{keep.sum()} offsets, max|z| = {np.abs(z).max():.2f}, "
           f"variance at borehole {est[~keep].max():.1e} ({n_real} realisations)")
    return dx, est, se, th


def timing():
    log("\nT  2D generation time (single thread, best of 3)")
    log("| grid (nx, nz) | nodes | embedding | set-up (s) | per realisation (s) |")
    log("|---|---|---|---|---|")
    rows = []
    for nx, nz in [(128, 32), (256, 64), (512, 128), (1024, 256), (2048, 512)]:
        t0 = time.perf_counter()
        rf = rf2d.RandomField2D("snx", (20, 2), (nx, nz), (0.5, 0.25))
        t_set = time.perf_counter() - t0
        rng = np.random.default_rng(0)
        best = np.inf
        reps = max(2, int(2e6 // (nx * nz)))
        for _ in range(3):
            t0 = time.perf_counter()
            for _ in range(reps):
                rf.sample_gaussian(rng)
            best = min(best, (time.perf_counter() - t0) / reps)
        rows.append((nx * nz, best))
        log(f"| ({nx}, {nz}) | {nx*nz:,} | {rf.generator.embedding_shape[::2]} | "
            f"{t_set:.3f} | {best:.2e} |")
    rows = np.array(rows)
    p = np.polyfit(np.log(rows[2:, 0]), np.log(rows[2:, 1]), 1)[0]
    log(f"Fitted scaling (N >= 6.5e4): per realisation ~ N^{p:.2f}")


def demo(rng):
    """Synthetic slope cross-section, 60 m x 15 m, 3 boreholes."""
    log("\nDemo  conditional 2D cross-section (synthetic data)")
    rf = rf2d.RandomField2D("snx", (12.0, 1.5), (241, 61), (0.25, 0.25),
                            mean=20.0, std=6.0, marginal="lognormal")
    truth = rf.sample(np.random.default_rng(7))
    bh = {"BH1": 8.0, "BH2": 30.0, "BH3": 52.0}
    os.makedirs(DATA, exist_ok=True)
    path = os.path.join(DATA, "example_boreholes_2d.csv")
    rows = []
    for name, x in bh.items():
        i = int(round(x / 0.25))
        for k in range(0, 61, 2):                      # every 0.5 m
            rows.append((name, x, k * 0.25, truth[i, k]))
    with open(path, "w") as fh:
        fh.write("borehole,x,z,value\n")
        for r in rows:
            fh.write(f"{r[0]},{r[1]},{r[2]},{r[3]:.4f}\n")
    _, xz, val = rf2d.read_boreholes_2d_csv(path)
    crf = rf.condition(xz, val)
    sims = crf.samples(300, rng)
    cm, cs = crf.conditional_mean(), crf.conditional_std()
    mask = np.ones(rf.shape, bool)
    mask[tuple(crf.nodes.T)] = False
    lo, hi = np.percentile(sims, [5, 95], axis=0)
    cover = np.mean((truth[mask] >= lo[mask]) & (truth[mask] <= hi[mask]))
    log(f"  wrote {os.path.relpath(path, HERE)} ({len(rows)} rows, synthetic)")
    log(f"  RMSE prior mean {np.sqrt(np.mean((truth[mask]-20)**2)):.2f} kPa, "
        f"conditional mean {np.sqrt(np.mean((truth[mask]-cm[mask])**2)):.2f} kPa; "
        f"truth inside 90% band at {100*cover:.1f}% of nodes")
    return rf, truth, cm, cs, sims[0], bh


def figures(curves, var_rows, cvar, dem):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    # realisations of all models
    fig, axs = plt.subplots(5, 2, figsize=(11, 8.5), sharex=True, sharey=True)
    rng = np.random.default_rng(3)
    for ax, m in zip(axs.T.ravel(), rf2d.MODELS):
        rf = rf2d.RandomField2D(m, THETA[m], (160, 40), (0.25, 0.125))
        ax.imshow(rf.sample_gaussian(rng).T, origin="lower", aspect="auto",
                  extent=[0, 40, 0, 5], cmap="RdBu_r", vmin=-2.5, vmax=2.5)
        ax.set_title(f"{m}  theta = {THETA[m]}", fontsize=8)
    for ax in axs[-1]:
        ax.set_xlabel("x (m)")
    for ax in axs[:, 0]:
        ax.set_ylabel("z (m)")
    fig.suptitle("2D realisations of the 10 models (standard normal field)",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "2d_realisations.png"), dpi=110)
    # covariance check
    fig, axs = plt.subplots(2, 5, figsize=(16, 6))
    for ax, (m, c) in zip(axs.ravel(), curves.items()):
        for dn, col in (("x", "C0"), ("z", "C2"), ("diag", "C3")):
            h, est, se, th = c[dn]
            ax.plot(h, th, "-", color=col, lw=1.2)
            ax.errorbar(h, est, yerr=2 * se, fmt="o", ms=2, color=col, label=dn)
        ax.axhline(0, color="k", lw=0.5)
        ax.set_title(m, fontsize=9)
        ax.grid(alpha=0.3)
    axs[0, 0].legend(title="dots: sim ±2SE\nlines: theory", fontsize=7, title_fontsize=7)
    for ax in axs[-1]:
        ax.set_xlabel("lag (m)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "2d_covariance_check.png"), dpi=110)
    # variance function
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    T = np.logspace(-1.5, 1.3, 200)
    ax.loglog(T, rf3d.markov_variance_function_1d(T, 1.0) ** 2, "k-", label="closed form")
    ax.loglog(var_rows[:, 0], var_rows[:, 3], "s", mfc="none", color="C1",
              label="exact discrete average")
    ax.errorbar(var_rows[:, 0], var_rows[:, 1], yerr=2 * var_rows[:, 2], fmt="o",
                ms=4, color="C0", label="2D simulation, ±2 SE")
    ax.set_xlabel(r"square side $T/\theta$")
    ax.set_ylabel(r"$\gamma(T, T)$")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "2d_variance_function.png"), dpi=130)
    # conditional variance vs distance
    dx, est, se, th = cvar
    fig, ax = plt.subplots(figsize=(5.2, 3.5))
    ax.plot(dx, th, "k-", label=r"theory $1-\rho_x(d)^2$")
    ax.errorbar(dx, est, yerr=2 * se, fmt="o", ms=3, label="simulation ±2 SE")
    ax.set_xlabel("horizontal distance from borehole (m)")
    ax.set_ylabel("conditional variance")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "2d_conditional_variance_vs_distance.png"), dpi=130)
    # demo
    rf, truth, cm, cs, one, bh = dem
    fig, axs = plt.subplots(4, 1, figsize=(10, 9), sharex=True)
    for ax, f, t in zip(axs, [truth, cm, one, cs],
                        ["synthetic truth", "conditional mean", "one conditional realisation",
                         "conditional std"]):
        std = "std" in t
        im = ax.imshow(f.T, origin="lower", aspect="auto", extent=[0, 60, 0, 15],
                       cmap="magma" if std else "viridis",
                       vmin=None if std else 8, vmax=None if std else 40)
        for x in bh.values():
            ax.axvline(x, color="w", ls="--", lw=1)
        ax.set_ylabel("z (m)")
        ax.set_title(t + " (dashed: boreholes)", fontsize=9)
        fig.colorbar(im, ax=ax, label="su (kPa)")
    axs[-1].set_xlabel("x (m)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "2d_conditional_demo.png"), dpi=110)
    plt.close("all")


def main():
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    rng = np.random.default_rng(2024)
    log("rf2d verification")
    curves = d1_d2(rng)
    d3_cholesky(rng)
    var_rows = d4_variance_function(rng)
    d5_lognormal(rng)
    cvar = d6_conditional(rng)
    timing()
    dem = demo(rng)
    figures(curves, var_rows, cvar, dem)
    log(f"\nSUMMARY: {sum(RES)}/{len(RES)} checks passed ({time.time()-t0:.0f}s)")
    with open(os.path.join(OUT, "verification_2d_report.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(LINES) + "\n")
    return 0 if all(RES) else 1


if __name__ == "__main__":
    sys.exit(main())
