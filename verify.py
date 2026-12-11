"""
verify.py -- Verification of rf3d.py against analytical / published benchmarks.

Benchmarks
----------
B1  Deterministic exactness of circulant embedding: covariance reconstructed
    from the embedding spectrum equals the target model on the grid
    Also reports the known failure of the
    minimal embedding for the smooth Gaussian model with long correlation
    length and the automatic padding that fixes it.
B2  Ensemble covariance vs analytical covariance along x, y, z and the
    diagonal for four models (incl. anisotropy), with per-lag z-tests.
    Also checks independence of the two fields produced by one FFT.
B3  Independent-method cross-check: CE vs Cholesky decomposition (exact
    reference) on a 6x6x6 grid -- full 216x216 covariance matrices.
B4  Published benchmark: closed-form variance function of local averages
    of a separable 3D Markov field, gamma(T1,T2,T3) = g(T1) g(T2) g(T3),
    g(T) = (theta^2/2T^2)(2T/theta - 1 + exp(-2T/theta)).
B5  Lognormal marginal transformation:
    target mean / COV / skewness and a KS test on ln X.
B6  Matern model limits: nu = 0.5 equals Exponential; nu -> inf tends to
    Gaussian with corr_len scaled by sqrt(2).

Run:  python verify.py           (writes results/ report + figures)
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
from scipy import stats

import rf3d

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
os.makedirs(OUT, exist_ok=True)

Z_CRIT = 4.5   # Bonferroni-type threshold: ~ hundreds of tests at 1e-5 level
RESULTS: list[tuple[str, bool, str]] = []
LOG: list[str] = []


def log(msg=""):
    print(msg)
    LOG.append(msg)


def record(name, passed, detail):
    RESULTS.append((name, bool(passed), detail))
    log(f"  [{'PASS' if passed else 'FAIL'}] {name}: {detail}")


# ---------------------------------------------------------------------------
def gamma_discrete_markov(k, dx, theta):
    """Exact variance of the mean of k equally spaced nodes (1D Markov)."""
    l = np.arange(1, k)
    return (k + 2 * np.sum((k - l) * np.exp(-2 * l * dx / theta))) / k ** 2


def lag_products(f, axis_vec, k):
    """Per-realisation spatial mean of f(x) f(x + k*axis_vec)."""
    sl_a, sl_b = [slice(None)], [slice(None)]
    for a in axis_vec:
        s = a * k
        sl_a.append(slice(0, f.shape[len(sl_a)] - s))
        sl_b.append(slice(s, None))
    return (f[tuple(sl_a)] * f[tuple(sl_b)]).mean(axis=(1, 2, 3))


def b1_exactness():
    log("\nB1  Deterministic circulant-embedding exactness")
    shape, sp = (32, 32, 16), (0.5, 0.5, 0.25)
    cases = [
        ("SeparableMarkov theta=(4,4,1)", rf3d.SeparableMarkov(1, (4, 4, 1))),
        ("Exponential l=(3,3,1)", rf3d.Exponential(1, (3, 3, 1))),
        ("Matern nu=1.5 l=2", rf3d.Matern(1, 2.0, nu=1.5)),
        ("Gaussian l=1", rf3d.Gaussian(1, 1.0)),
    ]
    for name, cov in cases:
        ce = rf3d.CirculantEmbedding(cov, shape, sp)
        err = ce.embedded_covariance_error()
        record(f"B1 {name}", err < 1e-10,
               f"max|C_CE-C|={err:.2e}, embedding={ce.embedding_shape}, "
               f"padding iters={ce.padding_iterations}")

    # Known failure of the minimal embedding for smooth, long-range covariance
    cov = rf3d.Gaussian(1, 3.0)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ce0 = rf3d.CirculantEmbedding(cov, (24, 24, 24), 0.5, max_iter=0)
    ce1 = rf3d.CirculantEmbedding(cov, (24, 24, 24), 0.5)
    e0, e1 = ce0.embedded_covariance_error(), ce1.embedded_covariance_error()
    record("B1 Gaussian l=3 minimal embedding is indefinite",
           ce0.min_eigenvalue_ratio < -1e-10,
           f"min eig ratio={ce0.min_eigenvalue_ratio:.2e}, clipped err={e0:.2e}")
    record("B1 Gaussian l=3 after automatic padding is exact",
           e1 < 1e-8, f"embedding={ce1.embedding_shape}, iters="
           f"{ce1.padding_iterations}, max|C_CE-C|={e1:.2e}")


def b2_ensemble(n_real=2000, seed=1):
    log(f"\nB2  Ensemble covariance vs analytical ({n_real} realisations each)")
    shape, sp = (24, 24, 16), (0.5, 0.5, 0.25)
    cases = [
        ("SeparableMarkov theta=(4,4,1)", rf3d.SeparableMarkov(2.0, (4, 4, 1))),
        ("Exponential l=(2,1.5,0.5)", rf3d.Exponential(1.0, (2, 1.5, 0.5))),
        ("Matern nu=1.5 l=1", rf3d.Matern(1.0, 1.0, nu=1.5)),
        ("Gaussian l=1", rf3d.Gaussian(1.0, 1.0)),
    ]
    rng = np.random.default_rng(seed)
    dirs = {"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1), "xyz": (1, 1, 1)}
    curves = {}
    for name, cov in cases:
        t0 = time.time()
        ce = rf3d.CirculantEmbedding(cov, shape, sp)
        f = ce.samples(n_real, rng)
        zs, curves[name] = [], {}
        for dname, v in dirs.items():
            kmax = min(n // 2 for n, a in zip(shape, v) if a) if dname != "xyz" \
                else min(shape) // 2
            ks = np.arange(0, kmax + 1)
            est, se, th = [], [], []
            for k in ks:
                p = lag_products(f, v, k)
                est.append(p.mean())
                se.append(p.std(ddof=1) / np.sqrt(n_real))
                h = np.array(v) * k * np.array(sp)
                th.append(float(cov(*h)))
            est, se, th = map(np.asarray, (est, se, th))
            z = (est - th) / se
            zs.extend(z)
            curves[name][dname] = (ks, np.array(v), est, se, th)
        zs = np.asarray(zs)
        record(f"B2 {name}", np.max(np.abs(zs)) < Z_CRIT,
               f"{len(zs)} lags, max|z|={np.max(np.abs(zs)):.2f}, "
               f"rms z={np.sqrt(np.mean(zs**2)):.2f}, var est={f.var():.4f} "
               f"(target {cov.variance}) [{time.time()-t0:.1f}s]")

    # independence of real/imag pair from one FFT (same node)
    ce = rf3d.CirculantEmbedding(rf3d.Exponential(1, 2), shape, sp)
    a = np.empty(n_real)
    b = np.empty(n_real)
    for i in range(n_real):
        ce._spare = None
        a[i] = ce.sample(rng)[5, 5, 5]
        b[i] = ce.sample(rng)[5, 5, 5]
    r = np.corrcoef(a, b)[0, 1]
    z = r * np.sqrt(n_real)
    record("B2 real/imag fields from one FFT are uncorrelated", abs(z) < Z_CRIT,
           f"corr={r:+.4f}, z={z:+.2f}")
    return curves, sp


def b3_cholesky(n_real=20000, seed=2):
    log(f"\nB3  Circulant embedding vs Cholesky reference ({n_real} realisations)")
    shape, sp = (6, 6, 6), (1.0, 1.0, 1.0)
    cov = rf3d.Exponential(1.0, (3, 2, 1.5))
    rng = np.random.default_rng(seed)
    chol = rf3d.CholeskySimulator(cov, shape, sp)
    C = chol.C
    se = np.sqrt((C ** 2 + np.outer(np.diag(C), np.diag(C))) / n_real)
    out = {}
    for name, f in [("CE", rf3d.CirculantEmbedding(cov, shape, sp).samples(n_real, rng)),
                    ("Cholesky", chol.samples(n_real, rng))]:
        X = f.reshape(n_real, -1)
        Ce = X.T @ X / n_real
        z = (Ce - C) / se
        out[name] = Ce
        record(f"B3 {name} empirical cov matrix vs exact", np.abs(z).max() < 5.0,
               f"{C.size} entries, max|err|={np.abs(Ce-C).max():.4f}, "
               f"max|z|={np.abs(z).max():.2f}, rms z={np.sqrt((z**2).mean()):.2f}")
    d = np.abs(out["CE"] - out["Cholesky"]).max()
    z = (out["CE"] - out["Cholesky"]) / (np.sqrt(2) * se)
    record("B3 CE vs Cholesky two-sample", np.abs(z).max() < 5.0,
           f"max|C_CE - C_Chol|={d:.4f}, max|z|={np.abs(z).max():.2f}")


def b4_variance_function(n_real=600, seed=3):
    log(f"\nB4  Closed-form variance function, separable 3D Markov "
        f"({n_real} realisations)")
    theta, dx, n = 1.0, 1.0 / 8, 64
    cov = rf3d.SeparableMarkov(1.0, theta)
    ce = rf3d.CirculantEmbedding(cov, (n, n, n), dx)
    rng = np.random.default_rng(seed)
    ks = [1, 2, 4, 8, 16, 32, 64]
    acc = {k: np.empty(n_real) for k in ks}
    t0 = time.time()
    for i in range(n_real):
        f = ce.sample(rng)
        for k in ks:
            acc[k][i] = np.mean(rf3d.local_average(f, k) ** 2)
    log(f"  simulation time {time.time()-t0:.1f}s")

    rows = []
    ok_exact = True
    for k in ks:
        g_disc3 = gamma_discrete_markov(k, dx, theta) ** 3
        T = k * dx
        g_van = float(rf3d.markov_variance_function_1d(T, theta)) ** 3
        est = acc[k].mean()
        se = acc[k].std(ddof=1) / np.sqrt(n_real)
        z = (est - g_disc3) / se
        rel = (est - g_van) / g_van
        ok_exact &= abs(z) < Z_CRIT
        rows.append((T / theta, est, se, g_disc3, g_van, z, rel))
        log(f"  T/theta={T/theta:6.3f}  sim={est:.5f}+-{se:.5f}  "
            f"discrete={g_disc3:.5f}  closed form={g_van:.5f}  z={z:+.2f}  "
            f"(sim-closed)/closed={100*rel:+.2f}%")
    record("B4a 3D local-average variance vs exact discrete theory", ok_exact,
           "all |z| < %.1f" % Z_CRIT)

    # B4b: the nodal average is a quadrature of the continuous
    # integral; show it converges to the closed form as dx -> 0 (O(dx^2)).
    log("  B4b discrete -> continuous convergence at T = theta (3D):")
    errs, dxs = [], [theta / 2 ** j for j in range(3, 10)]
    g_van = float(rf3d.markov_variance_function_1d(theta, theta)) ** 3
    for d in dxs:
        k = int(round(theta / d))
        e = gamma_discrete_markov(k, d, theta) ** 3 / g_van - 1
        errs.append(e)
        log(f"    dx = theta/{k:<4d}  rel. diff = {100*e:+.3f}%")
    order = np.polyfit(np.log(dxs), np.log(np.abs(errs)), 1)[0]
    record("B4b discrete variance function converges to the closed form",
           abs(errs[-1]) < 1e-4 and 1.8 < order < 2.2,
           f"rel. diff {100*errs[-1]:+.3f}% at dx=theta/512, observed order {order:.2f}")

    # B4c: direct comparison with the closed form at fine resolution, using
    # a line of nodes (CE with ny = nz = 1), dx = theta/64.
    n1, d1, nr = 1024, theta / 64, 4000
    ce1 = rf3d.CirculantEmbedding(cov, (n1, 1, 1), d1)
    f1 = ce1.samples(nr, rng)
    ok_pub = True
    log(f"  B4c 1D Markov, dx = theta/64, {nr} realisations:")
    for k in [8, 16, 32, 64, 128, 256, 512, 1024]:
        v = np.mean(rf3d.local_average(f1, (k, 1, 1)) ** 2, axis=(1, 2, 3))
        est, se = v.mean(), v.std(ddof=1) / np.sqrt(nr)
        T = k * d1
        g_van = float(rf3d.markov_variance_function_1d(T, theta))
        rel = est / g_van - 1
        tol = 4.5 * se / g_van + abs(gamma_discrete_markov(k, d1, theta) / g_van - 1)
        ok_pub &= abs(rel) < tol
        log(f"    T/theta={T/theta:6.3f}  sim={est:.5f}+-{se:.5f}  "
            f"closed form={g_van:.5f}  rel={100*rel:+.2f}%  (tol {100*tol:.2f}%)")
    record("B4c 1D simulated variance function vs closed form",
           ok_pub, "within 4.5 SE + quadrature error at every T")
    return np.array(rows)


def b5_lognormal(n_real=4000, seed=4):
    log(f"\nB5  Lognormal marginal ({n_real} independent realisations)")
    mean, cov_x = 20.0, 0.3   # e.g. undrained shear strength (kPa)
    rf = rf3d.RandomField3D(rf3d.SeparableMarkov(1.0, (8, 8, 2)), (16, 16, 8),
                            (1, 1, 0.5), mean=mean, std=cov_x * mean,
                            marginal="lognormal")
    rng = np.random.default_rng(seed)
    v = np.array([rf.sample(rng)[3, 7, 2] for _ in range(n_real)])
    skew_th = 3 * cov_x + cov_x ** 3
    se_m = mean * cov_x / np.sqrt(n_real)
    zm = (v.mean() - mean) / se_m
    rel_s = v.std(ddof=1) / (cov_x * mean) - 1
    mu, s = rf3d.lognormal_params(mean, cov_x)
    ks = stats.kstest(np.log(v), stats.norm(mu, s).cdf)
    record("B5 lognormal mean", abs(zm) < Z_CRIT,
           f"sample={v.mean():.3f}, target={mean}, z={zm:+.2f}")
    record("B5 lognormal std", abs(rel_s) < 0.05,
           f"sample={v.std(ddof=1):.3f}, target={cov_x*mean:.3f}, rel={100*rel_s:+.2f}%")
    record("B5 lognormal skewness", abs(stats.skew(v) - skew_th) < 0.15,
           f"sample={stats.skew(v):.3f}, target={skew_th:.3f}")
    record("B5 KS test ln X ~ N(mu_ln, s_ln)", ks.pvalue > 1e-3,
           f"D={ks.statistic:.4f}, p={ks.pvalue:.3f}")


def b6_matern():
    log("\nB6  Matern model limits")
    h = np.linspace(0, 6, 61)
    z0 = np.zeros_like(h)
    m05 = rf3d.Matern(1, 1.5, nu=0.5)(h, z0, z0)
    ex = rf3d.Exponential(1, 1.5)(h, z0, z0)
    record("B6 Matern nu=0.5 == Exponential", np.abs(m05 - ex).max() < 1e-12,
           f"max diff={np.abs(m05-ex).max():.2e}")
    # Matern(l) -> exp(-nu*... ) : with s = sqrt(2nu) r, limit is exp(-r^2/2)
    mbig = rf3d.Matern(1, 1.5, nu=60.0)(h, z0, z0)
    ga = rf3d.Gaussian(1, 1.5 * np.sqrt(2))(h, z0, z0)
    record("B6 Matern nu=60 ~ Gaussian(l*sqrt2)", np.abs(mbig - ga).max() < 0.01,
           f"max diff={np.abs(mbig-ga).max():.2e}")


# ---------------------------------------------------------------------------
def make_figures(curves, sp, van_rows):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        log("matplotlib not available -- figures skipped")
        return
    fig, axs = plt.subplots(1, len(curves), figsize=(4.2 * len(curves), 3.6))
    colors = {"x": "C0", "y": "C1", "z": "C2", "xyz": "C3"}
    for ax, (name, cdict) in zip(axs, curves.items()):
        for dname, (ks, v, est, se, th) in cdict.items():
            h = ks * np.linalg.norm(v * np.array(sp))
            ax.plot(h, th, "-", color=colors[dname], lw=1.2)
            ax.errorbar(h, est, yerr=2 * se, fmt="o", ms=3, color=colors[dname],
                        label=dname)
        ax.set_title(name, fontsize=9)
        ax.set_xlabel("lag distance |h|")
        ax.grid(alpha=0.3)
    axs[0].set_ylabel("covariance C(h)")
    axs[0].legend(title="direction (lines: theory)", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "B2_covariance.png"), dpi=130)

    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    T = np.logspace(-1.2, 1.0, 200)
    ax.loglog(T, rf3d.markov_variance_function_1d(T, 1.0) ** 3, "k-",
              label="closed form")
    ax.loglog(van_rows[:, 0], van_rows[:, 3], "s", mfc="none", color="C1",
              label="exact discrete average")
    ax.errorbar(van_rows[:, 0], van_rows[:, 1], yerr=2 * van_rows[:, 2], fmt="o",
                ms=4, color="C0", label="simulation (CE), ±2 SE")
    ax.set_xlabel(r"cube side $T/\theta$")
    ax.set_ylabel(r"variance function $\gamma(T,T,T)$")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "B4_variance_function.png"), dpi=130)

    # one realisation for visual inspection
    rf = rf3d.RandomField3D(rf3d.SeparableMarkov(1, (8, 8, 2)), (64, 64, 32),
                            (0.5, 0.5, 0.25), mean=20, std=6, marginal="lognormal")
    f = rf.sample(7)
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.4))
    im = axs[0].imshow(f[:, :, 16].T, origin="lower", extent=[0, 32, 0, 32])
    axs[0].set_title("plan section z = 4 m")
    axs[0].set_xlabel("x (m)"); axs[0].set_ylabel("y (m)")
    axs[1].imshow(f[:, 32, :].T, origin="lower", extent=[0, 32, 0, 8], aspect=2)
    axs[1].set_title("vertical section y = 16 m")
    axs[1].set_xlabel("x (m)"); axs[1].set_ylabel("z (m)")
    fig.colorbar(im, ax=axs, label="su (kPa)")
    fig.savefig(os.path.join(OUT, "example_lognormal_field.png"), dpi=130)
    plt.close("all")


def main():
    t0 = time.time()
    log("rf3d verification  (numpy %s, python %s)" % (np.__version__,
                                                    sys.version.split()[0]))
    b1_exactness()
    curves, sp = b2_ensemble()
    b3_cholesky()
    rows = b4_variance_function()
    b5_lognormal()
    b6_matern()
    make_figures(curves, sp, rows)
    n_pass = sum(r[1] for r in RESULTS)
    log(f"\nSUMMARY: {n_pass}/{len(RESULTS)} checks passed "
        f"({time.time()-t0:.0f}s)")
    with open(os.path.join(OUT, "verification_report.txt"), "w",
              encoding="utf-8") as fh:
        fh.write("\n".join(LOG) + "\n")
    return 0 if n_pass == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
