"""
simulate_acf_models.py -- 3D random field simulation for various
autocorrelation models, with built-in verification.

Two sub-commands
----------------
simulate : generate realisations of one model and save them (.npy and/or
           legacy .vtk for ParaView).

    python simulate_acf_models.py simulate --model csx --theta 8 8 2 \
        --shape 64 64 32 --spacing 0.5 0.5 0.25 --mean 20 --std 6 \
        --marginal lognormal --n 5 --seed 1 --out results/fields/su_csx

verify   : simulate every model and check it against theory
           (writes results/acf_models_report.txt and figures).

    python simulate_acf_models.py verify [--n 800]

Models (``--model``)
--------------------
Separable, parameterised by the scale of fluctuation theta per axis:
    snx  single exponential (Markov)  exp(-2|t|/th)
    csx  cosine exponential           exp(-|t|/th) cos(t/th)
    smk  second-order Markov          (1 + 4|t|/th) exp(-4|t|/th)
    sqx  squared exponential          exp(-pi (t/th)^2)
    bin  binary noise (triangular)    1 - |t|/th, |t| <= th
Isotropic / ellipsoidal, parameterised by correlation length l per axis
(``--theta`` is then used as l, or as the range for the spherical model):
    exponential  exp(-r)
    gaussian     exp(-r^2)
    matern       Matern, smoothness --nu (default 1.5)
    spherical    1 - 1.5 r + 0.5 r^3, r < 1
    cauchy       (1 + r^2)^(-beta), --beta (default 1.5)
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import warnings

import numpy as np
from scipy import integrate

import rf3d

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")

SEPARABLE = ["snx", "csx", "smk", "sqx", "bin"]
ISOTROPIC = ["exponential", "gaussian", "matern", "spherical", "cauchy"]


def build_model(name, theta, variance=1.0, nu=1.5, beta=1.5):
    """Return a CovarianceModel for ``name`` (see module docstring)."""
    name = name.lower()
    if name in SEPARABLE:
        return rf3d.Separable(variance, theta, kind=name)
    if name == "exponential":
        return rf3d.Exponential(variance, theta)
    if name == "gaussian":
        return rf3d.Gaussian(variance, theta)
    if name == "matern":
        return rf3d.Matern(variance, theta, nu=nu)
    if name == "spherical":
        return rf3d.Spherical(variance, theta)
    if name == "cauchy":
        return rf3d.Cauchy(variance, theta, beta=beta)
    raise ValueError(f"unknown model {name!r}; choose from {SEPARABLE + ISOTROPIC}")


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------
def write_vtk(path, field, spacing, name="value"):
    """Write a 3D array as a legacy-ASCII VTK STRUCTURED_POINTS file."""
    nx, ny, nz = field.shape
    with open(path, "w") as fh:
        fh.write("# vtk DataFile Version 3.0\nrf3d random field\nASCII\n")
        fh.write("DATASET STRUCTURED_POINTS\n")
        fh.write(f"DIMENSIONS {nx} {ny} {nz}\nORIGIN 0 0 0\n")
        fh.write("SPACING {} {} {}\n".format(*spacing))
        fh.write(f"POINT_DATA {field.size}\nSCALARS {name} double 1\n")
        fh.write("LOOKUP_TABLE default\n")
        # VTK ordering: x fastest
        np.savetxt(fh, field.ravel(order="F"), fmt="%.6g")


def cmd_simulate(a):
    cov = build_model(a.model, a.theta, 1.0, a.nu, a.beta)
    rf = rf3d.RandomField3D(cov, tuple(a.shape), tuple(a.spacing),
                            mean=a.mean, std=a.std, marginal=a.marginal)
    ce = rf.generator
    print(f"model       : {cov!r}")
    print(f"grid        : {a.shape} nodes, spacing {a.spacing}")
    print(f"embedding   : {ce.embedding_shape} "
          f"(padding iterations {ce.padding_iterations}, "
          f"max covariance error {ce.embedded_covariance_error():.1e})")
    rng = np.random.default_rng(a.seed)
    fields = np.stack([rf.sample(rng) for _ in range(a.n)])
    print(f"realisations: {a.n}, sample mean {fields.mean():.4g}, "
          f"sample std {fields.std():.4g}")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.save(a.out + ".npy", fields)
    print(f"saved       : {a.out}.npy  shape {fields.shape}")
    if a.vtk:
        for i, f in enumerate(fields):
            p = f"{a.out}_{i:03d}.vtk"
            write_vtk(p, f, a.spacing)
        print(f"saved       : {a.n} VTK file(s) {a.out}_###.vtk")


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------
Z_CRIT = 4.5


def lag_products(f, axis, k):
    """Per-realisation spatial mean of f(x) f(x + k e_axis)."""
    n = f.shape[axis + 1]
    a = np.take(f, np.arange(0, n - k), axis=axis + 1)
    b = np.take(f, np.arange(k, n), axis=axis + 1)
    return (a * b).mean(axis=(1, 2, 3))


def theta_from_acf(acf, theta):
    """Scale of fluctuation by its definition theta = 2 int_0^inf rho."""
    pts = [theta * j for j in (0.5, 1, 2, 4)]
    val, _ = integrate.quad(lambda t: acf(t, theta), 0, 60 * theta,
                            points=pts, limit=500)
    return 2.0 * val


def gamma_1d(acf, theta, T):
    """Variance function gamma(T) = (2/T) int_0^T (1 - t/T) rho(t) dt."""
    val, _ = integrate.quad(lambda t: (1 - t / T) * acf(t, theta), 0, T,
                            limit=2000)
    return 2.0 * val / T


def cmd_verify(a):
    os.makedirs(OUT, exist_ok=True)
    log_lines, results = [], []

    def log(s=""):
        print(s)
        log_lines.append(s)

    def record(name, ok, detail):
        results.append(ok)
        log(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")

    t_start = time.time()
    log("Autocorrelation-model verification")

    # ---- A. 1D ACF definitions (deterministic) ----------------------------
    log("\nA  Separable 1D ACFs: definition of the scale of fluctuation")
    th = 2.0
    for k in SEPARABLE:
        acf = rf3d.ACF_1D[k]
        t_int = theta_from_acf(acf, th)
        T = 400 * th
        asym = T * gamma_1d(acf, th, T) / th
        record(f"A {k} ({rf3d.ACF_NAMES[k]})",
               abs(t_int / th - 1) < 1e-6 and abs(acf(0.0, th) - 1) < 1e-14
               and abs(asym - 1) < 0.01,
               f"rho(0)={float(acf(0.0, th)):.1f}, 2*int rho = {t_int:.6f} "
               f"(theta={th}), T*gamma(T)/theta at T=400theta = {asym:.4f}")

    # ---- B. 3D simulation of every model ---------------------------------
    shape, sp = (40, 40, 24), (0.5, 0.5, 0.25)
    models = {k: build_model(k, (4.0, 4.0, 1.0)) for k in SEPARABLE}
    models["exponential"] = build_model("exponential", (2.0, 2.0, 0.5))
    models["gaussian"] = build_model("gaussian", (2.0, 2.0, 0.5))
    models["matern"] = build_model("matern", (2.0, 2.0, 0.5), nu=1.5)
    models["spherical"] = build_model("spherical", (6.0, 6.0, 1.5))
    models["cauchy"] = build_model("cauchy", (1.0, 1.0, 0.25), beta=1.5)

    log(f"\nB  3D simulation, grid {shape}, spacing {sp}, {a.n} realisations "
        "per model")
    rng = np.random.default_rng(a.seed)
    curves, sections = {}, {}
    for name, cov in models.items():
        t0 = time.time()
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            ce = rf3d.CirculantEmbedding(cov, shape, sp)
        err = ce.embedded_covariance_error()
        record(f"B {name} embedding", err < 1e-8 and not w,
               f"{ce.embedding_shape}, padding iters {ce.padding_iterations}, "
               f"max|C_CE - C| = {err:.1e}" + ("  WARNING: clipped" if w else ""))
        f = ce.samples(a.n, rng)
        sections[name] = f[0, :, shape[1] // 2, :]
        zs, curves[name] = [], {}
        for ax, axname in enumerate("xyz"):
            ks = np.arange(0, shape[ax] // 2 + 1)
            est = np.empty(len(ks))
            se = np.empty(len(ks))
            for i, k in enumerate(ks):
                p = lag_products(f, ax, k)
                est[i] = p.mean()
                se[i] = p.std(ddof=1) / np.sqrt(a.n)
            h = ks * sp[ax]
            hv = [h if j == ax else np.zeros_like(h) for j in range(3)]
            theo = cov(*hv)
            zs.extend((est - theo) / se)
            curves[name][axname] = (h, est, se, theo)
        zs = np.abs(np.asarray(zs))
        record(f"B {name} covariance", zs.max() < Z_CRIT,
               f"{len(zs)} lags, max|z| = {zs.max():.2f}, "
               f"rms z = {np.sqrt(np.mean(zs**2)):.2f}, "
               f"var = {f.var():.4f} [{time.time()-t0:.1f}s]")
        del f

    # ---- C. Independent method: CE vs Cholesky, full covariance matrix -----
    log(f"\nC  Circulant embedding vs Cholesky reference, full covariance "
        f"matrix ({a.n_chol} realisations per method)")
    shp, spc = (7, 6, 5), (1.0, 1.0, 0.5)
    small = {k: build_model(k, (4.0, 4.0, 1.5)) for k in SEPARABLE}
    small.update({"exponential": build_model("exponential", (2, 2, .75)),
                  "gaussian": build_model("gaussian", (2, 2, .75)),
                  "matern": build_model("matern", (2, 2, .75)),
                  "spherical": build_model("spherical", (5, 5, 2)),
                  "cauchy": build_model("cauchy", (1, 1, .4))})
    for name, cov in small.items():
        chol = rf3d.CholeskySimulator(cov, shp, spc, jitter=1e-8)
        C = chol.C
        se = np.sqrt((C ** 2 + np.outer(np.diag(C), np.diag(C))) / a.n_chol)
        emp = {}
        for meth, f in (("CE", rf3d.CirculantEmbedding(cov, shp, spc).samples(a.n_chol, rng)),
                        ("Chol", chol.samples(a.n_chol, rng))):
            X = f.reshape(a.n_chol, -1)
            emp[meth] = X.T @ X / a.n_chol
        z_ce = np.abs(emp["CE"] - C) / se
        z_ch = np.abs(emp["Chol"] - C) / se
        z_2 = np.abs(emp["CE"] - emp["Chol"]) / (np.sqrt(2) * se)
        record(f"C {name}", max(z_ce.max(), z_ch.max(), z_2.max()) < 5.0,
               f"{C.size} entries; max|z| CE {z_ce.max():.2f}, Cholesky "
               f"{z_ch.max():.2f}, CE-vs-Cholesky {z_2.max():.2f}")

    # ---- figures -----------------------------------------------------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        # theoretical 1D ACFs
        fig, ax = plt.subplots(figsize=(5.5, 3.8))
        t = np.linspace(0, 2.5, 400)
        for k in SEPARABLE:
            ax.plot(t, rf3d.ACF_1D[k](t, 1.0), label=f"{k}: {rf3d.ACF_NAMES[k]}")
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xlabel(r"lag $\tau/\theta$")
        ax.set_ylabel(r"$\rho(\tau)$")
        ax.set_title("1D autocorrelation functions, equal scale of fluctuation",
                     fontsize=9)
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, "acf_1d_models.png"), dpi=130)

        # simulated vs theoretical correlation (x and z directions)
        n = len(curves)
        fig, axs = plt.subplots(2, (n + 1) // 2, figsize=(3.3 * ((n + 1) // 2), 6.2))
        for ax, (name, c) in zip(axs.ravel(), curves.items()):
            for axname, col in (("x", "C0"), ("z", "C2")):
                h, est, se, theo = c[axname]
                ax.plot(h, theo, "-", color=col, lw=1.2)
                ax.errorbar(h, est, yerr=2 * se, fmt="o", ms=2.5, color=col,
                            label=axname)
            ax.axhline(0, color="k", lw=0.5)
            ax.set_title(name, fontsize=9)
            ax.grid(alpha=0.3)
        axs[0, 0].legend(title="dots: sim. (±2SE)\nlines: theory", fontsize=7,
                         title_fontsize=7)
        for ax in axs[-1]:
            ax.set_xlabel("lag (m)")
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, "acf_models_covariance_check.png"), dpi=130)

        # vertical sections of one realisation per model
        fig, axs = plt.subplots(n, 1, figsize=(7, 1.05 * n), sharex=True)
        ext = [0, shape[0] * sp[0], 0, shape[2] * sp[2]]
        for ax, (name, s) in zip(axs, sections.items()):
            ax.imshow(s.T, origin="lower", extent=ext, aspect="auto",
                      cmap="RdBu_r", vmin=-2.5, vmax=2.5)
            ax.set_ylabel(name, rotation=0, ha="right", va="center", fontsize=8)
            ax.set_yticks([])
        axs[-1].set_xlabel("x (m)   [vertical sections, standard normal field]")
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, "acf_models_sections.png"), dpi=130)
        plt.close("all")
    except ImportError:
        log("matplotlib not available -- figures skipped")

    log(f"\nSUMMARY: {sum(results)}/{len(results)} checks passed "
        f"({time.time()-t_start:.0f}s)")
    with open(os.path.join(OUT, "acf_models_report.txt"), "w",
              encoding="utf-8") as fh:
        fh.write("\n".join(log_lines) + "\n")
    return 0 if all(results) else 1


# ---------------------------------------------------------------------------
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("simulate", help="simulate one model and save fields")
    s.add_argument("--model", required=True, choices=SEPARABLE + ISOTROPIC)
    s.add_argument("--theta", type=float, nargs=3, default=[4.0, 4.0, 1.0],
                   help="scale of fluctuation (separable) or correlation "
                        "length / range (isotropic) along x y z")
    s.add_argument("--shape", type=int, nargs=3, default=[64, 64, 32])
    s.add_argument("--spacing", type=float, nargs=3, default=[0.5, 0.5, 0.25])
    s.add_argument("--mean", type=float, default=0.0)
    s.add_argument("--std", type=float, default=1.0)
    s.add_argument("--marginal", choices=["normal", "lognormal"], default="normal")
    s.add_argument("--nu", type=float, default=1.5, help="Matern smoothness")
    s.add_argument("--beta", type=float, default=1.5, help="Cauchy exponent")
    s.add_argument("--n", type=int, default=1, help="number of realisations")
    s.add_argument("--seed", type=int, default=None)
    s.add_argument("--out", default=os.path.join(OUT, "fields", "field"))
    s.add_argument("--vtk", action="store_true", help="also write VTK files")

    v = sub.add_parser("verify", help="verify all models against theory")
    v.add_argument("--n", type=int, default=800)
    v.add_argument("--seed", type=int, default=11)
    v.add_argument("--n-chol", type=int, default=10000)

    a = p.parse_args(argv)
    if a.cmd == "simulate":
        cmd_simulate(a)
        return 0
    return cmd_verify(a)


if __name__ == "__main__":
    sys.exit(main())
