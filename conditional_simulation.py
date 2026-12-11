"""
conditional_simulation.py -- Conditional 3D random fields from borehole data.

Sub-commands
------------
simulate : conditional realisations from a borehole CSV file
           (header ``borehole,x,y,z,value``; z = elevation above grid bottom)

    python conditional_simulation.py simulate --csv data/example_boreholes.csv \
        --model snx --theta 10 10 2 --shape 64 64 32 --spacing 0.5 0.5 0.25 \
        --mean 20 --std 6 --marginal lognormal --n 20 --seed 1 \
        --out results/fields/cond

    Writes <out>_realisations.npy (n, nx, ny, nz), <out>_mean.npy and
    <out>_std.npy (exact conditional mean / std), and VTK files with --vtk.
    If --mean/--std are omitted they are estimated from the data.

demo     : builds a synthetic "true" soil (lognormal su), samples 5 boreholes
           from it, writes data/example_boreholes.csv and plots truth,
           conditional mean, conditional std and a realisation.

verify   : checks the conditional simulator against exact Gaussian
           conditioning theory (see cmd_verify docstring).
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

import rf3d
from simulate_acf_models import SEPARABLE, ISOTROPIC, build_model, write_vtk

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
DATA = os.path.join(HERE, "data")
Z_CRIT = 4.5


# ---------------------------------------------------------------------------
def cmd_simulate(a):
    ids, xyz, val = rf3d.read_boreholes_csv(a.csv)
    mean = a.mean if a.mean is not None else float(val.mean())
    std = a.std if a.std is not None else float(val.std(ddof=1))
    if a.mean is None or a.std is None:
        print(f"marginal estimated from {len(val)} data: mean={mean:.4g}, "
              f"std={std:.4g} (ignores spatial correlation -- prefer site "
              "knowledge)")
    cov = build_model(a.model, a.theta, 1.0, a.nu, a.beta)
    t0 = time.time()
    rf = rf3d.RandomField3D(cov, tuple(a.shape), tuple(a.spacing), mean=mean,
                            std=std, marginal=a.marginal)
    crf = rf3d.ConditionalRandomField(rf, xyz, val, nugget=a.nugget)
    t_setup = time.time() - t0
    print(f"model      : {cov!r}")
    print(f"data       : {len(val)} values in {len(set(ids))} boreholes -> "
          f"{crf.n_data} grid nodes (max snap distance "
          f"{crf.max_snap_distance:.3g})")
    print(f"embedding  : {rf.generator.embedding_shape}, setup {t_setup:.2f}s")
    rng = np.random.default_rng(a.seed)
    t0 = time.time()
    fields = crf.samples(a.n, rng)
    print(f"simulation : {a.n} realisations in {time.time()-t0:.2f}s")
    t0 = time.time()
    cm, cs = crf.conditional_mean(), crf.conditional_std()
    print(f"exact conditional mean/std in {time.time()-t0:.2f}s")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.save(a.out + "_realisations.npy", fields)
    np.save(a.out + "_mean.npy", cm)
    np.save(a.out + "_std.npy", cs)
    print(f"saved      : {a.out}_realisations.npy {fields.shape}, _mean.npy, _std.npy")
    if a.vtk:
        write_vtk(a.out + "_mean.vtk", cm, a.spacing, "cond_mean")
        write_vtk(a.out + "_std.vtk", cs, a.spacing, "cond_std")
        for i, f in enumerate(fields):
            write_vtk(f"{a.out}_{i:03d}.vtk", f, a.spacing)
        print("saved      : VTK files")


# ---------------------------------------------------------------------------
def demo_setup(seed=2024):
    """Synthetic site: lognormal su (mean 20 kPa, COV 0.3), separable Markov
    theta_h = 10 m, theta_v = 2 m, 40 x 40 x 10 m domain, 5 boreholes."""
    cov = rf3d.Separable(1.0, (10.0, 10.0, 2.0), "snx")
    rf = rf3d.RandomField3D(cov, (81, 81, 41), (0.5, 0.5, 0.25), mean=20.0,
                            std=6.0, marginal="lognormal")
    truth = rf.sample(np.random.default_rng(seed))
    bh = {"BH1": (5.0, 5.0), "BH2": (35.0, 5.0), "BH3": (20.0, 20.0),
          "BH4": (6.0, 33.0), "BH5": (33.0, 34.0)}
    rows = []
    z = np.arange(0.0, 10.0 + 1e-9, 0.25)
    for name, (x, y) in bh.items():
        i, j = int(round(x / 0.5)), int(round(y / 0.5))
        for zz in z:
            k = int(round(zz / 0.25))
            rows.append((name, x, y, zz, truth[i, j, k]))
    return rf, truth, rows, bh


def cmd_demo(a):
    os.makedirs(DATA, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    rf, truth, rows, bh = demo_setup()
    path = os.path.join(DATA, "example_boreholes.csv")
    with open(path, "w") as fh:
        fh.write("borehole,x,y,z,value\n")
        for r in rows:
            fh.write(f"{r[0]},{r[1]},{r[2]},{r[3]},{r[4]:.4f}\n")
    print(f"wrote synthetic borehole data: {path} ({len(rows)} rows)")
    _, xyz, val = rf3d.read_boreholes_csv(path)
    crf = rf3d.ConditionalRandomField(rf, xyz, val)
    rng = np.random.default_rng(1)
    t0 = time.time()
    sims = crf.samples(a.n, rng)
    t_sim = time.time() - t0
    cm, cs = crf.conditional_mean(), crf.conditional_std()

    # skill of the conditional field relative to the prior
    mask = np.ones(rf.shape, bool)
    mask[tuple(crf.nodes.T)] = False
    rmse_prior = np.sqrt(np.mean((truth[mask] - rf.mean) ** 2))
    rmse_cond = np.sqrt(np.mean((truth[mask] - cm[mask]) ** 2))
    lo, hi = np.percentile(sims, [5, 95], axis=0)
    cover = np.mean((truth[mask] >= lo[mask]) & (truth[mask] <= hi[mask]))
    print(f"{a.n} conditional realisations in {t_sim:.1f}s "
          f"({1000*t_sim/a.n:.0f} ms each, grid {rf.shape})")
    print(f"RMSE of prior mean      : {rmse_prior:.2f} kPa")
    print(f"RMSE of conditional mean: {rmse_cond:.2f} kPa")
    print(f"truth inside simulated 90% band at {100*cover:.1f}% of non-data nodes")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    k = rf.shape[2] // 2
    ext = [0, 40, 0, 40]
    fig, axs = plt.subplots(1, 4, figsize=(15, 3.8))
    for ax, f, t in zip(axs, [truth, cm, sims[0], cs],
                        ["synthetic truth", "conditional mean E[su|data]",
                         "one conditional realisation", "conditional std"]):
        im = ax.imshow(f[:, :, k].T, origin="lower", extent=ext,
                       vmin=None if t == "conditional std" else 8,
                       vmax=None if t == "conditional std" else 40,
                       cmap="magma" if t == "conditional std" else "viridis")
        for name, (x, y) in bh.items():
            ax.plot(x, y, "w^", ms=6, mec="k")
        ax.set_title(t + f"  (z = {k*0.25:.1f} m)", fontsize=9)
        ax.set_xlabel("x (m)")
        fig.colorbar(im, ax=ax, fraction=0.046, label="kPa")
    axs[0].set_ylabel("y (m)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "conditional_demo_plan.png"), dpi=120)

    # vertical section through BH1 and BH2 (y = 5 m)
    j = 10
    fig, axs = plt.subplots(3, 1, figsize=(9, 6), sharex=True)
    for ax, f, t in zip(axs, [truth, cm, cs], ["truth", "conditional mean",
                                               "conditional std"]):
        im = ax.imshow(f[:, j, :].T, origin="lower", extent=[0, 40, 0, 10],
                       aspect="auto",
                       cmap="magma" if "std" in t else "viridis")
        for x in (5.0, 35.0):
            ax.axvline(x, color="w", lw=1, ls="--")
        ax.set_ylabel("z (m)")
        ax.set_title(f"{t}, section y = {j*0.5} m (dashed: BH1, BH2)", fontsize=9)
        fig.colorbar(im, ax=ax, label="kPa")
    axs[-1].set_xlabel("x (m)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "conditional_demo_section.png"), dpi=120)
    plt.close("all")
    print("figures: results/conditional_demo_plan.png, conditional_demo_section.png")


# ---------------------------------------------------------------------------
def dense_posterior(cov, shape, sp, nodes, g_obs, noise_var):
    """Exact posterior mean / covariance by dense linear algebra."""
    ch = rf3d.CholeskySimulator(cov, shape, sp)
    C = ch.C
    d = np.ravel_multi_index(nodes.T, shape)
    Cdd = C[np.ix_(d, d)] + np.diag(noise_var)
    K = np.linalg.solve(Cdd, C[d, :])            # (nd, N)
    m = K.T @ g_obs
    S = C - C[:, d] @ K
    return m, S, d


def cmd_verify(a):
    """
    C1  Data honoured exactly (nugget = 0), normal and lognormal marginals.
    C2  FFT-based kriging equals dense simple kriging (mean and with nugget).
    C3  Ensemble mean and full covariance matrix of conditional realisations
        equal the exact Gaussian posterior (z-tests), without and with
        measurement noise.
    C4  Analytical benchmarks for the conditional variance:
        - single datum:  sigma_c^2(h) = 1 - rho(h)^2         (all models)
        - full-depth vertical borehole in a separable field:
                         sigma_c^2 = 1 - (rho_x(dx) rho_y(dy))^2
        checked deterministically and against the simulation ensemble.
    C5  Lognormal: ensemble mean / std in physical units equal the exact
        conditional lognormal moments.
    """
    os.makedirs(OUT, exist_ok=True)
    lines, res = [], []

    def log(s=""):
        print(s)
        lines.append(s)

    def record(name, ok, detail):
        res.append(bool(ok))
        log(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")

    t_start = time.time()
    rng = np.random.default_rng(a.seed)
    log("Conditional simulation verification")

    # ---- C1 ---------------------------------------------------------------
    log("\nC1  Data are honoured exactly (nugget = 0)")
    for marg in ("normal", "lognormal"):
        rf = rf3d.RandomField3D(rf3d.Separable(1, (6, 6, 1.5), "csx"),
                                (30, 30, 20), (0.5, 0.5, 0.25), mean=20, std=6,
                                marginal=marg)
        truth = rf.sample(rng)
        xyz = np.array([[2.0, 3.0, z] for z in np.arange(0, 4.76, 0.25)]
                       + [[10.0, 12.0, z] for z in np.arange(0, 4.76, 0.5)])
        idx = tuple(np.rint(xyz / np.array(rf.spacing)).astype(int).T)
        vals = truth[idx]
        crf = rf3d.ConditionalRandomField(rf, xyz, vals)
        err = max(np.abs(crf.sample(rng)[idx] - vals).max() for _ in range(20))
        record(f"C1 {marg}", err < 1e-9 * np.abs(vals).max(),
               f"{len(vals)} data, max |sim - obs| over 20 realisations = {err:.1e}")

    # ---- C2 ---------------------------------------------------------------
    log("\nC2  FFT kriging vs dense simple kriging")
    shape, sp = (9, 8, 7), (1.0, 1.0, 0.5)
    for name, cov, nug in [("exponential", rf3d.Exponential(1, (3, 2, 1)), 0.0),
                           ("sqx + nugget 0.1", rf3d.Separable(1, (4, 4, 1.5), "sqx"), 0.1),
                           ("matern + nugget 0.3", rf3d.Matern(1, 2.0, nu=1.5), 0.3)]:
        rf = rf3d.RandomField3D(cov, shape, sp)
        xyz = np.array([[1, 1, z] for z in np.arange(0, 3.1, 0.5)]
                       + [[6, 5, z] for z in np.arange(1, 3.1, 1.0)])
        vals = rng.standard_normal(len(xyz))
        crf = rf3d.ConditionalRandomField(rf, xyz, vals, nugget=nug)
        m, S, _ = dense_posterior(cov, shape, sp, crf.nodes, crf.g_obs, crf.noise_var)
        em = np.abs(crf.mean_gaussian.ravel() - m).max()
        ev = np.abs(crf.kriging_variance().ravel() - np.diag(S)).max()
        record(f"C2 {name}", em < 1e-10 and ev < 1e-10,
               f"max|mean diff| = {em:.1e}, max|variance diff| = {ev:.1e}")

    # ---- C3 ---------------------------------------------------------------
    n3 = a.n_small
    log(f"\nC3  Ensemble vs exact posterior mean & covariance ({n3} realisations)")
    shape, sp = (8, 8, 6), (1.0, 1.0, 0.5)
    for name, cov, nug in [("snx, exact data", rf3d.Separable(1, (4, 4, 1.5), "snx"), 0.0),
                           ("matern, nugget 0.2", rf3d.Matern(1, (2.5, 2.5, 1.0), nu=1.5), 0.2)]:
        rf = rf3d.RandomField3D(cov, shape, sp)
        xyz = np.array([[1, 1, z] for z in np.arange(0, 2.6, 0.5)]
                       + [[6, 5, z] for z in np.arange(1, 2.6, 0.5)])
        vals = rng.standard_normal(len(xyz))
        crf = rf3d.ConditionalRandomField(rf, xyz, vals, nugget=nug)
        m, S, d = dense_posterior(cov, shape, sp, crf.nodes, crf.g_obs, crf.noise_var)
        G = np.stack([crf.sample_gaussian(rng).ravel() for _ in range(n3)])
        sd = np.sqrt(np.clip(np.diag(S), 0, None))
        keep = sd > 1e-6           # data nodes have zero variance if nugget = 0
        zm = (G.mean(0) - m)[keep] / (sd[keep] / np.sqrt(n3))
        R = G - m
        Se = R.T @ R / n3
        dS = np.clip(np.diag(S), 0, None)
        se = np.sqrt((np.outer(dS, dS) + S ** 2) / n3)
        kk = np.outer(keep, keep)
        zc = ((Se - S)[kk] / se[kk])
        record(f"C3 {name} mean", np.abs(zm).max() < Z_CRIT,
               f"{keep.sum()} nodes, max|z| = {np.abs(zm).max():.2f}, "
               f"rms z = {np.sqrt(np.mean(zm**2)):.2f}")
        record(f"C3 {name} covariance", np.abs(zc).max() < 5.0,
               f"{kk.sum()} entries, max|z| = {np.abs(zc).max():.2f}, "
               f"rms z = {np.sqrt(np.mean(zc**2)):.2f}; data-node sd max "
               f"{np.sqrt(np.clip(np.diag(Se), 0, None))[~keep].max() if (~keep).any() else 0:.1e}")

    # ---- C4 ---------------------------------------------------------------
    log("\nC4  Analytical conditional variance")
    shape, sp = (25, 9, 13), (0.5, 0.5, 0.25)
    models = {k: build_model(k, (4.0, 4.0, 1.0)) for k in SEPARABLE}
    models.update({"exponential": build_model("exponential", (2, 2, .5)),
                   "gaussian": build_model("gaussian", (2, 2, .5)),
                   "matern": build_model("matern", (2, 2, .5)),
                   "spherical": build_model("spherical", (6, 6, 1.5)),
                   "cauchy": build_model("cauchy", (1, 1, .25))})
    X, Y, Z = np.meshgrid(*[np.arange(n) * d for n, d in zip(shape, sp)],
                          indexing="ij")
    x0, y0, z0 = 3.0, 2.0, 1.5
    for name, cov in models.items():
        rf = rf3d.RandomField3D(cov, shape, sp)
        crf = rf3d.ConditionalRandomField(rf, [[x0, y0, z0]], [0.7])
        th = 1 - cov(X - x0, Y - y0, Z - z0) ** 2
        err = np.abs(crf.kriging_variance() - th).max()
        msg = f"single datum: max|var - (1 - rho^2)| = {err:.1e}"
        ok = err < 1e-10
        if name in SEPARABLE:
            zs = np.arange(shape[2]) * sp[2]
            crf = rf3d.ConditionalRandomField(
                rf, [[x0, y0, z] for z in zs], rng.standard_normal(len(zs)))
            rx = cov(X - x0, 0 * X, 0 * X)
            ry = cov(0 * Y, Y - y0, 0 * Y)
            th = 1 - (rx * ry) ** 2
            err2 = np.abs(crf.kriging_variance() - th).max()
            ok &= err2 < 1e-9
            msg += f"; full borehole: max|var - (1-(rho_x rho_y)^2)| = {err2:.1e}"
        record(f"C4 {name}", ok, msg)

    # ensemble check of the borehole formula (snx and csx)
    n4 = a.n_large
    for name in ("snx", "csx"):
        cov = models[name]
        rf = rf3d.RandomField3D(cov, shape, sp)
        zs = np.arange(shape[2]) * sp[2]
        crf = rf3d.ConditionalRandomField(rf, [[x0, y0, z] for z in zs],
                                          rng.standard_normal(len(zs)))
        j = int(round(y0 / sp[1]))
        acc = np.empty((n4, shape[0]))
        for r in range(n4):
            g = crf.sample_gaussian(rng)
            acc[r] = ((g - crf.mean_gaussian)[:, j, :] ** 2).mean(axis=1)
        est, se = acc.mean(0), acc.std(0, ddof=1) / np.sqrt(n4)
        dx = np.arange(shape[0]) * sp[0] - x0
        th = 1 - cov(dx, 0 * dx, 0 * dx) ** 2
        keep = th > 1e-8          # at the borehole itself the variance is 0
        z = (est - th)[keep] / se[keep]
        at_bh = est[~keep].max()
        record(f"C4 {name} ensemble variance vs distance from borehole",
               np.abs(z).max() < Z_CRIT and at_bh < 1e-20,
               f"{keep.sum()} offsets, max|z| = {np.abs(z).max():.2f}, variance "
               f"at borehole {at_bh:.1e} ({n4} realisations)")
        if name == "snx":
            curve = (dx, est, se, th)

    # ---- C5 ---------------------------------------------------------------
    n5 = a.n_large
    log(f"\nC5  Lognormal conditional moments ({n5} realisations)")
    rf = rf3d.RandomField3D(rf3d.Separable(1, (6, 6, 1.5), "snx"), (24, 24, 12),
                            (0.5, 0.5, 0.25), mean=20, std=6, marginal="lognormal")
    truth = rf.sample(rng)
    zs = np.arange(12) * 0.25
    xyz = np.array([[2.0, 2.0, z] for z in zs] + [[9.0, 8.0, z] for z in zs[::2]])
    idx = tuple(np.rint(xyz / np.array(rf.spacing)).astype(int).T)
    crf = rf3d.ConditionalRandomField(rf, xyz, truth[idx])
    F = crf.samples(n5, rng)
    cm, cs = crf.conditional_mean(), crf.conditional_std()
    pts = [(5, 4, 6), (8, 8, 3), (12, 12, 6), (18, 16, 7), (23, 23, 11)]  # non-data nodes
    zmax, rmax = 0.0, 0.0
    for p in pts:
        v = F[(slice(None),) + p]
        zmax = max(zmax, abs(v.mean() - cm[p]) / (v.std(ddof=1) / np.sqrt(n5)))
        q = (v - cm[p]) ** 2
        zv = (q.mean() - cs[p] ** 2) / (q.std(ddof=1) / np.sqrt(n5))
        rmax = max(rmax, abs(zv))
        log(f"    node {p}: sim mean {v.mean():7.3f} vs exact {cm[p]:7.3f}   "
            f"sim std {v.std(ddof=1):6.3f} vs exact {cs[p]:6.3f}")
    record("C5 lognormal conditional mean", zmax < Z_CRIT, f"max|z| = {zmax:.2f}")
    record("C5 lognormal conditional variance", rmax < Z_CRIT, f"max|z| = {rmax:.2f}")

    # ---- figure -----------------------------------------------------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        dx, est, se, th = curve
        fig, ax = plt.subplots(figsize=(5.4, 3.6))
        ax.plot(dx, th, "k-", label=r"theory $1-\rho_x(d)^2$")
        ax.errorbar(dx, est, yerr=2 * se, fmt="o", ms=3,
                    label="conditional simulation, ±2 SE")
        ax.set_xlabel("horizontal distance from borehole d (m)")
        ax.set_ylabel("conditional variance (Gaussian space)")
        ax.set_title(r"full-depth borehole, separable Markov, $\theta_h$ = 4 m",
                     fontsize=9)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, "conditional_variance_vs_distance.png"), dpi=130)
        plt.close(fig)
    except ImportError:
        pass

    log(f"\nSUMMARY: {sum(res)}/{len(res)} checks passed ({time.time()-t_start:.0f}s)")
    with open(os.path.join(OUT, "conditional_report.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    return 0 if all(res) else 1


# ---------------------------------------------------------------------------
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("simulate", help="conditional simulation from a CSV")
    s.add_argument("--csv", required=True)
    s.add_argument("--model", required=True, choices=SEPARABLE + ISOTROPIC)
    s.add_argument("--theta", type=float, nargs=3, required=True)
    s.add_argument("--shape", type=int, nargs=3, required=True)
    s.add_argument("--spacing", type=float, nargs=3, required=True)
    s.add_argument("--mean", type=float, default=None)
    s.add_argument("--std", type=float, default=None)
    s.add_argument("--marginal", choices=["normal", "lognormal"], default="normal")
    s.add_argument("--nugget", type=float, default=0.0,
                   help="measurement-error variance / field variance (Gaussian space)")
    s.add_argument("--nu", type=float, default=1.5)
    s.add_argument("--beta", type=float, default=1.5)
    s.add_argument("--n", type=int, default=10)
    s.add_argument("--seed", type=int, default=None)
    s.add_argument("--out", default=os.path.join(OUT, "fields", "cond"))
    s.add_argument("--vtk", action="store_true")
    d = sub.add_parser("demo", help="synthetic-site demonstration")
    d.add_argument("--n", type=int, default=200)
    v = sub.add_parser("verify", help="verify against exact conditioning theory")
    v.add_argument("--n-small", type=int, default=10000)
    v.add_argument("--n-large", type=int, default=2000)
    v.add_argument("--seed", type=int, default=21)
    a = p.parse_args(argv)
    if a.cmd == "simulate":
        cmd_simulate(a)
        return 0
    if a.cmd == "demo":
        cmd_demo(a)
        return 0
    return cmd_verify(a)


if __name__ == "__main__":
    sys.exit(main())
