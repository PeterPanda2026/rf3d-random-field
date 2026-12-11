"""
rf3d.py -- Simulation of 3D stationary random fields on regular grids.

Methods
-------
* Circulant embedding (CE) of the covariance matrix.
  Exact in distribution on a regular grid, O(M log M) cost. Two independent
  realisations are produced per complex FFT.
* Covariance matrix decomposition (Cholesky) -- exact, O(n^3); intended for
  small grids and used as an independent reference in the verification.
* Conditional simulation on point data (boreholes / CPT) by kriging-based
  conditioning, with the kriging step evaluated by
  FFT on the circulant embedding.

Covariance models (all return covariance = variance * correlation)
------------------------------------------------------------------
* Exponential        rho = exp(-r)                       r = |h / l| (anisotropic)
* SeparableMarkov    rho = exp(-2|hx|/tx - 2|hy|/ty - 2|hz|/tz)
                     (t = scale of fluctuation, the usual geotechnical
                     parameterisation)
* Gaussian           rho = exp(-r^2)
* Matern(nu)         rho = 2^(1-nu)/Gamma(nu) (sqrt(2 nu) r)^nu K_nu(sqrt(2 nu) r)
* Spherical          rho = 1 - 1.5 r + 0.5 r^3  (r < 1)
* Cauchy(beta)       rho = (1 + r^2)^(-beta)
* Separable(kind)    product of 1D ACFs in terms of the scale of fluctuation
                     theta (the five forms common in geotechnical practice):
                     snx exp(-2|t|/th)            csx exp(-|t|/th) cos(t/th)
                     smk (1+4|t|/th) exp(-4|t|/th) sqx exp(-pi (t/th)^2)
                     bin 1 - |t|/th  (|t| <= th)

Marginal transforms
-------------------
* normal:    X = mean + std * G
* lognormal: X = exp(mu_ln + s_ln * G), with s_ln^2 = ln(1 + COV^2),
             mu_ln = ln(mean) - s_ln^2 / 2

"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import scipy.fft as sfft
from scipy.special import gamma as gamma_fn
from scipy.special import kv

__all__ = [
    "Exponential", "SeparableMarkov", "Gaussian", "Matern", "Spherical",
    "Cauchy", "Separable", "ACF_1D", "ACF_NAMES",
    "CirculantEmbedding", "CholeskySimulator", "RandomField3D",
    "ConditionalRandomField", "read_boreholes_csv",
    "lognormal_params", "local_average", "markov_variance_function_1d",
]


# ---------------------------------------------------------------------------
# Covariance models
# ---------------------------------------------------------------------------
class CovarianceModel:
    """Base class. ``corr_len`` is a scalar or (lx, ly, lz)."""

    def __init__(self, variance: float = 1.0, corr_len=1.0):
        self.variance = float(variance)
        cl = np.broadcast_to(np.asarray(corr_len, dtype=float), (3,)).copy()
        if np.any(cl <= 0):
            raise ValueError("correlation lengths must be positive")
        self.corr_len = cl

    def _r(self, hx, hy, hz):
        lx, ly, lz = self.corr_len
        return np.sqrt((hx / lx) ** 2 + (hy / ly) ** 2 + (hz / lz) ** 2)

    def correlation(self, hx, hy, hz):  # pragma: no cover - abstract
        raise NotImplementedError

    def __call__(self, hx, hy, hz):
        return self.variance * self.correlation(np.asarray(hx, float),
                                                np.asarray(hy, float),
                                                np.asarray(hz, float))

    def __repr__(self):
        return (f"{type(self).__name__}(variance={self.variance}, "
                f"corr_len={tuple(float(c) for c in self.corr_len)})")


class Exponential(CovarianceModel):
    """rho = exp(-r) (ellipsoidally anisotropic)."""

    def correlation(self, hx, hy, hz):
        return np.exp(-self._r(hx, hy, hz))


class SeparableMarkov(CovarianceModel):
    """rho = exp(-2|hx|/tx - 2|hy|/ty - 2|hz|/tz).

    ``corr_len`` is interpreted as the *scale of fluctuation* theta
    -- the standard geotechnical parameter.
    """

    def correlation(self, hx, hy, hz):
        tx, ty, tz = self.corr_len
        return np.exp(-2.0 * (np.abs(hx) / tx + np.abs(hy) / ty + np.abs(hz) / tz))


class Gaussian(CovarianceModel):
    """rho = exp(-r^2) (squared exponential)."""

    def correlation(self, hx, hy, hz):
        return np.exp(-self._r(hx, hy, hz) ** 2)


class Matern(CovarianceModel):
    """Matern correlation with smoothness ``nu`` (nu=0.5 -> exponential)."""

    def __init__(self, variance=1.0, corr_len=1.0, nu=1.5):
        super().__init__(variance, corr_len)
        if nu <= 0:
            raise ValueError("nu must be positive")
        self.nu = float(nu)

    def correlation(self, hx, hy, hz):
        nu = self.nu
        s = np.sqrt(2.0 * nu) * self._r(hx, hy, hz)
        out = np.ones_like(s)
        pos = s > 0
        sp = s[pos]
        out[pos] = (2.0 ** (1.0 - nu) / gamma_fn(nu)) * sp ** nu * kv(nu, sp)
        return np.nan_to_num(out, nan=0.0)  # kv underflow for huge s

    def __repr__(self):
        return super().__repr__()[:-1] + f", nu={self.nu})"


class Spherical(CovarianceModel):
    """rho = 1 - 1.5 r + 0.5 r^3 for r < 1, else 0 (geostatistical spherical
    model; ``corr_len`` is the range). Positive definite in up to 3D."""

    def correlation(self, hx, hy, hz):
        r = self._r(hx, hy, hz)
        return np.where(r < 1.0, 1.0 - 1.5 * r + 0.5 * r ** 3, 0.0)


class Cauchy(CovarianceModel):
    """Generalised Cauchy rho = (1 + r^2)^(-beta); long-range (power-law) tail."""

    def __init__(self, variance=1.0, corr_len=1.0, beta=1.5):
        super().__init__(variance, corr_len)
        if beta <= 0:
            raise ValueError("beta must be positive")
        self.beta = float(beta)

    def correlation(self, hx, hy, hz):
        return (1.0 + self._r(hx, hy, hz) ** 2) ** (-self.beta)

    def __repr__(self):
        return super().__repr__()[:-1] + f", beta={self.beta})"


# ---------------------------------------------------------------------------
# Separable models built from 1D autocorrelation functions parameterised by
# the scale of fluctuation theta = 2 * int_0^inf rho(tau) dtau.
# Forms as commonly tabulated in geotechnical reliability work; a product of
# valid 1D correlations is a valid 3D correlation.
# ---------------------------------------------------------------------------
def acf_snx(tau, theta):
    """Single exponential (Markov): exp(-2|tau|/theta)."""
    return np.exp(-2.0 * np.abs(tau) / theta)


def acf_csx(tau, theta):
    """Cosine exponential: exp(-|tau|/theta) cos(tau/theta)."""
    a = np.abs(tau) / theta
    return np.exp(-a) * np.cos(a)


def acf_smk(tau, theta):
    """Second-order Markov: (1 + 4|tau|/theta) exp(-4|tau|/theta)."""
    a = 4.0 * np.abs(tau) / theta
    return (1.0 + a) * np.exp(-a)


def acf_sqx(tau, theta):
    """Squared exponential (Gaussian): exp(-pi (tau/theta)^2)."""
    return np.exp(-np.pi * (np.asarray(tau) / theta) ** 2)


def acf_bin(tau, theta):
    """Binary noise (triangular): 1 - |tau|/theta for |tau| <= theta, else 0."""
    return np.clip(1.0 - np.abs(tau) / theta, 0.0, None)


ACF_1D = {"snx": acf_snx, "csx": acf_csx, "smk": acf_smk,
          "sqx": acf_sqx, "bin": acf_bin}
ACF_NAMES = {"snx": "single exponential (Markov)", "csx": "cosine exponential",
             "smk": "second-order Markov", "sqx": "squared exponential",
             "bin": "binary noise (triangular)"}


class Separable(CovarianceModel):
    """rho(h) = rho_x(hx) * rho_y(hy) * rho_z(hz) from the 1D ACFs above.

    Parameters
    ----------
    theta : scale(s) of fluctuation (thx, thy, thz)
    kind  : one of 'snx', 'csx', 'smk', 'sqx', 'bin', or a tuple of three
            (a different ACF per axis, e.g. ('snx', 'snx', 'sqx')).
    """

    def __init__(self, variance=1.0, theta=1.0, kind="snx"):
        super().__init__(variance, theta)
        kinds = (kind,) * 3 if isinstance(kind, str) else tuple(kind)
        if len(kinds) != 3 or any(k not in ACF_1D for k in kinds):
            raise ValueError(f"kind must be in {sorted(ACF_1D)} (or 3 of them)")
        self.kind = kinds

    @property
    def theta(self):
        return self.corr_len

    def correlation(self, hx, hy, hz):
        out = 1.0
        for h, k, th in zip((hx, hy, hz), self.kind, self.corr_len):
            out = out * ACF_1D[k](h, th)
        return out

    def __repr__(self):
        return (f"Separable(variance={self.variance}, theta={tuple(float(c) for c in self.corr_len)}, "
                f"kind={self.kind})")


# ---------------------------------------------------------------------------
# Circulant embedding
# ---------------------------------------------------------------------------
def _next_even(x: float) -> int:
    n = int(np.ceil(x))
    return n + (n % 2)


class CirculantEmbedding:
    """Exact Gaussian random field generator via circulant embedding.

    Parameters
    ----------
    cov : CovarianceModel
    shape : (nx, ny, nz) number of grid nodes
    spacing : (dx, dy, dz) node spacing
    max_iter : padding enlargements attempted if the minimal embedding is not
        non-negative definite.
    tol : relative tolerance below which negative eigenvalues are treated as
        round-off and set to zero.
    max_cells : upper bound on the embedding size (memory guard, 2**25 cells
        ~ 0.5 GB complex128). If exceeded, negative eigenvalues are clipped
        and a warning is issued.
    workers : threads used by scipy.fft (1 = single thread, the default; -1 =
        all cores -- measured no gain on a 4-core desktop, see
        benchmark_efficiency.py, but may help on larger machines).
    """

    def __init__(self, cov: CovarianceModel, shape, spacing=(1.0, 1.0, 1.0),
                 max_iter: int = 8, tol: float = 1e-10,
                 max_cells: int = 2 ** 25, workers: int = 1):
        self.cov = cov
        self.workers = workers
        self.shape = tuple(int(n) for n in shape)
        if len(self.shape) != 3 or min(self.shape) < 1:
            raise ValueError("shape must be three positive integers")
        self.spacing = np.broadcast_to(np.asarray(spacing, float), (3,)).copy()

        # minimal embedding 2(n-1), rounded up to an FFT-friendly (5-smooth)
        # length: any m >= 2(n-1) reproduces the covariance exactly
        m = [sfft.next_fast_len(2 * (n - 1)) if n > 1 else 1 for n in self.shape]
        self.padding_iterations = 0
        for it in range(max_iter + 1):
            lam = self._eigenvalues(m)
            lam_max = lam.max()
            lam_min = lam.min()
            if lam_min >= -tol * lam_max:
                break
            m_new = self._enlarge(m)
            if it == max_iter or np.prod(m_new) > max_cells:
                neg = -lam[lam < 0].sum() / np.abs(lam).sum()
                warnings.warn(
                    "Circulant embedding not non-negative definite after "
                    f"{it} enlargements (min eig ratio {lam_min / lam_max:.3e}); "
                    f"negative eigenvalues clipped (relative mass {neg:.2e}). "
                    "The field is then only approximately distributed -- "
                    "enlarge the domain relative to the correlation length or "
                    "raise max_cells.", RuntimeWarning)
                break
            m = m_new
            self.padding_iterations += 1

        self.embedding_shape = tuple(m)
        self.min_eigenvalue_ratio = lam_min / lam_max
        lam = np.where(lam < 0, 0.0, lam)
        self._sqrt_lam = np.sqrt(lam / np.prod(m))
        self._lam_r = None   # half spectrum, built on demand for apply_covariance
        self._spare = None

    def _enlarge(self, m):
        """Grow (by 1.5x) only the axes along which the covariance has not yet
        decayed at half the embedding length; grow all if none qualifies."""
        grow = []
        for i, (mi, n, d) in enumerate(zip(m, self.shape, self.spacing)):
            h = [0.0, 0.0, 0.0]
            h[i] = 0.5 * mi * d
            grow.append(n > 1 and abs(float(self.cov(*h))) > 1e-3 * self.cov.variance)
        if not any(grow):
            grow = [n > 1 for n in self.shape]
        return [sfft.next_fast_len(_next_even(1.5 * mi)) if g else mi
                for mi, g in zip(m, grow)]

    def _eigenvalues(self, m):
        h = []
        for mi, d in zip(m, self.spacing):
            idx = np.arange(mi)
            h.append(np.minimum(idx, mi - idx) * d)  # symmetric (wrapped) lags
        c = self.cov(h[0][:, None, None], h[1][None, :, None], h[2][None, None, :])
        # c is real and even, so its DFT is real: these are the eigenvalues
        return sfft.fftn(c, workers=self.workers).real

    def embedded_covariance_error(self) -> float:
        """Max |C_CE - C_target| on the simulation grid (deterministic check).

        Reconstructs the covariance actually reproduced by the (possibly
        clipped) spectrum and compares it with the target model.
        """
        M = np.prod(self.embedding_shape)
        c_ce = np.fft.ifftn(self._sqrt_lam ** 2 * M).real
        nx, ny, nz = self.shape
        c_ce = c_ce[:nx, :ny, :nz]
        dx, dy, dz = self.spacing
        tgt = self.cov(np.arange(nx)[:, None, None] * dx,
                       np.arange(ny)[None, :, None] * dy,
                       np.arange(nz)[None, None, :] * dz)
        return float(np.max(np.abs(c_ce - tgt)))

    def sample(self, rng: np.random.Generator | int | None = None) -> np.ndarray:
        """Return one zero-mean realisation with shape ``self.shape``."""
        if self._spare is not None:
            out, self._spare = self._spare, None
            return out
        rng = np.random.default_rng(rng)
        m = self.embedding_shape
        eps = rng.standard_normal(2 * self._sqrt_lam.size).view(np.complex128)
        eps = eps.reshape(m)
        eps *= self._sqrt_lam
        w = sfft.fftn(eps, workers=self.workers, overwrite_x=True)
        nx, ny, nz = self.shape
        self._spare = np.ascontiguousarray(w.imag[:nx, :ny, :nz])
        return np.ascontiguousarray(w.real[:nx, :ny, :nz])

    def apply_covariance(self, v: np.ndarray) -> np.ndarray:
        """Return the matrix-vector product C v on the grid, by FFT.

        ``v`` is a grid array (nx, ny, nz). Exact (to round-off) because the
        embedded covariance equals the target for every lag inside the grid.
        Cost O(M log M) instead of O(N^2) for a dense product.
        """
        m = self.embedding_shape
        if self._lam_r is None:
            lam = self._sqrt_lam ** 2 * np.prod(m)
            self._lam_r = np.ascontiguousarray(lam[..., : m[2] // 2 + 1])
        nx, ny, nz = self.shape
        buf = np.zeros(m)
        buf[:nx, :ny, :nz] = v
        out = sfft.irfftn(sfft.rfftn(buf, workers=self.workers) * self._lam_r,
                          s=m, workers=self.workers)
        return out[:nx, :ny, :nz]

    def samples(self, n: int, rng=None) -> np.ndarray:
        """Return ``n`` realisations, array shape (n, nx, ny, nz)."""
        rng = np.random.default_rng(rng)
        self._spare = None
        out = np.empty((n,) + self.shape)
        for k in range(n):
            out[k] = self.sample(rng)
        self._spare = None
        return out


# ---------------------------------------------------------------------------
# Cholesky (reference) method
# ---------------------------------------------------------------------------
class CholeskySimulator:
    """Exact simulation by Cholesky factorisation of the full covariance matrix.

    Only practical for small grids (n_nodes <~ 5000).
    """

    def __init__(self, cov: CovarianceModel, shape, spacing=(1.0, 1.0, 1.0),
                 jitter: float = 1e-10):
        self.shape = tuple(int(n) for n in shape)
        sp = np.broadcast_to(np.asarray(spacing, float), (3,))
        g = np.meshgrid(*[np.arange(n) * d for n, d in zip(self.shape, sp)],
                        indexing="ij")
        pts = np.stack([a.ravel() for a in g], axis=1)
        d = pts[:, None, :] - pts[None, :, :]
        self.C = cov(d[..., 0], d[..., 1], d[..., 2])
        self.L = np.linalg.cholesky(self.C + jitter * cov.variance * np.eye(len(pts)))

    def samples(self, n: int, rng=None) -> np.ndarray:
        rng = np.random.default_rng(rng)
        z = rng.standard_normal((self.L.shape[0], n))
        return (self.L @ z).T.reshape((n,) + self.shape)


# ---------------------------------------------------------------------------
# Marginal transforms and convenience wrapper
# ---------------------------------------------------------------------------
def lognormal_params(mean: float, cov: float):
    """(mu_ln, sigma_ln) of a lognormal variable with given mean and COV."""
    if mean <= 0 or cov <= 0:
        raise ValueError("lognormal mean and COV must be positive")
    s2 = np.log1p(cov ** 2)
    return np.log(mean) - 0.5 * s2, np.sqrt(s2)


@dataclass
class RandomField3D:
    """High level interface: correlated field with prescribed marginal.

    ``cov`` must have unit variance -- the variance is set via ``mean``/``std``
    (normal) or ``mean``/``cov_x`` (lognormal, in which case the correlation
    model applies to the underlying Gaussian, ln X).
    """
    cov: CovarianceModel
    shape: tuple
    spacing: tuple = (1.0, 1.0, 1.0)
    mean: float = 0.0
    std: float = 1.0
    marginal: str = "normal"
    workers: int = 1

    def __post_init__(self):
        if not np.isclose(self.cov.variance, 1.0):
            raise ValueError("use a unit-variance covariance model")
        if self.marginal not in ("normal", "lognormal"):
            raise ValueError(f"unknown marginal {self.marginal!r}")
        self.generator = CirculantEmbedding(self.cov, self.shape, self.spacing,
                                            workers=self.workers)

    def sample(self, rng=None) -> np.ndarray:
        return self.from_gaussian(self.generator.sample(rng))

    def grid(self):
        """Node coordinates (x, y, z) as 1D arrays."""
        return tuple(np.arange(n) * d for n, d in zip(self.shape, self.spacing))

    # marginal transforms between physical values and the standard Gaussian
    def to_gaussian(self, x):
        x = np.asarray(x, float)
        if self.marginal == "normal":
            return (x - self.mean) / self.std
        if self.marginal == "lognormal":
            if np.any(x <= 0):
                raise ValueError("lognormal field: observations must be > 0")
            mu, s = lognormal_params(self.mean, self.std / self.mean)
            return (np.log(x) - mu) / s
        raise ValueError(f"unknown marginal {self.marginal!r}")

    def from_gaussian(self, g):
        if self.marginal == "normal":
            return self.mean + self.std * g
        mu, s = lognormal_params(self.mean, self.std / self.mean)
        return np.exp(mu + s * g)


# ---------------------------------------------------------------------------
# Conditional simulation (borehole / CPT data)
# ---------------------------------------------------------------------------
class ConditionalRandomField:
    """Conditional random field honouring point data (e.g. boreholes, CPTs).

    Kriging-based conditioning:

        G_c(x) = G_u(x) + k(x)^T (C_dd + N)^-1 [ g_obs - (G_u(x_d) + e) ]

    with G_u an unconditional realisation, k(x) the covariances between x and
    the data, N the measurement-noise covariance and e ~ N(0, N). G_c then
    has exactly the conditional (posterior) Gaussian distribution: its mean
    is the simple-kriging estimate and its covariance the simple-kriging
    covariance. Conditioning is done in standard-Gaussian space; lognormal
    data are transformed by ln before conditioning.

    Efficiency: k(x)^T alpha for all grid nodes is a convolution of the
    covariance with the sparse weight field, evaluated by FFT on the same
    circulant embedding (``CirculantEmbedding.apply_covariance``), so each
    conditional realisation costs ~1.5x an unconditional one plus one
    O(n_d^2) triangular solve, independent of how many nodes are on the grid.

    Parameters
    ----------
    rf : RandomField3D -- the prior (unconditional) model.
    coords : (n, 3) data coordinates in the grid frame (node (0,0,0) at the
        origin). Each datum is assigned to its nearest grid node; several data
        at one node are averaged (in Gaussian space).
    values : (n,) observed values in physical units.
    nugget : measurement-error variance as a fraction of the field variance
        in Gaussian space (0 = exact data, honoured exactly).
    """

    def __init__(self, rf: "RandomField3D", coords, values, nugget: float = 0.0):
        self.rf = rf
        self.gen = rf.generator
        coords = np.atleast_2d(np.asarray(coords, float))
        values = np.asarray(values, float).ravel()
        if coords.shape != (len(values), 3):
            raise ValueError("coords must be (n, 3) and match values")
        sp = np.asarray(rf.spacing, float)
        shape = np.asarray(rf.shape)
        idx = np.rint(coords / sp).astype(int)
        bad = np.any((idx < 0) | (idx >= shape), axis=1)
        if bad.any():
            raise ValueError(f"{bad.sum()} data point(s) outside the grid, e.g. "
                             f"{coords[bad][0]}")
        self.max_snap_distance = float(np.max(np.linalg.norm(coords - idx * sp,
                                                             axis=1)))
        g = rf.to_gaussian(values)
        flat = np.ravel_multi_index(idx.T, rf.shape)
        uniq, inv = np.unique(flat, return_inverse=True)
        cnt = np.bincount(inv)
        self.g_obs = np.bincount(inv, weights=g) / cnt
        self.nodes = np.array(np.unravel_index(uniq, rf.shape)).T  # (nd, 3)
        self.n_data = len(uniq)
        self.noise_var = nugget / cnt                       # per node
        self._node_idx = tuple(self.nodes.T)

        xyz = self.nodes * sp
        d = xyz[:, None, :] - xyz[None, :, :]
        C = rf.cov(d[..., 0], d[..., 1], d[..., 2]) + np.diag(self.noise_var)
        from scipy.linalg import cho_factor
        self._cho = cho_factor(C, lower=True)
        self._xyz = xyz
        self.mean_gaussian = self._krige(self.g_obs)        # SK estimate
        self._kvar = None

    def _krige(self, r):
        from scipy.linalg import cho_solve
        alpha = cho_solve(self._cho, r)
        v = np.zeros(self.rf.shape)
        v[self._node_idx] = alpha
        return self.gen.apply_covariance(v)

    def sample_gaussian(self, rng=None) -> np.ndarray:
        """One conditional realisation in standard-Gaussian space."""
        rng = np.random.default_rng(rng)
        gu = self.gen.sample(rng)
        du = gu[self._node_idx]
        if np.any(self.noise_var > 0):
            du = du + np.sqrt(self.noise_var) * rng.standard_normal(self.n_data)
        return gu + self._krige(self.g_obs - du)

    def sample(self, rng=None) -> np.ndarray:
        """One conditional realisation in physical units."""
        return self.rf.from_gaussian(self.sample_gaussian(rng))

    def samples(self, n, rng=None) -> np.ndarray:
        rng = np.random.default_rng(rng)
        self.gen._spare = None
        return np.stack([self.sample(rng) for _ in range(n)])

    def kriging_variance(self, chunk: int = 20000) -> np.ndarray:
        """Exact conditional variance in Gaussian space,
        1 - k(x)^T (C_dd + N)^-1 k(x), for every grid node. O(N n_d^2)."""
        if self._kvar is not None:
            return self._kvar
        from scipy.linalg import solve_triangular
        L = np.tril(self._cho[0])
        x, y, z = np.meshgrid(*self.rf.grid(), indexing="ij")
        pts = np.stack([x.ravel(), y.ravel(), z.ravel()], axis=1)
        out = np.empty(len(pts))
        for s in range(0, len(pts), chunk):
            p = pts[s:s + chunk]
            d = p[:, None, :] - self._xyz[None, :, :]
            K = self.rf.cov(d[..., 0], d[..., 1], d[..., 2])      # (chunk, nd)
            W = solve_triangular(L, K.T, lower=True)
            out[s:s + chunk] = self.rf.cov.variance - np.sum(W ** 2, axis=0)
        self._kvar = np.clip(out, 0.0, None).reshape(self.rf.shape)
        return self._kvar

    def conditional_mean(self) -> np.ndarray:
        """E[X | data] in physical units (exact for both marginals)."""
        m = self.mean_gaussian
        if self.rf.marginal == "normal":
            return self.rf.mean + self.rf.std * m
        mu, s = lognormal_params(self.rf.mean, self.rf.std / self.rf.mean)
        return np.exp(mu + s * m + 0.5 * s ** 2 * self.kriging_variance())

    def conditional_std(self) -> np.ndarray:
        """Std[X | data] in physical units (exact for both marginals)."""
        v = self.kriging_variance()
        if self.rf.marginal == "normal":
            return self.rf.std * np.sqrt(v)
        _, s = lognormal_params(self.rf.mean, self.rf.std / self.rf.mean)
        return self.conditional_mean() * np.sqrt(np.expm1(s ** 2 * v))


def read_boreholes_csv(path):
    """Read borehole data from CSV with header ``borehole,x,y,z,value``.

    Returns (ids, coords (n,3), values (n,)). Coordinates are in the grid
    frame: x, y horizontal, z elevation above the bottom of the grid.
    """
    import csv
    ids, xyz, val = [], [], []
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            ids.append(row["borehole"])
            xyz.append([float(row["x"]), float(row["y"]), float(row["z"])])
            val.append(float(row["value"]))
    return np.array(ids), np.array(xyz), np.array(val)


# ---------------------------------------------------------------------------
# Utilities used for verification
# ---------------------------------------------------------------------------
def local_average(field: np.ndarray, k) -> np.ndarray:
    """Average over non-overlapping blocks of k=(kx,ky,kz) nodes."""
    kx, ky, kz = np.broadcast_to(np.asarray(k, int), (3,))
    nx, ny, nz = (s // b for s, b in zip(field.shape[-3:], (kx, ky, kz)))
    f = field[..., :nx * kx, :ny * ky, :nz * kz]
    lead = f.shape[:-3]
    f = f.reshape(lead + (nx, kx, ny, ky, nz, kz))
    return f.mean(axis=(-5, -3, -1))


def markov_variance_function_1d(T, theta):
    """Closed-form variance function of a 1D Markov process:

    gamma(T) = (theta^2 / (2 T^2)) * (2T/theta - 1 + exp(-2T/theta)).
    """
    T = np.asarray(T, float)
    a = 2.0 * T / theta
    return np.where(T > 0, 2.0 / np.where(a > 0, a, 1) ** 2 * (a - 1 + np.exp(-a)), 1.0)
