# rf3d — 2D and 3D random field simulation (Python)

Simulates stationary Gaussian and lognormal random fields on regular 2D and 3D grids,
for example spatially variable soil properties in probabilistic geotechnical
analysis.

## Files

| File | Purpose |
|---|---|
| `rf3d.py` | The library: covariance models, the circulant embedding generator, a Cholesky reference generator, marginal transforms and utilities |
| `verify.py` | Benchmark and verification suite. It writes its results to `results/` |
| `simulate_acf_models.py` | Command-line tool to simulate fields for any of the 10 autocorrelation models, plus a verification of every model |
| `conditional_simulation.py` | Conditional simulation from borehole data: command-line tool, synthetic-site demo and verification |
| `benchmark_efficiency.py` | Timing and memory benchmark. It writes `results/efficiency_report.md` |
| `rf2d.py` | 2D random fields (x–z cross-sections), unconditional and conditional on boreholes, plus a command-line tool |
| `verify_2d.py` | Verification, timing and demo for the 2D generator |
| `data/example_boreholes_2d.csv` | **Synthetic** 2D borehole data (3 boreholes) written by `verify_2d.py`. It is not real site data |
| `data/example_boreholes.csv` | **Synthetic** borehole data (5 boreholes) sampled from a simulated field by the demo. It is not real site data |
| `results/verification_report.txt` | Report from the last run |
| `results/*.png` | Covariance reproduction, the variance function of local averages, and an example field |

Requires Python 3.9 or later, numpy and scipy (`pip install -r requirements.txt`). matplotlib is only needed for the figures.

## Usage

```python
import rf3d

# Undrained strength: lognormal, mean 20 kPa, COV 0.3,
# scale of fluctuation 8 m horizontal / 2 m vertical (separable Markov)
cov = rf3d.SeparableMarkov(variance=1.0, corr_len=(8, 8, 2))
rf = rf3d.RandomField3D(cov, shape=(64, 64, 32), spacing=(0.5, 0.5, 0.25),
                        mean=20.0, std=6.0, marginal="lognormal")
su = rf.sample(rng=42)            # ndarray (64, 64, 32)

# Low-level: zero-mean Gaussian realisations
ce = rf3d.CirculantEmbedding(rf3d.Matern(1.0, 2.0, nu=1.5), (64, 64, 32), 0.5)
g = ce.samples(100, rng=0)        # (100, 64, 64, 32)
```

## 2D random fields ([rf2d.py](rf2d.py))

Use this for vertical cross-sections (slopes, embankments, foundations) in x–z.

* A 2D grid (nx, nz) is generated as the 3D grid (nx, 1, nz) by the same verified circulant-embedding engine, with every covariance evaluated at hy = 0.
* All 10 autocorrelation models are available, as is conditioning on boreholes.
* Any model that is valid in 3D is also valid in 2D.

```python
import rf2d
rf = rf2d.RandomField2D("snx", theta=(20.0, 2.0), shape=(200, 40),
                        spacing=(0.5, 0.25), mean=20, std=6, marginal="lognormal")
su = rf.sample(rng=1)                          # ndarray (nx, nz)

_, xz, val = rf2d.read_boreholes_2d_csv("data/example_boreholes_2d.csv")
crf = rf.condition(xz, val)                    # coords (x, z); z = elevation
su_c = crf.sample(rng=2)
m, s = crf.conditional_mean(), crf.conditional_std()
```

To run from the command line (CSV header `borehole,x,z,value`; leave out `--boreholes` for an unconditional field):

```powershell
python rf2d.py --model snx --theta 12 1.5 --shape 241 61 --spacing 0.25 0.25 --mean 20 --std 6 --marginal lognormal --n 5 --seed 1 --boreholes data/example_boreholes_2d.csv --png --out results/fields/section
```

**Verification: 50/50 checks passed** (`python verify_2d.py`, 80 s; report in `results/verification_2d_report.txt`).

| ID | Check | Result |
|---|---|---|
| D1 | Covariance reproduced by the embedding, 10 models | exact, error ≤ 3e-16 |
| D2 | Ensemble covariance against theory along x, z and the diagonal (3 000 realisations × 10 models, 67 lags each) | max \|z\| 1.5–2.8, variance within 0.5 % |
| D3 | Circulant embedding against Cholesky on the full 168 × 168 covariance matrix, 10 models | max \|z\| ≤ 4.5 (threshold 5) |
| D4 | Variance function of local averages, separable 2D Markov field: γ = g(Tx)·g(Tz) | matches exact discrete theory (\|z\| ≤ 1.5); within 0.6 % of the closed form at T = θ–2θ |
| D5 | Lognormal marginal (mean 20, COV 0.3) | mean 20.04, standard deviation 6.02, skewness 0.90 (target 0.93), KS p = 0.70 |
| D6 | Conditioning: data honoured (4e-14); FFT kriging = dense kriging (1e-15); conditional variance 1 − ρ² for a single datum (all models) and 1 − ρx(d)² next to a full-depth borehole (separable models); ensemble variance against distance | all pass, max \|z\| 2.1 |

**Speed** (single thread): 256×64 takes 2.5 ms, 1024×256 takes 32 ms, and 2048×512 (1M nodes) takes 0.14 s per realisation. Time grows as ≈ N^1.04.

**Synthetic cross-section demo** (60 × 15 m, θh = 12 m, θv = 1.5 m, 3 boreholes): the error of the conditional mean is 5.35 kPa, against 6.39 kPa for the prior mean. The true field falls inside the simulated 90 % band at 90.3 % of nodes.

![2D models](results/2d_realisations.png)
![2D conditional demo](results/2d_conditional_demo.png)

## Autocorrelation models

**Separable models**: `rf3d.Separable(variance, theta=(θx, θy, θz), kind=...)`.

* The correlation is a product of 1D autocorrelation functions, one per axis.
* Each function is written in terms of the scale of fluctuation θ = 2∫₀^∞ ρ(τ)dτ.
* These are the five forms commonly used in geotechnical reliability work.
* A product of valid 1D correlations is a valid 3D correlation, so every one of these is admissible in 3D.

| `kind` | Name | ρ(τ) |
|---|---|---|
| `snx` | single exponential (Markov) | exp(−2\|τ\|/θ) |
| `csx` | cosine exponential | exp(−\|τ\|/θ)·cos(τ/θ) |
| `smk` | second-order Markov | (1 + 4\|τ\|/θ)·exp(−4\|τ\|/θ) |
| `sqx` | squared exponential (Gaussian) | exp(−π(τ/θ)²) |
| `bin` | binary noise (triangular) | 1 − \|τ\|/θ for \|τ\| ≤ θ, otherwise 0 |

`kind` can also be one per axis, e.g. `kind=("snx", "snx", "sqx")`. `SeparableMarkov` is the same as `kind="snx"`.

**Isotropic and ellipsoidal models**: r = |h/l| with l = (lx, ly, lz).

| Class | ρ(r) |
|---|---|
| `Exponential` | exp(−r) |
| `Gaussian` | exp(−r²) |
| `Matern(nu)` | 2^(1−ν)/Γ(ν)·(√(2ν) r)^ν·K_ν(√(2ν) r) |
| `Spherical` | 1 − 1.5r + 0.5r³ for r < 1, otherwise 0 (l is the range) |
| `Cauchy(beta)` | (1 + r²)^(−β) (power-law tail) |

### Command-line simulation ([simulate_acf_models.py](simulate_acf_models.py))

To simulate a field and save it:

```powershell
python simulate_acf_models.py simulate --model csx --theta 8 8 2 --shape 64 64 32 --spacing 0.5 0.5 0.25 --mean 20 --std 6 --marginal lognormal --n 5 --seed 1 --vtk --out results/fields/su_csx
```

This writes `su_csx.npy`, an array of shape (n, nx, ny, nz). With `--vtk` it also writes one `su_csx_###.vtk` file per realisation for ParaView.

The model choices are `snx csx smk sqx bin exponential gaussian matern spherical cauchy`. The Matérn smoothness is set with `--nu` and the Cauchy exponent with `--beta`.

To check every model against theory:

```powershell
python simulate_acf_models.py verify
```

This writes `results/acf_models_report.txt` and the `acf_*.png` figures.

**Last verification run: 35/35 checks passed** (800 realisations per model, 348 s):

* **A — definitions.** Each 1D function has ρ(0) = 1 and 2∫ρ = θ to six digits. The variance function also tends to θ/T at large T (T·γ(T)/θ = 0.999–1.000). This is the standard definition of θ.
* **B — 3D simulation.** For all 10 models the embedding is exact (error at most 4e-16), with no padding needed. The simulated covariance matches theory at 55 lags along x, y and z: max |z| = 1.2–3.1, variance within 0.4 %. This includes the negative lobe of `csx` and the finite range of `bin` and `spherical`.
* **C — independent method.** For all 10 models, circulant embedding and an exact Cholesky simulation (10 000 realisations each) are compared on the full 210 × 210 covariance matrix (44 100 entries). Both match the exact matrix and each other: max |z| 3.5–4.8, threshold 5.

![ACF check](results/acf_models_covariance_check.png)

## Method

**Circulant embedding:**

1. The covariance on the n-node grid is embedded in a periodic (block-circulant) covariance on a grid of size m ≥ 2(n−1). m is rounded up to a length with only small prime factors, which is fast for the FFT (`scipy.fft.next_fast_len`). Any m ≥ 2(n−1) reproduces the covariance exactly.
2. A 3D FFT of this covariance gives the eigenvalues.
3. Each realisation is `FFT(sqrt(λ/M)·(ε₁ + iε₂))`. Its real part and imaginary part are two independent fields that are exact in distribution.

If the minimal embedding has negative eigenvalues, the embedding is enlarged automatically. This happens for smooth covariances or long correlation lengths. Only the axes along which the covariance has not yet decayed are enlarged. If the memory limit (`max_cells`) is reached, the negative eigenvalues are clipped and a warning is issued.

## Conditional simulation from borehole data

`rf3d.ConditionalRandomField(rf, coords, values, nugget=0.0)` makes realisations that honour the observed data and keep the prior covariance model.

**Method:** kriging-based conditioning:

    G_c(x) = G_u(x) + k(x)ᵀ (C_dd + N)⁻¹ [g_obs − (G_u(x_d) + e)]

* G_u is an unconditional realisation, k(x) holds the covariances between x and the data, N is the measurement-error covariance (`nugget`, as a fraction of the variance), and e ~ N(0, N).
* G_c then has exactly the conditional Gaussian distribution. Its mean is the simple-kriging estimate and its covariance the simple-kriging covariance.
* Conditioning is done in standard-Gaussian space, so lognormal data are first transformed by ln.

**Practical notes:**

* Coordinates are in the grid frame: z is the elevation above the bottom of the grid. Each datum is assigned to its nearest grid node, and several data at one node are averaged. The largest snapping distance is reported as `max_snap_distance`.
* `conditional_mean()` and `conditional_std()` give the exact conditional moments in physical units, for both normal and lognormal fields.
* The mean and standard deviation of the prior are inputs (simple kriging). If you leave them out on the command line, they are estimated from the data, which ignores spatial correlation.

**Efficiency:** the term k(x)ᵀα, needed at every grid node, is a convolution of the covariance with the sparse weights α. It is evaluated by FFT on the same circulant embedding (`CirculantEmbedding.apply_covariance`). This matches the dense matrix product to about 1e-14. No N × n_d matrix is built.

```python
ids, xyz, val = rf3d.read_boreholes_csv("data/example_boreholes.csv")
rf  = rf3d.RandomField3D(rf3d.Separable(1, (10, 10, 2), "snx"), (81, 81, 41),
                         (0.5, 0.5, 0.25), mean=20, std=6, marginal="lognormal")
crf = rf3d.ConditionalRandomField(rf, xyz, val)
su  = crf.sample(rng=1)                       # one conditional realisation
m, s = crf.conditional_mean(), crf.conditional_std()
```

To run conditional simulation from the command line (CSV header `borehole,x,y,z,value`):

```powershell
python conditional_simulation.py simulate --csv data/example_boreholes.csv --model snx --theta 10 10 2 --shape 81 81 41 --spacing 0.5 0.5 0.25 --mean 20 --std 6 --marginal lognormal --n 20 --seed 1 --out results/fields/cond
```

To run the synthetic-site demo and the verification:

```powershell
python conditional_simulation.py demo
```

```powershell
python conditional_simulation.py verify
```

**Verification: 23/23 checks passed** (`results/conditional_report.txt`).

| ID | Check | Result |
|---|---|---|
| C1 | Data are honoured with nugget = 0 (normal and lognormal) | max \|sim − obs\| ≤ 2.5e-14 |
| C2 | FFT kriging against dense simple kriging (3 models, with and without nugget) | mean and variance agree to ≤ 2e-15 |
| C3 | Ensemble mean and full covariance matrix (≈ 150 000 entries) against the exact Gaussian posterior, 10 000 realisations | mean: max \|z\| 3.8; covariance: max \|z\| 4.9 (threshold 5 for ≈ 150 000 entries), rms z 1.0–1.2 |
| C4 | Analytical conditional variance: 1 − ρ(h)² next to a single datum (all 10 models); 1 − (ρx·ρy)² next to a full-depth borehole in a separable field | exact to ≤ 3e-16. Ensemble variance against distance from the borehole: max \|z\| 2.4 |
| C5 | Lognormal conditional mean and standard deviation against the exact formulas | max \|z\| 1.6 |

**Synthetic-site demo** (40 × 40 × 10 m, lognormal su with mean 20 kPa and COV 0.3, θh = 10 m and θv = 2 m, 5 boreholes):

* The true field lies inside the simulated 90 % band at 90.7 % of non-data nodes.
* The boreholes are about 3θh apart, so the error of the conditional mean only drops from 5.97 to 5.69 kPa. Uncertainty is reduced only within roughly θh of each borehole (see `results/conditional_demo_*.png`).

![conditional demo](results/conditional_demo_plan.png)
![variance vs distance](results/conditional_variance_vs_distance.png)

## Computational efficiency

Run `python benchmark_efficiency.py`. The full report is in [results/efficiency_report.md](results/efficiency_report.md). These figures are from a 4-thread desktop with numpy 2.4 and scipy 1.18.

| Grid | Nodes N | Embedding M | Set-up | Per realisation | Memory |
|---|---|---|---|---|---|
| 32×32×16 | 16 384 | 119 070 | 0.006 s | 0.003 s | 5 MB |
| 64×64×32 | 131 072 | 1.0 M | 0.05 s | 0.028 s | 38 MB |
| 128×128×64 | 1 048 576 | 8.3 M | 0.45 s | 0.22 s | 315 MB |

**Scaling of circulant embedding:**

* Time per realisation grows as ≈ N^1.0, as expected for O(M log M) with M ≈ 8N.
* One complex FFT gives two realisations.
* About 1/3 of the time is random-number generation and 2/3 is the FFT.

**Comparison with Cholesky:**

* Measured on grids up to 16³ (4 096 nodes): set-up ≈ N^2.2 and time per realisation ≈ N^2.3. Matrix assembly still dominates at these sizes; the factorisation itself is O(N³).
* At 1 M nodes Cholesky would need an 8 TiB matrix and about 690 days to factorise (extrapolated as N³). Circulant embedding takes 0.45 s to set up.

**Conditional simulation:**

* Each realisation costs 2.5–3.3× an unconditional one for up to 1 000 data points, and 5.9× for 2 000 (grid 64×64×32).
* The exact kriging-variance map costs O(N·n_d²): 8 s for 500 data points.

**Optimisations applied:**

* FFT-friendly embedding sizes: 1.8× faster FFT at 96×96×48.
* In-place complex noise.
* FFT kriging instead of dense N × n_d matrices.

**Threads:** multi-threaded FFTs (`workers=-1`) gave no speed-up on this 4-thread machine, so the default is `workers=1`. Larger machines may benefit.

![efficiency](results/efficiency_scaling.png)

## Verification

Run `python verify.py`. It takes about 3 minutes on a desktop. Each statistical check uses a z-score built from the standard error across independent realisations, and passes when |z| < 4.5. This threshold is Bonferroni-type and allows for about 100 simultaneous tests.

| ID | Benchmark | Basis |
|---|---|---|
| B1 | Covariance reconstructed from the embedding spectrum equals the target model, to machine precision. Also reproduces the known failure of the minimal embedding for a Gaussian covariance with a long correlation length, and shows that padding fixes it | published circulant-embedding theory |
| B2 | Ensemble covariance against the analytical C(h) along x, y, z and the diagonal for 4 models, including anisotropy. Also checks that the paired real and imaginary fields are independent | analytical |
| B3 | Circulant embedding against an exact Cholesky simulation: full 216×216 covariance matrices | independent method |
| B4 | Variance function of local averages for a separable 3D Markov field: γ(T) = (θ²/2T²)(2T/θ − 1 + e^(−2T/θ)), where γ₃ᴰ = γ(T₁)γ(T₂)γ(T₃) | published closed form |
| B5 | Lognormal transform: mean, standard deviation, skewness (3V + V³) and a KS test on ln X | standard lognormal relations |
| B6 | Matérn limits: ν = ½ gives the exponential model, and ν → ∞ approaches the Gaussian model | analytical |

Note on B4: the average of nodal values at spacing Δx is a midpoint quadrature of the continuous double integral.

* At Δx = θ/8 it is about 4 % above the closed form at T = θ.
* This bias is exact and deterministic, and it decreases as O(Δx²) (B4b).
* B4a therefore tests the 3D simulation against the exact discrete theory.
* B4c compares a fine-resolution simulation (Δx = θ/64) directly with the closed form.

### Results of the last run: 23/23 checks passed (167 s)

| Check | Key result |
|---|---|
| B1 embedding exactness | max error between the embedding covariance and the target 2e-16 to 1e-15 for all models. The minimal embedding for a Gaussian model with l = 3 is indefinite (λmin/λmax = −9e-9) and becomes exact after one padding step |
| B2 covariance against theory, 4 models × 44 lags | max |z| between 1.6 and 3.1, rms z between 0.7 and 1.3, variance within 0.3 % of the target. Correlation between the real and imaginary fields is +0.006 (z = +0.3) |
| B3 compared with Cholesky (46 656 matrix entries) | max |z|: 4.79 for circulant embedding, 4.08 for Cholesky, 4.26 for the two-sample comparison. These values are consistent with sampling noise over 46 656 entries |
| B4a 3D variance function against exact discrete theory | all |z| ≤ 1.4 for T/θ = 0.125 to 8 |
| B4b discrete theory against the closed form | difference converges as O(Δx²) (observed order 2.00) and is 0.001 % at Δx = θ/512 |
| B4c 1D simulation against the closed form | difference within 0.3 % for T ≤ 2θ and within 1.2 % (inside the sampling error) for larger T |
| B5 lognormal (mean 20, COV 0.3) | mean 19.92, standard deviation 6.06 (target 6.00), skewness 0.94 (target 0.93), KS p = 0.70 |
| B6 Matérn limits | difference between ν = ½ and exponential: 2e-16. Difference between ν = 60 and Gaussian: 4e-3 |

![B2](results/B2_covariance.png)
![B4](results/B4_variance_function.png)

## License

MIT. See [LICENSE](LICENSE).
