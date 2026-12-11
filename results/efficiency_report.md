# rf3d computational efficiency

* machine: 4 logical CPUs
* python 3.13.15, numpy 2.4.3, scipy 1.18.0
* model: separable Markov, theta = (10, 10, 2) m, spacing (0.5, 0.5, 0.25) m
* times are wall-clock, best of 3 repeats

## 1. Circulant embedding (unconditional)

| grid | N nodes | embedding M | set-up (s) | per realisation, 1 thread (s) | per realisation, all threads (s) | realisations / s | embedding memory (MB) |
|---|---|---|---|---|---|---|---|
| (16, 16, 8) | 2,048 | 12,600 | 0.001 | 0.0003 | 0.0003 | 3241.7 | 0 |
| (24, 24, 12) | 6,912 | 50,688 | 0.003 | 0.0013 | 0.0012 | 859.4 | 2 |
| (32, 32, 16) | 16,384 | 119,070 | 0.006 | 0.0029 | 0.0032 | 308.4 | 5 |
| (48, 48, 24) | 55,296 | 442,368 | 0.023 | 0.0120 | 0.0115 | 86.6 | 17 |
| (64, 64, 32) | 131,072 | 1,000,188 | 0.051 | 0.0283 | 0.0275 | 36.3 | 38 |
| (96, 96, 48) | 442,368 | 3,538,944 | 0.224 | 0.1407 | 0.0983 | 10.2 | 135 |
| (128, 128, 64) | 1,048,576 | 8,257,536 | 0.447 | 0.2249 | 0.2200 | 4.5 | 315 |

Fitted scaling (N >= 2e4): per realisation ~ N^1.04 (1 thread), N^1.01 (all threads); theory O(M log M) with M ~ 8N.
Multi-threading speed-up at the largest grid: 1.0x.
Note: one complex FFT yields two independent realisations, so the per-realisation time is half the FFT time.

## 2. Cholesky decomposition (reference method)

| grid | N nodes | set-up (s) | per realisation (s) | matrix memory (MB) | CE per realisation, same grid (s) |
|---|---|---|---|---|---|
| (6, 6, 6) | 216 | 0.006 | 5.39e-06 | 0 | 5.18e-05 |
| (8, 8, 8) | 512 | 0.235 | 1.39e-05 | 2 | 9.11e-05 |
| (10, 10, 10) | 1,000 | 0.171 | 4.54e-05 | 8 | 1.58e-04 |
| (12, 12, 12) | 1,728 | 0.522 | 1.49e-04 | 23 | 2.59e-04 |
| (14, 14, 14) | 2,744 | 1.704 | 4.06e-04 | 57 | 4.38e-04 |
| (16, 16, 16) | 4,096 | 3.535 | 1.13e-03 | 128 | 9.28e-04 |

Fitted scaling: set-up ~ N^2.19, per realisation ~ N^2.26 (theory N^3 and N^2; at these small N the O(N^2) matrix assembly still dominates the set-up, so the N^3 factorisation term is not yet visible).
Extrapolated to the largest CE grid (N = 1,048,576): Cholesky needs 8.0 TiB for the matrix and ~686 days of factorisation (N^3 extrapolation), vs 0.4 s set-up and 0.22 s per realisation for CE.

## 3. Conditional simulation, grid (64, 64, 32) (N = 131,072)

Unconditional realisation on this grid: 0.0277 s

| data n_d | set-up (s) | per conditional realisation (s) | overhead vs unconditional | exact kriging-variance map (s) |
|---|---|---|---|---|
| 10 | 0.132 | 0.0735 | 2.65x | 0.18 |
| 50 | 0.048 | 0.0720 | 2.59x | 0.81 |
| 200 | 0.051 | 0.0723 | 2.61x | 3.32 |
| 500 | 0.110 | 0.0698 | 2.52x | 8.10 |
| 1000 | 0.213 | 0.0901 | 3.25x | skipped (O(N n_d^2)) |
| 2000 | 0.640 | 0.1646 | 5.93x | skipped (O(N n_d^2)) |

Per conditional realisation = one unconditional FFT realisation + one real FFT convolution (kriging of the residual) + an O(n_d^2) solve. Dense kriging would instead need an N x n_d matrix (2.0 GB for n_d = 2000).
