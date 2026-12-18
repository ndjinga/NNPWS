# NNPWS performance

Measured with the public models on 2 × Intel Xeon Bronze 3106 (16 cores) and an NVIDIA Quadro RTX 5000, Release build with OpenMP and CUDA 12.8.

Each time is the time per point over 2 million random points of the model domain (0.1–21.5 MPa, 273–1273 K), the same points for every library, best of 2 runs. NNPWS uses the batch functions `compute_batch_*`. CoolProp 6.6.0 runs on the 16 cores with one point per call. libtorch 2.9.1 runs the `.pt` models on the GPU, in double precision.

## Time per point (µs)

| Computation | NNPWS CPU 16 cores | libtorch GPU | NNPWS GPU | CoolProp IF97 | CoolProp BICUBIC ² | CoolProp HEOS |
|---|---:|---:|---:|---:|---:|---:|
| (P, T) → ρ, h, cp | 1.49 | 0.89 | **0.041** | 0.515 | 0.159 | 4.39 |
| (P, T) → ρ, h, cp, μ, λ | 2.27 | 1.27 | **0.073** | 2.59 | 0.162 | 7.05 |
| (P, T) → TRUST needs * | 2.27 | 1.27 | **0.073** | 4.41 | 0.710 | 11.4 |
| (P, h) → T, ρ, cp | 5.42 | 3.67 | **0.113** | 2.11 ¹ | 0.156 | 38.1 |
| (ρ, e) → P, T, cp | 2.62 | 1.10 | **0.061** | — | — | 12.3 |

\* What the multiphase solver of [TRUST](https://gitlab.com/cea-trust-platform/trust/trust-code) asks for each cell. Density ρ, enthalpy h, heat capacity cp, expansion β, and the derivatives of ρ and h in P and T all follow from the Gibbs free energy g and its derivatives, given by the PT network in one call. Viscosity μ and conductivity λ come from the MU and K networks. NNPWS thus does the same work as for the ρ, h, cp, μ, λ row.\
¹ Fails above 1073 K (20 % of the points).\
² Wrong near saturation in (P, T): more than 100 % error on ρ for 1 point in 1,000.\
— : not available in this CoolProp backend.

How many times NNPWS on GPU is faster:

| Computation | libtorch GPU | CoolProp IF97 | CoolProp BICUBIC | CoolProp HEOS |
|---|---:|---:|---:|---:|
| (P, T) | ×22 | ×13 | ×3.9 | ×107 |
| (P, T) + μ, λ | ×18 | ×36 | ×2.2 | ×97 |
| TRUST needs | **×18** | **×61** | **×9.8** | **×158** |
| (P, h) | ×32 | ×19 | ×1.4 | ×337 |
| (ρ, e) | ×18 | — | — | ×202 |

## GPU time per point by batch size (µs)

| Computation | 1,000 | 10,000 | 100,000 | 1 million | 2 million |
|---|---:|---:|---:|---:|---:|
| (P, T) | 0.22 | 0.071 | 0.051 | 0.041 | 0.041 |
| (P, T) + μ, λ | 0.49 | 0.14 | 0.094 | 0.072 | 0.073 |
| (P, h) | 0.61 | 0.20 | 0.15 | — | 0.11 |
| (ρ, e) | 0.51 | 0.12 | 0.078 | 0.061 | 0.061 |

## Precision

- On CPU, the batch functions give the same values as the point-by-point functions, within 2e-9 %.
- On GPU, NNPWS computes in mixed precision. The (P, h) network runs in float in regions 1 and 2, where one Newton step with the PT network then corrects T; elsewhere it stays in double. The maximum deviation from the CPU is 0.09 %.
- In (P, h), the maximum deviation of T from IAPWS-97 is 0.038 %.

## Running the benchmark

From the repository root:

```bash
OPT="-DNNPWS_WITH_PYTHON=OFF -DNNPWS_WITH_DOCUMENTATION=OFF"
cmake -S . -B build_cpu $OPT && cmake --build build_cpu --target nnpws_bench -j 16
cmake -S . -B build_cuda -DNNPWS_WITH_CUDA=ON $OPT && cmake --build build_cuda --target nnpws_bench -j 16
build_cpu/tests/nnpws_bench resources/models/ PUBLIC 2000000
build_cuda/tests/nnpws_bench resources/models/ PUBLIC 20000 2000000
```

With CUDA, the 3rd argument is the number of points for the CPU tables and the 4th for the GPU. CoolProp and libtorch were measured with separate programs on the same points.
