## NNPWS

This project provides a C++/Python class implementing the [IAPWS-97](https://iapws.org/documents/release/IF97-Rev) standard for water and steam using neural networks instead of polynomials.

## Introduction

Numerical simulations of water and steam require thermodynamics function that can be costly in terms of computational time.
The International Association for the Properties of Water and Steam (IAPWS) did an extensive survey of experimental data and proposed functions aimed at an industrial use in 1997.
The original [IAPWS-97](https://iapws.org/documents/release/IF97-Rev) functions use polynomials of very large degree. Examples of packages implementing these functions are [CoolProp](https://coolprop.org/) (C++), [FreeSteam](https://github.com/qingfengxia/freesteam)  (C++) and [iapws](https://iapws.readthedocs.io) (Python).  
We provide a new implementation of these functions based on neural networks to improve the performance. In order to facilitate their use in numerical simulation, the implementation allows pressure-temperature (P,T), pressure-enthalpy (P,h) and density-internal energy (ρ,e) couples as input parameters.  
We also  provide error and computational time estimates ([performance](PERFORMANCE.md)).

## Installation

```bash
git clone https://github.com/ndjinga/NNPWS NNPWS_SRC
mkdir build
cd build
cmake ../NNPWS_SRC -DCMAKE_INSTALL_PREFIX=../path/to/install/folder -DNNPWS_WITH_PYTHON=ON -DNNPWS_WITH_TESTS=ON -DNNPWS_WITH_DOCUMENTATION=ON
make
make test 
make doc
make install 
```

Minimal build, without the optional dependencies:

```bash
cmake ../NNPWS_SRC -DNNPWS_WITH_PYTHON=OFF -DNNPWS_WITH_DOCUMENTATION=OFF
make
```

## Prerequisites
+ CMake, mandatory. Package 'cmake' on Fedora and Ubuntu.
+ python (optional), required if '-DNNPWS_WITH_PYTHON=ON'.  
  Package 'python-devel' on Fedora, 'python-dev' on Ubuntu.
+ SWIG (optional), required if '-DNNPWS_WITH_PYTHON=ON'. Package 'swig' on Fedora and Ubuntu.
+ matplotlib (optional), required if '-DNNPWS_WITH_TESTS=ON' and '-DNNPWS_WITH_PYTHON=ON'.  
  Used for curve plotting in Python tests. Package 'python-matplotlib' on Fedora and Ubuntu.
+ CUDA (optional), required if '-DNNPWS_WITH_CUDA=ON'. Runs the batch functions on the GPU ('-DCMAKE_CUDA_ARCHITECTURES' defaults to the local GPU with CMake 3.24 or later).
+ Doxygen (optional), required if '-DNNPWS_WITH_DOCUMENTATION=ON'.  
  Package 'doxygen' on Ubuntu and fedora.

## Models

The models are stored in `resources/models/`. Each JSON file contains the networks, their normalisations and the validity domain. One network is trained per IAPWS-97 region.

| Model | Inputs → outputs | Files | Max. relative error |
|---|---|---|---:|
| Gibbs free energy | (T, P) → g and its derivatives: s, v, ρ, h, u, cp, κ | `PT/DNN_TP_PUBLIC.json` (`.pt`) | 0.50 % |
| Backward (P, h) | (P, h) → T | `PH/DNN_PH_PUBLIC.json` (`.pt`) | 0.12 % |
| Backward (ρ, e) | (ρ, e) → P, T | `RHO_E/DNN_RhoE_PUBLIC.json` (`.pt`) | 0.03 % |
| Viscosity | (T, P) → μ | `MU/DNN_MU_PUBLIC.json` | 0.014 % |
| Thermal conductivity | (T, P) → k | `K/DNN_K_PUBLIC.json` | 0.053 % |

Validity domain: 273.15–1273 K and 0.1–21.5 MPa, below the critical point (647.1 K, 22.064 MPa), where cp and the compressibility diverge.
The errors are the maximum relative errors observed against IAPWS-97 on about 95,000 points, for the model outputs and the derived properties.
The `.pt` files are the PyTorch versions of the models; NNPWS reads only the `.json` files. `legacy/` keeps the previous models.

## Usage

Paths relative to `resources/models/`:

```cpp
NNPWS w(PT, "PT/DNN_TP_PUBLIC.json");
w.setTransportModels("MU/DNN_MU_PUBLIC.json", "K/DNN_K_PUBLIC.json");   // optional
w.setPT(0.1, 293.0);                        // P [MPa], T [K]
double rho = w.getDensity(), mu = w.getViscosity(), k = w.getThermalConductivity();

NNPWS wh(PH, "PT/DNN_TP_PUBLIC.json", "PH/DNN_PH_PUBLIC.json");
wh.setPH(10.0, 3000.0);                     // P [MPa], h [kJ/kg]

NNPWS we(RhoE, "PT/DNN_TP_PUBLIC.json", "RHO_E/DNN_RhoE_PUBLIC.json");
we.setRhoE(998.2363, 83.2839);              // ρ [kg/m3], e [kJ/kg]
```

Many points at once (fastest, CPU or CUDA); points outside the domain give NaN:

```cpp
std::vector<double> P = {0.1, 10.0}, T = {293.0, 600.0}, mu, k;
std::vector<FastResult> g;                  // g and its first and second derivatives in P and T
NNPWS::compute_batch_PT(P, T, g, "PT/DNN_TP_PUBLIC.json");
NNPWS::compute_batch_mu_k(P, T, mu, k, "MU/DNN_MU_PUBLIC.json", "K/DNN_K_PUBLIC.json");
double rho = 1.0 / (g[0].dG_dP * 1e-3), h = g[0].G - T[0] * g[0].dG_dT;
```

`compute_batch_PH(P, h, T, g, ...)` and `compute_batch_RhoE(rho, e, P, T, g, ...)` also return the computed T (and P).

Inputs outside the validity domain raise an exception. For a liquid-vapour mixture, `setPH` and `setRhoE` return the right P and T, but the other properties are those of a single phase.

## Examples

The models are trained with PyTorch and exported to `resources/models/`.
`nnpws_run` evaluates one model alone on values typed in the terminal (from the build directory):

```bash
./tests/nnpws_run ../resources/models/PT/DNN_TP_PUBLIC.json        # "T P"   -> g
./tests/nnpws_run ../resources/models/MU/DNN_MU_PUBLIC.json        # "T P"   -> μ
./tests/nnpws_run ../resources/models/K/DNN_K_PUBLIC.json          # "T P"   -> k
./tests/nnpws_run ../resources/models/PH/DNN_PH_PUBLIC.json        # "P h"   -> T
./tests/nnpws_run ../resources/models/RHO_E/DNN_RhoE_PUBLIC.json   # "rho e" -> P, T
```

`nnpws_bench` gives the computation time of each function on random points (CPU, and GPU if built with CUDA):

```bash
./tests/nnpws_bench ../resources/models/ PUBLIC
```
