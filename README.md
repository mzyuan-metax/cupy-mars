# cupy-mars

[中文版](README_CN.md)

Repository: `https://github.com/mzyuan-metax/cupy-mars.git`

## 1. Overview

CuPy is a GPU-accelerated implementation of NumPy & SciPy: it provides a
NumPy-compatible ndarray, ufuncs, FFT, linalg, sparse, and random APIs, with
compute kernels compiled to the GPU at runtime through an NVRTC-style JIT
interface. This repository ports CuPy to the Mars HTHPCC platform: the upstream
`import cupy` namespace and the full API usage are preserved unchanged, while
the runtime binds to the hc runtime and compute libraries (hcBLAS / hcRAND /
hcSOLVER / hcSPARSE / hcFFT), and the main JIT path binds to the hcrtc
NVRTC-equivalent compiler.

> Upstream source: [cupy/cupy](https://github.com/cupy/cupy) (MIT License).
>
> **Versions** (full support matrix):
>
> | Branch | Upstream version | Status | Notes |
> |---|---|---|---|
> | `main` (default) | v14.3.0 | Released (tag + Release + wheel) | Mainline stable line |
> | `12.0` | v12.0.0 | Released (tag + Release + wheel) | Vendor-alignment line (hcpy generation) |

## 2. Features

**Supported**:

- NumPy-compatible API surface (ndarray / ufunc / broadcasting / indexing /
  full dtype spectrum incl. fp16 and complex)
- Runtime JIT kernels: `RawKernel` / `RawModule` / `ElementwiseKernel` /
  `ReductionKernel` (wnvrtc/hcrtc path)
- Reductions, scans, sorting, indexing kernels (64-lane warp semantics)
- FFT: `cupy.fft.fft` / `ifft` / `rfft` / `fft2` / `fftn` full family (hcFFT)
- linalg: `matmul` / `solve` / `inv` / `det` / `svd` / `qr` / `cholesky` /
  `eigh` / `eigvalsh` / `lstsq` (hcSOLVER path)
- sparse: `cupyx.scipy.sparse` CSR / CSC / COO / BSR families (hcSPARSE, incl.
  the legacy gthr API family)
- random: `cupy.random.uniform` / `normal` / `randint` / `Generator` (hcRAND)
- DLPack exchange header path; ndimage (main line: filter kernels green)

**Not supported / known limitations** (details and workarounds:
[AGENTS.md](AGENTS.md) §7 and [COVERAGE.md](COVERAGE.md) §3):

- NCCL multi-GPU collectives (`cupy.cuda.nccl` unavailable; use
  torch.distributed/HCCL for multi-GPU)
- CUB accelerator path (generic reduction fallback, semantics unchanged)
- cuTENSOR, cuSPARSELt; jitify mode; LTOIR; RDC; `linalg.eig`/`eigvals`
  (hcsolver has no geev — use `eigh`/`eigvalsh` for symmetric matrices)
- fp32 GEMM runs at TF32-class precision (platform library behavior; use fp64
  for strict accuracy)

## 3. Functionality

Core capability: GPU-accelerated NumPy/SciPy-compatible array computing
(scientific computing, matrix operations, FFT, sparse linear algebra, random
numbers, custom JIT kernels), with zero API difference from upstream.

**Test coverage** (measured on real Mars GPUs; lists in `mars/reports/`,
reproduction via `mars/tests/run_all.sh`):

- **Operators**: main line 14/14 operator families pass parity checks
  (coverage 100%); 12.0 line 13/13 involved families pass (two gaps — COO→CSR
  duplicate entries and ndimage jitify — are itemized in
  `mars/reports/ops-coverage.md`).
- **Function APIs**: main line smoke surface 113/116 (support rate 97.4%;
  gaps: eig/eigvals/csr_solve); 12.0 line 102/104 (support rate 98.1%; plus
  9 ndimage filter items marked initially-unsupported pending deeper
  investigation) — see `mars/reports/api-coverage.md`.
- numpy parity 21/21, JIT kernels 9/9, SoftLink backend smoke 8/8, patch-surface
  regression 26/26 (main) / 18/18 (12.0); both lines fully green on the
  2026-12-25 runner run.

## 4. Prompt

```text
Build and verify cupy-mars on a Mars HTHPCC real machine:
export CUPY_INSTALL_USE_HPCC=1 CUPY_USE_CUDA_PYTHON=0
(include whitelist excludes thrust/hctlass/cub/cute;
 CXXFLAGS="-include climits -fpermissive")
taskset -c 0-7 nice -n 10 python setup.py bdist_wheel
pip install dist/cupy-*.whl
CUDA_VISIBLE_DEVICES=<free> bash mars/tests/run_all.sh   # one-shot test suite
python -c "import cupy; print((cupy.arange(10)*2).sum())"
```

Full version and constraints: [mars/PROMPT.md](mars/PROMPT.md).

## 5. Build

```bash
export CUPY_INSTALL_USE_HPCC=1 CUPY_USE_CUDA_PYTHON=0
python setup.py bdist_wheel
```

Full build environment (cu-bridge wrapper dir, include/library paths, compiler
flags): [mars/QUICK_START.md](mars/QUICK_START.md) and
[AGENTS.md](AGENTS.md) §4.

## 6. Verification

```bash
CUDA_VISIBLE_DEVICES=1 bash mars/tests/run_all.sh
```

One-shot coverage: patch-surface regression / SoftLink backend smoke / numpy
parity (21 items) / JIT kernels (9 items) / API surface dump. Condition: Mars
GPU (free card); itemized data in [AGENTS.md](AGENTS.md) §6 and `mars/reports/`.

## 7. Run (Demo)

```bash
pip install cupy-14.3.0+cupy14.3.0.hpcc3.10.2.6-cp312-cp312-linux_x86_64.whl
python -c "import cupy; a = cupy.arange(10); print((a * 2).sum())"
```

- Upstream examples directory: `examples/` (use at your discretion); detailed
  run instructions: [mars/QUICK_START.md](mars/QUICK_START.md).
- Performance baseline and measurements: [mars/PERF.md](mars/PERF.md)
  (SDK same-caliber hcBLAS/hcFFT baseline + CuPy absolute values).

## 8. Requirements

- **Hardware**: Mars GPU
- **Software baseline**: HTHPCC SDK ≥ 3.10.2.6 (incl. cu-bridge); Python ≥3.11
- **Key dependencies**:

| Dependency | Version | Notes |
|---|---|---|
| numpy | ≥2.0 (main) / ≥1.20,<1.27 (12.0 line) | runtime |
| Cython | ≥3.2,<3.3 (main) / ≥0.29.22,<3 (12.0 line) | build |
| cuda-pathfinder | any | unconditional setup.py dependency; not actually used on the hpcc branch |
| fastrlock | ≥0.5 | 12.0 line only |

- Dependency file: [mars/requirements.txt](mars/requirements.txt) (exact pins);
  installer: [mars/scripts/install_deps.sh](mars/scripts/install_deps.sh)
  (offline-aware).

## 9. Releases

Each version is released as a tag (`v14.3.0` / `v12.0.0`, same names as
upstream) with prebuilt wheel attachments; see the
[Releases](https://github.com/mzyuan-metax/cupy-mars/releases) page. License
and citation: see [LICENSE](LICENSE) (MIT); if this work helps your research,
please cite the original work (bibtex in the upstream repository CITATION.bib).

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.