# cupy-mars (12.0 alignment line)

Repository: `https://github.com/mzyuan-metax/cupy-mars.git` (branch `12.0`)

## 1. Overview

CuPy is a GPU-accelerated implementation of NumPy & SciPy: it provides a
NumPy-compatible ndarray, ufuncs, FFT, linalg, sparse, and random APIs, with
compute kernels compiled to the GPU at runtime through an NVRTC-style JIT
interface. This branch ports **CuPy v12.0.0** (the vendor-alignment line,
hcpy generation) to the Mars HTHPCC platform: the upstream `import cupy`
namespace and the full API usage are preserved unchanged, while the runtime
binds to the hc runtime and compute libraries (hcBLAS / hcRAND / hcSOLVER /
hcSPARSE / hcFFT). The NVRTC path uses a compile-time compat-header mechanism
(12.0-generation binding) plus runtime SoftLink for the newer APIs.

> Upstream source: [cupy/cupy](https://github.com/cupy/cupy) (MIT License).
>
> **Versions** (this branch only):
>
> | Branch | Upstream version | Status | Notes |
> |---|---|---|---|
> | `12.0` | v12.0.0 | Released (tag + Release + wheel) | Vendor-alignment line (hcpy generation); mainline v14.3.0 lives on `main` |

## 2. Features

**Supported**:

- NumPy-compatible API surface (ndarray / ufunc / broadcasting / indexing /
  full dtype spectrum incl. fp16 and complex)
- Runtime JIT kernels: `RawKernel` / `RawModule` / `ElementwiseKernel` /
  `ReductionKernel` (wnvrtc/hcrtc; template kernels need explicit `--std`,
  12.x strict typing)
- Reductions, scans, sorting, indexing kernels (64-lane warp semantics)
- FFT: `cupy.fft.fft` / `ifft` / `rfft` / `fft2` / `fftn` full family (hcFFT)
- linalg: `matmul` / `solve` / `inv` / `det` / `svd` / `qr` / `cholesky` /
  `eigh` / `eigvalsh` / `lstsq` (hcSOLVER path)
- sparse: `cupyx.scipy.sparse` CSR / CSC / COO / BSR families (hcSPARSE)
- random: `cupy.random.uniform` / `normal` / `randint` / `Generator` (hcRAND)
- ndimage non-filter functions (label / sum_labels / shift / rotate / zoom /
  mean / map_coordinates)

**Not supported / known limitations** (details and workarounds:
[AGENTS.md](AGENTS.md) §7 and [COVERAGE.md](COVERAGE.md) §3):

- NCCL multi-GPU collectives; CUB accelerator path (pure-Python stub, generic
  fallback); cudnn / cuTENSOR / cuSPARSELt (excluded)
- jitify mode — incl. the ndimage filter family on this line (9 items,
  JitifyException; non-filter functions unaffected)
- COO→CSR construction with **duplicate (row, col) entries** traps in the
  legacy hcspCoo2Csr kernel — deduplicate/sort before construction
  (mainline v14.3.0 handles duplicates correctly)
- LTOIR; RDC; `linalg.eig`/`eigvals` (hcsolver has no geev); `linalg.cross`
  (not in the upstream 12.0 API surface)
- fp32 GEMM runs at TF32-class precision (platform library behavior; use fp64
  for strict accuracy)

## 3. Functionality

Core capability: GPU-accelerated NumPy/SciPy-compatible array computing
(scientific computing, matrix operations, FFT, sparse linear algebra, random
numbers, custom JIT kernels), with zero API difference from upstream.

**Test coverage** (measured on real Mars GPUs; lists in `mars/reports/`,
reproduction via `mars/tests/run_all.sh`):

- **Operators**: 13/13 involved operator families pass parity checks (the
  COO→CSR duplicate-entry gap and the ndimage jitify gap are itemized in
  `mars/reports/ops-coverage.md`).
- **Function APIs**: smoke surface 102/104 (support rate 98.1%; plus 9 ndimage
  filter items marked initially-unsupported pending deeper investigation) —
  see `mars/reports/api-coverage.md`.
- numpy parity 21/21, JIT kernels 9/9, SoftLink backend smoke 8/8,
  patch-surface regression 18/18 — fully green on the 2026-12-25 runner.

## 4. Prompt

```text
Build and verify cupy-mars 12.0 line on a Mars HTHPCC real machine:
export CUPY_INSTALL_USE_HPCC=1 CUPY_USE_CUDA_PYTHON=0
(venv: py3.12 + numpy 1.26.4 + Cython 0.29.37 + fastrlock + setuptools shim;
 include whitelist excludes thrust/hctlass/cub/cute;
 CXXFLAGS="-include climits -fpermissive")
taskset -c 0-7 nice -n 10 python setup.py bdist_wheel
pip install dist/cupy-12.0.0*.whl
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
flags, 12.0-generation dependencies): [mars/QUICK_START.md](mars/QUICK_START.md)
and [AGENTS.md](AGENTS.md) §4.

## 6. Verification

```bash
CUDA_VISIBLE_DEVICES=1 bash mars/tests/run_all.sh
```

One-shot coverage: patch-surface regression / SoftLink backend smoke / numpy
parity (21 items) / JIT kernels (9 items) / API surface dump. Condition: Mars
GPU (free card); itemized data in [AGENTS.md](AGENTS.md) §6 and `mars/reports/`.

## 7. Run (Demo)

```bash
pip install cupy-12.0.0+cupy12.0.0.hpcc3.10.2.6-cp312-cp312-linux_x86_64.whl
python -c "import cupy; a = cupy.arange(10); print((a * 2).sum())"
```

- Upstream examples directory: `examples/` (use at your discretion); detailed
  run instructions: [mars/QUICK_START.md](mars/QUICK_START.md).
- Performance baseline and measurements: [mars/PERF.md](mars/PERF.md)
  (SDK same-caliber hcBLAS/hcFFT baseline + CuPy absolute values).

## 8. Requirements

- **Hardware**: Mars GPU
- **Software baseline**: HTHPCC SDK ≥ 3.10.2.6 (incl. cu-bridge); Python 3.12
- **Key dependencies**:

| Dependency | Version | Notes |
|---|---|---|
| numpy | ≥1.20,<1.27 | runtime (1.26.4 verified) |
| Cython | ≥0.29.22,<3 | build (0.29.37 verified with setuptools shim) |
| fastrlock | ≥0.5 | runtime + build (removed in 14.x) |
| setuptools | any recent | build (distutils shim required on py3.12) |

- Dependency file: [mars/requirements.txt](mars/requirements.txt) (exact pins);
  installer: [mars/scripts/install_deps.sh](mars/scripts/install_deps.sh)
  (offline-aware).

## 9. Releases

This version is released as tag `v12.0.0` (same name as upstream) with a
prebuilt wheel attachment; see the
[Releases](https://github.com/mzyuan-metax/cupy-mars/releases) page. License
and citation: see [LICENSE](LICENSE) (MIT); if this work helps your research,
please cite the original work (bibtex in the upstream repository CITATION.bib).

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.