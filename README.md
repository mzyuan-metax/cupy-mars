# cupy-mars

仓库地址：`https://github.com/mzyuan-metax/cupy-mars.git`

## 概述

CuPy 是 NumPy & SciPy 的 GPU 加速实现：提供与 NumPy 兼容的 ndarray、ufunc、FFT、linalg、
sparse、random 等 API，计算内核经运行时 JIT（NVRTC 接口）编译到 GPU 执行。本仓库将 CuPy
移植到 Mars HTHPCC 平台：保留上游 `import cupy` 命名空间与全部 API 使用方式（零改动），
运行时对接 hc 运行时与计算库（hcBLAS/hcRAND/hcSOLVER/hcSPARSE/hcFFT），JIT 主路径对接
hcrtc NVRTC 等价编译器。

> 上游源：[cupy/cupy](https://github.com/cupy/cupy)（MIT License）。
> **Mars 版本**：`cupy14.3.0-hpcc3.10.2.6`——本仓发布版本标识；其余版本线信息见 tags 与
> [AGENTS.md](AGENTS.md)。

## 特性

**支持**：
- NumPy 兼容 API 面（ndarray / ufunc / 广播 / 索引 / dtype 全谱含 fp16、bf16、复数）
- 运行时 JIT 内核：`RawKernel` / `RawModule` / `ElementwiseKernel` / `ReductionKernel`
- 归约、扫描、排序、索引 kernel
- FFT：`cupy.fft.fft` / `ifft` / `rfft` / `fft2` / `fftn` 全族
- linalg：`cupy.linalg.matmul` / `solve` / `inv` / `det` / `eig` / `svd` / `qr` / `cholesky`
- sparse：`cupyx.scipy.sparse` CSR / CSC / COO / BSR 族
- random：`cupy.random.uniform` / `normal` / `randint` / `Generator`
- DLPack 交换、bfloat16 dtype

**不支持 / 已知限制**（细节与替代路径见 [AGENTS.md](AGENTS.md) §7 与 COVERAGE.md）：
- NCCL 多 GPU 集合通信（`cupy.cuda.nccl.available` 为 False；多 GPU 场景建议
  torch.distributed/HCCL 编排）
- cuTENSOR、cuSPARSELt
- Jitify 预处理模式（`RawKernel(..., jitify=True)`）
- LTOIR 路径、可重定位设备代码（RDC）

**分支与版本特性**：

| 分支 | 版本 | 特性要点 |
|---|---|---|
| `main` | v14.3.0 | 主线：稳定线，与 RAPIDS 26.12 依赖对齐 |
| `12.0` | v12.0.0 | 厂商对齐线（hcpy 代际）；状态见 AGENTS.md |

## 编译

前置条件：Mars HTHPCC SDK（含 cu-bridge）+ Python ≥3.11 + Cython ≥3.2 + numpy ≥2.0。

```bash
export CUPY_INSTALL_USE_HPCC=1 CUPY_USE_CUDA_PYTHON=0
python setup.py bdist_wheel
```

完整构建环境（cu-bridge 包装目录、include/library 路径、编译标志）见
[AGENTS.md](AGENTS.md) §4。

## 验证

```bash
python validate_numpy_parity.py
python validate_jit_kernel.py
python dump_api_surface.py
```

测试条件：Mars GPU（空闲卡）；逐项测试数据在 [AGENTS.md](AGENTS.md) §6。

## 运行

```bash
pip install cupy-14.3.0+cupy14.3.0.hpcc3.10.2.6-cp312-cp312-linux_x86_64.whl
python -c "import cupy; a = cupy.arange(10); print((a * 2).sum())"
```

- Demo 案例：`examples/`（上游示例目录）
- 算子覆盖率与 API 支持率：见 COVERAGE.md

## Release 情况

各版本以 tag 发布（`v14.3.0` / `v12.0.0`，与上游同名），预编译 wheel 见附件；见
[Releases](https://github.com/mzyuan-metax/cupy-mars/releases) 页。许可与引用：见
[LICENSE](LICENSE)（MIT）；若对您的研究有帮助，请引用原始工作（bibtex 见上游仓库
CITATION.bib）。

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.