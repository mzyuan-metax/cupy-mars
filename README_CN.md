# cupy-mars

[English](README.md)

仓库地址：`https://github.com/mzyuan-metax/cupy-mars.git`

## 1. 概述

CuPy 是 NumPy & SciPy 的 GPU 加速实现：提供与 NumPy 兼容的 ndarray、ufunc、FFT、
linalg、sparse、random 等 API，计算内核经运行时 JIT（NVRTC 接口）编译到 GPU 执行。
本仓库将 CuPy 移植到 Mars HTHPCC 平台：保留上游 `import cupy` 命名空间与全部 API
使用方式（零改动），运行时对接 hc 运行时与计算库（hcBLAS/hcRAND/hcSOLVER/hcSPARSE/
hcFFT），JIT 主路径对接 hcrtc NVRTC 等价编译器。

> 上游源：[cupy/cupy](https://github.com/cupy/cupy)（MIT License）。
>
> **版本**（全版本支持矩阵）：
>
> | 分支 | 上游版本 | 状态 | 要点 |
> |---|---|---|---|
> | `main`（默认） | v14.3.0 | 已发布（tag + Release + wheel） | 主线稳定线 |
> | `12.0` | v12.0.0 | 已发布（tag + Release + wheel） | 厂商对齐线（hcpy 代际） |

## 2. 特性

**支持**：

- NumPy 兼容 API 面（ndarray / ufunc / 广播 / 索引 / dtype 全谱含 fp16、复数）
- 运行时 JIT 内核：`RawKernel` / `RawModule` / `ElementwiseKernel` /
  `ReductionKernel`（wnvrtc/hcrtc 路径）
- 归约、扫描、排序、索引 kernel（64-lane warp 语义）
- FFT：`cupy.fft.fft` / `ifft` / `rfft` / `fft2` / `fftn` 全族（hcFFT）
- linalg：`matmul` / `solve` / `inv` / `det` / `svd` / `qr` / `cholesky` /
  `eigh` / `eigvalsh` / `lstsq`（hcSOLVER 路径）
- sparse：`cupyx.scipy.sparse` CSR / CSC / COO / BSR 族（hcSPARSE，含 legacy
  gthr API 族）
- random：`cupy.random.uniform` / `normal` / `randint` / `Generator`（hcRAND）
- DLPack 交换头路径；ndimage（main 线 filter kernel 全绿）

**不支持 / 已知限制**（细节与替代路径见 [AGENTS.md](AGENTS.md) §7 与
[COVERAGE.md](COVERAGE.md) §3）：

- NCCL 多 GPU 集合通信（`cupy.cuda.nccl` 不可用；多 GPU 建议
  torch.distributed/HCCL 编排）
- CUB 加速器路径（通用归约回退，语义不变）
- cuTENSOR、cuSPARSELt；jitify 模式；LTOIR；RDC；`linalg.eig`/`eigvals`
  （hcsolver 无 geev——对称矩阵用 `eigh`/`eigvalsh`）
- fp32 GEMM 为 TF32 级精度（平台库行为；严格精度用 fp64）

## 3. 功能

核心功能：GPU 加速的 NumPy/SciPy 兼容数组计算（科学计算、矩阵运算、FFT、稀疏
线性代数、随机数、自定义 JIT 内核），API 与上游零差异。

**测试覆盖情况**（真机 Mars GPU 实测；清单见 `mars/reports/`，复现见
`mars/tests/run_all.sh`）：

- **算子**：main 线 14/14 算子族对拍通过（覆盖率 100%）；12.0 线 13/13 涉及族
  通过（COO→CSR 重复项与 ndimage jitify 两处缺口单列，见
  `mars/reports/ops-coverage.md`）。
- **函数 API**：main 线冒烟面 113/116（支持率 97.4%；eig/eigvals/csr_solve
  三处缺口）；12.0 线 102/104（支持率 98.1%；另有 9 项 ndimage filter 初判
  不支持待深挖）——见 `mars/reports/api-coverage.md`。
- numpy 对拍 21/21、JIT 内核 9/9、SoftLink 后端冒烟 8/8、补丁面回归
  26/26（main）/18/18（12.0），双线 2026-12-25 runner 实跑全绿。

## 4. 提示词

```text
在 Mars HTHPCC 真机上构建并验证 cupy-mars：
export CUPY_INSTALL_USE_HPCC=1 CUPY_USE_CUDA_PYTHON=0
（include 白名单排除 thrust/hctlass/cub/cute；CXXFLAGS="-include climits -fpermissive"）
taskset -c 0-7 nice -n 10 python setup.py bdist_wheel
pip install dist/cupy-*.whl
CUDA_VISIBLE_DEVICES=<空闲卡> bash mars/tests/run_all.sh   # 一键功能测试
python -c "import cupy; print((cupy.arange(10)*2).sum())"
```

完整版与约束见 [mars/PROMPT.md](mars/PROMPT.md)。

## 5. 编译

```bash
export CUPY_INSTALL_USE_HPCC=1 CUPY_USE_CUDA_PYTHON=0
python setup.py bdist_wheel
```

完整构建环境（cu-bridge 包装目录、include/library 路径、编译标志）见
[mars/QUICK_START.md](mars/QUICK_START.md) 与 [AGENTS.md](AGENTS.md) §4。

## 6. 验证

```bash
CUDA_VISIBLE_DEVICES=1 bash mars/tests/run_all.sh
```

一键覆盖：补丁面回归 / SoftLink 后端冒烟 / numpy 对拍（21 项）/ JIT 内核
（9 项）/ API 面采集。测试条件：Mars GPU（空闲卡）；逐项数据见
[AGENTS.md](AGENTS.md) §6 与 `mars/reports/`。

## 7. 运行（Demo）

```bash
pip install cupy-14.3.0+cupy14.3.0.hpcc3.10.2.6-cp312-cp312-linux_x86_64.whl
python -c "import cupy; a = cupy.arange(10); print((a * 2).sum())"
```

- 上游示例目录：`examples/`（按需自取）；详细运行说明见
  [mars/QUICK_START.md](mars/QUICK_START.md)。
- 性能基线与实测：[mars/PERF.md](mars/PERF.md)（SDK 同口径 hcBLAS/hcFFT 基线
  + CuPy 绝对值）。

## 8. Requirements

- **硬件**：Mars GPU
- **软件门槛**：HTHPCC SDK ≥ 3.10.2.6（含 cu-bridge）；Python ≥3.11
- **关键依赖**：

| 依赖 | 版本 | 说明 |
|---|---|---|
| numpy | ≥2.0（main）/ ≥1.20,<1.27（12.0 线） | 运行依赖 |
| Cython | ≥3.2,<3.3（main）/ ≥0.29.22,<3（12.0 线） | 构建依赖 |
| cuda-pathfinder | 任意 | setup.py 无条件依赖；hpcc 分支不实际使用 |
| fastrlock | ≥0.5 | 仅 12.0 线 |

- 依赖文件：[mars/requirements.txt](mars/requirements.txt)（精确版本锁定）；
  安装脚本：[mars/scripts/install_deps.sh](mars/scripts/install_deps.sh)（离线感知）。

## 9. Release 情况

各版本以 tag 发布（`v14.3.0` / `v12.0.0`，与上游同名），预编译 wheel 见附件；
见 [Releases](https://github.com/mzyuan-metax/cupy-mars/releases) 页。许可与引用：
见 [LICENSE](LICENSE)（MIT）；若对您的研究有帮助，请引用原始工作（bibtex 见
上游仓库 CITATION.bib）。

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.