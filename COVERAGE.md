# COVERAGE.md —— cupy-mars 覆盖率文档

> 双线覆盖率：主线 **v14.3.0**（main 分支）+ 对齐线 **v12.0.0**（branch `12.0`，状态见 §4）。
> 数据采集：`dump_api_surface.py`（API introspection + 分组功能冒烟 → `coverage_api.json`，
> 随树发布）+ `validate_numpy_parity.py` / `validate_jit_kernel.py`（真卡对拍，2026-12-23）。
> 本树由上游 v14.3.0 源码直接移植（import 命名空间 `cupy` 不变、API 使用方式不变），
> **源码级 API 面 = 上游全集**；覆盖率的意义在于**构建可用性**（特性是否构建进 wheel）
> 与**运行时功能验证状态**（真卡对拍通过与否）。

## 1. 构建特性矩阵（main / v14.3.0）

| 特性 | 上游依赖 | hpcc 映射 | 构建状态 | 说明 |
|---|---|---|---|---|
| cuda（核心：ndarray/ufunc/FFT/random/JIT） | cudart+cufft+cublas+cusparse+curand | runtime_cu(wcuda*)+hcfft+hcblas+hcsparse+hcrand | ✅ 实证 | NVRTC JIT 主路径经 wnvrtc/hcrtc；对拍全绿 |
| cusolver | cusolver | hcsolver | ✅ 实证 | solve/inv/det/eigvalsh/eigh/qr/svd 对拍通过；**geev 缺失**（§3-10） |
| thrust | CCCL（树内捆绑） | **SDK thrust 移植**（thrust::hc 后端）经 htcc AOT | ✅ 实证 | sort/argsort/lexsort 对拍通过；NaN-last 缺口（§3-11） |
| cub | CCCL（树内捆绑） | —— | ❌ 排除 | SDK cub 派发头 htcc 兼容缺口（§3-4）；cub 归约加速器默认关，通用内核服务 |
| random（device API） | curand_kernel.h | cu-bridge curand 设备头 + hcrand | ✅ 实证 | legacy+Generator 分布统计对拍通过 |
| jitify | jitify（树内子模块） | 头文件在，**运行受限** | ⚠️ 部分 | `--pre-include` CUDA 命名头缺口（§3-6）；主 JIT 路径不受影响 |
| dlpack | dlpack.h（树内） | 纯头文件 | ✅ | DLPack 交换 |
| nvtx | nvtx3（cu-bridge 包装） | hctx 适配 | ✅ | 性能标注 |
| **nccl** | nccl | —— | ❌ 排除 | cu-bridge nccl.h 新 API 超 SDK libhccl（§3-1） |
| cutensor | cutensor | 无 | ❌ 不可用 | 平台无 cutensor（§3-2） |
| cusparselt | cusparseLt | 无 | ❌ 不可用 | 平台无 cusparseLt（§3-3） |

## 2. API 覆盖率（支持率）—— 真机实测（2026-12-23）

cupy 顶层公开 API **485** 个。分组冒烟（`coverage_api.json` 机器可读全量）：

| 模块 | 公开 API 计数 | 冒烟项 | 冒烟通过 | 支持率 | 未通过项定性 |
|---|---|---|---|---|---|
| ufuncs（数学） | 485（顶层含） | 25 | 25 | 100% | — |
| cupy.fft | 19 | 18 | 18 | 100% | — |
| cupy.linalg | 25 | 24 | 21 | 87.5% | eig/eigvals（hcsolver 无 geev，§3-10）；lstsq（探针维度构造，非功能缺陷） |
| cupy.random | 59 | 19 | 19 | 100% | — |
| cupyx.scipy.sparse | 43 | 14 | 11 | 78.6% | csr_matvec/random_sparse（探针构造缺陷）；csr_solve（cupyx.scipy.sparse.linalg 14.3 不存在，上游面事实） |
| cupyx.scipy.ndimage | 70 | 16 | 13 | 81.3% | gaussian_filter/mean/map_coordinates（2026-12-25 补探针实证均为探针构造缺陷，功能全过——gaussian 内部像素 diff 1.2e-7；filter kernel JIT 编译全绿；旧 coverage_api.json 5/16 为 R18 前陈旧数据已刷新，见 mars/docs/KNOWN-ISSUES.md KI-CUPY-02） |

**核心算子面（ndarray/ufunc/归约/FFT/linalg 主面/sparse 主面/random/sort/einsum/JIT）
真卡对拍全绿**（§6）；未通过项均为探针构造/API 签名差异或已列明的库能力缺口。

### 2.1 算子/kernel 覆盖（真卡验证状态）

| 类别 | 验证状态 |
|---|---|
| ufunc/元素级（28 个代表 + 特殊值 inf/nan/denormal） | ✅ 对拍通过 |
| 归约（sum/prod/min/max/argmin/any/all/mean/std/var，多轴 + 2^22 大数组） | ✅ 对拍通过（warp64 掩码路径） |
| dtype 全谱（fp16/fp32/fp64/int8/16/32/64/uint8/bool/complex64/128） | ✅ 对拍通过 |
| FFT（fft/ifft/rfft/irfft/hfft/ihfft/fft2/ifft2/rfft2/irfft2/fftn/ifftn/rfftn/irfftn/shift/freq） | ✅ 对拍通过（hcFFT） |
| linalg（matmul/dot/vdot/inner/outer/norm/cond/matrix_rank/solve/inv/det/slogdet/cholesky/qr/svd/eigh/eigvalsh/matrix_power/cross/tensordot） | ✅ 对拍通过（eig/eigvals 除外，§3-10） |
| sparse（csr 构造/matvec/matmat/transpose/tocsc/toarray） | ✅ 对拍通过（hcSPARSE+gthr） |
| random（uniform/normal/randint/poisson/binomial/exponential/gamma/beta/choice/permutation/shuffle/multinomial/bytes + Generator） | ✅ 分布统计对拍通过（hcRAND+Philox） |
| 排序（sort/argsort 1D/2D/多轴） | ✅ 对拍通过（SDK thrust hc 移植） |
| einsum | ✅ 对拍通过 |
| JIT：RawKernel/RawModule/ElementwiseKernel/ReductionKernel/模板+name_expressions/编译选项/缓存 | ✅ 9/9 通过（wnvrtc/hcrtc） |
| AOT：thrust/distributions（cub 排除） | ✅ thrust AOT 实证（sort 对拍）；distributions AOT 构建通过 |
| ndimage filter kernel JIT | ✅ 编译全绿（R18 修复后 13/16，余为探针签名差异） |

## 3. 不支持清单（逐项 + 原因 + 替代路径）

1. **NCCL / 多 GPU 集合通信**（`cupy.cuda.nccl`）：cu-bridge `nccl.h` 包装暴露的新代
   集合 API（window register/scalable init/shrink）在 SDK libhccl 无对应符号。
   `cupy.cuda.nccl.available=False` 优雅降级。替代：单 GPU 不受影响；多 GPU 经
   torch.distributed（HCCL 后端）编排。
2. **cuTENSOR**（`cupyx.cutensor`）：平台无 cutensor 头/库。替代：`cupy.einsum`/matmul
   （hcBLAS 路径）。
3. **cuSPARSELt**：平台无 cusparseLt。替代：标准 hcSPARSE CSR/BSR 路径。
4. **CUB 加速器**（`cupy.cuda.cub`、`_cub_reduction` 加速路径）：SDK cub 派发头
   （dispatch_reduce.cuh）在 htcc 下编译错（HCstream_st 不完整类型/下标诊断）。
   `cupy.cuda.cub.available=False`；默认加速器列表 hpcc 置空；通用归约内核服务全路径
   （对拍全绿）。`CUPY_ACCELERATORS` 显式开启亦不可用。
5. **cuda.compute 加速路径**（`_cuda_compute_*`，依赖 `cuda.cccl`/cuda-python）：hpcc
   无 cuda-python；自动回退通用内核（语义不变）。
6. **nvmath 加速路径**：同上（cuda-python 依赖）。
7. **Jitify 模式**（`RawKernel(..., jitify=True)`）：hcrtc 内建 include 路径无 CUDA
   命名头（`--pre-include=cuda_runtime.h` 实证失败）。主 JIT 路径（非 jitify）不受影响。
8. **LTOIR 路径**（`nvrtcGetLTOIR`）：wnvrtc/hcrtc 无 LTOIR 接口；默认 PTX/cubin 等价
   路径实证可用。
9. **可重定位设备代码（RDC/设备链接）**：driver 层 `cuLink*_v2` 符号在 libsymbol_cu
   缺失（调用点为零）；`-rdc=true` 用户内核路径不可用。替代：单 TU 内核（CuPy 默认）。
10. **linalg eig/eigvals（一般矩阵特征值）**：hcsolver 无 `geev`（RuntimeError: geev is
    not available）。替代：对称矩阵用 `eigh`/`eigvalsh`（实证可用）；一般矩阵经 CPU
    numpy/scipy。
11. **hpcc 浮点排序 NaN 排尾不保证**：SDK legacy cub 无 CCCL 3.5 NaN-last digit
    extractor 机制（BaseDigitExtractor 单参数模板）。sort/argsort/lexsort 功能可用，
    无 NaN 输入语义与上游一致；含 NaN 输入 NaN 位置依 radix 位序。替代：排序前将 NaN
    置最大键或排序后处理。
12. **bfloat16 dtype**：CuPy 14.3 经可选依赖 `ml_dtypes` 暴露（离线环境未安装，未验证）；
    C++ 头 `cupy/bfloat16.cuh` 在树内。
13. **FFT 回调（cufftXt JIT callback）**：`hcfftXtSetCallback` 存在但 CuPy 绑定路径的
    `XtSetJITCallback` 无 hcfft 对应（SoftLink stub）；`cupy.fft` 回调高级特性受限。
    基础 FFT 全族不受影响。
14. **cupy↔numpy 隐式混算**（上游设计，非移植缺陷）：`cupy_array OP numpy_array` 抛
    TypeError（拒绝隐式 host-to-device 转换）——显式 `cupy.asarray` 即可。

## 4. 对齐线 v12.0.0（branch `12.0`）覆盖率状态

- **状态：构建验证已完成**（2026-12-23 路线 A：py3.12 + Cython 0.29.37 +
  numpy 1.26.4，7 轮构建迭代；执行记录 `12.0-gap-analysis.md` §7）。
- **验证结论（2026-12-25 runner 复核全绿）**：numpy 对拍 21/21、JIT 9/9、
  SoftLink 后端冒烟 8/8、补丁面回归 18/18；API 采集顶层 454（14.3 为 485——
  12.0 面更小）：ufuncs 25/25、fft 18/18、linalg 19/21（cross=12.0 无此 API；
  lstsq 补探针 ✅）、random 19/19、sparse 11/14（同主线探针定性）、
  **ndimage 5/16**（filter 族 9 项走 jitify 路径 → JitifyException，
  KI-CUPY-03 ⏳；非 filter 函数可用）——数据 `coverage_api_12.json`。
- **12.0 特有缺口（实证）**：nccl/cub 同排除（cub=pure-Python stub 交付）；
  cudnn/profiler 模块本期排除；nvrtc 编译期绑定 compat 头方案实证可行；
  **COO→CSR 重复项 hcspCoo2CsrKernel ATU trap**（KI-CUPY-06，已规避：
  构造前去重；main 线同输入正常）。
- 四态清单（双线）：`mars/reports/api-coverage.md` / `mars/reports/ops-coverage.md`。

## 5. 数据采集与复现

```bash
# 一键 runner（推荐；版本线自动探测 + flock 排队 + 分步超时）：
CUDA_VISIBLE_DEVICES=1 bash mars/tests/run_all.sh
# 2026-12-25 双线实跑：main S0-S4 全绿 / 12.0 S0-S4 全绿

# 分项（真机 Mars GPU 空闲卡；⚠️ 须在仓库根之外运行——仓库根 cupy/ 源码目录
# 经 sys.path[0] 遮蔽已装 wheel）：
export LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib
export CUDA_PATH=$HOME/fa-cudir CUPY_HPCC_INCLUDE_PATH=$HOME/fa-cudir/include
python validate_numpy_parity.py    # 21/21（2026-12-23 实测，2026-12-25 复核）
python validate_jit_kernel.py      # 9/9（2026-12-23 实测，2026-12-25 复核）
python dump_api_surface.py         # → coverage_api.json（2026-12-25 刷新）
```
