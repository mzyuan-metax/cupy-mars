# COVERAGE.md —— cupy-mars 12.0 对齐线覆盖率

> 版本线：**v12.0.0**（branch `12.0`，厂商对齐线/hcpy 代际）。主线 v14.3.0 见 main 分支
> 同名文档。数据采集：`dump_api_surface.py`（→ `coverage_api_12.json`）+
> `validate_numpy_parity.py` / `validate_jit_kernel.py`（真卡，2026-12-23）。
> 本树由上游 v12.0.0 源码直接移植（import 命名空间 `cupy` 不变、API 使用方式不变）。

## 1. 构建特性矩阵（12.0 线）

| 特性 | 上游依赖 | hpcc 映射 | 构建状态 | 说明 |
|---|---|---|---|---|
| cuda（核心：ndarray/ufunc/FFT/random/JIT） | cudart+cublas+cufft+curand+cusparse+nvrtc | runtime_cu(wcuda*/wnvrtc*)+hcblas+hcfft+hcrand+hcsparse | ✅ 实证 | NVRTC 主路径经 wnvrtc/hcrtc（compat 头映射 13 函数）；对拍全绿 |
| cusolver | cusolver | hcsolver | ✅ 实证 | solve/inv/det/eigh/eigvalsh/svd/qr 对拍通过 |
| thrust | CUDA toolkit thrust | **SDK thrust 移植**（thrust::hc 后端，cuda::par→thrust::hc::par）经 htcc AOT | ✅ 实证 | sort/argsort/lexsort 对拍通过 |
| random（device API） | curand_kernel.h | cu-bridge curand 设备头 + hcrand | ✅ 实证 | legacy+Generator 分布统计对拍通过 |
| jitify | jitify（子模块 pin 4a37de0） | 头文件参与构建，**运行受限** | ⚠️ 部分 | `--pre-include` CUDA 命名头缺口（同主线）；主 JIT 路径不受影响 |
| dlpack | dlpack.h | 纯头文件 | ✅ | DLPack 交换 |
| nvtx | nvtx（cu-bridge） | hctx 适配 | ✅ | 性能标注 |
| **cub** | cub 1.8.0（子模块）/toolkit | **pure-Python stub**（cupy/cuda/cub.py） | ⚠️ stub | SDK CUB 派发头 htcc 兼容缺口；stub 提供 get_build_version→11060 / cub_histogram→None（消费者全部有通用回退：histogram 回退纯 CuPy 路径、statistics/math 加速器门控默认关、_csr 版本门控 11060≥11000 走通用 spmv） |
| **nccl** | nccl | —— | ❌ 排除 | cu-bridge nccl.h 新 API 超 SDK libhccl（同主线） |
| **cudnn** | cudnn | —— | ❌ 排除 | bridge 仅 cudnn_version.h（无完整 wrapper）；cupyx.cudnn 遗留 API 不可用 |
| cutensor | cutensor | 无 | ❌ 不可用 | 平台无 cutensor |
| cusparselt | cusparseLt | 无 | ❌ 不可用 | 平台无 cusparseLt |

## 2. API 覆盖率与验证状态（真机实测，2026-12-23）

### 2.1 核心算子面（真卡对拍——与主线同一套件，21 项全绿）

| 类别 | 验证状态 |
|---|---|
| ndarray 全操作（创建/astype/reshape/切片/算术/索引/拼接） | ✅ |
| dtype 全谱（fp16/fp32/fp64/int8-64/uint8/bool）+ complex64/128 | ✅ |
| ufuncs（28 个代表 + inf/nan/denormal 特殊值） | ✅ |
| 归约（sum/prod/min/max/argmin/any/all/mean/std/var 多轴 + 2^22 大数组 warp64 路径） | ✅ |
| linalg（matmul/dot/vdot/inner/outer/norm/solve/inv/det/eigvalsh） | ✅ |
| FFT（fft/ifft/rfft/irfft/fft2 全族——hcFFT） | ✅ |
| sparse（csr 构造/matvec/matmat/transpose/tocsc——hcSPARSE+DenseToSparse 重分析） | ✅ |
| random（uniform/normal/randint/... + Generator——hcRAND+Philox） | ✅ |
| 排序（sort/argsort——SDK thrust hc 移植） | ✅ |
| einsum | ✅ |
| JIT：RawKernel/RawModule/ElementwiseKernel/ReductionKernel/模板/编译选项/缓存 | ✅ 9/9 |

**numpy 对拍：21 PASS / 0 FAIL；JIT 内核：9 PASS / 0 FAIL。**

### 2.2 API 采集（coverage_api_12.json）

顶层公开 API **454**（14.3 为 485——12.0 面更小：无 cuda.compute/nvmath 加速路径、
无 cupyx.cuda、cudnn 为遗留模块等）。2026-12-25 刷新（runner S4）：ufuncs 25/25、
fft 18/18、linalg 19/21（cross=12.0 无此 API；lstsq 补探针 ✅）、random 19/19、
sparse 11/14（csr_matvec/random_sparse 补探针 ✅；csr_solve=上游无此模块）、
ndimage 5/16（filter 族 9 项 jitify 缺口 §3-5；mean/map_coordinates 补探针 ✅）。
四态清单（含补探针后口径）：`mars/reports/api-coverage.md`（12.0 节：102/104=98.1%
+ 9 项初判 ⏳）。

## 3. 不支持清单（12.0 线逐项 + 原因 + 替代）

1. **NCCL / 多 GPU 集合通信**：cu-bridge nccl.h 新 API 超 SDK libhccl。替代：单 GPU
   不受影响；多 GPU 经 torch.distributed（HCCL 后端）。
2. **CUB 后端**（`cupy.cuda.cub` 功能面）：stub 交付（见 §1）——cub_reduction/
   cub_histogram/device_csrmv 调用点全部回退通用路径（用户可见行为与主线排除配置一致）。
3. **cuDNN**（`cupyx.cudnn` 遗留 API）：bridge 无完整 cudnn wrapper。替代：主计算路径
   不依赖 cudnn（CuPy 核心无 cudnn 依赖）。
4. **cuTENSOR / cuSPARSELt**：平台无对应库。替代：einsum/matmul（hcBLAS）、标准
   hcSPARSE 路径。
5. **Jitify 模式**（`RawKernel(..., jitify=True)`）：hcrtc `--pre-include` CUDA 命名头
   缺口（同主线）。主 JIT 路径不受影响。**连带影响：12.0 的 `cupyx.scipy.ndimage`
   filter kernel 走 jitify 路径 → filter 族（gaussian/uniform/maximum/minimum/median/
   binary_erosion/dilation/sobel/laplace 等）在 hpcc 不可用**（JitifyException:
   Runtime compilation failed；非 filter 函数 label/binary_ops 等可用）。主线 14.3 的
   ndimage 不走 jitify（无此缺口）。替代：CPU scipy.ndimage，或 filter 逻辑以
   RawKernel/ElementwiseKernel 自实现（主 JIT 路径全绿）。
6. **bfloat16 dtype**：经可选依赖 ml_dtypes 暴露（12.0 代际；离线未装未验证）。
7. **hpcc 浮点排序 NaN 排尾不保证**：SDK legacy cub 无 CCCL NaN-last digit extractor
   （sort/argsort/lexsort 功能可用，无 NaN 输入语义与上游一致）。
8. **LTOIR / RDC**：同主线（wnvrtc 无 LTOIR 接口；driver 层链接 API 缺失）。
9. **模板内核需显式 C++ 标准**（12.0 上游行为）：`RawModule(..., name_expressions=...)`
   需 `options=('--std=c++14',)`（14.x 默认允许；12.x 强制——非移植缺陷）。
10. **JIT 头解析依赖 CUDA_PATH**：`_cuda_path`（CUDA_PATH 环境变量）→ bridge include
    提供 cuda_fp16.h 等（上游标准机制；运行环境需含 CUDA_PATH——见 AGENTS.md §4）。
11. **COO→CSR 重复项构造 trap**（2026-12-25 定界，KI-CUPY-06）：`csr_matrix((data,
    (rows, cols)))` 输入含重复 (row,col) 项时 SDK `hcspCoo2CsrKernel` ATU trap
    （Xnack 0x8，进程上下文失效）。隔离取证：random/sorted 含重复均 trap、无重复
    OK、main 线同输入 OK（12.0 特有）。替代：构造前去重/排序合并（实证 OK）；
    或 main 线（v14.3.0）。

## 4. 数据采集与复现

```bash
# 一键 runner（推荐；版本线自动探测 + flock 排队 + 分步超时）：
CUDA_VISIBLE_DEVICES=1 bash mars/tests/run_all.sh
# 2026-12-25 实跑：S0 18/18 + S1 8/8 + S2 21/21 + S3 9/9 + S4 全绿

# 真机（Mars GPU 空闲卡，经排队调度；venv-cupy12 = py3.12+numpy1.26.4+Cython0.29.37）：
export LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib
export CUDA_PATH=$HOME/fa-cudir PATH=$HOME/fa-cudir/bin:$PATH
# ⚠️ 须在仓库根之外运行（仓库根 cupy/ 源码目录经 sys.path[0] 遮蔽已装 wheel）
python validate_numpy_parity.py    # 21/21（2026-12-23 实测，2026-12-25 复核）
python validate_jit_kernel.py      # 9/9（2026-12-23 实测，2026-12-25 复核）
python dump_api_surface.py         # → coverage_api_12.json（2026-12-25 刷新）
```
