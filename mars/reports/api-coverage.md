# api-coverage —— 函数 API 覆盖清单（四态）

> **版本线归属**：main = 上游 v14.3.0 / 12.0 = 上游 v12.0.0，两线各自结论。
> 数据来源：`dump_api_surface.py`（API introspection + 分组功能冒烟 →
> `coverage_api.json` / `coverage_api_12.json`，2026-12-25 runner S4 实跑刷新）
> + 补探针实证（2026-12-25，S4 探针构造缺陷项逐一复核）。
>
> 口径说明：本树源码级 API 面 = 上游全集（import 命名空间 `cupy` 不变）；
> 覆盖率的意义在**构建可用性**（特性是否构建进 wheel）与**运行时功能验证状态**。
> 量化基 = 分组冒烟探针面（top-level 公开 API：main 485 / 12.0 454）。
> 四态：支持✅ / 不支持❌ / 初判不支持⏳ / 转支持⬆️；覆盖率 =（✅+⬆️）/
>（✅+⬆️+❌），⏳ 不计入分母。

## 1. 分组量化（冒烟探针面，2026-12-25 实跑 + 补探针）

### main 线（v14.3.0）

| 模块族 | 公开 API | 探针 | S4 通过 | 补探针后 ✅ | ❌ | 未通过项定性 |
|---|---|---|---|---|---|---|
| ufuncs（数学） | 485（顶层含） | 25 | 25 | 25 | 0 | — |
| cupy.fft | 19 | 18 | 18 | 18 | 0 | — |
| cupy.linalg | 25 | 24 | 21 | 22 | 2 | eig/eigvals ❌（geev 缺失）；lstsq 补探针 ✅（返回 tuple，diff 7.5e-16——S4 探针未解包） |
| cupy.random | 59 | 19 | 19 | 19 | 0 | — |
| cupyx.scipy.sparse | 43 | 14 | 11 | 13 | 1 | csr_matvec 补探针 ✅（S1 B4/S2 数值实证）；random_sparse 补探针 ✅（真实 API=`sparse.random`，S4 探针名误）；csr_solve ❌（上游 14.3 无 `sparse.linalg` 模块——API 面事实） |
| cupyx.scipy.ndimage | 70 | 16 | 13 | 16 | 0 | gaussian_filter/mean 补探针 ✅（S4 探针 'size' 关键字误；gaussian 内部像素 diff 1.2e-7）；map_coordinates 补探针 ✅（cupy coords + order=0 gather 对拍） |
| **合计** | 485（顶层） | **116** | 107 | **113** | **3** | — |

**main 覆盖率 = 113/116 = 97.4%**（❌=3：eig/eigvals/csr_solve；⏳=0）

### 12.0 线（v12.0.0）

| 模块族 | 公开 API | 探针 | S4 通过 | 补探针后 ✅ | ❌ | ⏳ | 未通过项定性 |
|---|---|---|---|---|---|---|---|
| ufuncs（数学） | 454（顶层含） | 25 | 25 | 25 | 0 | 0 | — |
| cupy.fft | 19 | 18 | 18 | 18 | 0 | 0 | — |
| cupy.linalg | 17 | 21 | 19 | 20 | 1 | 0 | lstsq 补探针 ✅（diff 3.6e-16）；cross ❌（上游 12.0 无 `linalg.cross`——13+/14 代际 API，版本面事实） |
| cupy.random | 59 | 19 | 19 | 19 | 0 | 0 | — |
| cupyx.scipy.sparse | 27 | 14 | 11 | 13 | 1 | 0 | 同 main（csr_matvec/random_sparse 补探针 ✅；csr_solve ❌ 同因） |
| cupyx.scipy.ndimage | 67 | 16 | 5 | 7 | 0 | 9 | mean/map_coordinates 补探针 ✅；**filter 族 9 项 ⏳**（gaussian_filter + uniform/maximum/minimum/median/binary_erosion/binary_dilation/sobel/laplace——JitifyException，jitify 路径缺口 KI-CUPY-03，转支持候选） |
| **合计** | 454（顶层） | **113** | 97 | **102** | **2** | **9** | — |

**12.0 覆盖率 = 102/104 = 98.1%**（❌=2：cross/csr_solve；⏳=9 不计分母）

## 2. 支持清单（✅ 摘要；逐项机器可读见 coverage_api*.json）

- **ndarray/ufunc/广播/索引/dtype 全谱**：S2 对拍 21/21 全套（双线）；
- **FFT 全族 18 项**（hcFFT 路径）、**random 19 项**（hcRAND+Philox，legacy+Generator）；
- **linalg 主面**：solve/inv/det/slogdet/cholesky/qr/svd/eigh/eigvalsh/norm/trace/
  cond/matrix_rank/matrix_power/tensordot/dot/vdot/inner/outer（+lstsq 补探针）；
- **sparse 主面**：csr/csc/coo/bsr 构造、matvec/matmat、transpose、格式转换、
  denseToSparse（analysis 重跑适配）、gthr legacy 族（门控扩展）；
- **JIT API 面**：RawKernel/RawModule/ElementwiseKernel/ReductionKernel/nvrtc
  绑定面（wnvrtc）/编译选项/内核缓存（S3 9/9 双线）；
- **ndimage 非 filter 面**：label/sum_labels/shift/rotate/zoom/mean/
  map_coordinates（12.0 亦可用）；main 线 filter 族全绿；
- **顶层公开 API**：main 485 / 12.0 454（源码级全集可用；DLPack 交换头路径在树）。

## 3. 不支持清单（❌，原因具体）

| # | 项 | 线 | 原因 | 替代 |
|---|---|---|---|---|
| 1 | `cupy.linalg.eig` / `eigvals` | main | hcsolver 无 geev（一般矩阵特征值） | eigh/eigvalsh（对称，实证）；CPU numpy/scipy |
| 2 | `cupyx.scipy.sparse.linalg`（csr_solve 探针目标） | 双线 | 上游 14.3/12.0 均无该模块（API 面事实，非移植缺口） | cupy 稀疏求解经 CSR 路径或 CPU scipy |
| 3 | `cupy.linalg.cross` | 12.0 | 上游 12.0 无该 API（13+ 代际引入） | numpy 手算叉积；main 线可用 |
| 4 | nccl 多 GPU API 族（`cupy.cuda.nccl.*`） | 双线 | cu-bridge nccl.h 新 API 超 SDK libhccl → 构建排除（优雅降级） | 单 GPU；多 GPU torch.distributed（HCCL） |
| 5 | cub 加速器 API（`cupy.cuda.cub.*` 加速路径） | 双线 | SDK cub 派发头 htcc 兼容缺口 → 构建排除（通用归约回退，语义不变） | 默认通用路径 |
| 6 | `cupyx.cutensor.*` / `cupyx.cusparselt`（12.0 另有 `cupyx.cudnn`） | 双线（cudnn 仅 12.0） | 平台无对应库/特性排除（cudnn=遗留 API 排除决策，上游 13.x 已删） | einsum/matmul；标准 hcSPARSE 路径 |
| 7 | jitify 模式（`RawKernel(..., jitify=True)`）与 12.0 ndimage filter 族 | 双线（filter 族仅 12.0 受影响） | hcrtc --pre-include CUDA 命名头缺口 | 主 JIT 路径（非 jitify）不受影响 |
| 8 | LTOIR（`nvrtcGetLTOIR`）/ RDC（`-rdc=true`、cuLink*_v2） | 双线 | wnvrtc 无 LTOIR 接口；libsymbol_cu 无 cuLink 符号 | 默认 PTX/cubin 等价路径；单 TU 内核 |
| 9 | cuda.compute / nvmath 加速路径 | 双线 | 无 cuda-python | 自动回退通用内核（语义不变） |
| 10 | FFT 回调（`cufftXt` JIT callback） | 双线 | XtSetJITCallback 无 hcfft 对应（SoftLink stub） | 基础 FFT 全族不受影响 |

## 4. 初判不支持（⏳ 待深挖，不计入覆盖率分母）

| # | 项 | 线 | 初判依据 | 疑似原因 | 调研方向 | 登记 |
|---|---|---|---|---|---|---|
| 1 | ndimage filter 族 9 项（uniform/maximum/minimum/median/binary_erosion/binary_dilation/sobel/laplace/gaussian_filter） | 12.0 | JitifyException 复现（S4 + 补探针） | 12.0 ndimage 走 jitify 预处理；hcrtc pre-include 缺口 | jitify compat 头（nvrtc compat 头同机制已实证：`cupy_backends/cuda/cupy_nvrtc.h` 13 个 #define + typedef） | KI-CUPY-03 |
| 2 | bfloat16 dtype（`cupy.bfloat16`） | main | ml_dtypes 未装未验证 | 环境缺口（可选依赖缺失），非能力缺口 | 装 ml_dtypes 后验证（C++ 头 cupy/bfloat16.cuh 在树内） | KI-CUPY-05 |

## 5. 转支持记录（⬆️）

（暂无——本清单建立时（2026-12-25）无转支持条目；§4-1 jitify compat 为首要候选
（机制同 nvrtc compat 头，已实证可行路径）。）

## 6. 数据文件

- `coverage_api.json`（main，2026-12-25 刷新；旧版 5/16 ndimage 为 R18 前陈旧数据）
- `coverage_api_12.json`（12.0，2026-12-25 刷新）
- 采集命令：`CUDA_VISIBLE_DEVICES=<free> python dump_api_surface.py`（仓库根外运行）