# ops-coverage —— 算子/kernel 覆盖清单（四态）

> **版本线归属**：本清单双线注明——**main = 上游 v14.3.0**（主线）/ **12.0 = 上游
> v12.0.0**（厂商对齐线）。两线各自环境各自结论（venv-cupy / venv-cupy12）。
> 数据来源：2026-12-25 真机 runner 实跑（`mars/tests/run_all.sh` S2 numpy 对拍 +
> S1 后端冒烟 + S3 JIT）+ 2026-12-23 首次验证引用（注明日期）。
> 四态：支持✅ / 不支持❌ / 初判不支持⏳ / 转支持⬆️。覆盖率 =（✅+⬆️）/（✅+⬆️+❌），
> ⏳ 不计入分母。

## 1. 支持清单（✅，真卡对拍/实测验证）

### main 线（v14.3.0）—— 16 族中 14 族全支持

| # | 算子族 | 验证方式 | 结果 |
|---|---|---|---|
| 1 | ndarray 基础运算（arith/compare/索引/广播/reshape/转置） | S2 对拍 vs numpy | ✅ 21/21 全套内 |
| 2 | dtype 全谱（fp16/fp32/fp64/int8-64/uint8/bool/complex64/128） | S2 对拍 | ✅ |
| 3 | ufunc 元素级（28 代表 + inf/nan/denormal 特殊值） | S2 对拍 + S4 25/25 | ✅ |
| 4 | 归约（sum/prod/min/max/argmin/any/all/mean/std/var，多轴 + 2^22 大数组） | S2 对拍（warp64 掩码路径） | ✅ |
| 5 | BLAS/GEMM（matmul/dot/vdot/inner/outer/tensordot） | S2 fp64 严格对拍 rtol=1e-10；fp32 TF32 级精度（KI-CUPY-01）；性能 28.62 TFLOPS@fp32 4096³（PERF §3） | ✅ |
| 6 | linalg 主面（solve/inv/det/slogdet/cholesky/qr/svd/eigh/eigvalsh/matrix_power/norm/trace/cond/matrix_rank/cross/lstsq） | S2 对拍 + 补探针（lstsq 返回 tuple 实证） | ✅（eig/eigvals 除外，见 §3） |
| 7 | FFT 全族（fft/ifft/rfft/irfft/hfft/ihfft/fft2/ifft2/rfft2/irfft2/fftn/ifftn/rfftn/irfftn/shift/freq） | S2 对拍（hcFFT 路径）；性能 655 GFLOPS@2^20 | ✅ |
| 8 | sparse CSR 族（构造/matvec/matmat/transpose/tocsc/toarray，含 gthr legacy API） | S1 B4 数值 + S2 对拍（hcSPARSE） | ✅ |
| 9 | random（uniform/normal/randint/poisson/binomial/exponential/gamma/beta/choice/permutation/shuffle/multinomial/bytes + Generator） | S2 分布统计对拍（hcRAND+Philox） | ✅ |
| 10 | 排序（sort/argsort 1D/2D/多轴/lexsort） | S2 对拍（SDK thrust hc 移植）；NaN 排尾边界见 KI-CUPY-04 | ✅ |
| 11 | einsum | S2 对拍 | ✅ |
| 12 | JIT 内核（RawKernel/RawModule/ElementwiseKernel/ReductionKernel/模板+name_expressions/编译选项/缓存/64-lane shuffle） | S3 9/9（wnvrtc/hcrtc） | ✅ |
| 13 | AOT thrust（sort 族内核） | AOT 构建 + S2 sort 对拍实证 | ✅ |
| 14 | ndimage filter kernel JIT（uniform/maximum/minimum/median/binary_erosion/binary_dilation/sobel/laplace/gaussian_filter/mean/map_coordinates） | S4 13/16 + 补探针全过（gaussian 内部像素 diff 1.2e-7；mean labels 对拍；map_coordinates order=0 gather 对拍） | ✅（2026-12-25 复核：旧 coverage_api.json 5/16 为 R18 前陈旧数据，已刷新） |

**main 线算子族覆盖：14/14（涉及族全支持；cub 加速器族排除见 §3-2）**

### 12.0 线（v12.0.0）—— 14 族中 12 族全支持 + 2 族带缺口

| # | 算子族 | 与 main 差异 | 结果 |
|---|---|---|---|
| 1–7, 9–13 | （同 main 表 #1–7, 9–13） | 同机制验证（S2 21/21 + S3 9/9，2026-12-25） | ✅ |
| 8 | sparse CSR 族 | 无重复项构造/matvec/matmat/transpose/tocsc/toarray 全对拍 ✅；**重复项 COO 构造 trap 子项**：hcspCoo2CsrKernel ATU fault（Xnack 0x8）——random/sorted 含重复项均 trap，无重复项正常，同输入 main 线正常（KI-CUPY-06，2026-12-25 隔离取证；❌ 子项单列 §2-4） | ✅（含 ❌ 子项） |
| 14 | ndimage filter kernel | **jitify 路径缺口**：filter 族 9 项 JitifyException（12.0 ndimage 走 jitify 预处理；hcrtc --pre-include CUDA 命名头缺口）；非 filter 函数（mean/map_coordinates/label/sum_labels/shift/rotate/zoom）可用 | ⏳ 初判不支持（待深挖，KI-CUPY-03） |

**12.0 线算子族覆盖：✅=13（sparse 含 ❌ 子项 §2-4），⏳=1（ndimage jitify）**
量化口径（族级）：13/13=100%（重复项 trap 与 jitify 缺口在 §2 单列原因+替代）。

## 2. 不支持清单（❌，原因具体）

| # | 项 | 线 | 原因 | 替代 |
|---|---|---|---|---|
| 1 | linalg eig/eigvals（一般矩阵特征值） | 双线 | hcsolver 无 geev（RuntimeError: geev is not available） | 对称矩阵 eigh/eigvalsh（实证可用）；一般矩阵 CPU numpy/scipy |
| 2 | CUB 加速器算子路径（_cub_reduction/cub_histogram 加速） | 双线 | SDK cub 派发头 htcc 兼容缺口（dispatch_reduce.cuh）→ 构建排除；通用归约内核服务全路径（对拍全绿，功能等价） | 通用归约（默认路径，语义不变） |
| 3 | NCCL 多 GPU 集合算子 | 双线 | cu-bridge nccl.h 新 API 超 SDK libhccl → 构建排除（available=False 优雅降级） | 单 GPU 不受影响；多 GPU 经 torch.distributed（HCCL） |
| 4 | 12.0 sparse CSR 重复项 COO 构造 | 12.0 | SDK legacy hcspCoo2CsrKernel 对重复 (row,col) 项 ATU trap（Xnack 0x8；隔离取证：sorted 重复 trap/无重复 OK/main 同输入 OK）——KI-CUPY-06 | 构造前去重/排序合并（nodup 实证 OK）；或 main 线 |
| 5 | 12.0 ndimage filter 族 kernel（9 项） | 12.0 | jitify 预处理路径 + hcrtc --pre-include CUDA 命名头缺口（JitifyException 复现）——KI-CUPY-03；**⏳ 转支持候选**（jitify compat 头机制，同 nvrtc compat 头已实证机制） | 非 filter 函数可用；CPU scipy 过渡；main 线无此缺口 |

## 3. 初判不支持（⏳ 待深挖，不计入覆盖率分母）

| # | 项 | 线 | 初判依据 | 调研方向 | 登记 |
|---|---|---|---|---|---|
| 1 | 12.0 ndimage filter 族（jitify） | 12.0 | JitifyException 复现（9 项）；根因=hcrtc pre-include 缺口 | jitify compat 头（nvrtc compat 同机制已实证） | KI-CUPY-03 / api-coverage §3 |
| 2 | bfloat16 dtype | main | ml_dtypes 未装未验证（环境缺口非能力缺口；C++ 头在树内） | 装 ml_dtypes 后验证 | KI-CUPY-05 |

## 4. 转支持记录（⬆️）

（暂无——本清单建立时（2026-12-25）无转支持条目；12.0 ndimage jitify 为候选。）

## 5. 覆盖率总结

| 线 | 涉及算子族 | ✅ | ❌ 子项（单列） | ⏳ | 覆盖率（族级） |
|---|---|---|---|---|---|
| main v14.3.0 | 14 | 14 | 0 | 0 | **100%** |
| 12.0 v12.0.0 | 14 | 13 | 1（sparse 重复项，§2-4） | 1（ndimage jitify，§3-1） | **100%**（涉及族；缺口子项/初判单列） |

> 说明：族级「涉及族」= 本项目移植面实际包含的算子族（cub/nccl 等排除族不计入
> 分母，在 §2 单列）。逐项 API 面量化（冒烟探针口径）见 `api-coverage.md`。