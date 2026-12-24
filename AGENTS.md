# AGENTS.md — cupy-mars

## 1. 仓库概述

- **项目**：CuPy（NumPy & SciPy for GPU）→ Mars HTHPCC 平台源码移植。
- **目标栈**：Mars HTHPCC（htcore 架构，64-lane warp）；GPU 泛称 Mars GPU。
- **版本线**：
  - `main` = 上游 v14.3.0（主线，稳定线）；mars 版本标识 `cupy14.3.0-hpcc3.10.2.6`；
    wheel 本地版本段 `+cupy14.3.0.hpcc3.10.2.6`。
  - `12.0` = 上游 v12.0.0（厂商对齐线，hcpy 代际）；mars 版本标识
    `cupy12.0.0-hpcc3.10.2.6`；wheel 本地版本段 `+cupy12.0.0.hpcc3.10.2.6`。
    **构建验证已完成**（2026-12-23 路线 A：py3.12 + Cython 0.29.37，7 轮迭代；
    2026-12-25 复核全绿）；差距分析 `12.0-gap-analysis.md` §7 为执行记录。
- **两线版本差异结论**（2026-12-25 复核口径）：两线为不同上游代际（14.3.0 vs
  12.0.0），树结构预期不同——分别构建、分别验证、分别结论。机制差异：12.0 nvrtc
  为编译期绑定（compat 头 + SoftLink 混合，14.3 纯运行时 SoftLink）；12.0 有
  cudnn/profiler 模块（本期排除）；12.0 Cython 0.29 + numpy 1.26 代际；12.0 cub
  为 pure-Python stub。验证结论双线一致：parity 21/21 + JIT 9/9；12.0 特有缺口：
  ndimage jitify（KI-CUPY-03）+ COO→CSR 重复项 trap（KI-CUPY-06）。
- **import 命名空间**：`cupy`（不变）；**API 使用方式**：与上游零差异（numpy 式 API）。
- **移植路线**：`use_cuda_python=False`（保留上游 Cython 直绑层
  `cupy_backends/cuda/libs/*.pyx`）+ cu-bridge 编译期符号改名（cuda*→wcuda*、
  cublas*→hcblas* 等）+ 运行时 SoftLink hpcc 分支（nvrtc→libruntime_cu.so/wnvrtc*、
  driver/runtime→libsymbol_cu.so、cufft→libhcfft.so、cusparse→libhcsparse.so）+
  AOT/JIT cub/thrust 用 SDK 移植头（弃树内 CCCL）。

## 2. 迁移规则与工具

- 无符号盲替换：上游源码原样保留，适配全部在**构建配置层**（`CUPY_INSTALL_USE_HPCC`
  开关驱动）与**最小侵入补丁**（26 文件，+346/-64；SoftLink 分支/warp 掩码/头文件兼容宏/
  .cu hpcc 守护分支/版本门控扩展）。
- 补丁清单（main 线，26 文件）：
  - **构建系统（6）**：
    1. `install/cupy_builder/_context.py`：`CUPY_INSTALL_USE_HPCC` 开关（与
       `CUPY_USE_CUDA_PYTHON` 互斥）。
    2. `install/cupy_builder/_command.py`：`compile_time_env['CUPY_USE_HPCC']`。
    3. `install/cupy_builder/_features.py`：`_hpcc_runtime_libs()`；特性库名映射
       （cufft→hcfft、cublas→hcblas、cusparse→hcsparse、curand→hcrand、cusolver→hcsolver、
       cuda/cudart/nvrtc→runtime_cu）；cudart_static→runtime_cu 共享库；**nccl/cub 特性
       hpcc 排除**；CUDA 版本探测链接 runtime_cu + 跳过 12.0 下限。
    4. `install/cupy_builder/cupy_setup_build.py`：`CUPY_USE_HPCC=1` C 宏。
    5. `install/cupy_builder/install_build.py`：`build_and_run` hpcc 自动注入
       runtime_cu（bridge `init_wcuda_version()` 引用 `__wcuda_version_internal__`）；
       AOT include 用 SDK cub/thrust（弃树内 CCCL——libcudacxx 与 cu-bridge 头 __nv_* 冲突）。
    6. `install/cupy_builder/_compiler.py`：AOT nvcc hpcc 分支（单 gencode compute_80 +
       --std=c++17；去 -Xfatbin/-t——htcc 拒 -t）。
  - **运行时绑定（5）**：
    7. `cupy_backends/cuda/libs/_cnvrtc.pxi`：hpcc SoftLink 分支（libruntime_cu.so +
       prefix wnvrtc）；GetPTX/GetPTXSize 符号名判定扩 wnvrtc。
    8. `cupy_backends/cuda/api/_driver_extern.pxi`：hpcc SoftLink 分支（libsymbol_cu.so）。
    9. `cupy_backends/cuda/api/_runtime_softlink.pxi`：hpcc SoftLink 分支（libsymbol_cu.so）。
    10. `cupy_backends/cuda/api/runtime.pyx`：`is_hpcc_environment` 编译期标志
        （供运行时库加载器判定，绕开 cuda-pathfinder）。
    11. `cupy_backends/cuda/libs/__init__.py`：hpcc 跳过 pathfinder 预加载（扩展直链
        hc* 库经 LD_LIBRARY_PATH 解析）。
  - **库绑定扩展（2）**：
    12. `cupy_backends/cuda/libs/cusparse.pyx`：hpcc SoftLink 分支（libhcsparse.so +
        prefix hcsparse）；3684 legacy-API 块门控扩展 `CUPY_CUDA_VERSION == 0 or
        CUPY_USE_HPCC`（gthr/csrmv/CooAoS——libhcsparse 提供，bridge wrapper 映射）。
    13. `cupy_backends/cuda/libs/cusparse.pxd`：csrsv2Info_t 等 Cython 侧类型声明
        同条件门控扩展（C 层经 bridge `#define csrsv2Info_t→hcsparseCsrsv2Info_t`）。
  - **核心 kernel/core（3）**：
    14. `cupy/_core/_kernel.pyx`：warp>32 设备 full_mask=(1<<warp_size)-1 + ULL 后缀
        （64-lane warp shuffle 语义）。
    15. `cupy/_core/core.pyx`：JIT include hpcc 分支（SDK 根，CUPY_HPCC_INCLUDE_PATH/
        CUDA_PATH 定位——绕开 cuda.pathfinder）。
    16. `cupy/_core/_accelerator.pyx`：hpcc 默认加速器置空（上游非 HIP 默认
        'cub,nvmath'——cub 已排除、nvmath 需 cuda-python；通用内核服务全路径）。
    17. `cupy/_core/_reduction.pyx`：_cub_reduction 懒导入（cub 排除时优雅回退通用
        归约，不破坏 import cupy）。
  - **头文件/.cu（5）**：
    18. `cupy_backends/cuda/cupy_cusparse.h`：hpcc 跳过 void* 兼容 typedef（bridge 映射
        真实 hcsparse 结构体指针类型）。
    19. `cupy/cuda/cupy_cufft.h`：hpcc `#define cudaDataType hpccDataType`。
    20. `cupy/cuda/cufft.pyx`：hpcc SoftLink 分支（libhcfft.so + prefix hcfft；
        XtSetJITCallback 无对应→stub，FFT 回调超范围）。
    21. `cupy/cuda/cupy_cub.cu`：hpcc stub（cuda::std::numeric_limits 主模板继承 ::std +
        is_floating_point_v 变量模板）；_multiply 自定义 functor 分支。
    22. `cupy/cuda/cupy_thrust.cu`：hpcc 策略命名空间 `thrust::hc::par_nosync`；
        NaN-last digit extractor 段守护跳过（SDK legacy cub 单参数模板）。
  - **Python 层（3）**：
    23. `cupy/cuda/__init__.py`：cub 导入 try/except → _UnavailableModule；cufft
        pathfinder 预加载 hpcc 跳过。
    24. `cupyx/_runtime.py`：cub_build_version 取值 try/except 守护。
    25. `cupyx/cusparse.py`：denseToSparse hpcc 下 convert 前重跑 analysis
        （hcsparse 要求 analysis/convert 同描述符——cuSPARSE 容忍空描述符 analysis）。
  - **版本（1）**：
    26. `cupy/_version.py`：`14.3.0+cupy14.3.0.hpcc3.10.2.6`。
- 转换工具：本包不适用批量符号转换（构建层适配路线）；参照工作区 convert CLI 经验即可。

## 3. 目录结构

- `cupy/`、`cupyx/`、`cupy_backends/`：上游源码（含最小侵入补丁，见 §2）。
- `install/cupy_builder/`：构建系统（hpcc 适配主战场）。
- `third_party/`：cccl/dlpack/jitify/xsf 子模块（构建需拉取；hpcc 路线下 cccl 仅余
  dlpack 头与 jitify 源参与构建，cub/thrust/libcudacxx 不进入编译路径——AOT/JIT 用
  SDK /opt/hpcc/include/{cub,thrust}）。
- `tests/`：上游测试套件（验证脚本另见 §6）。
- `COVERAGE.md`：覆盖率文档（算子/API/不支持清单）。
- `12.0-gap-analysis.md`：对齐线差距分析与对齐计划。
- `validate_numpy_parity.py` / `validate_jit_kernel.py` / `dump_api_surface.py`：验证与
  覆盖率采集脚本。
- `build_mars.sh`：构建脚本（环境变量全集见 §4）。
- `mars/`：移植工作目录（QUICK_START/ENV/PERF/PROMPT/requirements/docs/reports/
  benchmarks/tests/scripts；目录说明见 `mars/README.md`）。

## 4. 构建指南

**环境（真机，Mars HTHPCC SDK 3.10.2.6）**：

```bash
export HPCC_PATH=/opt/hpcc
export CUDA_HOME=$HOME/fa-cudir CUDA_PATH=$HOME/fa-cudir   # cu-bridge nvcc 包装目录
export PATH=$HOME/fa-cudir/bin:$PATH:/opt/hpcc/htgpu_llvm/bin:/opt/hpcc/bin
export LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=1200
# hpcc 构建开关
export CUPY_INSTALL_USE_HPCC=1 CUPY_USE_CUDA_PYTHON=0
export CUPY_NUM_BUILD_JOBS=4    # 共享机限核口径：taskset -c 0-7 nice -n 10 配合
# 宿主 g++ include 集：SDK hc 头（⚠️ 排除 thrust/hctlass/hctlassEx/cub/cute/hccub——
# thrust/limits.h 会劫持 <limits.h> 致 UINT_MAX 未定义；hctlass/complex.h 同族风险）
export CUPY_INCLUDE_PATH=/opt/hpcc/include:/opt/hpcc/include/common:/opt/hpcc/include/hcr:\
/opt/hpcc/include/hcblas:/opt/hpcc/include/hcdnn:/opt/hpcc/include/hcrand:\
/opt/hpcc/include/hcsolver:/opt/hpcc/include/hcsparse:/opt/hpcc/include/hcfft:\
/opt/hpcc/include/hccl:/opt/hpcc/include/hctx:/opt/hpcc/include/htsml:\
/opt/hpcc/include/hckl:/opt/hpcc/include/hclog:/opt/hpcc/include/hcmpp:\
/opt/hpcc/include/hpti:/opt/hpcc/include/misc:/opt/hpcc/include/htgdrcopy:\
/opt/hpcc/include/htshmem:/opt/hpcc/include/hctensor
export CUPY_LIBRARY_PATH=/opt/hpcc/lib64:/opt/hpcc/lib
export CXXFLAGS="-include climits -fpermissive"
# JIT 运行时头定位（core.pyx hpcc 分支）：
export CUPY_HPCC_INCLUDE_PATH=$CUDA_HOME/include
taskset -c 0-7 nice -n 10 python setup.py bdist_wheel   # 或直接 bash build_mars.sh
```

**依赖轮子（离线）**：numpy ≥2.0（cp312）、Cython ≥3.2,<3.3、setuptools ≥77、wheel、
packaging、cuda-pathfinder（setup.py 无条件 install_requires；hpcc 运行时分支不实际使用
pathfinder 加载路径）。

**关键事实（勘察实证）**：
- cu-bridge 报 `CUDA_VERSION=11060`（CUDA 11.6 代际 API 面）。
- `libsymbol_cu.so`（733 符号）= 标准 cu*/cuda* 命名 shim；`libruntime_cu.so`（756 w*
  符号）= wcuda*/wnvrtc* 包装（NEEDED libhcruntime.so）；数学库为 hc* 原生命名。
- CuPy 所需 96 个运行时函数 100% 被 bridge 适配器覆盖（`#define cudaX wcudaX` + 导出双核对）。
- 设备属性：warpSize=64；wnvrtc 支持 arch [80, 75, 70]。
- 子模块必须拉取（third_party/cccl 90M 等；`cupy/_cccl/*` 为指向子模块的软链）。
- **SDK 自带 cub/thrust 移植**（/opt/hpcc/include/{cub,thrust}，legacy CUB_VERSION 101700、
  自包含无 <cuda/*> 依赖；thrust 设备后端=thrust::hc）。树内 CCCL 的 libcudacxx 与
  cu-bridge 头在 __nv_* typedef 上冲突 + 64 位 asm 约束 'l'（htcc 拒）→ AOT/JIT 一律
  用 SDK cub/thrust。
- libhcsparse 提供 legacy API 全族（gthr/gather/csrmv/Csr2cscEx2/SpSM/SpMat 等 553 符号）；
  bridge cusparse_wrapper.h 映射 cusparse*→hcsparse*（含 gthr 族 281-284 行）。
- libhcfft 提供 hcfftPlan1d/ExecC2C/MakePlanMany 等（cuFFT 主面）；XtSetJITCallback 无对应。

## 5. 已知问题与规避

1. **thrust/limits.h 劫持 `<limits.h>`**：SDK include 子目录含标准名头文件 → 宿主 g++
   路径白名单制（排除 thrust/hctlass 等）；`-include climits` 兜底。
2. **`init_wcuda_version()` 链接闭包**：include bridge cuda.h 链的编译单元引用
   `__wcuda_version_internal__`（libruntime_cu.so）→ 相关模块/探测必须链接 runtime_cu。
3. **cu-bridge nccl.h 新 API 超 SDK libhccl**：window/scalable/shrink 符号缺失 → nccl
   特性 hpcc 排除（cupy.cuda.nccl.available=False 优雅降级）。
4. **SDK cub 派发头 htcc 兼容缺口**：cub/device/dispatch/dispatch_reduce.cuh 在 htcc 下
   编译错（HCstream_st 不完整类型/下标诊断）→ cub 特性 hpcc 排除（cub 归约加速器默认关，
   通用归约内核服务；cupy.cuda.cub.available=False）。
5. **cupy_cusparse.h void* typedef 冲突**：bridge 映射真实 hcsparse 结构体指针 typedef →
   hpcc 跳过 CuPy 的 void* 兼容 typedef。
6. **hcSPARSE const 签名差异**：CUDA cusparse const-correct、hcsparse 非 const →
   `-fpermissive` 降级（ABI 相同）。
7. **cufft cudaDataType**：bridge 不映射该类型名 → cupy_cufft.h hpcc `#define
   cudaDataType hpccDataType`。
8. **hcsparse DenseToSparse 描述符一致性**：analysis 与 convert 必须用同一稀疏描述符
   （cuSPARSE 容忍空描述符 analysis，hcsparse 不容忍→INVALID_VALUE）→ denseToSparse
   hpcc 下 convert 前重跑 analysis。
9. **cusparse legacy API 块门控**：gthr/csrmv/CooAoS extern+wrapper 在
   `IF CUPY_CUDA_VERSION == 0`（HIP/stub）块——hpcc（11060）需门控扩展（pyx+pxd 同改），
   否则 check_availability('gthr')=True 而符号缺失（AttributeError）。
10. **默认加速器**：上游非 HIP 默认 'cub,nvmath' → hpcc 置空（cub 排除/nvmath 需
    cuda-python）；用户显式 CUPY_ACCELERATORS 开启的加速器在 hpcc 不可用。
11. **`__global__` 调 `__global__` 模板 = 动态并行**：htcc 拒；`__device__` 模板 +
    `__global__` wrapper 正常（spike 实证）。
12. **`--pre-include` CUDA 命名头缺口**：hcrtc 内建路径无 cuda_runtime.h/cuda.h →
    jitify 模式受限（主 JIT 路径不受影响）。
13. **cupy↔numpy 隐式混算拒绝（上游设计）**：`cupy_array * numpy_array` 抛 TypeError
    （core.pyx __array_ufunc__ 明示拒绝隐式 host-to-device 转换）——用户需显式
    `cupy.asarray`；非移植缺陷。
14. **cupyx.scipy.sparse dense 初始化仅收 cupy 数组**：`isdense = isinstance(x,
    cupy.ndarray)`（numpy 输入→"Unsupported initializer format"）；API 契约，非缺陷。
15. **共享机纪律**：ht-smi 查空闲卡；GPU 测试走排队调度（gpu-run.sh）；测试毕按 PID
    精确 kill；禁 pkill -f；编译限核降 priority（taskset/nice/低 jobs）。

## 6. 验证状态（真机实测，2026-12-23 / 2026-12-25 复核）

- **命门验证（spike 三轮，全绿）**：hcrtc/wnvrtc JIT 编译→LLVM bitcode 容器→module
  load→launch 数值 0 错；模板内核+name expression；`-I` include；warp64 shuffle 双模式
  （32 位掩码/width=32 独立 32 组 + 64 位掩码/width=64）数值正确。
- **numpy 对拍（validate_numpy_parity.py）：21 PASS / 0 FAIL**——ndarray 全操作/dtype
  全谱（fp16/fp32/fp64/int8-64/uint8/bool）/complex/28 ufuncs+特殊值/归约多轴+大数组
  （warp64 路径）/linalg（matmul/solve/inv/det/eigvalsh/norm/trace）/FFT 全族（hcFFT）/
  sparse csr 族（hcSPARSE+gthr）/random（legacy+Generator）/sorting（thrust hc 移植）/
  einsum。
- **JIT 内核（validate_jit_kernel.py）：9 PASS / 0 FAIL**——nvrtc surface/RawKernel
  f32+int64 atomicAdd/C++ 模板 name_expressions（RawModule）/RawModule 64-lane shuffle
  归约/ElementwiseKernel 全 dtype/ReductionKernel/编译选项/内核缓存。
- **API 采集（dump_api_surface.py → coverage_api.json）**：顶层公开 API 485；ufuncs
  25/25、fft 18/18、linalg 21/24（eig/eigvals=hcsolver 无 geev 真缺口）、random 19/19、
  sparse 11/14、ndimage 13/16（未通过项=探针构造/API 签名差异，详见 COVERAGE.md §2）。
- 运行环境：LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib +
  CUDA_PATH=~/fa-cudir + CUPY_HPCC_INCLUDE_PATH=~/fa-cudir/include；GPU 测试经
  gpu-run.sh 排队（-g 1）。

### 6.1 功能测试闭环复核（2026-12-25，双线 runner 实跑）

一键 runner：`bash mars/tests/run_all.sh`（版本线自动探测；venv 自动选择；
flock 排队；分步超时）。双线全绿：

| 步骤 | main（v14.3.0） | 12.0（v12.0.0） |
|---|---|---|
| S0 补丁面回归（静态） | 26/26 PASS | 18/18 PASS |
| S1 SoftLink 后端冒烟（8 项） | 8/8 PASS | 8/8 PASS |
| S2 numpy 对拍 | 21/21 PASS | 21/21 PASS |
| S3 JIT 内核 | 9/9 PASS | 9/9 PASS |
| S4 API 面采集 | 485 顶层（刷新 coverage_api.json） | 454 顶层（刷新 coverage_api_12.json） |

S1 覆盖四后端逐路实证：driver/runtime→libsymbol_cu（12.0 为编译期链接形态，
libruntime_cu 映射断言兼容）、nvrtc→libruntime_cu（wnvrtc JIT）、cufft→libhcfft、
cusparse→libhcsparse（CSR matvec 数值）+ cub/nccl 优雅降级断言。

**复核新发现**（详见 `mars/docs/KNOWN-ISSUES.md`）：
1. **KI-CUPY-01**：fp32 GEMM 为 TF32 级精度（64³ max rel ~1e-4，512³ ~6.6e-3；
   fp64 rtol=1e-10 全绿）——平台库行为，对拍须 fp64 严格口径。
2. **KI-CUPY-02**：旧 coverage_api.json（ndimage 5/16）为 R18 前陈旧数据——实跑
   13/16 复现 COVERAGE.md 口径，已刷新。
3. **KI-CUPY-06**：12.0 COO→CSR 重复项触发 hcspCoo2CsrKernel ATU trap
   （隔离取证：sorted 重复 trap / 无重复 OK / main 同输入 OK）——已规避
   （构造前去重）；main 线无此问题。
4. **B-9**：验证脚本在仓库根运行会被源码 cupy/ 目录遮蔽（sys.path[0]）——
   runner 已内置拷出运行。

### 6.2 测试覆盖明细（§5A 四态清单入口）

- 算子清单：`mars/reports/ops-coverage.md`（main 14/14 族 100%；12.0 13/13 涉及族，
  缺口单列）。
- 函数 API 清单：`mars/reports/api-coverage.md`（main 113/116=97.4%；12.0
  102/104=98.1% + 9 项初判 ⏳；四态含原因）。
- 机器可读数据：`coverage_api.json`（main）/ `coverage_api_12.json`（12.0），
  2026-12-25 刷新。
- 复现入口：`mars/tests/run_all.sh`（宣称与实跑一致，§5A runner 门禁）。

### 6.3 审计记录

| 日期 | 场景 | 对象 | 结论 | 命中/误报定性 | 处理 |
|---|---|---|---|---|---|
| 2026-12-25 | 全树红线（推送前） | cupy-mars main 树 | 首轮 FAIL → 清理后 **AUDIT PASS** | 真命中：根 `.pre-commit-config.yaml` + third_party 子模块物化的 `.github`/pre-commit 内容（80 文件，git 跟踪态——按审计技能 §3A「已跟踪→真命中」口径）；其余 5 项检查零命中 | `git rm` 移除（chore 提交）；子模块物化内容非活动工作流（GitHub 仅读仓库根 .github/workflows，根无 workflows），风险低但按 §0.3 零 CI 清理 |
| 2026-12-25 | commit 文本审计 | 本批增量 commit message | `audit.sh --text` 零命中 | — | 见推送记录 |

## 7. 已知限制/边界

见 [COVERAGE.md](COVERAGE.md) §3 不支持清单。要点：
- **NCCL 多 GPU**、**CUB 加速器**、cuTENSOR、cuSPARSELt、jitify 模式、LTOIR、RDC、
  cuda.compute 加速路径（详见 COVERAGE.md §3 逐项原因+替代）。
- **linalg eig/eigvals 不可用**：hcsolver 无 geev（一般矩阵特征值）；eigvalsh/eigh
  （对称）可用（对拍通过）。替代：symeig 路径或 CPU numpy/scipy。
- **bfloat16**：经可选依赖 ml_dtypes 暴露（离线未装，未验证）；C++ 头 bfloat16.cuh
  在树内。
- **hpcc 浮点排序 NaN 排尾不保证**（SDK legacy cub 无 CCCL NaN-last digit extractor；
  无 NaN 输入语义与上游一致；sort/argsort/lexsort 功能可用）。
- **FFT 回调（cufftXt JIT callback）**：hcfftXtSetCallback 存在但 CuPy 绑定路径未映射
  （XtSetJITCallback 无对应）——cupy.fft 回调高级特性受限。
- wheel 不含 SDK 库（NEEDED 经 LD_LIBRARY_PATH=/opt/hpcc/lib64 提供；构建
  CUPY_INSTALL_NO_RPATH=1）。
- **fp32 GEMM 为 TF32 级精度**（平台库行为，KI-CUPY-01）：严格精度对拍/计算用
  fp64；fp32 大数组 matmul 按 ~1e-3 相对误差预期。
- **12.0 对齐线构建验证已完成**（2026-12-23 路线 A；2026-12-25 复核全绿）：
  特有缺口 ndimage jitify（KI-CUPY-03，⏳ 初判）+ COO→CSR 重复项 trap
  （KI-CUPY-06，已规避）；其余与主线同口径（`12.0-gap-analysis.md` §7 执行记录）。

## 8. 相关技能

- `mars-hpcc-offline-build`（离线真卡构建方法论，本仓构建环境即其实践）
- `mars-hpcc-github`（发布规范：README 十节/AGENTS 八节/禁串审计/Projects 回写）
- `mars-hpcc-dev-libraries`（hcBLAS/hcRAND/hcSOLVER/hcSPARSE/hcFFT/hcCL API 参照）
- `mars-hpcc-dev-runtime`（hc_runtime API 参照）
- `mars-hpcc-gpu-specs`（warp 64/编译口径/踩坑清单）
