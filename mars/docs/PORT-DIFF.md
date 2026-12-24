# PORT-DIFF —— 相对上游的移植差异清单

> 人可读的移植差异复盘（便于向上游回馈与后续版本合并）。机器可读的补丁标记
> 回归见 `mars/tests/test_patch_regression.py`；逐项补丁说明见根目录 AGENTS.md §2。

## 移植路线（总纲）

**无符号盲替换**——上游源码原样保留，适配全部在构建配置层 + 最小侵入补丁：

1. `use_cuda_python=False` 路线：保留上游 Cython 直绑层（cupy_backends/cuda/libs/*.pyx），
   弃 cuda-python 依赖。
2. cu-bridge 编译期符号改名：cuda*→wcuda*、cublas*→hcblas*、cufft*→hcfft* 等
   （bridge wrapper 头 `#define` 机制，SDK 侧提供）。
3. 运行时 SoftLink hpcc 分支（dlopen + 前缀符号解析，仿上游 HIP 分支先例）：
   - nvrtc → `libruntime_cu.so` + prefix `wnvrtc`
   - driver/runtime → `libsymbol_cu.so`
   - cufft → `libhcfft.so` + prefix `hcfft`
   - cusparse → `libhcsparse.so` + prefix `hcsparse`
4. AOT/JIT cub/thrust 用 SDK 移植头（/opt/hpcc/include/{cub,thrust}，thrust::hc 后端），
   弃树内 CCCL（libcudacxx 与 cu-bridge 头 __nv_* typedef 冲突 + 64 位 asm 约束 'l'
   htcc 拒）。

## main 线（v14.3.0）：26 文件补丁

### 构建系统（6）

| # | 文件 | 改动 |
|---|---|---|
| 1 | `install/cupy_builder/_context.py` | `CUPY_INSTALL_USE_HPCC` 开关（与 use_cuda_python 互斥） |
| 2 | `install/cupy_builder/_command.py` | `compile_time_env['CUPY_USE_HPCC']` |
| 3 | `install/cupy_builder/_features.py` | `_hpcc_runtime_libs()`；特性库名映射（cufft→hcfft、cublas→hcblas、cusparse→hcsparse、curand→hcrand、cusolver→hcsolver、cuda/cudart/nvrtc→runtime_cu）；cudart_static→runtime_cu 共享库；**nccl/cub 特性 hpcc 排除**；CUDA 版本探测链接 runtime_cu + 跳过 12.0 下限 |
| 4 | `install/cupy_builder/cupy_setup_build.py` | `CUPY_USE_HPCC=1` C 宏 |
| 5 | `install/cupy_builder/install_build.py` | `build_and_run` hpcc 自动注入 runtime_cu（bridge `init_wcuda_version()` 引用 `__wcuda_version_internal__`）；AOT include 用 SDK cub/thrust |
| 6 | `install/cupy_builder/_compiler.py` | AOT nvcc hpcc 分支（单 gencode compute_80 + --std=c++17；去 -Xfatbin/-t——htcc 拒 -t） |

### 运行时绑定（5）

| # | 文件 | 改动 |
|---|---|---|
| 7 | `cupy_backends/cuda/libs/_cnvrtc.pxi` | hpcc SoftLink 分支（libruntime_cu.so + prefix wnvrtc）；GetPTX/GetPTXSize 符号名判定扩 wnvrtc |
| 8 | `cupy_backends/cuda/api/_driver_extern.pxi` | hpcc SoftLink 分支（libsymbol_cu.so） |
| 9 | `cupy_backends/cuda/api/_runtime_softlink.pxi` | hpcc SoftLink 分支（libsymbol_cu.so） |
| 10 | `cupy_backends/cuda/api/runtime.pyx` | `is_hpcc_environment` 编译期标志（绕开 cuda-pathfinder） |
| 11 | `cupy_backends/cuda/libs/__init__.py` | hpcc 跳过 pathfinder 预加载（扩展直链 hc* 库经 LD_LIBRARY_PATH） |

### 库绑定扩展（2）

| # | 文件 | 改动 |
|---|---|---|
| 12 | `cupy_backends/cuda/libs/cusparse.pyx` | hpcc SoftLink 分支（libhcsparse.so + prefix hcsparse）；legacy-API 块门控扩展 `CUPY_CUDA_VERSION == 0 or CUPY_USE_HPCC`（gthr/csrmv/CooAoS） |
| 13 | `cupy_backends/cuda/libs/cusparse.pxd` | csrsv2Info_t 等 Cython 侧类型声明同条件门控扩展 |

### 核心 kernel/core（4）

| # | 文件 | 改动 |
|---|---|---|
| 14 | `cupy/_core/_kernel.pyx` | warp>32 设备 full_mask=(1<<warp_size)-1 + ULL 后缀（64-lane warp shuffle 语义） |
| 15 | `cupy/_core/core.pyx` | JIT include hpcc 分支（SDK 根，CUPY_HPCC_INCLUDE_PATH/CUDA_PATH 定位） |
| 16 | `cupy/_core/_accelerator.pyx` | hpcc 默认加速器置空（上游默认 'cub,nvmath'——cub 已排除、nvmath 需 cuda-python） |
| 17 | `cupy/_core/_reduction.pyx` | _cub_reduction 懒导入（cub 排除时优雅回退通用归约） |

### 头文件/.cu（5）

| # | 文件 | 改动 |
|---|---|---|
| 18 | `cupy_backends/cuda/cupy_cusparse.h` | hpcc 跳过 void* 兼容 typedef（bridge 映射真实 hcsparse 结构体指针） |
| 19 | `cupy/cuda/cupy_cufft.h` | hpcc `#define cudaDataType hpccDataType` |
| 20 | `cupy/cuda/cufft.pyx` | hpcc SoftLink 分支（libhcfft.so + prefix hcfft；XtSetJITCallback 无对应→stub） |
| 21 | `cupy/cuda/cupy_cub.cu` | hpcc stub（cuda::std::numeric_limits 主模板继承 ::std + is_floating_point_v）；_multiply functor 分支 |
| 22 | `cupy/cuda/cupy_thrust.cu` | hpcc 策略命名空间 `thrust::hc::par_nosync`；NaN-last digit extractor 段守护跳过 |

### Python 层（3）+ 版本（1）

| # | 文件 | 改动 |
|---|---|---|
| 23 | `cupy/cuda/__init__.py` | cub 导入 try/except → _UnavailableModule；cufft pathfinder 预加载 hpcc 跳过 |
| 24 | `cupyx/_runtime.py` | cub_build_version 取值 try/except 守护 |
| 25 | `cupyx/cusparse.py` | denseToSparse hpcc 下 convert 前重跑 analysis（hcsparse 不容忍空描述符 analysis） |
| 26 | `cupy/_version.py` | 版本标识 `14.3.0+cupy14.3.0.hpcc3.10.2.6` |

## 12.0 线（v12.0.0）：18 文件（构建系统 7 / 源码 9 / 新建 stub 1 / 版本 1）

与 main 线的结构差异（12.0 代际特有）：

- **nvrtc 编译期绑定**（14.3 为运行时 SoftLink）：新增 compat 头
  `cupy_backends/cuda/cupy_nvrtc.h`（`typedef hcrtcResult nvrtcResult` /
  `typedef hcrtcProgram nvrtcProgram` + 13 个 `#define nvrtcX wnvrtcX`——bridge
  nvrtc_wrapper 仅声明 wnvrtc* 无改名宏）+ `libs/nvrtc.pyx` SoftLink 分支。
- **构建系统 7 文件**：较 main 多 `_preflight.py`（hpcc 跳过 cub 子模块检查——cub
  stub 路线无需 CUB 源）。
- **core.pyx 补丁点不同**：12.0 为 compile_with_cache 跳过 bundled `cupy/_cuda/cuda-*`
  目录（捆绑 cuda_fp16.hpp 72 处 'h'/'l' asm 约束 htcc 拒；bridge include 提供
  0-asm 同代头）；main 线为 JIT include hpcc 分支。
- **cupy_thrust.cu 策略不同**：12.0 用 `thrust::hc::par`（14.3 用 par_nosync——代际差异）。
- **cub pure-Python stub**（新建 `cupy/cuda/cub.py`）：12.0 的 `_runtime.py`/`_csr.py`
  运行时调用 `cub.get_build_version()` 需要——stub 提供 11060/常量镜像（main 线
  cub 消费者路径不同，以 try/except 守护处理）。
- **12.0 无 pathfinder 依赖**（libs/__init__ 无懒加载——main 线补丁 #11 不适用）；
  加速器默认全空（无 main 线默认加速器补丁 #16）。
- **cudnn 特性排除**（12.0 有 cudnn 模块；hcdnn 映射决策待定→本期排除，遗留 API
  上游 13.x 已删除）；profiler 模块（CUPTI 等价面）排除。

逐项文件清单与行级说明见 12.0 分支 `AGENTS.md` §2（该分支为单版文档）。

## 排除/裁剪的上游特性（双线一致）

| 特性 | 处置 | 原因 |
|---|---|---|
| nccl（多 GPU） | 构建排除，`available=False` 优雅降级 | cu-bridge nccl.h 新 API 超 SDK libhccl |
| cub（加速器） | 构建排除，通用归约回退 | SDK cub 派发头 htcc 兼容缺口 |
| cutensor / cusparselt | 自动跳过（optional） | 平台无对应库 |
| jitify 模式 | 头文件在，运行受限 | hcrtc --pre-include CUDA 命名头缺口 |
| LTOIR / RDC | 不可用 | wnvrtc 无 LTOIR；libsymbol_cu 无 cuLink*_v2 |
| cuda.compute / nvmath | 自动回退通用内核 | 无 cuda-python |