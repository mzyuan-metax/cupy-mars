# AGENTS.md —— cupy-mars 12.0 对齐线

## 1. 仓库概述

- **项目**：CuPy（NumPy & SciPy for GPU）→ Mars HTHPCC 平台源码移植——**v12.0.0 对齐线**
  （branch `12.0`，厂商对齐/hcpy 代际）。主线 v14.3.0 见 main 分支。
- **目标栈**：Mars HTHPCC（htcore 架构，64-lane warp）；GPU 泛称 Mars GPU。
- **版本标识**：`cupy12.0.0-hpcc3.10.2.6`；wheel 本地版本段 `+cupy12.0.0.hpcc3.10.2.6`。
- **import 命名空间**：`cupy`（不变）；**API 使用方式**：与上游零差异。
- **移植路线**：与主线同构——`use_cuda_python=False`（Cython 直绑层）+ cu-bridge 编译期
  符号改名 + 运行时 SoftLink hpcc 分支（nvrtc→libruntime_cu/wnvrtc、cusparse→
  libhcsparse/hcsparse）+ AOT thrust 用 SDK 移植（thrust::hc）。12.0 特有：nvrtc 为
  编译期绑定（compat 头方案，§2-7）、捆绑 CUDA 头跳过（§5-8）、cub stub（§5-9）。

## 2. 迁移规则与工具

- 无符号盲替换：上游源码原样保留，适配在构建配置层（`CUPY_INSTALL_USE_HPCC` 开关）+
  最小侵入补丁（**16 项**，vs 主线 26 项——12.0 构建面更小）。
- 补丁清单（12.0 线）：
  - **构建系统（7）**：
    1. `install/cupy_builder/_context.py`：`use_hpcc`（CUPY_INSTALL_USE_HPCC，与
       use_cuda_python 互斥）。
    2. `install/cupy_builder/_command.py`：`compile_time_env['CUPY_USE_HPCC']`。
    3. `install/cupy_builder/_features.py`：`_hpcc_runtime_libs()`（runtime_cu+
       pthread/rt/dl）；CUDA_cuda 库映射（runtime_cu+hcblas/hcfft/hcrand/hcsparse）；
       cusolver→hcsolver+runtime libs；random→hcrand+runtime libs；thrust/jitify→
       runtime libs；**hpcc 特性列表排除 cudnn/nccl/cutensor/cub/cusparselt**。
    4. `install/cupy_builder/cupy_setup_build.py`：`CUPY_USE_HPCC=1` C 宏（注意：
       `__HIP_PLATFORM_*` 宏保持在 use_hip 块内——插入位置错误曾致 bridge wrapper
       走 HIP 路径 typedef 冲突）。
    5. `install/cupy_builder/_compiler.py`：hpcc gencode 分支（单
       `--generate-code=arch=compute_80,code=sm_80` + `--std=c++17`；htcc 拒 `-t`；
       `--compiler-options` 复合参数（空格分隔多 flag）htcc 拒——单参数）。
    6. `install/cupy_builder/_preflight.py`：hpcc 跳过 cub 子模块检查（cub stub 无需
       CUB 源；jitify 子模块仍需）。
    7. `install/cupy_builder/install_build.py`：`build_and_run` hpcc 注入 runtime_cu +
       CUPY_LIBRARY_PATH（bridge cuda.h 链 `init_wcuda_version()` 引用
       `__wcuda_version_internal__`——所有探测/扩展需链接）。
  - **源码（9）**：
    8. `cupy_backends/cuda/cupy_nvrtc.h`：hpcc compat——`typedef hcrtcResult
       nvrtcResult` / `typedef hcrtcProgram nvrtcProgram` + 13 个
       `#define nvrtcX wnvrtcX`（bridge nvrtc_wrapper 仅声明 wnvrtc* 无改名宏；
       CUDA_VERSION<11010 stub 块 hpcc 天然跳过）。
    9. `cupy_backends/cuda/libs/nvrtc.pyx`：SoftLink hpcc 分支
       （`_libname='libruntime_cu.so'` + prefix 'wnvrtc'——新式 API
       GetNumSupportedArchs/GetSupportedArchs/GetNVVM*）。
    10. `cupy_backends/cuda/libs/cusparse.pyx`：SoftLink hpcc 分支
        （`_libname='libhcsparse.so'` + prefix 'hcsparse'）。
    11. `cupy_backends/cuda/cupy_cusparse.h`：`#if CUSPARSE_VERSION < 11600` void*
        typedef 块加 `!defined(CUPY_USE_HPCC)` 守护（bridge CUSPARSE_VERSION=11500
        触发该块；经 wrapper #define 展开与 hcsparse 真实类型冲突）。
    12. `cupy/cuda/cupy_cufft.h`：hpcc `#define cudaDataType hpccDataType`。
    13. `cupy/cuda/cupy_thrust.cu`：hpcc 策略 `namespace cuda { using
        thrust::hc::par; }`（12.0 用 cuda::par；主线 14.3 用 par_nosync——代际差异）。
    14. `cupy/_core/core.pyx`：compile_with_cache hpcc 跳过 bundled `cupy/_cuda/
        cuda-*` 目录（捆绑 cuda_fp16.hpp 72 处 'h'/'l' asm 约束 htcc 拒；bridge
        include（CUDA_PATH/include）提供 0-asm 同代头）。
    15. `cupyx/cusparse.py`：denseToSparse hpcc 下 convert 前重跑 analysis
        （hcsparse 要求 analysis/convert 同描述符——cuSPARSE 容忍空描述符
        analysis，hcsparse 返回 INVALID_VALUE）。
    16. `cupy_backends/cuda/api/runtime.pyx`：`is_hpcc_environment` 编译期标志。
  - **新建（1）+ 版本（1）**：
    - `cupy/cuda/cub.py`：pure-Python stub（cub 特性排除后 `_runtime.py:194`
      `cub.get_build_version()` 与 `_csr.py:194` `cub._get_cuda_build_version()`
      运行时调用需要——提供 11060/cub_histogram→None/常量镜像 cub.pxd enum；
      `_reduction` 类消费者加速器门控默认关）。
    - `cupy/_version.py`：`12.0.0+cupy12.0.0.hpcc3.10.2.6`。
- 12.0 无 pathfinder 依赖（libs/__init__ 无懒加载——主线补丁不适用）；加速器默认
  全空（无主线默认加速器补丁）。

## 3. 目录结构

同 main 分支布局；差异：`cupy/_core/include/cupy/_cuda/cuda-{10.2,11.0,11.1,11,12}/`
为 12.0 特有捆绑 CUDA 头目录（hpcc JIT 跳过，见 §5-8）；子模块仅
`cupy/_core/include/cupy/{cub,jitify}`（cub 1.8.0——stub 路线下不参与构建；jitify
pin 4a37de0 参与构建）。无 third_party/（12.0 代际布局）。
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
export CUPY_INSTALL_USE_HPCC=1 CUPY_USE_CUDA_PYTHON=0
export CUPY_NUM_BUILD_JOBS=4    # 共享机：taskset -c 0-7 nice -n 10 配合
# 依赖（离线轮子）：python3.12 venv + numpy==1.26.4 + Cython==0.29.37 +
#   fastrlock==0.8.4 + setuptools（distutils shim 必需——Cython 0.29 的
#   Cython.Build 直接 import distutils.extension）+ wheel + packaging
# include/library/编译标志与主线一致（见 main 分支 AGENTS.md §4；CUPY_INCLUDE_PATH
# 同样排除 thrust/hctlass 等标准名劫持目录；CXXFLAGS="-include climits -fpermissive"）
taskset -c 0-7 nice -n 10 python setup.py bdist_wheel   # 或 bash build_mars.sh
```

**关键事实**：cu-bridge 报 CUDA_VERSION=11060（bridge cusparse CUSPARSE_VERSION=11500）；
warpSize=64；wnvrtc archs=[80,75,70]；jitify 子模块浅克隆即可（check_jitify_version
无 .git 优雅降级 -1）。

## 5. 已知问题与规避

1. **distutils shim 必需**：Cython 0.29 的 Cython.Build `from distutils.extension
   import Extension`——py3.12 无 stdlib distutils；venv 必装 setuptools（shim 重定向）。
2. **`__HIP_PLATFORM_*` 宏位置**：必须保持在 `if use_hip:` 块内（误入 hpcc 块 →
   bridge wrapper 走 HIP typedef 路径 → 与 hcsparse 真实类型冲突）。
3. **htcc 参数限制**：拒 `-t`；`--compiler-options` 不接受空格分隔多 flag（复合参数
   报 unknown argument）——单 flag 单参数。
4. **bridge cuda.h 链链接闭包**：`init_wcuda_version()` 引用
   `__wcuda_version_internal__`（libruntime_cu.so）——探测与独立特性扩展
   （cusolver/random/thrust/jitify）各自链接 runtime_cu（_hpcc_runtime_libs()）。
5. **捆绑 CUDA 头 asm 约束**：`cupy/_cuda/cuda-*/cuda_fp16.hpp` 72 处 'h'/'l' asm
   （htcc 拒）→ hpcc JIT 跳过 bundled 目录（bridge 头 0 asm）；JIT 头解析依赖
   CUDA_PATH（_cuda_path→bridge include）。
6. **hcsparse DenseToSparse 描述符一致性**：analysis/convert 须同稀疏描述符 →
   denseToSparse hpcc 下 convert 前重跑 analysis。
7. **nvrtc 编译期绑定**：12.0 nvrtc 主函数为编译期 extern（vs 主线 SoftLink）→
   compat 头（typedef + 13 #define）方案；新式 API（GetNumSupportedArchs 等）走
   SoftLink wnvrtc。
8. **cusparse.h void* typedef 块**：bridge CUSPARSE_VERSION=11500 触发 `<11600` 块 →
   hpcc 守护跳过（bridge #define 提供真实类型映射）。
9. **cub 运行时消费者**：12.0 `_runtime.py:194`/`_csr.py:194` 运行时调用 cub 函数 →
   pure-Python stub（get_build_version→11060 使 _csr 版本门控走通用 spmv；
   cub_histogram→None 使 histogram 走纯 CuPy 回退）。
10. **模板内核显式标准**：12.0 上游行为——name_expressions 需 `options=('--std=...',)`
    （tuple，12.x 类型严格）。
11. **共享机纪律**：ht-smi 查空闲卡；GPU 测试排队（gpu-run.sh）；禁 pkill -f；
    编译限核降 priority。

## 6. 验证状态（真机实测，2026-12-23 / 2026-12-25 复核）

- **numpy 对拍：21 PASS / 0 FAIL**（与主线同一套件：ndarray 全操作/dtype 全谱/
  ufuncs+特殊值/归约多轴+大数组 warp64/linalg matmul-solve-inv-det-eigvalsh/FFT 全族/
  sparse csr 族/random/sort（thrust hc）/einsum）。
- **JIT 内核：9 PASS / 0 FAIL**（nvrtc surface/RawKernel f32+int64 atomicAdd/模板
  name_expressions（显式 --std）/RawModule 64-lane shuffle/ElementwiseKernel 全
  dtype/ReductionKernel/编译选项/内核缓存）。
- 核心冒烟：arith/sum/matmul/random mean/sort/fft 数值全对。
- API 采集：coverage_api_12.json（顶层计数+分组冒烟）。
- 运行环境：LD_LIBRARY_PATH=/opt/hpcc/... + CUDA_PATH=~/fa-cudir +
  PATH=~/fa-cudir/bin:$PATH；GPU 测试经 gpu-run.sh 排队。

### 6.1 功能测试闭环复核（2026-12-25，runner 实跑）

一键 runner：`bash mars/tests/run_all.sh`（版本线自动探测 → 12.0；venv 自动选择
venv-cupy12；flock 排队；分步超时）。全绿：

| 步骤 | 12.0（v12.0.0） |
|---|---|
| S0 补丁面回归（静态） | 18/18 PASS |
| S1 SoftLink 后端冒烟（8 项） | 8/8 PASS（B1 断言兼容 12.0 编译期链接形态：libruntime_cu 映射） |
| S2 numpy 对拍 | 21/21 PASS |
| S3 JIT 内核 | 9/9 PASS |
| S4 API 面采集 | 454 顶层（刷新 coverage_api_12.json） |

**复核新发现**（详见 `mars/docs/KNOWN-ISSUES.md`）：
1. **KI-CUPY-06**：COO→CSR 重复项触发 hcspCoo2CsrKernel ATU trap（Xnack 0x8）——
   隔离取证：random/sorted 含重复 trap、无重复 OK、main 线同输入 OK；已规避
   （构造前去重）。12.0 特有（main 线无此问题）。
2. **KI-CUPY-03 定性确认**：ndimage filter 族 9 项 JitifyException 复现
   （⏳ 初判不支持——jitify compat 头为转支持候选，机制同 nvrtc compat 头）。
3. **fp32 GEMM TF32 级精度**（KI-CUPY-01，双线同）：对拍须 fp64 严格口径。
4. **B-9**：验证脚本仓库根运行被源码 cupy/ 遮蔽（sys.path[0]）——runner 已内置
   拷出运行。

### 6.2 测试覆盖明细（§5A 四态清单入口）

- 算子清单：`mars/reports/ops-coverage.md`（12.0 节：13/13 涉及族，COO→CSR
  重复项 ❌ 子项 + ndimage jitify ⏳ 单列）。
- 函数 API 清单：`mars/reports/api-coverage.md`（12.0 节：102/104=98.1% +
  9 项初判 ⏳；cross/csr_solve ❌ 为上游版本面事实）。
- 机器可读数据：`coverage_api_12.json`（2026-12-25 刷新）。
- 复现入口：`mars/tests/run_all.sh`（宣称与实跑一致，§5A runner 门禁）。

### 6.3 审计记录

| 日期 | 场景 | 对象 | 结论 | 命中/误报定性 | 处理 |
|---|---|---|---|---|---|
| 2026-12-25 | 全树红线（推送前） | cupy-mars 12.0 树 | 首轮 FAIL → 清理后 **AUDIT PASS** | 真命中：根 `.pre-commit-config.yaml`（1 文件，跟踪态）；其余 5 项检查零命中 | `git rm` 移除（chore 提交） |
| 2026-12-25 | commit 文本审计 | 本批增量 commit message | `audit.sh --text` 零命中 | — | 见推送记录 |

## 7. 已知限制/边界

见 [COVERAGE.md](COVERAGE.md) §3（10 项逐项）。要点：NCCL/cub 功能面（stub）/cudnn/
cutensor/cusparselt/jitify 模式/LTOIR/RDC/bfloat16（ml_dtypes）/NaN 排尾/模板显式
标准/CUDA_PATH 依赖。完整构建-验证链与主线一致性见 `12.0-gap-analysis.md` §7。

## 8. 相关技能

- `mars-hpcc-offline-build`（离线真卡构建方法论）
- `mars-hpcc-github`（发布规范：README 十节（版本分支单版英文裁剪）/孤儿单提交/tag/禁串审计/Projects 回写）
- `mars-hpcc-dev-libraries`（hcBLAS/hcRAND/hcSOLVER/hcSPARSE/hcFFT/hcCL API 参照）
- `mars-hpcc-dev-runtime`（hc_runtime API 参照）
- `mars-hpcc-gpu-specs`（warp 64/编译口径/踩坑清单）