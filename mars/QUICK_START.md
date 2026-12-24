# QUICK_START —— cupy-mars（12.0 对齐线）详细编译 / 验证 / 运行

> 根目录 README 的「编译 / 验证 / 运行」三节只保留可复制代码块；本文收录完整步骤。
> 真机环境快照见 `ENV.md`。与 main 线差异：Cython 0.29 + numpy 1.26 代际、
> fastrlock 依赖、nvrtc 编译期绑定（compat 头）、cub pure-Python stub。

## 1. 编译（真机，air-gapped）

### 1.1 前置条件

- Mars HTHPCC SDK（含 cu-bridge 包装目录，下文 `$HOME/fa-cudir`）
- Python 3.12 venv + **Cython 0.29.37**（`<3`；py3.12 需 setuptools `_distutils_hack`
  shim——venv 必装 setuptools，实证可行）+ numpy 1.26.4 + fastrlock 0.8.x
- jitify 子模块内容（cub 子模块为空目录——stub 路线，`_preflight.py` hpcc 跳过检查）

### 1.2 环境变量全集

与 main 线同构（差异：CUPY_INCLUDE_PATH 白名单同口径；12.0 无 pathfinder 预加载
分支）。全集见 main 分支同名文件与根目录 `AGENTS.md` §4；核心开关：

```bash
export CUPY_INSTALL_USE_HPCC=1 CUPY_USE_CUDA_PYTHON=0
export CXXFLAGS="-include climits -fpermissive"
export CUPY_HPCC_INCLUDE_PATH=$CUDA_HOME/include
```

### 1.3 构建

```bash
taskset -c 0-7 nice -n 10 bash build_mars.sh
# 或直接
taskset -c 0-7 nice -n 10 python setup.py bdist_wheel
```

产物：`dist/cupy-12.0.0+cupy12.0.0.hpcc3.10.2.6-cp312-cp312-linux_x86_64.whl`。

### 1.4 安装

```bash
pip install --no-index dist/cupy-12.0.0*.whl
```

## 2. 验证（真机 Mars GPU）

### 2.1 一键 runner（推荐）

```bash
CUDA_VISIBLE_DEVICES=1 bash mars/tests/run_all.sh
# 版本线自动探测（cupy/_version.py → 12.0）；venv 自动选择 venv-cupy12
```

步骤：S0 补丁面回归（18 文件）→ S1 SoftLink 后端冒烟（8 项）→ S2 numpy 对拍
（21 项）→ S3 JIT 内核（9 项；12.0 模板内核需显式 --std——上游行为，测试已适配）→
S4 API 面采集（输出 `mars/reports/coverage_api_12.json`）。

### 2.2 分项运行

```bash
export LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib
export CUDA_PATH=$HOME/fa-cudir CUPY_HPCC_INCLUDE_PATH=$HOME/fa-cudir/include
# ⚠️ 在仓库根之外运行（仓库根 cupy/ 源码目录会遮蔽已装 wheel）
cd /tmp && python <repo>/validate_numpy_parity.py
cd /tmp && python <repo>/validate_jit_kernel.py
cd /tmp && python <repo>/dump_api_surface.py
```

### 2.3 判定标准

- S2：`PARITY RESULT: 21 PASS / 0 FAIL`；S3：`9 PASS / 0 FAIL`；S1：`8 PASS / 0 FAIL`。
- GPU 纪律：测前 `ht-smi | tail -12` 确认目标卡空闲；测毕复核无残留进程。

## 3. 运行（Demo / 基本使用）

```bash
pip install cupy-12.0.0+cupy12.0.0.hpcc3.10.2.6-cp312-cp312-linux_x86_64.whl
python -c "import cupy; a = cupy.arange(10); print((a * 2).sum())"
```

- 上游示例目录：`examples/`（未逐一真机验证，按需自取）。
- 性能基准：`mars/benchmarks/`（结果入 `mars/PERF.md`）。

## 4. 排错速查（12.0 特有项）

| 症状 | 原因 / 规避 |
|---|---|
| `from distutils.extension import Extension` ModuleNotFoundError | venv 未装 setuptools（_distutils_hack shim 缺失）——装 setuptools |
| Cython 0.29 编译 .pyx 失败 | 检查 setuptools shim 启用（SETUPTOOLS_USE_DISTUTILS=local 默认）；见 AGENTS §5 |
| CSR 构造含重复 (row,col) 项时 ATU trap | KI-CUPY-06：12.0 COO→CSR 重复项缺陷——构造前去重/排序合并 |
| ndimage filter 族 JitifyException | KI-CUPY-03：12.0 ndimage 走 jitify 路径（hcrtc pre-include 缺口）——非 filter 函数可用 |
| `ImportError: partially initialized module 'cupy._core'` | 在仓库根运行验证脚本——拷出仓库根运行（runner 已处理） |
| `RuntimeError: geev is not available` | 预期缺口：hcsolver 无 geev；对称矩阵用 eigh/eigvalsh |