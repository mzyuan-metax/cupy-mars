# QUICK_START —— cupy-mars 详细编译 / 验证 / 运行

> 根目录 README 的「编译 / 验证 / 运行」三节只保留可复制代码块；本文收录完整步骤、
> 环境、注意事项与排错。真机环境快照见 `ENV.md`。

## 1. 编译（真机，air-gapped）

### 1.1 前置条件

- Mars HTHPCC SDK（含 cu-bridge 包装目录，下文 `$HOME/fa-cudir`）
- Python ≥3.11 venv（main 线 cp312；12.0 线同为 cp312 + Cython 0.29.37）
- 离线依赖轮子：numpy、Cython、setuptools≥77、wheel、packaging、cuda-pathfinder
  （12.0 线另需 fastrlock；精确版本见 `mars/requirements.txt` 与 `ENV.md`）
- third_party 子模块已拉取（cccl/dlpack/jitify/xsf；hpcc 路线下 cccl 仅余 dlpack
  头与 jitify 源参与构建）

### 1.2 环境变量全集

```bash
export HPCC_PATH=/opt/hpcc
export CUDA_HOME=$HOME/fa-cudir CUDA_PATH=$HOME/fa-cudir   # cu-bridge nvcc 包装目录
export PATH=$HOME/fa-cudir/bin:$PATH:/opt/hpcc/htgpu_llvm/bin:/opt/hpcc/bin
export LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=1200
export CUPY_INSTALL_USE_HPCC=1 CUPY_USE_CUDA_PYTHON=0
export CUPY_NUM_BUILD_JOBS=4          # 共享机限核：配合 taskset/nice
# 宿主 g++ include 白名单：⚠️ 必须排除 thrust/hctlass/hctlassEx/cub/cute/hccub
# （thrust/limits.h 会劫持 <limits.h> 致 UINT_MAX 未定义）
export CUPY_INCLUDE_PATH=/opt/hpcc/include:/opt/hpcc/include/common:/opt/hpcc/include/hcr:\
/opt/hpcc/include/hcblas:/opt/hpcc/include/hcdnn:/opt/hpcc/include/hcrand:\
/opt/hpcc/include/hcsolver:/opt/hpcc/include/hcsparse:/opt/hpcc/include/hcfft:\
/opt/hpcc/include/hccl:/opt/hpcc/include/hctx:/opt/hpcc/include/htsml:\
/opt/hpcc/include/hckl:/opt/hpcc/include/hclog:/opt/hpcc/include/hcmpp:\
/opt/hpcc/include/hpti:/opt/hpcc/include/misc:/opt/hpcc/include/htgdrcopy:\
/opt/hpcc/include/htshmem:/opt/hpcc/include/hctensor
export CUPY_LIBRARY_PATH=/opt/hpcc/lib64:/opt/hpcc/lib
export CXXFLAGS="-include climits -fpermissive"
export CUPY_HPCC_INCLUDE_PATH=$CUDA_HOME/include   # JIT 运行时头定位
```

### 1.3 构建

```bash
# 共享机限核降优先级口径
taskset -c 0-7 nice -n 10 bash build_mars.sh
# 或直接
taskset -c 0-7 nice -n 10 python setup.py bdist_wheel
```

产物：`dist/cupy-<版本>+cupy<版本>.hpcc<SDK>-cp312-cp312-linux_x86_64.whl`。
wheel 不含 SDK 库（NEEDED 经 LD_LIBRARY_PATH 解析；构建 CUPY_INSTALL_NO_RPATH=1）。

### 1.4 安装

```bash
pip install --no-index dist/cupy-*.whl
```

## 2. 验证（真机 Mars GPU）

### 2.1 一键 runner（推荐）

```bash
# GPU1（GPU0 外部服务勿动）；自带 flock 排队（锁文件存在时）与分步超时
CUDA_VISIBLE_DEVICES=1 bash mars/tests/run_all.sh
```

步骤：S0 补丁面回归（静态）→ S1 SoftLink 后端冒烟 → S2 numpy 对拍（21 项）→
S3 JIT 内核（9 项）→ S4 API 面采集（输出 `mars/reports/coverage_api*.json`）。
版本线自动探测（`cupy/_version.py`）；venv 自动选择（可用 `CUPY_VENV` 覆盖）。

### 2.2 分项运行

```bash
export LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib
export CUDA_PATH=$HOME/fa-cudir CUPY_HPCC_INCLUDE_PATH=$HOME/fa-cudir/include
# 注意：在仓库根之外运行（仓库根 cupy/ 源码目录会遮蔽已安装 wheel）
cd /tmp && python <repo>/validate_numpy_parity.py    # 21 项核心门禁
cd /tmp && python <repo>/validate_jit_kernel.py      # 9 项 JIT 命门
cd /tmp && python <repo>/dump_api_surface.py         # API 采集 → coverage_api.json
```

### 2.3 判定标准

- S2：`PARITY RESULT: 21 PASS / 0 FAIL`；S3：`9 PASS / 0 FAIL`；S1：`8 PASS / 0 FAIL`。
- GPU 纪律：测前 `ht-smi | tail -12` 确认目标卡空闲；测毕复核无残留进程。

## 3. 运行（Demo / 基本使用）

```bash
pip install cupy-14.3.0+cupy14.3.0.hpcc3.10.2.6-cp312-cp312-linux_x86_64.whl
python -c "import cupy; a = cupy.arange(10); print((a * 2).sum())"
```

- 上游示例目录：`examples/`（未逐一真机验证，按需自取）。
- 性能基准：`mars/benchmarks/`（bench_cupy_ops.py 绝对值 + bench_sdk_baseline.c
  SDK 同口径基线；结果入 `mars/PERF.md`）。

## 4. 排错速查

| 症状 | 原因 / 规避 |
|---|---|
| `ImportError: partially initialized module 'cupy._core'` | 在仓库根运行验证脚本——源码 cupy/ 遮蔽已装 wheel；拷出仓库根运行（runner 已处理） |
| `libhtomp.so: cannot open shared object` | LD_LIBRARY_PATH 缺 `/opt/hpcc/htgpu_llvm/lib`（运行期扩展解析） |
| JIT 编译 `UINT_MAX undeclared` | CUPY_INCLUDE_PATH 误含 thrust/ 目录（limits.h 劫持）；按 §1.2 白名单 |
| 队列创建无限挂起 | 目标卡有外部负载——换空闲卡或排队（ht-smi Process 段确认） |
| `RuntimeError: geev is not available` | 预期缺口：hcsolver 无 geev；对称矩阵用 eigh/eigvalsh |