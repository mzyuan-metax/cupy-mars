# ENV —— 真机环境快照（cupy-mars）

> 离线真卡机环境口径（无内网 IP / 凭据）。构建与验证复现以本快照为准。

## 硬件与系统

| 项 | 值 |
|---|---|
| GPU | 2× Mars GPU（htcore 架构，warpSize=64；测试用 GPU1，GPU0 外部服务保留） |
| 系统 | Ubuntu 22.04（x86_64，16 核共享机） |
| 驱动 | Mars 驱动（/opt/htdriver 代际，随 SDK 配套） |

## 软件栈

| 项 | 值 |
|---|---|
| HTHPCC SDK | 3.10.2.6（/opt/hpcc） |
| cu-bridge | `$HOME/fa-cudir`（nvcc/gnu→cucc 包装目录；报 CUDA_VERSION=11060） |
| 编译器 | htcc（/opt/hpcc/bin + /opt/hpcc/htgpu_llvm/bin） |
| Python | 3.12（两线 venv 同代际） |
| main 线 venv | `/home/test/venv-cupy`（numpy 2.x + Cython ≥3.2） |
| 12.0 线 venv | `/home/test/venv-cupy12`（numpy 1.26.4 + Cython 0.29.37 + fastrlock + setuptools shim） |
| GPU 排队锁 | `/home/test/.gpu-test.lock`（flock；存在即启用排队） |

## 关键符号面（勘察实证）

- `libsymbol_cu.so`（733 符号）：cu*/cuda* 命名 shim（driver+runtime 兼容面）。
- `libruntime_cu.so`（756 w* 符号）：wcuda*/wnvrtc*（NVRTC 全镜像，NEEDED
  libhcruntime.so）；wnvrtc 支持 arch [80, 75, 70]。
- 数学库 hc* 原生命名：libhcblas / libhcfft / libhcrand / libhcsparse /
  libhcsolver / libhcdnn / libhccl（无 CUDA 命名数学库）。
- CuPy 所需 96 个运行时函数 100% 被 bridge 适配器覆盖。

## 运行环境变量（测试口径）

```bash
export LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib
export CUDA_PATH=$HOME/fa-cudir
export CUPY_HPCC_INCLUDE_PATH=$HOME/fa-cudir/include
export CUDA_VISIBLE_DEVICES=1
```

## 依赖轮子（离线，wheelhouse 口径）

- main 线：numpy≥2.0（cp312）、Cython≥3.2,<3.3、setuptools≥77、wheel、packaging、
  cuda-pathfinder。
- 12.0 线：numpy 1.26.4、Cython 0.29.37、fastrlock 0.8.x、setuptools（_distutils_hack
  shim 必需——py3.12 无 stdlib distutils）、wheel、packaging。
- 安装口径：`pip install --no-index --find-links <wheelhouse> <pkg>`
  （见 `mars/scripts/install_deps.sh`）。

## 构建产物位置（真机）

- 构建树：`~/cupy-build/cupy-14.3.0/`（main 线）、`~/cupy-build/cupy-12.0.0/`（12.0 线）。
- 构建日志：`~/cupy-build/build14.log` / `build12.log`。