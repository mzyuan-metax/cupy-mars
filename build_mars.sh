#!/bin/bash
# cupy-mars 12.0 对齐线构建脚本（Mars HTHPCC / hpcc 栈）
#
# 前置条件：
#   - Mars HTHPCC SDK（/opt/hpcc，含 cu-bridge 工具链）
#   - Python 3.12 venv，含 numpy==1.26.4 / Cython==0.29.37 / fastrlock==0.8.4 /
#     setuptools（distutils shim 必需——Cython 0.29 直接 import distutils.extension）/
#     wheel / packaging（离线环境请预下轮子）
#   - cu-bridge nvcc 包装目录（bin/nvcc → cucc；include → cu-bridge CUDA 头），
#     以 CUDA_HOME/CUDA_PATH 指向（下文 $CUDA_HOME 即该目录）
#   - 源码树根目录执行本脚本
#
# 关键说明（细节见 AGENTS.md §4/§5）：
#   - CUPY_INSTALL_USE_HPCC=1：hpcc 构建开关（库名映射/SoftLink 分支/AOT gencode）
#   - CUPY_USE_CUDA_PYTHON=0：保留 Cython 直绑层
#   - CUPY_INCLUDE_PATH：SDK hc 头白名单——必须排除 thrust/hctlass/hctlassEx/cub/cute/
#     hccub 子目录（thrust/limits.h 会劫持 <limits.h>）
#   - CXXFLAGS "-include climits -fpermissive"：UINT_MAX 兜底 + hcSPARSE 非 const 声明降级
#   - 运行时需 LD_LIBRARY_PATH 含 SDK lib 目录（wheel 不含 SDK 库）
set -x
cd "$(dirname "$0")" || exit 91

: "${CUDA_HOME:=$HOME/cu-bridge-dir}"   # cu-bridge nvcc 包装目录（按环境调整）
export HPCC_PATH="${HPCC_PATH:-/opt/hpcc}"
export CUDA_PATH="${CUDA_PATH:-$CUDA_HOME}"
export PATH="$CUDA_HOME/bin:$PATH:$HPCC_PATH/htgpu_llvm/bin:$HPCC_PATH/bin"
export LD_LIBRARY_PATH="$HPCC_PATH/ompi/lib:$HPCC_PATH/lib64:$HPCC_PATH/lib:${LD_LIBRARY_PATH:-}"
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT="${HTCC_TOOLCHAIN_PROGRAM_TIMEOUT:-1200}"

export CUPY_INSTALL_USE_HPCC=1
export CUPY_USE_CUDA_PYTHON=0
export CUPY_NUM_BUILD_JOBS="${CUPY_NUM_BUILD_JOBS:-8}"
export CUPY_INSTALL_NO_RPATH=1

SDK_INC="$HPCC_PATH/include"
export CUPY_INCLUDE_PATH="$SDK_INC:$SDK_INC/common:$SDK_INC/hcr:$SDK_INC/hcblas:$SDK_INC/hcdnn:$SDK_INC/hcrand:$SDK_INC/hcsolver:$SDK_INC/hcsparse:$SDK_INC/hcfft:$SDK_INC/hccl:$SDK_INC/hctx:$SDK_INC/htsml:$SDK_INC/hckl:$SDK_INC/hclog:$SDK_INC/hcmpp:$SDK_INC/hpti:$SDK_INC/misc:$SDK_INC/htgdrcopy:$SDK_INC/htshmem:$SDK_INC/hctensor"
export CUPY_LIBRARY_PATH="$HPCC_PATH/lib64:$HPCC_PATH/lib"
export CXXFLAGS="-include climits -fpermissive"

# JIT 运行时头定位（core.pyx hpcc 分支）：cu-bridge include
export CUPY_HPCC_INCLUDE_PATH="${CUPY_HPCC_INCLUDE_PATH:-$CUDA_HOME/include}"

if [ -n "$CUPY_CLEAN" ]; then rm -rf build dist *.egg-info; fi
python setup.py bdist_wheel
echo "WHEEL_EXIT=$?"
ls -la dist/ 2>/dev/null