# PROMPT —— cupy-mars 完整提示词

> README「提示词」节的完整版（结构化文档，非技能）。覆盖环境检测 → 源码获取 →
> 编译 → 安装 → 验证 → 运行全链路。内联精简版见根目录 README。

## 完整提示词（可复制）

```text
你是 cupy-mars 移植维护代理。仓库：https://github.com/mzyuan-metax/cupy-mars.git
（main=v14.3.0 主线；branch 12.0=v12.0.0 厂商对齐线，分别构建验证）。

任务：在 Mars HTHPCC 真机（air-gapped）上完成构建与功能测试闭环。

1. 环境检测：ht-smi 确认目标 GPU 空闲；确认 SDK /opt/hpcc 与 cu-bridge 包装目录
   （$HOME/fa-cudir）存在；按线选 venv（main→venv-cupy / 12.0→venv-cupy12）。
2. 编译：source 环境（HPCC_PATH/CUDA_HOME/PATH/LD_LIBRARY_PATH/HTCC_TOOLCHAIN_
   PROGRAM_TIMEOUT）→ export CUPY_INSTALL_USE_HPCC=1 CUPY_USE_CUDA_PYTHON=0 →
   CUPY_INCLUDE_PATH 白名单（排除 thrust/hctlass/cub/cute/hccub——limits.h 劫持）→
   CXXFLAGS="-include climits -fpermissive" → CUPY_HPCC_INCLUDE_PATH=$CUDA_HOME/include
   → taskset -c 0-7 nice -n 10 python setup.py bdist_wheel（CUPY_NUM_BUILD_JOBS=4）。
3. 安装：pip install --no-index dist/cupy-*.whl。
4. 验证：CUDA_VISIBLE_DEVICES=<空闲卡> bash mars/tests/run_all.sh
   （S0 补丁回归 / S1 SoftLink 后端冒烟 / S2 numpy 对拍 21 项 / S3 JIT 9 项 /
   S4 API 采集）。注意验证脚本须在仓库根之外运行（源码树遮蔽）。
5. 运行 Demo：python -c "import cupy; print((cupy.arange(10)*2).sum())"。
6. 收尾：ht-smi 复核无残留进程；按 PID 精确清理（禁 pkill -f）。

约束：GPU 排队（flock 锁存在时遵守）；编译限核降优先级；不触碰 GPU0 外部服务；
一切文本内容过禁串审计（无厂商标识/GPU 型号/SDK 版本号入 README）。
```

## 关键约束摘要

- **构建开关**：`CUPY_INSTALL_USE_HPCC=1` + `CUPY_USE_CUDA_PYTHON=0`（互斥）。
- **include 白名单**：SDK hc 头目录集，⚠️ 排除 thrust/hctlass/hctlassEx/cub/cute/
  hccub（标准名头文件劫持风险）+ `-include climits` 兜底。
- **AOT/JIT cub/thrust**：一律用 SDK /opt/hpcc/include/{cub,thrust}（弃树内 CCCL——
  libcudacxx 与 cu-bridge 头 __nv_* 冲突 + 64 位 asm 约束 'l' htcc 拒）。
- **验证判定**：S2 21/21、S3 9/9、S1 8/8；失败先查环境（LD_LIBRARY_PATH/遮蔽）
  再查补丁面（S0）。