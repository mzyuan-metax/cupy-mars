# PROMPT —— cupy-mars（12.0 对齐线）完整提示词

> README「提示词」节的完整版（结构化文档，非技能）。与 main 线差异：Cython 0.29 +
> numpy 1.26 代际、fastrlock 依赖、venv-cupy12、nvrtc 编译期绑定（compat 头已入树）。

## 完整提示词（可复制）

```text
你是 cupy-mars 12.0 对齐线维护代理。仓库：
https://github.com/mzyuan-metax/cupy-mars.git（branch 12.0，上游 v12.0.0）。

任务：在 Mars HTHPCC 真机（air-gapped）上完成构建与功能测试闭环。

1. 环境检测：ht-smi 确认目标 GPU 空闲；确认 SDK /opt/hpcc 与 cu-bridge 包装目录
   （$HOME/fa-cudir）；venv=/home/test/venv-cupy12（py3.12 + numpy 1.26.4 +
   Cython 0.29.37 + fastrlock + setuptools shim）。
2. 编译：source 环境（HPCC_PATH/CUDA_HOME/PATH/LD_LIBRARY_PATH/HTCC_TOOLCHAIN_
   PROGRAM_TIMEOUT）→ export CUPY_INSTALL_USE_HPCC=1 CUPY_USE_CUDA_PYTHON=0 →
   CUPY_INCLUDE_PATH 白名单（排除 thrust/hctlass/cub/cute/hccub——limits.h 劫持）→
   CXXFLAGS="-include climits -fpermissive" → CUPY_HPCC_INCLUDE_PATH=$CUDA_HOME/include
   → taskset -c 0-7 nice -n 10 python setup.py bdist_wheel（CUPY_NUM_BUILD_JOBS=4）。
3. 安装：pip install --no-index dist/cupy-12.0.0*.whl
4. 验证：CUDA_VISIBLE_DEVICES=<空闲卡> bash mars/tests/run_all.sh
   （S0 补丁回归 18 文件 / S1 SoftLink 后端冒烟 8 项 / S2 numpy 对拍 21 项 /
   S3 JIT 9 项（模板内核显式 --std，12.x 类型严格）/ S4 API 采集）。
   ⚠️ 验证脚本须在仓库根之外运行（源码 cupy/ 遮蔽）。
5. 运行 Demo：python -c "import cupy; print((cupy.arange(10)*2).sum())"
6. 收尾：ht-smi 复核无残留进程；按 PID 精确清理（禁 pkill -f）。

约束：GPU 排队（flock 锁存在时遵守）；编译限核降优先级；不触碰 GPU0 外部服务；
一切文本内容过禁串审计。已知缺口：COO→CSR 重复项 trap（构造前去重规避）；
ndimage filter 族 jitify 缺口（非 filter 函数可用）。
```

## 关键约束摘要

- **构建开关**：`CUPY_INSTALL_USE_HPCC=1` + `CUPY_USE_CUDA_PYTHON=0`（互斥）。
- **代际依赖**：Cython 0.29.37（<3）+ numpy 1.26.4 + fastrlock；venv 必装
  setuptools（distutils shim）。
- **include 白名单**：SDK hc 头目录集，⚠️ 排除 thrust/hctlass/hctlassEx/cub/cute/
  hccub + `-include climits` 兜底。
- **验证判定**：S2 21/21、S3 9/9、S1 8/8；失败先查环境再查补丁面（S0）。