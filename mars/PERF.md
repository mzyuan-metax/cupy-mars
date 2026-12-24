# PERF —— 性能基准与优化台账（cupy-mars 12.0 对齐线）

> 口径：**第一基线 = Mars SDK 自带算子库同 shape/dtype 直接调用**（hcBLAS/hcFFT，
> 绕过 CuPy）；CuPy 侧为绝对值。测量纪律：钉卡（CUDA_VISIBLE_DEVICES=1，测前
> ht-smi 确认空闲）+ warmup 2 + 5 次取中位 + SDK 基线复跑 2 次。原始数据：
> `benchmarks/results/`。**基线不是上限**——见 §3。
> 与 main 线（v14.3.0）共用基准脚本与 SDK 基线程序；main 线数据见 main 分支
> `mars/PERF.md`。

## 1. 测量条件

- 真机 Mars GPU（GPU1 钉卡；GPU0 外部服务保留），共享机负载态（SDK 基线两次运行
  间波动 ~7%，复跑取中位口径）。
- SDK 3.10.2.6；htcc 直编 bench_sdk_baseline.c。
- CuPy 12.0 线：`venv-cupy12`（numpy 1.26.4）。
- 命令：
  ```bash
  CUDA_VISIBLE_DEVICES=1 python mars/benchmarks/bench_cupy_ops.py --repeat 5
  htcc mars/benchmarks/bench_sdk_baseline.c -o /tmp/bench_sdk_baseline \
       --hpcc-path=/opt/hpcc -I/opt/hpcc/include \
       -L/opt/hpcc/lib -lhcblas -lhcfft -lhcruntime -lm
  CUDA_VISIBLE_DEVICES=1 /tmp/bench_sdk_baseline 5
  ```

## 2. 实测数据（2026-12-25）

### SDK 同口径基线（双线共用，2 次运行）

| 项 | shape/dtype | run1 | run2 |
|---|---|---|---|
| SGEMM | 4096³ fp32 | 29.00 TFLOPS (4.74ms) | 26.99 TFLOPS (5.09ms) |
| DGEMM | 2048³ fp64 | 27.06 TFLOPS (0.63ms) | 25.73 TFLOPS (0.67ms) |
| FFT 1D C2C | 2^20 complex64 | 821.6 GFLOPS (0.13ms) | 808.8 GFLOPS (0.13ms) |

### CuPy 12.0 线（绝对值）

| 项 | shape/dtype | 中位时间 | 指标 | vs SDK 基线 |
|---|---|---|---|---|
| matmul | 4096³ fp32 | 4.81ms | 28.55 TFLOPS | **SDK 区间内**（26.99–29.00；桥接开销 ≈0–7%） |
| matmul | 2048³ fp64 | 0.65ms | 26.45 TFLOPS | 同上（25.73–27.06） |
| matmul | 4096³ fp16 | 0.73ms | 188.94 TFLOPS | 无同口径 SDK 直调项（记绝对值） |
| add | 2^24 fp32 | 0.30ms | 665.3 GB/s | 无 SDK 对照（记绝对值） |
| fft 1d | 2^20 c64 | 0.14ms | 733.5 GFLOPS | SDK 直调 809–822 → ~90%（plan/调度层开销） |
| fft2 | 1024² c64 | 0.11ms | 940.0 GFLOPS | 无同口径 SDK 直调（记绝对值；快于 main 线 813——代际 plan 路径差异，未深析） |
| csr matvec | 8192² nnz=2^20 f32 | — | — | **无数据**：COO→CSR 重复项 hcspCoo2CsrKernel ATU trap（KI-CUPY-06）；去重后路径正常（S1 B4 数值实证） |
| sort | 2^22 fp32 | — | — | 无数据：trap 后上下文失效级联（同上；S2 对拍 sort 全绿——功能正常，仅本基准无数据） |

## 3. 优化空间评估（基线不是上限）

| 项 | 现状 | 评估 |
|---|---|---|
| GEMM fp32/fp64 | 已达 SDK 直调区间 | 桥接层为符号映射，无额外运行时开销；无显著提升空间 |
| GEMM fp16 | 188.94 TFLOPS | SDK 库内优化空间（hcBLASLt kernel 选型），非移植层可控 |
| FFT | ~90% of SDK 直调（优于 main 线 ~80%） | plan 缓存/批化候选优化（收益 <10–20%，优先级低） |

**结论**：移植层未引入 measurable 性能损失；12.0 与 main 线 GEMM 同口径持平，
FFT 路径 12.0 略优（代际差异）。本轮不启动深度优化（功能测试闭环优先）。

## 4. 平台特性优化台账

| 优化项 | 依托平台特性 | 优化前 | 优化后 | 收益 | 回退条件 | 对应提交 |
|---|---|---|---|---|---|---|
| （本轮无——功能测试闭环） | — | — | — | — | — | — |