# PERF —— 性能基准与优化台账（cupy-mars）

> 口径：**第一基线 = Mars SDK 自带算子库同 shape/dtype 直接调用**（hcBLAS/hcFFT，
> 绕过 CuPy 经 cu-bridge 映射的同一批库）；CuPy 侧为绝对值。测量纪律：钉卡
> （CUDA_VISIBLE_DEVICES=1，测前 ht-smi 确认空闲）+ warmup 2 + 5 次取中位 +
> SDK 基线复跑 2 次。原始数据：`benchmarks/results/`。
> **基线不是上限**——见 §4 优化空间评估。

## 1. 测量条件

- 真机 Mars GPU（GPU1 钉卡；GPU0 外部服务保留），共享机负载态（SDK 基线两次
  运行间波动 ~7%，已复跑取中位口径）。
- SDK 版本 3.10.2.6；编译器 htcc（bench_sdk_baseline.c 单 TU 直编）。
- CuPy：main 线 `venv-cupy`（numpy 2.5.5）/ 12.0 线 `venv-cupy12`（numpy 1.26.4）。
- 命令：
  ```bash
  # CuPy 绝对值
  CUDA_VISIBLE_DEVICES=1 python mars/benchmarks/bench_cupy_ops.py --repeat 5
  # SDK 同口径基线
  htcc mars/benchmarks/bench_sdk_baseline.c -o /tmp/bench_sdk_baseline \
       --hpcc-path=/opt/hpcc -I/opt/hpcc/include \
       -L/opt/hpcc/lib -lhcblas -lhcfft -lhcruntime -lm
  CUDA_VISIBLE_DEVICES=1 /tmp/bench_sdk_baseline 5
  ```

## 2. SDK 同口径基线（hcBLAS/hcFFT 直接调用，2 次运行）

| 项 | shape/dtype | run1 | run2 | 备注 |
|---|---|---|---|---|
| SGEMM | 4096³ fp32 | 29.00 TFLOPS (4.74ms) | 26.99 TFLOPS (5.09ms) | 列主序直调 |
| DGEMM | 2048³ fp64 | 27.06 TFLOPS (0.63ms) | 25.73 TFLOPS (0.67ms) | |
| FFT 1D C2C | 2^20 complex64 | 821.6 GFLOPS (0.13ms) | 808.8 GFLOPS (0.13ms) | 5NlogN 口径 |

## 3. CuPy 实测（绝对值；main 线 v14.3.0）

| 项 | shape/dtype | 中位时间 | 指标 | vs SDK 基线 |
|---|---|---|---|---|
| matmul | 4096³ fp32 | 4.80ms | 28.62 TFLOPS | **SDK 区间内**（26.99–29.00；桥接开销 ≈0–7%，运行间波动主导） |
| matmul | 2048³ fp64 | 0.65ms | 26.30 TFLOPS | 同上（25.73–27.06） |
| matmul | 4096³ fp16 | 0.73ms | 187.75 TFLOPS | 无同口径 SDK 直调项（hcBLASLt 路径；记绝对值） |
| add | 2^24 fp32 | 0.31ms | 649.5 GB/s | 无 SDK 对照（记绝对值） |
| fft 1d | 2^20 c64 | 0.16ms | 655.2 GFLOPS | SDK 直调 809–822 GFLOPS → CuPy FFT 路径 ~80%（plan/调度层开销，见 §4） |
| fft2 | 1024² c64 | 0.13ms | 813.5 GFLOPS | 无同口径 SDK 直调（记绝对值） |
| csr matvec | 8192² nnz=2^20 f32 | 0.14ms | 14.5 GOP/s | 无 SDK 直调对照（记绝对值） |
| sort | 2^22 fp32 | 1.45ms | — | SDK thrust hc 移植路径（thrust::hc::par_nosync） |

**12.0 线（v12.0.0）差异项**：matmul fp32 28.55 / fp64 26.45 / fp16 188.94 TFLOPS、
add 665.3 GB/s、fft 1d 733.5 / fft2 940.0 GFLOPS（FFT 快于 main 线——代际 plan 路径
差异，未深析）；**csr matvec 无数据**——COO→CSR 重复项触发 hcspCoo2CsrKernel ATU
trap（KI-CUPY-06），sort 因上下文失效级联无数据。

## 4. 优化空间评估（基线不是上限）

| 项 | 现状 | 评估 |
|---|---|---|
| GEMM fp32/fp64 | 已达 SDK 直调区间（~100%） | 桥接层为符号映射（编译期 #define + dlopen 前缀），无额外运行时开销；**无显著提升空间**——已贴 SDK 库上限 |
| GEMM fp16 | 187.75 TFLOPS（hcBLASLt 路径） | 距 X 系列 fp16 算力峰值仍有空间，但属 SDK 库内优化（hcBLASLt kernel 选型），非 CuPy 移植层可控 |
| FFT 1D | CuPy ~80% of SDK 直调 | 差距在 CuPy plan 创建/缓存与回调包装层；可评估 plan 缓存命中率与 batch 化——**候选优化项**（收益预估 <25%，优先级低） |
| 元素级/排序/稀疏 | 绝对值基线 | 无 SDK 同口径对照；如后续 hcRAND/hcSPARSE 直调基线建立后可补对照 |

**结论**：移植层（cu-bridge 映射 + SoftLink）未引入 measurable 性能损失；性能上限
由 SDK 库决定。本轮不启动深度优化（功能测试闭环优先）；FFT plan 层与 fp16 kernel
选型登记为后续候选。

## 5. 平台特性优化台账

| 优化项 | 依托平台特性 | 优化前 | 优化后 | 收益 | 回退条件 | 对应提交 |
|---|---|---|---|---|---|---|
| （本轮无——功能测试闭环；warp64 full_mask 适配属正确性而非性能项） | — | — | — | — | — | — |