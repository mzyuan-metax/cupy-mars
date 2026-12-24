#!/usr/bin/env python
"""cupy-mars 性能基准：核心算子绝对值（真机 Mars GPU，SDK 同口径对照见
bench_sdk_baseline.c——hcBLAS/hcFFT 直接调用基线）。

测量项（固定 shape/dtype，warmup + 多次取中位）：
  - GEMM fp32/fp64/fp16（cupy.matmul → hcBLAS 路径）TFLOPS
  - 元素级 add 带宽（GB/s，2^24 元素）
  - FFT 1D/2D（cupy.fft → hcFFT 路径）相对吞吐
  - CSR matvec（cupyx.scipy.sparse → hcSPARSE 路径）
  - sort 2^22（thrust hc 移植路径）

运行（真机）：
  CUDA_VISIBLE_DEVICES=<free> LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib \
    ~/venv-cupy/bin/python mars/benchmarks/bench_cupy_ops.py [--repeat 5]
输出：stdout 表格（可重定向存档为原始数据）。
"""
import argparse
import time

import numpy as np
import cupy as cp


def bench(fn, repeat=5, warmup=2):
    for _ in range(warmup):
        fn()
    cp.cuda.Stream.null.synchronize()
    ts = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        cp.cuda.Stream.null.synchronize()
        ts.append(time.perf_counter() - t0)
    ts.sort()
    return ts[len(ts) // 2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repeat', type=int, default=5)
    args = ap.parse_args()
    R = args.repeat
    print(f'cupy {cp.__version__} / numpy {np.__version__}')
    name = cp.cuda.runtime.getDeviceProperties(0)['name']
    print('device:', name.decode() if isinstance(name, bytes) else name)
    print(f'{"op":<28}{"shape/dtype":<22}{"time(ms)":>12}{"metric":>18}')

    # ---- GEMM fp32 4096^3 (hcBLAS) ----
    n = 4096
    a = cp.random.random((n, n), dtype=cp.float32)
    b = cp.random.random((n, n), dtype=cp.float32)
    t = bench(lambda: a @ b, R)
    print(f'{"matmul fp32":<28}{f"{n}x{n}":<22}{t*1e3:>12.2f}'
          f'{2*n**3/t/1e12:>15.2f} TFLOPS')

    # ---- GEMM fp64 2048^3 ----
    n2 = 2048
    a64 = cp.random.random((n2, n2), dtype=cp.float64)
    b64 = cp.random.random((n2, n2), dtype=cp.float64)
    t = bench(lambda: a64 @ b64, R)
    print(f'{"matmul fp64":<28}{f"{n2}x{n2}":<22}{t*1e3:>12.2f}'
          f'{2*n2**3/t/1e12:>15.2f} TFLOPS')

    # ---- GEMM fp16 4096^3 ----
    # cupy.random 仅支持 float32/float64（上游约束）→ fp32 生成后 cast
    ah = cp.random.random((n, n), dtype=cp.float32).astype(cp.float16)
    bh = cp.random.random((n, n), dtype=cp.float32).astype(cp.float16)
    t = bench(lambda: ah @ bh, R)
    print(f'{"matmul fp16":<28}{f"{n}x{n}":<22}{t*1e3:>12.2f}'
          f'{2*n**3/t/1e12:>15.2f} TFLOPS')

    # ---- elementwise add bandwidth 2^24 ----
    m = 1 << 24
    x = cp.random.random(m, dtype=cp.float32)
    y = cp.random.random(m, dtype=cp.float32)
    z = cp.empty_like(x)
    t = bench(lambda: cp.add(x, y, out=z), R)
    gbps = 3 * m * 4 / t / 1e9
    print(f'{"add fp32":<28}{f"2^24":<22}{t*1e3:>12.2f}{gbps:>15.1f} GB/s')

    # ---- FFT 1D 2^20 complex64 (hcFFT) ----
    # cupy.random 仅支持 float32/float64 → 实部+虚部合成复数
    k = 1 << 20
    xf = (cp.random.random(k, dtype=cp.float32)
          + 1j * cp.random.random(k, dtype=cp.float32)).astype(cp.complex64)
    t = bench(lambda: cp.fft.fft(xf), R)
    print(f'{"fft 1d c64":<28}{f"2^20":<22}{t*1e3:>12.2f}'
          f'{5*k*np.log2(k)/t/1e9:>15.1f} GFLOPS')

    # ---- FFT 2D 1024x1024 complex64 ----
    x2 = (cp.random.random((1024, 1024), dtype=cp.float32)
          + 1j * cp.random.random((1024, 1024), dtype=cp.float32)
          ).astype(cp.complex64)
    t = bench(lambda: cp.fft.fft2(x2), R)
    kk = 1024 * 1024
    print(f'{"fft2 c64":<28}{f"1024x1024":<22}{t*1e3:>12.2f}'
          f'{5*kk*(np.log2(1024)*2)/t/1e9:>15.1f} GFLOPS')

    # ---- CSR matvec (hcSPARSE) ----
    try:
        import cupyx.scipy.sparse as sp
        rng = np.random.default_rng(1)
        rows_n, cols_n = 8192, 8192
        nnz = 1 << 20
        r = rng.integers(0, rows_n, nnz)
        c = rng.integers(0, cols_n, nnz)
        d = rng.standard_normal(nnz).astype(np.float32)
        msp = sp.csr_matrix((cp.asarray(d), (cp.asarray(r), cp.asarray(c))),
                            shape=(rows_n, cols_n))
        v = cp.random.random(cols_n, dtype=cp.float32)
        t = bench(lambda: msp.dot(v), R)
        print(f'{"csr matvec f32":<28}{f"8192^2 nnz=2^20":<22}{t*1e3:>12.2f}'
              f'{2*nnz/t/1e9:>15.1f} GOP/s')
    except Exception as e:
        print(f'{"csr matvec f32":<28}SKIPPED: {type(e).__name__}: {e}')

    # ---- sort 2^22 (thrust hc) ----
    xs = cp.random.random(1 << 22, dtype=cp.float32)
    t = bench(lambda: cp.sort(xs), R)
    print(f'{"sort f32":<28}{f"2^22":<22}{t*1e3:>12.2f}{"—":>18}')


if __name__ == '__main__':
    main()