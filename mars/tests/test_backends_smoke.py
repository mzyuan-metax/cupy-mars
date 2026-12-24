#!/usr/bin/env python
"""cupy-mars SoftLink hpcc 后端逐路冒烟（真机 GPU，功能测试 S1）。

验证移植路线的四条 SoftLink/编译期分支在运行时真实生效：
  B1 driver/runtime  → libsymbol_cu.so   （cu*/cuda* 命名 shim；设备属性/内存/流）
  B2 nvrtc           → libruntime_cu.so  （wnvrtc* 前缀；RawKernel JIT 编译执行）
  B3 cufft           → libhcfft.so       （hcfft* 前缀；FFT 数值冒烟）
  B4 cusparse        → libhcsparse.so    （hcsparse* 前缀；CSR matvec 数值冒烟）
外加：
  B5 优雅降级断言：cupy.cuda.cub.available / cupy.cuda.nccl.available 均为 False
     （hpcc 构建排除项，import 不得报错）
  B6 数值迷你冒烟（vs numpy 参考）：arith / sum / matmul / sort / fft / csr matvec

运行（真机）：
  CUDA_VISIBLE_DEVICES=<free> bash mars/tests/run_all.sh   # 推荐（含环境/排队）
  或独立：~/venv-cupy/bin/python mars/tests/test_backends_smoke.py --expect-version 14.3.0

仅依赖 numpy + cupy。退出码 0=全过 / 1=有失败。
"""
import argparse
import ctypes
import sys

import numpy as np

RESULTS = []


def check(name):
    def deco(fn):
        def wrapper():
            try:
                fn()
                RESULTS.append((name, True, ''))
                print(f'PASS  {name}')
            except Exception as e:
                import traceback
                tb = traceback.format_exc(limit=3)
                RESULTS.append((name, False, f'{type(e).__name__}: {e}'))
                print(f'FAIL  {name}: {type(e).__name__}: {e}')
                print(tb)
        wrapper.__name__ = fn.__name__
        return wrapper
    return deco


def loaded_libs():
    """当前进程已映射的共享库 basename 集合（/proc/self/maps）。"""
    names = set()
    with open('/proc/self/maps') as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 6 and parts[-1].startswith('/'):
                names.add(parts[-1].split('/')[-1])
    return names


def so_path(lib):
    for cand in (f'/opt/hpcc/lib/{lib}', f'/opt/hpcc/lib64/{lib}',
                 f'/opt/hpcc/lib64/{lib}'):
        import os
        if os.path.exists(cand):
            return cand
    return lib  # 交由动态 loader 按 LD_LIBRARY_PATH 解析


def sym_present(lib, names):
    """ctypes dlopen 后检查候选符号至少一个可解析。返回命中的符号名。"""
    cd = ctypes.CDLL(so_path(lib))
    for n in names:
        try:
            getattr(cd, n)
            return n
        except AttributeError:
            continue
    raise AssertionError(f'none of {names} resolved in {lib}')


import cupy as cp  # noqa: E402  （import 本身即 B1 路径冒烟：Cython 直绑层加载）


@check('B0 import+version+device')
def t_import():
    assert cp.__version__.startswith(EXPECT), \
        f'version mismatch: {cp.__version__} vs {EXPECT}'
    props = cp.cuda.runtime.getDeviceProperties(0)
    name = props['name']
    name = name.decode() if isinstance(name, bytes) else name
    assert name, 'device name empty'
    print(f'      cupy {cp.__version__} / device: {name}')


@check('B0b warpSize==64 (htcore 64-lane)')
def t_warpsize():
    ws = cp.cuda.runtime.getDeviceProperties(0)['warpSize']
    assert int(ws) == 64, f'warpSize={ws} != 64'


@check('B1 driver/runtime via libsymbol_cu (mem/stream/memcpy)')
def t_runtime_libsymbol():
    a = cp.arange(1024, dtype=cp.float32)
    b = cp.empty_like(a)
    cp.copyto(b, a)
    cp.cuda.Stream(null=True)
    assert np.array_equal(cp.asnumpy(b), np.arange(1024, dtype=np.float32))
    # 14.3 线 driver/runtime 经 SoftLink dlopen libsymbol_cu.so；
    # 12.0 线 runtime 为编译期链接（NEEDED libruntime_cu.so）——两形态均预期
    libs = loaded_libs()
    assert any(l.startswith('libsymbol_cu') or l.startswith('libruntime_cu')
               for l in libs), \
        f'neither libsymbol_cu nor libruntime_cu mapped: {sorted(libs)[:5]}'


@check('B2 nvrtc via libruntime_cu (wnvrtc JIT RawKernel)')
def t_nvrtc_libruntime():
    kern = cp.RawKernel(r'''
        extern "C" __global__ void addk(const float* a, const float* b,
                                        float* c, int n) {
            int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i < n) c[i] = a[i] + b[i];
        }''', 'addk')
    n = 2048
    a = cp.arange(n, dtype=cp.float32)
    b = a * 2
    c = cp.zeros_like(a)
    kern(((n + 255) // 256,), (256,), (a, b, c, np.int32(n)))
    cp.cuda.Stream.null.synchronize()
    assert np.allclose(cp.asnumpy(c), np.arange(n) * 3, rtol=1e-6)
    libs = loaded_libs()
    assert any(l.startswith('libruntime_cu') for l in libs), \
        f'libruntime_cu not mapped (wnvrtc branch not taken): {sorted(libs)[:5]}...'
    sym_present('libruntime_cu.so', ['wnvrtcCreateProgram', 'wnvrtcGetPTX'])


@check('B3 cufft via libhcfft (FFT numeric smoke)')
def t_cufft_libhcfft():
    # 实数 arange → 复数 FFT，与 numpy 参考对拍
    x = cp.arange(64, dtype=cp.float32).reshape(8, 8)
    y = cp.fft.fft2(x)
    ref = np.fft.fft2(np.arange(64).reshape(8, 8).astype(np.complex64))
    assert np.allclose(cp.asnumpy(y), ref, rtol=1e-4, atol=1e-4)
    assert 'libhcfft.so' in loaded_libs(), 'libhcfft not mapped (cufft hpcc branch not taken)'
    sym_present('libhcfft.so', ['hcfftPlan1d', 'hcfftMakePlanMany'])


@check('B4 cusparse via libhcsparse (CSR matvec numeric smoke)')
def t_cusparse_libhcsparse():
    try:
        import cupyx.scipy.sparse as sp
    except ImportError:
        from cupyx import sparse as sp  # 12.0 布局差异兜底
    rows = cp.array([0, 0, 1, 1, 2])
    cols = cp.array([0, 2, 1, 2, 0])
    data = cp.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=cp.float32)
    m = sp.csr_matrix((data, (rows, cols)), shape=(3, 3))
    v = cp.array([1.0, 1.0, 1.0], dtype=cp.float32)
    out = m.dot(v)
    ref_rows = np.array([0, 0, 1, 1, 2])
    ref_cols = np.array([0, 2, 1, 2, 0])
    ref_data = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float32)
    import numpy as _np
    try:
        from scipy.sparse import csr_matrix as _csr
        rm = _csr((ref_data, (ref_rows, ref_cols)), shape=(3, 3))
        ref = rm.dot(_np.array([1.0, 1.0, 1.0], dtype=_np.float32))
        have_scipy = True
    except ImportError:
        # 无 scipy 时手算 CSR matvec 参考
        ref = _np.array([3.0, 7.0, 5.0], dtype=_np.float32)
        have_scipy = False
    assert _np.allclose(cp.asnumpy(out), ref, rtol=1e-5), \
        f'csr matvec mismatch: {cp.asnumpy(out)} vs {ref}'
    assert 'libhcsparse.so' in loaded_libs(), \
        'libhcsparse not mapped (cusparse hpcc branch not taken)'
    sym_present('libhcsparse.so',
                ['hcsparseScsrmv', 'hcsparseZcsrmv', 'hcsparseXcsrmv',
                 'hcsparseCreate'])


@check('B5 graceful degradation (cub/nccl unavailable, import clean)')
def t_degradation():
    # cub 降级两形态：14.3 = 模块存在但 available=False（_UnavailableModule）；
    # 12.0 = pure-Python stub（cupy/cuda/cub.py，无 available 属性，
    #        get_build_version→None，消费者全走通用回退路径）
    cub = cp.cuda.cub
    if hasattr(cub, 'available'):
        assert cub.available is False, 'cub should be unavailable on hpcc'
    # nccl：特性排除后模块属性可能直接 AttributeError（优雅降级形态之一）
    try:
        avail = cp.cuda.nccl.available
        assert avail is False, 'nccl should be unavailable on hpcc'
    except AttributeError:
        pass  # 模块未构建——同为预期降级形态


@check('B6 mini parity vs numpy (arith/sum/matmul/sort)')
def t_mini_parity():
    rng = np.random.default_rng(0)
    a_np = rng.standard_normal((64, 64)).astype(np.float32)
    b_np = rng.standard_normal((64, 64)).astype(np.float32)
    a, b = cp.asarray(a_np), cp.asarray(b_np)
    assert np.allclose(cp.asnumpy(a + b * 2 - 1), a_np + b_np * 2 - 1, rtol=1e-5)
    assert np.allclose(cp.asnumpy(a.sum(axis=0)), a_np.sum(axis=0), rtol=1e-5)
    # matmul 严格对拍用 fp64（与 validate_numpy_parity 同口径 rtol=1e-10）；
    # fp32 GEMM 平台路径为 TF32 级精度（实测 512^3 max rel ~6.6e-3），
    # 功能冒烟用宽容差——见 mars/docs/KNOWN-ISSUES.md KI-CUPY-01
    a64 = a_np.astype(np.float64)
    b64 = b_np.astype(np.float64)
    assert np.allclose(cp.asnumpy(cp.asarray(a64) @ cp.asarray(b64)),
                       a64 @ b64, rtol=1e-10)
    assert np.allclose(cp.asnumpy(a @ b), a_np @ b_np, rtol=1e-2, atol=1e-3)
    x_np = rng.standard_normal(4096).astype(np.float32)
    x = cp.asarray(x_np)
    assert np.array_equal(cp.asnumpy(cp.sort(x)), np.sort(x_np))
    assert np.array_equal(cp.asnumpy(cp.argmax(x)), np.argmax(x_np))


def main():
    global EXPECT
    ap = argparse.ArgumentParser()
    ap.add_argument('--expect-version', default=None,
                    help='cupy 版本前缀断言（如 14.3.0 / 12.0.0）')
    args = ap.parse_args()
    EXPECT = args.expect_version or ''
    tests = [v for v in globals().values()
             if callable(v) and getattr(v, '__name__', '').startswith('t_')]
    for fn in tests:
        fn()
    n_pass = sum(1 for _, ok, _ in RESULTS if ok)
    n_fail = len(RESULTS) - n_pass
    print(f'\n==== BACKEND SMOKE RESULT: {n_pass} PASS / {n_fail} FAIL / '
          f'{len(RESULTS)} total ====')
    if n_fail:
        for name, ok, msg in RESULTS:
            if not ok:
                print(f'  FAIL {name}: {msg}')
    return 1 if n_fail else 0


if __name__ == '__main__':
    sys.exit(main())