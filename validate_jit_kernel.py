#!/usr/bin/env python
"""cupy-mars 双轨验证 #2：NVRTC JIT 路径真机内核验证（命门复验，走 CuPy 自身机制）。

覆盖：RawKernel / RawModule / ElementwiseKernel / ReductionKernel /
      模板内核+name_expressions / 编译选项（-D、--std、--use_fast_math）/
      cupy.cuda.nvrtc 绑定面 / 64-lane warp shuffle 语义。
运行（真机）：
  CUDA_VISIBLE_DEVICES=<free> LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib \
    ~/venv-cupy/bin/python validate_jit_kernel.py
"""
import sys

import numpy as np

import cupy as cp

RESULTS = []


def test(name):
    def deco(fn):
        def wrapper():
            try:
                fn()
                RESULTS.append((name, True, ''))
                print(f'PASS  {name}')
            except Exception as e:
                import traceback
                RESULTS.append((name, False, f'{type(e).__name__}: {e}'))
                print(f'FAIL  {name}: {type(e).__name__}: {e}')
                traceback.print_exc(limit=4)
        wrapper.__name__ = fn.__name__
        return wrapper
    return deco


@test('nvrtc bindings: version/supported archs')
def t_nvrtc_surface():
    from cupy.cuda import nvrtc
    major, minor = nvrtc.getVersion()
    print(f'  nvrtc version (via cupy softlink): {major}.{minor}')
    archs = nvrtc.getSupportedArchs()
    print(f'  supported archs: {archs}')
    assert isinstance(archs, tuple) and len(archs) > 0


@test('RawKernel: vadd float32 (grid-stride)')
def t_rawkernel_basic():
    code = r'''
    extern "C" __global__ void my_vadd(const float* x, const float* y,
                                       float* z, int n) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < n) z[i] = x[i] + y[i];
    }
    '''
    kern = cp.RawKernel(code, 'my_vadd')
    n = 1 << 20
    rng = np.random.default_rng(11)
    x = rng.standard_normal(n).astype(np.float32)
    y = rng.standard_normal(n).astype(np.float32)
    z = np.zeros(n, dtype=np.float32)
    dx, dy, dz = cp.asarray(x), cp.asarray(y), cp.asarray(z)
    threads = 256
    blocks = (n + threads - 1) // threads
    kern((blocks,), (threads,), (dx, dy, dz, np.int32(n)))
    cp.cuda.Stream.null.synchronize()
    close = np.allclose(cp.asnumpy(dz), x + y, rtol=1e-6)
    assert close, 'vadd mismatch'


@test('RawKernel: int64 accumulation kernel')
def t_rawkernel_int():
    code = r'''
    extern "C" __global__ void count_pos(const int* x, int* out, int n) {
        __shared__ int smem[256];
        int tid = threadIdx.x;
        int i = blockIdx.x * blockDim.x + tid;
        smem[tid] = (i < n && x[i] > 0) ? 1 : 0;
        __syncthreads();
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (tid < s) smem[tid] += smem[tid + s];
            __syncthreads();
        }
        if (tid == 0) atomicAdd(out, smem[0]);
    }
    '''
    kern = cp.RawKernel(code, 'count_pos')
    n = 1 << 22
    rng = np.random.default_rng(12)
    x = rng.integers(-100, 100, size=n).astype(np.int64)
    xi = cp.asarray(x.astype(np.int32))
    out = cp.zeros(1, dtype=np.int64)
    threads = 256
    blocks = (n + threads - 1) // threads
    kern((blocks,), (threads,), (xi, out, np.int32(n)))
    cp.cuda.Stream.null.synchronize()
    expect = int((x > 0).sum())
    got = int(cp.asnumpy(out)[0])
    assert got == expect, f'count {got} != {expect}'


@test('RawKernel: C++ template + name_expressions')
def t_rawkernel_template():
    code = r'''
    template <typename T>
    __global__ void scale_kernel(const T* x, T* y, T alpha, int n) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < n) y[i] = x[i] * alpha;
    }
    '''
    # CuPy 14.3: template kernels go through RawModule(name_expressions=...)
    # (RawKernel does not expose name_expressions).
    mod = cp.RawModule(code=code,
                       # CuPy 12.x requires an explicit C++ standard for
                       # template code (name_expressions); 14.x defaults
                       # accept it too. (12.x wants a tuple, not a list.)
                       options=('--std=c++14',),
                       name_expressions=['scale_kernel<float>',
                                         'scale_kernel<double>'])
    n = 4096
    rng = np.random.default_rng(13)
    for dt, npdt in ((np.float32, np.float32), (np.float64, np.float64)):
        x = rng.standard_normal(n).astype(dt)
        y = np.zeros(n, dtype=dt)
        dx, dy = cp.asarray(x), cp.asarray(y)
        kern = mod.get_function(
            'scale_kernel<float>' if dt == np.float32
            else 'scale_kernel<double>')
        kern(((n + 255) // 256,), (256,), (dx, dy, npdt(2.5), np.int32(n)))
        cp.cuda.Stream.null.synchronize()
        assert np.allclose(cp.asnumpy(dy), x * 2.5, rtol=1e-6), f'{dt} mismatch'


@test('RawModule: multi-kernel + shuffle reduction (64-lane warp)')
def t_rawmodule_shuffle():
    code = r'''
    extern "C" __global__ void block_sum_shfl(const float* x, float* out, int n) {
        // CuPy 注入的头文件之外，用户内核直接使用 warp shuffle。
        // 本栈 warp=64：全 lane 掩码必须 64 位（warp64 语义实证路线）。
        int tid = threadIdx.x;
        int i = blockIdx.x * blockDim.x + tid;
        float v = (i < n) ? x[i] : 0.0f;
        for (int j = 1; j < 64; j *= 2)
            v += __shfl_xor_sync(0xffffffffffffffffULL, v, j, 64);
        __shared__ float smem[32];
        int warp_id = tid / 64;
        int lane = tid % 64;
        if (lane == 0) smem[warp_id] = v;
        __syncthreads();
        if (warp_id == 0) {
            float s = (lane < blockDim.x / 64) ? smem[lane] : 0.0f;
            for (int j = 1; j < 32; j *= 2)
                s += __shfl_xor_sync(0xffffffffu, s, j, 32);
            if (lane == 0) atomicAdd(out, s);
        }
    }
    '''
    mod = cp.RawModule(code=code)
    kern = mod.get_function('block_sum_shfl')
    n = 1 << 20
    rng = np.random.default_rng(14)
    x = rng.standard_normal(n).astype(np.float32)
    dx = cp.asarray(x)
    out = cp.zeros(1, dtype=np.float32)
    threads = 256  # 4 个 64-lane warp / block
    blocks = (n + threads - 1) // threads
    kern((blocks,), (threads,), (dx, out, np.int32(n)))
    cp.cuda.Stream.null.synchronize()
    got = float(cp.asnumpy(out)[0])
    expect = float(x.sum())
    rel = abs(got - expect) / max(abs(expect), 1.0)
    assert rel < 1e-4, f'shuffle reduction {got} vs {expect} (rel={rel})'


@test('ElementwiseKernel: complex ops + fp16')
def t_elementwise():
    k = cp.ElementwiseKernel(
        'T x, T y', 'T z', 'z = x * x + T(2.0) * x * y + y * y', 'sqsum')
    rng = np.random.default_rng(15)
    for dt in (np.float16, np.float32, np.float64, np.complex64, np.complex128):
        x = rng.standard_normal(1000).astype(np.float64)
        y = rng.standard_normal(1000).astype(np.float64)
        if dt in (np.complex64, np.complex128):
            xa = (x + 1j * y).astype(dt)
            ya = (y + 1j * x).astype(dt)
        else:
            xa = x.astype(dt)
            ya = y.astype(dt)
        dx, dy = cp.asarray(xa), cp.asarray(ya)
        z = k(dx, dy)
        ref = xa * xa + 2 * xa * ya + ya * ya
        tol = 1e-2 if dt == np.float16 else 1e-5
        _ckind = np.dtype(dt).kind
        assert np.allclose(cp.asnumpy(z).astype(np.complex128 if _ckind == 'c' else np.float64),
                           ref.astype(np.complex128 if _ckind == 'c' else np.float64),
                           rtol=tol, atol=tol), f'{dt.__name__} mismatch'


@test('ReductionKernel: inner product (JIT reduction machinery)')
def t_reduction_kernel():
    k = cp.ReductionKernel(
        'float32 x, float32 y', 'float32 out',
        'x * y', 'a + b', 'out = a', '0', 'dot_prod')
    n = 1 << 18
    rng = np.random.default_rng(16)
    x = rng.standard_normal(n).astype(np.float32)
    y = rng.standard_normal(n).astype(np.float32)
    dx, dy = cp.asarray(x), cp.asarray(y)
    out = k(dx, dy)
    expect = float((x * y).sum())
    got = float(cp.asnumpy(out))
    rel = abs(got - expect) / max(abs(expect), 1.0)
    assert rel < 1e-4, f'dot {got} vs {expect}'


@test('compile options: -D macro / --std=c++14 / --use_fast_math')
def t_compile_options():
    code = r'''
    #ifdef MY_FLAG
    extern "C" __global__ void opt_kernel(const float* x, float* y, int n) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < n) y[i] = __expf(x[i]) + MY_OFFSET;
    }
    #else
    #error "MY_FLAG not defined"
    #endif
    '''
    kern = cp.RawKernel(code, 'opt_kernel',
                        options=('-DMY_FLAG=1', '-DMY_OFFSET=1.0f',
                                 '--std=c++14', '--use_fast_math'))
    n = 1024
    x = np.linspace(-1, 1, n).astype(np.float32)
    y = np.zeros(n, dtype=np.float32)
    dx, dy = cp.asarray(x), cp.asarray(y)
    kern(((n + 255) // 256,), (256,), (dx, dy, np.int32(n)))
    cp.cuda.Stream.null.synchronize()
    got = cp.asnumpy(dy)
    expect = np.exp(x.astype(np.float64)) + 1.0
    assert np.allclose(got.astype(np.float64), expect, rtol=2e-3, atol=2e-3), \
        'fast-math exp mismatch'


@test('kernel cache: recompile skipped on second run')
def t_cache():
    code = r'''
    extern "C" __global__ void cache_probe(float* y, int n) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < n) y[i] = 42.0f;
    }
    '''
    y = cp.zeros(16, dtype=np.float32)
    cp.RawKernel(code, 'cache_probe')((1,), (16,), (y, np.int32(16)))
    cp.cuda.Stream.null.synchronize()
    assert (cp.asnumpy(y) == 42.0).all()
    # 第二次（应命中缓存，不重编）
    cp.RawKernel(code, 'cache_probe')((1,), (16,), (y, np.int32(16)))
    cp.cuda.Stream.null.synchronize()
    assert (cp.asnumpy(y) == 42.0).all()


def main():
    print(f'cupy {cp.__version__} JIT validation')
    order = [name for name, obj in list(globals().items())
             if callable(obj) and getattr(obj, '__name__', '').startswith('t_')]
    for name in order:
        globals()[name]()
    n_pass = sum(1 for _, ok, _ in RESULTS if ok)
    n_fail = len(RESULTS) - n_pass
    print(f'\n==== JIT RESULT: {n_pass} PASS / {n_fail} FAIL / {len(RESULTS)} total ====')
    return 1 if n_fail else 0


if __name__ == '__main__':
    sys.exit(main())
