#!/usr/bin/env python
"""cupy-mars 双轨验证 #1：cupy vs numpy API 对拍（核心门禁）。

运行（真机）：
  CUDA_VISIBLE_DEVICES=<free> LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib \
    ~/venv-cupy/bin/python validate_numpy_parity.py
仅依赖 numpy + cupy（无需 pytest）。
"""
import sys
import traceback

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
                tb = traceback.format_exc(limit=3)
                RESULTS.append((name, False, f'{type(e).__name__}: {e}'))
                print(f'FAIL  {name}: {type(e).__name__}: {e}')
                print(tb)
        wrapper.fn = fn
        wrapper.__name__ = fn.__name__
        return wrapper
    return deco


def close(a, b, rtol=1e-5, atol=1e-6):
    a = np.asarray(a)
    b = np.asarray(b)
    if a.shape != b.shape:
        raise AssertionError(f'shape {a.shape} != {b.shape}')
    if a.dtype.kind in 'fc':
        if not np.allclose(a.astype(np.float64), b.astype(np.float64),
                           rtol=rtol, atol=atol, equal_nan=True):
            d = np.abs(a.astype(np.float64) - b.astype(np.float64))
            raise AssertionError(f'max|diff|={np.nanmax(d):.3e}')
    else:
        if not np.array_equal(a, b):
            raise AssertionError(f'value mismatch, diff count={int((a != b).sum())}')


# ---------------------------------------------------------------- basics
@test('ndarray: creation/arange/linspace/zeros/ones')
def t_creation():
    close(cp.asnumpy(cp.arange(10)), np.arange(10))
    close(cp.asnumpy(cp.linspace(0, 1, 5)), np.linspace(0, 1, 5), rtol=1e-6)
    close(cp.asnumpy(cp.zeros((3, 4))), np.zeros((3, 4)))
    close(cp.asnumpy(cp.ones((2, 3, 4), dtype=np.float32)),
          np.ones((2, 3, 4), dtype=np.float32))
    close(cp.asnumpy(cp.array([[1, 2], [3, 4]])), np.array([[1, 2], [3, 4]]))


@test('ndarray: astype/view/copy')
def t_astype():
    a = cp.arange(12, dtype=np.float32).reshape(3, 4)
    close(cp.asnumpy(a.astype(np.float64)),
          np.arange(12, dtype=np.float64).reshape(3, 4))
    close(cp.asnumpy(a.astype(np.int32)), np.arange(12).reshape(3, 4))
    b = a.copy()
    b[0, 0] = 99.0
    close(cp.asnumpy(a[0, 0]), 0.0)  # copy independence
    close(cp.asnumpy(b[0, 0]), 99.0)


@test('ndarray: reshape/transpose/slicing')
def t_shape_ops():
    a = cp.arange(24).reshape(2, 3, 4)
    close(cp.asnumpy(a.transpose(1, 0, 2)), np.arange(24).reshape(2, 3, 4).transpose(1, 0, 2))
    close(cp.asnumpy(a.reshape(4, 6)), np.arange(24).reshape(4, 6))
    close(cp.asnumpy(a[:, 1, ::2]), np.arange(24).reshape(2, 3, 4)[:, 1, ::2])
    close(cp.asnumpy(a.T), np.arange(24).reshape(2, 3, 4).T)


@test('ndarray: arithmetic/comparison/boolean-logic')
def t_arith():
    x = cp.asarray(np.array([1.5, -2.5, 3.0, 0.0], dtype=np.float64))
    y = cp.asarray(np.array([0.5, 2.0, -1.0, 4.0], dtype=np.float64))
    close(cp.asnumpy(x + y), np.array([1.5, -2.5, 3.0, 0.0]) + np.array([0.5, 2.0, -1.0, 4.0]))
    close(cp.asnumpy(x * y), np.array([1.5, -2.5, 3.0, 0.0]) * np.array([0.5, 2.0, -1.0, 4.0]))
    close(cp.asnumpy(x / y), np.array([1.5, -2.5, 3.0, 0.0]) / np.array([0.5, 2.0, -1.0, 4.0]))
    close(cp.asnumpy(x ** 2), np.array([1.5, -2.5, 3.0, 0.0]) ** 2)
    close(cp.asnumpy(x > y), np.array([1.5, -2.5, 3.0, 0.0]) > np.array([0.5, 2.0, -1.0, 4.0]))
    close(cp.asnumpy((x > 0) & (y < 3)),
          (np.array([1.5, -2.5, 3.0, 0.0]) > 0) & (np.array([0.5, 2.0, -1.0, 4.0]) < 3))
    close(cp.asnumpy(cp.where(x > 0, x, y)),
          np.where(np.array([1.5, -2.5, 3.0, 0.0]) > 0,
                   np.array([1.5, -2.5, 3.0, 0.0]), np.array([0.5, 2.0, -1.0, 4.0])))


@test('ndarray: indexing (basic/fancy/boolean)')
def t_indexing():
    a = cp.arange(20).reshape(4, 5)
    ref = np.arange(20).reshape(4, 5)
    close(cp.asnumpy(a[1:3, 2:4]), ref[1:3, 2:4])
    close(cp.asnumpy(a[[0, 2], [1, 3]]), ref[[0, 2], [1, 3]])
    close(cp.asnumpy(a[a > 10]), ref[ref > 10])
    b = cp.zeros((4, 5))
    b[a > 10] = 1.0
    rb = np.zeros((4, 5))
    rb[ref > 10] = 1.0
    close(cp.asnumpy(b), rb)


@test('ndarray: concatenate/stack/split')
def t_concat():
    a = cp.arange(6).reshape(2, 3)
    b = cp.arange(6, 12).reshape(2, 3)
    ra, rb = np.arange(6).reshape(2, 3), np.arange(6, 12).reshape(2, 3)
    close(cp.asnumpy(cp.concatenate([a, b], axis=0)), np.concatenate([ra, rb], axis=0))
    close(cp.asnumpy(cp.stack([a, b], axis=0)), np.stack([ra, rb], axis=0))
    close(cp.asnumpy(cp.split(a, 3, axis=1)[1]), np.split(ra, 3, axis=1)[1])


# ---------------------------------------------------------------- dtypes
DTYPES = [np.float16, np.float32, np.float64,
          np.int8, np.int16, np.int32, np.int64,
          np.uint8, np.bool_]


@test('dtypes: basic ops + sum per dtype ' + ','.join(d.__name__ for d in DTYPES))
def t_dtypes():
    for dt in DTYPES:
        a = cp.asarray(np.array([1, 2, 3, 4], dtype=dt))
        r = np.array([1, 2, 3, 4], dtype=dt)
        close(cp.asnumpy(a * 2), r * 2)
        close(cp.asnumpy(a.sum()), r.sum())
        close(cp.asnumpy(a.astype(np.float64)), r.astype(np.float64))


# bfloat16: CuPy 14.3 exposes bfloat16 via the optional ml_dtypes package
# (not installed offline); skipped here, recorded in COVERAGE.md.


@test('dtypes: complex64/complex128 ops')
def t_complex():
    for dt in (np.complex64, np.complex128):
        a = cp.asarray(np.array([1 + 2j, -3 + 4j], dtype=dt))
        r = np.array([1 + 2j, -3 + 4j], dtype=dt)
        ar = cp.asarray(r)  # cupy refuses implicit numpy conversion (upstream design)
        close(cp.asnumpy(a * ar), r * r, rtol=1e-5, atol=1e-6)
        close(cp.asnumpy(a.real), r.real)
        close(cp.asnumpy(cp.abs(a)), np.abs(r))


# ---------------------------------------------------------------- ufuncs
UFUNCS = ['sin', 'cos', 'tan', 'exp', 'log', 'log2', 'log10', 'sqrt',
          'absolute', 'negative', 'sign', 'ceil', 'floor', 'trunc',
          'arcsin', 'arccos', 'arctan', 'sinh', 'cosh', 'tanh',
          'exp2', 'isnan', 'isinf', 'isfinite', 'rint', 'floor_divide',
          'maximum', 'minimum', 'power', 'mod', 'gcd', 'left_shift']


@test('ufuncs: ' + ','.join(UFUNCS))
def t_ufuncs():
    x = np.asarray(np.linspace(-2.0, 2.0, 37), dtype=np.float64)
    y = np.asarray(np.linspace(0.5, 3.0, 37), dtype=np.float64)
    for name in UFUNCS:
        cu = getattr(cp, name)
        nu = getattr(np, name)
        try:
            if name in ('maximum', 'minimum', 'power', 'mod', 'floor_divide'):
                ca = cp.asnumpy(cu(cp.asarray(x), cp.asarray(y)))
                ra = nu(x, y)
            elif name in ('isnan', 'isinf', 'isfinite'):
                ca = cp.asnumpy(cu(cp.asarray(x)))
                ra = nu(x)
            elif name in ('gcd', 'left_shift'):
                xi = np.abs(x * 10).astype(np.int64)
                yi = np.abs(y * 10).astype(np.int64)
                if name == 'left_shift':
                    yi = yi % 64  # shift widths must be < 64 for int64
                ca = cp.asnumpy(cu(cp.asarray(xi), cp.asarray(yi)))
                ra = nu(xi, yi)
            else:
                ca = cp.asnumpy(cu(cp.asarray(x)))
                ra = nu(x)
            close(ca, ra, rtol=1e-5, atol=1e-6)
        except AssertionError:
            raise
        except Exception as e:
            raise AssertionError(f'ufunc {name}: {type(e).__name__}: {e}')


@test('ufuncs: special values (inf/nan/denormal)')
def t_special():
    x = np.asarray([np.inf, -np.inf, np.nan, 0.0, -0.0, 1e-300, 1e300],
                   dtype=np.float64)
    for name in ('exp', 'log', 'sqrt', 'sin', 'absolute'):
        cu = getattr(cp, name)
        nu = getattr(np, name)
        ca = cp.asnumpy(cu(cp.asarray(x)))
        ra = nu(x)
        if not (np.array_equal(np.isnan(ca), np.isnan(ra))
                and np.array_equal(np.isinf(ca), np.isinf(ra))):
            raise AssertionError(f'{name}: special-value mismatch {ca} vs {ra}')
        finite = np.isfinite(ca) & np.isfinite(ra)
        if finite.any() and not np.allclose(ca[finite], ra[finite]):
            raise AssertionError(f'{name}: finite mismatch')


# ---------------------------------------------------------------- reductions
@test('reductions: sum/prod/min/max/argmin/any/all/mean/std/var (axes)')
def t_reduce():
    a = np.asarray(np.random.default_rng(42).standard_normal((6, 8, 10)),
                   dtype=np.float64)
    ca = cp.asarray(a)
    for axis in (None, 0, 1, 2, (0, 2), (1, 2)):
        close(cp.asnumpy(ca.sum(axis=axis)), a.sum(axis=axis), rtol=1e-10)
        close(cp.asnumpy(ca.mean(axis=axis)), a.mean(axis=axis), rtol=1e-10)
        close(cp.asnumpy(ca.std(axis=axis)), a.std(axis=axis), rtol=1e-8)
        close(cp.asnumpy(ca.var(axis=axis)), a.var(axis=axis), rtol=1e-8)
        close(cp.asnumpy(ca.min(axis=axis)), a.min(axis=axis))
        close(cp.asnumpy(ca.max(axis=axis)), a.max(axis=axis))
    close(cp.asnumpy(ca.prod(axis=0)), a.prod(axis=0), rtol=1e-8)
    close(cp.asnumpy(ca.any(axis=1)), a.any(axis=1))
    close(cp.asnumpy(ca.all(axis=1)), a.all(axis=1))
    close(cp.asnumpy(ca.argmin(axis=1)), a.argmin(axis=1))
    close(cp.asnumpy(ca.argmax(axis=1)), a.argmax(axis=1))
    # 大数组（多 block 归约路径，warp64 shuffle 深水区）
    big = np.asarray(np.random.default_rng(7).standard_normal(1 << 22))
    close(cp.asnumpy(cp.asarray(big).sum()), big.sum(), rtol=1e-8)
    close(cp.asnumpy(cp.asarray(big).mean()), big.mean(), rtol=1e-8)


@test('reductions: integer dtypes + bool')
def t_reduce_int():
    for dt in (np.int32, np.int64, np.uint8):
        a = np.asarray([1, 2, 3, 250 % (256 if dt == np.uint8 else 1 << 62)],
                       dtype=dt)
        ca = cp.asarray(a)
        close(cp.asnumpy(ca.sum()), a.sum())
        close(cp.asnumpy(ca.max()), a.max())
    ab = np.asarray([True, False, True, True])
    close(cp.asnumpy(cp.asarray(ab).sum()), ab.sum())
    close(cp.asnumpy(cp.asarray(ab).any()), ab.any())


# ---------------------------------------------------------------- linalg
@test('linalg: matmul/dot/vdot/inner/outer')
def t_matmul():
    rng = np.random.default_rng(1)
    a = np.asarray(rng.standard_normal((16, 32)), dtype=np.float64)
    b = np.asarray(rng.standard_normal((32, 8)), dtype=np.float64)
    close(cp.asnumpy(cp.asarray(a) @ cp.asarray(b)), a @ b, rtol=1e-10)
    close(cp.asnumpy(cp.dot(cp.asarray(a), cp.asarray(b))), a @ b, rtol=1e-10)
    v1 = np.asarray(rng.standard_normal(64))
    v2 = np.asarray(rng.standard_normal(64))
    close(cp.asnumpy(cp.vdot(cp.asarray(v1), cp.asarray(v2))), np.vdot(v1, v2), rtol=1e-10)
    close(cp.asnumpy(cp.inner(cp.asarray(v1), cp.asarray(v2))), np.inner(v1, v2), rtol=1e-10)
    close(cp.asnumpy(cp.outer(cp.asarray(v1[:8]), cp.asarray(v2[:8]))),
          np.outer(v1[:8], v2[:8]), rtol=1e-10)
    # batched matmul
    A = np.asarray(rng.standard_normal((4, 8, 8)))
    B = np.asarray(rng.standard_normal((4, 8, 8)))
    close(cp.asnumpy(cp.asarray(A) @ cp.asarray(B)), A @ B, rtol=1e-10)


@test('linalg: solve/inv/det (hcSOLVER path)')
def t_solve():
    rng = np.random.default_rng(2)
    M = np.asarray(rng.standard_normal((12, 12)))
    M = M @ M.T + 12 * np.eye(12)  # SPD-ish, well-conditioned
    b = np.asarray(rng.standard_normal(12))
    cm = cp.asarray(M)
    close(cp.asnumpy(cp.linalg.solve(cm, cp.asarray(b))),
          np.linalg.solve(M, b), rtol=1e-8)
    close(cp.asnumpy(cp.linalg.inv(cm)), np.linalg.inv(M), rtol=1e-6)
    close(cp.asnumpy(cp.linalg.det(cm)), np.linalg.det(M), rtol=1e-5, atol=1e-4)


@test('linalg: norm/cond?/trace/eigvalsh (soft)')
def t_linalg_extra():
    rng = np.random.default_rng(3)
    M = np.asarray(rng.standard_normal((10, 10)))
    close(cp.asnumpy(cp.linalg.norm(cp.asarray(M))), np.linalg.norm(M), rtol=1e-10)
    close(cp.asnumpy(cp.trace(cp.asarray(M))), np.trace(M))
    S = M @ M.T
    cs = cp.asarray(S)
    try:
        w = cp.asnumpy(cp.linalg.eigvalsh(cs))
        wr = np.linalg.eigvalsh(S)
        close(w, wr, rtol=1e-5, atol=1e-5)
    except Exception as e:
        print(f'  [soft] eigvalsh unavailable/failed: {type(e).__name__}: {e}')
        raise


# ---------------------------------------------------------------- FFT
@test('fft: fft/ifft/rfft/irfft/fft2 (hcFFT path)')
def t_fft():
    rng = np.random.default_rng(4)
    for dt in (np.float32, np.float64):
        x = np.asarray(rng.standard_normal(256), dtype=dt)
        cx = cp.asarray(x)
        close(cp.asnumpy(cp.fft.fft(cx)), np.fft.fft(x), rtol=1e-4, atol=1e-5)
        close(cp.asnumpy(cp.fft.ifft(cp.fft.fft(cx))), x, rtol=1e-4, atol=1e-5)
        close(cp.asnumpy(cp.fft.rfft(cx)), np.fft.rfft(x), rtol=1e-4, atol=1e-5)
        close(cp.asnumpy(cp.fft.irfft(cp.fft.rfft(cx), 256)), x, rtol=1e-4, atol=1e-5)
        x2 = np.asarray(rng.standard_normal((32, 32)), dtype=dt)
        close(cp.asnumpy(cp.fft.fft2(cp.asarray(x2))), np.fft.fft2(x2),
              rtol=1e-4, atol=1e-5)
        close(cp.asnumpy(cp.fft.ifft2(cp.fft.fft2(cp.asarray(x2)))), x2,
              rtol=1e-4, atol=1e-5)


# ---------------------------------------------------------------- sparse
@test('sparse: csr_matrix ops (hcSPARSE path)')
def t_sparse():
    from cupyx.scipy import sparse as sp
    rng = np.random.default_rng(5)
    dense = np.asarray((rng.random((20, 30)) > 0.8).astype(np.float64))
    # cupyx.scipy.sparse dense init requires cupy arrays (isdense = cupy only)
    A_sp = sp.csr_matrix(cp.asarray(dense))
    Ad_sp = cp.asarray(dense)
    v = np.asarray(rng.standard_normal(30))
    vd = cp.asarray(v)
    close(cp.asnumpy((A_sp @ sp.csr_matrix(cp.asarray(v).reshape(-1, 1))).toarray()),
          dense @ v.reshape(-1, 1), rtol=1e-10)
    # csr @ csr
    dense2 = np.asarray((rng.random((30, 15)) > 0.8).astype(np.float64))
    C = (A_sp @ sp.csr_matrix(cp.asarray(dense2))).toarray()
    close(cp.asnumpy(C), dense @ dense2, rtol=1e-10)
    # transpose / conversion
    close(cp.asnumpy((A_sp.T).toarray()), dense.T)
    close(cp.asnumpy(A_sp.tocsc().toarray()), dense)
    close(cp.asnumpy(sp.csr_matrix(Ad_sp).toarray()), dense)


# ---------------------------------------------------------------- random
@test('random: legacy RNG distributional sanity')
def t_random_legacy():
    cp.random.seed(42)
    u = cp.random.uniform(size=100000)
    assert u.min() >= 0.0 and u.max() < 1.0
    # statistical tolerances: ~5 sigma of the mean's standard error
    # (uniform: 0.2887/sqrt(n)=9.1e-4; normal(loc=2,scale=3): 9.5e-3)
    close(float(cp.asnumpy(u.mean())), 0.5, rtol=1e-2)
    n = cp.random.normal(loc=2.0, scale=3.0, size=100000)
    close(float(cp.asnumpy(n.mean())), 2.0, rtol=2e-2)
    close(float(cp.asnumpy(n.std())), 3.0, rtol=5e-2)
    i = cp.random.randint(0, 10, size=10000)
    assert i.min() >= 0 and i.max() < 10
    b = cp.random.bytes(16)
    assert len(b) == 16


@test('random: Generator API (if present)')
def t_random_generator():
    if not hasattr(cp.random, 'Generator'):
        print('  [skip] cupy.random.Generator absent')
        return
    # NB: default_rng returns cupy.random._generator_api.Generator whose
    # surface is standard_normal/uniform (the full numpy-style _generator.
    # Generator with .normal() is a separate class).
    g = cp.random.default_rng(123)
    u = g.uniform(size=50000)
    close(float(cp.asnumpy(u.mean())), 0.5, rtol=1e-2)
    n = g.standard_normal(size=50000)
    close(float(cp.asnumpy(n.std())), 1.0, rtol=5e-2)


# ---------------------------------------------------------------- sorting
@test('sorting: sort/argsort')
def t_sort():
    rng = np.random.default_rng(6)
    a = np.asarray(rng.standard_normal(50000))
    close(cp.asnumpy(cp.sort(cp.asarray(a))), np.sort(a))
    close(cp.asnumpy(cp.argsort(cp.asarray(a))), np.argsort(a))
    a2 = np.asarray(rng.standard_normal((100, 50)))
    close(cp.asnumpy(cp.sort(cp.asarray(a2), axis=0)), np.sort(a2, axis=0))


# ---------------------------------------------------------------- einsum
@test('einsum: basic contractions')
def t_einsum():
    rng = np.random.default_rng(8)
    a = np.asarray(rng.standard_normal((8, 16)))
    b = np.asarray(rng.standard_normal((16, 4)))
    close(cp.asnumpy(cp.einsum('ij,jk->ik', cp.asarray(a), cp.asarray(b))),
          np.einsum('ij,jk->ik', a, b), rtol=1e-10)
    close(cp.asnumpy(cp.einsum('ii->', cp.asarray(a[:4, :4]))),
          np.einsum('ii->', a[:4, :4]), rtol=1e-10)


def main():
    print(f'cupy {cp.__version__} / numpy {np.__version__}')
    _dn = cp.cuda.runtime.getDeviceProperties(0)['name']
    print('device:', _dn.decode() if isinstance(_dn, bytes) else _dn)
    tests = [v for v in globals().values()
             if callable(v) and getattr(v, '__name__', '').startswith('t_')]
    # preserve definition order
    import collections
    order = [name for name, obj in list(globals().items())
             if callable(obj) and getattr(obj, '__name__', '').startswith('t_')]
    for name in order:
        globals()[name]()
    n_pass = sum(1 for _, ok, _ in RESULTS if ok)
    n_fail = len(RESULTS) - n_pass
    print(f'\n==== PARITY RESULT: {n_pass} PASS / {n_fail} FAIL / {len(RESULTS)} total ====')
    if n_fail:
        for name, ok, msg in RESULTS:
            if not ok:
                print(f'  FAIL {name}: {msg}')
    return 1 if n_fail else 0


if __name__ == '__main__':
    sys.exit(main())
