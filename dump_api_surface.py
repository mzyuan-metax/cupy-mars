#!/usr/bin/env python
"""cupy-mars COVERAGE 数据采集：API 面 introspection + 分组功能冒烟。

输出：
  - stdout 人读表
  - coverage_api.json 机器可读（API 计数/支持率/逐项状态）
运行（真机）：
  CUDA_VISIBLE_DEVICES=<free> LD_LIBRARY_PATH=... ~/venv-cupy/bin/python dump_api_surface.py
"""
import json
import sys
import traceback

import numpy as np

import cupy as cp

report = {'cupy_version': cp.__version__, 'groups': {}}


def public_names(mod, prefix='cupy'):
    names = []
    for n in dir(mod):
        if n.startswith('_'):
            continue
        names.append(n)
    return names


def smoke_group(gname, mod, probes):
    """probes: list of (api_name, callable_thunk) — 逐项冒烟。"""
    entries = []
    for api, fn in probes:
        try:
            fn()
            entries.append((api, True, ''))
        except Exception as e:
            entries.append((api, False, f'{type(e).__name__}: {e}'))
    n_ok = sum(1 for _, ok, _ in entries if ok)
    report['groups'][gname] = {
        'public_count': len(public_names(mod)),
        'probed': len(entries),
        'probed_ok': n_ok,
        'items': [{'api': a, 'ok': ok, 'err': err} for a, ok, err in entries],
    }
    print(f'{gname}: public={len(public_names(mod))} '
          f'probed_ok={n_ok}/{len(entries)}')
    for a, ok, err in entries:
        if not ok:
            print(f'    FAIL {a}: {err}')


def main():
    # ---- top-level ----
    top = public_names(cp)
    report['top_level_public_count'] = len(top)
    print(f'cupy top-level public names: {len(top)}')

    rng = np.random.default_rng(0)

    # ---- ufuncs (math) ----
    ufunc_names = [n for n in top if callable(getattr(cp, n, None))
                   and not n.startswith(('linalg', 'fft', 'random', 'polynomial'))]
    # 抽样冒烟（每类代表）
    probe_ufuncs = []
    for n in ['sin', 'cos', 'exp', 'log', 'sqrt', 'absolute', 'sign',
              'ceil', 'floor', 'rint', 'isnan', 'isinf', 'maximum',
              'minimum', 'power', 'mod', 'left_shift', 'gcd', 'arctan2',
              'hypot', 'float_power', 'cbrt', 'exp2', 'log1p']:
        if hasattr(cp, n):
            def mk(n=n):
                f = getattr(cp, n)
                def th():
                    try:
                        f(cp.asarray([0.5, 1.5, -2.5]))
                    except Exception:
                        f(cp.asarray([1, 2, 3]), cp.asarray([2, 3, 4]))
                return th
            probe_ufuncs.append((n, mk()))
    if hasattr(cp, 'clip'):
        probe_ufuncs.append(('clip', lambda: cp.clip(
            cp.asarray([0.5, 1.5, -2.5]), -1.0, 1.0)))
    smoke_group('ufuncs', cp, probe_ufuncs)
    report['groups']['ufuncs']['candidates'] = ufunc_names

    # ---- FFT ----
    fft_names = [n for n in public_names(cp.fft) if not n.startswith('_')]
    x1 = cp.asarray(rng.standard_normal(64))
    x2 = cp.asarray(rng.standard_normal((8, 8)))
    probe_fft = []
    for n, arg in [('fft', x1), ('ifft', x1), ('rfft', x1), ('irfft', x1),
                   ('hfft', x1), ('ihfft', x1), ('fft2', x2), ('ifft2', x2),
                   ('rfft2', x2), ('irfft2', x2), ('fftn', x2), ('ifftn', x2),
                   ('rfftn', x2), ('irfftn', x2),
                   ('fftfreq', None), ('rfftfreq', None), ('fftshift', x2),
                   ('ifftshift', x2)]:
        if not hasattr(cp.fft, n):
            probe_fft.append((n, lambda: (_ for _ in ()).throw(AttributeError(n))))
            continue
        f = getattr(cp.fft, n)
        def mk(f=f, arg=arg, n=n):
            def th():
                if arg is None:
                    f(4)
                elif n in ('fftshift', 'ifftshift'):
                    f(arg)
                else:
                    f(arg)
            return th
        probe_fft.append((n, mk()))
    smoke_group('fft', cp.fft, probe_fft)

    # ---- linalg ----
    la_names = [n for n in public_names(cp.linalg) if not n.startswith('_')]
    A = cp.asarray(rng.standard_normal((8, 8)) @ np.eye(8) * 0 +
                   (lambda m: m @ m.T + 8 * np.eye(8))(rng.standard_normal((8, 8))))
    b = cp.asarray(rng.standard_normal(8))
    M = cp.asarray(rng.standard_normal((6, 6)))
    probe_la = []
    la_probes = {
        'matmul': lambda: cp.matmul(M, M),
        'dot': lambda: cp.dot(M, M),
        'vdot': lambda: cp.vdot(M.flatten()[:6], M.flatten()[:6]),
        'inner': lambda: cp.inner(M.flatten()[:6], M.flatten()[:6]),
        'outer': lambda: cp.outer(M.flatten()[:6], M.flatten()[:6]),
        'norm': lambda: cp.linalg.norm(M),
        'solve': lambda: cp.linalg.solve(A, b),
        'inv': lambda: cp.linalg.inv(A),
        'det': lambda: cp.linalg.det(A),
        'pinv': lambda: cp.linalg.pinv(M),
        'cond': lambda: cp.linalg.cond(A),
        'rank': lambda: cp.linalg.rank(M),
        'matrix_rank': lambda: cp.linalg.matrix_rank(M),
        'eig': lambda: cp.linalg.eig(M),
        'eigvals': lambda: cp.linalg.eigvals(M),
        'eigh': lambda: cp.linalg.eigh(A),
        'eigvalsh': lambda: cp.linalg.eigvalsh(A),
        'svd': lambda: cp.linalg.svd(M),
        'lstsq': lambda: cp.linalg.lstsq(M, b),
        'slogdet': lambda: cp.linalg.slogdet(A),
        'cholesky': lambda: cp.linalg.cholesky(A),
        'qr': lambda: cp.linalg.qr(M),
        'lu': lambda: cp.linalg.lu(M),  # 可能不存在
        'matrix_power': lambda: cp.linalg.matrix_power(M, 2),
        'expm': lambda: cp.linalg.expm(M * 0.01),
        'cross': lambda: cp.linalg.cross(M.flatten()[:3], M.flatten()[3:6]),
        'tensordot': lambda: cp.tensordot(M, M, axes=1),
    }
    for n, th in la_probes.items():
        # Only probe names present in the upstream 14.3 surface; absent names
        # are upstream-surface facts (listed in COVERAGE.md), not port gaps.
        if hasattr(cp.linalg, n) or hasattr(cp, n):
            probe_la.append((n, th))
    smoke_group('linalg', cp.linalg, probe_la)

    # ---- random ----
    rd_names = [n for n in public_names(cp.random) if not n.startswith('_')]
    probe_rd = []
    rd_probes = {
        'seed': lambda: cp.random.seed(0),
        'uniform': lambda: cp.random.uniform(size=100),
        'normal': lambda: cp.random.normal(size=100),
        'randint': lambda: cp.random.randint(0, 5, size=100),
        'random': lambda: cp.random.random(100),
        'rand': lambda: cp.random.rand(4, 4),
        'standard_normal': lambda: cp.random.standard_normal(100),
        'poisson': lambda: cp.random.poisson(2, size=100),
        'binomial': lambda: cp.random.binomial(5, 0.5, size=100),
        'exponential': lambda: cp.random.exponential(1.0, size=100),
        'gamma': lambda: cp.random.gamma(2.0, 1.0, size=100),
        'beta': lambda: cp.random.beta(2.0, 2.0, size=100),
        'choice': lambda: cp.random.choice(10, size=50),
        'permutation': lambda: cp.random.permutation(100),
        'shuffle': lambda: cp.random.shuffle(cp.arange(100)),
        'multinomial': lambda: cp.random.multinomial(10, [0.5, 0.5], size=20),
        'bytes': lambda: cp.random.bytes(8),
        'default_rng': lambda: cp.random.default_rng(0),
    }
    for n, th in rd_probes.items():
        if hasattr(cp.random, n):
            probe_rd.append((n, th))
        else:
            probe_rd.append((n, lambda n=n: (_ for _ in ()).throw(AttributeError(n))))
    if hasattr(cp.random, 'Generator'):
        probe_rd.append(('generator_standard_normal', lambda: (
            cp.random.default_rng(1).standard_normal(100))))
    smoke_group('random', cp.random, probe_rd)

    # ---- sparse (cupyx.scipy.sparse) ----
    from cupyx.scipy import sparse as sp
    sp_names = [n for n in public_names(sp) if not n.startswith('_')]
    dense = np.asarray((rng.random((10, 12)) > 0.7).astype(np.float64))
    dense_c = cp.asarray(dense)  # cupyx sparse dense init requires cupy arrays
    A_sp = sp.csr_matrix(dense_c)
    probe_sp = {
        'csr_matrix': lambda: sp.csr_matrix(dense_c),
        'csr_matvec': lambda: A_sp @ cp.asnumpy(rng.standard_normal(12)).reshape(-1, 1),
        'csr_matmat': lambda: A_sp @ sp.csr_matrix(cp.asarray(dense.T)),
        'transpose': lambda: A_sp.T,
        'tocsc': lambda: A_sp.tocsc(),
        'tonp': lambda: A_sp.toarray(),
        'csr_solve': lambda: sp.linalg.spsolve(
            sp.csr_matrix(A).astype(np.float64), cp.asnumpy(b)),
        'identity': lambda: sp.identity(5, format='csr'),
        'diags': lambda: sp.diags([1, 2, 3], format='csr'),
        'eye': lambda: sp.eye(4),
        'random_sparse': lambda: sp.random_sparse(5, 5, density=0.5,
                                                 rng=cp.random.RandomState(0)),
        'csc_matrix': lambda: sp.csc_matrix(dense_c),
        'coo_matrix': lambda: sp.coo_matrix(dense_c),
        'csr_row_norms': lambda: A_sp.sum(axis=1),
    }
    probe_sp_f = []
    for n, th in probe_sp.items():
        if hasattr(sp, n) or n.startswith('csr') or n in ('transpose', 'tocsc', 'tonp'):
            probe_sp_f.append((n, th))
        else:
            probe_sp_f.append((n, lambda n=n: (_ for _ in ()).throw(AttributeError(n))))
    smoke_group('sparse', sp, probe_sp_f)

    # ---- cupyx.scipy.ndimage / interpolate（抽样）----
    from cupyx.scipy import ndimage as ndi
    probe_ndi = []
    img = cp.asarray(rng.random((16, 16)))
    for n in ['gaussian_filter', 'uniform_filter', 'maximum_filter',
              'minimum_filter', 'median_filter', 'binary_erosion',
              'binary_dilation', 'label', 'sum_labels', 'mean', 'shift',
              'rotate', 'zoom', 'map_coordinates', 'sobel', 'laplace']:
        if hasattr(ndi, n):
            def mk(n=n):
                f = getattr(ndi, n)
                def th():
                    if n in ('label', 'sum_labels'):
                        f(img > 0.5)
                    elif n in ('maximum_filter', 'minimum_filter', 'median_filter',
                               'gaussian_filter', 'uniform_filter'):
                        f(img, size=3)
                    elif n in ('binary_erosion', 'binary_dilation'):
                        f(img > 0.5)
                    elif n == 'shift':
                        f(img, shift=(1, 1))
                    elif n == 'rotate':
                        f(img, angle=45)
                    elif n == 'zoom':
                        f(img, zoom=1.2)
                    elif n == 'map_coordinates':
                        f(img, coordinates=np.zeros((4, 2)))
                    elif n in ('sobel', 'laplace'):
                        f(img)
                    elif n == 'mean':
                        f(img, size=3)
                return th
            probe_ndi.append((n, mk()))
    smoke_group('ndimage', ndi, probe_ndi)

    # ---- feature availability ----
    feats = {}
    try:
        import cupy.cuda.nccl as nccl_mod
        feats['nccl_available'] = getattr(nccl_mod, 'available', None)
    except Exception as e:
        feats['nccl_available'] = f'unavailable: {e}'
    try:
        feats['cub_build_version'] = cp.cuda.cub.get_build_version()
    except Exception as e:
        feats['cub_build_version'] = f'err: {e}'
    try:
        from cupy.cuda import nvrtc
        feats['nvrtc_version'] = nvrtc.getVersion()
        feats['nvrtc_archs'] = nvrtc.getSupportedArchs()
    except Exception as e:
        feats['nvrtc'] = f'err: {e}'
    try:
        feats['device_count'] = cp.cuda.runtime.getDeviceCount()
        feats['warpSize'] = cp.cuda.runtime.getDeviceProperties(0)['warpSize']
    except Exception as e:
        feats['device'] = f'err: {e}'
    report['features'] = feats
    print('features:', json.dumps(feats, default=str, indent=1))

    with open('coverage_api.json', 'w') as f:
        json.dump(report, f, indent=1, default=str)
    print('\nwrote coverage_api.json')


if __name__ == '__main__':
    sys.exit(main())