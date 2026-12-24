#!/usr/bin/env python
"""cupy-mars 最小侵入补丁面回归（静态检查，CPU-only，本地/真机均可跑）。

按版本线核查补丁文件存在且携带 hpcc 适配标记：
  main 线（v14.3.0）：26 文件（构建系统 6 / 运行时绑定 5 / 库绑定 2 /
    核心 kernel 3 / 头文件.cu 5 / Python 层 3 / 版本 1——见 AGENTS.md §2）
  12.0 线（v12.0.0）：18 文件（构建系统 7 / 源码 9 / 新建 stub 1 / 版本 1）

标记口径：关键文件用特征符号（库名/宏名/函数名），其余用大小写不敏感
'hpcc' 出现（补丁存在性信号）。任一缺失 → 补丁面回归失败（rc=1）。

运行：
  python mars/tests/test_patch_regression.py --line main --repo <repo根>
  （run_all.sh 自动传参；--line 缺省按 cupy/_version.py 探测）
"""
import argparse
import os
import re
import sys

# (相对路径, 特征标记列表[任一命中即可；'HPCC' 表示大小写不敏感 hpcc])
PATCHES_MAIN = [
    # 构建系统（6）
    ('install/cupy_builder/_context.py', ['CUPY_INSTALL_USE_HPCC']),
    ('install/cupy_builder/_command.py', ['CUPY_USE_HPCC']),
    ('install/cupy_builder/_features.py', ['_hpcc_runtime_libs']),
    ('install/cupy_builder/cupy_setup_build.py', ['CUPY_USE_HPCC']),
    ('install/cupy_builder/install_build.py', ['runtime_cu']),
    ('install/cupy_builder/_compiler.py', ['compute_80']),
    # 运行时绑定（5）
    ('cupy_backends/cuda/libs/_cnvrtc.pxi', ['libruntime_cu.so']),
    ('cupy_backends/cuda/api/_driver_extern.pxi', ['libsymbol_cu.so']),
    ('cupy_backends/cuda/api/_runtime_softlink.pxi', ['libsymbol_cu.so']),
    ('cupy_backends/cuda/api/runtime.pyx', ['is_hpcc_environment']),
    ('cupy_backends/cuda/libs/__init__.py', ['HPCC']),
    # 库绑定扩展（2）
    ('cupy_backends/cuda/libs/cusparse.pyx', ['libhcsparse.so']),
    ('cupy_backends/cuda/libs/cusparse.pxd', ['HPCC']),
    # 核心 kernel/core（4：_kernel/core/_accelerator/_reduction）
    ('cupy/_core/_kernel.pyx', ['HPCC']),
    ('cupy/_core/core.pyx', ['CUPY_HPCC_INCLUDE_PATH']),
    ('cupy/_core/_accelerator.pyx', ['HPCC']),
    ('cupy/_core/_reduction.pyx', ['HPCC']),
    # 头文件/.cu（5）
    ('cupy_backends/cuda/cupy_cusparse.h', ['CUPY_USE_HPCC']),
    ('cupy/cuda/cupy_cufft.h', ['hpccDataType']),
    ('cupy/cuda/cufft.pyx', ['libhcfft.so']),
    ('cupy/cuda/cupy_cub.cu', ['HPCC']),
    ('cupy/cuda/cupy_thrust.cu', ['thrust::hc']),
    # Python 层（3）
    ('cupy/cuda/__init__.py', ['HPCC']),
    ('cupyx/_runtime.py', ['HPCC']),
    ('cupyx/cusparse.py', ['HPCC']),
    # 版本（1）
    ('cupy/_version.py', ['14.3.0+cupy14.3.0.hpcc3.10.2.6']),
]

PATCHES_12 = [
    # 构建系统（7）
    ('install/cupy_builder/_context.py', ['CUPY_INSTALL_USE_HPCC']),
    ('install/cupy_builder/_command.py', ['CUPY_USE_HPCC']),
    ('install/cupy_builder/_features.py', ['_hpcc_runtime_libs']),
    ('install/cupy_builder/cupy_setup_build.py', ['CUPY_USE_HPCC']),
    ('install/cupy_builder/_compiler.py', ['compute_80']),
    ('install/cupy_builder/_preflight.py', ['HPCC']),
    ('install/cupy_builder/install_build.py', ['runtime_cu']),
    # 源码（9）
    ('cupy_backends/cuda/cupy_nvrtc.h', ['wnvrtcCreateProgram']),
    ('cupy_backends/cuda/libs/nvrtc.pyx', ['libruntime_cu.so']),
    ('cupy_backends/cuda/libs/cusparse.pyx', ['libhcsparse.so']),
    ('cupy_backends/cuda/cupy_cusparse.h', ['CUPY_USE_HPCC']),
    ('cupy/cuda/cupy_cufft.h', ['hpccDataType']),
    ('cupy/cuda/cupy_thrust.cu', ['thrust::hc']),
    ('cupy/_core/core.pyx', ['HPCC']),
    ('cupyx/cusparse.py', ['HPCC']),
    ('cupy_backends/cuda/api/runtime.pyx', ['is_hpcc_environment']),
    # 新建（1）+ 版本（1）
    ('cupy/cuda/cub.py', ['HPCC']),
    ('cupy/_version.py', ['12.0.0+cupy12.0.0.hpcc3.10.2.6']),
]


def detect_line(repo):
    vf = os.path.join(repo, 'cupy', '_version.py')
    if not os.path.isfile(vf):
        return None
    with open(vf) as f:
        m = re.search(r'(\d+)\.(\d+)\.(\d+)', f.read())
    if not m:
        return None
    maj = int(m.group(1))
    return 'main' if maj >= 13 else '12.0'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--line', choices=['main', '12.0'], default=None)
    ap.add_argument('--repo', default='.')
    args = ap.parse_args()
    line = args.line or detect_line(args.repo)
    if line is None:
        print('ERROR: cannot detect version line (no --line, no _version.py)')
        return 2
    patches = PATCHES_MAIN if line == 'main' else PATCHES_12
    n_fail = 0
    print(f'patch regression: line={line} ({len(patches)} files)')
    for rel, markers in patches:
        path = os.path.join(args.repo, rel)
        if not os.path.isfile(path):
            print(f'FAIL  missing: {rel}')
            n_fail += 1
            continue
        with open(path, errors='replace') as f:
            text = f.read()
        low = text.lower()
        hit = None
        for mk in markers:
            if mk == 'HPCC':
                if 'hpcc' in low:
                    hit = 'hpcc'
                    break
            elif mk.lower() in low:
                hit = mk
                break
        if hit is None:
            print(f'FAIL  no marker {markers} in {rel}')
            n_fail += 1
        else:
            print(f'PASS  {rel}  (marker: {hit})')
    print(f'\n==== PATCH REGRESSION: {len(patches) - n_fail} PASS / '
          f'{n_fail} FAIL / {len(patches)} total ====')
    return 1 if n_fail else 0


if __name__ == '__main__':
    sys.exit(main())