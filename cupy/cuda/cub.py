"""hpcc stub for the CUB backend (``cupy.cuda.cub``).

The CUB feature is not built for Mars HTHPCC: the SDK CUB dispatch headers
are not htcc-compatible (same exclusion as the v14.3 line). Every CuPy
consumer of this module has a generic fallback:

- ``cupy/_statistics/histogram.py``: ``cub_histogram()`` returning ``None``
  triggers the pure-CuPy histogram path.
- ``cupy/_core/_routines_{statistics,math}.pyx``: ``cub_reduction`` /
  ``cub_scan`` are only called under the CUB routine accelerator, which is
  off by default (the accelerator lists default to empty).
- ``cupyx/scipy/sparse/_csr.py``: ``device_csrmv`` is gated by
  ``_get_cuda_build_version() < 11000``; hpcc reports 11060, so the generic
  cupyx spmv path is used.
- ``cupyx/_runtime.py``: ``get_build_version()`` reports the cu-bridge CUDA
  generation for the device-properties screen.
- ``cupy/_core/_reduction.pyx`` imports ``_cub_reduction`` lazily; with the
  cub feature absent the generic reduction kernel serves all paths.

The constants mirror ``cupy/cuda/cub.pxd`` (``cpdef enum cupy_cub_op``).
"""

CUPY_CUB_SUM = 0
CUPY_CUB_MIN = 1
CUPY_CUB_MAX = 2
CUPY_CUB_ARGMIN = 3
CUPY_CUB_ARGMAX = 4
CUPY_CUB_CUMSUM = 5
CUPY_CUB_CUMPROD = 6
CUPY_CUB_PROD = 7


def _get_cuda_build_version():
    """hpcc runtime reports the cu-bridge CUDA generation (11.6)."""
    return 11060


def get_build_version():
    return _get_cuda_build_version()


def cub_histogram(x, y, bin_edges=None, **kwargs):
    # Signal the pure-CuPy histogram fallback.
    return None


def cub_reduction(arr, op, axis=None, dtype=None, out=None, keepdims=None,
                  **kwargs):
    # Never called: the CUB routine accelerator is off by default.
    return None


def cub_scan(arr, op, **kwargs):
    # Never called: the CUB routine accelerator is off by default.
    return None


def device_csrmv(*args, **kwargs):
    # Never called: gated by _get_cuda_build_version() < 11000.
    return None


def _cub_device_segmented_reduce_axis_compatible(*args, **kwargs):
    return False


def can_use_device_reduce(*args, **kwargs):
    return False


def can_use_device_segmented_reduce(*args, **kwargs):
    return False, None