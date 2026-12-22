import os

from cupy_backends.cuda.api cimport runtime


cdef list _elementwise_accelerators = []
cdef list _reduction_accelerators = []
cdef list _routine_accelerators = []


cdef int _get_accelerator(accelerator) except -1:
    if isinstance(accelerator, int):
        return accelerator
    if accelerator == 'cub':
        return ACCELERATOR_CUB
    if accelerator == 'cutensor':
        return ACCELERATOR_CUTENSOR
    if accelerator == 'cutensornet':
        return ACCELERATOR_CUTENSORNET
    if accelerator == 'cuda_compute':
        return ACCELERATOR_CUDA_COMPUTE
    if accelerator == 'nvmath':
        return ACCELERATOR_NVMATH
    raise ValueError('Unknown accelerator: {}'.format(accelerator))


def set_elementwise_accelerators(accelerators):
    global _elementwise_accelerators
    _elementwise_accelerators = [_get_accelerator(b) for b in accelerators]


def set_reduction_accelerators(accelerators):
    global _reduction_accelerators
    _reduction_accelerators = [_get_accelerator(b) for b in accelerators]


def set_routine_accelerators(accelerators):
    global _routine_accelerators
    _routine_accelerators = [_get_accelerator(b) for b in accelerators]


def get_elementwise_accelerators():
    return _elementwise_accelerators


def get_reduction_accelerators():
    return _reduction_accelerators


def get_routine_accelerators():
    return _routine_accelerators


cdef _set_default_accelerators():
    cdef str b
    cdef str accelerator_names
    IF CUPY_USE_HPCC:
        # hpcc: the cub feature is excluded (SDK CUB dispatch headers do not
        # compile under htcc) and nvmath requires cuda-python; default to no
        # accelerators — generic kernels serve all paths. Users may still set
        # CUPY_ACCELERATORS explicitly (opt-in accelerators are unavailable).
        accelerator_names = os.getenv('CUPY_ACCELERATORS', '')
    ELSE:
        accelerator_names = os.getenv(
            'CUPY_ACCELERATORS',
            '' if runtime._is_hip_environment else 'cub,nvmath')
    cdef list accelerators = [b for b in accelerator_names.split(',') if b]
    set_elementwise_accelerators(accelerators)
    set_reduction_accelerators(accelerators)
    set_routine_accelerators(accelerators)


_set_default_accelerators()
