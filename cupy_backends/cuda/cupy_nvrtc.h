#ifndef INCLUDE_GUARD_CUDA_CUPY_NVRTC_H
#define INCLUDE_GUARD_CUDA_CUPY_NVRTC_H

#include <cuda.h>  // for CUDA_VERSION
#include <nvrtc.h>

#ifdef CUPY_USE_HPCC
// hpcc (Mars HTHPCC): the NVRTC API is provided by libruntime_cu (the
// wnvrtc* wrappers around hcrtc). The cu-bridge nvrtc wrapper declares
// wnvrtc* only (no rename macros), so map the CuPy-side names here and
// alias the result/program handle types to the hcrtc ones. Function
// symbols resolve at link time against libruntime_cu (linked via the
// cuda feature). The CUDA_VERSION < 11010 stubs below are skipped
// (cu-bridge reports 11060).
typedef hcrtcResult nvrtcResult;
typedef hcrtcProgram nvrtcProgram;
#define nvrtcGetErrorString wnvrtcGetErrorString
#define nvrtcVersion wnvrtcVersion
#define nvrtcCreateProgram wnvrtcCreateProgram
#define nvrtcDestroyProgram wnvrtcDestroyProgram
#define nvrtcCompileProgram wnvrtcCompileProgram
#define nvrtcGetPTXSize wnvrtcGetPTXSize
#define nvrtcGetPTX wnvrtcGetPTX
#define nvrtcGetCUBINSize wnvrtcGetCUBINSize
#define nvrtcGetCUBIN wnvrtcGetCUBIN
#define nvrtcGetProgramLogSize wnvrtcGetProgramLogSize
#define nvrtcGetProgramLog wnvrtcGetProgramLog
#define nvrtcAddNameExpression wnvrtcAddNameExpression
#define nvrtcGetLoweredName wnvrtcGetLoweredName
#endif

extern "C" {

#if CUDA_VERSION < 11010
// functions added in CUDA 11.1
nvrtcResult nvrtcGetCUBINSize(...) {
    return NVRTC_ERROR_COMPILATION;
}

nvrtcResult nvrtcGetCUBIN(...) {
    return NVRTC_ERROR_COMPILATION;
}
#endif

}

#endif // #ifndef INCLUDE_GUARD_CUDA_CUPY_NVRTC_H
