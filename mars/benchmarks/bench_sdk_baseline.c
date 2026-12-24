/* bench_sdk_baseline.c — Mars SDK same-caliber first baseline
 * (hcBLAS / hcFFT direct calls; ASCII-only comments by toolchain constraint)
 *
 * Purpose: provide the Mars SDK native-library baseline for the cupy-mars
 * performance ledger (mars/PERF.md) at identical shape/dtype. CuPy GEMM/FFT
 * map through cu-bridge onto the very same SDK libs (hcblas / hcfft
 * prefixes); this program calls them directly, bypassing CuPy, to quantify
 * bridge-layer overhead and give "SDK baseline vs CuPy measured" contrast.
 *
 * Items (same shape/dtype as mars/benchmarks/bench_cupy_ops.py):
 *   - SGEMM fp32 4096^3 (row-major mapped to column-major: C=A.B via Sgemm(B,A))
 *   - DGEMM fp64 2048^3
 *   - FFT 1D C2C 2^20 (hcfftComplex = hcComplex, same as cupy.fft.fft c64)
 *
 * Build (real machine):
 *   htcc mars/benchmarks/bench_sdk_baseline.c -o /tmp/bench_sdk_baseline \
 *        --hpcc-path=/opt/hpcc -I/opt/hpcc/include \
 *        -L/opt/hpcc/lib -lhcblas -lhcfft -lhcruntime -lm
 * Run:
 *   CUDA_VISIBLE_DEVICES=<free> /tmp/bench_sdk_baseline
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <hcr/hc_runtime_api.h>
#include <hcblas/hcblas.h>
#include <hcfft/hcfft.h>

#define CHECK_HC(call)                                                       \
    do {                                                                     \
        hcError_t _e = (call);                                               \
        if (_e != 0) {                                                       \
            fprintf(stderr, "HC error %d at %s:%d\n", (int) _e, __FILE__,    \
                    __LINE__);                                               \
            exit(1);                                                         \
        }                                                                    \
    } while (0)

#define CHECK_BLAS(call)                                                     \
    do {                                                                     \
        hcblasStatus_t _s = (call);                                          \
        if (_s != HCBLAS_STATUS_SUCCESS) {                                   \
            fprintf(stderr, "BLAS status %d at %s:%d\n", (int) _s,           \
                    __FILE__, __LINE__);                                     \
            exit(1);                                                         \
        }                                                                    \
    } while (0)

#define CHECK_FFT(call)                                                      \
    do {                                                                     \
        hcfftResult _r = (call);                                             \
        if (_r != HCFFT_SUCCESS) {                                           \
            fprintf(stderr, "FFT result %d at %s:%d\n", (int) _r,            \
                    __FILE__, __LINE__);                                     \
            exit(1);                                                         \
        }                                                                    \
    } while (0)

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

/* 中位数计时：warmup 次 + repeat 次，返回中位秒 */
static double bench(void (*fn)(void), int warmup, int repeat)
{
    double ts[64];
    int i;
    if (repeat > 64) repeat = 64;
    for (i = 0; i < warmup; i++) fn();
    CHECK_HC(hcDeviceSynchronize());
    for (i = 0; i < repeat; i++) {
        double t0 = now_s();
        fn();
        CHECK_HC(hcDeviceSynchronize());
        ts[i] = now_s() - t0;
    }
    /* insertion sort */
    for (i = 1; i < repeat; i++) {
        double v = ts[i];
        int j = i - 1;
        while (j >= 0 && ts[j] > v) { ts[j + 1] = ts[j]; j--; }
        ts[j + 1] = v;
    }
    return ts[repeat / 2];
}

/* ---- GEMM 全局上下文 ---- */
static hcblasHandle_t g_h;
static float *g_Af, *g_Bf, *g_Cf;
static double *g_Ad, *g_Bd, *g_Cd;
static int g_n;
static float g_alpha_f = 1.0f, g_beta_f = 0.0f;
static double g_alpha_d = 1.0, g_beta_d = 0.0;

static void gemm_f32(void)
{
    /* 行主序 C=A·B（MxN=MxK·KxN）→ 列主序换算 Sgemm(N,N, N,M,K, B,N, A,K, C,N) */
    CHECK_BLAS(hcblasSgemm(g_h, HCBLAS_OP_N, HCBLAS_OP_N, g_n, g_n, g_n,
                           &g_alpha_f, g_Bf, g_n, g_Af, g_n,
                           &g_beta_f, g_Cf, g_n));
}

static void gemm_f64(void)
{
    CHECK_BLAS(hcblasDgemm(g_h, HCBLAS_OP_N, HCBLAS_OP_N, g_n, g_n, g_n,
                           &g_alpha_d, g_Bd, g_n, g_Ad, g_n,
                           &g_beta_d, g_Cd, g_n));
}

/* ---- FFT 全局上下文 ---- */
static hcfftHandle g_plan;
static hcfftComplex *g_fx, *g_fy;
static int g_nfft;

static void fft_c2c(void)
{
    CHECK_FFT(hcfftExecC2C(g_plan, g_fx, g_fy, HCFFT_FORWARD));
}

static void fill_f(float *p, int n)
{
    int i;
    for (i = 0; i < n; i++) p[i] = (float) ((i % 977) * 0.001f + 0.01f);
}

static void fill_d(double *p, int n)
{
    int i;
    for (i = 0; i < n; i++) p[i] = (double) ((i % 977) * 0.001 + 0.01);
}

int main(int argc, char **argv)
{
    int repeat = (argc > 1) ? atoi(argv[1]) : 5;
    int n32 = 4096, n64 = 2048;
    double t, tf;

    CHECK_HC(hcInit(0));

    /* ---- SGEMM fp32 4096^3 ---- */
    g_n = n32;
    CHECK_BLAS(hcblasCreate(&g_h));
    {
        size_t bytes = (size_t) n32 * n32 * sizeof(float);
        float *h = (float *) malloc(bytes);
        fill_f(h, n32 * n32);
        CHECK_HC(hcMalloc((void **) &g_Af, bytes));
        CHECK_HC(hcMalloc((void **) &g_Bf, bytes));
        CHECK_HC(hcMalloc((void **) &g_Cf, bytes));
        CHECK_HC(hcMemcpy(g_Af, h, bytes, hcMemcpyHostToDevice));
        CHECK_HC(hcMemcpy(g_Bf, h, bytes, hcMemcpyHostToDevice));
        free(h);
    }
    t = bench(gemm_f32, 2, repeat);
    tf = 2.0 * n32 * n32 * n32 / t / 1e12;
    printf("SGEMM fp32  %dx%d  median %.2f ms  %.2f TFLOPS\n",
           n32, n32, t * 1e3, tf);

    /* ---- DGEMM fp64 2048^3 ---- */
    {
        size_t bytes = (size_t) n64 * n64 * sizeof(double);
        double *h = (double *) malloc(bytes);
        fill_d(h, n64 * n64);
        CHECK_HC(hcMalloc((void **) &g_Ad, bytes));
        CHECK_HC(hcMalloc((void **) &g_Bd, bytes));
        CHECK_HC(hcMalloc((void **) &g_Cd, bytes));
        CHECK_HC(hcMemcpy(g_Ad, h, bytes, hcMemcpyHostToDevice));
        CHECK_HC(hcMemcpy(g_Bd, h, bytes, hcMemcpyHostToDevice));
        free(h);
    }
    g_n = n64;
    t = bench(gemm_f64, 2, repeat);
    tf = 2.0 * n64 * n64 * n64 / t / 1e12;
    printf("DGEMM fp64  %dx%d  median %.2f ms  %.2f TFLOPS\n",
           n64, n64, t * 1e3, tf);
    CHECK_BLAS(hcblasDestroy(g_h));

    /* ---- FFT 1D C2C 2^20（hcComplex = float 复数，与 cupy c64 同口径）---- */
    g_nfft = 1 << 20;
    CHECK_FFT(hcfftPlan1d(&g_plan, g_nfft, HCFFT_C2C, 1));
    {
        size_t bytes = (size_t) g_nfft * sizeof(hcfftComplex);
        hcfftComplex *h = (hcfftComplex *) malloc(bytes);
        int i;
        for (i = 0; i < g_nfft; i++) {
            h[i].x = (float) ((i % 1013) * 0.001f);
            h[i].y = (float) ((i %  997) * 0.001f);
        }
        CHECK_HC(hcMalloc((void **) &g_fx, bytes));
        CHECK_HC(hcMalloc((void **) &g_fy, bytes));
        CHECK_HC(hcMemcpy(g_fx, h, bytes, hcMemcpyHostToDevice));
        free(h);
    }
    t = bench(fft_c2c, 2, repeat);
    {
        double flops = 5.0 * g_nfft * (log((double) g_nfft) / log(2.0));
        printf("FFT 1d c64   2^%d        median %.2f ms  %.1f GFLOPS\n",
               20, t * 1e3, flops / t / 1e9);
    }
    CHECK_FFT(hcfftDestroy(g_plan));

    printf("SDK baseline done (hcBLAS + hcFFT direct calls)\n");
    return 0;
}