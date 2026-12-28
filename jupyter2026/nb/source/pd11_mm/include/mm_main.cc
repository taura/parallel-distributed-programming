/*** com GPU 0 : mm_main_cxx.cc (CPU) */
/*** com GPU 1 : mm_main_cuda.cu (GPU, CUDA) */
/*** if GPU */
/* mm_main_cuda.cu : main function of the matrix multiply exercise
   for the GPU (CUDA) (you do not have to read it).
   it reports the GPU's clock cycles (SM cycles), not the CPU's */
/*** else */
/* mm_main_cxx.cc : main function of the matrix multiply exercise
   (you do not have to read it) */
#include <err.h>
/*** endif */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
/*** if GPU */
#include "mm_cuda.h"

/* abort with a message if a CUDA API call or a kernel failed */
static void check_cuda(cudaError_t e, const char * what) {
  if (e != cudaSuccess) {
    fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
    exit(1);
  }
}

/* wait for all kernels launched so far to finish */
static void gpu_sync(void) {
  check_cuda(cudaGetLastError(), "kernel launch");
  check_cuda(cudaDeviceSynchronize(), "kernel execution");
}

/* the global nanosecond timer of the GPU */
__device__ static long globaltimer(void) {
  long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

/* a single GPU thread reads the SM's cycle counter (clock64()) and
   the global nanosecond timer for about 20 ms */
__global__ static void clock_kernel(long * r) {
  long c0 = clock64();
  long t0 = globaltimer();
  long t1;
  do {
    t1 = globaltimer();
  } while (t1 - t0 < 20 * 1000 * 1000);
  long c1 = clock64();
  r[0] = c0; r[1] = c1; r[2] = t0; r[3] = t1;
}

/* the clock frequency of the GPU (SM cycles per second).
   (the cycle counters of different SMs are not synchronized, so we
   cannot just read one before and after gemm) */
static double gpu_clock_hz(void) {
  long * r_dev;
  long r[4];
  check_cuda(cudaMalloc((void **)&r_dev, sizeof(r)), "cudaMalloc");
  clock_kernel<<<1,1>>>(r_dev);
  gpu_sync();
  check_cuda(cudaMemcpy(r, r_dev, sizeof(r), cudaMemcpyDeviceToHost), "cudaMemcpy");
  check_cuda(cudaFree(r_dev), "cudaFree");
  return (r[1] - r[0]) / ((r[3] - r[2]) * 1.0e-9);
}

/*** else */
#include <unistd.h>
#include <sys/syscall.h>
#include <linux/perf_event.h>
#include "mm_cxx.h"

/* the number of CPU core cycles this thread has executed so far
   (the hardware performance counter, via perf_event_open) */
static long get_cpu_cycles(void) {
  static int fd = -1;
  if (fd == -1) {
    struct perf_event_attr pe;
    memset(&pe, 0, sizeof(pe));
    pe.type = PERF_TYPE_HARDWARE;
    pe.size = sizeof(pe);
    pe.config = PERF_COUNT_HW_CPU_CYCLES;
    pe.exclude_kernel = 1;
    pe.exclude_hv = 1;
    fd = syscall(SYS_perf_event_open, &pe, 0, -1, -1, 0);
    if (fd == -1) err(1, "perf_event_open");
  }
  long long c;
  if (read(fd, &c, sizeof(c)) != sizeof(c)) err(1, "read");
  return c;
}

/*** endif */
static double cur_time() {
  struct timespec ts[1];
  clock_gettime(CLOCK_REALTIME, ts);
  return ts->tv_sec + ts->tv_nsec * 1.0e-9;
}

/* initialize elements with random numbers in [0,1) */
static void rand_init(matrix A, unsigned short rg[3]) {
  for (idx_t i = 0; i < A.M; i++) {
    for (idx_t j = 0; j < A.N; j++) {
      A(i,j) = erand48(rg);
    }
  }
}

int main(int argc, char ** argv) {
  int i = 1;
  const long M = (argc > i ? atol(argv[i]) :  32); i++;
  const long N = (argc > i ? atol(argv[i]) :  32); i++;
  const long K = (argc > i ? atol(argv[i]) : 192); i++;
/*** if GPU */
  const long approx_fmas = (argc > i ? atol(argv[i]) : 100L * 1000L * 1000L); i++;
/*** else */
  const long approx_fmas = (argc > i ? atol(argv[i]) : 1000L * 1000L * 1000L); i++;
/*** endif */
  const long chk  = (argc > i ? atol(argv[i]) : 5); i++;
  const long seed = (argc > i ? atol(argv[i]) : 76843802738543); i++;

  matrix A(M, K);
  matrix B(K, N);
  matrix C(M, N);
  unsigned short rg[3] = { (unsigned short)((seed >> 32) & 65535),
                           (unsigned short)((seed >> 16) & 65535),
                           (unsigned short)((seed >>  0) & 65535) };
  rand_init(A, rg);
  rand_init(B, rg);
  rand_init(C, rg);

  /* first, check the result of a single C += A * B for some elements */
  matrix C0(M, N);
  for (idx_t i = 0; i < M; i++) {
    for (idx_t j = 0; j < N; j++) {
      C0(i,j) = C(i,j);
    }
  }
  gemm(A, B, C);
/*** if GPU */
  gpu_sync();
/*** endif */
  printf("=== checking results of randomly picked %ld elements ===\n", chk);
  int ok = 1;
  for (long c = 0; c < chk; c++) {
    long i = nrand48(rg) % M;
    long j = nrand48(rg) % N;
    double s = C0(i,j);
    for (long k = 0; k < K; k++) {
      s += A(i,k) * (double)B(k,j);
    }
    double rel_err = fabs(C(i,j) - s) / s;
    printf("C(%ld,%ld) = %f, correct = %f, relative error = %.2e\n",
           i, j, C(i,j), s, rel_err);
    if (rel_err > 1.0e-4) ok = 0;
  }
  printf("%s\n", (ok ? "OK" : "NG (the result is wrong)"));

  /* then measure the performance of repeating it many times */
  const long fmas = M * N * K;
  const long repeat = (approx_fmas + fmas - 1) / fmas;
  const long fmas_total = fmas * repeat;
  printf("M = %ld, N = %ld, K = %ld (%ld bytes in total)\n",
         M, N, K, (M * K + K * N + M * N) * (long)sizeof(float));
  printf("repeat C += A * B %ld times (%ld FMAs) ... ", repeat, fmas_total);
  fflush(stdout);
  double t0 = cur_time();
/*** if GPU */
  for (long r = 0; r < repeat; r++) {
    gemm(A, B, C);
  }
  gpu_sync();
  double t1 = cur_time();
  printf("done\n");
  /* GPU cycles = elapsed time x GPU clock (measured right after,
     so that it is the clock while the GPU is busy) */
  double hz = gpu_clock_hz();
  double cycles = (t1 - t0) * hz;
  printf("%.0f GPU cycles (%.3f sec x %.3f GHz)\n", cycles, t1 - t0, hz * 1.0e-9);
/*** else */
  long c0 = get_cpu_cycles();
  for (long r = 0; r < repeat; r++) {
    gemm(A, B, C);
  }
  long c1 = get_cpu_cycles();
  double t1 = cur_time();
  printf("done\n");
  double cycles = c1 - c0;
  printf("%.0f cycles (%.3f sec)\n", cycles, t1 - t0);
/*** endif */
  /* make sure a call takes much longer than the overhead of calling
     gemm (on the GPU, it includes launching a kernel, a few microseconds) */
  printf("%.1f us per call (%ld calls)\n", (t1 - t0) / repeat * 1.0e6, repeat);
/*** if GPU */
  printf("%.3f FMAs/cycle (GPU)\n", fmas_total / cycles);
/*** else */
  printf("%.3f FMAs/cycle\n", fmas_total / cycles);
/*** endif */
  return 0;
}
