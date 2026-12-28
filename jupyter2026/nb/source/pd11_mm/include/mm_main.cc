/* mm_main.cc : main function of the matrix multiply exercise
   (you do not have to read it) */
#include <err.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <sys/syscall.h>
#include <linux/perf_event.h>
#include "mm.h"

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
  const long approx_fmas = (argc > i ? atol(argv[i]) : 1000L * 1000L * 1000L); i++;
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
  long c0 = get_cpu_cycles();
  for (long r = 0; r < repeat; r++) {
    gemm(A, B, C);
  }
  long c1 = get_cpu_cycles();
  double t1 = cur_time();
  printf("done\n");
  printf("%ld cycles, %.3f sec\n", c1 - c0, t1 - t0);
  printf("%.3f FMAs/cycle\n", fmas_total / (double)(c1 - c0));
  return 0;
}
