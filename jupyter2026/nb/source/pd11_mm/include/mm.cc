/*** com VER 1 : baseline (mm_basic_cxx.cc) */
/*** com VER 2 : SIMD (mm_simd_cxx.cc) */
/*** com VER 3 : SIMD + bM rows of C at a time (mm_ilp_cxx.cc) */
/*** com VER 4 : SIMD + bM x bN block of C at a time (mm_block_cxx.cc) */
/*** com VER 5 : VER 4 + load four elements of A at once (mm_fast_cxx.cc) */
#include "mm_cxx.h"

/* C += A * B
   A : M x K, B : K x N, C : M x N */
/*** if VER == 1 */
void gemm(matrix A, matrix B, matrix C) {
  idx_t M = C.M;
  idx_t N = C.N;
  idx_t K = A.N;
  for (idx_t i = 0; i < M; i++) {
    for (idx_t j = 0; j < N; j++) {
      float c = C(i,j);
      asm volatile("// ========== loop begins ==========");
      for (idx_t k = 0; k < K; k++) {
        c += A(i,k) * B(k,j);
      }
      asm volatile("// ---------- loop ends ----------");
      C(i,j) = c;
    }
  }
}
/*** elif VER == 2 */
void gemm(matrix A, matrix B, matrix C) {
  idx_t M = C.M;
  idx_t N = C.N;
  idx_t K = A.N;
  assert(N % L == 0);
  for (idx_t i = 0; i < M; i++) {
    for (idx_t j = 0; j < N; j += L) {
      floatv c = C.V(i,j);      // C(i,j:j+L)
      asm volatile("// ========== loop begins ==========");
      for (idx_t k = 0; k < K; k++) {
        c += A(i,k) * B.V(k,j); // C(i,j:j+L) += A(i,k) * B(k,j:j+L)
      }
      asm volatile("// ---------- loop ends ----------");
      C.V(i,j) = c;
    }
  }
}
/*** elif VER == 3 */
void gemm(matrix A, matrix B, matrix C) {
  const idx_t bM = 16;          // the number of rows updated at a time
  idx_t M = C.M;
  idx_t N = C.N;
  idx_t K = A.N;
  assert(M % bM == 0);
  assert(N % L == 0);
  for (idx_t i = 0; i < M; i += bM) {
    for (idx_t j = 0; j < N; j += L) {
      floatv c[bM];             // C(i:i+bM,j:j+L)
      for (idx_t di = 0; di < bM; di++) {
        c[di] = C.V(i+di,j);
      }
      asm volatile("// ========== loop begins ==========");
      for (idx_t k = 0; k < K; k++) {
        floatv b = B.V(k,j);
        for (idx_t di = 0; di < bM; di++) {
          c[di] += A(i+di,k) * b;
        }
      }
      asm volatile("// ---------- loop ends ----------");
      for (idx_t di = 0; di < bM; di++) {
        C.V(i+di,j) = c[di];
      }
    }
  }
}
/*** elif VER == 4 */
void gemm(matrix A, matrix B, matrix C) {
  const idx_t bM = 8;           // the number of rows updated at a time
  const idx_t bN = 2;           // the number of vectors in a row updated at a time
  idx_t M = C.M;
  idx_t N = C.N;
  idx_t K = A.N;
  assert(M % bM == 0);
  assert(N % (bN * L) == 0);
  for (idx_t i = 0; i < M; i += bM) {
    for (idx_t j = 0; j < N; j += bN * L) {
      floatv c[bM][bN];         // C(i:i+bM,j:j+bN*L)
      for (idx_t di = 0; di < bM; di++) {
        for (idx_t dj = 0; dj < bN; dj++) {
          c[di][dj] = C.V(i+di,j+dj*L);
        }
      }
      asm volatile("// ========== loop begins ==========");
      for (idx_t k = 0; k < K; k++) {
        floatv b[bN];
        for (idx_t dj = 0; dj < bN; dj++) {
          b[dj] = B.V(k,j+dj*L);
        }
        for (idx_t di = 0; di < bM; di++) {
          float a = A(i+di,k);
          for (idx_t dj = 0; dj < bN; dj++) {
            c[di][dj] += a * b[dj];
          }
        }
      }
      asm volatile("// ---------- loop ends ----------");
      for (idx_t di = 0; di < bM; di++) {
        for (idx_t dj = 0; dj < bN; dj++) {
          C.V(i+di,j+dj*L) = c[di][dj];
        }
      }
    }
  }
}
/*** elif VER == 5 */
void gemm(matrix A, matrix B, matrix C) {
  const idx_t bM = 8;           // the number of rows updated at a time
  const idx_t bN = 2;           // the number of vectors in a row updated at a time
  idx_t M = C.M;
  idx_t N = C.N;
  idx_t K = A.N;
  assert(M % bM == 0);
  assert(N % (bN * L) == 0);
  assert(K % L == 0);
  for (idx_t i = 0; i < M; i += bM) {
    for (idx_t j = 0; j < N; j += bN * L) {
      floatv c[bM][bN];         // C(i:i+bM,j:j+bN*L)
      for (idx_t di = 0; di < bM; di++) {
        for (idx_t dj = 0; dj < bN; dj++) {
          c[di][dj] = C.V(i+di,j+dj*L);
        }
      }
      asm volatile("// ========== loop begins ==========");
      for (idx_t k = 0; k < K; k += L) {
        // load A(i+di,k:k+L) with a single vector load
        floatv a[bM];
        for (idx_t di = 0; di < bM; di++) {
          a[di] = A.V(i+di,k);
        }
        for (idx_t dk = 0; dk < L; dk++) {
          floatv b[bN];
          for (idx_t dj = 0; dj < bN; dj++) {
            b[dj] = B.V(k+dk,j+dj*L);
          }
          for (idx_t di = 0; di < bM; di++) {
            for (idx_t dj = 0; dj < bN; dj++) {
              c[di][dj] += a[di][dk] * b[dj];
            }
          }
        }
      }
      asm volatile("// ---------- loop ends ----------");
      for (idx_t di = 0; di < bM; di++) {
        for (idx_t dj = 0; dj < bN; dj++) {
          C.V(i+di,j+dj*L) = c[di][dj];
        }
      }
    }
  }
}
/*** endif */
