/*** com GPU 0 : mm_cxx.h (CPU) */
/*** com GPU 1 : mm_cuda.h (GPU, CUDA) */
/*** if GPU */
/* mm_cuda.h : matrix type shared by mm_main_cuda.cu and mm_xxx_cuda.cu */
/*** else */
/* mm_cxx.h : matrix type and vector type shared by mm_main_cxx.cc and mm_xxx_cxx.cc */
/*** endif */
#pragma once
#include <assert.h>
#include <stdlib.h>

typedef long idx_t;

/*** if GPU == 0 */
/* a vector of floats (4 floats on Grace) */
typedef float floatv __attribute__((vector_size(16), __may_alias__, aligned(sizeof(float))));
enum { L = sizeof(floatv) / sizeof(float) };

/*** endif */
/* an M x N matrix of floats, stored row by row
/*** if GPU */
   (A(i,j) is at a[i * N + j]).
   the elements are allocated with plain malloc; on Grace Hopper, the GPU
   can access memory allocated by malloc, so a kernel can take a matrix
   as an argument (by value) and access its elements with A(i,j) */
/*** else */
   (A(i,j) is at a[i * N + j]) */
/*** endif */
struct matrix {
  idx_t M;                      // number of rows
  idx_t N;                      // number of columns
  float * a;                    // M * N elements
  matrix(idx_t M_, idx_t N_) {
    M = M_;
    N = N_;
    a = (float *)malloc(sizeof(float) * M * N);
    assert(a);
  }
/*** if GPU */
  /* A(i,j) : the element at row i, column j (both on the CPU and on the GPU) */
  __host__ __device__ float& operator() (idx_t i, idx_t j) {
    return a[i * N + j];
  }
/*** else */
  /* A(i,j) : the element at row i, column j */
  float& operator() (idx_t i, idx_t j) {
    return a[i * N + j];
  }
  /* A.V(i,j) : the vector of L elements A(i,j), A(i,j+1), ..., A(i,j+L-1).
     you can also assign to it, e.g., A.V(i,j) = ... */
  floatv& V(idx_t i, idx_t j) {
    return *((floatv *)&a[i * N + j]);
  }
/*** endif */
};

/*** if GPU */
/* a host function that launches the kernel(s) computing C += A * B.
   it does not have to wait for them to finish (the caller does) */
/*** endif */
void gemm(matrix A, matrix B, matrix C);
