/* mm.h : matrix type and vector type shared by mm_main.cc and mm_xxx.cc */
#pragma once
#include <assert.h>
#include <stdlib.h>

typedef long idx_t;

/* a vector of floats (4 floats on Grace) */
typedef float floatv __attribute__((vector_size(16), __may_alias__, aligned(sizeof(float))));
enum { L = sizeof(floatv) / sizeof(float) };

/* an M x N matrix of floats, stored row by row
   (A(i,j) is at a[i * N + j]) */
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
  /* A(i,j) : the element at row i, column j */
  float& operator() (idx_t i, idx_t j) {
    return a[i * N + j];
  }
  /* A.V(i,j) : the vector of L elements A(i,j), A(i,j+1), ..., A(i,j+L-1).
     you can also assign to it, e.g., A.V(i,j) = ... */
  floatv& V(idx_t i, idx_t j) {
    return *((floatv *)&a[i * N + j]);
  }
};

void gemm(matrix A, matrix B, matrix C);
