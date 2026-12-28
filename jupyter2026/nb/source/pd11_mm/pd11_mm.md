#* Putting SIMD and ILP to Work

<!--- md w --->

Enter your name and student ID.

 * Name:
 * Student ID:

<!--- end md --->

# Introduction

* in the previous notebook, we saw that a single core of Grace can execute up to four SIMD FMA instructions (16 FMAs on floats) per cycle, but only when it is given enough _independent_ instructions
* in this notebook, you apply them to a real problem, a matrix multiply, on two processors
  1. a single core of Grace (CPU), where the goal is to approach its peak performance (16 FMAs per cycle)
  1. a single SM of H100 (GPU), where the goal is to approach its peak performance (128 FMAs per cycle)
* both are done step by step; in each step, you modify the code of the previous step and measure how much faster it gets

# How to work on this notebook

* read text, modify cells if necessary, and execute them
* many cells can be executed without modifying them
* cells that need your work are typically preceded by <font color="green">text colored green explaining what you need to do</font>
* problems with non-trivial work have a section header starting with <font color="green">"Problem X :"</font>
* you may find it easier to work on the code outside the browser (in a terminal, with your favorite editor); if you do so, be careful not to overwrite your file by executing the `%%writefile` cell, and paste the code back into the cell when you are done

# Jupyter AI

* you can ask Jupyter AI when you need help
* open [pd11_mm.chat](pd11_mm.chat) in this folder
* choose `OpenCode` in Persona Chooser
* you can try several models, but `LiteLLM (taulec)/GPT-5.3 Codex (UTokyo Azure)` is recommended for now
* it is instructed to help you but not to give you answers to exercise problems directly; do not try to circumvent it

# Setting up compilers

* the setup is the same as the one we used for OpenMP

<!--- code w kernel=python --->
%%bash
module purge && module load nvidia/25.9 && PATH=/work/gt81/share/env/llvm/bin:$PATH
<!--- end code --->

# Matrix multiply

* we compute $C \mathrel{+}= A B$, where
  * $A$ : an $M \times K$ matrix
  * $B$ : a $K \times N$ matrix
  * $C$ : an $M \times N$ matrix
* the matrices are small enough to fit in the (L1) cache (by default $M = N = 32$ and $K = 192$, 32KB in total), and the program repeats the multiplication many times
* this way, we can focus on SIMD and ILP, without worrying about the cost of memory accesses, which becomes important for larger matrices (the topic of a later lecture)
* the peak performance of a Grace core is 16 FMAs on floats per cycle (four SIMD FMA instructions on four floats each); let's see how close to it we can get

# CPU

## The program

* `mm_cxx.h` defines the matrix type; `A(i,j)` is the element at row `i` and column `j`, and `A.V(i,j)` is the vector of four elements `A(i,j)`, ..., `A(i,j+3)`, of type `floatv`, the vector type we used in the previous notebook

<!--- code w kernel=python --->
%%writefile mm_cxx.h
<!--- exec-include ./mk_version.py -D GPU=0 nb/source/pd11_mm/include/mm.h --->
<!--- end code --->

* `mm_main_cxx.cc` makes the matrices, calls `gemm(A, B, C)` many times, and shows the performance (FMAs per cycle) and whether the result is correct; you do not have to read it

<!--- code w kernel=python --->
%%writefile mm_main_cxx.cc
<!--- exec-include ./mk_version.py -D GPU=0 nb/source/pd11_mm/include/mm_main.cc --->
<!--- end code --->

## Step 1: The textbook code

* this is the textbook matrix multiply
* the innermost loop computes the dot product of row `i` of $A$ and column `j` of $B$ in a variable `c`

<!--- code w kernel=python --->
%%writefile mm_basic_cxx.cc
<!--- exec-include ./mk_version.py -D VER=1 nb/source/pd11_mm/include/mm.cc --->
<!--- end code --->

* compile it
* `-fno-vectorize` keeps the compiler from vectorizing the innermost loop (it would otherwise vectorize it with an instruction that adds the elements of a vector to `c` one by one, which makes the baseline harder to understand)

<!--- code w kernel=python points=1 --->
%%bash
module purge && module load nvidia/25.9 && PATH=/work/gt81/share/env/llvm/bin:$PATH
clang++ -Wall -O3 -mcpu=neoverse-v2 -fno-vectorize mm_basic_cxx.cc mm_main_cxx.cc -o mm_basic_cxx
<!--- end code --->

* and run it; the first three parameters are $M$, $N$, and $K$ (all optional)

<!--- code w kernel=python points=1 --->
%%bash
./mm_basic_cxx
<!--- end code --->

* the program first performs `C += A * B` once and checks some elements of the result; make sure it says `OK` (the relative errors are not exactly zero, because the order of additions differs from that of the checking code)
* also look at the assembly code of the innermost loop

<!--- code w kernel=python points=1 --->
%%bash
module purge && module load nvidia/25.9 && PATH=/work/gt81/share/env/llvm/bin:$PATH
clang++ -Wall -O3 -mcpu=neoverse-v2 -fno-vectorize -S mm_basic_cxx.cc
cat mm_basic_cxx.s
<!--- end code --->

<!--- code w kernel=python --->
import vis_asm
vis_asm.vis_asm_file("mm_basic_cxx.s")
<!--- end code --->

#*P Explain the performance of the baseline

* <font color="green">measure how many cycles an iteration of the innermost loop takes, and explain it based on the assembly code of the innermost loop</font>
* an iteration of the innermost loop performs one FMA, so cycles per iteration = 1 / (FMAs/cycle)
* hints:
  * which instructions form a chain of dependencies in the innermost loop?
  * the latency of an FMA instruction was 4 cycles in the previous notebook, but there, the chain went through the _multiplicand_ (`x = a * x + b`); here the chain goes through the _addend_ (`c = A(i,k) * B(k,j) + c`); recall what llvm-mca said about the latency of passing a result to the addend of the next FMA
  * to see the latency of the innermost loop alone, run it with $M = N = 1$ and a large $K$ (e.g., `./mm_basic_cxx 1 1 8192`), so that the program does almost nothing other than the innermost loop
  * with the default sizes, the result is slightly better than what the latency suggests; why could that be?

<!--- code w kernel=python points=1 --->
%%bash
./mm_basic_cxx 1 1 8192
<!--- end code --->

<!--- md w points=1 --->
<font color="green">WRITE YOUR ANSWER HERE (double click on the cell to edit)</font>

* the chain of dependencies :
* the expected cycles per iteration :
* the measured cycles per iteration (`./mm_basic_cxx 1 1 8192`) :
* why the default sizes are slightly faster :

<!--- end md --->

<!--- md label=ans --->
_<font color="green">Example answer:</font>_

* the innermost loop is a chain of `fmadd s0, ..., s0` (`c = A(i,k) * B(k,j) + c`), in which each `fmadd` needs `c` computed by the previous one
* passing a result to the addend of the next FMA takes 2 cycles (not 4) on Neoverse V2, so an iteration takes 2 cycles, i.e., 0.5 FMAs/cycle; `./mm_basic_cxx 1 1 8192` shows almost exactly 0.5
* with the default sizes, the processor starts the next innermost loop (the next `j`, which is independent) before the current one finishes, so the chains of two consecutive loops overlap a little

<!--- end md --->

## The goal and how to get there

- peak performance is 16 FMAs, or more precisely 4 SIMD FMAs/cycle
- the basic strategy is apply SIMD (to get 4x speedup or get 0.5 SIMD FMAs/cycle) and get another 8x speedup by ILP

## Step 2: SIMD

* now let's use SIMD instructions
* the peak performance (16 FMAs/cycle) assumes SIMD instructions on four floats each; without SIMD, the best we could achieve is 4 FMAs/cycle

#*P Vectorize the matrix multiply

* <font color="green">modify the code below (now the same as the baseline) so that it computes four elements of $C$ at a time with SIMD instructions (vectors of type `floatv`)</font>
* think about which of the three loops (`i`, `j`, or `k`) to vectorize; you want each iteration to be "the same operation on four consecutive elements"
* you may assume that the matrix sizes are convenient, e.g., $N$ is a multiple of `L` (= 4), so that you do not have to deal with the remainder iterations
* `A.V(i,j)` (and `B.V(i,j)`, `C.V(i,j)`) gives you a vector of four consecutive elements in a row; an arithmetic between a scalar and a vector (e.g., `A(i,k) * B.V(k,j)`) operates on each element of the vector

<!--- code w kernel=python points=1 --->
%%writefile mm_simd_cxx.cc
<!--- exec-include ./mk_version.py -D VER=1 nb/source/pd11_mm/include/mm.cc --->
<!--- end code --->

<!--- md label=ans --->
_<font color="green">Example answer:</font>_
<!--- end md --->
<!--- code w kernel=python label=ans --->
%%writefile mm_simd_cxx.cc
<!--- exec-include ./mk_version.py -D VER=2 nb/source/pd11_mm/include/mm.cc --->
<!--- end code --->

<!--- code w kernel=python points=1 --->
%%bash
module purge && module load nvidia/25.9 && PATH=/work/gt81/share/env/llvm/bin:$PATH
clang++ -Wall -O3 -mcpu=neoverse-v2 mm_simd_cxx.cc mm_main_cxx.cc -o mm_simd_cxx
<!--- end code --->

<!--- code w kernel=python points=1 --->
%%bash
./mm_simd_cxx
./mm_simd_cxx 1 4 8192
<!--- end code --->

* make sure the result is `OK`
* look at the assembly code and confirm that the innermost loop now uses `fmla` instructions on vectors (`v0.4s`); you will see something like `fmla v0.4s, v1.4s, v2.s[0]`, which multiplies a vector (`v1`) by one element of another vector (`v2.s[0]`, here `A(i,k)`) and adds the result to `v0`

<!--- code w kernel=python points=1 --->
%%bash
module purge && module load nvidia/25.9 && PATH=/work/gt81/share/env/llvm/bin:$PATH
clang++ -Wall -O3 -mcpu=neoverse-v2 -S mm_simd_cxx.cc
cat mm_simd_cxx.s
<!--- end code --->

<!--- code w kernel=python --->
import vis_asm
vis_asm.vis_asm_file("mm_simd_cxx.s")
<!--- end code --->

* note that `c += A(i,k) * B.V(k,j)` (accumulating into `c`) is exactly what NEON `fmla` does (it overwrites the addend), so the extra `mov` we saw in the previous notebook is not necessary here

#*P Compare SIMD with the baseline

* <font color="green">compare the cycles per iteration of the innermost loop and the FMAs/cycle of `./mm_simd_cxx 1 4 8192` with those of `./mm_basic_cxx 1 1 8192`, and explain the result</font>

<!--- md w points=1 --->
<font color="green">WRITE YOUR ANSWER HERE (double click on the cell to edit)</font>

* cycles per iteration (baseline / SIMD) :
* FMAs/cycle (baseline / SIMD) :
* explanation :

<!--- end md --->

<!--- md label=ans --->
_<font color="green">Example answer:</font>_

* an iteration takes 2 cycles in both versions, because the innermost loop is still a chain of FMAs through the addend (`fmla v0.4s, ..., ...` updates `v0` every iteration)
* an iteration now performs four FMAs (one `fmla` on four floats), so the performance is exactly four times as high (about 2.0 FMAs/cycle vs 0.5)

<!--- end md --->

## Step 3: Increase ILP by updating several vectors of $C$ at a time

* the innermost loop is still limited by the latency of a chain of FMAs (2 cycles per `fmla`), whereas the processor can execute four `fmla`s every cycle
* to keep the four SIMD units busy, we need at least 2 $\times$ 4 = 8 independent `fmla`s in flight
* there are plenty of them: the elements of $C$ in different rows (or columns) are independent of each other
* so let's update a `bM` $\times$ `bN` block of $C$ (`bM` rows, `bN` vectors in each row) at the same time, keeping it in `bM` $\times$ `bN` vector variables, like this

```
for (i = 0; i < M; i += bM)
  for (j = 0; j < N; j += bN * L)
    c[0:bM][0:bN] = C(i:i+bM, j:j+bN*L)
    for (k = 0; k < K; k++)
      for (di = 0; di < bM; di++)
        for (dj = 0; dj < bN; dj++)
          c[di][dj] += A(i+di,k) * B(k,j+dj*L:j+dj*L+L)
    C(i:i+bM, j:j+bN*L) = c[0:bM][0:bN]
```

* `bN` = 1 means updating `bM` rows of a single column of vectors

#*P Update several vectors of $C$ at a time

* <font color="green">modify the code below (now the same as the baseline; you may start from your SIMD version instead) so that the innermost loop updates a `bM` $\times$ `bN` block of $C$; try several choices of `bM` and `bN` with `bM` $\times$ `bN` $\geq$ 8 (e.g., 16 $\times$ 1, 8 $\times$ 2, 4 $\times$ 4, 2 $\times$ 8)</font>
* keep the block in a local array (e.g., `floatv c[bM][bN];`) and make `bM` and `bN` constants (e.g., `const idx_t bM = 8;`), so that the compiler can fully unroll the loops over `di` and `dj` and keep the block in registers
* the block and the vectors of $B$ must fit in the 32 vector registers (`bM` $\times$ `bN` $+$ `bN` $+$ a few $\leq$ 32)
* you may assume $M$ is a multiple of `bM` and $N$ a multiple of `bN * L`; change the matrix sizes given to `./mm_ilp_cxx` accordingly if necessary

<!--- code w kernel=python points=1 --->
%%writefile mm_ilp_cxx.cc
<!--- exec-include ./mk_version.py -D VER=1 nb/source/pd11_mm/include/mm.cc --->
<!--- end code --->

<!--- md label=ans --->
_<font color="green">Example answer:</font>_
<!--- end md --->
<!--- code w kernel=python label=ans --->
%%writefile mm_ilp_cxx.cc
<!--- exec-include ./mk_version.py -D VER=4 nb/source/pd11_mm/include/mm.cc --->
<!--- end code --->

<!--- code w kernel=python points=1 --->
%%bash
module purge && module load nvidia/25.9 && PATH=/work/gt81/share/env/llvm/bin:$PATH
clang++ -Wall -O3 -mcpu=neoverse-v2 mm_ilp_cxx.cc mm_main_cxx.cc -o mm_ilp_cxx
<!--- end code --->

<!--- code w kernel=python points=1 --->
%%bash
./mm_ilp_cxx
<!--- end code --->

<font color="green">write the FMAs/cycle you obtained for each choice of `bM` and `bN`</font>

<!--- md w points=1 --->
<font color="green">WRITE YOUR ANSWER HERE (double click on the cell to edit)</font>

| `bM` | `bN` | FMAs/cycle |
|------|------|------------|
|      |      |            |
|      |      |            |
|      |      |            |

<!--- end md --->

* you will observe a significant improvement over SIMD, but the performance stays around 8 FMAs/cycle (about 6.5-10, depending on `bM` and `bN`), only half of the peak, no matter which block you choose
* the latency is no longer the problem (there are at least 8 independent `fmla`s), so something else limits the performance; the next step finds out what

## Step 4: Analyze the innermost loop with llvm-mca

* [llvm-mca](https://llvm.org/docs/CommandGuide/llvm-mca.html) (Machine Code Analyzer) takes a sequence of instructions and simulates how a processor executes it repeatedly, based on a model of the processor (which execution units each instruction uses, how many cycles it takes, etc.)
* it shows how many cycles an iteration of the loop is expected to take and how busy each execution unit is, which tells you what limits the performance
* always give `-mcpu=neoverse-v2`; without it, llvm-mca uses a model of a different processor and its predictions make no sense for Grace
* first, look at the assembly code of your Step 3 version

<!--- code w kernel=python points=1 --->
%%bash
module purge && module load nvidia/25.9 && PATH=/work/gt81/share/env/llvm/bin:$PATH
clang++ -Wall -O3 -mcpu=neoverse-v2 -S mm_ilp_cxx.cc
cat mm_ilp_cxx.s
<!--- end code --->

<!--- code w kernel=python --->
import vis_asm
vis_asm.vis_asm_file("mm_ilp_cxx.s")
<!--- end code --->

<font color="green">copy the innermost loop of `mm_ilp_cxx.s` (from its label like `.LBB0_7:` to the branch back to it, like `b.ne .LBB0_7`) into the cell below, replacing the line `... paste ... here ...`, and run llvm-mca on it</font>

<!--- code w kernel=python points=1 --->
%%writefile mm_ilp_cxx_loop.s
// LLVM-MCA-BEGIN

  ... paste the innermost loop of mm_ilp_cxx.s here ...

// LLVM-MCA-END
<!--- end code --->

<!--- code w kernel=python points=1 --->
%%bash
module purge && module load nvidia/25.9 && PATH=/work/gt81/share/env/llvm/bin:$PATH
llvm-mca -mcpu=neoverse-v2 -iterations=100 mm_ilp_cxx_loop.s
<!--- end code --->

* how to read the output
  * `Total Cycles` divided by the number of iterations (100) is the predicted number of cycles per iteration of the loop
  * `Resource pressure per iteration` shows how many cycles each execution unit is busy in an iteration; `V2UnitV0`-`V2UnitV3` are the four SIMD units (which execute `fmla`s), `V2UnitL01` (two units) and `V2UnitL2` are the load units
  * `Resource pressure by instruction` shows which units each instruction uses
  * `uOps Per Cycle` close to `Dispatch Width` means the processor cannot even put the instructions (more precisely, the micro-operations they are split into) into execution fast enough
* llvm-mca is a model, so its predictions do not always match the measurements exactly, but it shows you where to look

#*P Why does it stop at about 8 FMAs/cycle?

* <font color="green">for one or two of your choices of `bM` and `bN`, count the instructions in the innermost loop: how many `fmla`s, how many loads of each kind (`ldr`, `ldp`, `ld1r`, ...), and how many other instructions are there per iteration?</font>
* <font color="green">compare the cycles per iteration predicted by llvm-mca with the measurement (cycles per iteration = `bM` $\times$ `bN` $\times$ 4 / (FMAs/cycle))</font>
* <font color="green">explain what limits the performance, using `Resource pressure per iteration`</font>

<!--- md w points=1 --->
<font color="green">WRITE YOUR ANSWER HERE (double click on the cell to edit)</font>

* `bM` and `bN` :
* the number of `fmla`s / loads / other instructions per iteration :
* cycles per iteration (llvm-mca / measured) :
* what limits the performance :

<!--- end md --->

<!--- md label=ans --->
_<font color="green">Example answer:</font>_

* with `bM` = 8 and `bN` = 2, an iteration has 35 instructions: 16 `fmla`s, 7 `ld1r`s and 1 `ldr` (elements of $A$), 1 `ldp` of two vectors of $B$, 2 `ldp`s reloading addresses and sizes of the matrices, and 8 others (address calculations, loop control)
* llvm-mca predicts about 9.2 cycles per iteration (16 $\times$ 4 / 9.2 $\approx$ 7 FMAs/cycle); the measurement is about 8.7 cycles (7.4 FMAs/cycle)
* `ld1r` ("load one element and replicate it to all lanes") uses not only a load unit but also one of the SIMD units, so the four SIMD units execute 16 `fmla`s _and_ 7 `ld1r`s (5.75 cycles per iteration each)
* on top of that, `uOps Per Cycle` (5.8) is almost the `Dispatch Width` (6): the loop has too many instructions (and micro-operations) other than `fmla`s, and the processor cannot issue them fast enough to execute four `fmla`s every cycle
* with `bN` = 1 (e.g., 16 $\times$ 1), the elements of $A$ are loaded with `ldr`s instead, and the loads (16 elements of $A$ and one vector of $B$ for 16 `fmla`s) keep the load units busy
* to approach the peak, the innermost loop must consist almost only of `fmla`s: fewer loads per `fmla`, no `ld1r`, and as few other instructions as possible

<!--- end md --->

## Step 4: Challenge

#*P Approach the peak

* <font color="green">make the matrix multiply as fast as you can; the goal is to get close to the peak (16 FMAs/cycle) with the default sizes</font>
* use what you learned from llvm-mca in Step 4; look at the assembly code and run llvm-mca on your innermost loop again
* you may assume convenient matrix sizes (state your assumptions in the code with `assert`)

<!--- code w kernel=python points=1 --->
%%writefile mm_fast_cxx.cc
<!--- exec-include ./mk_version.py -D VER=1 nb/source/pd11_mm/include/mm.cc --->
<!--- end code --->

<!--- md label=ans --->
_<font color="green">Example answer:</font>_ (load four elements of a row of $A$ with a single vector load and use each of them with `fmla ..., v.s[dk]`; about 15 FMAs/cycle)
<!--- end md --->
<!--- code w kernel=python label=ans --->
%%writefile mm_fast_cxx.cc
<!--- exec-include ./mk_version.py -D VER=5 nb/source/pd11_mm/include/mm.cc --->
<!--- end code --->

<!--- code w kernel=python points=1 --->
%%bash
module purge && module load nvidia/25.9 && PATH=/work/gt81/share/env/llvm/bin:$PATH
clang++ -Wall -O3 -mcpu=neoverse-v2 mm_fast_cxx.cc mm_main_cxx.cc -o mm_fast_cxx
<!--- end code --->

<!--- code w kernel=python points=1 --->
%%bash
./mm_fast_cxx
<!--- end code --->

<!--- code w kernel=python points=1 --->
%%bash
module purge && module load nvidia/25.9 && PATH=/work/gt81/share/env/llvm/bin:$PATH
clang++ -Wall -O3 -mcpu=neoverse-v2 -S mm_fast_cxx.cc
cat mm_fast_cxx.s
<!--- end code --->

<!--- code w kernel=python points=1 --->
%%writefile mm_fast_cxx_loop.s
// LLVM-MCA-BEGIN

  ... paste the innermost loop of mm_fast_cxx.s here ...

// LLVM-MCA-END
<!--- end code --->

<!--- code w kernel=python points=1 --->
%%bash
module purge && module load nvidia/25.9 && PATH=/work/gt81/share/env/llvm/bin:$PATH
llvm-mca -mcpu=neoverse-v2 -iterations=100 mm_fast_cxx_loop.s
<!--- end code --->

<!--- md w points=1 --->
<font color="green">WRITE YOUR ANSWER HERE (double click on the cell to edit)</font>

* what you did :
* FMAs/cycle :

<!--- end md --->

#*P Summary of the matrix multiply

* <font color="green">make a table of the performance (FMAs/cycle) of all the versions, and briefly explain what limits the performance of each version</font>

<!--- md w points=1 --->
<font color="green">WRITE YOUR ANSWER HERE (double click on the cell to edit)</font>

| version | FMAs/cycle | what limits the performance |
|---------|------------|-----------------------------|
| baseline | | |
| SIMD | | |
| several vectors of $C$ (`bM` = , `bN` = ) | | |
| challenge | | |

<!--- end md --->

# GPU (CUDA)

* now let's do the same on the GPU (an H100 of Grace Hopper), with CUDA
* to keep the story parallel to the CPU part, we focus on what a _single SM_ (streaming multiprocessor) can do; all the kernels below are launched with a single thread block, which runs on a single SM
* make sure you execute the following cell before executing `%%sub` cells, which run commands on a GPU node

<!--- code w kernel=python --->
%load_ext miyabi
<!--- end code --->

## The program

* `mm_cuda.h` defines the same matrix type as `mm_cxx.h`, except that `A(i,j)` can be used both on the CPU and on the GPU (`__host__ __device__`); there is no vector type
* the elements are allocated with an ordinary `malloc`; on Grace Hopper, the GPU can directly access memory allocated by `malloc`, so we can pass matrices to a kernel and access their elements without copying them

<!--- code w kernel=python --->
%%writefile mm_cuda.h
<!--- exec-include ./mk_version.py -D GPU=1 nb/source/pd11_mm/include/mm.h --->
<!--- end code --->

* `mm_main_cuda.cu` is the same as `mm_main_cxx.cc`, except that
  * `gemm(A, B, C)` is a host function that launches a kernel; `mm_main_cuda.cu` waits for the kernel to finish
  * it reports the performance in FMAs per _GPU_ cycle (more precisely, cycles of an SM), obtained by the elapsed time $\times$ the GPU clock frequency (the clock frequency is measured right after the measurement)
  * the default number of FMAs (the fourth parameter) is $10^8$ instead of $10^9$, as some versions are very slow

<!--- code w kernel=python --->
%%writefile mm_main_cuda.cu
<!--- exec-include ./mk_version.py -D GPU=1 nb/source/pd11_mm/include/mm_main.cc --->
<!--- end code --->

## Step 1: The textbook code

* the same textbook code as the CPU baseline, executed by a single CUDA thread (`<<<1,1>>>`)

<!--- code w kernel=python --->
%%writefile mm_basic_cuda.cu
<!--- exec-include ./mk_version.py -D VER=1 nb/source/pd11_mm/include/mm_cuda.cu --->
<!--- end code --->

<!--- code w kernel=python points=1 --->
%%bash
module purge && module load nvidia/25.9 && PATH=/work/gt81/share/env/llvm/bin:$PATH
nvcc -O3 -arch=sm_90 mm_basic_cuda.cu mm_main_cuda.cu -o mm_basic_cuda
<!--- end code --->

* unlike the CPU part, use the default sizes rather than $M = N = 1$ and a large $K$; on the GPU, `./mm_basic_cuda 1 1 8192` is much slower per iteration (about 0.010 FMAs/cycle, i.e., about 100 cycles per iteration) than the default sizes (about 0.025 FMAs/cycle), so it does not show the innermost loop of the default sizes

<!--- code w kernel=python points=1 --->
%%sub
./mm_basic_cuda
<!--- end code --->

* you will see only about 0.025 FMAs/cycle, that is, an iteration of the innermost loop takes about 40 cycles (cf. 2 cycles on the CPU)
* throughout all the experiments, be mindful about kernel launch overhead
  * the program reports the execution time per call (`us per call`); make sure the kernel launch overhead is negligible compared to it
  * a single kernel launch overhead is typically a few microseconds, but play safe by overestimating it as 10-100 microseconds
  * if a single call takes less than a millisecond, consider making it longer

### How to see the assembly code of a kernel

* like the CPU, the GPU executes machine instructions; NVIDIA calls them _SASS_
* the compiler (`nvcc`) first translates CUDA into an intermediate language called PTX, and then `ptxas` translates PTX into SASS; what the GPU actually executes is SASS, so we look at SASS
* to see SASS, compile the file that has the kernel into a _cubin_ (a GPU binary) and disassemble it with `cuobjdump -sass`

<!--- code w kernel=python points=1 --->
%%bash
module purge && module load nvidia/25.9 && PATH=/work/gt81/share/env/llvm/bin:$PATH
nvcc -O3 -arch=sm_90 -cubin mm_basic_cuda.cu -o mm_basic_cuda.cubin
cuobjdump -sass mm_basic_cuda.cubin
<!--- end code --->

* how to read SASS
  * each line is `/*address*/ instruction ;` followed by its binary encoding (`/* 0x... */`), which you can ignore
  * `R0`, `R1`, ... are registers of a thread (each thread has its own copy); `R18.64` means a pair of registers (`R18`, `R19`) holding a 64-bit value (an address); `RZ` is a register that always reads zero; `P0`, `P1`, ... are predicate (true/false) registers
  * `LDG.E Rd, desc[...][Ra.64+offset]` loads a 4-byte value from global memory at address `Ra.64+offset` into `Rd` (`desc[...]` can be ignored); `LDG.E.128` loads 16 bytes into four consecutive registers
  * `FFMA Rd, Ra, Rb, Rc` computes `Rd = Ra * Rb + Rc`
  * `IMAD`, `IADD3`, `LEA`, `SHF`, ... are integer instructions; most of them here compute addresses; a 64-bit addition takes two of them (e.g., `IADD3` for the lower 32 bits and `IMAD.X` or `IADD3.X` for the upper 32 bits with the carry)
  * `ISETP` compares integers and sets a predicate; `@!P0 BRA addr` jumps to `addr` if `P0` is false; the innermost loop ends with a branch jumping _backward_ to its beginning
  * `.reuse` attached to an operand is a hint to reuse it from a small cache, and can be ignored
* unlike the CPU, a comment inserted with `asm volatile("// ...")` does not survive into SASS, so find the innermost loop by looking for `FFMA`s and the backward branch around them; add `-Xptxas -v` to the `nvcc` command line to see how many registers the kernel uses
* you will find that the compiler unrolled the innermost loop four times, and the instructions look like this (an excerpt, with comments added)

```
LDG.E R21, desc[UR6][R18.64] ;          // B(k,j)
LDG.E R28, desc[UR6][R24.64] ;          // A(i,k)
IADD3 R26, P1, R18, R5, RZ ;            // address of B(k+1,j) (lower 32 bits)
IMAD.X R27, R19, 0x1, R0, P1 ;          //   (upper 32 bits)
LDG.E R18, desc[UR6][R24.64+0x4] ;      // A(i,k+1)
FFMA R21, R21, R28, R8 ;                // c = B(k,j) * A(i,k) + c
LDG.E R8, desc[UR6][R26.64] ;           // B(k+1,j)
IADD3 R28, P1, R26, R5, RZ ;            // address of B(k+2,j)
IMAD.X R29, R27, 0x1, R0, P1 ;
FFMA R8, R8, R18, R21 ;                 // c = B(k+1,j) * A(i,k+1) + c
LDG.E R21, desc[UR6][R28.64] ;          // B(k+2,j)
LDG.E R18, desc[UR6][R24.64+0x8] ;      // A(i,k+2)
FFMA R8, R21, R18, R8 ;                 // c = B(k+2,j) * A(i,k+2) + c
  ...
```

#*P Explain the performance of the GPU baseline

* <font color="green">measure the cycles per iteration of the innermost loop with `./mm_basic_cuda`, and explain why it takes so many cycles, based on SASS</font>
* facts you need
  * a load that hits the L1 cache of an H100 takes more than 20 cycles until its value becomes available (we measured about 23 cycles per iteration of a loop consisting of a load and an addition using its value), much longer than about 4 cycles on Grace
  * an SM issues the instructions of a thread (more precisely, of a warp) _in order_: it does not execute an instruction until all the instructions before it are issued; when an instruction needs a value that is not available yet (e.g., one being loaded), the warp stops there, and none of the instructions after it are issued until the value arrives
  * the CPU, in contrast, finds instructions whose inputs are ready from a window of hundreds of instructions and executes them out of order

<!--- md w points=1 --->
<font color="green">WRITE YOUR ANSWER HERE (double click on the cell to edit)</font>

* the measured cycles per iteration :
* explanation :

<!--- end md --->

<!--- md label=ans --->
_<font color="green">Example answer:</font>_

* `./mm_basic_cuda` shows about 0.025 FMAs/cycle, i.e., about 40 cycles per iteration
* each `FFMA` comes right after the loads of its operands (`A(i,k)` and `B(k,j)`), and has to wait for them (more than 20 cycles, the L1 hit latency)
* the loads of the next iteration come _after_ the `FFMA` in the instruction sequence, so they cannot be issued while the `FFMA` is waiting; as a result, the loads of different iterations hardly overlap, and every iteration pays (almost) the whole latency of a load
* the address calculations (64-bit additions, each of which takes two instructions) and the loop control add a few more cycles
* on the CPU, the processor issues the loads of later iterations long before the `fmadd` of the current iteration finishes (out-of-order execution), so the loads are not visible at all, and only the chain of `fmadd`s matters

<!--- end md --->

## The goal and how to get there

* the peak performance of an SM is 128 FMAs (on floats) per cycle
  * an SM has four warp schedulers (one in each of its four sub-partitions), each of which can issue one instruction of a warp per cycle
  * an `FFMA` instruction of a warp performs 32 FMAs (one for each thread)
  * so, the peak is 4 (warps) $\times$ 32 (threads) = 128 FMAs/cycle, which is achieved only when every scheduler issues an `FFMA` every cycle
* can we get there (or somewhere close) just by increasing the number of threads?
  * a thread block can have at most 1024 threads, so even 1024 threads $\times$ 0.025 FMAs/cycle $\approx$ 25 FMAs/cycle at best (and actually much less, as we will see)
  * with 256 threads, each thread must achieve 128 / 256 = 0.5 FMAs/cycle, i.e., an FMA every _two_ cycles, which is more than 10 times faster than now
  * so, as in the CPU part, we first make a single thread faster and then increase the number of threads
* to make a single thread faster, recall what we learned in Step 1
  * a load takes more than 20 cycles even if it hits the cache
  * as the SM issues instructions in order, iterations of "load a; load b; c += a * b" do not overlap
* the basic strategy is therefore to reorder instructions _by ourselves_, so that a thread first issues many loads of elements of $A$ and $B$, and then many FMAs using them; that is, instead of

```
for k
  c += A(i,k) * B(k,j)
```

we do something like this, which updates a `bM` $\times$ `bN` block of $C$

```
for k
  a[0:bM] = A(i:i+bM, k);   // bM loads
  b[0:bN] = B(k, j:j+bN);   // bN loads
  c[0:bM][0:bN] += a[0:bM] * b[0:bN];  // bM * bN FMAs, independent of each other
```

* loads do not depend on each other, so hopefully many of the (`bM` + `bN`) loads are in progress at the same time, and we pay the latency of a load only once for (`bM` $\times$ `bN`) FMAs
* another concern about the GPU is that a warp can issue at most one instruction per cycle, so the performance is fairly sensitive to the number of instructions other than `FFMA`s
  * for example, the textbook loop executes at least two load instructions for each `FFMA`
  * unlike the CPU, an SM cannot issue multiple instructions (e.g., a load and an FMA) of a warp in a single cycle; a scheduler issues a load in a cycle it does not issue an `FFMA`, so the textbook loop can achieve at most 1/3 of the peak, even ignoring all the other factors
  * the code above has an effect of reducing this overhead, too: it executes (`bM` + `bN`) loads for (`bM` $\times$ `bN`) FMAs

## Step 2: Load first, then compute

#*P Update a block of $C$ at a time

* <font color="green">modify the code below (now the same as the baseline) so that the innermost loop (the loop over `k`) first loads `bM` elements of $A$ and `bN` elements of $B$ into local arrays, and then updates a `bM` $\times$ `bN` block of $C$ kept in a local array</font> 
* keep using a single thread (`<<<1,1>>>`)
* make `bM` and `bN` easily-configurable, compile-time constants, so that the compiler can fully unroll the loops over the block and keep the arrays in registers (a local array whose elements are accessed with non-constant indices is put in memory)
* you may assume $M$ is a multiple of `bM` and $N$ a multiple of `bN`

<!--- code w kernel=python points=1 --->
%%writefile mm_block_cuda.cu
<!--- exec-include ./mk_version.py -D VER=1 nb/source/pd11_mm/include/mm_cuda.cu --->
<!--- end code --->

<!--- md label=ans --->
_<font color="green">Example answer:</font>_
<!--- end md --->
<!--- code w kernel=python label=ans --->
%%writefile mm_block_cuda.cu
<!--- exec-include ./mk_version.py -D VER=2 nb/source/pd11_mm/include/mm_cuda.cu --->
<!--- end code --->

<!--- code w kernel=python points=1 --->
%%bash
module purge && module load nvidia/25.9 && PATH=/work/gt81/share/env/llvm/bin:$PATH
nvcc -O3 -arch=sm_90 -Xptxas -v mm_block_cuda.cu mm_main_cuda.cu -o mm_block_cuda
<!--- end code --->

* use sizes with which each element of $A$ and $B$ is used several times in a call (e.g., $M$ = 2 `bM`, $N$ = 2 `bN`), and a call takes at least about a millisecond (`us per call`)

<!--- code w kernel=python points=1 --->
%%sub
# set them to the bM and bN you set in the source code
M=16
N=16
./mm_block_cuda ${M} ${N} 2048
./mm_block_cuda
<!--- end code --->

* look at SASS and check that the compiler did what we intended

<!--- code w kernel=python points=1 --->
%%bash
module purge && module load nvidia/25.9 && PATH=/work/gt81/share/env/llvm/bin:$PATH
nvcc -O3 -arch=sm_90 -cubin mm_block_cuda.cu -o mm_block_cuda.cubin
cuobjdump -sass mm_block_cuda.cubin
<!--- end code --->

* the innermost loop should look like this (an excerpt, with `bM` = `bN` = 8): `bM` + `bN` `LDG`s come first, followed by `bM` $\times$ `bN` `FFMA`s and a backward branch; the block of $C$ is kept in `bM` $\times$ `bN` registers

```
LDG.E R70, desc[UR22][R6.64] ;          // a[0] = A(i,k)
LDG.E R68, desc[UR22][R4.64] ;          // b[0] = B(k,j)
LDG.E R66, desc[UR22][R4.64+0x4] ;      // b[1] = B(k,j+1)
LDG.E R64, desc[UR22][R4.64+0x8] ;      // b[2] = B(k,j+2)
  ...                                   // (bM + bN = 16 LDGs in total)
FFMA R73, R68, R70, R73 ;               // c[0][0] += b[0] * a[0]
FFMA R71, R70.reuse, R66, R71 ;         // c[0][1] += a[0] * b[1]
FFMA R69, R70.reuse, R64, R69 ;         // c[0][2] += a[0] * b[2]
  ...                                   // (bM * bN = 64 FFMAs in total)
@!P0 BRA 0x810 ;                        // back to the beginning of the loop
```

#*P Examine and explain the performance of the block version

* <font color="green">change `bM` and `bN` and compute the cycles per iteration of the innermost loop (cycles per iteration = `bM` $\times$ `bN` / (FMAs/cycle)); compare it with the cycles you would expect from the number of instructions in the loop</font>

<!--- md w points=1 --->
<font color="green">WRITE YOUR ANSWER HERE (double click on the cell to edit)</font>

* FMAs/cycle and cycles per iteration :
* what you would expect from the number of instructions :
* what limits the performance :

<!--- end md --->

<!--- md label=ans --->
_<font color="green">Example answer:</font>_

* we measured (`./mm_block_cuda` 2`bM` 2`bN` 2048):
  | `bM` $\times$ `bN` | loads | FMAs/cycle | cycles per iteration | cycles per load |
  |---|---|---|---|---|
  | 2 $\times$ 2 | 4 | 0.062 | 65 | 16 |
  | 4 $\times$ 4 | 8 | 0.081 | 198 | 25 |
  | 4 $\times$ 8 | 12 | 0.127 | 252 | 21 |
  | 8 $\times$ 4 | 12 | 0.106 | 302 | 25 |
  | 8 $\times$ 8 | 16 | 0.209 | 306 | 19 |
  | 16 $\times$ 4 | 20 | 0.186 | 344 | 17 |
* `bM` = `bN` = 8 is about eight times faster than the baseline (about 5 cycles per FMA, compared to 40), but still far from 2 cycles per FMA
* if the `bM` + `bN` loads were in progress at the same time, an iteration would take the latency of a load (20-30 cycles) plus the time to issue the instructions of the loop (at most one per cycle; about `bM` + `bN` + `bM` $\times$ `bN` plus a few more), e.g., less than 150 cycles for `bM` = `bN` = 8
* instead, the cycles per iteration grow roughly in proportion to the number of loads (about 20 cycles per load instruction), even though the loads do not depend on each other; a variant with only the 64 `FFMA`s (no loads in the loop) takes about 100 cycles per iteration
* that is, load instructions of a thread do not overlap as much as we hoped (we have not found out why); in any event, the number of load instructions per FMA limits the performance

<!--- end md --->

## Step 3: Increase the number of threads

* now we increase the number of threads in the block
* recall that we need at least four warps (128 threads) to use the four warp schedulers of an SM; more warps are likely to help, because a scheduler can issue instructions of other warps while a warp is waiting for loads
* things to consider:
  + the mapping between threads and matrix elements 
    * consecutive threads are grouped into a warp of 32 threads, in the order where `threadIdx.x` changes fastest (thread `(x, y)` is the `x + y * blockDim.x`-th thread)
    * a load instruction of a warp loads the addresses of all its 32 threads; it is efficient when they are consecutive (or the same), as they fall in a few cache lines (128 bytes each); this is called _coalescing_
  + the number of threads
    * an SM has the 65536 32-bit registers, which are divided among the threads of the block; if a thread uses 128 registers, a block can have at most 65536 / 128 = 512 threads; if you launch more, the launch fails with `too many resources requested for launch` (add `-Xptxas -v` to see how many registers a thread uses)
	* therefore there is a trade off between "a small number of threads each using many registers" vs. "a large number of threads each using small number of registers" (parallelism is not infinite)
    * a thread can have at most 255 registers
* given these constraints, there are many choices, which you should explore
  * the number of threads and the block size (`bM` $\times$ `bN`) of each thread: a larger block means fewer loads per FMA but more registers per thread, hence fewer threads; a smaller block allows more threads
  * for mapping between threads and elements of $C$, for example, along the columns,
    * _block mapping_: each thread updates `bN` consecutive columns (thread `x` updates columns `bN * x`, ..., `bN * x + bN - 1`)
    * _cyclic mapping_: consecutive threads update consecutive columns (thread `x` updates columns `x`, `x + TX`, `x + 2 * TX`, ..., where `TX` is the number of threads in the x direction)
  * and similarly along the rows; which index (`i` or `j`) to assign to `threadIdx.x` also matters

#*P Increase the number of threads

* <font color="green">modify the code below (now the same as the baseline; you may start from your Step 2 version) so that it uses many threads in a block; try several numbers of threads, block sizes, and mappings, and report what you found</font>
* use matrices large enough to give every thread work; $M$ and $N$ must be multiples of the number of rows and columns the whole thread block updates at a time (e.g., `./mm_threads_cuda 256 256 512` for 16 $\times$ 16 threads each updating an 8 $\times$ 8 block)

<!--- code w kernel=python points=1 --->
%%writefile mm_threads_cuda.cu
<!--- exec-include ./mk_version.py -D VER=1 nb/source/pd11_mm/include/mm_cuda.cu --->
<!--- end code --->

<!--- md label=ans --->
_<font color="green">Example answer:</font>_ (16 $\times$ 16 threads, each updating an 8 $\times$ 8 block of $C$ with the cyclic mapping both along rows and columns)
<!--- end md --->
<!--- code w kernel=python label=ans --->
%%writefile mm_threads_cuda.cu
<!--- exec-include ./mk_version.py -D VER=3 nb/source/pd11_mm/include/mm_cuda.cu --->
<!--- end code --->

<!--- code w kernel=python points=1 --->
%%bash
module purge && module load nvidia/25.9 && PATH=/work/gt81/share/env/llvm/bin:$PATH
nvcc -O3 -arch=sm_90 -Xptxas -v mm_threads_cuda.cu mm_main_cuda.cu -o mm_threads_cuda
<!--- end code --->

<!--- code w kernel=python points=1 --->
%%sub
./mm_threads_cuda 256 256 512
<!--- end code --->

<!--- md w points=1 --->
<font color="green">WRITE YOUR ANSWER HERE (double click on the cell to edit)</font>

| threads | `bM` $\times$ `bN` | mapping | FMAs/cycle |
|---------|------------------|---------|------------|
|         |                  |         |            |
|         |                  |         |            |
|         |                  |         |            |

* what you found :

<!--- end md --->

<!--- md label=ans --->
_<font color="green">Example answer:</font>_ (16 $\times$ 16 threads, 8 $\times$ 8 blocks, `./mm_threads_cuda 256 256 512`)

* block mapping, `i` assigned to `threadIdx.x`: about 12-13 FMAs/cycle; a load of $A$ by a warp touches 16 different rows (16 cache lines)
* block mapping, `j` assigned to `threadIdx.x`: about 16-17 FMAs/cycle; a load of $B$ by a warp touches 16 elements 32 bytes apart (four cache lines)
* cyclic mapping (the example answer): about 25 FMAs/cycle; a load of $B$ by a warp touches 16 consecutive elements (one cache line), and a load of $A$ only two elements
* all of them are still far from the peak (128); the number of load instructions per FMA (`bM` + `bN` loads for `bM` $\times$ `bN` FMAs) remains the main limit

<!--- end md --->

## Step 4: Challenge

#*P Approach the peak on the GPU

* <font color="green">make the matrix multiply on a single SM as fast as you can; the goal is to get close to the peak (128 FMAs/cycle)</font>
* keep using a single thread block
* things you may try
  * reduce the number of load instructions per FMA; the GPU has a load instruction that loads 16 bytes (four floats) at once (`LDG.E.128`), which CUDA generates for a load of type `float4` (e.g., `float4 x = *(float4 *)&A(i,k);`; the address must be a multiple of 16 bytes); to use it for $A$, load four consecutive elements of a row (`A(i,k:k+4)`) and advance `k` by four, as `mm_fast_cxx.cc` did on the CPU
  * the shared memory, which threads of a block can share and load from with lower latency
  * the number of threads, the shape of the block of $C$ each thread updates, and the way threads are mapped to elements of $C$

<!--- code w kernel=python points=1 --->
%%writefile mm_fast_cuda.cu
<!--- exec-include ./mk_version.py -D VER=1 nb/source/pd11_mm/include/mm_cuda.cu --->
<!--- end code --->

<!--- code w kernel=python points=1 --->
%%bash
module purge && module load nvidia/25.9 && PATH=/work/gt81/share/env/llvm/bin:$PATH
nvcc -O3 -arch=sm_90 -Xptxas -v mm_fast_cuda.cu mm_main_cuda.cu -o mm_fast_cuda
<!--- end code --->

<!--- code w kernel=python points=1 --->
%%sub
./mm_fast_cuda 256 256 512
<!--- end code --->

<!--- md w points=1 --->
<font color="green">WRITE YOUR ANSWER HERE (double click on the cell to edit)</font>

* what you did :
* FMAs/cycle :

<!--- end md --->

# To explore more

- this notebook is focused on single-core/SM performance using FMA
- other things to explore include
  - multi-core/SM performance
    - on the CPU, run different parts of $C$ on different cores (e.g., with OpenMP); Grace has 72 cores, so the peak of a whole chip is 72 $\times$ 16 = 1152 FMAs/cycle
    - on the GPU, launch many thread blocks (a grid), which run on different SMs; an H100 of Grace Hopper has 132 SMs (the `lecture-mig` slice has 32)
  - larger matrices, which do not fit in the caches; to keep the cores and SMs busy, a thread (or a thread block) must reuse the elements it brought into the cache (or the shared memory) as many times as possible (_cache blocking_), which is the topic of a later lecture
  - special instructions for matrix-matrix multiplication (...)
    - Grace has instructions that multiply small matrices of 16-bit floating point numbers (e.g., `bfmmla`, which performs 16 multiply-adds per instruction, four times as many as `fmla`)
    - H100 has _tensor cores_, which multiply small matrices (e.g., 16 $\times$ 16) of 16-bit or 8-bit numbers in a few instructions issued by a whole warp; their peak is about 16 times as high as that of the FMAs (on floats) we used
  - the libraries that do all of this for you (e.g., OpenBLAS on the CPU, cuBLAS on the GPU); they show how close to the peak a matrix multiply can get
  
  
