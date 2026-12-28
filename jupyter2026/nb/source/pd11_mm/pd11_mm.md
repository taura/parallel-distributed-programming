#* Putting SIMD and ILP to Work

<!--- md w --->

Enter your name and student ID.

 * Name:
 * Student ID:

<!--- end md --->

# Introduction

* in the previous notebook, we saw that a single core of Grace can execute up to four SIMD FMA instructions (16 FMAs on floats) per cycle, but only when it is given enough _independent_ instructions
* in this notebook, you apply SIMD and ILP to two real problems
  1. a matrix multiply, where the goal is to approach the peak performance (16 FMAs per cycle)
  1. a binary search over many values, where the goal is to make the code SIMD-friendly without making it ugly, and then to run many searches at the same time to hide latencies
* both are done step by step; in each step, you modify the code of the previous step and measure how much faster it gets

# How to work on this notebook

* read text, modify cells if necessary, and execute them
* many cells can be executed without modifying them
* cells that need your work are typically preceded by <font color="green">text colored green explaining what you need to do</font>
* problems with non-trivial work have a section header starting with <font color="green">"Problem X :"</font>
* you may find it easier to work on the code outside the browser (in a terminal, with your favorite editor); if you do so, be careful not to overwrite your file by executing the `%%writefile` cell, and paste the code back into the cell when you are done

# Jupyter AI

* you can ask Jupyter AI when you need help
* open [pd11_simd_ilp_problem.chat](pd11_simd_ilp_problem.chat) in this folder
* choose `OpenCode` in Persona Chooser
* you can try several models, but `LiteLLM (taulec)/GPT-5.3 Codex (UTokyo Azure)` is recommended for now
* it is instructed to help you but not to give you answers to exercise problems directly; do not try to circumvent it

# Setting up compilers

* the setup is the same as the one we used for OpenMP

<!--- code w kernel=python --->
%%bash
module purge && module load nvidia/25.9 && PATH=/work/gt81/share/env/llvm/bin:$PATH
<!--- end code --->

# Part 1: Matrix multiply

* we compute $C \mathrel{+}= A B$, where
  * $A$ : an $M \times K$ matrix
  * $B$ : a $K \times N$ matrix
  * $C$ : an $M \times N$ matrix
* the matrices are small enough to fit in the (L1) cache (by default $M = N = 32$ and $K = 192$, 32KB in total), and the program repeats the multiplication many times
* this way, we can focus on SIMD and ILP, without worrying about the cost of memory accesses, which becomes important for larger matrices (the topic of a later lecture)
* the peak performance of a Grace core is 16 FMAs on floats per cycle (four SIMD FMA instructions on four floats each); let's see how close to it we can get

## The program

* `mm.h` defines the matrix type; `A(i,j)` is the element at row `i` and column `j`, and `A.V(i,j)` is the vector of four elements `A(i,j)`, ..., `A(i,j+3)`, of type `floatv`, the vector type we used in the previous notebook

<!--- code w kernel=python --->
%%writefile mm.h
<!--- exec-include ./mk_version.py nb/source/pd11_simd_ilp_problem/include/mm.h --->
<!--- end code --->

* `mm_main.cc` makes the matrices, calls `gemm(A, B, C)` many times, and shows the performance (FMAs per cycle) and whether the result is correct; you do not have to read it

<!--- code w kernel=python --->
%%writefile mm_main.cc
<!--- exec-include ./mk_version.py nb/source/pd11_simd_ilp_problem/include/mm_main.cc --->
<!--- end code --->

## Step 1: The baseline

* this is the textbook matrix multiply
* the innermost loop computes the dot product of row `i` of $A$ and column `j` of $B$ in a variable `c`

<!--- code w kernel=python --->
%%writefile mm_basic.cc
<!--- exec-include ./mk_version.py -D VER=1 nb/source/pd11_simd_ilp_problem/include/mm.cc --->
<!--- end code --->

* compile it
* `-fno-vectorize` keeps the compiler from vectorizing the innermost loop (it would otherwise vectorize it with an instruction that adds the elements of a vector to `c` one by one, which makes the baseline harder to understand)

<!--- code w kernel=python points=1 --->
%%bash
module purge && module load nvidia/25.9 && PATH=/work/gt81/share/env/llvm/bin:$PATH
clang++ -Wall -O3 -mcpu=neoverse-v2 -fno-vectorize mm_basic.cc mm_main.cc -o mm_basic
<!--- end code --->

* and run it; the first three parameters are $M$, $N$, and $K$ (all optional)

<!--- code w kernel=python points=1 --->
%%bash
./mm_basic
<!--- end code --->

* the program first performs `C += A * B` once and checks some elements of the result; make sure it says `OK` (the relative errors are not exactly zero, because the order of additions differs from that of the checking code)
* also look at the assembly code of the innermost loop

<!--- code w kernel=python points=1 --->
%%bash
module purge && module load nvidia/25.9 && PATH=/work/gt81/share/env/llvm/bin:$PATH
clang++ -Wall -O3 -mcpu=neoverse-v2 -fno-vectorize -S mm_basic.cc
cat mm_basic.s
<!--- end code --->

<!--- code w kernel=python --->
import vis_asm
vis_asm.vis_asm_file("mm_basic.s")
<!--- end code --->

#*P Explain the performance of the baseline

* <font color="green">measure how many cycles an iteration of the innermost loop takes, and explain it based on the assembly code of the innermost loop</font>
* an iteration of the innermost loop performs one FMA, so cycles per iteration = 1 / (FMAs/cycle)
* hints:
  * which instructions form a chain of dependencies in the innermost loop?
  * the latency of an FMA instruction was 4 cycles in the previous notebook, but there, the chain went through the _multiplicand_ (`x = a * x + b`); here the chain goes through the _addend_ (`c = A(i,k) * B(k,j) + c`); recall what llvm-mca said about the latency of passing a result to the addend of the next FMA
  * to see the latency of the innermost loop alone, run it with $M = N = 1$ and a large $K$ (e.g., `./mm_basic 1 1 8192`), so that the program does almost nothing other than the innermost loop
  * with the default sizes, the result is slightly better than what the latency suggests; why could that be?

<!--- code w kernel=python points=1 --->
%%bash
./mm_basic 1 1 8192
<!--- end code --->

<!--- md w points=1 --->
<font color="green">WRITE YOUR ANSWER HERE (double click on the cell to edit)</font>

* the chain of dependencies :
* the expected cycles per iteration :
* the measured cycles per iteration (`./mm_basic 1 1 8192`) :
* why the default sizes are slightly faster :

<!--- end md --->

<!--- md label=ans --->
_<font color="green">Example answer:</font>_

* the innermost loop is a chain of `fmadd s0, ..., s0` (`c = A(i,k) * B(k,j) + c`), in which each `fmadd` needs `c` computed by the previous one
* passing a result to the addend of the next FMA takes 2 cycles (not 4) on Neoverse V2, so an iteration takes 2 cycles, i.e., 0.5 FMAs/cycle; `./mm_basic 1 1 8192` shows almost exactly 0.5
* with the default sizes, the processor starts the next innermost loop (the next `j`, which is independent) before the current one finishes, so the chains of two consecutive loops overlap a little

<!--- end md --->

## Step 2: SIMD

* now let's use SIMD instructions
* the peak performance (16 FMAs/cycle) assumes SIMD instructions on four floats each; without SIMD, the best we could achieve is 4 FMAs/cycle

#*P Vectorize the matrix multiply

* <font color="green">modify the code below (now the same as the baseline) so that it computes four elements of $C$ at a time with SIMD instructions (vectors of type `floatv`)</font>
* think about which of the three loops (`i`, `j`, or `k`) to vectorize; you want each iteration to be "the same operation on four consecutive elements"
* you may assume that the matrix sizes are convenient, e.g., $N$ is a multiple of `L` (= 4), so that you do not have to deal with the remainder iterations
* `A.V(i,j)` (and `B.V(i,j)`, `C.V(i,j)`) gives you a vector of four consecutive elements in a row; an arithmetic between a scalar and a vector (e.g., `A(i,k) * B.V(k,j)`) operates on each element of the vector

<!--- code w kernel=python points=1 --->
%%writefile mm_simd.cc
<!--- exec-include ./mk_version.py -D VER=1 nb/source/pd11_simd_ilp_problem/include/mm.cc --->
<!--- end code --->

<!--- md label=ans --->
_<font color="green">Example answer:</font>_
<!--- end md --->
<!--- code w kernel=python label=ans --->
%%writefile mm_simd.cc
<!--- exec-include ./mk_version.py -D VER=2 nb/source/pd11_simd_ilp_problem/include/mm.cc --->
<!--- end code --->

<!--- code w kernel=python points=1 --->
%%bash
module purge && module load nvidia/25.9 && PATH=/work/gt81/share/env/llvm/bin:$PATH
clang++ -Wall -O3 -mcpu=neoverse-v2 mm_simd.cc mm_main.cc -o mm_simd
<!--- end code --->

<!--- code w kernel=python points=1 --->
%%bash
./mm_simd
./mm_simd 1 4 8192
<!--- end code --->

* make sure the result is `OK`
* look at the assembly code and confirm that the innermost loop now uses `fmla` instructions on vectors (`v0.4s`); you will see something like `fmla v0.4s, v1.4s, v2.s[0]`, which multiplies a vector (`v1`) by one element of another vector (`v2.s[0]`, here `A(i,k)`) and adds the result to `v0`

<!--- code w kernel=python points=1 --->
%%bash
module purge && module load nvidia/25.9 && PATH=/work/gt81/share/env/llvm/bin:$PATH
clang++ -Wall -O3 -mcpu=neoverse-v2 -S mm_simd.cc
cat mm_simd.s
<!--- end code --->

<!--- code w kernel=python --->
import vis_asm
vis_asm.vis_asm_file("mm_simd.s")
<!--- end code --->

* note that `c += A(i,k) * B.V(k,j)` (accumulating into `c`) is exactly what NEON `fmla` does (it overwrites the addend), so the extra `mov` we saw in the previous notebook is not necessary here

#*P Compare SIMD with the baseline

* <font color="green">compare the cycles per iteration of the innermost loop and the FMAs/cycle of `./mm_simd 1 4 8192` with those of `./mm_basic 1 1 8192`, and explain the result</font>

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

## Step 3: Update several vectors of $C$ at a time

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
* you may assume $M$ is a multiple of `bM` and $N$ a multiple of `bN * L`; change the matrix sizes given to `./mm_ilp` accordingly if necessary

<!--- code w kernel=python points=1 --->
%%writefile mm_ilp.cc
<!--- exec-include ./mk_version.py -D VER=1 nb/source/pd11_simd_ilp_problem/include/mm.cc --->
<!--- end code --->

<!--- md label=ans --->
_<font color="green">Example answer:</font>_
<!--- end md --->
<!--- code w kernel=python label=ans --->
%%writefile mm_ilp.cc
<!--- exec-include ./mk_version.py -D VER=4 nb/source/pd11_simd_ilp_problem/include/mm.cc --->
<!--- end code --->

<!--- code w kernel=python points=1 --->
%%bash
module purge && module load nvidia/25.9 && PATH=/work/gt81/share/env/llvm/bin:$PATH
clang++ -Wall -O3 -mcpu=neoverse-v2 mm_ilp.cc mm_main.cc -o mm_ilp
<!--- end code --->

<!--- code w kernel=python points=1 --->
%%bash
./mm_ilp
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
clang++ -Wall -O3 -mcpu=neoverse-v2 -S mm_ilp.cc
cat mm_ilp.s
<!--- end code --->

<!--- code w kernel=python --->
import vis_asm
vis_asm.vis_asm_file("mm_ilp.s")
<!--- end code --->

<font color="green">copy the innermost loop of `mm_ilp.s` (from its label like `.LBB0_7:` to the branch back to it, like `b.ne .LBB0_7`) into the cell below, replacing the line `... paste ... here ...`, and run llvm-mca on it</font>

<!--- code w kernel=python points=1 --->
%%writefile mm_ilp_loop.s
// LLVM-MCA-BEGIN

  ... paste the innermost loop of mm_ilp.s here ...

// LLVM-MCA-END
<!--- end code --->

<!--- code w kernel=python points=1 --->
%%bash
module purge && module load nvidia/25.9 && PATH=/work/gt81/share/env/llvm/bin:$PATH
llvm-mca -mcpu=neoverse-v2 -iterations=100 mm_ilp_loop.s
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

## Step 5: Challenge

#*P Approach the peak

* <font color="green">make the matrix multiply as fast as you can; the goal is to get close to the peak (16 FMAs/cycle) with the default sizes</font>
* use what you learned from llvm-mca in Step 4; look at the assembly code and run llvm-mca on your innermost loop again
* you may assume convenient matrix sizes (state your assumptions in the code with `assert`)

<!--- code w kernel=python points=1 --->
%%writefile mm_fast.cc
<!--- exec-include ./mk_version.py -D VER=1 nb/source/pd11_simd_ilp_problem/include/mm.cc --->
<!--- end code --->

<!--- md label=ans --->
_<font color="green">Example answer:</font>_ (load four elements of a row of $A$ with a single vector load and use each of them with `fmla ..., v.s[dk]`; about 15 FMAs/cycle)
<!--- end md --->
<!--- code w kernel=python label=ans --->
%%writefile mm_fast.cc
<!--- exec-include ./mk_version.py -D VER=5 nb/source/pd11_simd_ilp_problem/include/mm.cc --->
<!--- end code --->

<!--- code w kernel=python points=1 --->
%%bash
module purge && module load nvidia/25.9 && PATH=/work/gt81/share/env/llvm/bin:$PATH
clang++ -Wall -O3 -mcpu=neoverse-v2 mm_fast.cc mm_main.cc -o mm_fast
<!--- end code --->

<!--- code w kernel=python points=1 --->
%%bash
./mm_fast
<!--- end code --->

<!--- code w kernel=python points=1 --->
%%bash
module purge && module load nvidia/25.9 && PATH=/work/gt81/share/env/llvm/bin:$PATH
clang++ -Wall -O3 -mcpu=neoverse-v2 -S mm_fast.cc
cat mm_fast.s
<!--- end code --->

<!--- code w kernel=python points=1 --->
%%writefile mm_fast_loop.s
// LLVM-MCA-BEGIN

  ... paste the innermost loop of mm_fast.s here ...

// LLVM-MCA-END
<!--- end code --->

<!--- code w kernel=python points=1 --->
%%bash
module purge && module load nvidia/25.9 && PATH=/work/gt81/share/env/llvm/bin:$PATH
llvm-mca -mcpu=neoverse-v2 -iterations=100 mm_fast_loop.s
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

## Notes on large matrices

* run your fastest version for larger matrices (e.g., `./mm_fast 512 512 512`) and see how the performance changes
* the performance drops when the matrices no longer fit in the cache; the remedy (dividing the matrices into blocks that fit in the cache) will be covered in a later lecture

# Part 2: Binary search

* binary search finds a value in a sorted array in $O(\log n)$ steps
* each step depends on the previous one, so a single search is inherently sequential; there is no way to vectorize (or parallelize) it
* but when we search for _many_ values, the searches are independent of each other, so we naturally wish to execute them with SIMD instructions, and to execute several of them at the same time (ILP)
* it is a hard case for vectorization: the loop of a search has a data-dependent number of iterations and a data-dependent branch, and accesses non-contiguous elements; the compiler does not vectorize it
* the goal of this part is to vectorize it by hand, without making the code ugly

## The program

* `bs.h` defines
  * `intv` : a vector of four ints, and `V(x[i])` : the vector of four ints `x[i]`, ..., `x[i+3]` (similar to `floatv` and `A.V(i,j)` in Part 1)
  * `gather(a, i)` : `a[i]` for an int `i`, and `{a[i[0]], a[i[1]], a[i[2]], a[i[3]]}` for a vector `i` (`intv`); the latter loads four elements at arbitrary positions with a single SVE instruction (a _gather_)
  * `binsearch_many(a, n, x, p, m)` : the function you work on; for each `x[i]` (`0` $\leq$ `i` $<$ `m`), it finds `p[i]` such that `a[p[i]]` $\leq$ `x[i]` $<$ `a[p[i]+1]` in the sorted array `a[0:n]` (`a[-1]` is considered smaller and `a[n]` larger than any value, so `p[i]` is in $[-1, n)$)

<!--- code w kernel=python --->
%%writefile bs.h
<!--- exec-include ./mk_version.py nb/source/pd11_simd_ilp_problem/include/bs.h --->
<!--- end code --->

* `bs_main.cc` makes a sorted array of `n` random ints and `m` random values to search for, calls `binsearch_many`, and shows the time (cycles and nanoseconds per search) and whether the results are correct; you do not have to read it

<!--- code w kernel=python --->
%%writefile bs_main.cc
<!--- exec-include ./mk_version.py nb/source/pd11_simd_ilp_problem/include/bs_main.cc --->
<!--- end code --->

## Step 1: The textbook binary search

<!--- code w kernel=python --->
%%writefile bs_basic.cc
<!--- exec-include ./mk_version.py -D VER=1 nb/source/pd11_simd_ilp_problem/include/bs.cc --->
<!--- end code --->

* compile it; `-msve-vector-bits=128` is necessary for `gather` in `bs.h` (for the same reason as `svfloat32_t` in the previous notebook)

<!--- code w kernel=python points=1 --->
%%bash
module purge && module load nvidia/25.9 && PATH=/work/gt81/share/env/llvm/bin:$PATH
clang++ -Wall -O3 -mcpu=neoverse-v2 -msve-vector-bits=128 bs_basic.cc bs_main.cc -o bs_basic
<!--- end code --->

* and run it; the first two parameters are `n` (the size of the array, default 1,000,000) and `m` (the number of values to search for, default 4,194,304; it must be a multiple of 64)

<!--- code w kernel=python points=1 --->
%%bash
./bs_basic
<!--- end code --->

* make sure the last line says `OK`

## Step 2: Make it branch-free

* the first step toward vectorization is, surprisingly, a change to the scalar code: make the search for every value execute _the same sequence of instructions_, regardless of the value
* specifically,
  1. the number of iterations of the loop must depend only on `n`, not on `x`
  1. there must be no branches (`if`) inside the loop; instead of `if (cond) p = r;`, write `p = (cond ? r : p);`, which the compiler turns into a conditional select instruction (`csel`), not a branch
  1. use `gather(a, i)` instead of `a[i]` (for an int `i`, it is the same as `a[i]`)
* a way to achieve 1 is to maintain the position `p` and the length `len` of the range in which the answer lies, and to halve `len` in each iteration, which is always possible regardless of `x`; the loop runs until `len` becomes 1

#*P Make the binary search branch-free

* <font color="green">modify the code below (now the same as the textbook version) so that it satisfies the three conditions above</font>
* the result must be exactly the same as that of the textbook version (`p` such that `a[p]` $\leq$ `x` $<$ `a[p+1]`), including the cases where `x < a[0]` (`p = -1`) or `a[n-1]` $\leq$ `x` (`p = n-1`)

<!--- code w kernel=python points=1 --->
%%writefile bs_nobranch.cc
<!--- exec-include ./mk_version.py -D VER=1 nb/source/pd11_simd_ilp_problem/include/bs.cc --->
<!--- end code --->

<!--- md label=ans --->
_<font color="green">Example answer:</font>_
<!--- end md --->
<!--- code w kernel=python label=ans --->
%%writefile bs_nobranch.cc
<!--- exec-include ./mk_version.py -D VER=2 nb/source/pd11_simd_ilp_problem/include/bs.cc --->
<!--- end code --->

<!--- code w kernel=python points=1 --->
%%bash
module purge && module load nvidia/25.9 && PATH=/work/gt81/share/env/llvm/bin:$PATH
clang++ -Wall -O3 -mcpu=neoverse-v2 -msve-vector-bits=128 bs_nobranch.cc bs_main.cc -o bs_nobranch
<!--- end code --->

<!--- code w kernel=python points=1 --->
%%bash
./bs_nobranch
<!--- end code --->

* make sure the result is `OK`
* look at the assembly code and confirm that the loop of a search has no branch other than the one going back to the beginning of the loop

<!--- code w kernel=python points=1 --->
%%bash
module purge && module load nvidia/25.9 && PATH=/work/gt81/share/env/llvm/bin:$PATH
clang++ -Wall -O3 -mcpu=neoverse-v2 -msve-vector-bits=128 -S bs_nobranch.cc
cat bs_nobranch.s
<!--- end code --->

<!--- code w kernel=python --->
import vis_asm
vis_asm.vis_asm_file("bs_nobranch.s")
<!--- end code --->

* you may observe that it is faster than the textbook version (about 2x with the default `n`); in the textbook version, the processor _predicts_ the result of `if (a[r] <= x)` to execute ahead, and the prediction is wrong half of the time (each miss costs a dozen or so cycles); the branch-free version has nothing to predict
* (with a much larger array, e.g., `./bs_nobranch 10000000`, it may be slower than the textbook version; while a branch is predicted correctly, the processor can start loading the next element before the current one arrives, which the branch-free version cannot do)

## Step 3: SIMD

* now the search for any value executes the same sequence of instructions; this is exactly what SIMD instructions need: we can search for four values with the same instructions, each in one lane of vectors
* and thanks to the following features of the vector types, the code hardly changes
  * an arithmetic between a vector and a scalar (e.g., `p + half`) operates on each element
  * a comparison between vectors (e.g., `gather(a, i) <= x`) gives a vector of the results of the element-wise comparisons (-1 for true and 0 for false)
  * `c ? u : v` with a vector `c` takes each element from `u` where `c` is true and from `v` where it is false (it becomes a bitwise select instruction, `bsl`, `bit`, or `bif`)
  * `gather(a, i)` with a vector `i` loads four elements at the positions given by `i`

#*P Vectorize the binary search

* <font color="green">modify the code below (now the same as the textbook version) so that `binsearch` takes a vector of four values (`intv x`) and returns a vector of four results, and `binsearch_many` calls it for four values at a time</font>
* start from your branch-free version; you should only have to change some types
* you may assume `m` is a multiple of `L`

<!--- code w kernel=python points=1 --->
%%writefile bs_simd.cc
<!--- exec-include ./mk_version.py -D VER=1 nb/source/pd11_simd_ilp_problem/include/bs.cc --->
<!--- end code --->

<!--- md label=ans --->
_<font color="green">Example answer:</font>_
<!--- end md --->
<!--- code w kernel=python label=ans --->
%%writefile bs_simd.cc
<!--- exec-include ./mk_version.py -D VER=3 nb/source/pd11_simd_ilp_problem/include/bs.cc --->
<!--- end code --->

<!--- code w kernel=python points=1 --->
%%bash
module purge && module load nvidia/25.9 && PATH=/work/gt81/share/env/llvm/bin:$PATH
clang++ -Wall -O3 -mcpu=neoverse-v2 -msve-vector-bits=128 bs_simd.cc bs_main.cc -o bs_simd
<!--- end code --->

<!--- code w kernel=python points=1 --->
%%bash
./bs_simd
<!--- end code --->

* make sure the result is `OK`
* look at the assembly code and find the gather instruction (`ld1w {z1.s}, p0/z, [x0, z0.s, sxtw #2]`, which loads `x0[z0[l]]` (`x0 + 4 * z0[l]`) into lane `l` of `z1`)

<!--- code w kernel=python points=1 --->
%%bash
module purge && module load nvidia/25.9 && PATH=/work/gt81/share/env/llvm/bin:$PATH
clang++ -Wall -O3 -mcpu=neoverse-v2 -msve-vector-bits=128 -S bs_simd.cc
cat bs_simd.s
<!--- end code --->

<!--- code w kernel=python --->
import vis_asm
vis_asm.vis_asm_file("bs_simd.s")
<!--- end code --->

* it is faster than the branch-free version, but not 4x faster; why?
  * in each iteration, a search must wait for the element it loads (`gather`) before computing the next position; the loop is a chain of dependent loads, whose length is $\log_2 n$
  * the latency of a load is at least several cycles even when the element is in the L1 cache, and tens to hundreds of cycles when it is not (the array is 4MB with the default `n`, larger than the L1 (64KB) and L2 (1MB) caches)
  * so the loop is limited by the latency of the loads, just as the loops in the previous notebook were limited by the latency of FMAs; SIMD makes each step do four searches, but does not make each step faster

## Step 4: SIMD + ILP

* the remedy is again ILP: perform `G` vector searches (`G` $\times$ 4 values) at the same time, so that the processor can overlap the loads of different searches
* since the number of iterations depends only on `n`, the `G` searches can share a single loop:

```
p[0:G] = 0
len = n
while (len > 1) {
  half = len / 2
  for (g = 0; g < G; g++)
    p[g] = (gather(a, p[g] + half) <= x[g] ? p[g] + half : p[g])
  len -= half
}
```

* note that this was easy only because we made the search branch-free; with the textbook version, different searches would finish after different numbers of iterations

#*P Vectorize and increase ILP

* <font color="green">modify the code below (now the same as the textbook version; you should start from your SIMD version) so that it searches for `G` vectors at the same time</font>
* make `G` a constant (e.g., `#define G 8`) so that the compiler can fully unroll the loops over `g` and keep `p[0]`, ..., `p[G-1]` in registers
* you may assume `m` is a multiple of `G * L`

<!--- code w kernel=python points=1 --->
%%writefile bs_simd_ilp.cc
<!--- exec-include ./mk_version.py -D VER=1 nb/source/pd11_simd_ilp_problem/include/bs.cc --->
<!--- end code --->

<!--- md label=ans --->
_<font color="green">Example answer:</font>_
<!--- end md --->
<!--- code w kernel=python label=ans --->
%%writefile bs_simd_ilp.cc
<!--- exec-include ./mk_version.py -D VER=4 nb/source/pd11_simd_ilp_problem/include/bs.cc --->
<!--- end code --->

<!--- code w kernel=python points=1 --->
%%bash
module purge && module load nvidia/25.9 && PATH=/work/gt81/share/env/llvm/bin:$PATH
clang++ -Wall -O3 -mcpu=neoverse-v2 -msve-vector-bits=128 bs_simd_ilp.cc bs_main.cc -o bs_simd_ilp
<!--- end code --->

<!--- code w kernel=python points=1 --->
%%bash
./bs_simd_ilp
<!--- end code --->

* make sure the result is `OK`
* if you defined `G` with `#ifndef G` ... `#define G 8` ... `#endif` as in the example, you can change it in the command line (`-DG=...`); see how the performance changes with `G`

<!--- code w kernel=python points=1 --->
%%bash
module purge && module load nvidia/25.9 && PATH=/work/gt81/share/env/llvm/bin:$PATH
for G in 1 2 4 8 16 32; do
    clang++ -O3 -mcpu=neoverse-v2 -msve-vector-bits=128 -DG=${G} bs_simd_ilp.cc bs_main.cc -o bs_simd_ilp_${G}
    echo "G=${G} $(./bs_simd_ilp_${G} | grep cycles/search)"
done
<!--- end code --->

#*P Summary of the binary search

* <font color="green">make a table of the performance (cycles/search) of all the versions for a few array sizes that fit in different levels of the memory hierarchy, e.g., `n` = 10,000 (40KB, fits in the L1 cache), 1,000,000 (4MB, fits in the L3 cache), and 100,000,000 (400MB, does not fit in any cache), and explain the results</font>
* for the SIMD + ILP version, use the best `G` you found

<!--- code w kernel=python points=1 --->
%%bash
for n in 10000 1000000 100000000; do
    for exe in bs_basic bs_nobranch bs_simd bs_simd_ilp; do
        echo "n=${n} ${exe} $(./${exe} ${n} | grep cycles/search)"
    done
done
<!--- end code --->

<!--- md w points=1 --->
<font color="green">WRITE YOUR ANSWER HERE (double click on the cell to edit)</font>

| version | n = 10,000 | n = 1,000,000 | n = 100,000,000 |
|---------|------------|---------------|-----------------|
| textbook | | | |
| branch-free | | | |
| SIMD | | | |
| SIMD + ILP (`G` = ) | | | |

* explanation :

<!--- end md --->
