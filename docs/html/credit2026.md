<link rel="stylesheet" href="../scripts/style.css">

# How to Get Credit {.unnumbered}

1. participate in in-class exercises (evaluated based on submissions to reflections and )
1. submit programming exercise assignments (`pd01_omp` and `pd02_app`)
1. submit your presentation materials and code for the presentation session on Dec 7
1. write and submit a final report (term paper)
    * Final report deadline: <font color="red">January 30 (Sat) 23:59</font>

# Final Report 

* It should be a self-contained report on your team project
* I encourage you to write it in Typst or TeX
* It should describe
  * The problem (what you compute)
  * The basic (serial) algorithm and why it computes what it is supposed to compute
  * The parallelization and optimizations you applied (on both CPU and GPU)
  * Experimental results and performance reasoning

# Collaboration Rules

* Your team should meet a few times or communicate on Slack to exchange ideas and share code and experimental results
* I expect the members of a team to write the final report together
* The rule: to the extent reasonable, indicate the main contributor(s) of each part/chapter/section; do not add the name of someone who did not contribute at all
* It's OK for all members to submit an identical report, provided these rules are followed

# What I Expect and Value Highly

* Assuming the other parts are decently written, I give high marks to reports that do a good job on "performance reasoning"
* By performance reasoning, I mean the following
  * Given what you need to compute, what performance _should_ you achieve under some idealized/simplified assumptions? Let's call it the _ideal_ performance
  * Measure the performance of the code you wrote, compare it with the ideal performance, and, if the gap is still large, reason about _why_ your code performs only so well
* I do not give high marks to reports that simply list what you happened to try in the hope that it might improve performance, without good reasons, and show what happened
* I encourage you to work through the matrix-matrix multiply exercise to see what I mean
  * it asks _why_ the code performs the way it does
  * it decides the next strategy based on the reasoning about the current code, and sets an expectation before applying it (the outcome may differ from the expectation, which is fine, as you gain a deeper understanding of the machine)

# Other Pluses

* You may try languages/frameworks not covered in the lecture, in addition to the basics (OpenMP/C++ on CPU and OpenMP/C++ or CUDA on GPU)
* For example, you may use Julia, Triton, OpenACC, Fortran, etc., in addition to them
* Using multiple nodes (e.g., with MPI) is another plus

# Rules about the Use of GenAI (e.g., ChatGPT)

* The same as what I have already said about the team project
* You can ask AI for suggestions
  * e.g., "can you suggest a computational method for solving XYZ?"
* You can also ask AI to generate baseline code for the problem you chose
  * e.g., "can you show me sequential Python (C++) code for constructing a suffix array?"
  * e.g., "can you show me sequential Python (C++) code for GPT?"
* <font color="blue">_In fact, it is instructive to use AI to obtain simple baseline code that you can easily understand and start from_</font>
* You can ask AI to analyze your code and give hints about its performance
  * e.g., "why does this code achieve only xxx flops/cycle (or perform worse than this code)?"
* Clearly indicate in your report which parts were done with the help of AI
  
# Rules about the Use of (High-Level) Libraries and Languages

* The general rule is that you are not allowed to use libraries that solve a significant part of the problem on your behalf
* For example, you are not allowed to use `torch` to train an MLP, as it does the most important parts (e.g., matrix multiplication, backpropagation, and parameter updates) on your behalf
* Along the same lines, you cannot use a high-performance library for matrix-matrix multiplication (e.g., BLAS) or for solving linear equations (e.g., PETSc)
* Comparing your implementation with one of those libraries is OK, and in fact a plus
* You are generally advised to work on simple baseline code written in a low-level language, for which performance analysis at the machine code level is relatively easy

# What You Have to Do Yourself

* You have to apply parallelization, vectorization, and other code-level optimizations by yourself
* You have to find the most time-consuming part(s) of the code through actual measurements by yourself (you can ask ChatGPT which part is likely to be the most time-consuming, but you must confirm it yourself through real experiments)
* You have to analyze the machine code of the time-consuming part(s) by actually generating the assembly code and reading it yourself

# How to Submit the Report

* The exact format will be announced soon
* Here is a summary
  * Code -> GitHub
  * Reproduction sequence -> Jupyter ?
  * Report -> PDF
* Exact instructions will be announced soon

<!--
* I provided you with an almost empty Jupyter notebook, `pd31_final`, just as a uniform means to submit your work
* You can write your report in the Jupyter notebook just as you have done for `pd30_mlp`, or put a separate PDF file under the `pd31_final` directory; you can mix the two
* You should put all your code under the same `pd31_final` directory
* It is recommended to write the reproducing instructions directly in the Jupyter notebook as a bash code cell, so that I can easily compile and run your code, but if you have an issue with composing Jupyter notebook, you can write it in the PDF file
* To submit your work, press the `submit` button in the Jupyter, which sends your report (notebook or PDF) and code (everything under `pd3_final`, for that matter)
  * the directory should not contain a big file, which may cause a submission error
  * if the big file is an essential part of your work you cannot get rid of, put it elsewhere (e.g., Google drive or OneDrive) and make a link to it
* After submitting the work in Jupyter, drop a note for the UTOL assignment (<font color="blue">"Final Report"</font>) saying you have submitted your work (as you have done for earlier assignments)
-->


