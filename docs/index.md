<link rel="stylesheet" href="scripts/style.css">

# Parallel and Distributed Programming <br/> Kenjiro Taura {.unnumbered}

# What's new (in the newest-first order)

* <font color=blue>(Posted: Dec. 28 2026)</font> Final report (heads up)
	- check [this page](html/credit2026.html) and keep watching it
* <font color=blue>(Posted: Dec. 28 2026)</font> Plan of Dec 28
  - [optimizing matrix-matrix multiply](slides/mm.pdf)
  - `pd11_mm` and team discussion
* <font color=blue>(Posted: Dec. 28 2026)</font> Plans ahead
  - we will have lectures Dec 28, Jan 4 <strike>, and Jan 11</strike> (no way because it's a holiday)
  - the last day of this course is Jan 18, but I have to cancel it due to my conflicting schedule m(_ _)m and Jan 11 is a holiday, so our last day is Jan 4
	- thus we cannot cancel Dec 28 or Jan 4 (I know it is insane in its own right)
  - I intended to make Jan 11 another presentation session in a format similar to before, but I just realized it's holiday
  - moving it to Jan 4 (next week) is too inhumane, so we won't have another presentation session
* <font color=blue>(Posted: Dec. 28 2026)</font> Final report (heads up)
	- it will be due near the end of January
	- details will be announced soon (hopefully during the non-existent winter holidays)

* <font color=blue>(Posted: Dec. 21 2026)</font> Plan for Dec. 21
  - [memory](slides/memory.pdf)
  - `pd12_mem` and team discussion

* <font color=blue>(Posted: Dec. 13 2026)</font> Plan for Dec. 14
  - [ILP](slides/ilp_arm.pdf)
  - `pd08_ilp`
  - team discussion (what's next, how to respond to questions, etc.)
    - final report is about how to parallelize/optimize/analyze the application you chose

* <font color=blue>(Posted: Dec. 7 2026)</font> 
  - please send yet another form for deemed export control, which is in UTOL assignment titled: "Please submit yet another form for deemed export control to continue using Miyabi"; sorry for many confusing forms (because one is by me and the other by ITC)

* <font color=blue>(Posted: Dec. 6, 2026)</font> Program and format for the Dec. 7 session
  - indicate where you are in the teams spreadsheet (do it before the class begins)
  - I randomly determine the teams that present in the class and the order they present 
  - all presenting teams must connect to Zoom (even if you are in the classroom); "leave computer audio" in Zoom, to avoid echo and feedback
  - for each selected team:
	- if you are in the classroom, please come to the front 
	- 10-minute presentation (with Zoom screen sharing)
	- 5-minute Q&amp;A/discussion 
  - Q&amp;A/discussion format
	- ask questions or make comments either by voice in the 5-min Q&amp;A slot or by text on Slack (`#pd-2026-questions-nn` channel for team nn) at any time
	- _<font color=red>everyone who is not presenting must ask at least one question during the class</font>_ (either by voice or text in Slack)
		- for the record, _<font color=red>post the same question in Slack even if you ask it by voice</font>_
	- speakers respond to as many questions as possible during the Q&amp;A slot in voice and respond to remaining questions after the class in Slack

<a name="after_dec_7"> </a>

* <font color=blue>(Posted: Dec. 6, 2026)</font> What you should do after Dec. 7's class
  - **<font color=red>Q&amp;A for projects not presented on Dec. 7</font>**
    1. I assign each of you who does not present on Dec. 7 one project you must ask a question about
	   - <font color=red>updated after the class: I fixed some of the broken assignments that assigned one to the same team.</font> now they should be ready
    1. everyone (whether you present or not) should ask one or more questions about any projects you are interested in
  - interactions (questions and responses) must happen in Slack
  - use the "Reply in Thread" button in Slack to respond to a question (and continue discussion if you like), so that multiple questions are not mixed up
  - in summary, you should
    1. ask questions
       - everybody not presenting on Dec. 7 should ask at least _three_ questions (i) one for a presentation, (ii) one for an assigned project, and (iii) additional questions for any projects, by <font color=red>Dec. 12 (Assignment 5)</font>
       - those who present on Dec. 7 should ask at least one question for any projects, by <font color=red>Dec. 12 (Assignment 5)</font>
    1. respond to questions
	   - teams should respond to questions asked by Dec. 12, no later than <font color=red>Dec. 19 (Assignment 6)</font>

* <font color=blue>(Posted: Nov. 30, 2026)</font> 
  - as announced already, there are no class today
  - a self-teaching notebook "How to Debug Programs" is released, which I hope will be useful to debug your code. it is also useful to study how AI-generated baseline code works. I encourage you to master these tools in this opportunity

* <font color=blue>(Posted: Nov. 25, 2026)</font> Today's plan
  - Miyabi is under maintenance until 22:00 (no Jupyter notebook today)
  - tell me your github account (see below)
  - [SIMD](slides/simd_arm.pdf)
  - team discussion toward presentation (see below)
  - [ILP](slides/ilp_arm.pdf)

* <font color=blue>(Posted: Nov. 22, 2026)</font>
  - please send a form for export control. The link is in UTOL assignment "Please submit this form to use Miyabi"

<a name="first_team_presentation"> </a>

* <font color=blue>(Posted: Nov. 23, 2026)</font> Detailed instructions for <font color=red>Assignment 4 (due Dec. 5)</font>, to prepare for the presentation session on Dec. 7
  - Visit the teams spreadsheet in the shared Google folder (the link is in UTOL).
  - **GitHub account:** I have created a GitHub organization, `parallel-distributed-programming`. Enter your GitHub account name in the spreadsheet (create an account if you don't have one yet). I will invite you to the organization and to the GitHub team `team-all`.
  - **Code:** Create a repository for your code in this organization and make it readable by `team-all`. To do so, go to the repository page, then "Settings" (gear icon) &gt; "Collaborators and teams" &gt; "Add teams". Write the URL of the repository in the teams spreadsheet. If you have already created a repository outside the organization, please create it again in this organization. Sorry for the duplicated work.
  - **Presentation slide deck:** Create your team's folder, named `team-xx`, under `scratch-space-for-info-sharing-among-team-members` in the shared Google folder (if your team hasn't done so yet). Upload your presentation to that folder (or create it as a Google Slides file). Write the URL of the slide deck in the teams spreadsheet.
  - **In UTOL:** Each member must submit a statement that your team has completed the above procedures. The URLs can (and should) be the same for all members of a team. Each member must also state who in your team actually participated in the discussion and collaboration.
  - Fill in the teams spreadsheet and submit to UTOL only if you actually participated in the discussion and contributed to the work.
  - Remember that the assignment is due Dec. 5 (two days before the presentation), and every team must be ready for the presentation, though not all teams can make a presentation due to time limitation.
  - AI use in this assignment:
    - OK to have AI generate baseline serial code
    - OK to ask AI about general strategies and methods for parallelization and optimization
    - OK to ask AI to help you debug your code and reason about performance
      (e.g., to locate a bug or explain a performance result; you should write the fix yourself)
    - OK to have AI summarize your experimental results and plot graphs
    - <font color=red>NOT OK</font> to have AI write parallelized/vectorized code, or optimize your code on your behalf
	- OK to have AI draft the initial version of your presentation, as long as you review and rewrite it thoroughly, until every single word of the final presentation is completely in your own and reflects what you actually did
    - <font color=red>NOT OK</font> to present AI-generated content as is, or with only minor edits, without thoroughly reviewing and understanding it (heavily AI-driven presentations are often easy to spot)
    - If unsure, ask yourself: is everything I say in my presentation something I witnessed myself, can explain, and can reproduce on my own, rather than just "what the AI said it did"? Do not ask AI to do too much for you to understand and explain to somebody else

* <font color=blue>(Posted: Nov. 16, 2026)</font> Today's plan
  - the class ends early at 18:00 today (sorry); you can use the classroom and zoom breakout rooms after that if you like
  - [SIMD](slides/simd_arm.pdf)
  - join slack. I invited everybody who submitted assignment 0 to Slack workspace Parallel and Distributed Programming 2026; visit [UTokyo Slack top page](https://utokyo.enterprise.slack.com/) and find the workspace
	* find and join your team's channel (`pd-2026-team-xx`)
  - discuss decide where to work (classroom or Zoom) and what to work on ; see the bullet below (**Things to do after the class Nov 09.**) and do them before/during the class

* <font color=blue>(Posted: Nov. 16, 2026)</font> Irregular schedules in coming weeks
  * Nov 23 (Mon): no class (holiday)
  * <font color=red>Nov 25 (Wed): we do have class</font>
  * Nov 30 (Mon): no class (reserved for mid-term exam, which we don't have)
  * <font color=red>Dec 07 (Mon): team presentations</font>

* <font color=blue>(Posted: Nov. 16, 2026)</font> Bonus notebook
  * `pd10_debug` : how to know what went wrong (how to debug your program)

* <font color=blue>(Posted: Nov. 16, 2026)</font> Format of team presentation on Dec 07 (Mon)
  * all teams must prepare for presentations about the projects
  * code and presentation materials must be submitted by that day and shared with everybody in the class (protocol details later)
  * due to time limit, randomly selected <font color=red>six teams</font> present them in the class
  * everybody must ask questions via sli.do (details later)
  * presentations must be 10 minutes and must include 
    * problem statement
	* brief algorithm description
	* a demo showing some meaningful results (graphics, texts, etc.); can be AI-generated serial code; can be video-recording to save time
	* prospect and/or progress about parallelization and optimizations

<a name="after_nov_09"> </a>

* <font color=blue>(Posted: Nov. 10, 2026)</font> **Things to do after the class Nov 09.**
  - Most of you decided on your teams quickly during the class yesterday. Thank you. Here are a few to-dos.
  - [1] On my side, I am trying to set up a Slack workspace so that you can communicate easily. I have been waiting for the apparent system issue between UTOL and Slack to be fixed, but it has been taking forever, so I am now taking a different route.
  - [2] If you didn't attend the class on Nov 9 (and intend to continue engaging), please open the Google spreadsheet and open the "Teams" tab to see the teams already formed. Try to join one that matches your interest. To do so, contact members of a team you are interested in (many of them have written their email on the sheet, and I believe and hope they are OK with being contacted), get approval to join, and write your team number in the sheet.
  - [3] If you are already in a team, here are a few more things to do.
	- I have renumbered teams to reflect discussion yesterday. Please confirm them.
	- I hope you are OK with being contacted by those who didn't attend on Nov 9; please leave your email address on the sheet if you haven't done so.
	- <font color="blue">**Decide where to work (classroom or Zoom):**</font> 
	  - Open the Google spreadsheet again and see the "Teams" tab. (The tab you worked on yesterday has been protected to prevent accidental edits.) Please decide where your team will work in later weeks. The idea is to avoid, or at least minimize, teams split between the classroom and Zoom, since it is difficult to have many such teams in one classroom. For teams whose members were all in the classroom on Nov 9, I suggested "r"; for teams in the opposite situation (everybody was on Zoom), I suggested "z". Please feel free to overwrite them in case they are not what you intend.
	  - For mixed teams, please discuss among members and decide either way. I wrote "r?" for such teams, mildly suggesting you work in the classroom, because I don't want to prevent anyone who wants to work in the classroom from doing so. In the original grouping I made, I never mixed those who prefer the classroom with those who prefer Zoom. Many of you said you are "flexible (do what other members do)," which I appreciate, so I hope many such teams will end up attending in person.
	  - It is fine for teams to be split occasionally for good reasons (e.g., a conference trip or international study). I believe we can also use other empty classrooms nearby for group work, for both purely in-person teams and split teams.

* <font color=blue>(Posted: Nov. 9, 2026)</font> Today's plan
  * [SIMD](slides/simd_arm.pdf)
  * Jupyter `pd07_simd` and `pd09_arm_asm`
  * Tentative grouping out (check 教材 / Course Materials section of [UTOL course page](https://utol.ecc.u-tokyo.ac.jp/lms/course?idnumber=2026_4884_4840-1004_01)); the goal is to make teams
	* Indicate where you are attending now (room or zoom) in the spreadsheet
	* Greet other members and briefly explain what your project is (2-3 min / member)
	* Exchange contact (email etc.) to discuss matters off class time
    * Each team should have 2 or 3 members (3 is preferred for redundancy) working on the same project
	* If your group has $>3$ participants today, you should split it into multiple teams each having 2 or 3 students (ignore those not present today)
	* Discuss how to form teams based on interests
	* If you make your team, write your team number (any unique ID) in the spreadsheet in the "team ID" column, so I can identify who are in the same team
	* Do it no later than this weekend (Sat. Nov 14), but try to do it today
	* If you make teams quickly (or your group is already the right size), start discussing the project 
  * Jupyter `pd08_ilp` ?
  
* <font color=blue>(Posted: Nov. 2, 2026)</font> Today's plan
  * [CUDA](slides/cuda.pdf)
  * Share [submissions to `pd02_app` (Making YOUR\_APP from scratch)](https://taura.github.io/parallel-distributed-programming/html/student_projects/2026/submissions/)
	* answer to the survey on this page by 2026/11/07 (Sat) -> Assignment 3
  * [OpenMP for GPU](slides/openmp_gpu.pdf)
  * Jupyter `pd05_omp_gpu`
  * Jupyter `pd06_visualize`

* <font color=blue>(Posted: Oct. 26, 2026)</font> Today's plan
  * [CUDA](slides/cuda.pdf)
  * Jupyter `pd04_cuda`

* <font color=blue>(Posted: Oct. 26, 2026)</font> 
  * Released "C++ primer" notebook `pd03_cpp` for those of you who are new to C++

* <font color=blue>(Posted: Oct. 19, 2026)</font> Today's plan
  * [OpenMP](slides/openmp.pdf)
  * Jupyter `pd01_omp`
  * Jupyter `pd02_app` (Making YOUR\_APP from scratch)
* <font color=blue>(Posted: Oct. 19, 2026)</font> Assignments
  * Assignment 1: `pd01_omp`, due Oct 31
  * Assignment 2: `pd02_app`, due Oct 31

* <font color=blue>(Posted: Oct. 5, 2026)</font> Today's plan
  * See the page [Getting Started with the Course Environment](html/get_started.html) and submit "Assignment 0"
  * [Introduction](slides/intro.pdf)
  * Receive your account during the class
  * Follow [Getting Started with the Course Environment](html/get_started.html), until you successfully fetch the first notebook (`pd00_intro`)!
  * Do not forget to submit a short reflection every week (posted on UTOL every week)
* <font color=blue>(Posted: Sep. 28, 2026)</font> 
  * This course uses Miyabi supercomputer and Jupyter server
  * To receive account and set up things, see the page [Getting Started with the Course Environment](html/get_started.html)
* <font color=blue>(Posted: Sep. 28, 2026)</font> The site is up!

# Slides

1. [Introduction](slides/intro.pdf)
1. [OpenMP](slides/openmp.pdf)
1. [CUDA](slides/cuda.pdf)
1. [OpenMP for GPU](slides/openmp_gpu.pdf)
1. [SIMD](slides/simd_arm.pdf)
1. [ILP (How to get nearly peak FLOPS)](slides/ilp_arm.pdf)
1. [What You Must Know about Memory, Caches, and Shared Memory](slides/memory.pdf)
1. [Analyzing Data Access of Algorithms and How to Make Them Cache-Friendly](slides/cache.pdf)
1. [Divide and Conquer](slides/divide_and_conquer.pdf)
1. [Neural Network Basics](slides/nn.pdf)
1. [Understanding Task Scheduling Algorithms](slides/worksteal.pdf)

# Languages

* All written materials (slides, home pages, etc.) will be in English
* Lectures will be in English

# Hands-on programming exercise

* You will have an access to latest CPU and GPU machines and hands-on experiences on parallel programming
* This year, I emphasize a programming model targetting both CPUs and GPUs (OpenMP + GPU offloading)

# How to get the credit

* <font color="blue">Jan. 6</font> Details released in [a separage page](html/credit.html)

# Topics covered

* Parallel Programming in Practice
  * It's easy! --- a quick and gentle introduction to parallel problem solving
  * Some examples of parallel problem solving and programming
* Taxonomy of parallel machines and programming models
  * What today's machines look like --- parallel computer architecture
    * Distributed memory machines
    * Multi-core / multi-socket nodes
    * SIMD instructions
  * Parallel programming models
    * Finding and expressing parallelism
    * Mapping computation onto compute resources
    * Coordination and communication
    * Examples of parallel programming languages/models
* Understanding performance of parallel programs (and achieving high performance)
  * The maximum performance of your CPU/GPU and why you don't get it for your program?
  * The maximum performance of memory and why you don't get it for your program?
  * How to reason about memory traffic of your programs
  * Provable bounds of greedy schedulers
  * Provable bounds of work-stealing schedulers
  * Cache miss bounds of work-stealing schedulers


