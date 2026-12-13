@echo off
rem Run the RTL check in Vivado's simulator. Open a command prompt, run Vivado's settings64.bat, then:
rem   run_xsim.bat                          trained model, 3,737 decisions
rem   run_xsim.bat ..\vec_mc\vectors.txt    20% critical jobs
rem The chosen vectors file is copied to vectors.txt in this folder, which the testbench reads.
rem (A -testplusarg VECTORS=... does not survive Windows batch files: they split it at the "=".)
cd /d "%~dp0"
set "VEC=%~1"
if "%VEC%"=="" set "VEC=..\vec_trained\vectors.txt"
copy /y "%VEC%" vectors.txt >nul || (echo cannot find %VEC% & exit /b 1)
call xvlog -sv ../../rtl/deadline_queue.sv ../../rtl/sched_core.sv tb_sched_core.sv || exit /b 1
call xelab tb_sched_core -s tb_sim || exit /b 1
call xsim tb_sim --runall
