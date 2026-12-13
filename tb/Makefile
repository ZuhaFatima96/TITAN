# cocotb + Icarus Verilog.  Usage:  make            (core replay test)
#                                    make VECTORS=/path/vectors.txt
SIM ?= icarus
TOPLEVEL_LANG = verilog
RTL = $(abspath ../rtl)
VERILOG_SOURCES = $(RTL)/deadline_queue.sv $(RTL)/sched_core.sv
COMPILE_ARGS += -g2012
COCOTB_TOPLEVEL = sched_core
TOPLEVEL = sched_core
COCOTB_TEST_MODULES = test_sched_core
MODULE = test_sched_core
include $(shell cocotb-config --makefiles)/Makefile.sim
