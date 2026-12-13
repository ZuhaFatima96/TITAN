# Build the bitstream with a 50 MHz system clock (no project needed). Use this while the 100 MHz
# build (build.tcl) does not meet timing. Same steps, results in fpga/out50/:
#   cd fpga
#   vivado -mode batch -source build_50mhz.tcl    (or in the Vivado Tcl Console: source C:/titan-redo/fpga/build_50mhz.tcl)
# Results go to fpga/out50/: bitstream, utilisation, timing and power reports.
set part xc7a100tcsg324-1
set here [file dirname [file normalize [info script]]]
set out  $here/out50
file mkdir $out

read_verilog -sv [list \
    $here/../rtl/clk_gen.sv \
    $here/../rtl/deadline_queue.sv \
    $here/../rtl/sched_core.sv \
    $here/../rtl/uart_rx.sv \
    $here/../rtl/uart_tx.sv \
    $here/../rtl/cmd_bridge.sv \
    $here/../rtl/top_nexys_a7.sv ]
read_xdc $here/nexys_a7_100t.xdc

synth_design -top top_nexys_a7 -part $part -verilog_define TITAN_CLK_50 -generic CLKS_PER_BIT=434
report_utilization -file $out/util_synth.rpt
report_utilization -hierarchical -file $out/util_hier_synth.rpt

opt_design
place_design
phys_opt_design
route_design

report_utilization -file $out/util.rpt
report_utilization -hierarchical -file $out/util_hier.rpt
report_timing_summary -max_paths 10 -file $out/timing.rpt
report_power -file $out/power.rpt
report_drc -file $out/drc.rpt
write_bitstream -force $out/titan_sched_50mhz.bit

# one-line summary for the paper table (the system clock is 50 MHz, period 20 ns)
set wns [get_property SLACK [get_timing_paths -max_paths 1 -nworst 1 -setup]]
puts "DONE: worst setup slack = $wns ns at 50 MHz (positive = timing met)"
