# Build the bitstream in Vivado batch mode (no project needed):
#   cd fpga
#   vivado -mode batch -source build.tcl
# Results go to fpga/out/: bitstream, utilisation, timing and power reports.
set part xc7a100tcsg324-1
set here [file dirname [file normalize [info script]]]
set out  $here/out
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

synth_design -top top_nexys_a7 -part $part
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
write_bitstream -force $out/titan_sched.bit

# one-line summary for the paper table
set wns [get_property SLACK [get_timing_paths -max_paths 1 -nworst 1 -setup]]
puts "DONE: worst setup slack = $wns ns at 100 MHz (positive = timing met)"
