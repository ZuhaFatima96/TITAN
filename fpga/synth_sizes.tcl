# Network-size sweep: implement the design for H = 4, 8 and 16 hidden units (32 on request) and
# record resources, timing and power (no bitstreams). Uses the 50 MHz clock, like build_50mhz.tcl.
#   cd fpga
#   vivado -mode batch -source synth_sizes.tcl                 (H = 4, 8 and 16)
#   vivado -mode batch -source synth_sizes.tcl -tclargs 32     (one size only)
# H = 32 is much larger and may not finish routing; if the router sits in one "Global Iteration"
# for more than about 30 minutes, cancel it: the other sizes are already in the summary.
# Results: fpga/out/sizes50/H<h>/ (reports) and fpga/out/sizes50/size_summary.csv (one line per size).
set part xc7a100tcsg324-1
set here [file dirname [file normalize [info script]]]
set out  $here/out/sizes50
file mkdir $out

proc util_value {rpt name} {
    # report rows look like: | Slice LUTs | 4436 | 0 | 63400 | 7.00 |
    if {[regexp "\\|\\s*$name\\s*\\|\\s*(\[0-9.\]+)" $rpt -> v]} { return $v }
    return NA
}

set sizes {4 8 16}
if {$argc > 0} { set sizes $argv }
if {![file exists $out/size_summary.csv]} {
    set csv [open $out/size_summary.csv w]
    puts $csv "H,slice_luts,slice_registers,dsps,bram_tiles,wns_ns,total_power_w,dynamic_power_w"
    close $csv
}

foreach H $sizes {
    set dir $out/H$H
    file mkdir $dir
    read_verilog -sv [list \
        $here/../rtl/clk_gen.sv \
    $here/../rtl/deadline_queue.sv \
        $here/../rtl/sched_core.sv \
        $here/../rtl/uart_rx.sv \
        $here/../rtl/uart_tx.sv \
        $here/../rtl/cmd_bridge.sv \
        $here/../rtl/top_nexys_a7.sv ]
    read_xdc $here/nexys_a7_100t.xdc
    synth_design -top top_nexys_a7 -part $part -verilog_define TITAN_CLK_50 -generic CLKS_PER_BIT=434 -generic H=$H
    opt_design
    place_design
    phys_opt_design
    route_design
    report_utilization -file $dir/util.rpt
    report_utilization -hierarchical -file $dir/util_hier.rpt
    report_timing_summary -max_paths 10 -file $dir/timing.rpt
    report_power -file $dir/power.rpt
    set u [report_utilization -return_string]
    set p [report_power -return_string]
    set wns [get_property SLACK [get_timing_paths -max_paths 1 -nworst 1 -setup]]
    set tot NA
    set dyn NA
    regexp {Total On-Chip Power \(W\)\s*\|\s*([0-9.]+)} $p -> tot
    regexp {Dynamic \(W\)\s*\|\s*([0-9.]+)} $p -> dyn
    set csv [open $out/size_summary.csv a]
    puts $csv "$H,[util_value $u {Slice LUTs}],[util_value $u {Slice Registers}],[util_value $u DSPs],[util_value $u {Block RAM Tile}],$wns,$tot,$dyn"
    close $csv
    puts "DONE H=$H: worst setup slack $wns ns at 50 MHz"
    close_project
}
puts "size sweep finished: $out/size_summary.csv"
