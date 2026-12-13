# Load the 50 MHz bitstream (from build_50mhz.tcl) into the board over USB-JTAG:
#   vivado -mode batch -source program_50mhz.tcl    (or in the Tcl Console: source C:/titan-redo/fpga/program_50mhz.tcl)
set here [file dirname [file normalize [info script]]]
open_hw_manager
connect_hw_server
open_hw_target
set dev [lindex [get_hw_devices xc7a100t*] 0]
current_hw_device $dev
set_property PROGRAM.FILE $here/out50/titan_sched_50mhz.bit $dev
program_hw_devices $dev
puts "programmed"
close_hw_manager
