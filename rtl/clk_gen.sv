// System clock for the co-processor.
// Default: the board's 100 MHz clock, passed straight through (this is also what simulation uses).
// With TITAN_CLK_50 defined (fpga/build_50mhz.tcl does this), an MMCM makes 50 MHz from it:
// VCO = 100 MHz x 10 = 1000 MHz, divided by 20. Used while the design's slowest path is longer than 10 ns.
module clk_gen (
    input  logic clk_in,      // 100 MHz from the board
    output logic clk_out,     // system clock
    output logic locked       // 1 when clk_out is stable
);
`ifdef TITAN_CLK_50
    logic clk_mmcm, clk_fb;
    MMCME2_BASE #(
        .BANDWIDTH("OPTIMIZED"),
        .CLKIN1_PERIOD(10.0),
        .DIVCLK_DIVIDE(1),
        .CLKFBOUT_MULT_F(10.0),
        .CLKFBOUT_PHASE(0.0),
        .CLKOUT0_DIVIDE_F(20.0),
        .CLKOUT0_DUTY_CYCLE(0.5),
        .CLKOUT0_PHASE(0.0),
        .STARTUP_WAIT("FALSE")
    ) u_mmcm (
        .CLKIN1(clk_in), .CLKFBIN(clk_fb), .CLKFBOUT(clk_fb), .CLKFBOUTB(),
        .CLKOUT0(clk_mmcm), .CLKOUT0B(), .CLKOUT1(), .CLKOUT1B(), .CLKOUT2(), .CLKOUT2B(),
        .CLKOUT3(), .CLKOUT3B(), .CLKOUT4(), .CLKOUT5(), .CLKOUT6(),
        .LOCKED(locked), .PWRDWN(1'b0), .RST(1'b0)
    );
    BUFG u_bufg (.I(clk_mmcm), .O(clk_out));
`else
    assign clk_out = clk_in;
    assign locked  = 1'b1;
`endif
endmodule
