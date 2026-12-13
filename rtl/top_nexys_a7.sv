// Top level for the Digilent Nexys A7-100T (xc7a100tcsg324-1).
// The PC talks to the scheduler co-processor over the board's USB-UART.
// LED0 blinks (alive), LED1 = last answer used the EDF guard, LED2 = last answer used the scorer,
// LED3 toggles on every DECIDE.
// H = hidden units of the network (4, 8, 16 or 32); the trained design uses 16.
// Clock: 100 MHz by default; 50 MHz when built with TITAN_CLK_50 (fpga/build_50mhz.tcl), which
// also sets CLKS_PER_BIT = 434 so the UART stays at 115200 baud.
module top_nexys_a7 #(
    parameter int CLKS_PER_BIT = 868,         // 115200 baud at 100 MHz (434 at 50 MHz)
    parameter int H = 16
) (
    input  logic       CLK100MHZ,
    input  logic       CPU_RESETN,
    input  logic       UART_TXD_IN,           // PC -> FPGA
    output logic       UART_RXD_OUT,          // FPGA -> PC
    output logic [3:0] LED
);
    logic clk, clk_locked;
    clk_gen u_clk (.clk_in(CLK100MHZ), .clk_out(clk), .locked(clk_locked));

    // reset while the button is pressed or the clock is not yet stable
    logic [1:0] rst_sync;
    logic rst;
    always_ff @(posedge clk) rst_sync <= {rst_sync[0], ~CPU_RESETN | ~clk_locked};
    assign rst = rst_sync[1];

    logic [7:0]  rx_data, tx_data;
    logic        rx_valid, tx_valid, tx_ready;
    logic        cmd_valid, cmd_ready, cmd_noisy, cmd_crit;
    logic [2:0]  cmd_op;
    logic [4:0]  cmd_slot;
    logic [15:0] cmd_c, cmd_dd, cmd_v;
    logic [31:0] cmd_x;
    logic [5:0]  cmd_cur;
    logic        res_valid, res_none, res_guard, res_crit;
    logic [4:0]  res_slot;
    logic [15:0] res_cycles;
    logic        w_we;
    logic [9:0]  w_addr;
    logic [31:0] w_data;

    uart_rx #(.CLKS_PER_BIT(CLKS_PER_BIT)) u_rx (
        .clk(clk), .rst(rst), .rx(UART_TXD_IN), .data(rx_data), .valid(rx_valid));
    uart_tx #(.CLKS_PER_BIT(CLKS_PER_BIT)) u_tx (
        .clk(clk), .rst(rst), .data(tx_data), .valid(tx_valid), .ready(tx_ready), .tx(UART_RXD_OUT));

    cmd_bridge u_bridge (
        .clk(clk), .rst(rst),
        .rx_data(rx_data), .rx_valid(rx_valid),
        .tx_data(tx_data), .tx_valid(tx_valid), .tx_ready(tx_ready),
        .cmd_valid(cmd_valid), .cmd_ready(cmd_ready), .cmd_op(cmd_op), .cmd_slot(cmd_slot),
        .cmd_c(cmd_c), .cmd_dd(cmd_dd), .cmd_v(cmd_v), .cmd_x(cmd_x), .cmd_cur(cmd_cur),
        .cmd_noisy(cmd_noisy), .cmd_crit(cmd_crit),
        .res_valid(res_valid), .res_slot(res_slot), .res_none(res_none), .res_guard(res_guard),
        .res_crit(res_crit), .res_cycles(res_cycles),
        .w_we(w_we), .w_addr(w_addr), .w_data(w_data));

    sched_core #(.H(H)) u_core (
        .clk(clk), .rst(rst),
        .cmd_valid(cmd_valid), .cmd_ready(cmd_ready), .cmd_op(cmd_op), .cmd_slot(cmd_slot),
        .cmd_c(cmd_c), .cmd_dd(cmd_dd), .cmd_v(cmd_v), .cmd_x(cmd_x), .cmd_cur(cmd_cur),
        .cmd_noisy(cmd_noisy), .cmd_crit(cmd_crit),
        .res_valid(res_valid), .res_slot(res_slot), .res_none(res_none), .res_guard(res_guard),
        .res_crit(res_crit), .res_cycles(res_cycles),
        .w_we(w_we), .w_addr(w_addr), .w_data(w_data));

    logic [26:0] blink;
    logic        last_guard, last_score, toggle;
    always_ff @(posedge clk) begin
        blink <= blink + 27'd1;
        if (rst) begin
            last_guard <= 1'b0;
            last_score <= 1'b0;
            toggle     <= 1'b0;
        end else if (res_valid) begin
            last_guard <= res_guard && !res_none;
            last_score <= !res_guard && !res_none;
            toggle     <= ~toggle;
        end
    end
    assign LED = {toggle, last_score, last_guard, blink[26]};
endmodule
