// Plain SystemVerilog testbench for Vivado's simulator (xsim); also runs in Icarus (-g2012).
// Replays a vectors.txt written by sim/scripts/make_vectors.py into sched_core and checks every
// DECIDE answer (job slot and status) against the Python golden model.
//
// Vivado, batch (Windows: open the "Vivado Tcl Shell" or a command prompt after settings64.bat):
//   cd tb/xsim
//   xvlog -sv ../../rtl/deadline_queue.sv ../../rtl/sched_core.sv tb_sched_core.sv
//   xelab tb_sched_core -s tb_sim
//   xsim tb_sim -R -testplusarg VECTORS=../vec_trained/vectors.txt
// (run_xsim.bat / run_xsim.sh do the same). Vivado GUI: add the two RTL files and this file,
// set tb_sched_core as the simulation top, add "-testplusarg VECTORS=<full path to vectors.txt>"
// to the xsim more-options setting, then Run Behavioral Simulation and "run all".
module tb_sched_core;
    logic        clk = 1'b0;
    logic        rst = 1'b1;
    always #5 clk = ~clk;                      // 100 MHz

    logic        cmd_valid = 1'b0, cmd_noisy = 1'b0, cmd_crit = 1'b0;
    logic        cmd_ready;
    logic [2:0]  cmd_op = 3'd0;
    logic [4:0]  cmd_slot = 5'd0;
    logic [15:0] cmd_c = 16'd0, cmd_dd = 16'd0, cmd_v = 16'd0;
    logic [31:0] cmd_x = 32'd0;
    logic [5:0]  cmd_cur = 6'h20;
    logic        res_valid, res_none, res_guard, res_crit;
    logic [4:0]  res_slot;
    logic [15:0] res_cycles;
    logic        w_we = 1'b0;
    logic [9:0]  w_addr = 10'd0;
    logic [31:0] w_data = 32'd0;

    sched_core dut (
        .clk(clk), .rst(rst),
        .cmd_valid(cmd_valid), .cmd_ready(cmd_ready), .cmd_op(cmd_op), .cmd_slot(cmd_slot),
        .cmd_c(cmd_c), .cmd_dd(cmd_dd), .cmd_v(cmd_v), .cmd_x(cmd_x), .cmd_cur(cmd_cur),
        .cmd_noisy(cmd_noisy), .cmd_crit(cmd_crit),
        .res_valid(res_valid), .res_slot(res_slot), .res_none(res_none), .res_guard(res_guard),
        .res_crit(res_crit), .res_cycles(res_cycles),
        .w_we(w_we), .w_addr(w_addr), .w_data(w_data));

    // one command: set the fields first, then pulse cmd_valid for one clock
    task automatic send(input logic [2:0] op);
        @(negedge clk);
        while (!cmd_ready) @(negedge clk);
        cmd_op = op;
        cmd_valid = 1'b1;
        @(negedge clk);
        cmd_valid = 1'b0;
    endtask

    integer fd, code, done;
    longint a0, a1, a2, a3, a4, a5;
    integer decisions = 0, mismatches = 0;
    integer n_status [0:2];
    integer max_cyc [0:2];
    longint got, status;
    string path;
    reg [7:0] kind;

    initial begin
        n_status[0] = 0; n_status[1] = 0; n_status[2] = 0;
        max_cyc[0] = 0; max_cyc[1] = 0; max_cyc[2] = 0;
        if (!$value$plusargs("VECTORS=%s", path)) path = "vectors.txt";
        fd = $fopen(path, "r");
        if (fd == 0) begin
            $display("cannot open %0s (pass +VECTORS=<path> / -testplusarg VECTORS=<path>)", path);
            $finish;
        end
        repeat (4) @(negedge clk);
        rst = 1'b0;
        done = 0;
        while (!done) begin
            code = $fscanf(fd, " %c", kind);
            if (code != 1) done = 1;
            else case (kind)
            "W": begin
                code = $fscanf(fd, "%d %d", a0, a1);
                @(negedge clk);
                w_we = 1'b1; w_addr = a0[9:0]; w_data = a1[31:0];
                @(negedge clk);
                w_we = 1'b0;
            end
            "A": begin                                  // slot C D v d crit
                code = $fscanf(fd, "%d %d %d %d %d %d", a0, a1, a2, a3, a4, a5);
                cmd_slot = a0[4:0]; cmd_c = a1[15:0]; cmd_dd = a2[15:0]; cmd_v = a3[15:0];
                cmd_x = a4[31:0]; cmd_crit = a5[0];
                send(3'd1);
                cmd_crit = 1'b0;
            end
            "R": begin
                code = $fscanf(fd, "%d", a0);
                cmd_slot = a0[4:0];
                send(3'd2);
            end
            "U": begin
                code = $fscanf(fd, "%d %d", a0, a1);
                cmd_slot = a0[4:0]; cmd_x = a1[31:0];
                send(3'd3);
            end
            "C": send(3'd5);
            "D": begin                                  // t cur noisy expected_slot expected_status
                code = $fscanf(fd, "%d %d %d %d %d", a0, a1, a2, a3, a4);
                cmd_x = a0[31:0];
                cmd_cur = (a1 < 0) ? 6'h20 : {1'b0, a1[4:0]};
                cmd_noisy = a2[0];
                send(3'd4);
                cmd_cur = 6'h20;
                cmd_noisy = 1'b0;
                while (!res_valid) @(negedge clk);
                got = res_none ? -1 : res_slot;
                status = res_crit ? 2 : res_guard;
                decisions = decisions + 1;
                if (!res_none) begin
                    n_status[status] = n_status[status] + 1;
                    if (res_cycles > max_cyc[status]) max_cyc[status] = res_cycles;
                end
                if (got != a3 || status != a4) begin
                    mismatches = mismatches + 1;
                    if (mismatches <= 5)
                        $display("MISMATCH decision %0d: got slot %0d status %0d, expected %0d status %0d",
                                 decisions, got, status, a3, a4);
                end
            end
            default: ;
            endcase
        end
        $display("decisions %0d (scorer %0d, EDF guard %0d, critical first %0d)",
                 decisions, n_status[0], n_status[1], n_status[2]);
        $display("max clock cycles: scorer %0d, guard %0d, critical %0d", max_cyc[0], max_cyc[1], max_cyc[2]);
        if (mismatches == 0) $display("PASS: all %0d decisions match the Python model", decisions);
        else                 $display("FAIL: %0d mismatches", mismatches);
        $finish;
    end
endmodule
