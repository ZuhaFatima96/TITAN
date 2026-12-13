// Turns UART bytes into co-processor commands and sends DECIDE answers back.
//
// Host -> FPGA (numbers little-endian):
//   0x01 ARRIVE  slot (bit 7 = critical job), C[2], D[2], v[2], d[4]
//   0x02 REMOVE  slot
//   0x03 RUN     slot, ticks[4]
//   0x04 DECIDE  t[4], cur (0xFF = none), flags (bit0 = noisy)   -> 4 bytes back
//   0x05 CLEAR
//   0x06 WRITEW  addr, data[4]          (weight words 0..255)
//   0x07 PING                                                    -> 0xA5 back
//   0x08 WRITEW2 addr[2], data[4]       (any weight word; needed for H = 32)
// DECIDE answer: slot (0xFF = no job), status (bit0 guard passed or critical job,
//                bit1 no job, bit2 critical job first), cycles[2]
module cmd_bridge (
    input  logic        clk,
    input  logic        rst,
    input  logic [7:0]  rx_data,
    input  logic        rx_valid,
    output logic [7:0]  tx_data,
    output logic        tx_valid,
    input  logic        tx_ready,
    output logic        cmd_valid,
    input  logic        cmd_ready,
    output logic [2:0]  cmd_op,
    output logic [4:0]  cmd_slot,
    output logic [15:0] cmd_c,
    output logic [15:0] cmd_dd,
    output logic [15:0] cmd_v,
    output logic [31:0] cmd_x,
    output logic [5:0]  cmd_cur,
    output logic        cmd_noisy,
    output logic        cmd_crit,
    input  logic        res_valid,
    input  logic [4:0]  res_slot,
    input  logic        res_none,
    input  logic        res_guard,
    input  logic        res_crit,
    input  logic [15:0] res_cycles,
    output logic        w_we,
    output logic [9:0]  w_addr,
    output logic [31:0] w_data
);
    localparam logic [2:0] B_OP = 3'd0, B_PAY = 3'd1, B_EXEC = 3'd2, B_WAIT = 3'd3, B_TX = 3'd4;

    logic [2:0] st;
    logic [7:0] op;
    logic [3:0] need, got;
    logic [7:0] pay [0:10];
    logic [7:0] resp [0:3];
    logic [2:0] n_resp, sent;

    function automatic logic [3:0] payload_len(input logic [7:0] code);
        case (code)
            8'h01: return 4'd11;
            8'h02: return 4'd1;
            8'h03: return 4'd5;
            8'h04: return 4'd6;
            8'h06: return 4'd5;
            8'h08: return 4'd6;
            default: return 4'd0;
        endcase
    endfunction

    // command fields straight from the payload bytes
    always_comb begin
        cmd_slot  = pay[0][4:0];
        cmd_c     = {pay[2], pay[1]};
        cmd_dd    = {pay[4], pay[3]};
        cmd_v     = {pay[6], pay[5]};
        cmd_cur   = 6'h20;
        cmd_noisy = 1'b0;
        cmd_crit  = 1'b0;
        cmd_op    = 3'd0;
        cmd_x     = 32'd0;
        case (op)
            8'h01: begin cmd_op = 3'd1; cmd_x = {pay[10], pay[9], pay[8], pay[7]}; cmd_crit = pay[0][7]; end
            8'h02: begin cmd_op = 3'd2; end
            8'h03: begin cmd_op = 3'd3; cmd_x = {pay[4], pay[3], pay[2], pay[1]}; end
            8'h04: begin
                cmd_op    = 3'd4;
                cmd_x     = {pay[3], pay[2], pay[1], pay[0]};
                cmd_cur   = (pay[4] == 8'hFF) ? 6'h20 : {1'b0, pay[4][4:0]};
                cmd_noisy = pay[5][0];
            end
            8'h05: begin cmd_op = 3'd5; end
            default: ;
        endcase
        if (op == 8'h08) begin
            w_addr = {pay[1][1:0], pay[0]};
            w_data = {pay[5], pay[4], pay[3], pay[2]};
        end else begin
            w_addr = {2'b00, pay[0]};
            w_data = {pay[4], pay[3], pay[2], pay[1]};
        end
    end

    always_ff @(posedge clk) begin
        cmd_valid <= 1'b0;
        w_we      <= 1'b0;
        if (rst) begin
            st       <= B_OP;
            tx_valid <= 1'b0;
        end else begin
            case (st)
            B_OP: if (rx_valid) begin
                op   <= rx_data;
                need <= payload_len(rx_data);
                got  <= 4'd0;
                st   <= (payload_len(rx_data) == 4'd0) ? B_EXEC : B_PAY;
            end
            B_PAY: if (rx_valid) begin
                pay[got] <= rx_data;
                got <= got + 4'd1;
                if (got + 4'd1 == need) st <= B_EXEC;
            end
            B_EXEC: begin
                case (op)
                8'h01, 8'h02, 8'h03, 8'h05: if (cmd_ready && !cmd_valid) begin
                    cmd_valid <= 1'b1;
                    st <= B_OP;
                end
                8'h04: if (cmd_ready && !cmd_valid) begin
                    cmd_valid <= 1'b1;
                    st <= B_WAIT;
                end
                8'h06, 8'h08: begin
                    w_we <= 1'b1;
                    st <= B_OP;
                end
                8'h07: begin
                    resp[0] <= 8'hA5;
                    n_resp  <= 3'd1;
                    sent    <= 3'd0;
                    st      <= B_TX;
                end
                default: st <= B_OP;                    // unknown opcode: ignore
                endcase
            end
            B_WAIT: if (res_valid) begin
                resp[0] <= res_none ? 8'hFF : {3'd0, res_slot};
                resp[1] <= {5'd0, res_crit, res_none, res_guard};
                resp[2] <= res_cycles[7:0];
                resp[3] <= res_cycles[15:8];
                n_resp  <= 3'd4;
                sent    <= 3'd0;
                st      <= B_TX;
            end
            B_TX: begin
                if (tx_valid && tx_ready) begin
                    tx_valid <= 1'b0;
                    sent <= sent + 3'd1;
                    if (sent + 3'd1 == n_resp) st <= B_OP;
                end else if (!tx_valid) begin
                    tx_data  <= resp[sent[1:0]];
                    tx_valid <= 1'b1;
                end
            end
            default: st <= B_OP;
            endcase
        end
    end
endmodule
