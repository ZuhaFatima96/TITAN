// Scheduler co-processor core.
//
// Holds the pending jobs (job table + deadline-sorted queue) and answers DECIDE:
//   1. guard walk: go through the queue in deadline order, add up remaining budgets,
//      compute each job's laxity and the 8-bit features.
//      - if a critical job is pending, answer the first critical job in deadline order
//        (mixed criticality: critical jobs always run first, in EDF order);
//      - else, if no laxity is negative, EDF is safe: answer the head of the queue.
//   2. otherwise score every pending job with the int8 network and answer the best one.
// The maths matches sim/titan_sim/quant.py (IntModel) and hwmodel.py bit for bit.
//
// Commands (one at a time, when cmd_ready is high):
//   ARRIVE  slot, C=cmd_c, D=cmd_dd (relative deadline), v=cmd_v, d=cmd_x (absolute deadline),
//           cmd_crit = 1 for a critical job
//   REMOVE  slot
//   RUN     slot, ticks=cmd_x
//   DECIDE  t=cmd_x, cur=cmd_cur (bit 5 set = no running job), noisy=cmd_noisy
//   CLEAR   empty the table
// Weights and settings live in a register file written through w_we/w_addr/w_data.
// Its layout depends on H (see sim/titan_sim/export.py); for H = 16 it is 218 words.
// Per-job inputs to the network: 4 as before plus a 5th, the overrun (how far a job has run past
// its budget). A model without the 5th input simply has zero weights for it.
module sched_core #(
    parameter int N  = 32,   // job slots (max 32)
    parameter int H  = 16,   // hidden units = parallel MAC lanes: 4, 8, 16 or 32
    parameter int AW = 40    // width of sums
) (
    input  logic        clk,
    input  logic        rst,
    input  logic        cmd_valid,
    output logic        cmd_ready,
    input  logic [2:0]  cmd_op,
    input  logic [4:0]  cmd_slot,
    input  logic [15:0] cmd_c,
    input  logic [15:0] cmd_dd,
    input  logic [15:0] cmd_v,
    input  logic [31:0] cmd_x,
    input  logic [5:0]  cmd_cur,
    input  logic        cmd_noisy,
    input  logic        cmd_crit,
    output logic        res_valid,
    output logic [4:0]  res_slot,
    output logic        res_none,
    output logic        res_guard,
    output logic        res_crit,
    output logic [15:0] res_cycles,
    input  logic        w_we,
    input  logic [9:0]  w_addr,
    input  logic [31:0] w_data
);
    localparam logic [2:0] OP_ARRIVE = 3'd1, OP_REMOVE = 3'd2, OP_RUN = 3'd3,
                           OP_DECIDE = 3'd4, OP_CLEAR = 3'd5;
    // weight file layout (32-bit words). A "column" is H int8 weights, one per MAC lane,
    // packed 4 per word (WPC words). Columns: Ws (4), Wa (H), Wb (H), Wc (4).
    localparam int WPC      = H / 4;
    localparam int NCOL     = 2 * H + 8;
    localparam int COL_WS   = 0;
    localparam int COL_WA   = 4;
    localparam int COL_WB   = 4 + H;
    localparam int COL_WC   = 4 + 2 * H;
    localparam int ADDR_WD  = NCOL * WPC;        // H words: Wd row h (4 int8)
    localparam int ADDR_WO  = ADDR_WD + H;       // WPC words: wo
    localparam int ADDR_BS  = ADDR_WO + WPC;     // H words: bs (int32)
    localparam int ADDR_BB  = ADDR_BS + H;       // H words: b (int32)
    localparam int ADDR_SH  = ADDR_BB + H;       // shifts
    localparam int ADDR_CFG = ADDR_SH + 1;       // bit 0: skip the guard when budgets are estimates
    localparam int ADDR_WD5 = ADDR_CFG + 1;      // WPC words: Wd column 5 (overrun input)
    localparam int NWORDS   = ADDR_WD5 + WPC;
    localparam int WAB      = $clog2(NWORDS);    // address bits used
    localparam int AWA      = $clog2(H * 127 * 127) + 2;   // stored a = Wa phi (before its shift)
    // feature shifts (features.py)
    localparam int K_R = 5, K_T = 7, K_L = 7, K_RT = 10, K_M = 8, K_V = 2;

    localparam logic [3:0] ST_IDLE = 4'd0, ST_A1 = 4'd1, ST_APHI = 4'd2, ST_A2 = 4'd3,
                           ST_ASTORE = 4'd4, ST_GWALK = 4'd5, ST_GCHECK = 4'd6, ST_B1 = 4'd7,
                           ST_BMID = 4'd8, ST_B2 = 4'd9, ST_BEND = 4'd10, ST_SCORE = 4'd11,
                           ST_DONE = 4'd12;

    // ---------------- helpers ----------------
    function automatic logic [7:0] mlog2_16(input logic [15:0] x);
        logic [3:0]  kk;
        logic [15:0] rest;
        logic [18:0] frac;
        kk = 4'd0;
        for (int b = 0; b < 16; b++) begin
            if (x[b]) kk = 4'(b);
        end
        rest = x - (16'd1 << kk);
        frac = {rest, 3'b000} >> kk;
        return (x == 16'd0) ? 8'd0 : {1'b0, kk, frac[2:0]};
    endfunction

    function automatic logic [7:0] clamp_u7(input logic signed [AW-1:0] x);
        if (x < 0)        return 8'd0;
        else if (x > 127) return 8'd127;
        else              return x[7:0];
    endfunction

    function automatic logic [7:0] clamp_s8(input logic signed [AW-1:0] x);
        if (x < -128)     return 8'h80;
        else if (x > 127) return 8'h7f;
        else              return x[7:0];
    endfunction

    // round half up, then arithmetic shift right by k
    function automatic logic signed [AW-1:0] shift_round(input logic signed [AW-1:0] x, input logic [4:0] k);
        logic signed [AW-1:0] half;
        if (k == 5'd0) return x;
        half = AW'(1) <<< (k - 5'd1);
        return (x + half) >>> k;
    endfunction

    // ---------------- weight register file ----------------
    logic [31:0] wmem [0:(1 << WAB) - 1];
    always_ff @(posedge clk) begin
        if (w_we && (w_addr < 10'(NWORDS))) wmem[w_addr[WAB-1:0]] <= w_data;
    end
    logic [4:0] sh_phi, sh_a, sh_b, sh_c, sh_d, sh_h;
    assign sh_phi = wmem[ADDR_SH][4:0];
    assign sh_a   = wmem[ADDR_SH][9:5];
    assign sh_b   = wmem[ADDR_SH][14:10];
    assign sh_c   = wmem[ADDR_SH][19:15];
    assign sh_d   = wmem[ADDR_SH][24:20];
    assign sh_h   = wmem[ADDR_SH][29:25];
    logic skip_guard_noisy;                  // config: always use the scorer when budgets are estimates
    assign skip_guard_noisy = wmem[ADDR_CFG][0];

    // ---------------- state ----------------
    logic [3:0]  state;
    logic [4:0]  k;
    logic [5:0]  i;
    logic [5:0]  iss;
    logic [4:0]  slot_r;
    logic [7:0]  s_feat [0:3];
    logic [31:0] t_r;
    logic [5:0]  cur_r;
    logic        noisy_r;
    logic [15:0] cyc;
    logic signed [AW-1:0] total, margin;
    logic [39:0] xbuf [0:N-1];
    logic [4:0]  sbuf [0:N-1];
    logic [7:0]  g_r [0:3];
    logic        hi_seen;                    // a critical job was found in the guard walk
    logic [4:0]  hi_slot;

    logic signed [AW-1:0] acc [0:H-1];
    logic signed [AW-1:0] tmp [0:H-1];
    logic signed [AW-1:0] u_r [0:H-1];
    logic [7:0]  phi_r [0:H-1];
    logic [15:0] p_vec [0:H-1];       // pooled sum of phi over pending jobs

    // job table
    logic signed [31:0] r_tab [0:N-1];   // remaining budget C - (ticks run); negative = overrun
    logic [8*H-1:0]     phi_tab [0:N-1];
    logic [AWA*H-1:0]   a_tab [0:N-1];
    logic [N-1:0]       crit_tab;

    // ---------------- deadline queue ----------------
    logic          q_ins, q_del, q_clr;
    logic [N-1:0]  q_valid;
    logic [N*32-1:0] q_d;
    logic [N*5-1:0]  q_slot;
    logic [$clog2(N+1)-1:0] count;

    assign q_ins = (state == ST_IDLE) && cmd_valid && (cmd_op == OP_ARRIVE);
    assign q_del = (state == ST_IDLE) && cmd_valid && (cmd_op == OP_REMOVE);
    assign q_clr = (state == ST_IDLE) && cmd_valid && (cmd_op == OP_CLEAR);

    deadline_queue #(.N(N), .SW(5)) u_queue (
        .clk(clk), .rst(rst), .clr(q_clr),
        .ins(q_ins), .ins_d(cmd_x), .ins_slot(cmd_slot),
        .del(q_del), .del_slot(cmd_slot),
        .q_valid(q_valid), .q_d(q_d), .q_slot(q_slot), .count(count)
    );

    assign cmd_ready = (state == ST_IDLE);

    // ---------------- MAC lanes: acc[h] += W[column][h] * x ----------------
    logic [6:0]          mac_col;
    logic signed [15:0]  mac_x;
    logic signed [7:0]   col_w [0:H-1];
    logic signed [23:0]  lane_prod [0:H-1];
    always_comb begin
        mac_col = 7'd0;
        mac_x   = 16'sd0;
        case (state)
            ST_A1:   begin mac_col = 7'(COL_WS) + 7'(k); mac_x = {8'd0, s_feat[k[1:0]]}; end
            ST_A2:   begin mac_col = 7'(COL_WA) + 7'(k); mac_x = {8'd0, phi_r[k]}; end
            ST_B1:   begin mac_col = 7'(COL_WB) + 7'(k); mac_x = p_vec[k]; end
            ST_B2:   begin mac_col = 7'(COL_WC) + 7'(k); mac_x = {{8{g_r[k[1:0]][7]}}, g_r[k[1:0]]}; end
            default: ;
        endcase
        for (int h = 0; h < H; h++) begin
            col_w[h] = wmem[mac_col * WPC + h / 4][(h % 4) * 8 +: 8];
            lane_prod[h] = col_w[h] * mac_x;          // 8 x 16 bits -> 24 bits
        end
    end

    // ---------------- guard walk (one queue entry per clock) ----------------
    logic [4:0]           gw_slot;
    logic [31:0]          gw_d;
    logic signed [31:0]   gw_r;
    logic signed [AW-1:0] gw_R, gw_total, gw_dmt, gw_slack, gw_over;
    logic [7:0]           gw_x0, gw_x1, gw_x2, gw_x3, gw_x4;
    always_comb begin
        gw_slot  = q_slot[i[4:0]*5 +: 5];
        gw_d     = q_d[i[4:0]*32 +: 32];
        gw_r     = r_tab[gw_slot];
        if (gw_r < 32'sd1) gw_R = 1;
        else               gw_R = gw_r;
        gw_total = total + gw_R;
        gw_dmt   = $signed({{(AW-32){1'b0}}, gw_d}) - $signed({{(AW-32){1'b0}}, t_r});
        gw_slack = gw_dmt - gw_total;
        gw_over  = -$signed({{(AW-32){gw_r[31]}}, gw_r});      // ticks run past the budget
        gw_x0    = clamp_u7(gw_R >>> K_R);
        gw_x1    = clamp_u7(gw_dmt >>> K_T);
        gw_x2    = clamp_s8(gw_slack >>> K_L);
        gw_x3    = (!cur_r[5] && (gw_slot == cur_r[4:0])) ? 8'd64 : 8'd0;
        gw_x4    = (gw_r < 32'sd0) ? clamp_u7(gw_over >>> K_R) : 8'd0;
    end

    // ---------------- static features of an arriving job ----------------
    logic [7:0] in_s0, in_s1, in_s2, in_s3;
    always_comb begin
        in_s0 = mlog2_16(cmd_c);
        in_s1 = mlog2_16(cmd_dd);
        in_s2 = mlog2_16(cmd_v);
        in_s3 = ((cmd_v >> K_V) > 16'd127) ? 8'd127 : cmd_v[9:2];
    end

    // ---------------- scoring pipeline ----------------
    logic                 p0_v, p1_v, p2_v, p3_v, p4_v, p5_v;
    logic [4:0]           p0_slot;
    logic [39:0]          p0_x, p1_x;
    logic [5:0]           p0_idx, p1_idx, p2_idx, p3_idx, p4_idx, p5_idx;
    logic [AWA*H-1:0]     p1_a;
    logic signed [AW-1:0] p2_z [0:H-1];
    logic [7:0]           p3_h [0:H-1];
    logic signed [15:0]   p4_prod [0:H-1];
    logic signed [23:0]   p5_score;
    logic                 best_v;
    logic signed [23:0]   best_score;
    logic [5:0]           best_idx;

    logic signed [17:0]   wdx_s [0:H-1];   // Wd x for the job in stage 1 (5 x 8x8 bits)
    logic signed [AW-1:0] wdx [0:H-1];
    logic signed [AW-1:0] a_ext [0:H-1];   // stored a of the job in stage 1, sign-extended
    logic signed [23:0]   prod_sum;
    always_comb begin
        for (int h = 0; h < H; h++) begin
            wdx_s[h] = $signed(wmem[ADDR_WD + h][7:0])   * $signed(p1_x[7:0])
                     + $signed(wmem[ADDR_WD + h][15:8])  * $signed(p1_x[15:8])
                     + $signed(wmem[ADDR_WD + h][23:16]) * $signed(p1_x[23:16])
                     + $signed(wmem[ADDR_WD + h][31:24]) * $signed(p1_x[31:24])
                     + $signed(wmem[ADDR_WD5 + h / 4][(h % 4) * 8 +: 8]) * $signed(p1_x[39:32]);
            wdx[h]   = wdx_s[h];
            a_ext[h] = $signed({{(AW-AWA){p1_a[h*AWA + AWA - 1]}}, p1_a[h*AWA +: AWA]});
        end
        prod_sum = 24'sd0;
        for (int h = 0; h < H; h++) begin
            prod_sum = prod_sum + p4_prod[h];
        end
    end

    // ---------------- main sequencer ----------------
    always_ff @(posedge clk) begin
        if (rst) begin
            state     <= ST_IDLE;
            res_valid <= 1'b0;
            res_slot  <= '0;
            res_none  <= 1'b0;
            res_guard <= 1'b0;
            res_crit  <= 1'b0;
            res_cycles <= '0;
            p0_v <= 1'b0; p1_v <= 1'b0; p2_v <= 1'b0; p3_v <= 1'b0; p4_v <= 1'b0; p5_v <= 1'b0;
            for (int h = 0; h < H; h++) p_vec[h] <= '0;
        end else begin
            res_valid <= 1'b0;
            if (state != ST_IDLE) cyc <= cyc + 16'd1;
            case (state)
            ST_IDLE: if (cmd_valid) begin
                case (cmd_op)
                OP_ARRIVE: begin
                    slot_r <= cmd_slot;
                    s_feat[0] <= in_s0; s_feat[1] <= in_s1; s_feat[2] <= in_s2; s_feat[3] <= in_s3;
                    r_tab[cmd_slot] <= {16'd0, cmd_c};
                    crit_tab[cmd_slot] <= cmd_crit;
                    for (int h = 0; h < H; h++) acc[h] <= $signed(wmem[ADDR_BS + h]);
                    k <= 5'd0;
                    state <= ST_A1;
                end
                OP_REMOVE: begin
                    for (int h = 0; h < H; h++) p_vec[h] <= p_vec[h] - {8'd0, phi_tab[cmd_slot][h*8 +: 8]};
                end
                OP_RUN: begin
                    r_tab[cmd_slot] <= r_tab[cmd_slot] - $signed(cmd_x);
                end
                OP_CLEAR: begin
                    for (int h = 0; h < H; h++) p_vec[h] <= '0;
                end
                OP_DECIDE: begin
                    t_r <= cmd_x;
                    cur_r <= cmd_cur;
                    noisy_r <= cmd_noisy;
                    cyc <= 16'd1;
                    i <= 6'd0;
                    total <= '0;
                    margin <= {1'b0, {(AW-1){1'b1}}};
                    hi_seen <= 1'b0;
                    res_crit <= 1'b0;
                    state <= (count == 0) ? ST_DONE : ST_GWALK;
                    res_none <= (count == 0);
                end
                default: ;
                endcase
            end

            // ---- arrival: phi = relu(Ws s + bs), a = Wa phi (stored before its shift) ----
            ST_A1: begin
                for (int h = 0; h < H; h++) acc[h] <= acc[h] + lane_prod[h];
                k <= k + 5'd1;
                if (k == 5'd3) state <= ST_APHI;
            end
            ST_APHI: begin
                for (int h = 0; h < H; h++) begin
                    phi_r[h] <= clamp_u7(shift_round(acc[h], sh_phi));
                    acc[h] <= '0;
                end
                k <= 5'd0;
                state <= ST_A2;
            end
            ST_A2: begin
                for (int h = 0; h < H; h++) acc[h] <= acc[h] + lane_prod[h];
                k <= k + 5'd1;
                if (k == 5'(H - 1)) state <= ST_ASTORE;
            end
            ST_ASTORE: begin
                for (int h = 0; h < H; h++) begin
                    a_tab[slot_r][h*AWA +: AWA] <= acc[h][AWA-1:0];
                    phi_tab[slot_r][h*8 +: 8] <= phi_r[h];
                    p_vec[h] <= p_vec[h] + {8'd0, phi_r[h]};
                end
                state <= ST_IDLE;
            end

            // ---- decide: guard walk ----
            ST_GWALK: begin
                xbuf[i[4:0]] <= {gw_x4, gw_x3, gw_x2, gw_x1, gw_x0};
                sbuf[i[4:0]] <= gw_slot;
                total <= gw_total;
                if (gw_slack < margin) margin <= gw_slack;
                if (crit_tab[gw_slot] && !hi_seen) begin
                    hi_seen <= 1'b1;
                    hi_slot <= gw_slot;
                end
                i <= i + 6'd1;
                if (i == 6'(count) - 6'd1) state <= ST_GCHECK;
            end
            ST_GCHECK: begin
                if (hi_seen) begin                                   // critical job first
                    res_slot  <= hi_slot;
                    res_guard <= 1'b1;
                    res_crit  <= 1'b1;
                    state     <= ST_DONE;
                end else if (margin >= 0 && !(noisy_r && skip_guard_noisy)) begin
                    res_slot  <= sbuf[0];
                    res_guard <= 1'b1;
                    state     <= ST_DONE;
                end else begin
                    g_r[0] <= 8'(count);
                    g_r[1] <= clamp_u7(total >>> K_RT);
                    g_r[2] <= clamp_s8(margin >>> K_M);
                    g_r[3] <= noisy_r ? 8'd64 : 8'd0;
                    for (int h = 0; h < H; h++) acc[h] <= '0;
                    k <= 5'd0;
                    res_guard <= 1'b0;
                    state <= ST_B1;
                end
            end

            // ---- decide: u = Wb P + Wc g + b ----
            ST_B1: begin
                for (int h = 0; h < H; h++) acc[h] <= acc[h] + lane_prod[h];
                k <= k + 5'd1;
                if (k == 5'(H - 1)) state <= ST_BMID;
            end
            ST_BMID: begin
                for (int h = 0; h < H; h++) begin
                    tmp[h] <= acc[h] <<< sh_b;
                    acc[h] <= '0;
                end
                k <= 5'd0;
                state <= ST_B2;
            end
            ST_B2: begin
                for (int h = 0; h < H; h++) acc[h] <= acc[h] + lane_prod[h];
                k <= k + 5'd1;
                if (k == 5'd3) state <= ST_BEND;
            end
            ST_BEND: begin
                for (int h = 0; h < H; h++) begin
                    u_r[h] <= tmp[h] + (acc[h] <<< sh_c) + $signed(wmem[ADDR_BB + h]);
                end
                iss <= 6'd0;
                best_v <= 1'b0;
                p0_v <= 1'b0; p1_v <= 1'b0; p2_v <= 1'b0; p3_v <= 1'b0; p4_v <= 1'b0; p5_v <= 1'b0;
                state <= ST_SCORE;
            end

            // ---- decide: score one job per clock (6-stage pipeline) ----
            ST_SCORE: begin
                if (iss < 6'(count)) begin
                    p0_v    <= 1'b1;
                    p0_slot <= sbuf[iss[4:0]];
                    p0_x    <= xbuf[iss[4:0]];
                    p0_idx  <= iss;
                    iss     <= iss + 6'd1;
                end else begin
                    p0_v <= 1'b0;
                end
                // stage 1: fetch the stored a vector
                p1_v <= p0_v; p1_idx <= p0_idx; p1_x <= p0_x;
                p1_a <= a_tab[p0_slot];
                // stage 2: pre-activation z = (a << sh_a) + (Wd x << sh_d) + u
                p2_v <= p1_v; p2_idx <= p1_idx;
                for (int h = 0; h < H; h++) begin
                    p2_z[h] <= (a_ext[h] <<< sh_a) + (wdx[h] <<< sh_d) + u_r[h];
                end
                // stage 3: h = clamp(round(z >> sh_h), 0, 127)
                p3_v <= p2_v; p3_idx <= p2_idx;
                for (int h = 0; h < H; h++) p3_h[h] <= clamp_u7(shift_round(p2_z[h], sh_h));
                // stage 4: wo * h
                p4_v <= p3_v; p4_idx <= p3_idx;
                for (int h = 0; h < H; h++) p4_prod[h] <= $signed(wmem[ADDR_WO + h / 4][(h % 4) * 8 +: 8]) * $signed({1'b0, p3_h[h]});
                // stage 5: sum
                p5_v <= p4_v; p5_idx <= p4_idx; p5_score <= prod_sum;
                // stage 6: keep the best (first one wins ties = earlier deadline)
                if (p5_v && (!best_v || p5_score > best_score)) begin
                    best_v <= 1'b1;
                    best_score <= p5_score;
                    best_idx <= p5_idx;
                end
                if (iss == 6'(count) && !p0_v && !p1_v && !p2_v && !p3_v && !p4_v && !p5_v) begin
                    res_slot <= sbuf[best_idx[4:0]];
                    state <= ST_DONE;
                end
            end

            ST_DONE: begin
                res_valid  <= 1'b1;
                res_cycles <= cyc;
                state <= ST_IDLE;
            end
            default: state <= ST_IDLE;
            endcase
        end
    end
endmodule
