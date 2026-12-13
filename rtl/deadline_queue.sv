// Deadline-sorted job queue (shift-register priority queue).
// Insert and delete both take one clock. Entry 0 has the earliest deadline.
// Equal deadlines keep arrival order (a new job goes after jobs with the same deadline).
module deadline_queue #(
    parameter int N  = 32,
    parameter int SW = 5
) (
    input  logic                   clk,
    input  logic                   rst,
    input  logic                   clr,
    input  logic                   ins,
    input  logic [31:0]            ins_d,
    input  logic [SW-1:0]          ins_slot,
    input  logic                   del,
    input  logic [SW-1:0]          del_slot,
    output logic [N-1:0]           q_valid,
    output logic [N*32-1:0]        q_d,
    output logic [N*SW-1:0]        q_slot,
    output logic [$clog2(N+1)-1:0] count
);
    logic [31:0]   d_r [0:N-1];
    logic [SW-1:0] s_r [0:N-1];
    logic [N-1:0]  v_r;

    // neighbours of each entry, so the shift logic has no out-of-range indexes
    logic [31:0]   d_prev [0:N-1];
    logic [SW-1:0] s_prev [0:N-1];
    logic [N-1:0]  v_prev;
    logic [31:0]   d_next [0:N-1];
    logic [SW-1:0] s_next [0:N-1];
    logic [N-1:0]  v_next;

    logic [N-1:0]  after;      // entry i must move behind the new job
    logic [N-1:0]  prev_after;
    logic [N-1:0]  hit;        // entry i is at or behind the deleted job

    always_comb begin
        for (int i = 0; i < N; i++) begin
            after[i] = !v_r[i] || (d_r[i] > ins_d);
        end
        prev_after[0] = 1'b0;
        d_prev[0] = ins_d;
        s_prev[0] = ins_slot;
        v_prev[0] = 1'b1;
        for (int i = 1; i < N; i++) begin
            prev_after[i] = after[i-1];
            d_prev[i] = d_r[i-1];
            s_prev[i] = s_r[i-1];
            v_prev[i] = v_r[i-1];
        end
        for (int i = 0; i < N - 1; i++) begin
            d_next[i] = d_r[i+1];
            s_next[i] = s_r[i+1];
            v_next[i] = v_r[i+1];
        end
        d_next[N-1] = '0;
        s_next[N-1] = '0;
        v_next[N-1] = 1'b0;
    end

    always_comb begin : find_deleted
        logic seen;
        seen = 1'b0;
        for (int i = 0; i < N; i++) begin
            seen = seen || (v_r[i] && (s_r[i] == del_slot));
            hit[i] = seen;
        end
    end

    always_ff @(posedge clk) begin
        if (rst || clr) begin
            v_r <= '0;
        end else if (ins) begin
            for (int i = 0; i < N; i++) begin
                if (after[i] && !prev_after[i]) begin
                    d_r[i] <= ins_d;
                    s_r[i] <= ins_slot;
                    v_r[i] <= 1'b1;
                end else if (after[i]) begin
                    d_r[i] <= d_prev[i];
                    s_r[i] <= s_prev[i];
                    v_r[i] <= v_prev[i];
                end
            end
        end else if (del) begin
            for (int i = 0; i < N; i++) begin
                if (hit[i]) begin
                    d_r[i] <= d_next[i];
                    s_r[i] <= s_next[i];
                    v_r[i] <= v_next[i];
                end
            end
        end
    end

    always_comb begin
        count = '0;
        for (int i = 0; i < N; i++) begin
            q_d[i*32 +: 32]    = d_r[i];
            q_slot[i*SW +: SW] = s_r[i];
            count = count + v_r[i];
        end
        q_valid = v_r;
    end
endmodule
