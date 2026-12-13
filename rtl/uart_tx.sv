// UART transmitter, 8N1, valid/ready handshake.
module uart_tx #(
    parameter int CLKS_PER_BIT = 868
) (
    input  logic       clk,
    input  logic       rst,
    input  logic [7:0] data,
    input  logic       valid,
    output logic       ready,
    output logic       tx
);
    logic [9:0]  frame;      // stop, data[7:0], start (sent LSB first)
    logic [3:0]  left;
    logic [15:0] cnt;

    assign ready = (left == 4'd0);

    always_ff @(posedge clk) begin
        if (rst) begin
            left <= 4'd0;
            tx   <= 1'b1;
        end else if (left == 4'd0) begin
            tx <= 1'b1;
            if (valid) begin
                frame <= {1'b1, data, 1'b0};
                left  <= 4'd11;                // 10 symbols, then wait out the stop bit
                cnt   <= 16'd0;
            end
        end else if (cnt == 0) begin
            if (left == 4'd1) begin
                left <= 4'd0;                  // stop bit has lasted one full bit time
            end else begin
                tx    <= frame[0];
                frame <= {1'b1, frame[9:1]};
                cnt   <= 16'(CLKS_PER_BIT - 1);
                left  <= left - 4'd1;
            end
        end else begin
            cnt <= cnt - 16'd1;
        end
    end
endmodule
