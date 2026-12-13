// UART receiver, 8N1. Samples each bit in the middle. `valid` pulses for one clock per byte.
module uart_rx #(
    parameter int CLKS_PER_BIT = 868     // 100 MHz / 115200 baud
) (
    input  logic       clk,
    input  logic       rst,
    input  logic       rx,
    output logic [7:0] data,
    output logic       valid
);
    logic        rx_s1, rx_s2;            // two flip-flops against metastability
    logic [1:0]  phase;                   // 0 idle, 1 start bit, 2 data, 3 stop bit
    logic [15:0] cnt;
    logic [2:0]  bitn;
    logic [7:0]  shreg;

    always_ff @(posedge clk) begin
        rx_s1 <= rx;
        rx_s2 <= rx_s1;
    end

    always_ff @(posedge clk) begin
        valid <= 1'b0;
        if (rst) begin
            phase <= 2'd0;
        end else begin
            case (phase)
            2'd0: if (!rx_s2) begin               // falling edge: start bit
                phase <= 2'd1;
                cnt   <= 16'(CLKS_PER_BIT / 2);
            end
            2'd1: if (cnt == 0) begin              // middle of start bit
                if (!rx_s2) begin
                    phase <= 2'd2;
                    cnt   <= 16'(CLKS_PER_BIT - 1);
                    bitn  <= 3'd0;
                end else begin
                    phase <= 2'd0;                 // glitch
                end
            end else cnt <= cnt - 16'd1;
            2'd2: if (cnt == 0) begin              // middle of a data bit
                shreg <= {rx_s2, shreg[7:1]};
                cnt   <= 16'(CLKS_PER_BIT - 1);
                if (bitn == 3'd7) phase <= 2'd3;
                bitn <= bitn + 3'd1;
            end else cnt <= cnt - 16'd1;
            2'd3: if (cnt == 0) begin              // middle of stop bit
                phase <= 2'd0;
                if (rx_s2) begin
                    data  <= shreg;
                    valid <= 1'b1;
                end
            end else cnt <= cnt - 16'd1;
            endcase
        end
    end
endmodule
