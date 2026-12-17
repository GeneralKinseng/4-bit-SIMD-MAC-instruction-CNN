module cv32e40p_clock_gate(input logic clk_i, en_i, scan_cg_en_i, output wire clk_o);
  CGLPPRX2_RVT icg (.CLK(clk_i), .EN(en_i), .SE(scan_cg_en_i), .GCLK(clk_o));
endmodule
