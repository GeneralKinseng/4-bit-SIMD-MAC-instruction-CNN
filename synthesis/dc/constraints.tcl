# Shared pre-layout constraints for all three variants. Clock period: 5 ns.
set clk [get_ports clk_i]
create_clock -period 5 -name MY_CLK $clk
set_clock_uncertainty -setup 0.25 [get_clocks MY_CLK]
set_clock_uncertainty -hold 0.08 [get_clocks MY_CLK]
set_clock_latency 0.25 [get_clocks MY_CLK]
set_clock_transition 0.13 [get_clocks MY_CLK]
set ins [remove_from_collection [all_inputs] $clk]
set_input_delay 0.5 -clock MY_CLK $ins
set_input_transition 0.025 $ins
set_output_delay 0.25 -clock MY_CLK [all_outputs]
set_load 0.03 [all_outputs]
set_operating_conditions -analysis_type bc_wc -max ss0p95v125c -max_library saed32rvt_ss0p95v125c -min ff1p16vn40c -min_library saed32rvt_ff1p16vn40c
set_fix_hold [all_clocks]
set_fix_multiple_port_nets -all -buffer_constants
