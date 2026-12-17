if {[catch {
  set_app_var sh_continue_on_error false
  set_app_var search_path [concat [list $::env(SAED_DB) ./rtl ./rtl/include] $search_path]
  set_app_var synthetic_library dw_foundation.sldb
  set_app_var target_library [file join $::env(SAED_DB) saed32rvt_ss0p95v125c.db]
  set_app_var link_library [list * $target_library $synthetic_library]
  set_min_library $target_library -min_version [file join $::env(SAED_DB) saed32rvt_ff1p16vn40c.db]
  file mkdir work
  define_design_lib WORK -path ./work
  proc contents {path} {
    set h [open $path r]
    set s [string trim [read $h]]
    close $h
    return $s
  }
  set top cv32e40p_core
  set sources [linsert [split [contents files.txt] "\n"] 0 gate.sv]
  if {![analyze -format sverilog -define SYNTHESIS $sources]} {error "Analysis failed"}
  elaborate $top
  current_design $top
  if {![link]} {error "Link failed"}
  redirect -file hierarchy.rpt {report_hierarchy}
  set dots [sizeof_collection [get_cells -quiet -hierarchical -filter {ref_name =~ cv32e40p_q*} *]]
  if {$dots != ($::env(VARIANT) ne "baseline")} {error "Unexpected dot unit count"}
  if {$dots == 1} {
    set wanted "cv32e40p_$::env(VARIANT)"
    if {[sizeof_collection [get_cells -quiet -hierarchical -filter "ref_name == $wanted" *]] != 1} {
      error "Wrong dot unit"
    }
  }
  redirect -file design.rpt {check_design}
  source ./constraints.tcl
  if {![compile_ultra]} {error "compile_ultra failed"}
  redirect -file libraries.rpt {list_libs}
  redirect -file coverage.rpt {check_timing}
  redirect -file area.rpt {report_area -hierarchy}
  redirect -file setup.rpt {report_timing -delay max -max_paths 10}
  redirect -file hold.rpt {report_timing -delay min -max_paths 10}
  redirect -file constraints.rpt {report_constraint -all_violators}
  redirect -file qor.rpt {report_qor}
  redirect -file power.rpt {report_power}
  write -format ddc -hierarchy -output mapped.ddc
  change_names -rules verilog -hierarchy
  write -format verilog -hierarchy -output mapped.v
  write_sdc mapped.sdc
  puts DC_RUN_COMPLETE
} reason]} {
  puts stderr "DC_RUN_FAILED: $reason"
  exit 1
}
exit
