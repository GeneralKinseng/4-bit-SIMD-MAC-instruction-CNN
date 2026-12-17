# CV32E40P synthesis with Synopsys Design Compiler

Run three independent pre-layout builds with the same SAED32 RVT libraries and clock constraints. This uses Design Compiler directly, not Yosys. RTL preparation was checked against the three Yosys inputs; the Tcl requires validation on a licensed Synopsys installation.

## Clone and run

Use Linux with Git, Python 3.8 or later, and a licensed DC environment supporting `dc_shell`, `compile_ultra` and DesignWare. Load your lab's environment first. The university kit must already be extracted on that host.

```bash
git clone https://github.com/GeneralKinseng/4-bit-SIMD-MAC-instruction-CNN.git
cd 4-bit-SIMD-MAC-instruction-CNN
python3 synthesis/dc/run.py
```

The default kit root is `~/riscv_upm_project_core_icc`. These two files must be readable under `inp_data/library/sclib/db_nldm/`:

- `saed32rvt_ss0p95v125c.db` (target and maximum delay)
- `saed32rvt_ff1p16vn40c.db` (minimum delay)

The runner uses `~/master_research_wa/core/core-v-verif/core-v-cores/cv32e40p` if present. Otherwise it downloads a no-checkout Git clone of [CV32E40P](https://github.com/openhwfoundation/cv32e40p/commit/fcd59685681bc2b58e5805497b0c59df14eda810) once under the ignored runs directory. It reads the pinned commit with git show, so local edits are not included or changed. No manual patch or core-v-verif installation is needed.

For a lab server without internet access, transfer the repository and a CV32E40P Git clone containing that commit, including its .git directory. Specify the actual kit and core paths:

```bash
python3 synthesis/dc/run.py --kit /path/to/riscv_upm_project_core_icc --core /path/to/cv32e40p
```

To check just the source preparation without DC or the kit, add `--prepare-only`. This does not compile the design or check the licence. The normal run checks for dc_shell and both .db files, then DC checks out licences when invoked.

## What runs

Each build uses the top `cv32e40p_core`, the FF register file and the same SAED32 clock gate from [gate.sv](gate.sv). The pinned defaults disable PULP extensions, cluster mode, FPU and Zfinx. The baseline retains the original decoder. The other variants each add one unit from [the comparison RTL](../../src/qdot4x4/rtl/), one custom-0 decode and a result mux. Do not apply the dual-unit patch before synthesis.

[compile.tcl](compile.tcl) checks the elaborated hierarchy before compile_ultra. [constraints.tcl](constraints.tcl) adapts the lab settings to clk_i: 5 ns period, 0.25/0.08 ns setup/hold uncertainty, 0.25 ns latency, 0.13 ns clock transition, 0.5/0.25 ns input/output delays, 0.025 ns input transition and 0.03 output load in library units. These are shared constraints, not a claim of 200 MHz operation.

## Read the results

The runner prints a fresh `synthesis/dc/runs/dc32-*/` path. Each variant has a separate process, work library, log and reports. A failed run stops the sequence; inspect that variant's dc.log. The final results.csv is written only after all three builds produce their required outputs.

- **Reproducibility:** revision.txt, libraries.sha256, staged RTL, files.txt, Tcl scripts and each dc.log. Check libraries.rpt for the actual libraries in use.
- **Structure:** hierarchy.rpt before optimization, design.rpt and mapped.v, mapped.ddc, mapped.sdc after compilation.
- **Area:** area.rpt and results.csv use total cell area, not die area. Overhead is 100 times the difference from baseline divided by baseline area.
- **Timing:** inspect coverage.rpt, constraints.rpt, setup.rpt, hold.rpt and qor.rpt. CSV slack is the minimum printed in each timing report, in DC time units. REVIEW means no slack was parsed. Negative slack is a violation, not a script failure. Check unconstrained paths before claiming closure.
- **Power:** power.rpt is an estimate using default activity, not LeNet-5 energy. No VCD or SAIF is applied.

Keep the kit, generated netlists, logs and reports private unless the relevant licences permit distribution. Only the runner and source scripts belong in Git.
