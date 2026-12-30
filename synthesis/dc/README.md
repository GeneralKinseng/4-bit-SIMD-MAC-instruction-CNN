# CV32E40P synthesis with Synopsys Design Compiler

Run three independent pre-layout builds (`baseline`, `qvdot4`, `qdot4x4`) of `cv32e40p_core` with the same SAED 32nm RVT libraries and 5 ns (200 MHz) clock constraints in Synopsys Design Compiler (`compile_ultra`, `S-2021.06-SP2`). This flow uses Design Compiler directly, not Yosys.

## Verified Full-Core PPA Results (SAED 32nm RVT, 200 MHz)

All three builds were synthesized on a licensed Synopsys Design Compiler `S-2021.06-SP2` installation against SAED 32nm RVT (`saed32rvt_ss0p95v125c.db` for setup, `saed32rvt_ff1p16vn40c.db` for hold; `NAND2X1_RVT` area = `2.54144` library units) from pinned CV32E40P commit `fcd59685681bc2b58e5805497b0c59df14eda810`. Machine-readable metrics are stored in [`results_summary.csv`](results_summary.csv).

### Key PPA Summary

| PPA | Metric | Baseline CV32E40P | Proposed `qvdot4` (8-Lane) | `qdot4x4` (4-Lane) |
| --- | --- | ---: | ---: | ---: |
| **Performance** | Critical Path / Setup Slack (5 ns) | `4.70 ns` / `0.00 ns` | `4.66 ns` / `+0.03 ns` | `4.61 ns` / `+0.09 ns` |
| **Performance** | LeNet-5 Speedup (MAC / End-to-End) | `1.00x` / `1.00x` | `7.60x` / `4.06x` | `5.93x` / `3.58x` |
| **Power** | Prelim. DC Power: Total (Core)\* | `127.29 mW` (`4.21 mW`) | `127.28 mW` (`4.20 mW`) | `127.27 mW` (`4.19 mW`) |
| **Area** | Total Cell Area (Library Area Units) | `53,197.17` | `53,435.81` (`+0.45%`) | `53,115.84` (`-0.15%`) |
| **Area** | Gate Equivalents (`NAND2X1_RVT`) | `20,931.90 GE` | `21,025.80` (`+93.90`) | `20,899.90` (`-32.00`) |
| **Efficiency** | Norm. Perf / DC Area (MAC / E2E) | `1.00x` / `1.00x` | `7.57x` / `4.04x` | `5.94x` / `3.58x` |

\*Preliminary vectorless DC power estimate using default switching activity and pre-CTS wire-load clock model (where `clock_network` accounts for ~96.7% of total power across 2,127 clocked registers); non-clock core power is shown in parentheses.

### Detailed Synthesis Breakdown

| Metric | Baseline CV32E40P | Proposed `qvdot4` (8-Lane) | `qdot4x4` (4-Lane) |
| --- | ---: | ---: | ---: |
| Leaf Cells (Comb / Seq) | `17,233` (`15,102` / `2,131`) | `17,395` (`15,263` / `2,132`) | `17,329` (`15,197` / `2,132`) |
| Combinational / Sequential Area | `38,030.62` / `15,166.55` | `38,265.70` / `15,170.11` | `37,945.73` / `15,170.11` |
| `ex_stage_i` Local Comb. Area | `311.83` (`122.7 GE`) | `1,567.31` (`+494.0 GE`) | `1,189.14` (`+345.2 GE`) |
| Cell Leakage Power | `2.43 mW` | `2.42 mW` | `2.41 mW` |
| Setup / Hold / Max-Cap Violations | `0` / `1` (`-0.00 ns`) / `3` | `0` / `0` / `2` | `0` / `0` / `1` |

**Key findings:**
- **Timing closure:** All three configurations meet the 5 ns (200 MHz) setup constraint with zero setup violations. Adding `qvdot4` or `qdot4x4` does not create a new critical path; the critical path stays on the existing multiplier/EX logic (`4.61–4.70 ns`).
- **Full-core vs. local area:** Both units add one combinational datapath inside `ex_stage_i` (`+494.0 GE` local combinational area for `qvdot4`, `+345.2 GE` for `qdot4x4`). Under `compile_ultra` cross-hierarchy optimization, full-core net area changes by only `+0.45%` (`+93.90 GE`) for `qvdot4` and `-0.15%` (`-32.00 GE`) for `qdot4x4`, well within global restructuring noise.
- **Efficiency:** Combining 200 MHz full-core area with three-way Verilator LeNet-5 cycles, `qvdot4` delivers `7.57x` MAC (`4.04x` end-to-end) normalized performance per unit DC area versus `5.94x` (`3.58x`) for `qdot4x4`.
- **Post-layout results:** All three cores have since completed GLS, IC Compiler place and route, and PrimeTime timing at 6 ns; summary tables are in [`../post_layout/README.md`](../post_layout/README.md).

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
