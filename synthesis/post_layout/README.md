# Post-Layout GLS, Physical Verification, and PPA Summary

Summary tables for all three full-core `cv32e40p_core` builds (`baseline`, `qvdot4`, `qdot4x4`) on SAED 32nm RVT (`1p9m`) after Synopsys VCS gate-level simulation (GLS), Synopsys IC Compiler place and route, and Synopsys PrimeTime static timing analysis. Machine-readable values are in [`post_layout_summary.csv`](post_layout_summary.csv).

No proprietary PDK files, standard-cell libraries, netlists, GDSII, SPEF, SDF, Milkyway databases, or raw EDA logs are stored in this repository.

## 1. Physical Verification and Gate-Level Simulation (VCS & IC Compiler)

| Check | Baseline CV32E40P | `qvdot4` (8-Lane) | `qdot4x4` (4-Lane) |
| --- | ---: | ---: | ---: |
| DRC / Antenna Violations\* | `0 / 0` | `0 / 0` | `0 / 0` |
| LVS Shorts / Opens | `0 / 0` | `0 / 0` | `0 / 0` |
| Floating Power-Grid Shapes | `0` | `0` | `0` |
| Pre-Layout GLS (Zero Delay, 5 ns) | `PASS` | `PASS` | `PASS` |
| Post-Layout GLS (Max / Min Delay, 6 ns) | `PASS / PASS` | `PASS / PASS` | `PASS / PASS` |
| GLS X Errors / Timing Violations | `0 / 0` | `0 / 0` | `0 / 0` |
| GLS Test Program Cycles (Speedup) | `10,502` (`1.00x`) | `802` (`13.09x`) | `1,202` (`8.74x`) |

\*Antenna check covers nets with gate-area data in the library. All GLS runs execute a 100-iteration packed 4-bit MAC loop (expected golden checksum `-247`), not LeNet-5. Post-layout SDF annotation completed with `0` errors at both max and min corners.

## 2. Post-Layout Full-Core PPA (IC Compiler & PrimeTime)

| PPA | Metric | Baseline CV32E40P | `qvdot4` (8-Lane) | `qdot4x4` (4-Lane) |
| --- | --- | ---: | ---: | ---: |
| **Performance** | Setup / Hold Slack at 6 ns (PrimeTime) | `+0.55 / 0.00 ns` | `+0.57 / +0.01 ns` | `+0.58 / +0.01 ns` |
| **Performance** | LeNet-5 Speedup (MAC / End-to-End) | `1.00x / 1.00x` | `7.60x / 4.06x` | `5.93x / 3.58x` |
| **Power** | Total Power (Default Activity)\* | `5.475 mW` | `5.447 mW` (`-0.52%`) | `5.389 mW` (`-1.58%`) |
| **Area** | Total Cell Area (Library Area Units) | `56,945.28` | `56,851.00` (`-0.17%`) | `56,374.48` (`-1.00%`) |
| **Area** | Gate Equivalents (`NAND2X1_RVT`) | `22,406.70 GE` | `22,369.60` (`-37.10`) | `22,182.10` (`-224.60`) |
| **Efficiency** | Norm. Perf / Post-Layout Area (MAC / E2E) | `1.00x / 1.00x` | `7.61x / 4.07x` | `5.99x / 3.61x` |

\*IC Compiler default switching activity under the 5 ns constraint, including the clock tree. `NAND2X1_RVT` = `2.54144` library area units.

## 3. Pre-Layout Synthesis vs. Post-Layout Comparison

| Metric | Stage | Baseline CV32E40P | `qvdot4` (8-Lane) | `qdot4x4` (4-Lane) |
| --- | --- | ---: | ---: | ---: |
| Cell Area (lib. units) | Synthesis (DC) | `53,197.17` | `53,435.81` (`+0.45%`) | `53,115.84` (`-0.15%`) |
| Cell Area (lib. units) | Post-Layout (ICC) | `56,945.28` | `56,851.00` (`-0.17%`) | `56,374.48` (`-1.00%`) |
| Setup Slack at 5 ns | Synthesis (DC) | `0.00 ns` | `+0.03 ns` | `+0.09 ns` |
| Setup Slack at 5 ns | Post-Layout (ICC) | `-0.38 ns` | `-0.36 ns` | `-0.42 ns` |
| Setup / Hold Slack at 6 ns | Post-Layout (PT) | `+0.55 / 0.00 ns` | `+0.57 / +0.01 ns` | `+0.58 / +0.01 ns` |
| MAC Speedup / Area | Synth / Layout | `1.00x / 1.00x` | `7.57x / 7.61x` | `5.94x / 5.99x` |

Notes:
- After routing, all three cores miss the 5 ns synthesis constraint by `0.36–0.42 ns` (including the baseline) and meet setup and hold timing at `6 ns` in PrimeTime.
- Core area and power stay within `1.00%` and `1.58%` of the baseline, so adding either unit introduces no measurable full-core area or power penalty.
