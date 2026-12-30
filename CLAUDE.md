# CLAUDE.md

This file gives Claude Code (claude.ai/code) guidance for working in this repository.

## Project overview

This is research code for an ESA study of **paralleled GaN HEMTs** (Infineon IGC033S10S1 in the current simulation, EPC2305 before) in a half-bridge/buck. It covers the whole chain: LTspice simulation of current sharing between N parallel devices, analytical and thermal models, a buck/double-pulse-test (DPT) board driven by an STM32G474, a PC GUI to control that board, and a scope waveform grabber for bench measurements.

The folders are numbered and contain spaces, so always quote paths:

| Folder | What it is |
|---|---|
| `01 Code/` | Python simulation automation (PyLTSpice/spicelib), plotting, analytical models |
| `02 Simulations/` | LTspice schematics (`.asc`), symbols (`.asy`) and the Infineon and EPC model libraries |
| `03 PC GUI/` | Tkinter GUI + pyserial link to the STM32 board |
| `04 STM32 Code/` | STM32CubeIDE projects. `02 PWM and ADC/Micro_buck` is the current firmware; `01 Debug Tries` is an early scratch project |
| `05 Oscilloscope Waveform Extractor/` | Grabs waveforms from an R&S MXO44 scope over LAN (RsInstrument) and saves them as CSV/NPZ |
| `tests/` | pytest suite for the Python code and the serial protocol |
| `temp/`, `plots/`, `results/` | Generated outputs (gitignored) |

`README.md` is the user-facing guide (setup, the simulated circuit, parameter meanings, how to use each tool). Keep it in step when you change user-visible behaviour.

There is no build system for the Python code. The pytest suite is in `tests/` (see *Tests*). `requirements.txt` at the repo root lists the packages. Python ≥3.12 is assumed: the code uses nested f-string quotes and `X | None` hints. Dependencies: `PyLTSpice`, `spicelib`, `numpy`, `scipy`, `pandas`, `matplotlib`, `seaborn`, `pyserial`, `RsInstrument`, `pytest`. You also need LTspice installed (Windows).

## Running things

```powershell
# Simulation GUI (recommended way to run studies; works from any CWD)
python "01 Code/SimGUI.py"

# Same flow as a script, configured by editing the settings at its top (works from any CWD)
python "01 Code/ParallelGaN_script.py"

# PC GUI (run from its folder so `from serial_comm import SerialManager` resolves)
cd "03 PC GUI"; python ESA_ParGan_GUI.py

# Scope waveform acquirer (has its own small Tk GUI; scope IP is hard-coded at the top)
python "05 Oscilloscope Waveform Extractor/RSMXO44_wfm_acquirer.py"

# Foster thermal network fit for EPC2305 Zth(j-c); prints .param lines for LTspice
python "01 Code/ThermalNetwork.py"

# Tests (add --ltspice to also run the two that start LTspice)
python -m pytest tests
```

You build and flash the firmware in **STM32CubeIDE** (`Micro_buck.ioc`, `Micro_buck Debug.launch`). The `Debug/` build output (`.o`, `.elf`, `.map`, makefiles) is committed. Don't edit those files by hand.

## Two schematics: V5 (default) and V4

`ParGan_V5.asc` (Infineon, half-bridge buck) is what the tool is mainly used for. `ParGan_V4.asc` (EPC) is kept working but is secondary. Everything that differs is a method of the config class in `SimConfiguration.py`: `LtSimConfiguration` (V4) or its subclass `HalfBridgeConfiguration` (V5). `configuration_for(cfg)` picks it by the config's keys (`dutyCycle` = V5) and `configuration_for_schematic(path)` by the schematic's `.param dutyCycle`. `run_study` refuses a config that belongs to the other schematic. Never assume devices are `1..N`: use `SimWorkflow.device_indices(cfg)`.

### `ParGan_V5.asc`

- `X1..X8` = high side, `X9..X16` = low side; `N_devices` counts both and must be even (4 devices = 1, 2, 9, 10). Branch resistors are `R1..R8` and `R13..R20` (LS device *i* has `R{i+4}`). `R9..R12` belong to the drivers, so don't trim them.
- Cells: `hemt_cell_V3`, `gate_cell_V2`, `SimpleThermalNetwork` (`Tcase_<i>` sources) and `ComplexThermalNetwork` (`X17`, not connected), all in `00 ComonLibs`. LTspice finds cells by name there, so a changed cell needs a new name or V4 breaks.
- The model takes `dVth` from the schematic (p.u. of its spread: -1 min, 0 typ, +1 max), so no `.lib` copies are written.
- Drivers `V1` (HS) and `V3` (LS) are drawn with expressions, so only `.param` values are set. `propDelay` is applied to the HS only. `HalfBridgeConfiguration.gate_edges` mirrors those `PULSE` sources: change them together.
- `.tran 0 stop start 1n` records 1.1 periods after at least 80 µs and 4 whole periods. With a start time, LTspice's `.meas` times **and** the `.raw` time axis count from the start of the recording, so every V5 time is relative to it.
- The output is not fully settled after 80 µs: `C1` has a fixed `ic=24` and `L1` starts at 0 A. At the default operating point `V(out)` is 18.4 V in the recorded period and settles at 22.8 V. At `V_DC` = 80 V the inductor averages 26.8 A in the recorded period and 16.7 A 100 µs later.
- `R_drain` is 100 mΩ in most V5 configs (30 times the device's Rds(on)), which hides conduction mismatch: `cond_ratio` stays within 1% of 1.
- **Convergence.** With the original `.options` (`noopiter`, `gmin=1e-9`, `cshunt`) no run got past t = 0 in LTspice 24.1.6; they were removed. About a quarter of the runs still fail with the normal solver, at random. `_run_study` repeats failed runs (not timeouts) once with `RETRY_SOLVER = 'alt'`, after the rest of the batch; it solved every one so far. The first attempts are not reported as failed.
- `.meas` lines are those of V4 plus `E_loss` (one period) and `P_loss`; `cond_ratio` is relative to the mean `rms_i` of the device's own side. The `p_loss_<i>` waveform uses the same expression as `E_on`.

### `ParGan_V4.asc`

- Clamped inductive switching cell: `V_DC` (through `Rin`, 1 µΩ) feeds a constant current source `I_DC` (the inductor), which freewheels through the ideal diode `RecirDiode` (`.model ID D(Ron=1, Roff=1G, Vfwd=0)`). There is no high-side GaN: the N paralleled devices are the only switches.
- Branch *i*: `X{i}` = `hemt_cell_V2` (R/L drain, R/L source, `L_common_source`, EPC model `U1` with `Value={dev}`, `Temp={Q_Tj}`), `XG{i}` = `gate_cell_V1` (`Rdriver`, `Rg_ext`, `Lg_minusLcommonsrc`), `Vgdrv{i}` (pulse driver), `R{i}` (`R_pcb_branch_i`), `R_{i-1}{i}` (drain-bus link, drawn as 0 Ω), and `XT{i}` = `ThermalNetwork_EPC2305` fed by the loss source `B{i}`.
- **The thermal network is output-only.** `V(Tj{i})` is computed from the loss through the Foster network on top of a fixed 50 °C case reference (`Tcase_ref1` + `Rth_case{i}`). It is not fed back into the device model, whose temperature is the static `Q_Tj_i`. There is no electro-thermal coupling.
- The `.param` lines and the `B{i}` / `Vgdrv{i}` values drawn in the `.asc` are placeholders: `update_netlist_params` overwrites all of them before each run.
- `ThermalNetwork_EPC2305.asc` holds the `R{k}_th` / `C{k}_th` params as text, pasted from `ThermalNetwork.py`'s output. Known issue: `foster_model` fits `c` as a **time constant** τ, but the script prints `C = τ · Zth` instead of `C = τ / R`, so the LTspice stages don't have the fitted time constants. Fix both the script and the pasted params together if you touch this.

## Simulation pipeline (`01 Code`)

The names and details below are those of V4; V5 follows the same steps with the differences listed above.

The scripts are configured by editing them, not through a CLI. `ParallelGaN_script.py` is a thin driver over `SimWorkflow` (settings at the top: base config JSON, `SIM_TYPE`, `SWEEPS`, `PERTURBATIONS`). The flow, implemented in `SimWorkflow.run_study`:

1. The base config: global `V_DC`, `I_DC`, `N_devices`, plus **per-device parameters suffixed `_<i>`** (`R_drain_1`, `Lg_uncommon_2`, `Vdrv_on_3`, …). HEMT model parameters are pulled from the library and stored by their **SPICE names** (`k2_1`, `A1_1`, `rpara_1`, …).
2. The study type (`'sweep'` | `'perturbation'` | `'multiparam'`) and its parameters, registered with `add_param_sweep_with_range` / `add_param_perturbation`.
3. For each config from `yield_cnfgs_sequentially` (the base config always comes first), calls `prepare_netlist_for_sim` and then `SimRunner.run`, with up to 16 parallel LTspice runs.
4. Reads the `.raw` files (waveforms) and `.log` files (`.meas` results) into `meas_res[<run name>]` (see *Results structure* below).
5. Plots through `ResultPlotting.py` (sweep plots, perturbation heat map/bar plots, 2-param heat maps, overlaid rise/fall edge waveforms).

`SimConfiguration.LtSimConfiguration` holds the main logic:

- **Friendly name ↔ SPICE name mapping** is in `epc_model_param_mapping` (e.g. `Vgs_th`→`k2`, `k_gm_factor`→`A1`, `Rds_on_base`→`rpara`, `Rgate_int`→`rg_value`). The `add_*` methods accept the friendly name (`'Vgs_th_1'`) and convert it to the SPICE name (`'k2_1'`). Any parameter must already exist in `base_cnfg_dict`, or the method raises.
- **Per-device model variants:** every device *i*, in every run (base run included), simulates its own model `<part>_<i>`, where `<part>` comes from `dev_<i>`. `reset_and_trim_netlist` writes that part's `.subckt` with all the config's HEMT values for the device (base values and study changes, which **override the library**) to `temp/<asc stem>_<sim_index>_<part>_<i>.lib` and adds a `.lib` line to the netlist. So after changing `dev_<i>` to another part, its HEMT values must be changed too. A value whose parameter the part's `.subckt` doesn't define has no effect. The source library `02 Simulations/00 ComonLibs/EPCGaNLibrary.lib` is never modified on this path.
- **Netlist trimming:** the schematic `ParGan_V4.asc` draws `TOTAL_DRAWN_DEVICES = 10` branches. Branches `N_devices+1..10` are removed by component name (`X{i}`, `XG{i}`, `Vgdrv{i}`, `R{i}`, `R_{i-1}{i}`). If you rename components in the `.asc`, this code must change with them.
- `update_netlist_params` sets `.tran` (2 switching periods) and writes every config key as `.param`. It also rebuilds each gate driver `PULSE(...)` source and each loss behavioural source `B{i}`.
- `introduce_meas_commands` adds the per-device `.meas` lines: `X{i}_E_on`, `_E_off`, `_vds_pk`, `_vgs_pk`, `_rms_i`, `_MaxTj_on/off` and `_cond_ratio` (= `rms_i / (I_DC/N_devices)`). Plotting code finds results by these names. LTspice reports them in lowercase (`x1_e_on`).
  - All windows sit in the **second** switching period and start at the gate edges of that device's `PULSE` source: turn-on at `T_sw + Vdrive_delay`, turn-off at that `+ tdrv_rise + T_on_corr`. Loss integration windows last the edge's rise/fall time plus `min(500 ns, 2.5 % of T_on)`, Tj windows 0.5 µs.
  - `X{i}_rms_i` runs from the drain current rising after the turn-on edge to `V(D,S)` rising after mid on-time. Its trigger delays follow `T_sw` and `T_on`, so sweeping `T_sw_i` or `D_on_i` is fine.
- `define_selective_saving` writes the `.save` lines and **always adds `meas_required_traces()`**. When `.save` is present, LTspice keeps only the saved quantities. It aborts the transient ("Current not found") if a `.meas` uses an unsaved one. If you add or change a `.meas` expression, add its traces to `meas_required_traces()`.
- Node and current names such as `V(G{i})`, `I(X{i}:L_drain)`, `X{i}:hemt_s_noLs`, `xg{i}:Lg_minusLcommonsrc` and `V(Tj{i})` are tied to the hierarchy in `hemt_cell_V*.asc` / `gate_cell_V1.asc` / `ThermalNetwork_EPC2305.asc` in `00 ComonLibs`.

## Simulation GUI (`01 Code/SimGUI.py` + `SimWorkflow.py`)

The GUI runs the same flow as `ParallelGaN_script.py`. The code is split into strict layers:

| File | Role | Rule |
|---|---|---|
| `SimGUI.py` | Tkinter view and flow control only | No simulation or plot logic. Passes raw entry text to `SimWorkflow` and shows the `ValueError` messages it raises |
| `SimWorkflow.py` | Logic layer used by the GUI | No tkinter imports. Orchestrates the steps; delegates to the two modules below |
| `SimConfiguration.py` | Netlist, config and `.meas` logic (`LtSimConfiguration`) | Shared with the script |
| `ResultPlotting.py` | Plot functions | Shared with the script; the GUI calls them unchanged |

Put new logic in `SimWorkflow.py`, or in `LtSimConfiguration` / `ResultPlotting` when the script should get it too. Never put it in `SimGUI.py`.

**Tab 1, Simulation.** It has five sections stacked vertically:

1. **`.asc` file picker.** Defaults to `ParGan_V5.asc`. Picking a schematic of the other kind loads its config (`default_config_path`), and loading a config of the other kind switches the schematic.
2. **Base config editor.**
   - The config is loaded from and saved to JSON files in `01 Code/configs/`. `ParGan_V5_4dev.json` loads at startup.
   - **Generate** builds the script's defaults for N devices with `build_default_base_config`, reading HEMT params from the `.lib` (V4) or every value from the schematic's `.param` lines (V5).
   - Fields are rebuilt from the dict's keys: global keys on top, then a table with one row per parameter and one column per device (`split_config_keys`).
   - Values may use engineering notation (`2.5n`). `parse_config_values` converts them back using the loaded dict's types.
3. **Nodes to save.**
   - `scan_asc_nodes` lists `V(<net>)` for every `FLAG`, plus the known `hemt_cell` internal traces (`HEMT_CELL_TRACES`) of each `X{i}` instance.
   - Anything belonging to a device that isn't simulated is dropped, because those branches get trimmed.
   - `default_saved_traces` pre-selects what the derived waveforms need.
4. **Study type.**
   - The types are sweep, perturbation and 2-param (multiparam, all combinations).
   - The rows of varied parameters change with the type. `build_study` turns them into a `Study`.
   - Perturbation simulates every chosen parameter at base × (1 ± `k_perturb`), the same % for all (default 5%). The per-row tolerance (`rel` p.u. or `abs`, prefilled from `SimWorkflow.DEFAULT_TOLERANCES`, mostly guesses) only weights the results; it doesn't change the runs. Parameters with base value 0 are refused.
5. **Run button.**
   - `run_study` runs in a worker thread. It reports `on_progress(completed, failed, total)` through a `queue.Queue` that the GUI polls with `after()`, which drives the elapsed time, the counters and the progress bar.
   - The *Indiv. sim. Timeout [s]* field (default `SIM_TIMEOUT_S` = 300) is parsed by `parse_timeout` and passed to `run_study(timeout_s=...)`, which caps each LTspice run. The *Failed* counter turns red when it is above 0.
   - **Stop** sets the `stop_event`: no new runs are launched, the running ones finish, and the partial result is kept (`StudyResult.stopped`).
   - Tk must only be touched from the main thread. Tk variables freed by the garbage collector in the worker thread cause `RuntimeError: main thread is not in main loop`. That's why `start_run` calls `gc.collect()` and removed study rows are `clear()`ed.

**Tab 2, Plots.** It is a generic editor over `SimWorkflow.PLOTS`:

- Perturbation studies get `generate_sensitivity_heat_map`: normalized sensitivity S = (ΔY/|Y0|)/(Δp/|p0|) by central difference, strongest parameter on top, `*` where the + and − runs disagree (nonlinear). `weight_by_tolerance` shows S × tolerance, the expected % change (linear estimate).
- 2-param studies get `generate_multiparam_heat_maps` (KPI over the grid, one heat map per device; `delta_to_base` subtracts each device's base-run value and uses a diverging map centred on 0; `delta_percent` shows that difference as % of |base value|, blank where the base value is 0) and `plot_wfm_2param` (hue = first param, lightness = second param, read off a 2D colour key; `swap_axes` exchanges them; clicking a curve or a key swatch highlights that run in every subplot and greys out the rest) and `plot_wfm_2param_3d` (3D waterfall per waveform: x = time, depth = second param, colour = first param, optional translucent `fill` ribbons; 3D axes don't clip, so the edge window crops the data). `plot_wfm_from_all_runs` (one legend entry per run) is only offered for sweep/perturbation.
- After a 2-param (multiparam) study, `run_study` also writes `results/<asc stem>_multiparam_<timestamp>.csv` with `export_meas_csv`: one row per run (base run first), columns = the two parameter values, then every `.meas` value. The path is in `StudyResult.meas_csv`.
- *Save results as...* / *Load results...* pickle the whole `StudyResult` to `results/` (gitignored) with `save_result` / `load_result`, so plots can be redone without simulating.
- `StudyResult` also carries a time breakdown (`sim_s`, `longest_sim_s`, `read_s`), shown in the summary line.

- Each `PlotSpec` wraps one `ResultPlotting` function and lists the study types it applies to.
- `plot_args()` reads the function's **real signature**:
  - `meas_res` and `base_config` (`AUTO_ARGS`) are filled from the `StudyResult`.
  - Every other argument becomes a `PlotArg` (`multi` / `choice` / `bool` / `text`), with choices and defaults taken from the result. The GUI draws a widget per kind.
- `launch_plot()` converts the values and calls the function:
  - It passes a shallow copy of `meas_res`, because ResultPlotting pops the base run.
  - It drops the base run for `plot_wfm_from_all_runs`.
  - It converts `skip_branches` to the format each function expects: substring `'x3_'` or int `3`.
  - It runs inside `chdir(REPO_ROOT)` so `save_figs` writes to `plots/`.
- `SimGUI.main()` sets `plt.ion()`, so the `plt.show()` calls inside ResultPlotting open non-blocking windows.
- Every 2D figure is created with `layout='constrained'`, which re-fits labels, colour bars and outside legends (`loc='outside ...'`) on every resize. Don't call `plt.tight_layout()` or `subplots_adjust`. 3D figures use no layout engine: constrained collapses 3D axes and tight doesn't support them.
- **To add a plot:** write the function in `ResultPlotting.py` and add a `PlotSpec` to `PLOTS`. Argument names already known to `plot_args()` get proper widgets. Unknown ones fall back to a text field, parsed as a number when possible.

**Results structure.** `StudyResult.meas_res[run_name]` contains:

- `config_changes`
- `meas results`: the `.meas` values.
- `traces`: every saved node, keyed by its expression.
- `waveforms`: `time` plus the derived per-device `i_drain_i`, `v_gs_i`, `v_ds_i`, `Tj_i` and, in V5, `p_loss_i`. These are built only when their source traces were saved.

`traces` and `waveforms` are read-only NumPy arrays, memory-mapped from one `temp/<run name>_<timestamp>.npy` per run (`_store_traces`), so large grids don't fill the RAM. `save_result` copies them into the `.pkl`. Results saved before this hold Python lists instead; plot code must accept both (`np.asarray`).

Failed runs are dropped.

**Gotchas.**

- `run_study` registers `02 Simulations/00 ComonLibs` as an AscEditor library path. Without it, `gate_cell_V1.asy` is only found when the CWD is the repo root.
- At startup, `SimGUI` and `ParallelGaN_script.py` call `clean_old_temp_files`, which deletes `.raw`, `.npy` and `.lib` files in `temp/` older than `TEMP_MAX_AGE_DAYS` (14). Saved studies in `results/` are never deleted.
- `validate_base_config` checks that every `dev_<i>` has a `.subckt` in the library, so a missing model is reported before anything runs.
- `run_study` also `chdir`s to the repo root while it runs. That changes the CWD of the whole process.
- Every LTspice run uses all CPU threads. `PARALLEL_SIMS = cpu_count // 4` (8 on 32 threads). At 16, runs slowed from ~3 s to over 30 s and were killed by the 30 s timeout of the time.
- LTspice rejects 0 Ω resistors ("Resistance must not be zero"). `build_study` and `validate_base_config` refuse them.

## Other analysis scripts

- `GanLossEstimation.py` is a standalone analytical loss model (`GaNDevice`, datasheet polynomial fits) for EPC2305. `calculate_switching_losses(Isw_on, Isw_off, V_sw, f_sw, t_deadtime, analysis_type)` returns `(P_total, P_on, P_off, P_gate, P_sd, P_coss)`; `calculate_conduction_losses(I_rms)` returns `I_rms² · Rds_on(T_j)`. Its `__main__` plots stacked losses vs current at 100 V / 100 kHz / 5 ns deadtime. The reverse-conduction loss uses a simplified `0.75 · t_deadtime` estimate (the detailed one is computed and then overwritten, because it went negative).
- `ThermalNetwork.py` is a script with no functions to import: it runs the fit at import time and shows a plot. See the known issue under *Simulated circuit*.
- `sim_runner_asc_example.py` is a PyLTSpice usage example built on `02 Simulations/01 Examples/Batch_Test.asc`. Run it from the repo root (relative paths).

## STM32 firmware ↔ GUI protocol

The MCU is an STM32G474RE (Nucleo) on a 170 MHz clock. TIM1 CH3/CH3N (PA10/PB9) generates complementary PWM with hardware deadtime. ADC2 (Iin on PA5, Io on PA6) and ADC5 (Vin on PA8, Vout on PA9) run in circular DMA mode. USART2 (PA2/PA3, the ST-LINK virtual COM port) runs at 115200 baud.

- Everything runs from the `while(1)` super-loop in `main.c`: poll UART bytes non-blockingly (`UART_CheckForIncomingCommands`), convert the latest DMA samples, send telemetry every 100 ms. No interrupts or RTOS in user code.
- Power-up state: PWM outputs **off** (`PWM_SetOutputState(0)`). TIM1 defaults from CubeMX: ARR 1699 (100 kHz), CCR3 850 (50 %), DTG 9 (≈53 ns).
- `PWM_SetFrequency` keeps the duty ratio and clamps ARR to 16 bit, so the lowest frequency is ≈2.6 kHz. `PWM:FREQ:0` is ignored.
- `mode_bo_active` / `mode_dpt_periodic` are set by `MODE:` commands but nothing reads them yet. `BO:ENABLE:1` starts the PWM in any mode, and `MODE:DPT:…` does **not** stop a running PWM (only `MODE:BO` does).

Only edit inside the `/* USER CODE BEGIN … */ … /* USER CODE END … */` blocks of CubeMX-generated files. CubeMX regenerates everything else from the `.ioc`.

- **Telemetry (MCU→PC), every 100 ms:** `Vin:%.3fV Vo:%.3fV Iin:%.3fA Io:%.3fA\r\n`. With `SEND_BINARY_ADC_READINGS=1` it sends raw counts with a `b` suffix instead. `serial_comm.SerialManager._parse_telemetry_line` parses both formats. Sensor scaling (divider ratios, shunt × AMC gain × op-amp gain) lives in the `*_factor` constants in `main.c`, so keep those in step with the board design.
- **Commands (PC→MCU):** newline-terminated ASCII, split on `:` in `Parse_SerialCommand`:
  - `PWM:DUTY:<pct>`, `PWM:FREQ:<Hz>`, `PWM:DT:<ns>`. Deadtime is rounded up to 5.88 ns ticks and clamped to 32 ticks (≈188 ns). The GUI shows the same quantisation and clamp to the user.
  - `BO:ENABLE:<0|1>`, `MODE:BO:…`, `MODE:DPT:<periodic|single_shot>`
  - `DPT:SINGLE_SHOT`, `DPT:SET;key=val;…`. These are parsed but are **still TODO stubs**: DPT operation isn't implemented yet.
- Known mismatches to watch for:
  - `ESA_ParGan_GUI.send_BO_settings` builds a `BO:SET;…` line that the firmware doesn't handle, but nothing calls it. Buck settings go out as the individual `PWM:*` commands. A strict `xfail` test in `tests/test_serial.py` records this.
  - The firmware RX buffer is `CMD_BUFFER_SIZE 64`. A longer line is lost (on overflow the index resets, and the tail is then parsed as a command and ignored), so the GUI splits `DPT:SET;…` into lines of at most 63 characters (`MAX_COMMAND_LENGTH`).
  - `MODE:DPT:<periodic|single_shot>` sets `mode_dpt_periodic`; the `mode=` key inside `DPT:SET;…` is a stub like the other keys.

## PC GUI (`03 PC GUI`)

- `serial_comm.SerialManager` owns the port and a daemon RX thread. Callbacks (`on_telemetry`, `on_status`, `on_raw_line`) are called **from that thread**; `ESA_ParGan_GUI` forwards them to Tk with `root.after(0, …)`. Keep that pattern for any new callback.
- `_parse_telemetry_line` matches `Vin|Vo|Iin|Io: <number><unit>` pairs with a regex, so the field order doesn't matter. Power and efficiency are only computed when all four scaled values are present.
- The GUI has two exclusive sections chosen by radio button (`selected_part`: 2 = DPT, 3 = buck). The unselected one is greyed out. Inputs are validated in the GUI before sending (duty 0–100, frequency > 0, deadtime ≥ 0).
- The DPT timing labels show `int(T_us · 170)` ticks at 170 MHz. The firmware doesn't implement those timings yet, so keep the two in step when it does.

## Scope waveform grabber (`05 Oscilloscope Waveform Extractor`)

- `RSMXO44_wfm_acquirer.py` calls `_run_gui()` at module level (no `__main__` guard), so importing it opens the window. `acquire_scope_waveforms` and `save_waveforms` are usable on their own if you add the guard.
- Sequence: `FORM ASC`, manual record length (`RECORD_LENGTH`), channels on, `ACQuire:TYPE AVER` with count 128, `RUN`, wait `AVERAGE_WAIT_SECONDS`, `STOP`, read `CHANnel<n>:WAV1:DATA?` per channel, then restore `SAMP` + `RUN` in a `finally`. The time axis is rebuilt from `ACQuire:SRATe?` and `TIMebase:HORizontal:POSition?`; all traces are trimmed to the shortest length.
- It always acquires C1–C4; the GUI labels only rename them. Two channels with the same label overwrite each other in the saved file.
- Output goes to `SavedWfms/<YYYY-MM-DD>/` next to the script, which is **not** gitignored. Don't commit captures by accident.

## Tests (`tests/`)

- Run `python -m pytest tests` before committing. No test needs the board or the scope. Tests marked `ltspice` are skipped unless you pass `--ltspice`.
- `conftest.py` puts `01 Code` and `03 PC GUI` on the path, forces the `Agg` backend, and redirects `temp/` and `results/` to a temporary folder. Its `prepare` fixture runs the real netlist steps of `run_study` without LTspice.
- `test_config.py`: config parsing and study setup. `test_hemt_models.py`: per-device model variants. `test_netlist.py`: trimming, params, `.meas` and `.save`. `test_results.py`: results, plots and temp cleanup. `test_v5.py`: everything specific to V5, including the retry (the other simulation tests use V4). `test_serial.py`: telemetry, commands and firmware limits, which it reads from `main.c`.

## Conventions

- Hard-coded settings sit at the top of each script, as constants (`V_DC`, `SCOPE_IP`, …). Change them there; don't add CLI argument parsing.
- LTspice is auto-detected (`SimRunner(simulator=None)`). Don't hard-code a path to the LTspice executable.
- Device indexing is 1-based everywhere (`_1 … _N` in V4, HS `_1…` and LS `_9…` in V5). Some plotting `skip_branches` arguments take strings like `'x3'` and others take integers. `SimWorkflow._convert_skip_branches` deals with this for the GUI.
- Default circuit values live in `SimWorkflow.build_default_base_config` (V4), the `.param` lines of `ParGan_V5.asc` (V5) and the JSON files in `01 Code/configs/`. `ParallelGaN_script.py` has no defaults of its own.
- HEMT model params are stored by SPICE name (`k2_1`) but shown in the GUI and plot labels by friendly name (`Vgs_th_1`). Convert with `SimWorkflow.display_name` / `config_key` (or `ResultPlotting.friendly_name`).
- Config values are plain SI numbers. The GUI labels show the unit from `SimWorkflow.PARAM_UNITS`. When you add a config parameter, add its unit there too.
