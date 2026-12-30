# ESA_parallel_GaN

Code for an ESA study of **paralleled GaN HEMTs** (Infineon IGC033S10S1, 100 V, and EPC2305, 150 V). The study asks how evenly
N devices placed in parallel share current, switching losses and junction temperature, and which
device and layout parameters (threshold voltage, transconductance, gate loop, common-source
inductance, …) make the sharing worse.

The repo covers the whole chain:

- LTspice simulation of N paralleled devices, driven from Python. A GUI runs parameter sweeps,
  tolerance (perturbation) studies and 2-parameter grids, then plots the results.
- Analytical loss and thermal models of the EPC2305.
- Firmware for an STM32G474 board that runs a buck converter / double-pulse test (DPT).
- A PC GUI that controls that board over USB serial.
- A tool that grabs waveforms from an R&S MXO44 oscilloscope for bench measurements.

## Repository layout

The folders are numbered and contain spaces, so quote paths in the shell.

| Folder | Contents |
|---|---|
| `01 Code/` | Python simulation automation, plotting and analytical models |
| `01 Code/configs/` | Saved base configurations (operating point + per-device parameters) as JSON |
| `02 Simulations/00 ComonLibs/` | Shared LTspice parts: the Infineon CoolGaN and EPC model libraries, the HEMT cell, gate-loop cell and thermal network subcircuits |
| `02 Simulations/02 ParallelGaN/` | Top-level schematics. `ParGan_V5.asc` (Infineon) is the current one and `ParGan_V4.asc` (EPC) still works; V2/V3 are older versions |
| `02 Simulations/01 Examples/` | `Batch_Test.asc`, used by the PyLTSpice example script |
| `03 PC GUI/` | Tkinter GUI that talks to the STM32 board |
| `04 STM32 Code/` | STM32CubeIDE projects. `02 PWM and ADC/Micro_buck` is the current firmware; `01 Debug Tries` is an early test project |
| `05 Oscilloscope Waveform Extractor/` | MXO44 waveform grabber |
| `tests/` | Automatic checks (pytest) of the Python code and the serial protocol |
| `temp/`, `plots/`, `results/` | Generated output (gitignored): netlists and `.raw` files, saved figures, saved studies |

## Setup

1. Install Python 3.12 or newer and LTspice (Windows). PyLTSpice finds LTspice by itself.
2. Install the Python packages from the repo root:

   ```powershell
   pip install -r requirements.txt
   ```

3. For the firmware, install STM32CubeIDE.

## The simulated circuits

The tool simulates two schematics. V5 is the default. The base configuration has to belong to the
schematic: picking a schematic in the GUI loads its configuration, and the other way round.

### V5: half-bridge buck with Infineon devices (default)

`02 Simulations/02 ParallelGaN/ParGan_V5.asc` is a synchronous buck converter:

- Devices 1 to 8 are the **high side (HS)** and 9 to 16 the **low side (LS)**. `N_devices` counts both
  sides and must be even. With 4 devices, 1 and 2 are the high side and 9 and 10 the low side.
- All devices of one side share one gate driver. Each has its own gate resistor and parasitics.
- The device model (IGC033S10S1) takes its settings from the schematic, so nothing is changed in the
  `.lib` file. The threshold voltage is set with `dVth_<i>`: -1 is the minimum of the model's
  spread, 0 typical and +1 the maximum.
- Junction temperature is part of the device model and starts at the case temperature `Tcase_<i>`. Within one
  simulation (about 100 µs) it hardly rises, so `MaxTj` stays close to `Tcase`.
- Each run simulates 80 µs first (at least 4 periods, always whole periods) and then records 1.1 periods.
  Time 0 in the plots is the start of that recorded period.

Measured per device: the same as V4 (below), plus the energy lost in one whole period (`E_loss`) and the
average power (`P_loss`). `cond_ratio` compares the device's RMS current with the mean of its own side.
`E_on` and `E_off` cover the 250 ns or so after that device's own gate edges.

| Parameter | Meaning |
|---|---|
| `V_DC`, `Iout`, `N_devices` | Input voltage, output current (sets the load resistance), number of devices on both sides together |
| `freq`, `dutyCycle` | Switching frequency and duty cycle |
| `tdead`, `propDelay` | Dead time, and driver delay. The schematic applies the delay **to the high side only**, so the real dead times are `tdead - propDelay` before the low side turns on and `tdead + propDelay` before the high side does |
| `V_IN_Driver`, `R_Driver_PD` | Driver supply and pull-down resistance |
| `Tamb`, `Tcase_i` | Ambient temperature, case temperature of each device |
| `dVth_i` | Position in the threshold voltage spread, -1 to +1 |
| `R_g_i`, `Lg_uncommon_i` | External gate resistor and gate-loop inductance |
| `R_drain_i`, `L_drain_i`, `R_source_i`, `L_source_i`, `L_common_source_i`, `R_pcb_branch_i` | Parasitics, as in V4 |

`dVth` is 0 in the provided configurations, so it can't be perturbed by a percentage. Use a sweep.

Some V5 runs fail because LTspice's normal solver doesn't converge. The tool repeats those with the slower
alternate solver by itself, once the rest of the batch is done.

### V4: clamped inductive cell with EPC devices

`02 Simulations/02 ParallelGaN/ParGan_V4.asc` is a clamped inductive switching cell:

- A DC source `V_DC` feeds a load current source `I_DC`, which stands in for the inductor. When the
  switches are off, the current freewheels through an ideal diode (`RecirDiode`).
- Up to 10 EPC2305 branches (`X1`…`X10`) switch that current in parallel. The Python code removes
  the branches above `N_devices` before each run.
- Each branch has:
  - a **HEMT cell** (`hemt_cell_V2`): drain, source and common-source inductance and resistance
    around the EPC2305 model. The device's junction temperature is set by `Q_Tj_<i>`.
  - a **gate cell** (`gate_cell_V1`): driver resistance, external gate resistor and the gate-loop
    inductance that isn't shared with the power loop.
  - a **pulse gate driver** `Vgdrv<i>` with its own on/off voltage, delay, rise/fall time,
    period and duty cycle.
  - a PCB resistance to the shared drain bus (`R_pcb_branch_<i>`).
  - a **thermal network** (`ThermalNetwork_EPC2305`): a 4-stage Foster model of the junction-to-case
    impedance. The loss source `B<i>` feeds it the device's instantaneous loss, so `V(Tj<i>)`
    gives the junction temperature.
- The transient runs for two switching periods. All measurements are taken in the **second**
  period, so the start-up of the first period doesn't affect them.

Measured per device (`.meas`): turn-on and turn-off energy (`E_on`, `E_off`), drain–source and
gate–source voltage peaks (`vds_pk`, `vgs_pk`), RMS conduction current (`rms_i`), peak junction
temperature at turn-on and turn-off (`MaxTj_on`, `MaxTj_off`) and the current-sharing ratio
`cond_ratio` = `rms_i / (I_DC / N_devices)`. A ratio of 1 means the device carries exactly its share.

### V4 parameters

Every run is described by a flat configuration. Per-device parameters carry the device number as a
suffix (`R_drain_1`, `R_drain_2`, …). Values are plain SI numbers.

| Parameter | Meaning |
|---|---|
| `V_DC`, `I_DC`, `N_devices` | Bus voltage, load current, number of paralleled devices |
| `dev_i` | Device model name (`EPC2305`) |
| `Q_Tj_i` | Junction temperature the device model runs at (°C) |
| `R_drain_i`, `L_drain_i`, `R_source_i`, `L_source_i` | Power-loop parasitics of the branch |
| `L_common_source_i` | Inductance shared by the gate and power loops |
| `R_pcb_branch_i` | PCB resistance from the drain bus to the branch |
| `Lg_uncommon_i`, `R_g_i`, `R_driver_i` | Gate-loop inductance, external gate resistor, driver output resistance |
| `Vdrv_on_i`, `Vdrv_off_i`, `Vdrive_delay_i`, `tdrv_rise_i`, `tdrv_fall_i` | Gate drive pulse |
| `T_sw_i`, `D_on_i` | Switching period and duty cycle |
| `Vgs_th_i` (`k2`), `k_gm_factor_i` (`A1`), `Vgs_th_k_corner_i` (`k3`), `Rds_on_base_i` (`rpara`), `Rgate_int_i` (`rg_value`) | EPC2305 model parameters, read from the EPC library |
| `gm_Tc_i` (`aITc`), `Rds_on_Tc_i` (`arTc`), `Vgs_th_Tc_i` (`k2Tc`) | Temperature coefficients of the EPC2305 model |

The EPC model parameters are stored in the JSON files under their SPICE names (in brackets above).
The GUI and the plots show the friendly names. In every run, each device simulates its own
copy of the EPC2305 subcircuit, written to `temp/` with the values from the configuration, so the
configuration always overrides the library. If you change `dev_i` to another part, change that
device's model parameters too. The library in `00 ComonLibs` is never edited.

## How to run a study

Start the simulation GUI (it works from any folder):

```powershell
python "01 Code/SimGUI.py"
```

### Tab 1: Simulation

Work through the five numbered sections from top to bottom:

1. **Simulation file.** `ParGan_V5.asc` is selected by default. Use *Browse...* to pick `ParGan_V4.asc`; its configuration is then loaded too.
2. **Base configuration.** The operating point and the per-device parameters. `ParGan_V5_4dev.json` loads at startup.
   - *Load JSON...* / *Save JSON as...* switch between saved operating points in `01 Code/configs/`
     (`ParGan_V5_<N>dev.json` for V5 and `base_config_<N>dev.json` for V4).
   - *Generate* builds the default values for the chosen number of devices. For V5 they are the values drawn in the schematic.
   - Edit any value in the table. Engineering notation is accepted, e.g. `2.5n` or `200p`.
   - Resistances can't be 0: LTspice refuses them. Use a small value such as `1u`.
3. **Nodes to save.** These waveforms are kept in the results. *Select defaults* picks the ones the waveform plots need. The traces the measurements need are always saved.
4. **Study.** Pick the study type and add the parameters to vary:
   - *Sweep*: each parameter goes from *Start* to *Stop* in *Points* steps (tick *Log* for log spacing), one parameter at a time.
   - *Perturbation*: each parameter is simulated a bit above and a bit below its base value, one at a time. All of them move by the same percentage (*Perturb all by ±*, 5% by default), so their effects can be compared. The *Tolerance* of each parameter (relative or absolute) doesn't change the runs: it only weights the results in the plots. The prefilled tolerances are mostly guesses, so replace them with real data before relying on the weighted ranking. Parameters with base value 0 can't be perturbed.
   - *2-param sweep*: every combination of the two parameters' sweep points.
5. **Run.** Starts the batch and shows the progress. *Indiv. sim. Timeout [s]* caps the time of each LTspice run (300 s by default). *Stop* stops launching new simulations. Runs already started finish, and their results are kept.

Every study also simulates the unchanged base configuration first, as the reference.
When the run finishes, the GUI switches to the Plots tab.

### Tab 2: Plots

- Pick a plot on the left, adjust its arguments, and press *Plot*. Figures open in separate windows. Tick `save_figs` to write PNGs to `plots/` instead.
- The plots offered depend on the study type:

  | Study | Plots |
  |---|---|
  | Sweep | Measurements vs swept parameter; waveforms of all runs at the turn-on or turn-off edge, or over the full recording |
  | Perturbation | Normalized sensitivity heat map (% change of the output per 1% change of the parameter; tick `weight_by_tolerance` for the expected change over each tolerance); % variation bar plots; waveforms of all runs |
  | 2-param sweep | One heat map per device over the parameter grid (optionally as the difference to the base run, absolute or in %); waveforms coloured by both parameters (click a curve to highlight that run); a 3D waterfall of the waveforms |

- After a 2-param sweep, a table of all measurements is also written to
  `results/<schematic>_multiparam_<timestamp>.csv`.
- *Save results as...* stores the whole study in `results/`. *Load results...* reopens it later, so you can redo plots without simulating again.

### Without the GUI

`01 Code/ParallelGaN_script.py` runs the same flow from a script. Edit the settings at the top of
the file (schematic, base config file, `SIM_TYPE`, `SWEEPS`, `PERTURBATIONS`), then run:

```powershell
python "01 Code/ParallelGaN_script.py"
```

Set `RESULT_FILE` to save the results, so you can open them in the GUI's Plots tab later.

### Temporary files

Starting the GUI or the script deletes `.raw`, `.npy` and `.lib` files in `temp/` older than 14 days.
Studies saved in `results/` are never deleted.

### Performance

Each LTspice run uses all CPU threads, so the code runs only `cpu_count / 4` simulations at a time
(8 on a 32-thread machine). With more, runs slow down sharply and hit the timeout. A 4-device run
normally takes a few seconds. V5 runs take 5 to 15 s, and a batch takes longer when runs are repeated.

## Tests

```powershell
python -m pytest tests
```

The tests need neither the board nor LTspice. Add `--ltspice` to also run the two that start LTspice.

## Analytical models (`01 Code`)

- **`GanLossEstimation.py`**: an analytical loss model of the EPC2305 (`GaNDevice`). It splits the
  losses into turn-on, turn-off, Coss, gate drive, reverse conduction and conduction, using
  polynomial fits of the datasheet curves. Run it to plot the stacked losses vs switching current
  at 100 V, 100 kHz.
- **`ThermalNetwork.py`**: fits a 4-stage Foster network to the EPC2305 datasheet Zth(j-c) curve
  and prints `.param R<i>_th` / `C<i>_th` lines for `ThermalNetwork_EPC2305.asc`.
- **`sim_runner_asc_example.py`**: a minimal PyLTSpice example on `Batch_Test.asc`.

## Bench hardware

### STM32 firmware (`04 STM32 Code/02 PWM and ADC/Micro_buck`)

Runs on a NUCLEO-G474RE (STM32G474RE, 170 MHz). Open `Micro_buck.ioc` / the project in
STM32CubeIDE, build, and flash with the `Micro_buck Debug` launch configuration.

| Function | Peripheral | Pins |
|---|---|---|
| Complementary PWM with hardware deadtime (high/low side gate signals) | TIM1 CH3 / CH3N | PA10 / PB9 |
| Input current, output current | ADC2 (DMA) | PA5, PA6 |
| Input voltage, output voltage | ADC5 (DMA) | PA8, PA9 |
| Serial link to the PC, 115200 baud (Nucleo ST-LINK virtual COM port) | USART2 | PA2 / PA3 |

At power-up the PWM output is **off**. The defaults are 100 kHz, 50 % duty and about 53 ns
deadtime. Every 100 ms the board sends `Vin:<V>V Vo:<V>V Iin:<A>A Io:<A>A`. The scaling from ADC
counts to volts and amps (divider ratios, shunt, isolated amplifier and op-amp gains) is set by the
`*_factor` constants near the top of `main.c`. Update them if the sensing circuit changes.

Buck operation works. **DPT operation is not implemented yet**: the firmware accepts the DPT
commands but does nothing with them.

### PC GUI (`03 PC GUI`)

```powershell
cd "03 PC GUI"
python ESA_ParGan_GUI.py
```

1. Pick the board's COM port (*Scan* refreshes the list) and press *Connect*.
2. The telemetry panel shows Vin, Vout, Iin, Iout, input/output power and efficiency.
   *Show RX Monitor* shows the raw serial lines.
3. **Buck operation**: select *Use Buck Operation*, set the switching frequency, duty cycle and
   deadtime and send each with its button, then tick *Enable* to start switching. The GUI shows the
   deadtime the timer will really produce: it is rounded up to steps of 5.88 ns and limited to
   about 188 ns. The firmware has a single deadtime for both edges, so *T dt off* follows *T dt on*.
4. **DPT operation**: the pulse timings, periodic/single-shot mode and *Send DPT Settings* are in
   place on the GUI side, waiting for the firmware.

### Oscilloscope waveform grabber (`05 Oscilloscope Waveform Extractor`)

```powershell
python "05 Oscilloscope Waveform Extractor/RSMXO44_wfm_acquirer.py"
```

Connects to an R&S MXO44 over LAN (VISA, `TCPIP::<ip>::INSTR`). Enter the scope's IP, name the four
channels (the names become the column headers), enter the operating point (Vin, Iout, fsw) and
press *Acquire & Save*. The tool:

1. sets the record length (50 000 points) and switches the channels on,
2. averages 128 acquisitions for about 5 s, then stops the scope,
3. downloads all four channels and puts the scope back into normal running mode,
4. saves `SavedWfms/<date>/<name>Vin<V>_Io<I>_f<kHz>.csv` and a matching `.npz` next to the script.
   An existing file is never overwritten: `_1`, `_2`, … are appended.

The defaults (IP address, record length, timeouts, averaging time) are constants at the top of the script.
