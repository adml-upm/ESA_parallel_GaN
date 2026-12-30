"""Logic layer behind SimGUI.py.

Everything that is not widgets or flow control lives here: config files, .asc node
scanning, turning GUI text into a study definition, running the LTspice batch and
dispatching to ResultPlotting. Mirrors the flow of ParallelGaN_script.py.
No tkinter imports in this file.
"""
import contextlib
import copy
import csv
import dataclasses
import inspect
import json
import os
import pickle
import re
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PyLTSpice import SimRunner, AscEditor, RawRead, LTspice
from PyLTSpice.log.ltsteps import LTSpiceLogReader
from spicelib.editor.base_editor import scan_eng

from SimConfiguration import (HalfBridgeConfiguration, LtSimConfiguration, configuration_for,
                              configuration_for_schematic)
from ResultPlotting import (generate_sweep_plots, generate_perturbation_barplots,
                            generate_sensitivity_heat_map, generate_multiparam_heat_maps,
                            plot_wfm_from_all_runs, plot_wfm_2param, plot_wfm_2param_3d, friendly_name)

REPO_ROOT = Path(__file__).resolve().parent.parent
V4_SIM_PATH = REPO_ROOT / "02 Simulations" / "02 ParallelGaN" / "ParGan_V4.asc"  # EPC, clamped inductive cell
V5_SIM_PATH = REPO_ROOT / "02 Simulations" / "02 ParallelGaN" / "ParGan_V5.asc"  # Infineon, half-bridge buck
DEFAULT_SIM_PATH = V5_SIM_PATH
CONFIG_DIR = Path(__file__).resolve().parent / "configs"
OUTPUT_DIR = REPO_ROOT / "temp"
RESULTS_DIR = REPO_ROOT / "results"
LIB_DIR = REPO_ROOT / "02 Simulations" / "00 ComonLibs"

# Config loaded together with each schematic, by the class that handles it
DEFAULT_CONFIGS = {HalfBridgeConfiguration: (V5_SIM_PATH, CONFIG_DIR / "ParGan_V5_4dev.json"),
                   LtSimConfiguration: (V4_SIM_PATH, CONFIG_DIR / "base_config_4dev.json")}

SIM_TYPES = ('sweep', 'perturbation', 'multiparam')
PERTURB_MODES = ('rel', 'abs')  # how a tolerance is given: p.u. of the base value, or in the parameter's unit
# Each LTspice run uses every CPU thread, so too many parallel runs thrash and hit SIM_TIMEOUT_S.
# Measured on 32 threads (10x10 grid): 16 parallel 67 s (longest run 20-39 s), 8 parallel 75 s (longest 5.5 s).
PARALLEL_SIMS = max(1, (os.cpu_count() or 4) // 4)
# Default per-run timeout; the GUI can override it per study. V5 runs take 5-25 s, and up to a few times that when
# they are repeated with the alternate solver.
SIM_TIMEOUT_S = 300
# clean_old_temp_files: LTspice waveforms (.raw), stored run traces (.npy) and per-run model copies (.lib) in temp/
# older than this are deleted
TEMP_MAX_AGE_DAYS = 14
TEMP_CLEAN_SUFFIXES = ('.raw', '.npy', '.lib')

# Traces inside each hemt_cell instance X{i}; not visible as FLAGs in the top-level .asc
HEMT_CELL_TRACES = ('I(X{i}:L_drain)', 'V(X{i}:hemt_s_nols)')
# Also offered for V5, where they give the loss waveform (gate_cell current included)
LOSS_TRACES = ('I(X{i}:R_drain)', 'I(X{i}:L_common_source)', 'I(XG{i}:Lg_minusLcommonsrc)')
# Per-device waveforms derived after the run (used by plot_wfm_from_all_runs)
DERIVED_WAVEFORMS = ('i_drain', 'v_gs', 'v_ds', 'Tj', 'p_loss')
_DERIVED_SOURCES = {'i_drain': ('I(X{i}:L_drain)',),
                    'v_gs': ('V(G{i})', 'V(S{i})'),
                    'v_ds': ('V(D{i})', 'V(S{i})'),
                    'Tj': ('V(Tj{i})',),
                    # Power into the device: same expression as the E_on / E_off measurements
                    'p_loss': ('V(X{i}:hemt_s_nols)', 'I(X{i}:L_common_source)', 'V(G{i})',
                               'I(XG{i}:Lg_minusLcommonsrc)', 'V(D{i})', 'I(X{i}:R_drain)')}


# ==================== Startup cleanup ====================
def clean_old_temp_files() -> int:
    """Delete the .raw, .npy and .lib files directly in temp/ last written more than TEMP_MAX_AGE_DAYS ago.
    Called once when SimGUI or ParallelGaN_script starts. Files in use are skipped.
    Saved studies in results/ are not touched. returns: number of files deleted."""
    if not OUTPUT_DIR.is_dir():
        return 0
    cutoff = time.time() - TEMP_MAX_AGE_DAYS * 24 * 3600
    deleted = 0
    for path in OUTPUT_DIR.iterdir():
        try:
            if path.suffix.lower() in TEMP_CLEAN_SUFFIXES and path.is_file() and path.stat().st_mtime < cutoff:
                path.unlink()
                deleted += 1
        except OSError:
            continue  # open in LTspice or already gone
    if deleted:
        print(f"Deleted {deleted} .raw/.npy/.lib files older than {TEMP_MAX_AGE_DAYS} days from {OUTPUT_DIR}")
    return deleted


# ==================== Base configuration ====================
def device_indices(cfg: dict) -> list[int]:
    """Schematic indices of the devices of a config: 1..N in V4, 1.. (HS) and 9.. (LS) in V5."""
    return configuration_for(cfg).device_indices(int(cfg.get('N_devices', 0)))


def device_label(cfg: dict, i: int) -> str:
    return configuration_for(cfg).device_label(i)


def max_devices(sim_path) -> int:
    return configuration_for_schematic(sim_path).MAX_DEVICES


def matches_schematic(cfg: dict, sim_path) -> bool:
    return configuration_for(cfg) is configuration_for_schematic(sim_path)


def default_sim_path(cfg: dict) -> Path:
    """Schematic that a config belongs to."""
    return DEFAULT_CONFIGS[configuration_for(cfg)][0]


def default_config_path(sim_path) -> Path:
    """Config file to start from with a schematic."""
    return DEFAULT_CONFIGS[configuration_for_schematic(sim_path)][1]


def build_default_base_config(n_devices: int = 4, sim_path=None) -> dict:
    """Default base config for a schematic (DEFAULT_SIM_PATH if not given). V5: the values drawn in it."""
    sim_path = sim_path or DEFAULT_SIM_PATH
    if configuration_for_schematic(sim_path) is HalfBridgeConfiguration:
        if n_devices % 2 or not 2 <= n_devices <= HalfBridgeConfiguration.MAX_DEVICES:
            raise ValueError(f"N_devices must be an even number from 2 to {HalfBridgeConfiguration.MAX_DEVICES} "
                             f"(half high side, half low side)")
        return HalfBridgeConfiguration.defaults_from_schematic(sim_path, n_devices)
    sim_config = LtSimConfiguration()
    cfg = {'V_DC': 100, 'I_DC': 10, 'N_devices': n_devices}
    for i in range(1, n_devices + 1):
        cfg.update({
            f'dev_{i}': "EPC2305", f"Q_Tj_{i}": 25,
            f"R_drain_{i}": 1e-3, f"L_drain_{i}": 1e-9, f"R_source_{i}": 1e-3, f"L_source_{i}": 1e-9,
            f"R_pcb_branch_{i}": 1e-3,
            f"Lg_uncommon_{i}": 2.5e-9, f"L_common_source_{i}": 200e-12, f"R_driver_{i}": 1e-3, f"R_g_{i}": 1,
            f"Vdrv_off_{i}": 0, f"Vdrv_on_{i}": 5, f"Vdrive_delay_{i}": 1e-9,
            f"tdrv_rise_{i}": 1e-9, f"tdrv_fall_{i}": 1e-9, f"T_sw_{i}": 1 / 100e3, f"D_on_{i}": 0.5,
        })
        hemt_params = sim_config.get_hemt_parameters_from_lib(cfg[f'dev_{i}'])[cfg[f'dev_{i}']][0]
        cfg.update({k + f'_{i}': v for k, v in hemt_params.items()})
    return cfg


def load_base_config(path) -> dict:
    with open(path, 'r', encoding='utf-8') as f:
        cfg = json.load(f)
    # V5 configs written before the schematic parameter was renamed say 'Tcase1' instead of 'Tcase_1'
    return {re.sub(r'^Tcase(\d+)$', r'Tcase_\1', key): value for key, value in cfg.items()}


def save_base_config(cfg: dict, path):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(cfg, f, indent=2)


def split_config_keys(cfg: dict):
    """Group keys for display.
    returns: (global_keys, per_device, n_devices) with per_device = {base_name: {i: key}}"""
    n_devices = int(cfg.get('N_devices', 0))
    devices = device_indices(cfg)
    global_keys, per_device = [], {}
    for key in cfg:
        base, _, idx = key.rpartition('_')
        if base and idx.isdigit() and int(idx) in devices:
            per_device.setdefault(base, {})[int(idx)] = key
        else:
            global_keys.append(key)
    return global_keys, per_device, n_devices


def variable_params(cfg: dict) -> list[str]:
    """Config keys that can be swept/perturbed (numeric, excluding N_devices)."""
    return [k for k, v in cfg.items() if isinstance(v, (int, float)) and k != 'N_devices']


# HEMT model params are stored by SPICE name ('k2_1'); the GUI shows the friendly name ('Vgs_th_1')
_FRIENDLY_TO_SPICE = LtSimConfiguration().epc_model_param_mapping
_SPICE_TO_FRIENDLY = {v: k for k, v in _FRIENDLY_TO_SPICE.items()}


def display_name(key: str) -> str:
    """'k2_1' -> 'Vgs_th_1', 'k2' -> 'Vgs_th'. Other keys are returned unchanged."""
    return _SPICE_TO_FRIENDLY.get(key) or friendly_name(key)


# Units of the config values, keyed by config base name (no '_<i>' device index). All values are
# plain SI numbers. HEMT model units follow the EPC2305 .subckt equations in EPCGaNLibrary.lib.
PARAM_UNITS = {
    'V_DC': 'V', 'I_DC': 'A', 'Q_Tj': '°C',
    'R_drain': 'Ω', 'L_drain': 'H', 'R_source': 'Ω', 'L_source': 'H', 'R_pcb_branch': 'Ω',
    'Lg_uncommon': 'H', 'L_common_source': 'H', 'R_driver': 'Ω', 'R_g': 'Ω',
    'Vdrv_off': 'V', 'Vdrv_on': 'V', 'Vdrive_delay': 's', 'tdrv_rise': 's', 'tdrv_fall': 's',
    'T_sw': 's', 'D_on': 'p.u.',
    'A1': 'A/V', 'k2': 'V', 'k3': 'V', 'rpara': 'Ω', 'rg_value': 'Ω',
    'aITc': '1/°C', 'arTc': '1/°C', 'k2Tc': '1/°C',
    # V5 only
    'Iout': 'A', 'freq': 'Hz', 'dutyCycle': 'p.u.', 'tdead': 's', 'propDelay': 's', 'V_IN_Driver': 'V',
    'R_Driver_PD': 'Ω', 'Tamb': '°C', 'Tcase': '°C',
    'dVth': 'p.u.',  # position in the threshold spread of the Infineon model: -1 min, 0 typ, +1 max
}


def param_unit(key: str) -> str:
    """Unit of a config key or base name ('R_drain_1' or 'R_drain' -> 'Ω'); '' if unknown or unitless."""
    return PARAM_UNITS.get(key) or PARAM_UNITS.get(re.sub(r'_\d+$', '', key), '')


# Realistic ± spread between paralleled branches, keyed like PARAM_UNITS: (amount, 'rel' | 'abs').
# Used to weight the sensitivities of a perturbation study; it does not change what is simulated.
# Only R_g is a known figure. Everything marked 'guess' is a starting point to replace with
# datasheet, supplier or measured data.
DEFAULT_TOLERANCES = {
    'R_g': (0.01, 'rel'),                # standard 1% chip resistor
    'k2': (0.10, 'rel'),                 # guess. Datasheet VGS(th) limits are far wider: 0.8 / 1.1 / 2.5 V
    'rpara': (0.15, 'rel'),              # guess. Datasheet RDS(on): 2.2 typ, 3.0 mΩ max (+36%)
    'A1': (0.10, 'rel'),                 # guess
    'k3': (0.10, 'rel'),                 # guess
    'rg_value': (0.20, 'rel'),           # guess. Datasheet gives only 0.5 Ω typ
    'aITc': (0.10, 'rel'),               # guess
    'arTc': (0.10, 'rel'),               # guess
    'k2Tc': (0.10, 'rel'),               # guess
    'Q_Tj': (10, 'abs'),                 # guess: 10 °C between devices
    'L_drain': (0.20, 'rel'),            # guess: layout asymmetry, as for the other L and R below
    'L_source': (0.20, 'rel'),           # guess
    'L_common_source': (0.20, 'rel'),    # guess
    'Lg_uncommon': (0.20, 'rel'),        # guess
    'R_drain': (0.20, 'rel'),            # guess
    'R_source': (0.20, 'rel'),           # guess
    'R_pcb_branch': (0.20, 'rel'),       # guess
    'R_driver': (0.20, 'rel'),           # guess
    'Vdrv_on': (0.02, 'rel'),            # guess: regulated gate supply
    'Vdrv_off': (0.05, 'abs'),           # guess
    'Vdrive_delay': (0.5e-9, 'abs'),     # guess: skew between driver channels
    'tdrv_rise': (0.20, 'rel'),          # guess
    'tdrv_fall': (0.20, 'rel'),          # guess
    'T_sw': (1e-4, 'rel'),               # guess: crystal, 100 ppm
    'D_on': (0.01, 'rel'),               # guess
    'V_DC': (0.05, 'rel'),               # guess: operating point, not a mismatch
    'I_DC': (0.05, 'rel'),               # guess: operating point, not a mismatch
    # V5 only
    'dVth': (0.25, 'abs'),               # guess: a quarter of the way from typ to min/max
    'Tcase': (10, 'abs'),                # guess: 10 °C between devices
    'Tamb': (10, 'abs'),                 # guess: operating point, not a mismatch
    'Iout': (0.05, 'rel'),               # guess: operating point, not a mismatch
    'freq': (1e-4, 'rel'),               # guess: crystal, 100 ppm
    'dutyCycle': (0.01, 'rel'),          # guess
    'tdead': (0.10, 'rel'),              # guess
    'propDelay': (0.20, 'rel'),          # guess
    'V_IN_Driver': (0.02, 'rel'),        # guess: regulated gate supply
    'R_Driver_PD': (0.20, 'rel'),        # guess
}


def default_tolerance(name: str) -> tuple[float, str]:
    """(amount, 'rel' | 'abs') for a config key or display name; 10% when the parameter is not listed."""
    return DEFAULT_TOLERANCES.get(re.sub(r'_\d+$', '', config_key(name)), (0.10, 'rel'))


def config_key(name: str) -> str:
    """Inverse of display_name: 'Vgs_th_1' -> 'k2_1'. Other names are returned unchanged."""
    base, _, idx = name.rpartition('_')
    if base in _FRIENDLY_TO_SPICE and idx.isdigit():
        return f'{_FRIENDLY_TO_SPICE[base]}_{idx}'
    return name


def _parse_number(text: str) -> float:
    text = text.strip()
    try:
        return float(text)
    except ValueError:
        return float(scan_eng(text))  # accepts engineering notation, e.g. 2.5n, 200p


def parse_config_values(raw_values: dict, template: dict) -> dict:
    """Convert GUI text back into config values, using template's types.
    Raises ValueError naming the offending key."""
    cfg = {}
    for key, text in raw_values.items():
        if isinstance(template.get(key), str):
            cfg[key] = text.strip()
            continue
        try:
            value = _parse_number(text)
        except (ValueError, TypeError):
            raise ValueError(f"'{key}': cannot parse '{text}' as a number")
        cfg[key] = int(value) if isinstance(template.get(key), int) and value.is_integer() else value
    return cfg


def validate_base_config(cfg: dict):
    n = int(cfg.get('N_devices', 0))
    config_class = configuration_for(cfg)
    if not 1 <= n <= config_class.MAX_DEVICES:
        raise ValueError(f"N_devices must be between 1 and {config_class.MAX_DEVICES}")
    missing = [f'{base}_{i}' for base in split_config_keys(cfg)[1] for i in device_indices(cfg)
               if f'{base}_{i}' not in cfg]
    if missing:
        raise ValueError(f"Config has no entries for: {', '.join(missing[:5])}"
                         f"{'...' if len(missing) > 5 else ''}. Load a config made for {n} devices.")
    config_class.check_values(cfg)
    zero_r = [k for k, v in cfg.items() if param_unit(k) == 'Ω' and v == 0]
    if zero_r:
        raise ValueError(f"LTspice rejects 0 Ω resistors: {', '.join(zero_r)}. Use a small value such as 1m.")


# ==================== .asc viewing and node scan ====================
def open_in_ltspice(asc_path):
    """Open the schematic in the LTspice GUI (non-blocking), to look at it and read node names.
    Uses the LTspice that PyLTSpice auto-detects, else the Windows .asc file association."""
    path = Path(asc_path)
    if not path.is_file():
        raise ValueError(f"Schematic not found: {path}")
    if LTspice.spice_exe:
        subprocess.Popen([*LTspice.spice_exe, str(path)], cwd=path.parent)
    else:
        os.startfile(path)


# ==================== .asc node scan ====================
def scan_asc_nodes(asc_path, n_devices: int) -> list[str]:
    """List traces that can be saved: V() of every net label (FLAG) and the known
    hemt_cell internal traces of every X{i} instance. Nets/instances of devices that
    are not simulated with n_devices are dropped, since those branches get trimmed."""
    config_class = configuration_for_schematic(asc_path)
    devices = config_class.device_indices(n_devices)
    cell_traces = HEMT_CELL_TRACES + (LOSS_TRACES if config_class is HalfBridgeConfiguration else ())
    text = Path(asc_path).read_text(encoding='utf-8', errors='ignore')
    nets = {m.group(1) for m in re.finditer(r'^FLAG\s+\S+\s+\S+\s+(\S+)', text, re.MULTILINE)}
    instances = {int(m.group(1)) for m in re.finditer(r'^SYMATTR\s+InstName\s+X(\d+)\s*$', text,
                                                      re.MULTILINE | re.IGNORECASE)}

    def _in_range(name):
        m = re.search(r'(\d+)$', name)
        return m is None or int(m.group(1)) in devices

    def _sort_key(name):
        m = re.search(r'(\d+)', name)
        return (int(m.group(1)) if m else 0, name)

    traces = [f'V({net})' for net in nets if net != '0' and _in_range(net)]
    traces += [t.format(i=i) for i in sorted(instances) if i in devices for t in cell_traces]
    return sorted(traces, key=_sort_key)


def default_saved_traces(cfg: dict) -> list[str]:
    """Traces needed to build DERIVED_WAVEFORMS (same set the script saves). V4 leaves out the loss waveform."""
    names = [n for n in DERIVED_WAVEFORMS if n != 'p_loss' or configuration_for(cfg) is HalfBridgeConfiguration]
    traces = [src.format(i=i) for i in device_indices(cfg) for name in names for src in _DERIVED_SOURCES[name]]
    traces += [f'V(X{i}:hemt_s_nols)' for i in device_indices(cfg)]
    return list(dict.fromkeys(traces))


# ==================== Study definition ====================
@dataclass
class Study:
    sim_type: str
    sweeps: list = field(default_factory=list)          # [(param, start, stop, points, log_space)]
    perturbations: list = field(default_factory=list)   # [(param, tolerance, 'rel'|'abs')]
    k_perturb: float = 0.05   # every perturbed parameter is simulated at base * (1 ± k_perturb)


def build_study(sim_type: str, rows: list[dict], k_perturb_text: str = '0.05') -> Study:
    """rows (raw GUI text): sweep/multiparam -> {param, start, stop, points, log};
    perturbation -> {param, amount, mode}, where amount is the tolerance used for weighting.
    param may be a display name ('Vgs_th_1'); the Study stores config keys ('k2_1')."""
    if sim_type not in SIM_TYPES:
        raise ValueError(f"Unknown simulation type '{sim_type}'")
    rows = [r for r in rows if r.get('param')]
    if not rows:
        raise ValueError("Select at least one parameter to vary")
    if len({r['param'] for r in rows}) != len(rows):
        raise ValueError("Each parameter can only be selected once")
    if sim_type == 'multiparam' and len(rows) != 2:
        raise ValueError("2-param study needs exactly two parameters")

    study = Study(sim_type=sim_type)
    if sim_type == 'perturbation':
        try:
            study.k_perturb = _parse_number(k_perturb_text)
        except (ValueError, TypeError):
            raise ValueError(f"Perturbation '{k_perturb_text}' is not a number")
        if not 0 < study.k_perturb < 1:
            raise ValueError("Perturbation must be between 0 and 1 p.u., e.g. 0.05 for ±5%")
    for r in rows:
        param = config_key(r['param'])
        try:
            if sim_type == 'perturbation':
                study.perturbations.append((param, _parse_number(r['amount']), r['mode']))
            else:
                points = int(_parse_number(r['points']))
                if points < 2:
                    raise ValueError("points must be >= 2")
                start, stop = _parse_number(r['start']), _parse_number(r['stop'])
                if param_unit(param) == 'Ω' and 0 in (start, stop):
                    raise ValueError("LTspice rejects 0 Ω resistors; start or stop at a small value such as 1m")
                study.sweeps.append((param, start, stop, points, bool(r['log'])))
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Row '{r['param']}': {exc}")
    return study


# ==================== Running ====================
@dataclass
class StudyResult:
    sim_type: str
    meas_res: dict
    base_config: dict
    params_to_plot: list
    k_perturb: float
    ok: int
    failed: int
    total: int
    elapsed_s: float
    # Time breakdown: launching + waiting for LTspice, longest single LTspice run, reading .raw/.log files
    sim_s: float = 0.0
    longest_sim_s: float = 0.0
    read_s: float = 0.0
    stopped: bool = False   # True if the user stopped the batch early
    sim_path: str = ''
    tolerances: dict = field(default_factory=dict)  # perturbation study: {param: ± tolerance in p.u. of |base|}
    meas_csv: str = ''      # measurement table written after a 2-param study (export_meas_csv)


def export_meas_csv(result: StudyResult, path):
    """Write one row per run: the varied parameter values, then every .meas value (SI units).
    The base run is the first row, with the base values of the varied parameters."""
    params = list(result.params_to_plot)
    meas_keys = sorted({k for entry in result.meas_res.values() for k in entry['meas results']})
    param_headers = [f"{display_name(p)} [{param_unit(p)}]" if param_unit(p) else display_name(p) for p in params]
    # utf-8-sig so Excel shows the unit symbols (Ω, °C) correctly
    with open(path, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(['run'] + param_headers + meas_keys)
        for run_name, entry in result.meas_res.items():
            values = [entry['config_changes'].get(p, result.base_config[p]) for p in params]
            writer.writerow([run_name] + values + [entry['meas results'].get(k, '') for k in meas_keys])


def save_result(result: StudyResult, path):
    """Pickle a StudyResult so its plots can be redone without simulating again.
    The traces are copied into the file, so it does not depend on the .npy files in temp/."""
    data = {f.name: getattr(result, f.name) for f in dataclasses.fields(result)}
    data['meas_res'] = {run: {k: {n: np.array(v) for n, v in val.items()} if k in ('traces', 'waveforms') else val
                              for k, val in entry.items()}
                        for run, entry in result.meas_res.items()}
    with open(path, 'wb') as f:
        pickle.dump(data, f)


def load_result(path) -> StudyResult:
    """Load a file written by save_result. Only open files you saved yourself: unpickling runs code."""
    with open(path, 'rb') as f:
        data = pickle.load(f)
    known = {f.name for f in dataclasses.fields(StudyResult)}
    return StudyResult(**{k: v for k, v in data.items() if k in known})


def _configure(sim_config: LtSimConfiguration, study: Study):
    sim_config.default_k_perturb = study.k_perturb
    for param, start, stop, points, log_space in study.sweeps:
        sim_config.add_param_sweep_with_range(param, [start, stop], m_points=points, log_space=log_space)
    for param, _, _ in study.perturbations:
        if sim_config.base_cnfg_dict.get(config_key(param)) == 0:
            raise ValueError(f"{display_name(param)} is 0 in the base config, so it has no ±% perturbation. "
                             f"Give it a non-zero base value or study it with a sweep.")
        sim_config.add_param_perturbation(param, perturb_rel=study.k_perturb)


def _relative_tolerances(study: Study, base_config: dict) -> dict:
    """{config key: ± tolerance in p.u. of |base value|} of the perturbed parameters."""
    keys = {config_key(param): (amount, mode) for param, amount, mode in study.perturbations}
    return {k: amount if mode == 'rel' else amount / abs(base_config[k]) for k, (amount, mode) in keys.items()}


def parse_timeout(text: str) -> float:
    """Per-run timeout in seconds from a GUI entry (engineering notation allowed)."""
    try:
        timeout = float(scan_eng(text.strip()))
    except (ValueError, TypeError):
        raise ValueError(f"Timeout '{text}' is not a number")
    if timeout <= 0:
        raise ValueError("Timeout must be greater than 0 s")
    return timeout


def run_study(sim_path, base_config: dict, traces: list[str], study: Study,
              on_progress=None, stop_event: threading.Event | None = None,
              timeout_s: float = SIM_TIMEOUT_S) -> StudyResult:
    """Run the whole batch (blocking; call from a worker thread).
    on_progress(completed, failed, total) is called from this thread.
    Setting stop_event stops launching new runs; runs already started finish (each is capped at
    timeout_s) and the result holds what completed."""
    # Custom symbols/subcircuits (gate_cell_V1, hemt_cell_V2, ...) live in 00 ComonLibs, not next to the .asc
    if str(LIB_DIR) not in AscEditor.custom_lib_paths:
        AscEditor.set_custom_library_paths(*AscEditor.custom_lib_paths, str(LIB_DIR))
    # Same working directory as ParallelGaN_script.py (changes the process CWD while running)
    with contextlib.chdir(REPO_ROOT):
        return _run_study(sim_path, base_config, traces, study, on_progress, stop_event, timeout_s)


def _run_study(sim_path, base_config, traces, study, on_progress, stop_event, timeout_s) -> StudyResult:
    validate_base_config(base_config)
    if not matches_schematic(base_config, sim_path):
        raise ValueError(f"This base config does not belong to {Path(sim_path).name}. Load a config made for it, "
                         f"e.g. {default_config_path(sim_path).name}")
    if not traces:
        raise ValueError("Select at least one node to save")
    start = time.time()
    OUTPUT_DIR.mkdir(exist_ok=True)

    sim_config = configuration_for(base_config)(sim_output_folder=str(OUTPUT_DIR))
    sim_config.N_devices = int(base_config['N_devices'])
    sim_config.base_cnfg_dict = copy.deepcopy(base_config)
    _configure(sim_config, study)
    configs = list(sim_config.yield_cnfgs_sequentially(iter_type=study.sim_type))
    total = len(configs)

    retried = []  # tasks of the second attempts
    stopped = False

    def _to_retry():
        """Finished first attempts that LTspice gave up on (not timeouts), to be repeated with RETRY_SOLVER."""
        if sim_config.RETRY_SOLVER is None or stopped:
            return []
        return [t for t in runner.completed_tasks if t not in retried and t.retcode not in (0, -2)]

    def _failed():
        return runner.failSim - len(_to_retry())

    def _report():
        if on_progress:
            on_progress(runner.okSim + _failed(), _failed(), total)

    def _wait_for_runs():
        while runner.active_threads() > 0:
            time.sleep(0.25)
            runner.update_completed()
            _report()
        runner.wait_completion()
        _report()

    netlist = AscEditor(str(sim_path))
    runner = SimRunner(output_folder=str(OUTPUT_DIR), simulator=None,
                       parallel_sims=PARALLEL_SIMS, timeout=timeout_s)
    wfms_to_save = {t: t for t in traces}
    meas_res = {}
    _report()

    def _launch(sim_index, cfg, solver=None):
        sim_config.prepare_netlist_for_sim(new_cnfg=cfg, netlist=netlist, sim_index=sim_index)
        sim_config.define_selective_saving(wfms_to_save=wfms_to_save, netlist=netlist)
        if solver:
            netlist.add_instruction(f".options solver={solver}")
        run_name = f"{netlist.asc_file_path.stem}_sim_{sim_index}"
        return run_name, runner.run(netlist, run_filename=run_name + ".asc")

    for sim_index, (cfg, changed_params) in enumerate(configs, start=1):
        if stop_event is not None and stop_event.is_set():
            stopped = True
            total = len(meas_res)  # only the launched runs count from here on
            break
        run_name, _ = _launch(sim_index, cfg)
        meas_res[run_name] = {'config_changes': changed_params}
        _report()
    _wait_for_runs()

    failed_first = sorted(int(Path(t.netlist_file).stem.rsplit('_', 1)[-1]) for t in _to_retry())
    for sim_index in failed_first:
        if stop_event is not None and stop_event.is_set():
            stopped = True  # the runs not repeated count as failed
            break
        # The first attempt stays counted in failSim, so it is subtracted below
        retried.append(_launch(sim_index, configs[sim_index - 1][0], sim_config.RETRY_SOLVER)[1])
        _report()
    _wait_for_runs()
    sims_done = time.time()

    study_stamp = time.strftime('%Y%m%d_%H%M%S')  # own file names: an earlier result may still have its files open
    for raw, log in runner:
        if raw is None or log is None or log.stem not in meas_res:
            continue
        _collect_results(meas_res[log.stem], raw, log, traces, device_indices(base_config),
                         npy_path=OUTPUT_DIR / f'{log.stem}_{study_stamp}.npy')
    meas_res = {k: v for k, v in meas_res.items() if 'meas results' in v}  # drop failed sims

    run_times = [t.stop_time - t.start_time for t in runner.completed_tasks
                 if t.start_time is not None and t.stop_time is not None]
    end = time.time()
    result = StudyResult(sim_type=study.sim_type, meas_res=meas_res, base_config=copy.deepcopy(base_config),
                         params_to_plot=list(sim_config.params_to_plot), k_perturb=study.k_perturb,
                         ok=runner.okSim, failed=_failed(), total=total, elapsed_s=end - start,
                         sim_s=sims_done - start, longest_sim_s=max(run_times, default=0.0),
                         read_s=end - sims_done, stopped=stopped, sim_path=str(sim_path),
                         tolerances=_relative_tolerances(study, base_config))
    if study.sim_type == 'multiparam' and meas_res:
        RESULTS_DIR.mkdir(exist_ok=True)
        csv_path = RESULTS_DIR / f"{Path(sim_path).stem}_multiparam_{time.strftime('%Y%m%d_%H%M%S')}.csv"
        export_meas_csv(result, csv_path)
        result.meas_csv = str(csv_path)
    return result


def _store_traces(arrays: dict, npy_path) -> dict:
    """Write equally long 1D arrays as the rows of one .npy file and return them memory-mapped (read-only):
    they behave like normal arrays, but are only read from disk when used."""
    np.save(npy_path, np.array(list(arrays.values()), dtype=float))
    return dict(zip(arrays, np.load(npy_path, mmap_mode='r')))


def _collect_results(entry: dict, raw, log, traces: list[str], devices: list[int], npy_path):
    raw_data = RawRead(raw)
    saved = {t: np.asarray(raw_data.get_trace(t)) for t in traces}
    waveforms = {'time': np.asarray(raw_data.get_axis())}
    for i in devices:
        src = {name: [s.format(i=i) for s in srcs] for name, srcs in _DERIVED_SOURCES.items()}
        if all(s in saved for s in src['i_drain']):
            waveforms[f'i_drain_{i}'] = saved[src['i_drain'][0]]
        for name in ('v_gs', 'v_ds'):
            if all(s in saved for s in src[name]):
                pos, neg = (saved[s] for s in src[name])
                waveforms[f'{name}_{i}'] = pos - neg
        if all(s in saved for s in src['Tj']):
            waveforms[f'Tj_{i}'] = saved[src['Tj'][0]]
        if all(s in saved for s in src['p_loss']):
            v_s, i_s, v_g, i_g, v_d, i_d = (saved[s] for s in src['p_loss'])
            waveforms[f'p_loss_{i}'] = v_d * i_d + v_g * i_g - v_s * i_s
    stored = _store_traces({**{('traces', k): v for k, v in saved.items()},
                            **{('waveforms', k): v for k, v in waveforms.items()}}, npy_path)
    for group in ('traces', 'waveforms'):
        entry[group] = {name: arr for (g, name), arr in stored.items() if g == group}

    log_data = LTSpiceLogReader(log)
    # The reader also takes the 'Options: ...' line of the log for a measurement
    meas = {k: v for k, v in log_data.dataset.items()
            if not k.endswith(('_to', '_from', '_at')) and k.lower() != 'options'}
    entry['meas results'] = {k: v[0] if isinstance(v, list) and len(v) == 1 else v for k, v in meas.items()}


# ==================== Plotting ====================
# Each ResultPlotting function is described by a PlotSpec. Its arguments are read from the
# real function signature: data arguments (AUTO_ARGS) are filled from the StudyResult, and the
# rest are described as PlotArgs so the GUI can build an editor for them generically.
@dataclass
class PlotSpec:
    name: str        # ResultPlotting function name
    title: str
    func: object
    sim_types: tuple
    note: str = ''


@dataclass
class PlotArg:
    name: str
    kind: str        # 'multi' (pick several), 'choice' (pick one), 'bool', 'text'
    default: object
    choices: list = field(default_factory=list)
    help: str = ''


PLOTS = [
    PlotSpec('generate_sweep_plots', 'Measurements vs swept parameter', generate_sweep_plots, ('sweep',),
             "One figure per swept parameter. Empty explicit_wfms = all measurements."),
    PlotSpec('generate_sensitivity_heat_map', 'Normalized sensitivity heat map', generate_sensitivity_heat_map,
             ('perturbation',),
             "S = % change of the output per 1% change of the parameter; weight_by_tolerance shows S x tolerance. "
             "Strongest parameter on top. * = the + and - runs disagree (nonlinear), so treat S with care."),
    PlotSpec('generate_perturbation_barplots', '% variation bar plots', generate_perturbation_barplots,
             ('perturbation',), "One figure per perturbed run."),
    PlotSpec('generate_multiparam_heat_maps', 'Measurement heat maps over the 2-param grid',
             generate_multiparam_heat_maps, ('multiparam',),
             "One figure per measurement, one heat map per device. Empty explicit_wfms = all measurements."),
    PlotSpec('plot_wfm_2param', 'Waveforms over the 2-param grid (edge zoom)', plot_wfm_2param, ('multiparam',),
             "Colour = first param (colour bar), line width = second param. swap_axes exchanges them. "
             "Empty explicit_wfms = all."),
    PlotSpec('plot_wfm_2param_3d', '3D waterfall of waveforms over the 2-param grid', plot_wfm_2param_3d,
             ('multiparam',),
             "One figure per waveform. Colour = first param, depth = second param. swap_axes exchanges them; "
             "fill shades translucent ribbons under the curves."),
    PlotSpec('plot_wfm_from_all_runs', 'Waveforms of all runs (edge zoom)', plot_wfm_from_all_runs,
             ('sweep', 'perturbation'),
             "Overlays derived per-device waveforms, base run excluded. Empty explicit_wfms = all."),
]
AUTO_ARGS = ('meas_res', 'base_config', 'tolerances')
WAVEFORM_PLOTS = ('plot_wfm_from_all_runs', 'plot_wfm_2param', 'plot_wfm_2param_3d')  # take waveform names and int skip_branches


def _get_plot(plot_name: str) -> PlotSpec:
    return next(p for p in PLOTS if p.name == plot_name)


def available_plots(result: StudyResult) -> list[PlotSpec]:
    return [p for p in PLOTS if result.sim_type in p.sim_types]


def _meas_names(result: StudyResult) -> list[str]:
    """Measurement names without the device prefix, e.g. 'x1_e_on' -> 'e_on'."""
    return sorted({'_'.join(k.split('_')[1:]) for e in result.meas_res.values() for k in e['meas results']})


def _waveform_names(result: StudyResult) -> list[str]:
    return sorted({k.rsplit('_', 1)[0] for e in result.meas_res.values() for k in e['waveforms'] if k != 'time'})


def plot_args(result: StudyResult, plot_name: str) -> list[PlotArg]:
    """Editable arguments of a plot function, with defaults taken from the result."""
    spec = _get_plot(plot_name)
    args = []
    for name, param in inspect.signature(spec.func).parameters.items():
        if name in AUTO_ARGS:
            continue
        if name == 'params_to_plot':
            varied = [display_name(p) for p in result.params_to_plot]  # converted back in launch_plot
            args.append(PlotArg(name, 'multi', varied, varied, "Varied parameters to plot"))
        elif name == 'explicit_wfms' and spec.name in WAVEFORM_PLOTS:
            choices = _waveform_names(result)
            args.append(PlotArg(name, 'multi', [w for w in ('i_drain', 'v_gs') if w in choices], choices,
                                "Waveforms to plot (none = all)"))
        elif name == 'explicit_wfms':
            choices = _meas_names(result)
            # Heat maps of every measurement get crowded, so preselect the main ones
            default = ([m for m in ('e_on', 'e_off', 'cond_ratio') if m in choices]
                       if spec.name in ('generate_multiparam_heat_maps', 'generate_sensitivity_heat_map') else [])
            args.append(PlotArg(name, 'multi', default, choices, "Measurements to plot (none = all)"))
        elif name == 'skip_branches':
            args.append(PlotArg(name, 'multi', [], [str(i) for i in device_indices(result.base_config)],
                                "Devices to leave out"))
        elif name == 'edge':
            args.append(PlotArg(name, 'choice', 'rise', ['rise', 'fall', 'full'],
                                "Zoom on the turn-on or turn-off edge, or the full recording"))
        elif name == 'swap_axes':
            args.append(PlotArg(name, 'bool', False, help="Exchange the roles of the two swept parameters"))
        elif name == 'save_figs':
            args.append(PlotArg(name, 'bool', False, help="Save PNGs to plots/ instead of opening windows"))
        elif name == 'delta_to_base':
            args.append(PlotArg(name, 'bool', False, help="Show each value minus the base (nominal) run"))
        elif name == 'delta_percent':
            args.append(PlotArg(name, 'bool', False, help="Show the difference as % of the base run (base = 0%)"))
        elif name == 'fill':
            args.append(PlotArg(name, 'bool', param.default, help="Shade translucent ribbons under the curves"))
        elif name == 'k_perturb':
            args.append(PlotArg(name, 'text', str(result.k_perturb), help="± perturbation of the runs (p.u.)"))
        elif name == 'weight_by_tolerance':
            args.append(PlotArg(name, 'bool', param.default,
                                help="Show the expected % change at each parameter's tolerance, instead of S"))
        else:  # argument added to ResultPlotting later: plain text field
            default = '' if param.default is inspect.Parameter.empty else str(param.default)
            args.append(PlotArg(name, 'text', default))
    return args


def _convert_skip_branches(spec: PlotSpec, devices: list[str], result: StudyResult):
    if spec.name in WAVEFORM_PLOTS:
        return [int(i) for i in devices]  # matched against the waveform name's device suffix
    # The other functions match by substring on measurement keys ('x3_e_on'), so pass 'x3_'
    keys = [k for e in result.meas_res.values() for k in e['meas results']]
    prefix = keys[0][0] if keys else 'x'
    return [f'{prefix}{i}_' for i in devices]


def launch_plot(result: StudyResult, plot_name: str, values: dict):
    """Call a ResultPlotting function. values = {arg name: GUI value} for the args in plot_args().
    Shows the figure(s) through plt.show(), or saves them to plots/ when save_figs is set."""
    spec = _get_plot(plot_name)
    kwargs = {}
    for arg in plot_args(result, plot_name):
        value = values.get(arg.name, arg.default)
        if arg.name == 'skip_branches':
            value = _convert_skip_branches(spec, value, result)
        elif arg.name == 'params_to_plot':
            value = [config_key(p) for p in value]
        elif arg.name == 'edge':
            value = None if value == 'full' else value
        elif arg.kind == 'text':
            try:
                value = _parse_number(value)
            except (ValueError, TypeError):
                pass  # leave as text
        kwargs[arg.name] = value

    if 'params_to_plot' in kwargs and not kwargs['params_to_plot']:
        raise ValueError("Select at least one parameter in params_to_plot")

    meas_res = dict(result.meas_res)  # ResultPlotting pops the base run from the dict
    if spec.name == 'plot_wfm_from_all_runs':
        # Runs are labelled by their first changed param, so the base run is left out
        meas_res = {k: v for k, v in meas_res.items() if v['config_changes']}
    if spec.name in WAVEFORM_PLOTS:
        if not _waveform_names(result):
            raise ValueError(f"No waveforms were derived. Save the nodes they need, e.g. "
                             f"{', '.join(s.format(i=1) for s in ('V(G{i})', 'V(S{i})', 'V(D{i})') + HEMT_CELL_TRACES)} for device 1")
    for name in ('base_config', 'tolerances'):
        if name in inspect.signature(spec.func).parameters:
            kwargs[name] = getattr(result, name)
    with contextlib.chdir(REPO_ROOT):  # ResultPlotting saves into ./plots
        spec.func(meas_res=meas_res, **kwargs)
