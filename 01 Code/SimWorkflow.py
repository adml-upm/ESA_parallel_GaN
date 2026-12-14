"""Logic layer behind SimGUI.py.

Everything that is not widgets or flow control lives here: config files, .asc node
scanning, turning GUI text into a study definition, running the LTspice batch and
dispatching to ResultPlotting.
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


def scan_eng(value_str):
    if not isinstance(value_str, str):
        return float(value_str)
    multipliers = {
        'T': 1e12, 'G': 1e9, 'Meg': 1e6, 'k': 1e3,
        'm': 1e-3, 'u': 1e-6, 'n': 1e-9, 'p': 1e-12, 'f': 1e-15
    }
    match = re.match(r"^(-?[\d\.]+)\s*([a-zA-Z]*)", str(value_str).strip())
    if not match:
        return float(value_str)
    val, suffix = match.groups()
    return float(val) * multipliers.get(suffix, 1.0)


from SimConfiguration import LtSimConfiguration
from ResultPlotting import (
    generate_sweep_plots, generate_perturbation_barplots,
    generate_perturbation_heat_map, generate_multiparam_heat_maps,
    plot_wfm_from_all_runs, plot_wfm_2param, plot_wfm_2param_3d, friendly_name
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SIM_PATH = REPO_ROOT / "02 Simulations" / "02 ParallelGaN" / "ParGan_V5.asc"
CONFIG_DIR = Path(__file__).resolve().parent / "configs"
OUTPUT_DIR = REPO_ROOT / "temp"
RESULTS_DIR = REPO_ROOT / "results"
LIB_DIR = REPO_ROOT / "02 Simulations" / "00 ComonLibs"

SIM_TYPES = ('sweep', 'perturbation', 'multiparam')
PERTURB_MODES = ('rel', 'abs')
HALF_BRIDGE_BANK_SIZE = 8  # X1..X8 = High-Side, X9..X16 = Low-Side in ParGan_V5.asc
TOTAL_DRAWN_DEVICES = 16
PARALLEL_SIMS = max(1, (os.cpu_count() or 4) // 4)
SIM_TIMEOUT_S = 300

HEMT_CELL_TRACES = ()
DERIVED_WAVEFORMS = ('i_drain', 'v_gs', 'v_ds', 'Tj', 'p_loss')


def _read_asc_text(asc_path: Path) -> tuple[str, str]:
    """Read an .asc file in its native encoding (UTF-16LE or CP1252) without null bytes."""
    raw_bytes = asc_path.read_bytes()
    if raw_bytes.startswith((b'\xff\xfe', b'\xfe\xff')):
        return raw_bytes.decode('utf-16', errors='ignore'), 'utf-16'
    if b'\x00' in raw_bytes[:200]:
        return raw_bytes.decode('utf-16-le', errors='ignore'), 'utf-16-le'
    return raw_bytes.decode('cp1252', errors='ignore'), 'cp1252'


def paired_device_indices(n_devices: int) -> list[int]:
    """Return physical schematic indices in (HS, LS) pairs for n_devices slots."""
    indices = []
    n_pairs = n_devices // 2
    for pair_idx in range(1, n_pairs + 1):
        hs_idx = pair_idx
        ls_idx = HALF_BRIDGE_BANK_SIZE + pair_idx
        if hs_idx <= HALF_BRIDGE_BANK_SIZE:
            indices.append(hs_idx)
        if ls_idx <= TOTAL_DRAWN_DEVICES:
            indices.append(ls_idx)
    if n_devices % 2 == 1:
        extra_idx = n_pairs + 1
        if extra_idx <= HALF_BRIDGE_BANK_SIZE and extra_idx not in indices:
            indices.append(extra_idx)
    return indices[:n_devices]


def _inactive_device_indices(n_devices: int) -> set[int]:
    active = set(paired_device_indices(n_devices))
    return set(range(1, TOTAL_DRAWN_DEVICES + 1)) - active


def _branch_resistor_names(phys_idx: int) -> set[str]:
    if 1 <= phys_idx <= HALF_BRIDGE_BANK_SIZE:
        return {f"R{phys_idx}"}
    if HALF_BRIDGE_BANK_SIZE < phys_idx <= TOTAL_DRAWN_DEVICES:
        return {f"R{phys_idx + 4}"}
    return set()


def _split_device_param(key: str) -> tuple[str, int] | None:
    """Return (base_name, phys_idx) for '<base>_<idx>' or 'Tcase<idx>', else None."""
    base, sep, idx = key.rpartition('_')
    if sep and base and idx.isdigit() and 1 <= int(idx) <= TOTAL_DRAWN_DEVICES:
        return base, int(idx)
    m = re.fullmatch(r'(Tcase)(\d+)', key)
    if m and 1 <= int(m.group(2)) <= TOTAL_DRAWN_DEVICES:
        return m.group(1), int(m.group(2))
    return None


def _bind_hemt_block_params(block_lines: list[str], inst_name: str | None) -> list[str]:
    """Ensure X<idx> and per-device Tcase sources reference _{idx} or Tcase{idx}."""
    if not inst_name:
        return block_lines

    hemt_match = re.fullmatch(r"X(\d+)", inst_name)
    if hemt_match:
        idx = hemt_match.group(1)
        param_pattern = re.compile(
            r"\b(R_drain|L_drain|R_source|L_source|L_common_source|dVth)=\{\1(?:_\d+)?\}"
        )
        updated = []
        for line in block_lines:
            if line.startswith("SYMATTR SpiceLine"):
                line = param_pattern.sub(rf"\1={{\1_{idx}}}", line)
            updated.append(line)
        return updated

    tcase_src_match = re.fullmatch(r"[VEB]_?(?:Tc|Tcase|case)_?(\d+)", inst_name, re.IGNORECASE)
    if tcase_src_match:
        idx = tcase_src_match.group(1)
        tcase_val_pattern = re.compile(r"\{Tcase_?\d*\}", re.IGNORECASE)
        updated = []
        for line in block_lines:
            if line.startswith(("SYMATTR Value", "SYMATTR SpiceLine")):
                line = tcase_val_pattern.sub(f"{{Tcase{idx}}}", line)
            updated.append(line)
        return updated

    return block_lines


def _rewrite_directive_line(line: str, param_values: dict, applied_params: set[str]) -> str | None:
    """Strip .save directives and update/expand .param assignments cleanly on TEXT lines."""
    if not line.startswith("TEXT "):
        return line
    bang = line.find("!")
    if bang == -1:
        return line
    prefix = line[:bang + 1]
    body = line[bang + 1:]

    new_parts = []
    for part in body.split("\\n"):
        stripped = part.strip()
        if re.match(r"^\.save\b", stripped, re.IGNORECASE):
            continue
        param_match = re.match(r"^\.param\s+(.+)$", stripped, re.IGNORECASE)
        if param_match:
            assignments = list(re.finditer(r"([A-Za-z_]\w*)\s*=\s*(\{[^}]*\}|\S+)", param_match.group(1)))
            if assignments:
                for m in assignments:
                    p_name, p_val = m.group(1), m.group(2)
                    if p_name in param_values:
                        new_parts.append(f".param {p_name}={param_values[p_name]}")
                        applied_params.add(p_name)
                    else:
                        new_parts.append(f".param {p_name}={p_val}")
                continue
        new_parts.append(part)

    if not new_parts:
        return None
    return prefix + "\\n".join(new_parts)


def _prepare_asc_for_sim(asc_path: Path, n_devices: int, traces: list[str],
                         save_all: bool = False, param_values: dict | None = None):
    """Prune inactive devices, bind per-device HEMT params, apply .param overrides, and set .save traces."""
    if not asc_path.is_file():
        return
    inactive = _inactive_device_indices(n_devices)
    drop_inst_names = set()
    for idx in inactive:
        drop_inst_names.update({f"XG{idx}", f"X{idx}"})
        drop_inst_names.update(_branch_resistor_names(idx))

    overrides = {k: v for k, v in (param_values or {}).items() if k != 'N_devices'}
    applied_params = set()

    text, enc = _read_asc_text(asc_path)
    lines = text.splitlines()
    out_lines = []
    current_block = []

    def _flush_block():
        nonlocal current_block
        if not current_block:
            return
        inst_name = None
        for blk_line in current_block:
            if blk_line.startswith("SYMATTR InstName "):
                inst_name = blk_line.split("SYMATTR InstName ", 1)[1].strip()
                break
        if inst_name not in drop_inst_names:
            out_lines.extend(_bind_hemt_block_params(current_block, inst_name))
        current_block = []

    for line in lines:
        if line.startswith("SYMBOL "):
            _flush_block()
            current_block = [line]
        elif current_block:
            if line.startswith(("WINDOW ", "SYMATTR ")):
                current_block.append(line)
            else:
                _flush_block()
                cleaned = _rewrite_directive_line(line, overrides, applied_params)
                if cleaned is not None:
                    out_lines.append(cleaned)
        else:
            cleaned = _rewrite_directive_line(line, overrides, applied_params)
            if cleaned is not None:
                out_lines.append(cleaned)

    _flush_block()

    for k, v in overrides.items():
        if k not in applied_params:
            out_lines.append(f"TEXT 0 0 Left 2 !.param {k}={v}")

    clean_traces = [t.strip() for t in traces if t.strip() and t.strip().lower() != "time"]
    if clean_traces and (not save_all or any(':' in t for t in clean_traces)):
        out_lines.append(f"TEXT 0 0 Left 2 !.save {' '.join(clean_traces)}")

    asc_path.write_bytes(("\n".join(out_lines) + "\n").encode(enc))


def _tj_node(phys_idx: int) -> str:
    return f"V(Tj{phys_idx})"


def _get_derived_sources(phys_idx: int) -> dict:
    return {
        'i_drain': (f"I(X{phys_idx}:R_drain)", f"I(X{phys_idx}:L_drain)"),
        'v_gs': (f"V(G{phys_idx})", f"V(S{phys_idx})"),
        'v_ds': (f"V(D{phys_idx})", f"V(S{phys_idx})"),
        'Tj': (_tj_node(phys_idx),),
        'p_loss': (
            f"V(D{phys_idx})",
            f"Ix(X{phys_idx}:U1:drain)",
            f"V(G{phys_idx})",
            f"Ix(X{phys_idx}:U1:gate)",
            f"V(X{phys_idx}:hemt_s_noLs)",
            f"Ix(X{phys_idx}:U1:source)",
            f"V(S{phys_idx})",
            f"I(X{phys_idx}:R_drain)",
            f"I(X{phys_idx}:L_drain)",
            f"I(X{phys_idx}:L_common_source)",
            f"I(X{phys_idx}:L_source)",
            f"I(X{phys_idx}:R_source)",
            f"I(XG{phys_idx}:Lg_minusLcommonsrc)",
        ),
    }


def _first_present_array(saved: dict, candidates: tuple[str, ...]) -> np.ndarray | None:
    for key in candidates:
        if key in saved and len(saved[key]) > 0:
            return np.asarray(saved[key], dtype=float)
    return None


def _compute_device_p_loss(saved: dict, phys_idx: int) -> np.ndarray | None:
    """Compute electrical power loss V(D)*Ix(U1:drain) + V(G)*Ix(U1:gate) + V(hemt_s_noLs)*Ix(U1:source),
    falling back to equivalent primitive branch currents/nodes if LTspice omitted nested subcircuit traces."""
    vd = _first_present_array(saved, (f"V(D{phys_idx})",))
    idr = _first_present_array(
        saved,
        (f"Ix(X{phys_idx}:U1:drain)", f"I(X{phys_idx}:R_drain)", f"I(X{phys_idx}:L_drain)"),
    )
    if vd is None or idr is None:
        return None

    vg = _first_present_array(saved, (f"V(G{phys_idx})",))
    ig = _first_present_array(saved, (f"Ix(X{phys_idx}:U1:gate)", f"I(XG{phys_idx}:Lg_minusLcommonsrc)"))

    vs_int = _first_present_array(saved, (f"V(X{phys_idx}:hemt_s_noLs)", f"V(S{phys_idx})"))
    isrc = _first_present_array(saved, (f"Ix(X{phys_idx}:U1:source)",))
    sign_src = 1.0
    if isrc is None:
        isrc = _first_present_array(
            saved,
            (
                f"I(X{phys_idx}:L_common_source)",
                f"I(X{phys_idx}:L_source)",
                f"I(X{phys_idx}:R_source)",
                f"I(X{phys_idx}:R_drain)",
                f"I(X{phys_idx}:L_drain)",
            ),
        )
        sign_src = -1.0

    arrays = [a for a in (vd, idr, vg, ig, vs_int, isrc) if a is not None]
    n_pts = min(a.size for a in arrays)
    if n_pts == 0:
        return None

    p_loss = vd[:n_pts] * idr[:n_pts]
    if vg is not None and ig is not None:
        p_loss = p_loss + vg[:n_pts] * ig[:n_pts]
    if vs_int is not None and isrc is not None:
        p_loss = p_loss + vs_int[:n_pts] * (sign_src * isrc[:n_pts])
    return p_loss


def _populate_derived_for_entry(entry: dict, n_devices: int):
    """Derive waveforms (including electrical p_loss) and full-window average/energy loss metrics."""
    saved = entry.get('traces', {})
    waveforms = entry.setdefault('waveforms', {})
    meas_dict = entry.setdefault('meas results', {})
    axis = waveforms.get('time', [])
    if not axis:
        return

    raw_names = set(saved.keys()) | set(waveforms.keys())
    active_indices = _discover_raw_device_indices(raw_names, n_devices)
    trapz_fn = np.trapezoid if hasattr(np, 'trapezoid') else np.trapz
    t_arr = np.abs(np.asarray(axis, dtype=float))

    for phys_idx in active_indices:
        src = _get_derived_sources(phys_idx)
        if f'i_drain_{phys_idx}' not in waveforms:
            for id_trace in src['i_drain']:
                if id_trace in saved:
                    waveforms[f'i_drain_{phys_idx}'] = saved[id_trace]
                    break
        if f'v_gs_{phys_idx}' not in waveforms and all(s in saved for s in src['v_gs']):
            pos, neg = (saved[s] for s in src['v_gs'])
            waveforms[f'v_gs_{phys_idx}'] = [p - n for p, n in zip(pos, neg)]
        if f'v_ds_{phys_idx}' not in waveforms and all(s in saved for s in src['v_ds']):
            pos, neg = (saved[s] for s in src['v_ds'])
            waveforms[f'v_ds_{phys_idx}'] = [p - n for p, n in zip(pos, neg)]
        if f'Tj_{phys_idx}' not in waveforms and src['Tj'][0] in saved:
            waveforms[f'Tj_{phys_idx}'] = saved[src['Tj'][0]]

        p_arr = _compute_device_p_loss(saved, phys_idx)
        if p_arr is not None:
            waveforms[f'p_loss_{phys_idx}'] = p_arr.tolist()
        elif f'p_loss_{phys_idx}' in waveforms:
            p_arr = np.asarray(waveforms[f'p_loss_{phys_idx}'], dtype=float)

        if p_arr is not None:
            n_pts = min(t_arr.size, p_arr.size)
            if n_pts >= 2 and t_arr[n_pts - 1] > t_arr[0]:
                t_w = t_arr[:n_pts]
                p_w = p_arr[:n_pts]
                e_loss = float(trapz_fn(p_w, t_w))
                p_avg = e_loss / float(t_w[-1] - t_w[0])
                meas_dict[f'x{phys_idx}_p_loss_avg'] = p_avg
                meas_dict[f'x{phys_idx}_e_loss'] = e_loss


# ==================== Base configuration ====================
def _coerce_numeric(val: float):
    return int(val) if float(val).is_integer() else float(val)


def _normalize_per_device_tcase(cfg: dict) -> dict:
    """Normalize per-device case temperature keys to Tcase<idx> (matching ParGan_V5.asc)."""
    out = dict(cfg)
    n_devices = int(out.get('N_devices', 0))
    if n_devices <= 0:
        return out
    default_tcase = out.get('Tcase', 25)
    active_indices = paired_device_indices(n_devices)
    for phys_idx in active_indices:
        legacy_key = f'Tcase_{phys_idx}'
        canonical_key = f'Tcase{phys_idx}'
        if legacy_key in out and canonical_key not in out:
            out[canonical_key] = out[legacy_key]
        out.pop(legacy_key, None)
        out.setdefault(canonical_key, default_tcase)
    if active_indices:
        out['Tcase'] = out[f'Tcase{active_indices[0]}']
    return out


def extract_params_from_asc(asc_path=None) -> dict:
    """Parse all literal .param name=value statements (including multi-param lines) from an .asc file."""
    path = Path(asc_path) if asc_path else DEFAULT_SIM_PATH
    if not path.is_file():
        return {}
    text, _ = _read_asc_text(path)
    raw_text = text.replace('\\n', '\n')
    extracted = {}
    for line in raw_text.splitlines():
        cleaned = line.strip()
        if cleaned.startswith("TEXT "):
            bang = cleaned.find("!")
            if bang == -1:
                continue
            cleaned = cleaned[bang + 1:].strip()
        match = re.match(r"^\.param\s+(.+)$", cleaned, re.IGNORECASE)
        if not match:
            continue
        for assign in re.finditer(r"([A-Za-z_]\w*)\s*=\s*(\{[^}]*\}|\S+)", match.group(1)):
            name, expr = assign.group(1), assign.group(2).strip()
            if expr.startswith("{") or expr.startswith('"'):
                continue
            try:
                extracted[name] = _coerce_numeric(_parse_number(expr))
            except (ValueError, TypeError):
                continue
    return extracted


def generate_json_from_asc(asc_path=None, n_devices: int = 2, out_path=None) -> tuple[dict, Path]:
    """Build a clean parameter dictionary from an .asc schematic and write it to JSON."""
    path = Path(asc_path) if asc_path else DEFAULT_SIM_PATH
    all_params = extract_params_from_asc(path)
    active_indices = set(paired_device_indices(n_devices))
    default_tcase = all_params.get('Tcase', 25)

    cfg = {'N_devices': int(n_devices)}
    per_device_items = {}

    for key, val in all_params.items():
        if key in ('N_devices', 'Tcase'):
            continue
        split_dev = _split_device_param(key)
        if split_dev is not None:
            _, phys_idx = split_dev
            if phys_idx in active_indices:
                per_device_items.setdefault(phys_idx, {})[key] = val
        else:
            cfg[key] = val

    if not all_params:
        cfg.update({
            'V_DC': 48,
            'Iout': 20,
            'dutyCycle': 0.5,
            'freq': 100000,
            'tdead': 4e-8,
            'R_Driver_PD': 0.51,
            'propDelay': 2.9e-8,
            'V_IN_Driver': 4.75,
        })
        for phys_idx in paired_device_indices(n_devices):
            per_device_items[phys_idx] = {
                f'Tcase{phys_idx}': default_tcase,
                f'R_drain_{phys_idx}': 0.1,
                f'L_drain_{phys_idx}': 1e-9,
                f'R_source_{phys_idx}': 0.001,
                f'L_source_{phys_idx}': 1e-9,
                f'L_common_source_{phys_idx}': 2e-10,
                f'Lg_uncommon_{phys_idx}': 5e-10,
                f'R_g_{phys_idx}': 3,
                f'R_pcb_branch_{phys_idx}': 0.01,
                f'dVth_{phys_idx}': 0,
            }

    for phys_idx in paired_device_indices(n_devices):
        dev_dict = per_device_items.setdefault(phys_idx, {})
        dev_dict.setdefault(f'Tcase{phys_idx}', default_tcase)
        cfg.update(dev_dict)

    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    json_path = Path(out_path) if out_path else (CONFIG_DIR / f"{path.stem}_{n_devices}dev.json")
    save_base_config(cfg, json_path)
    return cfg, json_path


def build_default_base_config(n_devices: int = 2, asc_path=None) -> dict:
    """Generate and persist the base config JSON directly from ParGan_V5.asc."""
    cfg, _ = generate_json_from_asc(asc_path=asc_path or DEFAULT_SIM_PATH, n_devices=n_devices)
    return cfg


def load_base_config(path) -> dict:
    with open(path, 'r', encoding='utf-8') as f:
        return _normalize_per_device_tcase(json.load(f))


def save_base_config(cfg: dict, path):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(cfg, f, indent=2)


def split_config_keys(cfg: dict):
    """Group keys for display.
    returns: (global_keys, per_device, n_devices) with per_device = {base_name: {phys_idx: key}}"""
    n_devices = int(cfg.get('N_devices', 0))
    active_indices = set(paired_device_indices(n_devices))
    global_keys, per_device = [], {}
    for key in cfg:
        if key == 'Tcase' and any(f'Tcase{idx}' in cfg for idx in active_indices):
            continue
        split_dev = _split_device_param(key)
        if split_dev is not None and split_dev[1] in active_indices:
            base, phys_idx = split_dev
            per_device.setdefault(base, {})[phys_idx] = key
        else:
            global_keys.append(key)
    return global_keys, per_device, n_devices


def variable_params(cfg: dict) -> list[str]:
    """Config keys that can be swept/perturbed (numeric, excluding N_devices)."""
    n_devices = int(cfg.get('N_devices', 0))
    has_per_dev_tcase = any(f'Tcase{idx}' in cfg for idx in paired_device_indices(n_devices))
    return [
        k for k, v in cfg.items()
        if isinstance(v, (int, float))
        and k != 'N_devices'
        and not (k == 'Tcase' and has_per_dev_tcase)
    ]


_FRIENDLY_TO_SPICE = LtSimConfiguration().epc_model_param_mapping
_SPICE_TO_FRIENDLY = {v: k for k, v in _FRIENDLY_TO_SPICE.items()}


def display_name(key: str) -> str:
    return _SPICE_TO_FRIENDLY.get(key) or friendly_name(key)


PARAM_UNITS = {
    'V_DC': 'V', 'Vin': 'V', 'Iout': 'A', 'Tcase': '°C',
    'dutyCycle': 'p.u.', 'freq': 'Hz', 'tdead': 's', 'propDelay': 's',
    'V_IN_Driver': 'V', 'R_Driver_PD': 'Ω',
    'R_drain': 'Ω', 'L_drain': 'H', 'R_source': 'Ω', 'L_source': 'H',
    'L_common_source': 'H', 'Lg_uncommon': 'H', 'R_g': 'Ω', 'R_pcb_branch': 'Ω',
    'dVth': 'V',
}


def param_unit(key: str) -> str:
    return (
        PARAM_UNITS.get(key)
        or PARAM_UNITS.get(re.sub(r'_\d+$', '', key))
        or PARAM_UNITS.get(re.sub(r'\d+$', '', key), '')
    )


def config_key(name: str) -> str:
    base, _, idx = name.rpartition('_')
    if base in _FRIENDLY_TO_SPICE and idx.isdigit():
        return f'{_FRIENDLY_TO_SPICE[base]}_{idx}'
    return name


def _parse_number(text: str) -> float:
    text = text.strip()
    try:
        return float(text)
    except ValueError:
        return float(scan_eng(text))


def parse_config_values(raw_values: dict, template: dict) -> dict:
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
    if not 1 <= n <= TOTAL_DRAWN_DEVICES:
        raise ValueError(f"N_devices must be between 1 and {TOTAL_DRAWN_DEVICES}")


# ==================== .asc viewing and node scan ====================
def open_in_ltspice(asc_path):
    path = Path(asc_path)
    if not path.is_file():
        raise ValueError(f"Schematic not found: {path}")
    if LTspice.spice_exe:
        subprocess.Popen([*LTspice.spice_exe, str(path)], cwd=path.parent)
    else:
        os.startfile(path)


def scan_asc_nodes(asc_path, n_devices: int) -> list[str]:
    text, _ = _read_asc_text(Path(asc_path))
    nets = {m.group(1) for m in re.finditer(r'^FLAG\s+\S+\s+\S+\s+(\S+)', text, re.MULTILINE)}
    traces = [f'V({net})' for net in nets if net != '0']
    for phys_idx in paired_device_indices(n_devices):
        for net in (f"D{phys_idx}", f"G{phys_idx}", f"S{phys_idx}"):
            tr = f"V({net})"
            if tr not in traces:
                traces.append(tr)
        for srcs in _get_derived_sources(phys_idx).values():
            for s in srcs:
                if s not in traces:
                    traces.append(s)
    return sorted(traces)


def default_saved_traces(n_devices: int) -> list[str]:
    traces = []
    for phys_idx in paired_device_indices(n_devices):
        for net in (f"D{phys_idx}", f"G{phys_idx}", f"S{phys_idx}"):
            tr = f"V({net})"
            if tr not in traces:
                traces.append(tr)
        for srcs in _get_derived_sources(phys_idx).values():
            for s in srcs:
                if s not in traces:
                    traces.append(s)
    return traces


# ==================== Study definition ====================
@dataclass
class Study:
    sim_type: str
    sweeps: list = field(default_factory=list)
    perturbations: list = field(default_factory=list)
    k_perturb: float = 0.1


def build_study(sim_type: str, rows: list[dict], k_perturb_text: str = '0.1') -> Study:
    if sim_type not in SIM_TYPES:
        raise ValueError(f"Unknown simulation type '{sim_type}'")
    rows = [r for r in rows if r.get('param')]
    if not rows:
        raise ValueError("Select at least one parameter to vary")
    if len({r['param'] for r in rows}) != len(rows):
        raise ValueError("Each parameter can only be selected once")
    if sim_type == 'multiparam' and len(rows) != 2:
        raise ValueError("2-param study needs exactly two parameters")

    study = Study(sim_type=sim_type, k_perturb=_parse_number(k_perturb_text))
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
    sim_s: float = 0.0
    longest_sim_s: float = 0.0
    read_s: float = 0.0
    stopped: bool = False
    sim_path: str = ''
    meas_csv: str = ''


def export_meas_csv(result: StudyResult, path):
    params = list(result.params_to_plot)
    meas_keys = sorted({k for entry in result.meas_res.values() for k in entry['meas results']})
    param_headers = [f"{display_name(p)} [{param_unit(p)}]" if param_unit(p) else display_name(p) for p in params]
    with open(path, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(['run'] + param_headers + meas_keys)
        for run_name, entry in result.meas_res.items():
            values = [entry['config_changes'].get(p, result.base_config[p]) for p in params]
            writer.writerow([run_name] + values + [entry['meas results'].get(k, '') for k in meas_keys])


def save_result(result: StudyResult, path):
    with open(path, 'wb') as f:
        pickle.dump(dataclasses.asdict(result), f)


def load_result(path) -> StudyResult:
    with open(path, 'rb') as f:
        data = pickle.load(f)
    known = {f.name for f in dataclasses.fields(StudyResult)}
    result = StudyResult(**{k: v for k, v in data.items() if k in known})
    n_devices = int(result.base_config.get('N_devices', 0))
    for entry in result.meas_res.values():
        _populate_derived_for_entry(entry, n_devices)
    return result


def _configure(sim_config: LtSimConfiguration, study: Study):
    sim_config.default_k_perturb = study.k_perturb
    for param, start, stop, points, log_space in study.sweeps:
        sim_config.add_param_sweep_with_range(param, [start, stop], m_points=points, log_space=log_space)
    for param, amount, mode in study.perturbations:
        if mode == 'rel':
            sim_config.add_param_perturbation(param, perturb_rel=amount)
        else:
            sim_config.add_param_perturbation(param, perturb_abs=amount)


def run_study(sim_path, base_config: dict, traces: list[str], study: Study,
              on_progress=None, stop_event: threading.Event | None = None) -> StudyResult:
    sim_dir = str(Path(sim_path).resolve().parent)
    extra_paths = [p for p in (str(LIB_DIR), sim_dir) if p not in AscEditor.custom_lib_paths]
    if extra_paths:
        AscEditor.set_custom_library_paths(*AscEditor.custom_lib_paths, *extra_paths)
    with contextlib.chdir(REPO_ROOT):
        return _run_study(sim_path, base_config, traces, study, on_progress, stop_event)


def _run_study(sim_path, base_config, traces, study, on_progress, stop_event) -> StudyResult:
    normalized_base = _normalize_per_device_tcase(base_config)
    validate_base_config(normalized_base)
    if not traces:
        raise ValueError("Select at least one node to save")
    start = time.time()
    OUTPUT_DIR.mkdir(exist_ok=True)
    staging_dir = OUTPUT_DIR / "_staged"
    staging_dir.mkdir(parents=True, exist_ok=True)

    valid_asc_params = set(extract_params_from_asc(sim_path).keys())

    def _is_known_param(key: str) -> bool:
        return (key == 'N_devices'
                or not valid_asc_params
                or key in valid_asc_params
                or bool(re.fullmatch(r'Tcase\d+', key)))

    clean_base = {k: v for k, v in normalized_base.items() if _is_known_param(k)}

    sim_config = LtSimConfiguration(sim_output_folder=str(OUTPUT_DIR))
    sim_config.N_devices = int(clean_base['N_devices'])
    sim_config.TOTAL_DRAWN_DEVICES = TOTAL_DRAWN_DEVICES
    sim_config.base_cnfg_dict = copy.deepcopy(clean_base)
    _configure(sim_config, study)
    configs = list(sim_config.yield_cnfgs_sequentially(iter_type=study.sim_type))
    total = len(configs)

    required_derived = [
        s
        for idx in paired_device_indices(sim_config.N_devices)
        for srcs in _get_derived_sources(idx).values()
        for s in srcs
    ]
    effective_traces = list(dict.fromkeys([*traces, *required_derived]))
    all_scanned = set(scan_asc_nodes(sim_path, sim_config.N_devices))
    save_all = len(traces) >= len(all_scanned)

    def _report():
        if on_progress:
            on_progress(runner.okSim + runner.failSim, runner.failSim, total)

    netlist = AscEditor(str(sim_path))
    runner = SimRunner(output_folder=str(OUTPUT_DIR), simulator=None,
                       parallel_sims=PARALLEL_SIMS, timeout=SIM_TIMEOUT_S)
    meas_res = {}
    _report()
    stopped = False
    for sim_index, (cfg, changed_params) in enumerate(configs, start=1):
        if stop_event is not None and stop_event.is_set():
            stopped = True
            total = len(meas_res)
            break
        filtered_cfg = {k: v for k, v in cfg.items() if _is_known_param(k)}
        if 'Tcase' in filtered_cfg:
            active_indices = paired_device_indices(sim_config.N_devices)
            if active_indices and f'Tcase{active_indices[0]}' in filtered_cfg:
                filtered_cfg['Tcase'] = filtered_cfg[f'Tcase{active_indices[0]}']
        sim_config.prepare_netlist_for_sim(new_cnfg=filtered_cfg, netlist=netlist, sim_index=sim_index)
        run_name = f"{Path(sim_path).stem}_sim_{sim_index}"
        staged_asc = staging_dir / f"{run_name}.asc"
        netlist.save_netlist(str(staged_asc))
        _prepare_asc_for_sim(
            staged_asc,
            sim_config.N_devices,
            effective_traces,
            save_all=save_all,
            param_values=filtered_cfg,
        )
        runner.run(str(staged_asc), run_filename=f"{run_name}.asc")
        meas_res[run_name] = {'config_changes': changed_params}
        _report()

    while runner.active_threads() > 0:
        time.sleep(0.25)
        runner.update_completed()
        _report()
    runner.wait_completion()
    _report()
    sims_done = time.time()

    for staged_file in staging_dir.glob("*"):
        with contextlib.suppress(OSError):
            staged_file.unlink()

    collected_pairs = []
    for raw, log in runner:
        if raw is not None or log is not None:
            collected_pairs.append((Path(raw) if raw else None, Path(log) if log else None))

    if not collected_pairs:
        for run_name in meas_res:
            cand_raw = OUTPUT_DIR / f"{run_name}.raw"
            cand_log = OUTPUT_DIR / f"{run_name}.log"
            if cand_raw.is_file() or cand_log.is_file():
                collected_pairs.append((cand_raw if cand_raw.is_file() else None,
                                        cand_log if cand_log.is_file() else None))

    for raw_path, log_path in collected_pairs:
        ref_path = log_path or raw_path
        if ref_path is None:
            continue
        stem = ref_path.stem if ref_path.stem in meas_res else re.sub(r'_\d+$', '', ref_path.stem)
        if stem not in meas_res:
            continue
        actual_raw = raw_path if (raw_path and raw_path.is_file()) else (OUTPUT_DIR / f"{ref_path.stem}.raw")
        actual_log = log_path if (log_path and log_path.is_file()) else (OUTPUT_DIR / f"{ref_path.stem}.log")
        _collect_results(meas_res[stem], actual_raw, actual_log, effective_traces, sim_config.N_devices)

    meas_res = {k: v for k, v in meas_res.items() if 'meas results' in v}

    run_times = [t.stop_time - t.start_time for t in runner.completed_tasks
                 if t.start_time is not None and t.stop_time is not None]
    end = time.time()
    result = StudyResult(
        sim_type=study.sim_type, meas_res=meas_res, base_config=copy.deepcopy(clean_base),
        params_to_plot=list(sim_config.params_to_plot), k_perturb=study.k_perturb,
        ok=runner.okSim, failed=runner.failSim, total=total, elapsed_s=end - start,
        sim_s=sims_done - start, longest_sim_s=max(run_times, default=0.0),
        read_s=end - sims_done, stopped=stopped, sim_path=str(sim_path)
    )
    if study.sim_type == 'multiparam' and meas_res:
        RESULTS_DIR.mkdir(exist_ok=True)
        csv_path = RESULTS_DIR / f"{Path(sim_path).stem}_multiparam_{time.strftime('%Y%m%d_%H%M%S')}.csv"
        export_meas_csv(result, csv_path)
        result.meas_csv = str(csv_path)
    return result


def _read_ltspice_raw_fallback(raw_path: Path) -> tuple[list[float], dict[str, list[float]]]:
    """Direct LTspice .raw binary/ASCII parser for LTspice 24/26 UTF-16LE and ASCII headers."""
    raw_bytes = raw_path.read_bytes()
    is_utf16 = raw_bytes.startswith((b'\xff\xfe', b'\xfe\xff')) or (b'\x00' in raw_bytes[:120])

    if is_utf16:
        for marker in (b'B\x00i\x00n\x00a\x00r\x00y\x00:\x00\r\x00\n\x00',
                       b'B\x00i\x00n\x00a\x00r\x00y\x00:\x00\n\x00'):
            pos = raw_bytes.find(marker)
            if pos != -1:
                header_text = raw_bytes[:pos].decode('utf-16-le', errors='ignore')
                data_start = pos + len(marker)
                is_binary = True
                break
        else:
            marker = b'V\x00a\x00l\x00u\x00e\x00s\x00:\x00'
            pos = raw_bytes.find(marker)
            if pos == -1:
                raise ValueError("Unsupported UTF-16 .raw header")
            header_text = raw_bytes[:pos].decode('utf-16-le', errors='ignore')
            data_start = pos + len(marker)
            is_binary = False
    else:
        for marker in (b'Binary:\r\n', b'Binary:\n'):
            pos = raw_bytes.find(marker)
            if pos != -1:
                header_text = raw_bytes[:pos].decode('latin-1', errors='ignore')
                data_start = pos + len(marker)
                is_binary = True
                break
        else:
            pos = raw_bytes.find(b'Values:')
            if pos == -1:
                raise ValueError("Unsupported ASCII .raw header")
            header_text = raw_bytes[:pos].decode('latin-1', errors='ignore')
            data_start = pos + len(b'Values:')
            is_binary = False

    n_vars = 0
    n_points = 0
    flags = ''
    offset = 0.0
    var_names = []
    in_vars = False

    for line in header_text.splitlines():
        s = line.strip()
        if not s:
            continue
        low = s.lower()
        if low.startswith('flags:'):
            flags = low
            in_vars = False
        elif low.startswith('no. variables:'):
            n_vars = int(s.split(':', 1)[1].strip())
            in_vars = False
        elif low.startswith('no. points:'):
            n_points = int(s.split(':', 1)[1].strip())
            in_vars = False
        elif low.startswith('offset:'):
            offset = float(s.split(':', 1)[1].strip())
            in_vars = False
        elif low.startswith('variables:'):
            in_vars = True
        elif in_vars:
            parts = s.split()
            if len(parts) >= 2 and parts[0].isdigit():
                var_names.append(parts[1])

    if n_vars == 0 or n_points == 0 or len(var_names) < n_vars:
        raise ValueError(f"Incomplete .raw metadata (vars={n_vars}, points={n_points})")

    if is_binary:
        payload_bytes = len(raw_bytes) - data_start
        if 'double' in flags or payload_bytes == n_points * n_vars * 8:
            var_dtype = '<f8'
        else:
            var_dtype = '<f4'
        fields = [('v0', '<f8')] + [(f'v{i}', var_dtype) for i in range(1, n_vars)]
        rec_dtype = np.dtype(fields)
        arr = np.frombuffer(raw_bytes, dtype=rec_dtype, offset=data_start, count=n_points)
        axis = (np.abs(arr['v0']) + offset).tolist()
        traces_map = {var_names[i]: arr[f'v{i}'].astype(np.float64).tolist() for i in range(1, n_vars)}
        traces_map[var_names[0]] = axis
        return axis, traces_map

    vals_text = raw_bytes[data_start:].decode('utf-16-le' if is_utf16 else 'latin-1', errors='ignore')
    tokens = vals_text.split()
    cols = [[] for _ in range(n_vars)]
    idx = 0
    for _ in range(n_points):
        if idx >= len(tokens):
            break
        idx += 1
        for v_i in range(n_vars):
            if idx < len(tokens):
                cols[v_i].append(float(tokens[idx].split(',')[0]))
                idx += 1
    axis = [abs(t) + offset for t in cols[0]]
    traces_map = {var_names[i]: cols[i] for i in range(n_vars)}
    return axis, traces_map


def _load_raw_traces(raw_path: Path) -> tuple[list[float], dict[str, list[float]]]:
    """Load time axis and all available traces from a .raw file via PyLTSpice or native fallback."""
    try:
        raw_data = RawRead(str(raw_path))
        axis = [abs(float(x)) for x in raw_data.get_axis()]
        if axis:
            traces_map = {}
            for name in raw_data.get_trace_names():
                try:
                    traces_map[name] = [float(x) for x in raw_data.get_trace(name)]
                except Exception:
                    continue
            if traces_map:
                return axis, traces_map
    except Exception:
        pass
    return _read_ltspice_raw_fallback(raw_path)


def _discover_raw_device_indices(raw_names: set[str], n_devices: int) -> list[int]:
    """Return sorted device indices present in the .raw file, falling back to paired indices."""
    found = set()
    dev_re = re.compile(
        r'^(?:V\([DGS](\d+)\)|I\(X(\d+):|Ix\(X(\d+):|(?:i_drain|v_gs|v_ds|Tj|p_loss)_(\d+))',
        re.IGNORECASE,
    )
    for name in raw_names:
        m = dev_re.match(name.strip())
        if m:
            idx_str = m.group(1) or m.group(2) or m.group(3) or m.group(4)
            found.add(int(idx_str))
    if found:
        return sorted(found)
    return paired_device_indices(n_devices)


def _collect_results(entry: dict, raw_path: Path, log_path: Path, traces: list[str], n_devices: int):
    if not raw_path.is_file() or raw_path.stat().st_size == 0:
        return

    axis, all_raw_traces = _load_raw_traces(raw_path)
    if not axis:
        return

    available_raw = set(all_raw_traces.keys())
    raw_lookup = {name.lower(): name for name in available_raw}

    active_indices = _discover_raw_device_indices(available_raw, n_devices)
    wanted = set(traces)
    for phys_idx in active_indices:
        for srcs in _get_derived_sources(phys_idx).values():
            wanted.update(srcs)

    saved = {}
    for t in wanted:
        matched_name = t if t in available_raw else raw_lookup.get(t.lower())
        if matched_name is not None:
            saved[t] = all_raw_traces[matched_name]

    entry['traces'] = saved
    entry['waveforms'] = {'time': axis}

    meas_dict = {}
    if log_path.is_file():
        with contextlib.suppress(Exception):
            log_data = LTSpiceLogReader(str(log_path))
            meas = {k: v for k, v in log_data.dataset.items() if not k.endswith(('_to', '_from', '_at'))}
            meas_dict = {k: v[0] if isinstance(v, list) and len(v) == 1 else v for k, v in meas.items()}
    entry['meas results'] = meas_dict
    _populate_derived_for_entry(entry, n_devices)


# ==================== Plotting ====================
@dataclass
class PlotSpec:
    name: str
    title: str
    func: object
    sim_types: tuple
    note: str = ''


@dataclass
class PlotArg:
    name: str
    kind: str
    default: object
    choices: list = field(default_factory=list)
    help: str = ''


PLOTS = [
    PlotSpec('generate_sweep_plots', 'Measurements vs swept parameter', generate_sweep_plots, ('sweep',),
             "One figure per swept parameter. Empty explicit_wfms = all measurements."),
    PlotSpec('generate_perturbation_heat_map', 'Sensitivity heat map', generate_perturbation_heat_map,
             ('perturbation',), "Only for HEMT model params."),
    PlotSpec('generate_perturbation_barplots', '% variation bar plots', generate_perturbation_barplots,
             ('perturbation',), "One figure per perturbed run."),
    PlotSpec('generate_multiparam_heat_maps', 'Measurement heat maps over the 2-param grid',
             generate_multiparam_heat_maps, ('multiparam',),
             "One figure per measurement, one heat map per device. Empty explicit_wfms = all measurements."),
    PlotSpec('plot_wfm_2param', 'Waveforms over the 2-param grid (edge zoom)', plot_wfm_2param, ('multiparam',),
             "Colour = first param, line width = second param."),
    PlotSpec('plot_wfm_2param_3d', '3D waterfall of waveforms over the 2-param grid', plot_wfm_2param_3d,
             ('multiparam',), "One figure per waveform."),
    PlotSpec('plot_wfm_from_all_runs', 'Waveforms of all runs (full / edge zoom)', plot_wfm_from_all_runs,
             ('sweep', 'perturbation'), "Overlays derived per-device waveforms."),
]
AUTO_ARGS = ('meas_res', 'base_config')
WAVEFORM_PLOTS = ('plot_wfm_from_all_runs', 'plot_wfm_2param', 'plot_wfm_2param_3d')


def _get_plot(plot_name: str) -> PlotSpec:
    return next(p for p in PLOTS if p.name == plot_name)


def available_plots(result: StudyResult) -> list[PlotSpec]:
    return [p for p in PLOTS if result.sim_type in p.sim_types]


def _meas_names(result: StudyResult) -> list[str]:
    return sorted({'_'.join(k.split('_')[1:]) for e in result.meas_res.values() for k in e['meas results']})


def _waveform_names(result: StudyResult) -> list[str]:
    return sorted({k.rsplit('_', 1)[0] for e in result.meas_res.values() for k in e['waveforms'] if k != 'time'})


def _active_plot_devices(result: StudyResult) -> list[str]:
    found = sorted({
        k.rsplit('_', 1)[1]
        for e in result.meas_res.values()
        for k in e.get('waveforms', {})
        if k != 'time' and '_' in k and k.rsplit('_', 1)[1].isdigit()
    }, key=int)
    if found:
        return found
    n_devices = int(result.base_config['N_devices'])
    return [str(i) for i in paired_device_indices(n_devices)]


def plot_args(result: StudyResult, plot_name: str) -> list[PlotArg]:
    n_devices = int(result.base_config.get('N_devices', 0))
    for entry in result.meas_res.values():
        _populate_derived_for_entry(entry, n_devices)

    spec = _get_plot(plot_name)
    active_indices = _active_plot_devices(result)
    args = []
    for name, param in inspect.signature(spec.func).parameters.items():
        if name in AUTO_ARGS:
            continue
        if name == 'params_to_plot':
            varied = [display_name(p) for p in result.params_to_plot]
            args.append(PlotArg(name, 'multi', varied, varied, "Varied parameters to plot"))
        elif name == 'explicit_wfms' and spec.name in WAVEFORM_PLOTS:
            choices = _waveform_names(result)
            args.append(PlotArg(name, 'multi', [w for w in ('i_drain', 'v_gs') if w in choices], choices,
                                "Waveforms to plot (none = all)"))
        elif name == 'explicit_wfms':
            choices = _meas_names(result)
            default = ([m for m in ('e_on', 'e_off', 'cond_ratio') if m in choices]
                       if spec.name == 'generate_multiparam_heat_maps' else [])
            args.append(PlotArg(name, 'multi', default, choices, "Measurements to plot (none = all)"))
        elif name == 'skip_branches':
            args.append(PlotArg(name, 'multi', [], active_indices,
                                "Devices to leave out"))
        elif name == 'edge':
            args.append(PlotArg(name, 'choice', 'full', ['full', 'rise', 'fall'],
                                "Full simulation or 100 ns zoom on turn-on / turn-off edge"))
        elif name == 'swap_axes':
            args.append(PlotArg(name, 'bool', False, help="Exchange the roles of the two swept parameters"))
        elif name == 'save_figs':
            args.append(PlotArg(name, 'bool', False, help="Save PNGs to plots/ instead of opening windows"))
        elif name == 'fill':
            args.append(PlotArg(name, 'bool', param.default, help="Shade translucent ribbons under the curves"))
        elif name == 'k_perturb':
            args.append(PlotArg(name, 'text', str(result.k_perturb), help="Perturbation shown in the title (p.u.)"))
        else:
            default = '' if param.default is inspect.Parameter.empty else str(param.default)
            args.append(PlotArg(name, 'text', default))
    return args


def _convert_skip_branches(spec: PlotSpec, devices: list[str], result: StudyResult):
    if spec.name in WAVEFORM_PLOTS:
        return [int(i) for i in devices]
    keys = [k for e in result.meas_res.values() for k in e['meas results']]
    prefix = keys[0][0] if keys else 'x'
    return [f'{prefix}{i}_' for i in devices]


def launch_plot(result: StudyResult, plot_name: str, values: dict):
    spec = _get_plot(plot_name)
    kwargs = {}
    for arg in plot_args(result, plot_name):
        value = values.get(arg.name, arg.default)
        if arg.name == 'skip_branches':
            value = _convert_skip_branches(spec, value, result)
        elif arg.name == 'params_to_plot':
            value = [config_key(p) for p in value]
        elif arg.name == 'edge' and value == 'full':
            value = None
        elif arg.kind == 'text':
            try:
                value = _parse_number(value)
            except (ValueError, TypeError):
                pass
        kwargs[arg.name] = value

    if 'params_to_plot' in kwargs and not kwargs['params_to_plot']:
        raise ValueError("Select at least one parameter in params_to_plot")

    meas_res = copy.deepcopy(result.meas_res)
    if spec.name == 'plot_wfm_from_all_runs':
        swept_only = {k: v for k, v in meas_res.items() if v['config_changes']}
        if swept_only:
            meas_res = swept_only
    if spec.name in WAVEFORM_PLOTS:
        if not _waveform_names(result):
            raise ValueError("No waveforms were derived. Check that saved traces match your schematic nodes.")
    if 'base_config' in inspect.signature(spec.func).parameters:
        kwargs['base_config'] = result.base_config
    with contextlib.chdir(REPO_ROOT):
        spec.func(meas_res=meas_res, **kwargs)