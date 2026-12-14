import colorsys
import math
import os
import re
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
import seaborn as sns
from SimConfiguration import LtSimConfiguration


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


def format_eng(v):
    try:
        v = float(v)
    except (ValueError, TypeError):
        return str(v)
    if v == 0:
        return "0"
    mag = math.floor(math.log10(abs(v)))
    mag = mag - (mag % 3)
    suffixes = {12: 'T', 9: 'G', 6: 'Meg', 3: 'k', 0: '', -3: 'm', -6: 'u', -9: 'n', -12: 'p', -15: 'f'}
    if mag in suffixes:
        return f"{v / (10**mag):g}{suffixes[mag]}"
    return f"{v:g}"


def _display_figure(fig=None):
    """Force TkAgg/interactive backends to render the figure immediately instead of showing a blank window."""
    target = fig or plt.gcf()
    try:
        target.canvas.draw()
        target.canvas.flush_events()
    except Exception:
        pass
    plt.show(block=False)


labeltexts = {
    'i': 'Current [A]',
    'v': 'Voltage [V]',
    'v_lv': 'Low Voltage [V]',
    't': 'Temperature [C]',
    'p': 'Power Loss [W]',
}

_EPC_SPICE_TO_FRIENDLY = LtSimConfiguration().inverse_epc_model_param_mapping


def friendly_name(param):
    """'k2_1' -> 'Vgs_th_1'. Parameters that are not HEMT model params are returned unchanged."""
    base, _, idx = param.rpartition('_')
    if base in _EPC_SPICE_TO_FRIENDLY and idx.isdigit():
        return f'{_EPC_SPICE_TO_FRIENDLY[base]}_{idx}'
    return param


def short_eng(value):
    """Engineering notation rounded to 3 significant digits, for tick and legend labels."""
    return format_eng(float(f'{value:.3g}'))


def detect_spacing(values, tol=1e-12):
    arr = np.array(values, dtype=float)
    if arr.size < 2:
        return "linear"
    diffs = np.diff(arr)
    if np.allclose(diffs, diffs[0], rtol=tol, atol=tol):
        return "linear"
    if np.all(arr > 0):
        ratios = arr[1:] / arr[:-1]
        if np.allclose(ratios, ratios[0], rtol=tol, atol=tol):
            return "log"
    return "linear"


def generate_sweep_plots(params_to_plot, meas_res, explicit_wfms=[], skip_branches=None, save_figs=True):
    meas_res.pop(sorted(meas_res.keys())[0], None)

    for param_to_plot in params_to_plot:
        x_axis_vals = []
        meas_dict = {}

        for entry in meas_res.values():
            config_changes = entry.get('config_changes', {})
            meas_results = entry.get('meas results', {})
            if param_to_plot in config_changes:
                r_val = config_changes[param_to_plot]
                x_axis_vals.append(r_val)
                for k, v in meas_results.items():
                    if any(skip_branch_str in k for skip_branch_str in (skip_branches or [])):
                        continue
                    meas_dict.setdefault(k, []).append(v)

        sorted_indices = np.argsort(x_axis_vals)
        x_axis_vals = np.array(x_axis_vals)[sorted_indices]
        meas_keys = list(meas_dict.keys())
        if explicit_wfms:
            meas_keys = [k for k in meas_keys if '_'.join(k.split('_')[1:]) in explicit_wfms]

        if not meas_keys:
            raise ValueError("No .meas results found in the simulation logs. Add .meas directives to the schematic or select a waveform plot.")

        meas_matrix = np.array([np.array(meas_dict[k])[sorted_indices] for k in meas_keys]).T

        unit_map = {
            'ratio': ('adim.', 1),
            'p_loss': (labeltexts['p'], 1),
            'current': (labeltexts['i'], 1),
            'cond': (labeltexts['i'], 1),
            '_rms_i': (labeltexts['i'], 1),
            '_vds': (labeltexts['v'], 1),
            '_vgs': (labeltexts['v_lv'], 1),
            '_e_': ('nJ', 1e9),
            '_e_on': ('nJ', 1e9),
            '_e_off': ('nJ', 1e9),
            '_e_loss': ('nJ', 1e9),
            'tj': (labeltexts['t'], 1),
        }

        unit_groups = {}
        for key in meas_keys:
            unit_coef = ('Value', 1)
            for k, (unit, coef) in unit_map.items():
                if k in key:
                    unit_coef = (unit, coef)
                    break
            unit_groups.setdefault(unit_coef, []).append(key)

        n_units = len(unit_groups)
        fig, axes = plt.subplots(n_units, 1, figsize=(10, 3 * n_units), sharex=True)
        if n_units == 1:
            axes = [axes]

        for ax, (unit_coef, keys) in zip(axes, unit_groups.items()):
            unit, coef = unit_coef
            for key in keys:
                idx = meas_keys.index(key)
                ax.plot(x_axis_vals, coef * meas_matrix[:, idx], marker='o', label=key)
            ax.set_ylabel(f'[{unit}]')
            ax.set_xscale(detect_spacing(x_axis_vals))
            ax.legend(loc='best')
            ax.grid(True)

        axes[-1].set_xlabel(f'{friendly_name(param_to_plot)}')
        x_axis_units = (
            'Ω' if param_to_plot.startswith('R_')
            else 'H' if param_to_plot.startswith('L_')
            else '°C' if param_to_plot.startswith('Tcase')
            else ''
        )
        axes[-1].xaxis.set_major_formatter(
            FuncFormatter(lambda val, _pos, unit=x_axis_units: f"{format_eng(val)}{unit}")
        )

        plt.suptitle(f'Evolution of Measurements vs {friendly_name(param_to_plot)}')
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])

        if not save_figs:
            _display_figure(fig)
        else:
            output_folder = './plots'
            os.makedirs(output_folder, exist_ok=True)
            plot_path = os.path.join(output_folder, f'meas_evolution_vs_{param_to_plot}.png')
            plt.savefig(plot_path)
            plt.close(fig)


def generate_perturbation_barplots(params_to_plot, meas_res, skip_branches=None, base_config=None, save_figs=True):
    base_meas_res = meas_res.pop(sorted(meas_res.keys())[0], None)
    if not base_meas_res or not base_meas_res.get('meas results'):
        raise ValueError("No .meas results found in the simulation logs. Add .meas directives to the schematic or select a waveform plot.")

    for param_to_plot in params_to_plot:
        for entry_key, entry in meas_res.items():
            config_changes = entry.get('config_changes', {})
            meas_results = entry.get('meas results', {})
            if param_to_plot not in config_changes:
                continue

            categories = []
            percent_variations = []
            base_values = []
            for meas_key, meas_val in meas_results.items():
                if any(skip_branch_str in meas_key for skip_branch_str in (skip_branches or [])):
                    continue
                base_val = base_meas_res.get('meas results', {}).get(meas_key, None)
                if base_val is None or base_val == 0:
                    continue
                percent_var = 100 * (meas_val - base_val) / base_val
                categories.append(meas_key)
                percent_variations.append(percent_var)
                base_values.append(base_val)

            if not categories:
                continue

            fig, ax = plt.subplots(figsize=(max(6, len(categories) * 1.2), 5))
            bars = ax.bar(categories, percent_variations, color='skyblue', edgecolor='k')

            for bar, base_val in zip(bars, base_values):
                height = bar.get_height()
                ax.annotate(f'{format_eng(base_val)}',
                            xy=(bar.get_x() + bar.get_width() / 2, height),
                            xytext=(0, 5 if height >= 0 else -15),
                            textcoords="offset points",
                            ha='center', va='bottom' if height >= 0 else 'top',
                            fontsize=9, color='black', rotation=0)

            ax.set_ylabel('% Variation vs Base')
            ax.set_title(f'{friendly_name(param_to_plot)} modified from {base_config[param_to_plot]} -> {config_changes[param_to_plot]}. Shown % Variation vs Base')
            ax.axhline(0, color='gray', linewidth=1)
            plt.xticks(rotation=45, ha='right')
            plt.tight_layout()

            if not save_figs:
                _display_figure(fig)
            else:
                output_folder = './plots'
                os.makedirs(output_folder, exist_ok=True)
                plot_path = os.path.join(
                    output_folder,
                    f'perturbation_{param_to_plot}_{str(config_changes[param_to_plot]).replace(".", "p")}_{entry_key}.png'
                )
                plt.savefig(plot_path)
                plt.close(fig)


def generate_perturbation_heat_map(params_to_plot, meas_res, skip_branches=None, base_config=None,
                                   k_perturb: float | None = None, save_figs=True):
    base_meas_res = meas_res.pop(sorted(meas_res.keys())[0], None)
    if not base_meas_res or not base_meas_res.get('meas results'):
        raise ValueError("No .meas results found in the simulation logs. Add .meas directives to the schematic or select a waveform plot.")

    variational_dict = {}
    for param_to_plot in params_to_plot:
        variational_dict.setdefault(param_to_plot, {})
        for sim_file_name, sim_dict in meas_res.items():
            if param_to_plot not in sim_dict['config_changes']:
                continue
            for meas_key, meas_val in sim_dict['meas results'].items():
                if any(str(skip_int) in meas_key for skip_int in (skip_branches or [])):
                    continue
                base_val = base_meas_res['meas results'][meas_key]
                try:
                    percent_var = 100 * (meas_val - base_val) / base_val
                except ZeroDivisionError:
                    continue
                variational_dict[param_to_plot][meas_key] = percent_var

    epc_map = LtSimConfiguration().inverse_epc_model_param_mapping
    renamed_variational_dict = {
        '_'.join([epc_map[k.rsplit('_', 1)[0]], k.rsplit('_', 1)[-1]]): v
        for k, v in variational_dict.items()
        if k.rsplit('_', 1)[0] in epc_map
    }
    if not renamed_variational_dict:
        raise ValueError("Sensitivity heat map requires HEMT model parameters and .meas results.")

    variation_df = pd.DataFrame.from_dict(renamed_variational_dict, orient="index")
    fig = plt.figure(figsize=(max(6, 0.8 * variation_df.shape[1]), max(4, 0.4 * variation_df.shape[0])))
    sns.heatmap(
        variation_df,
        annot=True, fmt=".2f", cmap="coolwarm", center=0,
        cbar_kws={'label': '% Variation vs Base'}
    )

    plt.title(f"Sensitivity Heatmap: Percent variation for K_perturbation={str(100 * k_perturb)}%")
    plt.ylabel("Modified Variable")
    plt.xlabel("Measured Metric")
    plt.tight_layout()

    if not save_figs:
        _display_figure(fig)
    else:
        output_folder = './plots'
        os.makedirs(output_folder, exist_ok=True)
        plot_path = os.path.join(output_folder, 'perturbation_heat_map.png')
        plt.savefig(plot_path)
        plt.close(fig)


def _edge_window(base_config, dev, edge, t_arr=None):
    """Return (t_start, t_window, t_scale, t_unit) for edge zoom or full simulation."""
    clean_t = np.abs(np.asarray(t_arr, dtype=float)) if (t_arr is not None and len(t_arr)) else np.array([])
    t_min = float(np.min(clean_t)) if clean_t.size else 0.0
    t_max = float(np.max(clean_t)) if clean_t.size else None

    if edge in ('rise', 'fall') and base_config is not None:
        if f"Vdrive_delay_{dev}" in base_config and f"T_sw_{dev}" in base_config:
            t_sw = float(base_config[f"T_sw_{dev}"])
            t_start = float(base_config[f"Vdrive_delay_{dev}"]) + t_sw
            if edge == 'fall':
                t_start += float(base_config.get(f"tdrv_rise_{dev}", 0.0)) + float(base_config.get(f"D_on_{dev}", 0.5)) * t_sw
            if t_sw > 0 and t_start < t_min:
                t_start += math.ceil((t_min - t_start) / t_sw) * t_sw
        elif 'freq' in base_config and float(base_config['freq']) > 0:
            t_sw = 1.0 / float(base_config['freq'])
            duty = float(base_config.get('dutyCycle', 0.5))
            prop = float(base_config.get('propDelay', 0.0))
            base_edge = t_sw if (t_max is None or t_max >= 1.5 * t_sw) else 0.0
            t_start = base_edge + prop
            if edge == 'fall':
                t_start += duty * t_sw
            if t_sw > 0 and t_start < t_min:
                t_start += math.ceil((t_min - t_start) / t_sw) * t_sw
        else:
            t_start = 0.5 * (t_min + t_max) if t_max is not None else 0.0

        if t_max is not None and t_start >= t_max:
            t_start = max(t_min, t_max - 100e-9)
        t_end = min(t_start + 100e-9, t_max) if t_max is not None else (t_start + 100e-9)
        if t_end > t_start:
            return t_start, (t_start, t_end), 1e9, 'ns'

    span = (t_max - t_min) if t_max is not None else 0.0
    if span > 0 and span < 1e-6:
        return t_min, (t_min, t_max) if t_max is not None else None, 1e9, 'ns'
    return t_min, (t_min, t_max) if t_max is not None else None, 1e6, 'µs'


def plot_wfm_from_all_runs(meas_res, explicit_wfms=[], skip_branches=None, base_config=None, edge=None, save_figs=True):
    """Plot waveforms from all simulation runs, grouping by waveform names."""
    grouped_waveforms = {}
    for sim_name, sim_meas in meas_res.items():
        sim_waveforms = sim_meas.get('waveforms', {})
        param_changes = sim_meas.get('config_changes', {})
        wfm_time = sim_waveforms.get('time', [])
        for wfm_name, wfm_data in sim_waveforms.items():
            if wfm_name == 'time':
                continue
            if explicit_wfms and wfm_name.rsplit('_', 1)[0] not in explicit_wfms:
                continue
            grouped_waveforms.setdefault(wfm_name, []).append((sim_name, param_changes, wfm_time, wfm_data))

    if skip_branches:
        grouped_waveforms = {
            k: v for k, v in grouped_waveforms.items()
            if not any(k.endswith(f'_{branch}') for branch in skip_branches)
        }

    if not grouped_waveforms:
        raise ValueError("No waveforms available to plot with the current device/waveform filter.")

    suffix_groups = {
        suffix: sorted([wfm for wfm in grouped_waveforms if wfm.endswith(f'_{suffix}')])
        for suffix in sorted(set(wfm.split('_')[-1] for wfm in grouped_waveforms))
    }
    sorted_suffixes = sorted(suffix_groups, key=lambda x: int(x) if x.isdigit() else x)

    n_cols = len(sorted_suffixes)
    n_rows = max(len(suffix_groups[suffix]) for suffix in sorted_suffixes)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols + 1.5, 4 * n_rows), sharex=True, sharey=False,
                             squeeze=False)

    for col, suffix in enumerate(sorted_suffixes):
        dev_num = int(suffix) if suffix.isdigit() else (col + 1)
        for row, wfm_name in enumerate(suffix_groups[suffix]):
            ax = axes[row, col]
            sample_t = np.abs(np.asarray(grouped_waveforms[wfm_name][0][2], dtype=float))
            t_start, t_window, t_scale, t_unit = _edge_window(base_config, dev_num, edge, sample_t)
            ti, tf = t_window if t_window else (float(np.min(sample_t)), float(np.max(sample_t)))

            y_min, y_max = float('inf'), float('-inf')
            for sim_name, param_changes, wfm_time, wfm_data in grouped_waveforms[wfm_name]:
                t_arr = np.abs(np.asarray(wfm_time, dtype=float))
                y_arr = np.asarray(wfm_data, dtype=float)
                if t_arr.size == 0 or y_arr.size == 0:
                    continue
                n_pts = min(t_arr.size, y_arr.size)
                t_arr, y_arr = t_arr[:n_pts], y_arr[:n_pts]
                changes_str = ', '.join(f"{friendly_name(k)}={short_eng(v)}" for k, v in param_changes.items())
                plot_label = f"Sim: {sim_name.split('_')[-1]} {changes_str or 'base'}"
                ax.plot((t_arr - t_start) * t_scale, y_arr, label=plot_label)
                mask = (t_arr >= ti) & (t_arr <= tf)
                if np.any(mask):
                    y_min = min(float(np.nanmin(y_arr[mask])), y_min)
                    y_max = max(float(np.nanmax(y_arr[mask])), y_max)

            xlim_hi = (tf - t_start) * t_scale
            if xlim_hi > 0:
                ax.set_xlim(0.0, xlim_hi)
            xlabel_str = f'Time [{t_unit}]' + (f' from {edge} edge' if edge in ('rise', 'fall') else '')
            if row == n_rows - 1:
                ax.set(title=wfm_name, xlabel=xlabel_str)
            else:
                ax.set(title=wfm_name)

            ax.grid(True)
            ax.set_ylabel(labeltexts.get(wfm_name[0].lower(), ''))
            if math.isfinite(y_min) and math.isfinite(y_max) and y_max > y_min:
                ax.set_ylim(y_min - 0.05 * (y_max - y_min), y_max + 0.05 * (y_max - y_min))
            _handles, labels = ax.get_legend_handles_labels()
            if len(labels) <= 5:
                ax.legend(loc='best')

    for row in range(n_rows):
        for col in range(n_cols):
            if col >= len(sorted_suffixes) or row >= len(suffix_groups[sorted_suffixes[col]]):
                axes[row][col].axis('off')

    plt.subplots_adjust(right=0.78, top=0.95)
    handles, labels = next(
        (ax.get_legend_handles_labels() for ax in axes.flat if ax.get_legend_handles_labels()[0]),
        ([], [])
    )
    if handles:
        fig.legend(handles, labels, loc='center left', bbox_to_anchor=(0.80, 0.5), borderaxespad=0.)

    unique_keys = set('_'.join(key.split('_')[:-1]) for key in grouped_waveforms.keys())
    title_wfms = "-".join(sorted(unique_keys)) if len(unique_keys) < 4 else "Several Waveforms"
    num_sims = len(meas_res)
    edge_str = f': {edge} edge zoom' if edge in ('rise', 'fall') else ''
    figure_title = f'{title_wfms} from {num_sims} Simulation{"s" if num_sims != 1 else ""}{edge_str}'
    fig.suptitle(figure_title, y=0.97)
    plt.tight_layout(rect=[0, 0, 0.78, 0.95])

    if not save_figs:
        _display_figure(fig)
    else:
        output_folder = './plots'
        os.makedirs(output_folder, exist_ok=True)
        plot_path = os.path.join(output_folder, f'{figure_title.replace(" ", "_").replace(":", "")}.png')
        plt.savefig(plot_path)
        plt.close(fig)


def _heat_map_coord_formatter(grid, x_label, y_label):
    def format_coord(x, y):
        col, row = int(np.floor(x)), int(np.floor(y))
        if not (0 <= row < grid.shape[0] and 0 <= col < grid.shape[1]):
            return ''
        value = grid.iat[row, col]
        value_str = 'no data' if pd.isna(value) else f'{value:.4g}'
        return f'{x_label}={short_eng(grid.columns[col])}, {y_label}={short_eng(grid.index[row])}: {value_str}'
    return format_coord


def generate_multiparam_heat_maps(params_to_plot, meas_res, explicit_wfms=[], skip_branches=None,
                                  swap_axes=False, save_figs=True):
    if len(params_to_plot) != 2:
        raise ValueError("Select exactly two swept parameters in params_to_plot")
    p_x, p_y = reversed(params_to_plot) if swap_axes else params_to_plot

    rows = []
    for entry in meas_res.values():
        config_changes = entry.get('config_changes', {})
        if p_x not in config_changes or p_y not in config_changes:
            continue
        for meas_key, meas_val in entry.get('meas results', {}).items():
            device, _, meas_name = meas_key.partition('_')
            if any(skip_branch_str in meas_key for skip_branch_str in (skip_branches or [])):
                continue
            if explicit_wfms and meas_name not in explicit_wfms:
                continue
            rows.append({'device': device, 'meas': meas_name, 'x': config_changes[p_x],
                         'y': config_changes[p_y], 'value': meas_val})
    if not rows:
        raise ValueError(f"No .meas results found for runs varying {p_x} and {p_y}. Add .meas directives to the schematic or use a 2-param waveform plot.")
    df = pd.DataFrame(rows)

    for meas_name in sorted(df['meas'].unique()):
        meas_df = df[df['meas'] == meas_name]
        devices = sorted(meas_df['device'].unique(), key=lambda d: int(d[1:]) if d[1:].isdigit() else 0)
        vmin, vmax = meas_df['value'].min(), meas_df['value'].max()
        fig, axes = plt.subplots(1, len(devices), figsize=(4.5 * len(devices) + 1, 4), squeeze=False)
        for ax, device in zip(axes[0], devices):
            grid = meas_df[meas_df['device'] == device].pivot_table(index='y', columns='x', values='value')
            grid = grid.sort_index(ascending=False)
            annot = grid.map(lambda v: '' if pd.isna(v) else short_eng(v)) if grid.size <= 64 else False
            sns.heatmap(grid, ax=ax, vmin=vmin, vmax=vmax, cmap='viridis', annot=annot, fmt='',
                        xticklabels=[short_eng(v) for v in grid.columns],
                        yticklabels=[short_eng(v) for v in grid.index],
                        cbar=device == devices[-1])
            ax.set(title=f'{device}_{meas_name}', xlabel=friendly_name(p_x), ylabel=friendly_name(p_y))
            ax.format_coord = _heat_map_coord_formatter(grid, friendly_name(p_x), friendly_name(p_y))
        fig.suptitle(f'{meas_name} over {friendly_name(p_x)} x {friendly_name(p_y)}')
        plt.tight_layout()

        if not save_figs:
            _display_figure(fig)
        else:
            output_folder = './plots'
            os.makedirs(output_folder, exist_ok=True)
            plot_path = os.path.join(output_folder, f'multiparam_{meas_name}_{p_x}_vs_{p_y}.png')
            plt.savefig(plot_path)
            plt.close(fig)


def _stepped_colorbar(fig, axes, colors, values, label):
    cmap = plt.matplotlib.colors.ListedColormap(colors)
    norm = plt.matplotlib.colors.BoundaryNorm(np.arange(len(values) + 1), cmap.N)
    cbar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axes, label=label,
                        ticks=np.arange(len(values)) + 0.5)
    cbar.ax.set_yticklabels([short_eng(v) for v in values])


def _select_2param_waveforms(params_to_plot, meas_res, explicit_wfms, skip_branches, swap_axes):
    if len(params_to_plot) != 2:
        raise ValueError("Select exactly two swept parameters in params_to_plot")
    p_a, p_b = reversed(params_to_plot) if swap_axes else params_to_plot
    runs = [e for e in meas_res.values()
            if p_a in e.get('config_changes', {}) and p_b in e.get('config_changes', {})]
    if not runs:
        raise ValueError(f"No runs vary both {p_a} and {p_b}")
    a_vals = sorted({e['config_changes'][p_a] for e in runs})
    b_vals = sorted({e['config_changes'][p_b] for e in runs})

    wfm_names = [k for k in runs[0].get('waveforms', {}) if k != 'time']
    if explicit_wfms:
        wfm_names = [k for k in wfm_names if k.rsplit('_', 1)[0] in explicit_wfms]
    devices = sorted({int(k.rsplit('_', 1)[1]) for k in wfm_names} - set(skip_branches or []))
    wfm_types = sorted({k.rsplit('_', 1)[0] for k in wfm_names})
    if not devices or not wfm_types:
        raise ValueError("No waveforms left to plot")
    return p_a, p_b, runs, a_vals, b_vals, devices, wfm_types


def _connect_2param_highlight(fig, axes, key_ax, run_lines, colors, hue_vals, light_vals, p_hue, p_light):
    frame = plt.Rectangle((-0.5, -0.5), 1, 1, fill=False, ec='black', lw=2.5, visible=False)
    key_ax.add_patch(frame)
    plot_axes = set(axes.flat)
    selected = [None]

    def select(cell):
        selected[0] = None if cell == selected[0] else cell
        for other_cell, lines in run_lines.items():
            for line in lines:
                if selected[0] is None:
                    line.set(color=colors[other_cell], lw=1.3, alpha=0.9, zorder=2)
                elif other_cell == selected[0]:
                    line.set(color=colors[other_cell], lw=2.5, alpha=1.0, zorder=3)
                else:
                    line.set(color='0.75', lw=1.0, alpha=0.35, zorder=2)
        frame.set_visible(selected[0] is not None)
        if selected[0] is not None:
            light_i, hue_i = selected[0]
            frame.set_xy((hue_i - 0.5, light_i - 0.5))
            key_ax.set_title(f'{friendly_name(p_hue)}={short_eng(hue_vals[hue_i])}\n'
                             f'{friendly_name(p_light)}={short_eng(light_vals[light_i])}', fontsize=9)
        else:
            key_ax.set_title('Colour key')
        fig.canvas.draw_idle()

    def on_click(event):
        toolbar = getattr(fig.canvas, 'toolbar', None)
        if event.button != 1 or (toolbar is not None and toolbar.mode):
            return
        if event.inaxes is key_ax and event.xdata is not None:
            cell = (int(round(event.ydata)), int(round(event.xdata)))
            if cell in run_lines:
                select(cell)
        elif event.inaxes in plot_axes:
            hits = [cell for cell, lines in run_lines.items() for line in lines
                    if line.axes is event.inaxes and line.contains(event)[0]]
            if selected[0] in hits:
                select(selected[0])
            elif hits:
                select(hits[-1])
            elif selected[0] is not None:
                select(selected[0])

    fig.canvas.mpl_connect('button_press_event', on_click)


def plot_wfm_2param(params_to_plot, meas_res, explicit_wfms=[], skip_branches=None, base_config=None,
                    edge=None, swap_axes=False, save_figs=True):
    p_hue, p_light, runs, hue_vals, light_vals, devices, wfm_types = _select_2param_waveforms(
        params_to_plot, meas_res, explicit_wfms, skip_branches, swap_axes)
    hues = np.linspace(0, 0.8, len(hue_vals))
    lights = np.linspace(0.22, 0.72, len(light_vals)) if len(light_vals) > 1 else [0.45]
    colors = np.array([[colorsys.hls_to_rgb(h, l, 0.85) for h in hues] for l in lights])

    fig = plt.figure(figsize=(4.5 * len(devices) + 3, 3.2 * len(wfm_types) + 0.8), layout='constrained')
    plot_fig, key_fig = fig.subfigures(1, 2, width_ratios=[4.5 * len(devices), 3])
    axes = plot_fig.subplots(len(wfm_types), len(devices), sharex=True, squeeze=False)
    run_lines = {}
    t_window = None
    for col, dev in enumerate(devices):
        sample_t = np.abs(np.asarray(runs[0]['waveforms']['time'], dtype=float))
        t_start, t_window, t_scale, t_unit = _edge_window(base_config, dev, edge, sample_t)
        for row, wfm_type in enumerate(wfm_types):
            ax = axes[row, col]
            name = f'{wfm_type}_{dev}'
            y_min, y_max = float('inf'), float('-inf')
            for entry in runs:
                t = np.abs(np.asarray(entry['waveforms']['time'], dtype=float))
                y = np.asarray(entry['waveforms'][name], dtype=float)
                changes = entry['config_changes']
                cell = (light_vals.index(changes[p_light]), hue_vals.index(changes[p_hue]))
                line, = ax.plot((t - t_start) * t_scale, y, color=colors[cell], lw=1.3, alpha=0.9, pickradius=4)
                run_lines.setdefault(cell, []).append(line)
                in_window = (t >= t_window[0]) & (t <= t_window[1]) if t_window else slice(None)
                if y[in_window].size:
                    y_min, y_max = min(y_min, float(y[in_window].min())), max(y_max, float(y[in_window].max()))
            if t_window and (t_window[1] - t_window[0]) > 0:
                ax.set_xlim(0, (t_window[1] - t_window[0]) * t_scale)
                if math.isfinite(y_min) and math.isfinite(y_max) and y_max > y_min:
                    ax.set_ylim(y_min - 0.05 * (y_max - y_min), y_max + 0.05 * (y_max - y_min))
            ax.set_title(name)
            ax.set_ylabel(labeltexts.get(wfm_type[0].lower(), ''))
            ax.grid(True)
            if row == len(wfm_types) - 1:
                ax.set_xlabel(f'Time [{t_unit}]' + (f' from {edge} edge' if edge in ('rise', 'fall') else ''))

    key_ax = key_fig.subplots()
    key_ax.imshow(colors, aspect='equal')
    key_ax.set_xticks(range(len(hue_vals)), [short_eng(v) for v in hue_vals], rotation=90, fontsize=8)
    key_ax.set_yticks(range(len(light_vals)), [short_eng(v) for v in light_vals], fontsize=8)
    key_ax.set(xlabel=f'Hue: {friendly_name(p_hue)}', ylabel=f'Lightness: {friendly_name(p_light)}',
               title='Colour key')
    _connect_2param_highlight(fig, axes, key_ax, run_lines, colors, hue_vals, light_vals, p_hue, p_light)
    title = (f'{", ".join(wfm_types)} over {friendly_name(p_hue)} x {friendly_name(p_light)}'
             f'{f": {edge} edge zoom" if edge in ("rise", "fall") else ""}')
    fig.suptitle(title)

    if not save_figs:
        _display_figure(fig)
    else:
        output_folder = './plots'
        os.makedirs(output_folder, exist_ok=True)
        plot_path = os.path.join(output_folder, f'wfm_2param_{p_hue}_{p_light}_{edge or "full"}.png')
        plt.savefig(plot_path)
        plt.close(fig)


def plot_wfm_2param_3d(params_to_plot, meas_res, explicit_wfms=[], skip_branches=None, base_config=None,
                       edge=None, swap_axes=False, fill=True, save_figs=True):
    p_color, p_depth, runs, color_vals, depth_vals, devices, wfm_types = _select_2param_waveforms(
        params_to_plot, meas_res, explicit_wfms, skip_branches, swap_axes)
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(color_vals)))

    n_cols = int(np.ceil(np.sqrt(len(devices))))
    n_rows = -(-len(devices) // n_cols)
    for wfm_type in wfm_types:
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(6.5 * n_cols + 1.5, 5.5 * n_rows), squeeze=False,
                                 subplot_kw={'projection': '3d'})
        for ax in axes.flat[len(devices):]:
            ax.remove()
        for ax, dev in zip(axes.flat, devices):
            sample_t = np.abs(np.asarray(runs[0]['waveforms']['time'], dtype=float))
            t_start, t_window, t_scale, t_unit = _edge_window(base_config, dev, edge, sample_t)
            name = f'{wfm_type}_{dev}'
            curves = []
            for entry in runs:
                t = np.abs(np.asarray(entry['waveforms']['time'], dtype=float))
                y = np.asarray(entry['waveforms'][name], dtype=float)
                if t_window:
                    in_window = (t >= t_window[0]) & (t <= t_window[1])
                    t, y = t[in_window], y[in_window]
                if t.size:
                    changes = entry['config_changes']
                    curves.append(((t - t_start) * t_scale, y, depth_vals.index(changes[p_depth]),
                                   colors[color_vals.index(changes[p_color])]))
            if not curves:
                continue
            z_min, z_max = min(y.min() for _, y, _, _ in curves), max(y.max() for _, y, _, _ in curves)
            z_base = min(max(0.0, z_min), z_max)
            for x, y, depth, color in curves:
                if fill:
                    ax.fill_between(x, depth, y, x, depth, z_base, color=color, alpha=0.6 / len(color_vals),
                                    linewidth=0)
                ax.plot(x, np.full_like(x, depth), y, color=color, lw=1.1, alpha=0.9)
            ax.set_yticks(range(len(depth_vals)), [short_eng(v) for v in depth_vals], fontsize=7)
            ax.set(title=name, xlabel=f'Time [{t_unit}]' + (f' from {edge} edge' if edge in ('rise', 'fall') else ''),
                   ylabel=friendly_name(p_depth), zlabel=labeltexts.get(wfm_type[0].lower(), ''))
            ax.set_box_aspect((2, 1.3, 1), zoom=0.9)
            ax.view_init(elev=22, azim=-55)
        _stepped_colorbar(fig, list(axes.flat[:len(devices)]), colors, color_vals, friendly_name(p_color))
        fig.suptitle(f'{wfm_type} over {friendly_name(p_color)} (colour) x {friendly_name(p_depth)} (depth)'
                     f'{f": {edge} edge zoom" if edge in ("rise", "fall") and base_config is not None else ""}')

        if not save_figs:
            _display_figure(fig)
        else:
            output_folder = './plots'
            os.makedirs(output_folder, exist_ok=True)
            plot_path = os.path.join(output_folder, f'wfm_2param_3d_{wfm_type}_{p_color}_{p_depth}_{edge or "full"}.png')
            plt.savefig(plot_path)
            plt.close(fig)