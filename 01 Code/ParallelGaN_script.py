"""Script version of the SimGUI flow: edit the settings below and run.
The base config and the run itself come from SimWorkflow, so defaults live in one place
(the JSON files in configs/, or SimWorkflow.build_default_base_config). Works from any CWD.
"""
import SimWorkflow as W
from ResultPlotting import (generate_sweep_plots, generate_sensitivity_heat_map,
                            generate_multiparam_heat_maps, plot_wfm_from_all_runs)

# ---------------------------------------------------------------
# Settings
# V5 (Infineon half-bridge) by default. For V4 (EPC): SIM_PATH = W.V4_SIM_PATH, 'base_config_4dev.json', and V4
# parameters below (Vgs_th_1, Q_Tj_1, Vdrv_on_1, ...)
SIM_PATH = W.V5_SIM_PATH
BASE_CONFIG_FILE = W.CONFIG_DIR / 'ParGan_V5_4dev.json'  # None -> W.build_default_base_config(N_DEVICES, SIM_PATH)
N_DEVICES = 4             # only used when BASE_CONFIG_FILE is None
SIM_TYPE = 'sweep'        # 'sweep', 'perturbation', 'multiparam'
K_PERTURB = 0.05          # 'perturbation': every parameter is simulated at base * (1 ± K_PERTURB)
SAVE_FIGS = False
RESULT_FILE = None        # e.g. W.RESULTS_DIR / 'my_study.pkl' to reopen the results in SimGUI later

# Sweeps (also used by 'multiparam', which needs exactly two): (param, start, stop, points, log_space)
SWEEPS = [
    ('dVth_1', -0.5, 0.5, 11, False),  # -1 / 0 / +1 = min / typ / max threshold of the model
    # ('R_drain_1', 1e-3, 10e-3, 5, False),
    # ('L_drain_1', 500e-12, 50e-9, 5, True),
    # ('Tcase_1', 25, 125, 11, False),
    # ('R_g_1', 1, 10, 10, False),
]

# Parameters to perturb, all by the same ±K_PERTURB. Their tolerances only weight the second heat map;
# the defaults are in SimWorkflow.DEFAULT_TOLERANCES. To override one: ('R_g_1', 0.05, 'rel') or
# ('Tcase_1', 5, 'abs') in PERTURBATIONS below.
PERTURBED_PARAMS = [
    'R_g_1', 'L_common_source_1', 'L_source_1', 'L_drain_1', 'Lg_uncommon_1', 'R_drain_1', 'R_source_1',
    # V4: 'Vgs_th_1', 'k_gm_factor_1', 'Vgs_th_k_corner_1', 'Rds_on_base_1', 'Rgate_int_1', ...
    # dVth is 0 in the V5 base configs, so ±% does not apply to it: sweep it instead
]
PERTURBATIONS = [(p, *W.default_tolerance(p)) for p in PERTURBED_PARAMS]

# ---------------------------------------------------------------
W.clean_old_temp_files()
base_config = (W.load_base_config(BASE_CONFIG_FILE) if BASE_CONFIG_FILE
               else W.build_default_base_config(N_DEVICES, SIM_PATH))
devices = W.device_indices(base_config)

if SIM_TYPE == 'perturbation':
    study = W.Study(sim_type=SIM_TYPE, perturbations=PERTURBATIONS, k_perturb=K_PERTURB)
elif SIM_TYPE in ('sweep', 'multiparam'):
    study = W.Study(sim_type=SIM_TYPE, sweeps=SWEEPS)
else:
    raise ValueError("Invalid SIM_TYPE. Choose from 'sweep', 'perturbation', or 'multiparam'.")

result = W.run_study(SIM_PATH, base_config, W.default_saved_traces(base_config), study,
                     on_progress=lambda done, failed, total: print(f'\rSimulations: {done}/{total} done, '
                                                                  f'{failed} failed', end=''))
print(f"\nSuccessful/Total Simulations: {result.ok}/{result.total}")
print(f"Execution time: {result.elapsed_s:.2f} s (simulating {result.sim_s:.2f} s, "
      f"longest run {result.longest_sim_s:.2f} s, reading results {result.read_s:.2f} s)")
if result.meas_csv:
    print(f"Measurements table: {result.meas_csv}")
if RESULT_FILE:
    W.save_result(result, RESULT_FILE)

# ---------------------------------------------------------------
# Plots. ResultPlotting pops the base run from meas_res, so each call gets its own copy.
varied_runs = {k: v for k, v in result.meas_res.items() if v['config_changes']}  # base run has no label


def plot_edges(explicit_wfms, skip_branches):
    for edge in ('rise', 'fall'):
        plot_wfm_from_all_runs(meas_res=varied_runs, explicit_wfms=explicit_wfms, skip_branches=skip_branches,
                               base_config=base_config, edge=edge, save_figs=SAVE_FIGS)


if SIM_TYPE == 'sweep':
    generate_sweep_plots(params_to_plot=result.params_to_plot, meas_res=dict(result.meas_res),
                         skip_branches=[], save_figs=SAVE_FIGS)
    plot_edges(explicit_wfms=['i_drain', 'v_gs'], skip_branches=[])
elif SIM_TYPE == 'perturbation':
    skip = devices[2:]
    for weighted in (False, True):
        generate_sensitivity_heat_map(params_to_plot=result.params_to_plot, meas_res=result.meas_res,
                                      explicit_wfms=['e_on', 'e_off', 'cond_ratio'], k_perturb=K_PERTURB,
                                      skip_branches=[f'x{i}_' for i in skip], tolerances=result.tolerances,
                                      weight_by_tolerance=weighted, save_figs=True)
    plot_edges(explicit_wfms=[], skip_branches=skip)
elif SIM_TYPE == 'multiparam':
    generate_multiparam_heat_maps(params_to_plot=result.params_to_plot, meas_res=result.meas_res,
                                  explicit_wfms=['e_on', 'e_off', 'cond_ratio'], save_figs=SAVE_FIGS)
    plot_edges(explicit_wfms=['i_drain', 'v_gs'], skip_branches=[])
