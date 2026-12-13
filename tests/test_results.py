"""Results side of SimWorkflow / ResultPlotting: reading runs, sensitivities, save/load, CSV, plots, cleanup."""
import copy
import csv
import os
import pickle
import time

import matplotlib.pyplot as plt
import numpy as np
import pytest

import ResultPlotting as RP
import SimWorkflow as W

MEAS_NAMES = ('rms_i', 'e_on', 'e_off', 'vds_pk', 'vgs_pk', 'maxtj_on', 'maxtj_off', 'cond_ratio')


# ==================== _collect_results ====================
class FakeTrace(np.ndarray):
    def get_wave(self, *args):
        return np.asarray(self)


def fake_trace(values):
    return np.array(values, dtype=float).view(FakeTrace)


def collect(monkeypatch, traces: dict, dataset: dict, n_devices: int) -> dict:
    """_collect_results with the .raw and .log readers replaced."""
    class FakeRaw:
        def __init__(self, path):
            pass

        def get_trace(self, name):
            return fake_trace(traces[name])

        def get_axis(self, *args):
            return np.array([0.0, 1e-9, 2e-9])

    class FakeLog:
        def __init__(self, path):
            self.dataset = dataset

    monkeypatch.setattr(W, 'RawRead', FakeRaw)
    monkeypatch.setattr(W, 'LTSpiceLogReader', FakeLog)
    entry = {'config_changes': {}}
    W._collect_results(entry, 'run.raw', 'run.log', list(traces), n_devices)
    return entry


DEVICE_1_TRACES = {'I(X1:L_drain)': [1, 2, 3], 'V(G1)': [5, 6, 7], 'V(S1)': [1, 1, 2],
                   'V(D1)': [100, 50, 10], 'V(Tj1)': [25, 26, 27]}


def test_collect_results_subtracts_source_voltage(monkeypatch):
    entry = collect(monkeypatch, DEVICE_1_TRACES, {}, 1)
    wfm = entry['waveforms']
    assert sorted(wfm) == ['Tj_1', 'i_drain_1', 'time', 'v_ds_1', 'v_gs_1']
    assert list(wfm['time']) == [0.0, 1e-9, 2e-9]
    assert list(wfm['i_drain_1']) == [1, 2, 3]
    assert list(wfm['v_gs_1']) == [4, 5, 5]
    assert list(wfm['v_ds_1']) == [99, 49, 8]
    assert list(wfm['Tj_1']) == [25, 26, 27]
    assert sorted(entry['traces']) == sorted(DEVICE_1_TRACES)
    assert list(entry['traces']['V(G1)']) == [5, 6, 7]


def test_collect_results_skips_waveforms_with_a_missing_source(monkeypatch):
    traces = {**DEVICE_1_TRACES, 'I(X2:L_drain)': [4, 5, 6], 'V(G2)': [5, 5, 5], 'V(D2)': [9, 9, 9]}
    wfm = collect(monkeypatch, traces, {}, 2)['waveforms']
    assert sorted(wfm) == ['Tj_1', 'i_drain_1', 'i_drain_2', 'time', 'v_ds_1', 'v_gs_1']


def test_collect_results_drops_from_to_at_entries(monkeypatch):
    dataset = {'x1_e_on': [1.5e-7], 'x1_e_on_from': [1e-5], 'x1_e_on_to': [2e-5],
               'x1_vds_pk': [120.0], 'x1_vds_pk_at': [1.5e-5], 'x1_rms_i': [1.0, 2.0]}
    entry = collect(monkeypatch, DEVICE_1_TRACES, dataset, 1)
    assert entry['meas results'] == {'x1_e_on': 1.5e-7, 'x1_vds_pk': 120.0, 'x1_rms_i': [1.0, 2.0]}


# ==================== normalized_sensitivities ====================
def run_entry(changes, meas):
    return {'config_changes': changes, 'meas results': meas, 'traces': {}, 'waveforms': {}}


def linear_case():
    """p0 = 2 for R_g_1, ±5% -> 2.1 / 1.9. up = 10*p (S = 1), down = 100 - 10*p (S = -0.25),
    kink responds only upwards (nonlinear), zero has a base value of 0."""
    return {
        'sim_1': run_entry({}, {'x1_up': 20.0, 'x1_down': 80.0, 'x1_kink': 10.0, 'x1_zero': 0.0}),
        'sim_2': run_entry({'R_g_1': 2.1}, {'x1_up': 21.0, 'x1_down': 79.0, 'x1_kink': 11.0, 'x1_zero': 1.0}),
        'sim_3': run_entry({'R_g_1': 1.9}, {'x1_up': 19.0, 'x1_down': 81.0, 'x1_kink': 10.0, 'x1_zero': -1.0}),
    }


def test_sensitivity_of_linear_and_nonlinear_responses():
    sens, nonlinear = RP.normalized_sensitivities(['R_g_1'], linear_case(), 0.05)
    assert list(sens.index) == ['R_g_1']
    assert sens.loc['R_g_1', 'x1_up'] == pytest.approx(1.0)
    assert sens.loc['R_g_1', 'x1_down'] == pytest.approx(-0.25)
    assert sens.loc['R_g_1', 'x1_kink'] == pytest.approx(1.0)  # mean of 2 (up) and 0 (down)
    assert not nonlinear.loc['R_g_1', 'x1_up']
    assert not nonlinear.loc['R_g_1', 'x1_down']
    assert nonlinear.loc['R_g_1', 'x1_kink']


def test_sensitivity_of_a_zero_base_value_is_nan():
    sens, nonlinear = RP.normalized_sensitivities(['R_g_1'], linear_case(), 0.05)
    assert np.isnan(sens.loc['R_g_1', 'x1_zero'])
    assert not nonlinear.loc['R_g_1', 'x1_zero']


def test_sensitivity_leaves_out_a_param_without_its_minus_run(capsys):
    meas_res = linear_case()
    meas_res['sim_4'] = run_entry({'k2_1': 2.0}, {'x1_up': 22.0, 'x1_down': 78.0, 'x1_kink': 10.0, 'x1_zero': 0.0})
    sens, _ = RP.normalized_sensitivities(['R_g_1', 'k2_1'], meas_res, 0.05)
    assert list(sens.index) == ['R_g_1']
    assert 'Vgs_th_1' in capsys.readouterr().out


def test_sensitivity_raises_when_no_param_has_both_runs():
    meas_res = linear_case()
    del meas_res['sim_3']
    with pytest.raises(ValueError, match="both its \\+ and - run"):
        RP.normalized_sensitivities(['R_g_1'], meas_res, 0.05)


def test_sensitivity_raises_without_the_base_run():
    meas_res = linear_case()
    del meas_res['sim_1']
    with pytest.raises(ValueError, match="base run"):
        RP.normalized_sensitivities(['R_g_1'], meas_res, 0.05)


# ==================== Fake study results ====================
def fake_run(changes, scale):
    time_axis = np.linspace(0.0, 20e-6, 4001)
    waveforms = {'time': time_axis}
    for i in (1, 2):
        for k, name in enumerate(('i_drain', 'v_gs', 'v_ds', 'Tj')):
            waveforms[f'{name}_{i}'] = scale * (i + k) * np.sin(2 * np.pi * 3e6 * time_axis)
    meas = {f'x{i}_{name}': scale * (i + 0.1 * k) for i in (1, 2) for k, name in enumerate(MEAS_NAMES)}
    return {'config_changes': changes, 'meas results': meas, 'traces': {'V(G1)': waveforms['v_gs_1']},
            'waveforms': waveforms}


def fake_result(make_config, sim_type) -> W.StudyResult:
    cfg = make_config(2)
    if sim_type == 'sweep':
        params = ['R_g_1']
        changes = [{'R_g_1': 1.0}, {'R_g_1': 2.0}]
    elif sim_type == 'perturbation':
        params = ['R_g_1', 'k2_2']
        changes = [{'R_g_1': 1.05}, {'R_g_1': 0.95},
                   {'k2_2': cfg['k2_2'] * 1.05}, {'k2_2': cfg['k2_2'] * 0.95}]
    else:
        params = ['R_g_1', 'k2_2']
        changes = [{'R_g_1': r, 'k2_2': k} for r in (1.0, 2.0) for k in (1.5, 2.0)]
    meas_res = {f'ParGan_V4_sim_{n}': fake_run(c, 1.0 + 0.02 * n)
                for n, c in enumerate([{}] + changes, start=1)}
    tolerances = {'R_g_1': 0.01, 'k2_2': 0.10} if sim_type == 'perturbation' else {}
    return W.StudyResult(sim_type=sim_type, meas_res=meas_res, base_config=cfg, params_to_plot=params,
                         k_perturb=0.05, ok=len(meas_res), failed=0, total=len(meas_res), elapsed_s=1.5,
                         tolerances=tolerances)


def assert_same(a, b):
    """Deep equality that also works for numpy arrays."""
    if isinstance(a, dict):
        assert list(a) == list(b)
        for key in a:
            assert_same(a[key], b[key])
    elif isinstance(a, (list, tuple, np.ndarray)):
        np.testing.assert_array_equal(a, b)
    else:
        assert a == b


def snapshot(result):
    return copy.deepcopy(vars(result))


# ==================== Save / load / CSV ====================
def test_save_and_load_round_trip(make_config, tmp_path):
    result = fake_result(make_config, 'perturbation')
    W.save_result(result, tmp_path / 'r.pkl')
    loaded = W.load_result(tmp_path / 'r.pkl')
    assert isinstance(loaded, W.StudyResult)
    assert_same(vars(result), vars(loaded))


def test_load_file_with_missing_and_extra_fields(tmp_path):
    old = {'sim_type': 'sweep', 'meas_res': {}, 'base_config': {'N_devices': 1}, 'params_to_plot': ['R_g_1'],
           'k_perturb': 0.05, 'ok': 3, 'failed': 0, 'total': 3, 'elapsed_s': 2.0, 'removed_field': 'x'}
    with open(tmp_path / 'old.pkl', 'wb') as f:
        pickle.dump(old, f)
    loaded = W.load_result(tmp_path / 'old.pkl')
    assert loaded.ok == 3
    assert loaded.params_to_plot == ['R_g_1']
    assert loaded.sim_s == 0.0
    assert loaded.longest_sim_s == 0.0
    assert loaded.read_s == 0.0
    assert loaded.stopped is False
    assert loaded.sim_path == ''
    assert loaded.tolerances == {}
    assert loaded.meas_csv == ''
    assert not hasattr(loaded, 'removed_field')


def test_csv_headers_and_base_run_first(tmp_path):
    meas_res = {
        'sim_1': run_entry({}, {'x1_e_on': 1.0, 'x1_e_off': 2.0}),
        'sim_2': run_entry({'R_g_1': 2.0, 'k2_1': 1.5}, {'x1_e_on': 3.0, 'x1_e_off': 4.0}),
    }
    result = W.StudyResult(sim_type='multiparam', meas_res=meas_res, base_config={'R_g_1': 1.0, 'k2_1': 1.8},
                           params_to_plot=['R_g_1', 'k2_1'], k_perturb=0.05, ok=2, failed=0, total=2,
                           elapsed_s=1.0)
    W.export_meas_csv(result, tmp_path / 'm.csv')
    with open(tmp_path / 'm.csv', newline='', encoding='utf-8-sig') as f:
        rows = list(csv.reader(f))
    assert rows == [['run', 'R_g_1 [Ω]', 'Vgs_th_1 [V]', 'x1_e_off', 'x1_e_on'],
                    ['sim_1', '1.0', '1.8', '2.0', '1.0'],
                    ['sim_2', '2.0', '1.5', '4.0', '3.0']]


# ==================== Plots ====================
@pytest.fixture
def shown(monkeypatch):
    """List with one item per plt.show() call. Saving a figure fails the test."""
    calls = []
    monkeypatch.setattr(plt, 'show', lambda *a, **k: calls.append(1))

    def no_saving(*args, **kwargs):
        raise AssertionError("a plot tried to save a figure")

    monkeypatch.setattr(plt, 'savefig', no_saving)
    plt.close('all')
    yield calls
    plt.close('all')


PLOT_CASES = [('generate_sweep_plots', 'sweep'),
              ('generate_sensitivity_heat_map', 'perturbation'),
              ('generate_perturbation_barplots', 'perturbation'),
              ('generate_multiparam_heat_maps', 'multiparam'),
              ('plot_wfm_2param', 'multiparam'),
              ('plot_wfm_2param_3d', 'multiparam'),
              ('plot_wfm_from_all_runs', 'sweep'),
              ('plot_wfm_from_all_runs', 'perturbation')]


def test_plot_cases_cover_every_plot():
    assert sorted(PLOT_CASES) == sorted((p.name, t) for p in W.PLOTS for t in p.sim_types)


@pytest.mark.parametrize('plot_name, sim_type', PLOT_CASES)
def test_launch_plot_shows_figures_and_keeps_results(make_config, shown, plot_name, sim_type):
    result = fake_result(make_config, sim_type)
    before = snapshot(result)
    W.launch_plot(result, plot_name, {})
    assert shown
    assert plt.get_fignums()
    assert_same(before, vars(result))


ONE_DEVICE_CRASH = pytest.mark.xfail(
    strict=True, raises=IndexError,
    reason="plot_wfm_from_all_runs crashes with one device left and two or more waveform types")


@pytest.mark.parametrize('plot_name, sim_type', [
    pytest.param(*case, marks=ONE_DEVICE_CRASH) if case[0] == 'plot_wfm_from_all_runs' else case
    for case in PLOT_CASES])
def test_launch_plot_with_a_skipped_device(make_config, shown, plot_name, sim_type):
    result = fake_result(make_config, sim_type)
    before = snapshot(result)
    W.launch_plot(result, plot_name, {'skip_branches': ['2']})
    assert shown
    assert_same(before, vars(result))


@pytest.mark.parametrize('sim_type', ['sweep', 'perturbation'])
def test_waveforms_of_all_runs_with_a_skipped_device_and_one_waveform(make_config, shown, sim_type):
    result = fake_result(make_config, sim_type)
    before = snapshot(result)
    W.launch_plot(result, 'plot_wfm_from_all_runs', {'skip_branches': ['2'], 'explicit_wfms': ['i_drain']})
    assert shown
    assert_same(before, vars(result))


@pytest.mark.xfail(strict=True, raises=UnboundLocalError,
                   reason="plot_wfm_from_all_runs(edge=None), its default, never sets the time window")
def test_waveforms_of_all_runs_without_an_edge_zoom(make_config, shown):
    meas_res = fake_result(make_config, 'sweep').meas_res
    del meas_res['ParGan_V4_sim_1']
    RP.plot_wfm_from_all_runs(meas_res, explicit_wfms=['i_drain'], skip_branches=[], save_figs=False)


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="plot_wfm_from_all_runs takes the edge window from the column number, not the device, "
                          "so skipping device 1 zooms device 2 with device 1's timing")
def test_edge_zoom_uses_the_timing_of_the_plotted_device(make_config, shown):
    result = fake_result(make_config, 'sweep')
    result.base_config.update({'Vdrive_delay_1': 1e-9, 'Vdrive_delay_2': 501e-9, 'T_sw_1': 10e-6, 'T_sw_2': 10e-6})
    W.launch_plot(result, 'plot_wfm_from_all_runs', {'skip_branches': ['1'], 'explicit_wfms': ['i_drain']})
    ax = next(a for a in plt.gcf().axes if a.get_title() == 'i_drain_2')
    assert ax.get_xlim()[0] == pytest.approx(10.501e-6, abs=1e-9)


# ==================== Temp cleanup ====================
def test_clean_old_temp_files_deletes_only_old_raw_and_lib():
    def make(name, age_days):
        path = W.OUTPUT_DIR / name
        path.parent.mkdir(exist_ok=True)
        path.write_text('x')
        stamp = time.time() - age_days * 24 * 3600
        os.utime(path, (stamp, stamp))
        return path

    deleted = [make('old.raw', 15), make('old.lib', 15), make('OLD2.RAW', 40)]
    kept = [make('new.raw', 13), make('new.lib', 0), make('old.log', 40), make('old.asc', 40),
            make('old.net', 40), make('sub/old.raw', 40)]
    assert W.clean_old_temp_files() == 3
    assert [p.name for p in deleted if p.exists()] == []
    assert [p.name for p in kept if not p.exists()] == []


# ==================== LTspice ====================
@pytest.mark.ltspice
def test_two_device_sweep_in_ltspice(make_config):
    study = W.build_study('sweep', [{'param': 'R_g_1', 'start': '1', 'stop': '2', 'points': '2', 'log': False}])
    result = W.run_study(W.DEFAULT_SIM_PATH, make_config(2), W.default_saved_traces(2), study, timeout_s=120)
    assert (result.ok, result.failed, result.total) == (3, 0, 3)
    assert len(result.meas_res) == 3
    expected = {'x1_rms_i', 'x1_e_on', 'x1_e_off', 'x1_vds_pk', 'x1_vgs_pk', 'x1_maxtj_on', 'x1_maxtj_off',
                'x1_cond_ratio', 'x2_rms_i', 'x2_e_on', 'x2_e_off', 'x2_vds_pk', 'x2_vgs_pk', 'x2_maxtj_on',
                'x2_maxtj_off', 'x2_cond_ratio'}
    for entry in result.meas_res.values():
        assert set(entry['meas results']) == expected
        assert all(np.isfinite(v) for v in entry['meas results'].values())
