"""ParGan_V5 (Infineon half-bridge buck): configs, netlist, measurements, plots and the retry of failed runs."""
import json
import re
import threading

import matplotlib.pyplot as plt
import numpy as np
import pytest

import ResultPlotting as RP
import SimWorkflow as W
from SimConfiguration import HalfBridgeConfiguration, LtSimConfiguration

PAIRS = {2: [1, 9], 4: [1, 2, 9, 10], 6: [1, 2, 3, 9, 10, 11], 16: list(range(1, 17))}


def instances(text, prefix):
    return sorted(int(i) for i in re.findall(rf'^SYMATTR InstName {prefix}(\d+)\s*$', text, re.MULTILINE))


def meas_window(text, name):
    start, stop = re.search(rf'\.meas {name} .*FROM (\S+)u TO (\S+)u', text).groups()
    return float(start), float(stop)


# ==================== Configs ====================
def test_v5_is_the_default_and_v4_is_kept():
    assert W.DEFAULT_SIM_PATH == W.V5_SIM_PATH
    for path, config_class in ((W.V4_SIM_PATH, LtSimConfiguration), (W.V5_SIM_PATH, HalfBridgeConfiguration)):
        cfg = W.load_base_config(W.default_config_path(path))
        assert W.configuration_for(cfg) is config_class
        assert W.default_sim_path(cfg) == path
        W.validate_base_config(cfg)


@pytest.mark.parametrize('n', [2, 4, 6, 8, 16])
def test_config_files(n):
    cfg = W.load_base_config(W.CONFIG_DIR / f'ParGan_V5_{n}dev.json')
    assert set(cfg) == set(W.build_default_base_config(n, W.V5_SIM_PATH))
    W.validate_base_config(cfg)
    _, per_device, _ = W.split_config_keys(cfg)
    assert set(per_device) == set(HalfBridgeConfiguration.DEVICE_PARAMS)
    assert all(sorted(keys) == W.device_indices(cfg) for keys in per_device.values())


def test_defaults_are_the_values_drawn_in_the_schematic(make_v5_config):
    cfg = make_v5_config(4)
    assert (cfg['V_DC'], cfg['Iout'], cfg['freq'], cfg['tdead']) == (48, 20, 50e3, pytest.approx(40e-9))
    assert (cfg['R_drain_9'], cfg['Lg_uncommon_1']) == (0.1, pytest.approx(200e-12))


def test_old_tcase_names_are_converted(tmp_path):
    (tmp_path / 'old.json').write_text(json.dumps({'dutyCycle': 0.5, 'Tcase1': 25, 'Tcase_9': 30}))
    assert W.load_base_config(tmp_path / 'old.json') == {'dutyCycle': 0.5, 'Tcase_1': 25, 'Tcase_9': 30}


def test_every_parameter_has_unit_and_tolerance(make_v5_config):
    names = {re.sub(r'_\d+$', '', k) for k in make_v5_config(4)} - {'N_devices'}
    assert sorted(names - set(W.PARAM_UNITS)) == []
    assert sorted(names - set(W.DEFAULT_TOLERANCES)) == []


@pytest.mark.parametrize('changes, message', [
    ({'N_devices': 3}, 'even'), ({'N_devices': 18}, 'between'), ({'N_devices': 6}, 'no entries'),
    ({'dutyCycle': 1}, 'dutyCycle'), ({'tdead': 6e-6}, 'tdead'), ({'Iout': 0}, 'Iout'), ({'R_g_1': 0}, '0 Ω')])
def test_invalid_configs_are_refused(make_v5_config, changes, message):
    with pytest.raises(ValueError, match=message):
        W.validate_base_config(make_v5_config(4, **changes))


def test_config_of_the_other_schematic_is_refused(make_config, make_v5_config):
    study = W.Study('sweep', sweeps=[('R_g_1', 1, 2, 2, False)])
    for cfg, path in ((make_config(2), W.V5_SIM_PATH), (make_v5_config(2), W.V4_SIM_PATH)):
        with pytest.raises(ValueError, match='does not belong'):
            W.run_study(path, cfg, ['V(G1)'], study)


# ==================== Netlist ====================
@pytest.mark.parametrize('n', PAIRS)
def test_only_the_paired_devices_are_left(n, make_v5_config, prepare):
    text = prepare(make_v5_config(n)).text
    assert [i for i in instances(text, 'X') if i <= 16] == PAIRS[n]
    assert instances(text, 'XG') == PAIRS[n]
    branches = {i if i <= 8 else i + 4 for i in PAIRS[n]}
    others = {9, 10, 11, 12, 21, 22}  # drivers, load and a 2 mΩ link
    assert set(instances(text, 'R')) == branches | others


def test_changed_parameters_reach_the_netlist(make_v5_config, prepare):
    text = prepare(make_v5_config(4), changes={'R_g_2': 7.5, 'dVth_9': -0.25, 'Tcase_10': 80, 'V_DC': 60}).text
    values = dict(re.findall(r'\.param\s+(\w+)\s*=\s*([^\s\\]+)', text))
    assert [W._parse_number(values[k]) for k in ('R_g_2', 'dVth_9', 'Tcase_10', 'V_DC')] == [7.5, -0.25, 80, 60]
    assert W._parse_number(values['R_g_1']) == 3


@pytest.mark.parametrize('freq, start_us, stop_us', [(50e3, 80, 102), (100e3, 80, 91), (20e3, 200, 255),
                                                    (130e3, 11 / 0.13, 12.1 / 0.13)])
def test_recording_starts_at_a_period(freq, start_us, stop_us, make_v5_config, prepare):
    text = prepare(make_v5_config(2, freq=freq)).text
    (tran,) = re.findall(r'!\.tran 0 (\S+)u (\S+)u 1n', text)
    assert [float(t) for t in tran] == pytest.approx([stop_us, start_us])


def test_meas_windows(make_v5_config, prepare):
    """Times in µs from the start of the recording. 50 kHz, 50 %, tdead 40 ns, propDelay 29 ns (HS only)."""
    text = prepare(make_v5_config(4)).text
    expected = {'X1_E_on': (0.029, 0.280025), 'X1_E_off': (10.030, 10.281025), 'X1_rms_i': (0.029, 10.030),
                'X9_E_on': (10.040, 10.289025), 'X9_E_off': (19.961, 20.210025), 'X9_rms_i': (10.040, 19.961),
                'X1_E_loss': (0, 20), 'X9_vds_pk': (19.961, 21.8), 'X9_MaxTj_off': (19.961, 20.461)}
    for name, window in expected.items():
        assert meas_window(text, name) == pytest.approx(window, abs=1e-3), name
    assert '.meas X9_cond_ratio PARAM X9_rms_i*2/(X9_rms_i+X10_rms_i)' in text


def test_all_meas_traces_are_saved(make_v5_config, prepare):
    text = prepare(make_v5_config(4), traces=['V(SW)']).text.lower()
    saved = set(re.findall(r'\.save (\S+?\))', text))
    for line in re.findall(r'\.meas .*', text):
        for kind, nodes in re.findall(r'\b([vi])\(([^)]+)\)', line):
            for node in nodes.split(',') if kind == 'v' else [nodes]:
                assert f'{kind}({node})' in saved, line


def test_scanned_nodes_belong_to_simulated_devices(make_v5_config):
    cfg = make_v5_config(4)
    traces = W.scan_asc_nodes(W.V5_SIM_PATH, 4)
    assert set(W.default_saved_traces(cfg)) <= set(traces)
    assert {'V(SW)', 'V(out)', 'V(Tj10)'} <= set(traces)
    assert not {'V(G3)', 'V(D11)', 'I(X8:L_drain)'} & set(traces)


# ==================== Retry with the alternate solver ====================
class FakeTask:
    def __init__(self, name, retcode):
        self.netlist_file, self.retcode, self.start_time, self.stop_time = W.Path(name), retcode, 0.0, 1.0


@pytest.fixture
def fake_runner(monkeypatch):
    """Replaces LTspice. outcomes = {sim index: [return code of each attempt]}, 0 when not listed."""
    log = []

    def install(outcomes, on_run=lambda n: None):
        class Runner:
            def __init__(self, **kwargs):
                self.completed_tasks = []

            okSim = property(lambda self: sum(t.retcode == 0 for t in self.completed_tasks))
            failSim = property(lambda self: sum(t.retcode != 0 for t in self.completed_tasks))
            active_threads = update_completed = wait_completion = lambda self: 0

            def run(self, netlist, run_filename):
                index = int(re.search(r'_sim_(\d+)', run_filename).group(1))
                solver = any('solver=alt' in d.text for d in netlist.directives)
                attempt = sum(i == index for i, _ in log)
                log.append((index, solver))
                codes = outcomes.get(index, [0])
                self.completed_tasks.append(FakeTask(run_filename, codes[min(attempt, len(codes) - 1)]))
                on_run(len(log))
                return self.completed_tasks[-1]

            def __iter__(self):
                return iter([(t.netlist_file, t.netlist_file) for t in self.completed_tasks if t.retcode == 0])

        monkeypatch.setattr(W, 'SimRunner', Runner)
        monkeypatch.setattr(W, '_collect_results', lambda entry, *a, **k: entry.update({'meas results': {}}))
        return log
    return install


SWEEP = W.Study('sweep', sweeps=[('R_g_1', 1, 3, 3, False)])


def test_failed_run_is_repeated_with_the_alternate_solver(fake_runner, make_v5_config):
    log = fake_runner({2: [1, 0], 3: [1, 1]})
    progress = []
    result = W.run_study(W.V5_SIM_PATH, make_v5_config(2), ['V(G1)'], SWEEP, on_progress=lambda *a: progress.append(a))
    assert log == [(1, False), (2, False), (3, False), (4, False), (2, True), (3, True)]
    assert (result.ok, result.failed, result.total) == (3, 1, 4)
    assert len(result.meas_res) == 3
    assert result.meas_res['ParGan_V5_sim_2']['config_changes'] == {'R_g_1': 1.0}
    assert progress[-1] == (4, 1, 4)


def test_timeouts_are_not_repeated(fake_runner, make_v5_config):
    log = fake_runner({2: [-2]})
    result = W.run_study(W.V5_SIM_PATH, make_v5_config(2), ['V(G1)'], SWEEP)
    assert len(log) == 4 and (result.ok, result.failed) == (3, 1)


def test_v4_runs_are_not_repeated(fake_runner, make_config):
    log = fake_runner({2: [1]})
    result = W.run_study(W.V4_SIM_PATH, make_config(2), ['V(G1)'], SWEEP)
    assert len(log) == 4 and (result.ok, result.failed) == (3, 1)


def test_stop_skips_the_repeats(fake_runner, make_v5_config):
    stop = threading.Event()
    log = fake_runner({2: [1, 0]}, on_run=lambda n: stop.set() if n == 4 else None)
    result = W.run_study(W.V5_SIM_PATH, make_v5_config(2), ['V(G1)'], SWEEP, stop_event=stop)
    assert len(log) == 4
    assert result.stopped and (result.ok, result.failed) == (3, 1)


# ==================== Plots ====================
def fake_result(cfg, sim_type, params, changes):
    t = np.linspace(0, 22e-6, 2201)
    meas_res = {}
    for n, c in enumerate([{}, *changes], start=1):
        wfm = {'time': t}
        meas = {}
        for i in W.device_indices(cfg):
            wfm.update({f'{w}_{i}': n * np.sin(i + 1e6 * t) for w in W.DERIVED_WAVEFORMS})
            meas.update({f'x{i}_{m}': n + i / 10 for m in ('e_on', 'e_off', 'e_loss', 'p_loss', 'cond_ratio')})
        meas_res[f'ParGan_V5_sim_{n}'] = {'config_changes': c, 'meas results': meas, 'traces': {}, 'waveforms': wfm}
    return W.StudyResult(sim_type=sim_type, meas_res=meas_res, base_config=cfg, params_to_plot=params, k_perturb=0.05,
                         ok=n, failed=0, total=n, elapsed_s=1.0, tolerances={p: 0.1 for p in params})


STUDIES = {
    'sweep': (['dVth_1'], [{'dVth_1': v} for v in (-0.5, 0.0, 0.5)]),
    'perturbation': (['R_g_1'], [{'R_g_1': 3.15}, {'R_g_1': 2.85}]),
    'multiparam': (['dVth_1', 'R_g_9'], [{'dVth_1': a, 'R_g_9': b} for a in (0.0, 0.5) for b in (2.0, 3.0)])}


@pytest.mark.parametrize('plot_name, sim_type', [(p.name, t) for p in W.PLOTS for t in p.sim_types])
@pytest.mark.parametrize('edge', ['rise', 'fall', 'full'])
def test_every_plot_works(plot_name, sim_type, edge, make_v5_config, monkeypatch):
    monkeypatch.setattr(plt, 'show', lambda *a, **k: None)
    result = fake_result(make_v5_config(4), sim_type, *STUDIES[sim_type])
    args = {a.name: a for a in W.plot_args(result, plot_name)}
    if 'edge' not in args and edge != 'rise':
        pytest.skip('no edge argument')
    assert args['skip_branches'].choices == ['1', '2', '9', '10']
    W.launch_plot(result, plot_name, {'edge': edge, 'explicit_wfms': [], 'skip_branches': ['2']})
    assert plt.get_fignums()
    plt.close('all')


def test_edge_zoom_starts_at_the_gate_edge(make_v5_config):
    cfg = make_v5_config(4)
    edges = {(dev, edge): RP._edge_window(cfg, dev, edge)[0] for dev in ('1', 9) for edge in ('rise', 'fall')}
    assert edges == pytest.approx({('1', 'rise'): 29e-9, ('1', 'fall'): 10.030e-6,
                                   (9, 'rise'): 10.040e-6, (9, 'fall'): 19.961e-6})


# ==================== LTspice ====================
@pytest.mark.ltspice
def test_v5_sweep_in_ltspice(make_v5_config):
    cfg = make_v5_config(4)
    study = W.build_study('sweep', [{'param': 'dVth_1', 'start': '-0.5', 'stop': '0.5', 'points': '2', 'log': False}])
    result = W.run_study(W.V5_SIM_PATH, cfg, W.default_saved_traces(cfg), study)
    assert (result.ok, result.failed, result.total) == (3, 0, 3)
    base, low, high = (e['meas results'] for e in result.meas_res.values())
    assert set(base) == {f'x{i}_{m}' for i in (1, 2, 9, 10) for m in
                         ('rms_i', 'e_on', 'e_off', 'e_loss', 'p_loss', 'vds_pk', 'vgs_pk', 'maxtj_on', 'maxtj_off',
                          'cond_ratio')}
    assert base['x1_e_on'] == pytest.approx(base['x2_e_on'], rel=0.02)  # equal devices share equally
    assert low['x1_e_on'] > base['x1_e_on'] > high['x1_e_on']  # the lower threshold turns on first
    assert low['x2_e_on'] < base['x2_e_on'] < high['x2_e_on']
    wfm = next(iter(result.meas_res.values()))['waveforms']
    period = wfm['time'] <= 20e-6
    energy = np.trapezoid(wfm['p_loss_1'][period], wfm['time'][period])
    assert energy == pytest.approx(base['x1_e_loss'], rel=0.03)
