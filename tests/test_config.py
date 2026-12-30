"""Config files, value parsing, validation and study setup. No test here runs LTspice."""
import copy
import re

import pytest

import SimWorkflow as W
from SimConfiguration import LtSimConfiguration

GLOBALS = {'V_DC': 100, 'I_DC': 10}
# Defaults of one device, without the '_<i>' suffix. HEMT values are those of the EPC2305 .subckt.
DEVICE = {
    'dev': 'EPC2305', 'Q_Tj': 25,
    'R_drain': 1e-3, 'L_drain': 1e-9, 'R_source': 1e-3, 'L_source': 1e-9, 'R_pcb_branch': 1e-3,
    'Lg_uncommon': 2.5e-9, 'L_common_source': 2e-10, 'R_driver': 1e-3, 'R_g': 1,
    'Vdrv_off': 0, 'Vdrv_on': 5, 'Vdrive_delay': 1e-9, 'tdrv_rise': 1e-9, 'tdrv_fall': 1e-9,
    'T_sw': 1e-5, 'D_on': 0.5,
    'A1': 0.02013, 'k2': 1.852, 'k3': 0.09, 'rpara': 0.001495,
    'aITc': 0.003574, 'arTc': -0.00532, 'k2Tc': 0.0005509, 'rg_value': 0.5,
}
NUMERIC_NAMES = {'V_DC', 'I_DC'} | (set(DEVICE) - {'dev'})


def expected_config(n_devices):
    cfg = {**GLOBALS, 'N_devices': n_devices}
    for i in range(1, n_devices + 1):
        cfg.update({f'{name}_{i}': value for name, value in DEVICE.items()})
    return cfg


def base_name(key):
    return re.sub(r'_\d+$', '', key)


# ==================== Config files ====================
@pytest.mark.parametrize('n', [4, 8])
def test_default_config_values(n):
    assert W.build_default_base_config(n, W.V4_SIM_PATH) == expected_config(n)


@pytest.mark.parametrize('n', [4, 8])
def test_json_config_equals_default(repo_root, n):
    path = repo_root / '01 Code' / 'configs' / f'base_config_{n}dev.json'
    cfg = W.load_base_config(path)
    assert cfg == W.build_default_base_config(n, W.V4_SIM_PATH)
    assert cfg == expected_config(n)


@pytest.mark.parametrize('n', [4, 8])
def test_save_load_round_trip(repo_root, tmp_path, n):
    original = W.load_base_config(repo_root / '01 Code' / 'configs' / f'base_config_{n}dev.json')
    W.save_base_config(original, tmp_path / 'cfg.json')
    loaded = W.load_base_config(tmp_path / 'cfg.json')
    assert loaded == original
    assert list(loaded) == list(original)
    assert [type(v) for v in loaded.values()] == [type(v) for v in original.values()]


# ==================== Units, tolerances and names ====================
def test_every_numeric_parameter_has_unit_and_tolerance(make_config):
    cfg = make_config(8)
    names = {base_name(k) for k, v in cfg.items() if isinstance(v, (int, float)) and k != 'N_devices'}
    assert names == NUMERIC_NAMES
    assert sorted(names - set(W.PARAM_UNITS)) == []
    assert sorted(names - set(W.DEFAULT_TOLERANCES)) == []


HEMT_NAMES = [
    ('k_gm_factor_1', 'A1_1'), ('Vgs_th_1', 'k2_1'), ('Vgs_th_k_corner_2', 'k3_2'), ('Rds_on_base_3', 'rpara_3'),
    ('gm_Tc_4', 'aITc_4'), ('Rds_on_Tc_5', 'arTc_5'), ('Vgs_th_Tc_8', 'k2Tc_8'), ('Rgate_int_10', 'rg_value_10'),
]


@pytest.mark.parametrize('friendly, spice', HEMT_NAMES)
def test_display_name_and_config_key_are_inverses(friendly, spice):
    assert W.display_name(spice) == friendly
    assert W.config_key(friendly) == spice
    assert W.config_key(W.display_name(spice)) == spice
    assert W.display_name(W.config_key(friendly)) == friendly


@pytest.mark.parametrize('key', ['R_drain_1', 'L_common_source_2', 'Q_Tj_3', 'V_DC', 'I_DC'])
def test_non_hemt_names_are_unchanged(key):
    assert W.display_name(key) == key
    assert W.config_key(key) == key


# ==================== parse_config_values ====================
def test_parse_engineering_notation_and_types(make_config):
    raw = {'V_DC': ' 48 ', 'N_devices': '4', 'dev_1': ' EPC2305 ', 'Lg_uncommon_1': '2.5n',
           'L_common_source_1': '200p', 'R_g_1': '2.5', 'D_on_1': '0.25'}
    cfg = W.parse_config_values(raw, make_config())
    assert cfg['Lg_uncommon_1'] == pytest.approx(2.5e-9, rel=1e-12)
    assert cfg['L_common_source_1'] == pytest.approx(2e-10, rel=1e-12)
    assert cfg['dev_1'] == 'EPC2305'
    assert cfg['V_DC'] == 48 and type(cfg['V_DC']) is int
    assert cfg['N_devices'] == 4 and type(cfg['N_devices']) is int
    # A fraction typed into an int field is kept, not truncated
    assert cfg['R_g_1'] == 2.5
    assert cfg['D_on_1'] == 0.25


@pytest.mark.parametrize('text', ['abc', '', None])
def test_parse_error_names_the_key(make_config, text):
    with pytest.raises(ValueError, match="'Lg_uncommon_3'"):
        W.parse_config_values({'V_DC': '100', 'Lg_uncommon_3': text if text is not None else 'n2.5'},
                              make_config())


# ==================== validate_base_config ====================
@pytest.mark.parametrize('n', [1, 4, 10])
def test_validate_accepts_defaults(make_config, n):
    W.validate_base_config(make_config(n))


@pytest.mark.parametrize('n', [0, 11])
def test_validate_rejects_device_count(make_config, n):
    with pytest.raises(ValueError, match="N_devices must be between 1 and 10"):
        W.validate_base_config(make_config(4, N_devices=n))


@pytest.mark.parametrize('key', ['R_g_2', 'dev_3', 'k2_4'])
def test_validate_rejects_missing_key(make_config, key):
    cfg = make_config()
    del cfg[key]
    with pytest.raises(ValueError, match=f"no entries for: {key}"):
        W.validate_base_config(cfg)


def test_validate_rejects_config_made_for_fewer_devices(make_config):
    with pytest.raises(ValueError, match="Load a config made for 8 devices"):
        W.validate_base_config(make_config(4, N_devices=8))


def test_validate_rejects_unknown_model(make_config):
    with pytest.raises(ValueError, match="'EPC9999' not found"):
        W.validate_base_config(make_config(4, dev_2='EPC9999'))


@pytest.mark.parametrize('key', ['R_drain_1', 'R_g_4', 'R_driver_2', 'rpara_3', 'rg_value_1'])
def test_validate_rejects_zero_ohm(make_config, key):
    with pytest.raises(ValueError, match=f"0 Ω resistors: {key}"):
        W.validate_base_config(make_config(4, **{key: 0}))


# ==================== build_study ====================
def sweep_row(param, start='1', stop='2', points='3', log=False):
    return {'param': param, 'start': start, 'stop': stop, 'points': points, 'log': log}


def perturb_row(param, amount='0.1', mode='rel'):
    return {'param': param, 'amount': amount, 'mode': mode}


@pytest.mark.parametrize('sim_type', ['sweep', 'perturbation', 'multiparam'])
@pytest.mark.parametrize('rows', [[], [{'param': ''}]])
def test_build_study_rejects_no_rows(sim_type, rows):
    with pytest.raises(ValueError, match="at least one parameter"):
        W.build_study(sim_type, rows)


@pytest.mark.parametrize('sim_type, row', [('sweep', sweep_row('R_g_1')), ('perturbation', perturb_row('R_g_1')),
                                           ('multiparam', sweep_row('R_g_1'))])
def test_build_study_rejects_duplicates(sim_type, row):
    with pytest.raises(ValueError, match="only be selected once"):
        W.build_study(sim_type, [row, dict(row)])


@pytest.mark.parametrize('params', [['R_g_1'], ['R_g_1', 'R_g_2', 'R_g_3']])
def test_build_study_rejects_2param_without_two(params):
    with pytest.raises(ValueError, match="exactly two parameters"):
        W.build_study('multiparam', [sweep_row(p) for p in params])


@pytest.mark.parametrize('sim_type', ['sweep', 'multiparam'])
@pytest.mark.parametrize('points', ['1', '0'])
def test_build_study_rejects_too_few_points(sim_type, points):
    rows = [sweep_row('R_g_1', points=points), sweep_row('R_g_2')]
    with pytest.raises(ValueError, match="points must be >= 2"):
        W.build_study(sim_type, rows)


@pytest.mark.parametrize('param', ['R_g_1', 'Rds_on_base_1'])
@pytest.mark.parametrize('start, stop', [('0', '2'), ('1', '0')])
def test_build_study_rejects_zero_ohm_limits(param, start, stop):
    with pytest.raises(ValueError, match="0 Ω"):
        W.build_study('sweep', [sweep_row(param, start=start, stop=stop)])


def test_build_study_allows_zero_limit_without_ohm():
    study = W.build_study('sweep', [sweep_row('Vdrv_off_1', start='0', stop='-2')])
    assert study.sweeps == [('Vdrv_off_1', 0.0, -2.0, 3, False)]


@pytest.mark.parametrize('k', ['0', '1', '-0.05', '1.5', 'nan', 'abc'])
def test_build_study_rejects_perturbation_outside_0_to_1(k):
    with pytest.raises(ValueError, match="Perturbation"):
        W.build_study('perturbation', [perturb_row('R_g_1')], k)


def test_build_study_stores_config_keys():
    study = W.build_study('perturbation', [perturb_row('Vgs_th_1', '0.2', 'abs')], '0.1')
    assert study.perturbations == [('k2_1', 0.2, 'abs')]
    assert study.k_perturb == 0.1

    study = W.build_study('multiparam', [sweep_row('Vgs_th_1'), sweep_row('L_drain_2', '1n', '2n', '4', True)])
    assert [s[0] for s in study.sweeps] == ['k2_1', 'L_drain_2']
    assert study.sweeps[1][1:] == (pytest.approx(1e-9), pytest.approx(2e-9), 4, True)


# ==================== Run order and count ====================
def configure(base, study):
    """Same set-up as run_study, without LTspice. returns: (sim_config, [(cfg, changes), ...])"""
    sim_config = LtSimConfiguration()
    sim_config.base_cnfg_dict = copy.deepcopy(base)
    W._configure(sim_config, study)
    return sim_config, list(sim_config.yield_cnfgs_sequentially(iter_type=study.sim_type))


def test_sweep_order_linear_and_log(make_config):
    base = make_config()
    study = W.build_study('sweep', [sweep_row('R_g_1', '1', '3', '3'),
                                    sweep_row('L_drain_2', '1n', '100n', '3', True)])
    sim_config, runs = configure(base, study)
    changes = [c for _, c in runs]

    assert len(runs) == 7
    assert runs[0] == (base, {})
    assert [list(c) for c in changes[1:]] == [['R_g_1']] * 3 + [['L_drain_2']] * 3
    assert [c['R_g_1'] for c in changes[1:4]] == pytest.approx([1, 2, 3])
    assert [c['L_drain_2'] for c in changes[4:]] == pytest.approx([1e-9, 1e-8, 1e-7], rel=1e-9, abs=0)
    for cfg, change in runs[1:]:
        assert cfg == {**base, **change}
    assert sim_config.params_to_plot == ['R_g_1', 'L_drain_2']
    assert sim_config.base_cnfg_dict == base


def test_perturbation_order_plus_then_minus(make_config):
    base = make_config()
    study = W.build_study('perturbation', [perturb_row('R_g_1'), perturb_row('Vgs_th_2'),
                                           perturb_row('Rds_on_Tc_3')], '0.1')
    sim_config, runs = configure(base, study)

    assert len(runs) == 7
    assert runs[0] == (base, {})
    assert [list(c) for _, c in runs[1:]] == [['R_g_1'], ['R_g_1'], ['k2_2'], ['k2_2'], ['arTc_3'], ['arTc_3']]
    values = [next(iter(c.values())) for _, c in runs[1:]]
    # arTc is negative: '+' is base + k * |base|
    assert values == pytest.approx([1.1, 0.9, 2.0372, 1.6668, -0.004788, -0.005852])
    assert runs[1][0] == {**base, 'R_g_1': values[0]}
    assert runs[3][0] == {**base, 'k2_2': values[2], 'dev_2': 'EPC2305_2'}
    assert sim_config.base_cnfg_dict == base


def test_multiparam_full_grid(make_config):
    base = make_config()
    study = W.build_study('multiparam', [sweep_row('R_g_1', '1', '3', '3'), sweep_row('Vgs_th_2', '1.5', '2', '2')])
    sim_config, runs = configure(base, study)

    assert len(runs) == 7
    assert runs[0] == (base, {})
    grid = [(c['R_g_1'], c['k2_2']) for _, c in runs[1:]]
    assert grid == [(1, 1.5), (1, 2), (2, 1.5), (2, 2), (3, 1.5), (3, 2)]
    for cfg, change in runs[1:]:
        assert cfg == {**base, **change, 'dev_2': 'EPC2305_2'}
    assert sim_config.params_to_plot == ['R_g_1', 'k2_2']
    assert sim_config.base_cnfg_dict == base


# ==================== _configure, tolerances, timeout ====================
@pytest.mark.parametrize('param, key, shown', [('Vdrv_off_1', 'Vdrv_off_1', 'Vdrv_off_1'),
                                               ('Vgs_th_2', 'k2_2', 'Vgs_th_2')])
def test_configure_refuses_to_perturb_a_zero_base(make_config, param, key, shown):
    study = W.build_study('perturbation', [perturb_row(param)])
    with pytest.raises(ValueError, match=f"{shown} is 0 in the base config"):
        configure(make_config(4, **{key: 0}), study)


def test_relative_tolerances(make_config):
    study = W.Study('perturbation', perturbations=[('R_g_1', 0.01, 'rel'), ('Q_Tj_2', 10, 'abs'),
                                                   ('arTc_3', 0.000532, 'abs'), ('Vgs_th_4', 0.1, 'rel')])
    assert W._relative_tolerances(study, make_config()) == pytest.approx(
        {'R_g_1': 0.01, 'Q_Tj_2': 0.4, 'arTc_3': 0.1, 'k2_4': 0.1})


def test_relative_tolerances_empty_without_perturbations(make_config):
    assert W._relative_tolerances(W.Study('sweep'), make_config()) == {}


@pytest.mark.parametrize('text, seconds', [('30', 30), (' 2.5 ', 2.5), ('1k', 1000), ('500m', 0.5)])
def test_parse_timeout(text, seconds):
    assert W.parse_timeout(text) == pytest.approx(seconds)


@pytest.mark.parametrize('text, message', [('0', "greater than 0"), ('-5', "greater than 0"),
                                           ('abc', "not a number"), ('', "not a number")])
def test_parse_timeout_rejects(text, message):
    with pytest.raises(ValueError, match=message):
        W.parse_timeout(text)
