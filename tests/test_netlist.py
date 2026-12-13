"""Netlist preparation: part trimming, .save/.meas lines, PULSE/B/.param values and node scanning.
Uses the real schematic and netlist steps; LTspice is never started. Expected values are written out by hand."""
import re

import pytest
from spicelib.editor.base_editor import scan_eng

import SimWorkflow as W

DEVICE_COUNTS = [1, 2, 4, 8, 10]
MEAS_NAMES = ['rms_i', 'E_on', 'E_off', 'vds_pk', 'vgs_pk', 'MaxTj_on', 'MaxTj_off', 'cond_ratio']


# ---------------------------------------------------------------- helpers
def directives(text):
    """SPICE directive lines of a saved .asc ('TEXT ... !<directive>')."""
    found = []
    for line in text.splitlines():
        if line.startswith('TEXT ') and '!' in line:
            found += line.split('!', 1)[1].split('\\n')
    return found


def parts(text):
    """{InstName: {'symbol': ..., 'Value': ..., ...}} of every part in a saved .asc."""
    found, symbol, attrs = {}, None, {}
    for line in text.splitlines() + ['SYMBOL end']:
        if line.startswith('SYMBOL '):
            if 'InstName' in attrs:
                found[attrs['InstName']] = {'symbol': symbol, **attrs}
            symbol, attrs = line.split()[1], {}
        elif line.startswith('SYMATTR '):
            _, key, value = line.split(' ', 2)
            attrs[key] = value.strip()
    return found


def meas_lines(text):
    return [d for d in directives(text) if d.lower().startswith('.meas ')]


def saved_traces(text):
    return {d.split(None, 1)[1].strip().lower() for d in directives(text) if d.lower().startswith('.save ')}


def meas_traces(text):
    """Every trace used by a .meas line, lower case. V(a,b) counts as V(a) and V(b)."""
    return {f'{kind}({node.strip()})'.lower()
            for line in meas_lines(text)
            for kind, nodes in re.findall(r'\b([VIvi])\(([^)]*)\)', line)
            for node in nodes.split(',')}


def number(text):
    try:
        return float(text)
    except ValueError:
        return float(scan_eng(text))


# ---------------------------------------------------------------- trimming
@pytest.mark.parametrize('n', DEVICE_COUNTS)
def test_only_the_parts_of_n_devices_remain(n, make_config, prepare):
    names = set(parts(prepare(make_config(n)).text))

    def matching(pattern):
        return {name for name in names if re.fullmatch(pattern, name)}

    branch_resistors = {1: set(),
                        2: {'R_12'},
                        4: {'R_12', 'R_23', 'R_34'},
                        8: {'R_12', 'R_23', 'R_34', 'R_45', 'R_56', 'R_67', 'R_78'},
                        10: {'R_12', 'R_23', 'R_34', 'R_45', 'R_56', 'R_67', 'R_78', 'R_89', 'R_910'}}[n]
    numbers = range(1, n + 1)
    assert matching(r'X\d+') == {f'X{i}' for i in numbers}
    assert matching(r'XG\d+') == {f'XG{i}' for i in numbers}
    assert matching(r'Vgdrv\d+') == {f'Vgdrv{i}' for i in numbers}
    assert matching(r'R\d+') == {f'R{i}' for i in numbers}
    assert matching(r'R_\d+') == branch_resistors


# ---------------------------------------------------------------- .save / .meas traces
@pytest.mark.parametrize('selection', ['default', ['V(G1)']], ids=['default', 'one_trace'])
@pytest.mark.parametrize('n', DEVICE_COUNTS)
def test_every_meas_trace_is_saved(n, selection, make_config, prepare):
    result = prepare(make_config(n), traces=None if selection == 'default' else selection)
    used = meas_traces(result.text)
    assert {f'v(d{n})', f'v(s{n})', f'i(x{n}:l_drain)'} <= used  # guards against an empty parse
    assert used - saved_traces(result.text) == set()


@pytest.mark.parametrize('n', DEVICE_COUNTS)
def test_trace_names_exist_in_the_schematics(n, make_config, prepare, repo_root):
    libs = repo_root / '02 Simulations' / '00 ComonLibs'
    top = (repo_root / '02 Simulations' / '02 ParallelGaN' / 'ParGan_V4.asc').read_text(errors='ignore')

    def labels(text):
        return {m.lower() for m in re.findall(r'^FLAG\s+\S+\s+\S+\s+(\S+)', text, re.MULTILINE)}

    cells = {}
    for prefix, symbol in (('x', 'hemt_cell_V2'), ('xg', 'gate_cell_V1')):
        text = (libs / f'{symbol}.asc').read_text(errors='ignore')
        cells[prefix] = (symbol, labels(text), {name.lower() for name in parts(text)})

    top_labels = labels(top)
    top_parts = {name.lower(): part['symbol'] for name, part in parts(top).items()}

    result = prepare(make_config(n))
    names = (meas_traces(result.text) | saved_traces(result.text)
             | {t.lower() for t in W.default_saved_traces(n)}
             | {t.lower() for t in W.scan_asc_nodes(W.DEFAULT_SIM_PATH, n)})

    unknown = []
    for name in sorted(names):
        kind, inner = re.fullmatch(r'([vi])\((.*)\)', name).groups()
        if ':' not in inner:
            ok = kind == 'v' and inner in top_labels
        else:
            instance, internal = inner.split(':', 1)
            prefix = re.fullmatch(r'(xg|x)\d+', instance).group(1)
            symbol, cell_labels, cell_parts = cells[prefix]
            ok = (top_parts.get(instance) == symbol
                  and internal in (cell_labels if kind == 'v' else cell_parts))
        if not ok:
            unknown.append(name)
    assert unknown == []


# ---------------------------------------------------------------- .meas names
def assert_meas_names(text, n):
    names = [line.split()[1] for line in meas_lines(text)]
    assert sorted(names) == sorted(f'X{i}_{m}' for i in range(1, n + 1) for m in MEAS_NAMES)


@pytest.mark.parametrize('n', DEVICE_COUNTS)
def test_meas_names_also_on_a_reused_netlist(n, make_config, prepare):
    result = prepare(make_config(n))
    assert_meas_names(result.text, n)

    cfg = result.sim_config._config_with({})
    result.sim_config.prepare_netlist_for_sim(new_cnfg=cfg, netlist=result.netlist, sim_index=2)
    traces = W.default_saved_traces(n)
    result.sim_config.define_selective_saving({t: t for t in traces}, result.netlist)
    second = result.out_dir / 'second.asc'
    result.netlist.save_netlist(str(second))
    text = second.read_text(encoding='utf-8', errors='replace')

    assert_meas_names(text, n)
    saves = [d for d in directives(text) if d.lower().startswith('.save ')]
    assert len(saves) == len(set(saves))
    assert len([d for d in directives(text) if d.lower().startswith('.tran')]) == 1


# ---------------------------------------------------------------- .meas windows
# Times in µs. Default: T_sw 10 µs, D_on 0.5, delay 1 ns, edges 1 ns, loss tail 125 ns.
# Changed: T_sw 2 µs, D_on 0.2, delay 20 ns, edges 1 ns, loss tail 10 ns.
WINDOWS = {
    'default': ({}, 20.0, {
        'E_on': (10.001, 10.127), 'E_off': (15.001, 15.127),
        'vds_pk': (15.001, 17.501), 'vgs_pk': (10.001, 12.502),
        'MaxTj_on': (10.001, 10.501), 'MaxTj_off': (15.001, 15.501),
        'rms_i': (10.001, 12.501)}),
    'changed': ({'T_sw': 2e-6, 'D_on': 0.2, 'Vdrive_delay': 20e-9}, 4.0, {
        'E_on': (2.020, 2.031), 'E_off': (2.420, 2.431),
        'vds_pk': (2.420, 3.220), 'vgs_pk': (2.020, 2.221),
        'MaxTj_on': (2.020, 2.520), 'MaxTj_off': (2.420, 2.920),
        'rms_i': (2.020, 2.220)}),
}


@pytest.mark.parametrize('case', WINDOWS)
def test_meas_windows(case, make_config, prepare):
    overrides, tran_us, expected = WINDOWS[case]
    cfg = make_config(4)
    for name, value in overrides.items():
        cfg.update({f'{name}_{i}': value for i in range(1, 5)})
    text = prepare(cfg).text

    (tran,) = [d for d in directives(text) if d.lower().startswith('.tran')]
    stop_us = number(tran.split()[1].rstrip('u'))
    assert stop_us == pytest.approx(tran_us)

    lines = {line.split()[1]: line for line in meas_lines(text)}
    for i in range(1, 5):
        for name, window in expected.items():
            line = lines[f'X{i}_{name}']
            patterns = [r'TD=', r'TD='] if name == 'rms_i' else [r'FROM ', r'TO ']
            found = re.findall(rf'(?:{"|".join(patterns)})([0-9.eE+-]+)u', line)
            times = [float(t) for t in found]
            assert times == pytest.approx(list(window), abs=1e-6), line
            assert max(times) < stop_us, line


@pytest.mark.parametrize('n, level', [(1, 0.5), (4, 0.125), (10, 0.05)])
def test_rms_current_thresholds(n, level, make_config, prepare):
    """5% of the per-device share of I_DC = 10 A, and 5% of V_DC = 100 V."""
    lines = [line for line in meas_lines(prepare(make_config(n)).text) if '_rms_i ' in line]
    assert len(lines) == n
    for line in lines:
        trig, targ = re.search(r'TRIG \S+?=(\S+) .*TARG \S+?=(\S+) ', line).groups()
        assert (float(trig), float(targ)) == pytest.approx((level, 5.0))


# ---------------------------------------------------------------- PULSE, B{i}, .param
# Per device: (Voff, Von, delay, rise, fall, on-plateau, period)
DEFAULT_PULSES = {i: (0, 5, 1e-9, 1e-9, 1e-9, 4.999e-6, 10e-6) for i in range(1, 5)}
CHANGED_OVERRIDES = {'Vdrv_off_2': -1.0, 'Vdrv_on_2': 6.0, 'Vdrive_delay_3': 4e-9,
                     'tdrv_rise_3': 2e-9, 'tdrv_fall_3': 4e-9, 'D_on_4': 0.3}
CHANGED_PULSES = {**DEFAULT_PULSES,
                  2: (-1, 6, 1e-9, 1e-9, 1e-9, 4.999e-6, 10e-6),
                  3: (0, 5, 4e-9, 2e-9, 4e-9, 4.997e-6, 10e-6),
                  4: (0, 5, 1e-9, 1e-9, 1e-9, 2.999e-6, 10e-6)}


@pytest.mark.parametrize('overrides, expected', [({}, DEFAULT_PULSES), (CHANGED_OVERRIDES, CHANGED_PULSES)],
                         ids=['default', 'changed'])
def test_gate_driver_pulses(overrides, expected, make_config, prepare):
    found = parts(prepare(make_config(4, **overrides)).text)
    for i, values in expected.items():
        command = found[f'Vgdrv{i}']['Value']
        args = re.fullmatch(r'PULSE\((.*)\)', command).group(1).split()
        assert [number(a) for a in args] == pytest.approx(list(values), rel=1e-5), command


@pytest.mark.parametrize('n', DEVICE_COUNTS)
def test_loss_source_expression(n, make_config, prepare):
    found = parts(prepare(make_config(n)).text)
    for i in range(1, n + 1):
        assert found[f'B{i}']['Value'] == (f'I=V(x{i}:hemt_s_nols)*-I(x{i}:L_common_source)'
                                           f'+V(g{i})*I(xg{i}:Lg_minusLcommonsrc)+V(d{i})*I(x{i}:R_drain)')


def test_param_lines_match_the_config(make_config, prepare):
    cfg = make_config(4, V_DC=48, I_DC=25.5, R_drain_2=3.3e-3, L_drain_3=1.23456e-9,
                      L_common_source_4=350e-12, Q_Tj_1=125)
    values = {}
    for line in directives(prepare(cfg).text):
        if line.lower().startswith('.param '):
            for key, value in re.findall(r'(\w+)\s*=\s*("[^"]*"|\{[^}]*\}|\S+)', line[len('.param '):]):
                assert key.lower() not in values, f'{key} is defined twice'
                values[key.lower()] = value
    for key, expected in cfg.items():
        written = values[key.lower()]
        if isinstance(expected, str):
            assert written.strip('"') == expected, key
        else:
            assert number(written) == pytest.approx(expected, rel=1e-5), key


# ---------------------------------------------------------------- node scan
@pytest.mark.parametrize('n', DEVICE_COUNTS)
def test_scan_asc_nodes_stops_at_n(n):
    traces = W.scan_asc_nodes(W.DEFAULT_SIM_PATH, n)
    assert set(W.default_saved_traces(n)) <= set(traces)
    indices = set()
    for trace in traces:
        match = re.search(r'\(X(\d+):', trace) or re.search(r'(\d+)\)$', trace)
        if match:
            indices.add(int(match.group(1)))
    assert indices == set(range(1, n + 1))


# ---------------------------------------------------------------- known bugs
@pytest.mark.xfail(strict=True, reason="Known bug: with different part numbers in one run, every modified copy "
                                       "is built from the last device's .subckt (reset_and_trim_netlist)")
def test_variant_is_built_from_its_own_part(make_config, prepare):
    result = prepare(make_config(2, dev_1='EPC2302'), changes={'k2_1': 2.0})
    (lib,) = result.out_dir.glob('*.lib')
    assert 'A1={1.698e-02*aWg}' in lib.read_text(encoding='utf-8')  # EPC2302; EPC2305 has 2.013e-02


@pytest.mark.xfail(strict=True, reason="Known bug: a HEMT model value edited in the base config makes no model "
                                       "copy, so the library value is simulated")
def test_hemt_value_edited_in_base_config_is_used(make_config, prepare):
    result = prepare(make_config(2, k2_2=2.0))
    assert result.cfg['dev_2'] == 'EPC2305_2'
