"""Per-device HEMT model variants: reading the library and writing the modified .subckt files."""
import pytest
from SimConfiguration import LtSimConfiguration

LIB_PARTS = ('02 Simulations', '00 ComonLibs', 'EPCGaNLibrary.lib')

EPC2305_PARAMS = {
    'A1': 2.013e-02,       # written as {2.013e-02*aWg}
    'k2': 1.852,
    'k3': 0.09,
    'rpara': 1.495e-03,
    'aITc': 3.574e-03,     # this and the next two are on a '+' line
    'arTc': -5.320e-03,
    'k2Tc': 5.509e-04,
    'rg_value': 0.5,       # last '+' line
}

# param: (new value, assignment in the library, assignment expected in the variant)
ONE_PARAM_CHANGES = {
    'A1': (0.025, 'A1={2.013e-02*aWg}', 'A1={0.025*aWg}'),
    'k2': (2.0, 'k2=1.852e+00', 'k2=2.0'),
    'k3': (0.1, 'k3=9.000e-02', 'k3=0.1'),
    'rpara': (0.002, 'rpara=1.495e-03', 'rpara=0.002'),
    'aITc': (0.004, 'aITc=3.574e-03', 'aITc=0.004'),
    'arTc': (-0.006, 'arTc=-5.320e-03', 'arTc=-0.006'),
    'k2Tc': (0.0006, 'k2Tc=5.509e-04', 'k2Tc=0.0006'),
    'rg_value': (0.7, 'rg_value=0.5', 'rg_value=0.7'),
}


@pytest.fixture
def lib_path(repo_root):
    return repo_root.joinpath(*LIB_PARTS)


def subckt_block(lib_path, name):
    """The lines from '.subckt <name>' to its '.ends', read without the application code."""
    lines = lib_path.read_text(encoding='utf-8').splitlines()
    start = next(i for i, line in enumerate(lines) if line.split()[:2] == ['.subckt', name])
    end = next(i for i in range(start, len(lines)) if lines[i].startswith('.ends'))
    return '\n'.join(lines[start:end + 1])


def variant_files(prepared):
    return sorted(p.name for p in prepared.out_dir.glob('*.lib'))


def test_epc2305_params_read_from_library():
    params, _ = LtSimConfiguration().get_hemt_parameters_from_lib('EPC2305')['EPC2305']
    assert params == EPC2305_PARAMS


@pytest.mark.parametrize('param', list(ONE_PARAM_CHANGES))
def test_one_param_change_alters_only_that_value_and_the_name(param, make_config, prepare, lib_path):
    value, old, new = ONE_PARAM_CHANGES[param]
    original = subckt_block(lib_path, 'EPC2305')
    assert original.count(old) == 1

    r = prepare(make_config(), {f'{param}_1': value})

    expected = original.replace('.subckt EPC2305 ', '.subckt EPC2305_1 ').replace(old, new)
    written = (r.out_dir / 'ParGan_V4_1_EPC2305_1.lib').read_text(encoding='utf-8')
    assert written.rstrip('\n') == expected


def test_two_params_on_one_device_share_one_variant(make_config, prepare):
    r = prepare(make_config(), {'k2_2': 2.0, 'rpara_2': 0.002})

    assert variant_files(r) == ['ParGan_V4_1_EPC2305_2.lib']
    text = (r.out_dir / 'ParGan_V4_1_EPC2305_2.lib').read_text(encoding='utf-8')
    assert 'k2=2.0 ' in text
    assert 'rpara=0.002' in text


def test_changes_on_two_devices_give_two_variants(make_config, prepare):
    r = prepare(make_config(), {'k2_1': 2.0, 'k2_3': 1.5})

    assert variant_files(r) == ['ParGan_V4_1_EPC2305_1.lib', 'ParGan_V4_1_EPC2305_3.lib']
    first = (r.out_dir / 'ParGan_V4_1_EPC2305_1.lib').read_text(encoding='utf-8')
    third = (r.out_dir / 'ParGan_V4_1_EPC2305_3.lib').read_text(encoding='utf-8')
    assert 'k2=2.0 ' in first and 'k2=1.5 ' not in first
    assert 'k2=1.5 ' in third and 'k2=2.0 ' not in third


def test_file_name_lib_line_and_dev_name_agree(make_config, prepare):
    r = prepare(make_config(), {'k2_3': 2.0}, sim_index=7)

    assert r.cfg['dev_3'] == 'EPC2305_3'
    assert [r.cfg[f'dev_{i}'] for i in (1, 2, 4)] == ['EPC2305'] * 3
    assert variant_files(r) == ['ParGan_V4_7_EPC2305_3.lib']
    assert '.lib ParGan_V4_7_EPC2305_3.lib' in r.text
    assert '.param dev_3="EPC2305_3"' in r.text
    variant = (r.out_dir / 'ParGan_V4_7_EPC2305_3.lib').read_text(encoding='utf-8')
    assert variant.startswith('.subckt EPC2305_3 ')


def test_base_run_creates_no_variant(make_config, prepare):
    r = prepare(make_config())

    assert variant_files(r) == []
    assert '.lib ParGan_V4' not in r.text
    assert [r.cfg[f'dev_{i}'] for i in range(1, 5)] == ['EPC2305'] * 4


def test_source_library_is_left_byte_identical(make_config, prepare, lib_path):
    before = lib_path.read_bytes()

    prepare(make_config(), {'A1_1': 0.025, 'k2_2': 2.0})

    assert lib_path.read_bytes() == before


def test_unknown_model_is_named_in_the_error(make_config, prepare):
    message = r"HEMT model 'EPC9999' not found in the library file"
    with pytest.raises(ValueError, match=message):
        LtSimConfiguration().check_hemt_models(['EPC2305', 'EPC9999'])
    with pytest.raises(ValueError, match=message):
        LtSimConfiguration().get_hemt_parameters_from_lib('EPC9999')
    unknown = make_config(**{f'dev_{i}': 'EPC9999' for i in range(1, 5)})
    with pytest.raises(ValueError, match=message):
        prepare(unknown, {'k2_1': 2.0})


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="reset_and_trim_netlist builds every variant from the last device's model")
def test_variant_is_built_from_its_own_devices_model(make_config, prepare):
    r = prepare(make_config(2, dev_1='EPC2001', dev_2='EPC2305'), {'k2_1': 2.0})

    assert r.cfg['dev_1'] == 'EPC2001_1'
    variant = (r.out_dir / 'ParGan_V4_1_EPC2001_1.lib').read_text(encoding='utf-8')
    assert 'aWg=1077 ' in variant        # EPC2001 die size
    assert 'Wg=2194000' not in variant   # EPC2305 die size


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="HEMT params edited in the base config are ignored: variants only get the values "
                          "that differ from the base config")
@pytest.mark.parametrize('changes', [None, {'R_drain_2': 2e-3}], ids=['base_run', 'other_param_varied'])
def test_hemt_value_edited_in_base_config_is_simulated(changes, make_config, prepare):
    r = prepare(make_config(k2_2=2.4), changes)

    assert r.cfg['dev_2'] == 'EPC2305_2'
    variant = (r.out_dir / 'ParGan_V4_1_EPC2305_2.lib').read_text(encoding='utf-8')
    assert 'k2=2.4 ' in variant
