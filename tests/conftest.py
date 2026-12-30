"""Shared pytest setup. No test here needs the STM32 board, and only tests marked 'ltspice' run LTspice."""
import copy
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use('Agg')  # before any pyplot import: no plot windows
import pytest

REPO_ROOT = Path(os.environ.get('ESA_REPO_ROOT') or Path(__file__).resolve().parent.parent)
for folder in ('01 Code', '03 PC GUI'):
    sys.path.insert(0, str(REPO_ROOT / folder))

import SimWorkflow as W  # noqa: E402
from PyLTSpice import AscEditor  # noqa: E402
from SimConfiguration import configuration_for  # noqa: E402


def pytest_addoption(parser):
    parser.addoption('--ltspice', action='store_true', help="also run the tests that start LTspice")


def pytest_configure(config):
    config.addinivalue_line('markers', 'ltspice: starts LTspice; only runs with --ltspice')


def pytest_collection_modifyitems(config, items):
    if not config.getoption('--ltspice'):
        for item in items:
            if 'ltspice' in item.keywords:
                item.add_marker(pytest.mark.skip(reason="needs --ltspice"))


@pytest.fixture(scope='session')
def repo_root():
    return REPO_ROOT


@pytest.fixture(autouse=True)
def isolated_outputs(tmp_path, monkeypatch):
    """Nothing is written to the repo's temp/ or results/. (Plots go to ./plots of the CWD: see launch_plot.)"""
    monkeypatch.setattr(W, 'OUTPUT_DIR', tmp_path / 'temp')
    monkeypatch.setattr(W, 'RESULTS_DIR', tmp_path / 'results')
    (tmp_path / 'temp').mkdir()


@pytest.fixture
def make_config():
    """make_config(n_devices=4, **overrides) -> fresh V4 base config dict."""
    def _make(n_devices=4, **overrides):
        return {**W.build_default_base_config(n_devices, W.V4_SIM_PATH), **overrides}
    return _make


@pytest.fixture
def make_v5_config():
    """make_v5_config(n_devices=4, **overrides) -> fresh V5 base config dict."""
    def _make(n_devices=4, **overrides):
        return {**W.build_default_base_config(n_devices, W.V5_SIM_PATH), **overrides}
    return _make


@pytest.fixture
def prepare(tmp_path):
    """prepare(base_config, changes=None, traces=None, sim_index=1) runs the real netlist steps of run_study,
    without LTspice. returns: .sim_config, .cfg, .netlist (AscEditor), .text (saved .asc), .out_dir"""
    if str(W.LIB_DIR) not in AscEditor.custom_lib_paths:
        AscEditor.set_custom_library_paths(*AscEditor.custom_lib_paths, str(W.LIB_DIR))

    def _prepare(base_config, changes=None, traces=None, sim_index=1):
        n = int(base_config['N_devices'])
        out_dir = tmp_path / 'temp'
        sim_config = configuration_for(base_config)(copy.deepcopy(base_config), str(out_dir))
        sim_config.N_devices = n
        cfg = sim_config._config_with(changes or {})
        netlist = AscEditor(str(W.default_sim_path(base_config)))
        sim_config.prepare_netlist_for_sim(new_cnfg=cfg, netlist=netlist, sim_index=sim_index)
        traces = W.default_saved_traces(base_config) if traces is None else traces
        sim_config.define_selective_saving({t: t for t in traces}, netlist)
        asc = out_dir / f'prepared_{sim_index}.asc'
        netlist.save_netlist(str(asc))
        return SimpleNamespace(sim_config=sim_config, cfg=cfg, netlist=netlist, out_dir=out_dir,
                               text=asc.read_text(encoding='utf-8', errors='replace'))
    return _prepare
