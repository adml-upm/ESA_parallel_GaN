import numpy as np
from itertools import product
from spicelib.editor import base_editor
import re
from pathlib import Path
import shutil

LOSS_EXPRESSION = "V(x{i}:hemt_s_nols)*-I(x{i}:L_common_source)+V(g{i})*I(xg{i}:Lg_minusLcommonsrc)+V(d{i})*I(x{i}:R_drain)"


class LtSimConfiguration:
    """ParGan_V4.asc: clamped inductive cell with N paralleled EPC devices.
    HalfBridgeConfiguration (below) is the version for ParGan_V5.asc."""
    MAX_DEVICES = 10  # HEMT branches drawn in the schematic
    RETRY_SOLVER = None  # LTspice solver used to repeat a run that failed to converge; None = no repeat

    @classmethod
    def device_indices(cls, n_devices: int) -> list[int]:
        """Schematic indices of the simulated devices."""
        return list(range(1, n_devices + 1))

    @classmethod
    def device_label(cls, i: int) -> str:
        return f'Device {i}'

    @classmethod
    def gate_edges(cls, cfg: dict, i: int) -> tuple[float, float]:
        """Start of the turn-on and turn-off gate edges of device i that are measured and plotted."""
        t_on = cfg[f"Vdrive_delay_{i}"] + cfg[f"T_sw_{i}"]
        return t_on, t_on + cfg[f"tdrv_rise_{i}"] + cfg[f"D_on_{i}"] * cfg[f"T_sw_{i}"]

    @classmethod
    def check_values(cls, cfg: dict):
        """Raises ValueError for values that this schematic cannot simulate."""
        cls().check_hemt_models([cfg[f'dev_{i}'] for i in cls.device_indices(int(cfg['N_devices']))
                                 if f'dev_{i}' in cfg])

    def __init__(self, base_config: dict = None, sim_output_folder: str = None):
        if base_config:
            self.base_cnfg_dict = base_config.copy()
        else:
            self.base_cnfg_dict = {}
        

        self.sim_output_folder = sim_output_folder

        self.N_devices = 4
        self.TOTAL_DRAWN_DEVICES = self.MAX_DEVICES

        self.config_ranges = {}
        self.perturb_params = {}
        self.params_to_plot = []
        self.default_k_perturb = 0.05  # standard 5% perturbation magnitude

        # HEMT library params
        # project root is parent of "01 Code" -> Path(__file__).resolve().parent.parent
        p = Path(__file__).resolve().parent.parent / "02 Simulations" / "00 ComonLibs" / "EPCGaNLibrary.lib"
        self.hemt_lib_path = str(p)
        # self.out_file_path = r"C:\Users\Alex\Documents\03 Projects\04 ESA parallel GaN\ESA_parallel_GaN\02 Simulations\00 ComonLibs\EPCGaNLibrary_modified.lib"
        self.epc_model_param_mapping = {
            # 'si': 'si',
            # 'so': 'so',
            # 'sr': 'sr',
            # 'aWg': 'aWg',
            # 'Wg': 'Wg',
            'k_gm_factor': 'A1',  # ∝ transconductance gm scaling factor
            'Vgs_th': 'k2',  # Gate threshold voltage
            'Vgs_th_k_corner': 'k3',  # Turn-on softness
            'Rds_on_base': 'rpara',  # Base Parasitic resistance
            # 'rpara_s_factor': 'rpara_s_factor', # Distributes Rdson to source and drain parasitics. Don't touch
            'gm_Tc': 'aITc',  # Temperature coeff for gm, reduces Id per °C increase. (care for polarity)
            'Rds_on_Tc': 'arTc',  # Temperature coeff for Rds_on. (care for polarity)
            'Vgs_th_Tc': 'k2Tc',  # Temp coeff for Vth
            # 'Channel_modulation_0': 'x0_0',
            # 'channel_modulation_0_temp_coef': 'x0_0_TC',
            # 'Channel_modulation_1': 'x0_1',
            # 'channel_modulation_1_temp_coef': 'x0_1_TC',
            'Rgate_int': 'rg_value',
        }
        self.inverse_epc_model_param_mapping = {v: k for k, v in self.epc_model_param_mapping.items()}

    def _is_epc_param(self, param_name: str, type: str='standard') -> bool:
        base_name = re.sub(r'_[0-9]+$', '', param_name)
        if type == 'standard':
            return base_name in self.epc_model_param_mapping.keys()
        elif type == 'spice':
            return base_name in self.epc_model_param_mapping.values()
        else:
            raise ValueError("type must be 'standard' or 'spice'")

    def add_param_sweep_with_range(self, param_name: str, range_vals: list, m_points: int=5, log_space:bool =False):
        if self._is_epc_param(param_name, type='standard'):
            stripped_param_name = param_name.rsplit('_', 1)
            param_name = '_'.join([self.epc_model_param_mapping[stripped_param_name[0]], stripped_param_name[-1]])

        if param_name in self.base_cnfg_dict:
            if not log_space:  # Default is linear space
                self.config_ranges[param_name] = [float(x) for x in np.linspace(range_vals[0], range_vals[1], m_points)]
            else:
                self.config_ranges[param_name] = [float(x) for x in np.geomspace(range_vals[0], range_vals[1], m_points)]
            self.params_to_plot.append(param_name)
        else:
            raise ValueError(f"Parameter {param_name} not in base configuration dictionary.")
        
    def add_param_perturbation(self, param_name: str, 
                               perturb_abs: float | None = None, 
                               perturb_rel: float | None = None):
        if self._is_epc_param(param_name, type='standard'):
            stripped_param_name = param_name.rsplit('_', 1)
            param_name = '_'.join([self.epc_model_param_mapping[stripped_param_name[0]], stripped_param_name[-1]])
        if param_name in self.base_cnfg_dict:
            if perturb_abs is not None and perturb_rel is not None:
                raise ValueError("Use either magnitude or percentage, not both")
            elif perturb_abs is None and perturb_rel is not None:  # relative perturbation
                perturbation = perturb_rel * abs(self.base_cnfg_dict[param_name])
            elif perturb_abs is not None and perturb_rel is None:  # absolute perturbation
                perturbation = perturb_abs
            else:  # default perturbation
                perturbation = self.default_k_perturb * abs(self.base_cnfg_dict[param_name])            
        else:
            raise ValueError(f"Parameter {param_name} not in base configuration dictionary.")
        
        self.perturb_params[param_name] = perturbation
        self.params_to_plot.append(param_name)
        
    def perturb_all_params(self):
        """Adds all base_cnfg_dict keys to params to be perturbed. Defaulte default_Kperturb is used as mag. """
        for param in self.base_cnfg_dict.keys():
            self.add_param_perturbation(param_name=param)

    def yield_cnfgs_sequentially(self, iter_type: str='sweep'):
        """Yields configurations one at a time based on the specified iteration type.
         iter_type: 
         'sweep' for single parameter sweeps,
         'perturbation' for single parameter perturbations,
         'multiparam' for a grid of all combinations of exactly two swept parameters.
        returns: Yields a tuple of (configuration_dict, changed_params_dict) for each configuration."""
        if self.base_cnfg_dict != {}:
            yield self.base_cnfg_dict, {}  # Yield the base configuration first

            if iter_type == 'sweep' and self.config_ranges != {}:
                for config, changed_params in self.single_param_sweep_generator():
                    yield config, changed_params
            elif iter_type == 'perturbation' and self.perturb_params != {}:
                for config, changed_params in self.single_param_perturbation_generator():
                    yield config, changed_params
            elif iter_type == 'multiparam' and self.config_ranges != {}:
                for config, changed_params, in self.multiparam_sweep_generator():
                    yield config, changed_params
            else:
                raise ValueError("Invalid iter_type or config. Choose from 'sweep', 'perturbation', or 'multiparam'.")
        else:
            raise ValueError("Base configuration dictionary is empty. Please set it before yielding configurations.")
        
    def _config_with(self, changes: dict):
        """Copy of the base config with changes applied. A device whose HEMT model param changes is
        pointed at its own model variant (dev_<i> = '<model>_<i>'), also when two of its params change."""
        config = self.base_cnfg_dict.copy()
        config.update(changes)
        for param_name in changes:
            if self._is_epc_param(param_name, type='spice'):
                subindex = param_name.rsplit('_', 1)[-1]
                config[f'dev_{subindex}'] = config[f'dev_{subindex}'].split('_')[0] + '_' + subindex
        return config

    def single_param_sweep_generator(self):
        """Generates configurations by sweeping one parameter at a time.
        returns: Yields a tuple of (configuration_dict, changed_params_dict) for each configuration."""
        for param_name, param_range in self.config_ranges.items():
            for param_value in param_range:
                changes = {param_name: param_value}
                yield self._config_with(changes), changes

    def single_param_perturbation_generator(self):
        """Generates configurations by perturbing one parameter at a time, first up and then down by the
        same magnitude, so the sensitivity can be taken as a central difference.
        returns: Yields a tuple of (configuration_dict, changed_params_dict) for each configuration."""
        for param_name, perturb_magnitude in self.perturb_params.items():
            for sign in (1, -1):
                changes = {param_name: self.base_cnfg_dict[param_name] + sign * perturb_magnitude}
                yield self._config_with(changes), changes

    def multiparam_sweep_generator(self):
        """Generates the grid of all combinations of the two parameters in config_ranges.
        returns: Yields a tuple of (configuration_dict, changed_params_dict) for each configuration."""
        if len(self.config_ranges) != 2:
            raise ValueError(f"multiparam needs exactly two swept parameters, got {len(self.config_ranges)}")
        (name_1, range_1), (name_2, range_2) = self.config_ranges.items()
        for value_1, value_2 in product(range_1, range_2):
            changes = {name_1: value_1, name_2: value_2}
            yield self._config_with(changes), changes
    
    def modify_hemt_device_count(self, N_devices: int):
        """Modifies the number of parallel HEMT devices in the base configuration."""
        self.N_devices = N_devices
        raise ValueError("Not yet implemented")
        self.base_cnfg_dict['self.N_devices'] = self.N_devices

    def _read_hemt_lib(self) -> str:
        try:
            return Path(self.hemt_lib_path).read_text(encoding='utf-8')
        except FileNotFoundError:
            raise ValueError(f"HEMT library file not found: {self.hemt_lib_path}") from None

    def _hemt_not_found(self, names) -> ValueError:
        return ValueError(f"HEMT model {', '.join(repr(n) for n in names)} not found in the library file "
                          f"{self.hemt_lib_path}. Check the model name (dev_<i>) or add its .subckt to that file.")

    def check_hemt_models(self, names):
        """Raises ValueError naming the models that have no .subckt in the library file.
        Case-insensitive, like LTspice."""
        in_lib = {m.lower() for m in re.findall(r'^\s*\.subckt\s+(\S+)', self._read_hemt_lib(),
                                                re.MULTILINE | re.IGNORECASE)}
        missing = [n for n in dict.fromkeys(names) if n.lower() not in in_lib]
        if missing:
            raise self._hemt_not_found(missing)

    def get_hemt_parameters_from_lib(self, hemt_name: str|list='EPC2305'):
        """Retrieves HEMT parameters from the library file.
        hemt_name: Name of the HEMT device in the library (e.g., 'EPC2305') or list of names.
        returns: Dictionary of HEMT parameters with their values."""

        if isinstance(hemt_name, str):
            hemt_name = [hemt_name]  # make it a list for uniform processing

        file_text = self._read_hemt_lib()

        all_hemt_params = {k: None for k in hemt_name}
        for hemt in hemt_name:
            # find the .subckt block for the requested hemt_name only (e.g. ".subckt EPC2305 gatein drainin sourcein ... .ends")
            device_block_re = re.compile(
                rf'^\s*\.subckt\s+({re.escape(hemt)})\s+gatein\s+drainin\s+sourcein\b(.*?^\s*\.ends\b)',
                re.DOTALL | re.MULTILINE | re.IGNORECASE)

            match = device_block_re.search(file_text)
            if not match or match.group(1) != hemt:
                raise self._hemt_not_found([hemt])
            device_definition_block = match.group(0)

            # collect logical .param lines (handle continuation lines starting with '+')
            param_line_matches = []
            lines = device_definition_block.splitlines()
            param_line_matches = []
            current = None
            param_re = re.compile(r'^\s*\.param\b(.*)$', re.IGNORECASE)
            cont_re = re.compile(r'^\s*\+(.*)$')

            for line in lines:
                m = param_re.match(line)
                if m:
                    if current is not None:
                        param_line_matches.append(current.strip())
                    current = m.group(1).strip()
                    continue

                cm = cont_re.match(line)
                if cm and current is not None:
                    current += ' ' + cm.group(1).strip()
                    continue

                # any other line ends the current .param logical line
                if current is not None:
                    param_line_matches.append(current.strip())
                current = None

            # parse key=value pairs from each logical .param line
            epc_model_params = {}
            for line in param_line_matches:
                parts = re.split(r'\s+', line)
                for part in parts:
                    if '=' in part:
                        k, v = part.split('=', 1)
                        epc_model_params[k.strip()] = v.strip()

            # return only parameters whose spice-names appear in the mapping values as floats
            NUM_RE = re.compile(r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?')
            filtered_config = {k: v for k, v in epc_model_params.items() if k in set(self.epc_model_param_mapping.values())}
            for k, v in filtered_config.items():
                try:
                    num_val = float(v)
                except ValueError:
                    m = NUM_RE.search(v[1:-1].strip() if v.startswith('{') and v.endswith('}') else v)
                    num_val = float(m.group(0))
                filtered_config[k] = num_val
            
            all_hemt_params[hemt] = (filtered_config, device_definition_block)  # add this hemt's params to results dict

        return all_hemt_params

    def generate_modif_device_models(self, orig_hemt_name: str='EPC2305', model_changes: dict=None):
        """
        model_changes: dict of {new_model_name: param_changes_dict}
        Each param_changes_dict is {param_spice_name: new_value}
        """
        if model_changes is None or model_changes == {}:
            return []  # Nothing to do

        # Read the original file and extract the original text
        lib_path = Path(self.hemt_lib_path)
        with open(lib_path, 'r', encoding='utf-8') as f:
            orig_lib_text = f.read()
        
        # Find the original device definition block
        device_block_re = re.compile(
            rf'^\s*\.subckt\s+({re.escape(orig_hemt_name)})\s+gatein\s+drainin\s+sourcein\b(.*?^\s*\.ends\b)',
            re.DOTALL | re.MULTILINE | re.IGNORECASE)
        match = device_block_re.search(orig_lib_text)
        if not match:
            raise self._hemt_not_found([orig_hemt_name])
        orig_device_definition_block = match.group(0)
        
        # For each new model, create a modified block and collect it
        modified_blocks = []
        for new_hemt_name, hemt_param_changes in model_changes.items():
            # Rename the device in the .subckt line to new_hemt_name
            subckt_name_re = re.compile(r'(^\s*\.subckt\s+)(\S+)', re.IGNORECASE | re.MULTILINE)
            def _rename_subckt(m):
                prefix, name = m.group(1), m.group(2)
                return prefix + new_hemt_name
            modif_dev_def_block = subckt_name_re.sub(_rename_subckt, orig_device_definition_block, count=1)
        
            # Apply parameter changes (reuse original logic)
            for param_spice_name in hemt_param_changes.keys():
                if not self._is_epc_param(param_spice_name, type='spice'):
                    continue    
                new_val_str = repr(hemt_param_changes[param_spice_name])
                pat = re.compile(r'(?<!\w)(' + re.escape(param_spice_name.rsplit('_', 1)[0]) + r')\s*=\s*(\{.*?\}|[^\s]+)', re.DOTALL | re.IGNORECASE)
                def _replace_assign(m):
                    lhs = m.group(1)
                    rhs = m.group(2)
                    number = re.match(r'\{?\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)', rhs)
                    if number and float(number.group(1)) == hemt_param_changes[param_spice_name]:
                        return m.group(0)
                    if rhs.startswith('{') and rhs.endswith('}'):
                        inner = rhs[1:-1]
                        m2 = re.match(r'\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)(.*)$', inner)
                        if m2:
                            rest = m2.group(2) or ''
                            rest = re.sub(r'\s+', '', rest)
                            return lhs + '={' + new_val_str + rest + '}'
                        return lhs + '={' + new_val_str + '}'
                    else:
                        return f"{lhs}={new_val_str}"
                modif_dev_def_block = pat.sub(_replace_assign, modif_dev_def_block)
        
            # Collect the modified block
            modified_blocks.append(modif_dev_def_block)
        
        return modified_blocks

    def update_netlist_params(self, new_cnfg: dict, netlist):
        # Update all params & sim command
        netlist.add_instruction(f".tran {2*max([new_cnfg[f"T_sw_{i}"] for i in range(1, self.N_devices + 1)])*1e6:.3}u")
        for k, v in sorted(new_cnfg.items()):
            if isinstance(v, str):
                # This can be removed when Nuno fixes the AscEditor issue with string params
                netlist.remove_Xinstruction(search_pattern=rf'^\.param\s+{k}\b')
                netlist.set_parameter(k, f'"{v}"')
            elif isinstance(v, float) or isinstance(v, int):
                netlist.set_parameter(k, v)
            else:
                raise ValueError(f"Unsure if parameter type is supported for {k}: {type(v)}")
            
        # Update gate driving voltage sources
        for i in range(1, self.N_devices + 1):
            new_cnfg[f"T_on_{i}"] = new_cnfg[f"D_on_{i}"] * new_cnfg[f"T_sw_{i}"]
            
            T_on_corr = new_cnfg[f"T_on_{i}"] - (new_cnfg[f"tdrv_rise_{i}"] + new_cnfg[f"tdrv_fall_{i}"]) / 2
            new_cnfg[f"T_on_corr_{i}"] = T_on_corr
            new_cnfg[f"T_off_{i}"] = new_cnfg[f"T_sw_{i}"] - new_cnfg[f"T_on_{i}"] - new_cnfg[f"tdrv_rise_{i}"] - new_cnfg[f"tdrv_fall_{i}"]
            new_cnfg[f"T_off_corr_{i}"] = new_cnfg[f"T_sw_{i}"] - T_on_corr
            driver_cmd = "PULSE({voff} {von} {d} {tr:.3}n {tf:.3}n {ton:.5}u {tsw:.5}u)".format(voff=new_cnfg[f"Vdrv_off_{i}"],
                                                                                            von=new_cnfg[f"Vdrv_on_{i}"],
                                                                                            d=new_cnfg[f"Vdrive_delay_{i}"],
                                                                                            tr=new_cnfg[f"tdrv_rise_{i}"] * 1e9,
                                                                                            tf=new_cnfg[f"tdrv_fall_{i}"] * 1e9,
                                                                                            ton=new_cnfg[f"T_on_corr_{i}"] * 1e6,
                                                                                            tsw=new_cnfg[f"T_sw_{i}"] * 1e6)
            netlist.set_component_value(f'Vgdrv{i}', driver_cmd)

        # Update Power Loss arb. curr. sources:
        for i in range(1, self.N_devices + 1):
            gan_loss_cmd = f"I=V(x{i}:hemt_s_nols)*-I(x{i}:L_common_source)+V(g{i})*I(xg{i}:Lg_minusLcommonsrc)+V(d{i})*I(x{i}:R_drain)"
            netlist.set_component_value(f'B{i}', gan_loss_cmd)

    def reset_and_trim_netlist(self, new_cnfg: dict, netlist, sim_index: int):
        # reset netlist due to removed hemts or changed params
        netlist.reset_netlist()
        # Adjust number of devices in the netlist
        for i in range(self.N_devices + 1, self.TOTAL_DRAWN_DEVICES + 1):
            netlist.remove_component(f'X{i}')
            netlist.remove_component(f'XG{i}')
            netlist.remove_component(f'Vgdrv{i}')
            netlist.remove_component(f'R{i}')
            netlist.remove_component(f'R_{i-1}{i}')
        
        # Every device simulates its own model variant '<part>_<i>': the library .subckt of the part named
        # by dev_<i>, with all HEMT params of the config for that device (base values and study changes).
        # The config always overrides the library.
        for i in range(1, self.N_devices + 1):
            part = new_cnfg[f'dev_{i}'].split('_')[0]  # dev_<i> may already carry the '_<i>' suffix
            device_name = f'{part}_{i}'
            new_cnfg[f'dev_{i}'] = device_name
            hemt_params = {k: v for k, v in new_cnfg.items()
                           if k.endswith(f'_{i}') and self._is_epc_param(k, type='spice')}
            (block,) = self.generate_modif_device_models(orig_hemt_name=part,
                                                         model_changes={device_name: hemt_params})
            lib_file_path = Path(self.sim_output_folder) / f"{netlist.asc_file_path.stem}_{sim_index}_{device_name}.lib"
            with open(lib_file_path, 'w', encoding='utf-8') as lib_file:
                lib_file.write(block + '\n')
            netlist.add_instruction(f".lib {lib_file_path.name}")

    def introduce_meas_commands(self, new_cnfg: dict, netlist):
        # Remove existing .meas commands
        netlist.remove_Xinstruction(search_pattern='.meas')
        for i in range(1, self.N_devices + 1):
            T_sw   = new_cnfg[f"T_sw_{i}"]
            T_on_i = new_cnfg[f"T_on_{i}"]
            T_off  = new_cnfg[f"T_off_{i}"]
            tdrv_r = new_cnfg[f"tdrv_rise_{i}"]
            tdrv_f = new_cnfg[f"tdrv_fall_{i}"]
            # Gate edges of the 2nd switching period, as generated by the PULSE source of Vgdrv{i}
            # (see update_netlist_params): delay d, rise tr, on-plateau T_on_corr = T_on - (tr + tf)/2.
            t_on_edge  = T_sw + new_cnfg[f"Vdrive_delay_{i}"]                       # turn-on edge starts
            t_off_edge = t_on_edge + tdrv_r + new_cnfg[f"T_on_corr_{i}"]            # turn-off edge starts

            # Power Loss measurements
            delta_t_loss_meas = min(500e-9, T_on_i * 0.025)
            P_on_times  = [t_on_edge, t_on_edge + tdrv_r + delta_t_loss_meas]
            P_off_times = [t_off_edge, t_off_edge + tdrv_f + delta_t_loss_meas]
            # Vds Overshoot params (turn-off edge and the first half of the off-time)
            Vds_pk_times = [t_off_edge, t_off_edge + tdrv_f + T_off / 2]
            # Vgs Overshoot params (turn-on edge and the first half of the on-time)
            Vgs_pk_times = [t_on_edge, t_on_edge + tdrv_r + T_on_i / 2]
            # RMS conduction current: TRIG on the drain current rising after the 2nd turn-on edge,
            # TARG on Vds rising after mid on-time (i.e. at the 2nd turn-off edge)
            ich_min = 0.05 * new_cnfg['I_DC'] / self.N_devices
            ich_rise_delay = t_on_edge
            vch_min = 0.05 * new_cnfg['V_DC']
            ich_fall_delay = t_on_edge + T_on_i / 2
            # Junction temp. measurement window
            Tj_on_times = [t_on_edge, t_on_edge + 0.5e-6]
            Tj_off_times = [t_off_edge, t_off_edge + 0.5e-6]

            # loss_expression = f"V(G{i})*Ix(X{i}:U1:gatein)+V(D{i})*Ix(X{i}:U1:drainin)+V(X{i}:hemt_s_noLs)*Ix(X{i}:U1:sourcein)"
            gan_loss_cmd = f"V(x{i}:hemt_s_nols)*-I(x{i}:L_common_source)+V(g{i})*I(xg{i}:Lg_minusLcommonsrc)+V(d{i})*I(x{i}:R_drain)"
            loss_expression = gan_loss_cmd
            netlist.add_instructions(
                f".meas X{i}_rms_i RMS I(x{i}:L_drain) TRIG I(x{i}:L_drain)={ich_min} TD={1e6*ich_rise_delay:.6}u RISE=1 TARG V(D{i},S{i})={vch_min} TD={1e6*ich_fall_delay:.6}u RISE=1",
                # f".meas X{i}_cond_current FIND I(X{i}:R_drain) AT {1e6*t_on_curr_meas:.6}u",
                f".meas X{i}_E_on INTEG {loss_expression} FROM {1e6*P_on_times[0]:.6}u TO {1e6*P_on_times[1]:.6}u",
                f".meas X{i}_E_off INTEG {loss_expression} FROM {1e6*P_off_times[0]:.6}u TO {1e6*P_off_times[1]:.6}u",
                f".meas X{i}_vds_pk MAX V(D{i},X{i}:hemt_s_noLs) FROM {1e6*Vds_pk_times[0]:.6}u TO {1e6*Vds_pk_times[1]:.6}u",
                f".meas X{i}_vgs_pk MAX V(G{i},X{i}:hemt_s_noLs) FROM {1e6*Vgs_pk_times[0]:.6}u TO {1e6*Vgs_pk_times[1]:.6}u",
                f".meas X{i}_MaxTj_on MAX V(Tj{i}) FROM {1e6*Tj_on_times[0]:.6}u TO {1e6*Tj_on_times[1]:.6}u",
                f".meas X{i}_MaxTj_off MAX V(Tj{i}) FROM {1e6*Tj_off_times[0]:.6}u TO {1e6*Tj_off_times[1]:.6}u",
                f".meas X{i}_cond_ratio PARAM X{i}_rms_i/(I_DC/N_devices)",
            )

    def prepare_netlist_for_sim(self, new_cnfg: dict, netlist, sim_index: int):
        # Run all necessary steps to prepare netlist for simulation
        self.reset_and_trim_netlist(new_cnfg=new_cnfg, netlist=netlist, sim_index=sim_index)
        self.update_netlist_params(new_cnfg=new_cnfg, netlist=netlist)
        self.introduce_meas_commands(new_cnfg=new_cnfg, netlist=netlist)

    def meas_required_traces(self):
        """Traces used by the .meas commands of introduce_meas_commands. With .save active, LTspice
        only keeps saved quantities and aborts the transient if a .meas references an unsaved one."""
        traces = []
        for i in self.device_indices(self.N_devices):
            traces += [f"V(G{i})", f"V(D{i})", f"V(S{i})", f"V(Tj{i})", f"V(X{i}:hemt_s_nols)",
                       f"I(X{i}:L_drain)", f"I(X{i}:R_drain)", f"I(X{i}:L_common_source)",
                       f"I(XG{i}:Lg_minusLcommonsrc)"]
        return traces

    def define_selective_saving(self, wfms_to_save, netlist):
        # Remove existing .save commands
        netlist.remove_Xinstruction(search_pattern='.save')
        if wfms_to_save:
            # Always add the traces the .meas commands need (case-insensitive dedupe)
            requested = list(wfms_to_save.values())
            requested_lower = {v.lower() for v in requested}
            requested += [t for t in self.meas_required_traces() if t.lower() not in requested_lower]
            save_cmds = [f".save {v}" for v in requested]
            netlist.add_instructions(*save_cmds)
        else:
            netlist.add_instructions("*No waveforms specified for saving. All .save commands removed.")


class HalfBridgeConfiguration(LtSimConfiguration):
    """ParGan_V5.asc: synchronous half-bridge buck with paralleled Infineon devices.

    X1..X8 are the high side (HS) and X9..X16 the low side (LS). N_devices counts both, so 4 devices are
    X1, X2, X9 and X10. All devices of a side share one driver. The device model takes its parameters
    (dVth) from the schematic, so no .lib copies are written.

    The simulation starts at t = 0 but only the last 1.1 periods are recorded. LTspice then counts the
    time of the waveforms and of the .meas commands from the start of the recording, which is the start
    of a switching period. All times below are on that axis."""
    MAX_DEVICES = 16
    PER_SIDE = 8
    # About one run in four fails to converge with the normal solver and the alternate one solves it, but
    # the alternate solver is 2-3 times slower, so it is only used for the runs that failed.
    RETRY_SOLVER = 'alt'
    SETTLE_TIME = 80e-6  # simulated before the recording starts (rounded up to whole periods)
    MIN_SETTLE_PERIODS = 4
    RECORDED_PERIODS = 1.1  # the LS turn-off and the next HS turn-on lie around the end of the period
    DRIVER_EDGE = 1e-9  # rise/fall time of the PULSE sources V1 and V3 in the schematic
    GLOBAL_PARAMS = ('V_DC', 'Iout', 'freq', 'dutyCycle', 'tdead', 'propDelay', 'V_IN_Driver', 'R_Driver_PD', 'Tamb')
    DEVICE_PARAMS = ('dVth', 'R_g', 'Lg_uncommon', 'L_common_source', 'R_drain', 'L_drain', 'R_source', 'L_source',
                     'R_pcb_branch', 'Tcase')

    @classmethod
    def device_indices(cls, n_devices: int) -> list[int]:
        per_side = n_devices // 2
        return [*range(1, per_side + 1), *range(cls.PER_SIDE + 1, cls.PER_SIDE + per_side + 1)]

    @classmethod
    def is_high_side(cls, i: int) -> bool:
        return i <= cls.PER_SIDE

    @classmethod
    def device_label(cls, i: int) -> str:
        return f"Device {i} ({'HS' if cls.is_high_side(i) else 'LS'})"

    @classmethod
    def gate_edges(cls, cfg: dict, i: int) -> tuple[float, float]:
        """Turn-on and turn-off edges of the driver input of device i, as set by the PULSE sources V1 (HS) and
        V3 (LS). propDelay is only applied to the high side in the schematic."""
        period, on_time = 1 / cfg['freq'], cfg['dutyCycle'] / cfg['freq']
        if cls.is_high_side(i):
            return cfg['propDelay'], cfg['propDelay'] + cls.DRIVER_EDGE + on_time
        return on_time + cfg['tdead'], period - cfg['tdead'] + cls.DRIVER_EDGE

    @classmethod
    def check_values(cls, cfg: dict):
        n = int(cfg['N_devices'])
        if n % 2:
            raise ValueError("N_devices must be even: half of the devices are high side and half low side")
        missing = [k for k in cls.GLOBAL_PARAMS if k not in cfg]
        missing += [f'{base}_{i}' for base in cls.DEVICE_PARAMS for i in cls.device_indices(n)
                    if f'{base}_{i}' not in cfg]
        if missing:
            raise ValueError(f"Config has no entries for: {', '.join(missing[:5])}{'...' if len(missing) > 5 else ''}")
        if cfg['freq'] <= 0 or not 0 < cfg['dutyCycle'] < 1:
            raise ValueError("freq must be above 0 and dutyCycle between 0 and 1")
        if cfg['Iout'] <= 0:
            raise ValueError("Iout must be above 0: it sets the load resistance")
        t_on, t_off = cls.gate_edges(cfg, cls.PER_SIDE + 1)
        if cfg['tdead'] < 0 or t_off - t_on <= cls.DRIVER_EDGE:
            raise ValueError("tdead must be at least 0 and leave some on-time for the low side")

    @classmethod
    def defaults_from_schematic(cls, asc_path, n_devices: int) -> dict:
        """Base config with the .param values drawn in the schematic."""
        text = Path(asc_path).read_text(encoding='cp1252')
        drawn = {}
        for name, value in re.findall(r'\.param\s+(\w+)\s*=\s*([^\s\\{]+)', text, re.IGNORECASE):
            number = re.match(r'[-+]?[\d.]+(?:e[-+]?\d+)?(?:meg|[fpnuµmkg])?', value, re.IGNORECASE)  # drops the A of '20A'
            if number:
                drawn[name] = float(base_editor.scan_eng(number.group(0)))
        cfg = {'N_devices': n_devices}
        names = [*cls.GLOBAL_PARAMS, *(f'{base}_{i}' for base in cls.DEVICE_PARAMS
                                       for i in cls.device_indices(n_devices))]
        for name in names:
            if name not in drawn:
                raise ValueError(f"{Path(asc_path).name} has no .param {name}")
            cfg[name] = int(drawn[name]) if drawn[name].is_integer() else drawn[name]
        return cfg

    def reset_and_trim_netlist(self, new_cnfg: dict, netlist, sim_index: int):
        netlist.reset_netlist()
        kept = self.device_indices(self.N_devices)
        for i in range(1, self.MAX_DEVICES + 1):
            if i not in kept:
                netlist.remove_component(f'X{i}')
                netlist.remove_component(f'XG{i}')
                # Branch resistors: R1..R8 on the HS and R13..R20 on the LS (R9..R12 belong to the drivers)
                netlist.remove_component(f'R{i if self.is_high_side(i) else i + 4}')

    def update_netlist_params(self, new_cnfg: dict, netlist):
        freq = new_cnfg['freq']
        # The small margin keeps 80 µs x 50 kHz at 4 periods in spite of float rounding
        periods = max(self.MIN_SETTLE_PERIODS, int(np.ceil(self.SETTLE_TIME * freq - 1e-6)))
        start, stop = periods / freq, (periods + self.RECORDED_PERIODS) / freq
        netlist.add_instruction(f".tran 0 {stop * 1e6:.9g}u {start * 1e6:.9g}u 1n")
        for k, v in sorted(new_cnfg.items()):
            netlist.set_parameter(k, v)

    def introduce_meas_commands(self, new_cnfg: dict, netlist):
        netlist.remove_Xinstruction(search_pattern='.meas')
        period = 1 / new_cnfg['freq']
        devices = self.device_indices(self.N_devices)

        def window(start, end):
            return f"FROM {start * 1e6:.9g}u TO {min(end, (self.RECORDED_PERIODS - 0.01) * period) * 1e6:.9g}u"

        for i in devices:
            t_on, t_off = self.gate_edges(new_cnfg, i)
            on_time = t_off - t_on
            tail = min(500e-9, 0.025 * on_time)
            tj_tail = min(500e-9, 0.05 * period)
            loss = LOSS_EXPRESSION.format(i=i)
            netlist.add_instructions(
                f".meas X{i}_rms_i RMS I(x{i}:L_drain) {window(t_on, t_off)}",
                f".meas X{i}_E_on INTEG {loss} {window(t_on, t_on + self.DRIVER_EDGE + tail)}",
                f".meas X{i}_E_off INTEG {loss} {window(t_off, t_off + self.DRIVER_EDGE + tail)}",
                f".meas X{i}_E_loss INTEG {loss} {window(0, period)}",
                f".meas X{i}_P_loss PARAM X{i}_E_loss*freq",
                f".meas X{i}_vds_pk MAX V(D{i},X{i}:hemt_s_noLs) {window(t_off, t_off + (period - on_time) / 2)}",
                f".meas X{i}_vgs_pk MAX V(G{i},X{i}:hemt_s_noLs) {window(t_on, t_on + on_time / 2)}",
                f".meas X{i}_MaxTj_on MAX V(Tj{i}) {window(t_on, t_on + tj_tail)}",
                f".meas X{i}_MaxTj_off MAX V(Tj{i}) {window(t_off, t_off + tj_tail)}",
            )
        # Current of each device over the mean of its own side; needs all the rms values, so it goes last
        for i in devices:
            side = [j for j in devices if self.is_high_side(j) == self.is_high_side(i)]
            total = '+'.join(f'X{j}_rms_i' for j in side)
            netlist.add_instructions(f".meas X{i}_cond_ratio PARAM X{i}_rms_i*{len(side)}/({total})")


def configuration_for(cfg: dict) -> type[LtSimConfiguration]:
    """Class that handles a base config: V5 configs have a dutyCycle, V4 ones a D_on_<i> per device."""
    return HalfBridgeConfiguration if 'dutyCycle' in cfg else LtSimConfiguration


def configuration_for_schematic(asc_path) -> type[LtSimConfiguration]:
    text = Path(asc_path).read_text(encoding='cp1252', errors='ignore')
    return HalfBridgeConfiguration if re.search(r'\.param\s+dutyCycle\b', text, re.IGNORECASE) else LtSimConfiguration


# Useful for starting values of sim V3:

# doo = [lambda i: f"R_drain_{i}", lambda i: f"L_drain_{i}", lambda i: f"R_source_{i}", lambda i: f"L_source_{i}", 
#        lambda i: f"R_pcb_branch_{i}", lambda i: f"Lg_uncommon_{i}", lambda i: f"L_common_source_{i}", 
#        lambda i: f"R_driver_{i}", lambda i: f"R_g_{i}", lambda i: f"dev_{i}"]
# vals = ["1u", "1p", "1u", "1p", "1u", "1p", "1p", "1u", "1u", "0"]
# for func, val in zip(doo, vals):
#     for i in range(1, 11):
#         print(".param ", func(i)," = ", val)

if __name__ == "__main__":
    
    sim_config = LtSimConfiguration()
    a_dict = sim_config.get_hemt_parameters_from_lib(hemt_name='EPC2305')

    model_changes = {
    'EPC2305_mod1': {'A1': 1.2, 'k2': 2.3},
    'EPC2305_modified': {}
    }
    blocks = sim_config.generate_modif_device_models(orig_hemt_name='EPC2305', model_changes=model_changes)
