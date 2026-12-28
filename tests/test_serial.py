"""PC GUI <-> STM32 serial protocol: telemetry parsing, command text and the firmware limits.

No real serial port is opened and no window is created: the port is a FakePort and the GUI methods
are called on a stand-in object.
"""
import re
from types import MethodType, SimpleNamespace

import pytest

import ESA_ParGan_GUI as gui_module
from serial_comm import SerialManager

GUI = gui_module.STM32GUI

# Longest command the firmware can receive: CMD_BUFFER_SIZE 64, one byte is the terminator.
FIRMWARE_MAX_COMMAND = 63


# ==================== Helpers ====================
class FakePort:
    def __init__(self, is_open=True):
        self.is_open = is_open
        self.written = []

    def write(self, data):
        self.written.append(data)


class FakeVar:
    def __init__(self, value=''):
        self.value = value

    def get(self):
        return self.value

    def set(self, value):
        self.value = value


def parse(line):
    return SerialManager()._parse_telemetry_line(line)


def connected_manager():
    manager = SerialManager()
    manager._serial = FakePort()
    return manager


def stand_in(**attributes):
    """Object with just enough of STM32GUI to send commands through the real send path."""
    gui = SimpleNamespace(serial_manager=connected_manager(), connection_status_var=FakeVar(), **attributes)
    gui._send_serial_command = MethodType(GUI._send_serial_command, gui)
    gui._get_inputs_snapshot = MethodType(GUI._get_inputs_snapshot, gui)
    return gui


def sent(gui):
    return gui.serial_manager._serial.written


def entry(text):
    return (FakeVar(text), None)


@pytest.fixture
def warnings(monkeypatch):
    """Replaces messagebox, returns the titles of the warnings that would have been shown."""
    shown = []
    monkeypatch.setattr(gui_module, 'messagebox',
                        SimpleNamespace(showwarning=lambda title, _text: shown.append(title)))
    return shown


@pytest.fixture(scope='module')
def main_c(repo_root):
    path = repo_root / '04 STM32 Code' / '02 PWM and ADC' / 'Micro_buck' / 'Core' / 'Src' / 'main.c'
    return path.read_text(encoding='utf-8', errors='replace')


# ==================== Telemetry ====================
def test_scaled_line():
    # 48 V * 1.25 A = 60 W in, 12 V * 4.5 A = 54 W out, 54 / 60 = 90 %
    assert parse('Vin:48.000V Vo:12.000V Iin:1.250A Io:4.500A') == {
        'v in (v)': '48.000', 'v out (v)': '12.000', 'i in (a)': '1.250', 'i out (a)': '4.500',
        'p in (w)': '60.000', 'p out (w)': '54.000', 'eff (%)': '90.00', 'mode': 'SCALED'}


def test_raw_adc_line():
    assert parse('Vin:2048b Vo:512b Iin:100b Io:4095b') == {
        'v in (v)': '2048 b', 'v out (v)': '512 b', 'i in (a)': '100 b', 'i out (a)': '4095 b',
        'p in (w)': 'N/A', 'p out (w)': 'N/A', 'eff (%)': 'N/A', 'mode': 'RAW ADC'}


def test_negative_output_current():
    # 48 W in, 12 V * -0.5 A = -6 W out, -6 / 48 = -12.5 %
    result = parse('Vin:48.000V Vo:12.000V Iin:1.000A Io:-0.500A')
    assert result['i out (a)'] == '-0.500'
    assert result['p in (w)'] == '48.000'
    assert result['p out (w)'] == '-6.000'
    assert result['eff (%)'] == '-12.50'


def test_negative_input_power_gives_zero_efficiency():
    result = parse('Vin:48.000V Vo:12.000V Iin:-1.000A Io:2.000A')
    assert result['p in (w)'] == '-48.000'
    assert result['p out (w)'] == '24.000'
    assert result['eff (%)'] == '0.00'


@pytest.mark.parametrize('line', ['Vin:48.000V Vo:12.000V Iin:0.000A Io:2.000A',
                                  'Vin:0.000V Vo:12.000V Iin:1.000A Io:2.000A'])
def test_zero_input_power(line):
    result = parse(line)
    assert result['p in (w)'] == '0.000'
    assert result['p out (w)'] == '24.000'
    assert result['eff (%)'] == '0.00'


def test_missing_fields_give_no_power_or_mode():
    assert parse('Vin:48.000V Io:2.000A') == {'v in (v)': '48.000', 'i out (a)': '2.000'}


@pytest.mark.parametrize('line, expected', [
    # cut at the end: a value without its unit is ignored
    ('Vin:48.000V Vo:12.000V Iin:1.250A Io:4.5', {'v in (v)': '48.000', 'v out (v)': '12.000', 'i in (a)': '1.250'}),
    ('Vin:48.000V Vo:12.', {'v in (v)': '48.000'}),
    # cut at the start: a name without its first letters is ignored
    ('n:48.000V Vo:12.000V', {'v out (v)': '12.000'}),
    ('Vin:48.0', None),
])
def test_cut_off_lines(line, expected):
    assert parse(line) == expected


@pytest.mark.parametrize('line', ['', '   ', 'hello world', 'Vin:V Vo:V', 'Vin:abcV', 'Vin:nanV',
                                  '\x00\x7f###', '48.000V 12.000V', 'Vin=48.000V'])
def test_garbage_and_empty_lines(line):
    assert parse(line) is None


# ==================== Telemetry format strings of the firmware ====================
def firmware_format(main_c, unit):
    """The telemetry format string of main.c whose first field has this unit ('V' or 'b')."""
    formats = re.findall(r'snprintf\(\s*tx_buffer\s*,\s*sizeof\(tx_buffer\)\s*,\s*"((?:[^"\\]|\\.)*)"', main_c)
    assert len(formats) == 2, formats
    matching = [f for f in formats if re.match(r'Vin:%[.0-9]*[a-z]' + unit, f)]
    assert len(matching) == 1, formats
    return matching[0].replace('\\r', '\r').replace('\\n', '\n')


def test_firmware_scaled_format_is_parsed(main_c):
    line = firmware_format(main_c, 'V') % (48.0, 12.0, 1.25, 4.5)  # Vin, Vout, Iin, Io
    assert parse(line.strip()) == {
        'v in (v)': '48.000', 'v out (v)': '12.000', 'i in (a)': '1.250', 'i out (a)': '4.500',
        'p in (w)': '60.000', 'p out (w)': '54.000', 'eff (%)': '90.00', 'mode': 'SCALED'}


def test_firmware_raw_format_is_parsed(main_c):
    line = firmware_format(main_c, 'b') % (2048, 512, 100, 4095)  # Vin, Vout, Iin, Io
    assert parse(line.strip()) == {
        'v in (v)': '2048 b', 'v out (v)': '512 b', 'i in (a)': '100 b', 'i out (a)': '4095 b',
        'p in (w)': 'N/A', 'p out (w)': 'N/A', 'eff (%)': 'N/A', 'mode': 'RAW ADC'}


# ==================== send_line ====================
@pytest.mark.parametrize('text', ['PWM:DUTY:50', 'PWM:DUTY:50\n', 'PWM:DUTY:50\r\n', 'PWM:DUTY:50\n\n'])
def test_send_line_adds_exactly_one_newline(text):
    manager = connected_manager()
    assert manager.send_line(text) is True
    assert manager._serial.written == [b'PWM:DUTY:50\n']


def test_send_line_without_port():
    assert SerialManager().send_line('PWM:DUTY:50') is False


def test_send_line_with_closed_port():
    manager = SerialManager()
    manager._serial = FakePort(is_open=False)
    assert manager.send_line('PWM:DUTY:50') is False
    assert manager._serial.written == []


# ==================== PWM commands ====================
def send_duty(text):
    gui = stand_in(BO_section_inputs={'duty (%.0)': entry(text)})
    GUI.send_pwm_duty_callback(gui)
    return sent(gui)


def send_frequency(text):
    gui = stand_in(BO_section_inputs={'fsw (khz)': entry(text)})
    GUI.send_pwm_frequency_callback(gui)
    return sent(gui)


def send_deadtime(text):
    gui = stand_in(BO_section_inputs={'t dt on (ns)': entry(text)})
    GUI.send_pwm_deadtime_callback(gui)
    return sent(gui)


@pytest.mark.parametrize('text, command', [
    ('0', b'PWM:DUTY:0\n'), ('50', b'PWM:DUTY:50\n'), ('50.0', b'PWM:DUTY:50\n'),
    (' 12.5 ', b'PWM:DUTY:12.5\n'), ('100', b'PWM:DUTY:100\n')])
def test_duty_command(warnings, text, command):
    assert send_duty(text) == [command]
    assert warnings == []


@pytest.mark.parametrize('text, command', [
    ('100', b'PWM:FREQ:100000\n'), ('100.0', b'PWM:FREQ:100000\n'), (' 0.5 ', b'PWM:FREQ:500\n'),
    ('250.0004', b'PWM:FREQ:250000\n')])
def test_frequency_command(warnings, text, command):
    assert send_frequency(text) == [command]
    assert warnings == []


@pytest.mark.parametrize('text, command', [
    ('0', b'PWM:DT:0\n'), ('53', b'PWM:DT:53\n'), ('53.9', b'PWM:DT:53\n'), (' 100 ', b'PWM:DT:100\n')])
def test_deadtime_command(warnings, text, command):
    assert send_deadtime(text) == [command]
    assert warnings == []


@pytest.mark.parametrize('text', ['', 'abc', '50%', '-1', '100.1', 'nan', 'inf', '-inf'])
def test_invalid_duty_sends_nothing(warnings, text):
    assert send_duty(text) == []
    assert warnings == ['Invalid Duty']


@pytest.mark.parametrize('text', ['', 'abc', '100k', '0', '0.0001', '-100', 'nan', 'inf', '-inf'])
def test_invalid_frequency_sends_nothing(warnings, text):
    assert send_frequency(text) == []
    assert warnings == ['Invalid Frequency']


@pytest.mark.parametrize('text', ['', 'abc', '53ns', '-0.5', '-1', '-53', 'nan', 'inf', '-inf'])
def test_invalid_deadtime_sends_nothing(warnings, text):
    assert send_deadtime(text) == []
    assert warnings == ['Invalid Deadtime']


# ==================== Deadtime ticks: GUI display vs firmware ====================
def gui_ticks(text):
    info = GUI._format_deadtime_quantization_info(None, text)
    return int(re.match(r'Deadtime: (\d+) CLK_cycles', info).group(1))


def firmware_ticks(ns):
    """PWM_SetDeadTime_ns in main.c."""
    return min((ns * 170 + 999) // 1000, 32)


def test_firmware_deadtime_formula_is_the_one_tested_here(main_c):
    assert 'uint32_t ticks = ((deadtime_ns * 170) + 999) / 1000;' in main_c
    assert 'if (ticks > 32) ticks = 32;' in main_c


def test_gui_ticks_match_firmware_up_to_188_ns():
    different = {ns: (gui_ticks(str(ns)), firmware_ticks(ns))
                 for ns in range(0, 189) if gui_ticks(str(ns)) != firmware_ticks(ns)}
    assert different == {}  # {ns: (GUI, firmware)}


@pytest.mark.parametrize('text, ticks', [('0', 0), ('1', 1), ('53', 10), ('100', 17), ('188', 32)])
def test_gui_ticks_literal_values(text, ticks):
    assert gui_ticks(text) == ticks


@pytest.mark.parametrize('ns', [189, 200, 500])
def test_gui_ticks_are_clamped_above_188_ns(ns):
    assert gui_ticks(str(ns)) == firmware_ticks(ns) == 32


def test_gui_ticks_match_what_is_sent_for_fractional_ns(warnings):
    assert send_deadtime('58.9') == [b'PWM:DT:58\n']
    assert gui_ticks('58.9') == 10


@pytest.mark.parametrize('text', ['nan', 'inf', '-1'])
def test_gui_ticks_of_invalid_deadtime(text):
    assert GUI._format_deadtime_quantization_info(None, text) == 'Invalid value'


# ==================== Known GUI / firmware mismatches ====================
def send_dpt_settings(ton1='', mode='periodic'):
    gui = stand_in(DPT_section_inputs={'turn on time 1 (us)': entry(ton1), 'turn off time (us)': entry(''),
                                       'turn on time 2 (us)': entry('')},
                   DPT_section_period_var=FakeVar(''),
                   DPT_section_periodic_checkbox_var=FakeVar(False),
                   DPT_section_mode=FakeVar(mode))
    GUI.send_DPT_settings(gui)
    return sent(gui)


def test_dpt_set_with_empty_fields(warnings):
    assert send_dpt_settings() == [
        b'DPT:SET;ton1_us=0;toff_us=0;ton2_us=0;mode=periodic;period_ms=0\n',
        b'DPT:SET;periodic_enable=0\n']


@pytest.mark.parametrize('ton1', ['1', '1.234567', '1' * 47])
def test_dpt_set_lines_fit_in_firmware_buffer(warnings, ton1):
    lines = [data.decode().rstrip('\n') for data in send_dpt_settings(ton1, mode='single_shot')]
    assert all(line.startswith('DPT:SET;') and len(line) <= FIRMWARE_MAX_COMMAND for line in lines), lines
    keys = [field.split('=')[0] for line in lines for field in line.split(';')[1:]]
    assert keys == ['ton1_us', 'toff_us', 'ton2_us', 'mode', 'period_ms', 'periodic_enable']


def test_dpt_set_with_a_value_too_long_sends_nothing(warnings):
    assert send_dpt_settings('1' * 60) == []
    assert warnings == ['Invalid DPT Settings']


def test_firmware_command_buffer_size(main_c):
    assert re.search(r'#define\s+CMD_BUFFER_SIZE\s+64\b', main_c)


@pytest.mark.parametrize('mode', ['periodic', 'single_shot'])
@pytest.mark.parametrize('method', ['_on_DPT_section_selected', 'DPT_mode_change_callback'])
def test_dpt_mode_command_selects_the_submode(method, mode):
    gui = stand_in(DPT_section_mode=FakeVar(mode),
                   _on_part_selection_change=lambda: None, send_DPT_settings=lambda: None)
    getattr(GUI, method)(gui)
    assert sent(gui) == [f'MODE:DPT:{mode}\n'.encode()]


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="BUG: the firmware does not handle BO:SET")
def test_bo_set_is_handled_by_firmware(main_c):
    gui = stand_in(BO_section_inputs={'fsw (khz)': entry('100'), 'duty (%.0)': entry('50'),
                                      't dt on (ns)': entry('53'), 't dt off (ns)': entry('53')},
                   BO_section_enable_var=FakeVar(False))
    GUI.send_BO_settings(gui)
    name = sent(gui)[0].decode().split(':')[1].split(';')[0]

    bo_branch = re.search(r'strcmp\(mode, "BO"\) == 0(.*?)strcmp\(mode, "DPT"\) == 0', main_c, re.DOTALL)
    handled = re.findall(r'strcmp\(param, "(\w+)"\)', bo_branch.group(1))
    assert 'ENABLE' in handled
    assert name in handled
