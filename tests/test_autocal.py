"""experiments.autocal: fit checks on synthetic data, the run loop (apply only on a passed check, stop at the first
failure, snapshots never move main), and the default plan building on a mock station."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from fitting.decay import fit_t1
from fitting.error_amplification import fit_error_amplification
from fitting.models import decaysin, exp_decay, gaussian, lorentzian
from fitting.rabi import fit_amplitude_rabi
from fitting.ramsey import fit_ramsey
from fitting.spectroscopy import fit_lorentzian
from experiments.autocal import AutocalRun, AutocalStop, Outcome, Phase, Step, _checks as chk
from experiments.autocal._core import Change
from job_server.runtime_paths import config_archive

RNG = np.random.default_rng(0)


# ----------------------------------------------------------------------------------------- checks
# the checks take fitting-contract results (fitting/); autocal's limits on them (experiments/autocal/_checks.py)
def test_lorentzian_accepts_a_clean_line_and_rejects_noise_and_edges():
    x = np.linspace(-10, 10, 400)
    y = lorentzian(x, 0.0, 1.0, 1.5, 0.3) + 0.03 * RNG.standard_normal(x.size)
    assert chk.line(fit_lorentzian(x, y, drop_ends=False), x, y)[0]
    noise = 0.03 * RNG.standard_normal(x.size)
    assert not chk.line(fit_lorentzian(x, noise, drop_ends=False), x, noise)[0]
    y_edge = lorentzian(x, 0.0, 1.0, 9.8, 0.3) + 0.03 * RNG.standard_normal(x.size)
    ok, info = chk.line(fit_lorentzian(x, y_edge, drop_ends=False), x, y_edge)
    assert not ok and 'edge' in info['reason']


def test_gaussian_product_peak():
    x = np.linspace(878.1, 878.4, 75)
    y = gaussian(x, 0.05, 0.95, 878.27, 0.02) + 0.02 * RNG.standard_normal(x.size)
    r = fit_error_amplification(x, y)
    assert chk.gaussian(r)[0]
    assert not chk.gaussian(dict(r, height=0.1))[0]          # low contrast


def test_ramsey_band():
    t = np.linspace(0.01, 10, 101)
    y = decaysin(t, 0.4, 1.05, 0.0, 30.0, 0.5) + 0.01 * RNG.standard_normal(t.size)
    assert chk.ramsey(fit_ramsey(t, y, 1.0))[0]
    y2 = decaysin(t, 0.4, 1.9, 0.0, 30.0, 0.5) + 0.01 * RNG.standard_normal(t.size)
    ok, info = chk.ramsey(fit_ramsey(t, y2, 1.0))
    assert not ok and 'band' in info['reason']


def test_flat_data_fails_every_check():
    """A mock or dead readout gives flat data; a fit to it must never pass (10-19: T1 passed on zeros)."""
    x, y = np.linspace(0, 100, 50), np.zeros(50)
    assert not chk.line(fit_lorentzian(x, y, drop_ends=False), x, y)[0]
    assert not chk.gaussian(fit_error_amplification(x, y))[0]
    assert not chk.ramsey(fit_ramsey(x, y, 1.0))[0]
    assert not chk.rabi(fit_amplitude_rabi(x, y))[0]
    assert not chk.decay(fit_t1(x, y))[0]


def test_decay_and_jump():
    t = np.linspace(0, 2000, 100)
    y = exp_decay(t, 0.1, 1.0, 300.0) + 0.01 * RNG.standard_normal(t.size)
    ok, info = chk.decay(fit_t1(t, y, drop_last=True))
    assert ok and info['T'] == pytest.approx(300, rel=0.05)
    assert chk.jump(3561.6, 3561.5, max_abs=1)[0] and not chk.jump(3570, 3561.5, max_abs=1)[0]
    assert not chk.jump(130, 100, max_rel=0.15)[0]


def test_failed_fit_and_edge_reasons_choose_the_recovery_rules():
    """The reasons of the new checks still select autocal's rules (_core.EDGE / NOISE)."""
    from experiments.autocal._core import EDGE, NOISE
    x = np.linspace(-10, 10, 400)
    y_edge = lorentzian(x, 0.0, 1.0, 9.8, 0.3) + 0.03 * RNG.standard_normal(x.size)
    edge = chk.line(fit_lorentzian(x, y_edge, drop_ends=False), x, y_edge)[1]['reason']
    t = np.linspace(0, 100, 50)
    short = chk.decay(fit_t1(t, exp_decay(t, 0, 1, 1.0) + 0.01 * RNG.standard_normal(50)))[1]['reason']
    tr = np.linspace(0.01, 10, 101)
    band = chk.ramsey(fit_ramsey(tr, decaysin(tr, 0.4, 1.9, 0, 30, 0.5) + 0.01 * RNG.standard_normal(101), 1.0))[1]['reason']
    for r in (edge, short, band):
        assert any(e in r for e in EDGE), r
    t2 = np.linspace(0, 10, 50)
    noisy = chk.decay(fit_t1(t2, 0.5 * RNG.standard_normal(50)))[1]['reason']
    assert any(e in noisy for e in NOISE + EDGE), noisy



# ----------------------------------------------------------------------------------------- run loop
class FakeStation:
    user = 'pytest'

    def __init__(self):
        self.hardware_cfg = SimpleNamespace(hw=SimpleNamespace(yoko_coupler=SimpleNamespace(current=0.0)))
        self.value = {'a': 1.0, 'b': 2.0}
        self.snapshots = []

    def snapshot_hardware_config(self, update_main=False):
        self.snapshots.append(('HW', update_main)); return 'CFG-HW-TEST'

    def snapshot_man1_storage_swap(self, update_main=False):
        self.snapshots.append(('M1', update_main)); return 'CFG-M1-TEST'


def _config_step(name, key, new, ok):
    def _eval(station, expt, kw):
        old = station.value[key]
        return Outcome(ok=ok, info={} if ok else {'reason': 'synthetic failure'},
                       changes=[Change(key, old, new, lambda: station.value.__setitem__(key, new))])
    return Step(name, None, {}, lambda s: {}, _eval)


def test_run_applies_passed_steps_stops_at_failure_and_never_sets_main(tmp_path):
    st = FakeStation()
    phases = [Phase('p1', [_config_step('p1.a', 'a', 5.0, True)], snapshot_storage=True),
              Phase('p2', [_config_step('p2.b', 'b', 7.0, False), _config_step('p2.a', 'a', 9.0, True)])]
    run = AutocalRun(st, None, phases, out_dir=tmp_path, coupler_A=0.0003)
    with pytest.raises(AutocalStop):
        run.run()
    assert st.value == {'a': 5.0, 'b': 2.0}                 # p1.a applied, p2.b not (failed), p2.a not reached
    assert st.hardware_cfg.hw.yoko_coupler.current == 0.0003
    assert st.snapshots and all(main is False for _, main in st.snapshots)
    rec = json.loads((run.dir / 'record.json').read_text())
    assert [s['step'] for s in rec['steps']] == ['p1.a', 'p2.b']
    assert rec['steps'][1]['ok'] is False and rec['steps'][1]['changes'][0]['new'] == 7.0
    page = run.report.read_text(encoding='utf-8')
    assert 'p2.b' in page and 'FAILED' in page and 'synthetic failure' in page and 'not applied' in page


def test_stop_inside_a_phase_saves_the_passed_steps(tmp_path):
    """10-19: the run stopped at the EF Ramsey and the passed GE values of the phase were lost."""
    st = FakeStation()
    phases = [Phase('p1', [_config_step('p1.a', 'a', 5.0, True), _config_step('p1.b', 'b', 7.0, False)])]
    run = AutocalRun(st, None, phases, out_dir=tmp_path)
    with pytest.raises(AutocalStop):
        run.run()
    assert st.value == {'a': 5.0, 'b': 2.0}
    assert run.record['snapshots'] == [{'phase': 'p1', 'hardware': 'CFG-HW-TEST', 'partial, stopped at': 'p1.b'}]
    assert all(main is False for _, main in st.snapshots)


def test_gaussian_rejects_a_pattern_the_fit_does_not_describe():
    """10-19 e0-f0 at a wrong gain: broad, with a second rise at the edge; product and fit agree poorly."""
    x = np.linspace(3416, 3420, 50)
    y = gaussian(x, 0.0, 0.8, 3418.9, 0.7) + np.where(x > 3419.6, 0.8, 0.0) + 0.12 * RNG.standard_normal(x.size)
    assert not chk.gaussian(fit_error_amplification(x, y))[0]
    xr = np.linspace(-1, 1, 50); yr = gaussian(xr, 0, 1, 0, 0.1) + 0.3 * np.sin(9 * xr)   # SNR fine, shape wrong
    ok, info = chk.gaussian(fit_error_amplification(xr, yr), min_snr=0)
    assert not ok and 'R^2' in info['reason']


def test_stop_file_stops_between_steps_and_keeps_the_passed_values(tmp_path):
    st = FakeStation()

    def _eval_and_touch(station, expt, kw):                  # step 1 passes and asks for a stop
        (run.dir / 'STOP').touch()
        return Outcome(ok=True, changes=[Change('a', 1.0, 5.0, lambda: station.value.__setitem__('a', 5.0))])
    phases = [Phase('p1', [Step('p1.a', None, {}, lambda s: {}, _eval_and_touch), _config_step('p1.b', 'b', 7.0, True)])]
    run = AutocalRun(st, None, phases, out_dir=tmp_path)
    with pytest.raises(AutocalStop, match='STOP'):
        run.run()
    assert st.value == {'a': 5.0, 'b': 2.0}
    assert run.record['snapshots'][0]['partial, stopped at'] == 'p1.b'


def _edge_then(second_ok):
    """A step whose first scan has its clean peak at the edge (recentre) and whose repeat passes or fails."""
    calls = []

    def _eval(station, expt, kw):
        calls.append(station.value['a'])
        if len(calls) == 1:
            return Outcome(ok=False, recentre=True, info={'reason': 'center at the edge'},
                           changes=[Change('a', 1.0, 3.0, lambda: station.value.__setitem__('a', 3.0),
                                           lambda: station.value.__setitem__('a', 1.0))])
        new = 3.1
        return Outcome(ok=second_ok, info={} if second_ok else {'reason': 'still bad'},
                       changes=[Change('a', station.value['a'], new, lambda: station.value.__setitem__('a', new),
                                       lambda: None)])
    return _eval, calls


@pytest.mark.parametrize('second_ok, final', [(True, 3.1), (False, 1.0)])
def test_edge_peak_moves_the_centre_and_repeats_once(tmp_path, monkeypatch, second_ok, final):
    st = FakeStation()
    ev, calls = _edge_then(second_ok)
    step = Step('p1.ea', 'FakeExperiment', {}, lambda s: {}, ev)
    run = AutocalRun(st, None, [Phase('p1', [step])], out_dir=tmp_path)
    monkeypatch.setattr(run, '_runner', lambda st_: SimpleNamespace(execute=lambda **kw: None, last_job_ids=['JOB-X']))
    if second_ok:
        run.run()
    else:
        with pytest.raises(AutocalStop):
            run.run()
    assert calls == [1.0, 3.0]                                # the repeat scanned around the moved centre
    assert st.value['a'] == final                            # failed repeat: back to the value before the first scan
    assert [s.get('recentred_retry') for s in run.record['steps']] == ['next', None]


def test_sharp_peak_finds_the_resonance_not_the_off_resonant_plateau():
    """10-19 M1-S4 coarse scan: off-resonant plateau ~0.6 with spikes up to 1.0; the resonance a narrow 0.9 peak
    between dark bands."""
    from experiments.autocal._storage import sharp_peak
    y = np.r_[0.6 + 0.15 * RNG.standard_normal(35), 0.05 * np.ones(15), [0.4, 0.9, 0.8, 0.4], 0.05 * np.ones(21)]
    y[20] = 1.0
    c, i = sharp_peak(y)
    assert i == 51 and c > 0.7


def test_ramsey_frequency_error_limit():
    t = np.linspace(0.01, 80, 101)
    y = decaysin(t, 20.0, 0.0887, 0.0, 44.0, -10.0) + 6.0 * RNG.standard_normal(t.size)   # 10-19 EF Ramsey: amplitude / residual ~3.4
    r = fit_ramsey(t, y, 0.1)
    assert chk.ramsey(r)[0] and r['freq_err'] < 0.015
    ok, info = chk.ramsey(dict(r, freq_err=0.03))
    assert not ok and 'fit error' in info['reason']


def test_photon0_seed_keeps_the_driven_frame_value_unless_far_from_the_bare_qubit():
    from slab import AttrDict
    from experiments.autocal import _ladder

    def station(f_table, g_table):
        rung = dict(frequency=[f_table, 3561.0], gain=[g_table, 9000], length=[0, 0], sigma=[0.035, 0.035])
        cfg = AttrDict(dict(device=dict(qubit=dict(f_ge=[3561.52], f_ef=[3417.98], pulses=dict(pi_ge=dict(gain=[9077]))),
                                        multiphoton=dict(pi={'gn-en': rung}, hpi={'gn-en': deepcopy_rung(rung)}))))
        return SimpleNamespace(hardware_cfg=cfg)

    def deepcopy_rung(r):
        return {k: list(v) for k, v in r.items()}

    warm = station(3562.09, 9204)                            # stored driven-frame values, 0.57 MHz / 1.4 % from bare
    out = _ladder._seed_rung('g0-e0', {'pi': warm.hardware_cfg.device.multiphoton.pi,
                                       'hpi': warm.hardware_cfg.device.multiphoton.hpi})(warm, None, {})
    assert [c.new for c in out.changes][:2] == [3562.09, 9204]
    cold = station(3566.68, 9449)                            # before the cooldown: 5.2 MHz away
    out = _ladder._seed_rung('g0-e0', {'pi': cold.hardware_cfg.device.multiphoton.pi,
                                       'hpi': cold.hardware_cfg.device.multiphoton.hpi})(cold, None, {})
    assert [c.new for c in out.changes][:2] == [3561.52, 9449]      # frequency from the bare qubit; gain within 10 %: kept


def test_ladder_rungs_use_the_rest_frame_by_default():
    """12-10: Ramsey (rest frame) + Rabi + gain error amplification; no frequency error amplification (driven frame)."""
    from experiments.autocal import _ladder
    names = [s.name for s in _ladder.rung_steps('g1-e1', {})]
    assert names == ['ladder.g1-e1.seed', 'ladder.g1-e1.ramsey', 'ladder.g1-e1.amprabi', 'ladder.g1-e1.ea_pi_gain']
    g0 = [s.name for s in _ladder.rung_steps('g0-e0', {})]
    assert 'ladder.g0-e0.ea_hpi_gain' in g0 and not any('freq' in n for n in g0)
    driven = [s.name for s in _ladder.rung_steps('g1-e1', {}, frame='driven')]
    assert driven == ['ladder.g1-e1.seed', 'ladder.g1-e1.ea_pi_freq', 'ladder.g1-e1.ea_pi_gain']


def test_rest_frame_seeds_follow_the_qubit_and_chi():
    from slab import AttrDict
    from experiments.autocal import _ladder
    rung = dict(frequency=[3566.0, 3570.0, 3570.0], gain=[9300, 9000, 9000], length=[0, 0, 0], sigma=[0.035] * 3)
    cfg = AttrDict(dict(device=dict(qubit=dict(f_ge=[3563.03], f_ef=[3419.6], pulses=dict(pi_ge=dict(gain=[9263]))),
                                    manipulate=dict(chi_ge=[-0.3175], chi_ef=[-0.2759]),
                                    multiphoton=dict(pi={'gn-en': rung}, hpi={'gn-en': {k: list(v) for k, v in rung.items()}}))))
    st = SimpleNamespace(hardware_cfg=cfg)
    for c in _ladder._seed_rung('g0-e0', {}, 'rest')(st, None, {}).changes:
        c.set()
    assert rung['frequency'][0] == 3563.03 and rung['gain'][0] == 9300          # gain within 10 %: kept
    assert cfg.device.multiphoton.hpi['gn-en']['frequency'][0] == 3563.03       # pi/2 on the pi frequency
    for c in _ladder._seed_rung('g1-e1', {}, 'rest')(st, None, {}).changes:
        c.set()
    assert abs(rung['frequency'][1] - (3563.03 - 0.3175)) < 1e-9 and rung['gain'][1] == 9300
    for c in _ladder._seed_rung('g2-e2', {}, 'rest')(st, None, {}).changes:
        c.set()
    assert abs(rung['frequency'][2] - (3563.03 - 2 * 0.3175)) < 1e-9


def test_rung_ramsey_and_rabi_drive_the_rung_frequency(mock_station):
    from experiments.autocal import _ladder
    t = mock_station.hardware_cfg.device.multiphoton.pi['en-fn']
    cfg = _ladder.ramsey_pre(mock_station, dict(_ladder.RAMSEY), transition='e1-f1')
    assert cfg.user_defined_freq[:2] == [True, float(t['frequency'][1])] and cfg.user_defined_freq[2] == int(t['gain'][1]) // 2
    cfg = _ladder.amprabi_pre(mock_station, dict(_ladder.AMPRABI), transition='e1-f1')
    assert cfg.user_defined_freq == [True, float(t['frequency'][1])] and cfg.sigma_test == float(t['sigma'][1])


def test_start_at_and_phase_filter(tmp_path):
    st = FakeStation()
    phases = [Phase('p1', [_config_step('p1.a', 'a', 5.0, True), _config_step('p1.b', 'b', 6.0, True)]),
              Phase('p2', [_config_step('p2.a', 'a', 9.0, True)])]
    run = AutocalRun(st, None, phases, out_dir=tmp_path)
    assert [s.name for _, s in run.steps(start_at='p1.b')] == ['p1.b', 'p2.a']
    assert [s.name for _, s in run.steps(phases=['p2'])] == ['p2.a']
    run.run(phases=['p1'], start_at='p1.b')
    assert st.value == {'a': 1.0, 'b': 6.0}


# ----------------------------------------------------------------------------------------- default plan on a mock station
VERSIONS = config_archive()


@pytest.fixture(scope='module')
def mock_station():
    pytest.importorskip('qick')
    import matplotlib
    matplotlib.use('Agg')
    from experiments import MultimodeStation
    hw = sorted((VERSIONS / 'hardware_config').glob('CFG-HW-*.yml'))
    m1 = sorted((VERSIONS / 'man1_storage_swap').glob('CFG-M1-*.csv'))
    mp = sorted((VERSIONS / 'multiphoton_config').glob('CFG-MP-*.yml'))
    fl = sorted((VERSIONS / 'floquet_storage_swap').glob('CFG-FL-*.csv'))
    if not (hw and m1 and mp and fl):
        pytest.skip('no config version archive on this machine')
    try:
        return MultimodeStation(user='pytest', experiment_name='261019_autocal_test', mock=True, hardware_config=str(hw[-1]),
                                multiphoton_config=str(mp[-1]), storage_man_file=str(m1[-1]), floquet_file=str(fl[-1]))
    except Exception as exc:
        pytest.skip(f'cannot build a mock station here: {type(exc).__name__}: {exc}')


def test_default_plan_builds_every_step_on_a_mock_station(mock_station, tmp_path):
    from experiments.autocal import default_phases
    run = AutocalRun(mock_station, None, default_phases(mock_station), out_dir=tmp_path)
    rows = run.budget(verbose=False)
    names = [r[1] for r in rows]
    # the readout and qubit phases are mmlab/calib node graphs (12-17): the v1 plan starts at the ladder
    assert names[0].startswith('ladder.') and names[-1].startswith('storage.M1-S4')
    assert not [n for n in names if n.startswith(('readout.', 'qubit.'))]
    assert {'ladder.f0-g1.chevron', 'ladder.f1-g2.ea_freq', 'manipulate.gain_to_alpha'} <= set(names)
    assert 0.3 < sum(r[2] for r in rows) / 3600 < 4
    for ph, st in run.steps():                               # every acquisition step keeps the coupler yoko ramp on
        assert st.expt is None or st.defaults.get('avoid_yoko') is False, st.name


@pytest.mark.parametrize('name', ['ladder.f0-g1.lenrabi', 'ladder.f1-g2.n1_map', 'manipulate.single_shot_ar',
                                  'storage.M1-S4.ea_freq_coarse'])
def test_mock_acquisition_is_rejected_and_nothing_applied(mock_station, tmp_path, name):
    """Mock data is flat: the step runs end to end (compile, acquire, evaluate) and its check must reject it."""
    from experiments.autocal import default_phases

    def state(s):
        dev = s.hardware_cfg.device; ds = s.ds_storage
        return (json.dumps({k: dev[k] for k in ('readout', 'qubit', 'multiphoton', 'manipulate')}, sort_keys=True, default=str),
                [(r, ds.get_freq(r), ds.get_gain(r), ds.get_pi(r)) for r in ('M1', 'M1-S4')])
    before = state(mock_station)
    run = AutocalRun(mock_station, None, default_phases(mock_station), out_dir=tmp_path, log=False)
    with pytest.raises(AutocalStop):
        run.run(start_at=name, stop_at=name)
    rec = run.record['steps'][-1]
    assert rec['step'] == name and rec['ok'] is False
    assert state(mock_station) == before


def test_sideband_ends_with_the_n1_map_and_gain_to_alpha_follows_an_active_reset_shot(mock_station, tmp_path):
    """seb 10-20: the ladder needs the single-pulse sideband optimum (10-02 drive memory); the gain-to-alpha scan the
    active-reset confusion matrix the Wigner uses."""
    from experiments.autocal import default_phases
    names = [st.name for ph in default_phases(mock_station) for st in ph.steps]
    for sb in ('f0-g1', 'f1-g2'):
        i = names.index(f'ladder.{sb}.n1_map')
        assert names[i - 1] == f'ladder.{sb}.ea_freq' and names[i + 1] == f'ladder.{sb}.lenrabi_final'
    i = names.index('manipulate.gain_to_alpha')
    assert names[i - 1] == 'manipulate.single_shot_ar'
    run = AutocalRun(mock_station, None, default_phases(mock_station), out_dir=tmp_path)
    kw, cfg, _ = run.build(next(st for ph in run.phases for st in ph.steps if st.name == 'manipulate.single_shot_ar'))
    assert cfg.active_reset is True and cfg.pre_selection_reset is True and cfg.pre_selection_parity is True


def test_vacuum_width_fit_recovers_gain_to_alpha():
    """B' (10-20): offset fixed at 0, centre at 0, on autocal's grid; the fit error matches the scatter of the
    synthetic runs (fitting.parity.fit_vacuum_width)."""
    from experiments.autocal._manipulate import G2A_PTS, G2A_START, G2A_STEP
    from fitting.parity import fit_vacuum_width
    x = G2A_START + G2A_STEP * np.arange(G2A_PTS)
    vals = []
    for k in range(30):
        y = 0.94 * np.exp(-2 * (2.58e-4 * x) ** 2) + 0.016 * RNG.standard_normal(x.size)       # 0.032 at 500 reps -> 0.016 at 2000
        r = fit_vacuum_width(x, y, g2a_start=2.6e-4)
        g, sg, c = r['gain_to_alpha'], r['gain_to_alpha_err'], r['contrast']
        vals.append(g)
        assert abs(c - 0.94) < 0.03 and r['offset'] == 0.0
    vals = np.array(vals)
    assert abs(vals.mean() / 2.58e-4 - 1) < 0.004 and 0.5 * sg < vals.std() < 2 * sg and vals.std() / 2.58e-4 < 0.01


def test_gain_to_alpha_step_uses_the_flank_grid(mock_station, tmp_path):
    # rounds stays 1: ParityGainExperiment fails with rounds > 1 and active reset (10-20)
    from experiments.autocal import default_phases
    run = AutocalRun(mock_station, None, default_phases(mock_station), out_dir=tmp_path)
    st = next(st for ph in run.phases for st in ph.steps if st.name == 'manipulate.gain_to_alpha')
    kw, cfg, _ = run.build(st)
    # 12-10: the grid is set in alpha (0..1.15), so the gain step follows the current gain_to_alpha
    from experiments.autocal._manipulate import G2A_MAX_ALPHA
    g2a = float(mock_station.hardware_cfg.device.manipulate.gain_to_alpha[0])
    assert (cfg.start, cfg.expts, cfg.reps, cfg.rounds) == (0, 41, 2000, 1)
    assert abs(cfg.step * 40 * g2a / G2A_MAX_ALPHA - 1) < 0.02
    assert 6 < st.seconds(cfg, kw) / 60 < 8


def test_supervise_widens_then_repeats_at_normal_settings(tmp_path):
    """12-10 rule: a result at the scan edge -> window x3, and after a pass the step runs again at its normal settings."""
    from experiments.autocal import supervise
    calls = []

    def ev(station, expt, kw):
        calls.append(len(calls))
        ok = len(calls) != 1                             # the first try fails at the edge, the others pass
        return Outcome(ok=ok, info={} if ok else dict(reason='center at the edge'))
    st = SimpleNamespace(user='test')
    run = AutocalRun(st, None, [Phase('p', [Step('p.a', None, {}, lambda s: {}, ev), Step('p.b', None, {}, lambda s: {},
                                                                                         lambda s, e, k: Outcome(ok=True))])],
                     out_dir=tmp_path)
    run.snapshot = lambda phase, stopped_at=None: None
    rec = supervise(run)
    assert 'finished' in rec and len(calls) == 3
    assert [r['action'] for r in rec['recoveries']] == ['window x3']
    assert [s['step'] for s in rec['steps']] == ['p.a', 'p.a', 'p.a', 'p.b']


def test_supervise_stops_on_a_failure_without_a_rule(tmp_path):
    from experiments.autocal import supervise
    st = SimpleNamespace(user='test')
    run = AutocalRun(st, None, [Phase('p', [Step('p.a', None, {}, lambda s: {},
                                                 lambda s, e, k: Outcome(ok=False, info=dict(reason='change +5 larger than the limit')))])],
                     out_dir=tmp_path)
    run.snapshot = lambda phase, stopped_at=None: None
    run._snapshot_on_stop = lambda ph, st_: None
    with pytest.raises(AutocalStop):
        supervise(run)
    assert run.record['recoveries'][-1]['action'] == 'stop'


def test_widen_keeps_the_centre_of_an_error_amplification_scan(tmp_path):
    from experiments.autocal._core import widen
    st = SimpleNamespace(user='test')
    run = AutocalRun(st, None, [], out_dir=tmp_path)
    step = Step('x', 'ErrorAmplificationExperiment', dict(parameter_to_test='frequency', start=99.0, step=0.04, expts=51),
                lambda s: {}, None)
    kw = widen(3)(run, step, {})
    assert abs(kw['start'] + kw['step'] * 25 - 100.0) < 1e-9 and abs(kw['step'] - 0.12) < 1e-12
    ram = Step('r', 'RamseyExperiment', dict(ramsey_freq=0.2, step_size=0.05, expts=75), lambda s: {}, None)
    kw = widen(3)(run, ram, {})
    assert abs(kw['ramsey_freq'] - 0.6) < 1e-12 and abs(kw['step_size'] - 0.05 / 3) < 1e-12


def test_widen_keeps_a_gain_scan_inside_the_dac_range(tmp_path):
    """12-14 Floquet M1-S4 c2rva: x3 / x9 about the centre gave gains down to -20450."""
    from experiments.autocal._core import GAIN_MAX, widen
    st = SimpleNamespace(user='test')
    run = AutocalRun(st, None, [], out_dir=tmp_path)
    step = Step('g', 'ErrorAmplificationExperiment', dict(parameter_to_test='gain', start=1500, step=93, expts=60),
                lambda s: {}, None)
    for k in (3, 9):
        kw = widen(k)(run, step, {})
        assert kw['start'] >= 0 and kw['start'] + kw['step'] * 59 <= GAIN_MAX and isinstance(kw['step'], int)
    kw = widen(3)(run, step, {})
    assert kw['start'] == 0 and kw['step'] > 93

def test_deadline_stops_before_the_next_step(tmp_path):
    import datetime as dt
    from experiments.autocal import supervise
    st = SimpleNamespace(user='test')
    run = AutocalRun(st, None, [Phase('p', [Step('p.a', None, {}, lambda s: {}, lambda s, e, k: Outcome(ok=True))])], out_dir=tmp_path)
    run.snapshot = lambda phase, stopped_at=None: None
    run._snapshot_on_stop = lambda ph, st_: None
    with pytest.raises(AutocalStop, match='deadline'):
        supervise(run, deadline=dt.datetime.now() - dt.timedelta(seconds=1))


def test_sharp_peak_needs_dark_points_on_both_sides():
    """12-10 M1-S6: the edge of the no-swap plateau at the scan end is not a swap peak."""
    from experiments.autocal._storage import sharp_peak
    y = np.zeros(121); y[:12] = np.linspace(1, 0.3, 12); y[60] = 0.9
    c, i = sharp_peak(y)
    assert i == 60 and c > 0.8
    y[60] = 0.0
    c, i = sharp_peak(y)
    assert c < 0.5


def test_supervise_skips_a_failed_storage_mode_and_goes_on(tmp_path):
    from experiments.autocal import supervise
    bad = lambda s, e, k: Outcome(ok=False, info=dict(reason='change +5 larger than the limit'))
    good = lambda s, e, k: Outcome(ok=True)
    st = SimpleNamespace(user='test')
    steps = [Step('storage.M1-S6.a', None, {}, lambda s: {}, bad), Step('storage.M1-S6.b', None, {}, lambda s: {}, good),
             Step('storage.M1-S7.a', None, {}, lambda s: {}, good)]
    run = AutocalRun(st, None, [Phase('storage', steps)], out_dir=tmp_path)
    run.snapshot = lambda phase, stopped_at=None: None
    run._snapshot_on_stop = lambda ph, st_: None
    rec = supervise(run)
    assert 'finished' in rec and [s['step'] for s in rec['steps']] == ['storage.M1-S6.a', 'storage.M1-S7.a']
    assert rec['skipped'][0]['step'] == 'storage.M1-S6.a'


def test_recovery_counts_each_rule_on_its_own_and_locates_from_a_widened_scan():
    """12-11 f0-g1: the edge widening used the one shared try, so the noisy widened scan stopped the run. Each rule
    now has its own count, and a widened scan with a poor fit gives the centre for a repeat at normal settings."""
    from experiments.autocal._core import recovery
    noisy = dict(step='ladder.f0-g1.ea_freq', info=dict(reason='the fit does not describe the pattern (R^2 0.48 < 0.9)'),
                 changes=[dict(label='pi f0-g1 frequency', old=1986.29, new=1986.11)])
    assert recovery(None, dict(noisy, override='window x3'), {'edge': 1})[0] == 'locate'
    assert recovery(None, dict(noisy, override='window x3'), {'edge': 1, 'locate': 1})[2] == 'noise'
    assert recovery(None, noisy, {'edge': 1})[2] == 'noise'                 # not widened: more reps
    assert recovery(None, noisy, {'edge': 2, 'noise': 1}) is None
    edge = dict(step='x', info=dict(reason='center at the edge'))
    assert recovery(None, edge, {'noise': 1})[1].label == 'window x3'
    assert recovery(None, edge, {'edge': 2}) is None


def test_supervise_locate_applies_the_widened_centre_and_repeats(tmp_path):
    from experiments.autocal import supervise
    from experiments.autocal._core import Change
    box = {'f': 1986.29}
    calls = []

    class FakeRun:
        def __init__(self):
            self.record = dict(steps=[], recoveries=[]); self._override = {}; self.deadline = None
        def steps(self, phases=None):
            return [(None, SimpleNamespace(name='ladder.f0-g1.ea_freq'))]
        def _save(self):
            pass
        def run(self, phases=None, start_at=None, stop_at=None):
            calls.append(dict(start=start_at, override=self._override.get('ladder.f0-g1.ea_freq'), f=box['f']))
            if len(calls) == 1:
                self.record['steps'].append(dict(step='ladder.f0-g1.ea_freq', info=dict(reason='center at the edge')))
                raise AutocalStop('edge')
            if len(calls) == 2:
                ch = Change('pi f0-g1 frequency', box['f'], 1986.11, lambda: box.update(f=1986.11))
                self.last_outcome = Outcome(ok=False, changes=[ch])
                self.record['steps'].append(dict(step='ladder.f0-g1.ea_freq', override='window x3',
                                                 info=dict(reason='the fit does not describe the pattern (R^2 0.48)'),
                                                 changes=[dict(label=ch.label, old=ch.old, new=ch.new)]))
                raise AutocalStop('noisy')
            return self.record
    run = FakeRun()
    supervise(run)
    assert [r['action'][:6] for r in run.record['recoveries']] == ['window', 'centre']
    assert calls[2]['override'] is None and abs(calls[2]['f'] - 1986.11) < 1e-9


def _fake_ea(prod, x):
    """An Experiment stand-in whose analyze fills the product as ErrorAmplificationExperiment does."""
    class E:
        def analyze(self, data, state_fin, periodic, drop_spike=False):
            data['prod_avgi'] = prod / prod.max()
            self.estimate = fit_error_amplification(x, data['prod_avgi'], periodic=periodic, drop_spike=drop_spike)
    return E(), {'x_pts': x}


def test_ea_fit_drops_isolated_first_point_spike():
    """Known truth: a Gaussian at 1998.09 (sigma 0.015) plus a spike at point 0 twice its height (v2 first-point bump)."""
    from experiments.autocal._util import ea_fit
    x = np.linspace(1997.9, 1998.29, 50)
    rng = np.random.default_rng(1)
    prod = 0.5 * np.exp(-(x - 1998.09) ** 2 / (2 * 0.015 ** 2)) + 0.03 + 0.01 * rng.standard_normal(50)
    prod[0] = 1.0
    expt, d = _fake_ea(prod.copy(), x)
    r, keep = ea_fit(expt, d, 'e')
    assert not keep[0] and len(r['_x']) == 49 and r['_y'].max() == 1
    assert abs(r['center'] - 1998.09) < 0.005
    # without the guard the fit takes the spike (the defect seen on the device)
    assert abs(fit_error_amplification(x, prod / prod.max())['center'] - 1998.09) > 0.05


def test_ea_fit_keeps_real_edge_peak_and_clean_scans():
    from experiments.autocal._util import ea_fit
    x = np.linspace(0, 1, 50)
    edge = np.exp(-(x - 0.0) ** 2 / (2 * 0.05 ** 2)) + 0.02          # real peak at the edge: several points wide
    _, keep = ea_fit(*_fake_ea(edge, x), 'e')
    assert keep.all()
    mid = np.exp(-(x - 0.5) ** 2 / (2 * 0.05 ** 2)) + 0.02
    r, keep = ea_fit(*_fake_ea(mid, x), 'e')
    assert keep.all() and len(r['_x']) == 50 and abs(r['center'] - 0.5) < 0.01
