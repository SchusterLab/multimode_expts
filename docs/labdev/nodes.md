Status: current (2026-12-17). Stream D of the labdev-native rebuild (`docs/labdev/rebuild.md` decisions 5 and 7, `docs/labdev/rewrite-design.md` 3.5). Branch `labdev-guan/nodes`.

# Calibration nodes and the graph runner

A calibration is a graph of nodes. A node is a short function on the typed device: it builds a scan (a timeline of `mmlab/qubit.py`), says how to check the result, and proposes new values. It declares the keys it reads and the keys it writes. The graph comes from these declarations.

```python
@node(reads=["q:readout.*", "q:qubit.f_ge", "q:qubit.hpi_gain", "q:qubit.hpi_sigma", "q:qubit.hpi_shape"],
      writes=["q:qubit.f_ge"], span="scale")
def ge_ramsey(dev, detuning=1.0, step=0.1, n=101, scale=1.0, active_reset=False, reps=200):
    q = dev.q
    scan = Q.ramsey(q, Sweep(0.01, 0.01 + step / scale * (n - 1), n), detuning=detuning * scale)
    return Measure(replace(scan, fit=fit_ramsey_node(detuning * scale)), check=Verdict.of,
                   propose=lambda r: {"q:qubit.f_ge": q.f_ge + r["delta"]})
```

```
labdev submit bf5 mmlab.calib:run phase=readout --config rebuild-graph-0.40mA
labdev submit bf5 mmlab.calib:run phase=qubit --config rebuild-graph-0.40mA
labdev submit bf5 mmlab.calib:run phase=qubit rerun=q:qubit.pi_ef_gain          # only the nodes below a change
```

## The contract (`mmlab/core/node.py`)

| Part | What it does |
|---|---|
| `@node(reads, writes, span=, reps=, group=, skippable=, restart_at=, extra_rules=)` | Native keys `target:key`; `*` matches any run of characters. A plain key must be in the schema (`mmlab/core/keys.py`). `span` names the parameter that the widen rules scale; `reps` the one that more_reps scales. |
| `Measure(scan, check, propose, recentre)` | What a node returns. A seed returns its proposal dict instead (reads and writes, no scan). |
| The view | The node gets a `Device` whose values refuse every key outside `reads` (`UndeclaredRead`), also inside the check and the proposal. A proposal outside `writes` is refused (`UndeclaredWrite`); a value that fails the schema is refused. |
| `audit(node, dev)` | Builds the node through its view and compares the keys it read, and the keys its pulses record (`Pulse.reads`, `Readout.reads`), with `reads`. A declared key that nothing reads is a stale declaration. `tests/test_calib_nodes.py` audits every node on the bf5 configuration. |
| `Verdict(ok, reason, info, text)` | `reason` is a `Reason`: EDGE, NOISE, OUT_OF_BAND, UNRESOLVED, SCAN_TOO_SHORT, SHAPE, LIMIT, READOUT, NO_FIT, CHANGE_TOO_LARGE, NOT_CONVERGED, JOB_ERROR. `Verdict.of(result)` reads the code of the fitting check (below); `within(...)` is the change limit; `first(...)` combines. |
| `Graph(nodes)` | In list order, an edge goes from a node that writes a key to each later node that reads it. `below(name)`, `readers(keys)`, `rerun(names or keys)`. |
| `Runner(graph, backend)` | Runs the nodes in order. For each node: build through the view, acquire, check, propose; write the accepted values. On a failure, a rule by reason (below). A node with no rule left stops the run, or, if it is `skippable`, puts back every value its `group` wrote in this run and skips the rest of the group. |
| `LabdevBackend(ctx)` | A scan with a `run_in(ctx, extra)` method acquires itself (the acceptance port nodes). Values from `ctx.device()` (labdev's job context shows the values set so far in the job), writes with `ctx.set_param`, one labdev run per node attempt (`mmlab.core.run.run`; experiment `node.<name>`; the run's result holds the fit, `ok` = the node's verdict, `reason`, `reason_code`, `proposed`, the check numbers; its cfg holds the node, its parameters and the rule). |

### Reason codes, not phrases

The old autocal chose its recovery by matching phrases of the check messages (`experiments/autocal/_core.py` `EDGE`, `NOISE`). Now every check in `fitting/` tags its reason with a code: `first_failure([(passed, text, code), ...])` returns a `fitting.quality.Why`, a `str` (so every reader of the text keeps working) with a `code` attribute (`edge`, `noise`, `out_of_band`, `unresolved`, `scan_too_short`, `shape`, `limit`, `readout`). The node estimators copy the code into the result as `reason_code` (labdev stores it), and `Verdict.of` turns it into a `Reason`. A failed fit (no code) is NO_FIT.

### Recovery rules (`node.RULES`)

| Rule | Reasons | Tries | Action |
|---|---|---|---|
| recentre | EDGE | 1 | move the scan centre to the fitted value (`Measure.recentre`) |
| widen | EDGE, OUT_OF_BAND | 2 | `span` x3, then x9; after a pass, run again at the normal settings (with the new values) |
| lengthen | SCAN_TOO_SHORT | 2 | `span` x3, then x9 (no repeat: the decay sets the length) |
| narrow | UNRESOLVED | 1 | `span` / 3 |
| more_reps | NOISE, NO_FIT | 1 | `reps` x3 |
| widen_noise (opt-in: `extra_rules`) | NOISE | 1 | `span` x3 (after more_reps; only the storage `ea_gain` node, 12-18) |
| retry | JOB_ERROR | 1 | the same again |
| restart | NOT_CONVERGED | 1 | write the step's newest values, then restart the run at `restart_at` (one extra round per restart node in a run; a later skip of the group puts these values back too) |

CHANGE_TOO_LARGE, SHAPE, LIMIT and READOUT have no rule: they need a person or a seed rule. A node has at most 3 recoveries (`max_tries`, as autocal since 12-13). The old autocal's `locate` rule (take the centre of a widened scan whose fit is poor) is not carried over; recentre covers its use on the qubit.

### Checkpoints

labdev stores a configuration version when a job ends (also when it fails or returns ok false; `labdev/worker.py` `store_config`). It has no call to store a version in the middle of a job. So one job runs one phase, and the phases are chained with `after_job` (`mmlab.calib.chain(setup, config, phases)`): a phase that stops returns ok false, and labdev skips the jobs after it. The values of the nodes that passed before a stop are in the version of that job.

## The readout and qubit phases (`mmlab/calib/qubit.py`)

| Phase | Node | Writes | Old autocal step |
|---|---|---|---|
| readout | `resonator` (only with `res_spec=true`) | nothing (report) | `readout.res_spec` |
| readout | `readout` | `q:readout.{phase, threshold, Ig, Ie}` | `readout.single_shot` |
| qubit | `ge_spec` (100 MHz, 1000 points; limit 40 MHz) | `q:qubit.f_ge` | `qubit.ge_spec` |
| qubit | `ge_ramsey` (1 MHz, 10 us) | `q:qubit.f_ge` | `qubit.ge_ramsey` |
| qubit | `ge_amprabi` (gain 0 .. 18000 DAC) | `q:qubit.{pi_gain, hpi_gain}` | `qubit.ge_amprabi` |
| qubit | `ge_ramsey_fine` (0.1 MHz, 100 us, active reset) | `q:qubit.f_ge`, `q:qubit.T2r` (when resolved) | `qubit.ge_ramsey_fine` |
| qubit | `t1_ge` (0 .. 1980 us) | `q:qubit.T1` | `qubit.t1_ge` |
| qubit | `echo` (0 .. 600 us, 4 fringe periods) | `q:qubit.T2e` | new |
| qubit | `ef_spec` (25 MHz around f_ef; limit 10 MHz) | `q:qubit.f_ef` | `qubit.ef_spec` |
| qubit | `ef_ramsey` (0.1 MHz, 80 us, active reset) | `q:qubit.f_ef` | `qubit.ef_ramsey` |
| qubit | `ef_amprabi` (gain 0 .. 17880 DAC) | `q:qubit.{pi_ef_gain, hpi_ef_gain}` | `qubit.ef_amprabi` |
| qubit | `ef_ramsey_fine` (0.1 MHz, 100 us) | `q:qubit.f_ef` | `qubit.ef_ramsey_fine` |
| qubit | `t1_ef` (0 .. 1000 us, 1000 reps; two exponentials with `q:qubit.T1` fixed) | `q:qubit.T1_ef` | `qubit.t1_ef` |
| qubit | `single_shot_final` (F >= 0.85) | `q:readout.{phase, threshold, Ig, Ie, confusion.plain}` | `qubit.single_shot_final` |
| qubit | `active_reset` (heralded; F >= 0.85, herald keeps >= 50 %) | `q:readout.confusion.active_reset` | new |

Differences from the old autocal, on purpose:

- SCAN_TOO_SHORT: a decay (T1, T1_ef, echo) is accepted only when its time is at most half the scan and its error at most 30 %. The old check passed bf5 run c5g5v (T1 215 +- 110 us on a 200 us scan); the new one refuses it (`tests/test_calib_nodes.py`, real-data pin) and the rule makes the scan 3x longer.
- The amplitude Rabis sweep their own gain, so they do not read (or declare) the old pi gain: a new pi gain makes the Rabi run again only through the nodes that play the pulse. The audit found this.
- Relax times (node parameter `relax`, us) are the old steps': 250 for ge_spec and the fine ge Ramsey, 500 for ef_spec, 2500 for the others. The new echo and active-reset nodes use the configuration's `q:readout.relax_delay`.
- Echo and the active-reset check are new; the old autocal has no error amplification for the bare qubit, so neither has the graph.
- Ramsey frequency from the timeline frame convention (`delta = detuning - fringe frequency`), the same candidate as the old `f_adjust` (the smaller of the two) whenever the fringe frequency is positive.

## What the graph replaced

- `mmlab.autocal:autocal` runs the readout and qubit phases as these graphs, first in the same job (`mmlab.calib.run` per phase, values with `ctx.set_param`); the v1 phases after them (ladder, manipulate, storage, Floquet, acceptance) are built from the configuration the graph wrote. A stopped graph phase stops the job (ok false) before any v1 phase. `steps`, `start_at`, `stop_at` and `overrides` apply to the v1 phases; the graph takes `only`, `rerun` and `params` through `mmlab.calib:run`.
- The graph needs a configuration with native keys. The calibrated bias branches `flux-0.15mA`, `flux-0.40mA`, `flux-0.45mA` are still in the v1 form: migrate each (`mmlab.migrate:native`) before an autocal with readout or qubit runs on it. On a v1-form branch `mmlab.autocal` refuses those phases with that message; the v1 phases still run there.
- Deleted from `experiments/autocal/_qubit.py`: `phases()` and the steps only it used (resonator spectroscopy, ge/ef spectroscopy, the Ramsey and T1 evaluations, the ef Rabi settings); `default_phases` no longer has readout and qubit. Kept, because other code uses them: the single-shot settings and check (`SINGLESHOT`, `SS_RESET`, `_ss_eval`: manipulate.single_shot_ar), the Ramsey and Rabi fits of a job (`ramsey_fit`, `rabi_fit`: ladder, manipulate), and the ge/ef Ramsey and Rabi step settings that guan's notebooks import (`GERAMSEY`, `EFRAMSEY`, `ramsey_pre`, `AMPRABI`, `amprabi_pre`, `_amprabi_eval`; `measurement_notebooks/guan/20261210_*.py`).

## Tests

- `tests/test_core_node.py` (pure, a fake backend with scripted results): edges and re-run sets, read and write enforcement (also inside the check), the audit, the rule per reason and its budget, the 3-try cap, a change too large stops and keeps the passed values, a skip puts back its group, a restart, a job error retried once, reason codes from the real fitting checks.
- `tests/test_calib_nodes.py`: every node reads exactly what it declares on the bf5 0.40 mA configuration; the qubit graph's edges; SCAN_TOO_SHORT on synthetic data and on the stored run c5g5v.
- `tests/labdev/test_calib_sim.py` (labdev env, the core's mock board and simulator, known truth): the readout and qubit phases through `mmlab.calib.run` end with the true f_ge, f_ef, pi gains, T1, T1_ef, T2E and an aligned readout; t1_ge passes through SCAN_TOO_SHORT -> lengthen; a forced failure (the ef line 15 MHz away) stops at ef_spec with CHANGE_TOO_LARGE and keeps the ge values; a noisy Ramsey gets more reps and passes; `only=` runs only the named nodes.

## Findings on the device

- **T1_ef needs two exponentials (fixed since 12-18).** The ef T1 sequence (pi_ge, pi_ef, wait, pi_ge, read) does not give one exponential: the e population that f decays into, and its slow decay to g (T1 ~ 350 us), have their own readout blobs, so a one-exponential fit on any IQ axis mixes the fast and the slow part, with weights set by the axis. Refits of the same runs (bf5 12-17, 0..495 us, 50 reps): c3ay2.11 principal axis 156 / I 67 / Q 252 us; c6by4 103 / 55 / 148; c2jw2 94 / 123 / 25; the old autocal's c28m5.11 (Q) 187 us. A two-exponential fit with T1 fixed gives 90-110 us for c3ay2.11 and c2jw2, with 40-130 us errors at 50 reps. This limited the old autocal, the timeline experiment and the first node alike. Since stream G (12-18) the `t1_ef` node fits two exponentials with the qubit T1 fixed (`fitting.decay.fit_t1_ef`; it reads `q:qubit.T1`, so a new T1 makes it run again) on 0 .. 1000 us with 1000 reps (stream F: about 10 % error at T1_ef ~ 100 us), and keeps SCAN_TOO_SHORT (error above 30 % or T1_ef above half the scan: lengthen). On the 50-rep runs above the new estimator gives 64-177 us with 27-58 % errors: three of the four are refused as SCAN_TOO_SHORT (`tests/test_calib_m1.py`, real-data pins). `q:qubit.T1_ef` is a real value again; still no node reads it.
- **Echo with a fringe.** A zero-detuning echo (decay of I, T1 model, 0..300 us) gave T2E 141(18) us (c3ay2.6); the fringe method (virtual detuning, exponential envelope) gave 188-246 us on 0..400 us (stream C, chdr9 / cer44). The fringe separates the decay from the drift of the offset. The echo node uses the fringe (4 periods over 600 us) since c1748c4.
- **Relax.** T1, T1_ef and echo run with 2500 us relax (7 x T1), so the qubit starts in g.

## On the device (bf5, coupler 0.4 mA)

2026-12-17, coupler 0.4 mA. The graph ran on `rebuild-graph-0.40mA` (from `rebuild-native-0.40mA`), the old autocal (`mmlab.autocal:autocal ladder=readout,qubit`, the v2 ports) on `rebuild-graph-v1-0.40mA` (from `rebuild-0.40mA`, v1 form), interleaved, one job at a time: G1 18:25-18:36, O1 18:38-18:46, G2 18:48-18:59, O2 19:00-19:12. Every graph node passed on its first try in both runs; the old autocal passed every step (O2: ef_spec once more with 3x reps, low SNR).

Jobs and runs: G1 = c9qf8 (readout), c3ay2 .. c3ay2.13 (qubit); G2 = cqe3r, c76xj .. c76xj.13; O1 = c28m5 .. c28m5.12; O2 = caes2 .. caes2.13. Gains in v1 DAC units (fraction x 32766). Errors: the graph's fit errors (the old autocal does not store them).

| value | relax (us) | G1 | O1 | G2 | O2 | fit error (graph) | verdict |
|---|---|---|---|---|---|---|---|
| f_ge (MHz) | 250 (fine Ramsey) | 3563.00039 | 3563.00045 | 3563.00390 | 3563.00479 | 0.09 kHz | agree: G1-O1 0.06 kHz, G2-O2 0.9 kHz. The qubit moved +3.5 to +4.3 kHz between 18:40 and 18:55, so the f_ge agreement is limited by the drift, not by the code |
| pi_ge gain | 2500 | 6847 | 6834 | 6858 | 6863 | 18 | agree (spread 11 / 29) |
| hpi_ge gain | 2500 | 3373 | 3383 | 3387 | 3402 | ~9 | agree (spread 14 / 19) |
| T1 (us) | 2500 | 357 | 331 | 373 | 365 | 18-20 | agree (spread 16 / 34) |
| f_ef (MHz) | 2500 | 3419.58461 | 3419.57746 | 3419.59581 | 3419.58884 | 0.9-1.4 kHz | agree within the repeat spread (11 kHz in each method; means 7 kHz apart). The ef Ramsey beats (known, 5-10 kHz) |
| pi_ef gain | 2500 | 5634 | 5653 | 5634 | 5654 | 14 | 20 DAC (0.35 %) apart, each method repeats to 1 DAC: 1.4 x the fit error. Small; a 0.35 % gain error is a 3e-5 population error. Candidate cause: the fit axis (old: I, graph: principal IQ axis) |
| hpi_ef gain | 2500 | 2789 | 2824 | 2802 | 2817 | ~7 | 25 DAC (0.9 %) apart; same remark |
| T1_ef (us) | 2500 | 156 | 187 | 98 | 225 | 10-17 | indicative only (Findings): spread 98-225 in both methods |
| T2E (us) | 2500 (config) | 141 (decay of I) | - | 262 +- 16 (fringe) | - | | new node; G2 with the fringe method agrees with stream C (194, 246) |
| final single shot F | 2500 | 0.961 | 0.957 | 0.957 | 0.954 | | agree |
| readout phase (deg) | 2500 | 148.8 | 150.2 | 148.2 | 149.0 | | agree (different branches: same within 2 deg) |
| active reset F (herald kept) | config | 0.983 (0.988) | - | 0.980 (0.992) | - | | new node |

Relax per node: ge_spec and the fine ge Ramsey 250 us, ef_spec 500 us, all others 2500 us (the old autocal's settings); echo and the active-reset check: the configuration's 2500 us. Graph job time: readout 35 s, qubit 9.6 min; old autocal readout+qubit 8.8 / 11.4 min.

## The ladder and manipulate phases (`mmlab/calib/m1.py`, stream G, phase 2)

Status: 2026-12-18. Branch `labdev-guan/m1-nodes`. The nodes run the M1 timelines of `mmlab/m1.py` (stream E) with the M1 estimators of `fitting/` (stream F) and autocal's limits. Settings are the old phases' (`experiments/autocal/_ladder.py`, `_manipulate.py`; rest frame), in v2 units.

```
labdev submit bf5 mmlab.calib:run phase=ladder top=2 --config rebuild-graph-m1-0.40mA
labdev submit bf5 mmlab.calib:run phase=manipulate --config rebuild-graph-m1-0.40mA
labdev submit bf5 mmlab.calib:run phase=ladder rerun=M1:chi_ef        # only the nodes a change reaches
```

| Phase | Node (per rung or sideband) | Scan (old autocal settings) | Writes |
|---|---|---|---|
| ladder | `<tr>.seed` (no scan) | photon 0: the qubit f_ge / f_ef, gain kept within 10 % of the qubit pi gain; photon 1: photon 0 + chi; photon n >= 2: linear from the two rungs below | `M1:ladder.<tr>.pi.{freq, gain}` (+ `hpi.freq` on g0-e0) |
| ladder | `<tr>.ramsey` | 0.2 MHz, 75 x 0.05 us, 250 reps | `pi.freq` (+ `hpi.freq` on g0-e0) |
| ladder | `<tr>.amprabi` | gain 50 + 450 k DAC to full scale (73 points), 100 reps | `pi.gain` |
| ladder | `<tr>.ea_pi_gain` | +- 500 DAC, 25 gains, N = 1 .. 10 | `pi.gain` |
| ladder | `g0-e0.ea_hpi_gain` | +- 2000 DAC, 25 gains, N = 1 .. 10 | `hpi.gain` |
| ladder | `f<n>-g<n+1>.seed` (n >= 1, no scan) | energy conservation (below) | `pi.freq` |
| ladder | `f0-g1.qspec` | 1965 .. 2010 MHz, 1500 points, 20 us probe at 1000 DAC, relax 200 us; width <= 5 %, snr >= 5 (n >= 1: no spectroscopy since 12-18, see "Phase 2 follow-ups") | `pi.freq` |
| ladder | `<sb>.chevron` | f - 5 .. f MHz (11) x plateau 2.0 .. 4.4 us (25), 100 reps; f0 of the rate fit (AUTOCAL_LADDER) | `pi.freq` (+ `M1:swap.freq` for f0-g1) |
| ladder | `<sb>.lenrabi` | plateau 0.0075 + 0.045 k us (50) | `pi.length` (+ `M1:swap.pi`) |
| ladder | `<sb>.ea_freq` | +- 0.2 MHz (50), N = 1, 4, .. 22, final state e | `pi.freq` (+ `M1:swap.freq`) |
| ladder | `<sb>.n1_map` | +- 0.6 MHz (49) x 0.85 .. 1.15 pi (5), 250 reps; change <= 0.3 MHz | `pi.freq` (+ `M1:swap.freq`) |
| ladder | `<sb>.lenrabi_final` | 100 points over 3 pi (1.5 pi until 12-18) | `pi.length` (+ `M1:swap.pi`) |
| manipulate | `revival_time` | one photon, wait 0.01 + 0.02 k us (200), 200 reps; change <= 30 % | `M1:revival_time` |
| manipulate | `parity_freq` | M1:freq +- 30 MHz in 0.6 MHz steps (100), 0.1 us Gaussian at 1000 DAC, 500 reps; change <= 10 MHz | `M1:freq` |
| manipulate | `cavity_ramsey` | alpha 0.38, 3 MHz, 100 x 0.01 us, 500 reps, slow qubit pi | `M1:freq` |
| manipulate | `single_shot_ar` | 5000 shots after the M1 active reset (no ef reset, g herald, parity herald); F >= 0.85 | `q:readout.confusion.active_reset` |
| manipulate | `gain_to_alpha` | alpha 0 .. 1.15 (41), both parity signs, M1 active reset, 2000 reps; confusion correction; VACUUM_AUTOCAL; each value within 15 % | `M1:gain_to_alpha`, `M1:alpha_scale` |

All relax times are 2500 us except the sideband spectroscopy (200 us) and the chevron (the configuration's `q:readout.relax_delay`), as the old steps. Recovery: the rules of `node.RULES` by reason; `span` per node: Ramsey `scale`, amplitude Rabi and length Rabi `step`, error amplification `band`, spectroscopy `span`, chevron `width`. The error amplification nodes recentre only on a clean peak at the edge (`edge_only`, as the old `recentre`); the chevron and the parity spectroscopy recentre on the fitted line. The old `locate` rule is not carried over: recentre covers its one use (a clean peak beside the window). The old phases were not skippable, nor are these nodes.

Differences from the old phases, on purpose:

- Rest frame only. The old 'driven' frame (frequency error amplification of the rungs, seeds from a start-of-run table) is not carried over: `mmlab.autocal` refuses `ladder_frame=driven`.
- The sideband seed for n >= 1 is energy conservation: f<n>-g<n+1> = f<n-1>-g<n> + (g<n>-e<n> - g<n-1>-e<n-1>) + (e<n>-f<n> - e<n-1>-f<n-1>) - kerr, from the rungs this run has just calibrated. The old rule added the offset of the start-of-run table; a node cannot read that (the lower value is overwritten before the seed runs). On the bf5 0.40 mA table the rule predicts the stored f1-g2 to 15 kHz and f2-g3 to 32 kHz. The old f0-g1 seed kept the stored value: there is no f0-g1 seed node.
- The N = 1 map's jump limit is CHANGE_TOO_LARGE (a person looks), not a failed fit.
- `single_shot_ar` writes only `q:readout.confusion.active_reset` (the old step also wrote the readout rotation and threshold from the active-reset shot; those belong to the qubit phase).
- The 1D estimators read the trace on its principal IQ axis (the old steps: avg I).
- `M1:revival_time` has its native meaning (the wait between the pi/2 pulses): 30 ns longer than the old port's number for the same physics (`docs/labdev/sequencer.md`, M1).
- The gain-to-alpha estimator applies the confusion correction with `q:readout.confusion.active_reset`, as v1 `bin_ss_data` did (without it `alpha_scale` is lower by P(e|e) - P(e|g)).

The f0-g1 pulse is stored twice (`docs/labdev/keys.md`): `M1:ladder.f0-g1.pi.*` (what `dev.M1.sideband(0)` and every node reads) and the M1 row of the v1 swap table, `M1:swap.*` (what the ports' `man` gate reads: the storage and Floquet phases). The sideband nodes read only `M1:ladder.f0-g1.pi.*` and write both: `M1:swap.freq` with the frequency (chevron, EA, N = 1 map) and `M1:swap.pi` with the length (both length Rabis), as the old steps' `ds_item` did. `M1:swap.gain` and `swap.hpi` are not written (the old steps did not either). The two copies can differ on old configuration sets until a node writes them.

### On the device (bf5, coupler 0.40 mA)

2026-12-17/18. The graph (G) ran on `rebuild-graph-m1-0.40mA` (from `rebuild-graph-0.40mA`), the old autocal (O, `mmlab.autocal:autocal ladder=ladder,manipulate`, the v2 ports and timelines of labdev 12cefe8) on `rebuild-graph-m1-v1-0.40mA` (from `rebuild-graph-v1-0.40mA`, v1 form). Both ran from commit 0b57113 (before the chi write of the n = 1 Ramsey; that write is tested only in the sim and the pure tests). Interleaved, one job at a time:

| run | jobs (codes) | time | result |
|---|---|---|---|
| G1 | 14748 ladder top=2 (c6erc), 14749 manipulate (cqrb2) | 22:09-22:59 | ok; `f1-g2.qspec` needed more_reps |
| O1 | 14750 ladder,manipulate (crz9s) | 23:01-23:31 | stopped at `ladder.f1-g2.qspec` (SNR 2.0, then 2.9 at 3x reps; limit 3.5) |
| G2 | 14751 ladder top=2 (cp3xv), 14752 manipulate (c8psy) | 23:36-00:31 | ok; `f1-g2.qspec` and `f1-g2.ea_freq` (R^2 0.90) needed more_reps |
| O2 | 14753 ladder,manipulate (c7ayp) | 00:33-01:03 | stopped at `ladder.f1-g2.qspec` (SNR 2.6, then 3.0) |
| O3, O4 | 14754, 14755 ladder=manipulate (cwx7s, cc8ps) | 01:05-01:21 | revival, parity_freq, cavity_ramsey ok; stopped at `single_shot_ar`: old code broken at base (below) |

O2 starts from O1's partial version (the engine stores the configuration at job end, also for a failed job), as G2 starts from G1. O3 starts from O2's partial version (f0-g1 and the photon-0/1 rungs of O2), O4 from O3's. Gains in v1 DAC units (fraction x 32766). Error: the graph's fit error of G1 (the old autocal does not store errors). Relax: 2500 us for every node and step except the sideband spectroscopy (200 us); the chevron uses the configuration's `q:readout.relax_delay` (2500 us).

| value | node / step | G1 | G2 | O1 | O2 | error (G1) | verdict |
|---|---|---|---|---|---|---|---|
| g0-e0 freq (MHz) | g0-e0.ramsey | 3563.0036 | 3563.0105 | 3563.0138 | 3563.0069 | 2.6 kHz | agree: means 3.3 kHz apart, spread 6.9 kHz in each method |
| g0-e0 pi gain | g0-e0.ea_pi_gain | 6880 | 6883 | 6890 | 6882 | 3 | agree: 5 DAC apart, spreads 3 / 8 |
| g0-e0 hpi gain | g0-e0.ea_hpi_gain | 6024 | 6020 | 6021 | 6031 | <1 | agree: 4 DAC apart, spreads 4 / 10 |
| e0-f0 freq (MHz) | e0-f0.ramsey | 3419.5912 | 3419.5919 | 3419.595 | 3419.600 | 3.6 kHz | agree within the error: 5.8 kHz apart (1.6 errors), spreads 0.8 / 5.0 kHz |
| e0-f0 pi gain | e0-f0.ea_pi_gain | 5633 | 5631 | 5631 | 5628 | 1 | agree: 3 DAC apart |
| f0-g1 freq (MHz) | f0-g1.n1_map | 1997.3197 | 1997.3204 | 1997.3315 | 1997.3241 | 8.1 kHz | agree: 7.7 kHz apart, within the error and the O spread (7.4 kHz) |
| f0-g1 pi length (us) | f0-g1.lenrabi_final | 0.5397 | 0.5421 | 0.5357 | 0.5305 | 6.9 ns | 7.8 ns (1.5 %) apart: outside each repeat spread (2.3 / 5.2 ns), within the fit error. Same sign and size as stream E's timeline-vs-port gap (1.3-1.8 %). The first length Rabi too: G 0.5527 / 0.5443, O 0.5377 / 0.5334 (2.4 %). Open: which length is right (an error-amplification check of the length would decide) |
| g1-e1 freq (MHz) | g1-e1.ramsey | 3562.7018 | 3562.7150 | 3562.702 | 3562.711 | 5.4 kHz | agree: 2 kHz apart, spreads 13 / 9 kHz |
| g1-e1 pi gain | g1-e1.ea_pi_gain | 6847 | 6845 | 6849 | 6851 | 1 | 4 DAC (0.06 %) apart, spreads 2 each: negligible (a 0.06 % gain error is a 1e-6 population error) |
| e1-f1 freq (MHz) | e1-f1.ramsey | 3419.3229 | 3419.3378 | 3419.335 | 3419.335 | 2.9 kHz | agree: 4.5 kHz apart, G spread 15 kHz |
| e1-f1 pi gain | e1-f1.ea_pi_gain | 5627 | 5641 | 5631 | 5623 | 2 | agree: 7 DAC apart, spreads 14 / 8 |
| f1-g2 freq (MHz) | f1-g2.n1_map | 1996.7869 | 1996.7739 | - | - | 5.4 kHz | graph only (old stopped). The seed (energy conservation) gave 1996.753 / 1996.774: within 34 kHz of the result |
| f1-g2 pi length (us) | f1-g2.lenrabi_final | 0.3762 | 0.3769 | - | - | 7.1 ns | graph only; repeats to 0.7 ns |
| | | | | **O3** | **O4** | | |
| revival time (us, native) | revival_time | 1.5425 | 1.5304 | 1.5436 | 1.5448 | 3.5 ns | agree: 8 ns apart, G spread 12 ns. Old numbers + 30 ns (the port's convention, `docs/labdev/keys.md`; raw 1.5136 / 1.5148) |
| M1 freq (MHz), parity spectroscopy | parity_freq | 4981.622 | 4981.640 | 4981.610 | 4981.612 | 100 kHz | agree (intermediate value; the cavity Ramsey refines it) |
| M1 freq (MHz) | cavity_ramsey | 4981.5719 | 4981.5708 | 4981.579 | 4981.574 | 8.6 kHz | agree: 5.4 kHz apart, within the error; O spread 4.7 kHz |
| active-reset F (1 - P(e|g) - P(g|e)) | single_shot_ar | 0.983 | 0.985 | - | - | 0.002 | graph only: the old step is broken at base (below) |
| gain_to_alpha | gain_to_alpha | 40.51 | 40.81 | (40.16) | (40.08) | 0.21 | old step not runnable; against stream E's port runs (the old ParityGain experiment, pass 1 / pass 2, in brackets): 1.3 % higher, 1.8x the G spread. E's timeline gave 40.91. Small; the confusion correction and the M1 active reset differ from the port |
| alpha_scale | gain_to_alpha | 0.951 | 0.947 | - | - | 0.004 | graph only |

SNR per node (G1 / G2 / O1 / O2, the fits' own SNR): the graph is not noisier. Examples: g0-e0.ramsey 20.3 / 14.6 / 17.0 / 16.6; f0-g1.lenrabi 16.4 / 11.1 / 11.9 / 12.4; f0-g1.lenrabi_final 11.2 / 11.5 / 11.6 / 12.7; g1-e1.amprabi 8.1 / 8.3 / 7.9 / 9.3; revival 17.7 / 16.0 / 14.8 (O3) / 14.6 (O4); cavity_ramsey 10.0 / 8.7 / 9.1 / 9.7. Stream E's lower SNR on the timelines does not show at the nodes' settings. Job time: graph ladder 36-41 min, manipulate 13 min; old ladder (to the stop at f1-g2) 30 min, old manipulate (to the stop) 7 min.

Findings on the device:

- **f1-g2 spectroscopy is too weak (both codes).** At the old settings (1500 points, 20 us probe at 1000 DAC, relax 200 us) the f1-g2 line has SNR 2.0-3.0 in all four first tries (G1 2.6, O1 2.0, G2 2.7, O2 2.6), under the limit 3.5. With 3x reps the graph reaches 4.2 / 4.4 and passes; the old step reaches 2.9 / 3.0 and stops (probably because the graph reads the principal IQ axis and the old step avg I). So the graph passes this step only because of more_reps. The line sits at 2000.35-2000.59 MHz, 3.5-3.8 MHz above the seed (1996.75-1996.79) and above the chevron result (1996.73), as for f0-g1 (qspec 2000.76 vs chevron 1997.29). A shift from the strong, long probe is the likely cause (not tested). The chevron re-finds the frequency, so the spectroscopy only needs to land within its 5 MHz window. Candidates: drop the f<n>-g<n+1> spectroscopy for n >= 1 (the energy-conservation seed is within 35 kHz) or start it with 3x reps.
- **The old manipulate phase cannot run on labdev (regression since PR #19).** Commit 284d85e removed the `min_fid` argument from `experiments.autocal._qubit._ss_eval`; `_manipulate.py` line 157 still passes it, so `single_shot_ar` raises a TypeError and `gain_to_alpha` never runs (O3, O4). This branch deletes both files.
- **Revival time.** Native 1.53-1.54 us in both codes (above). Stream E's native 1.41 us came from a branch where `q:qubit.f_ge` was 21 kHz above the qubit; the revival pulses play at `q:qubit.f_ge`, and a detuning d moves the one-photon fringe from |chi| to |chi| + d (0.323 instead of 0.296 MHz). The graph runs the revival after the ladder's Ramsey, on resonance.
- **chi.** The stored `M1:chi_ge` (-0.3175 MHz) is stale: the photon-1 Ramsey puts g1-e1 0.302 MHz below g0-e0 (G1 3562.7018 vs 3563.0036). Since 023c806 the n = 1 rung Ramsey writes `M1:chi_ge` / `M1:chi_ef` (new f - photon-0 f), so the revival and the seeds use the measured value.

### What it replaced

- `mmlab.autocal:autocal` runs readout, qubit, ladder and manipulate as graphs (`GRAPH`), in that order, in the same job; `ladder_top` gives the ladder's top; `ladder_frame` other than `rest` is refused. The v1 phases after them are storage, Floquet, acceptance (and storage_rabi on request); `experiments.autocal.default_phases` is the storage phase only.
- Deleted: `experiments/autocal/_ladder.py`, `_manipulate.py`, `_qubit.py` (the last kept only names for the old ladder and manipulate steps and two 12-10 notebooks; those notebooks now carry a "Historical" header: check out labdev 12cefe8 to run them again), `experiments.autocal.seed_sections`, and the ports only these phases ran (`docs/labdev/sequencer.md`, "Ports: deleted or kept": `t2_ramsey`, `t1`, `pulse_probe_ef_spectroscopy`, `error_amplification_2d`, `length_rabi_f0g1_general`, `parity_delay`, `parity_gain`; their schedules frozen in `tests/data/m1_port_frozen.json`).

### Findings (sim)

- The final length Rabi at the old setting (100 points over 1.5 pi, 0.75 of a period) reads the pi length 3-5 % short in `fitting.rabi.fit_length_rabi`, with errors 5-10x too small; on 3 pi it is unbiased. Pinned as a strict xfail (`tests/labdev/test_calib_m1_sim.py`). The node keeps the old 1.5 pi. On the device the graph's final length is 1.5 % longer than the old one (above), not shorter, so the sim bias does not explain that gap. `span_pi=3` is still the recommended change (a separate step, with its own device check). **Correction (12-18, stream J):** the cause was the simulator (unsnapped length steps), not the estimator; see "Fix in passing" in the storage section.

### Tests

- `tests/test_calib_m1.py` (pure): every ladder (to |3>) and manipulate node reads exactly what it declares on the bf5 configuration; a stale declaration and an undeclared read are found (mutations); the ladder order; edges within and across phases (`calib.full_graph`, `calib.rerun_by_phase`); the seed rules on known values, on the stored bf5 table and on the CavityModel's lines; the error-amplification recentre only for a clean edge peak; the N = 1 change limit; the confusion correction and the gain-to-alpha fit on synthetic shots; real-data pins (the chevron c2e3v.11, the four 12-17 ef T1 runs through the new t1_ef estimator).
- `tests/labdev/test_calib_m1_sim.py` (labdev env, CavityModel, known truth): the ladder graph from a spoiled configuration ends with the model's rung frequencies and gains, sideband frequencies and lengths, the g0-e0 pi/2 gain, and the M1 swap row; the manipulate graph ends with the revival time, M1 frequency, gain_to_alpha and the active-reset confusion matrix; a forced failure (an N = 1 change limit nobody can meet) stops at `f0-g1.n1_map` and keeps the values written before; the rerun sets across phases.

## The storage, Floquet and acceptance phases (stream J, phase 3)

Status: 2026-12-18. Branch `labdev-guan/storage-nodes`. Nodes in `mmlab/calib/storage.py`, `floquet.py`, `acceptance.py`; timelines of `mmlab/storage.py` (stream H) plus the Floquet chevron (`mmlab/calib/floquet.py: floquet_chevron`); estimators and seed rules of stream I (`fitting/chevron.py`, `fitting/storage.py`, `fitting/walk.py`, `theory/storage_seeds.py`). One `stors` parameter selects the modes of all three phases (default 4,5,6,7).

```
labdev submit bf5 mmlab.calib:run phase=storage stors=1,2,3,4,5 --config rebuild-graph-st-0.40mA
labdev submit bf5 mmlab.calib:run phase=storage stors=6 params='{"M1-S6.gain_seed": {"gain": 0.183}}'   # a new working gain
labdev submit bf5 mmlab.calib:run phase=floquet stors=4,5,6,7
labdev submit bf5 mmlab.calib:run phase=acceptance stors=4,5,6,7 walk_n=3
```

### Storage (per mode; group `M1-S<k>`, skippable)

| Node | Scan (old settings, v2 units) | Writes | Rule |
|---|---|---|---|
| `M1-S<k>.seed` | none: M2-S<k> + median(M1-Sj - M2-Sj) over the other modes (finding 5) | `swap.freq`, only when the stored value is unset or more than 2 MHz away | |
| `M1-S<k>.spec` | weak line: 151 x 0.08 MHz (+- the 6 MHz change limit; 400 points until 12-18, see S6 below) around swap.freq, 5 us at 1000 DAC, 250 reps, relax 500 us; change limit 6 MHz | `swap.line_freq`, `swap.line_gain`; `swap.freq` only when the line is >= 1 MHz away (cold start) | |
| `M1-S<k>.gain_seed` | none; acts only with the parameter `gain` (a new working gain): shift model through the weak line and the stored swap, pi from the rate linear in gain (finding 15) | `swap.gain`, `swap.freq`, `swap.pi`, `swap.hpi` | |
| `M1-S<k>.chevron` | 11 rows over 6 on-resonance rates around swap.freq (finding 16), 50 lengths to 1.5 periods from the stored pi, 200 reps; STORAGE_FIT + AUTOCAL_STORAGE on P(e) | `swap.freq` = f0, `swap.pi` = 1/(2 rabi), `swap.hpi` | recentre on f0 of a good rate fit (finding 4, once); widen `scale`; narrow when rows are too coarse |
| `M1-S<k>.lenrabi` | 60 points over 3 pi of the chevron pi (finding 12), 300 reps; SWAP_AUTOCAL | `swap.pi`, `swap.hpi` | widen `span_pi` |
| `M1-S<k>.ea_freq_coarse` | 0.3 MHz, 75 points, N = 0..12 step 2, 50 reps; mirror fallback needs mirror quality >= 0.75 (finding 17) | `swap.freq` | recentre (sharp peak, edge) |
| `M1-S<k>.ea_gain` | gain +-15 %, N = 0..6; product baseline < 0.5 | `swap.gain` | recentre (window end; an EDGE the estimator does not move: the window end it hit becomes the centre, 12-18); noise: more_reps, then widen_noise |
| `M1-S<k>.ea_freq_fine` | 0.1 MHz; product fit and mirror centre agree | `swap.freq` | |
| `M1-S<k>.ea_gain_fine` | gain +-5 %, N = 0..12 step 2 (24 pulses); change < 1 % else NOT_CONVERGED | `swap.gain` | recentre (as `ea_gain`); restart at `ea_freq_fine` |
| `M1-S<k>.ea_freq_fine2` | 0.1 MHz; change < 1.5 kHz else NOT_CONVERGED | `swap.freq` | restart at `ea_freq_fine` |

Differences from the old phase, on purpose:
- The estimators read P(e) from the calibrated levels (q:readout.Ig/Ie): the start-level checks need the photon-in-M1 level to be high, whatever the readout phase. The spectroscopy reads the principal IQ axis.
- The seed rules that set a value are seed nodes (5, 15); the rules that set a window (16, 12) are part of the scan node.
- The chevron centres on swap.freq (the swap at the working gain), not on the weak line (offset from it by up to 0.4 MHz, finding 10).
- Convergence is the check of `ea_gain_fine` and `ea_freq_fine2` (the old separate `converged` step had no scan). A gain step of >= 1 % restarts at `ea_freq_fine` at once (the old phase first ran `ea_freq_fine2`).
- The on-request phase `storage_rabi` is gone: `only=M1-S<k>.lenrabi` runs the same scan.

### Floquet

| Node | Scan | Writes |
|---|---|---|
| `M1-S<k>.fl_seed` | none: `floquet_gain` (rate linear in gain, L_eff = length + 3 ramp_sigma) and `floquet_freq` (shift model through the weak line at <= 1000 DAC and the swap; else the swap frequency) | `floquet.gain`, `floquet.freq` |
| `M1-S<k>.fl_locate` | Floquet chevron: +-0.4 MHz in 21 rows x 30 plateaus from 20 ns to 1.5 periods (one program per plateau: a preload_flattop plateau cannot be swept), pi_frac pulses, 100 reps, relax 200 us, active reset with dumps. Rows' rates against the drive time pi_frac x plateau (STORAGE_FIT, AUTOCAL_STORAGE). Start test first: start P(e) >= 0.6, else READOUT (stop); then the resonance row's swap contrast >= 0.15 P(e), else NOISE (more reps). Until 12-18 the test also asked for darkest P(e) <= 0.35: it stopped the clean, low-contrast (0.23-0.25) bf5 chevrons crv6g / c5ktr | `floquet.freq` (f0, moved by the shift model with the gain change), `floquet.gain` (x target / fitted rate) |
| `M1-S<k>.fl_ea_freq_coarse`, `fl_ea_gain_coarse`, `fl_ea_freq_fine`, `fl_ea_gain_fine` | old 11-07 settings (0.1 / 0.05 MHz in 50, 25 % / 15 % in 60; N = 0..7 / 0..8; 100 reps); `check_floquet_ea` | `floquet.freq` / `floquet.gain` |
| `phase_<coarse,fine>.S<A><-S<B>` | `stark_amplification`, 51 phases over +-10 / +-3 deg, n = 0..20 in 4 / 0..40 in 8, 100 reps; `check_stark_phase` (STARK_AUTOCAL) | `M1-S<A>:floquet.phase_from.M1-S<B>` |

Groups: the four EA nodes of a mode (`floquet.M1-S<k>`, skippable); each phase-matrix entry (skippable: the old entry stays). `fl_locate` is not skippable.

### Acceptance

`readout_calibration` (writes `q:readout.confusion.sequential` and `..._modes`) and `walk_n<n>` (writes nothing) run the ported Experiments through a `PortScan` (interim, see "Open design items"). Checks: `CONFUSION_AUTOCAL`, `WALK_AUTOCAL`.

### On the device (bf5, coupler 0.40 mA, 12-18)

Graph (G) on config branch `rebuild-graph-st-0.40mA` (`mmlab.calib:run phase=storage stors=<k>`), old phase (O) on `rebuild-graph-st-v1-0.40mA` (`mmlab.autocal:autocal ladder=storage storage_mode=<k>`, from a detached worktree at labdev 8e8448f, before the old autocal was deleted). Both branches started from the same values. The jobs alternated O / G, one at a time. G ran cef32ab (S4, S1), 8ed7241 (S5, S6, S7; same timelines), e91aeda (S6 again), 224342b (S7 again) and d6dd240 (Floquet). Notebook bf5, tag +rebuild (N20261218-a11a1d).

**06:43-06:56 the mm-infra v2 slot took the board (a daily reservation from the v1 side, seen in labdev's events); results after 06:43 are not comparable** (O acceptance chp6x, G Floquet c3wzn, the health check cfyb7 / c75gy / cv2f6). Storage, as freq (MHz) / gain (DAC) / pi (us). "skipped" means the graph skipped the mode and put its values back.

| Mode | Old phase (O) | Graph (G) | G - O | Notes |
|---|---|---|---|---|
| S4 | 878.8118 / 9738 / 1.6729 (c8jey, 13 min) | 878.8109 / 9763 / 1.6709 (cmr5g, 12 min) | -0.9 kHz, +0.25 %, -0.12 % | Both ok at the first try of every step. gain x pi agrees within 0.14 %. |
| S1 | stopped at spec (czhr9, 4 min) | 351.2193 / 4136 / 1.5287 (cqce9, 17 min) | - | O: spec SNR 3.6, then 4.6 < 5. G: spec NOISE once (passed with 3x reps); `ea_gain_fine` NOT_CONVERGED once (1.2 %), converged on the restart round. 12-14 night: 351.2191 / 4079 / 1.545. |
| S5 | 1055.0227 / 8201 / 2.5806 (cjb2z, 13 min) | 1055.0155 / 8553 / 2.4832 (c93z7, 12 min) | -7.2 kHz, +4.3 %, -3.8 % | Two full swaps (gain x pi within 0.35 %). O lands on another (gain, pi) pair: its 3 us length Rabi holds 0.6 period of a 2.5 us pi (finding 12), and the EA gain then follows the pi it was given. G agrees with the 12-14 night value (1055.016 / 8521 / 2.488). |
| S6 | stopped at spec (cgnr9, 4 min) | skipped (cn3w2 2 min; ckp54 18 min) | - | cn3w2: the 32 MHz spec window held the gain-dependent feature at 1232.8 MHz (finding 15); fixed in e91aeda (window = +- the 6 MHz limit). ckp54: spec 1247.148, then the slow low-gain point (2971-2994 DAC, pi 7.50 us); `ea_freq_fine2` NOT_CONVERGED twice (-5.1 kHz, then -2.0 kHz against the 1.5 kHz limit), so skipped. **Finding:** at the slow low-gain point the frequency does not converge to 1.5 kHz (2-5 kHz residual; the 12-14 night missed by 0.4 kHz). |
| S7 | 1425.5969 / 8924 / 2.1054 (c464m, 17 min) | skipped (cmvw5 15 min; ccan4 8 min) | - | G before the gain scan, both runs: spec 1425.21 / 1425.25, lenrabi pi 2.057 / 2.069, `ea_freq_coarse` 1425.6184. `ea_gain`: cmvw5 noise, edge at the low end, noise on a widened window; with the recentre (224342b) ccan4 SHAPE (width 70 % of the window, product median 0.54: the broad "gain plateau" of 12-14). O passed `ea_gain` (8469 DAC, R^2 0.91) and walked in frequency (1425.62 -> 1425.56 -> 1425.60) to converge at 8924. **Remaining cause: finding 2 (L6)**: the swap frequency moves with the gain, so a gain scan at the frequency of another gain is flat. |
| S2, S3 | not run | not run | | Not needed by the Floquet modes; no time left. |

Floquet (stors 4-7):

| | Old phase (O) | Graph (G) |
|---|---|---|
| Jobs | cgnd5, 21 min, stopped at `phase_fine.S7<-S6` (no product peak) | crv6g (before d6dd240): stopped at `M1-S4.fl_locate` (READOUT: darkest P(e) 0.45 > 0.35). c3wzn (d6dd240, 2 min): stopped at `M1-S4.fl_locate`, NO_FIT twice (100 and 300 reps): P(e) flat at 0.83-0.89 in every row and length, start 0.88 (crv6g / c5ktr: start 0.72, dip band to 0.47). Same config version (28a2530c38ae) and the same scan as c5ktr; only the device changed between 06:39 and 06:49, after the two readout_calibration jobs (c2abs, chp6x). Health check after it (06:54-07:00, d6dd240): readout cfyb7 ok, fidelity 0.964, but the readout phase moved 148.19 -> 249.21 deg (+101 deg; Ig/Ie -7.45 / 1.47 -> -6.86 / 2.18 on the new axis; written); qubit `ge_ramsey_fine` c75gy JOB_ERROR (the board's Pyro server refused the connection, 06:56); S4 length Rabi cv2f6 failed twice: contrast 0.06 at P(e) 0.95 (was 0.39 at 0.64 in cmr5g), the period still matches the stored pi (1.686 us). A readout phase jump plus a refused connection points to a board (QICK server) restart around 06:40-06:56; the swap is still gone after the readout was recalibrated, so more than the readout changed. The S4 locate was not run again. **Open:** check the board (restart, clocks, generator setup) and recalibrate from the qubit up before more storage or Floquet work. |
| Result | No mode got a gain: S4 gain fit error, S5 no product peak (x2), S6 freq no peak (x2), S7 freq fit outside / no peak. It wrote freq S4 878.360, S5 1054.561, S7 1425.592 and two phase entries (probably noise: the graph data show no feature at 878.36). | The seed (shift model, 878.858 MHz / gain 0.18858) is right. Diagnostic c5ktr (300 reps, plateau to 0.41 us) is a clean chevron: f0 878.8457(27), rate 0.190 against the target 0.189, 10 rows, rate form within 2 %. d6dd240 replaced the dark-level test by a contrast test (>= 0.15, else NOISE). |

**Open physics question:** the Floquet swap contrast on M1-S4 is about 0.25 P(e) (0.8 -> 0.5), far below the plain swap's 0.78 on the same mode. Candidates: the preparation, a detuning during the Floquet pulse train (phase or timing per cycle), or the readout mapping after the train.

Acceptance (`readout_calibration` only; the walk needs Floquet): G c2abs min diagonal 0.20 (fidelity n0 0.35, n3 0.40); O chp6x step-4 diagonal 0.04. Both fail, caused by the stale S6/S7 swaps (both codes skipped or stopped on them) that the sequential readout plays; not a code difference.

What the comparison shows:

- Where both codes converge (S4), they agree within 1 kHz and 0.25 % in gain. On S5 they find two different full swaps; the graph's matches the night value, the old one is the known finding 12.
- The graph got past the old phase's two spectroscopy stops (S1, S6: SNR < 5). Reasons: the graph fits the principal IQ axis, has more_reps, and (S6) the narrower window.
- Open in both codes: S6 frequency convergence at its slow low-gain point; S7 gain (L6); the Floquet contrast at 0.40 mA; readout calibration with S6/S7 not calibrated.
- Job time per mode is about the same (12-18 min).

### Phase 2 follow-ups (in `mmlab/calib/m1.py`)

- **f<n>-g<n+1> spectroscopy for n >= 1 removed.** The energy-conservation seed centres the chevron (offset 0, the same 5 MHz window). Reason: at the old settings the line has SNR 2.0-3.0 on bf5 in both codes, it reads 3.5-3.8 MHz above the resonance, and the seed is within 35 kHz of the N = 1 map result. 3x reps would cost 3 x 15 min for a number that only places a 5 MHz window. Sim: `tests/labdev/test_calib_m1_sim.py` (f1-g2 spoiled by 0.7 MHz: the seed and the chevron find it).
- **`lenrabi_final` over 3 pi** (was 1.5 pi). 1.5 periods fix the frequency better than 0.75. The 3-5 % short pi on 1.5 pi in the sim was a simulator defect (next section), not the estimator; with the fix both spans are unbiased. The strict xfail is now a passing test (3 pi and 1.5 pi).
- **Kerr node** `kerr` (manipulate, with `kerr=true`): `mmlab.m1.cavity_kerr` at 5 displacements 0.5-1.7, 161 waits over 8 us, 1 MHz virtual detuning, 300 reps; `assess_kerr_ramsey` (TRUST); UNRESOLVED widens the window; |K| > 0.1 MHz is CHANGE_TOO_LARGE. Writes `M1:kerr`.

### Autocal on the graphs (12-18)

`mmlab.autocal:autocal` runs the phases of `mmlab.calib` in ladder order (readout, qubit, ladder, manipulate, storage, floquet, acceptance) through `mmlab.calib.run`, and stops at the first phase that stops. It needs a native configuration. Deleted: `experiments/autocal/` (`_storage.py`, `_floquet.py`, `_walk.py`, `_core.py`, `_checks.py`, `_util.py`, `__init__.py`), `tests/test_autocal.py`, `tests/test_autocal_floquet_walk.py`, `tests/labdev/test_storage_chevron.py`. Moved: `port_class` (v1 class name -> port) to `mmlab.jobs`; the gate-to-pulse-table helper of `run_grid` now calls `MM_dual_rail_base` directly. The fit tests call the `fitting/` check functions with their `AUTOCAL` limits instead of `_checks.py`. Notebooks that import the deleted names have a header line (guan's three 12-10 notebooks; two cells of each of jonginn's `Autocalibrate.py` and `single_qubit_manualcalibrate.py`).

Ports that the old autocal named and that no job code uses now: `ErrorAmplificationExperiment` and `SidebandStarkAmplificationExperiment` / `...Program` (the nodes use the storage timelines). They stay: the notebooks use them through `meas.<Name>`, and `tests/labdev/test_port_*.py`, `test_storage_equivalence.py` and `test_storage_fits.py` use them as references. `SidebandGeneralExperiment` stays in use (`mmlab.jobs.run_grid`); the two sequential readout ports are the acceptance nodes' `PortScan`.

### Fix in passing

**The simulator played unsnapped swept pulse lengths (49ebc25).** The compiler plays a swept pulse length with its start and step rounded to whole generator fabric cycles, and reports those values as the data's x. The simulator played the requested steps. On the f0-g1 sideband (399.36 MHz fabric clock) the requested / played step ratio is 1.052, 1.052 and 0.956 for the three length Rabi spans: exactly the fitted / true Rabi frequency of the old strict xfail (0.4999 / 0.5016 / 0.548 against 0.5268). Now `timeline.snap_pulse_steps` is the one rule; `compile._gen_snap` and `Responder.load` both call it (`tests/labdev/test_sim_played_lengths.py`). The storage and Floquet sim tolerances that the defect forced wider are tightened (full swap abs 0.01, Floquet swap fraction rel 0.01, locate gain rel 0.03).

`fitting.oscillation.max_freq` capped the fitted frequency at 50 periods of the scan when that was above the Nyquist frequency (scans under ~100 points). A sampled sine above the Nyquist frequency has the same residual as its alias below it: a 24-point Floquet chevron row fitted 3.85 MHz instead of 0.26 MHz in the sim. The bound is now the Nyquist frequency of the smallest step. Effect on the pinned runs: one stored swap Rabi (cbj9d) moves by 3e-9 relative.

## Open design items

- **A phase that depends on an earlier measurement.** The sequential multiparity readout (acceptance) plays the second pi/2 of bit 1 at a phase chosen by the bit-0 read. The timeline IR has `branch` (play pulses when a read is excited) but no frame or phase that depends on a read, by design. So the acceptance nodes run the port Experiments (interim). Two options: (a) extend the IR: a conditional virtual Z, `branch(readout, vz(frame, deg))`, which the compiler lowers to a phase register written on the read (v1 did this); the simulator then needs per-shot frame phases. (b) Keep the IR and use a non-adaptive readout: bit 0 (parity), bit 1 at phase 180 (0 vs 2), bit 2 at phase 90 (1 vs 3), and choose with bit 0 in the analysis. This costs one more readout per mode, and the confusion calibration absorbs the extra decay. Recommendation: (a). It keeps the device sequence of the calibrated walks of 12-01, and active reset with a phase correction needs the same thing later.
