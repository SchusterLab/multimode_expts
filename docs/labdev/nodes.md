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
| `@node(reads, writes, span=, reps=, group=, skippable=, restart_at=)` | Native keys `target:key`; `*` matches any run of characters. A plain key must be in the schema (`mmlab/core/keys.py`). `span` names the parameter that the widen rules scale; `reps` the one that more_reps scales. |
| `Measure(scan, check, propose, recentre)` | What a node returns. A seed returns its proposal dict instead (reads and writes, no scan). |
| The view | The node gets a `Device` whose values refuse every key outside `reads` (`UndeclaredRead`), also inside the check and the proposal. A proposal outside `writes` is refused (`UndeclaredWrite`); a value that fails the schema is refused. |
| `audit(node, dev)` | Builds the node through its view and compares the keys it read, and the keys its pulses record (`Pulse.reads`, `Readout.reads`), with `reads`. A declared key that nothing reads is a stale declaration. `tests/test_calib_nodes.py` audits every node on the bf5 configuration. |
| `Verdict(ok, reason, info, text)` | `reason` is a `Reason`: EDGE, NOISE, OUT_OF_BAND, UNRESOLVED, SCAN_TOO_SHORT, SHAPE, LIMIT, READOUT, NO_FIT, CHANGE_TOO_LARGE, NOT_CONVERGED, JOB_ERROR. `Verdict.of(result)` reads the code of the fitting check (below); `within(...)` is the change limit; `first(...)` combines. |
| `Graph(nodes)` | In list order, an edge goes from a node that writes a key to each later node that reads it. `below(name)`, `readers(keys)`, `rerun(names or keys)`. |
| `Runner(graph, backend)` | Runs the nodes in order. For each node: build through the view, acquire, check, propose; write the accepted values. On a failure, a rule by reason (below). A node with no rule left stops the run, or, if it is `skippable`, puts back every value its `group` wrote in this run and skips the rest of the group. |
| `LabdevBackend(ctx)` | Values from `ctx.device()` (labdev's job context shows the values set so far in the job), writes with `ctx.set_param`, one labdev run per node attempt (`mmlab.core.run.run`; experiment `node.<name>`; the run's result holds the fit, `ok` = the node's verdict, `reason`, `reason_code`, `proposed`, the check numbers; its cfg holds the node, its parameters and the rule). |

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
| retry | JOB_ERROR | 1 | the same again |
| restart | NOT_CONVERGED | 1 | restart the run at `restart_at` |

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
| qubit | `t1_ef` (0 .. 495 us) | `q:qubit.T1_ef` (indicative, see Findings) | `qubit.t1_ef` |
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

- **T1_ef is an indicative value.** The ef T1 sequence (pi_ge, pi_ef, wait, pi_ge, read) does not give one exponential: the e population that f decays into, and its slow decay to g (T1 ~ 350 us), have their own readout blobs, so a one-exponential fit on any IQ axis mixes the fast and the slow part, with weights set by the axis. Refits of the same runs (bf5 12-17, 0..495 us, 50 reps): c3ay2.11 principal axis 156 / I 67 / Q 252 us; c6by4 103 / 55 / 148; c2jw2 94 / 123 / 25; the old autocal's c28m5.11 (Q) 187 us. A two-exponential fit with T1 fixed gives 90-110 us for c3ay2.11 and c2jw2, with 40-130 us errors at 50 reps. This limits the old autocal, the timeline experiment and the node alike. Until a fixed-T1 two-exponential estimator (with more reps) replaces it, `q:qubit.T1_ef` is indicative only; no node reads it (`tests/test_calib_nodes.py`).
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
