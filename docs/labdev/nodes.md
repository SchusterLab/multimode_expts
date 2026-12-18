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
| qubit | `echo` (0 .. 300 us) | `q:qubit.T2e` | new |
| qubit | `ef_spec` (25 MHz around f_ef; limit 10 MHz) | `q:qubit.f_ef` | `qubit.ef_spec` |
| qubit | `ef_ramsey` (0.1 MHz, 80 us, active reset) | `q:qubit.f_ef` | `qubit.ef_ramsey` |
| qubit | `ef_amprabi` (gain 0 .. 17880 DAC) | `q:qubit.{pi_ef_gain, hpi_ef_gain}` | `qubit.ef_amprabi` |
| qubit | `ef_ramsey_fine` (0.1 MHz, 100 us) | `q:qubit.f_ef` | `qubit.ef_ramsey_fine` |
| qubit | `t1_ef` (0 .. 495 us) | `q:qubit.T1_ef` | `qubit.t1_ef` |
| qubit | `single_shot_final` (F >= 0.85) | `q:readout.{phase, threshold, Ig, Ie, confusion.plain}` | `qubit.single_shot_final` |
| qubit | `active_reset` (heralded; F >= 0.85, herald keeps >= 50 %) | `q:readout.confusion.active_reset` | new |

Differences from the old autocal, on purpose:

- SCAN_TOO_SHORT: a decay (T1, T1_ef, echo) is accepted only when its time is at most half the scan and its error at most 30 %. The old check passed bf5 run c5g5v (T1 215 +- 110 us on a 200 us scan); the new one refuses it (`tests/test_calib_nodes.py`, real-data pin) and the rule makes the scan 3x longer.
- The amplitude Rabis sweep their own gain, so they do not read (or declare) the old pi gain: a new pi gain makes the Rabi run again only through the nodes that play the pulse. The audit found this.
- The relax time is the configuration's `q:readout.relax_delay` (2500 us on bf5 0.40 mA) for every node; the old steps used 250 us (ge spec, fine ge Ramsey) and 500 us (ef spec). A node parameter once `mmlab/qubit.py` takes one (stream C, part 2).
- Echo and the active-reset check are new; the old autocal has no error amplification for the bare qubit, so neither has the graph.
- Ramsey frequency from the timeline frame convention (`delta = detuning - fringe frequency`), the same candidate as the old `f_adjust` (the smaller of the two) whenever the fringe frequency is positive.

## Tests

- `tests/test_core_node.py` (pure, a fake backend with scripted results): edges and re-run sets, read and write enforcement (also inside the check), the audit, the rule per reason and its budget, the 3-try cap, a change too large stops and keeps the passed values, a skip puts back its group, a restart, a job error retried once, reason codes from the real fitting checks.
- `tests/test_calib_nodes.py`: every node reads exactly what it declares on the bf5 0.40 mA configuration; the qubit graph's edges; SCAN_TOO_SHORT on synthetic data and on the stored run c5g5v.
- `tests/labdev/test_calib_sim.py` (labdev env, the core's mock board and simulator, known truth): the readout and qubit phases through `mmlab.calib.run` end with the true f_ge, f_ef, pi gains, T1, T1_ef, T2E and an aligned readout; t1_ge passes through SCAN_TOO_SHORT -> lengthen; a forced failure (the ef line 15 MHz away) stops at ef_spec with CHANGE_TOO_LARGE and keeps the ge values; a noisy Ramsey gets more reps and passes; `only=` runs only the named nodes.

## On the device (bf5, coupler 0.4 mA)

DEVICE_TABLE
