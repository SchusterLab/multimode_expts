# DAC small-level floor: code-toggle experiment

At guan's request, added `DacCodeToggleExperiment` (`experiments/single_qubit/dac_code_toggle.py`)
to find the cause of the small-level drive floor on the qubit DAC (first reported on tProc v2 in
`dac-linearity-20261204.pdf`, reproduced on v1 on 2026-12-04). The generator plays its envelope
memory directly (`outsel='input'`, no DDS), so each envelope sample sets one 14-bit DAC code.
Envelope value `4k + 1` with gain 32767 gives code `k` exactly over the whole 14-bit range
(gain 32766 is exact only for `|k| < 4096`). Waveform kinds: `zero`, `pi`, `toggle`, `sine`,
`baseline`. Each kind runs as its own program, so no other qubit envelopes are loaded and
the 32768-sample memory has room for a 3.5 us pattern. Unit test: `tests/test_dac_code_toggle.py`.
Session script: `measurement_notebooks/guan/dac_floor_v1_check.py` (cells 1-10: 2026-12-04;
cells 11-15: this experiment; cells 16-17: DC-offset test).

Found in the firmware source (`qick/firmware/ip/axis_signal_gen_v6/src/signal_gen.v`): the
generator truncates toward -inf after the envelope x DDS product and after the gain product, at
most 1 LSB each. It cannot make the observed floor.

Results, method and interpretation are in the vault (guan, project `dac_linearity`):
`2026/12/2026-12-04.md#^ANA-20261204-215945` (floor and phase on v1),
`2026/12/2026-12-05.md#^ANA-20261205-103147` (the floor comes from multi-bit code transitions) and
`2026/12/2026-12-05.md#^ANA-20261205-105339` (a DC offset at a quiet code makes small drives linear).
