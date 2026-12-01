"""One-off, run once on 2026-12-01: the 34 AGP data set notes in <vault>/Lab/datasets/AGP/.

From analysis_notebooks/datasets/agp_scans.yaml (11 scans) and
analysis_notebooks/guan/agp/dataset_inventory.md (23 scans): status, Kerr, part_of,
superseded_by, Purpose and Caveats. Run from the repo root. A second run writes nothing
(make_note never changes a note that exists). Kept as the record of the migration.
agp_scans.yaml and dataset_inventory.md were deleted after the run; to run it again, check
out commit 8b2ff7d.
"""
import time
import yaml
from experiments import vault_datasets as vd
from experiments.data_paths import locate
from experiments.vault import PLACEHOLDER

LAB = "Jonginn/000000 Separate Lab Notebook/20261001 AGP"
N025 = f"[[{LAB}/20261112 AGP 0.25mA]]"
N045 = f"[[{LAB}/20261111 AGP 0.45 mA]]"
K = "261111AGPlowKerr/assembled_data/CentralBosonAGPDisorderScan_"
E = "agp_sequential_disorder_ensemble/assembled_data/CentralBosonAGPSequentialEnsembleDisorderScan_"
SD = "agp_sequential_disorder_ensemble_"
SRC = "From the 2026-12-01 inventory (`analysis_notebooks/guan/agp/dataset_inventory.md`) and jonginn's lab notebook"

def link(key):
    return f"[[{key}]]"

entries = []
# 1. The 11 registered scans: the registry label is the purpose.
reg = yaml.safe_load(open("analysis_notebooks/datasets/agp_scans.yaml"))["scans"]
for key, e in reg.items():
    entries.append(dict(manifest=e["manifest"], key=key, status="current", purpose=e["label"] + ".",
                        caveats="From `agp_scans.yaml` (registry of 2026-11-03 to 11-10). Kerr not recorded here."))

# 2. Fixed pattern, 0.25 mA (Kerr 28 kHz).
c025 = "The file name says `25e-3mA`; the bias is 0.25 mA (hardware config)."
entries += [
    dict(manifest=K + "261106_Storage_directions4.yaml", status="current", kerr=28,
         purpose=f"S4 at 0.25 mA, the first run after the move to 0.25 mA (11-12, overnight), with the W points of the 11-06 series. Source: {N025}.",
         caveats="The name repeats `261106`, but it is not part of the 11-06 series in `261027AGPlowKerr`. Multiparity fidelity was lower than before; the confusion correction worked. Recalibrated after this run."),
    *[dict(manifest=K + f"261112_Storage_and_Kerr_directions_at_25e-3mA{d}.yaml", status="current", kerr=28,
           purpose=f"{m} at 0.25 mA, W up to {w} kHz (11-12 to 11-13). Source: {N025}.",
           caveats=f"{c025} The high-W part is the separate scan {link(f'261113_Storage_and_Kerr_directions_highW_at_0p25mA{d}')}; a joined scan is not saved yet. jonginn: still a difference between measurement and theory; the spectra agree well.")
      for d, m, w in ((5, "S5", 40), (7, "S7", 40), (0, "M1 (Kerr)", 110))],
    *[dict(manifest=K + f"261113_Storage_and_Kerr_directions_highW_at_0p25mA{d}.yaml", status="current", kerr=28,
           purpose=f"{m} at 0.25 mA, the high-W addendum (11-13), same config as the low-W scan. Source: {N025}.",
           caveats=f"Join it with {link(f'261112_Storage_and_Kerr_directions_at_25e-3mA{d}')}; a joined scan is not saved yet.")
      for d, m in ((5, "S5"), (7, "S7"), (0, "M1 (Kerr)"))],
]
# 3. Fixed pattern, 0.45 mA, heralded (Kerr 3 kHz).
c045 = ("The file name says `45e-3mA`; the bias is 0.45 mA. Heralded (guan's post-selection), 500 reps, 88-90 % of shots kept. "
        "Calibration JOB-20261114-00015; herald walk check JOB-20261114-00016 to 00020. On 11-14 at 14:21 a Windows Store update stopped the server; "
        "the jobs after the stop use HW config CFG-HW-20261114-00007 and calibration JOB-20261114-00298.")
for d, m in ((0, "M1 (Kerr)"), (1, "S1"), (4, "S4"), (5, "S5")):
    entries.append(dict(manifest=K + f"261114_Storage_and_Kerr_directions_at_45e-3mA_herald{d}.yaml", status="current", kerr=3,
                        purpose=f"{m} at 0.45 mA, heralded, one fixed pattern (11-14 to 11-16). Source: {N045}.", caveats=c045))
entries += [
    dict(manifest=K + "261114_Storage_and_Kerr_directions_at_45e-3mA_herald2_all.yaml", status="current", kerr=3,
         purpose=f"S2 at 0.45 mA, heralded, all 16 W (11-14). Source: {N045}.",
         caveats=c045 + " W 0-26 are from before the stop (matrix JOB-20261114-00015), W 33-120 from after (JOB-20261114-00298). An incomplete W = 33 (JOB-20261114-00286 to 00295) is in no scan."),
    dict(manifest=K + "261114_Storage_and_Kerr_directions_at_45e-3mA_herald2.yaml", status="part", kerr=3,
         part_of="261114_Storage_and_Kerr_directions_at_45e-3mA_herald2_all",
         purpose="S2 at 0.45 mA, W 33-120 only: the part after the stop of 11-14.", caveats="Use the joined scan."),
]
# 4. Ensembles at 0.45 mA (Kerr 3 kHz) and 0.25 mA (Kerr 28 kHz).
seq = ("Heralded sequential readout; all directions share the same 500 patterns (seed 20261116), one shot per pattern, time and Fock state. "
       "Patterns are a table in FPGA memory.")
entries += [
    dict(manifest="agp_disorder_ensemble/assembled_data/CentralBosonAGPEnsembleDisorderScan_n3_direction0_seed20261116.yaml",
         status="test", kerr=3, purpose=f"Pilot of the disorder pattern table (11-16): M1 only, W 0-30 kHz, 500 patterns. Source: {N045}.",
         caveats="A test of the method, not for physics."),
    dict(manifest=E + "agp_flow_at_Kerr_3KHz_20261118_series1.yaml", status="current", kerr=3,
         purpose=f"Sequential ensemble at the 3 kHz Kerr point, M1, S1, S2, S4, S5, W 0-120 kHz (11-16 to 11-18). {seq} Source: {N045}.",
         caveats="Joins the overnight run of 11-16 to 11-17 and the two addenda of 11-18. Made after the fix for the missing background subtraction (jonginn's commit `fc3d801`). Readout calibration JOB-20261116-00270; the three-photon diagonal falls from about 0.73 at M1 to 0.58 at S5. jonginn: the flow does not bend as the theory says; a positive offset in G_WW drives the direction."),
    dict(manifest=E + "agp_flow_reanalysis_20261118_series1.yaml", status="superseded", kerr=3,
         superseded_by="agp_flow_at_Kerr_3KHz_20261118_series1",
         purpose="The 3 kHz ensemble, W 0-90 kHz, joined on 11-18 before the background subtraction fix.", caveats="Use the newer joined scan."),
    dict(manifest=E + SD + "herald_seed20261116.yaml", status="part", kerr=3, part_of="agp_flow_at_Kerr_3KHz_20261118_series1",
         purpose="The 3 kHz ensemble, W 0-40 kHz: the overnight run of 11-16 to 11-17 (weekly summary of 11-17).", caveats="Use the joined scan."),
    dict(manifest=E + SD + "addendum_Kerr_3kHz_high_detuning_herald_seed20261116.yaml", status="part", kerr=3, part_of="agp_flow_at_Kerr_3KHz_20261118_series1",
         purpose="The 3 kHz ensemble addendum of 11-17 to 11-18.",
         caveats="Planned for W 55, 65, 70, 75, 85; stopped on a Pyro connection error. The scan holds W 80 and 90; its folder also has W 55, 65, 70. Use the joined scan."),
    dict(manifest=E + SD + "addendum_Kerr_3kHz_higher_detuning_herald_seed20261116.yaml", status="part", kerr=3, part_of="agp_flow_at_Kerr_3KHz_20261118_series1",
         purpose="The 3 kHz ensemble addendum of 11-18: W 100 and 120 kHz.", caveats="Use the joined scan."),
    dict(manifest=E + "agp_flow_at_Kerr_28KHz_20261120_series1.yaml", status="current", kerr=28,
         purpose=f"Sequential ensemble at the 28 kHz Kerr point, M1, S4, S5, S6, S7, W 0-120 kHz (11-19 to 11-20). {seq} Source: {N025}.",
         caveats="Joins the two `pilot_detuning` scans."),
    dict(manifest=E + SD + "addendum_Kerr_28kHz_pilot_detuning_herald_seed20261116.yaml", status="part", kerr=28, part_of="agp_flow_at_Kerr_28KHz_20261120_series1",
         purpose="The 28 kHz ensemble, W 55 and 65 kHz (11-19).", caveats="Use the joined scan."),
    dict(manifest=E + SD + "addendum_Kerr_28kHz_pilot_detuning_add_herald_seed20261116.yaml", status="part", kerr=28, part_of="agp_flow_at_Kerr_28KHz_20261120_series1",
         purpose="The 28 kHz ensemble, the other W (11-19 to 11-20).", caveats="Use the joined scan."),
    dict(manifest=E + "agp_flow_at_Kerr_28KHz_20261121_longer_series1.yaml", status="current", kerr=28,
         purpose=f"The 28 kHz ensemble with twice the time window (cycles to 1596), W 0, 20, 40, 60 kHz (11-20 to 11-21), for a finer spectrum. {seq} Source: {N025}.",
         caveats="W = 100 failed. Error bars of the DC background subtraction added on 11-25 (jonginn's notebook `agp_flow_reanalysis`). On 11-20 guan's go/no-go test was the low-frequency power law of the spectral function; on 11-23 jonginn paused the AGP measurements."),
]

print(len(entries), "entries", flush=True)
for e in entries:
    t = time.time()
    path = locate(e["manifest"])
    note, made = vd.make_note(path, "Jonginn", "AGP", key=e.get("key"))
    if made:
        props, body = vd.read_note(note)
        props["status"] = e["status"]
        props["kerr_khz"] = e.get("kerr")
        props["part_of"] = link(e["part_of"]) if e.get("part_of") else None
        props["superseded_by"] = link(e["superseded_by"]) if e.get("superseded_by") else None
        body = body.replace(PLACEHOLDER, e["purpose"], 1).replace(PLACEHOLDER, e["caveats"], 1)
        body = body.replace(PLACEHOLDER, f"_{SRC}; add results here._", 1)
        vd._write(note, vd.note_text(note.stem, props, body))
    print(f"{'made  ' if made else 'exists'} {time.time()-t:4.1f}s {note.name}", flush=True)
print("done", flush=True)
