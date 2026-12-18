import json, sys, math
old = json.load(open(sys.argv[1])); new = json.load(open(sys.argv[2]))
KEYS = {"Histogram": ["fidelity", "separation_widths", "threshold"], "AmplitudeRabi": ["pi_gain", "hpi_gain", "freq", "snr"],
        "Ramsey": ["freq", "freq_err", "decay", "snr"], "CavityModeRamsey": ["freq", "freq_err", "decay", "snr", "fringe_phase_deg"],
        "CavityDisplacementRamsey": ["freq", "freq_err", "decay"], "T1": ["T1", "T1_err", "snr"], "CavityModeT1": ["T1", "T1_err", "snr"],
        "PulseProbeSpectroscopy": ["f0", "f0_err", "width", "snr"], "PulseProbeF0g1Spectroscopy": ["f0", "f0_err", "width", "snr"],
        "ResonatorSpectroscopy": ["f0", "f0_err", "width", "snr"], "LengthRabiGeneralF0g1": ["pi_length", "freq", "freq_err", "snr", "depth"]}
nflip = 0; worst = {}
for code, o in old.items():
    n = new[code]
    diffs = []
    for k in KEYS.get(o["experiment"], []):
        a, b = o.get(k, math.nan), n.get(k, math.nan)
        if math.isnan(a) and math.isnan(b): continue
        rel = abs(a - b) / max(abs(a), 1e-12) if not (math.isnan(a) or math.isnan(b)) else math.inf
        worst[(o["experiment"], k)] = max(worst.get((o["experiment"], k), 0), rel)
        if rel > 1e-3: diffs.append(f"{k} {a:.6g}->{b:.6g}")
    if o["ok"] != n["ok"]:
        nflip += 1
        print(f"FLIP {code} {o['experiment']}: {o['ok']} -> {n['ok']} | old: {o['reason'][:70]} | new: {n['reason'][:90]}")
    elif diffs:
        print(f"diff {code} {o['experiment']} ok={n['ok']}: {'; '.join(diffs)}")
print("flips:", nflip, "of", len(old))
for k, v in sorted(worst.items()):
    if v > 1e-4: print(f"  max rel diff {k}: {v:.2g}")
