"""Compare two outputs of storage_equivalence.py (old tree, new tree):

    uv run python docs/log/2026-12-18_storage-fits/compare.py old.json new.json [out.txt]

Per node kind: runs, decision changes (ok or recentre), value changes (relative > 1e-6), errors; then one line per
changed run.
"""
from __future__ import annotations

import json
import re
import sys
from collections import defaultdict


def kind(node):
    return re.sub(r"S\d<-S\d", "Sa<-Sb", re.sub(r"M1-S\d", "M1-Sx", node))


def main(a, b, out=None):
    old, new = json.load(open(a)), json.load(open(b))
    rows, lines = defaultdict(lambda: [0, 0, 0, 0]), []
    for code in old:
        o, n = old[code], new.get(code, {})
        k = kind(o["node"])
        rows[k][0] += 1
        if "error" in o or "error" in n:
            rows[k][3] += 1
            lines.append(f"{code} {o['node']}: ERROR old {o.get('error', '')} new {n.get('error', '')}")
            continue
        dec = (o["ok"], o["recentre"]) != (n["ok"], n["recentre"])
        ov, nv = o.get("value"), n.get("value")
        val = (ov is None) != (nv is None) or (ov is not None and abs(ov - nv) > 1e-6 * max(1.0, abs(ov)))
        rows[k][1] += dec
        rows[k][2] += bool(val and not dec)
        if dec or val:
            lines.append(f"{code} {o['node']} [{o['branch']}] stored ok {o['autocal_ok']}: old ok {o['ok']} recentre "
                         f"{o['recentre']} value {ov} ({o['reason'][:70]}) -> new ok {n['ok']} recentre {n['recentre']} "
                         f"value {nv} ({n['reason'][:70]})")
    text = ["node kind | runs | decision changes | value changes only | errors", "---|---|---|---|---"]
    text += [f"{k} | {v[0]} | {v[1]} | {v[2]} | {v[3]}" for k, v in sorted(rows.items())]
    tot = [sum(v[i] for v in rows.values()) for i in range(4)]
    text += [f"total | {tot[0]} | {tot[1]} | {tot[2]} | {tot[3]}", ""] + lines
    s = "\n".join(text)
    print(s)
    if out:
        open(out, "w").write(s + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:4])
