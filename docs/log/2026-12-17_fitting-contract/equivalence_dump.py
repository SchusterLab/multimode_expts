"""Run tools.trust_replay.estimate (of whichever fitting/ is first on sys.path) on both trust fixtures; dump JSON."""
import json, sys, warnings, io, contextlib
from pathlib import Path
import numpy as np
warnings.filterwarnings("ignore")
repo = Path(sys.argv[1]); out = sys.argv[2]
sys.path.insert(0, str(Path.cwd()))
from tools.trust_replay import estimate
import fitting
print("fitting from", fitting.__file__, file=sys.stderr)
res = {}
for fx in ("runs.json", "autocal_runs.json"):
    runs = json.loads((repo / "tests/data/trust_rules" / fx).read_text())["runs"]
    for r in runs:
        a = dict(r["arrays"]); shape = a.pop("_shape", {})
        a = {k: np.asarray(v).reshape(shape.get(k, (-1,))) for k, v in a.items()}
        with contextlib.redirect_stdout(io.StringIO()):
            e = estimate(r["experiment"], a, r["expt"], r.get("levels"))
        if e is None: continue
        res[fx + ":" + r["code"]] = dict(experiment=r["experiment"], ok=bool(e["ok"]), reason=e["reason"],
            **{k: float(v) for k, v in e.items() if isinstance(v, (float, int, np.floating, np.integer)) and not isinstance(v, bool) and not k.startswith("_")})
Path(out).write_text(json.dumps(res, indent=1))
