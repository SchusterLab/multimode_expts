"""Make, refresh and check the data set notes in the vault (docs/dataset_notes.md).

    pixi run python tools/dataset_notes.py make <manifest> [<manifest> ...] --user Jonginn --project AGP [--key KEY]
    pixi run python tools/dataset_notes.py refresh <key> [<key> ...]
    pixi run python tools/dataset_notes.py check --project AGP [--folders 261111AGPlowKerr ...]
    pixi run python tools/dataset_notes.py figures <key> [<key> ...]

``figures`` loads the data set by its key, draws one figure per analysis stage
(``stage_figures`` of its class; docs/qsim/dataset_stages.md) and writes them on the note, in a
block that the tool owns. Classes without stage figures are refused.

A manifest is a path on this machine or below a data root
(``261111AGPlowKerr/assembled_data/CentralBosonAGPDisorderScan_x.yaml``). ``make``
never changes a note that exists. ``refresh`` rewrites the machine properties only.
The vault root is ``MULTIMODE_VAULT_ROOT`` in ``.env``; ``--vault`` overrides it.
"""

import argparse
import sys
from datetime import date

from experiments import vault_datasets as vd
from experiments.data_paths import locate


def write_figures(key, root=None):
    """Load the data set ``key``, draw its stage figures, write them on its note. -> PNG paths."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from experiments.assembled_data import code_version
    from experiments.data_paths import relative
    from experiments.vault_figures import write_stage_figures

    scan = vd.load(key, root=root)
    if not hasattr(scan, "analyze_stages"):
        raise SystemExit(f"{key}: {type(scan).__name__} has no stage figures yet")
    from experiments.qsim.agp_stage_figures import stage_figures
    analysis = getattr(scan, "attrs", {}).get("analysis", {})
    stages = analysis.get("stages")
    if not stages:
        raise SystemExit(f"{key}: the file has no stages; rebuild it (tools/rebuild_ensemble_scans.py)")
    scan.analysis = analysis
    figures = stage_figures(scan)
    draws = stages.get("bootstrap_draws") or []
    provenance = (f"Figures of {date.today().isoformat()} (code `{code_version()}`) from "
                  f"`{relative(scan.fname)}`, written by `{scan.attrs.get('code_version', '?')}`"
                  f"{'; ' + scan.attrs['rebuilt'] if 'rebuilt' in scan.attrs else ''}. Settings: "
                  f"background from {stages.get('background_start_us')} us, {stages.get('window')} "
                  f"window, cutoffs {stages.get('mu_khz')} kHz, "
                  f"{min(draws) if draws else 0} to {max(draws) if draws else 0} bootstrap draws per W.")
    paths = write_stage_figures(key, figures, provenance, code_version(), root=root)
    for _, _, figure in figures:
        plt.close(figure)
    return paths


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--vault", help="the vault root (the folder with Lab/)")
    sub = parser.add_subparsers(dest="command", required=True)

    make = sub.add_parser("make", help="make the stub note of each manifest")
    make.add_argument("manifests", nargs="+")
    make.add_argument("--user", required=True, help="whose day files: Lab/<user>/<project>/")
    make.add_argument("--project", required=True)
    make.add_argument("--key", help="the note name, for one manifest only (default: the save name)")

    refresh = sub.add_parser("refresh", help="write the machine properties of notes again")
    refresh.add_argument("keys", nargs="+")

    chk = sub.add_parser("check", help="notes to fill in, missing manifests, manifests without a note")
    chk.add_argument("--project")
    chk.add_argument("--folders", nargs="*", default=[], help="experiment folders to look for manifests")
    chk.add_argument("--pattern", default="*DisorderScan_*.yaml")

    figures = sub.add_parser("figures", help="draw the stage figures and write them on the notes")
    figures.add_argument("keys", nargs="+")

    args = parser.parse_args(argv)
    if args.command == "make":
        if args.key and len(args.manifests) > 1:
            parser.error("--key needs exactly one manifest")
        for manifest in args.manifests:
            note, made = vd.make_note(locate(manifest), args.user, args.project, key=args.key, root=args.vault)
            print(("made   " if made else "exists ") + str(note), flush=True)
    elif args.command == "refresh":
        for key in args.keys:
            print("refreshed " + str(vd.refresh_note(key, root=args.vault)), flush=True)
    elif args.command == "figures":
        for key in args.keys:
            for path in write_figures(key, root=args.vault):
                print("wrote " + str(path), flush=True)
    else:
        result = vd.check(args.project, args.folders, args.pattern, root=args.vault)
        for name, items in result.items():
            print(f"{name}: {len(items)}")
            for item in items:
                print(f"  {item}")
        return 1 if result["missing_manifest"] or result["without_note"] else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
