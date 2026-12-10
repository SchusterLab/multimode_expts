"""Stage figures on a data set note in the vault (docs/qsim/dataset_stages.md, "Figures").

``write_stage_figures(key, figures, provenance)`` saves each figure as a PNG in
``<vault>/Lab/datasets/<project>/figures/`` (named ``<key>__<n>_<stage>.png``, so the names are
unique in the vault) and writes one block in the note body between two markers. The tool owns only
that block: each run writes it again, and the rest of the body (Purpose, Caveats, Results) is never
changed. The properties ``figures_code`` and ``figures_date`` say which code made the figures, so a
base view can find old ones.
"""
from datetime import date
from pathlib import Path
import re

from experiments.vault_datasets import _write, find_note, note_text, read_note

FIGURES_DIR = "figures"
HEADING = "## Stages"
START = "%% stage figures: start. Written by tools/dataset_notes.py figures; edits here are lost. %%"
END = "%% stage figures: end %%"
_BLOCK_RE = re.compile(re.escape(START) + r".*?" + re.escape(END), re.S)


def figure_name(key, index, stage):
    return f"{key}__{index}_{stage}.png"


_MATH_RE = re.compile(r"\$[^$]*\$|`[^`]*`")


def check_markdown(text):
    """Refuse a bare < or > outside $math$ and `code`: Obsidian reads it as an HTML tag and
    stops rendering the rest of the note (``<n>`` did this). Write the math in TeX."""
    bare = [char for char in _MATH_RE.sub("", text) if char in "<>"]
    if bare:
        raise ValueError(f"bare {''.join(bare)!r} outside $...$ in {text!r}: write the math in TeX")
    return text


def block_text(key, entries, provenance):
    """-> the marked block: provenance, then per stage a heading, the embed and its caption."""
    lines = [START, "", check_markdown(provenance), ""]
    for index, (stage, caption) in enumerate(entries, 1):
        lines += [f"### {index}. {stage.replace('_', ' ')}", "", f"![[{figure_name(key, index, stage)}]]",
                  "", check_markdown(caption), ""]
    lines.append(END)
    return "\n".join(lines)


def set_block(body, block):
    """-> ``body`` with the marked block replaced, or appended under ``## Stages`` at the end."""
    if _BLOCK_RE.search(body):
        return _BLOCK_RE.sub(lambda _: block, body, count=1)
    return body.rstrip("\n") + f"\n\n{HEADING}\n\n{block}\n"


def write_stage_figures(key, figures, provenance, code, root=None, dpi=110):
    """Save ``figures`` ([(stage, caption, Figure)]) on the note ``key``. -> [PNG paths].

    PNGs of this key from an earlier run that are not in the new list are deleted (only names
    that start with ``<key>__``).
    """
    note = find_note(key, root=root)
    folder = Path(note).parent / FIGURES_DIR
    folder.mkdir(exist_ok=True)
    written = []
    for index, (stage, _, figure) in enumerate(figures, 1):
        path = folder / figure_name(key, index, stage)
        figure.savefig(path, dpi=dpi)
        written.append(path)
    for old in folder.glob(f"{key}__*.png"):
        if old not in written:
            old.unlink()
    properties, body = read_note(note)
    properties["figures_code"] = code
    properties["figures_date"] = date.today().isoformat()
    block = block_text(key, [(stage, caption) for stage, caption, _ in figures], provenance)
    _write(Path(note), note_text(Path(note).stem, properties, set_block(body, block)))
    return written
