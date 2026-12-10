"""Stage figures on a data set note (experiments/vault_figures.py). A temp vault only."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from experiments import vault_datasets as vd  # noqa: E402
import pytest  # noqa: E402

from experiments.qsim.agp_stage_figures import CAPTIONS  # noqa: E402
from experiments.vault_figures import END, START, check_markdown, write_stage_figures  # noqa: E402


def figure():
    fig, axis = plt.subplots()
    axis.plot([0, 1], [0, 1])
    return fig


def test_the_tool_writes_only_its_block_and_replaces_it(tmp_path):
    note = tmp_path / "Lab" / "datasets" / "AGP" / "scan_a.md"
    note.parent.mkdir(parents=True)
    body = "# scan_a\n\n## Purpose\n\nWritten by a person.\n\n## Results\n\n[[day]]\n"
    note.write_text(vd.note_text("scan_a", {"type": "dataset", "status": "current"}, body))
    first = write_stage_figures("scan_a", [("populations", "cap 1", figure()), ("spectrum", "cap 2", figure())],
                                "made from x", "abc123", root=tmp_path)
    assert [path.name for path in first] == ["scan_a__1_populations.png", "scan_a__2_spectrum.png"]
    assert all(path.is_file() for path in first)
    properties, text = vd.read_note(note)
    assert properties["status"] == "current" and properties["figures_code"] == "abc123"
    assert text.startswith(body.rstrip("\n"))
    assert "![[scan_a__2_spectrum.png]]" in text and "cap 2" in text
    # Again with one stage: one block, the old PNG of the dropped stage is gone, the body is kept.
    write_stage_figures("scan_a", [("populations", "new caption", figure())], "made from y", "def456",
                        root=tmp_path)
    _, text = vd.read_note(note)
    assert text.count(START) == 1 and text.count(END) == 1
    assert "new caption" in text and "cap 2" not in text and "Written by a person." in text
    assert not (note.parent / "figures" / "scan_a__2_spectrum.png").exists()


def test_a_bare_angle_bracket_is_refused_and_tex_passes():
    """Obsidian reads <n> as an HTML tag and stops rendering the note below it."""
    with pytest.raises(ValueError):
        check_markdown("the mean <n> of each mode")
    check_markdown(r"the mean $\langle n \rangle$, $t \ge t_0$, `a<b`")
    for caption in CAPTIONS.values():
        check_markdown(caption)
