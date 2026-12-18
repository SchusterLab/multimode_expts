"""docs/labdev/keys.md carries the key schema tables of mmlab/core/keys.py as they are."""
from pathlib import Path

from mmlab.core import keys as K


def test_keys_doc_has_the_current_schema_tables():
    doc = (Path(__file__).parents[1] / "docs" / "labdev" / "keys.md").read_text(encoding="utf-8")
    assert doc.split("## The schema\n\n", 1)[1] == K.markdown_tables(), \
        "regenerate the tables in docs/labdev/keys.md (see 'Adding a key' there)"
