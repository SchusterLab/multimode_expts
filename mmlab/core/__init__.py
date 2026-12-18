"""The labdev-native core (docs/labdev/rebuild.md, docs/labdev/rewrite-design.md).

Pure modules: no qick (except compile.py and mock.py), no labdev import at module level, and never `experiments`,
`slab` or `job_server` (tests/test_core_imports.py checks this).
"""
