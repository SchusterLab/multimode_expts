"""mmlab: the multimode experiments on tProc v2 (qick 0.2.450), run through labdev.

A parallel package, not a rewrite of `experiments/`: each module here subclasses the v1 Experiment of the same
name, keeps its analyze() and display(), and replaces only the QICK program and acquire(). The v1 code keeps
running on `main` (pippin's worker) until the v2 path is trusted, and changes to it merge into this branch.

Layout and the conversion rules: docs/labdev/port.md.
"""
