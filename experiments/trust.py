"""Trust rule of an Experiment: ``trusted()`` and ``trust_reason()`` from the estimator result that analyze() keeps.

labdev's adapter ``mmlab.jobs.run`` stores ``ok = cls.trusted(expt)`` for every Experiment class that has a callable
``trusted`` (the web pages show ok false as "not trusted"), and ``trust = expt.trust_reason()`` when it exists. The
mmlab ports inherit these from the v1 classes.

An Experiment that uses this mixin sets ``self.trust_result`` in analyze() to the result dict of a ``fitting/``
estimator (keys ``ok`` and ``reason``). Before analyze() runs, or with analyze(fit=False), the run is not trusted.
"""
from __future__ import annotations


class TrustRule:
    """Mixin: put it before the slab Experiment base class."""

    trust_result: dict | None = None

    def trusted(self) -> bool:
        """True when analyze() ran its estimator and the estimator found the result trustworthy."""
        r = getattr(self, "trust_result", None)
        return bool(r is not None and r.get("ok"))

    def trust_reason(self) -> str:
        """Why the run is (not) trusted, one line: the estimator's reason, or 'ok' with the rule's name."""
        r = getattr(self, "trust_result", None)
        if r is None:
            return "not analyzed: no estimator result (analyze() did not run or ran with fit=False)"
        if r.get("ok"):
            note = f"; {r['note']}" if r.get("note") else ""
            return f"ok ({r.get('rule', type(self).__name__)}{note})"
        return str(r.get("reason") or "not ok (no reason given)")
