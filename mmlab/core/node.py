"""Calibration nodes and the graph runner (docs/labdev/rebuild.md decision 5, rewrite-design 3.5, docs/labdev/nodes.md).

A node is a function `(dev, **params) -> Measure` with declared reads and writes:

    @node(reads=["q:qubit.f_ge", "q:qubit.hpi_*", "q:readout.*"], writes=["q:qubit.f_ge"], span="scale")
    def ge_ramsey(dev, detuning=1.0, step=0.1, n=101, scale=1.0, reps=200):
        q = dev.q
        scan = replace(Q.ramsey(q, Sweep(0.01, ...), detuning * scale), fit=...)
        return Measure(scan, check=..., propose=lambda r: {"q:qubit.f_ge": q.f_ge + r["delta"]})

Keys are native keys `target:key` (mmlab/core/keys.py); `*` matches any run of characters. The runner gives the node a
view of the values that refuses every key outside `reads` (UndeclaredRead), and refuses a proposal outside `writes`
(UndeclaredWrite). `audit(node, dev)` compares what the node really read (and the keys its pulses record in
`Pulse.reads`) with its declaration, so a stale declaration fails in a test, not on the device.

A check returns a `Verdict(ok, reason, info, text)`. `reason` is a `Reason` (EDGE, NOISE, ...), never a phrase: the
fitting/ checks tag their reasons with a code (fitting.quality.Why), and `Verdict.of(result)` reads it. A recovery
`Rule` is chosen by reason; each rule has its own try budget, and a node has at most `max_tries` recoveries (3, as
autocal). A node with no rule left stops the run, unless it is `skippable`: then every value its group wrote in this
run is put back and the rest of the group is skipped.

A seed is a node with reads and writes and no scan: its function returns the proposal dict.

The graph comes from the declarations: in the order of the node list, an edge goes from a node that writes a key to
each later node that reads it. `Graph.below(...)` gives what must run again after a change.

The runner talks to the world through a backend: `LabdevBackend(ctx)` in a labdev job (values from ctx.device(),
writes with ctx.set_param, one labdev run per node through mmlab.core.run.run). labdev stores a configuration version
at job end only, so a phase is one job; phases are chained with labdev's after_job (mmlab/calib/__init__.py).

Pure: no qick, no labdev import, no v1 code.
"""
from __future__ import annotations

import fnmatch
import re
import time
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from enum import Enum
from functools import lru_cache
from types import MappingProxyType
from typing import Any

from . import keys as K
from .device import Device
from .run import Data, Scan, analyze

NAN = float("nan")


# ---- reasons and verdicts ------------------------------------------------------------------------------------------
class Reason(str, Enum):
    """Why a node's result is not accepted. The first eight are the codes of fitting.quality (the checks' tags)."""
    EDGE = "edge"                           # the feature at or beyond the scan edge
    NOISE = "noise"                         # the feature does not stand out from the noise
    OUT_OF_BAND = "out_of_band"             # an oscillation frequency outside the band of the scan
    UNRESOLVED = "unresolved"               # too fast or too narrow for the scan step
    SCAN_TOO_SHORT = "scan_too_short"       # a decay longer than the scan measures (time > ~scan/2, or error > ~30 %)
    SHAPE = "shape"                         # an implausible shape (width, pi/2 : pi, start phase)
    LIMIT = "limit"                         # beyond a hardware or safety limit
    READOUT = "readout"                     # single-shot blobs not separated or badly assigned
    NO_FIT = "no_fit"                       # the estimator gave no fit (did not converge, flat data, no estimator)
    CHANGE_TOO_LARGE = "change_too_large"   # the new value is too far from the old one (a wrong line or a wrong fit)
    NOT_CONVERGED = "not_converged"         # an iteration did not converge
    JOB_ERROR = "job_error"                 # the acquisition or the node itself raised


@dataclass(frozen=True)
class Verdict:
    ok: bool
    reason: Reason | None = None
    info: Mapping = field(default_factory=dict)
    text: str = ""

    @classmethod
    def passed(cls, **info) -> Verdict:
        return cls(True, None, info, "")

    @classmethod
    def failed(cls, reason: Reason, text: str, **info) -> Verdict:
        return cls(False, Reason(reason), info, text)

    @classmethod
    def of(cls, result: Mapping) -> Verdict:
        """The verdict of an estimator result (fitting contract): ok, or the reason's code (`reason_code`, else the
        code of a fitting.quality.Why reason); a failure without a code is NO_FIT."""
        if result.get("ok"):
            return cls.passed()
        text = str(result.get("reason") or "no fit")
        code = result.get("reason_code") or getattr(result.get("reason"), "code", "")
        try:
            reason = Reason(code) if code else Reason.NO_FIT
        except ValueError:
            reason = Reason.NO_FIT
        return cls(False, reason, {}, text)

    def to_dict(self) -> dict:
        return dict(ok=self.ok, reason=self.reason.value if self.reason else "", text=self.text, info=dict(self.info))


def within(name: str, old, new, max_abs: float | None = None, max_rel: float | None = None) -> Verdict:
    """The change old -> new is inside the limit (CHANGE_TOO_LARGE otherwise). A missing old value passes."""
    try:
        old, new = float(old), float(new)
    except (TypeError, ValueError):
        return Verdict.passed()
    d = new - old
    info = {f"{name}_old": old, f"{name}_new": new, f"{name}_change": d}
    over_abs = max_abs is not None and abs(d) > max_abs
    over_rel = max_rel is not None and old != 0 and abs(d / old) > max_rel
    if over_abs or over_rel:
        lim = f"{max_abs:g}" if over_abs else f"{100 * (max_rel or 0.0):g} %"
        return Verdict.failed(Reason.CHANGE_TOO_LARGE, f"{name} change {d:+.6g} larger than the limit {lim}", **info)
    return Verdict.passed(**info)


def first(*verdicts: Verdict) -> Verdict:
    """The first failed verdict (its info merged with the others'), or a pass with all infos merged."""
    info: dict = {}
    for v in verdicts:
        info.update(v.info)
    for v in verdicts:
        if not v.ok:
            return replace(v, info=info)
    return Verdict.passed(**info)


# ---- key patterns --------------------------------------------------------------------------------------------------
_PAT = re.compile(r"^(?P<target>[^:*]*):(?P<key>.+)$")


def split(pattern: str) -> tuple[str, str]:
    """'q:readout.*' -> ('q', 'readout.*'). The target has no wildcard ('' is the setup target)."""
    m = _PAT.match(pattern)
    if not m:
        raise ValueError(f"{pattern!r} is not a native key pattern 'target:key' (mmlab/core/keys.py)")
    return m["target"], m["key"]


def matches(key: str, pattern: str) -> bool:
    """Does the key 'target:key' match the pattern ('*' matches any run of characters)?"""
    return fnmatch.fnmatchcase(key, pattern.replace("[", "[[]"))


@lru_cache(maxsize=4096)
def overlap(a: str, b: str) -> bool:
    """Is there a key that matches both patterns?"""
    if not a:
        return all(c == "*" for c in b)
    if not b:
        return all(c == "*" for c in a)
    if a[0] == "*":
        return overlap(a[1:], b) or overlap(a, b[1:])
    if b[0] == "*":
        return overlap(a, b[1:]) or overlap(a[1:], b)
    return a[0] == b[0] and overlap(a[1:], b[1:])


def _check_patterns(name: str, pats: Iterable[str]) -> tuple[str, ...]:
    out = tuple(pats)
    for p in out:
        t, k = split(p)
        K.kind(t)                               # the target must be a target name
        if "*" not in k:
            K.spec(t, k)                        # a plain key must be in the schema
    return out


# ---- nodes ---------------------------------------------------------------------------------------------------------
@dataclass
class Measure:
    """What a node function returns: the scan, the check of its result, the proposal, and (optional) the parameters
    that move the scan's centre onto the result (the EDGE rule `recentre`)."""
    scan: Scan
    check: Callable[[dict], Verdict] = Verdict.of
    propose: Callable[[dict], dict] = lambda r: {}
    recentre: Callable[[dict], dict | None] | None = None
    _result: dict | None = field(default=None, repr=False)     # the last estimator result (set by the runner)


@dataclass(frozen=True)
class Node:
    name: str
    fn: Callable = field(repr=False)
    reads: tuple[str, ...]
    writes: tuple[str, ...]
    group: str = ""                 # a skip undoes the writes of the whole group (one mode)
    skippable: bool = False         # a failure with no rule left skips the group instead of stopping the run
    span: str | None = None         # the parameter that widen / narrow scale
    reps: str | None = "reps"       # the parameter that more_reps scales
    restart_at: str | None = None   # NOT_CONVERGED: restart the run at this node
    params: Mapping = field(default_factory=dict)
    extra_rules: tuple[str, ...] = ()   # opt-in recovery rules (Rule.opt_in) this node also uses

    def __call__(self, dev: Device, **params):
        return self.fn(dev, **{**self.params, **params})

    def with_(self, **params) -> Node:
        """The node with other default parameters."""
        return replace(self, params=MappingProxyType({**self.params, **params}))

    def variant(self, name: str, reads: Iterable[str] | None = None, writes: Iterable[str] | None = None,
                **params) -> Node:
        """The same function as another node: a new name, other defaults, and (when they change) other reads or
        writes (a Ramsey with active reset reads the reset's keys too)."""
        return replace(self, name=name, reads=self.reads if reads is None else _check_patterns(name, reads),
                       writes=self.writes if writes is None else _check_patterns(name, writes),
                       params=MappingProxyType({**self.params, **params}))

    def defaults(self) -> dict:
        import inspect
        out = {k: p.default for k, p in inspect.signature(self.fn).parameters.items()
               if p.default is not inspect.Parameter.empty}
        out.update(self.params)
        return out

    def reads_key(self, key: str) -> bool:
        return any(matches(key, p) for p in self.reads)

    def writes_key(self, key: str) -> bool:
        return any(matches(key, p) for p in self.writes)


def node(reads: Iterable[str] = (), writes: Iterable[str] = (), *, name: str | None = None, group: str = "",
         skippable: bool = False, span: str | None = None, reps: str | None = "reps",
         restart_at: str | None = None, extra_rules: Iterable[str] = ()) -> Callable[[Callable], Node]:
    """Decorator: a node from a function `(dev, **params) -> Measure | dict` (a dict: a seed's proposal)."""
    def wrap(fn: Callable) -> Node:
        n = name or fn.__name__
        return Node(n, fn, _check_patterns(n, reads), _check_patterns(n, writes), group, skippable, span, reps,
                    restart_at, MappingProxyType({}), tuple(extra_rules))
    return wrap


# ---- the view a node gets ------------------------------------------------------------------------------------------
class UndeclaredRead(KeyError):
    """A node read a key that its `reads` does not declare."""


class UndeclaredWrite(PermissionError):
    """A node proposed a key that its `writes` does not declare."""


class _View(Mapping):
    """One target's values, limited to the declared reads; every access is noted in `log`. Iteration (keys(),
    values(), items()) gives only the declared keys, and each value taken counts as read."""

    def __init__(self, target: str, values: Mapping, reads: tuple[str, ...], who: str, log: set):
        self.target, self._values, self.who, self.log = target, values, who, log
        self.pats = tuple(p for p in reads if split(p)[0] == target)

    def _allow(self, key: str) -> str:
        full = f"{self.target}:{key}"
        if not any(matches(full, p) for p in self.pats):
            raise UndeclaredRead(f"node {self.who!r} read {full}, which its reads {list(self.pats) or '[]'} do not "
                                 f"declare")
        self.log.add(full)
        return full

    def __getitem__(self, key):
        self._allow(key)
        return self._values[key]

    def __contains__(self, key):
        self._allow(key)
        return key in self._values

    def get(self, key, default=None):
        self._allow(key)
        return self._values.get(key, default)

    def __iter__(self) -> Iterator:
        full = (k for k in self._values if any(matches(f"{self.target}:{k}", p) for p in self.pats))
        return iter(list(full))

    def __len__(self):
        return sum(1 for _ in self)


def view(dev: Device, nd: Node, log: set | None = None) -> Device:
    """The device as node `nd` may see it: values outside its reads raise UndeclaredRead; accesses go to `log`."""
    log = set() if log is None else log
    targets = set(dev.values) | {split(p)[0] for p in nd.reads}
    vals = {t: _View(t, dev.values.get(t, MappingProxyType({})), nd.reads, nd.name, log) for t in targets}
    return Device(MappingProxyType(vals), dev.wiring, dev.unknown)


def pulse_reads(scan: Scan | None) -> set[str]:
    """The keys the pulses and readouts of a scan's timelines record (`Pulse.reads`, `Readout.reads`)."""
    from .timeline import Branch, Measure as M, Parallel, Play, Repeat, Timeline
    out: set[str] = set()

    def walk(ops):
        for o in ops:
            if isinstance(o, Play):
                out.update(o.pulse.reads)
            elif isinstance(o, M):
                out.update(o.readout.reads)
            elif isinstance(o, Branch):
                out.update(o.readout.reads)
                walk(o.ops)
            elif isinstance(o, (Parallel,)):
                walk(o.items)
            elif isinstance(o, Repeat):
                walk(o.ops)
            elif isinstance(o, Timeline):
                walk(o.ops)
    if scan is None or (scan.outer is None and scan.timeline is None):
        return out
    if scan.outer is None:
        assert scan.timeline is not None
        walk(scan.timeline.ops)
    else:
        vals = list(scan.outer.values)
        for v in {vals[0], vals[-1]}:
            walk(scan.outer.build(v).ops)
    return out


@dataclass
class Audit:
    node: str
    read: set                       # keys the node read through its view
    pulses: set                     # keys its pulses and readouts record
    unused: list                    # declared read patterns nothing matched (a stale declaration)
    undeclared: list                # pulse keys outside the declared reads

    @property
    def ok(self) -> bool:
        return not self.unused and not self.undeclared


def audit(nd: Node, dev: Device, **params) -> Audit:
    """Build the node on `dev` through its view and compare what it read with what it declares."""
    log: set = set()
    out = nd(view(dev, nd, log), **params)
    scan = out.scan if isinstance(out, Measure) else None
    pr = pulse_reads(scan)
    seen = log | pr
    unused = [p for p in nd.reads if not any(matches(k, p) for k in seen)]
    undeclared = sorted(k for k in pr if not nd.reads_key(k))
    return Audit(nd.name, log, pr, unused, undeclared)


# ---- the graph -----------------------------------------------------------------------------------------------------
class Graph:
    """Nodes in run order; an edge from each node that writes a key to each later node that reads it."""

    def __init__(self, nodes: Iterable[Node]):
        self.nodes = list(nodes)
        names = [n.name for n in self.nodes]
        dup = sorted({n for n in names if names.count(n) > 1})
        if dup:
            raise ValueError(f"node names must be unique: {dup}")
        self.index = {n.name: i for i, n in enumerate(self.nodes)}
        self.edges: dict[str, list[str]] = {n.name: [] for n in self.nodes}
        for i, a in enumerate(self.nodes):
            for b in self.nodes[i + 1:]:
                if any(overlap(w, r) for w in a.writes for r in b.reads):
                    self.edges[a.name].append(b.name)

    def __getitem__(self, name: str) -> Node:
        return self.nodes[self.index[name]]

    def __iter__(self):
        return iter(self.nodes)

    def below(self, *names: str) -> list[str]:
        """Every node reachable from `names` (not the names themselves unless reachable), in run order."""
        seen: set[str] = set()
        todo = list(names)
        while todo:
            for m in self.edges[todo.pop()]:
                if m not in seen:
                    seen.add(m)
                    todo.append(m)
        return [n.name for n in self.nodes if n.name in seen]

    def readers(self, keys: Iterable[str]) -> list[str]:
        ks = list(keys)
        return [n.name for n in self.nodes if any(overlap(k, r) for k in ks for r in n.reads)]

    def rerun(self, changed: Iterable[str]) -> list[str]:
        """The nodes to run again after a change: node names (that node and everything below it) or keys (the nodes
        that read them and everything below those), in run order."""
        start: set[str] = set()
        for c in changed:
            if c in self.index:
                start.add(c)
            else:
                start.update(self.readers([c]))
        allof = start | set(self.below(*start))
        return [n.name for n in self.nodes if n.name in allof]

    def dot(self) -> str:
        lines = ["digraph calib {"] + [f'  "{a}" -> "{b}";' for a, bs in self.edges.items() for b in bs] + ["}"]
        return "\n".join(lines)


# ---- recovery rules ------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Rule:
    name: str
    reasons: frozenset
    tries: int
    action: str                     # recentre | widen | narrow | more_reps | retry | restart
    factor: float = 3.0
    repeat: bool = False            # after a pass, run the node again at its normal parameters (the new values)
    opt_in: bool = False            # only for nodes that name this rule in extra_rules


RULES: tuple[Rule, ...] = (
    Rule("recentre", frozenset({Reason.EDGE}), 1, "recentre"),
    Rule("widen", frozenset({Reason.EDGE, Reason.OUT_OF_BAND}), 2, "widen", 3.0, repeat=True),
    Rule("lengthen", frozenset({Reason.SCAN_TOO_SHORT}), 2, "widen", 3.0),     # no repeat: the decay sets the length
    Rule("narrow", frozenset({Reason.UNRESOLVED}), 1, "narrow", 3.0),
    Rule("more_reps", frozenset({Reason.NOISE, Reason.NO_FIT}), 1, "more_reps", 3.0),
    # opt-in (the storage EA gain scan, 12-18): still noise with more reps -> a wider window (the peak may be outside)
    Rule("widen_noise", frozenset({Reason.NOISE}), 1, "widen", 3.0, opt_in=True),
    Rule("retry", frozenset({Reason.JOB_ERROR}), 1, "retry"),
    Rule("restart", frozenset({Reason.NOT_CONVERGED}), 1, "restart"),
)
# Everything else (CHANGE_TOO_LARGE, SHAPE, LIMIT, READOUT, or a rule's budget used up) stops the run or skips the group.


def choose(reason: Reason | None, tries: Mapping[str, int], nd: Node, measure: Measure | None,
           rules: Iterable[Rule] = RULES) -> Rule | None:
    """The first rule for `reason` with tries left that applies to the node (recentre needs Measure.recentre, widen
    and narrow a `span` parameter, more_reps a `reps` parameter, restart a `restart_at` node)."""
    for r in rules:
        if reason not in r.reasons or tries.get(r.name, 0) >= r.tries:
            continue
        if r.opt_in and r.name not in nd.extra_rules:
            continue
        if r.action == "recentre" and (measure is None or measure.recentre is None):
            continue
        if r.action in ("widen", "narrow") and not nd.span:
            continue
        if r.action == "more_reps" and not nd.reps:
            continue
        if r.action == "restart" and not nd.restart_at:
            continue
        return r
    return None


# ---- backends ------------------------------------------------------------------------------------------------------
class LabdevBackend:
    """In a labdev job: values from ctx.device() (labdev's ctx shows the values set so far in the job), writes with
    ctx.set_param, one run per node (mmlab.core.run.run; a seed's record with ctx.save)."""

    def __init__(self, ctx, sim=None, log: Callable[[str], None] = print):
        self.ctx, self.sim, self.log = ctx, sim, log

    def device(self) -> Device:
        return Device.from_ctx(self.ctx)

    def write(self, target: str, key: str, value) -> None:
        self.ctx.set_param(key, value, target=target)

    def measure(self, nd: Node, scan: Scan, extra: dict) -> dict:
        own = getattr(scan, "run_in", None)
        if callable(own):           # a scan that acquires itself (a port Experiment: mmlab/calib/acceptance.py)
            return own(self.ctx, extra)
        from .run import run
        return run(self.ctx, scan, wiring=self.ctx.device().get("mm_hw"), sim=self.sim, extra=extra)

    def record(self, nd: Node, result: dict, extra: dict) -> Any:
        import json
        clean = json.loads(json.dumps(result, default=float))
        return self.ctx.save(f"node.{nd.name}", {}, clean, cfg=json.loads(json.dumps(extra, default=str)),
                             title=f"node {nd.name} (seed)")


# ---- the runner ----------------------------------------------------------------------------------------------------
@dataclass
class Attempt:
    params: dict
    verdict: Verdict
    proposal: dict
    run: Any = None
    rule: str = ""                  # the rule that set these params ('' for the first try)
    seconds: float = 0.0


@dataclass
class NodeRecord:
    node: str
    status: str = "pending"         # ok | failed | skipped | stopped-before
    attempts: list = field(default_factory=list)
    written: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return dict(node=self.node, status=self.status, written=_plain(self.written),
                    attempts=[dict(params=_plain(a.params), rule=a.rule, run=a.run, seconds=round(a.seconds, 1),
                                   proposal=_plain(a.proposal), **a.verdict.to_dict()) for a in self.attempts])


class Runner:
    """Run nodes in graph order through a backend; check, recover by reason, write accepted values."""

    def __init__(self, nodes: Iterable[Node] | Graph, backend, rules: Iterable[Rule] = RULES, max_tries: int = 3,
                 log: Callable[[str], None] = print):
        self.graph = nodes if isinstance(nodes, Graph) else Graph(nodes)
        self.backend, self.rules, self.max_tries, self.log = backend, tuple(rules), max_tries, log
        self.records: dict[str, NodeRecord] = {}
        self.journal: list[tuple[str, str, str, str, Any, Any]] = []     # (node, group, target, key, old, new)
        self.skipped_groups: list[str] = []
        self.stopped: str | None = None

    # -- one execution of a node
    def _once(self, nd: Node, params: dict, rule: str) -> tuple[Attempt, Measure | None]:
        t0 = time.time()
        dev = self.backend.device()
        v = view(dev, nd)
        extra = dict(node=nd.name, node_params=_plain(params), rule=rule, reads=list(nd.reads), writes=list(nd.writes))
        try:
            out = nd(v, **params)
        except UndeclaredRead:
            raise
        except Exception as e:      # noqa: BLE001  (a node that cannot build is a JOB_ERROR, recorded)
            return Attempt(params, Verdict.failed(Reason.JOB_ERROR, f"node build failed: {type(e).__name__}: {e}"),
                           {}, None, rule, time.time() - t0), None
        if not isinstance(out, Measure):            # a seed: the proposal itself
            prop = dict(out or {})
            self._check_writes(nd, prop)
            run = self.backend.record(nd, dict(ok=True, proposed=prop), extra)
            return Attempt(params, Verdict.passed(), prop, run, rule, time.time() - t0), None
        m = out
        box: dict = {}

        def estimator(d: Data, fit=m.scan.fit):
            r = analyze(replace(m.scan, fit=fit), d)
            try:
                ver = m.check(r)
                # NOT_CONVERGED: the newest values are still the best estimate; they are written before the restart
                prop = dict(m.propose(r)) if ver.ok or ver.reason == Reason.NOT_CONVERGED else {}
            except UndeclaredRead as e:
                box["undeclared"] = e           # re-raised below (run.analyze would turn it into a failed fit)
                raise
            except Exception as e:      # noqa: BLE001
                ver, prop = Verdict.failed(Reason.JOB_ERROR, f"check or proposal failed: {type(e).__name__}: {e}"), {}
            box.update(verdict=ver, proposal=prop, result=r)
            r = dict(r, ok=ver.ok, reason=ver.text, reason_code=ver.reason.value if ver.reason else "",
                     proposed=_plain(prop))
            r.update({f"check_{k}": x for k, x in ver.info.items() if isinstance(x, (int, float, str))})
            return r
        try:
            res = self.backend.measure(nd, replace(m.scan, fit=estimator, name=f"node.{nd.name}",
                                                   title=m.scan.title or f"{nd.name} ({m.scan.name})"), extra)
        except UndeclaredRead:
            raise
        except Exception as e:      # noqa: BLE001
            return Attempt(params, Verdict.failed(Reason.JOB_ERROR, f"acquisition failed: {type(e).__name__}: {e}"),
                           {}, None, rule, time.time() - t0), m
        if "undeclared" in box:
            raise box["undeclared"]
        ver = box.get("verdict") or Verdict.of(res)
        prop = box.get("proposal", {})
        self._check_writes(nd, prop)
        m._result = box.get("result", res)          # for the recentre rule
        return Attempt(params, ver, prop, res.get("run"), rule, time.time() - t0), m

    def _check_writes(self, nd: Node, prop: Mapping):
        for full, value in prop.items():
            if not nd.writes_key(full):
                raise UndeclaredWrite(f"node {nd.name!r} proposed {full}, which its writes {list(nd.writes)} do not "
                                      f"declare")
            t, k = split(full)
            K.check(t, k, value)

    def _apply(self, nd: Node, prop: Mapping, rec: NodeRecord):
        dev = self.backend.device()
        for full, value in prop.items():
            t, k = split(full)
            old = dev.get(t, k)
            self.backend.write(t, k, value)
            self.journal.append((nd.name, nd.group, t, k, old, value))
            rec.written[full] = value

    def undo_group(self, group: str) -> list[str]:
        """Put back the value each key had before the group's first write in this run. -> the keys put back."""
        first_old: dict[tuple[str, str], Any] = {}
        for name, grp, t, k, old, _ in self.journal:
            if grp == group and not name.startswith("undo "):
                first_old.setdefault((t, k), old)
        for (t, k), old in first_old.items():
            self.backend.write(t, k, old)
            self.journal.append((f"undo {group}", "", t, k, None, old))
        return [f"{t}:{k}" for t, k in first_old]

    # -- a node with its recoveries
    def run_node(self, nd: Node, params: dict | None = None) -> tuple[NodeRecord, str | None]:
        """-> (record, restart node or None)."""
        rec = self.records.setdefault(nd.name, NodeRecord(nd.name))
        base = {**nd.defaults(), **(params or {})}
        p, rule_name, tries, total = dict(base), "", Counter(), 0
        repeat = False
        while True:
            att, m = self._once(nd, p, rule_name)
            rec.attempts.append(att)
            v = att.verdict
            self.log(f"[node] {nd.name}{' [' + rule_name + ']' if rule_name else ''}: "
                     + ("ok" if v.ok else f"{v.reason.value if v.reason else 'failed'}: {v.text}")
                     + (" | " + ", ".join(f"{k} -> {_fmt(x)}" for k, x in att.proposal.items()) if att.proposal else ""))
            if v.ok:
                self._apply(nd, att.proposal, rec)
                if repeat:
                    p, rule_name, repeat = dict(base), "repeat at normal settings", False
                    continue
                rec.status = "ok"
                return rec, None
            r, moved = None, None
            while total < self.max_tries:
                r = choose(v.reason, tries, nd, m, self.rules)
                if r is None or r.action != "recentre":
                    break
                assert m is not None and m.recentre is not None      # choose() gives recentre only then
                moved = m.recentre(m._result or {})
                if moved:
                    break
                tries[r.name] = r.tries         # nothing to centre on: this rule is used up, try the next one
                r = None
            if r is None or total >= self.max_tries:
                rec.status = "failed"
                return rec, None
            tries[r.name] += 1
            total += 1
            rule_name = f"{r.name} {tries[r.name]}"
            if r.action == "recentre":
                p.update(moved or {})
            elif r.action in ("widen", "narrow"):
                k = r.factor ** tries[r.name] if r.action == "widen" else 1 / r.factor ** tries[r.name]
                p[nd.span] = base[nd.span] * k
                repeat = r.repeat
            elif r.action == "more_reps":
                p[nd.reps] = int(round(base[nd.reps] * r.factor ** tries[r.name]))
            elif r.action == "retry":
                pass
            elif r.action == "restart":
                self._apply(nd, att.proposal, rec)          # the iteration moved the values: keep them, go round again
                rec.status = "failed"
                return rec, nd.restart_at

    # -- the run
    def run(self, only: Iterable[str] | None = None, start_at: str | None = None, stop_at: str | None = None,
            params: Mapping[str, dict] | None = None) -> dict:
        """Run the nodes (all, or `only` these names, from `start_at` to `stop_at`) in graph order. -> report."""
        names = [n.name for n in self.graph]
        want = set(only) if only is not None else set(names)
        bad = sorted(want - set(names)) + [x for x in (start_at, stop_at) if x and x not in names]
        if bad:
            raise KeyError(f"no node(s) {bad}; the graph has {names}")
        lo = names.index(start_at) if start_at else 0
        hi = names.index(stop_at) + 1 if stop_at else len(names)
        todo = [n for n in names[lo:hi] if n in want]
        restarts = Counter()
        i = 0
        while i < len(todo):
            nd = self.graph[todo[i]]
            if nd.group and nd.group in self.skipped_groups:
                self.records.setdefault(nd.name, NodeRecord(nd.name)).status = "skipped"
                i += 1
                continue
            rec, restart = self.run_node(nd, (params or {}).get(nd.name))
            if restart is not None and restarts[restart] < 1 and restart in todo:
                restarts[restart] += 1                       # one more round from each restart node per run
                self.log(f"[node] {nd.name}: not converged -> restart at {restart}")
                i = todo.index(restart)
                continue
            if rec.status == "ok":
                i += 1
                continue
            if nd.skippable and nd.group:
                put_back = self.undo_group(nd.group)
                self.skipped_groups.append(nd.group)
                rec.status = "skipped"
                self.log(f"[node] {nd.name}: no rule left -> skip group {nd.group} (put back {put_back})")
                i += 1
                continue
            self.stopped = nd.name
            for n in todo[i + 1:]:
                self.records.setdefault(n, NodeRecord(n)).status = "not run"
            self.log(f"[node] {nd.name}: no rule left -> stop")
            break
        return self.report()

    def report(self) -> dict:
        written: dict = {}
        for _, _, t, k, _, new in self.journal:
            written[f"{t}:{k}"] = new
        return dict(ok=self.stopped is None and all(r.status in ("ok", "skipped") for r in self.records.values()),
                    stopped=self.stopped, skipped_groups=list(self.skipped_groups),
                    nodes=[r.to_dict() for r in self.records.values()], written=_plain(written))


def _fmt(v) -> str:
    return f"{v:.7g}" if isinstance(v, float) else str(v)


def _plain(x):
    """JSON-safe copy (numpy scalars and arrays to Python, Enums to values)."""
    import numpy as np
    if isinstance(x, Mapping):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, Enum):
        return x.value
    if hasattr(x, "start") and hasattr(x, "stop") and hasattr(x, "n"):
        return [x.start, x.stop, x.n]
    return x
