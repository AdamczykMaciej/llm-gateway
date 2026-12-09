"""Task-aware model router, phase 1: deterministic and explainable.

Given a `TaskProfile` (what the task values and needs) and a list of candidate
`provider/model` pairs, `route()` returns a `RoutingDecision`: an ordered chain
(best first, then fallbacks) and, for every candidate, why it was filtered or
how it scored.

1. Hard filters, all reusing the existing modules and never re-implemented:
   retired models (lifecycle.py), the merged policy and operator-asserted
   region (policy.py), required features (capabilities.py), the profile's
   `allowed_models`, `min_context_tokens`, and open circuit breakers
   (breaker.py).
2. A weighted score of three parts in [0, 1]: quality (a data table keyed by
   task and model, neutral 0.5 when missing), cost (pricing.py, min-max over
   the candidates), latency (a prior or EWMA in milliseconds, min-max).
3. A deterministic tie-break: score, then cheaper, then `provider/model`
   alphabetically. The result does not depend on the order candidates were
   listed in.

The library holds no app names, keys or prompts. Quality and latency numbers
are data the app loads (`QualityTable`, `LatencyBook`). `route()` makes no
network call. Learning is an opt-in hook (`InMemoryLearner`, off by default);
`shadow_route()` reports what the router would pick without changing the chain
the app really uses. With no `TaskProfile`, `resolve_chain()` returns the
app's chain untouched and `complete()` / `chat()` are not changed at all.
"""

import json
import logging
import math
import threading
from collections import OrderedDict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

from opentelemetry import trace

from . import breaker
from .capabilities import missing_capabilities, openai_compat_capabilities
from .config import GatewayConfig
from .errors import PolicyViolationError
from .lifecycle import is_retired, retired_reason
from .policy import ProviderPolicy, compliance_reasons, metadata_for
from .pricing import lookup_price, worst_case_cost_usd
from .providers import RESIDENCY
from .tracing import record_routing_decision

logger = logging.getLogger("llm_gateway")

NEUTRAL = 0.5
"""Score part used when a number is unknown (no quality entry, no price, no latency)."""

FEATURES = ("structured_output", "tools", "images", "streaming")


def model_key(provider: str, model: str) -> str:
    """`provider/model`, the key used by the price table and by this module."""
    return f"{provider}/{model}"


# --------------------------------------------------------------------------- profile


@dataclass(frozen=True)
class TaskProfile:
    """What one kind of task values and needs. Plain data: the app defines
    names such as "scoring" or "summarise" and may keep them in a
    `TaskRegistry`.

    - `quality` / `cost` / `latency`: non-negative weights; only their ratio
      matters (at least one must be positive).
    - `requires`: features every candidate must support (`FEATURES`).
    - `min_context_tokens`: candidates with a smaller known window are
      filtered; a candidate whose window is unknown is filtered too.
    - `residency`: required region, merged into the policy (only narrows).
    - `allowed_models`: when set, only these `provider/model` keys qualify.
    - `input_chars` / `max_output_tokens`: size used for the cost estimate.
    """

    name: str
    quality: float = 0.6
    cost: float = 0.25
    latency: float = 0.15
    requires: tuple[str, ...] = ()
    min_context_tokens: int = 0
    residency: str | None = None
    allowed_models: tuple[str, ...] | None = None
    input_chars: int = 4000
    max_output_tokens: int = 1000

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("TaskProfile.name must be a non-empty string")
        weights = (self.quality, self.cost, self.latency)
        if any(
            isinstance(w, bool) or not isinstance(w, int | float) or not math.isfinite(w) or w < 0
            for w in weights
        ):
            raise ValueError("TaskProfile weights must be finite non-negative numbers")
        if sum(weights) <= 0:
            raise ValueError("TaskProfile needs at least one positive weight")
        unknown = [f for f in self.requires if f not in FEATURES]
        if unknown:
            raise ValueError(f"unknown required feature(s) {unknown}; use {list(FEATURES)}")
        object.__setattr__(self, "requires", tuple(dict.fromkeys(self.requires)))
        if self.min_context_tokens < 0:
            raise ValueError("min_context_tokens must be >= 0")
        if self.allowed_models is not None:
            object.__setattr__(self, "allowed_models", tuple(self.allowed_models))

    def weights(self) -> tuple[float, float, float]:
        """(quality, cost, latency) normalised to sum to 1."""
        total = self.quality + self.cost + self.latency
        return (self.quality / total, self.cost / total, self.latency / total)


class TaskRegistry:
    """A name -> `TaskProfile` lookup the app fills in."""

    def __init__(self, profiles: Iterable[TaskProfile] = ()) -> None:
        self._profiles: dict[str, TaskProfile] = {}
        for profile in profiles:
            self.register(profile)

    def register(self, profile: TaskProfile) -> None:
        """Add or replace a profile by its name."""
        self._profiles[profile.name] = profile

    def get(self, name: str) -> TaskProfile:
        """The profile registered under `name`; KeyError if unknown."""
        try:
            return self._profiles[name]
        except KeyError:
            raise KeyError(f"unknown task {name!r}; registered: {sorted(self._profiles)}") from None

    def names(self) -> list[str]:
        """Registered task names, sorted."""
        return sorted(self._profiles)


@dataclass(frozen=True)
class Candidate:
    """One `provider/model` the router may pick. `context_tokens` is the
    model's window when the app knows it (the library does not guess)."""

    provider: str
    model: str
    context_tokens: int | None = None

    @property
    def key(self) -> str:
        return model_key(self.provider, self.model)

    @classmethod
    def parse(cls, key: str, context_tokens: int | None = None) -> "Candidate":
        provider, sep, model = key.partition("/")
        if not sep or not provider or not model:
            raise ValueError(f"expected 'provider/model', got {key!r}")
        return cls(provider, model, context_tokens)


# --------------------------------------------------------------------------- data


@dataclass(frozen=True)
class QualityEntry:
    """A quality estimate in [0, 1] with how many samples back it and where it
    came from (for example "offline eval 2026-12" or "learned")."""

    value: float
    samples: int = 0
    source: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.value, int | float) or not 0.0 <= self.value <= 1.0:
            raise ValueError("QualityEntry.value must be within [0, 1]")
        if self.samples < 0:
            raise ValueError("QualityEntry.samples must be >= 0")


class QualityLike(Protocol):
    def get(self, task: str, key: str) -> QualityEntry | None: ...


def _number(value: Any, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{what} must be a number, got {type(value).__name__}")
    return float(value)


def _entry_from(raw: Any) -> "QualityEntry":
    if isinstance(raw, QualityEntry):
        return raw
    if isinstance(raw, Mapping):
        extra = set(raw) - {"value", "samples", "source"}
        if extra:
            raise ValueError(f"unknown field(s) {sorted(extra)}")
        if "value" not in raw:
            raise ValueError("missing 'value'")
        samples = _number(raw.get("samples", 0), "samples")
        if samples != int(samples):
            raise ValueError("samples must be a whole number")
        source = raw.get("source", "")
        if not isinstance(source, str):
            raise ValueError("source must be a string")
        return QualityEntry(_number(raw["value"], "value"), int(samples), source)
    return QualityEntry(_number(raw, "value"))


class QualityTable:
    """Quality priors keyed by (task, `provider/model`). Plain data, loadable
    from a mapping or JSON file and overridable by the app. A missing entry
    is `None`; the router then uses the neutral prior."""

    def __init__(self, entries: Mapping[tuple[str, str], QualityEntry] | None = None) -> None:
        self._entries: dict[tuple[str, str], QualityEntry] = dict(entries or {})

    def get(self, task: str, key: str) -> QualityEntry | None:
        """The entry for the task and `provider/model` (or bare model), or None."""
        entry = self._entries.get((task, key))
        if entry is None:
            # A bare model name (no provider) applies to every provider.
            entry = self._entries.get((task, key.partition("/")[2]))
        return entry

    def set(self, task: str, key: str, entry: QualityEntry) -> None:
        """Add or replace one entry."""
        self._entries[(task, key)] = entry

    def overridden_by(self, other: "QualityTable") -> "QualityTable":
        """A new table: this one's entries with `other`'s on top."""
        merged = dict(self._entries)
        merged.update(other._entries)
        return QualityTable(merged)

    def __len__(self) -> int:
        return len(self._entries)

    @classmethod
    def from_mapping(
        cls, data: Mapping[str, Any], *, known_tasks: Iterable[str] | None = None
    ) -> "QualityTable":
        """`{"task": {"provider/model": 0.8 | {"value": .., "samples": .., "source": ..}}}`.

        Every malformed shape raises `ValueError` (booleans and strings are
        not numbers). With `known_tasks`, a task not in it is logged as a
        warning (likely a typo) but still loaded."""
        if not isinstance(data, Mapping):
            raise ValueError("quality table must be a mapping of task -> models")
        known = None if known_tasks is None else set(known_tasks)
        table = cls()
        for task, models in data.items():
            if known is not None and task not in known:
                logger.warning("llm_gateway quality table has entries for unknown task %r", task)
            if not isinstance(models, Mapping):
                raise ValueError(f"quality table: task {task!r} must map models to entries")
            for key, raw in models.items():
                try:
                    entry = _entry_from(raw)
                except (TypeError, KeyError, ValueError) as exc:
                    raise ValueError(f"quality table: bad entry {task!r}/{key!r}: {exc}") from None
                table.set(str(task), str(key), entry)
        return table

    @classmethod
    def from_json(cls, path: str | Path) -> "QualityTable":
        """Load a table from a JSON file (see `from_mapping`)."""
        return cls.from_mapping(json.loads(Path(path).read_text(encoding="utf-8")))

    def to_mapping(self) -> dict[str, dict[str, dict[str, Any]]]:
        """The table as plain data, the shape `from_mapping` reads."""
        out: dict[str, dict[str, dict[str, Any]]] = {}
        for (task, key), e in sorted(self._entries.items()):
            out.setdefault(task, {})[key] = {
                "value": e.value,
                "samples": e.samples,
                "source": e.source,
            }
        return out


class LatencyBook:
    """Typical latency in milliseconds per `provider/model`: an app-supplied
    prior, refined by an EWMA of observed latencies."""

    def __init__(self, priors: Mapping[str, float] | None = None, alpha: float = 0.2) -> None:
        if not 0.0 < alpha <= 1.0:
            raise ValueError("alpha must be in (0, 1]")
        self._alpha = alpha
        self._ms: dict[str, float] = {}
        for key, value in (priors or {}).items():
            ms = (
                float(value)
                if isinstance(value, int | float) and not isinstance(value, bool)
                else math.nan
            )
            if not math.isfinite(ms) or ms < 0:
                raise ValueError(f"latency prior for {key!r} must be a finite number >= 0")
            self._ms[key] = ms
        self._lock = threading.Lock()

    def get(self, key: str) -> float | None:
        """Latency in ms for a `provider/model`, or None when unknown."""
        with self._lock:
            return self._ms.get(key)

    def observe(self, key: str, latency_ms: float) -> None:
        """Fold one observed latency into the EWMA; NaN, inf and negatives are ignored."""
        if not math.isfinite(latency_ms) or latency_ms < 0:
            return
        with self._lock:
            old = self._ms.get(key)
            self._ms[key] = latency_ms if old is None else old + self._alpha * (latency_ms - old)


# --------------------------------------------------------------------------- decision


@dataclass(frozen=True)
class CandidateReport:
    """Why one candidate is in or out. `filtered` lists the hard-filter
    reasons (empty when it qualified); otherwise `quality`, `cost`, `latency`
    are the score parts in [0, 1] and `score` their weighted sum."""

    key: str
    filtered: tuple[str, ...] = ()
    quality: float | None = None
    cost: float | None = None
    latency: float | None = None
    score: float | None = None
    rank: int | None = None
    notes: tuple[str, ...] = ()
    """Where an unknown number was replaced by the neutral prior."""


@dataclass(frozen=True)
class RoutingDecision:
    """The router's answer: the ordered chain and one report per candidate."""

    task: str
    chain: tuple[Candidate, ...]
    """Best first, then fallbacks."""
    reports: tuple[CandidateReport, ...]
    """One per input candidate: the ranked ones first, then the filtered ones."""

    @property
    def keys(self) -> tuple[str, ...]:
        """The chain as `provider/model` strings."""
        return tuple(c.key for c in self.chain)

    @property
    def best(self) -> Candidate | None:
        """The first candidate in the chain, or None when nothing qualified."""
        return self.chain[0] if self.chain else None

    def provider_order(self) -> list[str]:
        """The chain as provider ids, de-duplicated, for `provider_order`-style use."""
        return list(dict.fromkeys(c.provider for c in self.chain))

    def explain(self) -> str:
        """A readable account of the decision: ranks, score parts, filter reasons."""
        lines = [f"task={self.task} chain={', '.join(self.keys) or '<empty>'}"]
        for r in self.reports:
            if r.filtered:
                lines.append(f"  - {r.key}: filtered ({'; '.join(r.filtered)})")
            else:
                lines.append(
                    f"  {r.rank}. {r.key}: score={r.score:.4f} quality={r.quality:.3f} "
                    f"cost={r.cost:.3f} latency={r.latency:.3f}"
                    + (f" [{'; '.join(r.notes)}]" if r.notes else "")
                )
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        """The decision as JSON-serialisable data."""
        return {
            "task": self.task,
            "chain": list(self.keys),
            "candidates": [
                {
                    "key": r.key,
                    "filtered": list(r.filtered),
                    "quality": r.quality,
                    "cost": r.cost,
                    "latency": r.latency,
                    "score": r.score,
                    "rank": r.rank,
                    "notes": list(r.notes),
                }
                for r in self.reports
            ],
        }


# --------------------------------------------------------------------------- routing


def _filter_reasons(
    cand: Candidate,
    profile: TaskProfile,
    *,
    config: GatewayConfig,
    policy: ProviderPolicy,
    is_open: Callable[[str, str | None], bool],
) -> list[str]:
    reasons: list[str] = []
    entry = is_retired(cand.provider, cand.model)
    if entry is not None and config.block_retired_models:
        reasons.append(f"retired: {retired_reason(entry)}")
    if profile.allowed_models is not None and cand.key not in profile.allowed_models:
        reasons.append("not in allowed_models")
    if config.require_residency:
        actual = RESIDENCY[cand.provider](config) if cand.provider in RESIDENCY else "unknown"
        if actual != config.require_residency:
            reasons.append(
                f"residency={actual} does not match require_residency={config.require_residency}"
            )
    reasons.extend(
        compliance_reasons(
            policy, cand.provider, metadata_for(config.provider_metadata, cand.provider)
        )
    )
    reasons.extend(
        missing_capabilities(
            cand.provider,
            cand.model,
            profile.requires,
            require_parameters=policy.require_parameters,
            vertex_structured_outputs=config.vertex_structured_outputs,
            openai_compat=openai_compat_capabilities(
                supports_tools=config.openai_compat_supports_tools,
                strict_json_schema=config.openai_compat_strict_json_schema,
            ),
        )
    )
    if profile.min_context_tokens:
        if cand.context_tokens is None:
            reasons.append(f"context window unknown, {profile.min_context_tokens} tokens required")
        elif cand.context_tokens < profile.min_context_tokens:
            reasons.append(
                f"context {cand.context_tokens} < required {profile.min_context_tokens} tokens"
            )
    if is_open(cand.provider, cand.model):
        reasons.append("circuit breaker open")
    return reasons


def _dedupe(candidates: Sequence[Candidate]) -> list[Candidate]:
    """One candidate per key, independent of input order: the largest known
    context window wins (an unknown window counts as smallest). The result is
    in first-seen key order; ranking does not depend on it."""
    best: dict[str, Candidate] = {}
    for cand in candidates:
        old = best.get(cand.key)
        if old is None or (cand.context_tokens or -1) > (old.context_tokens or -1):
            best[cand.key] = cand
    return list(best.values())


def _min_max_inverse(value: float, lo: float, hi: float) -> float:
    """1.0 for the smallest value, 0.0 for the largest; 1.0 when all are equal."""
    return 1.0 if hi <= lo else (hi - value) / (hi - lo)


def route(
    profile: TaskProfile,
    candidates: Sequence[Candidate],
    *,
    config: GatewayConfig | None = None,
    policy: ProviderPolicy | None = None,
    quality: QualityLike | None = None,
    latency: LatencyBook | None = None,
    is_open: Callable[[str, str | None], bool] = breaker.is_open,
) -> RoutingDecision:
    """Filter and rank `candidates` for `profile`. Pure and offline: reads the
    breaker state and the tables it is given, never calls a model. Duplicate
    candidates are reported once. An empty chain means nothing qualified;
    the reasons are in `reports`."""
    config = config or GatewayConfig()
    quality = quality or QualityTable()
    latency = latency or LatencyBook()
    effective = config.policy.narrowed_by(policy)
    if profile.residency:
        effective = effective.narrowed_by(ProviderPolicy(residency=profile.residency))

    unique = _dedupe(candidates)
    survivors: list[Candidate] = []
    reports: dict[str, CandidateReport] = {}
    for cand in unique:
        reasons = _filter_reasons(cand, profile, config=config, policy=effective, is_open=is_open)
        if reasons:
            reports[cand.key] = CandidateReport(cand.key, filtered=tuple(reasons))
        else:
            survivors.append(cand)

    prices = {
        c.key: worst_case_cost_usd(
            lookup_price(
                c.provider, c.model, config.model_prices, vertex_location=config.vertex_location
            ),
            input_chars=profile.input_chars,
            max_output_tokens=profile.max_output_tokens,
        )
        for c in survivors
    }
    known_costs = [v for v in prices.values() if v is not None]
    lo_c, hi_c = (min(known_costs), max(known_costs)) if known_costs else (0.0, 0.0)
    latencies = {c.key: latency.get(c.key) for c in survivors}
    known_lat = [v for v in latencies.values() if v is not None]
    lo_l, hi_l = (min(known_lat), max(known_lat)) if known_lat else (0.0, 0.0)
    wq, wc, wl = profile.weights()

    scored: list[tuple[tuple[float, float, str], Candidate, CandidateReport]] = []
    for cand in survivors:
        notes = []
        entry = quality.get(profile.name, cand.key)
        q = NEUTRAL if entry is None else entry.value
        if entry is None:
            notes.append("quality unknown, neutral prior")
        price = prices[cand.key]
        if price is None:
            c_part = NEUTRAL
            notes.append("price unknown, neutral prior")
        else:
            c_part = _min_max_inverse(price, lo_c, hi_c)
        ms = latencies[cand.key]
        if ms is None:
            l_part = NEUTRAL
            notes.append("latency unknown, neutral prior")
        else:
            l_part = _min_max_inverse(ms, lo_l, hi_l)
        score = round(wq * q + wc * c_part + wl * l_part, 9)
        sort_key = (-score, math.inf if price is None else price, cand.key)
        scored.append(
            (
                sort_key,
                cand,
                CandidateReport(
                    cand.key,
                    quality=round(q, 6),
                    cost=round(c_part, 6),
                    latency=round(l_part, 6),
                    score=score,
                    notes=tuple(notes),
                ),
            )
        )
    scored.sort(key=lambda item: item[0])
    chain = tuple(item[1] for item in scored)
    ranked = [
        CandidateReport(
            r.key,
            quality=r.quality,
            cost=r.cost,
            latency=r.latency,
            score=r.score,
            rank=i,
            notes=r.notes,
        )
        for i, (_, _, r) in enumerate(scored, start=1)
    ]
    filtered = [reports[c.key] for c in unique if c.key in reports]
    return RoutingDecision(profile.name, chain, tuple(ranked + filtered))


def resolve_chain(
    provider_order: Sequence[str],
    profile: TaskProfile | None = None,
    *,
    candidates: Sequence[Candidate] | None = None,
    **route_kwargs: Any,
) -> list[str]:
    """The provider order to use. With no `profile` (or no `candidates`) it is
    `provider_order` unchanged, exactly as before this module existed. With
    both, it is the routed chain as provider ids.

    Raises `PolicyViolationError` (with `exclusions` naming each filtered
    `provider/model` and why) when every candidate is filtered: it never
    returns a provider that a hard filter excluded, and never falls back to
    `provider_order`."""
    if profile is None or candidates is None:
        return list(provider_order)
    decision = route(profile, candidates, **route_kwargs)
    order = decision.provider_order()
    if not order:
        exclusions = {r.key: r.filtered for r in decision.reports if r.filtered}
        detail = "; ".join(f"{k}: {', '.join(v)}" for k, v in exclusions.items())
        raise PolicyViolationError(
            f"No candidate qualifies for task {profile.name!r}. "
            f"Excluded: {detail or 'no candidates'}.",
            exclusions,
        )
    return order


# --------------------------------------------------------------------------- shadow


@dataclass(frozen=True)
class ShadowResult:
    """What the router would do next to what the app does. `current` is a
    copy of the app's chain, passed through untouched."""

    decision: RoutingDecision
    current: tuple[str, ...]
    error: str | None = None
    """Set when the router itself failed; the decision is then empty."""

    @property
    def would_pick(self) -> str | None:
        """The `provider/model` the router would pick first, or None."""
        return self.decision.keys[0] if self.decision.chain else None

    @property
    def differs(self) -> bool:
        """True when the router's first pick differs from the app's; False if it failed."""
        if self.error is not None:
            return False
        return self.decision.keys[:1] != self.current[:1]


def shadow_route(
    profile: TaskProfile,
    candidates: Sequence[Candidate],
    current: Sequence[str],
    *,
    span: trace.Span | None = None,
    **route_kwargs: Any,
) -> ShadowResult:
    """Run the router next to the chain the app really uses and emit the
    decision on the span (default: the current span) so the app can log
    "router would pick X". It never changes `current` and never raises: a
    router failure is logged and yields an empty decision."""
    current_keys = tuple(current)
    error: str | None = None
    try:
        decision = route(profile, candidates, **route_kwargs)
    except Exception as exc:  # noqa: BLE001 — shadow mode must never break the real request
        logger.warning("llm_gateway task router shadow failed task=%s", profile.name, exc_info=True)
        decision = RoutingDecision(profile.name, (), ())
        error = type(exc).__name__
    result = ShadowResult(decision, current_keys, error)
    record_routing_decision(
        span if span is not None else trace.get_current_span(),
        task=profile.name,
        would_pick=result.would_pick,
        chain=decision.keys,
        current=current_keys,
        differs=result.differs,
        error=error,
    )
    logger.debug(
        "llm_gateway task router shadow task=%s would_pick=%s current=%s",
        profile.name,
        result.would_pick,
        current_keys[:1],
    )
    return result


# --------------------------------------------------------------------------- learning hook

SignalKind = Literal["success", "schema_fail", "retry", "latency", "thumbs"]


@dataclass(frozen=True)
class Signal:
    """One observed outcome. `value` is milliseconds for "latency", and
    positive for a thumbs up / non-positive for a thumbs down; ignored for
    the other kinds."""

    kind: SignalKind
    value: float = 0.0


class OutcomeRecorder(Protocol):
    """The phase-2 interface: the app reports how a task went on a model."""

    def record_outcome(self, task: str, model: str, signal: Signal) -> None:
        """Record one outcome signal for a task on a model."""
        ...


class InMemoryLearner:
    """Beta(alpha, beta) quality estimate per (task, model), seeded from a
    base `QualityTable` prior. **Off by default and never auto-enabled**: with
    `enabled=False` `record_outcome` does nothing and `get` returns the base
    table's entry, so the router behaves as if the learner were absent.

    Updates: success +1 alpha, schema_fail +1 beta, retry +0.5 beta, thumbs
    +1 to alpha (up) or beta (down); latency feeds the `LatencyBook` EWMA.
    The prior counts as `prior_strength` pseudo-samples (default 10), so a
    few outcomes cannot swing it. State is in memory only. It plugs into
    `route(quality=learner)`."""

    def __init__(
        self,
        base: QualityTable | None = None,
        *,
        enabled: bool = False,
        prior_strength: float = 10.0,
        latency: LatencyBook | None = None,
        max_keys: int = 10_000,
    ) -> None:
        if prior_strength <= 0:
            raise ValueError("prior_strength must be > 0")
        if max_keys < 1:
            raise ValueError("max_keys must be >= 1")
        self._max_keys = max_keys
        self.enabled = enabled
        self._base = base or QualityTable()
        self._strength = prior_strength
        self._latency = latency
        self._counts: OrderedDict[tuple[str, str], tuple[float, float, int]] = OrderedDict()
        self._lock = threading.Lock()

    def record_outcome(self, task: str, model: str, signal: Signal) -> None:
        """Record one outcome signal for a task on a model."""
        if not self.enabled:
            return
        if signal.kind == "latency":
            if self._latency is not None:
                self._latency.observe(model, signal.value)
            return
        if signal.kind == "success":
            d_a, d_b = 1.0, 0.0
        elif signal.kind == "schema_fail":
            d_a, d_b = 0.0, 1.0
        elif signal.kind == "retry":
            d_a, d_b = 0.0, 0.5
        elif signal.kind == "thumbs":
            d_a, d_b = (1.0, 0.0) if signal.value > 0 else (0.0, 1.0)
        else:
            raise ValueError(f"unknown signal kind {signal.kind!r}")
        with self._lock:
            entry = self._base.get(task, model)
            prior = NEUTRAL if entry is None else entry.value
            a, b, n = self._counts.get(
                (task, model), (prior * self._strength, (1 - prior) * self._strength, 0)
            )
            self._counts[(task, model)] = (a + d_a, b + d_b, n + 1)
            self._counts.move_to_end((task, model))
            while len(self._counts) > self._max_keys:
                self._counts.popitem(last=False)  # least recently updated

    def get(self, task: str, key: str) -> QualityEntry | None:
        """The learned estimate when enabled and seen, else the base table's entry."""
        base = self._base.get(task, key)
        if not self.enabled:
            return base
        with self._lock:
            counts = self._counts.get((task, key)) or self._counts.get(
                (task, key.partition("/")[2])
            )
        if counts is None:
            return base
        a, b, n = counts
        return QualityEntry(a / (a + b), (base.samples if base else 0) + n, "learned")


__all__ = [
    "FEATURES",
    "NEUTRAL",
    "Candidate",
    "CandidateReport",
    "InMemoryLearner",
    "LatencyBook",
    "OutcomeRecorder",
    "QualityEntry",
    "QualityLike",
    "QualityTable",
    "RoutingDecision",
    "ShadowResult",
    "Signal",
    "SignalKind",
    "TaskProfile",
    "TaskRegistry",
    "model_key",
    "resolve_chain",
    "route",
    "shadow_route",
]
