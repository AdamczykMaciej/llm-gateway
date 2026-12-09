"""Task router phase 1: filters, scoring, tie-break, learning hook, shadow mode,
backward compatibility. Offline: no provider is ever called."""

import json
import random

import pytest

from llm_gateway import (
    GatewayConfig,
    PolicyViolationError,
    ProviderMetadata,
    ProviderPolicy,
    breaker,
)
from llm_gateway.pricing import ModelPrice
from llm_gateway.routing import RequestProfile, plan_chain
from llm_gateway.task_router import (
    NEUTRAL,
    Candidate,
    InMemoryLearner,
    LatencyBook,
    QualityEntry,
    QualityTable,
    Signal,
    TaskProfile,
    TaskRegistry,
    resolve_chain,
    route,
    shadow_route,
)

CHEAP = Candidate("openai", "cheap-m")
MID = Candidate("anthropic", "mid-m")
BIG = Candidate("vertex", "big-m")


def _price(inp: float, out: float) -> ModelPrice:
    return ModelPrice(input_per_mtok=inp, output_per_mtok=out)


def _config(**kw) -> GatewayConfig:
    prices = {
        "openai/cheap-m": _price(0.1, 0.4),
        "anthropic/mid-m": _price(1.0, 5.0),
        "vertex/big-m": _price(5.0, 25.0),
    }
    meta = {
        "openai": ProviderMetadata(region="us"),
        "anthropic": ProviderMetadata(region="eu"),
        "vertex": ProviderMetadata(region="eu"),
    }
    return GatewayConfig(model_prices=prices, provider_metadata=meta, **kw)


@pytest.fixture(autouse=True)
def _reset():
    breaker.reset()
    yield
    breaker.reset()


def _by_key(decision):
    return {r.key: r for r in decision.reports}


# ------------------------------------------------------------------ profile


def test_profile_validation_and_weights():
    p = TaskProfile("t", quality=2, cost=1, latency=1)
    assert p.weights() == (0.5, 0.25, 0.25)
    for bad in (
        dict(name=" "),
        dict(name="t", quality=-1),
        dict(name="t", quality=0, cost=0, latency=0),
        dict(name="t", quality=float("nan")),
        dict(name="t", requires=("telepathy",)),
        dict(name="t", min_context_tokens=-1),
    ):
        with pytest.raises(ValueError):
            TaskProfile(**bad)


def test_registry_lookup():
    reg = TaskRegistry([TaskProfile("scoring"), TaskProfile("classify")])
    assert reg.names() == ["classify", "scoring"]
    assert reg.get("scoring").name == "scoring"
    with pytest.raises(KeyError, match="unknown task"):
        reg.get("nope")


def test_candidate_parse():
    assert Candidate.parse("a/b/c", 5) == Candidate("a", "b/c", 5)
    with pytest.raises(ValueError):
        Candidate.parse("nomodel")


# ------------------------------------------------------------------ filters


def test_allowed_models_filter():
    p = TaskProfile("t", allowed_models=("anthropic/mid-m",))
    d = route(p, [CHEAP, MID, BIG], config=_config())
    assert d.keys == ("anthropic/mid-m",)
    assert _by_key(d)["openai/cheap-m"].filtered == ("not in allowed_models",)


def test_residency_filter_from_profile_and_policy():
    d = route(TaskProfile("t", residency="eu"), [CHEAP, MID, BIG], config=_config())
    assert "openai/cheap-m" not in d.keys
    assert "region=us" in _by_key(d)["openai/cheap-m"].filtered[0]
    d2 = route(
        TaskProfile("t"), [CHEAP, MID, BIG], config=_config(), policy=ProviderPolicy(residency="eu")
    )
    assert d2.keys == d.keys


def test_unasserted_region_fails_residency():
    d = route(TaskProfile("t", residency="eu"), [Candidate("groq", "x")], config=_config())
    assert d.chain == () and d.reports[0].filtered


def test_global_policy_is_respected():
    cfg = _config(policy_ignore="anthropic")
    d = route(TaskProfile("t"), [CHEAP, MID], config=cfg)
    assert d.keys == ("openai/cheap-m",)
    assert "listed in ignore" in _by_key(d)["anthropic/mid-m"].filtered


def test_config_require_residency():
    cfg = _config(require_residency="eu")
    d = route(TaskProfile("t"), [Candidate("groq", "x")], config=cfg)
    assert d.chain == ()


def test_capability_filter():
    groq = Candidate("groq", "openai/gpt-oss-120b")
    d = route(TaskProfile("t", requires=("images",)), [groq, BIG], config=_config())
    assert "groq/openai/gpt-oss-120b" not in d.keys
    assert "image input" in _by_key(d)["groq/openai/gpt-oss-120b"].filtered[0]


def test_min_context_filter_known_and_unknown():
    small = Candidate("openai", "cheap-m", 8_000)
    unknown = Candidate("anthropic", "mid-m")
    big = Candidate("vertex", "big-m", 200_000)
    d = route(TaskProfile("t", min_context_tokens=100_000), [small, unknown, big], config=_config())
    assert d.keys == ("vertex/big-m",)
    r = _by_key(d)
    assert "< required" in r["openai/cheap-m"].filtered[0]
    assert "unknown" in r["anthropic/mid-m"].filtered[0]


def test_retired_model_filtered():
    from llm_gateway.lifecycle import LIFECYCLE, is_retired

    provider, model = next(k for k in LIFECYCLE if is_retired(*k) is not None)
    d = route(
        TaskProfile("t"), [Candidate(provider, model)], config=_config(block_retired_models=True)
    )
    assert d.chain == () and d.reports[0].filtered[0].startswith("retired")


def test_breaker_open_excluded_and_closed_kept():
    cfg = _config()
    for _ in range(cfg.breaker_failure_threshold):
        breaker.record_failure(
            "anthropic",
            threshold=cfg.breaker_failure_threshold,
            cooldown_seconds=60.0,
            model="mid-m",
        )
    assert breaker.is_open("anthropic", "mid-m")
    d = route(TaskProfile("t"), [CHEAP, MID], config=cfg)
    assert d.keys == ("openai/cheap-m",)
    assert _by_key(d)["anthropic/mid-m"].filtered == ("circuit breaker open",)


def test_breaker_injectable():
    d = route(TaskProfile("t"), [CHEAP, MID], config=_config(), is_open=lambda p, m: p == "openai")
    assert d.keys == ("anthropic/mid-m",)


def test_everything_filtered_gives_empty_chain_with_reasons():
    d = route(TaskProfile("t", allowed_models=()), [CHEAP, MID], config=_config())
    assert d.chain == () and d.best is None and d.provider_order() == []
    assert all(r.filtered for r in d.reports)
    assert "filtered" in d.explain()


# ------------------------------------------------------------------ scoring


def test_quality_dominates_when_weighted():
    q = QualityTable.from_mapping(
        {"scoring": {"vertex/big-m": 0.95, "anthropic/mid-m": 0.7, "openai/cheap-m": 0.4}}
    )
    p = TaskProfile("scoring", quality=1, cost=0.0, latency=0.0)
    assert route(p, [CHEAP, MID, BIG], config=_config(), quality=q).keys == (
        "vertex/big-m",
        "anthropic/mid-m",
        "openai/cheap-m",
    )


def test_cost_dominates_when_weighted():
    p = TaskProfile("classify", quality=0.0, cost=1, latency=0.0)
    d = route(p, [BIG, MID, CHEAP], config=_config())
    assert d.keys == ("openai/cheap-m", "anthropic/mid-m", "vertex/big-m")
    r = _by_key(d)
    assert r["openai/cheap-m"].cost == 1.0 and r["vertex/big-m"].cost == 0.0


def test_latency_dominates_and_ewma():
    book = LatencyBook({"openai/cheap-m": 900, "anthropic/mid-m": 300, "vertex/big-m": 600})
    p = TaskProfile("coach_chat", quality=0.0, cost=0.0, latency=1)
    assert route(p, [CHEAP, MID, BIG], config=_config(), latency=book).keys[0] == "anthropic/mid-m"
    for _ in range(40):
        book.observe("anthropic/mid-m", 5000)
    book.observe("anthropic/mid-m", float("nan"))
    book.observe("anthropic/mid-m", -1)
    assert route(p, [CHEAP, MID, BIG], config=_config(), latency=book).keys[-1] == "anthropic/mid-m"
    assert book.get("nope") is None
    with pytest.raises(ValueError):
        LatencyBook(alpha=0)


def test_missing_quality_uses_neutral_prior_and_says_so():
    d = route(TaskProfile("t", quality=1, cost=0, latency=0), [CHEAP], config=_config())
    r = d.reports[0]
    assert r.quality == NEUTRAL and "quality unknown, neutral prior" in r.notes
    assert "latency unknown, neutral prior" in r.notes


def test_unpriced_model_gets_neutral_cost():
    d = route(TaskProfile("t"), [Candidate("openai", "unpriced-xyz"), CHEAP], config=_config())
    assert _by_key(d)["openai/unpriced-xyz"].cost == NEUTRAL


def test_bare_model_quality_key_matches_any_provider():
    q = QualityTable.from_mapping({"t": {"cheap-m": 0.9}})
    assert q.get("t", "openai/cheap-m").value == 0.9
    assert q.get("t", "openai/other") is None


def test_quality_table_json_roundtrip_and_override(tmp_path):
    data = {"t": {"openai/cheap-m": {"value": 0.8, "samples": 120, "source": "offline eval"}}}
    path = tmp_path / "q.json"
    path.write_text(json.dumps(data))
    table = QualityTable.from_json(path)
    assert table.get("t", "openai/cheap-m") == QualityEntry(0.8, 120, "offline eval")
    assert table.to_mapping() == data
    merged = table.overridden_by(QualityTable.from_mapping({"t": {"openai/cheap-m": 0.1}}))
    assert merged.get("t", "openai/cheap-m").value == 0.1
    assert table.get("t", "openai/cheap-m").value == 0.8  # original untouched
    assert len(merged) == 1


@pytest.mark.parametrize(
    "bad",
    [
        {"t": 3},
        {"t": {"a/b": {"value": 0.5, "bogus": 1}}},
        {"t": {"a/b": 1.5}},
        {"t": {"a/b": {"value": 0.5, "samples": -1}}},
    ],
)
def test_quality_table_rejects_bad_data(bad):
    with pytest.raises(ValueError):
        QualityTable.from_mapping(bad)


# ------------------------------------------------------------------ tie-break


def test_tie_break_cheaper_then_alphabetical_independent_of_input_order():
    cfg = GatewayConfig(
        model_prices={
            "openai/b": _price(1, 1),
            "openai/a": _price(1, 1),
            "openai/c": _price(0.5, 0.5),
        }
    )
    # Quality only, all neutral: equal scores.
    p = TaskProfile("t", quality=1, cost=0, latency=0)
    cands = [Candidate("openai", m) for m in ("b", "a", "c")]
    expected = ("openai/c", "openai/a", "openai/b")
    for seed in range(10):
        shuffled = cands[:]
        random.Random(seed).shuffle(shuffled)
        assert route(p, shuffled, config=cfg).keys == expected


def test_unpriced_loses_ties_and_duplicates_collapse():
    cfg = GatewayConfig(model_prices={"openai/a": _price(1, 1)})
    p = TaskProfile("t", quality=1, cost=0, latency=0)
    d = route(
        p,
        [Candidate("openai", "z"), Candidate("openai", "a"), Candidate("openai", "a")],
        config=cfg,
    )
    assert d.keys == ("openai/a", "openai/z")
    assert len(d.reports) == 2


def test_decision_is_repeatable_and_serialisable():
    q = QualityTable.from_mapping({"t": {"vertex/big-m": 0.9}})
    runs = [
        route(TaskProfile("t"), [CHEAP, MID, BIG], config=_config(), quality=q) for _ in range(3)
    ]
    assert runs[0] == runs[1] == runs[2]
    out = runs[0].to_dict()
    assert json.loads(json.dumps(out))["chain"] == list(runs[0].keys)
    assert runs[0].provider_order() == [c.provider for c in runs[0].chain]
    assert "1." in runs[0].explain()


# ------------------------------------------------------------------ learning hook


def test_learner_off_by_default_is_inert():
    base = QualityTable.from_mapping({"t": {"m": 0.7}})
    learner = InMemoryLearner(base)
    assert learner.enabled is False
    for _ in range(50):
        learner.record_outcome("t", "m", Signal("schema_fail"))
    assert learner.get("t", "m").value == 0.7
    assert learner.get("t", "other") is None


def test_learner_beta_updates_when_enabled():
    base = QualityTable.from_mapping({"t": {"m": QualityEntry(0.5, 10, "eval")}})
    learner = InMemoryLearner(base, enabled=True, prior_strength=10)
    learner.record_outcome("t", "m", Signal("success"))
    first = learner.get("t", "m")
    assert (
        first.value == pytest.approx(6 / 11) and first.samples == 11 and first.source == "learned"
    )
    learner.record_outcome("t", "m", Signal("schema_fail"))
    learner.record_outcome("t", "m", Signal("retry"))
    assert learner.get("t", "m").value < first.value
    before = learner.get("t", "m").value
    learner.record_outcome("t", "m", Signal("thumbs", 1))
    assert learner.get("t", "m").value > before
    mid = learner.get("t", "m").value
    learner.record_outcome("t", "m", Signal("thumbs", -1))
    assert learner.get("t", "m").value < mid


def test_learner_converges_and_unseen_pair_falls_back():
    learner = InMemoryLearner(enabled=True)
    for _ in range(500):
        learner.record_outcome("t", "m", Signal("success"))
    assert learner.get("t", "m").value > 0.95
    assert learner.get("t", "other") is None


def test_learner_latency_feeds_book_and_unknown_kind_raises():
    book = LatencyBook()
    learner = InMemoryLearner(enabled=True, latency=book)
    learner.record_outcome("t", "p/m", Signal("latency", 120))
    assert book.get("p/m") == 120
    InMemoryLearner(enabled=True).record_outcome("t", "p/m", Signal("latency", 1))
    with pytest.raises(ValueError):
        learner.record_outcome("t", "m", Signal("nonsense"))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        InMemoryLearner(prior_strength=0)


def test_learner_plugs_into_route_and_changes_ranking_only_when_enabled():
    base = QualityTable.from_mapping({"t": {"openai/cheap-m": 0.9, "anthropic/mid-m": 0.6}})
    p = TaskProfile("t", quality=1, cost=0, latency=0)
    learner = InMemoryLearner(base, prior_strength=2)
    for _ in range(20):
        learner.record_outcome("t", "openai/cheap-m", Signal("schema_fail"))
    off = route(p, [CHEAP, MID], config=_config(), quality=learner)
    assert off.keys[0] == "openai/cheap-m"
    learner.enabled = True
    for _ in range(20):
        learner.record_outcome("t", "openai/cheap-m", Signal("schema_fail"))
    on = route(p, [CHEAP, MID], config=_config(), quality=learner)
    assert on.keys[0] == "anthropic/mid-m"


# ------------------------------------------------------------------ shadow mode


class _FakeSpan:
    def __init__(self):
        self.attrs = {}

    def set_attribute(self, k, v):
        self.attrs[k] = v


def test_shadow_does_not_mutate_chain_and_emits_decision():
    current = ["openai/cheap-m", "anthropic/mid-m"]
    snapshot = list(current)
    span = _FakeSpan()
    q = QualityTable.from_mapping({"t": {"vertex/big-m": 0.99}})
    res = shadow_route(
        TaskProfile("t", quality=1, cost=0, latency=0),
        [CHEAP, MID, BIG],
        current,
        span=span,
        config=_config(),
        quality=q,
    )
    assert current == snapshot
    assert res.current == tuple(snapshot)
    assert res.would_pick == "vertex/big-m" and res.differs
    assert span.attrs["llm_gateway.router.would_pick"] == "vertex/big-m"
    assert span.attrs["llm_gateway.router.differs"] is True
    assert span.attrs["llm_gateway.router.current"] == snapshot


def test_shadow_agreement_and_default_span_and_failure_isolated():
    res = shadow_route(
        TaskProfile("t", quality=0, cost=1, latency=0),
        [CHEAP, MID],
        ["openai/cheap-m"],
        config=_config(),
    )
    assert not res.differs
    # A broken router must not raise into the app.
    boom = shadow_route(
        TaskProfile("t"), [CHEAP], ["x/y"], config=_config(), is_open=lambda p, m: 1 / 0
    )
    assert boom.would_pick is None and boom.current == ("x/y",)


def test_span_errors_are_swallowed():
    class Bad:
        def set_attribute(self, *a):
            raise RuntimeError

    shadow_route(TaskProfile("t"), [CHEAP], ["x"], span=Bad(), config=_config())


# ------------------------------------------------------------------ backward compatibility


def _plan(config):
    return plan_chain(
        ["anthropic", "groq", "openai"],
        config=config,
        policy=None,
        profile=RequestProfile(),
        registry={"anthropic": object(), "groq": object(), "openai": object()},
        model_override=None,
    ).providers


def test_no_profile_leaves_the_chain_exactly_as_before():
    cfg = GatewayConfig(anthropic_api_key="k", groq_api_key="k", openai_api_key="k")
    order = ["anthropic", "groq", "openai"]
    before = _plan(cfg)
    assert before == order
    # No profile: identical, even when candidates and a router config are supplied.
    assert resolve_chain(order, None) == before
    assert resolve_chain(order, None, candidates=[CHEAP], config=cfg) == before
    assert resolve_chain(order, TaskProfile("t")) == before  # no candidates: unchanged
    # Running the router in shadow mode in between changes nothing.
    shadow_route(TaskProfile("t"), [CHEAP, MID], order, config=cfg)
    assert _plan(cfg) == before


def test_resolve_chain_with_profile_routes():
    cfg = _config()
    p = TaskProfile("t", quality=0, cost=1, latency=0)
    assert resolve_chain(["a"], p, candidates=[BIG, CHEAP], config=cfg) == ["openai", "vertex"]


def test_resolve_chain_never_returns_a_filtered_model():
    cfg = _config(require_residency="eu")
    p = TaskProfile("t", allowed_models=("openai/cheap-m",))
    with pytest.raises(PolicyViolationError) as exc:
        resolve_chain(["openai", "anthropic"], p, candidates=[CHEAP], config=cfg)
    assert "openai/cheap-m" in exc.value.exclusions
    with pytest.raises(PolicyViolationError):
        resolve_chain(["a"], p, candidates=[], config=cfg)
    assert resolve_chain(["openai", "anthropic"], None, candidates=[CHEAP], config=cfg) == [
        "openai",
        "anthropic",
    ]


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -1, True, "5"])
def test_latency_priors_validated(bad):
    with pytest.raises(ValueError):
        LatencyBook({"openai/cheap-m": bad})


def test_duplicate_candidates_independent_of_order():
    a = Candidate("openai", "cheap-m", 8_000)
    b = Candidate("openai", "cheap-m", 200_000)
    c = Candidate("openai", "cheap-m")
    p = TaskProfile("t", min_context_tokens=100_000)
    for order in ([a, b, c], [c, b, a], [b, a, c]):
        d = route(p, order, config=_config())
        assert d.keys == ("openai/cheap-m",) and d.chain[0].context_tokens == 200_000


@pytest.mark.parametrize(
    "bad",
    [
        [],
        {"t": {"a/b": True}},
        {"t": {"a/b": "0.5"}},
        {"t": {"a/b": None}},
        {"t": {"a/b": {"samples": 3}}},
        {"t": {"a/b": {"value": 0.5, "samples": "x"}}},
        {"t": {"a/b": {"value": 0.5, "samples": 1.5}}},
        {"t": {"a/b": {"value": 0.5, "source": 3}}},
    ],
)
def test_quality_table_consistent_value_errors(bad):
    with pytest.raises(ValueError):
        QualityTable.from_mapping(bad)


def test_quality_table_warns_on_unknown_task(caplog):
    with caplog.at_level("WARNING", logger="llm_gateway"):
        t = QualityTable.from_mapping({"scorng": {"a/b": 0.5}}, known_tasks=["scoring"])
    assert "unknown task 'scorng'" in caplog.text and len(t) == 1


def test_shadow_failure_is_explicit_not_a_difference():
    span = _FakeSpan()
    res = shadow_route(
        TaskProfile("t"), [CHEAP], ["x/y"], span=span, config=_config(), is_open=lambda p, m: 1 / 0
    )
    assert res.error == "ZeroDivisionError" and res.differs is False
    assert span.attrs["llm_gateway.router.error"] == "ZeroDivisionError"
    assert span.attrs["llm_gateway.router.differs"] is False


def test_learner_key_cap_evicts_least_recently_updated():
    learner = InMemoryLearner(enabled=True, max_keys=2)
    learner.record_outcome("t", "a", Signal("success"))
    learner.record_outcome("t", "b", Signal("success"))
    learner.record_outcome("t", "a", Signal("success"))  # a is now most recent
    learner.record_outcome("t", "c", Signal("success"))  # evicts b
    assert learner.get("t", "b") is None
    assert learner.get("t", "a") is not None and learner.get("t", "c") is not None
    with pytest.raises(ValueError):
        InMemoryLearner(max_keys=0)
